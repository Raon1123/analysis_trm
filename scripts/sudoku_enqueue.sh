#!/usr/bin/env bash
# EXP-028 — Sudoku-Extreme three-arm control (TRM / TRM-1z / LT-g7), halt 16.
# Prereg: lab/23_reports/11_lab-reports/2026-11-22_exp028-sudoku-three-arm-prereg-DRAFT.md
#
# Declarative grid -> one .job per (arm, seed). Arms and common body are fixed here;
# only SEEDS / MODE / PREFIX / QUEUE_DIR come from the environment.
#
#   scripts/sudoku_enqueue.sh --dry-run            # print job names + bodies, write nothing
#   scripts/sudoku_enqueue.sh                      # write jobs into $QUEUE_DIR/jobs
#   MODE=smoke scripts/sudoku_enqueue.sh --dry-run # 3 short jobs (one per arm) to first eval
#
# Queue order is lexicographic on the file name (scripts/queue_run.sh), so PREFIX
# decides where the cohort lands. Idempotent: an existing job/processing/done/failed
# file with the same run name is skipped.
set -euo pipefail

DRY=0
[[ "${1:-}" == "--dry-run" ]] && DRY=1

QUEUE_DIR="${QUEUE_DIR:-scripts/queue}"
MODE="${MODE:-confirm}"                    # confirm | smoke
PREFIX="${PREFIX:-0722b9}"                 # sorts after 0722b_*, before 0722c_* (cc27)
SEEDS="${SEEDS:-101 102 103 104 105 106 107 108 109 110 111 112 113 114 115}"
DATA="data/sudoku-extreme-1k-aug-1000"
PROJECT="icml27_sudoku"
GROUP="sd27"

# arm | arch | arch overrides   (LT-g7 line = the cc27 g7 arm verbatim, halt 16)
ARMS=(
  "trm|trm|arch.mlp_t=False arch.H_cycles=3 arch.L_cycles=6 arch.L_layers=2 arch.halt_max_steps=16"
  "noz|trm_singlez|arch.mlp_t=False arch.H_cycles=3 arch.L_cycles=6 arch.L_layers=2 arch.halt_max_steps=16"
  "g7|transformers_baseline|arch.H_layers=2 arch.halt_max_steps=16 arch.loops=21 arch.loop_grad_cycles=7 arch.loop_input_injection=True"
)

if [[ "$MODE" == "smoke" ]]; then
  SEEDS="${SMOKE_SEEDS:-900}"
  EPOCHS=400; EVAL_INTERVAL=400; NAME_PREFIX="smoke_sd27"; GROUP="sd27_smoke"
  EXTRA=""
elif [[ "$MODE" == "confirm" ]]; then
  EPOCHS=50000; EVAL_INTERVAL=5000; NAME_PREFIX="sd27"; EXTRA=""
else
  echo "ERROR: MODE must be confirm or smoke" >&2; exit 2
fi

exists() {  # run name already anywhere in the queue?
  local n="$1" d
  for d in jobs processing done failed; do
    compgen -G "$QUEUE_DIR/$d/*_${n}.job*" >/dev/null && return 0
  done
  return 1
}

seq_no=0; made=0; skipped=0
for seed in $SEEDS; do
  for row in "${ARMS[@]}"; do
    IFS='|' read -r arm arch ovr <<<"$row"
    seq_no=$((seq_no + 1))
    name="${NAME_PREFIX}_${arm}_h16_s${seed}"
    file="$(printf '%s_%03d_%s.job' "$PREFIX" "$seq_no" "$name")"
    body="uv run pretrain.py arch=${arch} epochs=${EPOCHS} eval_interval=${EVAL_INTERVAL} global_batch_size=768 lr=1e-4 puzzle_emb_lr=1e-4 weight_decay=1.0 puzzle_emb_weight_decay=1.0 checkpoint_every_eval=False \\
    ${ovr} \\
    evaluators=\"[]\" \\
    data_paths=\"[${DATA}]\" \\
    seed=${seed} \\
    +project_name=\"${PROJECT}\" \\
    +run_group=\"${GROUP}\" \\
    +run_name=\"${name}\" \\
    +cell_id='\"arm=sd27,cohort=${arm},halt=16,task=sudoku,s=${seed}\"' \\
    ema=True"
    if exists "$name"; then skipped=$((skipped + 1)); echo "SKIP $name (already in queue)"; continue; fi
    if [[ $DRY -eq 1 ]]; then
      echo "== $file"; echo "$body"; echo
    else
      mkdir -p "$QUEUE_DIR/jobs"
      printf '%s\n' "$body" > "$QUEUE_DIR/jobs/$file"
      echo "ENQUEUED $file"
    fi
    made=$((made + 1))
  done
done
echo "mode=$MODE prefix=$PREFIX jobs=$made skipped=$skipped dry_run=$DRY"
