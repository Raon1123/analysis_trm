#!/usr/bin/env bash
# pos27 -- position-encoding control for the full-size sigma^k arms (exploratory, not preregistered).
#
# Every config in config/arch/ uses pos_encodings=rope. This grid repeats the cc27 halt-1 TRM and
# LT-g7 bodies with only arch.pos_encodings changed (plus seed, run length and identity fields).
# New file on purpose: scripts/sigma_enqueue.sh and the frozen cohorts are not touched.
#
#   scripts/positions_enqueue.sh --dry-run     # print names and bodies, write nothing
#   scripts/positions_enqueue.sh               # write job files into $QUEUE_DIR/jobs
#   ARMS="g7" KS="5" SEEDS="201" scripts/positions_enqueue.sh --dry-run
#
# EPOCHS is not the step count: steps = EPOCHS * 5000 / 2048 (50000 -> 122,070; 5000 -> 12,207).
# LR_MIN_RATIO < 1 turns on the cosine decay already in pretrain.py (final lr = ratio * lr) and adds
# "_lrmin<ratio>" to the run names. Default 1.0 keeps the constant rate and the original job bodies.
# PREFIX decides the place in the queue (scripts/queue_run.sh runs files in name order).
set -euo pipefail

DRY=0
case "${1:-}" in
  --dry-run) DRY=1 ;;
  "") ;;
  *) echo "ERROR: unknown argument '$1' (only --dry-run is accepted)" >&2; exit 2 ;;
esac

QUEUE_DIR="${QUEUE_DIR:-scripts/queue}"
PREFIX="${PREFIX:-0799}"
ARMS="${ARMS:-g7 trm}"
POSITIONS="${POSITIONS:-learned rope}"       # rope is the matched control; "learned" alone gives 20 jobs
KS="${KS:-5 6}"
SEEDS="${SEEDS:-201 202 203 204 205}"
EPOCHS="${EPOCHS:-5000}"
EVAL_INTERVAL="${EVAL_INTERVAL:-200}"
LR_MIN_RATIO="${LR_MIN_RATIO:-1.0}"
DATA_ROOT="${DATA_ROOT:-data/power_permutation/d1}"

lr_arg=""; lr_tag=""; lr_cell=""
if [[ "$LR_MIN_RATIO" != "1.0" ]]; then
  [[ "$LR_MIN_RATIO" =~ ^0?\.[0-9]+$ ]] || { echo "ERROR: LR_MIN_RATIO must be 1.0 or in (0,1), got '$LR_MIN_RATIO'" >&2; exit 2; }
  lr_arg=" lr_min_ratio=${LR_MIN_RATIO}"; lr_tag="_lrmin${LR_MIN_RATIO}"; lr_cell=",lrmin=${LR_MIN_RATIO}"
fi

exists() {  # run name already anywhere in the queue?
  local d
  for d in jobs processing done failed; do
    compgen -G "$QUEUE_DIR/$d/*_$1.job*" >/dev/null && return 0
  done
  return 1
}

n=0; made=0; skipped=0
for k in $KS; do for seed in $SEEDS; do for arm in $ARMS; do for pos in $POSITIONS; do
  case "$arm" in
    trm) arch="trm"; ovr="arch.mlp_t=False arch.H_cycles=3 arch.L_cycles=6 arch.L_layers=2 arch.halt_max_steps=1" ;;
    g7)  arch="transformers_baseline"; ovr="arch.H_layers=2 arch.halt_max_steps=1 arch.loops=21 arch.loop_grad_cycles=7 arch.loop_input_injection=True" ;;
    *) echo "ERROR: unknown arm '$arm' (trm, g7)" >&2; exit 2 ;;
  esac
  case "$pos" in learned|rope) ;; *) echo "ERROR: unknown position '$pos' (learned, rope)" >&2; exit 2 ;; esac
  n=$((n + 1)); name="pos27_${arm}_${pos}_e${EPOCHS}${lr_tag}_h1_k${k}_s${seed}"
  if exists "$name"; then skipped=$((skipped + 1)); echo "SKIP $name (already in queue)"; continue; fi
  file="$(printf '%s_%03d_%s.job' "$PREFIX" "$n" "$name")"
  body="uv run pretrain.py arch=${arch} epochs=${EPOCHS} eval_interval=${EVAL_INTERVAL} lr=1e-4 puzzle_emb_lr=1e-4${lr_arg} weight_decay=1.0 puzzle_emb_weight_decay=1.0 +log_z_dynamics=True +z_snapshot=False checkpoint_every_eval=False \\
    ${ovr} arch.pos_encodings=${pos} \\
    evaluators=\"[]\" \\
    data_paths=\"[${DATA_ROOT}/${k}]\" \\
    seed=${seed} \\
    +k=${k} \\
    +project_name=\"power_permutation\" \\
    +run_group=\"pos27\" \\
    +run_name=\"${name}\" \\
    +cell_id='\"arm=pos27,cohort=${arm},pos=${pos},halt=1,n=10${lr_cell},k=${k},s=${seed}\"' \\
    ema=True"
  if [[ $DRY -eq 1 ]]; then echo "== $file"; echo "$body"; echo
  else mkdir -p "$QUEUE_DIR/jobs"; printf '%s\n' "$body" > "$QUEUE_DIR/jobs/$file"; echo "ENQUEUED $file"; fi
  made=$((made + 1))
done; done; done; done
echo "jobs=$made skipped=$skipped dry_run=$DRY"
