#!/usr/bin/env bash
# Control runs with independent data streams (entry: pretrain_streams.py).
#
#   scripts/icml_controls_enqueue.sh                          # dry run: job names only
#   scripts/icml_controls_enqueue.sh --show-body              # dry run: names and bodies
#   scripts/icml_controls_enqueue.sh --stages "a c"           # only some stages
#   scripts/icml_controls_enqueue.sh --per-k 5                # 1..15 runs per power and arm
#   scripts/icml_controls_enqueue.sh --out <dir>              # write the .job files into <dir>
#
# Without --out nothing is written. The runner's queue (scripts/queue, or $QUEUE_DIR) is refused
# as <dir>: move the files into it by hand once they have been reviewed.
#
# Stages
#   a  Sudoku-Extreme, halt 16: looped transformer with TRM's training-time halting rule
#      (transformers_baseline_q0). Body = the g7 line of scripts/sudoku_enqueue.sh, arch swapped.
#      15 runs.
#   b  sigma^k, halt 1, k 5 6 7: TRM and looped transformer. Bodies = cc27_trm_h1 / cc27_g7_h1 of
#      scripts/sigma_enqueue.sh. 2 arms x 3 k x 15 = 90 runs.
#   c  sigma^k, halt 16 and halt 1, k 5 6 7: trm_singlez with the input added at every call
#      (trm_singlez_inj, input_every_call=True). Bodies = cx27_noz_h16 / cc27_noz_h1, arch swapped.
#      2 halts x 3 k x 15 = 90 runs.
#   d  sigma^k, halt 1, k 5 6 7: TRM with the looped model's geometry (12 heads, prefix 1) and the
#      looped transformer with TRM's (8 heads, prefix 16). With stage b this is a 2 x 2 design.
#      2 arms x 3 k x 15 = 90 runs.
#
# Seeds. Every run has its own seed; no seed is shared across arms, halts or powers, so runs share
# neither initial weights nor data order. Seeds are 100 apart, more than the number of data blocks
# of a run (10 or 25), so blocks would not overlap under the additive scheme of puzzle_dataset.py
# either. Range: 700000-738900.
set -euo pipefail

OUT=""; STAGES="a b c d"; PER_K=15; SHOW_BODY=0
while (( $# )); do
  case "$1" in
    --out)       OUT="${2:?--out needs a folder}"; shift ;;
    --stages)    STAGES="${2:?--stages needs a list}"; shift ;;
    --per-k)     PER_K="${2:?--per-k needs a number}"; shift ;;
    --show-body) SHOW_BODY=1 ;;
    --dry-run)   ;;  # the default; accepted for symmetry with the other enqueue scripts
    -h|--help)   awk 'NR==1{next} /^#/{sub(/^# ?/,"");print;next} {exit}' "$0"; exit 0 ;;
    *) echo "ERROR: unknown argument '$1'" >&2; exit 2 ;;
  esac
  shift
done
[[ "$PER_K" =~ ^[0-9]+$ ]] && (( 10#$PER_K >= 1 && 10#$PER_K <= 15 )) || { echo "ERROR: --per-k must be 1..15" >&2; exit 2; }
PER_K=$((10#$PER_K))
for s in $STAGES; do
  [[ "$s" =~ ^[abcd]$ ]] || { echo "ERROR: unknown stage '$s'" >&2; exit 2; }
done

if [[ -n "$OUT" ]]; then
  here="$(cd "$(dirname "$0")" && pwd -P)"
  out_abs="$(realpath -m "$OUT")"
  for q in "$here/queue" "${QUEUE_DIR:-$here/queue}"; do
    q_abs="$(realpath -m "$q")"
    if [[ "$out_abs/" == "$q_abs/"* ]]; then
      echo "ERROR: refusing to write into the live queue ($q_abs)" >&2; exit 2
    fi
  done
  mkdir -p "$out_abs"
fi

SEED_STEP=100
made=0
declare -A SEEN=()

# emit <stage> <name> <seed> <body>
emit() {
  local stage="$1" name="$2" seed="$3" body="$4" file
  if [[ -n "${SEEN[$seed]:-}" ]]; then echo "ERROR: seed $seed used twice (${SEEN[$seed]}, $name)" >&2; exit 1; fi
  SEEN[$seed]="$name"
  made=$((made + 1))
  file="ctl_${stage}_$(printf '%03d' "$made")_${name}.job"
  if [[ -n "$OUT" ]]; then
    if [[ -e "$out_abs/$file" ]]; then echo "ERROR: $out_abs/$file exists" >&2; exit 1; fi
    printf '%s\n' "$body" > "$out_abs/$file"
    echo "WROTE $file"
  else
    echo "== $file"
    if (( SHOW_BODY )); then printf '%s\n\n' "$body"; fi
  fi
}

SIGMA_COMMON="epochs=50000 eval_interval=2000 lr=1e-4 puzzle_emb_lr=1e-4 weight_decay=1.0 puzzle_emb_weight_decay=1.0 +log_z_dynamics=True +z_snapshot=True checkpoint_every_eval=False +eval_save_outputs=[inputs,labels,preds,puzzle_identifiers]"
TRM_ARGS="arch.mlp_t=False arch.H_cycles=3 arch.L_cycles=6 arch.L_layers=2"
LOOP_ARGS="arch.H_layers=2 arch.halt_max_steps=1 arch.loops=21 arch.loop_grad_cycles=7 arch.loop_input_injection=True"

# sigma_job <stage> <cohort tag> <halt> <k> <seed> <arch> <arch overrides>
sigma_job() {
  local stage="$1" tag="$2" halt="$3" k="$4" seed="$5" arch="$6" args="$7"
  local name="ctl_${tag}_h${halt}_k${k}_s${seed}"
  emit "$stage" "$name" "$seed" "uv run pretrain_streams.py arch=${arch} ${SIGMA_COMMON} \\
    ${args} \\
    evaluators=\"[]\" \\
    data_paths=\"[data/power_permutation/d1/${k}]\" \\
    seed=${seed} \\
    +k=${k} \\
    +project_name=\"power_permutation\" \\
    +run_group=\"controls\" \\
    +run_name=\"${name}\" \\
    +cell_id='\"arm=controls,cohort=${tag},halt=${halt},n=10,k=${k},s=${seed},stream=seedseq-v1\"' \\
    ema=True"
}

# Seeds are computed from fixed positions (15 per cell), so --per-k and --stages never change
# the seed of a run.
for stage in $STAGES; do
  case "$stage" in
    a)
      for (( i = 0; i < 15; i++ )); do
        seed=$((700000 + SEED_STEP * i))
        name="ctl_g7q0_h16_s${seed}"
        emit a "$name" "$seed" "uv run pretrain_streams.py arch=transformers_baseline_q0 epochs=50000 eval_interval=5000 global_batch_size=768 lr=1e-4 puzzle_emb_lr=1e-4 weight_decay=1.0 puzzle_emb_weight_decay=1.0 checkpoint_every_eval=False \\
    arch.H_layers=2 arch.halt_max_steps=16 arch.loops=21 arch.loop_grad_cycles=7 arch.loop_input_injection=True \\
    evaluators=\"[]\" \\
    data_paths=\"[data/sudoku-extreme-1k-aug-1000]\" \\
    seed=${seed} \\
    +project_name=\"icml27_sudoku\" \\
    +run_group=\"controls\" \\
    +run_name=\"${name}\" \\
    +cell_id='\"arm=controls,cohort=g7q0,halt=16,task=sudoku,s=${seed},stream=seedseq-v1\"' \\
    ema=True"
      done ;;
    b)
      for (( i = 0; i < PER_K; i++ )); do for k in 5 6 7; do
        base=$((710000 + SEED_STEP * (30 * (k - 5) + i)))
        sigma_job b trm 1 "$k" "$base" trm "$TRM_ARGS arch.halt_max_steps=1"
        sigma_job b g7 1 "$k" "$((base + SEED_STEP * 15))" transformers_baseline "$LOOP_ARGS"
      done; done ;;
    c)
      for (( i = 0; i < PER_K; i++ )); do for k in 5 6 7; do
        base=$((720000 + SEED_STEP * (30 * (k - 5) + i)))
        sigma_job c nozinj 16 "$k" "$base" trm_singlez_inj "$TRM_ARGS arch.halt_max_steps=16 arch.input_every_call=True +z_seq_metrics=True"
        sigma_job c nozinj 1 "$k" "$((base + SEED_STEP * 15))" trm_singlez_inj "$TRM_ARGS arch.halt_max_steps=1 arch.input_every_call=True"
      done; done ;;
    d)
      for (( i = 0; i < PER_K; i++ )); do for k in 5 6 7; do
        base=$((730000 + SEED_STEP * (30 * (k - 5) + i)))
        sigma_job d trm12p1 1 "$k" "$base" trm "$TRM_ARGS arch.halt_max_steps=1 arch.num_heads=12 arch.puzzle_emb_len=1"
        sigma_job d px8p16s0 1 "$k" "$((base + SEED_STEP * 15))" transformers_baseline_px "$LOOP_ARGS arch.num_heads=8 arch.puzzle_emb_len=16 arch.loop_input_injection_skip_period=0"
      done; done ;;
  esac
done
echo "stages='$STAGES' per_k=$PER_K jobs=$made written=$([[ -n "$OUT" ]] && echo "$out_abs" || echo no)"
