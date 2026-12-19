#!/usr/bin/env bash
# ICML 2027 queue health check (read-only). 2026-11-30, after the 11-29 pipeline audit
# (lab/24_audits/11_lab-audits/2026-11-29_pipeline-audit/10_experiment-pipeline.md, MAJOR 1-3).
#
# Reads job file names, freeze manifests, git status and process lists. It never opens a
# metric value, never moves a job and never touches the runner.
# Exit 0 = nothing to report, 2 = at least one ALARM line, 1 = the check itself broke.
set -u
REPO="${REPO:-/home/ayp/project/trm}"
Q="$REPO/scripts/queue"
R="$REPO/lab/23_reports/11_lab-reports"
MIN_FREE_GB="${MIN_FREE_GB:-150}"
cd "$REPO" || exit 1

alarm=0
say_alarm() { echo "ALARM: $*"; alarm=1; }

count() { # dir, name pattern
    local n
    n=$(ls "$1" 2>/dev/null | grep -c -- "$2")
    echo "${n:-0}"
}

# 1. queue progress per cohort, and failures
echo "== queue $(date -u +%Y-%m-%dT%H:%MZ) =="
for p in cc27 cx27 cu27 cl27 sd27 pp_ltcg e018; do
    j=$(count "$Q/jobs" "_${p}_"); pr=$(count "$Q/processing" "_${p}_")
    d=$(count "$Q/done" "_${p}_"); f=$(count "$Q/failed" "_${p}_")
    echo "$p jobs=$j processing=$pr done=$d failed=$f"
    if [[ "$f" -gt 0 ]]; then
        say_alarm "$p has $f job(s) in failed/: $(ls "$Q/failed" | grep -- "_${p}_" | head -5 | tr '\n' ' ')"
    fi
done
total_failed=$(ls "$Q/failed" 2>/dev/null | wc -l)
echo "failed total=$total_failed (baseline 20 on 2026-11-30)"
[[ "$total_failed" -gt 20 ]] && say_alarm "failed/ grew past the 2026-11-30 baseline of 20"

# 2. the same run name twice (jobs + processing + done): duplicate => frozen judge INVALID
dups=$( { ls "$Q/jobs" "$Q/processing" "$Q/done" 2>/dev/null; } \
    | grep -E '_(cc27|cx27|cu27|cl27|sd27)_' | grep -v smoke \
    | sed -E 's/\.job.*$//; s/^.*_((cc27|cx27|cu27|cl27|sd27)_.*)$/\1/' | sort | uniq -d)
[[ -n "$dups" ]] && say_alarm "duplicate ICML run names: $(echo "$dups" | head -5 | tr '\n' ' ')"

# 3. runner and training processes
n_runner=$(pgrep -fc 'queue_run.sh' || true)
n_proc=$(ls "$Q/processing" 2>/dev/null | wc -l)
n_jobs=$(ls "$Q/jobs" 2>/dev/null | wc -l)
echo "runner procs=$n_runner processing=$n_proc jobs=$n_jobs"
if [[ "$n_jobs" -gt 0 && "$n_runner" -eq 0 ]]; then
    say_alarm "jobs wait but no queue_run.sh process is alive (do NOT restart without the pre-restart check)"
fi
if [[ "$n_jobs" -gt 0 && "$n_proc" -lt 4 ]]; then
    say_alarm "only $n_proc job(s) in processing/ while $n_jobs wait (a worker may have exited)"
fi
[[ "$n_proc" -gt 4 ]] && say_alarm "$n_proc files in processing/ for 4 GPUs (possible second runner)"

# 4. freeze manifests (sigma_enqueue.sh differs by design: later stages were appended)
check_manifest() { # manifest, base dir
    local out bad
    out=$(cd "$2" && grep -E '^[0-9a-f]{64}  ' "$1" | sha256sum -c 2>/dev/null)
    bad=$(echo "$out" | grep -v ': OK$' | grep -v '^scripts/sigma_enqueue.sh: FAILED$' | grep -v '^$')
    echo "$(basename "$1"): ok=$(echo "$out" | grep -c ': OK$') mismatched=$(echo "$bad" | grep -c .)"
    [[ -n "$bad" ]] && say_alarm "$(basename "$1"): $(echo "$bad" | head -5 | tr '\n' ' ')"
}
check_manifest "$R/2026-11-18_icml27-confirm-cohort-prereg_artifacts/CC27_FREEZE.sha256" "$REPO"
check_manifest "$R/2026-11-19_icml27-addendum-prereg_artifacts/CX27_FREEZE.sha256" "$REPO"
check_manifest "$R/2026-11-20_icml27-h1cube-prereg_artifacts/CU27_FREEZE.sha256" "$REPO"
check_manifest "$R/2026-11-23_icml27-lr-sensitivity-prereg_artifacts/CL27_FREEZE.sha256" "$REPO"

# 5. training code drift. Allowed: the two untracked trm_reset files present on 2026-11-30.
drift=$(git status --porcelain -- pretrain.py puzzle_dataset.py models utils config uv.lock \
    | grep -v -E '^\?\? (config/arch/trm_reset\.yaml|models/recursive_reasoning/trm_reset\.py)$')
if [[ -n "$drift" ]]; then
    say_alarm "training code changed while frozen jobs wait: $(echo "$drift" | head -8 | tr '\n' ';')"
else
    echo "training code: clean (2 known untracked trm_reset files)"
fi

# 6. disk
free_gb=$(df -BG --output=avail / | tail -1 | tr -dc '0-9')
echo "root free=${free_gb}G"
[[ "$free_gb" -lt "$MIN_FREE_GB" ]] && say_alarm "root disk free ${free_gb}G < ${MIN_FREE_GB}G"

if [[ "$alarm" -eq 1 ]]; then exit 2; fi
echo "OK"
exit 0
