#!/bin/bash
# usage: queue.sh QUEUE PROCS OUT.jsonl [OVERRIDE_JSON]; each line is: n d k seed
cd "$(dirname "$0")"; python -c "import torch" 2>/dev/null || { echo "activate an environment with torch first"; exit 1; }
export OUT="$3" OVR="${4:-{\}}"
xargs -P "$2" -L 1 bash -c 'python width.py --n $0 --d $1 --k $2 --seed $3 --out $OUT --override "$OVR" > logs/$(basename $OUT .jsonl)-n$0_d$1_k$2_s$3.log 2>&1 || echo "FAILED $OUT $0 $1 $2 $3" >> logs/failed.txt' < "$1"
