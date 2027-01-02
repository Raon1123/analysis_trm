#!/bin/bash
# usage: queue_r3.sh PROCS ; trains the 60 candidates of sealed/PROTOCOL_R3.md (lines of r3.txt: n d k seed)
cd "$(dirname "$0")"; python -c "import torch" 2>/dev/null || { echo "activate an environment with torch first"; exit 1; }
mkdir -p logs
xargs -P "$1" -L 1 bash -c 'python width.py --n $0 --d $1 --k $2 --seed $3 --out r3.jsonl --save candidates_r3 --override "{\"cap\":120000}" > logs/r3-n$0_d$1_k$2_s$3.log 2>&1 || echo "FAILED r3 $0 $1 $2 $3" >> logs/failed.txt' < r3.txt
