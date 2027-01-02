#!/bin/bash
# usage: queue_n28b.sh PROCS ; trains the 15 networks of n28b.txt (lines: n d k seed), see PLAN.md "n = 28 again"
cd "$(dirname "$0")"; python -c "import torch" 2>/dev/null || { echo "activate an environment with torch first"; exit 1; }
mkdir -p logs
xargs -P "$1" -L 1 bash -c 'python width.py --n $0 --d $1 --k $2 --seed $3 --out n28b.jsonl --save networks_n28b --override "{\"lr\":0.001,\"cap\":240000}" > logs/n28b-d$1_s$3.log 2>&1 || echo "FAILED n28b $0 $1 $2 $3" >> logs/failed.txt' < n28b.txt
