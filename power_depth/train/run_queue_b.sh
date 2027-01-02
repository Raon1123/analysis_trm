#!/bin/bash
# usage: run_queue_b.sh QUEUE_FILE PROCS; each line is: config k seed
cd "$(dirname "$0")"
xargs -P "$2" -L 1 bash -c 'python train_b.py --config $0 --k $1 --seed $2 > logs/$0_k$1_s$2.log 2>&1 || echo "FAILED $0 $1 $2" >> logs/failed.txt' < "$1"
