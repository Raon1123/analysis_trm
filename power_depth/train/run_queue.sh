#!/bin/bash
# usage: run_queue.sh QUEUE_FILE [PROCS]; each line is: config L k seed
cd "$(dirname "$0")"
xargs -P "${2:-3}" -L 1 bash -c 'python train_a.py --config $0 --L $1 --k $2 --seed $3 > logs/$0_L$1_k$2_seed$3.log 2>&1 || echo "FAILED $0 $1 $2 $3" >> logs/failed.txt' < "$1"
