#!/bin/bash
# usage: queue_r2b.sh QUEUE_FILE PROCS OUT; each line is: sym|pos L k seed
cd "$(dirname "$0")"
export OUT="$3"
xargs -P "$2" -L 1 bash -c 'python train_r2b.py --keys $0 --L $1 --k $2 --seed $3 --out $OUT > logs/$OUT-$0_L$1_k$2_s$3.log 2>&1 || echo "FAILED $OUT $0 $1 $2 $3" >> logs/failed.txt' < "$1"
