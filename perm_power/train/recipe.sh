#!/bin/sh
# recipe.sh SEED OUTDIR [THREADS] : the whole training from a random start at full size (B=20, K=64), no manual steering.
# 1 find the lookups, then learn to clean up errors under noise   2 concentrate the heads   3 certified training with regrowth
# 4 finish without regrowth   5 round to 1/1024 and look for an exact certificate (exit code 0 = certificate found)
set -e
s=$1; o=$2; t=${3:-2}; mkdir -p $o; cd "$(dirname "$0")"
net="--hidden 896 --heads 4 --scratch 40 --dh 40 --init 0.06 --T 1 --mid 0.2 --soft 0.3 --noise 0.5 --bs_items 1024 --s1 0.999 --s2 0 --threads $t"
cer="--h 0.25 --h0 0.25 --tight 0.4 --noise 0.5 --wstep 1 --pl1 0.03 --keepmask 1 --den 1024 --threads $t"
python3 trace.py $net --seed $s --lr 6e-3 --decay 1 --wr 8 --hp 0.1 --steps 24000 --out $o/1.pt > $o/1.log
python3 trace.py $net --seed $((s+1000)) --lr 3e-3 --decay 1 --wr 4 --hp 0.00005 --prox1 0.1 --pl1 0.03 --steps 7000 --resume $o/1.pt --out $o/2.pt > $o/2.log
python3 certify.py $cer --seed $s --ckpt $o/2.pt --out $o/3.pt --S 16 --lr 2.5e-3 --grow 400 --ginit 3 --gin 1.3 --rigl 80 --every 50 --prox0 0.05 --prox 0.3 --slack 0.6 --s2 0.15 --steps 6000 > $o/3.log
python3 certify.py $cer --seed $s --ckpt $o/3.pt --out $o/4.pt --S 24 --lr 1.5e-3 --prox 0.1 --slack 0.6 --cut 0.01 --s2 0.25 --steps 3000 > $o/4.log
for c in 4.pt.pre 4.pt 3.pt; do
  [ -f $o/$c ] || continue
  python3 export.py $o/$c 1024 $o/net.txt 64 > $o/export.log
  if python3 ../lean/mkcert.py $o/net.txt --out $o/cert.txt > $o/cert.log; then echo "seed $s: certificate from $c, $(cat $o/export.log)" | tee $o/result; exit 0; fi
done
echo "seed $s: no certificate" | tee $o/result; exit 1
