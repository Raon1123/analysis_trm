#!/bin/sh
# recipe.sh SEED OUTDIR [THREADS] : the whole training from a random start at full size (B=20, K=64), no manual steering.
# 1 find the lookups (new random start if they are not learned early), then learn to clean up errors under noise, until measured   2 concentrate the heads   3 certified training with regrowth
# 4 finish without regrowth, round to 1/1024, look for an exact certificate; if there is none, back to 3 (at most 5 rounds)
# exit code 0 = certificate found; o/net.txt and o/cert.txt are the network and its certificate
set -e
s=$1; o=$2; t=${3:-2}; mkdir -p $o; cd "$(dirname "$0")"
net="--hidden 896 --heads 4 --scratch 40 --dh 40 --init 0.06 --T 1 --mid 0.2 --soft 0.3 --noise 0.5 --bs_items 1024 --s1 0.999 --s2 0 --threads $t"
cer="--h 0.25 --h0 0.25 --tight 0.4 --noise 0.5 --wstep 1 --pl1 0.03 --keepmask 1 --den 1024 --threads $t"
prev=$FROM  # FROM=checkpoint of an earlier stage 1 (optional)
if [ -z "$prev" ]; then
  for q in 0 1 2 3 4 5 6 7; do  # a head that never leaves uniform attention cannot be saved: draw a new random start
    if python3 trace.py $net --seed $((s+10000*q)) --lr 6e-3 --decay 1 --wr 8 --hp 0.1 --need 0.2 --steps 16000 --out $o/1_0.pt > $o/1_0_try$q.log; then break; fi
    echo "random start $q: lookups not learned"
  done
  prev=$o/1_0.pt
fi
for r in 1 2 3 4 5 6; do  # 1: warm restarts until every answer bit shrinks errors by at least a factor of 6
  if python3 hold.py $prev 0.16 > $o/hold.txt; then tail -1 $o/hold.txt; break; fi; tail -1 $o/hold.txt
  python3 trace.py $net --seed $((s+100*r)) --lr 5e-3 --decay 1 --wr 10 --hp 0.00005 --steps 10000 --resume $prev --out $o/1_$r.pt > $o/1_$r.log; prev=$o/1_$r.pt
done
python3 trace.py $net --seed $((s+1000)) --lr 2e-3 --decay 1 --wr 12 --hp 0.00005 --prox1 0.05 --pl1 0.02 --steps 9000 --resume $prev --out $o/2.pt > $o/2.log
echo after concentrating: $(python3 hold.py $o/2.pt 9 | tail -1)
prev=$o/2.pt
for j in 1 2 3 4 5; do  # regrow until the bound holds before rounding, then finish and look for the certificate
  python3 certify.py $cer --seed $((s+j)) --ckpt $prev --out $o/3_$j.pt --S 16 --lr 2.5e-3 --grow 400 --ginit 3 --gin 1.3 --rigl 80 --every 50 --prox0 0.05 --prox 0.3 --slack 0.6 --wr 3 --s2 0.15 --steps 6000 > $o/3_$j.log
  prev=$o/3_$j.pt; grep -B1 'rounding starts' $o/3_$j.log | head -1 | cut -c1-120
  python3 certify.py $cer --seed $((s+j)) --ckpt $prev --out $o/4_$j.pt --S 24 --lr 1.5e-3 --prox 0.1 --slack 0.6 --cut 0.01 --s2 0.25 --steps 2500 > $o/4_$j.log
  for c in 4_$j.pt.pre 4_$j.pt 3_$j.pt; do
    [ -f $o/$c ] || continue
    python3 export.py $o/$c 1024 $o/net.txt 64 > $o/export.log
    if timeout 600 python3 ../lean/mkcert.py $o/net.txt --out $o/cert.txt > $o/cert.log 2>&1; then echo "seed $s: certificate from $c, $(cat $o/export.log)" | tee $o/result; exit 0; fi
  done
done
echo "seed $s: no certificate after $j rounds" | tee $o/result; exit 1
