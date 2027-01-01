#!/bin/sh
# make_net.sh NAME : (weights/NAME/net.txt must exist) find a certificate and write Nets/NAME.lean with the hash pinned.
# usage: ./make_net.sh Full "docstring"
set -e
cd "$(dirname "$0")"; low=$(echo "$1" | tr A-Z a-z); dir=../weights/$low
python3 mkcert.py $dir/net.txt --out $dir/cert.txt | grep -v '^ '
B=$(sed -n 's/^B //p' $dir/net.txt | head -1); K=$(sed -n 's/^K //p' $dir/net.txt | head -1)
cat > Nets/$1.lean <<L
import PermPower.Load
import PermPower.Parts
import PermPower.Break

/-!
$2
Weights: \`weights/$low/net.txt\`, certificate: \`weights/$low/cert.txt\`. Written by \`make_net.sh\`.
-/

namespace PermPower.$1

load_net net "../../weights/$low/net.txt" sha256 "$(sha256sum $dir/net.txt | cut -d' ' -f1)"
load_cert cert "../../weights/$low/cert.txt"
prove_check ok net cert

seal Net.Correct in
/-- For every permutation of at most \`2 ^ $B\` items and every power below \`2 ^ $K\`, every item's answer score
is strictly largest at the true answer, over the reals, with real softmax. -/
theorem trained_net_correct (n : ℕ) (hn : n ≤ 2 ^ $B) (σ : Equiv.Perm (Fin n)) (k : ℕ) (hk : k < 2 ^ $K) :
    net.Correct σ k :=
  ok.correct n (hn.trans_eq (by decide +kernel : 2 ^ $B = 2 ^ net.B)) σ k
    (hk.trans_eq (by decide +kernel : 2 ^ $K = 2 ^ net.K))

seal Net.Correct in
/-- The size bound is sharp: with more items these weights are right on no permutation at all. -/
theorem trained_net_breaks (n : ℕ) (hn : 2 ^ $B < n) (σ : Equiv.Perm (Fin n)) (k : ℕ) : ¬ net.Correct σ k :=
  net.not_correct_of_lt ((by decide +kernel : 2 ^ net.B = 2 ^ $B).trans_lt hn) σ k

seal Net.Correct in
/-- The bound on the power is sharp too: these weights cannot tell \`2 ^ $K\` from \`0\`, so they fail on one of the
two for every permutation whose \`2 ^ $K\`-th power moves some item. -/
theorem trained_net_power_limit (n : ℕ) (σ : Equiv.Perm (Fin n)) (i : Fin n) (h : (σ ^ (2 ^ $K)) i ≠ i) :
    ¬ (net.Correct σ 0 ∧ net.Correct σ (2 ^ $K)) := by
  have e : 2 ^ net.K = 2 ^ $K := by decide +kernel
  have key := net.not_correct_both σ i (by rw [e]; exact h)
  rwa [e] at key

end PermPower.$1

#print axioms PermPower.$1.trained_net_correct
#print axioms PermPower.$1.trained_net_breaks
#print axioms PermPower.$1.trained_net_power_limit
L
