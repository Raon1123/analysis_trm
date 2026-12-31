import PermPower.Load
import PermPower.Parts
import PermPower.Break

/-!
# The full-size trained network: up to 2^20 = 1,048,576 items, every power below 2^64

It was trained on single loops with 4 to 16 items.
Weights: `weights/full/net.txt`, certificate: `weights/full/cert.txt`. Written by `make_net.sh`.
-/

namespace PermPower.Full

load_net net "../../weights/full/net.txt" sha256 "18e5485187cf924295d03f86b924a02a3778dded4e7e8f3b86a2f4a34f5661ab"
load_cert cert "../../weights/full/cert.txt"
prove_check ok net cert

seal Net.Correct in
/-- For every permutation of at most `2 ^ 20` items and every power below `2 ^ 64`, every item's answer score
is strictly largest at the true answer, over the reals, with real softmax. -/
theorem trained_net_correct (n : ℕ) (hn : n ≤ 2 ^ 20) (σ : Equiv.Perm (Fin n)) (k : ℕ) (hk : k < 2 ^ 64) :
    net.Correct σ k :=
  ok.correct n (hn.trans_eq (by decide +kernel : 2 ^ 20 = 2 ^ net.B)) σ k
    (hk.trans_eq (by decide +kernel : 2 ^ 64 = 2 ^ net.K))

seal Net.Correct in
/-- The size bound is sharp: with more items these weights are right on no permutation at all. -/
theorem trained_net_breaks (n : ℕ) (hn : 2 ^ 20 < n) (σ : Equiv.Perm (Fin n)) (k : ℕ) : ¬ net.Correct σ k :=
  net.not_correct_of_lt ((by decide +kernel : 2 ^ net.B = 2 ^ 20).trans_lt hn) σ k

end PermPower.Full

#print axioms PermPower.Full.trained_net_correct
#print axioms PermPower.Full.trained_net_breaks
