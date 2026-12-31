import PermPower.Load
import PermPower.Parts
import PermPower.Break

/-!
# The first trained network that is proved right on every input it can represent

Names have 6 bits and powers 8 bits. It was trained on single loops with 4 to 16 items.
Weights: `weights/small/net.txt`, certificate: `weights/small/cert.txt`. Written by `make_net.sh`.
-/

namespace PermPower.Small

load_net net "../../weights/small/net.txt" sha256 "41a7a32f254343c106e465e70769a56035518ee1e29b7a4a9b338e16e6883ee8"
load_cert cert "../../weights/small/cert.txt"
prove_check ok net cert

seal Net.Correct in
/-- For every permutation of at most `2 ^ 6` items and every power below `2 ^ 8`, every item's answer score
is strictly largest at the true answer, over the reals, with real softmax. -/
theorem trained_net_correct (n : ℕ) (hn : n ≤ 2 ^ 6) (σ : Equiv.Perm (Fin n)) (k : ℕ) (hk : k < 2 ^ 8) :
    net.Correct σ k :=
  ok.correct n (hn.trans_eq (by decide +kernel : 2 ^ 6 = 2 ^ net.B)) σ k
    (hk.trans_eq (by decide +kernel : 2 ^ 8 = 2 ^ net.K))

seal Net.Correct in
/-- The size bound is sharp: with more items these weights are right on no permutation at all. -/
theorem trained_net_breaks (n : ℕ) (hn : 2 ^ 6 < n) (σ : Equiv.Perm (Fin n)) (k : ℕ) : ¬ net.Correct σ k :=
  net.not_correct_of_lt ((by decide +kernel : 2 ^ net.B = 2 ^ 6).trans_lt hn) σ k

seal Net.Correct in
/-- The bound on the power is sharp too: these weights cannot tell `2 ^ 8` from `0`, so they fail on one of the
two for every permutation whose `2 ^ 8`-th power moves some item. -/
theorem trained_net_power_limit (n : ℕ) (σ : Equiv.Perm (Fin n)) (i : Fin n) (h : (σ ^ (2 ^ 8)) i ≠ i) :
    ¬ (net.Correct σ 0 ∧ net.Correct σ (2 ^ 8)) := by
  have e : 2 ^ net.K = 2 ^ 8 := by decide +kernel
  have key := net.not_correct_both σ i (by rw [e]; exact h)
  rwa [e] at key

end PermPower.Small

#print axioms PermPower.Small.trained_net_correct
#print axioms PermPower.Small.trained_net_breaks
#print axioms PermPower.Small.trained_net_power_limit
