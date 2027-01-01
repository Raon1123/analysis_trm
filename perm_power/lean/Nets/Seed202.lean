import PermPower.Load
import PermPower.Parts
import PermPower.Break

/-!
The network that the fixed recipe `train/recipe.sh` gave for seed 202 (B = 20 name bits, 64 loops).
Weights: `weights/seed202/net.txt`, certificate: `weights/seed202/cert.txt`. Written by `make_net.sh`.
-/

namespace PermPower.Seed202

load_net net "../../weights/seed202/net.txt" sha256 "7b00e3a0a649d5278d9d40ee33ff251e9de46e5f2a90344395190df307cf11b7"
load_cert cert "../../weights/seed202/cert.txt"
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

seal Net.Correct in
/-- The bound on the power is sharp too: these weights cannot tell `2 ^ 64` from `0`, so they fail on one of the
two for every permutation whose `2 ^ 64`-th power moves some item. -/
theorem trained_net_power_limit (n : ℕ) (σ : Equiv.Perm (Fin n)) (i : Fin n) (h : (σ ^ (2 ^ 64)) i ≠ i) :
    ¬ (net.Correct σ 0 ∧ net.Correct σ (2 ^ 64)) := by
  have e : 2 ^ net.K = 2 ^ 64 := by decide +kernel
  have key := net.not_correct_both σ i (by rw [e]; exact h)
  rwa [e] at key

end PermPower.Seed202

#print axioms PermPower.Seed202.trained_net_correct
#print axioms PermPower.Seed202.trained_net_breaks
#print axioms PermPower.Seed202.trained_net_power_limit
