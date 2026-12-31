import PermPower.Load
import PermPower.Parts

/-!
# The first trained network that is proved right on every input it can represent

Names have 6 bits and powers 8 bits: every permutation of up to 64 items, every power below 256.
It was trained on 4 to 16 items at a time. Weights: `weights/small/net.txt`.
-/

namespace PermPower.Small

load_net net "../../weights/small/net.txt" sha256 "41a7a32f254343c106e465e70769a56035518ee1e29b7a4a9b338e16e6883ee8"
load_cert cert "../../weights/small/cert.txt"
prove_check ok net cert

seal Net.Correct in
/-- For every permutation of at most 64 items and every power below 256, every item's answer score
is strictly largest at the true answer, over the reals, with real softmax. -/
theorem trained_net_correct (n : ℕ) (hn : n ≤ 64) (σ : Equiv.Perm (Fin n)) (k : ℕ) (hk : k < 256) :
    net.Correct σ k :=
  ok.correct n (hn.trans_eq (by decide +kernel : 64 = 2 ^ net.B)) σ k (hk.trans_eq (by decide +kernel : 256 = 2 ^ net.K))

end PermPower.Small

#print axioms PermPower.Small.trained_net_correct
