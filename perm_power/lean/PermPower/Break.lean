import PermPower.Model

/-!
# Where every network of this shape breaks

The bounds `n ≤ 2 ^ B` and `k < 2 ^ K` of the main theorem cannot be improved, whatever the weights are:
beyond `2 ^ B` items two items carry the same name, and the network only sees the last `K` bits of `k`.
-/

namespace PermPower.Net

/-- With more than `2 ^ B` items, no weights are right on any permutation, for any power. -/
theorem not_correct_of_lt (N : Net) {n : ℕ} (hn : 2 ^ N.B < n) (σ : Equiv.Perm (Fin n)) (k : ℕ) :
    ¬ N.Correct σ k := by
  intro h
  let a : Fin n := ⟨0, (Nat.zero_le _).trans_lt hn⟩
  let b : Fin n := ⟨2 ^ N.B, hn⟩
  have hab : b ≠ a := by
    intro e; have := congrArg Fin.val e; simp [a, b] at this
  have hi : (σ ^ k) ((σ ^ k)⁻¹ a) = a := by simp
  have key := h ((σ ^ k)⁻¹ a) b (by rw [hi]; exact hab)
  rw [hi] at key
  refine absurd key (not_lt.mpr (le_of_eq ?_))
  unfold logit
  refine Finset.sum_congr rfl fun c hc => ?_
  have hc' : c < N.B := Finset.mem_range.mp hc
  have : sgn (a : ℕ) c = sgn (b : ℕ) c := by
    simp [sgn, a, b, hc'.ne']
  rw [this]

/-- Powers that agree in their last `K` bits give the network the same input, hence the same answers. -/
theorem logit_congr_mod (N : Net) {n : ℕ} (σ : Equiv.Perm (Fin n)) {k k' : ℕ}
    (h : k % 2 ^ N.K = k' % 2 ^ N.K) (i j : Fin n) : N.logit σ k i j = N.logit σ k' i j := by
  have he : N.embed σ k = N.embed σ k' := by
    funext i c
    unfold embed
    split_ifs with h1 h2 h3 h4 <;> try rfl
    have hc : c - 3 * N.B < N.K := by omega
    have t : ∀ q : ℕ, q.testBit (c - 3 * N.B) = (q % 2 ^ N.K).testBit (c - 3 * N.B) := by
      intro q; simp [Nat.testBit_mod_two_pow, hc]
    simp only [sgn]; rw [t k, t k', h]
  unfold logit run; rw [he]

/-- If `σ ^ (2 ^ K)` moves some item, no weights are right on `σ` for both `k = 0` and `k = 2 ^ K`. -/
theorem not_correct_both (N : Net) {n : ℕ} (σ : Equiv.Perm (Fin n)) (i : Fin n)
    (h : (σ ^ (2 ^ N.K)) i ≠ i) : ¬ (N.Correct σ 0 ∧ N.Correct σ (2 ^ N.K)) := by
  rintro ⟨h0, h1⟩
  have e := N.logit_congr_mod σ (k := 0) (k' := 2 ^ N.K) (by simp) i
  have a := h0 i ((σ ^ (2 ^ N.K)) i) (by simpa using h)
  have b := h1 i i (Ne.symm h)
  simp only [pow_zero, Equiv.Perm.coe_one, id_eq] at a
  rw [e, e] at a
  exact absurd a (not_lt.mpr b.le)

end PermPower.Net
#print axioms PermPower.Net.not_correct_of_lt
#print axioms PermPower.Net.not_correct_both
