import PowerDepth.Lower

/-!
# Where the law stops

1. `pair_sums_one_layer`: if the summed messages may have one entry per *pair* of names, one symmetric layer computes every
   power. So "first-order sums" is exactly the assumption that carries the law.
2. `loop_needs_bits`: a finite family of networks (for example all looped networks with `P` parameters of `B` bits) covers
   at most as many powers as it has members. A looped block of fixed size and precision therefore needs the power `k`,
   about `log k` bits, from its prompt or its weights; no fixed block can do all powers.
-/

open Equiv Finset

namespace PowerDepth

/-- Like `AttnNet` (one layer, no blanks) but messages have one entry per pair of names. -/
structure PairNet (n : ℕ) where
  X : Type
  [act : MulAction (Perm (Fin n)) X]
  embed : Fin n → Fin n → X
  msg : X → X → Fin n → Fin n → ℝ
  logit : X → (Fin n → Fin n → ℝ) → Fin n → ℝ
  embed_equiv : ∀ (g : Perm (Fin n)) i a, embed (g i) (g a) = g • embed i a
  msg_equiv : ∀ (g : Perm (Fin n)) x y r c, msg (g • x) (g • y) (g r) (g c) = msg x y r c
  logit_equiv : ∀ (g : Perm (Fin n)) x M s, logit (g • x) (fun r c => M (g⁻¹ r) (g⁻¹ c)) (g s) = logit x M s

attribute [instance] PairNet.act

/-- One layer: sum the messages, read the logits. -/
def PairNet.Computes {n : ℕ} (N : PairNet n) (k : ℕ) : Prop :=
  ∀ (σ : Perm (Fin n)) (i s : Fin n), s ≠ (σ ^ k) i →
    N.logit (N.embed i (σ i)) (∑ j, N.msg (N.embed i (σ i)) (N.embed j (σ j))) s <
    N.logit (N.embed i (σ i)) (∑ j, N.msg (N.embed i (σ i)) (N.embed j (σ j))) ((σ ^ k) i)

/-- Entry `(i, s)` of the `k`-th power of a matrix of pair entries. -/
def walk {n : ℕ} (M : Fin n → Fin n → ℝ) : ℕ → Fin n → Fin n → ℝ
  | 0, i, s => if i = s then 1 else 0
  | k + 1, i, s => ∑ r, walk M k i r * M r s

lemma walk_rename {n : ℕ} (g : Perm (Fin n)) (M : Fin n → Fin n → ℝ) (k : ℕ) (i s : Fin n) :
    walk (fun r c => M (g⁻¹ r) (g⁻¹ c)) k (g i) (g s) = walk M k i s := by
  induction k generalizing s with
  | zero => simp [walk]
  | succ k ih =>
    simp only [walk]
    rw [← Equiv.sum_comp g]
    refine Finset.sum_congr rfl fun r _ => ?_
    rw [ih]; simp

lemma walk_perm {n : ℕ} (σ : Perm (Fin n)) (k : ℕ) (i s : Fin n) :
    walk (fun r c => if c = σ r then 1 else 0) k i s = if s = (σ ^ k) i then 1 else 0 := by
  induction k generalizing s with
  | zero => simp [walk, eq_comm]
  | succ k ih =>
    simp only [walk, ih, pow_succ', Perm.mul_apply]
    rw [Finset.sum_eq_single ((σ ^ k) i) (fun r _ hr => by simp [hr]) (by simp)]
    simp

/-- With pair-indexed sums one symmetric layer computes every power, for every size. -/
theorem pair_sums_one_layer (n k : ℕ) : ∃ N : PairNet n, N.Computes k := by
  let act : MulAction (Perm (Fin n)) (Fin n × Fin n) := inferInstance
  refine ⟨{ X := Fin n × Fin n
            embed := fun i a => (i, a)
            msg := fun _ y r c => if r = y.1 ∧ c = y.2 then 1 else 0
            logit := fun x M s => walk M k x.1 s
            embed_equiv := fun g i a => rfl
            msg_equiv := fun g x y r c => by simp
            logit_equiv := fun g x M s => walk_rename g M k x.1 s }, ?_⟩
  intro σ i s hs
  have hM : (∑ j, fun r c => if r = j ∧ c = σ j then (1 : ℝ) else 0) = fun r c => if c = σ r then 1 else 0 := by
    funext r c
    simp only [Finset.sum_apply]
    rw [Finset.sum_eq_single r (fun j _ hj => by simp [Ne.symm hj]) (by simp)]
    simp
  dsimp only
  rw [hM, walk_perm, walk_perm]
  simp [hs]

/-- If finitely many networks, each with its own number of layers, are to compute all powers `1 ≤ k ≤ K` on `n > K`
items, there must be at least `K` of them. -/
theorem loop_needs_bits {n b K : ℕ} (hn : K < n) {ι : Type} [Fintype ι] (N : ι → AttnNet n b) (L : ι → ℕ)
    (h : ∀ k, 1 ≤ k → k ≤ K → ∃ t, (N t).Computes (L t) k) : K ≤ Fintype.card ι := by
  have : NeZero n := ⟨by omega⟩
  have h' : ∀ k : Fin K, ∃ t, (N t).Computes (L t) (k + 1) := fun k => h _ (by omega) (by omega)
  choose t ht using h'
  have hinj : Function.Injective t := by
    intro k k' hkk
    have h1 := ht k
    have h2 := ht k'
    rw [← hkk] at h2
    have hpow : (AttnNet.cyc n ^ (k.1 + 1)) 0 = (AttnNet.cyc n ^ (k'.1 + 1)) 0 := by
      by_contra hne
      exact lt_asymm (h1 (AttnNet.cyc n) 0 _ (Ne.symm hne)) (h2 (AttnNet.cyc n) 0 _ hne)
    rw [AttnNet.cyc_pow, AttnNet.cyc_pow] at hpow
    have hd := AttnNet.zsmul_one_eq (n := n) (s := (k.1 + 1 : ℕ)) (t := (k'.1 + 1 : ℕ))
      (by simpa only [natCast_zsmul] using hpow)
    have := Int.eq_zero_of_abs_lt_dvd hd (by rw [abs_lt]; constructor <;> push_cast <;> omega)
    ext; push_cast at this; omega
  simpa using Fintype.card_le_of_injective t hinj

end PowerDepth
