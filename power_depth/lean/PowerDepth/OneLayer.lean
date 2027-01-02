import Mathlib

/-!
# One attention layer, with no symmetry assumption

A one-layer attention network reads a permutation `σ` of `Fin n`.  Token `i` holds the pair
`(i, σ i)`, and outputs `out i (σ i) (∑ j, msg i (σ i) j (σ j))`.  The tables `msg` and `out`
are arbitrary: no equivariance, no locality, no bound on computation.  The only resource
is the number of different values the aggregated sum can take.

* `factorial_le_card`: computing `σ ^ k` at even a single token `i`, for any `3 ≤ k ≤ n`,
  needs `(n - k)! ≤ |E|`, that is `n log n - O(n)` nats per token for fixed `k`.
* `exists_layer_all_powers`: `E = Fin n → ZMod n`, with `|E| = n ^ n`, suffices for every `k`.
* `exists_layer_square`: `E = ZMod n` suffices for `k = 2`;
  `pred_le_card_of_square`: and `n - 1 ≤ |E|` is needed.
* `SoftmaxLayer.factorial_le`: the lower bound for multi-head softmax attention with integer
  (fixed-point) unnormalised weights and values.

Idea of the lower bound.  Restrict to `n`-cycles `ρ 0 → ρ 1 → ρ 2 → ⋯` with `ρ 0 = i` and
`ρ 0, …, ρ (k-1)` fixed.  Swapping the images of `ρ 1` and `ρ q` short-cuts the cycle, so that
token `i` now has to output `ρ (q + k - 1)`.  The swap changes the sum by an amount that depends
only on `ρ 1, ρ 2, ρ q, ρ (q + 1)`, all of them earlier than `ρ (q + k - 1)` because `3 ≤ k`.
So the one sum for the original cycle reveals `ρ` entry by entry.
-/

open Finset Equiv
open scoped Nat

namespace PowerDepth.OneLayer

/-- A one-layer attention network on permutations of `Fin n`, aggregating in the group `E`. -/
structure Layer (n : ℕ) (E : Type*) where
  /-- `msg i a j b`: what token `j` (holding `σ j = b`) sends to token `i` (holding `σ i = a`),
  attention weight included. -/
  msg : Fin n → Fin n → Fin n → Fin n → E
  /-- The readout at token `i`, given `σ i` and the aggregated sum. -/
  out : Fin n → Fin n → E → Fin n

namespace Layer

variable {n : ℕ} {E : Type*} [AddCommGroup E]

/-- The aggregated sum received by token `i`. -/
def agg (N : Layer n E) (i : Fin n) (σ : Perm (Fin n)) : E := ∑ j, N.msg i (σ i) j (σ j)

/-- The output of token `i`. -/
def run (N : Layer n E) (i : Fin n) (σ : Perm (Fin n)) : Fin n := N.out i (σ i) (N.agg i σ)

/-- The network outputs `σ ^ k` at token `i`, for every permutation. -/
def ComputesAt (N : Layer n E) (k : ℕ) (i : Fin n) : Prop :=
  ∀ σ : Perm (Fin n), N.run i σ = (σ ^ k) i

/-- The network outputs `σ ^ k` at every token, for every permutation. -/
def Computes (N : Layer n E) (k : ℕ) : Prop := ∀ i, N.ComputesAt k i

end Layer

section Lower

variable {n : ℕ} {E : Type*} [AddCommGroup E]

/-- Swapping two images changes the sum by an amount that depends only on those two tokens. -/
lemma sum_mul_swap (g : Fin n → Fin n → E) (σ : Perm (Fin n)) (a b : Fin n) :
    ∑ j, g j ((σ * swap a b) j)
      = ∑ j, g j (σ j) + (g a (σ b) + g b (σ a) - g a (σ a) - g b (σ b)) := by
  rcases eq_or_ne a b with rfl | hab
  · simp
  · rw [← sub_eq_iff_eq_add', ← Finset.sum_sub_distrib,
      ← Finset.sum_subset (Finset.subset_univ {a, b}), Finset.sum_pair hab]
    · simp only [Perm.mul_apply, swap_apply_left, swap_apply_right]
      abel
    · intro j _ hj
      simp only [Finset.mem_insert, Finset.mem_singleton, not_or] at hj
      simp [swap_apply_of_ne_of_ne hj.1 hj.2]

/-- `r` moves every position but the last one step to the right. -/
def IsShift (r : Perm (Fin n)) : Prop :=
  ∀ (p : ℕ) (h : p + 1 < n), r ⟨p, by omega⟩ = ⟨p + 1, h⟩

lemma exists_isShift (n : ℕ) : ∃ r : Perm (Fin n), IsShift r := by
  cases n with
  | zero => exact ⟨1, fun p h => by omega⟩
  | succ N => exact ⟨finRotate (N + 1), fun p h => finRotate_of_lt (by omega)⟩

/-- The cycle that visits `ρ 0, ρ 1, ρ 2, …` in this order. -/
def cyc (r ρ : Perm (Fin n)) : Perm (Fin n) := ρ * r * ρ⁻¹

lemma cyc_apply {r : Perm (Fin n)} (hr : IsShift r) (ρ : Perm (Fin n)) (p : ℕ) (h : p + 1 < n) :
    cyc r ρ (ρ ⟨p, by omega⟩) = ρ ⟨p + 1, h⟩ := by
  simp [cyc, hr p h]

/-- The cycle with the images of `ρ 1` and `ρ q` swapped. -/
def cut (r ρ : Perm (Fin n)) (h1 : 1 < n) (q : ℕ) (hq : q < n) : Perm (Fin n) :=
  cyc r ρ * swap (ρ ⟨1, h1⟩) (ρ ⟨q, hq⟩)

lemma cut_zero {r : Perm (Fin n)} (hr : IsShift r) (ρ : Perm (Fin n)) (h1 : 1 < n)
    {q : ℕ} (hq : q < n) (hq1 : 1 ≤ q) :
    cut r ρ h1 q hq (ρ ⟨0, by omega⟩) = ρ ⟨1, h1⟩ := by
  rw [cut, Perm.mul_apply, swap_apply_of_ne_of_ne, cyc_apply hr ρ 0 h1]
  · exact fun h => by simpa using ρ.injective h
  · exact fun h => by have := congrArg Fin.val (ρ.injective h); simp at this; omega

lemma cut_one {r : Perm (Fin n)} (hr : IsShift r) (ρ : Perm (Fin n)) (h1 : 1 < n)
    {q : ℕ} (hq : q + 1 < n) :
    cut r ρ h1 q (by omega) (ρ ⟨1, h1⟩) = ρ ⟨q + 1, hq⟩ := by
  rw [cut, Perm.mul_apply, swap_apply_left, cyc_apply hr ρ q hq]

lemma cut_far {r : Perm (Fin n)} (hr : IsShift r) (ρ : Perm (Fin n)) (h1 : 1 < n)
    {q : ℕ} (hq1 : 1 ≤ q) {p : ℕ} (hqp : q < p) (hp : p + 1 < n) :
    cut r ρ h1 q (by omega) (ρ ⟨p, by omega⟩) = ρ ⟨p + 1, hp⟩ := by
  rw [cut, Perm.mul_apply, swap_apply_of_ne_of_ne, cyc_apply hr ρ p hp]
  · exact fun h => by have := congrArg Fin.val (ρ.injective h); simp at this; omega
  · exact fun h => by have := congrArg Fin.val (ρ.injective h); simp at this; omega

/-- After the swap, `t + 2` steps from `ρ 0` lead to `ρ (q + 1 + t)`. -/
lemma cut_pow {r : Perm (Fin n)} (hr : IsShift r) (ρ : Perm (Fin n)) (h1 : 1 < n)
    {q : ℕ} (hq1 : 1 ≤ q) (t : ℕ) (ht : q + 1 + t < n) :
    (cut r ρ h1 q (by omega) ^ (t + 2)) (ρ ⟨0, by omega⟩) = ρ ⟨q + 1 + t, ht⟩ := by
  induction t with
  | zero =>
    rw [zero_add, pow_two, Perm.mul_apply, cut_zero hr ρ h1 (by omega) hq1,
      cut_one hr ρ h1 (by omega)]
  | succ t ih =>
    rw [show t + 1 + 2 = (t + 2) + 1 by ring, pow_succ', Perm.mul_apply, ih (by omega),
      cut_far hr ρ h1 hq1 (by omega) (by omega)]
    rfl

/-- The decoding step: the sum for the cycle determines the whole order of the cycle. -/
lemma decode (N : Layer n E) {k : ℕ} (hk : 3 ≤ k) (hkn : k ≤ n) {i : Fin n}
    (hN : N.ComputesAt k i) {r : Perm (Fin n)} (hr : IsShift r) (ρ ρ' : Perm (Fin n))
    (h0 : ρ ⟨0, by omega⟩ = i) (hagree : ∀ (p : ℕ) (h : p < k), ρ ⟨p, by omega⟩ = ρ' ⟨p, by omega⟩)
    (hsum : N.agg i (cyc r ρ) = N.agg i (cyc r ρ')) : ρ = ρ' := by
  have h1 : 1 < n := by omega
  suffices H : ∀ (p : ℕ) (h : p < n), ρ ⟨p, h⟩ = ρ' ⟨p, h⟩ from Equiv.ext fun p => H p.1 p.2
  have h0' : ρ' ⟨0, by omega⟩ = i := by rw [← hagree 0 (by omega), h0]
  have e1 := hagree 1 (by omega)
  have e2 := hagree 2 (by omega)
  intro p
  induction p using Nat.strong_induction_on with
  | _ p ih =>
  intro hp
  rcases lt_or_ge p k with hpk | hpk
  · exact hagree p hpk
  obtain ⟨t, rfl⟩ : ∃ t, k = t + 2 := ⟨k - 2, by omega⟩
  obtain ⟨q, rfl⟩ : ∃ q, p = q + 1 + t := ⟨p - 1 - t, by omega⟩
  have hq1 : 1 ≤ q := by omega
  have eq0 := ih q (by omega) (by omega)
  have eq1 := ih (q + 1) (by omega) (by omega)
  -- the value held by token `i`
  have c0 : cyc r ρ i = ρ ⟨1, h1⟩ := by rw [← h0]; exact cyc_apply hr ρ 0 h1
  have c0' : cyc r ρ' i = ρ ⟨1, h1⟩ := by rw [← h0', e1]; exact cyc_apply hr ρ' 0 h1
  have d0 : cut r ρ h1 q (by omega) i = ρ ⟨1, h1⟩ := by
    have := cut_zero hr ρ h1 (q := q) (by omega) hq1
    rwa [h0] at this
  have d0' : cut r ρ' h1 q (by omega) i = ρ ⟨1, h1⟩ := by
    have := cut_zero hr ρ' h1 (q := q) (by omega) hq1
    rwa [h0', ← e1] at this
  -- the sums after the swap agree as well
  have key : N.agg i (cut r ρ h1 q (by omega)) = N.agg i (cut r ρ' h1 q (by omega)) := by
    unfold Layer.agg at hsum ⊢
    rw [c0, c0'] at hsum
    rw [d0, d0']
    unfold cut
    rw [sum_mul_swap, sum_mul_swap, hsum, cyc_apply hr ρ 1 (by omega), cyc_apply hr ρ' 1 (by omega),
      cyc_apply hr ρ q (by omega), cyc_apply hr ρ' q (by omega), e1, e2, eq0, eq1]
  have o := hN (cut r ρ h1 q (by omega))
  have o' := hN (cut r ρ' h1 q (by omega))
  unfold Layer.run at o o'
  rw [d0, key] at o
  rw [d0', o] at o'
  have w := cut_pow hr ρ h1 hq1 t hp
  have w' := cut_pow hr ρ' h1 hq1 t hp
  rw [h0] at w
  rw [h0'] at w'
  rw [← w, ← w', o']

/-- **Lower bound, any group.**  If one layer outputs `σ ^ k` at the single token `i`, for all `σ`,
with `3 ≤ k ≤ n`, then its sum takes at least `(n - k)!` different values. -/
theorem factorial_le_card_of_agg_mem (N : Layer n E) {k : ℕ} (hk : 3 ≤ k) (hkn : k ≤ n)
    (i : Fin n) (hN : N.ComputesAt k i) (S : Finset E) (hS : ∀ σ, N.agg i σ ∈ S) :
    (n - k)! ≤ S.card := by
  obtain ⟨m, rfl⟩ : ∃ m, n = k + m := ⟨n - k, by omega⟩
  obtain ⟨r, hr⟩ := exists_isShift (k + m)
  let ext : Perm (Fin m) → Perm (Fin (k + m)) := fun τ =>
    finSumFinEquiv.permCongr (Equiv.sumCongr (Equiv.refl (Fin k)) τ)
  let z : Fin (k + m) := ⟨0, by omega⟩
  let R : Perm (Fin m) → Perm (Fin (k + m)) := fun τ => swap z i * ext τ
  have hlow : ∀ τ (p : ℕ) (h : p < k), ext τ ⟨p, by omega⟩ = ⟨p, by omega⟩ := by
    intro τ p h
    have : (⟨p, by omega⟩ : Fin (k + m)) = finSumFinEquiv (Sum.inl ⟨p, h⟩) := by
      simp
    rw [this]
    simp only [ext, Equiv.permCongr_apply, Equiv.symm_apply_apply]
    rfl
  have hinj : Function.Injective R := by
    intro τ τ' h
    have h' : ext τ = ext τ' := mul_left_cancel h
    have h'' := finSumFinEquiv.permCongr.injective h'
    ext x
    have := congrArg (fun e : Perm (Fin k ⊕ Fin m) => e (Sum.inr x)) h''
    simpa using congrArg Fin.val (Sum.inr_injective this)
  have hF : Function.Injective fun τ => N.agg i (cyc r (R τ)) := by
    intro τ τ' h
    refine hinj (decode N hk hkn hN hr (R τ) (R τ') ?_ ?_ h)
    · change swap z i (ext τ ⟨0, _⟩) = i
      rw [hlow τ 0 (by omega)]
      exact swap_apply_left _ _
    · intro p hp
      change swap z i (ext τ _) = swap z i (ext τ' _)
      rw [hlow τ p hp, hlow τ' p hp]
  have := Finset.card_le_card_of_injOn (s := (Finset.univ : Finset (Perm (Fin m))))
    (fun τ => N.agg i (cyc r (R τ))) (fun τ _ => hS _) hF.injOn
  simpa [Fintype.card_perm] using this

/-- **Lower bound, finite group.**  One layer that outputs `σ ^ k` at the single token `i`,
for all `σ`, with `3 ≤ k ≤ n`, needs `(n - k)! ≤ |E|`. -/
theorem factorial_le_card [Fintype E] (N : Layer n E) {k : ℕ} (hk : 3 ≤ k) (hkn : k ≤ n)
    (i : Fin n) (hN : N.ComputesAt k i) : (n - k)! ≤ Fintype.card E := by
  simpa using factorial_le_card_of_agg_mem N hk hkn i hN Finset.univ fun _ => Finset.mem_univ _

/-- The case `k = 3`. -/
theorem factorial_le_card_cube [Fintype E] (hn : 3 ≤ n) (N : Layer n E) (i : Fin n)
    (hN : ∀ σ : Perm (Fin n), N.run i σ = (σ ^ 3) i) : (n - 3)! ≤ Fintype.card E :=
  factorial_le_card N le_rfl hn i hN

/-- The lower bound in nats: `(n - k) log (n - k) - (n - k) ≤ log |E|`. -/
theorem log_card_ge [Fintype E] (N : Layer n E) {k : ℕ} (hk : 3 ≤ k) (hkn : k ≤ n)
    (i : Fin n) (hN : N.ComputesAt k i) :
    ((n - k : ℕ) : ℝ) * Real.log (n - k : ℕ) - (n - k : ℕ) ≤ Real.log (Fintype.card E) := by
  have h := factorial_le_card N hk hkn i hN
  generalize n - k = m at h ⊢
  have hf : (0 : ℝ) < (m ! : ℝ) := by exact_mod_cast m.factorial_pos
  have h2 : Real.log (m ! : ℝ) ≤ Real.log (Fintype.card E) :=
    Real.log_le_log hf (by exact_mod_cast h)
  refine le_trans ?_ h2
  rcases Nat.eq_zero_or_pos m with rfl | hm
  · simp
  have hm' : (0 : ℝ) < m := by exact_mod_cast hm
  have h3 := Real.log_le_log (by positivity) (Real.pow_div_factorial_le_exp (m : ℝ) hm'.le m)
  rw [Real.log_exp, Real.log_div (by positivity) hf.ne', Real.log_pow] at h3
  linarith

/-- The same in bits: a state of `B` bits needs `(n - k) (log₂ (n - k) - log₂ e) ≤ B`. -/
theorem bits_ge [Fintype E] (N : Layer n E) {k : ℕ} (hk : 3 ≤ k) (hkn : k ≤ n)
    (i : Fin n) (hN : N.ComputesAt k i) {B : ℕ} (hB : Fintype.card E ≤ 2 ^ B) :
    ((n - k : ℕ) : ℝ) * (Real.logb 2 (n - k : ℕ) - Real.logb 2 (Real.exp 1)) ≤ B := by
  have h := log_card_ge N hk hkn i hN
  have hE : (0 : ℝ) < Fintype.card E := by exact_mod_cast Fintype.card_pos
  have h2 : Real.log (Fintype.card E) ≤ B * Real.log 2 := by
    rw [← Real.log_pow]
    exact Real.log_le_log hE (by exact_mod_cast hB)
  have hl : (0 : ℝ) < Real.log 2 := Real.log_pos one_lt_two
  rw [Real.logb, Real.logb, Real.log_exp, ← sub_div, ← mul_div_assoc, div_le_iff₀ hl]
  linarith

/-- For `k = 2` the requirement is only `n - 1 ≤ |E|`. -/
theorem pred_le_card_of_square [Fintype E] (hn : 2 ≤ n) (N : Layer n E) (i : Fin n)
    (hN : N.ComputesAt 2 i) : n - 1 ≤ Fintype.card E := by
  have : Nontrivial (Fin n) := Fin.nontrivial_iff_two_le.2 hn
  obtain ⟨c, hc⟩ := exists_ne i
  have hi : ∀ x, x ≠ c → (swap i x * swap i c) i = c := fun x hx => by
    rw [Perm.mul_apply, swap_apply_left, swap_apply_of_ne_of_ne hc hx.symm]
  have hcx : ∀ x, (swap i x * swap i c) c = x := fun x => by simp
  have hinj : Set.InjOn (fun x => N.agg i (swap i x * swap i c))
      (Finset.univ.erase c : Finset (Fin n)) := by
    intro x hx y hy h
    have hx := hi x (Finset.ne_of_mem_erase hx)
    have hy := hi y (Finset.ne_of_mem_erase hy)
    have ox := hN (swap i x * swap i c)
    have oy := hN (swap i y * swap i c)
    unfold Layer.run at ox oy
    simp only at h
    rw [hx, pow_two, Perm.mul_apply, hx, hcx, h] at ox
    rw [hy, pow_two, Perm.mul_apply, hy, hcx] at oy
    exact ox.symm.trans oy
  have := Finset.card_le_card_of_injOn (t := (Finset.univ : Finset E)) _
    (fun _ _ => Finset.mem_univ _) hinj
  simpa using this

end Lower

section Upper

/-- One layer with a table-sized state: it copies all of `σ`, then iterates it `k` times. -/
def tableLayer (n k : ℕ) [NeZero n] : Layer n (Fin n → ZMod n) where
  msg _ _ j b := Pi.single j ((b : ℕ) : ZMod n)
  out i _ e := (fun j => (⟨(e j).val, ZMod.val_lt _⟩ : Fin n))^[k] i

/-- One layer that sends the single value `σ (σ i)`. -/
def squareLayer (n : ℕ) [NeZero n] : Layer n (ZMod n) where
  msg _ a j b := if j = a then ((b : ℕ) : ZMod n) else 0
  out _ _ e := ⟨e.val, ZMod.val_lt _⟩

theorem tableLayer_computes (n k : ℕ) [NeZero n] : (tableLayer n k).Computes k := by
  intro i σ
  have h : (tableLayer n k).agg i σ = fun j => ((σ j : ℕ) : ZMod n) :=
    Finset.univ_sum_single fun j => ((σ j : ℕ) : ZMod n)
  have h2 : (fun j => (⟨(((σ j : ℕ) : ZMod n)).val, ZMod.val_lt _⟩ : Fin n)) = σ := by
    funext j
    exact Fin.ext (ZMod.val_cast_of_lt (σ j).2)
  unfold Layer.run
  rw [h]
  change (fun j => (⟨(((σ j : ℕ) : ZMod n)).val, ZMod.val_lt _⟩ : Fin n))^[k] i = _
  rw [h2, Perm.iterate_eq_pow]

theorem squareLayer_computes (n : ℕ) [NeZero n] : (squareLayer n).Computes 2 := by
  intro i σ
  have h : (squareLayer n).agg i σ = ((σ (σ i) : ℕ) : ZMod n) := by
    simp [Layer.agg, squareLayer]
  unfold Layer.run
  rw [h, pow_two]
  exact Fin.ext (ZMod.val_cast_of_lt (σ (σ i)).2)

/-- **Upper bound, every power.**  A group with `n ^ n` elements suffices for every `k`. -/
theorem exists_layer_all_powers (n k : ℕ) [NeZero n] :
    Fintype.card (Fin n → ZMod n) = n ^ n ∧ ∃ N : Layer n (Fin n → ZMod n), N.Computes k :=
  ⟨by simp [ZMod.card], tableLayer n k, tableLayer_computes n k⟩

/-- **Upper bound, the square.**  A group with `n` elements suffices for `k = 2`. -/
theorem exists_layer_square (n : ℕ) [NeZero n] :
    Fintype.card (ZMod n) = n ∧ ∃ N : Layer n (ZMod n), N.Computes 2 :=
  ⟨ZMod.card n, squareLayer n, squareLayer_computes n⟩

/-- **The jump from 2 to 3.**  `n` states are enough for the square; for every `k` with
`3 ≤ k ≤ n`, `n ^ n` states are enough and fewer than `(n - k)!` states are never enough. -/
theorem one_layer_threshold (n : ℕ) [NeZero n] :
    (∃ N : Layer n (ZMod n), N.Computes 2) ∧
    ∀ k, 3 ≤ k → k ≤ n →
      (∃ N : Layer n (Fin n → ZMod n), N.Computes k) ∧
      ∀ (E : Type) [AddCommGroup E] [Fintype E], Fintype.card E < (n - k)! →
        ∀ (N : Layer n E) (i : Fin n), ¬ N.ComputesAt k i :=
  ⟨(exists_layer_square n).2, fun k hk hkn => ⟨(exists_layer_all_powers n k).2,
    fun _ _ _ hE N i hN => absurd (factorial_le_card N hk hkn i hN) (not_le.2 hE)⟩⟩

end Upper

section Softmax

/-- Multi-head softmax attention with fixed-point numbers: `H` heads of value dimension `d`.
`w` is the unnormalised weight (the fixed-point value of `exp score`) and `v` the value, both
integers after clearing the common denominator.  Both may depend on everything the receiving
and the sending token hold. -/
structure SoftmaxLayer (n H d : ℕ) where
  w : Fin n → Fin n → Fin H → Fin n → Fin n → ℕ
  v : Fin n → Fin n → Fin H → Fin n → Fin n → Fin d → ℤ
  out : Fin n → Fin n → (Fin H → Fin d → ℝ) → Fin n

namespace SoftmaxLayer

variable {n H d : ℕ}

/-- The output of token `i`: normalise the weights, average the values, read out. -/
noncomputable def run (A : SoftmaxLayer n H d) (i : Fin n) (σ : Perm (Fin n)) : Fin n :=
  A.out i (σ i) fun h t =>
    ∑ j, ((A.w i (σ i) h j (σ j) : ℝ) / ∑ l, (A.w i (σ i) h l (σ l) : ℝ))
      * (A.v i (σ i) h j (σ j) t : ℝ)

/-- The same network as a `Layer`: the sums of `(w * v, w)` over all heads. -/
noncomputable def toLayer (A : SoftmaxLayer n H d) : Layer n (Fin H → (Fin d → ℤ) × ℤ) where
  msg i a j b h := (fun t => (A.w i a h j b : ℤ) * A.v i a h j b t, (A.w i a h j b : ℤ))
  out i a e := A.out i a fun h t => ((e h).1 t : ℝ) / ((e h).2 : ℝ)

lemma agg_fst (A : SoftmaxLayer n H d) (i : Fin n) (σ : Perm (Fin n)) (h : Fin H) (t : Fin d) :
    (A.toLayer.agg i σ h).1 t = ∑ j, (A.w i (σ i) h j (σ j) : ℤ) * A.v i (σ i) h j (σ j) t := by
  simp [Layer.agg, toLayer, Finset.sum_apply, Prod.fst_sum]

lemma agg_snd (A : SoftmaxLayer n H d) (i : Fin n) (σ : Perm (Fin n)) (h : Fin H) :
    (A.toLayer.agg i σ h).2 = ∑ j, (A.w i (σ i) h j (σ j) : ℤ) := by
  simp [Layer.agg, toLayer, Finset.sum_apply, Prod.snd_sum]

/-- **Bridge.**  Fixed-point softmax attention is a `Layer`. -/
theorem toLayer_run (A : SoftmaxLayer n H d) (i : Fin n) (σ : Perm (Fin n)) :
    A.toLayer.run i σ = A.run i σ := by
  change A.out i (σ i) (fun h t => ((A.toLayer.agg i σ h).1 t : ℝ) / ((A.toLayer.agg i σ h).2 : ℝ))
    = A.out i (σ i) _
  congr 1
  funext h t
  rw [agg_fst, agg_snd]
  push_cast
  rw [Finset.sum_div]
  exact Finset.sum_congr rfl fun j _ => by ring

/-- **Lower bound for fixed-point softmax attention.**  With weights in `[0, W]` and values in
`[-U, U]`, computing `σ ^ k` at a single token, `3 ≤ k ≤ n`, needs
`(n - k)! ≤ ((2 n W U + 1) ^ d (n W + 1)) ^ H`. -/
theorem factorial_le (A : SoftmaxLayer n H d) {W U : ℕ}
    (hw : ∀ i a h j b, A.w i a h j b ≤ W) (hv : ∀ i a h j b t, |A.v i a h j b t| ≤ U)
    {k : ℕ} (hk : 3 ≤ k) (hkn : k ≤ n) (i : Fin n)
    (hA : ∀ σ : Perm (Fin n), A.run i σ = (σ ^ k) i) :
    (n - k)! ≤ ((2 * (n * (W * U)) + 1) ^ d * (n * W + 1)) ^ H := by
  let S : Finset (Fin H → (Fin d → ℤ) × ℤ) := Fintype.piFinset fun _ =>
    (Fintype.piFinset fun _ : Fin d =>
      Finset.Icc (-((n * (W * U) : ℕ) : ℤ)) ((n * (W * U) : ℕ) : ℤ)) ×ˢ
      Finset.Icc (0 : ℤ) ((n * W : ℕ) : ℤ)
  have hS : ∀ σ, A.toLayer.agg i σ ∈ S := by
    intro σ
    simp only [S, Fintype.mem_piFinset, Finset.mem_product, Finset.mem_Icc]
    refine fun h => ⟨fun t => ?_, ?_, ?_⟩
    · rw [agg_fst, ← abs_le]
      refine (Finset.abs_sum_le_sum_abs _ _).trans ?_
      refine (Finset.sum_le_card_nsmul _ _ ((W * U : ℕ) : ℤ) fun j _ => ?_).trans (by simp)
      rw [abs_mul, Nat.abs_cast, Nat.cast_mul]
      exact mul_le_mul (by exact_mod_cast hw _ _ _ _ _) (hv _ _ _ _ _ _) (abs_nonneg _)
        (by positivity)
    · rw [agg_snd]
      exact Finset.sum_nonneg fun j _ => by positivity
    · rw [agg_snd]
      refine (Finset.sum_le_card_nsmul _ _ (W : ℤ) fun j _ => ?_).trans (by simp)
      exact_mod_cast hw _ _ _ _ _
  have hcard : S.card = ((2 * (n * (W * U)) + 1) ^ d * (n * W + 1)) ^ H := by
    have e1 : (((n * (W * U) : ℕ) : ℤ) + 1 - -((n * (W * U) : ℕ) : ℤ)).toNat
        = 2 * (n * (W * U)) + 1 := by omega
    have e2 : (((n * W : ℕ) : ℤ) + 1 - 0).toNat = n * W + 1 := by omega
    simp only [S, Fintype.card_piFinset, Finset.card_product, Int.card_Icc, e1, e2,
      Finset.prod_const, Finset.card_univ, Fintype.card_fin]
  rw [← hcard]
  exact factorial_le_card_of_agg_mem A.toLayer hk hkn i
    (fun σ => (A.toLayer_run i σ).trans (hA σ)) S hS

end SoftmaxLayer

end Softmax

end PowerDepth.OneLayer
