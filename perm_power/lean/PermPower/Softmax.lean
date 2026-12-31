import Mathlib

/-!
# Softmax leakage bounds, with rational bounds the kernel can evaluate
-/

namespace PermPower

open Finset

/-- Total weight over all names of `q ^ hamming` is at most `(1 + q) ^ B`. -/
theorem sum_hamming_le {n B : ℕ} (hn : n ≤ 2 ^ B) (t : Fin n) {q : ℝ} (hq : 0 ≤ q) :
    ∑ j : Fin n, q ^ ((Finset.range B).filter
      (fun b => (j : ℕ).testBit b ≠ (t : ℕ).testBit b)).card ≤ (1 + q) ^ B := by
  classical
  set D : Fin n → Finset ℕ := fun j =>
    (Finset.range B).filter (fun b => (j : ℕ).testBit b ≠ (t : ℕ).testBit b) with hD
  have hinj : Function.Injective D := by
    intro i j hij
    apply Fin.ext
    apply Nat.eq_of_testBit_eq
    intro b
    by_cases hb : b < B
    · have h := Finset.ext_iff.mp hij b
      simp only [hD, Finset.mem_filter, Finset.mem_range, hb, true_and] at h
      revert h
      cases (i : ℕ).testBit b <;> cases (j : ℕ).testBit b <;> cases (t : ℕ).testBit b <;> simp
    · have hp : 2 ^ B ≤ 2 ^ b := Nat.pow_le_pow_right (by norm_num) (not_lt.mp hb)
      rw [Nat.testBit_lt_two_pow (lt_of_lt_of_le i.2 (hn.trans hp)),
        Nat.testBit_lt_two_pow (lt_of_lt_of_le j.2 (hn.trans hp))]
  calc ∑ j : Fin n, q ^ (D j).card
      = ∑ S ∈ Finset.univ.image D, q ^ S.card :=
        (Finset.sum_image (f := fun S : Finset ℕ => q ^ S.card) (fun a _ b _ h => hinj h)).symm
    _ ≤ ∑ S ∈ (Finset.range B).powerset, q ^ S.card := by
        apply Finset.sum_le_sum_of_subset_of_nonneg
        · intro S hS
          obtain ⟨j, _, rfl⟩ := Finset.mem_image.mp hS
          exact Finset.mem_powerset.mpr (Finset.filter_subset _ _)
        · intro _ _ _; positivity
    _ = (1 + q) ^ B := by
        have h := Finset.sum_pow_mul_eq_add_pow q 1 (Finset.range B)
        simp only [one_pow, mul_one, Finset.card_range] at h
        rw [h, add_comm]

theorem leak {n B : ℕ} (hn : n ≤ 2 ^ B) (s : Fin n → ℝ) (t : Fin n) {g N0 : ℝ} (_hg : 0 ≤ g)
    (hs : ∀ j, j ≠ t → s j ≤ s t - g * ((Finset.range B).filter
      (fun b => (j : ℕ).testBit b ≠ (t : ℕ).testBit b)).card + N0) :
    (∑ j ∈ Finset.univ.erase t, Real.exp (s j)) / (∑ j, Real.exp (s j))
      ≤ Real.exp N0 * ((1 + Real.exp (-g)) ^ B - 1) := by
  classical
  have hsum := sum_hamming_le hn t (Real.exp_pos (-g)).le
  rw [← Finset.add_sum_erase _ _ (Finset.mem_univ t)] at hsum
  simp only [ne_eq, not_true_eq_false, Finset.filter_false, Finset.card_empty, pow_zero] at hsum
  have hnum : ∑ j ∈ Finset.univ.erase t, Real.exp (s j)
      ≤ Real.exp (s t) * Real.exp N0 * ((1 + Real.exp (-g)) ^ B - 1) := by
    refine le_trans (Finset.sum_le_sum fun j hj => ?_)
      (le_trans (Finset.mul_sum _ _ (Real.exp (s t) * Real.exp N0)).symm.le
        (mul_le_mul_of_nonneg_left (le_sub_iff_add_le'.mpr hsum) (by positivity)))
    rw [← Real.exp_natCast_mul, ← Real.exp_add, ← Real.exp_add]
    apply Real.exp_le_exp.mpr
    have := hs j (Finset.ne_of_mem_erase hj)
    simp only [ne_eq] at this
    linarith
  have hden : Real.exp (s t) ≤ ∑ j, Real.exp (s j) :=
    Finset.single_le_sum (f := fun j => Real.exp (s j)) (fun _ _ => (Real.exp_pos _).le)
      (Finset.mem_univ t)
  have h1 : (0 : ℝ) ≤ (1 + Real.exp (-g)) ^ B - 1 :=
    sub_nonneg.mpr (one_le_pow₀ (by linarith [Real.exp_pos (-g)]))
  rw [div_le_iff₀ (lt_of_lt_of_le (Real.exp_pos _) hden)]
  refine hnum.trans ?_
  calc _ = Real.exp N0 * ((1 + Real.exp (-g)) ^ B - 1) * Real.exp (s t) := by ring
    _ ≤ _ := mul_le_mul_of_nonneg_left hden (by positivity)

theorem att_avg {n B : ℕ} (hn : n ≤ 2 ^ B) (s : Fin n → ℝ) (t : Fin n) {g N0 : ℝ} (hg : 0 ≤ g)
    (hs : ∀ j, j ≠ t → s j ≤ s t - g * ((Finset.range B).filter
      (fun b => (j : ℕ).testBit b ≠ (t : ℕ).testBit b)).card + N0)
    (u : Fin n → ℝ) {W : ℝ} (hW : 0 ≤ W) (hu : ∀ j, |u j - u t| ≤ W) :
    |(∑ j, Real.exp (s j) / (∑ j', Real.exp (s j')) * u j) - u t|
      ≤ W * (Real.exp N0 * ((1 + Real.exp (-g)) ^ B - 1)) := by
  classical
  have hZ : 0 < ∑ j', Real.exp (s j') :=
    Finset.sum_pos (fun _ _ => Real.exp_pos _) ⟨t, Finset.mem_univ t⟩
  have hl := leak hn s t hg hs
  set Z := ∑ j', Real.exp (s j')
  have h1 : ∑ j, Real.exp (s j) / Z = 1 := by
    rw [← Finset.sum_div]; exact div_self hZ.ne'
  have h2 : (∑ j, Real.exp (s j) / Z * u j) - u t
      = ∑ j ∈ Finset.univ.erase t, Real.exp (s j) / Z * (u j - u t) := by
    have h3 : (∑ j, Real.exp (s j) / Z * u j) - u t
        = ∑ j, Real.exp (s j) / Z * (u j - u t) := by
      simp only [mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul, h1, one_mul]
    rw [h3, ← Finset.add_sum_erase _ _ (Finset.mem_univ t)]
    simp
  rw [h2]
  calc _ ≤ ∑ j ∈ Finset.univ.erase t, |Real.exp (s j) / Z * (u j - u t)| :=
        Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ j ∈ Finset.univ.erase t, W * (Real.exp (s j) / Z) := by
        refine Finset.sum_le_sum fun j _ => ?_
        have hp : 0 ≤ Real.exp (s j) / Z := by positivity
        rw [abs_mul, abs_of_nonneg hp, mul_comm]
        exact mul_le_mul_of_nonneg_right (hu j) hp
    _ = W * ((∑ j ∈ Finset.univ.erase t, Real.exp (s j)) / Z) := by
        rw [← Finset.mul_sum, Finset.sum_div]
    _ ≤ _ := mul_le_mul_of_nonneg_left hl hW

theorem att_junk {n : ℕ} (hn : 0 < n) (s u : Fin n → ℝ) {U : ℝ} (hu : ∀ j, |u j| ≤ U) :
    |∑ j, Real.exp (s j) / (∑ j', Real.exp (s j')) * u j| ≤ U := by
  have hZ : 0 < ∑ j', Real.exp (s j') :=
    Finset.sum_pos (fun _ _ => Real.exp_pos _) ⟨⟨0, hn⟩, Finset.mem_univ _⟩
  set Z := ∑ j', Real.exp (s j')
  calc _ ≤ ∑ j, |Real.exp (s j) / Z * u j| := Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ j, Real.exp (s j) / Z * U := by
        refine Finset.sum_le_sum fun j _ => ?_
        have hp : 0 ≤ Real.exp (s j) / Z := by positivity
        rw [abs_mul, abs_of_nonneg hp]
        exact mul_le_mul_of_nonneg_left (hu j) hp
    _ = U := by rw [← Finset.sum_mul, ← Finset.sum_div, div_self hZ.ne', one_mul]

/-- `a / b` rounded up to a multiple of `2^-100`. -/
def roundUp (a b : ℕ) : ℚ := ((a * 2 ^ 100 / b + 1 : ℕ) : ℚ) / ((2 ^ 100 : ℕ) : ℚ)

theorem le_roundUp (a : ℕ) {b : ℕ} (hb : 0 < b) : (a : ℝ) / b ≤ (roundUp a b : ℝ) := by
  have hb' : (0 : ℝ) < b := by exact_mod_cast hb
  have h : a * 2 ^ 100 ≤ (a * 2 ^ 100 / b + 1) * b := by
    have := Nat.lt_div_mul_add (a := a * 2 ^ 100) hb
    rw [add_mul, one_mul]; exact this.le
  have h' : (a : ℝ) * ((2 ^ 100 : ℕ) : ℝ) ≤ ((a * 2 ^ 100 / b + 1 : ℕ) : ℝ) * b := by
    exact_mod_cast h
  have hP : (0 : ℝ) < ((2 ^ 100 : ℕ) : ℝ) := by positivity
  unfold roundUp
  rw [Rat.cast_div, Rat.cast_natCast, Rat.cast_natCast, div_le_div_iff₀ hb' hP]
  exact h'

/-- Upper bound for `exp (-(m/d))`. -/
def expNegQ (m d : ℕ) : ℚ :=
  let q := m / d
  let r := m % d
  roundUp (3678794412 ^ q * (24 * d ^ 4))
    (10000000000 ^ q * (24 * d ^ 4 + 24 * d ^ 3 * r + 12 * d ^ 2 * r ^ 2 + 4 * d * r ^ 3 + r ^ 4))

/-- Upper bound for `exp (m/d)`. -/
def expQ (m d : ℕ) : ℚ :=
  let q := m / d
  let r := m % d
  roundUp (27182818286 ^ q *
      (96 * d ^ 4 + 96 * d ^ 3 * r + 48 * d ^ 2 * r ^ 2 + 16 * d * r ^ 3 + 5 * r ^ 4))
    (10000000000 ^ q * (96 * d ^ 4))

private theorem split_div (m : ℕ) {d : ℕ} (hd : 0 < d) :
    (m : ℝ) / d = ((m / d : ℕ) : ℝ) + ((m % d : ℕ) : ℝ) / d := by
  have hd' : (d : ℝ) ≠ 0 := by exact_mod_cast hd.ne'
  have h : (m : ℝ) = d * ((m / d : ℕ) : ℝ) + ((m % d : ℕ) : ℝ) := by
    exact_mod_cast (Nat.div_add_mod m d).symm
  field_simp
  linarith

theorem exp_neg_le {m d : ℕ} (hd : 0 < d) {g : ℝ} (hg : (m : ℝ) / d ≤ g) :
    Real.exp (-g) ≤ (expNegQ m d : ℝ) := by
  have hd' : (0 : ℝ) < d := by exact_mod_cast hd
  refine le_trans ?_ (le_roundUp _ (by positivity))
  set q := m / d with hq
  set r := m % d with hr
  have hx : (0 : ℝ) ≤ (r : ℝ) / d := by positivity
  have hf := Real.sum_le_exp_of_nonneg hx 5
  simp only [Finset.sum_range_succ, Finset.sum_range_zero, Nat.factorial] at hf
  have h1 : Real.exp (-g) ≤ Real.exp (-1) ^ q * Real.exp (-((r : ℝ) / d)) := by
    rw [← Real.exp_natCast_mul, ← Real.exp_add]
    apply Real.exp_le_exp.mpr
    rw [split_div m hd] at hg
    linarith
  have h2 : Real.exp (-1) ^ q ≤ (3678794412 / 10000000000 : ℝ) ^ q :=
    pow_le_pow_left₀ (Real.exp_pos _).le (by linarith [Real.exp_neg_one_lt_d9]) _
  have h3 : Real.exp (-((r : ℝ) / d)) ≤ (24 * (d : ℝ) ^ 4) /
      (24 * d ^ 4 + 24 * d ^ 3 * r + 12 * d ^ 2 * r ^ 2 + 4 * d * r ^ 3 + r ^ 4) := by
    rw [Real.exp_neg, ← inv_div (_ + _)]
    apply inv_anti₀ (by positivity)
    refine le_trans (le_of_eq ?_) hf
    push_cast
    field_simp
    ring
  refine h1.trans ((mul_le_mul h2 h3 (Real.exp_pos _).le (by positivity)).trans (le_of_eq ?_))
  rw [div_pow, div_mul_div_comm]
  push_cast
  rfl

theorem exp_le {m d : ℕ} (hd : 0 < d) {x : ℝ} (hx : x ≤ (m : ℝ) / d) :
    Real.exp x ≤ (expQ m d : ℝ) := by
  have hd' : (0 : ℝ) < d := by exact_mod_cast hd
  refine le_trans ?_ (le_roundUp _ (by positivity))
  set q := m / d with hq
  set r := m % d with hr
  have hr0 : (0 : ℝ) ≤ (r : ℝ) / d := by positivity
  have hr1 : (r : ℝ) / d ≤ 1 := by
    rw [div_le_one hd']; exact_mod_cast (Nat.mod_lt m hd).le
  have hf := Real.exp_bound' hr0 hr1 (n := 4) (by norm_num)
  simp only [Finset.sum_range_succ, Finset.sum_range_zero, Nat.factorial] at hf
  have h1 : Real.exp x ≤ Real.exp 1 ^ q * Real.exp ((r : ℝ) / d) := by
    rw [← Real.exp_natCast_mul, ← Real.exp_add]
    apply Real.exp_le_exp.mpr
    rw [split_div m hd] at hx
    linarith
  have h2 : Real.exp 1 ^ q ≤ (27182818286 / 10000000000 : ℝ) ^ q :=
    pow_le_pow_left₀ (Real.exp_pos _).le (by linarith [Real.exp_one_lt_d9]) _
  have h3 : Real.exp ((r : ℝ) / d) ≤
      (96 * (d : ℝ) ^ 4 + 96 * d ^ 3 * r + 48 * d ^ 2 * r ^ 2 + 16 * d * r ^ 3 + 5 * r ^ 4) /
        (96 * d ^ 4) := by
    refine hf.trans (le_of_eq ?_)
    push_cast
    field_simp
    ring
  refine h1.trans ((mul_le_mul h2 h3 (Real.exp_pos _).le (by positivity)).trans (le_of_eq ?_))
  rw [div_pow, div_mul_div_comm]
  push_cast
  rfl

/-- Upper bound for the leaked weight at gap `g/d` and noise `N0/d`. -/
def deltaBound (B g N0 d : ℕ) : ℚ := expQ N0 d * ((1 + expNegQ g d) ^ B - 1)

theorem leak_rat (B : ℕ) {g N0 d : ℕ} (hd : 0 < d) {γ ν : ℝ}
    (hγ : (g : ℝ) / d ≤ γ) (hν : ν ≤ (N0 : ℝ) / d) :
    Real.exp ν * ((1 + Real.exp (-γ)) ^ B - 1) ≤ (deltaBound B g N0 d : ℝ) := by
  have h1 := exp_neg_le hd hγ
  have h2 := exp_le hd hν
  have h0 := Real.exp_pos (-γ)
  have h3 : (0 : ℝ) ≤ (1 + Real.exp (-γ)) ^ B - 1 :=
    sub_nonneg.mpr (one_le_pow₀ (by linarith))
  unfold deltaBound
  push_cast
  exact mul_le_mul h2 (sub_le_sub_right (pow_le_pow_left₀ (by linarith) (by linarith) B) 1) h3
    ((Real.exp_pos ν).le.trans h2)

end PermPower
