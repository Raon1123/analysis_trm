import PowerDepth.Model

/-!
# Tools shared by the two constructions

* `ramp`: the clipped linear function, a difference of two ReLUs.
* `peaked_*`: a softmax head whose score is `β` at one token and `0` elsewhere copies a one-hot channel up to `1/4`.
* `exists_ternary`, `exists_binary`: digits of the power.
* `exists_code`: all remaining digits packed into one real number.
-/

namespace PowerDepth

/-! ### Clipping -/

/-- `max y 0 - max (y - 1) 0`, i.e. `y` clipped to `[0,1]`. -/
noncomputable def ramp (y : ℝ) : ℝ := max y 0 - max (y - 1) 0

theorem ramp_zero {y : ℝ} (h : y ≤ 0) : ramp y = 0 := by
  rw [ramp, max_eq_right h, max_eq_right (by linarith), sub_zero]

theorem ramp_one {y : ℝ} (h : 1 ≤ y) : ramp y = 1 := by
  rw [ramp, max_eq_left (by linarith), max_eq_left (by linarith)]; ring

/-- `v` is a one-hot vector at `t`, up to an error `1/4` in every entry. -/
def Near {n : ℕ} (v : Fin n → ℝ) (t : Fin n) : Prop :=
  ∀ s, 0 ≤ v s ∧ v s ≤ 1 ∧ (s = t → 3 / 4 ≤ v s) ∧ (s ≠ t → v s ≤ 1 / 4)

theorem Near.round {n : ℕ} {v : Fin n → ℝ} {t : Fin n} (h : Near v t) (s : Fin n) :
    ramp (2 * v s - 1 / 2) = if s = t then 1 else 0 := by
  obtain ⟨_, _, h1, h2⟩ := h s
  split_ifs with hs
  · exact ramp_one (by linarith [h1 hs])
  · exact ramp_zero (by linarith [h2 hs])

/-- Rounding gated by a bit `d`. -/
theorem Near.gate {n : ℕ} {v : Fin n → ℝ} {t : Fin n} (h : Near v t) (s : Fin n) {d : ℝ} (hd : d = 0 ∨ d = 1) :
    ramp (2 * v s + 2 * d - 5 / 2) = if d = 1 ∧ s = t then 1 else 0 := by
  obtain ⟨_, _, h1, h2⟩ := h s
  rcases hd with rfl | rfl
  · rw [ite_eq_right (by simp)]; exact ramp_zero (by linarith)
  · split_ifs with hs
    · exact ramp_one (by linarith [h1 hs.2])
    · exact ramp_zero (by linarith [h2 (fun h => hs ⟨rfl, h⟩)])

/-! ### Attention with one matching token -/

/-- Softmax over scores that are `β` at `j₀` and `0` elsewhere, reading a one-hot channel. -/
theorem near_of_match {n : ℕ} {β : ℝ} (hβ : 3 * (n : ℝ) ≤ Real.exp β) (score : Fin n → ℝ) (j₀ : Fin n)
    (hs : ∀ j, score j = if j = j₀ then β else 0) (f : Fin n → Fin n) :
    Near (fun s => ∑ j, Real.exp (score j) / (∑ j', Real.exp (score j')) * (if s = f j then 1 else 0)) (f j₀) := by
  set Z := ∑ j', Real.exp (score j') with hZ
  have hn : 0 < n := j₀.pos
  have hZpos : 0 < Z := Finset.sum_pos (fun j _ => Real.exp_pos _) ⟨j₀, Finset.mem_univ _⟩
  have hw0 : ∀ j, 0 ≤ Real.exp (score j) / Z := fun j => by positivity
  have hsum : ∑ j, Real.exp (score j) / Z = 1 := by rw [← Finset.sum_div, div_self hZpos.ne']
  have hZle : Z ≤ Real.exp β + n := by
    rw [hZ, ← Finset.add_sum_erase _ _ (Finset.mem_univ j₀), hs j₀, ite_eq_left rfl]
    refine add_le_add le_rfl ?_
    calc ∑ j ∈ Finset.univ.erase j₀, Real.exp (score j) = ∑ j ∈ Finset.univ.erase j₀, (1 : ℝ) :=
          Finset.sum_congr rfl fun j hj => by rw [hs, ite_eq_right (Finset.ne_of_mem_erase hj), Real.exp_zero]
      _ ≤ ∑ _j : Fin n, (1 : ℝ) :=
          Finset.sum_le_sum_of_subset_of_nonneg (Finset.erase_subset _ _) (fun _ _ _ => zero_le_one)
      _ = n := by simp
  have hbig : 3 / 4 ≤ Real.exp (score j₀) / Z := by
    rw [hs, ite_eq_left rfl, le_div_iff₀ hZpos]; linarith
  intro s
  have h0 : ∀ j, 0 ≤ Real.exp (score j) / Z * (if s = f j then 1 else 0) := fun j =>
    mul_nonneg (hw0 j) (by split_ifs <;> norm_num)
  have h1 : ∀ j, Real.exp (score j) / Z * (if s = f j then 1 else 0) ≤ Real.exp (score j) / Z := fun j => by
    split_ifs <;> simp [hw0 j]
  refine ⟨Finset.sum_nonneg fun j _ => h0 j, (Finset.sum_le_sum fun j _ => h1 j).trans hsum.le, fun h => ?_, fun h => ?_⟩
  · refine hbig.trans (le_trans (le_of_eq ?_) (Finset.single_le_sum (fun j _ => h0 j) (Finset.mem_univ j₀)))
    rw [ite_eq_left h, mul_one]
  · have hsplit := Finset.add_sum_erase Finset.univ (fun j => Real.exp (score j) / Z) (Finset.mem_univ j₀)
    have : ∑ j, Real.exp (score j) / Z * (if s = f j then 1 else 0) ≤
        ∑ j ∈ Finset.univ.erase j₀, Real.exp (score j) / Z := by
      rw [← Finset.add_sum_erase _ _ (Finset.mem_univ j₀), ite_eq_right h, mul_zero, zero_add]
      exact Finset.sum_le_sum fun j _ => h1 j
    dsimp only at hsplit ⊢
    linarith

/-- The inverse temperature used for all sizes up to `N₀`. -/
noncomputable def temp (N₀ : ℕ) : ℝ := Real.log (3 * (N₀ + 1))

theorem temp_spec {n N₀ : ℕ} (h : n ≤ N₀) : 3 * (n : ℝ) ≤ Real.exp (temp N₀) := by
  have : (n : ℝ) ≤ N₀ := by exact_mod_cast h
  rw [temp, Real.exp_log (by positivity)]; linarith

/-! ### Digits -/

/-- Put `x` in front of the sequence `e`. -/
def shift {α : Type*} (x : α) (e : ℕ → α) : ℕ → α
  | 0 => x
  | l + 1 => e l

@[simp] theorem shift_zero {α : Type*} (x : α) (e : ℕ → α) : shift x e 0 = x := rfl
@[simp] theorem shift_succ {α : Type*} (x : α) (e : ℕ → α) (l : ℕ) : shift x e (l + 1) = e l := rfl

/-- Balanced ternary: every `z` with `2|z| ≤ 3^L - 1` is `∑ (e l - 1) 3^l` with `L` digits `e l ∈ {0,1,2}`. -/
theorem exists_ternary (L : ℕ) (z : ℤ) (h1 : 2 * z ≤ 3 ^ L - 1) (h2 : -(3 ^ L - 1) ≤ 2 * z) :
    ∃ e : ℕ → ℕ, (∀ l, e l ≤ 2) ∧ (∀ l, L ≤ l → e l = 0) ∧
      z = ∑ l ∈ Finset.range L, ((e l : ℤ) - 1) * 3 ^ l := by
  induction L generalizing z with
  | zero => exact ⟨fun _ => 0, by simp, by simp, by simp at *; omega⟩
  | succ L ih =>
    rw [pow_succ] at h1 h2
    obtain ⟨r, hr⟩ : Odd ((3 : ℤ) ^ L) := Odd.pow (by decide)
    obtain ⟨e, he, he0, hz⟩ := ih ((z + 1) / 3) (by omega) (by omega)
    refine ⟨shift ((z + 1) % 3).toNat e, ?_, ?_, ?_⟩
    · rintro (_ | l)
      · change ((z + 1) % 3).toNat ≤ 2; omega
      · exact he l
    · rintro (_ | l) hl
      · omega
      · exact he0 l (by omega)
    · rw [Finset.sum_range_succ']
      have : ∑ l ∈ Finset.range L, ((e l : ℤ) - 1) * 3 ^ (l + 1) = 3 * ((z + 1) / 3) := by
        rw [hz, Finset.mul_sum]; exact Finset.sum_congr rfl fun l _ => by ring
      simp only [shift_zero, shift_succ]
      rw [this, Int.toNat_of_nonneg (by omega)]
      omega

/-- Binary: every `z < 2^L` is `∑ e l 2^l` with `L` digits `e l ∈ {0,1}`. -/
theorem exists_binary (L : ℕ) (z : ℕ) (h : z < 2 ^ L) :
    ∃ e : ℕ → ℕ, (∀ l, e l ≤ 1) ∧ (∀ l, L ≤ l → e l = 0) ∧ z = ∑ l ∈ Finset.range L, e l * 2 ^ l := by
  induction L generalizing z with
  | zero => exact ⟨fun _ => 0, by simp, by simp, by simp at *; omega⟩
  | succ L ih =>
    rw [pow_succ] at h
    obtain ⟨e, he, he0, hz⟩ := ih (z / 2) (by omega)
    refine ⟨shift (z % 2) e, ?_, ?_, ?_⟩
    · rintro (_ | l)
      · change z % 2 ≤ 1; omega
      · exact he l
    · rintro (_ | l) hl
      · omega
      · exact he0 l (by omega)
    · rw [Finset.sum_range_succ']
      have : ∑ l ∈ Finset.range L, e l * 2 ^ (l + 1) = 2 * (z / 2) := by
        rw [hz, Finset.mul_sum]; exact Finset.sum_congr rfl fun l _ => by ring
      simp only [shift_zero, shift_succ]
      rw [this]
      omega

/-- The digits `e (l+1), e (l+2), …` packed into the number `κ l`: the first one is read off by thresholds, and
`4 κ l - e (l+1)` packs the rest. -/
theorem exists_code (L : ℕ) (e : ℕ → ℕ) (he : ∀ l, e l ≤ 2) (h0 : ∀ l, L ≤ l → e l = 0) :
    ∃ κ : ℕ → ℝ, (∀ l, 0 ≤ κ l ∧ κ l ≤ 2 / 3) ∧ ∀ l, κ l = (e (l + 1) + κ (l + 1)) / 4 := by
  induction L generalizing e with
  | zero => exact ⟨fun _ => 0, fun _ => by norm_num, fun l => by simp [h0]⟩
  | succ L ih =>
    obtain ⟨κ, hκ, hr⟩ := ih (fun l => e (l + 1)) (fun l => he _) (fun l hl => h0 _ (by omega))
    refine ⟨shift ((e 1 + κ 0) / 4) κ, ?_, ?_⟩
    · rintro (_ | l)
      · have h2 : (e 1 : ℝ) ≤ 2 := by exact_mod_cast he 1
        have h3 : (0 : ℝ) ≤ e 1 := Nat.cast_nonneg _
        have := hκ 0
        constructor <;> simp only [shift_zero] <;> linarith
      · exact hκ l
    · rintro (_ | l)
      · rfl
      · exact hr l

/-- Threshold between digit `0` and digits `1, 2`. -/
theorem code_ge_one {e : ℕ} {κ κ' : ℝ} (h : κ = (e + κ') / 4) (h0 : 0 ≤ κ') (h1 : κ' ≤ 2 / 3) :
    ramp (12 * κ - 2) = if 1 ≤ e then 1 else 0 := by
  split_ifs with he
  · have : (1 : ℝ) ≤ e := by exact_mod_cast he
    exact ramp_one (by linarith)
  · have : (e : ℝ) = 0 := by exact_mod_cast (by omega : e = 0)
    exact ramp_zero (by linarith)

/-- Threshold between digits `0, 1` and digit `2`. -/
theorem code_ge_two {e : ℕ} {κ κ' : ℝ} (h : κ = (e + κ') / 4) (h0 : 0 ≤ κ') (h1 : κ' ≤ 2 / 3) :
    ramp (12 * κ - 5) = if 2 ≤ e then 1 else 0 := by
  split_ifs with he
  · have : (2 : ℝ) ≤ e := by exact_mod_cast he
    exact ramp_one (by linarith)
  · have : (e : ℝ) ≤ 1 := by exact_mod_cast (by omega : e ≤ 1)
    exact ramp_zero (by linarith)

end PowerDepth
