import PowerDepth.Upper.Common

/-!
# Tripling: `L` loops of one softmax block compute every power `k` with `2 k ≤ 3 ^ L + 1`

Write `w = 3 ^ l`. After `l` loops token `i` holds the one-hot names
`p = σ^b i`, `q = σ^(-a) i` with `a + b = w`, and a tracked name `t = σ^x i`.

* Head 0 (query `p`, key `q`) finds the token `σ^w i` and copies its `p` and `t`.
* Head 1 (query `q`, key `p`) finds the token `σ^(-w) i` and copies its `q` and `t`.
* The ReLU layer rounds the copies, moves `t` by `+w`, `0` or `-w` according to the current balanced ternary digit
  of `k - 1`, and unpacks the next digit from the constant channel `κ`.

Channels: `0:p 1:q 2:t 3,4:copies of head 0 5,6:copies of head 1 7:"digit is +1" 8:"digit is -1" 9:κ`.
-/

open Equiv

namespace PowerDepth
namespace Triple

/-- First layer of the MLP (24 hidden units). -/
noncomputable def W₁ : Matrix (Fin 24) (Fin 10) ℝ := !![
  1, 0, 0, 0, 0, 0, 0, 0, 0, 0;
  0, 0, 0, 2, 0, 0, 0, 0, 0, 0;
  0, 0, 0, 2, 0, 0, 0, 0, 0, 0;
  0, 1, 0, 0, 0, 0, 0, 0, 0, 0;
  0, 0, 0, 0, 0, 2, 0, 0, 0, 0;
  0, 0, 0, 0, 0, 2, 0, 0, 0, 0;
  0, 0, 1, 0, 0, 0, 0, 0, 0, 0;
  0, 0, 1, 0, 0, 0, 0, -1, -1, 0;
  0, 0, 0, 0, 2, 0, 0, 2, 0, 0;
  0, 0, 0, 0, 2, 0, 0, 2, 0, 0;
  0, 0, 0, 0, 0, 0, 2, 0, 2, 0;
  0, 0, 0, 0, 0, 0, 2, 0, 2, 0;
  0, 0, 0, 1, 0, 0, 0, 0, 0, 0;
  0, 0, 0, 0, 1, 0, 0, 0, 0, 0;
  0, 0, 0, 0, 0, 1, 0, 0, 0, 0;
  0, 0, 0, 0, 0, 0, 1, 0, 0, 0;
  0, 0, 0, 0, 0, 0, 0, 1, 0, 0;
  0, 0, 0, 0, 0, 0, 0, 0, 1, 0;
  0, 0, 0, 0, 0, 0, 0, 0, 0, 12;
  0, 0, 0, 0, 0, 0, 0, 0, 0, 12;
  0, 0, 0, 0, 0, 0, 0, 0, 0, 12;
  0, 0, 0, 0, 0, 0, 0, 0, 0, 12;
  0, 0, 0, 0, 0, 0, 0, 0, 0, 1;
  0, 0, 0, 0, 0, 0, 0, 0, 0, 0]

/-- Thresholds of the hidden units. -/
noncomputable def b₁ : Fin 24 → ℝ :=
  ![0, -1/2, -3/2, 0, -1/2, -3/2, 0, 0, -5/2, -7/2, -5/2, -7/2, 0, 0, 0, 0, 0, 0, -2, -3, -5, -6, 0, 1]

/-- Second layer of the MLP. -/
noncomputable def W₂ : Matrix (Fin 10) (Fin 24) ℝ := !![
  -1, 1, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0;
  0, 0, 0, -1, 1, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0;
  0, 0, 0, 0, 0, 0, -1, 1, 1, -1, 1, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0;
  0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0;
  0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0;
  0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0;
  0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -1, 0, 0, 0, 0, 0, 0, 0, 0;
  0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -1, 0, 0, 0, 1, -1, 0, 0;
  0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -1, -1, 1, 0, 0, 0, 1;
  0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -1, 1, -1, 1, 3, 0]

/-- The block; `β` is the inverse temperature. -/
noncomputable def block (β : ℝ) : Block 10 2 24 where
  Q := ![Matrix.single 0 0 β, Matrix.single 0 1 β]
  K := ![Matrix.single 0 1 1, Matrix.single 0 0 1]
  V := ![Matrix.single 3 0 1 + Matrix.single 4 2 1, Matrix.single 5 1 1 + Matrix.single 6 2 1]
  W₁ := W₁
  b₁ := b₁
  W₂ := W₂

/-- Position embedding: one-hot in channel `q`. -/
def pos : Fin 10 → ℝ := ![0, 1, 0, 0, 0, 0, 0, 0, 0, 0]
/-- Item embedding: one-hot in channels `p` and `t`. -/
def tok : Fin 10 → ℝ := ![1, 0, 1, 0, 0, 0, 0, 0, 0, 0]
/-- Read-out of channel `t`. -/
def out : Fin 10 → ℝ := ![0, 0, 1, 0, 0, 0, 0, 0, 0, 0]
/-- Start vector: the first digit and the code of the others. -/
def bias (dp dm κ : ℝ) : Fin 10 → ℝ := ![0, 0, 0, 0, 0, 0, 0, dp, dm, κ]

/-- Hidden activations. -/
theorem hidden (p q t y₁ y₂ y₃ y₄ dp dm κ : ℝ) :
    (fun r => max (W₁.mulVec ![p, q, t, y₁, y₂, y₃, y₄, dp, dm, κ] r + b₁ r) 0) =
      ![max p 0, max (2 * y₁ - 1 / 2) 0, max (2 * y₁ - 1 / 2 - 1) 0,
        max q 0, max (2 * y₃ - 1 / 2) 0, max (2 * y₃ - 1 / 2 - 1) 0,
        max t 0, max (t - dp - dm) 0,
        max (2 * y₂ + 2 * dp - 5 / 2) 0, max (2 * y₂ + 2 * dp - 5 / 2 - 1) 0,
        max (2 * y₄ + 2 * dm - 5 / 2) 0, max (2 * y₄ + 2 * dm - 5 / 2 - 1) 0,
        max y₁ 0, max y₂ 0, max y₃ 0, max y₄ 0, max dp 0, max dm 0,
        max (12 * κ - 2) 0, max (12 * κ - 2 - 1) 0, max (12 * κ - 5) 0, max (12 * κ - 5 - 1) 0, max κ 0, 1] := by
  funext r
  fin_cases r <;> simp [W₁, b₁, Matrix.mulVec, dotProduct, Fin.sum_univ_succ] <;>
    first | (congr 1; ring) | congr 1

/-- The MLP on one token vector entry, for nonnegative inputs. -/
theorem mlp_eq {p q t y₁ y₂ y₃ y₄ dp dm κ : ℝ} (hp : 0 ≤ p) (hq : 0 ≤ q) (ht : 0 ≤ t) (h₁ : 0 ≤ y₁) (h₂ : 0 ≤ y₂)
    (h₃ : 0 ≤ y₃) (h₄ : 0 ≤ y₄) (hdp : 0 ≤ dp) (hdm : 0 ≤ dm) (hκ : 0 ≤ κ) :
    ![p, q, t, y₁, y₂, y₃, y₄, dp, dm, κ] +
        W₂.mulVec (fun r => max (W₁.mulVec ![p, q, t, y₁, y₂, y₃, y₄, dp, dm, κ] r + b₁ r) 0) =
      ![ramp (2 * y₁ - 1 / 2), ramp (2 * y₃ - 1 / 2),
        ramp (2 * y₂ + 2 * dp - 5 / 2) + ramp (2 * y₄ + 2 * dm - 5 / 2) + max (t - dp - dm) 0, 0, 0, 0, 0,
        ramp (12 * κ - 5), 1 - ramp (12 * κ - 2), 4 * κ - ramp (12 * κ - 2) - ramp (12 * κ - 5)] := by
  rw [hidden, max_eq_left hp, max_eq_left hq, max_eq_left ht, max_eq_left h₁, max_eq_left h₂, max_eq_left h₃,
    max_eq_left h₄, max_eq_left hdp, max_eq_left hdm, max_eq_left hκ]
  funext c
  fin_cases c <;> simp [W₂, ramp] <;> ring

/-- The token vector with names `p`, `q`, `t` and constants `dp`, `dm`, `κ`. -/
noncomputable def st {n : ℕ} (p q t : Fin n) (dp dm κ : ℝ) : Tok n 10 := fun s =>
  ![if s = p then 1 else 0, if s = q then 1 else 0, if s = t then 1 else 0, 0, 0, 0, 0, dp, dm, κ]

variable {n : ℕ}

theorem score_zero (β : ℝ) (p q t p' q' t' : Fin n) (dp dm κ dp' dm' κ' : ℝ) :
    (block β).score 0 (st p q t dp dm κ) (st p' q' t' dp' dm' κ') = if p = q' then β else 0 := by
  simp [Block.score, block, st, Matrix.single_mulVec, Function.update_apply, dotProduct, eq_comm]

theorem score_one (β : ℝ) (p q t p' q' t' : Fin n) (dp dm κ dp' dm' κ' : ℝ) :
    (block β).score 1 (st p q t dp dm κ) (st p' q' t' dp' dm' κ') = if q = p' then β else 0 := by
  simp [Block.score, block, st, Matrix.single_mulVec, Function.update_apply, dotProduct, eq_comm]

theorem mlp_apply (β : ℝ) (x : Tok n 10) (s : Fin n) :
    (block β).mlp x s = x s + W₂.mulVec (fun r => max (W₁.mulVec (x s) r + b₁ r) 0) := rfl

/-- The tracked name after the MLP. -/
theorem decode_t (s t tA tB : Fin n) {e : ℕ} (he : e ≤ 2) :
    ((if (if e = 2 then (1 : ℝ) else 0) = 1 ∧ s = tA then (1 : ℝ) else 0) +
        (if (if e = 0 then (1 : ℝ) else 0) = 1 ∧ s = tB then 1 else 0) +
        max ((if s = t then 1 else 0) - (if e = 2 then 1 else 0) - (if e = 0 then 1 else 0)) 0) =
      if s = (if e = 2 then tA else if e = 0 then tB else t) then 1 else 0 := by
  interval_cases e
  · by_cases h1 : s = tB <;> by_cases h2 : s = t <;> simp [h1, h2] <;> split_ifs <;> norm_num
  · by_cases h2 : s = t <;> simp [h2]
  · by_cases h1 : s = tA <;> by_cases h2 : s = t <;> simp [h1, h2] <;> split_ifs <;> norm_num

/-- The next digit and the code of the digits after it. -/
theorem decode_code {e' : ℕ} (he' : e' ≤ 2) {κ κ' : ℝ} (hκ : κ = (e' + κ') / 4) :
    (if 2 ≤ e' then (1 : ℝ) else 0) = (if e' = 2 then 1 else 0) ∧
    1 - (if 1 ≤ e' then (1 : ℝ) else 0) = (if e' = 0 then 1 else 0) ∧
    4 * κ - (if 1 ≤ e' then (1 : ℝ) else 0) - (if 2 ≤ e' then (1 : ℝ) else 0) = κ' := by
  rw [hκ]
  interval_cases e' <;> refine ⟨by norm_num, by norm_num, ?_⟩ <;> norm_num <;> ring

/-- One loop. `jA` is the token found by head 0 and `jB` the token found by head 1. -/
theorem step {β : ℝ} (hβ : 3 * (n : ℝ) ≤ Real.exp β) {P Q T jA jB : Fin n → Fin n}
    (hA : ∀ i j, P i = Q j ↔ j = jA i) (hB : ∀ i j, Q i = P j ↔ j = jB i)
    {e e' : ℕ} (he : e ≤ 2) (he' : e' ≤ 2) {κ κ' : ℝ} (hκ : κ = (e' + κ') / 4) (h0 : 0 ≤ κ') (h1 : κ' ≤ 2 / 3) :
    let X : Fin n → Tok n 10 := fun i => st (P i) (Q i) (T i) (if e = 2 then 1 else 0) (if e = 0 then 1 else 0) κ
    (block β).apply X X = fun i => st (P (jA i)) (Q (jB i))
      (if e = 2 then T (jA i) else if e = 0 then T (jB i) else T i)
      (if e' = 2 then 1 else 0) (if e' = 0 then 1 else 0) κ' := by
  intro X
  funext i s
  have hsA : ∀ j, (block β).score 0 (X i) (X j) = if j = jA i then β else 0 := fun j => by
    simp only [X, score_zero, hA]
  have hsB : ∀ j, (block β).score 1 (X i) (X j) = if j = jB i then β else 0 := fun j => by
    simp only [X, score_one, hB]
  have n₁ := near_of_match hβ _ _ hsA P
  have n₂ := near_of_match hβ _ _ hsA T
  have n₃ := near_of_match hβ _ _ hsB Q
  have n₄ := near_of_match hβ _ _ hsB T
  have hκ0 : 0 ≤ κ := by rw [hκ]; positivity
  have hmid : (block β).mid X X i s = ![if s = P i then 1 else 0, if s = Q i then 1 else 0, if s = T i then 1 else 0,
      ∑ j, (block β).att X X 0 i j * (if s = P j then 1 else 0),
      ∑ j, (block β).att X X 0 i j * (if s = T j then 1 else 0),
      ∑ j, (block β).att X X 1 i j * (if s = Q j then 1 else 0),
      ∑ j, (block β).att X X 1 i j * (if s = T j then 1 else 0),
      if e = 2 then 1 else 0, if e = 0 then 1 else 0, κ] := by
    funext c
    fin_cases c <;>
      simp [Block.mid, X, st, block, Matrix.add_mulVec, Matrix.single_mulVec, Finset.sum_apply]
  unfold Block.att at hmid
  rw [Block.apply, mlp_apply, hmid, mlp_eq (by split_ifs <;> norm_num) (by split_ifs <;> norm_num) (by split_ifs <;> norm_num)
    (n₁ s).1 (n₂ s).1 (n₃ s).1 (n₄ s).1 (by split_ifs <;> norm_num) (by split_ifs <;> norm_num) hκ0,
    n₁.round s, n₃.round s, n₂.gate s (by split_ifs <;> simp), n₄.gate s (by split_ifs <;> simp),
    code_ge_one hκ h0 h1, code_ge_two hκ h0 h1]
  obtain ⟨d₁, d₂, d₃⟩ := decode_code he' hκ
  rw [decode_t s _ _ _ he, d₃, d₁, d₂, st]

/-- The looped tripling network; only the start vector `v` depends on the power. -/
noncomputable def net (N₀ : ℕ) (v : Fin 10 → ℝ) : SoftNet 10 2 24 :=
  ⟨pos, tok, v, out, fun _ => block (temp N₀), false⟩

theorem embed_eq (N₀ : ℕ) (i a : Fin n) (dp dm κ : ℝ) :
    (net N₀ (bias dp dm κ)).embed n i a = st a i a dp dm κ := by
  funext s c
  change ((if s = i then pos else 0) + (if s = a then tok else 0) + bias dp dm κ) c = _
  fin_cases c <;> split_ifs <;> simp_all [pos, tok, bias, st]

/-- Which names every token holds after `l` loops. -/
theorem state_eq {N₀ : ℕ} (hn : n ≤ N₀) {e : ℕ → ℕ} (he : ∀ l, e l ≤ 2) {κ : ℕ → ℝ}
    (hκ : ∀ l, 0 ≤ κ l ∧ κ l ≤ 2 / 3) (hr : ∀ l, κ l = (e (l + 1) + κ (l + 1)) / 4) (σ : Perm (Fin n)) (l : ℕ) :
    ∃ b a : ℤ, b + a = 3 ^ l ∧
      (net N₀ (bias (if e 0 = 2 then 1 else 0) (if e 0 = 0 then 1 else 0) (κ 0))).state n σ l = fun i =>
        st ((σ ^ b) i) ((σ ^ (-a)) i) ((σ ^ (1 + ∑ j ∈ Finset.range l, ((e j : ℤ) - 1) * 3 ^ j)) i)
          (if e l = 2 then 1 else 0) (if e l = 0 then 1 else 0) (κ l) := by
  induction l with
  | zero =>
    refine ⟨1, 0, by norm_num, ?_⟩
    funext i
    change (net N₀ _).embed n i (σ i) = _
    rw [embed_eq]
    simp
  | succ l ih =>
    obtain ⟨b, a, hab, ih⟩ := ih
    refine ⟨b + 3 ^ l, a + 3 ^ l, by rw [pow_succ]; linarith, ?_⟩
    change (block (temp N₀)).apply (SoftNet.state _ n σ l) (SoftNet.state _ n σ l) = _
    rw [ih]
    have move : ∀ (x y : ℤ) (i j : Fin n), (σ ^ x) i = (σ ^ y) j ↔ j = (σ ^ (x - y)) i := fun x y i j => by
      rw [sub_eq_neg_add, zpow_add, Perm.mul_apply, zpow_neg, Perm.eq_inv_iff_eq, eq_comm]
    refine (step (temp_spec hn) (jA := (σ ^ ((3 : ℤ) ^ l) : Perm (Fin n))) (jB := (σ ^ (-(3 : ℤ) ^ l) : Perm (Fin n)))
      (fun i j => ?_) (fun i j => ?_) (he l) (he (l + 1)) (hr l) (hκ (l + 1)).1 (hκ (l + 1)).2).trans ?_
    · rw [move, sub_neg_eq_add, hab]
    · rw [move, show -a - b = -(3 : ℤ) ^ l by rw [← hab]; ring]
    · funext i
      simp only [← Perm.mul_apply, ← zpow_add]
      have h2 := he l
      congr 1
      · congr 2; ring
      · rw [Finset.sum_range_succ]
        generalize e l = d at h2 ⊢
        interval_cases d
        · simp only [OfNat.zero_ne_ofNat, ite_false, ite_true]
          congr 2; push_cast; ring
        · simp
        · simp only [ite_true]
          congr 2; push_cast; ring

/-- **Tripling, upper bound.** One block, one position embedding, one item embedding and one read-out work for all sizes
`n ≤ N₀`, all numbers of loops `L` and all powers `1 ≤ k ≤ (3 ^ L + 1) / 2`. Only the start vector depends on `k`. -/
theorem computes (N₀ L k : ℕ) (hk : 1 ≤ k) (h : 2 * k ≤ 3 ^ L + 1) :
    ∃ v : Fin 10 → ℝ, ∀ n ≤ N₀, (net N₀ v).Computes n L k := by
  have h' : 2 * (k : ℤ) ≤ 3 ^ L + 1 := by exact_mod_cast h
  obtain ⟨e, he, he0, hz⟩ := exists_ternary L ((k : ℤ) - 1) (by linarith)
    (by have : (1 : ℤ) ≤ k := by exact_mod_cast hk
        have : (1 : ℤ) ≤ 3 ^ L := one_le_pow₀ (by norm_num)
        linarith)
  obtain ⟨κ, hκ, hr⟩ := exists_code L e he he0
  refine ⟨bias (if e 0 = 2 then 1 else 0) (if e 0 = 0 then 1 else 0) (κ 0), fun n hn σ i s hs => ?_⟩
  obtain ⟨b, a, -, hst⟩ := state_eq hn he hκ hr σ L
  rw [hst, ← hz, add_sub_cancel, zpow_natCast]
  simp [SoftNet.logit, st, net, out, dotProduct, Fin.sum_univ_succ, hs]

end Triple
end PowerDepth
