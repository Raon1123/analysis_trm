import PowerDepth.Upper.Common

/-!
# Doubling: with fixed position keys, `L` loops of one softmax block compute every power `1 ≤ k ≤ 2 ^ L`

After `l` loops token `i` holds the names `p = σ^(2^l) i` and `t = σ^x i`. The single head has query `p` and the
position embedding as key, so it finds the token `σ^(2^l) i` and copies its `p` and `t`. The ReLU layer moves `t` by
`2^l` or `0` according to the current binary digit of `k - 1`.

Channels: `0:p 1:position 2:t 3,4:copies 5:current digit 6:κ (code of the later digits)`.
-/

open Equiv

namespace PowerDepth
namespace Double

/-- First layer of the MLP (13 hidden units). -/
noncomputable def W₁ : Matrix (Fin 13) (Fin 7) ℝ := !![
  1, 0, 0, 0, 0, 0, 0;
  0, 0, 0, 2, 0, 0, 0;
  0, 0, 0, 2, 0, 0, 0;
  0, 0, 1, 0, 0, 0, 0;
  0, 0, 1, 0, 0, -1, 0;
  0, 0, 0, 0, 2, 2, 0;
  0, 0, 0, 0, 2, 2, 0;
  0, 0, 0, 1, 0, 0, 0;
  0, 0, 0, 0, 1, 0, 0;
  0, 0, 0, 0, 0, 1, 0;
  0, 0, 0, 0, 0, 0, 12;
  0, 0, 0, 0, 0, 0, 12;
  0, 0, 0, 0, 0, 0, 1]

/-- Thresholds of the hidden units. -/
noncomputable def b₁ : Fin 13 → ℝ := ![0, -1/2, -3/2, 0, 0, -5/2, -7/2, 0, 0, 0, -2, -3, 0]

/-- Second layer of the MLP. -/
noncomputable def W₂ : Matrix (Fin 7) (Fin 13) ℝ := !![
  -1, 1, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0;
  0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0;
  0, 0, 0, -1, 1, 1, -1, 0, 0, 0, 0, 0, 0;
  0, 0, 0, 0, 0, 0, 0, -1, 0, 0, 0, 0, 0;
  0, 0, 0, 0, 0, 0, 0, 0, -1, 0, 0, 0, 0;
  0, 0, 0, 0, 0, 0, 0, 0, 0, -1, 1, -1, 0;
  0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -1, 1, 3]

/-- The block; `β` is the inverse temperature. -/
noncomputable def block (β : ℝ) : Block 7 1 13 where
  Q := ![Matrix.single 0 0 β]
  K := ![Matrix.single 0 1 1]
  V := ![Matrix.single 3 0 1 + Matrix.single 4 2 1]
  W₁ := W₁
  b₁ := b₁
  W₂ := W₂

/-- Position embedding: one-hot in channel 1. -/
def pos : Fin 7 → ℝ := ![0, 1, 0, 0, 0, 0, 0]
/-- Item embedding: one-hot in channels `p` and `t`. -/
def tok : Fin 7 → ℝ := ![1, 0, 1, 0, 0, 0, 0]
/-- Read-out of channel `t`. -/
def out : Fin 7 → ℝ := ![0, 0, 1, 0, 0, 0, 0]
/-- Start vector: the first digit and the code of the others. -/
def bias (d κ : ℝ) : Fin 7 → ℝ := ![0, 0, 0, 0, 0, d, κ]

/-- Hidden activations. -/
theorem hidden (p q t y₁ y₂ d κ : ℝ) :
    (fun r => max (W₁.mulVec ![p, q, t, y₁, y₂, d, κ] r + b₁ r) 0) =
      ![max p 0, max (2 * y₁ - 1 / 2) 0, max (2 * y₁ - 1 / 2 - 1) 0,
        max t 0, max (t - d) 0,
        max (2 * y₂ + 2 * d - 5 / 2) 0, max (2 * y₂ + 2 * d - 5 / 2 - 1) 0,
        max y₁ 0, max y₂ 0, max d 0,
        max (12 * κ - 2) 0, max (12 * κ - 2 - 1) 0, max κ 0] := by
  funext r
  fin_cases r <;> simp [W₁, b₁, Matrix.mulVec, dotProduct, Fin.sum_univ_succ] <;>
    first | (congr 1; ring) | congr 1

/-- The MLP on one token vector entry, for nonnegative inputs. -/
theorem mlp_eq {p t y₁ y₂ d κ : ℝ} (q : ℝ) (hp : 0 ≤ p) (ht : 0 ≤ t) (h₁ : 0 ≤ y₁) (h₂ : 0 ≤ y₂)
    (hd : 0 ≤ d) (hκ : 0 ≤ κ) :
    ![p, q, t, y₁, y₂, d, κ] + W₂.mulVec (fun r => max (W₁.mulVec ![p, q, t, y₁, y₂, d, κ] r + b₁ r) 0) =
      ![ramp (2 * y₁ - 1 / 2), q, ramp (2 * y₂ + 2 * d - 5 / 2) + max (t - d) 0, 0, 0,
        ramp (12 * κ - 2), 4 * κ - ramp (12 * κ - 2)] := by
  rw [hidden, max_eq_left hp, max_eq_left ht, max_eq_left h₁, max_eq_left h₂, max_eq_left hd, max_eq_left hκ]
  funext c
  fin_cases c <;> simp [W₂, ramp] <;> ring

/-- The token vector with names `p`, `q`, `t` and constants `d`, `κ`. -/
noncomputable def st {n : ℕ} (p q t : Fin n) (d κ : ℝ) : Tok n 7 := fun s =>
  ![if s = p then 1 else 0, if s = q then 1 else 0, if s = t then 1 else 0, 0, 0, d, κ]

variable {n : ℕ}

/-- The looped doubling network; only the start vector `v` depends on the power. -/
noncomputable def net (N₀ : ℕ) (v : Fin 7 → ℝ) : SoftNet 7 1 13 :=
  ⟨pos, tok, v, out, fun _ => block (temp N₀), true⟩

theorem score_eq (β : ℝ) (N₀ : ℕ) (v : Fin 7 → ℝ) (p q t j : Fin n) (d κ : ℝ) :
    (block β).score 0 (st p q t d κ) ((net N₀ v).posEmb n j) = if j = p then β else 0 := by
  simp [Block.score, block, st, net, SoftNet.posEmb, Matrix.single_mulVec, Function.update_apply, dotProduct,
    ite_apply, pos, eq_comm]

theorem mlp_apply (β : ℝ) (x : Tok n 7) (s : Fin n) :
    (block β).mlp x s = x s + W₂.mulVec (fun r => max (W₁.mulVec (x s) r + b₁ r) 0) := rfl

/-- The tracked name after the MLP. -/
theorem decode_t (s t tA : Fin n) {e : ℕ} (he : e ≤ 1) :
    ((if (if e = 1 then (1 : ℝ) else 0) = 1 ∧ s = tA then (1 : ℝ) else 0) +
        max ((if s = t then 1 else 0) - (if e = 1 then 1 else 0)) 0) =
      if s = (if e = 1 then tA else t) then 1 else 0 := by
  interval_cases e
  · by_cases h2 : s = t <;> simp [h2]
  · by_cases h1 : s = tA <;> by_cases h2 : s = t <;> simp [h1, h2] <;> split_ifs <;> norm_num

/-- The next digit and the code of the digits after it. -/
theorem decode_code {e' : ℕ} (he' : e' ≤ 1) {κ κ' : ℝ} (hκ : κ = (e' + κ') / 4) :
    (if 1 ≤ e' then (1 : ℝ) else 0) = (if e' = 1 then 1 else 0) ∧
    4 * κ - (if 1 ≤ e' then (1 : ℝ) else 0) = κ' := by
  rw [hκ]
  interval_cases e' <;> refine ⟨by norm_num, ?_⟩ <;> norm_num <;> ring

/-- One loop. -/
theorem step {β : ℝ} (hβ : 3 * (n : ℝ) ≤ Real.exp β) (N₀ : ℕ) (v : Fin 7 → ℝ) (P T : Fin n → Fin n)
    {e e' : ℕ} (he : e ≤ 1) (he' : e' ≤ 1) {κ κ' : ℝ} (hκ : κ = (e' + κ') / 4) (h0 : 0 ≤ κ') (h1 : κ' ≤ 2 / 3) :
    let X : Fin n → Tok n 7 := fun i => st (P i) i (T i) (if e = 1 then 1 else 0) κ
    (block β).apply ((net N₀ v).posEmb n) X = fun i => st (P (P i)) i (if e = 1 then T (P i) else T i)
      (if e' = 1 then 1 else 0) κ' := by
  intro X
  funext i s
  have hs : ∀ j, (block β).score 0 (X i) ((net N₀ v).posEmb n j) = if j = P i then β else 0 := fun j => by
    simp only [X, score_eq]
  have n₁ := near_of_match hβ _ _ hs P
  have n₂ := near_of_match hβ _ _ hs T
  have hκ0 : 0 ≤ κ := by rw [hκ]; positivity
  have hmid : (block β).mid ((net N₀ v).posEmb n) X i s =
      ![if s = P i then 1 else 0, if s = i then 1 else 0, if s = T i then 1 else 0,
      ∑ j, (block β).att ((net N₀ v).posEmb n) X 0 i j * (if s = P j then 1 else 0),
      ∑ j, (block β).att ((net N₀ v).posEmb n) X 0 i j * (if s = T j then 1 else 0),
      if e = 1 then 1 else 0, κ] := by
    funext c
    fin_cases c <;>
      simp [Block.mid, X, st, block, Matrix.add_mulVec, Matrix.single_mulVec, Finset.sum_apply]
  unfold Block.att at hmid
  rw [Block.apply, mlp_apply, hmid, mlp_eq _ (by split_ifs <;> norm_num) (by split_ifs <;> norm_num)
    (n₁ s).1 (n₂ s).1 (by split_ifs <;> norm_num) hκ0, n₁.round s, n₂.gate s (by split_ifs <;> simp),
    code_ge_one hκ h0 h1]
  obtain ⟨d₁, d₂⟩ := decode_code he' hκ
  rw [decode_t s _ _ he, d₂, d₁, st]

theorem embed_eq (N₀ : ℕ) (i a : Fin n) (d κ : ℝ) :
    (net N₀ (bias d κ)).embed n i a = st a i a d κ := by
  funext s c
  change ((if s = i then pos else 0) + (if s = a then tok else 0) + bias d κ) c = _
  fin_cases c <;> split_ifs <;> simp_all [pos, tok, bias, st]

/-- Which names every token holds after `l` loops. -/
theorem state_eq {N₀ : ℕ} (hn : n ≤ N₀) {e : ℕ → ℕ} (he : ∀ l, e l ≤ 1) {κ : ℕ → ℝ}
    (hκ : ∀ l, 0 ≤ κ l ∧ κ l ≤ 2 / 3) (hr : ∀ l, κ l = (e (l + 1) + κ (l + 1)) / 4) (σ : Perm (Fin n)) (l : ℕ) :
    (net N₀ (bias (if e 0 = 1 then 1 else 0) (κ 0))).state n σ l = fun i =>
      st ((σ ^ 2 ^ l) i) i ((σ ^ (1 + ∑ j ∈ Finset.range l, e j * 2 ^ j)) i) (if e l = 1 then 1 else 0) (κ l) := by
  induction l with
  | zero =>
    funext i
    change (net N₀ _).embed n i (σ i) = _
    rw [embed_eq]
    simp
  | succ l ih =>
    change (block (temp N₀)).apply (SoftNet.posEmb _ n) (SoftNet.state _ n σ l) = _
    rw [ih]
    refine (step (temp_spec hn) N₀ _ (σ ^ 2 ^ l : Perm (Fin n))
      (σ ^ (1 + ∑ j ∈ Finset.range l, e j * 2 ^ j) : Perm (Fin n))
      (he l) (he (l + 1)) (hr l) (hκ (l + 1)).1 (hκ (l + 1)).2).trans ?_
    funext i
    simp only [← Perm.mul_apply, ← pow_add]
    have h2 := he l
    congr 1
    · congr 2; ring
    · rw [Finset.sum_range_succ]
      generalize e l = d at h2 ⊢
      interval_cases d
      · simp
      · simp only [ite_true]
        congr 2; ring

/-- **Doubling, upper bound.** One block with fixed position keys works for all sizes `n ≤ N₀`, all numbers of loops `L`
and all powers `1 ≤ k ≤ 2 ^ L`. Only the start vector depends on `k`. -/
theorem computes (N₀ L k : ℕ) (hk : 1 ≤ k) (h : k ≤ 2 ^ L) :
    ∃ v : Fin 7 → ℝ, ∀ n ≤ N₀, (net N₀ v).Computes n L k := by
  obtain ⟨e, he, he0, hz⟩ := exists_binary L (k - 1) (by omega)
  obtain ⟨κ, hκ, hr⟩ := exists_code L e (fun l => (he l).trans one_le_two) he0
  refine ⟨bias (if e 0 = 1 then 1 else 0) (κ 0), fun n hn σ i s hs => ?_⟩
  rw [state_eq hn he hκ hr σ L, ← hz, Nat.add_sub_cancel' hk]
  simp [SoftNet.logit, st, net, out, dotProduct, Fin.sum_univ_succ, hs]

end Double
end PowerDepth
