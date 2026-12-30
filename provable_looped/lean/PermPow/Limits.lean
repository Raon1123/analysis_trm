/-
Exactly where the published network stops being right.
  * right for every `W ≤ 1442094760` address bits            (`published_correct_sharp`)
  * wrong for every `W ≥ 1442094761`, from 48 loops on        (`published_wrong`, `published_threshold`)
  * `W` address bits can serve at most `2 ^ W` items, for any weights (`capacity_exceeded`, `published_capacity`)
The softmax is real and nothing is rounded: `ε = e^(-187/8)` is the attention weight lost per differing address bit,
and the threshold is `(1 + ε)^W ≤ 486/439`, i.e. a leak of at most `47/486`.
-/
import PermPow.Main
import Mathlib.Combinatorics.Colex

namespace PermPow
open Finset

/-- The published weights written out. -/
def lit : Weights where
  S := 4
  c := 5
  E := [[-4,0],[-4,0],[0,-4],[-4,0],[-4,0]]
  e0 := [0,0,0,0,0]
  D := [[7,0,0,0,3],[-4,0,0,0,3]]
  heads := [⟨[[0,0,11,0,0]], [[4,0,0,7,6]], [[0,0,5,0,0],[0,-3,0,0,0]], [[0,6],[0,-3],[9,0],[0,0],[0,0]]⟩]
  W1 := [[0,0,0,-4,0],[-3,-4,0,0,2],[0,0,0,0,0],[0,0,0,0,5],[0,0,0,-3,0],[-3,0,0,5,0],[3,4,0,0,-2],
    [0,0,3,0,0],[0,0,0,0,6],[0,2,0,0,0],[3,0,0,-5,0],[0,0,-3,0,0]]
  c1 := [6,0,0,0,-6,0,0,-5,0,-5,0,-5]
  W2 := [[0,0,0,0,5,5,0,0,0,0,-5,0],[-2,4,0,0,0,5,6,0,-3,-2,0,0],[0,0,0,0,0,0,0,-5,0,0,0,5],
    [0,0,0,0,4,0,0,0,1,0,0,0],[-2,0,0,0,6,0,0,0,0,-2,0,0]]
  c2 := [0,-3,0,-2,0]
  U := [0,-92,0,0,0]
  u0 := -1

theorem published_eq : published = lit := by decide +kernel

variable {ι : Type*} [Fintype ι]

/-- Attention weight of query `i` on key `j` in the published network's block. -/
noncomputable def att (W : ℕ) (g : Bool) (x : State ι) (i j : ι) : ℝ :=
  softmax (fun l => ∑ b ∈ range W, 11 / 4 * x i b 2
    * ((x l b 0 + if g then -1 else 7 / 4) + 7 / 4 * x l b 3 + 3 / 2 * (x l b 4 + 3 / 4))) j

/-- The block of the published network, with all matrix products multiplied out. -/
lemma block_lit (W : ℕ) (g : Bool) (x : State ι) (i : ι) (b : ℕ) :
    let rm := ∑ j, att W g x i j * x j b 1
    let pm := ∑ j, att W g x i j * x j b 2
    let y0 := x i b 0 + (if g then -1 else 7 / 4) - 9 / 8 * rm
    let y1 := x i b 1 + 9 / 16 * rm
    let y2 := x i b 2 + 45 / 16 * pm
    let y3 := x i b 3
    let y4 := x i b 4 + 3 / 4
    let f0 := relu (3 / 2 - y3)
    let f1 := relu (-3 / 4 * y0 - y1 + 1 / 2 * y4)
    let f4 := relu (-3 / 4 * y3 - 3 / 2)
    let f5 := relu (-3 / 4 * y0 + 5 / 4 * y3)
    let f6 := relu (3 / 4 * y0 + y1 - 1 / 2 * y4)
    let f7 := relu (3 / 4 * y2 - 5 / 4)
    let f8 := relu (3 / 2 * y4)
    let f9 := relu (1 / 2 * y1 - 5 / 4)
    let f10 := relu (3 / 4 * y0 - 5 / 4 * y3)
    let f11 := relu (-3 / 4 * y2 - 5 / 4)
    block published W g x i b 0 = clamp (y0 + 5 / 4 * f4 + 5 / 4 * f5 - 5 / 4 * f10) ∧
    block published W g x i b 1
      = clamp (y1 - 1 / 2 * f0 + f1 + 5 / 4 * f5 + 3 / 2 * f6 - 3 / 4 * f8 - 1 / 2 * f9 - 3 / 4) ∧
    block published W g x i b 2 = clamp (y2 - 5 / 4 * f7 + 5 / 4 * f11) ∧
    block published W g x i b 3 = clamp (y3 + f4 + 1 / 4 * f8 - 1 / 2) ∧
    block published W g x i b 4 = clamp (y4 - 1 / 2 * f0 + 3 / 2 * f4 - 1 / 2 * f9) := by
  rw [published_eq]
  have hatt : ∀ j, softmax (fun l => score lit ⟨[[0,0,11,0,0]], [[4,0,0,7,6]], [[0,0,5,0,0],[0,-3,0,0,0]],
      [[0,6],[0,-3],[9,0],[0,0],[0,0]]⟩ W (fun b a => x i b a + vec lit.S (lit.D.getD g.toNat []) a)
        (fun b a => x l b a + vec lit.S (lit.D.getD g.toNat []) a)) j = att W g x i j := by
    intro j
    unfold att
    congr 1
    funext l
    refine sum_congr rfl fun b _ => ?_
    cases g <;> simp [mulVec, dot, vec, lit, sum_range_succ, -mul_eq_mul_left_iff, -mul_eq_mul_right_iff] <;> ring
  have hV0 : ∀ j, mulVec 4 [[0,0,5,0,0],[0,-3,0,0,0]] (fun a => x j b a + vec lit.S (lit.D.getD g.toNat []) a) 0
      = 5 / 4 * x j b 2 := by
    intro j; cases g <;> simp [mulVec, dot, vec, lit, sum_range_succ]
  have hV1 : ∀ j, mulVec 4 [[0,0,5,0,0],[0,-3,0,0,0]] (fun a => x j b a + vec lit.S (lit.D.getD g.toNat []) a) 1
      = -3 / 4 * x j b 1 := by
    intro j; cases g <;> simp [mulVec, dot, vec, lit, sum_range_succ]
  intro rm pm y0 y1 y2 y3 y4
  have e0 : ∑ j, att W g x i j * (5 / 4 * x j b 2) = 5 / 4 * pm := by
    rw [mul_sum]; exact sum_congr rfl fun _ _ => by ring
  have e1 : ∑ j, att W g x i j * (-3 / 4 * x j b 1) = -3 / 4 * rm := by
    rw [mul_sum]; exact sum_congr rfl fun _ _ => by ring
  have hy : ∀ a < 5, (x i b a + vec lit.S (lit.D.getD g.toNat []) a + (lit.heads.map fun H => headOut lit H W
      (fun i b a => x i b a + vec lit.S (lit.D.getD g.toNat []) a) i b a).sum)
      = [y0, y1, y2, y3, y4].getD a 0 := by
    intro a ha
    have hO : (lit.heads.map fun H => headOut lit H W
      (fun i b a => x i b a + vec lit.S (lit.D.getD g.toNat []) a) i b a).sum
      = dot 4 ([[0,6],[0,-3],[9,0],[0,0],[0,0]].getD a []) (fun v => if v = 0 then 5 / 4 * pm else -3 / 4 * rm) := by
      change (([_] : List ℝ)).sum = _
      rw [List.sum_singleton]
      unfold headOut mulVec
      refine dot_congr fun v hv => ?_
      have hv2 : v < 2 := by
        revert hv; interval_cases a <;> simp
      simp only [hatt]
      interval_cases v
      · rw [ite_eq_left rfl, ← e0]
        exact sum_congr rfl fun j _ => by rw [← hV0 j]; rfl
      · rw [ite_eq_right one_ne_zero, ← e1]
        exact sum_congr rfl fun j _ => by rw [← hV1 j]; rfl
    rw [hO]
    interval_cases a <;> cases g <;> simp [dot, vec, lit, sum_range_succ, y0, y1, y2, y3, y4] <;> ring
  intro f0 f1 f4 f5 f6 f7 f8 f9 f10 f11
  set Y : Vec := fun a => x i b a + vec lit.S (lit.D.getD g.toNat []) a + (lit.heads.map fun H => headOut lit H W
      (fun i b a => x i b a + vec lit.S (lit.D.getD g.toNat []) a) i b a).sum with hY
  have hy0 : Y 0 = y0 := hy 0 (by norm_num)
  have hy1 : Y 1 = y1 := hy 1 (by norm_num)
  have hy2 : Y 2 = y2 := hy 2 (by norm_num)
  have hy3 : Y 3 = y3 := hy 3 (by norm_num)
  have hy4 : Y 4 = y4 := hy 4 (by norm_num)
  have hb : ∀ a, block lit W g x i b a = clamp (Y a
      + mulVec 4 lit.W2 (fun f => relu (mulVec 4 lit.W1 Y f + vec 4 lit.c1 f)) a + vec 4 lit.c2 a) := fun _ => rfl
  have hf : ∀ f < 12, relu (mulVec 4 lit.W1 Y f + vec 4 lit.c1 f)
      = [f0, f1, relu 0, relu (5 / 4 * y4), f4, f5, f6, f7, f8, f9, f10, f11].getD f 0 := by
    intro f hf
    interval_cases f <;>
      simp only [mulVec, dot, vec, lit, sum_range_succ, sum_range_zero, List.length_cons, List.length_nil,
        List.getD_cons_zero, List.getD_cons_succ, hy0, hy1, hy2, hy3, hy4, f0, f1, f4, f5, f6, f7, f8, f9, f10, f11] <;>
      congr 1 <;> push_cast <;> ring
  have h2 : ∀ a < 5, mulVec 4 lit.W2 (fun f => relu (mulVec 4 lit.W1 Y f + vec 4 lit.c1 f)) a
      = mulVec 4 lit.W2 (fun f => [f0, f1, relu 0, relu (5 / 4 * y4), f4, f5, f6, f7, f8, f9, f10, f11].getD f 0) a := by
    intro a ha
    exact dot_congr fun f hf' => hf f (hf'.trans_le (by interval_cases a <;> simp [lit]))
  refine ⟨?_, ?_, ?_, ?_, ?_⟩ <;> rw [hb, h2 _ (by norm_num)] <;> congr 1 <;>
    simp only [mulVec, dot, vec, lit, sum_range_succ, sum_range_zero, List.length_cons, List.length_nil,
        List.getD_cons_zero, List.getD_cons_succ, hy0, hy1, hy2, hy3, hy4] <;> push_cast <;> ring

/-! ### One address bit through the block -/

lemma relu_sub (z : ℝ) : relu z - relu (-z) = z := by
  unfold relu; rcases le_total 0 z with h | h
  · rw [max_eq_right h, max_eq_left (by linarith)]; ring
  · rw [max_eq_left h, max_eq_right (by linarith)]; ring

lemma clamp_mem (z : ℝ) : |clamp z| ≤ 1 := by
  unfold clamp; rw [abs_le]; exact ⟨le_max_left _ _, max_le (by norm_num) (min_le_left _ _)⟩
lemma clamp_one {z : ℝ} (h : 1 ≤ z) : clamp z = 1 := by
  unfold clamp; rw [min_eq_left h, max_eq_right (by norm_num)]
lemma clamp_neg {z : ℝ} (h : z ≤ -1) : clamp z = -1 := by
  unfold clamp; exact max_eq_left ((min_le_right _ _).trans h)

lemma relu_pos {z : ℝ} (h : 0 ≤ z) : relu z = z := max_eq_right h
lemma relu_neg {z : ℝ} (h : z ≤ 0) : relu z = 0 := max_eq_left h

lemma relu_cases (z : ℝ) : (0 ≤ z ∧ relu z = z ∧ relu (-z) = 0) ∨ (z ≤ 0 ∧ relu z = 0 ∧ relu (-z) = -z) := by
  rcases le_total 0 z with h | h
  · exact .inl ⟨h, relu_pos h, relu_neg (neg_nonpos.2 h)⟩
  · exact .inr ⟨h, relu_neg h, relu_pos (neg_nonneg.2 h)⟩

/-- The network's update of the answer channel. `A` is the own-address channel, `ρ` the own answer channel, `m`
the attention average of the answer channel. -/
noncomputable def ans (g : Bool) (A ρ m : ℝ) : ℝ :=
  let y0 := A + (if g then -1 else 7 / 4) - 9 / 8 * m
  let y1 := ρ + 9 / 16 * m
  let y4 := A + 3 / 4
  clamp (y1 - 1 / 2 * relu (3 / 2 - A) + relu (-3 / 4 * y0 - y1 + 1 / 2 * y4) + 5 / 4 * relu (-3 / 4 * y0 + 5 / 4 * A)
    + 3 / 2 * relu (3 / 4 * y0 + y1 - 1 / 2 * y4) - 3 / 4 * relu (3 / 2 * y4) - 1 / 2 * relu (1 / 2 * y1 - 5 / 4) - 3 / 4)

noncomputable def ptr (p m : ℝ) : ℝ :=
  let y2 := p + 45 / 16 * m
  clamp (y2 - 5 / 4 * relu (3 / 4 * y2 - 5 / 4) + 5 / 4 * relu (-3 / 4 * y2 - 5 / 4))

/-- Own-address channels are restored exactly, whatever the attention does. -/
lemma block_cell (W : ℕ) (g : Bool) (x : State ι) (i : ι) (b : ℕ) {A : ℝ} (hA : A = 1 ∨ A = -1)
    (h0 : x i b 0 = A) (h3 : x i b 3 = A) (h4 : x i b 4 = A) (h1 : |x i b 1| ≤ 1)
    (hm : |∑ j, att W g x i j * x j b 1| ≤ 1) :
    block published W g x i b 0 = A ∧ block published W g x i b 3 = A ∧ block published W g x i b 4 = A ∧
    block published W g x i b 2 = ptr (x i b 2) (∑ j, att W g x i j * x j b 2) ∧
    block published W g x i b 1 = ans g A (x i b 1) (∑ j, att W g x i j * x j b 1) := by
  obtain ⟨e0, e1, e2, e3, e4⟩ := block_lit W g x i b
  rw [e0, e1, e2, e3, e4, h0, h3, h4]
  set m := ∑ j, att W g x i j * x j b 1
  rw [abs_le] at hm h1
  refine ⟨?_, ?_, ?_, rfl, rfl⟩
  · have := relu_sub (-3 / 4 * (A + (if g then -1 else 7 / 4) - 9 / 8 * m) + 5 / 4 * A)
    rw [show -(-3 / 4 * (A + (if g then -1 else 7 / 4) - 9 / 8 * m) + 5 / 4 * A)
      = 3 / 4 * (A + (if g then -1 else 7 / 4) - 9 / 8 * m) - 5 / 4 * A by ring] at this
    rcases hA with rfl | rfl
    · rw [relu_neg (z := -3 / 4 * 1 - 3 / 2) (by norm_num)]
      apply clamp_one; cases g <;> simp at this ⊢ <;> linarith [hm.1, hm.2]
    · rw [relu_neg (z := -3 / 4 * -1 - 3 / 2) (by norm_num)]
      apply clamp_neg; cases g <;> simp at this ⊢ <;> linarith [hm.1, hm.2]
  · rcases hA with rfl | rfl
    · apply clamp_one; norm_num [relu]
    · apply clamp_neg; norm_num [relu]
  · rw [relu_neg (z := 1 / 2 * (x i b 1 + 9 / 16 * m) - 5 / 4) (by linarith)]
    rcases hA with rfl | rfl
    · apply clamp_one; norm_num [relu]
    · apply clamp_neg; norm_num [relu]

/-- The pointer channel is exact while at least `32/45` of the signal survives. -/
lemma ptr_exact {p m τ : ℝ} (hτ : τ = 1 ∨ τ = -1) (hp : |p| ≤ 1) (hm : 32 / 45 ≤ τ * m) : ptr p m = τ := by
  rw [abs_le] at hp
  unfold ptr
  rcases hτ with rfl | rfl
  · apply clamp_one
    rw [relu_neg (z := -3 / 4 * (p + 45 / 16 * m) - 5 / 4) (by linarith)]
    unfold relu; rcases max_cases 0 (3 / 4 * (p + 45 / 16 * m) - 5 / 4) with h | h <;> linarith
  · apply clamp_neg
    rw [relu_neg (z := 3 / 4 * (p + 45 / 16 * m) - 5 / 4) (by linarith)]
    unfold relu; rcases max_cases 0 (-3 / 4 * (p + 45 / 16 * m) - 5 / 4) with h | h <;> linarith

/-- `ans` with the last ReLU dropped (it is never active) and the pair `relu z`, `relu (-z)` made visible. -/
lemma ans_eq (g : Bool) {A ρ m : ℝ} (hρ : |ρ| ≤ 1) (hm : |m| ≤ 1) :
    ans g A ρ m = clamp (ρ + 9 / 16 * m - 1 / 2 * relu (3 / 2 - A)
      + relu (-A / 4 - ρ + 9 / 32 * m + 3 / 8 - 3 / 4 * (if g then -1 else 7 / 4))
      + 5 / 4 * relu (A / 2 + 27 / 32 * m - 3 / 4 * (if g then -1 else 7 / 4))
      + 3 / 2 * relu (-(-A / 4 - ρ + 9 / 32 * m + 3 / 8 - 3 / 4 * (if g then -1 else 7 / 4)))
      - 3 / 4 * relu (3 / 2 * (A + 3 / 4)) - 3 / 4) := by
  rw [abs_le] at hρ hm
  simp only [ans]
  rw [relu_neg (z := 1 / 2 * (ρ + 9 / 16 * m) - 5 / 4) (by linarith)]
  ring_nf

/-- With digit 1 the answer channel is exact while at least `196/243` of the signal survives. -/
lemma ans_exact {A ρ m τ : ℝ} (hA : A = 1 ∨ A = -1) (hτ : τ = 1 ∨ τ = -1) (hρ : |ρ| ≤ 1) (hm1 : |m| ≤ 1)
    (hm : 196 / 243 ≤ τ * m) : ans true A ρ m = τ := by
  rw [ans_eq true hρ hm1]
  rw [abs_le] at hρ hm1
  simp only [ite_true]
  rcases hA with rfl | rfl
  · rw [relu_pos (z := 3 / 2 - 1) (by norm_num), relu_pos (z := 3 / 2 * (1 + 3 / 4)) (by norm_num)]
    rcases hτ with rfl | rfl <;>
      obtain ⟨h1, e1, e2⟩ | ⟨h1, e1, e2⟩ := relu_cases (-1 / 4 - ρ + 9 / 32 * m + 3 / 8 - 3 / 4 * -1) <;>
      obtain ⟨h2, e3, -⟩ | ⟨h2, e3, -⟩ := relu_cases (1 / 2 + 27 / 32 * m - 3 / 4 * -1) <;>
      rw [e1, e2, e3] <;> first | (apply clamp_one; linarith) | (apply clamp_neg; linarith)
  · rw [relu_pos (z := 3 / 2 - -1) (by norm_num), relu_neg (z := 3 / 2 * (-1 + 3 / 4)) (by norm_num)]
    rcases hτ with rfl | rfl <;>
      obtain ⟨h1, e1, e2⟩ | ⟨h1, e1, e2⟩ := relu_cases (- -1 / 4 - ρ + 9 / 32 * m + 3 / 8 - 3 / 4 * -1) <;>
      obtain ⟨h2, e3, -⟩ | ⟨h2, e3, -⟩ := relu_cases (-1 / 2 + 27 / 32 * m - 3 / 4 * -1) <;>
      rw [e1, e2, e3] <;> first | (apply clamp_one; linarith) | (apply clamp_neg; linarith)

/-- With digit 0 the answer channel keeps an exact value, whatever the attention does. -/
lemma ans_keep {A ρ m : ℝ} (hA : A = 1 ∨ A = -1) (hρ : ρ = 1 ∨ ρ = -1) (hm1 : |m| ≤ 1) : ans false A ρ m = ρ := by
  rw [ans_eq false (by rcases hρ with rfl | rfl <;> norm_num) hm1]
  rw [abs_le] at hm1
  simp only [Bool.false_eq_true, ite_false]
  rcases hA with rfl | rfl
  · rw [relu_pos (z := 3 / 2 - 1) (by norm_num), relu_pos (z := 3 / 2 * (1 + 3 / 4)) (by norm_num)]
    rcases hρ with rfl | rfl <;> [
      obtain ⟨h1, e1, e2⟩ | ⟨h1, e1, e2⟩ := relu_cases (-1 / 4 - 1 + 9 / 32 * m + 3 / 8 - 3 / 4 * (7 / 4));
      obtain ⟨h1, e1, e2⟩ | ⟨h1, e1, e2⟩ := relu_cases (-1 / 4 - -1 + 9 / 32 * m + 3 / 8 - 3 / 4 * (7 / 4))] <;>
      obtain ⟨h2, e3, -⟩ | ⟨h2, e3, -⟩ := relu_cases (1 / 2 + 27 / 32 * m - 3 / 4 * (7 / 4)) <;>
      rw [e1, e2, e3] <;> first | (apply clamp_one; linarith) | (apply clamp_neg; linarith)
  · rw [relu_pos (z := 3 / 2 - -1) (by norm_num), relu_neg (z := 3 / 2 * (-1 + 3 / 4)) (by norm_num),
      relu_neg (z := -1 / 2 + 27 / 32 * m - 3 / 4 * (7 / 4)) (by linarith)]
    rcases hρ with rfl | rfl <;> [
      obtain ⟨h1, e1, e2⟩ | ⟨h1, e1, e2⟩ := relu_cases (- -1 / 4 - 1 + 9 / 32 * m + 3 / 8 - 3 / 4 * (7 / 4));
      obtain ⟨h1, e1, e2⟩ | ⟨h1, e1, e2⟩ := relu_cases (- -1 / 4 - -1 + 9 / 32 * m + 3 / 8 - 3 / 4 * (7 / 4))] <;>
      rw [e1, e2] <;> first | (apply clamp_one; linarith) | (apply clamp_neg; linarith)

/-- Below the threshold the update of an answer bit `0` (channel value `+1`) is the expanding map
`m ↦ 243/128 m - 17/32`. -/
lemma ans_expand {ρ m : ℝ} (hρ : |ρ| ≤ 1) (hm1 : |m| ≤ 1) (h : ρ ≤ 9 / 32 * m + 7 / 8) :
    ans true 1 ρ m = clamp (243 / 128 * m - 17 / 32) := by
  rw [abs_le] at hρ hm1
  unfold ans
  simp only [ite_true]
  rw [relu_neg (z := 1 / 2 * (ρ + 9 / 16 * m) - 5 / 4) (by linarith),
    relu_neg (z := 3 / 4 * (1 + -1 - 9 / 8 * m) + (ρ + 9 / 16 * m) - 1 / 2 * (1 + 3 / 4)) (by linarith),
    relu_pos (z := -3 / 4 * (1 + -1 - 9 / 8 * m) - (ρ + 9 / 16 * m) + 1 / 2 * (1 + 3 / 4)) (by linarith),
    relu_pos (z := -3 / 4 * (1 + -1 - 9 / 8 * m) + 5 / 4 * 1) (by linarith),
    relu_pos (z := 3 / 2 - 1) (by norm_num), relu_pos (z := 3 / 2 * (1 + 3 / 4)) (by norm_num)]
  congr 1; ring


/-! ### The attention weights, exactly -/

/-- `e^(-187/8)`: what one differing address bit costs in attention weight. -/
noncomputable def eps : ℝ := Real.exp (-(187 / 8))

lemma eps_pos : 0 < eps := Real.exp_pos _

/-- Channel value that encodes bit `b` of `m`: `-1` for a set bit, `+1` for a clear one. -/
def nb (m b : ℕ) : ℝ := if m.testBit b then -1 else 1

lemma nb_cases (m b : ℕ) : nb m b = 1 ∨ nb m b = -1 := by unfold nb; split_ifs <;> simp
lemma nb_abs (m b : ℕ) : |nb m b| ≤ 1 := by rcases nb_cases m b with h | h <;> rw [h] <;> norm_num

section
variable {ι : Type*} [Fintype ι]

/-- `∑_l ε^(number of address bits in which l differs from t)`. The right token `t` gets the share `1 / Zed`. -/
noncomputable def Zed (W : ℕ) (addr : ι → ℕ) (t : ι) : ℝ := ∑ l, eps ^ (diff W (addr t) (addr l)).card

noncomputable def wt (W : ℕ) (addr : ι → ℕ) (t j : ι) : ℝ := eps ^ (diff W (addr t) (addr j)).card / Zed W addr t

variable {W : ℕ} {addr : ι → ℕ}

lemma diff_self (W m : ℕ) : diff W m m = ∅ := by simp [diff]

lemma one_le_Zed (t : ι) : 1 ≤ Zed W addr t := by
  have := single_le_sum (f := fun l => eps ^ (diff W (addr t) (addr l)).card) (s := univ)
    (fun _ _ => (pow_pos eps_pos _).le) (mem_univ t)
  rw [diff_self, card_empty, pow_zero] at this
  exact this

lemma wt_nonneg (t j : ι) : 0 ≤ wt W addr t j :=
  div_nonneg (pow_pos eps_pos _).le (zero_le_one.trans (one_le_Zed t))

lemma wt_le (t j : ι) : wt W addr t j ≤ eps ^ (diff W (addr t) (addr j)).card :=
  div_le_self (pow_pos eps_pos _).le (one_le_Zed t)

lemma wt_self (t : ι) : wt W addr t t = 1 / Zed W addr t := by simp [wt, diff_self]

lemma wt_sum (t : ι) : ∑ j, wt W addr t j = 1 := by
  unfold wt; rw [← sum_div]; exact div_self (zero_lt_one.trans_le (one_le_Zed t)).ne'

/-- If all but the tokens in `B` carry the value `τ`, the attention average is at least `1 - 2 · weight of B`. -/
lemma avg_ge (t : ι) (B : Finset ι) (v : ι → ℝ) {τ : ℝ} (hτ : τ = 1 ∨ τ = -1) (hv : ∀ j, |v j| ≤ 1)
    (hB : ∀ j ∉ B, v j = τ) : 1 - 2 * ∑ j ∈ B, wt W addr t j ≤ τ * ∑ j, wt W addr t j * v j := by
  classical
  have h : ∑ j, wt W addr t j * (1 - 2 * if j ∈ B then 1 else 0) = 1 - 2 * ∑ j ∈ B, wt W addr t j := by
    simp_rw [mul_sub, mul_one]
    rw [sum_sub_distrib, wt_sum, mul_sum]
    congr 1
    simp only [mul_ite, mul_one, mul_zero]
    rw [← sum_filter, filter_mem_eq_inter, univ_inter]
    exact sum_congr rfl fun _ _ => mul_comm _ _
  rw [← h, mul_sum]
  refine sum_le_sum fun j _ => ?_
  rw [mul_left_comm]
  refine mul_le_mul_of_nonneg_left ?_ (wt_nonneg t j)
  by_cases hj : j ∈ B
  · have := abs_le.1 (hv j)
    rw [ite_eq_left hj]; rcases hτ with rfl | rfl <;> linarith [this.1, this.2]
  · rw [ite_eq_right hj, hB j hj]; rcases hτ with rfl | rfl <;> norm_num

lemma avg_self (t : ι) (v : ι → ℝ) {τ : ℝ} (hτ : τ = 1 ∨ τ = -1) (hv : ∀ j, |v j| ≤ 1) (ht : v t = τ) :
    2 / Zed W addr t - 1 ≤ τ * ∑ j, wt W addr t j * v j := by
  classical
  refine le_trans (le_of_eq ?_) (avg_ge t (univ.erase t) v hτ hv fun j hj => ?_)
  · have := add_sum_erase univ (wt W addr t) (mem_univ t)
    rw [wt_sum, wt_self] at this
    rw [show ∑ j ∈ univ.erase t, wt W addr t j = 1 - 1 / Zed W addr t by linarith]; ring
  · rw [show j = t by simpa using hj]; exact ht

lemma avg_abs (t : ι) (v : ι → ℝ) (hv : ∀ j, |v j| ≤ 1) : |∑ j, wt W addr t j * v j| ≤ 1 := by
  refine (abs_sum_le_sum_abs _ _).trans ?_
  rw [← wt_sum (W := W) (addr := addr) t]
  refine sum_le_sum fun j _ => ?_
  rw [abs_mul, abs_of_nonneg (wt_nonneg t j)]
  exact mul_le_of_le_one_right (wt_nonneg t j) (hv j)

/-- States whose own-address and pointer channels are exact; the answer channel may be anything in `[-1, 1]`. -/
def Ptr (W : ℕ) (addr : ι → ℕ) (P : ι → ι) (x : State ι) : Prop :=
  ∀ i, ∀ b < W, (x i b 0 = nb (addr i) b ∧ x i b 3 = nb (addr i) b ∧ x i b 4 = nb (addr i) b)
    ∧ x i b 2 = nb (addr (P i)) b ∧ |x i b 1| ≤ 1

variable {P R : ι → ι} {x : State ι}

/-- With exact pointers, token `i` looks at `P i`, and the weight falls off by exactly `ε` per differing bit. -/
lemma att_eq (hx : Ptr W addr P x) (g : Bool) (i j : ι) : att W g x i j = wt W addr (P i) j := by
  set C : ℝ := ∑ b ∈ range W, (187 / 16 + 11 / 4 * nb (addr (P i)) b * ((if g then -1 else 7 / 4) + 9 / 8)) with hC
  have hs : ∀ l, ∑ b ∈ range W, 11 / 4 * x i b 2
      * ((x l b 0 + if g then -1 else 7 / 4) + 7 / 4 * x l b 3 + 3 / 2 * (x l b 4 + 3 / 4))
      = C + (diff W (addr (P i)) (addr l)).card * (-(187 / 8)) := by
    intro l
    rw [diff, card_filter, Nat.cast_sum, sum_mul, hC, ← sum_add_distrib]
    refine sum_congr rfl fun b hb => ?_
    obtain ⟨⟨h0, h3, h4⟩, -, -⟩ := hx l b (mem_range.1 hb)
    rw [h0, h3, h4, (hx i b (mem_range.1 hb)).2.1]
    unfold nb
    cases (addr (P i)).testBit b <;> cases (addr l).testBit b <;> simp <;> ring
  unfold att softmax wt Zed
  simp_rw [hs, Real.exp_add, Real.exp_natCast_mul]
  rw [← mul_sum]
  exact mul_div_mul_left _ _ (Real.exp_pos _).ne'

/-- Pointers stay exact, and square, while every right token keeps a share of at least `77/90`. -/
lemma ptr_step (hx : Ptr W addr P x) (hZ : ∀ t, Zed W addr t ≤ 90 / 77) (g : Bool) :
    Ptr W addr (fun i => P (P i)) (block published W g x) ∧
    ∀ i, ∀ b < W, block published W g x i b 1
      = ans g (nb (addr i) b) (x i b 1) (∑ j, wt W addr (P i) j * x j b 1) := by
  have key : ∀ i, ∀ b < W, _ := fun i b hb => block_cell W g x i b (nb_cases (addr i) b)
    (hx i b hb).1.1 (hx i b hb).1.2.1 (hx i b hb).1.2.2 (hx i b hb).2.2
    (by simp_rw [att_eq hx]; exact avg_abs _ _ fun j => (hx j b hb).2.2)
  simp_rw [att_eq hx] at key
  refine ⟨fun i b hb => ?_, fun i b hb => (key i b hb).2.2.2.2⟩
  obtain ⟨k0, k3, k4, k2, k1⟩ := key i b hb
  refine ⟨⟨k0, k3, k4⟩, ?_, by rw [k1]; exact clamp_mem _⟩
  rw [k2]
  have hp : ∀ j, x j b 2 = nb (addr (P j)) b := fun j => (hx j b hb).2.1
  refine ptr_exact (nb_cases _ _) (by rw [hp]; exact nb_abs _ _) (le_trans ?_
    (avg_self (P i) _ (nb_cases _ _) (fun j => by rw [hp]; exact nb_abs _ _) (hp (P i))))
  have : 77 / 90 ≤ 1 / Zed W addr (P i) := by
    rw [le_div_iff₀ (zero_lt_one.trans_le (one_le_Zed _))]; linarith [hZ (P i)]
  rw [show 2 / Zed W addr (P i) = 2 * (1 / Zed W addr (P i)) by ring]; linarith

/-- All channels exact. -/
def Full (W : ℕ) (addr : ι → ℕ) (P R : ι → ι) (x : State ι) : Prop :=
  Ptr W addr P x ∧ ∀ i, ∀ b < W, x i b 1 = nb (addr (R i)) b

lemma full_step (hx : Full W addr P R x) (hZ : ∀ t, Zed W addr t ≤ 486 / 439) (g : Bool) :
    Full W addr (fun i => P (P i)) (fun i => if g then R (P i) else R i) (block published W g x) := by
  obtain ⟨h1, h2⟩ := ptr_step hx.1 (fun t => (hZ t).trans (by norm_num)) g
  refine ⟨h1, fun i b hb => ?_⟩
  rw [h2 i b hb]
  have hab : |∑ j, wt W addr (P i) j * x j b 1| ≤ 1 := avg_abs _ _ fun j => (hx.1 j b hb).2.2
  cases g
  · rw [hx.2 i b hb]; exact ans_keep (nb_cases _ _) (nb_cases _ _) hab
  · refine ans_exact (nb_cases _ _) (nb_cases _ _) (hx.1 i b hb).2.2 hab (le_trans ?_
      (avg_self (P i) _ (nb_cases _ _) (fun j => (hx.1 j b hb).2.2) (hx.2 (P i) b hb)))
    have : 439 / 486 ≤ 1 / Zed W addr (P i) := by
      rw [le_div_iff₀ (zero_lt_one.trans_le (one_le_Zed _))]; linarith [hZ (P i)]
    rw [show 2 / Zed W addr (P i) = 2 * (1 / Zed W addr (P i)) by ring]; linarith

lemma full_embed (σ : Equiv.Perm ι) :
    Full W addr ⇑(σ ^ 1) ⇑(σ ^ 0) (embed published addr fun i => addr (σ i)) := by
  have h := embed_good (addr := addr) (W := W) published_check σ
  have hc : published.c = 5 := by rw [published_eq]; rfl
  have hn : ∀ m b, ((-(sg (m.testBit b)) : ℤ) : ℝ) = nb m b := by
    intro m b; unfold nb sg; split_ifs <;> simp
  refine ⟨fun i b hb => ⟨⟨?_, ?_, ?_⟩, ?_, ?_⟩, fun i b hb => ?_⟩
  · rw [h i b hb 0 (by rw [hc]; norm_num), ← hn]; simp [phiQ, publishedCert, cellAt]
  · rw [h i b hb 3 (by rw [hc]; norm_num), ← hn]; simp [phiQ, publishedCert, cellAt]
  · rw [h i b hb 4 (by rw [hc]; norm_num), ← hn]; simp [phiQ, publishedCert, cellAt]
  · rw [h i b hb 2 (by rw [hc]; norm_num), ← hn]; simp [phiQ, publishedCert, cellAt]
  · exact clamp_mem _
  · rw [h i b hb 1 (by rw [hc]; norm_num), ← hn]; simp [phiQ, publishedCert, cellAt]

lemma full_run (hZ : ∀ t, Zed W addr t ≤ 486 / 439) (σ : Equiv.Perm ι) (gs : List Bool) :
    ∀ (e m : ℕ) (x : State ι), Full W addr ⇑(σ ^ e) ⇑(σ ^ m) x →
      Full W addr ⇑(σ ^ (e * 2 ^ gs.length)) ⇑(σ ^ (m + e * value gs)) (run published W gs x) := by
  induction gs with
  | nil => intro e m x hx; simpa [value, run] using hx
  | cons g gs ih =>
    intro e m x hx
    have h1 := full_step hx hZ g
    have h2 : Full W addr ⇑(σ ^ (2 * e)) ⇑(σ ^ (m + e * g.toNat)) (block published W g x) := by
      convert h1 using 1
      · funext i; rw [two_mul, pow_add]; rfl
      · funext i; cases g
        · simp
        · simp [pow_add]
    have h3 := ih _ _ _ h2
    have e1 : e * 2 ^ (g :: gs).length = 2 * e * 2 ^ gs.length := by rw [List.length_cons, pow_succ]; ring
    have e2 : m + e * value (g :: gs) = m + e * g.toNat + 2 * e * value gs := by rw [value]; ring
    rw [e1, e2]; exact h3

omit [Fintype ι] in
lemma logit_eq (x : State ι) (i : ι) (b : ℕ) : logit published x i b = -23 * x i b 1 - 1 / 4 := by
  rw [published_eq]
  simp [logit, dot, lit, sum_range_succ]; ring

/-- **Sufficient condition.** The published network is right, for all exponents, whenever every token would keep a
share of at least `439/486` of the attention aimed at it. -/
theorem right_of_Zed (hZ : ∀ t, Zed W addr t ≤ 486 / 439) (σ : Equiv.Perm ι) {T k : ℕ} (hk : k < 2 ^ T) (i : ι) :
    Answers published W addr σ T k i (addr ((σ ^ k) i)) := by
  intro b hb
  have h := full_run hZ σ (digits T k) 1 0 _ (full_embed σ)
  rw [value_digits, Nat.mod_eq_of_lt hk, one_mul k, zero_add] at h
  unfold forward
  rw [logit_eq, h.2 i b hb]
  unfold nb sgn; split_ifs <;> norm_num

/-- Sums over tokens of a function of the differing bits, bounded by the sum over the whole address cube. -/
lemma sum_diff_le {M : ℕ} (hMW : M ≤ W) (hinj : Function.Injective addr) (hlt : ∀ j, addr j < 2 ^ M) (t : ι)
    (F : Finset ℕ → ℝ) (hF : ∀ S, 0 ≤ F S) :
    ∑ l, F (diff W (addr t) (addr l)) ≤ ∑ S ∈ (range M).powerset, F S := by
  have hW : ∀ j, addr j < 2 ^ W := fun j => (hlt j).trans_le (Nat.pow_le_pow_right (by norm_num) hMW)
  rw [← sum_image (s := univ) (g := fun l => diff W (addr t) (addr l)) (f := F)
    (fun i _ j _ hij => hinj (diff_inj (hW i) (hW j) hij))]
  refine sum_le_sum_of_subset_of_nonneg ?_ fun S _ _ => hF S
  intro S hS
  obtain ⟨j, -, rfl⟩ := mem_image.1 hS
  refine mem_powerset.2 fun b hb => ?_
  simp only [diff, mem_filter] at hb
  rw [mem_range]
  by_contra hbM
  have hw := Nat.pow_le_pow_right (n := 2) (by norm_num) (not_lt.1 hbM)
  exact hb.2 (by rw [Nat.testBit_lt_two_pow ((hlt t).trans_le hw), Nat.testBit_lt_two_pow ((hlt j).trans_le hw)])

lemma sum_powerset_eps (M : ℕ) : ∑ S ∈ (range M).powerset, eps ^ S.card = (1 + eps) ^ M := by
  have := Finset.sum_pow_mul_eq_add_pow eps 1 (range M)
  simp only [one_pow, mul_one, card_range] at this
  rw [this, add_comm]

lemma Zed_le {M : ℕ} (hMW : M ≤ W) (hinj : Function.Injective addr) (hlt : ∀ j, addr j < 2 ^ M) (t : ι) :
    Zed W addr t ≤ (1 + eps) ^ M := by
  rw [← sum_powerset_eps]
  exact sum_diff_le hMW hinj hlt t (fun S => eps ^ S.card) fun S => (pow_pos eps_pos _).le

lemma eps_lt_one : eps < 1 := by unfold eps; rw [Real.exp_lt_one_iff]; norm_num

lemma Zed_le_card (hinj : Function.Injective addr) (hlt : ∀ j, addr j < 2 ^ W) (t : ι) :
    Zed W addr t ≤ 1 + (Fintype.card ι - 1) * eps := by
  classical
  unfold Zed
  rw [← add_sum_erase _ _ (mem_univ t), diff_self, card_empty, pow_zero]
  refine add_le_add le_rfl ((sum_le_card_nsmul _ _ eps fun l hl => ?_).trans (le_of_eq ?_))
  · refine pow_le_of_le_one eps_pos.le eps_lt_one.le fun h0 => (mem_erase.1 hl).1 ?_
    exact hinj (diff_inj (hlt l) (hlt t) ((card_eq_zero.1 h0).trans (diff_self W _).symm))
  · rw [card_erase_of_mem (mem_univ t), card_univ, nsmul_eq_mul, Nat.cast_pred (Fintype.card_pos_iff.2 ⟨t⟩)]
end

/-! ### A set of items on which the network fails -/

/-- The number whose set bits are `S`. -/
def num (S : Finset ℕ) : ℕ := ∑ i ∈ S, 2 ^ i

lemma num_testBit (S : Finset ℕ) (b : ℕ) : (num S).testBit b = decide (b ∈ S) := by
  have h : b ∈ (num S).bitIndices.toFinset ↔ b ∈ S := by unfold num; rw [toFinset_bitIndices_sum_two_pow]
  rw [List.mem_toFinset, Nat.mem_bitIndices] at h
  by_cases hb : b ∈ S
  · rw [h.2 hb, decide_eq_true hb]
  · rw [decide_eq_false hb]; exact Bool.eq_false_iff.2 fun h' => hb (h.1 h')

/-- Sets of at most `M / 4` of the first `M` bit positions. -/
abbrev Near (M : ℕ) := {D : Finset ℕ // D ∈ (range M).powerset.filter fun D => D.card ≤ M / 4}

/-- The items: addresses with few set bits (`false`) and their complements (`true`). -/
abbrev Item (M : ℕ) := Bool × Near M

section
variable {M W : ℕ}

lemma near_sub (D : Near M) : D.1 ⊆ range M := mem_powerset.1 (mem_filter.1 D.2).1
lemma near_card (D : Near M) : D.1.card ≤ M / 4 := (mem_filter.1 D.2).2

def bitsOf (l : Item M) : Finset ℕ := if l.1 then range M \ l.2.1 else l.2.1

def itemAddr (M : ℕ) (l : Item M) : ℕ := num (bitsOf l)

lemma bitsOf_sub (l : Item M) : bitsOf l ⊆ range M := by
  unfold bitsOf; split_ifs
  · exact sdiff_subset
  · exact near_sub _

lemma itemAddr_lt (l : Item M) : itemAddr M l < 2 ^ M := by
  refine Nat.lt_pow_two_of_testBit _ fun b hb => ?_
  rw [itemAddr, num_testBit]
  exact decide_eq_false fun h => absurd (mem_range.1 (bitsOf_sub l h)) (not_lt.2 hb)

lemma itemAddr_inj (hM : 100 ≤ M) : Function.Injective (itemAddr M) := by
  intro l l' h
  have hb : bitsOf l = bitsOf l' := by
    ext b
    have := congrArg (·.testBit b) h
    simpa [itemAddr, num_testBit] using this
  have hc : ∀ D : Near M, 3 * (M / 4) ≤ (range M \ D.1).card := by
    intro D; rw [card_sdiff_of_subset (near_sub D), card_range]; have := near_card D; omega
  obtain ⟨c, D⟩ := l
  obtain ⟨c', D'⟩ := l'
  cases c <;> cases c' <;> simp only [bitsOf, Bool.false_eq_true, ite_false, ite_true] at hb
  · rw [Subtype.ext hb]
  · have h1 := hc D'; have h2 := near_card D; rw [← hb] at h1; omega
  · have h1 := hc D; have h2 := near_card D'; rw [hb] at h1; omega
  · have : D.1 = D'.1 := by
      rw [← Finset.sdiff_sdiff_eq_self (near_sub D), hb, Finset.sdiff_sdiff_eq_self (near_sub D')]
    rw [Subtype.ext this]

/-- Every item whose set is nonempty and avoids bit 0 changes places with its complement; all others stay. -/
def swapFun (l : Item M) : Item M := if l.2.1 = ∅ ∨ 0 ∈ l.2.1 then l else (!l.1, l.2)

lemma swapFun_invol : Function.Involutive (swapFun (M := M)) := by
  intro l; unfold swapFun
  by_cases h : l.2.1 = ∅ ∨ 0 ∈ l.2.1
  · rw [ite_eq_left h, ite_eq_left h]
  · rw [ite_eq_right h]; simp only; rw [ite_eq_right h, Bool.not_not]

def swapPerm (M : ℕ) : Equiv.Perm (Item M) := swapFun_invol.toPerm

/-- The item with address 0. -/
def item0 (M : ℕ) : Item M := (false, ⟨∅, by simp⟩)

lemma item0_addr : itemAddr M (item0 M) = 0 := by simp [itemAddr, item0, bitsOf, num]
lemma item0_fixed : swapPerm M (item0 M) = item0 M := by
  show swapFun (item0 M) = item0 M; exact ite_eq_left (.inl rfl)

lemma diff_items (hMW : M ≤ W) (l l' : Item M) :
    diff W (itemAddr M l) (itemAddr M l') = symmDiff (bitsOf l) (bitsOf l') := by
  ext b
  simp only [diff, mem_filter, mem_range, itemAddr, num_testBit, mem_symmDiff, ne_eq, decide_eq_decide]
  have h1 := @bitsOf_sub _ l b
  have h2 := @bitsOf_sub _ l' b
  rw [mem_range] at h1 h2
  constructor
  · rintro ⟨-, h⟩; tauto
  · rintro (⟨h, h'⟩ | ⟨h, h'⟩)
    · exact ⟨(h1 h).trans_le hMW, by tauto⟩
    · exact ⟨(h2 h).trans_le hMW, by tauto⟩

lemma eps_le : eps ≤ 1 / 10 ^ 10 := by
  unfold eps
  rw [Real.exp_neg, one_div]
  refine inv_anti₀ (by norm_num) ?_
  have h : Real.exp (187 / 8) = Real.exp 1 ^ 23 * Real.exp (3 / 8) := by
    rw [← Real.exp_natCast_mul, ← Real.exp_add]; norm_num
  rw [h]
  have h1 : (2.718 : ℝ) ^ 23 ≤ Real.exp 1 ^ 23 :=
    pow_le_pow_left₀ (by norm_num) (by linarith [Real.exp_one_gt_d9]) _
  have h2 : (1.375 : ℝ) ≤ Real.exp (3 / 8) := by linarith [Real.add_one_le_exp (3 / 8 : ℝ)]
  calc (10 : ℝ) ^ 10 ≤ 2.718 ^ 23 * 1.375 := by norm_num
    _ ≤ _ := mul_le_mul h1 h2 (by norm_num) (by positivity)

/-- `2 ^ M` tokens at distance `M / 4` or more weigh next to nothing. -/
lemma tiny (hM : 100 ≤ M) {d : ℕ} (hd : M / 4 ≤ d) : (2 : ℝ) ^ M * eps ^ d ≤ 1 / 10 ^ 20 := by
  have h1 : (2 : ℝ) ^ M ≤ 2 ^ (4 * (M / 4) + 3) := pow_le_pow_right₀ (by norm_num) (by omega)
  have h2 : eps ^ d ≤ eps ^ (M / 4) := pow_le_pow_of_le_one eps_pos.le eps_lt_one.le hd
  have h3 : eps ^ (M / 4) ≤ (1 / 10 ^ 10) ^ (M / 4) := pow_le_pow_left₀ eps_pos.le eps_le _
  have h4 : (16 * (1 / 10 ^ 10) : ℝ) ^ (M / 4) ≤ (16 * (1 / 10 ^ 10)) ^ 25 :=
    pow_le_pow_of_le_one (by norm_num) (by norm_num) (by omega)
  calc (2 : ℝ) ^ M * eps ^ d ≤ 2 ^ (4 * (M / 4) + 3) * (1 / 10 ^ 10) ^ (M / 4) :=
        mul_le_mul h1 (h2.trans h3) (pow_nonneg eps_pos.le _) (by positivity)
    _ = 8 * (16 * (1 / 10 ^ 10)) ^ (M / 4) := by rw [pow_add, pow_mul, mul_pow]; norm_num; ring
    _ ≤ 8 * (16 * (1 / 10 ^ 10)) ^ 25 := by linarith
    _ ≤ 1 / 10 ^ 20 := by norm_num

lemma card_near : (Fintype.card (Near M) : ℝ) ≤ 2 ^ M := by
  rw [Fintype.card_coe]
  have := card_filter_le (range M).powerset fun D => D.card ≤ M / 4
  rw [card_powerset, card_range] at this
  exact_mod_cast this

/-- For an item near address 0, the complements together get almost no attention. -/
lemma far_wt (hM : 100 ≤ M) (hMW : M ≤ W) (D : Near M) :
    ∑ D' : Near M, wt W (itemAddr M) (false, D) (true, D') ≤ 1 / 10 ^ 20 := by
  refine le_trans ?_ (tiny hM (d := M / 4) le_rfl)
  refine (sum_le_card_nsmul _ _ (eps ^ (M / 4)) fun D' _ => (wt_le _ _).trans ?_).trans ?_
  · refine pow_le_pow_of_le_one eps_pos.le eps_lt_one.le ?_
    rw [diff_items hMW]
    have h : range M \ (D.1 ∪ D'.1) ⊆ symmDiff (bitsOf (false, D)) (bitsOf (true, D')) := by
      intro b hb
      simp only [mem_sdiff, mem_union, not_or] at hb
      simp [bitsOf, mem_symmDiff, hb.1, hb.2.1, hb.2.2]
    have h1 := card_le_card h
    rw [card_sdiff_of_subset (union_subset (near_sub D) (near_sub D')), card_range] at h1
    have := card_union_le D.1 D'.1
    have := near_card D; have := near_card D'; omega
  · rw [nsmul_eq_mul, card_univ]
    exact mul_le_mul_of_nonneg_right card_near (pow_nonneg eps_pos.le _)

/-- The attention normaliser at item 0 is that of the full address cube, up to `1e-20`. -/
lemma Zed_item0 (hM : 100 ≤ M) (hMW : M ≤ W) :
    (1 + eps) ^ M - 1 / 10 ^ 20 ≤ Zed W (itemAddr M) (item0 M) := by
  have h1 : ∑ D : Near M, eps ^ D.1.card ≤ Zed W (itemAddr M) (item0 M) := by
    unfold Zed
    rw [Fintype.sum_prod_type, Fintype.sum_bool]
    refine le_trans (le_of_eq ?_) (le_add_of_nonneg_left (sum_nonneg fun _ _ => (pow_pos eps_pos _).le))
    refine sum_congr rfl fun D _ => ?_
    rw [diff_items hMW]
    exact congrArg (fun S : Finset ℕ => eps ^ S.card) (bot_symmDiff D.1).symm
  have h2 : ∑ D : Near M, eps ^ D.1.card
      = ∑ D ∈ (range M).powerset.filter (fun D => D.card ≤ M / 4), eps ^ D.card :=
    sum_coe_sort ((range M).powerset.filter fun D => D.card ≤ M / 4) fun D => eps ^ D.card
  have h3 := sum_filter_add_sum_filter_not (range M).powerset (fun D => D.card ≤ M / 4) fun D => eps ^ D.card
  rw [sum_powerset_eps] at h3
  have h4 : ∑ D ∈ (range M).powerset.filter (fun D => ¬ D.card ≤ M / 4), eps ^ D.card ≤ 1 / 10 ^ 20 := by
    refine le_trans ?_ (tiny hM (d := M / 4) le_rfl)
    refine (sum_le_card_nsmul _ _ (eps ^ (M / 4)) fun D hD => ?_).trans ?_
    · exact pow_le_pow_of_le_one eps_pos.le eps_lt_one.le (not_le.1 (mem_filter.1 hD).2).le
    · rw [nsmul_eq_mul]
      refine mul_le_mul_of_nonneg_right ?_ (pow_nonneg eps_pos.le _)
      have := card_filter_le (range M).powerset fun D => ¬ D.card ≤ M / 4
      rw [card_powerset, card_range] at this
      exact_mod_cast this
  linarith

/-- Tokens that differ from the target in bit 0 weigh at most `ε (1 + ε)^(M-1)`. -/
lemma bit0_wt (hM : 100 ≤ M) (hMW : M ≤ W) (t : Item M) :
    ∑ j ∈ univ.filter (fun j => 0 ∈ diff W (itemAddr M t) (itemAddr M j)), wt W (itemAddr M) t j
      ≤ eps * (1 + eps) ^ M := by
  have h := sum_diff_le (W := W) hMW (itemAddr_inj hM) itemAddr_lt t (fun S => if 0 ∈ S then eps ^ S.card else 0)
    (fun S => by split_ifs; exacts [(pow_pos eps_pos _).le, le_rfl])
  rw [← sum_filter] at h
  refine (sum_le_sum fun j _ => wt_le t j).trans (h.trans ?_)
  obtain ⟨m, rfl⟩ : ∃ m, M = m + 1 := ⟨M - 1, by omega⟩
  have hr : range (m + 1) = insert 0 ((range (m + 1)).erase 0) := (insert_erase (by simp)).symm
  have h0 : (0 : ℕ) ∉ (range (m + 1)).erase 0 := notMem_erase _ _
  rw [hr, sum_powerset_insert h0]
  have hn : ∀ S ∈ ((range (m + 1)).erase 0).powerset, 0 ∉ S := fun S hS h => h0 (mem_powerset.1 hS h)
  rw [sum_eq_zero fun S hS => ite_eq_right (hn S hS), zero_add]
  have h1 : ∑ S ∈ ((range (m + 1)).erase 0).powerset, (if 0 ∈ insert 0 S then eps ^ (insert 0 S).card else 0)
      = eps * ∑ S ∈ ((range (m + 1)).erase 0).powerset, eps ^ S.card := by
    rw [mul_sum]
    refine sum_congr rfl fun S hS => ?_
    rw [ite_eq_left (mem_insert_self _ _), card_insert_of_notMem (hn S hS), pow_succ, mul_comm]
  rw [h1]
  refine mul_le_mul_of_nonneg_left ?_ eps_pos.le
  rw [← sum_powerset_eps]
  exact sum_le_sum_of_subset_of_nonneg (powerset_mono.2 (erase_subset _ _)) fun _ _ _ => (pow_pos eps_pos _).le

/-! ### The answer channel of item 0 drifts away -/

/-- How far the answer channel of item 0 has moved after `n` loops past the first (at least). -/
noncomputable def drift (n : ℕ) : ℝ := 99 / 10 ^ 13 * ((17147 / 10000) ^ n - 1) / (7147 / 10000)

lemma drift_succ (n : ℕ) : drift (n + 1) = 17147 / 10000 * drift n + 99 / 10 ^ 13 := by
  unfold drift; rw [pow_succ]; ring

lemma drift_nonneg (n : ℕ) : 0 ≤ drift n := by
  have : (1 : ℝ) ≤ (17147 / 10000) ^ n := one_le_pow₀ (by norm_num)
  unfold drift; exact div_nonneg (mul_nonneg (by norm_num) (by linarith)) (by norm_num)

lemma drift_big {n : ℕ} (hn : 47 ≤ n) : 102 / 100 ≤ drift n := by
  have : ((17147 / 10000) ^ 47 : ℝ) ≤ (17147 / 10000) ^ n := pow_le_pow_right₀ (by norm_num) hn
  have h2 : (102 / 100 : ℝ) ≤ 99 / 10 ^ 13 * ((17147 / 10000) ^ 47 - 1) / (7147 / 10000) := by norm_num
  unfold drift
  refine h2.trans (div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_left (by linarith) (by norm_num)) (by norm_num))

/-- What the failing run looks like from the second loop on: all pointers exact and at rest, every item near 0
holding answer bit 1 in position 0, and item 0 slowly losing its answer bit 0. -/
def Slide (M W : ℕ) (n : ℕ) (x : State (Item M)) : Prop :=
  Ptr W (itemAddr M) id x ∧ (∀ D : Near M, D.1 ≠ ∅ → x (false, D) 0 1 = -1)
    ∧ x (item0 M) 0 1 ≤ max (-1) (1 - drift n)

variable (hM : 100 ≤ M) (hMW : M ≤ W) (hlo : 486 / 439 * (1 + 3 / 10 ^ 12) ≤ (1 + eps) ^ M)
  (hhi : (1 + eps) ^ M ≤ 11071 / 10000)
include hM hMW hhi

lemma Zed_item_le (t : Item M) : Zed W (itemAddr M) t ≤ 11071 / 10000 :=
  (Zed_le hMW (itemAddr_inj hM) itemAddr_lt t).trans hhi

lemma slide_start {x : State (Item M)}
    (hx : Full W (itemAddr M) ⇑(swapPerm M ^ 1) ⇑(swapPerm M ^ 0) x) :
    Slide M W 0 (block published W true x) := by
  obtain ⟨h1, h2⟩ := ptr_step hx.1 (fun t => (Zed_item_le hM hMW hhi t).trans (by norm_num)) true
  have hW : 0 < W := by omega
  refine ⟨?_, fun D hD => ?_, ?_⟩
  · convert h1 using 1
    funext i; rw [pow_one]; exact (swapFun_invol i).symm
  · rw [h2 _ 0 hW]
    set t : Item M := (swapPerm M ^ 1) (false, D) with ht
    have h0t : 0 ∈ bitsOf t := by
      have : t = swapFun (false, D) := by rw [ht, pow_one]; rfl
      rw [this]; unfold swapFun
      by_cases h : 0 ∈ D.1
      · rw [ite_eq_left (.inr h)]; simpa [bitsOf] using h
      · rw [ite_eq_right (by simp [hD, h])]; simp [bitsOf, h]; omega
    refine ans_exact (nb_cases _ _) (.inr rfl) (hx.1 _ 0 hW).2.2 (avg_abs _ _ fun j => (hx.1 j 0 hW).2.2)
      (le_trans ?_ (avg_ge t (univ.filter fun j => 0 ∈ diff W (itemAddr M t) (itemAddr M j)) _ (.inr rfl)
        (fun j => (hx.1 j 0 hW).2.2) fun j hj => ?_))
    · have hb := bit0_wt hM hMW t
      have : eps * (1 + eps) ^ M ≤ 1 / 10 ^ 10 * (11071 / 10000) :=
        mul_le_mul eps_le hhi (pow_nonneg (by linarith [eps_pos]) _) (by norm_num)
      norm_num at this ⊢; linarith
    · rw [hx.2 j 0 hW, pow_zero, Equiv.Perm.one_apply]
      rw [mem_filter, diff_items hMW, mem_symmDiff] at hj
      have : 0 ∈ bitsOf j := by simp only [mem_univ, true_and] at hj; tauto
      unfold nb itemAddr; rw [num_testBit, decide_eq_true this]; rfl
  · refine le_max_of_le_right ?_
    have : drift 0 = 0 := by simp [drift]
    rw [this, sub_zero]; exact (abs_le.1 (h1 _ 0 hW).2.2).2

include hlo in
lemma slide_step {n : ℕ} {x : State (Item M)} (hx : Slide M W n x) :
    Slide M W (n + 1) (block published W true x) := by
  classical
  obtain ⟨hp, hnear, h0⟩ := hx
  obtain ⟨h1, h2⟩ := ptr_step hp (fun t => (Zed_item_le hM hMW hhi t).trans (by norm_num)) true
  have hW : 0 < W := by omega
  have habs : ∀ j, |x j 0 1| ≤ 1 := fun j => (hp j 0 hW).2.2
  -- split an attention average into item 0, the other near items, and the far items
  have hsplit : ∀ (t : Item M) (v : Item M → ℝ), ∑ j, wt W (itemAddr M) t j * v j
      = ∑ D : Near M, wt W (itemAddr M) t (true, D) * v (true, D)
        + (wt W (itemAddr M) t (item0 M) * v (item0 M)
          + ∑ D ∈ univ.erase (item0 M).2, wt W (itemAddr M) t (false, D) * v (false, D)) := by
    intro t v
    rw [Fintype.sum_prod_type, Fintype.sum_bool]
    congr 1
    exact (add_sum_erase univ (fun D => wt W (itemAddr M) t (false, D) * v (false, D))
      (mem_univ (item0 M).2)).symm
  refine ⟨h1, fun D hD => ?_, ?_⟩
  · rw [h2 _ 0 hW]
    refine ans_exact (nb_cases _ _) (.inr rfl) (habs _) (avg_abs _ _ habs)
      (le_trans ?_ (avg_ge (false, D) (insert (item0 M) (univ.image fun D' => (true, D'))) _ (.inr rfl) habs
        fun j hj => ?_))
    · have hw : wt W (itemAddr M) (false, D) (item0 M) ≤ 1 / 10 ^ 10 := by
        refine (wt_le _ _).trans ((pow_le_of_le_one eps_pos.le eps_lt_one.le ?_).trans eps_le)
        rw [diff_items hMW]
        intro h
        have := symmDiff_eq_bot.1 (card_eq_zero.1 h)
        exact hD (by simpa [bitsOf, item0] using this)
      have hf := far_wt hM hMW D
      rw [sum_insert (by simp [item0]), sum_image (by intro a _ b _ h; exact (Prod.ext_iff.1 h).2)]
      norm_num at hf hw ⊢; linarith
    · obtain ⟨c, D'⟩ := j
      simp only [mem_insert, mem_image, mem_univ, true_and, not_or] at hj
      cases c
      · refine hnear D' fun h => hj.1 ?_
        exact Prod.ext rfl (Subtype.ext h)
      · exact absurd ⟨D', rfl⟩ hj.2
  · rw [h2 _ 0 hW]
    set lam := wt W (itemAddr M) (item0 M) (item0 M) with hlam
    set ρ := x (item0 M) 0 1 with hρ
    set m := ∑ j, wt W (itemAddr M) (id (item0 M)) j * x j 0 1 with hm
    set f := ∑ D : Near M, wt W (itemAddr M) (item0 M) (true, D) with hf
    have hf1 : f ≤ 1 / 10 ^ 20 := far_wt hM hMW _
    have hf0 : 0 ≤ f := sum_nonneg fun _ _ => wt_nonneg _ _
    have hsum := hsplit (item0 M) fun _ => 1
    simp only [mul_one] at hsum
    rw [wt_sum] at hsum
    have hm1 : m = ∑ D : Near M, wt W (itemAddr M) (item0 M) (true, D) * x (true, D) 0 1
        + (lam * ρ - (1 - lam - f)) := by
      rw [hm, id, hsplit (item0 M) fun j => x j 0 1]
      congr 1
      have : ∑ D ∈ univ.erase (item0 M).2, wt W (itemAddr M) (item0 M) (false, D) * x (false, D) 0 1
          = - ∑ D ∈ univ.erase (item0 M).2, wt W (itemAddr M) (item0 M) (false, D) := by
        rw [← sum_neg_distrib]
        refine sum_congr rfl fun D hD => ?_
        rw [hnear D fun h => (mem_erase.1 hD).1 (Subtype.ext h)]; ring
      rw [this]; linarith
    have hfar : |∑ D : Near M, wt W (itemAddr M) (item0 M) (true, D) * x (true, D) 0 1| ≤ f := by
      refine (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun D _ => ?_)
      rw [abs_mul, abs_of_nonneg (wt_nonneg _ _)]
      exact mul_le_of_le_one_right (wt_nonneg _ _) (habs _)
    rw [abs_le] at hfar
    have hZ1 := Zed_item0 (W := W) hM hMW
    have hZ2 := Zed_item_le hM hMW hhi (item0 M)
    have hlam1 : lam = 1 / Zed W (itemAddr M) (item0 M) := wt_self _
    have hZpos := zero_lt_one.trans_le (one_le_Zed (W := W) (addr := itemAddr M) (item0 M))
    have hl : 10000 / 11071 ≤ lam := by rw [hlam1, le_div_iff₀ hZpos]; linarith
    have hu : lam ≤ 439 / 486 * (1 - 29 / 10 ^ 13) := by
      rw [hlam1, div_le_iff₀ hZpos]
      have : 486 / 439 * (1 + 3 / 10 ^ 12) - 1 / 10 ^ 20 ≤ Zed W (itemAddr M) (item0 M) := by linarith
      have h' := mul_le_mul_of_nonneg_left this (show (0 : ℝ) ≤ 439 / 486 * (1 - 29 / 10 ^ 13) by norm_num)
      refine le_trans ?_ h'; norm_num
    have hρ1 := abs_le.1 (habs (item0 M))
    rw [← hρ] at hρ1
    have hA : nb (itemAddr M (item0 M)) 0 = 1 := by rw [item0_addr]; simp [nb]
    have hprod : 0 ≤ (1 - ρ) * lam := mul_nonneg (by linarith [hρ1.2]) (by linarith)
    have hprod' : (1 - ρ) * lam ≤ (1 - ρ) * 1 := mul_le_mul_of_nonneg_left (by norm_num at hu ⊢; linarith) (by linarith [hρ1.2])
    rw [hA, ans_expand (habs _) (avg_abs _ _ habs) (by rw [← hm, ← hρ]; norm_num at hl hf1 ⊢; linarith [hfar.1])]
    rw [← hm]
    have hκ : (1 - ρ) * (10000 / 11071) ≤ (1 - ρ) * lam := mul_le_mul_of_nonneg_left hl (by linarith [hρ1.2])
    have hstep : 243 / 128 * m - 17 / 32 ≤ 1 - (17147 / 10000 * (1 - ρ) + 99 / 10 ^ 13) := by
      norm_num at hu hf1 hκ ⊢; linarith [hfar.2, hρ1.2]
    unfold clamp
    refine max_le (le_max_left _ _) ((min_le_right _ _).trans (hstep.trans ?_))
    rw [drift_succ]
    rcases le_max_iff.1 h0 with h | h
    · exact le_max_of_le_left (by norm_num at h ⊢; linarith)
    · exact le_max_of_le_right (by linarith)

include hlo in
/-- **Failure.** If the full cube of `M`-bit addresses leaks more than `47/486` of the attention, the network with
`T ≥ 48` loops and exponent `2 ^ T - 1` gives a wrong answer at the item with address 0, for every address width
`W ≥ M`. -/
theorem wrong_of {T : ℕ} (hT : 48 ≤ T) :
    ¬ Answers published W (itemAddr M) (swapPerm M) T (2 ^ T - 1) (item0 M)
      (itemAddr M ((swapPerm M ^ (2 ^ T - 1)) (item0 M))) := by
  have hW : 0 < W := by omega
  have hd : digits T (2 ^ T - 1) = true :: List.replicate (T - 1) true := by
    rw [← List.replicate_succ, Nat.sub_add_cancel (by omega)]
    refine List.eq_replicate_iff.2 ⟨by simp [digits], fun b hb => ?_⟩
    simp only [digits, List.mem_map, List.mem_range] at hb
    obtain ⟨i, hi, rfl⟩ := hb
    rw [Nat.testBit_two_pow_sub_one, decide_eq_true hi]
  have hrun : ∀ (r n : ℕ) (x : State (Item M)), Slide M W n x →
      Slide M W (n + r) (run published W (List.replicate r true) x) := by
    intro r
    induction r with
    | zero => intro n x hx; exact hx
    | succ r ih =>
      intro n x hx
      have := ih (n + 1) _ (slide_step hM hMW hlo hhi hx)
      rw [show n + (r + 1) = n + 1 + r by ring]; exact this
  have h := hrun (T - 1) 0 _ (slide_start hM hMW hhi (full_embed (W := W) (addr := itemAddr M) (swapPerm M)))
  intro hans
  have h0 := hans 0 hW
  rw [Equiv.Perm.pow_apply_eq_self_of_apply_eq_self item0_fixed, item0_addr] at h0
  unfold forward at h0
  rw [hd, run, logit_eq] at h0
  have h2 := h.2.2
  have h3 := drift_big (n := 0 + (T - 1)) (by omega)
  have h4 : max (-1) (1 - drift (0 + (T - 1))) ≤ -(2 / 100) := max_le (by norm_num) (by linarith)
  have h5 : (sgn 0 0 : ℝ) = -1 := by simp [sgn]
  rw [h5] at h0
  linarith

end

/-! ### Where the threshold is -/

lemma exp_187_256 : 2.0760535297197596 ≤ Real.exp (187 / 256) ∧ Real.exp (187 / 256) ≤ 2.0760535297197597 := by
  constructor
  · refine le_trans ?_ (Real.sum_le_exp_of_nonneg (by norm_num) 18)
    norm_num [sum_range_succ, Nat.factorial]
  · refine (Real.exp_bound' (by norm_num) (by norm_num) (n := 18) (by norm_num)).trans ?_
    norm_num [sum_range_succ, Nat.factorial]

/-- `ε = e^(-187/8) = 7.0528798511121…e-11`. -/
lemma eps_bounds : 7.05287985111210e-11 ≤ eps ∧ eps ≤ 7.05287985111222e-11 := by
  have h : Real.exp (187 / 8) = Real.exp (187 / 256) ^ 32 := by rw [← Real.exp_natCast_mul]; norm_num
  obtain ⟨h1, h2⟩ := exp_187_256
  have h3 := pow_le_pow_left₀ (by norm_num) h1 32
  have h4 := pow_le_pow_left₀ (Real.exp_pos _).le h2 32
  rw [← h] at h3 h4
  have hE := Real.exp_pos (187 / 8)
  unfold eps
  rw [Real.exp_neg]
  constructor
  · rw [le_inv_comm₀ (by norm_num) hE]; exact h4.trans (by norm_num)
  · rw [inv_le_comm₀ hE (by norm_num)]; exact le_trans (by norm_num) h3

/-- With 1,442,094,760 address bits the full cube still leaks at most `47/486`. -/
lemma cube_ok {W : ℕ} (hW : W ≤ 1442094760) : (1 + eps) ^ W ≤ 486 / 439 := by
  have h1 : (1 + eps) ^ W ≤ Real.exp (W * eps) := by
    rw [Real.exp_natCast_mul]
    exact pow_le_pow_left₀ (by linarith [eps_pos]) (by linarith [Real.add_one_le_exp eps]) _
  have h2 : (W : ℝ) * eps ≤ 0.10170921080 := by
    have : (W : ℝ) ≤ 1442094760 := by exact_mod_cast hW
    calc (W : ℝ) * eps ≤ 1442094760 * 7.05287985111222e-11 :=
          mul_le_mul this eps_bounds.2 eps_pos.le (by norm_num)
      _ ≤ _ := by norm_num
  refine h1.trans ((Real.exp_le_exp.2 h2).trans ?_)
  refine (Real.exp_bound' (by norm_num) (by norm_num) (n := 9) (by norm_num)).trans ?_
  norm_num [sum_range_succ, Nat.factorial]

/-- One address bit more, and it leaks more than that. -/
lemma cube_bad {M : ℕ} (hM : M = 1442094761) :
    486 / 439 * (1 + 3 / 10 ^ 12) ≤ (1 + eps) ^ M ∧ (1 + eps) ^ M ≤ 11071 / 10000 := by
  have hc : (M : ℝ) = 1442094761 := by rw [hM]; norm_num
  have he := eps_bounds
  constructor
  · have h1 : Real.exp (M * (2 * eps / (eps + 2))) ≤ (1 + eps) ^ M := by
      rw [Real.exp_natCast_mul]
      refine pow_le_pow_left₀ (Real.exp_pos _).le ?_ _
      rw [← Real.le_log_iff_exp_le (by linarith [eps_pos])]
      exact Real.le_log_one_add_of_nonneg eps_pos.le
    refine le_trans ?_ h1
    have h2 : (0.10170921082885 : ℝ) ≤ M * (2 * eps / (eps + 2)) := by
      have : (7.052879850863e-11 : ℝ) ≤ 2 * eps / (eps + 2) := by
        rw [le_div_iff₀ (by linarith [eps_pos])]; norm_num at he ⊢; linarith [he.1]
      rw [hc]
      calc (0.10170921082885 : ℝ) ≤ 1442094761 * 7.052879850863e-11 := by norm_num
        _ ≤ _ := mul_le_mul_of_nonneg_left this (by norm_num)
    refine le_trans ?_ ((Real.sum_le_exp_of_nonneg (by norm_num) 10).trans (Real.exp_le_exp.2 h2))
    norm_num [sum_range_succ, Nat.factorial]
  · have h1 : (1 + eps) ^ M ≤ Real.exp (M * eps) := by
      rw [Real.exp_natCast_mul]
      exact pow_le_pow_left₀ (by linarith [eps_pos]) (by linarith [Real.add_one_le_exp eps]) _
    have h2 : (M : ℝ) * eps ≤ 0.1017093 := by
      rw [hc]
      exact (mul_le_mul_of_nonneg_left he.2 (by norm_num)).trans (by norm_num)
    refine h1.trans ((Real.exp_le_exp.2 h2).trans ?_)
    refine (Real.exp_bound' (by norm_num) (by norm_num) (n := 6) (by norm_num)).trans ?_
    norm_num [sum_range_succ, Nat.factorial]

/-- **Correct up to 1,442,094,760 address bits**, for every number of items with distinct addresses, every
permutation, every loop count and every exponent below `2 ^ T`. -/
theorem published_correct_sharp {ι : Type*} [Fintype ι] {W : ℕ} (hW : W ≤ 1442094760) (addr : ι → ℕ)
    (hinj : Function.Injective addr) (hlt : ∀ i, addr i < 2 ^ W) (σ : Equiv.Perm ι) {T k : ℕ} (hk : k < 2 ^ T)
    (i : ι) : Answers published W addr σ T k i (addr ((σ ^ k) i)) :=
  right_of_Zed (fun t => (Zed_le le_rfl hinj hlt t).trans (cube_ok hW)) σ hk i

/-- **Any address width at all**, as long as there are at most 1,517,982,806 items. -/
theorem published_correct_few {ι : Type*} [Fintype ι] (hn : Fintype.card ι ≤ 1517982806) {W : ℕ} (addr : ι → ℕ)
    (hinj : Function.Injective addr) (hlt : ∀ i, addr i < 2 ^ W) (σ : Equiv.Perm ι) {T k : ℕ} (hk : k < 2 ^ T)
    (i : ι) : Answers published W addr σ T k i (addr ((σ ^ k) i)) := by
  refine right_of_Zed (fun t => (Zed_le_card hinj hlt t).trans ?_) σ hk i
  have h : (Fintype.card ι : ℝ) - 1 ≤ 1517982805 := by
    have : (Fintype.card ι : ℝ) ≤ 1517982806 := by exact_mod_cast hn
    linarith
  have := mul_le_mul h eps_bounds.2 eps_pos.le (by norm_num)
  norm_num at this ⊢; linarith

/-- **Wrong from 1,442,094,761 address bits on.** For every such width there are finitely many items with distinct
addresses, a permutation of them and an item at which the network, run for any `T ≥ 48` loops on the exponent
`2 ^ T - 1`, gives a wrong answer. -/
theorem published_wrong {W : ℕ} (hW : 1442094761 ≤ W) :
    ∃ (ι : Type) (_ : Fintype ι) (addr : ι → ℕ) (σ : Equiv.Perm ι) (i : ι),
      Function.Injective addr ∧ (∀ j, addr j < 2 ^ W) ∧
      ∀ T, 48 ≤ T → ¬ Answers published W addr σ T (2 ^ T - 1) i (addr ((σ ^ (2 ^ T - 1)) i)) := by
  obtain ⟨M, hM⟩ : ∃ M, M = 1442094761 := ⟨_, rfl⟩
  have hMW : M ≤ W := hM ▸ hW
  have hM100 : 100 ≤ M := by omega
  obtain ⟨hlo, hhi⟩ := cube_bad hM
  exact ⟨Item M, inferInstance, itemAddr M, swapPerm M, item0 M, itemAddr_inj hM100,
    fun j => (itemAddr_lt j).trans_le (Nat.pow_le_pow_right (by norm_num) hMW),
    fun T hT => wrong_of hM100 hMW hlo hhi hT⟩

/-- **The exact threshold.** The published network, run for 64 loops, is right for all finite sets of items with
distinct `W`-bit addresses, all permutations and all exponents below `2 ^ 64` if and only if `W ≤ 1442094760`. -/
theorem published_threshold (W : ℕ) :
    (∀ (ι : Type) [Fintype ι] (addr : ι → ℕ), Function.Injective addr → (∀ i, addr i < 2 ^ W) →
      ∀ (σ : Equiv.Perm ι) (k : ℕ), k < 2 ^ 64 → ∀ i, Answers published W addr σ 64 k i (addr ((σ ^ k) i)))
    ↔ W ≤ 1442094760 := by
  constructor
  · intro h
    by_contra hW
    obtain ⟨ι, hι, addr, σ, i, hinj, hlt, hw⟩ := published_wrong (W := W) (by omega)
    exact hw 64 (by norm_num) (h ι addr hinj hlt σ (2 ^ 64 - 1) (by norm_num) i)
  · intro hW ι _ addr hinj hlt σ k hk i
    exact published_correct_sharp hW addr hinj hlt σ hk i

/-! ### How many items `W` address bits can serve -/

/-- The network's answer at item `i`, as bits: `true` where the output is positive. -/
noncomputable def answerBits {ι : Type*} [Fintype ι] (w : Weights) (W : ℕ) (addr : ι → ℕ) (σ : Equiv.Perm ι)
    (T k : ℕ) (i : ι) : Fin W → Bool := fun b => decide (0 < forward w W addr σ T k i b)

lemma answerBits_eq {ι : Type*} [Fintype ι] {w : Weights} {W : ℕ} {addr : ι → ℕ} {σ : Equiv.Perm ι} {T k : ℕ}
    {i : ι} {m : ℕ} (h : Answers w W addr σ T k i m) : answerBits w W addr σ T k i = fun b : Fin W => m.testBit b := by
  funext b
  have := h b b.isLt
  unfold answerBits
  unfold sgn at this
  cases hb : m.testBit b
  · rw [hb] at this; simp at this; exact decide_eq_false (not_lt.2 this.le)
  · rw [hb] at this; simp at this; exact decide_eq_true this

/-- **Capacity, upper bound.** With more than `2 ^ W` items, no weights, no addresses and no way of reading item
numbers off the `W` output bits can be right, for any permutation, loop count or exponent: some item is misread. -/
theorem capacity_exceeded (w : Weights) {W n : ℕ} (hn : 2 ^ W < n) (addr : Fin n → ℕ) (read : (Fin W → Bool) → ℕ)
    (σ : Equiv.Perm (Fin n)) (T k : ℕ) :
    ∃ i, read (answerBits w W addr σ T k i) ≠ ((σ ^ k) i : Fin n) := by
  by_contra h
  push Not at h
  have hinj : Function.Injective (answerBits w W addr σ T k) := by
    intro i j hij
    have := h i
    rw [hij, h j] at this
    exact ((σ ^ k).injective (Fin.val_injective this)).symm
  have := Fintype.card_le_of_injective _ hinj
  simp at this
  omega

/-- **Capacity, exactly.** For any width up to the threshold, some addressing serves `n` items for all permutations
and all exponents if and only if `n ≤ 2 ^ W`. -/
theorem published_capacity {W : ℕ} (hW : W ≤ 1442094760) (n : ℕ) :
    (∃ (addr : Fin n → ℕ) (read : (Fin W → Bool) → ℕ), ∀ (σ : Equiv.Perm (Fin n)) (T k : ℕ), k < 2 ^ T →
      ∀ i, read (answerBits published W addr σ T k i) = ((σ ^ k) i : Fin n)) ↔ n ≤ 2 ^ W := by
  classical
  constructor
  · rintro ⟨addr, read, h⟩
    by_contra hn
    obtain ⟨i, hi⟩ := capacity_exceeded published (not_le.1 hn) addr read 1 0 0
    exact hi (h 1 0 0 (by norm_num) i)
  · intro hn
    refine ⟨fun j => j, fun f => if h : ∃ m < 2 ^ W, f = fun b : Fin W => m.testBit b then h.choose else 0, ?_⟩
    intro σ T k hk i
    have hlt : ∀ j : Fin n, (j : ℕ) < 2 ^ W := fun j => j.isLt.trans_le hn
    have ha := answerBits_eq (published_correct_sharp hW (fun j : Fin n => (j : ℕ)) Fin.val_injective hlt σ hk i)
    have hex : ∃ m < 2 ^ W, answerBits published W (fun j : Fin n => (j : ℕ)) σ T k i
      = fun b : Fin W => m.testBit b := ⟨_, hlt ((σ ^ k) i), ha⟩
    beta_reduce
    rw [dite_eq_left hex]
    refine Nat.eq_of_testBit_eq fun b => ?_
    by_cases hb : b < W
    · exact congrFun (hex.choose_spec.2.symm.trans ha) ⟨b, hb⟩
    · have hw := Nat.pow_le_pow_right (n := 2) (by norm_num) (not_lt.1 hb)
      rw [Nat.testBit_lt_two_pow (hex.choose_spec.1.trans_le hw), Nat.testBit_lt_two_pow ((hlt _).trans_le hw)]

/-- **20 address bits, filled to the brim**: any permutation of up to `2 ^ 20 = 1,048,576` items, any power below
`2 ^ 64`, 64 loops. By `capacity_exceeded`, one item more is impossible at this width for any network. -/
theorem published_full20 {n : ℕ} (hn : n ≤ 1048576) (σ : Equiv.Perm (Fin n)) {k : ℕ} (hk : k < 2 ^ 64)
    (i : Fin n) : Answers published 20 (fun j : Fin n => (j : ℕ)) σ 64 k i ((σ ^ k) i : Fin n) :=
  published_correct_sharp (by norm_num) (fun j : Fin n => (j : ℕ)) Fin.val_injective
    (fun j => lt_of_lt_of_le j.isLt (hn.trans (by norm_num))) σ hk i

end PermPow
