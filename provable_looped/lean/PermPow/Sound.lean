/-
Soundness of the finite check: if `check` passes, the network is right for every permutation of every finite
set of items with distinct `W`-bit addresses, as long as `W * exp (-gap) ≤ δ`.
-/
import PermPow.Check
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Analysis.SpecialFunctions.Exp
import Mathlib.Tactic

namespace PermPow
open Finset

/-! ### From rationals to reals -/

lemma sumQ_cast (n : ℕ) (f : ℕ → ℚ) : ((sumQ n f : ℚ) : ℝ) = ∑ a ∈ range n, (f a : ℝ) := by
  unfold sumQ
  induction n with
  | zero => simp
  | succ n ih => rw [List.range_succ, List.map_append, List.sum_append, sum_range_succ, ← ih]; simp

lemma dotQ_cast (S : ℕ) (r : List ℤ) (x : VecQ) : ((dotQ S r x : ℚ) : ℝ) = dot S r fun a => (x a : ℝ) := by
  unfold dotQ dot; rw [sumQ_cast]; push_cast; rfl

lemma mulQ_cast (S : ℕ) (M : Mat) (x : VecQ) (i : ℕ) :
    ((mulQ S M x i : ℚ) : ℝ) = mulVec S M (fun a => (x a : ℝ)) i := dotQ_cast _ _ _

lemma vecQ_cast (S : ℕ) (v : List ℤ) (i : ℕ) : ((vecQ S v i : ℚ) : ℝ) = vec S v i := by
  unfold vecQ vec; push_cast; rfl

lemma dot_congr {S : ℕ} {r : List ℤ} {x y : Vec} (h : ∀ a < r.length, x a = y a) : dot S r x = dot S r y :=
  sum_congr rfl fun a ha => by rw [h a (mem_range.1 ha)]

/-- `dot` is Lipschitz, with the constant computed by `absQ`. -/
lemma dot_near {S : ℕ} {r : List ℤ} {x y : Vec} {e : VecQ} (h : ∀ a < r.length, |x a - y a| ≤ (e a : ℝ)) :
    |dot S r x - dot S r y| ≤ ((absQ S r e : ℚ) : ℝ) := by
  unfold dot absQ
  rw [sumQ_cast, ← sum_sub_distrib]
  refine (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun a ha => ?_)
  rw [← mul_sub, abs_mul]; push_cast
  exact mul_le_mul_of_nonneg_left (h a (mem_range.1 ha)) (abs_nonneg _)

lemma dot_sum {ι : Type*} (s : Finset ι) (S : ℕ) (r : List ℤ) (α : ι → ℝ) (x : ι → Vec) :
    dot S r (fun a => ∑ j ∈ s, α j * x j a) = ∑ j ∈ s, α j * dot S r (x j) := by
  unfold dot
  simp_rw [mul_sum]
  rw [sum_comm]
  exact sum_congr rfl fun j _ => sum_congr rfl fun a _ => by ring

lemma relu_near (x y : ℝ) : |relu x - relu y| ≤ |x - y| := by
  unfold relu; simpa [max_comm] using abs_max_sub_max_le_abs x y 0

lemma row_le {w : Weights} {M : Mat} (h : rowsFit w M = true) (i : ℕ) : (M.getD i []).length ≤ w.c := by
  unfold rowsFit at h
  rw [List.all_eq_true] at h
  rw [List.getD_eq_getElem?_getD]
  cases hi : M[i]? with
  | none => simp
  | some r => exact of_decide_eq_true (h r (List.mem_of_getElem? hi))

lemma mem_cells (s : Cell) : s ∈ cells := by
  obtain ⟨a, p, r⟩ := s; cases a <;> cases p <;> cases r <;> simp [cells]

/-! ### Softmax mass that lands on the wrong token -/

section leak
variable {ι : Type*} [Fintype ι]

/-- Bits below `W` where the addresses `m` and `n` differ. -/
def diff (W m n : ℕ) : Finset ℕ := (range W).filter fun b => m.testBit b ≠ n.testBit b

lemma diff_inj {W m n n' : ℕ} (hn : n < 2 ^ W) (hn' : n' < 2 ^ W) (h : diff W m n = diff W m n') : n = n' := by
  apply Nat.eq_of_testBit_eq
  intro b
  by_cases hb : b < W
  · have := congrArg (b ∈ ·) h
    simp only [diff, mem_filter, mem_range, hb, true_and, eq_iff_iff] at this
    revert this; cases m.testBit b <;> cases n.testBit b <;> cases n'.testBit b <;> simp
  · have hw := Nat.pow_le_pow_right (n := 2) (by norm_num) (not_lt.1 hb)
    rw [Nat.testBit_lt_two_pow (hn.trans_le hw), Nat.testBit_lt_two_pow (hn'.trans_le hw)]

/-- If every wrong token loses at least `gap` in score per differing address bit, the softmax puts all but
`W * exp (-gap)` of its mass on the right one, whatever the number of tokens. -/
lemma softmax_leak {W : ℕ} {gap : ℝ} (addr : ι → ℕ) (hinj : Function.Injective addr) (hlt : ∀ j, addr j < 2 ^ W)
    (s : ι → ℝ) (t : ι) (hs : ∀ j, s j + gap * (diff W (addr t) (addr j)).card ≤ s t) :
    1 - softmax s t ≤ W * Real.exp (-gap) := by
  set ε := Real.exp (-gap) with hε
  have hε0 : 0 < ε := Real.exp_pos _
  have h1 : ∑ j, Real.exp (s j) ≤ Real.exp (s t) * (1 + ε) ^ W := by
    calc ∑ j, Real.exp (s j) ≤ ∑ j, Real.exp (s t) * ε ^ (diff W (addr t) (addr j)).card := by
          refine sum_le_sum fun j _ => ?_
          rw [hε, ← Real.exp_natCast_mul, ← Real.exp_add]
          exact Real.exp_le_exp.2 (by linarith [hs j])
      _ = Real.exp (s t) * ∑ D ∈ univ.image fun j => diff W (addr t) (addr j), ε ^ D.card := by
          rw [← mul_sum, sum_image]
          intro i _ j _ hij
          exact hinj (diff_inj (hlt i) (hlt j) hij)
      _ ≤ Real.exp (s t) * ∑ D ∈ (range W).powerset, ε ^ D.card := by
          refine mul_le_mul_of_nonneg_left (sum_le_sum_of_subset_of_nonneg ?_ fun _ _ _ => by positivity)
            (Real.exp_pos _).le
          intro D hD
          obtain ⟨j, -, rfl⟩ := mem_image.1 hD
          exact mem_powerset.2 (filter_subset _ _)
      _ = Real.exp (s t) * (1 + ε) ^ W := by
          have := Finset.sum_pow_mul_eq_add_pow ε 1 (range W)
          simp only [one_pow, mul_one, card_range] at this
          rw [this, add_comm]
  have h2 : (1 + ε) ^ W ≤ Real.exp (W * ε) := by
    rw [Real.exp_natCast_mul]; exact pow_le_pow_left₀ (by positivity) (by linarith [Real.add_one_le_exp ε]) _
  have hpos : 0 < ∑ j, Real.exp (s j) := sum_pos (fun j _ => Real.exp_pos _) ⟨t, mem_univ t⟩
  have h3 : Real.exp (-(W * ε)) ≤ softmax s t := by
    unfold softmax
    rw [le_div_iff₀ hpos]
    calc Real.exp (-(W * ε)) * ∑ j, Real.exp (s j)
        ≤ Real.exp (-(W * ε)) * (Real.exp (s t) * Real.exp (W * ε)) :=
          mul_le_mul_of_nonneg_left (h1.trans (mul_le_mul_of_nonneg_left h2 (Real.exp_pos _).le)) (Real.exp_pos _).le
      _ = Real.exp (s t) := by
          rw [mul_left_comm, ← Real.exp_add]; simp
  linarith [Real.add_one_le_exp (-(W * ε))]

lemma softmax_nonneg (s : ι → ℝ) (j : ι) : 0 ≤ softmax s j :=
  div_nonneg (Real.exp_pos _).le (sum_nonneg fun _ _ => (Real.exp_pos _).le)

lemma softmax_sum (s : ι → ℝ) (t : ι) : ∑ j, softmax s j = 1 := by
  unfold softmax
  rw [← sum_div, div_self]
  exact (sum_pos (fun j _ => Real.exp_pos _) ⟨t, mem_univ t⟩).ne'

/-- Attention output is within `leak * R` of the right token's value. -/
lemma attend_near {s : ι → ℝ} {t : ι} {δ R : ℝ} (hδ : 1 - softmax s t ≤ δ) (hR : 0 ≤ R)
    (v : ι → ℝ) (hv : ∀ j, |v j - v t| ≤ R) : |∑ j, softmax s j * v j - v t| ≤ δ * R := by
  classical
  have h : ∑ j, softmax s j * v j - v t = ∑ j, softmax s j * (v j - v t) := by
    simp_rw [mul_sub]; rw [sum_sub_distrib, ← sum_mul, softmax_sum s t, one_mul]
  rw [h]
  calc |∑ j, softmax s j * (v j - v t)| ≤ ∑ j, |softmax s j * (v j - v t)| := abs_sum_le_sum_abs _ _
    _ = ∑ j ∈ univ.erase t, softmax s j * |v j - v t| := by
        rw [← add_sum_erase _ _ (mem_univ t)]; simp [abs_mul, abs_of_nonneg (softmax_nonneg s _)]
    _ ≤ ∑ j ∈ univ.erase t, softmax s j * R :=
        sum_le_sum fun j _ => mul_le_mul_of_nonneg_left (hv j) (softmax_nonneg s j)
    _ = (1 - softmax s t) * R := by
        rw [← sum_mul, ← softmax_sum s t, ← add_sum_erase _ _ (mem_univ t)]; ring
    _ ≤ δ * R := mul_le_mul_of_nonneg_right hδ hR

end leak

/-! ### One pass through the block -/

section step
variable {ι : Type*} [Fintype ι] {w : Weights} {H : Head} {C : Cert} {W : ℕ}

/-- The cell of token `i` at bit `b` when its pointer is `P i` and its partial answer is `R i`. -/
def cellAt (addr : ι → ℕ) (P R : ι → ι) (i : ι) (b : ℕ) : Cell :=
  ⟨(addr i).testBit b, (addr (P i)).testBit b, (addr (R i)).testBit b⟩

/-- The invariant: every state is exactly the vector of its cell. -/
def Good (w : Weights) (C : Cert) (W : ℕ) (addr : ι → ℕ) (P R : ι → ι) (x : State ι) : Prop :=
  ∀ i, ∀ b < W, ∀ a < w.c, x i b a = ((phiQ C (cellAt addr P R i b) a : ℚ) : ℝ)

variable {addr : ι → ℕ} {P R : ι → ι} {x : State ι}

lemma good_h (hx : Good w C W addr P R x) (g : Bool) (i : ι) {b : ℕ} (hb : b < W) {a : ℕ} (ha : a < w.c) :
    x i b a + vec w.S (w.D.getD g.toNat []) a = ((hQ w C g (cellAt addr P R i b) a : ℚ) : ℝ) := by
  rw [hx i b hb a ha]; unfold hQ; push_cast; rw [vecQ_cast]

lemma good_mul (hx : Good w C W addr P R x) (g : Bool) (i : ι) {b : ℕ} (hb : b < W) {M : Mat}
    (hM : rowsFit w M = true) (κ : ℕ) :
    mulVec w.S M (fun a => x i b a + vec w.S (w.D.getD g.toNat []) a) κ
      = ((mulQ w.S M (hQ w C g (cellAt addr P R i b)) κ : ℚ) : ℝ) := by
  rw [mulQ_cast]
  exact dot_congr fun a ha => good_h hx g i hb (ha.trans_le (row_le hM κ))

theorem block_good (hH : w.heads = [H]) (hc : check w H C = true) (hW : W * Real.exp (-(C.gap : ℝ)) ≤ (C.δ : ℝ))
    (hinj : Function.Injective addr) (hlt : ∀ j, addr j < 2 ^ W) (hx : Good w C W addr P R x) (g : Bool) :
    Good w C W addr (fun i => P (P i)) (fun i => if g then R (P i) else R i) (block w W g x) := by
  simp only [check, Bool.and_eq_true] at hc
  obtain ⟨⟨⟨⟨hsh, -⟩, hmar⟩, hup⟩, -⟩ := hc
  simp only [checkShape, Bool.and_eq_true, decide_eq_true_eq] at hsh
  obtain ⟨⟨⟨⟨⟨⟨⟨-, hδ⟩, hQ'⟩, hK⟩, hV⟩, hW1⟩, -⟩, hphi⟩ := hsh
  intro i b hb a ha
  set h : State ι := fun i b a => x i b a + vec w.S (w.D.getD g.toNat []) a with hh
  -- scores are sums of cell scores
  have hscore : ∀ j, score w H W (h i) (h j)
      = ∑ b ∈ range W, ((scoreQ w H C g (cellAt addr P R i b) (cellAt addr P R j b) : ℚ) : ℝ) := by
    intro j
    refine sum_congr rfl fun b hb => ?_
    unfold scoreQ
    rw [sumQ_cast]
    refine sum_congr rfl fun κ _ => ?_
    push_cast
    rw [← good_mul hx g i (mem_range.1 hb) hQ' κ, ← good_mul hx g j (mem_range.1 hb) hK κ]
  -- every wrong token loses `gap` per differing address bit
  have hgap : ∀ j, score w H W (h i) (h j) + (C.gap : ℝ) * (diff W (addr (P i)) (addr j)).card
      ≤ score w H W (h i) (h (P i)) := by
    intro j
    rw [hscore, hscore, diff, card_filter, Nat.cast_sum, mul_sum, ← sum_add_distrib]
    refine sum_le_sum fun b _ => ?_
    simp only [checkMargin, List.all_eq_true, decide_eq_true_eq] at hmar
    have := hmar g (by cases g <;> simp) (cellAt addr P R i b) (mem_cells _) (cellAt addr P R (P i) b)
      (mem_cells _) (cellAt addr P R j b) (mem_cells _) rfl
    change if (addr j).testBit b = (addr (P i)).testBit b then _ else _ at this
    by_cases hbit : (addr j).testBit b = (addr (P i)).testBit b
    · rw [ite_eq_left hbit] at this
      rw [this]; simp [hbit]
    · rw [ite_eq_right hbit] at this
      have h' : ((scoreQ w H C g (cellAt addr P R i b) (cellAt addr P R j b) + C.gap : ℚ) : ℝ)
        ≤ ((scoreQ w H C g (cellAt addr P R i b) (cellAt addr P R (P i) b) : ℚ) : ℝ) := by exact_mod_cast this
      push_cast at h'
      rw [ite_eq_left (Ne.symm hbit)]; simpa using h'
  have hleak := (softmax_leak addr hinj hlt (fun j => score w H W (h i) (h j)) (P i) hgap).trans hW
  -- values read by the head
  set s := cellAt addr P R i b with hs
  set u := cellAt addr P R (P i) b with hu
  have hval : ∀ v, |∑ j, softmax (fun l => score w H W (h i) (h l)) j * mulVec w.S H.V (h j b) v
      - ((mulQ w.S H.V (hQ w C g u) v : ℚ) : ℝ)| ≤ ((eV w H C v : ℚ) : ℝ) := by
    intro v
    have hr : ∀ j, |mulVec w.S H.V (h j b) v - mulVec w.S H.V (h (P i) b) v|
        ≤ ((absQ w.S (H.V.getD v []) fun _ => 2 : ℚ) : ℝ) := by
      intro j
      refine dot_near fun a ha => ?_
      have hac := ha.trans_le (row_le hV v)
      have key : ∀ j', ((phiQ C (cellAt addr P R j' b) a : ℚ) : ℝ) = 1
          ∨ ((phiQ C (cellAt addr P R j' b) a : ℚ) : ℝ) = -1 := by
        intro j'
        simp only [List.all_eq_true, decide_eq_true_eq, List.mem_range] at hphi
        rcases hphi (cellAt addr P R j' b) (mem_cells _) a hac with h1 | h1 <;> unfold phiQ <;> rw [h1] <;> simp
      simp only [hh]
      rw [add_sub_add_right_eq_sub, hx j b hb a hac, hx (P i) b hb a hac]
      rcases key j with h1 | h1 <;> rcases key (P i) with h2 | h2 <;> rw [h1, h2] <;> norm_num
    have hR : (0 : ℝ) ≤ ((absQ w.S (H.V.getD v []) fun _ => 2 : ℚ) : ℝ) := (abs_nonneg _).trans (hr i)
    have := attend_near hleak hR (fun j => mulVec w.S H.V (h j b) v) hr
    rw [show mulVec w.S H.V (h (P i) b) v = _ from good_mul hx g (P i) hb hV v] at this
    unfold eV; push_cast; exact this
  -- after attention
  set y : Vec := fun a => h i b a + headOut w H W h i b a with hy
  have hyn : ∀ a < w.c, |y a - ((yQ w H C g s u a : ℚ) : ℝ)| ≤ ((eY w H C a : ℚ) : ℝ) := by
    intro a ha
    have e1 : y a - ((yQ w H C g s u a : ℚ) : ℝ) = headOut w H W h i b a
        - dot w.S (H.O.getD a []) (fun v => ((mulQ w.S H.V (hQ w C g u) v : ℚ) : ℝ)) := by
      have := good_h hx g i hb ha
      simp only [hy, hh, yQ]; push_cast; rw [mulQ_cast, this]; unfold mulVec; ring
    rw [e1]
    exact dot_near fun v _ => hval v
  -- after the MLP
  have hz : |(y a + mulVec w.S w.W2 (fun f => relu (mulVec w.S w.W1 y f + vec w.S w.c1 f)) a + vec w.S w.c2 a)
      - ((zQ w H C g s u a : ℚ) : ℝ)| ≤ ((eZ w H C a : ℚ) : ℝ) := by
    have hm : ∀ f, |relu (mulVec w.S w.W1 y f + vec w.S w.c1 f) - ((mQ w H C g s u f : ℚ) : ℝ)|
        ≤ ((absQ w.S (w.W1.getD f []) (eY w H C) : ℚ) : ℝ) := by
      intro f
      have e : ((mQ w H C g s u f : ℚ) : ℝ)
          = relu (mulVec w.S w.W1 (fun a => ((yQ w H C g s u a : ℚ) : ℝ)) f + vec w.S w.c1 f) := by
        unfold mQ relu; push_cast; rw [mulQ_cast, vecQ_cast]
      rw [e]
      refine (relu_near _ _).trans ?_
      rw [add_sub_add_right_eq_sub]
      exact dot_near fun a ha => hyn a (ha.trans_le (row_le hW1 f))
    have e2 : ((zQ w H C g s u a : ℚ) : ℝ) = ((yQ w H C g s u a : ℚ) : ℝ)
        + dot w.S (w.W2.getD a []) (fun f => ((mQ w H C g s u f : ℚ) : ℝ)) + vec w.S w.c2 a := by
      unfold zQ; push_cast; rw [mulQ_cast, vecQ_cast]; rfl
    have h2 : |mulVec w.S w.W2 (fun f => relu (mulVec w.S w.W1 y f + vec w.S w.c1 f)) a
        - dot w.S (w.W2.getD a []) (fun f => ((mQ w H C g s u f : ℚ) : ℝ))|
        ≤ ((absQ w.S (w.W2.getD a []) (fun f => absQ w.S (w.W1.getD f []) (eY w H C)) : ℚ) : ℝ) :=
      dot_near fun f _ => hm f
    have h1 := hyn a ha
    rw [e2]; unfold eZ; push_cast
    rw [abs_le] at h1 h2 ⊢
    constructor <;> linarith [h1.1, h1.2, h2.1, h2.2]
  -- the clamp restores the corner exactly
  simp only [checkUpdate, List.all_eq_true, decide_eq_true_eq, List.mem_range] at hup
  have hu' := hup g (by cases g <;> simp) s (mem_cells _) u (mem_cells _) a ha rfl
  have hu'' : (1 : ℝ) ≤ ((phiQ C (next g s u) a : ℚ) : ℝ) * ((zQ w H C g s u a : ℚ) : ℝ) - ((eZ w H C a : ℚ) : ℝ) := by
    exact_mod_cast hu'
  have hcell : cellAt addr (fun i => P (P i)) (fun i => if g then R (P i) else R i) i b = next g s u := by
    cases g <;> rfl
  rw [hcell]
  have hblock : block w W g x i b a
      = clamp (y a + mulVec w.S w.W2 (fun f => relu (mulVec w.S w.W1 y f + vec w.S w.c1 f)) a + vec w.S w.c2 a) := by
    simp only [block, hH, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, add_zero]
    rfl
  rw [hblock]
  simp only [List.all_eq_true, decide_eq_true_eq, List.mem_range] at hphi
  rw [abs_le] at hz
  unfold clamp
  rcases hphi (next g s u) (mem_cells _) a ha with h1 | h1
  · have hp : ((phiQ C (next g s u) a : ℚ) : ℝ) = 1 := by unfold phiQ; rw [h1]; simp
    rw [hp] at hu'' ⊢
    rw [min_eq_left (by linarith [hz.1]), max_eq_right (by norm_num)]
  · have hp : ((phiQ C (next g s u) a : ℚ) : ℝ) = -1 := by unfold phiQ; rw [h1]; simp
    rw [hp] at hu'' ⊢
    exact max_eq_left ((min_le_right _ _).trans (by linarith [hz.2]))

end step

/-! ### All loops -/

section loops
variable {ι : Type*} [Fintype ι] {w : Weights} {H : Head} {C : Cert} {W : ℕ} {addr : ι → ℕ}

/-- The number whose binary digits, least significant first, are `gs`. -/
def value : List Bool → ℕ
  | [] => 0
  | g :: gs => g.toNat + 2 * value gs

lemma value_digits (T k : ℕ) : value (digits T k) = k % 2 ^ T := by
  induction T generalizing k with
  | zero => simp [digits, value, Nat.mod_one]
  | succ T ih =>
    have : digits (T + 1) k = k.testBit 0 :: digits T (k / 2) := by
      simp [digits, List.range_succ_eq_map, List.map_map, Function.comp_def, Nat.testBit_succ]
    rw [this, value, ih, pow_succ, mul_comm (2 ^ T) 2, Nat.mod_mul, Nat.testBit_zero]
    rcases Nat.mod_two_eq_zero_or_one k with h | h <;> simp [h]

lemma embed_good (hc : check w H C = true) (σ : Equiv.Perm ι) :
    Good w C W addr ⇑(σ ^ 1) ⇑(σ ^ 0) (embed w addr fun i => addr (σ i)) := by
  simp only [check, Bool.and_eq_true] at hc
  obtain ⟨⟨⟨⟨-, he⟩, -⟩, -⟩, -⟩ := hc
  simp only [checkEmbed, List.all_eq_true, decide_eq_true_eq, List.mem_range] at he
  intro i b _ a ha
  have h1 := he ((addr i).testBit b) (by cases (addr i).testBit b <;> simp)
    ((addr (σ i)).testBit b) (by cases (addr (σ i)).testBit b <;> simp) a ha
  have hcell : cellAt addr ⇑(σ ^ 1) ⇑(σ ^ 0) i b
      = ⟨(addr i).testBit b, (addr (σ i)).testBit b, (addr i).testBit b⟩ := by simp [cellAt]
  rw [hcell, ← h1]
  unfold clampQ embed clamp
  push_cast
  rw [mulQ_cast, vecQ_cast]
  congr 4
  funext t
  by_cases ht : t = 0 <;> simp only [ht, ite_true, ite_false, sgn, sg] <;> split_ifs <;> simp

lemma run_good (hH : w.heads = [H]) (hc : check w H C = true) (hW : W * Real.exp (-(C.gap : ℝ)) ≤ (C.δ : ℝ))
    (hinj : Function.Injective addr) (hlt : ∀ j, addr j < 2 ^ W) (σ : Equiv.Perm ι) (gs : List Bool) :
    ∀ (e m : ℕ) (x : State ι), Good w C W addr ⇑(σ ^ e) ⇑(σ ^ m) x →
      Good w C W addr ⇑(σ ^ (e * 2 ^ gs.length)) ⇑(σ ^ (m + e * value gs)) (run w W gs x) := by
  induction gs with
  | nil => intro e m x hx; simpa [value, run] using hx
  | cons g gs ih =>
    intro e m x hx
    have h1 := block_good hH hc hW hinj hlt hx g
    have h2 : Good w C W addr ⇑(σ ^ (2 * e)) ⇑(σ ^ (m + e * g.toNat)) (block w W g x) := by
      convert h1 using 1
      · funext i; rw [two_mul, pow_add]; rfl
      · funext i; cases g
        · simp
        · simp [pow_add]
    have h3 := ih _ _ _ h2
    have e1 : e * 2 ^ (g :: gs).length = 2 * e * 2 ^ gs.length := by rw [List.length_cons, pow_succ]; ring
    have e2 : m + e * value (g :: gs) = m + e * g.toNat + 2 * e * value gs := by rw [value]; ring
    rw [e1, e2]; exact h3

/-- **Soundness.** Any weights that pass the finite check are right for every finite set of items with distinct
`W`-bit addresses, every permutation, every number of loops `T` and every exponent `k < 2 ^ T`. -/
theorem sound (hH : w.heads = [H]) (hc : check w H C = true) (hW : W * Real.exp (-(C.gap : ℝ)) ≤ (C.δ : ℝ))
    (hinj : Function.Injective addr) (hlt : ∀ j, addr j < 2 ^ W) (σ : Equiv.Perm ι) {T k : ℕ} (hk : k < 2 ^ T)
    (i : ι) : Answers w W addr σ T k i (addr ((σ ^ k) i)) := by
  intro b hb
  have hg := run_good hH hc hW hinj hlt σ (digits T k) 1 0 _ (embed_good (W := W) hc σ)
  rw [value_digits, Nat.mod_eq_of_lt hk, one_mul k, zero_add] at hg
  simp only [check, Bool.and_eq_true] at hc
  obtain ⟨⟨⟨⟨hsh, -⟩, -⟩, -⟩, ho⟩ := hc
  simp only [checkShape, Bool.and_eq_true, decide_eq_true_eq] at hsh
  obtain ⟨⟨-, hU⟩, -⟩ := hsh
  simp only [checkOutput, List.all_eq_true, decide_eq_true_eq] at ho
  have h1 := ho (cellAt addr ⇑(σ ^ (1 * 2 ^ (digits T k).length)) ⇑(σ ^ k) i b) (mem_cells _)
  have h2 : dot w.S w.U (run w W (digits T k) (embed w addr fun i => addr (σ i)) i b)
      = ((dotQ w.S w.U (phiQ C (cellAt addr ⇑(σ ^ (1 * 2 ^ (digits T k).length)) ⇑(σ ^ k) i b)) : ℚ) : ℝ) := by
    rw [dotQ_cast]; exact dot_congr fun a ha => hg i b hb a (ha.trans_le hU)
  unfold forward logit
  rw [h2]
  have h3 := (Rat.cast_pos (K := ℝ)).2 h1
  push_cast at h3
  exact h3

end loops
end PermPow
