/-
The looped transformer, over the real numbers with the real softmax.
Nothing here is specific to the trained weights: `Weights` is raw data (integers over a common
denominator) and `forward` is the network that runs them. It mirrors `model.py` line by line.
-/
import Mathlib.Analysis.SpecialFunctions.Exp
import Mathlib.Algebra.BigOperators.Fin

namespace PermPow
open scoped BigOperators

abbrev Mat := List (List ℤ)

/-- One attention head (`dk × c`, `dk × c`, `dv × c`, `c × dv`). -/
structure Head where
  Q : Mat
  K : Mat
  V : Mat
  O : Mat

/-- Every number of the trained network, as integer numerators over `S`. -/
structure Weights where
  S  : ℕ
  c  : ℕ
  E  : Mat
  e0 : List ℤ
  D  : Mat
  heads : List Head
  W1 : Mat
  c1 : List ℤ
  W2 : Mat
  c2 : List ℤ
  U  : List ℤ
  u0 : ℤ

/-- Channel vectors. Entries past the intended length are never read. -/
abbrev Vec := ℕ → ℝ

/-- `⟨row, x⟩ / S`. -/
noncomputable def dot (S : ℕ) (r : List ℤ) (x : Vec) : ℝ :=
  ∑ a ∈ Finset.range r.length, ((r.getD a 0 : ℤ) : ℝ) / S * x a

/-- Matrix-vector product. -/
noncomputable def mulVec (S : ℕ) (M : Mat) (x : Vec) : Vec := fun i => dot S (M.getD i []) x

/-- A bias or embedding vector. -/
noncomputable def vec (S : ℕ) (v : List ℤ) : Vec := fun i => ((v.getD i 0 : ℤ) : ℝ) / S

noncomputable def clamp (z : ℝ) : ℝ := max (-1) (min 1 z)
noncomputable def relu (z : ℝ) : ℝ := max 0 z

/-- The usual softmax over a finite index type. -/
noncomputable def softmax {ι : Type*} [Fintype ι] (s : ι → ℝ) (j : ι) : ℝ :=
  Real.exp (s j) / ∑ l, Real.exp (s l)

variable {ι : Type*} [Fintype ι]

/-- The state of all tokens: token → address bit → channel. A token's vector is the `W * c` block. -/
abbrev State (ι : Type*) := ι → ℕ → Vec

/-- `⟨query_i, key_j⟩`, summed over the `W` address bits and the `dk` key channels. -/
noncomputable def score (w : Weights) (H : Head) (W : ℕ) (hi hj : ℕ → Vec) : ℝ :=
  ∑ b ∈ Finset.range W, ∑ κ ∈ Finset.range H.Q.length,
    mulVec w.S H.Q (hi b) κ * mulVec w.S H.K (hj b) κ

/-- Output of one head at token `i`, bit `b`. -/
noncomputable def headOut (w : Weights) (H : Head) (W : ℕ) (h : State ι) (i : ι) (b : ℕ) : Vec :=
  mulVec w.S H.O fun v => ∑ j, softmax (fun l => score w H W (h i) (h l)) j * mulVec w.S H.V (h j b) v

/-- One pass through the block, given the current binary digit of the exponent. -/
noncomputable def block (w : Weights) (W : ℕ) (digit : Bool) (x : State ι) : State ι :=
  let h : State ι := fun i b a => x i b a + vec w.S (w.D.getD digit.toNat []) a
  let y : State ι := fun i b a => h i b a + (w.heads.map fun H => headOut w H W h i b a).sum
  fun i b a => clamp (y i b a
    + mulVec w.S w.W2 (fun f => relu (mulVec w.S w.W1 (y i b) f + vec w.S w.c1 f)) a
    + vec w.S w.c2 a)

/-- Bit `b` of `m`, as `±1`. -/
def sgn (m b : ℕ) : ℤ := if m.testBit b then 1 else -1

/-- Token `i` is given its own address and the address of its image, bit by bit, and nothing else. -/
noncomputable def embed (w : Weights) (own image : ι → ℕ) : State ι := fun i b a =>
  clamp (mulVec w.S w.E (fun t => if t = 0 then (sgn (own i) b : ℝ) else (sgn (image i) b : ℝ)) a
    + vec w.S w.e0 a)

/-- The loop: the same block once per binary digit, first digit first. -/
noncomputable def run (w : Weights) (W : ℕ) : List Bool → State ι → State ι
  | [], x => x
  | g :: gs, x => run w W gs (block w W g x)

/-- Output number for bit `b` of token `i`; its sign is the predicted bit. -/
noncomputable def logit (w : Weights) (x : State ι) (i : ι) (b : ℕ) : ℝ :=
  dot w.S w.U (x i b) + (w.u0 : ℝ) / w.S

/-- The low `T` binary digits of `k`, least significant first. -/
def digits (T k : ℕ) : List Bool := (List.range T).map k.testBit

/-- The network's outputs on permutation `σ`, item `i` having address `addr i`, exponent `k`, `T` loops. -/
noncomputable def forward (w : Weights) (W : ℕ) (addr : ι → ℕ) (σ : Equiv.Perm ι) (T k : ℕ) :
    ι → ℕ → ℝ :=
  logit w (run w W (digits T k) (embed w addr fun i => addr (σ i)))

/-- The network answers address `m` at token `i`: every output bit has strictly the right sign. -/
def Answers (w : Weights) (W : ℕ) (addr : ι → ℕ) (σ : Equiv.Perm ι) (T k : ℕ) (i : ι) (m : ℕ) : Prop :=
  ∀ b < W, 0 < (sgn m b : ℝ) * forward w W addr σ T k i b

end PermPow
