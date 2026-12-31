import Mathlib

/-!
# The network, over the real numbers

This file is a transcription of `SPEC.md`. Together with the weight literal it is
everything a reader has to trust besides Lean's kernel; there are no proofs in it.
-/

namespace PermPower

/-- A sparse row: pairs (index, integer weight). The real weight is `v / den`. -/
abbrev Row := List (ℕ × ℤ)

/-- Integer weights exactly as listed in `weights/net.txt`. -/
structure Net where
  B : ℕ
  K : ℕ
  D : ℕ
  H : ℕ
  E : ℕ
  M : ℕ
  T : ℕ
  den : ℕ
  /-- `WQ[h][e]` lists `(c, v)`; the same for `WK`, `WV`. -/
  WQ : List (List Row)
  WK : List (List Row)
  WV : List (List Row)
  /-- `WO[h][c]` lists `(e, v)`. -/
  WO : List (List Row)
  /-- `Win[m]` lists `(c, v)`. -/
  Win : List Row
  bin : List ℤ
  /-- `Wout[c]` lists `(m, v)`. -/
  Wout : List Row
  bout : List ℤ
  /-- `WU[b]` lists `(c, v)`. -/
  WU : List Row
deriving DecidableEq

/-- `+1` if bit `b` of `j` is one, else `-1`. -/
def sgn (j b : ℕ) : ℝ := if j.testBit b then 1 else -1

/-- hardtanh. -/
noncomputable def clamp (x : ℝ) : ℝ := max (-1) (min 1 x)

namespace Net
variable (N : Net)

/-- Sparse row times vector. -/
noncomputable def dot (r : Row) (x : ℕ → ℝ) : ℝ :=
  (r.map fun p => (p.2 : ℝ) / N.den * x p.1).sum

variable {n : ℕ}

/-- The input vector of item `i`. -/
def embed (σ : Equiv.Perm (Fin n)) (k : ℕ) (i : Fin n) (c : ℕ) : ℝ :=
  if c < N.B then sgn i c
  else if c < 2 * N.B then sgn (σ i) (c - N.B)
  else if c < 3 * N.B then sgn i (c - 2 * N.B)
  else if c < 3 * N.B + N.K then sgn k (c - 3 * N.B)
  else 0

noncomputable def query (x : Fin n → ℕ → ℝ) (h e : ℕ) (i : Fin n) : ℝ :=
  N.dot ((N.WQ.getD h []).getD e []) (x i)
noncomputable def key (x : Fin n → ℕ → ℝ) (h e : ℕ) (i : Fin n) : ℝ :=
  N.dot ((N.WK.getD h []).getD e []) (x i)
noncomputable def value (x : Fin n → ℕ → ℝ) (h e : ℕ) (i : Fin n) : ℝ :=
  N.dot ((N.WV.getD h []).getD e []) (x i)

noncomputable def score (x : Fin n → ℕ → ℝ) (h : ℕ) (i j : Fin n) : ℝ :=
  ∑ e ∈ Finset.range N.E, N.query x h e i * N.key x h e j

/-- Real softmax over all `n` items. -/
noncomputable def att (x : Fin n → ℕ → ℝ) (h : ℕ) (i j : Fin n) : ℝ :=
  Real.exp (N.score x h i j) / ∑ j', Real.exp (N.score x h i j')

/-- State after the attention sublayer. -/
noncomputable def attn (x : Fin n → ℕ → ℝ) (i : Fin n) (c : ℕ) : ℝ :=
  x i c + ∑ h ∈ Finset.range N.H,
    N.dot ((N.WO.getD h []).getD c []) fun e => ∑ j, N.att x h i j * N.value x h e j

/-- Hidden units of the MLP. -/
noncomputable def hid (y : Fin n → ℕ → ℝ) (i : Fin n) (m : ℕ) : ℝ :=
  clamp ((N.bin.getD m 0 : ℝ) / N.den + N.dot (N.Win.getD m []) (y i))

/-- State after the MLP sublayer. -/
noncomputable def mlp (y : Fin n → ℕ → ℝ) (i : Fin n) (c : ℕ) : ℝ :=
  y i c + (N.bout.getD c 0 : ℝ) / N.den + N.dot (N.Wout.getD c []) (N.hid y i)

/-- One loop. -/
noncomputable def step (x : Fin n → ℕ → ℝ) : Fin n → ℕ → ℝ := N.mlp (N.attn x)

/-- The state after all `T` loops. -/
noncomputable def run (σ : Equiv.Perm (Fin n)) (k : ℕ) : Fin n → ℕ → ℝ :=
  N.step^[N.T] (N.embed σ k)

/-- Answer score of item `i` for candidate item `j`. -/
noncomputable def logit (σ : Equiv.Perm (Fin n)) (k : ℕ) (i j : Fin n) : ℝ :=
  ∑ b ∈ Finset.range N.B, sgn j b * N.dot (N.WU.getD b []) (N.run σ k i)

/-- The network is right on `(σ, k)`: for every item the correct answer beats every other item. -/
def Correct (σ : Equiv.Perm (Fin n)) (k : ℕ) : Prop :=
  ∀ i j : Fin n, j ≠ (σ ^ k) i → N.logit σ k i j < N.logit σ k i ((σ ^ k) i)

end Net
end PermPower
