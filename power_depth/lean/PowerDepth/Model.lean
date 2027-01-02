import Mathlib

/-!
# The model of attention

Task: the input is a permutation `σ` of `Fin n`, given as `n` tokens; token `i` carries its own position `i`
and the item `σ i`. The network must output `(σ ^ k) i` at token `i`.

Two classes of networks are defined.

* `AttnNet` is the class for the **lower bound**. States are arbitrary, the message from token `j` to token `i` is an
  arbitrary function of both states, and messages are summed over all tokens. There may be any number of blank tokens
  that carry no names. Weights may depend on `n`, on `k`, on the number of layers and on the layer. Two assumptions
  carry the result:
  1. *Relabelling symmetry*: renaming the items renames the computation (the `_equiv` fields).
  2. *First-order sums*: what is summed over tokens is a vector with one entry (in any group `E`) per item name,
     not one entry per pair of names. This is the type `Fin n → E` of `msg`.
  Under these, softmax attention is covered with any number of heads and channels (each head symmetric by itself; its
  normaliser is one more channel, see `Upper/ToAttn.lean`), with any MLP, residuals, and LayerNorm.
  **Not covered**, and false there: heads indexed by names or pairs of names, tokens or blanks that stand for pairs of
  names, causal masks, relative-position biases and RoPE, numeric positions, and networks without the symmetry.
  `../counterexamples/` has working networks that beat the bound in these cases.
* `SoftNet` is the class for the **upper bound**: a plain residual transformer block with real softmax
  attention and a one-hidden-layer ReLU MLP, given by matrices.
-/

open Equiv

namespace PowerDepth

/-- Renaming the items by `g` moves the entry of item `s` to item `g s`. -/
def rel {n : ℕ} {E : Type*} (g : Perm (Fin n)) (v : Fin n → E) : Fin n → E := fun s => v (g⁻¹ s)

/-- The general class (lower bound). `b` is the number of blank tokens. -/
structure AttnNet (n b : ℕ) where
  /-- token states: any type on which renamings act -/
  X : Type
  [act : MulAction (Perm (Fin n)) X]
  /-- channels of the summed messages: any abelian group, e.g. `ℝ^c` -/
  E : Type
  [grp : AddCommGroup E]
  embed : Fin n → Fin n → X
  blank : Fin b → X
  msg : ℕ → X → X → Fin n → E
  upd : ℕ → X → (Fin n → E) → X
  logit : X → Fin n → ℝ
  embed_equiv : ∀ (g : Perm (Fin n)) i a, embed (g i) (g a) = g • embed i a
  blank_equiv : ∀ (g : Perm (Fin n)) t, g • blank t = blank t
  msg_equiv : ∀ l (g : Perm (Fin n)) x y, msg l (g • x) (g • y) = rel g (msg l x y)
  upd_equiv : ∀ l (g : Perm (Fin n)) x v, upd l (g • x) (rel g v) = g • upd l x v
  logit_equiv : ∀ (g : Perm (Fin n)) x, logit (g • x) = rel g (logit x)

attribute [instance] AttnNet.act AttnNet.grp

namespace AttnNet
variable {n b : ℕ} (N : AttnNet n b)

/-- State of every token (items, then blanks) after `l` layers on input `σ`. -/
def state (σ : Perm (Fin n)) : ℕ → Fin n ⊕ Fin b → N.X
  | 0, .inl i => N.embed i (σ i)
  | 0, .inr t => N.blank t
  | l + 1, u => N.upd l (state σ l u) (∑ w, N.msg l (state σ l u) (state σ l w))

/-- With `L` layers, the largest logit at token `i` is at `σ^k i`, strictly, for every permutation and every token. -/
def Computes (L k : ℕ) : Prop :=
  ∀ (σ : Perm (Fin n)) (i s : Fin n), s ≠ (σ ^ k) i →
    N.logit (N.state σ L (.inl i)) s < N.logit (N.state σ L (.inl i)) ((σ ^ k) i)

/-- Renaming acts on item tokens and leaves blank tokens alone. -/
def renameTok (g : Perm (Fin n)) : Fin n ⊕ Fin b → Fin n ⊕ Fin b := Sum.map g id

/-- Look-up keys are fixed positions: the message from token `u` to token `t` is a value computed from the state of
`u`, multiplied by a weight that sees the *position* of `u` but not its state. A weight may be any additive map of the
channels (so every head has its own weight, and the softmax normaliser is one more channel). -/
def FixedKeys : Prop :=
  ∃ (w : ℕ → N.X → Fin n ⊕ Fin b → (N.E →+ N.E)) (v : ℕ → N.X → Fin n → N.E),
    (∀ l (g : Perm (Fin n)) x u, w l (g • x) (renameTok g u) = w l x u) ∧
    (∀ l (g : Perm (Fin n)) x, v l (g • x) = rel g (v l x)) ∧
    ∀ l σ t u s, N.msg l (N.state σ l t) (N.state σ l u) s = w l (N.state σ l t) u (v l (N.state σ l u) s)

end AttnNet

/-! ## Concrete softmax transformers -/

/-- A token vector: `c` real channels for each of the `n` item names (dimension `n * c`). -/
abbrev Tok (n c : ℕ) := Fin n → Fin c → ℝ

/-- Weights of one transformer block: `h` heads and a ReLU layer with `m` hidden units. The same small matrices are
applied at every item name, which is what relabelling symmetry means for a linear map. -/
structure Block (c h m : ℕ) where
  Q : Fin h → Matrix (Fin c) (Fin c) ℝ
  K : Fin h → Matrix (Fin c) (Fin c) ℝ
  V : Fin h → Matrix (Fin c) (Fin c) ℝ
  W₁ : Matrix (Fin m) (Fin c) ℝ
  b₁ : Fin m → ℝ
  W₂ : Matrix (Fin c) (Fin m) ℝ

namespace Block
variable {n c h m : ℕ} (B : Block c h m)

/-- Dot product of a query vector and a key vector (over all `n * c` coordinates). -/
noncomputable def score (a : Fin h) (x y : Tok n c) : ℝ :=
  ∑ s, (B.Q a).mulVec (x s) ⬝ᵥ (B.K a).mulVec (y s)

/-- Softmax attention weight of token `j` for token `i`; `key j` is the vector the key of token `j` is made from. -/
noncomputable def att (key X : Fin n → Tok n c) (a : Fin h) (i j : Fin n) : ℝ :=
  Real.exp (B.score a (X i) (key j)) / ∑ j', Real.exp (B.score a (X i) (key j'))

/-- Residual stream after attention. -/
noncomputable def mid (key X : Fin n → Tok n c) (i : Fin n) : Tok n c := fun s =>
  X i s + ∑ a, ∑ j, B.att key X a i j • (B.V a).mulVec (X j s)

/-- Residual ReLU layer. -/
noncomputable def mlp (x : Tok n c) : Tok n c := fun s =>
  x s + B.W₂.mulVec (fun r => max (B.W₁.mulVec (x s) r + B.b₁ r) 0)

/-- One transformer block. -/
noncomputable def apply (key X : Fin n → Tok n c) : Fin n → Tok n c := fun i => B.mlp (B.mid key X i)

end Block

/-- A softmax transformer. If `posKeys` is true, keys are made from the position embedding alone. -/
structure SoftNet (c h m : ℕ) where
  pos : Fin c → ℝ
  tok : Fin c → ℝ
  bias : Fin c → ℝ
  out : Fin c → ℝ
  block : ℕ → Block c h m
  posKeys : Bool

namespace SoftNet
variable {c h m : ℕ} (N : SoftNet c h m) (n : ℕ)

/-- Position embedding of token `i`. -/
def posEmb (i : Fin n) : Tok n c := fun s => if s = i then N.pos else 0

/-- Token `i` holding item `a`: one-hot position + one-hot item + a constant. -/
def embed (i a : Fin n) : Tok n c := fun s => N.posEmb n i s + (if s = a then N.tok else 0) + N.bias

noncomputable def state (σ : Perm (Fin n)) : ℕ → Fin n → Tok n c
  | 0 => fun i => N.embed n i (σ i)
  | l + 1 => (N.block l).apply (if N.posKeys then N.posEmb n else state σ l) (state σ l)

noncomputable def logit (x : Tok n c) (s : Fin n) : ℝ := x s ⬝ᵥ N.out

/-- With `L` layers, the largest logit at token `i` is at `σ^k i`, strictly, for every permutation and every token. -/
def Computes (L k : ℕ) : Prop :=
  ∀ (σ : Perm (Fin n)) (i s : Fin n), s ≠ (σ ^ k) i →
    N.logit n (N.state n σ L i) s < N.logit n (N.state n σ L i) ((σ ^ k) i)

/-- The same block is used in every layer (a looped transformer). -/
def Looped : Prop := ∀ l, N.block l = N.block 0

end SoftNet
end PowerDepth
