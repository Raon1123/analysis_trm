/-
The finite check on a weights file, in rational arithmetic. It speaks about one address bit of one or two
tokens and never mentions the number of tokens, the permutation or the exponent.
-/
import PermPow.Model
import Mathlib.Data.Rat.Cast.Order

namespace PermPow

abbrev VecQ := ℕ → ℚ

def sumQ (n : ℕ) (f : ℕ → ℚ) : ℚ := ((List.range n).map f).sum
def dotQ (S : ℕ) (r : List ℤ) (x : VecQ) : ℚ := sumQ r.length fun a => (r.getD a 0 : ℚ) / S * x a
/-- `∑ |r_a| / S * e_a`: how far `dot` can move when coordinate `a` moves by at most `e a`. -/
def absQ (S : ℕ) (r : List ℤ) (e : VecQ) : ℚ := sumQ r.length fun a => |(r.getD a 0 : ℚ) / S| * e a
def mulQ (S : ℕ) (M : Mat) (x : VecQ) : VecQ := fun i => dotQ S (M.getD i []) x
def vecQ (S : ℕ) (v : List ℤ) : VecQ := fun i => (v.getD i 0 : ℚ) / S
def clampQ (z : ℚ) : ℚ := max (-1) (min 1 z)

def sg (b : Bool) : ℤ := if b then 1 else -1

/-- The state of one address bit of one token: bit of its own address, of where the current power sends it,
and of the answer so far. -/
structure Cell where
  a : Bool
  p : Bool
  r : Bool
deriving DecidableEq

/-- What has to be supplied with the weights: the state vector of each cell, an attention margin `gap`
per differing address bit, and a tolerated amount `δ` of misplaced softmax mass. -/
structure Cert where
  phi : Cell → List ℤ
  gap : ℕ
  δ   : ℚ

section
variable (w : Weights) (H : Head) (C : Cert)

def phiQ (s : Cell) : VecQ := fun a => ((C.phi s).getD a 0 : ℚ)
def hQ (g : Bool) (s : Cell) : VecQ := fun a => phiQ C s a + vecQ w.S (w.D.getD g.toNat []) a

/-- Score of query cell `s` against key cell `u`: one address bit's share. -/
def scoreQ (g : Bool) (s u : Cell) : ℚ :=
  sumQ H.Q.length fun κ => mulQ w.S H.Q (hQ w C g s) κ * mulQ w.S H.K (hQ w C g u) κ

/-- State after attention, if the head looked only at a token with cell `u`. -/
def yQ (g : Bool) (s u : Cell) : VecQ := fun a => hQ w C g s a + mulQ w.S H.O (mulQ w.S H.V (hQ w C g u)) a
def mQ (g : Bool) (s u : Cell) : VecQ := fun f => max 0 (mulQ w.S w.W1 (yQ w H C g s u) f + vecQ w.S w.c1 f)
/-- Block output before the clamp, same assumption. -/
def zQ (g : Bool) (s u : Cell) : VecQ := fun a =>
  yQ w H C g s u a + mulQ w.S w.W2 (mQ w H C g s u) a + vecQ w.S w.c2 a

/-- Error bounds when a fraction `δ` of the attention goes elsewhere. -/
def eV : VecQ := fun v => C.δ * absQ w.S (H.V.getD v []) fun _ => 2
def eY : VecQ := fun a => absQ w.S (H.O.getD a []) (eV w H C)
def eZ : VecQ := fun a => eY w H C a + absQ w.S (w.W2.getD a []) fun f => absQ w.S (w.W1.getD f []) (eY w H C)

def cells : List Cell :=
  [⟨false, false, false⟩, ⟨false, false, true⟩, ⟨false, true, false⟩, ⟨false, true, true⟩,
   ⟨true, false, false⟩, ⟨true, false, true⟩, ⟨true, true, false⟩, ⟨true, true, true⟩]

def rowsFit (M : Mat) : Bool := M.all fun r => decide (r.length ≤ w.c)

def checkShape : Bool :=
  decide (0 < w.S) && decide (0 ≤ C.δ) && rowsFit w H.Q && rowsFit w H.K && rowsFit w H.V && rowsFit w w.W1
    && decide (w.U.length ≤ w.c)
    && cells.all fun s => (List.range w.c).all fun a => decide ((C.phi s).getD a 0 = 1 ∨ (C.phi s).getD a 0 = -1)

def checkEmbed : Bool :=
  [false, true].all fun a => [false, true].all fun p => (List.range w.c).all fun ch =>
    decide (clampQ (mulQ w.S w.E (fun t => if t = 0 then (sg a : ℚ) else (sg p : ℚ)) ch + vecQ w.S w.e0 ch)
      = phiQ C ⟨a, p, a⟩ ch)

def checkMargin : Bool :=
  [false, true].all fun g => cells.all fun s => cells.all fun u => cells.all fun v =>
    decide (u.a = s.p →
      if v.a = u.a then scoreQ w H C g s v = scoreQ w H C g s u
      else scoreQ w H C g s v + C.gap ≤ scoreQ w H C g s u)

def next (g : Bool) (s u : Cell) : Cell := ⟨s.a, u.p, if g then u.r else s.r⟩

def checkUpdate : Bool :=
  [false, true].all fun g => cells.all fun s => cells.all fun u => (List.range w.c).all fun ch =>
    decide (u.a = s.p → 1 ≤ phiQ C (next g s u) ch * zQ w H C g s u ch - eZ w H C ch)

def checkOutput : Bool :=
  cells.all fun s => decide (0 < (sg s.r : ℚ) * (dotQ w.S w.U (phiQ C s) + (w.u0 : ℚ) / w.S))

/-- The whole finite check. -/
def check : Bool :=
  checkShape w H C && checkEmbed w C && checkMargin w H C && checkUpdate w H C && checkOutput w C

end
end PermPow
