/-
The kernel's own link between the theorem and the file: writing `published` out again gives exactly the
text of `weights/weights.json`. The reader in `Load.lean` need not be trusted.
-/
import PermPow.Main

namespace PermPow

/-- The text of the published file, as a string literal. -/
def weightsFile : String := include_str "../../weights/weights.json"

/-- Decimal digits of `n`, given at least as much fuel as there are digits. -/
def digitChars : ℕ → ℕ → List Char
  | 0, _ => []
  | f + 1, n => (if n < 10 then [] else digitChars f (n / 10)) ++ [Char.ofNat (48 + n % 10)]

def natChars (n : ℕ) : List Char := digitChars (n + 1) n
def intChars (z : ℤ) : List Char := (if z < 0 then ['-'] else []) ++ natChars z.natAbs

def newline (d : ℕ) : List Char := '\n' :: List.replicate d ' '

/-- Items one per line inside brackets, as Python's `json.dump(…, indent=1)` writes them at depth `d`. -/
def brackets (l r : Char) (d : ℕ) (xs : List (List Char)) : List Char :=
  l :: List.intercalate [','] (xs.map (newline (d + 1) ++ ·)) ++ newline d ++ [r]

def vecChars (d : ℕ) (v : List ℤ) : List Char := brackets '[' ']' d (v.map intChars)
def matChars (d : ℕ) (M : Mat) : List Char := brackets '[' ']' d (M.map (vecChars (d + 1)))
def entry (k : List Char) (v : List Char) : List Char := '"' :: k ++ ['"', ':', ' '] ++ v

def headChars (H : Head) : List Char := brackets '{' '}' 2
  [entry ['Q'] (matChars 3 H.Q), entry ['K'] (matChars 3 H.K), entry ['V'] (matChars 3 H.V), entry ['O'] (matChars 3 H.O)]

/-- The weights file for `w`. -/
def fileChars (w : Weights) : List Char := brackets '{' '}' 0
  [entry ['S'] (natChars w.S), entry ['c'] (natChars w.c), entry ['E'] (matChars 1 w.E),
   entry ['e', '0'] (vecChars 1 w.e0), entry ['D'] (matChars 1 w.D),
   entry ['h', 'e', 'a', 'd', 's'] (brackets '[' ']' 1 (w.heads.map headChars)),
   entry ['W', '1'] (matChars 1 w.W1), entry ['c', '1'] (vecChars 1 w.c1), entry ['W', '2'] (matChars 1 w.W2),
   entry ['c', '2'] (vecChars 1 w.c2), entry ['U'] (vecChars 1 w.U), entry ['u', '0'] (intChars w.u0)]

set_option maxRecDepth 100000 in
/-- The file is exactly `published`, written out. Checked by the kernel. -/
theorem published_file : weightsFile = String.ofList (fileChars published) := by decide +kernel

/-- Every matrix has the shape stated in `SPEC.md`, so no channel or hidden unit is silently read as 0. -/
theorem published_shape :
    let w := published; let H := publishedHead
    let shape (M : Mat) (r c : ℕ) := M.length = r ∧ ∀ v ∈ M, v.length = c
    w.S = 4 ∧ w.c = 5 ∧ w.heads = [H] ∧ shape w.E 5 2 ∧ w.e0.length = 5 ∧ shape w.D 2 5
      ∧ shape H.Q 1 5 ∧ shape H.K 1 5 ∧ shape H.V 2 5 ∧ shape H.O 5 2
      ∧ shape w.W1 12 5 ∧ w.c1.length = 12 ∧ shape w.W2 5 12 ∧ w.c2.length = 5 ∧ w.U.length = 5 := by
  decide +kernel

lemma sum_testBit (m W : ℕ) : (∑ b ∈ Finset.range W, if m.testBit b then 2 ^ b else 0) = m % 2 ^ W := by
  induction W with
  | zero => simp [Nat.mod_one]
  | succ W ih =>
    rw [Finset.sum_range_succ, ih, Nat.mod_pow_succ, Nat.testBit_eq_decide_div_mod_eq]
    rcases Nat.mod_two_eq_zero_or_one (m / 2 ^ W) with h | h <;> simp [h]

open Classical in
/-- The million-item theorem as a plain equation: reading the output signs as binary digits gives `σ ^ k` at `i`. -/
theorem published_million_decoded {n : ℕ} (hn : n ≤ 1000000) (σ : Equiv.Perm (Fin n)) {k : ℕ} (hk : k < 2 ^ 64)
    (i : Fin n) : (∑ b ∈ Finset.range 20,
      if 0 < forward published 20 (fun j : Fin n => (j : ℕ)) σ 64 k i b then 2 ^ b else 0) = ((σ ^ k) i : ℕ) := by
  have h := published_million hn σ hk i
  rw [← Nat.mod_eq_of_lt (lt_of_lt_of_le ((σ ^ k) i).isLt (hn.trans (by norm_num : 1000000 ≤ 2 ^ 20))), ← sum_testBit]
  refine Finset.sum_congr rfl fun b hb => ?_
  have hb := h b (Finset.mem_range.1 hb)
  unfold sgn at hb
  cases ht : ((σ ^ k) i : ℕ).testBit b <;> simp only [ht] at hb ⊢
  · rw [ite_eq_right (by push_cast at hb; simp at hb; linarith)]; simp
  · rw [ite_eq_left (by simpa using hb)]; simp

end PermPow
