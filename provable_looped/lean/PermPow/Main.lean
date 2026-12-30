/-
The theorem about the published weights, read from `weights/weights.json` when this file is compiled.
-/
import PermPow.Sound
import PermPow.Load
import Mathlib.Analysis.Complex.ExponentialBounds

namespace PermPow

/-- The exact published weights: 60 nonzero integers over the denominator 4. -/
def published : Weights := weights_from_file% "../../weights/weights.json"

def publishedHead : Head := published.heads.headD ⟨[], [], [], []⟩

/-- What the state of each address bit looks like after training: channels 0, 3, 4 hold minus the token's own
address bit, channel 1 minus the answer bit, channel 2 minus the pointer bit. -/
def publishedCert : Cert where
  phi s := [-(sg s.a), -(sg s.r), -(sg s.p), -(sg s.a), -(sg s.a)]
  gap := 23
  δ := 1 / 128

-- Everything after `published_check` treats the data as opaque.

set_option maxRecDepth 100000 in
/-- The finite check, evaluated by the Lean kernel itself (no `native_decide`). -/
theorem published_check : check published publishedHead publishedCert = true := by decide +kernel

theorem published_heads : published.heads = [publishedHead] := by decide +kernel

attribute [irreducible] published publishedHead

/-- Softmax leakage stays below the tolerated amount for addresses of up to `2 ^ 26` bits. -/
theorem published_leak {W : ℕ} (hW : W ≤ 2 ^ 26) :
    W * Real.exp (-((publishedCert.gap : ℕ) : ℝ)) ≤ ((publishedCert.δ : ℚ) : ℝ) := by
  have h1 : (2 : ℝ) ^ 33 ≤ Real.exp 23 := by
    have h : Real.exp 23 = Real.exp 1 ^ 23 := by rw [← Real.exp_natCast_mul]; norm_num
    rw [h]
    calc (2 : ℝ) ^ 33 ≤ 2.7182818283 ^ 23 := by norm_num
      _ ≤ Real.exp 1 ^ 23 := pow_le_pow_left₀ (by norm_num) Real.exp_one_gt_d9.le _
  have h2 : (W : ℝ) ≤ 2 ^ 26 := by exact_mod_cast hW
  have h3 : ((publishedCert.gap : ℕ) : ℝ) = 23 := by norm_num [publishedCert]
  have h4 : ((publishedCert.δ : ℚ) : ℝ) = 1 / 128 := by norm_num [publishedCert]
  rw [h3, h4, Real.exp_neg, ← div_eq_mul_inv, div_le_iff₀ (Real.exp_pos _)]
  calc (W : ℝ) ≤ 2 ^ 26 := h2
    _ = 1 / 128 * 2 ^ 33 := by norm_num
    _ ≤ 1 / 128 * Real.exp 23 := by linarith

/-- **General theorem.** For every finite set of items carrying distinct `W`-bit addresses, `W ≤ 2 ^ 26`, every
permutation `σ` of them, every loop count `T` and every exponent `k < 2 ^ T`: after `T` loops the published
weights output, at every item `i`, the address of `σ ^ k` applied to `i`. -/
theorem published_correct {ι : Type*} [Fintype ι] {W : ℕ} (hW : W ≤ 2 ^ 26) (addr : ι → ℕ)
    (hinj : Function.Injective addr) (hlt : ∀ i, addr i < 2 ^ W) (σ : Equiv.Perm ι) {T k : ℕ} (hk : k < 2 ^ T)
    (i : ι) : Answers published W addr σ T k i (addr ((σ ^ k) i)) :=
  sound (w := published) (H := publishedHead) (C := publishedCert) published_heads published_check
    (published_leak hW) hinj hlt σ hk i

/-- **The million-item case.** Items `0 … n - 1` with their 20-bit binary numbers as addresses, `n ≤ 1,000,000`,
any permutation, any power below `2 ^ 64`, 64 loops: every one of the 20 output bits at every item is right. -/
theorem published_million {n : ℕ} (hn : n ≤ 1000000) (σ : Equiv.Perm (Fin n)) {k : ℕ} (hk : k < 2 ^ 64)
    (i : Fin n) : Answers published 20 (fun j : Fin n => (j : ℕ)) σ 64 k i ((σ ^ k) i : Fin n) :=
  published_correct (W := 20) (T := 64) (by norm_num) (fun j : Fin n => (j : ℕ)) Fin.val_injective
    (fun j => lt_of_lt_of_le j.isLt (hn.trans (by norm_num))) σ hk i

end PermPow
