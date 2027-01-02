import PowerDepth.Upper.ToAttn
import PowerDepth.Upper.Triple
import PowerDepth.Upper.Double

/-!
# Upper bounds

* `SoftNet.toAttn_computes`, `SoftNet.toAttn_fixedKeys`: softmax transformers are a special case of `AttnNet`.
* `tripling_upper`: a looped softmax transformer computes `σ ^ k` in `L` loops whenever `1 ≤ k` and `2 k ≤ 3 ^ L + 1`.
* `doubling_upper`: the same with fixed position keys whenever `1 ≤ k ≤ 2 ^ L`.
* `*_clog`: the same results with the number of loops written as `⌈log₃ (2k-1)⌉` and `⌈log₂ k⌉`.
-/

namespace PowerDepth

/-- **Tripling, upper bound.** For every size bound `N₀` there is ONE softmax block (10 channels per name, 2 heads,
24 hidden units), with fixed position, item and read-out vectors, such that for all numbers of loops `L` and all
powers `1 ≤ k ≤ (3 ^ L + 1) / 2` some start vector makes `L` loops of the block compute `σ ^ k` for all sizes
`n ≤ N₀`. -/
theorem tripling_upper (N₀ : ℕ) : ∃ (B : Block 10 2 24) (pos tok out : Fin 10 → ℝ),
    ∀ L k, 1 ≤ k → 2 * k ≤ 3 ^ L + 1 → ∃ bias : Fin 10 → ℝ, ∀ n ≤ N₀,
      SoftNet.Computes ⟨pos, tok, bias, out, fun _ => B, false⟩ n L k :=
  ⟨Triple.block (temp N₀), Triple.pos, Triple.tok, Triple.out, Triple.computes N₀⟩

/-- **Doubling, upper bound.** The same with keys made from fixed positions (7 channels per name, 1 head, 13 hidden
units), for all powers `1 ≤ k ≤ 2 ^ L`. -/
theorem doubling_upper (N₀ : ℕ) : ∃ (B : Block 7 1 13) (pos tok out : Fin 7 → ℝ),
    ∀ L k, 1 ≤ k → k ≤ 2 ^ L → ∃ bias : Fin 7 → ℝ, ∀ n ≤ N₀,
      SoftNet.Computes ⟨pos, tok, bias, out, fun _ => B, true⟩ n L k :=
  ⟨Double.block (temp N₀), Double.pos, Double.tok, Double.out, Double.computes N₀⟩

/-- `⌈log₃ (2k-1)⌉` loops of a softmax transformer compute `σ ^ k`. -/
theorem tripling_upper_clog (n : ℕ) {k : ℕ} (hk : 1 ≤ k) :
    ∃ N : SoftNet 10 2 24, N.posKeys = false ∧ N.Looped ∧ N.Computes n (Nat.clog 3 (2 * k - 1)) k := by
  obtain ⟨B, pos, tok, out, H⟩ := tripling_upper n
  have := Nat.le_pow_clog (b := 3) (by norm_num) (2 * k - 1)
  obtain ⟨v, hv⟩ := H (Nat.clog 3 (2 * k - 1)) k hk (by omega)
  exact ⟨_, rfl, fun _ => rfl, hv n le_rfl⟩

/-- `⌈log₂ k⌉` loops of a softmax transformer with fixed position keys compute `σ ^ k`. -/
theorem doubling_upper_clog (n : ℕ) {k : ℕ} (hk : 1 ≤ k) :
    ∃ N : SoftNet 7 1 13, N.posKeys = true ∧ N.Looped ∧ N.Computes n (Nat.clog 2 k) k := by
  obtain ⟨B, pos, tok, out, H⟩ := doubling_upper n
  obtain ⟨v, hv⟩ := H _ k hk (Nat.le_pow_clog (by norm_num) k)
  exact ⟨_, rfl, fun _ => rfl, hv n le_rfl⟩

/-- `tripling_upper_clog` in the general attention class, without blank tokens. -/
theorem tripling_upper_attn (n : ℕ) {k : ℕ} (hk : 1 ≤ k) :
    ∃ N : AttnNet n 0, N.Computes (Nat.clog 3 (2 * k - 1)) k := by
  obtain ⟨N, -, -, hN⟩ := tripling_upper_clog n hk
  exact ⟨N.toAttn n, (N.toAttn_computes n _ _).2 hN⟩

/-- `doubling_upper_clog` in the general attention class with fixed keys, without blank tokens. -/
theorem doubling_upper_attn (n : ℕ) {k : ℕ} (hk : 1 ≤ k) :
    ∃ N : AttnNet n 0, N.FixedKeys ∧ N.Computes (Nat.clog 2 k) k := by
  obtain ⟨N, hp, -, hN⟩ := doubling_upper_clog n hk
  exact ⟨N.toAttn n, N.toAttn_fixedKeys n hp, (N.toAttn_computes n _ _).2 hN⟩

end PowerDepth
