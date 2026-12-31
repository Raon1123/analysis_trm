import PowerDepth.Lower
import PowerDepth.Upper
import PowerDepth.Limits
import PowerDepth.OneLayer

/-!
# Main theorems

`Model.lean` holds every definition used below. `IsLeast S a` means: `a` is in `S` and no element of `S` is smaller.
`Nat.clog b x` is `⌈log_b x⌉`.
-/

namespace PowerDepth

lemma clog3_le {k L : ℕ} (h : 2 * k - 1 ≤ 3 ^ L) : Nat.clog 3 (2 * k - 1) ≤ L :=
  Nat.clog_le_of_le_pow h

/-- **Tripling law.** For `k ≥ 1` and `n ≥ 2k`, the least number of layers that computes `σ^k` is `⌈log₃ (2k-1)⌉`,
over all symmetric networks with first-order sums, any number of blank tokens included. -/
theorem tripling_law {n k : ℕ} (hk : 1 ≤ k) (hn : 2 * k ≤ n) :
    IsLeast {L | ∃ (b : ℕ) (N : AttnNet n b), N.Computes L k} (Nat.clog 3 (2 * k - 1)) :=
  ⟨⟨0, tripling_upper_attn n hk⟩, fun _ ⟨_, N, h⟩ => clog3_le (tripling_lower hk hn N h)⟩

/-- The same number for real softmax transformers with a ReLU MLP, and the same again when all layers share one block:
**loops are as good as layers** for permutation powers. -/
theorem tripling_law_softmax {n k : ℕ} (hk : 1 ≤ k) (hn : 2 * k ≤ n) :
    IsLeast {L | ∃ (c h m : ℕ) (N : SoftNet c h m), N.posKeys = false ∧ N.Computes n L k} (Nat.clog 3 (2 * k - 1)) ∧
    IsLeast {L | ∃ (c h m : ℕ) (N : SoftNet c h m), N.posKeys = false ∧ N.Looped ∧ N.Computes n L k}
      (Nat.clog 3 (2 * k - 1)) := by
  obtain ⟨N, h1, h2, h3⟩ := tripling_upper_clog n hk
  have low : ∀ {c h m L : ℕ} (N : SoftNet c h m), N.Computes n L k → Nat.clog 3 (2 * k - 1) ≤ L := fun N h =>
    clog3_le (tripling_lower hk hn (N.toAttn n) ((N.toAttn_computes n _ k).2 h))
  exact ⟨⟨⟨_, _, _, N, h1, h3⟩, fun _ ⟨_, _, _, N, _, h⟩ => low N h⟩,
    ⟨⟨_, _, _, N, h1, h2, h3⟩, fun _ ⟨_, _, _, N, _, _, h⟩ => low N h⟩⟩

/-- **Doubling law.** With fixed position keys the least number of layers is `⌈log₂ k⌉`. -/
theorem doubling_law {n k : ℕ} (hk : 1 ≤ k) (hn : k + 2 ≤ n) :
    IsLeast {L | ∃ (b : ℕ) (N : AttnNet n b), N.FixedKeys ∧ N.Computes L k} (Nat.clog 2 k) :=
  ⟨⟨0, doubling_upper_attn n hk⟩, fun _ ⟨_, N, hN, h⟩ => Nat.clog_le_of_le_pow (doubling_lower hn N hN h)⟩

/-- The doubling law for real softmax transformers whose keys are made from the position embedding, layered or looped. -/
theorem doubling_law_softmax {n k : ℕ} (hk : 1 ≤ k) (hn : k + 2 ≤ n) :
    IsLeast {L | ∃ (c h m : ℕ) (N : SoftNet c h m), N.posKeys = true ∧ N.Computes n L k} (Nat.clog 2 k) ∧
    IsLeast {L | ∃ (c h m : ℕ) (N : SoftNet c h m), N.posKeys = true ∧ N.Looped ∧ N.Computes n L k}
      (Nat.clog 2 k) := by
  obtain ⟨N, h1, h2, h3⟩ := doubling_upper_clog n hk
  have low : ∀ {c h m L : ℕ} (N : SoftNet c h m), N.posKeys = true → N.Computes n L k → Nat.clog 2 k ≤ L :=
    fun N hN h => Nat.clog_le_of_le_pow
      (doubling_lower hn (N.toAttn n) (N.toAttn_fixedKeys n hN) ((N.toAttn_computes n _ k).2 h))
  exact ⟨⟨⟨_, _, _, N, h1, h3⟩, fun _ ⟨_, _, _, N, hN, h⟩ => low N hN h⟩,
    ⟨⟨_, _, _, N, h1, h2, h3⟩, fun _ ⟨_, _, _, N, hN, _, h⟩ => low N hN h⟩⟩

/-- Reach, in the form of the working sketch: `L` layers compute `σ^k` for all large sizes iff `k ≤ (3^L + 1)/2`. -/
theorem reach {k L : ℕ} (hk : 1 ≤ k) :
    (∀ n, 2 * k ≤ n → ∃ (c h m : ℕ) (N : SoftNet c h m), N.posKeys = false ∧ N.Looped ∧ N.Computes n L k) ↔
    k ≤ (3 ^ L + 1) / 2 := by
  constructor
  · intro h
    obtain ⟨_, _, _, N, _, _, h⟩ := h (2 * k) le_rfl
    have := tripling_lower hk le_rfl (N.toAttn _) ((N.toAttn_computes _ _ k).2 h)
    omega
  · intro h n _
    obtain ⟨B, pos, tok, out, h'⟩ := tripling_upper n
    obtain ⟨bias, h''⟩ := h' L k hk (by omega)
    exact ⟨_, _, _, _, rfl, fun _ => rfl, h'' n le_rfl⟩

end PowerDepth
