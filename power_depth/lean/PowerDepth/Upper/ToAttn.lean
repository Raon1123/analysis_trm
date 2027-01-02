import PowerDepth.Model

/-!
# Softmax transformers are a special case of the general attention class

`SoftNet.toAttn` turns a concrete softmax transformer into an `AttnNet` without blank tokens. The message of a token
is `(exp score • value, exp score)` for each head; the update divides by the second entry (the softmax normaliser).
-/

open Equiv

namespace PowerDepth

/-- The state of a token of a softmax transformer together with the position of the token. -/
@[ext] structure SoftState (n c : ℕ) where
  /-- position of the token -/
  i : Fin n
  /-- token vector -/
  x : Tok n c

instance SoftState.act (n c : ℕ) : MulAction (Perm (Fin n)) (SoftState n c) where
  smul g y := ⟨g y.i, rel g y.x⟩
  one_smul y := by
    change (⟨(1 : Perm (Fin n)) y.i, rel 1 y.x⟩ : SoftState n c) = y
    ext <;> simp [rel]
  mul_smul g h y := by
    change (⟨(g * h) y.i, rel (g * h) y.x⟩ : SoftState n c) = ⟨g (h y.i), rel g (rel h y.x)⟩
    ext <;> simp [rel]

@[simp] theorem SoftState.smul_i {n c : ℕ} (g : Perm (Fin n)) (y : SoftState n c) : (g • y).i = g y.i := rfl
@[simp] theorem SoftState.smul_x {n c : ℕ} (g : Perm (Fin n)) (y : SoftState n c) : (g • y).x = rel g y.x := rfl

/-- The attention score does not change when both tokens are renamed. -/
theorem Block.score_rel {n c h m : ℕ} (B : Block c h m) (a : Fin h) (g : Perm (Fin n)) (x y : Tok n c) :
    B.score a (rel g x) (rel g y) = B.score a x y :=
  Equiv.sum_comp g⁻¹ (fun s => (B.Q a).mulVec (x s) ⬝ᵥ (B.K a).mulVec (y s))

namespace SoftNet
variable {c h m : ℕ} (N : SoftNet c h m) (n : ℕ)

/-- The vector the key of a token is made from. -/
def keyOf (y : SoftState n c) : Tok n c := if N.posKeys then N.posEmb n y.i else y.x

theorem posEmb_rel (g : Perm (Fin n)) (i : Fin n) : N.posEmb n (g i) = rel g (N.posEmb n i) := by
  funext s
  simp [posEmb, rel, Equiv.symm_apply_eq]

theorem keyOf_smul (g : Perm (Fin n)) (y : SoftState n c) : N.keyOf n (g • y) = rel g (N.keyOf n y) := by
  unfold keyOf
  split
  · exact N.posEmb_rel n g y.i
  · rfl

/-- A softmax transformer as a member of the general attention class. -/
noncomputable def toAttn : AttnNet n 0 where
  X := SoftState n c
  E := Fin h → (Fin c → ℝ) × ℝ
  embed i a := ⟨i, N.embed n i a⟩
  blank t := t.elim0
  msg l x y := fun s a =>
    (Real.exp ((N.block l).score a x.x (N.keyOf n y)) • ((N.block l).V a).mulVec (y.x s),
      Real.exp ((N.block l).score a x.x (N.keyOf n y)))
  upd l x v := ⟨x.i, (N.block l).mlp fun s => x.x s + ∑ a, (v s a).2⁻¹ • (v s a).1⟩
  logit x s := N.logit n x.x s
  embed_equiv g i a := by
    ext1
    · rfl
    · funext s
      simp [embed, posEmb, rel, Equiv.symm_apply_eq]
  blank_equiv _ t := t.elim0
  msg_equiv l g x y := by
    funext s a
    simp only [keyOf_smul, SoftState.smul_x, Block.score_rel]
    rfl
  upd_equiv _ _ _ _ := rfl
  logit_equiv _ _ := rfl

private theorem sum_normalise (e : Fin n → Fin n → Fin h → (Fin c → ℝ) × ℝ) (s : Fin n) (a : Fin h) :
    ((∑ j, e j) s a).2⁻¹ • ((∑ j, e j) s a).1 = (∑ j, (e j s a).2)⁻¹ • ∑ j, (e j s a).1 := by
  simp only [Finset.sum_apply, Prod.fst_sum, Prod.snd_sum]

theorem toAttn_state (σ : Perm (Fin n)) (l : ℕ) (i : Fin n) :
    (N.toAttn n).state σ l (.inl i) = (⟨i, N.state n σ l i⟩ : SoftState n c) := by
  induction l generalizing i with
  | zero => rfl
  | succ l ih =>
    have hkey : ∀ j, N.keyOf n ⟨j, N.state n σ l j⟩ = (if N.posKeys then N.posEmb n else N.state n σ l) j := by
      intro j; unfold keyOf; split <;> rfl
    change (N.toAttn n).upd l _ _ = _
    rw [Fintype.sum_sum_type]
    simp only [ih, Finset.univ_eq_empty, Finset.sum_empty, add_zero]
    refine SoftState.ext rfl ?_
    change (N.block l).mlp _ = (N.block l).mlp _
    congr 1
    funext s
    refine congrArg (N.state n σ l i s + ·) (Finset.sum_congr rfl fun a _ => ?_)
    refine (sum_normalise n (fun j => (N.toAttn n).msg l (⟨i, N.state n σ l i⟩ : SoftState n c)
      (⟨j, N.state n σ l j⟩ : SoftState n c)) s a).trans ?_
    simp only [toAttn, hkey, Block.att, Finset.smul_sum, smul_smul, div_eq_inv_mul]

/-- The translation computes the same function. -/
theorem toAttn_computes (L k : ℕ) : (N.toAttn n).Computes L k ↔ N.Computes n L k := by
  unfold AttnNet.Computes Computes
  simp only [toAttn_state]
  rfl

/-- If the keys of the softmax transformer are made from positions, so are those of its translation. -/
theorem toAttn_fixedKeys (hN : N.posKeys = true) : (N.toAttn n).FixedKeys := by
  refine ⟨fun l x u => Sum.elim (fun j => (
      { toFun := fun e a => Real.exp ((N.block l).score a (SoftState.x x) (N.posEmb n j)) • e a
        map_zero' := by funext a; simp
        map_add' := fun e f => by funext a; simp } :
        (Fin h → (Fin c → ℝ) × ℝ) →+ (Fin h → (Fin c → ℝ) × ℝ))) (fun t => t.elim0) u,
    fun l x s a => (((N.block l).V a).mulVec (SoftState.x x s), (1 : ℝ)), ?_, ?_, ?_⟩
  · rintro l g x (j | t)
    · refine AddMonoidHom.ext fun e => ?_
      funext a
      change Real.exp ((N.block l).score a (rel g (SoftState.x x)) (N.posEmb n (g j))) • e a = _
      rw [posEmb_rel, Block.score_rel]
      rfl
    · exact t.elim0
  · intro l g x; rfl
  · rintro l σ t (j | t') s
    · rw [toAttn_state N n σ l j]
      funext a
      change (Real.exp ((N.block l).score a _ (N.keyOf n ⟨j, N.state n σ l j⟩)) • _,
        Real.exp ((N.block l).score a _ (N.keyOf n ⟨j, N.state n σ l j⟩))) =
        Real.exp ((N.block l).score a _ (N.posEmb n j)) • ((_, (1 : ℝ)) : (Fin c → ℝ) × ℝ)
      simp [keyOf, hN]
    · exact t'.elim0

end SoftNet
end PowerDepth
