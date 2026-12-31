import PowerDepth.Model

/-!
# Lower bound

On the `n`-cycle `i ↦ i + 1`, the state of token `i` after `l` layers depends only on a window of names around `i`:
a renaming that fixes the window fixes the state (`Supp`). One layer turns a window `A` into `A - A + A` in general
(width × 3), and into `A + A` when keys are fixed positions (× 2). Names outside the window all get the same logit.
-/

open Equiv Finset

namespace PowerDepth

/-- `x` depends only on the names in `S`. -/
def Supp {n : ℕ} {X : Type} [MulAction (Perm (Fin n)) X] (x : X) (S : Finset (Fin n)) : Prop :=
  ∀ g : Perm (Fin n), (∀ s ∈ S, g s = s) → g • x = x

/-- An injective partial map of names extends to a renaming. -/
lemma exists_perm_extend {n : ℕ} (D : Finset (Fin n)) (f : Fin n → Fin n) (hf : Set.InjOn f D) :
    ∃ g : Perm (Fin n), ∀ s ∈ D, g s = f s := by
  obtain ⟨g, hg⟩ := Finset.exists_equiv_extend_of_card_eq (t := (univ : Finset (Fin n))) (by simp)
    (s := D) (f := f) (by simp) hf
  refine ⟨g.trans (Equiv.subtypeUnivEquiv (by simp)), fun s hs => ?_⟩
  simpa using hg s hs

/-- Counting lemma: if `f j s` depends only on the offset `s - j` when it is in `A`, and is a constant otherwise,
then its sum over `j` is the same for any two names all of whose relevant tokens are in `F`. -/
lemma sum_eq_of_offsets {n : ℕ} [NeZero n] {E : Type*} [AddCommGroup E] (f : Fin n → Fin n → E)
    (A F : Finset (Fin n)) (s s' : Fin n)
    (h1 : ∀ j ∈ F, ∀ j' ∈ F, s - j = s' - j' → s - j ∈ A → f j s = f j' s')
    (h2 : ∀ j ∈ F, ∀ j' ∈ F, s - j ∉ A → s' - j' ∉ A → f j s = f j' s')
    (h3 : ∀ j, s - j ∈ A → j ∈ F) (h3' : ∀ j, s' - j ∈ A → j ∈ F) :
    ∑ j ∈ F, f j s = ∑ j ∈ F, f j s' := by
  have hcard : (F.filter (fun j => s - j ∈ A)).card = (F.filter (fun j => s' - j ∈ A)).card := by
    refine Finset.card_bij (fun j _ => j + (s' - s)) ?_ ?_ ?_
    · intro j hj
      have h : s' - (j + (s' - s)) = s - j := by abel
      simp only [mem_filter] at hj ⊢
      exact ⟨h3' _ (h ▸ hj.2), h ▸ hj.2⟩
    · intro a _ b _ h; exact add_right_cancel h
    · intro j hj
      have h : s - (j - (s' - s)) = s' - j := by abel
      simp only [mem_filter] at hj
      exact ⟨j - (s' - s), by simp only [mem_filter]; exact ⟨h3 _ (h ▸ hj.2), h ▸ hj.2⟩, by abel⟩
  have hcard' : (F.filter (fun j => ¬ s - j ∈ A)).card = (F.filter (fun j => ¬ s' - j ∈ A)).card := by
    have e1 := Finset.card_filter_add_card_filter_not (s := F) (fun j => s - j ∈ A)
    have e2 := Finset.card_filter_add_card_filter_not (s := F) (fun j => s' - j ∈ A)
    omega
  rw [← Finset.sum_filter_add_sum_filter_not F (fun j => s - j ∈ A) (fun j => f j s),
    ← Finset.sum_filter_add_sum_filter_not F (fun j => s' - j ∈ A) (fun j => f j s')]
  congr 1
  · refine Finset.sum_bij (fun j _ => j + (s' - s)) ?_ ?_ ?_ ?_
    · intro j hj
      have h : s' - (j + (s' - s)) = s - j := by abel
      simp only [mem_filter] at hj ⊢
      exact ⟨h3' _ (h ▸ hj.2), h ▸ hj.2⟩
    · intro a _ b _ h; exact add_right_cancel h
    · intro j hj
      have h : s - (j - (s' - s)) = s' - j := by abel
      simp only [mem_filter] at hj
      exact ⟨j - (s' - s), by simp only [mem_filter]; exact ⟨h3 _ (h ▸ hj.2), h ▸ hj.2⟩, by abel⟩
    · intro j hj
      have h : s' - (j + (s' - s)) = s - j := by abel
      simp only [mem_filter] at hj
      exact h1 j hj.1 _ (h3' _ (h ▸ hj.2)) h.symm hj.2
  · let e := Finset.equivOfCardEq hcard'
    refine Finset.sum_bij (fun j hj => (e ⟨j, hj⟩ : Fin n)) ?_ ?_ ?_ ?_
    · intro j hj; exact (e ⟨j, hj⟩).2
    · intro a ha b hb h
      have := e.injective (Subtype.ext h)
      exact congrArg Subtype.val this
    · intro j hj
      exact ⟨e.symm ⟨j, hj⟩, (e.symm ⟨j, hj⟩).2, by simp⟩
    · intro j hj
      have hj' := (e ⟨j, hj⟩).2
      simp only [mem_filter] at hj hj'
      exact h2 j hj.1 _ hj'.1 hj.2 hj'.2

namespace AttnNet
variable {n b : ℕ} (N : AttnNet n b)

/-- Renaming the input renames every state. -/
lemma state_natural (g σ : Perm (Fin n)) (l : ℕ) (t : Fin n ⊕ Fin b) :
    N.state (g * σ * g⁻¹) l (renameTok g t) = g • N.state σ l t := by
  induction l generalizing t with
  | zero =>
    cases t with
    | inl i => simp [state, renameTok, ← N.embed_equiv]
    | inr t => simp [state, renameTok, N.blank_equiv]
  | succ l ih =>
    simp only [state]
    rw [ih, ← N.upd_equiv]
    congr 1
    let e : Fin n ⊕ Fin b ≃ Fin n ⊕ Fin b := Equiv.sumCongr g (Equiv.refl _)
    have he : ∀ w, e w = renameTok g w := by intro w; cases w <;> rfl
    rw [← Equiv.sum_comp e]
    funext s
    simp only [he, ih, N.msg_equiv, rel, Finset.sum_apply]

/-- The `n`-cycle `i ↦ i + 1`. -/
def cyc (n : ℕ) [NeZero n] : Perm (Fin n) := Equiv.addRight 1

variable [NeZero n]

lemma state_shift (l : ℕ) (d j : Fin n) :
    N.state (cyc n) l (.inl (j + d)) = (Equiv.addRight d : Perm (Fin n)) • N.state (cyc n) l (.inl j) := by
  have h := N.state_natural (Equiv.addRight d) (cyc n) l (.inl j)
  have hc : (Equiv.addRight d : Perm (Fin n)) * cyc n * (Equiv.addRight d)⁻¹ = cyc n := by
    ext x; simp only [cyc, Perm.coe_mul, Function.comp_apply, Perm.inv_def, Equiv.addRight_symm, Equiv.coe_addRight]; congr 1; abel
  rw [hc] at h
  simpa [renameTok] using h

lemma state_blank (l : ℕ) (d : Fin n) (t : Fin b) :
    N.state (cyc n) l (.inr t) = (Equiv.addRight d : Perm (Fin n)) • N.state (cyc n) l (.inr t) := by
  have h := N.state_natural (Equiv.addRight d) (cyc n) l (.inr t)
  have hc : (Equiv.addRight d : Perm (Fin n)) * cyc n * (Equiv.addRight d)⁻¹ = cyc n := by
    ext x; simp only [cyc, Perm.coe_mul, Function.comp_apply, Perm.inv_def, Equiv.addRight_symm, Equiv.coe_addRight]; congr 1; abel
  rw [hc] at h
  simpa [renameTok] using h

/-- The window of names `A + i`. -/
def win (A : Finset (Fin n)) (i : Fin n) : Finset (Fin n) := A.map (addRightEmbedding i)

omit [NeZero n] in
lemma msg_transfer (l : ℕ) {x y : N.X} {S T : Finset (Fin n)} (hx : Supp x S) (hy : Supp y T)
    (g ρ : Perm (Fin n)) (hS : ∀ s ∈ S, g s = s) (hT : ∀ s ∈ T, g s = ρ s) (s : Fin n) :
    N.msg l x (ρ • y) (g s) = N.msg l x y s := by
  have h1 : g • y = ρ • y := by
    have : (ρ⁻¹ * g) • y = y := hy _ (fun s hs => by simp [hT s hs])
    calc g • y = ρ • ((ρ⁻¹ * g) • y) := by rw [smul_smul]; simp
      _ = ρ • y := by rw [this]
  have h2 := congrFun (N.msg_equiv l g x y) (g s)
  rw [hx g hS, h1] at h2
  simpa [rel] using h2

omit [NeZero n] in
/-- Outside the names of the two states, a message is constant. -/
lemma msg_const (l : ℕ) {x y : N.X} {S T : Finset (Fin n)} (hx : Supp x S) (hy : Supp y T)
    {s s' : Fin n} (hs : s ∉ S) (hs' : s' ∉ S) (ht : s ∉ T) (ht' : s' ∉ T) :
    N.msg l x y s = N.msg l x y s' := by
  have := N.msg_transfer l hx hy (Equiv.swap s s') 1
    (fun r hr => Equiv.swap_apply_of_ne_of_ne (by rintro rfl; exact hs hr) (by rintro rfl; exact hs' hr))
    (fun r hr => Equiv.swap_apply_of_ne_of_ne (by rintro rfl; exact ht hr) (by rintro rfl; exact ht' hr)) s
  simpa using this.symm


/-- Two far tokens `j`, `j'` whose offsets to `s`, `s'` match send the same entry. -/
lemma msg_far (l : ℕ) {x : N.X} {R A : Finset (Fin n)} (hx : Supp x R)
    (hA : ∀ j, Supp (N.state (cyc n) l (.inl j)) (win A j)) {j j' s s' : Fin n}
    (hj : ∀ a ∈ A, a + j ∉ R) (hj' : ∀ a ∈ A, a + j' ∉ R) (hs : s ∉ R) (hs' : s' ∉ R)
    (hin : s - j ∈ A → s' = s + (j' - j)) (hout : ∀ a ∈ A, a + j ≠ s → a + j' ≠ s') :
    N.msg l x (N.state (cyc n) l (.inl j)) s = N.msg l x (N.state (cyc n) l (.inl j')) s' := by
  classical
  have hwin : ∀ r, r ∈ win A j ↔ ∃ a ∈ A, a + j = r := by intro r; simp [win]
  obtain ⟨g, hg⟩ := exists_perm_extend (R ∪ insert s (win A j))
    (fun r => if r ∈ R then r else if r = s then s' else r + (j' - j)) (by
      have key : ∀ r ∈ R ∪ insert s (win A j), r ∉ R → r ≠ s → ∃ a ∈ A, a + j = r := by
        intro r hr h1 h2
        simp only [mem_union, mem_insert, hwin] at hr
        tauto
      have hsh : ∀ a, a + j + (j' - j) = a + j' := by intro a; abel
      intro r hr r' hr' h
      simp only [mem_coe] at hr hr'
      dsimp only at h
      split_ifs at h with h1 h2 h3 h4 h5 h6 h7
      · exact h
      · exact absurd (h ▸ h1) hs'
      · obtain ⟨a, ha, rfl⟩ := key r' hr' h2 h3
        rw [hsh] at h; exact absurd (h ▸ h1) (hj' a ha)
      · exact absurd (h ▸ h5) hs'
      · rw [h4, h6]
      · obtain ⟨a, ha, rfl⟩ := key r' hr' h5 h6
        rw [hsh] at h; exact absurd h.symm (hout a ha h6)
      · obtain ⟨a, ha, rfl⟩ := key r hr h1 h4
        rw [hsh] at h; exact absurd (h.symm ▸ h7) (hj' a ha)
      · obtain ⟨a, ha, rfl⟩ := key r hr h1 h4
        rw [hsh] at h; exact absurd h (hout a ha h4)
      · exact add_right_cancel h)
  have h1 := N.msg_transfer l hx (hA j) g (Equiv.addRight (j' - j)) (fun r hr => by
      rw [hg r (mem_union_left _ hr), ite_eq_left hr]) (fun r hr => by
      rw [hg r (mem_union_right _ (mem_insert_of_mem hr))]
      obtain ⟨a, ha, rfl⟩ := (hwin r).1 hr
      rw [ite_eq_right (hj a ha)]
      split_ifs with h
      · subst h; simp only [Equiv.coe_addRight]; exact hin (by simpa using ha)
      · rfl) s
  rw [← h1, ← N.state_shift, hg s (mem_union_right _ (mem_insert_self _ _)), ite_eq_right hs, ite_eq_left rfl]
  congr 3; abel

/-- Item tokens: outside `W`, the summed message is constant. -/
lemma sum_msg_eq (l : ℕ) {x : N.X} {R A W : Finset (Fin n)} (hx : Supp x R)
    (hA : ∀ j, Supp (N.state (cyc n) l (.inl j)) (win A j)) (hRW : R ⊆ W)
    (hnear : ∀ j, ∀ a ∈ A, a + j ∈ R → ∀ a' ∈ A, a' + j ∈ W) {s s' : Fin n} (hs : s ∉ W) (hs' : s' ∉ W) :
    ∑ j, N.msg l x (N.state (cyc n) l (.inl j)) s = ∑ j, N.msg l x (N.state (cyc n) l (.inl j)) s' := by
  classical
  have sR : s ∉ R := fun h => hs (hRW h)
  have sR' : s' ∉ R := fun h => hs' (hRW h)
  rw [← Finset.sum_filter_add_sum_filter_not univ (fun j => ∀ a ∈ A, a + j ∉ R),
    ← Finset.sum_filter_add_sum_filter_not univ (fun j => ∀ a ∈ A, a + j ∉ R)
      (fun j => N.msg l x (N.state (cyc n) l (.inl j)) s')]
  congr 1
  · refine sum_eq_of_offsets (fun j s => N.msg l x (N.state (cyc n) l (.inl j)) s) A _ s s' ?_ ?_ ?_ ?_
    · intro j hj j' hj' h hA'
      simp only [mem_filter, mem_univ, true_and] at hj hj'
      have e : s' = s + (j' - j) := by
        have : s' = (s' - j') + j' := by abel
        rw [this, ← h]; abel
      refine N.msg_far l hx hA hj hj' sR sR' (fun _ => e) ?_
      rintro a ha hne h2
      apply hne
      rw [e] at h2
      have : a + j = a + j' - (j' - j) := by abel
      rw [this, h2]; abel
    · intro j hj j' hj' h h'
      simp only [mem_filter, mem_univ, true_and] at hj hj'
      refine N.msg_far l hx hA hj hj' sR sR' (fun h2 => absurd h2 h) ?_
      rintro a ha _ rfl
      exact h' (by simpa using ha)
    · intro j hj
      simp only [mem_filter, mem_univ, true_and]
      intro a ha h
      exact hs (by simpa using hnear j a ha h _ hj)
    · intro j hj
      simp only [mem_filter, mem_univ, true_and]
      intro a ha h
      exact hs' (by simpa using hnear j a ha h _ hj)
  · refine Finset.sum_congr rfl fun j hj => ?_
    simp only [mem_filter, mem_univ, true_and, not_forall, not_not] at hj
    obtain ⟨a, ha, haR⟩ := hj
    refine N.msg_const l hx (hA j) sR sR' ?_ ?_ <;>
    · simp only [win, mem_map, addRightEmbedding_apply, not_exists, not_and]
      rintro a' ha' rfl
      first | exact hs (hnear j a ha haR a' ha') | exact hs' (hnear j a ha haR a' ha')

omit [NeZero n] in
/-- If the summed message is constant outside `W`, the new state depends only on `W`. -/
lemma supp_upd (l : ℕ) {x : N.X} {R W : Finset (Fin n)} (hx : Supp x R) (hRW : R ⊆ W) (y : Fin n → N.E)
    (hy : ∀ s s', s ∉ W → s' ∉ W → y s = y s') : Supp (N.upd l x y) W := by
  intro g hg
  rw [← N.upd_equiv, hx g (fun s hs => hg s (hRW hs))]
  congr 1
  funext s
  have hfix : ∀ r ∈ W, g⁻¹ r = r := fun r hr => by rw [Perm.inv_eq_iff_eq]; exact (hg r hr).symm
  by_cases hs : s ∈ W
  · simp [rel, hfix s hs]
  · refine hy _ _ (fun h => hs ?_) hs
    have := hg _ h
    rw [show g (g⁻¹ s) = s from g.apply_symm_apply s] at this
    rw [this]; exact h

/-- One layer, given that the item messages sum to a constant outside `W`. -/
lemma supp_succ (l : ℕ) (t : Fin n ⊕ Fin b) {R W : Finset (Fin n)}
    (hx : Supp (N.state (cyc n) l t) R) (hRW : R ⊆ W)
    (hb : ∀ u, Supp (N.state (cyc n) l (.inr u)) (∅ : Finset (Fin n)))
    (hsum : ∀ s s', s ∉ W → s' ∉ W →
      ∑ j, N.msg l (N.state (cyc n) l t) (N.state (cyc n) l (.inl j)) s =
      ∑ j, N.msg l (N.state (cyc n) l t) (N.state (cyc n) l (.inl j)) s') :
    Supp (N.state (cyc n) (l + 1) t) W := by
  refine N.supp_upd l hx hRW _ fun s s' hs hs' => ?_
  simp only [Finset.sum_apply, Fintype.sum_sum_type]
  rw [hsum s s' hs hs']
  congr 1
  exact Finset.sum_congr rfl fun u _ =>
    N.msg_const l hx (hb u) (fun h => hs (hRW h)) (fun h => hs' (hRW h)) (by simp) (by simp)

lemma cyc_pow (k : ℕ) : (cyc n ^ k) 0 = k • (1 : Fin n) := by
  induction k with
  | zero => simp
  | succ k ih => rw [pow_succ', Perm.mul_apply, ih]; simp [cyc, succ_nsmul]

/-- The final step: two names outside the window of token `i` get the same logit. -/
lemma not_computes {L k : ℕ} {A : Finset (Fin n)}
    (hA : ∀ j, Supp (N.state (cyc n) L (.inl j)) (win A j))
    (h1 : k • (1 : Fin n) ∉ A) (h2 : (k + 1) • (1 : Fin n) ∉ A) (hne : (1 : Fin n) ≠ 0) : ¬ N.Computes L k := by
  intro h
  have hk : (cyc n ^ k) 0 = k • (1 : Fin n) := cyc_pow k
  have hne' : (k + 1) • (1 : Fin n) ≠ k • (1 : Fin n) := by
    rw [succ_nsmul]; simpa using hne
  have h' := h (cyc n) 0 ((k + 1) • 1) (by rw [hk]; exact hne')
  rw [hk] at h'
  have hw : win A 0 = A := by ext; simp [win]
  have h3 := N.logit_equiv (Equiv.swap (k • 1) ((k + 1) • 1)) (N.state (cyc n) L (.inl 0))
  rw [hA 0 _ (fun r hr => Equiv.swap_apply_of_ne_of_ne (by rintro rfl; exact h1 (hw ▸ hr))
    (by rintro rfl; exact h2 (hw ▸ hr)))] at h3
  have h4 := congrFun h3 (k • 1)
  simp only [rel, Equiv.swap_inv, Equiv.swap_apply_left] at h4
  exact absurd h4 (ne_of_gt h')

lemma supp_embed (i : Fin n) : Supp (N.state (cyc n) 0 (.inl i)) (win {0, 1} i) := by
  intro g hg
  have h0 : g i = i := hg i (by simp [win])
  have h1 : g (cyc n i) = cyc n i := hg _ (by simp [win, cyc, add_comm])
  simp only [state]
  rw [← N.embed_equiv, h0, h1]

lemma supp_blank0 (u : Fin b) : Supp (N.state (cyc n) 0 (.inr u)) (∅ : Finset (Fin n)) := fun g _ => N.blank_equiv g u

/-- Names `σ^t(i)` for `lo ≤ t ≤ hi`, as offsets. -/
def ival (n : ℕ) [NeZero n] (lo hi : ℤ) : Finset (Fin n) := (Icc lo hi).image (fun t : ℤ => t • (1 : Fin n))

lemma mem_ival {lo hi : ℤ} {x : Fin n} : x ∈ ival n lo hi ↔ ∃ t : ℤ, lo ≤ t ∧ t ≤ hi ∧ t • (1 : Fin n) = x := by
  simp [ival, and_assoc]

/-- `(3^l - 1) / 2`. -/
def back : ℕ → ℤ
  | 0 => 0
  | l + 1 => 3 * back l + 1

lemma back_nonneg (l : ℕ) : 0 ≤ back l := by
  induction l with
  | zero => simp [back]
  | succ l ih => simp only [back]; omega

lemma two_back (l : ℕ) : 2 * back l + 1 = 3 ^ l := by
  induction l with
  | zero => simp [back]
  | succ l ih => simp only [back, pow_succ]; omega

/-- After `l` layers token `i` depends only on `σ^t(i)` with `-(3^l-1)/2 ≤ t ≤ (3^l+1)/2`; blanks on nothing. -/
theorem supp_state (l : ℕ) :
    (∀ i, Supp (N.state (cyc n) l (.inl i)) (win (ival n (-back l) (back l + 1)) i)) ∧
    (∀ u, Supp (N.state (cyc n) l (.inr u)) (∅ : Finset (Fin n))) := by
  induction l with
  | zero =>
    refine ⟨fun i => ?_, N.supp_blank0⟩
    have : ival n (-back 0) (back 0 + 1) = {0, 1} := by
      ext x; simp only [mem_ival, back, mem_insert, mem_singleton]
      constructor
      · rintro ⟨t, h1, h2, rfl⟩
        have : t = 0 ∨ t = 1 := by omega
        rcases this with rfl | rfl <;> simp
      · rintro (rfl | rfl)
        · exact ⟨0, by simp⟩
        · exact ⟨1, by simp⟩
    rw [this]; exact N.supp_embed i
  | succ l ih =>
    have hb := back_nonneg l
    constructor
    · intro i
      have hsub : win (ival n (-back l) (back l + 1)) i ⊆ win (ival n (-back (l+1)) (back (l+1) + 1)) i := by
        refine Finset.map_subset_map.2 fun x hx => ?_
        obtain ⟨t, h1, h2, rfl⟩ := mem_ival.1 hx
        exact mem_ival.2 ⟨t, by simp only [back]; omega, by simp only [back]; omega, rfl⟩
      refine N.supp_succ l _ (ih.1 i) hsub ih.2 fun s s' hs hs' =>
        N.sum_msg_eq l (ih.1 i) ih.1 hsub ?_ hs hs'
      intro j a ha haR a' ha'
      simp only [win, mem_map, addRightEmbedding_apply] at haR ⊢
      obtain ⟨c, hc, hce⟩ := haR
      obtain ⟨t, h1, h2, rfl⟩ := mem_ival.1 ha
      obtain ⟨t', h1', h2', rfl⟩ := mem_ival.1 ha'
      obtain ⟨r, h3, h4, rfl⟩ := mem_ival.1 hc
      refine ⟨(r - t + t') • 1, mem_ival.2 ⟨_, by simp only [back]; omega, by simp only [back]; omega, rfl⟩, ?_⟩
      have : j = r • 1 + i - t • 1 := by rw [hce]; abel
      rw [this, add_zsmul, sub_zsmul]; abel
    · intro u
      exact N.supp_succ l _ (ih.2 u) subset_rfl ih.2 fun s s' hs hs' =>
        N.sum_msg_eq l (ih.2 u) ih.1 subset_rfl (by simp) hs hs'

lemma zsmul_one_eq {s t : ℤ} (h : s • (1 : Fin n) = t • (1 : Fin n)) : (n : ℤ) ∣ s - t := by
  have h' : (s - t) • (1 : Fin n) = 0 := by rw [sub_zsmul, h]; abel
  rw [← addOrderOf_dvd_iff_zsmul_eq_zero] at h'
  have : addOrderOf (1 : Fin n) = n := by
    obtain ⟨m, rfl⟩ := Nat.exists_eq_succ_of_ne_zero (NeZero.ne n)
    exact ZMod.addOrderOf_one (m + 1)
  rwa [this] at h'

lemma not_mem_ival {lo hi : ℤ} {k : ℕ} (h1 : hi < k) (h2 : k < lo + n) : k • (1 : Fin n) ∉ ival n lo hi := by
  rw [mem_ival]
  rintro ⟨t, h3, h4, h5⟩
  have h6 : (n : ℤ) ∣ (k : ℤ) - t := zsmul_one_eq (by rw [h5, natCast_zsmul])
  have := Int.le_of_dvd (by omega) h6
  omega

/-! ### Fixed position keys: windows only double -/

/-- With fixed keys, token `i` depends only on `σ^t(i)` with `0 ≤ t ≤ 2^l` after `l` layers. -/
lemma supp_state_fixed (hN : N.FixedKeys) (l : ℕ) :
    (∀ i, Supp (N.state (cyc n) l (.inl i)) (win (ival n 0 (2 ^ l)) i)) ∧
    (∀ u, Supp (N.state (cyc n) l (.inr u)) (∅ : Finset (Fin n))) := by
  classical
  obtain ⟨w, v, hw, hv, hm⟩ := hN
  induction l with
  | zero =>
    refine ⟨fun i => ?_, N.supp_blank0⟩
    have : ival n 0 (2 ^ 0) = {0, 1} := by
      ext x; simp only [mem_ival, pow_zero, mem_insert, mem_singleton]
      constructor
      · rintro ⟨t, h1, h2, rfl⟩
        have : t = 0 ∨ t = 1 := by omega
        rcases this with rfl | rfl <;> simp
      · rintro (rfl | rfl)
        · exact ⟨0, by simp⟩
        · exact ⟨1, by simp⟩
    rw [this]; exact N.supp_embed i
  | succ l ih =>
    have hp : (0 : ℤ) < 2 ^ l := by positivity
    have hp' : (2 : ℤ) ^ (l + 1) = 2 * 2 ^ l := by ring
    set A := ival n 0 (2 ^ l) with hAdef
    have hA0 : ∀ i, i ∈ win A i := fun i => by
      simp only [win, mem_map, addRightEmbedding_apply]
      exact ⟨0, mem_ival.2 ⟨0, le_refl _, hp.le, by simp⟩, by simp⟩
    -- a value vector is constant outside the sender's window, and moves with the sender
    have vconst : ∀ j s s', s ∉ win A j → s' ∉ win A j →
        v l (N.state (cyc n) l (.inl j)) s = v l (N.state (cyc n) l (.inl j)) s' := by
      intro j s s' hs hs'
      have h := hv l (Equiv.swap s s') (N.state (cyc n) l (.inl j))
      rw [ih.1 j _ (fun r hr => Equiv.swap_apply_of_ne_of_ne (by rintro rfl; exact hs hr)
        (by rintro rfl; exact hs' hr))] at h
      simpa [rel, Equiv.swap_inv] using congrFun h s
    have vmove : ∀ j d s, v l (N.state (cyc n) l (.inl (j + d))) (s + d) =
        v l (N.state (cyc n) l (.inl j)) s := by
      intro j d s
      rw [N.state_shift, hv]
      simp [rel, Perm.inv_def]
    -- the summed item messages are constant outside `W`
    have hsum : ∀ (t : Fin n ⊕ Fin b) (R W : Finset (Fin n)), Supp (N.state (cyc n) l t) R → R ⊆ W →
        (∀ j ∈ R, win A j ⊆ W) → ∀ s s', s ∉ W → s' ∉ W →
        ∑ j, N.msg l (N.state (cyc n) l t) (N.state (cyc n) l (.inl j)) s =
        ∑ j, N.msg l (N.state (cyc n) l t) (N.state (cyc n) l (.inl j)) s' := by
      intro t R W hx _ hnear s s' hs hs'
      simp only [hm]
      rw [← Finset.sum_filter_add_sum_filter_not univ (fun j => j ∉ R),
        ← Finset.sum_filter_add_sum_filter_not univ (fun j => j ∉ R)
          (fun j => w l (N.state (cyc n) l t) (.inl j) (v l (N.state (cyc n) l (.inl j)) s'))]
      congr 1
      · have wconst : ∀ j j', j ∉ R → j' ∉ R →
            w l (N.state (cyc n) l t) (.inl j) = w l (N.state (cyc n) l t) (.inl j') := by
          intro j j' hj hj'
          have h := hw l (Equiv.swap j j') (N.state (cyc n) l t) (.inl j)
          rw [hx _ (fun r hr => Equiv.swap_apply_of_ne_of_ne (by rintro rfl; exact hj hr)
            (by rintro rfl; exact hj' hr))] at h
          simpa [renameTok] using h.symm
        rcases (univ.filter (fun j => j ∉ R)).eq_empty_or_nonempty with he | ⟨j₀, hj₀⟩
        · simp [he]
        · have hj₀' : j₀ ∉ R := by simpa using hj₀
          have pull : ∀ r, ∑ j ∈ univ.filter (fun j => j ∉ R),
              w l (N.state (cyc n) l t) (.inl j) (v l (N.state (cyc n) l (.inl j)) r) =
              w l (N.state (cyc n) l t) (.inl j₀)
                (∑ j ∈ univ.filter (fun j => j ∉ R), v l (N.state (cyc n) l (.inl j)) r) := by
            intro r
            rw [map_sum]
            exact Finset.sum_congr rfl fun j hj => by rw [wconst j j₀ (by simpa using hj) hj₀']
          rw [pull, pull]
          congr 1
          refine sum_eq_of_offsets (fun j s => v l (N.state (cyc n) l (.inl j)) s) A _ s s' ?_ ?_ ?_ ?_
          · intro j _ j' _ h _
            have e1 : j' = j + (j' - j) := by abel
            have e2 : s' = s + (j' - j) := by
              have : s' = (s' - j') + j' := by abel
              rw [this, ← h]; abel
            rw [e2]
            conv_rhs => rw [e1]
            have := vmove j (j' - j) s
            rw [← this]; congr 2; abel
          · intro j _ j' _ h h'
            have e1 : j' = j + (j' - j) := by abel
            have e2 : s' = (s' - (j' - j)) + (j' - j) := by abel
            have h3 := vmove j (j' - j) (s' - (j' - j))
            rw [← e1, ← e2] at h3
            rw [h3]
            refine vconst j _ _ ?_ ?_
            · simp only [win, mem_map, addRightEmbedding_apply, not_exists, not_and]
              rintro a ha rfl; exact h (by simpa using ha)
            · simp only [win, mem_map, addRightEmbedding_apply, not_exists, not_and]
              rintro a ha h4
              apply h'
              have : s' - j' = a := by
                have : a = a + j - j := by abel
                rw [this, h4]; abel
              rw [this]; exact ha
          · intro j hj
            simp only [mem_filter, mem_univ, true_and]
            intro h; apply hs; apply hnear j h
            simp only [win, mem_map, addRightEmbedding_apply]
            exact ⟨_, hj, by abel⟩
          · intro j hj
            simp only [mem_filter, mem_univ, true_and]
            intro h; apply hs'; apply hnear j h
            simp only [win, mem_map, addRightEmbedding_apply]
            exact ⟨_, hj, by abel⟩
      · refine Finset.sum_congr rfl fun j hj => ?_
        simp only [mem_filter, mem_univ, true_and, not_not] at hj
        rw [vconst j s s' (fun h => hs (hnear j hj h)) (fun h => hs' (hnear j hj h))]
    constructor
    · intro i
      have hsub : win A i ⊆ win (ival n 0 (2 ^ (l+1))) i := by
        refine Finset.map_subset_map.2 fun x hx => ?_
        obtain ⟨t, h1, h2, rfl⟩ := mem_ival.1 hx
        exact mem_ival.2 ⟨t, h1, by omega, rfl⟩
      refine N.supp_succ l _ (ih.1 i) hsub ih.2 (hsum _ _ _ (ih.1 i) hsub ?_)
      intro j hj r hr
      simp only [win, mem_map, addRightEmbedding_apply] at hj hr ⊢
      obtain ⟨a, ha, rfl⟩ := hj
      obtain ⟨a', ha', rfl⟩ := hr
      obtain ⟨t, h1, h2, rfl⟩ := mem_ival.1 ha
      obtain ⟨t', h1', h2', rfl⟩ := mem_ival.1 ha'
      exact ⟨(t' + t) • 1, mem_ival.2 ⟨_, by omega, by omega, rfl⟩, by rw [add_zsmul]; abel⟩
    · intro u
      exact N.supp_succ l _ (ih.2 u) subset_rfl ih.2 (hsum _ _ _ (ih.2 u) subset_rfl (by simp))

end AttnNet

/-- **Lower bound, tripling law.** If `L` layers compute `σ^k` on `n ≥ 2k` items then `2k - 1 ≤ 3^L`. -/
theorem tripling_lower {n b k L : ℕ} (hk : 1 ≤ k) (hn : 2 * k ≤ n) (N : AttnNet n b) (h : N.Computes L k) :
    2 * k - 1 ≤ 3 ^ L := by
  by_contra hlt
  have : NeZero n := ⟨by omega⟩
  have hb := AttnNet.two_back L
  have hlt' : (3 : ℤ) ^ L < 2 * k - 1 := by
    have : 3 ^ L < 2 * k - 1 := by omega
    zify [show 1 ≤ 2 * k by omega] at this; exact this
  refine N.not_computes (N.supp_state L).1 (AttnNet.not_mem_ival (by omega) (by omega))
    (AttnNet.not_mem_ival (by push_cast; omega) (by push_cast; omega)) ?_ h
  intro h0
  have := AttnNet.zsmul_one_eq (n := n) (s := 1) (t := 0) (by simpa using h0)
  have := Int.le_of_dvd (by omega) this
  omega

/-- **Lower bound, doubling law.** With fixed position keys, `L` layers compute `σ^k` on `n ≥ k + 2` items only if
`k ≤ 2^L`. -/
theorem doubling_lower {n b k L : ℕ} (hn : k + 2 ≤ n) (N : AttnNet n b) (hN : N.FixedKeys)
    (h : N.Computes L k) : k ≤ 2 ^ L := by
  by_contra hlt
  have : NeZero n := ⟨by omega⟩
  have hlt' : (2 : ℤ) ^ L < k := by exact_mod_cast not_le.1 hlt
  refine N.not_computes (N.supp_state_fixed hN L).1 (AttnNet.not_mem_ival (by omega) (by omega))
    (AttnNet.not_mem_ival (by push_cast; omega) (by push_cast; omega)) ?_ h
  intro h0
  have := AttnNet.zsmul_one_eq (n := n) (s := 1) (t := 0) (by simpa using h0)
  have := Int.le_of_dvd (by omega) this
  omega

end PowerDepth
