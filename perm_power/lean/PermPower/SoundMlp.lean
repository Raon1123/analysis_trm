import PermPower.SoundForm

/-! # Soundness, part 2: one output coordinate of the MLP -/

namespace PermPower

variable {U : ℤ} {s : List ℤ} {ν : ℕ → ℝ}

/-- `X` lies in `[lo, hi]` plus the linear form `acc`, up to `err`. -/
def Inv (ν : ℕ → ℝ) (X : ℝ) (lo hi : ℤ) (acc : SV) (err : ℕ) : Prop :=
  lo - err ≤ X - ev acc ν ∧ X - ev acc ν ≤ hi + err

/-- The unit's recorded data describe its input `x`. -/
def Good (s : List ℤ) (ν : ℕ → ℝ) (u : Un × ℝ) : Prop :=
  |u.2 - evD u.1.dirs s - ev u.1.rest ν| ≤ u.1.h ∧ u.1.hw = u.1.h + l1 u.1.rest

/-- Sum of the units' outputs. -/
noncomputable def outs (U : ℤ) (l : List (Un × ℝ)) : ℝ :=
  (l.map fun u => (u.1.w : ℝ) * (Lam * clampU U u.2)).sum

theorem mul_between {w mn mx y : ℝ} (h1 : mn ≤ y) (h2 : y ≤ mx) :
    min (w * mn) (w * mx) ≤ w * y ∧ w * y ≤ max (w * mn) (w * mx) := by
  rcases le_total 0 w with h | h
  · exact ⟨(min_le_left _ _).trans (mul_le_mul_of_nonneg_left h1 h),
      (mul_le_mul_of_nonneg_left h2 h).trans (le_max_right _ _)⟩
  · exact ⟨(min_le_right _ _).trans (mul_le_mul_of_nonpos_left h2 h),
      (mul_le_mul_of_nonpos_left h1 h).trans (le_max_left _ _)⟩

theorem patGo_spec (hU : 0 < U) (hν : ∀ v, |ν v| ≤ 1) (k : ℤ → ℤ → SV → ℕ → Bool)
    (l : List (Un × ℝ)) (hl : ∀ u ∈ l, Good s ν u) {X : ℝ} {lo hi : ℤ} {acc : SV} {err : ℕ}
    (hX : Inv ν X lo hi acc err) (h : patGo U s k (l.map Prod.fst) lo hi acc err = true) :
    ∃ lo' hi' acc' err', k lo' hi' acc' err' = true ∧ Inv ν (X + outs U l) lo' hi' acc' err' := by
  induction l generalizing X lo hi acc err with
  | nil => exact ⟨lo, hi, acc, err, h, by simpa [outs] using hX⟩
  | cons u l ih =>
    have hl' : ∀ u ∈ l, Good s ν u := fun v hv => hl v (List.mem_cons_of_mem _ hv)
    obtain ⟨g1, g2⟩ := hl u (List.mem_cons_self ..)
    obtain ⟨lam, mn, mx, e, hb⟩ := unitVal_spec (b := base s u.1.dirs) (hw := (u.1.hw : ℤ)) hU
      (Int.natCast_nonneg _) (fun lam mn mx =>
      let x := Int.mul u.1.w mn
      let y := Int.mul u.1.w mx
      bif isZero lam then
        patGo U s k (l.map Prod.fst) (Int.add lo (imin x y)) (Int.add hi (imax x y)) acc err
      else
        let wl := Int.mul u.1.w lam
        let z := Int.mul wl (base s u.1.dirs)
        patGo U s k (l.map Prod.fst) (Int.add lo (Int.add z (imin x y)))
          (Int.add hi (Int.add z (imax x y)))
          (add (smul wl u.1.rest) acc) (Nat.add err (Nat.mul wl.natAbs u.1.h)))
    have h0 : patGo U s k ((u :: l).map Prod.fst) lo hi acc err = _ := e
    rw [h0] at h
    have hr := abs_ev_le u.1.rest hν
    have hx : |u.2 - (base s u.1.dirs : ℤ)| ≤ ((u.1.hw : ℤ) : ℝ) := by
      rw [base_eq, g2]; push_cast
      calc _ = |(u.2 - evD u.1.dirs s - ev u.1.rest ν) + ev u.1.rest ν| := by congr 1; ring
        _ ≤ _ := (abs_add_le _ _).trans (add_le_add g1 hr)
    obtain ⟨b1, b2⟩ := hb _ hx
    have m := mul_between (w := (u.1.w : ℝ)) (mn := mn) (mx := mx)
      (y := Lam * clampU U u.2 - lam * u.2) (by linarith) (by linarith)
    obtain ⟨i1, i2⟩ := hX
    have ho : outs U (u :: l) = u.1.w * (Lam * clampU U u.2) + outs U l := by simp [outs]
    rw [ho, ← add_assoc]
    simp only [] at h
    by_cases hz : lam = 0
    · rw [isZero_iff.mpr hz, Bool.cond_true] at h
      refine ih hl' ⟨?_, ?_⟩ h
      · show (((lo + imin (u.1.w * mn) (u.1.w * mx) : ℤ)) : ℝ) - _ ≤ _
        rw [imin_eq]; push_cast
        rw [hz, Int.cast_zero] at m
        have := m.1; ring_nf at this ⊢; linarith
      · show _ ≤ (((hi + imax (u.1.w * mn) (u.1.w * mx) : ℤ)) : ℝ) + _
        rw [imax_eq]; push_cast
        rw [hz, Int.cast_zero] at m
        have := m.2; ring_nf at this ⊢; linarith
    · rw [show isZero lam = false by rw [← Bool.not_eq_true, isZero_iff]; exact hz,
        Bool.cond_false] at h
      have key : |(u.1.w : ℝ) * lam * (u.2 - evD u.1.dirs s - ev u.1.rest ν)|
          ≤ |(u.1.w : ℝ) * lam| * u.1.h := by
        rw [abs_mul]; exact mul_le_mul_of_nonneg_left g1 (abs_nonneg _)
      obtain ⟨k1, k2⟩ := abs_le.mp key
      have e1 : ev (add (smul (Int.mul u.1.w lam) u.1.rest) acc) ν
          = u.1.w * lam * ev u.1.rest ν + ev acc ν := by
        rw [ev_add, ev_smul]; show ((u.1.w * lam : ℤ) : ℝ) * _ + _ = _; push_cast; ring
      have e2 : ((Nat.add err (Nat.mul (Int.mul u.1.w lam).natAbs u.1.h) : ℕ) : ℝ)
          = err + |(u.1.w : ℝ) * lam| * u.1.h := by
        show ((err + (u.1.w * lam).natAbs * u.1.h : ℕ) : ℝ) = _
        push_cast; rw [natAbs_cast']; push_cast; ring
      refine ih hl' ⟨?_, ?_⟩ h
      · rw [e1, e2]
        show (((lo + (u.1.w * lam * base s u.1.dirs + imin (u.1.w * mn) (u.1.w * mx)) : ℤ)) : ℝ) - _ ≤ _
        rw [imin_eq]; push_cast; rw [base_eq]
        have := m.1; ring_nf at this k1 k2 i1 i2 ⊢; linarith
      · rw [e1, e2]
        show _ ≤ (((hi + (u.1.w * lam * base s u.1.dirs + imax (u.1.w * mn) (u.1.w * mx)) : ℤ)) : ℝ) + _
        rw [imax_eq]; push_cast; rw [base_eq]
        have := m.2; ring_nf at this k1 k2 i1 i2 ⊢; linarith

theorem head_tail (l : SV) (h0 : ν 0 = 1) : ev l ν = headIs0 l + ev (tail0 l) ν := by
  cases l with
  | nil => simp [headIs0, tail0]
  | cons p r =>
    show _ = ((bif Nat.beq p.1 0 then p.2 else 0 : ℤ) : ℝ) + ev (bif Nat.beq p.1 0 then r else p :: r) ν
    rw [Bool.cond_eq_ite, Bool.cond_eq_ite]
    simp only [Nat.beq_eq]
    split
    · rename_i h; rw [ev_cons, h, h0, mul_one]
    · rw [ev_cons]; simp

theorem clampU_mono {U x y : ℝ} (h : x ≤ y) : clampU U x ≤ clampU U y :=
  max_le_max le_rfl (min_le_min le_rfl h)

theorem cast_clamp (U x : ℤ) : ((imax (imin x U) (-U) : ℤ) : ℝ) = clampU U x := by
  rw [imin_eq, imax_eq]; unfold clampU; push_cast; rw [max_comm, min_comm]

theorem prep_spec (hν : ∀ v, |ν v| ≤ 1) (h0 : ν 0 = 1) (tau : ℕ)
    (asg : List (ℕ × ℕ)) (hasg : ∀ u ∈ asg, ν u.1 = (sel s u.2 : ℤ)) (P : Tab) (pre : ℕ → ℝ)
    (k : List Un → ℤ → ℤ → SV → ℕ → Bool) (row : Row)
    (hpre : ∀ p ∈ row, |pre p.1 - ev (P.at p.1).1 ν| ≤ (P.at p.1).2)
    (l : List (Un × ℝ)) (hl : ∀ u ∈ l, Good s ν u) {X : ℝ} {lo hi : ℤ} {acc : SV} {err : ℕ}
    (hX : Inv ν X lo hi acc err)
    (h : prep U tau asg P k row (l.map Prod.fst) lo hi acc err = true) :
    ∃ (l' : List (Un × ℝ)) (X' : ℝ) (lo' hi' : ℤ) (acc' : SV) (err' : ℕ),
      k (l'.map Prod.fst) lo' hi' acc' err' = true ∧ (∀ u ∈ l', Good s ν u) ∧
      Inv ν X' lo' hi' acc' err' ∧
      X' + outs U l' = X + outs U l + (row.map fun p => (p.2 : ℝ) * (Lam * clampU U (pre p.1))).sum := by
  induction row generalizing l X lo hi acc err with
  | nil => exact ⟨l, X, lo, hi, acc, err, h, hl, hX, by simp⟩
  | cons p row ih =>
    obtain ⟨m, v⟩ := p
    have hpre' : ∀ p ∈ row, |pre p.1 - ev (P.at p.1).1 ν| ≤ (P.at p.1).2 :=
      fun q hq => hpre q (List.mem_cons_of_mem _ hq)
    have hm := hpre (m, v) (List.mem_cons_self ..)
    simp only at hm
    unfold prep at h
    simp only [Bool.cond_eq_ite] at h
    have ht := head_tail (P.at m).1 h0
    have hb := abs_ev_le (tail0 (P.at m).1) hν
    set b := headIs0 (P.at m).1 with hbdef
    set hw := Nat.add (P.at m).2 (l1 (tail0 (P.at m).1)) with hhw
    have hhw' : (hw : ℝ) = (P.at m).2 + l1 (tail0 (P.at m).1) := by
      rw [hhw]; exact Nat.cast_add _ _
    have hx : |pre m - b| ≤ hw := by
      rw [hhw']
      calc _ = |(pre m - ev (P.at m).1 ν) + ev (tail0 (P.at m).1) ν| := by rw [ht]; congr 1; ring
        _ ≤ _ := (abs_add_le _ _).trans (add_le_add hm hb)
    obtain ⟨x1, x2⟩ := abs_le.mp hx
    obtain ⟨i1, i2⟩ := hX
    rw [List.map_cons, List.sum_cons]
    split at h <;> rename_i hc
    · -- a unit that hardly moves
      have c1 : clampU U ((b - hw : ℤ) : ℝ) ≤ clampU U (pre m) := clampU_mono (by push_cast; linarith)
      have c2 : clampU U (pre m) ≤ clampU U ((b + hw : ℤ) : ℝ) := clampU_mono (by push_cast; linarith)
      rw [← cast_clamp] at c1 c2
      have hL : (0 : ℝ) ≤ (Lam : ℕ) := Nat.cast_nonneg _
      have mm := mul_between (w := (v : ℝ)) (mul_le_mul_of_nonneg_left c1 hL)
        (mul_le_mul_of_nonneg_left c2 hL)
      have hI : Inv ν (X + v * (Lam * clampU U (pre m))) (Int.add lo (imin (Int.mul v (Int.mul Lam
          (imax (imin (b - hw) U) (-U)))) (Int.mul v (Int.mul Lam (imax (imin (b + hw) U) (-U))))))
          (Int.add hi (imax (Int.mul v (Int.mul Lam (imax (imin (b - hw) U) (-U))))
          (Int.mul v (Int.mul Lam (imax (imin (b + hw) U) (-U)))))) acc err := by
        constructor
        · show (((lo + imin (v * (Lam * _)) (v * (Lam * _)) : ℤ)) : ℝ) - _ ≤ _
          rw [imin_eq]
          have := mm.1; push_cast at this ⊢; linarith
        · show _ ≤ (((hi + imax (v * (Lam * _)) (v * (Lam * _)) : ℤ)) : ℝ) + _
          rw [imax_eq]
          have := mm.2; push_cast at this ⊢; linarith
      obtain ⟨l', X', lo', hi', acc', err', a1, a2, a3, a4⟩ := ih hpre' l hl hI h
      exact ⟨l', X', lo', hi', acc', err', a1, a2, a3, by rw [a4]; ring⟩
    · split at h <;> rename_i hc2
      · -- always linear
        rw [Bool.and_eq_true, ile_iff, ile_iff] at hc2
        have d1 : -(U : ℝ) ≤ b - hw := by exact_mod_cast hc2.1
        have d2 : (b : ℝ) + hw ≤ U := by exact_mod_cast hc2.2
        have hcl : clampU U (pre m) = pre m := by
          unfold clampU; rw [min_eq_right (by linarith), max_eq_right (by linarith)]
        have key : |(v : ℝ) * Lam * (pre m - ev (P.at m).1 ν)| ≤ |(v : ℝ) * Lam| * (P.at m).2 := by
          rw [abs_mul]; exact mul_le_mul_of_nonneg_left hm (abs_nonneg _)
        obtain ⟨k1, k2⟩ := abs_le.mp key
        have e1 : ev (add (smul (Int.mul v Lam) (P.at m).1) acc) ν
            = v * Lam * ev (P.at m).1 ν + ev acc ν := by
          rw [ev_add, ev_smul]; show ((v * Lam : ℤ) : ℝ) * _ + _ = _; push_cast; ring
        have e2 : ((Nat.add err (Nat.mul (Int.mul v Lam).natAbs (P.at m).2) : ℕ) : ℝ)
            = err + |(v : ℝ) * Lam| * (P.at m).2 := by
          show ((err + (v * Lam).natAbs * (P.at m).2 : ℕ) : ℝ) = _
          push_cast; rw [natAbs_cast']; push_cast; ring
        have hI : Inv ν (X + v * (Lam * clampU U (pre m))) lo hi
            (add (smul (Int.mul v Lam) (P.at m).1) acc)
            (Nat.add err (Nat.mul (Int.mul v Lam).natAbs (P.at m).2)) := by
          rw [hcl]
          constructor
          · rw [e1, e2]; ring_nf at k1 k2 i1 i2 ⊢; linarith
          · rw [e1, e2]; ring_nf at k1 k2 i1 i2 ⊢; linarith
        obtain ⟨l', X', lo', hi', acc', err', a1, a2, a3, a4⟩ := ih hpre' l hl hI h
        exact ⟨l', X', lo', hi', acc', err', a1, a2, a3, by rw [a4]; ring⟩
      · -- depends on the signs
        have hG : ∀ u ∈ (mkUn asg v (P.at m), pre m) :: l, Good s ν u := by
          intro u hu
          rcases List.mem_cons.mp hu with rfl | hu
          · refine ⟨?_, rfl⟩
            show |pre m - evD (dirsOf (P.at m).1 asg) s - ev (restOf (P.at m).1 asg) ν| ≤ (P.at m).2
            rw [sub_sub, ← dirs_rest _ _ _ _ hasg]; exact hm
          · exact hl u hu
        obtain ⟨l', X', lo', hi', acc', err', a1, a2, a3, a4⟩ := ih hpre' _ hG ⟨i1, i2⟩ h
        refine ⟨l', X', lo', hi', acc', err', a1, a2, a3, ?_⟩
        rw [a4]
        have : outs U ((mkUn asg v (P.at m), pre m) :: l)
            = v * (Lam * clampU U (pre m)) + outs U l := by simp [outs, mkUn]
        rw [this]; ring

/-! ### Enumerated signs and targets -/

theorem pos_mem {v q : ℕ} {act : List ℕ} {i : ℕ} (h : pos v act i = some q) :
    (v, q) ∈ actAsg act i := by
  induction act generalizing i with
  | nil => simp [pos] at h
  | cons u us ih =>
    unfold pos at h
    rw [Bool.cond_eq_ite] at h
    simp only [Nat.beq_eq] at h
    unfold actAsg
    split at h
    · rename_i e; subst e; cases h; exact List.mem_cons_self ..
    · exact List.mem_cons_of_mem _ (ih h)

/-- The sign of a literal. -/
noncomputable def sg (ν : ℕ → ℝ) (v : ℕ) : ℤ := by classical exact if ν v = 1 then 1 else -1

theorem sg_eq {v : ℕ} (h : ν v = 1 ∨ ν v = -1) : ν v = (sg ν v : ℤ) := by
  unfold sg
  rcases h with h | h
  · rw [ite_eq_left h, h]; simp
  · rw [ite_eq_right (by rw [h]; norm_num), h]; simp

theorem sel_actAsg (act : List ℕ) (pre : List ℤ) :
    ∀ u ∈ actAsg act pre.length, sel (pre ++ act.map (sg ν)) u.2 = sg ν u.1 := by
  induction act generalizing pre with
  | nil => intro u hu; simp [actAsg] at hu
  | cons v vs ih =>
    intro u hu
    unfold actAsg at hu
    rcases List.mem_cons.mp hu with rfl | hu
    · simp [sel]
    · have := ih (pre ++ [sg ν v]) u (by simpa using hu)
      simpa using this

/-- How the literals after a loop (`ν'`) follow from those before (`ν`). -/
structure Next (K : ℕ) (ν ν' : ℕ → ℝ) : Prop where
  one : ν' 0 = 1
  top : ∀ v, v ≠ 0 → v % 16 = 0 → v / 16 = K → ν' v = -1
  bit : ∀ v, v ≠ 0 → v % 16 = 0 → v / 16 ≠ K → ν' v = ν (v + 16)
  x : ∀ v, v % 16 = 1 → ν' v = ν v
  p : ∀ v, v % 16 = 2 → ν' v = ν (v + 2)
  r : ∀ v, v % 16 = 3 → (ν 16 = 1 → ν' v = ν (v + 2)) ∧ (ν 16 ≠ 1 → ν' v = ν v)

theorem tgtTerms_spec {K : ℕ} {act : List ℕ} {ν' : ℕ → ℝ} (hn : Next K ν ν')
    (h0 : sel s 0 = 1) (hact : ∀ u ∈ actAsg act 1, ν u.1 = (sel s u.2 : ℤ))
    (h16 : ∀ q, pos 16 act 1 = some q → sel s q = 1 ∨ sel s q = -1)
    (l : SV) {ts : List (ℤ × ℕ × ℕ × ℕ)} (h : tgtTerms K act l = some ts) :
    (∀ p ∈ l, p.1 % 16 ≤ 3) ∧ (tgtVal s ts : ℝ) = ev l ν' := by
  induction l generalizing ts with
  | nil => cases h; simp [tgtVal]
  | cons p l ih =>
    obtain ⟨v, a⟩ := p
    unfold tgtTerms at h
    split at h
    · cases h
    rename_i ts' hts
    obtain ⟨ih1, ih2⟩ := ih hts
    have fin : ∀ (q0 q1 q2 : ℕ) (b : ℤ), v % 16 ≤ 3 → ts = (b, q0, q1, q2) :: ts' →
        (b : ℝ) * ((if 1 ≤ sel s q0 then sel s q1 else sel s q2 : ℤ) : ℝ) = a * ν' v →
        (∀ p ∈ (v, a) :: l, p.1 % 16 ≤ 3) ∧ (tgtVal s ts : ℝ) = ev ((v, a) :: l) ν' := by
      intro q0 q1 q2 b hv e he
      refine ⟨fun p hp => ?_, ?_⟩
      · rcases List.mem_cons.mp hp with rfl | hp
        · exact hv
        · exact ih1 p hp
      · subst e
        show ((b * (bif ile 1 (sel s q0) then sel s q1 else sel s q2) + tgtVal s ts' : ℤ) : ℝ) = _
        rw [Bool.cond_eq_ite]
        simp only [ile_iff]
        rw [Int.cast_add, Int.cast_mul, he, ih2, ev_cons]
    have h01 : ∀ q q', (if 1 ≤ sel s 0 then sel s q else sel s q' : ℤ) = sel s q := by
      intro q q'; rw [h0]; simp
    simp only [Bool.cond_eq_ite, Nat.beq_eq] at h
    split at h
    · rename_i e
      cases h
      exact fin 0 0 0 a (by omega) rfl (by rw [h01, h0, e, hn.one]; simp)
    rename_i hv0
    split at h
    · rename_i e
      split at h
      · rename_i e2
        cases h
        exact fin 0 0 0 (-a) (by omega) rfl (by rw [h01, h0, hn.top v hv0 e e2]; simp)
      · rename_i e2
        split at h
        · rename_i q hq
          cases h
          exact fin 0 q q a (by omega) rfl (by
            rw [h01, hn.bit v hv0 e e2, ← hact _ (pos_mem hq)])
        · cases h
    split at h
    · rename_i e
      split at h
      · rename_i q hq
        cases h
        exact fin 0 q q a (by omega) rfl (by rw [h01, hn.x v e, ← hact _ (pos_mem hq)])
      · cases h
    split at h
    · rename_i e
      split at h
      · rename_i q hq
        cases h
        exact fin 0 q q a (by omega) rfl (by rw [h01, hn.p v e, ← hact _ (pos_mem hq)])
      · cases h
    split at h
    · rename_i e
      split at h
      · rename_i q0 q1 q2 hq0 hq1 hq2
        cases h
        refine fin q0 q1 q2 a (by omega) rfl ?_
        have e0 := hact _ (pos_mem hq0)
        have e1 := hact _ (pos_mem hq1)
        have e2 := hact _ (pos_mem hq2)
        simp only at e0 e1 e2
        by_cases h1 : ν 16 = 1
        · have : (1 : ℤ) ≤ sel s q0 := by
            have : ((1 : ℤ) : ℝ) = (sel s q0 : ℤ) := by rw [← e0, h1]; simp
            exact (Int.cast_injective this).le
          rw [ite_eq_left this, (hn.r v e).1 h1, e1]
        · have : ¬ (1 : ℤ) ≤ sel s q0 := by
            have h2 := h16 q0 hq0
            intro h3
            rcases h2 with h2 | h2
            · apply h1; rw [e0, h2]; simp
            · omega
          rw [ite_eq_right this, (hn.r v e).2 h1, e2]
      · cases h
    · cases h

theorem coordOK_spec {K one sc w1 : ℕ} {F P dst : Tab} {c : ℕ} {w : Row} {b : ℤ} {act : ℕ × List ℕ}
    (h : coordOK K one sc w1 F P dst c w b act = true) (hU : 0 < one)
    (hν : ∀ v, |ν v| ≤ 1) (hlit : ∀ v, v % 16 ≤ 6 → ν v = 1 ∨ ν v = -1) (h0 : ν 0 = 1)
    {ν' : ℕ → ℝ} (hn : Next K ν ν') (pre : ℕ → ℝ)
    (hpre : ∀ p ∈ w, |pre p.1 - ev (P.at p.1).1 ν| ≤ (P.at p.1).2) :
    (∀ p ∈ (dst.at c).1, p.1 % 16 ≤ 3) ∧
    |w1 * ev (full 9 F c) ν + b * (one * Lam)
      + (w.map fun p => (p.2 : ℝ) * (Lam * clampU one (pre p.1))).sum
      - sc * ev (dst.at c).1 ν'| ≤ sc * (dst.at c).2 := by
  unfold coordOK at h
  split at h
  · cases h
  rename_i ts hts
  rw [Bool.and_eq_true] at h
  obtain ⟨ha, h⟩ := h
  have ha' : ∀ v ∈ act.2, ν v = 1 ∨ ν v = -1 := fun v hv =>
    hlit v (by simpa using List.all_eq_true.mp ha v hv)
  set s' := act.2.map (sg ν) with hs'
  set s := (1 : ℤ) :: s' with hs
  have hact : ∀ u ∈ actAsg act.2 1, ν u.1 = (sel s u.2 : ℤ) := by
    intro u hu
    have e := sel_actAsg (ν := ν) act.2 [1] u hu
    rw [show s = [1] ++ act.2.map (sg ν) from rfl, e]
    apply sg_eq
    have : u.1 ∈ act.2 := by
      clear e h ha ha' hts hs hs' s s'
      generalize 1 = i at hu
      generalize act.2 = l at hu ⊢
      induction l generalizing i with
      | nil => simp [actAsg] at hu
      | cons v vs ih =>
        unfold actAsg at hu
        rcases List.mem_cons.mp hu with rfl | hu
        · exact List.mem_cons_self ..
        · exact List.mem_cons_of_mem _ (ih _ hu)
    exact ha' _ this
  have hasg : ∀ u ∈ (0, 0) :: actAsg act.2 1, ν u.1 = (sel s u.2 : ℤ) := by
    intro u hu
    rcases List.mem_cons.mp hu with rfl | hu
    · rw [h0]; simp [sel, hs]
    · exact hact u hu
  have h16 : ∀ q, pos 16 act.2 1 = some q → sel s q = 1 ∨ sel s q = -1 := by
    intro q hq
    rw [show s = [1] ++ act.2.map (sg ν) from rfl,
      sel_actAsg (ν := ν) act.2 [1] _ (pos_mem hq)]
    unfold sg; split <;> simp
  obtain ⟨t1, t2⟩ := tgtTerms_spec hn (by simp [sel, hs]) hact h16 _ hts
  refine ⟨t1, ?_⟩
  simp only [] at h
  have hU' : (0 : ℤ) < (one : ℤ) := by exact_mod_cast hU
  obtain ⟨l, X, lo, hi, acc, err, g, hl, hX, e⟩ := prep_spec (U := one) (s := s) hν h0 act.1 _ hasg
    P pre _ w hpre [] (by simp)
    (X := w1 * ev (full 9 F c) ν + b * (one * Lam)) (by
      have e1 : ((Int.mul b (Nat.mul one Lam : ℕ) : ℤ) : ℝ) = b * (one * Lam) := by
        show ((b * ((one * Lam : ℕ) : ℤ) : ℤ) : ℝ) = _; push_cast; ring
      constructor <;> (rw [e1, ev_smul]; push_cast; linarith)) h
  have g2 := allSigns_spec g (s := s') (by simp [hs']) (by
    intro x hx
    obtain ⟨v, _, rfl⟩ := List.mem_map.mp hx
    unfold sg; split <;> simp)
  have hd := dirs_rest acc _ s ν hasg
  have hr := abs_ev_le (restOf acc ((0, 0) :: actAsg act.2 1)) hν
  obtain ⟨x1, x2⟩ := hX
  obtain ⟨lo', hi', acc', err', f, i1, i2⟩ := patGo_spec (s := s) hU' hν _ l hl
    (X := X - ev (restOf acc ((0, 0) :: actAsg act.2 1)) ν)
    (lo := Int.add (base s (dirsOf acc ((0, 0) :: actAsg act.2 1))) lo)
    (hi := Int.add (base s (dirsOf acc ((0, 0) :: actAsg act.2 1))) hi)
    (acc := []) (err := err) (by
      have a1 : ∀ z : ℤ, ((Int.add (base s (dirsOf acc ((0, 0) :: actAsg act.2 1))) z : ℤ) : ℝ)
          = evD (dirsOf acc ((0, 0) :: actAsg act.2 1)) s + z := by
        intro z; rw [← base_eq]; exact Int.cast_add _ _
      constructor <;> (rw [a1, ev_nil]; linarith)) g2
  simp only [Bool.and_eq_true, ile_iff] at f
  have ho : outs one [] = 0 := by simp [outs]
  rw [ho] at e
  have hsum : |ev (restOf acc ((0, 0) :: actAsg act.2 1)) ν + ev acc' ν|
      ≤ (restErr (l1 (restOf acc ((0, 0) :: actAsg act.2 1)))
          (restOf acc ((0, 0) :: actAsg act.2 1)) acc' : ℕ) := by
    cases acc' with
    | nil => simpa [restErr] using hr
    | cons p r => rw [← ev_add]; exact abs_ev_le _ hν
  generalize restErr (l1 (restOf acc ((0, 0) :: actAsg act.2 1)))
    (restOf acc ((0, 0) :: actAsg act.2 1)) acc' = E at f hsum
  have f1 : ((Int.mul sc (tgtVal s ts) - ((Nat.mul sc (dst.at c).2 : ℕ) : ℤ) : ℤ) : ℝ)
      ≤ ((lo' - ((Nat.add err' E : ℕ) : ℤ) : ℤ) : ℝ) := by exact_mod_cast f.1
  have f2 : ((hi' + ((Nat.add err' E : ℕ) : ℤ) : ℤ) : ℝ)
      ≤ ((Int.mul sc (tgtVal s ts) + ((Nat.mul sc (dst.at c).2 : ℕ) : ℤ) : ℤ) : ℝ) := by
    exact_mod_cast f.2
  have e1 : ((Int.mul sc (tgtVal s ts) : ℤ) : ℝ) = sc * ev (dst.at c).1 ν' := by
    rw [← t2]; show ((sc * tgtVal s ts : ℤ) : ℝ) = _; push_cast; ring
  have e2 : (((Nat.mul sc (dst.at c).2 : ℕ) : ℤ) : ℝ) = sc * (dst.at c).2 := by
    show (((sc * (dst.at c).2 : ℕ) : ℤ) : ℝ) = _; push_cast; ring
  have e3 : (((Nat.add err' E : ℕ) : ℤ) : ℝ) = err' + E := by
    show (((err' + E : ℕ) : ℤ) : ℝ) = _; push_cast; ring
  rw [Int.cast_sub, Int.cast_sub, e1, e2, e3] at f1
  rw [Int.cast_add, Int.cast_add, e1, e2, e3] at f2
  obtain ⟨y1, y2⟩ := abs_le.mp hsum
  simp only [Int.cast_natCast] at e i1 i2
  rw [abs_le]
  constructor <;> linarith

/-- Reading `coordOK` off a block of coordinates. -/
theorem outGo_spec {f : ℕ → Row → ℤ → ℕ × List ℕ → Bool} {m c : ℕ} {ws : List Row} {bs : List ℤ}
    {ks : List (ℕ × List ℕ)} (h : outGo f m c ws bs ks = true) (i : ℕ) (hi : i < m) :
    f (c + i) (ws.getD i []) (bs.getD i 0) (ks.getD i (0, [])) = true := by
  induction m generalizing c ws bs ks i with
  | zero => omega
  | succ m ih =>
    unfold outGo at h
    rw [Bool.and_eq_true] at h
    cases i with
    | zero => cases ws <;> cases bs <;> cases ks <;> exact h.1
    | succ i =>
      have := ih h.2 i (by omega)
      rw [show c + (i + 1) = Nat.succ c + i by omega]
      cases ws <;> cases bs <;> cases ks <;> simpa using this

end PermPower
