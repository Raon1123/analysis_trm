import PermPower.Check

/-! # Soundness, part 1: linear forms and their interval arithmetic -/

namespace PermPower

/-- Value of a linear form. -/
noncomputable def ev (l : SV) (ν : ℕ → ℝ) : ℝ := (l.map fun p => (p.2 : ℝ) * ν p.1).sum

@[simp] theorem ev_nil (ν : ℕ → ℝ) : ev [] ν = 0 := rfl
@[simp] theorem ev_cons (p : ℕ × ℤ) (l : SV) (ν : ℕ → ℝ) :
    ev (p :: l) ν = (p.2 : ℝ) * ν p.1 + ev l ν := by simp [ev]

theorem recB {α : Type} (c : Bool) (a b : α) :
    (@Bool.rec (fun _ => α) b a c) = if c = true then a else b := by cases c <;> rfl

theorem natAbs_cast' (a : ℤ) : ((a.natAbs : ℕ) : ℝ) = |(a : ℝ)| := by
  rw [Nat.cast_natAbs, Int.cast_abs]

theorem ile_iff {a b : ℤ} : ile a b = true ↔ a ≤ b := by
  unfold ile
  constructor
  · intro h
    split at h
    · rename_i n hn
      have : b - a = (n : ℤ) := hn
      omega
    · cases h
  · intro h
    split
    · rfl
    · rename_i n hn
      have := Int.negSucc_lt_zero n
      omega

theorem isZero_iff {a : ℤ} : isZero a = true ↔ a = 0 := by
  unfold isZero
  split
  · rename_i n
    simp
  · rename_i n
    simp

theorem imin_eq (a b : ℤ) : imin a b = min a b := by
  unfold imin
  by_cases h : a ≤ b
  · rw [ile_iff.mpr h, min_eq_left h]; rfl
  · have : ile a b = false := by rw [← Bool.not_eq_true, ile_iff]; exact h
    rw [this, min_eq_right (le_of_not_ge h)]; rfl

theorem imax_eq (a b : ℤ) : imax a b = max a b := by
  unfold imax
  by_cases h : a ≤ b
  · rw [ile_iff.mpr h, max_eq_right h]; rfl
  · have : ile a b = false := by rw [← Bool.not_eq_true, ile_iff]; exact h
    rw [this, max_eq_left (le_of_not_ge h)]; rfl

/-! ### Merging -/

theorem merge_cons_cons {α : Type} (f : α → α → α) (p q : ℕ × α) (xs ys : List (ℕ × α)) :
    merge f (p :: xs) (q :: ys) =
      if p.1 < q.1 then p :: merge f xs (q :: ys)
      else if q.1 < p.1 then q :: merge f (p :: xs) ys
      else (p.1, f p.2 q.2) :: merge f xs ys := by
  show (@Bool.rec (fun _ => List (ℕ × α)) (@Bool.rec (fun _ => List (ℕ × α)) _ _ _) _ _) = _
  rw [recB, recB]
  simp only [Nat.ble_eq, Nat.succ_le_iff]
  rfl

/-- Any reading `F` of the entries that turns `f` into `+` turns `merge` into `+`. -/
theorem sum_merge {α : Type} (f : α → α → α) (F : ℕ → α → ℝ)
    (hF : ∀ i a b, F i (f a b) = F i a + F i b) (xs ys : List (ℕ × α)) :
    ((merge f xs ys).map fun p => F p.1 p.2).sum =
      (xs.map fun p => F p.1 p.2).sum + (ys.map fun p => F p.1 p.2).sum := by
  induction xs generalizing ys with
  | nil => show (ys.map _).sum = _; simp
  | cons p xs ih =>
    induction ys with
    | nil => show ((p :: xs).map _).sum = _; simp
    | cons q ys ih2 =>
      rw [merge_cons_cons]
      split
      · simp only [List.map_cons, List.sum_cons, ih]; ring
      · split
        · simp only [List.map_cons, List.sum_cons] at ih2 ⊢; rw [ih2]; ring
        · have : p.1 = q.1 := by omega
          simp only [List.map_cons, List.sum_cons, ih, hF, this]; ring

theorem ev_add (a b : SV) (ν : ℕ → ℝ) : ev (add a b) ν = ev a ν + ev b ν :=
  sum_merge Int.add (fun i x => (x : ℝ) * ν i)
    (fun i a b => by show (((a + b : ℤ)) : ℝ) * _ = _; push_cast; ring) a b

theorem ev_smul (k : ℤ) (l : SV) (ν : ℕ → ℝ) : ev (smul k l) ν = k * ev l ν := by
  induction l with
  | nil => show ev [] ν = _; simp
  | cons p l ih =>
    show ev ((p.1, k * p.2) :: smul k l) ν = _
    rw [ev_cons, ih, ev_cons]; push_cast; ring

theorem ev_neg (l : SV) (ν : ℕ → ℝ) : ev (neg l) ν = -ev l ν := by
  unfold neg; rw [ev_smul]; push_cast; ring

theorem l1_cons (p : ℕ × ℤ) (l : SV) : l1 (p :: l) = p.2.natAbs + l1 l := rfl

theorem abs_ev_le (l : SV) {ν : ℕ → ℝ} (hν : ∀ v, |ν v| ≤ 1) : |ev l ν| ≤ l1 l := by
  induction l with
  | nil => simp [ev, l1]
  | cons p l ih =>
    rw [ev_cons, l1_cons]; push_cast
    refine (abs_add_le _ _).trans (add_le_add ?_ ih)
    rw [abs_mul, natAbs_cast']
    exact mul_le_of_le_one_right (abs_nonneg _) (hν _)

theorem ev_lin (rows : ℕ → SV) (r : Row) (ν : ℕ → ℝ) :
    ev (lin rows r) ν = (r.map fun p => (p.2 : ℝ) * ev (rows p.1) ν).sum := by
  induction r with
  | nil => rfl
  | cons p r ih =>
    show ev (add (smul p.2 (rows p.1)) (lin rows r)) ν = _
    rw [ev_add, ev_smul, ih]; simp

theorem ev_congr {l : SV} {ν μ : ℕ → ℝ} (h : ∀ p ∈ l, ν p.1 = μ p.1) : ev l ν = ev l μ := by
  unfold ev; exact congrArg List.sum (List.map_congr_left fun p hp => by rw [h p hp])

/-- A coefficient that beats all others together gives the form its sign. -/
theorem coef_le (v : ℕ) (l : SV) {ν : ℕ → ℝ} (hν : ∀ v, |ν v| ≤ 1) (hv : ν v * ν v = 1) :
    2 * (coef v l : ℝ) - l1 l ≤ ν v * ev l ν := by
  induction l with
  | nil => simp [ev, l1, coef]
  | cons p l ih =>
    have hc : coef v (p :: l) = if p.1 = v then p.2 + coef v l else coef v l := by
      show (@Bool.rec (fun _ => ℤ) _ _ _) = _
      rw [recB]; simp only [Nat.beq_eq]; rfl
    rw [hc, l1_cons, ev_cons]
    push_cast
    rw [natAbs_cast']
    split
    · rename_i h
      subst h
      have := le_abs_self (p.2 : ℝ)
      have e : ν p.1 * ((p.2 : ℝ) * ν p.1 + ev l ν) = p.2 + ν p.1 * ev l ν := by
        linear_combination (p.2 : ℝ) * hv
      rw [e]; linarith
    · have h1 : |ν v * ((p.2 : ℝ) * ν p.1)| ≤ |(p.2 : ℝ)| := by
        rw [abs_mul, abs_mul]
        have := hν v; have := hν p.1
        have h2 : |(p.2 : ℝ)| * |ν p.1| ≤ |(p.2 : ℝ)| := mul_le_of_le_one_right (abs_nonneg _) (hν _)
        exact (mul_le_of_le_one_left (by positivity) (hν v)).trans h2
      have := neg_abs_le (ν v * ((p.2 : ℝ) * ν p.1))
      rw [mul_add]; linarith

/-! ### Shared variables -/

theorem shared_iff {v : ℕ} : shared v = true ↔ v % 16 = 0 := by
  unfold shared; rw [Nat.beq_eq]

theorem dropShared_cons (p : ℕ × ℤ) (l : SV) :
    dropShared (p :: l) = if p.1 % 16 = 0 then dropShared l else p :: dropShared l := by
  show (@Bool.rec (fun _ => SV) _ _ _) = _
  rw [recB]; simp only [shared_iff]; rfl

theorem ev_dropShared_sub (l : SV) {ν μ : ℕ → ℝ} (h : ∀ v, v % 16 = 0 → ν v = μ v) :
    ev l ν - ev l μ = ev (dropShared l) (fun v => ν v - μ v) := by
  induction l with
  | nil => simp [ev, dropShared]
  | cons p l ih =>
    rw [dropShared_cons]
    split
    · rename_i h0; rw [ev_cons, ev_cons, h _ h0, ← ih]; ring
    · rw [ev_cons, ev_cons, ev_cons, ← ih]; ring

/-! ### Resolved variables -/

/-- Value of the resolved part. -/
noncomputable def evD (l : List (ℕ × ℤ)) (s : List ℤ) : ℝ :=
  (l.map fun p => (p.2 : ℝ) * (sel s p.1 : ℤ)).sum

theorem base_eq (s : List ℤ) (l : List (ℕ × ℤ)) : (base s l : ℝ) = evD l s := by
  induction l with
  | nil => simp [base, evD]
  | cons p l ih =>
    show ((p.2 * sel s p.1 + base s l : ℤ) : ℝ) = _
    push_cast; rw [ih]; simp [evD]

theorem dirs_rest (l : SV) (us : List (ℕ × ℕ)) (s : List ℤ) (ν : ℕ → ℝ)
    (h : ∀ u ∈ us, ν u.1 = (sel s u.2 : ℤ)) :
    ev l ν = evD (dirsOf l us) s + ev (restOf l us) ν := by
  induction l generalizing us with
  | nil => simp [dirsOf, restOf, evD, ev]
  | cons p l ih =>
    induction us with
    | nil => show _ = evD [] s + ev (p :: l) ν; simp [evD]
    | cons u us ihu =>
      have hd : dirsOf (p :: l) (u :: us) = if u.1 < p.1 then dirsOf (p :: l) us
          else if u.1 = p.1 then (u.2, p.2) :: dirsOf l us else dirsOf l (u :: us) := by
        show (@Bool.rec (fun _ => List (ℕ × ℤ)) (@Bool.rec (fun _ => List (ℕ × ℤ)) _ _ _) _ _) = _
        rw [recB, recB]; simp only [Nat.ble_eq, Nat.succ_le_iff, Nat.beq_eq]; rfl
      have hr : restOf (p :: l) (u :: us) = if u.1 < p.1 then restOf (p :: l) us
          else if u.1 = p.1 then restOf l us else p :: restOf l (u :: us) := by
        show (@Bool.rec (fun _ => SV) (@Bool.rec (fun _ => SV) _ _ _) _ _) = _
        rw [recB, recB]; simp only [Nat.ble_eq, Nat.succ_le_iff, Nat.beq_eq]; rfl
      rw [hd, hr]
      have h' : ∀ u ∈ us, ν u.1 = (sel s u.2 : ℤ) := fun w hw => h w (List.mem_cons_of_mem _ hw)
      split
      · exact ihu h'
      · split
        · rename_i e
          rw [ev_cons, ih us h', ← e, h u (List.mem_cons_self ..)]; simp [evD]; ring
        · rw [ev_cons, ih (u :: us) h, ev_cons]; ring

/-! ### The clamp -/

/-- The clamp with 1 represented by `U`. -/
noncomputable def clampU (U x : ℝ) : ℝ := max (-U) (min U x)

theorem clampU_scale {U : ℝ} (hU : 0 < U) (x : ℝ) : U * clamp x = clampU U (U * x) := by
  unfold clamp clampU
  rw [mul_max_of_nonneg _ _ hU.le, mul_min_of_nonneg _ _ hU.le]; simp

theorem clamp_lower {L lam U lo hi x : ℝ} (hU : 0 < U) (h0 : 0 ≤ lam) (h1 : lam ≤ L)
    (hx : lo ≤ x) (hx' : x ≤ hi) :
    (if lo ≤ -U then min (-((L - lam) * U)) (L * min hi U - lam * hi)
      else min (L * max lo (-U) - lam * lo) (L * min hi U - lam * hi)) ≤ L * clampU U x - lam * x := by
  unfold clampU
  rcases le_total x (-U) with h | h
  · rw [ite_eq_left (hx.trans h), min_eq_right (by linarith : x ≤ U), max_eq_left h]
    refine (min_le_left _ _).trans ?_
    nlinarith
  rcases le_total x U with h' | h'
  · rw [min_eq_right h', max_eq_right h]
    split
    · refine (min_le_left _ _).trans ?_
      nlinarith
    · rename_i hl
      rw [max_eq_left (not_le.mp hl).le]
      refine (min_le_left _ _).trans ?_
      nlinarith
  · have e : (if lo ≤ -U then min (-((L - lam) * U)) (L * min hi U - lam * hi)
      else min (L * max lo (-U) - lam * lo) (L * min hi U - lam * hi)) ≤ L * min hi U - lam * hi := by
      split <;> exact min_le_right _ _
    refine e.trans ?_
    rw [min_eq_left h', max_eq_right (by linarith : -U ≤ U), min_eq_right (h'.trans hx')]
    nlinarith

theorem clamp_upper {L lam U lo hi x : ℝ} (hU : 0 < U) (h0 : 0 ≤ lam) (h1 : lam ≤ L)
    (hx : lo ≤ x) (hx' : x ≤ hi) :
    L * clampU U x - lam * x ≤
    (if U ≤ hi then max ((L - lam) * U) (L * max lo (-U) - lam * lo)
      else max (L * max lo (-U) - lam * lo) (L * min hi U - lam * hi)) := by
  unfold clampU
  rcases le_total U x with h | h
  · rw [ite_eq_left (h.trans hx'), min_eq_left h, max_eq_right (by linarith : -U ≤ U)]
    refine le_trans ?_ (le_max_left _ _)
    nlinarith
  rcases le_total (-U) x with h' | h'
  · rw [min_eq_right h, max_eq_right h']
    split
    · refine le_trans ?_ (le_max_left _ _)
      nlinarith
    · rename_i hl
      rw [min_eq_left (not_le.mp hl).le]
      refine le_trans ?_ (le_max_right _ _)
      nlinarith
  · have e : L * max lo (-U) - lam * lo ≤ (if U ≤ hi then max ((L - lam) * U) (L * max lo (-U) - lam * lo)
      else max (L * max lo (-U) - lam * lo) (L * min hi U - lam * hi)) := by
      split
      · exact le_max_right _ _
      · exact le_max_left _ _
    refine le_trans ?_ e
    rw [min_eq_right h, max_eq_left h', max_eq_right (hx.trans h')]
    nlinarith

theorem unitVal_spec {β : Type} {U b hw : ℤ} (hU : 0 < U) (hh : 0 ≤ hw) (k : ℤ → ℤ → ℤ → β) :
    ∃ lam mn mx : ℤ, unitVal U b hw k = k lam mn mx ∧ ∀ x : ℝ, |x - b| ≤ hw →
      lam * x + mn ≤ Lam * clampU U x ∧ Lam * clampU U x ≤ lam * x + mx := by
  have hUr : (0 : ℝ) < U := by exact_mod_cast hU
  unfold unitVal
  simp only []
  by_cases h1 : U ≤ b - hw
  · refine ⟨0, Lam * U, Lam * U, by rw [ile_iff.mpr h1]; rfl, fun x hx => ?_⟩
    have h1' : (U : ℝ) ≤ b - hw := by exact_mod_cast h1
    have := (abs_le.mp hx).1
    have e : clampU U x = U := by
      unfold clampU; rw [min_eq_left (by linarith), max_eq_right (by linarith)]
    rw [e]; push_cast; constructor <;> linarith
  rw [show ile U (b - hw) = false by rw [← Bool.not_eq_true, ile_iff]; exact h1, Bool.cond_false]
  by_cases h2 : b + hw ≤ -U
  · refine ⟨0, -(Lam * U), -(Lam * U), by rw [ile_iff.mpr h2]; rfl, fun x hx => ?_⟩
    have h2' : (b : ℝ) + hw ≤ -U := by exact_mod_cast h2
    have := (abs_le.mp hx).2
    have e : clampU U x = -U := by
      unfold clampU; rw [min_eq_right (by linarith), max_eq_left (by linarith)]
    rw [e]; push_cast; constructor <;> linarith
  rw [show ile (b + hw) (-U) = false by rw [← Bool.not_eq_true, ile_iff]; exact h2, Bool.cond_false]
  by_cases h3 : -U ≤ b - hw ∧ b + hw ≤ U
  · refine ⟨Lam, 0, 0, by rw [ile_iff.mpr h3.1, ile_iff.mpr h3.2]; rfl, fun x hx => ?_⟩
    have h3' : -(U : ℝ) ≤ b - hw := by exact_mod_cast h3.1
    have h3'' : (b : ℝ) + hw ≤ U := by exact_mod_cast h3.2
    have := abs_le.mp hx
    have e : clampU U x = x := by
      unfold clampU; rw [min_eq_right (by linarith), max_eq_right (by linarith)]
    rw [e]; push_cast; constructor <;> linarith
  rw [show (ile (-U) (b - hw) && ile (b + hw) U) = false by
    rw [← Bool.not_eq_true, Bool.and_eq_true, ile_iff, ile_iff]; exact h3, Bool.cond_false]
  refine ⟨_, _, _, rfl, fun x hx => ?_⟩
  simp only [imin_eq, imax_eq]
  have hlh : b - hw < b + hw := by
    rcases hh.lt_or_eq with h | h
    · omega
    · exfalso; apply h3; subst h; constructor <;> omega
  set lo := b - hw with hlo
  set hi := b + hw with hhi
  have hd : 0 < hi - lo := by omega
  have hn : 0 ≤ min hi U - max lo (-U) := by
    rcases le_total hi U with a | a <;> rcases le_total lo (-U) with c | c <;>
      simp only [min_eq_left a, min_eq_right a, max_eq_left c, max_eq_right c] <;> omega
  have hn' : min hi U - max lo (-U) ≤ hi - lo := by
    have := min_le_left hi U; have := le_max_left lo (-U); omega
  set lam := (min hi U - max lo (-U)) * Lam / (hi - lo) with hlam
  have l0 : 0 ≤ lam := Int.ediv_nonneg (mul_nonneg hn (Int.natCast_nonneg _)) hd.le
  have l1 : lam ≤ (Lam : ℤ) := by
    refine Int.ediv_le_of_le_mul hd ?_
    rw [mul_comm]
    exact mul_le_mul_of_nonneg_left hn' (Int.natCast_nonneg _)
  have l0' : (0 : ℝ) ≤ lam := by exact_mod_cast l0
  have l1' : (lam : ℝ) ≤ (Lam : ℕ) := by exact_mod_cast l1
  have hx1 : ((lo : ℤ) : ℝ) ≤ x := by have := (abs_le.mp hx).1; rw [hlo]; push_cast; linarith
  have hx2 : x ≤ ((hi : ℤ) : ℝ) := by have := (abs_le.mp hx).2; rw [hhi]; push_cast; linarith
  have key1 : ∀ m A y : ℝ, m ≤ A - y → y + m ≤ A := fun _ _ _ h => by linarith
  have key2 : ∀ m A y : ℝ, A - y ≤ m → A ≤ y + m := fun _ _ _ h => by linarith
  have hlow := clamp_lower hUr l0' l1' hx1 hx2
  have hup := clamp_upper hUr l0' l1' hx1 hx2
  constructor
  · refine key1 _ _ _ (le_trans (le_of_eq ?_) hlow)
    · by_cases c : lo ≤ -U
      · have c' : ((lo : ℤ) : ℝ) ≤ -(U : ℝ) := by exact_mod_cast c
        rw [ile_iff.mpr c, Bool.cond_true, ite_eq_left c']; push_cast; rfl
      · have c' : ¬ ((lo : ℤ) : ℝ) ≤ -(U : ℝ) := by exact_mod_cast c
        rw [show ile lo (-U) = false by rw [← Bool.not_eq_true, ile_iff]; exact c, Bool.cond_false,
          ite_eq_right c']; push_cast; rfl
  · refine key2 _ _ _ (le_trans hup (le_of_eq ?_))
    · by_cases c : U ≤ hi
      · have c' : (U : ℝ) ≤ ((hi : ℤ) : ℝ) := by exact_mod_cast c
        rw [ile_iff.mpr c, Bool.cond_true, ite_eq_left c']; push_cast; rfl
      · have c' : ¬ (U : ℝ) ≤ ((hi : ℤ) : ℝ) := by exact_mod_cast c
        rw [show ile U hi = false by rw [← Bool.not_eq_true, ile_iff]; exact c, Bool.cond_false,
          ite_eq_right c']; push_cast; rfl

/-- `allSigns` really covers all sign lists. -/
theorem allSigns_spec {n : ℕ} {f : List ℤ → Bool} (h : allSigns n f = true) {s : List ℤ}
    (hl : s.length = n) (hs : ∀ x ∈ s, x = 1 ∨ x = -1) : f s = true := by
  induction n generalizing f s with
  | zero => rw [List.length_eq_zero_iff.mp hl]; exact h
  | succ n ih =>
    unfold allSigns at h
    rw [Bool.and_eq_true] at h
    cases s with
    | nil => simp at hl
    | cons x s =>
      have hs' : ∀ y ∈ s, y = 1 ∨ y = -1 := fun y hy => hs y (List.mem_cons_of_mem _ hy)
      rcases hs x (List.mem_cons_self ..) with rfl | rfl
      · exact ih h.1 (by simpa using hl) hs'
      · exact ih h.2 (by simpa using hl) hs'

end PermPower
