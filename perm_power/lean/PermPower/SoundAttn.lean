import PermPower.SoundForm

/-! # Soundness, part 3: attention -/

namespace PermPower

variable {n : ℕ}

theorem sgn_sq (i b : ℕ) : sgn i b * sgn i b = 1 := by unfold sgn; split <;> norm_num
theorem sgn_or (i b : ℕ) : sgn i b = 1 ∨ sgn i b = -1 := by unfold sgn; split <;> simp
theorem abs_sgn (i b : ℕ) : |sgn i b| = 1 := by rcases sgn_or i b with h | h <;> simp [h]

/-- Values of the variables for item `i`; `η t c` is the error variable with tag `t`, index `c`. -/
noncomputable def lit (π ρ : Equiv.Perm (Fin n)) (κ : ℕ → ℝ) (i : Fin n) (η : ℕ → ℕ → ℝ)
    (v : ℕ) : ℝ :=
  if v % 16 = 0 then (if v / 16 = 0 then 1 else κ (v / 16 - 1))
  else if v % 16 = 1 then sgn i (v / 16)
  else if v % 16 = 2 then sgn (π i) (v / 16)
  else if v % 16 = 3 then sgn (ρ i) (v / 16)
  else if v % 16 = 4 then sgn (π (π i)) (v / 16)
  else if v % 16 = 5 then sgn (π (ρ i)) (v / 16)
  else if v % 16 = 6 then sgn (ρ (ρ i)) (v / 16)
  else η (v % 16) (v / 16)

section
variable {π ρ : Equiv.Perm (Fin n)} {κ : ℕ → ℝ} {i : Fin n} {η : ℕ → ℕ → ℝ}

theorem lit_zero : lit π ρ κ i η 0 = 1 := by simp [lit]
theorem lit_shared {j : Fin n} {ζ : ℕ → ℕ → ℝ} {v : ℕ} (h : v % 16 = 0) :
    lit π ρ κ i η v = lit π ρ κ j ζ v := by unfold lit; rw [ite_eq_left h, ite_eq_left h]
theorem lit1 {v : ℕ} (h : v % 16 = 1) : lit π ρ κ i η v = sgn i (v / 16) := by simp [lit, h]
theorem lit2 {v : ℕ} (h : v % 16 = 2) : lit π ρ κ i η v = sgn (π i) (v / 16) := by simp [lit, h]
theorem lit3 {v : ℕ} (h : v % 16 = 3) : lit π ρ κ i η v = sgn (ρ i) (v / 16) := by simp [lit, h]
theorem lit4 {v : ℕ} (h : v % 16 = 4) : lit π ρ κ i η v = sgn (π (π i)) (v / 16) := by
  simp [lit, h]
theorem lit5 {v : ℕ} (h : v % 16 = 5) : lit π ρ κ i η v = sgn (π (ρ i)) (v / 16) := by
  simp [lit, h]
theorem lit6 {v : ℕ} (h : v % 16 = 6) : lit π ρ κ i η v = sgn (ρ (ρ i)) (v / 16) := by
  simp [lit, h]
theorem lit_err {v : ℕ} (h : 6 < v % 16) : lit π ρ κ i η v = η (v % 16) (v / 16) := by
  unfold lit
  rw [ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega),
    ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega)]
theorem lit_err' {t : ℕ} (c : ℕ) (h : 6 < t) (h' : t < 16) : lit π ρ κ i η (16 * c + t) = η t c := by
  have e : (16 * c + t) % 16 = t := by omega
  have e' : (16 * c + t) / 16 = c := by omega
  rw [lit_err (by omega), e, e']

theorem lit_congr {ζ : ℕ → ℕ → ℝ} {v : ℕ} (h : 6 < v % 16 → η (v % 16) = ζ (v % 16)) :
    lit π ρ κ i η v = lit π ρ κ i ζ v := by
  by_cases h6 : 6 < v % 16
  · rw [lit_err h6, lit_err h6, h h6]
  · unfold lit; split_ifs <;> first | rfl | omega

theorem lit_low {ζ : ℕ → ℕ → ℝ} {v : ℕ} (h : v % 16 ≤ 6) : lit π ρ κ i η v = lit π ρ κ i ζ v :=
  lit_congr fun h' => absurd h' (by omega)

theorem lit_pm (hκ : ∀ j, κ j = 1 ∨ κ j = -1) {v : ℕ} (h : v % 16 ≤ 6) :
    lit π ρ κ i η v = 1 ∨ lit π ρ κ i η v = -1 := by
  unfold lit
  split_ifs <;> first | exact Or.inl rfl | exact hκ _ | exact sgn_or _ _ | omega

theorem abs_lit (hκ : ∀ j, κ j = 1 ∨ κ j = -1) (hη : ∀ t c, |η t c| ≤ 1) (v : ℕ) :
    |lit π ρ κ i η v| ≤ 1 := by
  have hk : ∀ j, |κ j| ≤ 1 := fun j => by rcases hκ j with h | h <;> simp [h]
  unfold lit
  split_ifs <;> first | exact hη _ _ | exact hk _ | exact (abs_sgn _ _).le | simp
end

/-! ### Noise as a variable -/

theorem ev_full {t : ℕ} (T : Tab) (c : ℕ) (ν : ℕ → ℝ) :
    ev (full t T c) ν = ev (T.at c).1 ν + (T.at c).2 * ν (16 * c + t) := by
  unfold full
  simp only [Bool.cond_eq_ite, Nat.beq_eq]
  split
  · rename_i h; rw [h]; simp
  · rw [ev_add]; simp

theorem exists_noise {D : ℕ} (T : Tab) (X : ℕ → ℝ) (μ : ℕ → ℝ)
    (h : ∀ c < D, |X c - ev (T.at c).1 μ| ≤ (T.at c).2) :
    ∃ η : ℕ → ℝ, (∀ c, |η c| ≤ 1) ∧ ∀ c < D, X c = ev (T.at c).1 μ + (T.at c).2 * η c := by
  classical
  refine ⟨fun c => if c < D then (X c - ev (T.at c).1 μ) / (T.at c).2 else 0, fun c => ?_, fun c hc => ?_⟩
  · simp only []
    split
    · rename_i hc
      rw [abs_div, Nat.abs_cast]
      exact div_le_one_of_le₀ (h c hc) (Nat.cast_nonneg _)
    · simp
  · simp only [hc, ite_true]
    rcases Nat.eq_zero_or_pos (T.at c).2 with h0 | h0
    · have := h c hc
      rw [h0] at this ⊢
      simp only [Nat.cast_zero, abs_nonpos_iff] at this ⊢
      linarith
    · have : ((T.at c).2 : ℝ) ≠ 0 := by positivity
      field_simp; ring

/-! ### Rows -/

theorem top_le {l : Row} {d : ℕ} (h : top l ≤ d) : ∀ p ∈ l, p.1 < d := by
  induction l with
  | nil => simp
  | cons p l ih =>
    have e : top (p :: l) = if top l ≤ p.1 then p.1 + 1 else top l := by
      show (@Bool.rec (fun _ => ℕ) _ _ _) = _
      rw [recB]; simp only [Nat.ble_eq]; rfl
    rw [e] at h
    intro q hq
    split at h
    · rcases List.mem_cons.mp hq with rfl | hq
      · omega
      · exact ih (by omega) q hq
    · rcases List.mem_cons.mp hq with rfl | hq
      · omega
      · exact ih h q hq

theorem rowsBelow_getD {d : ℕ} {W : List Row} (h : rowsBelow d W = true) (m : ℕ) :
    ∀ p ∈ W.getD m [], p.1 < d := by
  by_cases hm : m < W.length
  · rw [List.getD_eq_getElem _ _ hm]
    exact top_le (by simpa using List.all_eq_true.mp h _ (List.getElem_mem hm))
  · rw [List.getD_eq_default _ _ (by omega)]; simp

theorem dot_lin (N : Net) (hd : 0 < N.den) {S : ℝ} {D : ℕ} (form : ℕ → SV) (y ν : ℕ → ℝ)
    (h : ∀ c < D, S * y c = ev (form c) ν) (r : Row) (hr : ∀ p ∈ r, p.1 < D) :
    N.den * S * N.dot r y = ev (lin form r) ν := by
  have hd' : (N.den : ℝ) ≠ 0 := by positivity
  rw [ev_lin]
  unfold Net.dot
  induction r with
  | nil => simp
  | cons p r ih =>
    simp only [List.map_cons, List.sum_cons]
    rw [mul_add, ih fun q hq => hr q (List.mem_cons_of_mem _ hq), ← h _ (hr p (List.mem_cons_self ..))]
    field_simp

theorem nth_getD (l : List SV) (i : ℕ) : nth l i = l.getD i [] := by
  induction l generalizing i with
  | nil => rfl
  | cons x xs ih =>
    unfold nth
    cases i with
    | zero => rfl
    | succ i => rw [show Nat.beq (i + 1) 0 = false from rfl, Bool.cond_false]; simpa using ih i

/-! ### Scores -/

theorem scoreForm_spec (s : Tab) (ν μ : ℕ → ℝ) (qs ks : List Row) (hl : qs.length = ks.length) :
    ((scoreForm s qs ks).map fun q => ev q.2 ν * μ q.1).sum =
      ∑ e ∈ Finset.range qs.length, ev (lin (full 8 s) (qs.getD e [])) ν *
        ev (dropShared (lin (full 8 s) (ks.getD e []))) μ := by
  induction qs generalizing ks with
  | nil => cases ks <;> simp [scoreForm]
  | cons q qs ih =>
    cases ks with
    | nil => simp at hl
    | cons k ks =>
      unfold scoreForm
      simp only []
      rw [sum_merge add (fun i q => ev q ν * μ i) (fun i a b => by rw [ev_add]; ring),
        ih ks (by simpa using hl), List.length_cons, Finset.sum_range_succ', add_comm]
      congr 1
      simp only [List.getD_cons_zero]
      generalize dropShared (lin (full 8 s) k) = l
      induction l with
      | nil => simp
      | cons p l ih2 =>
        simp only [List.map_cons, List.sum_cons, ev_cons, ih2, ev_smul]; ring

theorem scoreGo_spec {B t g : ℕ} (dif : ℕ → Prop) [DecidablePred dif] {ν μ : ℕ → ℝ}
    (hν : ∀ v, |ν v| ≤ 1) (hμ2 : ∀ v, |μ v| ≤ 2)
    (hμ : ∀ b, μ (16 * b + 1) = if dif b then 2 * ν (16 * b + t) else 0)
    (hs : ∀ b, ν (16 * b + t) * ν (16 * b + t) = 1) (G : List (ℕ × SV)) (b m : ℕ)
    (h : scoreGo B t g G b m = true) :
    2 * (g : ℝ) * ((Finset.Ico b B).filter dif).card - 2 * m
      ≤ (G.map fun q => ev q.2 ν * μ q.1).sum := by
  induction G generalizing b m with
  | nil =>
    have : b = B := by simpa [scoreGo] using h
    subst this; simp
  | cons q G ih =>
    obtain ⟨v, q⟩ := q
    unfold scoreGo at h
    simp only [Bool.cond_eq_ite, Nat.beq_eq] at h
    rw [List.map_cons, List.sum_cons]
    split at h
    · rename_i hv
      rw [Bool.and_eq_true, ile_iff] at h
      have h1 := ih _ _ h.2
      have h2 := coef_le (16 * b + t) q hν (hs b)
      have h3 : (l1 q : ℝ) + g ≤ 2 * (coef (16 * b + t) q : ℤ) := by
        have := h.1
        have h4 : ((l1 q + g : ℕ) : ℤ) ≤ 2 * coef (16 * b + t) q := this
        exact_mod_cast h4
      have hc : (((Finset.Ico b B).filter dif).card : ℝ)
          ≤ (if dif b then 1 else 0) + ((Finset.Ico (b + 1) B).filter dif).card := by
        by_cases hb : b < B
        · rw [← Finset.insert_Ico_add_one_left_eq_Ico hb, Finset.filter_insert]
          split
          · refine (Nat.cast_le.mpr (Finset.card_insert_le _ _)).trans ?_
            push_cast; linarith
          · simp
        · rw [Finset.Ico_eq_empty (by omega)]; simp; positivity
      have hg : (0 : ℝ) ≤ g := Nat.cast_nonneg _
      simp only [hv, hμ]
      have h5 := mul_le_mul_of_nonneg_left hc (by positivity : (0 : ℝ) ≤ 2 * g)
      split at h5
      · rename_i hd; simp only [hd, ite_true]; nlinarith
      · rename_i hd; simp only [hd, ite_false]; linarith
    split at h
    · cases h
    · rw [Bool.and_eq_true, Nat.ble_eq] at h
      have h1 := ih _ _ h.2
      have h3 : ((Nat.sub m (l1 q) : ℕ) : ℝ) = m - l1 q := Nat.cast_sub h.1
      rw [h3] at h1
      have h4 : |ev q ν * μ v| ≤ l1 q * 2 := by
        rw [abs_mul]; exact mul_le_mul (abs_ev_le q hν) (hμ2 v) (abs_nonneg _) (Nat.cast_nonneg _)
      have := (abs_le.mp h4).1
      simp only []
      linarith

/-! ### One head -/

/-- The item a head of the given role attends to. -/
def tgtItem (π ρ : Equiv.Perm (Fin n)) (role : ℕ) (i : Fin n) : Fin n := if role = 1 then π i else ρ i

theorem att_eq (N : Net) (x : Fin n → ℕ → ℝ) (h : ℕ) (i j : Fin n) :
    N.att x h i j = Real.exp (N.score x h i j) / ∑ j', Real.exp (N.score x h i j') := rfl

theorem headOK_spec {N : Net} {S : ℕ} {s : Tab} {h : ℕ} {d : Hd} (hd : 0 < N.den) (hS : 0 < S)
    (hn : n ≤ 2 ^ N.B) (ok : headOK N S s h d = true) (hr : d.role ≠ 0)
    (hQ : (N.WQ.getD h []).length = N.E) (hK : (N.WK.getD h []).length = N.E)
    (hQ' : ∀ e, ∀ p ∈ (N.WQ.getD h []).getD e [], p.1 < N.D)
    (hK' : ∀ e, ∀ p ∈ (N.WK.getD h []).getD e [], p.1 < N.D)
    {π ρ : Equiv.Perm (Fin n)} {κ : ℕ → ℝ} (hκ : ∀ j, κ j = 1 ∨ κ j = -1) {η : Fin n → ℕ → ℕ → ℝ}
    (hη : ∀ i t c, |η i t c| ≤ 1) {x : Fin n → ℕ → ℝ}
    (hx : ∀ i, ∀ c < N.D, S * x i c = ev (full 8 s c) (lit π ρ κ i (η i))) (i : Fin n)
    (u : Fin n → ℝ) {W : ℝ} (hW : 0 ≤ W) (hu : ∀ j, |u j - u (tgtItem π ρ d.role i)| ≤ W) :
    (d.role = 1 ∨ d.role = 2) ∧
    |∑ j, N.att x h i j * u j - u (tgtItem π ρ d.role i)| ≤ W * (d.dl / 2 ^ d.dk) := by
  unfold headOK at ok
  rw [Bool.or_eq_true, Nat.beq_eq] at ok
  have ok := ok.resolve_left hr
  rw [Bool.and_eq_true, Bool.and_eq_true, Bool.or_eq_true, Nat.beq_eq, Nat.beq_eq,
    decide_eq_true_eq] at ok
  obtain ⟨⟨hrole, hgo⟩, hdel⟩ := ok
  refine ⟨hrole, ?_⟩
  set t := tgtItem π ρ d.role i with ht
  have hSr : (0 : ℝ) < S := by exact_mod_cast hS
  have hdr : (0 : ℝ) < N.den := by exact_mod_cast hd
  set Z : ℕ := N.den ^ 2 * S ^ 2 with hZ
  have hZ0 : 0 < Z := by positivity
  have hZr : (Z : ℝ) = (N.den * S) * (N.den * S) := by rw [hZ]; push_cast; ring
  have hZr0 : (0 : ℝ) < Z := by exact_mod_cast hZ0
  have hν := fun j => abs_lit (π := π) (ρ := ρ) (i := j) hκ (hη j)
  have hq : ∀ e, N.den * S * N.query x h e i
      = ev (lin (full 8 s) ((N.WQ.getD h []).getD e [])) (lit π ρ κ i (η i)) :=
    fun e => dot_lin N hd _ _ _ (hx i) _ (hQ' e)
  have hk : ∀ e j, N.den * S * N.key x h e j
      = ev (lin (full 8 s) ((N.WK.getD h []).getD e [])) (lit π ρ κ j (η j)) :=
    fun e j => dot_lin N hd _ _ _ (hx j) _ (hK' e)
  have hgap : ∀ j : Fin n, 2 * (d.g : ℝ) * ((Finset.range N.B).filter
      (fun b => (j : ℕ).testBit b ≠ (t : ℕ).testBit b)).card - 2 * d.n0
      ≤ Z * (N.score x h i t - N.score x h i j) := by
    intro j
    have hsp := scoreGo_spec (B := N.B) (t := d.role + 1) (g := d.g)
      (fun b => (j : ℕ).testBit b ≠ (t : ℕ).testBit b)
      (ν := lit π ρ κ i (η i)) (μ := fun v => lit π ρ κ t (η t) v - lit π ρ κ j (η j) v)
      (hν i) (fun v => (abs_sub _ _).trans (by linarith [hν t v, hν j v]))
      (fun b => by
        have m1 : (16 * b + 1) % 16 = 1 := by omega
        have d1 : (16 * b + 1) / 16 = b := by omega
        have tg : lit π ρ κ i (η i) (16 * b + (d.role + 1)) = sgn t b := by
          rcases hrole with e | e
          · rw [e, lit2 (by omega)]
            have : (16 * b + (1 + 1)) / 16 = b := by omega
            rw [this, ht, e]; simp [tgtItem]
          · rw [e, lit3 (by omega)]
            have : (16 * b + (2 + 1)) / 16 = b := by omega
            rw [this, ht, e]; simp [tgtItem]
        rw [tg, lit1 m1, lit1 m1, d1]
        unfold sgn
        by_cases a : (j : ℕ).testBit b = true <;> by_cases c : (t : ℕ).testBit b = true <;>
          simp [a, c] <;> norm_num)
      (fun b => by
        rcases hrole with e | e
        · rw [e, lit2 (by omega)]; exact sgn_sq _ _
        · rw [e, lit3 (by omega)]; exact sgn_sq _ _) _ 0 _ hgo
    rw [Nat.Ico_zero_eq_range, scoreForm_spec s (lit π ρ κ i (η i))
      (fun v => lit π ρ κ t (η t) v - lit π ρ κ j (η j) v) _ _ (hQ.trans hK.symm), hQ] at hsp
    refine hsp.trans (le_of_eq ?_)
    unfold Net.score
    rw [← Finset.sum_sub_distrib, Finset.mul_sum]
    refine Finset.sum_congr rfl fun e _ => ?_
    rw [← ev_dropShared_sub _ (fun v hv => lit_shared hv), ← hq, ← hk, ← hk, hZr]; ring
  have hatt := att_avg hn (N.score x h i) t (g := ((2 * d.g : ℕ) : ℝ) / Z)
    (N0 := ((2 * d.n0 : ℕ) : ℝ) / Z) (by positivity) (fun j _ => by
      have := hgap j
      have h2 : N.score x h i t - N.score x h i j ≥ ((2 * d.g : ℕ) : ℝ) / Z * ((Finset.range N.B).filter
          (fun b => (j : ℕ).testBit b ≠ (t : ℕ).testBit b)).card - ((2 * d.n0 : ℕ) : ℝ) / Z := by
        rw [ge_iff_le, div_mul_eq_mul_div, ← sub_div, div_le_iff₀ hZr0]
        push_cast; linarith
      linarith) u hW hu
  have hl := leak_rat N.B (d := Z) hZ0 (g := 2 * d.g) (N0 := 2 * d.n0) le_rfl le_rfl
  have hdel' : (deltaBound N.B (2 * d.g) (2 * d.n0) Z : ℝ) ≤ d.dl / 2 ^ d.dk := by
    have : ((deltaBound N.B (2 * d.g) (2 * d.n0) Z : ℚ) : ℝ)
        ≤ (((d.dl : ℚ) / ((2 ^ d.dk : ℕ) : ℚ) : ℚ) : ℝ) := by exact_mod_cast hdel
    refine this.trans (le_of_eq ?_)
    push_cast; rfl
  simp only [att_eq]
  exact hatt.trans (mul_le_mul_of_nonneg_left (hl.trans hdel') hW)

/-! ### What a head reads -/

theorem cdiv_ge (a : ℕ) {b : ℕ} (hb : 0 < b) : (a : ℝ) / b ≤ cdiv a b := by
  have hb' : (0 : ℝ) < b := by exact_mod_cast hb
  rw [div_le_iff₀ hb']
  have h := Nat.lt_mul_div_succ (a + (b - 1)) hb
  have : a ≤ (a + (b - 1)) / b * b := by
    rw [mul_add, mul_one, mul_comm] at h; omega
  unfold cdiv
  exact_mod_cast this

theorem ev_sub (l : SV) (ν μ : ℕ → ℝ) : ev l (fun v => ν v - μ v) = ev l ν - ev l μ := by
  induction l with
  | nil => simp
  | cons p l ih => simp only [ev_cons, ih]; ring

theorem ren_spec {π ρ : Equiv.Perm (Fin n)} (hc : ∀ i, ρ (π i) = π (ρ i)) {κ : ℕ → ℝ} (i : Fin n)
    {h role : ℕ} (hh : h < 6) (hr : role = 1 ∨ role = 2) {η ζ : ℕ → ℕ → ℝ} (hζ : ζ (10 + h) = η 8)
    {v : ℕ} (h0 : v % 16 ≠ 0) (h3 : v % 16 ≤ 3 ∨ v % 16 = 8) :
    lit π ρ κ (tgtItem π ρ role i) η v = lit π ρ κ i ζ (ren h role v) := by
  by_cases h8 : v % 16 = 8
  · have e : ren h role v = v + (2 + h) := by
      unfold ren; rw [show Nat.beq (v % 16) 8 = true by rw [Nat.beq_eq]; exact h8]; rfl
    have m : (v + (2 + h)) % 16 = 10 + h := by omega
    have d : (v + (2 + h)) / 16 = v / 16 := by omega
    rw [e, lit_err (by omega), lit_err (by omega), m, d, h8, hζ]
  have hv : v % 16 = 1 ∨ v % 16 = 2 ∨ v % 16 = 3 := by omega
  have d1 : (v + 1) / 16 = v / 16 := by omega
  have d2 : (v + 2) / 16 = v / 16 := by omega
  have d3 : (v + 3) / 16 = v / 16 := by omega
  rcases hr with rfl | rfl
  · have e : ren h 1 v = if v % 16 = 1 then v + 1 else v + 2 := by
      unfold ren; simp only [Bool.cond_eq_ite, Nat.beq_eq]; simp [h8]
    have t : tgtItem π ρ 1 i = π i := by simp [tgtItem]
    rw [e, t]
    rcases hv with h | h | h
    · rw [ite_eq_left h, lit1 h, lit2 (by omega), d1]
    · rw [ite_eq_right (by omega), lit2 h, lit4 (by omega), d2]
    · rw [ite_eq_right (by omega), lit3 h, lit5 (by omega), d2, hc]
  · have e : ren h 2 v = if v % 16 = 1 then v + 2 else v + 3 := by
      unfold ren; simp only [Bool.cond_eq_ite, Nat.beq_eq]; simp [h8]
    have t : tgtItem π ρ 2 i = ρ i := by simp [tgtItem]
    rw [e, t]
    rcases hv with h | h | h
    · rw [ite_eq_left h, lit1 h, lit3 (by omega), d2]
    · rw [ite_eq_right (by omega), lit2 h, lit5 (by omega), d3]
    · rw [ite_eq_right (by omega), lit3 h, lit6 (by omega), d3]

theorem known_iff {role v : ℕ} : known role v = true ↔ (v % 16 ≤ 3 ∨ v % 16 = 8) ∧ 1 ≤ role := by
  unfold known; rw [Bool.and_eq_true, Bool.or_eq_true, Nat.ble_eq, Nat.ble_eq, Nat.beq_eq]

theorem read_spec {π ρ : Equiv.Perm (Fin n)} (hc : ∀ i, ρ (π i) = π (ρ i)) {κ : ℕ → ℝ}
    (hκ : ∀ j, κ j = 1 ∨ κ j = -1) (i j : Fin n) {h role : ℕ} (hh : h < 6) {η ζ : ℕ → ℕ → ℝ}
    (hr : role = 0 ∨ (role = 1 ∨ role = 2) ∧ j = tgtItem π ρ role i ∧ ζ (10 + h) = η 8)
    (hη : ∀ t c, |η t c| ≤ 1) (o : SV) :
    |ev o (lit π ρ κ j η) - ev (readMain h role o) (lit π ρ κ i ζ)| ≤ readNoise role o := by
  induction o with
  | nil => simp [readMain, readNoise]
  | cons p o ih =>
    have e1 : readMain h role (p :: o) = if p.1 % 16 = 0 then p :: readMain h role o
        else if (p.1 % 16 ≤ 3 ∨ p.1 % 16 = 8) ∧ 1 ≤ role then (ren h role p.1, p.2) :: readMain h role o
        else readMain h role o := by
      show (@Bool.rec (fun _ => SV) (@Bool.rec (fun _ => SV) _ _ _) _ _) = _
      rw [recB, recB]; simp only [shared_iff, known_iff]; rfl
    have e2 : readNoise role (p :: o) = if p.1 % 16 = 0 then readNoise role o
        else if (p.1 % 16 ≤ 3 ∨ p.1 % 16 = 8) ∧ 1 ≤ role then readNoise role o
        else p.2.natAbs + readNoise role o := by
      show (@Bool.rec (fun _ => ℕ) (@Bool.rec (fun _ => ℕ) _ _ _) _ _) = _
      rw [recB, recB]; simp only [shared_iff, known_iff]; rfl
    rw [e1, e2, ev_cons]
    split
    · rename_i h
      rw [ev_cons, lit_shared (j := i) (ζ := ζ) h, add_sub_add_left_eq_sub]; exact ih
    split
    · rename_i h h'
      rcases hr with hr | ⟨hr, hj, hz⟩
      · omega
      · rw [ev_cons]
        simp only []
        rw [← ren_spec hc i hh hr hz h h'.1, ← hj, add_sub_add_left_eq_sub]; exact ih
    · push_cast
      rw [natAbs_cast', add_sub_assoc]
      refine (abs_add_le _ _).trans (add_le_add ?_ ih)
      rw [abs_mul]
      exact mul_le_of_le_one_right (abs_nonneg _) (abs_lit hκ hη _)

/-- Everything known about a head of the net. -/
theorem head_read {N : Net} {S : ℕ} {s : Tab} {h : ℕ} {d : Hd} (hd : 0 < N.den) (hS : 0 < S)
    (hn : n ≤ 2 ^ N.B) (ok : headOK N S s h d = true)
    (hQ : (N.WQ.getD h []).length = N.E) (hK : (N.WK.getD h []).length = N.E)
    (hQ' : ∀ e, ∀ p ∈ (N.WQ.getD h []).getD e [], p.1 < N.D)
    (hK' : ∀ e, ∀ p ∈ (N.WK.getD h []).getD e [], p.1 < N.D)
    {π ρ : Equiv.Perm (Fin n)} (hc : ∀ i, ρ (π i) = π (ρ i))
    {κ : ℕ → ℝ} (hκ : ∀ j, κ j = 1 ∨ κ j = -1) {η : Fin n → ℕ → ℕ → ℝ}
    (hη : ∀ i t c, |η i t c| ≤ 1) {x : Fin n → ℕ → ℝ}
    (hx : ∀ i, ∀ c < N.D, S * x i c = ev (full 8 s c) (lit π ρ κ i (η i))) (i : Fin n)
    (hh : h < 6) {ζ : ℕ → ℕ → ℝ} (hζ : d.role ≠ 0 → ζ (10 + h) = η (tgtItem π ρ d.role i) 8) (o : SV) :
    |∑ j, N.att x h i j * ev o (lit π ρ κ j (η j)) - ev (readMain h d.role o) (lit π ρ κ i ζ)|
      ≤ ((readNoise d.role o +
        (if d.role = 0 then 0 else cdiv (2 * d.dl * l1 (dropShared o)) (2 ^ d.dk)) : ℕ) : ℝ) := by
  have hpos : 0 < n := Nat.pos_of_ne_zero (by rintro rfl; exact i.elim0)
  by_cases hr : d.role = 0
  · rw [ite_eq_left hr, add_zero]
    have hj := att_junk hpos (N.score x h i) (fun j => ev o (lit π ρ κ j (η j))
      - ev (readMain h d.role o) (lit π ρ κ i ζ)) (fun j => read_spec hc hκ i j hh (Or.inl hr) (hη j) o)
    refine le_trans (le_of_eq ?_) hj
    congr 1
    have hZ : 0 < ∑ j', Real.exp (N.score x h i j') :=
      Finset.sum_pos (fun _ _ => Real.exp_pos _) ⟨i, Finset.mem_univ i⟩
    simp only [att_eq, mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul, ← Finset.sum_div,
      div_self hZ.ne', one_mul]
  · rw [ite_eq_right hr]
    have hb := fun j => abs_lit (π := π) (ρ := ρ) (i := j) hκ (hη j)
    obtain ⟨h1, h2⟩ := headOK_spec hd hS hn ok hr hQ hK hQ' hK' hκ hη hx i
      (fun j => ev o (lit π ρ κ j (η j))) (W := 2 * l1 (dropShared o)) (by positivity) (fun j => by
        rw [ev_dropShared_sub _ (fun v hv => lit_shared hv), ev_sub]
        have a := abs_ev_le (dropShared o) (hb j)
        have b := abs_ev_le (dropShared o) (hb (tgtItem π ρ d.role i))
        exact (abs_sub _ _).trans (by linarith))
    have h3 := read_spec hc hκ i _ hh (Or.inr ⟨h1, rfl, hζ hr⟩) (hη (tgtItem π ρ d.role i)) o
    have h4 := cdiv_ge (2 * d.dl * l1 (dropShared o)) (b := 2 ^ d.dk) (by positivity)
    push_cast at h4 ⊢
    calc _ = |(∑ j, N.att x h i j * ev o (lit π ρ κ j (η j))
          - ev o (lit π ρ κ (tgtItem π ρ d.role i) (η (tgtItem π ρ d.role i))))
          + (ev o (lit π ρ κ (tgtItem π ρ d.role i) (η (tgtItem π ρ d.role i)))
          - ev (readMain h d.role o) (lit π ρ κ i ζ))| := by congr 1; ring
      _ ≤ _ := abs_add_le _ _
      _ ≤ _ := add_le_add h2 h3
      _ ≤ _ := by
        have : 2 * (l1 (dropShared o) : ℝ) * (d.dl / 2 ^ d.dk)
            = 2 * d.dl * l1 (dropShared o) / 2 ^ d.dk := by ring
        rw [this]; linarith

/-! ### All heads, all coordinates -/

def Hd.zero : Hd := ⟨0, 0, 0, 0, 0⟩

theorem headsGo_spec (k : SV → ℕ → Bool) (ζ : ℕ → ℝ) (h0 : ℕ) (ds : List Hd) (Vs : List (List SV))
    (Ws : List (List Row)) (hV : Vs.length = ds.length) (hW : Ws.length = ds.length) (z : ℕ → ℝ)
    (hz : ∀ h < ds.length, |z h - ev (readMain (h0 + h) (ds.getD h Hd.zero).role
        (lin (nth (Vs.getD h [])) ((Ws.getD h []).headD []))) ζ| ≤
      ((readNoise (ds.getD h Hd.zero).role (lin (nth (Vs.getD h [])) ((Ws.getD h []).headD [])) +
        (if (ds.getD h Hd.zero).role = 0 then 0 else cdiv (2 * (ds.getD h Hd.zero).dl *
          l1 (dropShared (lin (nth (Vs.getD h [])) ((Ws.getD h []).headD []))))
          (2 ^ (ds.getD h Hd.zero).dk)) : ℕ) : ℝ))
    {X : ℝ} {t : SV} {m : ℕ} (hX : |X - ev t ζ| ≤ m) (h : headsGo k h0 ds Vs Ws t m = true) :
    ∃ t' m', k t' m' = true ∧ |X + ∑ h ∈ Finset.range ds.length, z h - ev t' ζ| ≤ (m' : ℕ) := by
  induction ds generalizing h0 Vs Ws z X t m with
  | nil =>
    refine ⟨t, m, ?_, by simpa using hX⟩
    cases Vs <;> cases Ws <;> simpa [headsGo] using h
  | cons d ds ih =>
    cases Vs with
    | nil => simp at hV
    | cons V Vs =>
      cases Ws with
      | nil => simp at hW
      | cons W Ws =>
        unfold headsGo at h
        simp only [Bool.cond_eq_ite, Nat.beq_eq] at h
        have hz0 := hz 0 (by simp)
        simp only [List.getD_cons_zero, add_zero] at hz0
        have hX' : |X + z 0 - ev (add (readMain h0 d.role (lin (nth V) (W.headD []))) t) ζ| ≤
            ((m + (readNoise d.role (lin (nth V) (W.headD [])) + (if d.role = 0 then 0 else
              cdiv (2 * d.dl * l1 (dropShared (lin (nth V) (W.headD [])))) (2 ^ d.dk))) : ℕ) : ℝ) := by
          rw [ev_add, Nat.cast_add]
          calc _ = |(X - ev t ζ) + (z 0 - ev (readMain h0 d.role (lin (nth V) (W.headD []))) ζ)| := by
                congr 1; ring
            _ ≤ _ := (abs_add_le _ _).trans (add_le_add hX hz0)
        obtain ⟨t', m', a1, a2⟩ := ih (Nat.succ h0) Vs Ws (by simpa using hV)
          (by simpa using hW) (fun h => z (h + 1)) (fun h hh => by
            rw [show Nat.succ h0 + h = h0 + (h + 1) by omega]
            simpa using hz (h + 1) (by simpa using hh)) hX' h
        refine ⟨t', m', a1, ?_⟩
        rw [List.length_cons, Finset.sum_range_succ', add_comm (∑ _ ∈ _, _), ← add_assoc]
        exact a2

theorem attnGo_spec {den2 : ℕ} {s F : Tab} {hd : List Hd} {Vs : List (List SV)} {m c : ℕ}
    {Ws : List (List Row)} (h : attnGo den2 s F hd Vs m c Ws = true) (i : ℕ) (hi : i < m) :
    headsGo (fun t n => Nat.ble (Nat.add n (l1 t)) (F.at (c + i)).2) 0 hd Vs (Ws.map (List.drop i))
      (add (smul den2 (full 8 s (c + i))) (neg (F.at (c + i)).1)) 0 = true ∧
    ∀ p ∈ (F.at (c + i)).1, p.1 % 16 ≠ 9 := by
  induction m generalizing c Ws i with
  | zero => omega
  | succ m ih =>
    unfold attnGo at h
    simp only [Bool.and_eq_true] at h
    cases i with
    | zero =>
      refine ⟨?_, fun p hp => by
        have := List.all_eq_true.mp h.1.2 p hp
        rw [Bool.not_eq_true', ← Bool.not_eq_true, Nat.beq_eq] at this; exact this⟩
      have : Ws.map (List.drop 0) = Ws := by
        rw [show (List.drop 0 : List Row → List Row) = id from rfl, List.map_id]
      rw [this]; exact h.1.1
    | succ i =>
      have := ih h.2 i (by omega)
      rw [show c + (i + 1) = Nat.succ c + i by omega]
      rw [List.map_map] at this
      have e : (List.drop i ∘ List.tail : List Row → List Row) = List.drop (i + 1) := by
        funext l; simp [List.drop_tail]
      rw [e] at this; exact this

/-- State certificate: coordinate `c` is `T c`, up to the recorded radius. -/
def Holds (N : Net) (S : ℕ) (T : Tab) (π ρ : Equiv.Perm (Fin n)) (κ : ℕ → ℝ)
    (x : Fin n → ℕ → ℝ) : Prop :=
  ∀ c < N.D, (∀ p ∈ (T.at c).1, p.1 % 16 ≤ 6) ∧
    ∀ i, |S * x i c - ev (T.at c).1 (lit π ρ κ i 0)| ≤ (T.at c).2

theorem Holds.noise {N : Net} {S : ℕ} {T : Tab} {π ρ : Equiv.Perm (Fin n)} {κ : ℕ → ℝ}
    {x : Fin n → ℕ → ℝ} (h : Holds N S T π ρ κ x) :
    ∃ ν : Fin n → ℕ → ℝ, (∀ i c, |ν i c| ≤ 1) ∧
      ∀ i, ∀ c < N.D, ∀ η : ℕ → ℕ → ℝ, η 8 = ν i →
        S * x i c = ev (full 8 T c) (lit π ρ κ i η) := by
  choose ν h1 h2 using fun i => exists_noise T (fun c => S * x i c) (lit π ρ κ i 0)
    (fun c hc => (h c hc).2 i)
  refine ⟨ν, h1, fun i c hc η hη => ?_⟩
  rw [ev_full, lit_err' c (by norm_num) (by norm_num), hη, h2 i c hc,
    ev_congr fun p hp => lit_low ((h c hc).1 p hp)]

/-- Shape of the attention matrices, as checked by `wfOK`. -/
structure Shape (N : Net) (h : ℕ) : Prop where
  lQ : (N.WQ.getD h []).length = N.E
  lK : (N.WK.getD h []).length = N.E
  lV : (N.WV.getD h []).length = N.E
  Q : ∀ e, ∀ p ∈ (N.WQ.getD h []).getD e [], p.1 < N.D
  K : ∀ e, ∀ p ∈ (N.WK.getD h []).getD e [], p.1 < N.D
  V : ∀ e, ∀ p ∈ (N.WV.getD h []).getD e [], p.1 < N.D

theorem walk_spec {α : Type} {f : ℕ → α → Bool} {i : ℕ} {l : List α} (h : walk f i l = true) (a : α) :
    ∀ j < l.length, f (i + j) (l.getD j a) = true := by
  induction l generalizing i with
  | nil => simp
  | cons x xs ih =>
    unfold walk at h
    rw [Bool.and_eq_true] at h
    intro j hj
    cases j with
    | zero => exact h.1
    | succ j =>
      have := ih h.2 j (by simpa using hj)
      rw [show i + (j + 1) = Nat.succ i + j by omega]; simpa using this

theorem att_out {N : Net} (hd : 0 < N.den) (S : ℕ) (a : Fin n → ℝ) (val : ℕ → Fin n → ℝ)
    (V : List SV) (μ : Fin n → ℕ → ℝ) (h : ∀ e j, N.den * S * val e j = ev (nth V e) (μ j)) (r : Row) :
    (N.den : ℝ) ^ 2 * S * N.dot r (fun e => ∑ j, a j * val e j) = ∑ j, a j * ev (lin (nth V) r) (μ j) := by
  have hd' : (N.den : ℝ) ≠ 0 := by positivity
  induction r with
  | nil => simp [Net.dot, lin]
  | cons p r ih =>
    have e1 : N.dot (p :: r) (fun e => ∑ j, a j * val e j)
        = (p.2 : ℝ) / N.den * (∑ j, a j * val p.1 j) + N.dot r (fun e => ∑ j, a j * val e j) := by
      simp [Net.dot]
    have e2 : ∀ j, ev (lin (nth V) (p :: r)) (μ j)
        = p.2 * (N.den * S * val p.1 j) + ev (lin (nth V) r) (μ j) := by
      intro j
      rw [ev_lin, ev_lin, h]; simp
    simp only [e1, mul_add, ih, e2, Finset.sum_add_distrib]
    congr 1
    rw [Finset.mul_sum, Finset.mul_sum]
    refine Finset.sum_congr rfl fun j _ => ?_
    field_simp

theorem attnOK_spec {N : Net} {S : ℕ} {s : Tab} {st : Step} (hd : 0 < N.den) (hS : 0 < S)
    (hn : n ≤ 2 ^ N.B) (sh : ∀ h < N.H, Shape N h) (hWV : N.WV.length = N.H) (hWO : N.WO.length = N.H)
    (ok : attnOK N S s st = true) {π ρ : Equiv.Perm (Fin n)} (hc : ∀ i, ρ (π i) = π (ρ i))
    {κ : ℕ → ℝ} (hκ : ∀ j, κ j = 1 ∨ κ j = -1) {x : Fin n → ℕ → ℝ} (hx : Holds N S s π ρ κ x) :
    ∃ ζ : Fin n → ℕ → ℕ → ℝ, (∀ i t c, |ζ i t c| ≤ 1) ∧
    ∀ c < N.D, (∀ p ∈ (st.F.at c).1, p.1 % 16 ≠ 9) ∧
      ∀ i, |(N.den : ℝ) ^ 2 * S * N.attn x i c - ev (st.F.at c).1 (lit π ρ κ i (ζ i))|
        ≤ (st.F.at c).2 := by
  unfold attnOK headsOK at ok
  rw [Bool.and_eq_true, Bool.and_eq_true, Bool.and_eq_true, Nat.beq_eq, Nat.ble_eq] at ok
  obtain ⟨⟨⟨hlen, h6⟩, hw⟩, hgo⟩ := ok
  obtain ⟨ν, hν, hxν⟩ := hx.noise
  set η : Fin n → ℕ → ℕ → ℝ := fun j _ c => ν j c with hηd
  have hη : ∀ i t c, |η i t c| ≤ 1 := fun i _ c => hν i c
  have hxη : ∀ i, ∀ c < N.D, S * x i c = ev (full 8 s c) (lit π ρ κ i (η i)) :=
    fun i c hc => hxν i c hc _ rfl
  set ζ : Fin n → ℕ → ℕ → ℝ := fun i t c =>
    if t = 8 then ν i c else ν (tgtItem π ρ (st.hd.getD (t - 10) Hd.zero).role i) c with hζd
  have hζ : ∀ i t c, |ζ i t c| ≤ 1 := by
    intro i t c; simp only [hζd]; split <;> exact hν _ _
  refine ⟨ζ, hζ, ?_⟩
  intro c hcD
  obtain ⟨g1, g2⟩ := attnGo_spec hgo c hcD
  rw [zero_add] at g1 g2
  refine ⟨g2, fun i => ?_⟩
  have hdr : (0 : ℝ) < N.den := by exact_mod_cast hd
  have hVl : (valueForms N s).length = st.hd.length := by simp [valueForms, hWV, hlen]
  have hWl : (N.WO.map (List.drop c)).length = st.hd.length := by simp [hWO, hlen]
  have hrow : ∀ h, ((N.WO.map (List.drop c)).getD h []).headD [] = (N.WO.getD h []).getD c [] := by
    intro h
    have : (N.WO.map (List.drop c)).getD h [] = (N.WO.getD h []).drop c := by
      rw [List.getD_eq_getElem?_getD, List.getD_eq_getElem?_getD, List.getElem?_map]
      cases N.WO[h]? <;> simp
    rw [this]
    simp only [List.headD_eq_head?_getD, List.head?_drop, List.getD_eq_getElem?_getD]
  have hform : ∀ h e, nth ((valueForms N s).getD h []) e
      = lin (full 8 s) ((N.WV.getD h []).getD e []) := by
    intro h e
    rw [nth_getD]
    unfold valueForms
    simp only [List.getD_eq_getElem?_getD, List.getElem?_map]
    cases N.WV[h]? with
    | none => simp [lin]
    | some W => simp only [Option.map_some, Option.getD_some, List.getElem?_map]; cases W[e]? <;> simp [lin]
  obtain ⟨t', m', a1, a2⟩ := headsGo_spec _ (lit π ρ κ i (ζ i)) 0 st.hd _ _ hVl hWl
    (fun h => (N.den : ℝ) ^ 2 * S * N.dot ((N.WO.getD h []).getD c [])
      fun e => ∑ j, N.att x h i j * N.value x h e j)
    (fun h hh => by
      have hh' : h < N.H := hlen ▸ hh
      have ok := walk_spec hw Hd.zero h hh
      rw [zero_add] at ok
      rw [zero_add h]
      rw [hrow, att_out hd S _ _ _ (fun j => lit π ρ κ j (η j)) (fun e j => by
        rw [hform]; exact dot_lin N hd _ _ _ (hxη j) _ ((sh h hh').V e))]
      exact head_read hd hS hn ok (sh h hh').lQ (sh h hh').lK (sh h hh').Q (sh h hh').K hc hκ hη hxη i
        (by omega) (fun _ => by funext c; simp only [hζd]; rw [ite_eq_right (by omega), Nat.add_sub_cancel_left]) _)
    (X := (N.den : ℝ) ^ 2 * S * x i c - ev (st.F.at c).1 (lit π ρ κ i (ζ i))) (by
      rw [ev_add, ev_neg, ev_smul, ← hxν i c hcD (ζ i) (by funext c; simp [hζd])]
      push_cast
      rw [show (N.den : ℝ) ^ 2 * S * x i c - ev (st.F.at c).1 (lit π ρ κ i (ζ i)) -
        ((N.den : ℝ) ^ 2 * (S * x i c) + -ev (st.F.at c).1 (lit π ρ κ i (ζ i))) = 0 by ring]
      simp) g1
  have hb := abs_ev_le t' (abs_lit (π := π) (ρ := ρ) (i := i) hκ (hζ i))
  have hle : ((m' : ℝ) + l1 t') ≤ (st.F.at c).2 := by
    have : m' + l1 t' ≤ (st.F.at c).2 := by simpa using a1
    exact_mod_cast this
  have e : (N.den : ℝ) ^ 2 * S * N.attn x i c - ev (st.F.at c).1 (lit π ρ κ i (ζ i))
      = ((N.den : ℝ) ^ 2 * S * x i c - ev (st.F.at c).1 (lit π ρ κ i (ζ i))
        + ∑ h ∈ Finset.range st.hd.length, (N.den : ℝ) ^ 2 * S * N.dot ((N.WO.getD h []).getD c [])
          (fun e => ∑ j, N.att x h i j * N.value x h e j) - ev t' (lit π ρ κ i (ζ i)))
        + ev t' (lit π ρ κ i (ζ i)) := by
    unfold Net.attn; rw [hlen, ← Finset.mul_sum]; ring
  rw [e]
  exact (abs_add_le _ _).trans ((add_le_add a2 hb).trans hle)

end PermPower
