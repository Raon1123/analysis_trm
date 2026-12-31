import PermPower.SoundAttn
import PermPower.SoundMlp

/-!
# Soundness of the certificate check

`check_sound`: if `check N w` evaluates to `true`, the network `N` computes `σ ^ k` for every
permutation `σ` of at most `2 ^ N.B` items and every `k < 2 ^ N.K`.
-/

namespace PermPower

variable {n : ℕ}

/-! ### The MLP of one loop -/

theorem hidGo_spec {one : ℤ} {F P : Tab} {m : ℕ} {ws : List Row} {bs : List ℤ}
    (h : hidGo one F P m ws bs = true) (i : ℕ) (hi : i < ws.length) :
    l1 (add (neg (P.at (m + i)).1) (add [(0, Int.mul one (bs.getD i 0))]
      (lin (full 9 F) (ws.getD i [])))) ≤ (P.at (m + i)).2 := by
  induction ws generalizing m bs i with
  | nil => simp at hi
  | cons w ws ih =>
    unfold hidGo at h
    simp only [Bool.and_eq_true, Nat.ble_eq] at h
    cases i with
    | zero => cases bs <;> exact h.1
    | succ i =>
      have := ih h.2 i (by simpa using hi)
      rw [show m + (i + 1) = Nat.succ m + i by omega]
      cases bs <;> simpa using this

/-- Literals after one loop. -/
theorem lit_next {K : ℕ} {π ρ : Equiv.Perm (Fin n)} {κ : ℕ → ℝ} (hK : κ K = -1) (i : Fin n)
    (η : ℕ → ℕ → ℝ) : Next K (lit π ρ κ i η)
      (lit (π * π) (if κ 0 = 1 then π * ρ else ρ) (fun j => κ (j + 1)) i 0) where
  one := lit_zero
  top := by
    intro v h0 h1 h2
    have h3 : ¬ v / 16 = 0 := by omega
    simp only [lit, h1, h3, ite_true, ite_false]
    rw [h2, Nat.sub_add_cancel (by omega), hK]
  bit := by
    intro v h0 h1 h2
    have h3 : ¬ v / 16 = 0 := by omega
    have h4 : (v + 16) % 16 = 0 := by omega
    have h5 : ¬ (v + 16) / 16 = 0 := by omega
    have h6 : (v + 16) / 16 - 1 = v / 16 - 1 + 1 := by omega
    simp only [lit, h1, h3, h4, h5, h6, ite_true, ite_false]
  x := by intro v h; rw [lit1 h, lit1 h]
  p := by
    intro v h
    rw [lit2 h, lit4 (by omega)]
    have : (v + 2) / 16 = v / 16 := by omega
    rw [this]; rfl
  r := by
    intro v h
    have e : lit π ρ κ i η 16 = κ 0 := by simp [lit]
    rw [e]
    constructor
    · intro h1
      rw [lit3 h, lit5 (by omega), ite_eq_left h1]
      have : (v + 2) / 16 = v / 16 := by omega
      rw [this]; rfl
    · intro h1
      rw [lit3 h, lit3 h, ite_eq_right h1]

theorem mlp_spec {N : Net} {S : ℕ} {dst : Tab} {st : Step} (hpos : 0 < n) (hd : 0 < N.den) (hS : 0 < S)
    (hWin : N.Win.length = N.M) (hWin' : ∀ m, ∀ p ∈ N.Win.getD m [], p.1 < N.D)
    (hWout : ∀ c, ∀ p ∈ N.Wout.getD c [], p.1 < N.M)
    (hh : hidOK N S st = true) (ho : outOK N S dst st = true)
    {π ρ : Equiv.Perm (Fin n)} {κ : ℕ → ℝ} (hκ : ∀ j, κ j = 1 ∨ κ j = -1) (hK : κ N.K = -1)
    {y : Fin n → ℕ → ℝ}
    (hy : ∃ ζ : Fin n → ℕ → ℕ → ℝ, (∀ i t c, |ζ i t c| ≤ 1) ∧
      ∀ c < N.D, (∀ p ∈ (st.F.at c).1, p.1 % 16 ≠ 9) ∧
      ∀ i, |(N.den : ℝ) ^ 2 * S * y i c - ev (st.F.at c).1 (lit π ρ κ i (ζ i))| ≤ (st.F.at c).2) :
    Holds N S dst (π * π) (if κ 0 = 1 then π * ρ else ρ) (fun j => κ (j + 1)) (N.mlp y) := by
  have hdr : (0 : ℝ) < N.den := by exact_mod_cast hd
  have hSr : (0 : ℝ) < S := by exact_mod_cast hS
  obtain ⟨ζ, hζ, hy⟩ := hy
  have key : ∀ i, ∀ c < N.D, (∀ p ∈ (dst.at c).1, p.1 % 16 ≤ 3) ∧
      |S * N.mlp y i c - ev (dst.at c).1 (lit (π * π) (if κ 0 = 1 then π * ρ else ρ)
        (fun j => κ (j + 1)) i 0)| ≤ (dst.at c).2 := by
    intro i c hc
    obtain ⟨η9, hη9, hyη⟩ := exists_noise st.F (fun c => (N.den : ℝ) ^ 2 * S * y i c)
      (lit π ρ κ i (ζ i)) (fun c hc => (hy c hc).2 i)
    set η : ℕ → ℕ → ℝ := fun t c => if t = 9 then η9 c else ζ i t c with hηd
    have hη : ∀ t c, |η t c| ≤ 1 := by
      intro t c; simp only [hηd]; split
      · exact hη9 c
      · exact hζ i t c
    have hF : ∀ c < N.D, (N.den : ℝ) ^ 2 * S * y i c = ev (full 9 st.F c) (lit π ρ κ i η) := by
      intro c hc
      have e9 : lit π ρ κ i η (16 * c + 9) = η9 c := by
        rw [lit_err' c (by norm_num) (by norm_num)]; simp [hηd]
      rw [ev_full, e9, ev_congr (μ := lit π ρ κ i (ζ i)) fun p hp => lit_congr fun _ => by
        funext c'; simp only [hηd]; rw [ite_eq_right ((hy c hc).1 p hp)]]
      exact hyη c hc
    have hν := abs_lit (π := π) (ρ := ρ) (i := i) hκ hη
    set pre : ℕ → ℝ := fun m => (N.den : ℝ) ^ 3 * S *
      ((N.bin.getD m 0 : ℝ) / N.den + N.dot (N.Win.getD m []) (y i)) with hpre
    have hP : ∀ m < N.M, |pre m - ev (st.P.at m).1 (lit π ρ κ i η)| ≤ (st.P.at m).2 := by
      intro m hm
      have h1 := hidGo_spec hh m (hWin ▸ hm)
      rw [zero_add] at h1
      have h2 := abs_ev_le (add (neg (st.P.at m).1) (add [(0, Int.mul (N.den ^ 2 * S : ℕ)
        (N.bin.getD m 0))] (lin (full 9 st.F) (N.Win.getD m [])))) hν
      rw [ev_add, ev_neg, ev_add, ← dot_lin N hd (full 9 st.F) (y i) _ hF _ (hWin' m)] at h2
      refine le_trans (le_of_eq ?_) (h2.trans (by exact_mod_cast h1))
      congr 1
      rw [ev_cons, ev_nil, lit_zero]
      have : ((Int.mul (N.den ^ 2 * S : ℕ) (N.bin.getD m 0) : ℤ) : ℝ)
          = N.den ^ 2 * S * (N.bin.getD m 0 : ℤ) := by
        show (((N.den ^ 2 * S : ℕ) * (N.bin.getD m 0) : ℤ) : ℝ) = _; push_cast; ring
      simp only [this, hpre]; field_simp; ring
    have hco := outGo_spec ho c hc
    rw [zero_add] at hco
    obtain ⟨t1, t2⟩ := coordOK_spec hco (by positivity) hν
      (fun v hv => lit_pm hκ hv) lit_zero (lit_next hK i η) pre
      (fun p hp => hP _ (hWout c p hp))
    refine ⟨t1, ?_⟩
    have hsc : (0 : ℝ) < (N.den ^ 4 * Lam : ℕ) := by
      have : 0 < Lam := by decide
      positivity
    have hsum : ∀ r : Row, (r.map fun p => (p.2 : ℝ) *
        (Lam * clampU ((N.den ^ 3 * S : ℕ) : ℝ) (pre p.1))).sum
        = (N.den : ℝ) ^ 4 * Lam * S * N.dot r (N.hid y i) := by
      intro r
      induction r with
      | nil => simp [Net.dot]
      | cons p r ih =>
        rw [List.map_cons, List.sum_cons, ih]
        have : clampU ((N.den ^ 3 * S : ℕ) : ℝ) (pre p.1) = (N.den : ℝ) ^ 3 * S * N.hid y i p.1 := by
          rw [hpre]; push_cast; rw [← clampU_scale (by positivity)]; rfl
        rw [this]
        simp only [Net.dot, List.map_cons, List.sum_cons]
        field_simp
    rw [hsum, ← hF c hc] at t2
    have e : (N.den ^ 2 * Lam : ℕ) * ((N.den : ℝ) ^ 2 * S * y i c)
        + (N.bout.getD c 0 : ℤ) * ((N.den ^ 3 * S : ℕ) * Lam)
        + (N.den : ℝ) ^ 4 * Lam * S * N.dot (N.Wout.getD c []) (N.hid y i)
        = (N.den ^ 4 * Lam : ℕ) * (S * N.mlp y i c) := by
      unfold Net.mlp; push_cast; field_simp
    rw [e, ← mul_sub, abs_mul, abs_of_pos hsc] at t2
    exact le_of_mul_le_mul_left t2 hsc
  intro c hc
  refine ⟨fun p hp => ?_, fun i => (key i c hc).2⟩
  have := (key ⟨0, hpos⟩ c hc).1 p hp
  omega

/-! ### Repeated squaring -/

/-- Bit `t + j` of `k`, as a sign. -/
noncomputable def bitAt (k t j : ℕ) : ℝ := sgn k (t + j)

theorem pow_step (σ : Equiv.Perm (Fin n)) (k t : ℕ) :
    σ ^ 2 ^ (t + 1) = σ ^ 2 ^ t * σ ^ 2 ^ t ∧
    σ ^ (k % 2 ^ (t + 1)) =
      if bitAt k t 0 = 1 then σ ^ 2 ^ t * σ ^ (k % 2 ^ t) else σ ^ (k % 2 ^ t) := by
  constructor
  · rw [← pow_add]; congr 1; ring
  · rw [Nat.mod_pow_succ]
    unfold bitAt sgn
    rw [add_zero, Nat.testBit_eq_decide_div_mod_eq]
    rcases Nat.mod_two_eq_zero_or_one (k / 2 ^ t) with h | h
    · rw [h]; norm_num
    · rw [h]; simp only [mul_one, decide_true, ite_true]; rw [← pow_add, add_comm]

/-- The state after `t` loops is described by table `T`. -/
def At (N : Net) (S : ℕ) (T : Tab) (σ : Equiv.Perm (Fin n)) (k t : ℕ) : Prop :=
  Holds N S T (σ ^ 2 ^ t) (σ ^ (k % 2 ^ t)) (bitAt k t) (N.step^[t] (N.embed σ k))

/-- Shape of the net. -/
structure WF (N : Net) : Prop where
  den : 0 < N.den
  T : N.T = N.K
  D : 3 * N.B + N.K ≤ N.D
  shape : ∀ h < N.H, Shape N h
  lWV : N.WV.length = N.H
  lWO : N.WO.length = N.H
  lWin : N.Win.length = N.M
  Win : ∀ m, ∀ p ∈ N.Win.getD m [], p.1 < N.D
  Wout : ∀ c, ∀ p ∈ N.Wout.getD c [], p.1 < N.M
  lWU : N.WU.length = N.B
  WU : ∀ b, ∀ p ∈ N.WU.getD b [], p.1 < N.D

theorem blt_iff {a b : ℕ} : Nat.blt a b = true ↔ a < b := by
  unfold Nat.blt; rw [Nat.ble_eq]; exact Iff.rfl

theorem wfOK_spec {N : Net} (h : wfOK N = true) : WF N := by
  unfold wfOK at h
  simp only [Bool.and_eq_true, Nat.beq_eq, Nat.ble_eq, List.all_eq_true] at h
  obtain ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨hd, hT⟩, _⟩, hD⟩, hQ⟩, hK⟩, hV⟩, hO⟩, hWin⟩, hWout⟩, hWU⟩ := h
  have mat : ∀ W : List (List Row), (W.length = N.H ∧ ∀ x ∈ W, x.length = N.E ∧ rowsBelow N.D x = true) →
      ∀ h < N.H, (W.getD h []).length = N.E ∧ ∀ e, ∀ p ∈ (W.getD h []).getD e [], p.1 < N.D := by
    intro W hW h hh
    have hl : h < W.length := hW.1 ▸ hh
    rw [List.getD_eq_getElem _ _ hl]
    exact ⟨(hW.2 _ (List.getElem_mem hl)).1, rowsBelow_getD (hW.2 _ (List.getElem_mem hl)).2⟩
  exact {
    den := blt_iff.mp hd
    T := hT
    D := hD
    shape := fun h hh => ⟨(mat _ hQ h hh).1, (mat _ hK h hh).1, (mat _ hV h hh).1,
      (mat _ hQ h hh).2, (mat _ hK h hh).2, (mat _ hV h hh).2⟩
    lWV := hV.1
    lWO := hO.1
    lWin := hWin.1
    Win := rowsBelow_getD hWin.2
    Wout := rowsBelow_getD hWout
    lWU := hWU.1
    WU := rowsBelow_getD hWU.2 }

theorem bitAt_pm (k t j : ℕ) : bitAt k t j = 1 ∨ bitAt k t j = -1 := sgn_or _ _

theorem step_spec {N : Net} {S : ℕ} {s dst : Tab} {st : Step} (hpos : 0 < n) (wf : WF N) (hS : 0 < S)
    (hn : n ≤ 2 ^ N.B) (ok : stepOK N S s dst st = true) {σ : Equiv.Perm (Fin n)} {k t : ℕ}
    (hk : k < 2 ^ N.K) (h : At N S s σ k t) : At N S dst σ k (t + 1) := by
  unfold stepOK at ok
  rw [Bool.and_eq_true, Bool.and_eq_true] at ok
  obtain ⟨⟨ha, hh⟩, ho⟩ := ok
  unfold At at h ⊢
  have hy := attnOK_spec wf.den hS hn wf.shape wf.lWV wf.lWO ha (fun i => by
    rw [← Equiv.Perm.mul_apply, ← Equiv.Perm.mul_apply, ← pow_add, ← pow_add, add_comm])
    (bitAt_pm k t) h
  have hK : bitAt k t N.K = -1 := by
    unfold bitAt sgn
    rw [Nat.testBit_lt_two_pow (hk.trans_le (Nat.pow_le_pow_right (by norm_num) (by omega)))]
    simp
  have := mlp_spec hpos wf.den hS wf.lWin wf.Win wf.Wout hh ho (bitAt_pm k t) hK hy
  rw [Function.iterate_succ_apply', (pow_step σ k t).1, (pow_step σ k t).2]
  have e : bitAt k (t + 1) = fun j => bitAt k t (j + 1) := by
    funext j; unfold bitAt; congr 1; omega
  rw [e]; exact this

theorem initGo_spec {B K S : ℕ} {s : Tab} {m c : ℕ} (h : initGo B K S s m c = true) (i : ℕ)
    (hi : i < m) : l1 (add (smul S (initLit B K (c + i))) (neg (s.at (c + i)).1)) ≤ (s.at (c + i)).2 ∧
      ∀ p ∈ (s.at (c + i)).1, p.1 % 16 ≤ 6 := by
  induction m generalizing c i with
  | zero => omega
  | succ m ih =>
    unfold initGo at h
    simp only [Bool.and_eq_true, Nat.ble_eq, List.all_eq_true] at h
    cases i with
    | zero => exact h.1
    | succ i =>
      have := ih h.2 i (by omega)
      rw [show c + (i + 1) = Nat.succ c + i by omega]; exact this

theorem initLit_spec (N : Net) (σ : Equiv.Perm (Fin n)) (k : ℕ) (i : Fin n) (c : ℕ) :
    ev (initLit N.B N.K c) (lit (σ ^ 2 ^ 0) (σ ^ (k % 2 ^ 0)) (bitAt k 0) i 0) = N.embed σ k i c := by
  unfold initLit Net.embed
  simp only [Bool.cond_eq_ite, blt_iff]
  split
  · rw [ev_cons, ev_nil, lit1 (by omega)]
    have : (16 * c + 1) / 16 = c := by omega
    rw [this]; simp
  split
  · rw [ev_cons, ev_nil, lit2 (by omega)]
    have : (16 * (c - N.B) + 2) / 16 = c - N.B := by omega
    rw [this]; simp
  split
  · rw [ev_cons, ev_nil, lit3 (by omega)]
    have : (16 * (c - 2 * N.B) + 3) / 16 = c - 2 * N.B := by omega
    rw [this]; simp [Nat.mod_one]
  split
  · rw [ev_cons, ev_nil]
    have h1 : 16 * (c - 3 * N.B + 1) % 16 = 0 := by omega
    have h2 : 16 * (c - 3 * N.B + 1) / 16 = c - 3 * N.B + 1 := by omega
    simp [lit, h1, h2, bitAt]
  · rfl

theorem init_spec {N : Net} {S : ℕ} {s : Tab} (h : initGo N.B N.K S s N.D 0 = true)
    (σ : Equiv.Perm (Fin n)) (k : ℕ) : At N S s σ k 0 := by
  intro c hc
  obtain ⟨h1, h2⟩ := initGo_spec h c hc
  rw [zero_add] at h1 h2
  refine ⟨h2, fun i => ?_⟩
  have h3 := abs_ev_le (add (smul S (initLit N.B N.K c)) (neg (s.at c).1))
    (abs_lit (π := σ ^ 2 ^ 0) (ρ := σ ^ (k % 2 ^ 0)) (i := i) (η := 0)
      (bitAt_pm k 0) (by simp))
  rw [ev_add, ev_smul, ev_neg, initLit_spec] at h3
  refine le_trans (le_of_eq ?_) (h3.trans (by exact_mod_cast h1))
  rw [Function.iterate_zero_apply]; push_cast; rw [sub_eq_add_neg]

/-! ### Readout -/

theorem readGo_spec {s : Tab} {b : ℕ} {ws : List Row} (h : readGo s b ws = true) (i : ℕ)
    (hi : i < ws.length) : ((l1 (lin (full 8 s) (ws.getD i [])) + 1 : ℕ) : ℤ)
      ≤ 2 * coef (16 * (b + i) + 3) (lin (full 8 s) (ws.getD i [])) := by
  induction ws generalizing b i with
  | nil => simp at hi
  | cons w ws ih =>
    unfold readGo at h
    simp only [Bool.and_eq_true, ile_iff] at h
    cases i with
    | zero => exact h.1
    | succ i =>
      have := ih h.2 i (by simpa using hi)
      rw [show b + (i + 1) = Nat.succ b + i by omega]; simpa using this

theorem read_correct {N : Net} {S : ℕ} {s : Tab} (wf : WF N) (hS : 0 < S) (hn : n ≤ 2 ^ N.B)
    (h : readGo s 0 N.WU = true) {σ : Equiv.Perm (Fin n)} {k : ℕ} (hk : k < 2 ^ N.K)
    (hx : At N S s σ k N.T) : N.Correct σ k := by
  intro i j hj
  have hdr : (0 : ℝ) < N.den := by exact_mod_cast wf.den
  have hSr : (0 : ℝ) < S := by exact_mod_cast hS
  obtain ⟨ν, hν', hxν⟩ := Holds.noise hx
  set η : Fin n → ℕ → ℕ → ℝ := fun j _ c => ν j c with hηd
  have hη : ∀ i t c, |η i t c| ≤ 1 := fun i _ c => hν' i c
  have hxη : ∀ i, ∀ c < N.D, S * N.step^[N.T] (N.embed σ k) i c = _ :=
    fun i c hc => hxν i c hc (η i) rfl
  have hρ : σ ^ (k % 2 ^ N.T) = σ ^ k := by rw [wf.T, Nat.mod_eq_of_lt hk]
  set t := (σ ^ k) i with ht
  have hz : ∀ b < N.B, 0 < sgn t b * N.dot (N.WU.getD b []) (N.run σ k i) := by
    intro b hb
    have h1 := readGo_spec h b (wf.lWU ▸ hb)
    rw [zero_add] at h1
    have h2 := dot_lin N wf.den _ _ _ (hxη i) _ (wf.WU b)
    have hν := abs_lit (π := σ ^ 2 ^ N.T) (ρ := σ ^ (k % 2 ^ N.T)) (i := i)
      (bitAt_pm k N.T) (hη i)
    have e : lit (σ ^ 2 ^ N.T) (σ ^ (k % 2 ^ N.T)) (bitAt k N.T) i (η i) (16 * b + 3) = sgn t b := by
      rw [lit3 (by omega), hρ]
      have : (16 * b + 3) / 16 = b := by omega
      rw [this]
    have h3 := coef_le (16 * b + 3) (lin (full 8 s) (N.WU.getD b [])) hν (by rw [e]; exact sgn_sq _ _)
    rw [e, ← h2] at h3
    have h4 : (l1 (lin (full 8 s) (N.WU.getD b [])) : ℝ) + 1
        ≤ 2 * (coef (16 * b + 3) (lin (full 8 s) (N.WU.getD b [])) : ℤ) := by exact_mod_cast h1
    have h5 : 0 < (N.den * S : ℝ) * (sgn t b * N.dot (N.WU.getD b []) (N.run σ k i)) := by
      have : (N.den * S : ℝ) * (sgn t b * N.dot (N.WU.getD b []) (N.run σ k i))
        = sgn t b * (N.den * S * N.dot (N.WU.getD b []) (N.step^[N.T] (N.embed σ k) i)) := by
        unfold Net.run; ring
      rw [this]; linarith
    exact (mul_pos_iff_of_pos_left (by positivity)).mp h5
  have hle : ∀ b < N.B, sgn j b * N.dot (N.WU.getD b []) (N.run σ k i)
      ≤ sgn t b * N.dot (N.WU.getD b []) (N.run σ k i) ∧ (sgn j b ≠ sgn t b →
      sgn j b * N.dot (N.WU.getD b []) (N.run σ k i) < sgn t b * N.dot (N.WU.getD b []) (N.run σ k i)) := by
    intro b hb
    have h0 := hz b hb
    rcases sgn_or j b with a | a <;> rcases sgn_or t b with c | c <;> rw [c] at h0 <;> rw [a, c] <;>
      constructor <;> first | linarith | (intro; linarith) | (intro h; exact absurd rfl h)
  have hex : ∃ b < N.B, sgn j b ≠ sgn t b := by
    by_contra hcon
    push Not at hcon
    apply hj
    apply Fin.ext
    apply Nat.eq_of_testBit_eq
    intro b
    by_cases hb : b < N.B
    · have := hcon b hb
      clear hle hz hj ht
      generalize (j : ℕ) = a at this ⊢
      generalize (t : ℕ) = c at this ⊢
      unfold sgn at this
      cases h1 : a.testBit b <;> cases h2 : c.testBit b <;> rw [h1, h2] at this <;>
        (exfalso; norm_num at this)
    · have hp : 2 ^ N.B ≤ 2 ^ b := Nat.pow_le_pow_right (by norm_num) (by omega)
      rw [Nat.testBit_lt_two_pow (j.2.trans_le (hn.trans hp)),
        Nat.testBit_lt_two_pow (t.2.trans_le (hn.trans hp))]
  obtain ⟨b, hb, hne⟩ := hex
  unfold Net.logit
  exact Finset.sum_lt_sum (fun b hb => (hle b (Finset.mem_range.mp hb)).1)
    ⟨b, Finset.mem_range.mpr hb, (hle b hb).2 hne⟩

/-! ### All loops -/

theorem chain_spec {N : Net} {S : ℕ} {loop : Option Step} (hpos : 0 < n) (wf : WF N) (hS : 0 < S)
    (hn : n ≤ 2 ^ N.B) {σ : Equiv.Perm (Fin n)} {k : ℕ} (hk : k < 2 ^ N.K) (l : List Step) (s : Tab)
    (t j : ℕ) (hj : j + t = N.T) (hs : At N S s σ k j) (h : chain N S loop s l t = true) :
    N.Correct σ k := by
  induction l generalizing s t j with
  | nil =>
    unfold chain at h
    rw [Bool.and_eq_true] at h
    refine read_correct wf hS hn h.1 hk ?_
    have h2 := h.2
    cases loop with
    | none =>
      have : t = 0 := by simpa using h2
      subst this; rw [← hj]; exact hs
    | some st =>
      have h3 : stepOK N S s s st = true := h2
      rw [← hj]
      clear hj h h2
      induction t with
      | zero => exact hs
      | succ t ih => exact step_spec hpos wf hS hn h3 hk ih
  | cons st l ih =>
    unfold chain at h
    simp only [Bool.and_eq_true] at h
    have ht : 0 < t := blt_iff.mp h.1.2
    exact ih st.dst (Nat.pred t) (j + 1) (by rw [Nat.pred_eq_sub_one]; omega)
      (step_spec hpos wf hS hn h.1.1 hk hs) h.2

/-- **Soundness.** If the certificate check evaluates to `true`, the network is right on every
permutation of at most `2 ^ N.B` items and every power below `2 ^ N.K`. -/
theorem check_sound (N : Net) (w : Witness) (h : check N w = true) :
    ∀ n ≤ 2 ^ N.B, ∀ (σ : Equiv.Perm (Fin n)) (k : ℕ), k < 2 ^ N.K → N.Correct σ k := by
  intro n hn σ k hk
  unfold check at h
  simp only [Bool.and_eq_true] at h
  have hS : 0 < w.S := blt_iff.mp h.1.1.2
  rcases Nat.eq_zero_or_pos n with rfl | hpos
  · exact fun i => i.elim0
  exact chain_spec hpos (wfOK_spec h.1.1.1) hS hn hk _ _ N.T 0 (by simp) (init_spec h.1.2 σ k) h.2

end PermPower
