import PermPower.Sound
import PermPower.CertLoad

/-!
# Evaluating the check in pieces

    prove_check ok net cert

proves `ok : check net cert = true` for constants declared by `load_net` and `load_cert`, and
`ok.correct : ∀ n ≤ 2 ^ net.B, ∀ σ k, k < 2 ^ net.K → net.Correct σ k`, its consequence by
`check_sound` (declared here because elaborating that application by hand unfolds the net). The check
is cut into blocks of coordinates, each evaluated by the kernel as a theorem of its own, which keeps
time and memory per theorem small; `ok` puts them together with the lemmas below.
-/

namespace PermPower

variable {N : Net} {S : ℕ}

noncomputable def outBlk (N : Net) (S : ℕ) (dst : Tab) (st : Step) (a m : ℕ) : Bool :=
  outGo (coordOK N.K (N.den ^ 3 * S) (N.den ^ 4 * Lam) (N.den ^ 2 * Lam) st.F st.P dst)
    m a (N.Wout.drop a) (N.bout.drop a) (st.act.drop a)

noncomputable def attnBlk (N : Net) (s : Tab) (st : Step) (a m : ℕ) : Bool :=
  attnGo (N.den ^ 2) s st.F st.hd (valueForms N s) m a (N.WO.map (List.drop a))

noncomputable def hidBlk (N : Net) (S : ℕ) (st : Step) (a m : ℕ) : Bool :=
  hidGo (N.den ^ 2 * S : ℕ) st.F st.P a ((N.Win.drop a).take m) (N.bin.drop a)

theorem outGo_join {f : ℕ → Row → ℤ → ℕ × List ℕ → Bool} {a b c : ℕ} {ws : List Row} {bs : List ℤ}
    {ks : List (ℕ × List ℕ)} (h1 : outGo f a c ws bs ks = true)
    (h2 : outGo f b (c + a) (ws.drop a) (bs.drop a) (ks.drop a) = true) :
    outGo f (a + b) c ws bs ks = true := by
  induction a generalizing c ws bs ks with
  | zero => simpa using h2
  | succ a ih =>
    rw [show a + 1 + b = (a + b) + 1 by omega]
    unfold outGo at h1 ⊢
    rw [Bool.and_eq_true] at h1 ⊢
    refine ⟨h1.1, ih h1.2 ?_⟩
    simp only [List.drop_tail]
    rw [show Nat.succ c + a = c + (a + 1) by omega]; exact h2

theorem outBlk_join {dst : Tab} {st : Step} {a m m' : ℕ} (h1 : outBlk N S dst st a m = true)
    (h2 : outBlk N S dst st (a + m) m' = true) : outBlk N S dst st a (m + m') = true := by
  unfold outBlk at *
  exact outGo_join h1 (by simpa only [List.drop_drop] using h2)

theorem attnGo_join {den2 : ℕ} {s F : Tab} {hd : List Hd} {Vs : List (List SV)} {a b c : ℕ}
    {Ws : List (List Row)} (h1 : attnGo den2 s F hd Vs a c Ws = true)
    (h2 : attnGo den2 s F hd Vs b (c + a) (Ws.map (List.drop a)) = true) :
    attnGo den2 s F hd Vs (a + b) c Ws = true := by
  induction a generalizing c Ws with
  | zero =>
    rw [show (List.drop 0 : List Row → List Row) = id from rfl, List.map_id] at h2
    simpa using h2
  | succ a ih =>
    rw [show a + 1 + b = (a + b) + 1 by omega]
    unfold attnGo at h1 ⊢
    simp only [Bool.and_eq_true] at h1 ⊢
    refine ⟨h1.1, ih h1.2 ?_⟩
    rw [List.map_map, show (List.drop a ∘ List.tail : List Row → List Row) = List.drop (a + 1) by
      funext l; simp [List.drop_tail], show Nat.succ c + a = c + (a + 1) by omega]
    exact h2

theorem attnBlk_join {s : Tab} {st : Step} {a m m' : ℕ} (h1 : attnBlk N s st a m = true)
    (h2 : attnBlk N s st (a + m) m' = true) : attnBlk N s st a (m + m') = true := by
  unfold attnBlk at *
  refine attnGo_join h1 ?_
  rw [List.map_map, show (List.drop m ∘ List.drop a : List Row → List Row) = List.drop (a + m) by
    funext l; simp [List.drop_drop]]
  exact h2

theorem hidGo_join {one : ℤ} {F P : Tab} {c : ℕ} {ws ws' : List Row} {bs : List ℤ}
    (h1 : hidGo one F P c ws bs = true)
    (h2 : hidGo one F P (c + ws.length) ws' (bs.drop ws.length) = true) :
    hidGo one F P c (ws ++ ws') bs = true := by
  induction ws generalizing c bs with
  | nil => simpa using h2
  | cons w ws ih =>
    rw [List.cons_append]
    unfold hidGo at h1 ⊢
    simp only [Bool.and_eq_true] at h1 ⊢
    refine ⟨h1.1, ih h1.2 ?_⟩
    rw [List.drop_tail, show Nat.succ c + ws.length = c + (ws.length + 1) by omega]; exact h2

theorem hidGo_nil {one : ℤ} {F P : Tab} {c : ℕ} {bs : List ℤ} : hidGo one F P c [] bs = true := by
  unfold hidGo; rfl

theorem hidBlk_join {st : Step} {a m m' : ℕ} (h1 : hidBlk N S st a m = true)
    (h2 : hidBlk N S st (a + m) m' = true) : hidBlk N S st a (m + m') = true := by
  unfold hidBlk at *
  rw [List.take_add, List.drop_drop]
  refine hidGo_join h1 ?_
  rw [List.drop_drop]
  by_cases hl : m ≤ (N.Win.drop a).length
  · rw [List.length_take, min_eq_left hl]; exact h2
  · rw [show List.drop (a + m) N.Win = [] by
      apply List.drop_eq_nil_of_le; rw [List.length_drop] at hl; omega, List.take_nil]
    exact hidGo_nil

/-- One loop, from its pieces. -/
theorem stepOK_of {s dst : Tab} {st : Step} {m : ℕ} (hh : headsOK N S s st.hd = true)
    (ha : attnBlk N s st 0 N.D = true) (hm : Nat.ble N.Win.length m = true)
    (hi : hidBlk N S st 0 m = true) (ho : outBlk N S dst st 0 N.D = true) :
    stepOK N S s dst st = true := by
  unfold stepOK attnOK hidOK outOK
  unfold attnBlk at ha
  unfold hidBlk at hi
  unfold outBlk at ho
  rw [show (List.drop 0 : List Row → List Row) = id from rfl, List.map_id] at ha
  rw [List.drop_zero, List.drop_zero, List.take_of_length_le (Nat.le_of_ble_eq_true hm)] at hi
  rw [List.drop_zero, List.drop_zero, List.drop_zero] at ho
  simp only [Bool.and_eq_true]
  exact ⟨⟨⟨hh, ha⟩, hi⟩, ho⟩

theorem chain_cons {loop : Option Step} {s : Tab} {st : Step} {r : List Step} {t : ℕ}
    (h : stepOK N S s st.dst st = true) (ht : Nat.blt 0 t = true)
    (hr : chain N S loop st.dst r (Nat.pred t) = true) : chain N S loop s (st :: r) t = true := by
  unfold chain; simp only [Bool.and_eq_true]; exact ⟨⟨h, ht⟩, hr⟩

theorem chain_loop {s : Tab} {st : Step} {t : ℕ} (h : readGo s 0 N.WU = true)
    (hs : stepOK N S s s st = true) : chain N S (some st) s [] t = true := by
  unfold chain; simp only [Bool.and_eq_true]; exact ⟨h, hs⟩

theorem chain_end {s : Tab} {t : ℕ} (h : readGo s 0 N.WU = true) (ht : Nat.beq t 0 = true) :
    chain N S none s [] t = true := by
  unfold chain; simp only [Bool.and_eq_true]; exact ⟨h, ht⟩

theorem check_of {w : Witness} (h1 : wfOK N = true) (h2 : Nat.blt 0 w.S = true)
    (h3 : initGo N.B N.K w.S w.st0 N.D 0 = true)
    (h4 : chain N w.S w.loop w.st0 w.steps N.T = true) : check N w = true := by
  unfold check; simp only [Bool.and_eq_true]; exact ⟨⟨⟨h1, h2⟩, h3⟩, h4⟩

/-! ### The command -/

open Lean Elab Command Meta

/-- Number of coordinates (or hidden units) per theorem. -/
register_option permpower.block : Nat := {
  defValue := 4
  descr := "coordinates per kernel-evaluated theorem in `prove_check`" }

syntax (name := proveCheck) "prove_check " ident ident ident : command

@[command_elab proveCheck] def elabProveCheck : CommandElab := fun stx => liftTermElabM do
  let nm := (← getCurrNamespace) ++ stx[1].getId
  let net ← realizeGlobalConstNoOverload stx[2]
  let cert ← realizeGlobalConstNoOverload stx[3]
  let blk := permpower.block.get (← getOptions)
  let env ← getEnv
  let N := mkConst net
  let nat (e : Expr) : MetaM ℕ := do
    match Kernel.whnf env {} e with
    | .ok (.lit (.natVal n)) => return n
    | _ => throwError "not a numeral: {e}"
  let lit (n : ℕ) : Expr := .lit (.natVal n)
  let S := lit (← nat (mkApp (mkConst ``Witness.S) (mkConst cert)))
  let D ← nat (mkApp (mkConst ``Net.D) N)
  let M ← nat (← mkAppM ``List.length #[mkApp (mkConst ``Net.Win) N])
  let tt := mkConst ``Bool.true
  let add (n : Name) (type value : Expr) : MetaM Expr := do
    withOptions (Elab.async.set · false) do
      let t : TheoremVal := { name := n, levelParams := [], type, value }
      try addDecl (.thmDecl t)
      catch e => throwError "the kernel does not accept '{n}': this part of the check is false, or ran out of memory (then lower `permpower.block`)\n{((← e.toMessageData.toString).take 200).toString}"
    return mkConst n
  let eval (n : Name) (b : Expr) : MetaM Expr := do
    add n (mkApp3 (mkConst ``Eq [1]) (mkConst ``Bool) b tt) (mkApp2 (mkConst ``Eq.refl [1]) (mkConst ``Bool) tt)
  let blocks (n : Name) (total size : ℕ) (f : Expr → Expr → Expr) (join : Expr → Expr → Expr → Expr → Expr → MetaM Expr) :
      MetaM Expr := do
    let mut acc := none
    let mut a := 0
    while a < total do
      let m := min size (total - a)
      let h ← eval (n ++ .mkSimple s!"from{a}") (f (lit a) (lit m))
      acc := some (← match acc with | none => pure h | some p => join (lit 0) (lit a) (lit m) p h)
      a := a + m
    return acc.get!
  let step (n : Name) (s dst st : Expr) : MetaM Expr := do
    let t0 ← IO.monoMsNow
    let hh ← eval (n ++ `heads) (mkApp4 (mkConst ``headsOK) N S s (mkApp (mkConst ``Step.hd) st))
    let ha ← blocks (n ++ `attn) D (4 * blk) (fun a m => mkAppN (mkConst ``attnBlk) #[N, s, st, a, m])
      (fun z a m p h => return mkAppN (mkConst ``attnBlk_join) #[N, s, st, z, a, m, p, h])
    let t1 ← IO.monoMsNow
    let hi ← blocks (n ++ `hidden) (max M 1) (4 * blk) (fun a m => mkAppN (mkConst ``hidBlk) #[N, S, st, a, m])
      (fun z a m p h => return mkAppN (mkConst ``hidBlk_join) #[N, S, st, z, a, m, p, h])
    let t2 ← IO.monoMsNow
    let ho ← blocks (n ++ `out) D blk (fun a m => mkAppN (mkConst ``outBlk) #[N, S, dst, st, a, m])
      (fun z a m p h => return mkAppN (mkConst ``outBlk_join) #[N, S, dst, st, z, a, m, p, h])
    let t3 ← IO.monoMsNow
    logInfo m!"{n}: attention {t1 - t0} ms, hidden units {t2 - t1} ms, outputs {t3 - t2} ms"
    add (n ++ `ok) (mkApp3 (mkConst ``Eq [1]) (mkConst ``Bool) (mkAppN (mkConst ``stepOK) #[N, S, s, dst, st]) tt)
      (mkAppN (mkConst ``stepOK_of) #[N, S, s, dst, st, lit (max M 1), hh, ha,
        mkApp2 (mkConst ``Eq.refl [1]) (mkConst ``Bool) tt, hi, ho])
  let wf ← eval (nm ++ `shape) (mkApp (mkConst ``wfOK) N)
  let st0 := mkConst (cert ++ `st0)
  let init ← eval (nm ++ `init) (mkAppN (mkConst ``initGo)
    #[mkApp (mkConst ``Net.B) N, mkApp (mkConst ``Net.K) N, S, st0, lit D, lit 0])
  -- the first loops, then the last one
  let mut sts := #[]
  while env.contains (cert ++ .mkSimple s!"step{sts.size}") do
    sts := sts.push (cert ++ .mkSimple s!"step{sts.size}")
  let mut s := st0
  let mut oks := #[]
  for c in sts do
    let dst := mkConst (c ++ `dst)
    oks := oks.push (← step (nm ++ c.componentsRev.head!) s dst (mkConst c))
    s := dst
  let read ← eval (nm ++ `readout) (mkApp3 (mkConst ``readGo) s (lit 0) (mkApp (mkConst ``Net.WU) N))
  let T ← nat (mkApp (mkConst ``Net.T) N)
  let refl := mkApp2 (mkConst ``Eq.refl [1]) (mkConst ``Bool) tt
  let hasLoop := env.contains (cert ++ `loop)
  let loopE := if hasLoop then mkApp2 (mkConst ``Option.some [0]) (mkConst ``Step) (mkConst (cert ++ `loop))
    else mkApp (mkConst ``Option.none [0]) (mkConst ``Step)
  let stepT := mkConst ``Step
  let mut rest := mkApp (mkConst ``List.nil [0]) stepT
  let mut pf ← if hasLoop then do
      let h ← step (nm ++ `loop) s s (mkConst (cert ++ `loop))
      pure (mkAppN (mkConst ``chain_loop) #[N, S, s, mkConst (cert ++ `loop), lit (T - sts.size), read, h])
    else pure (mkAppN (mkConst ``chain_end) #[N, S, s, lit (T - sts.size), read, refl])
  for i in (List.range sts.size).reverse do
    let from_ := if i = 0 then st0 else mkConst (sts[i - 1]! ++ `dst)
    let c := mkConst sts[i]!
    pf := mkAppN (mkConst ``chain_cons) #[N, S, loopE, from_, c, rest, lit (T - i), oks[i]!, refl, pf]
    rest := mkApp3 (mkConst ``List.cons [0]) stepT c rest
  let ok ← add nm (mkApp3 (mkConst ``Eq [1]) (mkConst ``Bool) (mkApp2 (mkConst ``check) N (mkConst cert)) tt)
    (mkAppN (mkConst ``check_of) #[N, mkConst cert, wf, refl, init, pf])
  -- the instance of `check_sound` for this net
  let args := #[N, mkConst cert, ok]
  let type ← instantiateForall (← getConstInfo ``check_sound).type args
  discard <| add (nm ++ `correct) type (mkAppN (mkConst ``check_sound) args)

end PermPower
