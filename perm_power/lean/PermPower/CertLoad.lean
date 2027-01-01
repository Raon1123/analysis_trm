import Lean
import PermPower.Check

/-!
# Loading a certificate file written by `mkcert.py`

    load_cert cert "path"

declares `cert : Witness` (built from the constants `cert.st0`, `cert.step0`, `cert.step0.F`, ...,
`cert.loop`). Nothing here has to be trusted: a wrong certificate can only make `check` false.
A relative path is looked up from the directory of the Lean source file.
-/

namespace PermPower.CertLoad

open Lean Elab Command

/-- Reader over the integers of the file. -/
abbrev Rd := StateT ℕ (ReaderT (Array Int) (Except String))

def int : Rd Int := do
  let i ← get
  match (← read)[i]? with
  | some z => set (i + 1); return z
  | none => throw "certificate file ends too early"

def nat : Rd Nat := do
  let z ← int
  if z < 0 then throw "negative number where a natural number was expected"
  return z.toNat

def many {α : Type} (r : Rd α) : Rd (Array α) := do
  let n ← nat
  let mut a := #[]
  for _ in [0:n] do a := a.push (← r)
  return a

def natT : Expr := .const ``Nat []
def intT : Expr := .const ``Int []
def prodT (a b : Expr) : Expr := mkApp2 (.const ``Prod [0, 0]) a b
def listT (a : Expr) : Expr := .app (.const ``List [0]) a
def natE (n : Nat) : Expr := .lit (.natVal n)
def intE : Int → Expr
  | .ofNat n => .app (.const ``Int.ofNat []) (natE n)
  | .negSucc n => .app (.const ``Int.negSucc []) (natE n)
def pairE (a b x y : Expr) : Expr := mkApp4 (.const ``Prod.mk [0, 0]) a b x y
def listE (t : Expr) (xs : Array Expr) : Expr :=
  xs.foldr (fun x r => mkApp3 (.const ``List.cons [0]) t x r) (.app (.const ``List.nil [0]) t)

def entT : Expr := prodT natT intT
def svT : Expr := listT entT
def fmT : Expr := prodT svT natT

def svE : Rd Expr := return listE entT (← many do return pairE natT intT (natE (← nat)) (intE (← int)))
def fmE : Rd Expr := do let f ← svE; return pairE svT natT f (natE (← nat))

partial def trE (xs : Array Expr) : Expr :=
  match xs[0]? with
  | none => .app (.const ``Tr.nil []) fmT
  | some a =>
    let part (s : Nat) := (Array.range (xs.size / 2 + 1)).filterMap fun i => xs[2 * i + s]?
    mkApp4 (.const ``Tr.node []) fmT a (trE (part 1)) (trE (part 2))

def tabE : Rd Expr := return trE (← many fmE)

def hdE : Rd Expr := do
  let mut e := .const ``Hd.mk []
  for _ in [0:5] do e := .app e (natE (← nat))
  return e

def tabT : Expr := .const ``Tab []
def stepT : Expr := .const ``Step []

/-- Constants to declare, in order. -/
def witness (nm : Name) : Rd (Array (Name × Expr × Expr)) := do
  let S ← nat
  let mut ds := #[(nm ++ `st0, tabT, ← tabE)]
  let mut steps := #[]
  let one (s : Name) : Rd (Array (Name × Expr × Expr)) := do
    let dst ← tabE
    let hd := listE (.const ``Hd []) (← many hdE)
    let F ← tabE
    let P ← tabE
    let act := listE (prodT natT (listT natT)) (← many do
      return pairE natT (listT natT) (natE (← nat)) (listE natT ((← many nat).map natE)))
    return #[(s ++ `dst, tabT, dst), (s ++ `F, tabT, F), (s ++ `P, tabT, P),
      (s, stepT, mkApp5 (.const ``Step.mk []) (.const (s ++ `dst) []) hd (.const (s ++ `F) [])
        (.const (s ++ `P) []) act)]
  for i in [0:← nat] do
    let s := nm ++ .mkSimple s!"step{i}"
    ds := ds ++ (← one s)
    steps := steps.push (.const s [])
  let mut loop := .app (.const ``Option.none [0]) stepT
  if (← nat) == 1 then
    ds := ds ++ (← one (nm ++ `loop))
    loop := mkApp2 (.const ``Option.some [0]) stepT (.const (nm ++ `loop) [])
  unless (← get) == (← read).size do throw "extra numbers at the end of the certificate file"
  return ds.push (nm, .const ``Witness [], mkApp4 (.const ``Witness.mk []) (natE S)
    (.const (nm ++ `st0) []) (listE stepT steps) loop)

syntax (name := loadCert) "load_cert " ident str : command

@[command_elab loadCert] def elabLoadCert : CommandElab := fun stx => do
  let nm := (← getCurrNamespace) ++ stx[1].getId
  let some rel := stx[2].isStrLit? | throwUnsupportedSyntax
  let near := (System.FilePath.mk (← getFileName)).parent.getD "." / rel
  let path := if ← near.pathExists then near else System.FilePath.mk rel
  let mut zs : Array Int := #[]
  for w in (← IO.FS.readFile path).splitToList Char.isWhitespace do
    unless w.isEmpty do
      let some z := w.toInt? | throwError "not an integer in {path}: {w}"
      zs := zs.push z
  match (witness nm).run 0 |>.run zs with
  | .error e => throwError "{path}: {e}"
  | .ok (ds, _) =>
    for (n, t, v) in ds do
      let d : DefinitionVal := {
        name := n
        levelParams := []
        type := t
        value := v
        hints := .abbrev
        safety := .safe }
      liftCoreM <| addDecl (.defnDecl d)

end PermPower.CertLoad
