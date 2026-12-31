import PermPower.Model
import PermPower.Softmax

/-!
# The certificate check

`check N w` is a plain `Bool` function on integers, written so that Lean's kernel can evaluate it.
Nothing here has to be trusted: `PermPower/Sound.lean` proves that `check N w = true` implies the
network is right on every input.

Every quantity of the network is written as an integer linear form in *variables* that take real
values in `[-1, 1]`, plus a bound for the rest. A variable is a natural number `16 * index + tag`:

| tag | variable                                                                            |
|-----|-------------------------------------------------------------------------------------|
| 0   | index 0: the constant 1; index `j+1`: the power bit `K j`, bit `t+j` of `k` in loop `t` |
| 1-3 | `X b`, `P b`, `R b`: bits of the names `i`, `pi i`, `rho i`                           |
| 4-6 | `P2 b`, `C b`, `S b`: bits of `pi (pi i)`, `pi (rho i)`, `rho (rho i)`                |
| 8   | noise of coordinate `index` before a loop                                           |
| 9   | noise of coordinate `index` after attention                                         |

Here `pi = sigma^(2^t)` and `rho = sigma^(k mod 2^t)`. Bits of `k` past the top are 0.
-/

namespace PermPower

/-- Sparse integer linear form over the variables. -/
abbrev SV := List (ℕ × ℤ)

/-! ### Fast integer comparisons -/

def ile (a b : ℤ) : Bool := match b - a with | .ofNat _ => true | .negSucc _ => false
def isZero (a : ℤ) : Bool := match a with | .ofNat n => Nat.beq n 0 | .negSucc _ => false
def imin (a b : ℤ) : ℤ := bif ile a b then a else b
def imax (a b : ℤ) : ℤ := bif ile a b then b else a

/-! ### Sparse vectors, sorted by variable -/

/-- Merge `(i, a) :: xs` with a list, given the function `k` that merges `xs`. -/
def mergeGo {α : Type} (f : α → α → α) (i : ℕ) (a : α) (xs : List (ℕ × α))
    (k : List (ℕ × α) → List (ℕ × α)) : List (ℕ × α) → List (ℕ × α)
  | [] => (i, a) :: xs
  | (j, b) :: ys =>
    bif Nat.blt i j then (i, a) :: k ((j, b) :: ys)
    else bif Nat.blt j i then (j, b) :: mergeGo f i a xs k ys
    else (i, f a b) :: k ys

/-- Merge two sorted association lists, combining equal keys with `f`. -/
def merge {α : Type} (f : α → α → α) : List (ℕ × α) → List (ℕ × α) → List (ℕ × α)
  | [] => fun ys => ys
  | (i, a) :: xs => mergeGo f i a xs (merge f xs)

def add : SV → SV → SV := merge Int.add

def smul (k : ℤ) : SV → SV
  | [] => []
  | (i, a) :: xs => (i, Int.mul k a) :: smul k xs

/-- Sum of absolute values: a bound for the form, since every variable is in `[-1, 1]`. -/
def l1 : SV → ℕ
  | [] => 0
  | (_, a) :: xs => Nat.add a.natAbs (l1 xs)

/-! ### Trees, for fast lookup -/

inductive Tr (α : Type) where
  | nil : Tr α
  | node (a : α) (l r : Tr α) : Tr α

def Tr.get {α : Type} (d : α) : Tr α → ℕ → α
  | .nil, _ => d
  | .node a l r, i =>
    bif Nat.beq i 0 then a
    else bif Nat.beq (i % 2) 1 then l.get d (i / 2) else r.get d (i / 2 - 1)

/-- `sum v * rows c` over the entries `(c, v)` of `row`. -/
def lin (rows : ℕ → SV) : Row → SV
  | [] => []
  | (c, v) :: r => add (smul v (rows c)) (lin rows r)

/-! ### Witness -/

/-- A linear form and a bound for what it leaves out. -/
abbrev Fm := SV × ℕ
abbrev Tab := Tr Fm
def Tab.at (t : Tab) (c : ℕ) : Fm := Tr.get ([], 0) t c

/-- `role` 0: only bounded; 1: reads the item named by `P`; 2: reads the item named by `R`.
`g`, `n0`: half the gap per differing name bit, half the total noise of the scores;
`dl / 2^dk` bounds the attention weight off the target. -/
structure Hd where
  role : ℕ
  g : ℕ
  n0 : ℕ
  dl : ℕ
  dk : ℕ

/-- Certificate for one loop that ends in state `dst`. `F`: coordinates after attention;
`P`: inputs of the hidden units (before the clamp); `act c`: the literals whose signs are
enumerated for output coordinate `c`. -/
structure Step where
  dst : Tab
  hd : List Hd
  F : Tab
  P : Tab
  act : List (List ℕ)

/-- Coordinates are scaled by `S`. `st0` covers the input, `steps` are the first loops, and `loop`
(whose `dst` is ignored) sends the last state to itself, for all remaining loops. -/
structure Witness where
  S : ℕ
  st0 : Tab
  steps : List Step
  loop : Option Step

/-- Scale of the slopes of the hidden units. -/
def Lam : ℕ := 256

/-- `f i x && f (i+1) x' && ...` along a list. -/
def walk {α : Type} (f : ℕ → α → Bool) : ℕ → List α → Bool
  | _, [] => true
  | i, x :: xs => f i x && walk f (Nat.succ i) xs

/-- Form `c` of a table with its noise as a variable of tag `t`. -/
def full (t : ℕ) (T : Tab) (c : ℕ) : SV :=
  let f := T.at c
  bif Nat.beq f.2 0 then f.1 else add f.1 [(16 * c + t, (f.2 : ℤ))]

/-! ### Attention scores -/

/-- Is the variable the same for all items? -/
def shared (v : ℕ) : Bool := Nat.beq (v % 16) 0

def dropShared : SV → SV
  | [] => []
  | (v, a) :: r => bif shared v then dropShared r else (v, a) :: dropShared r

/-- The score as a bilinear form: for every key variable the linear form of the query item. -/
def scoreForm (s : Tab) : List Row → List Row → List (ℕ × SV)
  | q :: qs, k :: ks =>
    let qe := lin (full 8 s) q
    merge add ((dropShared (lin (full 8 s) k)).map fun p => (p.1, smul p.2 qe)) (scoreForm s qs ks)
  | _, _ => []

/-- Coefficient of variable `v`. -/
def coef (v : ℕ) : SV → ℤ
  | [] => 0
  | (i, a) :: r => bif Nat.beq i v then Int.add a (coef v r) else coef v r

/-- Walk the score form: name bits `b, b+1, ...` must appear in order, each with margin `g`
in the direction of the target's name (tag `t`); everything else is noise, at most `n` in total. -/
def scoreGo (B t g : ℕ) : List (ℕ × SV) → ℕ → ℕ → Bool
  | [], b, _ => Nat.beq b B
  | (v, q) :: r, b, n =>
    bif Nat.beq v (16 * b + 1) then
      ile (Nat.add (l1 q) g : ℕ) (Int.mul 2 (coef (16 * b + t) q)) && scoreGo B t g r (Nat.succ b) n
    else bif Nat.beq (v % 16) 1 then false
    else Nat.ble (l1 q) n && scoreGo B t g r b (Nat.sub n (l1 q))

/-- Head `h` attends to its target up to a weight of `dl / 2^dk`. -/
def headOK (N : Net) (S : ℕ) (s : Tab) (h : ℕ) (d : Hd) : Bool :=
  Nat.beq d.role 0 ||
  ((Nat.beq d.role 1 || Nat.beq d.role 2) &&
    scoreGo N.B (d.role + 1) d.g (scoreForm s (N.WQ.getD h []) (N.WK.getD h [])) 0 d.n0 &&
    decide (deltaBound N.B (2 * d.g) (2 * d.n0) (N.den ^ 2 * S ^ 2) ≤ (d.dl : ℚ) / (2 ^ d.dk : ℕ)))

/-! ### Attention output -/

/-- Rename the variables of the item read by a head to those of the reading item. -/
def ren (role v : ℕ) : ℕ :=
  bif Nat.beq role 1 then (bif Nat.beq (v % 16) 1 then v + 1 else v + 2)
  else (bif Nat.beq (v % 16) 1 then v + 2 else v + 3)

/-- The part of a value that is a literal for the reading item ... -/
def readMain (role : ℕ) : SV → SV
  | [] => []
  | (v, a) :: r =>
    bif shared v then (v, a) :: readMain role r
    else bif Nat.ble (v % 16) 3 && Nat.ble 1 role then (ren role v, a) :: readMain role r
    else readMain role r

/-- ... and a bound for the rest. -/
def readNoise (role : ℕ) : SV → ℕ
  | [] => 0
  | (v, a) :: r =>
    bif shared v then readNoise role r
    else bif Nat.ble (v % 16) 3 && Nat.ble 1 role then readNoise role r
    else Nat.add a.natAbs (readNoise role r)

/-- `a / b`, rounded up. -/
def cdiv (a b : ℕ) : ℕ := (a + (b - 1)) / b

/-- `l[i]`, or the empty form. -/
def nth : List SV → ℕ → SV
  | [], _ => []
  | x :: xs, i => bif Nat.beq i 0 then x else nth xs (Nat.pred i)

/-- Add up what the heads write into one coordinate: linear terms into `t`, noise into `n`.
`Vs` holds per head the value forms, the third list what is left of the rows of `WO`. -/
def headsGo (k : SV → ℕ → Bool) : List Hd → List (List SV) → List (List Row) → SV → ℕ → Bool
  | d :: ds, V :: Vs, W :: Ws, t, n =>
    let o := lin (nth V) (W.headD [])
    headsGo k ds Vs Ws (add (readMain d.role o) t)
      (Nat.add n (Nat.add (readNoise d.role o)
        (bif Nat.beq d.role 0 then 0 else cdiv (2 * d.dl * l1 (dropShared o)) (2 ^ d.dk))))
  | _, _, _, t, n => k t n

def neg : SV → SV := smul (-1)

/-- Coordinates `c, c+1, ...` after attention are as `F` says. -/
def attnGo (den2 : ℕ) (s F : Tab) (hd : List Hd) (Vs : List (List SV)) :
    ℕ → ℕ → List (List Row) → Bool
  | 0, _, _ => true
  | m + 1, c, Ws =>
    let o := s.at c
    let f := F.at c
    headsGo (fun t n => Nat.ble (Nat.add n (l1 t)) f.2) hd Vs Ws
      (add (smul den2 o.1) (neg f.1)) (den2 * o.2) &&
    f.1.all (fun p => Nat.ble (p.1 % 16) 6) &&
    attnGo den2 s F hd Vs m (Nat.succ c) (Ws.map List.tail)

/-! ### Hidden units -/

/-- The inputs of hidden units `m, m+1, ...` are as `P` says. `one` is 1 at the scale of `F`. -/
def hidGo (one : ℤ) (F P : Tab) : ℕ → List Row → List ℤ → Bool
  | m, w :: ws, bs =>
    let p := P.at m
    Nat.ble (l1 (add (neg p.1) (add [(0, Int.mul one (bs.headD 0))] (lin (full 9 F) w)))) p.2 &&
      hidGo one F P (Nat.succ m) ws bs.tail
  | _, [], _ => true

/-! ### Outputs of the MLP -/

/-- Entries of a form whose variable is resolved: `(q, a)` stands for `a * s_q`, with `s` the list
of enumerated signs, `s_0 = 1`. Both lists are sorted by variable. -/
def dirsGo (v : ℕ) (a : ℤ) (k : List (ℕ × ℕ) → List (ℕ × ℤ)) : List (ℕ × ℕ) → List (ℕ × ℤ)
  | [] => []
  | (u, q) :: us =>
    bif Nat.blt u v then dirsGo v a k us
    else bif Nat.beq u v then (q, a) :: k us
    else k ((u, q) :: us)

def dirsOf : SV → List (ℕ × ℕ) → List (ℕ × ℤ)
  | [] => fun _ => []
  | (v, a) :: xs => dirsGo v a (dirsOf xs)

/-- The other entries. -/
def restGo (v : ℕ) (a : ℤ) (xs : SV) (k : List (ℕ × ℕ) → SV) : List (ℕ × ℕ) → SV
  | [] => (v, a) :: xs
  | (u, q) :: us =>
    bif Nat.blt u v then restGo v a xs k us
    else bif Nat.beq u v then k us
    else (v, a) :: k ((u, q) :: us)

def restOf : SV → List (ℕ × ℕ) → SV
  | [] => fun _ => []
  | (v, a) :: xs => restGo v a xs (restOf xs)

/-- One term `w * clamp (dirs + rest ± h)` of an output coordinate; `hw` bounds `rest ± h`. -/
structure Un where
  w : ℤ
  dirs : List (ℕ × ℤ)
  rest : SV
  h : ℕ
  hw : ℕ

def mkUn (asg : List (ℕ × ℕ)) (w : ℤ) (p : Fm) : Un :=
  let r := restOf p.1 asg
  ⟨w, dirsOf p.1 asg, r, p.2, Nat.add p.2 (l1 r)⟩

def sel (s : List ℤ) (q : ℕ) : ℤ := s.getD q 0

def base (s : List ℤ) : List (ℕ × ℤ) → ℤ
  | [] => 0
  | (q, a) :: r => Int.add (Int.mul a (sel s q)) (base s r)

/-- Linear bounds of the clamp on `[b - hw, b + hw]`, with 1 represented by `U`:
`Lam * clamp x` lies between `lam * x + mn` and `lam * x + mx`. -/
def unitVal {β : Type} (U b hw : ℤ) (k : ℤ → ℤ → ℤ → β) : β :=
  let lo := b - hw
  let hi := b + hw
  bif ile U lo then k 0 (Lam * U) (Lam * U)
  else bif ile hi (-U) then k 0 (-(Lam * U)) (-(Lam * U))
  else bif ile (-U) lo && ile hi U then k Lam 0 0
  else
    let clo := imax lo (-U)
    let chi := imin hi U
    let lam := (chi - clo) * Lam / (hi - lo)
    let flo := Lam * clo - lam * lo
    let fhi := Lam * chi - lam * hi
    let top := (Lam - lam) * U
    k lam (bif ile lo (-U) then imin (-top) fhi else imin flo fhi)
      (bif ile U hi then imax top flo else imax flo fhi)

/-- Add up the terms of an output for one choice of signs. -/
def patGo (U : ℤ) (s : List ℤ) (k : ℤ → ℤ → SV → ℕ → Bool) :
    List Un → ℤ → ℤ → SV → ℕ → Bool
  | [], lo, hi, acc, err => k lo hi acc err
  | u :: us, lo, hi, acc, err =>
    let b := base s u.dirs
    unitVal U b u.hw fun lam mn mx =>
      let x := Int.mul u.w mn
      let y := Int.mul u.w mx
      bif isZero lam then patGo U s k us (Int.add lo x) (Int.add hi x) acc err
      else
        let wl := Int.mul u.w lam
        let z := Int.mul wl b
        patGo U s k us (Int.add lo (Int.add z (imin x y))) (Int.add hi (Int.add z (imax x y)))
          (add (smul wl u.rest) acc) (Nat.add err (Nat.mul wl.natAbs u.h))

/-- `f s` for every list `s` of `n` signs. -/
def allSigns : ℕ → (List ℤ → Bool) → Bool
  | 0, f => f []
  | n + 1, f => allSigns n (fun s => f (1 :: s)) && allSigns n (fun s => f (-1 :: s))

/-- Position of a literal in the list of enumerated ones. -/
def pos (v : ℕ) : List ℕ → ℕ → Option ℕ
  | [], _ => none
  | u :: us, i => bif Nat.beq u v then some i else pos v us (Nat.succ i)

/-- Target terms: `(a, q0, q1, q2)` stands for `a * (if s_q0 = 1 then s_q1 else s_q2)`. The new
literals in terms of the old ones: `X' = X`, `P' = P2`, `R' = if K 0 then C else R`,
`K' j = K (j+1)`, and `K' (K-1) = -1`. -/
def tgtTerms (K : ℕ) (act : List ℕ) : SV → Option (List (ℤ × ℕ × ℕ × ℕ))
  | [] => some []
  | (v, a) :: r =>
    match tgtTerms K act r with
    | none => none
    | some ts =>
      bif Nat.beq v 0 then some ((a, 0, 0, 0) :: ts)
      else bif Nat.beq (v % 16) 0 then
        bif Nat.beq (v / 16) K then some ((-a, 0, 0, 0) :: ts)
        else match pos (v + 16) act 1 with | some q => some ((a, 0, q, q) :: ts) | none => none
      else bif Nat.beq (v % 16) 1 then
        match pos v act 1 with | some q => some ((a, 0, q, q) :: ts) | none => none
      else bif Nat.beq (v % 16) 2 then
        match pos (v + 2) act 1 with | some q => some ((a, 0, q, q) :: ts) | none => none
      else bif Nat.beq (v % 16) 3 then
        match pos 16 act 1, pos (v + 2) act 1, pos v act 1 with
        | some q0, some q1, some q2 => some ((a, q0, q1, q2) :: ts) | _, _, _ => none
      else none

def tgtVal (s : List ℤ) : List (ℤ × ℕ × ℕ × ℕ) → ℤ
  | [] => 0
  | (a, q0, q1, q2) :: r =>
    Int.add (Int.mul a (bif ile 1 (sel s q0) then sel s q1 else sel s q2)) (tgtVal s r)

/-- The enumerated literals resolve to their own signs. -/
def actAsg : List ℕ → ℕ → List (ℕ × ℕ)
  | [], _ => []
  | v :: vs, i => (v, i) :: actAsg vs (Nat.succ i)

/-- Output coordinate `c` lands in `dst`, for every choice of signs of the literals `act`. `one` is 1
at the scale of `P`, `sc` turns the scale of `dst` into that of the sums, `w1` that of `F`. -/
def coordOK (K : ℕ) (one sc w1 : ℕ) (F P dst : Tab) (c : ℕ) (w : Row) (b : ℤ) (act : List ℕ) : Bool :=
  match tgtTerms K act (dst.at c).1 with
  | none => false
  | some ts =>
    let asg := (0, 0) :: actAsg act 1
    let self := mkUn asg w1 (full 9 F c, 0)
    let uns := w.map fun p => mkUn asg p.2 (P.at p.1)
    let r : ℤ := (Nat.mul sc (dst.at c).2 : ℕ)
    let b := Int.mul b (Nat.mul one Lam : ℕ)
    allSigns act.length fun s' =>
      let s := 1 :: s'
      let t0 := Int.add (Int.mul self.w (base s self.dirs)) b
      let t := Int.mul sc (tgtVal s ts)
      patGo one s (fun lo hi acc err =>
          let e : ℤ := (Nat.add err (l1 acc) : ℕ)
          ile (t - r) (lo - e) && ile (hi + e) (t + r))
        uns t0 t0 (smul self.w self.rest) 0

def outGo (f : ℕ → Row → ℤ → List ℕ → Bool) : ℕ → ℕ → List Row → List ℤ → List (List ℕ) → Bool
  | 0, _, _, _, _ => true
  | m + 1, c, ws, bs, ks =>
    f c (ws.headD []) (bs.headD 0) (ks.headD []) && outGo f m (Nat.succ c) ws.tail bs.tail ks.tail

/-! ### The whole check -/

def headsOK (N : Net) (S : ℕ) (s : Tab) (hd : List Hd) : Bool :=
  Nat.beq hd.length N.H && walk (headOK N S s) 0 hd

/-- Value forms per head, for lookup. -/
def valueForms (N : Net) (s : Tab) : List (List SV) :=
  N.WV.map fun W => W.map fun r => lin (full 8 s) r

/-- Heads and coordinates after attention, starting from state `s`. -/
def attnOK (N : Net) (S : ℕ) (s : Tab) (st : Step) : Bool :=
  headsOK N S s st.hd &&
  attnGo (N.den ^ 2) s st.F st.hd (valueForms N s) N.D 0 N.WO

def hidOK (N : Net) (S : ℕ) (st : Step) : Bool :=
  hidGo (N.den ^ 2 * S : ℕ) st.F st.P 0 N.Win N.bin

def outOK (N : Net) (S : ℕ) (dst : Tab) (st : Step) : Bool :=
  outGo (coordOK N.K (N.den ^ 3 * S) (N.den ^ 4 * Lam) (N.den ^ 2 * Lam) st.F st.P dst)
    N.D 0 N.Wout N.bout st.act

/-- One loop sends state `s` into state `dst`. -/
def stepOK (N : Net) (S : ℕ) (s dst : Tab) (st : Step) : Bool :=
  attnOK N S s st && hidOK N S st && outOK N S dst st

/-- What coordinate `c` holds at the start. -/
def initLit (B K c : ℕ) : SV :=
  bif Nat.blt c B then [(16 * c + 1, 1)]
  else bif Nat.blt c (2 * B) then [(16 * (c - B) + 2, 1)]
  else bif Nat.blt c (3 * B) then [(16 * (c - 2 * B) + 3, 1)]
  else bif Nat.blt c (3 * B + K) then [(16 * (c - 3 * B + 1), 1)]
  else []

def initGo (B K S : ℕ) (s : Tab) : ℕ → ℕ → Bool
  | 0, _ => true
  | m + 1, c =>
    let o := s.at c
    Nat.ble (l1 (add (smul S (initLit B K c)) (neg o.1))) o.2 && initGo B K S s m (Nat.succ c)

/-- Row `b` of the readout has the sign of `R b`, for `b, b+1, ...`. -/
def readGo (s : Tab) : ℕ → List Row → Bool
  | _, [] => true
  | b, w :: ws =>
    let f := lin (full 8 s) w
    ile (Nat.succ (l1 f) : ℕ) (Int.mul 2 (coef (16 * b + 3) f)) && readGo s (Nat.succ b) ws

/-- Shape of the net and range of all column indices. -/
def wfOK (N : Net) : Bool :=
  let col (d : ℕ) (r : Row) : Bool := r.all fun p => Nat.blt p.1 d
  let mats (W : List (List Row)) : Bool := W.all fun h => Nat.beq h.length N.E && h.all (col N.D)
  Nat.blt 0 N.den && Nat.beq N.T N.K && Nat.blt 0 N.B && Nat.ble (3 * N.B + N.K) N.D &&
  Nat.beq N.WQ.length N.H && Nat.beq N.WK.length N.H && Nat.beq N.WV.length N.H &&
  Nat.beq N.WO.length N.H && Nat.beq N.Win.length N.M && Nat.beq N.WU.length N.B &&
  mats N.WQ && mats N.WK && mats N.WV &&
  N.WO.all (fun h => h.all (col N.E)) && N.Win.all (col N.D) && N.Wout.all (col N.M) &&
  N.WU.all (col N.D)

/-- The steps of the certificate, one after the other; at most `t` loops are still to do. -/
def chain (N : Net) (S : ℕ) (loop : Option Step) : Tab → List Step → ℕ → Bool
  | s, [], t =>
    readGo s 0 N.WU && match loop with | some st => stepOK N S s s st | none => Nat.beq t 0
  | s, st :: r, t => stepOK N S s st.dst st && Nat.blt 0 t && chain N S loop st.dst r (Nat.pred t)

def check (N : Net) (w : Witness) : Bool :=
  wfOK N && Nat.blt 0 w.S && initGo N.B N.K w.S w.st0 N.D 0 && chain N w.S w.loop w.st0 w.steps N.T

end PermPower
