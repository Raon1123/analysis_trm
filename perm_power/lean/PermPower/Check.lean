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
| 8   | error of coordinate `index` before a loop                                           |
| 9   | error of coordinate `index` that the heads add beyond the next line                 |
| 10+h| tag 8 of the item read by head `h`                                                  |

Here `pi = sigma^(2^t)` and `rho = sigma^(k mod 2^t)`. Bits of `k` past the top are 0.
-/

namespace PermPower

/-- Sparse integer linear form over the variables. -/
abbrev SV := List (ℕ × ℤ)

/-! ### Fast comparisons

The inner loops are written with `List.rec` and `Bool.rec` directly: the kernel evaluates them about
three times faster than pattern matching. -/

/-- `if c then a else b`. -/
local notation "sw(" c "; " a "; " b ")" => @Bool.rec (fun _ => _) b a c

def ile (a b : ℤ) : Bool := match b - a with | .ofNat _ => true | .negSucc _ => false
def isZero (a : ℤ) : Bool := match a with | .ofNat n => Nat.beq n 0 | .negSucc _ => false
def imin (a b : ℤ) : ℤ := bif ile a b then a else b
def imax (a b : ℤ) : ℤ := bif ile a b then b else a

/-! ### Sparse vectors, sorted by variable -/

/-- Merge two sorted association lists, combining equal keys with `f`. -/
noncomputable def merge {α : Type} (f : α → α → α) (l : List (ℕ × α)) :
    List (ℕ × α) → List (ℕ × α) :=
  @List.rec (ℕ × α) (fun _ => List (ℕ × α) → List (ℕ × α)) (fun ys => ys)
    (fun p xs k ys => @List.rec (ℕ × α) (fun _ => List (ℕ × α)) (p :: xs)
      (fun q ys' go =>
        sw(Nat.ble (Nat.succ p.1) q.1; p :: k (q :: ys');
          sw(Nat.ble (Nat.succ q.1) p.1; q :: go; (p.1, f p.2 q.2) :: k ys'))) ys) l

noncomputable def add : SV → SV → SV := merge Int.add

noncomputable def smul (k : ℤ) (l : SV) : SV :=
  @List.rec (ℕ × ℤ) (fun _ => SV) [] (fun p _ ih => (p.1, Int.mul k p.2) :: ih) l

/-- Sum of absolute values: a bound for the form, since every variable is in `[-1, 1]`. -/
noncomputable def l1 (l : SV) : ℕ :=
  @List.rec (ℕ × ℤ) (fun _ => ℕ) 0 (fun p _ ih => Nat.add p.2.natAbs ih) l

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
noncomputable def lin (rows : ℕ → SV) (row : Row) : SV :=
  @List.rec (ℕ × ℤ) (fun _ => SV) [] (fun p _ ih => add (smul p.2 (rows p.1)) ih) row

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
`P`: inputs of the hidden units (before the clamp); `act c`: for output coordinate `c`, how
much a unit may move and still be treated as noise, and the literals whose signs are enumerated. -/
structure Step where
  dst : Tab
  hd : List Hd
  F : Tab
  P : Tab
  act : List (ℕ × List ℕ)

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
noncomputable def full (t : ℕ) (T : Tab) (c : ℕ) : SV :=
  let f := T.at c
  bif Nat.beq f.2 0 then f.1 else add f.1 [(16 * c + t, (f.2 : ℤ))]

/-! ### Attention scores -/

/-- Is the variable the same for all items? -/
def shared (v : ℕ) : Bool := Nat.beq (v % 16) 0

noncomputable def dropShared (l : SV) : SV :=
  @List.rec (ℕ × ℤ) (fun _ => SV) [] (fun p _ ih => sw(shared p.1; ih; p :: ih)) l

/-- The score as a bilinear form: for every key variable the linear form of the query item. -/
noncomputable def scoreForm (s : Tab) : List Row → List Row → List (ℕ × SV)
  | q :: qs, k :: ks =>
    let qe := lin (full 8 s) q
    merge add ((dropShared (lin (full 8 s) k)).map fun p => (p.1, smul p.2 qe)) (scoreForm s qs ks)
  | _, _ => []

/-- Coefficient of variable `v`. -/
noncomputable def coef (v : ℕ) (l : SV) : ℤ :=
  @List.rec (ℕ × ℤ) (fun _ => ℤ) 0 (fun p _ ih => sw(Nat.beq p.1 v; Int.add p.2 ih; ih)) l

/-- Walk the score form: name bits `b, b+1, ...` must appear in order, each with margin `g`
in the direction of the target's name (tag `t`); everything else is noise, at most `n` in total. -/
noncomputable def scoreGo (B t g : ℕ) : List (ℕ × SV) → ℕ → ℕ → Bool
  | [], b, _ => Nat.beq b B
  | (v, q) :: r, b, n =>
    bif Nat.beq v (16 * b + 1) then
      ile (Nat.add (l1 q) g : ℕ) (Int.mul 2 (coef (16 * b + t) q)) && scoreGo B t g r (Nat.succ b) n
    else bif Nat.beq (v % 16) 1 then false
    else Nat.ble (l1 q) n && scoreGo B t g r b (Nat.sub n (l1 q))

/-- Head `h` attends to its target up to a weight of `dl / 2^dk`. -/
noncomputable def headOK (N : Net) (S : ℕ) (s : Tab) (h : ℕ) (d : Hd) : Bool :=
  Nat.beq d.role 0 ||
  ((Nat.beq d.role 1 || Nat.beq d.role 2) &&
    scoreGo N.B (d.role + 1) d.g (scoreForm s (N.WQ.getD h []) (N.WK.getD h [])) 0 d.n0 &&
    decide (deltaBound N.B (2 * d.g) (2 * d.n0) (N.den ^ 2 * S ^ 2) ≤ (d.dl : ℚ) / (2 ^ d.dk : ℕ)))

/-! ### Attention output -/

/-- Rename the variables of the item read by head `h` to those of the reading item. -/
def ren (h role v : ℕ) : ℕ :=
  bif Nat.beq (v % 16) 8 then v + (2 + h)
  else bif Nat.beq role 1 then (bif Nat.beq (v % 16) 1 then v + 1 else v + 2)
  else (bif Nat.beq (v % 16) 1 then v + 2 else v + 3)

/-- Does the variable have a name for the reading item? -/
def known (role v : ℕ) : Bool := (Nat.ble (v % 16) 3 || Nat.beq (v % 16) 8) && Nat.ble 1 role

/-- The part of a value read by head `h` that has a name for the reading item ... -/
noncomputable def readMain (h role : ℕ) (l : SV) : SV :=
  @List.rec (ℕ × ℤ) (fun _ => SV) []
    (fun p _ ih => sw(shared p.1; p :: ih; sw(known role p.1; (ren h role p.1, p.2) :: ih; ih))) l

/-- ... and a bound for the rest. -/
noncomputable def readNoise (role : ℕ) (l : SV) : ℕ :=
  @List.rec (ℕ × ℤ) (fun _ => ℕ) 0
    (fun p _ ih => sw(shared p.1; ih; sw(known role p.1; ih; Nat.add p.2.natAbs ih))) l

/-- `a / b`, rounded up. -/
def cdiv (a b : ℕ) : ℕ := (a + (b - 1)) / b

/-- `l[i]`, or the empty form. -/
def nth : List SV → ℕ → SV
  | [], _ => []
  | x :: xs, i => bif Nat.beq i 0 then x else nth xs (Nat.pred i)

/-- Add up what heads `h, h+1, ...` write into one coordinate: linear terms into `t`, noise into `n`.
`Vs` holds per head the value forms, the third list what is left of the rows of `WO`. -/
noncomputable def headsGo (k : SV → ℕ → Bool) :
    ℕ → List Hd → List (List SV) → List (List Row) → SV → ℕ → Bool
  | h, d :: ds, V :: Vs, W :: Ws, t, n =>
    let o := lin (nth V) (W.headD [])
    headsGo k (Nat.succ h) ds Vs Ws (add (readMain h d.role o) t)
      (Nat.add n (Nat.add (readNoise d.role o)
        (bif Nat.beq d.role 0 then 0 else cdiv (2 * d.dl * l1 (dropShared o)) (2 ^ d.dk))))
  | _, _, _, _, t, n => k t n

noncomputable def neg : SV → SV := smul (-1)

/-- Coordinates `c, c+1, ...` after attention are as `F` says. -/
noncomputable def attnGo (den2 : ℕ) (s F : Tab) (hd : List Hd) (Vs : List (List SV)) :
    ℕ → ℕ → List (List Row) → Bool
  | 0, _, _ => true
  | m + 1, c, Ws =>
    let f := F.at c
    headsGo (fun t n => Nat.ble (Nat.add n (l1 t)) f.2) 0 hd Vs Ws
      (add (smul den2 (full 8 s c)) (neg f.1)) 0 &&
    f.1.all (fun p => !(Nat.beq (p.1 % 16) 9)) &&
    attnGo den2 s F hd Vs m (Nat.succ c) (Ws.map List.tail)

/-! ### Hidden units -/

/-- The inputs of hidden units `m, m+1, ...` are as `P` says. `one` is 1 at the scale of `F`. -/
noncomputable def hidGo (one : ℤ) (F P : Tab) : ℕ → List Row → List ℤ → Bool
  | m, w :: ws, bs =>
    let p := P.at m
    Nat.ble (l1 (add (neg p.1) (add [(0, Int.mul one (bs.headD 0))] (lin (full 9 F) w)))) p.2 &&
      hidGo one F P (Nat.succ m) ws bs.tail
  | _, [], _ => true

/-! ### Outputs of the MLP -/

/-- Entries of a form whose variable is resolved: `(q, a)` stands for `a * s_q`, with `s` the list
of enumerated signs, `s_0 = 1`. Both lists are sorted by variable; `us` lists `(variable, q)`. -/
noncomputable def dirsOf (l : SV) : List (ℕ × ℕ) → List (ℕ × ℤ) :=
  @List.rec (ℕ × ℤ) (fun _ => List (ℕ × ℕ) → List (ℕ × ℤ)) (fun _ => [])
    (fun p _ k us => @List.rec (ℕ × ℕ) (fun _ => List (ℕ × ℤ)) []
      (fun u us' go =>
        sw(Nat.ble (Nat.succ u.1) p.1; go; sw(Nat.beq u.1 p.1; (u.2, p.2) :: k us'; k (u :: us')))) us) l

/-- The other entries. -/
noncomputable def restOf (l : SV) : List (ℕ × ℕ) → SV :=
  @List.rec (ℕ × ℤ) (fun _ => List (ℕ × ℕ) → SV) (fun _ => [])
    (fun p xs k us => @List.rec (ℕ × ℕ) (fun _ => SV) (p :: xs)
      (fun u us' go =>
        sw(Nat.ble (Nat.succ u.1) p.1; go; sw(Nat.beq u.1 p.1; k us'; p :: k (u :: us')))) us) l

/-- One term `w * clamp (dirs + rest ± h)` of an output coordinate; `hw` bounds `rest ± h`. -/
structure Un where
  w : ℤ
  dirs : List (ℕ × ℤ)
  rest : SV
  h : ℕ
  hw : ℕ

noncomputable def mkUn (asg : List (ℕ × ℕ)) (w : ℤ) (p : Fm) : Un :=
  let r := restOf p.1 asg
  ⟨w, dirsOf p.1 asg, r, p.2, Nat.add p.2 (l1 r)⟩

def sel (s : List ℤ) (q : ℕ) : ℤ := s.getD q 0

noncomputable def base (s : List ℤ) (l : List (ℕ × ℤ)) : ℤ :=
  @List.rec (ℕ × ℤ) (fun _ => ℤ) 0 (fun p _ ih => Int.add (Int.mul p.2 (sel s p.1)) ih) l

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

/-- Add up the units that depend on the signs `s`. The sum so far lies in `[lo, hi]` plus the
linear form `acc`, up to `err`. -/
noncomputable def patGo (U : ℤ) (s : List ℤ) (k : ℤ → ℤ → SV → ℕ → Bool) :
    List Un → ℤ → ℤ → SV → ℕ → Bool
  | [], lo, hi, acc, err => k lo hi acc err
  | u :: us, lo, hi, acc, err =>
    let b := base s u.dirs
    unitVal U b u.hw fun lam mn mx =>
      let x := Int.mul u.w mn
      let y := Int.mul u.w mx
      bif isZero lam then
        patGo U s k us (Int.add lo (imin x y)) (Int.add hi (imax x y)) acc err
      else
        let wl := Int.mul u.w lam
        let z := Int.mul wl b
        patGo U s k us (Int.add lo (Int.add z (imin x y))) (Int.add hi (Int.add z (imax x y)))
          (add (smul wl u.rest) acc) (Nat.add err (Nat.mul wl.natAbs u.h))

def headIs0 : SV → ℤ
  | [] => 0
  | p :: _ => bif Nat.beq p.1 0 then p.2 else 0

def tail0 : SV → SV
  | [] => []
  | p :: r => bif Nat.beq p.1 0 then r else p :: r

/-- Split the units of a row: those whose value moves by at most `tau` only add to `[lo, hi]`;
those that stay in the linear part of the clamp add to `acc`; the others depend on the signs. -/
noncomputable def prep (U : ℤ) (tau : ℕ) (asg : List (ℕ × ℕ)) (P : Tab)
    (k : List Un → ℤ → ℤ → SV → ℕ → Bool) :
    Row → List Un → ℤ → ℤ → SV → ℕ → Bool
  | [], us, lo, hi, acc, err => k us lo hi acc err
  | (m, v) :: r, us, lo, hi, acc, err =>
    let p := P.at m
    let b := headIs0 p.1
    let hw := Nat.add p.2 (l1 (tail0 p.1))
    let l := b - hw
    let h := b + hw
    let cl := imax (imin l U) (-U)
    let ch := imax (imin h U) (-U)
    bif ile (Nat.mul v.natAbs (ch - cl).toNat : ℕ) tau then
      let x := Int.mul v (Int.mul Lam cl)
      let y := Int.mul v (Int.mul Lam ch)
      prep U tau asg P k r us (Int.add lo (imin x y)) (Int.add hi (imax x y)) acc err
    else bif ile (-U) l && ile h U then
      let wl := Int.mul v Lam
      prep U tau asg P k r us lo hi (add (smul wl p.1) acc) (Nat.add err (Nat.mul wl.natAbs p.2))
    else prep U tau asg P k r (mkUn asg v p :: us) lo hi acc err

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

/-- Bound for `rest + acc`, given the one for `rest`. -/
noncomputable def restErr (e0 : ℕ) (rest : SV) : SV → ℕ
  | [] => e0
  | p :: acc => l1 (add rest (p :: acc))

/-- Output coordinate `c` lands in `dst`, for every choice of signs of the literals `act`. `one` is
1 at the scale of `P`, `sc` turns the scale of `dst` into that of the sums, `w1` that of `F`. -/
noncomputable def coordOK (K : ℕ) (one sc w1 : ℕ) (F P dst : Tab) (c : ℕ) (w : Row) (b : ℤ)
    (act : ℕ × List ℕ) : Bool :=
  match tgtTerms K act.2 (dst.at c).1 with
  | none => false
  | some ts =>
    act.2.all (fun v => Nat.ble (v % 16) 6) &&
    let asg := (0, 0) :: actAsg act.2 1
    let r : ℤ := (Nat.mul sc (dst.at c).2 : ℕ)
    let b := Int.mul b (Nat.mul one Lam : ℕ)
    prep one act.1 asg P (fun us lo hi acc err =>
      let dirs := dirsOf acc asg
      let rest := restOf acc asg
      let e0 := l1 rest
      allSigns act.2.length fun s' =>
        let s := 1 :: s'
        let t0 := base s dirs
        let t := Int.mul sc (tgtVal s ts)
        patGo one s (fun lo hi acc err =>
            let e : ℤ := (Nat.add err (restErr e0 rest acc) : ℕ)
            ile (t - r) (lo - e) && ile (hi + e) (t + r))
          us (Int.add t0 lo) (Int.add t0 hi) [] err)
      w [] b b (smul w1 (full 9 F c)) 0

def outGo (f : ℕ → Row → ℤ → ℕ × List ℕ → Bool) :
    ℕ → ℕ → List Row → List ℤ → List (ℕ × List ℕ) → Bool
  | 0, _, _, _, _ => true
  | m + 1, c, ws, bs, ks =>
    f c (ws.headD []) (bs.headD 0) (ks.headD (0, [])) && outGo f m (Nat.succ c) ws.tail bs.tail ks.tail

/-! ### The whole check -/

noncomputable def headsOK (N : Net) (S : ℕ) (s : Tab) (hd : List Hd) : Bool :=
  Nat.beq hd.length N.H && Nat.ble N.H 6 && walk (headOK N S s) 0 hd

/-- Value forms per head, for lookup. -/
noncomputable def valueForms (N : Net) (s : Tab) : List (List SV) :=
  N.WV.map fun W => W.map fun r => lin (full 8 s) r

/-- Heads and coordinates after attention, starting from state `s`. -/
noncomputable def attnOK (N : Net) (S : ℕ) (s : Tab) (st : Step) : Bool :=
  headsOK N S s st.hd &&
  attnGo (N.den ^ 2) s st.F st.hd (valueForms N s) N.D 0 N.WO

noncomputable def hidOK (N : Net) (S : ℕ) (st : Step) : Bool :=
  hidGo (N.den ^ 2 * S : ℕ) st.F st.P 0 N.Win N.bin

noncomputable def outOK (N : Net) (S : ℕ) (dst : Tab) (st : Step) : Bool :=
  outGo (coordOK N.K (N.den ^ 3 * S) (N.den ^ 4 * Lam) (N.den ^ 2 * Lam) st.F st.P dst)
    N.D 0 N.Wout N.bout st.act

/-- One loop sends state `s` into state `dst`. -/
noncomputable def stepOK (N : Net) (S : ℕ) (s dst : Tab) (st : Step) : Bool :=
  attnOK N S s st && hidOK N S st && outOK N S dst st

/-- What coordinate `c` holds at the start. -/
def initLit (B K c : ℕ) : SV :=
  bif Nat.blt c B then [(16 * c + 1, 1)]
  else bif Nat.blt c (2 * B) then [(16 * (c - B) + 2, 1)]
  else bif Nat.blt c (3 * B) then [(16 * (c - 2 * B) + 3, 1)]
  else bif Nat.blt c (3 * B + K) then [(16 * (c - 3 * B + 1), 1)]
  else []

noncomputable def initGo (B K S : ℕ) (s : Tab) : ℕ → ℕ → Bool
  | 0, _ => true
  | m + 1, c =>
    let o := s.at c
    Nat.ble (l1 (add (smul S (initLit B K c)) (neg o.1))) o.2 &&
      o.1.all (fun p => Nat.ble (p.1 % 16) 6) && initGo B K S s m (Nat.succ c)

/-- Row `b` of the readout has the sign of `R b`, for `b, b+1, ...`. -/
noncomputable def readGo (s : Tab) : ℕ → List Row → Bool
  | _, [] => true
  | b, w :: ws =>
    let f := lin (full 8 s) w
    ile (Nat.succ (l1 f) : ℕ) (Int.mul 2 (coef (16 * b + 3) f)) && readGo s (Nat.succ b) ws

/-- All indices of a row are below this. -/
noncomputable def top (l : Row) : ℕ :=
  @List.rec (ℕ × ℤ) (fun _ => ℕ) 0 (fun p _ ih => sw(Nat.ble ih p.1; Nat.succ p.1; ih)) l

noncomputable def rowsBelow (d : ℕ) (W : List Row) : Bool := W.all fun r => Nat.ble (top r) d

/-- Shape of the net and range of all column indices. -/
noncomputable def wfOK (N : Net) : Bool :=
  let mats (W : List (List Row)) : Bool :=
    Nat.beq W.length N.H && W.all fun h => Nat.beq h.length N.E && rowsBelow N.D h
  Nat.blt 0 N.den && Nat.beq N.T N.K && Nat.blt 0 N.B && Nat.ble (3 * N.B + N.K) N.D &&
  mats N.WQ && mats N.WK && mats N.WV &&
  (Nat.beq N.WO.length N.H && N.WO.all (rowsBelow N.E)) &&
  (Nat.beq N.Win.length N.M && rowsBelow N.D N.Win) && rowsBelow N.M N.Wout &&
  (Nat.beq N.WU.length N.B && rowsBelow N.D N.WU)

/-- The steps of the certificate, one after the other; at most `t` loops are still to do. -/
noncomputable def chain (N : Net) (S : ℕ) (loop : Option Step) : Tab → List Step → ℕ → Bool
  | s, [], t =>
    readGo s 0 N.WU && match loop with | some st => stepOK N S s s st | none => Nat.beq t 0
  | s, st :: r, t => stepOK N S s st.dst st && Nat.blt 0 t && chain N S loop st.dst r (Nat.pred t)

noncomputable def check (N : Net) (w : Witness) : Bool :=
  wfOK N && Nat.blt 0 w.S && initGo N.B N.K w.S w.st0 N.D 0 && chain N w.S w.loop w.st0 w.steps N.T

end PermPower
