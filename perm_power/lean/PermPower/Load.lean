import PermPower.Model

/-!
# Loading `weights/net.txt` into Lean, with a kernel-checked link to its text

    load_net net "../weights/net.txt"

reads the file while the module is compiled and declares

* `net : Net`, one explicit closed literal (raw numerals, no auxiliary constants);
* `net.text : List String`, the text of the file, cut into string literals of 32 lines each;
* `net.render_eq : net.render = String.join net.text`;
* `net.wellFormed : net.wf = true`.

Both theorems are evaluated by Lean's kernel (`rfl`), without `native_decide` and without axioms
beyond `propext`, `Quot.sound`, `Classical.choice`.

What is trusted: the kernel, `Net.render` and `Net.wf` below (the definitions to read), and that the
literals in `net.text` are the bytes of the published file. That last point is about the outside
world, so no Lean theorem can state it. Close it from outside with `dumpNet`, which prints the
constants stored in the compiled module so that `cmp` can compare them with the file.

The literal follows the file, so an edited but valid file gives another `net`, not an error. To pin
one published file, write `load_net net "../weights/net.txt" sha256 "<64 hex digits>"`.

`link_net net "path"` proves the same two theorems for a `net : Net` that exists already.
`net_of_file% "path"` is the bare term elaborator: it gives the literal only, with no theorem
(a `def` around it needs `set_option maxRecDepth 1000000 in` or `noncomputable`).

A relative path is looked up from the directory of the Lean source file (as `include_str` does),
and if nothing is there, from the current directory (the project root under `lake build`).

Neither `include_str` nor this file can tell Lake about the weight file in Lean 4.37.1. To rebuild
when it changes, declare it in `lakefile.toml`:

    [[input_file]]
    name = "netfile"
    path = "../weights/net.txt"

    [[lean_lib]]
    name = "PermPower"
    needs = ["netfile"]

Lake then rebuilds every module of that library, so a small library of its own for the modules that
depend on the weights saves time.
-/

namespace PermPower

/-! ## The text of a network (definitions to read) -/

/-- The first word of a line of the weight file. -/
inductive Tag
  | magic | B | K | D | H | E | M | T | den | WQ | WK | WV | WO | Win | bin | Wout | bout | WU
deriving DecidableEq, Repr

def Tag.name : Tag → String
  | .magic => "perm-power-net"
  | .B => "B" | .K => "K" | .D => "D" | .H => "H" | .E => "E" | .M => "M" | .T => "T"
  | .den => "den" | .WQ => "WQ" | .WK => "WK" | .WV => "WV" | .WO => "WO" | .Win => "Win"
  | .bin => "bin" | .Wout => "Wout" | .bout => "bout" | .WU => "WU"

/-- One line of the weight file: its first word, its indices, its last number. -/
abbrev Record := Tag × List ℕ × ℤ

/-- The line itself, with its line end. -/
def Record.line (r : Record) : String :=
  r.1.name ++ String.join (r.2.1.map fun i => " " ++ toString i) ++ " " ++ toString r.2.2 ++ "\n"

/-- Lines of a two-index matrix, rows counted from `i`. -/
def recs2 (t : Tag) (pre : List ℕ) : ℕ → List Row → List Record
  | _, [] => []
  | i, r :: rs => r.map (fun p => (t, pre ++ [i, p.1], p.2)) ++ recs2 t pre (i + 1) rs

/-- Lines of a three-index matrix, heads counted from `h`. -/
def recs3 (t : Tag) : ℕ → List (List Row) → List Record
  | _, [] => []
  | h, W :: Ws => recs2 t [h] 0 W ++ recs3 t (h + 1) Ws

/-- Lines of a dense vector, zeros left out, counted from `i`. -/
def recs1 (t : Tag) : ℕ → List ℤ → List Record
  | _, [] => []
  | i, v :: vs => (if v = 0 then [] else [(t, [i], v)]) ++ recs1 t (i + 1) vs

/-- The nine header lines. -/
def Net.header (N : Net) : List Record :=
  [(.magic, [], 1), (.B, [], N.B), (.K, [], N.K), (.D, [], N.D), (.H, [], N.H), (.E, [], N.E),
    (.M, [], N.M), (.T, [], N.T), (.den, [], N.den)]

/-- All lines of the weight file, in the order of `SPEC.md`. -/
def Net.records (N : Net) : List Record :=
  N.header ++ recs3 .WQ 0 N.WQ ++ recs3 .WK 0 N.WK ++ recs3 .WV 0 N.WV ++ recs3 .WO 0 N.WO
  ++ recs2 .Win [] 0 N.Win ++ recs1 .bin 0 N.bin ++ recs2 .Wout [] 0 N.Wout
  ++ recs1 .bout 0 N.bout ++ recs2 .WU [] 0 N.WU

/-- The complete text of the weight file of `N`. -/
def Net.render (N : Net) : String := String.join (N.records.map Record.line)

/-- Indices strictly increasing, at least `lo`, below `hi`; weights non-zero. -/
def rowOk (hi : ℕ) : ℕ → Row → Bool
  | _, [] => true
  | lo, (c, v) :: r => Nat.ble lo c && (Nat.blt c hi && (v != 0 && rowOk hi (c + 1) r))

/-- Exactly `rows` rows, each fine for `cols` columns. -/
def matOk (rows cols : ℕ) (W : List Row) : Bool := W.length == rows && W.all (rowOk cols 0)

/-- The shapes, index ranges, order and non-zero rules of `SPEC.md`. -/
def Net.wf (N : Net) : Bool :=
  Nat.blt 0 N.den && Nat.ble (3 * N.B + N.K) N.D
  && (N.WQ.length == N.H && N.WQ.all (matOk N.E N.D))
  && (N.WK.length == N.H && N.WK.all (matOk N.E N.D))
  && (N.WV.length == N.H && N.WV.all (matOk N.E N.D))
  && (N.WO.length == N.H && N.WO.all (matOk N.D N.E))
  && matOk N.M N.D N.Win && N.bin.length == N.M
  && matOk N.D N.M N.Wout && N.bout.length == N.D
  && matOk N.B N.D N.WU

/-! ## Fast evaluation in the kernel

Text is packed into natural numbers in base 256 after a leading 1, because the kernel computes with
those natively. Nothing from here to the end of the file has to be trusted. -/

namespace Load

/-- Append characters to a packed text. -/
def enc (a : ℕ) (cs : List Char) : ℕ := cs.foldl (fun a c => a * 256 + c.toNat) a

/-- Unpack; `acc` holds what follows. The first argument is fuel. -/
def dec : ℕ → ℕ → List Char → List Char
  | 0, _, acc => acc
  | f + 1, n, acc => bif Nat.ble n 1 then acc else dec f (n / 256) (Char.ofNat (n % 256) :: acc)

def unpack (n : ℕ) : String := String.ofList (dec n n [])

def Bytes (cs : List Char) : Prop := ∀ c ∈ cs, c.toNat < 256

theorem enc_append (a : ℕ) (cs ds : List Char) : enc a (cs ++ ds) = enc (enc a cs) ds := by
  simp [enc]

theorem enc_pos {a : ℕ} (ha : 0 < a) (cs : List Char) : 0 < enc a cs := by
  induction cs generalizing a with
  | nil => exact ha
  | cons c cs ih => exact ih (by show 0 < a * 256 + c.toNat; omega)

theorem dec_enc (cs : List Char) (h : Bytes cs) :
    ∀ f acc, enc 1 cs ≤ f → dec f (enc 1 cs) acc = cs ++ acc := by
  induction cs using List.reverseRecOn with
  | nil =>
    intro f acc hf
    cases f <;> simp [dec, enc]
  | append_singleton cs c ih =>
    intro f acc hf
    have hc : c.toNat < 256 := h c (by simp)
    have hp : 0 < enc 1 cs := enc_pos Nat.one_pos cs
    have e : enc 1 (cs ++ [c]) = enc 1 cs * 256 + c.toNat := by rw [enc_append]; rfl
    rw [e] at hf ⊢
    obtain ⟨f, rfl⟩ : ∃ g, f = g + 1 := ⟨f - 1, by omega⟩
    have h1 : Nat.ble (enc 1 cs * 256 + c.toNat) 1 = false := by
      rw [Bool.eq_false_iff]; intro hh; have := Nat.le_of_ble_eq_true hh; omega
    have h2 : (enc 1 cs * 256 + c.toNat) / 256 = enc 1 cs := by omega
    have h3 : (enc 1 cs * 256 + c.toNat) % 256 = c.toNat := by omega
    rw [dec, h1, Bool.cond_false, h2, h3, ih (fun d hd => h d (by simp [hd])) f _ (by omega)]
    simp

theorem unpack_enc {cs : List Char} (h : Bytes cs) : unpack (enc 1 cs) = String.ofList cs := by
  rw [unpack, dec_enc cs h _ _ le_rfl, List.append_nil]

/-- Append the decimal digits of `n` to a packed text. The first argument is fuel. -/
def pushNat : ℕ → ℕ → ℕ → ℕ
  | 0, a, _ => a
  | f + 1, a, n =>
    bif Nat.blt n 10 then a * 256 + (48 + n) else pushNat f a (n / 10) * 256 + (48 + n % 10)

theorem pushNat_eq (f a n : ℕ) (h : n < f) : pushNat f a n = enc a (Nat.toDigits 10 n) := by
  induction f generalizing n with
  | zero => omega
  | succ f ih =>
    rw [pushNat, Nat.toDigits_eq_ite (by omega)]
    by_cases hn : n < 10
    · have : Nat.blt n 10 = true := Nat.ble_eq_true_of_le hn
      rw [this, Bool.cond_true, ite_eq_left hn]
      simp [enc, Nat.toNat_digitChar_of_lt_ten hn]
    · have : Nat.blt n 10 = false := by
        rw [Bool.eq_false_iff]; intro hh; exact hn (Nat.le_of_ble_eq_true hh)
      rw [this, Bool.cond_false, ite_eq_right hn, ih _ (by omega), enc_append]
      simp [enc, Nat.toNat_digitChar_of_lt_ten (Nat.mod_lt n (by omega : 0 < 10))]

def pushInt (a : ℕ) : ℤ → ℕ
  | .ofNat n => pushNat (n + 1) a n
  | .negSucc n => pushNat (n + 2) (a * 256 + 45) (n + 1)

def pushIdx (a : ℕ) : List ℕ → ℕ
  | [] => a
  | i :: is => pushIdx (pushNat (i + 1) (a * 256 + 32) i) is

/-- `(256 ^ length, packed name)` of a tag. -/
def tagCode : Tag → ℕ × ℕ
  | .magic => (0x10000000000000000000000000000, 0x7065726d2d706f7765722d6e6574)
  | .B => (0x100, 0x42) | .K => (0x100, 0x4b) | .D => (0x100, 0x44) | .H => (0x100, 0x48)
  | .E => (0x100, 0x45) | .M => (0x100, 0x4d) | .T => (0x100, 0x54)
  | .den => (0x1000000, 0x64656e)
  | .WQ => (0x10000, 0x5751) | .WK => (0x10000, 0x574b) | .WV => (0x10000, 0x5756)
  | .WO => (0x10000, 0x574f) | .Win => (0x1000000, 0x57696e) | .bin => (0x1000000, 0x62696e)
  | .Wout => (0x100000000, 0x576f7574) | .bout => (0x100000000, 0x626f7574)
  | .WU => (0x10000, 0x5755)

def pushTag (a : ℕ) (t : Tag) : ℕ := match tagCode t with | (p, c) => a * p + c

def pushLine (a : ℕ) : Record → ℕ
  | (t, is, v) => pushInt (pushIdx (pushTag a t) is * 256 + 32) v * 256 + 10

theorem toList_nat (n : ℕ) : (toString n).toList = Nat.toDigits 10 n := String.toList_ofList

theorem bytes_nat (n : ℕ) : Bytes (toString n).toList := by
  rw [toList_nat]
  intro c hc
  have := Nat.isDigit_of_mem_toDigits (by omega) (by omega) hc
  simp only [Char.isDigit, Bool.and_eq_true, decide_eq_true_eq] at this
  have h := UInt32.le_iff_toNat_le.mp this.2
  exact lt_of_le_of_lt h (by decide)

theorem toString_negSucc (n : ℕ) : toString (Int.negSucc n) = "-" ++ toString (n + 1) := rfl
theorem toString_ofNat (n : ℕ) : toString (Int.ofNat n) = toString n := rfl

theorem pushInt_eq (a : ℕ) (v : ℤ) : pushInt a v = enc a (toString v).toList := by
  cases v with
  | ofNat n => rw [pushInt, pushNat_eq _ _ _ (by omega), toString_ofNat, toList_nat]
  | negSucc n =>
    rw [pushInt, pushNat_eq _ _ _ (by omega), toString_negSucc, String.toList_append, toList_nat]
    simp [enc]

theorem bytes_int (v : ℤ) : Bytes (toString v).toList := by
  cases v with
  | ofNat n => rw [toString_ofNat]; exact bytes_nat n
  | negSucc n =>
    rw [toString_negSucc, String.toList_append]
    intro c hc
    rcases List.mem_append.mp hc with h | h
    · simp at h; subst h; decide
    · exact bytes_nat _ c h

theorem pushIdx_eq (is : List ℕ) (a : ℕ) :
    pushIdx a is = enc a (String.join (is.map fun i => " " ++ toString i)).toList := by
  induction is generalizing a with
  | nil => simp [pushIdx, enc]
  | cons i is ih =>
    rw [pushIdx, ih, pushNat_eq _ _ _ (by omega), List.map_cons, String.join_cons,
      String.toList_append, String.toList_append, enc_append, enc_append, toList_nat]
    simp [enc]

theorem bytes_idx (is : List ℕ) :
    Bytes (String.join (is.map fun i => " " ++ toString i)).toList := by
  induction is with
  | nil => intro c hc; simp at hc
  | cons i is ih =>
    rw [List.map_cons, String.join_cons, String.toList_append, String.toList_append]
    intro c hc
    rcases List.mem_append.mp hc with h | h
    · rcases List.mem_append.mp h with h | h
      · simp at h; subst h; decide
      · exact bytes_nat _ c h
    · exact ih c h

theorem pushTag_eq (a : ℕ) (t : Tag) : pushTag a t = enc a t.name.toList := by
  cases t <;> simp [pushTag, tagCode, Tag.name, enc] <;> ring

theorem bytes_tag (t : Tag) : Bytes t.name.toList := by
  cases t <;> simp [Bytes, Tag.name]

theorem pushLine_eq (a : ℕ) (r : Record) : pushLine a r = enc a r.line.toList := by
  obtain ⟨t, is, v⟩ := r
  simp only [pushLine, Record.line, String.toList_append, enc_append, pushTag_eq, pushIdx_eq,
    pushInt_eq]
  simp [enc]

theorem bytes_line (r : Record) : Bytes r.line.toList := by
  intro c hc
  simp only [Record.line, String.toList_append, List.mem_append] at hc
  rcases hc with (((h | h) | h) | h) | h
  · exact bytes_tag _ c h
  · exact bytes_idx _ c h
  · simp at h; subst h; decide
  · exact bytes_int _ c h
  · simp at h; subst h; decide

/-- Pack up to `k` lines onto `a`, then hand the result and the remaining lines on. -/
def take (go : ℕ → List Record → Bool) : ℕ → ℕ → List Record → Bool
  | 0, a, rs => go a rs
  | _ + 1, a, [] => go a []
  | k + 1, a, r :: rs => take go k (pushLine a r) rs

/-- Do the lines, packed 32 at a time, give exactly these numbers? -/
def check : List ℕ → List Record → Bool
  | [], rs => rs.isEmpty
  | c :: cs, rs => take (fun a rest => Nat.beq a c && check cs rest) 32 1 rs

theorem take_spec (go : ℕ → List Record → Bool) (k a : ℕ) (rs : List Record)
    (h : take go k a rs = true) : ∃ xs ys, rs = xs ++ ys ∧
      go (enc a (String.join (xs.map Record.line)).toList) ys = true := by
  induction k generalizing a rs with
  | zero => exact ⟨[], rs, rfl, by simpa [take, enc] using h⟩
  | succ k ih =>
    cases rs with
    | nil => exact ⟨[], [], rfl, by simpa [take, enc] using h⟩
    | cons r rs =>
      obtain ⟨xs, ys, rfl, h'⟩ := ih _ _ h
      refine ⟨r :: xs, ys, rfl, ?_⟩
      rwa [List.map_cons, String.join_cons, String.toList_append, enc_append, ← pushLine_eq]

theorem bytes_lines (rs : List Record) : Bytes (String.join (rs.map Record.line)).toList := by
  induction rs with
  | nil => intro c hc; simp at hc
  | cons r rs ih =>
    rw [List.map_cons, String.join_cons, String.toList_append]
    intro c hc
    exact (List.mem_append.mp hc).elim (bytes_line r c) (ih c)

theorem check_spec (cs : List ℕ) (rs : List Record) (h : check cs rs = true) :
    String.join (rs.map Record.line) = String.join (cs.map unpack) := by
  induction cs generalizing rs with
  | nil => rw [check, List.isEmpty_iff] at h; subst h; rfl
  | cons c cs ih =>
    obtain ⟨xs, ys, rfl, h'⟩ := take_spec _ _ _ _ h
    rw [Bool.and_eq_true] at h'
    have hc := Nat.eq_of_beq_eq_true h'.1
    rw [List.map_append, String.join_append, ih ys h'.2, List.map_cons, String.join_cons, ← hc,
      unpack_enc (bytes_lines xs), String.ofList_toList]

/-- What `load_net` applies. `codes` is the packed text; both hypotheses are checked by `rfl`. -/
theorem render_eq (N : Net) (codes : List ℕ) (text : List String)
    (h : check codes N.records = true) (ht : codes.map unpack = text) :
    N.render = String.join text := by
  rw [Net.render, check_spec _ _ h, ht]

end Load

/-! ## Strict parser (untrusted; its result is checked against the text above) -/

namespace Load

/-- A natural number in canonical decimal form: digits only, no leading zero, no sign. -/
def parseNat (s : String) : Except String ℕ := do
  let cs := s.toList
  unless !cs.isEmpty && cs.all Char.isDigit && (cs.length == 1 || cs.head? != some '0') do
    throw s!"'{s}' is not a canonical natural number"
  return cs.foldl (fun a c => a * 10 + (c.toNat - 48)) 0

/-- A non-zero integer in canonical decimal form. -/
def parseWeight (s : String) : Except String ℤ := do
  let v : ℤ ← match s.toList with
    | '-' :: cs => return -(← parseNat (String.ofList cs) : ℤ)
    | _ => pure (← parseNat s : ℤ)
  return v

def lexLt : List ℕ → List ℕ → Bool
  | a :: as, b :: bs => a < b || (a == b && lexLt as bs)
  | _, _ => false

/-- Parse a weight file. Anything `SPEC.md` does not allow is an error naming the line. -/
def parse (text : String) : Except String Net := do
  unless text.toList.all fun c => c == '\n' || (' ' ≤ c && c ≤ '~') do
    throw "the file has a character that is neither printable ASCII nor a line feed"
  let lines := (text.splitOn "\n").toArray
  unless 10 ≤ lines.size && lines.back! == "" do
    throw "the header is incomplete or the last line has no line end"
  let lines := lines.pop
  let at' {α} (i : ℕ) (x : Except String α) : Except String α :=
    x.mapError fun e => s!"line {i + 1}: {e}"
  unless lines[0]! == "perm-power-net 1" do throw "line 1: expected 'perm-power-net 1'"
  let mut hdr : Array ℕ := #[]
  for (nm, i) in ["B", "K", "D", "H", "E", "M", "T", "den"].zipIdx 1 do
    match lines[i]!.splitOn " " with
    | [t, v] =>
      unless t == nm do throw s!"line {i + 1}: expected '{nm}', found '{t}'"
      hdr := hdr.push (← at' i (parseNat v))
    | _ => throw s!"line {i + 1}: expected '{nm} <number>'"
  let #[B, K, D, H, E, M, T, den] := hdr | throw "bad header"
  if den = 0 then throw "den is 0"
  if D < 3 * B + K then throw "D < 3 B + K: the input does not fit in the state"
  -- name, ranges of the indices except the last, range of the last (none: dense vector)
  let kinds : Array (String × List ℕ × ℕ) := #[("WQ", [H, E], D), ("WK", [H, E], D),
    ("WV", [H, E], D), ("WO", [H, D], E), ("Win", [M], D), ("bin", [], M), ("Wout", [D], M),
    ("bout", [], D), ("WU", [B], D)]
  let mut rows : Array (Array (Array (ℕ × ℤ))) :=
    kinds.map fun (_, ds, _) => Array.replicate (ds.foldl (· * ·) 1) #[]
  let mut prev : List ℕ := []
  for i in [9:lines.size] do
    let fields := lines[i]!.splitOn " "
    let some k := kinds.findIdx? (·.1 == fields.head!)
      | throw s!"line {i + 1}: unknown record '{lines[i]!}'"
    let (nm, ds, last) := kinds[k]!
    unless fields.length = ds.length + 3 do
      throw s!"line {i + 1}: '{nm}' takes {ds.length + 1} indices and one value"
    let idx ← at' i ((fields.drop 1).dropLast.mapM parseNat)
    let v ← at' i (parseWeight fields.getLast!)
    if v = 0 then throw s!"line {i + 1}: explicit zero"
    unless (idx.zip (ds ++ [last])).all fun (a, b) => a < b do
      throw s!"line {i + 1}: index out of range in '{lines[i]!}'"
    let key := k :: idx
    unless prev.isEmpty || lexLt prev key do
      throw s!"line {i + 1}: {if prev == key then "duplicate" else "out of order"}: '{lines[i]!}'"
    prev := key
    let row := (idx.zip ds).foldl (fun a (x, d) => a * d + x) 0
    rows := rows.modify k (·.modify row (·.push (idx.getLast!, v)))
  let two (k : ℕ) : List Row := (rows[k]!.map Array.toList).toList
  let three (k outer inner : ℕ) : List (List Row) := (List.range outer).map fun h =>
    ((rows[k]!.extract (h * inner) ((h + 1) * inner)).map Array.toList).toList
  let one (k n : ℕ) : List ℤ :=
    ((rows[k]!)[0]!.foldl (fun (a : Array ℤ) (i, v) => a.set! i v) (Array.replicate n 0)).toList
  let N : Net := {
    B, K, D, H, E, M, T, den
    WQ := three 0 H E, WK := three 1 H E, WV := three 2 H E, WO := three 3 H D
    Win := two 4, bin := one 5 M, Wout := two 6, bout := one 7 D, WU := two 8 }
  unless N.wf do throw "parsed network is not well formed"
  unless N.render == text do throw "the file is not the canonical text of the parsed network"
  return N

/-! ## Elaborators -/

open Lean Elab Meta

def natE (n : ℕ) : Expr := mkRawNatLit n
def intE : ℤ → Expr
  | .ofNat n => mkApp (mkConst ``Int.ofNat) (natE n)
  | .negSucc n => mkApp (mkConst ``Int.negSucc) (natE n)
def listE (ty : Expr) (l : List Expr) : Expr :=
  l.foldr (mkApp3 (mkConst ``List.cons [Level.zero]) ty) (mkApp (mkConst ``List.nil [Level.zero]) ty)
def natT : Expr := mkConst ``Nat
def intT : Expr := mkConst ``Int
def listT (t : Expr) : Expr := mkApp (mkConst ``List [Level.zero]) t
def pairT : Expr := mkApp2 (mkConst ``Prod [Level.zero, Level.zero]) natT intT
def rowE (r : Row) : Expr := listE pairT <| r.map fun (c, v) =>
  mkApp4 (mkConst ``Prod.mk [Level.zero, Level.zero]) natT intT (natE c) (intE v)
def rowsE (W : List Row) : Expr := listE (listT pairT) (W.map rowE)
def headsE (W : List (List Row)) : Expr := listE (listT (listT pairT)) (W.map rowsE)

/-- The literal of a network: constructors and raw numerals only. -/
def netE (N : Net) : Expr :=
  mkAppN (mkConst ``Net.mk) #[natE N.B, natE N.K, natE N.D, natE N.H, natE N.E, natE N.M, natE N.T,
    natE N.den, headsE N.WQ, headsE N.WK, headsE N.WV, headsE N.WO, rowsE N.Win,
    listE intT (N.bin.map intE), rowsE N.Wout, listE intT (N.bout.map intE), rowsE N.WU]

/-- Read a file given relative to the source file, else relative to the current directory. -/
def readNear (path : String) : CoreM String := do
  let dir := (System.FilePath.mk (← getFileName)).parent.getD "."
  if ← (dir / path).pathExists then IO.FS.readFile (dir / path)
  else if ← System.FilePath.pathExists path then IO.FS.readFile path
  else throwError "weight file '{path}' found neither from '{dir}' nor from the current directory"

def readNet (path : String) : CoreM (String × Net) := do
  let text ← readNear path
  match parse text with
  | .ok N => return (text, N)
  | .error e => throwError "{path}: {e}"

/-- `net_of_file% "path"` is the network in the file as an explicit literal of type `Net`. -/
syntax (name := netOfFile) "net_of_file% " str : term

@[term_elab netOfFile] def elabNetOfFile : Term.TermElab := fun stx _ => do
  let some path := stx[1].isStrLit? | throwUnsupportedSyntax
  return netE (← readNet path).2

/-- Cut the text after every 32nd line end. -/
def cut (text : String) : List String :=
  let ls := (text.splitOn "\n").dropLast.toArray.map (· ++ "\n")
  (List.range ((ls.size + 31) / 32)).map fun i =>
    String.join (ls.extract (32 * i) (32 * i + 32)).toList

/-- Declare `net.text`, `net.render_eq`, `net.wellFormed` for the constant `net`. -/
def link (net : Name) (text : String) : CoreM Unit := do
  let strT := mkConst ``String
  let chunks := cut text
  let N := mkConst net
  let textN := net ++ `text
  let textC := mkConst textN
  addDecl <| .defnDecl {
    name := textN, levelParams := [], type := listT strT
    value := listE strT (chunks.map mkStrLit), hints := .abbrev, safety := .safe }
  let codes := listE natT (chunks.map fun s => natE (enc 1 s.toList))
  let boolT := mkConst ``Bool
  let tt := mkConst ``Bool.true
  let eqTrue (b : Expr) := mkApp3 (mkConst ``Eq [Level.one]) boolT b tt
  let reflTrue := mkApp2 (mkConst ``Eq.refl [Level.one]) boolT tt
  let thm (n : Name) (type value : Expr) : CoreM Unit :=
    -- synchronous, and with a short message: the kernel's own prints the whole packed text
    withOptions (Elab.async.set · false) do
      try addDecl <| .thmDecl { name := n, levelParams := [], type, value }
      catch e =>
        let msg := ((← e.toMessageData.toString).splitOn "\n").head!
        throwError "the kernel rejects '{n}': '{net}' does not match the file, or is not well \
          formed\n{(msg.take 200).toString}"
  thm (net ++ `wellFormed) (eqTrue (mkApp (mkConst ``Net.wf) N)) reflTrue
  thm (net ++ `check_eq)
    (eqTrue (mkApp2 (mkConst ``check) codes (mkApp (mkConst ``Net.records) N))) reflTrue
  thm (net ++ `unpack_eq)
    (mkApp3 (mkConst ``Eq [Level.one]) (listT strT)
      (mkApp4 (mkConst ``List.map [Level.zero, Level.zero]) natT strT (mkConst ``unpack) codes) textC)
    (mkApp2 (mkConst ``Eq.refl [Level.one]) (listT strT) textC)
  thm (net ++ `render_eq)
    (mkApp3 (mkConst ``Eq [Level.one]) strT (mkApp (mkConst ``Net.render) N)
      (mkApp (mkConst ``String.join) textC))
    (mkAppN (mkConst ``render_eq)
      #[N, codes, textC, mkConst (net ++ `check_eq), mkConst (net ++ `unpack_eq)])

/-- Compare the text that was read with a SHA-256 written in the source (calls `sha256sum`). -/
def checkSha (path text want : String) : CoreM Unit := do
  let out ← IO.Process.output { cmd := "sha256sum" } (some text)
  let got := (out.stdout.splitOn " ").head!
  unless out.exitCode = 0 && got == want do
    throwError "{path}: SHA-256 is '{got}', the source says '{want}'"

/-- `load_net net "path"` declares `net : Net` from the file, `net.text`, and the kernel-checked
theorems `net.render_eq : net.render = String.join net.text` and `net.wellFormed`.
`load_net net "path" sha256 "hex"` also fails when the file is not the one with that hash. -/
syntax (name := loadNet) "load_net " ident str (&" sha256 " str)? : command

/-- `link_net net "path"` proves the same two theorems for a constant `net : Net` that exists
already, against the text of the file. It fails if they differ in any byte. -/
syntax (name := linkNet) "link_net " ident str : command

@[command_elab loadNet] def elabLoadNet : Command.CommandElab := fun stx => do
  let some path := stx[2].isStrLit? | throwUnsupportedSyntax
  let net := (← getCurrNamespace) ++ stx[1].getId
  Command.liftCoreM <| withOptions (maxRecDepth.set · 1000000) do
    let (text, N) ← readNet path
    if let some want := stx[3][1].isStrLit? then checkSha path text want
    addAndCompile <| .defnDecl {
      name := net, levelParams := [], type := mkConst ``Net, value := netE N
      hints := .abbrev, safety := .safe }
    link net text

@[command_elab linkNet] def elabLinkNet : Command.CommandElab := fun stx => do
  let some path := stx[2].isStrLit? | throwUnsupportedSyntax
  Command.liftCoreM do
    link (← realizeGlobalConstNoOverload stx[1]) (← readNear path)

/-! ## Printing the compiled constant back (untrusted reader, independent of the parser) -/

/-- The text of a `Net` literal, by walking the term stored in the module, without `Net.render`. -/
partial def dumpExpr (e : Expr) : Except String String := do
  let nat (e : Expr) : Except String ℕ := match e with
    | .lit (.natVal n) => .ok n
    | _ => .error s!"not a raw numeral: {e}"
  let int (e : Expr) : Except String ℤ := match e with
    | .app (.const ``Int.ofNat _) n => return (← nat n : ℤ)
    | .app (.const ``Int.negSucc _) n => return -((← nat n : ℤ) + 1)
    | _ => .error s!"not an integer literal: {e}"
  let rec list (e : Expr) (acc : Array Expr) : Except String (Array Expr) :=
    match e.getAppFnArgs with
    | (``List.nil, _) => .ok acc
    | (``List.cons, #[_, h, t]) => list t (acc.push h)
    | _ => .error "not a list literal"
  let row (pre : String) (e : Expr) : Except String String := do
    let mut out := ""
    for p in ← list e #[] do
      let (``Prod.mk, #[_, _, c, v]) := p.getAppFnArgs | throw "not a pair"
      out := out ++ s!"{pre} {← nat c} {← int v}\n"
    return out
  let rows (pre : String) (e : Expr) : Except String String := do
    let mut out := ""
    for (r, i) in (← list e #[]).zipIdx do out := out ++ (← row s!"{pre} {i}" r)
    return out
  let heads (pre : String) (e : Expr) : Except String String := do
    let mut out := ""
    for (W, h) in (← list e #[]).zipIdx do out := out ++ (← rows s!"{pre} {h}" W)
    return out
  let vec (pre : String) (e : Expr) : Except String String := do
    let mut out := ""
    for (v, i) in (← list e #[]).zipIdx do
      let v ← int v
      if v ≠ 0 then out := out ++ s!"{pre} {i} {v}\n"
    return out
  let (``Net.mk, a) := e.getAppFnArgs | throw "the constant is not a Net literal"
  unless a.size = 17 do throw "the constant is not a Net literal"
  let mut out := "perm-power-net 1\n"
  for (nm, i) in ["B", "K", "D", "H", "E", "M", "T", "den"].zipIdx do
    out := out ++ s!"{nm} {← nat a[i]!}\n"
  return out ++ (← heads "WQ" a[8]!) ++ (← heads "WK" a[9]!) ++ (← heads "WV" a[10]!)
    ++ (← heads "WO" a[11]!) ++ (← rows "Win" a[12]!) ++ (← vec "bin" a[13]!)
    ++ (← rows "Wout" a[14]!) ++ (← vec "bout" a[15]!) ++ (← rows "WU" a[16]!)

/-- The concatenation of a `List String` literal. -/
partial def dumpText (e : Expr) (acc : String := "") : Except String String :=
  match e.getAppFnArgs with
  | (``List.nil, _) => .ok acc
  | (``List.cons, #[_, .lit (.strVal s), t]) => dumpText t (acc ++ s)
  | _ => .error "not a list of string literals"

/-- `dumpNet mod net out` opens the compiled module `mod` and writes the constant `net` to
`out/net.txt` and `net.text` to `out/text.txt`, for a byte comparison with the published file. -/
unsafe def dumpNet (mod net : Name) (out : System.FilePath) : IO Unit := do
  initSearchPath (← findSysroot)
  withImportModules #[{ module := mod }] {} fun env => do
    let value (n : Name) : IO Expr := do
      let some c := env.find? n | throw <| .userError s!"no constant {n} in {mod}"
      let some v := c.value? | throw <| .userError s!"{n} has no value"
      return v
    IO.FS.createDirAll out
    IO.FS.writeFile (out / "net.txt") (← IO.ofExcept (dumpExpr (← value net)))
    IO.FS.writeFile (out / "text.txt") (← IO.ofExcept (dumpText (← value (net ++ `text))))

end Load
end PermPower
