/- Reads the published weights file at compile time and turns it into a Lean term. -/
import Lean
import PermPow.Model

namespace PermPow
open Lean Elab Term

deriving instance ToExpr for Head
deriving instance ToExpr for Weights
deriving instance DecidableEq for Head
deriving instance DecidableEq for Weights
deriving instance Repr for Head
deriving instance Repr for Weights

private def field {α} [FromJson α] (j : Json) (k : String) : Except String α := j.getObjValAs? α k

def headOfJson (j : Json) : Except String Head := do
  return { Q := ← field j "Q", K := ← field j "K", V := ← field j "V", O := ← field j "O" }

def weightsOfJson (j : Json) : Except String Weights := do
  let hs : Array Json ← field j "heads"
  return { S := ← field j "S", c := ← field j "c", E := ← field j "E", e0 := ← field j "e0", D := ← field j "D"
           heads := (← hs.mapM headOfJson).toList, W1 := ← field j "W1", c1 := ← field j "c1"
           W2 := ← field j "W2", c2 := ← field j "c2", U := ← field j "U", u0 := ← field j "u0" }

/-- `weights_from_file% "path"` (relative to the source file) is the `Weights` value stored in that JSON file. -/
elab "weights_from_file% " p:str : term => do
  let dir := (System.FilePath.mk (← getFileName)).parent.getD "."
  let txt ← IO.FS.readFile (dir / p.getString)
  match Json.parse txt >>= weightsOfJson with
  | .ok w => return toExpr w
  | .error e => throwError "cannot read weights: {e}"

end PermPow
