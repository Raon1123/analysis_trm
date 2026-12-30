# Lean proof about `../weights/weights.json`

Lean 4.37.1, Mathlib v4.37.1. With elan installed:

    lake exe cache get     # prebuilt Mathlib
    lake build
    lake env lean Axioms.lean

The last command must print, for both theorems, `[propext, Classical.choice, Quot.sound]` and nothing else.

| File | Content |
|---|---|
| `PermPow/Model.lean` | The network over the reals, with the real softmax. Read this and the two theorem statements to know what is claimed. |
| `PermPow/Check.lean` | A finite check on a weights file in rational arithmetic, about one address bit of one or two tokens. |
| `PermPow/Load.lean` | Reads the JSON file at compile time and turns it into a Lean term. |
| `PermPow/Sound.lean` | If the check passes, the network is right for every finite item set, permutation, loop count and exponent. |
| `PermPow/Main.lean` | Runs the check on the published weights inside the Lean kernel, and the final theorems. |

`published_million`: items `0 .. n-1`, `n <= 1,000,000`, any permutation, any `k < 2^64`, 64 loops: all 20 output bits at every item are right.

`published_correct`: any finite item set with distinct `W`-bit addresses, `W <= 2^26`, any loop count `T`, any `k < 2^T`.

What it does not cover: floating point. The theorem is about real arithmetic.
