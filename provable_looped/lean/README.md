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
| `PermPow/File.lean` | Kernel-checked link to the file: writing the embedded weights out again gives its exact text. Also the theorem as a plain equation, `published_million_decoded`. |
| `PermPow/Main.lean` | Runs the check on the published weights inside the Lean kernel, and the final theorems. |

`published_million`: items `0 .. n-1`, `n <= 1,000,000`, any permutation, any `k < 2^64`, 64 loops: all 20 output bits at every item are right.

`published_correct`: any finite item set with distinct `W`-bit addresses, `W <= 2^26`, any loop count `T`, any `k < 2^T`.

Independent check (tools ship with the Lean toolchain):

    export LEAN_PATH=$(lake env printenv LEAN_PATH)
    for m in Model Check Load Sound Main File; do leanchecker PermPow.$m; done
    leanexport PermPow.File -- PermPow.published_million_decoded > pm.export   # then run nanoda_bin on it

`PermPow/Limits.lean` holds the exact limits (explained in `../LIMITS.md`). `published_threshold`: with 64 loops the network is right for all item sets with distinct `W`-bit addresses, all permutations and all `k < 2^64` if and only if `W <= 1442094760`. `published_capacity`: `W` bits serve `n` items if and only if `n <= 2^W`.

`PermPow/Seeds.lean` (not in the default build; `lake build Seeds`, about 2 minutes) gives the same theorem for 14 other networks from the seed study.

What it does not cover: floating point. The theorem is about real arithmetic.
