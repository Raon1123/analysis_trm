# perm_power: complement to PR #14, permutation powers without weight sharing across address bits

One weight-tied transformer block, looped, maps a permutation `sigma` and a power `k` to `sigma^k`.
`k` is an input, and the number of items varies. Results are exploratory; nothing else in this repository is touched.

**This is a complement to PR #14 (`provable_looped/`), which is the main result:** it came first, with 60 weights and final-answer training.
Here the question is what happens with less built-in structure: dense matrices, no sharing across address bits, and all digits of `k` in the
starting state. `HANDOFF.md` (Korean) compares the two.

| | first version (`weights/small`) | full size |
|---|---|---|
| items, powers | up to 64, below 2^8 | up to 2^20, below 2^64 |
| weights | trained, 1,228 non-zero, grid 1/64 | trained, 1,403 non-zero, grid 1/1024 (`weights/full`) |
| Lean theorem | `PermPower.Small.trained_net_correct` | `PermPower.Full.trained_net_correct` |
| both bounds are sharp | `trained_net_breaks`, `trained_net_power_limit` in `PermPower.Small` | the same in `PermPower.Full` |

No `sorry` and no `native_decide`; axioms `propext`, `Classical.choice`, `Quot.sound`.

- `SPEC.md` exact meaning of the network and of the weight file
- `train/` `trace.py` (from a random start, step supervision and noise), then `certify.py` (certified fine-tuning, pruning,
  rounding), then `export.py`. The published full-size weights come from a hand-steered chain of runs (`weights/full/provenance`);
  `recipe.sh SEED OUT` is the same idea as one fixed script; after it was frozen, new seeds 201 to 204 all succeeded
  (4 of 4; `weights/seed201` to `seed204`, 4,450 to 4,707 non-zero weights), each proved in Lean (`Nets/Seed201.lean` to `Seed204.lean`). `train.py` trains with weaker supervision and does not reach the goal yet.
- `lean/` `PermPower/Model.lean` is the statement to read; `DESIGN.md` explains the proof. Build with `lake exe cache get && lake build Nets`.
  Trust the build's exit code: after a failed build the log can still print a harmless-looking axiom line.
  `lean/make_net.sh NAME DOC` finds a certificate for `weights/name/net.txt` and writes `Nets/NAME.lean`.
- `verify/` independent interval-arithmetic checker written from `SPEC.md` alone; `RESULTS.md`, `SEALED.md`
- `page/` the public page, with the same weights run in the browser
