# perm_power: a trained looping transformer for permutation powers, proved right in Lean

One weight-tied transformer block, looped, maps a permutation `sigma` and a power `k` to `sigma^k`.
`k` is an input, and the number of items varies. Results are exploratory; nothing else in this repository is touched.

| | first version (`weights/small`) | full size |
|---|---|---|
| items, powers | up to 64, below 2^8 | up to 2^20, below 2^64 |
| weights | trained, 1,228 non-zero, grid 1/64 | in training |
| Lean theorem | `PermPower.Small.trained_net_correct`, no `sorry`, standard axioms | the general theorem `check_sound` applies |

- `SPEC.md` exact meaning of the network and of the weight file
- `train/` `trace.py` (from a random start, step supervision and noise), then `certify.py` (certified fine-tuning, pruning,
  rounding), then `export.py`. `train.py` trains with weaker supervision and does not reach the goal yet.
- `lean/` `PermPower/Model.lean` is the statement to read; `DESIGN.md` explains the proof. Build with `lake exe cache get && lake build Nets`.
  A certificate comes from `python3 mkcert.py ../weights/small/net.txt --out ../weights/small/cert.txt`.
- `verify/` independent interval-arithmetic checker written from `SPEC.md` alone, and the hashes of the sealed test data
- `page/` the public page, with the same weights run in the browser
