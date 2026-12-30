# A trained looping transformer, proved right on every permutation

One transformer block, applied once per binary digit of `k`, takes a permutation and returns its `k`-th power. It has 60 nonzero weights, all multiples of 1/4, found by gradient descent and then rounded.

- **Proved in Lean 4** about the text of `weights/weights.json`: right for every permutation of up to 1,048,576 items and every `k < 2^64`, with the real softmax in exact arithmetic. With 64 loops it is right for all items with distinct `W`-bit addresses if and only if `W <= 1,442,094,760`.
- **Checked independently** in exact interval arithmetic: all 3,628,800 permutations of ten items at every distinct power, and sealed permutations of 100, 10,000 and 1,000,000 items. No errors.
- **Not covered:** floating-point execution.

| Start here | |
|---|---|
| `SPEC.md` | The network, exactly |
| `lean/` | The proof, and how to check it |
| `LIMITS.md` | Where it breaks, and why |
| `TRAINING.md` | How it was trained, and how often that works |
| `verifier/` | The independent exact checker and its logs |
| `sealed/` | The sealed test: commitment, result, opened data |
| `RELATED.md` | Closest earlier work, and what can and cannot be called new |
| `pipeline.py` | Random weights to certified weights in one command |
| `certify.py` | The finite check in Python |
| `page/` | Source of the results page |
| `lineage/` | Checkpoints, logs and scripts behind the published weights |

Two design choices to know about: the block's weights are shared across address bits as well as across loops, and `k` is read one digit per loop, lowest first.
