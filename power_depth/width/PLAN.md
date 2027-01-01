# One layer, no symmetry: does the width needed for k = 3 grow with n? (exploratory; written before the main runs)

**What the theorem says.** `lean/PowerDepth/OneLayer.lean`: for 3 ≤ k ≤ n, one attention layer of any kind needs at least (n−k)!
different values of the attention sum at a token, i.e. log₂((n−k)!) bits. For k = 2, n values are enough. At k = 3 that is 12, 18, 33,
48 and 65 bits for n = 10, 12, 16, 20, 24.

**What it does not say.** It bounds bits, not width. A float32 coordinate could hold up to about 24 bits, so the theorem alone excludes
none of the (n, d) below except very narrow ones. The experiment asks how many bits per coordinate a *trained* layer uses.

**Model.** The repository's `transformers_baseline.py`, 1 layer, learned positions, 4 heads, final answer only. Only the width d varies;
the MLP inner size is fixed at 256, otherwise a width effect could be an MLP effect.

**Grid.** n = 10, 12, 16, 20, 24; d = 8, 16, 32, 64, 128; k = 2, 3; seeds 0, 1, 2. One permutation in 16 is held out; accuracy is on 1,024
held-out n-cycles. Step size chosen on seed 100 only (`pilot_*.jsonl`).

**Measure.** W(n, k) = the least d at which at least 2 of 3 seeds get ≥ 99% of held-out n-cycle tokens right. The full accuracy table is
reported too. A run that stops at the step cap with its loss still falling is marked "not settled", never "failed".

**Prediction.** W(n, 2) stays small (≤ 16, or at most grows slowly); W(n, 3) grows with n, and W(n, 3) / W(n, 2) grows.
**Against it:** W(n, 3) the same for n = 10 and 24, or W(n, 2) growing just as fast.

**Controls, run on the cells next to the boundary.**
1. MLP inner size 1024 instead of 256: if a failing cell then succeeds, the MLP was the limit, not the sum.
2. Four times the step cap: if a failing cell then succeeds, it was slow training.

**Settings fixed after the pilot, before the main runs.** Step size 3e-3 (1e-2 was no better overall on n = 16), step cap 60,000, because at
24,000 steps the loss at n = 16, d = 16 and 32 was still falling. Main runs: `main.jsonl`, in the order of `main.txt` (all of seed 0 first).
