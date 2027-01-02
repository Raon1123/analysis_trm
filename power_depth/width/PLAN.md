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

## Controls as run (added after the 150 main runs, before any control run)

- **Cells:** the widest width below W(n, k), all three seeds (`controls.txt`, 27 runs): k = 3 at (n, d) = (10, 16), (12, 16), (16, 32),
  (20, 32), (24, 32); k = 2 at d = 8 for n = 12, 16, 20, 24. W(10, 2) = 8 is the narrowest width tried, so it has no cell below it.
- **One change to control 2.** Most failing runs stopped on the plateau rule (< 2% gain in 6,000 steps), not on the cap, so a larger cap alone
  would leave them unchanged. The patience is therefore multiplied by four as well: cap 240,000, patience 24,000.
- **Added to control 2, not boundary cells:** (24, 64) and (24, 128) at k = 3, seed 2. Both are above W(24, 3) and failed in the main run.
- **Reading.** A cell changes if at least 2 of 3 seeds reach 99% under the control. If that happens under control 2, W(n, k) from the main runs is
  a statement about the training budget, not about the layer.
- Files: `control_mlp.jsonl` (control 1), `control_long.jsonl` (control 2).

## Finer widths (added while the controls were running, before any run at these widths)

- **Grid:** k = 3, d = 24, 40, 48, n = 10, 12, 16, 20, 24, seeds 0, 1, 2 (`fine.txt`, 45 runs, `fine.jsonl`), main-run settings. k = 2 is not
  repeated: every k = 2 run at d ≥ 16 already reached 100%.
- **Measure:** W(n, 3) by the same rule on the joined grid d = 8, 16, 24, 32, 40, 48, 64, 128. Each n gives an interval (next narrower width, W].
- **Growth test:** a law W = c·x is consistent with the data if one c lies in the intervals of all five n. It is tested for x = n and for
  x = log₂((n−3)!). Known beforehand: on the main grid one c exists for x = n, and none for x = log₂((n−3)!) (n = 10 needs c > 1.3,
  n = 24 needs c < 1.0). n = 10 rests on runs that stopped at the step cap, so control 2 may move it.
- **Dependence on control 2:** if the longer runs move W at any k = 3 cell, the widths here are thresholds at the main-run budget, not
  properties of the layer, and will be reported as such.

## Outcome of the growth test, and the sealed round

Both laws named above fail it (W = c·n only just). The follow-up with new sizes and seeds is fixed in `../sealed/PROTOCOL_R3.md`.
`width.py` gained the option `--save` for it; the option changes nothing else.

## Why n = 28 failed in round 3 (added after the sealed result, before any of these runs; exploratory)

In round 3 no k = 3 network reached 99% at n = 28, at d = 60 or d = 88. Two explanations: d = 88 is too narrow, or this training recipe stalls at n = 28.

- **Arm A, width:** n = 28, k = 3, d = 128 and 192, seeds 30, 31, 32, round 3 settings (`n28.txt`, `n28_wide.jsonl`).
- **Arm B, training:** n = 28, k = 3, d = 88, same seeds, step size 1e-3 instead of 3e-3, otherwise the same (`n28_lr.txt`, `n28_lr.jsonl`). It runs after arm A.
- A cell works if at least 2 of 3 seeds get 99% of held-out n-cycle tokens right.

| Outcome | Reading |
|---|---|
| A works at 128 or 192, B fails | more width helps; the width this training needs at n = 28 is above 88 and the fitted curve is too low |
| A fails, B works | the recipe stalled; d = 88 is enough and the round 3 miss was a training failure |
| both work | either change is enough; the miss does not show that 88 is too narrow |
| both fail | not resolved by these runs |

The result of round 3 does not change whatever comes out.

**Outcome.** Arm A: 0 of 3 at d = 128 and 0 of 3 at d = 192. Arm B: 1 of 3 (90.8, 99.04, 94.1%; the last stopped at the step cap, so it is not settled). Both cells miss the
2-of-3 rule, so by the table this is **not resolved**. Details: `RESULTS.md`, section 5.
