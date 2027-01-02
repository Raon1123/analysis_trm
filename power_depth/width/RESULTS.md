# How wide must one layer be for k = 3? Results

One layer of the repository's `transformers_baseline.py`, learned positions, 4 heads, MLP inner size 256. Only the width d changes.
Plan: `PLAN.md`. Sealed rules: `../sealed/PROTOCOL_R3.md`. Tables from `python table.py main.jsonl` (also `fine`, `control_mlp`, `control_long`, `r3`).

**In short.** The width a trained layer needs for k = 3 grew with n, from 24 at n = 10 to 64 at n = 24, while k = 2 never needed more than 16.
A growth law fitted to those sizes was then tested on sealed data at four new sizes. **It held at n = 14, 18 and 22 and missed at n = 28, so by the
rule set in advance it is not confirmed.** At n = 28 no k = 3 network trained at either width. Later runs at n = 28
(section 5) did no better with wider layers; a smaller step size at the same width 88 gave one working network in three. Why n = 28 missed is not settled.

## 1. Exploratory runs (seeds 0, 1, 2)

Held-out n-cycle tokens right, %, k = 3. † = stopped at the step cap below 99%: not settled, not a failure.

| n | d = 8 | 16 | 24 | 32 | 40 | 48 | 64 | 128 |
|---|---|---|---|---|---|---|---|---|
| 10 | 27.9 / 25.3 / 26.0 | 99.7 / 90.2† / 89.1† | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 |
| 12 | 18.1 / 17.0 / 17.2 | 58.3 / 54.7 / 60.7 | 95.6† / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 |
| 16 | 9.4 / 9.9 / 8.5 | 57.3† / 33.3 / 14.9 | 83.6 / 60.7† / 48.2 | 73.5 / 100 / 78.4 | 100 / 100 / 99.4 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 |
| 20 | 7.1 / 6.7 / 6.9 | 29.0 / 19.4 / 18.0 | 35.0 / 26.6 / 44.1 | 59.5 / 53.2 / 56.0 | 90.8† / 91.6† / 80.5 | 100 / 100 / 100 | 100 / 99.9 / 100 | 100 / 100 / 100 |
| 24 | 5.0 / 5.1 / 4.9 | 10.1 / 6.1 / 7.6 | 27.8 / 32.1 / 58.7 | 39.2 / 62.2† / 38.4 | 50.8 / 40.0 / 71.6† | 97.6 / 97.5† / 17.7 | 100 / 100 / 73.3 | 100 / 100 / 12.7 |

W(n, k) = least width where at least 2 of 3 seeds reach 99%:

| n | 10 | 12 | 16 | 20 | 24 |
|---|---|---|---|---|---|
| W(n, 3) | 24 | 24 | 40 | 48 | 64 |
| W(n, 2), widths 8, 16, 32, 64, 128 only | 8 | 16 | 16 | 16 | 16 |

Every k = 2 run at d ≥ 16 reached 100%. At d = 8 the seeds disagree (45 to 100% at n = 24).

**Against the plan.** W(n, 3) grows and W(n, 2) stays at 16 or less, as predicted. On the grid of the plan (powers of two) the ratio was 4, 2, 4, 4, 4: the
predicted growth of the ratio was not seen there.

## 2. Controls on the widest main-grid width below W (d = 16 for n = 10, 12; d = 32 for n = 16, 20, 24)

- **MLP inner size 1024 instead of 256:** no k = 3 cell changes. The MLP size is not what limits these cells.
- **Four times the step cap and the patience:** no k = 3 cell changes. At n = 12, 20 and 24 all nine runs stop again between 41 and 69%. At n = 10, d = 16 the
  seeds end at 100, 93.9† and 97.8†, so that cell is still not settled.
- k = 2, n = 12 falls from 16 to 8 under both controls. The other k = 2 cells stay.
- Seed 2 at n = 24 does not recover with four times the steps, at d = 64 (76.7%) or d = 128 (15.7%). Some failures are bad solutions, not lack of width.

The finer widths 24, 40, 48 were not repeated under the controls.

## 3. Growth laws

- Named before the finer widths were run: W = c·n fails, but only just (n = 16 needs c > 2, n = 12 needs c ≤ 2, and n = 12 rests on one cell).
  W = c·log₂((n−3)!) fails (n = 10 needs c > 1.30, n = 24 needs c ≤ 0.98).
- Found afterwards: W ≈ 0.76·log₂(n!) fits. So do c·n·log₂n and c·n^1.25.

## 4. Sealed round 3 (seeds 20 to 24, sizes not used before, 1,000 sealed n-cycles per size)

Number of networks, of five, with at least 99% of sealed n-cycle tokens right (`../sealed/RESULT_R3.json`):

| n | k = 3, predicted to fail (pass: ≤ 2) | k = 3, predicted to work (pass: ≥ 3) | k = 2 at the narrow width (pass: ≥ 3) | prediction |
|---|---|---|---|---|
| 14 | d = 24: 1 | d = 32: 4 | 5 | holds |
| 18 | d = 32: 0 | d = 48: 5 | 5 | holds |
| 22 | d = 44: 0 | d = 64: 5 | 5 | holds |
| 28 | d = 60: 0 | d = 88: **0** | 5 | **missed** |

11 of 12 cells pass; 3 of 4 sizes hold; the rule asked for all four. Token accuracy at n = 28: d = 88 gives 6.6, 65.2, 53.8, 14.4, 6.4%; d = 60 gives 94.1, 14.5, 65.3,
14.7, 15.0%. All ten stopped on the plateau rule, none at the cap.

- The narrow cell at n = 28 passes by the rule but is no evidence: the wide one failed too.
- At n = 22 a width of 2n = 44 was not enough for any of five seeds, while 64 was enough for all. Growth in proportion to n with a factor a little above 2 is not ruled out.
- The edge is not sharp. At n = 14, d = 24 one seed scored 99.7% and another 98.7%; at n = 18, d = 32 one scored 98.5%.

## 5. Why n = 28 missed (exploratory, seeds 30, 31, 32, after the sealed result)

The reading of each outcome was written in `PLAN.md` before the runs. k = 3, held-out n-cycle tokens right, %. † = stopped at the step cap. Data: `n28_wide.jsonl`, `n28_lr.jsonl`.

| arm | d | step size | seed 30 | seed 31 | seed 32 | at least 99% |
|---|---|---|---|---|---|---|
| A, wider | 128 | 3e-3 (as in round 3) | 14.8 | 4.2 | 4.0 | 0 of 3 |
| A, wider | 192 | 3e-3 (as in round 3) | 3.7 | 3.8 | 4.3 | 0 of 3 |
| B, smaller step | 88 | 1e-3 | 90.8 | **99.04** | 94.1† | 1 of 3 |

- **By the rule set before the runs (2 of 3 seeds) both arms fail, so the question is not resolved.**
- More width did not help at this step size. Five of the six wide networks stayed near chance (1/28 = 3.6%) and all six stopped on the plateau rule within 14,000 steps. They
  stopped before learning the task, so they say nothing about how much width is needed.
- One network of width 88 passes, so width 88 does not rule out n = 28. It passes narrowly: 99.04% of tokens and 75% of whole permutations.
- At width 88 the three networks with the smaller step (90.8 to 99.04%) all did better than the five of round 3 (6.4 to 65.2%). The seeds differ, and the smaller step also trained
  for longer (73,500 to 124,000 steps against 12,500 to 38,000), so step size and training length are not separated.
- Together this points to training more than to width. It is not a test of that.

## 6. What this does and does not show

- It is about what this training finds. A failing network does not prove that no such layer exists: n = 16, d = 32 had one working seed in three.
- The Lean bound (`OneLayer.lean`) is on the bits in the attention sum, not on the width. The growth here has the direction that bound suggests. It does not follow from it.
- Changes from the plan, each written down before the runs it affects: patience raised with the cap in control 2; finer widths added; step cap 120,000 in round 3.

**Open.** The width needed at n = 28. It takes a recipe that trains reliably there: step size 1e-3, a higher step cap, more seeds, and widths on both sides of 88.
