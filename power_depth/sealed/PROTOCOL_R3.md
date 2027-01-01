# Third sealed test: the width one layer needs for k = 3 (committed before any round 3 candidate was trained)

**Model.** One layer of the repository's `transformers_baseline.py`, learned positions, 4 heads, MLP inner size 256: no relabelling
symmetry, so the depth theorem does not cover it. Only the width d changes. Rounds 1 and 2 tested a different claim and stand as reported.

**What was found before (exploratory, seeds 0, 1, 2, `width/`).** W(n, 3), the least width where at least 2 of 3 seeds get 99% of
held-out n-cycle tokens right, lies in these intervals (widest failing width, narrowest working width]:

| n | 10 | 12 | 16 | 20 | 24 |
|---|---|---|---|---|---|
| W(n, 3) | (16, 24] | (16, 24] | (32, 40] | (40, 48] | (48, 64] |

Two runs, (24, 24) and (24, 40) at seed 2, were unfinished when this was written; two seeds had already failed in each, so they cannot change W.

**The two laws named in advance both fail the test in `width/PLAN.md`.** W = c·n needs c > 2 (n = 16) and c ≤ 2 (n = 12): it fails only just.
W = c·log₂((n−3)!) needs c > 1.30 (n = 10) and c ≤ 0.98 (n = 24). Looking afterwards for a law that fits, c·log₂(n!) does, with c between 0.734 and
0.786. So do c·n·log₂n and c·n^1.25: the data do not single one out. Because that law was chosen after seeing the data, it needs new data. This round is that test.

**Cells.** Sizes not used before; 5 new seeds (20 to 24) per cell; 60 candidates (`width/r3.txt`). Widths sit outside the predicted interval on purpose.

| n | predicted W by 0.734–0.786·log₂(n!) | W if it were 2n | predicted to fail, k = 3 | predicted to work, k = 3 | control, k = 2 |
|---|---|---|---|---|---|
| 14 | 26.7–28.6 | 28 | d = 24 | d = 32 | d = 24 |
| 18 | 38.6–41.3 | 36 | d = 32 | d = 48 | d = 32 |
| 22 | 51.3–55.0 | 44 | d = 44 | d = 64 | d = 44 |
| 28 | 71.9–77.0 | 56 | d = 60 | d = 88 | d = 60 |

n = 14, 18, 22 lie between the sizes already seen; n = 28 lies beyond them. At n = 22 and 28 the narrow width would be enough if W were 2n.

**Training.** `width/width.py` as committed with this file, main-run settings except a step cap of 120,000 instead of 60,000, the same for every
cell, because runs at n = 24 often reached the old cap. One run per candidate, no restarts. A crashed run is started again with the same command; a run may
not be repeated for any other reason.

**Data.** `draw_r3.py`, run by an agent that takes no part in training, seed from the operating system: 1,000 n-cycles and 1,000 uniform permutations
for each n, all from the 1 in 16 permutations never used in training. The chance that any one of them was also
among the draws a candidate used to decide when to stop is about 4% in all, and one such row moves a score by at most 0.1 points. Only the SHA-256 is committed before scoring (`COMMITMENT_R3.json`); then the candidates are frozen (`CANDIDATES_R3.json`) and scored once.

**Scoring** (`score_all_r3.py`, plain argmax). A candidate *works* if at least 99% of its n-cycle tokens are right.
- Predicted to work, and the k = 2 control: passes if at least 3 of 5 candidates work.
- Predicted to fail: passes if at most 2 of 5 work.
- The prediction holds at a size n if all three of its cells pass. It is confirmed if it holds at all four sizes. Every miss is reported.

**How to read the outcome.**
- A "predicted to fail" cell where 3 or more candidates stopped at the step cap passes by the rule but is reported as not settled at this budget.
- If "predicted to work" misses at n = 28, the cause may be training rather than width: at n = 24 one seed of three failed even at d = 128.
- A failing network shows that this training does not find a solution at that width. It does not prove that none exists: n = 16, d = 32 had one working seed
  in three. The Lean theorem bounds the bits in the attention sum, not the width.
- This round cannot tell c·log₂(n!) from c·n·log₂n or c·n^1.25; it can only tell such growth from W = 2n.
