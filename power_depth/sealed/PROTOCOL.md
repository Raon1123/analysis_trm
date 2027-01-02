# Sealed test of the trained networks (fixed before any sealed data was drawn)

**Candidates.** All 36 runs in `train/queue1.txt`, last weights, no selection: every seed is scored, good or bad.
Three seeds per cell. Both cells of a pair use the same recipe and budget; the target is the final answer only.

| Keys | L | cell at the limit | cell just past it |
|---|---|---|---|
| content (`symA`) | 1, 2, 3 | k = 2, 5, 14 | k = 3, 6, 15 |
| position (`posA`) | 1, 2, 3 | k = 2, 4, 8 | k = 3, 5, 9 |

**Data.** Drawn by an agent that takes no part in training, seed from the operating system, for n = 32, 64, 128:
200 single n-cycles and 200 uniform random permutations per n. The same permutations are used for every candidate.
Only the SHA-256 is published before scoring; the file is added to the repository afterwards.
Training used n = 8–16 (L = 1), 12–20 (L = 2) and 30–34 (L = 3), so n = 64 and 128 also test growth in size. Only at
n = 32, L = 3 can a sealed permutation have been drawn in training; its probability is below 1e-28 per pair.

**Scoring.** `train/score.py`, plain argmax (`tie_tol = 0`), once per candidate. Reported: share of right tokens and share
of permutations with every token right.

**Pass rule, per candidate.**
- At the limit: at least 99% of tokens right on each of the six sets.
- Just past it: at most 50% of tokens right and no permutation fully right, on each of the three n-cycle sets.
  (On random permutations short cycles make many answers easy, so no threshold is set there; the numbers are reported.)

**The claim "trained networks agree" passes for a row if all six of its candidates pass.** Failures are reported as they are.

The repository's own `transformers_baseline.py` (arm B) is outside this protocol and reported separately as exploratory.
