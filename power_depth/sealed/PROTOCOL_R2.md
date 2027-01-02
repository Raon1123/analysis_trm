# Second sealed test of the trained networks (committed before any round 2 candidate was trained)

**Why a second round.** Round 1 (`PROTOCOL.md`, `RESULT.json`) passed 33 of 36: all 18 cells past the limit, 15 of 18 at the
limit. The three misses were training failures. Round 1 stands as reported; this round does not replace it, and its data is spent.

**What was searched between the rounds.** Several recipes, on development seeds of 100 and above that are never scored
(`train/results_r2.jsonl`, `train/results_r2b.jsonl`, `train/results.jsonl`, `train/configs.py`). Single runs of content keys,
L = 3, k = 14 converged only about one time in three, so a candidate is now a fixed procedure with restarts.

**Candidates.** 36 (`train/queue_r2.txt`): the same 12 cells as round 1, new seeds 10, 11, 12, all scored.

| Keys | L | cell at the limit | cell just past it |
|---|---|---|---|
| content (`symA`) | 1, 2, 3 | k = 2, 5, 14 | k = 3, 6, 15 |
| position (`posA`) | 1, 2, 3 | k = 2, 4, 8 | k = 3, 5, 9 |

Each is the output of `train/train_r2b.py` as committed with this file, with its default settings: up to 8 attempts, the first one
accepted by its own validation draws is the candidate; if none is, the attempt with the best validation is. The rule, the number
of attempts and the budget are the same at the limit and past it. A cell past the limit therefore gets at least as many attempts.
A run that crashes is started again with the same command. A run may not be repeated for any other reason.

**Data.** A fresh draw by `draw.py`, by an agent that takes no part in training, seed from the operating system: 200 single
n-cycles and 200 uniform random permutations for each of n = 32, 64, 128. Only the SHA-256 is published before scoring
(`COMMITMENT_R2.json`), after which the candidates are frozen (`CANDIDATES_R2.json`) and scored once.

**What this does not test.** Training mixes in sizes up to n = 144, so n = 64 and 128 are inside the training range. Growth in
size beyond training is not claimed from this round (round 1 trained at n = 34 or less). A sealed permutation of n >= 32
appears in training with probability below 1e-25.

**Scoring.** `sealed/score_all_r2.py`, plain argmax, once per candidate. Reported: share of right tokens and share of permutations
with every token right.

**Pass rule, per candidate** (unchanged from round 1).
- At the limit: at least 99% of tokens right on each of the six sets.
- Just past it: at most 50% of tokens right and no permutation fully right, on each of the three n-cycle sets.

A row (keys, L) passes if all six of its candidates pass. All failures are reported.

**What a pass means.** Past the limit it shows that this training procedure did not find a solution; that none exists in the model
class is the Lean theorem, not this test.
