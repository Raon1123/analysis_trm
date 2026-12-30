# Independent exact checker

Written from `../SPEC.md` and `../weights/weights.json` only; it uses no code from the training, export, certificate or Lean parts.
C++17, no libraries; `tests.py` needs Python 3 with mpmath. `make` builds `all10`, `big`, `test_core`. At most 2 threads.

## What the enclosures prove

No floating point enters a proved quantity (it is used only to print times and margins).

- **Linear parts.** Weights are integers over 4. States, scores, `y`, `W1 y + c1` and `y + W2 relu + c2` are held as 64/128-bit integers with fixed
  binary scales, exact or as intervals `[lo, hi]` with outward rounding. Magnitude bounds that exclude overflow are checked when the weights are loaded.
- **exp.** `exp(-a)`, `a = i + j/256 + r`, is a product of three enclosures. `exp(-1)`, `exp(-j/256)` and `exp(-r)` come from the Taylor series; for
  `0 <= t <= 1` its terms decrease and alternate, so the remainder after an even term lies between minus the next term and 0. All operations are
  rounded outward at 2^-62. For `a >= 48` the enclosure is `[0, 2^-62]` (checked from the table, by monotonicity).
- **Softmax.** With weights relative to the largest score, `sum_j A_ij v_j = v_J + (sum_j w_j (v_j - v_J)) / Z`; numerator and `Z` are enclosed and divided outward.
- **States.** After the clamp, a state is replaced by an exact number only if `lo == hi` and it is a multiple of 1/4 (for these weights: an interval
  entirely beyond +1 or -1). Otherwise the fast paths stop and the run is redone with interval states (`Generic`: all `all10` runs; `big` up to n = 300), or reported undecided.
- **Outputs.** A bit is right only if the enclosure of `U x + u0` lies strictly on the correct side of 0, `wrong` if strictly on the other side, else `undecided`.

Expected answers are computed by composing the permutation (`all10`) or from its cycles (`big`), separately from the network code.
The programs check the listed inputs only; they are not a proof for other inputs. Trusted: this code, g++, the hardware.

## all10

    ./all10 --log results/all10_shards.log        # resumes: finished shards are read back from the log
    ./all10 --from 0 --to 9 --log part.log        # some of the 360 shards
Options: `--weights f --n 1..10 --W w --shards s --threads 1|2 --no-group --no-rand64 --no-powers --selfcheck --seed s --quiet`.
Exit code 0 only if every output bit is proved right.

Each (sigma, k) is run from the embedding through all its loops; nothing is shared between different k or different permutations except the embedding of
sigma, which does not depend on k. One reuse inside a run: address bits whose complete input column (address bit and sigma-address bit of all tokens) is
the same undergo the same arithmetic in every loop, because per-bit parameters are shared and the attention matrix is common. One representative
column is computed, and its score contribution is multiplied by the number of such bits (for addresses 0..9 and W = 20: bits 4..19). `--no-group` switches this off.
`--selfcheck` repeats each run with the generic interval path and compares all proved signs.

The random 64-bit exponent of a permutation is a fixed function of `--seed` and its lexicographic rank.

## big

    ./big PROBLEM                       # T = 64, all tokens, O(n W) per loop
    ./big PROBLEM --sample 16           # also compare 16 random tokens per loop with a sum over all n keys
    ./big PROBLEM --mode both           # compare every token in every loop with brute force (n^2)
    ./big PROBLEM --mode brute          # brute force only
Other options: `--weights f --T t --threads 1|2 --no-memo --seed s --out prefix` (writes the answered addresses, one per line, to `prefix.<exponent index>.txt`;
a bit not proved positive is written as 0). `--inject-fault` falsifies one shortcut state, to test the comparison.
Exit code 0 only if every output is proved right and no comparison disagrees.

Problem file: whitespace-separated text, `#` starts a comment.

    n W
    addresses range                     (or: addresses list a_0 ... a_{n-1}, distinct, < 2^W)
    sigma s_0 ... s_{n-1}               (item indices, not addresses: item i is mapped to item s_i)
    exponents m k_1 ... k_m             (decimal, each < 2^64)

n up to 2^24, W up to 40. `make_problem.py n W out.txt [--k m] [--seed s] [--shape uniform|cycle|short] [--random-addresses]` writes random examples.

**Shortcut.** In every loop the program checks on the actual exact states: (1) at each bit the keys of all tokens take at most two values, so each key
token has a W-bit code; (2) the n codes are distinct; (3) for each token the code that maximises its score bit by bit belongs to an existing token j*.
A score is a sum over bits, so relative to j* the other tokens have total weight at most `R = prod_b (1 + exp(-delta_b)) - 1`, where `delta_b >= 0` is the
smallest score gap at bit b over the query states present. The attention output is then within `R * (range of v)` of `v_{j*}`, and the update is enclosed
with that interval. If a check fails the shortcut is abandoned and the reason printed. The update of a (token, bit) depends only on its own state and the
state of j* at that bit; each occurring pair is evaluated once per loop and looked up (`--no-memo` evaluates every one).
The comparison with brute force requires: same j*, brute-force weight sum not above R, overlapping attention enclosures, same exact new state.

## Tests (`python3 tests.py exp | trace | control | bigcontrol | count`)

- `exp`: 100,599 general and 12,292 + 12,289 tabulated enclosures all contain the mpmath value (70 digits); width at most 36 * 2^-62.
- `trace`: 60 small networks (8 with the published weights, 52 damaged ones), evaluated directly from the spec in mpmath: all 15,125 states and outputs are inside
  their enclosures, 2,611 of them strictly between -1 and 1.
- `control`: `all10 --n 5 --W 4` with each of the 60 nonzero weights negated or zeroed. Published weights: 0 errors. Negated: 44 of 60 give proved-wrong outputs;
  zeroed: 43 of 60. The other 16 and 17 changes leave all n = 5 outputs proved right.
- `bigcontrol`: the same 120 corruptions in `big` (n = 60, two exponents): 85 proved wrong, 1 undecided only, 34 right; counts equal in `both` and `brute` modes, no disagreement.
- `count`: number of (sigma, k) pairs and loops from cycle types only; equals the counts of `all10` for n = 5, 6, 7, 10.

## Results

Weights sha256 `a1b497347a109b40559d732a94bb19ca9dd6eb079092861e684a17267c03670d`. 2 threads, Xeon 2.1 GHz, 4 cores shared with other jobs. Raw output in `results/`.

| run | network runs | token outputs | proved wrong | undecided | smallest proved output | wall |
|---|---|---|---|---|---|---|
| `all10`, every k in 0..ord-1 | 39,020,911 | 390,209,110 | 0 | 0 | 22.75 | 881 s (both rows) |
| `all10`, one random 64-bit k each, T = 64 | 3,628,800 | 36,288,000 | 0 | 0 | 22.75 | |
| `big` n = 100, W = 20, 200 exponents, every state compared with brute force | 200 | 20,000 | 0 | 0 | 22.75 | 54 s |
| `big` n = 100, W = 7, 200 exponents, brute force only | 200 | 20,000 | 0 | 0 | 22.75 | 11 s |
| `big` n = 2,000, W = 20, 3 exponents, every state compared | 3 | 6,000 | 0 | 0 | 22.75 | 6.5 s |
| `big` n = 2,000, W = 11, one cycle, brute force only | 2 | 4,000 | 0 | 0 | 22.75 | 3.2 s |
| `big` n = 10,000, W = 14, every state compared | 1 | 10,000 | 0 | 0 | 22.75 | 44 s |
| `big` n = 10,000, W = 20, 50 sampled tokens per loop | 10 | 100,000 | 0 | 0 | 22.75 | 6.8 s |
| `big` n = 10,000, W = 32, 50 sampled tokens per loop | 2 | 20,000 | 0 | 0 | 22.75 | 2.1 s |
| `big` n = 1,000,000, random permutation, 16 sampled tokens per loop | 3 | 3,000,000 | 0 | 0 | 22.75 | 98 s (32 s unsampled) |
| `big` n = 1,000,000, one cycle, random addresses, 4 sampled tokens per loop | 2 | 2,000,000 | 0 | 0 | 22.75 | 41 s |

`all10` total: 42,649,711 runs, 426,497,110 token outputs, 8,529,942,200 output bits, 343,397,247 loops; the generic fallback was never needed.
Comparisons of shortcut and brute force: 0 disagreements. At n = 1,000,000 only the sampled tokens (3,584 token-loops) were compared with brute force; the
rest rely on the shortcut argument above. Largest non-target weight bound R: 1.41e-9.
