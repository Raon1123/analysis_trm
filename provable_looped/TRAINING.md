# How the weights were trained, and how often it works

Two things are described here: the path that produced the published weights (`weights/`), which was exploratory and
partly steered by hand, and `pipeline.py`, one script that does the whole path automatically from a seed. The
published weights did **not** come out of `pipeline.py`.

## The published weights

The network is told only the right final answer sigma^k(i). It is never told what its state should be in between.
Files are in `lineage/`; the logs there are the original ones.

1. **Random weights to a first solution.** 5 channels, 2 heads, 12 hidden units (228 parameters), Adam at 1e-2,
   batch 32, 16 items with 8-bit addresses alternating with 32 items with 6-bit addresses, state noise 0.05. The
   number of loops grows 1 to 6, one step each time the running accuracy passes 0.93. Seed 3003 got there in 873
   iterations (11 s). It was one run of a sweep over sizes and learning rates in which most runs got stuck at 2 or 3 loops.
2. **Longer loops, more noise.** 6,000 iterations of `stabil.py`, loops up to 8, noise rising 0.05 to 0.13. This run
   cycled through loop counts, `1 + (5 it) mod Tmax`; the script has since been changed to draw them at random.
   Accuracy stayed near 0.96: the state was still drifting between loops.
3. **Saturation.** `stabil.py --sat .1 --T0 4 --T1 6 --n0 .05 --n1 .15 --gate .85`. A penalty on state entries not
   pushed past the clamp makes the state exactly +1 or -1. Set for 16,000 iterations, **stopped by hand** at about 12,500.
4. **Second head removed, by hand.** Its attention was nearly uniform (query norm 0.09 against 2.85 for the first).
   `stabil.py` again with `--sat .2 --T1 7`, also stopped by hand at about 12,500. 198 parameters remain.
5. **Pruning.** `prune.py`: cut the smallest weights, retrain, keep the cut if fresh batches show no error. 198 to 61
   nonzero weights. This was the smallest of four pruning runs (61, 71, 75, 104).
6. **Rounding.** `export.py`: multiples of 1/4, no weight moved by more than 0.124. One more weight becomes 0, leaving
   60. `certify.py` accepts the result.

Training sizes: at most 64 items, addresses of at most 10 bits, at most 8 loops (step 2; at most 7 afterwards).

## The pipeline

    python3 pipeline.py --seed 17 --out runs/seed17        # 3 to 7 minutes on one CPU core
    python3 replicate.py --first 0 --last 23 --jobs 2      # the table below
    python3 replicate.py --wide                            # the "modes" column

One head from the start, so 198 parameters and no head to remove. The phases are: *scratch* (curriculum over 1 to 6
loops; a stuck initialisation is dropped and the next is drawn from the same random stream, at most 16), *harden*
(steps 2 and 3 above in one, loops up to 7, stops itself once 500 iterations show no error and a saturated state),
*thin* (a short L1 spell, which sets weights nothing needs to exactly 0), *prune*, and *round*. The rounding tries
S = 1, 2, 3, 4, 5, 6, 8, 16, 32, 64 in turn and takes the coarsest that `certify.py` accepts for address widths of at
least 20 bits (a million items). If the most pruned network fails at that S, earlier networks on the pruning path are
tried, so the certificate does take part in choosing the network. Training sizes: at most 64 items, 10 bits, 7 loops.
Settings were chosen on seeds 1000 to 1011 and 9001 to 9004 and then frozen; seeds 0 to 23 were run once, afterwards.

## Success rate: seeds 0 to 23, all of them

| outcome | seeds | count |
|---|---|---|
| certified by `certify.py` | 0 1 3 4 7 9 10 13 14 15 17 19 20 21 22 | **15 of 24** (62%, 95% interval 43 to 79%) |
| right, but outside what `certify.py` can express | 5 8 11 12 23 | 5 of 24 |
| failed in *harden* (state never saturates) | 2 6 16 18 | 4 of 24 |

Every seed found a first solution within 13 initialisations, but only 24 of 122 initialisations (20%) reached 6 loops.

| over the 15 certified seeds | median | range |
|---|---|---|
| minutes | 4.1 | 3.1 to 6.4 |
| initialisations tried | 4 | 1 to 13 |
| nonzero weights (of 198) | 59 | 39 to 116 |
| S | 4 | 2 to 8 |
| largest rounding move | 0.123 | 0.061 to 0.247 |
| score gap per address bit | 14.4 | 10.1 to 34.7 |
| widest address covered (bits) | 46,358 | 196 to 2.7e13 |

The smallest is seed 17: 39 nonzero weights, all multiples of 1/2, simpler than the published 60 at 1/4.
Per-seed records are in `replication/results.jsonl`, certified weights in `replication/weights_seed<k>.json`.

As a check that does not use the certificate, all 20 rounded networks and the published one were run in float64 on
16,384 random tokens each (1,024 items, 20-bit addresses, 20 loops) and on all 720 permutations of 6 items with every
k below 16. None made an error.

## Do different seeds find the same algorithm?

Yes at the level of the head, no at the level of the code. Write a, p, r for one bit of the token's own address, of
the current square sigma^(2^t)(i), and of the partial answer. In all 20 networks the query reads p, the key is a, and
the value brings back both p and r of the attended token. (In seeds 4 and 7 the query also depends on r, by too little
to matter.) So each loop looks up token p(i), always takes over its square, and takes over its partial answer only when
the digit is 1. This is strong evidence only up to a point: one head with two value channels leaves little room for any
other method, and `certify.py` accepts only networks whose key is a function of a and whose query finds p.

What differs is the code. Every channel in every saturated table is a plain copy of a, p or r, or its negation, but
which channels, with which signs, and which two are duplicated varies from seed to seed.

**Moving codes.** In seeds 5, 8, 11 and 23 the code itself changes from loop to loop. In 5, 11 and 23 the channels
holding a and p change sign at every loop. In seed 8 they change sign at every digit 1, so the sign records the parity of
the ones read so far. Every token flips at once, so queries and keys still match. In seed 12 the code is fixed but the
state before the first loop is written differently, which also happens in seed 11.

## Limits of certify.py

`certify.py` asks for one table from (a, p, r) to a state, the same at every loop. The five networks above are right
but have more than one table, so it reports "reached with two states". `certify_modes.py` is a proposed wider version: a
*mode* is one table, each digit maps modes to modes, and the same claims are checked in every mode reached. It also
allows an unsaturated start and a small dependence of the key on other bits, although no network here needed either. It
accepts all five (3 to 5 modes, counting the start), accepts the published weights and all 15 above, and does not
replace `certify.py`: the Lean proof is about the published weights, which need only one table.

## Known weak points

- In the four *harden* failures the first solution worked at 6 loops, but its state never settled at +1 or -1 and errors
  grew once noise and loops increased. Going back for another initialisation is the obvious remedy. It has not been tried.
- Pruning is greedy and random. Final sizes from 39 to 116 say more about it than about what the task needs.
- The pipeline is deterministic given the seed, the machine and the torch version (2.16.0, CPU, one thread).
  Seed 13 was run twice and gave byte-identical weights.

The scripts of the original runs are in `lineage/scripts/`. Run them from `provable_looped/` with `PYTHONPATH=.`; `1_scratch.py` reproduces step 1 bit for bit.
