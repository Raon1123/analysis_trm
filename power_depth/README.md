# How many attention layers does a permutation power need?

Input: a permutation σ of n items, token i holds (i, σ(i)). Output at token i: σ^k(i).

**Theorem (Lean 4, `lean/PowerDepth/Main.lean`).** For relabelling-symmetric networks with first-order sums:

| Look-up keys | Least number of layers | Reach of L layers | Holds for |
|---|---|---|---|
| from token content | ⌈log₃(2k−1)⌉ (`tripling_law`) | (3^L+1)/2 = 2, 5, 14 | n ≥ 2k |
| from position only | ⌈log₂ k⌉ (`doubling_law`) | 2^L = 2, 4, 8 | n ≥ k+2 |

The same numbers hold for concrete softmax + ReLU transformers and for looped ones (`*_law_softmax`), so loops are as
good as layers here. One block with constant width serves every k; only its start vector depends on k (`tripling_upper`).

**Assumptions.** *Relabelling symmetry*: renaming the items renames the computation, in each head. *First-order sums*:
what attention adds up has one entry per item name, not per pair of names. `lean/PowerDepth/Model.lean` is the definition.

**Not a bound on every transformer.** `counterexamples/` has working networks beyond the law: without symmetry, two layers
of width ~4√n compute σ^6; with order information (causal mask, distance bias) or name-indexed heads, symmetric networks
also pass it. With pair-indexed sums one layer does every k (`pair_sums_one_layer`).

**One layer needs no symmetry** (`OneLayer.lean`): any one-layer network, softmax with fixed-point numbers included, that
outputs σ^k at one token with 3 ≤ k ≤ n needs (n−k)! values of its attention sum, about n log₂ n bits; n^n values suffice.

**A bound on loops** (`loop_needs_bits`): a finite set of networks covers at most as many powers as it has members, so a
looped block of fixed size and precision must be told k.

## Check it

    cd lean && lake exe cache get && lake build
    lake env lean Axioms.lean        # every line: [propext, Classical.choice, Quot.sound]
    python exhaustive/decide.py 16 5         # exact, every network of the class, every permutation of n <= 16 items
    python exhaustive/decide.py 30 4 single  # n = 30, three minutes

`exhaustive/decide.py` does not use the formula: the strongest network of the class is a colour refinement on item names.

## Prior work

Base-3 reach is known: [2509.23178](https://arxiv.org/abs/2509.23178) (window overlap, postulated propagation rules,
causal), [2510.19753](https://arxiv.org/abs/2510.19753) (connectivity up to diameter 3^L, ReLU attention without MLP).
Doubling: [2402.09268](https://arxiv.org/abs/2402.09268) (lower bound conditional). New here, as far as one search shows:
the exact lower bound for real softmax with arbitrary MLPs, the content/position split, and the one-layer bound.

Trained networks on sealed data, two rounds, each network scored once: round 1 passed 33 of 36 (`sealed/PROTOCOL.md`, `sealed/RESULT.json`);
round 2, with new rules, seeds and data, passed 36 of 36 (`sealed/PROTOCOL_R2.md`, `sealed/RESULT_R2.json`). A round 2 candidate is a
procedure with up to 8 restarts, and its training includes n up to 144. `sealed/recheck_r2.py` recomputes round 2 in float64.

**Width of one trained layer** (`width/RESULTS.md`, the repository's own transformer, no symmetry). For k = 3 the width training needs grew from 24 at n = 10 to
64 at n = 24; k = 2 never needed more than 16. A growth law fitted to this was tested on sealed data at four new sizes (`sealed/PROTOCOL_R3.md`): it held at
n = 14, 18, 22 and missed at n = 28, where no k = 3 network trained, so it is not confirmed. Later runs at n = 28 did not settle why: widths 128 and 192 also failed,
and width 88 with a smaller step size worked for one seed in three.

Handoff notes in Korean: `HANDOFF.md`.
