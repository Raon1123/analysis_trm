# Where the published network stops being right

**Result.** Run for 64 loops, the published network is right for every finite set of items with distinct W-bit addresses, every permutation and every exponent below 2^64 **if and only if W ≤ 1,442,094,760**. Lean proves both directions about the exact weights and the real softmax (`published_threshold`, `lean/PermPow/Limits.lean`, axioms `propext`, `Classical.choice`, `Quot.sound`). The earlier proof reached W ≤ 2^26 = 67,108,864, which is 21.49 times lower.

## The attention leak

Every differing address bit costs exactly 187/8 in attention score, for every token and both digits. While the pointers are exact, token i therefore looks at its target t with weights

    A(i, j) = ε^d(t, j) / Z(t),   ε = e^(-187/8) = 7.05287985111e-11,   Z(t) = sum over j of ε^d(t, j),

where d counts differing address bits. The target keeps the share 1/Z(t). Distinct W-bit addresses give Z(t) ≤ (1+ε)^W, and the full address cube attains it.

## Which channel fails first

Let m be the share of attention that lands on tokens whose bit disagrees with the target's. Multiplying out the block gives:

| channel | exact while | share |
|---|---|---|
| own address (0, 3, 4) | always | - |
| answer (1), digit 0 | always | - |
| answer (1), digit 1, own bit 0, target bit 0 | m ≤ 47/486 | 0.09671 |
| pointer (2) | m ≤ 13/90 | 0.14444 |

The other digit-1 cases of the answer channel tolerate more (0.15 and up). The answer channel decides, so the network is right whenever 1 - 1/Z ≤ 47/486, that is Z ≤ 486/439. With (1+ε)^W ≤ 486/439 this gives W ≤ ln(486/439)/ln(1+ε) = 1,442,094,760.949, hence the integer above (`published_correct_sharp`).

At most 1,517,982,806 items also suffice, at any address width, because every wrong token costs at least one factor ε (`published_correct_few`).

## Why one more bit breaks it

In the critical case the answer channel ρ (+1 encodes bit 0) is updated by ρ' = clamp(243/128 · r - 17/32), where r is the attention average. If the target keeps the share λ = 1/Z and all other weight sits on tokens with answer bit 1, then r = λρ - (1-λ). An error 1-ρ is therefore multiplied by 243λ/128 ≈ 1.715 per loop. The value ρ = 1 is an unstable fixed point as soon as λ < 439/486, and any excess leak grows until the sign flips.

The counterexample, with M = 1,442,094,761:

* **Items.** All addresses with at most M/4 set bits, and their complements.
* **Permutation.** An item whose low-weight address is nonzero and has bit 0 clear changes places with its complement. All other items are fixed.
* **Exponent.** k = 2^T - 1, so every digit is 1.

After the first loop all pointers rest, item 0 keeps attending to itself, and every other low-weight item holds answer bit 1 in position 0. Truncating to M/4 set bits changes Z by less than 1e-20. One bit past the threshold the excess is 3.6e-12 relative, and 48 loops amplify it past the sign change. Item 0 should answer 0 and outputs bit 0 = 1 (`published_wrong`: every W ≥ 1,442,094,761 and every T ≥ 48). Larger widths fail with the same items, since the extra bits agree everywhere.

With fewer loops the failure needs a larger W. Iterating the map numerically (not proved in Lean) gives 20 loops at 1.0001 times the threshold, 11 at 1.01, 8 at 1.05 and 6 at 1.2.

## Gap between the proven bounds

There is none in W for T ≥ 48: right at 1,442,094,760, wrong at 1,442,094,761. The old factor of 21.49 came from the coarse tolerance 1/128 instead of 47/486 (12.38), the margin 23 instead of 187/8 (1.455), the bound e^23 ≥ 2^33 (1.134) and bounding the leak by Wε (1.052).

Two things remain open. The proof does not settle the smallest failing W for T < 48. It also does not settle the smallest failing number of items: more than 1,517,982,806 are needed, and the counterexample above uses astronomically many.

## The limit set by the address width

With more than 2^W items, no weights, addresses or decoding of the W output bits can be right, for any permutation, loop count or exponent: the n items need n different answers and W bits offer 2^W (`capacity_exceeded`). Up to the threshold width this is the only limit: some addressing serves n items if and only if n ≤ 2^W (`published_capacity`). At W = 20 the limit is 2^20 = 1,048,576, and the network reaches it (`published_full20`: n ≤ 1,048,576, k < 2^64, 64 loops).

## Independent check

`sim.py` runs the forward pass of SPEC.md on the counterexample in floating point, with the query matrix scaled down so that the threshold falls at W = 11 (464 items, 48 loops). At 0.90, 0.97 and 0.99 of the critical ε there are no wrong items. At 1.01, 1.03 and 1.10 exactly one item is wrong, item 0. This tests the mechanism, not the published weights at full width. `thr.py` computes the thresholds and loop counts.
