"""Exact decision of the least number of layers for every permutation of n items, small n. No use of the formula.

Why this covers every network of the class `AttnNet` (lean/PowerDepth/Model.lean), for all widths and all weights:
a token state is an element of a set on which renamings act, and what a layer adds is one group element per item name.
So the most informative network keeps, for every token, a colouring of the item names, and one layer refines it:

    colour'_i(s) = (colour_i(s), multiset over tokens j of [orbit of (state_i, state_j, s) under renaming])
    orbit of (state_i, state_j, s) = (multiset over names r of (colour_i(r), colour_j(r)), colour_i(s), colour_j(s))

Every other network's state is an equivariant function of this one (induction on layers). A power k is computable after L
layers iff no colour class (together with the token's whole multiset of colours) contains the right answer for one
(sigma, token) and a wrong answer for another. By relabelling symmetry one permutation per cycle type is enough, so this
is an exhaustive check over all n! permutations.

With fixed position keys the weight sees only colour_i(position of j):
    colour'_i(s) = (colour_i(s), multiset over j of (colour_i(j), orbit(state_j), colour_j(s)))

`blank=1` adds one blank token.  Usage: python decide.py [n_max] [L_max]
"""
import json
import sys
from collections import Counter


def partitions(n, m=None):
    m = m or n
    if n == 0:
        yield ()
        return
    for a in range(min(n, m), 0, -1):
        for rest in partitions(n - a, a):
            yield (a,) + rest


def perm_of(cycles):
    sigma, start = [], 0
    for c in cycles:
        sigma += [start + (r + 1) % c for r in range(c)]
        start += c
    return sigma


class Ids(dict):
    """Names each distinct value by a small integer, shared by all permutations of one size."""
    def __call__(self, key):
        return self.setdefault(key, len(self))


def bag(xs):
    return tuple(sorted(Counter(xs).items()))


def refine(states, sigmas, n, ids, fixed_keys):
    """states: list over permutations of dict token -> list of colours (one per name). Renaming by sigma maps the input
    to itself, so token sigma(i)'s colouring is token i's moved by sigma: one token per cycle is computed, the rest copied."""
    new = []
    for toks, sg in zip(states, sigmas):
        glob = {t: ids(("g", bag(c))) for t, c in toks.items()}
        out = {}
        for i, ci in toks.items():
            if i in out:
                continue
            columns = [[] for _ in range(n)]
            for j, cj in toks.items():
                if fixed_keys:
                    key = ci[j] if j >= 0 else ("blank", j)   # a blank token's position is not a name
                    typ = ids(("w", key, glob[j]))
                    for s in range(n):
                        columns[s].append((typ, cj[s]))
                else:
                    typ = ids(("t", bag(zip(ci, cj))))
                    for s in range(n):
                        columns[s].append((typ, cj[s]))
            out[i] = [ids(("c", ci[s], glob[i], bag(columns[s]))) for s in range(n)]
            while i >= 0 and sg[i] not in out:
                moved = [0] * n
                for s in range(n):
                    moved[sg[s]] = out[i][s]
                i = sg[i]
                out[i] = moved
        new.append(out)
    return new


def computable(states, targets, n):
    right, wrong = set(), set()
    for toks, tgt in zip(states, targets):
        for i in range(n):
            g = bag(toks[i])
            for s in range(n):
                (right if s == tgt[i] else wrong).add((g, toks[i][s]))
    return not (right & wrong)


def table(n, k_max, L_max, fixed_keys, blank=0):
    sigmas = [perm_of(p) for p in partitions(n)]
    powers = {}
    for k in range(k_max + 1):
        powers[k] = [list(range(n)) for _ in sigmas] if k == 0 else \
            [[s[x] for x in prev] for s, prev in zip(sigmas, powers[k - 1])]
    states = [{**{i: [(s == i) + 2 * (s == sg[i]) for s in range(n)] for i in range(n)},
               **{-1 - t: [4] * n for t in range(blank)}} for sg in sigmas]
    least = {k: None for k in range(1, k_max + 1)}
    for L in range(L_max + 1):
        for k in least:
            if least[k] is None and computable(states, powers[k], n):
                least[k] = L
        if all(v is not None for v in least.values()):
            break
        if L < L_max:
            states = refine(states, sigmas, n, Ids(), fixed_keys)
    return least


def clog(b, x):
    e = 0
    while b ** e < x:
        e += 1
    return e


if __name__ == "__main__":
    n_max = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    L_max = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    if len(sys.argv) > 3:   # single size, content keys: python decide.py 30 4 single
        least = table(n_max, n_max // 2 + 1, L_max, False)
        ok = all(least[k] == clog(3, 2 * k - 1) for k in least if n_max >= 2 * k)
        print(f"n={n_max}, all {sum(1 for _ in partitions(n_max))} cycle types:", least, "agrees" if ok else "DISAGREES")
        json.dump(least, open(f"single_n{n_max}.json", "w"))
        sys.exit()
    rows = []
    for fixed in (False, True):
        for blank in (0, 1):
            bad_in_range = checked = 0
            for n in range(2, n_max + 1):
                least = table(n, n + 2, L_max, fixed, blank)
                for k, got in least.items():
                    law = clog(2, k) if fixed else clog(3, 2 * k - 1)
                    in_range = n >= k + 2 if fixed else n >= 2 * k
                    rows.append(dict(n=n, k=k, fixed_keys=fixed, blank=blank, least=got, law=law, in_range=in_range))
                    if in_range:
                        checked += 1
                        bad_in_range += got != law
                if blank == 0:
                    print("fixed" if fixed else "content", f"n={n:2d}", " ".join(
                        f"{v}{'' if (v == (clog(2,k) if fixed else clog(3,2*k-1))) else '*'}" for k, v in least.items()), flush=True)
            print(f"== fixed_keys={fixed} blank={blank}: {checked} cells in the theorem's range, {bad_in_range} disagree", flush=True)
    json.dump(rows, open("table.json", "w"))
