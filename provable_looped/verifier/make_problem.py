#!/usr/bin/env python3
"""python3 make_problem.py n W out.txt [--seed s] [--k m] [--shape uniform|cycle|short] [--random-addresses]
Writes a random problem file for `big`."""
import argparse, random
a = argparse.ArgumentParser(); a.add_argument("n", type=int); a.add_argument("W", type=int); a.add_argument("out"); a.add_argument("--seed", type=int, default=0); a.add_argument("--k", type=int, default=3)
a.add_argument("--shape", default="uniform", choices=["uniform", "cycle", "short"]); a.add_argument("--random-addresses", action="store_true"); a = a.parse_args()
r = random.Random(a.seed); n = a.n; assert n <= 2 ** a.W
s = list(range(n)); r.shuffle(s)
if a.shape != "uniform":                      # one n-cycle, or random cycles of length <= 7
    o = s; s = [0] * n; i = 0
    while i < n:
        L = n if a.shape == "cycle" else min(n - i, r.randint(1, 7))
        for t in range(L): s[o[i + t]] = o[i + (t + 1) % L]
        i += L
with open(a.out, "w") as f:
    f.write(f"{n} {a.W}\n")
    f.write("addresses list " + " ".join(map(str, r.sample(range(2 ** a.W), n))) + "\n" if a.random_addresses else "addresses range\n")
    f.write("sigma " + " ".join(map(str, s)) + "\n"); f.write(f"exponents {a.k} " + " ".join(str(r.getrandbits(64)) for _ in range(a.k)) + "\n")
