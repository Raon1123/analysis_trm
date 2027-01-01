#!/usr/bin/env python3
"""Plain rigorous evaluation of net.txt with python-flint arb balls, straight from SPEC.md, no shortcuts.
usage: plain_arb.py NET --n N --samples S [--prec 4096] [--seed 1] [--loops T] [--compare CHECKER_BINARY]
       plain_arb.py NET --file CASES.bin ...          (small n only; cost is about n^2 * E per loop)
--compare: also runs the C++ checker (plain and big engines) on the same cases and checks that every
enclosure of sum_c WU[b,c] x_i[c] intersects the arb ball (both contain the same real number).  Balls lose a fixed number of
bits per loop here (no mean value form), so the precision must be high; the widest ball is printed, a wide one makes the test vacuous."""
import argparse, os, random, struct, subprocess, sys, tempfile
from flint import arb, fmpq, ctx

def load(path):
    L = open(path).read().split("\n"); assert L[0] == "perm-power-net 1"
    hd = {l.split()[0]: int(l.split()[1]) for l in L[1:9]}
    W = {k: {} for k in "WQ WK WV WO Win bin Wout bout WU".split()}
    for l in L[9:]:
        if l:
            t = l.split(); idx = tuple(map(int, t[1:-1])); assert idx not in W[t[0]]; W[t[0]][idx] = arb(fmpq(int(t[-1]), hd["den"]))
    return hd, W

def rows(W, *lead):      # {(lead..., last): v} -> {lead: [(last, v)]}
    r = {}
    for idx, v in W.items(): r.setdefault(idx[:-1], []).append((idx[-1], v))
    return r

ONE = arb(1)
def clamp(x): return x.min(ONE).max(-ONE)
def code(j, b): return arb(1) if (j >> b) & 1 else arb(-1)

def run(hd, W, sigma, k, T):
    B, K, D, H, E, M = (hd[c] for c in "BKDHEM"); n = len(sigma); Z = arb(0)
    WQ, WK, WV, WO, Win, Wout = (rows(W[m]) for m in ("WQ", "WK", "WV", "WO", "Win", "Wout"))
    x = [[code(i, b) for b in range(B)] + [code(sigma[i], b) for b in range(B)] + [code(i, b) for b in range(B)]
         + [code(k, t) for t in range(K)] + [Z] * (D - 3 * B - K) for i in range(n)]
    dot = lambda r, v: sum((w * v[c] for c, w in r), Z)
    for _ in range(T):
        y = [list(r) for r in x]
        for h in range(H):
            q, kk, v = ([[dot(R.get((h, e), []), xi) for e in range(E)] for xi in x] for R in (WQ, WK, WV))
            for i in range(n):
                s = [sum((a * b for a, b in zip(q[i], kk[j])), Z) for j in range(n)]
                p = [t.exp() for t in s]; tot = sum(p, Z); a = [t / tot for t in p]
                z = [sum((a[j] * v[j][e] for j in range(n)), Z) for e in range(E)]
                for c in range(D):
                    if (h, c) in WO: y[i][c] = y[i][c] + dot(WO[(h, c)], z)
        for i in range(n):
            u = [clamp(W["bin"].get((m,), Z) + dot(Win.get((m,), []), y[i])) for m in range(M)]
            x[i] = [y[i][c] + W["bout"].get((c,), Z) + dot(Wout.get((c,), []), u) for c in range(D)]
    WU = rows(W["WU"])
    return [[dot(WU.get((b,), []), x[i]) for b in range(B)] for i in range(n)]

def judge(o, i, n, t):     # 0 pass, 1 wrong, 2 undecided; all n logits formed explicitly
    B = len(o[i]); lg = [sum((code(j, b) * o[i][b] for b in range(B)), arb(0)) for j in range(n)]; r = 0
    for j in range(n):
        if j != t:
            if lg[j] < lg[t]: continue
            if lg[j] >= lg[t]: return 1
            r = 2
    return r

def main():
    p = argparse.ArgumentParser(); p.add_argument("net"); p.add_argument("--n", type=int, default=6); p.add_argument("--samples", type=int, default=3)
    p.add_argument("--prec", type=int, default=4096); p.add_argument("--seed", type=int, default=1); p.add_argument("--loops", type=int); p.add_argument("--file"); p.add_argument("--compare"); a = p.parse_args()
    ctx.prec = a.prec; hd, W = load(a.net); T = hd["T"] if a.loops is None else a.loops; R = random.Random(a.seed); cases = []
    if a.file:
        d = open(a.file, "rb").read(); q = 0
        while q < len(d):
            n, k = struct.unpack_from("<IQ", d, q); cases.append((k, list(struct.unpack_from(f"<{n}I", d, q + 12)))); q += 12 + 4 * n
    else:
        for s in range(a.samples):
            sg = list(range(a.n)); R.shuffle(sg); k = R.randrange(2 ** hd["K"]) if s % 2 == 0 else R.randrange(min(40, 2 ** hd["K"])); cases.append((k, sg))
    tot = [0, 0, 0]; outs = []
    for k, sg in cases:
        n = len(sg); assert sorted(sg) == list(range(n)); o = run(hd, W, sg, k, T); outs.append(o); c = [0, 0, 0]
        for i in range(n):
            t = i; L = 1; z = sg[i]
            while z != i: z = sg[z]; L += 1
            for _ in range(k % L): t = sg[t]
            c[judge(o, i, n, t)] += 1
        print(f"n={n} k={k} pass={c[0]} wrong={c[1]} undecided={c[2]}", flush=True); tot = [u + v for u, v in zip(tot, c)]
    bad = 0; rad = max((float(z.rad()) for o in outs for r in o for z in r), default=0.0); print(f"widest arb radius {rad:.3g}")
    if a.compare:
        assert T == hd["T"], "--compare needs the full loop count"
        with tempfile.TemporaryDirectory() as td:
            f = os.path.join(td, "c.bin"); open(f, "wb").write(b"".join(struct.pack(f"<IQ{len(s)}I", len(s), k, *s) for k, s in cases))
            for eng in ("plain", "big"):
                g = os.path.join(td, eng); r = subprocess.run([a.compare, "checkfile", a.net, "--file", f, "--engine", eng, "--dump", g], capture_output=True, text=True); assert r.returncode in (0, 1, 2), r.stderr
                L = open(g).read().split("\n"); q = 0; m = 0; wid = 0.0
                for (k, s), o in zip(cases, outs):
                    q += 1
                    for i in range(len(s)):
                        w = [float.fromhex(z) for z in L[q].split()]; q += 1
                        for b in range(hd["B"]):
                            lo, hi = arb(w[2 * b]), arb(w[2 * b + 1]); m += 1; wid = max(wid, w[2 * b + 1] - w[2 * b])
                            if o[i][b] < lo or o[i][b] > hi: bad += 1
                print(f"compare engine={eng}: {m} output enclosures, disjoint from arb: {bad}, widest C++ enclosure {wid:.3g}; {r.stdout.strip().splitlines()[-2]}")
    print(f"plain_arb pass={tot[0]} wrong={tot[1]} undecided={tot[2]} disjoint={bad}")
    print("RESULT", "FAIL" if tot[1] or bad else "UNDECIDED" if tot[2] else "PASS"); sys.exit(1 if tot[1] or bad else 2 if tot[2] else 0)
main()
