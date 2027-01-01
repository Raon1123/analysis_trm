#!/usr/bin/env python3
"""Write test cases for `checker checkfile`: records {uint32 n; uint64 k; uint32 sigma[n]} little-endian.
usage: gencases.py OUT.bin --seed S SPEC...   with SPEC = n:kind:count, kind in random|cycle|small|invol|ident
k alternates between uniform in [2^63,2^64), uniform below 2^64, and small values."""
import argparse, struct
import numpy as np
p = argparse.ArgumentParser(); p.add_argument("out"); p.add_argument("spec", nargs="+"); p.add_argument("--seed", type=int, default=1); a = p.parse_args()
R = np.random.Generator(np.random.PCG64(a.seed))
with open(a.out, "wb") as f:
    t = 0
    for s in a.spec:
        n, kind, cnt = s.split(":"); n = int(n)
        for _ in range(int(cnt)):
            q = R.permutation(n).astype(np.uint32)
            if kind == "random": sg = q
            elif kind == "ident": sg = np.arange(n, dtype=np.uint32)
            else:
                sg = np.empty(n, np.uint32); c = {"cycle": n, "small": 7, "invol": 2}[kind]
                nx = np.arange(1, n + 1); st = np.arange(n) // c * c; ln = np.minimum(st + c, n); nx = np.where(nx == ln, st, nx); sg[q] = q[nx]
            k = [int(R.integers(2**63, 2**64, dtype=np.uint64)), int(R.integers(0, 2**64, dtype=np.uint64)), int(R.integers(0, 3 * n + 2))][t % 3]; t += 1
            f.write(struct.pack("<IQ", n, k)); f.write(sg.astype("<u4").tobytes())
