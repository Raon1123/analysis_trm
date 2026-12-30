"""Re-read the sealed files, check them by a second method, and write the public commitment. Prints no contents."""
import collections, datetime, hashlib, json, math, os, sys
import numpy as np
D = os.path.dirname(os.path.abspath(__file__)); OUT = sys.argv[1]; N = 1 << 20
counts, checked = {}, 0


def cycle_lengths(nx):
    seen, out, nx = set(), collections.Counter(), dict(nx)
    for i in nx:
        L = 0
        while i not in seen: seen.add(i); i = nx[i]; L += 1
        if L: out[L] += 1
    return out


for n in (100, 10_000, 1_000_000):
    I, A, K = (np.load(f"{D}/{p}_n{n}.npz") for p in ("inputs", "answers", "kinds"))
    addr, nxt, ex, ans = I["addr"], I["next_addr"], I["exponents"], A["answers"]
    names = [str(x) for x in K["kind_names"]]; kinds = [names[k] for k in K["kind"]]; ra = K["random_addr"]
    C = len(kinds)
    assert addr.shape == nxt.shape == (C, n) and ex.shape == (C, 4) and ans.shape == (C, 4, n)
    assert ex.dtype == np.uint64 and (ex[:, 2] < 1000).all()
    assert all(int(k).bit_count() >= 61 for k in ex[:, 1])
    for c in range(C):
        a = addr[c]; u = np.unique(a)
        assert len(u) == n and u[-1] < N and np.array_equal(np.unique(nxt[c]), u)
        assert ra[c] != np.array_equal(a, np.arange(n))
        cyc = cycle_lengths(zip(a.tolist(), nxt[c].tolist()))
        kind = kinds[c]
        if kind == "identity": assert cyc == {1: n}
        if kind == "n_cycle": assert cyc == {n: 1}
        if kind == "two_cycles": assert set(cyc) <= {1, 2} and cyc[2] >= n // 4
        if kind == "coprime":
            assert all(v == 1 for L, v in cyc.items() if L > 1)
            assert math.lcm(*cyc) == math.prod(cyc) and math.lcm(*cyc) > (10**7 if n == 100 else 1 << 64)
        if kind == "bit_flip":
            x = a ^ nxt[c]; b = x[x > 0]; assert len(b) and (b == b[0]).all() and int(b[0]).bit_count() == 1
        # second method: repeated squaring of the full 2^20-entry address table
        for e in range(4):
            k = int(ex[c, e])
            if n == 100:                       # small table over ranks keeps this quick
                f = np.searchsorted(u, nxt[c])[np.argsort(a)]; r = np.arange(n)
            else:
                f = np.arange(N); f[a] = nxt[c]; r = np.arange(N)
            while k:
                if k & 1: r = f[r]
                f = f[f]; k >>= 1
            got = u[r[np.searchsorted(u, a)]] if n == 100 else r[a]
            assert np.array_equal(got, ans[c, e]); checked += 1
    counts[str(n)] = {"permutations": C, "questions": 4 * C, "by_kind": {
        k: {"count": kinds.count(k), "with_random_20_bit_addresses": sum(bool(r) for q, r in zip(kinds, ra) if q == k)} for k in names},
        "with_random_20_bit_addresses": int(ra.sum()), "exponents_per_kind": {str(x): C for x in K["exponent_kinds"]}}
    print("size", n, "all answers agree", flush=True)
files = {f: hashlib.sha256(open(f"{D}/{f}", "rb").read()).hexdigest() for f in sorted(os.listdir(D))}
listing = "".join(sorted(f"{h}  {f}\n" for f, h in files.items()))
com = {"created_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
       "address_bits": 20, "exponent_range": "[0, 2^64)", "counts_by_size": counts,
       "cross_check": f"all {checked} (permutation, exponent) answers agree between cycle decomposition and repeated squaring",
       "files_sha256": files, "overall_sha256": hashlib.sha256(listing.encode()).hexdigest(),
       "overall_sha256_definition": "SHA-256 of the lines '<sha256><two spaces><file name><newline>', sorted bytewise"}
os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, "x") as fh: json.dump(com, fh, indent=2); fh.write("\n")
