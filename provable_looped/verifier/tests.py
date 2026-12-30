#!/usr/bin/env python3
"""Tests of the enclosures against mpmath, and the corrupted-weights control.
usage: python3 tests.py exp | trace | control | bigcontrol | count   (needs `make` first; mpmath)"""
import json, os, random, subprocess, sys, copy, tempfile
import mpmath as mp
mp.mp.dps = 70
HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE)
EPS = mp.mpf(10)**-45   # allowance for the 70-digit rounding of the mpmath reference itself
WP = "../weights/weights.json"

def test_exp():
    out = subprocess.run(["./test_core", "exp"], capture_output=True, text=True, check=True).stdout
    cnt = dict(L=0, T=0, G=0); worst = dict(L=0, G=0)
    for ln in out.splitlines():
        p = ln.split(); kind = p[0]; v = list(map(int, p[1:])); cnt[kind] += 1
        if kind == "G": a = mp.mpf((v[0] << 64) | v[1]) / 2**62; lo, hi = v[2:4]
        else: a = mp.mpf(v[0]) / 256; lo, hi = v[1:3]
        e = mp.exp(-a)
        if kind == "T":
            assert v[1] <= e * 2**48 <= v[2] and v[3] <= e * 2**56 <= v[4], ln
        else:
            assert lo <= e * 2**62 <= hi, ln
            worst[kind] = max(worst[kind], hi - lo)
    print("exp: all enclosures contain the mpmath value;", cnt, "largest width in units of 2^-62:", worst)

def spec_run(w, n, W, T, k, sg):
    """direct high-precision evaluation of SPEC.md; yields the state after each loop, then the outputs"""
    S = mp.mpf(w["S"]); c = w["c"]; H = w["heads"][0]
    M = lambda A: [[mp.mpf(x) / S for x in r] for r in A]
    E, D, Q, K, V, O, W1, W2 = M(w["E"]), M(w["D"]), M(H["Q"]), M(H["K"]), M(H["V"]), M(H["O"]), M(w["W1"]), M(w["W2"])
    e0, c1, c2, U, u0 = M([w["e0"]])[0], M([w["c1"]])[0], M([w["c2"]])[0], M([w["U"]])[0], mp.mpf(w["u0"]) / S
    mv = lambda A, x: [mp.fsum(a * b for a, b in zip(r, x) if a) for r in A]
    clamp = lambda z: max(mp.mpf(-1), min(mp.mpf(1), z)); bit = lambda m, b: 1 if (m >> b) & 1 else -1
    x = [[[clamp(z + e) for z, e in zip(mv(E, [bit(i, b), bit(sg[i], b)]), e0)] for b in range(W)] for i in range(n)]
    for t in range(T):
        g = (k >> t) & 1
        h = [[[a + d for a, d in zip(x[i][b], D[g])] for b in range(W)] for i in range(n)]
        q = [[mv(Q, h[i][b]) for b in range(W)] for i in range(n)]; kk = [[mv(K, h[i][b]) for b in range(W)] for i in range(n)]; v = [[mv(V, h[i][b]) for b in range(W)] for i in range(n)]
        nx = []
        for i in range(n):
            ex = [mp.exp(mp.fsum(a * b_ for b in range(W) for a, b_ in zip(q[i][b], kk[j][b]))) for j in range(n)]; Z = mp.fsum(ex); row = []
            for b in range(W):
                att = [mp.fsum(ex[j] * v[j][b][e] for j in range(n)) / Z for e in range(len(V))]
                y = [a + o for a, o in zip(h[i][b], mv(O, att))]
                r = [max(mp.mpf(0), a + o) for a, o in zip(mv(W1, y), c1)]
                row.append([clamp(a + o + p) for a, o, p in zip(y, mv(W2, r), c2)])
            nx.append(row)
        x = nx
        yield [x[i][b][ch] for ch in range(c) for i in range(n) for b in range(W)]
    yield [mp.fsum(a * o for a, o in zip(U, x[i][b])) + u0 for i in range(n) for b in range(W)]

def nonzeros(w):
    r = []
    def walk(o, path):
        if isinstance(o, list):
            for i, y in enumerate(o): walk(y, path + [i])
        elif isinstance(o, dict):
            for key, y in o.items():
                if key not in ("S", "c"): walk(y, path + [key])
        elif o != 0: r.append(tuple(path))
    walk(w, []); return r
def put(w, path, val):
    o = w
    for p in path[:-1]: o = o[p]
    o[path[-1]] = val
def get(w, path):
    for p in path: w = w[p]
    return w

def test_trace():
    random.seed(7); base = json.load(open(WP)); nz = nonzeros(base); total = 0; soft = 0; wmax = 0; cases = 0
    with tempfile.TemporaryDirectory() as td:
        for case in range(60):
            w = copy.deepcopy(base)
            if case >= 8:   # randomly damaged / shrunken weights, so that states do not saturate and attention is not sharp
                for p in random.sample(nz, random.randint(1, 12)): put(w, p, random.randint(-8, 8))
                if case % 2: # weak queries -> soft attention
                    w["heads"][0]["Q"] = [[random.randint(-1, 1) for _ in range(5)]]
                if case % 3 == 0: w["W2"] = [[random.randint(-1, 1) for _ in r] for r in w["W2"]]; w["heads"][0]["O"] = [[random.randint(-2, 2) for _ in r] for r in w["heads"][0]["O"]]
            f = os.path.join(td, "w.json"); json.dump(w, open(f, "w"))
            n = random.randint(1, 8); W = random.randint(max(1, (n - 1).bit_length()), 5); T = random.randint(1, 5); k = random.getrandbits(T); sg = list(range(n)); random.shuffle(sg)
            out = subprocess.run(["./test_core", "trace", f, str(n), str(W), str(T), str(k)] + list(map(str, sg)), capture_output=True, text=True, check=True).stdout.splitlines()
            ref = list(spec_run(w, n, W, T, k, sg)); assert len(ref) == len(out); cases += 1
            for li, (ln, vals) in enumerate(zip(out, ref)):
                q = list(map(int, ln.split()[1:])); sc = 2**42 if ln[0] == "O" else 2**40; assert len(q) == 2 * len(vals)
                for lo, hi, v in zip(q[::2], q[1::2], vals):
                    assert lo - EPS <= v * sc <= hi + EPS, (case, li, lo, hi, v); total += 1
                    if ln[0] == "X" and abs(v) < 1: soft += 1
                    wmax = max(wmax, (hi - lo) / sc)
    print(f"trace: {cases} networks (8 published weights, {cases-8} damaged), {total} values all inside their enclosures, {soft} of them strictly inside (-1,1); widest enclosure {wmax:.3g}")

def test_control():
    base = json.load(open(WP)); nz = nonzeros(base); S = base["S"]; rows = []; caught = 0
    with tempfile.TemporaryDirectory() as td:
        def go(w):
            f = os.path.join(td, "w.json"); json.dump(w, open(f, "w")); lg = os.path.join(td, "l.log")
            if os.path.exists(lg): os.remove(lg)
            r = subprocess.run(["./all10", "--n", "5", "--W", "4", "--weights", f, "--log", lg, "--quiet"], capture_output=True, text=True)
            t = [l for l in r.stdout.splitlines() if l.startswith("TOTAL")]
            assert r.returncode in (0, 1) and t, r.stderr
            d = t[0].split()[1:]; return r.returncode, dict(zip(d[::2], map(int, d[1::2])))
        rc, d = go(base); assert rc == 0; print("published weights: tokens", d["tokens"], "wrong", d["tok_wrong"], "undecided", d["tok_und"])
        for kind in ("negated", "zeroed"):
            det = 0; miss = []; und = 0
            for p in nz:
                w = copy.deepcopy(base); v = get(w, p); put(w, p, -v if kind == "negated" else 0); rc, d = go(w)
                name = ".".join(map(str, p)); print(f"{kind:8s} {name:18s} {v:4d}: runs not proved right {d['runs_bad']:4d}/{d['runs']+d['runs64']}  tokens proved wrong {d['tok_wrong']:5d}  undecided {d['tok_und']:5d}")
                det += d["tok_wrong"] > 0; und += d["tok_wrong"] == 0 and d["tok_und"] > 0
                if d["tok_wrong"] == 0 and d["tok_und"] == 0: miss.append(name)
            print(f"SUMMARY one weight {kind}: {det}/{len(nz)} corruptions give proved-wrong outputs, {und} only undecided, {len(miss)} still all proved right: {miss}")

def test_bigcontrol():
    """every one-weight corruption through `big`: shortcut-vs-brute comparison and brute alone must tell the same story"""
    base = json.load(open(WP)); nz = nonzeros(base)
    with tempfile.TemporaryDirectory() as td:
        pf = os.path.join(td, "p.txt"); f = os.path.join(td, "w.json")
        subprocess.run([sys.executable, "make_problem.py", "60", "7", pf, "--k", "2", "--seed", "11", "--random-addresses"], check=True)
        def go(mode):
            r = subprocess.run(["./big", pf, "--weights", f, "--mode", mode], capture_output=True, text=True); assert r.returncode in (0, 1), r.stderr
            t = [l for l in r.stdout.splitlines() if l.startswith("TOTAL")][0].split(); g = lambda key: int(t[t.index(key) + 1])
            return g("wrong"), g("undecided"), g("bits_wrong"), g("disagreements"), g("generic")
        cnt = dict(wrong=0, right=0, undecided_only=0, generic=0, same=0, dis=0)
        for new in ("neg", "zero"):
            for p in nz:
                w = copy.deepcopy(base); put(w, p, -get(w, p) if new == "neg" else 0); json.dump(w, open(f, "w"))
                a, b = go("both"), go("brute"); cnt["dis"] += a[3]; cnt["generic"] += a[4]; cnt["same"] += a[:3] == b[:3]
                if a[:3] != b[:3]: print("differs", p, new, a, b)
                cnt["wrong" if a[0] else "undecided_only" if a[1] else "right"] += 1
        print("bigcontrol:", 2 * len(nz), "corruptions, n=60, 2 exponents:", cnt)

def test_count():
    """number of (sigma, k) pairs, 0 <= k < ord(sigma), and sum of the loop counts, from cycle types only"""
    from math import factorial, lcm
    def parts(n, m):
        if n == 0: yield []
        for a in range(min(n, m), 0, -1):
            for r in parts(n - a, a): yield [a] + r
    for n in (5, 6, 7, 10):
        runs = loops = perms = 0
        for p in parts(n, n):
            z = 1
            for a in set(p): z *= a ** p.count(a) * factorial(p.count(a))
            c = factorial(n) // z; o = lcm(*p); perms += c; runs += c * o; loops += c * sum(max(1, k.bit_length()) for k in range(o))
        print(f"n={n}: permutations {perms}, (sigma,k) runs {runs}, loops {loops}, loops including one T=64 run each {loops + 64 * perms}")

{"count": test_count, "exp": test_exp, "trace": test_trace, "control": test_control, "bigcontrol": test_bigcontrol}[sys.argv[1]]()
