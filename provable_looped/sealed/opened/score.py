"""Score the frozen candidate on the sealed cases. Each case is attempted once: a marker is written before it runs.
score.py test   -> throwaway cases only, never opens sealed files
score.py run    -> sealed cases"""
import hashlib, json, os, re, secrets, subprocess, sys, time
import numpy as np
S = os.path.dirname(os.path.abspath(__file__)); D = os.path.dirname(S)
WANT = {"big": "22d05775505de829963d54375466c648acba3ad4d94be27c4e50d8308bcc5d71",
        "weights.json": "a1b497347a109b40559d732a94bb19ca9dd6eb079092861e684a17267c03670d"}
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
for f, h in WANT.items(): assert sha(f"{S}/{f}") == h, f


def write_problem(path, addr, nxt, ks):
    """addr/next_addr are addresses; the evaluator wants sigma as item indices."""
    n = len(addr); pos = np.full(1 << 20, -1); pos[addr] = np.arange(n); sig = pos[nxt]
    assert (sig >= 0).all() and np.array_equal(addr[sig], nxt)
    j = lambda v: " ".join(map(str, v))
    a = "range" if np.array_equal(addr, np.arange(n)) else "list " + j(addr.tolist())
    with open(path, "w") as f:
        f.write(f"{n} 20\naddresses {a}\nsigma {j(sig.tolist())}\nexponents {len(ks)} {j([int(k) for k in ks])}\n")


def run(tag, addr, nxt, ks, want):
    n = len(addr); p, o = f"{S}/{tag}.txt", f"{S}/{tag}.out"; write_problem(p, addr, nxt, ks)
    seed = secrets.randbits(63)                    # fresh choice of the tokens compared by brute force
    opt = ["--mode", "both"] if n == 100 else ["--sample", "16"]
    t = time.time()
    q = subprocess.run([f"{S}/big", p, "--weights", f"{S}/weights.json", "--threads", "2", "--seed", str(seed), "--out", o, *opt],
                       capture_output=True, text=True)
    wall = time.time() - t; open(f"{S}/{tag}.log", "w").write(q.stdout + q.stderr)
    r = dict(tag=tag, n=n, exit=q.returncode, wall_s=round(wall, 2), stderr=q.stderr)
    m = re.search(r"^TOTAL n (\d+) exponents (\d+) tokens (\d+) right (\d+) wrong (\d+) undecided (\d+) bits_wrong (\d+) bits_undecided (\d+) "
                  r"smallest \|output\| (\S+) brute-compared token-loops (\d+) disagreements (\d+) generic (\d)", q.stdout, re.M)
    if not m: r["crashed"] = True; return r
    v = m.groups(); assert int(v[0]) == n and int(v[1]) == len(ks) and "T 64" in q.stdout
    assert [int(x) for x in re.findall(r"^k=(\d+):", q.stdout, re.M)] == [int(k) for k in ks]
    mism = []
    for e in range(len(ks)):
        got = [int(x) for x in open(f"{o}.{e}.txt")]; assert len(got) == n
        mism.append(sum(g != w for g, w in zip(got, want[e].tolist())))
        os.remove(f"{o}.{e}.txt") if n == 1_000_000 and not mism[-1] else None
    r.update(tokens=int(v[2]), right=int(v[3]), wrong=int(v[4]), undecided=int(v[5]), bits_wrong=int(v[6]), bits_undecided=int(v[7]),
             smallest_output=float(v[8]), brute_token_loops=int(v[9]), disagreements=int(v[10]), generic=int(v[11]),
             mismatches_vs_sealed=mism, result=re.search(r"^RESULT (.*)$", q.stdout, re.M)[1],
             max_bound=max(float(x) for x in re.findall(r"weight bound (\S+?);", q.stdout)))
    return r


if sys.argv[1] == "test":
    g = np.random.default_rng()
    for n, ra in ((100, True), (100, False), (10_000, True)):
        a = (g.choice(1 << 20, n, replace=False) if ra else np.arange(n)).astype(np.uint32); s = g.permutation(n)
        ks = [secrets.randbits(64), 7, 0]; want = []
        for k in ks:
            r, f = np.arange(n), s.copy()
            while k: r = f[r] if k & 1 else r; f = f[f]; k >>= 1
            want.append(a[r])
        want[1] = want[1].copy(); want[1][[3, 5]] = want[1][[5, 3]]     # planted error: comparison must report exactly 2
        r = run(f"throwaway_{n}_{ra}", a, a[s], ks, want); print(r)
        assert r["mismatches_vs_sealed"] == [0, 2, 0]
else:
    log = f"{S}/attempts.jsonl"; assert not os.path.exists(log), "already scored"
    put = lambda **k: (open(log, "a").write(json.dumps(k) + "\n"))
    for n in (100, 10_000, 1_000_000):
        I, A, K = (np.load(f"{D}/{p}_n{n}.npz") for p in ("inputs", "answers", "kinds"))
        ad, nx, ex, an = I["addr"], I["next_addr"], I["exponents"], A["answers"]
        for c in range(len(ad)):
            put(event="start", n=n, case=c, utc=time.strftime("%FT%TZ", time.gmtime()))
            r = run(f"n{n}_c{c}", ad[c], nx[c], ex[c], an[c]); r["kind"] = str(K["kind_names"][K["kind"][c]]); r["random_addr"] = bool(K["random_addr"][c])
            put(event="done", case=c, **r)
            if r.get("crashed"): print("CRASH", n, c, r["stderr"], flush=True); sys.exit(1)
        print("finished size", n, flush=True)
