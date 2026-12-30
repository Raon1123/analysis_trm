"""Draw the sealed test set. All entropy comes from the operating system; no seed is stored or printed."""
import os, secrets, sys, zipfile
import numpy as np

W, M = 20, 1 << 64
D = os.path.dirname(os.path.abspath(__file__))
R = secrets.SystemRandom()
G = np.random.Generator(np.random.PCG64(secrets.randbits(256)))
KINDS = ["uniform", "n_cycle", "two_cycles", "coprime", "bit_flip", "identity"]
# kind -> (number of cases, how many of those use random 20-bit addresses)
PLAN = {100: dict(uniform=(120, 40), n_cycle=(20, 7), two_cycles=(20, 7), coprime=(20, 7), bit_flip=(15, 5), identity=(5, 1)),
        10_000: dict(uniform=(8, 3), n_cycle=(3, 1), two_cycles=(3, 1), coprime=(3, 1), bit_flip=(2, 1), identity=(1, 0)),
        1_000_000: dict(uniform=(1, 0), n_cycle=(1, 0), coprime=(1, 0))}
EXP_KINDS = ["uniform64", "dense_ones", "small", "random_bit_length"]


def primes(limit):
    s = np.ones(limit + 1, bool); s[:2] = False
    for p in range(2, int(limit ** .5) + 1):
        if s[p]: s[p * p::p] = False
    return [int(p) for p in np.flatnonzero(s)]


def coprime_lengths(n):
    """Pairwise coprime cycle lengths (powers of distinct primes) with sum <= n and a huge lcm."""
    ps, total = [], 0
    for p in primes(min(n, 20_000)):
        if total + p > n: break
        ps.append(p); total += p
    for _ in range(R.randrange(3)):                 # vary the instance: drop up to two primes
        ps.remove(R.choice(ps))
    lens = {p: p for p in ps}; left = n - sum(ps)
    while True:                                     # spend the slack on higher prime powers
        ok = [p for p in ps if lens[p] * (p - 1) <= left]
        if not ok: break
        p = R.choice(ok); left -= lens[p] * (p - 1); lens[p] *= p
    return list(lens.values())                      # leftover items are fixed points


def from_cycles(n, lens):
    order, s, at = G.permutation(n), np.arange(n), 0
    for L in lens:
        c = order[at:at + L]; s[c] = np.roll(c, -1); at += L
    assert at <= n
    return s


def make(n, kind, rand_addr):
    if kind == "bit_flip":                          # x -> x XOR 2^b where the partner exists, else fixed
        if rand_addr:
            b = R.randrange(W)
            low = np.array([x for x in range(1 << W) if not x >> b & 1])
            half = G.choice(low, n // 2, replace=False)
            addr = G.permutation(np.concatenate([half, half | (1 << b)]))
        else:
            b = R.choice([b for b in range(W) if 1 << b < n]); addr = np.arange(n)
        pos = np.full(1 << W, -1); pos[addr] = np.arange(n)
        q = pos[addr ^ (1 << b)]
        return np.where(q >= 0, q, np.arange(n)), addr
    addr = G.choice(1 << W, n, replace=False) if rand_addr else np.arange(n)
    if kind == "uniform": s = G.permutation(n)
    elif kind == "n_cycle": s = from_cycles(n, [n])
    elif kind == "two_cycles": s = from_cycles(n, [2] * R.choice([n // 2, R.randint(n // 4, n // 2)]))
    elif kind == "coprime": s = from_cycles(n, coprime_lengths(n))
    elif kind == "identity": s = np.arange(n)
    return s, addr


def exponents():
    dense = M - 1
    for b in R.sample(range(64), R.randrange(4)): dense ^= 1 << b   # 0 to 3 digits cleared
    L = R.randint(1, 64)
    return [secrets.randbits(64), dense, R.randrange(1000), (1 << (L - 1)) | secrets.randbits(L - 1) if L > 1 else 1]


def powers_by_cycles(s, ks):
    """sigma^k for each k, by cycle decomposition."""
    n = len(s); nxt = s.tolist(); seen = bytearray(n); out = np.empty((len(ks), n), np.int64)
    for i in range(n):
        if seen[i]: continue
        c, j = [], i
        while not seen[j]: seen[j] = 1; c.append(j); j = nxt[j]
        L = len(c)
        if L == 1: out[:, i] = i; continue
        c = np.array(c)
        for a, k in enumerate(ks): out[a, c] = c[(np.arange(L) + k % L) % L]
    return out


def save(name, **a):
    np.savez_compressed(os.path.join(D, name), salt=np.frombuffer(os.urandom(32), np.uint8), **a)
    os.chmod(os.path.join(D, name), 0o600)


for n, plan in PLAN.items():
    cases = [(k, i < r) for k, (c, r) in plan.items() for i in range(c)]
    R.shuffle(cases)
    C = len(cases)
    addr, nxt = np.empty((C, n), np.uint32), np.empty((C, n), np.uint32)
    ex, ans = np.empty((C, 4), np.uint64), np.empty((C, 4, n), np.uint32)
    for c, (kind, ra) in enumerate(cases):
        s, a = make(n, kind, ra); ks = exponents()
        assert all(0 <= k < M for k in ks)
        addr[c], nxt[c], ex[c] = a, a[s], np.array(ks, np.uint64)
        ans[c] = a[powers_by_cycles(s, ks)]
    save(f"inputs_n{n}.npz", addr=addr, next_addr=nxt, exponents=ex)
    save(f"answers_n{n}.npz", answers=ans)
    save(f"kinds_n{n}.npz", kind=np.array([KINDS.index(k) for k, _ in cases], np.uint8),
         kind_names=np.array(KINDS), random_addr=np.array([r for _, r in cases]), exponent_kinds=np.array(EXP_KINDS))
    print("wrote size", n, flush=True)
