#!/usr/bin/env python3
"""Search for a certificate that weights/net.txt is right on every input (see DESIGN.md, PermPower/Check.lean).

    mkcert.py net.txt [--chain m] [--iters N] [--kmax k] [--top n] [--out cert.txt]
                      [--prune eps] [--bits b]

Prints, per loop: role, gap `g` per differing name bit, score noise `N0` and leak `delta` of every head, and the
coordinates with the largest radius together with the weights to blame. Exit code 0 when a certificate exists;
with --out it is also written, after a second pass in exact integers that mirrors the Lean check.
From Python, for float weights:  analyse(from_arrays(B, K, WQ=..., ..., WU=...))  -> object with .ok, .radius, ...

Each coordinate is `A . literals +- r`. Literals before a loop: 1, K0.., X (own name), P, R; after attention also
P2 = name of pi pi i, C = name of pi rho i, S = name of rho rho i. `Kj` is bit t+j of k, -1 past the top.
"""
import argparse, itertools, math, sys
from fractions import Fraction
import numpy as np

NAMES = 'WQ WK WV WO Win bin Wout bout WU'.split()


class Net: pass


def read(path):
    N = Net(); L = open(path).read().split('\n'); assert L[0] == 'perm-power-net 1'
    for l in L[1:9]: k, v = l.split(); setattr(N, k, int(v))
    B, D, H, E, M = N.B, N.D, N.H, N.E, N.M
    N.i = {k: np.zeros(s, np.int64) for k, s in zip(NAMES, [(H, E, D)] * 3 + [(H, D, E), (M, D), (M,), (D, M), (D,), (B, D)])}
    for l in L[9:]:
        if l: t = l.split(); N.i[t[0]][tuple(map(int, t[1:-1]))] = int(t[-1])
    for k in NAMES: setattr(N, k, N.i[k] / N.den)
    return N


def from_arrays(B, K, **w):
    """Float weights shaped as in SPEC.md; analysis only."""
    N = Net(); N.B, N.K, N.T, N.den, N.i = B, K, K, None, None
    for k in NAMES: setattr(N, k, np.asarray(w[k], float))
    N.H, N.E, N.D = N.WQ.shape; N.M = len(N.Win); return N


# ---------- simulated runs: which literal does each coordinate hold ----------
def simulate(N, rng, n=12, runs=300):
    B, K, D = N.B, N.K, N.D
    ids = np.array([rng.choice(2 ** B, n, replace=False) if B < 16 else rng.integers(0, 2 ** B, n) for _ in range(runs)]) if 2 ** B >= n else np.tile(np.arange(2 ** B), (runs, 1))
    n = ids.shape[1]; sg = np.array([rng.permutation(n) for _ in range(runs)]); kb = rng.integers(0, 2, (runs, K)) * 2. - 1
    code = lambda s: ((np.take_along_axis(ids, s, 1)[..., None] >> np.arange(B)) & 1) * 2. - 1
    r = np.tile(np.arange(n), (runs, 1)); idn = r; p = sg; x = np.zeros((runs, n, D))
    x[..., :B] = code(idn); x[..., B:2 * B] = code(sg); x[..., 2 * B:3 * B] = code(idn); x[..., 3 * B:3 * B + K] = kb[:, None]
    out, bad = [], []
    for t in range(K + 1):
        kk = np.concatenate([kb[:, t:], -np.ones((runs, t))], 1)
        lit = np.concatenate([np.ones((runs, n, 1)), kk[:, None].repeat(n, 1), code(idn), code(p), code(r)], -1)
        out.append((x.reshape(runs * n, D).copy(), lit.reshape(runs * n, -1)))
        bad.append((np.einsum('rnb,rmb->rnm', x @ N.WU.T, code(idn)).argmax(-1) != r).mean())
        if t == K: return out, bad
        y = x.copy()
        for h in range(N.H):
            s = np.einsum('rne,rme->rnm', x @ N.WQ[h].T, x @ N.WK[h].T); s = np.exp(s - s.max(-1, keepdims=True)); s /= s.sum(-1, keepdims=True)
            y += np.einsum('rnm,rme->rne', s, x @ N.WV[h].T) @ N.WO[h].T
        x = y + N.bout + np.clip(y @ N.Win.T + N.bin, -1, 1) @ N.Wout.T
        r = np.where(kb[:, t:t + 1] > 0, np.take_along_axis(p, r, 1), r); p = np.take_along_axis(p, p, 1)


def layout(N, sim, lo, hi, thr):
    """Per coordinate the literals (columns 1, K0.., X, P, R) of its linear form, by regression on loops lo..hi."""
    D, K, B = N.D, N.K, N.B; Cs = []
    for t in range(lo, hi + 1):
        x, lit = sim[t]; L = lit.copy(); L[:, 1 + K - t:1 + K] = 0  # bits past the top are constant
        Cs.append(np.linalg.solve(L.T @ L + 1e-6 * len(L) * np.eye(L.shape[1]), L.T @ x).T)
    sup = []
    for c in range(D):
        j = c - 3 * B; slot = 0 <= j < K
        C = np.mean([X[c] for t, X in zip(range(lo, hi + 1), Cs) if not slot or j < K - t] or [0 * Cs[0][c]], 0)
        a = [v for v in range(1, len(C)) if abs(C[v]) > max(thr, .1 * abs(C[1:]).max())]
        if slot and 1 + j not in a: a = [1 + j] + a  # a bit past the top reads -1, so its slot literal covers a constant too
        a.sort(key=lambda v: -abs(C[v]))
        while len(need(N, a)) > 6: a.pop()
        sup.append([0] * int(abs(C[0]) > thr) + sorted(a))
    return sup


# ---------- one loop in affine arithmetic, floats ----------
def leak(B, g, n0):
    """min(1, exp(N0) ((1 + exp(-g))^B - 1))"""
    if g <= 0: return 1.
    l = n0 + (math.log(math.expm1(B * math.log1p(math.exp(-g)))) if g < 30 else math.log(B) - g)
    return math.exp(min(l, 0))


def heads(N, A, r, roles=None):
    """Role, g, N0, delta of each head: score(target) - score(j) >= g * hamming - N0."""
    B, nk = N.B, 1 + N.K; out = []; form = np.concatenate([A, np.diag(r)], 1)
    for h in range(N.H):
        G = (N.WQ[h] @ form).T @ (N.WK[h] @ form); L = abs(G).sum(0); n0 = 2 * L[nk + B:].sum(); best = None
        for role in ([1, 2] if roles is None else [roles[h]] if roles[h] else []):
            d = G[nk + role * B + np.arange(B), nk + np.arange(B)]; g = 2 * (2 * d - L[nk:nk + B])
            if best is None or g.min() > best['g']: best = dict(role=role, g=g.min(), n0=n0, delta=leak(B, g.min(), n0), gs=g, diag=d, L=L, G=G)
        if best is None: best = dict(role=0, delta=0.)
        elif roles is None and best['delta'] >= 1: best = dict(best, role=0, tried=best['role'], shown=best['delta'], delta=0.)
        out.append(best)
    return out


def attend(N, A, r, hd):
    """Coordinates after attention: F over 1, K, X, P, R, P2, C, S; `rho` is what the heads leak or read as junk;
    `reads[h]` how the noise of the item read by head h enters."""
    B, D, nk = N.B, N.D, 1 + N.K; F = np.zeros((D, nk + 6 * B)); F[:, :A.shape[1]] = A; rho = 0 * r; reads = []
    for h, o in enumerate(hd):
        OV = N.WO[h] @ N.WV[h]; V = OV @ A; F[:, :nk] += V[:, :nk]; ns = abs(OV) @ r; lit = abs(V[:, nk:]).sum(1)
        if o['role'] == 0: reads.append(0 * OV); rho += ns + lit; continue
        for src, dst in enumerate((1, 3, 4) if o['role'] == 1 else (2, 4, 5)): F[:, nk + dst * B:nk + (dst + 1) * B] += V[:, nk + src * B:nk + (src + 1) * B]
        rho += 2 * o['delta'] * (ns + lit); reads.append(OV * r)
    return F, rho, reads


def clampbox(b, hw):
    """lam x + mn <= clamp x <= lam x + mx  on [b-hw, b+hw]."""
    lo, hi = b - hw, b + hw; clo, chi = np.maximum(lo, -1), np.minimum(hi, 1); lin = (lo >= -1) & (hi <= 1); one = lo >= 1; mone = hi <= -1; flat = one | mone
    lam = np.where(flat, 0, np.where(lin, 1, np.floor(256 * (chi - clo) / np.maximum(hi - lo, 1e-300)) / 256)); fl, fh = clo - lam * lo, chi - lam * hi
    mn = np.where(lo < -1, np.minimum(lam - 1, fh), np.minimum(fl, fh)); mx = np.where(hi > 1, np.maximum(1 - lam, fl), np.maximum(fl, fh))
    fix = lambda z: np.where(one, 1., np.where(mone, -1., np.where(lin, 0., z)))
    return lam, fix(mn), fix(mx)


class Loop:
    def __init__(o, N, A, r, roles=None):
        o.N, o.r = N, r; o.nl = 1 + N.K + 6 * N.B; o.hd = heads(N, A, r, roles); o.F, o.rho, o.reads = attend(N, A, r, o.hd)
        o.FF = np.concatenate([o.F, np.diag(o.rho), np.diag(r)] + o.reads, 1); o.P = N.Win @ o.FF; o.P[:, 0] += N.bin
        o.W = abs(N.Wout) @ abs(o.P[:, :o.nl]) + abs(o.F)

    def intervals(o, c, act, detail=False):
        """Bounds of the new coordinate c for all signs of the literals `act`."""
        N = o.N; u = np.nonzero(N.Wout[c])[0]; w = N.Wout[c, u]; rows = np.concatenate([o.FF[c:c + 1], o.P[u]]); n = len(act)
        S = 1. - 2 * ((np.arange(2 ** n)[:, None] >> np.arange(n)) & 1); T = rows[:, [0] + act]; rows[:, [0] + act] = 0
        base = T[:, 0] + S @ T[:, 1:].T; hw = abs(rows).sum(1); lam, mn, mx = clampbox(base[:, 1:], hw[1:])
        mid = base[:, 0] + N.bout[c] + (lam * base[:, 1:]) @ w; cf = rows[0] + (lam * w) @ rows[1:]; e = abs(cf).sum(1); a, b = w * mn, w * mx
        lo, hi = mid + np.minimum(a, b).sum(1) - e, mid + np.maximum(a, b).sum(1) + e
        return (S, lo, hi, dict(u=u, w=w, cf=cf, relax=abs(b - a) / 2, base=base[:, 1:], hw=hw[1:])) if detail else (S, lo, hi)


def need(N, sup):
    """Literals to enumerate for a new form with support `sup`."""
    B, nk = N.B, 1 + N.K; w = []
    for v in sup:
        if v == 0 or v == N.K: continue  # constants: 1, and the new top bit, which is -1
        if v < nk: w.append(v + 1); continue
        t, b = divmod(v - nk, B); w += [[v], [nk + 3 * B + b], [nk + 4 * B + b, nk + 2 * B + b, 1]][t]
    return list(dict.fromkeys(w))


def newlits(N, sup, act, S):
    """Values of the new literals: X' = X, P' = P2, R' = C if K0 else R, K'j = K(j+1)."""
    B, nk = N.B, 1 + N.K; col = lambda v: S[:, act.index(v)]; out = np.ones((len(S), len(sup)))
    for i, v in enumerate(sup):
        if v == 0: continue
        if v == N.K: out[:, i] = -1; continue
        if v < nk: out[:, i] = col(v + 1); continue
        t, b = divmod(v - nk, B); out[:, i] = col(v) if t == 0 else col(nk + 3 * B + b) if t == 1 else np.where(col(1) > 0, col(nk + 4 * B + b), col(nk + 2 * B + b))
    return out


def fit(lit, lo, hi):
    """Coefficients of the linear form through the middle of the intervals."""
    if lit.shape[1] == 0: return np.zeros(0)
    if lit.shape[1] == 1: s = lit[:, 0]; return np.array([(np.where(s > 0, lo, -hi).min() + np.where(s > 0, hi, -lo).max()) / 2])
    return np.linalg.lstsq(lit, (lo + hi) / 2, rcond=None)[0]


def outputs(o, sup, memo, kmax, thr=.01):
    """For every coordinate: chosen literals and the interval of the new value for each sign pattern."""
    N = o.N; res = []
    for c in range(N.D):
        def ev(act):
            S, lo, hi = o.intervals(c, act); lit = newlits(N, sup[c], act, S); v = lit @ fit(lit, lo, hi); return max((hi - v).max(), (v - lo).max()), act, S, lo, hi, lit
        if c in memo: res.append(ev(memo[c])); continue
        req = need(N, sup[c]); best = ev(req); W = o.W[c]; cand = [int(v) for v in W[1:].argsort()[::-1][:4 * kmax] + 1 if v not in req and W[v] > thr]
        if best[0] > 1e-9:
            for v in cand:
                if len(best[1]) >= max(kmax, len(req)): break
                t = ev(best[1] + [v]); best = t if t[0] < best[0] * .97 - 1e-9 else best
            if 2 <= len(cand) and best[1] == req and len(req) + 2 <= kmax:  # adding one at a time can hide a joint gain
                t = ev(req + cand[:kmax - len(req)]); best = t if t[0] < best[0] * .9 - 1e-9 else best
        memo[c] = best[1]; res.append(best)
    return res


def land(N, res, sup, old=None):
    """New state from the output intervals; with `old` keep its centres and only widen it."""
    A = np.zeros((N.D, 1 + N.K + 3 * N.B)); r = np.zeros(N.D)
    if old is not None: A, r = old[0].copy(), old[1].copy()
    for c, (_, act, S, lo, hi, lit) in enumerate(res):
        if old is None: A[c, sup[c]] = fit(lit, lo, hi)
        v = lit @ A[c, sup[c]]; r[c] = max(r[c], (hi - v).max(), (v - lo).max())
    return A, r


# ---------- names for people ----------
def cname(N, c):
    B, K = N.B, N.K
    return f'x{c}' if c < B else f'p{c-B}' if c < 2 * B else f'r{c-2*B}' if c < 3 * B else f'k{c-3*B}' if c < 3 * B + K else f's{c-3*B-K}'


def vname(N, v, nl=None):
    nk = 1 + N.K
    if v == 0: return '1'
    if v < nk: return f'K{v-1}'
    if v >= (nl or nk + 6 * N.B): return f'noise({cname(N, v - (nl or nk + 6 * N.B))})'
    t, b = divmod(v - nk, N.B); return ['X', 'P', 'R', 'P2_', 'C', 'S'][t] + str(b)


def show_heads(N, hd):
    nk = 1 + N.K; B = N.B; nm = lambda u: vname(N, u, nk + 3 * B); top = lambda x: ', '.join(f'{nm(u)} {x[u]:.2f}' for u in x.argsort()[::-1][:5] if x[u] > .005)
    for h, o in enumerate(hd):
        if 'g' not in o: print(f'   head {h}: junk'); continue
        b = int(o['gs'].argmin()); role = o['role'] or o['tried']; col = 2 * abs(o['G'][:, nk + b]); col[nk + role * B + b] = 0
        print(f"   head {h}: reads {'?PR'[role]}{'' if o['role'] else ' FAILS, treated as junk'}; g={o['g']:.2f} (bit {b}: signal {2*o['diag'][b]:.2f}), N0={o['n0']:.3f}, delta={o.get('shown', o['delta']):.2e}")
        if o['g'] < 3.4 * o['diag'][b]: print('      off-target in that bit: ' + top(col))
        L = 2 * o['L']; L[:nk + B] = 0
        if o['n0'] > .3: print('      N0 from what keys hold: ' + top(L))


def blame(o, res, st, sup, c, top=5):
    N = o.N; _, act, S, lo, hi, lit = res[c]; v = lit @ st[0][c, sup[c]]; dev = np.maximum(hi - v, v - lo); i = int(dev.argmax()); _, _, _, t = o.intervals(c, act, True)
    print(f"      {cname(N, c)}: new value in [{lo[i]:.3f},{hi[i]:.3f}], centre {v[i]:.3f}, when " + (' '.join(('+' if S[i, q] > 0 else '-') + vname(N, v) for q, v in enumerate(act)) or 'always'))
    cf = t['cf'][i]; rx = t['relax'][i]
    def nm(u):
        if u < o.nl: return vname(N, u)
        k, q = divmod(u - o.nl, N.D); return (f'leak into {cname(N, q)}' if k == 0 else f'own error of {cname(N, q)}' if k == 1 else f'error of {cname(N, q)} in the item read by head {k-2}')
    it = [((lo[i] + hi[i]) / 2 - v[i], 'middle off centre')] + [(x, nm(u)) for u, x in enumerate(cf) if x] + \
         [(rx[m], f'bend of unit {t["u"][m]} (w={t["w"][m]:+.2f}, input {t["base"][i][m]:+.2f}+-{t["hw"][m]:.2f})') for m in range(len(rx))]
    print('         ' + ', '.join(f'{abs(x):.3f} {n}' for x, n in sorted(it, key=lambda z: -abs(z[0]))[:top] if abs(x) > 1e-4))


def readout(N, st):
    form = np.concatenate([st[0], np.diag(st[1])], 1); U = N.WU @ form; b = np.arange(N.B); return 2 * U[b, 1 + N.K + 2 * N.B + b] - abs(U).sum(1)


# ---------- search ----------
class Result: ok = False


def analyse(N, chain=3, iters=80, kmax=6, top=5, seed=0, thr=.05, settle=12, verbose=True, sim=None):
    """Result: ok, states [(A, r)], acts, roles, looped (last state maps into itself), margin, radius."""
    say = print if verbose else (lambda *a, **k: None); K, B, D = N.K, N.B, N.D; R = Result(); chain = min(chain, K)
    sim, bad = sim or simulate(N, np.random.default_rng(seed)); R.sim = sim, bad; say(f'simulated runs: wrong answers after all {K} loops {bad[-1]:.2%}, worst loop {max(bad[1:]):.2%}')
    sup = layout(N, sim, min(2, K - 1), max(K // 2, min(2, K - 1)), thr); R.sup, R.sim_bad = sup, bad; slot = lambda c: [1 + K + c] if c < 3 * B else [1 + c - 3 * B] if c < 3 * B + K else []
    odd = [f"{cname(N, c)}={'+'.join(vname(N, v) for v in sup[c]) or '0'}" for c in range(D) if sup[c] != slot(c)]
    if odd: say('holding something other than their own slot: ' + ' '.join(odd))
    A = np.zeros((D, 1 + K + 3 * B)); A[np.arange(3 * B), 1 + K + np.arange(3 * B)] = 1; A[3 * B + np.arange(K), 1 + np.arange(K)] = 1; st = (A, np.zeros(D))
    if N.T != K: say(f'NO CERTIFICATE: T = {N.T} but K = {K}'); R.why = 'T is not K'; return R
    def report(tag, o, res, s2):
        q = s2[1]; f = lambda a, b: f'{q[a:b].max(initial=0):.3f}'
        say(f'-- {tag}: radii x {f(0,B)}  p {f(B,2*B)}  r {f(2*B,3*B)}  k {f(3*B,3*B+K)}  scratch {f(3*B+K,D)};  readout margin {readout(N, s2).min():.3f}')
        if verbose: show_heads(N, o.hd); [blame(o, res, s2, sup, c) for c in q.argsort()[::-1][:top] if q[c] > 1e-3]
    def step(st, memo, old=None, roles=None): o = Loop(N, *st, roles); res = outputs(o, sup, memo, kmax); return o, res, land(N, res, sup, old)
    R.states, R.acts, R.roles, R.looped = [st], [], [], False; boom = lambda s: not np.isfinite(s[1]).all() or s[1].max() > 100
    def stop(why): say('NO CERTIFICATE: ' + why); R.why = why; return R
    for t in range(chain):
        memo = {}; o, res, st = step(st, memo); report(f'loop {t+1}', o, res, st)
        if boom(st): return stop(f'radii blow up in loop {t+1}')
        R.states.append(st); R.acts.append([memo[c] for c in range(D)]); R.roles.append([h['role'] for h in o.hd])
    if chain < K:
        cur, memo = st, {}; ro = [h['role'] for h in Loop(N, *st).hd]
        for i in range(settle):  # let the centres settle
            o, res, cur2 = step(cur, memo, None, ro)
            if boom(cur2): report(f'loop {chain+1+i}', o, res, cur2); return stop(f'radii blow up around loop {chain+1+i}')
            cur = cur2
        # one state that contains the end of the chain and its own image
        cur = (cur[0], cur[1] * 1.0001 + 1e-9); last = st
        if chain: o0, r0, _ = step(R.states[-2], {c: a for c, a in enumerate(R.acts[-1])}, None, R.roles[-1]); cur = land(N, r0, sup, cur)
        else: cur = (cur[0], np.maximum(cur[1], abs(cur[0] - st[0]).sum(1)))
        cur = (cur[0], np.where(cur[1] < 1e-8, 0, cur[1])); hist = []
        for i in range(iters):
            if i % 10 == 5: memo = {}
            o, res, s2 = step(cur, memo, cur, ro); gr = s2[1] - cur[1]; w = int(gr.argmax()); hist.append(gr[w]); R.growth = float(gr[w])
            if i < 3 or i % 10 == 9 or gr[w] <= 0: say(f'   widen {i+1}: growth {max(gr[w], 0):.2e} at {cname(N, w)}, largest radius {s2[1].max():.3f}')
            if gr[w] <= 0: R.looped = True; break
            if boom(s2): break
            f = 1.01 if i < 6 else 1.3 if i < 20 else 2.5; cur = (cur[0], cur[1] + f * gr * (gr > 0) + 1e-6 * (gr > 0))
        report(f'loops {chain+1}..{K}', o, res, s2); st = cur
        if not R.looped: return stop(f'no state found that contains its own image (still growing by {hist[-1]:.1e} per loop at {cname(N, w)}); slow growth: try --chain {K}')
        R.states[-1] = cur; R.acts.append([memo[c] for c in range(D)]); R.roles.append(ro)
    m = readout(N, st); R.margin, R.radius = float(m.min()), float(st[1].max())
    if m.min() <= 0: return stop(f'readout margin {m.min():.3f} at bit {m.argmin()}')
    R.ok = True; say(f'certificate found (floats): readout margin {m.min():.3f}'); return R


def box(N, h, kmax=7):
    """Do all states within h of the input encoding (own name exact, scratch near 0) stay there? Result, tightened if so."""
    K, B, D = N.K, N.B, N.D; R = Result(); q = 3 * B; A = np.zeros((D, 1 + K + q)); A[np.arange(q), 1 + K + np.arange(q)] = 1; A[q + np.arange(K), 1 + np.arange(K)] = 1
    sup = [list(np.nonzero(a)[0]) for a in A]; r = np.full(D, float(h)); r[:B] = 0; R.radius = h; memo = {}
    for i in range(6):
        o = Loop(N, A, r); res = outputs(o, sup, memo, kmax); new = land(N, res, sup, (A, 0 * r))[1]; R.need = new
        if (new > r).any(): break
        R.ok = True; R.roles = [[x['role'] for x in o.hd]]; R.acts = [[memo[c] for c in range(D)]]; R.states = [(A, r)]; r = new + .02 * (r - new)
    if R.ok: R.margin = float(readout(N, R.states[0]).min()); R.radius = float(R.states[0][1].max()); R.looped = True; R.ok = R.margin > 0
    return R


def trim(N, R):
    """Fewer enumerated signs in the final loop where the radius has room for it: every literal dropped halves the
    number of cases Lean has to check. Radii are widened as far as they stay closed (at most by a quarter)."""
    A, r = R.states[-1]; sup = [list(np.nonzero(a)[0]) for a in A]; acts = list(R.acts[-1])
    def needs(o, c, act):
        S, lo, hi = o.intervals(c, act); v = newlits(N, sup[c], act, S) @ A[c, sup[c]]; return max((hi - v).max(), (v - lo).max())
    for k in (1.25, 1.12, 1.05, 1.):
        o = Loop(N, A, r * k, R.roles[-1])
        if (readout(N, (A, r * k)) > 0).all() and all(needs(o, c, acts[c]) <= r[c] * k * (.99 if k > 1 else 1) + 1e-9 for c in range(N.D)): break
    else: return R
    r = r * k; before = sum(2 ** len(a) for a in acts)
    for c in range(N.D):
        req = need(N, sup[c]); W = o.W[c]
        if needs(o, c, req) <= .98 * r[c]: acts[c] = req; continue
        for v in sorted(set(acts[c]) - set(req), key=lambda v: W[v]):
            t = [u for u in acts[c] if u != v]
            if needs(o, c, t) <= .98 * r[c]: acts[c] = t
    R.states[-1] = (A, r); R.acts[-1] = acts; R.cases = before, sum(2 ** len(a) for a in acts); return R


def certify(N, chain=3, **kw):
    """Report from `analyse`; then look for the certificate that is cheapest to check (fewest separate first loops)."""
    say = print if kw.get('verbose', True) else (lambda *a: None); R = analyse(N, chain, **kw)
    if N.T != N.K: return R
    kw = {**kw, 'verbose': False}
    for m in (0, 1):
        if R.ok and m < chain:
            Q = analyse(N, m, sim=R.sim, **kw)
            if Q.ok: say(f'a certificate with {m} separate first loops exists: radius {Q.radius:.3f}, margin {Q.margin:.3f}'); return Q
    if not R.ok:
        for h in (.05, .1, .15, .2, .25, .3, .35, .4):
            Q = box(N, h)
            if Q.ok: say(f'certificate found (floats): everything within {h} of the input encoding stays there; radius {Q.radius:.3f}, margin {Q.margin:.3f}'); return Q
            c = int((Q.need - h * (np.arange(N.D) >= N.B)).argmax()); say(f'   box of radius {h}: {cname(N, c)} needs {Q.need[c]:.3f}')
    return R


# ---------- second pass in exact integers, mirroring PermPower/Check.lean ----------
LAM = 256


def code(N, v):
    """Column of the float layout -> variable number 16 * index + tag."""
    if v < 1 + N.K: return 16 * v
    t, b = divmod(v - 1 - N.K, N.B); return 16 * b + t + 1


def axpy(d, k, e):
    for v, x in e.items(): d[v] = d.get(v, 0) + k * x


def l1(d): return sum(map(abs, d.values()))


def with_noise(f, c, tag):
    if f[1] == 0: return f[0]
    d = dict(f[0]); d[16 * c + tag] = f[1]; return d


def lin(forms, row):
    d = {}
    for c, v in row: axpy(d, v, forms[c])
    return d


def rows(M): return [[(int(j), int(r[j])) for j in np.nonzero(r)[0]] for r in M]


def delta_bound(B, g, n0, d):
    """Softmax.lean's deltaBound."""
    up = lambda a, b: Fraction(a * 2 ** 100 // b + 1, 2 ** 100); q, r = divmod(g, d)
    e = up(3678794412 ** q * 24 * d ** 4, 10 ** (10 * q) * (24 * d ** 4 + 24 * d ** 3 * r + 12 * d ** 2 * r ** 2 + 4 * d * r ** 3 + r ** 4)); q, r = divmod(n0, d)
    return up(27182818286 ** q * (96 * d ** 4 + 96 * d ** 3 * r + 48 * d ** 2 * r ** 2 + 16 * d * r ** 3 + 5 * r ** 4), 10 ** (10 * q) * 96 * d ** 4) * ((1 + e) ** B - 1)


def exact_loop(N, S, st, dst, acts, roles, prune):
    """Tables for one loop from state st, the radius each coordinate needs around the centres dst[c][0], and a
    function giving these radii when units that move by at most tau (per coordinate) count as noise."""
    B, D, den, I = N.B, N.D, N.den, N.i; forms = [with_noise(f, c, 8) for c, f in enumerate(st)]; hd, Vs = [], []
    for h, role in enumerate(roles):
        Vs.append([lin(forms, r) for r in rows(I['WV'][h])])
        if role == 0: hd.append((0, 0, 0, 0, 0)); continue
        G = {}
        for q, k in zip(rows(I['WQ'][h]), rows(I['WK'][h])):
            if q and k:
                qe = lin(forms, q)
                for v, x in lin(forms, k).items():
                    if v % 16: axpy(G.setdefault(v, {}), x, qe)
        g = min(2 * G.get(16 * b + 1, {}).get(16 * b + role + 1, 0) - l1(G.get(16 * b + 1, {})) for b in range(B)); n0 = sum(l1(e) for v, e in G.items() if v % 16 != 1)
        if g <= 0: raise ValueError(f'head {h}: no gap')
        dl = delta_bound(B, 2 * g, 2 * n0, den ** 2 * S ** 2) * 2 ** 80; hd.append((role, g, n0, math.ceil(dl), 80))
    F = []
    for c in range(D):
        t = {}; axpy(t, den ** 2, forms[c]); n = 0
        for h, role in enumerate(roles):
            o = lin(Vs[h], [(int(e), int(I['WO'][h][c, e])) for e in np.nonzero(I['WO'][h][c])[0]]); ns = 0
            for v, x in o.items():
                if v % 16 == 0: t[v] = t.get(v, 0) + x
                elif v % 16 in (1, 2, 3, 8) and role: w = v + (2 + h if v % 16 == 8 else {(1, 1): 1, (1, 2): 2, (1, 3): 2, (2, 1): 2, (2, 2): 3, (2, 3): 3}[role, v % 16]); t[w] = t.get(w, 0) + x
                else: n += abs(x)
            if role: n -= -2 * hd[h][3] * sum(abs(x) for v, x in o.items() if v % 16) // 2 ** hd[h][4]
        F.append(chop(t, n, prune * den ** 2 * S))
    ff = [with_noise(f, c, 9) for c, f in enumerate(F)]; one = den ** 3 * S; P = []
    for m, r in enumerate(rows(I['Win'])):
        t = lin(ff, r); t[0] = t.get(0, 0) + int(I['bin'][m]) * den ** 2 * S; P.append(chop(t, 0, prune * one))
    W = rows(I['Wout']); need_ = [spread(N, one, F, ff, P, c, W[c], dst[c][0], acts[c], 0) for c in range(D)]
    return hd, F, P, need_, lambda dst, taus: [spread(N, one, F, ff, P, c, W[c], dst[c][0], acts[c], taus[c]) for c in range(D)], [moves(w, P, one) for w in W]


def moves(row, P, one):
    """How far each unit of a row can move its output, smallest first."""
    out = []
    for m, w in row:
        p, h = P[m]; b = p.get(0, 0); hw = h + l1(p) - abs(b); out.append(abs(w) * (max(min(b + hw, one), -one) - max(min(b - hw, one), -one)))
    return sorted(out)


def spread(N, one, F, ff, P, c, row, centre, act, tau):
    """Radius needed by output c around `centre` (coordOK in Check.lean)."""
    sc = N.den ** 4 * LAM; act_ = set(act); tg = [target_term(N, v, a, act) for v, a in centre.items()]; b0 = int(N.i['bout'][c]) * one * LAM
    split = lambda d: ([d.get(0, 0)] + [d.get(v, 0) for v in act], {v: x for v, x in d.items() if v and v not in act_})
    acc = {}; axpy(acc, N.den ** 2 * LAM, ff[c]); err = 0; lo0 = hi0 = b0; live = []
    for m, w in row:
        p, h = P[m]; b = p.get(0, 0); hw = h + l1(p) - abs(b); l, u = b - hw, b + hw; cl, ch = (max(min(z, one), -one) for z in (l, u))
        if abs(w) * (ch - cl) <= tau: x, y = w * LAM * cl, w * LAM * ch; lo0 += min(x, y); hi0 += max(x, y)
        elif -one <= l and u <= one: axpy(acc, w * LAM, p); err += abs(w) * LAM * h
        else: d, r = split(p); live.append((w, d, r, h, h + l1(r)))
    sd, rest = split(acc); e0 = l1(rest); worst = 0
    for signs in itertools.product((1, -1), repeat=len(act)):
        s = (1,) + signs; dot = lambda d: sum(x * y for x, y in zip(d, s)); t0 = dot(sd); lo, hi = t0 + lo0, t0 + hi0; ex, e = {}, err
        for w, d, r, h, hw in live:
            b = dot(d); lam, mn, mx = unit_val(one, b, hw); x, y = w * mn, w * mx; z = w * lam * b; lo += z + min(x, y); hi += z + max(x, y)
            if lam: axpy(ex, w * lam, r); e += abs(w * lam) * h
        e += l1({v: rest.get(v, 0) + ex.get(v, 0) for v in {*rest, *ex}}) if ex else e0
        t = sc * sum(a * (s[q1] if s[q0] == 1 else s[q2]) for a, q0, q1, q2 in tg); worst = max(worst, t - lo + e, hi + e - t)
    return -(-worst // sc)


def chop(t, n, eps):
    """Move coefficients below eps into the bound."""
    small = sum(abs(x) for v, x in t.items() if abs(x) < eps); return {v: x for v, x in sorted(t.items()) if x and abs(x) >= eps}, n + small


def unit_val(U, b, hw):
    lo, hi = b - hw, b + hw; L = LAM
    if U <= lo: return 0, L * U, L * U
    if hi <= -U: return 0, -L * U, -L * U
    if -U <= lo and hi <= U: return L, 0, 0
    clo, chi = max(lo, -U), min(hi, U); lam = (chi - clo) * L // (hi - lo); fl, fh, top = L * clo - lam * lo, L * chi - lam * hi, (L - lam) * U
    return lam, min(-top, fh) if lo <= -U else min(fl, fh), max(top, fl) if U <= hi else max(fl, fh)


def target_term(N, v, a, act):
    q = lambda v: 1 + act.index(v)
    if v == 0: return a, 0, 0, 0
    if v % 16 == 0: return (-a, 0, 0, 0) if v // 16 == N.K else (a, 0, q(v + 16), q(v + 16))
    if v % 16 == 1: return a, 0, q(v), q(v)
    if v % 16 == 2: return a, 0, q(v + 2), q(v + 2)
    return a, q(16), q(v + 2), q(v)


def exact(N, R, bits=20, prune=0., slack=.03, tries=12, say=print):
    """Integer certificate, or None. States are scaled by S = 2^bits; `slack` widens the radii a little, which lets
    the check skip units that hardly move."""
    S = 2 ** bits; ints = lambda A, r: [({code(N, v): x for v, x in sorted(((v, round(A[c][v] * S)) for v in np.nonzero(A[c])[0]), key=lambda z: code(N, z[0])) if x}, math.ceil(r[c] * S)) for c in range(N.D)]
    more = lambda st, k=1 + slack: [(f[0], math.ceil(f[1] * k)) for f in st]; st = [ints(A, r) for A, r in R.states]; acts = [[sorted(code(N, v) for v in a) for a in A] for A in R.acts]; m = len(st) - 1; steps = []
    if R.looped: st[m] = more(st[m])
    def finish(L, dst, act):
        """Hand out what is left of the radius to units treated as noise."""
        hd, F, P, nr, again, mv = L; tau = []
        for f, n, m in zip(dst, nr, mv):
            left = max(0, f[1] - n) * N.den ** 4 * 9 // 10; t = 0
            for x in m:
                left -= x
                if left < 0: break
                t = x
            tau.append(t)
        ok = [n <= f[1] for f, n in zip(dst, again(dst, tau))]; tau = [t if g else 0 for t, g in zip(tau, ok)]; assert all(n <= f[1] for f, n in zip(dst, again(dst, tau))); return hd, F, P, list(zip(tau, act))
    loop = None
    if R.looped:
        for i in range(tries):
            L = exact_loop(N, S, st[m], st[m], acts[m], R.roles[m], prune); w = max(n - f[1] for f, n in zip(st[m], L[3])); say(f'   exact pass {i+1}: ' + ('closed' if w <= 0 else f'needs {w / S:.1e} more'))
            if w <= 0: break
            st[m] = [(f[0], n + 2 * (n - f[1]) + 2 if n > f[1] else f[1]) for f, n in zip(st[m], L[3])]
        else: return None
        for i in range(tries):  # the last chained loop has to land in it as well
            if m == 0: break
            q = more([(f[0], 0) for f in st[0]]); cur = q
            for t in range(m - 1): cur = [(f[0], math.ceil(n * (1 + slack / 2))) for f, n in zip(st[t + 1], exact_loop(N, S, cur, st[t + 1], acts[t], R.roles[t], prune)[3])]
            nr = exact_loop(N, S, cur, st[m], acts[m - 1], R.roles[m - 1], prune)[3]
            if all(n <= f[1] for f, n in zip(st[m], nr)): break
            st[m] = [(f[0], max(f[1], math.ceil(n * 1.01) + 1)) for f, n in zip(st[m], nr)]; L = exact_loop(N, S, st[m], st[m], acts[m], R.roles[m], prune)
            if any(n > f[1] for f, n in zip(st[m], L[3])): say('the last chained loop does not land in the final state'); return None
        else: return None
        loop = finish(L, st[m], acts[m])
    if m: st[0] = [(f[0], 0) for f in st[0]]
    for c, (f, n) in enumerate(st[0]):  # the input lies in the first state
        t = dict(f); v = code(N, 1 + N.K + c) if c < 3 * N.B else 16 * (c - 3 * N.B + 1) if c < 3 * N.B + N.K else None
        if v is not None: t[v] = t.get(v, 0) - S
        if l1(t) > n: st[0][c] = (f, l1(t)); assert m or n >= l1(t), 'input not covered'
    for t in range(m):
        L = exact_loop(N, S, st[t], st[t + 1], acts[t], R.roles[t], prune)
        if not (R.looped and t == m - 1): st[t + 1] = [(f[0], math.ceil(n * (1 + slack / 2))) for f, n in zip(st[t + 1], L[3])]
        steps.append(finish(L, st[t + 1], acts[t]))
    forms = [with_noise(f, c, 8) for c, f in enumerate(st[-1])]
    for b, r in enumerate(rows(N.i['WU'])):
        f = lin(forms, r)
        if 2 * f.get(16 * b + 3, 0) <= l1(f): say(f'exact readout margin fails at bit {b}'); return None
    return S, st, steps, loop


def write(cert, path, say=print):
    """Whitespace-separated integers; lists carry their length first. Read by PermPower/CertLoad.lean."""
    out = []; S, st, steps, loop = cert
    def sv(d): out.append(len(d)); [out.extend(z) for z in sorted(d.items())]
    def tab(T): out.append(len(T)); [(sv(f), out.append(n)) for f, n in T]
    def step(dst, s):
        tab(dst); hd, F, P, act = s; out.append(len(hd)); [out.extend(h) for h in hd]; tab(F); tab(P); out.append(len(act)); [(out.append(t), out.append(len(a)), out.extend(a)) for t, a in act]
    out.append(S); tab(st[0]); out.append(len(steps)); [step(d, s) for d, s in zip(st[1:], steps)]; out.append(int(loop is not None))
    if loop: step([], loop)
    with open(path, 'w') as f:
        for i in range(0, len(out), 40): f.write(' '.join(map(str, out[i:i + 40])) + '\n')
    say(f'wrote {path}: {len(steps)} first loops' + (', then one step for all the rest' if loop else '') + f', {len(out)} integers')


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('net'); p.add_argument('--out')
    for k, v in dict(chain=3, iters=80, kmax=6, top=5, seed=0, thr=.05, bits=20, prune=-1.).items(): p.add_argument('--' + k, type=type(v), default=v)
    a = p.parse_args(); N = read(a.net); R = certify(N, a.chain, iters=a.iters, kmax=a.kmax, top=a.top, seed=a.seed, thr=a.thr); cert = None
    if R.ok and a.out:
        if R.looped: trim(N, R); print('sign patterns in the final loop: %d, %d after trimming' % getattr(R, 'cases', (0, 0)))
        keep = [(A.copy(), r.copy()) for A, r in R.states]
        for eps in [a.prune] if a.prune >= 0 else (3e-3, 1e-3, 3e-4, 1e-4, 0.):  # small coefficients of the intermediate forms count as noise if there is room
            R.states = list(keep)
            try: cert = exact(N, R, a.bits, eps, say=lambda *x: None)
            except (AssertionError, ValueError): cert = None
            if cert: print(f'coefficients below {eps} treated as noise'); break
        print('EXACT CERTIFICATE' if cert else 'NO EXACT CERTIFICATE')
        if cert: write(cert, a.out)
    sys.exit(0 if R.ok and (cert or not a.out) else 1)
