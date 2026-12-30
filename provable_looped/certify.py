"""Round trained weights to multiples of 1/S and decide, in exact rational arithmetic, whether the rounded
network is right for every permutation. The check is finite: it does not mention n, sigma or k.

A cell is one address bit of one token: three signs (a, p, r) = that bit of the token's own address, of the
address of sigma^(2^t)(i), and of the address of the partial answer. Claims checked:
  1 embed    the initial state of a cell with r = a is the +-1 vector phi(a, p, a)
  2 margin   for query cell s and key cells u, v:  q(s)(k(u) - k(v)) = 0 if a_u = a_v,  >= gap if a_u = p_s != a_v
  3 update   for both digits and every consistent cell pair, if a head puts weight >= 1 - delta on token p(i), the
             block returns exactly phi(a, p', r') with p' = p(p(i)), r' = r(p(i)) if digit else r
  4 output   the logit has the sign of r
2 bounds the lost softmax mass by (1 + e^-gap)^W - 1, for any number of tokens with distinct W-bit addresses."""
import itertools, json, math, sys, torch
from fractions import Fraction as F
PM = (-1, 1)

def quantise(sd, S):
    w = {k: v.double() for k, v in sd.items()}; q = {k: torch.round(v * S).long() for k, v in w.items()}
    return q, {k: (q[k] / S - w[k]).abs() for k in w}

def to_json(q, S, meta=None):
    L = lambda t: t.tolist()
    return dict(S=S, c=len(q['e0']), E=L(q['E']), e0=L(q['e0']), D=L(q['D']),
                heads=[dict(Q=L(q['Q'][h]), K=L(q['K'][h]), V=L(q['V'][h]), O=L(q['O'][h])) for h in range(len(q['Q']))],
                W1=L(q['W1']), c1=L(q['c1']), W2=L(q['W2']), c2=L(q['c2']), U=L(q['U'][0]), u0=int(q['u0'][0]), **(meta or {}))

def certify(w, verbose=True):
    S = w['S']; f = lambda M: [[F(x, S) for x in r] for r in M]; g = lambda v: [F(x, S) for x in v]
    E, e0, D, W1, c1, W2, c2, U, u0 = f(w['E']), g(w['e0']), f(w['D']), f(w['W1']), g(w['c1']), f(w['W2']), g(w['c2']), g(w['U']), F(w['u0'], S)
    assert len(w['heads']) == 1; Q, K, V, O = (f(w['heads'][0][k]) for k in 'QKVO'); c = w['c']
    dot = lambda r, x: sum(a * b for a, b in zip(r, x)); mv = lambda M, x: [dot(r, x) for r in M]; clamp = lambda z: max(F(-1), min(F(1), z))
    def fail(m): 
        if verbose: print('FAIL', m)
        return None
    phi = {}
    for a, p in itertools.product(PM, PM): phi[a, p, a] = [clamp(z + b) for z, b in zip(mv(E, [a, p]), e0)]
    if any(abs(x) != 1 for v in phi.values() for x in v): return fail('initial state is not at a corner')
    def step(g, s, u, d):      # block on query cell s, target cell u; every attended value may move by d * range
        h = [x + y for x, y in zip(phi[s], D[g])]; v = mv(V, [x + y for x, y in zip(phi[u], D[g])])
        rng = [2 * sum(abs(x) for x in r) for r in V]                                # |V h - V h'| over the cube
        y = [(hh + dot(o, v) - d * sum(abs(x) * r for x, r in zip(o, rng)), hh + dot(o, v) + d * sum(abs(x) * r for x, r in zip(o, rng))) for hh, o in zip(h, O)]
        iv = lambda r, x: (sum(a * (x_[0] if a > 0 else x_[1]) for a, x_ in zip(r, x)), sum(a * (x_[1] if a > 0 else x_[0]) for a, x_ in zip(r, x)))
        m = [tuple(max(F(0), z + b) for z in iv(r, y)) for r, b in zip(W1, c1)]
        return [tuple(z + b + yy for z, yy in zip(iv(r, m), y_)) for r, b, y_ in zip(W2, c2, y)]
    for _ in range(3):         # derive the remaining corners from ideal attention
        for g, s, u in itertools.product((0, 1), list(phi), list(phi)):
            if u[0] == s[1]:
                t = (s[0], u[1], u[2] if g else s[2]); z = [clamp(l) for l, _ in step(g, s, u, F(0))]
                if phi.setdefault(t, z) != z: return fail(f'cell {t} reached with two states')
    if len(phi) < 8 or any(abs(x) != 1 for v in phi.values() for x in v): return fail('a state is not at a corner')
    gap = None
    for g in (0, 1):
        q = {s: mv(Q, [x + y for x, y in zip(phi[s], D[g])]) for s in phi}; k = {s: mv(K, [x + y for x, y in zip(phi[s], D[g])]) for s in phi}
        for s, u, v in itertools.product(phi, repeat=3):
            if u[0] != s[1]: continue
            d = dot(q[s], [x - y for x, y in zip(k[u], k[v])])
            if v[0] == u[0] and d != 0: return fail('key depends on more than the address')
            if v[0] != u[0]: gap = d if gap is None else min(gap, d)
    if gap <= 0: return fail('no margin')
    def ok(d):
        for g, s, u in itertools.product((0, 1), phi, phi):
            if u[0] == s[1]:
                t = phi[s[0], u[1], u[2] if g else s[2]]
                if any((lo < 1 if x > 0 else hi > -1) for x, (lo, hi) in zip(t, step(g, s, u, d))): return False
        return True
    if not ok(F(0)): return fail('update')
    lo, hi = 0, 4096
    while hi - lo > 1: mid = (lo + hi) // 2; lo, hi = (mid, hi) if ok(F(mid, 4096)) else (lo, mid)
    if lo == 0: return fail('no slack for softmax leakage')
    if any(s[2] * (dot(U, x) + u0) <= 0 for s, x in phi.items()): return fail('output')
    delta = F(lo, 4096)
    return dict(phi={''.join('+' if t > 0 else '-' for t in s): [int(x) for x in v] for s, v in phi.items()}, gap=gap, delta=delta,
                max_W=math.floor(math.log1p(float(delta / (1 - delta))) / math.log1p(math.exp(-float(gap)))))

if __name__ == '__main__':
    sd = torch.load(sys.argv[1])['sd']
    for S in (1, 2, 3, 4, 5, 6, 8, 16, 32, 64):
        q, mv = quantise(sd, S); r = certify(to_json(q, S))
        print('S', S, 'nonzero', sum(int((v != 0).sum()) for v in q.values()), 'moved at most %.3f' % max(m.max().item() for m in mv.values()),
              {k: (str(v) if k != 'phi' else v) for k, v in r.items()} if r else None)
