"""A wider certificate than certify.py, for networks that are right but write their state differently at different
loops. Same exact rational arithmetic, same claims, two conditions relaxed. Not used for the published weights.

certify.py wants one table cell -> state. The digit read at a loop is the same for every token, so all tokens
always share one table, but nothing forces that table to be the same after every loop: a network may, say, flip the
sign of a channel each time round. Here a MODE is one such table (cell -> state), the start is mode 0, each digit
maps a mode to a mode, and the check runs over every mode reached. Mode 0 need not be saturated.
Keys may also depend slightly on more than the address: if that can cost the right token at most `spread` per bit,
the lost softmax mass is at most (e^spread + e^-gap)^W - e^(spread W), which is certify.py's bound at spread 0."""
import itertools, json, math, sys
from fractions import Fraction as F
PM = (-1, 1); dot = lambda r, x: sum(a * b for a, b in zip(r, x)); mv = lambda M, x: [dot(r, x) for r in M]
clamp = lambda z: max(F(-1), min(F(1), z)); add = lambda x, y: [a + b for a, b in zip(x, y)]


def largest_W(gap, spread, delta):
    if spread == 0: return math.floor(math.log1p(float(delta / (1 - delta))) / math.log1p(math.exp(-float(gap))))
    e, g, lim, W = math.exp(float(spread)), math.exp(-float(gap)), float(delta / (1 - delta)), 0
    while W < 4096 and (e + g) ** (W + 1) - e ** (W + 1) <= lim: W += 1
    return W


def certify_modes(w, limit=64):
    """A dict with the certificate, or a string saying which claim fails."""
    S = w['S']; f = lambda M: [[F(x, S) for x in r] for r in M]; g_ = lambda v: [F(x, S) for x in v]; hd = w['heads'][0]; assert len(w['heads']) == 1
    E, e0, D, W1, c1, W2, c2, U, u0 = f(w['E']), g_(w['e0']), f(w['D']), f(w['W1']), g_(w['c1']), f(w['W2']), g_(w['c2']), g_(w['U']), F(w['u0'], S)
    Q, K, V, O = (f(hd[k]) for k in 'QKVO'); rng = [2 * sum(map(abs, r)) for r in V]; wob = [sum(abs(x) * r for x, r in zip(o, rng)) for o in O]
    iv = lambda r, y: (sum(a * y_[a < 0] for a, y_ in zip(r, y)), sum(a * y_[a > 0] for a, y_ in zip(r, y)))

    def step(xs, xu, g, d):    # interval of the pre-clamp state when the attended value may be off by d of its range
        h = add(xs, D[g]); v = mv(V, add(xu, D[g])); mid = add(h, mv(O, v)); y = [(m - d * b, m + d * b) for m, b in zip(mid, wob)]
        m = [tuple(max(F(0), z + b) for z in iv(r, y)) for r, b in zip(W1, c1)]
        return [tuple(z + b + yy for z, yy in zip(iv(r, m), y_)) for r, b, y_ in zip(W2, c2, y)]

    goto = lambda s, u, g: (s[0], u[1], u[2] if g else s[2]); pairs = lambda M: [(s, u) for s in M for u in M if u[0] == s[1]]
    modes = [{(a, p, a): tuple(clamp(z) for z in add(mv(E, [a, p]), e0)) for a in PM for p in PM}]; to = {}; i = 0
    while i < len(modes):
        for g in (0, 1):
            new = {}
            for s, u in pairs(modes[i]):
                z = tuple(clamp(l) for l, _ in step(modes[i][s], modes[i][u], g, F(0))); t = goto(s, u, g)
                if any(abs(x) != 1 for x in z): return f'mode {i} digit {g}: state of {t} is not at a corner'
                if new.setdefault(t, z) != z: return f'mode {i} digit {g}: two states for {t}'
            if new not in modes: modes.append(new)
            to[i, g] = modes.index(new)
        i += 1
        if len(modes) > limit: return f'more than {limit} modes'
    gap, spread = None, F(0)
    for M, g in itertools.product(modes, (0, 1)):
        q = {s: mv(Q, add(x, D[g])) for s, x in M.items()}; k = {s: mv(K, add(x, D[g])) for s, x in M.items()}
        for (s, u), v in itertools.product(pairs(M), M):
            d = dot(q[s], [x - y for x, y in zip(k[u], k[v])])
            if v[0] == u[0]: spread = max(spread, -d)
            else: gap = d if gap is None else min(gap, d)
    if gap <= 0: return f'no margin ({float(gap):.2f})'
    def ok(d): return all((lo >= 1 if x > 0 else hi <= -1) for (i, g), j in to.items() for s, u in pairs(modes[i])
                          for x, (lo, hi) in zip(modes[j][goto(s, u, g)], step(modes[i][s], modes[i][u], g, d)))
    lo, hi = 0, 4096
    while hi - lo > 1: mid = (lo + hi) // 2; lo, hi = (mid, hi) if ok(F(mid, 4096)) else (lo, mid)
    if lo == 0: return 'no slack for softmax leakage'
    if any(s[2] * (dot(U, x) + u0) <= 0 for M in modes for s, x in M.items()): return 'output'
    name = lambda s: ''.join('+' if t > 0 else '-' for t in s); delta = F(lo, 4096)
    return dict(modes=[{name(s): [float(z) for z in x] for s, x in M.items()} for M in modes], to={f'{i},{g}': j for (i, g), j in to.items()},
                gap=gap, spread=spread, delta=delta, max_W=largest_W(gap, spread, delta))


if __name__ == '__main__':
    for path in sys.argv[1:]:
        r = certify_modes(json.load(open(path))); print(path, r if isinstance(r, str) else {k: str(v) for k, v in r.items() if k != 'modes'} | {'modes': len(r['modes'])})
