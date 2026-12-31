"""Logging transforms that show in a group of runs even when no single run is decisive.

Groups are arm x k, arm, arm bundle and (for Sudoku) arm. For each transform a group is compared with
all runs outside it. Two probabilities are computed and the larger one counts: the evidence from the
single evaluations (chance rates come from outside runs in the same state) and the evidence from whole
runs (how rarely that many of the outside runs look like this). A finding needs a stated effect as
well. ``error`` means p < 1e-6 after Bonferroni correction over groups, channels and transforms.
"""

from __future__ import annotations

import math
import warnings
from collections import defaultdict

import numpy as np

ERROR, WARNING = -6.0, -3.0
STATES = np.array([4, 10, 16, 25, 41, 129, 385, 481, 501, 507, 510, 512])  # level bins for counts out of 512


def binom_upper(hits, n, rate):
    """log10 of a Chernoff bound on P(Binomial(n, rate) >= hits)."""
    if n == 0 or hits <= n * rate:
        return 0.0
    q = hits / n
    kl = q * math.log(q / rate) + (0 if q == 1 else (1 - q) * math.log((1 - q) / (1 - rate)))
    return -n * kl / math.log(10)


def runs_upper(k, n, K, N):
    """log10 P(at least k marked runs among n drawn from N of which K are marked)."""
    if n == 0 or k == 0:
        return 0.0
    lc = lambda a, b: (math.lgamma(a + 1) - math.lgamma(b + 1) - math.lgamma(a - b + 1)) if 0 <= b <= a else -math.inf  # noqa: E731
    v = [lc(K, i) + lc(N - K, n - i) - lc(N, n) for i in range(k, min(n, K) + 1)]
    m = max(v, default=-math.inf)
    return 0.0 if m == -math.inf else min(0.0, (m + math.log(sum(math.exp(x - m) for x in v))) / math.log(10))


def rate_outside(event, able, inside, state=None):
    """Smoothed chance of ``event`` per cell, from runs outside the group, by state if given. [run, t]"""
    out = ~inside
    if state is None:
        r = (event[out] & able[out]).sum(0) + 0.5
        return np.broadcast_to(r / (able[out].sum(0) + 1), event.shape)
    m = int(state.max()) + 1
    use = able[out]
    n = np.bincount(state[out][use], minlength=m)
    h = np.bincount(state[out][use], weights=event[out][use], minlength=m)
    return ((h + 0.5) / (n + 1))[state]


def rank_p(a, b):
    """log10 one-sided rank-sum p that values ``a`` are larger than ``b``."""
    v = np.concatenate([a, b])
    s = np.sort(v)
    r = (np.searchsorted(s, a, "left") + np.searchsorted(s, a, "right") + 1) / 2
    n, m = len(a), len(b)
    z = (r.sum() - n * (n + m + 1) / 2) / math.sqrt(n * m * (n + m + 1) / 12)
    p = max(math.erfc(z / math.sqrt(2)) / 2, 1e-300)
    return max(math.log10(p), -(math.lgamma(n + m + 1) - math.lgamma(n + 1) - math.lgamma(m + 1)) / math.log(10))


class Channel:
    """One kind of curve for all runs, with the masks that the tests need."""

    def __init__(self, name, X, lo, hi, top, state, fine=False, arm=None):
        self.name, self.X, self.lo, self.hi, self.state = name, X, lo, hi, state
        self.free = (X > lo) & (X < hi)
        self.open = (X > lo) & (X < top)  # includes the noise just below the ceiling
        self.arm = arm
        self.fine = fine  # so fine a grid that equal values never happen by chance
        self.step = np.diff(X, axis=1)


def running_maximum(c, g, kin):
    """No decreases, neither among the moves of unsaturated values nor from the ceiling."""
    moves = c.free[:, :-1] & c.free[:, 1:] & (c.step != 0)
    roof = c.X[:, :-1] >= c.hi
    down = np.where(roof, c.step <= -3, c.step < 0)
    chance = moves | roof
    rate = rate_outside(down, chance, g, c.state[:, :-1])
    expect = (rate * chance).sum(1)
    able = (expect >= 0.3) & (chance.sum(1) >= 2)
    never = able & ~(down & chance).any(1)
    k, n = int(never[g].sum()), int(able[g].sum())
    if n < 3 or k < n:
        return None
    ev = float(np.log10(np.maximum(1 - rate[g & able], 1e-3))[chance[g & able]].sum())
    runs = runs_upper(k, n, int(never.sum()), int(able.sum()))
    # Arms differ in how often their curves fall. Would even the arm that falls most rarely explain none?
    quiet = 0.0
    if c.arm is not None:
        ratio = []
        for a in set(c.arm[~g].tolist()):
            m = (c.arm == a) & ~g
            if chance[m].sum() >= 40:
                ratio.append(((down & chance)[m].sum() + 0.5) / max(float((rate * chance)[m].sum()), 1e-9))
        if len(ratio) >= 8:
            quiet = -min(ratio) * float(expect[g & able].sum()) / math.log(10)
    family = int(chance[kin].sum()) >= 10 and (down & chance)[kin].sum() >= 0.5 * (rate * chance)[kin].sum() > 1
    return max(ev, min(runs, quiet)), {
        "siblings_differ": bool(c.fine or (family and float(rate[g & able][chance[g & able]].mean()) > 0.05)),
        "decreases": 0, "expected_from_other_runs": round(float(expect[g & able].sum()), 1), "runs": n,
        "log10_p_at_the_rate_of_the_quietest_other_arm": round(quiet, 1)}


def repeated_values(c, g, kin):
    """Consecutive values exactly equal, in a block of evaluations, where they usually differ."""
    able = c.open[:, :-1]
    same = c.step == 0
    rate = np.maximum(rate_outside(same, able, g, c.state[:, :-1]), rate_outside(same, able, g))
    A, H = able[g].sum(0), (same & able)[g].sum(0)
    R = (np.where(able, rate, 0)[g]).sum(0)
    T, best = len(A), None
    for s in range(T):
        for e in range(s, T):
            n, h = int(A[s:e + 1].sum()), int(H[s:e + 1].sum())
            if n < 3 or h < 0.9 * n:
                continue
            away = np.r_[0:max(s - 1, 0), min(e + 2, T):T]
            own = (H[away].sum() + 0.5) / (A[away].sum() + 1) if A[away].sum() >= 5 else 0.0
            r = min(max(R[s:e + 1].sum() / n, own), 0.999)
            if h / n < r + 0.4 or (r > 0.25 and not c.fine):  # quiet curves repeat by nature
                continue
            full = (same | ~able)[:, s:e + 1].all(1) & (able[:, s:e + 1].sum(1) >= 1)
            has = able[:, s:e + 1].any(1)
            p = binom_upper(h, n, r)
            if not c.fine:
                p = max(p, runs_upper(int(full[g].sum()), int(has[g].sum()), int(full.sum()), int(has.sum())))
            # a stretch at either end is the usual fault; one in the middle has more places to be
            places = math.log10(3 * T if s == 0 or e == T - 1 else T * (T + 1))
            p += places
            if best is None or p < best[0]:
                best = (p, {"evaluations": [s + 1, e + 1], "repeats": h, "of": n, "usual_rate": round(float(r), 3),
                            "_places": places})
    # Stale values at scattered evaluations: the same ones in all runs, none of the others.
    at = np.flatnonzero((A >= 3) & (H >= 0.9 * A))
    rest = np.setdiff1d(np.flatnonzero(A), at)
    if 2 <= len(at) and A[rest].sum() >= 5:
        n, h = int(A[at].sum()), int(H[at].sum())
        r = min(max(float(R[at].sum()) / n, (H[rest].sum() + 0.5) / (A[rest].sum() + 1)), 0.999)
        choice = (math.lgamma(T + 1) - math.lgamma(len(at) + 1) - math.lgamma(T - len(at) + 1)) / math.log(10)
        full = (same | ~able)[:, at].all(1) & (able[:, at].sum(1) >= 2)
        has = able[:, at].sum(1) >= 2
        p = choice + max(binom_upper(h, n, r), runs_upper(int(full[g].sum()), int(has[g].sum()), int(full.sum()),
                                                          int(has.sum())))
        if h / n > r + 0.4 and (r <= 0.25 or c.fine) and (best is None or p < best[0]):
            best = (p, {"evaluations": (at + 1).tolist(), "repeats": h, "of": n, "usual_rate": round(float(r), 3),
                        "_places": choice})
    return best


def smoothed(c, g, kin):
    """Successive changes of a fluctuating value should alternate (correlation near -1/2)."""
    d = np.where(c.open[:, 1:] & c.open[:, :-1], c.step, np.nan).astype(float)
    typical = np.nanmedian(np.abs(d), axis=1, keepdims=True) if np.isfinite(d).any() else d
    d[np.abs(d) > 6 * np.maximum(typical, 1)] = np.nan  # climbs and dips are not fluctuation
    d = d - np.nanmean(d, axis=1, keepdims=True)
    pair = d[:, 1:] * d[:, :-1]
    n = np.isfinite(pair).sum(1)
    with np.errstate(all="ignore"):
        rho = np.nansum(pair, 1) / np.nansum(d ** 2, 1) * (np.isfinite(d).sum(1) / np.maximum(n, 1))
    able = (n >= 6) & np.isfinite(rho)
    a, b = rho[g & able], rho[~g & able]
    if len(a) < 5 or len(b) < 10 or np.median(a) < -0.2 or np.median(b) > np.median(a) - 0.2:
        return None
    k = rho[kin & able]
    differ = len(k) >= 8 and np.median(k) < np.median(a) - 0.3 and rank_p(a, k) < -3
    return rank_p(a, b), {"siblings_differ": bool(differ), "median_correlation_of_changes": round(float(np.median(a)), 2),
                          "other_runs": round(float(np.median(b)), 2), "runs": len(a)}


def swapped(c, g, kin):
    """At one evaluation, all climbing runs go up, down and up again."""
    X = c.X
    a, b, d, e = X[:, :-3], X[:, 1:-2], X[:, 2:-1], X[:, 3:]
    low, high = np.minimum(a, e), np.maximum(a, e)
    able = (e > a) & c.open[:, 1:-2] & c.open[:, 2:-1] & (np.minimum(b, d) >= low) & (np.maximum(b, d) <= high) & (b != d)
    odd = able & (b > d)
    by_time, best = rate_outside(odd, able, g), None
    pooled = (odd[~g].sum() + 0.5) / (able[~g].sum() + 1)
    for t in range(able.shape[1]):
        n, h = int(able[g, t].sum()), int(odd[g, t].sum())
        away = np.delete(np.arange(able.shape[1]), [x for x in (t - 1, t, t + 1) if 0 <= x < able.shape[1]])
        own = (odd[g][:, away].sum() + 0.5) / (able[g][:, away].sum() + 1)
        r = min(max(float(by_time[0, t]), pooled, own if able[g][:, away].sum() >= 5 else 0), 0.99)
        if n >= 3 and h >= 0.9 * n and h / n > r + 0.4:
            p = max(binom_upper(h, n, r), runs_upper(h, n, int(odd[:, t].sum()), int(able[:, t].sum())))
            p += math.log10(able.shape[1])
            if best is None or p < best[0]:
                best = (p, {"evaluations": [t + 1, t + 2], "inversions": h, "of": n, "usual_rate": round(float(r), 3)})
    return best


def best_for_last(c, g, kin):
    """The last value equals the maximum in every run, mostly tied exactly with an earlier evaluation."""
    X = c.X
    top = X[:, :-1].max(1)
    often = (X[:, -9:-1] == top[:, None]).mean(1)  # how usual is the maximum late in this run?
    able = (often < 0.5) & (top > c.lo)
    marked, tied = able & (X[:, -1] >= top), able & (X[:, -1] == top)
    n = int(able[g].sum())
    if n < 3 or marked[g].sum() < n or tied[g].sum() < 0.4 * n:
        return None
    fallen = np.median(X[:, -4:-1], axis=1) < 0.8 * top
    shape = np.digitize(often, [0.01, 0.2, 0.3]) * 6 + np.digitize(top, [0.1 * c.hi, 0.9 * c.hi]) * 2 + fallen
    ev = 0.0
    for s in set(shape[g & able].tolist()):
        o, here = ~g & able & (shape == s), g & able & (shape == s)
        r_mark = max((marked[o].sum() + 0.5) / (o.sum() + 1), float(often[here].mean()))
        r_tie = max((tied[o].sum() + 0.5) / (o.sum() + 1), float(often[here].mean()))
        ev += tied[here].sum() * math.log10(r_tie) + (marked & ~tied)[here].sum() * math.log10(r_mark)
    k = int(tied[g].sum())
    whole = min(runs_upper(n, n, int(marked.sum()), int(able.sum())), runs_upper(k, n, int(tied.sum()), int(able.sum())))
    return ev if c.fine and k >= 3 else max(ev, whole), {"runs_with_last_equal_to_maximum": n, "exact_ties": k,
                            "share_in_other_runs": round(float(marked[~g & able].mean()) if (~g & able).any() else 0, 3)}


def other_denominator(c, g, kin):
    """All values are multiples of a coarser unit."""
    v = c.X[g].astype(int)
    fresh = np.concatenate([np.ones((len(v), 1), bool), np.diff(v, axis=1) != 0], axis=1) & (v > c.lo) & (v < c.hi)
    x = v[fresh]
    for m in (8, 4, 2):
        if len(x) >= 8 and (x % m == 0).all():
            o = c.X[~g].astype(int)
            rest = float((o[(o > c.lo) & (o < c.hi)] % m == 0).mean())
            return len(x) * math.log10(max(rest, 1 / m)), {"unit": m, "values": len(x), "share_in_other_runs": round(rest, 3)}
    return None


def follows_training(test, train, g):
    """While training is still incomplete, held-out exactness already equals training exactness."""
    part = (train.X > 25) & (train.X < 0.95 * 512)
    able = part.sum(1) >= 1
    d = np.abs(test.X - train.X)
    near = able & (np.where(part, d, 0).max(1) <= 20)
    n, k = int(able[g].sum()), int(near[g].sum())
    if n < 3 or k < 0.9 * n:
        return None
    r = (near[~g].sum() + 0.5) / (able[~g].sum() + 1)
    if k / n < r + 0.4:
        return None
    return max(binom_upper(k, n, r), runs_upper(k, n, int(near.sum()), int(able.sum()))), {
        "runs": k, "of": n, "largest_gap_in_permutations": int(np.where(part, d, 0)[g & near].max()),
        "share_in_other_runs": round(float(r), 3)}


def unshared_drops(test, train, g):
    """Where training collapses for an evaluation, held-out collapses as far; in the group it falls less or not."""
    def joint(m):
        fall = (train.step < -0.08 * 512) & (train.X[:, :-1] > 0.9 * 512) & (test.X[:, :-1] > 0.9 * 512)
        return int(fall[m].sum()), int((fall & (test.step < 0.6 * train.step))[m].sum())
    (n, k), (N, K) = joint(g), joint(~g)
    if n < 4 or N < 10 or k > 0.1 * n or K < 0.7 * N:
        return None
    return (n - k) * math.log10((N - K + 0.5) / (N + 1)) + (1 if k else 0), {
        "training_drops": n, "held_out_falls_as_far": k, "in_other_runs": f"{K}/{N}"}


def misaligned(test, train, g):
    """Drops hit both curves at the same evaluation; in the group they are one evaluation apart."""
    def drops(c):
        d = np.zeros(c.X.shape, bool)
        d[:, 1:] = (c.step < -0.08 * 512) & (c.X[:, :-1] > 0.3 * 512)
        return d
    a, b = drops(test), drops(train)
    count = lambda m, lag: int((a[m][:, max(lag, 0):a.shape[1] + min(lag, 0)]  # noqa: E731
                                & b[m][:, max(-lag, 0):a.shape[1] - max(lag, 0)]).sum())
    total = int(min(a[g].sum(), b[g].sum()))
    out0, out_all = count(~g, 0), int(min(a[~g].sum(), b[~g].sum()))
    if total < 4 or out_all < 10 or out0 < 0.7 * out_all:
        return None
    for lag in (-1, 1):
        k = count(g, lag)
        if k >= 0.7 * total and count(g, 0) <= 0.2 * total:
            r = (count(~g, lag) + 0.5) / (out_all + 1)
            return binom_upper(k, total, min(r, 0.99)), {"shift": lag, "joint_drops": k, "of": total,
                                                         "others_aligned": f"{out0}/{out_all}"}
    return None


# An arm can be quiet or smooth by nature. These two are errors only if runs of the same arm at another k,
# which share that nature, do not show the pattern (or if the values are so fine that noise always shows).
NATURE = {"smoothed or averaged over evaluations", "running maximum: unsaturated values never go down"}

def _patterns(T):
    """Sets of evaluations that a fault could touch: all, every m-th, single ones."""
    t = np.arange(T)
    out = {"all": np.ones(T, bool)}
    for m in (2, 3, 4, 5):
        out |= {f"every {m}. from {o}": t % m == o for o in range(m)}
    return out | {f"only {k}": t == k for k in range(T)}


def _relations(X, least):
    """Evaluations as a function of others in the same run: name -> (match, able, size of movement)."""
    n, T = X.shape
    X = X.astype(np.int64)
    none = np.zeros((n, T), bool)
    out = {}

    def put(name, t0, t1, match, size):
        m, a, s = none.copy(), none.copy(), np.zeros((n, T), np.int64)
        m[:, t0:t1], s[:, t0:t1] = match, size
        a[:, t0:t1] = size >= least
        out[name] = (m, a, s)
    y = X[:, 1:-1]
    put("mean of its two neighbours", 1, T - 1, np.abs(2 * y - X[:, :-2] - X[:, 2:]) <= 1, np.abs(X[:, :-2] - X[:, 2:]))
    y = X[:, 2:]
    put("mean of the two evaluations before", 2, T, np.abs(2 * y - X[:, 1:-1] - X[:, :-2]) <= 1, np.abs(X[:, 1:-1] - X[:, :-2]))
    y = X[:, 2:]
    put("straight continuation of the two before", 2, T, y == 2 * X[:, 1:-1] - X[:, :-2], np.abs(X[:, 1:-1] - X[:, :-2]))
    y, a, b = X[:, 1:-2], X[:, :-3], X[:, 3:]
    put("one third of the way to a later evaluation", 1, T - 2, np.abs(3 * y - 2 * a - b) <= 2, np.abs(a - b))
    y = X[:, 2:-1]
    put("two thirds of the way from an earlier evaluation", 2, T - 1, np.abs(3 * y - a - 2 * b) <= 2, np.abs(a - b))
    y = X[:, 2:-2]
    put("mean of the evaluations two apart", 2, T - 2, np.abs(2 * y - X[:, :-4] - X[:, 4:]) <= 1, np.abs(X[:, :-4] - X[:, 4:]))
    return out


def interpolated(c, g, kin):
    """Evaluations that were not made: they equal, to the rounding, a value computed from their neighbours."""
    if not hasattr(c, "relations"):
        c.relations = _relations(c.X, 200 if c.fine else 3)
    T, best, tried = c.X.shape[1], None, 0
    patterns = _patterns(T)
    tried = math.log10(len(patterns) * len(c.relations))
    for name, (match, able, size) in c.relations.items():
        kind = np.digitize(size, [5, 9, 17, 33, 65, 129])  # large movements are hit by chance less often
        rate = rate_outside(match, able, g, kind)
        A, H, R = able[g].sum(0), (match & able)[g].sum(0), (rate * able)[g].sum(0)
        for what, p in patterns.items():
            n, h = int(A[p].sum()), int(H[p].sum())
            if n < 6 or h < 0.95 * n:
                continue
            rest = int(A[~p].sum())
            own = (H[~p].sum() + 0.5) / (rest + 1)  # smooth curves fit everywhere, not at chosen places
            r = min(max(float(R[p].sum()) / n, own if rest >= 6 else 0.5), 0.999)
            if h / n < r + 0.35:
                continue
            q = binom_upper(h, n, r) + tried
            if best is None or q < best[0]:
                best = (q, {"evaluations": what, "computed_as": name, "exact_fits": h, "of": n,
                            "usual_rate": round(float(r), 3), "_places": tried})
    return best


def _could_be_average(X, top):
    """Which curves could be a rounded average of values in [0, top]? {name: [run]}. A necessary condition."""
    X = X.astype(float)
    n, T = X.shape
    out = {}
    for w in (2, 3, 4, 5):
        lo, hi = np.zeros((n, T)), np.full((n, T), float(top))
        for _ in range(2):
            for t in range(w, T):
                d = w * (X[:, t] - X[:, t - 1])
                lo[:, t] = np.maximum(lo[:, t], lo[:, t - w] + d - w)
                hi[:, t] = np.minimum(hi[:, t], hi[:, t - w] + d + w)
            for t in range(T - 1, w - 1, -1):
                d = w * (X[:, t] - X[:, t - 1])
                lo[:, t - w] = np.maximum(lo[:, t - w], lo[:, t] - d - w)
                hi[:, t - w] = np.minimum(hi[:, t - w], hi[:, t] - d + w)
            for t in range(w - 1, T):
                s0, s1 = w * X[:, t] - w / 2, w * X[:, t] + w / 2
                a, b = lo[:, t - w + 1:t + 1].sum(1), hi[:, t - w + 1:t + 1].sum(1)
                for j in range(t - w + 1, t + 1):
                    lo[:, j] = np.maximum(lo[:, j], s0 - (b - hi[:, j]))
                    hi[:, j] = np.minimum(hi[:, j], s1 - (a - lo[:, j]))
                    a, b = lo[:, t - w + 1:t + 1].sum(1), hi[:, t - w + 1:t + 1].sum(1)
        out[f"mean of the last {w} evaluations"] = (lo <= hi + 1e-6).all(1)
    for beta in (0.5, 0.7, 0.8, 0.9):
        x = (X[:, 1:] - beta * X[:, :-1]) / (1 - beta)
        e = 0.5 * (1 + beta) / (1 - beta)
        out[f"exponential average {beta}"] = ((x + e >= 0) & (x - e <= top)).all(1)
    t = np.arange(1, T)
    x, e = (t + 1) * X[:, 1:] - t * X[:, :-1], t + 0.5
    out["mean of all evaluations so far"] = ((x + e >= 0) & (x - e <= top)).all(1)
    return out


def _shuffled_share(x, name, tries=60):
    """Share of random orders of the values after the climb for which the curve could still be an average."""
    start = int(np.argmax(x >= 0.9 * x.max())) + 1
    if len(x) - start < 8:
        return 1.0
    rng = np.random.default_rng(0)
    Y = np.repeat(x[None], tries, axis=0)
    for y in Y:
        y[start:] = rng.permutation(y[start:])
    return (float(_could_be_average(Y, 512)[name].sum()) + 1) / (tries + 1)


def averaged(c, g, kin):
    """Fluctuating curves that could all be averages, although genuine fluctuating curves hardly ever could."""
    if c.fine:
        return None  # far from 0 and from the total nothing can be excluded
    if not hasattr(c, "average"):
        c.average = _could_be_average(c.X, 512)
        turns = []
        for d in c.step:  # changes of direction, small moves left out; a quiet curve has none and says nothing
            s = np.sign(d[np.abs(d) >= 3])
            turns.append(int((s[1:] != s[:-1]).sum()))
        c.turns = np.digitize(turns, [1, 2, 3, 5, 8])
    best = None
    for name, fits in c.average.items():
        able = c.turns >= 1
        n = int(able[g].sum())
        if n < 3 or not fits[g & able].all():
            continue
        o = able & ~g
        rate = np.array([(fits[o & (c.turns == s)].sum() + 0.5) / ((o & (c.turns == s)).sum() + 1) for s in range(6)])
        p = float(np.log10(rate[c.turns[g & able]]).sum()) + math.log10(len(c.average))
        if p > WARNING:
            continue
        # A curve away from 0 and 512 could always be an average. So compare each run with itself: how often
        # does the same set of plateau values, in random order, still pass?
        own = [_shuffled_share(c.X[i], name) for i in np.flatnonzero(g & able)]
        rate_run = np.maximum(rate[c.turns[g & able]], own)
        p = float(np.log10(rate_run).sum()) + math.log10(len(c.average))
        if best is None or p < best[0]:
            best = (p, {"could_be": name, "fluctuating_runs": n,
                        "share_in_other_fluctuating_runs": round(float(fits[o].mean()), 3) if o.any() else 0.0})
    return best


def constant_evaluation(c, g, kin):
    """At one evaluation all runs of the group have the same value although other runs differ there."""
    T, best = c.X.shape[1], None
    for t in range(T):
        v = c.X[g, t]
        if (v != v[0]).any() or not 0 < t:
            continue
        beside = c.X[g][:, [x for x in (t - 1, t + 1) if x < T]]
        # Runs that sit at this value anyway, or just arrive there or leave, say nothing.
        n = int((np.abs(beside - v[0]).min(axis=1) >= (2000 if c.fine else 15)).sum())
        if n < 3:
            continue
        near = c.X[~g][:, max(t - 1, 0):t + 2]
        r = max(((c.X[~g, t] == v[0]).sum() + 0.5) / ((~g).sum() + 1), float((near == v[0]).mean()))
        p = n * math.log10(r) + math.log10(T) if r < 0.6 else 0.0
        if best is None or p < best[0]:
            best = (p, {"evaluation": t, "common_value": int(v[0]), "usual_rate": round(float(r), 3), "runs": n})
    return best


def shifted_ceiling(c, g, kin):
    """Solved runs settle at one common value below the ceiling: an offset or a factor was applied."""
    top = c.X.max(1)
    often = (c.X == top[:, None]).sum(1)
    settled = (often >= 4) & (top > 0.8 * 512) if not c.fine else np.zeros(len(top), bool)
    n = int(settled[g].sum())
    if n < 3 or (top[g & settled] != top[g & settled][0]).any() or top[g & settled][0] > 509:
        return None  # one or two permutations that a model never learns are no fault of the log
    if top[g].max() > top[g & settled][0]:
        return None
    below = settled & (top < 512)
    r = (below[~g].sum() + 0.5) / (settled[~g].sum() + 1)
    return max(n * math.log10(r), runs_upper(n, n, int(below.sum()), int(settled.sum()))), {
        "common_maximum": int(top[g & settled][0]), "settled_runs": n, "share_in_other_runs": round(float(r), 3)}


SINGLE = {
    "one evaluation has the same value in all runs of the group": constant_evaluation,
    "solved runs settle at a common value below the ceiling": shifted_ceiling,
    "running maximum: unsaturated values never go down": running_maximum,
    "repeated values: forward-filled, stale or shifted evaluations": repeated_values,
    "smoothed or averaged over evaluations": smoothed,
    "two neighbouring evaluations exchanged": swapped,
    "last value replaced by the best one": best_for_last,
    "evaluations computed from their neighbours instead of made": interpolated,
    "every curve is an average over evaluations": averaged,
    "values on a coarser grid: another number of test items": other_denominator,
}
DOUBLE = {
    "held-out exactness does not fall when training does: it was processed": unshared_drops,
    "held-out column holds training exactness": follows_training,
    "held-out and training columns are one evaluation apart": misaligned,
}


def _shown(ev):
    return {a: _shown(b) if isinstance(b, dict) else b for a, b in ev.items() if not a.startswith("_")}


def _siblings(ev):
    parts = [v for v in ev.values() if isinstance(v, dict)] or [ev]
    return all(v.get("siblings_differ") for v in parts)


def check_groups(channels: list[Channel], groups: dict, file: str, add) -> None:
    """Run the battery. ``groups``: name -> (level, runs, other runs of the same arm)."""
    tests = len(groups) * (len(SINGLE) * len(channels) + (len(DOUBLE) if len(channels) == 2 else 0))
    found = defaultdict(list)
    for name, (level, g, kin) in groups.items():
        if g.sum() < 3 or (~g).sum() < 10:
            continue
        jobs = [(what, c.name, fn, (c, g, kin)) for what, fn in SINGLE.items() for c in channels]
        if len(channels) == 2:
            jobs += [(what, "test/train", fn, (*channels, g)) for what, fn in DOUBLE.items()]
        parts = defaultdict(list)
        for what, channel, fn, args in jobs:
            with np.errstate(all="ignore"), warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)  # runs without fluctuation give empty means
                res = fn(*args)
            if res is not None and math.isfinite(res[0]):
                parts[what].append((res[0], channel, res[1]))
        for what, v in parts.items():
            if len(v) == 2 and v[0][2].get("evaluations") == v[1][2].get("evaluations"):  # both curves, same fault
                shared = min(v[0][2].get("_places", 0), v[1][2].get("_places", 0))  # the place is chosen once
                s = min(v[0][0] + v[1][0] - shared, 0.0)
                v.append((s + math.log10(1 - math.log(10) * s), "test and train", {a: b for _, a, b in v}))
            v = [(p + math.log10(tests), channel, ev, what not in NATURE or _siblings(ev)) for p, channel, ev in v]
            p, channel, ev, decisive = min(v, key=lambda x: (not (x[0] < ERROR and x[3]), x[0]))
            if p < WARNING:
                found[(what, channel)].append((p, name, level, g, ev, p < ERROR and decisive))
    for (what, channel), lst in found.items():
        told = np.zeros(len(lst[0][3]), bool)
        for p, name, level, g, ev, hard in sorted(lst, key=lambda x: (not x[5], x[0])):
            if (told & g).sum() > 0.5 * g.sum():
                continue  # the same runs under a wider or narrower heading
            told |= g
            add("group_transform", "error" if hard else "warning",
                {"file": file, "arm": name, "level": level, "field": channel}, what,
                {"log10_p": round(p, 1), "tests": tests, **_shown(ev)})


def curve_state(X):
    """Level bin and direction of the last step: the state on which chance rates depend."""
    up = np.concatenate([np.zeros((len(X), 1), int), np.sign(np.diff(X, axis=1)).astype(int)], axis=1) + 1
    return np.digitize(X, STATES) * 3 + up


def check_single_runs(channels: list[Channel], names: list, where, add) -> None:
    """Interpolated evaluations in one run: both channels of the run must agree on the pattern."""
    if len(channels) == 2:
        test, train = channels
        fall = (train.step < -0.08 * 512) & (train.X[:, :-1] > 0.9 * 512) & (test.X[:, :-1] > 0.9 * 512)
        apart = fall & ~(test.step < 0.6 * train.step)
        N, K = int(fall.sum()), int(apart.sum())
        for i in np.flatnonzero(apart.sum(1) >= 2):
            n, k = int(fall[i].sum()), int(apart[i].sum())
            r = (K - k + 0.5) / (N - n + 1)
            p = binom_upper(k, n, r) + math.log10(len(names))
            if N - n >= 40 and r < 0.1 and p < -1:
                add("curve_shape", "error" if p < -4 else "warning", where(i, "test_*"),
                    "held-out exactness does not follow the drops of training exactness in the same run",
                    {"training_drops": n, "not_followed": k, "share_not_followed_in_other_runs": round(r, 3),
                     "log10_p": round(p, 1)})
    T = channels[0].X.shape[1]
    P = np.stack(list(_patterns(T).values())).astype(int)
    some = np.zeros(len(names), bool)
    for c in channels:
        c.relations = getattr(c, "relations", None) or _relations(c.X, 200 if c.fine else 3)
        for match, able, _ in c.relations.values():
            n, h = able.astype(int) @ P.T, (match & able).astype(int) @ P.T
            some |= ((n >= 6) & (h >= 0.95 * n)).any(1)
    for i in np.flatnonzero(some):
        g = np.zeros(len(names), bool)
        g[i] = True
        found = [(c.name, r) for c in channels if (r := interpolated(c, g, None)) is not None]
        if not found:
            continue
        p = sum(r[0] - r[1]["_places"] for _, r in found) + max(r[1]["_places"] for _, r in found)
        if len({r[1]["evaluations"] for _, r in found}) > 1:
            p = min(r[0] for _, r in found)
        p += math.log10(len(names))
        if p < WARNING - 1:
            add("derived_values", "error" if p < ERROR - 1 else "warning", where(i, found[0][0]),
                "evaluations are computed from their neighbours instead of made",
                {"log10_p": round(p, 1), **{a: _shown(r[1]) for a, r in found}})
