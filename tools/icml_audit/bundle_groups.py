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

    def __init__(self, name, X, lo, hi, top, state, fine=False):
        self.name, self.X, self.lo, self.hi, self.state = name, X, lo, hi, state
        self.free = (X > lo) & (X < hi)
        self.open = (X > lo) & (X < top)  # includes the noise just below the ceiling
        self.fine = fine  # so fine a grid that equal values never happen by chance
        self.step = np.diff(X, axis=1)


def running_maximum(c, g, kin):
    """No decreases among the moves of unsaturated values."""
    moves = c.free[:, :-1] & c.free[:, 1:] & (c.step != 0)
    down = c.step < 0
    rate = rate_outside(down, moves, g, c.state[:, :-1])
    expect = (rate * moves).sum(1)
    able = (expect >= 0.3) & (moves.sum(1) >= 2)
    never = able & ~(down & moves).any(1)
    k, n = int(never[g].sum()), int(able[g].sum())
    if n < 3 or k < n:
        return None
    ev = float(np.log10(np.maximum(1 - rate[g & able], 1e-3))[moves[g & able]].sum())
    return max(ev, runs_upper(k, n, int(never.sum()), int(able.sum()))), {
        "siblings_differ": bool(c.fine or (int(moves[kin].sum()) >= 10 and (down & moves)[kin].sum() >= 0.2 * moves[kin].sum()
                                           and rate[g & able][moves[g & able]].mean() > 0.15)),
        "decreases": 0, "expected_from_other_runs": round(float(expect[g & able].sum()), 1), "runs": n}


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
            p += math.log10(3 * T if s == 0 or e == T - 1 else T * (T + 1))
            if best is None or p < best[0]:
                best = (p, {"evaluations": [s + 1, e + 1], "repeats": h, "of": n, "usual_rate": round(float(r), 3)})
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
            best = (p, {"evaluations": (at + 1).tolist(), "repeats": h, "of": n, "usual_rate": round(float(r), 3)})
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

SINGLE = {
    "running maximum: unsaturated values never go down": running_maximum,
    "repeated values: forward-filled, stale or shifted evaluations": repeated_values,
    "smoothed or averaged over evaluations": smoothed,
    "two neighbouring evaluations exchanged": swapped,
    "last value replaced by the best one": best_for_last,
    "values on a coarser grid: another number of test items": other_denominator,
}
DOUBLE = {
    "held-out column holds training exactness": follows_training,
    "held-out and training columns are one evaluation apart": misaligned,
}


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
                s = min(v[0][0] + v[1][0], 0.0)
                v.append((s + math.log10(1 - math.log(10) * s), "test and train", {a: b for _, a, b in v}))
            p, channel, ev = min(v, key=lambda x: x[0])
            p += math.log10(tests)
            if p < WARNING:
                found[(what, channel)].append((p, name, level, g, ev))
    for (what, channel), lst in found.items():
        told = np.zeros(len(lst[0][3]), bool)
        for p, name, level, g, ev in sorted(lst, key=lambda x: x[0]):
            if (told & g).sum() > 0.5 * g.sum():
                continue  # the same runs under a wider or narrower heading
            told |= g
            add("group_transform", "error" if p < ERROR and (what not in NATURE or _siblings(ev)) else "warning",
                {"file": file, "arm": name, "level": level, "field": channel}, what,
                {"log10_p": round(p, 1), "tests": tests, **ev})


def curve_state(X):
    """Level bin and direction of the last step: the state on which chance rates depend."""
    up = np.concatenate([np.zeros((len(X), 1), int), np.sign(np.diff(X, axis=1)).astype(int)], axis=1) + 1
    return np.digitize(X, STATES) * 3 + up
