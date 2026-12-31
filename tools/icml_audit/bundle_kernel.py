"""How surprising is a curve, given how curves of the same bundle usually move?

Model without a formula: the next value of a curve, given its last two values, is distributed
like the next values of the ``NEIGH`` most similar moments of *other* runs in the bundle (same kind
of curve, test or train). Saturated, constant or smooth stretches are predictable, so they carry
no evidence; fluctuations, climbs and dips are not, so they do. All evidence is in log10 units.
"""

from __future__ import annotations

import numpy as np

SIZE = 512
NEIGH = 40
TOL = (0, 1, 2, 3, 4, 6)  # a copy may differ by this many permutations per evaluation


class Kernel:
    """Transition model of one kind of curve. ``X`` holds counts out of 512, one row per run."""

    def __init__(self, X: np.ndarray):
        self.X = X = np.asarray(X, dtype=np.int32)
        n, T = X.shape
        U = np.arcsin(np.sqrt(np.clip(X, 0, SIZE) / SIZE)).astype(np.float32)
        self.run = np.repeat(np.arange(n), T - 1)
        prev = np.concatenate([U[:, :1], U[:, :-2]], axis=1)  # the first step has only one past value
        self.state = np.stack([U[:, :-1].ravel(), prev.ravel()], axis=1)
        self.step = (U[:, 1:] - U[:, :-1]).ravel()
        self.same = (X[:, 1:] == X[:, :-1]).ravel()
        self.early = np.tile(np.arange(T - 1) == 0, n)
        self.near = np.concatenate([self._neighbours(self.state[s:s + 512], self.run[s:s + 512], self.early[s:s + 512])
                                    for s in range(0, len(self.run), 512)]) if n else np.zeros((0, 1), int)

    def _neighbours(self, state, run, early):
        d = np.abs(state[:, None, 0] - self.state[None, :, 0]) + 0.5 * np.abs(state[:, None, 1] - self.state[None, :, 1])
        d = d + 0.05 * (early[:, None] != self.early[None])
        d[run[:, None] == self.run[None]] = np.inf
        k = min(NEIGH, len(self.run) - 1)
        return np.argpartition(d, k - 1, axis=1)[:, :k]

    def _forecast(self):
        """Values that the neighbours' steps would lead to: shape (runs * (T-1), NEIGH)."""
        return SIZE * np.sin(np.clip(self.state[:, :1] + self.step[self.near], 0, np.pi / 2)) ** 2

    def closeness(self, smooth_discount: bool = True) -> np.ndarray:
        """-log10 P(an unrelated run is within TOL[d] of this curve at t | it was close before). [d, run, t]"""
        n, T = self.X.shape
        ahead = self._forecast()
        target = self.X[:, 1:].reshape(-1, 1)
        out = np.zeros((len(TOL), n, T))
        for i, tol in enumerate(TOL):
            hit = (np.abs(ahead - target) <= tol + 0.5).sum(1)
            out[i, :, 1:] = -np.log10((hit + 1) / (ahead.shape[1] + 2)).reshape(n, T - 1)
            first = self.X[:, 0]
            near = (np.abs(first[:, None] - first[None]) <= tol).sum(1) - 1
            out[i, :, 0] = -np.log10((near + 1) / (n + 1))
            if not smooth_discount:
                continue
            # A smooth curve goes on as it went: two smooth curves that are close stay close.
            smooth = np.clip((2 * tol + 1) / (2 * self._surprise() + 1), 1e-3, 1)
            out[i] = np.minimum(out[i], -np.log10(smooth))
        return out

    def _surprise(self) -> np.ndarray:
        """Distance of each value from the continuation of its own curve, or the usual such distance if larger."""
        X = self.X.astype(float)
        line = np.full(X.shape, np.inf)
        line[:, 2:] = np.abs(X[:, 2:] - 2 * X[:, 1:-1] + X[:, :-2])
        bend = np.full(X.shape, np.inf)
        bend[:, 3:] = np.abs(X[:, 3:] - 3 * X[:, 2:-1] + 3 * X[:, 1:-2] - X[:, :-3])
        r = np.minimum(line, bend)
        pad = np.pad(np.where(np.isinf(r), np.nan, r), ((0, 0), (3, 3)), constant_values=np.nan)
        with np.errstate(all="ignore"):
            usual = np.nanmedian(np.stack([pad[:, i:i + X.shape[1]] for i in range(7)]), axis=0)
        return np.maximum(r, usual)

    def no_change(self) -> np.ndarray:
        """-log10 P(next value equals this one). [run, t]"""
        n, T = self.X.shape
        hit = self.same[self.near].sum(1)
        return -np.log10((hit + 1) / (self.near.shape[1] + 2)).reshape(n, T - 1)

    def no_drop(self) -> np.ndarray:
        """-log10 P(next value is not smaller). [run, t]"""
        n, T = self.X.shape
        up = (self.step[self.near] >= -1e-12).sum(1)
        return -np.log10((up + 1) / (self.near.shape[1] + 2)).reshape(n, T - 1)

    def path(self, run: int, curves: np.ndarray, lo: int, hi: int) -> np.ndarray:
        """log10 likelihood of values lo..hi of candidate curves that replace ``run``."""
        U = np.arcsin(np.sqrt(curves / SIZE))
        total = np.zeros(len(curves))
        for t in range(max(lo, 1), min(hi, curves.shape[1] - 1) + 1):
            state = np.stack([U[:, t - 1], U[:, max(t - 2, 0)]], axis=1)
            near = self._neighbours(state, np.full(len(curves), run), np.full(len(curves), t == 1))
            ahead = SIZE * np.sin(np.clip(state[:, :1] + self.step[near], 0, np.pi / 2)) ** 2
            w = 3 + 0.05 * np.minimum(curves[:, t], SIZE - curves[:, t])[:, None]
            total += np.log10(((np.abs(ahead - curves[:, t, None]) <= w).sum(1) + 0.5) / (near.shape[1] + 1))
        return total

    def swap_gain(self, runs: np.ndarray, at: np.ndarray) -> np.ndarray:
        """log10 likelihood ratio of evaluations ``at`` and ``at + 1`` exchanged against as recorded."""
        n, T = len(runs), self.X.shape[1]
        plain = self.X[runs].astype(float)
        flip = plain.copy()
        q = np.arange(n)
        flip[q, at], flip[q, at + 1] = plain[q, at + 1], plain[q, at]
        gain = np.zeros(n)
        for sign, Y in ((1, flip), (-1, plain)):
            U = np.arcsin(np.sqrt(Y / SIZE)).astype(np.float32)
            for k in range(4):
                t = at + k
                ok = np.flatnonzero((t >= 1) & (t < T))
                for s in range(0, len(ok), 512):
                    j = ok[s:s + 512]
                    tt = t[j]
                    state = np.stack([U[j, tt - 1], U[j, np.maximum(tt - 2, 0)]], axis=1)
                    near = self._neighbours(state, runs[j], tt == 1)
                    ahead = SIZE * np.sin(np.clip(state[:, :1] + self.step[near], 0, np.pi / 2)) ** 2
                    y = Y[j, tt]
                    w = 3 + 0.05 * np.minimum(y, SIZE - y)[:, None]
                    p = ((np.abs(ahead - y[:, None]) <= w).sum(1) + 0.5) / (near.shape[1] + 1)
                    gain[j] += sign * np.log10(p)
        return gain


def copy_evidence(X, cost, lag=0, miss=3.0, most_missing=3, floor=5.0, runs=None):
    """Pairs of curves that stay close to each other at (almost) every evaluation.

    X: [curve, t] counts; cost: closeness() of the same curves. Curve i is compared with curve j
    ``lag`` evaluations earlier. Returns (i, j, evidence, tolerance, evaluations outside it).
    """
    n, T = X.shape[0], X.shape[1] - lag
    X, cost, out = X.astype(np.int16), cost.astype(np.float32), []
    for i in range(n):
        D = np.abs(X[i, lag:] - X[:, :T])
        far = (D > TOL[-1]).sum(1) <= most_missing
        far[:i + 1 if lag == 0 else 0] = False
        far[i] = False
        js = np.flatnonzero(far)
        if not len(js):
            continue
        ev, tol, outside = np.full(len(js), -9.0), np.zeros(len(js), int), np.zeros(len(js), int)
        for d, width in enumerate(TOL):
            ok = D[js] <= width
            out_of = T - ok.sum(1)
            e = np.minimum((cost[d, i, lag:] * ok).sum(1), (cost[d, js, :T] * ok).sum(1)) - miss * out_of
            better = (e > ev) & (out_of <= most_missing)
            ev, tol, outside = np.where(better, e, ev), np.where(better, width, tol), np.where(better, out_of, outside)
        ev = ev - np.log10(len(TOL))
        # test against train of one run is always kept
        for m in np.flatnonzero((ev > floor) | ((js - i) % (runs or n + n) == 0)):
            out.append((i, int(js[m]), float(ev[m]), int(tol[m]), int(outside[m])))
    return out


def shared_stretch(X: dict, cost: dict, kinds=("test", "train"), widths=(0, 1, 2, 3)):
    """Best stretch of evaluations in which two runs agree in the curves ``kinds``, for all pairs of runs.

    Within a stretch every held-out value and every training value of the two runs differs by at most
    ``width``. Each evaluation counts with its evidence: nothing for saturated values that any two runs
    share, much for values that keep changing. Returns score, first and last evaluation, width: [i, j].
    """
    n, T = X["test"].shape
    best = np.zeros((n, n), np.float32)
    where = np.zeros((3, n, n), np.int8)
    for width in widths:
        d = TOL.index(width)
        run, first = np.zeros((n, n), np.float32), np.zeros((n, n), np.int8)
        for t in range(T):
            ok = np.ones((n, n), bool)
            gain = np.zeros((n, n), np.float32)
            for k in kinds:
                x, c = X[k][:, t].astype(np.int32), cost[k][d, :, t].astype(np.float32)
                ok &= np.abs(x[:, None] - x[None]) <= width
                gain += np.minimum(c[:, None], c[None])
            first = np.where(ok & (run > 0), first, t).astype(np.int8)
            run = np.where(ok, run + gain, 0)
            up = run > best
            best = np.where(up, run, best)
            for a, v in zip(where, (first, t, width)):
                a[up] = (v if np.isscalar(v) else v[up])
    return np.triu(best, 1) - np.log10(len(widths)), where


def tail_expectation(score: np.ndarray, lo: int = 10, hi: int = 1000) -> np.ndarray:
    """Expected number of unrelated pairs that score as high, extrapolated from the bundle's own pairs.

    The upper tail is taken as exponential between the ``lo``-th and the ``hi``-th best pair, so a few
    planted copies cannot shape it; the decay is never assumed faster than a factor 10 per unit.
    """
    s = np.sort(score)[::-1]
    if len(s) < hi:
        lo, hi = max(3, len(s) // 100), max(10, len(s) // 5)
    a, b = s[lo - 1], s[hi - 1]
    rate = min(np.log10(hi / lo) / max(a - b, 1e-6), 1.0)
    return lo * 10.0 ** (-rate * (score - a))
