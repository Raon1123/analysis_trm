"""Derived curves: a run that is a simple function of one or two other runs.

For every run the closest mean, affine image, linear combination, maximum or minimum of other runs is
found by least squares over both probes together (whole curve, or its beginning or end). A fit counts by
the evidence of ``bundle_kernel``: how rarely a genuine run would pass that close to the predicted values.
From this the number of combinations tried and the fitted parameters are paid for, so with 309 runs and
about 10^7 pairs per bundle a fit must hold at many informative evaluations before it is reported.
"""

from __future__ import annotations

import numpy as np

from .bundle_kernel import TOL

SIZE = 512
ERROR, WARNING = 6.0, 4.0
SPANS = ((0, 25), (0, 12), (0, 16), (0, 20), (13, 25), (9, 25), (5, 25))


def _evidence(c, f, cost, speaks):
    """Best evidence over tolerances for prediction ``f`` of the counts ``c``; at most two misses.

    ``speaks``: evaluations at which the sources differ. Where they agree any mean of them fits.
    """
    best = (-99.0, 0, 0)
    d = np.abs(c - f)
    for i, tol in enumerate(TOL[:5]):
        ok = d <= tol + 0.501
        out = int((~ok).sum())
        if out <= 2:
            best = max(best, (float(cost[i][ok & speaks].sum()) - 3 * out - np.log10(5), tol, out))
    return best


class _Pairs:
    """Residual sums of squares of one curve on all pairs of others, from Gram matrices."""

    def __init__(self, Y):
        self.a, self.b = np.triu_indices(len(Y), 1)
        Z = Y - Y.mean(1, keepdims=True)
        self.G, self.C = Y @ Y.T, Z @ Z.T
        d, c = np.diag(self.G), np.diag(self.C)
        self.half = 0.25 * (d[self.a] + d[self.b] + 2 * self.G[self.a, self.b])
        self.ca, self.cb, self.cab = c[self.a], c[self.b], self.C[self.a, self.b]
        det = self.ca * self.cb - self.cab ** 2
        self.ok = det > 1e-3 * self.ca * self.cb + 1
        self.det = np.where(self.ok, det, 1)

    def mean(self, i):
        g = self.G[i]
        return self.G[i, i] + self.half - g[self.a] - g[self.b]

    def linear(self, i):
        g = self.C[i]
        x, y = g[self.a], g[self.b]
        r = self.C[i, i] - (x * x * self.cb + y * y * self.ca - 2 * x * y * self.cab) / self.det
        return np.where(self.ok, r, np.inf)

    def smallest(self, r, i, limit=np.inf, k=4):
        """The k best pairs without run i whose residual is below ``limit``."""
        q = np.flatnonzero((r < limit) & (self.a != i) & (self.b != i))
        if len(q) > k:
            q = q[np.argpartition(r[q], k)[:k]]
        return [(int(self.a[x]), int(self.b[x])) for x in q]


def find_derived(X, cost, cells):
    """X: {kind: [run, t]} counts, cost: {kind: [tolerance, run, t]}, cells: label per run.

    Returns a list of (evidence, run, sources, description), best fit per run.
    """
    n, T = X["test"].shape
    both = np.concatenate([X["test"], X["train"]], axis=1).astype(np.float64)
    price = np.concatenate([cost["test"], cost["train"]], axis=2)
    pairs, single = np.log10(n ** 2 / 2) + np.log10(n), 2 * np.log10(n)
    best: dict[int, tuple] = {}

    def offer(i, src, fit, what, paid, cols):
        part = both[np.asarray(src)][:, cols]
        speaks = np.ptp(part, axis=0) >= 3 if len(part) > 1 else np.ones(part.shape[1], bool)
        ev, tol, out = _evidence(both[i, cols], np.clip(fit, 0, SIZE), price[:, i, cols], speaks)
        ev -= paid
        if ev > best.get(i, (0.0,))[0]:
            at = both[i, cols]
            best[i] = (ev, [int(s) for s in src], what, {
                "within_permutations": tol, "outside": out, "values": len(at),
                "largest_deviation": round(float(np.abs(at - np.clip(fit, 0, SIZE)).max()), 2)})

    looks = [(a, b, "both probes") for a, b in SPANS] + [(0, T, "held-out only"), (0, T, "training only")]
    for a, b, probe in looks:
        cols = {"both probes": np.r_[a:b, T + a:T + b], "held-out only": np.arange(T), "training only": np.arange(T, 2 * T)}[probe]
        Y = both[:, cols]
        plain = (a, b) == (0, T) and probe == "both probes"
        extra = 0.0 if plain else np.log10(len(looks))
        span = "" if plain else f" ({probe}, evaluations {a} to {b - 1})"
        worth = price[0][:, cols].sum(1) - extra
        P = _Pairs(Y)
        C, limit = P.C, 12.0 * len(cols)  # rms below 3.5: farther fits cannot be within the tolerances
        for i in np.flatnonzero(worth > pairs + WARNING):
            for p, q in P.smallest(P.mean(i), i, limit):
                offer(i, (p, q), (Y[p] + Y[q]) / 2, "mean of two runs" + span, pairs + extra, cols)
            if worth[i] > pairs + WARNING + 4 and b - a >= 16:
                for p, q in P.smallest(P.linear(i), i, limit):
                    A = np.stack([Y[p], Y[q], np.ones(len(cols))], axis=1)
                    w = np.linalg.lstsq(A, Y[i], rcond=None)[0]
                    if max(abs(w[0]), abs(w[1])) < 5:
                        offer(i, (p, q), A @ w, f"{w[0]:.3f} x one run + {w[1]:.3f} x another + {w[2]:.1f}" + span,
                              pairs + extra + 4, cols)
        for i in np.flatnonzero(worth > single + WARNING):
            d = np.diag(C)
            r = np.where(d > 1, C[i, i] - C[i] ** 2 / np.maximum(d, 1), np.inf)
            r[i] = np.inf
            for p in np.argpartition(r, 3)[:3]:
                w = C[i, p] / max(d[p], 1)
                if 0.1 < w < 10:
                    offer(i, (p,), w * Y[p] + Y[i].mean() - w * Y[p].mean(), f"{w:.3f} x another run"
                          f" {Y[i].mean() - w * Y[p].mean():+.1f}" + span, single + extra + 3, cols)
            if a or b < T or probe == "training only":
                continue
            for word, side in (("maximum", 1), ("minimum", -1)):
                D = side * (Y[i] - Y)  # >= 0 where the source does not exceed the envelope
                can = np.flatnonzero((D >= -1).all(1))
                can = can[can != i][:60]
                hit = np.abs(D[can]) <= 1
                for x in range(len(can)):
                    for y in np.flatnonzero((hit[x] | hit[x + 1:]).mean(1) > 0.95) + x + 1:
                        f = np.maximum(Y[can[x]], Y[can[y]]) if side > 0 else np.minimum(Y[can[x]], Y[can[y]])
                        offer(i, (can[x], can[y]), f, f"{word} of two runs", pairs, cols)
    cells = np.asarray(cells)
    for lab in sorted(set(cells.tolist())):
        idx = np.flatnonzero(cells == lab)
        if len(idx) < 4:
            continue  # with three runs the mean of the others is a mean of two
        for i in idx:
            o = idx[idx != i]
            for word, fn in (("mean", np.mean), ("median", np.median), ("maximum", np.max), ("minimum", np.min)):
                offer(int(i), o, fn(both[o], axis=0), f"{word} of the other runs of its cell", np.log10(4 * n), slice(None))
    return sorted(((v[0], i, *v[1:]) for i, v in best.items() if v[0] > WARNING), reverse=True)


def find_derived_fine(C):
    """The same for values on a very fine grid (Sudoku counts). C: [run, t].

    There a genuine run is hundreds of puzzles away from any combination, a derived one less than a few.
    Returns (rms, next rms among other runs, run, sources, description).
    """
    n, T = C.shape
    out = []
    for name in ("mean", "linear"):
        for a, b in ((0, T), (0, 6), (T - 6, T)) if name == "mean" else ((0, T),):
            Y = C[:, a:b].astype(float)
            P = _Pairs(Y)
            rows = []
            for i in range(n):
                fits = []
                for p, q in P.smallest(P.mean(i) if name == "mean" else P.linear(i), i, k=3):
                    if name == "mean":
                        f, word = (Y[p] + Y[q]) / 2, "mean of two runs"
                    else:
                        A = np.stack([Y[p], Y[q], np.ones(b - a)], axis=1)
                        w = np.linalg.lstsq(A, Y[i], rcond=None)[0]
                        f, word = A @ w, f"{w[0]:.3f} x one run + {w[1]:.3f} x another + {w[2]:.0f}"
                    fits.append((float(np.sqrt(((Y[i] - f) ** 2).mean())), i, (p, q), word))
                rows.append(min(fits))
            rows.sort()
            for k in range(min(4, n - 5)):  # derived runs stand alone far below the genuine ones
                if rows[k][0] < rows[k + 1][0] / 15 and rows[k][0] < 60 and rows[k + 1][0] > 30:
                    for r in rows[: k + 1]:
                        out.append((r[0], rows[k + 1][0], r[1], r[2], r[3] + ("" if (a, b) == (0, T) else
                                                                             f" over evaluations {a} to {b - 1}")))
    seen, res = set(), []
    for r in sorted(out):
        if r[2] not in seen:
            seen.add(r[2])
            res.append(r)
    return res
