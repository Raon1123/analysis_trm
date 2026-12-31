"""Shared content between runs: is one pair of curve stretches an isolated outlier?

Each channel is judged alone: held-out exactness, training exactness, Sudoku accuracy. For every pair
of runs, every contiguous stretch of a given length and every shift of up to three evaluations, the
distance is the rms difference over the informative evaluations: both curves off the floor and off the
ceiling, in a stretch where both really move. The closest stretch gives one number per pair of runs.
A copy is a pair several times closer than the next one, and closer than the lower tail of all pairs
of the same bundle (a power law, fitted to its 10th to 1000th value) allows.
"""

from __future__ import annotations

import numpy as np

LAGS = range(-3, 4)
GAP = 2.5  # the copy must be this many times closer than the next pair
MOST = 6  # up to this many copies are looked for at once


def closest_stretches(X, widths, lo, hi, least_move, grain, need=2):
    """{width: (smallest distance, start in i, shift, informative evaluations)} for every pair i < j. X: [run, evaluation].

    Informative: strictly between ``lo`` and ``hi`` in at least one of the two runs. A stretch counts if
    each run has ``need`` informative values that span ``least_move``. The distance is the rms
    difference over the informative evaluations, with ``grain`` as the resolution.
    """
    n, T = X.shape
    X = X.astype(np.float32)
    mid = (X > lo) & (X < hi)
    top, low = np.where(mid, X, -np.inf), np.where(mid, X, np.inf)
    out, able = {}, {}
    for w in widths:
        out[w] = [np.full((n, n), np.inf, np.float32), np.zeros((n, n), np.int8), np.zeros((n, n), np.int8), np.zeros((n, n), np.int8)]
        view = lambda a, w=w: np.lib.stride_tricks.sliding_window_view(a, w, axis=1)  # noqa: E731
        with np.errstate(invalid="ignore"):
            able[w] = (view(mid).sum(2) >= need) & (view(top).max(2) - view(low).min(2) >= least_move)
    zero = np.zeros((n, n, 1), np.float32)
    for lag in LAGS:
        a0, b0, L = max(lag, 0), max(-lag, 0), T - abs(lag)
        info = mid[:, None, a0:a0 + L] | mid[None, :, b0:b0 + L]
        d2 = np.where(info, (X[:, None, a0:a0 + L] - X[None, :, b0:b0 + L]) ** 2, 0)
        ci = np.concatenate([zero, np.cumsum(info, axis=2, dtype=np.float32)], axis=2)
        cd = np.concatenate([zero, np.cumsum(d2, axis=2, dtype=np.float64)], axis=2)
        for w in widths:
            if L < w:
                continue
            m = L - w + 1
            ok = able[w][:, None, a0:a0 + m] & able[w][None, :, b0:b0 + m]
            k = np.maximum(ci[:, :, w:] - ci[:, :, :-w], 1)
            rel = np.where(ok, np.sqrt(np.maximum(cd[:, :, w:] - cd[:, :, :-w], 0) / k + grain ** 2), np.inf)
            s = rel.argmin(axis=2)
            v = np.take_along_axis(rel, s[:, :, None], axis=2)[:, :, 0]
            best, start, shift, count = out[w]
            up = v < best
            count[up] = np.take_along_axis(k, s[:, :, None], axis=2)[:, :, 0][up]
            best[up], start[up], shift[up] = v[up], (s + a0)[up], lag
    return out


def verdict(gap: float, expected: float, resolved: bool, fine: bool = False) -> str | None:
    """error, warning or None from the gap to the next pair and the log10 expected number of such pairs."""
    if not resolved:  # only two values to compare, or the next pairs are as close as the grid allows
        return "warning" if gap >= 3 and expected <= -3 else None
    if (gap >= 3 and expected <= -3) or (fine and gap >= 8 and expected <= -1.5):
        return "error"
    return "warning" if gap >= 2.5 and expected <= -2 else None


def isolated_pairs(best, count):
    """Pairs that stand alone below the tail: (i, j, distance, next distance, log10 expected number).

    The number of pairs within a distance grows at most like its k-th power, k = informative evaluations.
    """
    iu = np.triu_indices(len(best), 1)
    v = best[iu]
    order = np.argsort(v)
    order = order[: int(np.isfinite(v).sum())]
    z = np.log10(v[order])
    if len(z) < 200:
        return []
    lo, hi = 10, min(1000, len(z) // 5)
    rate = np.minimum(np.log10(hi / lo) / max(z[hi - 1] - z[lo - 1], 1e-6), count[iu][order])
    expected = np.log10(lo) + rate * (z - z[lo - 1])
    jumps = np.diff(z[: MOST + 1])
    m = int(np.argmax(jumps)) + 1
    if jumps[m - 1] < np.log10(GAP):
        return []
    return [(int(iu[0][q]), int(iu[1][q]), float(v[q]), float(10 ** z[m]), float(expected[r]))
            for r, q in enumerate(order[:m])]


def find_shared(X, widths, lo, hi, least_move, grain):
    """Best evidence per pair over all stretch lengths: {(i, j): dict}."""
    out: dict = {}
    for w, (best, start, shift, count) in closest_stretches(X, widths, lo, hi, least_move, grain).items():
        for i, j, d, nxt, e in isolated_pairs(best, count):
            old = out.get((i, j))
            if old is None or e < old["log10_expected_by_chance"]:
                out[(i, j)] = {"log10_expected_by_chance": round(e, 1), "evaluations": w, "first_evaluation":
                               int(start[i, j]), "shift": int(shift[i, j]), "distance": round(d, 4),
                               "next_closest_pair": round(nxt, 4), "verdict": verdict(nxt / d, e, nxt >= 5 * grain and count[i, j] >= 3, hi > 1000)}
    return {p: ev for p, ev in out.items() if ev["verdict"]}
