"""Curve forensics: copied, shifted, reversed, reordered, filled or accumulated curves.

Everything is judged with the transition model of ``bundle_kernel``, learned from the bundle itself.
The thresholds are log10 units above what the number of comparisons explains: with 309 runs there are
about 10^4.7 pairs, so an evidence of 7.5 is expected by chance once in some 500 bundles.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from .bundle_design import EVAL_SET
from .bundle_kernel import TOL, Kernel, copy_evidence, shared_stretch, tail_expectation
from .bundle_derived import ERROR as FIT_ERROR, find_derived
from .bundle_groups import Channel, check_groups, check_single_runs, curve_state
from .bundle_logs import TEST, where_of
from .bundle_shared import find_shared

KINDS = ("test", "train")
COPY_ERROR, COPY_WARNING = 7.5, 5.5


def check_curves(rows: list[dict], add) -> None:
    good = [r for r in rows if not (np.isnan(r["_test"]).any() or np.isnan(r["_train"]).any())
            and min(r["_test"].min(), r["_train"].min()) >= 0 and max(r["_test"].max(), r["_train"].max()) <= 1]
    if len(good) < 20:
        return
    X = {k: np.stack([np.round(r["_" + k] * EVAL_SET) for r in good]).astype(np.int32) for k in KINDS}
    model = {k: Kernel(X[k]) for k in KINDS}
    masks = _group_battery(good, X, add)
    _swapped_groups(good, X, model, masks, add)
    _derived(good, X, model, add)
    shared, maybe = _shared_content(good, X, model, add)
    _one_channel(good, X, shared, maybe, add)
    known = _copies(good, X, model, add, shared) | shared
    for pair, args in maybe.items():
        if pair not in known:
            known.add(pair)
            add(*args)
    _disguised(good, X, known, add)
    _accumulated(good, X, model, add)
    _filled(good, X, model, add)
    _reordered(good, X, model, add)


def _group_battery(good, X, add):
    """Logging transforms, tested on arm x k, arm and arm bundle."""
    masks: dict = {}
    for i, r in enumerate(good):
        for level, name in (("arm x k", f"{r['_label']} k={r['k']}"), ("arm", r["_label"]), ("bundle", r["bundle"])):
            masks.setdefault(name, (level, np.zeros(len(good), bool)))[1][i] = True
    arm = np.array([r["_label"] for r in good])
    masks = {n: (level, g, np.isin(arm, arm[g]) & ~g if level == "arm x k" else np.zeros(len(good), bool))
             for n, (level, g) in masks.items()}
    twin = {"R2:TRM": "REF:TRM", "R2:g7": "REF:g7", "R4:singlez": "REF:singlez"}  # the same model and halt
    for a, b in [*twin.items(), *((b, a) for a, b in twin.items())]:
        if a in masks and b in masks:
            masks[a] = (*masks[a][:2], masks[b][1])
    channels = [Channel(k, X[k].astype(int), 3, 505, 512, curve_state(X[k]),
                        arm=np.array([r["_label"] for r in good])) for k in KINDS]
    check_groups(channels, masks, "logs/", add)
    check_single_runs(channels, good, lambda i, kind: where_of(good[i], f"{kind}_*"), add)
    return masks


def _swapped_groups(good, X, model, masks, add):
    """Two neighbouring evaluations exchanged in all runs of a group: likelihood ratios add up."""
    n, T = X["test"].shape
    size = np.zeros((n, T - 1))
    for k in KINDS:
        size = np.maximum(size, np.abs(np.diff(X[k].astype(int), axis=1)))
    runs, at = np.nonzero(size >= 8)
    gain = np.zeros((n, T - 1))
    gain[runs, at] = np.clip(sum(model[k].swap_gain(runs, at) for k in KINDS), -4, 4)
    t = np.arange(T - 1)
    places = {f"{s} and {s + 1}": t == s for s in t} | {"all pairs from 0": t % 2 == 0, "all pairs from 1": t % 2 == 1}
    price, best = np.log10(len(places) * len(masks)), {}
    for name, (level, g, _) in masks.items():
        for word, p in places.items():
            part = gain[g][:, p]
            total = float(part.sum()) - price
            if total > best.get(word, (3.0,))[0] and (part != 0).any(1).sum() >= 3:
                best[word] = (total, name, level, int((part > 0).sum()), int((part != 0).sum()))
    for word, (total, name, level, better, of) in best.items():
        if better >= 0.7 * of:
            add("group_transform", "error" if (total > 10 and better >= 0.8 * of) or total > 15 else "warning",
                {"file": "logs/", "arm": name, "level": level, "field": "test_* and train_*"},
                "two neighbouring evaluations exchanged in the whole group",
                {"evaluations": word, "log10_likelihood_ratio": round(total, 1), "more_plausible_exchanged": better, "of": of})


def _derived(good, X, model, add):
    """Runs that are a function of other runs."""
    fits = find_derived(X, {k: model[k].closeness() for k in KINDS}, [f"{r['_label']} k={r['k']}" for r in good])
    many = len(fits) > 6  # smooth curves of one family are means of each other by nature
    for ev, i, src, what, detail in fits:
        add("derived_curve", "error" if ev > FIT_ERROR and not (many and "training only" in what) else "warning", where_of(good[i], "test_* and train_*"),
            f"this run is a function of other runs: {what}",
            {"sources": [good[s]["run_name"] for s in src[:6]], "log10_evidence": round(ev, 1), **detail})


def _one_channel(good, X, shared, maybe, add):
    """Shared stretches of one curve alone; adds the pairs it reports to ``shared``."""
    for kind in KINDS:
        for (i, j), ev in sorted(find_shared(X[kind], (4, 6, 9, 14, 25), 3, 505, 20, 0.5).items(),
                                 key=lambda x: x[1]["log10_expected_by_chance"]):
            if (i, j) in shared:
                continue
            args = ("copied_curve", ev.pop("verdict"), {**where_of(good[i], f"{kind}_*"), "other_run": good[j]["run_name"]},
                    f"two runs share a stretch of the {'held-out' if kind == 'test' else 'training'} curve, "
                    "several times closer than any other pair", ev)
            if args[1] == "error":
                shared.add((i, j))
                add(*args)
            else:
                maybe.setdefault((i, j), args)


def _shared_content(good, X, model, add):
    """Runs that share a stretch of both curves: a whole copy, or a run continued from another run.

    Two direct measures, each judged against all other pairs of the same bundle. (1) The stretch in
    which held-out and training values both agree (exactly, or within 1, 2 or 3 permutations), where
    an evaluation counts by how rarely unrelated runs in the same state agree there: nothing on a
    512/512 plateau, about one unit for a value that keeps changing. (2) For runs with a climb, the
    distance between the two whole curves. A pair is reported when the bundle's own pairs make fewer
    than 1 in 1000 such pairs expected.
    """
    n = len(good)
    iu = np.triu_indices(n, 1)
    cost = {k: model[k].closeness(smooth_discount=False) for k in KINDS}
    strict = {k: model[k].closeness() for k in KINDS}
    found: dict = {}  # pair -> (log10 expected number, severity, message, evidence)

    def note(i, j, expected, hard, message, evidence):
        old = found.get((i, j))
        if old is None or (hard, -expected) > (old[1], -old[0]):
            found[(i, j)] = (expected, hard, message, {"log10_expected_by_chance": round(float(expected), 1), **evidence})

    for kinds in (KINDS, ("test",)):
        score, (first, last, width) = shared_stretch(X, cost, kinds)
        beyond = shared_stretch(X, strict, kinds)[0]  # the same, but a smooth climb counts as one coincidence
        e = np.full((n, n), 9.0)
        e[iu] = np.log10(tail_expectation(score[iu]))
        high, high_strict = (np.sort(v[iu])[::-1] for v in (score, beyond))
        for i, j in zip(*np.nonzero((e < -2) & (score > 7))):
            above = score[i, j] - high[high < score[i, j]][0] if len(kinds) == 2 else 0.0
            above_strict = beyond[i, j] - high_strict[high_strict < beyond[i, j]][0]
            alone = above >= 3 and above_strict >= 1 and beyond[i, j] > 5.5  # clear of every other pair, both ways
            whole = X["test"][i][(X["test"][i] > 2) & (X["test"][i] < 500)]
            alone &= last[i, j] - first[i, j] == X["test"].shape[1] - 1 and len(set(whole.tolist())) >= 8
            a, b = int(first[i, j]), int(last[i, j])
            part = X["test"][i, a:b + 1]
            low = part[(part > 2) & (part < 500)]
            note(int(i), int(j), e[i, j], bool(e[i, j] < -3 and score[i, j] > 8 and (alone or beyond[i, j] > (6.5 if len(kinds) == 2 else 8.5))),
                 "two runs share " + ("both curves" if len(kinds) == 2 else "the held-out curve")
                 + (" at every evaluation" if b - a == X["test"].shape[1] - 1 else f" from evaluation {a} to {b}")
                 + ": copied, or continued from the wrong run",
                 {"within_permutations": int(width[i, j]), "evaluations": b - a + 1,
                  "different_unsaturated_heldout_values": len(set(low.tolist())), "heldout_of_first": part.tolist(),
                  "heldout_of_second": X["test"][j, a:b + 1].tolist(), "evidence": round(float(score[i, j]), 1),
                  "evidence_without_smooth_parts": round(float(beyond[i, j]), 1)})
    both = np.concatenate([X["test"], X["train"]], axis=1).astype(np.float32)
    rms = np.sqrt(np.stack([(np.minimum(np.abs(both - v), 40) ** 2).mean(1) for v in both]))
    worst = np.stack([np.abs(both - v).max(1) for v in both])
    mid = ((X["test"] > 26) & (X["test"] < 486)).sum(1)
    mid = np.minimum(mid[:, None], mid[None])[iu]
    reach = np.ptp(X["test"], axis=1)
    reach = np.minimum(reach[:, None], reach[None])[iu]
    # Curves with more unsolved, unsaturated evaluations, or a full climb, are compared among themselves.
    views = [(rms[iu], (mid >= k) & (reach >= 100), 0.3, 2.2) for k in (2, 6, 12)]
    views += [(worst[iu], (mid >= k) & (reach >= 300), 0.5, 6.5) for k in (1, 3)]
    for value, use, grain, near in views:
        if use.sum() < 1000:
            continue
        gap = value[use]
        close = -np.log10(gap + grain)
        s = np.sort(close)[::-1]
        lo, hi = 10, min(1000, len(s) // 4)
        rate = np.log10(hi / lo) / max(s[lo - 1] - s[hi - 1], 1e-6)
        e = np.log10(lo) - rate * (close - s[lo - 1]) + np.log10(len(views))
        for q in np.flatnonzero((e < -2) & (gap < near)):
            others = gap[gap > gap[q]]
            alone = len(others) > 0 and float(others.min()) + grain >= 2.5 * (float(gap[q]) + grain)
            i, j = int(iu[0][use][q]), int(iu[1][use][q])
            note(i, j, e[q], bool(e[q] < -3 and alone), "two runs climb along the same path within a few permutations, far closer "
                 "than any unrelated pair: one is a copy with noise",
                 {"rms_difference": round(float(rms[i, j]), 2), "largest_difference": int(worst[i, j]),
                  "tenth_closest_pair": round(float(10 ** -s[lo - 1] - grain), 2)})
    hard, soft = set(), {}
    for (i, j), (_, severe, message, evidence) in sorted(found.items(), key=lambda x: x[1][0]):
        where = {**where_of(good[i], "test_*/train_*"), "other_run": good[j]["run_name"]}
        if severe:
            hard.add((i, j))
            add("copied_curve", "error", where, message, evidence)
        else:
            soft[(i, j)] = ("copied_curve", "warning", where, message, evidence)
    return hard, soft


def _copies(good, X, model, add, known) -> set:
    """Two runs, or two curves, that stay within a few permutations of each other all the way."""
    cost = {k: model[k].closeness() for k in KINDS}
    both = np.concatenate([X["test"], X["train"]])
    cost_all = np.concatenate([cost["test"], cost["train"]], axis=1)
    n, pairs = len(good), defaultdict(dict)
    for lag in range(0, 4):
        for i, j, ev, tol, out in copy_evidence(both, cost_all, lag, floor=1.5, runs=n):
            ki, kj = i // n, j // n
            if i % n == j % n and lag:
                continue  # a curve resembles its own past
            if i % n == j % n:
                own = cost["test"][TOL.index(TOL[-1]), i % n]
                near = np.abs(both[i] - both[j]) <= TOL[-1]
                ev = float(own[near].sum()) - 3.0 * int((~near).sum())  # is the *test* curve unlike test curves?
            key = (i % n, j % n, lag, "same" if ki == kj else "cross")
            pairs[key][f"{KINDS[ki]}_* ~ {KINDS[kj]}_*"] = (ev, tol, out)
    best: dict = {}
    for (i, j, lag, how), v in pairs.items():
        total = sum(e for e, *_ in v.values()) if how == "same" else max(e for e, *_ in v.values())
        extra = 1.0 if lag or how == "cross" else 0.0  # more ways to look, more chance
        if (min(i, j), max(i, j)) in known:
            continue
        if total - extra > best.get((min(i, j), max(i, j)), (COPY_WARNING,))[0]:
            best[(min(i, j), max(i, j))] = (total - extra, i, j, lag, v)
    for score, i, j, lag, v in sorted(best.values(), key=lambda x: -x[0]):
        ev = {"curves": {k: {"evidence": round(e, 1), "within_permutations": t, "evaluations_outside": o}
                         for k, (e, t, o) in v.items()}, "log10_evidence": round(score, 1), "shift": lag}
        if i == j:
            add("curve_shape", "error" if score > COPY_ERROR + 2 else "warning", where_of(good[i], "test_*"),
                "held-out exactness follows training exactness all the way: evaluated on training permutations?", ev)
        else:
            # Training curves are smooth and alike: on their own they are never decisive.
            alone = all(k.startswith("train") and k.endswith("train_*") for k in v)
            add("copied_curve", "error" if score > COPY_ERROR and not alone else "warning",
                {**where_of(good[i], next(iter(v))), "other_run": good[j]["run_name"]},
                "two runs stay within a few permutations of each other at every evaluation"
                + (f", {lag} evaluations apart" if lag else "") + ": one is a copy, exact or with noise", ev)
    return {(i, j) for i, j in best}


def _rank(v):
    s = np.sort(v)
    return (np.searchsorted(s, v, "left") + np.searchsorted(s, v, "right")) / 2


def _disguised(good, X, known, add):
    """Copies hidden by an offset or a scale: the fluctuations around the local median still line up."""
    U, live = [], []
    for k in KINDS:
        pad = np.pad(X[k], ((0, 0), (2, 2)), mode="edge").astype(float)
        res = X[k] - np.median(np.stack([pad[:, i:i + X[k].shape[1]] for i in range(5)]), axis=0)
        rk = np.zeros(res.shape)
        for i, v in enumerate(res):
            r = _rank(v)
            rk[i] = np.where(v == 0, 0, r - (r[v == 0].mean() if (v == 0).any() else r.mean()))
        U.append(rk)
        live.append((res != 0).astype(float))
    for name, sel in (("held-out", [0]), ("held-out and training", [0, 1])):
        u, lv = (np.concatenate([a[i] for i in sel], axis=1) for a in (U, live))
        norm = np.sqrt((u ** 2).sum(1))
        c = u @ u.T / np.maximum(np.outer(norm, norm), 1e-9)
        m = np.minimum(lv.sum(1)[:, None], lv.sum(1)[None, :])
        z = np.arctanh(np.clip(c, -0.9999, 0.9999)) * np.sqrt(np.maximum(m - 3, 0))
        for i, j in zip(*np.nonzero(np.triu(z, 1) > 6.5)):
            if m[i, j] < 13 or (i, j) in known:
                continue
            known.add((i, j))
            add("copied_curve", "error" if z[i, j] > 7.3 else "warning",
                {**where_of(good[i], "test_*"), "other_run": good[j]["run_name"]},
                f"the {name} fluctuations of two runs line up: one looks like a disguised copy of the other",
                {"rank_correlation": round(float(c[i, j]), 3), "points": int(m[i, j]), "z": round(float(z[i, j]), 1)})


def _accumulated(good, X, model, add):
    """Curves that never go down where curves in the same state usually do."""
    for k in KINDS:
        # Arms differ in how quietly they sit at the ceiling, so only unsaturated values speak.
        live = (X[k][:, :-1] > 3) & (X[k][:, :-1] < 505)
        ev = np.where((np.diff(X[k]) >= 0).all(1), (model[k].no_drop() * live).sum(1), 0)
        for i in np.flatnonzero(ev > 5):
            add("curve_shape", "error" if ev[i] > 7 else "warning", where_of(good[i], f"{k}_*"),
                "curve never decreases although curves in the same range do: looks like a running maximum",
                {"log10_evidence": round(float(ev[i]), 1), "increases": int((np.diff(X[k][i]) > 0).sum())})


def _own_habit(v, start, length) -> float:
    """-log10 chance of ``length`` repeats, from how often this curve repeated before at the same level."""
    level = v[start]
    before = [t for t in range(start) if abs(int(v[t]) - int(level)) <= 10 and abs(int(v[t + 1]) - int(level)) <= 10]
    if len(before) < 6 or not 0 < level < EVAL_SET:
        return 0.0
    return -length * float(np.log10((sum(v[t] == v[t + 1] for t in before) + 1) / (len(before) + 2)))


def _filled(good, X, model, add):
    """Stretches in which test and train both repeat although such curves usually move."""
    same = (np.diff(X["test"]) == 0) & (np.diff(X["train"]) == 0)
    parts = np.stack([model[k].no_change() * ((X[k][:, :-1] > 3) & (X[k][:, :-1] < 505)) for k in KINDS])
    cost = parts.sum(0)
    for i in range(len(good)):
        run = best = 0.0
        end = length = n = 0
        for t, s in enumerate(same[i]):
            run, n = (run + cost[i, t], n + 1) if s else (0.0, 0)
            if run > best:
                best, end, length = run, t + 1, n
        own = _own_habit(X["test"][i], end - length, length) if length >= 3 and X["test"][i, end] < 505 else 0.0
        if length >= 3 and best > 6:
            # A single run can go quiet of its own accord, so this is an error only if both curves freeze
            # while neither is saturated. The group battery judges the same fault over several runs.
            hard = best > 10 and (parts[:, i, end - length:end].sum(1) > 4).all()
            add("curve_shape", "error" if hard else "warning", where_of(good[i], TEST[end]),
                "consecutive evaluations repeat both values: looks forward-filled",
                {"repeats": length + 1, "last_evaluation": end, "test": int(X["test"][i, end]) / EVAL_SET,
                 "train": int(X["train"][i, end]) / EVAL_SET, "log10_evidence": round(max(best, own), 1)})


def _reordered(good, X, model, add):
    """Likelihood of the recorded order against two neighbours exchanged, and against time reversed."""
    T = X["test"].shape[1]
    start = {k: (lambda v, k=k: np.log10(((np.abs(X[k][:, 0] - v) <= 25).sum() + 0.5) / (len(good) + 1))) for k in KINDS}
    found = []
    for i in range(len(good)):
        t, tr = X["test"][i], X["train"][i]
        for s in range(1, T - 1):
            if abs(int(t[s]) - int(t[s + 1])) < 12:
                continue
            flip = {k: X[k][i].copy() for k in KINDS}
            for v in flip.values():
                v[[s, s + 1]] = v[[s + 1, s]]
            if np.abs(np.diff(flip["test"])).sum() > np.abs(np.diff(t)).sum() - 20:
                continue
            gain = sum(float(np.subtract(*model[k].path(i, np.stack([flip[k], X[k][i]]), s, s + 3))) for k in KINDS)
            if gain > 5:
                found.append((gain, i, s))
        if t[:4].mean() > t[-4:].mean() + 50 or (tr[-1] == tr.min() and tr[0] > tr[-1] + 25):
            gain = sum(float(np.subtract(*model[k].path(i, np.stack([X[k][i][::-1], X[k][i]]), 1, T - 1)))
                       + start[k](X[k][i][-1]) - start[k](X[k][i][0]) for k in KINDS)
            if gain > 4:
                add("curve_shape", "error" if gain > 6 else "warning", where_of(good[i], "test_*/train_*"),
                    "the curves are far more plausible read backwards: evaluations look reversed",
                    {"log10_likelihood_ratio": round(gain, 1), "test_first_last": [int(t[0]), int(t[-1])],
                     "train_first_last": [int(tr[0]), int(tr[-1])], "unit": f"1/{EVAL_SET}"})
    for gain, i, s in found:
        add("curve_shape", "error" if gain > 8 else "warning", where_of(good[i], TEST[s]),
            "the curves are more plausible with two neighbouring evaluations exchanged: were they swapped?",
            {"log10_likelihood_ratio": round(gain, 1), "values": (X["test"][i, s - 1:s + 3] / EVAL_SET).tolist()})
