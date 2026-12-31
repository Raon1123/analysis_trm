"""Recompute every entry of claims.json from the logs by the registered rules."""

from __future__ import annotations

import hashlib
import math
import random
import re
from collections import defaultdict
from functools import lru_cache

import numpy as np

from .bundle_design import ARMS, CELLS, EVAL_STEPS, K_F, SUDOKU_STEPS
from .bundle_logs import THRESHOLD, num

TRAIN_OK = 0.95
SHUFFLES, SHUFFLE_SEED = 200000, 20261122
PAIRS = {"IN": ("trm", "noz"), "X": ("trm", "g7"), "GAP": ("g7", "noz")}
CELL_FIELDS = ("n", "reach", "endpoint", "first_reach_step", "median_first_reach", "mean_endpoint_test",
               "mean_endpoint_train")


# ----------------------------------------------------------------------- cells and totals
def median_step(steps: list) -> object:
    """Median with None beyond the budget; text when at least half are None."""
    n, hit = len(steps), sorted(s for s in steps if s is not None)
    if n == 0:
        return None
    if 2 * (n - len(hit)) >= n:
        return f"> {EVAL_STEPS[-1]}"
    m = (hit[n // 2] if n % 2 else (hit[n // 2 - 1] + hit[n // 2]) / 2)
    return int(m) if m == int(m) else m


def cell_stats(rows: list[dict], thr=THRESHOLD, strict=False) -> dict:
    T = np.array([r["_test"] for r in rows])
    R = np.array([r["_train"] for r in rows])
    hit = T > thr if strict else T >= thr
    first = [EVAL_STEPS[int(np.argmax(h))] if h.any() else None for h in hit]
    return {
        "n": len(rows), "reach": int(hit.any(1).sum()), "endpoint": int(hit[:, -1].sum()),
        "first_reach_step": {str(r["seed"]): f for r, f in zip(rows, first)},
        "median_first_reach": median_step(first),
        "mean_endpoint_test": math.fsum(T[:, -1]) / len(rows), "mean_endpoint_train": math.fsum(R[:, -1]) / len(rows),
    }


def recompute_counts(rows: list[dict]):
    by = defaultdict(list)
    for r in rows:
        if r["bundle"] != "REF":
            by[(r["_label"], r["k"])].append(r)
    cells = {a: {str(k): cell_stats(by[(a, str(k))]) for k in arm.ks if by.get((a, str(k)))}
             for a, arm in ARMS.items()}
    totals, ok56 = {}, {}
    for a in ARMS:
        kf = [r for k in K_F for r in by.get((a, str(k)), [])]
        c = [cells[a][str(k)] for k in K_F if str(k) in cells[a]]
        totals[a] = {f: sum(x[f] for x in c) for f in ("n", "reach", "endpoint")}
        totals[a]["train_ok_runs"] = int(sum(r["_train"].max() >= TRAIN_OK for r in kf))
    for a in ("R1:TRM", "R1:g7", "R2:TRM", "R2:g7"):
        rs = [r for k in (5, 6) for r in by.get((a, str(k)), [])]
        ok56[a] = sum(r["_train"].max() >= TRAIN_OK for r in rs) >= math.ceil(0.75 * len(rs))
    return by, cells, totals, ok56


# ----------------------------------------------------------------------- decision rules
def ni_token(d, lo, hi, ok_trm, ok_g7):
    if d <= lo:
        return "NI-PASS" + ("" if ok_trm and ok_g7 else "-TRAINFAIL")
    if d >= hi:
        return "TRM-SUP" + ("" if ok_g7 else "-TRAINFAIL")
    return "NI-INC"


def drop_token(prefix, ref, d, floor, drop, hold, hold_word, ok_arm):
    if ref < floor:
        return f"{prefix}-FLOOR"
    if d >= drop:
        return f"{prefix}-DROP" + ("" if ok_arm else "-TRAINFAIL")
    return f"{prefix}-{hold_word}" if d <= hold else f"{prefix}-INC"


def sched_token(ref, d, k3, ok_arm):
    if ref < 7:
        return "S-FLOOR"
    word = "S-DROP" if d >= 7 else "S-HOLD" if d <= 1 else "S-INC"
    return word + ("-TRAINFAIL" if k3 < 2 or (word == "S-DROP" and not ok_arm) else "")


def actv_token(looped, singlez, ok_looped, ok_singlez):
    d = looped - singlez
    if not 5 <= looped + singlez <= 13:
        return "ACTV-BOUND"
    if d >= 5:
        return "ACTV-LOOPED-HIGHER" + ("" if ok_singlez else "-TRAINFAIL")
    if d <= -5:
        return "ACTV-SINGLEZ-HIGHER" + ("" if ok_looped else "-TRAINFAIL")
    return "ACTV-NODIFF" if abs(d) <= 1 else "ACTV-INC"


def lr_token(default, d):
    return "L-CEIL" if default >= 5 else "L-RESCUE" if d >= 5 else "L-NORESCUE-CENSORED"


def reading(classes: dict[str, str]) -> tuple[str, frozenset]:
    """Class word and the set of smallest DROP cells, from the seven cell tokens."""
    v = list(classes.values())
    if any("FLOOR" in t for t in v):
        return "FLOOR", frozenset()
    if any("TRAINFAIL" in t for t in v):
        return "VOID", frozenset()
    if any(t.endswith("INC") for t in v):
        return "NOID-INC", frozenset()
    drop = [set(c) for c, t in classes.items() if t.endswith("DROP")]
    hold = [set(c) for c, t in classes.items() if t.endswith("HOLD")]
    if not drop:
        return "NODROP", frozenset()
    if any(a < b for a in drop for b in hold):
        return "NONMONO", frozenset()
    small = {frozenset(c) for c in drop if not any(o < c for o in drop)}
    if all(len(c) == 1 for c in small):
        word = "MAIN"
    elif not any(len(c) == 1 for c in small):
        word = "INT-ANY2" if small == {frozenset("HP"), frozenset("HS"), frozenset("PS")} else "INT"
    else:
        word = "MIX"
    return word, frozenset(small)


def reading_matches(token: str, prefix: str, word: str, small: frozenset) -> bool:
    """The text form of the cell list is not fixed by the schema, so compare its content."""
    if not isinstance(token, str) or not token.startswith(prefix + "-"):
        return False
    body = token[len(prefix) + 1:]
    if not small:
        return body == word
    if not body.startswith(word):
        return False
    rest = body[len(word):]
    if word == "INT" and rest.startswith("-ANY2"):
        return False
    cells = re.findall(r"[HPS]+", rest)
    got = {frozenset(c) for c in cells}
    if word == "INT-ANY2" and not got:
        return True
    return got == small and len(cells) == len(small)


def recompute_keys(cells, totals, ok56) -> dict:
    X = {a: t["reach"] for a, t in totals.items()}
    ok = {a: t["n"] > 0 and t["train_ok_runs"] >= math.ceil(0.75 * t["n"]) for a, t in totals.items()}
    keys = {}
    for name, b, lo, hi, lo56, hi56 in (("NI16", "R1", 3, 20, 0, 15), ("NI1", "R2", -1, 10, -2, 8)):
        t, g = f"{b}:TRM", f"{b}:g7"
        part = {a: sum(cells[a].get(str(k), {"reach": 0})["reach"] for k in (5, 6)) for a in (t, g)}
        for key, x, y, l, h in ((name, X[t], X[g], lo, hi), (f"{name}-K56", part[t], part[g], lo56, hi56),
                                (f"{name}-RET", totals[t]["endpoint"], totals[g]["endpoint"], lo, hi)):
            keys[key] = {"TRM": x, "g7": y, "D": x - y, "token": ni_token(x - y, l, h, ok[t], ok[g])}
            if key.endswith("K56"):
                keys[key]["_alt"] = ni_token(x - y, l, h, ok56[t], ok56[g])
    k3 = cells["R3:g7s"].get("3", {"reach": 0})["reach"]
    d = X["R2:g7"] - 2 * X["R3:g7s"]
    keys["SCHED"] = {"ref": X["R2:g7"], "arm": X["R3:g7s"], "D": d, "k3_reach": k3,
                     "token": sched_token(X["R2:g7"], d, k3, ok["R3:g7s"])}

    def weighted(key, ref, arm, w, prefix, floor, drop, hold, word):
        dd = X[ref] - w * X[arm]
        keys[key] = {"ref": X[ref], "arm": X[arm], "D": dd,
                     "token": drop_token(prefix, X[ref], dd, floor, drop, hold, word, ok[arm])}
    weighted("ZLEG", "R2:TRM", "R4:singlez", 2, "Z", 7, 7, 0, "NODROP")
    weighted("ZLEG16", "R1:TRM", "X5:singlez", 5, "Z16", 15, 15, 0, "NODROP")
    for c in CELLS:
        weighted(f"C16:{c}", "R1:g7", f"XF:{c}", 5, "C16", 15, 15, 2, "HOLD")
        weighted(f"C1:{c}", "R2:g7", "R4:singlez" if c == "HPS" else f"CU:{c}", 2, "C1", 8, 8, 0, "HOLD")
    lo, sz = X["XF:HPS"], X["X5:singlez"]
    keys["ACTV"] = {"looped": lo, "singlez": sz, "D": lo - sz,
                    "token": actv_token(lo, sz, ok["XF:HPS"], ok["X5:singlez"])}
    low, de = X["X7:singlez_lr"], X["R4:singlez"]
    keys["LR"] = {"lower_rate": low, "default": de, "D": low - de, "token": lr_token(de, low - de)}
    for p, c in (("RD16", "C16"), ("RD1", "C1")):
        keys[p] = {"_reading": reading({x: keys[f"{c}:{x}"]["token"] for x in CELLS})}
    return keys


# ----------------------------------------------------------------------- Sudoku test
def midranks(v) -> tuple:
    s = np.sort(np.asarray(v, float))
    return tuple(((np.searchsorted(s, v, "left") + np.searchsorted(s, v, "right") + 1) / 2).tolist())


@lru_cache(64)
def shuffle_p(problems: tuple) -> tuple:
    """Two-sided permutation p for (midranks, size of first) pairs, one random stream for all."""
    rng, out = random.Random(SHUFFLE_SEED), []
    for ranks, n1 in problems:
        r, mu = list(ranks), n1 * (len(ranks) + 1) / 2
        obs = abs(sum(r[:n1]) - mu) - 1e-9
        shuffle = rng.shuffle
        hits = 0
        for _ in range(SHUFFLES):
            shuffle(r)
            hits += abs(sum(r[:n1]) - mu) >= obs
        out.append((hits + 1) / (SHUFFLES + 1))
    return tuple(out)


def holm(p: dict) -> dict:
    out, run = {}, 0.0
    for i, (k, v) in enumerate(sorted(p.items(), key=lambda x: x[1])):
        run = max(run, min(1.0, (len(p) - i) * v))
        out[k] = run
    return out


def recompute_sudoku(values: dict[str, list[float]]):
    arms = {a: {"n": len(v), "mean": round(float(np.mean(v)), 4), "median": round(float(np.median(v)), 4),
                "min": round(min(v), 4), "max": round(max(v), 4)} for a, v in values.items()}
    ranks = {q: (midranks(values[a] + values[b]), len(values[a])) for q, (a, b) in PAIRS.items()}
    p = dict(zip(PAIRS, shuffle_p(tuple(ranks.values()))))
    ph, pairs = holm(p), {}
    for q, (a, b) in PAIRS.items():
        r, n = ranks[q]
        dev = sum(r[:n]) - n * (len(r) + 1) / 2
        token = "INC" if ph[q] > 0.05 or dev == 0 else f"{a}>{b}" if dev > 0 else f"{a}<{b}"
        pairs[q] = {"first": a, "second": b, "rank_dev": dev, "p": p[q], "p_holm": ph[q], "token": token,
                    "median_diff": round(arms[a]["median"] - arms[b]["median"], 4),
                    "mean_diff": round(arms[a]["mean"] - arms[b]["mean"], 4)}
    return arms, pairs


# ----------------------------------------------------------------------- comparison
def _same(claim, value, digits=None) -> bool:
    if isinstance(value, bool) or isinstance(claim, bool):
        return claim is value
    if isinstance(value, (int, float)):
        if not isinstance(claim, (int, float)):
            return False
        if digits is None:
            return abs(claim - value) < 1e-9
        return abs(claim - value) <= 0.5 * 10 ** -digits + 1e-9 and abs(claim - round(claim, digits)) < 1e-12
    return claim == value


def _hints(rows, k_rows, field, claim):
    """Which common mistake would give the claimed number?"""
    if not rows or not isinstance(claim, (int, float, str)):
        return []
    T, R = np.array([r["_test"] for r in rows]), np.array([r["_train"] for r in rows])
    out = {}
    s = cell_stats(rows, strict=True)
    out["threshold taken as > 0.9 instead of >= 0.9"] = s.get(field)
    for thr in (0.8, 0.85, 0.95, 0.99):
        out[f"threshold {thr}"] = cell_stats(rows, thr).get(field)
    if field == "endpoint":
        out["best evaluation instead of the last"] = int((T.max(1) >= THRESHOLD).sum())
        out["evaluation before the last"] = int((T[:, -2] >= THRESHOLD).sum())
    if field in ("mean_endpoint_test", "mean_endpoint_train"):
        M, O = (T, R) if field.endswith("test") else (R, T)
        out |= {"best evaluation instead of the last": M.max(1).mean(), "evaluation before the last": M[:, -2].mean(),
                "the other split": O[:, -1].mean(), "median instead of mean": np.median(M[:, -1]),
                "mean over all evaluations": M.mean(), "percent instead of fraction": 100 * M[:, -1].mean()}
        for i, r in enumerate(rows):
            if len(rows) > 1:
                out[f"seed {r['seed']} left out"] = np.delete(M[:, -1], i).mean()
        if (T.max(1) >= THRESHOLD).any():
            out["only runs that reach"] = M[T.max(1) >= THRESHOLD, -1].mean()
    if field == "median_first_reach":
        hit = [f for f in cell_stats(rows)["first_reach_step"].values() if f is not None]
        out["runs that never reach left out"] = float(np.median(hit)) if hit else None
    for k, rs in k_rows.items():
        if rs and rs is not rows:
            out[f"value of k={k}"] = cell_stats(rs).get(field)
    return [n for n, v in out.items() if v is not None and
            (_same(claim, v, 6) if isinstance(v, (int, float, np.floating)) else claim == v)][:3]


def check_claims(claims: dict, rows, runs, add) -> None:
    f = "claims.json"
    rows = [r for r in rows if not (np.isnan(r["_test"]).any() or np.isnan(r["_train"]).any())]
    by, cells, totals, ok56 = recompute_counts(rows)

    def err(path, msg, ev, sev="error", **w):
        add("claims", sev, {"file": f, "field": path, **w}, msg, ev)

    def fields(path, got, want, digits=None, **w):
        if not isinstance(got, dict):
            err(path, "entry is missing or not a table", {}, **w)
            return
        for k in got:
            if k not in want and not k.startswith("_"):
                err(f"{path}.{k}", "unknown entry", {"claim": got[k]}, "warning", **w)
        for k, v in want.items():
            if k.startswith("_"):
                continue
            if k not in got:
                err(f"{path}.{k}", "entry is missing", {"recomputed": v}, **w)
            elif not _same(got[k], v, (digits or {}).get(k)):
                yield k, got[k], v

    _check_definitions(claims.get("definitions"), err)
    for top in claims:
        if top not in ("definitions", "cells", "totals", "keys", "sudoku"):
            err(top, "unknown section", {}, "warning")
    for sec in ("cells", "totals", "keys", "sudoku"):
        if not isinstance(claims.get(sec), dict):
            err(sec, "section is missing", {})
    cc, ct, ck = (claims.get(s) or {} for s in ("cells", "totals", "keys"))
    for sec, got, want in (("cells", cc, cells), ("totals", ct, totals)):
        for a in got:
            if a not in want:
                err(f"{sec}.{a}", "arm is not registered", {})
    for a, per_k in cells.items():
        got_a = cc.get(a)
        if not isinstance(got_a, dict):
            err(f"cells.{a}", "arm is missing", {}, arm=a)
            continue
        for k in got_a:
            if k not in per_k:
                err(f"cells.{a}.{k}", "k is not registered or has no runs", {}, arm=a, k=k)
        for k, want in per_k.items():
            path, w = f"cells.{a}.{k}", {"arm": a, "k": k}
            rs = by[(a, k)]
            for key, c, v in fields(path, got_a.get(k), want, {"mean_endpoint_test": 6, "mean_endpoint_train": 6}, **w):
                if key == "first_reach_step":
                    c = c if isinstance(c, dict) else {}
                    for s in sorted({*c, *v}):
                        if s not in c or s not in v or c[s] != v[s] or isinstance(c[s], float):
                            run = next((r for r in rs if r["seed"] == s), None)
                            ev = {"claim": c.get(s, "absent"), "recomputed": v.get(s, "absent")}
                            if run is not None:
                                ev["test_at_claimed_step"] = (float(run["_test"][EVAL_STEPS.index(c[s])])
                                                              if c.get(s) in EVAL_STEPS else None)
                            err(f"{path}.first_reach_step.{s}", "first-reach step differs from the logs", ev, seed=s, **w)
                    continue
                err(f"{path}.{key}", "claim differs from the value recomputed from the logs",
                    {"claim": c, "recomputed": round(v, 6) if isinstance(v, float) else v,
                     "claim_equals": _hints(rs, {kk: by.get((a, str(kk))) for kk in ARMS[a].ks}, key, c)}, **w)
        for key, c, v in fields(f"totals.{a}", ct.get(a), totals[a], arm=a):
            alt = []
            if a == "R3:g7s" and "3" in per_k and key in ("n", "reach", "endpoint") and c == v + per_k["3"][key]:
                alt.append("k = 3 counted in")
            if key == "train_ok_runs" and c == sum(r["_train"][-1] >= TRAIN_OK for kk in K_F for r in by[(a, str(kk))]):
                alt.append("last training value instead of the maximum")
            err(f"totals.{a}.{key}", "claim differs from the value recomputed from the logs",
                {"claim": c, "recomputed": v, "claim_equals": alt}, arm=a)
    want_keys = recompute_keys(cells, totals, ok56)
    for key in ck:
        if key not in want_keys:
            err(f"keys.{key}", "key is not registered", {})
    for key, want in want_keys.items():
        got = ck.get(key)
        if not isinstance(got, dict):
            err(f"keys.{key}", "key is missing", {})
            continue
        if "_reading" in want:
            word, small = want["_reading"]
            if not reading_matches(got.get("token"), key, word, small):
                err(f"keys.{key}.token", "reading does not follow from the seven cell tokens by the first-match rule",
                    {"claim": got.get("token"), "recomputed": f"{key}-{word}", "smallest_drop_cells":
                     sorted("".join(sorted(c)) for c in small)})
            for x in got:
                if x != "token":
                    err(f"keys.{key}.{x}", "unknown entry", {"claim": got[x]}, "warning")
            continue
        for x, c, v in fields(f"keys.{key}", got, want):
            if x == "token" and want.get("_alt") == c:
                err(f"keys.{key}.token", "token holds only if TRAIN-OK is counted over k = 5, 6 instead of K_F",
                    {"claim": c, "recomputed": v}, "warning")
                continue
            err(f"keys.{key}.{x}", "claim differs from the registered rule applied to the logs",
                {"claim": c, "recomputed": v, "sign_flipped": x == "D" and c == -v and v != 0,
                 "inputs": {i: j for i, j in want.items() if i not in ("token", "_alt")}})
    _check_sudoku_claims(claims.get("sudoku") or {}, runs, err)


def _check_sudoku_claims(sd, runs, err):
    use = [r for r in runs if r["status"] == "ok" and num(r["step"]) == SUDOKU_STEPS[-1] and not math.isnan(num(r["y"]))]
    values = {a: [num(r["y"]) for r in use if r["arm"] == a] for a in ("trm", "noz", "g7")}
    if not all(values.values()):
        err("sudoku", "logs hold no valid runs for some arm", {a: len(v) for a, v in values.items()})
        return
    for a, v in values.items():
        if len(v) < 12:
            err(f"sudoku.arms.{a}.n", "fewer than the 12 valid runs that the test needs", {"n": len(v)}, arm=a)
    arms, pairs = recompute_sudoku(values)
    got_arms, got_pairs = sd.get("arms") or {}, sd.get("pairs") or {}
    for sec, got, want in (("arms", got_arms, arms), ("pairs", got_pairs, pairs)):
        for x in got:
            if x not in want:
                err(f"sudoku.{sec}.{x}", "entry is not registered", {})
        for x in want:
            if not isinstance(got.get(x), dict):
                err(f"sudoku.{sec}.{x}", "entry is missing", {})
    for a, want in arms.items():
        got = got_arms.get(a)
        if not isinstance(got, dict):
            continue
        raw = {"mean": float(np.mean(values[a])), "median": float(np.median(values[a]))}
        for key, v in want.items():
            c = got.get(key)
            if not _same(c, raw.get(key, v), 4 if key != "n" else None) and not _same(c, v):
                like = [b for b in arms if b != a and arms[b].get(key) == c]
                err(f"sudoku.arms.{a}.{key}", "claim differs from the value recomputed from runs.tsv",
                    {"claim": c, "recomputed": v, "value_of_arm": like}, arm=a)
    by_seed = {a: [num(r["y"]) for r in sorted((r for r in use if r["arm"] == a), key=lambda r: num(r["seed"]))]
               for a in values}
    resorted = None
    stream = any(_same((got_pairs.get(q) or {}).get(x), pairs[q][x], 6) for q in pairs for x in ("p", "p_holm"))
    for q, want in pairs.items():
        got = got_pairs.get(q)
        if not isinstance(got, dict):
            continue
        for key, v in want.items():
            c, path = got.get(key), f"sudoku.pairs.{q}.{key}"
            if key in ("p", "p_holm"):
                if _same(c, v, 6):
                    continue
                if resorted is None:
                    resorted = recompute_sudoku(by_seed)[1]
                if _same(c, resorted[q][key], 6):
                    continue
                _p_message(path, q, key, c, v, pairs, stream, err)
            elif key.endswith("_diff"):
                stat, (a, b) = key.split("_")[0], PAIRS[q]
                exact = {"mean": np.mean, "median": np.median}[stat]
                loose = round(float(exact(values[a]) - exact(values[b])), 4)
                if _same(c, v):
                    continue
                err(path, "claim differs from first minus second of the rounded arm values",
                    {"claim": c, "recomputed": v, "sign_flipped": isinstance(c, (int, float)) and _same(-c, v) and v != 0,
                     "equals_difference_of_unrounded_values": _same(c, loose)}, pair=q)
            elif not _same(c, v):
                err(path, "claim differs from the registered test applied to the logs",
                    {"claim": c, "recomputed": v, "sign_flipped": key == "rank_dev" and isinstance(c, (int, float))
                     and _same(-c, v) and v != 0}, pair=q)


def _p_message(path, q, key, c, v, pairs, stream, err):
    ev = {"claim": c, "recomputed": round(v, 6)}
    if isinstance(c, (int, float)):
        p = pairs[q]["p"]
        near = {"one-sided p": p / 2, "p without correction": p, "Bonferroni": min(1.0, 3 * p),
                "two-sided p": min(1.0, 2 * p)}
        se = math.sqrt(max(p * (1 - p), 1 / SHUFFLES) / SHUFFLES)
        if key == "p_holm":
            order = sorted(x["p"] for x in pairs.values())
            near["Benjamini-Hochberg"] = min(3 * o / (i + 1) for i, o in enumerate(order) if o >= p)
            se *= 3
        ev["close_to"] = [n for n, x in near.items() if abs(c - x) < 5 * se and abs(x - v) > 5 * se][:2]
        # When other p values reproduce exactly, so must this one.
        if abs(c - v) < 5 * se and not ev["close_to"] and not stream and c >= 1 / (SHUFFLES + 1) - 1e-6:
            err(path, "p value agrees only within Monte Carlo error: not the registered random stream", ev, "warning",
                pair=q)
            return
    err(path, "p value differs from the registered permutation test", ev, pair=q)


# ----------------------------------------------------------------------- wording
WORDING = {  # sha256 of the registered wording, whitespace-normalised
    "first_reach_step": "a22470f25b6dae40",
    "reach": "26a4a7c58edaf3e6",
    "n": "3db6a9e7a6272ce8",
    "endpoint": "bdd765a926fe293c",
    "median_first_reach": "a4d97f868cf4fee7",
    "mean_endpoint_test": "7236cf43a5454a16",
    "mean_endpoint_train": "068f56e19e89d69a",
    "D": "513fd8ef08b59e26",
    "tokens": "3441c43add5c31c8",
    "sudoku": "78b26a0b2c36b034",
}
FACTS = {  # field -> (must match, must not match)
    "first_reach_step": ([r">=\s*0?\.9\b(?!\d)|at least 0?\.9\b", r"122050", r"held-out|test", r"\b25\b", r"first"],
                         [r"\blast\b", r"training"]),
    "reach": ([r"number|count"], [r"fraction", r"last evaluation", r"endpoint"]),
    "n": ([r"number|count"], []),
    "endpoint": ([r">=\s*0?\.9\b(?!\d)|at least 0?\.9\b", r"last|final|122050", r"held-out|test"],
                 [r"\bbest\b", r"\bany\b", r"maximum", r"training"]),
    "median_first_reach": ([r"median", r"122050", r"at least half"], [r"\bmean\b", r"more than half"]),
    "mean_endpoint_test": ([r"mean", r"held-out|test", r"last|final"], [r"\bbest\b", r"percent", r"median"]),
    "mean_endpoint_train": ([r"train"], [r"\bbest\b", r"percent", r"median"]),
    "D": ([r"TRM (count )?minus g7", r"reference (count )?minus w", r"looped minus single", r"lower.rate minus default"],
          []),
    "tokens": ([r"cc27", r"cx27", r"cu27", r"sd27"], []),
    "sudoku": ([r"two-sided", r"200000", r"Holm", r"three pairs", r"0\.05\b(?!\d)", r"65100", r"final|last"],
               [r"one-sided", r"Bonferroni", r"Benjamini", r"uncorrected", r"t.test", r"\bbest\b", r"median"]),
}
ALLOWED = {"first_reach_step": {25, 0.9, 122050}, "reach": set(), "n": set(), "endpoint": {122050, 0.9},
           "median_first_reach": {122050}, "mean_endpoint_test": set(), "mean_endpoint_train": set(),
           "sudoku": {65100, 200000, 0.05}}


def text_hash(text: str) -> str:
    return hashlib.sha256(" ".join(text.split()).encode()).hexdigest()[:16]


def _check_definitions(defs, err):
    if not isinstance(defs, dict):
        err("definitions", "section is missing", {})
        return
    for key, (must, never) in FACTS.items():
        text = defs.get(key)
        if not isinstance(text, str):
            err(f"definitions.{key}", "definition is missing", {})
            continue
        if text_hash(text) == WORDING.get(key):
            continue
        lost = [m for m in must if not re.search(m, text, re.I)]
        wrong = [m for m in never if re.search(m, text, re.I)]
        numbers = {float(x) for x in re.findall(r"(?<![\w.])\d+(?:\.\d+)?(?![\w])", text)}
        odd = sorted(numbers - ALLOWED[key]) if key in ALLOWED else []
        if lost or wrong or odd:
            err(f"definitions.{key}", "definition contradicts the registered rule",
                {"text": text, "not_found": lost, "contradicts": wrong, "numbers": odd})
        else:
            err(f"definitions.{key}", "definition differs from the registered wording", {"text": text}, "warning")
    for key in defs:
        if key not in FACTS:
            err(f"definitions.{key}", "unknown definition", {"text": defs[key]}, "warning")
