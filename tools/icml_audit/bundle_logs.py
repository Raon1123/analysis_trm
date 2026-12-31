"""Integrity checks of the run logs in a bundle.

Severity rule: an ``error`` contradicts another recorded field, the registered design,
or the way the quantity is defined; a pattern that is only improbable is a ``warning``,
except where chance is excluded by many orders of magnitude (copied curves).
"""

from __future__ import annotations

import csv
import math
import re
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

from .bundle_design import (ARMS, BUDGET, EVAL_SET, EVAL_STEPS, K_F, P12, P8, RUNS, SD_RUNS,
                            SUDOKU_SET, SUDOKU_STEPS)
from .bundle_derived import find_derived_fine
from .bundle_groups import Channel, check_groups
from .bundle_shared import find_shared

TEST = [f"test_{i:02d}" for i in range(25)]
TRAIN = [f"train_{i:02d}" for i in range(25)]
COLUMNS = (["bundle", "arm", "halt", "k", "seed", "run_name", "run_id", "status", "last_step", "n_evals_test",
            "n_evals_train"] + TEST + TRAIN
           + ["reach", "tau", "tau_censored", "retain", "train_max", "train_last", "censor_suspect", "num_params",
              "runtime_s", "eval_steps", "eval_save_ok", "log_z_ok", "n_dirs_for_name", "train_exact_accuracy_last",
              "train_steps_mean_ds", "n_terminal_dirs", "nonterminal_attempts"])
REF_ARMS = {"TRM": P8, "g7": P12, "singlez": P8}
THRESHOLD = 0.9


def read_table(path: Path, rel: str, columns, delim: str, add) -> list[dict]:
    """Rows as dicts of strings, each with its line number in ``_line``."""
    try:
        raw = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        add("log_file", "error", {"file": rel}, "file is missing or unreadable", {"error": str(exc)[:200]})
        return []
    lines = list(csv.reader(raw.splitlines(), delimiter=delim))
    if not lines:
        add("log_file", "error", {"file": rel}, "file is empty", {})
        return []
    head = [h.strip().lstrip("\ufeff") for h in lines[0]]
    if len(set(head)) != len(head):
        add("log_header", "error", {"file": rel}, "a column name occurs twice",
            {"columns": [c for c, n in Counter(head).items() if n > 1]})
    for c in columns:
        if c not in head:
            add("log_header", "error", {"file": rel, "field": c}, "column is missing", {})
    extra = [c for c in head if c not in columns]
    if extra:
        add("log_header", "warning", {"file": rel}, "unknown columns", {"columns": extra})
    if not extra and set(head) == set(columns) and head != list(columns):
        i = next(i for i, (a, b) in enumerate(zip(head, columns)) if a != b)
        add("log_header", "warning", {"file": rel, "field": head[i]}, "columns are in another order", {"position": i})
    rows = []
    for i, cells in enumerate(lines[1:], 2):
        if not cells:
            continue
        if len(cells) != len(head):
            add("log_shape", "error", {"file": rel}, "row has a wrong number of fields",
                {"line": i, "fields": len(cells), "header": len(head)})
        row = dict(zip(head, cells))
        rows.append({c: row.get(c, "") for c in {*columns, *head}} | {"_line": i, "_file": rel})
    return rows


def num(text: str) -> float:
    try:
        return float(text)
    except (TypeError, ValueError):
        return math.nan


def where_of(r: dict, field: str | None = None) -> dict:
    arm = f"{r['bundle']}:{r['arm']}" if r.get("bundle") else r.get("arm")
    w = {"file": r["_file"], "run": r.get("run_name") or r.get("run"), "arm": arm, "k": r.get("k"),
         "seed": r.get("seed"), "line": r["_line"]}
    if field:
        w["field"] = field
    return {a: b for a, b in w.items() if b is not None}


# --------------------------------------------------------------------- permutation cohorts
def load_cells(root: Path, add) -> list[dict]:
    rows = []
    for c in ("cc27", "cx27", "cu27"):
        rel = f"logs/{c}/{c}_per_cell.csv"
        part = read_table(root / rel, rel, COLUMNS, ",", add)
        for r in part:
            r["_cohort"] = c
            r["_test"] = np.array([num(r[x]) for x in TEST])
            r["_train"] = np.array([num(r[x]) for x in TRAIN])
            r["_label"] = f"{r['bundle']}:{r['arm']}"
        rows += part
    return rows


def check_registered(rows: list[dict], add) -> None:
    """Every registered run once, and all identity fields of a row telling the same story."""
    cells, names = defaultdict(list), defaultdict(list)
    for r in rows:
        if r["bundle"] == "REF":
            continue
        key = (r["_label"], r["k"], r["seed"])
        cells[key].append(r)
        names[r["run_name"]].append(r)
        a = ARMS.get(r["_label"])
        if a is None:
            add("identity", "error", where_of(r, "arm"), "arm label is not registered", {"label": r["_label"]})
        else:
            if r["_cohort"] != a.cohort:
                add("identity", "error", where_of(r), "run is filed under another cohort", {"registered": a.cohort})
            if r["halt"] != str(a.halt):
                add("identity", "error", where_of(r, "halt"), "halt differs from the registered arm",
                    {"row": r["halt"], "registered": a.halt})
            if r["k"] not in map(str, a.ks) or r["seed"] not in map(str, a.seeds):
                add("identity", "error", where_of(r, "seed"), "k or seed is not registered for this arm",
                    {"registered_k": a.ks, "registered_seeds": [min(a.seeds), max(a.seeds)]})
            if r["num_params"] != str(a.params):
                add("identity", "error", where_of(r, "num_params"), "parameter count is not that of the labelled arm",
                    {"row": r["num_params"], "registered": a.params})
        spec = RUNS.get(r["run_name"])
        if spec is None:
            add("identity", "error", where_of(r, "run_name"), "run name is not registered", {"run_name": r["run_name"]})
        else:
            na, nk, ns = spec
            diff = {f: (r[f] if f != "arm" else r["_label"], v) for f, v in
                    (("arm", na.label), ("k", str(nk)), ("seed", str(ns)), ("halt", str(na.halt)))
                    if (r[f] if f != "arm" else r["_label"]) != v}
            if diff:
                add("identity", "error", where_of(r, "/".join(diff)), "label columns contradict the run name",
                    {f: {"column": c, "run_name": v} for f, (c, v) in diff.items()})
            elif a and r["num_params"] != str(na.params):
                pass  # already reported above
    for name, (a, k, s) in RUNS.items():
        got = names.get(name, [])
        cell = cells.get((a.label, str(k), str(s)), [])
        w = {"file": f"logs/{a.cohort}/{a.cohort}_per_cell.csv", "run": name, "arm": a.label, "k": k, "seed": s}
        for what, lst in (("run name", got), ("cell", cell)):
            if len(lst) != 1:
                add("registered_once", "error", w, f"registered {what} is present {len(lst)} times, not once",
                    {"lines": [x["_line"] for x in lst]})
    ids = defaultdict(list)
    for r in rows:
        ids[r["run_id"]].append(r)
        if not re.fullmatch(r"[a-z0-9]{8}", r["run_id"]):
            add("run_id", "warning", where_of(r, "run_id"), "tracker id has an unusual form", {"run_id": r["run_id"]})
    for i, lst in ids.items():
        if len(lst) > 1:
            add("run_id", "error", where_of(lst[1], "run_id"), "tracker id belongs to more than one row",
                {"run_id": i, "runs": [x["run_name"] for x in lst]})
    _check_ref([r for r in rows if r["bundle"] == "REF"], add)


def _check_ref(ref, add):
    cells = Counter((r["arm"], r["k"], r["seed"]) for r in ref)
    names = Counter(r["run_name"] for r in ref)
    for r in ref:
        w = where_of(r)
        if r["arm"] not in REF_ARMS or r["halt"] != "1" or r["k"] not in ("5", "6", "7") or r["seed"] not in "123":
            add("reference_rows", "error", w, "reference row outside arms TRM/g7/singlez, halt 1, k 5-7, seeds 1-3", {})
        elif r["num_params"] != str(REF_ARMS[r["arm"]]):
            add("reference_rows", "error", w, "parameter count is not that of the labelled arm",
                {"row": r["num_params"], "expected": REF_ARMS[r["arm"]]})
        m = re.search(r"_k(\d+)_s(\d+)$", r["run_name"])
        if m and (m[1], m[2]) != (r["k"], r["seed"]):
            add("reference_rows", "error", w, "k or seed contradicts the run name", {"run_name": r["run_name"]})
        if r["run_name"] in RUNS or names[r["run_name"]] > 1 or cells[(r["arm"], r["k"], r["seed"])] > 1:
            add("reference_rows", "error", w, "reference run is repeated or carries a registered name", {})
    # The arm part of the naming scheme: a row whose stem belongs to the other arms is mislabelled.
    stems = defaultdict(Counter)
    for r in ref:
        stems[re.sub(r"_k\d+_s\d+$", "", r["run_name"])][r["arm"]] += 1
    for stem, c in stems.items():
        if len(c) > 1:
            add("reference_rows", "error", {"file": "logs/cc27/cc27_per_cell.csv"},
                "one naming stem carries several arm labels", {"stem": stem, "arms": dict(c)})
    if ref and len(ref) != 27:
        add("reference_rows", "warning", {"file": "logs/cc27/cc27_per_cell.csv"}, "expected 27 reference rows",
            {"rows": len(ref)})


def _close(a, b, tol=1e-9):
    return abs(a - b) <= tol


def check_rows(rows: list[dict], add) -> None:
    steps = ";".join(map(str, EVAL_STEPS))
    for r in rows:
        e = lambda chk, field, msg, ev, sev="error": add(chk, sev, where_of(r, field), msg, ev)  # noqa: E731
        if r["status"] != "ok":
            e("completion", "status", "run did not finish but is part of the table", {"status": r["status"]})
        for f, v in (("last_step", BUDGET), ("n_evals_test", 25), ("n_evals_train", 25)):
            if num(r[f]) != v:
                e("completion", f, "run does not have the registered length", {"row": r[f], "registered": v})
        if r["eval_steps"] != steps:
            got = [num(x) for x in r["eval_steps"].split(";")]
            e("eval_grid", "eval_steps", "evaluation steps differ from the registered grid",
              {"n": len(got), "increasing": bool(np.all(np.diff(got) > 0)),
               "first_difference": next(((i, g, w) for i, (g, w) in enumerate(zip(got, EVAL_STEPS)) if g != w), None)})
        ok = True
        for kind, cols in (("test", TEST), ("train", TRAIN)):
            v = r["_" + kind]
            if np.isnan(v).any():
                ok = False
                e("curve_values", cols[int(np.flatnonzero(np.isnan(v))[0])], "value is empty or not a number",
                  {"count": int(np.isnan(v).sum())})
                continue
            if (v < 0).any() or (v > 1).any():
                i = int(np.flatnonzero((v < 0) | (v > 1))[0])
                e("curve_values", cols[i], "exactness outside [0, 1]" + (": looks like percent" if v.max() > 2 else ""),
                  {"value": v[i], "count": int(((v < 0) | (v > 1)).sum())})
            c = v * EVAL_SET
            off = np.abs(c - np.round(c)) > 1e-6 * EVAL_SET
            if off.any():
                i = int(np.flatnonzero(off)[0])
                e("curve_values", cols[i], f"value is not a multiple of 1/{EVAL_SET}",
                  {"value": v[i], "count": int(off.sum()), "in_units": round(float(c[i]), 4)})
        for f in ("train_exact_accuracy_last",):
            v = num(r[f])
            if math.isnan(v):
                e("summary_values", f, "value is empty or not a number", {"value": r[f]}, "warning")
            elif not 0 <= v <= 1:
                e("summary_values", f, "exactness outside [0, 1]", {"value": v})
        ds = num(r["train_steps_mean_ds"])
        if math.isnan(ds):
            e("halt_steps", "train_steps_mean_ds", "value is empty or not a number", {}, "warning")
        elif r["halt"] == "1" and abs(ds - 1) > 1e-6:
            e("halt_steps", "train_steps_mean_ds", "halt 1 means exactly one supervision step per example", {"row": ds})
        elif r["halt"] == "16" and not 1 + 1e-9 < ds <= 16:
            e("halt_steps", "train_steps_mean_ds",
              "mean supervision steps are impossible at halt 16 (exactly 1 is the value of a halt-1 run)", {"row": ds})
        for f in ("eval_save_ok", "log_z_ok"):
            if r[f] not in ("0", "1", "0.0", "1.0"):
                e("summary_values", f, "flag is neither 0 nor 1", {"value": r[f]})
            elif num(r[f]) == 0 and r["bundle"] != "REF":
                e("summary_values", f, "saved outputs are missing although the launch command asks for them", {},
                  "warning")
        nd, nt = num(r["n_dirs_for_name"]), num(r["n_terminal_dirs"])
        if not (nd >= 1 and nt >= 1 and nt <= nd):
            e("run_dirs", "n_terminal_dirs", "numbers of run directories are impossible", {"dirs": nd, "finished": nt})
        elif nt > 1:
            e("run_dirs", "n_terminal_dirs", "several finished runs share this name: which one is reported?",
              {"finished": nt}, "warning")
        elif (nd > nt) != bool(r["nonterminal_attempts"].strip()):
            e("run_dirs", "nonterminal_attempts", "notes on unfinished attempts do not fit the directory counts",
              {"dirs": nd, "finished": nt, "notes": r["nonterminal_attempts"][:100]}, "warning")
        rt = num(r["runtime_s"])
        if not rt > 0 or math.isinf(rt):
            e("runtime", "runtime_s", "wall time is not positive", {"row": r["runtime_s"]})
        if ok:
            _check_derived(r, e)
            _check_shape(r, e)
    _check_shared_measurements(rows, add)
    _check_odd_formats(rows, add)
    _check_leak([r for r in rows if not (np.isnan(r["_test"]).any() or np.isnan(r["_train"]).any())], add)
    _check_groups(rows, add)


def derived(r) -> dict:
    t, tr = r["_test"], r["_train"]
    hit = np.flatnonzero(t >= THRESHOLD)
    reach = int(len(hit) > 0)
    return {"reach": reach, "tau": EVAL_STEPS[hit[0]] if reach else BUDGET, "tau_censored": 1 - reach,
            "retain": int(reach and t[-1] >= THRESHOLD), "train_max": float(tr.max()), "train_last": float(tr[-1]),
            "censor_suspect": int(not reach and t[-5:].max() >= 0.2)}


def _check_derived(r, e):
    for f, v in derived(r).items():
        if not _close(num(r[f]), v, 1e-7):
            e("derived_columns", f, "derived column contradicts the curve in the same row",
              {"column": r[f], "from_curve": v, "test_max": float(r["_test"].max()),
               "test_last": float(r["_test"][-1])})


def _check_shape(r, e):
    t, tr = r["_test"], r["_train"]
    gap = t - tr
    if np.array_equal(t, tr) and (len(set(t.tolist())) > 2 or ((t > 0.05) & (t < 0.95)).any()):
        e("curve_shape", "test_*", "held-out and training curves are identical", {})
    elif (gap > 0.3).sum() >= 3:
        e("curve_shape", "test_*", "held-out exactness is far above training exactness: columns look swapped",
          {"evaluations": int((gap > 0.3).sum()), "largest_gap": float(gap.max())})
    elif (gap > 0.12).sum() >= 2:
        e("curve_shape", "test_*", "held-out exactness is above training exactness",
          {"evaluations": int((gap > 0.12).sum()), "largest_gap": float(gap.max())}, "warning")
    if gap[-1] > 0.15 and (gap[:-1] < 0.06).all():
        e("curve_shape", TEST[-1], "only at the last evaluation is held-out exactness far above training exactness",
          {"test": float(t[-1]), "train": float(tr[-1])}, "warning")
    peak = np.flatnonzero(t >= THRESHOLD)
    if len(peak) == 1 and 0 < peak[0] < 24 and max(t[peak[0] - 1], t[peak[0] + 1]) < 0.5:
        e("curve_shape", TEST[peak[0]], "reach rests on one isolated evaluation",
          {"values": t[peak[0] - 1:peak[0] + 2].tolist()}, "warning")
    if len(peak) == 1 and peak[0] == 24 and t[23] < 0.2:
        e("curve_shape", TEST[24], "reach and endpoint rest on a jump at the very last evaluation",
          {"values": t[-3:].tolist()}, "warning")
    if t[-1] >= THRESHOLD and t[-1] == t.max() and t[-2] < t[-1] - 0.1 and t[-3] < t[-1] - 0.1 and t[:-3].max() >= THRESHOLD:
        e("curve_shape", TEST[-1], "the last value equals the best one although the evaluations before it had collapsed",
          {"last_four": t[-4:].tolist()}, "warning")
    c = np.round(np.concatenate([t, tr]) * EVAL_SET).astype(int)
    fresh = c[np.r_[True, np.diff(c) != 0] & (c > 0) & (c < EVAL_SET)]  # a repeated value is no new evidence
    for g in (4, 2):
        bits = len(fresh) * math.log2(g)
        if (fresh % g == 0).all() and bits >= 16:
            e("curve_values", "test_*/train_*", f"all values are multiples of 1/{EVAL_SET // g}: another evaluation size?",
              {"values": len(fresh)}, "error" if bits >= 24 else "warning")
            break


def _check_odd_formats(rows, add):
    """Where practically all rows record a quantity on one grid, a row off that grid comes from elsewhere."""
    for m in (2048, 1024, 512):
        off = [r for r in rows if r["halt"] == "1" and abs(num(r["train_exact_accuracy_last"]) * m % 1) > 1e-6]
        total = sum(r["halt"] == "1" for r in rows)
        if total >= 100 and len(off) <= 0.02 * total:
            for r in off:
                add("summary_values", "warning", where_of(r, "train_exact_accuracy_last"),
                    f"value is not a multiple of 1/{m} as in the other halt-1 runs", {"row": r["train_exact_accuracy_last"]})
            break


def _check_shared_measurements(rows, add):
    """Long measured numbers never repeat by chance: equal ones show a copied row."""
    for field, sev in (("runtime_s", "error"), ("train_steps_mean_ds", "warning")):
        same = defaultdict(list)
        for r in rows:
            if len(r[field].split(".")[-1]) >= 4 and "." in r[field]:
                same[r[field]].append(r)
        twice = [v for v in same.values() if len(v) > 1]
        if len(twice) > 5:
            sev = "warning"  # a coarse clock or a coarse average, not single copies
        for v in twice:
            add("copied_row", sev, where_of(v[1], field), "two runs share a measured value to the last digit",
                {"value": v[0][field], "runs": [r["run_name"] for r in v]})


def _check_leak(rows, add):
    """Held-out exactness that follows training exactness from the start, unlike in the other runs."""
    def early_gap(r):
        t, tr = r["_test"], r["_train"]
        use = np.flatnonzero((tr > 0.1) & (tr < 0.97))[:6]
        return (len(use), float(np.abs(t - tr)[use].max())) if len(use) else (0, 1.0)
    gaps = [(r, *early_gap(r)) for r in rows]
    known = [g for _, n, g in gaps if n]
    if len(known) < 20 or np.median(known) < 0.3:
        return
    near = [(r, n, g) for r, n, g in gaps if n >= 3 and g <= 0.04]
    if len(near) <= 0.03 * len(known):
        for r, n, g in near:
            add("curve_shape", "warning", where_of(r, "test_*"),
                "held-out exactness follows training exactness from the start: evaluated on training permutations?",
                {"early_evaluations": n, "largest_gap": round(g, 3), "median_gap_of_runs": round(float(np.median(known)), 3)})


def robust_z(x, ref):
    med = np.median(ref)
    return (x - med) / max(1.4826 * np.median(np.abs(ref - med)), 1e-9 + 0.01 * abs(med)), med


def _check_groups(rows, add):
    groups = defaultdict(list)
    for r in rows:
        if num(r["runtime_s"]) > 0:
            groups[(r["_label"], r["halt"])].append(r)
    everything = np.array([math.log(num(r["runtime_s"])) for g in groups.values() for r in g])
    if len(everything) < 20:
        return
    centre = np.median(everything)
    for r in (r for g in groups.values() for r in g):
        ratio = math.exp(math.log(num(r["runtime_s"])) - centre)
        if ratio > 15 or ratio < 1 / 15:
            whole = num(r["n_dirs_for_name"]) == 1 and num(r["last_step"]) == BUDGET
            if num(r["n_dirs_for_name"]) > 1 and ratio < 1:
                continue  # a resumed run may report its last part only
            unit = {60: "minutes", 3600: "hours", 0.001: "milliseconds"}
            guess = next((u for f, u in unit.items() if 0.4 < ratio * f < 2.5), None)
            add("runtime", "error" if whole and guess else "warning", where_of(r, "runtime_s"),
                "wall time is far from all other runs" + (f": looks like {guess}, not seconds" if guess else ""),
                {"row": r["runtime_s"], "ratio_to_median": float(f"{ratio:.3g}")})
    # Where wall times are typical of an arm, a run with the time of another arm is mislabelled.
    whole = [(k, r) for k, g in groups.items() if len(g) >= 3 for r in g
             if num(r["n_dirs_for_name"]) == 1 and num(r["last_step"]) == BUDGET]
    centre = {k: float(np.median([num(r["runtime_s"]) for r in g])) for k, g in groups.items() if len(g) >= 3}
    ratio = np.array([num(r["runtime_s"]) / centre[k] for k, r in whole])
    if len(ratio) >= 100 and (np.abs(np.log(ratio)) < 0.2).mean() > 0.97:
        for (k, r), x in zip(whole, ratio):
            fits = sorted({o[0] for o, c in centre.items() if abs(math.log(num(r["runtime_s"]) / c)) < 0.12})
            if (x > 1.5 or x < 1 / 1.5) and fits:
                add("runtime", "error", where_of(r, "runtime_s"), "wall time contradicts the arm label: it is typical of other arms",
                    {"row": r["runtime_s"], "arm_median": round(centre[k], 1), "typical_of": fits[:6]})
    # Mean supervision steps at halt 16: a value that belongs to another arm's range.
    for field in ("train_steps_mean_ds",):  # wall time depends on the machine
        val = {k: np.array([num(r[field]) for r in g]) for k, g in groups.items() if k[1] == "16" and len(g) >= 9}
        for key, v in val.items():
            for r, x in zip(groups[key], v):
                z, med = robust_z(x, v)
                others = np.delete(v, int(np.argmin(np.abs(v - x))))
                lo, hi = others.min(), others.max()
                fits = [k[0] for k, o in val.items() if k != key and abs(robust_z(x, o)[0]) < 2]
                if abs(z) > 10 and fits and not lo / 1.3 < x < hi * 1.3:
                    add("group_outlier", "warning", where_of(r, field), "value is typical of other arms, not of this one",
                        {"row": x, "arm_median": float(med), "z": round(float(z), 1), "typical_of": fits[:4]})


def check_twin_cells(rows, add) -> None:
    """Cells that train the same model under two labels should not differ grossly."""
    def count(label):
        rs = [r for r in rows if r["_label"] == label and r["k"] in map(str, K_F)]
        return sum(np.nanmax(r["_test"]) >= THRESHOLD for r in rs), len(rs)
    for a, b in (("R2:TRM", "REF:TRM"), ("R2:g7", "REF:g7"), ("R4:singlez", "REF:singlez"), ("CU:S", "R3:g7s")):
        (x, n), (y, m) = count(a), count(b)
        if min(n, m) == 0:
            continue
        tot = math.comb(n + m, x + y)
        pr = [math.comb(n, i) * math.comb(m, x + y - i) / tot for i in range(max(0, x + y - m), min(n, x + y) + 1)]
        p = sum(v for v in pr if v <= pr[x - max(0, x + y - m)] * (1 + 1e-9))
        if p < 1e-3:
            add("twin_cells", "warning", {"file": "logs/", "arm": a, "other_arm": b},
                "two labels of the same model and halt have very different reach counts",
                {a: f"{x}/{n}", b: f"{y}/{m}", "fisher_p": float(f"{p:.2g}")})


# --------------------------------------------------------------------- Sudoku cohort
EVAL_COLS = ["run", "arm", "seed", "step", "test_exact"]
PER_COLS = ["run", "arm", "seed", "wandb_id", "state", "n_evals", "final_test_exact", "mean_train_steps", "num_params"]
RUN_COLS = ["run_name", "arm", "seed", "status", "y", "step", "dir", "evals_done", "final_ckpt"]


def load_sudoku(root: Path, add):
    d = "logs/sd27/"
    ev = read_table(root / d / "eval_long.csv", d + "eval_long.csv", EVAL_COLS, ",", add)
    per = read_table(root / d / "per_run.csv", d + "per_run.csv", PER_COLS, ",", add)
    runs = read_table(root / d / "runs.tsv", d + "runs.tsv", RUN_COLS, "\t", add)
    return ev, per, runs


def _sd_identity(r, name, add):
    spec = SD_RUNS.get(name)
    if spec is None:
        add("identity", "error", where_of(r, "run"), "run name is not registered", {"run": name})
        return
    a, _, s = spec
    if (r["arm"], r["seed"]) != (a.tag, str(s)):
        add("identity", "error", where_of(r, "arm"), "arm or seed contradicts the run name",
            {"columns": [r["arm"], r["seed"]], "run_name": [a.tag, s]})


def check_sudoku(ev, per, runs, queue: dict, add) -> None:
    by_run = defaultdict(list)
    for r in ev:
        by_run[r["run"]].append(r)
    for name, rs in by_run.items():
        _sd_identity(rs[0], name, add)
        if len({(r["arm"], r["seed"]) for r in rs}) > 1:
            add("identity", "error", where_of(rs[0], "arm"), "rows of one run carry several labels", {})
        steps = [num(r["step"]) for r in rs]
        if steps != list(SUDOKU_STEPS):
            add("eval_grid", "error", where_of(rs[0], "step"), "evaluations are missing, repeated or out of order",
                {"steps": steps[:12], "registered_first": SUDOKU_STEPS[0], "n": len(steps)})
    vals = [(r, num(r["test_exact"])) for r in ev] + [(r, num(r["final_test_exact"])) for r in per] + \
           [(r, num(r["y"])) for r in runs]
    off = [(r, v) for r, v in vals if 0 <= v <= 1 and abs(v * SUDOKU_SET - round(v * SUDOKU_SET)) > 0.05]
    for r, v in vals:
        if not 0 <= v <= 1:
            add("curve_values", "error", where_of(r, "exact accuracy"), "exact accuracy is not a number in [0, 1]",
                {"value": v})
    if len(off) > len(vals) / 2:
        add("curve_values", "warning", {"file": "logs/sd27/"}, f"values are not multiples of 1/{SUDOKU_SET}",
            {"count": len(off), "of": len(vals)})
    else:
        for r, v in off:
            add("curve_values", "error", where_of(r, "exact accuracy"),
                f"value is not a multiple of 1/{SUDOKU_SET} although other values are",
                {"value": v, "in_puzzles": round(v * SUDOKU_SET, 3)})
    P, Q = _once(per, "run", "per_run.csv", add), _once(runs, "run_name", "runs.tsv", add)
    for name, (a, _, s) in SD_RUNS.items():
        w = {"file": "logs/sd27/eval_long.csv", "run": name, "arm": a.tag, "seed": s}
        rs = by_run.get(name)
        if not rs:
            add("registered_once", "error", w, "registered run has no evaluations", {})
        final = next((num(r["test_exact"]) for r in rs or [] if num(r["step"]) == SUDOKU_STEPS[-1]), math.nan)
        curve = {num(r["step"]): num(r["test_exact"]) for r in rs or []}
        p, q = P.get(name), Q.get(name)
        for r, field in ((p, "final_test_exact"), (q, "y")):
            if r is not None and rs and not _close(num(r[field]), final, 1e-7):
                at = [int(t) for t, v in curve.items() if _close(v, num(r[field]), 1e-7)]
                add("cross_file", "error", where_of(r, field), "final value contradicts eval_long.csv at step 65100",
                    {"row": num(r[field]), "eval_long": final, "equals_value_at_step": at,
                     "is_maximum": bool(curve and _close(max(curve.values()), num(r[field]), 1e-7))})
        if p is not None:
            if p["num_params"] != str(a.params):
                add("identity", "error", where_of(p, "num_params"), "parameter count is not that of the labelled arm",
                    {"row": p["num_params"], "registered": a.params})
            if p["state"] != "finished" or num(p["n_evals"]) != 10:
                add("completion", "error", where_of(p, "state"), "run is not complete",
                    {"state": p["state"], "n_evals": p["n_evals"]})
            m = num(p["mean_train_steps"])
            if not 1 < m <= 16:
                add("halt_steps", "error", where_of(p, "mean_train_steps"),
                    "mean supervision steps are impossible at halt 16", {"row": p["mean_train_steps"]})
        if q is not None:
            if q["status"] != "ok" or num(q["step"]) != SUDOKU_STEPS[-1] or num(q["evals_done"]) != 10:
                add("completion", "error", where_of(q, "status"), "run is not complete at step 65100",
                    {f: q[f] for f in ("status", "step", "evals_done")})
            if not q["final_ckpt"].strip():
                add("completion", "warning", where_of(q, "final_ckpt"), "no final checkpoint is recorded", {})
        if p is not None and q is not None and q["dir"].rstrip("/").rsplit("-", 1)[-1] != p["wandb_id"]:
            owner = [n for n, x in P.items() if x["wandb_id"] == q["dir"].rsplit("-", 1)[-1]]
            add("cross_file", "error", where_of(q, "dir"), "run directory belongs to another tracker id",
                {"dir": q["dir"], "wandb_id": p["wandb_id"], "id_belongs_to": owner})
    for table, key, f in ((P, "wandb_id", "per_run.csv"), (Q, "dir", "runs.tsv")):
        for v, c in Counter(r[key] for r in table.values()).items():
            if c > 1:
                add("run_id", "error", {"file": f"logs/sd27/{f}", "field": key}, "value belongs to more than one run",
                    {"value": v, "runs": [n for n, r in table.items() if r[key] == v]})
    _sd_copies(by_run, add)
    _sd_times(Q, queue, add)


def _once(rows, key, file, add):
    out = {}
    for r in rows:
        _sd_identity(r, r[key], add)
        if r[key] in out:
            add("registered_once", "error", where_of(r), "run is listed more than once", {"line": r["_line"]})
        out.setdefault(r[key], r)
    for name in SD_RUNS:
        if name not in out:
            add("registered_once", "error", {"file": f"logs/sd27/{file}", "run": name}, "registered run is missing", {})
    return out


def _rank(v):
    s = np.sort(v)
    return (np.searchsorted(s, v, "left") + np.searchsorted(s, v, "right")) / 2


def _sd_copies(by_run, add):
    names = [n for n, rs in by_run.items() if len(rs) == 10]
    if len(names) < 6:
        return
    X = np.array([[num(r["test_exact"]) for r in by_run[n]] for n in names])
    if np.isnan(X).any():
        return
    D = X[:, None] - X[None]
    real = np.where(X > 100 / SUDOKU_SET, X, np.nan)  # a handful of solved puzzles can repeat by chance
    same = (np.abs(real[:, None] - real[None]) < 0.5 / SUDOKU_SET).sum(2)
    sd = D.std(axis=2)
    C = X - X.mean(1, keepdims=True)
    var = np.maximum((C ** 2).sum(1), 1e-12)
    slope = C @ C.T / var[None, :]  # row i explained by a scaled row j
    left = np.sqrt(np.maximum(var[:, None] - slope ** 2 * var[None, :], 0) / X.shape[1])
    iu = np.triu_indices(len(names), 1)
    typical = np.median(sd[iu])
    for i, j in zip(*iu):
        s = min(sd[i, j], max(left[i, j], left[j, i]))
        exact = s < 2e-4 and np.sqrt(var[i] / X.shape[1]) > 2e-3
        if same[i, j] >= 2 or exact or s < typical / 40:
            r = by_run[names[i]][0]
            add("copied_curve", "error" if same[i, j] >= 2 or exact else "warning",
                {**where_of(r, "test_exact"), "other_run": names[j]},
                "curves of two runs are the same" + ("" if same[i, j] >= 5 else " up to scale, offset, noise or edits"),
                {"equal_evaluations": int(same[i, j]), "sd_of_difference": float(f"{sd[i, j]:.2g}"),
                 "typical_sd": float(f"{typical:.2g}")})
        elif same[i, j] == 1 and abs(D[i, j, -1]) < 0.5 / SUDOKU_SET:
            add("copied_curve", "warning", {**where_of(by_run[names[i]][-1], "test_exact"), "other_run": names[j]},
                "two runs have the same final number of solved puzzles", {"value": float(X[i, -1])})
    _sd_shared(names, real, by_run, add)
    _sd_battery(names, X, by_run, add)
    for n, x in zip(names, X):
        rep = int((np.abs(np.diff(x[x > 100 / SUDOKU_SET])) < 0.5 / SUDOKU_SET).sum())
        if rep > 1 or (rep and abs(x[-1] - x[-2]) < 0.5 / SUDOKU_SET and 0.001 < x[-1] < 0.999):
            add("curve_shape", "error" if rep > 1 else "warning", where_of(by_run[n][0], "test_exact"),
                "consecutive evaluations have exactly the same value: looks forward-filled", {"repeats": rep})


def _sd_battery(names, X, by_run, add):
    """Shared stretches by the gap statistic, and logging transforms per arm."""
    C = np.round(X * SUDOKU_SET)
    for (i, j), ev in find_shared(C, (4, 5, 7, 10), 100, SUDOKU_SET - 100, 3000, 3).items():
        add("copied_curve", ev.pop("verdict"), {**where_of(by_run[names[i]][0], "test_exact"), "other_run": names[j]},
            "two runs share a stretch of the accuracy curve, several times closer than any other pair", ev)
    for rms, nxt, i, src, what in find_derived_fine(C):
        add("derived_curve", "error", where_of(by_run[names[i]][0], "test_exact"),
            f"the accuracy curve of this run is a function of other runs: {what}",
            {"sources": [names[s] for s in src], "rms_in_puzzles": round(rms, 2), "next_best_fit_of_any_other_run":
             round(nxt, 1)})
    arms = np.array([by_run[n][0]["arm"] for n in names])
    up = np.concatenate([np.zeros((len(C), 1), int), np.sign(np.diff(C, axis=1)).astype(int)], axis=1) + 1
    state = np.arange(C.shape[1])[None] * 3 + up  # chance rates by evaluation and direction of the last step
    check_groups([Channel("test_exact", C.astype(int), 100, SUDOKU_SET - 100, SUDOKU_SET - 100, state, fine=True)],
                 {a: ("arm", arms == a, np.zeros(len(arms), bool)) for a in sorted(set(arms))}, "logs/sd27/eval_long.csv", add)


def _sd_shared(names, X, by_run, add):
    """Stretches of 3, 4, 6 or 10 evaluations in which two runs are far closer than all other pairs."""
    n, T = X.shape
    iu = np.triu_indices(n, 1)
    D = np.nan_to_num(np.abs(X[iu[0]] - X[iu[1]]), nan=1.0)
    best: dict = {}
    for w in (3, 4, 6, 10):
        far = np.stack([D[:, s:s + w].max(1) for s in range(T - w + 1)])  # largest difference in the stretch
        m, s0 = far.min(0) + 1 / SUDOKU_SET, far.argmin(0)
        z = np.sort(m)
        lo, hi = 10, max(20, len(z) // 5)
        rate = min(np.log10(hi / lo) / max(np.log10(z[hi - 1] / z[lo - 1]), 1e-6), w)
        e = np.log10(lo) + rate * np.log10(m / z[lo - 1])
        for q in np.flatnonzero(e < -2):
            if e[q] < best.get(q, (0,))[0]:
                best[q] = (float(e[q]), w, int(s0[q]), float(m[q]), float(z[lo - 1]))
    for q, (e, w, s, m, usual) in sorted(best.items(), key=lambda x: x[1][0]):
        i, j = iu[0][q], iu[1][q]
        add("copied_curve", "error" if e < -4.5 else "warning",
            {**where_of(by_run[names[i]][s], "test_exact"), "other_run": names[j]},
            "two runs share a stretch of their curves: copied, or continued from the wrong run",
            {"evaluations": w, "from_step": int(SUDOKU_STEPS[s]), "largest_difference_in_puzzles": round(m * SUDOKU_SET - 1),
             "tenth_closest_pair": round(usual * SUDOKU_SET), "log10_expected_by_chance": round(e, 1)})
    for lag in range(1, 6):  # the same numbers at other steps
        same = np.zeros((n, n), int)
        for t in range(T - lag):
            same += np.abs(X[:, None, t + lag] - X[None, :, t]) < 0.5 / SUDOKU_SET
        for i, j in zip(*np.nonzero(same >= 2)):
            if i != j:
                add("copied_curve", "error", {**where_of(by_run[names[i]][0], "test_exact"), "other_run": names[j]},
                    f"exact values of another run recur {lag} evaluations later", {"values": int(same[i, j])})


def _sd_times(Q, queue, add):
    """If the launch times follow the queue, a run that does not is suspicious."""
    t = {}
    for n, r in Q.items():
        m = re.search(r"(\d{8})_(\d{6})", r["dir"])
        try:
            t[n] = datetime.strptime(m[1] + m[2], "%Y%m%d%H%M%S").timestamp()
        except (TypeError, ValueError):
            add("run_id", "warning", where_of(r, "dir"), "directory name holds no valid start time", {"dir": r["dir"]})
    names = [n for n in t if n in queue]
    if len(names) < 20:
        return
    a = _rank(np.array([t[n] for n in names]))
    b = _rank(np.array([queue[n] for n in names]))
    if np.corrcoef(a, b)[0, 1] < 0.9:
        return
    d = np.abs(a - b)
    for i in np.flatnonzero(d > max(12, 8 * np.median(d))):
        add("group_outlier", "warning", where_of(Q[names[i]], "dir"), "start time does not follow the queue order",
            {"rank_in_queue": int(b[i]), "rank_in_time": int(a[i])})
