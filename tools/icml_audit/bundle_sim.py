"""Simulated bundles and planted faults, used to measure the bundle checker.

Nothing here resembles a real result: every curve comes from a random generator whose
style (floor level, noise, speed, collapses, timing) is drawn anew for each bundle, so
that the checker is not tuned to one shape of log.
"""

from __future__ import annotations

import copy
import json
import string
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from . import bundle_claims as bc
from . import bundle_design as bd
from . import bundle_logs as bl
from .bundle_data import _codes, compose_power, cycle_types as _cycles, orders

DEFS = {
    "first_reach_step": "step of the first of the 25 evaluations with held-out exactness >= 0.9; null if none within "
                        "the 122050-step budget",
    "reach": "number of runs with a first-reach step",
    "n": "number of runs",
    "endpoint": "number of runs whose held-out exactness at the last evaluation (step 122050) is >= 0.9",
    "median_first_reach": "median first-reach step; '> 122050' when at least half of the runs never reach",
    "mean_endpoint_test": "mean over runs of held-out exactness at the last evaluation, as a fraction",
    "mean_endpoint_train": "the same for the training probe",
    "D": "NI16, NI1: TRM count minus g7 count over k=5,6,7 (NI*-K56: k=5,6; NI*-RET: endpoint counts); SCHED, ZLEG, "
         "ZLEG16, C16, C1: reference count minus w times arm count; ACTV: looped minus single-state; LR: lower-rate "
         "minus default",
    "tokens": "registered decision rules (preregistrations cc27, cx27, cu27, sd27)",
    "sudoku": "final held-out exact accuracy (step 65100), one value per run; two-sided rank-sum permutation test, "
              "200000 permutations, Holm over the three pairs, alpha 0.05",
}


@dataclass
class Bundle:
    rows: list
    ev: list
    per: list
    runs: list
    data: dict  # split -> {array name: array}
    info: dict  # split -> dataset.json
    jobs: dict  # file name -> text
    meta: dict
    claims: dict = field(default_factory=dict)
    ident: list = field(default_factory=lambda: ["<blank>"])

    def copy(self):
        return copy.deepcopy(self)

    def refresh(self):
        """Recompute derived columns of all rows and then the claims, as a consistent pipeline would."""
        for r in self.rows:
            rederive(r)
        self.reclaim()
        return self

    def reclaim(self):
        self.claims = make_claims(self.rows, self.runs)
        return self

    def find(self, label, k=None, seed=None):
        out = [r for r in self.rows if f"{r['bundle']}:{r['arm']}" == label and k in (None, int(r["k"]))
               and seed in (None, int(r["seed"]))]
        return out

    def write(self, root: Path) -> Path:
        root = Path(root)
        for c in ("cc27", "cx27", "cu27"):
            _table(root / f"logs/{c}/{c}_per_cell.csv", bl.COLUMNS, [r for r in self.rows if r["_cohort"] == c], ",")
        _table(root / "logs/sd27/eval_long.csv", bl.EVAL_COLS, self.ev, ",")
        _table(root / "logs/sd27/per_run.csv", bl.PER_COLS, self.per, ",")
        _table(root / "logs/sd27/runs.tsv", bl.RUN_COLS, self.runs, "\t")
        for split, arrs in self.data.items():
            d = root / "dataset/5" / split
            d.mkdir(parents=True, exist_ok=True)
            (d / "dataset.json").write_text(json.dumps(self.info[split], indent=2))
            for name, a in arrs.items():
                np.save(d / f"all__{name}.npy", a)
        (root / "dataset/identifiers.json").write_text(json.dumps(self.ident))
        (root / "jobs").mkdir(parents=True, exist_ok=True)
        for name, text in self.jobs.items():
            (root / "jobs" / name).write_text(text)
        (root / "claims.json").write_text(json.dumps(self.claims, indent=1))
        (root / "META.json").write_text(json.dumps(self.meta, indent=1))
        return root


def _table(path, cols, rows, sep):
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [sep.join(cols)] + [sep.join(str(r[c]) for c in cols) for r in rows]
    path.write_text("\n".join(lines) + "\n")


def curve(r, kind) -> np.ndarray:
    return np.array([float(r[c]) for c in (bl.TEST if kind == "test" else bl.TRAIN)])


def put(r, kind, v, raw=False) -> None:
    v = np.asarray(v, float)
    if not raw:
        v = np.clip(np.round(v * 512), 0, 512) / 512
    for c, x in zip(bl.TEST if kind == "test" else bl.TRAIN, v):
        r[c] = repr(float(x)).removesuffix(".0") if x in (0, 1) else repr(float(x))


def rederive(r) -> None:
    for f, v in bl.derived({"_test": curve(r, "test"), "_train": curve(r, "train")}).items():
        r[f] = str(v).removesuffix(".0")


def make_claims(rows, runs) -> dict:
    parsed = [r | {"_test": curve(r, "test"), "_train": curve(r, "train"), "_label": f"{r['bundle']}:{r['arm']}"}
              for r in rows]
    _, cells, totals, ok56 = bc.recompute_counts(parsed)
    for per_k in cells.values():
        for c in per_k.values():
            for f in ("mean_endpoint_test", "mean_endpoint_train"):
                c[f] = round(c[f], 6)
    keys = bc.recompute_keys(cells, totals, ok56)
    for name, e in keys.items():
        e.pop("_alt", None)
        if "_reading" in e:
            word, small = e.pop("_reading")
            tail = ":" + "|".join(sorted("".join(sorted(c, key="HPS".index)) for c in small)) if small else ""
            e["token"] = f"{name}-{word}{tail}"
    values = {a: [float(r["y"]) for r in runs if r["arm"] == a] for a in ("trm", "noz", "g7")}
    arms, pairs = bc.recompute_sudoku(values)
    for p in pairs.values():
        p["p"], p["p_holm"] = round(p["p"], 6), round(p["p_holm"], 6)
    return json.loads(json.dumps({"definitions": DEFS, "cells": cells, "totals": totals, "keys": keys,
                                  "sudoku": {"arms": arms, "pairs": pairs}}))


# ------------------------------------------------------------------------------ simulator
def _ids(rng, n):
    letters = np.array(list(string.ascii_lowercase + string.digits))
    return ["".join(rng.choice(letters, 8)) for _ in range(n)]


def sim_curves(rng, style, success, train_ok):
    """One (test, train) pair; ``style`` fixes the family of shapes for the whole bundle."""
    t = np.arange(25.0)
    rise = rng.uniform(*style["when"])
    if style["floor"] == "common":  # all unsolved runs get the same easy permutations right
        floor = (12 + rng.choice([-1, 0, 0, 0, 0, 1, 2], 25)) / 512
    elif style["floor"] == "zero":
        floor = rng.binomial(2, 0.15, 25) / 512.0
    elif style["floor"] == "sticky":
        lvl = rng.integers(2, 30)
        floor = (lvl + np.cumsum(rng.choice([-1, 0, 0, 0, 1], 25))).clip(0) / 512
    elif style["floor"] == "slow":
        floor = 0.01 + rng.uniform(0.02, 0.3) * (t / 24) ** 2 + rng.normal(0, 0.005, 25)
    else:
        floor = rng.uniform(0.005, 0.06) + rng.normal(0, rng.uniform(0.002, 0.012), 25)
    speed = rng.uniform(*style["speed"])
    s = 1 / (1 + np.exp(-(t - rise) / speed))
    if style["rough"]:  # irregular progress, different in every run
        s = 1 / (1 + np.exp(-(np.cumsum(rng.gamma(0.6, 1 / 0.6, 25)) - rise) / speed))
    top = 1 - rng.exponential(style["noise"], 25)
    test = floor * (1 - s) + top * s if success else floor
    if not success and rng.random() < style["partial"]:
        test = floor + rng.uniform(0.1, 0.8) * s * top
    fit = 1 - np.exp(-(t + 0.3) / rng.uniform(*style["fit"]))
    if style["rough"]:
        fit = 1 - np.exp(-np.cumsum(rng.gamma(0.7, 1 / 0.7, 25)) / rng.uniform(*style["fit"]))
    train = fit * (1 - rng.exponential(style["noise"], 25))
    if style["exact_top"]:
        train[fit > 0.985] = 1.0
        test[test > 0.99] = 1.0
    if not train_ok:
        train = np.minimum(train, rng.uniform(0.3, 0.9) + rng.normal(0, 0.01, 25))
    train = np.maximum(train, test - rng.uniform(0, 0.02, 25))
    for _ in range(rng.poisson(style["dips"])):
        i, f = rng.integers(5, 25), rng.uniform(0.2, 0.95)
        test[i] *= f
        train[i] *= f + (1 - f) * rng.random() * 0.7
    if success and rng.random() < style["collapse"]:
        test[rng.integers(15, 25):] *= rng.uniform(0.05, 0.9)
    return test, train


def simulate(seed: int) -> Bundle:
    rng = np.random.default_rng([seed, 77])
    style = {
        "floor": rng.choice(["noise", "zero", "sticky", "slow", "common"]), "when": rng.choice([(1, 6), (3, 22), (10, 30), (9, 10.5)]),
        "speed": rng.choice([(0.05, 0.4), (0.4, 1.2), (0.8, 3.0)]), "noise": rng.choice([0.0005, 0.003, 0.01]),
        "partial": rng.choice([0, 0.2, 0.6]), "fit": rng.choice([(0.1, 0.5), (0.5, 3)]),
        "exact_top": rng.random() < 0.5, "dips": rng.choice([0, 0.3, 1.0]), "collapse": rng.choice([0, 0.1, 0.3]),
    }
    style["rough"] = bool(rng.random() < 0.4)
    per_arm: dict = {}

    def style_of(label):
        """Arms differ in noise, in training speed and in whether they settle at exactly 1."""
        if label not in per_arm:
            quick = rng.lognormal(0, 0.3)
            per_arm[label] = {**style, "noise": style["noise"] * rng.lognormal(0, 0.5),
                              "fit": tuple(x * quick for x in style["fit"]),
                              "exact_top": style["exact_top"] != (rng.random() < 0.15)}
        return per_arm[label]
    world = rng.choice(["mixed", "arms", "ceiling", "floor"], p=[0.4, 0.4, 0.1, 0.1])
    rows = []
    slow = rng.random() < 0.4
    specs = [(a, k, s) for a in bd.ARMS.values() for k in a.ks for s in a.seeds]
    ids = iter(_ids(rng, 400))
    rate, fail_arm = {}, rng.choice([*bd.ARMS, "none", "none"])
    ds = {a: rng.uniform(1.5, 14) for a in bd.ARMS}
    base_time = rng.uniform(8000, 60000)

    def rate_of(label, k):
        if (label, k) not in rate:
            rate[label, k] = {"ceiling": rng.choice([1, 1, 0.9]), "floor": rng.choice([0, 0, 0.1]),
                              "mixed": rng.beta(0.7, 0.7)}.get(world, rng.choice([0, 0.2, 0.5, 0.9, 1]))
        return rate[label, k]

    def row(bundle, arm, cohort, halt, k, s, name, params, label, train_ok=True):
        r = {c: "" for c in bl.COLUMNS}
        test, train = sim_curves(rng, style_of(label), rng.random() < rate_of(label, k), train_ok)
        put(r, "test", test)
        put(r, "train", train)
        rt = base_time * rng.lognormal(0, 0.08) * (1.5 if halt == 16 else 1) * (rng.choice([1, 2.6]) if slow else 1)
        nd, note = 1, ""
        if rng.random() < 0.03:
            nd, note, rt = 2, "run-1: crashed at step 24410", rt * rng.uniform(0.05, 1)
        r |= dict(bundle=bundle, arm=arm, halt=str(halt), k=str(k), seed=str(s), run_name=name, run_id=next(ids),
                  status="ok", last_step=str(bd.BUDGET), n_evals_test="25", n_evals_train="25",
                  num_params=str(params), runtime_s=f"{rt:.6f}", eval_steps=";".join(map(str, bd.EVAL_STEPS)),
                  eval_save_ok="1", log_z_ok="1", n_dirs_for_name=str(nd), n_terminal_dirs="1",
                  nonterminal_attempts=note,
                  train_exact_accuracy_last=repr(float(np.clip(train[-1] + rng.normal(0, 0.002), 0, 1))),
                  train_steps_mean_ds="1.0" if halt == 1 else repr(float(np.clip(ds.get(label, 5) * rng.lognormal(
                      0, 0.1), 1.01, 16))), _cohort=cohort)
        rederive(r)
        return r
    for arm, stem, params in (("TRM", "base_a", bd.P8), ("g7", "base_b", bd.P12), ("singlez", "base_c", bd.P8)):
        for k in bd.K_F:
            for s in (1, 2, 3):
                twin = {"TRM": "R2:TRM", "g7": "R2:g7", "singlez": "R4:singlez"}[arm]
                rows.append(row("REF", arm, "cc27", 1, k, s, f"{stem}_k{k}_s{s}", params, twin))
    for a, k, s in specs:
        rows.append(row(*a.label.split(":"), a.cohort, a.halt, k, s, bd.run_name(a, k, s), a.params,
                        {"CU:S": "R3:g7s"}.get(a.label, a.label), a.label != fail_arm))
    if rng.random() < 0.5:
        rows = [rows[i] for i in rng.permutation(len(rows))]
    # Sudoku
    ev, per, runs = [], [], []
    level = {a: rng.uniform(0.1, 0.9) for a in bd.SD_ARMS}
    if rng.random() < 0.5:
        level = dict.fromkeys(level, rng.uniform(0.3, 0.8))
    spread, steps = rng.choice([0.01, 0.04, 0.08]), rng.uniform(3, 12)
    start, in_order = datetime(2026, 11, 20), rng.random() < 0.5
    for i, (name, (a, _, s)) in enumerate(bd.SD_RUNS.items()):
        final = np.clip(level[a.tag] + rng.normal(0, spread), 0.01, 0.99)
        v = final * (1 - np.exp(-np.arange(1, 11) / rng.uniform(0.5, 4))) + rng.normal(0, rng.uniform(.002, .02), 10)
        v = np.clip(np.round(v * bd.SUDOKU_SET), 1, bd.SUDOKU_SET - 1) / bd.SUDOKU_SET
        rid = next(ids)
        ev += [dict(run=name, arm=a.tag, seed=str(s), step=str(t), test_exact=repr(float(x)))
               for t, x in zip(bd.SUDOKU_STEPS, v)]
        per.append(dict(run=name, arm=a.tag, seed=str(s), wandb_id=rid, state="finished", n_evals="10",
                        final_test_exact=repr(float(v[-1])),
                        mean_train_steps=repr(float(np.clip(rng.normal(steps, 0.8), 1.1, 16))), num_params=str(a.params)))
        pos = 3 * (s - 101) + ["trm", "noz", "g7"].index(a.tag)
        when = start + timedelta(minutes=float(pos * 70 + rng.uniform(0, 60) if in_order else rng.uniform(0, 9000)))
        runs.append(dict(run_name=name, arm=a.tag, seed=str(s), status="ok", y=repr(float(v[-1])), step="65100",
                         dir=f"run-{when:%Y%m%d_%H%M%S}-{rid}", evals_done="10", final_ckpt="ckpt"))
    if rng.random() < 0.5:
        runs.sort(key=lambda r: (r["seed"], r["arm"]))
    order = bd.launch_order()
    jobs = {}
    for i, name in enumerate(order):
        a, k, s = bd.ALL_RUNS[name]
        file = f"0722b9_{i - 281:03d}_{name}.job" if name.startswith("sd27") else f"{i + 1:04d}_{name}.job"
        jobs[file] = bd.job_text(a, k, s)
    data, info = sim_dataset(42 if rng.random() < 0.3 else int(rng.integers(10 ** 9)))
    b = Bundle(rows, ev, per, runs, data, info, jobs, json.loads(json.dumps(bd.expected_meta())))
    return b.reclaim()


def draw(rng, count, k, seen=None, keep=None):
    seen, out = set() if seen is None else seen, []
    while len(out) < count:
        block = np.stack([rng.permutation(bd.N) for _ in range(1000)])
        good = keep(orders(block)) if keep else orders(block) > k
        for p, c, g in zip(block, _codes(block).tolist(), good):
            if g and c not in seen and len(out) < count:
                seen.add(c)
                out.append(p)
    return np.stack(out)


def pack(p, k=5, labels=None):
    n = len(p)
    pad = np.zeros((n, 1), dtype=np.int32)
    lab = compose_power(p, k) if labels is None else labels
    return {"inputs": np.hstack([p + 1, pad]).astype(np.int32), "labels": np.hstack([lab + 1, pad]).astype(np.int32),
            "puzzle_identifiers": np.zeros(n, np.int32), "puzzle_indices": np.arange(n + 1, dtype=np.int32),
            "group_indices": np.arange(n + 1, dtype=np.int32)}


def sim_dataset(seed, k=5):
    p = draw(np.random.default_rng(seed), 6000, k)
    parts = {"train": p[:5000], "test": p[5000:]}
    info = {s: {"pad_id": 0, "ignore_label_id": 0, "blank_identifier_id": 0, "vocab_size": 11, "seq_len": 11,
                "num_puzzle_identifiers": 1, "total_groups": len(q), "mean_puzzle_examples": 1.0,
                "total_puzzles": len(q), "sets": ["all"]} for s, q in parts.items()}
    return {s: pack(q, k) for s, q in parts.items()}, info


# ------------------------------------------------------------------------------ planted faults
FAULTS: dict = {}


def fault(fn):
    """Register ``fn(bundle, rng)``. It edits the bundle and returns a description, or None if not possible."""
    FAULTS[fn.__name__] = fn
    return fn


def _live(b):
    return [r for r in b.rows if r["bundle"] != "REF"]


def _pick(rng, seq):
    seq = list(seq)
    return seq[int(rng.integers(len(seq)))] if seq else None


def _reached(b, want=True):
    return [r for r in _live(b) if (curve(r, "test").max() >= 0.9) == want]


# -- claims only
def _claims_cell(b, rng):
    a = _pick(rng, b.claims["cells"])
    k = _pick(rng, b.claims["cells"][a])
    return a, k, b.claims["cells"][a][k]


@fault
def claim_mean_digit(b, rng):
    a, k, c = _claims_cell(b, rng)
    f = _pick(rng, ["mean_endpoint_test", "mean_endpoint_train"])
    c[f] = round(c[f] + 1e-6 * _pick(rng, [-1, 1, 3]), 6)
    return f"{a} k={k} {f}"


@fault
def claim_mean_swapped_digits(b, rng):
    for _ in range(50):
        a, k, c = _claims_cell(b, rng)
        s = f"{c['mean_endpoint_test']:.6f}"
        t = s[:4] + s[5] + s[4] + s[6:]
        if s != t:
            c["mean_endpoint_test"] = float(t)
            return f"{a} k={k}"


@fault
def claim_mean_percent(b, rng):
    a, k, c = _claims_cell(b, rng)
    c["mean_endpoint_test"] = round(100 * c["mean_endpoint_test"], 6)
    return f"{a} k={k}"


@fault
def claim_mean_best_instead_of_last(b, rng):
    for _ in range(80):
        a, k, c = _claims_cell(b, rng)
        v = round(float(np.mean([curve(r, "test").max() for r in b.find(a, int(k))])), 6)
        if v != c["mean_endpoint_test"]:
            c["mean_endpoint_test"] = v
            return f"{a} k={k}"


@fault
def claim_means_exchanged(b, rng):
    a, k, c = _claims_cell(b, rng)
    if c["mean_endpoint_test"] == c["mean_endpoint_train"]:
        return None
    c["mean_endpoint_test"], c["mean_endpoint_train"] = c["mean_endpoint_train"], c["mean_endpoint_test"]
    return f"{a} k={k}"


@fault
def claim_reach_plus_one(b, rng):
    a, k, c = _claims_cell(b, rng)
    c["reach"] += 1 if c["reach"] < c["n"] else -1
    return f"{a} k={k}"


@fault
def claim_first_step_shifted(b, rng):
    hits = [(c["first_reach_step"], s) for v in b.claims["cells"].values() for c in v.values()
            for s, x in c["first_reach_step"].items() if x is not None]
    if not hits:
        return None
    d, s = _pick(rng, hits)
    d[s] += _pick(rng, [-4882, 4882])
    return f"seed {s}"


@fault
def claim_first_step_off_grid(b, rng):
    hits = [(c["first_reach_step"], s) for v in b.claims["cells"].values() for c in v.values()
            for s, x in c["first_reach_step"].items() if x is not None]
    if not hits:
        return None
    d, s = _pick(rng, hits)
    d[s] += 1
    return f"seed {s}"


@fault
def claim_first_steps_of_two_seeds_swapped(b, rng):
    for _ in range(100):
        a, k, c = _claims_cell(b, rng)
        d = c["first_reach_step"]
        x, y = rng.choice(list(d), 2, replace=False)
        if d[x] != d[y]:
            d[x], d[y] = d[y], d[x]
            return f"{a} k={k} {x},{y}"


@fault
def claim_null_becomes_budget(b, rng):
    for _ in range(100):
        a, k, c = _claims_cell(b, rng)
        for s, x in c["first_reach_step"].items():
            if x is None:
                c["first_reach_step"][s] = bd.BUDGET
                return f"{a} k={k} {s}"


@fault
def claim_median_ignores_censored(b, rng):
    for _ in range(100):
        a, k, c = _claims_cell(b, rng)
        v = [x for x in c["first_reach_step"].values() if x is not None]
        if v and float(np.median(v)) != c["median_first_reach"]:
            c["median_first_reach"] = int(np.median(v))
            return f"{a} k={k}"


@fault
def claim_total_includes_k3(b, rng):
    c, t = b.claims["cells"]["R3:g7s"]["3"], b.claims["totals"]["R3:g7s"]
    t["n"] += c["n"]
    t["reach"] += c["reach"]
    return "R3:g7s"


@fault
def claim_train_ok_threshold(b, rng):
    a = _pick(rng, b.claims["totals"])
    b.claims["totals"][a]["train_ok_runs"] -= 1
    return a


@fault
def claim_sign_flipped(b, rng):
    keys = [k for k, e in b.claims["keys"].items() if e.get("D")]
    k = _pick(rng, keys)
    if k:
        b.claims["keys"][k]["D"] *= -1
    return k


@fault
def claim_weight_forgotten(b, rng):
    keys = [k for k, e in b.claims["keys"].items() if "ref" in e and e["arm"]]
    k = _pick(rng, keys)
    if k:
        e = b.claims["keys"][k]
        e["D"] = e["ref"] - e["arm"]
    return k


@fault
def claim_arms_exchanged(b, rng):
    for k in ("NI16", "NI1", "NI16-K56", "NI1-RET"):
        e = b.claims["keys"][k]
        if e["TRM"] != e["g7"]:
            e["TRM"], e["g7"] = e["g7"], e["TRM"]
            return k


@fault
def claim_token_changed(b, rng):
    other = {"DROP": "INC", "INC": "HOLD", "HOLD": "INC", "FLOOR": "INC", "NODROP": "INC"}
    k = _pick(rng, [k for k in b.claims["keys"] if k[0] in "CZ"])
    e = b.claims["keys"][k]
    p, w = e["token"].split("-")[:2]
    e["token"] = f"{p}-{other[w]}"
    return k


@fault
def claim_trainfail_dropped(b, rng):
    k = _pick(rng, [k for k, e in b.claims["keys"].items() if "TRAINFAIL" in e["token"]])
    if k:
        b.claims["keys"][k]["token"] = b.claims["keys"][k]["token"].replace("-TRAINFAIL", "")
    return k


@fault
def claim_reading_changed(b, rng):
    k = _pick(rng, ["RD16", "RD1"])
    t = b.claims["keys"][k]["token"]
    b.claims["keys"][k]["token"] = f"{k}-NODROP" if not t.endswith("NODROP") else f"{k}-NOID-INC"
    return k


@fault
def claim_p_one_sided(b, rng):
    q = _pick(rng, bc.PAIRS)
    b.claims["sudoku"]["pairs"][q]["p"] = round(b.claims["sudoku"]["pairs"][q]["p"] / 2, 6)
    return q


@fault
def claim_p_uncorrected(b, rng):
    for q, e in b.claims["sudoku"]["pairs"].items():
        if e["p_holm"] != e["p"]:
            e["p_holm"] = e["p"]
            return q


@fault
def claim_p_bonferroni(b, rng):
    for e in b.claims["sudoku"]["pairs"].values():
        v = round(min(1, 3 * e["p"]), 6)
        if v != e["p_holm"]:
            e["p_holm"] = v
            return "one pair"


@fault
def claim_sudoku_direction(b, rng):
    for q, e in b.claims["sudoku"]["pairs"].items():
        if e["token"] != "INC":
            e["token"] = e["token"].translate(str.maketrans("<>", "><"))
            return q


@fault
def claim_sudoku_diff_sign(b, rng):
    q = _pick(rng, bc.PAIRS)
    e = b.claims["sudoku"]["pairs"][q]
    if not e["mean_diff"]:
        return None
    e["mean_diff"] *= -1
    return q


@fault
def claim_sudoku_median_is_mean(b, rng):
    for a, e in b.claims["sudoku"]["arms"].items():
        if e["median"] != e["mean"]:
            e["median"] = e["mean"]
            return a


@fault
def claim_definition_strict(b, rng):
    b.claims["definitions"] = dict(b.claims["definitions"])
    k = _pick(rng, ["first_reach_step", "endpoint"])
    b.claims["definitions"][k] = b.claims["definitions"][k].replace(">= 0.9", "> 0.9")
    return k


@fault
def claim_definition_one_sided(b, rng):
    b.claims["definitions"] = dict(b.claims["definitions"])
    b.claims["definitions"]["sudoku"] = b.claims["definitions"]["sudoku"].replace("two-sided", "one-sided")
    return "sudoku"


@fault
def claim_run_left_out(b, rng):
    """One non-reaching run silently dropped from a cell, everything downstream recomputed."""
    bad = [r for r in _reached(b, False)]
    r = _pick(rng, bad)
    if r is None:
        return None
    b.claims = make_claims([x for x in b.rows if x is not r], b.runs)
    return r["run_name"]


@fault
def claim_threshold_085(b, rng):
    old, keep = b.claims, bc.THRESHOLD
    try:
        bl.THRESHOLD = bc.THRESHOLD = 0.85
        orig = bc.cell_stats
        bc.cell_stats = lambda rows, thr=0.85, strict=False: orig(rows, thr, strict)
        b.reclaim()
    finally:
        bc.cell_stats, bl.THRESHOLD, bc.THRESHOLD = orig, keep, keep
    return "all cells" if b.claims != old else None


@fault
def claim_threshold_strict(b, rng):
    old, orig = b.claims, bc.cell_stats
    r = _pick(rng, [r for r in _reached(b) if curve(r, "test")[0] < 0.9])
    if r is None:
        return None
    v = curve(r, "test")
    v[int(np.argmax(v >= 0.9))] = 461 / 512  # smallest value that counts under >= is above 0.9: no exact tie exists
    put(r, "test", v)
    b.refresh()
    old = b.claims
    try:
        bc.cell_stats = lambda rows, thr=0.9, strict=False: orig(rows, 0.901, True)
        b.reclaim()
    finally:
        bc.cell_stats = orig
    return "boundary run" if b.claims != old else None


# -- logs, claims recomputed so that both agree
@fault
def log_copied_run(b, rng):
    x, y = rng.choice(len(_live(b)), 2, replace=False)
    x, y = _live(b)[x], _live(b)[y]
    for kind in ("test", "train"):
        put(y, kind, curve(x, kind))
    b.refresh()
    return f"{x['run_name']} -> {y['run_name']}"


@fault
def log_copied_test_only(b, rng):
    x, y = rng.choice(len(_live(b)), 2, replace=False)
    x, y = _live(b)[x], _live(b)[y]
    put(y, "test", curve(x, "test"))
    b.refresh()
    return f"{x['run_name']} -> {y['run_name']}"


@fault
def log_copied_with_noise(b, rng):
    x, y = rng.choice(len(_live(b)), 2, replace=False)
    x, y = _live(b)[x], _live(b)[y]
    for kind in ("test", "train"):
        put(y, kind, curve(x, kind) + rng.integers(-1, 2, 25) / 512)
    b.refresh()
    return f"{x['run_name']} -> {y['run_name']}"


@fault
def log_copied_with_more_noise(b, rng):
    x, y = rng.choice(len(_live(b)), 2, replace=False)
    x, y = _live(b)[x], _live(b)[y]
    for kind in ("test", "train"):
        put(y, kind, curve(x, kind) + rng.integers(-2, 3, 25) / 512)
    b.refresh()
    return f"{x['run_name']} -> {y['run_name']}"


@fault
def log_copied_solved_run_with_noise(b, rng):
    """The case that matters most: an unsolved run replaced by a disguised solved one."""
    x, y = _pick(rng, _reached(b)), _pick(rng, _reached(b, False))
    if x is None or y is None or x["bundle"] == y["bundle"] == "REF":
        return None
    for kind in ("test", "train"):
        put(y, kind, curve(x, kind) + np.round(rng.normal(0, 1, 25)) / 512)
    b.refresh()
    return f"{x['run_name']} -> {y['run_name']}"


@fault
def log_copied_noise_and_edits(b, rng):
    x, y = rng.choice(len(_live(b)), 2, replace=False)
    x, y = _live(b)[x], _live(b)[y]
    for kind in ("test", "train"):
        v = curve(x, kind) + rng.integers(-1, 2, 25) / 512
        i = rng.integers(25)
        v[i] = np.clip(v[i] + rng.choice([-1, 1]) * 0.03, 0, 1)
        put(y, kind, v)
    b.refresh()
    return f"{x['run_name']} -> {y['run_name']}"


def _far_pair(b, rng, informative=True):
    """Donor and receiver from different cohorts or halts; the donor's held-out curve is not flat."""
    for _ in range(200):
        x, y = _pick(rng, _live(b)), _pick(rng, _live(b))
        c = np.round(curve(x, "test") * 512)
        moving = ((np.abs(np.diff(c)) >= 2) & (c[1:] < 500) & (c[1:] > 3)).sum()
        if (x["_cohort"], x["halt"]) != (y["_cohort"], y["halt"]) and (moving >= 6 or not informative):
            return x, y
    return None


@fault
def log_copied_across_cohorts_with_noise(b, rng):
    p = _far_pair(b, rng)
    if p is None:
        return None
    x, y = p
    for kind in ("test", "train"):
        put(y, kind, curve(x, kind) + np.round(rng.normal(0, 1.2, 25)) / 512)
    b.refresh()
    return f"{x['run_name']} -> {y['run_name']}"


def _resume(b, rng, noise):
    p = _far_pair(b, rng)
    if p is None:
        return None
    x, y = p
    c = np.round(curve(x, "test") * 512)
    moving = np.flatnonzero((np.abs(np.diff(c)) >= 2) & (c[1:] < 500) & (c[1:] > 3)) + 1
    s = int(rng.integers(1, max(2, moving[-6] + 1)))  # at least six moving values are shared
    for kind in ("test", "train"):
        u, v = curve(x, kind), curve(y, kind)
        v[s:] = u[s:] + (np.round(rng.normal(0, 0.8, 25 - s)) / 512 if noise else 0)
        put(y, kind, v)
    b.refresh()
    return f"{x['run_name']} -> {y['run_name']} (from {s})"


@fault
def log_resumed_from_other_run(b, rng):
    return _resume(b, rng, False)


@fault
def log_resumed_from_other_run_with_noise(b, rng):
    return _resume(b, rng, True)


@fault
def log_copied_shifted(b, rng):
    x, y = rng.choice(len(_live(b)), 2, replace=False)
    x, y = _live(b)[x], _live(b)[y]
    for kind in ("test", "train"):
        v = curve(x, kind)
        put(y, kind, np.r_[v[1:], v[-1]])
    b.refresh()
    return f"{x['run_name']} -> {y['run_name']}"


@fault
def log_reference_run_reused(b, rng):
    ref = _pick(rng, [r for r in b.rows if r["bundle"] == "REF"])
    lab = {"TRM": "R2:TRM", "g7": "R2:g7", "singlez": "R4:singlez"}[ref["arm"]]
    y = _pick(rng, b.find(lab, int(ref["k"])))
    for kind in ("test", "train"):
        put(y, kind, curve(ref, kind))
    b.refresh()
    return f"{ref['run_name']} -> {y['run_name']}"


@fault
def log_same_run_id(b, rng):
    x, y = rng.choice(len(_live(b)), 2, replace=False)
    _live(b)[y]["run_id"] = _live(b)[x]["run_id"]
    return "two rows"


@fault
def log_run_missing(b, rng):
    r = _pick(rng, _live(b))
    b.rows = [x for x in b.rows if x is not r]
    b.refresh()
    return r["run_name"]


@fault
def log_run_twice(b, rng):
    r = _pick(rng, _live(b))
    b.rows.append(dict(r, run_id="zz9zz9zz"))
    b.refresh()
    return r["run_name"]


@fault
def log_arms_relabelled(b, rng):
    """Labels of two arms exchanged for one (k, seed), run names left as they were."""
    k, s = _pick(rng, bd.K_F), _pick(rng, range(21, 36))
    x, y = b.find("R1:TRM", k, s)[0], b.find("R1:g7", k, s)[0]
    x["arm"], y["arm"] = y["arm"], x["arm"]
    b.refresh()
    return f"k={k} seed={s}"


@fault
def log_arms_relabelled_with_names(b, rng):
    k, s = _pick(rng, bd.K_F), _pick(rng, range(21, 36))
    x, y = b.find("R1:TRM", k, s)[0], b.find("R1:g7", k, s)[0]
    for f in ("arm", "run_name"):
        x[f], y[f] = y[f], x[f]
    b.refresh()
    return f"k={k} seed={s}"


@fault
def log_halts_relabelled(b, rng):
    k = _pick(rng, bd.K_F)
    x, y = _pick(rng, b.find("R4:singlez", k)), _pick(rng, b.find("X5:singlez", k))
    for f in ("bundle", "halt", "seed", "run_name", "_cohort"):
        x[f], y[f] = y[f], x[f]
    b.refresh()
    return f"k={k}"


@fault
def log_same_params_arms_swapped(b, rng):
    """Complete exchange between arms of equal size: only a naming trace could show it."""
    k = _pick(rng, bd.K_F)
    x, y = _pick(rng, b.find("XF:H", k)), _pick(rng, b.find("XF:HP", k))
    for kind in ("test", "train"):
        u, v = curve(x, kind), curve(y, kind)
        put(x, kind, v)
        put(y, kind, u)
    if np.array_equal(curve(x, "test"), curve(y, "test")):
        return None
    b.refresh()
    return f"k={k}"


@fault
def log_seeds_swapped(b, rng):
    k = _pick(rng, bd.K_F)
    x, y = rng.choice(b.find("R1:TRM", k), 2, replace=False)
    x["seed"], y["seed"] = y["seed"], x["seed"]
    b.refresh()
    return f"k={k}"


@fault
def log_k_relabelled(b, rng):
    s = _pick(rng, range(21, 36))
    x, y = b.find("R1:g7", 5, s)[0], b.find("R1:g7", 6, s)[0]
    x["k"], y["k"] = "6", "5"
    b.refresh()
    return f"seed={s}"


@fault
def log_seed_not_registered(b, rng):
    r = _pick(rng, b.find("R2:TRM"))
    old, r["seed"] = r["seed"], "47"
    r["run_name"] = r["run_name"].replace(f"_s{old}", "_s47")
    b.refresh()
    return r["run_name"]


@fault
def log_test_train_swapped(b, rng):
    r = _pick(rng, [r for r in _live(b) if curve(r, "train")[3:].mean() - curve(r, "test")[3:].mean() > 0.4])
    if r is None:
        return None
    t, u = curve(r, "test"), curve(r, "train")
    put(r, "test", u)
    put(r, "train", t)
    b.refresh()
    return r["run_name"]


@fault
def log_test_is_train(b, rng):
    r = _pick(rng, _live(b))
    put(r, "test", curve(r, "train"))
    b.refresh()
    return r["run_name"]


@fault
def log_percent(b, rng):
    r = _pick(rng, _live(b))
    v = curve(r, "test") * 100
    put(r, "test", v, raw=True)
    b.refresh()
    return r["run_name"]


@fault
def log_rounded(b, rng):
    r = _pick(rng, _reached(b, False))
    if r is None:
        return None
    put(r, "test", np.round(curve(r, "test"), 3), raw=True)
    b.refresh()
    return r["run_name"]


@fault
def log_one_value_edited(b, rng):
    r = _pick(rng, _live(b))
    v = curve(r, "test")
    i = int(rng.integers(25))
    v[i] = round(float(np.clip(v[i] + 0.0731, 0.01, 0.973)), 4)
    put(r, "test", v, raw=True)
    b.refresh()
    return r["run_name"]


@fault
def log_smaller_eval_set(b, rng):
    r = _pick(rng, _reached(b, False))
    if r is None:
        return None
    for kind in ("test", "train"):
        put(r, kind, np.round(curve(r, kind) * 128) / 128)
    b.refresh()
    return r["run_name"]


@fault
def log_reversed(b, rng):
    r = _pick(rng, _reached(b))
    if r is None or curve(r, "test")[-1] < 0.9:
        return None
    for kind in ("test", "train"):
        put(r, kind, curve(r, kind)[::-1])
    b.refresh()
    return r["run_name"]


@fault
def log_last_eval_from_previous(b, rng):
    """Final evaluation replaced by the best one, in curve and derived columns."""
    r = _pick(rng, [r for r in _reached(b) if curve(r, "test")[-1] < 0.9])
    if r is None:
        return None
    v = curve(r, "test")
    v[-1] = v.max()
    put(r, "test", v)
    b.refresh()
    return r["run_name"]


@fault
def log_curve_edited_columns_not(b, rng):
    r = _pick(rng, _reached(b, False))
    if r is None:
        return None
    v = curve(r, "test")
    v[int(rng.integers(20, 24)):] = 475 / 512
    put(r, "test", v)
    b.reclaim()
    return r["run_name"]


@fault
def log_forward_filled(b, rng):
    r = _pick(rng, _reached(b, False))
    if r is None:
        return None
    for kind in ("test", "train"):
        v = curve(r, kind)
        v[16:] = v[15]
        put(r, kind, v)
    b.refresh()
    return r["run_name"]


@fault
def log_running_maximum(b, rng):
    r = _pick(rng, _live(b))
    v = curve(r, "test")
    if np.array_equal(v, np.maximum.accumulate(v)):
        return None
    put(r, "test", np.maximum.accumulate(v))
    b.refresh()
    return r["run_name"]


@fault
def log_run_not_finished(b, rng):
    r = _pick(rng, _live(b))
    r["last_step"], r["n_evals_test"], r["n_evals_train"] = "117168", "24", "24"
    return r["run_name"]


@fault
def log_status_crashed(b, rng):
    r = _pick(rng, _live(b))
    r["status"] = "crashed"
    return r["run_name"]


@fault
def log_eval_grid(b, rng):
    r = _pick(rng, _live(b))
    s = r["eval_steps"].split(";")
    i = int(rng.integers(24))
    s[i], s[i + 1] = s[i + 1], s[i]
    r["eval_steps"] = ";".join(s)
    return r["run_name"]


@fault
def log_eval_grid_other_interval(b, rng):
    r = _pick(rng, _live(b))
    r["eval_steps"] = ";".join(str(4883 * i) for i in range(1, 26))
    return r["run_name"]


@fault
def log_tau_off_by_one(b, rng):
    r = _pick(rng, _reached(b))
    if r is None:
        return None
    r["tau"] = str(int(r["tau"]) - 4882)
    return r["run_name"]


@fault
def log_retain_wrong(b, rng):
    r = _pick(rng, _live(b))
    r["retain"] = "0" if r["retain"] == "1" else "1"
    return r["run_name"]


@fault
def log_train_last_wrong(b, rng):
    r = _pick(rng, _live(b))
    v = curve(r, "train")
    if v[-1] == v[-2]:
        return None
    r["train_last"] = repr(float(v[-2]))
    return r["run_name"]


@fault
def log_num_params(b, rng):
    r = _pick(rng, _live(b))
    r["num_params"] = str(bd.P8 + bd.P12 - int(r["num_params"]))
    return r["run_name"]


@fault
def log_runtime_hours(b, rng):
    r = _pick(rng, _live(b))
    r["runtime_s"] = repr(float(r["runtime_s"]) / 3600)
    return r["run_name"]


@fault
def log_halt_steps(b, rng):
    r = _pick(rng, _live(b))
    r["train_steps_mean_ds"] = "1.0" if r["halt"] == "16" else "3.214"
    return r["run_name"]


@fault
def log_reach_from_other_threshold(b, rng):
    r = _pick(rng, [r for r in _reached(b, False) if curve(r, "test").max() > 0.05])
    if r is None:
        return None
    r["reach"], r["tau_censored"] = "1", "0"
    return r["run_name"]


@fault
def log_eval_values_swapped(b, rng):
    """Two neighbouring evaluations of a run exchanged in both curves."""
    r = _pick(rng, _reached(b))
    if r is None:
        return None
    i = int(rng.integers(1, 23))
    old = curve(r, "test").copy()
    for kind in ("test", "train"):
        v = curve(r, kind)
        v[[i, i + 1]] = v[[i + 1, i]]
        put(r, kind, v)
    if np.array_equal(old, curve(r, "test")):
        return None
    b.refresh()
    return r["run_name"]


@fault
def log_isolated_spike(b, rng):
    r = _pick(rng, _reached(b, False))
    if r is None:
        return None
    v = curve(r, "test")
    i = int(rng.integers(5, 20))
    if v[i - 1:i + 2].max() > 0.4:
        return None
    v[i] = 470 / 512
    put(r, "test", v)
    b.refresh()
    return r["run_name"]


@fault
def log_reference_relabelled(b, rng):
    x = _pick(rng, [r for r in b.rows if r["bundle"] == "REF" and r["arm"] == "TRM"])
    y = [r for r in b.rows if r["bundle"] == "REF" and r["arm"] == "singlez" and r["k"] == x["k"]
         and r["seed"] == x["seed"]][0]
    x["arm"], y["arm"] = y["arm"], x["arm"]
    return x["run_name"]


# -- Sudoku logs
@fault
def sd_y_not_last(b, rng):
    r = _pick(rng, b.runs)
    r["y"] = [e for e in b.ev if e["run"] == r["run_name"]][-2]["test_exact"]
    b.reclaim()
    return r["run_name"]


@fault
def sd_y_best(b, rng):
    for r in b.runs:
        best = max((float(e["test_exact"]) for e in b.ev if e["run"] == r["run_name"]))
        r["y"] = repr(best)
    b.reclaim()
    return "all runs"


@fault
def sd_y_consistent_but_eval_long(b, rng):
    r = _pick(rng, b.runs)
    v = repr(round((float(r["y"]) * 0.97) * bd.SUDOKU_SET) / bd.SUDOKU_SET)
    r["y"] = v
    next(p for p in b.per if p["run"] == r["run_name"])["final_test_exact"] = v
    b.reclaim()
    return r["run_name"]


@fault
def sd_arms_relabelled(b, rng):
    s = str(_pick(rng, bd.SD_SEEDS))
    x, y = (next(r for r in b.runs if r["arm"] == a and r["seed"] == s) for a in ("trm", "noz"))
    x["arm"], y["arm"] = "noz", "trm"
    b.reclaim()
    return f"seed {s}"


@fault
def sd_values_swapped_in_runs(b, rng):
    s = str(_pick(rng, bd.SD_SEEDS))
    x, y = (next(r for r in b.runs if r["arm"] == a and r["seed"] == s) for a in ("trm", "g7"))
    x["y"], y["y"] = y["y"], x["y"]
    b.reclaim()
    return f"seed {s}"


@fault
def sd_dirs_swapped(b, rng):
    x, y = rng.choice(b.runs, 2, replace=False)
    x["dir"], y["dir"] = y["dir"], x["dir"]
    return x["run_name"]


@fault
def sd_curve_copied(b, rng):
    names = rng.choice(list(bd.SD_RUNS), 2, replace=False)
    for x, y in zip([e for e in b.ev if e["run"] == names[0]], [e for e in b.ev if e["run"] == names[1]]):
        y["test_exact"] = x["test_exact"]
    _sd_sync(b)
    return " -> ".join(names)


@fault
def sd_curve_copied_offset(b, rng):
    names = rng.choice(list(bd.SD_RUNS), 2, replace=False)
    for x, y in zip([e for e in b.ev if e["run"] == names[0]], [e for e in b.ev if e["run"] == names[1]]):
        n = float(x["test_exact"]) * bd.SUDOKU_SET * 0.97 + rng.integers(-20, 21)
        y["test_exact"] = repr(float(max(round(n), 1) / bd.SUDOKU_SET))
    _sd_sync(b)
    return " -> ".join(names)


def _sd_sync(b):
    last = {e["run"]: e["test_exact"] for e in b.ev if e["step"] == "65100"}
    for r in b.runs:
        r["y"] = last[r["run_name"]]
    for p in b.per:
        p["final_test_exact"] = last[p["run"]]
    b.reclaim()


@fault
def sd_resumed_from_other_run(b, rng):
    names, s = rng.choice(list(bd.SD_RUNS), 2, replace=False), int(rng.integers(3, 8))
    for i, (x, y) in enumerate(zip([e for e in b.ev if e["run"] == names[0]], [e for e in b.ev if e["run"] == names[1]])):
        if i >= s:
            y["test_exact"] = x["test_exact"]
    _sd_sync(b)
    return " -> ".join(names)


@fault
def sd_curve_copied_with_noise(b, rng):
    names = rng.choice(list(bd.SD_RUNS), 2, replace=False)
    for x, y in zip([e for e in b.ev if e["run"] == names[0]], [e for e in b.ev if e["run"] == names[1]]):
        n = float(x["test_exact"]) * bd.SUDOKU_SET + rng.integers(-40, 41)
        y["test_exact"] = repr(float(min(max(round(n), 1), bd.SUDOKU_SET) / bd.SUDOKU_SET))
    _sd_sync(b)
    return " -> ".join(names)


@fault
def sd_steps_out_of_order(b, rng):
    i = 10 * int(rng.integers(45)) + int(rng.integers(8))
    b.ev[i]["step"], b.ev[i + 1]["step"] = b.ev[i + 1]["step"], b.ev[i]["step"]
    return b.ev[i]["run"]


@fault
def sd_rounded(b, rng):
    r = _pick(rng, b.runs)
    for e in b.ev:
        if e["run"] == r["run_name"]:
            e["test_exact"] = repr(round(float(e["test_exact"]), 4))
    _sd_sync(b)
    return r["run_name"]


@fault
def sd_run_dropped_everywhere(b, rng):
    n = _pick(rng, bd.SD_RUNS)
    b.ev = [e for e in b.ev if e["run"] != n]
    b.per = [e for e in b.per if e["run"] != n]
    b.runs = [e for e in b.runs if e["run_name"] != n]
    b.reclaim()
    return n


@fault
def sd_wrong_step(b, rng):
    r = _pick(rng, b.runs)
    r["step"] = "58590"
    return r["run_name"]


@fault
def sd_halt_one(b, rng):
    r = _pick(rng, b.per)
    r["mean_train_steps"] = "1.0"
    return r["run"]


@fault
def sd_percent(b, rng):
    for r in b.runs:
        r["y"] = repr(float(r["y"]) * 100)
    b.reclaim()
    return "runs.tsv"


# -- dataset
def _perms(b, s):
    return b.data[s]["inputs"][:, :10].astype(np.int64) - 1


def _put(b, s, i, p, k=5):
    q = pack(np.atleast_2d(p), k)
    b.data[s]["inputs"][i], b.data[s]["labels"][i] = q["inputs"], q["labels"]


@fault
def data_label_wrong_power(b, rng):
    i = rng.choice(5000, 3, replace=False)
    b.data["train"]["labels"][i, :10] = compose_power(_perms(b, "train")[i], 4) + 1
    return f"rows {i}"


@fault
def data_label_all_power6(b, rng):
    b.data["test"]["labels"][:, :10] = compose_power(_perms(b, "test"), 6) + 1
    return "test"


@fault
def data_label_inverse(b, rng):
    i = int(rng.integers(1000))
    old = b.data["test"]["labels"][i, :10].copy()
    b.data["test"]["labels"][i, :10] = compose_power(np.argsort(_perms(b, "test")[i:i + 1], 1), 5) + 1
    if (old == b.data["test"]["labels"][i, :10]).all():  # order divides 10: both labels are the same
        return None
    return f"row {i}"


@fault
def data_label_transposed_entries(b, rng):
    i, (x, y) = int(rng.integers(5000)), rng.choice(10, 2, replace=False)
    a = b.data["train"]["labels"]
    a[i, x], a[i, y] = int(a[i, y]), int(a[i, x])
    return f"row {i}"


@fault
def data_labels_shifted(b, rng):
    b.data["test"]["labels"] = np.roll(b.data["test"]["labels"], 1, axis=0)
    return "test"


@fault
def data_not_permutation(b, rng):
    i = int(rng.integers(5000))
    b.data["train"]["inputs"][i, 0] = b.data["train"]["inputs"][i, 1]
    return f"row {i}"


@fault
def data_zero_based(b, rng):
    for s in ("train", "test"):
        for n in ("inputs", "labels"):
            b.data[s][n][:, :10] -= 1
    return "all"


@fault
def data_split_overlap(b, rng):
    i, j = rng.choice(1000, 2, replace=False), rng.choice(5000, 2, replace=False)
    _put(b, "test", i, _perms(b, "train")[j])
    return f"test rows {i}"


@fault
def data_overlap_inverse(b, rng):
    p = np.argsort(_perms(b, "train")[:200], axis=1)
    _put(b, "test", slice(100, 300), p)
    return "200 test rows are inverses"


@fault
def data_overlap_power(b, rng):
    q = compose_power(_perms(b, "train")[:3000], 2)
    q = q[orders(q) > 5][:60]
    _put(b, "test", slice(0, len(q)), q)
    return "60 test rows are squares"


@fault
def data_duplicate_in_train(b, rng):
    i, j = rng.choice(5000, 2, replace=False)
    _put(b, "train", i, _perms(b, "train")[j])
    return f"rows {i}, {j}"


@fault
def data_low_order(b, rng):
    p = draw(rng, 2, 5, keep=lambda o: o == 5)
    _put(b, "train", rng.choice(5000, 2, replace=False), p)
    return "two rows of order 5"


@fault
def data_filter_of_other_k(b, rng):
    """The whole set drawn with the filter of k = 6: no order-6 permutation left."""
    p = draw(rng, 6000, 6)
    b.data = {"train": pack(p[:5000]), "test": pack(p[5000:])}
    return "order > 6"


@fault
def data_no_filter(b, rng):
    p = draw(rng, 6000, 0)
    b.data = {"train": pack(p[:5000]), "test": pack(p[5000:])}
    return "order > 0"


@fault
def data_test_easier(b, rng):
    p = draw(rng, 1000, 5, seen=set(_codes(_perms(b, "train")).tolist()), keep=lambda o: (o > 5) & (o <= 10))
    b.data["test"] = pack(p)
    return "test orders 6..10 only"


@fault
def data_counts(b, rng):
    p = _perms(b, "test")
    b.data["train"], b.data["test"] = pack(np.vstack([_perms(b, "train"), p[:100]])), pack(p[100:])
    for s, n in (("train", 5100), ("test", 900)):
        b.info[s]["total_groups"] = b.info[s]["total_puzzles"] = n
    return "5100/900"


@fault
def data_vocab(b, rng):
    b.info["train"]["vocab_size"] = 10
    return "vocab_size"


@fault
def data_ignore_label(b, rng):
    b.info["test"]["ignore_label_id"] = -100
    return "ignore_label_id"


@fault
def data_index_off(b, rng):
    b.data["train"]["group_indices"][int(rng.integers(1, 4999))] += 1
    return "group_indices"


@fault
def data_padding(b, rng):
    b.data["test"]["labels"][int(rng.integers(1000)), 10] = 1
    return "label padding"


@fault
def data_identifier(b, rng):
    b.data["train"]["puzzle_identifiers"][int(rng.integers(5000))] = 1
    return "puzzle_identifiers"


@fault
def data_dtype(b, rng):
    b.data["train"]["labels"] = b.data["train"]["labels"].astype(np.float32)
    return "labels float32"


# -- launch jobs and META
def _job(b, rng, old, new, pick=lambda n: True):
    names = [n for n, t in b.jobs.items() if old in t and pick(n)]
    n = _pick(rng, names)
    b.jobs[n] = b.jobs[n].replace(old, new, 1)
    return n


def _simple_job(name, old, new, pick=lambda n: True):
    def fn(b, rng):
        return _job(b, rng, old, new, pick)
    fn.__name__ = name
    fault(fn)


_simple_job("job_rate", " lr=1e-4", " lr=3e-4")
_simple_job("job_embedding_rate_x7", "puzzle_emb_lr=3e-5", "puzzle_emb_lr=1e-4")
_simple_job("job_weight_decay", " weight_decay=1.0", " weight_decay=0.1")
_simple_job("job_epochs", "epochs=50000", "epochs=5000")
_simple_job("job_halt", "arch.halt_max_steps=16", "arch.halt_max_steps=1")
_simple_job("job_arch", "arch=trm_singlez", "arch=trm")
_simple_job("job_ema", "ema=True", "ema=False")
_simple_job("job_cycles", "arch.L_cycles=6", "arch.L_cycles=4")
_simple_job("job_skip_period", "skip_period=7", "skip_period=0")
_simple_job("job_heads", "arch.num_heads=8", "arch.num_heads=12")
_simple_job("job_prefix", "arch.puzzle_emb_len=16", "arch.puzzle_emb_len=1")
_simple_job("job_data_path", "power_permutation/d1/6", "power_permutation/d1/5")
_simple_job("job_k", "+k=7", "+k=6")
_simple_job("job_grad_cycles", "arch.loop_grad_cycles=7", "arch.loop_grad_cycles=21")
_simple_job("job_injection", "loop_input_injection=True", "loop_input_injection=False")
_simple_job("job_option_missing", " +z_seq_metrics=True", "")
_simple_job("job_broken_continuation", "\\\n    seed=", "\n    seed=")
_simple_job("job_batch_size", " global_batch_size=768", "")
_simple_job("job_exploration", "halt_exploration_prob=0.1", "halt_exploration_prob=0.0")


@fault
def job_seed(b, rng):
    n = _pick(rng, b.jobs)
    s = int(n.rsplit("_s", 1)[1][:-4])
    b.jobs[n] = b.jobs[n].replace(f"seed={s} ", f"seed={s + 1} ")
    return n


@fault
def job_override_twice(b, rng):
    n = _pick(rng, b.jobs)
    b.jobs[n] = b.jobs[n].replace("ema=True", "ema=True seed=1")
    return n


@fault
def job_body_of_another_run(b, rng):
    x, y = rng.choice(list(b.jobs), 2, replace=False)
    b.jobs[x] = b.jobs[y]
    return x


@fault
def job_missing(b, rng):
    n = _pick(rng, b.jobs)
    del b.jobs[n]
    return n


@fault
def meta_seed_range(b, rng):
    b.meta["registered"]["X5:singlez"]["seeds"] = [71, 72, 74]
    return "X5:singlez"


@fault
def meta_budget(b, rng):
    b.meta["budget"] = 125000
    return "budget"


@fault
def meta_halt(b, rng):
    b.meta["registered"]["R4:singlez"]["halt"] = 16
    return "R4:singlez"


@fault
def meta_grid(b, rng):
    b.meta["eval_steps"][0] = 4880
    return "eval_steps"


# -- less obvious faults
@fault
def job_carriage_returns(b, rng):
    n = _pick(rng, b.jobs)
    b.jobs[n] = b.jobs[n].replace("\\\n", "\\\r\n")
    return n


@fault
def job_space_after_backslash(b, rng):
    n = _pick(rng, b.jobs)
    b.jobs[n] = b.jobs[n].replace("\\\n    seed", "\\ \n    seed")
    return n


@fault
def job_cell_id(b, rng):
    return _job(b, rng, "halt=1,", "halt=16,")


@fault
def log_row_copied_and_renamed(b, rng):
    """A lost run rebuilt from another row: labels right, measurements (and curves) from the donor."""
    x, y = rng.choice(b.find("R1:g7"), 2, replace=False)
    for f in (*bl.TEST, *bl.TRAIN, "runtime_s", "train_steps_mean_ds", "train_exact_accuracy_last"):
        y[f] = x[f]
    b.refresh()
    return f"{x['run_name']} -> {y['run_name']}"


@fault
def log_evaluated_on_train(b, rng):
    r = _pick(rng, [r for r in _live(b) if curve(r, "test")[:3].max() < 0.3 and 0.2 < curve(r, "train")[1] < 0.95])
    if r is None:
        return None
    put(r, "test", curve(r, "train") - rng.integers(0, 6, 25) / 512)
    b.refresh()
    return r["run_name"]


@fault
def log_last_value_raised(b, rng):
    r = _pick(rng, [r for r in _reached(b, False) if curve(r, "test")[-2] < 0.2])
    if r is None:
        return None
    v = curve(r, "test")
    v[-1] = 468 / 512
    put(r, "test", v)
    b.refresh()
    return r["run_name"]


@fault
def log_cell_shifted(b, rng):
    r = _pick(rng, _live(b))
    v = [r[c] for c in (*bl.TEST, *bl.TRAIN)]
    i = int(rng.integers(3, 20))
    v = v[:i] + v[i + 1:] + [v[-1]]
    for c, x in zip((*bl.TEST, *bl.TRAIN), v):
        r[c] = x
    if curve(r, "test")[-1] < 0.5 > curve(r, "test")[-2]:
        b.refresh()
        return r["run_name"]
    return None


@fault
def log_other_cohort_file(b, rng):
    r = _pick(rng, b.find("XF:S"))
    r["_cohort"] = "cu27"
    return r["run_name"]


@fault
def claim_p_other_stream(b, rng):
    q = _pick(rng, bc.PAIRS)
    e = b.claims["sudoku"]["pairs"][q]
    e["p"] = round((round(e["p"] * 200001) + 7) / 200001, 6)
    return q


@fault
def claim_seed_absent(b, rng):
    a, k, c = _claims_cell(b, rng)
    s = _pick(rng, c["first_reach_step"])
    del c["first_reach_step"][s]
    return f"{a} k={k} {s}"


@fault
def claim_number_as_text(b, rng):
    a = _pick(rng, b.claims["totals"])
    b.claims["totals"][a]["reach"] = str(b.claims["totals"][a]["reach"])
    return a


@fault
def claim_c1_hps_from_wrong_arm(b, rng):
    e, x = b.claims["keys"]["C1:HPS"], b.claims["totals"]["X5:singlez"]["reach"]
    if e["arm"] == x:
        return None
    e["arm"], e["D"] = x, e["ref"] - 2 * x
    return "C1:HPS"


@fault
def data_one_swap_from_train(b, rng):
    p = _perms(b, "train")[:600].copy()
    p[:, [0, 1]] = p[:, [1, 0]]
    p = p[(orders(p) > 5) & ~np.isin(_codes(p), _codes(_perms(b, "train")))][:400]
    _put(b, "test", slice(0, len(p)), p)
    return f"{len(p)} test rows"


@fault
def data_test_rows_from_other_stream(b, rng):
    """Ten test rows replaced by fresh valid ones: invisible unless the generator seed can be found."""
    seen = set(_codes(np.vstack([_perms(b, "train"), _perms(b, "test")])).tolist())
    _put(b, "test", rng.choice(1000, 10, replace=False), draw(rng, 10, 5, seen=seen))
    return "10 rows"


# -- faults that leave a complete, consistent bundle: listed to show the limits of the method
@fault
def blind_value_nudged(b, rng):
    r = _pick(rng, _reached(b, False))
    if r is None:
        return None
    v = curve(r, "test")
    v[12] += 2 / 512
    put(r, "test", v)
    b.refresh()
    return r["run_name"]


@fault
def blind_curves_exchanged_between_k(b, rng):
    s = _pick(rng, range(21, 36))
    x, y = b.find("R1:TRM", 5, s)[0], b.find("R1:TRM", 7, s)[0]
    for kind in ("test", "train"):
        u, v = curve(x, kind), curve(y, kind)
        put(x, kind, v)
        put(y, kind, u)
    b.refresh()
    return f"seed={s}"


@fault
def blind_curve_one_evaluation_late(b, rng):
    r = _pick(rng, _live(b))
    for kind in ("test", "train"):
        v = curve(r, kind)
        put(r, kind, np.r_[v[0], v[:-1]])
    b.refresh()
    return r["run_name"]


@fault
def blind_sudoku_runs_exchanged(b, rng):
    s = str(_pick(rng, bd.SD_SEEDS))
    m, n = f"sd27_trm_h16_s{s}", f"sd27_noz_h16_s{s}"
    x, y = ([e for e in b.ev if e["run"] == q] for q in (m, n))
    for u, v in zip(x, y):
        u["test_exact"], v["test_exact"] = v["test_exact"], u["test_exact"]
    _sd_sync(b)
    return f"seed {s}"


# -- logging transforms, for one run and for a whole group of runs
def transform(name, v, train, rng, at):
    """Counts out of 512 after a logging fault. ``at``: evaluation shared by the whole group."""
    v = v.copy()
    if name == "running_maximum":
        return np.maximum.accumulate(v)
    if name == "smoothed":
        return np.round(np.convolve(np.r_[v[0], v[0], v], np.ones(3) / 3, "valid"))
    if name == "forward_filled":
        v[at:] = v[at - 1]
    elif name == "stale_every_third":
        v[2::3] = v[1::3][: len(v[2::3])]
    elif name == "one_late":
        v[1:] = v[:-1].copy()
    elif name == "one_early":
        v[:-1] = v[1:].copy()
    elif name == "swapped":
        v[[at, at + 1]] = v[[at + 1, at]]
    elif name == "best_for_last":
        v[-1] = v.max()
    elif name == "coarser":
        v = np.round(v / 4) * 4
    elif name == "training_in_heldout" and train is not None:
        v = train - rng.integers(0, 6, len(v))
    return v


TRANSFORMS = ("running_maximum", "smoothed", "forward_filled", "stale_every_third", "one_late", "one_early", "swapped",
              "best_for_last", "coarser", "training_in_heldout")


def _group(b, rng, whole):
    if not whole:
        r = _pick(rng, _live(b))
        return [r], r["run_name"]
    label = _pick(rng, bd.ARMS)
    rs = b.find(label)
    if len(rs) >= 27:
        k = _pick(rng, bd.K_F)
        return b.find(label, k), f"{label} k={k}"
    return rs, label


def _transform_fault(name, whole):
    def fn(b, rng):
        rs, where = _group(b, rng, whole)
        at, changed = int(rng.integers(1, 5) if name == "swapped" else rng.integers(8, 20)), False
        for r in rs:
            t, u = curve(r, "test") * 512, curve(r, "train") * 512
            kinds = {"test": transform(name, t, u, rng, at)}
            if name != "training_in_heldout":
                kinds["train"] = transform(name, u, None, rng, at)
            for kind, v in kinds.items():
                changed |= not np.array_equal(np.round(v), np.round(curve(r, kind) * 512))
                put(r, kind, v / 512)
        if not changed:
            return None
        b.refresh()
        return where
    fn.__name__ = f"{'group' if whole else 'one'}_{name}"
    fault(fn)


def _sd_transform_fault(name, whole):
    def fn(b, rng):
        arm = _pick(rng, bd.SD_ARMS)
        names = [n for n, (a, _, _) in bd.SD_RUNS.items() if a.tag == arm]
        names = names if whole else [_pick(rng, names)]
        at, changed = int(rng.integers(2, 4) if name == "swapped" else rng.integers(4, 8)), False
        for n in names:
            es = [e for e in b.ev if e["run"] == n]
            v = np.array([float(e["test_exact"]) for e in es]) * bd.SUDOKU_SET
            w = np.round(transform(name, v, None, rng, at))
            changed |= not np.array_equal(w, np.round(v))
            for e, x in zip(es, w):
                e["test_exact"] = repr(float(x / bd.SUDOKU_SET))
        if not changed:
            return None
        _sd_sync(b)
        return arm if whole else names[0]
    fn.__name__ = f"sd_{'group' if whole else 'one'}_{name}"
    fault(fn)


for _name in TRANSFORMS:
    for _whole in (True, False):
        _transform_fault(_name, _whole)
        if _name not in ("coarser", "training_in_heldout"):
            _sd_transform_fault(_name, _whole)


# -- curves derived from other runs, and evaluations derived from other evaluations
def _counts(r, kind):
    return np.round(curve(r, kind) * 512)


def _varied(b, rng, n):
    """Runs with a visible climb, so that a function of them is not trivially flat."""
    rs = [r for r in _live(b) if np.ptp(curve(r, "test")) > 0.3]
    if len(rs) < n + 1:
        return None
    return [rs[i] for i in rng.choice(len(rs), n, replace=False)]


def _derive(name, fn, sources, stretch=False):
    def fault_fn(b, rng):
        rs = _varied(b, rng, sources)
        if rs is None:
            return None
        y = _pick(rng, [r for r in _live(b) if all(r is not x for x in rs)])
        w = float(rng.uniform(0.25, 0.75))
        s = int(rng.integers(5, 10)) if stretch else 0
        for kind in ("test", "train"):
            v = _counts(y, kind)
            v[s:] = np.round(fn([_counts(r, kind) for r in rs], w))[s:]
            put(y, kind, v / 512)
        b.refresh()
        return " + ".join(r["run_name"] for r in rs) + " -> " + y["run_name"]
    fault_fn.__name__ = f"derived_{name}"
    fault(fault_fn)


_derive("mean_of_two", lambda v, w: (v[0] + v[1]) / 2, 2)
_derive("mean_of_two_from_some_evaluation", lambda v, w: (v[0] + v[1]) / 2, 2, stretch=True)
_derive("weighted_mean", lambda v, w: w * v[0] + (1 - w) * v[1], 2)
_derive("maximum_of_two", lambda v, w: np.maximum(v[0], v[1]), 2)
_derive("minimum_of_two", lambda v, w: np.minimum(v[0], v[1]), 2)
_derive("scaled", lambda v, w: (0.8 + 0.3 * w) * v[0], 1)


@fault
def derived_mean_of_cell(b, rng):
    label, k = "R1:TRM" if rng.random() < 0.5 else "R1:g7", _pick(rng, bd.K_F)
    rs = b.find(label, k)
    y = _pick(rng, rs)
    for kind in ("test", "train"):
        put(y, kind, np.round(np.mean([_counts(r, kind) for r in rs if r is not y], axis=0)) / 512)
    b.refresh()
    return y["run_name"]


def _sd_derive(name, fn, sources):
    def fault_fn(b, rng):
        names = list(rng.choice(list(bd.SD_RUNS), sources + 1, replace=False))
        e = {n: [x for x in b.ev if x["run"] == n] for n in names}
        v = [np.array([float(x["test_exact"]) for x in e[n]]) * bd.SUDOKU_SET for n in names[1:]]
        for x, y in zip(e[names[0]], np.clip(np.round(fn(v)), 1, bd.SUDOKU_SET)):
            x["test_exact"] = repr(float(y / bd.SUDOKU_SET))
        _sd_sync(b)
        return " + ".join(names[1:]) + " -> " + names[0]
    fault_fn.__name__ = f"sd_derived_{name}"
    fault(fault_fn)


_sd_derive("mean_of_two", lambda v: (v[0] + v[1]) / 2, 2)
_sd_derive("weighted_mean", lambda v: 0.7 * v[0] + 0.3 * v[1], 2)
_sd_derive("scaled", lambda v: 0.93 * v[0], 1)


def interpolate(name, v):
    v = v.astype(float).copy()
    if name == "even_from_neighbours":
        v[1:-1:2] = np.round((v[0:-2:2] + v[2::2]) / 2)
    elif name == "two_of_three_from_neighbours":
        for t in range(1, len(v) - 2, 3):
            v[t], v[t + 1] = np.round((2 * v[t - 1] + v[t + 2]) / 3), np.round((v[t - 1] + 2 * v[t + 2]) / 3)
    elif name == "every_fourth_missing":
        v[3:-1:4] = np.round((v[2:-2:4] + v[4::4][: len(v[3:-1:4])]) / 2)
    elif name == "cumulative_mean":
        v = np.round(np.cumsum(v) / np.arange(1, len(v) + 1))
    elif name == "exponential_average":
        x = v[0]
        for t in range(len(v)):
            x = 0.7 * x + 0.3 * v[t]
            v[t] = np.round(x)
    elif name == "all_pairs_swapped":
        w = v.copy()
        v[1:-1:2], v[2::2] = w[2::2], w[1:-1:2]
    elif name == "second_half_reversed":
        v[12:] = v[12:][::-1].copy()
    return v


INTERPOLATIONS = ("even_from_neighbours", "two_of_three_from_neighbours", "every_fourth_missing", "cumulative_mean",
                  "exponential_average", "all_pairs_swapped", "second_half_reversed")


def _interpolation_fault(name, whole):
    def fn(b, rng):
        rs, where = _group(b, rng, whole)
        changed = False
        for r in rs:
            for kind in ("test", "train"):
                v = interpolate(name, _counts(r, kind))
                changed |= not np.array_equal(v, _counts(r, kind))
                put(r, kind, v / 512)
        if not changed:
            return None
        b.refresh()
        return where
    fn.__name__ = f"{'group' if whole else 'one'}_{name}"
    fault(fn)


for _name in INTERPOLATIONS:
    for _whole in (True, False):
        _interpolation_fault(_name, _whole)


# -- datasets that satisfy every row-wise rule and are still not two independent uniform samples
def _rebuild(b, train, test):
    b.data = {"train": pack(train), "test": pack(test)}


@fault
def data_test_translated_from_train(b, rng):
    tr, tau = _perms(b, "train"), rng.permutation(bd.N)
    p = tau[tr]
    p = p[(orders(p) > 5) & ~np.isin(_codes(p), _codes(tr))][:1000]
    _rebuild(b, tr, p)
    return "values permuted by a fixed permutation"


@fault
def data_neighbour_constraint(b, rng):
    p = draw(rng, 40000, 5)
    p = p[np.abs(p[:, 0] - p[:, 1]) > 1][:6000]
    _rebuild(b, p[:5000], p[5000:])
    return "first two values never adjacent"


@fault
def data_rows_by_order(b, rng):
    tr = _perms(b, "train")
    _rebuild(b, tr[np.argsort(orders(tr), kind="stable")], _perms(b, "test"))
    return "train sorted by order"


@fault
def data_even_only(b, rng):
    p = draw(rng, 16000, 5)
    _, ret = _cycles(p)
    p = p[(bd.N - (1.0 / ret).sum(1).round()) % 2 == 0][:6000]
    _rebuild(b, p[:5000], p[5000:])
    return "even permutations"


@fault
def data_relabelled_pairs(b, rng):
    p = draw(rng, 3000, 5)
    q = np.roll((p + 3) % bd.N, 3, axis=1)
    p = np.concatenate([p, q])
    p = p[np.unique(_codes(p), return_index=True)[1]]
    p = p[rng.permutation(len(p))]
    extra = draw(rng, 6000 - len(p), 5, seen=set(_codes(p).tolist()))
    p = np.concatenate([p, extra])[rng.permutation(6000)]
    _rebuild(b, p[:5000], p[5000:])
    return "3000 permutations and their relabelled copies"


@fault
def data_one_cycle_type_missing(b, rng):
    p = draw(rng, 9000, 5)
    p = p[orders(p) != 21][:6000]
    _rebuild(b, p[:5000], p[5000:])
    return "no 7-3 cycles"


@fault
def group_offset(b, rng):
    rs, where = _group(b, rng, True)
    for r in rs:
        put(r, "test", (_counts(r, "test") - 6).clip(0) / 512)
    b.refresh()
    return where


@fault
def group_scaled(b, rng):
    rs, where = _group(b, rng, True)
    for r in rs:
        put(r, "test", _counts(r, "test") * 0.97 / 512)
    b.refresh()
    return where


@fault
def group_missing_evaluation_as_zero(b, rng):
    rs, where = _group(b, rng, True)
    t = int(rng.integers(8, 23))
    for r in rs:
        for kind in ("test", "train"):
            v = _counts(r, kind)
            v[t] = 0
            put(r, kind, v / 512)
    b.refresh()
    return where


@fault
def data_extra_file(b, rng):
    b.data["test"]["mask"] = np.ones(1000, dtype=np.int32)
    return "all__mask.npy"


@fault
def derived_heldout_mean_of_two(b, rng):
    rs = _varied(b, rng, 3)
    if rs is None:
        return None
    put(rs[2], "test", np.round((_counts(rs[0], "test") + _counts(rs[1], "test")) / 2) / 512)
    b.refresh()
    return " + ".join(r["run_name"] for r in rs[:2]) + " -> " + rs[2]["run_name"]
