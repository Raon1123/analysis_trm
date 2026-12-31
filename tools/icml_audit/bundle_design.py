"""Registered design of an experiment bundle: runs, launch commands, META constants.

Everything here is a constant of the design, never a result. The checker compares
logs, jobs and META against these tables field by field.
"""

from __future__ import annotations

import re
import shlex
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

N = 10
K_F = (5, 6, 7)
EVAL_STEPS = tuple(4882 * i for i in range(1, 26))
BUDGET = 122050
SUDOKU_STEPS = tuple(6510 * i for i in range(1, 11))
EVAL_SET = 512
SUDOKU_SET = 422786
P8, P12 = 6828034, 6795266  # parameter counts by number of heads
DATASET = {"k": 5, "train": 5000, "test": 1000}

CELLS = {  # letters -> heads, prefix length, skip period
    "S": (12, 1, 7), "H": (8, 1, 0), "HS": (8, 1, 7), "P": (12, 16, 0),
    "PS": (12, 16, 7), "HP": (8, 16, 0), "HPS": (8, 16, 7),
}
XF_SEEDS = {"S": 74, "H": 77, "HS": 81, "P": 84, "PS": 87, "HP": 91, "HPS": 94}
CU_SEEDS = {"S": 101, "H": 104, "HS": 107, "P": 111, "PS": 114, "HP": 117}


@dataclass(frozen=True)
class Arm:
    label: str
    cohort: str
    tag: str  # the arm part of the run name
    arch: str
    halt: int
    ks: tuple
    seeds: tuple
    params: int
    cell: tuple | None = None
    lr: str = "1e-4"


def _arms() -> dict[str, Arm]:
    r1, r2 = tuple(range(21, 36)), tuple(range(41, 47))
    rows = [
        Arm("R1:TRM", "cc27", "trm", "trm", 16, K_F, r1, P8),
        Arm("R1:g7", "cc27", "g7", "transformers_baseline", 16, K_F, r1, P12),
        Arm("R2:TRM", "cc27", "trm", "trm", 1, K_F, r2, P8),
        Arm("R2:g7", "cc27", "g7", "transformers_baseline", 1, K_F, r2, P12),
        Arm("R3:g7s", "cc27", "g7s", "transformers_baseline_skip", 1, (3, *K_F), (51, 52, 53), P12),
        Arm("R4:singlez", "cc27", "noz", "trm_singlez", 1, K_F, (61, 62, 63), P8),
        Arm("X5:singlez", "cx27", "noz", "trm_singlez", 16, K_F, (71, 72, 73), P8),
        Arm("X7:singlez_lr", "cx27", "nozlr", "trm_singlez", 1, K_F, (97, 98, 99), P8, lr="3e-5"),
    ]
    for bundle, cohort, halt, first in (("XF", "cx27", 16, XF_SEEDS), ("CU", "cu27", 1, CU_SEEDS)):
        for cell, s0 in first.items():
            h, p, s = CELLS[cell]
            rows.append(Arm(f"{bundle}:{cell}", cohort, f"px{h}p{p}s{s}", "transformers_baseline_px",
                            halt, K_F, (s0, s0 + 1, s0 + 2), P8 if h == 8 else P12, (h, p, s)))
    return {a.label: a for a in rows}


ARMS = _arms()
SD_SEEDS = tuple(range(101, 116))
SD_ARMS = {
    "trm": Arm("SD:trm", "sd27", "trm", "trm", 16, (), SD_SEEDS, P8),
    "noz": Arm("SD:noz", "sd27", "noz", "trm_singlez", 16, (), SD_SEEDS, P8),
    "g7": Arm("SD:g7", "sd27", "g7", "transformers_baseline", 16, (), SD_SEEDS, P12),
}


def run_name(arm: Arm, k: int | None, seed: int) -> str:
    mid = "" if k is None else f"_k{k}"
    return f"{arm.cohort}_{arm.tag}_h{arm.halt}{mid}_s{seed}"


RUNS = {run_name(a, k, s): (a, k, s) for a in ARMS.values() for k in a.ks for s in a.seeds}
SD_RUNS = {run_name(a, None, s): (a, None, s) for a in SD_ARMS.values() for s in a.seeds}
ALL_RUNS = {**RUNS, **SD_RUNS}

# --------------------------------------------------------------------------- jobs
_TRM = "arch.mlp_t=False arch.H_cycles=3 arch.L_cycles=6 arch.L_layers=2"
_LOOP = "arch.loops=21 arch.loop_grad_cycles=7 arch.loop_input_injection=True"


def job_text(arm: Arm, k: int | None, seed: int) -> str:
    """The launch command of one registered run, as the enqueue scripts print it."""
    sudoku = arm.cohort == "sd27"
    name = run_name(arm, k, seed)
    head = f"uv run pretrain.py arch={arm.arch} epochs=50000 "
    head += "eval_interval=5000 global_batch_size=768 " if sudoku else "eval_interval=2000 "
    head += f"lr={arm.lr} puzzle_emb_lr={arm.lr} weight_decay=1.0 puzzle_emb_weight_decay=1.0 "
    if not sudoku:
        head += "+log_z_dynamics=True +z_snapshot=True "
    head += "checkpoint_every_eval=False"
    if not sudoku:
        head += " +eval_save_outputs=[inputs,labels,preds,puzzle_identifiers]"
    if arm.arch.startswith("trm"):
        over = f"{_TRM} arch.halt_max_steps={arm.halt}"
        if arm.halt == 16 and not sudoku:
            over += " +z_seq_metrics=True"
    elif arm.halt == 1 or sudoku:
        over = f"arch.H_layers=2 arch.halt_max_steps={arm.halt} {_LOOP}"
    else:
        over = (f"arch.H_layers=2 {_LOOP} arch.halt_exploration_prob=0.1 arch.act_enabled=True "
                f"arch.act_inference=False arch.halt_max_steps={arm.halt}")
    if arm.tag == "g7s":
        over += " arch.loop_input_injection_skip_period=7"
    if arm.cell:
        over += " arch.num_heads={} arch.puzzle_emb_len={} arch.loop_input_injection_skip_period={}".format(*arm.cell)
    data = "data/sudoku-extreme-1k-aug-1000" if sudoku else f"data/power_permutation/d1/{k}"
    task = "task=sudoku" if sudoku else f"n={N},k={k}"
    lines = [head, over, 'evaluators="[]"', f'data_paths="[{data}]"', f"seed={seed}"]
    if not sudoku:
        lines.append(f"+k={k}")
    lines += [
        f'+project_name="{"icml27_sudoku" if sudoku else "power_permutation"}"',
        f'+run_group="{arm.cohort}"',
        f'+run_name="{name}"',
        f"+cell_id='\"arm={arm.cohort},cohort={arm.tag},halt={arm.halt},{task},s={seed}\"'",
        "ema=True",
    ]
    return " \\\n    ".join(lines) + "\n"


def launch_order() -> list[str]:
    """Run names in the order in which the enqueue stages emit them."""
    a, out = ARMS, []
    for labels, ks in ((("R2:TRM", "R2:g7"), K_F), (("R4:singlez",), K_F), (("R3:g7s",), (*K_F, 3)),
                       (("R1:TRM", "R1:g7"), K_F), (("X5:singlez",), K_F)):
        out += [run_name(a[x], k, s) for k in ks for s in a[labels[0]].seeds for x in labels]
    for group in ("XF", "X7", "CU"):
        cells = [x for lab, x in a.items() if lab.startswith(group)]
        out += [run_name(x, k, s) for k in K_F for x in cells for s in x.seeds]
    return out + [run_name(SD_ARMS[t], None, s) for s in SD_SEEDS for t in ("trm", "noz", "g7")]


def split_commands(text: str) -> list[list[str]]:
    """Shell words of each command, honouring backslash-newline as the shell does."""
    joined = text.replace("\r\n", "\n").replace("\\\n", " ")
    return [shlex.split(line) for line in joined.split("\n") if line.strip()]


def _key(word: str) -> str:
    return word.split("=", 1)[0]


def check_jobs(root: Path, add) -> dict[str, int]:
    """Compare every launch file with the design. Returns run name -> position in the queue."""
    jobs = root / "jobs"
    files = sorted(jobs.iterdir()) if jobs.is_dir() else []
    seen: dict[str, list[str]] = {}
    commands: dict[str, str] = {}
    for path in files:
        where = {"file": f"jobs/{path.name}"}
        m = re.fullmatch(r"(.+?)_((?:cc27|cx27|cu27|sd27)_.+)\.job", path.name)
        if not m:
            add("job_file", "error", where, "file name is not <prefix>_<run name>.job", {"name": path.name})
            continue
        name = m[2]
        where["run"] = name
        seen.setdefault(name, []).append(path.name)
        if name not in ALL_RUNS:
            add("job_registered", "error", where, "launch file of a run that is not registered", {"run": name})
            continue
        arm, k, seed = ALL_RUNS[name]
        where |= {"arm": arm.label, "k": k, "seed": seed}
        text = path.read_bytes().decode(errors="replace")
        if "\r" in text:
            add("job_syntax", "error", where, "carriage returns break the line continuations in the shell", {})
        want = job_text(arm, k, seed)
        if text.strip() == want.strip():
            continue
        try:
            cmds = split_commands(text)
        except ValueError as exc:
            add("job_syntax", "error", where, "command does not parse as shell words", {"error": str(exc)})
            continue
        if len(cmds) != 1:
            add("job_syntax", "error", where,
                "line continuation is broken: the shell sees more than one command, later overrides are lost",
                {"commands": len(cmds), "kept": cmds[0][-3:] if cmds else []})
        got = [w for c in cmds for w in c]
        exp = split_commands(want)[0]
        cg, ce = Counter(got), Counter(exp)
        extra, missing = list((cg - ce).elements()), list((ce - cg).elements())
        by_key = {_key(w).lstrip("+"): w for w in missing}
        for w in extra:
            other = by_key.pop(_key(w).lstrip("+"), None)
            add("job_field", "error", {**where, "field": _key(w)},
                "launch option differs from the registered design" if other else "launch option is not in the design "
                "or is given twice", {"job": w, "registered": other})
        for w in by_key.values():
            add("job_field", "error", {**where, "field": _key(w)}, "registered launch option is missing",
                {"registered": w})
        if not extra and not missing and got != exp:
            add("job_order", "warning", where, "options are complete but in another order", {})
        commands[name] = text
    for name, lst in seen.items():
        if len(lst) > 1:
            add("job_registered", "error", {"file": "jobs/", "run": name}, "more than one launch file for this run",
                {"files": lst})
    for name in ALL_RUNS:
        if name not in seen:
            add("job_registered", "error", {"file": "jobs/", "run": name}, "no launch file for this registered run", {})
    order = [re.fullmatch(r"(.+?)_((?:cc27|cx27|cu27|sd27)_.+)\.job", p.name) for p in files]
    names = [m[2] for m in order if m and m[2] in ALL_RUNS]
    for group in ("perm", "sd27"):  # each script numbers its own files
        have = [n for n in names if n.startswith("sd27") == (group == "sd27")]
        want_order = [n for n in launch_order() if n in set(have)]
        bad = [n for n, w in zip(have, want_order) if n != w]
        if bad and len(have) == len(want_order):
            add("job_sequence", "warning", {"file": "jobs/", "run": bad[0]},
                "file numbers do not follow the order in which the enqueue script emits the runs",
                {"displaced": len(bad), "first": bad[:4]})
    return {n: i for i, n in enumerate(names)}


# --------------------------------------------------------------------------- META
def expected_meta() -> dict:
    return {
        "n": N, "k": [3, 5, 6, 7], "eval_steps": list(EVAL_STEPS), "budget": BUDGET,
        "sudoku_eval_steps": list(SUDOKU_STEPS), "dataset": dict(DATASET),
        "registered": {a.label: {"cohort": a.cohort, "halt": a.halt, "k": list(a.ks), "seeds": list(a.seeds)}
                       for a in (*ARMS.values(), *SD_ARMS.values())},
    }




def check_meta(meta: dict, add) -> None:
    want = expected_meta()
    f = "META.json"
    for key, val in want.items():
        if key == "registered":
            continue
        if key not in meta:
            add("meta", "error", {"file": f, "field": key}, "field is missing", {"registered": val})
        elif meta[key] != val:
            add("meta", "error", {"file": f, "field": key}, "value differs from the registered design",
                {"meta": meta[key], "registered": val})
    reg = meta.get("registered") or {}
    for label, spec in want["registered"].items():
        got = reg.get(label)
        if got is None:
            add("meta", "error", {"file": f, "arm": label, "field": "registered"}, "arm is missing", {})
            continue
        for key, val in spec.items():
            have = got.get(key)
            if key == "k" and not val and have in ([], None, [None]):
                continue
            if have != val:
                add("meta", "error", {"file": f, "arm": label, "field": f"registered.{key}"},
                    "value differs from the registered design", {"meta": have, "registered": val})
    for label in reg:
        if label not in want["registered"]:
            add("meta", "error", {"file": f, "arm": label, "field": "registered"}, "arm is not part of the design", {})
    for key in meta:
        if key not in want:
            add("meta", "warning", {"file": f, "field": key}, "unknown field", {"value": str(meta[key])[:200]})
