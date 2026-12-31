#!/usr/bin/env python3
"""Wrapper that derives the parent-count arguments of the frozen ICML27 judges from the saved parent output.

Audit 2026-11-29 pipeline-audit, 30_analysis-figure-pipeline.md M5: cu27_judge.py, cl27_judge.py and ord_judge.py
take the reference counts as CLI fields typed by hand ("copy it from the frozen parent judge output"); a typo that
stays in range changes the statistic and nothing notices. The frozen judges are NOT modified. This wrapper reads the
saved printed output of the frozen parent judge (cc27_judge.py) and, where needed, of the frozen addendum judge
(cx27_judge.py), computes the file's sha256, builds the judge's argument list from the ARM / KEY lines, and prints it.

It never runs a judge (dry: arguments only). Standard library only; reads files, writes only to stdout/stderr and the
optional --record file.

    python3 judge_parent_wrap.py cu27 --parent-output PARENT.txt [--hand x_r2g=18 ...] [--judge J --csv C]
    python3 judge_parent_wrap.py cl27 --parent-output PARENT.txt --addendum-output ADD.txt \\
            --reference-read-beyond-disclosed none --config-gate-failed none [--hand ...]
    python3 judge_parent_wrap.py ord --halt 1  --parent-output PARENT.txt [--hand ...]
    python3 judge_parent_wrap.py ord --halt 16 --addendum-output ADD.txt  [--hand ...]

--hand FIELD=VALUE (repeatable): the value the operator would have typed. It is compared with the computed value; any
difference (or a field the wrapper does not compute) -> exit 3 and no argument line is printed.

Exit codes: 0 arguments printed | 2 usage | 3 hand value differs from the parent output | 4 the parent output cannot
be read into the required fields (missing line / bracket / inconsistent counts).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shlex
import sys
from pathlib import Path

sys.dont_write_bytecode = True

EXIT_OK, EXIT_USAGE, EXIT_HAND, EXIT_PARSE = 0, 2, 3, 4

ARM_RE = re.compile(r"^ARM (?P<label>\S+): (?P<status>VALID|INVALID)\b.*?K_F cells (?P<n>\d+), missing (?P<m>\d+) "
                    r".*?TRAIN-OK (?P<train>pass/fail|pass|fail)\b")
KEY_RE = re.compile(r"^KEY (?P<key>\S+)\t(?P<rest>.*)$")
PAREN_RANGE = r"\((\d+), (\d+)\)"   # the parent judge prints tuples
SLASH_RANGE = r"(\d+)(?:-(\d+))?/(\d+)"   # the addendum judge prints _rng(t)/n

TRAIN_PRINTED = {"pass": "pass", "fail": "fail", "pass/fail": "pass/fail"}
TRAIN_BOOL3 = {"pass": "true", "fail": "false", "pass/fail": "either"}
TRAIN_CANON = {"true": "pass", "pass": "pass", "false": "fail", "fail": "fail", "either": "pass/fail",
               "pass/fail": "pass/fail"}


class ParseError(Exception):
    pass


class HandMismatch(Exception):
    pass


class Output:
    """The printed output of one frozen judge: ARM lines, KEY lines, REFERENCE-MISMATCH, sha256."""

    def __init__(self, path):
        raw = Path(path).read_bytes()
        self.path = str(path)
        self.sha256 = hashlib.sha256(raw).hexdigest()
        self.arms, self.keys, self.mismatch = {}, {}, False
        for ln in raw.decode("utf-8").splitlines():
            if ln.startswith("REFERENCE-MISMATCH"):
                self.mismatch = True
            m = ARM_RE.match(ln)
            if m:
                self.arms[m["label"]] = dict(status=m["status"], n=int(m["n"]), missing=int(m["m"]),
                                             train=m["train"])
                continue
            m = KEY_RE.match(ln)
            if m and m["key"] not in self.keys:
                self.keys[m["key"]] = ln
        if not self.mismatch and not self.arms and not self.keys:
            raise ParseError(f"{path}: no ARM or KEY line found (not a judge output?)")

    @property
    def status(self):
        return "REFERENCE-MISMATCH" if self.mismatch else "OK"

    def arm(self, label):
        if label not in self.arms:
            raise ParseError(f"{self.path}: no 'ARM {label}:' line")
        return self.arms[label]

    def key_line(self, key):
        if key not in self.keys:
            raise ParseError(f"{self.path}: no 'KEY {key}' line")
        return self.keys[key]

    def key_token(self, key):
        m = KEY_RE.match(self.key_line(key))
        if m is None:
            raise ParseError(f"{self.path}: malformed 'KEY {key}' line")
        rest = m["rest"]
        return rest.split("  [", 1)[0].strip()

    def paren_range(self, key, name):
        """(lo, hi) of `name (lo, hi)` in the KEY line (parent judge), or None when no bracket is printed."""
        m = re.search(re.escape(name) + r" " + PAREN_RANGE, self.key_line(key))
        return (int(m[1]), int(m[2])) if m else None

    def slash_range(self, key, name, n):
        """(lo, hi) of `name lo-hi/n` in the KEY line (addendum judge), or None."""
        m = re.search(re.escape(name) + r" " + SLASH_RANGE, self.key_line(key))
        if not m:
            return None
        if int(m[3]) != n:
            raise ParseError(f"{self.path}: KEY {key} {name} is out of {m[3]}, expected {n}")
        return int(m[1]), int(m[2]) if m[2] else int(m[1])


def need(v, what):
    if v is None:
        raise ParseError(f"{what}: no bracket printed (an INVALID arm prints none); the judge needs the count")
    return v


def arm_checked(out, label, n, rng, what):
    """ARM line + bracket; verifies n and hi - lo == missing."""
    a = out.arm(label)
    if a["n"] != n:
        raise ParseError(f"{out.path}: ARM {label} K_F cells {a['n']}, registered {n}")
    if rng is not None and rng[1] - rng[0] != a["missing"]:
        raise ParseError(f"{out.path}: {what} bracket {rng} has hi - lo != ARM {label} missing {a['missing']}")
    return a


# ======================================================================= per-judge argument builders
def build_cu27(parent):
    f = {"parent-judge-status": parent.status, "source-sha256": parent.sha256}
    if parent.mismatch:
        return f
    r2 = need(parent.paren_range("SCHED", "x_g7(R2)"), "KEY SCHED x_g7(R2)")
    r4 = need(parent.paren_range("ZLEG", "x_singlez"), "KEY ZLEG x_singlez")
    a2 = arm_checked(parent, "R2:g7", 18, r2, "x_g7(R2)")
    a4 = arm_checked(parent, "R4:singlez", 9, r4, "x_singlez")
    f.update({"x-r2g": r2[0], "n-r2g": a2["n"], "missing-r2g": a2["missing"], "r2g-status": a2["status"],
              "x-r4": r4[0], "n-r4": a4["n"], "missing-r4": a4["missing"], "r4-status": a4["status"],
              "train-ok-r4": TRAIN_BOOL3[a4["train"]]})
    return f


def fmt_paren(rng):
    return "absent" if rng is None else f"({rng[0]}, {rng[1]})"


def build_cl27(parent, addendum):
    f = {"parent-judge-status": parent.status, "addendum-judge-status": addendum.status,
         "parent-source-sha256": parent.sha256, "addendum-source-sha256": addendum.sha256}
    if parent.mismatch:
        return f
    zl = parent.paren_range("ZLEG", "x_TRM(R2)"), parent.paren_range("ZLEG", "x_singlez")
    if (zl[0] is None) != (zl[1] is None):
        raise ParseError("parent KEY ZLEG: only one of x_TRM(R2) / x_singlez has a bracket")
    sched = parent.paren_range("SCHED", "x_g7(R2)")
    for c, label, n, rng, what in (("r2t", "R2:TRM", 18, zl[0], "x_TRM(R2)"), ("r2g", "R2:g7", 18, sched, "x_g7(R2)"),
                                   ("r4", "R4:singlez", 9, zl[1], "x_singlez")):
        a = arm_checked(parent, label, n, rng, what)
        f.update({f"x-{c}": fmt_paren(rng), f"missing-{c}": a["missing"], f"{c}-status": a["status"],
                  f"train-ok-{c}": TRAIN_PRINTED[a["train"]]})
    f["frozen-zleg"] = parent.key_token("ZLEG")
    if "NI1" in parent.keys:
        f["frozen-ni1"] = parent.key_token("NI1")
    # X7 comes from the addendum output; absent when the addendum stopped or printed no ARM X7 / KEY LR line
    if addendum.mismatch or "X7:singlez_lr" not in addendum.arms:
        f.update({"x-x7": "absent", "missing-x7": "absent", "x7-status": "absent", "train-ok-x7": "absent"})
    else:
        a = addendum.arm("X7:singlez_lr")
        rng = addendum.slash_range("LR", "x_X7", 9) if "LR" in addendum.keys else None
        if rng is not None and rng[1] - rng[0] != a["missing"]:
            raise ParseError(f"{addendum.path}: x_X7 bracket {rng} has hi - lo != ARM X7 missing {a['missing']}")
        f.update({"x-x7": "absent" if rng is None else f"{rng[0]}-{rng[1]}/9", "missing-x7": a["missing"],
                  "x7-status": a["status"], "train-ok-x7": TRAIN_PRINTED[a["train"]]})
        if "LR" in addendum.keys:
            f["frozen-lr"] = addendum.key_token("LR")
    return f


def build_ord(halt, parent, addendum):
    if halt == 1:
        src = parent
        if src is None:
            raise ParseError("ord --halt 1 needs --parent-output")
        f = {"halt": 1, "source-sha256": src.sha256, "parent-judge-status": src.status}
        if src.mismatch:
            return f
        r2 = need(src.paren_range("SCHED", "x_g7(R2)"), "KEY SCHED x_g7(R2)")
        r4 = need(src.paren_range("ZLEG", "x_singlez"), "KEY ZLEG x_singlez")
        ref = arm_checked(src, "R2:g7", 18, r2, "x_g7(R2)")
        new = arm_checked(src, "R4:singlez", 9, r4, "x_singlez")
        f.update({"x-ref": r2[0], "n-ref": ref["n"], "missing-ref": ref["missing"], "ref-status": ref["status"],
                  "x-new": r4[0], "n-new": new["n"], "missing-new": new["missing"], "new-status": new["status"],
                  "train-ok-new": TRAIN_BOOL3[new["train"]], "credit-token": src.key_line("ZLEG")})
        if "NI1" in src.keys:
            f["ni-token"] = src.key_token("NI1")
        return f
    if halt == 16:
        src = addendum
        if src is None:
            raise ParseError("ord --halt 16 needs --addendum-output")
        f = {"halt": 16, "source-sha256": src.sha256, "parent-judge-status": src.status}
        if src.mismatch:
            return f
        zl_line = src.key_line("ZLEG16")
        xn = src.slash_range("ZLEG16", "x_X5", 9)
        need(xn, "KEY ZLEG16 x_X5")
        c16 = next((k for k in src.keys if k.startswith("C16:")), None)
        if c16 is None:
            raise ParseError(f"{src.path}: no KEY C16:* line (halt 16 reference count x_R1G is read there)")
        rg = need(src.slash_range(c16, "x_R1G", 45), f"KEY {c16} x_R1G")
        ref = arm_checked(src, "R1:g7", 45, rg, "x_R1G")
        new = arm_checked(src, "X5:singlez", 9, xn, "x_X5")
        f.update({"x-ref": rg[0], "n-ref": ref["n"], "missing-ref": ref["missing"], "ref-status": ref["status"],
                  "x-new": xn[0], "n-new": new["n"], "missing-new": new["missing"], "new-status": new["status"],
                  "train-ok-new": TRAIN_BOOL3[new["train"]], "credit-token": zl_line})
        return f
    raise ParseError(f"halt must be 1 or 16, got {halt}")


# ======================================================================= hand comparison
_RANGE = re.compile(r"^\(?\s*(\d+)\s*(?:[,-]\s*(\d+))?\s*\)?\s*(?:/\s*\d+)?$")


def canon(field, v):
    s = str(v).strip()
    if field.startswith("train-ok"):
        return TRAIN_CANON.get(s.lower(), s.lower())
    if s.lower() == "absent":
        return "absent"
    if field in ("parent-judge-status", "addendum-judge-status", "ref-status", "new-status") or field.endswith("-status"):
        return s.upper().replace("_", "-").replace(" ", "-")
    if field.endswith("sha256"):
        return s.lower()
    m = _RANGE.match(s)
    if m and (field.startswith("x-") or field.startswith("missing-") or field.startswith("n-") or field in ("halt",)):
        lo = int(m[1])
        hi = int(m[2]) if m[2] is not None else lo
        return str(lo) if lo == hi else f"{lo}-{hi}"
    return s


def check_hand(computed, hand):
    bad = []
    for item in hand:
        if "=" not in item:
            raise ValueError(f"--hand expects FIELD=VALUE, got {item!r}")
        k, v = item.split("=", 1)
        k = k.strip().lstrip("-").replace("_", "-")
        if k not in computed:
            bad.append(f"{k}: hand {v!r} but the wrapper computes no such field")
        elif canon(k, v) != canon(k, computed[k]):
            bad.append(f"{k}: hand {v!r} != parent output {computed[k]!r}")
    if bad:
        raise HandMismatch("; ".join(bad))


def to_argv(fields):
    out = []
    for k, v in fields.items():
        out += [f"--{k}", str(v)]
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("judge_name", choices=("cu27", "cl27", "ord"))
    ap.add_argument("--parent-output")
    ap.add_argument("--addendum-output")
    ap.add_argument("--halt", type=int, choices=(1, 16))
    ap.add_argument("--reference-read-beyond-disclosed")
    ap.add_argument("--config-gate-failed")
    ap.add_argument("--hand", action="append", default=[])
    ap.add_argument("--judge", help="path of the frozen judge; printed as the command prefix (never executed)")
    ap.add_argument("--csv", help="cu27/cl27 per-cell CSV, printed as the positional argument")
    ap.add_argument("--record", help="write the computed fields (JSON) to this file")
    a = ap.parse_args(argv)
    try:
        parent = Output(a.parent_output) if a.parent_output else None
        addendum = Output(a.addendum_output) if a.addendum_output else None
        if a.judge_name == "cu27":
            if parent is None:
                ap.error("cu27 needs --parent-output")
            fields = build_cu27(parent)
        elif a.judge_name == "cl27":
            if parent is None or addendum is None:
                ap.error("cl27 needs --parent-output and --addendum-output")
            if a.reference_read_beyond_disclosed is None or a.config_gate_failed is None:
                ap.error("cl27 needs --reference-read-beyond-disclosed and --config-gate-failed (caller attestations)")
            fields = build_cl27(parent, addendum)
            fields["reference-read-beyond-disclosed"] = a.reference_read_beyond_disclosed
            fields["config-gate-failed"] = a.config_gate_failed
        else:
            if a.halt is None:
                ap.error("ord needs --halt")
            fields = build_ord(a.halt, parent, addendum)
        check_hand(fields, a.hand)
    except ParseError as e:
        sys.stderr.write(f"PARSE ERROR (exit {EXIT_PARSE}): {e}\n")
        return EXIT_PARSE
    except (OSError, UnicodeDecodeError, ValueError) as e:
        sys.stderr.write(f"INPUT ERROR (exit {EXIT_PARSE}): {e}\n")
        return EXIT_PARSE
    except HandMismatch as e:
        sys.stderr.write(f"HAND MISMATCH (exit {EXIT_HAND}): {e}\n")
        return EXIT_HAND
    if any(v == "REFERENCE-MISMATCH" for v in fields.values()):
        sys.stderr.write("note: a frozen judge output is REFERENCE-MISMATCH; only the status is passed, the judge "
                         "will print NOT-JUDGED (exit 10)\n")
    argv_out = to_argv(fields)
    if a.csv and a.judge_name != "ord":
        argv_out = [a.csv] + argv_out
    if a.judge:
        argv_out = ["python3", a.judge] + argv_out
    if a.record:
        Path(a.record).write_text(json.dumps(fields, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(" ".join(shlex.quote(x) for x in argv_out))
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
