"""Integrity checker for one experiment bundle.

    python -m tools.icml_audit.check_bundle DIR [--json] [--no-warnings]

DIR holds ``logs/``, ``dataset/``, ``jobs/``, ``claims.json`` and ``META.json``. The bundle is
judged on its own: no reference copy is read. Every claim is recomputed from the logs by the
registered rules, the logs are compared with the design and with each other, the dataset is
checked from first principles, and each launch file is compared option by option.

A finding has ``check``, ``severity`` (error or warning), ``where``, ``message``, ``evidence``.
Exit code: 0 without errors, 1 with at least one error, 2 if DIR is not a folder.
"""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from collections import Counter
from pathlib import Path

import numpy as np

from . import bundle_claims, bundle_curves, bundle_data, bundle_design, bundle_logs


def _plain(x):
    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, set, frozenset)):
        return [_plain(v) for v in x]
    if isinstance(x, np.generic):
        x = x.item()
    if isinstance(x, float) and x != x:
        return "nan"
    return x


def check_bundle(root) -> list[dict]:
    """All findings for the bundle in ``root``, errors first."""
    root = Path(root)
    findings: list[dict] = []

    def add(check, severity, where, message, evidence):
        findings.append(_plain({"check": check, "severity": severity, "where": where, "message": message,
                                "evidence": evidence}))

    def guard(name, fn, default=None):
        """A broken input must become a finding, not a crash that hides the other checks."""
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001
            tb = traceback.extract_tb(exc.__traceback__)[-1]
            add("checker_failure", "error", {"file": name}, f"input could not be processed: {type(exc).__name__}",
                {"error": str(exc)[:300], "at": f"{Path(tb.filename).name}:{tb.lineno}"})
            return default

    def load_json(name):
        path = root / name
        if not path.is_file():
            add("bundle_file", "error", {"file": name}, "file is missing", {})
            return None

        def pairs(items):
            keys = [k for k, _ in items]
            twice = {k for k in keys if keys.count(k) > 1}
            if twice:
                add("bundle_file", "error", {"file": name}, "a key is given twice in one JSON object",
                    {"keys": sorted(twice)})
            return dict(items)
        out = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=pairs)
        if not isinstance(out, dict):
            raise ValueError("top level is not an object")
        return out

    meta = guard("META.json", lambda: load_json("META.json"))
    if meta is not None:
        guard("META.json", lambda: bundle_design.check_meta(meta, add))
    queue = guard("jobs/", lambda: bundle_design.check_jobs(root, add), {})
    rows = guard("logs/", lambda: bundle_logs.load_cells(root, add), [])
    for name, fn in (("registered runs", bundle_logs.check_registered), ("rows", bundle_logs.check_rows),
                     ("curves", bundle_curves.check_curves), ("twin cells", bundle_logs.check_twin_cells)):
        guard(f"logs/ ({name})", lambda fn=fn: fn(rows, add))
    ev, per, runs = guard("logs/sd27/", lambda: bundle_logs.load_sudoku(root, add), ([], [], []))
    guard("logs/sd27/", lambda: bundle_logs.check_sudoku(ev, per, runs, queue, add))
    guard("dataset/", lambda: bundle_data.check_dataset(root, add))
    claims = guard("claims.json", lambda: load_json("claims.json"))
    if claims is not None:
        guard("claims.json", lambda: bundle_claims.check_claims(claims, rows, runs, add))
    for p in sorted(root.iterdir()):
        if p.name not in ("logs", "dataset", "jobs", "claims.json", "META.json"):
            add("bundle_file", "warning", {"file": p.name}, "unexpected entry in the bundle", {})
    return sorted(_fold(findings), key=lambda f: f["severity"] != "error")


def _fold(findings: list[dict], most: int = 6) -> list[dict]:
    """A warning raised for many runs is a property of the logs, not of a run: report it once."""
    kind = Counter((f["check"], f["message"]) for f in findings if f["severity"] == "warning")
    out, done = [], set()
    for f in findings:
        key = (f["check"], f["message"])
        if f["severity"] == "error" or kind[key] <= most:
            out.append(f)
        elif key not in done:
            done.add(key)
            same = [x for x in findings if (x["check"], x["message"]) == key and x["severity"] == "warning"]
            out.append({**f, "where": {"file": f["where"].get("file")}, "message": f["message"] + " (many cases)",
                        "evidence": {"cases": len(same), "first": [x["where"] for x in same[:3]]}})
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="check_bundle", description=__doc__.split("\n", 1)[0])
    ap.add_argument("dir", type=Path)
    ap.add_argument("--json", action="store_true", help="print the findings as JSON")
    ap.add_argument("--no-warnings", action="store_true", help="leave warnings out of the output")
    args = ap.parse_args(argv)
    if not args.dir.is_dir():
        print(f"not a folder: {args.dir}", file=sys.stderr)
        return 2
    findings = check_bundle(args.dir)
    errors = sum(f["severity"] == "error" for f in findings)
    shown = [f for f in findings if f["severity"] == "error" or not args.no_warnings]
    if args.json:
        print(json.dumps(shown, indent=1))
    else:
        for f in shown:
            at = " ".join(f"{k}={v}" for k, v in f["where"].items())
            print(f"{f['severity'].upper():7} [{f['check']}] {at}\n        {f['message']}\n"
                  f"        {json.dumps(f['evidence'])[:600]}")
        print(f"{errors} errors, {len(findings) - errors} warnings")
    return int(errors > 0)


if __name__ == "__main__":
    sys.exit(main())
