#!/usr/bin/env python3
"""Build a code supplement as a deterministic zip and scan it for identifying strings.

  python tools/icml_audit/make_anon.py --repo . --spec SPEC_DIR --deny DENY_FILE --out supplement.zip

SPEC_DIR/spec.json:
  {"root": "supplement",
   "copy": ["path/in/repo", ...],                      byte-for-byte from the working tree
   "copy_at": {"<revision>": ["path", ...]},           byte-for-byte from a revision
   "comments_only": ["path", ...],                     overlay files whose code must equal the repo's
   "allow": [{"file": "glob", "match": "regex", "reason": "..."}]}
SPEC_DIR/overlay/ holds every other file of the supplement. With --variant NAME, files in
SPEC_DIR/variants/NAME/ replace or add to them and "variants": {NAME: {"drop": ["glob", ...]}}
removes files.

DENY_FILE (kept private): one regular expression per line, case-insensitive; '#' starts a comment.
A hit in a file, a file name or the zip metadata fails the build unless an `allow` entry covers it.
Generic patterns (addresses, URLs, IPs, absolute paths, non-ASCII letters, long hex strings) are
always scanned. A JSON report of every hit goes next to the zip.
"""
from __future__ import annotations

import argparse
import ast
import fnmatch
import hashlib
import json
import re
import subprocess
import sys
import zipfile
from pathlib import Path

GENERIC = {
    "email": r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+\.[A-Za-z0-9.-]+",
    "url": r"\b(?:https?|ftp|ssh|git)://[^\s\"'<>)]+|\bwww\.[^\s\"'<>)]+",
    "ip": r"\b\d{1,3}(?:\.\d{1,3}){3}\b",
    "absolute path": r"(?<![\w.$}/*])/(?:home|mnt|root|Users|data|nas|scratch|workspace|tmp|opt|srv|var|usr|etc)\b[^\s\"']*",
    "windows path": r"\b[A-Z]:\\\\?\w+",
    "date": r"\b20\d\d-\d\d-\d\d\b|(?<![\d.])20\d{6}\b",
    "long hex": r"\b(?=\d*[a-f])[0-9a-f]{12,}\b",
    "non-ASCII letter": r"[^\W\d_a-zA-Z]",
}
FIXED_TIME = (1980, 1, 1, 0, 0, 0)


def git(repo: Path, *args: str) -> bytes:
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True).stdout


def code_only(src: str) -> str:
    """AST dump without docstrings (comments and layout are not in the AST)."""
    tree = ast.parse(src)
    for n in ast.walk(tree):
        if isinstance(n, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and n.body:
            first = n.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
                n.body = n.body[1:] or [ast.Pass()]
    return ast.dump(tree)


def collect(repo: Path, spec_dir: Path, spec: dict, variant: str | None = None) -> dict[str, bytes]:
    files: dict[str, bytes] = {}
    for p in spec.get("copy", []):
        files[p] = (repo / p).read_bytes()
    for rev, paths in spec.get("copy_at", {}).items():
        for p in paths:
            files[p] = git(repo, "show", f"{rev}:{p}")
    overlay = spec_dir / "overlay"
    for f in sorted(overlay.rglob("*")):
        rel = f.relative_to(overlay).as_posix()
        if f.is_file() and "__pycache__" not in rel and ".pytest_cache" not in rel:
            if rel in files:
                raise SystemExit(f"{rel} is both copied and in the overlay")
            files[rel] = f.read_bytes()
    if variant:
        for glob in spec["variants"][variant].get("drop", []):
            files = {n: d for n, d in files.items() if not fnmatch.fnmatch(n, glob)}
        for f in sorted((spec_dir / "variants" / variant).rglob("*")):
            if f.is_file():
                files[f.relative_to(spec_dir / "variants" / variant).as_posix()] = f.read_bytes()
    for p in spec.get("comments_only", []):
        if code_only(files[p].decode()) != code_only((repo / p).read_text()):
            raise SystemExit(f"{p}: code differs from the repository, not only comments")
    return files


def scan(files: dict[str, bytes], deny: list[str], allow: list[dict]) -> list[dict]:
    hits = []
    rules = [("deny", re.compile(d, re.I)) for d in deny] + [(k, re.compile(v)) for k, v in GENERIC.items()]
    for name, data in files.items():
        text = data.decode("utf-8", errors="replace")
        binary = "\0" in text or "\ufffd" in text
        if binary:
            hits.append({"file": name, "line": 0, "rule": "binary file", "text": f"{len(data)} bytes"})
            text = "\n".join(re.findall(r"[ -~\u00a0-\uffff]{4,}", text))
        for rule, rx in rules:
            for where, s in (("name", name), ("content", text)):
                for m in rx.finditer(s):
                    line = 0 if where == "name" else s.count("\n", 0, m.start()) + 1
                    hits.append({"file": name, "line": line, "rule": rule, "text": m.group(0)})
    for h in hits:
        h["reason"] = next((a["reason"] for a in allow if fnmatch.fnmatch(h["file"], a["file"])
                            and re.fullmatch(a["match"], h["text"], re.S)), None)
    return hits


def write_zip(out: Path, root: str, files: dict[str, bytes]) -> None:
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for name in sorted(files):
            info = zipfile.ZipInfo(f"{root}/{name}", FIXED_TIME)
            info.create_system, info.external_attr = 3, 0o100644 << 16
            info.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(info, files[name])


def check_zip(out: Path, root: str, files: dict[str, bytes]) -> list[str]:
    problems = []
    with zipfile.ZipFile(out) as z:
        if z.comment:
            problems.append("archive comment")
        if z.testzip():
            problems.append("bad CRC")
        if sorted(z.namelist()) != sorted(f"{root}/{n}" for n in files):
            problems.append("entries differ from the file list")
        for i in z.infolist():
            if i.extra or i.comment or i.date_time != FIXED_TIME or i.external_attr != 0o100644 << 16:
                problems.append(f"metadata of {i.filename}")   # extra fields carry uid/gid and exact times
            if re.search(r"(^|/)(\.git|\.hg|\.svn|\.env|__pycache__|\.DS_Store|\.idea|\.vscode)", i.filename):
                problems.append(f"remnant {i.filename}")
    return problems


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repo", type=Path, default=Path("."))
    p.add_argument("--spec", type=Path, required=True)
    p.add_argument("--deny", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--variant")
    a = p.parse_args()

    spec = json.loads((a.spec / "spec.json").read_text())
    deny = [x for x in (y.strip() for y in a.deny.read_text().splitlines()) if x and not x.startswith("#")]
    files = collect(a.repo, a.spec, spec, a.variant)
    hits = scan(files, deny, spec.get("allow", []))
    write_zip(a.out, spec["root"], files)
    problems = check_zip(a.out, spec["root"], files)
    open_hits = [h for h in hits if h["reason"] is None]
    report = {"files": {n: hashlib.sha256(d).hexdigest() for n, d in sorted(files.items())},
              "zip_sha256": hashlib.sha256(a.out.read_bytes()).hexdigest(),
              "deny_patterns": len(deny), "zip_problems": problems, "hits": hits}
    a.out.with_suffix(".scan.json").write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n")
    print(f"{len(files)} files, {a.out.stat().st_size} bytes, sha256 {report['zip_sha256']}")
    print(f"{len(deny)} deny patterns; {len(hits)} hits, {len(hits) - len(open_hits)} allowed; zip problems: {problems or 'none'}")
    for h in open_hits:
        print(f"  {h['file']}:{h['line']}: {h['rule']}: {h['text']!r}")
    if open_hits or problems:
        a.out.unlink()
        print("not built")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
