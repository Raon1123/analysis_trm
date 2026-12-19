"""Offline tests for tools/judge_parent_wrap (audit 2026-11-29 M5). No judge is executed."""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools" / "judge_parent_wrap"))
import judge_parent_wrap as W  # noqa: E402

TAIL = " (runs with max probe/train_exact >= 0.95: 9 of 9, need 7)"
PARENT = (
    "== ARMS\n"
    "ARM R2:TRM: VALID; K_F cells 18, missing 0 (cap 2), missing cells none, void-by-body none, TRAIN-OK pass" + TAIL + "\n"
    "ARM R2:g7: VALID; K_F cells 18, missing 1 (cap 2), missing cells [(5, 1)], void-by-body none, TRAIN-OK pass/fail" + TAIL + "\n"
    "ARM R4:singlez: VALID; K_F cells 9, missing 0 (cap 1), missing cells none, void-by-body none, TRAIN-OK fail" + TAIL + "\n"
    "== KEYS\n"
    "KEY NI1\tNI-PASS (low base rate)  [x_TRM 5-5, x_g7 3-3, D 2..2, low-base False]\n"
    "KEY SCHED\tS-INC  [x_g7(R2) (17, 18), x_g7s (1, 1), k=3 REACH (2, 2)]\n"
    "KEY ZLEG\tZ-DROP  [x_TRM(R2) (18, 18), x_singlez (0, 0)]\n"
)
ADD = (
    "== ARMS\n"
    "ARM X7:singlez_lr: VALID; K_F cells 9, missing 1 (cap 1), missing cells [(5, 1)], TRAIN-OK pass" + TAIL + "\n"
    "== KEYS\n"
    "KEY LR\tL-RESCUE  [x_X7 2-3/9, x_R4 0/9, D_L = x_X7 - x_R4 2..3]\n"
)
ADD16 = (
    "ARM R1:g7: VALID; K_F cells 45, missing 0 (cap 2), missing cells none, TRAIN-OK pass" + TAIL + "\n"
    "ARM X5:singlez: VALID; K_F cells 9, missing 0 (cap 1), missing cells none, TRAIN-OK pass" + TAIL + "\n"
    "KEY ZLEG16\tZ16-DROP  [x_R1T 40-40/45, x_X5 1/9, D16 = x_R1T - 5 x_X5 35..35]\n"
    "KEY C16:HP\tC16-DROP  [x_R1G 44-44/45, x_cell 0/9, D_C = x_R1G - 5 x_cell 44..44]\n"
)


def w(tmp_path, name, text):
    p = tmp_path / name
    p.write_text(text, encoding="utf-8")
    return str(p)


def run(argv, capsys):
    rc = W.main(argv)
    cap = capsys.readouterr()
    return rc, cap.out, cap.err


def test_cu27_fields_and_sha(tmp_path, capsys):
    p = w(tmp_path, "parent.txt", PARENT)
    rc, out, _ = run(["cu27", "--parent-output", p], capsys)
    assert rc == 0
    toks = out.split()
    d = {toks[i][2:]: toks[i + 1] for i in range(0, len(toks), 2)}
    assert d["x-r2g"] == "17" and d["missing-r2g"] == "1" and d["n-r2g"] == "18"
    assert d["x-r4"] == "0" and d["train-ok-r4"] == "false" and d["r4-status"] == "VALID"
    assert d["source-sha256"] == hashlib.sha256(PARENT.encode()).hexdigest()
    assert d["parent-judge-status"] == "OK"


def test_hand_match_ok_and_mismatch_fails(tmp_path, capsys):
    p = w(tmp_path, "parent.txt", PARENT)
    rc, out, _ = run(["cu27", "--parent-output", p, "--hand", "x_r2g=17", "--hand", "train_ok_r4=fail"], capsys)
    assert rc == 0 and out
    rc, out, err = run(["cu27", "--parent-output", p, "--hand", "x_r2g=18"], capsys)
    assert rc == W.EXIT_HAND and out == "" and "x-r2g" in err
    rc, out, err = run(["cu27", "--parent-output", p, "--hand", "bogus=1"], capsys)
    assert rc == W.EXIT_HAND


def test_missing_bracket_or_arm_is_parse_error(tmp_path, capsys):
    bad = PARENT.replace("[x_g7(R2) (17, 18), ", "[")
    rc, out, err = run(["cu27", "--parent-output", w(tmp_path, "a.txt", bad)], capsys)
    assert rc == W.EXIT_PARSE and out == ""
    bad = "\n".join(ln for ln in PARENT.splitlines() if not ln.startswith("ARM R4")) + "\n"
    rc, _, _ = run(["cu27", "--parent-output", w(tmp_path, "b.txt", bad)], capsys)
    assert rc == W.EXIT_PARSE
    bad = PARENT.replace("(17, 18)", "(15, 18)")   # hi - lo 3 != missing 1
    rc, _, _ = run(["cu27", "--parent-output", w(tmp_path, "c.txt", bad)], capsys)
    assert rc == W.EXIT_PARSE


def test_reference_mismatch_passes_status_only(tmp_path, capsys):
    p = w(tmp_path, "m.txt", "REFERENCE-MISMATCH: row differs; STOP, no tokens\n")
    rc, out, err = run(["cu27", "--parent-output", p], capsys)
    assert rc == 0 and "REFERENCE-MISMATCH" in out and "--x-r2g" not in out


def test_cl27(tmp_path, capsys):
    p, a = w(tmp_path, "p.txt", PARENT), w(tmp_path, "a.txt", ADD)
    rc, out, _ = run(["cl27", "--parent-output", p, "--addendum-output", a,
                      "--reference-read-beyond-disclosed", "none", "--config-gate-failed", "none",
                      "--hand", "x_x7=2-3/9", "--hand", "x_r2t=(18, 18)", "--hand", "train_ok_r2g=pass/fail"], capsys)
    assert rc == 0
    toks = __import__("shlex").split(out)
    d = {toks[i][2:]: toks[i + 1] for i in range(0, len(toks), 2)}
    assert d["x-r2g"] == "(17, 18)" and d["x-x7"] == "2-3/9" and d["missing-x7"] == "1"
    assert d["frozen-zleg"] == "Z-DROP" and d["frozen-lr"] == "L-RESCUE"
    assert d["addendum-source-sha256"] == hashlib.sha256(ADD.encode()).hexdigest()
    rc, _, _ = run(["cl27", "--parent-output", p, "--addendum-output", a, "--reference-read-beyond-disclosed",
                    "none", "--config-gate-failed", "none", "--hand", "x_x7=3-3/9"], capsys)
    assert rc == W.EXIT_HAND


def test_cl27_addendum_mismatch_gives_absent_x7(tmp_path, capsys):
    p = w(tmp_path, "p.txt", PARENT)
    a = w(tmp_path, "a.txt", "REFERENCE-MISMATCH: x; STOP, no tokens\n")
    rc, out, _ = run(["cl27", "--parent-output", p, "--addendum-output", a, "--reference-read-beyond-disclosed",
                      "none", "--config-gate-failed", "none"], capsys)
    toks = __import__("shlex").split(out)
    d = {toks[i][2:]: toks[i + 1] for i in range(0, len(toks), 2)}
    assert rc == 0 and d["x-x7"] == "absent" and d["addendum-judge-status"] == "REFERENCE-MISMATCH"


def test_cl27_requires_attestations(tmp_path):
    p, a = w(tmp_path, "p.txt", PARENT), w(tmp_path, "a.txt", ADD)
    with pytest.raises(SystemExit):
        W.main(["cl27", "--parent-output", p, "--addendum-output", a])


def test_ord_halt1_and_halt16(tmp_path, capsys):
    p = w(tmp_path, "p.txt", PARENT)
    rc, out, _ = run(["ord", "--halt", "1", "--parent-output", p], capsys)
    toks = __import__("shlex").split(out)
    d = {toks[i][2:]: toks[i + 1] for i in range(0, len(toks), 2)}
    assert rc == 0 and d["x-ref"] == "17" and d["x-new"] == "0" and d["train-ok-new"] == "false"
    assert d["credit-token"].startswith("KEY ZLEG\t") and d["ni-token"].startswith("NI-PASS")
    a = w(tmp_path, "a16.txt", ADD16)
    rc, out, _ = run(["ord", "--halt", "16", "--addendum-output", a, "--hand", "x_ref=44", "--hand", "x_new=1"], capsys)
    toks = __import__("shlex").split(out)
    d = {toks[i][2:]: toks[i + 1] for i in range(0, len(toks), 2)}
    assert rc == 0 and d["n-ref"] == "45" and d["credit-token"].startswith("KEY ZLEG16\t")
    rc, _, _ = run(["ord", "--halt", "16", "--addendum-output", a, "--hand", "x_ref=43"], capsys)
    assert rc == W.EXIT_HAND


def test_never_executes_judge_and_record(tmp_path, capsys):
    p = w(tmp_path, "p.txt", PARENT)
    rec = tmp_path / "rec.json"
    rc, out, _ = run(["cu27", "--parent-output", p, "--judge", "/nonexistent/cu27_judge.py", "--csv", "c.csv",
                      "--record", str(rec)], capsys)
    assert rc == 0 and out.startswith("python3 /nonexistent/cu27_judge.py c.csv --")
    assert json.loads(rec.read_text())["x-r2g"] == 17


def test_cli_subprocess_exit_code(tmp_path):
    p = w(tmp_path, "p.txt", PARENT)
    r = subprocess.run([sys.executable, str(ROOT / "tools/judge_parent_wrap/judge_parent_wrap.py"), "cu27",
                        "--parent-output", p, "--hand", "x_r2g=99"], capture_output=True, text=True)
    assert r.returncode == 3
