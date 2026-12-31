"""Tests for tools/harness_metrics/tool_latency_scan.py. Synthetic transcripts in tmp_path only."""
from __future__ import annotations

import datetime as dt
import itertools
import json

import pytest

from tools.harness_metrics import tool_latency_scan as tls

NOW = dt.datetime.now(dt.timezone.utc).timestamp()
T0 = NOW - 86400
MARKER = "ZZSECRETMARKERZZ"
_uid = itertools.count()


def iso(t: float) -> str:
    return dt.datetime.fromtimestamp(t, dt.timezone.utc).isoformat().replace("+00:00", "Z")


def use(cid, t, name="Bash", side=False, **inp):
    return {"type": "assistant", "timestamp": iso(t), "isSidechain": side,
            "message": {"model": "m", "content": [{"type": "tool_use", "id": cid, "name": name, "input": inp}]}}


def res(cid, t, **extra):
    return {"type": "user", "timestamp": iso(t), **extra,
            "message": {"content": [{"type": "tool_result", "tool_use_id": cid, "content": MARKER}]}}


def call(cid, t, d, name="Bash", **inp):
    return [use(cid, t, name, **inp), res(cid, t + d)]


def att(t, event, command, ms, tool_use_id="x"):
    return {"type": "attachment", "uuid": f"u{next(_uid)}", "timestamp": iso(t),
            "attachment": {"type": "hook_success", "hookEvent": event, "hookName": event, "command": command,
                           "durationMs": ms, "toolUseID": tool_use_id}}


def stop_summary(t, command, ms, tool_use_id="x"):
    return {"type": "system", "subtype": "stop_hook_summary", "uuid": f"u{next(_uid)}", "timestamp": iso(t),
            "toolUseID": tool_use_id, "hookInfos": [{"command": command, "durationMs": ms}]}


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join((r if isinstance(r, str) else json.dumps(r)) + "\n" for r in rows))


def run(root, repo="/repo", days=14.0, jobs=1):
    calls, hooks, meta = tls.collect(str(root), days, repo, jobs, False)
    return tls.analyze(calls, hooks, meta)


def classes(report):
    return {c["class"]: c for c in report["classes"]}


@pytest.mark.parametrize("command, expected", [
    ("cd x && rtk git status", "git status"),
    ('CUDA_VISIBLE_DEVICES="" uv run pytest t', "uv run pytest"),
    ("timeout 30 uv run python a.py", "uv run python <script>"),
    ("sleep 290; ls", "sleep"),
    ("rtk proxy git -C /some/dir log --oneline", "git log"),
    ("uv run python -m tools.x.y --n 1", "uv run python -m tools.x.y"),
    ("uv run --with numpy python - <<'EOF'\nprint(1)\nEOF", "uv run python -c"),
    ("A=1 B='two words' nohup time make -j4", "make"),
    ("export X=1; cd /a/b; timeout -k 5 10m gh pr view 3", "gh pr"),
    ("# a comment\n/usr/bin/nvidia-smi --query-gpu=index", "nvidia-smi"),
    ('OUT="$(date +%s)"; rtk ls', "ls"),
    ("for f in a b; do cat $f; done", "for"),
    ("./scripts/queue_run.sh status", "queue_run.sh"),
    (f'X=$(echo "(" {MARKER})', "(other)"),
    (f'"{MARKER} with spaces" --x', "(other)"),
    ("", "(other)"),
])
def test_classify_bash(command, expected):
    assert tls.classify_bash(command) == expected


@pytest.mark.parametrize("command, expected", [
    ('python3 "$CLAUDE_PROJECT_DIR"/tools/harness_hooks/guard.py --x', "python3 guard.py"),
    ("/home/u/.claude/hooks/a.sh", "a.sh"),
    (f"bash -c 'echo {MARKER}'", "bash -c"),
    ("rtk hook claude", "rtk hook"),
    ("command hook 2", "command hook 2"),
    ('f="$CLAUDE_PROJECT_DIR/tools/h/guard.py"; [ -f "$f" ] || exit 0; python3 "$f"', "guard.py"),
    ("", "(none)"),
])
def test_hook_head(command, expected):
    assert tls.hook_head(command) == expected


def test_pairing_classes_subagents_and_duplicates(tmp_path):
    main = [*call("a", T0, 2, command="ls"), use("u", T0 + 5, command="ls"),
            *call("bg", T0 + 10, 1, command="make", run_in_background=True),
            use("ag", T0 + 20, "Agent", prompt=MARKER), res("ag", T0 + 21, toolUseResult={"status": "async_launched"}),
            *call("long", T0 + 30, 7 * 3600, command="ls"), "{broken \"tool_use\" line"]
    write(tmp_path / "proj" / "s1.jsonl", main)
    write(tmp_path / "proj" / "s2.jsonl", call("a", T0, 2, command="ls"))   # resumed-session copy
    write(tmp_path / "proj" / "s1" / "subagents" / "agent-1.jsonl",
          [use("sub", T0 + 40, "Read", side=True, file_path="/f"), res("sub", T0 + 43)])
    for root in (tmp_path, tmp_path / "proj"):          # projects dir and single project dir
        r = run(root)
        t = r["totals"]
        assert (t["timed_calls"], t["unmatched"], t["excluded"], t["unparsable_lines"]) == (4, 1, 1, 1)
        assert t["subagent_calls"] == 1
        c = classes(r)
        assert set(c) == {"ls", "make [bg]", "Agent [async]", "Read"}
        assert c["ls"]["n"] == 1 and c["ls"]["max"] == pytest.approx(2, abs=1e-3)
        assert c["Read"]["median"] == pytest.approx(3, abs=1e-3)
    assert classes(run(tmp_path, jobs=2)) == classes(run(tmp_path))


def test_replayed_blob_rows_are_ignored(tmp_path):
    blob = {"type": "api-request-blob", "message": use("a", T0, command="ls")["message"]}
    stamped = {**blob, "timestamp": iso(T0 + 500)}
    write(tmp_path / "p" / "s.jsonl", [blob, *call("a", T0, 2, command="ls"), blob, stamped])
    r = run(tmp_path)
    assert r["totals"]["timed_calls"] == 1
    assert r["classes"][0]["max"] == pytest.approx(2, abs=1e-3)


def test_call_started_split(tmp_path):
    rows = [use("a", T0, command="ls"), {"type": "call-started", "toolUseId": "a", "timestamp": iso(T0 + 4)},
            res("a", T0 + 10), *call("b", T0 + 20, 1, command="ls"),
            use("c", T0 + 30, command="ls"), {"type": "call-started", "toolUseId": "c", "timestamp": iso(T0 + 30.5)},
            res("c", T0 + 31)]
    write(tmp_path / "p" / "s.jsonl", rows)
    p = run(tmp_path)["pre_start"]
    assert (p["calls_with_start"], p["timed_calls"], p["bash_calls_with_start"]) == (2, 3, 2)
    assert p["wait"]["max"] == pytest.approx(4, abs=1e-3)
    assert p["exec"]["max"] == pytest.approx(6, abs=1e-3)
    assert p["bash_share_wait_ge_1_5s"] == 0.5


def test_sleep_episodes(tmp_path):
    rows = []
    for i, start in enumerate((0, 100, 200, 2000)):      # three polls, a 900 s+ gap, one poll
        rows += call(f"s{i}", T0 + start, 30, command="sleep 25; tail log")
    rows += call("short", T0 + 300, 5, command="sleep 3")    # under 20 s: not a poll
    write(tmp_path / "p" / "s.jsonl", rows)
    write(tmp_path / "p" / "t.jsonl", call("other", T0 + 50, 60, command="sleep 60"))   # other file
    s = run(tmp_path)["sleep_poll"]
    assert (s["calls"], s["episodes"], s["episodes_ge_3"]) == (5, 3, 1)
    assert s["hours"] == pytest.approx(180 / 3600, abs=1e-6)
    assert s["hours_in_episodes_ge_3"] == pytest.approx(90 / 3600, abs=1e-6)
    assert s["polls_per_episode_median"] == 1 and s["polls_per_episode_p90"] == 3
    assert s["top_values"][0] == {"sleep": "25", "calls": 4}


def test_hooks_both_shapes(tmp_path):
    rows = [att(T0, "PreToolUse", "python3 /x/guard.py", 40), att(T0 + 1, "PreToolUse", "python3 /x/guard.py", 60),
            stop_summary(T0 + 2, "/x/stop.sh", 100), att(T0 + 3, "Stop", "/x/both.sh", 7, "id1"),
            stop_summary(T0 + 3, "/x/both.sh", 7, "id1")]      # same run recorded twice
    write(tmp_path / "p" / "s.jsonl", rows + call("a", T0, 1, command="ls"))
    write(tmp_path / "p" / "copy.jsonl", rows)                 # copied rows keep their uuid
    h = run(tmp_path)["hooks"]
    assert h["runs"] == 4
    got = {(x["event"], x["head"]): x for x in h["by_hook"]}
    assert got[("PreToolUse", "python3 guard.py")]["runs"] == 2
    assert got[("PreToolUse", "python3 guard.py")]["median_ms"] == 50
    assert got[("Stop", "stop.sh")]["runs"] == got[("Stop", "both.sh")]["runs"] == 1


def test_edit_write_split(tmp_path):
    rows = [*call("a", T0, 1, "Edit", file_path="/repo/a.py"), *call("b", T0, 2, "Edit", file_path="/repo2/a.py"),
            *call("c", T0, 3, "Write", file_path="/repo/sub/../../etc/x")]
    write(tmp_path / "p" / "s.jsonl", rows)
    e = run(tmp_path, repo="/repo")["edit_write"]
    assert {k: v["n"] for k, v in e.items()} == {"Edit inside repo": 1, "Edit outside repo": 1,
                                                 "Write inside repo": 0, "Write outside repo": 1}


def test_days_filter(tmp_path):
    old = NOW - 10 * 86400
    write(tmp_path / "p" / "s.jsonl", [*call("old", old, 1, command="ls"), att(old, "Stop", "a.sh", 5),
                                       *call("new", T0, 1, command="ls")])
    assert run(tmp_path, days=3)["totals"]["timed_calls"] == 1
    assert run(tmp_path, days=3)["hooks"]["runs"] == 0
    assert run(tmp_path, days=30)["totals"]["timed_calls"] == 2


def test_privacy_examples_and_json(tmp_path, capsys):
    cmd = f"sleep 30; cat /private/{MARKER} {MARKER}"
    write(tmp_path / "p" / "s.jsonl", [*call("a", T0, 40, command=cmd),
                                       *call("b", T0, 1, "Edit", file_path=f"/repo/{MARKER}"),
                                       att(T0, "PreToolUse", f"python3 /{MARKER}/guard.py {MARKER}", 3)])
    out_json = tmp_path / "o.json"
    args = ["--root", str(tmp_path), "--jobs", "1", "--json", str(out_json), "--repo", "/repo"]
    assert tls.main(args) == 0
    out = capsys.readouterr().out
    assert MARKER not in out and MARKER not in out_json.read_text() and "/private" not in out
    assert "## 6. Edit/Write by location" in out
    assert tls.main(args + ["--examples", "1"]) == 0
    assert MARKER in capsys.readouterr().out
    assert MARKER not in out_json.read_text()


def test_exit_codes(tmp_path):
    assert tls.main(["--root", str(tmp_path / "missing")]) == 2
    (tmp_path / "empty").mkdir()
    assert tls.main(["--root", str(tmp_path / "empty")]) == 1
    write(tmp_path / "u" / "p" / "s.jsonl", [use("a", T0, command="ls")])      # unmatched only
    assert tls.main(["--root", str(tmp_path / "u"), "--jobs", "1"]) == 1
