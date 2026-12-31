#!/usr/bin/env python3
"""Claude Code tool-call latency scan: where agents spend wall time inside tool calls. Offline, read-only, stdlib
only. It reads the local transcripts under --root: a projects directory (`<project>/*.jsonl` and
`<project>/<session>/subagents/**/*.jsonl`) or one project directory.

    python3 -m tools.harness_metrics.tool_latency_scan [--root DIR] [--days 14] [--json OUT] [--repo DIR]
        [--jobs 4] [--top 40] [--examples 0]

Exit code: 0 ok; 1 no timed call in the window; 2 no transcript dir.

Privacy: the report holds command CLASSES and hook command heads (program and script file NAMES, no directories),
never full commands, file paths, prompts or result text. `--examples K` prints the first 80 characters of the K
slowest Bash commands to stdout for local debugging; it is off by default for that reason and is never written to
--json.

Definitions (every number in the report follows these):
  call        one `tool_use` id of an `assistant` row, with the `tool_result` of a `user` row (other row kinds,
              such as `api-request-blob` replays, are ignored). Rows repeated across files (resumed or forked sessions) count once; the copy in
              the largest file wins. Only calls whose tool_use row is inside the window count.
  timed call  a call with a `tool_result` row; latency = result timestamp - tool_use timestamp. It includes any
              permission wait and, for AskUserQuestion and the like, the time the user took. Calls with no result
              row ("unmatched") and latencies < 0 or > 6 h ("excluded") are counted and left out of every table.
  class       tool name. For Bash, the command word after stripping `cd X &&`, env assignments, `rtk`/`rtk proxy`,
              `timeout N`, `nohup`, `time`; `uv run <cmd>`, `git <sub>`, `gh <sub>` are two-word classes. Only the
              first command of a compound line is classed. ` [bg]` = background call (latency is the launch only),
              ` [async]` = agent launched asynchronously. A word that is not a plain program name is `(other)`.
  total h     sum of latencies. Calls that ran in parallel are each counted in full, so this is not elapsed time.
  percentile  nearest rank: sorted[min(n-1, int(p*n))]. The median is the usual mean-of-middle-two median.
  pre-start   only for calls with a `call-started` row. wait = start - use, the time before execution begins:
  wait        permission prompt, auto-mode classifier, PreToolUse hooks. exec = result - start.
  sleep poll  a timed Bash call whose command contains `sleep <N>` (anywhere in the text) and ran >= 20 s.
  episode     consecutive sleep-poll calls of one transcript file, each starting < 900 s after the previous one's
              result. Hours of an episode = sum of its calls' latencies (gaps between polls are not included).
  hook run    one hook duration from an `attachment` row or a `system` row's `hookInfos`; a Stop hook recorded in
              both is counted once. A run without `durationMs` is not counted. `command hook [N]` is the label some
              transcripts record in place of the command.
  repo split  Edit/Write by whether `file_path` is lexically under --repo (symlinks are not resolved).

Not measured: model thinking time, time between turns, calls whose result row is missing.
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import datetime as dt
import glob
import json
import os
import re
import shlex
import statistics
import sys

THRESHOLDS = (1, 5, 20, 60, 280)
MAX_LATENCY = 6 * 3600.0
SLOW_WAIT = 1.5
POLL_MIN_S, EPISODE_GAP_S, LONG_EPISODE = 20.0, 900.0, 3

_SEP = r"(?:\s*(?:&&|;|\n)\s*)"
_WORD = r"""(?:"(?:\\.|[^"\\])*"|'[^']*'|[^\s;&|"']+)"""
# An assignment value: quoted strings, one flat $(...), or plain characters. Anything nested fails to match, and the
# command is then classed `(other)` instead of leaking a word from inside the substitution.
_VALUE = r"""(?:"(?:\\.|[^"\\])*"|'[^']*'|\$\([^()]*\)|\$(?!\()|[^\s;&|"'$()`])*"""
_PREFIX = re.compile(
    r"\s+|#[^\n]*(?:\n|$)|[({]\s*"
    rf"|cd(?:\s+{_WORD})?{_SEP}"
    rf"|(?:export|source|set|unset|ulimit|umask)\s[^;&\n]*{_SEP}"
    rf"|[A-Za-z_]\w*\+?={_VALUE}(?:{_SEP}|\s+)"
    r"|rtk\s+(?:proxy\s+)?|(?:nohup|time|sudo|env)\s+"
    r"|timeout\s+(?:(?:-k|-s|--kill-after|--signal)(?:\s+|=)\S+\s+|--?[A-Za-z-]+\s+)*\S+\s+")
_SAFE = re.compile(r"\[\[?|[A-Za-z0-9_.+-]{1,40}")
_SUB = re.compile(r"[a-z][a-z0-9-]{0,30}")
_SLEEP = re.compile(r"\bsleep\s+(\d+(?:\.\d+)?[smhd]?)(?![\w.])")
_UV_ARG_FLAGS = {"--with", "--python", "-p", "--project", "--directory", "--extra", "--group", "--env-file"}
_GIT_ARG_FLAGS = {"-C", "-c", "--git-dir", "--work-tree", "-R", "--repo"}
_SCRIPT = re.compile(r"(?<![\w.+-])[A-Za-z0-9_+-][A-Za-z0-9_.+-]{0,60}\.(?:py|sh|js|mjs|ts)\b")
_SHELL_TESTS = {"[", "[[", "test", "if"}
_INTERPRETERS = {"bash", "sh", "zsh", "python", "python3", "node", "perl", "uv", "rtk", "env"}


def _name(word: str) -> str:
    """Base name of a command word if it is a plain program name, else `(other)`."""
    base = word.strip("\"'").rstrip(";&|)").rsplit("/", 1)[-1].strip("\"'")
    return base if _SAFE.fullmatch(base) else "(other)"


def _skip_flags(words: list[str], arg_flags: set[str]) -> list[str]:
    i = 0
    while i < len(words) and words[i].startswith("-") and words[i] != "-":
        i += 2 if words[i] in arg_flags else 1
    return words[i:]


def classify_bash(command: str) -> str:
    pos = 0
    while True:
        m = _PREFIX.match(command, pos)
        if not m or m.end() == pos:
            break
        pos = m.end()
    words = command[pos:pos + 2000].split()
    if not words:
        return "(other)"
    # A quoted first word is read whole, so a quoted sentence cannot pass as a name through its first word.
    quoted = words[0][0] in "\"'"
    first = re.compile(_WORD).match(command, pos) if quoted else None
    if quoted and not first:
        return "(other)"
    a = _name(first.group() if first else words[0])
    if a == "uv" and words[1:2] == ["run"]:
        rest = _skip_flags([w for w in words[2:] if w != "--"], _UV_ARG_FLAGS - {"-m"})
        if not rest:
            return "uv run"
        b = _name(rest[0])
        if b not in ("python", "python3"):
            return f"uv run {b}"
        args = rest[1:]
        if "-m" in args[:4] and args.index("-m") + 1 < len(args):
            return f"uv run python -m {_name(args[args.index('-m') + 1])}"
        if not args or args[0] in ("-c", "-") or args[0].startswith("<<"):
            return "uv run python -c"
        return "uv run python <script>"
    if a in ("git", "gh"):
        rest = _skip_flags(words[1:], _GIT_ARG_FLAGS)
        sub = rest[0].rstrip(";&|)") if rest else ""
        return f"{a} {sub}" if _SUB.fullmatch(sub) else a
    return a


def hook_head(command: str) -> str:
    """Program name, plus the script or subcommand name when the program is an interpreter or wrapper."""
    if not command:
        return "(none)"
    if re.fullmatch(r"command hook(?: \d+)?", command):     # the transcript's own label: no command was recorded
        return command
    try:
        words = shlex.split(command[:2000])
    except ValueError:
        words = command[:2000].split()
    while words and re.match(r"[A-Za-z_]\w*=", words[0]):
        words = words[1:]
    if not words:
        return "(other)"
    a = _name(words[0])
    if a in _SHELL_TESTS or words[0].startswith(("[", "if ")):     # `[ -f "$f" ] && python3 "$f"` style guards
        script = _SCRIPT.search(command[:2000])
        return script.group() if script else a
    if a not in _INTERPRETERS:
        return a
    rest = words[1:]
    if a == "uv" and rest[:1] == ["run"]:
        rest = _skip_flags(rest[1:], _UV_ARG_FLAGS)
        if rest and _name(rest[0]) in ("python", "python3"):
            rest = rest[1:]
    if "-c" in rest[:2]:
        return f"{a} -c"
    rest = _skip_flags(rest, {"-m"} if a == "uv" else set())
    return f"{a} {_name(rest[0])}" if rest else a


def _ts(s) -> float | None:
    try:
        return dt.datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()
    except (AttributeError, ValueError):
        return None


def scan_file(job: tuple[str, str, bool]) -> tuple[dict, list, int]:
    """(path, repo, keep_commands) -> ({tool_use id: fields}, hook rows, unparsable candidate lines). Command text
    and file paths are reduced to classes and flags here and leave the worker only when keep_commands is set."""
    path, repo, keep = job
    calls: dict[str, dict] = {}
    hooks: list[tuple] = []
    bad = 0
    try:
        fh = open(path, errors="replace")
    except OSError:
        return calls, hooks, bad
    with fh:
        for line in fh:
            if not ('"tool_use"' in line or '"tool_result"' in line or '"call-started"' in line
                    or "durationMs" in line):
                continue
            try:
                d = json.loads(line)
                kind, t = d.get("type"), _ts(d.get("timestamp"))
            except (ValueError, AttributeError):
                bad += 1
                continue
            if kind == "call-started":
                if d.get("toolUseId") and t is not None:
                    calls.setdefault(d["toolUseId"], {}).setdefault("start", t)
                continue
            if kind == "system":
                for i, h in enumerate(d.get("hookInfos") or []):
                    if isinstance(h, dict) and h.get("durationMs") is not None and t is not None:
                        sub = str(d.get("subtype") or "system")
                        event = "Stop" if sub.startswith("stop_hook") else sub
                        hooks.append(("sys", (d.get("uuid") or (path, t), i), t, event,
                                      hook_head(str(h.get("command") or "")), float(h["durationMs"]),
                                      (d.get("toolUseID"), h.get("command"))))
                continue
            if kind == "attachment":
                a = d.get("attachment")
                if isinstance(a, dict) and a.get("durationMs") is not None and t is not None:
                    event = str(a.get("hookEvent") or a.get("hookName") or a.get("type") or "?")
                    hooks.append(("att", d.get("uuid") or (path, t, a.get("command")), t, event,
                                  hook_head(str(a.get("command") or "")), float(a["durationMs"]),
                                  (a.get("toolUseID"), a.get("command"))))
                continue
            # Only these two row kinds are the conversation; `api-request-blob` rows replay the same blocks.
            if kind not in ("assistant", "user") or t is None:
                continue
            content = (d.get("message") or {}).get("content")
            if not isinstance(content, list):
                continue
            for b in content:
                if not isinstance(b, dict):
                    continue
                if b.get("type") == "tool_result" and b.get("tool_use_id"):
                    c = calls.setdefault(b["tool_use_id"], {})
                    c.setdefault("res", t)
                    r = d.get("toolUseResult")
                    if isinstance(r, dict):
                        c["bg_res"] = bool(r.get("backgroundTaskId"))
                        c["async"] = r.get("status") == "async_launched"
                elif b.get("type") == "tool_use" and b.get("id"):
                    c = calls.setdefault(b["id"], {})
                    if "use" in c:
                        continue
                    name = str(b.get("name") or "?")
                    inp = b.get("input") if isinstance(b.get("input"), dict) else {}
                    c.update(use=t, tool=name if re.fullmatch(r"[\w.:-]{1,100}", name) else "(other)",
                             side=bool(d.get("isSidechain")), bg=bool(inp.get("run_in_background")))
                    cmd = inp.get("command")
                    if name == "Bash" and isinstance(cmd, str):
                        c["cls"] = classify_bash(cmd)
                        c["sleeps"] = sorted(set(_SLEEP.findall(cmd)))
                        if keep:
                            c["cmd"] = " ".join(cmd[:400].split())[:80]
                    fp = inp.get("file_path")
                    if name in ("Edit", "Write") and isinstance(fp, str):
                        c["in_repo"] = os.path.normpath(fp).startswith(repo.rstrip(os.sep) + os.sep)
    return calls, hooks, bad


def find_transcripts(root: str, since: float) -> list[str]:
    """Transcripts modified at or after `since`, largest first (that order decides which duplicate row wins)."""
    base = glob.escape(root)
    found: set[str] = set()
    for pat in (("*.jsonl",), ("*", "*.jsonl"), ("*", "subagents", "**", "*.jsonl"),
                ("*", "*", "subagents", "**", "*.jsonl")):
        found.update(glob.glob(os.path.join(base, *pat), recursive=True))
    sized = []
    for p in found:
        try:
            st = os.stat(p)
        except OSError:
            continue
        if st.st_mtime >= since:
            sized.append((-st.st_size, p))
    return [p for _, p in sorted(sized)]


def collect(root: str, days: float, repo: str, jobs: int, keep: bool) -> tuple[dict, list, dict]:
    since = dt.datetime.now(dt.timezone.utc).timestamp() - days * 86400
    paths = find_transcripts(root, since)
    work = [(p, repo, keep) for p in paths]
    if jobs > 1 and len(work) > 1:
        with concurrent.futures.ProcessPoolExecutor(jobs) as pool:
            results = list(pool.map(scan_file, work, chunksize=4))
    else:
        results = [scan_file(w) for w in work]
    calls: dict[str, dict] = {}
    raw_hooks: list[tuple] = []
    bad = 0
    for path, (file_calls, file_hooks, file_bad) in zip(paths, results):
        bad += file_bad
        raw_hooks += file_hooks
        for cid, c in file_calls.items():
            have = calls.setdefault(cid, {})
            if "use" in c and "file" not in have:
                have["file"] = path
            for k, v in c.items():
                have.setdefault(k, v)
    calls = {k: c for k, c in calls.items() if "use" in c and c["use"] >= since}
    att_stop = {h[6] for h in raw_hooks if h[0] == "att" and h[3] == "Stop"}
    seen: set = set()
    hooks = []
    for src, key, t, event, head, ms, pair in raw_hooks:
        if t < since or (src, key) in seen or (src == "sys" and pair in att_stop):
            continue
        seen.add((src, key))
        hooks.append((event, head, ms))
    return calls, hooks, {"files": len(paths), "unparsable_lines": bad}


def _q(v: list[float], p: float) -> float:
    return v[min(len(v) - 1, int(p * len(v)))]


def _dist(values: list[float]) -> dict:
    v = sorted(values)
    if not v:
        return {"n": 0, "total_h": 0.0, "median": 0.0, "p90": 0.0, "p99": 0.0, "max": 0.0}
    return {"n": len(v), "total_h": sum(v) / 3600, "median": statistics.median(v), "p90": _q(v, .9),
            "p99": _q(v, .99), "max": v[-1]}


def _class_of(c: dict) -> str:
    key = c.get("cls", c["tool"]) if c["tool"] == "Bash" else c["tool"]
    if c["tool"] in ("Agent", "Task") and c.get("async"):
        return key + " [async]"
    return key + " [bg]" if c.get("bg") or c.get("bg_res") else key


def analyze(calls: dict, hooks: list, meta: dict) -> dict:
    timed, unmatched, excluded = [], 0, 0
    for c in calls.values():
        if "res" not in c:
            unmatched += 1
        elif not 0 <= c["res"] - c["use"] <= MAX_LATENCY:
            excluded += 1
        else:
            c["d"] = c["res"] - c["use"]
            timed.append(c)
    total_s = sum(c["d"] for c in timed)
    shares = []
    for thr in THRESHOLDS:
        over = [c["d"] for c in timed if c["d"] >= thr]
        shares.append({"ge_s": thr, "n": len(over), "hours": sum(over) / 3600,
                       "share": sum(over) / total_s if total_s else 0.0})
    classes = collections.defaultdict(list)
    for c in timed:
        classes[_class_of(c)].append(c["d"])
    class_rows = sorted(({"class": k, **_dist(v)} for k, v in classes.items()), key=lambda r: -r["total_h"])

    started = [c for c in timed if "start" in c and c["use"] <= c["start"] <= c["res"]]
    bash_started = [c for c in started if c["tool"] == "Bash"]
    pre = {"calls_with_start": len(started), "timed_calls": len(timed),
           "wait": _dist([c["start"] - c["use"] for c in started]),
           "exec": _dist([c["res"] - c["start"] for c in started]),
           "bash_calls_with_start": len(bash_started),
           "bash_share_wait_ge_1_5s": (sum(c["start"] - c["use"] >= SLOW_WAIT for c in bash_started)
                                       / len(bash_started)) if bash_started else 0.0}

    polls = [c for c in timed if c.get("sleeps") and c["d"] >= POLL_MIN_S]
    values = collections.Counter(v for c in polls for v in c["sleeps"])
    by_file = collections.defaultdict(list)
    for c in polls:
        by_file[c["file"]].append(c)
    episodes: list[list[dict]] = []
    for seq in by_file.values():
        seq.sort(key=lambda c: c["use"])
        episodes.append([seq[0]])
        for prev, c in zip(seq, seq[1:]):
            if c["use"] - prev["res"] < EPISODE_GAP_S:
                episodes[-1].append(c)
            else:
                episodes.append([c])
    sizes = sorted(len(e) for e in episodes)
    long_eps = [e for e in episodes if len(e) >= LONG_EPISODE]
    sleep = {"calls": len(polls), "hours": sum(c["d"] for c in polls) / 3600,
             "top_values": [{"sleep": v, "calls": n} for v, n in values.most_common(10)],
             "episodes": len(episodes), "polls_per_episode_median": statistics.median(sizes) if sizes else 0,
             "polls_per_episode_p90": _q(sizes, .9) if sizes else 0, "episodes_ge_3": len(long_eps),
             "hours_in_episodes_ge_3": sum(c["d"] for e in long_eps for c in e) / 3600}

    by_hook = collections.defaultdict(list)
    for event, head, ms in hooks:
        by_hook[(event, head)].append(ms)
    hook_rows = []
    for (event, head), v in by_hook.items():
        v.sort()
        hook_rows.append({"event": event, "head": head, "runs": len(v), "total_min": sum(v) / 60000,
                          "median_ms": statistics.median(v), "p90_ms": _q(v, .9), "p99_ms": _q(v, .99)})
    hook_rows.sort(key=lambda r: -r["total_min"])
    all_ms = [ms for _, _, ms in hooks]

    split = {}
    for tool in ("Edit", "Write"):
        for inside, label in ((True, "inside repo"), (False, "outside repo")):
            split[f"{tool} {label}"] = _dist([c["d"] for c in timed if c["tool"] == tool
                                              and c.get("in_repo") is inside])
    return {"totals": {**meta, "timed_calls": len(timed), "subagent_calls": sum(c["side"] for c in timed),
                       "unmatched": unmatched, "excluded": excluded, "hours": total_s / 3600, "at_least": shares},
            "classes": class_rows, "pre_start": pre, "sleep_poll": sleep,
            "hooks": {"runs": len(all_ms), "hours": sum(all_ms) / 3.6e6,
                      "median_ms": statistics.median(all_ms) if all_ms else 0.0, "by_hook": hook_rows},
            "edit_write": split}


def _row(name: str, d: dict) -> str:
    return (f"| {name} | {d['n']} | {d['total_h']:.2f} | {d['median']:.2f} | {d['p90']:.2f} | {d['p99']:.1f} | "
            f"{d['max']:.0f} |")


_HEAD = ["| {} | n | total h | median s | p90 s | p99 s | max s |", "|---|---|---|---|---|---|---|"]


def _head(first: str) -> list[str]:
    return [_HEAD[0].format(first), _HEAD[1]]


def render(r: dict, top: int) -> list[str]:
    t, p, s, h = r["totals"], r["pre_start"], r["sleep_poll"], r["hooks"]
    out = ["## 1. totals", "",
           f"files {t['files']}; timed calls {t['timed_calls']} ({t['subagent_calls']} in subagents); tool wall "
           f"{t['hours']:.1f} h; unmatched {t['unmatched']}; excluded {t['excluded']}; unparsable lines "
           f"{t['unparsable_lines']}", "", "| latency >= | calls | hours | share of time |", "|---|---|---|---|"]
    out += [f"| {a['ge_s']} s | {a['n']} | {a['hours']:.1f} | {100 * a['share']:.1f} % |" for a in t["at_least"]]
    out += ["", f"## 2. classes by total time (top {min(top, len(r['classes']))} of {len(r['classes'])})", ""]
    out += _head("class") + [_row(c["class"], c) for c in r["classes"][:top]]
    out += ["", "## 3. pre-start wait", "",
            f"{p['calls_with_start']} of {p['timed_calls']} timed calls have a call-started row; only they are here.",
            ""] + _head("span") + [_row("wait", p["wait"]), _row("exec", p["exec"])]
    out += ["", f"Bash calls with wait >= {SLOW_WAIT} s: {100 * p['bash_share_wait_ge_1_5s']:.1f} % of "
                f"{p['bash_calls_with_start']}", "", "## 4. fixed-sleep polling", "",
            f"sleep-poll calls {s['calls']}, {s['hours']:.1f} h",
            "top sleep values (value: calls): " + (", ".join(f"{v['sleep']}: {v['calls']}" for v in s["top_values"])
                                                   or "none"),
            f"episodes {s['episodes']}; polls per episode median {s['polls_per_episode_median']:g}, p90 "
            f"{s['polls_per_episode_p90']}; episodes with >= {LONG_EPISODE} polls {s['episodes_ge_3']}, "
            f"holding {s['hours_in_episodes_ge_3']:.1f} h", "", "## 5. hooks", "",
            f"runs {h['runs']}, {h['hours']:.2f} h, median {h['median_ms']:.0f} ms", "",
            "| event | command head | runs | total min | median ms | p90 ms | p99 ms |", "|---|---|---|---|---|---|---|"]
    out += [f"| {x['event']} | {x['head']} | {x['runs']} | {x['total_min']:.1f} | {x['median_ms']:.0f} | "
            f"{x['p90_ms']:.0f} | {x['p99_ms']:.0f} |" for x in h["by_hook"][:top]]
    out += ["", "## 6. Edit/Write by location", ""] + _head("tool and location")
    out += [_row(k, v) for k, v in r["edit_write"].items()]
    return out + [""]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", default=os.path.expanduser("~/.claude/projects"))
    ap.add_argument("--days", type=float, default=14.0)
    ap.add_argument("--json", help="also write the report data here")
    ap.add_argument("--repo", default=os.getcwd(), help="Edit/Write location split (default: current directory)")
    ap.add_argument("--jobs", type=int, default=min(4, os.cpu_count() or 1), help="worker processes")
    ap.add_argument("--top", type=int, default=40, help="rows printed per table (--json has all)")
    ap.add_argument("--examples", type=int, default=0, metavar="K",
                    help="print 80 characters of the K slowest Bash commands (off by default: shows command text)")
    a = ap.parse_args(argv)
    if not os.path.isdir(a.root):
        print(f"no transcript dir: {a.root}", file=sys.stderr)
        return 2
    calls, hooks, meta = collect(a.root, a.days, os.path.abspath(a.repo), a.jobs, a.examples > 0)
    report = analyze(calls, hooks, meta)
    if not report["totals"]["timed_calls"]:
        print("no timed call in window (empty result is a failure, not a zero)", file=sys.stderr)
        return 1
    print(f"# Claude Code tool latency scan — last {a.days:g} days")
    print("definitions: see the module docstring\n")
    print("\n".join(render(report, a.top)))
    if a.examples > 0:
        print(f"## slowest Bash commands (--examples {a.examples}; local debugging only)\n")
        slow = sorted((c for c in calls.values() if "d" in c and "cmd" in c), key=lambda c: -c["d"])
        for c in slow[:a.examples]:
            print(f"{c['d']:8.1f}s  {c['cmd']}")
    if a.json:
        with open(a.json, "w") as fh:
            json.dump({"days": a.days, **report}, fh, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
