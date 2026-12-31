"""Claude API batch pipeline: cached shared context -> Batch -> structured output -> agent escalation.

Stages (each a subcommand; state lives in one JSON file so stages can run in different sessions):
  plan      free. count_tokens on prefix + one item, cost range. Spends nothing.
  submit    metered. Needs --yes. Creates the batch. (No pre-warm: max_tokens=0 is rejected in batches, and a sync warm without
            output_config.format did not match the batch prefix in the 2026-12-15 test.)
  collect   polls/reads results -> results.jsonl, cache-hit stats, flags low-confidence items.
  stage     free. Copies an explicit file list into a manifest-verified sandbox (protected names refused).
  escalate  metered. Tool Runner agent (read-only tools, sandbox only) re-examines flagged items; the final answer is
            structured JSON and every quoted evidence span is machine-checked against the file.

API features used: prompt caching (1h TTL on the shared block), Message Batches (-50%),
structured outputs (output_config.format), effort, count_tokens, Tool Runner (@beta_tool).
Run:  with-anthropic-key uv run python -m tools.claude_batch.pipeline <cmd> ...
"""
from __future__ import annotations

import argparse, fnmatch, hashlib, json, shutil, sys, time
from pathlib import Path

DEFAULT_MODEL = "claude-opus-5-5"
# $/MTok (input, output) - cached table 2026-11-03; cache read multiplier per shared/prompt-caching.md
PRICES = {"claude-opus-5-5": (4.0, 20.0, 0.05), "claude-sonnet-5-5": (2.0, 10.0, 0.05),
          "claude-haiku-5-5": (0.1, 0.5, 0.1), "claude-fable-5-2": (8.0, 40.0, 0.025)}
BATCH_DISCOUNT, WRITE_1H = 0.5, 2.0

SCHEMA = {
    "type": "object",
    "properties": {
        "answer": {"type": "string"},
        "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
        "needs_followup": {"type": "boolean"},
        "followup_reason": {"type": "string"},
    },
    "required": ["answer", "confidence", "needs_followup", "followup_reason"],
    "additionalProperties": False,
}
FINAL_SCHEMA = {
    "type": "object",
    "properties": {
        "answer": {"type": "string"},
        "resolved": {"type": "boolean"},
        "evidence": {"type": "array", "items": {
            "type": "object",
            "properties": {"file": {"type": "string"}, "quote": {"type": "string"}},
            "required": ["file", "quote"], "additionalProperties": False}},
    },
    "required": ["answer", "resolved", "evidence"],
    "additionalProperties": False,
}
# Names the agent may never be shown. Enforced at stage time (fail-closed) - the sandbox, not the model, is the control.
DENY_GLOBS = ("WITHHELD_RUNS*", "*.bak*", "*sealed*", "*SEALED*", "*.env", "env", "*secret*", "*credential*",
              "*.pem", "*.key", "id_rsa*", ".git*", "API_BATCH_DENY*")
MANIFEST = ".sandbox_manifest.json"
INSTRUCTIONS = ("You analyse one item at a time against the shared reference context below. "
                "Answer from the context only; if it is insufficient set needs_followup=true and say why. "
                "Keep followup_reason empty when needs_followup is false.")


# ---------- request construction (pure, unit-tested) ----------
def build_system(task: str, context: str) -> list[dict]:
    """Stable prefix first; the 1h cache breakpoint sits on the LAST shared block, never on per-item text."""
    return [{"type": "text", "text": f"{INSTRUCTIONS}\n\nTask: {task}"},
            {"type": "text", "text": f"<context>\n{context}\n</context>",
             "cache_control": {"type": "ephemeral", "ttl": "1h"}}]


def build_params(model: str, system: list[dict], item: dict, max_tokens: int, effort: str) -> dict:
    return {"model": model, "max_tokens": max_tokens, "system": system,
            "output_config": {"effort": effort, "format": {"type": "json_schema", "schema": SCHEMA}},
            "messages": [{"role": "user", "content": f"<item id=\"{item['id']}\">\n{item['text']}\n</item>"}]}


def read_items(path: Path) -> list[dict]:
    items = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    ids = [i["id"] for i in items]
    if len(set(ids)) != len(ids):
        raise SystemExit("duplicate item ids")
    for i in items:
        if not str(i["id"]).replace("-", "").replace("_", "").isalnum() or len(str(i["id"])) > 64:
            raise SystemExit(f"custom_id must be [A-Za-z0-9_-]{{1,64}}: {i['id']!r}")
    return items


def estimate(model: str, prefix_tokens: int, item_tokens: int, n: int, max_tokens: int, typical_out: int) -> dict:
    pin, pout, rd = PRICES[model]
    per = lambda t, p: t / 1e6 * p * BATCH_DISCOUNT
    best_in = per(prefix_tokens, pin) * WRITE_1H + (n - 1) * per(prefix_tokens, pin) * rd + n * per(item_tokens, pin)
    worst_in = n * (per(prefix_tokens, pin) * WRITE_1H + per(item_tokens, pin))
    return {"input_best_usd": best_in, "input_worst_usd": worst_in,
            "output_typical_usd": n * per(typical_out, pout), "output_cap_usd": n * per(max_tokens, pout)}


# ---------- result parsing ----------
def parse_result(r) -> dict:
    cid, res = r.custom_id, r.result
    if res.type != "succeeded":
        return {"id": cid, "status": res.type, "error": getattr(res, "error", None) and str(res.error)}
    m = res.message
    if m.stop_reason == "refusal":
        return {"id": cid, "status": "refusal", "category": getattr(m.stop_details, "category", None)}
    if m.stop_reason == "max_tokens":
        return {"id": cid, "status": "truncated"}
    text = next((b.text for b in m.content if b.type == "text"), "")
    u = m.usage
    out = {"id": cid, "status": "ok", "usage": {"in": u.input_tokens, "out": u.output_tokens,
           "cache_write": u.cache_creation_input_tokens or 0, "cache_read": u.cache_read_input_tokens or 0}}
    try:
        out["data"] = json.loads(text)
    except json.JSONDecodeError:
        out["status"] = "bad_json"
    return out


def needs_escalation(rec: dict) -> bool:
    if rec["status"] != "ok":
        return True            # failed/truncated/refused items also get a second look
    d = rec["data"]
    return bool(d["needs_followup"]) or d["confidence"] == "low"


# ---------- stages ----------
def cmd_plan(a, client):
    items, ctx = read_items(Path(a.items)), Path(a.context).read_text(encoding="utf-8")
    system = build_system(a.task, ctx)
    pre = client.messages.count_tokens(model=a.model, system=system,
                                       messages=[{"role": "user", "content": "x"}]).input_tokens
    one = client.messages.count_tokens(model=a.model, system=system,
                                       messages=[{"role": "user", "content": items[0]["text"]}]).input_tokens - pre
    e = estimate(a.model, pre, max(one, 1), len(items), a.max_tokens, a.typical_out)
    print(f"items={len(items)} prefix_tokens={pre} item_tokens~{one} model={a.model}")
    print("min cacheable prefix is 512-4096 tokens depending on model; below it caching silently does nothing")
    print(f"input  USD  best={e['input_best_usd']:.4f}  worst(no cache hits)={e['input_worst_usd']:.4f}")
    print(f"output USD  typical={e['output_typical_usd']:.4f}  cap={e['output_cap_usd']:.4f}  (batch -50% applied)")


def cmd_submit(a, client):
    if not a.yes:
        raise SystemExit("metered: re-run with --yes after reviewing `plan`")
    items, ctx = read_items(Path(a.items)), Path(a.context).read_text(encoding="utf-8")
    system = build_system(a.task, ctx)
    from anthropic.types.message_create_params import MessageCreateParamsNonStreaming as P
    from anthropic.types.messages.batch_create_params import Request
    b = client.messages.batches.create(requests=[
        Request(custom_id=str(i["id"]), params=P(**build_params(a.model, system, i, a.max_tokens, a.effort)))
        for i in items])
    Path(a.state).write_text(json.dumps({"batch_id": b.id, "model": a.model, "ids": [str(i["id"]) for i in items],
                                         "items": a.items, "context": a.context, "task": a.task,
                                         "submitted": time.time()}, indent=1))
    print("batch", b.id, b.processing_status, "state ->", a.state)


def cmd_collect(a, client):
    st = json.loads(Path(a.state).read_text())
    while True:
        b = client.messages.batches.retrieve(st["batch_id"])
        if b.processing_status == "ended" or not a.wait:
            break
        print("processing:", b.request_counts.processing, file=sys.stderr); time.sleep(a.poll)
    if b.processing_status != "ended":
        return print("not ended yet:", b.processing_status, dict(b.request_counts))
    recs = {r.custom_id: parse_result(r) for r in client.messages.batches.results(st["batch_id"])}  # unordered
    missing = set(st["ids"]) - set(recs)
    Path(a.out).write_text("".join(json.dumps(recs[i], ensure_ascii=False) + "\n" for i in st["ids"] if i in recs))
    ok = [r for r in recs.values() if r["status"] == "ok"]
    cr = sum(r["usage"]["cache_read"] for r in ok); cw = sum(r["usage"]["cache_write"] for r in ok)
    flagged = [i for i, r in recs.items() if needs_escalation(r)]
    st["flagged"] = flagged; Path(a.state).write_text(json.dumps(st, indent=1))
    print(f"ok={len(ok)}/{len(st['ids'])} missing={len(missing)} cache_read_tok={cr} cache_write_tok={cw}")
    print(f"cache hit share of cached tokens: {cr / max(cr + cw, 1):.0%}  (0% => a silent invalidator or prefix too short)")
    print(f"flagged for escalation: {len(flagged)} -> {flagged[:10]}")


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def denied(name: str) -> bool:
    return any(fnmatch.fnmatch(part, g) for part in Path(name).parts for g in DENY_GLOBS)


def stage(dest: Path, files: list[Path]) -> dict:
    """Copy an explicit file list into a fresh sandbox + manifest. Refuses protected names; never walks directories."""
    if dest.exists() and any(dest.iterdir()):
        raise SystemExit(f"sandbox must be new/empty: {dest}")
    bad = [str(f) for f in files if denied(str(f)) or not f.is_file()]
    if bad:
        raise SystemExit(f"refused (protected name or not a file): {bad}")
    dest.mkdir(parents=True, exist_ok=True)
    man = {}
    for f in files:
        if f.name in man:
            raise SystemExit(f"basename collision: {f.name}")
        shutil.copy2(f, dest / f.name)
        man[f.name] = _sha((dest / f.name).read_bytes())
    (dest / MANIFEST).write_text(json.dumps(man, indent=1))
    return man


def load_sandbox(root: Path) -> dict:
    """Fail-closed: the tool root must be a staged sandbox; extra or modified files are an error."""
    mf = root / MANIFEST
    if not mf.is_file():
        raise SystemExit(f"{root} is not a staged sandbox (no {MANIFEST}); use `stage`")
    man = json.loads(mf.read_text())
    on_disk = {p.name for p in root.iterdir()} - {MANIFEST}
    if on_disk != set(man) or any(denied(n) for n in man):
        raise SystemExit("sandbox contents differ from manifest or contain a protected name")
    for n, h in man.items():
        if _sha((root / n).read_bytes()) != h:
            raise SystemExit(f"sandbox file modified since stage: {n}")
    return man


def make_tools(root: Path):
    """Read-only tools over a staged allowlist (flat dir, manifest-verified). No write, no shell, no traversal."""
    from anthropic import beta_tool
    root = root.resolve(); man = load_sandbox(root)

    def get(name: str) -> str:
        if name not in man:
            raise ValueError(f"not in sandbox: {name}; available: {sorted(man)}")
        return (root / name).read_text(encoding="utf-8", errors="replace")

    @beta_tool
    def list_files() -> str:
        """List the files available to read."""
        return "\n".join(sorted(man))

    @beta_tool
    def read_file(path: str, max_chars: int = 20000) -> str:
        """Read one sandbox file by name.

        Args:
            path: File name exactly as listed by list_files.
            max_chars: Truncate output to this many characters.
        """
        return get(path)[:max_chars]

    @beta_tool
    def grep(pattern: str) -> str:
        """Find lines containing a literal substring across all sandbox files (first 50 hits).

        Args:
            pattern: Literal text to search for.
        """
        hits = [f"{n}:{i}: {line[:200]}" for n in sorted(man)
                for i, line in enumerate(get(n).splitlines(), 1) if pattern in line]
        return "\n".join(hits[:50]) or "no match"

    return [list_files, read_file, grep]


def _norm(t: str) -> str:
    return " ".join(t.split())


def verify_evidence(data: dict, root: Path, man: dict) -> dict:
    """Every quoted span must really occur in the cited sandbox file (catches fabricated citations)."""
    bad = []
    for e in data.get("evidence", []):
        ok = e["file"] in man and _norm(e["quote"]) in _norm((root / e["file"]).read_text(encoding="utf-8"))
        if not ok:
            bad.append(e)
    return {"evidence_ok": not bad and bool(data.get("evidence")), "bad_evidence": bad}


def parse_final(message) -> dict:
    if message is None:
        return {"status": "no_message"}
    if message.stop_reason == "refusal":
        return {"status": "refusal"}
    if message.stop_reason == "max_tokens":
        return {"status": "truncated"}
    text = next((b.text for b in message.content if b.type == "text"), "")
    try:
        return {"status": "ok", "data": json.loads(text)}
    except json.JSONDecodeError:
        return {"status": "bad_json", "raw": text[:500]}


def cmd_stage(a, client):
    man = stage(Path(a.dest), [Path(f) for f in a.files])
    print(f"staged {len(man)} files -> {a.dest}: {sorted(man)}")


def cmd_escalate(a, client):
    if not a.yes:
        raise SystemExit("metered: re-run with --yes")
    st = json.loads(Path(a.state).read_text())
    root = Path(a.root).resolve(); man = load_sandbox(root)       # fail-closed before any spend
    items = {str(i["id"]): i for i in read_items(Path(st["items"]))}
    prev = {json.loads(l)["id"]: json.loads(l) for l in Path(a.out).read_text().splitlines()}
    system = build_system(st["task"], Path(st["context"]).read_text(encoding="utf-8"))
    tools, out = make_tools(root), []
    for cid in st.get("flagged", [])[: a.limit]:
        runner = client.beta.messages.tool_runner(
            model=a.agent_model, max_tokens=8000, tools=tools, system=system,
            output_config={"effort": "high", "format": {"type": "json_schema", "schema": FINAL_SCHEMA}},
            messages=[{"role": "user", "content":
                       f"Item {cid}:\n{items[cid]['text']}\n\nFirst-pass result: {json.dumps(prev.get(cid), ensure_ascii=False)}\n"
                       "Use the tools to check the files, then answer. Quote evidence verbatim from the files."}])
        last, turns = None, 0
        for last in runner:
            turns += 1
            if turns >= a.max_turns:
                runner.close(); break
        rec = {"id": cid, "turns": turns, **parse_final(last)}
        if rec["status"] == "ok":
            rec.update(verify_evidence(rec["data"], root, man))
        out.append(rec)
        print(f"[{cid}] turns={turns} status={rec['status']} evidence_ok={rec.get('evidence_ok')}")
    Path(a.escalated).write_text("".join(json.dumps(o, ensure_ascii=False) + "\n" for o in out))


def main(argv=None, client=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    def common(s):
        s.add_argument("--state", default="batch_state.json"); s.add_argument("--model", default=DEFAULT_MODEL)
    for name in ("plan", "submit"):
        s = sub.add_parser(name); common(s)
        s.add_argument("--items", required=True, help="JSONL: {id, text}"); s.add_argument("--context", required=True)
        s.add_argument("--task", required=True); s.add_argument("--max-tokens", type=int, default=2000)
        s.add_argument("--effort", default="medium", choices=["low", "medium", "high", "xhigh", "max"])
        if name == "plan": s.add_argument("--typical-out", type=int, default=500)
        else: s.add_argument("--yes", action="store_true")
    s = sub.add_parser("collect"); common(s); s.add_argument("--out", default="results.jsonl")
    s.add_argument("--wait", action="store_true"); s.add_argument("--poll", type=int, default=60)
    s = sub.add_parser("stage", help="copy an explicit file list into a manifest-verified read sandbox")
    s.add_argument("--dest", required=True); s.add_argument("files", nargs="+")
    s = sub.add_parser("escalate"); common(s); s.add_argument("--out", default="results.jsonl")
    s.add_argument("--root", required=True); s.add_argument("--agent-model", default=DEFAULT_MODEL)
    s.add_argument("--limit", type=int, default=5); s.add_argument("--max-turns", type=int, default=12)
    s.add_argument("--escalated", default="escalated.jsonl"); s.add_argument("--yes", action="store_true")
    a = p.parse_args(argv)
    if client is None:
        import anthropic; client = anthropic.Anthropic()
    {"stage": cmd_stage, "plan": cmd_plan, "submit": cmd_submit, "collect": cmd_collect, "escalate": cmd_escalate}[a.cmd](a, client)


if __name__ == "__main__":
    main()
