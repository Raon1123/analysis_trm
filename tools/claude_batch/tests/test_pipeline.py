import json
from types import SimpleNamespace as NS
import pytest
from tools.claude_batch import pipeline as P


def _res(cid, rtype="succeeded", stop="end_turn", data=None, text=None):
    u = NS(input_tokens=10, output_tokens=5, cache_creation_input_tokens=None, cache_read_input_tokens=90)
    body = text if text is not None else json.dumps(data)
    msg = NS(stop_reason=stop, stop_details=NS(category="cyber"), usage=u, content=[NS(type="text", text=body)])
    return NS(custom_id=cid, result=NS(type=rtype, message=msg, error=None))


GOOD = {"answer": "a", "confidence": "high", "needs_followup": False, "followup_reason": ""}


def test_cache_breakpoint_on_last_shared_block_only():
    s = P.build_system("t", "ctx")
    assert "cache_control" not in s[0] and s[-1]["cache_control"]["ttl"] == "1h"
    p = P.build_params("m", s, {"id": "x", "text": "hello"}, 100, "low")
    assert "hello" in p["messages"][0]["content"] and "hello" not in json.dumps(p["system"])
    assert p["output_config"]["format"]["schema"]["additionalProperties"] is False
    assert "temperature" not in p and "thinking" not in p


def test_parse_ok_and_cache_fields():
    r = P.parse_result(_res("a", data=GOOD))
    assert r["status"] == "ok" and r["usage"]["cache_read"] == 90 and r["usage"]["cache_write"] == 0


@pytest.mark.parametrize("kw,status", [({"stop": "refusal"}, "refusal"), ({"stop": "max_tokens"}, "truncated"),
                                       ({"text": "{bad"}, "bad_json"), ({"rtype": "errored"}, "errored")])
def test_parse_failures(kw, status):
    assert P.parse_result(_res("a", data=GOOD, **kw))["status"] == status


def test_escalation_rule():
    ok = P.parse_result(_res("a", data=GOOD))
    assert not P.needs_escalation(ok)
    assert P.needs_escalation({**ok, "data": {**GOOD, "confidence": "low"}})
    assert P.needs_escalation({**ok, "data": {**GOOD, "needs_followup": True}})
    assert P.needs_escalation({"id": "a", "status": "truncated"})


def test_read_items_validation(tmp_path):
    f = tmp_path / "i.jsonl"
    f.write_text('{"id":"a","text":"x"}\n{"id":"a","text":"y"}\n')
    with pytest.raises(SystemExit): P.read_items(f)
    f.write_text('{"id":"bad id!","text":"x"}\n')
    with pytest.raises(SystemExit): P.read_items(f)


def test_estimate_cache_helps():
    e = P.estimate("claude-opus-5-5", 50000, 200, 100, 2000, 500)
    assert e["input_best_usd"] < e["input_worst_usd"] and e["output_typical_usd"] < e["output_cap_usd"]


def _sandbox(tmp_path, files):
    src = tmp_path / "src"; src.mkdir()
    paths = []
    for n, t in files.items():
        (src / n).write_text(t); paths.append(src / n)
    dest = tmp_path / "sb"
    return dest, P.stage(dest, paths)


def test_stage_refuses_protected_names_and_nonempty(tmp_path):
    src = tmp_path / "s"; src.mkdir()
    for n in ("WITHHELD_RUNS.yaml", "x.yaml.bak_1", "my_sealed_note.md", "a.env"):
        (src / n).write_text("x")
        with pytest.raises(SystemExit): P.stage(tmp_path / ("d_" + n), [src / n])
    (src / "ok.md").write_text("x")
    with pytest.raises(SystemExit): P.stage(tmp_path / "d2", [src])            # directories are never walked
    d = tmp_path / "d3"; P.stage(d, [src / "ok.md"])
    with pytest.raises(SystemExit): P.stage(d, [src / "ok.md"])                # must be fresh


def test_sandbox_fail_closed(tmp_path):
    dest, _ = _sandbox(tmp_path, {"a.md": "needle\n"})
    P.load_sandbox(dest)                                                       # clean passes
    (dest / "extra.md").write_text("x")
    with pytest.raises(SystemExit): P.load_sandbox(dest)                       # unlisted file
    (dest / "extra.md").unlink(); (dest / "a.md").write_text("tampered")
    with pytest.raises(SystemExit): P.load_sandbox(dest)                       # modified after stage
    with pytest.raises(SystemExit): P.load_sandbox(tmp_path)                   # not a sandbox


def test_tools_allowlist_only(tmp_path):
    dest, _ = _sandbox(tmp_path, {"a.md": "needle here\n", "b.md": "other\n"})
    list_files, read_file, grep = P.make_tools(dest)
    assert "a.md" in list_files() and "needle" in read_file(path="a.md") and "a.md:1" in grep(pattern="needle")
    for bad in ("../src/a.md", "/etc/passwd", ".sandbox_manifest.json", "nope.md"):
        with pytest.raises(ValueError): read_file(path=bad)


def test_verify_evidence_catches_fabricated_quote(tmp_path):
    dest, man = _sandbox(tmp_path, {"a.md": "The  canonical\nsource is X."})
    good = {"evidence": [{"file": "a.md", "quote": "canonical source is X"}]}
    assert P.verify_evidence(good, dest, man)["evidence_ok"]
    fake = {"evidence": [{"file": "a.md", "quote": "source is Y"}, {"file": "ghost.md", "quote": "x"}]}
    r = P.verify_evidence(fake, dest, man)
    assert not r["evidence_ok"] and len(r["bad_evidence"]) == 2
    assert not P.verify_evidence({"evidence": []}, dest, man)["evidence_ok"]    # no evidence is not OK


def test_parse_final_statuses():
    mk = lambda stop, text: NS(stop_reason=stop, content=[NS(type="text", text=text)])
    d = {"answer": "a", "resolved": True, "evidence": []}
    assert P.parse_final(mk("end_turn", json.dumps(d)))["data"] == d
    assert P.parse_final(mk("end_turn", "free text"))["status"] == "bad_json"
    assert P.parse_final(mk("max_tokens", "{"))["status"] == "truncated"
    assert P.parse_final(mk("refusal", ""))["status"] == "refusal"
    assert P.parse_final(None)["status"] == "no_message"


def test_final_schema_strict():
    assert P.FINAL_SCHEMA["additionalProperties"] is False
    assert P.FINAL_SCHEMA["properties"]["evidence"]["items"]["additionalProperties"] is False


def test_submit_requires_yes():
    with pytest.raises(SystemExit):
        P.main(["submit", "--items", "i", "--context", "c", "--task", "t"], client=object())
