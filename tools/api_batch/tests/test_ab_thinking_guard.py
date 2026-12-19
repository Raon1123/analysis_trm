"""Plan-time guard for params that return HTTP 400 on current models (P3-5)."""
import json

import pytest

from tools.api_batch import manifest as M


def pk(builder, text="hello", name="a"):
    return builder.build_verify_only("seat_input", name, text, None)


def build(builder, **kw):
    return M.build_request("x-1", "claude-sonnet-5-5", "low", 10, None, [], [pk(builder)], **kw)


def test_adaptive_and_absent_thinking_legal(builder):
    r = build(builder, thinking={"type": "adaptive"})
    assert r.params["thinking"] == {"type": "adaptive"}
    M.validate_request(r)
    assert "thinking" not in build(builder).params


def test_disabled_rejected(builder):
    with pytest.raises(M.ManifestError):
        build(builder, thinking={"type": "disabled"})
    with pytest.raises(M.ManifestError):
        build(builder, extra={"thinking": {"type": "disabled"}})


@pytest.mark.parametrize("th", [{"type": "enabled", "budget_tokens": 1024}, {"type": "adaptive", "budget_tokens": 5}])
def test_budget_tokens_rejected(builder, th):
    with pytest.raises(M.ManifestError):
        build(builder, thinking=th)


@pytest.mark.parametrize("tc", [{"type": "any"}, {"type": "tool", "name": "t"}])
def test_forced_tool_choice_rejected(builder, tc):
    with pytest.raises(M.ManifestError):
        build(builder, extra={"tool_choice": tc})


def test_auto_tool_choice_passes_build_guard(builder):
    # build_request accepts it (guard only); validate_request still refuses tool_choice as a non-allowed top key
    r = build(builder, extra={"tool_choice": {"type": "auto"}})
    assert r.params["tool_choice"] == {"type": "auto"}
    M.check_thinking_params(r.params)


def test_validate_catches_hand_built_params(builder):
    import dataclasses
    r = build(builder)
    for bad in ({"thinking": {"type": "disabled"}}, {"thinking": {"type": "enabled", "budget_tokens": 9}},
                {"tool_choice": {"type": "any"}}):
        with pytest.raises(M.ManifestError, match="rejected"):
            M.validate_request(dataclasses.replace(r, params={**r.params, **bad}))


def test_load_manifest_catches_hand_built_rows(builder, tmp_path):
    from tools.api_batch.common import canon_json, sha256_text
    r = build(builder)
    params = {**r.params, "thinking": {"type": "disabled"}}
    row = {"custom_id": "x-1", "params": params, "params_sha256": sha256_text(canon_json(params)),
           "pack_sha256s": [], "meta": {}}
    f = tmp_path / "m.jsonl"
    f.write_text(json.dumps(row) + "\n")
    with pytest.raises(M.ManifestError, match="disabled"):
        M.load_manifest(f)
