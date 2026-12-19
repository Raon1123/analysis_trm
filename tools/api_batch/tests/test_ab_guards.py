"""Pipeline-audit 2026-11-29 B1-B3: deny sources are not user-selectable, are re-applied at send time, and
schema files are confined and scanned. Offline only (FakeClient, tmp paths)."""
import json
from pathlib import Path

import pytest

from tools.api_batch import cli, manifest as M, ops
from tools.api_batch.common import Halt, canon_json, sha256_text
from tools.api_batch.fake_client import FakeClient
from tools.api_batch.ledger import Ledger
from tools.api_batch.pack import PackBuilder
from tools.api_batch.tests.test_ab_flow import PROBE_SPEC

DENIED = "clean_r1"          # 8 chars; matches the exp012 fixture family


@pytest.fixture
def env(tmp_path, deny_files, lab):
    root = tmp_path / "root"
    bd = root / "11_batches" / "2026-12-02_guards"
    bd.mkdir(parents=True)
    (bd / "spec.yaml").write_text(PROBE_SPEC, encoding="utf-8")
    builder = PackBuilder.from_files(deny_files, lab_root=lab, batch_dir=bd)
    return type("E", (), dict(root=root, bd=bd, builder=builder, led=Ledger(root / "ledger.jsonl"),
                              deny_files=deny_files, lab=lab, tmp=tmp_path))


def _approved(env):
    d = ops.plan(env.bd, env.builder, env.led)
    ops.approve(env.bd, 1.0, env.led, env={})
    return d


# ---------------------------------------------------------------- B1
@pytest.mark.parametrize("extra", ["deny", "lab"])
def test_b1_override_flags_refused_without_test_hook(env, extra, capsys):
    empty = env.tmp / "empty.yaml"
    empty.write_text("version: 1\nfamilies: []\n", encoding="utf-8")
    flag = ["--deny-file", str(empty)] if extra == "deny" else ["--lab-root", str(env.tmp)]
    for cmd in ("plan", "submit", "probe-sync", "collect"):
        rc = cli.main(["--batch-root", str(env.root), *flag, cmd, str(env.bd)], client=FakeClient())
        assert rc == 3, cmd
    assert "tests-only" in capsys.readouterr().err
    assert sorted(p.name for p in env.bd.iterdir()) == ["spec.yaml"] and env.led.rows() == []


def test_b1_default_invocation_not_affected(env):
    # no override flags: the B1 guard does not fire; submit proceeds to its own work (no plan.json here -> OSError)
    with pytest.raises(FileNotFoundError):
        cli.main(["--batch-root", str(env.root), "submit", str(env.bd)], client=FakeClient())


# ---------------------------------------------------------------- B2
def test_b2_submit_refuses_when_deny_source_grew_after_plan(env):
    _approved(env)
    extra = env.deny_files[1]
    extra.write_text(extra.read_text() + "  - id: newly-withheld\n    status: withheld\n    patterns: ['zzz_new_run']\n")
    grown = PackBuilder.from_files(env.deny_files, lab_root=env.lab, batch_dir=env.bd)
    fake = FakeClient()
    with pytest.raises(ops.Refused, match="deny sources changed"):
        ops.submit(env.bd, env.led, fake, builder=grown)
    assert fake.calls == [] and env.led.rows("submitting") == []
    with pytest.raises(ops.Refused, match="deny sources changed"):
        ops.probe_sync(env.bd, env.led, fake, builder=grown)
    assert fake.sync_sent == []


def _hand_edit_manifest(env, token):
    rows, _ = M.load_manifest(env.bd / "manifest.jsonl")

    def swap(o):
        if isinstance(o, str) and len(o) > 20 and not o.startswith("data:"):
            return token + o[len(token):], True
        if isinstance(o, dict):
            for k, v in o.items():
                o[k], hit = swap(v)
                if hit:
                    return o, True
        if isinstance(o, list):
            for i, v in enumerate(o):
                o[i], hit = swap(v)
                if hit:
                    return o, True
        return o, False

    swap(rows[0]["params"])
    rows[0]["params_sha256"] = sha256_text(canon_json(rows[0]["params"]))
    data = ("\n".join(canon_json(r) for r in rows) + "\n").encode()
    (env.bd / "manifest.jsonl").write_bytes(data)
    plan = json.loads((env.bd / "plan.json").read_text())
    from tools.api_batch.common import sha256_bytes
    plan["manifest_sha256"] = sha256_bytes(data)
    (env.bd / "plan.json").write_text(json.dumps(plan))


def test_b2_hand_written_manifest_with_denied_text_is_not_sent(env):
    ops.plan(env.bd, env.builder, env.led)
    _hand_edit_manifest(env, DENIED)                       # self-consistent manifest + plan.json, no pack.py involved
    ops.approve(env.bd, 1.0, env.led, env={})
    fake = FakeClient()
    with pytest.raises(ops.Refused, match="send refused"):
        ops.submit(env.bd, env.led, fake, builder=env.builder)
    assert fake.calls == [] and env.led.rows("submitting") == []
    with pytest.raises(ops.Refused, match="send refused"):
        ops.probe_sync(env.bd, env.led, fake, builder=env.builder)


def test_b2_source_path_added_to_deny_globs_blocks_send(env, monkeypatch):
    _approved(env)
    pm = env.bd / "pack" / "pack_manifest.json"
    ents = json.loads(pm.read_text())
    ents[0]["sources"] = [{"path": "x/sealed/per_call.csv", "sha256": "0" * 64}]
    pm.write_text(json.dumps(ents))
    with pytest.raises(ops.Refused, match="now matches the deny source"):
        ops.submit(env.bd, env.led, FakeClient(), builder=env.builder)


def test_b2_clean_plan_still_submits(env):
    _approved(env)
    assert ops.submit(env.bd, env.led, FakeClient(), builder=env.builder)["batch_id"]


# ---------------------------------------------------------------- B3
def _spec_with_schema(env, ref):
    (env.bd / "spec.yaml").write_text(PROBE_SPEC.replace("schema: probe}", f"schema: {ref}}}", 1), encoding="utf-8")


def test_b3_schema_path_outside_registered_dirs_refused(env):
    s = env.tmp / "evil.json"
    s.write_text(json.dumps({"type": "object", "description": "innocent"}), encoding="utf-8")
    for ref in (str(s), "tools/api_batch/../../../../etc/passwd", "wandb/run-x/files/wandb-summary.json"):
        _spec_with_schema(env, f"'{ref}'")
        with pytest.raises(Halt, match="outside the registered schema directories"):
            ops.plan(env.bd, env.builder, env.led)
        assert not (env.bd / "manifest.jsonl").exists()


def test_b3_schema_content_is_scanned(env, monkeypatch):
    d = env.tmp / "schemas"
    d.mkdir()
    (d / "leaky.json").write_text(json.dumps({"type": "object", "description": f"see {DENIED}"}), encoding="utf-8")
    monkeypatch.setattr(ops, "_SCHEMA_DIRS", (*ops._SCHEMA_DIRS, d))
    monkeypatch.setattr(ops, "REPO_ROOT", env.tmp)
    _spec_with_schema(env, "schemas/leaky.json")
    with pytest.raises(Halt, match="L3b"):
        ops.plan(env.bd, env.builder, env.led)
    assert not (env.bd / "manifest.jsonl").exists()


def test_b3_registered_schema_name_still_works(env):
    d = ops.plan(env.bd, env.builder, env.led)
    assert d["schema_sha256"]
