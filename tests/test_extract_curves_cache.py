"""--scan-cache of tools/figures/extract_curves.py. CPU only, synthetic run directories."""

from __future__ import annotations

import errno
import importlib.util
import json
import math
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]

# loaded by path: other test modules may put a different checkout on sys.path
_spec = importlib.util.spec_from_file_location(
    "extract_curves_under_test",
    REPO / "tools" / "figures" / "extract_curves.py")
ec = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ec)

from wandb.proto import wandb_internal_pb2 as pb  # noqa: E402
from wandb.sdk.internal import datastore as wds  # noqa: E402

OLD = time.time() - 7200

FAMILIES = """\
rebuild_cutoff_utc: "2026-01-01T00:00:00Z"
cohort_rule: [{{default: other}}]
eval_metrics: [probe/test_exact]
train_metrics: [train/lm_loss]
train_stride: {stride}
families:
  - {{id: famA, project: ProjA, regex: '^run\\d+$', expected_names: 2, expected_last_step: 40}}
"""


def write_wandb(path: Path, offset: int = 0, values: dict | None = None) -> None:
    """40 history records; ``values`` maps a step to the raw JSON of its test metric."""
    values = values or {}
    ds = wds.DataStore()
    ds.open_for_write(str(path))
    for step in range(1, 41):
        rec = pb.Record()
        items = [("_step", str(step)), ("train/lm_loss", str(step + offset))]
        if step % 10 == 0 or step in values:
            items.append(("probe/test_exact", values.get(step, "0.5")))
        for key, value in items:
            item = rec.history.item.add()
            item.key, item.value_json = key, value
        ds.write(rec)
    ds.close()


def make_run(root: Path, n: int, **kw) -> Path:
    d = root / f"run-20260601_000000-id{n}"
    (d / "files").mkdir(parents=True)
    args = ["+project_name=ProjA", f"+run_name=run{n}", "data_paths=[data/x/3]"]
    (d / "files" / "wandb-metadata.json").write_text(json.dumps({"args": args}))
    f = d / f"run-id{n}.wandb"
    write_wandb(f, **kw)
    os.utime(f, (OLD, OLD))
    return f


@pytest.fixture
def env(tmp_path):
    root, cache = tmp_path / "wandb", tmp_path / "cache"
    files = [make_run(root, 1), make_run(root, 2, offset=100)]
    count = [0]

    def run(*extra, stride=7):
        fam = tmp_path / "fam.yaml"
        fam.write_text(FAMILIES.format(stride=stride))
        count[0] += 1
        out = tmp_path / f"out{count[0]}"
        rc = ec.main(["--families", str(fam), "--out", str(out), "--jobs", "1",
                      "--wandb-root", str(root), *extra])
        if rc:
            return rc, {}, {}
        meta = json.loads((out / "EXTRACT_META.json").read_text())
        outputs = {p.name: p.read_bytes() for p in out.iterdir() if p.name != "EXTRACT_META.json"}
        return rc, outputs, meta

    def cached(*extra, **kw):
        rc, outputs, meta = run("--scan-cache", str(cache), *extra, **kw)
        return rc, outputs, meta.get("scan_cache", {}).get("hits")

    return run, cached, cache, files


def test_cold_and_warm_runs_match_a_run_without_cache(env):
    run, cached, cache, _ = env
    _, plain, meta = run()
    assert "scan_cache" not in meta and not cache.exists()
    assert cached() == (0, plain, 0)
    assert len(list(cache.iterdir())) == 2
    assert cached() == (0, plain, 2)
    # --verify-after on a hit still hashes the file afterwards
    assert cached("--verify-after") == (0, run("--verify-after")[1], 2)


def test_every_json_value_comes_back_with_its_type(tmp_path):
    raw = ["NaN", "Infinity", "-Infinity", "-0.0", "1", "1.0", "true", "null", '"s\\udcff"',
           '{"b": 1, "a": [2.5]}', "12345678901234567890", "0.1"]
    f = make_run(tmp_path / "wandb", 1, values=dict(enumerate(raw, start=1)))
    task = {"run_dir": str(f.parent), "eval_metrics": ["probe/test_exact"],
            "train_metrics": ["train/lm_loss"], "train_stride": 7}
    cached = dict(task, scan_cache=str(tmp_path / "cache"), scan_code="c")

    def result(t):
        out = ec.scan_one(t)
        return repr([out[k] for k in ec.SCAN_FIELDS]), out.get("cache_hit")

    plain = result(task)[0]
    assert result(cached) == (plain, False)
    assert result(cached) == (plain, True)
    assert math.copysign(1, ec.scan_one(cached)["eval_rows"][3][2]) == -1


def test_same_size_and_mtime_but_new_content_is_a_miss(env):
    run, cached, _, files = env
    before = cached()
    size = files[0].stat().st_size
    write_wandb(files[0].with_suffix(".new"), values={10: "0.7"})
    files[0].write_bytes(files[0].with_suffix(".new").read_bytes())
    files[0].with_suffix(".new").unlink()
    os.utime(files[0], (OLD, OLD))
    assert files[0].stat().st_size == size
    after = cached()
    assert after == (0, run()[1], 1) and after[1] != before[1]


def test_metric_names_stride_and_code_are_part_of_the_key(env, monkeypatch):
    run, cached, _, _ = env
    cached()
    assert cached(stride=5) == (0, run(stride=5)[1], 0)
    monkeypatch.setattr(ec, "scan_code_id", lambda: "other code")
    assert cached()[2] == 0
    task = {"run_dir": str(env[3][0].parent), "eval_metrics": ["probe/test_exact"],
            "train_metrics": [], "train_stride": 7, "scan_cache": str(env[2]),
            "scan_code": "other code"}
    assert ec.scan_one(task)["cache_hit"] is False


def _resign(body: bytes) -> bytes:
    return ec.sha256_bytes(body).encode() + b"\n" + body


@pytest.mark.parametrize("damage", [
    lambda b: b"", lambda b: b[:30], lambda b: b[:-20], lambda b: b"\xff\xfe" * 50,
    lambda b: b.replace(b"train/lm_loss", b"train/lm_lost", 1),
    lambda b: _resign(b.split(b"\n", 1)[1].replace(b'"key": "', b'"key": "0', 1)),
    lambda b: _resign(b'{"key": 1}'), lambda b: _resign(b"not json"),
])
def test_damaged_entry_is_rescanned_and_replaced(env, damage):
    _, cached, cache, _ = env
    first = cached()
    good = {p: p.read_bytes() for p in cache.iterdir()}
    for p, data in good.items():
        p.write_bytes(damage(data))
    assert cached() == first
    assert {p: p.read_bytes() for p in cache.iterdir()} == good


def test_truncated_file_is_cached_and_names_the_path_it_was_read_from(tmp_path):
    f = make_run(tmp_path / "a", 1)
    os.truncate(f, f.stat().st_size - 5)
    g = make_run(tmp_path / "b", 1)
    g.write_bytes(f.read_bytes())
    task = {"eval_metrics": ["probe/test_exact"], "train_metrics": [], "train_stride": 7,
            "scan_cache": str(tmp_path / "cache"), "scan_code": "c"}
    a = ec.scan_one(dict(task, run_dir=str(f.parent)))
    b = ec.scan_one(dict(task, run_dir=str(g.parent)))
    assert (a["cache_hit"], b["cache_hit"]) == (False, True)
    assert b["truncated"]["msg"] == a["truncated"]["msg"].replace(str(f), str(g))
    assert str(g) in b["truncated"]["msg"] and a["eval_rows"] == b["eval_rows"]


def test_result_of_a_read_error_is_not_stored(env, monkeypatch):
    _, cached, cache, _ = env

    def failing(path, keys, stats):
        try:
            raise OSError(errno.EIO, "stale handle")
        except OSError as exc:
            raise ec.wandb_ro.TruncatedRun(path, 0, 1, repr(exc)) from exc
        yield

    monkeypatch.setattr(ec.wandb_ro, "iter_history", failing)
    assert cached()[0] == 1
    assert not cache.exists()


def test_file_changed_during_the_scan_is_not_stored(env, monkeypatch):
    _, cached, cache, _ = env
    real = ec.scan_rows

    def rewrite_after_scan(f, task):
        res = real(f, task)
        st = os.stat(f)
        data = bytearray(Path(f).read_bytes())
        data[-1] ^= 1  # same size and mtime, so only the second hash can see it
        Path(f).write_bytes(data)
        os.utime(f, ns=(st.st_atime_ns, st.st_mtime_ns))
        return res

    monkeypatch.setattr(ec, "scan_rows", rewrite_after_scan)
    assert cached()[0] == 0
    assert not cache.exists()


def test_source_changed_is_still_reported_on_a_hit(env, monkeypatch):
    _, cached, _, _ = env
    cached()
    real = ec.cache_load

    def touch(path):
        os.utime(env[3][0])
        return real(path)

    monkeypatch.setattr(ec, "cache_load", touch)
    assert cached()[0] == 4


@pytest.mark.parametrize("fault", ["is_a_file", "read_only", "disk_full"])
def test_unwritable_cache_only_warns(env, monkeypatch, capsys, fault):
    run, cached, cache, _ = env
    _, plain, _ = run()
    if fault == "is_a_file":
        cache.write_text("")
    elif fault == "read_only":
        cache.mkdir(mode=0o500)
    else:
        def full(*a):
            raise OSError(errno.ENOSPC, "No space left on device")
        monkeypatch.setattr(ec.os, "replace", full)
    capsys.readouterr()
    assert cached() == (0, plain, 0)
    assert capsys.readouterr().err.count("warning: --scan-cache") == 1
    if cache.is_dir():
        assert not list(cache.iterdir())  # no temporary file left behind
        cache.chmod(0o700)


def test_leftover_temporary_file_is_ignored(env):
    _, cached, cache, _ = env
    cache.mkdir()
    (cache / ".tmp-abandoned").write_bytes(b"half a resul")
    first = cached()
    assert first[0] == 0 and cached() == (0, first[1], 2)


def test_truncated_record_without_cache_is_the_reader_error(tmp_path):
    f = make_run(tmp_path / "wandb", 1)
    os.truncate(f, f.stat().st_size - 5)
    task = {"run_dir": str(f.parent), "eval_metrics": ["probe/test_exact"],
            "train_metrics": [], "train_stride": 7}
    with pytest.raises(ec.wandb_ro.TruncatedRun) as err:
        list(ec.wandb_ro.iter_history(str(f), {"probe/test_exact"}))
    e = err.value
    assert ec.scan_one(task)["truncated"] == {
        "bytes_read": e.bytes_read, "file_size": e.file_size, "msg": str(e)}


def test_killed_between_write_and_rename(tmp_path):
    f = make_run(tmp_path / "wandb", 1)
    cache = tmp_path / "cache"
    task = {"run_dir": str(f.parent), "eval_metrics": ["probe/test_exact"],
            "train_metrics": [], "train_stride": 7, "scan_cache": str(cache), "scan_code": "c"}
    code = (f"import importlib.util, os, signal, sys; sys.path.insert(0, {str(REPO)!r})\n"
            f"s = importlib.util.spec_from_file_location('ec', {ec.__file__!r})\n"
            "ec = importlib.util.module_from_spec(s); s.loader.exec_module(ec)\n"
            "ec.os.replace = lambda *a: os.kill(os.getpid(), signal.SIGKILL)\n"
            f"ec.scan_one({task!r})\n")
    assert subprocess.run([sys.executable, "-c", code]).returncode == -signal.SIGKILL
    assert [p.name[:5] for p in cache.iterdir()] == [".tmp-"]
    first, second = ec.scan_one(task), ec.scan_one(task)
    assert (first["cache_hit"], second["cache_hit"]) == (False, True)
    assert first["eval_rows"] == second["eval_rows"] != []
