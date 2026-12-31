"""scripts/icml_controls_enqueue.sh: writes nothing by default, seed plan, bodies equal their references."""
from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "icml_controls_enqueue.sh"


def run(script, *args, check=True, **env):
    r = subprocess.run(["bash", str(script), *args], cwd=REPO, env={**os.environ, **env}, capture_output=True, text=True)
    if check:
        assert r.returncode == 0, r.stderr
    return r


def bodies(stdout):
    """{run name: normalised command}"""
    out, name = {}, None
    for line in stdout.splitlines():
        m = re.match(r"^(?:== \S*?_)?(?:\d{4} |\d{3}_)((?:ctl|cc27|cx27|sd27)_\S+?)(?:\.job)?$", line)
        if m:
            name = m.group(1)
            out[name] = ""
        elif name and line.strip() and not line.startswith(("stages=", "mode=")):
            out[name] += " " + line.removeprefix("    | ").rstrip("\\").strip()
    return {k: " ".join(v.split()) for k, v in out.items()}


def neutral(body):
    """Drop what must differ: entry, arch, seed, identity."""
    body = body.replace("pretrain_streams.py", "pretrain.py")
    return re.sub(r" (arch|seed)=\S+| \+(run_group|run_name|cell_id)=\S+", "", body)


@pytest.fixture(scope="module")
def jobs():
    return bodies(run(SCRIPT, "--show-body").stdout)


def test_counts_and_arches(jobs):
    count = {}
    for name, b in jobs.items():
        key = re.sub(r"_s\d+$", "", name)
        count[key] = count.get(key, 0) + 1
    expect = {"ctl_g7q0_h16": 15}
    for tag in ("trm_h1", "g7_h1", "nozinj_h16", "nozinj_h1", "trm12p1_h1", "px8p16s0_h1"):
        expect |= {f"ctl_{tag}_k{k}": 15 for k in (5, 6, 7)}
    assert count == expect
    assert all(b.startswith("uv run pretrain_streams.py arch=") for b in jobs.values())


def test_seeds_unique_spaced_and_consistent(jobs):
    seeds = []
    for name, b in jobs.items():
        s = re.search(r"_s(\d+)$", name).group(1)
        assert f" seed={s} " in b and f"s={s},stream=" in b
        seeds.append(int(s))
    seeds.sort()
    assert len(set(seeds)) == len(seeds) == 285
    assert min(b - a for a, b in zip(seeds, seeds[1:])) >= 100
    # largest seed of any other grid in scripts/ is far below; one other family uses multiples of 1000 from 9101000
    assert seeds[0] >= 700000 and seeds[-1] < 9000000


@pytest.mark.parametrize("ref_script,args,env,ref,ours,extra", [
    ("sudoku_enqueue.sh", ["--dry-run"], {}, "sd27_g7_h16_s101", "ctl_g7q0_h16", ""),
    ("sigma_enqueue.sh", ["--dry-run"], {"STAGES": "cc27_r2"}, "cc27_trm_h1_k6_s41", "ctl_trm_h1_k6", ""),
    ("sigma_enqueue.sh", ["--dry-run"], {"STAGES": "cc27_r2"}, "cc27_g7_h1_k6_s41", "ctl_g7_h1_k6", ""),
    ("sigma_enqueue.sh", ["--dry-run"], {"STAGES": "cx27_x5"}, "cx27_noz_h16_k6_s71", "ctl_nozinj_h16_k6", ' "arch.input_skip_calls=[]"'),
    ("sigma_enqueue.sh", ["--dry-run"], {"STAGES": "cc27_r4"}, "cc27_noz_h1_k6_s61", "ctl_nozinj_h1_k6", ' "arch.input_skip_calls=[]"'),
    ("sigma_enqueue.sh", ["--dry-run"], {"STAGES": "cc27_r2"}, "cc27_trm_h1_k6_s41", "ctl_trm12p1_h1_k6", " arch.num_heads=12 arch.puzzle_emb_len=1"),
    ("sigma_enqueue.sh", ["--dry-run"], {"STAGES": "cu27_h1"}, "cu27_px8p16s0_h1_k6_s117", "ctl_px8p16s0_h1_k6", ""),
])
def test_body_equals_reference(jobs, ref_script, args, env, ref, ours, extra, tmp_path):
    out = run(REPO / "scripts" / ref_script, *args, DRY_RUN_SHOW_BODY="1", QUEUE_DIR=str(tmp_path / "q"), **env).stdout
    out = out.replace("cu27_", "cc27_")  # one regex for all families
    want = bodies(out)[ref.replace("cu27_", "cc27_")]
    got = next(b for n, b in jobs.items() if n.startswith(ours + "_s"))
    assert extra in got
    assert neutral(got).replace(extra, "") == neutral(want)


def test_default_writes_nothing_and_queue_is_refused(tmp_path):
    q = tmp_path / "q"
    assert "written=no" in run(SCRIPT, QUEUE_DIR=str(q)).stdout and not q.exists()
    for out in (str(q), str(q / "jobs"), "scripts/queue", "scripts/queue/jobs", str(REPO / "scripts/../scripts/queue/jobs")):
        r = run(SCRIPT, "--out", out, check=False, QUEUE_DIR=str(q))
        assert r.returncode == 2 and "live queue" in r.stderr
    assert not q.exists()
    assert run(SCRIPT, "--dryrun", check=False).returncode == 2


def test_out_and_subsets_keep_seeds(jobs, tmp_path):
    run(SCRIPT, "--stages", "c", "--per-k", "2", "--out", str(tmp_path / "o"))
    files = sorted((tmp_path / "o").glob("*.job"))
    assert len(files) == 12
    for f in files:
        name = re.sub(r"^ctl_c_\d+_|\.job$", "", f.name)
        assert " ".join(f.read_text().replace("\\\n", " ").split()) == jobs[name]
    assert run(SCRIPT, "--stages", "c", "--per-k", "2", "--out", str(tmp_path / "o"), check=False).returncode == 1
