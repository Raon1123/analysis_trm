"""`trm_inj` and `trm_singlez_skip`: which block calls receive the input. CPU, tiny configs and data."""
from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from models.losses import ACTLossHead
from models.recursive_reasoning.transformers_baseline_px import Model_ACTV2 as LoopPx
from models.recursive_reasoning.trm import TinyRecursiveReasoningModel_ACTV1 as TwoState
from models.recursive_reasoning.trm_inj import TinyRecursiveReasoningModel_ACTV1_Inj as TwoStateInj
from models.recursive_reasoning.trm_singlez import TinyRecursiveReasoningModel_ACTV1 as OneState
from models.recursive_reasoning.trm_singlez_skip import TinyRecursiveReasoningModel_ACTV1_Skip as OneStateSkip
from utils.functions import load_model_class

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "icml_controls_enqueue.sh"
B, SEQ, VOCAB, HID, PLEN = 5, 11, 12, 32, 4
PLACEMENTS = [[21], [7, 14], [4, 11, 18]]
OFF = [(TwoState, TwoStateInj, {}), (OneState, OneStateSkip, {}),
       (OneState, OneStateSkip, {"input_skip_calls": [7, 14, 21]})]
ON = [(TwoState, TwoStateInj, {"input_every_call": True}, [])] + \
     [(OneState, OneStateSkip, {"input_skip_calls": c}, c) for c in [[], *PLACEMENTS]]


def cfg(**over):
    c = dict(batch_size=B, seq_len=SEQ, puzzle_emb_ndim=HID, num_puzzle_identifiers=2, vocab_size=VOCAB,
             H_cycles=3, L_cycles=6, H_layers=0, L_layers=2, hidden_size=HID, expansion=4, num_heads=2,
             pos_encodings="rope", halt_max_steps=16, halt_exploration_prob=0.1, forward_dtype="float32",
             mlp_t=False, puzzle_emb_len=PLEN, no_ACT_continue=True)
    c.update(over)
    return c


def build(cls, conf, seed=3, perturb=True):
    torch.manual_seed(seed)
    m = cls(conf)
    if perturb:  # q head and puzzle embedding start at zero; make halting depend on the state
        g = torch.Generator().manual_seed(1000 + seed)
        with torch.no_grad():
            m.inner.q_head.weight.copy_(torch.randn(m.inner.q_head.weight.shape, generator=g))
            m.inner.q_head.bias.zero_()
            m.inner.puzzle_emb.weights.copy_(torch.randn(m.inner.puzzle_emb.weights.shape, generator=g))
    return m


def batch(seed):
    g = torch.Generator().manual_seed(seed)
    return {"inputs": torch.randint(1, VOCAB, (B, SEQ), generator=g, dtype=torch.int32),
            "labels": torch.randint(1, VOCAB, (B, SEQ), generator=g, dtype=torch.int32),
            "puzzle_identifiers": torch.randint(0, 2, (B,), generator=g, dtype=torch.int32)}


def rollout(model, steps, training=True):
    """Losses, logits, halting and gradients over `steps` optimizer steps with fresh batches."""
    head = ACTLossHead(model, loss_type="stablemax_cross_entropy")
    head.train(training)
    opt = torch.optim.SGD(head.parameters(), lr=1e-3)
    torch.manual_seed(99)
    carry, rec = head.initial_carry(batch(0)), []
    for t in range(steps):
        head.zero_grad(set_to_none=True)
        carry, loss, metrics, out, _ = head(carry=carry, batch=batch(t), return_keys=["logits", "q_halt_logits"])
        rec += [loss.detach().clone(), out["logits"].clone(), out["q_halt_logits"].clone(), carry.halted.clone(), carry.steps.clone()]
        if training:
            loss.backward()
            rec += [p.grad.clone() for p in head.parameters() if p.grad is not None]
            rec.append(model.inner.puzzle_emb.local_weights.grad.clone())
            opt.step()
    if training:
        rec += [p.detach().clone() for p in head.parameters()]
    return rec


def same(a, b):
    return len(a) == len(b) and all(torch.equal(x, y) for x, y in zip(a, b))


def same_state(a, b):
    sa, sb = a.state_dict(), b.state_dict()
    return list(sa) == list(sb) and all(torch.equal(sa[k], sb[k]) for k in sa)


@pytest.mark.parametrize("training", [True, False])
@pytest.mark.parametrize("halt", [1, 16])
@pytest.mark.parametrize("parent,cls,opt", OFF)
def test_option_off_equals_the_parent_bitwise(parent, cls, opt, halt, training):
    assert same_state(build(parent, cfg(halt_max_steps=halt), perturb=False), build(cls, cfg(halt_max_steps=halt, **opt), perturb=False))
    a, b = build(parent, cfg(halt_max_steps=halt)), build(cls, cfg(halt_max_steps=halt, **opt))
    ra, rb = rollout(a, 6, training), rollout(b, 6, training)
    assert same(ra, rb) and all(torch.isfinite(x).all() for x in ra)
    per_step = len(ra[: len(ra) - (len(list(a.parameters())) if training else 0)]) // 6
    steps = torch.stack([ra[i * per_step + 4] for i in range(6)])
    # the comparison covers carried states: at halt 16 some example is past its first step
    assert (steps.max() > 1) == (halt == 16)


@pytest.mark.parametrize("parent,cls,opt,_skip", ON)
def test_option_on_keeps_the_initial_state_and_changes_outputs(parent, cls, opt, _skip):
    a, b = build(parent, cfg()), build(cls, cfg(**opt))
    assert same_state(a, b)
    rec = rollout(b, 3)
    assert not same(rollout(a, 3), rec) and all(torch.isfinite(x).all() for x in rec)


@pytest.mark.parametrize("parent,cls,opt,skip", [(TwoState, TwoState, {}, [7, 14, 21]), (OneState, OneState, {}, [7, 14, 21]), *ON])
def test_block_inputs_call_by_call(parent, cls, opt, skip):
    """Every call reads its state(s), plus the input exactly at the calls that are not in `skip`."""
    m = build(cls, cfg(halt_max_steps=1, **opt)).eval()
    emb = m.inner._input_embeddings(batch(0)["inputs"], batch(0)["puzzle_identifiers"])
    calls = []
    block = m.inner.L_level.layers[0]  # its argument is the summed input of the call
    h1 = block.register_forward_pre_hook(lambda _m, _a, kw: calls.append([kw["hidden_states"].clone(), torch.is_grad_enabled()]), with_kwargs=True)
    h2 = m.inner.L_level.register_forward_hook(lambda _m, _a, out: calls[-1].append(out.clone()))
    # two supervision steps on the same examples: the second starts from the carried state(s)
    start = m.inner.reset_carry(torch.ones(B, dtype=torch.bool), m.inner.empty_carry(B))
    m.inner(m.inner(start, batch(0))[0], batch(0))
    h1.remove(), h2.remove()
    assert [g for _x, g, _y in calls] == ([False] * 14 + [True] * 7) * 2

    z_L = m.inner.L_init.expand_as(emb)
    z_H = m.inner.H_init.expand_as(emb) if parent is TwoState else None
    for i, (x, _g, y) in enumerate(calls):
        c = i % 21 + 1
        add = torch.zeros_like(emb) if c in skip else emb
        if parent is OneState:
            assert torch.equal(x, z_L if c in skip else z_L + emb), c
            z_L = y
        elif c % 7:  # z_L <- block(z_L + (z_H + x))
            assert c not in skip and torch.equal(x, z_L + (z_H + emb)), c
            z_L = y
        else:  # z_H <- block(z_H + z_L) or block(z_H + (z_L + x))
            assert torch.equal(x, z_H + (z_L + add)), c
            z_H = y


def test_input_at_every_call_at_halt_1_equals_the_looped_model_of_the_same_geometry():
    loop = cfg(halt_max_steps=1, H_layers=2, H_cycles=1, loops=21, loop_grad_cycles=7, loop_input_injection=True,
               loop_input_injection_skip_period=0)
    for k in ("L_cycles", "L_layers", "mlp_t", "no_ACT_continue"):
        loop.pop(k)
    assert same(rollout(build(OneStateSkip, cfg(halt_max_steps=1, input_skip_calls=[])), 3), rollout(build(LoopPx, loop), 3))


@pytest.mark.parametrize("calls", [[0], [22], [7, 7]])
def test_calls_that_do_not_exist_are_refused(calls):
    with pytest.raises(ValueError):
        OneStateSkip(cfg(input_skip_calls=calls))


@pytest.mark.parametrize("name,parent,cls,option,default", [("trm_inj", "trm", TwoStateInj, "input_every_call", False),
                                                            ("trm_singlez_skip", "trm_singlez", OneStateSkip, "input_skip_calls", None)])
def test_yaml_matches_the_parent(name, parent, cls, option, default):
    a, b = (yaml.safe_load((REPO / f"config/arch/{n}.yaml").read_text()) for n in (parent, name))
    assert load_model_class(b.pop("name")) is cls and a.pop("name")
    assert b.pop(option) is default
    assert a == b


# ---------------------------------------------------------------------------------- job files


def enqueue(*args, check=True):
    r = subprocess.run(["bash", str(SCRIPT), *args], cwd=REPO, capture_output=True, text=True)
    assert not check or r.returncode == 0, r.stderr
    return r.stdout


def jobs(*args):
    """{run name: command as a list of words}"""
    out = {}
    for chunk in enqueue("--show-body", *args).split("== ")[1:]:
        head, body = chunk.split("\n", 1)
        words = shlex.split(body.split("\n\n")[0].replace("\\\n", " "))
        out[re.search(r"_\d{3}_(\S+)\.job", head).group(1)] = words
    return out


def test_older_stages_print_the_same_bytes():
    for args, sha in (((), "c609b413f2e68723d09b48b5e6b0e22a9606d87c40ed5cc92533266e207f7191"),
                      (("--show-body",), "fcd41331ac12fcfcf9d55b3ece3ee0b62b28a2a3e4e82dee1e33d9a3ff247a63")):
        assert hashlib.sha256(enqueue(*args).encode()).hexdigest() == sha


def test_new_stages_seeds_counts_and_reference_bodies(tmp_path):
    new, old = jobs("--stages", "e f"), jobs()
    assert len(new) == 180 and len(old) == 285 and "written=no" in enqueue("--stages", "e f")
    seeds = sorted(int(next(w for w in b if w.startswith("seed="))[5:]) for b in [*new.values(), *old.values()])
    assert min(b - a for a, b in zip(seeds, seeds[1:])) >= 100 and seeds[0] >= 700000 and seeds[-1] < 9000000
    count = {}
    for name in new:
        count[name.rsplit("_s", 1)[0]] = count.get(name.rsplit("_s", 1)[0], 0) + 1
    assert count == {f"ctl_{t}_h16_k{k}": 15 for t in ("trminj", "nozskip21", "nozskip7x14", "nozskip4x11x18") for k in (5, 6, 7)}

    # apart from arch, option, seed and identity the bodies are those of the older halt-16 arms
    ref = "".join(subprocess.run(["bash", str(REPO / "scripts/sigma_enqueue.sh"), "--dry-run"], cwd=REPO, capture_output=True, text=True,
                                 env={**os.environ, "STAGES": stage, "DRY_RUN_SHOW_BODY": "1", "QUEUE_DIR": str(tmp_path / "q")}).stdout
                  for stage in ("cc27_r1", "cx27_x5"))
    drop = re.compile(r"^(arch|seed|arch\.input_\w+|\+run_group|\+run_name|\+cell_id)=|^pretrain")
    def neutral(words):
        return [w for w in words if not drop.match(w)]
    for ours, theirs in (("ctl_trminj_h16_k6", "cc27_trm_h16_k6_s21"), *((f"ctl_nozskip{t}_h16_k6", "cx27_noz_h16_k6_s71") for t in ("21", "7x14", "4x11x18"))):
        body = next(b for n, b in new.items() if n.startswith(ours + "_s"))
        text = re.search(r"^\d{4} " + theirs + r"\n((?:    \| .*\n?)+)", ref, re.M).group(1).replace("    | ", "").replace("\\\n", " ")
        assert neutral(body) == neutral(shlex.split(text))
        assert [w for w in body if w.startswith("arch.input_")] == [
            {"ctl_trminj_h16_k6": "arch.input_every_call=True"}.get(ours, f"arch.input_skip_calls=[{ours.split('skip')[-1].split('_')[0].replace('x', ',')}]")]


def test_subsets_keep_seeds_and_entry_changes_only_the_entry(tmp_path):
    full = jobs("--stages", "e f")
    for n in (3, 5, 10):
        part = jobs("--stages", "e f", "--per-k", str(n))
        assert len(part) == 12 * n and all(full[k] == v for k, v in part.items())
    alt = jobs("--stages", "f", "--per-k", "3", "--entry", "pretrain")
    for name, words in alt.items():
        assert words == [w.replace("pretrain_streams.py", "pretrain.py").replace("stream=seedseq-v1", "stream=additive") for w in full[name]]
        assert words != full[name]
    assert subprocess.run(["bash", str(SCRIPT), "--entry", "x"], cwd=REPO, capture_output=True).returncode == 2
    for q in ("scripts/queue", "scripts/queue/jobs"):
        assert subprocess.run(["bash", str(SCRIPT), "--stages", "e f", "--out", q], cwd=REPO, capture_output=True).returncode == 2


# ------------------------------------------------------------------------- the real entry, 2 steps

DRIVER = r"""
import json, math, os, sys, types
import torch as real
real.set_num_threads(1)
real.Tensor.cuda = lambda self, *a, **k: self
import pretrain, pretrain_streams, utils.z_logging as z
cpu = types.ModuleType("torch")
cpu.__getattr__ = lambda n: getattr(real, n)
cpu.device = lambda *a, **k: real.device("cpu")
cpu.zeros = lambda *a, **k: real.zeros(*a, **{**k, **({"device": "cpu"} if "device" in k else {})})
z._probe_forward.__kwdefaults__["device"] = "cpu"
pretrain.torch = cpu
loader = pretrain.DataLoader
pretrain.DataLoader = lambda ds, **k: loader(ds, batch_size=None)
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
for job in json.load(open(sys.argv[1])):
    log = []
    pretrain.wandb.init = lambda **k: None
    pretrain.wandb.log = lambda m, step=None: log.append(m)
    pretrain.wandb.finish = lambda: None
    GlobalHydra.instance().clear()
    with initialize_config_dir(os.path.abspath("config"), version_base=None):
        c = compose("cfg_pretrain", overrides=job["overrides"])
    pretrain.launch.__wrapped__(c)
    loss = [float(m["train/lm_loss"]) for m in log if m and "train/lm_loss" in m]
    assert len(loss) == 2 and all(map(math.isfinite, loss)), loss
    assert sum(1 for m in log if m and "all" in m) == 1
    print("DONE", job["name"], c.arch.name, *loss)
"""


def tiny_data(root):
    for split in ("train", "test"):
        d = root / split
        d.mkdir(parents=True)
        perm = np.stack([np.random.default_rng(i).permutation(10) + 1 for i in range(8)]).astype(np.int32)
        np.save(d / "all__inputs.npy", perm)
        np.save(d / "all__labels.npy", perm[:, ::-1].copy())
        np.save(d / "all__puzzle_identifiers.npy", np.zeros(8, dtype=np.int32))
        np.save(d / "all__puzzle_indices.npy", np.arange(9, dtype=np.int32))
        np.save(d / "all__group_indices.npy", np.arange(9, dtype=np.int32))
        (d / "dataset.json").write_text(json.dumps(dict(
            pad_id=0, ignore_label_id=0, blank_identifier_id=0, vocab_size=11, seq_len=10, num_puzzle_identifiers=1,
            total_groups=8, mean_puzzle_examples=1.0, total_puzzles=8, sets=["all"])))
    (root / "identifiers.json").write_text('["<blank>"]')


def test_job_lines_resolve_and_train_two_steps_on_cpu(tmp_path):
    """The overrides of the job files themselves; later overrides shrink model, data and length."""
    tiny_data(tmp_path / "data")
    todo, small = [], {"epochs": 2, "eval_interval": 2, "data_paths": f"[{tmp_path / 'data'}]"}
    for name, words in jobs("--stages", "e f", "--per-k", "1").items():
        if "_k5_" in name:
            over = [w for w in words[3:] if w.split("=")[0] not in small]
            over += [f"{k}={v}" for k, v in small.items()] + ["global_batch_size=8", "arch.hidden_size=64", "arch.puzzle_emb_len=2", "+z_probe_size=8", f"+checkpoint_path={tmp_path / name}"]
            (tmp_path / name).mkdir()
            todo.append(dict(name=name, overrides=over))
    assert len(todo) == 4
    (tmp_path / "jobs.json").write_text(json.dumps(todo))
    r = subprocess.run([sys.executable, "-c", DRIVER, str(tmp_path / "jobs.json")], cwd=REPO, capture_output=True, text=True,
                       env={**os.environ, "DISABLE_COMPILE": "1", "WANDB_MODE": "disabled", "OMP_NUM_THREADS": "1"})
    done = [line.split() for line in r.stdout.splitlines() if line.startswith("DONE")]
    assert r.returncode == 0 and len(done) == 4, r.stderr[-3000:]
    assert ["trm_inj" in d[2] for d in done] == [True, False, False, False]
    assert len({d[3] for d in done[1:]}) == 3  # different placements, different seeds: different losses
