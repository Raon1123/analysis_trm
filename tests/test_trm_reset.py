"""models/recursive_reasoning/trm_reset.py (H3 state-reset control arm).

The parent trm.py is untouched; the subclass only re-initialises the inner state before every
supervision step. CPU, float32, tiny config -- no GPU, no data files.

Checks (prereg gate 3):
  (i)   reset arm: the state fed to the inner network equals (H_init, L_init) on EVERY step;
        contrast: the parent feeds a non-initial state to non-halted rows from step 2 on.
  (ii)  reset arm, eval, halt 16: step-16 logits == step-1 logits == the parent's halt-1 logits;
        contrast: the parent's step-16 logits differ from its step-1 logits.
  (iii) the carry arm (parent trm) is unchanged: pinned sha256 of trm.py, forward not patched,
        identical state-dict keys / shapes / initial values under the same seed, yaml differs in name only.
  (iv)  step counter, halting, data replacement and the loss path are the parent's: with the inner
        network stubbed to the same outputs, steps / halted / current_data match over 40 training
        steps; with the real network, the first training step gives the same loss, metrics and grads.
  (v)   the z-probe (utils.z_logging._probe_forward) runs on the reset arm without NaN: all
        step deltas are exactly 0 and the extra sequence metrics report status_ok.
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path

import pytest
import torch
import yaml

from models.losses import ACTLossHead
from models.recursive_reasoning import trm as trm_module
from models.recursive_reasoning.trm import (
    TinyRecursiveReasoningModel_ACTV1 as Carry,
    TinyRecursiveReasoningModel_ACTV1InnerCarry as InnerCarry,
)
from models.recursive_reasoning.trm_reset import TinyRecursiveReasoningModel_ACTV1_Reset as Reset
from utils.functions import load_model_class

# Tiny tensors: the default of one thread per core (128 on the lab server) made this file take
# 6 min 22 s and pushed the shared host's load to ~128; four threads finish it in ~8 s.
torch.set_num_threads(min(4, torch.get_num_threads()))

B, SEQ, VOCAB, HID, PLEN = 6, 11, 12, 32, 4
REPO = Path(__file__).resolve().parents[1]
PARENT_SHA = "3454818b64a1abb45c062782d380aa4bb560e2cb35db9cc309cf367ca3ac262c"
PARENT_YAML_SHA = "19c2722f5ea36c2d2b8eb193c8431b307add6c904fef70ac5c209ee2d5c4b526"


def _cfg(**over):
    cfg = dict(batch_size=B, seq_len=SEQ, puzzle_emb_ndim=HID, num_puzzle_identifiers=1, vocab_size=VOCAB,
               H_cycles=3, L_cycles=6, H_layers=0, L_layers=2, hidden_size=HID, expansion=4, num_heads=2,
               pos_encodings="rope", halt_max_steps=16, halt_exploration_prob=0.1, forward_dtype="float32",
               mlp_t=False, puzzle_emb_len=PLEN, no_ACT_continue=True)
    cfg.update(over)
    return cfg


def _build(cls, seed=0, **over):
    torch.manual_seed(seed)
    model = cls(_cfg(**over))
    # the q head is initialised to (weight 0, bias -5); perturb it and the zero-initialised puzzle
    # embedding so that halting decisions and outputs actually depend on the state and the input
    g = torch.Generator().manual_seed(1000 + seed)
    with torch.no_grad():
        model.inner.q_head.weight.copy_(torch.randn(model.inner.q_head.weight.shape, generator=g))
        model.inner.q_head.bias.zero_()
    return model


def _batch(seed=123):
    g = torch.Generator().manual_seed(seed)
    inputs = torch.randint(1, VOCAB, (B, SEQ), generator=g, dtype=torch.int32)
    labels = torch.randint(1, VOCAB, (B, SEQ), generator=g, dtype=torch.int64)
    return {"inputs": inputs, "labels": labels, "puzzle_identifiers": torch.zeros(B, dtype=torch.int32)}


def _record_inner_inputs(model):
    """Wrap model.inner.forward; returns the list of (z_H, z_L) the inner network was called with."""
    seen = []
    orig = model.inner.forward

    def wrapped(carry, batch):
        seen.append((carry.z_H.clone(), carry.z_L.clone()))
        return orig(carry, batch)

    model.inner.forward = wrapped
    return seen


def _is_init(model, z_h, z_l):
    h = model.inner.H_init.expand_as(z_h)
    l_ = model.inner.L_init.expand_as(z_l)
    return (z_h == h).flatten(1).all(1) & (z_l == l_).flatten(1).all(1)  # per row


def _eval_rollout(model, n_steps):
    model.eval()
    batch = _batch()
    carry = model.initial_carry(batch)
    logits, halted = [], []
    with torch.no_grad():
        for _ in range(n_steps):
            carry, out = model(carry, batch)
            logits.append(out["logits"].clone())
            halted.append(carry.halted.clone())
    return logits, halted, carry


# --------------------------------------------------------------------------- (i)
@pytest.mark.parametrize("training", [False, True])
def test_reset_arm_inner_input_is_always_the_initial_state(training):
    model = _build(Reset)
    seen = _record_inner_inputs(model)
    model.train(training)
    batch = _batch()
    torch.manual_seed(7)
    carry = model.initial_carry(batch)
    with torch.no_grad():
        for _ in range(20):
            carry, _out = model(carry, batch)
    assert len(seen) == 20
    for z_h, z_l in seen:
        assert _is_init(model, z_h, z_l).all()


def test_contrast_parent_inner_input_is_not_initial_after_step_one():
    model = _build(Carry)
    seen = _record_inner_inputs(model)
    model.eval()
    batch = _batch()
    carry = model.initial_carry(batch)
    halted_before = []
    with torch.no_grad():
        for _ in range(16):
            halted_before.append(carry.halted.clone())
            carry, _out = model(carry, batch)
    assert _is_init(model, *seen[0]).all()  # step 1: everything was halted, so everything is reset
    for t in range(1, 16):  # steps 2..16 in eval: nothing halted in between, state is carried
        assert not halted_before[t].any()
        assert not _is_init(model, *seen[t]).any()


# --------------------------------------------------------------------------- (ii)
def test_reset_arm_eval_step16_equals_step1_and_parent_halt1():
    reset = _build(Reset, seed=3)
    logits, halted, _ = _eval_rollout(reset, 16)
    for t in range(1, 16):
        assert torch.equal(logits[t], logits[0])
    assert [bool(h.all()) for h in halted] == [False] * 15 + [True]  # still 16 steps per example

    parent_h1 = _build(Carry, seed=3, halt_max_steps=1)
    parent_h1.load_state_dict(reset.state_dict())
    logits_h1, halted_h1, _ = _eval_rollout(parent_h1, 1)
    assert bool(halted_h1[0].all())
    assert torch.equal(logits_h1[0], logits[15])


def test_contrast_parent_eval_step16_differs_from_step1():
    parent = _build(Carry, seed=3)
    logits, halted, _ = _eval_rollout(parent, 16)
    assert not torch.allclose(logits[15], logits[0])
    assert [bool(h.all()) for h in halted] == [False] * 15 + [True]


def test_same_weights_reset_and_parent_agree_on_step1_only():
    parent = _build(Carry, seed=3)
    reset = _build(Reset, seed=3)
    lp, _, _ = _eval_rollout(parent, 16)
    lr, _, _ = _eval_rollout(reset, 16)
    assert torch.equal(lp[0], lr[0])
    assert not torch.allclose(lp[1], lr[1])


# --------------------------------------------------------------------------- (iii)
def test_parent_file_and_class_are_untouched():
    assert hashlib.sha256((REPO / "models/recursive_reasoning/trm.py").read_bytes()).hexdigest() == PARENT_SHA
    assert Reset.__mro__[1] is Carry
    assert Carry.forward is not Reset.forward
    assert Carry.forward.__module__ == "models.recursive_reasoning.trm"
    assert Carry.forward.__code__.co_filename == trm_module.__file__
    # the subclass overrides forward and nothing else
    own = {k for k in vars(Reset) if not k.startswith("__")}
    assert own == {"forward"}


def test_state_dict_keys_shapes_and_seeded_init_are_identical():
    torch.manual_seed(11)
    parent = Carry(_cfg())
    torch.manual_seed(11)
    reset = Reset(_cfg())
    sp, sr = parent.state_dict(), reset.state_dict()
    assert list(sp.keys()) == list(sr.keys())
    for k in sp:
        assert sp[k].shape == sr[k].shape and sp[k].dtype == sr[k].dtype
        assert torch.equal(sp[k], sr[k]), k
    assert [n for n, _ in parent.named_parameters()] == [n for n, _ in reset.named_parameters()]
    reset.load_state_dict(sp, strict=True)
    parent.load_state_dict(sr, strict=True)


def test_yaml_differs_from_parent_in_name_only_and_loads():
    parent_path = REPO / "config/arch/trm.yaml"
    assert hashlib.sha256(parent_path.read_bytes()).hexdigest() == PARENT_YAML_SHA
    p_lines = parent_path.read_text().splitlines()
    r_lines = (REPO / "config/arch/trm_reset.yaml").read_text().splitlines()
    assert len(p_lines) == len(r_lines)
    diff = [(a, b) for a, b in zip(p_lines, r_lines) if a != b]
    assert diff == [("name: recursive_reasoning.trm@TinyRecursiveReasoningModel_ACTV1",
                     "name: recursive_reasoning.trm_reset@TinyRecursiveReasoningModel_ACTV1_Reset")]
    cfg = yaml.safe_load((REPO / "config/arch/trm_reset.yaml").read_text())
    assert load_model_class(cfg["name"]) is Reset
    assert load_model_class(cfg["loss"]["name"]) is ACTLossHead


# --------------------------------------------------------------------------- (iv)
def _stub_inner(model, seed=99):
    """Replace the inner network by a state-independent stub: same outputs for both arms."""
    g = torch.Generator().manual_seed(seed)
    calls = []

    def stub(carry, batch):
        calls.append(1)
        z = torch.randn(B, SEQ + PLEN, HID, generator=g)
        logits = torch.randn(B, SEQ, VOCAB, generator=g)
        q_halt = torch.randn(B, generator=g)  # sign decides halting in training mode
        return InnerCarry(z_H=z, z_L=z.clone()), logits, (q_halt, torch.zeros(B))

    model.inner.forward = stub
    return calls


def _train_trace(cls, n_steps=40):
    model = _build(cls, seed=5)
    calls = _stub_inner(model)
    model.train()
    torch.manual_seed(2024)  # exploration RNG
    carry = model.initial_carry(_batch(0))
    trace = []
    for t in range(n_steps):
        batch = _batch(seed=500 + t)  # a fresh batch every step, as in the training loop
        carry, out = model(carry, batch)
        trace.append((carry.steps.clone(), carry.halted.clone(),
                      {k: v.clone() for k, v in carry.current_data.items()}, out["q_halt_logits"].clone()))
    assert len(calls) == n_steps  # exactly one inner call per supervision step
    return trace


def test_step_counter_halting_and_data_replacement_match_parent():
    tp, tr = _train_trace(Carry), _train_trace(Reset)
    saw_early_halt = saw_continue = saw_max = False
    for (sp, hp, dp, qp), (sr, hr, dr, qr) in zip(tp, tr):
        assert torch.equal(sp, sr) and torch.equal(hp, hr) and torch.equal(qp, qr)
        assert dp.keys() == dr.keys()
        for k in dp:
            assert torch.equal(dp[k], dr[k])
        saw_early_halt |= bool((hp & (sp < 16)).any())
        saw_continue |= bool((~hp).any())
        saw_max |= bool((sp == 16).any())
    # the trace must exercise early halting and continuing, or the comparison is vacuous
    assert saw_early_halt and saw_continue
    assert max(int(s.max()) for s, *_ in tp) > 1


def test_first_training_step_loss_metrics_and_grads_match_parent():
    results = []
    for cls in (Carry, Reset):
        model = _build(cls, seed=8)
        head = ACTLossHead(model, loss_type="stablemax_cross_entropy")
        head.train()
        batch = _batch()
        torch.manual_seed(77)
        carry = head.initial_carry(batch)
        new_carry, loss, metrics, outs, all_finish = head(return_keys=["logits", "preds"], carry=carry, batch=batch)
        loss.backward()
        grads = {n: (None if p.grad is None else p.grad.clone()) for n, p in model.named_parameters()}
        results.append((loss.detach(), metrics, outs, new_carry, grads, all_finish))
    (lp, mp, op, cp, gp, fp), (lr, mr, orr, cr, gr, fr) = results
    assert torch.equal(lp, lr) and math.isfinite(float(lp))
    assert mp.keys() == mr.keys()
    for k in mp:
        assert torch.equal(mp[k], mr[k]), k
    assert op.keys() == orr.keys() == {"logits", "preds"}
    assert torch.equal(op["logits"], orr["logits"])
    assert torch.equal(cp.steps, cr.steps) and torch.equal(cp.halted, cr.halted)
    assert bool(fp) == bool(fr)
    assert gp.keys() == gr.keys()
    n_with_grad = 0
    for n in gp:
        assert (gp[n] is None) == (gr[n] is None), n
        if gp[n] is not None:
            assert torch.equal(gp[n], gr[n]), n
            n_with_grad += 1
    assert n_with_grad > 0


def test_reset_arm_loss_at_step2_equals_parent_halt1_style_fresh_step():
    """From step 2 on the reset arm's loss is the loss of a fresh one-step forward on the same data."""
    reset = _build(Reset, seed=8)
    head = ACTLossHead(reset, loss_type="stablemax_cross_entropy")
    head.eval()  # eval: no early halting, so step 2 sees the same examples as step 1
    batch = _batch()
    carry = head.initial_carry(batch)
    with torch.no_grad():
        carry, loss1, _m, _o, _f = head(return_keys=[], carry=carry, batch=batch)
        carry, loss2, _m, _o, _f = head(return_keys=[], carry=carry, batch=batch)
    assert torch.equal(loss1, loss2)
    assert carry.steps.tolist() == [2] * B


# --------------------------------------------------------------------------- (v)
def test_z_probe_runs_on_reset_arm_with_zero_deltas_and_no_nan():
    from utils.z_logging import _probe_forward

    model = _build(Reset, seed=4)
    head = ACTLossHead(model, loss_type="stablemax_cross_entropy")
    head.eval()
    # a permutation-shaped probe: inputs are a permutation of 1..10 plus one separator token
    g = torch.Generator().manual_seed(1)
    perms = torch.stack([torch.randperm(10, generator=g) + 1 for _ in range(B)])
    inputs = torch.cat([perms, torch.full((B, 1), 11)], dim=1).to(torch.int32)
    labels = torch.cat([perms.roll(1, dims=1), torch.full((B, 1), -100)], dim=1).to(torch.int64)
    probe = {"inputs": inputs, "labels": labels, "puzzle_identifiers": torch.zeros(B, dtype=torch.int32)}
    result = _probe_forward(head, probe, device="cpu", compute_extra=True)
    assert len(result["step_deltas"]) == 15
    assert all(d == 0.0 for d in result["step_deltas"])
    assert math.isfinite(result["exact_acc"])
    assert torch.isfinite(result["z_H"].float()).all() and torch.isfinite(result["z_L"].float()).all()
    extra = result["extra_metrics"]
    assert extra["zseq/n_act_steps"] == 16.0
    assert extra["zseq/model_in_eval_mode"] == 1.0
    numeric = {k: v for k, v in extra.items() if isinstance(v, (int, float))}
    bad = {k: v for k, v in numeric.items() if isinstance(v, float) and math.isinf(v)}
    assert not bad, bad
    # status_ok == 1 means the extra reduction did not raise on the degenerate (constant) trajectory
    assert extra["zseq/status_ok"] == 1.0, {k: v for k, v in numeric.items() if k.startswith("zseq/status")}
