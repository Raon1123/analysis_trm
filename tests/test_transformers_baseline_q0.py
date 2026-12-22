"""CPU unit tests for `models/recursive_reasoning/transformers_baseline_q0.py` (E5-GPU halting control).

Verifies:
(a) At `halt_max_steps=1`, bitwise identical initial weights, forward logits, loss,
    halt logits, carry, and parameter gradients relative to `transformers_baseline`
    for the same random seed.
(b) At `halt_max_steps=16` in training mode (`halt_exploration_prob=0.0`), when
    `-5.0 = q_continue < q_halt = -1.0 < 0`, stock `transformers_baseline` halts
    (`q_halt > q_continue` is True) whereas `transformers_baseline_q0` does NOT halt
    (`q_halt > 0` is False); and when `q_halt = +0.5 > 0`, `transformers_baseline_q0`
    DOES halt (`q_halt > 0` is True).
(c) Evaluation mode (`act_inference=False`) runs all `halt_max_steps` steps, exploration
    delay behaves identically, Hydra YAML config aligns with `transformers_baseline.yaml`,
    and frozen upstream file SHA-256 digests remain untouched.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import pytest
import torch
import yaml

from models.losses import ACTLossHead
from models.recursive_reasoning.transformers_baseline import Model_ACTV2 as BaseModel
from models.recursive_reasoning.transformers_baseline_q0 import Model_ACTV2 as Q0Model
from utils.functions import load_model_class

B = 3
SEQ_LEN = 11
VOCAB_SIZE = 12
REPO = Path(__file__).resolve().parents[1]
FROZEN_BASE_SHA = "a8a4c5da76b86a7c3bf595da3c7980e0aca45a5d786a041a3f2a5556b8e23ba6"


def _cfg(**overrides):
    cfg = dict(
        batch_size=B,
        seq_len=SEQ_LEN,
        puzzle_emb_ndim=32,
        num_puzzle_identifiers=4,
        vocab_size=VOCAB_SIZE,
        H_cycles=1,
        H_layers=2,
        loops=21,
        loop_input_injection=True,
        loop_grad_cycles=7,
        hidden_size=32,
        expansion=4,
        num_heads=2,
        pos_encodings="rope",
        halt_max_steps=1,
        halt_exploration_prob=0.1,
        act_enabled=True,
        act_inference=False,
        forward_dtype="float32",
    )
    cfg.update(overrides)
    return cfg


def _build(cls, seed: int = 42, **overrides):
    torch.manual_seed(seed)
    return cls(_cfg(**overrides))


def _batch(seed: int = 123):
    g = torch.Generator().manual_seed(seed)
    return {
        "inputs": torch.randint(1, VOCAB_SIZE, (B, SEQ_LEN), generator=g, dtype=torch.int32),
        "labels": torch.randint(1, VOCAB_SIZE, (B, SEQ_LEN), generator=g, dtype=torch.int32),
        "puzzle_identifiers": torch.zeros(B, dtype=torch.int32),
    }


@pytest.mark.parametrize("train_mode", [True, False])
@pytest.mark.parametrize("loops,grad_cycles", [(1, 0), (21, 7), (21, 0)])
def test_halt1_bitwise_identical_to_transformers_baseline(train_mode: bool, loops: int, grad_cycles: int):
    m_base = _build(BaseModel, seed=2026, halt_max_steps=1, loops=loops, loop_grad_cycles=grad_cycles)
    m_q0 = _build(Q0Model, seed=2026, halt_max_steps=1, loops=loops, loop_grad_cycles=grad_cycles)

    # 1. Bitwise identical initial weights and buffers
    sd_base = m_base.state_dict()
    sd_q0 = m_q0.state_dict()
    assert list(sd_base.keys()) == list(sd_q0.keys())
    for k in sd_base:
        assert sd_base[k].shape == sd_q0[k].shape, k
        assert torch.equal(sd_base[k], sd_q0[k]), k

    loss_base = ACTLossHead(m_base, loss_type="stablemax_cross_entropy").train(train_mode)
    loss_q0 = ACTLossHead(m_q0, loss_type="stablemax_cross_entropy").train(train_mode)

    batch = _batch(seed=777)
    carry_base = loss_base.initial_carry(batch)
    carry_q0 = loss_q0.initial_carry(batch)

    return_keys = ("logits", "q_halt_logits", "q_continue_logits", "preds")
    new_carry_base, total_loss_base, metrics_base, out_base, all_halted_base = loss_base(
        return_keys=return_keys, carry=carry_base, batch=batch
    )
    new_carry_q0, total_loss_q0, metrics_q0, out_q0, all_halted_q0 = loss_q0(
        return_keys=return_keys, carry=carry_q0, batch=batch
    )

    # 2. Bitwise identical logits, halt logits, loss, metrics, and carry
    assert bool(all_halted_base) is True and bool(all_halted_q0) is True
    for k in return_keys:
        assert torch.equal(out_base[k], out_q0[k]), f"output mismatch on {k}"
    assert torch.equal(total_loss_base, total_loss_q0)
    assert metrics_base.keys() == metrics_q0.keys()
    for mk in metrics_base:
        assert torch.equal(metrics_base[mk], metrics_q0[mk]), f"metric mismatch on {mk}"

    assert torch.equal(new_carry_base.inner_carry.z_H, new_carry_q0.inner_carry.z_H)
    assert torch.equal(new_carry_base.steps, new_carry_q0.steps)
    assert torch.equal(new_carry_base.halted, new_carry_q0.halted)

    # 3. Bitwise identical gradients across all parameters
    total_loss_base.backward()
    total_loss_q0.backward()
    params_base = dict(m_base.named_parameters())
    params_q0 = dict(m_q0.named_parameters())
    assert params_base.keys() == params_q0.keys()
    for name in params_base:
        gb = params_base[name].grad
        gq = params_q0[name].grad
        if gb is None:
            assert gq is None, name
        else:
            assert gq is not None, name
            assert torch.equal(gb, gq), f"gradient mismatch on {name}"


def test_halt16_training_halting_rule_q0_vs_stock():
    """Verify exact halting divergence when q_continue = -5.0 < q_halt = -1.0 < 0, and halting when q_halt = +0.5 > 0."""
    m_base = _build(BaseModel, seed=99, halt_max_steps=16, halt_exploration_prob=0.0, act_enabled=True).train()
    m_q0 = _build(Q0Model, seed=99, halt_max_steps=16, halt_exploration_prob=0.0, act_enabled=True).train()

    # Force q_head output to constant (q_halt = -1.0, q_continue = -5.0)
    with torch.no_grad():
        for m in (m_base, m_q0):
            m.inner.q_head.weight.zero_()
            m.inner.q_head.bias[0] = -1.0
            m.inner.q_head.bias[1] = -5.0

    batch = _batch(seed=321)
    c_base, out_base = m_base(m_base.initial_carry(batch), batch)
    c_q0, out_q0 = m_q0(m_q0.initial_carry(batch), batch)

    assert torch.allclose(out_base["q_halt_logits"], torch.full((B,), -1.0))
    assert torch.allclose(out_base["q_continue_logits"], torch.full((B,), -5.0))
    assert torch.equal(out_base["q_halt_logits"], out_q0["q_halt_logits"])
    assert torch.equal(out_base["q_continue_logits"], out_q0["q_continue_logits"])

    # Stock transformers_baseline: q_halt (-1.0) > q_continue (-5.0) is True -> HALTS at step 1!
    assert torch.all(c_base.steps == 1)
    assert torch.all(c_base.halted)

    # transformers_baseline_q0: q_halt (-1.0) > 0 is False -> DOES NOT HALT at step 1!
    assert torch.all(c_q0.steps == 1)
    assert not torch.any(c_q0.halted)

    # Continuing with q_halt = -1.0 < 0 must run all remaining steps 2..15 unhalted, halting only at step 16
    for expected_step in range(2, 16):
        c_q0, _ = m_q0(c_q0, batch)
        assert torch.all(c_q0.steps == expected_step)
        assert not torch.any(c_q0.halted)
    c_q0, _ = m_q0(c_q0, batch)
    assert torch.all(c_q0.steps == 16)
    assert torch.all(c_q0.halted)

    # Now set q_halt = +0.5 > 0 (even if q_continue = +1.0 > q_halt, or q_continue = -5.0):
    # transformers_baseline_q0 MUST halt at step 1 because q_halt > 0 is True!
    with torch.no_grad():
        m_q0.inner.q_head.weight.zero_()
        m_q0.inner.q_head.bias[0] = 0.5
        m_q0.inner.q_head.bias[1] = -5.0

    c_q0_pos, out_q0_pos = m_q0(m_q0.initial_carry(batch), batch)
    assert torch.allclose(out_q0_pos["q_halt_logits"], torch.full((B,), 0.5))
    assert torch.all(c_q0_pos.steps == 1)
    assert torch.all(c_q0_pos.halted)

    # Opposite asymmetry check: q_continue = +1.0 > q_halt = +0.5 > 0 -> q0 halts, stock continues
    with torch.no_grad():
        for m in (m_base, m_q0):
            m.inner.q_head.weight.zero_()
            m.inner.q_head.bias[0] = 0.5
            m.inner.q_head.bias[1] = 1.0

    c_base_opp, _ = m_base(m_base.initial_carry(batch), batch)
    c_q0_opp, _ = m_q0(m_q0.initial_carry(batch), batch)
    assert not torch.any(c_base_opp.halted)
    assert torch.all(c_q0_opp.halted)


def test_eval_runs_all_steps_and_exploration_delays_early_halt():
    # In eval mode (act_inference=False), even q_halt = +2.0 > 0 must run all 16 steps
    m_eval = _build(Q0Model, seed=11, halt_max_steps=16, halt_exploration_prob=0.0, act_inference=False).eval()
    with torch.no_grad():
        m_eval.inner.q_head.weight.zero_()
        m_eval.inner.q_head.bias[0] = 2.0
    batch = _batch(seed=55)
    carry = m_eval.initial_carry(batch)
    for step in range(1, 16):
        carry, _ = m_eval(carry, batch)
        assert torch.all(carry.steps == step)
        assert not torch.any(carry.halted)
    carry, _ = m_eval(carry, batch)
    assert torch.all(carry.steps == 16)
    assert torch.all(carry.halted)

    # With halt_exploration_prob=1.0 in training mode, min_halt_steps in [2, 16], so step 1 never halts
    m_exp = _build(Q0Model, seed=12, halt_max_steps=16, halt_exploration_prob=1.0, act_enabled=True).train()
    with torch.no_grad():
        m_exp.inner.q_head.weight.zero_()
        m_exp.inner.q_head.bias[0] = 2.0
    c_exp, _ = m_exp(m_exp.initial_carry(batch), batch)
    assert torch.all(c_exp.steps == 1)
    assert not torch.any(c_exp.halted)


def test_yaml_registration_and_frozen_base_sha():
    base_src = REPO / "models/recursive_reasoning/transformers_baseline.py"
    assert hashlib.sha256(base_src.read_bytes()).hexdigest() == FROZEN_BASE_SHA

    base_yaml = yaml.safe_load((REPO / "config/arch/transformers_baseline.yaml").read_text())
    q0_yaml = yaml.safe_load((REPO / "config/arch/transformers_baseline_q0.yaml").read_text())

    assert q0_yaml["name"] == "recursive_reasoning.transformers_baseline_q0@Model_ACTV2"
    loaded_cls = load_model_class(q0_yaml["name"])
    assert loaded_cls is Q0Model
    assert q0_yaml["no_ACT_continue"] is True
    assert q0_yaml["loop_input_injection_skip_period"] == 0

    base_core = {k: v for k, v in base_yaml.items() if k != "name"}
    q0_core = {
        k: v
        for k, v in q0_yaml.items()
        if k not in ("name", "no_ACT_continue", "loop_input_injection_skip_period")
    }
    assert base_core == q0_core
