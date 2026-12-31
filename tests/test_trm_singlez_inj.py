"""`trm_singlez_inj`: input at every block call. CPU, float32, tiny config."""
from __future__ import annotations

from pathlib import Path

import pytest
import torch
import yaml

from models.losses import ACTLossHead
from models.recursive_reasoning.transformers_baseline_px import Model_ACTV2 as LoopPx
from models.recursive_reasoning.trm_singlez import TinyRecursiveReasoningModel_ACTV1 as Parent
from models.recursive_reasoning.trm_singlez_inj import TinyRecursiveReasoningModel_ACTV1_Inj as Inj
from utils.functions import load_model_class

REPO = Path(__file__).resolve().parents[1]
B, SEQ, VOCAB, HID, PLEN = 5, 11, 12, 32, 4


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
    """(losses, logits, halted, grads) over `steps` supervision steps with fresh batches."""
    head = ACTLossHead(model, loss_type="stablemax_cross_entropy")
    head.train(training)
    torch.manual_seed(99)
    carry, rec = head.initial_carry(batch(0)), []
    for t in range(steps):
        head.zero_grad(set_to_none=True)
        carry, loss, metrics, out, _ = head(carry=carry, batch=batch(t), return_keys=["logits", "q_halt_logits"])
        if training:
            loss.backward()
        rec += [loss.detach().clone(), out["logits"].clone(), out["q_halt_logits"].clone(), carry.halted.clone(), carry.steps.clone()]
        if training:
            rec += [p.grad.clone() for p in head.parameters() if p.grad is not None]
            rec.append(model.inner.puzzle_emb.local_weights.grad.clone())
    return rec


def same(a, b):
    return len(a) == len(b) and all(torch.equal(x, y) for x, y in zip(a, b))


@pytest.mark.parametrize("training", [True, False])
@pytest.mark.parametrize("halt", [1, 16])
def test_option_off_equals_trm_singlez_bitwise(halt, training):
    a, b = build(Parent, cfg(halt_max_steps=halt)), build(Inj, cfg(halt_max_steps=halt))
    sa, sb = a.state_dict(), b.state_dict()
    assert list(sa) == list(sb) and all(torch.equal(sa[k], sb[k]) for k in sa)
    assert same(rollout(a, 6, training), rollout(b, 6, training))


def test_option_on_keeps_parameters_and_changes_outputs():
    a, b = build(Parent, cfg()), build(Inj, cfg(input_every_call=True))
    sa, sb = a.state_dict(), b.state_dict()
    assert list(sa) == list(sb) and all(torch.equal(sa[k], sb[k]) for k in sa)
    assert not same(rollout(a, 2), rollout(b, 2))


@pytest.mark.parametrize("on,expected", [(False, 18), (True, 21)])
def test_number_of_calls_that_receive_the_input(on, expected):
    m = build(Inj, cfg(halt_max_steps=1, input_every_call=on))
    emb = m.inner._input_embeddings(batch(0)["inputs"], batch(0)["puzzle_identifiers"])
    seen, grad, orig = [], [], m.inner.L_level.forward
    prev = {}

    def spy(hidden_states, **kw):
        z = prev.get("z", m.inner.L_init.expand_as(hidden_states))
        seen.append(torch.equal(hidden_states, z + emb))
        assert seen[-1] or torch.equal(hidden_states, z)
        grad.append(torch.is_grad_enabled())
        prev["z"] = orig(hidden_states, **kw)
        return prev["z"]

    m.inner.L_level.forward = spy
    m.eval()
    m(m.initial_carry(batch(0)), batch(0))
    assert len(seen) == 21 and sum(seen) == expected and sum(grad) == 7


def test_option_on_at_halt_1_equals_the_looped_model_of_the_same_geometry():
    """Independent check of the schedule: 21 calls, input at each, gradient in the last 7."""
    loop = cfg(halt_max_steps=1, H_layers=2, H_cycles=1, loops=21, loop_grad_cycles=7, loop_input_injection=True,
               loop_input_injection_skip_period=0)
    for k in ("L_cycles", "L_layers", "mlp_t", "no_ACT_continue"):
        loop.pop(k)
    a, b = build(Inj, cfg(halt_max_steps=1, input_every_call=True)), build(LoopPx, loop)
    rename = {k: k.replace("H_level", "L_level").replace("H_init", "L_init") for k in b.state_dict()}
    assert set(rename.values()) == set(a.state_dict())
    assert all(torch.equal(v, a.state_dict()[rename[k]]) for k, v in b.state_dict().items())
    ra, rb = rollout(a, 3), rollout(b, 3)
    # parameters are registered in the same order, so gradients line up
    assert same(ra, rb)


def test_yaml_matches_trm_singlez():
    a = yaml.safe_load((REPO / "config/arch/trm_singlez.yaml").read_text())
    b = yaml.safe_load((REPO / "config/arch/trm_singlez_inj.yaml").read_text())
    assert load_model_class(b.pop("name")) is Inj and a.pop("name")
    assert b.pop("input_every_call") is False
    assert a == b
