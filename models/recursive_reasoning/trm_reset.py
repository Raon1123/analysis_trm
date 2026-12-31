"""TRM with the inner state re-initialised at EVERY supervision step (H3 state-reset control).

The only difference from ``recursive_reasoning.trm``: z_H / z_L start from H_init / L_init
on every ACT (supervision) step, instead of only for sequences that halted on the previous
step. The step counter, halting, exploration, data replacement, the inner network and the
loss path are inherited unchanged -- the parent ``forward`` is called as is, so no logic is
duplicated here. Parameters, buffers and state-dict keys are identical to the parent's.

Consequence to keep in mind when reading results: in eval mode every one of the
halt_max_steps steps starts from the same state, so all steps produce the same output and
the model is evaluated at an effective recursion depth of one supervision step.

``recursive_reasoning/trm.py`` is not modified. Prereg draft:
reports/figures/2026-11-26_trm-advantage-agora/H3_state-reset-control_prereg-DRAFT.md
"""
from typing import Dict, Tuple

import torch

from models.recursive_reasoning.trm import (
    TinyRecursiveReasoningModel_ACTV1,
    TinyRecursiveReasoningModel_ACTV1Carry,
)


class TinyRecursiveReasoningModel_ACTV1_Reset(TinyRecursiveReasoningModel_ACTV1):
    """ACT wrapper whose inner carry is reset to (H_init, L_init) before every step."""

    def forward(self, carry: TinyRecursiveReasoningModel_ACTV1Carry, batch: Dict[str, torch.Tensor]) -> Tuple[TinyRecursiveReasoningModel_ACTV1Carry, Dict[str, torch.Tensor]]:
        reset_all = torch.ones_like(carry.halted, dtype=torch.bool)
        carry = TinyRecursiveReasoningModel_ACTV1Carry(
            inner_carry=self.inner.reset_carry(reset_all, carry.inner_carry),
            steps=carry.steps,
            halted=carry.halted,
            current_data=carry.current_data,
        )
        return super().forward(carry, batch)
