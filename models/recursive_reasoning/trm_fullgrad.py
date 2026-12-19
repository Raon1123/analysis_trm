"""Two-state TRM with gradient through ALL H cycles (full-gradient control, G = C).

The only difference from ``recursive_reasoning.trm``: the inner forward does not wrap the
first H_cycles - 1 cycles in ``torch.no_grad()``. Every L_level call of one supervision step
therefore carries gradient (H3 L6 L_layers 2: C = G = 42 layer applications, against
C = 42, G = 14 in the parent). The carry between supervision steps is still detached, exactly
as in the parent. Forward values, parameters, buffers, state-dict keys and the parameter
initialisation (including RNG consumption) are identical to the parent's: the parent
constructor runs unchanged and only the class of ``self.inner`` is swapped afterwards.

``recursive_reasoning/trm.py`` is not modified. Context and reading rules:
lab/23_reports/11_lab-reports/2026-12-12_full-gradient-existing-data/
"""
from typing import Dict, Tuple

import torch

from models.recursive_reasoning.trm import (
    TinyRecursiveReasoningModel_ACTV1,
    TinyRecursiveReasoningModel_ACTV1_Inner,
    TinyRecursiveReasoningModel_ACTV1InnerCarry,
)


class TinyRecursiveReasoningModel_ACTV1_InnerFullGrad(TinyRecursiveReasoningModel_ACTV1_Inner):
    def forward(self, carry: TinyRecursiveReasoningModel_ACTV1InnerCarry, batch: Dict[str, torch.Tensor]) -> Tuple[TinyRecursiveReasoningModel_ACTV1InnerCarry, torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        seq_info = dict(
            cos_sin=self.rotary_emb() if hasattr(self, "rotary_emb") else None,
        )
        input_embeddings = self._input_embeddings(batch["inputs"], batch["puzzle_identifiers"])

        z_H, z_L = carry.z_H, carry.z_L
        # All H cycles with grad (parent: H_cycles - 1 under no_grad, last one with grad)
        for _H_step in range(self.config.H_cycles):
            for _L_step in range(self.config.L_cycles):
                z_L = self.L_level(z_L, z_H + input_embeddings, **seq_info)
            z_H = self.L_level(z_H, z_L, **seq_info)

        new_carry = TinyRecursiveReasoningModel_ACTV1InnerCarry(z_H=z_H.detach(), z_L=z_L.detach())  # New carry no grad (as parent)
        output = self.lm_head(z_H)[:, self.puzzle_emb_len:]
        q_logits = self.q_head(z_H[:, 0]).to(torch.float32)
        return new_carry, output, (q_logits[..., 0], q_logits[..., 1])


class TinyRecursiveReasoningModel_ACTV1_FullGrad(TinyRecursiveReasoningModel_ACTV1):
    """ACT wrapper identical to the parent except that the inner forward keeps gradient in every H cycle."""

    def __init__(self, config_dict: dict):
        super().__init__(config_dict)
        self.inner.__class__ = TinyRecursiveReasoningModel_ACTV1_InnerFullGrad
