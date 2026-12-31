"""`trm` with an option to add the input embedding at every call of the block.

`trm` applies its shared block `H_cycles * (L_cycles + 1)` times per supervision step. The first
`L_cycles` calls of a cycle update z_L from `z_L + z_H + input`; the last one updates z_H from
`z_H + z_L`, without the input. With `input_every_call=True` that call reads `z_H + z_L + input`.
`input_every_call=False` (default) runs the parent's forward unchanged.

Nothing else differs: two states, parameters, buffers, state-dict keys, initial values for a given
seed, the number of calls, the calls that carry gradient, halting and the loss path are the
parent's. `trm.py` is not modified.

Arch target: `recursive_reasoning.trm_inj@TinyRecursiveReasoningModel_ACTV1_Inj`.
"""
from typing import Dict, Tuple

import torch
from torch import nn

from models.recursive_reasoning.trm import (
    TinyRecursiveReasoningModel_ACTV1,
    TinyRecursiveReasoningModel_ACTV1Config,
    TinyRecursiveReasoningModel_ACTV1InnerCarry,
    TinyRecursiveReasoningModel_ACTV1_Inner,
)


class TinyRecursiveReasoningModel_ACTV1InjConfig(TinyRecursiveReasoningModel_ACTV1Config):
    input_every_call: bool = False


class TinyRecursiveReasoningModel_ACTV1_InjInner(TinyRecursiveReasoningModel_ACTV1_Inner):
    def _cycle(self, z_H: torch.Tensor, z_L: torch.Tensor, input_embeddings: torch.Tensor, seq_info: dict) -> Tuple[torch.Tensor, torch.Tensor]:
        for _L_step in range(self.config.L_cycles):
            z_L = self.L_level(z_L, z_H + input_embeddings, **seq_info)
        z_H = self.L_level(z_H, z_L + input_embeddings, **seq_info)
        return z_H, z_L

    def forward(self, carry: TinyRecursiveReasoningModel_ACTV1InnerCarry, batch: Dict[str, torch.Tensor]) -> Tuple[TinyRecursiveReasoningModel_ACTV1InnerCarry, torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        if not self.config.input_every_call:
            return super().forward(carry, batch)

        seq_info = dict(
            cos_sin=self.rotary_emb() if hasattr(self, "rotary_emb") else None,
        )
        input_embeddings = self._input_embeddings(batch["inputs"], batch["puzzle_identifiers"])

        z_H, z_L = carry.z_H, carry.z_L
        # H_cycles-1 cycles without grad, as in the parent
        with torch.no_grad():
            for _H_step in range(self.config.H_cycles - 1):
                z_H, z_L = self._cycle(z_H, z_L, input_embeddings, seq_info)
        # 1 cycle with grad
        z_H, z_L = self._cycle(z_H, z_L, input_embeddings, seq_info)

        new_carry = TinyRecursiveReasoningModel_ACTV1InnerCarry(z_H=z_H.detach(), z_L=z_L.detach())
        output = self.lm_head(z_H)[:, self.puzzle_emb_len:]
        q_logits = self.q_head(z_H[:, 0]).to(torch.float32)
        return new_carry, output, (q_logits[..., 0], q_logits[..., 1])


class TinyRecursiveReasoningModel_ACTV1_Inj(TinyRecursiveReasoningModel_ACTV1):
    """ACT wrapper; forward and initial_carry are inherited unchanged."""

    def __init__(self, config_dict: dict):
        # Do not call the parent __init__: it would build a second inner network.
        nn.Module.__init__(self)
        self.config = TinyRecursiveReasoningModel_ACTV1InjConfig(**config_dict)
        self.inner = TinyRecursiveReasoningModel_ACTV1_InjInner(self.config)
