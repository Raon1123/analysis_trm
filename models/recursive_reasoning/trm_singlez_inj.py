"""`trm_singlez` with an option to add the input embedding at every call of the block.

`trm_singlez` applies its shared block `H_cycles * (L_cycles + 1)` times per supervision step and
adds the input embedding before the first `L_cycles` calls of each cycle, not before the last one.
With `input_every_call=True` the last call of each cycle receives the input embedding too.
`input_every_call=False` (default) runs the parent's forward unchanged.

Nothing else differs: parameters, buffers, state-dict keys, initial values for a given seed, the
number of calls, the calls that carry gradient, halting and the loss path are the parent's.
`trm_singlez.py` is not modified.

Arch target: `recursive_reasoning.trm_singlez_inj@TinyRecursiveReasoningModel_ACTV1_Inj`.
"""
from typing import Dict, Tuple

import torch
from torch import nn

from models.recursive_reasoning.trm_singlez import (
    TinyRecursiveReasoningModel_ACTV1,
    TinyRecursiveReasoningModel_ACTV1Config,
    TinyRecursiveReasoningModel_ACTV1InnerCarry,
    TinyRecursiveReasoningModel_ACTV1_Inner,
)


class TinyRecursiveReasoningModel_ACTV1InjConfig(TinyRecursiveReasoningModel_ACTV1Config):
    input_every_call: bool = False


class TinyRecursiveReasoningModel_ACTV1_InjInner(TinyRecursiveReasoningModel_ACTV1_Inner):
    def forward(self, carry: TinyRecursiveReasoningModel_ACTV1InnerCarry, batch: Dict[str, torch.Tensor]) -> Tuple[TinyRecursiveReasoningModel_ACTV1InnerCarry, torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        if not self.config.input_every_call:
            return super().forward(carry, batch)

        seq_info = dict(
            cos_sin=self.rotary_emb() if hasattr(self, "rotary_emb") else None,
        )
        input_embeddings = self._input_embeddings(batch["inputs"], batch["puzzle_identifiers"])

        calls_per_cycle = self.config.L_cycles + 1
        z_L = carry.z_L
        # H_cycles-1 cycles without grad, as in the parent
        with torch.no_grad():
            for _call in range((self.config.H_cycles - 1) * calls_per_cycle):
                z_L = self.L_level(z_L + input_embeddings, **seq_info)
        # 1 cycle with grad
        for _call in range(calls_per_cycle):
            z_L = self.L_level(z_L + input_embeddings, **seq_info)

        new_carry = TinyRecursiveReasoningModel_ACTV1InnerCarry(z_L=z_L.detach())
        output = self.lm_head(z_L)[:, self.puzzle_emb_len:]
        q_logits = self.q_head(z_L[:, 0]).to(torch.float32)
        return new_carry, output, (q_logits[..., 0], q_logits[..., 1])


class TinyRecursiveReasoningModel_ACTV1_Inj(TinyRecursiveReasoningModel_ACTV1):
    """ACT wrapper; forward and initial_carry are inherited unchanged."""

    def __init__(self, config_dict: dict):
        # Do not call the parent __init__: it would build a second inner network.
        nn.Module.__init__(self)
        self.config = TinyRecursiveReasoningModel_ACTV1InjConfig(**config_dict)
        self.inner = TinyRecursiveReasoningModel_ACTV1_InjInner(self.config)
