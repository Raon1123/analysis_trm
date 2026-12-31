"""`trm_singlez` with a free choice of the block calls that do not receive the input embedding.

`trm_singlez` applies its shared block `C = H_cycles * (L_cycles + 1)` times per supervision step
and leaves the input out at the last call of each cycle (calls 7, 14, 21 for 3 cycles of 6 + 1).
`input_skip_calls` lists the calls, numbered 1..C, at which the input is left out:

    null (default)  the parent's forward, unchanged
    [7, 14, 21]     the parent's schedule, written out (3 cycles of 6 + 1)
    []              the input at every call
    [21], [7, 14], [4, 11, 18], ...   any other placement

Nothing else differs: parameters, buffers, state-dict keys, initial values for a given seed, the
number of calls, the calls that carry gradient (the last `L_cycles + 1`), halting and the loss
path are the parent's. `trm_singlez.py` is not modified.

Arch target: `recursive_reasoning.trm_singlez_skip@TinyRecursiveReasoningModel_ACTV1_Skip`.
"""
from typing import Dict, List, Optional, Tuple

import torch
from pydantic import model_validator
from torch import nn

from models.recursive_reasoning.trm_singlez import (
    TinyRecursiveReasoningModel_ACTV1,
    TinyRecursiveReasoningModel_ACTV1Config,
    TinyRecursiveReasoningModel_ACTV1InnerCarry,
    TinyRecursiveReasoningModel_ACTV1_Inner,
)


class TinyRecursiveReasoningModel_ACTV1SkipConfig(TinyRecursiveReasoningModel_ACTV1Config):
    input_skip_calls: Optional[List[int]] = None

    @model_validator(mode="after")
    def _calls_exist(self):
        calls, total = self.input_skip_calls, self.H_cycles * (self.L_cycles + 1)
        if calls is not None and (len(set(calls)) != len(calls) or any(not 1 <= c <= total for c in calls)):
            raise ValueError(f"input_skip_calls must be distinct calls in 1..{total}, got {calls}")
        return self


class TinyRecursiveReasoningModel_ACTV1_SkipInner(TinyRecursiveReasoningModel_ACTV1_Inner):
    def __init__(self, config: TinyRecursiveReasoningModel_ACTV1SkipConfig) -> None:
        super().__init__(config)
        calls_per_cycle = config.L_cycles + 1
        skip = set(config.input_skip_calls or [])
        gets_input = [c not in skip for c in range(1, config.H_cycles * calls_per_cycle + 1)]
        # Plain Python tuples: constant for the lifetime of the module.
        self._no_grad_calls = tuple(gets_input[:-calls_per_cycle])
        self._grad_calls = tuple(gets_input[-calls_per_cycle:])

    def forward(self, carry: TinyRecursiveReasoningModel_ACTV1InnerCarry, batch: Dict[str, torch.Tensor]) -> Tuple[TinyRecursiveReasoningModel_ACTV1InnerCarry, torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        if self.config.input_skip_calls is None:
            return super().forward(carry, batch)

        seq_info = dict(
            cos_sin=self.rotary_emb() if hasattr(self, "rotary_emb") else None,
        )
        input_embeddings = self._input_embeddings(batch["inputs"], batch["puzzle_identifiers"])

        z_L = carry.z_L
        # H_cycles-1 cycles without grad, as in the parent
        with torch.no_grad():
            for gets_input in self._no_grad_calls:
                z_L = self.L_level(z_L + input_embeddings if gets_input else z_L, **seq_info)
        # 1 cycle with grad
        for gets_input in self._grad_calls:
            z_L = self.L_level(z_L + input_embeddings if gets_input else z_L, **seq_info)

        new_carry = TinyRecursiveReasoningModel_ACTV1InnerCarry(z_L=z_L.detach())
        output = self.lm_head(z_L)[:, self.puzzle_emb_len:]
        q_logits = self.q_head(z_L[:, 0]).to(torch.float32)
        return new_carry, output, (q_logits[..., 0], q_logits[..., 1])


class TinyRecursiveReasoningModel_ACTV1_Skip(TinyRecursiveReasoningModel_ACTV1):
    """ACT wrapper; forward and initial_carry are inherited unchanged."""

    def __init__(self, config_dict: dict):
        # Do not call the parent __init__: it would build a second inner network.
        nn.Module.__init__(self)
        self.config = TinyRecursiveReasoningModel_ACTV1SkipConfig(**config_dict)
        self.inner = TinyRecursiveReasoningModel_ACTV1_SkipInner(self.config)
