"""Looped transformer with TRM-style single-threshold ACT halting (`q_halt_logits > 0`).

Subclasses `transformers_baseline_skip` (which in turn subclasses the frozen
`transformers_baseline` module; neither upstream file is modified).

Sole behavioral change relative to `transformers_baseline` (`LT-g7`) and
`transformers_baseline_skip`:
  When `no_ACT_continue=True` (default) and adaptive halting is active
  (`halt_max_steps > 1` with `act_enabled=True` in training, or `act_inference=True`
  in evaluation), early halting triggers on `q_halt_logits > 0` (the rule used by
  `trm.py` and `trm_singlez.py` when `no_ACT_continue=True`) instead of
  `q_halt_logits > q_continue_logits`.

Exploration (`halt_exploration_prob`), evaluation horizon (`act_inference=False` runs
all `halt_max_steps` steps), parameter count, `state_dict` keys/shapes, and
`halt_max_steps=1` forward/backward behavior remain bitwise identical to
`transformers_baseline` (when `loop_input_injection_skip_period=0`).

Arch target: `recursive_reasoning.transformers_baseline_q0@Model_ACTV2`.
"""
from typing import Dict, Tuple

import torch
from torch import nn

from models.recursive_reasoning.transformers_baseline import Model_ACTV2Carry
from models.recursive_reasoning.transformers_baseline_skip import (
    Model_ACTV2Config as _SkipConfig,
    Model_ACTV2_Inner as _SkipInner,
    Model_ACTV2 as _SkipModel,
)


class Model_ACTV2Config(_SkipConfig):
    no_ACT_continue: bool = True


class Model_ACTV2_Inner(_SkipInner):
    """Inherits `_SkipInner` unchanged (identical weights, RNG draws, and state_dict)."""


class Model_ACTV2(_SkipModel):
    """ACT wrapper replacing `q_halt > q_continue` with `q_halt > 0` when `no_ACT_continue=True`."""

    def __init__(self, config_dict: dict):
        # Bypass parent __init__ so inner module is allocated and initialized once.
        nn.Module.__init__(self)
        self.config = Model_ACTV2Config(**config_dict)
        self.inner = Model_ACTV2_Inner(self.config)

    def forward(
        self,
        carry: Model_ACTV2Carry,
        batch: Dict[str, torch.Tensor],
        compute_target_q: bool = False,
    ) -> Tuple[Model_ACTV2Carry, Dict[str, torch.Tensor]]:
        # Update data and carry (resetting halted sequences)
        new_inner_carry = self.inner.reset_carry(carry.halted, carry.inner_carry)

        new_steps = torch.where(carry.halted, 0, carry.steps)

        new_current_data = {
            k: torch.where(carry.halted.view((-1,) + (1,) * (batch[k].ndim - 1)), batch[k], v)
            for k, v in carry.current_data.items()
        }

        # Forward inner model
        new_inner_carry, logits, (q_halt_logits, q_continue_logits) = self.inner(
            new_inner_carry, new_current_data
        )

        outputs = {
            "logits": logits,
            "q_halt_logits": q_halt_logits,
            "q_continue_logits": q_continue_logits,
        }

        with torch.no_grad():
            # Advance step counter
            new_steps = new_steps + 1
            is_last_step = new_steps >= self.config.halt_max_steps

            halted = is_last_step

            # Adaptive halting check
            use_adaptive = (self.config.halt_max_steps > 1) and (
                (self.training and self.config.act_enabled)
                or (not self.training and self.config.act_inference)
            )

            if use_adaptive:
                if self.config.no_ACT_continue:
                    q_halt_signal = q_halt_logits > 0
                else:
                    q_halt_signal = q_halt_logits > q_continue_logits
                halted = halted | q_halt_signal

                if not self.training:
                    outputs["actual_steps"] = new_steps.float()

                # Exploration (training only, identical to transformers_baseline and trm)
                if self.training:
                    min_halt_steps = (
                        torch.rand_like(q_halt_logits) < self.config.halt_exploration_prob
                    ) * torch.randint_like(new_steps, low=2, high=self.config.halt_max_steps + 1)
                    halted = halted & (new_steps >= min_halt_steps)

                # Bootstrapped Q-continue target (only when ACT continue is active)
                if self.training and compute_target_q and not self.config.no_ACT_continue:
                    next_q_halt_logits, next_q_continue_logits = self.inner(
                        new_inner_carry, new_current_data
                    )[-1]

                    outputs["target_q_continue"] = torch.sigmoid(
                        torch.where(
                            is_last_step,
                            next_q_halt_logits,
                            torch.maximum(next_q_halt_logits, next_q_continue_logits),
                        )
                    )

        return Model_ACTV2Carry(
            new_inner_carry, new_steps, halted, new_current_data
        ), outputs
