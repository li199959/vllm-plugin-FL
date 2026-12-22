# SPDX-License-Identifier: Apache-2.0
"""PPU-specific MoE activations, called only by the FL expert implementations."""

from __future__ import annotations

import os

from vllm.model_executor.layers.fused_moe.activation import (
    MoEActivation,
    apply_moe_activation as upstream_activation,
)
from vllm.model_executor.layers.fused_moe.utils import (
    swiglu_limit_func as upstream_limit,
)


def swiglu_limit_func(output, input, swiglu_limit):
    if (
        os.getenv("USE_FLAGGEMS") == "1"
        and os.getenv("FL_PPU_HY4") == "1"
        and swiglu_limit > 0
    ):
        from vllm_fl.dispatch.backends.vendor.thead.ppu.gems.ppu_ops import silu_out

        return silu_out(output, input, swiglu_limit)
    return upstream_limit(output, input, swiglu_limit)


def apply_moe_activation(
    activation,
    output,
    input,
    *,
    activation_config=None,
    topk_ids=None,
    expert_map=None,
    valid_token_counts=None,
):
    if (
        os.getenv("USE_FLAGGEMS") == "1"
        and activation == MoEActivation.SILU
        and valid_token_counts is None
        and input.ndim == output.ndim == 2
        and input.shape == (output.shape[0], 2 * output.shape[1])
    ):
        limit = getattr(activation_config, "clamp_limit", None)
        if limit is None and os.getenv("FL_PPU_SWIGLU") == "1":
            from vllm_fl.dispatch.backends.vendor.thead.ppu.gems.ppu_ops import silu_out

            silu_out(output, input)
            return output
        if limit is not None and (topk_ids is None or expert_map is None):
            swiglu_limit_func(output, input, limit)
            return output
    return upstream_activation(
        activation,
        output,
        input,
        activation_config=activation_config,
        topk_ids=topk_ids,
        expert_map=expert_map,
        valid_token_counts=valid_token_counts,
    )


class PPUActivationMixin:
    def activation(self, activation, output, input, **kwargs):
        apply_moe_activation(
            activation,
            output,
            input,
            activation_config=self.activation_config,
            **kwargs,
        )
