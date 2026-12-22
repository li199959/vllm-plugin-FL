# SPDX-License-Identifier: Apache-2.0
"""Use vLLM's out-of-tree layer registry without changing the built-in classes."""

from __future__ import annotations

from vllm.model_executor.custom_op import op_registry_oot
from vllm.model_executor.layers.activation import SiluAndMul
from vllm.model_executor.layers.layernorm import RMSNorm


class PPURMSNorm(RMSNorm):
    """The FL dispatcher selects forward_native once at registration."""


class PPUSiluAndMul(SiluAndMul):
    """The FL dispatcher selects forward_cuda once at registration."""


def register_layers(norm, silu, *, use_gems):
    pairs = [(RMSNorm, PPURMSNorm), (SiluAndMul, PPUSiluAndMul)]
    for base, impl in pairs:
        existing = op_registry_oot.get(base.__name__)
        if existing is not None and existing is not impl:
            raise RuntimeError(f"An out-of-tree layer already owns {base.__name__}")

    PPURMSNorm.forward_native = norm
    PPUSiluAndMul.forward_cuda = silu
    for base, impl in pairs:
        if base.__name__ not in op_registry_oot:
            base.register_oot(impl)
            # Keep the compilation switch (e.g. rms_norm) of the in-tree op.
            impl.name = base.name
