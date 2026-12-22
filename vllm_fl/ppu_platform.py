# Copyright (c) 2026 BAAI. All rights reserved.

"""Self-contained FL platform adapter for T-Head PPU accelerators.

Resolves operator dispatch once before CUDA Graph capture so manager locks,
policy lookups, and logging stay outside Dynamo and graph replay.
"""

from __future__ import annotations

import os

import torch

from vllm_fl.dispatch.backends.vendor.thead.ppu import register_out_of_tree
from vllm_fl.dispatch.backends.vendor.thead.ppu.platform import PPUPlatform

_installed = False


class PPUPlatformFL(PPUPlatform):
    """T-Head PPU platform preserving CUDA dispatch key, graphs, and PCCL."""

    vendor_name = "thead"


def rms_norm(layer, x, residual=None):
    from vllm import ir

    if residual is None:
        return ir.ops.rms_norm(
            x,
            layer.weight.data if layer.pass_weight else None,
            layer.variance_epsilon,
            layer.variance_size_override,
        )
    return ir.ops.fused_add_rms_norm.maybe_inplace(
        x,
        residual,
        layer.weight.data if layer.pass_weight_add else None,
        layer.variance_epsilon,
        layer.variance_size_override,
    )


def silu_and_mul(layer, x):
    out = torch.empty((*x.shape[:-1], x.shape[-1] // 2), dtype=x.dtype, device=x.device)
    layer.op(out, x)
    return out


def register_ops(registry) -> None:
    from .dispatch import BackendImplKind, OpImpl

    for fn in (rms_norm, silu_and_mul):
        registry.register_impl(
            OpImpl(
                op_name=fn.__name__,
                impl_id="vendor.thead.ppu",
                vendor="thead",
                kind=BackendImplKind.VENDOR,
                fn=fn,
                priority=200,
            )
        )


def install() -> None:
    global _installed
    if _installed:
        return

    from vllm.platforms import current_platform

    if not isinstance(current_platform, PPUPlatformFL):
        raise RuntimeError("The PPU platform adapter requires VLLM_PLUGINS=fl")

    register_out_of_tree()

    use_gems = os.getenv("USE_FLAGGEMS") == "1"
    if use_gems:
        from vllm_fl.dispatch.backends.vendor.thead.ppu.gems.gems import hook_worker
        from vllm_fl.dispatch.backends.vendor.thead.ppu.gems.patches import (
            register_diffkv_backend,
        )

        register_diffkv_backend()
        hook_worker()

    from .dispatch import get_default_manager, get_logger
    from vllm_fl.dispatch.backends.vendor.thead.ppu.gems.layers import register_layers

    mgr = get_default_manager()
    expected_impl = "default.flagos" if use_gems else "vendor.thead.ppu"

    resolved = {}
    for op in ("rms_norm", "silu_and_mul"):
        fn = mgr.resolve(op)
        selected = mgr.get_selected_impl_id(op)
        if selected != expected_impl:
            raise RuntimeError(
                f"Unexpected FL backend for {op}: got {selected!r}, "
                f"expected {expected_impl!r}"
            )
        resolved[op] = fn

    register_layers(resolved["rms_norm"], resolved["silu_and_mul"], use_gems=use_gems)

    _installed = True
    get_logger(__name__).info(
        "FL_PPU_READY pid=%s rms_norm+silu_and_mul=%s", os.getpid(), expected_impl
    )
