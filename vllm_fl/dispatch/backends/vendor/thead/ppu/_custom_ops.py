# Copyright (c) 2026 BAAI. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Python wrappers for compiled PPU native extensions."""

from __future__ import annotations

import importlib
import logging

import torch

logger = logging.getLogger(__name__)

_ext_state: dict[str, bool | None] = {"_C": None, "_moe_C": None}


def _ext_loaded(name: str) -> bool:
    """Whether the named compiled extension imported, cached per process."""
    loaded = _ext_state[name]
    if loaded is None:
        try:
            importlib.import_module(f"vllm_fl.dispatch.backends.vendor.thead.ppu.{name}")
            loaded = True
        except (ImportError, OSError) as exc:
            logger.info("vllm_fl.dispatch.backends.vendor.thead.ppu.%s unavailable (%s)", name, exc)
            loaded = False
        _ext_state[name] = loaded
    return bool(loaded)


def is_available() -> bool:
    """Whether any compiled PPU extension is loaded or loadable."""
    return _ext_loaded("_C") or _ext_loaded("_moe_C")


def _require(name: str, op: str) -> None:
    if not _ext_loaded(name):
        raise RuntimeError(
            f"torch.ops._ppu{name}.{op} is unavailable: vllm_fl.dispatch.backends.vendor.thead.ppu.{name} "
            "is not installed in this environment."
        )


def ep_scatter_2_cuda(
    recv_x: torch.Tensor,
    recv_x_scale: torch.Tensor | None,
    recv_topk_ids: torch.Tensor,
    expert_start_loc: torch.Tensor,
    output_tensor: torch.Tensor,
    output_index: torch.Tensor,
    output_tensor_scale: torch.Tensor | None,
    with_scale: bool,
) -> None:
    """Scatter EP-received tokens into expert-contiguous layout."""
    _require("_moe_C", "ep_scatter_2_cuda")
    torch.ops._ppu_moe_C.ep_scatter_2_cuda(
        recv_x,
        recv_x_scale,
        recv_topk_ids,
        expert_start_loc,
        output_tensor,
        output_index,
        output_tensor_scale,
        with_scale,
    )


def top_k_per_row_prefill_bf16(
    logits: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    indices: torch.Tensor,
    num_rows: int,
    stride0: int,
    stride1: int,
    top_k: int,
) -> None:
    """BF16 top-k prefill sampler kernel."""
    _require("_C", "top_k_per_row_prefill_bf16")
    torch.ops._ppu_C.top_k_per_row_prefill_bf16(
        logits, row_starts, row_ends, indices, num_rows, stride0, stride1, top_k
    )
