# Copyright (c) 2026 BAAI. All rights reserved.

"""Opt-in, inference-only PPU Triton kernels for the PPU build of vLLM."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_C_SWIGLU: dict = {}


@triton.jit
def _fl_swiglu_kernel(
    src, dst, WIDTH: tl.constexpr, BLOCK: tl.constexpr, LIMIT: tl.constexpr
):
    row = tl.program_id(0)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    p = src + row * (2 * WIDTH) + col
    x = tl.load(p, col < WIDTH, 0.0).to(tl.float32)
    y = tl.load(p + WIDTH, col < WIDTH, 0.0).to(tl.float32)
    if LIMIT > 0:
        x = tl.minimum(x, LIMIT)
        y = tl.maximum(tl.minimum(y, LIMIT), -LIMIT)
    tl.store(dst + row * WIDTH + col, (x * tl.sigmoid(x)) * y, col < WIDTH)


def silu_out(output, input, limit: float = 0.0):
    if (
        input.is_contiguous()
        and output.is_contiguous()
        and input.dtype == output.dtype == torch.bfloat16
        and input.ndim == 2
        and input.shape[-1] == 2 * output.shape[-1]
        and input.numel() == 2 * output.numel()
    ):
        width = output.shape[-1]
        if output.numel():
            from .ppu_index import direct_launch

            dev_idx = input.device.index
            direct_launch(
                _C_SWIGLU,
                (dev_idx, width, limit),
                _fl_swiglu_kernel,
                input.shape[0],
                (width + 1023) // 1024,
                1,
                dev_idx,
                ((input.data_ptr() | output.data_ptr()) & 15) == 0,
                input,
                output,
                width,
                1024,
                limit,
            )
        return
    if limit > 0:
        return torch.ops._C.silu_and_mul_with_clamp(output, input, limit, 1.0, 0.0)
    torch.ops._C.silu_and_mul(output, input)
