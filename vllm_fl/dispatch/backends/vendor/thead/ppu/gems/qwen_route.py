# Copyright (c) 2026 BAAI. All rights reserved.

"""Qwen3.8-Flash-Next 512-expert Top-10 softmax router for PPU inference."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from .ppu_index import _no_launch_hooks, direct_launch

_C_QWEN_TOP10: dict = {}


@triton.jit(do_not_specialize=["rows"])
def _qwen_top10(x, w, ids, src, pad, rows, PAD: tl.constexpr, NORM: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, 512)
    logits = tl.load(x + row * 512 + cols).to(tl.float32)
    valid = True
    if PAD:
        valid = tl.load(pad + row) == 0
    # Native padding suppresses expert IDs but retains the selected weights.
    # The index in the low bits makes the lowest ID win equal-score ties.
    z = tl.exp(logits - tl.max(logits, 0))
    den = tl.sum(z, 0)
    probs = z / den
    key = (probs.to(tl.int32, bitcast=True).to(tl.int64) << 10) + 512 - cols
    picks = tl.arange(0, 16)
    best = tl.full((16,), 0, tl.int64)
    for j in tl.static_range(10):
        value = tl.max(key, 0)
        best = tl.where(picks == j, value, best)
        key = tl.where(key == value, -1, key)
    vals = (best >> 10).to(tl.int32).to(tl.float32, bitcast=True)
    if NORM:
        vals = vals / tl.maximum(tl.sum(vals, 0), 1.0e-30)
    dst = row * 10 + picks
    expert = (512 - (best & 1023)).to(tl.int32)
    tl.store(ids + dst, tl.where(valid, expert, -1), picks < 10)
    tl.store(w + dst, vals, picks < 10)
    tl.store(src + dst, picks * rows + row, picks < 10)


def install() -> None:
    from vllm import _custom_ops as ops

    if getattr(ops, "_fl_ppu_qwen_route_installed", False):
        return

    native = ops.topk_softmax

    def select(
        topk_weights,
        topk_ids,
        token_expert_indices,
        gating_output,
        renormalize=False,
        e_score_correction_bias=None,
        is_padding=None,
    ):
        x = gating_output
        w, ids, src = topk_weights, topk_ids, token_expert_indices
        n = x.shape[0]
        if (
            e_score_correction_bias is None
            and x.is_cuda
            and x.shape == (n, 512)
            and 0 < n <= 8192
            and x.dtype in (torch.bfloat16, torch.float32)
            and x.is_contiguous()
            and w.dtype == torch.float32
            and ids.dtype == src.dtype == torch.int32
            and w.device == ids.device == src.device == x.device
            and w.shape == ids.shape == src.shape == (n, 10)
            and w.is_contiguous()
            and ids.is_contiguous()
            and src.is_contiguous()
            and (
                is_padding is None
                or (
                    is_padding.device == x.device
                    and is_padding.numel() == n
                    and is_padding.is_contiguous()
                    and is_padding.dtype in (torch.bool, torch.int32, torch.uint8)
                )
            )
        ):
            has_pad = is_padding is not None
            dev_idx = x.device.index
            pad_dtype = is_padding.dtype if has_pad else None
            key = (dev_idx, x.dtype, pad_dtype, bool(renormalize))
            ptr_or = x.data_ptr() | w.data_ptr() | ids.data_ptr() | src.data_ptr()
            if has_pad:
                ptr_or |= is_padding.data_ptr()
            aligned = (ptr_or & 15) == 0
            entry = _C_QWEN_TOP10.get(key)
            if entry is not None and aligned:
                direct_launch(
                    _C_QWEN_TOP10,
                    key,
                    _qwen_top10,
                    n,
                    1,
                    1,
                    dev_idx,
                    True,
                    x,
                    w,
                    ids,
                    src,
                    is_padding,
                    n,
                    has_pad,
                    bool(renormalize),
                )
            else:
                ck = _qwen_top10[(n,)](
                    x,
                    w,
                    ids,
                    src,
                    is_padding,
                    n,
                    has_pad,
                    bool(renormalize),
                    num_warps=1,
                )
                if (
                    aligned
                    and hasattr(ck, "run")
                    and hasattr(ck.run, "launch")
                    and getattr(ck.run, "global_scratch_size", 1) == 0
                    and getattr(ck.run, "profile_scratch_size", 1) == 0
                    and _no_launch_hooks()
                ):
                    _C_QWEN_TOP10[key] = (
                        ck.run.launch,
                        ck.function,
                        ck.run.launch_cooperative_grid,
                        ck.run.launch_pdl,
                        ck.packed_metadata,
                    )
            return
        return native(w, ids, src, x, renormalize, e_score_correction_bias, is_padding)

    ops.topk_softmax = select
    ops._fl_ppu_qwen_route_installed = True
