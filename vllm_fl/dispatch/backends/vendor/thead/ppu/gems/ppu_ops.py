# Copyright (c) 2026 BAAI. All rights reserved.

"""Opt-in, inference-only PPU Triton kernels for the PPU build of vLLM."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_C_VOCAB: dict = {}
_C_ROPE: dict = {}
_C_ROUTE: dict = {}
_C_SWIGLU: dict = {}


@triton.jit(do_not_specialize=["start", "end", "padding", "added", "stop"])
def _fl_vocab_kernel(
    ids,
    weight,
    dst,
    start,
    end,
    padding,
    added,
    stop,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    token = tl.load(ids + row).to(tl.int64)
    base = (token >= start) & (token < end)
    extra = (token >= added) & (token < stop)
    offset = tl.where(base, token - start, token - added + end - start + padding)
    mask = col < WIDTH
    val = tl.load(weight + offset * WIDTH + col, mask & (base | extra), 0.0)
    tl.store(dst + row * WIDTH + col, val, mask)


def vocab(ids, weight, start, end, padding, added, stop):
    width = weight.shape[1]
    n = ids.numel()
    out = weight.new_empty((n, width))
    if n:
        from .ppu_index import direct_launch

        dev_idx = weight.device.index
        direct_launch(
            _C_VOCAB,
            (dev_idx, ids.dtype, weight.dtype, width),
            _fl_vocab_kernel,
            n,
            (width + 511) // 512,
            1,
            dev_idx,
            ((ids.data_ptr() | weight.data_ptr() | out.data_ptr()) & 15) == 0,
            ids,
            weight,
            out,
            start,
            end,
            padding,
            added,
            stop,
            width,
            512,
        )
    return out


@triton.jit
def _fl_rope_kernel(
    pos,
    q,
    k,
    table,
    SQ: tl.constexpr,
    SK: tl.constexpr,
    NQ: tl.constexpr,
    NK: tl.constexpr,
    D: tl.constexpr,
    HALF: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    loc = tl.load(pos + row)
    i = tl.arange(0, BLOCK)
    h = i // HALF
    d = i % HALF
    cs = table + loc * (2 * HALF) + d
    c = tl.load(cs).to(tl.float32)
    s = tl.load(cs + HALF).to(tl.float32)
    p = tl.where(
        h < NQ,
        q + row * SQ + h * D + d,
        k + row * SK + (h - NQ) * D + d,
    )
    mask = h < NQ + NK
    a = tl.load(p, mask, 0.0).to(tl.float32)
    b = tl.load(p + HALF, mask, 0.0).to(tl.float32)
    tl.store(p, a * c - b * s, mask)
    tl.store(p + HALF, b * c + a * s, mask)


def rope(pos, q, k, dim, table):
    rows = q.shape[0]
    if rows:
        from .ppu_index import direct_launch

        nq, nk = q.shape[1] // dim, k.shape[1] // dim
        half = table.shape[1] // 2
        sq, sk = q.stride(0), k.stride(0)
        blk = triton.next_power_of_2((nq + nk) * half)
        dev_idx = q.device.index
        direct_launch(
            _C_ROPE,
            (dev_idx, pos.dtype, q.dtype, sq, sk, nq, nk, dim, half, blk),
            _fl_rope_kernel,
            rows,
            1,
            1,
            dev_idx,
            ((pos.data_ptr() | q.data_ptr() | k.data_ptr() | table.data_ptr()) & 15)
            == 0,
            pos,
            q,
            k,
            table,
            sq,
            sk,
            nq,
            nk,
            dim,
            half,
            blk,
        )


@triton.jit(do_not_specialize=["scale"])
def _fl_route_kernel(
    scores,
    bias,
    padding,
    weights,
    indices,
    scale,
    MASKED: tl.constexpr,
    K: tl.constexpr,
    N: tl.constexpr,
):
    row = tl.program_id(0)
    ids = tl.arange(0, N)
    logits = tl.load(scores + row * N + ids).to(tl.float32)
    probs = tl.sigmoid(logits)
    probs = tl.where(probs == probs, probs, 0.0)
    corrected = probs + tl.load(bias + ids).to(tl.float32)
    corrected = tl.where(corrected == corrected, corrected, -3.4e38)
    valid = True
    if MASKED:
        valid = tl.load(padding + row) == 0
    total = 0.0
    out = tl.full((K,), 0.0, tl.float32)
    for j in tl.static_range(K):
        max_val = tl.max(corrected, 0)
        idx = tl.min(tl.where(corrected == max_val, ids, N), 0)
        prob = tl.sum(tl.where(ids == idx, probs, 0.0), 0)
        out = tl.where(tl.arange(0, K) == j, prob, out)
        tl.store(indices + row * K + j, tl.where(valid, idx, -1))
        total += prob
        corrected = tl.where(ids == idx, -float("inf"), corrected)
    tl.store(
        weights + row * K + tl.arange(0, K),
        tl.where(valid & (total > 0), out * (scale / tl.maximum(total, 1.0e-30)), 0.0),
    )


@torch.compiler.disable
def route(scores, bias, scale, padding=None):
    shape = (scores.shape[0], 8)
    weights = scores.new_empty(shape, dtype=torch.float32)
    indices = scores.new_empty(shape, dtype=torch.int32)
    if shape[0]:
        from .ppu_index import direct_launch_cfg

        dev_idx = scores.device.index
        masked = padding is not None
        ptr_or = (
            scores.data_ptr()
            | bias.data_ptr()
            | weights.data_ptr()
            | indices.data_ptr()
        )
        if masked:
            ptr_or |= padding.data_ptr()
        direct_launch_cfg(
            _C_ROUTE,
            (
                dev_idx,
                scores.dtype,
                bias.dtype,
                masked,
                padding.dtype if masked else None,
            ),
            _fl_route_kernel,
            shape[0],
            1,
            1,
            dev_idx,
            (ptr_or & 15) == 0,
            1,
            3,
            scores,
            bias,
            padding,
            weights,
            indices,
            float(scale),
            masked,
            8,
            256,
        )
    return weights, indices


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


def install(route_only: bool = False) -> None:
    from vllm import _custom_ops as ops

    if not route_only and not getattr(ops, "_fl_ppu_ppu_ops_installed", False):
        old_vocab = ops.vocab_parallel_embedding
        old_rope = ops.rotary_embedding

        def embedding(
            input_ids,
            weight,
            org_vocab_start_index,
            org_vocab_end_index,
            num_org_vocab_padding,
            added_vocab_start_index,
            added_vocab_end_index,
        ):
            args = (
                input_ids,
                weight,
                org_vocab_start_index,
                org_vocab_end_index,
                num_org_vocab_padding,
                added_vocab_start_index,
                added_vocab_end_index,
            )
            if (
                weight.is_contiguous()
                and weight.ndim == 2
                and input_ids.ndim == 1
                and input_ids.is_contiguous()
                and weight.dtype == torch.bfloat16
            ):
                return vocab(*args)
            return old_vocab(*args)

        def rotary(
            positions,
            query,
            key,
            head_size,
            cos_sin_cache,
            is_neox,
            rope_dim_offset=0,
            inverse=False,
        ):
            if (
                is_neox
                and not rope_dim_offset
                and not inverse
                and key is not None
                and query.ndim == key.ndim == 2
                and head_size == 192
                and query.shape[1] % head_size == key.shape[1] % head_size == 0
                and query.stride(1) == key.stride(1) == 1
                and query.shape[0] == key.shape[0] == positions.numel()
                and cos_sin_cache.ndim == 2
                and cos_sin_cache.shape[1] == 64
                and query.dtype == key.dtype == torch.bfloat16
                and positions.is_contiguous()
                and cos_sin_cache.is_contiguous()
            ):
                return rope(positions, query, key, head_size, cos_sin_cache)
            return old_rope(
                positions,
                query,
                key,
                head_size,
                cos_sin_cache,
                is_neox,
                rope_dim_offset,
                inverse,
            )

        ops.vocab_parallel_embedding = embedding
        ops.rotary_embedding = rotary
        ops._fl_ppu_ppu_ops_installed = True

    if not getattr(ops, "_fl_ppu_ppu_route_installed", False):
        old_route = ops.grouped_topk

        def grouped(
            scores,
            num_expert_group,
            topk_group,
            topk,
            renormalize,
            routed_scaling_factor,
            bias,
            scoring_func=0,
            is_padding=None,
        ):
            if (
                num_expert_group == topk_group == scoring_func == 1
                and topk == 8
                and renormalize
                and scores.ndim == 2
                and scores.shape[1] == 256
                and scores.is_contiguous()
                and bias is not None
                and bias.is_contiguous()
                and bias.numel() == 256
                and (
                    is_padding is None
                    or (
                        is_padding.is_contiguous()
                        and is_padding.numel() == scores.shape[0]
                    )
                )
            ):
                return route(scores, bias, routed_scaling_factor, is_padding)
            return old_route(
                scores,
                num_expert_group,
                topk_group,
                topk,
                renormalize,
                routed_scaling_factor,
                bias,
                scoring_func,
                is_padding,
            )

        ops.grouped_topk = grouped
        ops._fl_ppu_ppu_route_installed = True
