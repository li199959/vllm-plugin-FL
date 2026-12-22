# Copyright (c) 2026 BAAI. All rights reserved.

"""Narrow Triton replacements for the BF16 MLA and INT8 DSA paths of Hy4."""

from __future__ import annotations

import os

import triton
import triton.language as tl


@triton.jit
def _fl_concat_q_kernel(
    a, b, out, a0, a1, b0, b1, o0, o1, A: tl.constexpr, B: tl.constexpr
):
    row = tl.program_id(0)
    head = tl.program_id(1)
    u = tl.arange(0, A)
    v = tl.arange(0, B)
    p = out + row * o0 + head * o1
    tl.store(p + u, tl.load(a + row * a0 + head * a1 + u))
    tl.store(p + A + v, tl.load(b + row * b0 + head * b1 + v))


def install() -> None:
    from flaggems_vllm.ops.concat_and_cache_mla import concat_and_cache_mla
    from flaggems_vllm.ops.cp_gather_indexer_k_quant_cache import (
        cp_gather_indexer_k_quant_cache,
    )
    from flaggems_vllm.ops.rotary_embedding import apply_rotary_pos_emb

    from vllm import _custom_ops as ops

    if not getattr(ops, "_fl_ppu_hy4_concat_installed", False):
        concat = ops.concat_mla_q

        def concat_q(ql_nope, q_pe, q_out):
            a, b, c = ql_nope, q_pe, q_out
            if (
                a.ndim == b.ndim == c.ndim == 3
                and a.shape[:2] == b.shape[:2] == c.shape[:2]
                and (a.shape[-1], b.shape[-1], c.shape[-1]) == (512, 64, 576)
                and a.stride(-1) == b.stride(-1) == c.stride(-1) == 1
            ):
                if a.numel():
                    _fl_concat_q_kernel[a.shape[:2]](
                        a,
                        b,
                        c,
                        *a.stride()[:2],
                        *b.stride()[:2],
                        *c.stride()[:2],
                        512,
                        64,
                    )
                return
            return concat(a, b, c)

        ops.concat_mla_q = concat_q
        ops._fl_ppu_hy4_concat_installed = True

    if os.getenv("FL_HY_CACHE") == "1" and not getattr(
        ops, "_fl_ppu_hy4_cache_installed", False
    ):
        cache = ops.concat_and_cache_mla
        gather = ops.cp_gather_indexer_k_quant_cache

        def write_cache(
            kv_c, k_pe, kv_cache, slot_mapping, kv_cache_dtype, scale, skip_scale=False
        ):
            args = (kv_c, k_pe, kv_cache, slot_mapping, kv_cache_dtype, scale)
            if (
                kv_cache_dtype == "auto"
                and kv_cache.ndim == 3
                and kv_cache.shape[-1] == 576
                and kv_c.shape[-1] == 512
                and k_pe.shape[-1] == 64
                and slot_mapping.numel()
                and k_pe.numel() == kv_c.shape[0] * 64
                and kv_c.ndim == 2
                and kv_cache.stride(-1) == 1
            ):
                return concat_and_cache_mla(kv_c, k_pe.view(-1, 64), *args[2:])
            return cache(*args, skip_scale)

        def gather_cache(kv_cache, dst_k, dst_scale, block_table, cu_seq_lens):
            args = (kv_cache, dst_k, dst_scale, block_table, cu_seq_lens)
            if (
                kv_cache.ndim == 3
                and kv_cache.shape[-1] == 132
                and dst_k.ndim == dst_scale.ndim == 2
                and dst_k.shape[1] == 128
                and dst_scale.shape[1] == 4
                and dst_k.numel()
                and dst_k.element_size() == dst_scale.element_size() == 1
                and dst_scale.is_contiguous()
                and dst_k.is_contiguous()
                and kv_cache.is_contiguous()
            ):
                return cp_gather_indexer_k_quant_cache(*args)
            return gather(*args)

        ops.concat_and_cache_mla = write_cache
        ops.cp_gather_indexer_k_quant_cache = gather_cache
        ops._fl_ppu_hy4_cache_installed = True

    if os.getenv("FL_HY_ROPE") == "1" and not getattr(
        ops, "_fl_ppu_hy4_rope_installed", False
    ):
        rotary = ops.rotary_embedding

        def rot(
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
                key is not None
                and not inverse
                and not rope_dim_offset
                and head_size == 64
                and cos_sin_cache.shape[-1] == 64
                and query.stride(-1) == key.stride(-1) == 1
                and positions.ndim == 1
                and query.numel()
                and query.shape[0] == positions.numel() == key.shape[0]
            ):
                n = positions.numel()
                apply_rotary_pos_emb(
                    query.view(n, -1, 64),
                    key.view(n, -1, 64),
                    cos_sin_cache[:, :32],
                    cos_sin_cache[:, 32:],
                    positions,
                    rotary_interleaved=not is_neox,
                    inplace=True,
                )
                return
            return rotary(
                positions,
                query,
                key,
                head_size,
                cos_sin_cache,
                is_neox,
                rope_dim_offset,
                inverse,
            )

        ops.rotary_embedding = rot
        ops._fl_ppu_hy4_rope_installed = True
