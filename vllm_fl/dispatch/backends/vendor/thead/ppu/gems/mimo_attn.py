# Copyright (c) 2026 BAAI. All rights reserved.

"""Fast Triton DiffKV attention kernels for MiMo (head_dim_qk=192, head_dim_v=128) on PPU."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from .ppu_index import direct_launch_cfg

_RCP_LN2 = 1.4426950408889634
_SEGM_BUF = {}
_C_DECODE = {}
_C_REDUCE = {}
_C_SWA_DEC = {}
_C_SWA_MIX = {}


def _get_segm_buffers(device, num_q_heads, nseg, min_seqs):
    dev = torch.device(device)
    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    dev = torch.device("cuda", dev_idx)
    key = (dev_idx, num_q_heads, nseg)
    buf = _SEGM_BUF.get(key)
    if buf is None or buf[0].shape[0] < min_seqs:
        cap = max(128, min_seqs)
        seg_out = torch.empty((cap, num_q_heads, nseg, 128), dtype=torch.float32, device=dev)
        seg_max = torch.empty((cap, num_q_heads, nseg), dtype=torch.float32, device=dev)
        seg_exp = torch.empty((cap, num_q_heads, nseg), dtype=torch.float32, device=dev)
        buf = (seg_out, seg_max, seg_exp)
        _SEGM_BUF[key] = buf
    return buf


def preallocate_segm_buffers(device, num_q_heads, nseg, min_seqs):
    """Pre-allocate split-KV scratch outside CUDA Graph capture."""
    if not torch.cuda.is_current_stream_capturing():
        _get_segm_buffers(device, num_q_heads, nseg, min_seqs)


def count_leading_decodes(query_start_loc_cpu, num_reqs):
    """Count leading q_len==1 requests on CPU with zero GPU synchronization."""
    if query_start_loc_cpu is None or num_reqs <= 0:
        return 0
    vals = query_start_loc_cpu[:num_reqs + 1].tolist()
    if not vals or vals[0] != 0:
        return 0
    n_dec = 0
    for i in range(num_reqs):
        if vals[i + 1] - vals[i] == 1:
            n_dec += 1
        else:
            break
    return n_dec


@triton.jit
def _fl_diffkv_prefill_kernel(
    out_ptr, q_ptr, kv_cache_ptr,
    block_tables_ptr, seq_lens_ptr, cu_seqlens_q_ptr,
    qk_scale, num_seqs, q_tok_offset,
    bt_stride: tl.int64, q_stride_0: tl.int64, q_stride_1: tl.int64,
    o_stride_0: tl.int64, o_stride_1: tl.int64,
    sk0: tl.int64, sk1: tl.constexpr, sk2: tl.constexpr,
    G: tl.constexpr, BLOCK_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_Q: tl.constexpr, TILE_SIZE: tl.constexpr,
):
    tl.assume(sk0 % 64 == 0)
    q_block_global = tl.program_id(0)
    kv_head = tl.program_id(1)

    left: tl.int32 = 0
    right = num_seqs
    while left < right:
        mid = (left + right) // 2
        val = tl.load(cu_seqlens_q_ptr + mid) - q_tok_offset
        if val // BLOCK_Q + mid <= q_block_global:
            left = mid + 1
        else:
            right = mid
    seq_idx = left - 1

    cur_start = tl.load(cu_seqlens_q_ptr + seq_idx) - q_tok_offset
    cur_stop = tl.load(cu_seqlens_q_ptr + seq_idx + 1) - q_tok_offset
    cur_q_len = cur_stop - cur_start
    q_block_local = q_block_global - (cur_start // BLOCK_Q + seq_idx)
    q_start_tok = q_block_local * BLOCK_Q
    if q_start_tok >= cur_q_len:
        return

    seq_len = tl.load(seq_lens_ptr + seq_idx)
    context_len = seq_len - cur_q_len

    offs_m = tl.arange(0, BLOCK_M)
    q_pos = q_start_tok + offs_m // G
    q_head = kv_head * G + offs_m % G
    q_mask = q_pos < cur_q_len

    offs_d0 = tl.max_contiguous(tl.multiple_of(tl.arange(0, 128), 8), 8)
    offs_d64 = tl.max_contiguous(tl.multiple_of(tl.arange(0, 64), 8), 8)
    q_row_ptr = q_ptr + (cur_start + q_pos)[:, None] * q_stride_0 + q_head[:, None] * q_stride_1
    q0 = (tl.load(q_row_ptr + offs_d0[None, :], mask=q_mask[:, None], other=0.0).to(tl.float32) * qk_scale).to(tl.bfloat16)
    q1 = (tl.load(q_row_ptr + 128 + offs_d64[None, :], mask=q_mask[:, None], other=0.0).to(tl.float32) * qk_scale).to(tl.bfloat16)

    m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, 128], dtype=tl.float32)

    bt_base = block_tables_ptr + seq_idx * bt_stride
    kv_head_ptr = kv_cache_ptr + kv_head * sk2

    q_abs_lo = context_len + q_start_tok
    q_abs_hi = tl.minimum(context_len + q_start_tok + BLOCK_Q, seq_len)
    full_tiles = tl.maximum(0, q_abs_lo // TILE_SIZE)
    end_tiles = (tl.maximum(0, q_abs_hi) + TILE_SIZE - 1) // TILE_SIZE
    offs_t = tl.arange(0, TILE_SIZE)

    for j in range(0, full_tiles):
        t_start = j * TILE_SIZE
        blk_id = tl.load(bt_base + t_start // BLOCK_SIZE).to(tl.int64)
        blk_ptr = kv_head_ptr + blk_id * sk0
        row_off = ((t_start % BLOCK_SIZE) + offs_t)[:, None] * sk1

        k0 = tl.load(blk_ptr + (row_off + offs_d0[None, :]), eviction_policy="evict_first")
        k1 = tl.load(blk_ptr + (row_off + (128 + offs_d64[None, :])), eviction_policy="evict_first")
        s = tl.dot(q0, tl.trans(k0))
        s = tl.dot(q1, tl.trans(k1), acc=s)

        m_ij = tl.maximum(m_i, tl.max(s, axis=1))
        p = tl.exp2(s - m_ij[:, None])
        alpha = tl.exp2(m_i - m_ij)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None]
        v = tl.load(blk_ptr + (row_off + (192 + offs_d0[None, :])), eviction_policy="evict_first")
        acc = tl.dot(p.to(tl.bfloat16), v, acc=acc)
        m_i = m_ij

    q_abs_pos = context_len + q_pos
    for j in range(full_tiles, end_tiles):
        t_start = j * TILE_SIZE
        blk_id = tl.load(bt_base + t_start // BLOCK_SIZE).to(tl.int64)
        blk_ptr = kv_head_ptr + blk_id * sk0
        row_off = ((t_start % BLOCK_SIZE) + offs_t)[:, None] * sk1
        seq_off = t_start + offs_t
        t_mask = seq_off < seq_len

        k0 = tl.load(blk_ptr + (row_off + offs_d0[None, :]), mask=t_mask[:, None], other=0.0)
        k1 = tl.load(blk_ptr + (row_off + (128 + offs_d64[None, :])), mask=t_mask[:, None], other=0.0)
        s = tl.dot(q0, tl.trans(k0))
        s = tl.dot(q1, tl.trans(k1), acc=s)

        causal_mask = (seq_off[None, :] <= q_abs_pos[:, None]) & t_mask[None, :]
        s = tl.where(causal_mask, s, float("-inf"))

        m_ij = tl.maximum(m_i, tl.max(s, axis=1))
        m_ij_safe = tl.where(m_ij > float("-inf"), m_ij, 0.0)
        p = tl.where(causal_mask, tl.exp2(s - m_ij_safe[:, None]), 0.0)
        alpha = tl.where(m_i > float("-inf"), tl.exp2(m_i - m_ij_safe), 0.0)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None]
        v = tl.load(blk_ptr + (row_off + (192 + offs_d0[None, :])), mask=t_mask[:, None], other=0.0)
        acc = tl.dot(p.to(tl.bfloat16), v, acc=acc)
        m_i = m_ij

    acc = acc / tl.where(l_i > 0.0, l_i, 1.0)[:, None]
    o_row_ptr = out_ptr + (cur_start + q_pos)[:, None] * o_stride_0 + q_head[:, None] * o_stride_1
    tl.store(o_row_ptr + offs_d0[None, :], acc.to(tl.bfloat16), mask=q_mask[:, None])


@triton.jit(do_not_specialize=["qk_scale", "bt_stride"])
def _fl_diffkv_decode_kernel(
    out_ptr, segm_out_ptr, segm_max_ptr, segm_exp_ptr,
    q_ptr, kv_cache_ptr, block_tables_ptr, seq_lens_ptr, cu_seqlens_q_ptr, qk_scale,
    bt_stride: tl.int64, q_stride_0: tl.int64, q_stride_1: tl.int64,
    o_stride_0: tl.int64, o_stride_1: tl.int64,
    sk0: tl.int64, sk1: tl.constexpr, sk2: tl.constexpr,
    NUM_Q_HEADS: tl.constexpr, G: tl.constexpr, BLOCK_SIZE: tl.constexpr,
    TILE_SIZE: tl.constexpr, NUM_SEGM: tl.constexpr,
):
    tl.assume(sk0 % 64 == 0)
    seq_idx = tl.program_id(0)
    kv_head = tl.program_id(1)
    segm_idx = tl.program_id(2) if NUM_SEGM > 1 else 0

    cur_start = tl.load(cu_seqlens_q_ptr + seq_idx)
    cur_stop = tl.load(cu_seqlens_q_ptr + seq_idx + 1)
    seq_len = tl.load(seq_lens_ptr + seq_idx)
    offs_g = tl.arange(0, G)
    q_head = kv_head * G + offs_g
    has_tok = cur_stop > cur_start
    total_tiles = (tl.maximum(0, seq_len) + TILE_SIZE - 1) // TILE_SIZE

    if NUM_SEGM > 1:
        tiles_per_seg = (total_tiles + NUM_SEGM - 1) // NUM_SEGM
        t_lo = segm_idx * tiles_per_seg
        t_hi = tl.minimum(t_lo + tiles_per_seg, total_tiles)
        if (not has_tok) or (t_lo >= t_hi):
            s_off = (seq_idx.to(tl.int64) * NUM_Q_HEADS + q_head) * NUM_SEGM + segm_idx
            tl.store(segm_max_ptr + s_off, float("-inf"))
            tl.store(segm_exp_ptr + s_off, 0.0)
            return
    else:
        t_lo = 0
        t_hi = total_tiles
        if not has_tok:
            return
        if t_hi <= 0:
            offs_d0 = tl.arange(0, 128)
            o_row_ptr = out_ptr + cur_start * o_stride_0 + q_head[:, None] * o_stride_1
            tl.store(o_row_ptr + offs_d0[None, :], tl.zeros([G, 128], dtype=tl.bfloat16))
            return

    offs_d0 = tl.max_contiguous(tl.multiple_of(tl.arange(0, 128), 8), 8)
    offs_d64 = tl.max_contiguous(tl.multiple_of(tl.arange(0, 64), 8), 8)
    q_row_ptr = q_ptr + cur_start * q_stride_0 + q_head[:, None] * q_stride_1
    q0 = (tl.load(q_row_ptr + offs_d0[None, :]).to(tl.float32) * qk_scale).to(tl.bfloat16)
    q1 = (tl.load(q_row_ptr + 128 + offs_d64[None, :]).to(tl.float32) * qk_scale).to(tl.bfloat16)

    m_i = tl.full([G], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([G], dtype=tl.float32)
    acc = tl.zeros([G, 128], dtype=tl.float32)

    bt_base = block_tables_ptr + seq_idx * bt_stride
    kv_head_ptr = kv_cache_ptr + kv_head * sk2
    offs_t = tl.arange(0, TILE_SIZE)

    full_hi = tl.minimum(t_hi, seq_len // TILE_SIZE)
    for j in range(t_lo, full_hi):
        t_start = j * TILE_SIZE
        blk_id = tl.load(bt_base + t_start // BLOCK_SIZE).to(tl.int64)
        blk_ptr = kv_head_ptr + blk_id * sk0
        row_off = ((t_start % BLOCK_SIZE) + offs_t)[:, None] * sk1

        k0 = tl.load(blk_ptr + (row_off + offs_d0[None, :]))
        k1 = tl.load(blk_ptr + (row_off + (128 + offs_d64[None, :])))
        s = tl.dot(q0, tl.trans(k0))
        s = tl.dot(q1, tl.trans(k1), acc=s)
        v = tl.load(blk_ptr + (row_off + (192 + offs_d0[None, :])))

        m_ij = tl.maximum(m_i, tl.max(s, axis=1))
        p = tl.exp2(s - m_ij[:, None])
        alpha = tl.exp2(m_i - m_ij)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None]
        acc = tl.dot(p.to(tl.bfloat16), v, acc=acc)
        m_i = m_ij

    for j in range(full_hi, t_hi):
        t_start = j * TILE_SIZE
        blk_id = tl.load(bt_base + t_start // BLOCK_SIZE).to(tl.int64)
        blk_ptr = kv_head_ptr + blk_id * sk0
        row_off = ((t_start % BLOCK_SIZE) + offs_t)[:, None] * sk1
        seq_off = t_start + offs_t
        t_mask = seq_off < seq_len

        k0 = tl.load(blk_ptr + (row_off + offs_d0[None, :]), mask=t_mask[:, None], other=0.0)
        k1 = tl.load(blk_ptr + (row_off + (128 + offs_d64[None, :])), mask=t_mask[:, None], other=0.0)
        s = tl.dot(q0, tl.trans(k0))
        s = tl.dot(q1, tl.trans(k1), acc=s)
        s = tl.where(t_mask[None, :], s, float("-inf"))
        v = tl.load(blk_ptr + (row_off + (192 + offs_d0[None, :])), mask=t_mask[:, None], other=0.0)

        m_ij = tl.maximum(m_i, tl.max(s, axis=1))
        m_ij_safe = tl.where(m_ij > float("-inf"), m_ij, 0.0)
        p = tl.where(t_mask[None, :], tl.exp2(s - m_ij_safe[:, None]), 0.0)
        alpha = tl.where(m_i > float("-inf"), tl.exp2(m_i - m_ij_safe), 0.0)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None]
        acc = tl.dot(p.to(tl.bfloat16), v, acc=acc)
        m_i = m_ij

    if NUM_SEGM == 1:
        acc = acc / tl.where(l_i > 0.0, l_i, 1.0)[:, None]
        o_row_ptr = out_ptr + cur_start * o_stride_0 + q_head[:, None] * o_stride_1
        tl.store(o_row_ptr + offs_d0[None, :], acc.to(tl.bfloat16))
    else:
        s_off = (seq_idx.to(tl.int64) * NUM_Q_HEADS + q_head) * NUM_SEGM + segm_idx
        tl.store(segm_max_ptr + s_off, m_i)
        tl.store(segm_exp_ptr + s_off, l_i)
        so_off = s_off[:, None] * 128 + offs_d0[None, :]
        tl.store(segm_out_ptr + so_off, acc)


@triton.jit
def _fl_diffkv_reduce_kernel(
    out_ptr, segm_out_ptr, segm_max_ptr, segm_exp_ptr, cu_seqlens_q_ptr,
    o_stride_0: tl.int64, o_stride_1: tl.int64,
    NUM_Q_HEADS: tl.constexpr, NUM_SEGM: tl.constexpr,
):
    seq_idx = tl.program_id(0)
    head_idx = tl.program_id(1)
    cur_start = tl.load(cu_seqlens_q_ptr + seq_idx)
    cur_stop = tl.load(cu_seqlens_q_ptr + seq_idx + 1)
    if cur_stop <= cur_start:
        return
    offs_s = tl.arange(0, NUM_SEGM)
    offs_d = tl.arange(0, 128)
    base = (seq_idx.to(tl.int64) * NUM_Q_HEADS + head_idx) * NUM_SEGM
    m = tl.load(segm_max_ptr + base + offs_s)
    l = tl.load(segm_exp_ptr + base + offs_s)
    valid = m > float("-inf")
    m_max = tl.max(m, axis=0)
    m_safe = tl.where(m_max > float("-inf"), m_max, 0.0)
    w = tl.where(valid, tl.exp2(m - m_safe), 0.0)
    l_tot = tl.sum(l * w, axis=0)
    so = tl.load(
        segm_out_ptr + (base + offs_s[:, None]) * 128 + offs_d[None, :],
        mask=valid[:, None],
        other=0.0,
    )
    acc = tl.sum(so * w[:, None], axis=0) / tl.where(l_tot > 0.0, l_tot, 1.0)
    tl.store(out_ptr + cur_start * o_stride_0 + head_idx * o_stride_1 + offs_d, acc.to(tl.bfloat16))


@triton.jit(do_not_specialize=["qk_scale", "bt_stride"])
def _fl_diffkv_swa_decode_kernel(
    out_ptr, q_ptr, kv_cache_ptr, sink_ptr,
    block_tables_ptr, seq_lens_ptr, cu_seqlens_q_ptr, qk_scale,
    bt_stride: tl.int64, q_stride_0: tl.int64, q_stride_1: tl.int64,
    o_stride_0: tl.int64, o_stride_1: tl.int64,
    sk0: tl.int64, sk1: tl.constexpr, sk2: tl.constexpr,
    G: tl.constexpr, BLOCK_SIZE: tl.constexpr, SLIDING_WINDOW: tl.constexpr,
    TILE_SIZE: tl.constexpr, USE_SINKS: tl.constexpr,
):
    tl.assume(sk0 % 64 == 0)
    seq_idx = tl.program_id(0)
    kv_head = tl.program_id(1)
    cur_start = tl.load(cu_seqlens_q_ptr + seq_idx)
    cur_stop = tl.load(cu_seqlens_q_ptr + seq_idx + 1)
    if cur_stop <= cur_start:
        return
    seq_len = tl.load(seq_lens_ptr + seq_idx)

    offs_m = tl.arange(0, 16)
    g_mask = offs_m < G
    q_head = kv_head * G + tl.where(g_mask, offs_m, 0)
    offs_d0 = tl.max_contiguous(tl.multiple_of(tl.arange(0, 128), 8), 8)
    offs_d64 = tl.max_contiguous(tl.multiple_of(tl.arange(0, 64), 8), 8)

    if seq_len <= 0:
        o_row_ptr = out_ptr + cur_start * o_stride_0 + q_head[:, None] * o_stride_1
        tl.store(o_row_ptr + offs_d0[None, :], tl.zeros([16, 128], dtype=tl.bfloat16), mask=g_mask[:, None])
        return

    q_row_ptr = q_ptr + cur_start * q_stride_0 + q_head[:, None] * q_stride_1
    q0 = (tl.load(q_row_ptr + offs_d0[None, :], mask=g_mask[:, None], other=0.0).to(tl.float32) * qk_scale).to(tl.bfloat16)
    q1 = (tl.load(q_row_ptr + 128 + offs_d64[None, :], mask=g_mask[:, None], other=0.0).to(tl.float32) * qk_scale).to(tl.bfloat16)

    if USE_SINKS:
        m_i = tl.load(sink_ptr + q_head, mask=g_mask, other=float("-inf")).to(tl.float32) * 1.4426950408889634
        l_i = tl.full([16], 1.0, dtype=tl.float32)
    else:
        m_i = tl.full([16], float("-inf"), dtype=tl.float32)
        l_i = tl.zeros([16], dtype=tl.float32)
    acc = tl.zeros([16, 128], dtype=tl.float32)

    bt_base = block_tables_ptr + seq_idx * bt_stride
    kv_head_ptr = kv_cache_ptr + kv_head * sk2
    offs_t = tl.arange(0, TILE_SIZE)

    q_pos = seq_len - 1
    win_lo = tl.maximum(0, q_pos - SLIDING_WINDOW + 1)
    t_lo = win_lo // TILE_SIZE
    t_hi = (seq_len + TILE_SIZE - 1) // TILE_SIZE

    for j in range(t_lo, t_hi):
        t_start = j * TILE_SIZE
        blk_id = tl.load(bt_base + t_start // BLOCK_SIZE).to(tl.int64)
        blk_ptr = kv_head_ptr + blk_id * sk0
        row_off = ((t_start % BLOCK_SIZE) + offs_t)[:, None] * sk1
        seq_off = t_start + offs_t
        t_mask = (seq_off < seq_len) & (seq_off >= win_lo)

        k0 = tl.load(blk_ptr + (row_off + offs_d0[None, :]), mask=t_mask[:, None], other=0.0)
        k1 = tl.load(blk_ptr + (row_off + (128 + offs_d64[None, :])), mask=t_mask[:, None], other=0.0)
        s = tl.dot(q0, tl.trans(k0))
        s = tl.dot(q1, tl.trans(k1), acc=s)
        s = tl.where(t_mask[None, :], s, float("-inf"))
        v = tl.load(blk_ptr + (row_off + (192 + offs_d0[None, :])), mask=t_mask[:, None], other=0.0)

        m_ij = tl.maximum(m_i, tl.max(s, axis=1))
        m_ij_safe = tl.where(m_ij > float("-inf"), m_ij, 0.0)
        p = tl.where(t_mask[None, :], tl.exp2(s - m_ij_safe[:, None]), 0.0)
        alpha = tl.where(m_i > float("-inf"), tl.exp2(m_i - m_ij_safe), 0.0)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None]
        acc = tl.dot(p.to(tl.bfloat16), v, acc=acc)
        m_i = m_ij

    acc = acc / tl.where(l_i > 0.0, l_i, 1.0)[:, None]
    o_row_ptr = out_ptr + cur_start * o_stride_0 + q_head[:, None] * o_stride_1
    tl.store(o_row_ptr + offs_d0[None, :], acc.to(tl.bfloat16), mask=g_mask[:, None])


@triton.jit(do_not_specialize=[
    "qk_scale", "num_seqs", "q_tok_offset", "bt_stride",
    "block_tables_ptr", "seq_lens_ptr", "cu_seqlens_q_ptr",
])
def _fl_diffkv_swa_mixed_kernel(
    out_ptr, q_ptr, kv_cache_ptr, sink_ptr,
    block_tables_ptr, seq_lens_ptr, cu_seqlens_q_ptr,
    qk_scale, num_seqs, q_tok_offset,
    bt_stride: tl.int64, q_stride_0: tl.int64, q_stride_1: tl.int64,
    o_stride_0: tl.int64, o_stride_1: tl.int64,
    sk0: tl.int64, sk1: tl.constexpr, sk2: tl.constexpr,
    G: tl.constexpr, BLOCK_SIZE: tl.constexpr, SLIDING_WINDOW: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_Q: tl.constexpr, TILE_SIZE: tl.constexpr,
    USE_SINKS: tl.constexpr,
):
    tl.assume(sk0 % 64 == 0)
    q_block_global = tl.program_id(0)
    kv_head = tl.program_id(1)

    left: tl.int32 = 0
    right = num_seqs
    while left < right:
        mid = (left + right) // 2
        val = tl.load(cu_seqlens_q_ptr + mid) - q_tok_offset
        if val // BLOCK_Q + mid <= q_block_global:
            left = mid + 1
        else:
            right = mid
    seq_idx = left - 1

    cur_start = tl.load(cu_seqlens_q_ptr + seq_idx) - q_tok_offset
    cur_stop = tl.load(cu_seqlens_q_ptr + seq_idx + 1) - q_tok_offset
    cur_q_len = cur_stop - cur_start
    q_block_local = q_block_global - (cur_start // BLOCK_Q + seq_idx)
    q_start_tok = q_block_local * BLOCK_Q
    if q_start_tok >= cur_q_len:
        return

    seq_len = tl.load(seq_lens_ptr + seq_idx)
    context_len = seq_len - cur_q_len

    offs_m = tl.arange(0, BLOCK_M)
    q_pos = q_start_tok + offs_m // G
    q_head = kv_head * G + offs_m % G
    q_mask = q_pos < cur_q_len

    offs_d0 = tl.max_contiguous(tl.multiple_of(tl.arange(0, 128), 8), 8)
    offs_d64 = tl.max_contiguous(tl.multiple_of(tl.arange(0, 64), 8), 8)
    q_row_ptr = q_ptr + (cur_start + q_pos)[:, None] * q_stride_0 + q_head[:, None] * q_stride_1
    q0 = (tl.load(q_row_ptr + offs_d0[None, :], mask=q_mask[:, None], other=0.0).to(tl.float32) * qk_scale).to(tl.bfloat16)
    q1 = (tl.load(q_row_ptr + 128 + offs_d64[None, :], mask=q_mask[:, None], other=0.0).to(tl.float32) * qk_scale).to(tl.bfloat16)

    if USE_SINKS:
        m_i = tl.load(sink_ptr + q_head).to(tl.float32) * 1.4426950408889634
        l_i = tl.full([BLOCK_M], 1.0, dtype=tl.float32)
    else:
        m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
        l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, 128], dtype=tl.float32)

    bt_base = block_tables_ptr + seq_idx * bt_stride
    kv_head_ptr = kv_cache_ptr + kv_head * sk2

    q_abs_lo = context_len + q_start_tok
    q_abs_hi = tl.minimum(context_len + q_start_tok + BLOCK_Q, seq_len)
    win_lo = tl.maximum(0, q_abs_lo - SLIDING_WINDOW + 1)
    t_lo = win_lo // TILE_SIZE
    t_hi = (tl.maximum(0, q_abs_hi) + TILE_SIZE - 1) // TILE_SIZE
    offs_t = tl.arange(0, TILE_SIZE)
    q_abs_pos = context_len + q_pos

    for j in range(t_lo, t_hi):
        t_start = j * TILE_SIZE
        blk_id = tl.load(bt_base + t_start // BLOCK_SIZE).to(tl.int64)
        blk_ptr = kv_head_ptr + blk_id * sk0
        row_off = ((t_start % BLOCK_SIZE) + offs_t)[:, None] * sk1
        seq_off = t_start + offs_t
        t_mask = seq_off < seq_len

        k0 = tl.load(blk_ptr + (row_off + offs_d0[None, :]), mask=t_mask[:, None], other=0.0)
        k1 = tl.load(blk_ptr + (row_off + (128 + offs_d64[None, :])), mask=t_mask[:, None], other=0.0)
        s = tl.dot(q0, tl.trans(k0))
        s = tl.dot(q1, tl.trans(k1), acc=s)

        valid_mask = (
            (seq_off[None, :] <= q_abs_pos[:, None])
            & ((q_abs_pos[:, None] - seq_off[None, :]) < SLIDING_WINDOW)
            & t_mask[None, :]
        )
        s = tl.where(valid_mask, s, float("-inf"))
        v = tl.load(blk_ptr + (row_off + (192 + offs_d0[None, :])), mask=t_mask[:, None], other=0.0)

        m_ij = tl.maximum(m_i, tl.max(s, axis=1))
        m_ij_safe = tl.where(m_ij > float("-inf"), m_ij, 0.0)
        p = tl.where(valid_mask, tl.exp2(s - m_ij_safe[:, None]), 0.0)
        alpha = tl.where(m_i > float("-inf"), tl.exp2(m_i - m_ij_safe), 0.0)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None]
        acc = tl.dot(p.to(tl.bfloat16), v, acc=acc)
        m_i = m_ij

    acc = acc / tl.where(l_i > 0.0, l_i, 1.0)[:, None]
    o_row_ptr = out_ptr + (cur_start + q_pos)[:, None] * o_stride_0 + q_head[:, None] * o_stride_1
    tl.store(o_row_ptr + offs_d0[None, :], acc.to(tl.bfloat16), mask=q_mask[:, None])


def diffkv_attention(
    q,
    kv_cache,
    out,
    cu_seqlens_q,
    seqused_k,
    block_table,
    softmax_scale,
    max_seqlen_q,
    sliding_window,
    sinks=None,
    num_leading_decodes=0,
    max_seqlen_k=0,
    use_fa_prefill=False,
):
    """Fast Triton DiffKV attention for bf16 head_dim_qk=192, head_dim_v=128.

    kv_cache has logical view shape [num_blocks, block_size, num_kv_heads, 320]
    with stride(-1) == 1 (either NHC or transposed LBNHC).
    Returns True if handled, False to fall back to default unified_attention_diffkv.
    """
    if (q.dtype != torch.bfloat16 or out.dtype != torch.bfloat16
            or kv_cache.dtype != torch.bfloat16
            or q.shape[2] != 192 or out.shape[2] != 128
            or kv_cache.shape[3] != 320 or kv_cache.stride(3) != 1
            or q.stride(2) != 1 or out.stride(2) != 1):
        return False

    num_tokens = q.shape[0]
    if num_tokens == 0:
        return True

    num_q_heads = q.shape[1]
    block_size = kv_cache.shape[1]
    num_kv_heads = kv_cache.shape[2]
    if num_q_heads % num_kv_heads != 0:
        return False
    g = num_q_heads // num_kv_heads
    if block_size % 64 != 0 or g not in (8, 16):
        return False

    num_seqs = min(seqused_k.shape[0], cu_seqlens_q.shape[0] - 1)
    if num_seqs <= 0:
        return True
    qk_scale = float(softmax_scale) * _RCP_LN2
    sk0, sk1, sk2 = kv_cache.stride(0), kv_cache.stride(1), kv_cache.stride(2)
    bt_stride = block_table.stride(0)
    qs0, qs1 = q.stride(0), q.stride(1)
    os0, os1 = out.stride(0), out.stride(1)
    dev_idx = q.device.index
    strides_aligned = ((sk0 | qs0 | qs1 | os0 | os1) & 15) == 0

    sw_left = sliding_window[0] if sliding_window is not None else -1
    if sw_left >= 0:
        sw = sw_left + 1
        use_sinks = sinks is not None
        sink_ptr = sinks.data_ptr() if use_sinks else 0
        if max_seqlen_q == 1:
            aligned = strides_aligned and (
                (out.data_ptr() | q.data_ptr() | kv_cache.data_ptr() | sink_ptr
                 | block_table.data_ptr() | seqused_k.data_ptr() | cu_seqlens_q.data_ptr()) & 15
            ) == 0
            direct_launch_cfg(
                _C_SWA_DEC, (dev_idx, sk1, sk2, g, block_size, sw, 32, use_sinks, sinks.dtype if use_sinks else None),
                _fl_diffkv_swa_decode_kernel, num_seqs, num_kv_heads, 1, dev_idx, aligned, 2, 2,
                out, q, kv_cache, sinks, block_table, seqused_k, cu_seqlens_q, qk_scale,
                bt_stride, qs0, qs1, os0, os1, sk0, sk1, sk2,
                g, block_size, sw, 32, use_sinks,
            )
            return True
        n_dec = num_leading_decodes
        if 16 <= n_dec < num_seqs:
            aligned_d = strides_aligned and (
                (out.data_ptr() | q.data_ptr() | kv_cache.data_ptr() | sink_ptr
                 | block_table.data_ptr() | seqused_k.data_ptr() | cu_seqlens_q.data_ptr()) & 15
            ) == 0
            direct_launch_cfg(
                _C_SWA_DEC, (dev_idx, sk1, sk2, g, block_size, sw, 32, use_sinks, sinks.dtype if use_sinks else None),
                _fl_diffkv_swa_decode_kernel, n_dec, num_kv_heads, 1, dev_idx, aligned_d, 2, 2,
                out, q, kv_cache, sinks, block_table, seqused_k, cu_seqlens_q, qk_scale,
                bt_stride, qs0, qs1, os0, os1, sk0, sk1, sk2,
                g, block_size, sw, 32, use_sinks,
            )
            q_p = q[n_dec:]
            out_p = out[n_dec:]
            bt_p = block_table[n_dec:]
            seq_p = seqused_k[n_dec:]
            cu_p = cu_seqlens_q[n_dec:]
            n_pref = num_seqs - n_dec
            tok_pref = num_tokens - n_dec
            q_tok_offset = n_dec
        else:
            q_p = q
            out_p = out
            bt_p = block_table
            seq_p = seqused_k
            cu_p = cu_seqlens_q
            n_pref = num_seqs
            tok_pref = num_tokens
            q_tok_offset = 0
        bm = 64
        bq = bm // g
        nqb = tok_pref // bq + n_pref
        aligned_m = strides_aligned and (
            (out_p.data_ptr() | q_p.data_ptr() | kv_cache.data_ptr() | sink_ptr) & 15
        ) == 0
        direct_launch_cfg(
            _C_SWA_MIX, (dev_idx, sk1, sk2, g, block_size, sw, bm, bq, 32, use_sinks, sinks.dtype if use_sinks else None),
            _fl_diffkv_swa_mixed_kernel, nqb, num_kv_heads, 1, dev_idx, aligned_m, 4, 2,
            out_p, q_p, kv_cache, sinks, bt_p, seq_p, cu_p,
            qk_scale, n_pref, q_tok_offset,
            bt_p.stride(0), q_p.stride(0), q_p.stride(1), out_p.stride(0), out_p.stride(1),
            sk0, sk1, sk2, g, block_size, sw, bm, bq, 32, use_sinks,
        )
        return True

    if sinks is not None or g != 16:
        return False

    if max_seqlen_q == 1:
        nseg = 16
        seg_out, seg_max, seg_exp = _get_segm_buffers(q.device, num_q_heads, nseg, num_seqs)
        aligned_d = strides_aligned and (
            (out.data_ptr() | seg_out.data_ptr() | seg_max.data_ptr() | seg_exp.data_ptr()
             | q.data_ptr() | kv_cache.data_ptr() | block_table.data_ptr()
             | seqused_k.data_ptr() | cu_seqlens_q.data_ptr()) & 15
        ) == 0
        direct_launch_cfg(
            _C_DECODE, (dev_idx, sk1, sk2, num_q_heads, g, block_size, 32, nseg),
            _fl_diffkv_decode_kernel, num_seqs, num_kv_heads, nseg, dev_idx, aligned_d, 2, 2,
            out, seg_out, seg_max, seg_exp, q, kv_cache, block_table, seqused_k, cu_seqlens_q, qk_scale,
            bt_stride, qs0, qs1, os0, os1, sk0, sk1, sk2,
            num_q_heads, g, block_size, 32, nseg,
        )
        aligned_r = ((os0 | os1) & 15) == 0 and (
            (out.data_ptr() | seg_out.data_ptr() | seg_max.data_ptr() | seg_exp.data_ptr()
             | cu_seqlens_q.data_ptr()) & 15
        ) == 0
        direct_launch_cfg(
            _C_REDUCE, (dev_idx, num_q_heads, nseg),
            _fl_diffkv_reduce_kernel, num_seqs, num_q_heads, 1, dev_idx, aligned_r, 4, 3,
            out, seg_out, seg_max, seg_exp, cu_seqlens_q, os0, os1, num_q_heads, nseg,
        )
        return True

    n_dec = num_leading_decodes
    if 0 < n_dec < num_seqs:
        nseg = 16
        seg_out, seg_max, seg_exp = _get_segm_buffers(q.device, num_q_heads, nseg, n_dec)
        aligned_d = strides_aligned and (
            (out.data_ptr() | seg_out.data_ptr() | seg_max.data_ptr() | seg_exp.data_ptr()
             | q.data_ptr() | kv_cache.data_ptr() | block_table.data_ptr()
             | seqused_k.data_ptr() | cu_seqlens_q.data_ptr()) & 15
        ) == 0
        direct_launch_cfg(
            _C_DECODE, (dev_idx, sk1, sk2, num_q_heads, g, block_size, 32, nseg),
            _fl_diffkv_decode_kernel, n_dec, num_kv_heads, nseg, dev_idx, aligned_d, 2, 2,
            out, seg_out, seg_max, seg_exp, q, kv_cache, block_table, seqused_k, cu_seqlens_q, qk_scale,
            bt_stride, qs0, qs1, os0, os1, sk0, sk1, sk2,
            num_q_heads, g, block_size, 32, nseg,
        )
        aligned_r = ((os0 | os1) & 15) == 0 and (
            (out.data_ptr() | seg_out.data_ptr() | seg_max.data_ptr() | seg_exp.data_ptr()
             | cu_seqlens_q.data_ptr()) & 15
        ) == 0
        direct_launch_cfg(
            _C_REDUCE, (dev_idx, num_q_heads, nseg),
            _fl_diffkv_reduce_kernel, n_dec, num_q_heads, 1, dev_idx, aligned_r, 4, 3,
            out, seg_out, seg_max, seg_exp, cu_seqlens_q, os0, os1, num_q_heads, nseg,
        )
        q_p = q[n_dec:]
        out_p = out[n_dec:]
        bt_p = block_table[n_dec:]
        seq_p = seqused_k[n_dec:]
        cu_p = cu_seqlens_q[n_dec:]
        n_pref = num_seqs - n_dec
        tok_pref = num_tokens - n_dec
        q_tok_offset = n_dec
    else:
        q_p = q
        out_p = out
        bt_p = block_table
        seq_p = seqused_k
        cu_p = cu_seqlens_q
        n_pref = num_seqs
        tok_pref = num_tokens
        q_tok_offset = 0

    if use_fa_prefill and n_pref == 1:
        from vllm.v1.attention.backends.fa_utils import flash_attn_varlen_func
        cu_fa = cu_p - q_tok_offset if q_tok_offset > 0 else cu_p
        flash_attn_varlen_func(
            q=q_p,
            k=kv_cache[..., :192],
            v=kv_cache[..., 192:],
            out=out_p,
            cu_seqlens_q=cu_fa,
            max_seqlen_q=max_seqlen_q,
            seqused_k=seq_p,
            max_seqlen_k=max_seqlen_k or max_seqlen_q,
            softmax_scale=softmax_scale,
            causal=True,
            window_size=[-1, -1],
            block_table=bt_p,
            softcap=0.0,
            fa_version=3,
        )
        return True

    bm = 256
    bq = bm // g
    nqb = tok_pref // bq + n_pref
    _fl_diffkv_prefill_kernel[(nqb, num_kv_heads)](
        out_p, q_p, kv_cache, bt_p, seq_p, cu_p,
        qk_scale, n_pref, q_tok_offset,
        bt_p.stride(0), q_p.stride(0), q_p.stride(1), out_p.stride(0), out_p.stride(1),
        sk0, sk1, sk2, g, block_size, bm, bq, 32, num_warps=8, num_stages=2,
    )
    return True
