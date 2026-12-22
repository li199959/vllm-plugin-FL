# Copyright (c) 2026 BAAI. All rights reserved.

"""PPU Triton matmul kernels for small decode projections and FP32 router/head GEMM."""

from __future__ import annotations

import os

import torch
import triton
import triton.language as tl

_aten_library = None
_limit = 2147483647
_fp32 = False


@triton.jit
def _fl_mm_kernel(
    a,
    b,
    c,
    m,
    n,
    k: tl.constexpr,
    sa,
    sb,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    cols = tl.program_id(1) * BN + tl.arange(0, BN)
    ks = tl.arange(0, BK)
    acc = tl.full((BM, BN), 0.0, tl.float32)
    for i in range(k // BK):
        av = tl.load(a + rows[:, None] * sa + (i * BK + ks)[None, :], rows[:, None] < m, 0.0)
        bv = tl.load(b + cols[:, None] * sb + (i * BK + ks)[None, :], cols[:, None] < n, 0.0)
        acc = tl.dot(av, tl.trans(bv), acc)
    tl.store(c + rows[:, None] * n + cols[None, :], acc, (rows[:, None] < m) & (cols[None, :] < n))


def matmul(x, weight, dtype):
    m, k = x.shape
    n = weight.shape[0]
    out = x.new_empty((m, n), dtype=dtype)
    if m and n:
        if m > 32 and k % 128 == 0:
            bm, bn, bk, nw, ns = 64, 64, 128, 4, 3
        else:
            bm = 16 if m <= 16 else 32
            bn = 64 if n > 512 else 32
            bk, nw, ns = 64, 4, 2
        _fl_mm_kernel[(triton.cdiv(m, bm), triton.cdiv(n, bn))](
            x,
            weight,
            out,
            m,
            n,
            k,
            x.stride(0),
            weight.stride(0),
            bm,
            bn,
            bk,
            num_warps=nw,
            num_stages=ns,
        )
    return out


def eligible(x, weight) -> bool:
    return (
        x.ndim == weight.ndim == 2
        and x.stride(1) == weight.stride(1) == 1
        and x.dtype == weight.dtype == torch.bfloat16
        and x.device == weight.device
        and x.is_cuda
        and x.shape[1] == weight.shape[1]
        and x.shape[1] > 0
        and x.shape[1] % 64 == 0
        and x.shape[0] <= 64
    )


def inference_mm(a, b):
    # Keep the native out overload for larger prefill projections.
    if (
        _fp32
        and a.ndim == b.ndim == 2
        and a.dtype == b.dtype == torch.float32
        and a.shape[1] == b.shape[0] == 24576
        and b.shape[1] == 4
        and a.is_contiguous()
        and b.T.is_contiguous()
        and 0 < a.shape[0] <= 64
    ):
        return head_mm(a, b.T)
    if (
        _fp32
        and a.ndim == b.ndim == 2
        and a.dtype == b.dtype == torch.float32
        and a.shape[1] == b.shape[0] == 6144
        and b.shape[1] == 256
        and a.stride(1) == b.stride(0) == 1
        and 0 < a.shape[0] <= 64
    ):
        return router_mm(a, b.T)
    if a.ndim == b.ndim == 2 and b.shape[1] <= _limit and eligible(a, b.T):
        return matmul(a, b.T, a.dtype)
    out = a.new_empty((a.shape[0], b.shape[1]))
    return torch.ops.aten.mm.out(a, b, out=out)


def register_mm() -> None:
    global _aten_library, _limit, _fp32
    _fp32 = os.getenv("FL_HY_FP32") == "1"
    _limit = int(os.getenv("FL_MM_LIMIT", "2147483647"))
    if _aten_library is not None:
        return
    _aten_library = torch.library.Library("aten", "IMPL", "CUDA")
    _aten_library.impl("mm", inference_mm)


@triton.jit
def _fl_router_partial(x, w, tmp, m, sx, sw, BLOCK: tl.constexpr):
    i = tl.program_id(0)
    j = tl.program_id(1)
    t = tl.program_id(2)
    r = i * 16 + tl.arange(0, 16)
    c = j * 32 + tl.arange(0, 32)
    acc = tl.full((16, 32), 0.0, tl.float32)
    for b in range(BLOCK // 32):
        k = t * BLOCK + b * 32 + tl.arange(0, 32)
        a = tl.load(x + r[:, None] * sx + k[None, :], r[:, None] < m, 0.0)
        wt = tl.load(w + c[:, None] * sw + k[None, :])
        acc = tl.dot(a, tl.trans(wt), acc, input_precision="ieee")
    tl.store(tmp + (t * m + r[:, None]) * 256 + c[None, :], acc, r[:, None] < m)


@triton.jit
def _fl_router_sum(tmp, y, m):
    i = tl.program_id(0)
    k = tl.arange(0, 16)
    c = tl.arange(0, 256)
    x = tl.load(tmp + (k[:, None] * m + i) * 256 + c[None, :], k[:, None] < 12, 0.0)
    tl.store(y + i * 256 + c, tl.sum(x, 0))


def router_mm(a, w):
    m = a.shape[0]
    tmp = a.new_empty((12, m, 256))
    out = a.new_empty((m, 256))
    _fl_router_partial[(triton.cdiv(m, 16), 8, 12)](
        a, w, tmp, m, a.stride(0), w.stride(0), 512, num_warps=2
    )
    _fl_router_sum[(m,)](tmp, out, m)
    return out


@triton.jit
def _fl_hc_head(x, w, y):
    i = tl.program_id(0)
    j = tl.program_id(1)
    acc = tl.full((1024,), 0.0, tl.float32)
    for t in range(24):
        k = t * 1024 + tl.arange(0, 1024)
        acc += tl.load(x + i * 24576 + k) * tl.load(w + j * 24576 + k)
    tl.store(y + i * 4 + j, tl.sum(acc, 0))


def head_mm(a, w):
    out = a.new_empty((a.shape[0], 4))
    _fl_hc_head[(a.shape[0], 4)](a, w, out)
    return out
