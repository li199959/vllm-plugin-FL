# Copyright (c) 2026 BAAI. All rights reserved.

"""PPU Triton matmul kernels for small decode projections."""

from __future__ import annotations

import os

import torch
import triton
import triton.language as tl

_aten_library = None
_limit = 2147483647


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
    if a.ndim == b.ndim == 2 and b.shape[1] <= _limit and eligible(a, b.T):
        return matmul(a, b.T, a.dtype)
    out = a.new_empty((a.shape[0], b.shape[1]))
    return torch.ops.aten.mm.out(a, b, out=out)


def register_mm() -> None:
    global _aten_library, _limit
    _limit = int(os.getenv("FL_MM_LIMIT", "2147483647"))
    if _aten_library is not None:
        return
    _aten_library = torch.library.Library("aten", "IMPL", "CUDA")
    _aten_library.impl("mm", inference_mm)
