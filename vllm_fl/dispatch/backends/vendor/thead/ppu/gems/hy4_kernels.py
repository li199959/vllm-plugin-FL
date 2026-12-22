# Copyright (c) 2026 BAAI. All rights reserved.

"""PPU fast paths for strided MLA projections and INT8 group quantization."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _mla_bmm(
    a,
    b,
    out,
    m,
    sa0,
    sa1,
    sb0,
    sb1,
    sb2,
    so0,
    so1,
    K: tl.constexpr,
    N: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    h = tl.program_id(0)
    r = tl.program_id(1) * BM + tl.arange(0, BM)
    c = tl.program_id(2) * BN + tl.arange(0, BN)
    x = tl.full((BM, BN), 0.0, tl.float32)
    for i in range(K // 64):
        k = i * 64 + tl.arange(0, 64)
        lhs = tl.load(a + h * sa0 + r[:, None] * sa1 + k[None, :], r[:, None] < m, 0.0)
        rhs = tl.load(b + h * sb0 + k[:, None] * sb1 + c[None, :] * sb2)
        x = tl.dot(lhs, rhs, x)
    tl.store(out + h * so0 + r[:, None] * so1 + c[None, :], x, r[:, None] < m)


_native_bmm = torch.bmm


def bmm(input, mat2, *, out=None, **kwargs):
    a, b = input, mat2
    if kwargs or a.ndim != 3 or b.ndim != 3 or not a.is_cuda:
        return _native_bmm(a, b, out=out, **kwargs)
    h, m, k = a.shape
    n = b.shape[-1]
    if out is None:
        if a.dtype != b.dtype or a.device != b.device or b.shape[:2] != (h, k):
            return _native_bmm(a, b)
        out = a.new_empty((h, m, n))
    if (
        a.dtype == b.dtype == out.dtype == torch.bfloat16
        and a.is_cuda
        and a.device == b.device == out.device
        and a.stride(2) == out.stride(2) == 1
        and b.shape == (h, k, n)
        and out.shape == (h, m, n)
        and m
        and h == 64
        and k in (128, 192, 256, 512)
        and n in (128, 192, 256, 512)
    ):
        bm = 16 if m <= 16 else 32
        _mla_bmm[(h, triton.cdiv(m, bm), n // 64)](
            a,
            b,
            out,
            m,
            *a.stride()[:2],
            *b.stride(),
            *out.stride()[:2],
            k,
            n,
            bm,
            64,
            num_warps=4,
            num_stages=2,
        )
        return out
    return _native_bmm(a, b, out=out)


@triton.jit
def _hy_int8(x, out, scales, eps, BLOCK: tl.constexpr):
    i = tl.program_id(0)
    idx = i * BLOCK + tl.arange(0, BLOCK)
    val = tl.load(x + idx).to(tl.float32)
    peak = tl.maximum(tl.max(tl.abs(val), 0), eps)
    scale = tl.div_rn(peak, 127.0)
    q = tl.maximum(-128.0, tl.minimum(val * tl.div_rn(1.0, scale), 127.0))
    tl.store(out + idx, q.to(tl.int8))
    tl.store(scales + i, scale)


def quant(x, out, scales, size, eps):
    _hy_int8[(x.numel() // size,)](x, out, scales, eps, size, num_warps=1)
    return out, scales
