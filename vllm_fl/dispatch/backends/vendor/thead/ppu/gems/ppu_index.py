# Copyright (c) 2026 BAAI. All rights reserved.

"""PPU fast Triton kernels for FlagGems & vLLM-FL with direct C-launcher dispatch."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_get_raw_stream = getattr(torch._C, "_cuda_getCurrentRawStream", None)


def _no_launch_hooks() -> bool:
    rt = getattr(getattr(triton, "knobs", None), "runtime", None)
    if rt is None:
        return True
    eh = getattr(rt, "launch_enter_hook", None)
    xh = getattr(rt, "launch_exit_hook", None)
    return not getattr(eh, "calls", eh) and not getattr(xh, "calls", xh)


@torch.compiler.disable
def direct_launch(cache, key, kernel, gx, gy, gz, dev_idx, aligned, *args):
    """Launch a compiled PPU Triton kernel directly via HggcLauncher.launch.

    Falls back cleanly to standard JITFunction launch on first call (to compile/load
    into TRITON_CACHE_DIR), when any tensor arg is not 16-byte aligned, or when
    scratch memory / Triton runtime launch hooks are active.
    """
    if aligned and _get_raw_stream is not None:
        entry = cache.get(key)
        if entry is not None:
            launch, fn, coop, pdl, packed = entry
            launch(
                gx,
                gy,
                gz,
                _get_raw_stream(dev_idx),
                fn,
                coop,
                pdl,
                None,
                None,
                packed,
                None,
                None,
                None,
                *args,
            )
            return
    ck = kernel[(gx, gy, gz)](*args)
    if (
        aligned
        and _get_raw_stream is not None
        and hasattr(ck, "run")
        and hasattr(ck.run, "launch")
        and getattr(ck.run, "global_scratch_size", 1) == 0
        and getattr(ck.run, "profile_scratch_size", 1) == 0
        and _no_launch_hooks()
    ):
        cache[key] = (
            ck.run.launch,
            ck.function,
            ck.run.launch_cooperative_grid,
            ck.run.launch_pdl,
            ck.packed_metadata,
        )


@torch.compiler.disable
def direct_launch_cfg(cache, key, kernel, gx, gy, gz, dev_idx, aligned, nw, ns, *args):
    """Launch a compiled PPU Triton kernel with explicit num_warps/num_stages."""
    if aligned and _get_raw_stream is not None:
        entry = cache.get(key)
        if entry is not None:
            launch, fn, coop, pdl, packed = entry
            launch(
                gx,
                gy,
                gz,
                _get_raw_stream(dev_idx),
                fn,
                coop,
                pdl,
                None,
                None,
                packed,
                None,
                None,
                None,
                *args,
            )
            return
    ck = kernel[(gx, gy, gz)](*args, num_warps=nw, num_stages=ns)
    if (
        aligned
        and _get_raw_stream is not None
        and hasattr(ck, "run")
        and hasattr(ck.run, "launch")
        and getattr(ck.run, "global_scratch_size", 1) == 0
        and getattr(ck.run, "profile_scratch_size", 1) == 0
        and _no_launch_hooks()
    ):
        cache[key] = (
            ck.run.launch,
            ck.function,
            ck.run.launch_cooperative_grid,
            ck.run.launch_pdl,
            ck.packed_metadata,
        )


_C_SCALE_ROWS: dict = {}
_C_INDEX_SELECT: dict = {}
_C_STRIDED_SELECT: dict = {}
_C_INDEX_COPY: dict = {}
_C_INDEX_DIM0: dict = {}
_C_FILL_SCALAR: dict = {}
_C_NONZERO_1D: dict = {}
_C_SIGMOID: dict = {}
_C_ADD_SAME: dict = {}
_C_ADD_SCALAR: dict = {}
_C_SUB_SAME: dict = {}
_C_MUL_SAME: dict = {}
_C_MUL_2D: dict = {}
_C_SILU_MUL: dict = {}
_C_GT_SCALAR: dict = {}
_C_GE_SCALAR: dict = {}
_C_WHERE_SAME: dict = {}
_C_RMS_NORM: dict = {}
_C_FUSED_ADD_RMS: dict = {}
_C_CAT2_DIM0: dict = {}
_C_CAT2_LAST: dict = {}


@triton.jit(do_not_specialize=["scale", "stride"])
def _fl_scale_rows_kernel(x, y, scale, stride, width: tl.constexpr, block: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1) * block + tl.arange(0, block)
    v = tl.load(x + row * stride + col, col < width, 0.0)
    tl.store(y + row * width + col, v.to(tl.float32) * scale, col < width)


def scale_rows(x, scale):
    y = x.new_empty(x.shape)
    if x.numel():
        w = x.shape[1]
        direct_launch(
            _C_SCALE_ROWS,
            (x.device.index, x.dtype, w),
            _fl_scale_rows_kernel,
            x.shape[0],
            (w + 511) // 512,
            1,
            x.device.index,
            ((x.data_ptr() | y.data_ptr()) & 15) == 0,
            x,
            y,
            scale,
            x.stride(0),
            w,
            512,
        )
    return y


@triton.jit(do_not_specialize=["count", "size", "inner", "picks"])
def _fl_index_select_kernel(
    inp, idx, out, count, size, inner, picks, BLOCK: tl.constexpr
):
    loc = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = loc < count
    row = loc // inner
    pick = tl.load(idx + row % picks, mask, 0).to(tl.int64)
    pick = tl.where(pick < 0, pick + size, pick)
    valid = (pick >= 0) & (pick < size)
    tl.device_assert(valid | ~mask, "index_select out of range")
    offset = ((row // picks) * size + pick) * inner + loc % inner
    result = tl.load(inp + offset, mask & valid, 0)
    tl.store(out + loc, result, mask)


def dense_select(inp, dim, index):
    shape = list(inp.shape)
    picks = index.numel()
    shape[dim] = picks
    result = torch.empty(shape, device=inp.device, dtype=inp.dtype)
    count = result.numel()
    if count:
        dev_idx = inp.device.index
        direct_launch(
            _C_INDEX_SELECT,
            (dev_idx, inp.dtype, index.dtype),
            _fl_index_select_kernel,
            (count + 511) // 512,
            1,
            1,
            dev_idx,
            ((inp.data_ptr() | index.data_ptr() | result.data_ptr()) & 15) == 0,
            inp,
            index,
            result,
            count,
            inp.shape[dim],
            inp.stride(dim),
            picks,
            512,
        )
    return result


@triton.jit(do_not_specialize=["m", "n", "size0", "stride0"])
def _fl_strided_select_dim0_kernel(
    inp, idx, out, m, n, size0, stride0, BLOCK_N: tl.constexpr
):
    row = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1).to(tl.int64) * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (row < m) & (col < n)
    pick = tl.load(idx + row, row < m, 0).to(tl.int64)
    pick = tl.where(pick < 0, pick + size0, pick)
    valid = (pick >= 0) & (pick < size0)
    tl.device_assert(valid | ~(row < m), "index_select out of range")
    val = tl.load(inp + pick * stride0 + col, mask & valid, 0)
    tl.store(out + row * n + col, val, mask)


def strided_select_dim0(inp, index):
    """Gather rows along dim=0 from a 2D+ tensor whose inner dims are contiguous."""
    m = index.numel()
    out = torch.empty((m, *inp.shape[1:]), device=inp.device, dtype=inp.dtype)
    s0 = inp.shape[0]
    n = inp.numel() // s0 if s0 else 0
    if m and n:
        bn = 512 if n >= 256 else (128 if n >= 64 else 64)
        dev_idx = inp.device.index
        direct_launch(
            _C_STRIDED_SELECT,
            (dev_idx, inp.dtype, index.dtype, bn),
            _fl_strided_select_dim0_kernel,
            m,
            (n + bn - 1) // bn,
            1,
            dev_idx,
            ((inp.data_ptr() | index.data_ptr() | out.data_ptr()) & 15) == 0,
            inp,
            index,
            out,
            m,
            n,
            s0,
            inp.stride(0),
            bn,
        )
    return out


@triton.jit(do_not_specialize=["m", "n", "size0", "out_s0", "src_s0"])
def _fl_index_copy_dim0_kernel(
    src, idx, out, m, n, size0, out_s0, src_s0, BLOCK_N: tl.constexpr
):
    row = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1).to(tl.int64) * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (row < m) & (col < n)
    pick = tl.load(idx + row, row < m, 0).to(tl.int64)
    pick = tl.where(pick < 0, pick + size0, pick)
    valid = (pick >= 0) & (pick < size0)
    val = tl.load(src + row * src_s0 + col, mask, 0)
    tl.store(out + pick * out_s0 + col, val, mask & valid)


def fast_index_copy_dim0_(inp, index, src):
    """Scatter rows along dim=0 into a tensor whose inner dims are contiguous."""
    m = index.numel()
    n = src.numel() // m if m else 0
    if m and n:
        bn = 512 if n >= 256 else (128 if n >= 64 else 64)
        dev_idx = inp.device.index
        direct_launch(
            _C_INDEX_COPY,
            (dev_idx, inp.dtype, index.dtype, bn),
            _fl_index_copy_dim0_kernel,
            m,
            (n + bn - 1) // bn,
            1,
            dev_idx,
            ((src.data_ptr() | index.data_ptr() | inp.data_ptr()) & 15) == 0,
            src,
            index,
            inp,
            m,
            n,
            inp.shape[0],
            inp.stride(0),
            src.stride(0),
            bn,
        )
    return inp


@triton.jit(do_not_specialize=["m", "n", "size0"])
def _fl_index_dim0_kernel(inp, idx, out, m, n, size0, BLOCK_N: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1).to(tl.int64) * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (row < m) & (col < n)
    pick = tl.load(idx + row, row < m, 0).to(tl.int64)
    pick = tl.where(pick < 0, pick + size0, pick)
    valid = (pick >= 0) & (pick < size0)
    val = tl.load(inp + pick * n + col, mask & valid, 0)
    tl.store(out + row * n + col, val, mask)


def dense_index_dim0(inp, idx):
    out = torch.empty((*idx.shape, *inp.shape[1:]), device=inp.device, dtype=inp.dtype)
    m = idx.numel()
    s0 = inp.shape[0]
    n = inp.numel() // s0 if s0 else 0
    if m and n:
        idx_c = (
            idx
            if (idx.ndim == 1 and idx.is_contiguous())
            else idx.contiguous().reshape(-1)
        )
        dev_idx = inp.device.index
        aligned = ((inp.data_ptr() | idx_c.data_ptr() | out.data_ptr()) & 15) == 0
        if n == 1:
            direct_launch(
                _C_INDEX_SELECT,
                (dev_idx, inp.dtype, idx_c.dtype),
                _fl_index_select_kernel,
                (m + 511) // 512,
                1,
                1,
                dev_idx,
                aligned,
                inp,
                idx_c,
                out,
                m,
                s0,
                1,
                m,
                512,
            )
        else:
            bn = 512 if n >= 256 else 128
            direct_launch(
                _C_INDEX_DIM0,
                (dev_idx, inp.dtype, idx_c.dtype, bn),
                _fl_index_dim0_kernel,
                m,
                (n + bn - 1) // bn,
                1,
                dev_idx,
                aligned,
                inp,
                idx_c,
                out,
                m,
                n,
                s0,
                bn,
            )
    return out


@triton.jit(do_not_specialize=["n", "val"])
def _fl_fill_scalar_kernel(out, val, n, BLOCK: tl.constexpr):
    off = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = off < n
    tl.store(out + off, val, mask)


def fast_fill_scalar_(self, value):
    n = self.numel()
    if n:
        dt = self.dtype
        val = (
            bool(value)
            if dt == torch.bool
            else (float(value) if self.is_floating_point() else int(value))
        )
        dev_idx = self.device.index
        direct_launch(
            _C_FILL_SCALAR,
            (dev_idx, dt, type(val)),
            _fl_fill_scalar_kernel,
            (n + 511) // 512,
            1,
            1,
            dev_idx,
            (self.data_ptr() & 15) == 0,
            self,
            val,
            n,
            512,
        )
    return self


@triton.jit(do_not_specialize=["n"])
def _fl_nonzero_1d_kernel(inp, prefix_sum, out, n, BLOCK: tl.constexpr):
    off = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = off < n
    v = tl.load(inp + off, mask=mask, other=0).to(tl.int1)
    pos = tl.load(prefix_sum + off, mask=mask, other=0) - 1
    tl.store(out + pos, off, mask=mask & v)


def fast_nonzero_1d(inp_bool, prefix_sum, out, n):
    dev_idx = inp_bool.device.index
    direct_launch(
        _C_NONZERO_1D,
        (dev_idx, inp_bool.dtype, prefix_sum.dtype),
        _fl_nonzero_1d_kernel,
        (n + 511) // 512,
        1,
        1,
        dev_idx,
        ((inp_bool.data_ptr() | prefix_sum.data_ptr() | out.data_ptr()) & 15) == 0,
        inp_bool,
        prefix_sum,
        out,
        n,
        512,
    )


@triton.jit(do_not_specialize=["n"])
def _fl_sigmoid_kernel(x, out, n, BLOCK: tl.constexpr):
    off = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = off < n
    v = tl.load(x + off, mask, 0.0).to(tl.float32)
    tl.store(out + off, tl.sigmoid(v), mask)


def fast_sigmoid(x):
    out_dtype = x.dtype if x.is_floating_point() else torch.get_default_dtype()
    out = torch.empty(x.shape, device=x.device, dtype=out_dtype)
    n = x.numel()
    if n:
        dev_idx = x.device.index
        direct_launch(
            _C_SIGMOID,
            (dev_idx, x.dtype, out_dtype),
            _fl_sigmoid_kernel,
            (n + 511) // 512,
            1,
            1,
            dev_idx,
            ((x.data_ptr() | out.data_ptr()) & 15) == 0,
            x,
            out,
            n,
            512,
        )
    return out


@triton.jit(do_not_specialize=["n"])
def _fl_add_same_kernel(a, b, out, n, BLOCK: tl.constexpr):
    off = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = off < n
    va = tl.load(a + off, mask, 0)
    vb = tl.load(b + off, mask, 0)
    tl.store(out + off, va + vb, mask)


def fast_add_same(a, b, out=None):
    if out is None:
        out = torch.empty(a.shape, device=a.device, dtype=a.dtype)
    n = a.numel()
    if n:
        dev_idx = a.device.index
        direct_launch(
            _C_ADD_SAME,
            (dev_idx, a.dtype),
            _fl_add_same_kernel,
            (n + 1023) // 1024,
            1,
            1,
            dev_idx,
            ((a.data_ptr() | b.data_ptr() | out.data_ptr()) & 15) == 0,
            a,
            b,
            out,
            n,
            1024,
        )
    return out


@triton.jit(do_not_specialize=["n", "s"])
def _fl_add_scalar_kernel(a, s, out, n, BLOCK: tl.constexpr):
    off = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = off < n
    va = tl.load(a + off, mask, 0)
    tl.store(out + off, va + s, mask)


def fast_add_scalar(a, s, out=None):
    if out is None:
        out = torch.empty(a.shape, device=a.device, dtype=a.dtype)
    n = a.numel()
    if n:
        val = float(s) if a.is_floating_point() else int(s)
        dev_idx = a.device.index
        direct_launch(
            _C_ADD_SCALAR,
            (dev_idx, a.dtype, type(val)),
            _fl_add_scalar_kernel,
            (n + 511) // 512,
            1,
            1,
            dev_idx,
            ((a.data_ptr() | out.data_ptr()) & 15) == 0,
            a,
            val,
            out,
            n,
            512,
        )
    return out


@triton.jit(do_not_specialize=["n"])
def _fl_sub_same_kernel(a, b, out, n, BLOCK: tl.constexpr):
    off = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = off < n
    va = tl.load(a + off, mask, 0)
    vb = tl.load(b + off, mask, 0)
    tl.store(out + off, va - vb, mask)


def fast_sub_same(a, b, out=None):
    if out is None:
        out = torch.empty(a.shape, device=a.device, dtype=a.dtype)
    n = a.numel()
    if n:
        dev_idx = a.device.index
        direct_launch(
            _C_SUB_SAME,
            (dev_idx, a.dtype),
            _fl_sub_same_kernel,
            (n + 1023) // 1024,
            1,
            1,
            dev_idx,
            ((a.data_ptr() | b.data_ptr() | out.data_ptr()) & 15) == 0,
            a,
            b,
            out,
            n,
            1024,
        )
    return out


@triton.jit(do_not_specialize=["n"])
def _fl_mul_same_kernel(a, b, out, n, BLOCK: tl.constexpr):
    off = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = off < n
    va = tl.load(a + off, mask, 0)
    vb = tl.load(b + off, mask, 0)
    tl.store(out + off, va * vb, mask)


def fast_mul_same(a, b, out=None):
    if out is None:
        out = torch.empty(a.shape, device=a.device, dtype=a.dtype)
    n = a.numel()
    if n:
        dev_idx = a.device.index
        direct_launch(
            _C_MUL_SAME,
            (dev_idx, a.dtype),
            _fl_mul_same_kernel,
            (n + 1023) // 1024,
            1,
            1,
            dev_idx,
            ((a.data_ptr() | b.data_ptr() | out.data_ptr()) & 15) == 0,
            a,
            b,
            out,
            n,
            1024,
        )
    return out


@triton.jit(do_not_specialize=["rows", "cols", "sa0", "sa1", "sb0", "sb1"])
def _fl_mul_2d_bcast_kernel(
    a, b, out, rows, cols, sa0, sa1, sb0, sb1, BLOCK: tl.constexpr
):
    r = tl.program_id(0).to(tl.int64)
    c = tl.program_id(1).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = (r < rows) & (c < cols)
    va = tl.load(a + r * sa0 + c * sa1, mask, 0)
    vb = tl.load(b + r * sb0 + c * sb1, mask, 0)
    tl.store(out + r * cols + c, va * vb, mask)


def fast_mul_2d_bcast(a, b, out=None):
    rows = a.shape[0] if a.shape[0] >= b.shape[0] else b.shape[0]
    cols = a.shape[1] if a.shape[1] >= b.shape[1] else b.shape[1]
    if out is None:
        out = torch.empty((rows, cols), device=a.device, dtype=a.dtype)
    if rows and cols:
        sa0 = 0 if a.shape[0] == 1 else a.stride(0)
        sa1 = 0 if a.shape[1] == 1 else a.stride(1)
        sb0 = 0 if b.shape[0] == 1 else b.stride(0)
        sb1 = 0 if b.shape[1] == 1 else b.stride(1)
        bn = 512 if cols >= 256 else 128
        dev_idx = a.device.index
        direct_launch(
            _C_MUL_2D,
            (dev_idx, a.dtype, bn),
            _fl_mul_2d_bcast_kernel,
            rows,
            (cols + bn - 1) // bn,
            1,
            dev_idx,
            ((a.data_ptr() | b.data_ptr() | out.data_ptr()) & 15) == 0,
            a,
            b,
            out,
            rows,
            cols,
            sa0,
            sa1,
            sb0,
            sb1,
            bn,
        )
    return out


@triton.jit(do_not_specialize=["rows", "half"])
def _fl_silu_and_mul_2d_kernel(x, out, rows, half, BLOCK: tl.constexpr):
    r = tl.program_id(0).to(tl.int64)
    c = tl.program_id(1).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = (r < rows) & (c < half)
    base = r * (2 * half) + c
    a = tl.load(x + base, mask, 0.0).to(tl.float32)
    b = tl.load(x + base + half, mask, 0.0).to(tl.float32)
    tl.store(out + r * half + c, (a * tl.sigmoid(a)) * b, mask)


def fast_silu_and_mul(x):
    """Low-overhead Triton silu_and_mul for contiguous last-dim tensors."""
    last = x.shape[-1]
    d = last >> 1
    out = torch.empty((*x.shape[:-1], d), device=x.device, dtype=x.dtype)
    rows = x.numel() // last if last else 0
    if rows and d:
        bn = 512 if d >= 256 else 128
        dev_idx = x.device.index
        direct_launch(
            _C_SILU_MUL,
            (dev_idx, x.dtype, bn),
            _fl_silu_and_mul_2d_kernel,
            rows,
            (d + bn - 1) // bn,
            1,
            dev_idx,
            ((x.data_ptr() | out.data_ptr()) & 15) == 0,
            x,
            out,
            rows,
            d,
            bn,
        )
    return out


@triton.jit(do_not_specialize=["n", "s"])
def _fl_cmp_gt_scalar_kernel(a, s, out, n, BLOCK: tl.constexpr):
    off = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = off < n
    va = tl.load(a + off, mask, 0)
    tl.store(out + off, va > s, mask)


def fast_gt_scalar(a, s):
    out = torch.empty(a.shape, device=a.device, dtype=torch.bool)
    n = a.numel()
    if n:
        val = float(s) if a.is_floating_point() else int(s)
        dev_idx = a.device.index
        direct_launch(
            _C_GT_SCALAR,
            (dev_idx, a.dtype, type(val)),
            _fl_cmp_gt_scalar_kernel,
            (n + 511) // 512,
            1,
            1,
            dev_idx,
            ((a.data_ptr() | out.data_ptr()) & 15) == 0,
            a,
            val,
            out,
            n,
            512,
        )
    return out


@triton.jit(do_not_specialize=["n", "s"])
def _fl_cmp_ge_scalar_kernel(a, s, out, n, BLOCK: tl.constexpr):
    off = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = off < n
    va = tl.load(a + off, mask, 0)
    tl.store(out + off, va >= s, mask)


def fast_ge_scalar(a, s):
    out = torch.empty(a.shape, device=a.device, dtype=torch.bool)
    n = a.numel()
    if n:
        val = float(s) if a.is_floating_point() else int(s)
        dev_idx = a.device.index
        direct_launch(
            _C_GE_SCALAR,
            (dev_idx, a.dtype, type(val)),
            _fl_cmp_ge_scalar_kernel,
            (n + 511) // 512,
            1,
            1,
            dev_idx,
            ((a.data_ptr() | out.data_ptr()) & 15) == 0,
            a,
            val,
            out,
            n,
            512,
        )
    return out


@triton.jit(do_not_specialize=["n"])
def _fl_where_same_kernel(c, a, b, out, n, BLOCK: tl.constexpr):
    off = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = off < n
    vc = tl.load(c + off, mask, 0).to(tl.int1)
    va = tl.load(a + off, mask, 0)
    vb = tl.load(b + off, mask, 0)
    tl.store(out + off, tl.where(vc, va, vb), mask)


def fast_where_same(c, a, b, out=None):
    if out is None:
        out = torch.empty(a.shape, device=a.device, dtype=a.dtype)
    n = a.numel()
    if n:
        dev_idx = a.device.index
        direct_launch(
            _C_WHERE_SAME,
            (dev_idx, a.dtype),
            _fl_where_same_kernel,
            (n + 511) // 512,
            1,
            1,
            dev_idx,
            ((c.data_ptr() | a.data_ptr() | b.data_ptr() | out.data_ptr()) & 15) == 0,
            c,
            a,
            b,
            out,
            n,
            512,
        )
    return out


@triton.jit(do_not_specialize=["rows", "eps"])
def _fl_rms_norm_kernel(x, w, out, rows, eps, N: tl.constexpr, BLOCK: tl.constexpr):
    r = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    xv = tl.load(x + r * N + cols, mask, 0.0).to(tl.float32)
    wv = tl.load(w + cols, mask, 0.0).to(tl.float32)
    var = tl.sum(xv * xv / N, axis=0)
    rrms = 1.0 / tl.sqrt(var + eps)
    tl.store(out + r * N + cols, (xv * rrms * wv).to(x.dtype.element_ty), mask)


def fast_rms_norm(x, weight, eps):
    out = torch.empty_like(x)
    n = x.shape[-1]
    rows = x.numel() // n if n else 0
    if rows and n:
        block = triton.next_power_of_2(n)
        dev_idx = x.device.index
        direct_launch(
            _C_RMS_NORM,
            (dev_idx, x.dtype, n),
            _fl_rms_norm_kernel,
            rows,
            1,
            1,
            dev_idx,
            ((x.data_ptr() | weight.data_ptr() | out.data_ptr()) & 15) == 0,
            x,
            weight,
            out,
            rows,
            float(eps),
            n,
            block,
        )
    return out


@triton.jit(do_not_specialize=["rows", "eps"])
def _fl_fused_add_rms_norm_kernel(
    x, res, w, rows, eps, N: tl.constexpr, BLOCK: tl.constexpr
):
    r = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    xv = tl.load(x + r * N + cols, mask, 0.0).to(tl.float32)
    rv = tl.load(res + r * N + cols, mask, 0.0).to(tl.float32)
    h = xv + rv
    tl.store(res + r * N + cols, h.to(res.dtype.element_ty), mask)
    wv = tl.load(w + cols, mask, 0.0).to(tl.float32)
    var = tl.sum(h * h / N, axis=0)
    rrms = 1.0 / tl.sqrt(var + eps)
    tl.store(x + r * N + cols, (h * rrms * wv).to(x.dtype.element_ty), mask)


def fast_fused_add_rms_norm(x, residual, weight, eps):
    n = x.shape[-1]
    rows = x.numel() // n if n else 0
    if rows and n:
        block = triton.next_power_of_2(n)
        dev_idx = x.device.index
        direct_launch(
            _C_FUSED_ADD_RMS,
            (dev_idx, x.dtype, n),
            _fl_fused_add_rms_norm_kernel,
            rows,
            1,
            1,
            dev_idx,
            ((x.data_ptr() | residual.data_ptr() | weight.data_ptr()) & 15) == 0,
            x,
            residual,
            weight,
            rows,
            float(eps),
            n,
            block,
        )
    return x, residual


@triton.jit(do_not_specialize=["n0", "n1"])
def _fl_cat2_dim0_kernel(a, b, out, n0, n1, BLOCK: tl.constexpr):
    off = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    total = n0 + n1
    mask = off < total
    from_a = off < n0
    va = tl.load(a + off, from_a, 0)
    vb = tl.load(b + (off - n0), mask & ~from_a, 0)
    tl.store(out + off, tl.where(from_a, va, vb), mask)


def fast_cat2_dim0(a, b):
    out = torch.empty(
        (a.shape[0] + b.shape[0], *a.shape[1:]), device=a.device, dtype=a.dtype
    )
    n0 = a.numel()
    n1 = b.numel()
    total = n0 + n1
    if total:
        dev_idx = a.device.index
        direct_launch(
            _C_CAT2_DIM0,
            (dev_idx, a.dtype),
            _fl_cat2_dim0_kernel,
            (total + 1023) // 1024,
            1,
            1,
            dev_idx,
            ((a.data_ptr() | b.data_ptr() | out.data_ptr()) & 15) == 0,
            a,
            b,
            out,
            n0,
            n1,
            1024,
        )
    return out


@triton.jit(do_not_specialize=["rows", "c0", "c1"])
def _fl_cat2_lastdim_kernel(a, b, out, rows, c0, c1, BLOCK: tl.constexpr):
    r = tl.program_id(0).to(tl.int64)
    c = tl.program_id(1).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    tot = c0 + c1
    mask = (r < rows) & (c < tot)
    from_a = c < c0
    va = tl.load(a + r * c0 + c, mask & from_a, 0)
    vb = tl.load(b + r * c1 + (c - c0), mask & ~from_a, 0)
    tl.store(out + r * tot + c, tl.where(from_a, va, vb), mask)


def fast_cat2_lastdim(a, b):
    c0 = a.shape[-1]
    c1 = b.shape[-1]
    tot = c0 + c1
    out = torch.empty((*a.shape[:-1], tot), device=a.device, dtype=a.dtype)
    rows = a.numel() // c0 if c0 else (b.numel() // c1 if c1 else 0)
    if rows and tot:
        bn = 512 if tot >= 256 else 128
        dev_idx = a.device.index
        direct_launch(
            _C_CAT2_LAST,
            (dev_idx, a.dtype, bn),
            _fl_cat2_lastdim_kernel,
            rows,
            (tot + bn - 1) // bn,
            1,
            dev_idx,
            ((a.data_ptr() | b.data_ptr() | out.data_ptr()) & 15) == 0,
            a,
            b,
            out,
            rows,
            c0,
            c1,
            bn,
        )
    return out
