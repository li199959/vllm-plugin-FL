# Copyright (c) 2026 BAAI. All rights reserved.

"""Runtime patches for FlagGems and vLLM call sites on T-Head PPU (PPU).

All hooks are idempotent, gated by explicit environment variables, and applied
at runtime during worker initialization rather than mutating installed
``site-packages`` files at Docker build time.
"""

from __future__ import annotations

import functools
import importlib
import inspect
import os

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

_FLAGGEMS_PATCHED = False


def _is_inner_contiguous(tensor: torch.Tensor) -> bool:
    """Return True if dimensions ``[1:]`` of a 2D+ tensor are contiguous."""
    expected = 1
    for dim in range(tensor.ndim - 1, 0, -1):
        if tensor.shape[dim] > 1 and tensor.stride(dim) != expected:
            return False
        expected *= tensor.shape[dim]
    return True


def _patch_triton37_libentry() -> None:
    """Enable complete launch signature handling for PPU Triton 3.7 in LibEntry.

    FlagGems / FlagGems-vLLM builds that check ``3 <= minor_version <= 6`` miss
    the PPU Triton 3.7 backend, which still requires the complete launch
    signature. Clamping the module-level ``minor_version`` from 7 to 6 restores
    that path without modifying installed files.
    """
    import triton

    parts = triton.__version__.split(".")
    if len(parts) < 2 or parts[0] != "3" or parts[1] != "7":
        return

    for mod_name in ("flag_gems.utils.libentry", "flaggems_vllm.utils.libentry"):
        try:
            mod = importlib.import_module(mod_name)
        except ImportError:
            continue
        if getattr(mod, "major_version", None) != 3 or getattr(mod, "minor_version", None) != 7:
            continue
        lib_entry_cls = getattr(mod, "LibEntry", None)
        if lib_entry_cls is None:
            continue
        try:
            src = inspect.getsource(lib_entry_cls.run)
        except (OSError, TypeError):
            src = ""
        if "3 <= minor_version <= 6" in src:
            mod.minor_version = 6
            logger.debug("Applied Triton 3.7 LibEntry launch-signature shim on %s", mod_name)


def _mark_do_not_specialize(kernel_obj, param_names: tuple[str, ...]) -> None:
    """Mark scalar parameters as ``do_not_specialize`` on a Triton JIT kernel."""
    target = kernel_obj
    lib_entry = None
    if hasattr(target, "jit_function"):
        lib_entry = target
        target = target.jit_function
    elif hasattr(target, "fn") and hasattr(target.fn, "params"):
        target = target.fn

    params = getattr(target, "params", None)
    if params is None:
        return

    dns = list(getattr(target, "do_not_specialize", []) or [])
    dns_indices = set()
    for p in params:
        if p.name in param_names:
            p.do_not_specialize = True
            dns_indices.add(p.num)
            if p.name not in dns:
                dns.append(p.name)
    target.do_not_specialize = dns

    if lib_entry is not None and hasattr(lib_entry, "do_not_specialize_indices"):
        cur = set(lib_entry.do_not_specialize_indices)
        cur.update(dns_indices)
        lib_entry.do_not_specialize_indices = cur
        if hasattr(lib_entry, "specialize_indices"):
            lib_entry.specialize_indices = [
                idx for idx in lib_entry.specialize_indices if idx not in dns_indices
            ]


def _set_flaggems_override(flag_gems, op_mod, attr_name: str, wrapper) -> None:
    """Install a live override picked up by ``GeneralOpRegistrar``."""
    setattr(op_mod, attr_name, wrapper)
    if hasattr(flag_gems, attr_name):
        setattr(flag_gems, attr_name, wrapper)


def patch_flaggems_ops() -> None:
    """Install PPU Triton fast paths on FlagGems before ``only_enable()``.

    Overrides are attached to ``flag_gems`` attributes so ``GeneralOpRegistrar``
    resolves them natively when registering ATen dispatch entries.
    """
    global _FLAGGEMS_PATCHED
    if _FLAGGEMS_PATCHED:
        return
    _FLAGGEMS_PATCHED = True

    _patch_triton37_libentry()

    import flag_gems
    import triton

    from . import ppu_index

    # Prevent dynamic integer specialization storms in radix sort / cumsum.
    try:
        mod_sort = importlib.import_module("flag_gems.ops.sort")
        _mark_do_not_specialize(
            mod_sort.compute_global_hist_kernel,
            ("num_passes", "m", "n", "tiles_n_per_cta"),
        )
        _mark_do_not_specialize(
            mod_sort.sweep,
            ("n_passes", "pass_id", "bit_offset", "m", "N", "OUT_N"),
        )
    except Exception as exc:
        logger.debug("Skipped sort do_not_specialize patch: %s", exc)

    try:
        mod_cumsum = importlib.import_module("flag_gems.ops.cumsum")
        _mark_do_not_specialize(mod_cumsum.reduce_then_scan_root_scan_kernel_row, ("N",))
        _mark_do_not_specialize(
            mod_cumsum.reduce_then_scan_block_sum_kernel_row,
            ("N", "tiles_per_cta"),
        )
        _mark_do_not_specialize(
            mod_cumsum.reduce_then_scan_block_scan_kernel_row,
            ("N", "num_tiles_n", "tiles_per_cta"),
        )
    except Exception as exc:
        logger.debug("Skipped cumsum do_not_specialize patch: %s", exc)

    fast_idx = os.getenv("FL_FAST_INDEX") == "1"

    # Limit mul_broadcast autotune pool when fast path is enabled.
    if fast_idx:
        try:
            mod_mul = importlib.import_module("flag_gems.ops.mul")
            kernel = getattr(mod_mul, "mul_broadcast_2d_kernel", None)
            tuner = getattr(kernel, "fn", None)
            if tuner is not None and hasattr(tuner, "configs"):
                tuner.configs = [
                    triton.Config({"BLOCK_SIZE": 512}, num_warps=4, num_stages=3),
                ]
        except Exception as exc:
            logger.debug("Skipped mul_broadcast autotune config patch: %s", exc)

    # 1. copy_ (optional cast-only mode)
    try:
        mod_copy = importlib.import_module("flag_gems.ops.copy")
        orig_copy = mod_copy.copy_
        fallback_keyset = getattr(mod_copy, "_FALLBACK_KEYSET", None)

        @functools.wraps(orig_copy)
        def copy_(dst: torch.Tensor, src: torch.Tensor, non_blocking: bool = False):
            if (
                os.getenv("FL_COPY_CAST") == "1"
                and fallback_keyset is not None
                and isinstance(src, torch.Tensor)
                and (
                    dst.dtype == src.dtype
                    or not src.is_cuda
                    or dst.device != src.device
                    or not dst.is_contiguous()
                    or not src.is_contiguous()
                )
            ):
                return torch.ops.aten.copy_.default.redispatch(
                    fallback_keyset, dst, src, non_blocking
                )
            return orig_copy(dst, src, non_blocking)

        _set_flaggems_override(flag_gems, mod_copy, "copy_", copy_)
    except Exception as exc:
        logger.debug("Skipped FlagGems copy_ fast path: %s", exc)

    # 2. index_select (contiguous + inner-contiguous dim=0)
    try:
        mod_is = importlib.import_module("flag_gems.ops.index_select")
        orig_is = mod_is.index_select
        is_log = mod_is.logger

        @functools.wraps(orig_is)
        def index_select(inp, dim, index):
            if os.getenv("FL_DENSE_SELECT") == "1":
                dim_norm = dim if dim >= 0 else dim + inp.ndim
                if (
                    index.is_contiguous()
                    and inp.ndim >= 1
                    and inp.shape[dim_norm] >= 1
                    and inp.numel() < 2**31
                    and inp.device == index.device
                    and index.dtype in (torch.int32, torch.int64)
                    and inp.numel() // inp.shape[dim_norm] * index.numel() < 2**31
                ):
                    if inp.is_contiguous():
                        is_log.debug("GEMS INDEX_SELECT")
                        return ppu_index.dense_select(inp, dim_norm, index)
                    if (
                        dim_norm == 0
                        and inp.is_cuda
                        and inp.ndim >= 2
                        and _is_inner_contiguous(inp)
                    ):
                        is_log.debug("GEMS INDEX_SELECT")
                        return ppu_index.strided_select_dim0(inp, index)
            return orig_is(inp, dim, index)

        _set_flaggems_override(flag_gems, mod_is, "index_select", index_select)
    except Exception as exc:
        logger.debug("Skipped FlagGems index_select fast path: %s", exc)

    # 3. index_copy_ (T-Head backend override)
    try:
        mod_ic = importlib.import_module("flag_gems.runtime.backend._thead.ops.index_copy_")
        orig_ic = mod_ic.index_copy_
        ic_log = mod_ic.logger

        @functools.wraps(orig_ic)
        def index_copy_(inp, dim, index, src):
            dim_norm = dim % inp.ndim
            if (
                os.getenv("FL_FAST_INDEX") == "1"
                and dim_norm == 0
                and inp.is_cuda
                and src.is_cuda
                and index.is_cuda
                and index.is_contiguous()
                and index.ndim == 1
                and inp.dtype == src.dtype
                and inp.ndim == src.ndim
                and inp.ndim >= 2
                and src.shape[0] == index.numel()
                and inp.shape[1:] == src.shape[1:]
                and inp.numel() < 2**31
                and src.numel() < 2**31
                and index.dtype in (torch.int32, torch.int64)
                and _is_inner_contiguous(inp)
                and _is_inner_contiguous(src)
            ):
                ic_log.debug("GEMS_HEAD INDEX_COPY_")
                return ppu_index.fast_index_copy_dim0_(inp, index, src)
            return orig_ic(inp, dim, index, src)

        _set_flaggems_override(flag_gems, mod_ic, "index_copy_", index_copy_)
    except Exception as exc:
        logger.debug("Skipped FlagGems index_copy_ fast path: %s", exc)

    # 4. index (CPU bool mask nonzero + contiguous dim-0 direct gather)
    try:
        mod_idx = importlib.import_module("flag_gems.ops.index")
        orig_idx = mod_idx.index
        idx_log = mod_idx.logger
        if fast_idx and hasattr(mod_idx, "_linearized_adjacent_index_configs"):
            mod_idx._linearized_adjacent_index_configs = lambda *a, **k: []

        @functools.wraps(orig_idx)
        def index(inp, indices):
            if os.getenv("FL_FAST_INDEX") != "1" or not indices:
                return orig_idx(inp, indices)

            proc = []
            for idx in indices:
                if idx is None:
                    proc.append(None)
                elif idx.dtype in (torch.bool, torch.int8) and not idx.is_cuda and inp.is_cuda:
                    k = len(proc)
                    if k + idx.ndim > inp.ndim:
                        raise IndexError(
                            f"too many indices for tensor of dimension {inp.ndim}"
                        )
                    for j in range(idx.ndim):
                        if idx.shape[j] != inp.shape[k + j]:
                            raise IndexError(
                                f"The shape of the mask {idx.shape} does not match "
                                f"the shape of the indexed tensor {inp.shape} at dim {k + j}"
                            )
                    nz = idx.nonzero()
                    for j in range(idx.ndim):
                        proc.append(nz.select(1, j).to(inp.device, non_blocking=True))
                elif idx.device != inp.device:
                    proc.append(idx.to(inp.device, non_blocking=True))
                else:
                    proc.append(idx)

            if (
                inp.is_contiguous()
                and inp.is_cuda
                and len(proc) >= 1
                and proc[0] is not None
                and all(x is None for x in proc[1:])
                and proc[0].is_cuda
                and proc[0].device == inp.device
                and proc[0].dtype in (torch.int32, torch.int64)
            ):
                idx_log.debug("GEMS INDEX")
                return ppu_index.dense_index_dim0(inp, proc[0])

            return orig_idx(inp, proc)

        _set_flaggems_override(flag_gems, mod_idx, "index", index)
    except Exception as exc:
        logger.debug("Skipped FlagGems index fast path: %s", exc)

    # 5. fill_scalar_
    try:
        mod_fill = importlib.import_module("flag_gems.ops.fill")
        orig_fill = mod_fill.fill_scalar_
        fill_log = mod_fill.logger

        @functools.wraps(orig_fill)
        def fill_scalar_(self, value):
            if (
                os.getenv("FL_FAST_INDEX") == "1"
                and self.is_cuda
                and self.is_contiguous()
                and not self.is_complex()
                and self.numel() < 2**31
            ):
                fill_log.debug("GEMS FILL_SCALAR_")
                return ppu_index.fast_fill_scalar_(self, value)
            return orig_fill(self, value)

        _set_flaggems_override(flag_gems, mod_fill, "fill_scalar_", fill_scalar_)
    except Exception as exc:
        logger.debug("Skipped FlagGems fill_scalar_ fast path: %s", exc)

    # 6. nonzero (1D CUDA fast path)
    try:
        mod_nz = importlib.import_module("flag_gems.ops.nonzero")
        orig_nz = mod_nz.nonzero
        nz_log = mod_nz.logger

        @functools.wraps(orig_nz)
        def nonzero(inp, *, as_tuple=False):
            if os.getenv("FL_FAST_INDEX") == "1" and inp.is_cuda and inp.ndim == 1:
                nz_log.debug("GEMS NONZERO")
                inp_view = inp.contiguous()
                n_elements = inp_view.numel()
                inp_bool = inp_view if inp_view.dtype == torch.bool else (inp_view != 0)
                prefix_sum = inp_bool.cumsum(axis=0)
                out = torch.empty(n_elements, 1, dtype=torch.int64, device=inp.device)
                if n_elements:
                    ppu_index.fast_nonzero_1d(inp_bool, prefix_sum, out, n_elements)
                    num_nonzeros = prefix_sum[n_elements - 1].item()
                    out = out[0:num_nonzeros]
                return torch.unbind(out, dim=1) if as_tuple else out
            return orig_nz(inp, as_tuple=as_tuple)

        _set_flaggems_override(flag_gems, mod_nz, "nonzero", nonzero)
    except Exception as exc:
        logger.debug("Skipped FlagGems nonzero fast path: %s", exc)

    # 7. mul (same-shape, 2D broadcast, and strided BF16 scalar row-scale)
    try:
        mod_mul = importlib.import_module("flag_gems.ops.mul")
        orig_mul = mod_mul.mul
        mul_log = mod_mul.logger
        _elem_dtypes = (
            torch.bfloat16,
            torch.float16,
            torch.float32,
            torch.int32,
            torch.int64,
        )

        @functools.wraps(orig_mul)
        def mul(A, B, *, out=None):
            if (
                os.getenv("FL_FAST_INDEX") == "1"
                and isinstance(A, torch.Tensor)
                and isinstance(B, torch.Tensor)
                and A.is_cuda
                and B.is_cuda
                and A.device == B.device
                and A.dtype == B.dtype
                and A.dtype in _elem_dtypes
                and (
                    out is None
                    or (out.is_cuda and out.is_contiguous() and out.dtype == A.dtype)
                )
            ):
                if (
                    A.shape == B.shape
                    and A.is_contiguous()
                    and B.is_contiguous()
                    and A.numel() < 2**31
                    and (out is None or out.shape == A.shape)
                ):
                    mul_log.debug("GEMS MUL")
                    return ppu_index.fast_mul_same(A, B, out=out)
                if (
                    A.ndim == 2
                    and B.ndim == 2
                    and (A.shape[0] == B.shape[0] or A.shape[0] == 1 or B.shape[0] == 1)
                    and (A.shape[1] == B.shape[1] or A.shape[1] == 1 or B.shape[1] == 1)
                ):
                    r = max(A.shape[0], B.shape[0])
                    c = max(A.shape[1], B.shape[1])
                    if r * c < 2**31 and (out is None or out.shape == (r, c)):
                        mul_log.debug("GEMS MUL")
                        return ppu_index.fast_mul_2d_bcast(A, B, out=out)
            if (
                isinstance(A, torch.Tensor)
                and A.is_cuda
                and A.ndim == 2
                and A.dtype == torch.bfloat16
                and A.stride(1) == 1
                and not A.is_contiguous()
                and out is None
                and isinstance(B, float)
            ):
                mul_log.debug("GEMS MUL")
                return ppu_index.scale_rows(A, B)
            return orig_mul(A, B, out=out)

        _set_flaggems_override(flag_gems, mod_mul, "mul", mul)
    except Exception as exc:
        logger.debug("Skipped FlagGems mul fast path: %s", exc)

    # 8. sigmoid
    try:
        mod_sig = importlib.import_module("flag_gems.ops.sigmoid")
        orig_sig = mod_sig.sigmoid
        sig_log = mod_sig.logger

        @functools.wraps(orig_sig)
        def sigmoid(self):
            if (
                os.getenv("FL_FAST_INDEX") == "1"
                and self.is_cuda
                and self.is_contiguous()
                and not self.is_complex()
                and self.numel() < 2**31
            ):
                sig_log.debug("GEMS SIGMOID_FORWARD")
                return ppu_index.fast_sigmoid(self)
            return orig_sig(self)

        _set_flaggems_override(flag_gems, mod_sig, "sigmoid", sigmoid)
    except Exception as exc:
        logger.debug("Skipped FlagGems sigmoid fast path: %s", exc)

    # 9. add
    try:
        mod_add = importlib.import_module("flag_gems.ops.add")
        orig_add = mod_add.add
        add_log = mod_add.logger

        @functools.wraps(orig_add)
        def add(A, B, *, alpha=1):
            if alpha == 1 and os.getenv("FL_FAST_INDEX") == "1":
                if (
                    isinstance(A, torch.Tensor)
                    and isinstance(B, torch.Tensor)
                    and A.is_cuda
                    and B.is_cuda
                    and A.shape == B.shape
                    and A.dtype == B.dtype
                    and A.is_contiguous()
                    and B.is_contiguous()
                    and A.dtype
                    in (
                        torch.bfloat16,
                        torch.float16,
                        torch.float32,
                        torch.int32,
                        torch.int64,
                    )
                    and A.numel() < 2**31
                ):
                    if B.device != A.device:
                        B = B.to(A.device)
                    add_log.debug("GEMS ADD")
                    return ppu_index.fast_add_same(A, B)
                if (
                    isinstance(A, torch.Tensor)
                    and not isinstance(B, torch.Tensor)
                    and A.is_cuda
                    and A.is_contiguous()
                    and isinstance(B, (int, float))
                    and not isinstance(B, bool)
                    and (
                        (
                            A.is_floating_point()
                            and A.dtype in (torch.bfloat16, torch.float16, torch.float32)
                        )
                        or (isinstance(B, int) and A.dtype in (torch.int32, torch.int64))
                    )
                    and A.numel() < 2**31
                ):
                    add_log.debug("GEMS ADD")
                    return ppu_index.fast_add_scalar(A, B)
            return orig_add(A, B, alpha=alpha)

        _set_flaggems_override(flag_gems, mod_add, "add", add)
    except Exception as exc:
        logger.debug("Skipped FlagGems add fast path: %s", exc)

    # 10. sub
    try:
        mod_sub = importlib.import_module("flag_gems.ops.sub")
        orig_sub = mod_sub.sub
        sub_log = mod_sub.logger

        @functools.wraps(orig_sub)
        def sub(A, B, *, alpha=1):
            if (
                alpha == 1
                and os.getenv("FL_FAST_INDEX") == "1"
                and isinstance(A, torch.Tensor)
                and isinstance(B, torch.Tensor)
                and A.is_cuda
                and B.is_cuda
                and A.device == B.device
                and A.shape == B.shape
                and A.dtype == B.dtype
                and A.is_contiguous()
                and B.is_contiguous()
                and A.dtype
                in (
                    torch.bfloat16,
                    torch.float16,
                    torch.float32,
                    torch.int32,
                    torch.int64,
                )
                and A.numel() < 2**31
            ):
                sub_log.debug("GEMS SUB")
                return ppu_index.fast_sub_same(A, B)
            return orig_sub(A, B, alpha=alpha)

        _set_flaggems_override(flag_gems, mod_sub, "sub", sub)
    except Exception as exc:
        logger.debug("Skipped FlagGems sub fast path: %s", exc)

    # 11. where_self_out
    try:
        mod_where = importlib.import_module("flag_gems.ops.where")
        orig_where = mod_where.where_self_out
        where_log = mod_where.logger

        @functools.wraps(orig_where)
        def where_self_out(condition, self, other, out=None):
            if (
                os.getenv("FL_FAST_INDEX") == "1"
                and isinstance(condition, torch.Tensor)
                and isinstance(self, torch.Tensor)
                and isinstance(other, torch.Tensor)
                and condition.is_cuda
                and self.is_cuda
                and other.is_cuda
                and condition.device == self.device == other.device
                and condition.dtype == torch.bool
                and self.dtype == other.dtype
                and condition.shape == self.shape == other.shape
                and condition.is_contiguous()
                and self.is_contiguous()
                and other.is_contiguous()
                and not self.is_complex()
                and self.numel() < 2**31
                and (
                    out is None
                    or (
                        out.is_cuda
                        and out.is_contiguous()
                        and out.dtype == self.dtype
                        and out.shape == self.shape
                    )
                )
            ):
                where_log.debug("GEMS WHERE_SELF_OUT")
                return ppu_index.fast_where_same(condition, self, other, out=out)
            return orig_where(condition, self, other, out=out)

        _set_flaggems_override(flag_gems, mod_where, "where_self_out", where_self_out)
    except Exception as exc:
        logger.debug("Skipped FlagGems where_self_out fast path: %s", exc)

    # 12. gt_scalar
    try:
        mod_gt = importlib.import_module("flag_gems.ops.gt")
        orig_gt = mod_gt.gt_scalar
        gt_log = mod_gt.logger

        @functools.wraps(orig_gt)
        def gt_scalar(A, B):
            if (
                os.getenv("FL_FAST_INDEX") == "1"
                and isinstance(A, torch.Tensor)
                and A.is_cuda
                and A.is_contiguous()
                and isinstance(B, (int, float))
                and not isinstance(B, bool)
                and (
                    (
                        A.is_floating_point()
                        and A.dtype in (torch.bfloat16, torch.float16, torch.float32)
                    )
                    or (isinstance(B, int) and A.dtype in (torch.int32, torch.int64))
                )
                and A.numel() < 2**31
            ):
                gt_log.debug("GEMS GT_SCALAR")
                return ppu_index.fast_gt_scalar(A, B)
            return orig_gt(A, B)

        _set_flaggems_override(flag_gems, mod_gt, "gt_scalar", gt_scalar)
    except Exception as exc:
        logger.debug("Skipped FlagGems gt_scalar fast path: %s", exc)

    # 13. ge_scalar
    try:
        mod_ge = importlib.import_module("flag_gems.ops.ge")
        orig_ge = mod_ge.ge_scalar
        ge_log = mod_ge.logger

        @functools.wraps(orig_ge)
        def ge_scalar(A, B):
            if (
                os.getenv("FL_FAST_INDEX") == "1"
                and isinstance(A, torch.Tensor)
                and A.is_cuda
                and A.is_contiguous()
                and isinstance(B, (int, float))
                and not isinstance(B, bool)
                and (
                    (
                        A.is_floating_point()
                        and A.dtype in (torch.bfloat16, torch.float16, torch.float32)
                    )
                    or (isinstance(B, int) and A.dtype in (torch.int32, torch.int64))
                )
                and A.numel() < 2**31
            ):
                ge_log.debug("GEMS GE_SCALAR")
                return ppu_index.fast_ge_scalar(A, B)
            return orig_ge(A, B)

        _set_flaggems_override(flag_gems, mod_ge, "ge_scalar", ge_scalar)
    except Exception as exc:
        logger.debug("Skipped FlagGems ge_scalar fast path: %s", exc)

    # 14. cat (2-tensor contiguous dim=0 / last-dim)
    try:
        mod_cat = importlib.import_module("flag_gems.ops.cat")
        orig_cat = mod_cat.cat
        cat_log = mod_cat.logger

        @functools.wraps(orig_cat)
        def cat(A, dim=0):
            tensors = list(A)
            if (
                os.getenv("FL_FAST_INDEX") == "1"
                and len(tensors) == 2
                and isinstance(tensors[0], torch.Tensor)
                and isinstance(tensors[1], torch.Tensor)
            ):
                a, b = tensors[0], tensors[1]
                if (
                    a.is_cuda
                    and b.is_cuda
                    and a.device == b.device
                    and a.dtype == b.dtype
                    and a.ndim == b.ndim
                    and a.ndim >= 1
                    and a.is_contiguous()
                    and b.is_contiguous()
                    and not a.is_complex()
                    and a.numel() + b.numel() < 2**31
                ):
                    dim_norm = dim if dim >= 0 else dim + a.ndim
                    if dim_norm == 0 and a.shape[1:] == b.shape[1:]:
                        cat_log.debug("GEMS CAT")
                        return ppu_index.fast_cat2_dim0(a, b)
                    if dim_norm == a.ndim - 1 and a.shape[:-1] == b.shape[:-1]:
                        cat_log.debug("GEMS CAT")
                        return ppu_index.fast_cat2_lastdim(a, b)
            return orig_cat(tensors, dim=dim)

        _set_flaggems_override(flag_gems, mod_cat, "cat", cat)
    except Exception as exc:
        logger.debug("Skipped FlagGems cat fast path: %s", exc)


def register_diffkv_backend() -> None:
    """Register only when a PPU DiffKV path was explicitly requested."""
    if not any(os.getenv(k) == "1" for k in (
        "FL_MIMO_FAST_ATTN", "FL_MIMO_TILE", "FL_MIMO_PREFILL"
    )):
        return
    from vllm.v1.attention.backends.registry import (
        AttentionBackendEnum,
        register_backend,
    )

    backend = AttentionBackendEnum.TRITON_ATTN_DIFFKV
    path = f"{__package__}.diffkv.PPUDiffKVBackend"
    if backend.is_overridden():
        if backend.get_path() != path:
            raise RuntimeError("Another plugin already registered TRITON_ATTN_DIFFKV")
        return
    register_backend(backend, path)
