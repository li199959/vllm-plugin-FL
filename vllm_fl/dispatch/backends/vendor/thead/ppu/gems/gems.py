# Copyright (c) 2026 BAAI. All rights reserved.

"""FlagGems integration on T-Head PPU builds.

Registers FlagGems / fast PPU Triton implementations for ``rms_norm`` and
``silu_and_mul`` under ``default.flagos``, applies runtime FlagGems and vLLM
operator hooks, and enables scoped ATen overrides per worker process.
"""

from __future__ import annotations

import inspect
import json
import logging
import os
from pathlib import Path

import torch

from vllm_fl.dispatch.logger_manager import get_logger
from vllm_fl.ppu_platform import rms_norm as ppu_norm, silu_and_mul as ppu_silu

logger = get_logger(__name__)

MIN_ROWS = int(os.getenv("FL_GEMS_MIN_ROWS", "0"))
_PPU_HY4 = os.environ.get("FL_PPU_HY4") == "1"
_FAST_INDEX = os.getenv("FL_FAST_INDEX") == "1"

_FG_RMS = None
_FG_ADD_RMS = None
_FG_SILU = None
_FAST_SILU_FN = None
_FAST_RMS_FN = None
_FAST_ADD_RMS_FN = None
_FAST_LOG_INSTALLED = False

_DEFAULT_ATEN_INCLUDE = (
    "add,mul,sub,div,neg,abs,sigmoid,silu,exp,rsqrt,cos,sin,tanh,clamp,"
    "where,eq,ne,lt,gt,ge,le,logical_and,logical_not,bitwise_and,bitwise_or,"
    "maximum,minimum,pow"
)


def _load_gems_ops() -> None:
    global _FG_RMS, _FG_ADD_RMS, _FG_SILU
    if _FG_RMS is None:
        import flag_gems
        import flaggems_vllm

        _FG_RMS = flag_gems.rms_norm
        _FG_ADD_RMS = flaggems_vllm.fused_add_rms_norm
        _FG_SILU = flaggems_vllm.silu_and_mul


def _load_fast_ops() -> None:
    global _FAST_SILU_FN, _FAST_RMS_FN, _FAST_ADD_RMS_FN
    if _FAST_SILU_FN is None:
        from .ppu_index import (
            fast_fused_add_rms_norm,
            fast_rms_norm,
            fast_silu_and_mul,
        )

        _FAST_SILU_FN = fast_silu_and_mul
        _FAST_RMS_FN = fast_rms_norm
        _FAST_ADD_RMS_FN = fast_fused_add_rms_norm


def _install_fast_log_once() -> None:
    """Skip Python logging._log/findCaller overhead after first call per (logger, msg).

    FlagGems' ``LogOncePerLocationFilter`` sits on the ``FileHandler``, so every
    ATen op call otherwise runs ``findCaller()`` + ``LogRecord`` allocation
    (~10-12 us/call) before discarding. This preserves the exact
    ``[DEBUG] flag_gems.<mod>.<fn>: <msg>`` lines written to ``pid*.log``.
    """
    global _FAST_LOG_INSTALLED
    if _FAST_LOG_INSTALLED:
        return
    _FAST_LOG_INSTALLED = True
    def wrap(debug):
        seen: set[str] = set()

        def fast_debug(msg, *args, **kwargs):
            if not args and not kwargs and isinstance(msg, str):
                if msg in seen:
                    return
                seen.add(msg)
            return debug(msg, *args, stacklevel=kwargs.pop("stacklevel", 1) + 1, **kwargs)

        return fast_debug

    for name, logger in list(logging.Logger.manager.loggerDict.items()):
        if isinstance(logger, logging.Logger) and name.partition(".")[0] in (
            "flag_gems", "flaggems_vllm"
        ):
            logger.debug = wrap(logger.debug)


def rms_norm(layer, x, residual=None):
    if MIN_ROWS and x.numel() < MIN_ROWS * x.shape[-1]:
        return ppu_norm(layer, x, residual)

    if (
        _PPU_HY4
        and residual is None
        and x.ndim == 2
        and layer.pass_weight
        and layer.variance_size_override is None
        and x.dtype == layer.weight.dtype == torch.bfloat16
        and not x.is_contiguous()
    ):
        x = x.contiguous()
    if (
        layer.variance_size_override is not None
        or not layer.pass_weight
        or x.dtype != layer.weight.dtype
        or not x.is_contiguous()
        or (
            residual is not None
            and (
                not layer.pass_weight_add
                or residual.dtype != x.dtype
                or not residual.is_contiguous()
            )
        )
    ):
        return ppu_norm(layer, x, residual)

    if (
        _FAST_INDEX
        and x.is_cuda
        and x.shape[-1] <= 16384
        and x.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and layer.weight.data.is_contiguous()
        and x.numel() < 2**31
    ):
        if _FAST_RMS_FN is None:
            _load_fast_ops()
        if residual is None:
            return _FAST_RMS_FN(x, layer.weight.data, layer.variance_epsilon)
        return _FAST_ADD_RMS_FN(x, residual, layer.weight.data, layer.variance_epsilon)

    if _FG_RMS is None:
        _load_gems_ops()
    if residual is None:
        return _FG_RMS(x, (x.shape[-1],), layer.weight.data, layer.variance_epsilon)
    return _FG_ADD_RMS(
        x, residual, (x.shape[-1],), layer.weight.data, layer.variance_epsilon
    )


def silu_and_mul(layer, x):
    if MIN_ROWS and x.numel() < MIN_ROWS * x.shape[-1]:
        return ppu_silu(layer, x)
    if (
        _FAST_INDEX
        and x.is_cuda
        and x.is_contiguous()
        and x.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and x.shape[-1] % 2 == 0
        and x.numel() < 2**31
    ):
        if _FAST_SILU_FN is None:
            _load_fast_ops()
        return _FAST_SILU_FN(x)
    if _FG_SILU is None:
        _load_gems_ops()

    d = x.shape[-1] // 2
    return _FG_SILU(x[..., :d], x[..., d:])


def register(registry) -> None:
    from vllm_fl.dispatch import BackendImplKind, OpImpl

    for fn in (rms_norm, silu_and_mul):
        registry.register_impl(
            OpImpl(
                op_name=fn.__name__,
                impl_id="default.flagos",
                kind=BackendImplKind.DEFAULT,
                fn=fn,
            )
        )


def initialize_worker() -> None:
    import flag_gems
    import flaggems_vllm

    from .patches import patch_flaggems_ops

    if (flag_gems.vendor_name, flaggems_vllm.vendor_name) != ("thead", "thead"):
        raise RuntimeError("Both Gems runtimes must detect thead")

    patch_flaggems_ops()

    if os.environ.get("FL_PPU_MIMO") == "1":
        from . import ppu_ops

        ppu_ops.install()
    if os.environ.get("FL_SMALL_MM") == "1":
        from .ppu_mm import register_mm

        register_mm()
    if os.environ.get("FL_Q_ROUTE") == "1":
        from . import qwen_route

        qwen_route.install()
    if os.environ.get("FL_PPU_HY4") == "1":
        from . import hy4_ops

        hy4_ops.install()
        if os.getenv("FL_HY_ROUTE") == "1":
            from . import ppu_ops

            ppu_ops.install(route_only=True)

    base = os.getenv("FL_GEMS_AUDIT")
    stem = Path(base) / f"pid{os.getpid()}" if base else None
    include = [
        op.strip()
        for op in os.getenv("FL_GEMS_ATEN", _DEFAULT_ATEN_INCLUDE).split(",")
        if op.strip()
    ]
    flag_gems.only_enable(
        include=include,
        record=bool(stem),
        once=True,
        path=str(stem) + ".log" if stem else None,
    )
    if not flag_gems.all_registered_keys():
        raise RuntimeError("Empty FlagGems ATen registry")
    logger.info("FL_GEMS_ATEN %s %s", os.getpid(), flag_gems.all_registered_keys())

    if stem:
        from flag_gems.logging_utils import LogOncePerLocationFilter

        log = logging.getLogger("flaggems_vllm")
        handler = logging.FileHandler(str(stem) + ".fused.log")
        handler.addFilter(LogOncePerLocationFilter())
        handler.setFormatter(
            logging.Formatter("[%(levelname)s] %(name)s.%(funcName)s: %(message)s")
        )
        log.addHandler(handler)
        log.setLevel(logging.DEBUG)
        log.propagate = False
        if os.getenv("FL_FAST_INDEX") == "1":
            _install_fast_log_once()
        table = []
        for entry in flag_gems.current_work_registrar.config:
            key, fn = entry[:2]
            if key in flag_gems.all_registered_keys():
                table.append(
                    dict(
                        aten_key=key,
                        implementation=fn.__name__,
                        module=fn.__module__,
                        source=inspect.getsourcefile(inspect.unwrap(fn)),
                    )
                )
        stem.with_suffix(".json").write_text(
            json.dumps(dict(pid=os.getpid(), registered_aten=table))
        )


def hook_worker() -> None:
    from vllm.v1.worker.gpu_worker import Worker

    if getattr(Worker, "_fl_ppu_gems_hooked", False):
        return

    old = Worker.init_device

    def init_device(self, *args, **kwargs):
        result = old(self, *args, **kwargs)
        initialize_worker()
        return result

    Worker.init_device = init_device
    Worker._fl_ppu_gems_hooked = True
