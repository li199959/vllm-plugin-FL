# Copyright (c) 2026 BAAI. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Out-of-tree PPU registrations into vLLM extension points."""

from __future__ import annotations

__all__ = ["register"]

_registered = False
_registration_error: Exception | None = None


def register() -> None:
    global _registered, _registration_error
    if _registered:
        return
    if _registration_error is not None:
        raise RuntimeError(
            "PPU registry registration previously failed; restart this process."
        ) from _registration_error

    from vllm_fl.dispatch.backends.vendor.thead.ppu.registry import (
        linear_kernels,
        moe_backends,
        quant_config,
        renderers,
        tuned_configs,
    )

    try:
        tuned_configs.register()
        linear_kernels.register()
        quant_config.register()
        renderers.register()
        moe_backends.register()
    except Exception as exc:
        _registration_error = exc
        raise RuntimeError(
            f"PPU registry registration failed: {exc}"
        ) from exc
    _registered = True
