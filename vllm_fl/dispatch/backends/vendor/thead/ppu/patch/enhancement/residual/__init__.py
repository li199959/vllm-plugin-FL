# Copyright (c) 2026 BAAI. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Residual PPU compatibility patches."""

from __future__ import annotations

from vllm_fl.dispatch.backends.vendor.thead.ppu.patch.enhancement.residual import (
    all2all_deepep_shrink,
    compilation_attention_ops,
    gpu_worker_max_split,
    kernel_moe_backend_literal,
)

_MODULES = (
    all2all_deepep_shrink,
    compilation_attention_ops,
    gpu_worker_max_split,
    kernel_moe_backend_literal,
)

_installed = False


def install() -> None:
    global _installed
    if _installed:
        return
    for module in _MODULES:
        module.install()
    _installed = True


install()
