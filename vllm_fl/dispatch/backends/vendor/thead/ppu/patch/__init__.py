# Copyright (c) 2026 BAAI. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""PPU runtime patches for vLLM."""

from __future__ import annotations

import importlib

from vllm_fl.dispatch.backends.vendor.thead.ppu.patch.utils import (
    PATCH_REGISTRY,
    patch,
    patch_value,
)

__all__ = ["PATCH_REGISTRY", "install", "installed", "patch", "patch_value"]

_CATEGORIES = ("bugfix", "enhancement", "performance")
_installed = False


def installed() -> bool:
    return _installed


def install() -> None:
    global _installed
    if _installed:
        return
    for category in _CATEGORIES:
        module = importlib.import_module(f"{__name__}.{category}")
        if install_category := getattr(module, "install", None):
            install_category()
    _installed = True
