# Copyright (c) 2026 BAAI. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Self-contained T-Head PPU runtime integration for vllm-plugin-FL."""

from __future__ import annotations

__all__ = ["register_out_of_tree", "register_shims"]

_SHIMS_INSTALLED = False
_PATCHES_APPLIED = False
_REGISTRIES_APPLIED = False


def register_shims() -> None:
    """Install empty-target and FlashAttention import shims before CUDA platform init."""
    global _SHIMS_INSTALLED
    if _SHIMS_INSTALLED:
        return

    from vllm_fl.dispatch.backends.vendor.thead.ppu.attention.flash_attn_shim import (
        install as _install_fa_shim,
    )
    from vllm_fl.dispatch.backends.vendor.thead.ppu.native.bootstrap import (
        install as _install_native_shim,
    )

    _install_native_shim()
    _install_fa_shim()
    _SHIMS_INSTALLED = True


def register_out_of_tree() -> None:
    """Apply PPU patches, custom ops, and out-of-tree vLLM registrations."""
    global _PATCHES_APPLIED, _REGISTRIES_APPLIED

    if not _PATCHES_APPLIED:
        from vllm_fl.dispatch.backends.vendor.thead.ppu import patch as ppu_patch

        ppu_patch.install()
        _PATCHES_APPLIED = True

    if not _REGISTRIES_APPLIED:
        import vllm_fl.dispatch.backends.vendor.thead.ppu.ops  # noqa: F401
        from vllm_fl.dispatch.backends.vendor.thead.ppu import registry as ppu_registry

        ppu_registry.register()
        _REGISTRIES_APPLIED = True
