# Copyright (c) 2026 BAAI. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""PPU native extension loader and runtime capability stubs."""

from __future__ import annotations

__all__ = ["install"]


def install() -> None:
    """Load the PPU native extensions, then stub any remaining excluded ops."""
    from vllm_fl.dispatch.backends.vendor.thead.ppu.native import (
        extensions,
        portable,
        stubs,
        triton_ops,
    )

    extensions.import_kernels()
    portable.install()
    triton_ops.install()
    stubs.install()
