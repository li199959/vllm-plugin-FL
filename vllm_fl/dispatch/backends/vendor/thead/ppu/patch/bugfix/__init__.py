# Copyright (c) 2026 BAAI. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""PPU upstream bugfix patches."""

from __future__ import annotations


def install() -> None:
    from vllm_fl.dispatch.backends.vendor.thead.ppu.patch.bugfix import (
        async_llm_shutdown,
        dp_idle_mtp_dummy_batch,
        numa_bind_default,
        pynccl_uint16_gather,
    )

    async_llm_shutdown.install()
    dp_idle_mtp_dummy_batch.install()
    numa_bind_default.install()
    pynccl_uint16_gather.install()
