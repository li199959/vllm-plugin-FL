# Copyright (c) 2026 BAAI. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""PPU performance patches."""

from vllm_fl.dispatch.backends.vendor.thead.ppu.patch.performance import (
    fla,  # noqa: F401
    qsa_select_config,
)

qsa_select_config.install()
