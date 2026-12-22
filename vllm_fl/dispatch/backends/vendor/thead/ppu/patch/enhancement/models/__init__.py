# Copyright (c) 2026 BAAI. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Model-layer PPU compatibility patches."""

from vllm_fl.dispatch.backends.vendor.thead.ppu.patch.enhancement.models import (
    moe_marlin_gate,  # noqa: F401
    qwen4_exp_mega_moe,  # noqa: F401
    qwen4_exp_qsa,  # noqa: F401
    qwen4_exp_qsa_fp4,  # noqa: F401
)
