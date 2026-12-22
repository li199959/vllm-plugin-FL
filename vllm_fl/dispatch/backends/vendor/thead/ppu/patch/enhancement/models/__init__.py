# Copyright (c) 2026 BAAI. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Model-layer PPU compatibility patches for Qwen3.8, MiMo-V2.6, and Hy4."""

from vllm_fl.dispatch.backends.vendor.thead.ppu.patch.enhancement.models import (
    hy_v4_indexer,  # noqa: F401
    kimi_k3_dsa_indexer,  # noqa: F401
    moe_marlin_gate,  # noqa: F401
    qwen4_exp_mega_moe,  # noqa: F401
    qwen4_exp_qsa,  # noqa: F401
    qwen4_exp_qsa_fp4,  # noqa: F401
)
