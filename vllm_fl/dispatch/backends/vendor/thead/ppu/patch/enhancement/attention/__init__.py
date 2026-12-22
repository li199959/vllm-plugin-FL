# Copyright (c) 2026 BAAI. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""PPU attention compatibility patches."""

from vllm_fl.dispatch.backends.vendor.thead.ppu.patch.enhancement.attention import (
    fa_utils,  # noqa: F401
    flash_attn,  # noqa: F401
    gdn,  # noqa: F401
    gdn_decode,  # noqa: F401
    kv_cache_interface,  # noqa: F401
    triton_decode_attention,  # noqa: F401
)
