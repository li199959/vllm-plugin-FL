# Copyright (c) 2026 BAAI. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""PPU attention compatibility patches."""

from vllm_fl.dispatch.backends.vendor.thead.ppu.patch.enhancement.attention import (
    fa_utils,  # noqa: F401
    flash_attn,  # noqa: F401
    flashmla_backend,  # noqa: F401
    flashmla_ops,  # noqa: F401
    flashmla_sparse_backend,  # noqa: F401
    gdn,  # noqa: F401
    gdn_decode,  # noqa: F401
    indexer_topk,  # noqa: F401
    kv_cache_interface,  # noqa: F401
    mla_attention,  # noqa: F401
    mla_indexer,  # noqa: F401
    mla_prefill_flash_attn,  # noqa: F401
    sparse_attn_indexer,  # noqa: F401
    sparse_mqa_indexer,  # noqa: F401
    triton_decode_attention,  # noqa: F401
)
