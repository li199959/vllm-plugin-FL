# Copyright (c) 2026 BAAI. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""PPU custom operator registrations."""

from __future__ import annotations

from vllm.platforms import current_platform
from vllm.utils.torch_utils import direct_register_custom_op

from vllm_fl.dispatch.backends.vendor.thead.ppu.attention.ops.mla_sparse import (
    ppu_sparse_attn_indexer,
    ppu_sparse_attn_indexer_fake,
)

FP8_DTYPE = current_platform.fp8_dtype()

_OPS_REGISTERED = False


class ppu_ops:
    @staticmethod
    def register_ops_once() -> None:
        global _OPS_REGISTERED
        if not _OPS_REGISTERED:
            direct_register_custom_op(
                op_name="ppu_sparse_attn_indexer",
                op_func=ppu_sparse_attn_indexer,
                mutates_args=["topk_indices_buffer", "candidate_blocks"],
                fake_impl=ppu_sparse_attn_indexer_fake,
                dispatch_key=current_platform.dispatch_key,
            )
            _OPS_REGISTERED = True


ppu_ops.register_ops_once()
