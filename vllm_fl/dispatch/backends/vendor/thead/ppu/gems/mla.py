# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Hy4 decode projections used only inside the plugin's MLA forward."""

import os


def _can_project(layer):
    return (
        os.getenv("USE_FLAGGEMS") == "1"
        and os.getenv("FL_PPU_HY4") == "1"
        and layer.impl.dcp_world_size <= 1
        and not layer.is_aiter_triton_fp4_bmm_enabled
        and not layer.is_aiter_triton_fp8_bmm_enabled
        and not layer.is_amx_bmm_enabled
    )


def prepare_query(layer, query, *, quantized):
    if quantized or not _can_project(layer) or layer.q_pad_num_heads is not None:
        return layer._prepare_mqa_query(query, qrep_decode=False)

    from .hy4_kernels import bmm

    nope, pe = query.split([layer.qk_nope_head_dim, layer.qk_rope_head_dim], dim=-1)
    tokens, heads, _ = nope.shape
    projected = nope.new_empty((tokens, heads, layer.W_UK_T.shape[-1]))
    bmm(nope.transpose(0, 1), layer.W_UK_T, out=projected.transpose(0, 1))
    return projected, pe


def project_value(layer, x, out):
    if not _can_project(layer):
        return layer._v_up_proj(x, out=out)

    from .hy4_kernels import bmm

    values = x.view(-1, layer.num_heads, layer.kv_lora_rank)
    result = out.view(-1, layer.num_heads, layer.v_head_dim)
    bmm(values.transpose(0, 1), layer.W_UV, out=result.transpose(0, 1))
