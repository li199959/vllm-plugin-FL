# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FL's registered DiffKV backend for the 192/128 MiMo attention layers."""

from __future__ import annotations

import os

import torch

from vllm.v1.attention.backends.triton_attn_diffkv import (
    TritonAttentionDiffKVBackend,
    TritonAttentionDiffKVImpl,
    TritonAttentionDiffKVMetadataBuilder,
)
from vllm.v1.kv_cache_interface import is_quantized_kv_cache

from .mimo_attn import count_leading_decodes, diffkv_attention


class PPUDiffKVMetadataBuilder(TritonAttentionDiffKVMetadataBuilder):
    def __init__(self, kv_cache_spec, layer_names, vllm_config, device):
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        # vLLM sizes its scratch for small 3D batches. PPU also uses split-KV
        # on larger batches. Reserve any extra capacity once, before capture.
        capacity = vllm_config.scheduler_config.max_num_seqs
        if (
            os.getenv("FL_MIMO_FAST_ATTN") == "1"
            and self.num_heads_q == 16 * self.num_heads_kv
            and self.num_par_softmax_segments == 16
            and self.softmax_segm_max.shape[0] < capacity
        ):
            for name in (
                "softmax_segm_output",
                "softmax_segm_max",
                "softmax_segm_expsum",
            ):
                buf = getattr(self, name)
                setattr(self, name, buf.new_empty((capacity, *buf.shape[1:])))

    def build(self, common_prefix_len, common_attn_metadata, fast_build=False):
        meta = super().build(common_prefix_len, common_attn_metadata, fast_build)
        if (
            os.getenv("FL_MIMO_FAST_ATTN") == "1"
            and common_attn_metadata.max_query_len > 1
        ):
            meta._fl_num_dec = count_leading_decodes(
                common_attn_metadata.query_start_loc_cpu,
                common_attn_metadata.num_reqs,
            )
        return meta


class PPUDiffKVImpl(TritonAttentionDiffKVImpl):
    def forward(
        self,
        layer,
        query,
        key,
        value,
        kv_cache,
        attn_metadata,
        output,
        output_scale=None,
        output_block_scale=None,
    ):
        if (
            attn_metadata is None
            or output_scale is not None
            or output_block_scale is not None
            or self.head_size != 192
            or output.shape[-1] != 128
            or is_quantized_kv_cache(self.kv_cache_dtype)
            or self.alibi_slopes is not None
            or self.logits_soft_cap
        ):
            return super().forward(
                layer,
                query,
                key,
                value,
                kv_cache,
                attn_metadata,
                output,
                output_scale=output_scale,
                output_block_scale=output_block_scale,
            )
        meta = attn_metadata
        cache = kv_cache.transpose(1, 2)
        q = query[: meta.num_actual_tokens]
        out = output[: meta.num_actual_tokens]
        if os.getenv("FL_MIMO_FAST_ATTN") == "1" and diffkv_attention(
            q=q,
            kv_cache=cache,
            out=out,
            cu_seqlens_q=meta.query_start_loc,
            seqused_k=meta.seq_lens,
            block_table=meta.block_table,
            softmax_scale=self.scale,
            max_seqlen_q=meta.max_query_len,
            sliding_window=self.sliding_window,
            sinks=self.sinks,
            num_leading_decodes=getattr(meta, "_fl_num_dec", 0),
            workspace=(
                meta.softmax_segm_output,
                meta.softmax_segm_max,
                meta.softmax_segm_expsum,
            ),
            max_seqlen_k=meta.max_seq_len,
            use_fa_prefill=os.getenv("FL_MIMO_FA_PREFILL") == "1",
        ):
            return output
        k, v = cache[..., :192], cache[..., 192:320]
        if (
            os.getenv("FL_MIMO_PREFILL") == "1"
            and query.dtype == torch.bfloat16
            and meta.max_query_len > 1
            and self.sinks is None
            and self.sliding_window == (-1, -1)
        ):
            from vllm.v1.attention.backends.fa_utils import flash_attn_varlen_func

            shape = (meta.query_start_loc.shape[0] - 1, self.num_kv_heads)
            flash_attn_varlen_func(
                q=q,
                k=k,
                v=v,
                out=out,
                cu_seqlens_q=meta.query_start_loc,
                max_seqlen_q=meta.max_query_len,
                seqused_k=meta.seq_lens,
                max_seqlen_k=meta.max_seq_len,
                softmax_scale=self.scale,
                causal=True,
                window_size=[-1, -1],
                block_table=meta.block_table,
                softcap=self.logits_soft_cap,
                fa_version=3,
                q_descale=layer._q_scale.expand(shape),
                k_descale=layer._k_scale.expand(shape),
                v_descale=layer._v_scale.expand(shape),
            )
            return output
        if os.getenv("FL_MIMO_TILE") == "1" and self.sliding_window[0] < 0:
            from .diffkv_launch import unified_attention_diffkv

            unified_attention_diffkv(
                q=q,
                k=k,
                v=v,
                out=out,
                cu_seqlens_q=meta.query_start_loc,
                seqused_k=meta.seq_lens,
                softmax_scale=self.scale,
                causal=True,
                use_alibi_sqrt=self.use_alibi_sqrt,
                window_size=self.sliding_window,
                block_table=meta.block_table,
                softcap=self.logits_soft_cap,
                sinks=self.sinks,
                max_seqlen_q=meta.max_query_len,
                seq_threshold_3D=meta.seq_threshold_3D,
                num_par_softmax_segments=meta.num_par_softmax_segments,
                softmax_segm_output=meta.softmax_segm_output,
                softmax_segm_max=meta.softmax_segm_max,
                softmax_segm_expsum=meta.softmax_segm_expsum,
            )
            return output
        return super().forward(layer, query, key, value, kv_cache, meta, output)


class PPUDiffKVBackend(TritonAttentionDiffKVBackend):
    @classmethod
    def set_head_size_v(cls, head_size_v):
        # Upstream builder and fallback read their base class's V dimension.
        TritonAttentionDiffKVBackend.set_head_size_v(head_size_v)

    @staticmethod
    def get_builder_cls():
        return PPUDiffKVMetadataBuilder

    @staticmethod
    def get_impl_cls():
        return PPUDiffKVImpl
