# Copyright (c) 2026 BAAI. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Enable PPU INT8 DSA indexer quantization for Hy4 (HYV4ForCausalLM) on ZW810E."""

from __future__ import annotations

import functools

import torch

from vllm_fl.dispatch.backends.vendor.thead.ppu.patch.enhancement.dsa_indexer_gate import (
    int8_indexer_active,
)
from vllm_fl.dispatch.backends.vendor.thead.ppu.patch.utils import patch

_AFFECTED = ">=0.34.0,<0.35.0"
_REASON = "PPU-ZW810E lacks hardware FP8 E4M3 and uses INT8 DSA indexer quantization."
_REMOVE_WHEN = "Upstream HYV4 Indexer queries platform INT8 indexer support natively."


def _install() -> None:
    try:
        from vllm.models.hy_v4.nvidia import attention as hy_attn
    except ImportError:
        return

    indexer_cls = getattr(hy_attn, "Indexer", None)
    if indexer_cls is None:
        return

    orig_init = indexer_cls.__init__
    orig_prepare = indexer_cls.prepare_inputs

    @patch(
        hy_attn.__name__,
        "Indexer.__init__",
        reason=_REASON,
        affected_versions=_AFFECTED,
        remove_when=_REMOVE_WHEN,
    )
    @functools.wraps(orig_init)
    def _hy_indexer_init(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        self.use_ppu_int8_indexer = int8_indexer_active()

    @patch(
        hy_attn.__name__,
        "Indexer.prepare_inputs",
        reason=_REASON,
        affected_versions=_AFFECTED,
        remove_when=_REMOVE_WHEN,
    )
    @functools.wraps(orig_prepare)
    def _hy_indexer_prepare_inputs(
        self,
        hidden_states: torch.Tensor,
        qr: torch.Tensor,
        positions: torch.Tensor,
        rotary_emb,
    ):
        if not getattr(self, "use_ppu_int8_indexer", False):
            return orig_prepare(self, hidden_states, qr, positions, rotary_emb)

        from vllm.models.kimi_k3.nvidia.ops.dsa_indexer import (
            indexer_q_quant_fold_weights,
        )

        q, _ = self.wq_b(qr)
        q = q.view(-1, self.n_head, self.head_dim)
        q_nope, q_pe = torch.split(
            q, [self.head_dim - self.rope_dim, self.rope_dim], dim=-1
        )

        kw, _ = self.wk_weights_proj(hidden_states)
        k = kw[:, : self.head_dim]
        weights = kw[:, self.head_dim :]

        k = self.k_norm(k)
        k_nope, k_pe = torch.split(
            k, [self.head_dim - self.rope_dim, self.rope_dim], dim=-1
        )

        q_pe, k_pe = rotary_emb(positions, q_pe, k_pe.unsqueeze(1))
        q_pe = q_pe.reshape(-1, self.n_head, self.rope_dim)
        k_pe = k_pe.reshape(-1, 1, self.rope_dim)

        q = torch.cat([q_nope, q_pe], dim=-1)
        k = torch.cat([k_nope, k_pe.squeeze(-2)], dim=-1)

        q_int8, weights = indexer_q_quant_fold_weights(
            q, weights, self.softmax_scale * self.n_head**-0.5, self.n_head
        )
        return hidden_states, q_int8, k, weights


_install()
