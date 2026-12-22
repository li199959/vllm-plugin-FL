# Copyright (c) 2026 BAAI. All rights reserved.

"""T-Head PPU runtime integration and Triton operator fast paths.

This package houses the PPU-ZW810E Triton kernels and runtime hooks used when
running ``vllm-plugin-FL`` on top of PPU vLLM images (``VLLM_FL_PPU=1``).

The PPU kernels are kept here temporarily so the three model paths can be
deployed with the existing FlagGems packages. Move generic math to FlagGems
and vLLM-specific kernels to FlagGems-vLLM when their public APIs cover the
required layouts, mutation semantics and graph execution. Keep registration,
metadata and workspace ownership in the plugin.

- ``ppu_index``: Direct C-launcher dispatch (``HggcLauncher``) and low-overhead
  Triton elementwise, indexing, RMSNorm, SiLU-and-Mul, and cat kernels.
- ``ppu_ops``: PPU Triton replacements for vocab embedding, Neox RoPE, 256-expert
  grouped TopK routing, and SwiGLU (with optional clamp limit).
- ``ppu_mm``: Small-batch BF16 and FP32 router/head Triton matmul kernels.
- ``qwen_route``: 512-expert Top-10 softmax router for Qwen3.8-Flash-Next.
- ``mimo_attn``: DiffKV (QK=192, V=128) SWA, Split-KV decode, and hybrid
  prefill attention kernels for MiMo-V2.6-Flash-RL.
- ``hy4_kernels`` / ``hy4_ops``: Strided MLA BMM, INT8 group quantization,
  MLA Q-concat, cache write/gather, and RoPE hooks for Hy4-preview-W8A8-Full.
- ``patches``: Runtime hooks for FlagGems and vLLM call sites (idempotent,
  env-gated, and free of build-time site-packages mutations).
- ``gems``: FlagGems / FlagGems-vLLM operator registration and worker init.
"""
