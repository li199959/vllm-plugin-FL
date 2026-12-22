# Copyright (c) 2026 BAAI. All rights reserved.

"""T-Head PPU PPU runtime integration and Triton operator fast paths.

This package houses the PPU-ZW810E Triton kernels and runtime hooks used when
running ``vllm-plugin-FL`` on top of PPU vLLM images (``VLLM_FL_PPU=1``):

- ``ppu_index``: Direct C-launcher dispatch (``HggcLauncher``) and low-overhead
  Triton elementwise, indexing, RMSNorm, SiLU-and-Mul, and cat kernels.
- ``ppu_ops``: PPU Triton SwiGLU activation.
- ``qwen_route``: 512-expert Top-10 softmax router for Qwen3.8-Flash-Next.
- ``patches``: Runtime hooks for FlagGems and vLLM call sites (idempotent,
  env-gated, and free of build-time site-packages mutations).
- ``gems``: FlagGems / FlagGems-vLLM operator registration and worker init.
"""
