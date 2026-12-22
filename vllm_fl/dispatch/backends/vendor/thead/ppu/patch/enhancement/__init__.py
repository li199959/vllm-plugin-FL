# Copyright (c) 2026 BAAI. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: I001

"""PPU compatibility patches (ordered for dependency safety)."""

from vllm_fl.dispatch.backends.vendor.thead.ppu.patch.enhancement import platform_predicates  # noqa: F401
from vllm_fl.dispatch.backends.vendor.thead.ppu.patch.enhancement import cumem
from vllm_fl.dispatch.backends.vendor.thead.ppu.patch.enhancement import pynccl  # noqa: F401
from vllm_fl.dispatch.backends.vendor.thead.ppu.patch.enhancement import import_gates  # noqa: F401
from vllm_fl.dispatch.backends.vendor.thead.ppu.patch.enhancement import custom_op_dispatch  # noqa: F401
from vllm_fl.dispatch.backends.vendor.thead.ppu.patch.enhancement import attention  # noqa: F401
from vllm_fl.dispatch.backends.vendor.thead.ppu.patch.enhancement import fused_act  # noqa: F401
from vllm_fl.dispatch.backends.vendor.thead.ppu.patch.enhancement import compressed_tensors_ppu
from vllm_fl.dispatch.backends.vendor.thead.ppu.patch.enhancement import deepep  # noqa: F401
from vllm_fl.dispatch.backends.vendor.thead.ppu.patch.enhancement import deep_gemm_redirect  # noqa: F401
from vllm_fl.dispatch.backends.vendor.thead.ppu.patch.enhancement import extensible_kv_cache  # noqa: F401
from vllm_fl.dispatch.backends.vendor.thead.ppu.patch.enhancement import fused_moe_ppu
from vllm_fl.dispatch.backends.vendor.thead.ppu.patch.enhancement import int8_quant  # noqa: F401
from vllm_fl.dispatch.backends.vendor.thead.ppu.patch.enhancement import kernel_warmup  # noqa: F401
from vllm_fl.dispatch.backends.vendor.thead.ppu.patch.enhancement import mega_moe
from vllm_fl.dispatch.backends.vendor.thead.ppu.patch.enhancement import triton_warmup
from vllm_fl.dispatch.backends.vendor.thead.ppu.patch.enhancement import modular_kernel  # noqa: F401
from vllm_fl.dispatch.backends.vendor.thead.ppu.patch.enhancement import online_quantization_dtype  # noqa: F401
from vllm_fl.dispatch.backends.vendor.thead.ppu.patch.enhancement import quant_keys  # noqa: F401
from vllm_fl.dispatch.backends.vendor.thead.ppu.patch.enhancement import tuned_config_lookup  # noqa: F401
from vllm_fl.dispatch.backends.vendor.thead.ppu.patch.enhancement import models  # noqa: F401
from vllm_fl.dispatch.backends.vendor.thead.ppu.patch.enhancement import mxfp4
from vllm_fl.dispatch.backends.vendor.thead.ppu.patch.enhancement import residual  # noqa: F401

compressed_tensors_ppu.install()
cumem.install()
triton_warmup.install()
fused_moe_ppu.install()
mega_moe.install()
mxfp4.install()

from vllm_fl.dispatch.backends.vendor.thead.ppu.patch.enhancement import triton_moe  # noqa: F401
from vllm_fl.dispatch.backends.vendor.thead.ppu.patch.enhancement import dense  # noqa: F401
from vllm_fl.dispatch.backends.vendor.thead.ppu.patch.enhancement import fp8_quant  # noqa: F401
