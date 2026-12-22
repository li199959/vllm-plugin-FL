# Copyright (c) 2026 BAAI. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Register PPU quantization configs with vLLM."""

from __future__ import annotations

from vllm.logger import init_logger

logger = init_logger(__name__)

_registered = False


def register() -> None:
    """Register PPU quantization configs. Idempotent."""
    global _registered
    if _registered:
        return

    from vllm.model_executor.layers.quantization import (
        QUANTIZATION_METHODS,
        register_quantization_config,
    )
    from vllm.platforms import current_platform

    from vllm_fl.dispatch.backends.vendor.thead.ppu.model_executor.layers.quantization.mixed_precision_w4 import (
        MixedPrecisionW4Config,
    )

    name = MixedPrecisionW4Config.get_name()
    if name not in QUANTIZATION_METHODS:
        register_quantization_config(name)(MixedPrecisionW4Config)
    else:
        logger.warning(
            "Quantization method %r already exists; keeping existing registration",
            name,
        )

    if current_platform.is_ppu():
        from vllm_fl.dispatch.backends.vendor.thead.ppu.model_executor.layers.quantization.bf16_to_int8 import (
            Bf16ToInt8Config,
        )
        from vllm_fl.dispatch.backends.vendor.thead.ppu.model_executor.layers.quantization.fp8_to_bf16 import (
            Fp8ToBf16Config,
        )
        from vllm_fl.dispatch.backends.vendor.thead.ppu.model_executor.layers.quantization.fp8_to_int8 import (
            Fp8ToInt8Config,
        )

        for config in (Bf16ToInt8Config, Fp8ToBf16Config, Fp8ToInt8Config):
            if config.get_name() not in QUANTIZATION_METHODS:
                register_quantization_config(config.get_name())(config)

    _registered = True
