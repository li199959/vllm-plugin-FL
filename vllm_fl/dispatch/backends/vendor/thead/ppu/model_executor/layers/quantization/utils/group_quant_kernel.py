# SPDX-License-Identifier: Apache-2.0
"""CUDA-free implementation of the fork's optional group quantization op."""

from vllm.triton_utils import tl, triton


@triton.jit
def _encode_e4m3fn(x):
    """Encode pre-clamped fp32 to FP8 E4M3FN as uint8 (SM80 compatible).

    Software replacement for ``x.to(tl.float8e4nv).to(tl.uint8, bitcast=True)``
    that Triton refuses to compile on SM80. Pure integer bit manipulation, no
    fp8 hardware dependency.

    E4M3FN: 1 sign + 4 exp (bias 7) + 3 mantissa. No infinities; only NaN at
    0x7F/0xFF. Input must be pre-clamped to [-448, 448]; out-of-range values
    are NOT saturated here.

    Rounding mode: round-to-nearest-even (RNE), matching NVIDIA hardware
    ``tl.float8e4nv`` cast and PyTorch ``torch.float8_e4m3fn`` cast.

    Layout summary (positive value v != 0):
        unbiased_exp = floor(log2(v))
        fp32 stored exp = unbiased_exp + 127
        fp8  stored exp = unbiased_exp + 7   (= fp32_exp - 120)
        normal range :  fp8 stored exp in [1, 15]   <=> fp32_exp in [121, 135]
        subnormal    :  fp8 stored exp == 0        <=> fp32_exp in [117, 120]
        underflow    :  fp32_exp < 117 (-> 0)
    """
    bits = x.to(tl.int32, bitcast=True)
    sign = (bits >> 31) & 1
    abs_bits = bits & 0x7FFFFFFF

    fp32_exp = (abs_bits >> 23) & 0xFF  # 8-bit biased exponent
    fp32_mant = abs_bits & 0x7FFFFF  # 23-bit mantissa

    is_zero = abs_bits == 0
    # Target fp8 biased exponent for the normal path.
    fp8_exp_normal = fp32_exp - 120
    is_subnorm = (fp8_exp_normal <= 0) & (~is_zero)

    # ---- Normal path: take top 3 bits of mantissa with RNE rounding. ----
    # Truncated bits = fp32_mant[19:0]; halfway sentinel = 0x80000 (bit 19).
    truncated = fp32_mant & 0xFFFFF
    halfway = 0x80000
    lsb = (fp32_mant >> 20) & 1
    round_up_n = (truncated > halfway) | ((truncated == halfway) & (lsb == 1))
    normal_mant = (fp32_mant >> 20) + round_up_n.to(tl.int32)
    # Mantissa overflow (4 -> carry into exponent).
    mant_ovf = normal_mant >= 8
    normal_exp_out = fp8_exp_normal + mant_ovf.to(tl.int32)
    normal_mant_out = tl.where(mant_ovf, 0, normal_mant)

    # ---- Subnormal path: shift the implicit-1 mantissa to fit fp8 denormal. ----
    # full_mant = (1 << 23) | fp32_mant has 24 significant bits.
    # value = full_mant * 2^(fp32_exp - 127 - 23)
    # Subnormal fp8 represents value as fp8_mant * 2^(-9), so
    # fp8_mant = full_mant >> (141 - fp32_exp) with RNE rounding.
    full_mant = 0x800000 | fp32_mant
    sub_shift = 141 - fp32_exp  # in [21, ...]; <=20 means normal path
    # Clamp to a safe range to avoid undefined shift behavior; >=24 -> 0.
    sub_shift_safe = tl.minimum(tl.maximum(sub_shift, 1), 31)
    # Round bit position = sub_shift_safe - 1; sticky bits below it.
    one_i32 = tl.full((), 1, tl.int32)
    round_pos = sub_shift_safe - 1
    round_mask = one_i32 << round_pos
    sticky_mask = round_mask - 1
    sub_round_bit = (full_mant & round_mask) != 0
    sub_sticky = (full_mant & sticky_mask) != 0
    sub_truncated = full_mant >> sub_shift_safe
    sub_lsb = sub_truncated & 1
    sub_round_up = sub_round_bit & (sub_sticky | (sub_lsb == 1))
    sub_mant_out = sub_truncated + sub_round_up.to(tl.int32)
    # Subnormal rounding may carry into the (implicit) leading bit -> becomes
    # the smallest normal (exp=1, mant=0).
    sub_carry_to_normal = sub_mant_out >= 8
    sub_exp_final = tl.where(sub_carry_to_normal, 1, 0)
    sub_mant_final = tl.where(sub_carry_to_normal, 0, sub_mant_out & 0x7)

    # ---- Combine paths. ----
    out_exp = tl.where(is_subnorm, sub_exp_final, normal_exp_out)
    out_mant = tl.where(is_subnorm, sub_mant_final, normal_mant_out)
    out_exp = tl.where(is_zero, 0, out_exp)
    out_mant = tl.where(is_zero, 0, out_mant)

    # Saturate exponent into the 4-bit field (input is pre-clamped to <=448,
    # so this only protects against the rounding carry at the boundary).
    out_exp = tl.minimum(tl.maximum(out_exp, 0), 15)
    out_mant = out_mant & 0x7

    byte = (sign << 7) | (out_exp << 3) | out_mant
    return byte.to(tl.uint8)


@triton.jit
def _quantize(
    x,
    q,
    scales,
    M: tl.constexpr,
    GROUPS: tl.constexpr,
    stride_batch: tl.constexpr,
    stride_row: tl.constexpr,
    stride_group: tl.constexpr,
    eps: tl.constexpr,
    qmin: tl.constexpr,
    qmax: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BLOCK: tl.constexpr,
    UE8M0: tl.constexpr,
    SOFTWARE_FP8: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    group = tl.program_id(1).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    offsets = (row * GROUPS + group) * GROUP_SIZE + cols
    values = tl.load(x + offsets, mask=cols < GROUP_SIZE, other=0).to(tl.float32)
    scale = tl.maximum(tl.max(tl.abs(values), 0), eps) / qmax
    if UE8M0:
        scale = tl.exp2(tl.ceil(tl.log2(tl.maximum(tl.abs(scale), 1e-10))))
    quantized = tl.minimum(tl.maximum(values / scale, qmin), qmax)
    if SOFTWARE_FP8:
        quantized = _encode_e4m3fn(quantized)
    tl.store(q + offsets, quantized, mask=cols < GROUP_SIZE)
    soff = row // M * stride_batch + row % M * stride_row + group * stride_group
    tl.store(scales + soff, scale)


def per_token_group_fp8_quant_ppu_opt(
    input,
    output_q,
    output_s,
    group_size,
    eps,
    min_8bit,
    max_8bit,
    scale_ue8m0,
    column_major_scales,
    tma_aligned_scales,
):
    import torch

    from vllm.platforms import current_platform

    if input.ndim not in (2, 3) or not input.is_contiguous():
        raise ValueError("PPU group quantization requires contiguous 2D or 3D input")
    if group_size <= 0 or input.shape[-1] % group_size:
        raise ValueError("Group size must divide the hidden dimension")
    if output_q.shape != input.shape or not output_q.is_contiguous():
        raise ValueError(
            "Quantized output must have matching shape and contiguous storage"
        )
    if output_q.dtype != torch.float8_e4m3fn:
        raise ValueError("PPU group quantization requires E4M3FN output")
    m, n = input.shape[-2:]
    expected = (*input.shape[:-1], n // group_size)
    if tuple(output_s.shape) != expected or output_s.dtype != torch.float32:
        raise ValueError("Scale output must be float32 with one value per group")
    software = not current_platform.has_device_capability(89)
    _quantize[(input.numel() // n, n // group_size)](
        input,
        output_q.view(torch.uint8) if software else output_q,
        output_s,
        m,
        n // group_size,
        output_s.stride(0) if input.ndim == 3 else 0,
        output_s.stride(-2),
        output_s.stride(-1),
        eps,
        min_8bit,
        max_8bit,
        GROUP_SIZE=group_size,
        BLOCK=triton.next_power_of_2(group_size),
        UE8M0=scale_ue8m0,
        SOFTWARE_FP8=software,
        num_warps=4,
    )
