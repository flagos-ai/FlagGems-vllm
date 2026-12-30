# SPDX-License-Identifier: Apache-2.0
"""E4M3FN cache bytes without requiring native FP8 conversion instructions."""

import triton
import triton.language as tl


@triton.jit
def encode_e4m3fn(x):
    """Saturating round-to-nearest-even conversion, preserving signed zero."""
    bits = x.to(tl.float32).to(tl.int32, bitcast=True)
    sign = (bits >> 24) & 0x80
    is_nan = (bits & 0x7FFFFFFF) > 0x7F800000
    magnitude = tl.where(is_nan, 0.0, tl.minimum(tl.abs(x), 448.0))
    magnitude_bits = magnitude.to(tl.int32, bitcast=True)
    # Discard 20 FP32 mantissa bits, round ties to an even E4M3 mantissa,
    # then change the exponent bias from 127 to 7.
    normal = ((magnitude_bits + 0x7FFFF + ((magnitude_bits >> 20) & 1)) >> 20) - 960
    # E4M3FN subnormals are integer multiples of 2**-9.
    scaled = magnitude * 512.0
    floor = tl.floor(scaled)
    remainder = scaled - floor
    subnormal = floor.to(tl.int32) + (
        (remainder > 0.5) | ((remainder == 0.5) & ((floor.to(tl.int32) & 1) != 0))
    ).to(tl.int32)
    payload = tl.where(magnitude < 0.015625, subnormal, normal)
    payload = tl.where(is_nan, 0x7F, payload)
    return (sign | payload).to(tl.uint8)


@triton.jit
def decode_e4m3fn(bits):
    """Decode all E4M3FN byte values to FP32, including subnormals and NaN."""
    # E4M3FN bytes fit in int32. Ascend cannot convert uint32 mantissas to FP32.
    bits = bits.to(tl.int32)
    exponent = (bits >> 3) & 0xF
    mantissa = bits & 7
    normal_bits = ((exponent + 120) << 23) | (mantissa << 20)
    value = tl.where(
        exponent == 0,
        mantissa.to(tl.float32) * 0.001953125,
        normal_bits.to(tl.float32, bitcast=True),
    )
    value = tl.where((bits & 0x7F) == 0x7F, float("nan"), value)
    signed_bits = value.to(tl.int32, bitcast=True) | ((bits & 0x80) << 24)
    return signed_bits.to(tl.float32, bitcast=True)


@triton.jit
def e4m3fn_ue8m0_scale(absmax, DIVIDE_ABSMAX: tl.constexpr = False):
    """Return the scale code and reciprocal for a finite E4M3FN group.

    The caller applies the scale floor to its FP32 absmax. With a 1e-4
    floor and finite BF16-origin inputs, the code is in [105, 247], so
    its reciprocal is a normal FP32 power of two. Non-finite groups are
    outside this bit construction's domain. DIVIDE_ABSMAX retains the
    scale arithmetic of callers that originally extracted bits after division.
    """
    if DIVIDE_ABSMAX:
        bits = (absmax / 448.0).to(tl.int32, bitcast=True)
        code = ((bits >> 23) & 255) + ((bits & 0x7FFFFF) != 0).to(tl.int32)
    else:
        bits = absmax.to(tl.int32, bitcast=True)
        # 448 = 1.75 * 2**8. Round the scale up when the mantissa exceeds 0.75.
        code = (bits >> 23) - 8 + ((bits & 0x7FFFFF) > 0x600000).to(tl.int32)
    inverse = ((254 - code) << 23).to(tl.float32, bitcast=True)
    return code, inverse
