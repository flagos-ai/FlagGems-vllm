# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors

"""Row-wise BF16 quantization with a compile-time reciprocal function."""

import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def _dynamic_bf16_quant_kernel(
    inputs,
    codes,
    scales,
    input_row_stride,
    input_col_stride,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
    RECIPROCAL: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    valid = cols < WIDTH
    values = tl.load(
        inputs + row * input_row_stride + cols.to(tl.int64) * input_col_stride,
        mask=valid,
        other=0,
    ).to(tl.float32)
    maximum = tl.max(tl.abs(values), axis=0)

    # Normalize subnormal denominators before taking their reciprocal.
    adjust = tl.where(maximum < 1.1754943508222875e-38, 16777216.0, 1.0)
    inverse = tl.where(
        maximum > 0.0,
        RECIPROCAL(maximum * adjust) * (127.0 * adjust),
        0.0,
    )
    # The native converter saturates an overflowing inverse scale. Mask zero
    # lanes before clamping so they remain zero even when other lanes saturate.
    scaled = tl.where(values == 0.0, 0.0, values * inverse)
    quantized = libdevice.rint(tl.minimum(127.0, tl.maximum(-127.0, scaled)))
    scale = maximum * RECIPROCAL(tl.full((), 127.0, tl.float32))
    tl.store(codes + row * WIDTH + cols, quantized.to(tl.int8), mask=valid)
    tl.store(scales + row, scale)
