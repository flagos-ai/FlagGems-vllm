# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""EVAS skip layer normalization with bounded row tiles for wide inputs."""

import logging
import math

import torch
import triton
import triton.language as tl
from flag_gems.runtime.backend._evas.utils.readonly_data import (
    preserve_readonly_contiguous,
)

from flaggems_vllm.ops.skip_layernorm import skip_layer_norm_kernel
from flaggems_vllm.runtime import torch_device_fn
from flaggems_vllm.utils import libentry

logger = logging.getLogger(__name__)
__all__ = ["skip_layer_norm"]


@libentry()
@triton.jit(do_not_specialize=["eps"])
def _skip_layer_norm_blocked_kernel(
    Y,
    X,
    R,
    W,
    B,
    y_stride_r,
    y_stride_c,
    x_stride_r,
    x_stride_c,
    r_stride_r,
    r_stride_c,
    N,
    eps,
    BLOCK_SIZE: tl.constexpr,
    ADDRESS_WIDE: tl.constexpr = True,
):
    address_dtype: tl.constexpr = tl.int64 if ADDRESS_WIDE else tl.int32
    row = tl.program_id(0).to(address_dtype)
    lane = tl.arange(0, BLOCK_SIZE)
    total = tl.zeros((BLOCK_SIZE,), tl.float32)
    for start in range(0, N, BLOCK_SIZE):
        col = start + lane
        valid = col < N
        safe = tl.where(valid, col, 0).to(address_dtype)
        x = tl.load(X + row * x_stride_r + safe * x_stride_c, valid, other=0).to(
            tl.float32
        )
        r = tl.load(R + row * r_stride_r + safe * r_stride_c, valid, other=0).to(
            tl.float32
        )
        total += x + r
    mean = tl.sum(total, axis=0) / N

    centered_square = tl.zeros((BLOCK_SIZE,), tl.float32)
    for start in range(0, N, BLOCK_SIZE):
        col = start + lane
        valid = col < N
        safe = tl.where(valid, col, 0).to(address_dtype)
        x = tl.load(X + row * x_stride_r + safe * x_stride_c, valid, other=0).to(
            tl.float32
        )
        r = tl.load(R + row * r_stride_r + safe * r_stride_c, valid, other=0).to(
            tl.float32
        )
        deviation = tl.where(valid, (x + r) - mean, 0.0)
        centered_square += deviation * deviation
    variance = tl.sum(centered_square, axis=0) / N
    rstd = 1 / tl.sqrt(variance + eps)

    for start in range(0, N, BLOCK_SIZE):
        col = start + lane
        valid = col < N
        safe = tl.where(valid, col, 0).to(address_dtype)
        x = tl.load(X + row * x_stride_r + safe * x_stride_c, valid, other=0).to(
            tl.float32
        )
        r = tl.load(R + row * r_stride_r + safe * r_stride_c, valid, other=0).to(
            tl.float32
        )
        w = tl.load(W + safe, valid, other=0).to(tl.float32)
        b = tl.load(B + safe, valid, other=0).to(tl.float32)
        x_hat = ((x + r) - mean) * rstd
        y = (w * x_hat + b).to(Y.dtype.element_ty)
        tl.store(Y + row * y_stride_r + safe * y_stride_c, y, valid)


def _skip_layer_norm_offsets_fit_i32(m, n, block):
    """Bound contiguous row addresses, padded columns, and loop increments."""
    limit = 2**31 - 1
    if not (0 < m <= limit and 0 < n <= limit and 0 < block <= limit):
        return False
    padded_columns = ((n + block - 1) // block) * block
    return padded_columns <= limit and m * n - 1 <= limit


class SkipLayerNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, residual, normalized_shape, weight, bias, eps=1e-05):
        logger.debug("GEMS_EVAS SKIP_LAYER_NORM_FORWARD")
        dim = x.ndim - len(normalized_shape)
        M = math.prod(x.shape[:dim])
        N = math.prod(normalized_shape)
        BLOCK_SIZE = triton.next_power_of_2(N)
        x = x.contiguous()
        residual = residual.contiguous()
        weight = preserve_readonly_contiguous(weight)
        bias = preserve_readonly_contiguous(bias)
        y = torch.empty_like(x)
        with torch_device_fn.device(x.device):
            kernel = (
                _skip_layer_norm_blocked_kernel
                if BLOCK_SIZE > 65535
                else skip_layer_norm_kernel
            )
            block = 4096 if BLOCK_SIZE > 65535 else BLOCK_SIZE
            address_options = (
                {"ADDRESS_WIDE": not _skip_layer_norm_offsets_fit_i32(M, N, block)}
                if BLOCK_SIZE > 65535
                else {}
            )
            kernel[M,](
                y,
                x,
                residual,
                weight,
                bias,
                N,
                1,
                N,
                1,
                N,
                1,
                N,
                eps,
                block,
                **address_options,
            )
        return y


def skip_layer_norm(x, residual, normalized_shape, weight, bias, eps=1e-05):
    logger.debug("GEMS_EVAS SKIP_LAYER_NORM")
    return SkipLayerNorm.apply(x, residual, normalized_shape, weight, bias, eps)
