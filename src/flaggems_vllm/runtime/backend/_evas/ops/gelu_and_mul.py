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

import logging

import torch
import triton
import triton.language as tl

from flaggems_vllm.utils import pointwise_dynamic, tl_extra_shim

erf = tl_extra_shim.erf
gelu_none = tl_extra_shim.gelu_none
tanh = tl_extra_shim.tanh
logger = logging.getLogger(__name__)


def _dense_zero_offset(t: torch.Tensor) -> torch.Tensor:
    if t.device.type == "lpu" and (not t.is_contiguous() or t.storage_offset() != 0):
        return t.clone(memory_format=torch.contiguous_format)
    return t


@pointwise_dynamic(promotion_methods=[(0, 1, "DEFAULT")])
@triton.jit
def gelu_none_and_mul_kernel(x, y):
    x_gelu = gelu_none(x.to(tl.float32))
    return x_gelu * y.to(tl.float32)


@pointwise_dynamic(
    promotion_methods=[(0, 1, 2, "DEFAULT"), (0, 1, 2, "DEFAULT")],
    num_outputs=2,
)
@triton.jit
def gelu_none_and_mul_grad_kernel(x, y, dgrad):
    RCP_SQRT_2: tl.constexpr = 0.7071067811865476
    COEFF: tl.constexpr = 0.7978845608028654

    x_fp32 = x.to(tl.float32)
    y_fp32 = y.to(tl.float32)
    dgrad_fp32 = dgrad.to(tl.float32)
    erf_x = erf(x_fp32 * RCP_SQRT_2)
    x_gelu = 0.5 * x_fp32 * (1.0 + erf_x)

    dx = (
        dgrad_fp32
        * y_fp32
        * 0.5
        * (1.0 + erf_x + x_fp32 * COEFF * tl.exp(-0.5 * x_fp32 * x_fp32))
    )
    dy = dgrad_fp32 * x_gelu
    return dx, dy


@pointwise_dynamic(promotion_methods=[(0, 1, "DEFAULT")])
@triton.jit
def gelu_tanh_and_mul_kernel(x, y):
    x_fp32 = x.to(tl.float32)
    inner = 0.7978845608028654 * (x_fp32 + 0.044715 * x_fp32 * x_fp32 * x_fp32)
    x_gelu = tl.div_rn(x_fp32, 1.0 + tl.exp(-2.0 * inner))
    return x_gelu * y.to(tl.float32)


@pointwise_dynamic(
    promotion_methods=[(0, 1, 2, "DEFAULT"), (0, 1, 2, "DEFAULT")],
    num_outputs=2,
)
@triton.jit
def gelu_tanh_and_mul_grad_kernel(x, y, dgrad):
    SQRT_2_OVER_PI: tl.constexpr = 0.7978845608028654

    x_fp32 = x.to(tl.float32)
    y_fp32 = y.to(tl.float32)
    dgrad_fp32 = dgrad.to(tl.float32)

    x_sq = x_fp32 * x_fp32
    inner = SQRT_2_OVER_PI * (x_fp32 + 0.044715 * x_sq * x_fp32)
    tanh_result = tanh(inner)
    x_gelu = tl.div_rn(x_fp32, 1.0 + tl.exp(-2.0 * inner))

    term1 = 0.5 * (1.0 + tanh_result)
    term2 = (
        0.5
        * x_fp32
        * (1.0 - tanh_result * tanh_result)
        * (SQRT_2_OVER_PI * (1.0 + 3.0 * 0.044715 * x_sq))
    )
    dx = dgrad_fp32 * y_fp32 * (term1 + term2)
    dy = dgrad_fp32 * x_gelu
    return dx, dy


class GeluAndMul(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, y, approximate="none"):
        logger.debug("GEMS_EVAS GELU_AND_MUL_FORWARD")
        x = _dense_zero_offset(x)
        y = _dense_zero_offset(y)
        ctx.save_for_backward(x, y)
        ctx.approximate = approximate
        if approximate == "none":
            return gelu_none_and_mul_kernel(x, y)
        elif approximate == "tanh":
            return gelu_tanh_and_mul_kernel(x, y)
        else:
            raise ValueError(f"Invalid approximate value: {approximate}")

    @staticmethod
    def backward(ctx, dgrad):
        logger.debug("GEMS_EVAS GELU_AND_MUL_BACKWARD")
        x, y = ctx.saved_tensors
        x = _dense_zero_offset(x)
        y = _dense_zero_offset(y)
        dgrad = _dense_zero_offset(dgrad)
        if ctx.approximate == "none":
            dx, dy = gelu_none_and_mul_grad_kernel(x, y, dgrad)
        else:
            dx, dy = gelu_tanh_and_mul_grad_kernel(x, y, dgrad)
        return dx, dy, None


def gelu_and_mul(x, y, approximate="none"):
    logger.debug("GEMS_EVAS GELU_AND_MUL")
    return GeluAndMul.apply(x, y, approximate)


__all__ = ["gelu_and_mul"]
