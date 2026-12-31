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

from flaggems_vllm.ops.silu_and_mul import silu_and_mul_grad_kernel, silu_and_mul_kernel

logger = logging.getLogger(__name__)


def _dense_zero_offset(t: torch.Tensor) -> torch.Tensor:
    if t.device.type == "lpu" and (not t.is_contiguous() or t.storage_offset() != 0):
        return t.clone(memory_format=torch.contiguous_format)
    return t


def _launch_forward(
    x: torch.Tensor,
    y: torch.Tensor,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    x = _dense_zero_offset(x)
    y = _dense_zero_offset(y)
    if out is None:
        return silu_and_mul_kernel(x, y)
    if out.device.type == "lpu" and (
        not out.is_contiguous() or out.storage_offset() != 0
    ):
        result = silu_and_mul_kernel(x, y)
        out.copy_(result)
        return out
    silu_and_mul_kernel(x, y, out0=out)
    return out


def _launch_backward(
    x: torch.Tensor,
    y: torch.Tensor,
    dgrad: torch.Tensor,
):
    x = _dense_zero_offset(x)
    y = _dense_zero_offset(y)
    dgrad = _dense_zero_offset(dgrad)
    return silu_and_mul_grad_kernel(x, y, dgrad)


class SiluAndMul(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, y):
        logger.debug("GEMS_EVAS SILU_AND_MUL_FORWARD")
        ctx.save_for_backward(x, y)
        return _launch_forward(x, y)

    @staticmethod
    def backward(ctx, dgrad):
        logger.debug("GEMS_EVAS SILU_AND_MUL_BACKWARD")
        x, y = ctx.saved_tensors
        dx, dy = _launch_backward(x, y, dgrad)
        return dx, dy


def silu_and_mul(A, B):
    logger.debug("GEMS_EVAS SILU_AND_MUL")
    return SiluAndMul.apply(A, B)


def silu_and_mul_out(A, B, out):
    logger.debug("GEMS_EVAS SILU_AND_MUL_OUT")
    return _launch_forward(A, B, out=out)


__all__ = ["silu_and_mul", "silu_and_mul_out"]
