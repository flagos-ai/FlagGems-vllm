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
from flag_gems.runtime.backend._evas.utils.entry import libentry

logger = logging.getLogger(__name__)


@libentry()
@triton.jit(do_not_specialize=["numel", "limit"])
def silu_and_mul_with_clamp_kernel(
    x_ptr,
    y_ptr,
    out_ptr,
    numel,
    limit,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < numel

    x = tl.load(x_ptr + offsets, mask=mask, other=0.0)
    y = tl.load(y_ptr + offsets, mask=mask, other=0.0)

    x_fp32 = x.to(tl.float32)
    y_fp32 = y.to(tl.float32)
    limit_fp32 = limit.to(tl.float32)

    gate = tl.minimum(x_fp32, limit_fp32)
    up = tl.minimum(tl.maximum(y_fp32, -limit_fp32), limit_fp32)
    gate_silu = tl.fdiv(gate, 1.0 + tl.exp(-gate))

    tl.store(out_ptr + offsets, gate_silu * up, mask=mask)


@libentry()
@triton.jit(do_not_specialize=["numel", "limit"])
def silu_and_mul_with_clamp_grad_kernel(
    x_ptr,
    y_ptr,
    dgrad_ptr,
    dx_ptr,
    dy_ptr,
    numel,
    limit,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < numel

    x_fp32 = tl.load(x_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    y_fp32 = tl.load(y_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    dgrad_fp32 = tl.load(dgrad_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    limit_fp32 = limit.to(tl.float32)

    gate = tl.minimum(x_fp32, limit_fp32)
    up = tl.minimum(tl.maximum(y_fp32, -limit_fp32), limit_fp32)
    sig = 1.0 / (1.0 + tl.exp(-gate))
    gate_silu = gate * sig
    d_gate_silu = sig * (1.0 + gate * (1.0 - sig))
    gate_mask = x_fp32 <= limit_fp32
    up_mask = (y_fp32 >= -limit_fp32) & (y_fp32 <= limit_fp32)

    dx = dgrad_fp32 * up * d_gate_silu * gate_mask.to(tl.float32)
    dy = dgrad_fp32 * gate_silu * up_mask.to(tl.float32)

    tl.store(dx_ptr + offsets, dx, mask=mask)
    tl.store(dy_ptr + offsets, dy, mask=mask)


def _dense_zero_offset(t: torch.Tensor) -> torch.Tensor:
    if t.device.type == "lpu" and (not t.is_contiguous() or t.storage_offset() != 0):
        return t.clone(memory_format=torch.contiguous_format)
    return t.contiguous()


def _launch_forward(x, y, limit, out=None):
    x = _dense_zero_offset(x)
    y = _dense_zero_offset(y)

    kernel_out = torch.empty_like(x)
    numel = kernel_out.numel()
    if numel == 0:
        if out is not None:
            out.copy_(kernel_out)
            return out
        return kernel_out

    grid = (triton.cdiv(numel, 256),)
    silu_and_mul_with_clamp_kernel[grid](
        x,
        y,
        kernel_out,
        numel,
        float(limit),
        BLOCK_SIZE=256,
        num_warps=1,
        num_stages=1,
    )

    if out is not None:
        out.copy_(kernel_out)
        return out
    return kernel_out


def _launch_backward(x, y, dgrad, limit):
    x = _dense_zero_offset(x)
    y = _dense_zero_offset(y)
    dgrad = _dense_zero_offset(dgrad)

    dx = torch.empty_like(x)
    dy = torch.empty_like(y)
    numel = dx.numel()
    if numel == 0:
        return dx, dy

    grid = (triton.cdiv(numel, 256),)
    silu_and_mul_with_clamp_grad_kernel[grid](
        x,
        y,
        dgrad,
        dx,
        dy,
        numel,
        float(limit),
        BLOCK_SIZE=256,
        num_warps=1,
        num_stages=1,
    )
    return dx, dy


class SiluAndMulWithClamp(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, y, limit):
        logger.debug("GEMS_EVAS SILU_AND_MUL_WITH_CLAMP_FORWARD")
        ctx.save_for_backward(x, y)
        ctx.limit = float(limit)
        return _launch_forward(x, y, ctx.limit)

    @staticmethod
    def backward(ctx, dgrad):
        logger.debug("GEMS_EVAS SILU_AND_MUL_WITH_CLAMP_BACKWARD")
        x, y = ctx.saved_tensors
        dx, dy = _launch_backward(x, y, dgrad, ctx.limit)
        return dx, dy, None


def silu_and_mul_with_clamp(x, y, limit):
    logger.debug("GEMS_EVAS SILU_AND_MUL_WITH_CLAMP")
    return SiluAndMulWithClamp.apply(x, y, limit)


def silu_and_mul_with_clamp_out(x, y, out, limit):
    logger.debug("GEMS_EVAS SILU_AND_MUL_WITH_CLAMP_OUT")
    return _launch_forward(x, y, limit, out=out)
