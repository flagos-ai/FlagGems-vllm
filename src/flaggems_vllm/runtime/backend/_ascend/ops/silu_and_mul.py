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

"""Ascend implementation of ``silu_and_mul`` / ``silu_and_mul_out``.

Runs with explicit ``enable_auto_blockify=False`` on Ascend so vector-core
persistent tiling avoids the auto-blockify regression observed on the generic
``pointwise_dynamic`` path when ``TRITON_ALL_BLOCKS_PARALLEL=1`` is active.
"""

import logging

import torch
import triton
import triton.language as tl

from flaggems_vllm.runtime import torch_device_fn
from flaggems_vllm.runtime.backend._ascend import DISABLE_AUTO_BLOCKIFY
from flaggems_vllm.runtime.backend._ascend.device import get_device_core_counts
from flaggems_vllm.utils.type_utils import (
    ELEMENTWISE_TYPE_PROMOTION_KIND,
    type_promotion,
)

logger = logging.getLogger(__name__)


@triton.jit
def _strided_offset(linear, SHAPE: tl.constexpr, STRIDES: tl.constexpr):
    offset = tl.zeros(linear.shape, dtype=tl.int64)
    rem = linear
    for dim in tl.static_range(len(SHAPE) - 1, 0, -1):
        index = rem % SHAPE[dim]
        rem = rem // SHAPE[dim]
        offset += index.to(tl.int64) * STRIDES[dim]
    if len(SHAPE) > 0:
        offset += rem.to(tl.int64) * STRIDES[0]
    return offset


@triton.jit(do_not_specialize=["n_elements"])
def _silu_and_mul_linear_kernel(
    x_ptr,
    y_ptr,
    out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    num_progs = tl.num_programs(0).to(tl.int64)
    n = tl.cast(n_elements, tl.int64)
    offs = tl.arange(0, BLOCK_SIZE)
    step = num_progs * BLOCK_SIZE
    for start in range(pid * BLOCK_SIZE, n, step):
        mask = offs < (n - start)
        x = tl.load(x_ptr + start + offs, mask=mask, other=0.0).to(tl.float32)
        y = tl.load(y_ptr + start + offs, mask=mask, other=0.0).to(tl.float32)
        x_silu = tl.fdiv(x, 1.0 + tl.exp(-x))
        tl.store(
            out_ptr + start + offs,
            (x_silu * y).to(out_ptr.type.element_ty),
            mask=mask,
        )


@triton.jit(do_not_specialize=["n_elements"])
def _silu_and_mul_strided_kernel(
    x_ptr,
    y_ptr,
    out_ptr,
    n_elements,
    SHAPE: tl.constexpr,
    X_STRIDES: tl.constexpr,
    Y_STRIDES: tl.constexpr,
    OUT_STRIDES: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    num_progs = tl.num_programs(0).to(tl.int64)
    n = tl.cast(n_elements, tl.int64)
    offs = tl.arange(0, BLOCK_SIZE)
    step = num_progs * BLOCK_SIZE
    for start in range(pid * BLOCK_SIZE, n, step):
        linear = start + offs.to(tl.int64)
        mask = linear < n
        xo = _strided_offset(linear, SHAPE, X_STRIDES)
        yo = _strided_offset(linear, SHAPE, Y_STRIDES)
        oo = _strided_offset(linear, SHAPE, OUT_STRIDES)
        x = tl.load(x_ptr + xo, mask=mask, other=0.0).to(tl.float32)
        y = tl.load(y_ptr + yo, mask=mask, other=0.0).to(tl.float32)
        x_silu = tl.fdiv(x, 1.0 + tl.exp(-x))
        tl.store(
            out_ptr + oo,
            (x_silu * y).to(out_ptr.type.element_ty),
            mask=mask,
        )


@triton.jit(do_not_specialize=["n_elements"])
def _silu_and_mul_backward_linear_kernel(
    x_ptr,
    y_ptr,
    grad_ptr,
    dx_ptr,
    dy_ptr,
    n_elements,
    NEED_DX: tl.constexpr,
    NEED_DY: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    num_progs = tl.num_programs(0).to(tl.int64)
    n = tl.cast(n_elements, tl.int64)
    offs = tl.arange(0, BLOCK_SIZE)
    step = num_progs * BLOCK_SIZE
    for start in range(pid * BLOCK_SIZE, n, step):
        mask = offs < (n - start)
        x = tl.load(x_ptr + start + offs, mask=mask, other=0.0).to(tl.float32)
        y = tl.load(y_ptr + start + offs, mask=mask, other=0.0).to(tl.float32)
        grad = tl.load(grad_ptr + start + offs, mask=mask, other=0.0).to(tl.float32)
        sig = tl.fdiv(1.0, 1.0 + tl.exp(-x))
        if NEED_DX:
            d_x_silu = sig * (1.0 + x * (1.0 - sig))
            dx = d_x_silu * grad * y
            tl.store(dx_ptr + start + offs, dx.to(dx_ptr.type.element_ty), mask=mask)
        if NEED_DY:
            dy = grad * (x * sig)
            tl.store(dy_ptr + start + offs, dy.to(dy_ptr.type.element_ty), mask=mask)


@triton.jit(do_not_specialize=["n_elements"])
def _silu_and_mul_backward_strided_kernel(
    x_ptr,
    y_ptr,
    grad_ptr,
    dx_ptr,
    dy_ptr,
    n_elements,
    SHAPE: tl.constexpr,
    X_STRIDES: tl.constexpr,
    Y_STRIDES: tl.constexpr,
    G_STRIDES: tl.constexpr,
    NEED_DX: tl.constexpr,
    NEED_DY: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    num_progs = tl.num_programs(0).to(tl.int64)
    n = tl.cast(n_elements, tl.int64)
    offs = tl.arange(0, BLOCK_SIZE)
    step = num_progs * BLOCK_SIZE
    for start in range(pid * BLOCK_SIZE, n, step):
        linear = start + offs.to(tl.int64)
        mask = linear < n
        xo = _strided_offset(linear, SHAPE, X_STRIDES)
        yo = _strided_offset(linear, SHAPE, Y_STRIDES)
        go = _strided_offset(linear, SHAPE, G_STRIDES)
        x = tl.load(x_ptr + xo, mask=mask, other=0.0).to(tl.float32)
        y = tl.load(y_ptr + yo, mask=mask, other=0.0).to(tl.float32)
        grad = tl.load(grad_ptr + go, mask=mask, other=0.0).to(tl.float32)
        sig = tl.fdiv(1.0, 1.0 + tl.exp(-x))
        if NEED_DX:
            d_x_silu = sig * (1.0 + x * (1.0 - sig))
            dx = d_x_silu * grad * y
            tl.store(dx_ptr + linear, dx.to(dx_ptr.type.element_ty), mask=mask)
        if NEED_DY:
            dy = grad * (x * sig)
            tl.store(dy_ptr + linear, dy.to(dy_ptr.type.element_ty), mask=mask)


def _result_dtype(*args):
    tensors = [arg for arg in args if isinstance(arg, torch.Tensor)]
    if (
        all(t.dtype == tensors[0].dtype for t in tensors)
        and tensors[0].is_floating_point()
    ):
        return tensors[0].dtype
    return type_promotion(
        *args, type_promotion=ELEMENTWISE_TYPE_PROMOTION_KIND.DEFAULT
    )[1]


def _broadcast_shape(lhs, rhs):
    result = []
    for left, right in zip(reversed(lhs), reversed(rhs)):
        if left == 1:
            result.append(right)
        elif right == 1 or left == right:
            result.append(left)
        else:
            raise ValueError(
                f"shapes {tuple(lhs)} and {tuple(rhs)} are not broadcastable"
            )
    longer = lhs if len(lhs) > len(rhs) else rhs
    result.extend(reversed(longer[: abs(len(lhs) - len(rhs))]))
    return tuple(reversed(result))


def _broadcast_strides(tensor, shape):
    padding = len(shape) - tensor.ndim
    return (0,) * padding + tuple(
        0 if size == 1 else stride
        for size, stride in zip(tensor.shape, tensor.stride())
    )


def _is_non_overlapping_and_dense(tensor):
    expected_stride = 1
    for stride, size in sorted(
        (stride, size)
        for size, stride in zip(tensor.shape, tensor.stride())
        if size > 1
    ):
        if stride != expected_stride:
            return False
        expected_stride *= size
    return True


def _coalesce_layout(shape, strides):
    sizes = []
    merged = [[] for _ in strides]
    for dim, size in enumerate(shape):
        if size == 1:
            continue
        if sizes and all(
            row[-1] == size * stride[dim] for row, stride in zip(merged, strides)
        ):
            sizes[-1] *= size
            for row, stride in zip(merged, strides):
                row[-1] = stride[dim]
        else:
            sizes.append(size)
            for row, stride in zip(merged, strides):
                row.append(stride[dim])
    if not sizes:
        return (1,), tuple((0,) for _ in strides)
    return tuple(sizes), tuple(tuple(row) for row in merged)


def _layout(shape, tensors):
    if all(t.shape == shape and t.is_contiguous() for t in tensors):
        return (tensors[0].numel(),), ((1,),) * len(tensors), True
    if all(
        t.shape == shape and t.stride() == tensors[0].stride() for t in tensors
    ) and _is_non_overlapping_and_dense(tensors[0]):
        return (tensors[0].numel(),), ((1,),) * len(tensors), True
    task_shape, strides = _coalesce_layout(
        shape, tuple(_broadcast_strides(t, shape) for t in tensors)
    )
    return task_shape, strides, False


def _select_block_and_grid(n_elements: int, device: torch.device, linear: bool):
    _, vector_cores = get_device_core_counts(device)
    max_block = 4096 if linear else 1024
    if n_elements <= max_block:
        block_size = min(max_block, max(128, triton.next_power_of_2(n_elements)))
        if n_elements >= 1024 and linear:
            block_size = 512
    else:
        block_size = max_block
    grid = (min(vector_cores, triton.cdiv(n_elements, block_size)),)
    return block_size, grid


def _forward(x, y, out=None):
    if x.device != y.device:
        raise ValueError("x and y must be on the same device")
    shape = x.shape if x.shape == y.shape else _broadcast_shape(x.shape, y.shape)
    if out is None:
        dtype = _result_dtype(x, y)
        out = (
            torch.empty_like(x, dtype=dtype)
            if x.shape == shape
            else torch.empty(shape, dtype=dtype, device=x.device)
        )
    elif out.device != x.device or out.shape != shape:
        raise ValueError("out must have the broadcast output shape and input device")
    n = out.numel()
    if n == 0:
        return out
    task_shape, strides, linear = _layout(shape, (x, y, out))
    block_size, grid = _select_block_and_grid(n, x.device, linear)
    with torch_device_fn.device(x.device):
        if linear:
            _silu_and_mul_linear_kernel[grid](
                x,
                y,
                out,
                n,
                BLOCK_SIZE=block_size,
                **DISABLE_AUTO_BLOCKIFY,
            )
        else:
            _silu_and_mul_strided_kernel[grid](
                x,
                y,
                out,
                n,
                SHAPE=task_shape,
                X_STRIDES=strides[0],
                Y_STRIDES=strides[1],
                OUT_STRIDES=strides[2],
                BLOCK_SIZE=block_size,
                **DISABLE_AUTO_BLOCKIFY,
            )
    return out


class SiluAndMul(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, y):
        ctx.save_for_backward(x, y)
        logger.debug("GEMS_ASCEND SILU_AND_MUL_FORWARD")
        return _forward(x, y)

    @staticmethod
    def backward(ctx, grad_output):
        x, y = ctx.saved_tensors
        need_dx, need_dy = ctx.needs_input_grad[:2]
        logger.debug("GEMS_ASCEND SILU_AND_MUL_BACKWARD")
        dtype = _result_dtype(x, y, grad_output)
        task_shape, strides, linear = _layout(grad_output.shape, (x, y, grad_output))

        def _alloc_grad():
            if linear:
                return torch.empty_like(grad_output, dtype=dtype)
            return torch.empty(grad_output.shape, dtype=dtype, device=x.device)

        dx = _alloc_grad() if need_dx else None
        dy = _alloc_grad() if need_dy else None
        n = grad_output.numel()
        if n and (need_dx or need_dy):
            dx_arg = dx if dx is not None else grad_output
            dy_arg = dy if dy is not None else grad_output
            block_size, grid = _select_block_and_grid(n, x.device, linear)
            with torch_device_fn.device(x.device):
                if linear:
                    _silu_and_mul_backward_linear_kernel[grid](
                        x,
                        y,
                        grad_output,
                        dx_arg,
                        dy_arg,
                        n,
                        NEED_DX=need_dx,
                        NEED_DY=need_dy,
                        BLOCK_SIZE=block_size,
                        **DISABLE_AUTO_BLOCKIFY,
                    )
                else:
                    _silu_and_mul_backward_strided_kernel[grid](
                        x,
                        y,
                        grad_output,
                        dx_arg,
                        dy_arg,
                        n,
                        SHAPE=task_shape,
                        X_STRIDES=strides[0],
                        Y_STRIDES=strides[1],
                        G_STRIDES=strides[2],
                        NEED_DX=need_dx,
                        NEED_DY=need_dy,
                        BLOCK_SIZE=block_size,
                        **DISABLE_AUTO_BLOCKIFY,
                    )
        return dx, dy


def silu_and_mul(A, B):
    logger.debug("GEMS_ASCEND SILU_AND_MUL")
    if not torch.is_grad_enabled() or not (A.requires_grad or B.requires_grad):
        return _forward(A, B)
    return SiluAndMul.apply(A, B)


def silu_and_mul_out(A, B, out):
    logger.debug("GEMS_ASCEND SILU_AND_MUL_OUT")
    return _forward(A, B, out=out)


__all__ = ["silu_and_mul", "silu_and_mul_out"]
