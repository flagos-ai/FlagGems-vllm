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

"""Channel-scaled INT8 batched matrix multiplication for Enflame GCU."""

import torch
import triton
import triton.language as tl

from flaggems_vllm.runtime import torch_device_fn
from flaggems_vllm.utils import libentry

_GCU_GRID_X_LIMIT = 65535
_GCU_GRID_Y_LIMIT = 255
_GROUP_M = 8
_MAX_INT32_REDUCTION = (2**31 - 1) // (128 * 128)
_OUTPUT_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


@libentry()
@triton.jit
def bmm_w8a8_int8_kernel(
    a_ptr,
    w_ptr,
    sa_ptr,
    sw_ptr,
    out_ptr,
    M,
    N,
    K,
    stride_ab,
    stride_am,
    stride_ak,
    stride_wb,
    stride_wk,
    stride_wn,
    stride_sab,
    stride_sam,
    stride_swb,
    stride_swn,
    stride_ob,
    stride_om,
    stride_on,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    EVEN_M: tl.constexpr,
    EVEN_N: tl.constexpr,
    EVEN_K: tl.constexpr,
):
    pid = tl.program_id(0)
    batch = tl.program_id(1).to(tl.int64)
    grid_m = tl.cdiv(M, BLOCK_M)
    grid_n = tl.cdiv(N, BLOCK_N)
    width = GROUP_M * grid_n
    group_id = pid // width
    first_m = group_id * GROUP_M
    group_size = min(grid_m - first_m, GROUP_M)
    pid_m = first_m + (pid % group_size)
    pid_n = (pid % width) // group_size

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    a_ptrs = (
        a_ptr
        + batch * stride_ab
        + offs_m[:, None].to(tl.int64) * stride_am
        + offs_k[None, :].to(tl.int64) * stride_ak
    )
    w_ptrs = (
        w_ptr
        + batch * stride_wb
        + offs_k[:, None].to(tl.int64) * stride_wk
        + offs_n[None, :].to(tl.int64) * stride_wn
    )

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.int32)
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        k_remaining = K - k * BLOCK_K
        if EVEN_M and EVEN_K:
            a = tl.load(a_ptrs)
        else:
            a = tl.load(
                a_ptrs,
                mask=(offs_m[:, None] < M) & (offs_k[None, :] < k_remaining),
                other=0,
            )
        if EVEN_N and EVEN_K:
            b = tl.load(w_ptrs)
        else:
            b = tl.load(
                w_ptrs,
                mask=(offs_k[:, None] < k_remaining) & (offs_n[None, :] < N),
                other=0,
            )
        acc = tl.dot(a, b, acc, out_dtype=tl.int32)
        a_ptrs += BLOCK_K * stride_ak
        w_ptrs += BLOCK_K * stride_wk

    sa = tl.load(
        sa_ptr + batch * stride_sab + offs_m * stride_sam,
        mask=offs_m < M,
        other=0.0,
    )
    sw = tl.load(
        sw_ptr + batch * stride_swb + offs_n * stride_swn,
        mask=offs_n < N,
        other=0.0,
    )
    value = acc.to(tl.float32) * sa[:, None] * sw[None, :]
    out_ptrs = (
        out_ptr
        + batch * stride_ob
        + offs_m[:, None].to(tl.int64) * stride_om
        + offs_n[None, :].to(tl.int64) * stride_on
    )
    if EVEN_M and EVEN_N:
        tl.store(out_ptrs, value.to(out_ptr.dtype.element_ty))
    else:
        tl.store(
            out_ptrs,
            value.to(out_ptr.dtype.element_ty),
            mask=(offs_m[:, None] < M) & (offs_n[None, :] < N),
        )


@libentry()
@triton.jit
def bmm_w8a8_int8_zero_kernel(out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    step = num_progs * BLOCK
    for start in range(pid * BLOCK, n_elements, step):
        offs = start + tl.arange(0, BLOCK)
        value = tl.zeros((BLOCK,), dtype=tl.float32).to(out_ptr.dtype.element_ty)
        tl.store(out_ptr + offs, value, mask=offs < n_elements)


def _pick_tiles(rows, columns, reduction):
    if rows <= 16:
        block_m = 16
        num_warps = 4
    elif rows <= 64:
        block_m = 64
        num_warps = 8
    elif rows <= 128:
        block_m = 128
        num_warps = 8
    else:
        block_m = 256
        num_warps = 8
    block_n = 256 if (rows > 128 and columns >= 256) else 128
    if reduction >= 512:
        block_k = 256
    elif reduction >= 128:
        block_k = 128
    elif reduction < 64:
        block_k = 32
    else:
        block_k = 64
    num_stages = 2
    if rows <= 512 and columns <= 512 and block_m > 128:
        block_m = 128
        block_n = 128
        num_warps = 4
        num_stages = 1
        if reduction >= 256:
            block_k = max(block_k, 256)
    if columns < 128:
        block_k = min(block_k, 128)
        block_n = 64 if columns > 64 else 32
    if num_warps > 4 and (block_m * block_n) < 8192:
        num_warps = 4
    return block_m, block_n, block_k, num_warps, num_stages, _GROUP_M


def _launch_tile(
    a,
    w,
    sa,
    sw,
    out,
    rows,
    columns,
    reduction,
    batch,
    block_m,
    block_n,
    block_k,
    num_warps,
    num_stages,
    group_m,
):
    grid = (
        triton.cdiv(rows, block_m) * triton.cdiv(columns, block_n),
        batch,
    )
    with torch_device_fn.device(a.device):
        bmm_w8a8_int8_kernel[grid](
            a,
            w,
            sa,
            sw,
            out,
            rows,
            columns,
            reduction,
            a.stride(0),
            a.stride(1),
            a.stride(2),
            w.stride(0),
            w.stride(1),
            w.stride(2),
            sa.stride(0),
            sa.stride(1),
            sw.stride(0),
            sw.stride(-1),
            out.stride(0),
            out.stride(1),
            out.stride(2),
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            GROUP_M=group_m,
            EVEN_M=rows % block_m == 0,
            EVEN_N=columns % block_n == 0,
            EVEN_K=reduction % block_k == 0,
            num_warps=num_warps,
            num_stages=num_stages,
        )


def bmm_w8a8_int8(
    activation: torch.Tensor,
    weight: torch.Tensor,
    activation_scale: torch.Tensor,
    weight_scale: torch.Tensor,
    out_dtype: torch.dtype = torch.bfloat16,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Channel-scaled INT8 A[B,M,K] @ W[B,K,N] with INT32 accumulation.

    A is contiguous; W is a transpose view of contiguous [B,N,K] storage.
    Contiguous FP32 scales have shapes [B,M] / [B,N], optionally [B,M,1]
    / [B,1,N]. Inputs are prequantized; batch broadcasting is unsupported.
    """
    if activation.ndim != 3 or weight.ndim != 3:
        raise ValueError("expected activation[B,M,K] and weight[B,K,N]")
    batch, rows, reduction = activation.shape
    columns = weight.shape[2]
    if weight.shape[:2] != (batch, reduction):
        raise ValueError("batch and reduction dimensions must match")
    if activation.dtype != torch.int8 or weight.dtype != torch.int8:
        raise TypeError("activation and weight must be signed INT8 tensors")
    if any(
        tensor.device != activation.device
        for tensor in (weight, activation_scale, weight_scale)
    ):
        raise ValueError("inputs and scales must be on the same device")
    if not activation.is_contiguous() or not weight.transpose(1, 2).is_contiguous():
        raise ValueError("expected contiguous activation and column-major weight")
    if activation_scale.shape not in ((batch, rows), (batch, rows, 1)):
        raise ValueError("activation_scale must have shape [B,M] or [B,M,1]")
    if weight_scale.shape not in ((batch, columns), (batch, 1, columns)):
        raise ValueError("weight_scale must have shape [B,N] or [B,1,N]")
    if any(
        scale.dtype != torch.float32 or not scale.is_contiguous()
        for scale in (activation_scale, weight_scale)
    ):
        raise TypeError("scales must be contiguous FP32 tensors")
    if any(scale.requires_grad for scale in (activation_scale, weight_scale)):
        raise NotImplementedError("bmm_w8a8_int8 is forward-only")
    if out_dtype not in _OUTPUT_DTYPES:
        raise TypeError("output dtype must be bfloat16, float16 or float32")
    if out is None:
        out = torch.empty(
            (batch, rows, columns), dtype=out_dtype, device=activation.device
        )
    elif (
        out.shape != (batch, rows, columns)
        or out.dtype != out_dtype
        or out.device != activation.device
        or not out.is_contiguous()
        or out.requires_grad
    ):
        raise ValueError(
            "out must have matching shape, dtype and device, be contiguous "
            "and not require gradients"
        )
    if out.numel() and any(
        out.untyped_storage().data_ptr() == tensor.untyped_storage().data_ptr()
        for tensor in (activation, weight, activation_scale, weight_scale)
    ):
        raise ValueError("out must not share storage with an input")
    if out.numel() == 0:
        return out
    if reduction > _MAX_INT32_REDUCTION:
        raise NotImplementedError("reduction may overflow signed INT32 accumulation")
    if reduction == 0:
        n_elements = out.numel()
        block = 1024
        grid = (min(triton.cdiv(n_elements, block), _GCU_GRID_X_LIMIT),)
        with torch_device_fn.device(out.device):
            bmm_w8a8_int8_zero_kernel[grid](out, n_elements, BLOCK=block, num_warps=4)
        return out

    block_m, block_n, block_k, num_warps, num_stages, group_m = _pick_tiles(
        rows, columns, reduction
    )
    tiles_m = triton.cdiv(rows, block_m)
    if tiles_m > _GCU_GRID_X_LIMIT:
        raise NotImplementedError("row tiles exceed the GCU grid.x limit")
    max_tiles_n = max(1, _GCU_GRID_X_LIMIT // tiles_m)
    tiles_n = triton.cdiv(columns, block_n)
    n_chunk = max_tiles_n * block_n if tiles_n > max_tiles_n else columns

    for b0 in range(0, batch, _GCU_GRID_Y_LIMIT):
        count = min(_GCU_GRID_Y_LIMIT, batch - b0)
        if count == batch:
            a_b, w_b, sa_b, sw_b, out_b = (
                activation,
                weight,
                activation_scale,
                weight_scale,
                out,
            )
        else:
            a_b = activation.narrow(0, b0, count)
            w_b = weight.narrow(0, b0, count)
            sa_b = activation_scale.narrow(0, b0, count)
            sw_b = weight_scale.narrow(0, b0, count)
            out_b = out.narrow(0, b0, count)
        for n0 in range(0, columns, n_chunk):
            width = min(n_chunk, columns - n0)
            if width == columns:
                w_c, sw_c, out_c = w_b, sw_b, out_b
            else:
                w_c = w_b.narrow(2, n0, width)
                out_c = out_b.narrow(2, n0, width)
                if sw_b.ndim == 2:
                    sw_c = sw_b.narrow(1, n0, width)
                else:
                    sw_c = sw_b.narrow(2, n0, width)
            _launch_tile(
                a_b,
                w_c,
                sa_b,
                sw_c,
                out_c,
                rows,
                width,
                reduction,
                count,
                block_m,
                block_n,
                block_k,
                num_warps,
                num_stages,
                group_m,
            )
    return out
