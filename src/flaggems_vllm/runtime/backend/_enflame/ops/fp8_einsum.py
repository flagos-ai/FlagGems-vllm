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
from typing import Optional, Sequence

import torch
import triton
import triton.language as tl

from flaggems_vllm.runtime import device as runtime_device
from flaggems_vllm.runtime import torch_device_fn

logger = logging.getLogger(__name__)

_GCU_GRID_X_LIMIT = 65535
_GCU_GRID_YZ_LIMIT = 255
_BLOCK_N = 128
_BLOCK_K = 128


@triton.jit
def _fp8_einsum_bhr_kernel(
    X,
    Y,
    XS,
    YS,
    OUT,
    B,
    R,
    stride_xb,
    stride_xh,
    stride_yh,
    stride_yd,
    stride_xsb,
    stride_xsh,
    stride_xsk,
    stride_ysh,
    stride_ysd,
    stride_ysk,
    stride_ob,
    stride_oh,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    tl.static_assert(BLOCK_N == 128)
    tl.static_assert(BLOCK_K == 128)

    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_h = tl.program_id(2)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    masks_m = offs_m < B

    x_base = X + pid_h * stride_xh + offs_m * stride_xb
    y_base = Y + pid_h * stride_yh + offs_n * stride_yd
    xs_base = XS + pid_h * stride_xsh + offs_m * stride_xsb
    ys_base = YS + pid_h * stride_ysh + pid_n * stride_ysd

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for kb in range(0, tl.cdiv(R, BLOCK_K)):
        k_offs = kb * BLOCK_K + offs_k
        a = tl.load(x_base[:, None] + k_offs[None, :], mask=masks_m[:, None])
        b = tl.load(y_base[None, :] + k_offs[:, None])
        a_s = tl.load(xs_base + kb * stride_xsk, mask=masks_m)
        b_s = tl.load(ys_base + kb * stride_ysk)
        acc += tl.dot(a, b) * (a_s * b_s)[:, None]

    if OUT.dtype.element_ty == tl.bfloat16:
        c = acc.to(tl.bfloat16)
    elif OUT.dtype.element_ty == tl.float16:
        c = acc.to(tl.float16)
    else:
        c = acc.to(tl.float32)

    out_ptrs = OUT + pid_h * stride_oh + offs_m[:, None] * stride_ob + offs_n[None, :]
    tl.store(out_ptrs, c, mask=masks_m[:, None])


def fp8_einsum(
    equation: str,
    x: torch.Tensor,
    xs: torch.Tensor,
    y: torch.Tensor,
    ys: torch.Tensor,
    block_size: Sequence[int] = (128, 128),
    output_dtype: torch.dtype = torch.bfloat16,
    *,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Compute block-scaled FP8 ``bhr,hdr->bhd`` on Enflame GCU.

    ``x[b,h,r]`` and ``y[h,d,r]`` contain E4M3 data. FP32 scales have shapes
    ``xs[b,h,r/128]`` and ``ys[h,d/128,r/128]``. The reduction and output
    feature dimensions must be multiples of 128. Inputs may be strided,
    provided the data tensors have a contiguous last dimension.

    Return a new tensor, or write into and return ``out``. Output supports
    BF16 (default), FP16 and FP32. This is an inference-only operator.
    """
    if equation != "bhr,hdr->bhd":
        raise NotImplementedError("fp8_einsum only supports 'bhr,hdr->bhd'")
    if tuple(block_size) != (128, 128):
        raise NotImplementedError("fp8_einsum requires 128x128 scale blocks")
    if output_dtype not in (torch.bfloat16, torch.float16, torch.float32):
        raise NotImplementedError("output_dtype must be bfloat16, float16 or float32")
    inputs = (x, xs, y, ys)
    if any(t.layout != torch.strided or t.ndim != 3 for t in inputs):
        raise ValueError("inputs must be strided rank-3 tensors")
    if any(t.device != x.device for t in inputs):
        raise ValueError("all inputs must be on the same device")
    if x.device.type != runtime_device.name:
        raise NotImplementedError("fp8_einsum requires an Enflame GCU device")
    if x.dtype != torch.float8_e4m3fn or y.dtype != torch.float8_e4m3fn:
        raise NotImplementedError("x and y must have dtype float8_e4m3fn")
    if xs.dtype != torch.float32 or ys.dtype != torch.float32:
        raise NotImplementedError("xs and ys must have dtype float32")
    if any(t.requires_grad for t in inputs):
        raise NotImplementedError("fp8_einsum does not support autograd")

    b, h, r = x.shape
    h2, d, r2 = y.shape
    if h2 != h or r2 != r:
        raise ValueError("x and y head/reduction dimensions must match")
    if r % 128 or d % 128:
        raise NotImplementedError("r and d must be multiples of 128")
    if xs.shape != (b, h, r // 128) or ys.shape != (h, d // 128, r // 128):
        raise ValueError("scale shapes do not match the 128x128 block grid")
    if x.stride(-1) != 1 or y.stride(-1) != 1:
        raise NotImplementedError("x and y must have a contiguous last dimension")

    if out is None:
        out = torch.empty((b, h, d), device=x.device, dtype=output_dtype)
    else:
        if (
            out.shape != (b, h, d)
            or out.device != x.device
            or out.dtype != output_dtype
        ):
            raise ValueError("out must match the output shape, device and dtype")
        if out.layout != torch.strided or out.requires_grad:
            raise ValueError("out must be a strided tensor without autograd")
        # Dense last dimensions and monotonically separated rows exclude
        # overlapping output views while allowing padded output buffers.
        if (
            out.stride(-1) != 1
            or out.stride(1) < d
            or out.stride(0) < h * out.stride(1)
        ):
            raise ValueError("out must have non-overlapping rows in [b,h,d] order")
        if out.numel() and any(
            out.untyped_storage().data_ptr() == t.untyped_storage().data_ptr()
            for t in inputs
        ):
            raise ValueError("out must not share storage with an input")

    if out.numel() == 0:
        return out

    block_m = 16 if b <= 16 else (32 if b <= 64 else 64)
    num_pid_m = triton.cdiv(b, block_m)
    num_pid_n = d // _BLOCK_N
    if (
        num_pid_m > _GCU_GRID_X_LIMIT
        or num_pid_n > _GCU_GRID_YZ_LIMIT
        or h > _GCU_GRID_YZ_LIMIT
    ):
        raise NotImplementedError(
            f"fp8_einsum: GCU grid limits exceeded for b={b}, h={h}, d={d}"
        )

    with torch_device_fn.device(x.device):
        _fp8_einsum_bhr_kernel[(num_pid_m, num_pid_n, h)](
            x,
            y,
            xs,
            ys,
            out,
            b,
            r,
            x.stride(0),
            x.stride(1),
            y.stride(0),
            y.stride(1),
            xs.stride(0),
            xs.stride(1),
            xs.stride(2),
            ys.stride(0),
            ys.stride(1),
            ys.stride(2),
            out.stride(0),
            out.stride(1),
            BLOCK_M=block_m,
            BLOCK_N=_BLOCK_N,
            BLOCK_K=_BLOCK_K,
            num_warps=4,
            num_stages=2,
        )
    return out
