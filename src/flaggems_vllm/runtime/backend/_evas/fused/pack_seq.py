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

import math

import torch
import triton
import triton.language as tl
from flag_gems.runtime.backend._evas.utils.entry import libentry

from flaggems_vllm.runtime import torch_device_fn


@triton.jit
def _pack_seq_body(
    x_ptr,
    out_ptr,
    starts_ptr,
    lengths_ptr,
    batch,
    features,
    x_token_stride,
    x_feature_stride,
    out_batch_stride,
    out_time_stride,
    out_feature_stride,
    LMAX: tl.constexpr,
    PAD_VALUE: tl.constexpr,
    PAD_IS_UINT8: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_t = tl.program_id(1)
    pid_d = tl.program_id(2)
    time_offsets = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
    feature_offsets = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    valid_time_block = time_offsets < LMAX
    seq_len = tl.load(lengths_ptr + batch)
    input_start = tl.load(starts_ptr + batch)
    valid_time = (time_offsets < seq_len) & valid_time_block
    safe_input_row = tl.where(valid_time, input_start + time_offsets, 0)
    valid_feature = feature_offsets < features
    block_mask = valid_time_block[:, None] & valid_feature[None, :]

    input_ptrs = (
        x_ptr
        + safe_input_row[:, None] * x_token_stride
        + feature_offsets[None, :] * x_feature_stride
    )
    output_ptrs = (
        out_ptr
        + batch * out_batch_stride
        + time_offsets[:, None] * out_time_stride
        + feature_offsets[None, :] * out_feature_stride
    )
    input_values = tl.load(input_ptrs, mask=block_mask, other=0)
    if PAD_IS_UINT8:
        pad_values = tl.full([BLOCK_T, BLOCK_D], PAD_VALUE, tl.uint8)
    else:
        pad_values = tl.full([BLOCK_T, BLOCK_D], PAD_VALUE, tl.float32)
    output_values = tl.where(valid_time[:, None], input_values, pad_values)
    tl.store(output_ptrs, output_values, mask=block_mask)


@libentry()
@triton.jit(do_not_specialize=["features"])
def _pack_seq_kernel(
    x,
    out,
    starts,
    lengths,
    features,
    x_token_stride,
    x_feature_stride,
    out_batch_stride,
    out_time_stride,
    out_feature_stride,
    LMAX: tl.constexpr,
    PAD_VALUE: tl.constexpr,
    PAD_IS_UINT8: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    batch = tl.program_id(0)
    _pack_seq_body(
        x,
        out,
        starts,
        lengths,
        batch,
        features,
        x_token_stride,
        x_feature_stride,
        out_batch_stride,
        out_time_stride,
        out_feature_stride,
        LMAX,
        PAD_VALUE,
        PAD_IS_UINT8,
        BLOCK_T,
        BLOCK_D,
    )


def _pad_value(x, pad_value):
    is_uint8 = x.dtype == torch.uint8
    is_fp8 = x.dtype == torch.float8_e4m3fn
    if is_uint8:
        if not isinstance(pad_value, int) or not 0 <= pad_value <= 255:
            raise ValueError(
                f"uint8 pack requires an integer pad in [0, 255], got {pad_value!r}"
            )
        return int(pad_value), is_uint8, is_fp8
    if is_fp8:
        value = torch.tensor([pad_value], dtype=torch.float32)
        return (
            int(value.to(torch.float8_e4m3fn).view(torch.uint8).item()),
            is_uint8,
            is_fp8,
        )
    return float(pad_value), is_uint8, is_fp8


def _launch_single(
    x, out, starts, lengths, features, max_length, pad_value, is_uint8, block_t, block_d
):
    grid = (
        lengths.numel(),
        triton.cdiv(max_length, block_t),
        triton.cdiv(features, block_d),
    )
    with torch_device_fn.device(x.device):
        _pack_seq_kernel[grid](
            x,
            out,
            starts,
            lengths,
            features,
            *x.stride(),
            *out.stride(),
            LMAX=max_length,
            PAD_VALUE=pad_value,
            PAD_IS_UINT8=is_uint8,
            BLOCK_T=block_t,
            BLOCK_D=block_d,
            num_warps=1,
            num_stages=1,
        )


def pack_seq_triton(
    x: torch.Tensor,
    lengths: torch.Tensor,
    pad_value: float | int = -float("inf"),
    block_t: int = 64,
    block_d: int = 64,
    *,
    max_length: int | None = None,
) -> torch.Tensor:
    if x.device.type != "lpu":
        raise RuntimeError("pack_seq_triton requires an LPU tensor")
    if x.ndim < 2:
        raise ValueError("x must have shape [N, ...features]")
    if lengths.ndim != 1 or lengths.numel() == 0:
        raise ValueError("lengths must be a nonempty one-dimensional tensor")
    if lengths.device != x.device:
        raise ValueError("x and lengths must be on the same device")
    if (
        block_t <= 0
        or block_t & (block_t - 1)
        or block_d <= 0
        or block_d & (block_d - 1)
    ):
        raise ValueError("block_t and block_d must be positive powers of two")

    if x.dtype == torch.float8_e4m3fn:
        # Packing preserves FP8 bits; the SDK's vector select has no FP8 type.
        # Encode only the padding scalar, then reuse the exact-byte copy path.
        pad_byte = (
            torch.tensor(pad_value, dtype=torch.float32, device="cpu")
            .to(x.dtype)
            .view(torch.uint8)
            .item()
        )
        packed = pack_seq_triton(
            x.contiguous().view(torch.uint8),
            lengths,
            pad_value=pad_byte,
            block_t=block_t,
            block_d=block_d,
        )
        return packed.view(x.dtype)

    pad_constexpr, is_uint8, is_fp8 = _pad_value(x, pad_value)
    x = x.contiguous()
    num_tokens = x.shape[0]
    features = math.prod(x.shape[1:])
    lengths_cpu = lengths.to(device="cpu", dtype=torch.int32)
    if torch.any(lengths_cpu < 0):  # allow-torch-compute
        raise ValueError("sequence lengths must be nonnegative")
    if int(lengths_cpu.sum().item()) > num_tokens:
        raise ValueError("the sum of lengths must not exceed x.shape[0]")
    max_length = int(lengths_cpu.max().item())
    output_shape = (lengths.numel(), max_length) + tuple(x.shape[1:])
    out = torch.ops.lpu.empty_with_format(
        output_shape, dtype=x.dtype, device=x.device, split_dim=len(output_shape) - 1
    )
    if max_length == 0 or features == 0:
        return out

    if is_fp8:
        x_work = torch.ops.lpu.empty_with_format(
            list(x.shape), dtype=torch.uint8, device=x.device, split_dim=x.ndim - 1
        )
        x_work.copy_(x.view(torch.uint8))
        out_work = torch.ops.lpu.empty_with_format(
            output_shape,
            dtype=torch.uint8,
            device=x.device,
            split_dim=len(output_shape) - 1,
        )
    else:
        x_work, out_work = x, out

    starts_cpu = torch.zeros_like(lengths_cpu)
    if lengths_cpu.numel() > 1:
        starts_cpu[1:] = torch.cumsum(lengths_cpu[:-1], dim=0)  # allow-torch-compute

    starts = starts_cpu.to(device=x.device)
    lengths_local = lengths_cpu.to(device=x.device)
    _launch_single(
        x_work.reshape(num_tokens, features),
        out_work.reshape(lengths.numel(), max_length, features),
        starts,
        lengths_local,
        features,
        max_length,
        pad_constexpr,
        is_uint8 or is_fp8,
        block_t,
        block_d,
    )

    if is_fp8:
        out.copy_(out_work.view(torch.float8_e4m3fn))
    return out


__all__ = ["pack_seq_triton"]
