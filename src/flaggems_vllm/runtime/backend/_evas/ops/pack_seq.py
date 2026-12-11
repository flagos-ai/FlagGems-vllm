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
import math
from itertools import accumulate

import torch
import triton
import triton.language as tl
from flag_gems.runtime.backend._evas.utils.entry import libentry

from flaggems_vllm.runtime import torch_device_fn

logger = logging.getLogger(__name__)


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
    logger.debug("GEMS_EVAS PACK_SEQ_TRITON")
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
            torch.tensor(pad_value, dtype=x.dtype, device="cpu")
            .view(torch.uint8)
            .item()
        )
        packed = pack_seq_triton(
            x.contiguous().view(torch.uint8),
            lengths,
            pad_value=pad_byte,
            block_t=block_t,
            block_d=block_d,
            max_length=max_length,
        )
        return packed.view(x.dtype)

    is_uint8 = x.dtype == torch.uint8
    if is_uint8 and (not isinstance(pad_value, int) or not 0 <= pad_value <= 255):
        raise ValueError(
            f"uint8 pack requires an integer pad in [0, 255], got {pad_value!r}"
        )
    pad_constexpr = int(pad_value) if is_uint8 else float(pad_value)
    x = x.contiguous()
    num_tokens = x.shape[0]
    features = math.prod(x.shape[1:])
    sequence_lengths = [int(length) for length in lengths.cpu().tolist()]
    if any(length < 0 or length > 2**31 - 1 for length in sequence_lengths):
        raise ValueError("sequence lengths must fit nonnegative int32")
    if sum(sequence_lengths) > min(num_tokens, 2**31 - 1):
        raise ValueError("the sum of lengths must fit int32 and not exceed x.shape[0]")
    inferred_max_length = max(sequence_lengths)
    if max_length is None:
        max_length = inferred_max_length
    else:
        max_length = int(max_length)
        if max_length < inferred_max_length or max_length > 2**31 - 1:
            raise ValueError("max_length must fit int32 and be >= max(lengths)")
    output_shape = (lengths.numel(), max_length) + tuple(x.shape[1:])
    out = torch.ops.lpu.empty_with_format(
        output_shape, dtype=x.dtype, device=x.device, split_dim=len(output_shape) - 1
    )
    if max_length == 0 or features == 0:
        return out

    starts_cpu = torch.tensor(
        list(accumulate(sequence_lengths[:-1], initial=0)), dtype=torch.int32
    )
    lengths_cpu = torch.tensor(sequence_lengths, dtype=torch.int32)
    starts = starts_cpu.to(device=x.device)
    lengths_local = lengths_cpu.to(device=x.device)
    _launch_single(
        x.reshape(num_tokens, features),
        out.reshape(lengths.numel(), max_length, features),
        starts,
        lengths_local,
        features,
        max_length,
        pad_constexpr,
        is_uint8,
        block_t,
        block_d,
    )

    return out


__all__ = ["pack_seq_triton"]
