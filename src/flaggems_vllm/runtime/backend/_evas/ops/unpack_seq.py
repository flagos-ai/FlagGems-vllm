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
from flag_gems.runtime.backend._evas.utils.double_die import (
    copy_to_die,
    is_double_die_enabled,
)
from flag_gems.runtime.backend._evas.utils.entry import libentry

from flaggems_vllm.runtime import torch_device_fn

logger = logging.getLogger(__name__)


@libentry()
@triton.jit(do_not_specialize=["features"])
def _unpack_seq_kernel(
    packed_ptr,
    out_ptr,
    starts_ptr,
    lengths_ptr,
    packed_batch_stride,
    packed_time_stride,
    out_token_stride,
    features,
    MAX_LENGTH: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    batch = tl.program_id(0)
    pid_t = tl.program_id(1)
    pid_d = tl.program_id(2)

    seq_len = tl.load(lengths_ptr + batch)
    out_start = tl.load(starts_ptr + batch)
    t_start = pid_t * BLOCK_T
    t_limit = tl.where(seq_len < MAX_LENGTH, seq_len, MAX_LENGTH)
    t_stop = t_start + BLOCK_T
    t_end = tl.where(t_stop < t_limit, t_stop, t_limit)

    feature_offsets = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    valid_feature = feature_offsets < features

    for t in range(t_start, t_end):
        packed_offsets = (
            batch * packed_batch_stride + t * packed_time_stride + feature_offsets
        )
        out_offsets = (out_start + t) * out_token_stride + feature_offsets
        values = tl.load(packed_ptr + packed_offsets, mask=valid_feature, other=0)
        tl.store(out_ptr + out_offsets, values, mask=valid_feature)


def unpack_seq_triton(
    packed_tensor: torch.Tensor,
    lengths: torch.Tensor,
    block_t: int = 64,
    block_d: int = 64,
    *,
    total_tokens: int | None = None,
) -> torch.Tensor:
    logger.debug("GEMS_EVAS UNPACK_SEQ_TRITON")

    if packed_tensor.device.type != "lpu":
        raise RuntimeError("unpack_seq_triton requires an LPU tensor")
    if packed_tensor.ndim < 3:
        raise ValueError("packed_tensor must have shape [B, Lmax, ...features]")
    if lengths.ndim != 1 or lengths.numel() != packed_tensor.shape[0]:
        raise ValueError("lengths must be one-dimensional with one entry per batch")
    if lengths.device != packed_tensor.device:
        raise ValueError("packed_tensor and lengths must be on the same device")
    if (
        block_t <= 0
        or block_t & (block_t - 1)
        or block_d <= 0
        or block_d & (block_d - 1)
    ):
        raise ValueError("block_t and block_d must be positive powers of two")

    if packed_tensor.dtype == torch.float8_e4m3fn:
        unpacked = unpack_seq_triton(
            packed_tensor.contiguous().view(torch.uint8),
            lengths,
            block_t=block_t,
            block_d=block_d,
            total_tokens=total_tokens,
        )
        return unpacked.view(packed_tensor.dtype)

    packed_tensor = packed_tensor.contiguous()
    batch_size, max_length = packed_tensor.shape[:2]
    sequence_lengths = [int(length) for length in lengths.cpu().tolist()]
    if any(
        length < 0 or length > min(max_length, 2**31 - 1) for length in sequence_lengths
    ):
        raise ValueError("each sequence length must fit int32 and be in [0, Lmax]")
    packed_tokens = sum(sequence_lengths)
    if packed_tokens > 2**31 - 1:
        raise NotImplementedError("unpack_seq_triton requires int32 token offsets")
    num_tokens = packed_tokens if total_tokens is None else int(total_tokens)
    output_shape = (num_tokens,) + tuple(packed_tensor.shape[2:])
    features = math.prod(packed_tensor.shape[2:])
    if num_tokens == 0 or features == 0:
        return torch.empty(
            output_shape,
            dtype=packed_tensor.dtype,
            device=packed_tensor.device,
        )

    packed_flat = packed_tensor.reshape(batch_size, max_length, features)
    starts_cpu = torch.tensor(
        list(accumulate(sequence_lengths[:-1], initial=0)), dtype=torch.int32
    )
    lengths_cpu = torch.tensor(sequence_lengths, dtype=torch.int32)
    grid = (
        batch_size,
        triton.cdiv(max_length, block_t),
        triton.cdiv(features, block_d),
    )
    if is_double_die_enabled():
        with torch.lpu.SingleDieMode(die_affinity=0):  # allow-torch-compute
            local_packed = copy_to_die(packed_tensor, die=0).reshape(
                batch_size, max_length, features
            )
            local_out = torch.empty(
                (num_tokens, features),
                dtype=packed_tensor.dtype,
                device=packed_tensor.device,
            )
            starts_device = starts_cpu.to(packed_tensor.device)
            lengths_device = lengths_cpu.to(packed_tensor.device)
            with torch_device_fn.device(packed_tensor.device):
                _unpack_seq_kernel[grid](
                    local_packed,
                    local_out,
                    starts_device,
                    lengths_device,
                    local_packed.stride(0),
                    local_packed.stride(1),
                    local_out.stride(0),
                    features,
                    MAX_LENGTH=max_length,
                    BLOCK_T=block_t,
                    BLOCK_D=block_d,
                    num_warps=1,
                    num_stages=1,
                )
        return local_out.reshape(output_shape)

    out_flat = torch.empty(
        (num_tokens, features),
        dtype=packed_tensor.dtype,
        device=packed_tensor.device,
    )
    starts_device = starts_cpu.to(packed_tensor.device)
    lengths_device = lengths_cpu.to(packed_tensor.device)
    with torch_device_fn.device(packed_tensor.device):
        _unpack_seq_kernel[grid](
            packed_flat,
            out_flat,
            starts_device,
            lengths_device,
            packed_flat.stride(0),
            packed_flat.stride(1),
            out_flat.stride(0),
            features,
            MAX_LENGTH=max_length,
            BLOCK_T=block_t,
            BLOCK_D=block_d,
            num_warps=1,
            num_stages=1,
        )
    return out_flat.reshape(output_shape)


__all__ = ["unpack_seq_triton"]
