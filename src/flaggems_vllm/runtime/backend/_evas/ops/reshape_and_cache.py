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

from flaggems_vllm.runtime import torch_device_fn
from flaggems_vllm.utils.tensor_wrapper import StridedBuffer

logger = logging.getLogger(__name__)


@libentry()
@triton.jit
def reshape_and_cache_kernel(
    key,
    value,
    key_cache,
    value_cache,
    slot_mapping,
    key_stride_0,
    key_stride_1,
    value_stride_0,
    value_stride_1,
    k_block_stride,
    k_head_stride,
    k_x_stride,
    v_block_stride,
    v_head_stride,
    head_size,
    block_size,
    x,
    num_x,
    NUM_X_POW2: tl.constexpr,
    X_POW2: tl.constexpr,
    HEAD_DIM_POW2: tl.constexpr,
):
    head_idx = tl.program_id(0)
    token_idx = tl.program_id(1)
    slot_idx = tl.load(slot_mapping + token_idx)
    if slot_idx < 0:
        return

    block_idx = slot_idx // block_size
    block_offset = slot_idx % block_size

    # Key cache layout: [num_blocks, num_heads, head_size // x, block_size, x].
    # Use pure 2D [num_x, x] addressing (zero vector div/mod -> pure DMA).
    x_idx = tl.arange(0, NUM_X_POW2)
    x_off = tl.arange(0, X_POW2)
    k_mask = (x_idx[:, None] < num_x) & (x_off[None, :] < x)
    src_k = (
        key
        + token_idx * key_stride_0
        + head_idx * key_stride_1
        + x_idx[:, None] * x
        + x_off[None, :]
    )
    dst_k = (
        key_cache
        + block_idx * k_block_stride
        + head_idx * k_head_stride
        + x_idx[:, None] * k_x_stride
        + block_offset * x
        + x_off[None, :]
    )
    tgt_key = tl.load(src_k, mask=k_mask)
    tl.store(dst_k, tgt_key, mask=k_mask)

    # Value cache layout: [num_blocks, num_heads, head_size, block_size].
    offs_d = tl.arange(0, HEAD_DIM_POW2)
    v_mask = offs_d < head_size
    src_v = value + token_idx * value_stride_0 + head_idx * value_stride_1 + offs_d
    dst_v = (
        value_cache
        + block_idx * v_block_stride
        + head_idx * v_head_stride
        + offs_d * block_size
        + block_offset
    )
    tgt_value = tl.load(src_v, mask=v_mask)
    tl.store(dst_v, tgt_value, mask=v_mask)


@libentry()
@triton.jit
def _slot_words_to_i32(out, low, high, COUNT, BLOCK: tl.constexpr):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = index < COUNT
    lo = tl.load(low + 2 * index, valid, other=0)
    hi = tl.load(high + 2 * index, valid, other=0)
    # Valid nonnegative slots fit the checked I32 cache address range. Every
    # negative Int64 value, including INT64_MIN, retains the original skip.
    tl.store(out + index, tl.where(hi < 0, -1, lo), valid)


def _slot_indices_i32(slot_mapping, capacity):
    if slot_mapping.dtype not in (torch.int32, torch.int64) or slot_mapping.ndim != 1:
        raise TypeError("slot_mapping must be a one-dimensional integer tensor")
    if capacity > 2147483647 or 2 * slot_mapping.numel() > 2147483647:
        raise OverflowError("EVAS slot_mapping offsets exceed int32")
    source = slot_mapping
    if not source.is_contiguous() or source.storage_offset():
        source = torch.empty(
            slot_mapping.shape, dtype=slot_mapping.dtype, device=slot_mapping.device
        )
        source.copy_(slot_mapping)
    if source.dtype == torch.int32:
        return source
    output = torch.empty(source.shape, dtype=torch.int32, device=source.device)
    if source.numel():
        low = StridedBuffer(source, shape=source.shape, strides=(2,), dtype=torch.int32)
        high = StridedBuffer(
            source, shape=source.shape, strides=(2,), dtype=torch.int32, offset=1
        )
        with torch_device_fn.device(source.device):
            _slot_words_to_i32[(triton.cdiv(source.numel(), 512),)](
                output, low, high, source.numel(), 512, num_warps=1, num_stages=1
            )
    return output


def reshape_and_cache(
    key,  # [num_tokens, num_heads, head_size]
    value,  # [num_tokens, num_heads, head_size]
    key_cache,  # [num_blocks, num_heads, head_size/x, block_size, x]
    value_cache,  # [num_blocks, num_heads, head_size, block_size]
    slot_mapping,  # [num_tokens]
    kv_cache_dtype,
    k_scale,
    v_scale,
):
    logger.debug("GEMS_EVAS RESHAPE_AND_CACHE")
    num_tokens = slot_mapping.size(0)
    if num_tokens == 0:
        return
    num_heads = key.size(1)
    head_size = key.size(2)
    block_size = key_cache.size(3)
    x = key_cache.size(4)
    num_x = head_size // x

    if key.stride(2) != 1 or (
        key.device.type == "lpu"
        and key.split_dim() != -1
        and (not key.is_contiguous() or key.storage_offset() != 0)
    ):
        key = key.contiguous()
    if value.stride(2) != 1 or (
        value.device.type == "lpu"
        and value.split_dim() != -1
        and (not value.is_contiguous() or value.storage_offset() != 0)
    ):
        value = value.contiguous()

    if max(key_cache.numel(), value_cache.numel()) > 2147483647:
        raise OverflowError("EVAS KV cache offsets exceed int32")
    slot_mapping = _slot_indices_i32(slot_mapping, key_cache.shape[0] * block_size)

    grid = (num_heads, num_tokens)
    with torch_device_fn.device(key.device):
        reshape_and_cache_kernel[grid](
            key,
            value,
            key_cache,
            value_cache,
            slot_mapping,
            key.stride(0),
            key.stride(1),
            value.stride(0),
            value.stride(1),
            key_cache.stride(0),
            key_cache.stride(1),
            key_cache.stride(2),
            value_cache.stride(0),
            value_cache.stride(1),
            head_size,
            block_size,
            x,
            num_x,
            NUM_X_POW2=triton.next_power_of_2(num_x),
            X_POW2=triton.next_power_of_2(x),
            HEAD_DIM_POW2=triton.next_power_of_2(head_size),
            num_warps=1,
            num_stages=1,
        )
