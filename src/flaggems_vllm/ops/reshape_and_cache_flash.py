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

from flaggems_vllm.config import use_c_extension
from flaggems_vllm.runtime import torch_device_fn
from flaggems_vllm.utils import libentry

from .reshape_and_cache_flash_strided import reshape_and_cache_flash_strided

logger = logging.getLogger(__name__)

_FLOAT_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
_UNQUANTIZED_KV_DTYPES = (None, "auto", "half", "bfloat16", "float", "float32")


def _validate_shapes(key, value, key_cache, value_cache, slot_mapping):
    if key.ndim != 3 or value.shape != key.shape:
        raise ValueError("Key and value must have equal [tokens, heads, dim] shapes")
    if (
        key_cache.ndim != 4
        or key_cache.shape != value_cache.shape
        or key.shape[1:] != key_cache.shape[2:]
    ):
        raise ValueError("K/V cache shapes must match the input head dimensions")
    if slot_mapping.ndim != 1:
        raise ValueError("Slot mapping must be a 1D integer vector of token slots")


def _validate_common(key, value, key_cache, value_cache, slot_mapping):
    if any(
        tensor.device != key.device
        for tensor in (value, key_cache, value_cache, slot_mapping)
    ):
        raise ValueError("K/V inputs, caches and slots must be on the same device")
    if (
        not slot_mapping.is_contiguous()
        or slot_mapping.dtype not in (torch.int32, torch.int64)
        or slot_mapping.numel() > key.shape[0]
    ):
        raise ValueError(
            "Slot mapping must be a contiguous integer vector of token slots"
        )


def _validate_unquantized_inputs(key, value, key_cache, value_cache):
    if key.dtype not in _FLOAT_DTYPES or any(
        tensor.dtype != key.dtype for tensor in (value, key_cache, value_cache)
    ):
        raise ValueError("K/V inputs and caches must share an unquantized float dtype")


def _needs_strided_writer(key, value, key_cache, value_cache):
    num_heads = key.size(1)
    head_size = key.size(2)
    return (
        key.stride(1) != head_size
        or key.stride(2) != 1
        or value.stride(1) != head_size
        or value.stride(2) != 1
        or key_cache.stride(0) != value_cache.stride(0)
        or key_cache.stride(1) != num_heads * head_size
        or key_cache.stride(2) != head_size
        or key_cache.stride(3) != 1
        or value_cache.stride(1) != num_heads * head_size
        or value_cache.stride(2) != head_size
        or value_cache.stride(3) != 1
    )


@libentry()
@triton.jit
def reshape_and_cache_flash_kernel(
    key,
    value,
    key_cache,
    value_cache,
    slot_mapping,
    block_stride,
    key_stride,
    value_stride,
    num_heads,
    head_size,
    block_size,
    k_scale,
    v_scale,
    n: tl.constexpr,
):
    token_idx = tl.program_id(0)
    slot_idx = tl.load(slot_mapping + token_idx)
    if slot_idx < 0:
        return

    block_idx = slot_idx // block_size
    block_offset = slot_idx % block_size
    i = tl.arange(0, triton.next_power_of_2(n))
    mask = i < n

    src_key_idx = token_idx * key_stride + i
    src_value_idx = token_idx * value_stride + i
    head_idx = i // head_size
    head_offset = i % head_size
    tgt_key_value_idx = (
        block_idx * block_stride
        + block_offset * num_heads * head_size
        + head_idx * head_size
        + head_offset
    )

    tgt_key = tl.load(key + src_key_idx, mask=mask)
    tgt_value = tl.load(value + src_value_idx, mask=mask)

    # TODO: support fp8 dtype
    tl.store(key_cache + tgt_key_value_idx, tgt_key, mask=mask)
    tl.store(value_cache + tgt_key_value_idx, tgt_value, mask=mask)


def reshape_and_cache_flash(
    key,  # [num_tokens, num_heads, head_size]
    value,  # [num_tokens, num_heads, head_size]
    key_cache,  # [num_blocks, block_size, num_heads, head_size]
    value_cache,  # [num_blocks, block_size, num_heads, head_size]
    slot_mapping,  # [num_tokens]
    kv_cache_dtype,
    k_scale,
    v_scale,
):
    _validate_shapes(key, value, key_cache, value_cache, slot_mapping)
    _validate_common(key, value, key_cache, value_cache, slot_mapping)
    if slot_mapping.numel() == 0:
        return

    # Route views with non-contiguous per-slot inner strides before the
    # C-extension check. Both writers pass outer token/block strides explicitly,
    # but reconstruct the head/page offsets from a dense inner layout; routing
    # here keeps combined K/V views correct regardless of USE_C_EXTENSION.
    if _needs_strided_writer(key, value, key_cache, value_cache):
        if kv_cache_dtype not in _UNQUANTIZED_KV_DTYPES:
            raise NotImplementedError(
                "reshape_and_cache_flash supports unquantized caches only"
            )
        _validate_unquantized_inputs(key, value, key_cache, value_cache)
        logger.debug("GEMS RESHAPE_AND_CACHE_FLASH(STRIDED)")
        reshape_and_cache_flash_strided(
            key, value, key_cache, value_cache, slot_mapping
        )
        return

    if use_c_extension:
        logger.debug("GEMS RESHAPE_AND_CACHE_FLASH(C EXTENSION)")
        torch.ops.flag_gems.reshape_and_cache_flash(
            key,
            value,
            key_cache,
            value_cache,
            slot_mapping,
            "auto" if kv_cache_dtype is None else kv_cache_dtype,
            k_scale,
            v_scale,
        )
        return

    if kv_cache_dtype not in _UNQUANTIZED_KV_DTYPES:
        raise NotImplementedError(
            "reshape_and_cache_flash supports unquantized caches only"
        )
    _validate_unquantized_inputs(key, value, key_cache, value_cache)

    logger.debug("GEMS RESHAPE_AND_CACHE_FLASH")
    num_tokens = slot_mapping.size(0)
    num_heads = key.size(1)
    head_size = key.size(2)
    block_size = key_cache.size(1)
    key_stride = key.stride(0)
    value_stride = value.stride(0)
    block_stride = key_cache.stride(0)
    grid = (num_tokens,)
    with torch_device_fn.device(key.device):
        reshape_and_cache_flash_kernel[grid](
            key,
            value,
            key_cache,
            value_cache,
            slot_mapping,
            block_stride,
            key_stride,
            value_stride,
            num_heads,
            head_size,
            block_size,
            k_scale,
            v_scale,
            num_heads * head_size,
        )
    return


# Framework adapters use this capability marker to reject builds that only
# provide the contiguous writer.
reshape_and_cache_flash.SUPPORTS_COMBINED_VIEW_STRIDES = True
