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

"""EVAS stride-aware FlashAttention KV cache writer.

Supports both standard contiguous ``[num_blocks, block_size, num_heads, head_size]``
caches and vLLM 0.32 combined strided views such as
``kv_cache.transpose(1, 2).split(head_size, dim=-1)`` (head-major or token-major).
"""

import logging

import torch
import triton
import triton.language as tl
from flag_gems.runtime.backend._evas.utils.cache_slots import normalize_cache_slots
from flag_gems.runtime.backend._evas.utils.entry import libentry

from flaggems_vllm.runtime import torch_device_fn

logger = logging.getLogger(__name__)


@libentry()
@triton.jit
def _reshape_and_cache_flash_kernel(
    key_ptr,
    value_ptr,
    key_cache_ptr,
    value_cache_ptr,
    slot_ptr,
    key_token_stride,
    key_head_stride,
    value_token_stride,
    value_head_stride,
    key_block_stride,
    key_cache_token_stride,
    key_cache_head_stride,
    value_block_stride,
    value_cache_token_stride,
    value_cache_head_stride,
    block_size,
    head_size,
    HEAD_SIZE_POW2: tl.constexpr,
):
    head = tl.program_id(0)
    token = tl.program_id(1)
    slot = tl.load(slot_ptr + token)
    if slot < 0:
        return
    block = slot // block_size
    offset = slot % block_size
    d = tl.arange(0, HEAD_SIZE_POW2)
    valid = d < head_size
    k_val = tl.load(
        key_ptr + token * key_token_stride + head * key_head_stride + d,
        mask=valid,
        other=0,
    )
    tl.store(
        key_cache_ptr
        + block * key_block_stride
        + offset * key_cache_token_stride
        + head * key_cache_head_stride
        + d,
        k_val,
        mask=valid,
    )
    v_val = tl.load(
        value_ptr + token * value_token_stride + head * value_head_stride + d,
        mask=valid,
        other=0,
    )
    tl.store(
        value_cache_ptr
        + block * value_block_stride
        + offset * value_cache_token_stride
        + head * value_cache_head_stride
        + d,
        v_val,
        mask=valid,
    )


def _prepare_kv_source(tensor: torch.Tensor) -> torch.Tensor:
    if tensor.stride(2) != 1:
        return tensor.contiguous()
    if (
        tensor.device.type == "lpu"
        and tensor.split_dim() != -1
        and (not tensor.is_contiguous() or tensor.storage_offset() != 0)
    ):
        return tensor.contiguous()
    return tensor


_FLOAT_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


def _launch_reshape_and_cache_flash(
    key: torch.Tensor,
    value: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
) -> None:
    total_slots = key_cache.shape[0] * key_cache.shape[1]
    if total_slots > torch.iinfo(torch.int32).max:
        raise ValueError("physical cache slots exceed the int32 EVAS index range")

    num_tokens = slot_mapping.numel()
    _, num_heads, head_size = key.shape
    if num_tokens == 0 or num_heads == 0 or head_size == 0:
        return

    slots = normalize_cache_slots(slot_mapping.to(key.device), total_slots)
    key_source = _prepare_kv_source(key)
    value_source = _prepare_kv_source(value)
    with torch_device_fn.device(key.device):
        _reshape_and_cache_flash_kernel[(num_heads, num_tokens)](
            key_source,
            value_source,
            key_cache,
            value_cache,
            slots,
            key_source.stride(0),
            key_source.stride(1),
            value_source.stride(0),
            value_source.stride(1),
            key_cache.stride(0),
            key_cache.stride(1),
            key_cache.stride(2),
            value_cache.stride(0),
            value_cache.stride(1),
            value_cache.stride(2),
            key_cache.shape[1],
            head_size,
            HEAD_SIZE_POW2=triton.next_power_of_2(head_size),
            num_warps=1,
            num_stages=1,
        )


def reshape_and_cache_flash(
    key, value, key_cache, value_cache, slot_mapping, kv_cache_dtype, k_scale, v_scale
):
    logger.debug("GEMS_EVAS RESHAPE_AND_CACHE_FLASH")
    if kv_cache_dtype not in (
        "auto",
        "half",
        "float16",
        "bfloat16",
        "float",
        "float32",
    ):
        raise NotImplementedError(
            "EVAS reshape_and_cache_flash does not support quantized KV caches"
        )
    assert key.shape == value.shape
    assert key.ndim == 3 and key_cache.ndim == value_cache.ndim == 4
    assert key_cache.shape == value_cache.shape
    assert key_cache.shape[2:] == key.shape[1:]
    assert slot_mapping.ndim == 1 and slot_mapping.numel() <= key.shape[0]
    assert key.dtype == value.dtype == key_cache.dtype == value_cache.dtype
    assert key.stride(2) == 1 and value.stride(2) == 1
    assert key_cache.stride(3) == 1 and value_cache.stride(3) == 1
    assert slot_mapping.stride(0) == 1
    if slot_mapping.dtype not in (torch.int32, torch.int64):
        raise TypeError("slot_mapping must contain int32 or int64 physical slots")

    _launch_reshape_and_cache_flash(key, value, key_cache, value_cache, slot_mapping)


def reshape_and_cache_flash_strided(
    key, value, key_cache, value_cache, slot_mapping
) -> None:
    """Write [tokens, heads, dim] inputs to strided [blocks, slots, heads, dim] views."""
    logger.debug("GEMS_EVAS RESHAPE_AND_CACHE_FLASH_STRIDED")
    if key.device.type != "lpu":
        raise NotImplementedError("EVAS strided Flash KV writes require LPU device")
    if key.ndim != 3 or value.shape != key.shape:
        raise ValueError("Key and value must have equal [tokens, heads, dim] shapes")
    if (
        key_cache.ndim != 4
        or key_cache.shape != value_cache.shape
        or key.shape[1:] != key_cache.shape[2:]
    ):
        raise ValueError("K/V cache shapes must match the input head dimensions")
    if key.dtype not in _FLOAT_DTYPES or any(
        tensor.dtype != key.dtype for tensor in (value, key_cache, value_cache)
    ):
        raise ValueError("K/V inputs and caches must share an unquantized float dtype")
    if any(
        tensor.device != key.device
        for tensor in (value, key_cache, value_cache, slot_mapping)
    ):
        raise ValueError("K/V inputs, caches and slots must be on the same device")
    if key_cache.stride(3) != 1 or value_cache.stride(3) != 1:
        raise ValueError("EVAS strided Flash KV cache views must have unit dim stride")
    if (
        slot_mapping.ndim != 1
        or not slot_mapping.is_contiguous()
        or slot_mapping.dtype not in (torch.int32, torch.int64)
        or slot_mapping.numel() > key.shape[0]
    ):
        raise ValueError(
            "Slot mapping must be a contiguous integer vector of token slots"
        )
    _launch_reshape_and_cache_flash(key, value, key_cache, value_cache, slot_mapping)
