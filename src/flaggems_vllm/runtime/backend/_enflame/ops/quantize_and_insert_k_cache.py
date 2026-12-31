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
"""DeepSeek V4 BF16 to UE8M0-scaled E4M3 paged K-cache insertion for GCU.

Valid slots must be unique and in bounds. K and slot inputs are read linearly
from their data pointers, preserving the native physical-pointer contract.
"""

import torch
import triton
import triton.language as tl

from flaggems_vllm import runtime

__all__ = ["quantize_and_insert_k_cache"]

_FP8_MAX = 448.0


@triton.jit
def _ue8m0_scale(absmax):
    """Return FP32 power-of-two scale and uint8 UE8M0 code for FP32 absmax."""
    raw = absmax / 448.0
    bits = raw.to(tl.int32, bitcast=True)
    mantissa_nonzero = (bits & 0x7FFFFF) != 0
    floor_exp = (bits >> 23) - 127
    exponent = floor_exp + mantissa_nonzero.to(tl.int32)
    code = tl.minimum(tl.maximum(exponent + 127, 0), 255).to(tl.uint8)
    scale = ((exponent + 127) << 23).to(tl.float32, bitcast=True)
    return scale, code


@triton.jit
def _clamp_e4m3(x, FP8_MAX: tl.constexpr):
    # torch.fmin/fmax ignore NaN, so NaN is clamped to -FP8_MAX.
    x = tl.where(x != x, -FP8_MAX, x)
    return tl.where(x < -FP8_MAX, -FP8_MAX, tl.where(x > FP8_MAX, FP8_MAX, x))


@triton.jit
def quantize_and_insert_k_kernel(
    k_ptr,
    slot_mapping_ptr,
    k_cache_ptr,
    num_tokens,
    cache_block_size: tl.constexpr,
    block_stride,
    SLOT_IS_INT64: tl.constexpr,
    CACHE_BLOCK_IS_POW2: tl.constexpr,
    LOG2_CACHE_BLOCK_SIZE: tl.constexpr,
):
    token = tl.program_id(0)
    if token >= num_tokens:
        return
    if SLOT_IS_INT64:
        # GCU int64 scalar loads step by 16 bytes, so read the low int32 word.
        slot_words = slot_mapping_ptr.to(tl.pointer_type(tl.int32))
        slot_word = tl.load(slot_words + token * 2)
    else:
        slot_word = tl.load(slot_mapping_ptr + token)
    if slot_word == -1:
        return

    slot = slot_word.to(tl.int64)
    if CACHE_BLOCK_IS_POW2:
        page = slot >> LOG2_CACHE_BLOCK_SIZE
        position = slot & (cache_block_size - 1)
    else:
        page = slot // cache_block_size
        position = slot % cache_block_size
    block_base = page * block_stride
    data_off = block_base + position * 576
    scale_off = block_base + (cache_block_size * 576 + position * 8)
    data_ptr = k_cache_ptr + data_off
    scale_ptr = k_cache_ptr + scale_off
    row = k_ptr + token * 512
    cols = tl.arange(0, 64)

    for group in tl.static_range(7):
        vals = tl.load(row + group * 64 + cols).to(tl.float32)
        abs_vals = tl.where(vals != vals, -3.4028234663852886e38, tl.abs(vals))
        absmax = tl.maximum(tl.max(abs_vals, axis=0), 1e-4)
        scale, code = _ue8m0_scale(absmax)
        scaled = vals / scale
        clamped = _clamp_e4m3(scaled, 448.0)
        payload = clamped.to(tl.float8e4nv).to(tl.uint8, bitcast=True)
        tl.store(data_ptr + group * 64 + cols, payload)
        tl.store(scale_ptr + group, code)

    tl.store(scale_ptr + 7, tl.zeros((), dtype=tl.uint8))

    tail = (data_ptr + 448).to(tl.pointer_type(tl.bfloat16))
    for chunk in tl.static_range(4):
        offset = chunk * 16 + tl.arange(0, 16)
        tail_vals = tl.load(row + 448 + offset)
        tl.store(tail + offset, tail_vals)


def quantize_and_insert_k_cache(
    k: torch.Tensor,
    k_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    block_size: int = 64,
    is_ue8m0: bool = True,
    use_fnuz: bool = False,
) -> None:
    assert (
        k.dim() == 2 and k.shape[1] == 512
    ), f"K must be [num_tokens, 512], got {k.shape}"
    assert k.dtype == torch.bfloat16, f"K must be bf16, got {k.dtype}"
    assert is_ue8m0, "Only support ue8m0 quantization."
    num_tokens = slot_mapping.shape[0]
    block_stride = k_cache.stride(0)
    if use_fnuz:
        raise ValueError("use_fnuz=True requires a platform using FNUZ FP8")
    if num_tokens == 0:
        return
    device_fn = runtime.torch_device_fn
    if device_fn.current_device() != k.device.index:
        with device_fn.device(k.device):
            return quantize_and_insert_k_cache(
                k, k_cache, slot_mapping, block_size, is_ue8m0, use_fnuz
            )
    slot_is_int64 = slot_mapping.dtype == torch.int64
    is_pow2 = block_size > 0 and (block_size & (block_size - 1)) == 0
    log2_block = block_size.bit_length() - 1 if is_pow2 else 0
    quantize_and_insert_k_kernel[(num_tokens,)](
        k,
        slot_mapping,
        k_cache,
        num_tokens,
        cache_block_size=block_size,
        block_stride=block_stride,
        SLOT_IS_INT64=slot_is_int64,
        CACHE_BLOCK_IS_POW2=is_pow2,
        LOG2_CACHE_BLOCK_SIZE=log2_block,
        num_warps=4,
    )
