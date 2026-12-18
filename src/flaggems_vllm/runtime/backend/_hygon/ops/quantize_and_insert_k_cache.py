# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
"""DeepSeek V4 paged K-cache insertion on Hygon DCUs."""

from functools import lru_cache

import torch
import triton
import triton.language as tl

from flaggems_vllm.ops.quantize_and_insert_k_cache import _launch_has_constexpr_slots
from flaggems_vllm.runtime import torch_device_fn
from flaggems_vllm.runtime.backend._hygon.ops.per_token_group_quant_fp8 import (
    _f32_to_fp8_e4m3fn,
)


@triton.jit(do_not_specialize=["k", "cache", "slots"])
def _insert_k_cache(k, cache, slots, BLOCK_SIZE: tl.constexpr, STRIDE: tl.constexpr):
    token = tl.program_id(0)
    slot = tl.load(slots + token)
    if slot == -1:
        return

    page = cache + (slot // BLOCK_SIZE).to(tl.int64) * STRIDE
    position = slot % BLOCK_SIZE
    data = page + position * 576
    scales = page + BLOCK_SIZE * 576 + position * 8
    row = k + token.to(tl.int64) * 512
    # Each 64-value quantization group fits in one wave. Preserve the native
    # group and tail write order when K and the cache share storage.
    for group in tl.static_range(7):
        offsets = group * 64 + tl.arange(0, 64)
        values = tl.load(row + offsets).to(tl.float32)
        amax = tl.maximum(tl.max(tl.abs(values), axis=0), 1e-4)
        exponent = tl.ceil(tl.log2(amax / 448.0))
        scaled = values / tl.exp2(exponent)
        payload = _f32_to_fp8_e4m3fn(tl.minimum(tl.maximum(scaled, -448.0), 448.0))
        tl.store(data + offsets, payload)
        tl.store(scales + group, tl.clamp(exponent + 127.0, 0.0, 255.0).to(tl.uint8))
    tl.store(scales + 7, 0)
    tail = (data + 448).to(tl.pointer_type(tl.bfloat16))
    for chunk in tl.static_range(4):
        offsets = chunk * 16 + tl.arange(0, 16)
        tl.store(tail + offsets, tl.load(row + 448 + offsets))


@lru_cache(maxsize=128)
def _compiled_insert(device, cache_dtype, slot_dtype, block_size, stride):
    # Compile from dtypes, with no pointer alignment or 32-bit storage-range
    # assumptions. Batch length only changes the launch grid.
    return _insert_k_cache.warmup(
        torch.bfloat16,
        cache_dtype,
        slot_dtype,
        block_size,
        stride,
        grid=(1,),
        num_warps=1,
    )


def quantize_and_insert_k_cache(
    k: torch.Tensor,
    k_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    block_size: int = 64,
    is_ue8m0: bool = True,
    use_fnuz: bool = False,
) -> None:
    """Write UE8M0-scaled FP8 groups and the original BF16 tail into paged K."""
    assert (
        k.dim() == 2 and k.shape[1] == 512
    ), f"K must be [num_tokens, 512], got {k.shape}"
    assert k.dtype == torch.bfloat16, f"K must be bf16, got {k.dtype}"
    assert is_ue8m0, "Only support ue8m0 quantization."
    if use_fnuz:
        raise ValueError("use_fnuz=True requires a platform using FNUZ FP8")
    n = slot_mapping.shape[0]
    if not n:
        return
    device = k.device.index
    if torch_device_fn.current_device() != device:
        with torch_device_fn.device(k.device):
            return quantize_and_insert_k_cache(k, k_cache, slot_mapping, block_size)
    stride = k_cache.stride(0)
    kernel = _compiled_insert(
        device, k_cache.dtype, slot_mapping.dtype, block_size, stride
    )
    run = kernel[(n, 1, 1)]  # Triton resolves the current stream on each launch.
    if _launch_has_constexpr_slots:
        run(k, k_cache, slot_mapping, block_size, stride)
    else:
        run(k, k_cache, slot_mapping)
