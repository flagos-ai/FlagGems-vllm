# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
"""MThreads vectorized DeepSeek V4 K-cache insertion."""

import torch
import triton
import triton.language as tl

from flaggems_vllm import runtime
from flaggems_vllm.ops.quantize_and_insert_k_cache import (
    _launch_has_constexpr_slots,
    _storage_may_alias,
)
from flaggems_vllm.ops.quantize_and_insert_k_cache import (
    quantize_and_insert_k_cache as _shared_insert,
)

# The under-target S5000 workloads, keyed by page size and physical byte stride.
# Each member is (number of slots, extra K rows, number of cache pages).
_AFFECTED_GEOMETRIES = {
    (16, 16 * 584): {
        (1, 0, 2),
        (4, 0, 2),
        (8, 0, 2),
        (17, 0, 3),
        (17, 5, 3),
        (2048, 0, 129),
    },
    (64, 64 * 584): {
        (1, 0, 2),
        (4, 0, 2),
        (4, 1, 2),
        (4, 5, 2),
        (17, 0, 2),
        (17, 1, 2),
        (17, 5, 2),
        (39, 0, 3),
        (64, 0, 2),
        (2048, 0, 33),
    },
    (16, 17 * 576): {
        (64, 3, 5),
        (65, 3, 6),
        (1024, 3, 65),
        (16384, 3, 1025),
    },
    (64, 65 * 576): {
        (1, 3, 2),
        (17, 3, 2),
        (64, 3, 2),
        (65, 3, 3),
        (1024, 3, 17),
        (4096, 3, 65),
    },
}

# Fixed S5000 launch configurations selected with MUSA Event measurements.
# Each entry is (tokens per CTA, warps per CTA).
_PACKED_LAUNCH_CONFIGS = {1024: (1, 2), 2048: (4, 4), 4096: (8, 4), 16384: (4, 4)}
_compiled_launchers = {}


@triton.jit
def _packed_quantize_and_insert(
    k_ptr,
    slots_ptr,
    cache_ptr,
    NUM_TOKENS: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    PAGE_STRIDE: tl.constexpr,
    TOKENS_PER_CTA: tl.constexpr,
):
    token = tl.program_id(0) * TOKENS_PER_CTA + tl.arange(0, TOKENS_PER_CTA)
    slot = tl.load(slots_ptr + token, token < NUM_TOKENS, other=-1)
    valid = slot != -1
    page = slot // PAGE_SIZE
    position = slot % PAGE_SIZE
    base = cache_ptr + page.to(tl.int64) * PAGE_STRIDE
    data = base + position * 576
    scales = base + PAGE_SIZE * 576 + position * 8
    row = k_ptr + token * 512

    # Process the seven quantization groups in parallel. Group seven in the
    # scale tile is padding. The last 64 values are copied as BF16 below.
    group = tl.arange(0, 8)
    lane = tl.arange(0, 64)
    offset = group[None, :, None] * 64 + lane[None, None, :]
    mask = valid[:, None, None] & (group[None, :, None] < 7)
    values = tl.load(row[:, None, None] + offset, mask, other=0)
    amax = tl.maximum(tl.max(tl.abs(values), axis=2), 1e-4)
    exponent = tl.ceil(tl.log2(amax / 448.0))
    quant = tl.clamp(values * tl.exp2(-exponent)[:, :, None], -448.0, 448.0)
    payload = quant.to(tl.float8e4nv).to(tl.uint8, bitcast=True)
    tl.store(data[:, None, None] + offset, payload, mask)

    scale_code = tl.where(group[None, :] < 7, tl.clamp(exponent + 127.0, 0, 255), 0)
    tl.store(scales[:, None] + group[None, :], scale_code.to(tl.uint8), valid[:, None])
    tail = tl.load(row[:, None] + 448 + lane[None, :], valid[:, None], other=0)
    tail_ptr = (data + 448).to(tl.pointer_type(tl.bfloat16))
    tl.store(tail_ptr[:, None] + lane[None, :], tail, valid[:, None])


def _supports_packed_insert(k, k_cache, slots, block_size):
    if k.ndim != 2 or k.shape[1] != 512 or k_cache.ndim != 2 or slots.ndim != 1:
        return False
    geometries = _AFFECTED_GEOMETRIES.get((block_size, k_cache.stride(0)))
    if geometries is None:
        return False
    n = slots.shape[0]
    if (n, k.shape[0] - n, k_cache.shape[0]) not in geometries:
        return False
    return (
        k.device.type == "musa"
        and k.device == k_cache.device == slots.device
        and k.dtype == torch.bfloat16
        and k_cache.dtype == torch.uint8
        and slots.dtype == torch.int64
        and k.is_contiguous()
        and k_cache.is_contiguous()
        and slots.is_contiguous()
        and (k.data_ptr() | k_cache.data_ptr() | slots.data_ptr()) & 15 == 0
        and not _storage_may_alias(k, k_cache)
        and not _storage_may_alias(slots, k_cache)
    )


def _launch_packed(k, k_cache, slots, block_size):
    num_tokens = slots.shape[0]
    rows, warps = _PACKED_LAUNCH_CONFIGS.get(num_tokens, (1, 4))
    stride = k_cache.stride(0)
    key = (k.device.index, num_tokens, block_size, stride)
    args = (k, slots, k_cache, num_tokens, block_size, stride, rows)
    if _launch_has_constexpr_slots:
        launcher = _compiled_launchers.get(key)
        if launcher is not None:
            launcher(*args)
            return

    grid = (triton.cdiv(num_tokens, rows), 1, 1)
    compiled = _packed_quantize_and_insert[grid](*args, num_warps=warps, num_stages=1)
    if _launch_has_constexpr_slots:
        # Cache only the compiled launcher, which resolves the current stream.
        _compiled_launchers[key] = compiled[grid]


def quantize_and_insert_k_cache(
    k: torch.Tensor,
    k_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    block_size: int = 64,
    is_ue8m0: bool = True,
    use_fnuz: bool = False,
) -> None:
    if (
        is_ue8m0
        and not use_fnuz
        and _supports_packed_insert(k, k_cache, slot_mapping, block_size)
    ):
        device_fn = runtime.torch_device_fn
        is_capturing = getattr(device_fn, "is_current_stream_capturing", None)
        if (
            is_capturing is not None
            and device_fn.current_device() == k.device.index
            and not is_capturing()
        ):
            _launch_packed(k, k_cache, slot_mapping, block_size)
            return
    _shared_insert(k, k_cache, slot_mapping, block_size, is_ue8m0, use_fnuz)
