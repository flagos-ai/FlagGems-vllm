# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
"""PPU paged K-cache insertion with software OCP E4M3 byte encoding."""

import torch
import triton
import triton.language as tl

from flaggems_vllm import runtime
from flaggems_vllm.runtime.backend._thead.ops.per_token_group_quant_fp8 import (
    _f32_to_fp8_e4m3fn,
)


@triton.jit
def _quantize_and_insert_k_cache_kernel(
    k_ptr,
    cache_ptr,
    slots_ptr,
    block_size: tl.constexpr,
    block_stride: tl.constexpr,
):
    token = tl.program_id(0)
    slot = tl.load(slots_ptr + token)
    if slot == -1:
        return

    page = slot // block_size
    position = slot % block_size
    base = cache_ptr + page.to(tl.int64) * block_stride
    data = base + position * 576
    scales = base + block_size * 576 + position * 8
    row = k_ptr + token * 512

    # Match the native group/tail load-store order for single-token aliases.
    # The cache contains E4M3 bytes; no unsupported Triton FP8 type is needed.
    for group in tl.static_range(7):
        offsets = group * 64 + tl.arange(0, 64)
        values = tl.load(row + offsets).to(tl.float32)
        # Native fmax ignores NaNs, including an entirely NaN input group.
        magnitudes = tl.where(values == values, tl.abs(values), -float("inf"))
        amax = tl.maximum(tl.max(magnitudes, axis=0), 1e-4)
        exponent = tl.ceil(tl.log2(amax / 448.0))
        scale = tl.exp2(exponent)
        # Use non-propagating fmax/fmin before the finite-only byte encoder.
        quantized = tl.minimum(tl.maximum(values / scale, -448.0), 448.0)
        payload = _f32_to_fp8_e4m3fn(quantized)
        tl.store(data + offsets, payload)
        code = tl.minimum(tl.maximum(exponent + 127.0, 0.0), 255.0).to(tl.uint8)
        tl.store(scales + group, code)

    tl.store(scales + 7, tl.full((), 0, tl.uint8))
    tail = (data + 448).to(tl.pointer_type(tl.bfloat16))
    for first in tl.static_range(0, 64, 16):
        offsets = first + tl.arange(0, 16)
        values = tl.load(row + 448 + offsets)
        tl.store(tail + offsets, values)


@triton.jit
def _quantize_and_insert_k_cache_tiled_kernel(
    k_ptr,
    cache_ptr,
    slots_ptr,
    num_tokens: tl.constexpr,
    block_size: tl.constexpr,
    block_stride: tl.constexpr,
    TOKENS: tl.constexpr,
):
    # Independent quantization groups share a CTA and reduce in parallel.
    # The eighth row only writes the zero padding scale. This path requires
    # disjoint input/output storage, since its load/store order is different.
    rows = tl.arange(0, TOKENS * 8)
    groups = rows % 8
    tokens = tl.program_id(0) * TOKENS + rows // 8
    columns = tl.arange(0, 64)
    slots = tl.load(slots_ptr + tokens, tokens < num_tokens, other=-1)
    valid = (tokens < num_tokens) & (slots != -1)
    values = tl.load(
        k_ptr + tokens[:, None] * 512 + groups[:, None] * 64 + columns[None, :],
        valid[:, None] & (groups[:, None] < 7),
        other=0.0,
    ).to(tl.float32)
    magnitudes = tl.where(values == values, tl.abs(values), -float("inf"))
    amax = tl.maximum(tl.max(magnitudes, axis=1), 1e-4)
    exponent = tl.ceil(tl.log2(amax / 448.0))
    scale = tl.exp2(exponent)
    quantized = tl.minimum(tl.maximum(values / scale[:, None], -448.0), 448.0)
    payload = _f32_to_fp8_e4m3fn(quantized)
    page = slots // block_size
    position = slots % block_size
    base = cache_ptr + page.to(tl.int64) * block_stride
    tl.store(
        base[:, None]
        + position[:, None] * 576
        + groups[:, None] * 64
        + columns[None, :],
        payload,
        valid[:, None] & (groups[:, None] < 7),
    )
    code = tl.minimum(tl.maximum(exponent + 127.0, 0.0), 255.0).to(tl.uint8)
    tl.store(
        base + block_size * 576 + position * 8 + groups,
        tl.where(groups < 7, code, 0),
        valid,
    )

    tail_tokens = tl.program_id(0) * TOKENS + tl.arange(0, TOKENS)
    tail_slots = tl.load(slots_ptr + tail_tokens, tail_tokens < num_tokens, other=-1)
    tail_valid = (tail_tokens < num_tokens) & (tail_slots != -1)
    tail_base = (
        cache_ptr
        + (tail_slots // block_size).to(tl.int64) * block_stride
        + (tail_slots % block_size) * 576
        + 448
    ).to(tl.pointer_type(tl.bfloat16))
    tail = tl.load(
        k_ptr + tail_tokens[:, None] * 512 + 448 + columns[None, :],
        tail_valid[:, None],
        other=0,
    )
    tl.store(tail_base[:, None] + columns[None, :], tail, tail_valid[:, None])


def _cache_storage_overlaps_inputs(k, cache, slots):
    """Conservative host-only guard for the reordered tiled schedule."""
    storage = cache.untyped_storage()
    first = storage.data_ptr()
    last = first + storage.nbytes()
    for tensor in (k, slots):
        other = tensor.untyped_storage()
        start = other.data_ptr()
        if start < last and first < start + other.nbytes():
            return True
    return False


def quantize_and_insert_k_cache(
    k: torch.Tensor,
    k_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    block_size: int = 64,
    is_ue8m0: bool = True,
    use_fnuz: bool = False,
) -> None:
    """Insert BF16 [N,512] K into a UE8M0/OCP E4M3 byte cache on PPU.

    K and slots are read linearly from their data pointers. Cache pages use
    stride(0), preserving storage offsets, padding and native alias semantics.
    Valid slots must be unique and in bounds; -1 skips a token. The last 64
    BF16 values are copied exactly. Only forward inference is supported.

    Non-aliasing 4096/16384-token batches with 16/64-token cache blocks use
    parallel group reductions, four tokens per CTA and two warps. Other
    shapes and potentially aliasing inputs retain the native-order four-warp
    schedule. Both schedules are fixed after offline measurement: no runtime
    autotuning, workspace, snapshots or torch compute fallback. Cold/warm
    Graph capture never replays a mutating call during tuning.
    """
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
    if (
        num_tokens in (4096, 16384)
        and block_size in (16, 64)
        and k_cache.dtype == torch.uint8
        and slot_mapping.dtype == torch.int64
        and not _cache_storage_overlaps_inputs(k, k_cache, slot_mapping)
    ):
        _quantize_and_insert_k_cache_tiled_kernel[(triton.cdiv(num_tokens, 4),)](
            k,
            k_cache,
            slot_mapping,
            num_tokens=num_tokens,
            block_size=block_size,
            block_stride=block_stride,
            TOKENS=4,
            num_warps=2,
        )
        return
    _quantize_and_insert_k_cache_kernel[(num_tokens,)](
        k,
        k_cache,
        slot_mapping,
        block_size=block_size,
        block_stride=block_stride,
        num_warps=4,
    )
