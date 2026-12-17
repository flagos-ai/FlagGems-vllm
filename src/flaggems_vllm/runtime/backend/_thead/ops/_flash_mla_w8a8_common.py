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

"""Shared helpers, constants, and unified TLE probes for T-Head PPU W8A8 FlashMLA."""

from __future__ import annotations

import functools

import torch
import triton
import triton.language as tl

try:
    import triton.experimental.tle as tle_api
    import triton.experimental.tle.language as tle
except ImportError:
    tle_api = None
    tle = None

HEAD_DIM_NOPE = 512
HEAD_DIM_ROPE = 64
HEAD_DIM_TOTAL = HEAD_DIM_NOPE + HEAD_DIM_ROPE
PAGE_BLOCK_SIZE = 64
LOG2_E = tl.constexpr(1.4426950408889634)
LN_2 = tl.constexpr(0.6931471805599453)
MIN_PROBABILITY_SCALE = tl.constexpr(1.0e-30)

PPU_W8A8_DENSE_TLE_PRIMITIVES = (
    "gpu.alloc",
    "gpu.copy",
    "gpu.local_ptr",
    "gpu.buffered_tensor.subslice",
)
PPU_W8A8_SPARSE_TLE_PRIMITIVES = (
    "gpu.alloc",
    "gpu.local_ptr",
)


@functools.lru_cache(maxsize=8)
def is_ppu_tle_supported(primitives: tuple[str, ...]) -> bool:
    """Check T-Head PPU backend and required FlagTree TLE primitives via tle_api."""
    if tle_api is None:
        return False
    try:
        from flaggems_vllm import runtime

        if runtime.device.vendor_name != "thead":
            return False
        return bool(tle_api.is_tle_supported(primitives))
    except Exception:
        return False


@functools.lru_cache(maxsize=16)
def has_ppu_sparse_fast_path_hw(
    device_index: int, min_smem_bytes: int = 262144
) -> bool:
    """Check PPU TLE and hardware SMEM/arch capabilities for the sparse fast path."""
    if not is_ppu_tle_supported(PPU_W8A8_SPARSE_TLE_PRIMITIVES):
        return False
    props = torch.cuda.get_device_properties(device_index)
    return (
        props.major >= 8
        and props.warp_size == 32
        and props.shared_memory_per_block_optin >= min_smem_bytes
    )


@triton.jit
def sum_and_max(sum_left, max_left, sum_right, max_right):
    return sum_left + sum_right, tl.maximum(max_left, max_right)


@triton.constexpr_function
def swizzled_2d(vec, max_phase):
    return tle.gpu.swizzled_shared_layout(
        vec, 1, max_phase, [1, 0], [1, 1], [1, 1], [1, 1], [1, 0]
    )


@triton.jit
def sort_requests_kernel(Lengths, Order, batch_size, N: tl.constexpr):
    offs = tl.arange(0, N)
    mask = offs < batch_size
    lens = tl.load(Lengths + offs, mask=mask, other=-1)
    first = tl.load(Lengths)
    # Uniform batches skip bitonic sort to avoid unnecessary register traffic.
    all_eq = tl.sum(tl.where(mask & (lens != first), 1, 0)) == 0
    if all_eq:
        tl.store(Order + offs, offs.to(tl.int32), mask=mask)
    else:
        keys = (lens.to(tl.int64) << 32) | (N - 1 - offs).to(tl.int64)
        sorted_keys = tl.sort(keys, descending=True)
        order = (N - 1 - (sorted_keys & 0xFFFFFFFF)).to(tl.int32)
        tl.store(Order + offs, order, mask=mask)


@triton.jit
def prep_flat_q2_kernel(
    Lengths,
    FlatOrder,
    EffLengths,
    batch_size,
    CAUSAL: tl.constexpr,
    SORT_REQUESTS: tl.constexpr,
    N: tl.constexpr,
):
    offs = tl.arange(0, N)
    mask = offs < batch_size
    lens = tl.load(Lengths + offs, mask=mask, other=-1)
    if SORT_REQUESTS:
        first = tl.load(Lengths)
        all_eq = tl.sum(tl.where(mask & (lens != first), 1, 0)) == 0
        if all_eq:
            order = offs.to(tl.int32)
        else:
            keys = (lens.to(tl.int64) << 32) | (N - 1 - offs).to(tl.int64)
            sorted_keys = tl.sort(keys, descending=True)
            order = (N - 1 - (sorted_keys & 0xFFFFFFFF)).to(tl.int32)
    else:
        order = offs.to(tl.int32)
    # Place q=1 and q=0 of the same request adjacently so their KV pages reuse L2.
    tl.store(FlatOrder + offs * 2, order * 2 + 1, mask=mask)
    tl.store(FlatOrder + offs * 2 + 1, order * 2, mask=mask)
    len_q0 = tl.maximum(lens - 1, 0) if CAUSAL else lens
    tl.store(EffLengths + offs * 2, len_q0, mask=mask)
    tl.store(EffLengths + offs * 2 + 1, lens, mask=mask)
