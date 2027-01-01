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


@functools.lru_cache(maxsize=1)
def is_thead_vendor() -> bool:
    """Return True when the active FlagGems-vllm backend is T-Head PPU."""
    try:
        from flaggems_vllm import runtime

        return runtime.device.vendor_name == "thead"
    except Exception:
        return False


@functools.lru_cache(maxsize=8)
def is_ppu_tle_supported(primitives: tuple[str, ...]) -> bool:
    """Check T-Head PPU backend and required FlagTree TLE primitives via tle_api."""
    if tle_api is None or not is_thead_vendor():
        return False
    try:
        return bool(tle_api.is_tle_supported(primitives))
    except Exception:
        return False


@triton.jit
def sum_and_max(sum_left, max_left, sum_right, max_right):
    return sum_left + sum_right, tl.maximum(max_left, max_right)


@triton.jit
def sum_pair(a0, b0, a1, b1):
    return a0 + a1, b0 + b1


@triton.constexpr_function
def swizzled_2d(vec, max_phase):
    return tle.gpu.swizzled_shared_layout(
        vec, 1, max_phase, [1, 0], [1, 1], [1, 1], [1, 1], [1, 0]
    )


@triton.constexpr_function
def swizzled_3d(vec, max_phase):
    return tle.gpu.swizzled_shared_layout(
        vec, 1, max_phase, [2, 1, 0], [1, 1, 1], [1, 1, 1], [1, 1, 1], [2, 1, 0]
    )


@triton.jit
def collect_bad_heads_kernel(
    ErrBuf,
    BadIds,
    BadCnt,
    total,
    L1_THRESH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Compact head indices whose error bound is non-finite or exceeds L1_THRESH."""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total
    err = tl.load(ErrBuf + offs, mask=mask, other=0.0)
    is_bad = mask & (~(err <= L1_THRESH))
    cnt = tl.sum(is_bad.to(tl.int32), axis=0)
    if cnt > 0:
        base = tl.atomic_add(BadCnt, cnt)
        rank = tl.cumsum(is_bad.to(tl.int32), axis=0) - 1
        tl.store(BadIds + base + rank, offs.to(tl.int32), mask=is_bad)
