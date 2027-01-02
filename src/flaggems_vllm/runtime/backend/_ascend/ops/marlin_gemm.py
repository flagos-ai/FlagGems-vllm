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

"""Ascend 910B optimized Marlin W4A16 GEMM for GPTQ INT4 and AWQ INT4.

The public entry point consumes vLLM 0.32 Marlin tensors for GPTQ and AWQ.
Weights have shape (K//16, N*2) and dtype int32. Each 128-word unit
contains one 16x64 (K, N) weight tile. Scales have shape (num_groups, N)
and follow the layout's group permutation.

Ascend 910B4 (Da Vinci architecture: 20 Cube / 40 Vector cores, 192 KB UB,
168 MB L2) optimizations:
1. Signed int32 nibble extraction (``(packed >> shift) & 15``) avoiding
   unsupported ``uint32 -> float`` vector casts and 7D UB-overflowing
   permutes on BiShengIR.
2. Pure-Vector (40 AIV) 64-wide (256-byte) SIMD GEMV for ``M=1`` using
   ``tle.dsa.extract_slice`` / ``tle.dsa.insert_slice`` and 2D UB gather to
   assemble natural-order weight tiles with zero Cube-Vector sync overhead,
   plus lock-free 2-stage Split-K when ``N // 64`` under-utilizes the 40
   Vector cores.
3. Decoupled Da Vinci two-stage pipeline for ``M > 1``:
   - Stage 1 (40 AIV): Fused persistent dequantization + scale (into an
     L2-resident reusable scratch buffer in natural column order) overlapped
     in idle core slots with activation K-reordering.
   - Stage 2 (20 AIC): Pure-Cube Triton GEMM keeping FP32 accumulation in
     L0C across the entire K-loop with zero Vector-Cube sync barriers.
4. Cached pre-bound Triton compiled launchers (``compiled[grid]``) and
   per-stream reusable scratch buffers, plus a pure-Triton fallback kernel
   when TLE is unavailable or for general non-128 group sizes / act-order
   partial groups.
"""

import logging
import threading
from typing import Optional

import torch
import triton
import triton.language as tl

from flaggems_vllm import runtime
from flaggems_vllm.runtime.backend._ascend import (
    DISABLE_AUTO_BLOCKIFY,
    disable_all_blocks_parallel_env,
)

logger = logging.getLogger(__name__)


try:
    import triton.experimental.tle.language as tle

    _HAS_TLE_DSA = (
        hasattr(tle, "dsa")
        and hasattr(tle.dsa, "extract_slice")
        and hasattr(tle.dsa, "insert_slice")
    )
except (AttributeError, ImportError, RuntimeError):
    tle = None  # type: ignore[assignment]
    _HAS_TLE_DSA = False

# vLLM scalar type IDs for unsigned INT4 and bias-8 UINT4.
UINT4_ID = (4 << 8) | (1 << 50)
UINT4B8_ID = (4 << 8) | (8 << 17) | (1 << 50)

_M_TILE = 16
_N_TILE = 64
_K_TILE = 16
_GROUP_SIZE = 128
_AIC_CORES = 20
_AIV_CORES = 40
_MAX_L2_DEQ_ELEMS = 16 * 1024 * 1024  # 32 MB fp16/bf16 fits comfortably in 168 MB L2
_LAUNCH_CACHE_LIMIT = 512

# Per-(device_index, stream_ptr, dtype) reusable scratch buffers for decoupled
# dequantization, activation packing, and lock-free Split-K partial sums.
_SCRATCH_LOCK = threading.Lock()
_DEQ_SCRATCH: dict[tuple[int, int, torch.dtype], tuple[torch.Tensor, torch.Tensor]] = {}
_PARTIAL_SCRATCH: dict[tuple[int, int], torch.Tensor] = {}
_LAUNCH_CACHE: dict[tuple, tuple] = {}
_LAUNCH_CACHE_LOCK = threading.Lock()


def _current_device_and_stream(device: torch.device) -> tuple[int, int]:
    dev_idx = (
        device.index
        if device.index is not None
        else runtime.torch_device_fn.current_device()
    )
    stream = runtime.torch_device_fn.current_stream(device)
    stream_ptr = getattr(
        stream, "npu_stream", getattr(stream, "cuda_stream", id(stream))
    )
    return dev_idx, int(stream_ptr)


def _get_deq_scratch(
    device: torch.device,
    dtype: torch.dtype,
    b_elems: int,
    a_elems: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    dev_idx, stream_ptr = _current_device_and_stream(device)
    key = (dev_idx, stream_ptr, dtype)
    with _SCRATCH_LOCK:
        entry = _DEQ_SCRATCH.get(key)
        if entry is None:
            b_buf = torch.empty(
                max(b_elems, 4 * 1024 * 1024), dtype=dtype, device=device
            )
            a_buf = torch.empty(max(a_elems, 256 * 1024), dtype=dtype, device=device)
            _DEQ_SCRATCH[key] = (b_buf, a_buf)
            return b_buf, a_buf
        b_buf, a_buf = entry
        updated = False
        if b_buf.numel() < b_elems:
            b_buf = torch.empty(b_elems, dtype=dtype, device=device)
            updated = True
        if a_buf.numel() < a_elems:
            a_buf = torch.empty(a_elems, dtype=dtype, device=device)
            updated = True
        if updated:
            _DEQ_SCRATCH[key] = (b_buf, a_buf)
        return b_buf, a_buf


def _get_partial_scratch(device: torch.device, elems: int) -> torch.Tensor:
    dev_idx, stream_ptr = _current_device_and_stream(device)
    key = (dev_idx, stream_ptr)
    with _SCRATCH_LOCK:
        buf = _PARTIAL_SCRATCH.get(key)
        if buf is None or buf.numel() < elems:
            buf = torch.empty(max(elems, 65536), dtype=torch.float32, device=device)
            _PARTIAL_SCRATCH[key] = buf
        return buf


def _store_launch_cache(key: tuple, value: tuple) -> None:
    with _LAUNCH_CACHE_LOCK:
        if len(_LAUNCH_CACHE) >= _LAUNCH_CACHE_LIMIT:
            _LAUNCH_CACHE.pop(next(iter(_LAUNCH_CACHE)))
        _LAUNCH_CACHE[key] = value


def _select_gemv_splits(size_n: int, num_groups: int) -> int:
    """Select lock-free Split-K factor for M=1 GEMV on 40 AIV cores."""
    n_tiles = size_n // 64
    if n_tiles == 32 and num_groups >= 8:
        # 32 * 5 = 160 tasks = 4 exact full waves on 40 AIV cores.
        return 5
    if n_tiles >= 32 or num_groups < 4:
        return 1
    return min(num_groups, max(1, _AIV_CORES // n_tiles), 4)


def _select_cube_tile(size_m: int, size_n: int, size_k: int) -> tuple[int, int, int]:
    """Select (BM, BN, BK) for pure-AIC Cube GEMM on 20 Cube cores."""
    if size_m <= 16:
        bm = 16
    elif size_m <= 32:
        bm = 32
    elif size_m <= 64:
        bm = 64
    else:
        bm = 128

    if size_n >= 128 and (size_n // 128) * triton.cdiv(size_m, bm) >= 8:
        bn = 128
    else:
        bn = 64

    bk = 128
    return bm, bn, bk


@triton.jit
def _marlin_scale_column(col, SINGLE: tl.constexpr):
    if SINGLE:
        local = col % 32
        return col // 32 * 32 + (local % 8 // 2) * 8 + (local // 8) * 2 + local % 2
    local = col % 64
    return col // 64 * 64 + (local % 8) * 8 + local // 8


@triton.jit
def _marlin_bias_column(col, NATIVE_LAYOUT: tl.constexpr):
    if NATIVE_LAYOUT:
        return _marlin_scale_column(col, True)
    return col


@triton.jit
def _marlin_weight_shift(k, n, NATIVE_LAYOUT: tl.constexpr):
    k_half = (k // 8) % 2
    n_half = (n // 8) % 2
    if NATIVE_LAYOUT:
        return (16 * (k % 2) + 4 * k_half)[:, None] + (8 * n_half)[None, :]
    return (16 * (k % 2) + 8 * k_half)[:, None] + (4 * n_half)[None, :]


@triton.jit
def _marlin_zero_point(zp_ptr, group, column, size_n):
    """Unpack AWQ INT4 zero points using signed int32 shift + mask."""
    physical = _marlin_scale_column(column, False)
    slot = physical % 8
    shift = 4 * (slot // 2 + 4 * (slot % 2))
    packed = tl.load(zp_ptr + group * (size_n // 8) + physical // 8)
    return (packed >> shift) & 15


@triton.jit
def _marlin_gemm_dequant_general_kernel(
    b_q_ptr,
    b_scales_ptr,
    zp_ptr,
    g_idx_ptr,
    b_out_ptr,
    size_n,
    size_k,
    size_g,
    num_groups,
    NATIVE_LAYOUT: tl.constexpr,
    SINGLE_SCALE: tl.constexpr,
    HAS_ZP: tl.constexpr,
    INDEXED_GROUPS: tl.constexpr,
    NUM_PROGS: tl.constexpr,
):
    """Pure-Triton general W4A16 dequantization kernel (40 AIV, no TLE)."""
    num_k_tiles = size_k // 16
    num_n_tiles = size_n // 64
    total_tasks = num_k_tiles * num_n_tiles

    kk = tl.arange(0, 16)
    n_loc = tl.arange(0, 64)
    waddr = (
        4 * (((n_loc % 8) * 4)[None, :] + ((kk % 8) // 2)[:, None])
        + (n_loc // 16)[None, :]
    )
    shift = _marlin_weight_shift(kk, n_loc, NATIVE_LAYOUT)
    out_dt = b_out_ptr.dtype.element_ty

    for task in range(tl.program_id(0), total_tasks, NUM_PROGS):
        kb = task // num_n_tiles
        pid_n = task % num_n_tiles
        rn = pid_n * 64 + n_loc
        k = kb * 16 + kk
        scale_columns = _marlin_scale_column(rn, SINGLE_SCALE)

        packed = tl.load(b_q_ptr + (kb * num_n_tiles + pid_n) * 128 + waddr)
        codes = (packed >> shift) & 15

        if INDEXED_GROUPS:
            group = tl.load(g_idx_ptr + k)
            valid = (group >= 0) & (group < num_groups)
            safe_group = tl.maximum(tl.minimum(group, num_groups - 1), 0).to(tl.int32)
            scale = tl.load(
                b_scales_ptr + safe_group[:, None] * size_n + scale_columns[None, :]
            ).to(tl.float32)
            scale = scale * valid[:, None].to(tl.float32)
            weights = ((codes - 8).to(tl.float32) * scale).to(out_dt)
        else:
            group = (kb * 16) // size_g
            scale = tl.load(b_scales_ptr + group * size_n + scale_columns).to(
                tl.float32
            )
            if HAS_ZP:
                zero = _marlin_zero_point(zp_ptr, group, rn, size_n)
                weights = ((codes - zero[None, :]).to(tl.float32) * scale[None, :]).to(
                    out_dt
                )
            else:
                weights = ((codes - 8).to(tl.float32) * scale[None, :]).to(out_dt)

        tl.store(b_out_ptr + k[:, None] * size_n + rn[None, :], weights)


@triton.jit(do_not_specialize=["size_m"])
def _marlin_gemm_reorder_a_kernel(
    a_ptr,
    perm_ptr,
    a_out_ptr,
    size_m,
    size_k,
    stride_am,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Pure-Triton activation K-reordering kernel for act_order fallback."""
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rk = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    mask_m = rm < size_m
    mask_k = rk < size_k
    a_k = tl.load(perm_ptr + rk, mask=mask_k, other=0)
    vals = tl.load(
        a_ptr + rm[:, None] * stride_am + a_k[None, :],
        mask=mask_m[:, None] & mask_k[None, :],
        other=0.0,
    )
    tl.store(
        a_out_ptr + rm[:, None] * size_k + rk[None, :],
        vals,
        mask=mask_m[:, None] & mask_k[None, :],
    )


@triton.jit(do_not_specialize=["size_m"])
def _marlin_gemm_cube_general_kernel(
    a_ptr,
    b_ptr,
    bias_ptr,
    c_ptr,
    size_m,
    size_n,
    size_k,
    stride_am,
    NATIVE_LAYOUT: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    """Pure-Triton 20-AIC Cube GEMM for general / no-TLE fallback."""
    pid = tl.program_id(0)
    num_m = tl.cdiv(size_m, BM)
    num_n = size_n // BN

    for task in range(pid, num_m * num_n, tl.num_programs(0)):
        pid_m = task // num_n
        pid_n = task % num_n
        start_m = pid_m * BM
        start_n = pid_n * BN
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for ki in range(size_k // BK):
            a_blk = tl.make_block_ptr(
                base=a_ptr,
                shape=(size_m, size_k),
                strides=(stride_am, 1),
                offsets=(start_m, ki * BK),
                block_shape=(BM, BK),
                order=(1, 0),
            )
            b_blk = tl.make_block_ptr(
                base=b_ptr,
                shape=(size_k, size_n),
                strides=(size_n, 1),
                offsets=(ki * BK, start_n),
                block_shape=(BK, BN),
                order=(1, 0),
            )
            a = tl.load(a_blk, boundary_check=(0,), padding_option="zero")
            b = tl.load(b_blk)
            acc = tl.dot(a, b, acc)

        if HAS_BIAS:
            rn = start_n + tl.arange(0, BN)
            bias = tl.load(bias_ptr + _marlin_bias_column(rn, NATIVE_LAYOUT)).to(
                tl.float32
            )
            acc += bias[None, :]

        c_blk = tl.make_block_ptr(
            base=c_ptr,
            shape=(size_m, size_n),
            strides=(size_n, 1),
            offsets=(start_m, start_n),
            block_shape=(BM, BN),
            order=(1, 0),
        )
        tl.store(c_blk, acc.to(c_ptr.dtype.element_ty), boundary_check=(0,))


if _HAS_TLE_DSA:

    @triton.jit
    def _marlin_gemm_gemv_tile_tle(
        tile_n,
        split,
        a_ptr,
        b_q_ptr,
        b_scales_ptr,
        bias_ptr,
        zp_ptr,
        out_ptr,
        size_n: tl.constexpr,
        size_k: tl.constexpr,
        NATIVE_LAYOUT: tl.constexpr,
        SINGLE_SCALE: tl.constexpr,
        HAS_ZP: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        SPLITS: tl.constexpr,
    ):
        num_groups: tl.constexpr = size_k // 128
        j = tl.arange(0, 128)
        kt_idx = tl.arange(0, 8)
        c64 = tl.arange(0, 64)

        if NATIVE_LAYOUT:
            k_hi_shift: tl.constexpr = 4
            n_hi_shift: tl.constexpr = 8
        else:
            k_hi_shift: tl.constexpr = 8
            n_hi_shift: tl.constexpr = 4

        q_sub = j % 32
        q_seg = j // 32
        k_off = (q_seg % 2) + (q_seg // 2) * 8
        a_gather_idx = (q_sub // 4) * 16 + (q_sub % 4) * 2 + k_off
        sc_nat_idx = _marlin_scale_column(c64, SINGLE_SCALE)

        col = tile_n * 64 + c64
        group_start = (split * num_groups) // SPLITS
        group_end = ((split + 1) * num_groups) // SPLITS
        acc = tl.zeros((64,), dtype=tl.float32)

        for g in range(group_start, group_end):
            a_grp = tl.load(a_ptr + g * 128 + j).to(tl.float32)
            a_sum = tl.sum(a_grp)
            a_perm = tl.gather(a_grp, a_gather_idx, axis=0)
            a0 = tle.dsa.extract_slice(a_perm, (0,), (32,), (1,))
            a1 = tle.dsa.extract_slice(a_perm, (32,), (32,), (1,))
            a8 = tle.dsa.extract_slice(a_perm, (64,), (32,), (1,))
            a9 = tle.dsa.extract_slice(a_perm, (96,), (32,), (1,))

            base_w = g * (16 * size_n) + tile_n * 128
            packed = tl.load(
                b_q_ptr + base_w + kt_idx[:, None] * (2 * size_n) + j[None, :]
            )
            packed_hi = packed >> n_hi_shift
            w_nat = tl.zeros((32, 64), dtype=tl.int32)
            for kt in tl.static_range(8):
                p_lo = tle.dsa.extract_slice(packed, (kt, 0), (1, 128), (1, 1)).reshape(
                    8, 16
                )
                p_hi = tle.dsa.extract_slice(
                    packed_hi, (kt, 0), (1, 128), (1, 1)
                ).reshape(8, 16)
                m16 = tl.zeros((16, 16), dtype=tl.int32)
                m16 = tle.dsa.insert_slice(m16, p_lo, (0, 0), (8, 16), (1, 1))
                m16 = tle.dsa.insert_slice(m16, p_hi, (8, 0), (8, 16), (1, 1))
                w4 = tl.trans(m16).reshape(4, 64)
                w_nat = tle.dsa.insert_slice(w_nat, w4, (kt * 4, 0), (4, 64), (1, 1))

            q0 = (w_nat & 15).to(tl.float32)
            q1 = ((w_nat >> 16) & 15).to(tl.float32)
            q8 = ((w_nat >> k_hi_shift) & 15).to(tl.float32)
            q9 = ((w_nat >> (16 + k_hi_shift)) & 15).to(tl.float32)
            dot = tl.sum(
                a0[:, None] * q0
                + a1[:, None] * q1
                + a8[:, None] * q8
                + a9[:, None] * q9,
                axis=0,
            )
            if HAS_ZP:
                zp = _marlin_zero_point(zp_ptr, g, col, size_n).to(tl.float32)
                dot -= a_sum * zp
            else:
                dot -= 8.0 * a_sum

            s64 = tl.load(b_scales_ptr + g * size_n + col).to(tl.float32)
            s_nat = tl.gather(s64, sc_nat_idx, axis=0)
            acc += dot * s_nat

        if SPLITS == 1:
            if HAS_BIAS:
                bias = tl.load(bias_ptr + _marlin_bias_column(col, NATIVE_LAYOUT)).to(
                    tl.float32
                )
                acc += bias
            tl.store(out_ptr + col, acc.to(out_ptr.dtype.element_ty))
        else:
            tl.store(out_ptr + split * size_n + col, acc)

    @triton.jit
    def _marlin_gemm_group128_gemv_tle(
        a_ptr,
        b_q_ptr,
        b_scales_ptr,
        bias_ptr,
        zp_ptr,
        out_ptr,
        size_n: tl.constexpr,
        size_k: tl.constexpr,
        NATIVE_LAYOUT: tl.constexpr,
        SINGLE_SCALE: tl.constexpr,
        HAS_ZP: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        SPLITS: tl.constexpr,
        PERSISTENT: tl.constexpr,
    ):
        """Pure-Vector (40 AIV) 64-wide SIMD GEMV for M=1 with Split-K."""
        if PERSISTENT:
            num_n_tiles: tl.constexpr = size_n // 64
            total_tasks: tl.constexpr = num_n_tiles * SPLITS
            for task in range(tl.program_id(0), total_tasks, tl.num_programs(0)):
                tile_n = task % num_n_tiles
                split = task // num_n_tiles
                _marlin_gemm_gemv_tile_tle(
                    tile_n,
                    split,
                    a_ptr,
                    b_q_ptr,
                    b_scales_ptr,
                    bias_ptr,
                    zp_ptr,
                    out_ptr,
                    size_n,
                    size_k,
                    NATIVE_LAYOUT,
                    SINGLE_SCALE,
                    HAS_ZP,
                    HAS_BIAS,
                    SPLITS,
                )
        else:
            _marlin_gemm_gemv_tile_tle(
                tl.program_id(0),
                tl.program_id(1),
                a_ptr,
                b_q_ptr,
                b_scales_ptr,
                bias_ptr,
                zp_ptr,
                out_ptr,
                size_n,
                size_k,
                NATIVE_LAYOUT,
                SINGLE_SCALE,
                HAS_ZP,
                HAS_BIAS,
                SPLITS,
            )

    @triton.jit
    def _marlin_gemm_gemv_reduce_kernel(
        partial_ptr,
        bias_ptr,
        c_ptr,
        size_n: tl.constexpr,
        NATIVE_LAYOUT: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        SPLITS: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        """Lock-free Split-K reduction for M=1 GEMV."""
        pid = tl.program_id(0)
        col = pid * BLOCK_N + tl.arange(0, BLOCK_N)
        mask = col < size_n
        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for s in tl.static_range(SPLITS):
            acc += tl.load(partial_ptr + s * size_n + col, mask=mask, other=0.0)
        if HAS_BIAS:
            bias = tl.load(
                bias_ptr + _marlin_bias_column(col, NATIVE_LAYOUT),
                mask=mask,
                other=0.0,
            ).to(tl.float32)
            acc += bias
        tl.store(c_ptr + col, acc.to(c_ptr.dtype.element_ty), mask=mask)

    @triton.jit(do_not_specialize=["size_m"])
    def _marlin_gemm_dequant_pack_a_tle(
        a_ptr,
        a_out_ptr,
        b_q_ptr,
        b_scales_ptr,
        zp_ptr,
        perm_ptr,
        b_out_ptr,
        size_m,
        size_n: tl.constexpr,
        size_k: tl.constexpr,
        stride_am,
        NATIVE_LAYOUT: tl.constexpr,
        SINGLE_SCALE: tl.constexpr,
        HAS_ZP: tl.constexpr,
        ACT_ORDER: tl.constexpr,
        USE_FP32_MUL: tl.constexpr,
        PA_BM: tl.constexpr,
        NUM_PROGS: tl.constexpr,
    ):
        """Stage 1 (40 AIV): Fused weight dequantization + activation K-pack."""
        num_groups: tl.constexpr = size_k // 128
        num_n_tiles: tl.constexpr = size_n // 64
        b_tasks: tl.constexpr = num_groups * num_n_tiles
        a_m_tiles = tl.cdiv(size_m, PA_BM)
        a_tasks = a_m_tiles * num_groups
        total_tasks = b_tasks + a_tasks

        if NATIVE_LAYOUT:
            k_hi_shift: tl.constexpr = 4
            n_hi_shift: tl.constexpr = 8
        else:
            k_hi_shift: tl.constexpr = 8
            n_hi_shift: tl.constexpr = 4

        kt_idx = tl.arange(0, 8)
        j = tl.arange(0, 128)
        c64 = tl.arange(0, 64)
        sc_nat_idx = _marlin_scale_column(c64, SINGLE_SCALE)
        out_dt = b_out_ptr.dtype.element_ty

        q_sub = j % 32
        q_seg = j // 32
        k_off = (q_seg % 2) + (q_seg // 2) * 8
        a_idx_1d = (q_sub // 4) * 16 + (q_sub % 4) * 2 + k_off
        a_idx_2d = tl.broadcast_to(a_idx_1d[None, :], (PA_BM, 128))
        rm_base = tl.arange(0, PA_BM)

        for task in range(tl.program_id(0), total_tasks, NUM_PROGS):
            if task < b_tasks:
                g = task // num_n_tiles
                tile_n = task % num_n_tiles
                col = tile_n * 64 + c64

                w_offs = (
                    g * (16 * size_n)
                    + kt_idx[:, None] * (2 * size_n)
                    + tile_n * 128
                    + j[None, :]
                )
                packed = tl.load(b_q_ptr + w_offs)
                packed_hi = packed >> n_hi_shift

                w_nat = tl.zeros((32, 64), dtype=tl.int32)
                for kt in tl.static_range(8):
                    p_lo = tle.dsa.extract_slice(
                        packed, (kt, 0), (1, 128), (1, 1)
                    ).reshape(8, 16)
                    p_hi = tle.dsa.extract_slice(
                        packed_hi, (kt, 0), (1, 128), (1, 1)
                    ).reshape(8, 16)
                    m16 = tl.zeros((16, 16), dtype=tl.int32)
                    m16 = tle.dsa.insert_slice(m16, p_lo, (0, 0), (8, 16), (1, 1))
                    m16 = tle.dsa.insert_slice(m16, p_hi, (8, 0), (8, 16), (1, 1))
                    w4 = tl.trans(m16).reshape(4, 64)
                    w_nat = tle.dsa.insert_slice(
                        w_nat, w4, (kt * 4, 0), (4, 64), (1, 1)
                    )

                s64 = tl.load(b_scales_ptr + g * size_n + col)
                s_nat = tl.gather(s64, sc_nat_idx, axis=0)
                if HAS_ZP:
                    zp = _marlin_zero_point(zp_ptr, g, col, size_n)[None, :]
                else:
                    zp = 8

                b_full = tl.zeros((128, 64), dtype=out_dt)
                if USE_FP32_MUL:
                    sf = s_nat.to(tl.float32)[None, :]
                    b_full = tle.dsa.insert_slice(
                        b_full,
                        (((w_nat & 15) - zp).to(tl.float32) * sf).to(out_dt),
                        (0, 0),
                        (32, 64),
                        (1, 1),
                    )
                    b_full = tle.dsa.insert_slice(
                        b_full,
                        ((((w_nat >> 16) & 15) - zp).to(tl.float32) * sf).to(out_dt),
                        (32, 0),
                        (32, 64),
                        (1, 1),
                    )
                    b_full = tle.dsa.insert_slice(
                        b_full,
                        ((((w_nat >> k_hi_shift) & 15) - zp).to(tl.float32) * sf).to(
                            out_dt
                        ),
                        (64, 0),
                        (32, 64),
                        (1, 1),
                    )
                    b_full = tle.dsa.insert_slice(
                        b_full,
                        (
                            (((w_nat >> (16 + k_hi_shift)) & 15) - zp).to(tl.float32)
                            * sf
                        ).to(out_dt),
                        (96, 0),
                        (32, 64),
                        (1, 1),
                    )
                else:
                    s_nat_2d = s_nat[None, :]
                    if HAS_ZP:
                        zp16 = zp.to(tl.int16)
                    else:
                        zp16 = 8
                    b_full = tle.dsa.insert_slice(
                        b_full,
                        ((w_nat & 15).to(tl.int16) - zp16).to(out_dt) * s_nat_2d,
                        (0, 0),
                        (32, 64),
                        (1, 1),
                    )
                    b_full = tle.dsa.insert_slice(
                        b_full,
                        (((w_nat >> 16) & 15).to(tl.int16) - zp16).to(out_dt)
                        * s_nat_2d,
                        (32, 0),
                        (32, 64),
                        (1, 1),
                    )
                    b_full = tle.dsa.insert_slice(
                        b_full,
                        (((w_nat >> k_hi_shift) & 15).to(tl.int16) - zp16).to(out_dt)
                        * s_nat_2d,
                        (64, 0),
                        (32, 64),
                        (1, 1),
                    )
                    b_full = tle.dsa.insert_slice(
                        b_full,
                        (((w_nat >> (16 + k_hi_shift)) & 15).to(tl.int16) - zp16).to(
                            out_dt
                        )
                        * s_nat_2d,
                        (96, 0),
                        (32, 64),
                        (1, 1),
                    )

                out_blk = tl.make_block_ptr(
                    base=b_out_ptr,
                    shape=(size_k, size_n),
                    strides=(size_n, 1),
                    offsets=(g * 128, tile_n * 64),
                    block_shape=(128, 64),
                    order=(1, 0),
                )
                tl.store(out_blk, b_full)
            else:
                at = task - b_tasks
                pm = at // num_groups
                g = at % num_groups
                rm = pm * PA_BM + rm_base
                mask = rm < size_m
                if ACT_ORDER:
                    k_src = tl.load(perm_ptr + g * 128 + a_idx_1d)
                    a_perm = tl.load(
                        a_ptr + rm[:, None] * stride_am + k_src[None, :],
                        mask=mask[:, None],
                        other=0.0,
                    )
                else:
                    a_grp = tl.load(
                        a_ptr + rm[:, None] * stride_am + (g * 128 + j)[None, :],
                        mask=mask[:, None],
                        other=0.0,
                    )
                    a_perm = tl.gather(a_grp, a_idx_2d, axis=1)
                tl.store(
                    a_out_ptr + rm[:, None] * size_k + (g * 128 + j)[None, :],
                    a_perm,
                    mask=mask[:, None],
                )

    @triton.jit(do_not_specialize=["size_m"])
    def _marlin_gemm_cube_tle(
        a_ptr,
        b_ptr,
        bias_ptr,
        c_ptr,
        size_m,
        size_n: tl.constexpr,
        size_k: tl.constexpr,
        NATIVE_LAYOUT: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
    ):
        """Stage 2 (20 AIC): Pure-Cube GEMM keeping FP32 accumulation in L0C."""
        pid = tl.program_id(0)
        num_m = tl.cdiv(size_m, BM)
        num_n = size_n // BN

        for task in range(pid, num_m * num_n, tl.num_programs(0)):
            pid_m = task // num_n
            pid_n = task % num_n
            start_m = pid_m * BM
            start_n = pid_n * BN
            acc = tl.zeros((BM, BN), dtype=tl.float32)
            for ki in range(size_k // BK):
                a_blk = tl.make_block_ptr(
                    base=a_ptr,
                    shape=(size_m, size_k),
                    strides=(size_k, 1),
                    offsets=(start_m, ki * BK),
                    block_shape=(BM, BK),
                    order=(1, 0),
                )
                b_blk = tl.make_block_ptr(
                    base=b_ptr,
                    shape=(size_k, size_n),
                    strides=(size_n, 1),
                    offsets=(ki * BK, start_n),
                    block_shape=(BK, BN),
                    order=(1, 0),
                )
                a = tl.load(a_blk, boundary_check=(0,), padding_option="zero")
                b = tl.load(b_blk)
                acc = tl.dot(a, b, acc)

            if HAS_BIAS:
                rn = start_n + tl.arange(0, BN)
                bias = tl.load(bias_ptr + _marlin_bias_column(rn, NATIVE_LAYOUT)).to(
                    tl.float32
                )
                acc += bias[None, :]

            c_blk = tl.make_block_ptr(
                base=c_ptr,
                shape=(size_m, size_n),
                strides=(size_n, 1),
                offsets=(start_m, start_n),
                block_shape=(BM, BN),
                order=(1, 0),
            )
            tl.store(c_blk, acc.to(c_ptr.dtype.element_ty), boundary_check=(0,))


def _b_q_type_id(b_q_type) -> int:
    return b_q_type.id if hasattr(b_q_type, "id") else int(b_q_type)


def marlin_gemm(
    a: torch.Tensor,
    c: Optional[torch.Tensor],
    b_q_weight: torch.Tensor,
    b_bias: Optional[torch.Tensor],
    b_scales: torch.Tensor,
    a_scales: Optional[torch.Tensor],
    global_scale: Optional[torch.Tensor],
    b_zeros: Optional[torch.Tensor],
    workspace: torch.Tensor,
    b_q_type,
    size_m: int,
    size_n: int,
    size_k: int,
    use_atomic_add: bool = False,
    use_fp32_reduce: bool = False,
    is_zp_float: bool = False,
) -> torch.Tensor:
    """Run vLLM 0.32 Marlin for GPTQ or AWQ INT4 and FP16/BF16 activations.

    Pass vLLM-repacked weights, permuted scales and bias, and packed integer
    zero points for AWQ. The kernel preserves FP32 accumulation with either
    reduction flag. A supplied output buffer must have independent storage.
    """
    logger.debug("GEMS_ASCEND MARLIN_GEMM")
    return _marlin_gemm(
        a,
        c,
        b_q_weight,
        b_bias,
        b_scales,
        a_scales,
        global_scale,
        b_zeros,
        None,
        None,
        workspace,
        b_q_type,
        size_m,
        size_n,
        size_k,
        use_atomic_add=use_atomic_add,
        use_fp32_reduce=use_fp32_reduce,
        is_zp_float=is_zp_float,
        weight_layout="vllm",
    )


def _marlin_gemm(
    a: torch.Tensor,
    c: Optional[torch.Tensor],
    b_q_weight: torch.Tensor,
    b_bias: Optional[torch.Tensor],
    b_scales: torch.Tensor,
    a_scales: Optional[torch.Tensor],
    global_scale: Optional[torch.Tensor],
    b_zeros: Optional[torch.Tensor],
    g_idx: Optional[torch.Tensor],
    perm: Optional[torch.Tensor],
    workspace: torch.Tensor,
    b_q_type,
    size_m: int,
    size_n: int,
    size_k: int,
    is_k_full: bool = True,
    use_atomic_add: bool = False,
    use_fp32_reduce: bool = False,
    is_zp_float: bool = False,
    *,
    weight_layout: Optional[str] = None,
) -> torch.Tensor:
    """Dispatch GPTQ uint4b8 and AWQ uint4 with FP16/BF16 activations."""
    quant_type = _b_q_type_id(b_q_type)
    if quant_type not in (UINT4B8_ID, UINT4_ID):
        raise NotImplementedError(f"unsupported W4A16 quant type id {quant_type}")
    if weight_layout not in (None, "flaggems", "vllm"):
        raise ValueError("weight_layout must be 'flaggems' or 'vllm'")
    has_zp = quant_type == UINT4_ID
    native_layout = weight_layout == "vllm" or (weight_layout is None and has_zp)
    has_g_idx = g_idx is not None and (not native_layout or g_idx.numel() > 0)
    has_perm = perm is not None and (not native_layout or perm.numel() > 0)
    act_order = has_g_idx and has_perm
    if (has_g_idx or has_perm) and (not native_layout or has_zp or not act_order):
        raise NotImplementedError("act_order requires native GPTQ g_idx and perm")
    if a_scales is not None or global_scale is not None:
        raise NotImplementedError("quantized activations are not supported")
    if is_zp_float:
        raise NotImplementedError("AWQ requires packed integer zero points")
    if has_zp and not native_layout:
        raise NotImplementedError("AWQ requires the native vLLM weight layout")
    supplied_zeros = b_zeros is not None and (not native_layout or b_zeros.numel() > 0)
    if has_zp != supplied_zeros:
        raise ValueError("packed zero points are required for AWQ only")
    indexed_groups = act_order and not is_k_full

    dtype = a.dtype
    device = a.device
    if dtype not in (torch.float16, torch.bfloat16):
        raise NotImplementedError(f"activation dtype {dtype} not supported")
    if dtype != b_scales.dtype:
        raise NotImplementedError("b_scales dtype must match activation dtype")
    if size_k % _K_TILE or size_n % _N_TILE:
        raise NotImplementedError(
            f"size_k must be a multiple of {_K_TILE}, size_n of {_N_TILE}"
        )
    if b_q_weight.dtype != torch.int32 or tuple(b_q_weight.shape) != (
        size_k // _K_TILE,
        size_n * 2,
    ):
        raise NotImplementedError(
            "b_q_weight must be int32 marlin-repacked (K//16, N*2)"
        )
    if b_scales.ndim != 2 or b_scales.shape[1] != size_n:
        raise ValueError("b_scales must have shape (num_groups, size_n)")
    num_groups = b_scales.shape[0]
    if num_groups == 0 or (
        not indexed_groups and (size_k % num_groups or (size_k // num_groups) % _K_TILE)
    ):
        raise NotImplementedError("group size must be a multiple of 16 dividing size_k")

    if has_zp and (
        b_zeros.dtype != torch.int32
        or b_zeros.shape != (num_groups, size_n // 8)
        or b_zeros.device != device
        or not b_zeros.is_contiguous()
    ):
        raise ValueError("AWQ zero points must be contiguous int32 (num_groups, N//8)")
    if act_order and any(
        tensor.dtype != torch.int32
        or tensor.shape != (size_k,)
        or tensor.device != device
        or not tensor.is_contiguous()
        for tensor in (g_idx, perm)
    ):
        raise ValueError("g_idx and perm must be contiguous int32 tensors of length K")

    assert device.type == "npu" and a.ndim == 2 and a.stride(1) == 1
    assert a.shape == (size_m, size_k)
    assert b_q_weight.is_contiguous() and b_scales.is_contiguous()
    assert b_q_weight.device == b_scales.device == device

    if c is None:
        c = torch.empty((size_m, size_n), dtype=dtype, device=device)
    else:
        assert c.shape == (size_m, size_n) and c.dtype == dtype and c.is_contiguous()
        assert c.device == device
        if c.numel() and any(
            operand is not None
            and operand.numel()
            and c.untyped_storage().data_ptr() == operand.untyped_storage().data_ptr()
            for operand in (a, b_q_weight, b_scales, b_bias, b_zeros, g_idx, perm)
        ):
            raise ValueError("output must not share storage with inputs")

    if size_m == 0 or size_n == 0:
        return c

    size_g = size_k // num_groups
    single_scale = native_layout and num_groups == 1
    has_bias = b_bias is not None
    if has_bias:
        assert b_bias.dtype == dtype and tuple(b_bias.shape) == (size_n,)
        assert b_bias.device == device and b_bias.is_contiguous()
    bias_ptr = b_bias if has_bias else c
    zp_ptr = b_zeros if has_zp else b_q_weight
    g_idx_ptr = g_idx if indexed_groups else b_q_weight
    perm_ptr = perm if act_order else b_q_weight

    fast_group = _HAS_TLE_DSA and size_g == _GROUP_SIZE and not indexed_groups
    dev_idx, _ = _current_device_and_stream(device)

    # Path 1: M=1 pure-Vector 64-wide SIMD GEMV (with optional lock-free Split-K).
    if fast_group and not act_order and size_m == 1:
        splits = _select_gemv_splits(size_n, num_groups)
        out_ptr = _get_partial_scratch(device, splits * size_n) if splits > 1 else c
        total_gemv_tasks = (size_n // 64) * splits
        persistent_gemv = total_gemv_tasks > _AIV_CORES
        if persistent_gemv:
            gemv_grid = (_AIV_CORES, 1, 1)
        else:
            gemv_grid = (size_n // 64, splits, 1)
        gemv_tail = (
            size_n,
            size_k,
            native_layout,
            single_scale,
            has_zp,
            has_bias,
            splits,
            persistent_gemv,
        )
        cache_key = (
            "gemv_tle",
            dev_idx,
            dtype,
            size_n,
            size_k,
            native_layout,
            single_scale,
            has_zp,
            has_bias,
            splits,
            persistent_gemv,
            a.data_ptr() % 16 == 0,
            b_q_weight.data_ptr() % 16 == 0,
            b_scales.data_ptr() % 16 == 0,
            bias_ptr.data_ptr() % 16 == 0,
            zp_ptr.data_ptr() % 16 == 0,
            out_ptr.data_ptr() % 16 == 0,
        )
        cached = _LAUNCH_CACHE.get(cache_key)
        if cached is not None:
            runner, tail = cached
            runner(a, b_q_weight, b_scales, bias_ptr, zp_ptr, out_ptr, *tail)
        else:
            with disable_all_blocks_parallel_env():
                compiled = _marlin_gemm_group128_gemv_tle[gemv_grid](
                    a,
                    b_q_weight,
                    b_scales,
                    bias_ptr,
                    zp_ptr,
                    out_ptr,
                    *gemv_tail,
                    **DISABLE_AUTO_BLOCKIFY,
                )
            try:
                _store_launch_cache(cache_key, (compiled[gemv_grid], gemv_tail))
            except Exception:
                pass

        if splits > 1:
            red_block = 64
            red_grid = (triton.cdiv(size_n, red_block), 1, 1)
            red_tail = (size_n, native_layout, has_bias, splits, red_block)
            red_key = (
                "gemv_red",
                dev_idx,
                dtype,
                size_n,
                native_layout,
                has_bias,
                splits,
                out_ptr.data_ptr() % 16 == 0,
                bias_ptr.data_ptr() % 16 == 0,
                c.data_ptr() % 16 == 0,
            )
            red_cached = _LAUNCH_CACHE.get(red_key)
            if red_cached is not None:
                runner, tail = red_cached
                runner(out_ptr, bias_ptr, c, *tail)
            else:
                with disable_all_blocks_parallel_env():
                    compiled = _marlin_gemm_gemv_reduce_kernel[red_grid](
                        out_ptr,
                        bias_ptr,
                        c,
                        *red_tail,
                        **DISABLE_AUTO_BLOCKIFY,
                    )
                try:
                    _store_launch_cache(red_key, (compiled[red_grid], red_tail))
                except Exception:
                    pass
        return c

    # Path 2: M > 1 decoupled 40-AIV dequant+pack_a -> 20-AIC pure-Cube GEMM.
    if fast_group and size_k * size_n <= _MAX_L2_DEQ_ELEMS:
        b_elems = size_k * size_n
        a_elems = size_m * size_k
        b_buf, a_buf = _get_deq_scratch(device, dtype, b_elems, a_elems)
        b_deq = b_buf[:b_elems].view(size_k, size_n)
        a_perm = a_buf[:a_elems].view(size_m, size_k)

        pa_bm = 4 if size_m <= 16 else 16
        total_vec_tasks = (num_groups * (size_n // 64)) + (
            triton.cdiv(size_m, pa_bm) * num_groups
        )
        vec_progs = min(_AIV_CORES, total_vec_tasks)
        vec_grid = (vec_progs, 1, 1)
        stride_am = a.stride(0)
        use_fp32_mul = dtype == torch.bfloat16
        vec_tail = (
            size_n,
            size_k,
            stride_am,
            native_layout,
            single_scale,
            has_zp,
            act_order,
            use_fp32_mul,
            pa_bm,
            vec_progs,
        )
        vec_key = (
            "deq_pa",
            dev_idx,
            dtype,
            size_n,
            size_k,
            stride_am % 16 == 0,
            native_layout,
            single_scale,
            has_zp,
            act_order,
            use_fp32_mul,
            pa_bm,
            vec_progs,
            a.data_ptr() % 16 == 0,
            a_perm.data_ptr() % 16 == 0,
            b_q_weight.data_ptr() % 16 == 0,
            b_scales.data_ptr() % 16 == 0,
            zp_ptr.data_ptr() % 16 == 0,
            perm_ptr.data_ptr() % 16 == 0,
            b_deq.data_ptr() % 16 == 0,
        )
        vec_cached = _LAUNCH_CACHE.get(vec_key)
        if vec_cached is not None:
            runner, const_tail = vec_cached
            runner(
                a,
                a_perm,
                b_q_weight,
                b_scales,
                zp_ptr,
                perm_ptr,
                b_deq,
                size_m,
                size_n,
                size_k,
                stride_am,
                *const_tail,
            )
        else:
            const_tail = vec_tail[3:]
            with disable_all_blocks_parallel_env():
                compiled = _marlin_gemm_dequant_pack_a_tle[vec_grid](
                    a,
                    a_perm,
                    b_q_weight,
                    b_scales,
                    zp_ptr,
                    perm_ptr,
                    b_deq,
                    size_m,
                    size_n,
                    size_k,
                    stride_am,
                    *const_tail,
                    **DISABLE_AUTO_BLOCKIFY,
                )
            try:
                _store_launch_cache(vec_key, (compiled[vec_grid], const_tail))
            except Exception:
                pass

        bm, bn, bk = _select_cube_tile(size_m, size_n, size_k)
        cube_tiles = triton.cdiv(size_m, bm) * (size_n // bn)
        cube_progs = min(_AIC_CORES, cube_tiles)
        cube_grid = (cube_progs, 1, 1)
        cube_const = (native_layout, has_bias, bm, bn, bk)
        cube_key = (
            "cube",
            dev_idx,
            dtype,
            size_n,
            size_k,
            native_layout,
            has_bias,
            bm,
            bn,
            bk,
            cube_progs,
            a_perm.data_ptr() % 16 == 0,
            b_deq.data_ptr() % 16 == 0,
            bias_ptr.data_ptr() % 16 == 0,
            c.data_ptr() % 16 == 0,
        )
        cube_cached = _LAUNCH_CACHE.get(cube_key)
        if cube_cached is not None:
            runner, const_tail = cube_cached
            runner(a_perm, b_deq, bias_ptr, c, size_m, size_n, size_k, *const_tail)
        else:
            with disable_all_blocks_parallel_env():
                compiled = _marlin_gemm_cube_tle[cube_grid](
                    a_perm,
                    b_deq,
                    bias_ptr,
                    c,
                    size_m,
                    size_n,
                    size_k,
                    *cube_const,
                    **DISABLE_AUTO_BLOCKIFY,
                )
            try:
                _store_launch_cache(cube_key, (compiled[cube_grid], cube_const))
            except Exception:
                pass
        return c

    # Path 3: General decoupled pure-Triton fallback (non-128 group sizes,
    # partial groups, gigantic matrices, or environments without TLE).
    b_elems = size_k * size_n
    a_elems = size_m * size_k if act_order else 1
    if b_elems <= _MAX_L2_DEQ_ELEMS:
        b_buf, a_buf = _get_deq_scratch(device, dtype, b_elems, a_elems)
        b_deq = b_buf[:b_elems].view(size_k, size_n)
        a_ord_buf = a_buf
    else:
        b_deq = torch.empty((size_k, size_n), dtype=dtype, device=device)
        a_ord_buf = None

    deq_tasks = (size_k // _K_TILE) * (size_n // _N_TILE)
    deq_progs = min(_AIV_CORES, deq_tasks)
    with disable_all_blocks_parallel_env():
        _marlin_gemm_dequant_general_kernel[(deq_progs,)](
            b_q_weight,
            b_scales,
            zp_ptr,
            g_idx_ptr,
            b_deq,
            size_n,
            size_k,
            size_g,
            num_groups,
            NATIVE_LAYOUT=native_layout,
            SINGLE_SCALE=single_scale,
            HAS_ZP=has_zp,
            INDEXED_GROUPS=indexed_groups,
            NUM_PROGS=deq_progs,
            **DISABLE_AUTO_BLOCKIFY,
        )

        if act_order:
            if a_ord_buf is not None:
                a_in = a_ord_buf[:a_elems].view(size_m, size_k)
            else:
                a_in = torch.empty((size_m, size_k), dtype=dtype, device=device)
            reorder_grid = (triton.cdiv(size_m, 16), triton.cdiv(size_k, 64))
            _marlin_gemm_reorder_a_kernel[reorder_grid](
                a,
                perm_ptr,
                a_in,
                size_m,
                size_k,
                a.stride(0),
                BLOCK_M=16,
                BLOCK_K=64,
                **DISABLE_AUTO_BLOCKIFY,
            )
        else:
            a_in = a

        bm, bn, _ = _select_cube_tile(size_m, size_n, size_k)
        bk = 128 if size_k % 128 == 0 else (64 if size_k % 64 == 0 else _K_TILE)
        cube_tiles = triton.cdiv(size_m, bm) * (size_n // bn)
        cube_progs = min(_AIC_CORES, cube_tiles)
        _marlin_gemm_cube_general_kernel[(cube_progs,)](
            a_in,
            b_deq,
            bias_ptr,
            c,
            size_m,
            size_n,
            size_k,
            a_in.stride(0),
            NATIVE_LAYOUT=native_layout,
            HAS_BIAS=has_bias,
            BM=bm,
            BN=bn,
            BK=bk,
            **DISABLE_AUTO_BLOCKIFY,
        )
    return c
