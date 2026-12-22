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

"""Hygon BW1000 optimized Marlin W4A16 GEMM for GPTQ INT4 and AWQ INT4.

The public entry point consumes vLLM 0.32 Marlin tensors for GPTQ and AWQ.
Weights have shape (K//16, N*2) and dtype int32. Each 128-word unit
contains one 16x64 (K, N) weight tile. Scales have shape (num_groups, N)
and follow the layout's group permutation.

Hygon BW1000 (gfx936, 80 CUs, 8 MB L2) optimizations:
1. TLE shared-memory weight staging (``tle.gpu.alloc``, ``tle.gpu.copy``,
   ``tle.gpu.local_ptr``) in both the M=1 Split-K GEMV kernel (100% coalesced
   4 KB group loads into SMEM) and the M>1 group-128 GEMM kernel (single-copy
   group staging with half-tile SMEM views for SUB_K64), with automatic
   pure-Triton fallback when TLE is unavailable.
2. Single-kernel Split-K with L2-coherent last-tile atomic counter reduction
   over per-stream reusable scratch buffers (eliminates the second reduction
   kernel launch and per-call partial allocation).
3. BW1000-tuned tile/split policy (BM=128 with K=64 sub-loop for M>64 to
   maximize weight reuse without VGPR spilling; BM=64 for 32<M<=64; BM=16
   with aggressive Split-K for M<=32; dedicated Split-K TLE GEMV for M=1).
4. Cached pre-bound Triton compiled launchers (``compiled[grid]``) to keep
   host-to-HCU launch overhead below kernel execution time on small shapes.
"""

import threading
from typing import Optional

import torch
import triton
import triton.language as tl

from flaggems_vllm import runtime
from flaggems_vllm.utils import has_triton_tle, libentry, libtuner

if has_triton_tle(3, 6, 0):
    try:
        import triton.experimental.tle as _tle_pkg
        import triton.experimental.tle.language as tle

        try:
            _tle_prims = _tle_pkg.get_supported_primitives()
        except TypeError:
            _tle_prims = _tle_pkg.get_supported_primitives("hygon")
        _HAS_TLE_SMEM = (
            hasattr(tle, "gpu")
            and "gpu.alloc" in _tle_prims
            and "gpu.copy" in _tle_prims
            and "gpu.local_ptr" in _tle_prims
        )
    except (AttributeError, ImportError, KeyError, TypeError, ValueError):
        tle = None  # type: ignore[assignment]
        _HAS_TLE_SMEM = False
else:
    tle = None  # type: ignore[assignment]
    _HAS_TLE_SMEM = False

# vLLM scalar type IDs for unsigned INT4 and bias-8 UINT4.
UINT4_ID = (4 << 8) | (1 << 50)
UINT4B8_ID = (4 << 8) | (8 << 17) | (1 << 50)

_M_TILE = 16
_N_TILE = 64
_K_TILE = 16
_GROUP_SIZE = 128
_MAX_BLOCK_M = 128
_MIN_BLOCK_M = 16
_MIN_BLOCK_N = 32
_LAUNCH_CACHE_LIMIT = 512

_W4A16_CONFIGS = [
    triton.Config({}, num_warps=4, num_stages=3),
    triton.Config({}, num_warps=8, num_stages=3),
]

# Per-(device_index, stream_ptr) reusable scratch buffers for single-kernel Split-K:
# partial_buf (fp32) and lock_buf (int32, always reset to zero by last split).
_SPLITK_SCRATCH: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = {}
_LAUNCH_CACHE: dict[tuple, tuple] = {}
_LAUNCH_CACHE_LOCK = threading.Lock()


def _get_splitk_scratch(
    device: torch.device, partial_elems: int, num_locks: int
) -> tuple[torch.Tensor, torch.Tensor]:
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    stream_ptr = torch.cuda.current_stream(device).cuda_stream
    key = (dev_idx, stream_ptr)
    entry = _SPLITK_SCRATCH.get(key)
    if entry is None:
        partial_buf = torch.empty(
            max(partial_elems, 2 * 1024 * 1024), dtype=torch.float32, device=device
        )
        lock_buf = torch.zeros(max(num_locks, 4096), dtype=torch.int32, device=device)
        _SPLITK_SCRATCH[key] = (partial_buf, lock_buf)
        return partial_buf, lock_buf
    partial_buf, lock_buf = entry
    need_update = False
    if partial_buf.numel() < partial_elems:
        partial_buf = torch.empty(partial_elems, dtype=torch.float32, device=device)
        need_update = True
    if lock_buf.numel() < num_locks:
        lock_buf = torch.zeros(num_locks, dtype=torch.int32, device=device)
        need_update = True
    if need_update:
        _SPLITK_SCRATCH[key] = (partial_buf, lock_buf)
    return partial_buf, lock_buf


def _select_hygon_group128_policy(
    size_m: int, size_n: int, num_groups: int
) -> tuple[int, int, int, bool, int, int]:
    """Select (splits, block_m, block_n, sub_k64, num_warps, num_stages) for BW1000."""
    if size_m <= 32:
        block_m = 16
        if size_n <= 512 and num_groups <= 4:
            block_n, num_warps = 32, 2
        else:
            block_n, num_warps = 64, 4
        sub_k64 = False
        if num_groups >= 12:
            target = 8
        elif num_groups >= 8:
            target = 8 if size_n <= 1024 else 4
        elif num_groups >= 4:
            target = 4 if size_n <= 1024 else 2
        elif num_groups >= 2:
            target = 2
        else:
            target = 1
    elif size_m <= 64:
        block_m, block_n, sub_k64, num_warps = 64, 64, False, 4
        if num_groups >= 8:
            target = 4
        elif num_groups >= 4:
            target = 4 if size_n <= 1024 else 2
        elif num_groups >= 2:
            target = 2
        else:
            target = 1
    elif size_m <= 128:
        block_m, block_n, sub_k64, num_warps = 128, 64, True, 4
        if num_groups >= 8:
            target = 4
        elif num_groups >= 4:
            target = 4 if size_n <= 1024 else 2
        elif num_groups >= 2:
            target = 2 if size_n <= 1024 else 1
        else:
            target = 1
    else:
        block_m, block_n, sub_k64, num_warps = 128, 64, True, 4
        target = 2 if (size_m <= 256 and size_n <= 1024 and num_groups >= 4) else 1

    split_target = min(target, num_groups)
    groups_per_split = triton.cdiv(num_groups, split_target)
    splits = triton.cdiv(num_groups, groups_per_split)
    return splits, block_m, block_n, sub_k64, num_warps, 1


def _select_hygon_gemv_policy(size_n: int, size_k: int) -> tuple[int, int, int]:
    """Select (block_n_pairs, num_warps, num_stages) for M=1 GEMV on BW1000."""
    if size_n <= 512:
        return 2, 4, 1
    if size_n <= 1024:
        return 4, 4, 1
    return 4, 4, 1


def _select_hygon_gemv_tle_policy(
    size_n: int, num_groups: int
) -> tuple[int, int, int, int]:
    """Select (splits, groups_per_split, num_warps, num_stages) for TLE GEMV."""
    split_target = min(num_groups, 8)
    groups_per_split = triton.cdiv(num_groups, split_target)
    splits = triton.cdiv(num_groups, groups_per_split)
    num_warps = 2 if (size_n >= 2048 and num_groups >= 16) else 4
    return splits, groups_per_split, num_warps, 1


@triton.jit
def _marlin_scale_column(col, SINGLE: tl.constexpr):
    if SINGLE:
        # vLLM's single-group scales and bias use a 32-column permutation.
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
def _marlin_zero_point(zp_ptr, group, column, size_n, mask):
    # AWQ always uses the 64-column permutation, followed by INT4 interleaving.
    physical = _marlin_scale_column(column, False)
    slot = physical % 8
    shift = 4 * (slot // 2 + 4 * (slot % 2))
    packed = tl.load(zp_ptr + group * (size_n // 8) + physical // 8, mask, 0)
    return ((packed.to(tl.uint32) >> shift) & 15).to(tl.int32)


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("marlin_gemm_w4a16") or _W4A16_CONFIGS,
    key=["size_m", "size_n", "size_k"],
    strategy=["log", "log", "log"],
)
@triton.jit(do_not_specialize=["size_m"])
def _marlin_gemm_w4a16_kernel(
    a_ptr,
    b_q_ptr,
    b_scales_ptr,
    bias_ptr,
    zp_ptr,
    g_idx_ptr,
    perm_ptr,
    c_ptr,
    size_m,
    size_n,
    size_k,
    size_g,
    num_groups,
    stride_am,
    NATIVE_LAYOUT: tl.constexpr,
    SINGLE_SCALE: tl.constexpr,
    HAS_ZP: tl.constexpr,
    ACT_ORDER: tl.constexpr,
    INDEXED_GROUPS: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = rm < size_m
    kk = tl.arange(0, BLOCK_K)
    n_loc = tl.arange(0, BLOCK_N)

    # Marlin word address within a 128-word unit.
    waddr = (
        4 * (((n_loc % 8) * 4)[None, :] + ((kk % 8) // 2)[:, None])
        + (n_loc // 16)[None, :]
    )
    shift = _marlin_weight_shift(kk, n_loc, NATIVE_LAYOUT)
    scale_columns = _marlin_scale_column(rn, SINGLE_SCALE)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for kb in range(0, size_k // BLOCK_K):
        packed = tl.load(b_q_ptr + (kb * (size_n // BLOCK_N) + pid_n) * 128 + waddr)
        codes = ((packed.to(tl.uint32) >> shift) & 15).to(tl.int32)
        k = kb * BLOCK_K + kk
        if ACT_ORDER:
            a_k = tl.load(perm_ptr + k)
        else:
            a_k = k
        a = tl.load(
            a_ptr + rm[:, None] * stride_am + a_k[None, :],
            mask=mask_m[:, None],
            other=0.0,
        )
        if INDEXED_GROUPS:
            # A K shard can contain only part of a group. Read scales per K row.
            group = tl.load(g_idx_ptr + k)
            valid_group = (group >= 0) & (group < num_groups)
            scale = tl.load(
                b_scales_ptr + group[:, None] * size_n + scale_columns[None, :],
                mask=valid_group[:, None],
                other=0,
            )
            weights = ((codes - 8).to(tl.float32) * scale.to(tl.float32)).to(a.dtype)
            acc = tl.dot(a, weights, acc)
        else:
            group = (kb * BLOCK_K) // size_g
            if HAS_ZP:
                zero = _marlin_zero_point(zp_ptr, group, rn, size_n, True)
                codes -= zero[None, :]
            else:
                codes -= 8
            dot = tl.dot(a, codes.to(a.dtype))
            scale = tl.load(b_scales_ptr + group * size_n + scale_columns)
            acc += dot * scale[None, :].to(tl.float32)

    if HAS_BIAS:
        bias = tl.load(bias_ptr + _marlin_bias_column(rn, NATIVE_LAYOUT))
        acc += bias[None, :].to(tl.float32)

    out = acc.to(c_ptr.dtype.element_ty)
    tl.store(
        c_ptr + rm[:, None] * size_n + rn[None, :],
        out,
        mask=mask_m[:, None],
    )


@triton.jit(do_not_specialize=["size_m"])
def _marlin_gemm_group128_kernel(
    a_ptr,
    b_q_ptr,
    b_scales_ptr,
    bias_ptr,
    zp_ptr,
    perm_ptr,
    partial_ptr,
    lock_ptr,
    c_ptr,
    size_m,
    size_n: tl.constexpr,
    size_k: tl.constexpr,
    stride_am,
    NATIVE_LAYOUT: tl.constexpr,
    SINGLE_SCALE: tl.constexpr,
    HAS_ZP: tl.constexpr,
    ACT_ORDER: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    SPLITS: tl.constexpr,
    GROUPS_PER_SPLIT: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SUB_K64: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    split = tl.program_id(2)
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = rm < size_m
    scale_columns = _marlin_scale_column(rn, SINGLE_SCALE)
    a_rows = rm[:, None] * stride_am
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    group_start = split * GROUPS_PER_SPLIT
    group_end = tl.minimum(group_start + GROUPS_PER_SPLIT, size_k // 128)

    # Read packed int32 words in coalesced memory order (zero redundant word loads).
    words = tl.arange(0, BLOCK_N * 2)
    if BLOCK_N == 32:
        words = words // 2 * 4 + words % 2 + (pid_n % 2) * 2
    nibble_shift = tl.arange(0, 8) * 4

    if SUB_K64:
        k_tile = tl.arange(0, 4)
        weight_offsets = (
            k_tile[:, None] * (2 * size_n)
            + (pid_n * BLOCK_N // 64) * 128
            + words[None, :]
        )
        kk64 = tl.arange(0, 64)
        for group in range(group_start, group_end):
            if HAS_ZP:
                zero = _marlin_zero_point(zp_ptr, group, rn, size_n, True)
            dot = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
            for half in tl.static_range(2):
                packed = tl.load(
                    b_q_ptr + (group * 8 + half * 4) * (2 * size_n) + weight_offsets
                ).to(tl.uint32)
                nibbles = (packed[:, :, None] >> nibble_shift[None, None, :]) & 15
                nibbles = nibbles.reshape(4, 8, 4, BLOCK_N // 16, 2, 2, 2)
                if NATIVE_LAYOUT:
                    nibbles = nibbles.permute(0, 6, 2, 4, 3, 5, 1)
                else:
                    nibbles = nibbles.permute(0, 5, 2, 4, 3, 6, 1)
                quantized = nibbles.reshape(64, BLOCK_N).to(tl.int32)
                if HAS_ZP:
                    quantized -= zero[None, :]
                else:
                    quantized -= 8
                k = group * 128 + half * 64 + kk64
                if ACT_ORDER:
                    k = tl.load(perm_ptr + k)
                a = tl.load(a_ptr + a_rows + k[None, :], mask=mask_m[:, None], other=0)
                dot = tl.dot(a, quantized.to(a.dtype), dot)
            scale = tl.load(b_scales_ptr + group * size_n + scale_columns)
            acc += dot * scale[None, :].to(tl.float32)
    else:
        k_tile = tl.arange(0, 8)
        weight_offsets = (
            k_tile[:, None] * (2 * size_n)
            + (pid_n * BLOCK_N // 64) * 128
            + words[None, :]
        )
        kk = tl.arange(0, 128)
        for group in range(group_start, group_end):
            packed = tl.load(b_q_ptr + group * (16 * size_n) + weight_offsets).to(
                tl.uint32
            )
            nibbles = (packed[:, :, None] >> nibble_shift[None, None, :]) & 15
            nibbles = nibbles.reshape(8, 8, 4, BLOCK_N // 16, 2, 2, 2)
            if NATIVE_LAYOUT:
                nibbles = nibbles.permute(0, 6, 2, 4, 3, 5, 1)
            else:
                nibbles = nibbles.permute(0, 5, 2, 4, 3, 6, 1)
            quantized = nibbles.reshape(128, BLOCK_N).to(tl.int32)
            if HAS_ZP:
                zero = _marlin_zero_point(zp_ptr, group, rn, size_n, True)
                quantized -= zero[None, :]
            else:
                quantized -= 8
            k = group * 128 + kk
            if ACT_ORDER:
                k = tl.load(perm_ptr + k)
            a = tl.load(a_ptr + a_rows + k[None, :], mask=mask_m[:, None], other=0)
            dot = tl.dot(a, quantized.to(a.dtype))
            scale = tl.load(b_scales_ptr + group * size_n + scale_columns)
            acc += dot * scale[None, :].to(tl.float32)

    out_offsets = rm[:, None] * size_n + rn[None, :]
    if SPLITS == 1:
        if HAS_BIAS:
            bias = tl.load(bias_ptr + _marlin_bias_column(rn, NATIVE_LAYOUT))
            acc += bias[None, :].to(tl.float32)
        tl.store(
            c_ptr + out_offsets,
            acc.to(c_ptr.dtype.element_ty),
            mask=mask_m[:, None],
        )
    else:
        # Single-kernel Split-K: store partial tile to L2, barrier across waves,
        # then let the last arriving split sum all partials in FP32 and write C.
        tile_elems = BLOCK_M * BLOCK_N
        num_n_tiles = size_n // BLOCK_N
        tile_id = pid_m * num_n_tiles + pid_n
        local_idx = (
            tl.arange(0, BLOCK_M)[:, None] * BLOCK_N + tl.arange(0, BLOCK_N)[None, :]
        )
        p_base = tile_id * (SPLITS * tile_elems) + local_idx
        tl.store(partial_ptr + p_base + split * tile_elems, acc, cache_modifier=".cg")
        tl.debug_barrier()
        old = tl.atomic_add(lock_ptr + tile_id, 1, sem="acq_rel")
        if old == SPLITS - 1:
            total = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
            for s in tl.static_range(SPLITS):
                total += tl.load(
                    partial_ptr + p_base + s * tile_elems, cache_modifier=".cg"
                )
            if HAS_BIAS:
                bias = tl.load(bias_ptr + _marlin_bias_column(rn, NATIVE_LAYOUT))
                total += bias[None, :].to(tl.float32)
            tl.store(
                c_ptr + out_offsets,
                total.to(c_ptr.dtype.element_ty),
                mask=mask_m[:, None],
            )
            tl.atomic_xchg(lock_ptr + tile_id, 0)


@triton.jit
def _marlin_gemm_group128_gemv(
    a_ptr,
    b_q_ptr,
    b_scales_ptr,
    bias_ptr,
    zp_ptr,
    c_ptr,
    size_n: tl.constexpr,
    size_k: tl.constexpr,
    NATIVE_LAYOUT: tl.constexpr,
    SINGLE_SCALE: tl.constexpr,
    HAS_ZP: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BLOCK_GROUPS: tl.constexpr,
    BLOCK_N_PAIRS: tl.constexpr,
):
    # One word holds four K values for each of the two columns n and n + 8.
    paired = tl.program_id(0) * BLOCK_N_PAIRS + tl.arange(0, BLOCK_N_PAIRS)
    n = paired // 8 * 16 + paired % 8
    k_word = tl.arange(0, BLOCK_GROUPS * 32)
    k = k_word // 4 * 16 + k_word % 4 * 2
    valid_k = k < size_k
    word = n // 64 * 128 + 16 * (n % 8) + (n % 64) // 16
    offsets = word[:, None] + (k_word // 4 * (2 * size_n) + 4 * (k_word % 4))[None, :]
    packed = tl.load(b_q_ptr + offsets, mask=valid_k[None, :], other=0)
    packed = packed.to(tl.uint32)

    a0 = tl.load(a_ptr + k, mask=valid_k, other=0).to(tl.float32)
    a1 = tl.load(a_ptr + k + 1, mask=valid_k, other=0).to(tl.float32)
    a8 = tl.load(a_ptr + k + 8, mask=valid_k, other=0).to(tl.float32)
    a9 = tl.load(a_ptr + k + 9, mask=valid_k, other=0).to(tl.float32)
    group = tl.arange(0, BLOCK_GROUPS)
    for half in tl.static_range(2):
        col = n + 8 * half
        if NATIVE_LAYOUT:
            shift = 8 * half
            k_high_shift = 4
        else:
            shift = 4 * half
            k_high_shift = 8
        if HAS_ZP:
            zero = _marlin_zero_point(
                zp_ptr, (k // 128)[None, :], col[:, None], size_n, valid_k[None, :]
            ).to(tl.float32)
        else:
            zero = 8.0
        q0 = ((packed >> shift) & 15).to(tl.float32) - zero
        q1 = ((packed >> (16 + shift)) & 15).to(tl.float32) - zero
        q8 = ((packed >> (k_high_shift + shift)) & 15).to(tl.float32) - zero
        q9 = ((packed >> (16 + k_high_shift + shift)) & 15).to(tl.float32) - zero
        dot = a0[None, :] * q0 + a1[None, :] * q1 + a8[None, :] * q8 + a9[None, :] * q9
        group_dot = tl.sum(dot.reshape(BLOCK_N_PAIRS, BLOCK_GROUPS, 32), 2)
        scale_col = _marlin_scale_column(col, SINGLE_SCALE)
        scale = tl.load(
            b_scales_ptr + scale_col[:, None] + (group * size_n)[None, :],
            mask=group[None, :] < size_k // 128,
            other=0,
        )
        acc = tl.sum(group_dot * scale.to(tl.float32), 1)
        if HAS_BIAS:
            bias_col = _marlin_bias_column(col, NATIVE_LAYOUT)
            acc += tl.load(bias_ptr + bias_col).to(tl.float32)
        tl.store(c_ptr + col, acc.to(c_ptr.dtype.element_ty))


if _HAS_TLE_SMEM:

    @triton.jit(do_not_specialize=["size_m"])
    def _marlin_gemm_group128_tle_kernel(
        a_ptr,
        b_q_ptr,
        b_scales_ptr,
        bias_ptr,
        zp_ptr,
        perm_ptr,
        partial_ptr,
        lock_ptr,
        c_ptr,
        size_m,
        size_n: tl.constexpr,
        size_k: tl.constexpr,
        stride_am,
        NATIVE_LAYOUT: tl.constexpr,
        SINGLE_SCALE: tl.constexpr,
        HAS_ZP: tl.constexpr,
        ACT_ORDER: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        SPLITS: tl.constexpr,
        GROUPS_PER_SPLIT: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        SUB_K64: tl.constexpr,
    ):
        """Group-128 Marlin GEMM using TLE SMEM staging for packed weights."""
        pid_n = tl.program_id(0)
        pid_m = tl.program_id(1)
        split = tl.program_id(2)
        rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_m = rm < size_m
        scale_columns = _marlin_scale_column(rn, SINGLE_SCALE)
        a_rows = rm[:, None] * stride_am
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

        group_start = split * GROUPS_PER_SPLIT
        group_end = tl.minimum(group_start + GROUPS_PER_SPLIT, size_k // 128)

        words = tl.arange(0, BLOCK_N * 2)
        if BLOCK_N == 32:
            words = words // 2 * 4 + words % 2 + (pid_n % 2) * 2
        nibble_shift = tl.arange(0, 8) * 4

        k_tile = tl.arange(0, 8)
        weight_offsets = (
            k_tile[:, None] * (2 * size_n)
            + (pid_n * BLOCK_N // 64) * 128
            + words[None, :]
        )
        w_smem = tle.gpu.alloc(
            (8, BLOCK_N * 2),
            tl.int32,
            scope=tle.gpu.smem,
            nv_mma_shared_layout=False,
        )

        if SUB_K64:
            r0 = tl.broadcast_to(tl.arange(0, 4)[:, None], (4, BLOCK_N * 2))
            c0 = tl.broadcast_to(
                tl.arange(0, BLOCK_N * 2)[None, :], (4, BLOCK_N * 2)
            )
            sp0 = tle.gpu.local_ptr(w_smem, (r0, c0))
            sp1 = tle.gpu.local_ptr(w_smem, (r0 + 4, c0))
            kk64 = tl.arange(0, 64)
            for group in range(group_start, group_end):
                tle.gpu.copy(
                    b_q_ptr + group * (16 * size_n) + weight_offsets,
                    w_smem,
                    (8, BLOCK_N * 2),
                )
                tl.debug_barrier()
                if HAS_ZP:
                    zero = _marlin_zero_point(zp_ptr, group, rn, size_n, True)
                dot = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
                for half in tl.static_range(2):
                    packed = tl.load(sp0 if half == 0 else sp1).to(tl.uint32)
                    nibbles = (
                        packed[:, :, None] >> nibble_shift[None, None, :]
                    ) & 15
                    nibbles = nibbles.reshape(4, 8, 4, BLOCK_N // 16, 2, 2, 2)
                    if NATIVE_LAYOUT:
                        nibbles = nibbles.permute(0, 6, 2, 4, 3, 5, 1)
                    else:
                        nibbles = nibbles.permute(0, 5, 2, 4, 3, 6, 1)
                    quantized = nibbles.reshape(64, BLOCK_N).to(tl.int32)
                    if HAS_ZP:
                        quantized -= zero[None, :]
                    else:
                        quantized -= 8
                    k = group * 128 + half * 64 + kk64
                    if ACT_ORDER:
                        k = tl.load(perm_ptr + k)
                    a = tl.load(
                        a_ptr + a_rows + k[None, :],
                        mask=mask_m[:, None],
                        other=0,
                    )
                    dot = tl.dot(a, quantized.to(a.dtype), dot)
                if GROUPS_PER_SPLIT > 1:
                    tl.debug_barrier()
                scale = tl.load(b_scales_ptr + group * size_n + scale_columns)
                acc += dot * scale[None, :].to(tl.float32)
        else:
            w_sp = tle.gpu.local_ptr(w_smem)
            kk = tl.arange(0, 128)
            for group in range(group_start, group_end):
                tle.gpu.copy(
                    b_q_ptr + group * (16 * size_n) + weight_offsets,
                    w_smem,
                    (8, BLOCK_N * 2),
                )
                tl.debug_barrier()
                packed = tl.load(w_sp).to(tl.uint32)
                if GROUPS_PER_SPLIT > 1:
                    tl.debug_barrier()
                nibbles = (
                    packed[:, :, None] >> nibble_shift[None, None, :]
                ) & 15
                nibbles = nibbles.reshape(8, 8, 4, BLOCK_N // 16, 2, 2, 2)
                if NATIVE_LAYOUT:
                    nibbles = nibbles.permute(0, 6, 2, 4, 3, 5, 1)
                else:
                    nibbles = nibbles.permute(0, 5, 2, 4, 3, 6, 1)
                quantized = nibbles.reshape(128, BLOCK_N).to(tl.int32)
                if HAS_ZP:
                    zero = _marlin_zero_point(zp_ptr, group, rn, size_n, True)
                    quantized -= zero[None, :]
                else:
                    quantized -= 8
                k = group * 128 + kk
                if ACT_ORDER:
                    k = tl.load(perm_ptr + k)
                a = tl.load(
                    a_ptr + a_rows + k[None, :],
                    mask=mask_m[:, None],
                    other=0,
                )
                dot = tl.dot(a, quantized.to(a.dtype))
                scale = tl.load(b_scales_ptr + group * size_n + scale_columns)
                acc += dot * scale[None, :].to(tl.float32)

        out_offsets = rm[:, None] * size_n + rn[None, :]
        if SPLITS == 1:
            if HAS_BIAS:
                bias = tl.load(
                    bias_ptr + _marlin_bias_column(rn, NATIVE_LAYOUT)
                )
                acc += bias[None, :].to(tl.float32)
            tl.store(
                c_ptr + out_offsets,
                acc.to(c_ptr.dtype.element_ty),
                mask=mask_m[:, None],
            )
        else:
            tile_elems = BLOCK_M * BLOCK_N
            num_n_tiles = size_n // BLOCK_N
            tile_id = pid_m * num_n_tiles + pid_n
            local_idx = (
                tl.arange(0, BLOCK_M)[:, None] * BLOCK_N
                + tl.arange(0, BLOCK_N)[None, :]
            )
            p_base = tile_id * (SPLITS * tile_elems) + local_idx
            tl.store(
                partial_ptr + p_base + split * tile_elems,
                acc,
                cache_modifier=".cg",
            )
            tl.debug_barrier()
            old = tl.atomic_add(lock_ptr + tile_id, 1, sem="acq_rel")
            if old == SPLITS - 1:
                total = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
                for s in tl.static_range(SPLITS):
                    total += tl.load(
                        partial_ptr + p_base + s * tile_elems,
                        cache_modifier=".cg",
                    )
                if HAS_BIAS:
                    bias = tl.load(
                        bias_ptr + _marlin_bias_column(rn, NATIVE_LAYOUT)
                    )
                    total += bias[None, :].to(tl.float32)
                tl.store(
                    c_ptr + out_offsets,
                    total.to(c_ptr.dtype.element_ty),
                    mask=mask_m[:, None],
                )
                tl.atomic_xchg(lock_ptr + tile_id, 0)

    @triton.jit
    def _marlin_gemm_group128_gemv_tle(
        a_ptr,
        b_q_ptr,
        b_scales_ptr,
        bias_ptr,
        zp_ptr,
        partial_ptr,
        lock_ptr,
        c_ptr,
        size_n: tl.constexpr,
        size_k: tl.constexpr,
        NATIVE_LAYOUT: tl.constexpr,
        SINGLE_SCALE: tl.constexpr,
        HAS_ZP: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        SPLITS: tl.constexpr,
        GROUPS_PER_SPLIT: tl.constexpr,
    ):
        """M=1 Split-K GEMV using TLE SMEM staging for coalesced weight loads."""
        pid_n = tl.program_id(0)
        split = tl.program_id(1)
        group_start = split * GROUPS_PER_SPLIT
        group_end = tl.minimum(group_start + GROUPS_PER_SPLIT, size_k // 128)

        w_smem = tle.gpu.alloc(
            (8, 128),
            tl.int32,
            scope=tle.gpu.smem,
            nv_mma_shared_layout=False,
        )
        smem_base = tle.gpu.local_ptr(w_smem, (0, 0))

        k_tile = tl.arange(0, 8)
        w128 = tl.arange(0, 128)
        g_offs = k_tile[:, None] * (2 * size_n) + pid_n * 128 + w128[None, :]

        pair = tl.arange(0, 32)
        n_loc = (pair // 8) * 16 + (pair % 8)
        kw = tl.arange(0, 32)
        s_read = (
            (kw // 4)[None, :] * 128
            + (16 * (pair % 8) + (pair // 8))[:, None]
            + (4 * (kw % 4))[None, :]
        )
        k_in_grp = (kw // 4) * 16 + (kw % 4) * 2
        col0 = pid_n * 64 + n_loc
        col1 = col0 + 8
        scol0 = _marlin_scale_column(col0, SINGLE_SCALE)
        scol1 = _marlin_scale_column(col1, SINGLE_SCALE)

        acc0 = tl.zeros((32,), dtype=tl.float32)
        acc1 = tl.zeros((32,), dtype=tl.float32)

        if NATIVE_LAYOUT:
            s0, kh, s1 = 0, 4, 8
        else:
            s0, kh, s1 = 0, 8, 4

        for group in range(group_start, group_end):
            tle.gpu.copy(
                b_q_ptr + group * (16 * size_n) + g_offs,
                w_smem,
                (8, 128),
            )
            tl.debug_barrier()
            p = tl.load(smem_base + s_read).to(tl.uint32)
            if GROUPS_PER_SPLIT > 1:
                tl.debug_barrier()

            k_base = group * 128 + k_in_grp
            a0 = tl.load(a_ptr + k_base).to(tl.float32)
            a1 = tl.load(a_ptr + k_base + 1).to(tl.float32)
            a8 = tl.load(a_ptr + k_base + 8).to(tl.float32)
            a9 = tl.load(a_ptr + k_base + 9).to(tl.float32)

            if HAS_ZP:
                zero0 = _marlin_zero_point(
                    zp_ptr, group, col0, size_n, True
                ).to(tl.float32)[:, None]
                zero1 = _marlin_zero_point(
                    zp_ptr, group, col1, size_n, True
                ).to(tl.float32)[:, None]
            else:
                zero0 = 8.0
                zero1 = 8.0

            q0 = ((p >> s0) & 15).to(tl.float32) - zero0
            q1 = ((p >> (16 + s0)) & 15).to(tl.float32) - zero0
            q8 = ((p >> (kh + s0)) & 15).to(tl.float32) - zero0
            q9 = ((p >> (16 + kh + s0)) & 15).to(tl.float32) - zero0
            dot0 = tl.sum(
                a0[None, :] * q0
                + a1[None, :] * q1
                + a8[None, :] * q8
                + a9[None, :] * q9,
                1,
            )
            sc0 = tl.load(b_scales_ptr + group * size_n + scol0).to(tl.float32)
            acc0 += dot0 * sc0

            q0b = ((p >> s1) & 15).to(tl.float32) - zero1
            q1b = ((p >> (16 + s1)) & 15).to(tl.float32) - zero1
            q8b = ((p >> (kh + s1)) & 15).to(tl.float32) - zero1
            q9b = ((p >> (16 + kh + s1)) & 15).to(tl.float32) - zero1
            dot1 = tl.sum(
                a0[None, :] * q0b
                + a1[None, :] * q1b
                + a8[None, :] * q8b
                + a9[None, :] * q9b,
                1,
            )
            sc1 = tl.load(b_scales_ptr + group * size_n + scol1).to(tl.float32)
            acc1 += dot1 * sc1

        if SPLITS == 1:
            if HAS_BIAS:
                acc0 += tl.load(
                    bias_ptr + _marlin_bias_column(col0, NATIVE_LAYOUT)
                ).to(tl.float32)
                acc1 += tl.load(
                    bias_ptr + _marlin_bias_column(col1, NATIVE_LAYOUT)
                ).to(tl.float32)
            tl.store(c_ptr + col0, acc0.to(c_ptr.dtype.element_ty))
            tl.store(c_ptr + col1, acc1.to(c_ptr.dtype.element_ty))
        else:
            p_base0 = pid_n * (SPLITS * 64) + split * 64 + n_loc
            p_base1 = p_base0 + 8
            tl.store(partial_ptr + p_base0, acc0, cache_modifier=".cg")
            tl.store(partial_ptr + p_base1, acc1, cache_modifier=".cg")
            tl.debug_barrier()
            old = tl.atomic_add(lock_ptr + pid_n, 1, sem="acq_rel")
            if old == SPLITS - 1:
                tot0 = tl.zeros((32,), dtype=tl.float32)
                tot1 = tl.zeros((32,), dtype=tl.float32)
                for s in tl.static_range(SPLITS):
                    pb = pid_n * (SPLITS * 64) + s * 64 + n_loc
                    tot0 += tl.load(partial_ptr + pb, cache_modifier=".cg")
                    tot1 += tl.load(
                        partial_ptr + pb + 8, cache_modifier=".cg"
                    )
                if HAS_BIAS:
                    tot0 += tl.load(
                        bias_ptr + _marlin_bias_column(col0, NATIVE_LAYOUT)
                    ).to(tl.float32)
                    tot1 += tl.load(
                        bias_ptr + _marlin_bias_column(col1, NATIVE_LAYOUT)
                    ).to(tl.float32)
                tl.store(c_ptr + col0, tot0.to(c_ptr.dtype.element_ty))
                tl.store(c_ptr + col1, tot1.to(c_ptr.dtype.element_ty))
                tl.atomic_xchg(lock_ptr + pid_n, 0)


def _b_q_type_id(b_q_type) -> int:
    return b_q_type.id if hasattr(b_q_type, "id") else int(b_q_type)


def _store_launch_cache(key: tuple, value: tuple) -> None:
    with _LAUNCH_CACHE_LOCK:
        if len(_LAUNCH_CACHE) >= _LAUNCH_CACHE_LIMIT:
            _LAUNCH_CACHE.pop(next(iter(_LAUNCH_CACHE)))
        _LAUNCH_CACHE[key] = value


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
    quant_type = b_q_type.id if hasattr(b_q_type, "id") else int(b_q_type)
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

    assert a.is_cuda and a.ndim == 2 and a.stride(1) == 1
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

    fast_group = size_g == _GROUP_SIZE and not indexed_groups
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()

    if fast_group and not act_order and size_m == 1 and _HAS_TLE_SMEM:
        splits, groups_per_split, num_warps, num_stages = (
            _select_hygon_gemv_tle_policy(size_n, num_groups)
        )
        if splits > 1:
            num_n_tiles = size_n // 64
            partial_ptr, lock_ptr = _get_splitk_scratch(
                device, num_n_tiles * splits * 64, num_n_tiles
            )
        else:
            partial_ptr = c
            lock_ptr = b_q_weight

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
            a.data_ptr() % 16 == 0,
            b_q_weight.data_ptr() % 16 == 0,
            b_scales.data_ptr() % 16 == 0,
            bias_ptr.data_ptr() % 16 == 0,
            zp_ptr.data_ptr() % 16 == 0,
            partial_ptr.data_ptr() % 16 == 0,
            lock_ptr.data_ptr() % 16 == 0,
            c.data_ptr() % 16 == 0,
        )
        cached = _LAUNCH_CACHE.get(cache_key)
        if cached is not None:
            runner, tail = cached
            runner(
                a,
                b_q_weight,
                b_scales,
                bias_ptr,
                zp_ptr,
                partial_ptr,
                lock_ptr,
                c,
                *tail,
            )
            return c

        grid = (size_n // 64, splits, 1)
        tail = (
            size_n,
            size_k,
            native_layout,
            single_scale,
            has_zp,
            has_bias,
            splits,
            groups_per_split,
        )
        compiled = _marlin_gemm_group128_gemv_tle[grid](
            a,
            b_q_weight,
            b_scales,
            bias_ptr,
            zp_ptr,
            partial_ptr,
            lock_ptr,
            c,
            *tail,
            num_warps=num_warps,
            num_stages=num_stages,
        )
        _store_launch_cache(cache_key, (compiled[grid], tail))
        return c

    if fast_group and not act_order and size_m == 1 and size_k <= 2048:
        cache_key = (
            "gemv",
            dev_idx,
            dtype,
            size_n,
            size_k,
            native_layout,
            single_scale,
            has_zp,
            has_bias,
            a.data_ptr() % 16 == 0,
            b_q_weight.data_ptr() % 16 == 0,
            b_scales.data_ptr() % 16 == 0,
            bias_ptr.data_ptr() % 16 == 0,
            zp_ptr.data_ptr() % 16 == 0,
            c.data_ptr() % 16 == 0,
        )
        cached = _LAUNCH_CACHE.get(cache_key)
        if cached is not None:
            runner, tail = cached
            runner(a, b_q_weight, b_scales, bias_ptr, zp_ptr, c, *tail)
            return c

        block_n_pairs, num_warps, num_stages = _select_hygon_gemv_policy(size_n, size_k)
        block_groups = triton.next_power_of_2(num_groups)
        grid = (size_n // (2 * block_n_pairs), 1, 1)
        tail = (
            size_n,
            size_k,
            native_layout,
            single_scale,
            has_zp,
            has_bias,
            block_groups,
            block_n_pairs,
        )
        compiled = _marlin_gemm_group128_gemv[grid](
            a,
            b_q_weight,
            b_scales,
            bias_ptr,
            zp_ptr,
            c,
            *tail,
            num_warps=num_warps,
            num_stages=num_stages,
        )
        _store_launch_cache(cache_key, (compiled[grid], tail))
        return c

    if fast_group:
        splits, block_m, block_n, sub_k64, num_warps, num_stages = (
            _select_hygon_group128_policy(size_m, size_n, num_groups)
        )
        groups_per_split = triton.cdiv(num_groups, splits)
        if splits > 1:
            padded_m = triton.cdiv(size_m, _MAX_BLOCK_M) * _MAX_BLOCK_M
            partial_elems = splits * padded_m * size_n
            num_locks = triton.cdiv(size_m, _MIN_BLOCK_M) * (size_n // _MIN_BLOCK_N)
            partial_ptr, lock_ptr = _get_splitk_scratch(
                device, partial_elems, num_locks
            )
        else:
            partial_ptr = c
            lock_ptr = b_q_weight

        stride_am = a.stride(0)
        cache_key = (
            "grp128_tle" if _HAS_TLE_SMEM else "grp128",
            dev_idx,
            dtype,
            size_m,
            size_n,
            size_k,
            stride_am % 16 == 0,
            native_layout,
            single_scale,
            has_zp,
            act_order,
            has_bias,
            splits,
            a.data_ptr() % 16 == 0,
            b_q_weight.data_ptr() % 16 == 0,
            b_scales.data_ptr() % 16 == 0,
            bias_ptr.data_ptr() % 16 == 0,
            zp_ptr.data_ptr() % 16 == 0,
            perm_ptr.data_ptr() % 16 == 0,
            partial_ptr.data_ptr() % 16 == 0,
            lock_ptr.data_ptr() % 16 == 0,
            c.data_ptr() % 16 == 0,
        )
        cached = _LAUNCH_CACHE.get(cache_key)
        if cached is not None:
            runner, const_tail = cached
            runner(
                a,
                b_q_weight,
                b_scales,
                bias_ptr,
                zp_ptr,
                perm_ptr,
                partial_ptr,
                lock_ptr,
                c,
                size_m,
                size_n,
                size_k,
                stride_am,
                *const_tail,
            )
            return c

        grid = (size_n // block_n, triton.cdiv(size_m, block_m), splits)
        const_tail = (
            native_layout,
            single_scale,
            has_zp,
            act_order,
            has_bias,
            splits,
            groups_per_split,
            block_m,
            block_n,
            sub_k64,
        )
        kernel = (
            _marlin_gemm_group128_tle_kernel
            if _HAS_TLE_SMEM
            else _marlin_gemm_group128_kernel
        )
        compiled = kernel[grid](
            a,
            b_q_weight,
            b_scales,
            bias_ptr,
            zp_ptr,
            perm_ptr,
            partial_ptr,
            lock_ptr,
            c,
            size_m,
            size_n,
            size_k,
            stride_am,
            *const_tail,
            num_warps=num_warps,
            num_stages=num_stages,
        )
        _store_launch_cache(cache_key, (compiled[grid], const_tail))
        return c

    grid = (triton.cdiv(size_m, _M_TILE), size_n // _N_TILE)
    _marlin_gemm_w4a16_kernel[grid](
        a,
        b_q_weight,
        b_scales,
        bias_ptr,
        zp_ptr,
        g_idx_ptr,
        perm_ptr,
        c,
        size_m,
        size_n,
        size_k,
        size_g,
        num_groups,
        a.stride(0),
        NATIVE_LAYOUT=native_layout,
        SINGLE_SCALE=single_scale,
        HAS_ZP=has_zp,
        ACT_ORDER=act_order,
        INDEXED_GROUPS=indexed_groups,
        HAS_BIAS=has_bias,
        BLOCK_M=_M_TILE,
        BLOCK_N=_N_TILE,
        BLOCK_K=_K_TILE,
    )
    return c
