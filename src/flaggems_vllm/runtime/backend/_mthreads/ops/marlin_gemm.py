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

"""Moore Threads MTT S5000 optimized Marlin W4A16 GEMM for GPTQ INT4 and AWQ INT4.

The public entry point consumes vLLM 0.32 Marlin tensors for GPTQ and AWQ.
Weights have shape (K//16, N*2) and dtype int32. Each 128-word unit
contains one 16x64 (K, N) weight tile. Scales have shape (num_groups, N)
and follow the layout's group permutation.

MTT S5000 (MUSA arch 31, 60 SMs, Wave32, 192 KB SMEM/SM, 128K regs/SM)
optimizations:
1. TLE shared-memory staging (``tle.gpu.alloc`` / ``tle.gpu.local_ptr`` with
   ``scope=tle.gpu.smem, nv_mma_shared_layout=False``):
   - Dedicated ``M=1`` Split-K GEMV stages each 4 KB (8x128 int32) packed
     weight group in TLE SMEM for 100% stride-1 coalesced global loads and
     bank-friendly transposed reads, paired with IEEE-754 magic-number
     16-bit dequantization.
   - Split-K reduction and ``SPLITS == 1`` epilogue perform explicit 64-column
     Marlin un-permutation ``(n_mod8, n_div8) -> (n_div8, n_mod8)`` in TLE
     SMEM for coalesced output stores.
   - Automatically falls back to pure Triton when TLE is unavailable.
2. Pre-permute IEEE-754 magic-number 16-bit INT4 dequantization
   (``0x6400``/``1024`` for FP16, ``0x4300``/``128`` for BF16), eliminating
   ``int32 -> fp16/bf16`` conversions and halving 7D permute traffic.
3. Natural Marlin 64-column N order + ``SWAP_AB`` Tensor Core MMA
   (``tl.dot(W, A.T)``) with unmasked K-loop activation loads via safe row
   clamping (``rm_safe = tl.where(rm < size_m, rm, 0)``).
4. Two-stage coalesced FP32 Split-K over per-stream reusable scratch buffers
   with pre-bound compiled launcher caching (``compiled[grid]``).
"""

import threading
from typing import Optional

import torch
import triton
import triton.language as tl

from flaggems_vllm import runtime
from flaggems_vllm.runtime import torch_device_fn
from flaggems_vllm.utils import has_triton_tle, libentry, libtuner

if has_triton_tle(3, 6, 0):
    try:
        import triton.experimental.tle as _tle_pkg
        import triton.experimental.tle.language as tle

        try:
            _tle_prims = _tle_pkg.get_supported_primitives()
        except TypeError:
            _tle_prims = _tle_pkg.get_supported_primitives("mthreads")
        _HAS_TLE_SMEM = (
            hasattr(tle, "gpu")
            and "gpu.alloc" in _tle_prims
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
_LAUNCH_CACHE_LIMIT = 512

_W4A16_CONFIGS = [
    triton.Config({}, num_warps=4, num_stages=2),
    triton.Config({}, num_warps=8, num_stages=2),
]

# Per-(device_index, stream_ptr) reusable FP32 scratch buffer for Split-K.
_SPLITK_SCRATCH: dict[tuple[int, int], torch.Tensor] = {}
_LAUNCH_CACHE: dict[tuple, tuple] = {}
_LAUNCH_CACHE_LOCK = threading.Lock()


def _current_device_index(device: torch.device) -> int:
    if device.index is not None:
        return device.index
    return torch_device_fn.current_device()


def _current_stream_ptr(device: torch.device) -> int:
    stream = torch_device_fn.current_stream(device)
    if hasattr(stream, "musa_stream"):
        return stream.musa_stream
    return stream.cuda_stream


def _get_splitk_scratch(device: torch.device, partial_elems: int) -> torch.Tensor:
    dev_idx = _current_device_index(device)
    stream_ptr = _current_stream_ptr(device)
    key = (dev_idx, stream_ptr)
    buf = _SPLITK_SCRATCH.get(key)
    if buf is None or buf.numel() < partial_elems:
        buf = torch.empty(
            max(partial_elems, 2 * 1024 * 1024), dtype=torch.float32, device=device
        )
        _SPLITK_SCRATCH[key] = buf
    return buf


def _select_mthreads_gemv_tle_policy(
    size_n: int, num_groups: int
) -> tuple[int, int, int, int, int]:
    """Select (splits, groups_per_split, num_warps, rblock, rwarps) for TLE GEMV."""
    n_tiles = size_n // _N_TILE
    target = 16 if n_tiles <= 32 else 8
    split_target = min(target, num_groups)
    groups_per_split = triton.cdiv(num_groups, split_target)
    splits = triton.cdiv(num_groups, groups_per_split)
    # 4 Wave32 warps = 128 threads, matching the 128 packed int32 words per tile.
    rblock = min(128, max(64, triton.next_power_of_2(size_n)))
    return splits, groups_per_split, 4, rblock, 2


def _select_mthreads_group128_policy(
    size_m: int, size_n: int, num_groups: int
) -> tuple[int, int, int, int, int, int, int]:
    """Select (splits, block_m, sub_k, num_warps, num_stages, rblock, rwarps)."""
    if size_m <= 32:
        block_m = 16
        num_warps = 4
        out_tiles = triton.cdiv(size_m, block_m) * (size_n // _N_TILE)
        if out_tiles >= 128:
            target = 2
        elif out_tiles >= 64:
            target = 4
        else:
            target = 16
        sub_k = (
            64
            if (
                num_groups >= 16
                and size_n >= 1024
                or (num_groups >= 8 and size_n >= 2048)
            )
            else 128
        )
    else:
        block_m = 64
        num_warps = 8
        sub_k = 128
        out_tiles = triton.cdiv(size_m, block_m) * (size_n // _N_TILE)
        if out_tiles >= 256:
            target = 1
        elif out_tiles >= 128:
            target = 2
        elif out_tiles >= 64:
            target = 4
        elif out_tiles >= 32:
            target = 8 if num_groups >= 16 else 4
        else:
            target = 8

    split_target = min(target, num_groups)
    groups_per_split = triton.cdiv(num_groups, split_target)
    splits = triton.cdiv(num_groups, groups_per_split)

    total_elems = size_m * size_n
    if total_elems <= 4096:
        rblock, rwarps = 128, 2
    elif total_elems <= 32768:
        rblock, rwarps = 512, 4
    else:
        rblock, rwarps = 1024, 4
    rblock = min(rblock, max(64, triton.next_power_of_2(total_elems)))
    return splits, block_m, sub_k, num_warps, 1, rblock, rwarps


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
    SUB_K: tl.constexpr,
    EVEN_M: tl.constexpr,
):
    """MTT S5000 group-128 W4A16 GEMM with 16-bit magic dequant and SWAP_AB.

    Computes columns in Marlin's natural 64-column order ``(n_mod8, n_div8)``
    so scales and AWQ zero points are read contiguously. When ``SPLITS == 1``,
    un-permutes 64-column chunks and stores directly to ``c_ptr``; otherwise
    stores coalesced FP32 partials to ``partial_ptr`` for reduction.
    """
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    split = tl.program_id(2)

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * 64 + tl.arange(0, 64)

    ELEM_TY: tl.constexpr = a_ptr.dtype.element_ty
    IS_BF16: tl.constexpr = ELEM_TY == tl.bfloat16
    MAGIC16: tl.constexpr = 0x4300 if IS_BF16 else 0x6400
    MAGIC_BASE: tl.constexpr = 128.0 if IS_BF16 else 1024.0
    MAGIC_BIAS: tl.constexpr = 136.0 if IS_BF16 else 1032.0

    # Natural 64-col order matches Marlin's multi-group scale & AWQ ZP layout.
    if SINGLE_SCALE:
        loc = rn % 64
        logical_rn = (rn // 64) * 64 + (loc % 8) * 8 + (loc // 8)
        scale_cols = _marlin_scale_column(logical_rn, True)
    else:
        scale_cols = rn

    if HAS_ZP:
        zp_slot = rn % 8
        zp_shift = 4 * (zp_slot // 2 + 4 * (zp_slot % 2))

    words = tl.arange(0, 128)
    nibble_shift = tl.arange(0, 8) * 4
    K_TILES: tl.constexpr = SUB_K // 16
    N_SUBS: tl.constexpr = 128 // SUB_K
    k_tile = tl.arange(0, K_TILES)
    weight_offsets = k_tile[:, None] * (2 * size_n) + pid_n * 128 + words[None, :]
    kk = tl.arange(0, SUB_K)

    if EVEN_M:
        a_rows = rm[:, None] * stride_am
    else:
        rm_safe = tl.where(rm < size_m, rm, 0)
        a_rows = rm_safe[:, None] * stride_am

    acc = tl.zeros((64, BLOCK_M), dtype=tl.float32)
    group_start = split * GROUPS_PER_SPLIT
    group_end = tl.minimum(group_start + GROUPS_PER_SPLIT, size_k // 128)

    for group in range(group_start, group_end):
        if HAS_ZP:
            packed_zp = tl.load(zp_ptr + group * (size_n // 8) + rn // 8)
            zero_bias = MAGIC_BASE + ((packed_zp.to(tl.uint32) >> zp_shift) & 15).to(
                ELEM_TY
            )
        if N_SUBS == 1:
            packed = tl.load(b_q_ptr + group * (16 * size_n) + weight_offsets).to(
                tl.uint32
            )
            nibbles = (
                (((packed[:, :, None] >> nibble_shift[None, None, :]) & 15) | MAGIC16)
                .to(tl.uint16)
                .to(ELEM_TY, bitcast=True)
            )
            if not HAS_ZP:
                nibbles = nibbles - MAGIC_BIAS
            nibbles = nibbles.reshape(8, 8, 4, 4, 2, 2, 2)
            if NATIVE_LAYOUT:
                w_mat = nibbles.permute(1, 3, 5, 0, 6, 2, 4).reshape(64, 128)
            else:
                w_mat = nibbles.permute(1, 3, 6, 0, 5, 2, 4).reshape(64, 128)
            if HAS_ZP:
                w_mat = w_mat - zero_bias[:, None]
            k = group * 128 + kk
            if ACT_ORDER:
                k = tl.load(perm_ptr + k)
            a = tl.load(a_ptr + a_rows + k[None, :])
            dot = tl.dot(w_mat, tl.trans(a))
        else:
            dot = tl.zeros((64, BLOCK_M), dtype=tl.float32)
            for sub in tl.static_range(N_SUBS):
                packed = tl.load(
                    b_q_ptr
                    + (group * 8 + sub * K_TILES) * (2 * size_n)
                    + weight_offsets
                ).to(tl.uint32)
                nibbles = (
                    (
                        ((packed[:, :, None] >> nibble_shift[None, None, :]) & 15)
                        | MAGIC16
                    )
                    .to(tl.uint16)
                    .to(ELEM_TY, bitcast=True)
                )
                if not HAS_ZP:
                    nibbles = nibbles - MAGIC_BIAS
                nibbles = nibbles.reshape(K_TILES, 8, 4, 4, 2, 2, 2)
                if NATIVE_LAYOUT:
                    w_mat = nibbles.permute(1, 3, 5, 0, 6, 2, 4).reshape(64, SUB_K)
                else:
                    w_mat = nibbles.permute(1, 3, 6, 0, 5, 2, 4).reshape(64, SUB_K)
                if HAS_ZP:
                    w_mat = w_mat - zero_bias[:, None]
                k = group * 128 + sub * SUB_K + kk
                if ACT_ORDER:
                    k = tl.load(perm_ptr + k)
                a = tl.load(a_ptr + a_rows + k[None, :])
                dot = tl.dot(w_mat, tl.trans(a), dot)
        scale = tl.load(b_scales_ptr + group * size_n + scale_cols).to(tl.float32)
        acc += dot * scale[:, None]

    acc_t = tl.trans(acc)
    if SPLITS == 1:
        # Un-permute 64-column natural Marlin order to logical columns.
        out = acc_t.reshape(BLOCK_M, 8, 8).permute(0, 2, 1).reshape(BLOCK_M, 64)
        if HAS_BIAS:
            bias = tl.load(bias_ptr + _marlin_bias_column(rn, NATIVE_LAYOUT)).to(
                tl.float32
            )
            out += bias[None, :]
        out_offsets = rm[:, None] * size_n + rn[None, :]
        if EVEN_M:
            tl.store(c_ptr + out_offsets, out.to(ELEM_TY))
        else:
            tl.store(c_ptr + out_offsets, out.to(ELEM_TY), mask=rm[:, None] < size_m)
    else:
        p_offsets = split * (size_m * size_n) + rm[:, None] * size_n + rn[None, :]
        if EVEN_M:
            tl.store(partial_ptr + p_offsets, acc_t)
        else:
            tl.store(partial_ptr + p_offsets, acc_t, mask=rm[:, None] < size_m)


if _HAS_TLE_SMEM:

    @triton.jit
    def _marlin_gemm_group128_gemv_tle(
        a_ptr,
        b_q_ptr,
        b_scales_ptr,
        bias_ptr,
        zp_ptr,
        partial_ptr,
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
        """M=1 Split-K GEMV using TLE SMEM staging and Magic16 dequantization."""
        pid_n = tl.program_id(0)
        split = tl.program_id(1)
        group_start = split * GROUPS_PER_SPLIT
        group_end = tl.minimum(group_start + GROUPS_PER_SPLIT, size_k // 128)

        ELEM_TY: tl.constexpr = a_ptr.dtype.element_ty
        IS_BF16: tl.constexpr = ELEM_TY == tl.bfloat16
        MAGIC32: tl.constexpr = 0x43004300 if IS_BF16 else 0x64006400
        MAGIC_BASE: tl.constexpr = 128.0 if IS_BF16 else 1024.0
        MAGIC_BIAS: tl.constexpr = 136.0 if IS_BF16 else 1032.0
        KH_SHIFT: tl.constexpr = 4 if NATIVE_LAYOUT else 8
        N1_SHIFT: tl.constexpr = 8 if NATIVE_LAYOUT else 4

        # Stage one 128x64 packed weight group (8x128 int32 = 4 KB) in TLE SMEM.
        w_smem = tle.gpu.alloc(
            (1024,),
            tl.int32,
            scope=tle.gpu.smem,
            nv_mma_shared_layout=False,
        )
        smem_base = tle.gpu.local_ptr(w_smem, (0,))

        k_tile = tl.arange(0, 8)
        w128 = tl.arange(0, 128)
        g_offs = k_tile[:, None] * (2 * size_n) + pid_n * 128 + w128[None, :]
        s_store = k_tile[:, None] * 128 + w128[None, :]

        pair = tl.arange(0, 32)
        n_mod8 = pair // 4
        n_div16 = pair % 4
        kw = tl.arange(0, 32)
        s_read = (
            (kw // 4)[None, :] * 128
            + (16 * n_mod8 + n_div16)[:, None]
            + (4 * (kw % 4))[None, :]
        )
        k_in_grp = (kw // 4) * 16 + (kw % 4) * 2

        col0 = pid_n * 64 + n_div16 * 16 + n_mod8
        col1 = col0 + 8
        nat0 = pid_n * 64 + pair * 2
        nat1 = nat0 + 1
        if SINGLE_SCALE:
            scol0 = _marlin_scale_column(col0, True)
            scol1 = _marlin_scale_column(col1, True)
        else:
            scol0 = nat0
            scol1 = nat1

        if HAS_ZP:
            slot0 = nat0 % 8
            slot1 = nat1 % 8
            zshift0 = 4 * (slot0 // 2 + 4 * (slot0 % 2))
            zshift1 = 4 * (slot1 // 2 + 4 * (slot1 % 2))

        acc0 = tl.zeros((32,), dtype=tl.float32)
        acc1 = tl.zeros((32,), dtype=tl.float32)

        for group in range(group_start, group_end):
            packed_g = tl.load(b_q_ptr + group * (16 * size_n) + g_offs)
            tl.store(smem_base + s_store, packed_g)
            tl.debug_barrier()
            p = tl.load(smem_base + s_read).to(tl.uint32)

            k_base = group * 128 + k_in_grp
            a0 = tl.load(a_ptr + k_base).to(tl.float32)[None, :]
            a1 = tl.load(a_ptr + k_base + 1).to(tl.float32)[None, :]
            a8 = tl.load(a_ptr + k_base + 8).to(tl.float32)[None, :]
            a9 = tl.load(a_ptr + k_base + 9).to(tl.float32)[None, :]

            if HAS_ZP:
                zp0_raw = tl.load(zp_ptr + group * (size_n // 8) + nat0 // 8)
                zp1_raw = tl.load(zp_ptr + group * (size_n // 8) + nat1 // 8)
                bias0 = (
                    MAGIC_BASE + ((zp0_raw.to(tl.uint32) >> zshift0) & 15).to(ELEM_TY)
                )[:, None]
                bias1 = (
                    MAGIC_BASE + ((zp1_raw.to(tl.uint32) >> zshift1) & 15).to(ELEM_TY)
                )[:, None]
            else:
                bias0 = MAGIC_BIAS
                bias1 = MAGIC_BIAS

            p0 = (p & 0x000F000F) | MAGIC32
            p2 = ((p >> KH_SHIFT) & 0x000F000F) | MAGIC32
            q0 = (p0.to(tl.uint16).to(ELEM_TY, bitcast=True) - bias0).to(tl.float32)
            q1 = ((p0 >> 16).to(tl.uint16).to(ELEM_TY, bitcast=True) - bias0).to(
                tl.float32
            )
            q8 = (p2.to(tl.uint16).to(ELEM_TY, bitcast=True) - bias0).to(tl.float32)
            q9 = ((p2 >> 16).to(tl.uint16).to(ELEM_TY, bitcast=True) - bias0).to(
                tl.float32
            )
            dot0 = tl.sum(a0 * q0 + a1 * q1 + a8 * q8 + a9 * q9, 1)
            acc0 += dot0 * tl.load(b_scales_ptr + group * size_n + scol0).to(tl.float32)

            p1 = ((p >> N1_SHIFT) & 0x000F000F) | MAGIC32
            p3 = ((p >> 12) & 0x000F000F) | MAGIC32
            q0b = (p1.to(tl.uint16).to(ELEM_TY, bitcast=True) - bias1).to(tl.float32)
            q1b = ((p1 >> 16).to(tl.uint16).to(ELEM_TY, bitcast=True) - bias1).to(
                tl.float32
            )
            q8b = (p3.to(tl.uint16).to(ELEM_TY, bitcast=True) - bias1).to(tl.float32)
            q9b = ((p3 >> 16).to(tl.uint16).to(ELEM_TY, bitcast=True) - bias1).to(
                tl.float32
            )
            dot1 = tl.sum(a0 * q0b + a1 * q1b + a8 * q8b + a9 * q9b, 1)
            acc1 += dot1 * tl.load(b_scales_ptr + group * size_n + scol1).to(tl.float32)
            if GROUPS_PER_SPLIT > 1:
                tl.debug_barrier()

        if SPLITS == 1:
            if HAS_BIAS:
                acc0 += tl.load(bias_ptr + _marlin_bias_column(col0, NATIVE_LAYOUT)).to(
                    tl.float32
                )
                acc1 += tl.load(bias_ptr + _marlin_bias_column(col1, NATIVE_LAYOUT)).to(
                    tl.float32
                )
            tl.store(c_ptr + col0, acc0.to(ELEM_TY))
            tl.store(c_ptr + col1, acc1.to(ELEM_TY))
        else:
            acc64 = tl.join(acc0, acc1).reshape(64)
            rn = pid_n * 64 + tl.arange(0, 64)
            tl.store(partial_ptr + split * size_n + rn, acc64)

    @triton.jit(do_not_specialize=["total_elems"])
    def _marlin_gemm_reduce_splits_tle_kernel(
        partial_ptr,
        bias_ptr,
        c_ptr,
        total_elems,
        size_n: tl.constexpr,
        NATIVE_LAYOUT: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        SPLITS: tl.constexpr,
        BLOCK: tl.constexpr,
        EVEN_ELEMS: tl.constexpr,
    ):
        """Reduce FP32 partials and un-permute 64-col tiles via TLE SMEM."""
        pid = tl.program_id(0)
        idx = tl.arange(0, BLOCK)
        offs = pid * BLOCK + idx
        if EVEN_ELEMS:
            acc = tl.load(partial_ptr + offs)
            for s in tl.static_range(1, SPLITS):
                acc += tl.load(partial_ptr + s * total_elems + offs)
        else:
            mask = offs < total_elems
            acc = tl.load(partial_ptr + offs, mask=mask, other=0.0)
            for s in tl.static_range(1, SPLITS):
                acc += tl.load(
                    partial_ptr + s * total_elems + offs, mask=mask, other=0.0
                )

        # Explicit TLE SMEM 64-column un-permutation:
        # natural (tile*64 + n_mod8*8 + n_div8) -> logical (tile*64 + n_div8*8 + n_mod8)
        tile = idx // 64
        loc = idx % 64
        unperm_idx = tile * 64 + (loc % 8) * 8 + (loc // 8)
        if HAS_BIAS:
            smem = tle.gpu.alloc(
                (BLOCK,),
                tl.float32,
                scope=tle.gpu.smem,
                nv_mma_shared_layout=False,
            )
            base = tle.gpu.local_ptr(smem, (0,))
            tl.store(base + unperm_idx, acc)
            tl.debug_barrier()
            out_f32 = tl.load(base + idx)
            bias_col = _marlin_bias_column(offs % size_n, NATIVE_LAYOUT)
            if EVEN_ELEMS:
                out_f32 += tl.load(bias_ptr + bias_col).to(tl.float32)
                tl.store(c_ptr + offs, out_f32.to(c_ptr.dtype.element_ty))
            else:
                out_f32 += tl.load(bias_ptr + bias_col, mask=mask, other=0.0).to(
                    tl.float32
                )
                tl.store(c_ptr + offs, out_f32.to(c_ptr.dtype.element_ty), mask=mask)
        else:
            smem = tle.gpu.alloc(
                (BLOCK,),
                c_ptr.dtype.element_ty,
                scope=tle.gpu.smem,
                nv_mma_shared_layout=False,
            )
            base = tle.gpu.local_ptr(smem, (0,))
            tl.store(base + unperm_idx, acc.to(c_ptr.dtype.element_ty))
            tl.debug_barrier()
            out = tl.load(base + idx)
            if EVEN_ELEMS:
                tl.store(c_ptr + offs, out)
            else:
                tl.store(c_ptr + offs, out, mask=mask)


@triton.jit(do_not_specialize=["total_elems"])
def _marlin_gemm_reduce_splits_kernel(
    partial_ptr,
    bias_ptr,
    c_ptr,
    total_elems,
    size_n: tl.constexpr,
    NATIVE_LAYOUT: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    SPLITS: tl.constexpr,
    BLOCK: tl.constexpr,
    EVEN_ELEMS: tl.constexpr,
):
    """Pure-Triton fallback reduction when TLE SMEM is unavailable."""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    if EVEN_ELEMS:
        acc = tl.load(partial_ptr + offs)
        for s in tl.static_range(1, SPLITS):
            acc += tl.load(partial_ptr + s * total_elems + offs)
        acc = acc.reshape(BLOCK // 64, 8, 8).permute(0, 2, 1).reshape(BLOCK)
        if HAS_BIAS:
            bias_col = _marlin_bias_column(offs % size_n, NATIVE_LAYOUT)
            acc += tl.load(bias_ptr + bias_col).to(tl.float32)
        tl.store(c_ptr + offs, acc.to(c_ptr.dtype.element_ty))
    else:
        mask = offs < total_elems
        acc = tl.load(partial_ptr + offs, mask=mask, other=0.0)
        for s in tl.static_range(1, SPLITS):
            acc += tl.load(partial_ptr + s * total_elems + offs, mask=mask, other=0.0)
        acc = acc.reshape(BLOCK // 64, 8, 8).permute(0, 2, 1).reshape(BLOCK)
        if HAS_BIAS:
            bias_col = _marlin_bias_column(offs % size_n, NATIVE_LAYOUT)
            acc += tl.load(bias_ptr + bias_col, mask=mask, other=0.0).to(tl.float32)
        tl.store(c_ptr + offs, acc.to(c_ptr.dtype.element_ty), mask=mask)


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

    assert (device.type == "musa" or a.is_cuda) and a.ndim == 2 and a.stride(1) == 1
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
    dev_idx = _current_device_index(device)
    use_tle = _HAS_TLE_SMEM
    reduce_kernel = (
        _marlin_gemm_reduce_splits_tle_kernel
        if use_tle
        else _marlin_gemm_reduce_splits_kernel
    )

    with torch_device_fn.device(device):
        if (
            use_tle
            and fast_group
            and not act_order
            and size_m == 1
            and size_k <= 4096
        ):
            splits, groups_per_split, num_warps, rblock, rwarps = (
                _select_mthreads_gemv_tle_policy(size_n, num_groups)
            )
            if splits > 1:
                partial_ptr = _get_splitk_scratch(device, splits * size_n)
            else:
                partial_ptr = c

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
                c.data_ptr() % 16 == 0,
            )
            cached = _LAUNCH_CACHE.get(cache_key)
            if cached is not None:
                runner, tail, reduce_runner, reduce_tail = cached
                runner(
                    a,
                    b_q_weight,
                    b_scales,
                    bias_ptr,
                    zp_ptr,
                    partial_ptr,
                    c,
                    *tail,
                )
                if reduce_runner is not None:
                    reduce_runner(partial_ptr, bias_ptr, c, size_n, *reduce_tail)
                return c

            grid = (size_n // _N_TILE, splits, 1)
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
                c,
                *tail,
                num_warps=num_warps,
                num_stages=1,
            )
            runner = compiled[grid]
            reduce_runner = None
            reduce_tail = ()
            if splits > 1:
                even_elems = size_n % rblock == 0
                rgrid = (triton.cdiv(size_n, rblock), 1, 1)
                reduce_tail = (
                    size_n,
                    native_layout,
                    has_bias,
                    splits,
                    rblock,
                    even_elems,
                )
                rcompiled = reduce_kernel[rgrid](
                    partial_ptr,
                    bias_ptr,
                    c,
                    size_n,
                    *reduce_tail,
                    num_warps=rwarps,
                    num_stages=1,
                )
                reduce_runner = rcompiled[rgrid]

            _store_launch_cache(
                cache_key, (runner, tail, reduce_runner, reduce_tail)
            )
            return c

        if fast_group:
            splits, block_m, sub_k, num_warps, num_stages, rblock, rwarps = (
                _select_mthreads_group128_policy(size_m, size_n, num_groups)
            )
            groups_per_split = triton.cdiv(num_groups, splits)
            total_elems = size_m * size_n
            if splits > 1:
                partial_ptr = _get_splitk_scratch(device, splits * total_elems)
            else:
                partial_ptr = c

            stride_am = a.stride(0)
            cache_key = (
                "grp128_tle" if use_tle else "grp128",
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
                c.data_ptr() % 16 == 0,
            )
            cached = _LAUNCH_CACHE.get(cache_key)
            if cached is not None:
                runner, const_tail, reduce_runner, reduce_tail = cached
                runner(
                    a,
                    b_q_weight,
                    b_scales,
                    bias_ptr,
                    zp_ptr,
                    perm_ptr,
                    partial_ptr,
                    c,
                    size_m,
                    size_n,
                    size_k,
                    stride_am,
                    *const_tail,
                )
                if reduce_runner is not None:
                    reduce_runner(
                        partial_ptr, bias_ptr, c, total_elems, *reduce_tail
                    )
                return c

            even_m = size_m % block_m == 0
            grid = (size_n // _N_TILE, triton.cdiv(size_m, block_m), splits)
            const_tail = (
                native_layout,
                single_scale,
                has_zp,
                act_order,
                has_bias,
                splits,
                groups_per_split,
                block_m,
                sub_k,
                even_m,
            )
            compiled = _marlin_gemm_group128_kernel[grid](
                a,
                b_q_weight,
                b_scales,
                bias_ptr,
                zp_ptr,
                perm_ptr,
                partial_ptr,
                c,
                size_m,
                size_n,
                size_k,
                stride_am,
                *const_tail,
                num_warps=num_warps,
                num_stages=num_stages,
            )
            runner = compiled[grid]
            reduce_runner = None
            reduce_tail = ()
            if splits > 1:
                even_elems = total_elems % rblock == 0
                rgrid = (triton.cdiv(total_elems, rblock), 1, 1)
                reduce_tail = (
                    size_n,
                    native_layout,
                    has_bias,
                    splits,
                    rblock,
                    even_elems,
                )
                rcompiled = reduce_kernel[rgrid](
                    partial_ptr,
                    bias_ptr,
                    c,
                    total_elems,
                    *reduce_tail,
                    num_warps=rwarps,
                    num_stages=1,
                )
                reduce_runner = rcompiled[rgrid]

            _store_launch_cache(
                cache_key, (runner, const_tail, reduce_runner, reduce_tail)
            )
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
