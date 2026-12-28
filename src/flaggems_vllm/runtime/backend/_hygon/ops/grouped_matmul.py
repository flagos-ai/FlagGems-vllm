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

"""Hygon v0/v1/v2 optimized Grouped MatMul, selected by GET_FLAGGEMS_VERSION.

v0 (default on Hygon) is plain Triton. Wide contiguous FP16/BF16 shapes on
gfx936 take a hand-written MFMA kernel embedded through
``tl.inline_asm_elementwise`` that stages 256x256 tiles straight into LDS; all
other shapes and transposed weights take a persistent tiled Triton kernel with
scoped block ping-pong scheduling. v1 adds FlagTree TLE (``cumsum`` /
``extract_tile`` for group metadata and ``gpu.alloc`` / ``gpu.local_ptr`` for
direct LDS). v2 is reserved and raises NotImplementedError.
"""

from __future__ import annotations

import collections
import contextlib
import functools
import inspect
import logging
import os
import threading
from typing import Optional

import torch
import triton
import triton.language as tl
from triton.runtime import driver

logger = logging.getLogger(__name__)

_PINGPONG_LOCK = threading.Lock()
_MAX_DIRECT_HANDLES = 256


class _DirectLaunchUnavailable(Exception):
    """Raised when FlagTree's direct launcher ABI does not match expectations."""


@contextlib.contextmanager
def _scoped_block_pingpong():
    """Enable FlagTree's block ping-pong schedule only while compiling/launching this op."""
    hcu_knobs = getattr(getattr(triton, "knobs", None), "hcu", None)
    if hcu_knobs is not None and hasattr(hcu_knobs, "scope"):
        if hcu_knobs.use_block_pingpong is not None:
            yield
            return
        with _PINGPONG_LOCK:
            with hcu_knobs.scope():
                hcu_knobs.use_block_pingpong = True
                yield
        return
    with _PINGPONG_LOCK:
        if os.environ.get("TRITON_HIP_USE_BLOCK_PINGPONG") is not None:
            yield
            return
        os.environ["TRITON_HIP_USE_BLOCK_PINGPONG"] = "1"
        try:
            yield
        finally:
            os.environ.pop("TRITON_HIP_USE_BLOCK_PINGPONG", None)


def _grouped_matmul_version(default: str = "v0") -> str:
    """Read GET_FLAGGEMS_VERSION; runs before examining tensor inputs."""
    version = os.environ.get("GET_FLAGGEMS_VERSION", default)
    if version == "v2":
        raise NotImplementedError("Grouped MatMul v2 is reserved")
    if version not in ("v0", "v1"):
        raise ValueError("GET_FLAGGEMS_VERSION must be v0, v1 or v2")
    return version


def _version_primitives(version: str):
    """Return TLE ``(cumsum, extract_tile)`` for v1 or ``(None, None)`` for v0."""
    if version == "v0":
        return None, None
    try:
        from triton.experimental.tle.language import cumsum, extract_tile
    except ImportError as error:
        raise RuntimeError("grouped_matmul v1 requires FlagTree TLE") from error
    return cumsum, extract_tile


def _storage_byte_range(tensor: torch.Tensor) -> tuple[int, int]:
    """Return half-open ``[start, end)`` device byte span accessed by ``tensor``."""
    if tensor.numel() == 0:
        return (0, 0)
    start = tensor.data_ptr()
    max_offset = sum(
        (size - 1) * stride for size, stride in zip(tensor.shape, tensor.stride())
    )
    return (start, start + (max_offset + 1) * tensor.element_size())


def _tensors_overlap(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a.device != b.device or a.numel() == 0 or b.numel() == 0:
        return False
    a_start, a_end = _storage_byte_range(a)
    b_start, b_end = _storage_byte_range(b)
    return a_start < b_end and b_start < a_end


def _validate_grouped_matmul_inputs(
    x,
    weight,
    group_list,
    group_list_type,
    trans_weight: bool = False,
    out=None,
    *,
    default_version: str = "v0",
):
    """Validate Grouped MatMul arguments and allocate ``out`` when None."""
    version = _grouped_matmul_version(default_version)
    if not isinstance(trans_weight, bool):
        raise TypeError("trans_weight must be a bool")
    if not all(isinstance(t, torch.Tensor) for t in (x, weight, group_list)):
        raise TypeError("x, weight and group_list must be tensors")
    if x.ndim != 2 or weight.ndim != 3 or group_list.ndim != 1:
        expected_w = "Weight[G,N,K]" if trans_weight else "Weight[G,K,N]"
        raise ValueError(f"expected X[M,K], {expected_w}, group_list[G]")
    if weight.device != x.device or group_list.device != x.device:
        raise ValueError("all inputs must be on the same device")
    if x.device.type == "cpu":
        raise NotImplementedError("grouped_matmul needs an accelerator device")
    if x.dtype not in (torch.float16, torch.bfloat16) or weight.dtype != x.dtype:
        raise TypeError("X and Weight must have the same FP16/BF16 dtype")
    if group_list.dtype not in (torch.int32, torch.int64):
        raise TypeError("group_list must be int32 or int64")
    if not all(t.is_contiguous() for t in (x, weight, group_list)):
        raise ValueError("all inputs must be contiguous")
    if group_list_type not in (0, 1):
        raise ValueError("group_list_type must be 0 or 1")
    m, k = x.shape
    if trans_weight:
        groups, n, weight_k = weight.shape
    else:
        groups, weight_k, n = weight.shape
    if weight_k != k or group_list.numel() != groups or (groups == 0 and m != 0):
        raise ValueError("incompatible K, group count or empty-group dimensions")
    if out is None:
        out = torch.empty((m, n), device=x.device, dtype=x.dtype)
    elif (
        not isinstance(out, torch.Tensor)
        or out.shape != (m, n)
        or out.dtype != x.dtype
        or out.device != x.device
        or not out.is_contiguous()
    ):
        raise ValueError("out must be contiguous [M,N], matching input dtype/device")
    else:
        for operand in (x, weight, group_list):
            if _tensors_overlap(out, operand):
                raise ValueError(
                    "out must not share overlapping storage with x, weight, or group_list"
                )
    return version, m, k, n, groups, out


@triton.jit
def _grouped_matmul_tuned_kernel(
    X,
    W,
    Y,
    GroupList,
    M_DIM,
    N_DIM,
    K_DIM,
    stride_wg,
    stride_wk,
    stride_wn,
    GROUPS: tl.constexpr,
    GROUP_LIST_TYPE: tl.constexpr,
    B_COL_MAJOR: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    ORDER_N_MAJOR: tl.constexpr,
    EVEN_K: tl.constexpr,
    EVEN_N: tl.constexpr,
    MTILES: tl.constexpr,
    M_FITS_I32: tl.constexpr,
    TLE_CUMSUM: tl.constexpr = None,
    TLE_EXTRACT: tl.constexpr = None,
):
    task = tl.program_id(0).to(tl.int64)
    workers = tl.num_programs(0)
    first_task = tl.full((), 0, tl.int64)
    prev_end = tl.full((), 0, tl.int64)
    m_i64 = first_task + M_DIM
    n_i64 = first_task + N_DIM
    k_i64 = first_task + K_DIM
    m_step: tl.constexpr = BLOCK_M * MTILES
    if TLE_EXTRACT is not None:
        group_ids = tl.arange(0, triton.next_power_of_2(GROUPS))
        group_values = tl.load(
            GroupList + group_ids.to(tl.int64),
            group_ids < GROUPS,
            other=0,
        ).to(tl.int64)
        if GROUP_LIST_TYPE == 1:
            exclusive, _ = TLE_CUMSUM(group_values, axis=0)
            group_ends = exclusive + group_values
        else:
            group_ends = group_values

    for group in range(GROUPS):
        if TLE_EXTRACT is not None:
            raw_val = tl.sum(TLE_EXTRACT(group_ends, group, (1,)), 0)
        else:
            raw_val = tl.load(GroupList + group.to(tl.int64)).to(tl.int64)
        if GROUP_LIST_TYPE == 1 and TLE_EXTRACT is None:
            end = tl.minimum(prev_end + tl.maximum(raw_val, 0), m_i64)
        else:
            end = tl.minimum(tl.maximum(raw_val, prev_end), m_i64)
        start = prev_end
        prev_end = end
        rows_len = end - start
        a_base = X + start * k_i64
        b_base = W + group.to(tl.int64) * stride_wg
        c_base = Y + start * n_i64

        m_tiles = tl.cdiv(rows_len, m_step)
        n_tiles = tl.cdiv(n_i64, BLOCK_N)
        end_task = first_task + m_tiles * n_tiles
        while task < end_task:
            local_task = task - first_task
            if ORDER_N_MAJOR:
                tile_n = local_task // m_tiles
                tile_m = local_task % m_tiles
            else:
                tile_m = local_task // n_tiles
                tile_n = local_task % n_tiles

            if M_FITS_I32:
                base = (tile_m * m_step).to(tl.int32)
                row_end = rows_len.to(tl.int32)
                col_end = n_i64.to(tl.int32)
                k_end = k_i64.to(tl.int32)
                cols = (tile_n * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int32)
                reduction = tl.arange(0, BLOCK_K)
                sa_m = k_end
                sc_m = col_end
            else:
                base = tile_m * m_step
                row_end = rows_len
                col_end = n_i64
                k_end = k_i64
                cols = (tile_n * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
                reduction = tl.arange(0, BLOCK_K).to(tl.int64)
                sa_m = k_i64
                sc_m = n_i64

            rows = base + tl.arange(0, BLOCK_M)
            row_mask = rows < row_end
            col_mask = cols < col_end
            acc = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
            if MTILES == 2:
                rows2 = rows + BLOCK_M
                row_mask2 = rows2 < row_end
                acc2 = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)

            k_tiles = tl.cdiv(k_i64, BLOCK_K)
            for part in range(k_tiles):
                ks = part * BLOCK_K + reduction
                km = ks < k_end
                if B_COL_MAJOR:
                    b_ptrs = (
                        b_base + cols[:, None] * stride_wn + ks[None, :] * stride_wk
                    )
                    if EVEN_K:
                        b_tile = (
                            tl.load(b_ptrs)
                            if EVEN_N
                            else tl.load(b_ptrs, mask=col_mask[:, None], other=0)
                        )
                    else:
                        b_mask = (
                            km[None, :] if EVEN_N else col_mask[:, None] & km[None, :]
                        )
                        b_tile = tl.load(b_ptrs, mask=b_mask, other=0)
                    b = tl.trans(b_tile)
                else:
                    b_ptrs = (
                        b_base + ks[:, None] * stride_wk + cols[None, :] * stride_wn
                    )
                    if EVEN_K:
                        b = (
                            tl.load(b_ptrs)
                            if EVEN_N
                            else tl.load(b_ptrs, mask=col_mask[None, :], other=0)
                        )
                    else:
                        b_mask = (
                            km[:, None] if EVEN_N else km[:, None] & col_mask[None, :]
                        )
                        b = tl.load(b_ptrs, mask=b_mask, other=0)

                a_mask = (
                    row_mask[:, None] if EVEN_K else row_mask[:, None] & km[None, :]
                )
                a = tl.load(
                    a_base + rows[:, None] * sa_m + ks[None, :],
                    mask=a_mask,
                    other=0,
                )
                acc = tl.dot(a, b, acc)
                if MTILES == 2:
                    a_mask2 = (
                        row_mask2[:, None]
                        if EVEN_K
                        else row_mask2[:, None] & km[None, :]
                    )
                    a2 = tl.load(
                        a_base + rows2[:, None] * sa_m + ks[None, :],
                        mask=a_mask2,
                        other=0,
                    )
                    acc2 = tl.dot(a2, b, acc2)

            y_mask = (
                row_mask[:, None] if EVEN_N else row_mask[:, None] & col_mask[None, :]
            )
            tl.store(
                c_base + rows[:, None] * sc_m + cols[None, :],
                acc.to(Y.dtype.element_ty),
                mask=y_mask,
            )
            if MTILES == 2:
                y_mask2 = (
                    row_mask2[:, None]
                    if EVEN_N
                    else row_mask2[:, None] & col_mask[None, :]
                )
                tl.store(
                    c_base + rows2[:, None] * sc_m + cols[None, :],
                    acc2.to(Y.dtype.element_ty),
                    mask=y_mask2,
                )
            task += workers
        first_task = end_task


@triton.jit
def _transpose_3d_kernel(
    Src,
    Dst,
    R,
    C,
    stride_g,
    stride_r,
    stride_c,
    dst_stride_g,
    GROUPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    workers = tl.num_programs(0)
    rc_tiles = tl.cdiv(R, BLOCK) * tl.cdiv(C, BLOCK)
    total_tiles = GROUPS * rc_tiles
    nc = tl.cdiv(C, BLOCK)
    while pid < total_tiles:
        g = pid // rc_tiles
        rem = pid % rc_tiles
        tr = rem // nc
        tc = rem % nc
        rs = tr * BLOCK + tl.arange(0, BLOCK)
        cs = tc * BLOCK + tl.arange(0, BLOCK)
        mask = (rs[:, None] < R) & (cs[None, :] < C)
        src_ptrs = (
            Src
            + g * stride_g
            + rs[:, None].to(tl.int64) * stride_r
            + cs[None, :].to(tl.int64) * stride_c
        )
        tile = tl.load(src_ptrs, mask=mask)
        dst_ptrs = (
            Dst
            + g * dst_stride_g
            + cs[:, None].to(tl.int64) * R
            + rs[None, :].to(tl.int64)
        )
        tl.store(dst_ptrs, tl.trans(tile), mask=tl.trans(mask))
        pid += workers


def _transpose_nk_to_kn(mat_b: torch.Tensor) -> torch.Tensor:
    """Pack a column-major ``[G, K, N]`` view (``[G, N, K]`` in memory) to contiguous ``[G, K, N]``."""
    groups, k, n = mat_b.shape
    out = torch.empty((groups, k, n), device=mat_b.device, dtype=mat_b.dtype)
    if groups == 0 or k == 0 or n == 0:
        return out
    block = 64
    units = torch.cuda.get_device_properties(mat_b.device).multi_processor_count
    total = groups * triton.cdiv(n, block) * triton.cdiv(k, block)
    grid = (min(total, 4 * units),)
    _transpose_3d_kernel[grid](
        mat_b,
        out,
        n,
        k,
        mat_b.stride(0),
        mat_b.stride(2),
        mat_b.stride(1),
        k * n,
        GROUPS=groups,
        BLOCK=block,
        num_warps=4,
    )
    return out


# Direct gfx936 inline-asm kernel: 256x256 output tile, K step 16, four
# 16 KiB LDS stages, two register fragments per wave.
@functools.lru_cache(maxsize=128)
def _direct_instructions(k: int, n: int, dtype: str):
    """gfx936 M=N=256, K-step=16, four 16-KiB LDS stages, two fragments."""
    stride = 1 << (min(k, 4096).bit_length() - 1)
    constraints = (
        [f"={{v{i}}}" for i in range(128)]
        + [f"{{v{i}}}" for i in range(192, 210)]
        + [f"~{{v{i}}}" for i in (*range(128, 192), 210)]
        + [f"~{{s{i}}}" for i in range(24, 46)]
        + ["~{vcc}", "~{scc}", "~{m0}", "~{memory}"]
    )
    code = (
        [f"v_mov_b32 v{i}, 0" for i in range(128)]
        + [
            f"v_readfirstlane_b32 s{d}, v{s}"
            for d, s in (
                (32, 192),
                (33, 193),
                (36, 194),
                (37, 195),
                (40, 201),
                (41, 202),
                (38, 203),
            )
        ]
        + [
            "s_mov_b32 s34, 0x7ffffffe",
            "s_mov_b32 s35, 0x20000",
            "s_mov_b32 s39, 0x20000",
            f"s_or_b32 s37, s37, {0x40000000 | (stride * 2 << 16)}",
            "v_mov_b32 v176, v209",
            "v_mov_b32 v177, v197",
        ]
    )

    def copy(stage):
        return [
            f"s_add_u32 m0, s40, {stage * 16384}",
            "buffer_load_dwordx4 v196, s[32:35], 0 offen lds",
            f"s_add_u32 m0, s41, {stage * 16384}",
            "buffer_load_dwordx4 v[176:177], s[36:39], 0 idxen offen lds",
            f"s_add_u32 s32, s32, {32 * n}",
            "s_addc_u32 s33, s33, 0",
            "s_add_u32 s36, s36, 32",
            "s_addc_u32 s37, s37, 0",
        ]

    def read(stage, frag):
        off, a, b = stage * 16384, 128 + 16 * frag, 160 + 8 * frag
        return [
            f"ds_read_m32x16_b16_alt v[{a + 4 * i}:{a + 4 * i + 3}], "
            f"v{200 if i == 3 else 198} offset:{off + i * 64}"
            for i in range(4)
        ] + [
            f"ds_read2st64_b64 v[{b + 4 * i}:{b + 4 * i + 3}], "
            f"v{204 if i else 199} offset0:{off // 512} offset1:{off // 512 + 8}"
            for i in range(2)
        ]

    def multiply(frag):
        return (
            ["s_setprio 1"]
            + [
                f"v_mmac_f32_16x16x16_{dtype} v[{(c * 8 + r) * 4}:{(c * 8 + r) * 4 + 3}], "
                f"v[{128 + frag * 16 + r * 2}:{128 + frag * 16 + r * 2 + 1}], "
                f"v[{160 + frag * 8 + c * 2}:{160 + frag * 8 + c * 2 + 1}], "
                f"v[{(c * 8 + r) * 4}:{(c * 8 + r) * 4 + 3}]"
                for c in range(4)
                for r in range(8)
            ]
            + ["s_setprio 0"]
        )

    for s in range(4):
        code += copy(s)
    code += (
        ["s_waitcnt vmcnt(4)", "s_barrier"]
        + read(0, 0)
        + ["s_waitcnt lgkmcnt(0)", "s_barrier"]
    )
    if k > 64:
        code += [f"s_mov_b32 s24, {k // 64 - 1}", "1:"]
        for s in range(4):
            code += copy(s) + read((s + 1) % 4, (s + 1) % 2) + multiply(s % 2)
            code += ["s_waitcnt lgkmcnt(0)", "s_waitcnt vmcnt(4)", "s_barrier"]
        code += [
            "s_sub_u32 s24, s24, 1",
            "s_cmp_lg_u32 s24, 0",
            "s_cbranch_scc1 1b",
        ]
    for s in range(4):
        if s < 3:
            code += read(s + 1, (s + 1) % 2)
        code += multiply(s % 2)
        if s < 3:
            code += [
                "s_waitcnt lgkmcnt(0)",
                f"s_waitcnt vmcnt({2 if s == 0 else 0})",
                "s_barrier",
            ]
    code += [
        "s_waitcnt 0",
        "s_barrier",
        "v_readfirstlane_b32 s24, v205",
        "v_readfirstlane_b32 s25, v206",
        "s_mov_b32 s26, 0x7ffffffe",
        "s_mov_b32 s27, 0x20000",
        "s_mov_b32 s30, 0x7fff",
        *(["s_mov_b32 s31, 0xffff0000"] if dtype == "bf16" else []),
    ]
    for c in range(4):
        for comp in range(4):
            row = c * 16 + comp * 4
            code += [
                f"v_add_u32 v210, {row * n * 2}, v207",
                f"v_cmp_gt_i32 vcc, v208, {row}",
                "s_and_saveexec_b64 s[28:29], vcc",
            ]
            for p in range(4):
                lo, hi = 4 * (c * 8 + p * 2) + comp, 4 * (c * 8 + p * 2) + comp + 4
                if dtype == "f16":
                    code += [
                        f"v_cvt_f16_f32 v176, v{lo}",
                        f"v_cvt_f16_f32 v177, v{hi}",
                        "v_pack_b32_f16 v176, v176, v177",
                    ]
                else:
                    code += [
                        f"v_bfe_u32 v176, v{lo}, 16, 1",
                        f"v_add3_u32 v176, v{lo}, v176, s30",
                        "v_lshrrev_b32 v176, 16, v176",
                        f"v_bfe_u32 v177, v{hi}, 16, 1",
                        f"v_add3_u32 v177, v{hi}, v177, s30",
                        "v_and_or_b32 v176, v177, s31, v176",
                    ]
                code += [
                    f"buffer_store_dword v176, v210, s[24:27], 0 offen offset:{p * 64}"
                ]
            code += ["s_or_b64 exec, exec, s[28:29]"]
    code += ["s_waitcnt 0"]
    return "\n".join(code), ",".join(constraints)


@triton.jit(do_not_specialize=["M_LIM"])
def _grouped_matmul_direct_kernel(
    X,
    W,
    Y,
    Groups,
    M_LIM,
    N: tl.constexpr,
    K: tl.constexpr,
    G: tl.constexpr,
    TYPE: tl.constexpr,
    ASM: tl.constexpr,
    CONSTRAINTS: tl.constexpr,
    ALLOC: tl.constexpr = None,
    LOCAL_PTR: tl.constexpr = None,
):
    if ALLOC is not None:
        shared = ALLOC((65536,), tl.uint8, nv_mma_shared_layout=False)
        shared_base = LOCAL_PTR(shared, (0,)).to(tl.uint64).to(tl.uint32)
    else:
        shared_base = tl.full((), 0, tl.uint32)
    thread = tl.arange(0, 512)
    lane, warp_m, warp_n = thread % 64, thread // 64 % 2, thread // 128
    a_k_base = thread // 32
    a_k = (a_k_base & 1) * 2 + ((a_k_base >> 1) & 1) + (a_k_base >> 2) * 4
    b_m = lane // 2 % 4 + lane // 8 * 32 + thread // 64 * 4
    K_STRIDE: tl.constexpr = triton.next_power_of_2(min(K, 4096) + 1) // 2
    K_FACTOR: tl.constexpr = K // K_STRIDE
    offset_a = (a_k * N + thread % 32 * 8) * 2
    offset_b = (b_m * (K % K_STRIDE) + thread % 2 * 8) * 2
    a_coord = (
        lane % 4 * 8
        + lane // 4 % 2 * 544
        + lane // 8 % 2 * 256
        + lane // 16 * 1024
        + warp_m * 128
    )
    read_a = a_coord * 2 + shared_base
    read_a_last = (
        a_coord - tl.where((warp_m == 1) & (lane // 4 % 4 == 3), 512, 0)
    ) * 2 + shared_base
    b_coord = lane % 4 * 16 + lane // 4 % 4 * 520 + lane // 16 * 4 + warp_n * 128
    read_b = 8192 + b_coord * 2 + shared_base
    second = b_coord * 2 + 128
    second -= tl.where(second >= lane % 16 // 4 * 1024 + 1024, 1024, 0)
    read_b_second = 8192 + second + shared_base
    direct_a = shared_base + thread // 64 * 1024 + ((thread // 64 % 2) << 18)
    direct_b = shared_base + 8192 + thread // 64 * 1024 + ((thread // 64 % 4) << 16)
    task = tl.program_id(0).to(tl.int64)
    first, start = task * 0, task * 0
    m_lim = first + M_LIM
    for group in range(G):
        value = tl.load(Groups + group).to(tl.int64)
        if TYPE == 0:
            end = tl.minimum(tl.maximum(value, start), m_lim)
        else:
            end = tl.minimum(start + tl.maximum(value, 0), m_lim)
        count = (end - start).to(tl.int32)
        stop = first + tl.cdiv(count, 256) * (N // 256)
        while task < stop:
            local = (task - first).to(tl.int32)
            row = local // (N // 256) * 256
            col = local % (N // 256) * 256
            ap = (W + group.to(tl.int64) * K * N + col).to(tl.uint64)
            bp = (X + (start + row) * K).to(tl.uint64)
            yp = (Y + (start + row) * N + col).to(tl.uint64)
            args = (
                ap.to(tl.uint32),
                (ap >> 32).to(tl.uint32),
                bp.to(tl.uint32),
                (bp >> 32).to(tl.uint32),
                offset_a,
                offset_b,
                read_a,
                read_b,
                read_a_last,
                direct_a,
                direct_b,
                tl.full((512,), 0, tl.int32) + tl.minimum(count - row, 256) * K_FACTOR,
                read_b_second,
                yp.to(tl.uint32),
                (yp >> 32).to(tl.uint32),
                ((warp_n * 64 + lane // 16) * N + warp_m * 128 + lane % 16 * 2) * 2,
                count - row - warp_n * 64 - lane // 16,
                b_m * K_FACTOR,
            )
            tl.inline_asm_elementwise(
                ASM,
                constraints=CONSTRAINTS,
                args=args,
                dtype=(tl.float32,) * 128,
                is_pure=False,
                pack=1,
            )
            task += tl.num_programs(0)
        first, start = stop, end


_direct_handles: collections.OrderedDict = collections.OrderedDict()


def _check_direct_launcher_abi(compiled) -> bool:
    """Verify FlagTree's HIPLauncher ABI before using direct dynamic-LDS launch."""
    try:
        run = compiled.run
    except Exception:
        return False
    if (
        not callable(run)
        or getattr(compiled, "function", None) is None
        or type(run).__name__ != "HIPLauncher"
    ):
        return False
    metadata = getattr(compiled, "metadata", None)
    if getattr(metadata, "num_warps", None) != 8:
        return False
    try:
        params = list(inspect.signature(run).parameters.values())
    except (TypeError, ValueError):
        return False
    expected = ("gridX", "gridY", "gridZ", "stream", "function")
    return (
        len(params) == 6
        and tuple(p.name for p in params[:5]) == expected
        and params[5].kind == inspect.Parameter.VAR_POSITIONAL
    )


def _get_or_compile_direct_handle(key, args, grid, version):
    """Compile and validate direct-kernel register/spill limits for both v0 and v1."""
    compiled = _direct_handles.get(key)
    if compiled is not None:
        _direct_handles.move_to_end(key)
        return compiled
    try:
        compiled = _grouped_matmul_direct_kernel.warmup(
            *args, grid=grid, num_warps=8, num_stages=1
        )
    except Exception as error:
        raise _DirectLaunchUnavailable(
            f"direct kernel warmup unavailable: {error}"
        ) from error
    if version == "v0":
        if not _check_direct_launcher_abi(compiled):
            raise _DirectLaunchUnavailable("FlagTree direct HIPLauncher ABI mismatch")
    else:
        init_handles = getattr(compiled, "_init_handles", None)
        if callable(init_handles):
            init_handles()
        else:
            _ = compiled.run
    n_regs = getattr(compiled, "n_regs", None)
    n_spills = getattr(compiled, "n_spills", None)
    if n_regs is None or n_spills is None:
        raise _DirectLaunchUnavailable("compiled direct kernel missing register stats")
    if n_regs > 256 or n_spills:
        raise RuntimeError(f"unsafe resources: {n_regs}/{n_spills}")
    _direct_handles[key] = compiled
    while len(_direct_handles) > _MAX_DIRECT_HANDLES:
        _direct_handles.popitem(last=False)
    return compiled


def _launch_direct(x, weight, groups, group_type, out, version, units):
    m = x.shape[0]
    g, k, n = weight.shape
    asm, constraints = _direct_instructions(
        k, n, "f16" if x.dtype == torch.float16 else "bf16"
    )
    alloc, local_ptr = None, None
    if version == "v1":
        from triton.experimental.tle.language import gpu

        alloc, local_ptr = gpu.alloc, gpu.local_ptr
    args = (
        x,
        weight,
        out,
        groups,
        m,
        n,
        k,
        g,
        group_type,
        asm,
        constraints,
        alloc,
        local_ptr,
    )
    grid = (4 * units, 1, 1)
    # M_LIM is marked do_not_specialize, so the compiled handle is shared across M.
    key = (
        version,
        x.device.index,
        x.dtype,
        groups.dtype,
        k,
        g,
        n,
        group_type,
        *(t.data_ptr() % 16 for t in (x, weight, out, groups)),
    )
    compiled = _get_or_compile_direct_handle(key, args, grid, version)
    if version == "v1":
        _grouped_matmul_direct_kernel[grid](*args, num_warps=8, num_stages=1)
    else:
        try:
            compiled.run(
                *grid,
                driver.active.get_current_stream(x.device.index),
                compiled.function,
                (8, 1, 65536),
                None,
                None,
                None,
                *args,
            )
        except TypeError as error:
            raise _DirectLaunchUnavailable(
                f"FlagTree direct launcher call failed: {error}"
            ) from error
    return out


def _supports_direct(
    x: torch.Tensor,
    weight_kn: torch.Tensor,
    out: torch.Tensor,
    properties,
    *,
    allow_nk_colmajor: bool = False,
) -> bool:
    groups, k, n = weight_kn.shape
    if groups == 0:
        return False
    b_kn_contig = weight_kn.is_contiguous()
    b_nk_colmajor = (
        allow_nk_colmajor
        and weight_kn.stride(1) == 1
        and weight_kn.stride(2) >= max(1, k)
        and weight_kn.stride(0) >= k * n
    )
    if not (b_kn_contig or b_nk_colmajor):
        return False
    arch = getattr(properties, "gcnArchName", "").split(":")[0]
    if getattr(properties, "shared_memory_per_block", 0) < 65536 or arch != "gfx936":
        return False
    total_m = x.shape[0]
    avg_rows = total_m // groups
    min_tiles = triton.cdiv(total_m, 256) * (n // 256)
    wide_medium = (
        avg_rows > 64 and n >= 2048 and min_tiles >= properties.multi_processor_count
    )
    eligible_rows = (
        (avg_rows >= 256 or wide_medium) if b_kn_contig else (avg_rows >= 512)
    )
    return (
        eligible_rows
        and 0 < total_m <= (1 << 31) - 256
        and 1024 <= k < (1 << 31)
        and k % 64 == 0
        and 512 <= n <= ((1 << 31) - 1) // 512
        and n % 256 == 0
        and x.data_ptr() % 16 == 0
        and weight_kn.data_ptr() % 16 == 0
        and out.data_ptr() % 4 == 0
    )


def pick_config(
    m: int,
    groups: int,
    k: int,
    n: int,
    units: int = 80,
    *,
    b_col_major: bool = False,
):
    """Shape-only heuristic over ``(BLOCK_M, BLOCK_N, BLOCK_K, warps, stages, grid_mult, order, mtiles)``."""
    avg_rows = max(m // max(groups, 1), 1)
    if b_col_major and avg_rows >= 256 and k >= 64 and n >= 256:
        if k < 1024:
            return (64, 128, 64, 4, 2, 2, 0, 2)
        return (128, 128, 32, 4, 2, 4, 0, 2)

    block_m = 64 if (avg_rows <= 64 or k < 256) else 128
    block_n = 256 if n >= 256 else (128 if n >= 128 else 64)
    while groups * triton.cdiv(avg_rows, block_m) * triton.cdiv(n, block_n) < units:
        if block_m == 128:
            block_m = 64
        elif block_n > 64:
            block_n //= 2
        else:
            break
    block_k = 32 if block_n == 256 else 64
    return (block_m, block_n, block_k, 4, 2, 2, 0, 1)


def _validate_config(config):
    if not isinstance(config, (tuple, list)) or not 6 <= len(config) <= 8:
        raise ValueError("config must contain 6 to 8 integers")
    if any(type(v) is not int for v in config):
        raise ValueError("config must contain integers")
    config = tuple(config) + (0, 1)[len(config) - 6 :]
    block_m, block_n, block_k, warps, stages, grid_mult, order, mtiles = config
    if any(v < 16 or v & (v - 1) for v in (block_m, block_n, block_k)):
        raise ValueError("BLOCK_M/N/K must be powers of two and at least 16")
    if warps not in (1, 2, 4, 8, 16) or not 1 <= stages <= 8 or grid_mult < 1:
        raise ValueError("invalid warps, stages or grid multiplier")
    if order not in (0, 1) or mtiles not in (1, 2):
        raise ValueError("order must be 0 or 1; MTILES must be 1 or 2")
    return config


def _fits_i32(x: torch.Tensor, weight_kn: torch.Tensor, out: torch.Tensor) -> bool:
    limit = 1 << 31
    for t in (x, weight_kn, out):
        rows, cols = t.shape[-2:]
        s0, s1 = t.stride()[-2:]
        if max(rows, 1) * s0 + max(cols, 1) * s1 >= limit:
            return False
    return True


def _launch_tuned(
    x,
    weight,
    group_list,
    group_list_type,
    out,
    cfg,
    cumsum=None,
    extract_tile=None,
):
    """Launch the persistent tiled kernel with scoped block ping-pong scheduling."""
    (
        block_m,
        block_n,
        block_k,
        num_warps,
        num_stages,
        grid_mult,
        order_n_major,
        mtiles,
    ) = cfg
    m, k = x.shape
    groups, _, n = weight.shape
    compute_units = torch.cuda.get_device_properties(x.device).multi_processor_count
    stride_wg, stride_wk, stride_wn = weight.stride()
    b_col_major = stride_wk == 1 and stride_wn >= max(1, k) and n > 1
    even_k = (k % block_k) == 0
    even_n = (n % block_n) == 0
    pingpong_ctx = (
        _scoped_block_pingpong() if num_stages > 1 else contextlib.nullcontext()
    )
    with pingpong_ctx:
        _grouped_matmul_tuned_kernel[(grid_mult * compute_units,)](
            x,
            weight,
            out,
            group_list,
            m,
            n,
            k,
            stride_wg,
            stride_wk,
            stride_wn,
            GROUPS=groups,
            GROUP_LIST_TYPE=group_list_type,
            B_COL_MAJOR=b_col_major,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            ORDER_N_MAJOR=order_n_major,
            EVEN_K=even_k,
            EVEN_N=even_n,
            MTILES=mtiles,
            M_FITS_I32=_fits_i32(x, weight, out),
            TLE_CUMSUM=cumsum,
            TLE_EXTRACT=extract_tile,
            num_warps=num_warps,
            num_stages=num_stages,
        )


def grouped_matmul(
    x: torch.Tensor,
    weight: torch.Tensor,
    group_list: torch.Tensor,
    group_list_type: int = 0,
    trans_weight: bool = False,
    *,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Compute each ``Y_i = X_i @ W_i`` (or ``X_i @ W_i^T``) on a Hygon DCU.

    FP16/BF16 inputs with FP32 accumulation. ``weight`` is contiguous
    ``[G, K, N]`` when ``trans_weight=False`` or ``[G, N, K]`` when
    ``trans_weight=True``. ``group_list`` is int32 or int64 with one entry per
    group (type 0: cumulative boundaries, type 1: group counts). ``out``, if
    provided, must be contiguous ``[M, N]`` and must not share overlapping
    storage with ``x``, ``weight``, or ``group_list``.
    """
    logger.debug("GEMS_HYGON GROUPED_MATMUL")
    version = _grouped_matmul_version()
    cumsum, extract_tile = _version_primitives(version)
    _, m, k, n, groups, out = _validate_grouped_matmul_inputs(
        x,
        weight,
        group_list,
        group_list_type,
        trans_weight=trans_weight,
        out=out,
    )
    if m == 0 or n == 0:
        return out
    if k == 0:
        out.zero_()
        return out
    weight_kn = weight.transpose(-1, -2) if trans_weight else weight
    with torch.cuda.device(x.device):
        properties = torch.cuda.get_device_properties(x.device)
        compute_units = properties.multi_processor_count
        if _supports_direct(
            x,
            weight_kn,
            out,
            properties,
            allow_nk_colmajor=trans_weight,
        ):
            packed_w = (
                weight_kn
                if weight_kn.is_contiguous()
                else _transpose_nk_to_kn(weight_kn)
            )
            try:
                return _launch_direct(
                    x,
                    packed_w,
                    group_list,
                    group_list_type,
                    out,
                    version,
                    compute_units,
                )
            except _DirectLaunchUnavailable:
                pass
        b_col_major = (
            weight_kn.stride(1) == 1 and weight_kn.stride(2) >= max(1, k) and n > 1
        )
        cfg = pick_config(m, groups, k, n, compute_units, b_col_major=b_col_major)
        _launch_tuned(
            x, weight_kn, group_list, group_list_type, out, cfg, cumsum, extract_tile
        )
    return out


__all__ = [
    "grouped_matmul",
    "pick_config",
    "_validate_config",
    "_version_primitives",
    "_launch_direct",
    "_launch_tuned",
    "_grouped_matmul_tuned_kernel",
]
