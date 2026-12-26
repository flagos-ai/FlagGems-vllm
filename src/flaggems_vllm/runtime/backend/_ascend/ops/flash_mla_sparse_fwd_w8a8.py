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

"""Ascend sparse paged W8A8 FlashMLA forward."""

import contextlib
import logging
import math
from collections import OrderedDict
from threading import RLock
from typing import Optional

import torch
import triton
import triton.language as tl

from flaggems_vllm.ops.flash_mla_with_kvcache_w8a8 import D_CKV, D_ROPE, PAGE_SIZE
from flaggems_vllm.runtime.backend._ascend.ops.cube_raw_ops import (
    TILE_PIPE_FIX,
    TILE_PIPE_M,
    TILE_PIPE_MTE1,
    TILE_PIPE_MTE2,
    cube_fixpipe_f32_noquant,
    cube_fixpipe_s32_deqf16,
    cube_fixpipe_s32_noquant,
    cube_mmad_l1_bf16,
    cube_mmad_l1_s8,
    cube_nd2nz_bf16,
    cube_nd2nz_s8,
    ensure_cube_mix_mode,
)
from flaggems_vllm.runtime.backend._ascend.ops.flash_mla_with_kvcache_w8a8 import (
    ALIGN_I32,
    DEQ_BITS_FP16,
    DEQ_INV_SCALE_FP16,
    LAUNCH_OPTIONS,
    MAX_AIC_CORES,
    PIPE,
    _quantize_s8_rint,
    _quantize_s8_rint_f16,
    al,
    ascend_mla_available,
    current_npu_stream,
    get_scratch_backing,
    has_sparse_mla_ops,
    launch_fast_runner,
    lru_put,
    tle,
)

FLAG_SLOT_WORDS = 16  # Two disjoint 32-byte PIPE_MTE3 lines per window step.
FLAG_SLOT_I32 = tl.constexpr(16)
FLAG_SUB_I32 = tl.constexpr(8)
# Minimum per-row softmax denominator to stay on the 1-digit FP16-exp fast path;
# sharper distributions (fewer than ~24 effective tokens) trigger exact FP32
# 2-digit p_hi + p_lo/127 refinement to stay within BF16 1e-2 accuracy.
FAST_L_SUM_THRESHOLD = tl.constexpr(24.0)

ScratchTuple = tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]

_SCRATCH_LOCK = RLock()
_SCRATCH_VIEWS: OrderedDict[
    tuple[int, int, int, int, int, bool, int, int, int, int],
    tuple[torch.Tensor, ScratchTuple],
] = OrderedDict()
_MAX_SCRATCH_VIEWS = 64


def _round_up_i32(words: int) -> int:
    return ((words + ALIGN_I32 - 1) // ALIGN_I32) * ALIGN_I32


def _scratch_sizes(
    cores: int,
    m: int,
    nchunks: int,
    has_rope: bool,
    splits: int,
    rows: int,
    heads: int,
    max_steps_per_core: int,
) -> tuple[int, ...]:
    g_tokens = nchunks * 128
    # 3 K_ws/KR_ws slots allow Vector to gather window g+2 while Cube runs QK(g+1)
    # and Vector runs Softmax(g), overlapping gather PIPE_MTE2 with softmax PIPE_V.
    k_ws_i32 = _round_up_i32((cores * 3 * g_tokens * 512 + 3) // 4)
    kr_ws_i32 = _round_up_i32((cores * 3 * g_tokens * 64 + 1) // 2) if has_rope else 32
    ks_ws_i32 = _round_up_i32(cores * 4 * g_tokens)
    c_i32 = _round_up_i32(cores * 2 * m * g_tokens)
    r_i32 = _round_up_i32(cores * 2 * m * g_tokens) if has_rope else 32
    p_i32 = _round_up_i32((cores * 2 * 2 * m * g_tokens + 3) // 4)
    pv_h_i32 = _round_up_i32((cores * 2 * 2 * m * 512 + 1) // 2)
    flags_i32 = _round_up_i32(cores * max(1, max_steps_per_core) * FLAG_SLOT_WORDS)
    if splits > 1:
        part_out_i32 = _round_up_i32((rows * splits * heads * 512 + 1) // 2)
        part_m_i32 = _round_up_i32(rows * splits * heads)
        part_l_i32 = _round_up_i32(rows * splits * heads)
    else:
        part_out_i32 = 32
        part_m_i32 = 32
        part_l_i32 = 32
    return (
        k_ws_i32,
        kr_ws_i32,
        ks_ws_i32,
        c_i32,
        r_i32,
        p_i32,
        pv_h_i32,
        flags_i32,
        part_out_i32,
        part_m_i32,
        part_l_i32,
    )


def _split_scratch_views(backing: torch.Tensor, sizes: tuple[int, ...]) -> ScratchTuple:
    used = sum(sizes)
    (
        k_ws,
        kr_ws,
        ks_ws,
        c_buf,
        r_buf,
        p_buf,
        pv_h,
        flags,
        part_out,
        part_m,
        part_l,
    ) = backing[:used].split(sizes)
    return (
        k_ws.view(torch.int8),
        kr_ws.view(torch.bfloat16),
        ks_ws.view(torch.float32),
        c_buf,
        r_buf.view(torch.float32),
        p_buf.view(torch.int8),
        pv_h.view(torch.float16),
        flags,
        part_out.view(torch.float16),
        part_m.view(torch.float32),
        part_l.view(torch.float32),
    )


def get_sparse_scratch(
    device: torch.device,
    dev_idx: int,
    stream: int,
    cores: int,
    m: int,
    nchunks: int,
    has_rope: bool,
    splits: int,
    rows: int,
    heads: int,
    max_steps_per_core: int,
) -> ScratchTuple:
    """Return cached grow-only per-(device, stream) workspace views."""
    view_key = (
        dev_idx,
        stream,
        cores,
        m,
        nchunks,
        has_rope,
        splits,
        rows if splits > 1 else 0,
        heads,
        max_steps_per_core,
    )
    with _SCRATCH_LOCK:
        sizes = _scratch_sizes(
            cores,
            m,
            nchunks,
            has_rope,
            splits,
            rows,
            heads,
            max_steps_per_core,
        )
        needed = sum(sizes)
        backing = get_scratch_backing("sparse_mla", device, dev_idx, stream, needed)
        cached = _SCRATCH_VIEWS.get(view_key)
        if cached is not None and cached[0] is backing:
            _SCRATCH_VIEWS.move_to_end(view_key)
            return cached[1]
        views = _split_scratch_views(backing, sizes)
        lru_put(_SCRATCH_VIEWS, view_key, (backing, views), _MAX_SCRATCH_VIEWS)
        return views


def launch_sparse(
    fn: triton.runtime.JITFunction,
    cores: int,
    dev_idx: int,
    stream: int,
    align_mask: int,
    tensors: tuple[torch.Tensor, ...],
    scalars: tuple[object, ...],
    constexpr_key: tuple[object, ...],
) -> None:
    """Fast runner cache lookup via shared thread-safe runner cache."""
    launch_fast_runner(
        fn,
        cores,
        dev_idx,
        stream,
        align_mask,
        tensors,
        scalars,
        constexpr_key,
        LAUNCH_OPTIONS,
    )


@triton.jit(do_not_specialize=["TOTAL_ROWS", "GRID"])
def empty_sparse_kernel(Out, Lse, TOTAL_ROWS, GRID):
    pid = tl.program_id(0).to(tl.int64)
    stride = GRID.to(tl.int64)
    total = TOTAL_ROWS.to(tl.int64)
    cols = tl.arange(0, 512)
    zeros = tl.zeros((512,), dtype=tl.bfloat16)
    for row in range(pid, total, stride):
        tl.store(Out + row * 512 + cols, zeros)
        tl.store(Lse + row, float("inf"))


@triton.jit
def _sync_vc_g3(slot3, WAIT: tl.constexpr):
    # V->C gather-ready events use hardware flags 0, 1, 2 for the 3-slot K_ws ring.
    if WAIT:
        if slot3 == 0:
            al.sync_block_wait("vector", "cube", 0, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)
        elif slot3 == 1:
            al.sync_block_wait("vector", "cube", 1, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)
        else:
            al.sync_block_wait("vector", "cube", 2, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)
    elif slot3 == 0:
        al.sync_block_set("vector", "cube", 0, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)
    elif slot3 == 1:
        al.sync_block_set("vector", "cube", 1, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)
    else:
        al.sync_block_set("vector", "cube", 2, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)


@triton.jit
def _sync_vc_p(slot2, WAIT: tl.constexpr):
    # V->C softmax+flags-ready events use hardware flags 3, 4 (disjoint from 0..2 and 6).
    if WAIT:
        if slot2 == 0:
            al.sync_block_wait("vector", "cube", 3, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)
        else:
            al.sync_block_wait("vector", "cube", 4, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)
    elif slot2 == 0:
        al.sync_block_set("vector", "cube", 3, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)
    else:
        al.sync_block_set("vector", "cube", 4, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)


@triton.jit
def _sync_cv(slot2, base_id: tl.constexpr, WAIT: tl.constexpr):
    # C->V uses flags 0, 1 for QK-ready (base_id=0) and 2, 3 for PV-ready (base_id=2).
    if WAIT:
        if slot2 == 0:
            al.sync_block_wait("cube", "vector", base_id, PIPE.PIPE_FIX, PIPE.PIPE_MTE2)
        else:
            al.sync_block_wait(
                "cube", "vector", base_id + 1, PIPE.PIPE_FIX, PIPE.PIPE_MTE2
            )
    elif slot2 == 0:
        al.sync_block_set("cube", "vector", base_id, PIPE.PIPE_FIX, PIPE.PIPE_MTE2)
    else:
        al.sync_block_set("cube", "vector", base_id + 1, PIPE.PIPE_FIX, PIPE.PIPE_MTE2)


@triton.jit
def _cube_load_q(
    Q, QR, q_l1_off, qr_l1_off, q_row, M: tl.constexpr, HAS_ROPE: tl.constexpr
):
    cube_nd2nz_s8(Q + q_row * 512, q_l1_off, M, 512, 512, M)
    if HAS_ROPE:
        cube_nd2nz_bf16(QR + q_row * 64, qr_l1_off, M, 64, 64, M)
    tle.dsa.tile_set_flag(TILE_PIPE_MTE2, TILE_PIPE_MTE1, 3)
    tle.dsa.tile_wait_flag(TILE_PIPE_MTE2, TILE_PIPE_MTE1, 3)


@triton.jit
def _cube_copy_k_ws_chunk(K_ws, k_l1_off, k_ws_base, ch: tl.constexpr):
    cube_nd2nz_s8(
        K_ws + k_ws_base + ch * (128 * 512), k_l1_off + ch * 65536, 128, 512, 512, 128
    )


@triton.jit
def _cube_copy_kr_ws_chunk(KR_ws, kr_l1_off, kr_ws_base, ch: tl.constexpr):
    cube_nd2nz_bf16(
        KR_ws + kr_ws_base + ch * (128 * 64), kr_l1_off + ch * 16384, 128, 64, 64, 128
    )


@triton.jit
def _window_mmad_l1(
    a_l1_off,
    b_l1_off,
    c_l0_off,
    M: tl.constexpr,
    K: tl.constexpr,
    N: tl.constexpr,
    IS_INT8: tl.constexpr,
    TRANSPOSE_B: tl.constexpr,
    INIT: tl.constexpr,
    START_STEP: tl.constexpr = 0,
    DRAIN_END: tl.constexpr = 1,
):
    """Packed 4D NZ L1 matmul via fused LoadData + MMAD with L0A/L0B ping-pong."""
    if IS_INT8:
        cube_mmad_l1_s8(
            c_l0_off,
            a_l1_off,
            b_l1_off,
            M,
            K,
            N,
            1 if TRANSPOSE_B else 0,
            1 if INIT else 0,
            START_STEP,
            1 if DRAIN_END else 0,
        )
    else:
        cube_mmad_l1_bf16(
            c_l0_off,
            a_l1_off,
            b_l1_off,
            M,
            K,
            N,
            1 if TRANSPOSE_B else 0,
            1 if INIT else 0,
            START_STEP,
            1 if DRAIN_END else 0,
        )


@triton.jit
def _cube_qk_window_n(
    q_l1_off,
    qr_l1_off,
    k_l1_off,
    tmp_l1_off,
    K_ws,
    KR_ws,
    C,
    R,
    k_ws_base,
    kr_ws_base,
    c_base,
    M: tl.constexpr,
    HAS_ROPE: tl.constexpr,
    ACTIVE: tl.constexpr,
):
    DB_L0C: tl.constexpr = (M <= 64) or (not HAS_ROPE)
    TILE_L0C_BYTES: tl.constexpr = 512 * M
    if HAS_ROPE:
        tl.static_assert(tmp_l1_off + ACTIVE * 16384 <= 512 * 1024)

    _cube_copy_k_ws_chunk(K_ws, k_l1_off, k_ws_base, 0)
    if HAS_ROPE:
        _cube_copy_kr_ws_chunk(KR_ws, tmp_l1_off, kr_ws_base, 0)
    tle.dsa.tile_set_flag(TILE_PIPE_MTE2, TILE_PIPE_MTE1, 0)

    for ch in tl.static_range(0, ACTIVE):
        if ch + 1 < ACTIVE:
            _cube_copy_k_ws_chunk(K_ws, k_l1_off, k_ws_base, ch + 1)
            if HAS_ROPE:
                _cube_copy_kr_ws_chunk(KR_ws, tmp_l1_off, kr_ws_base, ch + 1)
            tle.dsa.tile_set_flag(TILE_PIPE_MTE2, TILE_PIPE_MTE1, ch + 1)

        tle.dsa.tile_wait_flag(TILE_PIPE_MTE2, TILE_PIPE_MTE1, ch)
        c_l0_off = ((ch & 1) if DB_L0C else 0) * TILE_L0C_BYTES
        if (DB_L0C and ch >= 2) or ((not DB_L0C) and ch >= 1):
            tle.dsa.tile_wait_flag(
                TILE_PIPE_FIX, TILE_PIPE_M, (ch & 1) if DB_L0C else 0
            )
        _window_mmad_l1(
            q_l1_off,
            k_l1_off + ch * 65536,
            c_l0_off,
            M,
            512,
            128,
            True,
            True,
            True,
            ch * (3 if HAS_ROPE else 2),
            (not HAS_ROPE) and (ch == ACTIVE - 1),
        )
        tle.dsa.tile_set_flag(TILE_PIPE_M, TILE_PIPE_FIX, (ch & 1) if DB_L0C else 0)
        tle.dsa.tile_wait_flag(TILE_PIPE_M, TILE_PIPE_FIX, (ch & 1) if DB_L0C else 0)
        cube_fixpipe_s32_noquant(C + c_base + ch * (M * 128), c_l0_off, 128, M, M, 128)
        tle.dsa.tile_set_flag(TILE_PIPE_FIX, TILE_PIPE_M, (ch & 1) if DB_L0C else 0)

        if HAS_ROPE:
            r_l0_off = ((2 + (ch & 1)) if DB_L0C else 1) * TILE_L0C_BYTES
            if (DB_L0C and ch >= 2) or ((not DB_L0C) and ch >= 1):
                tle.dsa.tile_wait_flag(
                    TILE_PIPE_FIX, TILE_PIPE_M, (2 + (ch & 1)) if DB_L0C else 2
                )
            _window_mmad_l1(
                qr_l1_off,
                tmp_l1_off + ch * 16384,
                r_l0_off,
                M,
                64,
                128,
                False,
                True,
                True,
                ch * 3 + 2,
                ch == ACTIVE - 1,
            )
            tle.dsa.tile_set_flag(
                TILE_PIPE_M, TILE_PIPE_FIX, (2 + (ch & 1)) if DB_L0C else 2
            )
            tle.dsa.tile_wait_flag(
                TILE_PIPE_M, TILE_PIPE_FIX, (2 + (ch & 1)) if DB_L0C else 2
            )
            cube_fixpipe_f32_noquant(
                R + c_base + ch * (M * 128), r_l0_off, 128, M, M, 128
            )
            tle.dsa.tile_set_flag(
                TILE_PIPE_FIX, TILE_PIPE_M, (2 + (ch & 1)) if DB_L0C else 2
            )

    tle.dsa.tile_set_flag(TILE_PIPE_MTE1, TILE_PIPE_MTE2, 3)
    tle.dsa.tile_wait_flag(TILE_PIPE_MTE1, TILE_PIPE_MTE2, 3)
    tle.dsa.tile_wait_flag(TILE_PIPE_FIX, TILE_PIPE_M, 0)
    if DB_L0C and ACTIVE >= 2:
        tle.dsa.tile_wait_flag(TILE_PIPE_FIX, TILE_PIPE_M, 1)
    if HAS_ROPE:
        tle.dsa.tile_wait_flag(TILE_PIPE_FIX, TILE_PIPE_M, 2)
        if DB_L0C and ACTIVE >= 2:
            tle.dsa.tile_wait_flag(TILE_PIPE_FIX, TILE_PIPE_M, 3)


@triton.jit
def _cube_qk_window_tail(
    q_l1_off,
    qr_l1_off,
    k_l1_off,
    tmp_l1_off,
    K_ws,
    KR_ws,
    C,
    R,
    k_ws_base,
    kr_ws_base,
    c_base,
    active_chunks,
    M: tl.constexpr,
    HAS_ROPE: tl.constexpr,
):
    TILE_L0C_BYTES: tl.constexpr = 512 * M
    for ch in range(active_chunks):
        cube_nd2nz_s8(
            K_ws + k_ws_base + ch * (128 * 512),
            k_l1_off + ch * 65536,
            128,
            512,
            512,
            128,
        )
        if HAS_ROPE:
            cube_nd2nz_bf16(
                KR_ws + kr_ws_base + ch * (128 * 64),
                tmp_l1_off + ch * 16384,
                128,
                64,
                64,
                128,
            )
        tle.dsa.tile_set_flag(TILE_PIPE_MTE2, TILE_PIPE_MTE1, 0)
        tle.dsa.tile_wait_flag(TILE_PIPE_MTE2, TILE_PIPE_MTE1, 0)
        _window_mmad_l1(
            q_l1_off, k_l1_off + ch * 65536, 0, M, 512, 128, True, True, True, 0, True
        )
        tle.dsa.tile_set_flag(TILE_PIPE_M, TILE_PIPE_FIX, 0)
        tle.dsa.tile_wait_flag(TILE_PIPE_M, TILE_PIPE_FIX, 0)
        cube_fixpipe_s32_noquant(C + c_base + ch * (M * 128), 0, 128, M, M, 128)
        tle.dsa.tile_set_flag(TILE_PIPE_FIX, TILE_PIPE_M, 0)
        tle.dsa.tile_wait_flag(TILE_PIPE_FIX, TILE_PIPE_M, 0)
        if HAS_ROPE:
            _window_mmad_l1(
                qr_l1_off,
                tmp_l1_off + ch * 16384,
                TILE_L0C_BYTES,
                M,
                64,
                128,
                False,
                True,
                True,
                0,
                True,
            )
            tle.dsa.tile_set_flag(TILE_PIPE_M, TILE_PIPE_FIX, 2)
            tle.dsa.tile_wait_flag(TILE_PIPE_M, TILE_PIPE_FIX, 2)
            cube_fixpipe_f32_noquant(
                R + c_base + ch * (M * 128), TILE_L0C_BYTES, 128, M, M, 128
            )
            tle.dsa.tile_set_flag(TILE_PIPE_FIX, TILE_PIPE_M, 2)
            tle.dsa.tile_wait_flag(TILE_PIPE_FIX, TILE_PIPE_M, 2)
    tle.dsa.tile_set_flag(TILE_PIPE_MTE1, TILE_PIPE_MTE2, 3)
    tle.dsa.tile_wait_flag(TILE_PIPE_MTE1, TILE_PIPE_MTE2, 3)


@triton.jit
def _cube_qk_dispatch(
    q_l1_off,
    qr_l1_off,
    k_l1_off,
    tmp_l1_off,
    K_ws,
    KR_ws,
    C,
    R,
    k_ws_base,
    kr_ws_base,
    c_base,
    active_chunks,
    M: tl.constexpr,
    HAS_ROPE: tl.constexpr,
    NCHUNKS: tl.constexpr,
):
    if NCHUNKS == 1:
        _cube_qk_window_n(
            q_l1_off,
            qr_l1_off,
            k_l1_off,
            tmp_l1_off,
            K_ws,
            KR_ws,
            C,
            R,
            k_ws_base,
            kr_ws_base,
            c_base,
            M,
            HAS_ROPE,
            1,
        )
    elif active_chunks == NCHUNKS:
        _cube_qk_window_n(
            q_l1_off,
            qr_l1_off,
            k_l1_off,
            tmp_l1_off,
            K_ws,
            KR_ws,
            C,
            R,
            k_ws_base,
            kr_ws_base,
            c_base,
            M,
            HAS_ROPE,
            NCHUNKS,
        )
    else:
        if NCHUNKS == 3:
            if active_chunks == 2:
                _cube_qk_window_n(
                    q_l1_off,
                    qr_l1_off,
                    k_l1_off,
                    tmp_l1_off,
                    K_ws,
                    KR_ws,
                    C,
                    R,
                    k_ws_base,
                    kr_ws_base,
                    c_base,
                    M,
                    HAS_ROPE,
                    2,
                )
            else:
                _cube_qk_window_tail(
                    q_l1_off,
                    qr_l1_off,
                    k_l1_off,
                    tmp_l1_off,
                    K_ws,
                    KR_ws,
                    C,
                    R,
                    k_ws_base,
                    kr_ws_base,
                    c_base,
                    active_chunks,
                    M,
                    HAS_ROPE,
                )
        else:
            _cube_qk_window_tail(
                q_l1_off,
                qr_l1_off,
                k_l1_off,
                tmp_l1_off,
                K_ws,
                KR_ws,
                C,
                R,
                k_ws_base,
                kr_ws_base,
                c_base,
                active_chunks,
                M,
                HAS_ROPE,
            )


@triton.jit
def _cube_pv_single_n(
    p_gm_ptr,
    pv_gm_ptr,
    v_l1_off,
    tmp_l1_off,
    M: tl.constexpr,
    ACTIVE: tl.constexpr,
):
    PV_N: tl.constexpr = 256 if M <= 64 else 128
    PV_NT: tl.constexpr = 512 // PV_N
    P_CHUNK_BYTES: tl.constexpr = 128 * M
    tl.static_assert(tmp_l1_off + ACTIVE * P_CHUNK_BYTES <= 512 * 1024)

    for ch in tl.static_range(0, ACTIVE):
        cube_nd2nz_s8(
            p_gm_ptr + ch * (M * 128),
            tmp_l1_off + ch * P_CHUNK_BYTES,
            M,
            128,
            128,
            M,
        )
        tle.dsa.tile_set_flag(TILE_PIPE_MTE2, TILE_PIPE_MTE1, ch)

    for nt in tl.static_range(0, PV_NT):
        c_l0_off = (nt & 1) * 65536
        if nt >= 2:
            tle.dsa.tile_wait_flag(TILE_PIPE_FIX, TILE_PIPE_M, nt & 1)
        for kt in tl.static_range(0, ACTIVE):
            if nt == 0:
                tle.dsa.tile_wait_flag(TILE_PIPE_MTE2, TILE_PIPE_MTE1, kt)
            _window_mmad_l1(
                tmp_l1_off + kt * P_CHUNK_BYTES,
                v_l1_off + (kt * 16 + nt * (PV_N // 32)) * 4096,
                c_l0_off,
                M,
                128,
                PV_N,
                True,
                False,
                kt == 0,
                nt * ACTIVE + kt,
                (nt * ACTIVE + kt) == PV_NT * ACTIVE - 1,
            )
        tle.dsa.tile_set_flag(TILE_PIPE_M, TILE_PIPE_FIX, nt & 1)
        tle.dsa.tile_wait_flag(TILE_PIPE_M, TILE_PIPE_FIX, nt & 1)
        cube_fixpipe_s32_deqf16(
            pv_gm_ptr + nt * PV_N,
            c_l0_off,
            PV_N,
            M,
            M,
            512,
            DEQ_BITS_FP16,
        )
        tle.dsa.tile_set_flag(TILE_PIPE_FIX, TILE_PIPE_M, nt & 1)

    tle.dsa.tile_set_flag(TILE_PIPE_MTE1, TILE_PIPE_MTE2, 3)
    tle.dsa.tile_wait_flag(TILE_PIPE_MTE1, TILE_PIPE_MTE2, 3)
    tle.dsa.tile_wait_flag(TILE_PIPE_FIX, TILE_PIPE_M, 0)
    tle.dsa.tile_wait_flag(TILE_PIPE_FIX, TILE_PIPE_M, 1)


@triton.jit
def _cube_pv_single_tail(
    p_gm_ptr,
    pv_gm_ptr,
    v_l1_off,
    tmp_l1_off,
    active_chunks,
    M: tl.constexpr,
):
    PV_N: tl.constexpr = 256 if M <= 64 else 128
    PV_NT: tl.constexpr = 512 // PV_N
    P_CHUNK_BYTES: tl.constexpr = 128 * M

    for ch in range(active_chunks):
        cube_nd2nz_s8(
            p_gm_ptr + ch * (M * 128),
            tmp_l1_off + ch * P_CHUNK_BYTES,
            M,
            128,
            128,
            M,
        )
    tle.dsa.tile_set_flag(TILE_PIPE_MTE2, TILE_PIPE_MTE1, 0)
    tle.dsa.tile_wait_flag(TILE_PIPE_MTE2, TILE_PIPE_MTE1, 0)

    for nt in range(PV_NT):
        for kt in range(active_chunks):
            cube_mmad_l1_s8(
                0,
                tmp_l1_off + kt * P_CHUNK_BYTES,
                v_l1_off + (kt * 16 + nt * (PV_N // 32)) * 4096,
                M,
                128,
                PV_N,
                0,
                tl.where(kt == 0, 1, 0),
                0,
                1,
            )
        tle.dsa.tile_set_flag(TILE_PIPE_M, TILE_PIPE_FIX, 0)
        tle.dsa.tile_wait_flag(TILE_PIPE_M, TILE_PIPE_FIX, 0)
        cube_fixpipe_s32_deqf16(
            pv_gm_ptr + nt * PV_N,
            0,
            PV_N,
            M,
            M,
            512,
            DEQ_BITS_FP16,
        )
        tle.dsa.tile_set_flag(TILE_PIPE_FIX, TILE_PIPE_M, 0)
        tle.dsa.tile_wait_flag(TILE_PIPE_FIX, TILE_PIPE_M, 0)

    tle.dsa.tile_set_flag(TILE_PIPE_MTE1, TILE_PIPE_MTE2, 3)
    tle.dsa.tile_wait_flag(TILE_PIPE_MTE1, TILE_PIPE_MTE2, 3)


@triton.jit
def _cube_pv_dispatch(
    p_gm_ptr,
    pv_gm_ptr,
    v_l1_off,
    tmp_l1_off,
    active_chunks,
    M: tl.constexpr,
    NCHUNKS: tl.constexpr,
):
    if NCHUNKS == 1:
        _cube_pv_single_n(p_gm_ptr, pv_gm_ptr, v_l1_off, tmp_l1_off, M, 1)
    elif active_chunks == NCHUNKS:
        _cube_pv_single_n(p_gm_ptr, pv_gm_ptr, v_l1_off, tmp_l1_off, M, NCHUNKS)
    elif active_chunks == 1:
        _cube_pv_single_n(p_gm_ptr, pv_gm_ptr, v_l1_off, tmp_l1_off, M, 1)
    else:
        if NCHUNKS == 3:
            if active_chunks == 2:
                _cube_pv_single_n(p_gm_ptr, pv_gm_ptr, v_l1_off, tmp_l1_off, M, 2)
            else:
                _cube_pv_single_tail(
                    p_gm_ptr, pv_gm_ptr, v_l1_off, tmp_l1_off, active_chunks, M
                )
        else:
            _cube_pv_single_tail(
                p_gm_ptr, pv_gm_ptr, v_l1_off, tmp_l1_off, active_chunks, M
            )


@triton.jit
def _load_k64(K, raw_id, offs_512, SMALL_CACHE: tl.constexpr):
    if SMALL_CACHE:
        return tl.load(K + raw_id[:, None] * 512 + offs_512[None, :])
    return tl.load(K + raw_id.to(tl.int64)[:, None] * 512 + offs_512[None, :])


@triton.jit
def _load_ks64(KS, raw_id, offs_8, SMALL_CACHE: tl.constexpr):
    if SMALL_CACHE:
        return tl.load(KS + (raw_id & (-8))[:, None] + offs_8[None, :])
    return tl.load(KS + (raw_id.to(tl.int64) & (-8))[:, None] + offs_8[None, :])


@triton.jit
def _load_kr64(KR, raw_id, offs_64, SMALL_CACHE: tl.constexpr):
    if SMALL_CACHE:
        return tl.load(KR + raw_id[:, None] * 64 + offs_64[None, :])
    return tl.load(KR + raw_id.to(tl.int64)[:, None] * 64 + offs_64[None, :])


@triton.jit
def _select_ks_lane(vw, raw_id, offs_8):
    # Inline lane select avoids external @triton_gather calls and improves scheduling.
    return tl.sum(tl.where((raw_id & 7)[:, None] == offs_8[None, :], vw, 0.0), axis=1)


@triton.jit
def _gather_block_masked(
    K,
    KR,
    KS,
    K_ws,
    KR_ws,
    KS_ws,
    k_ws_base,
    kr_ws_base,
    ks_ws_base,
    ws_row_off,
    raw_id,
    valid,
    offs_8,
    offs_64,
    offs_512,
    HAS_ROPE: tl.constexpr,
):
    """Bounds-checked R=64 gather encoding invalid tokens as -inf in KS_ws."""
    safe_id = tl.where(valid, raw_id, 0)
    s64 = safe_id.to(tl.int64)
    k_tile = tl.load(K + s64[:, None] * 512 + offs_512[None, :])
    vw = tl.load(KS + (s64 & (-8))[:, None] + offs_8[None, :])
    tl.store(
        K_ws + k_ws_base + (ws_row_off + offs_64)[:, None] * 512 + offs_512[None, :],
        k_tile,
    )
    sel = _select_ks_lane(vw, safe_id, offs_8)
    tl.store(
        KS_ws + ks_ws_base + ws_row_off + offs_64,
        tl.where(valid, sel, -float("inf")),
    )
    if HAS_ROPE:
        kr_tile = tl.load(KR + s64[:, None] * 64 + offs_64[None, :])
        kr_tile = tl.where(
            valid[:, None],
            kr_tile,
            tl.full((), 0.0, dtype=tl.bfloat16),
        )
        tl.store(
            KR_ws
            + kr_ws_base
            + (ws_row_off + offs_64)[:, None] * 64
            + offs_64[None, :],
            kr_tile,
        )


@triton.jit
def _vec_gather_window(
    K,
    KR,
    KS,
    Indices,
    K_ws,
    KR_ws,
    KS_ws,
    ind_base,
    k_ws_base,
    kr_ws_base,
    ks_ws_base,
    base_pos,
    split_end,
    total_tokens,
    sub_id,
    offs_8,
    offs_64,
    offs_512,
    HAS_ROPE: tl.constexpr,
    NCHUNKS: tl.constexpr,
    SMALL_CACHE: tl.constexpr,
):
    """Gather up to NCHUNKS 128-token chunks split evenly across the 2 AIV subcores.

    Full all-valid windows hoist one min/max bounds check across all chunks and
    double-buffer R=64 K/KS DMA loads against K_ws stores to keep UB lean and
    overlap PIPE_MTE2 with PIPE_MTE3.
    """
    G_TOKENS: tl.constexpr = NCHUNKS * 128
    rem = split_end - base_pos
    sub_off = sub_id * 64
    fast_done = tl.full((), False, dtype=tl.int1)
    if rem >= G_TOKENS:
        i0 = tl.load(Indices + ind_base + base_pos + sub_off + offs_64)
        lo_i = i0
        hi_i = i0
        if NCHUNKS >= 2:
            i1 = tl.load(Indices + ind_base + base_pos + 128 + sub_off + offs_64)
            lo_i = tl.minimum(lo_i, i1)
            hi_i = tl.maximum(hi_i, i1)
        if NCHUNKS >= 3:
            i2 = tl.load(Indices + ind_base + base_pos + 256 + sub_off + offs_64)
            lo_i = tl.minimum(lo_i, i2)
            hi_i = tl.maximum(hi_i, i2)
        if (tl.min(lo_i, axis=0) >= 0) & (tl.max(hi_i, axis=0) < total_tokens):
            k0 = _load_k64(K, i0, offs_512, SMALL_CACHE)
            v0 = _load_ks64(KS, i0, offs_8, SMALL_CACHE)
            tl.store(
                K_ws
                + k_ws_base
                + (sub_off + offs_64)[:, None] * 512
                + offs_512[None, :],
                k0,
            )
            if NCHUNKS >= 2:
                k1 = _load_k64(K, i1, offs_512, SMALL_CACHE)
                tl.store(
                    KS_ws + ks_ws_base + sub_off + offs_64,
                    _select_ks_lane(v0, i0, offs_8),
                )
                v1 = _load_ks64(KS, i1, offs_8, SMALL_CACHE)
                tl.store(
                    K_ws
                    + k_ws_base
                    + (128 + sub_off + offs_64)[:, None] * 512
                    + offs_512[None, :],
                    k1,
                )
                # Keep nested constexpr NCHUNKS inline; helper split bloats IR
                # and triggers BiShengIR UB overflow (+20% on TOPK=640).
                if NCHUNKS >= 3:  # ops-lint: ignore[DEEP_NESTING]
                    k2 = _load_k64(K, i2, offs_512, SMALL_CACHE)
                    tl.store(
                        KS_ws + ks_ws_base + 128 + sub_off + offs_64,
                        _select_ks_lane(v1, i1, offs_8),
                    )
                    v2 = _load_ks64(KS, i2, offs_8, SMALL_CACHE)
                    tl.store(
                        K_ws
                        + k_ws_base
                        + (256 + sub_off + offs_64)[:, None] * 512
                        + offs_512[None, :],
                        k2,
                    )
                    tl.store(
                        KS_ws + ks_ws_base + 256 + sub_off + offs_64,
                        _select_ks_lane(v2, i2, offs_8),
                    )
                else:
                    tl.store(
                        KS_ws + ks_ws_base + 128 + sub_off + offs_64,
                        _select_ks_lane(v1, i1, offs_8),
                    )
            else:
                tl.store(
                    KS_ws + ks_ws_base + sub_off + offs_64,
                    _select_ks_lane(v0, i0, offs_8),
                )
            if HAS_ROPE:
                kr0 = _load_kr64(KR, i0, offs_64, SMALL_CACHE)
                tl.store(
                    KR_ws
                    + kr_ws_base
                    + (sub_off + offs_64)[:, None] * 64
                    + offs_64[None, :],
                    kr0,
                )
                if NCHUNKS >= 2:
                    kr1 = _load_kr64(KR, i1, offs_64, SMALL_CACHE)
                    tl.store(
                        KR_ws
                        + kr_ws_base
                        + (128 + sub_off + offs_64)[:, None] * 64
                        + offs_64[None, :],
                        kr1,
                    )
                if NCHUNKS >= 3:
                    kr2 = _load_kr64(KR, i2, offs_64, SMALL_CACHE)
                    tl.store(
                        KR_ws
                        + kr_ws_base
                        + (256 + sub_off + offs_64)[:, None] * 64
                        + offs_64[None, :],
                        kr2,
                    )
            fast_done = tl.full((), True, dtype=tl.int1)

    if not fast_done:
        active = tl.minimum(NCHUNKS, tl.cdiv(rem, 128))
        for ch in range(0, active):
            half_pos = base_pos + ch * 128 + sub_off
            ws_off = ch * 128 + sub_off
            if half_pos + 64 <= split_end:
                raw64 = tl.load(Indices + ind_base + half_pos + offs_64)
                val64 = (raw64 >= 0) & (raw64 < total_tokens)
                _gather_block_masked(
                    K,
                    KR,
                    KS,
                    K_ws,
                    KR_ws,
                    KS_ws,
                    k_ws_base,
                    kr_ws_base,
                    ks_ws_base,
                    ws_off,
                    raw64,
                    val64,
                    offs_8,
                    offs_64,
                    offs_512,
                    HAS_ROPE,
                )
            elif half_pos < split_end:
                pos = half_pos + offs_64
                in_r = pos < split_end
                raw64 = tl.load(Indices + ind_base + pos, mask=in_r, other=-1)
                val64 = in_r & (raw64 >= 0) & (raw64 < total_tokens)
                _gather_block_masked(
                    K,
                    KR,
                    KS,
                    K_ws,
                    KR_ws,
                    KS_ws,
                    k_ws_base,
                    kr_ws_base,
                    ks_ws_base,
                    ws_off,
                    raw64,
                    val64,
                    offs_8,
                    offs_64,
                    offs_512,
                    HAS_ROPE,
                )
            else:
                if HAS_ROPE:
                    tl.store(
                        KR_ws
                        + kr_ws_base
                        + (ws_off + offs_64)[:, None] * 64
                        + offs_64[None, :],
                        tl.zeros((64, 64), dtype=tl.bfloat16),
                    )
                tl.store(
                    KS_ws + ks_ws_base + ws_off + offs_64,
                    tl.full((64,), -float("inf"), dtype=tl.float32),
                )


@triton.jit
def _gather_chunk_32(
    K,
    KR,
    KS,
    Indices,
    K_ws,
    KR_ws,
    KS_ws,
    ind_off,
    k_ws_base,
    kr_ws_base,
    ks_ws_base,
    ws_off,
    offs_8,
    offs_32,
    offs_64,
    offs_512,
    HAS_ROPE: tl.constexpr,
    SMALL_CACHE: tl.constexpr,
):
    """Stream 64 valid rows as two 32-row (16 KiB K) double-buffered halves."""
    ia = tl.load(Indices + ind_off + offs_32)
    ib = tl.load(Indices + ind_off + 32 + offs_32)
    ka = _load_k64(K, ia, offs_512, SMALL_CACHE)
    va = _load_ks64(KS, ia, offs_8, SMALL_CACHE)
    tl.store(
        K_ws + k_ws_base + (ws_off + offs_32)[:, None] * 512 + offs_512[None, :],
        ka,
    )
    kb = _load_k64(K, ib, offs_512, SMALL_CACHE)
    tl.store(
        KS_ws + ks_ws_base + ws_off + offs_32,
        _select_ks_lane(va, ia, offs_8),
    )
    vb = _load_ks64(KS, ib, offs_8, SMALL_CACHE)
    tl.store(
        K_ws + k_ws_base + (ws_off + 32 + offs_32)[:, None] * 512 + offs_512[None, :],
        kb,
    )
    tl.store(
        KS_ws + ks_ws_base + ws_off + 32 + offs_32,
        _select_ks_lane(vb, ib, offs_8),
    )
    if HAS_ROPE:
        kra = _load_kr64(KR, ia, offs_64, SMALL_CACHE)
        tl.store(
            KR_ws + kr_ws_base + (ws_off + offs_32)[:, None] * 64 + offs_64[None, :],
            kra,
        )
        krb = _load_kr64(KR, ib, offs_64, SMALL_CACHE)
        tl.store(
            KR_ws
            + kr_ws_base
            + (ws_off + 32 + offs_32)[:, None] * 64
            + offs_64[None, :],
            krb,
        )


@triton.jit
def _gather_block_masked_32(
    K,
    KR,
    KS,
    K_ws,
    KR_ws,
    KS_ws,
    k_ws_base,
    kr_ws_base,
    ks_ws_base,
    ws_row_off,
    raw_id,
    valid,
    offs_8,
    offs_32,
    offs_64,
    offs_512,
    HAS_ROPE: tl.constexpr,
):
    """Bounds-checked R=32 gather encoding invalid tokens as -inf in KS_ws."""
    safe_id = tl.where(valid, raw_id, 0)
    s64 = safe_id.to(tl.int64)
    k_tile = tl.load(K + s64[:, None] * 512 + offs_512[None, :])
    vw = tl.load(KS + (s64 & (-8))[:, None] + offs_8[None, :])
    tl.store(
        K_ws + k_ws_base + (ws_row_off + offs_32)[:, None] * 512 + offs_512[None, :],
        k_tile,
    )
    sel = _select_ks_lane(vw, safe_id, offs_8)
    tl.store(
        KS_ws + ks_ws_base + ws_row_off + offs_32,
        tl.where(valid, sel, -float("inf")),
    )
    if HAS_ROPE:
        kr_tile = tl.load(KR + s64[:, None] * 64 + offs_64[None, :])
        kr_tile = tl.where(
            valid[:, None],
            kr_tile,
            tl.full((), 0.0, dtype=tl.bfloat16),
        )
        tl.store(
            KR_ws
            + kr_ws_base
            + (ws_row_off + offs_32)[:, None] * 64
            + offs_64[None, :],
            kr_tile,
        )


@triton.jit
def _vec_gather_window_32(
    K,
    KR,
    KS,
    Indices,
    K_ws,
    KR_ws,
    KS_ws,
    ind_base,
    k_ws_base,
    kr_ws_base,
    ks_ws_base,
    base_pos,
    split_end,
    total_tokens,
    sub_id,
    offs_8,
    offs_32,
    offs_64,
    offs_512,
    HAS_ROPE: tl.constexpr,
    NCHUNKS: tl.constexpr,
    SMALL_CACHE: tl.constexpr,
):
    """32-row streaming AIV gather keeping K UB at 16 KiB/tile for NCHUNKS=3."""
    G_TOKENS: tl.constexpr = NCHUNKS * 128
    rem = split_end - base_pos
    sub_off = sub_id * 64
    fast_done = tl.full((), False, dtype=tl.int1)
    if rem >= G_TOKENS:
        i0 = tl.load(Indices + ind_base + base_pos + sub_off + offs_64)
        lo_i = i0
        hi_i = i0
        if NCHUNKS >= 2:
            i1 = tl.load(Indices + ind_base + base_pos + 128 + sub_off + offs_64)
            lo_i = tl.minimum(lo_i, i1)
            hi_i = tl.maximum(hi_i, i1)
        if NCHUNKS >= 3:
            i2 = tl.load(Indices + ind_base + base_pos + 256 + sub_off + offs_64)
            lo_i = tl.minimum(lo_i, i2)
            hi_i = tl.maximum(hi_i, i2)
        if (tl.min(lo_i, axis=0) >= 0) & (tl.max(hi_i, axis=0) < total_tokens):
            for ch in range(0, NCHUNKS):
                _gather_chunk_32(
                    K,
                    KR,
                    KS,
                    Indices,
                    K_ws,
                    KR_ws,
                    KS_ws,
                    ind_base + base_pos + ch * 128 + sub_off,
                    k_ws_base,
                    kr_ws_base,
                    ks_ws_base,
                    ch * 128 + sub_off,
                    offs_8,
                    offs_32,
                    offs_64,
                    offs_512,
                    HAS_ROPE,
                    SMALL_CACHE,
                )
            fast_done = tl.full((), True, dtype=tl.int1)

    if not fast_done:
        active = tl.minimum(NCHUNKS, tl.cdiv(rem, 128))
        for blk in range(0, active * 2):
            ch = blk >> 1
            h32 = (blk & 1) * 32
            half_pos = base_pos + ch * 128 + sub_off + h32
            ws_off = ch * 128 + sub_off + h32
            if half_pos + 32 <= split_end:
                raw32 = tl.load(Indices + ind_base + half_pos + offs_32)
                val32 = (raw32 >= 0) & (raw32 < total_tokens)
                _gather_block_masked_32(
                    K,
                    KR,
                    KS,
                    K_ws,
                    KR_ws,
                    KS_ws,
                    k_ws_base,
                    kr_ws_base,
                    ks_ws_base,
                    ws_off,
                    raw32,
                    val32,
                    offs_8,
                    offs_32,
                    offs_64,
                    offs_512,
                    HAS_ROPE,
                )
            elif half_pos < split_end:
                pos = half_pos + offs_32
                in_r = pos < split_end
                raw32 = tl.load(Indices + ind_base + pos, mask=in_r, other=-1)
                val32 = in_r & (raw32 >= 0) & (raw32 < total_tokens)
                _gather_block_masked_32(
                    K,
                    KR,
                    KS,
                    K_ws,
                    KR_ws,
                    KS_ws,
                    k_ws_base,
                    kr_ws_base,
                    ks_ws_base,
                    ws_off,
                    raw32,
                    val32,
                    offs_8,
                    offs_32,
                    offs_64,
                    offs_512,
                    HAS_ROPE,
                )
            else:
                if HAS_ROPE:
                    tl.store(
                        KR_ws
                        + kr_ws_base
                        + (ws_off + offs_32)[:, None] * 64
                        + offs_64[None, :],
                        tl.zeros((32, 64), dtype=tl.bfloat16),
                    )
                tl.store(
                    KS_ws + ks_ws_base + ws_off + offs_32,
                    tl.full((32,), -float("inf"), dtype=tl.float32),
                )


@triton.jit
def _sink_output_scale(safe_lse, sink):
    # Compute sigmoid(safe_lse - sink) without inf/inf for +-inf or large sinks.
    diff = sink - safe_lse
    pos = diff > 0.0
    e_pos = tl.exp(tl.where(pos, -diff, 0.0))
    e_neg = tl.exp(tl.where(pos, 0.0, diff))
    sig = tl.where(pos, e_pos / (1.0 + e_pos), 1.0 / (1.0 + e_neg))
    sig = tl.where(sink == float("inf"), 0.0, sig)
    sig = tl.where(sink == -float("inf"), 1.0, sig)
    return sig


@triton.jit(do_not_specialize=["TOTAL_ROWS", "H", "GRID"])
def apply_attn_sink_kernel(Out, Lse, Sink, TOTAL_ROWS, H, GRID):
    """Apply post-attention sink scaling sigmoid(lse - sink) to BF16 outputs."""
    pid = tl.program_id(0).to(tl.int64)
    stride = GRID.to(tl.int64)
    total = TOTAL_ROWS.to(tl.int64)
    h64 = H.to(tl.int64)
    cols = tl.arange(0, 512)
    for idx in range(pid, total, stride):
        lse_v = tl.load(Lse + idx)
        is_empty = lse_v == float("inf")
        safe_lse = tl.where(is_empty, 0.0, lse_v)
        sink_v = tl.load(Sink + (idx % h64))
        scale = _sink_output_scale(safe_lse, sink_v)
        out_f = tl.load(Out + idx * 512 + cols).to(tl.float32)
        tl.store(Out + idx * 512 + cols, (out_f * scale).to(tl.bfloat16))


@triton.jit
def _vec_merge_splits(
    PartOut,
    PartM,
    PartL,
    Out,
    Lse,
    ROWS,
    core,
    sub_id,
    offs_512,
    CORES,
    SPLITS,
    H: tl.constexpr,
):
    al.sync_block_all("all_vector", 0)
    vid = core * 2 + sub_id
    MERGE_H: tl.constexpr = 8 if H >= 16 else H
    MERGE_GROUPS: tl.constexpr = H // MERGE_H
    total_merge = ROWS * MERGE_GROUPS
    offs_mh = tl.arange(0, MERGE_H)
    for mt in tl.range(vid, total_merge, CORES * 2, disable_licm=True):
        m_row = mt // MERGE_GROUPS
        m_h = (mt % MERGE_GROUPS) * MERGE_H
        m_all = tl.full((MERGE_H, 1), -float("inf"), dtype=tl.float32)
        for sp in range(SPLITS):
            ps = (m_row.to(tl.int64) * SPLITS + sp) * H + m_h + offs_mh
            ms = tl.load(PartM + ps)[:, None]
            m_all = tl.maximum(m_all, ms, propagate_nan=tl.PropagateNan.ALL)

        safe_m = tl.where(m_all > -float("inf"), m_all, 0.0)
        denom = tl.zeros((MERGE_H, 1), dtype=tl.float32)
        m_acc = tl.zeros((MERGE_H, 512), dtype=tl.float32)
        for sp in range(SPLITS):
            ps = (m_row.to(tl.int64) * SPLITS + sp) * H + m_h + offs_mh
            ms = tl.load(PartM + ps)[:, None]
            ls = tl.load(PartL + ps)[:, None]
            ws = ls * tl.exp(ms - safe_m)
            denom += ws
            po = tl.load(PartOut + ps[:, None] * 512 + offs_512[None, :]).to(tl.float32)
            m_acc += po * ws

        is_empty = denom <= 0.0
        safe_lse = tl.where(
            is_empty,
            0.0,
            safe_m + tl.log(tl.maximum(denom, 1.0e-30)),
        )
        lse_fin = tl.where(is_empty, float("inf"), safe_lse)
        inv_d = tl.where(is_empty, 0.0, 1.0 / tl.maximum(denom, 1.0e-30))

        out_r = m_row.to(tl.int64) * H + m_h + offs_mh
        tl.store(
            Out + out_r[:, None] * 512 + offs_512[None, :],
            (m_acc * inv_d).to(tl.bfloat16),
        )
        tl.store(Lse + out_r, lse_fin.reshape(MERGE_H))


@triton.jit
def _single_task_bounds(
    TopkLen,
    task_id,
    TOPK,
    SPLITS,
    HAS_TOPK_LEN,
    HEAD_GROUPS: tl.constexpr,
    IS_SPLIT: tl.constexpr,
):
    if IS_SPLIT:
        bt = task_id // SPLITS
        sp = task_id % SPLITS
    else:
        bt = task_id
        sp = 0
    row = bt // HEAD_GROUPS
    head = bt % HEAD_GROUPS
    if HAS_TOPK_LEN != 0:
        req_len = tl.minimum(tl.maximum(tl.load(TopkLen + row), 0), TOPK)
    else:
        req_len = TOPK
    if IS_SPLIT:
        ch_tot = tl.cdiv(req_len, 128)
        s_start = tl.minimum(((ch_tot * sp) // SPLITS) * 128, req_len)
        s_end = tl.minimum(((ch_tot * (sp + 1)) // SPLITS) * 128, req_len)
    else:
        s_start = 0
        s_end = req_len
    return row, head, s_start, s_end


@triton.jit
def _gather_single_chunk_task(
    K,
    KR,
    KS,
    Indices,
    TopkLen,
    K_ws,
    KR_ws,
    KS_ws,
    task_id,
    slot3,
    slot4,
    core,
    sub_id,
    TOTAL_TOKENS,
    TOPK,
    SPLITS,
    HAS_TOPK_LEN,
    offs_8,
    offs_64,
    offs_512,
    HEAD_GROUPS: tl.constexpr,
    IS_SPLIT: tl.constexpr,
    HAS_ROPE: tl.constexpr,
    SMALL_CACHE: tl.constexpr,
):
    if IS_SPLIT:
        bt = task_id // SPLITS
        sp = task_id % SPLITS
    else:
        bt = task_id
        sp = 0
    row = bt // HEAD_GROUPS
    if HAS_TOPK_LEN != 0:
        req_len = tl.minimum(tl.maximum(tl.load(TopkLen + row), 0), TOPK)
    else:
        req_len = TOPK
    if IS_SPLIT:
        ch_tot = tl.cdiv(req_len, 128)
        s_start = tl.minimum(((ch_tot * sp) // SPLITS) * 128, req_len)
        s_end = tl.minimum(((ch_tot * (sp + 1)) // SPLITS) * 128, req_len)
    else:
        s_start = 0
        s_end = req_len

    k_ws_base = (core * 3 + slot3).to(tl.int64) * (128 * 512)
    kr_ws_base = (core * 3 + slot3).to(tl.int64) * (128 * 64)
    ks_ws_base = (core * 4 + slot4).to(tl.int64) * 128
    ws_off = sub_id * 64
    half_pos = s_start + ws_off
    ind_base = row.to(tl.int64) * TOPK
    if half_pos + 64 <= s_end:
        raw64 = tl.load(Indices + ind_base + half_pos + offs_64)
        if (tl.min(raw64, axis=0) >= 0) & (tl.max(raw64, axis=0) < TOTAL_TOKENS):
            k_tile = _load_k64(K, raw64, offs_512, SMALL_CACHE)
            vw = _load_ks64(KS, raw64, offs_8, SMALL_CACHE)
            tl.store(
                K_ws
                + k_ws_base
                + (ws_off + offs_64)[:, None] * 512
                + offs_512[None, :],
                k_tile,
            )
            tl.store(
                KS_ws + ks_ws_base + ws_off + offs_64,
                _select_ks_lane(vw, raw64, offs_8),
            )
            if HAS_ROPE:
                kr_tile = _load_kr64(KR, raw64, offs_64, SMALL_CACHE)
                tl.store(
                    KR_ws
                    + kr_ws_base
                    + (ws_off + offs_64)[:, None] * 64
                    + offs_64[None, :],
                    kr_tile,
                )
        else:
            val64 = (raw64 >= 0) & (raw64 < TOTAL_TOKENS)
            _gather_block_masked(
                K,
                KR,
                KS,
                K_ws,
                KR_ws,
                KS_ws,
                k_ws_base,
                kr_ws_base,
                ks_ws_base,
                ws_off,
                raw64,
                val64,
                offs_8,
                offs_64,
                offs_512,
                HAS_ROPE,
            )
    elif half_pos < s_end:
        pos = half_pos + offs_64
        in_r = pos < s_end
        raw64 = tl.load(Indices + ind_base + pos, mask=in_r, other=-1)
        val64 = in_r & (raw64 >= 0) & (raw64 < TOTAL_TOKENS)
        _gather_block_masked(
            K,
            KR,
            KS,
            K_ws,
            KR_ws,
            KS_ws,
            k_ws_base,
            kr_ws_base,
            ks_ws_base,
            ws_off,
            raw64,
            val64,
            offs_8,
            offs_64,
            offs_512,
            HAS_ROPE,
        )
    else:
        if HAS_ROPE:
            tl.store(
                KR_ws
                + kr_ws_base
                + (ws_off + offs_64)[:, None] * 64
                + offs_64[None, :],
                tl.zeros((64, 64), dtype=tl.bfloat16),
            )
        tl.store(
            KS_ws + ks_ws_base + ws_off + offs_64,
            tl.full((64,), -float("inf"), dtype=tl.float32),
        )


@triton.jit
def _store_single_fast_tile16(
    Out,
    Lse,
    m_buf,
    l_buf,
    step_buf,
    pv,
    row_base,
    buf_row_off,
    offs_r,
    offs_512,
):
    """Store one 16-row single-chunk tile with FP32 LSE and overflow-safe scaling."""
    m_t = tle.dsa.to_tensor(
        tle.dsa.subview(m_buf, [buf_row_off, 0], [16, 1], [1, 1]),
        writable=False,
    )
    l_t = tle.dsa.to_tensor(
        tle.dsa.subview(l_buf, [buf_row_off, 0], [16, 1], [1, 1]),
        writable=False,
    )
    st_f32 = tle.dsa.to_tensor(
        tle.dsa.subview(step_buf, [buf_row_off, 0], [16, 1], [1, 1]),
        writable=False,
    )
    empty = l_t <= 0.0
    lse_val = tl.where(empty, 0.0, m_t + tl.log(tl.maximum(l_t, 1.0e-30)))
    tl.store(
        Lse + row_base + offs_r, tl.where(empty, float("inf"), lse_val).reshape(16)
    )
    if tl.max(st_f32) > 65504.0:
        need_split = st_f32 > 65504.0
        st_lo_h = tl.where(need_split, st_f32 * (1.0 / 4096.0), st_f32).to(tl.float16)
        st_hi_h = tl.where(need_split, 4096.0, 1.0).to(tl.float16)
        scaled = ((pv * st_lo_h) * st_hi_h).to(tl.float32)
    else:
        scaled = (pv * st_f32.to(tl.float16)).to(tl.float32)
    tl.store(
        Out + (row_base + offs_r)[:, None] * 512 + offs_512[None, :],
        tl.where(empty, 0.0, scaled).to(tl.bfloat16),
    )


@triton.jit
def _store_single_chunk_out(
    PV_h,
    PartOut,
    PartM,
    PartL,
    Out,
    Lse,
    m_buf,
    l_buf,
    step_buf,
    task_id,
    slot,
    lo_mask,
    core,
    sub,
    SPLITS,
    offs_r,
    offs_512,
    H: tl.constexpr,
    M: tl.constexpr,
    SUB_M: tl.constexpr,
    ROW_TILE: tl.constexpr,
    NUM_TILES: tl.constexpr,
    HEAD_GROUPS: tl.constexpr,
    IS_SPLIT: tl.constexpr,
):
    if IS_SPLIT:
        bt = task_id // SPLITS
        sp = task_id % SPLITS
    else:
        bt = task_id
        sp = 0
    row = bt // HEAD_GROUPS
    h_sub = (bt % HEAD_GROUPS) * M + sub
    row_base = row.to(tl.int64) * H + h_sub
    slot_idx = (core * 2 + slot).to(tl.int64)
    pv_hi_base = slot_idx * (2 * M * 512) + sub * 512
    pv_lo_base = pv_hi_base + M * 512

    FAST_32: tl.constexpr = (not IS_SPLIT) and (M == 64)
    done_fast = tl.full((), False, dtype=tl.int1)
    if FAST_32:
        if lo_mask == 0:
            pv0 = tl.load(PV_h + pv_hi_base + offs_r[:, None] * 512 + offs_512[None, :])
            pv1 = tl.load(
                PV_h + pv_hi_base + (16 + offs_r)[:, None] * 512 + offs_512[None, :]
            )
            _store_single_fast_tile16(
                Out,
                Lse,
                m_buf,
                l_buf,
                step_buf,
                pv0,
                row_base,
                slot * SUB_M,
                offs_r,
                offs_512,
            )
            _store_single_fast_tile16(
                Out,
                Lse,
                m_buf,
                l_buf,
                step_buf,
                pv1,
                row_base + 16,
                slot * SUB_M + 16,
                offs_r,
                offs_512,
            )
            done_fast = tl.full((), True, dtype=tl.int1)

    if not done_fast:
        for t in range(NUM_TILES):
            t_off = t * ROW_TILE
            has_lo = (lo_mask >> t) & 1
            m_t = tle.dsa.to_tensor(
                tle.dsa.subview(
                    m_buf, [slot * SUB_M + t_off, 0], [ROW_TILE, 1], [1, 1]
                ),
                writable=False,
            )
            l_t = tle.dsa.to_tensor(
                tle.dsa.subview(
                    l_buf, [slot * SUB_M + t_off, 0], [ROW_TILE, 1], [1, 1]
                ),
                writable=False,
            )
            st_f32 = tle.dsa.to_tensor(
                tle.dsa.subview(
                    step_buf, [slot * SUB_M + t_off, 0], [ROW_TILE, 1], [1, 1]
                ),
                writable=False,
            )
            pv_off = (t_off + offs_r)[:, None] * 512 + offs_512[None, :]
            if has_lo != 0:
                upd_h = tl.load(PV_h + pv_hi_base + pv_off) + tl.load(
                    PV_h + pv_lo_base + pv_off
                ) * tl.full((), 1.0 / 127.0, dtype=tl.float16)
            else:
                upd_h = tl.load(PV_h + pv_hi_base + pv_off)
            if tl.max(st_f32) > 65504.0:
                need_split = st_f32 > 65504.0
                st_lo_h = tl.where(need_split, st_f32 * (1.0 / 4096.0), st_f32).to(
                    tl.float16
                )
                st_hi_h = tl.where(need_split, 4096.0, 1.0).to(tl.float16)
                acc_fin_h = (upd_h * st_lo_h) * st_hi_h
            else:
                acc_fin_h = upd_h * st_f32.to(tl.float16)
            acc_fin_f32 = acc_fin_h.to(tl.float32)
            is_empty = l_t <= 0.0

            if IS_SPLIT:
                ps_base = (row.to(tl.int64) * SPLITS + sp) * H + h_sub + t_off
                tl.store(
                    PartM + ps_base + offs_r,
                    tl.where(is_empty, -float("inf"), m_t).reshape(ROW_TILE),
                )
                tl.store(
                    PartL + ps_base + offs_r,
                    tl.where(is_empty, 0.0, l_t).reshape(ROW_TILE),
                )
                tl.store(
                    PartOut + (ps_base + offs_r)[:, None] * 512 + offs_512[None, :],
                    tl.where(is_empty, tl.full((), 0.0, dtype=tl.float16), acc_fin_h),
                )
            else:
                safe_lse = tl.where(
                    is_empty, 0.0, m_t + tl.log(tl.maximum(l_t, 1.0e-30))
                )
                lse_t = tl.where(is_empty, float("inf"), safe_lse)
                r_idx = row_base + t_off + offs_r
                tl.store(Lse + r_idx, lse_t.reshape(ROW_TILE))
                out_f = tl.where(is_empty, 0.0, acc_fin_f32)
                tl.store(
                    Out + r_idx[:, None] * 512 + offs_512[None, :],
                    out_f.to(tl.bfloat16),
                )


@triton.jit
def _load_n2_indices_checked(
    Indices,
    n2_row,
    TOPK,
    ws_off_n2,
    offs_64,
    TOTAL_TOKENS,
    can_il,
):
    i_n2 = tl.zeros((64,), dtype=tl.int32)
    ok = tl.full((), False, dtype=tl.int1)
    if can_il:
        i_n2 = tl.load(Indices + n2_row.to(tl.int64) * TOPK + ws_off_n2 + offs_64)
        ok = (tl.min(i_n2, axis=0) >= 0) & (tl.max(i_n2, axis=0) < TOTAL_TOKENS)
    return i_n2, ok


@triton.jit
def _single_chunk_interleaved_softmax(
    K,
    KR,
    KS,
    K_ws,
    KR_ws,
    KS_ws,
    C,
    R,
    P,
    PV_h,
    Flags,
    Out,
    Lse,
    qs_buf,
    m_buf,
    l_buf,
    step_buf,
    i_n2,
    ks_raw,
    ks_max_s,
    c_sub_base,
    p_hi_base,
    p_lo_base,
    v_f_off,
    v_slot,
    v_prev,
    v_k3_n2,
    vi,
    prev_lo_mask,
    core,
    sub,
    ws_off_n2,
    CORES,
    offs_8,
    offs_64,
    offs_128,
    offs_512,
    offs_r,
    offs_sub,
    H: tl.constexpr,
    M: tl.constexpr,
    SUB_M: tl.constexpr,
    HEAD_GROUPS: tl.constexpr,
    HAS_ROPE: tl.constexpr,
    SMALL_CACHE: tl.constexpr,
):
    """Overlap Gather(vi+2) with 32-row Softmax(vi) AND PV_h(vi-1) load with K_ws(vi+2) store."""
    ks_inv_max = 127.0 / tl.maximum(
        ks_max_s, 1.0e-30, propagate_nan=tl.PropagateNan.ALL
    )
    ks_s0 = (ks_raw * ks_inv_max).to(tl.float16)
    qs_all = tle.dsa.to_tensor(qs_buf, writable=False)

    rc_all = c_sub_base + offs_sub[:, None] * 128
    c_all = tl.load(C + rc_all + offs_128[None, :])
    if HAS_ROPE:
        r_all = tl.load(R + rc_all + offs_128[None, :])

    # Issue Gather(vi+2) loads before Softmax(vi) compute so PIPE_MTE2 overlaps PIPE_V.
    k_n2 = _load_k64(K, i_n2, offs_512, SMALL_CACHE)
    v_n2 = _load_ks64(KS, i_n2, offs_8, SMALL_CACHE)
    if HAS_ROPE:
        kr_n2 = _load_kr64(KR, i_n2, offs_64, SMALL_CACHE)

    s_all = (
        (c_all.to(tl.float32) + r_all) * (qs_all * ks_raw)
        if HAS_ROPE
        else c_all.to(tl.float32) * (qs_all * ks_raw)
    )
    m_all = tl.max(s_all, axis=1, keep_dims=True)
    wf = tl.exp(s_all - m_all)
    p_all = _quantize_s8_rint_f16(wf.to(tl.float16) * ks_s0)
    l_all = tl.sum(wf, axis=1, keep_dims=True)
    st_all = (ks_max_s * (DEQ_INV_SCALE_FP16 / 127.0)) / tl.maximum(
        l_all, 1.0e-30, propagate_nan=tl.PropagateNan.ALL
    )

    rp_all = offs_sub[:, None] * 128
    tl.store(P + p_hi_base + rp_all + offs_128[None, :], p_all)

    sub_lo_mask = tl.full((), 0, dtype=tl.int32)
    if tl.min(l_all) < FAST_L_SUM_THRESHOLD:
        sub_lo_mask = tl.full((), 3, dtype=tl.int32)
        rf = wf * ks_raw
        pk = tl.max(tl.abs(rf), axis=1, keep_dims=True)
        inv_pk = tl.where(pk > 0.0, 127.0 / tl.maximum(pk, 1.0e-30), 0.0)
        st_all = (pk * (DEQ_INV_SCALE_FP16 / 127.0)) / tl.maximum(
            l_all, 1.0e-30, propagate_nan=tl.PropagateNan.ALL
        )
        qf = rf * inv_pk
        qh = _quantize_s8_rint(qf)
        tl.store(P + p_hi_base + rp_all + offs_128[None, :], qh)
        tl.store(
            P + p_lo_base + rp_all + offs_128[None, :],
            _quantize_s8_rint((qf - qh.to(tl.float32)) * 127.0),
        )

    # Wake Cube PV(vi) immediately before writing 32 KB K_ws(vi+2).
    sub_need_lo = tl.where(sub_lo_mask != 0, 1, 0).to(tl.int32)
    tl.store(Flags + v_f_off + offs_8, tl.zeros((8,), dtype=tl.int32) + sub_need_lo)
    _sync_vc_p(v_slot, False)

    # Overlap PV_h(vi-1) MTE2 load with K_ws(vi+2) MTE3 store when prior task is fast-path.
    overlap_prev = (vi > 0) & (prev_lo_mask == 0)
    kn2_base = (core * 3 + v_k3_n2).to(tl.int64) * (128 * 512)
    ksn2_base = (core * 4 + ((vi + 2) & 3)).to(tl.int64) * 128
    ks_n2_sel = _select_ks_lane(v_n2, i_n2, offs_8)
    if overlap_prev:
        _sync_cv(v_prev, 2, True)
        p_idx = (core * 2 + v_prev).to(tl.int64)
        p_pv_base = p_idx * (2 * M * 512) + sub * 512
        pv0 = tl.load(PV_h + p_pv_base + offs_r[:, None] * 512 + offs_512[None, :])
        tl.store(
            K_ws + kn2_base + (ws_off_n2 + offs_64)[:, None] * 512 + offs_512[None, :],
            k_n2,
        )
        tl.store(KS_ws + ksn2_base + ws_off_n2 + offs_64, ks_n2_sel)
        if HAS_ROPE:
            krn2_base = (core * 3 + v_k3_n2).to(tl.int64) * (128 * 64)
            tl.store(
                KR_ws
                + krn2_base
                + (ws_off_n2 + offs_64)[:, None] * 64
                + offs_64[None, :],
                kr_n2,
            )
        _sync_vc_g3(v_k3_n2, False)

        pv1 = tl.load(
            PV_h + p_pv_base + (16 + offs_r)[:, None] * 512 + offs_512[None, :]
        )
        p_task = core + (vi - 1) * CORES
        p_row = p_task // HEAD_GROUPS
        p_h_sub = (p_task % HEAD_GROUPS) * M + sub
        p_row_base = p_row.to(tl.int64) * H + p_h_sub
        _store_single_fast_tile16(
            Out,
            Lse,
            m_buf,
            l_buf,
            step_buf,
            pv0,
            p_row_base,
            v_prev * SUB_M,
            offs_r,
            offs_512,
        )
        _store_single_fast_tile16(
            Out,
            Lse,
            m_buf,
            l_buf,
            step_buf,
            pv1,
            p_row_base + 16,
            v_prev * SUB_M + 16,
            offs_r,
            offs_512,
        )
    else:
        tl.store(
            K_ws + kn2_base + (ws_off_n2 + offs_64)[:, None] * 512 + offs_512[None, :],
            k_n2,
        )
        tl.store(KS_ws + ksn2_base + ws_off_n2 + offs_64, ks_n2_sel)
        if HAS_ROPE:
            krn2_base = (core * 3 + v_k3_n2).to(tl.int64) * (128 * 64)
            tl.store(
                KR_ws
                + krn2_base
                + (ws_off_n2 + offs_64)[:, None] * 64
                + offs_64[None, :],
                kr_n2,
            )
        _sync_vc_g3(v_k3_n2, False)

    tle.dsa.to_buffer(
        m_all,
        bind_buffer=tle.dsa.subview(m_buf, [v_slot * SUB_M, 0], [SUB_M, 1], [1, 1]),
    )
    tle.dsa.to_buffer(
        l_all,
        bind_buffer=tle.dsa.subview(l_buf, [v_slot * SUB_M, 0], [SUB_M, 1], [1, 1]),
    )
    tle.dsa.to_buffer(
        st_all,
        bind_buffer=tle.dsa.subview(step_buf, [v_slot * SUB_M, 0], [SUB_M, 1], [1, 1]),
    )
    return sub_lo_mask, overlap_prev


@triton.jit
def _single_chunk_fallback_softmax(
    C,
    R,
    P,
    qs_buf,
    m_buf,
    l_buf,
    step_buf,
    ks_raw,
    ks_pos,
    ks_max_s,
    all_valid,
    ks_outlier,
    c_sub_base,
    p_hi_base,
    p_lo_base,
    v_slot,
    offs_r,
    offs_128,
    SUB_M: tl.constexpr,
    ROW_TILE: tl.constexpr,
    NUM_TILES: tl.constexpr,
    HAS_ROPE: tl.constexpr,
):
    sub_lo_mask = tl.full((), 0, dtype=tl.int32)
    if all_valid & (not ks_outlier):
        ks_inv_max = 127.0 / tl.maximum(
            ks_max_s, 1.0e-30, propagate_nan=tl.PropagateNan.ALL
        )
        ks_s0 = (ks_raw * ks_inv_max).to(tl.float16)
        for t in range(NUM_TILES):
            t_off = t * ROW_TILE
            qs_t = tle.dsa.to_tensor(
                tle.dsa.subview(qs_buf, [t_off, 0], [ROW_TILE, 1], [1, 1]),
                writable=False,
            )
            rc = c_sub_base + (t_off + offs_r)[:, None] * 128
            c0 = tl.load(C + rc + offs_128[None, :]).to(tl.float32)
            if HAS_ROPE:
                c0 = c0 + tl.load(R + rc + offs_128[None, :])
            s0 = c0 * (qs_t * ks_raw)
            m_loc = tl.max(s0, axis=1, keep_dims=True)
            wf = tl.exp(s0 - m_loc)
            rp = (t_off + offs_r)[:, None] * 128
            tl.store(
                P + p_hi_base + rp + offs_128[None, :],
                _quantize_s8_rint_f16(wf.to(tl.float16) * ks_s0),
            )
            l_loc = tl.sum(wf, axis=1, keep_dims=True)
            step_t = (ks_max_s * (DEQ_INV_SCALE_FP16 / 127.0)) / tl.maximum(
                l_loc, 1.0e-30, propagate_nan=tl.PropagateNan.ALL
            )
            if tl.min(l_loc) < FAST_L_SUM_THRESHOLD:
                sub_lo_mask = sub_lo_mask | (1 << t)
                rf = wf * ks_raw
                pk = tl.max(tl.abs(rf), axis=1, keep_dims=True)
                inv_pk = tl.where(pk > 0.0, 127.0 / tl.maximum(pk, 1.0e-30), 0.0)
                step_t = (pk * (DEQ_INV_SCALE_FP16 / 127.0)) / tl.maximum(
                    l_loc, 1.0e-30, propagate_nan=tl.PropagateNan.ALL
                )
                qf = rf * inv_pk
                qh = _quantize_s8_rint(qf)
                tl.store(P + p_hi_base + rp + offs_128[None, :], qh)
                tl.store(
                    P + p_lo_base + rp + offs_128[None, :],
                    _quantize_s8_rint((qf - qh.to(tl.float32)) * 127.0),
                )
            tle.dsa.to_buffer(
                m_loc,
                bind_buffer=tle.dsa.subview(
                    m_buf, [v_slot * SUB_M + t_off, 0], [ROW_TILE, 1], [1, 1]
                ),
            )
            tle.dsa.to_buffer(
                l_loc,
                bind_buffer=tle.dsa.subview(
                    l_buf, [v_slot * SUB_M + t_off, 0], [ROW_TILE, 1], [1, 1]
                ),
            )
            tle.dsa.to_buffer(
                step_t,
                bind_buffer=tle.dsa.subview(
                    step_buf, [v_slot * SUB_M + t_off, 0], [ROW_TILE, 1], [1, 1]
                ),
            )
    else:
        v0 = ks_raw > -float("inf")
        for t in range(NUM_TILES):
            t_off = t * ROW_TILE
            qs_t = tle.dsa.to_tensor(
                tle.dsa.subview(qs_buf, [t_off, 0], [ROW_TILE, 1], [1, 1]),
                writable=False,
            )
            rc = c_sub_base + (t_off + offs_r)[:, None] * 128
            c0 = tl.load(C + rc + offs_128[None, :]).to(tl.float32)
            if HAS_ROPE:
                c0 = c0 + tl.load(R + rc + offs_128[None, :])
            s0 = tl.where(v0, c0 * (qs_t * ks_pos), -float("inf"))
            m_loc = tl.max(s0, axis=1, keep_dims=True)
            safe_m = tl.where(m_loc > -float("inf"), m_loc, 0.0)
            wf = tl.exp(s0 - safe_m)
            rf = wf * ks_pos
            l_loc = tl.sum(wf, axis=1, keep_dims=True)
            has_any = tl.max(l_loc) > 0.0
            need_t = has_any & (
                ks_outlier
                | (tl.min(l_loc) < FAST_L_SUM_THRESHOLD)
                | (tl.max(l_loc) <= 64.0)
            )
            sub_lo_mask = sub_lo_mask | (tl.where(need_t, 1, 0).to(tl.int32) << t)
            pk = tl.max(tl.abs(rf), axis=1, keep_dims=True)
            inv_pk = tl.where(pk > 0.0, 127.0 / tl.maximum(pk, 1.0e-30), 0.0)
            inv_l = tl.where(l_loc > 0.0, 1.0 / tl.maximum(l_loc, 1.0e-30), 0.0)
            step_t = (pk * (DEQ_INV_SCALE_FP16 / 127.0)) * inv_l
            rp = (t_off + offs_r)[:, None] * 128
            qf = rf * inv_pk
            qh = _quantize_s8_rint(qf)
            tl.store(P + p_hi_base + rp + offs_128[None, :], qh)
            if need_t:
                tl.store(
                    P + p_lo_base + rp + offs_128[None, :],
                    _quantize_s8_rint((qf - qh.to(tl.float32)) * 127.0),
                )
            tle.dsa.to_buffer(
                m_loc,
                bind_buffer=tle.dsa.subview(
                    m_buf, [v_slot * SUB_M + t_off, 0], [ROW_TILE, 1], [1, 1]
                ),
            )
            tle.dsa.to_buffer(
                l_loc,
                bind_buffer=tle.dsa.subview(
                    l_buf, [v_slot * SUB_M + t_off, 0], [ROW_TILE, 1], [1, 1]
                ),
            )
            tle.dsa.to_buffer(
                step_t,
                bind_buffer=tle.dsa.subview(
                    step_buf, [v_slot * SUB_M + t_off, 0], [ROW_TILE, 1], [1, 1]
                ),
            )
    return sub_lo_mask


@triton.jit(
    do_not_specialize=[
        "ROWS",
        "TOTAL_TOKENS",
        "TOPK",
        "MAX_STEPS_PER_CORE",
        "CORES",
        "SCALE",
        "SPLITS",
        "HAS_TOPK_LEN",
    ]
)
def sparse_single_chunk_pipeline(
    Q,
    QR,
    K,
    KR,
    QS,
    KS,
    Indices,
    TopkLen,
    K_ws,
    KR_ws,
    KS_ws,
    C,
    R,
    P,
    PV_h,
    Flags,
    PartOut,
    PartM,
    PartL,
    Out,
    Lse,
    ROWS,
    TOTAL_TOKENS,
    TOPK,
    MAX_STEPS_PER_CORE,
    CORES,
    SCALE,
    H: tl.constexpr,
    M: tl.constexpr,
    SPLITS,
    IS_SPLIT: tl.constexpr,
    HAS_ROPE: tl.constexpr,
    HAS_TOPK_LEN,
    SMALL_CACHE: tl.constexpr,
):
    """Cross-task pipeline for single-chunk tasks (<= 128 tokens/split)."""
    HEAD_GROUPS: tl.constexpr = H // M
    SUB_M: tl.constexpr = M // 2
    ROW_TILE: tl.constexpr = 16 if SUB_M >= 16 else 8
    NUM_TILES: tl.constexpr = SUB_M // ROW_TILE
    INTERLEAVE: tl.constexpr = (M == 64) and (not IS_SPLIT)

    core = tl.program_id(0)
    total_tasks = ROWS * HEAD_GROUPS * SPLITS
    n_my = tl.cdiv(tl.maximum(total_tasks - core, 0), CORES)
    flag_core_base = core.to(tl.int64) * MAX_STEPS_PER_CORE.to(tl.int64)

    with al.scope(core_mode="cube"):
        ensure_cube_mix_mode(Q, C)
        k0_l1_off: tl.constexpr = 0
        k1_l1_off: tl.constexpr = 65536
        q_l1_off: tl.constexpr = 2 * 65536
        qr_l1_off: tl.constexpr = q_l1_off + 512 * M
        tmp_l1_off: tl.constexpr = qr_l1_off + (128 * M if HAS_ROPE else 0)

        if n_my > 0:
            ct0 = core
            c_row0, c_head0, c_s0, c_e0 = _single_task_bounds(
                TopkLen, ct0, TOPK, SPLITS, HAS_TOPK_LEN, HEAD_GROUPS, IS_SPLIT
            )
            _cube_load_q(
                Q,
                QR,
                q_l1_off,
                qr_l1_off,
                c_row0.to(tl.int64) * H + c_head0 * M,
                M,
                HAS_ROPE,
            )
            cs0 = (core * 2).to(tl.int64)
            _sync_vc_g3(0, True)
            ck0 = (core * 3).to(tl.int64)
            _cube_qk_window_n(
                q_l1_off,
                qr_l1_off,
                k0_l1_off,
                tmp_l1_off,
                K_ws,
                KR_ws,
                C,
                R,
                ck0 * (128 * 512),
                ck0 * (128 * 64),
                cs0 * (M * 128),
                M,
                HAS_ROPE,
                1,
            )
            _sync_cv(0, 0, False)

            c_k3_n = tl.full((), 1, dtype=tl.int32)
            for ci in tl.range(0, n_my, disable_licm=True):
                c_slot = ci & 1
                if ci + 1 < n_my:
                    c_nxt = 1 - c_slot
                    ctn = core + (ci + 1) * CORES
                    c_rown, c_headn, c_sn, c_en = _single_task_bounds(
                        TopkLen, ctn, TOPK, SPLITS, HAS_TOPK_LEN, HEAD_GROUPS, IS_SPLIT
                    )
                    _cube_load_q(
                        Q,
                        QR,
                        q_l1_off,
                        qr_l1_off,
                        c_rown.to(tl.int64) * H + c_headn * M,
                        M,
                        HAS_ROPE,
                    )
                    csn = (core * 2 + c_nxt).to(tl.int64)
                    k_nxt_off = tl.where(c_slot == 0, k1_l1_off, k0_l1_off)
                    _sync_vc_g3(c_k3_n, True)
                    ckn = (core * 3 + c_k3_n).to(tl.int64)
                    _cube_qk_window_n(
                        q_l1_off,
                        qr_l1_off,
                        k_nxt_off,
                        tmp_l1_off,
                        K_ws,
                        KR_ws,
                        C,
                        R,
                        ckn * (128 * 512),
                        ckn * (128 * 64),
                        csn * (M * 128),
                        M,
                        HAS_ROPE,
                        1,
                    )
                    c_k3_n = tl.where(c_k3_n == 2, 0, c_k3_n + 1)
                    _sync_cv(c_nxt, 0, False)

                _sync_vc_p(c_slot, True)
                c_f_off = (flag_core_base + ci) * FLAG_SLOT_I32
                f0 = tl.load(Flags + c_f_off)
                f1 = tl.load(Flags + c_f_off + FLAG_SUB_I32)
                need_lo = (f0 | f1) != 0
                csi = (core * 2 + c_slot).to(tl.int64)
                p_hi_ptr = P + csi * (2 * M * 128)
                p_lo_ptr = p_hi_ptr + M * 128
                pv_hi_ptr = PV_h + csi * (2 * M * 512)
                pv_lo_ptr = pv_hi_ptr + M * 512
                k_cur_off = tl.where(c_slot == 0, k0_l1_off, k1_l1_off)
                _cube_pv_single_n(p_hi_ptr, pv_hi_ptr, k_cur_off, tmp_l1_off, M, 1)
                if need_lo:
                    _cube_pv_single_n(p_lo_ptr, pv_lo_ptr, k_cur_off, tmp_l1_off, M, 1)
                _sync_cv(c_slot, 2, False)

            al.sync_block_wait("vector", "cube", 6, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)

    with al.scope(core_mode="vector"):
        sub_id = al.sub_vec_id()
        sub = sub_id * SUB_M
        offs_8 = tl.arange(0, 8)
        offs_64 = tl.arange(0, 64)
        offs_128 = tl.arange(0, 128)
        offs_512 = tl.arange(0, 512)
        offs_r = tl.arange(0, ROW_TILE)
        offs_sub = tl.arange(0, SUB_M)

        # Keep step_buf in FP32 so large k_scale never overflows FP16.
        qs_buf = tle.dsa.alloc([SUB_M, 1], tl.float32, tle.dsa.ascend.UB)
        m_buf = tle.dsa.alloc([2 * SUB_M, 1], tl.float32, tle.dsa.ascend.UB)
        l_buf = tle.dsa.alloc([2 * SUB_M, 1], tl.float32, tle.dsa.ascend.UB)
        step_buf = tle.dsa.alloc([2 * SUB_M, 1], tl.float32, tle.dsa.ascend.UB)

        if n_my > 0:
            _gather_single_chunk_task(
                K,
                KR,
                KS,
                Indices,
                TopkLen,
                K_ws,
                KR_ws,
                KS_ws,
                core,
                0,
                0,
                core,
                sub_id,
                TOTAL_TOKENS,
                TOPK,
                SPLITS,
                HAS_TOPK_LEN,
                offs_8,
                offs_64,
                offs_512,
                HEAD_GROUPS,
                IS_SPLIT,
                HAS_ROPE,
                SMALL_CACHE,
            )
            _sync_vc_g3(0, False)
            if n_my > 1:
                _gather_single_chunk_task(
                    K,
                    KR,
                    KS,
                    Indices,
                    TopkLen,
                    K_ws,
                    KR_ws,
                    KS_ws,
                    core + CORES,
                    1,
                    1,
                    core,
                    sub_id,
                    TOTAL_TOKENS,
                    TOPK,
                    SPLITS,
                    HAS_TOPK_LEN,
                    offs_8,
                    offs_64,
                    offs_512,
                    HEAD_GROUPS,
                    IS_SPLIT,
                    HAS_ROPE,
                    SMALL_CACHE,
                )
                _sync_vc_g3(1, False)

            prev_lo_mask = tl.full((), 0, dtype=tl.int32)
            v_k3_n2 = tl.full((), 2, dtype=tl.int32)
            for vi in tl.range(0, n_my, disable_licm=True):
                v_slot = vi & 1
                v_prev = 1 - v_slot
                v_slot4 = vi & 3
                v_task = core + vi * CORES
                has_nxt2 = vi + 2 < n_my

                v_row, v_head, v_s_start, v_s_end = _single_task_bounds(
                    TopkLen, v_task, TOPK, SPLITS, HAS_TOPK_LEN, HEAD_GROUPS, IS_SPLIT
                )
                v_h_sub = v_head * M + sub
                qs_all = (
                    tl.load(QS + v_row.to(tl.int64) * H + v_h_sub + offs_sub) * SCALE
                )
                tle.dsa.to_buffer(qs_all.reshape(SUB_M, 1), bind_buffer=qs_buf)

                _sync_cv(v_slot, 0, True)
                ks_raw = tl.load(
                    KS_ws + (core * 4 + v_slot4).to(tl.int64) * 128 + offs_128
                )[None, :]
                ks_pos = tl.where(ks_raw > -float("inf"), ks_raw, 0.0)
                ks_abs = tl.abs(ks_pos)
                ks_max_s = tl.max(ks_abs)
                ks_sum_s = tl.sum(ks_abs)
                all_valid = tl.min(ks_raw) > -float("inf")
                ks_outlier = (ks_max_s * 128.0) > (4.0 * ks_sum_s)

                vsi = (core * 2 + v_slot).to(tl.int64)
                c_sub_base = vsi * (M * 128) + sub * 128
                p_hi_base = vsi * (2 * M * 128) + sub * 128
                p_lo_base = p_hi_base + M * 128
                v_f_off = (flag_core_base + vi) * FLAG_SLOT_I32 + sub_id * FLAG_SUB_I32
                sub_lo_mask = tl.full((), 0, dtype=tl.int32)
                gathered_nxt2 = tl.full((), False, dtype=tl.int1)
                softmax_done = tl.full((), False, dtype=tl.int1)
                prev_out_done = tl.full((), False, dtype=tl.int1)

                if INTERLEAVE:
                    ws_off_n2 = sub_id * 64
                    can_il = (
                        (HAS_TOPK_LEN == 0)
                        & all_valid
                        & (not ks_outlier)
                        & has_nxt2
                        & (ws_off_n2 + 64 <= TOPK)
                    )
                    n2_task = core + (vi + 2) * CORES
                    n2_row = n2_task // HEAD_GROUPS
                    i_n2, il_ok = _load_n2_indices_checked(
                        Indices,
                        n2_row,
                        TOPK,
                        ws_off_n2,
                        offs_64,
                        TOTAL_TOKENS,
                        can_il,
                    )
                    if il_ok:
                        sub_lo_mask, prev_out_done = _single_chunk_interleaved_softmax(
                            K,
                            KR,
                            KS,
                            K_ws,
                            KR_ws,
                            KS_ws,
                            C,
                            R,
                            P,
                            PV_h,
                            Flags,
                            Out,
                            Lse,
                            qs_buf,
                            m_buf,
                            l_buf,
                            step_buf,
                            i_n2,
                            ks_raw,
                            ks_max_s,
                            c_sub_base,
                            p_hi_base,
                            p_lo_base,
                            v_f_off,
                            v_slot,
                            v_prev,
                            v_k3_n2,
                            vi,
                            prev_lo_mask,
                            core,
                            sub,
                            ws_off_n2,
                            CORES,
                            offs_8,
                            offs_64,
                            offs_128,
                            offs_512,
                            offs_r,
                            offs_sub,
                            H,
                            M,
                            SUB_M,
                            HEAD_GROUPS,
                            HAS_ROPE,
                            SMALL_CACHE,
                        )
                        gathered_nxt2 = tl.full((), True, dtype=tl.int1)
                        softmax_done = tl.full((), True, dtype=tl.int1)

                if not softmax_done:
                    sub_lo_mask = _single_chunk_fallback_softmax(
                        C,
                        R,
                        P,
                        qs_buf,
                        m_buf,
                        l_buf,
                        step_buf,
                        ks_raw,
                        ks_pos,
                        ks_max_s,
                        all_valid,
                        ks_outlier,
                        c_sub_base,
                        p_hi_base,
                        p_lo_base,
                        v_slot,
                        offs_r,
                        offs_128,
                        SUB_M,
                        ROW_TILE,
                        NUM_TILES,
                        HAS_ROPE,
                    )
                    sub_need_lo = tl.where(sub_lo_mask != 0, 1, 0).to(tl.int32)
                    tl.store(
                        Flags + v_f_off + offs_8,
                        tl.zeros((8,), dtype=tl.int32) + sub_need_lo,
                    )
                    _sync_vc_p(v_slot, False)

                if (vi > 0) & (not prev_out_done):
                    _sync_cv(v_prev, 2, True)
                    _store_single_chunk_out(
                        PV_h,
                        PartOut,
                        PartM,
                        PartL,
                        Out,
                        Lse,
                        m_buf,
                        l_buf,
                        step_buf,
                        core + (vi - 1) * CORES,
                        v_prev,
                        prev_lo_mask,
                        core,
                        sub,
                        SPLITS,
                        offs_r,
                        offs_512,
                        H,
                        M,
                        SUB_M,
                        ROW_TILE,
                        NUM_TILES,
                        HEAD_GROUPS,
                        IS_SPLIT,
                    )

                if has_nxt2 & (not gathered_nxt2):
                    _gather_single_chunk_task(
                        K,
                        KR,
                        KS,
                        Indices,
                        TopkLen,
                        K_ws,
                        KR_ws,
                        KS_ws,
                        core + (vi + 2) * CORES,
                        v_k3_n2,
                        (vi + 2) & 3,
                        core,
                        sub_id,
                        TOTAL_TOKENS,
                        TOPK,
                        SPLITS,
                        HAS_TOPK_LEN,
                        offs_8,
                        offs_64,
                        offs_512,
                        HEAD_GROUPS,
                        IS_SPLIT,
                        HAS_ROPE,
                        SMALL_CACHE,
                    )
                    _sync_vc_g3(v_k3_n2, False)
                if has_nxt2:
                    v_k3_n2 = tl.where(v_k3_n2 == 2, 0, v_k3_n2 + 1)

                prev_lo_mask = sub_lo_mask

            last = (n_my - 1) & 1
            _sync_cv(last, 2, True)
            _store_single_chunk_out(
                PV_h,
                PartOut,
                PartM,
                PartL,
                Out,
                Lse,
                m_buf,
                l_buf,
                step_buf,
                core + (n_my - 1) * CORES,
                last,
                prev_lo_mask,
                core,
                sub,
                SPLITS,
                offs_r,
                offs_512,
                H,
                M,
                SUB_M,
                ROW_TILE,
                NUM_TILES,
                HEAD_GROUPS,
                IS_SPLIT,
            )
            al.sync_block_set("vector", "cube", 6, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)

        if IS_SPLIT:
            _vec_merge_splits(
                PartOut,
                PartM,
                PartL,
                Out,
                Lse,
                ROWS,
                core,
                sub_id,
                offs_512,
                CORES,
                SPLITS,
                H,
            )


__all__ = [
    "apply_attn_sink_kernel",
    "empty_sparse_kernel",
    "get_sparse_scratch",
    "launch_sparse",
    "sparse_single_chunk_pipeline",
    "sparse_window_pipeline",
]


@triton.jit
def _interleaved_fast_tile(
    K,
    KR,
    KS,
    Indices,
    K_ws,
    KR_ws,
    KS_ws,
    C,
    R,
    P,
    qs_buf,
    m_buf,
    l_buf,
    alpha_buf,
    step_buf,
    ind_tile_off,
    kn2_base,
    krn2_base,
    ksn2_base,
    ws_off_g,
    c_sub_base,
    p_hi_base,
    p_lo_base,
    v_slot,
    kr0,
    kr1,
    kr2,
    ks_s0,
    ks_s1,
    ks_s2,
    ks_max_s,
    offs_8,
    offs_32,
    offs_64,
    offs_128,
    offs_512,
    offs_r,
    t_off,
    ROW_TILE: tl.constexpr,
    SUB_M: tl.constexpr,
    M: tl.constexpr,
    NCHUNKS: tl.constexpr,
    HAS_ROPE: tl.constexpr,
    SMALL_CACHE: tl.constexpr,
    STREAM_32: tl.constexpr = False,
    AS_DTYPE: tl.constexpr = tl.float32,
):
    """Overlap a 64-row gather of window vg+2 with one fast softmax tile of vg.

    When STREAM_32 is True, splits the 64-row gather into two 32-row (16 KiB K)
    sub-tiles overlapped with score/max and exp/quantize to halve gather UB.

    Preconditions guaranteed by caller: window vg is full (v_active == NCHUNKS),
    all tokens in vg are valid with no KS outlier, and all 64 indices at
    ind_tile_off are in [0, TOTAL_TOKENS).
    """
    qs_t = tle.dsa.to_tensor(
        tle.dsa.subview(qs_buf, [t_off, 0], [ROW_TILE, 1], [1, 1]), writable=False
    )
    m_prev_t = tle.dsa.to_tensor(
        tle.dsa.subview(m_buf, [t_off, 0], [ROW_TILE, 1], [1, 1]), writable=False
    )
    l_prev_t = tle.dsa.to_tensor(
        tle.dsa.subview(l_buf, [t_off, 0], [ROW_TILE, 1], [1, 1]), writable=False
    )
    row_c_off = c_sub_base + (t_off + offs_r)[:, None] * 128
    c0 = tl.load(C + row_c_off + offs_128[None, :])
    if HAS_ROPE:
        r0 = tl.load(R + row_c_off + offs_128[None, :])
    if NCHUNKS >= 2:
        c1 = tl.load(C + row_c_off + (M * 128 + offs_128)[None, :])
        if HAS_ROPE:
            r1 = tl.load(R + row_c_off + (M * 128 + offs_128)[None, :])
    if NCHUNKS >= 3:
        c2 = tl.load(C + row_c_off + (2 * M * 128 + offs_128)[None, :])
        if HAS_ROPE:
            r2 = tl.load(R + row_c_off + (2 * M * 128 + offs_128)[None, :])

    # Queue K and KS DMA loads for window vg+2 so PIPE_MTE2 overlaps PIPE_V softmax.
    if STREAM_32:
        ia_g = tl.load(Indices + ind_tile_off + offs_32)
        ka_g = _load_k64(K, ia_g, offs_512, SMALL_CACHE)
        va_g = _load_ks64(KS, ia_g, offs_8, SMALL_CACHE)
        if HAS_ROPE:
            kra_g = _load_kr64(KR, ia_g, offs_64, SMALL_CACHE)
    else:
        i_g = tl.load(Indices + ind_tile_off + offs_64)
        k_g = _load_k64(K, i_g, offs_512, SMALL_CACHE)
        v_g = _load_ks64(KS, i_g, offs_8, SMALL_CACHE)
        if HAS_ROPE:
            kr_g = _load_kr64(KR, i_g, offs_64, SMALL_CACHE)

    if HAS_ROPE:
        s0 = (c0.to(tl.float32) + r0) * (qs_t * kr0)
    else:
        s0 = c0.to(tl.float32) * (qs_t * kr0)
    t_max = s0
    if NCHUNKS >= 2:
        if HAS_ROPE:
            s1 = (c1.to(tl.float32) + r1) * (qs_t * kr1)
        else:
            s1 = c1.to(tl.float32) * (qs_t * kr1)
        t_max = tl.maximum(t_max, s1, propagate_nan=tl.PropagateNan.ALL)
    if NCHUNKS >= 3:
        if HAS_ROPE:
            s2 = (c2.to(tl.float32) + r2) * (qs_t * kr2)
        else:
            s2 = c2.to(tl.float32) * (qs_t * kr2)
        t_max = tl.maximum(t_max, s2, propagate_nan=tl.PropagateNan.ALL)

    m_local = tl.max(t_max, axis=1, keep_dims=True)
    m_now = tl.maximum(m_prev_t, m_local, propagate_nan=tl.PropagateNan.ALL)
    alpha_t = tl.exp(m_prev_t - m_now)
    beta_t = tl.exp(m_local - m_now)
    l_prev_scaled = l_prev_t * alpha_t

    if STREAM_32:
        tl.store(
            K_ws + kn2_base + (ws_off_g + offs_32)[:, None] * 512 + offs_512[None, :],
            ka_g,
        )
        tl.store(
            KS_ws + ksn2_base + ws_off_g + offs_32,
            _select_ks_lane(va_g, ia_g, offs_8),
        )
        if HAS_ROPE:
            tl.store(
                KR_ws
                + krn2_base
                + (ws_off_g + offs_32)[:, None] * 64
                + offs_64[None, :],
                kra_g,
            )
        ib_g = tl.load(Indices + ind_tile_off + 32 + offs_32)
        kb_g = _load_k64(K, ib_g, offs_512, SMALL_CACHE)
        vb_g = _load_ks64(KS, ib_g, offs_8, SMALL_CACHE)
        if HAS_ROPE:
            krb_g = _load_kr64(KR, ib_g, offs_64, SMALL_CACHE)

    row_p_off = (t_off + offs_r)[:, None] * 128
    weight0 = tl.exp(s0 - m_local)
    prob_sum = weight0
    tl.store(
        P + p_hi_base + row_p_off + offs_128[None, :],
        _quantize_s8_rint_f16(weight0.to(tl.float16) * ks_s0),
    )
    if NCHUNKS >= 2:
        weight1 = tl.exp(s1 - m_local)
        prob_sum = prob_sum + weight1
        tl.store(
            P + p_hi_base + row_p_off + (M * 128 + offs_128)[None, :],
            _quantize_s8_rint_f16(weight1.to(tl.float16) * ks_s1),
        )
    if NCHUNKS >= 3:
        weight2 = tl.exp(s2 - m_local)
        prob_sum = prob_sum + weight2
        tl.store(
            P + p_hi_base + row_p_off + (2 * M * 128 + offs_128)[None, :],
            _quantize_s8_rint_f16(weight2.to(tl.float16) * ks_s2),
        )

    local_sum = tl.sum(prob_sum, axis=1, keep_dims=True)
    l_now = l_prev_scaled + local_sum * beta_t
    inv_l_now = 1.0 / tl.maximum(l_now, 1.0e-30, propagate_nan=tl.PropagateNan.ALL)
    acc_scale_t = l_prev_scaled * inv_l_now
    step_t = (ks_max_s * (DEQ_INV_SCALE_FP16 / 127.0)) * beta_t * inv_l_now

    if STREAM_32:
        tl.store(
            K_ws
            + kn2_base
            + (ws_off_g + 32 + offs_32)[:, None] * 512
            + offs_512[None, :],
            kb_g,
        )
        tl.store(
            KS_ws + ksn2_base + ws_off_g + 32 + offs_32,
            _select_ks_lane(vb_g, ib_g, offs_8),
        )
        if HAS_ROPE:
            tl.store(
                KR_ws
                + krn2_base
                + (ws_off_g + 32 + offs_32)[:, None] * 64
                + offs_64[None, :],
                krb_g,
            )
    else:
        tl.store(
            K_ws + kn2_base + (ws_off_g + offs_64)[:, None] * 512 + offs_512[None, :],
            k_g,
        )
        tl.store(
            KS_ws + ksn2_base + ws_off_g + offs_64,
            _select_ks_lane(v_g, i_g, offs_8),
        )
        if HAS_ROPE:
            tl.store(
                KR_ws
                + krn2_base
                + (ws_off_g + offs_64)[:, None] * 64
                + offs_64[None, :],
                kr_g,
            )

    lo_hit = tl.full((), 0, dtype=tl.int32)
    if tl.min(l_now) < FAST_L_SUM_THRESHOLD:
        lo_hit = tl.full((), 1, dtype=tl.int32)
        sc0 = tl.load(C + row_c_off + offs_128[None, :]).to(tl.float32)
        if HAS_ROPE:
            sc0 = sc0 + tl.load(R + row_c_off + offs_128[None, :])
        wf0 = tl.exp(sc0 * (qs_t * kr0) - m_local)
        rf0 = wf0 * kr0
        t_sum_f = wf0
        peak_f = tl.abs(rf0)
        if NCHUNKS >= 2:
            sc1 = tl.load(C + row_c_off + (M * 128 + offs_128)[None, :]).to(tl.float32)
            if HAS_ROPE:
                sc1 = sc1 + tl.load(R + row_c_off + (M * 128 + offs_128)[None, :])
            wf1 = tl.exp(sc1 * (qs_t * kr1) - m_local)
            rf1 = wf1 * kr1
            t_sum_f = t_sum_f + wf1
            peak_f = tl.maximum(peak_f, tl.abs(rf1), propagate_nan=tl.PropagateNan.ALL)
        if NCHUNKS >= 3:
            sc2 = tl.load(C + row_c_off + (2 * M * 128 + offs_128)[None, :]).to(
                tl.float32
            )
            if HAS_ROPE:
                sc2 = sc2 + tl.load(R + row_c_off + (2 * M * 128 + offs_128)[None, :])
            wf2 = tl.exp(sc2 * (qs_t * kr2) - m_local)
            rf2 = wf2 * kr2
            t_sum_f = t_sum_f + wf2
            peak_f = tl.maximum(peak_f, tl.abs(rf2), propagate_nan=tl.PropagateNan.ALL)
        l_now = l_prev_scaled + tl.sum(t_sum_f, axis=1, keep_dims=True) * beta_t
        pk_t = tl.max(peak_f, axis=1, keep_dims=True)
        inv_pk = tl.where(pk_t > 0.0, 127.0 / tl.maximum(pk_t, 1.0e-30), 0.0)
        inv_l_now = 1.0 / tl.maximum(l_now, 1.0e-30, propagate_nan=tl.PropagateNan.ALL)
        acc_scale_t = l_prev_scaled * inv_l_now
        step_t = (pk_t * (DEQ_INV_SCALE_FP16 / 127.0)) * beta_t * inv_l_now
        qf0 = rf0 * inv_pk
        qh0 = _quantize_s8_rint(qf0)
        tl.store(P + p_hi_base + row_p_off + offs_128[None, :], qh0)
        tl.store(
            P + p_lo_base + row_p_off + offs_128[None, :],
            _quantize_s8_rint((qf0 - qh0.to(tl.float32)) * 127.0),
        )
        if NCHUNKS >= 2:
            qf1 = rf1 * inv_pk
            qh1 = _quantize_s8_rint(qf1)
            tl.store(P + p_hi_base + row_p_off + (M * 128 + offs_128)[None, :], qh1)
            tl.store(
                P + p_lo_base + row_p_off + (M * 128 + offs_128)[None, :],
                _quantize_s8_rint((qf1 - qh1.to(tl.float32)) * 127.0),
            )
        if NCHUNKS >= 3:
            qf2 = rf2 * inv_pk
            qh2 = _quantize_s8_rint(qf2)
            tl.store(P + p_hi_base + row_p_off + (2 * M * 128 + offs_128)[None, :], qh2)
            tl.store(
                P + p_lo_base + row_p_off + (2 * M * 128 + offs_128)[None, :],
                _quantize_s8_rint((qf2 - qh2.to(tl.float32)) * 127.0),
            )

    tle.dsa.to_buffer(
        m_now, bind_buffer=tle.dsa.subview(m_buf, [t_off, 0], [ROW_TILE, 1], [1, 1])
    )
    tle.dsa.to_buffer(
        l_now, bind_buffer=tle.dsa.subview(l_buf, [t_off, 0], [ROW_TILE, 1], [1, 1])
    )
    tle.dsa.to_buffer(
        acc_scale_t.to(AS_DTYPE),
        bind_buffer=tle.dsa.subview(
            alpha_buf, [v_slot * SUB_M + t_off, 0], [ROW_TILE, 1], [1, 1]
        ),
    )
    tle.dsa.to_buffer(
        step_t.to(AS_DTYPE),
        bind_buffer=tle.dsa.subview(
            step_buf, [v_slot * SUB_M + t_off, 0], [ROW_TILE, 1], [1, 1]
        ),
    )
    return lo_hit


@triton.jit
def _vec_accum_pv_fast_db(
    PV_h,
    acc_buf,
    alpha_buf,
    step_buf,
    pv_hi_base,
    v_prev,
    offs_r,
    offs_512,
    SUB_M: tl.constexpr,
    ROW_TILE: tl.constexpr,
    NUM_TILES: tl.constexpr,
):
    """Overlap PV_h MTE2 loads with FP16 FMA accumulation on the fast 1-digit path."""
    if NUM_TILES == 2:
        pv0 = tl.load(PV_h + pv_hi_base + offs_r[:, None] * 512 + offs_512[None, :])
        pv1 = tl.load(
            PV_h + pv_hi_base + (ROW_TILE + offs_r)[:, None] * 512 + offs_512[None, :]
        )
        al0 = tle.dsa.to_tensor(
            tle.dsa.subview(alpha_buf, [v_prev * SUB_M, 0], [ROW_TILE, 1], [1, 1]),
            writable=False,
        ).to(tl.float16)
        st0 = tle.dsa.to_tensor(
            tle.dsa.subview(step_buf, [v_prev * SUB_M, 0], [ROW_TILE, 1], [1, 1]),
            writable=False,
        ).to(tl.float16)
        sv0 = tle.dsa.subview(acc_buf, [0, 0], [ROW_TILE, 512], [1, 1])
        tle.dsa.to_buffer(
            tle.dsa.to_tensor(sv0, writable=False) * al0 + pv0 * st0, bind_buffer=sv0
        )
        al1 = tle.dsa.to_tensor(
            tle.dsa.subview(
                alpha_buf, [v_prev * SUB_M + ROW_TILE, 0], [ROW_TILE, 1], [1, 1]
            ),
            writable=False,
        ).to(tl.float16)
        st1 = tle.dsa.to_tensor(
            tle.dsa.subview(
                step_buf, [v_prev * SUB_M + ROW_TILE, 0], [ROW_TILE, 1], [1, 1]
            ),
            writable=False,
        ).to(tl.float16)
        sv1 = tle.dsa.subview(acc_buf, [ROW_TILE, 0], [ROW_TILE, 512], [1, 1])
        tle.dsa.to_buffer(
            tle.dsa.to_tensor(sv1, writable=False) * al1 + pv1 * st1, bind_buffer=sv1
        )
    elif NUM_TILES == 4:
        for p in range(0, 4, 2):
            t0 = p * ROW_TILE
            t1 = (p + 1) * ROW_TILE
            pv0 = tl.load(
                PV_h + pv_hi_base + (t0 + offs_r)[:, None] * 512 + offs_512[None, :]
            )
            pv1 = tl.load(
                PV_h + pv_hi_base + (t1 + offs_r)[:, None] * 512 + offs_512[None, :]
            )
            al0 = tle.dsa.to_tensor(
                tle.dsa.subview(
                    alpha_buf, [v_prev * SUB_M + t0, 0], [ROW_TILE, 1], [1, 1]
                ),
                writable=False,
            ).to(tl.float16)
            st0 = tle.dsa.to_tensor(
                tle.dsa.subview(
                    step_buf, [v_prev * SUB_M + t0, 0], [ROW_TILE, 1], [1, 1]
                ),
                writable=False,
            ).to(tl.float16)
            sv0 = tle.dsa.subview(acc_buf, [t0, 0], [ROW_TILE, 512], [1, 1])
            tle.dsa.to_buffer(
                tle.dsa.to_tensor(sv0, writable=False) * al0 + pv0 * st0,
                bind_buffer=sv0,
            )
            al1 = tle.dsa.to_tensor(
                tle.dsa.subview(
                    alpha_buf, [v_prev * SUB_M + t1, 0], [ROW_TILE, 1], [1, 1]
                ),
                writable=False,
            ).to(tl.float16)
            st1 = tle.dsa.to_tensor(
                tle.dsa.subview(
                    step_buf, [v_prev * SUB_M + t1, 0], [ROW_TILE, 1], [1, 1]
                ),
                writable=False,
            ).to(tl.float16)
            sv1 = tle.dsa.subview(acc_buf, [t1, 0], [ROW_TILE, 512], [1, 1])
            tle.dsa.to_buffer(
                tle.dsa.to_tensor(sv1, writable=False) * al1 + pv1 * st1,
                bind_buffer=sv1,
            )
    else:
        for t in range(NUM_TILES):
            t_off = t * ROW_TILE
            al_h = tle.dsa.to_tensor(
                tle.dsa.subview(
                    alpha_buf, [v_prev * SUB_M + t_off, 0], [ROW_TILE, 1], [1, 1]
                ),
                writable=False,
            ).to(tl.float16)
            st_h = tle.dsa.to_tensor(
                tle.dsa.subview(
                    step_buf, [v_prev * SUB_M + t_off, 0], [ROW_TILE, 1], [1, 1]
                ),
                writable=False,
            ).to(tl.float16)
            upd_h = tl.load(
                PV_h + pv_hi_base + (t_off + offs_r)[:, None] * 512 + offs_512[None, :]
            )
            acc_sv = tle.dsa.subview(acc_buf, [t_off, 0], [ROW_TILE, 512], [1, 1])
            tle.dsa.to_buffer(
                tle.dsa.to_tensor(acc_sv, writable=False) * al_h + upd_h * st_h,
                bind_buffer=acc_sv,
            )


@triton.jit(
    do_not_specialize=[
        "ROWS",
        "TOTAL_TOKENS",
        "TOPK",
        "MAX_STEPS_PER_CORE",
        "CORES",
        "SCALE",
        "SPLITS",
        "HAS_TOPK_LEN",
    ]
)
def sparse_window_pipeline(
    Q,
    QR,
    K,
    KR,
    QS,
    KS,
    Indices,
    TopkLen,
    K_ws,
    KR_ws,
    KS_ws,
    C,
    R,
    P,
    PV_h,
    Flags,
    PartOut,
    PartM,
    PartL,
    Out,
    Lse,
    ROWS,
    TOTAL_TOKENS,
    TOPK,
    MAX_STEPS_PER_CORE,
    CORES,
    SCALE,
    H: tl.constexpr,
    M: tl.constexpr,
    NCHUNKS: tl.constexpr,
    SPLITS,
    IS_SPLIT: tl.constexpr,
    HAS_ROPE: tl.constexpr,
    HAS_TOPK_LEN,
    SMALL_CACHE: tl.constexpr,
    ROW_TILE: tl.constexpr,
    INTERLEAVE: tl.constexpr,
    USE_PV_DB: tl.constexpr = False,
):
    G_TOKENS: tl.constexpr = NCHUNKS * 128
    HEAD_GROUPS: tl.constexpr = H // M
    SUB_M: tl.constexpr = M // 2
    tl.static_assert(SUB_M % ROW_TILE == 0)
    tl.static_assert(not INTERLEAVE or (M == 64 and (ROW_TILE == 8 or ROW_TILE == 16)))
    NUM_TILES: tl.constexpr = SUB_M // ROW_TILE
    OVERLAP_TILES: tl.constexpr = NCHUNKS if NCHUNKS < NUM_TILES else NUM_TILES
    # Keep [ROW_TILE, 1] UB subviews 32B-aligned: 16*2B (fp16) or 8*4B (fp32).
    AS_DTYPE: tl.constexpr = tl.float16 if ROW_TILE >= 16 else tl.float32
    STREAM_32: tl.constexpr = (
        (M == 64) and (NCHUNKS == 3) and ((not HAS_ROPE) or (ROW_TILE == 16))
    )

    core = tl.program_id(0)
    base_tasks = ROWS * HEAD_GROUPS
    total_tasks = base_tasks * SPLITS
    flag_core_base = core.to(tl.int64) * MAX_STEPS_PER_CORE.to(tl.int64)

    with al.scope(core_mode="cube"):
        ensure_cube_mix_mode(Q, C)
        k_bank_bytes: tl.constexpr = NCHUNKS * 65536
        k0_l1_off: tl.constexpr = 0
        k1_l1_off: tl.constexpr = k_bank_bytes
        q_l1_off: tl.constexpr = 2 * k_bank_bytes
        qr_l1_off: tl.constexpr = q_l1_off + 512 * M
        tmp_l1_off: tl.constexpr = qr_l1_off + (128 * M if HAS_ROPE else 0)

        c_step = tl.full((), 0, dtype=tl.int64)
        for c_task in tl.range(core, total_tasks, CORES, disable_licm=True):
            if IS_SPLIT:
                c_base_task = c_task // SPLITS
                c_split = c_task % SPLITS
            else:
                c_base_task = c_task
                c_split = 0
            c_row = c_base_task // HEAD_GROUPS
            c_head = (c_base_task % HEAD_GROUPS) * M

            if HAS_TOPK_LEN != 0:
                c_req_len = tl.minimum(tl.maximum(tl.load(TopkLen + c_row), 0), TOPK)
            else:
                c_req_len = TOPK

            if IS_SPLIT:
                c_chunks = tl.cdiv(c_req_len, 128)
                c_s_start = tl.minimum(
                    ((c_chunks * c_split) // SPLITS) * 128, c_req_len
                )
                c_s_end = tl.minimum(
                    ((c_chunks * (c_split + 1)) // SPLITS) * 128, c_req_len
                )
            else:
                c_s_start = 0
                c_s_end = c_req_len
            c_tokens = c_s_end - c_s_start

            c_groups = tl.cdiv(c_tokens, G_TOKENS)
            if c_groups > 0:
                q_row_off = c_row.to(tl.int64) * H + c_head
                _cube_load_q(Q, QR, q_l1_off, qr_l1_off, q_row_off, M, HAS_ROPE)

                c_slot0 = (core * 2).to(tl.int64)
                active0 = tl.minimum(NCHUNKS, tl.cdiv(c_tokens, 128))
                _sync_vc_g3(0, True)
                c_k0 = (core * 3).to(tl.int64)
                _cube_qk_dispatch(
                    q_l1_off,
                    qr_l1_off,
                    k0_l1_off,
                    tmp_l1_off,
                    K_ws,
                    KR_ws,
                    C,
                    R,
                    c_k0 * (G_TOKENS * 512),
                    c_k0 * (G_TOKENS * 64),
                    c_slot0 * (M * G_TOKENS),
                    active0,
                    M,
                    HAS_ROPE,
                    NCHUNKS,
                )
                _sync_cv(0, 0, False)

                c_k3_n = tl.full((), 1, dtype=tl.int32)
                for cg in tl.range(0, c_groups, disable_licm=True):
                    c_slot = cg & 1
                    if cg + 1 < c_groups:
                        c_nxt = 1 - c_slot
                        c_slot_n = (core * 2 + c_nxt).to(tl.int64)
                        active_n = tl.minimum(
                            NCHUNKS, tl.cdiv(c_tokens - (cg + 1) * G_TOKENS, 128)
                        )
                        k_nxt_off = tl.where(c_slot == 0, k1_l1_off, k0_l1_off)
                        _sync_vc_g3(c_k3_n, True)
                        c_kn = (core * 3 + c_k3_n).to(tl.int64)
                        _cube_qk_dispatch(
                            q_l1_off,
                            qr_l1_off,
                            k_nxt_off,
                            tmp_l1_off,
                            K_ws,
                            KR_ws,
                            C,
                            R,
                            c_kn * (G_TOKENS * 512),
                            c_kn * (G_TOKENS * 64),
                            c_slot_n * (M * G_TOKENS),
                            active_n,
                            M,
                            HAS_ROPE,
                            NCHUNKS,
                        )
                        c_k3_n = tl.where(c_k3_n == 2, 0, c_k3_n + 1)
                        _sync_cv(c_nxt, 0, False)

                    _sync_vc_p(c_slot, True)
                    c_f_off = (flag_core_base + c_step) * FLAG_SLOT_I32
                    f0 = tl.load(Flags + c_f_off)
                    f1 = tl.load(Flags + c_f_off + FLAG_SUB_I32)
                    c_step += 1
                    need_lo = (f0 | f1) != 0
                    c_slot_idx = (core * 2 + c_slot).to(tl.int64)
                    active_c = tl.minimum(
                        NCHUNKS, tl.cdiv(c_tokens - cg * G_TOKENS, 128)
                    )
                    p_hi_ptr = P + c_slot_idx * (2 * M * G_TOKENS)
                    p_lo_ptr = p_hi_ptr + M * G_TOKENS
                    pv_hi_ptr = PV_h + c_slot_idx * (2 * M * 512)
                    pv_lo_ptr = pv_hi_ptr + M * 512
                    k_cur_off = tl.where(c_slot == 0, k0_l1_off, k1_l1_off)

                    _cube_pv_dispatch(
                        p_hi_ptr, pv_hi_ptr, k_cur_off, tmp_l1_off, active_c, M, NCHUNKS
                    )
                    if need_lo:
                        _cube_pv_dispatch(
                            p_lo_ptr,
                            pv_lo_ptr,
                            k_cur_off,
                            tmp_l1_off,
                            active_c,
                            M,
                            NCHUNKS,
                        )
                    _sync_cv(c_slot, 2, False)

                al.sync_block_wait("vector", "cube", 6, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)

    with al.scope(core_mode="vector"):
        sub_id = al.sub_vec_id()
        sub = sub_id * SUB_M
        offs_8 = tl.arange(0, 8)
        offs_32 = tl.arange(0, 32)
        offs_64 = tl.arange(0, 64)
        offs_128 = tl.arange(0, 128)
        offs_512 = tl.arange(0, 512)
        offs_r = tl.arange(0, ROW_TILE)
        offs_sub = tl.arange(0, SUB_M)

        ks_buf = tle.dsa.alloc([NCHUNKS, 128], tl.float32, tle.dsa.ascend.UB)
        acc_buf = tle.dsa.alloc([SUB_M, 512], tl.float16, tle.dsa.ascend.UB)
        qs_buf = tle.dsa.alloc([SUB_M, 1], tl.float32, tle.dsa.ascend.UB)
        m_buf = tle.dsa.alloc([SUB_M, 1], tl.float32, tle.dsa.ascend.UB)
        l_buf = tle.dsa.alloc([SUB_M, 1], tl.float32, tle.dsa.ascend.UB)
        alpha_buf = tle.dsa.alloc([2 * SUB_M, 1], AS_DTYPE, tle.dsa.ascend.UB)
        step_buf = tle.dsa.alloc([2 * SUB_M, 1], AS_DTYPE, tle.dsa.ascend.UB)

        v_step = tl.full((), 0, dtype=tl.int64)
        for v_task in tl.range(core, total_tasks, CORES, disable_licm=True):
            if IS_SPLIT:
                v_base_task = v_task // SPLITS
                v_split = v_task % SPLITS
            else:
                v_base_task = v_task
                v_split = 0
            v_row = v_base_task // HEAD_GROUPS
            v_head = (v_base_task % HEAD_GROUPS) * M
            h_sub = v_head + sub
            row_base = v_row.to(tl.int64) * H + h_sub
            ind_base = v_row.to(tl.int64) * TOPK

            if HAS_TOPK_LEN != 0:
                v_req_len = tl.minimum(tl.maximum(tl.load(TopkLen + v_row), 0), TOPK)
            else:
                v_req_len = TOPK

            if IS_SPLIT:
                v_chunks = tl.cdiv(v_req_len, 128)
                v_s_start = tl.minimum(
                    ((v_chunks * v_split) // SPLITS) * 128, v_req_len
                )
                v_s_end = tl.minimum(
                    ((v_chunks * (v_split + 1)) // SPLITS) * 128, v_req_len
                )
            else:
                v_s_start = 0
                v_s_end = v_req_len

            v_tokens = v_s_end - v_s_start
            v_groups = tl.cdiv(v_tokens, G_TOKENS)

            if v_groups == 0:
                if IS_SPLIT:
                    ps_base = (v_row.to(tl.int64) * SPLITS + v_split) * H + h_sub
                    tl.store(
                        PartM + ps_base + offs_sub,
                        tl.full((SUB_M,), -float("inf"), dtype=tl.float32),
                    )
                    tl.store(
                        PartL + ps_base + offs_sub,
                        tl.zeros((SUB_M,), dtype=tl.float32),
                    )
                    for t in tl.static_range(NUM_TILES):
                        p_r = ps_base + t * ROW_TILE + offs_r
                        tl.store(
                            PartOut + p_r[:, None] * 512 + offs_512[None, :],
                            tl.zeros((ROW_TILE, 512), dtype=tl.float16),
                        )
                else:
                    tl.store(
                        Lse + row_base + offs_sub,
                        tl.full((SUB_M,), float("inf"), dtype=tl.float32),
                    )
                    for t in tl.static_range(NUM_TILES):
                        r_idx = row_base + t * ROW_TILE + offs_r
                        tl.store(
                            Out + r_idx[:, None] * 512 + offs_512[None, :],
                            tl.zeros((ROW_TILE, 512), dtype=tl.bfloat16),
                        )
            else:
                qs_all = tl.load(QS + row_base + offs_sub) * SCALE
                tle.dsa.to_buffer(qs_all.reshape(SUB_M, 1), bind_buffer=qs_buf)
                tle.dsa.to_buffer(
                    tl.full((SUB_M, 1), -float("inf"), dtype=tl.float32),
                    bind_buffer=m_buf,
                )
                tle.dsa.to_buffer(
                    tl.zeros((SUB_M, 1), dtype=tl.float32), bind_buffer=l_buf
                )
                # Keep prologue as a 1..2-iter loop so _vec_gather_window is inlined once.
                init_g = tl.minimum(2, v_groups)
                for pg in range(0, init_g):
                    v_kp = (core * 3 + pg).to(tl.int64)
                    v_slot4_p = (core * 4 + pg).to(tl.int64)
                    if STREAM_32:
                        _vec_gather_window_32(
                            K,
                            KR,
                            KS,
                            Indices,
                            K_ws,
                            KR_ws,
                            KS_ws,
                            ind_base,
                            v_kp * (G_TOKENS * 512),
                            v_kp * (G_TOKENS * 64),
                            v_slot4_p * G_TOKENS,
                            v_s_start + pg * G_TOKENS,
                            v_s_end,
                            TOTAL_TOKENS,
                            sub_id,
                            offs_8,
                            offs_32,
                            offs_64,
                            offs_512,
                            HAS_ROPE,
                            NCHUNKS,
                            SMALL_CACHE,
                        )
                    else:
                        _vec_gather_window(
                            K,
                            KR,
                            KS,
                            Indices,
                            K_ws,
                            KR_ws,
                            KS_ws,
                            ind_base,
                            v_kp * (G_TOKENS * 512),
                            v_kp * (G_TOKENS * 64),
                            v_slot4_p * G_TOKENS,
                            v_s_start + pg * G_TOKENS,
                            v_s_end,
                            TOTAL_TOKENS,
                            sub_id,
                            offs_8,
                            offs_64,
                            offs_512,
                            HAS_ROPE,
                            NCHUNKS,
                            SMALL_CACHE,
                        )
                    _sync_vc_g3(pg, False)

                prev_lo_mask = tl.full((), 0, dtype=tl.int32)
                v_k3_n2 = tl.full((), 2, dtype=tl.int32)
                for vg in tl.range(0, v_groups, disable_licm=True):
                    v_slot = vg & 1
                    v_prev = 1 - v_slot
                    v_slot4 = vg & 3
                    has_nxt2 = vg + 2 < v_groups
                    n2_pos = v_s_start + (vg + 2) * G_TOKENS
                    v_kn2 = (core * 3 + v_k3_n2).to(tl.int64)
                    v_ks4_n2 = (core * 4 + ((vg + 2) & 3)).to(tl.int64)
                    v_active = tl.minimum(
                        NCHUNKS, tl.cdiv(v_tokens - vg * G_TOKENS, 128)
                    )

                    # Wait for Cube QK(vg); transitively guarantees Cube finished
                    # reading K_ws[(vg-1)%3] == K_ws[(vg+2)%3] into L1.
                    _sync_cv(v_slot, 0, True)

                    ks_ws_base = (core * 4 + v_slot4).to(tl.int64) * G_TOKENS
                    ks_max_v = tl.zeros((1, 128), dtype=tl.float32)
                    ks_min_v = tl.full((1, 128), 1.0, dtype=tl.float32)
                    ks_sum_v = tl.zeros((1, 128), dtype=tl.float32)
                    for ch in tl.static_range(0, NCHUNKS):
                        if ch < v_active:
                            ks_raw = tl.load(KS_ws + ks_ws_base + ch * 128 + offs_128)[
                                None, :
                            ]
                            tle.dsa.to_buffer(
                                ks_raw,
                                bind_buffer=tle.dsa.subview(
                                    ks_buf, [ch, 0], [1, 128], [1, 1]
                                ),
                            )
                            ks_min_v = tl.minimum(
                                ks_min_v, ks_raw, propagate_nan=tl.PropagateNan.ALL
                            )
                            ks_abs = tl.abs(
                                tl.where(ks_raw > -float("inf"), ks_raw, 0.0)
                            )
                            ks_max_v = tl.maximum(
                                ks_max_v, ks_abs, propagate_nan=tl.PropagateNan.ALL
                            )
                            ks_sum_v += ks_abs
                        else:
                            tle.dsa.to_buffer(
                                tl.full((1, 128), -float("inf"), dtype=tl.float32),
                                bind_buffer=tle.dsa.subview(
                                    ks_buf, [ch, 0], [1, 128], [1, 1]
                                ),
                            )
                    ks_max_s = tl.max(ks_max_v)
                    ks_sum_s = tl.sum(ks_sum_v)
                    all_active_valid = tl.min(ks_min_v) > -float("inf")
                    active_tok_f = (v_active * 128).to(tl.float32)
                    ks_outlier = (ks_max_s * active_tok_f) > (4.0 * ks_sum_s)

                    v_slot_idx = (core * 2 + v_slot).to(tl.int64)
                    c_sub_base = v_slot_idx * (M * G_TOKENS) + sub * 128
                    p_hi_base = v_slot_idx * (2 * M * G_TOKENS) + sub * 128
                    p_lo_base = p_hi_base + M * G_TOKENS

                    ks_inv_max = 127.0 / tl.maximum(
                        ks_max_s, 1.0e-30, propagate_nan=tl.PropagateNan.ALL
                    )
                    kr0 = tle.dsa.to_tensor(
                        tle.dsa.subview(ks_buf, [0, 0], [1, 128], [1, 1]),
                        writable=False,
                    )
                    if NCHUNKS >= 2:
                        kr1 = tle.dsa.to_tensor(
                            tle.dsa.subview(ks_buf, [1, 0], [1, 128], [1, 1]),
                            writable=False,
                        )
                    else:
                        kr1 = kr0
                    if NCHUNKS >= 3:
                        kr2 = tle.dsa.to_tensor(
                            tle.dsa.subview(ks_buf, [2, 0], [1, 128], [1, 1]),
                            writable=False,
                        )
                    else:
                        kr2 = kr0

                    sub_lo_mask = tl.full((), 0, dtype=tl.int32)
                    use_fast_win = all_active_valid & (not ks_outlier)
                    first_tile = tl.full((), 0, dtype=tl.int32)

                    if INTERLEAVE:
                        if use_fast_win & has_nxt2 & (v_s_end - n2_pos >= G_TOKENS):
                            sub_off_g = sub_id * 64
                            ig0 = tl.load(
                                Indices + ind_base + n2_pos + sub_off_g + offs_64
                            )
                            ig1 = tl.load(
                                Indices + ind_base + n2_pos + 128 + sub_off_g + offs_64
                            )
                            lo_g = tl.minimum(ig0, ig1)
                            hi_g = tl.maximum(ig0, ig1)
                            if NCHUNKS >= 3:
                                ig2_chk = tl.load(
                                    Indices
                                    + ind_base
                                    + n2_pos
                                    + 256
                                    + sub_off_g
                                    + offs_64
                                )
                                lo_g = tl.minimum(lo_g, ig2_chk)
                                hi_g = tl.maximum(hi_g, ig2_chk)
                            if (tl.min(lo_g, axis=0) >= 0) & (
                                tl.max(hi_g, axis=0) < TOTAL_TOKENS
                            ):
                                ks_s0 = (kr0 * ks_inv_max).to(tl.float16)
                                ks_s1 = (kr1 * ks_inv_max).to(tl.float16)
                                ks_s2 = (
                                    (kr2 * ks_inv_max).to(tl.float16)
                                    if NCHUNKS >= 3
                                    else ks_s0
                                )
                                kn2_b = v_kn2 * (G_TOKENS * 512)
                                krn2_b = v_kn2 * (G_TOKENS * 64)
                                ksn2_b = v_ks4_n2 * G_TOKENS
                                # One 64-row gather per AIV per tile. Keep a dynamic
                                # loop so BiShengIR only inlines the helper once.
                                for it in range(OVERLAP_TILES):
                                    bit_t = _interleaved_fast_tile(
                                        K,
                                        KR,
                                        KS,
                                        Indices,
                                        K_ws,
                                        KR_ws,
                                        KS_ws,
                                        C,
                                        R,
                                        P,
                                        qs_buf,
                                        m_buf,
                                        l_buf,
                                        alpha_buf,
                                        step_buf,
                                        ind_base + n2_pos + it * 128 + sub_off_g,
                                        kn2_b,
                                        krn2_b,
                                        ksn2_b,
                                        it * 128 + sub_off_g,
                                        c_sub_base,
                                        p_hi_base,
                                        p_lo_base,
                                        v_slot,
                                        kr0,
                                        kr1,
                                        kr2,
                                        ks_s0,
                                        ks_s1,
                                        ks_s2,
                                        ks_max_s,
                                        offs_8,
                                        offs_32,
                                        offs_64,
                                        offs_128,
                                        offs_512,
                                        offs_r,
                                        it * ROW_TILE,
                                        ROW_TILE,
                                        SUB_M,
                                        M,
                                        NCHUNKS,
                                        HAS_ROPE,
                                        SMALL_CACHE,
                                        STREAM_32,
                                        AS_DTYPE,
                                    )
                                    sub_lo_mask = sub_lo_mask | (bit_t << it)
                                first_tile = tl.full((), OVERLAP_TILES, dtype=tl.int32)

                    # With 8-row tiles and three chunks, tile 3 still needs softmax.
                    if use_fast_win & (first_tile < NUM_TILES):
                        ks_s0 = (kr0 * ks_inv_max).to(tl.float16)
                        if NCHUNKS >= 2:
                            ks_s1 = (
                                tl.maximum(kr1, 0.0, propagate_nan=tl.PropagateNan.ALL)
                                * ks_inv_max
                            ).to(tl.float16)
                        if NCHUNKS >= 3:
                            ks_s2 = (
                                tl.maximum(kr2, 0.0, propagate_nan=tl.PropagateNan.ALL)
                                * ks_inv_max
                            ).to(tl.float16)

                        for t in range(first_tile, NUM_TILES):
                            t_off = t * ROW_TILE
                            qs_t = tle.dsa.to_tensor(
                                tle.dsa.subview(
                                    qs_buf, [t_off, 0], [ROW_TILE, 1], [1, 1]
                                ),
                                writable=False,
                            )
                            m_prev_t = tle.dsa.to_tensor(
                                tle.dsa.subview(
                                    m_buf, [t_off, 0], [ROW_TILE, 1], [1, 1]
                                ),
                                writable=False,
                            )
                            l_prev_t = tle.dsa.to_tensor(
                                tle.dsa.subview(
                                    l_buf, [t_off, 0], [ROW_TILE, 1], [1, 1]
                                ),
                                writable=False,
                            )
                            row_c_off = c_sub_base + (t_off + offs_r)[:, None] * 128

                            c0 = tl.load(C + row_c_off + offs_128[None, :])
                            if HAS_ROPE:
                                r0 = tl.load(R + row_c_off + offs_128[None, :])
                            if NCHUNKS >= 2:
                                if v_active >= 2:
                                    c1 = tl.load(
                                        C + row_c_off + (M * 128 + offs_128)[None, :]
                                    )
                                    if HAS_ROPE:
                                        r1 = tl.load(
                                            R
                                            + row_c_off
                                            + (M * 128 + offs_128)[None, :]
                                        )
                                else:
                                    c1 = tl.zeros((ROW_TILE, 128), dtype=tl.int32)
                                    if HAS_ROPE:
                                        r1 = tl.zeros((ROW_TILE, 128), dtype=tl.float32)
                            if HAS_ROPE:
                                s0 = (c0.to(tl.float32) + r0) * (qs_t * kr0)
                            else:
                                s0 = c0.to(tl.float32) * (qs_t * kr0)
                            t_max = s0

                            if NCHUNKS >= 3:
                                if v_active >= 3:
                                    c2 = tl.load(
                                        C
                                        + row_c_off
                                        + (2 * M * 128 + offs_128)[None, :]
                                    )
                                    if HAS_ROPE:
                                        r2 = tl.load(
                                            R
                                            + row_c_off
                                            + (2 * M * 128 + offs_128)[None, :]
                                        )
                                else:
                                    c2 = tl.zeros((ROW_TILE, 128), dtype=tl.int32)
                                    if HAS_ROPE:
                                        r2 = tl.zeros((ROW_TILE, 128), dtype=tl.float32)
                            if NCHUNKS >= 2:
                                if v_active >= 2:
                                    if HAS_ROPE:
                                        s1 = (c1.to(tl.float32) + r1) * (qs_t * kr1)
                                    else:
                                        s1 = c1.to(tl.float32) * (qs_t * kr1)
                                    t_max = tl.maximum(
                                        t_max, s1, propagate_nan=tl.PropagateNan.ALL
                                    )
                                else:
                                    s1 = tl.full(
                                        (ROW_TILE, 128),
                                        -float("inf"),
                                        dtype=tl.float32,
                                    )
                            if NCHUNKS >= 3:
                                if v_active >= 3:
                                    if HAS_ROPE:
                                        s2 = (c2.to(tl.float32) + r2) * (qs_t * kr2)
                                    else:
                                        s2 = c2.to(tl.float32) * (qs_t * kr2)
                                    t_max = tl.maximum(
                                        t_max, s2, propagate_nan=tl.PropagateNan.ALL
                                    )
                                else:
                                    s2 = tl.full(
                                        (ROW_TILE, 128),
                                        -float("inf"),
                                        dtype=tl.float32,
                                    )

                            m_local = tl.max(t_max, axis=1, keep_dims=True)
                            m_now = tl.maximum(
                                m_prev_t, m_local, propagate_nan=tl.PropagateNan.ALL
                            )
                            alpha_t = tl.exp(m_prev_t - m_now)
                            beta_t = tl.exp(m_local - m_now)
                            l_prev_scaled = l_prev_t * alpha_t

                            row_p_off = (t_off + offs_r)[:, None] * 128
                            weight0 = tl.exp(s0 - m_local)
                            prob_sum = weight0
                            tl.store(
                                P + p_hi_base + row_p_off + offs_128[None, :],
                                _quantize_s8_rint_f16(weight0.to(tl.float16) * ks_s0),
                            )
                            if NCHUNKS >= 2:
                                if v_active >= 2:
                                    weight1 = tl.exp(s1 - m_local)
                                    prob_sum = prob_sum + weight1
                                    tl.store(
                                        P
                                        + p_hi_base
                                        + row_p_off
                                        + (M * 128 + offs_128)[None, :],
                                        _quantize_s8_rint_f16(
                                            weight1.to(tl.float16) * ks_s1
                                        ),
                                    )
                            if NCHUNKS >= 3:
                                if v_active >= 3:
                                    weight2 = tl.exp(s2 - m_local)
                                    prob_sum = prob_sum + weight2
                                    tl.store(
                                        P
                                        + p_hi_base
                                        + row_p_off
                                        + (2 * M * 128 + offs_128)[None, :],
                                        _quantize_s8_rint_f16(
                                            weight2.to(tl.float16) * ks_s2
                                        ),
                                    )

                            local_sum = tl.sum(prob_sum, axis=1, keep_dims=True)
                            l_now = l_prev_scaled + local_sum * beta_t
                            inv_l_now = 1.0 / tl.maximum(
                                l_now, 1.0e-30, propagate_nan=tl.PropagateNan.ALL
                            )
                            acc_scale_t = l_prev_scaled * inv_l_now
                            step_t = (
                                (ks_max_s * (DEQ_INV_SCALE_FP16 / 127.0))
                                * beta_t
                                * inv_l_now
                            )

                            if tl.min(l_now) < FAST_L_SUM_THRESHOLD:
                                sub_lo_mask = sub_lo_mask | (1 << t)
                                sc0 = tl.load(C + row_c_off + offs_128[None, :]).to(
                                    tl.float32
                                )
                                if HAS_ROPE:
                                    sc0 = sc0 + tl.load(
                                        R + row_c_off + offs_128[None, :]
                                    )
                                wf0 = tl.exp(sc0 * (qs_t * kr0) - m_local)
                                rf0 = wf0 * kr0
                                t_sum_f = wf0
                                peak_f = tl.abs(rf0)
                                if NCHUNKS >= 2:
                                    if v_active >= 2:
                                        sc1 = tl.load(
                                            C
                                            + row_c_off
                                            + (M * 128 + offs_128)[None, :]
                                        ).to(tl.float32)
                                        # Keep sparse_window_pipeline inline; splitting or
                                        # unwrapping triggers BiShengIR UB overflow (+20%).
                                        if HAS_ROPE:  # ops-lint: ignore[DEEP_NESTING]
                                            sc1 = sc1 + tl.load(
                                                R
                                                + row_c_off
                                                + (M * 128 + offs_128)[None, :]
                                            )
                                        wf1 = tl.exp(sc1 * (qs_t * kr1) - m_local)
                                        rf1 = wf1 * kr1
                                        t_sum_f = t_sum_f + wf1
                                        peak_f = tl.maximum(
                                            peak_f,
                                            tl.abs(rf1),
                                            propagate_nan=tl.PropagateNan.ALL,
                                        )
                                    else:
                                        rf1 = tl.zeros(
                                            (ROW_TILE, 128), dtype=tl.float32
                                        )
                                if NCHUNKS >= 3:
                                    if v_active >= 3:
                                        sc2 = tl.load(
                                            C
                                            + row_c_off
                                            + (2 * M * 128 + offs_128)[None, :]
                                        ).to(tl.float32)
                                        if HAS_ROPE:
                                            sc2 = sc2 + tl.load(
                                                R
                                                + row_c_off
                                                + (2 * M * 128 + offs_128)[None, :]
                                            )
                                        wf2 = tl.exp(sc2 * (qs_t * kr2) - m_local)
                                        rf2 = wf2 * kr2
                                        t_sum_f = t_sum_f + wf2
                                        peak_f = tl.maximum(
                                            peak_f,
                                            tl.abs(rf2),
                                            propagate_nan=tl.PropagateNan.ALL,
                                        )
                                    else:
                                        rf2 = tl.zeros(
                                            (ROW_TILE, 128), dtype=tl.float32
                                        )
                                l_now = (
                                    l_prev_scaled
                                    + tl.sum(t_sum_f, axis=1, keep_dims=True) * beta_t
                                )
                                pk_t = tl.max(peak_f, axis=1, keep_dims=True)
                                inv_pk = tl.where(
                                    pk_t > 0.0,
                                    127.0 / tl.maximum(pk_t, 1.0e-30),
                                    0.0,
                                )
                                inv_l_now = 1.0 / tl.maximum(
                                    l_now, 1.0e-30, propagate_nan=tl.PropagateNan.ALL
                                )
                                acc_scale_t = l_prev_scaled * inv_l_now
                                step_t = (
                                    (pk_t * (DEQ_INV_SCALE_FP16 / 127.0))
                                    * beta_t
                                    * inv_l_now
                                )
                                qf0 = rf0 * inv_pk
                                qh0 = _quantize_s8_rint(qf0)
                                tl.store(
                                    P + p_hi_base + row_p_off + offs_128[None, :], qh0
                                )
                                tl.store(
                                    P + p_lo_base + row_p_off + offs_128[None, :],
                                    _quantize_s8_rint(
                                        (qf0 - qh0.to(tl.float32)) * 127.0
                                    ),
                                )
                                if NCHUNKS >= 2:
                                    if v_active >= 2:
                                        qf1 = rf1 * inv_pk
                                        qh1 = _quantize_s8_rint(qf1)
                                        tl.store(
                                            P
                                            + p_hi_base
                                            + row_p_off
                                            + (M * 128 + offs_128)[None, :],
                                            qh1,
                                        )
                                        tl.store(
                                            P
                                            + p_lo_base
                                            + row_p_off
                                            + (M * 128 + offs_128)[None, :],
                                            _quantize_s8_rint(
                                                (qf1 - qh1.to(tl.float32)) * 127.0
                                            ),
                                        )
                                if NCHUNKS >= 3:
                                    if v_active >= 3:
                                        qf2 = rf2 * inv_pk
                                        qh2 = _quantize_s8_rint(qf2)
                                        tl.store(
                                            P
                                            + p_hi_base
                                            + row_p_off
                                            + (2 * M * 128 + offs_128)[None, :],
                                            qh2,
                                        )
                                        tl.store(
                                            P
                                            + p_lo_base
                                            + row_p_off
                                            + (2 * M * 128 + offs_128)[None, :],
                                            _quantize_s8_rint(
                                                (qf2 - qh2.to(tl.float32)) * 127.0
                                            ),
                                        )

                            tle.dsa.to_buffer(
                                m_now,
                                bind_buffer=tle.dsa.subview(
                                    m_buf, [t_off, 0], [ROW_TILE, 1], [1, 1]
                                ),
                            )
                            tle.dsa.to_buffer(
                                l_now,
                                bind_buffer=tle.dsa.subview(
                                    l_buf, [t_off, 0], [ROW_TILE, 1], [1, 1]
                                ),
                            )
                            tle.dsa.to_buffer(
                                acc_scale_t.to(AS_DTYPE),
                                bind_buffer=tle.dsa.subview(
                                    alpha_buf,
                                    [v_slot * SUB_M + t_off, 0],
                                    [ROW_TILE, 1],
                                    [1, 1],
                                ),
                            )
                            tle.dsa.to_buffer(
                                step_t.to(AS_DTYPE),
                                bind_buffer=tle.dsa.subview(
                                    step_buf,
                                    [v_slot * SUB_M + t_off, 0],
                                    [ROW_TILE, 1],
                                    [1, 1],
                                ),
                            )
                    elif not use_fast_win:
                        v0 = kr0 > -float("inf")
                        ks0 = tl.where(v0, kr0, 0.0)
                        if NCHUNKS >= 2:
                            v1 = kr1 > -float("inf")
                            ks1 = tl.where(v1, kr1, 0.0)
                        if NCHUNKS >= 3:
                            v2 = kr2 > -float("inf")
                            ks2 = tl.where(v2, kr2, 0.0)
                        for t in range(NUM_TILES):
                            t_off = t * ROW_TILE
                            qs_t = tle.dsa.to_tensor(
                                tle.dsa.subview(
                                    qs_buf, [t_off, 0], [ROW_TILE, 1], [1, 1]
                                ),
                                writable=False,
                            )
                            m_prev_t = tle.dsa.to_tensor(
                                tle.dsa.subview(
                                    m_buf, [t_off, 0], [ROW_TILE, 1], [1, 1]
                                ),
                                writable=False,
                            )
                            l_prev_t = tle.dsa.to_tensor(
                                tle.dsa.subview(
                                    l_buf, [t_off, 0], [ROW_TILE, 1], [1, 1]
                                ),
                                writable=False,
                            )
                            row_c_off = c_sub_base + (t_off + offs_r)[:, None] * 128

                            g0 = tl.load(C + row_c_off + offs_128[None, :]).to(
                                tl.float32
                            )
                            if HAS_ROPE:
                                g0 = g0 + tl.load(R + row_c_off + offs_128[None, :])
                            s0 = tl.where(v0, g0 * (qs_t * ks0), -float("inf"))
                            t_max = s0
                            if NCHUNKS >= 2:
                                if v_active >= 2:
                                    g1 = tl.load(
                                        C + row_c_off + (M * 128 + offs_128)[None, :]
                                    ).to(tl.float32)
                                    if HAS_ROPE:
                                        g1 = g1 + tl.load(
                                            R
                                            + row_c_off
                                            + (M * 128 + offs_128)[None, :]
                                        )
                                    s1 = tl.where(v1, g1 * (qs_t * ks1), -float("inf"))
                                else:
                                    s1 = tl.full(
                                        (ROW_TILE, 128),
                                        -float("inf"),
                                        dtype=tl.float32,
                                    )
                                t_max = tl.maximum(
                                    t_max, s1, propagate_nan=tl.PropagateNan.ALL
                                )
                            if NCHUNKS >= 3:
                                if v_active >= 3:
                                    g2 = tl.load(
                                        C
                                        + row_c_off
                                        + (2 * M * 128 + offs_128)[None, :]
                                    ).to(tl.float32)
                                    if HAS_ROPE:
                                        g2 = g2 + tl.load(
                                            R
                                            + row_c_off
                                            + (2 * M * 128 + offs_128)[None, :]
                                        )
                                    s2 = tl.where(v2, g2 * (qs_t * ks2), -float("inf"))
                                else:
                                    s2 = tl.full(
                                        (ROW_TILE, 128),
                                        -float("inf"),
                                        dtype=tl.float32,
                                    )
                                t_max = tl.maximum(
                                    t_max, s2, propagate_nan=tl.PropagateNan.ALL
                                )

                            m_local = tl.max(t_max, axis=1, keep_dims=True)
                            safe_local = tl.where(m_local > -float("inf"), m_local, 0.0)
                            if vg == 0:
                                m_now = m_local
                                beta_t = tl.where(m_local > -float("inf"), 1.0, 0.0)
                                l_prev_scaled = tl.zeros(
                                    (ROW_TILE, 1), dtype=tl.float32
                                )
                            else:
                                m_now = tl.maximum(
                                    m_prev_t, m_local, propagate_nan=tl.PropagateNan.ALL
                                )
                                safe_now = tl.where(m_now > -float("inf"), m_now, 0.0)
                                alpha_t = tl.exp(m_prev_t - safe_now)
                                beta_t = tl.exp(m_local - safe_now)
                                l_prev_scaled = l_prev_t * alpha_t

                            w0 = tl.exp(s0 - safe_local)
                            t_sum = w0
                            rk0 = w0 * ks0
                            high_t = tl.abs(rk0)
                            if NCHUNKS >= 2:
                                w1 = tl.exp(s1 - safe_local)
                                t_sum = t_sum + w1
                                rk1 = w1 * ks1
                                high_t = tl.maximum(
                                    high_t,
                                    tl.abs(rk1),
                                    propagate_nan=tl.PropagateNan.ALL,
                                )
                            if NCHUNKS >= 3:
                                w2 = tl.exp(s2 - safe_local)
                                t_sum = t_sum + w2
                                rk2 = w2 * ks2
                                high_t = tl.maximum(
                                    high_t,
                                    tl.abs(rk2),
                                    propagate_nan=tl.PropagateNan.ALL,
                                )

                            local_sum = tl.sum(t_sum, axis=1, keep_dims=True)
                            l_now = (
                                local_sum
                                if vg == 0
                                else (l_prev_scaled + local_sum * beta_t)
                            )
                            has_any = tl.max(local_sum) > 0.0
                            tile_need_lo = has_any & (
                                ks_outlier
                                | (tl.min(l_now) < FAST_L_SUM_THRESHOLD)
                                | (tl.max(local_sum) <= 64.0)
                            )
                            sub_lo_mask = sub_lo_mask | (
                                tl.where(tile_need_lo, 1, 0).to(tl.int32) << t
                            )

                            peak_t = tl.max(high_t, axis=1, keep_dims=True)
                            inv_step = tl.where(
                                peak_t > 0.0,
                                127.0 / tl.maximum(peak_t, 1.0e-30),
                                0.0,
                            )
                            inv_l_now = tl.where(
                                l_now > 0.0,
                                1.0 / tl.maximum(l_now, 1.0e-30),
                                0.0,
                            )
                            acc_scale_t = l_prev_scaled * inv_l_now
                            step_t = (
                                (peak_t * (DEQ_INV_SCALE_FP16 / 127.0))
                                * beta_t
                                * inv_l_now
                            )

                            row_p_off = (t_off + offs_r)[:, None] * 128
                            q_f0 = rk0 * inv_step
                            q_hi0 = _quantize_s8_rint(q_f0)
                            tl.store(
                                P + p_hi_base + row_p_off + offs_128[None, :], q_hi0
                            )
                            if tile_need_lo:
                                tl.store(
                                    P + p_lo_base + row_p_off + offs_128[None, :],
                                    _quantize_s8_rint(
                                        (q_f0 - q_hi0.to(tl.float32)) * 127.0
                                    ),
                                )
                            if NCHUNKS >= 2:
                                if v_active >= 2:
                                    q_f1 = rk1 * inv_step
                                    q_hi1 = _quantize_s8_rint(q_f1)
                                    tl.store(
                                        P
                                        + p_hi_base
                                        + row_p_off
                                        + (M * 128 + offs_128)[None, :],
                                        q_hi1,
                                    )
                                    if tile_need_lo:
                                        tl.store(
                                            P
                                            + p_lo_base
                                            + row_p_off
                                            + (M * 128 + offs_128)[None, :],
                                            _quantize_s8_rint(
                                                (q_f1 - q_hi1.to(tl.float32)) * 127.0
                                            ),
                                        )
                            if NCHUNKS >= 3:
                                if v_active >= 3:
                                    q_f2 = rk2 * inv_step
                                    q_hi2 = _quantize_s8_rint(q_f2)
                                    tl.store(
                                        P
                                        + p_hi_base
                                        + row_p_off
                                        + (2 * M * 128 + offs_128)[None, :],
                                        q_hi2,
                                    )
                                    if tile_need_lo:
                                        tl.store(
                                            P
                                            + p_lo_base
                                            + row_p_off
                                            + (2 * M * 128 + offs_128)[None, :],
                                            _quantize_s8_rint(
                                                (q_f2 - q_hi2.to(tl.float32)) * 127.0
                                            ),
                                        )

                            tle.dsa.to_buffer(
                                m_now,
                                bind_buffer=tle.dsa.subview(
                                    m_buf, [t_off, 0], [ROW_TILE, 1], [1, 1]
                                ),
                            )
                            tle.dsa.to_buffer(
                                l_now,
                                bind_buffer=tle.dsa.subview(
                                    l_buf, [t_off, 0], [ROW_TILE, 1], [1, 1]
                                ),
                            )
                            tle.dsa.to_buffer(
                                acc_scale_t.to(AS_DTYPE),
                                bind_buffer=tle.dsa.subview(
                                    alpha_buf,
                                    [v_slot * SUB_M + t_off, 0],
                                    [ROW_TILE, 1],
                                    [1, 1],
                                ),
                            )
                            tle.dsa.to_buffer(
                                step_t.to(AS_DTYPE),
                                bind_buffer=tle.dsa.subview(
                                    step_buf,
                                    [v_slot * SUB_M + t_off, 0],
                                    [ROW_TILE, 1],
                                    [1, 1],
                                ),
                            )

                    # Unique per-step Flags slot + 32B PIPE_MTE3 store guarantees
                    # AIC never observes a stale scalar D-cache line.
                    sub_need_lo = tl.where(sub_lo_mask != 0, 1, 0).to(tl.int32)
                    v_f_off = (
                        flag_core_base + v_step
                    ) * FLAG_SLOT_I32 + sub_id * FLAG_SUB_I32
                    tl.store(
                        Flags + v_f_off + offs_8,
                        tl.zeros((8,), dtype=tl.int32) + sub_need_lo,
                    )
                    v_step += 1
                    _sync_vc_p(v_slot, False)

                    if vg > 0:
                        _sync_cv(v_prev, 2, True)
                        prev_idx = (core * 2 + v_prev).to(tl.int64)
                        pv_hi_base = prev_idx * (2 * M * 512) + sub * 512
                        pv_lo_base = pv_hi_base + M * 512
                        if USE_PV_DB:
                            use_pv_fast = (vg > 1) & (prev_lo_mask == 0)
                        else:
                            use_pv_fast = False
                        if use_pv_fast:
                            _vec_accum_pv_fast_db(
                                PV_h,
                                acc_buf,
                                alpha_buf,
                                step_buf,
                                pv_hi_base,
                                v_prev,
                                offs_r,
                                offs_512,
                                SUB_M,
                                ROW_TILE,
                                NUM_TILES,
                            )
                        else:
                            for t in range(NUM_TILES):
                                t_off = t * ROW_TILE
                                prior_lo = (prev_lo_mask >> t) & 1
                                al_h = tle.dsa.to_tensor(
                                    tle.dsa.subview(
                                        alpha_buf,
                                        [v_prev * SUB_M + t_off, 0],
                                        [ROW_TILE, 1],
                                        [1, 1],
                                    ),
                                    writable=False,
                                ).to(tl.float16)
                                st_h = tle.dsa.to_tensor(
                                    tle.dsa.subview(
                                        step_buf,
                                        [v_prev * SUB_M + t_off, 0],
                                        [ROW_TILE, 1],
                                        [1, 1],
                                    ),
                                    writable=False,
                                ).to(tl.float16)
                                pv_off = (t_off + offs_r)[:, None] * 512 + offs_512[
                                    None, :
                                ]
                                if prior_lo != 0:
                                    upd_h = tl.load(
                                        PV_h + pv_hi_base + pv_off
                                    ) + tl.load(PV_h + pv_lo_base + pv_off) * tl.full(
                                        (), 1.0 / 127.0, dtype=tl.float16
                                    )
                                else:
                                    upd_h = tl.load(PV_h + pv_hi_base + pv_off)
                                acc_sv = tle.dsa.subview(
                                    acc_buf, [t_off, 0], [ROW_TILE, 512], [1, 1]
                                )
                                if vg == 1:
                                    acc_new = upd_h * st_h
                                else:
                                    acc_new = (
                                        tle.dsa.to_tensor(acc_sv, writable=False) * al_h
                                        + upd_h * st_h
                                    )
                                tle.dsa.to_buffer(acc_new, bind_buffer=acc_sv)

                    if has_nxt2:
                        if INTERLEAVE and NCHUNKS > NUM_TILES:
                            # Active for M=64, !has_rope, NCHUNKS=3, ROW_TILE=16 (NUM_TILES=2):
                            # two 16-row tiles gather chunks 0 and 1, leaving chunk 2 here.
                            if first_tile != 0:
                                sub_off_c2 = sub_id * 64
                                _gather_chunk_32(
                                    K,
                                    KR,
                                    KS,
                                    Indices,
                                    K_ws,
                                    KR_ws,
                                    KS_ws,
                                    ind_base + n2_pos + 256 + sub_off_c2,
                                    v_kn2 * (G_TOKENS * 512),
                                    v_kn2 * (G_TOKENS * 64),
                                    v_ks4_n2 * G_TOKENS,
                                    256 + sub_off_c2,
                                    offs_8,
                                    offs_32,
                                    offs_64,
                                    offs_512,
                                    HAS_ROPE,
                                    SMALL_CACHE,
                                )
                        if first_tile == 0:
                            if STREAM_32:  # ops-lint: ignore[DEEP_NESTING]
                                _vec_gather_window_32(
                                    K,
                                    KR,
                                    KS,
                                    Indices,
                                    K_ws,
                                    KR_ws,
                                    KS_ws,
                                    ind_base,
                                    v_kn2 * (G_TOKENS * 512),
                                    v_kn2 * (G_TOKENS * 64),
                                    v_ks4_n2 * G_TOKENS,
                                    n2_pos,
                                    v_s_end,
                                    TOTAL_TOKENS,
                                    sub_id,
                                    offs_8,
                                    offs_32,
                                    offs_64,
                                    offs_512,
                                    HAS_ROPE,
                                    NCHUNKS,
                                    SMALL_CACHE,
                                )
                            else:
                                _vec_gather_window(
                                    K,
                                    KR,
                                    KS,
                                    Indices,
                                    K_ws,
                                    KR_ws,
                                    KS_ws,
                                    ind_base,
                                    v_kn2 * (G_TOKENS * 512),
                                    v_kn2 * (G_TOKENS * 64),
                                    v_ks4_n2 * G_TOKENS,
                                    n2_pos,
                                    v_s_end,
                                    TOTAL_TOKENS,
                                    sub_id,
                                    offs_8,
                                    offs_64,
                                    offs_512,
                                    HAS_ROPE,
                                    NCHUNKS,
                                    SMALL_CACHE,
                                )
                        _sync_vc_g3(v_k3_n2, False)
                        v_k3_n2 = tl.where(v_k3_n2 == 2, 0, v_k3_n2 + 1)

                    prev_lo_mask = sub_lo_mask

                # All QK/C/R reads for this task have finished; release Cube to start
                # the next task's Q-load/QK while Vector drains the final PV.
                al.sync_block_set("vector", "cube", 6, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)

                # Epilogue: consume final window PV and emit outputs or split partials.
                last = (v_groups - 1) & 1
                _sync_cv(last, 2, True)
                last_idx = (core * 2 + last).to(tl.int64)
                pv_hi_base = last_idx * (2 * M * 512) + sub * 512
                pv_lo_base = pv_hi_base + M * 512

                for t in range(NUM_TILES):
                    t_off = t * ROW_TILE
                    last_lo = (prev_lo_mask >> t) & 1
                    m_t = tle.dsa.to_tensor(
                        tle.dsa.subview(m_buf, [t_off, 0], [ROW_TILE, 1], [1, 1]),
                        writable=False,
                    )
                    l_t = tle.dsa.to_tensor(
                        tle.dsa.subview(l_buf, [t_off, 0], [ROW_TILE, 1], [1, 1]),
                        writable=False,
                    )
                    al_h = tle.dsa.to_tensor(
                        tle.dsa.subview(
                            alpha_buf, [last * SUB_M + t_off, 0], [ROW_TILE, 1], [1, 1]
                        ),
                        writable=False,
                    ).to(tl.float16)
                    st_h = tle.dsa.to_tensor(
                        tle.dsa.subview(
                            step_buf, [last * SUB_M + t_off, 0], [ROW_TILE, 1], [1, 1]
                        ),
                        writable=False,
                    ).to(tl.float16)
                    pv_off = (t_off + offs_r)[:, None] * 512 + offs_512[None, :]
                    if last_lo != 0:
                        upd_h = tl.load(PV_h + pv_hi_base + pv_off) + tl.load(
                            PV_h + pv_lo_base + pv_off
                        ) * tl.full((), 1.0 / 127.0, dtype=tl.float16)
                    else:
                        upd_h = tl.load(PV_h + pv_hi_base + pv_off)
                    if v_groups == 1:
                        acc_fin_h = upd_h * st_h
                    else:
                        acc_sv = tle.dsa.subview(
                            acc_buf, [t_off, 0], [ROW_TILE, 512], [1, 1]
                        )
                        acc_fin_h = (
                            tle.dsa.to_tensor(acc_sv, writable=False) * al_h
                            + upd_h * st_h
                        )

                    is_empty = l_t <= 0.0
                    if IS_SPLIT:
                        ps_base = (
                            (v_row.to(tl.int64) * SPLITS + v_split) * H + h_sub + t_off
                        )
                        tl.store(
                            PartM + ps_base + offs_r,
                            tl.where(is_empty, -float("inf"), m_t).reshape(ROW_TILE),
                        )
                        tl.store(
                            PartL + ps_base + offs_r,
                            tl.where(is_empty, 0.0, l_t).reshape(ROW_TILE),
                        )
                        p_out = tl.where(
                            is_empty, tl.full((), 0.0, dtype=tl.float16), acc_fin_h
                        )
                        tl.store(
                            PartOut
                            + (ps_base + offs_r)[:, None] * 512
                            + offs_512[None, :],
                            p_out,
                        )
                    else:
                        safe_lse = tl.where(
                            is_empty,
                            0.0,
                            m_t + tl.log(tl.maximum(l_t, 1.0e-30)),
                        )
                        lse_t = tl.where(is_empty, float("inf"), safe_lse)
                        r_idx = row_base + t_off + offs_r
                        tl.store(Lse + r_idx, lse_t.reshape(ROW_TILE))
                        out_f = tl.where(is_empty, 0.0, acc_fin_h.to(tl.float32))
                        tl.store(
                            Out + r_idx[:, None] * 512 + offs_512[None, :],
                            out_f.to(tl.bfloat16),
                        )

        if IS_SPLIT:
            _vec_merge_splits(
                PartOut,
                PartM,
                PartL,
                Out,
                Lse,
                ROWS,
                core,
                sub_id,
                offs_512,
                CORES,
                SPLITS,
                H,
            )


logger = logging.getLogger(__name__)

SUPPORTED_HEADS = (16, 32, 64, 128)
SUPPORTED_ROPE_DIMS = (0, D_ROPE)


def _cdiv(a: int, b: int) -> int:
    return (a + b - 1) // b


def _select_schedule(
    rows: int,
    heads: int,
    topk: int,
    has_rope: bool,
) -> tuple[int, int, int, int, int]:
    """Choose (m, nchunks, splits, cores, max_steps_per_core)."""
    m = heads
    base_tasks = rows * (heads // m)
    total_chunks = _cdiv(topk, 128)

    splits = 1
    # Split-KV pays a cross-core sync_block_all and partial merge (~22 us), so only
    # enable it when topk is long enough (>= 1536 tokens) that the saved work pays back.
    if base_tasks < MAX_AIC_CORES and total_chunks >= 12:
        best_score = base_tasks / MAX_AIC_CORES
        for cand in (2, 4, 5, 8):
            if cand > total_chunks:
                break
            if cand == 8 and (base_tasks > 4 or total_chunks < 16):
                continue
            tasks = base_tasks * cand
            waves = _cdiv(tasks, MAX_AIC_CORES)
            util = tasks / (waves * MAX_AIC_CORES)
            if util > best_score + 0.05:
                best_score = util
                splits = cand
    elif base_tasks <= 128 and total_chunks >= 24:
        base_waves = _cdiv(base_tasks, MAX_AIC_CORES)
        base_util = base_tasks / (base_waves * MAX_AIC_CORES)
        if base_util < 0.85:
            best_score = base_util
            for cand in (2, 3, 4):
                if total_chunks // cand < 5 or base_tasks * cand > 256:
                    continue
                tasks = base_tasks * cand
                waves = _cdiv(tasks, MAX_AIC_CORES)
                util = tasks / (waves * MAX_AIC_CORES)
                if util > best_score + 0.08:
                    best_score = util
                    splits = cand

    chunks_per_split = _cdiv(total_chunks, splits)
    if (not has_rope) and m == 64 and chunks_per_split >= 12:
        max_nchunks = 3
    else:
        max_nchunks = 2 if (m == 64 and not has_rope) or (m == 128 and has_rope) else 3
    nchunks = 1 if chunks_per_split <= 1 else max_nchunks
    total_tasks = base_tasks * splits
    cores = min(MAX_AIC_CORES, total_tasks)
    max_windows = _cdiv(chunks_per_split, nchunks)
    max_steps_per_core = _cdiv(total_tasks, cores) * max_windows
    return m, nchunks, splits, cores, max_steps_per_core


def _window_config(
    m: int,
    nchunks: int,
    has_rope: bool,
) -> tuple[int, bool]:
    """Choose the softmax row tile and whether to overlap it with the next gather."""
    if m != 64:
        return (16 if 32 <= m < 128 and nchunks < 3 else 8), False
    if nchunks == 3:
        return (16 if not has_rope else 8), True
    # On stock FlagTree, 16 rows with RoPE can exceed 192 KiB of UB.
    row_tile = 16 if nchunks == 2 and not has_rope else 8
    return row_tile, row_tile == 16 or nchunks == 3


def flash_mla_sparse_fwd_w8a8(
    q_nope: torch.Tensor,
    q_rope: torch.Tensor,
    k_cache_lora: torch.Tensor,
    k_cache_rope: torch.Tensor,
    q_scale: torch.Tensor,
    k_scale: torch.Tensor,
    indices: torch.Tensor,
    softmax_scale: Optional[float] = None,
    attn_sink: Optional[torch.Tensor] = None,
    topk_length: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sparse INT8 MLA forward using pure Triton 2D AIV gather and native Cube MMA.

    Accepts q_nope [B, Q, H, 512] int8, q_rope [B, Q, H, R] bfloat16 (R in {0, 64}),
    paged k_cache_lora [P, 64, (1,) 512] int8, k_cache_rope [P, 64, (1,) R] bfloat16,
    per-token float32 scales q_scale [B, Q, H, 1] and k_scale [P, 64, (1,) 1], and
    int32 physical token indices [B, Q, topk]. Returns bfloat16 output [B, Q, H, 512]
    and natural-log float32 LSE [B, H, Q].
    """
    logger.debug("GEMS_ASCEND FLASH_MLA_SPARSE_FWD_W8A8")
    if softmax_scale is not None and (
        isinstance(softmax_scale, bool) or not isinstance(softmax_scale, (int, float))
    ):
        raise TypeError("softmax_scale must be a Python number or None")
    if q_nope.dtype is not torch.int8 or k_cache_lora.dtype is not torch.int8:
        raise TypeError("Ascend sparse MLA requires int8 NoPE tensors")
    if q_rope.dtype is not torch.bfloat16 or k_cache_rope.dtype is not torch.bfloat16:
        raise TypeError("Ascend sparse MLA requires bfloat16 RoPE tensors")
    if q_scale.dtype is not torch.float32 or k_scale.dtype is not torch.float32:
        raise TypeError("q_scale and k_scale must have dtype float32")
    if indices.dtype is not torch.int32:
        raise TypeError("indices must have dtype int32")

    q_shape = q_nope.shape
    k_shape = k_cache_lora.shape
    i_shape = indices.shape
    if len(q_shape) != 4 or len(k_shape) not in (3, 4) or len(i_shape) != 3:
        raise ValueError("Expected rank-4 q_nope, rank-3/4 cache and rank-3 indices")
    batch, query_length, heads, dim = q_shape
    if heads not in SUPPORTED_HEADS or dim != D_CKV:
        raise ValueError("Expected H in (16, 32, 64, 128) and head dim 512")

    qr_shape = q_rope.shape
    if (
        len(qr_shape) != 4
        or qr_shape[0] != batch
        or qr_shape[1] != query_length
        or qr_shape[2] != heads
        or qr_shape[3] not in SUPPORTED_ROPE_DIMS
    ):
        raise ValueError("q_rope must have shape [B, Q, H, 0 or 64]")
    rope_dim = qr_shape[3]
    has_rope = rope_dim != 0

    scale = (
        (D_CKV + rope_dim) ** -0.5 if softmax_scale is None else float(softmax_scale)
    )
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError("softmax_scale must be finite and positive")

    pages = k_shape[0]
    cache_prefix = k_shape[:-1]
    if k_shape[-1] != D_CKV or cache_prefix[1:] not in ((PAGE_SIZE,), (PAGE_SIZE, 1)):
        raise ValueError("Expected paged KV cache with page=64, Dv=512 and one KV head")
    if k_cache_rope.shape != (*cache_prefix, rope_dim):
        raise ValueError("k_cache_rope must match k_cache_lora prefix and RoPE dim")
    if q_scale.shape != (batch, query_length, heads, 1) or k_scale.shape != (
        *cache_prefix,
        1,
    ):
        raise ValueError("Scale shapes must match query and KV cache prefixes")

    topk = i_shape[2]
    if i_shape[0] != batch or i_shape[1] != query_length:
        raise ValueError("indices must have shape [B, Q, topk]")

    device = q_nope.device
    if device.type != "npu":
        raise ValueError("Ascend sparse MLA requires NPU tensors")
    if not ascend_mla_available():
        raise NotImplementedError("Ascend sparse W8A8 MLA requires FlagTree on Ascend")

    if (
        q_rope.device != device
        or k_cache_lora.device != device
        or k_cache_rope.device != device
        or q_scale.device != device
        or k_scale.device != device
        or indices.device != device
    ):
        raise ValueError(f"All tensors must be on {device}")
    if not (
        q_nope.is_contiguous()
        and q_rope.is_contiguous()
        and k_cache_lora.is_contiguous()
        and k_cache_rope.is_contiguous()
        and q_scale.is_contiguous()
        and k_scale.is_contiguous()
        and indices.is_contiguous()
    ):
        raise ValueError("Ascend sparse MLA requires contiguous input tensors")

    has_sink = attn_sink is not None
    if has_sink:
        if attn_sink.dtype is not torch.float32:
            raise TypeError("attn_sink must have dtype float32")
        if (
            attn_sink.device != device
            or attn_sink.shape != (heads,)
            or not attn_sink.is_contiguous()
        ):
            raise ValueError("attn_sink must be contiguous float32 [H] on NPU")

    has_topk_len = topk_length is not None
    if has_topk_len:
        if topk_length.dtype is not torch.int32:
            raise TypeError("topk_length must have dtype int32")
        valid_tl_shapes = (
            ((batch,), (batch, 1)) if query_length == 1 else ((batch, query_length),)
        )
        if (
            topk_length.device != device
            or topk_length.shape not in valid_tl_shapes
            or not topk_length.is_contiguous()
        ):
            raise ValueError(
                "topk_length must be contiguous int32 [B] (when Q=1) or [B, Q] on NPU"
            )

    out = torch.empty(
        (batch, query_length, heads, D_CKV), device=device, dtype=torch.bfloat16
    )
    lse = torch.empty((batch, heads, query_length), device=device, dtype=torch.float32)
    rows = batch * query_length
    if rows == 0:
        return out, lse

    if not has_sparse_mla_ops():
        raise NotImplementedError(
            "Ascend sparse W8A8 MLA requires FlagTree TLE @dialect(name='cann') "
            "raw Cube ops"
        )
    dev_idx = device.index if device.index is not None else 0
    if pages == 0 or topk == 0:
        with torch.npu.device(dev_idx):
            total_out_rows = rows * heads
            grid = min(MAX_AIC_CORES * 2, total_out_rows)
            empty_sparse_kernel[(grid,)](out, lse, total_out_rows, grid)
        return out, lse

    # Invalid/OOB gathered tokens are encoded as -inf in KS_ws so arbitrary
    # finite signed k_scale values work without a host-syncing pre-scan.

    total_tokens = pages * PAGE_SIZE
    m, nchunks, splits, cores, max_steps_per_core = _select_schedule(
        rows,
        heads,
        topk,
        has_rope,
    )
    window_config = _window_config(m, nchunks, has_rope) if nchunks > 1 else ()
    stream = current_npu_stream(dev_idx)
    scratch = get_sparse_scratch(
        device,
        dev_idx,
        stream,
        cores,
        m,
        nchunks,
        has_rope,
        splits,
        rows,
        heads,
        max_steps_per_core,
    )

    qr_arg = q_rope if has_rope else out
    kr_arg = k_cache_rope if has_rope else out
    topk_len_arg = topk_length if has_topk_len else indices
    lse_buf = (
        lse
        if query_length == 1
        else torch.empty((rows, heads), device=device, dtype=torch.float32)
    )

    # Scratch views and fresh out/lse allocations are 128B-aligned; check user pointers.
    align_mask = (
        ((q_nope.data_ptr() & 15) == 0)
        | (((qr_arg.data_ptr() & 15) == 0) << 1)
        | (((k_cache_lora.data_ptr() & 15) == 0) << 2)
        | (((kr_arg.data_ptr() & 15) == 0) << 3)
        | (((q_scale.data_ptr() & 15) == 0) << 4)
        | (((k_scale.data_ptr() & 15) == 0) << 5)
        | (((indices.data_ptr() & 15) == 0) << 6)
        | (((topk_len_arg.data_ptr() & 15) == 0) << 7)
    )
    kernel = sparse_single_chunk_pipeline if nchunks == 1 else sparse_window_pipeline
    small_cache = total_tokens * D_CKV < (1 << 31)
    is_split = splits > 1
    # Double-buffered PV accum fits comfortably on D=512; keep D=576 lean to avoid UB spill.
    pv_db_cfg = (not has_rope,) if nchunks > 1 else ()
    nchunk_arg = (nchunks,) if nchunks > 1 else ()
    constexpr_key = (
        heads,
        m,
        *nchunk_arg,
        is_split,
        has_rope,
        small_cache,
        *window_config,
        *pv_db_cfg,
    )
    tensors = (
        q_nope,
        qr_arg,
        k_cache_lora,
        kr_arg,
        q_scale,
        k_scale,
        indices,
        topk_len_arg,
        *scratch,
        out,
        lse_buf,
    )
    scalars = (
        rows,
        total_tokens,
        topk,
        max_steps_per_core,
        cores,
        scale,
        heads,
        m,
        *nchunk_arg,
        splits,
        is_split,
        has_rope,
        int(has_topk_len),
        small_cache,
        *window_config,
        *pv_db_cfg,
    )
    ctx = (
        torch.npu.device(dev_idx)
        if torch.npu.current_device() != dev_idx
        else contextlib.nullcontext()
    )
    with ctx:
        launch_sparse(
            kernel,
            cores,
            dev_idx,
            stream,
            align_mask,
            tensors,
            scalars,
            constexpr_key,
        )
        if has_sink:
            total_out_rows = rows * heads
            sink_grid = min(MAX_AIC_CORES * 2, total_out_rows)
            apply_attn_sink_kernel[(sink_grid,)](
                out, lse_buf, attn_sink, total_out_rows, heads, sink_grid
            )
    if query_length > 1:
        lse.copy_(lse_buf.view(batch, query_length, heads).transpose(1, 2))
    return out, lse


flash_mla_sparse_fwd_w8a8.is_available = has_sparse_mla_ops
flash_mla_sparse_fwd_w8a8.select_schedule = _select_schedule
flash_mla_sparse_fwd_w8a8.window_config = _window_config
