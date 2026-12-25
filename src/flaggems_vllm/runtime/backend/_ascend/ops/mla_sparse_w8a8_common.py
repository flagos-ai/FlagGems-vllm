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

from collections import OrderedDict
from threading import RLock

import torch
import triton
import triton.experimental.tle as tle
import triton.language as tl
import triton.language.extra.cann.extension as al

from flaggems_vllm.runtime.backend._ascend.ops.attention import PIPE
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
)
from flaggems_vllm.runtime.backend._ascend.ops.mla_w8a8_common import (
    ALIGN_I32,
    DEQ_BITS_FP16,
    LAUNCH_OPTIONS,
    get_scratch_backing,
    launch_fast_runner,
    lru_put,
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
