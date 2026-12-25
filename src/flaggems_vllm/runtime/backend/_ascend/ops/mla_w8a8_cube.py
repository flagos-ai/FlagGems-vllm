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

import triton
import triton.experimental.tle as tle
import triton.language as tl
import triton.language.extra.cann.extension as al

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
from flaggems_vllm.runtime.backend._ascend.ops.mla_w8a8_common import DEQ_BITS_FP16


@triton.jit
def _cube_load_q_to_l1(
    Q,
    QR,
    q_l1_off,
    qr_l1_off,
    b,
    head,
    H: tl.constexpr,
    S: tl.constexpr,
    M: tl.constexpr,
    BAND: tl.constexpr,
):
    if S == 2 and BAND < H:
        q_row0 = b.to(tl.int64) * 2 * H + head
        q_row1 = q_row0 + H
        cube_nd2nz_s8(Q + q_row0 * 512, q_l1_off, BAND, 512, 512, M)
        cube_nd2nz_s8(Q + q_row1 * 512, q_l1_off + BAND * 32, BAND, 512, 512, M)
        cube_nd2nz_bf16(QR + q_row0 * 64, qr_l1_off, BAND, 64, 64, M)
        cube_nd2nz_bf16(QR + q_row1 * 64, qr_l1_off + BAND * 32, BAND, 64, 64, M)
    else:
        q_row = b.to(tl.int64) * S * H + head
        cube_nd2nz_s8(Q + q_row * 512, q_l1_off, M, 512, 512, M)
        cube_nd2nz_bf16(QR + q_row * 64, qr_l1_off, M, 64, 64, M)
    tle.dsa.tile_set_flag(TILE_PIPE_MTE2, TILE_PIPE_MTE1, 3)
    tle.dsa.tile_wait_flag(TILE_PIPE_MTE2, TILE_PIPE_MTE1, 3)


@triton.jit
def _cube_copy_k_chunk(
    K,
    Table,
    kc_l1_off,
    tab_base,
    group,
    pages,
    ch: tl.constexpr,
    PAGES_PER_GRP: tl.constexpr = 6,
):
    p0 = ch * 2
    p_idx0 = tl.minimum(group * PAGES_PER_GRP + p0, pages - 1)
    p_idx1 = tl.minimum(group * PAGES_PER_GRP + p0 + 1, pages - 1)
    pg0 = tl.load(Table + tab_base + p_idx0).to(tl.int64)
    pg1 = tl.load(Table + tab_base + p_idx1).to(tl.int64)
    if pg1 == pg0 + 1:
        cube_nd2nz_s8(K + pg0 * (64 * 512), kc_l1_off, 128, 512, 512, 128)
    else:
        cube_nd2nz_s8(K + pg0 * (64 * 512), kc_l1_off, 64, 512, 512, 128)
        cube_nd2nz_s8(K + pg1 * (64 * 512), kc_l1_off + 64 * 32, 64, 512, 512, 128)


@triton.jit
def _cube_copy_kr_chunk(
    KR,
    Table,
    krc_l1_off,
    tab_base,
    group,
    pages,
    ch: tl.constexpr,
    PAGES_PER_GRP: tl.constexpr = 6,
):
    p0 = ch * 2
    p_idx0 = tl.minimum(group * PAGES_PER_GRP + p0, pages - 1)
    p_idx1 = tl.minimum(group * PAGES_PER_GRP + p0 + 1, pages - 1)
    pg0 = tl.load(Table + tab_base + p_idx0).to(tl.int64)
    pg1 = tl.load(Table + tab_base + p_idx1).to(tl.int64)
    if pg1 == pg0 + 1:
        cube_nd2nz_bf16(KR + pg0 * (64 * 64), krc_l1_off, 128, 64, 64, 128)
    else:
        cube_nd2nz_bf16(KR + pg0 * (64 * 64), krc_l1_off, 64, 64, 64, 128)
        cube_nd2nz_bf16(KR + pg1 * (64 * 64), krc_l1_off + 64 * 32, 64, 64, 64, 128)


@triton.jit
def _cube_qk_s8_tile(
    q_l1_off,
    kc_l1_off,
    c_l0_off,
    C_dst,
    step_start: tl.constexpr,
    C_EV: tl.constexpr,
    WAIT_FIX: tl.constexpr,
    M: tl.constexpr,
    PLANAR_CR: tl.constexpr,
):
    if WAIT_FIX:
        tle.dsa.tile_wait_flag(TILE_PIPE_FIX, TILE_PIPE_M, C_EV)
    cube_mmad_l1_s8(c_l0_off, q_l1_off, kc_l1_off, M, 512, 128, 1, 1, step_start, 0)
    tle.dsa.tile_set_flag(TILE_PIPE_M, TILE_PIPE_FIX, C_EV)
    tle.dsa.tile_wait_flag(TILE_PIPE_M, TILE_PIPE_FIX, C_EV)
    dst_stride: tl.constexpr = 128 if PLANAR_CR else 384
    cube_fixpipe_s32_noquant(C_dst, c_l0_off, 128, M, M, dst_stride)
    tle.dsa.tile_set_flag(TILE_PIPE_FIX, TILE_PIPE_M, C_EV)


@triton.jit
def _cube_rope_bf16_tile(
    qr_l1_off,
    krc_l1_off,
    r_l0_off,
    R_dst,
    K,
    Table,
    next_kc_l1_off,
    tab_base,
    group,
    pages,
    ch: tl.constexpr,
    r_step: tl.constexpr,
    R_EV: tl.constexpr,
    WAIT_FIX: tl.constexpr,
    DRAIN_END: tl.constexpr,
    M: tl.constexpr,
    PLANAR_CR: tl.constexpr,
    DO_REFILL_NEXT_K: tl.constexpr,
    REFILL_NEXT_K,
):
    if DO_REFILL_NEXT_K:
        if REFILL_NEXT_K:
            _cube_copy_k_chunk(K, Table, next_kc_l1_off, tab_base, group + 1, pages, ch)
    if WAIT_FIX:
        tle.dsa.tile_wait_flag(TILE_PIPE_FIX, TILE_PIPE_M, R_EV)
    cube_mmad_l1_bf16(
        r_l0_off,
        qr_l1_off,
        krc_l1_off,
        M,
        64,
        128,
        1,
        1,
        r_step,
        1 if DRAIN_END else 0,
    )
    tle.dsa.tile_set_flag(TILE_PIPE_M, TILE_PIPE_FIX, R_EV)
    tle.dsa.tile_wait_flag(TILE_PIPE_M, TILE_PIPE_FIX, R_EV)
    dst_stride: tl.constexpr = 128 if PLANAR_CR else 384
    cube_fixpipe_f32_noquant(R_dst, r_l0_off, 128, M, M, dst_stride)
    tle.dsa.tile_set_flag(TILE_PIPE_FIX, TILE_PIPE_M, R_EV)


@triton.jit
def _cube_qk_rope_window(
    q_l1_off,
    qr_l1_off,
    k_l1_base,
    next_k_l1_base,
    tmp_l1_base,
    K,
    KR,
    Table,
    C,
    R,
    tab_base,
    c_base,
    group,
    pages,
    M: tl.constexpr,
    PLANAR_CR: tl.constexpr,
    K_PRELOADED: tl.constexpr,
    REFILL_NEXT_K,
):
    DB_L0C: tl.constexpr = M <= 64
    TILE_L0C_BYTES: tl.constexpr = 512 * M
    tl.static_assert(tmp_l1_base + 3 * 16384 <= 512 * 1024)

    if not K_PRELOADED:
        _cube_copy_k_chunk(K, Table, k_l1_base, tab_base, group, pages, 0)
    _cube_copy_kr_chunk(KR, Table, tmp_l1_base, tab_base, group, pages, 0)
    tle.dsa.tile_set_flag(TILE_PIPE_MTE2, TILE_PIPE_MTE1, 0)

    for ch in tl.static_range(0, 3):
        if ch == 0:
            if not K_PRELOADED:
                _cube_copy_k_chunk(
                    K, Table, k_l1_base + 65536, tab_base, group, pages, 1
                )
            _cube_copy_kr_chunk(
                KR, Table, tmp_l1_base + 16384, tab_base, group, pages, 1
            )
            tle.dsa.tile_set_flag(TILE_PIPE_MTE2, TILE_PIPE_MTE1, 1)
        elif ch == 1:
            if not K_PRELOADED:
                _cube_copy_k_chunk(
                    K, Table, k_l1_base + 2 * 65536, tab_base, group, pages, 2
                )
            _cube_copy_kr_chunk(
                KR, Table, tmp_l1_base + 2 * 16384, tab_base, group, pages, 2
            )
            tle.dsa.tile_set_flag(TILE_PIPE_MTE2, TILE_PIPE_MTE1, 2)

        tle.dsa.tile_wait_flag(TILE_PIPE_MTE2, TILE_PIPE_MTE1, ch)
        ch_off = (ch * (M * 128)) if PLANAR_CR else (ch * 128)
        _cube_qk_s8_tile(
            q_l1_off,
            k_l1_base + ch * 65536,
            ((ch & 1) if DB_L0C else 0) * TILE_L0C_BYTES,
            C + c_base + ch_off,
            ch * 3,
            (ch & 1) if DB_L0C else 0,
            (ch >= 2) if DB_L0C else (ch >= 1),
            M,
            PLANAR_CR,
        )
        _cube_rope_bf16_tile(
            qr_l1_off,
            tmp_l1_base + ch * 16384,
            ((2 + (ch & 1)) if DB_L0C else 1) * TILE_L0C_BYTES,
            R + c_base + ch_off,
            K,
            Table,
            next_k_l1_base + ch * 65536,
            tab_base,
            group,
            pages,
            ch,
            ch * 3 + 2,
            (2 + (ch & 1)) if DB_L0C else 2,
            (ch >= 2) if DB_L0C else (ch >= 1),
            ch == 2,
            M,
            PLANAR_CR,
            not K_PRELOADED,
            REFILL_NEXT_K,
        )

    tle.dsa.tile_set_flag(TILE_PIPE_MTE1, TILE_PIPE_MTE2, 3)
    tle.dsa.tile_wait_flag(TILE_PIPE_MTE1, TILE_PIPE_MTE2, 3)
    tle.dsa.tile_wait_flag(TILE_PIPE_FIX, TILE_PIPE_M, 0)
    tle.dsa.tile_wait_flag(TILE_PIPE_FIX, TILE_PIPE_M, 2)
    if DB_L0C:
        tle.dsa.tile_wait_flag(TILE_PIPE_FIX, TILE_PIPE_M, 1)
        tle.dsa.tile_wait_flag(TILE_PIPE_FIX, TILE_PIPE_M, 3)


@triton.jit
def _cube_pv_single(
    p_gm_ptr,
    pv_gm_ptr,
    v_l1_base,
    tmp_l1_base,
    K,
    Table,
    tab_base,
    refill_group,
    pages,
    DO_REFILL_K,
    M: tl.constexpr,
    PLANAR_P: tl.constexpr,
    NCHUNKS: tl.constexpr = 3,
    PAGES_PER_GRP: tl.constexpr = 6,
):
    PV_N: tl.constexpr = 256 if M <= 64 else 128
    PV_NT: tl.constexpr = 512 // PV_N
    P_CHUNK_BYTES: tl.constexpr = 128 * M
    tl.static_assert(tmp_l1_base + NCHUNKS * P_CHUNK_BYTES <= 512 * 1024)

    if PLANAR_P:
        cube_nd2nz_s8(p_gm_ptr, tmp_l1_base, M, 128, 128, M)
        tle.dsa.tile_set_flag(TILE_PIPE_MTE2, TILE_PIPE_MTE1, 0)
        cube_nd2nz_s8(p_gm_ptr + M * 128, tmp_l1_base + P_CHUNK_BYTES, M, 128, 128, M)
        tle.dsa.tile_set_flag(TILE_PIPE_MTE2, TILE_PIPE_MTE1, 1)
        cube_nd2nz_s8(
            p_gm_ptr + 2 * (M * 128), tmp_l1_base + 2 * P_CHUNK_BYTES, M, 128, 128, M
        )
        tle.dsa.tile_set_flag(TILE_PIPE_MTE2, TILE_PIPE_MTE1, 2)
    else:
        cube_nd2nz_s8(p_gm_ptr, tmp_l1_base, M, NCHUNKS * 128, NCHUNKS * 128, M)
        tle.dsa.tile_set_flag(TILE_PIPE_MTE2, TILE_PIPE_MTE1, 0)
        tle.dsa.tile_wait_flag(TILE_PIPE_MTE2, TILE_PIPE_MTE1, 0)

    for nt in tl.static_range(0, PV_NT):
        c_off = (nt & 1) * 65536
        if nt >= 2:
            tle.dsa.tile_wait_flag(TILE_PIPE_FIX, TILE_PIPE_M, nt & 1)
        for kt in tl.static_range(0, NCHUNKS):
            if PLANAR_P and nt == 0:
                tle.dsa.tile_wait_flag(TILE_PIPE_MTE2, TILE_PIPE_MTE1, kt)
            cube_mmad_l1_s8(
                c_off,
                tmp_l1_base + kt * P_CHUNK_BYTES,
                v_l1_base + kt * 65536 + nt * (PV_N // 32) * 4096,
                M,
                128,
                PV_N,
                0,
                1 if kt == 0 else 0,
                nt * NCHUNKS + kt,
                0,
            )
            if nt == PV_NT - 1:
                if DO_REFILL_K:
                    tle.dsa.tile_set_flag(TILE_PIPE_MTE1, TILE_PIPE_MTE2, kt)
                    tle.dsa.tile_wait_flag(TILE_PIPE_MTE1, TILE_PIPE_MTE2, kt)
                    _cube_copy_k_chunk(
                        K,
                        Table,
                        v_l1_base + kt * 65536,
                        tab_base,
                        refill_group,
                        pages,
                        kt,
                        PAGES_PER_GRP,
                    )

        tle.dsa.tile_set_flag(TILE_PIPE_M, TILE_PIPE_FIX, nt & 1)
        tle.dsa.tile_wait_flag(TILE_PIPE_M, TILE_PIPE_FIX, nt & 1)
        cube_fixpipe_s32_deqf16(
            pv_gm_ptr + nt * PV_N,
            c_off,
            PV_N,
            M,
            M,
            512,
            DEQ_BITS_FP16,
        )
        tle.dsa.tile_set_flag(TILE_PIPE_FIX, TILE_PIPE_M, nt & 1)

    tle.dsa.tile_set_flag(TILE_PIPE_MTE1, TILE_PIPE_MTE2, 3)
    tle.dsa.tile_wait_flag(TILE_PIPE_MTE1, TILE_PIPE_MTE2, 3)
    tle.dsa.tile_wait_flag(TILE_PIPE_M, TILE_PIPE_MTE1, 4)
    tle.dsa.tile_wait_flag(TILE_PIPE_M, TILE_PIPE_MTE1, 5)
    tle.dsa.tile_wait_flag(TILE_PIPE_FIX, TILE_PIPE_M, 0)
    tle.dsa.tile_wait_flag(TILE_PIPE_FIX, TILE_PIPE_M, 1)


DENSE_FAST_L_SUM_THRESHOLD = tl.constexpr(12.0)


@triton.jit
def _vec_build_balanced_plan(
    Lens,
    Plan_gs,
    Plan_ge,
    Plan_ps,
    Plan_meta,
    core,
    BATCH,
    TASKS,
    CORES: tl.constexpr,
    G_TOKENS: tl.constexpr,
    GROUPS_PER_REQ: tl.constexpr,
):
    PLAN_CAP: tl.constexpr = 128 * GROUPS_PER_REQ
    offs_t = tl.arange(0, PLAN_CAP)
    offs_8 = tl.arange(0, 8)
    if GROUPS_PER_REQ == 1:
        lens_v = tl.load(Lens + offs_t, mask=offs_t < BATCH, other=0)
    else:
        req_idx = (offs_t >> 1) if GROUPS_PER_REQ == 2 else (offs_t // GROUPS_PER_REQ)
        lens_v = tl.load(Lens + req_idx, mask=req_idx < BATCH, other=0)
    g_v = tl.where(
        (offs_t < TASKS) & (lens_v > 0),
        (lens_v + G_TOKENS - 1) // G_TOKENS,
        0,
    )
    ends_v = tl.cumsum(g_v, axis=0)
    starts_v = ends_v - g_v
    w_total = tl.sum(g_v, axis=0)
    w_start = (w_total * core) // CORES
    w_end = (w_total * (core + 1)) // CORES
    in_core = (w_start < w_end) & (g_v > 0) & (starts_v < w_end) & (ends_v > w_start)
    gs_v = tl.where(in_core, tl.maximum(w_start - starts_v, 0), 0)
    ge_v = tl.where(in_core, tl.minimum(w_end - starts_v, g_v), 0)
    ps_v = tl.where(
        (gs_v == 0) & (ge_v == g_v),
        -1,
        tl.where(gs_v > 0, core * 2, core * 2 + 1),
    )
    has_any = tl.max(in_core.to(tl.int32), axis=0) != 0
    t_lo = tl.where(has_any, tl.min(tl.where(in_core, offs_t, PLAN_CAP), axis=0), 0)
    t_hi_excl = tl.where(has_any, tl.max(tl.where(in_core, offs_t, -1), axis=0) + 1, 0)
    tl.store(Plan_gs + core * PLAN_CAP + offs_t, gs_v)
    tl.store(Plan_ge + core * PLAN_CAP + offs_t, ge_v)
    tl.store(Plan_ps + core * PLAN_CAP + offs_t, ps_v)
    meta = tl.where(offs_8 == 0, t_lo, tl.where(offs_8 == 1, t_hi_excl, 0))
    tl.store(Plan_meta + core * 32 + offs_8, meta)


@triton.jit
def _vec_merge_one_slice(
    PartOut,
    PartM,
    PartL,
    c_first,
    c_last,
    w_total,
    r_base,
    offs_mr,
    offs_512,
    CORES: tl.constexpr,
    M: tl.constexpr,
    MERGE_R: tl.constexpr,
):
    m_all = tl.full((MERGE_R, 1), -float("inf"), dtype=tl.float32)
    for c in range(c_first, c_last + 1):
        cw0 = (w_total * c) // CORES
        cw1 = (w_total * (c + 1)) // CORES
        if cw0 < cw1:
            pslot = tl.where(c == c_first, c * 2 + 1, c * 2)
            ms = tl.load(PartM + pslot.to(tl.int64) * M + r_base + offs_mr)[:, None]
            m_all = tl.maximum(m_all, ms, propagate_nan=tl.PropagateNan.ALL)

    safe_m = tl.where(m_all > -float("inf"), m_all, 0.0)
    denom = tl.zeros((MERGE_R, 1), dtype=tl.float32)
    m_acc = tl.zeros((MERGE_R, 512), dtype=tl.float32)
    for c in range(c_first, c_last + 1):
        cw0 = (w_total * c) // CORES
        cw1 = (w_total * (c + 1)) // CORES
        if cw0 < cw1:
            pslot = tl.where(c == c_first, c * 2 + 1, c * 2)
            p_base = pslot.to(tl.int64) * M + r_base + offs_mr
            ms = tl.load(PartM + p_base)[:, None]
            ls = tl.load(PartL + p_base)[:, None]
            ws = ls * tl.exp(ms - safe_m)
            denom += ws
            po = tl.load(PartOut + p_base[:, None] * 512 + offs_512[None, :]).to(
                tl.float32
            )
            m_acc += po * ws

    is_empty = denom <= 0.0
    safe_lse = tl.where(is_empty, 0.0, safe_m + tl.log(tl.maximum(denom, 1.0e-30)))
    lse_fin = tl.where(is_empty, float("inf"), safe_lse)
    inv_d = tl.where(is_empty, 0.0, 1.0 / tl.maximum(denom, 1.0e-30))
    out_bf16 = tl.where(is_empty, 0.0, m_acc * inv_d).to(tl.bfloat16)
    return out_bf16, lse_fin


@triton.jit
def _vec_merge_balanced_splits(
    Lens,
    PartOut,
    PartM,
    PartL,
    Lse_tmp,
    Out,
    Lse,
    core,
    sub_id,
    offs_512,
    BATCH,
    TASKS,
    CORES: tl.constexpr,
    H: tl.constexpr,
    S: tl.constexpr,
    M: tl.constexpr,
    G_TOKENS: tl.constexpr,
    GROUPS_PER_REQ: tl.constexpr,
):
    al.sync_block_all("all_vector", 0)
    vid = core * 2 + sub_id
    PLAN_CAP: tl.constexpr = 128 * GROUPS_PER_REQ
    band: tl.constexpr = M // S
    offs_t = tl.arange(0, PLAN_CAP)
    if GROUPS_PER_REQ == 1:
        lens_v = tl.load(Lens + offs_t, mask=offs_t < BATCH, other=0)
    else:
        req_idx = (offs_t >> 1) if GROUPS_PER_REQ == 2 else (offs_t // GROUPS_PER_REQ)
        lens_v = tl.load(Lens + req_idx, mask=req_idx < BATCH, other=0)
    g_v = tl.where(
        (offs_t < TASKS) & (lens_v > 0),
        (lens_v + G_TOKENS - 1) // G_TOKENS,
        0,
    )
    ends_v = tl.cumsum(g_v, axis=0)
    starts_v = ends_v - g_v
    w_total = tl.sum(g_v, axis=0)
    cf_v = tl.full((PLAN_CAP,), CORES, dtype=tl.int32)
    cl_v = tl.full((PLAN_CAP,), -1, dtype=tl.int32)
    for c in range(CORES):
        cw0 = (w_total * c) // CORES
        cw1 = (w_total * (c + 1)) // CORES
        hit = (cw0 < cw1) & (g_v > 0) & (starts_v < cw1) & (ends_v > cw0)
        cf_v = tl.where(hit & (c < cf_v), c, cf_v)
        cl_v = tl.where(hit & (c > cl_v), c, cl_v)
    is_split_v = (g_v > 0) & (cf_v < cl_v)
    split_rank = tl.cumsum(is_split_v.to(tl.int32), axis=0) - 1
    num_splits = tl.sum(is_split_v.to(tl.int32), axis=0)

    MERGE_R: tl.constexpr = 4 if M >= 128 else (8 if band >= 16 else band)
    MERGE_GROUPS: tl.constexpr = band // MERGE_R
    offs_mr = tl.arange(0, MERGE_R)
    offs_2 = tl.arange(0, 2)

    if num_splits > 0:
        total_merge = num_splits * MERGE_GROUPS
        for mt in tl.range(vid, total_merge, CORES * 2, disable_licm=True):
            sp_idx = mt // MERGE_GROUPS
            h_off = (mt % MERGE_GROUPS) * MERGE_R
            match = is_split_v & (split_rank == sp_idx)
            m_t = tl.sum(tl.where(match, offs_t, 0), axis=0)
            m_b = m_t // GROUPS_PER_REQ
            h_base = (m_t % GROUPS_PER_REQ) * band
            c_first = tl.sum(tl.where(match, cf_v, 0), axis=0)
            c_last = tl.sum(tl.where(match, cl_v, 0), axis=0)

            if S == 1:
                out0, lse0 = _vec_merge_one_slice(
                    PartOut,
                    PartM,
                    PartL,
                    c_first,
                    c_last,
                    w_total,
                    h_off,
                    offs_mr,
                    offs_512,
                    CORES,
                    M,
                    MERGE_R,
                )
                r0 = m_b.to(tl.int64) * H + h_base + h_off + offs_mr
                tl.store(Out + r0[:, None] * 512 + offs_512[None, :], out0)
                tl.store(Lse + r0, lse0.reshape(MERGE_R))
            else:
                lse0 = tl.zeros((MERGE_R, 1), dtype=tl.float32)
                lse1 = tl.zeros((MERGE_R, 1), dtype=tl.float32)
                for q in range(2):
                    out_q, lse_q = _vec_merge_one_slice(
                        PartOut,
                        PartM,
                        PartL,
                        c_first,
                        c_last,
                        w_total,
                        q * band + h_off,
                        offs_mr,
                        offs_512,
                        CORES,
                        M,
                        MERGE_R,
                    )
                    r_q = (m_b.to(tl.int64) * 2 + q) * H + h_base + h_off + offs_mr
                    tl.store(Out + r_q[:, None] * 512 + offs_512[None, :], out_q)
                    lse0 = tl.where(q == 0, lse_q, lse0)
                    lse1 = tl.where(q == 1, lse_q, lse1)
                lse_pair = tl.where(offs_2[None, :] == 0, lse0, lse1)
                tl.store(
                    Lse
                    + (m_b.to(tl.int64) * H + h_base + h_off + offs_mr)[:, None] * 2
                    + offs_2[None, :],
                    lse_pair,
                )

    if S == 2:
        offs_band = tl.arange(0, band)
        for t_e in tl.range(vid, TASKS, CORES * 2, disable_licm=True):
            t_split = tl.sum(
                tl.where(offs_t == t_e, is_split_v.to(tl.int32), 0), axis=0
            )
            if t_split == 0:
                b_e = t_e // GROUPS_PER_REQ
                h_e = (t_e % GROUPS_PER_REQ) * band
                l0 = tl.load(Lse_tmp + (b_e.to(tl.int64) * 2) * H + h_e + offs_band)
                l1 = tl.load(Lse_tmp + (b_e.to(tl.int64) * 2 + 1) * H + h_e + offs_band)
                lse_blk = tl.where(offs_2[None, :] == 0, l0[:, None], l1[:, None])
                tl.store(
                    Lse
                    + (b_e.to(tl.int64) * H + h_e + offs_band)[:, None] * 2
                    + offs_2[None, :],
                    lse_blk,
                )
