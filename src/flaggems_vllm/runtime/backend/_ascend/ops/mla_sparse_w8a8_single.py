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

from flaggems_vllm.runtime.backend._ascend.ops.attention import PIPE
from flaggems_vllm.runtime.backend._ascend.ops.mla_sparse_w8a8_common import (
    DEQ_INV_SCALE_FP16,
    FAST_L_SUM_THRESHOLD,
    FLAG_SLOT_I32,
    FLAG_SUB_I32,
    _cube_load_q,
    _cube_pv_single_n,
    _cube_qk_window_n,
    _gather_block_masked,
    _load_k64,
    _load_kr64,
    _load_ks64,
    _quantize_s8_rint,
    _quantize_s8_rint_f16,
    _select_ks_lane,
    _sync_cv,
    _sync_vc_g3,
    _sync_vc_p,
    _vec_merge_splits,
)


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
            tl.full((64,), -1.0, dtype=tl.float32),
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
    offs_sub,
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
            pv0 = tl.load(
                PV_h + pv_hi_base + offs_r[:, None] * 512 + offs_512[None, :]
            )
            pv1 = tl.load(
                PV_h + pv_hi_base + (16 + offs_r)[:, None] * 512 + offs_512[None, :]
            )
            m0 = tle.dsa.to_tensor(
                tle.dsa.subview(m_buf, [slot * SUB_M, 0], [16, 1], [1, 1]),
                writable=False,
            )
            l0 = tle.dsa.to_tensor(
                tle.dsa.subview(l_buf, [slot * SUB_M, 0], [16, 1], [1, 1]),
                writable=False,
            )
            st0 = tle.dsa.to_tensor(
                tle.dsa.subview(step_buf, [slot * SUB_M, 0], [16, 1], [1, 1]),
                writable=False,
            ).to(tl.float16)
            e0 = l0 <= 0.0
            s0 = tl.where(e0, 0.0, m0 + tl.log(tl.maximum(l0, 1.0e-30)))
            tl.store(Lse + row_base + offs_r, tl.where(e0, float("inf"), s0).reshape(16))
            tl.store(
                Out + (row_base + offs_r)[:, None] * 512 + offs_512[None, :],
                tl.where(e0, 0.0, (pv0 * st0).to(tl.float32)).to(tl.bfloat16),
            )
            m1 = tle.dsa.to_tensor(
                tle.dsa.subview(m_buf, [slot * SUB_M + 16, 0], [16, 1], [1, 1]),
                writable=False,
            )
            l1 = tle.dsa.to_tensor(
                tle.dsa.subview(l_buf, [slot * SUB_M + 16, 0], [16, 1], [1, 1]),
                writable=False,
            )
            st1 = tle.dsa.to_tensor(
                tle.dsa.subview(step_buf, [slot * SUB_M + 16, 0], [16, 1], [1, 1]),
                writable=False,
            ).to(tl.float16)
            e1 = l1 <= 0.0
            s1 = tl.where(e1, 0.0, m1 + tl.log(tl.maximum(l1, 1.0e-30)))
            tl.store(
                Lse + row_base + 16 + offs_r,
                tl.where(e1, float("inf"), s1).reshape(16),
            )
            tl.store(
                Out + (row_base + 16 + offs_r)[:, None] * 512 + offs_512[None, :],
                tl.where(e1, 0.0, (pv1 * st1).to(tl.float32)).to(tl.bfloat16),
            )
            done_fast = tl.full((), True, dtype=tl.int1)

    if not done_fast:
        for t in range(NUM_TILES):
            t_off = t * ROW_TILE
            has_lo = (lo_mask >> t) & 1
            m_t = tle.dsa.to_tensor(
                tle.dsa.subview(m_buf, [slot * SUB_M + t_off, 0], [ROW_TILE, 1], [1, 1]),
                writable=False,
            )
            l_t = tle.dsa.to_tensor(
                tle.dsa.subview(l_buf, [slot * SUB_M + t_off, 0], [ROW_TILE, 1], [1, 1]),
                writable=False,
            )
            st_h = tle.dsa.to_tensor(
                tle.dsa.subview(
                    step_buf, [slot * SUB_M + t_off, 0], [ROW_TILE, 1], [1, 1]
                ),
                writable=False,
            ).to(tl.float16)
            pv_off = (t_off + offs_r)[:, None] * 512 + offs_512[None, :]
            if has_lo != 0:
                upd_h = tl.load(PV_h + pv_hi_base + pv_off) + tl.load(
                    PV_h + pv_lo_base + pv_off
                ) * tl.full((), 1.0 / 127.0, dtype=tl.float16)
            else:
                upd_h = tl.load(PV_h + pv_hi_base + pv_off)
            acc_fin_h = upd_h * st_h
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
                out_f = tl.where(is_empty, 0.0, acc_fin_h.to(tl.float32))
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
    ks_inv_max = 127.0 / tl.maximum(ks_max_s, 1.0e-30, propagate_nan=tl.PropagateNan.ALL)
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
    wh_all = tl.exp((s_all - m_all).to(tl.float16))
    p_all = _quantize_s8_rint_f16(wh_all * ks_s0)
    l_all = tl.sum(wh_all.to(tl.float32), axis=1, keep_dims=True)
    st_all = (ks_max_s * (DEQ_INV_SCALE_FP16 / 127.0)) / tl.maximum(
        l_all, 1.0e-30, propagate_nan=tl.PropagateNan.ALL
    )

    rp_all = offs_sub[:, None] * 128
    tl.store(P + p_hi_base + rp_all + offs_128[None, :], p_all)

    sub_lo_mask = tl.full((), 0, dtype=tl.int32)
    if tl.min(l_all) < FAST_L_SUM_THRESHOLD:
        sub_lo_mask = tl.full((), 3, dtype=tl.int32)
        wf = tl.exp(s_all - m_all)
        rf = wf * ks_raw
        l_all = tl.sum(wf, axis=1, keep_dims=True)
        pk = tl.max(rf, axis=1, keep_dims=True)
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
        pm0 = tle.dsa.to_tensor(
            tle.dsa.subview(m_buf, [v_prev * SUB_M, 0], [16, 1], [1, 1]),
            writable=False,
        )
        pl0 = tle.dsa.to_tensor(
            tle.dsa.subview(l_buf, [v_prev * SUB_M, 0], [16, 1], [1, 1]),
            writable=False,
        )
        pst0 = tle.dsa.to_tensor(
            tle.dsa.subview(step_buf, [v_prev * SUB_M, 0], [16, 1], [1, 1]),
            writable=False,
        ).to(tl.float16)
        pe0 = pl0 <= 0.0
        ps0 = tl.where(pe0, 0.0, pm0 + tl.log(tl.maximum(pl0, 1.0e-30)))
        tl.store(
            Lse + p_row_base + offs_r, tl.where(pe0, float("inf"), ps0).reshape(16)
        )
        tl.store(
            Out + (p_row_base + offs_r)[:, None] * 512 + offs_512[None, :],
            tl.where(pe0, 0.0, (pv0 * pst0).to(tl.float32)).to(tl.bfloat16),
        )
        pm1 = tle.dsa.to_tensor(
            tle.dsa.subview(m_buf, [v_prev * SUB_M + 16, 0], [16, 1], [1, 1]),
            writable=False,
        )
        pl1 = tle.dsa.to_tensor(
            tle.dsa.subview(l_buf, [v_prev * SUB_M + 16, 0], [16, 1], [1, 1]),
            writable=False,
        )
        pst1 = tle.dsa.to_tensor(
            tle.dsa.subview(step_buf, [v_prev * SUB_M + 16, 0], [16, 1], [1, 1]),
            writable=False,
        ).to(tl.float16)
        pe1 = pl1 <= 0.0
        ps1 = tl.where(pe1, 0.0, pm1 + tl.log(tl.maximum(pl1, 1.0e-30)))
        tl.store(
            Lse + p_row_base + 16 + offs_r,
            tl.where(pe1, float("inf"), ps1).reshape(16),
        )
        tl.store(
            Out + (p_row_base + 16 + offs_r)[:, None] * 512 + offs_512[None, :],
            tl.where(pe1, 0.0, (pv1 * pst1).to(tl.float32)).to(tl.bfloat16),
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
            wh0 = tl.exp((s0 - m_loc).to(tl.float16))
            rp = (t_off + offs_r)[:, None] * 128
            tl.store(
                P + p_hi_base + rp + offs_128[None, :],
                _quantize_s8_rint_f16(wh0 * ks_s0),
            )
            l_loc = tl.sum(wh0.to(tl.float32), axis=1, keep_dims=True)
            step_t = (ks_max_s * (DEQ_INV_SCALE_FP16 / 127.0)) / tl.maximum(
                l_loc, 1.0e-30, propagate_nan=tl.PropagateNan.ALL
            )
            if tl.min(l_loc) < FAST_L_SUM_THRESHOLD:
                sub_lo_mask = sub_lo_mask | (1 << t)
                wf = tl.exp(s0 - m_loc)
                rf = wf * ks_raw
                l_loc = tl.sum(wf, axis=1, keep_dims=True)
                pk = tl.max(rf, axis=1, keep_dims=True)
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
        v0 = ks_raw >= 0.0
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
            pk = tl.max(rf, axis=1, keep_dims=True)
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
    NCHUNKS: tl.constexpr,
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
        k0_l1 = tle.dsa.alloc([16, 8, 16, 32], tl.int8, tle.dsa.ascend.L1)
        k1_l1 = tle.dsa.alloc([16, 8, 16, 32], tl.int8, tle.dsa.ascend.L1)
        q_l1 = tle.dsa.alloc([16, M // 16, 16, 32], tl.int8, tle.dsa.ascend.L1)
        if HAS_ROPE:
            qr_l1 = tle.dsa.alloc([4, M // 16, 16, 16], tl.bfloat16, tle.dsa.ascend.L1)
        else:
            qr_l1 = q_l1

        if n_my > 0:
            ct0 = core
            cbt0 = ct0 // SPLITS if IS_SPLIT else ct0
            _cube_load_q(
                Q,
                QR,
                q_l1,
                qr_l1,
                (cbt0 // HEAD_GROUPS).to(tl.int64) * H + (cbt0 % HEAD_GROUPS) * M,
                M,
                HAS_ROPE,
            )
            _sync_vc_g3(0, True)
            ck0 = (core * 3).to(tl.int64)
            cs0 = (core * 2).to(tl.int64)
            _cube_qk_window_n(
                q_l1,
                qr_l1,
                k0_l1,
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
                    cbtn = ctn // SPLITS if IS_SPLIT else ctn
                    _cube_load_q(
                        Q,
                        QR,
                        q_l1,
                        qr_l1,
                        (cbtn // HEAD_GROUPS).to(tl.int64) * H
                        + (cbtn % HEAD_GROUPS) * M,
                        M,
                        HAS_ROPE,
                    )
                    _sync_vc_g3(c_k3_n, True)
                    ckn = (core * 3 + c_k3_n).to(tl.int64)
                    csn = (core * 2 + c_nxt).to(tl.int64)
                    if c_slot == 0:
                        _cube_qk_window_n(
                            q_l1,
                            qr_l1,
                            k1_l1,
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
                    else:
                        _cube_qk_window_n(
                            q_l1,
                            qr_l1,
                            k0_l1,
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
                    _sync_cv(c_nxt, 0, False)
                    c_k3_n = tl.where(c_k3_n == 2, 0, c_k3_n + 1)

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
                if c_slot == 0:
                    _cube_pv_single_n(p_hi_ptr, pv_hi_ptr, k0_l1, M, 1)
                    if need_lo:
                        _cube_pv_single_n(p_lo_ptr, pv_lo_ptr, k0_l1, M, 1)
                else:
                    _cube_pv_single_n(p_hi_ptr, pv_hi_ptr, k1_l1, M, 1)
                    if need_lo:
                        _cube_pv_single_n(p_lo_ptr, pv_lo_ptr, k1_l1, M, 1)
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

                vbt = v_task // SPLITS if IS_SPLIT else v_task
                v_row = vbt // HEAD_GROUPS
                v_h_sub = (vbt % HEAD_GROUPS) * M + sub
                qs_all = (
                    tl.load(QS + v_row.to(tl.int64) * H + v_h_sub + offs_sub) * SCALE
                )
                tle.dsa.to_buffer(qs_all.reshape(SUB_M, 1), bind_buffer=qs_buf)

                _sync_cv(v_slot, 0, True)

                ks_raw = tl.load(
                    KS_ws + (core * 4 + v_slot4).to(tl.int64) * 128 + offs_128
                )[None, :]
                ks_pos = tl.maximum(ks_raw, 0.0, propagate_nan=tl.PropagateNan.ALL)
                ks_max_s = tl.max(ks_pos)
                ks_sum_s = tl.sum(ks_pos)
                all_valid = tl.min(ks_raw) >= 0.0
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
                        sub_lo_mask, prev_out_done = (
                            _single_chunk_interleaved_softmax(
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
                        offs_sub,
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

                if has_nxt2:
                    if not gathered_nxt2:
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
                offs_sub,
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
