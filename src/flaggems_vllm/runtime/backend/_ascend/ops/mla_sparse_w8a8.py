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
from flaggems_vllm.runtime.backend._ascend.ops.mla_sparse_w8a8_common import (  # noqa: F401
    FAST_L_SUM_THRESHOLD,
    FLAG_SLOT_I32,
    FLAG_SUB_I32,
    HAS_PAGED_INT8_OPS,
    _cube_load_q,
    _cube_pv_dispatch,
    _cube_qk_dispatch,
    _load_k64,
    _load_kr64,
    _load_ks64,
    _select_ks_lane,
    _sync_cv,
    _sync_vc_g3,
    _sync_vc_p,
    _vec_gather_window,
    _vec_merge_splits,
    allocate_sparse_scratch,
    apply_attn_sink_kernel,
    current_npu_stream,
    empty_sparse_kernel,
    get_sparse_scratch,
    launch_sparse,
)
from flaggems_vllm.runtime.backend._ascend.ops.mla_sparse_w8a8_single import (  # noqa: F401
    sparse_single_chunk_pipeline,
)
from flaggems_vllm.runtime.backend._ascend.ops.mla_w8a8_window import (
    DEQ_INV_SCALE_FP16,
    _quantize_s8_rint,
    _quantize_s8_rint_f16,
)


@triton.jit
def _interleaved_fast_tile(
    K,
    KR,
    KS,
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
    i_g,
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
    offs_64,
    offs_128,
    offs_512,
    offs_r,
    t_off,
    SUB_M: tl.constexpr,
    M: tl.constexpr,
    NCHUNKS: tl.constexpr,
    HAS_ROPE: tl.constexpr,
    SMALL_CACHE: tl.constexpr,
):
    """Overlap one R=64 gather of window vg+2 with one 16-row fast softmax tile of vg.

    Preconditions guaranteed by caller: window vg is full (v_active == NCHUNKS),
    all tokens in vg are valid with no KS outlier, and all 64 indices in i_g are
    in [0, TOTAL_TOKENS).
    """
    qs_t = tle.dsa.to_tensor(
        tle.dsa.subview(qs_buf, [t_off, 0], [16, 1], [1, 1]), writable=False
    )
    m_prev_t = tle.dsa.to_tensor(
        tle.dsa.subview(m_buf, [t_off, 0], [16, 1], [1, 1]), writable=False
    )
    l_prev_t = tle.dsa.to_tensor(
        tle.dsa.subview(l_buf, [t_off, 0], [16, 1], [1, 1]), writable=False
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

    wh0 = tl.exp((s0 - m_local).to(tl.float16))
    t_sum_h = wh0
    p0 = _quantize_s8_rint_f16(wh0 * ks_s0)
    if NCHUNKS >= 2:
        wh1 = tl.exp((s1 - m_local).to(tl.float16))
        t_sum_h = t_sum_h + wh1
        p1 = _quantize_s8_rint_f16(wh1 * ks_s1)
    if NCHUNKS >= 3:
        wh2 = tl.exp((s2 - m_local).to(tl.float16))
        t_sum_h = t_sum_h + wh2
        p2 = _quantize_s8_rint_f16(wh2 * ks_s2)

    local_sum = tl.sum(t_sum_h.to(tl.float32), axis=1, keep_dims=True)
    l_now = l_prev_scaled + local_sum * beta_t
    inv_l_now = 1.0 / tl.maximum(l_now, 1.0e-30, propagate_nan=tl.PropagateNan.ALL)
    acc_scale_t = l_prev_scaled * inv_l_now
    step_t = (ks_max_s * (DEQ_INV_SCALE_FP16 / 127.0)) * beta_t * inv_l_now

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
            KR_ws + krn2_base + (ws_off_g + offs_64)[:, None] * 64 + offs_64[None, :],
            kr_g,
        )

    row_p_off = (t_off + offs_r)[:, None] * 128
    tl.store(P + p_hi_base + row_p_off + offs_128[None, :], p0)
    if NCHUNKS >= 2:
        tl.store(P + p_hi_base + row_p_off + (M * 128 + offs_128)[None, :], p1)
    if NCHUNKS >= 3:
        tl.store(P + p_hi_base + row_p_off + (2 * M * 128 + offs_128)[None, :], p2)

    lo_hit = tl.full((), 0, dtype=tl.int32)
    if tl.min(l_now) < FAST_L_SUM_THRESHOLD:
        lo_hit = tl.full((), 1, dtype=tl.int32)
        sc0 = tl.load(C + row_c_off + offs_128[None, :]).to(tl.float32)
        if HAS_ROPE:
            sc0 = sc0 + tl.load(R + row_c_off + offs_128[None, :])
        wf0 = tl.exp(sc0 * (qs_t * kr0) - m_local)
        rf0 = wf0 * kr0
        t_sum_f = wf0
        peak_f = rf0
        if NCHUNKS >= 2:
            sc1 = tl.load(C + row_c_off + (M * 128 + offs_128)[None, :]).to(tl.float32)
            if HAS_ROPE:
                sc1 = sc1 + tl.load(R + row_c_off + (M * 128 + offs_128)[None, :])
            wf1 = tl.exp(sc1 * (qs_t * kr1) - m_local)
            rf1 = wf1 * kr1
            t_sum_f = t_sum_f + wf1
            peak_f = tl.maximum(peak_f, rf1, propagate_nan=tl.PropagateNan.ALL)
        if NCHUNKS >= 3:
            sc2 = tl.load(C + row_c_off + (2 * M * 128 + offs_128)[None, :]).to(
                tl.float32
            )
            if HAS_ROPE:
                sc2 = sc2 + tl.load(R + row_c_off + (2 * M * 128 + offs_128)[None, :])
            wf2 = tl.exp(sc2 * (qs_t * kr2) - m_local)
            rf2 = wf2 * kr2
            t_sum_f = t_sum_f + wf2
            peak_f = tl.maximum(peak_f, rf2, propagate_nan=tl.PropagateNan.ALL)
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
        m_now, bind_buffer=tle.dsa.subview(m_buf, [t_off, 0], [16, 1], [1, 1])
    )
    tle.dsa.to_buffer(
        l_now, bind_buffer=tle.dsa.subview(l_buf, [t_off, 0], [16, 1], [1, 1])
    )
    tle.dsa.to_buffer(
        acc_scale_t,
        bind_buffer=tle.dsa.subview(
            alpha_buf, [v_slot * SUB_M + t_off, 0], [16, 1], [1, 1]
        ),
    )
    tle.dsa.to_buffer(
        step_t,
        bind_buffer=tle.dsa.subview(
            step_buf, [v_slot * SUB_M + t_off, 0], [16, 1], [1, 1]
        ),
    )
    return lo_hit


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
):
    G_TOKENS: tl.constexpr = NCHUNKS * 128
    HEAD_GROUPS: tl.constexpr = H // M
    SUB_M: tl.constexpr = M // 2
    ROW_TILE: tl.constexpr = 16 if SUB_M >= 16 else 8
    NUM_TILES: tl.constexpr = SUB_M // ROW_TILE
    INTERLEAVE: tl.constexpr = M == 64

    core = tl.program_id(0)
    base_tasks = ROWS * HEAD_GROUPS
    total_tasks = base_tasks * SPLITS
    flag_core_base = core.to(tl.int64) * MAX_STEPS_PER_CORE.to(tl.int64)

    with al.scope(core_mode="cube"):
        k0_l1 = tle.dsa.alloc([NCHUNKS * 16, 8, 16, 32], tl.int8, tle.dsa.ascend.L1)
        k1_l1 = tle.dsa.alloc([NCHUNKS * 16, 8, 16, 32], tl.int8, tle.dsa.ascend.L1)
        q_l1 = tle.dsa.alloc([16, M // 16, 16, 32], tl.int8, tle.dsa.ascend.L1)
        if HAS_ROPE:
            qr_l1 = tle.dsa.alloc([4, M // 16, 16, 16], tl.bfloat16, tle.dsa.ascend.L1)
        else:
            qr_l1 = q_l1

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
                c_tokens = c_s_end - c_s_start
            else:
                c_tokens = c_req_len

            c_groups = tl.cdiv(c_tokens, G_TOKENS)
            if c_groups > 0:
                q_row_off = c_row.to(tl.int64) * H + c_head
                _cube_load_q(Q, QR, q_l1, qr_l1, q_row_off, M, HAS_ROPE)

                _sync_vc_g3(0, True)
                c_k0 = (core * 3).to(tl.int64)
                c_slot0 = (core * 2).to(tl.int64)
                active0 = tl.minimum(NCHUNKS, tl.cdiv(c_tokens, 128))
                _cube_qk_dispatch(
                    q_l1,
                    qr_l1,
                    k0_l1,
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
                        _sync_vc_g3(c_k3_n, True)
                        c_kn = (core * 3 + c_k3_n).to(tl.int64)
                        c_slot_n = (core * 2 + c_nxt).to(tl.int64)
                        active_n = tl.minimum(
                            NCHUNKS, tl.cdiv(c_tokens - (cg + 1) * G_TOKENS, 128)
                        )
                        if c_slot == 0:
                            _cube_qk_dispatch(
                                q_l1,
                                qr_l1,
                                k1_l1,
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
                        else:
                            _cube_qk_dispatch(
                                q_l1,
                                qr_l1,
                                k0_l1,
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
                        _sync_cv(c_nxt, 0, False)
                        c_k3_n = tl.where(c_k3_n == 2, 0, c_k3_n + 1)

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

                    if c_slot == 0:
                        _cube_pv_dispatch(
                            p_hi_ptr, pv_hi_ptr, k0_l1, active_c, M, NCHUNKS
                        )
                        if need_lo:
                            _cube_pv_dispatch(
                                p_lo_ptr, pv_lo_ptr, k0_l1, active_c, M, NCHUNKS
                            )
                    else:
                        _cube_pv_dispatch(
                            p_hi_ptr, pv_hi_ptr, k1_l1, active_c, M, NCHUNKS
                        )
                        if need_lo:
                            _cube_pv_dispatch(
                                p_lo_ptr, pv_lo_ptr, k1_l1, active_c, M, NCHUNKS
                            )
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

        ks_buf = tle.dsa.alloc([NCHUNKS, 128], tl.float32, tle.dsa.ascend.UB)
        acc_buf = tle.dsa.alloc([SUB_M, 512], tl.float16, tle.dsa.ascend.UB)
        qs_buf = tle.dsa.alloc([SUB_M, 1], tl.float32, tle.dsa.ascend.UB)
        m_buf = tle.dsa.alloc([SUB_M, 1], tl.float32, tle.dsa.ascend.UB)
        l_buf = tle.dsa.alloc([SUB_M, 1], tl.float32, tle.dsa.ascend.UB)
        alpha_buf = tle.dsa.alloc([2 * SUB_M, 1], tl.float32, tle.dsa.ascend.UB)
        step_buf = tle.dsa.alloc([2 * SUB_M, 1], tl.float32, tle.dsa.ascend.UB)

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

                    # Wait for Cube QK(vg); transitively guarantees Cube finished
                    # reading K_ws[(vg-1)%3] == K_ws[(vg+2)%3] into L1.
                    _sync_cv(v_slot, 0, True)

                    v_active = tl.minimum(
                        NCHUNKS, tl.cdiv(v_tokens - vg * G_TOKENS, 128)
                    )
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
                            ks_pos = tl.maximum(
                                ks_raw, 0.0, propagate_nan=tl.PropagateNan.ALL
                            )
                            ks_max_v = tl.maximum(
                                ks_max_v, ks_pos, propagate_nan=tl.PropagateNan.ALL
                            )
                            ks_sum_v += ks_pos
                        else:
                            tle.dsa.to_buffer(
                                tl.full((1, 128), -1.0, dtype=tl.float32),
                                bind_buffer=tle.dsa.subview(
                                    ks_buf, [ch, 0], [1, 128], [1, 1]
                                ),
                            )

                    ks_max_s = tl.max(ks_max_v)
                    ks_sum_s = tl.sum(ks_sum_v)
                    all_active_valid = tl.min(ks_min_v) >= 0.0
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
                    softmax_done = tl.full((), False, dtype=tl.int1)
                    gathered_nxt2 = tl.full((), False, dtype=tl.int1)
                    need_ch2_gather = tl.full((), False, dtype=tl.int1)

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
                                # Keep as a dynamic 2-iter loop to halve inlined IR and
                                # cut BiShengIR compile time without hurting overlap.
                                for it in range(2):
                                    ig_t = tl.load(
                                        Indices
                                        + ind_base
                                        + n2_pos
                                        + it * 128
                                        + sub_off_g
                                        + offs_64
                                    )
                                    bit_t = _interleaved_fast_tile(
                                        K,
                                        KR,
                                        KS,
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
                                        ig_t,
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
                                        offs_64,
                                        offs_128,
                                        offs_512,
                                        offs_r,
                                        it * 16,
                                        SUB_M,
                                        M,
                                        NCHUNKS,
                                        HAS_ROPE,
                                        SMALL_CACHE,
                                    )
                                    sub_lo_mask = sub_lo_mask | (bit_t << it)
                                softmax_done = tl.full((), True, dtype=tl.int1)
                                if NCHUNKS == 2:
                                    gathered_nxt2 = tl.full((), True, dtype=tl.int1)
                                else:
                                    need_ch2_gather = tl.full((), True, dtype=tl.int1)

                    if (not softmax_done) & use_fast_win:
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
                            wh0 = tl.exp((s0 - m_local).to(tl.float16))
                            t_sum_h = wh0
                            tl.store(
                                P + p_hi_base + row_p_off + offs_128[None, :],
                                _quantize_s8_rint_f16(wh0 * ks_s0),
                            )
                            if NCHUNKS >= 2:
                                if v_active >= 2:
                                    wh1 = tl.exp((s1 - m_local).to(tl.float16))
                                    t_sum_h = t_sum_h + wh1
                                    tl.store(
                                        P
                                        + p_hi_base
                                        + row_p_off
                                        + (M * 128 + offs_128)[None, :],
                                        _quantize_s8_rint_f16(wh1 * ks_s1),
                                    )
                            if NCHUNKS >= 3:
                                if v_active >= 3:
                                    wh2 = tl.exp((s2 - m_local).to(tl.float16))
                                    t_sum_h = t_sum_h + wh2
                                    tl.store(
                                        P
                                        + p_hi_base
                                        + row_p_off
                                        + (2 * M * 128 + offs_128)[None, :],
                                        _quantize_s8_rint_f16(wh2 * ks_s2),
                                    )

                            local_sum = tl.sum(
                                t_sum_h.to(tl.float32), axis=1, keep_dims=True
                            )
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
                                peak_f = rf0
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
                                            rf1,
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
                                            rf2,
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
                                acc_scale_t,
                                bind_buffer=tle.dsa.subview(
                                    alpha_buf,
                                    [v_slot * SUB_M + t_off, 0],
                                    [ROW_TILE, 1],
                                    [1, 1],
                                ),
                            )
                            tle.dsa.to_buffer(
                                step_t,
                                bind_buffer=tle.dsa.subview(
                                    step_buf,
                                    [v_slot * SUB_M + t_off, 0],
                                    [ROW_TILE, 1],
                                    [1, 1],
                                ),
                            )
                    elif not softmax_done:
                        v0 = kr0 >= 0.0
                        ks0 = tl.where(v0, kr0, 0.0)
                        if NCHUNKS >= 2:
                            v1 = kr1 >= 0.0
                            ks1 = tl.where(v1, kr1, 0.0)
                        if NCHUNKS >= 3:
                            v2 = kr2 >= 0.0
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
                            high_t = rk0
                            if NCHUNKS >= 2:
                                w1 = tl.exp(s1 - safe_local)
                                t_sum = t_sum + w1
                                rk1 = w1 * ks1
                                high_t = tl.maximum(
                                    high_t, rk1, propagate_nan=tl.PropagateNan.ALL
                                )
                            if NCHUNKS >= 3:
                                w2 = tl.exp(s2 - safe_local)
                                t_sum = t_sum + w2
                                rk2 = w2 * ks2
                                high_t = tl.maximum(
                                    high_t, rk2, propagate_nan=tl.PropagateNan.ALL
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
                                acc_scale_t,
                                bind_buffer=tle.dsa.subview(
                                    alpha_buf,
                                    [v_slot * SUB_M + t_off, 0],
                                    [ROW_TILE, 1],
                                    [1, 1],
                                ),
                            )
                            tle.dsa.to_buffer(
                                step_t,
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
                            pv_off = (t_off + offs_r)[:, None] * 512 + offs_512[None, :]
                            if prior_lo != 0:
                                upd_h = tl.load(PV_h + pv_hi_base + pv_off) + tl.load(
                                    PV_h + pv_lo_base + pv_off
                                ) * tl.full((), 1.0 / 127.0, dtype=tl.float16)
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
                        if INTERLEAVE and NCHUNKS >= 3:
                            if need_ch2_gather:
                                sub_off_c2 = sub_id * 64
                                ig2 = tl.load(
                                    Indices
                                    + ind_base
                                    + n2_pos
                                    + 256
                                    + sub_off_c2
                                    + offs_64
                                )
                                k_c2 = _load_k64(K, ig2, offs_512, SMALL_CACHE)
                                v_c2 = _load_ks64(KS, ig2, offs_8, SMALL_CACHE)
                                tl.store(
                                    K_ws
                                    + v_kn2 * (G_TOKENS * 512)
                                    + (256 + sub_off_c2 + offs_64)[:, None] * 512
                                    + offs_512[None, :],
                                    k_c2,
                                )
                                tl.store(
                                    KS_ws
                                    + v_ks4_n2 * G_TOKENS
                                    + 256
                                    + sub_off_c2
                                    + offs_64,
                                    _select_ks_lane(v_c2, ig2, offs_8),
                                )
                                if HAS_ROPE:
                                    kr_c2 = _load_kr64(KR, ig2, offs_64, SMALL_CACHE)
                                    tl.store(
                                        KR_ws
                                        + v_kn2 * (G_TOKENS * 64)
                                        + (256 + sub_off_c2 + offs_64)[:, None] * 64
                                        + offs_64[None, :],
                                        kr_c2,
                                    )
                                gathered_nxt2 = tl.full((), True, dtype=tl.int1)
                        if not gathered_nxt2:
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
