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

from flaggems_vllm.runtime.backend._ascend.ops.attention import PIPE, stage_sync
from flaggems_vllm.runtime.backend._ascend.ops.cube_raw_ops import ensure_cube_mix_mode
from flaggems_vllm.runtime.backend._ascend.ops.mla_w8a8_common import (
    DEQ_INV_SCALE_FP16,
    _quantize_s8_rint,
    _quantize_s8_rint_f16,
)
from flaggems_vllm.runtime.backend._ascend.ops.mla_w8a8_cube import (
    DENSE_FAST_L_SUM_THRESHOLD,
    _cube_load_q_to_l1,
    _cube_pv_single,
    _cube_qk_rope_window,
    _vec_build_balanced_plan,
    _vec_merge_balanced_splits,
)


@triton.jit
def _vec_pv_db4_fast_full(
    C,
    R,
    P,
    c_sub_base,
    p_hi_base,
    slot,
    qs_buf,
    m_buf,
    l_buf,
    m_save_buf,
    l_save_buf,
    alpha_buf,
    step_buf,
    ks0,
    ks1,
    ks2,
    ks_s0,
    ks_s1,
    ks_s2,
    ks_max_s,
    offs_r,
    offs_128,
    SUB_M: tl.constexpr,
    ROW_TILE: tl.constexpr,
    NUM_TILES: tl.constexpr,
    CR_STRIDE: tl.constexpr,
    CH1_OFF: tl.constexpr,
    CH2_OFF: tl.constexpr,
    AS_DTYPE: tl.constexpr,
):
    """Branchless 1-digit fast path for M=128 full windows with peaked fallback.

    Caller guarantees ks_max_s <= 507.0 so step_t cannot overflow FP16 when
    not peaked; a single post-loop tl.min(l_buf) detects any late spike
    without inserting per-tile PIPE_V->PIPE_S scalar syncs in the hot loop.
    """
    tle.dsa.to_buffer(tle.dsa.to_tensor(m_buf, writable=False), bind_buffer=m_save_buf)
    tle.dsa.to_buffer(tle.dsa.to_tensor(l_buf, writable=False), bind_buffer=l_save_buf)
    for t in range(NUM_TILES):
        t_off = t * ROW_TILE
        qs_t = tle.dsa.to_tensor(
            tle.dsa.subview(qs_buf, [t_off, 0], [ROW_TILE, 1], [1, 1]),
            writable=False,
        )
        m_prev_t = tle.dsa.to_tensor(
            tle.dsa.subview(m_buf, [t_off, 0], [ROW_TILE, 1], [1, 1]),
            writable=False,
        )
        l_prev_t = tle.dsa.to_tensor(
            tle.dsa.subview(l_buf, [t_off, 0], [ROW_TILE, 1], [1, 1]),
            writable=False,
        )

        row_c_off = c_sub_base + (t_off + offs_r)[:, None] * CR_STRIDE
        c0 = tl.load(C + row_c_off + offs_128[None, :])
        r0 = tl.load(R + row_c_off + offs_128[None, :])
        c1 = tl.load(C + row_c_off + (CH1_OFF + offs_128)[None, :])
        r1 = tl.load(R + row_c_off + (CH1_OFF + offs_128)[None, :])
        qk0 = qs_t * ks0
        s0 = (c0.to(tl.float32) + r0) * qk0

        c2 = tl.load(C + row_c_off + (CH2_OFF + offs_128)[None, :])
        r2 = tl.load(R + row_c_off + (CH2_OFF + offs_128)[None, :])
        qk1 = qs_t * ks1
        s1 = (c1.to(tl.float32) + r1) * qk1

        qk2 = qs_t * ks2
        s2 = (c2.to(tl.float32) + r2) * qk2

        t_max = tl.maximum(
            tl.maximum(s0, s1, propagate_nan=tl.PropagateNan.ALL),
            s2,
            propagate_nan=tl.PropagateNan.ALL,
        )
        m_local = tl.max(t_max, axis=1, keep_dims=True)
        safe_local = tl.maximum(m_local, -1.0e30, propagate_nan=tl.PropagateNan.ALL)
        m_now = tl.maximum(m_prev_t, m_local, propagate_nan=tl.PropagateNan.ALL)
        safe_now = tl.maximum(m_now, -1.0e30, propagate_nan=tl.PropagateNan.ALL)
        alpha_t = tl.exp(m_prev_t - safe_now)
        beta_t = tl.exp(m_local - safe_now)
        l_prev_scaled = l_prev_t * alpha_t

        row_p_off = (t_off + offs_r)[:, None] * CR_STRIDE
        weight0 = tl.exp(s0 - safe_local)
        prob_sum = weight0
        tl.store(
            P + p_hi_base + row_p_off + offs_128[None, :],
            _quantize_s8_rint_f16(weight0.to(tl.float16) * ks_s0),
        )
        weight1 = tl.exp(s1 - safe_local)
        prob_sum = prob_sum + weight1
        tl.store(
            P + p_hi_base + row_p_off + (CH1_OFF + offs_128)[None, :],
            _quantize_s8_rint_f16(weight1.to(tl.float16) * ks_s1),
        )
        weight2 = tl.exp(s2 - safe_local)
        prob_sum = prob_sum + weight2
        tl.store(
            P + p_hi_base + row_p_off + (CH2_OFF + offs_128)[None, :],
            _quantize_s8_rint_f16(weight2.to(tl.float16) * ks_s2),
        )

        local_sum = tl.sum(prob_sum, axis=1, keep_dims=True)
        l_now = l_prev_scaled + local_sum * beta_t
        inv_l_now = 1.0 / tl.maximum(l_now, 1.0e-30, propagate_nan=tl.PropagateNan.ALL)
        acc_scale_t = l_prev_scaled * inv_l_now
        step_t = (ks_max_s * (DEQ_INV_SCALE_FP16 / 127.0)) * beta_t * inv_l_now

        tle.dsa.to_buffer(
            m_now,
            bind_buffer=tle.dsa.subview(m_buf, [t_off, 0], [ROW_TILE, 1], [1, 1]),
        )
        tle.dsa.to_buffer(
            l_now,
            bind_buffer=tle.dsa.subview(l_buf, [t_off, 0], [ROW_TILE, 1], [1, 1]),
        )
        tle.dsa.to_buffer(
            acc_scale_t.to(AS_DTYPE),
            bind_buffer=tle.dsa.subview(
                alpha_buf, [slot * SUB_M + t_off, 0], [ROW_TILE, 1], [1, 1]
            ),
        )
        tle.dsa.to_buffer(
            step_t,
            bind_buffer=tle.dsa.subview(
                step_buf, [slot * SUB_M + t_off, 0], [ROW_TILE, 1], [1, 1]
            ),
        )
    peaked_hit = tl.min(tle.dsa.to_tensor(l_buf, writable=False)) < (
        DENSE_FAST_L_SUM_THRESHOLD
    )
    if peaked_hit:
        tle.dsa.to_buffer(
            tle.dsa.to_tensor(m_save_buf, writable=False), bind_buffer=m_buf
        )
        tle.dsa.to_buffer(
            tle.dsa.to_tensor(l_save_buf, writable=False), bind_buffer=l_buf
        )
    return peaked_hit


@triton.jit
def _accum_pv_tile(acc_sv, upd_h, acc_scale_h, step_f32, prev_fp32_step, is_first):
    """Accumulate one PV tile into acc_sv without yielding extra 16x512 UB buffers."""
    if prev_fp32_step != 0:
        need_split = step_f32 > 65504.0
        step_lo_h = tl.where(need_split, step_f32 * (1.0 / 4096.0), step_f32).to(
            tl.float16
        )
        step_hi_h = tl.where(need_split, 4096.0, 1.0).to(tl.float16)
        if is_first:
            tle.dsa.to_buffer((upd_h * step_lo_h) * step_hi_h, bind_buffer=acc_sv)
        else:
            acc_prev_h = tle.dsa.to_tensor(acc_sv, writable=False)
            tle.dsa.to_buffer(
                acc_prev_h * acc_scale_h + (upd_h * step_lo_h) * step_hi_h,
                bind_buffer=acc_sv,
            )
    else:
        step_h = step_f32.to(tl.float16)
        if is_first:
            tle.dsa.to_buffer(upd_h * step_h, bind_buffer=acc_sv)
        else:
            acc_prev_h = tle.dsa.to_tensor(acc_sv, writable=False)
            tle.dsa.to_buffer(
                acc_prev_h * acc_scale_h + upd_h * step_h, bind_buffer=acc_sv
            )


@triton.jit(do_not_specialize=["TASKS", "WIDTH", "FLAG_STRIDE", "BATCH"])
def window_pipeline(
    Q,
    QR,
    K,
    KR,
    QS,
    KS,
    Table,
    Lens,
    C,
    R,
    P,
    PV,
    PV_h,
    Out,
    Lse,
    TASKS,
    WIDTH,
    FLAG_STRIDE,
    CORES: tl.constexpr,
    SCALE: tl.constexpr,
    H: tl.constexpr,
    S: tl.constexpr,
    CAUSAL: tl.constexpr,
    M: tl.constexpr,
    BATCH,
    STRIDE: tl.constexpr,
    SPLIT_BALANCED: tl.constexpr = False,
):
    G_TOKENS: tl.constexpr = 384
    # The FP16 cast and RTNE digit contribute at most 1/32 and 1/2 rounding
    # error on [0, 127]. floor(127 / (1/32 + 1/2)) uses the full signed range.
    LOW_RADIX: tl.constexpr = 239.0
    PLANAR: tl.constexpr = M >= 64
    core = tl.program_id(0)

    GROUPS_PER_REQ: tl.constexpr = (H * S) // M
    PLAN_CAP: tl.constexpr = 128 * GROUPS_PER_REQ

    # Per-core scratch layout after PV ping-pong buffers (4 * M * 512 int32s/core):
    # - Flags:   CORES * FLAG_STRIDE * 16 int32s (unique 64B slot per step to
    #            avoid Ascend 910B AIC scalar D-cache stale reads across steps)
    # - When SPLIT_BALANCED: Plan_{gs,ge,ps} (3*PLAN_CAP*CORES), Plan_meta (32*CORES),
    #   PartOut (CORES*M*512 i32 = 2*CORES*M*512 f16), PartM/PartL (2*2*CORES*M f32),
    #   followed by Lse_tmp (BATCH * 2 * H f32).
    # - Otherwise: Plan (CORES * STRIDE i32), followed by Lse_tmp.
    flags_total_i32 = CORES * (FLAG_STRIDE.to(tl.int64) * 16)
    Flags = PV + CORES * (4 * M * 512)
    Plan = Flags + flags_total_i32
    if SPLIT_BALANCED:
        Plan_gs = Plan
        Plan_ge = Plan_gs + CORES * PLAN_CAP
        Plan_ps = Plan_ge + CORES * PLAN_CAP
        Plan_meta = Plan_ps + CORES * PLAN_CAP
        PartOut = (
            PV_h + (CORES * (4 * M * 512 + 3 * PLAN_CAP + 32) + flags_total_i32) * 2
        )
        PartM = (Plan_meta + CORES * 32 + CORES * (M * 512)).to(
            tl.pointer_type(tl.float32)
        )
        PartL = PartM + 2 * CORES * M
        Lse_tmp = PartL + 2 * CORES * M
    else:
        Lse_tmp = (Plan + CORES * STRIDE).to(tl.pointer_type(tl.float32))

    SUB_M: tl.constexpr = M // 2
    band: tl.constexpr = M // S
    ROW_TILE: tl.constexpr = 16 if SUB_M >= 16 else 8
    NUM_TILES: tl.constexpr = SUB_M // ROW_TILE
    PV_DB4: tl.constexpr = NUM_TILES == 4
    AS_DTYPE: tl.constexpr = tl.float16 if PV_DB4 else tl.float32
    USE_KSS2D: tl.constexpr = (S == 1) and (M == 64)

    with al.scope(core_mode="cube"):
        ensure_cube_mix_mode(Q, C)
        al.sync_block_wait("vector", "cube", 7, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)
        al.sync_block_set("cube", "vector", 7, PIPE.PIPE_FIX, PIPE.PIPE_MTE2)

        k0_l1_base: tl.constexpr = 0
        k1_l1_base: tl.constexpr = 3 * 65536
        q_l1_off: tl.constexpr = 6 * 65536
        qr_l1_off: tl.constexpr = q_l1_off + 512 * M
        tmp_l1_base: tl.constexpr = qr_l1_off + 128 * M
        tl.static_assert(tmp_l1_base + 48 * 1024 <= 512 * 1024)

        if SPLIT_BALANCED:
            c_iter_start = tl.load(Plan_meta + core * 32 + 0)
            c_iter_end = tl.load(Plan_meta + core * 32 + 1)
            c_iter_step = 1
        else:
            c_iter_start = core
            c_iter_end = TASKS
            c_iter_step = CORES

        c_flag_step = tl.full((), 0, dtype=tl.int64)
        for index in tl.range(c_iter_start, c_iter_end, c_iter_step, disable_licm=True):
            if SPLIT_BALANCED:
                b = index // GROUPS_PER_REQ
                head = (index % GROUPS_PER_REQ) * band
                n = tl.load(Lens + b)
                pages = tl.cdiv(n, 64)
                gs = tl.load(Plan_gs + core * PLAN_CAP + index)
                ge = tl.load(Plan_ge + core * PLAN_CAP + index)
                local_groups = ge - gs
            else:
                task = index
                if STRIDE:
                    task = tl.load(Plan + core * STRIDE + index // CORES)
                b = task // (H // band)
                head = task % (H // band) * band
                n = tl.load(Lens + b)
                pages = tl.cdiv(n, 64)
                gs = 0
                local_groups = tl.cdiv(n, G_TOKENS)
            if local_groups > 0:
                _cube_load_q_to_l1(Q, QR, q_l1_off, qr_l1_off, b, head, H, S, M, band)

                tab_base = b.to(tl.int64) * WIDTH
                slot_idx_0 = (core * 2).to(tl.int64)
                slot_idx_1 = (core * 2 + 1).to(tl.int64)
                c_base0 = slot_idx_0 * M * G_TOKENS
                c_base1 = slot_idx_1 * M * G_TOKENS
                p_hi_base_0 = slot_idx_0 * (2 * M * G_TOKENS)
                p_lo_base_0 = p_hi_base_0 + M * G_TOKENS
                pv_hi_base_0 = slot_idx_0 * (2 * M * 512)
                pv_lo_base_0 = pv_hi_base_0 + M * 512
                p_hi_base_1 = slot_idx_1 * (2 * M * G_TOKENS)
                p_lo_base_1 = p_hi_base_1 + M * G_TOKENS
                pv_hi_base_1 = slot_idx_1 * (2 * M * 512)
                pv_lo_base_1 = pv_hi_base_1 + M * 512
                _cube_qk_rope_window(
                    q_l1_off,
                    qr_l1_off,
                    k0_l1_base,
                    k1_l1_base,
                    tmp_l1_base,
                    K,
                    KR,
                    Table,
                    C,
                    R,
                    tab_base,
                    c_base0,
                    gs,
                    pages,
                    M,
                    PLANAR,
                    False,
                    local_groups > 1,
                )
                stage_sync(0, 0, False)

                for local_g in tl.range(0, local_groups, 2, disable_licm=True):
                    group = gs + local_g
                    # Even phase (slot 0): QK on k1 (group+1), PV on k0 (group) with refill to k0 (group+2).
                    has_next_0 = local_g + 1 < local_groups
                    if has_next_0:
                        _cube_qk_rope_window(
                            q_l1_off,
                            qr_l1_off,
                            k1_l1_base,
                            k0_l1_base,
                            tmp_l1_base,
                            K,
                            KR,
                            Table,
                            C,
                            R,
                            tab_base,
                            c_base1,
                            group + 1,
                            pages,
                            M,
                            PLANAR,
                            True,
                            False,
                        )
                        stage_sync(1, 0, False)

                    stage_sync(0, 1, True)
                    flag_off_0 = (core.to(tl.int64) * FLAG_STRIDE + c_flag_step) * 16
                    c_flag_step += 1
                    need_lo_0 = 1
                    use_fast_1d_0 = (n > 1024) & ((n - group * G_TOKENS) > 64)
                    if use_fast_1d_0:
                        f0_0 = tl.load(Flags + flag_off_0)
                        f1_0 = tl.load(Flags + flag_off_0 + 8)
                        need_lo_0 = tl.where((f0_0 | f1_0) != 0, 1, 0)

                    refill_k_0 = local_g + 2 < local_groups
                    _cube_pv_single(
                        P + p_hi_base_0,
                        PV_h + pv_hi_base_0,
                        k0_l1_base,
                        tmp_l1_base,
                        K,
                        Table,
                        tab_base,
                        group + 2,
                        pages,
                        refill_k_0 & (need_lo_0 == 0),
                        M,
                        PLANAR,
                    )
                    if need_lo_0 != 0:
                        _cube_pv_single(
                            P + p_lo_base_0,
                            PV_h + pv_lo_base_0,
                            k0_l1_base,
                            tmp_l1_base,
                            K,
                            Table,
                            tab_base,
                            group + 2,
                            pages,
                            refill_k_0,
                            M,
                            PLANAR,
                        )
                    stage_sync(0, 2, False)

                    # Odd phase (slot 1): QK on k0 (group+2), PV on k1 (group+1) with refill to k1 (group+3).
                    if has_next_0:
                        group1 = group + 1
                        has_next_1 = local_g + 2 < local_groups
                        if has_next_1:
                            _cube_qk_rope_window(
                                q_l1_off,
                                qr_l1_off,
                                k0_l1_base,
                                k1_l1_base,
                                tmp_l1_base,
                                K,
                                KR,
                                Table,
                                C,
                                R,
                                tab_base,
                                c_base0,
                                group + 2,
                                pages,
                                M,
                                PLANAR,
                                True,
                                False,
                            )
                            stage_sync(0, 0, False)

                        stage_sync(1, 1, True)
                        flag_off_1 = (
                            core.to(tl.int64) * FLAG_STRIDE + c_flag_step
                        ) * 16
                        c_flag_step += 1
                        need_lo_1 = 1
                        use_fast_1d_1 = (n > 1024) & ((n - group1 * G_TOKENS) > 64)
                        if use_fast_1d_1:
                            f0_1 = tl.load(Flags + flag_off_1)
                            f1_1 = tl.load(Flags + flag_off_1 + 8)
                            need_lo_1 = tl.where((f0_1 | f1_1) != 0, 1, 0)

                        refill_k_1 = local_g + 3 < local_groups
                        _cube_pv_single(
                            P + p_hi_base_1,
                            PV_h + pv_hi_base_1,
                            k1_l1_base,
                            tmp_l1_base,
                            K,
                            Table,
                            tab_base,
                            group + 3,
                            pages,
                            refill_k_1 & (need_lo_1 == 0),
                            M,
                            PLANAR,
                        )
                        if need_lo_1 != 0:
                            _cube_pv_single(
                                P + p_lo_base_1,
                                PV_h + pv_lo_base_1,
                                k1_l1_base,
                                tmp_l1_base,
                                K,
                                Table,
                                tab_base,
                                group + 3,
                                pages,
                                refill_k_1,
                                M,
                                PLANAR,
                            )
                        stage_sync(1, 2, False)
                if SPLIT_BALANCED:
                    al.sync_block_wait(
                        "vector", "cube", 6, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2
                    )
            if not SPLIT_BALANCED:
                al.sync_block_wait("vector", "cube", 6, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)

    with al.scope(core_mode="vector"):
        sub_id = al.sub_vec_id()
        if sub_id == 0:
            if SPLIT_BALANCED:
                _vec_build_balanced_plan(
                    Lens,
                    Plan_gs,
                    Plan_ge,
                    Plan_ps,
                    Plan_meta,
                    core,
                    BATCH,
                    TASKS,
                    CORES,
                    G_TOKENS,
                    GROUPS_PER_REQ,
                )
            elif STRIDE:
                requests = tl.arange(0, 128)
                lengths = tl.load(Lens + requests, mask=requests < BATCH, other=0)
                wave = tl.arange(0, STRIDE)
                start = wave * CORES
                tasks = start + core
                if tl.min(tl.where(requests < BATCH, lengths, 2147483647), 0) != tl.max(
                    lengths, 0
                ):
                    cost = lengths // G_TOKENS + (lengths % G_TOKENS != 0).to(tl.int32)
                    keys = tl.where(
                        requests < BATCH,
                        tl.minimum(cost, 131071) * 128 + 127 - requests,
                        -1,
                    )
                    ranked = 127 - (
                        al.sort(keys.to(tl.float32), descending=True).to(tl.int32) & 127
                    )
                    width = tl.minimum(CORES, TASKS - start)
                    slot_s = tl.where((wave & 1) == 0, tasks, start + width - 1 - core)
                    safe_slot = tl.minimum(tl.maximum(slot_s, 0), TASKS - 1)
                    req_rank = safe_slot // GROUPS_PER_REQ
                    b_r = tl.gather(ranked.to(tl.float32), req_rank, 0).to(tl.int32)
                    tasks = b_r * GROUPS_PER_REQ + (safe_slot % GROUPS_PER_REQ)
                tl.store(Plan + core * STRIDE + wave, tasks)
        al.sync_block_set("vector", "cube", 7, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)
        al.sync_block_wait("cube", "vector", 7, PIPE.PIPE_FIX, PIPE.PIPE_MTE2)

        sub = sub_id * SUB_M
        offs_8 = tl.arange(0, 8)
        offs_r = tl.arange(0, ROW_TILE)
        offs_64 = tl.arange(0, 64)
        offs_128 = tl.arange(0, 128)
        offs_512 = tl.arange(0, 512)
        offs_sub = tl.arange(0, SUB_M)

        ks_buf = tle.dsa.alloc([3, 128], tl.float32, tle.dsa.ascend.UB)
        if USE_KSS2D:
            ks_s2d_buf = tle.dsa.alloc(
                [3 * ROW_TILE, 128], tl.float16, tle.dsa.ascend.UB
            )
        acc_buf = tle.dsa.alloc([SUB_M, 512], tl.float16, tle.dsa.ascend.UB)
        # Keep row-stat buffers with keep_dims=True so broadcast operands stay
        # contiguous strided<[1, 1]> for vsub/vmul_2d. m_buf/l_buf are updated
        # in place per tile; alpha_buf/step_buf are ping-ponged for prior-slot PV.
        qs_buf = tle.dsa.alloc([SUB_M, 1], tl.float32, tle.dsa.ascend.UB)
        m_buf = tle.dsa.alloc([SUB_M, 1], tl.float32, tle.dsa.ascend.UB)
        l_buf = tle.dsa.alloc([SUB_M, 1], tl.float32, tle.dsa.ascend.UB)
        alpha_buf = tle.dsa.alloc([2 * SUB_M, 1], AS_DTYPE, tle.dsa.ascend.UB)
        # Keep step_buf in FP32 so large k_scale (>507.7) never overflows FP16.
        step_buf = tle.dsa.alloc([2 * SUB_M, 1], tl.float32, tle.dsa.ascend.UB)
        if PV_DB4:
            m_save_buf = tle.dsa.alloc([SUB_M, 1], tl.float32, tle.dsa.ascend.UB)
            l_save_buf = tle.dsa.alloc([SUB_M, 1], tl.float32, tle.dsa.ascend.UB)

        CR_STRIDE: tl.constexpr = 128 if PLANAR else G_TOKENS
        CH1_OFF: tl.constexpr = (M * 128) if PLANAR else 128
        CH2_OFF: tl.constexpr = (2 * M * 128) if PLANAR else 256

        if SPLIT_BALANCED:
            v_iter_start = tl.load(Plan_meta + core * 32 + 0)
            v_iter_end = tl.load(Plan_meta + core * 32 + 1)
            v_iter_step = 1
        else:
            v_iter_start = core
            v_iter_end = TASKS
            v_iter_step = CORES

        v_flag_step = tl.full((), 0, dtype=tl.int64)
        for index in tl.range(v_iter_start, v_iter_end, v_iter_step, disable_licm=True):
            if SPLIT_BALANCED:
                b = index // GROUPS_PER_REQ
                head = (index % GROUPS_PER_REQ) * band
                gs = tl.load(Plan_gs + core * PLAN_CAP + index)
                ge = tl.load(Plan_ge + core * PLAN_CAP + index)
                pslot = tl.load(Plan_ps + core * PLAN_CAP + index)
                local_groups = ge - gs
            else:
                task = index
                if STRIDE:
                    task = tl.load(Plan + core * STRIDE + index // CORES)
                b = task // (H // band)
                head = task % (H // band) * band
                gs = 0
                pslot = -1
                local_groups = tl.cdiv(tl.load(Lens + b), G_TOKENS)
            if S == 2:
                q_sub = sub_id
                h_sub = head
                row_base = (b.to(tl.int64) * 2 + q_sub) * H + h_sub
            else:
                q_sub = 0
                h_sub = head + sub
                row_base = b.to(tl.int64) * H + h_sub

            n = tl.load(Lens + b)
            pages = tl.cdiv(n, 64)
            tab_base = b.to(tl.int64) * WIDTH

            if local_groups == 0:
                if not SPLIT_BALANCED:
                    if S == 2:
                        tl.store(
                            Lse_tmp + row_base + offs_sub,
                            tl.full((SUB_M,), float("inf"), tl.float32),
                        )
                    else:
                        empty_lse_off = b.to(tl.int64) * H + h_sub + offs_sub
                        tl.store(
                            Lse + empty_lse_off,
                            tl.full((SUB_M,), float("inf"), tl.float32),
                        )
                    for t in tl.static_range(NUM_TILES):
                        r_idx = row_base + t * ROW_TILE + offs_r
                        tl.store(
                            Out + r_idx[:, None] * 512 + offs_512[None, :],
                            tl.zeros((ROW_TILE, 512), dtype=tl.bfloat16),
                        )
                    al.sync_block_set(
                        "vector", "cube", 6, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2
                    )
            else:
                causal_drop = 1 if (S == 2 and CAUSAL) else 0
                causal_sub = tl.where(sub_id == 0, causal_drop, 0)
                qs_all = tl.load(QS + row_base + offs_sub) * SCALE
                tle.dsa.to_buffer(
                    qs_all.reshape(SUB_M, 1),
                    bind_buffer=qs_buf,
                )
                tle.dsa.to_buffer(
                    tl.full((SUB_M, 1), -float("inf"), tl.float32),
                    bind_buffer=m_buf,
                )
                tle.dsa.to_buffer(
                    tl.zeros((SUB_M, 1), tl.float32),
                    bind_buffer=l_buf,
                )
                prev_lo_mask = tl.full((), 0, dtype=tl.int32)
                prev_fp32_step = tl.full((), 0, dtype=tl.int32)

                for local_g in tl.range(0, local_groups, disable_licm=True):
                    group = gs + local_g
                    slot = local_g % 2
                    prev_slot = 1 - slot
                    slot_idx = (core * 2 + slot).to(tl.int64)
                    flag_off = (core.to(tl.int64) * FLAG_STRIDE + v_flag_step) * 16
                    v_flag_step += 1
                    visible = n - group * G_TOKENS
                    valid = tl.maximum(visible - causal_sub, 0)

                    # Load 6 KS pages into [3, 128] and compute outlier/scale stats
                    # before stage_sync(slot, 0) to overlap with Cube QK+RoPE.
                    ks_max_v = tl.zeros((1, 64), dtype=tl.float32)
                    ks_sum_v = tl.zeros((1, 64), dtype=tl.float32)
                    if visible >= G_TOKENS:
                        for p in tl.static_range(6):
                            pg = tl.load(Table + tab_base + group * 6 + p).to(tl.int64)
                            ks_p = tl.load(KS + pg * 64 + offs_64)[None, :]
                            tle.dsa.to_buffer(
                                ks_p,
                                bind_buffer=tle.dsa.subview(
                                    ks_buf, [p // 2, (p % 2) * 64], [1, 64], [1, 1]
                                ),
                            )
                            ks_max_v = tl.maximum(
                                ks_max_v, ks_p, propagate_nan=tl.PropagateNan.ALL
                            )
                            ks_sum_v += ks_p
                    else:
                        for p in tl.static_range(6):
                            p_idx = tl.minimum(group * 6 + p, pages - 1)
                            pg = tl.load(Table + tab_base + p_idx).to(tl.int64)
                            tok_mask = (p * 64 + offs_64) < visible
                            ks_p = tl.load(
                                KS + pg * 64 + offs_64, mask=tok_mask, other=0.0
                            )[None, :]
                            tle.dsa.to_buffer(
                                ks_p,
                                bind_buffer=tle.dsa.subview(
                                    ks_buf, [p // 2, (p % 2) * 64], [1, 64], [1, 1]
                                ),
                            )
                            ks_max_v = tl.maximum(
                                ks_max_v, ks_p, propagate_nan=tl.PropagateNan.ALL
                            )
                            ks_sum_v += ks_p

                    ks0 = tle.dsa.to_tensor(
                        tle.dsa.subview(ks_buf, [0, 0], [1, 128], [1, 1]),
                        writable=False,
                    )
                    ks1 = tle.dsa.to_tensor(
                        tle.dsa.subview(ks_buf, [1, 0], [1, 128], [1, 1]),
                        writable=False,
                    )
                    ks2 = tle.dsa.to_tensor(
                        tle.dsa.subview(ks_buf, [2, 0], [1, 128], [1, 1]),
                        writable=False,
                    )

                    use_fast_1d = (n > 1024) & (visible > 64)
                    ks_max_s = tl.max(ks_max_v)
                    ks_sum_s = tl.sum(ks_sum_v)
                    eff_vis = tl.minimum(visible, G_TOKENS).to(tl.float32)
                    ks_outlier = (ks_max_s * eff_vis) > (4.0 * ks_sum_s)
                    l_prev_min = tl.min(tle.dsa.to_tensor(l_buf, writable=False))
                    use_grp_fast = (
                        use_fast_1d
                        & (not ks_outlier)
                        & (l_prev_min >= DENSE_FAST_L_SUM_THRESHOLD)
                    )
                    ks_inv_max = 127.0 / tl.maximum(
                        ks_max_s, 1.0e-30, propagate_nan=tl.PropagateNan.ALL
                    )
                    ks_s0 = (ks0 * ks_inv_max).to(tl.float16)
                    ks_s1 = (ks1 * ks_inv_max).to(tl.float16)
                    ks_s2 = (ks2 * ks_inv_max).to(tl.float16)
                    if USE_KSS2D:
                        if use_grp_fast:
                            tle.dsa.to_buffer(
                                tl.broadcast_to(ks_s0, (ROW_TILE, 128)),
                                bind_buffer=tle.dsa.subview(
                                    ks_s2d_buf, [0, 0], [ROW_TILE, 128], [1, 1]
                                ),
                            )
                            tle.dsa.to_buffer(
                                tl.broadcast_to(ks_s1, (ROW_TILE, 128)),
                                bind_buffer=tle.dsa.subview(
                                    ks_s2d_buf, [ROW_TILE, 0], [ROW_TILE, 128], [1, 1]
                                ),
                            )
                            tle.dsa.to_buffer(
                                tl.broadcast_to(ks_s2, (ROW_TILE, 128)),
                                bind_buffer=tle.dsa.subview(
                                    ks_s2d_buf,
                                    [2 * ROW_TILE, 0],
                                    [ROW_TILE, 128],
                                    [1, 1],
                                ),
                            )

                    stage_sync(slot, 0, True)

                    c_sub_base = (
                        (slot_idx * (M * G_TOKENS) + sub * 128)
                        if PLANAR
                        else ((slot_idx * M + sub) * G_TOKENS)
                    )
                    p_hi_base = (
                        (slot_idx * (2 * M * G_TOKENS) + sub * 128)
                        if PLANAR
                        else (slot_idx * (2 * M * G_TOKENS) + sub * G_TOKENS)
                    )
                    p_lo_base = p_hi_base + M * G_TOKENS
                    sub_lo_mask = tl.full((), 0, dtype=tl.int32)
                    # step_t <= ks_max_s * (16384/127); ks_max_s <= 507 guarantees FP16 safety.
                    sub_fp32_step = tl.where(ks_max_s > 507.0, 1, 0).to(tl.int32)
                    run_general = tl.full((), True, dtype=tl.int1)
                    if PV_DB4:
                        if (
                            (local_g > 0)
                            & use_grp_fast
                            & (valid >= G_TOKENS)
                            & (ks_max_s <= 507.0)
                        ):
                            run_general = _vec_pv_db4_fast_full(
                                C,
                                R,
                                P,
                                c_sub_base,
                                p_hi_base,
                                slot,
                                qs_buf,
                                m_buf,
                                l_buf,
                                m_save_buf,
                                l_save_buf,
                                alpha_buf,
                                step_buf,
                                ks0,
                                ks1,
                                ks2,
                                ks_s0,
                                ks_s1,
                                ks_s2,
                                ks_max_s,
                                offs_r,
                                offs_128,
                                SUB_M,
                                ROW_TILE,
                                NUM_TILES,
                                CR_STRIDE,
                                CH1_OFF,
                                CH2_OFF,
                                AS_DTYPE,
                            )

                    if run_general:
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

                            row_c_off = (
                                c_sub_base + (t_off + offs_r)[:, None] * CR_STRIDE
                            )
                            c0 = tl.load(C + row_c_off + offs_128[None, :])
                            r0 = tl.load(R + row_c_off + offs_128[None, :])
                            c1 = tl.load(C + row_c_off + (CH1_OFF + offs_128)[None, :])
                            r1 = tl.load(R + row_c_off + (CH1_OFF + offs_128)[None, :])
                            qk0 = qs_t * ks0
                            s0 = (c0.to(tl.float32) + r0) * qk0
                            if not PLANAR:
                                if valid < 128:
                                    s0 = tl.where(
                                        offs_128[None, :] < valid, s0, -float("inf")
                                    )
                            c2 = tl.load(C + row_c_off + (CH2_OFF + offs_128)[None, :])
                            r2 = tl.load(R + row_c_off + (CH2_OFF + offs_128)[None, :])
                            qk1 = qs_t * ks1
                            s1 = (c1.to(tl.float32) + r1) * qk1
                            if not PLANAR:
                                if valid < 256:
                                    s1 = tl.where(
                                        (128 + offs_128)[None, :] < valid,
                                        s1,
                                        -float("inf"),
                                    )
                            qk2 = qs_t * ks2
                            s2 = (c2.to(tl.float32) + r2) * qk2
                            if PLANAR:
                                if valid < G_TOKENS:
                                    # Keep window_pipeline inline; splitting or unwrapping
                                    # regresses BiShengIR UB liveness by +4% to +141%.
                                    if valid < 128:  # ops-lint: ignore[DEEP_NESTING]
                                        s0 = tl.where(
                                            offs_128[None, :] < valid, s0, -float("inf")
                                        )
                                    if valid < 256:
                                        s1 = tl.where(
                                            (128 + offs_128)[None, :] < valid,
                                            s1,
                                            -float("inf"),
                                        )
                                    s2 = tl.where(
                                        (256 + offs_128)[None, :] < valid,
                                        s2,
                                        -float("inf"),
                                    )
                            else:
                                if valid < G_TOKENS:
                                    s2 = tl.where(
                                        (256 + offs_128)[None, :] < valid,
                                        s2,
                                        -float("inf"),
                                    )

                            t_max = tl.maximum(
                                tl.maximum(s0, s1, propagate_nan=tl.PropagateNan.ALL),
                                s2,
                                propagate_nan=tl.PropagateNan.ALL,
                            )
                            m_local = tl.max(t_max, axis=1, keep_dims=True)
                            safe_local = tl.maximum(
                                m_local, -1.0e30, propagate_nan=tl.PropagateNan.ALL
                            )
                            if local_g == 0:
                                m_now = m_local
                                alpha_t = tl.zeros((ROW_TILE, 1), dtype=tl.float32)
                                beta_t = tl.full((ROW_TILE, 1), 1.0, dtype=tl.float32)
                                l_prev_scaled = tl.zeros(
                                    (ROW_TILE, 1), dtype=tl.float32
                                )
                            else:
                                m_now = tl.maximum(
                                    m_prev_t, m_local, propagate_nan=tl.PropagateNan.ALL
                                )
                                safe_now = tl.maximum(
                                    m_now, -1.0e30, propagate_nan=tl.PropagateNan.ALL
                                )
                                alpha_t = tl.exp(m_prev_t - safe_now)
                                beta_t = tl.exp(m_local - safe_now)
                                l_prev_scaled = l_prev_t * alpha_t
                            use_fast_no_lo = (
                                (local_g > 0)
                                & use_grp_fast
                                & (valid >= G_TOKENS)
                                & (tl.min(l_prev_scaled) >= DENSE_FAST_L_SUM_THRESHOLD)
                            )

                            row_p_off = (t_off + offs_r)[:, None] * CR_STRIDE
                            if use_fast_no_lo:
                                weight0 = tl.exp(s0 - safe_local)
                                prob_sum = weight0
                                if USE_KSS2D:
                                    ks_m0 = tle.dsa.to_tensor(
                                        tle.dsa.subview(
                                            ks_s2d_buf,
                                            [0, 0],
                                            [ROW_TILE, 128],
                                            [1, 1],
                                        ),
                                        writable=False,
                                    )
                                else:
                                    ks_m0 = ks_s0
                                tl.store(
                                    P + p_hi_base + row_p_off + offs_128[None, :],
                                    _quantize_s8_rint_f16(
                                        weight0.to(tl.float16) * ks_m0
                                    ),
                                )

                                weight1 = tl.exp(s1 - safe_local)
                                prob_sum = prob_sum + weight1
                                if USE_KSS2D:
                                    ks_m1 = tle.dsa.to_tensor(
                                        tle.dsa.subview(
                                            ks_s2d_buf,
                                            [ROW_TILE, 0],
                                            [ROW_TILE, 128],
                                            [1, 1],
                                        ),
                                        writable=False,
                                    )
                                else:
                                    ks_m1 = ks_s1
                                tl.store(
                                    P
                                    + p_hi_base
                                    + row_p_off
                                    + (CH1_OFF + offs_128)[None, :],
                                    _quantize_s8_rint_f16(
                                        weight1.to(tl.float16) * ks_m1
                                    ),
                                )

                                weight2 = tl.exp(s2 - safe_local)
                                prob_sum = prob_sum + weight2
                                if USE_KSS2D:
                                    ks_m2 = tle.dsa.to_tensor(
                                        tle.dsa.subview(
                                            ks_s2d_buf,
                                            [2 * ROW_TILE, 0],
                                            [ROW_TILE, 128],
                                            [1, 1],
                                        ),
                                        writable=False,
                                    )
                                else:
                                    ks_m2 = ks_s2
                                tl.store(
                                    P
                                    + p_hi_base
                                    + row_p_off
                                    + (CH2_OFF + offs_128)[None, :],
                                    _quantize_s8_rint_f16(
                                        weight2.to(tl.float16) * ks_m2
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
                            else:
                                w0 = tl.exp(s0 - safe_local)
                                t_sum = w0
                                rk0 = w0 * ks0

                                w1 = tl.exp(s1 - safe_local)
                                t_sum = t_sum + w1
                                rk1 = w1 * ks1

                                w2 = tl.exp(s2 - safe_local)
                                t_sum = t_sum + w2
                                rk2 = w2 * ks2

                                local_sum = tl.sum(t_sum, axis=1, keep_dims=True)
                                if local_g == 0:
                                    l_now = local_sum
                                else:
                                    l_now = l_prev_scaled + local_sum * beta_t

                                tile_need_lo = (
                                    (not use_fast_1d)
                                    | ks_outlier
                                    | (
                                        (valid > 4)
                                        & (tl.min(l_now) < DENSE_FAST_L_SUM_THRESHOLD)
                                    )
                                )
                                tile_lo_i32 = tl.where(tile_need_lo, 1, 0).to(tl.int32)
                                sub_lo_mask = sub_lo_mask | (tile_lo_i32 << t)

                                high_t = tl.max(
                                    tl.maximum(
                                        tl.maximum(
                                            rk0, rk1, propagate_nan=tl.PropagateNan.ALL
                                        ),
                                        rk2,
                                        propagate_nan=tl.PropagateNan.ALL,
                                    ),
                                    axis=1,
                                    keep_dims=True,
                                )
                                inv_step = 127.0 / tl.maximum(
                                    high_t, 1.0e-30, propagate_nan=tl.PropagateNan.ALL
                                )
                                inv_l_now = 1.0 / tl.maximum(
                                    l_now, 1.0e-30, propagate_nan=tl.PropagateNan.ALL
                                )
                                acc_scale_t = l_prev_scaled * inv_l_now
                                step_t = (
                                    (high_t * (DEQ_INV_SCALE_FP16 / 127.0))
                                    * beta_t
                                    * inv_l_now
                                )

                                q_f0 = rk0 * inv_step
                                q_hi0 = _quantize_s8_rint(q_f0)
                                tl.store(
                                    P + p_hi_base + row_p_off + offs_128[None, :], q_hi0
                                )
                                if tile_need_lo:
                                    tl.store(
                                        P + p_lo_base + row_p_off + offs_128[None, :],
                                        _quantize_s8_rint(
                                            (q_f0 - q_hi0.to(tl.float32)) * LOW_RADIX
                                        ),
                                    )

                                q_f1 = rk1 * inv_step
                                q_hi1 = _quantize_s8_rint(q_f1)
                                tl.store(
                                    P
                                    + p_hi_base
                                    + row_p_off
                                    + (CH1_OFF + offs_128)[None, :],
                                    q_hi1,
                                )
                                if tile_need_lo:
                                    tl.store(
                                        P
                                        + p_lo_base
                                        + row_p_off
                                        + (CH1_OFF + offs_128)[None, :],
                                        _quantize_s8_rint(
                                            (q_f1 - q_hi1.to(tl.float32)) * LOW_RADIX
                                        ),
                                    )

                                q_f2 = rk2 * inv_step
                                q_hi2 = _quantize_s8_rint(q_f2)
                                tl.store(
                                    P
                                    + p_hi_base
                                    + row_p_off
                                    + (CH2_OFF + offs_128)[None, :],
                                    q_hi2,
                                )
                                if tile_need_lo:
                                    tl.store(
                                        P
                                        + p_lo_base
                                        + row_p_off
                                        + (CH2_OFF + offs_128)[None, :],
                                        _quantize_s8_rint(
                                            (q_f2 - q_hi2.to(tl.float32)) * LOW_RADIX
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
                                    [slot * SUB_M + t_off, 0],
                                    [ROW_TILE, 1],
                                    [1, 1],
                                ),
                            )
                            tle.dsa.to_buffer(
                                step_t,
                                bind_buffer=tle.dsa.subview(
                                    step_buf,
                                    [slot * SUB_M + t_off, 0],
                                    [ROW_TILE, 1],
                                    [1, 1],
                                ),
                            )

                    if use_fast_1d:
                        sub_need_lo = tl.where(sub_lo_mask != 0, 1, 0).to(tl.int32)
                        tl.store(
                            Flags + flag_off + sub_id * 8 + offs_8,
                            tl.zeros((8,), dtype=tl.int32) + sub_need_lo,
                        )

                    stage_sync(slot, 1, False)

                    # Accumulate prior window (local_g - 1, on prev_slot) while Cube computes PV(local_g).
                    if local_g > 0:
                        stage_sync(prev_slot, 2, True)
                        prior_idx = (core * 2 + prev_slot).to(tl.int64)
                        pv_hi_base = prior_idx * (2 * M * 512) + sub * 512
                        pv_lo_base = pv_hi_base + M * 512
                        done_pv_db4 = tl.full((), False, dtype=tl.int1)
                        if PV_DB4:
                            if (
                                (local_g > 1)
                                & (prev_lo_mask == 0)
                                & (prev_fp32_step == 0)
                            ):
                                pv0 = tl.load(
                                    PV_h
                                    + pv_hi_base
                                    + offs_r[:, None] * 512
                                    + offs_512[None, :]
                                )
                                pv1 = tl.load(
                                    PV_h
                                    + pv_hi_base
                                    + (ROW_TILE + offs_r)[:, None] * 512
                                    + offs_512[None, :]
                                )
                                st0 = tle.dsa.to_tensor(
                                    tle.dsa.subview(
                                        step_buf,
                                        [prev_slot * SUB_M, 0],
                                        [ROW_TILE, 1],
                                        [1, 1],
                                    ),
                                    writable=False,
                                ).to(tl.float16)
                                al0 = tle.dsa.to_tensor(
                                    tle.dsa.subview(
                                        alpha_buf,
                                        [prev_slot * SUB_M, 0],
                                        [ROW_TILE, 1],
                                        [1, 1],
                                    ),
                                    writable=False,
                                )
                                sv0 = tle.dsa.subview(
                                    acc_buf, [0, 0], [ROW_TILE, 512], [1, 1]
                                )
                                tle.dsa.to_buffer(
                                    tle.dsa.to_tensor(sv0, writable=False) * al0
                                    + pv0 * st0,
                                    bind_buffer=sv0,
                                )

                                pv2 = tl.load(
                                    PV_h
                                    + pv_hi_base
                                    + (2 * ROW_TILE + offs_r)[:, None] * 512
                                    + offs_512[None, :]
                                )
                                st1 = tle.dsa.to_tensor(
                                    tle.dsa.subview(
                                        step_buf,
                                        [prev_slot * SUB_M + ROW_TILE, 0],
                                        [ROW_TILE, 1],
                                        [1, 1],
                                    ),
                                    writable=False,
                                ).to(tl.float16)
                                al1 = tle.dsa.to_tensor(
                                    tle.dsa.subview(
                                        alpha_buf,
                                        [prev_slot * SUB_M + ROW_TILE, 0],
                                        [ROW_TILE, 1],
                                        [1, 1],
                                    ),
                                    writable=False,
                                )
                                sv1 = tle.dsa.subview(
                                    acc_buf, [ROW_TILE, 0], [ROW_TILE, 512], [1, 1]
                                )
                                tle.dsa.to_buffer(
                                    tle.dsa.to_tensor(sv1, writable=False) * al1
                                    + pv1 * st1,
                                    bind_buffer=sv1,
                                )

                                pv3 = tl.load(
                                    PV_h
                                    + pv_hi_base
                                    + (3 * ROW_TILE + offs_r)[:, None] * 512
                                    + offs_512[None, :]
                                )
                                st2 = tle.dsa.to_tensor(
                                    tle.dsa.subview(
                                        step_buf,
                                        [prev_slot * SUB_M + 2 * ROW_TILE, 0],
                                        [ROW_TILE, 1],
                                        [1, 1],
                                    ),
                                    writable=False,
                                ).to(tl.float16)
                                al2 = tle.dsa.to_tensor(
                                    tle.dsa.subview(
                                        alpha_buf,
                                        [prev_slot * SUB_M + 2 * ROW_TILE, 0],
                                        [ROW_TILE, 1],
                                        [1, 1],
                                    ),
                                    writable=False,
                                )
                                sv2 = tle.dsa.subview(
                                    acc_buf, [2 * ROW_TILE, 0], [ROW_TILE, 512], [1, 1]
                                )
                                tle.dsa.to_buffer(
                                    tle.dsa.to_tensor(sv2, writable=False) * al2
                                    + pv2 * st2,
                                    bind_buffer=sv2,
                                )

                                st3 = tle.dsa.to_tensor(
                                    tle.dsa.subview(
                                        step_buf,
                                        [prev_slot * SUB_M + 3 * ROW_TILE, 0],
                                        [ROW_TILE, 1],
                                        [1, 1],
                                    ),
                                    writable=False,
                                ).to(tl.float16)
                                al3 = tle.dsa.to_tensor(
                                    tle.dsa.subview(
                                        alpha_buf,
                                        [prev_slot * SUB_M + 3 * ROW_TILE, 0],
                                        [ROW_TILE, 1],
                                        [1, 1],
                                    ),
                                    writable=False,
                                )
                                sv3 = tle.dsa.subview(
                                    acc_buf, [3 * ROW_TILE, 0], [ROW_TILE, 512], [1, 1]
                                )
                                tle.dsa.to_buffer(
                                    tle.dsa.to_tensor(sv3, writable=False) * al3
                                    + pv3 * st3,
                                    bind_buffer=sv3,
                                )
                                done_pv_db4 = tl.full((), True, dtype=tl.int1)
                        if not done_pv_db4:
                            for t in range(NUM_TILES):
                                t_off = t * ROW_TILE
                                prior_lo = (prev_lo_mask >> t) & 1
                                step_f32 = tle.dsa.to_tensor(
                                    tle.dsa.subview(
                                        step_buf,
                                        [prev_slot * SUB_M + t_off, 0],
                                        [ROW_TILE, 1],
                                        [1, 1],
                                    ),
                                    writable=False,
                                )
                                acc_scale_h = tle.dsa.to_tensor(
                                    tle.dsa.subview(
                                        alpha_buf,
                                        [prev_slot * SUB_M + t_off, 0],
                                        [ROW_TILE, 1],
                                        [1, 1],
                                    ),
                                    writable=False,
                                ).to(tl.float16)
                                acc_sv = tle.dsa.subview(
                                    acc_buf, [t_off, 0], [ROW_TILE, 512], [1, 1]
                                )
                                pv_off = (t_off + offs_r)[:, None] * 512 + offs_512[
                                    None, :
                                ]
                                if prior_lo != 0:
                                    upd_h = tl.load(
                                        PV_h + pv_hi_base + pv_off
                                    ) + tl.load(PV_h + pv_lo_base + pv_off) * tl.full(
                                        (), 1.0 / LOW_RADIX, dtype=tl.float16
                                    )
                                else:
                                    upd_h = tl.load(PV_h + pv_hi_base + pv_off)
                                _accum_pv_tile(
                                    acc_sv,
                                    upd_h,
                                    acc_scale_h,
                                    step_f32,
                                    prev_fp32_step,
                                    local_g == 1,
                                )

                    prev_lo_mask = sub_lo_mask
                    prev_fp32_step = sub_fp32_step

                # All QK readers have finished. Cube can start the following
                # request while we drain PV. The next PV write is still gated
                # by the next request's P-ready signal.
                al.sync_block_set("vector", "cube", 6, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)
                # Final window accumulation & writeback.
                last = (local_groups - 1) % 2
                last_idx = (core * 2 + last).to(tl.int64)
                stage_sync(last, 2, True)
                pv_hi_base = last_idx * (2 * M * 512) + sub * 512
                pv_lo_base = pv_hi_base + M * 512
                first_empty = (n == 1) & (S == 2) & CAUSAL & (sub_id == 0)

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
                    acc_scale_h = tle.dsa.to_tensor(
                        tle.dsa.subview(
                            alpha_buf, [last * SUB_M + t_off, 0], [ROW_TILE, 1], [1, 1]
                        ),
                        writable=False,
                    ).to(tl.float16)
                    step_f32 = tle.dsa.to_tensor(
                        tle.dsa.subview(
                            step_buf, [last * SUB_M + t_off, 0], [ROW_TILE, 1], [1, 1]
                        ),
                        writable=False,
                    )
                    acc_sv = tle.dsa.subview(
                        acc_buf, [t_off, 0], [ROW_TILE, 512], [1, 1]
                    )
                    pv_off = (t_off + offs_r)[:, None] * 512 + offs_512[None, :]
                    if last_lo != 0:
                        upd_h = tl.load(PV_h + pv_hi_base + pv_off) + tl.load(
                            PV_h + pv_lo_base + pv_off
                        ) * tl.full((), 1.0 / LOW_RADIX, dtype=tl.float16)
                    else:
                        upd_h = tl.load(PV_h + pv_hi_base + pv_off)
                    _accum_pv_tile(
                        acc_sv,
                        upd_h,
                        acc_scale_h,
                        step_f32,
                        prev_fp32_step,
                        local_groups == 1,
                    )
                    acc_fin_h = tle.dsa.to_tensor(acc_sv, writable=False)

                    if SPLIT_BALANCED:
                        wrote_part = pslot >= 0
                        if wrote_part:
                            is_empty_p = (l_t <= 0.0) | first_empty
                            p_base = pslot.to(tl.int64) * M + sub + t_off
                            tl.store(
                                PartM + p_base + offs_r,
                                tl.where(is_empty_p, -float("inf"), m_t).reshape(
                                    ROW_TILE
                                ),
                            )
                            tl.store(
                                PartL + p_base + offs_r,
                                tl.where(is_empty_p, 0.0, l_t).reshape(ROW_TILE),
                            )
                            tl.store(
                                PartOut
                                + (p_base + offs_r)[:, None] * 512
                                + offs_512[None, :],
                                tl.where(
                                    is_empty_p,
                                    tl.full((), 0.0, dtype=tl.float16),
                                    acc_fin_h,
                                ),
                            )
                    else:
                        wrote_part = False
                    if not wrote_part:
                        if first_empty:
                            lse_t = tl.full(
                                (ROW_TILE, 1), float("inf"), dtype=tl.float32
                            )
                        else:
                            lse_t = m_t + tl.log(
                                tl.maximum(
                                    l_t, 1.0e-30, propagate_nan=tl.PropagateNan.ALL
                                )
                            )
                        if S == 2:
                            tl.store(
                                Lse_tmp + row_base + t_off + offs_r,
                                lse_t.reshape(ROW_TILE),
                            )
                        else:
                            lse_off = b.to(tl.int64) * H + h_sub + t_off + offs_r
                            tl.store(Lse + lse_off, lse_t.reshape(ROW_TILE))
                        if first_empty:
                            out_val = tl.zeros((ROW_TILE, 512), dtype=tl.bfloat16)
                        else:
                            out_val = acc_fin_h.to(tl.float32).to(tl.bfloat16)
                        r_idx = row_base + t_off + offs_r
                        tl.store(
                            Out + r_idx[:, None] * 512 + offs_512[None, :], out_val
                        )

        if SPLIT_BALANCED:
            for b_emp in tl.range(core, BATCH, CORES, disable_licm=True):
                if tl.load(Lens + b_emp) <= 0:
                    for g_r in tl.static_range(GROUPS_PER_REQ):
                        if S == 2:
                            emp_base = (
                                b_emp.to(tl.int64) * 2 + sub_id
                            ) * H + g_r * band
                            tl.store(
                                Lse_tmp + emp_base + offs_sub,
                                tl.full((SUB_M,), float("inf"), tl.float32),
                            )
                        else:
                            emp_base = b_emp.to(tl.int64) * H + g_r * band + sub
                            tl.store(
                                Lse + emp_base + offs_sub,
                                tl.full((SUB_M,), float("inf"), tl.float32),
                            )
                        for t in tl.static_range(NUM_TILES):
                            r_idx = emp_base + t * ROW_TILE + offs_r
                            tl.store(
                                Out + r_idx[:, None] * 512 + offs_512[None, :],
                                tl.zeros((ROW_TILE, 512), dtype=tl.bfloat16),
                            )
            _vec_merge_balanced_splits(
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
                CORES,
                H,
                S,
                M,
                G_TOKENS,
                GROUPS_PER_REQ,
            )
        elif S == 2:
            al.sync_block_all("all_vector", 0)
            vid = core * 2 + sub_id
            offs_2h = tl.arange(0, 2 * H)
            for b_e in tl.range(vid, BATCH, CORES * 2, disable_licm=True):
                blk = tl.load(Lse_tmp + b_e.to(tl.int64) * (2 * H) + offs_2h).reshape(
                    2, H
                )
                tl.store(
                    Lse + b_e.to(tl.int64) * (2 * H) + offs_2h,
                    tl.trans(blk).reshape(2 * H),
                )
