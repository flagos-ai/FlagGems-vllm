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
from flaggems_vllm.runtime.backend._ascend.ops.mla_w8a8_cube import (  # noqa: F401
    DEQ_BITS_FP16,
    DEQ_INV_SCALE_FP16,
    DEQ_SCALE_FP16,
    HAS_PAGED_INT8_OPS,
    QUANT_MODE_DEQF16,
    QUANT_MODE_NO_QUANT,
    TILE_PIPE_M,
    TILE_PIPE_MTE1,
    TILE_PIPE_MTE2,
    _cube_copy_k_chunk,
    _cube_copy_kr_chunk,
    _cube_load_q_to_l1,
    _cube_pv_single,
    _cube_qk_rope_window,
    _quantize_s8_rint,
    _quantize_s8_rint_f16,
)


@triton.jit(do_not_specialize=["TASKS", "WIDTH", "BATCH"])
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
    CORES: tl.constexpr,
    SCALE: tl.constexpr,
    H: tl.constexpr,
    S: tl.constexpr,
    CAUSAL: tl.constexpr,
    M: tl.constexpr,
    BATCH,
    STRIDE: tl.constexpr,
):
    G_TOKENS: tl.constexpr = 384
    # The FP16 cast and RTNE digit contribute at most 1/32 and 1/2 rounding
    # error on [0, 127]. floor(127 / (1/32 + 1/2)) uses the full signed range.
    LOW_RADIX: tl.constexpr = 239.0
    PLANAR: tl.constexpr = M >= 64
    core = tl.program_id(0)

    # Per-core scratch layout after PV ping-pong buffers (4 * M * 512 int32s/core):
    # - Flags:   CORES * 32 int32s (16 int32s per (core, slot))
    # - Plan:    CORES * STRIDE int32s (LPT snake task schedule)
    # - Lse_tmp: BATCH * 2 * H fp32s (contiguous S=2 LSE buffer before transpose)
    Flags = PV + CORES * (4 * M * 512)
    Plan = Flags + CORES * 32
    Lse_tmp = (Plan + CORES * STRIDE).to(tl.pointer_type(tl.float32))

    GROUPS_PER_REQ: tl.constexpr = (H * S) // M
    SUB_M: tl.constexpr = M // 2
    band: tl.constexpr = M // S
    ROW_TILE: tl.constexpr = 16 if SUB_M >= 16 else 8
    NUM_TILES: tl.constexpr = SUB_M // ROW_TILE
    PV_DB4: tl.constexpr = NUM_TILES == 4
    AS_DTYPE: tl.constexpr = tl.float16 if (PV_DB4 and S == 1) else tl.float32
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

        for index in tl.range(core, TASKS, CORES, disable_licm=True):
            task = index
            if STRIDE:
                task = tl.load(Plan + core * STRIDE + index // CORES)
            b = task // (H // band)
            head = task % (H // band) * band
            n = tl.load(Lens + b)
            pages = tl.cdiv(n, 64)
            groups = tl.cdiv(n, G_TOKENS)
            if groups > 0:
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
                    0,
                    pages,
                    M,
                    PLANAR,
                    False,
                    groups > 1,
                )
                stage_sync(0, 0, False)

                for group in tl.range(0, groups, 2, disable_licm=True):
                    # Even phase (slot 0): QK on k1 (group+1), PV on k0 (group) with refill to k0 (group+2).
                    if group + 1 < groups:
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
                    need_lo_0 = 1
                    use_fast_1d_0 = (n > 1024) & ((n - group * G_TOKENS) > 64)
                    if use_fast_1d_0:
                        f0_0 = tl.load(Flags + slot_idx_0 * 16)
                        f1_0 = tl.load(Flags + slot_idx_0 * 16 + 8)
                        need_lo_0 = tl.where((f0_0 | f1_0) != 0, 1, 0)

                    refill_k_0 = group + 2 < groups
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
                    if group + 1 < groups:
                        group1 = group + 1
                        if group + 2 < groups:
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
                        need_lo_1 = 1
                        use_fast_1d_1 = (n > 1024) & ((n - group1 * G_TOKENS) > 64)
                        if use_fast_1d_1:
                            f0_1 = tl.load(Flags + slot_idx_1 * 16)
                            f1_1 = tl.load(Flags + slot_idx_1 * 16 + 8)
                            need_lo_1 = tl.where((f0_1 | f1_1) != 0, 1, 0)

                        refill_k_1 = group + 3 < groups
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
            al.sync_block_wait("vector", "cube", 6, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)

    with al.scope(core_mode="vector"):
        sub_id = al.sub_vec_id()
        if sub_id == 0:
            if STRIDE:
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
        step_buf = tle.dsa.alloc([2 * SUB_M, 1], AS_DTYPE, tle.dsa.ascend.UB)

        CR_STRIDE: tl.constexpr = 128 if PLANAR else G_TOKENS
        CH1_OFF: tl.constexpr = (M * 128) if PLANAR else 128
        CH2_OFF: tl.constexpr = (2 * M * 128) if PLANAR else 256

        for index in tl.range(core, TASKS, CORES, disable_licm=True):
            task = index
            if STRIDE:
                task = tl.load(Plan + core * STRIDE + index // CORES)
            b = task // (H // band)
            head = task % (H // band) * band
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
            groups = tl.cdiv(n, G_TOKENS)
            tab_base = b.to(tl.int64) * WIDTH

            if groups == 0:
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

                for group in tl.range(0, groups, disable_licm=True):
                    slot = group % 2
                    prev_slot = 1 - slot
                    slot_idx = (core * 2 + slot).to(tl.int64)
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
                    use_grp_fast = use_fast_1d & (n >= 3072) & (not ks_outlier)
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

                    if PV_DB4:
                        fast_full = (group > 0) & use_grp_fast & (valid >= G_TOKENS)
                        if fast_full:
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
                                c1 = tl.load(
                                    C + row_c_off + (CH1_OFF + offs_128)[None, :]
                                )
                                r1 = tl.load(
                                    R + row_c_off + (CH1_OFF + offs_128)[None, :]
                                )
                                qk0 = qs_t * ks0
                                s0 = (c0.to(tl.float32) + r0) * qk0

                                c2 = tl.load(
                                    C + row_c_off + (CH2_OFF + offs_128)[None, :]
                                )
                                r2 = tl.load(
                                    R + row_c_off + (CH2_OFF + offs_128)[None, :]
                                )
                                qk1 = qs_t * ks1
                                s1 = (c1.to(tl.float32) + r1) * qk1

                                qk2 = qs_t * ks2
                                s2 = (c2.to(tl.float32) + r2) * qk2

                                t_max = tl.maximum(
                                    tl.maximum(
                                        s0, s1, propagate_nan=tl.PropagateNan.ALL
                                    ),
                                    s2,
                                    propagate_nan=tl.PropagateNan.ALL,
                                )
                                m_local = tl.max(t_max, axis=1, keep_dims=True)
                                safe_local = tl.maximum(
                                    m_local, -1.0e30, propagate_nan=tl.PropagateNan.ALL
                                )
                                m_now = tl.maximum(
                                    m_prev_t, m_local, propagate_nan=tl.PropagateNan.ALL
                                )
                                safe_now = tl.maximum(
                                    m_now, -1.0e30, propagate_nan=tl.PropagateNan.ALL
                                )
                                alpha_t = tl.exp(m_prev_t - safe_now)
                                beta_t = tl.exp(m_local - safe_now)
                                l_prev_scaled = l_prev_t * alpha_t

                                row_p_off = (t_off + offs_r)[:, None] * CR_STRIDE
                                weight0 = tl.exp(s0 - safe_local)
                                prob_sum = weight0
                                tl.store(
                                    P + p_hi_base + row_p_off + offs_128[None, :],
                                    _quantize_s8_rint_f16(
                                        weight0.to(tl.float16) * ks_s0
                                    ),
                                )
                                weight1 = tl.exp(s1 - safe_local)
                                prob_sum = prob_sum + weight1
                                tl.store(
                                    P
                                    + p_hi_base
                                    + row_p_off
                                    + (CH1_OFF + offs_128)[None, :],
                                    _quantize_s8_rint_f16(
                                        weight1.to(tl.float16) * ks_s1
                                    ),
                                )
                                weight2 = tl.exp(s2 - safe_local)
                                prob_sum = prob_sum + weight2
                                tl.store(
                                    P
                                    + p_hi_base
                                    + row_p_off
                                    + (CH2_OFF + offs_128)[None, :],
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
                                    step_t.to(AS_DTYPE),
                                    bind_buffer=tle.dsa.subview(
                                        step_buf,
                                        [slot * SUB_M + t_off, 0],
                                        [ROW_TILE, 1],
                                        [1, 1],
                                    ),
                                )
                        else:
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
                                c1 = tl.load(
                                    C + row_c_off + (CH1_OFF + offs_128)[None, :]
                                )
                                r1 = tl.load(
                                    R + row_c_off + (CH1_OFF + offs_128)[None, :]
                                )
                                qk0 = qs_t * ks0
                                s0 = (c0.to(tl.float32) + r0) * qk0
                                c2 = tl.load(
                                    C + row_c_off + (CH2_OFF + offs_128)[None, :]
                                )
                                r2 = tl.load(
                                    R + row_c_off + (CH2_OFF + offs_128)[None, :]
                                )
                                qk1 = qs_t * ks1
                                s1 = (c1.to(tl.float32) + r1) * qk1
                                qk2 = qs_t * ks2
                                s2 = (c2.to(tl.float32) + r2) * qk2
                                if valid < G_TOKENS:
                                    # Keep window_pipeline inline; splitting or unwrapping
                                    # regresses BiShengIR UB liveness by +4% to +141%.
                                    if valid < 128:  # ops-lint: ignore[DEEP_NESTING]
                                        s0 = tl.where(
                                            offs_128[None, :] < valid,
                                            s0,
                                            -float("inf"),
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

                                t_max = tl.maximum(
                                    tl.maximum(
                                        s0, s1, propagate_nan=tl.PropagateNan.ALL
                                    ),
                                    s2,
                                    propagate_nan=tl.PropagateNan.ALL,
                                )
                                m_local = tl.max(t_max, axis=1, keep_dims=True)
                                safe_local = tl.maximum(
                                    m_local, -1.0e30, propagate_nan=tl.PropagateNan.ALL
                                )
                                if group == 0:
                                    m_now = m_local
                                    alpha_t = tl.zeros((ROW_TILE, 1), dtype=tl.float32)
                                    beta_t = tl.full(
                                        (ROW_TILE, 1), 1.0, dtype=tl.float32
                                    )
                                    l_prev_scaled = tl.zeros(
                                        (ROW_TILE, 1), dtype=tl.float32
                                    )
                                    use_fast_no_lo = tl.full((), False, dtype=tl.int1)
                                else:
                                    m_now = tl.maximum(
                                        m_prev_t,
                                        m_local,
                                        propagate_nan=tl.PropagateNan.ALL,
                                    )
                                    safe_now = tl.maximum(
                                        m_now,
                                        -1.0e30,
                                        propagate_nan=tl.PropagateNan.ALL,
                                    )
                                    alpha_t = tl.exp(m_prev_t - safe_now)
                                    beta_t = tl.exp(m_local - safe_now)
                                    l_prev_scaled = l_prev_t * alpha_t
                                    use_fast_no_lo = use_grp_fast

                                row_p_off = (t_off + offs_r)[:, None] * CR_STRIDE
                                if use_fast_no_lo:
                                    weight0 = tl.exp(s0 - safe_local)
                                    prob_sum = weight0
                                    tl.store(
                                        P + p_hi_base + row_p_off + offs_128[None, :],
                                        _quantize_s8_rint_f16(
                                            weight0.to(tl.float16) * ks_s0
                                        ),
                                    )
                                    weight1 = tl.exp(s1 - safe_local)
                                    prob_sum = prob_sum + weight1
                                    tl.store(
                                        P
                                        + p_hi_base
                                        + row_p_off
                                        + (CH1_OFF + offs_128)[None, :],
                                        _quantize_s8_rint_f16(
                                            weight1.to(tl.float16) * ks_s1
                                        ),
                                    )
                                    weight2 = tl.exp(s2 - safe_local)
                                    prob_sum = prob_sum + weight2
                                    tl.store(
                                        P
                                        + p_hi_base
                                        + row_p_off
                                        + (CH2_OFF + offs_128)[None, :],
                                        _quantize_s8_rint_f16(
                                            weight2.to(tl.float16) * ks_s2
                                        ),
                                    )

                                    local_sum = tl.sum(prob_sum, axis=1, keep_dims=True)
                                    l_now = l_prev_scaled + local_sum * beta_t
                                    inv_l_now = 1.0 / tl.maximum(
                                        l_now,
                                        1.0e-30,
                                        propagate_nan=tl.PropagateNan.ALL,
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
                                    if group == 0:
                                        l_now = local_sum
                                    else:
                                        l_now = l_prev_scaled + local_sum * beta_t

                                    tile_need_lo = (
                                        (not use_fast_1d)
                                        | ks_outlier
                                        | ((valid > 4) & (tl.min(l_now) < 2.0))
                                    )
                                    tile_lo_i32 = tl.where(tile_need_lo, 1, 0).to(
                                        tl.int32
                                    )
                                    sub_lo_mask = sub_lo_mask | (tile_lo_i32 << t)

                                    high_t = tl.max(
                                        tl.maximum(
                                            tl.maximum(
                                                rk0,
                                                rk1,
                                                propagate_nan=tl.PropagateNan.ALL,
                                            ),
                                            rk2,
                                            propagate_nan=tl.PropagateNan.ALL,
                                        ),
                                        axis=1,
                                        keep_dims=True,
                                    )
                                    inv_step = 127.0 / tl.maximum(
                                        high_t,
                                        1.0e-30,
                                        propagate_nan=tl.PropagateNan.ALL,
                                    )
                                    inv_l_now = 1.0 / tl.maximum(
                                        l_now,
                                        1.0e-30,
                                        propagate_nan=tl.PropagateNan.ALL,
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
                                        P + p_hi_base + row_p_off + offs_128[None, :],
                                        q_hi0,
                                    )
                                    if tile_need_lo:
                                        tl.store(
                                            P
                                            + p_lo_base
                                            + row_p_off
                                            + offs_128[None, :],
                                            _quantize_s8_rint(
                                                (q_f0 - q_hi0.to(tl.float32))
                                                * LOW_RADIX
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
                                                (q_f1 - q_hi1.to(tl.float32))
                                                * LOW_RADIX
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
                                                (q_f2 - q_hi2.to(tl.float32))
                                                * LOW_RADIX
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
                                    step_t.to(AS_DTYPE),
                                    bind_buffer=tle.dsa.subview(
                                        step_buf,
                                        [slot * SUB_M + t_off, 0],
                                        [ROW_TILE, 1],
                                        [1, 1],
                                    ),
                                )
                    else:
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
                            if group == 0:
                                m_now = m_local
                                alpha_t = tl.zeros((ROW_TILE, 1), dtype=tl.float32)
                                beta_t = tl.full((ROW_TILE, 1), 1.0, dtype=tl.float32)
                                l_prev_scaled = tl.zeros(
                                    (ROW_TILE, 1), dtype=tl.float32
                                )
                                use_fast_no_lo = tl.full((), False, dtype=tl.int1)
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
                                use_fast_no_lo = use_grp_fast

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
                                if group == 0:
                                    l_now = local_sum
                                else:
                                    l_now = l_prev_scaled + local_sum * beta_t

                                tile_need_lo = (
                                    (not use_fast_1d)
                                    | ks_outlier
                                    | ((valid > 4) & (tl.min(l_now) < 2.0))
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
                                step_t.to(AS_DTYPE),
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
                            Flags + slot_idx * 16 + sub_id * 8 + offs_8,
                            tl.zeros((8,), dtype=tl.int32) + sub_need_lo,
                        )

                    stage_sync(slot, 1, False)

                    # Accumulate prior window (group - 1, on prev_slot) while Cube computes PV(group).
                    if group > 0:
                        stage_sync(prev_slot, 2, True)
                        prior_idx = (core * 2 + prev_slot).to(tl.int64)
                        pv_hi_base = prior_idx * (2 * M * 512) + sub * 512
                        pv_lo_base = pv_hi_base + M * 512
                        if PV_DB4:
                            if (group > 1) & (prev_lo_mask == 0):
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
                                ).to(tl.float16)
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
                                ).to(tl.float16)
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
                                ).to(tl.float16)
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
                                ).to(tl.float16)
                                sv3 = tle.dsa.subview(
                                    acc_buf, [3 * ROW_TILE, 0], [ROW_TILE, 512], [1, 1]
                                )
                                tle.dsa.to_buffer(
                                    tle.dsa.to_tensor(sv3, writable=False) * al3
                                    + pv3 * st3,
                                    bind_buffer=sv3,
                                )
                            else:
                                for t in range(NUM_TILES):
                                    t_off = t * ROW_TILE
                                    prior_lo = (prev_lo_mask >> t) & 1
                                    step_h = tle.dsa.to_tensor(
                                        tle.dsa.subview(
                                            step_buf,
                                            [prev_slot * SUB_M + t_off, 0],
                                            [ROW_TILE, 1],
                                            [1, 1],
                                        ),
                                        writable=False,
                                    ).to(tl.float16)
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
                                        ) + tl.load(
                                            PV_h + pv_lo_base + pv_off
                                        ) * tl.full(
                                            (), 1.0 / LOW_RADIX, dtype=tl.float16
                                        )
                                    else:
                                        upd_h = tl.load(PV_h + pv_hi_base + pv_off)
                                    if group == 1:
                                        acc_new_h = upd_h * step_h
                                    else:
                                        acc_prev_h = tle.dsa.to_tensor(
                                            acc_sv, writable=False
                                        )
                                        acc_new_h = (
                                            acc_prev_h * acc_scale_h + upd_h * step_h
                                        )
                                    tle.dsa.to_buffer(acc_new_h, bind_buffer=acc_sv)
                        else:
                            for t in range(NUM_TILES):
                                t_off = t * ROW_TILE
                                prior_lo = (prev_lo_mask >> t) & 1
                                step_h = tle.dsa.to_tensor(
                                    tle.dsa.subview(
                                        step_buf,
                                        [prev_slot * SUB_M + t_off, 0],
                                        [ROW_TILE, 1],
                                        [1, 1],
                                    ),
                                    writable=False,
                                ).to(tl.float16)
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
                                if group == 1:
                                    acc_new_h = upd_h * step_h
                                else:
                                    acc_prev_h = tle.dsa.to_tensor(
                                        acc_sv, writable=False
                                    )
                                    acc_new_h = (
                                        acc_prev_h * acc_scale_h + upd_h * step_h
                                    )
                                tle.dsa.to_buffer(acc_new_h, bind_buffer=acc_sv)

                    prev_lo_mask = sub_lo_mask

                # Final window accumulation & writeback.
                last = (groups - 1) % 2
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
                    step_h = tle.dsa.to_tensor(
                        tle.dsa.subview(
                            step_buf, [last * SUB_M + t_off, 0], [ROW_TILE, 1], [1, 1]
                        ),
                        writable=False,
                    ).to(tl.float16)
                    if first_empty:
                        lse_t = tl.full((ROW_TILE, 1), float("inf"), dtype=tl.float32)
                    else:
                        lse_t = m_t + tl.log(
                            tl.maximum(l_t, 1.0e-30, propagate_nan=tl.PropagateNan.ALL)
                        )
                    if S == 2:
                        tl.store(
                            Lse_tmp + row_base + t_off + offs_r,
                            lse_t.reshape(ROW_TILE),
                        )
                    else:
                        lse_off = b.to(tl.int64) * H + h_sub + t_off + offs_r
                        tl.store(Lse + lse_off, lse_t.reshape(ROW_TILE))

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
                    if groups == 1:
                        acc_fin_h = upd_h * step_h
                    else:
                        acc_prev_h = tle.dsa.to_tensor(acc_sv, writable=False)
                        acc_fin_h = acc_prev_h * acc_scale_h + upd_h * step_h
                    if first_empty:
                        out_val = tl.zeros((ROW_TILE, 512), dtype=tl.bfloat16)
                    else:
                        out_val = acc_fin_h.to(tl.float32).to(tl.bfloat16)
                    r_idx = row_base + t_off + offs_r
                    tl.store(
                        Out + r_idx[:, None] * 512 + offs_512[None, :],
                        out_val,
                    )
            al.sync_block_set("vector", "cube", 6, PIPE.PIPE_MTE3, PIPE.PIPE_MTE2)

        if S == 2:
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
