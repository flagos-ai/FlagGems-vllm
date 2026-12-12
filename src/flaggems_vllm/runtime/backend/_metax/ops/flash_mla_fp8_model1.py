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


"""MODEL1 sparse FP8 decode kernels for MetaX C550 using FlagTree#1834 CommonIR TLE."""

import triton
import triton.language as tl

try:
    import triton.experimental.tle.language as tle
except ImportError:  # pragma: no cover - non-FlagTree Triton builds
    tle = None

from flaggems_vllm.ops.flash_mla_with_kvcache_common import (
    LN2,
    sink_factor,
    uniform_part_range,
)
from flaggems_vllm.runtime.backend._metax.ops._flash_mla_fp8_common import _dq_pow2_u32
from flaggems_vllm.utils import libentry


@triton.jit
def _m1_kv_loop(
    KV_page_u8,
    Indices,
    b,
    idx_stride_b,
    page_stride_bytes,
    page_shift: tl.constexpr,
    page_size,
    cap_i32,
    t_start,
    t_end,
    limit,
    scale_log2,
    qt0,
    qt1,
    qrt,
    qt2_sm,
    qt3_sm,
    k_sm0,
    k_sm1,
    k_sm2,
    k3_sm,
    r_sm,
    p_sm,
    m_i,
    l_i,
    acc0,
    acc1,
    acc2,
    acc3,
    acc_r,
    BLOCK_N: tl.constexpr,
    QK_MMA: tl.constexpr,
    PV_MMA: tl.constexpr,
    USE_ASM_DQ: tl.constexpr = True,
):
    QK_A: tl.constexpr = tle.gpu.metax.DotOperandEncoding(0, QK_MMA)
    QK_B: tl.constexpr = tle.gpu.metax.DotOperandEncoding(1, QK_MMA)
    PV_A: tl.constexpr = tle.gpu.metax.DotOperandEncoding(0, PV_MMA)
    PV_B: tl.constexpr = tle.gpu.metax.DotOperandEncoding(1, PV_MMA)
    d32 = tl.arange(0, 32)
    d16 = tl.arange(0, 16)
    d64 = tl.arange(0, 64)
    t_offs = tl.arange(0, BLOCK_N)
    if t_start < t_end:
        scale_base = page_size * 576
        idx0 = t_start * BLOCK_N + t_offs
        in_b = idx0 < limit
        ids = tl.load(
            Indices + b.to(tl.int64) * idx_stride_b + idx0,
            mask=in_b,
            other=-1,
        )
        valid = in_b & (ids >= 0) & (ids < cap_i32)
        safe_id = tl.where(valid, ids, 0).to(tl.int64)
        page = safe_id >> page_shift
        slot = safe_id - (page << page_shift)
        page_ptr = KV_page_u8 + page * page_stride_bytes
        tok_ptr = page_ptr + slot * 576
        sc_ptr = page_ptr + scale_base + slot * 8
        sc_lo = tl.load(sc_ptr.to(tl.pointer_type(tl.uint32)), mask=valid, other=0)
        sc_hi = tl.load(
            (sc_ptr + 4).to(tl.pointer_type(tl.uint32)), mask=valid, other=0
        )
        u0 = tl.load(
            (tok_ptr[:, None] + 0).to(tl.pointer_type(tl.uint32)) + d32[None, :],
            mask=valid[:, None],
            other=0,
        )
        u1 = tl.load(
            (tok_ptr[:, None] + 128).to(tl.pointer_type(tl.uint32)) + d32[None, :],
            mask=valid[:, None],
            other=0,
        )
        for tile in range(t_start, t_end):
            u2 = tl.load(
                (tok_ptr[:, None] + 256).to(tl.pointer_type(tl.uint32)) + d32[None, :],
                mask=valid[:, None],
                other=0,
            )
            u3 = tl.load(
                (tok_ptr[:, None] + 384).to(tl.pointer_type(tl.uint32)) + d16[None, :],
                mask=valid[:, None],
                other=0,
            )
            r_raw = tl.load(
                (tok_ptr[:, None] + 448).to(tl.pointer_type(tl.bfloat16))
                + d64[None, :],
                mask=valid[:, None],
                other=0.0,
            )
            e0 = sc_lo & 0xFF
            e1 = (sc_lo >> 8) & 0xFF
            e2 = (sc_lo >> 16) & 0xFF
            e3 = (sc_lo >> 24) & 0xFF
            e4 = sc_hi & 0xFF
            e5 = (sc_hi >> 8) & 0xFF
            e6 = (sc_hi >> 16) & 0xFF
            e01 = tl.where(d32[None, :] < 16, e0[:, None], e1[:, None])
            e23 = tl.where(d32[None, :] < 16, e2[:, None], e3[:, None])
            e45 = tl.where(d32[None, :] < 16, e4[:, None], e5[:, None])
            k_sm0.store(_dq_pow2_u32(u0, e01, USE_ASM_DQ))
            k_sm1.store(_dq_pow2_u32(u1, e23, USE_ASM_DQ))
            tle.gpu.metax.barrier()
            qk = tle.gpu.set_layout(
                tl.dot(
                    tle.gpu.set_layout(k_sm0.load(), QK_A),
                    qt0,
                    tl.zeros((BLOCK_N, 64), tl.float32),
                ),
                QK_MMA,
            )
            qk = tle.gpu.set_layout(
                tl.dot(tle.gpu.set_layout(k_sm1.load(), QK_A), qt1, qk), QK_MMA
            )
            k_sm2.store(_dq_pow2_u32(u2, e45, USE_ASM_DQ))
            k3_sm.store(_dq_pow2_u32(u3, e6[:, None], USE_ASM_DQ))
            r_sm.store(r_raw)
            tle.gpu.metax.barrier()
            qk = tle.gpu.set_layout(
                tl.dot(
                    tle.gpu.set_layout(k_sm2.load(), QK_A),
                    tle.gpu.set_layout(tl.trans(qt2_sm.load()), QK_B),
                    qk,
                ),
                QK_MMA,
            )
            qk = tle.gpu.set_layout(
                tl.dot(
                    tle.gpu.set_layout(k3_sm.load(), QK_A),
                    tle.gpu.set_layout(tl.trans(qt3_sm.load()), QK_B),
                    qk,
                ),
                QK_MMA,
            )
            qk = tle.gpu.set_layout(
                tl.dot(tle.gpu.set_layout(r_sm.load(), QK_A), qrt, qk), QK_MMA
            )
            scores = tl.where(valid[:, None], qk * scale_log2, -1.0e30)
            m_ij = tl.max(scores, axis=0)
            m_new = tl.maximum(m_i, m_ij)
            alpha = tl.exp2(m_i - m_new)
            p = tl.exp2(scores - tl.where(m_new > -1.0e29, m_new, 0.0)[None, :])
            l_i = l_i * alpha + tl.sum(p, axis=0)
            m_i = m_new
            p_sm.store(p.to(tl.bfloat16))
            tle.gpu.metax.barrier()
            has_n = tile + 1 < t_end
            n_idx = tl.where(has_n, (tile + 1) * BLOCK_N + t_offs, 0)
            n_in = has_n & (n_idx < limit)
            ids = tl.load(
                Indices + b.to(tl.int64) * idx_stride_b + n_idx,
                mask=n_in,
                other=-1,
            )
            valid = n_in & (ids >= 0) & (ids < cap_i32)
            safe_id = tl.where(valid, ids, 0).to(tl.int64)
            page = safe_id >> page_shift
            slot = safe_id - (page << page_shift)
            page_ptr = KV_page_u8 + page * page_stride_bytes
            tok_ptr = page_ptr + slot * 576
            sc_ptr = page_ptr + scale_base + slot * 8
            sc_lo = tl.load(sc_ptr.to(tl.pointer_type(tl.uint32)), mask=valid, other=0)
            sc_hi = tl.load(
                (sc_ptr + 4).to(tl.pointer_type(tl.uint32)), mask=valid, other=0
            )
            u0 = tl.load(
                (tok_ptr[:, None] + 0).to(tl.pointer_type(tl.uint32)) + d32[None, :],
                mask=valid[:, None],
                other=0,
            )
            u1 = tl.load(
                (tok_ptr[:, None] + 128).to(tl.pointer_type(tl.uint32)) + d32[None, :],
                mask=valid[:, None],
                other=0,
            )
            p_op = tle.gpu.set_layout(p_sm.load(), PV_B)
            a_pv = tle.gpu.set_layout(alpha[None, :], PV_MMA)
            acc0 = tle.gpu.set_layout(
                tl.dot(
                    tle.gpu.set_layout(tl.trans(k_sm0.load()), PV_A),
                    p_op,
                    acc0 * a_pv,
                ),
                PV_MMA,
            )
            acc1 = tle.gpu.set_layout(
                tl.dot(
                    tle.gpu.set_layout(tl.trans(k_sm1.load()), PV_A),
                    p_op,
                    acc1 * a_pv,
                ),
                PV_MMA,
            )
            acc2 = tle.gpu.set_layout(
                tl.dot(
                    tle.gpu.set_layout(tl.trans(k_sm2.load()), PV_A),
                    p_op,
                    acc2 * a_pv,
                ),
                PV_MMA,
            )
            acc3 = tle.gpu.set_layout(
                tl.dot(
                    tle.gpu.set_layout(tl.trans(k3_sm.load()), PV_A),
                    p_op,
                    acc3 * a_pv,
                ),
                PV_MMA,
            )
            acc_r = tle.gpu.set_layout(
                tl.dot(
                    tle.gpu.set_layout(tl.trans(r_sm.load()), PV_A),
                    p_op,
                    acc_r * a_pv,
                ),
                PV_MMA,
            )
            tle.gpu.metax.barrier_shared()
    return m_i, l_i, acc0, acc1, acc2, acc3, acc_r


@libentry()
@triton.jit
def model1_qt2sm_tle_kernel(
    Q,
    KV_page_u8,
    Indices,
    TopkLength,
    ExtraKV_u8,
    ExtraIndices,
    ExtraTopkLength,
    Partial,
    PartialLse,
    Out,
    Lse,
    Sink,
    q_stride_b,
    q_stride_h,
    idx_stride_b,
    extra_idx_stride_b,
    out_stride_b,
    out_stride_h,
    lse_stride_b,
    lse_stride_h,
    page_stride_bytes,
    extra_page_stride_bytes,
    page_shift: tl.constexpr,
    extra_page_shift: tl.constexpr,
    page_size,
    extra_page_size,
    topk,
    extra_topk,
    scale_log2,
    main_cap_i32,
    extra_cap_i32,
    SP: tl.constexpr,
    DIRECT_OUT: tl.constexpr,
    HAS_EXTRA: tl.constexpr,
    HAS_SINK: tl.constexpr,
    BLOCK_N: tl.constexpr,
    QK_MMA: tl.constexpr,
    PV_MMA: tl.constexpr,
    K_SH: tl.constexpr,
    P_SH: tl.constexpr,
    QT_COPY_128: tl.constexpr,
    QT_COPY_64: tl.constexpr,
    USE_ASM_DQ: tl.constexpr = True,
):
    b = tl.program_id(0)
    sp = tl.program_id(1)
    limit = tl.minimum(tl.load(TopkLength + b), topk)
    main_tiles = (limit + BLOCK_N - 1) // BLOCK_N
    t_per = (main_tiles + SP - 1) // SP
    t_start = sp * t_per
    t_end = tl.minimum(t_start + t_per, main_tiles)
    QK_B: tl.constexpr = tle.gpu.metax.DotOperandEncoding(1, QK_MMA)
    PV_MMA_E: tl.constexpr = PV_MMA
    h_offs = tl.arange(0, 64)
    d128 = tl.arange(0, 128)
    d64 = tl.arange(0, 64)
    k_sm0 = tle.gpu.alloc((BLOCK_N, 128), tl.bfloat16, layout=K_SH)
    k_sm1 = tle.gpu.alloc((BLOCK_N, 128), tl.bfloat16, layout=K_SH)
    k_sm2 = tle.gpu.alloc((BLOCK_N, 128), tl.bfloat16, layout=K_SH)
    k3_sm = tle.gpu.alloc((BLOCK_N, 64), tl.bfloat16, layout=K_SH)
    r_sm = tle.gpu.alloc((BLOCK_N, 64), tl.bfloat16, layout=K_SH)
    p_sm = tle.gpu.alloc((BLOCK_N, 64), tl.bfloat16, layout=P_SH)
    qt2_sm = tle.gpu.alloc((64, 128), tl.bfloat16, layout=K_SH)
    qt3_sm = tle.gpu.alloc((64, 64), tl.bfloat16, layout=K_SH)
    q_row = Q + b.to(tl.int64) * q_stride_b + h_offs[None, :] * q_stride_h
    q_row_n = Q + b.to(tl.int64) * q_stride_b + h_offs[:, None] * q_stride_h
    qt0 = tle.gpu.set_layout(
        tl.load(tle.gpu.set_layout(q_row + 0 + d128[:, None], QT_COPY_128)), QK_B
    )
    qt1 = tle.gpu.set_layout(
        tl.load(tle.gpu.set_layout(q_row + 128 + d128[:, None], QT_COPY_128)), QK_B
    )
    qt2_sm.store(tl.load(q_row_n + 256 + d128[None, :]))
    qt3_sm.store(tl.load(q_row_n + 384 + d64[None, :]))
    qrt = tle.gpu.set_layout(
        tl.load(tle.gpu.set_layout(q_row + 448 + d64[:, None], QT_COPY_64)), QK_B
    )
    m_i = tl.full((64,), -1.0e30, tl.float32)
    l_i = tl.zeros((64,), tl.float32)
    acc0 = tle.gpu.set_layout(tl.zeros((128, 64), tl.float32), PV_MMA_E)
    acc1 = tle.gpu.set_layout(tl.zeros((128, 64), tl.float32), PV_MMA_E)
    acc2 = tle.gpu.set_layout(tl.zeros((128, 64), tl.float32), PV_MMA_E)
    acc3 = tle.gpu.set_layout(tl.zeros((64, 64), tl.float32), PV_MMA_E)
    acc_r = tle.gpu.set_layout(tl.zeros((64, 64), tl.float32), PV_MMA_E)
    m_i, l_i, acc0, acc1, acc2, acc3, acc_r = _m1_kv_loop(
        KV_page_u8,
        Indices,
        b,
        idx_stride_b,
        page_stride_bytes,
        page_shift,
        page_size,
        main_cap_i32,
        t_start,
        t_end,
        limit,
        scale_log2,
        qt0,
        qt1,
        qrt,
        qt2_sm,
        qt3_sm,
        k_sm0,
        k_sm1,
        k_sm2,
        k3_sm,
        r_sm,
        p_sm,
        m_i,
        l_i,
        acc0,
        acc1,
        acc2,
        acc3,
        acc_r,
        BLOCK_N,
        QK_MMA,
        PV_MMA,
        USE_ASM_DQ,
    )
    if HAS_EXTRA:
        ex_limit = tl.minimum(tl.load(ExtraTopkLength + b), extra_topk)
        ex_tiles = (ex_limit + BLOCK_N - 1) // BLOCK_N
        ex_per = (ex_tiles + SP - 1) // SP
        ex_start = sp * ex_per
        ex_end = tl.minimum(ex_start + ex_per, ex_tiles)
        m_i, l_i, acc0, acc1, acc2, acc3, acc_r = _m1_kv_loop(
            ExtraKV_u8,
            ExtraIndices,
            b,
            extra_idx_stride_b,
            extra_page_stride_bytes,
            extra_page_shift,
            extra_page_size,
            extra_cap_i32,
            ex_start,
            ex_end,
            ex_limit,
            scale_log2,
            qt0,
            qt1,
            qrt,
            qt2_sm,
            qt3_sm,
            k_sm0,
            k_sm1,
            k_sm2,
            k3_sm,
            r_sm,
            p_sm,
            m_i,
            l_i,
            acc0,
            acc1,
            acc2,
            acc3,
            acc_r,
            BLOCK_N,
            QK_MMA,
            PV_MMA,
            USE_ASM_DQ,
        )
    nonempty = (l_i > 0.0) & (m_i > -1.0e29)
    safe_l = tl.where(nonempty, l_i, 1.0)
    factor = tl.where(nonempty, 1.0 / safe_l, 0.0)
    lse_val = tl.where(nonempty, m_i + tl.log2(safe_l), -float("inf"))
    if DIRECT_OUT:
        natural = tl.where(nonempty, lse_val * LN2, float("inf"))
        if HAS_SINK:
            factor *= sink_factor(Sink, h_offs, natural)
        out_base = Out + b.to(tl.int64) * out_stride_b + h_offs[None, :] * out_stride_h
        tl.store(out_base + 0 + d128[:, None], (acc0 * factor[None, :]).to(tl.bfloat16))
        tl.store(
            out_base + 128 + d128[:, None], (acc1 * factor[None, :]).to(tl.bfloat16)
        )
        tl.store(
            out_base + 256 + d128[:, None], (acc2 * factor[None, :]).to(tl.bfloat16)
        )
        tl.store(
            out_base + 384 + d64[:, None], (acc3 * factor[None, :]).to(tl.bfloat16)
        )
        tl.store(
            out_base + 448 + d64[:, None], (acc_r * factor[None, :]).to(tl.bfloat16)
        )
        tl.store(Lse + b.to(tl.int64) * lse_stride_b + h_offs * lse_stride_h, natural)
    else:
        pslot = (b.to(tl.int64) * SP + sp) * 64 + h_offs[None, :]
        tl.store(
            Partial + pslot * 512 + 0 + d128[:, None],
            (acc0 * factor[None, :]).to(tl.bfloat16),
        )
        tl.store(
            Partial + pslot * 512 + 128 + d128[:, None],
            (acc1 * factor[None, :]).to(tl.bfloat16),
        )
        tl.store(
            Partial + pslot * 512 + 256 + d128[:, None],
            (acc2 * factor[None, :]).to(tl.bfloat16),
        )
        tl.store(
            Partial + pslot * 512 + 384 + d64[:, None],
            (acc3 * factor[None, :]).to(tl.bfloat16),
        )
        tl.store(
            Partial + pslot * 512 + 448 + d64[:, None],
            (acc_r * factor[None, :]).to(tl.bfloat16),
        )
        tl.store(PartialLse + (b.to(tl.int64) * SP + sp) * 64 + h_offs, lse_val)


@triton.jit
def m1_prefix_kernel(
    TopkLength,
    ExtraTopkLength,
    PrefixTiles,
    batch,
    topk,
    extra_topk,
    HAS_EXTRA: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    acc = 0
    tl.store(PrefixTiles, 0)
    for b in range(batch):
        lim = tl.minimum(tl.load(TopkLength + b), topk)
        tiles = (lim + BLOCK_N - 1) // BLOCK_N
        if HAS_EXTRA:
            ex_lim = tl.minimum(tl.load(ExtraTopkLength + b), extra_topk)
            tiles += (ex_lim + BLOCK_N - 1) // BLOCK_N
        acc += tiles
        tl.store(PrefixTiles + b + 1, acc)


@triton.jit
def _m1_uni_req(
    Q,
    KV_page_u8,
    Indices,
    TopkLength,
    ExtraKV_u8,
    ExtraIndices,
    ExtraTopkLength,
    Partial,
    PartialLse,
    r,
    t_start,
    t_end,
    slot,
    q_stride_b,
    q_stride_h,
    idx_stride_b,
    extra_idx_stride_b,
    page_stride_bytes,
    extra_page_stride_bytes,
    page_shift: tl.constexpr,
    extra_page_shift: tl.constexpr,
    page_size,
    extra_page_size,
    topk,
    extra_topk,
    scale_log2,
    main_cap_i32,
    extra_cap_i32,
    k_sm0,
    k_sm1,
    k_sm2,
    k3_sm,
    r_sm,
    p_sm,
    qt2_sm,
    qt3_sm,
    HAS_EXTRA: tl.constexpr,
    BLOCK_N: tl.constexpr,
    QK_MMA: tl.constexpr,
    PV_MMA: tl.constexpr,
    QT_COPY_128: tl.constexpr,
    QT_COPY_64: tl.constexpr,
    USE_ASM_DQ: tl.constexpr = True,
):
    QK_B: tl.constexpr = tle.gpu.metax.DotOperandEncoding(1, QK_MMA)
    PV_MMA_E: tl.constexpr = PV_MMA
    h_offs = tl.arange(0, 64)
    d128 = tl.arange(0, 128)
    d64 = tl.arange(0, 64)
    q_row = Q + r.to(tl.int64) * q_stride_b + h_offs[None, :] * q_stride_h
    q_row_n = Q + r.to(tl.int64) * q_stride_b + h_offs[:, None] * q_stride_h
    qt0 = tle.gpu.set_layout(
        tl.load(tle.gpu.set_layout(q_row + 0 + d128[:, None], QT_COPY_128)), QK_B
    )
    qt1 = tle.gpu.set_layout(
        tl.load(tle.gpu.set_layout(q_row + 128 + d128[:, None], QT_COPY_128)), QK_B
    )
    qt2_sm.store(tl.load(q_row_n + 256 + d128[None, :]))
    qt3_sm.store(tl.load(q_row_n + 384 + d64[None, :]))
    qrt = tle.gpu.set_layout(
        tl.load(tle.gpu.set_layout(q_row + 448 + d64[:, None], QT_COPY_64)), QK_B
    )
    m_i = tl.full((64,), -1.0e30, tl.float32)
    l_i = tl.zeros((64,), tl.float32)
    acc0 = tle.gpu.set_layout(tl.zeros((128, 64), tl.float32), PV_MMA_E)
    acc1 = tle.gpu.set_layout(tl.zeros((128, 64), tl.float32), PV_MMA_E)
    acc2 = tle.gpu.set_layout(tl.zeros((128, 64), tl.float32), PV_MMA_E)
    acc3 = tle.gpu.set_layout(tl.zeros((64, 64), tl.float32), PV_MMA_E)
    acc_r = tle.gpu.set_layout(tl.zeros((64, 64), tl.float32), PV_MMA_E)
    limit = tl.minimum(tl.load(TopkLength + r), topk)
    m_tiles = (limit + BLOCK_N - 1) // BLOCK_N
    m_e = tl.minimum(t_end, m_tiles)
    m_i, l_i, acc0, acc1, acc2, acc3, acc_r = _m1_kv_loop(
        KV_page_u8,
        Indices,
        r,
        idx_stride_b,
        page_stride_bytes,
        page_shift,
        page_size,
        main_cap_i32,
        t_start,
        m_e,
        limit,
        scale_log2,
        qt0,
        qt1,
        qrt,
        qt2_sm,
        qt3_sm,
        k_sm0,
        k_sm1,
        k_sm2,
        k3_sm,
        r_sm,
        p_sm,
        m_i,
        l_i,
        acc0,
        acc1,
        acc2,
        acc3,
        acc_r,
        BLOCK_N,
        QK_MMA,
        PV_MMA,
        USE_ASM_DQ,
    )
    if HAS_EXTRA:
        ex_limit = tl.minimum(tl.load(ExtraTopkLength + r), extra_topk)
        ex_s = tl.maximum(0, t_start - m_tiles)
        ex_e = t_end - m_tiles
        m_i, l_i, acc0, acc1, acc2, acc3, acc_r = _m1_kv_loop(
            ExtraKV_u8,
            ExtraIndices,
            r,
            extra_idx_stride_b,
            extra_page_stride_bytes,
            extra_page_shift,
            extra_page_size,
            extra_cap_i32,
            ex_s,
            ex_e,
            ex_limit,
            scale_log2,
            qt0,
            qt1,
            qrt,
            qt2_sm,
            qt3_sm,
            k_sm0,
            k_sm1,
            k_sm2,
            k3_sm,
            r_sm,
            p_sm,
            m_i,
            l_i,
            acc0,
            acc1,
            acc2,
            acc3,
            acc_r,
            BLOCK_N,
            QK_MMA,
            PV_MMA,
            USE_ASM_DQ,
        )
    nonempty = (l_i > 0.0) & (m_i > -1.0e29)
    safe_l = tl.where(nonempty, l_i, 1.0)
    factor = tl.where(nonempty, 1.0 / safe_l, 0.0)
    lse_val = tl.where(nonempty, m_i + tl.log2(safe_l), -float("inf"))
    pslot = slot.to(tl.int64) * 64 + h_offs[None, :]
    tl.store(
        Partial + pslot * 512 + 0 + d128[:, None],
        (acc0 * factor[None, :]).to(tl.bfloat16),
    )
    tl.store(
        Partial + pslot * 512 + 128 + d128[:, None],
        (acc1 * factor[None, :]).to(tl.bfloat16),
    )
    tl.store(
        Partial + pslot * 512 + 256 + d128[:, None],
        (acc2 * factor[None, :]).to(tl.bfloat16),
    )
    tl.store(
        Partial + pslot * 512 + 384 + d64[:, None],
        (acc3 * factor[None, :]).to(tl.bfloat16),
    )
    tl.store(
        Partial + pslot * 512 + 448 + d64[:, None],
        (acc_r * factor[None, :]).to(tl.bfloat16),
    )
    tl.store(PartialLse + slot.to(tl.int64) * 64 + h_offs, lse_val)


@libentry()
@triton.jit
def model1_uni_tle_kernel(
    Q,
    KV_page_u8,
    Indices,
    TopkLength,
    ExtraKV_u8,
    ExtraIndices,
    ExtraTopkLength,
    PrefixTiles,
    Partial,
    PartialLse,
    q_stride_b,
    q_stride_h,
    idx_stride_b,
    extra_idx_stride_b,
    page_stride_bytes,
    extra_page_stride_bytes,
    page_shift: tl.constexpr,
    extra_page_shift: tl.constexpr,
    page_size,
    extra_page_size,
    batch,
    topk,
    extra_topk,
    scale_log2,
    main_cap_i32,
    extra_cap_i32,
    PARTS: tl.constexpr,
    HAS_EXTRA: tl.constexpr,
    BLOCK_N: tl.constexpr,
    QK_MMA: tl.constexpr,
    PV_MMA: tl.constexpr,
    K_SH: tl.constexpr,
    P_SH: tl.constexpr,
    QT_COPY_128: tl.constexpr,
    QT_COPY_64: tl.constexpr,
    USE_ASM_DQ: tl.constexpr = True,
):
    part = tl.program_id(0)
    total = tl.load(PrefixTiles + batch)
    begin_g, end_g = uniform_part_range(part, total, PARTS)
    if begin_g >= end_g:
        return
    k_sm0 = tle.gpu.alloc((BLOCK_N, 128), tl.bfloat16, layout=K_SH)
    k_sm1 = tle.gpu.alloc((BLOCK_N, 128), tl.bfloat16, layout=K_SH)
    k_sm2 = tle.gpu.alloc((BLOCK_N, 128), tl.bfloat16, layout=K_SH)
    k3_sm = tle.gpu.alloc((BLOCK_N, 64), tl.bfloat16, layout=K_SH)
    r_sm = tle.gpu.alloc((BLOCK_N, 64), tl.bfloat16, layout=K_SH)
    p_sm = tle.gpu.alloc((BLOCK_N, 64), tl.bfloat16, layout=P_SH)
    qt2_sm = tle.gpu.alloc((64, 128), tl.bfloat16, layout=K_SH)
    qt3_sm = tle.gpu.alloc((64, 64), tl.bfloat16, layout=K_SH)
    lo = 0
    hi = batch
    while lo + 1 < hi:
        mid = (lo + hi) >> 1
        if tl.load(PrefixTiles + mid) <= begin_g:
            lo = mid
        else:
            hi = mid
    r = lo
    cur_start = tl.load(PrefixTiles + r)
    while cur_start < end_g:
        cur_end = tl.load(PrefixTiles + r + 1)
        if cur_end > cur_start:
            t_start = tl.maximum(begin_g, cur_start) - cur_start
            t_end = tl.minimum(end_g, cur_end) - cur_start
            _m1_uni_req(
                Q,
                KV_page_u8,
                Indices,
                TopkLength,
                ExtraKV_u8,
                ExtraIndices,
                ExtraTopkLength,
                Partial,
                PartialLse,
                r,
                t_start,
                t_end,
                r + part,
                q_stride_b,
                q_stride_h,
                idx_stride_b,
                extra_idx_stride_b,
                page_stride_bytes,
                extra_page_stride_bytes,
                page_shift,
                extra_page_shift,
                page_size,
                extra_page_size,
                topk,
                extra_topk,
                scale_log2,
                main_cap_i32,
                extra_cap_i32,
                k_sm0,
                k_sm1,
                k_sm2,
                k3_sm,
                r_sm,
                p_sm,
                qt2_sm,
                qt3_sm,
                HAS_EXTRA,
                BLOCK_N,
                QK_MMA,
                PV_MMA,
                QT_COPY_128,
                QT_COPY_64,
                USE_ASM_DQ,
            )
            tle.gpu.metax.barrier()
        r += 1
        cur_start = cur_end
