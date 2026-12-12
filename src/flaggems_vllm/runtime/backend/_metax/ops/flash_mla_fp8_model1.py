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
from flaggems_vllm.runtime.backend._metax.ops._flash_mla_fp8_common import (
    _dq_2scale_u32,
    _dq_2scale_u32x2,
    _f32_to_bf16_fast,
    _ue8m0_scales,
)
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
    qt2,
    qt3,
    k_sm0,
    k_sm1,
    k_sm2,
    k3r_sm,
    p_sm,
    m_sm,
    a_sm,
    m_i,
    acc_p,
    acc0,
    acc1,
    acc2,
    acc3,
    BLOCK_N: tl.constexpr,
    QK_MMA: tl.constexpr,
    PV_MMA: tl.constexpr,
    M_RED: tl.constexpr,
    USE_ASM_DQ: tl.constexpr = True,
):
    QK_A: tl.constexpr = tle.gpu.metax.DotOperandEncoding(0, QK_MMA)
    PV_A: tl.constexpr = tle.gpu.metax.DotOperandEncoding(0, PV_MMA)
    PV_B: tl.constexpr = tle.gpu.metax.DotOperandEncoding(1, PV_MMA)
    d32 = tl.arange(0, 32)
    d16 = tl.arange(0, 16)
    t_offs = tl.arange(0, BLOCK_N)
    lo_half = d32[None, :] < 16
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
        r_u32 = tl.load(
            (tok_ptr[:, None] + 448).to(tl.pointer_type(tl.uint32)) + d32[None, :],
            mask=valid[:, None],
            other=0,
        )
        for tile in range(t_start, t_end):
            pre0, exp0 = _ue8m0_scales(sc_lo & 0xFF)
            pre1, exp1 = _ue8m0_scales((sc_lo >> 8) & 0xFF)
            k_sm0.store(
                _dq_2scale_u32(
                    u0,
                    tl.where(lo_half, pre0[:, None], pre1[:, None]),
                    tl.where(lo_half, exp0[:, None], exp1[:, None]),
                    USE_ASM_DQ,
                )
            )
            pre2, exp2 = _ue8m0_scales((sc_lo >> 16) & 0xFF)
            pre3, exp3 = _ue8m0_scales((sc_lo >> 24) & 0xFF)
            k_sm1.store(
                _dq_2scale_u32(
                    u1,
                    tl.where(lo_half, pre2[:, None], pre3[:, None]),
                    tl.where(lo_half, exp2[:, None], exp3[:, None]),
                    USE_ASM_DQ,
                )
            )
            pre4, exp4 = _ue8m0_scales(sc_hi & 0xFF)
            pre5, exp5 = _ue8m0_scales((sc_hi >> 8) & 0xFF)
            k_sm2.store(
                _dq_2scale_u32(
                    u2,
                    tl.where(lo_half, pre4[:, None], pre5[:, None]),
                    tl.where(lo_half, exp4[:, None], exp5[:, None]),
                    USE_ASM_DQ,
                )
            )
            pre6, exp6 = _ue8m0_scales((sc_hi >> 16) & 0xFF)
            k3_u32 = _dq_2scale_u32x2(u3, pre6[:, None], exp6[:, None], USE_ASM_DQ)
            k3r_u32 = tl.join(k3_u32, r_u32).permute(0, 2, 1).reshape(BLOCK_N, 64)
            k3r_sm.store(
                tl.join(k3r_u32.to(tl.uint16), (k3r_u32 >> 16).to(tl.uint16))
                .reshape(BLOCK_N, 128)
                .to(tl.bfloat16, bitcast=True)
            )
            tle.gpu.metax.barrier_shared()
            cur_valid = valid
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
            qk = tle.gpu.set_layout(
                tl.dot(tle.gpu.set_layout(k_sm2.load(), QK_A), qt2, qk), QK_MMA
            )
            qk = tle.gpu.set_layout(
                tl.dot(tle.gpu.set_layout(k3r_sm.load(), QK_A), qt3, qk), QK_MMA
            )
            scores = tl.where(cur_valid[:, None], qk * scale_log2, -1.0e30)
            m_sub = tl.max(scores.reshape(2, 16, 64), axis=1)
            m_sm.store(m_sub)
            tle.gpu.metax.barrier_shared()
            m_ij = tl.max(
                tle.gpu.set_layout(m_sm.load(), M_RED), axis=0, keep_dims=True
            )
            m_new = tl.maximum(m_i, m_ij)
            alpha = tl.exp2(m_i - m_new)
            a_sm.store(alpha)
            p = tl.exp2(scores - tl.where(m_new > -1.0e29, m_new, 0.0))
            acc_p = acc_p * alpha + p
            m_i = m_new
            p_sm.store(_f32_to_bf16_fast(p))
            tle.gpu.metax.barrier_shared()
            sc_hi = tl.load(
                (sc_ptr + 4).to(tl.pointer_type(tl.uint32)), mask=valid, other=0
            )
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
            r_u32 = tl.load(
                (tok_ptr[:, None] + 448).to(tl.pointer_type(tl.uint32)) + d32[None, :],
                mask=valid[:, None],
                other=0,
            )
            p_op = tle.gpu.set_layout(p_sm.load(), PV_B)
            a_pv = tle.gpu.set_layout(a_sm.load(), PV_MMA)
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
                    tle.gpu.set_layout(tl.trans(k3r_sm.load()), PV_A),
                    p_op,
                    acc3 * a_pv,
                ),
                PV_MMA,
            )
            tle.gpu.metax.barrier_shared()
    return m_i, acc_p, acc0, acc1, acc2, acc3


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
    M_RED: tl.constexpr,
    QT_COPY_128: tl.constexpr,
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
    M_SH: tl.constexpr = tle.gpu.swizzled_shared_layout(
        1, 1, 1, [1, 0], [1, 1], [1, 1], [1, 1], [1, 0]
    )
    A_SH: tl.constexpr = tle.gpu.swizzled_shared_layout(
        1, 1, 1, [1, 0], [1, 1], [1, 1], [1, 1], [1, 0]
    )
    h_offs = tl.arange(0, 64)
    d128 = tl.arange(0, 128)
    k_sm0 = tle.gpu.alloc((BLOCK_N, 128), tl.bfloat16, layout=K_SH)
    k_sm1 = tle.gpu.alloc((BLOCK_N, 128), tl.bfloat16, layout=K_SH)
    k_sm2 = tle.gpu.alloc((BLOCK_N, 128), tl.bfloat16, layout=K_SH)
    k3r_sm = tle.gpu.alloc((BLOCK_N, 128), tl.bfloat16, layout=K_SH)
    p_sm = tle.gpu.alloc((BLOCK_N, 64), tl.bfloat16, layout=P_SH)
    m_sm = tle.gpu.alloc((2, 64), tl.float32, layout=M_SH)
    a_sm = tle.gpu.alloc((1, 64), tl.float32, layout=A_SH)
    q_row = Q + b.to(tl.int64) * q_stride_b + h_offs[None, :] * q_stride_h
    qt0 = tle.gpu.set_layout(
        tl.load(tle.gpu.set_layout(q_row + 0 + d128[:, None], QT_COPY_128)), QK_B
    )
    qt1 = tle.gpu.set_layout(
        tl.load(tle.gpu.set_layout(q_row + 128 + d128[:, None], QT_COPY_128)), QK_B
    )
    qt2 = tle.gpu.set_layout(
        tl.load(tle.gpu.set_layout(q_row + 256 + d128[:, None], QT_COPY_128)), QK_B
    )
    qt3 = tle.gpu.set_layout(
        tl.load(tle.gpu.set_layout(q_row + 384 + d128[:, None], QT_COPY_128)), QK_B
    )
    m_i = tl.full((1, 64), -1.0e30, tl.float32)
    acc_p = tle.gpu.set_layout(tl.zeros((BLOCK_N, 64), tl.float32), QK_MMA)
    acc0 = tle.gpu.set_layout(tl.zeros((128, 64), tl.float32), PV_MMA)
    acc1 = tle.gpu.set_layout(tl.zeros((128, 64), tl.float32), PV_MMA)
    acc2 = tle.gpu.set_layout(tl.zeros((128, 64), tl.float32), PV_MMA)
    acc3 = tle.gpu.set_layout(tl.zeros((128, 64), tl.float32), PV_MMA)
    m_i, acc_p, acc0, acc1, acc2, acc3 = _m1_kv_loop(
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
        qt2,
        qt3,
        k_sm0,
        k_sm1,
        k_sm2,
        k3r_sm,
        p_sm,
        m_sm,
        a_sm,
        m_i,
        acc_p,
        acc0,
        acc1,
        acc2,
        acc3,
        BLOCK_N,
        QK_MMA,
        PV_MMA,
        M_RED,
        USE_ASM_DQ,
    )
    if HAS_EXTRA:
        ex_limit = tl.maximum(0, tl.minimum(tl.load(ExtraTopkLength + b), extra_topk))
        ex_tiles = (ex_limit + BLOCK_N - 1) // BLOCK_N
        ex_per = (ex_tiles + SP - 1) // SP
        ex_start = sp * ex_per
        ex_end = tl.minimum(ex_start + ex_per, ex_tiles)
        m_i, acc_p, acc0, acc1, acc2, acc3 = _m1_kv_loop(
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
            qt2,
            qt3,
            k_sm0,
            k_sm1,
            k_sm2,
            k3r_sm,
            p_sm,
            m_sm,
            a_sm,
            m_i,
            acc_p,
            acc0,
            acc1,
            acc2,
            acc3,
            BLOCK_N,
            QK_MMA,
            PV_MMA,
            M_RED,
            USE_ASM_DQ,
        )
    l_sub = tl.sum(acc_p.reshape(2, 16, 64), axis=1)
    m_sm.store(l_sub)
    tle.gpu.metax.barrier_shared()
    l_2d = tl.sum(tle.gpu.set_layout(m_sm.load(), M_RED), axis=0, keep_dims=True)
    nonempty = (l_2d > 0.0) & (m_i > -1.0e29)
    safe_l = tl.where(nonempty, l_2d, 1.0)
    factor_2d = tl.where(nonempty, 1.0 / safe_l, 0.0)
    lse_2d = tl.where(nonempty, m_i + tl.log2(safe_l), -float("inf"))
    if DIRECT_OUT:
        natural = tl.where(nonempty, lse_2d * LN2, float("inf")).reshape(64)
        factor = factor_2d.reshape(64)
        if HAS_SINK:
            factor = factor * sink_factor(Sink, h_offs, natural)
        a_sm.store(factor[None, :])
        tle.gpu.metax.barrier_shared()
        f_pv = tle.gpu.set_layout(a_sm.load(), PV_MMA)
        out_base = Out + b.to(tl.int64) * out_stride_b + h_offs[None, :] * out_stride_h
        tl.store(out_base + 0 + d128[:, None], _f32_to_bf16_fast(acc0 * f_pv))
        tl.store(out_base + 128 + d128[:, None], _f32_to_bf16_fast(acc1 * f_pv))
        tl.store(out_base + 256 + d128[:, None], _f32_to_bf16_fast(acc2 * f_pv))
        tl.store(out_base + 384 + d128[:, None], _f32_to_bf16_fast(acc3 * f_pv))
        tl.store(Lse + b.to(tl.int64) * lse_stride_b + h_offs * lse_stride_h, natural)
    else:
        a_sm.store(factor_2d)
        tle.gpu.metax.barrier_shared()
        f_pv = tle.gpu.set_layout(a_sm.load(), PV_MMA)
        pslot = (b.to(tl.int64) * SP + sp) * 64 + h_offs[None, :]
        tl.store(
            Partial + pslot * 512 + 0 + d128[:, None], _f32_to_bf16_fast(acc0 * f_pv)
        )
        tl.store(
            Partial + pslot * 512 + 128 + d128[:, None], _f32_to_bf16_fast(acc1 * f_pv)
        )
        tl.store(
            Partial + pslot * 512 + 256 + d128[:, None], _f32_to_bf16_fast(acc2 * f_pv)
        )
        tl.store(
            Partial + pslot * 512 + 384 + d128[:, None], _f32_to_bf16_fast(acc3 * f_pv)
        )
        tl.store(
            PartialLse + (b.to(tl.int64) * SP + sp) * 64 + h_offs, lse_2d.reshape(64)
        )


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
    BLOCK_B: tl.constexpr,
):
    tl.store(PrefixTiles, 0)
    acc = 0
    offs_base = tl.arange(0, BLOCK_B)
    for start in range(0, batch, BLOCK_B):
        offs = start + offs_base
        mask = offs < batch
        lim = tl.minimum(tl.load(TopkLength + offs, mask=mask, other=0), topk)
        tiles = tl.where(mask, (lim + BLOCK_N - 1) // BLOCK_N, 0)
        if HAS_EXTRA:
            ex_lim = tl.minimum(
                tl.load(ExtraTopkLength + offs, mask=mask, other=0), extra_topk
            )
            tiles += tl.where(mask, (ex_lim + BLOCK_N - 1) // BLOCK_N, 0)
        cs = tl.cumsum(tiles, axis=0) + acc
        tl.store(PrefixTiles + 1 + offs, cs, mask=mask)
        acc += tl.sum(tiles, axis=0)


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
    k3r_sm,
    p_sm,
    m_sm,
    a_sm,
    HAS_EXTRA: tl.constexpr,
    BLOCK_N: tl.constexpr,
    QK_MMA: tl.constexpr,
    PV_MMA: tl.constexpr,
    M_RED: tl.constexpr,
    QT_COPY_128: tl.constexpr,
    USE_ASM_DQ: tl.constexpr = True,
):
    QK_B: tl.constexpr = tle.gpu.metax.DotOperandEncoding(1, QK_MMA)
    h_offs = tl.arange(0, 64)
    d128 = tl.arange(0, 128)
    q_row = Q + r.to(tl.int64) * q_stride_b + h_offs[None, :] * q_stride_h
    qt0 = tle.gpu.set_layout(
        tl.load(tle.gpu.set_layout(q_row + 0 + d128[:, None], QT_COPY_128)), QK_B
    )
    qt1 = tle.gpu.set_layout(
        tl.load(tle.gpu.set_layout(q_row + 128 + d128[:, None], QT_COPY_128)), QK_B
    )
    qt2 = tle.gpu.set_layout(
        tl.load(tle.gpu.set_layout(q_row + 256 + d128[:, None], QT_COPY_128)), QK_B
    )
    qt3 = tle.gpu.set_layout(
        tl.load(tle.gpu.set_layout(q_row + 384 + d128[:, None], QT_COPY_128)), QK_B
    )
    m_i = tl.full((1, 64), -1.0e30, tl.float32)
    acc_p = tle.gpu.set_layout(tl.zeros((BLOCK_N, 64), tl.float32), QK_MMA)
    acc0 = tle.gpu.set_layout(tl.zeros((128, 64), tl.float32), PV_MMA)
    acc1 = tle.gpu.set_layout(tl.zeros((128, 64), tl.float32), PV_MMA)
    acc2 = tle.gpu.set_layout(tl.zeros((128, 64), tl.float32), PV_MMA)
    acc3 = tle.gpu.set_layout(tl.zeros((128, 64), tl.float32), PV_MMA)
    limit = tl.minimum(tl.load(TopkLength + r), topk)
    m_tiles = (limit + BLOCK_N - 1) // BLOCK_N
    m_e = tl.minimum(t_end, m_tiles)
    m_i, acc_p, acc0, acc1, acc2, acc3 = _m1_kv_loop(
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
        qt2,
        qt3,
        k_sm0,
        k_sm1,
        k_sm2,
        k3r_sm,
        p_sm,
        m_sm,
        a_sm,
        m_i,
        acc_p,
        acc0,
        acc1,
        acc2,
        acc3,
        BLOCK_N,
        QK_MMA,
        PV_MMA,
        M_RED,
        USE_ASM_DQ,
    )
    if HAS_EXTRA:
        ex_limit = tl.minimum(tl.load(ExtraTopkLength + r), extra_topk)
        ex_s = tl.maximum(0, t_start - m_tiles)
        ex_e = t_end - m_tiles
        m_i, acc_p, acc0, acc1, acc2, acc3 = _m1_kv_loop(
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
            qt2,
            qt3,
            k_sm0,
            k_sm1,
            k_sm2,
            k3r_sm,
            p_sm,
            m_sm,
            a_sm,
            m_i,
            acc_p,
            acc0,
            acc1,
            acc2,
            acc3,
            BLOCK_N,
            QK_MMA,
            PV_MMA,
            M_RED,
            USE_ASM_DQ,
        )
    l_sub = tl.sum(acc_p.reshape(2, 16, 64), axis=1)
    m_sm.store(l_sub)
    tle.gpu.metax.barrier_shared()
    l_2d = tl.sum(tle.gpu.set_layout(m_sm.load(), M_RED), axis=0, keep_dims=True)
    nonempty = (l_2d > 0.0) & (m_i > -1.0e29)
    safe_l = tl.where(nonempty, l_2d, 1.0)
    factor_2d = tl.where(nonempty, 1.0 / safe_l, 0.0)
    lse_2d = tl.where(nonempty, m_i + tl.log2(safe_l), -float("inf"))
    a_sm.store(factor_2d)
    tle.gpu.metax.barrier_shared()
    f_pv = tle.gpu.set_layout(a_sm.load(), PV_MMA)
    pslot = slot.to(tl.int64) * 64 + h_offs[None, :]
    tl.store(Partial + pslot * 512 + 0 + d128[:, None], _f32_to_bf16_fast(acc0 * f_pv))
    tl.store(
        Partial + pslot * 512 + 128 + d128[:, None], _f32_to_bf16_fast(acc1 * f_pv)
    )
    tl.store(
        Partial + pslot * 512 + 256 + d128[:, None], _f32_to_bf16_fast(acc2 * f_pv)
    )
    tl.store(
        Partial + pslot * 512 + 384 + d128[:, None], _f32_to_bf16_fast(acc3 * f_pv)
    )
    tl.store(PartialLse + slot.to(tl.int64) * 64 + h_offs, lse_2d.reshape(64))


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
    M_RED: tl.constexpr,
    QT_COPY_128: tl.constexpr,
    USE_ASM_DQ: tl.constexpr = True,
):
    part = tl.program_id(0)
    total = tl.load(PrefixTiles + batch)
    begin_g, end_g = uniform_part_range(part, total, PARTS)
    if begin_g >= end_g:
        return
    M_SH: tl.constexpr = tle.gpu.swizzled_shared_layout(
        1, 1, 1, [1, 0], [1, 1], [1, 1], [1, 1], [1, 0]
    )
    A_SH: tl.constexpr = tle.gpu.swizzled_shared_layout(
        1, 1, 1, [1, 0], [1, 1], [1, 1], [1, 1], [1, 0]
    )
    k_sm0 = tle.gpu.alloc((BLOCK_N, 128), tl.bfloat16, layout=K_SH)
    k_sm1 = tle.gpu.alloc((BLOCK_N, 128), tl.bfloat16, layout=K_SH)
    k_sm2 = tle.gpu.alloc((BLOCK_N, 128), tl.bfloat16, layout=K_SH)
    k3r_sm = tle.gpu.alloc((BLOCK_N, 128), tl.bfloat16, layout=K_SH)
    p_sm = tle.gpu.alloc((BLOCK_N, 64), tl.bfloat16, layout=P_SH)
    m_sm = tle.gpu.alloc((2, 64), tl.float32, layout=M_SH)
    a_sm = tle.gpu.alloc((1, 64), tl.float32, layout=A_SH)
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
                k3r_sm,
                p_sm,
                m_sm,
                a_sm,
                HAS_EXTRA,
                BLOCK_N,
                QK_MMA,
                PV_MMA,
                M_RED,
                QT_COPY_128,
                USE_ASM_DQ,
            )
            tle.gpu.metax.barrier_shared()
        r += 1
        cur_start = cur_end
