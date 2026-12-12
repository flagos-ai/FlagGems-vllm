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


"""V32 sparse FP8 decode kernels for MetaX C550 using FlagTree#1834 CommonIR TLE."""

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
from flaggems_vllm.runtime.backend._metax.ops._flash_mla_fp8_common import _dq5_u32
from flaggems_vllm.utils import libentry


@triton.jit
def _v32_tok_byte(
    ids,
    valid,
    kv_stride0,
    page_shift: tl.constexpr,
    IS_CONTIG: tl.constexpr,
):
    safe = tl.where(valid, ids, 0).to(tl.int64)
    if IS_CONTIG:
        return safe * 656
    page = safe >> page_shift
    slot = safe - (page << page_shift)
    return page * kv_stride0 + slot * 656


@libentry()
@triton.jit
def v32_split_tle_kernel(
    Q,
    KV_u8,
    Indices,
    TopkLength,
    Partial,
    PartialLse,
    Out,
    Lse,
    Sink,
    q_stride_b,
    q_stride_h,
    idx_stride_b,
    out_stride_b,
    out_stride_h,
    lse_stride_b,
    lse_stride_h,
    kv_stride0,
    page_shift: tl.constexpr,
    topk,
    scale_log2,
    cap_i32,
    SP: tl.constexpr,
    DIRECT_OUT: tl.constexpr,
    IS_CONTIG: tl.constexpr,
    HAS_TOPK_LEN: tl.constexpr,
    FULL_TILES: tl.constexpr,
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
    if HAS_TOPK_LEN:
        limit = tl.minimum(tl.load(TopkLength + b), topk)
    else:
        limit = topk
    tiles = (limit + BLOCK_N - 1) // BLOCK_N
    t_per = (tiles + SP - 1) // SP
    t_start = sp * t_per
    t_end = tl.minimum(t_start + t_per, tiles)
    QK_A: tl.constexpr = tle.gpu.metax.DotOperandEncoding(0, QK_MMA)
    QK_B: tl.constexpr = tle.gpu.metax.DotOperandEncoding(1, QK_MMA)
    PV_A: tl.constexpr = tle.gpu.metax.DotOperandEncoding(0, PV_MMA)
    PV_B: tl.constexpr = tle.gpu.metax.DotOperandEncoding(1, PV_MMA)
    h_offs = tl.arange(0, 64)
    d128 = tl.arange(0, 128)
    d32 = tl.arange(0, 32)
    d64 = tl.arange(0, 64)
    t_offs = tl.arange(0, BLOCK_N)
    k_sm0 = tle.gpu.alloc((BLOCK_N, 128), tl.bfloat16, layout=K_SH)
    k_sm1 = tle.gpu.alloc((BLOCK_N, 128), tl.bfloat16, layout=K_SH)
    k_sm2 = tle.gpu.alloc((BLOCK_N, 128), tl.bfloat16, layout=K_SH)
    k_sm3 = tle.gpu.alloc((BLOCK_N, 128), tl.bfloat16, layout=K_SH)
    r_sm = tle.gpu.alloc((BLOCK_N, 64), tl.bfloat16, layout=K_SH)
    p_sm = tle.gpu.alloc((BLOCK_N, 64), tl.bfloat16, layout=P_SH)
    qt3_sm = tle.gpu.alloc((64, 128), tl.bfloat16, layout=K_SH)
    q_row = Q + b.to(tl.int64) * q_stride_b + h_offs[None, :] * q_stride_h
    q_row_n = Q + b.to(tl.int64) * q_stride_b + h_offs[:, None] * q_stride_h
    qt0 = tle.gpu.set_layout(
        tl.load(tle.gpu.set_layout(q_row + 0 + d128[:, None], QT_COPY_128)), QK_B
    )
    qt1 = tle.gpu.set_layout(
        tl.load(tle.gpu.set_layout(q_row + 128 + d128[:, None], QT_COPY_128)), QK_B
    )
    qt2 = tle.gpu.set_layout(
        tl.load(tle.gpu.set_layout(q_row + 256 + d128[:, None], QT_COPY_128)), QK_B
    )
    qt3_sm.store(tl.load(q_row_n + 384 + d128[None, :]))
    qrt = tle.gpu.set_layout(
        tl.load(tle.gpu.set_layout(q_row + 512 + d64[:, None], QT_COPY_64)), QK_B
    )
    m_i = tl.full((64,), -1.0e30, tl.float32)
    l_i = tl.zeros((64,), tl.float32)
    acc0 = tle.gpu.set_layout(tl.zeros((128, 64), tl.float32), PV_MMA)
    acc1 = tle.gpu.set_layout(tl.zeros((128, 64), tl.float32), PV_MMA)
    acc2 = tle.gpu.set_layout(tl.zeros((128, 64), tl.float32), PV_MMA)
    acc3 = tle.gpu.set_layout(tl.zeros((128, 64), tl.float32), PV_MMA)
    if t_start < t_end:
        idx0 = t_start * BLOCK_N + t_offs
        if FULL_TILES:
            ids = tl.load(Indices + b.to(tl.int64) * idx_stride_b + idx0)
            valid = (ids >= 0) & (ids < cap_i32)
        else:
            in_bounds = idx0 < limit
            ids = tl.load(
                Indices + b.to(tl.int64) * idx_stride_b + idx0,
                mask=in_bounds,
                other=-1,
            )
            valid = in_bounds & (ids >= 0) & (ids < cap_i32)
        tok_byte = _v32_tok_byte(ids, valid, kv_stride0, page_shift, IS_CONTIG)
        sc_ptr = (KV_u8 + tok_byte + 512).to(tl.pointer_type(tl.float32))
        sc0 = tl.load(sc_ptr + 0, mask=valid, other=0.0)
        sc1 = tl.load(sc_ptr + 1, mask=valid, other=0.0)
        u0 = tl.load(
            (KV_u8 + tok_byte[:, None] + 0).to(tl.pointer_type(tl.uint32))
            + d32[None, :],
            mask=valid[:, None],
            other=0,
        )
        u1 = tl.load(
            (KV_u8 + tok_byte[:, None] + 128).to(tl.pointer_type(tl.uint32))
            + d32[None, :],
            mask=valid[:, None],
            other=0,
        )
        for tile in range(t_start, t_end):
            sc2 = tl.load(sc_ptr + 2, mask=valid, other=0.0)
            sc3 = tl.load(sc_ptr + 3, mask=valid, other=0.0)
            u2 = tl.load(
                (KV_u8 + tok_byte[:, None] + 256).to(tl.pointer_type(tl.uint32))
                + d32[None, :],
                mask=valid[:, None],
                other=0,
            )
            u3 = tl.load(
                (KV_u8 + tok_byte[:, None] + 384).to(tl.pointer_type(tl.uint32))
                + d32[None, :],
                mask=valid[:, None],
                other=0,
            )
            r_raw = tl.load(
                (KV_u8 + tok_byte[:, None] + 528).to(tl.pointer_type(tl.bfloat16))
                + d64[None, :],
                mask=valid[:, None],
                other=0.0,
            )
            k_sm0.store(_dq5_u32(u0, sc0[:, None], USE_ASM_DQ))
            k_sm1.store(_dq5_u32(u1, sc1[:, None], USE_ASM_DQ))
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
            k_sm2.store(_dq5_u32(u2, sc2[:, None], USE_ASM_DQ))
            k_sm3.store(_dq5_u32(u3, sc3[:, None], USE_ASM_DQ))
            r_sm.store(r_raw)
            tle.gpu.metax.barrier()
            qk = tle.gpu.set_layout(
                tl.dot(tle.gpu.set_layout(k_sm2.load(), QK_A), qt2, qk), QK_MMA
            )
            qk = tle.gpu.set_layout(
                tl.dot(
                    tle.gpu.set_layout(k_sm3.load(), QK_A),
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
            n_in = has_n if FULL_TILES else (has_n & (n_idx < limit))
            ids = tl.load(
                Indices + b.to(tl.int64) * idx_stride_b + n_idx,
                mask=n_in,
                other=-1,
            )
            valid = n_in & (ids >= 0) & (ids < cap_i32)
            tok_byte = _v32_tok_byte(ids, valid, kv_stride0, page_shift, IS_CONTIG)
            sc_ptr = (KV_u8 + tok_byte + 512).to(tl.pointer_type(tl.float32))
            sc0 = tl.load(sc_ptr + 0, mask=valid, other=0.0)
            sc1 = tl.load(sc_ptr + 1, mask=valid, other=0.0)
            u0 = tl.load(
                (KV_u8 + tok_byte[:, None] + 0).to(tl.pointer_type(tl.uint32))
                + d32[None, :],
                mask=valid[:, None],
                other=0,
            )
            u1 = tl.load(
                (KV_u8 + tok_byte[:, None] + 128).to(tl.pointer_type(tl.uint32))
                + d32[None, :],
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
                    tle.gpu.set_layout(tl.trans(k_sm3.load()), PV_A),
                    p_op,
                    acc3 * a_pv,
                ),
                PV_MMA,
            )
            tle.gpu.metax.barrier_shared()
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
            out_base + 384 + d128[:, None], (acc3 * factor[None, :]).to(tl.bfloat16)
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
            Partial + pslot * 512 + 384 + d128[:, None],
            (acc3 * factor[None, :]).to(tl.bfloat16),
        )
        tl.store(PartialLse + (b.to(tl.int64) * SP + sp) * 64 + h_offs, lse_val)


@libentry()
@triton.jit
def v32_single_tle_kernel(
    Q,
    KV_u8,
    Indices,
    Partial,
    PartialLse,
    q_stride_b,
    q_stride_h,
    idx_stride_b,
    kv_stride0,
    page_shift: tl.constexpr,
    topk,
    scale_log2,
    cap_i32,
    SP: tl.constexpr,
    IS_CONTIG: tl.constexpr,
    FULL_TILES: tl.constexpr,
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
    QK_A: tl.constexpr = tle.gpu.metax.DotOperandEncoding(0, QK_MMA)
    QK_B: tl.constexpr = tle.gpu.metax.DotOperandEncoding(1, QK_MMA)
    PV_A: tl.constexpr = tle.gpu.metax.DotOperandEncoding(0, PV_MMA)
    PV_B: tl.constexpr = tle.gpu.metax.DotOperandEncoding(1, PV_MMA)
    h_offs = tl.arange(0, 64)
    d128 = tl.arange(0, 128)
    d32 = tl.arange(0, 32)
    d64 = tl.arange(0, 64)
    t_offs = tl.arange(0, BLOCK_N)
    k_sm0 = tle.gpu.alloc((BLOCK_N, 128), tl.bfloat16, layout=K_SH)
    k_sm1 = tle.gpu.alloc((BLOCK_N, 128), tl.bfloat16, layout=K_SH)
    k_sm2 = tle.gpu.alloc((BLOCK_N, 128), tl.bfloat16, layout=K_SH)
    k_sm3 = tle.gpu.alloc((BLOCK_N, 128), tl.bfloat16, layout=K_SH)
    r_sm = tle.gpu.alloc((BLOCK_N, 64), tl.bfloat16, layout=K_SH)
    p_sm = tle.gpu.alloc((BLOCK_N, 64), tl.bfloat16, layout=P_SH)
    qt3_sm = tle.gpu.alloc((64, 128), tl.bfloat16, layout=K_SH)
    idx0 = sp * BLOCK_N + t_offs
    if FULL_TILES:
        ids = tl.load(Indices + b.to(tl.int64) * idx_stride_b + idx0)
        valid = (ids >= 0) & (ids < cap_i32)
    else:
        in_b = idx0 < topk
        ids = tl.load(
            Indices + b.to(tl.int64) * idx_stride_b + idx0, mask=in_b, other=-1
        )
        valid = in_b & (ids >= 0) & (ids < cap_i32)
    tok_byte = _v32_tok_byte(ids, valid, kv_stride0, page_shift, IS_CONTIG)
    sc_ptr = (KV_u8 + tok_byte + 512).to(tl.pointer_type(tl.float32))
    sc0 = tl.load(sc_ptr + 0, mask=valid, other=0.0)
    sc1 = tl.load(sc_ptr + 1, mask=valid, other=0.0)
    u0 = tl.load(
        (KV_u8 + tok_byte[:, None] + 0).to(tl.pointer_type(tl.uint32)) + d32[None, :],
        mask=valid[:, None],
        other=0,
    )
    u1 = tl.load(
        (KV_u8 + tok_byte[:, None] + 128).to(tl.pointer_type(tl.uint32)) + d32[None, :],
        mask=valid[:, None],
        other=0,
    )
    q_row = Q + b.to(tl.int64) * q_stride_b + h_offs[None, :] * q_stride_h
    q_row_n = Q + b.to(tl.int64) * q_stride_b + h_offs[:, None] * q_stride_h
    qt0 = tle.gpu.set_layout(
        tl.load(tle.gpu.set_layout(q_row + 0 + d128[:, None], QT_COPY_128)), QK_B
    )
    qt1 = tle.gpu.set_layout(
        tl.load(tle.gpu.set_layout(q_row + 128 + d128[:, None], QT_COPY_128)), QK_B
    )
    qt2 = tle.gpu.set_layout(
        tl.load(tle.gpu.set_layout(q_row + 256 + d128[:, None], QT_COPY_128)), QK_B
    )
    qt3_sm.store(tl.load(q_row_n + 384 + d128[None, :]))
    qrt = tle.gpu.set_layout(
        tl.load(tle.gpu.set_layout(q_row + 512 + d64[:, None], QT_COPY_64)), QK_B
    )
    k_sm0.store(_dq5_u32(u0, sc0[:, None], USE_ASM_DQ))
    k_sm1.store(_dq5_u32(u1, sc1[:, None], USE_ASM_DQ))
    sc2 = tl.load(sc_ptr + 2, mask=valid, other=0.0)
    sc3 = tl.load(sc_ptr + 3, mask=valid, other=0.0)
    u2 = tl.load(
        (KV_u8 + tok_byte[:, None] + 256).to(tl.pointer_type(tl.uint32)) + d32[None, :],
        mask=valid[:, None],
        other=0,
    )
    u3 = tl.load(
        (KV_u8 + tok_byte[:, None] + 384).to(tl.pointer_type(tl.uint32)) + d32[None, :],
        mask=valid[:, None],
        other=0,
    )
    r_raw = tl.load(
        (KV_u8 + tok_byte[:, None] + 528).to(tl.pointer_type(tl.bfloat16))
        + d64[None, :],
        mask=valid[:, None],
        other=0.0,
    )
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
    k_sm2.store(_dq5_u32(u2, sc2[:, None], USE_ASM_DQ))
    k_sm3.store(_dq5_u32(u3, sc3[:, None], USE_ASM_DQ))
    r_sm.store(r_raw)
    tle.gpu.metax.barrier()
    qk = tle.gpu.set_layout(
        tl.dot(tle.gpu.set_layout(k_sm2.load(), QK_A), qt2, qk), QK_MMA
    )
    qk = tle.gpu.set_layout(
        tl.dot(
            tle.gpu.set_layout(k_sm3.load(), QK_A),
            tle.gpu.set_layout(tl.trans(qt3_sm.load()), QK_B),
            qk,
        ),
        QK_MMA,
    )
    qk = tle.gpu.set_layout(
        tl.dot(tle.gpu.set_layout(r_sm.load(), QK_A), qrt, qk), QK_MMA
    )
    scores = tl.where(valid[:, None], qk * scale_log2, -1.0e30)
    m_i = tl.max(scores, axis=0)
    p = tl.exp2(scores - tl.where(m_i > -1.0e29, m_i, 0.0)[None, :])
    l_i = tl.sum(p, axis=0)
    p_sm.store(p.to(tl.bfloat16))
    tle.gpu.metax.barrier()
    p_op = tle.gpu.set_layout(p_sm.load(), PV_B)
    acc0 = tle.gpu.set_layout(
        tl.dot(
            tle.gpu.set_layout(tl.trans(k_sm0.load()), PV_A),
            p_op,
            tl.zeros((128, 64), tl.float32),
        ),
        PV_MMA,
    )
    acc1 = tle.gpu.set_layout(
        tl.dot(
            tle.gpu.set_layout(tl.trans(k_sm1.load()), PV_A),
            p_op,
            tl.zeros((128, 64), tl.float32),
        ),
        PV_MMA,
    )
    acc2 = tle.gpu.set_layout(
        tl.dot(
            tle.gpu.set_layout(tl.trans(k_sm2.load()), PV_A),
            p_op,
            tl.zeros((128, 64), tl.float32),
        ),
        PV_MMA,
    )
    acc3 = tle.gpu.set_layout(
        tl.dot(
            tle.gpu.set_layout(tl.trans(k_sm3.load()), PV_A),
            p_op,
            tl.zeros((128, 64), tl.float32),
        ),
        PV_MMA,
    )
    nonempty = (l_i > 0.0) & (m_i > -1.0e29)
    safe_l = tl.where(nonempty, l_i, 1.0)
    factor = tl.where(nonempty, 1.0 / safe_l, 0.0)
    lse_val = tl.where(nonempty, m_i + tl.log2(safe_l), -float("inf"))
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
        Partial + pslot * 512 + 384 + d128[:, None],
        (acc3 * factor[None, :]).to(tl.bfloat16),
    )
    tl.store(PartialLse + (b.to(tl.int64) * SP + sp) * 64 + h_offs, lse_val)


@triton.jit
def _v32_uni_req(
    Q,
    KV_u8,
    Indices,
    Partial,
    PartialLse,
    b,
    t_start,
    t_end,
    slot,
    q_stride_b,
    q_stride_h,
    idx_stride_b,
    scale_log2,
    cap_i32,
    k_sm0,
    k_sm1,
    k_sm2,
    k_sm3,
    r_sm,
    p_sm,
    qt3_sm,
    BLOCK_N: tl.constexpr,
    QK_MMA: tl.constexpr,
    PV_MMA: tl.constexpr,
    QT_COPY_128: tl.constexpr,
    QT_COPY_64: tl.constexpr,
    USE_ASM_DQ: tl.constexpr = True,
):
    QK_A: tl.constexpr = tle.gpu.metax.DotOperandEncoding(0, QK_MMA)
    QK_B: tl.constexpr = tle.gpu.metax.DotOperandEncoding(1, QK_MMA)
    PV_A: tl.constexpr = tle.gpu.metax.DotOperandEncoding(0, PV_MMA)
    PV_B: tl.constexpr = tle.gpu.metax.DotOperandEncoding(1, PV_MMA)
    h_offs = tl.arange(0, 64)
    d128 = tl.arange(0, 128)
    d32 = tl.arange(0, 32)
    d64 = tl.arange(0, 64)
    t_offs = tl.arange(0, BLOCK_N)
    q_row = Q + b.to(tl.int64) * q_stride_b + h_offs[None, :] * q_stride_h
    q_row_n = Q + b.to(tl.int64) * q_stride_b + h_offs[:, None] * q_stride_h
    qt0 = tle.gpu.set_layout(
        tl.load(tle.gpu.set_layout(q_row + 0 + d128[:, None], QT_COPY_128)), QK_B
    )
    qt1 = tle.gpu.set_layout(
        tl.load(tle.gpu.set_layout(q_row + 128 + d128[:, None], QT_COPY_128)), QK_B
    )
    qt2 = tle.gpu.set_layout(
        tl.load(tle.gpu.set_layout(q_row + 256 + d128[:, None], QT_COPY_128)), QK_B
    )
    qt3_sm.store(tl.load(q_row_n + 384 + d128[None, :]))
    qrt = tle.gpu.set_layout(
        tl.load(tle.gpu.set_layout(q_row + 512 + d64[:, None], QT_COPY_64)), QK_B
    )
    m_i = tl.full((64,), -1.0e30, tl.float32)
    l_i = tl.zeros((64,), tl.float32)
    acc0 = tle.gpu.set_layout(tl.zeros((128, 64), tl.float32), PV_MMA)
    acc1 = tle.gpu.set_layout(tl.zeros((128, 64), tl.float32), PV_MMA)
    acc2 = tle.gpu.set_layout(tl.zeros((128, 64), tl.float32), PV_MMA)
    acc3 = tle.gpu.set_layout(tl.zeros((128, 64), tl.float32), PV_MMA)
    ids = tl.load(Indices + b.to(tl.int64) * idx_stride_b + t_start * BLOCK_N + t_offs)
    valid = (ids >= 0) & (ids < cap_i32)
    tok_byte = tl.where(valid, ids, 0).to(tl.int64) * 656
    sc_ptr = (KV_u8 + tok_byte + 512).to(tl.pointer_type(tl.float32))
    sc0 = tl.load(sc_ptr + 0, mask=valid, other=0.0)
    sc1 = tl.load(sc_ptr + 1, mask=valid, other=0.0)
    u0 = tl.load(
        (KV_u8 + tok_byte[:, None] + 0).to(tl.pointer_type(tl.uint32)) + d32[None, :],
        mask=valid[:, None],
        other=0,
    )
    u1 = tl.load(
        (KV_u8 + tok_byte[:, None] + 128).to(tl.pointer_type(tl.uint32)) + d32[None, :],
        mask=valid[:, None],
        other=0,
    )
    for tile in range(t_start, t_end):
        sc2 = tl.load(sc_ptr + 2, mask=valid, other=0.0)
        sc3 = tl.load(sc_ptr + 3, mask=valid, other=0.0)
        u2 = tl.load(
            (KV_u8 + tok_byte[:, None] + 256).to(tl.pointer_type(tl.uint32))
            + d32[None, :],
            mask=valid[:, None],
            other=0,
        )
        u3 = tl.load(
            (KV_u8 + tok_byte[:, None] + 384).to(tl.pointer_type(tl.uint32))
            + d32[None, :],
            mask=valid[:, None],
            other=0,
        )
        r_raw = tl.load(
            (KV_u8 + tok_byte[:, None] + 528).to(tl.pointer_type(tl.bfloat16))
            + d64[None, :],
            mask=valid[:, None],
            other=0.0,
        )
        k_sm0.store(_dq5_u32(u0, sc0[:, None], USE_ASM_DQ))
        k_sm1.store(_dq5_u32(u1, sc1[:, None], USE_ASM_DQ))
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
        k_sm2.store(_dq5_u32(u2, sc2[:, None], USE_ASM_DQ))
        k_sm3.store(_dq5_u32(u3, sc3[:, None], USE_ASM_DQ))
        r_sm.store(r_raw)
        tle.gpu.metax.barrier()
        qk = tle.gpu.set_layout(
            tl.dot(tle.gpu.set_layout(k_sm2.load(), QK_A), qt2, qk), QK_MMA
        )
        qk = tle.gpu.set_layout(
            tl.dot(
                tle.gpu.set_layout(k_sm3.load(), QK_A),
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
        ids = tl.load(
            Indices + b.to(tl.int64) * idx_stride_b + n_idx, mask=has_n, other=-1
        )
        valid = has_n & (ids >= 0) & (ids < cap_i32)
        tok_byte = tl.where(valid, ids, 0).to(tl.int64) * 656
        sc_ptr = (KV_u8 + tok_byte + 512).to(tl.pointer_type(tl.float32))
        sc0 = tl.load(sc_ptr + 0, mask=valid, other=0.0)
        sc1 = tl.load(sc_ptr + 1, mask=valid, other=0.0)
        u0 = tl.load(
            (KV_u8 + tok_byte[:, None] + 0).to(tl.pointer_type(tl.uint32))
            + d32[None, :],
            mask=valid[:, None],
            other=0,
        )
        u1 = tl.load(
            (KV_u8 + tok_byte[:, None] + 128).to(tl.pointer_type(tl.uint32))
            + d32[None, :],
            mask=valid[:, None],
            other=0,
        )
        p_op = tle.gpu.set_layout(p_sm.load(), PV_B)
        a_pv = tle.gpu.set_layout(alpha[None, :], PV_MMA)
        acc0 = tle.gpu.set_layout(
            tl.dot(tle.gpu.set_layout(tl.trans(k_sm0.load()), PV_A), p_op, acc0 * a_pv),
            PV_MMA,
        )
        acc1 = tle.gpu.set_layout(
            tl.dot(tle.gpu.set_layout(tl.trans(k_sm1.load()), PV_A), p_op, acc1 * a_pv),
            PV_MMA,
        )
        acc2 = tle.gpu.set_layout(
            tl.dot(tle.gpu.set_layout(tl.trans(k_sm2.load()), PV_A), p_op, acc2 * a_pv),
            PV_MMA,
        )
        acc3 = tle.gpu.set_layout(
            tl.dot(tle.gpu.set_layout(tl.trans(k_sm3.load()), PV_A), p_op, acc3 * a_pv),
            PV_MMA,
        )
        tle.gpu.metax.barrier_shared()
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
        Partial + pslot * 512 + 384 + d128[:, None],
        (acc3 * factor[None, :]).to(tl.bfloat16),
    )
    tl.store(PartialLse + slot.to(tl.int64) * 64 + h_offs, lse_val)


@libentry()
@triton.jit
def v32_uni_tle_kernel(
    Q,
    KV_u8,
    Indices,
    Partial,
    PartialLse,
    q_stride_b,
    q_stride_h,
    idx_stride_b,
    batch,
    topk,
    scale_log2,
    cap_i32,
    PARTS: tl.constexpr,
    BLOCK_N: tl.constexpr,
    QK_MMA: tl.constexpr,
    PV_MMA: tl.constexpr,
    K_SH: tl.constexpr,
    P_SH: tl.constexpr,
    QT_COPY_128: tl.constexpr,
    QT_COPY_64: tl.constexpr,
    USE_ASM_DQ: tl.constexpr = True,
    MULTI_REQ: tl.constexpr = False,
    HAS_MID: tl.constexpr = False,
):
    part = tl.program_id(0)
    tiles = topk // BLOCK_N
    begin_g, end_g = uniform_part_range(part, batch * tiles, PARTS)
    if begin_g >= end_g:
        return
    first = begin_g // tiles
    first_tile = begin_g - first * tiles
    last = (end_g - 1) // tiles
    last_tile = end_g - last * tiles
    t0_end = tiles if last > first else last_tile
    k_sm0 = tle.gpu.alloc((BLOCK_N, 128), tl.bfloat16, layout=K_SH)
    k_sm1 = tle.gpu.alloc((BLOCK_N, 128), tl.bfloat16, layout=K_SH)
    k_sm2 = tle.gpu.alloc((BLOCK_N, 128), tl.bfloat16, layout=K_SH)
    k_sm3 = tle.gpu.alloc((BLOCK_N, 128), tl.bfloat16, layout=K_SH)
    r_sm = tle.gpu.alloc((BLOCK_N, 64), tl.bfloat16, layout=K_SH)
    p_sm = tle.gpu.alloc((BLOCK_N, 64), tl.bfloat16, layout=P_SH)
    qt3_sm = tle.gpu.alloc((64, 128), tl.bfloat16, layout=K_SH)
    if MULTI_REQ:
        for r in range(first, last + 1):
            rs = r * tiles
            ts = tl.maximum(begin_g, rs) - rs
            te = tl.minimum(end_g, rs + tiles) - rs
            _v32_uni_req(
                Q,
                KV_u8,
                Indices,
                Partial,
                PartialLse,
                r,
                ts,
                te,
                r + part,
                q_stride_b,
                q_stride_h,
                idx_stride_b,
                scale_log2,
                cap_i32,
                k_sm0,
                k_sm1,
                k_sm2,
                k_sm3,
                r_sm,
                p_sm,
                qt3_sm,
                BLOCK_N,
                QK_MMA,
                PV_MMA,
                QT_COPY_128,
                QT_COPY_64,
                USE_ASM_DQ,
            )
            tle.gpu.metax.barrier()
    else:
        _v32_uni_req(
            Q,
            KV_u8,
            Indices,
            Partial,
            PartialLse,
            first,
            first_tile,
            t0_end,
            first + part,
            q_stride_b,
            q_stride_h,
            idx_stride_b,
            scale_log2,
            cap_i32,
            k_sm0,
            k_sm1,
            k_sm2,
            k_sm3,
            r_sm,
            p_sm,
            qt3_sm,
            BLOCK_N,
            QK_MMA,
            PV_MMA,
            QT_COPY_128,
            QT_COPY_64,
            USE_ASM_DQ,
        )
        if HAS_MID:
            if last > first + 1:
                tle.gpu.metax.barrier()
                _v32_uni_req(
                    Q,
                    KV_u8,
                    Indices,
                    Partial,
                    PartialLse,
                    first + 1,
                    0,
                    tiles,
                    first + 1 + part,
                    q_stride_b,
                    q_stride_h,
                    idx_stride_b,
                    scale_log2,
                    cap_i32,
                    k_sm0,
                    k_sm1,
                    k_sm2,
                    k_sm3,
                    r_sm,
                    p_sm,
                    qt3_sm,
                    BLOCK_N,
                    QK_MMA,
                    PV_MMA,
                    QT_COPY_128,
                    QT_COPY_64,
                    USE_ASM_DQ,
                )
        if last > first:
            tle.gpu.metax.barrier()
            _v32_uni_req(
                Q,
                KV_u8,
                Indices,
                Partial,
                PartialLse,
                last,
                0,
                last_tile,
                last + part,
                q_stride_b,
                q_stride_h,
                idx_stride_b,
                scale_log2,
                cap_i32,
                k_sm0,
                k_sm1,
                k_sm2,
                k_sm3,
                r_sm,
                p_sm,
                qt3_sm,
                BLOCK_N,
                QK_MMA,
                PV_MMA,
                QT_COPY_128,
                QT_COPY_64,
                USE_ASM_DQ,
            )
