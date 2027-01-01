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

"""T-Head PPU (ZW810E) ``flash_mla`` BF16 decode implementation.

Dispatch for supported single-token causal BF16 decode shapes
(``d == 576``, ``dv == 512``, ``block_size == 64``, ``h_q % 128 == 0``):
1. TLE warp-specialized QK/PV dual-warp-group decode kernel (``_dws_kernel``).
   QK warps compute scores into a shared-memory ring while PV warps overlap
   online softmax (lazy rescaling) and PV accumulation, scheduled over the 20
   MMA-capable SMs with optional split-K partial combine.
2. Graph capture fallback: single-warp-group TLE swizzled-SMEM kernel
   (``_flash_mla_tle_bf16_direct_kernel``).
3. Portable ``flash_mla_generic`` fallback for other shapes/dtypes.
"""

import logging
import math

import torch
import triton
import triton.language as tl

from flaggems_vllm.ops.flash_mla import _force_triton_flash_mla
from flaggems_vllm.ops.flash_mla import flash_mla as flash_mla_generic
from flaggems_vllm.ops.flash_mla import prepare_flash_mla_decode
from flaggems_vllm.runtime import torch_device_fn

try:
    from triton.experimental.tle.language import gpu as tle_gpu

    _HAS_TLE = True
except Exception:  # pragma: no cover - backend without TLE
    tle_gpu = None
    _HAS_TLE = False

logger = logging.getLogger(__name__)


def _nn_supported(
    block_size: int,
    dv: int,
    d: int,
    h_q: int,
    *,
    s_q: int = 1,
    h_kv: int = 1,
    causal: bool = True,
) -> bool:
    return (
        causal
        and s_q == 1
        and h_kv == 1
        and dv == 512
        and d == 576
        and block_size == 64
        and h_q % 128 == 0
    )


@triton.constexpr_function
def _sw_bf16_shared(phase):
    return tle_gpu.swizzled_shared_layout(
        8, 1, phase, [1, 0], [1, 1], [1, 1], [1, 1], [1, 0]
    )


@triton.jit
def _flash_mla_tle_bf16_direct_kernel(
    Q,
    KV,
    Table,
    Seqlens,
    Out,
    q_s0,
    q_s1,
    kv_s0,
    bt_s0,
    o_s0,
    o_s1,
    scale_log2,
    BH: tl.constexpr,
):
    hg = tl.program_id(0)
    b = tl.program_id(1)
    seqlen = tl.load(Seqlens + b)
    lo = 0
    hi = (seqlen + 63) // 64

    h = hg * BH + tl.arange(0, BH)
    d512 = tl.arange(0, 512)
    d64 = tl.arange(0, 64)
    rows = tl.arange(0, 64)

    q_base = Q + b.to(tl.int64) * q_s0 + h[:, None].to(tl.int64) * q_s1
    q_sm = tle_gpu.local_ptr(
        tle_gpu.alloc(
            [128, 512],
            dtype=tl.bfloat16,
            scope=tle_gpu.smem,
            nv_mma_shared_layout=False,
            layout=_sw_bf16_shared(32),
        )
    )
    kv_sm = tle_gpu.local_ptr(
        tle_gpu.alloc(
            [64, 512],
            dtype=tl.bfloat16,
            scope=tle_gpu.smem,
            nv_mma_shared_layout=False,
            layout=_sw_bf16_shared(32),
        )
    )
    qr_sm = tle_gpu.local_ptr(
        tle_gpu.alloc(
            [128, 64],
            dtype=tl.bfloat16,
            scope=tle_gpu.smem,
            nv_mma_shared_layout=False,
            layout=_sw_bf16_shared(8),
        )
    )
    kr_sm = tle_gpu.local_ptr(
        tle_gpu.alloc(
            [64, 64],
            dtype=tl.bfloat16,
            scope=tle_gpu.smem,
            nv_mma_shared_layout=False,
            layout=_sw_bf16_shared(8),
        )
    )
    p_sm = tle_gpu.local_ptr(
        tle_gpu.alloc([128, 64], dtype=tl.bfloat16, scope=tle_gpu.smem)
    )

    tl.store(q_sm, tl.load(q_base + d512[None, :]))
    tl.store(qr_sm, tl.load(q_base + 512 + d64[None, :]))

    n_full_pages = seqlen // 64
    full_hi = tl.minimum(hi, n_full_pages)
    bt_base = Table + b.to(tl.int64) * bt_s0

    m_i = tl.full([128], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([128], dtype=tl.float32)
    acc = tl.zeros([128, 512], dtype=tl.float32)

    if lo < full_hi:
        p0 = tl.load(bt_base + lo).to(tl.int64)
        base0 = KV + (p0 * 64 + rows[:, None]) * kv_s0
        kv_c = tl.load(base0 + d512[None, :])
        kr_c = tl.load(base0 + 512 + d64[None, :])
        for step in range(lo, full_hi):
            if step + 1 < full_hi:
                pn = tl.load(bt_base + step + 1).to(tl.int64)
                basen = KV + (pn * 64 + rows[:, None]) * kv_s0
                kv_n = tl.load(basen + d512[None, :])
                kr_n = tl.load(basen + 512 + d64[None, :])
            else:
                kv_n = kv_c
                kr_n = kr_c
            tl.store(kv_sm, kv_c)
            tl.store(kr_sm, kr_c)
            k_s = tl.load(kv_sm)
            s = tl.dot(tl.load(q_sm), tl.trans(k_s))
            s = tl.dot(tl.load(qr_sm), tl.trans(tl.load(kr_sm)), s) * scale_log2
            m_new = tl.maximum(m_i, tl.max(s, axis=1))
            m_safe = tl.where(m_new == -float("inf"), 0.0, m_new)
            p = tl.exp2(s - m_safe[:, None])
            alpha = tl.exp2(m_i - m_safe)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            tl.store(p_sm, p.to(tl.bfloat16))
            acc = acc * alpha[:, None] + tl.dot(tl.load(p_sm), tl.load(kv_sm))
            m_i = m_new
            kv_c = kv_n
            kr_c = kr_n

    if full_hi < hi:
        pt = tl.load(bt_base + full_hi).to(tl.int64)
        baset = KV + (pt * 64 + rows[:, None]) * kv_s0
        vmask = (full_hi * 64 + rows) < seqlen
        tl.store(kv_sm, tl.load(baset + d512[None, :], mask=vmask[:, None], other=0.0))
        tl.store(
            kr_sm, tl.load(baset + 512 + d64[None, :], mask=vmask[:, None], other=0.0)
        )
        k_s = tl.load(kv_sm)
        s = tl.dot(tl.load(q_sm), tl.trans(k_s))
        s = tl.dot(tl.load(qr_sm), tl.trans(tl.load(kr_sm)), s) * scale_log2
        s = tl.where(vmask[None, :], s, -float("inf"))
        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        m_safe = tl.where(m_new == -float("inf"), 0.0, m_new)
        p = tl.exp2(s - m_safe[:, None])
        alpha = tl.exp2(m_i - m_safe)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        tl.store(p_sm, p.to(tl.bfloat16))
        acc = acc * alpha[:, None] + tl.dot(tl.load(p_sm), tl.load(kv_sm))
        m_i = m_new

    nonempty = l_i > 0.0
    inv = tl.where(nonempty, 1.0 / l_i, 0.0)
    res_bf16 = (acc * inv[:, None]).to(tl.bfloat16)
    tl.store(
        Out + b.to(tl.int64) * o_s0 + h[:, None].to(tl.int64) * o_s1 + d512[None, :],
        res_bf16,
    )


def _launch_flash_mla_tle_bf16(
    q_c,
    blocked_k_c,
    block_table_c,
    cache_seqlens_c,
    sm_scale,
    o,
    batch_size,
    h_q,
):
    with torch_device_fn.device(q_c.device):
        _flash_mla_tle_bf16_direct_kernel[(h_q // 128, batch_size)](
            q_c,
            blocked_k_c,
            block_table_c,
            cache_seqlens_c,
            o,
            q_c.stride(0),
            q_c.stride(1),
            blocked_k_c.stride(0),
            block_table_c.stride(0),
            o.stride(0),
            o.stride(1),
            sm_scale * math.log2(math.e),
            BH=128,
            num_warps=16,
            num_stages=1,
        )
    return o


@triton.constexpr_function
def _dws_ring_layout(vec, max_phase):
    # rank-3 ring [slot, rows, cols], swizzled row-major slots
    return tle_gpu.swizzled_shared_layout(
        vec, 1, max_phase, [2, 1, 0], [1] * 3, [1] * 3, [1] * 3, [2, 1, 0]
    )


@triton.constexpr_function
def _dws_tile_layout(vec, max_phase):
    return tle_gpu.swizzled_shared_layout(
        vec, 1, max_phase, [1, 0], [1] * 2, [1] * 2, [1] * 2, [1, 0]
    )


@triton.jit
def _dws_wait_bar_slot(bars, i):
    if i == 0:
        tle_gpu.barrier_wait(bars[0])
    else:
        tle_gpu.barrier_wait(bars[1])


@triton.jit
def _dws_arrive_bar_slot(bars, i):
    if i == 0:
        tle_gpu.barrier_arrive(bars[0])
    else:
        tle_gpu.barrier_arrive(bars[1])


@triton.jit
def _dws_wait_first_bar(bar):
    tle_gpu.barrier_wait(bar[0])


@triton.jit
def _dws_cp_commit():
    """Close the copies issued since the last commit into one group."""
    tle_gpu.async_commit_group()


@triton.jit
def _dws_cp_drain():
    """Wait for all copy groups of this thread."""
    tle_gpu.async_wait_group(0)


@triton.jit
def _dws_cp_wait(n, qkbar):
    """Wait for all copy groups of this thread but the newest n (0 .. 2), then
    make the copies of the whole QK group visible to it. Each _gather_* call and
    each index copy is one group."""
    if n == 2:
        tle_gpu.async_wait_group(2)
    elif n == 1:
        tle_gpu.async_wait_group(1)
    else:
        tle_gpu.async_wait_group(0)
    _dws_wait_first_bar(qkbar)


@triton.jit
def _dws_cp_async_tile(
    dst,
    src_rows,
    col0,
    valid,
    R: tl.constexpr,
    C: tl.constexpr,
    ZFILL: tl.constexpr,
):
    """Issue the copy of the R x C bf16 tile at columns col0 .. col0 + C of the
    rows `src_rows` (pointers) to the shared tile `dst`; with ZFILL, rows that
    are not `valid` are zero-filled."""
    cols = tl.arange(0, C)[None, :]
    src_ptrs = src_rows[:, None] + col0 + cols
    if ZFILL:
        mask = tl.broadcast_to(valid[:, None], (R, C))
        tle_gpu.copy(src_ptrs, dst, [R, C], is_async=True, mask=mask, other=0.0)
    else:
        tle_gpu.copy(src_ptrs, dst, [R, C], is_async=True)


@triton.jit
def _dws_first_rows(buf, BH: tl.constexpr, BK: tl.constexpr):
    """The first BH rows of a ring slot of BK rows (an item's Q rows)."""
    if BH == BK:
        return buf
    else:
        return buf.subslice(0, BH, 0)


@triton.jit
def _dws_item_of(
    k,
    pid,
    grid,
    n_my,
    topk_length,
    TOPK,
    nsplit,
    chunk,
    NHB: tl.constexpr,
    BH: tl.constexpr,
    BK: tl.constexpr,
    HAVE_TOPK_LENGTH: tl.constexpr,
):
    """(token, first head, split, first key, key count, block count >= 1) of the
    CTA's k-th work item. An item without keys still gets one (all invalid)
    block, so every item has a Q position and at least one block."""
    it = pid + tl.minimum(k, n_my - 1) * grid
    h0 = (it % NHB) * BH
    ts = it // NHB
    split = ts % nsplit
    tok = (ts // nsplit).to(tl.int64)
    lo = split * chunk * BK
    if HAVE_TOPK_LENGTH:
        tlen = tl.minimum(tl.maximum(tl.load(topk_length + tok), 0), TOPK)
    else:
        tlen = TOPK
    ln = tl.minimum(tl.maximum(tlen - lo, 0), chunk * BK)
    return tok, h0, split, lo, ln, tl.maximum(tl.cdiv(ln, BK), 1)


@triton.jit
def _dws_gather_q(
    q,
    tok,
    h0,
    sK0,
    sK1,
    sKT,
    p,
    stride_qm,
    stride_qh,
    BH: tl.constexpr,
    BK: tl.constexpr,
    BD: tl.constexpr,
    NKV: tl.constexpr,
    TD: tl.constexpr,
):
    """Issue (do not wait for) the copy of an item's Q rows to position p, as
    one commit group."""
    q_rows = q + tok * stride_qm + (h0 + tl.arange(0, BH)) * stride_qh
    _dws_cp_async_tile(
        _dws_first_rows(sK0.slot(p % NKV), BH, BK), q_rows, 0, None, BH, BD, False
    )
    _dws_cp_async_tile(
        _dws_first_rows(sK1.slot(p % NKV), BH, BK), q_rows, BD, None, BH, BD, False
    )
    if TD > 0:
        _dws_cp_async_tile(
            _dws_first_rows(sKT.slot(p % 2), BH, BK),
            q_rows,
            2 * BD,
            None,
            BH,
            TD,
            False,
        )
    _dws_cp_commit()


@triton.jit
def _dws_gather_kv_pg(
    kv,
    pg,
    d_local,
    ln,
    sK0,
    sK1,
    sKT,
    pos,
    stride_kvn,
    BK: tl.constexpr,
    BD: tl.constexpr,
    TD: tl.constexpr,
    NKV: tl.constexpr = 3,
):
    rows = (pg.to(tl.int64) * 64 + tl.arange(0, BK)) * stride_kvn
    src_rows = kv + rows
    offs = d_local * BK + tl.arange(0, BK)
    valid = offs < ln
    _dws_cp_async_tile(sK0.slot(pos % NKV), src_rows, 0, valid, BK, BD, True)
    _dws_cp_async_tile(sK1.slot(pos % NKV), src_rows, BD, valid, BK, BD, True)
    if TD > 0:
        _dws_cp_async_tile(sKT.slot(pos % 2), src_rows, 2 * BD, valid, BK, TD, True)
    _dws_cp_commit()


@triton.jit
def _dws_pv_dot(pb, kslot, col0: tl.constexpr, acc, BD: tl.constexpr):
    """acc + P @ V[:, col0:col0 + BD // 2] of the KV slot view `kslot`."""
    v = tl.load(tle_gpu.local_ptr(kslot.subslice(col0, BD // 2, 1)))
    return tl.dot(pb, v, acc)


@triton.jit
def _dws_split_columns(x, n: tl.constexpr):
    """The two column halves (interleaved n-column chunks) of a tile: a register
    selection of the MMA layout, so each layout conversion of a half needs half
    the scratch."""
    R: tl.constexpr = x.shape[0]
    C: tl.constexpr = x.shape[1]
    return tl.split(tl.permute(tl.reshape(x, [R, C // (2 * n), 2, n]), [0, 1, 3, 2]))


@triton.jit
def _dws_store_o(o_ptr, col0, acc, factor, BD: tl.constexpr, SPLIT: tl.constexpr):
    """A BH x BD/2 accumulator as bf16 output; with SPLIT in two 64-column halves
    (half the conversion scratch, for a tight shared-memory budget)."""
    o = (acc * factor[:, None]).to(tl.bfloat16)
    if SPLIT:
        lo, hi = _dws_split_columns(o, BD // 4)
        offs = col0 + tl.arange(0, BD // 4)
        tl.store(o_ptr + offs[None, :], tl.reshape(lo, [lo.shape[0], BD // 4]))
        tl.store(
            o_ptr + BD // 4 + offs[None, :], tl.reshape(hi, [hi.shape[0], BD // 4])
        )
    else:
        offs = col0 + tl.arange(0, BD // 2)
        tl.store(o_ptr + offs[None, :], o)


@triton.jit
def _dws_store_partial(op_ptr, col0, acc, inv_l, BD: tl.constexpr):
    """A BH x BD/2 accumulator as an fp32 partial, in four 32-column quarters."""
    QB: tl.constexpr = BD // 8
    a, b = _dws_split_columns(acc * inv_l[:, None], 2 * QB)
    a = tl.reshape(a, [a.shape[0], 2 * QB])
    b = tl.reshape(b, [b.shape[0], 2 * QB])
    a0, a1 = _dws_split_columns(a, QB)
    b0, b1 = _dws_split_columns(b, QB)
    offs = col0 + tl.arange(0, QB)
    tl.store(op_ptr + offs[None, :], tl.reshape(a0, [a0.shape[0], QB]))
    tl.store(op_ptr + QB + offs[None, :], tl.reshape(a1, [a1.shape[0], QB]))
    tl.store(op_ptr + 2 * QB + offs[None, :], tl.reshape(b0, [b0.shape[0], QB]))
    tl.store(op_ptr + 3 * QB + offs[None, :], tl.reshape(b1, [b1.shape[0], QB]))


@triton.jit
def _dws_softmax_step(
    s,
    m_i,
    m_max,
    l_i,
    acc0,
    acc1,
    acc2,
    acc3,
    BH: tl.constexpr,
    BK: tl.constexpr,
    NS: tl.constexpr,
    RESCALE_THR: tl.constexpr,
):
    """One key block of the online softmax: P (bf16) of the scores s, and the
    reference max, true max (per row and key residue mod 4), row sum and O
    rescaled to it. Lazy rescaling: the reference max (and O, l with it) only
    moves when some score of a row exceeds it by more than RESCALE_THR. With two
    S slots the scores are tested directly, which saves the cross-warp row max
    of every block; with one S slot (the K tail) the row max form is faster on
    PPU-ZW810E."""
    if NS == 1:
        m_blk = tl.max(s, axis=1)
        m_max = tl.maximum(m_max, m_blk[:, None])
        rescale = tl.max(m_blk - m_i) > RESCALE_THR
    else:
        m_max = tl.maximum(m_max, tl.max(tl.reshape(s, [BH, BK // 4, 4]), axis=1))
        rescale = tl.max(s - m_i[:, None]) > RESCALE_THR
    if rescale:
        if NS != 1:
            m_blk = tl.max(s, axis=1)
        m_new = tl.maximum(m_i, m_blk)
        alpha = tl.math.exp2(m_i - m_new)
        l_i = l_i * alpha
        acc0 = acc0 * alpha[:, None]
        acc1 = acc1 * alpha[:, None]
        acc2 = acc2 * alpha[:, None]
        acc3 = acc3 * alpha[:, None]
        m_i = m_new
    p = tl.math.exp2(s - m_i[:, None])
    l_i = l_i + tl.sum(p, axis=1)
    return p.to(tl.bfloat16), m_i, m_max, l_i, acc0, acc1, acc2, acc3


@triton.jit
def _dws_store_item(
    tok,
    h0,
    split,
    offs_h,
    m_i,
    m_max,
    l_i,
    acc0,
    acc1,
    acc2,
    acc3,
    output,
    max_logits,
    lse,
    attn_sink,
    o_part,
    ml_part,
    nsplit,
    stride_om,
    stride_oh,
    stride_mm,
    stride_lm,
    HAVE_ATTN_SINK: tl.constexpr,
    PARTIAL: tl.constexpr,
    HQ: tl.constexpr,
    BD: tl.constexpr,
    NS: tl.constexpr,
):
    """The item's O, max_logits and lse (a partial with PARTIAL) from its
    softmax state (see _dws_softmax_step)."""
    LN2: tl.constexpr = 0.6931471805599453
    HB: tl.constexpr = BD // 2
    m_max = tl.max(m_max, axis=1)
    row_valid = l_i > 0
    inv_l = tl.where(row_valid, 1.0 / l_i, 0.0)
    if PARTIAL:
        # partial of (token, split): normalized O, (max, sum) in log2 units; the
        # sum is taken to the true max (the combine reports it as max_logits)
        prow = (tok * nsplit + split) * HQ + h0 + offs_h
        tl.store(ml_part + prow * 2, m_max)
        tl.store(ml_part + prow * 2 + 1, l_i * tl.math.exp2(m_i - m_max))
        op_ptr = o_part + prow[:, None] * (2 * BD)
        _dws_store_partial(op_ptr, 0, acc0, inv_l, BD)
        _dws_store_partial(op_ptr, HB, acc1, inv_l, BD)
        _dws_store_partial(op_ptr, BD, acc2, inv_l, BD)
        _dws_store_partial(op_ptr, BD + HB, acc3, inv_l, BD)
    else:
        lse_i = (m_i + tl.math.log2(l_i)) * LN2
        factor = inv_l
        if HAVE_ATTN_SINK:
            sink = tl.load(attn_sink + h0 + offs_h)
            factor = tl.where(
                row_valid, factor / (1.0 + tl.math.exp(sink - lse_i)), 0.0
            )
        tl.store(
            max_logits + tok * stride_mm + h0 + offs_h,
            tl.where(row_valid, m_max * LN2, float("-inf")),
        )
        tl.store(
            lse + tok * stride_lm + h0 + offs_h,
            tl.where(row_valid, lse_i, float("inf")),
        )
        o_ptr = output + tok * stride_om + (h0 + offs_h)[:, None] * stride_oh
        # with the K tail (NS == 1) the shared memory budget is tight
        _dws_store_o(o_ptr, 0, acc0, factor, BD, NS == 1)
        _dws_store_o(o_ptr, HB, acc1, factor, BD, NS == 1)
        _dws_store_o(o_ptr, BD, acc2, factor, BD, NS == 1)
        _dws_store_o(o_ptr, BD + HB, acc3, factor, BD, NS == 1)


@triton.jit
def _dws_qk_group(
    q,
    kv,
    indices,
    topk_length,
    sK0,
    sK1,
    sKT,
    sQT,
    sS,
    ready,
    free,
    qkbar,
    sfree,
    pid,
    grid,
    n_my,
    TOPK,
    nsplit,
    chunk,
    SKV,
    sm_scale_log2,
    stride_qm,
    stride_qh,
    stride_kvn,
    stride_tm,
    NHB: tl.constexpr,
    HAVE_TOPK_LENGTH: tl.constexpr,
    BH: tl.constexpr,
    BK: tl.constexpr,
    BD: tl.constexpr,
    NKV: tl.constexpr,
    TD: tl.constexpr,
    NIDX: tl.constexpr,
    NS: tl.constexpr,
    KV_I64: tl.constexpr,
):
    tok, h0, _, lo, ln, nblk = _dws_item_of(
        0,
        pid,
        grid,
        n_my,
        topk_length,
        TOPK,
        nsplit,
        chunk,
        NHB,
        BH,
        BK,
        HAVE_TOPK_LENGTH,
    )
    t_row = indices + tok * stride_tm + lo // BK
    _dws_gather_q(
        q, tok, h0, sK0, sK1, sKT, 0, stride_qm, stride_qh, BH, BK, BD, NKV, TD
    )
    _dws_gather_kv_pg(
        kv, tl.load(t_row + 0), 0, ln, sK0, sK1, sKT, 1, stride_kvn, BK, BD, TD
    )
    issued = 1
    q0 = tl.load(tle_gpu.local_ptr(_dws_first_rows(sK0.slot(2), BH, BK)))
    q1 = tl.load(tle_gpu.local_ptr(_dws_first_rows(sK1.slot(2), BH, BK)))
    p = 0
    r = 0
    prev_blk = False
    for k in range(n_my):
        n_tok, n_h0, _, n_lo, n_ln, n_nblk = _dws_item_of(
            k + 1,
            pid,
            grid,
            n_my,
            topk_length,
            TOPK,
            nsplit,
            chunk,
            NHB,
            BH,
            BK,
            HAVE_TOPK_LENGTH,
        )
        has_next = k + 1 < n_my
        n_row = indices + n_tok * stride_tm + n_lo // BK
        n_len = tl.where(has_next, n_ln, 0)
        _dws_cp_wait(issued, qkbar)
        q0 = tl.load(tle_gpu.local_ptr(_dws_first_rows(sK0.slot(p % NKV), BH, BK)))
        q1 = tl.load(tle_gpu.local_ptr(_dws_first_rows(sK1.slot(p % NKV), BH, BK)))
        if TD > 0:
            tl.store(
                tle_gpu.local_ptr(sQT),
                tl.load(tle_gpu.local_ptr(_dws_first_rows(sKT.slot(p % 2), BH, BK))),
            )
        if prev_blk:
            _dws_wait_bar_slot(free, (r - 1) % 2)
        else:
            _dws_wait_first_bar(qkbar)
        prev_blk = False
        issued = 0
        if nblk > 1:
            _dws_gather_kv_pg(
                kv,
                tl.load(t_row + 1),
                1,
                ln,
                sK0,
                sK1,
                sKT,
                p + 2,
                stride_kvn,
                BK,
                BD,
                TD,
            )
            issued += 1
        elif has_next:
            _dws_gather_q(
                q,
                n_tok,
                n_h0,
                sK0,
                sK1,
                sKT,
                p + 2,
                stride_qm,
                stride_qh,
                BH,
                BK,
                BD,
                NKV,
                TD,
            )
            issued += 1
        p += 1
        for g in range(nblk):
            _dws_cp_wait(issued, qkbar)
            slot = p % NKV
            k0 = tl.load(tle_gpu.local_ptr(sK0.slot(slot)))
            k1 = tl.load(tle_gpu.local_ptr(sK1.slot(slot)))
            kt = tl.load(tle_gpu.local_ptr(sKT.slot(p % 2)))
            s = tl.dot(tl.load(tle_gpu.local_ptr(sQT)), tl.trans(kt))
            s = tl.dot(q0, tl.trans(k0), s)
            s = tl.dot(q1, tl.trans(k1), s)
            cols = tl.arange(0, BK)
            if g * BK + BK <= ln:
                s = s * sm_scale_log2
            else:
                s = tl.where(
                    (g * BK + cols < ln)[None, :], s * sm_scale_log2, float("-inf")
                )
            if NS == 1:
                if r >= 1:
                    _dws_wait_first_bar(sfree)
            tl.store(tle_gpu.local_ptr(sS.slot(r % NS)), s)
            _dws_arrive_bar_slot(ready, r % 2)
            if prev_blk:
                _dws_wait_bar_slot(free, (r - 1) % 2)
            else:
                _dws_wait_first_bar(qkbar)
            prev_blk = True
            r += 1
            issued = 0
            d = g + 2
            if d < nblk:
                _dws_gather_kv_pg(
                    kv,
                    tl.load(t_row + d),
                    d,
                    ln,
                    sK0,
                    sK1,
                    sKT,
                    p + 2,
                    stride_kvn,
                    BK,
                    BD,
                    TD,
                )
                issued += 1
            elif has_next:
                if d == nblk:
                    _dws_gather_q(
                        q,
                        n_tok,
                        n_h0,
                        sK0,
                        sK1,
                        sKT,
                        p + 2,
                        stride_qm,
                        stride_qh,
                        BH,
                        BK,
                        BD,
                        NKV,
                        TD,
                    )
                else:
                    _dws_gather_kv_pg(
                        kv,
                        tl.load(n_row + 0),
                        0,
                        n_len,
                        sK0,
                        sK1,
                        sKT,
                        p + 2,
                        stride_kvn,
                        BK,
                        BD,
                        TD,
                    )
                issued += 1
            p += 1
        tok, h0, lo, ln, nblk = n_tok, n_h0, n_lo, n_ln, n_nblk
        t_row = n_row
    if prev_blk:
        _dws_wait_bar_slot(free, (r - 1) % 2)
    _dws_cp_drain()


@triton.jit
def _dws_pv_group(
    sK0,
    sK1,
    sS,
    ready,
    free,
    sfree,
    topk_length,
    output,
    max_logits,
    lse,
    attn_sink,
    o_part,
    ml_part,
    pid,
    grid,
    n_my,
    TOPK,
    nsplit,
    chunk,
    stride_om,
    stride_oh,
    stride_mm,
    stride_lm,
    NHB: tl.constexpr,
    HAVE_TOPK_LENGTH: tl.constexpr,
    HAVE_ATTN_SINK: tl.constexpr,
    PARTIAL: tl.constexpr,
    HQ: tl.constexpr,
    BH: tl.constexpr,
    BK: tl.constexpr,
    BD: tl.constexpr,
    NKV: tl.constexpr,
    NS: tl.constexpr,
    M_FLOOR: tl.constexpr,
    RESCALE_THR: tl.constexpr,
):
    """Per key block: wait READY, read S, online softmax with lazy rescaling,
    O += P V from the block's KV slot, arrive FREE. Writes O, max_logits and lse
    (a partial with PARTIAL) per item."""
    HB: tl.constexpr = BD // 2
    offs_h = tl.arange(0, BH)
    r = 0
    pos = 0
    for k in range(n_my):
        tok, h0, split, lo, ln, nblk = _dws_item_of(
            k,
            pid,
            grid,
            n_my,
            topk_length,
            TOPK,
            nsplit,
            chunk,
            NHB,
            BH,
            BK,
            HAVE_TOPK_LENGTH,
        )
        pos += 1  # the item's Q position
        m_i = tl.full([BH], M_FLOOR, dtype=tl.float32)  # reference max of P
        # true max (max_logits) per row and key residue mod 4, reduced per item
        m_max = tl.full([BH, 4], M_FLOOR, dtype=tl.float32)
        l_i = tl.zeros([BH], dtype=tl.float32)
        # O (BH x 512) as four BH x 128 accumulators: smaller dot tiles
        acc0 = tl.zeros([BH, HB], dtype=tl.float32)
        acc1 = tl.zeros([BH, HB], dtype=tl.float32)
        acc2 = tl.zeros([BH, HB], dtype=tl.float32)
        acc3 = tl.zeros([BH, HB], dtype=tl.float32)
        for j in range(nblk):
            rr = r + j
            slot = (pos + j) % NKV
            _dws_wait_bar_slot(ready, rr % 2)
            s = tl.load(tle_gpu.local_ptr(sS.slot(rr % NS)))
            if NS == 1:
                if (k + 1 < n_my) | (j + 1 < nblk):
                    tle_gpu.barrier_arrive(sfree[0])
            pb, m_i, m_max, l_i, acc0, acc1, acc2, acc3 = _dws_softmax_step(
                s, m_i, m_max, l_i, acc0, acc1, acc2, acc3, BH, BK, NS, RESCALE_THR
            )
            acc0 = _dws_pv_dot(pb, sK0.slot(slot), 0, acc0, BD)
            acc1 = _dws_pv_dot(pb, sK0.slot(slot), HB, acc1, BD)
            acc2 = _dws_pv_dot(pb, sK1.slot(slot), 0, acc2, BD)
            acc3 = _dws_pv_dot(pb, sK1.slot(slot), HB, acc3, BD)
            _dws_arrive_bar_slot(free, rr % 2)
        pos += nblk
        r += nblk
        _dws_store_item(
            tok,
            h0,
            split,
            offs_h,
            m_i,
            m_max,
            l_i,
            acc0,
            acc1,
            acc2,
            acc3,
            output,
            max_logits,
            lse,
            attn_sink,
            o_part,
            ml_part,
            nsplit,
            stride_om,
            stride_oh,
            stride_mm,
            stride_lm,
            HAVE_ATTN_SINK,
            PARTIAL,
            HQ,
            BD,
            NS,
        )


@triton.jit
def _dws_kernel(
    q,
    kv,
    indices,
    attn_sink,
    topk_length,
    sm_scale_log2,
    output,
    max_logits,
    lse,
    o_part,
    ml_part,
    stride_qm,
    stride_qh,
    stride_kvn,
    stride_tm,
    stride_om,
    stride_oh,
    stride_mm,
    stride_lm,
    SKV,
    TOPK,
    n_items,
    nsplit,
    chunk,
    HQ: tl.constexpr,
    DQK: tl.constexpr,
    HAVE_ATTN_SINK: tl.constexpr,
    HAVE_TOPK_LENGTH: tl.constexpr,
    PARTIAL: tl.constexpr,
    BK: tl.constexpr,
    M_FLOOR: tl.constexpr,
    RESCALE_THR: tl.constexpr,
    QK_WARPS: tl.constexpr,
    PV_WARPS: tl.constexpr,
    KV_I64: tl.constexpr,
    BH: tl.constexpr,
):
    """Persistent CTA: work items pid, pid + grid, ... (see the module docstring).
    Shared memory: KV ring sK0 / sK1 (dims 0 .. 255 / 256 .. 511), K-tail ring
    sKT and Q tail sQT (DQK = 576), scores sS and Q tail sQT staging."""
    BD: tl.constexpr = 256
    NKV: tl.constexpr = 3  # KV ring
    NIDX: tl.constexpr = 8  # index ring
    TD: tl.constexpr = DQK - 2 * BD
    # S slots: 2, or 1 with the K tail (its room holds the Q tail; the QK group
    # then waits until the PV group has read S)
    NS: tl.constexpr = 1 if TD > 0 else 2
    TDA: tl.constexpr = TD if TD > 0 else 16  # placeholders without a tail
    NHB: tl.constexpr = HQ // BH
    pid = tl.program_id(0)
    grid = tl.num_programs(0)
    n_my = tl.cdiv(n_items - pid, grid)
    sK0 = tle_gpu.alloc(
        [NKV, BK, BD],
        dtype=tl.bfloat16,
        layout=_dws_ring_layout(8, 16),
        scope=tle_gpu.smem,
    )
    sK1 = tle_gpu.alloc(
        [NKV, BK, BD],
        dtype=tl.bfloat16,
        layout=_dws_ring_layout(8, 16),
        scope=tle_gpu.smem,
    )
    sS = tle_gpu.alloc(
        [NS, BH, BK],
        dtype=tl.float32,
        layout=_dws_ring_layout(4, 8),
        scope=tle_gpu.smem,
    )
    sKT = tle_gpu.alloc(
        [2, BK, TDA],
        dtype=tl.bfloat16,
        layout=_dws_ring_layout(8, 8),
        scope=tle_gpu.smem,
    )
    sQT = tle_gpu.alloc(
        [BH, TDA],
        dtype=tl.bfloat16,
        layout=_dws_tile_layout(8, 8),
        scope=tle_gpu.smem,
    )
    NTHR: tl.constexpr = (QK_WARPS + PV_WARPS) * 32
    ready = tle_gpu.alloc_barriers(2, arrive_count=NTHR)
    free = tle_gpu.alloc_barriers(2, arrive_count=NTHR)
    qkbar = tle_gpu.alloc_barriers(1, arrive_count=QK_WARPS * 32)
    sfree = tle_gpu.alloc_barriers(1, arrive_count=NTHR)
    tle_gpu.warp_specialize(
        [
            (
                _dws_qk_group,
                (
                    q,
                    kv,
                    indices,
                    topk_length,
                    sK0,
                    sK1,
                    sKT,
                    sQT,
                    sS,
                    ready,
                    free,
                    qkbar,
                    sfree,
                    pid,
                    grid,
                    n_my,
                    TOPK,
                    nsplit,
                    chunk,
                    SKV,
                    sm_scale_log2,
                    stride_qm,
                    stride_qh,
                    stride_kvn,
                    stride_tm,
                    NHB,
                    HAVE_TOPK_LENGTH,
                    BH,
                    BK,
                    BD,
                    NKV,
                    TD,
                    NIDX,
                    NS,
                    KV_I64,
                ),
            ),
            (
                _dws_pv_group,
                (
                    sK0,
                    sK1,
                    sS,
                    ready,
                    free,
                    sfree,
                    topk_length,
                    output,
                    max_logits,
                    lse,
                    attn_sink,
                    o_part,
                    ml_part,
                    pid,
                    grid,
                    n_my,
                    TOPK,
                    nsplit,
                    chunk,
                    stride_om,
                    stride_oh,
                    stride_mm,
                    stride_lm,
                    NHB,
                    HAVE_TOPK_LENGTH,
                    HAVE_ATTN_SINK,
                    PARTIAL,
                    HQ,
                    BH,
                    BK,
                    BD,
                    NKV,
                    NS,
                    M_FLOOR,
                    RESCALE_THR,
                ),
            ),
        ],
        [PV_WARPS],
        [256],  # requested registers of the PV group; PPU ignores them
    )


@triton.jit
def _dws_combine_kernel(
    o_part,
    ml_part,
    attn_sink,
    output,
    max_logits,
    lse,
    stride_om,
    stride_oh,
    stride_mm,
    stride_lm,
    HQ: tl.constexpr,
    DV: tl.constexpr,
    NSPLIT: tl.constexpr,
    HAVE_ATTN_SINK: tl.constexpr,
    BHC: tl.constexpr,
):
    """Merge the NSPLIT partials of BHC heads of one query token."""
    NHG: tl.constexpr = HQ // BHC
    LN2: tl.constexpr = 0.6931471805599453
    pid = tl.program_id(0)
    tok = (pid // NHG).to(tl.int64)
    offs_h = (pid % NHG) * BHC + tl.arange(0, BHC)
    offs_d = tl.arange(0, DV)

    m_max = tl.full([BHC], float("-inf"), dtype=tl.float32)
    for s in tl.static_range(NSPLIT):
        prow = (tok * NSPLIT + s) * HQ + offs_h
        l_s = tl.load(ml_part + prow * 2 + 1)
        m_s = tl.load(ml_part + prow * 2)
        m_max = tl.maximum(m_max, tl.where(l_s > 0, m_s, float("-inf")))
    m_ref = tl.where(m_max == float("-inf"), 0.0, m_max)

    total = tl.zeros([BHC], dtype=tl.float32)
    acc = tl.zeros([BHC, DV], dtype=tl.float32)
    for s in tl.static_range(NSPLIT):
        prow = (tok * NSPLIT + s) * HQ + offs_h
        l_s = tl.load(ml_part + prow * 2 + 1)
        m_s = tl.load(ml_part + prow * 2)
        w = tl.where(l_s > 0, l_s * tl.math.exp2(m_s - m_ref), 0.0)
        total += w
        acc += w[:, None] * tl.load(o_part + prow[:, None] * DV + offs_d[None, :])

    row_valid = total > 0
    lse_i = (m_ref + tl.math.log2(total)) * LN2
    factor = tl.where(row_valid, 1.0 / total, 0.0)
    if HAVE_ATTN_SINK:
        sink = tl.load(attn_sink + offs_h)
        factor = tl.where(row_valid, factor / (1.0 + tl.math.exp(sink - lse_i)), 0.0)
    tl.store(
        max_logits + tok * stride_mm + offs_h,
        tl.where(row_valid, m_max * LN2, float("-inf")),
    )
    tl.store(lse + tok * stride_lm + offs_h, tl.where(row_valid, lse_i, float("inf")))
    tl.store(
        output + tok * stride_om + offs_h[:, None] * stride_oh + offs_d[None, :],
        (acc * factor[:, None]).to(tl.bfloat16),
    )


_DWS_M_FLOOR = -1.0e30
_DWS_RESCALE_THR = 2.0
_DWS_BLOCK_K = 64
_DWS_GROUP_WARPS = 8
_DWS_MAX_SPLIT = 16
_DWS_COMBINE_HEADS = 8
_DWS_ITEM_US = {
    (512, 64): 3.1,
    (512, 32): 1.9,
    (512, 16): 1.2,
    (576, 64): 3.5,
    (576, 32): 2.4,
    (576, 16): 1.3,
}
_DWS_BLOCK_US = {
    (512, 64): 2.09,
    (512, 32): 1.51,
    (512, 16): 1.33,
    (576, 64): 2.25,
    (576, 32): 1.61,
    (576, 16): 1.45,
}
_DWS_FILL_US = {
    (512, 64): 4.3,
    (512, 32): 4.0,
    (512, 16): 3.9,
    (576, 64): 4.7,
    (576, 32): 4.3,
    (576, 16): 4.2,
}
_DWS_COMBINE_US = 3.5
_DWS_COMBINE_ROW_US = 0.046 / 64


def _dws_dense_plan(sq, hq, dqk, topk, n_sm):
    nblk = max(1, triton.cdiv(topk, _DWS_BLOCK_K))
    best = None
    for bh in (64, 32, 16):
        key = (dqk, bh)
        for nsplit in range(1, min(nblk, _DWS_MAX_SPLIT) + 1):
            chunk = triton.cdiv(nblk, nsplit)
            if triton.cdiv(nblk, chunk) != nsplit:
                continue
            per_cta = triton.cdiv(sq * nsplit * (hq // bh), n_sm)
            cost = _DWS_FILL_US[key] + per_cta * (
                _DWS_ITEM_US[key] + chunk * _DWS_BLOCK_US[key]
            )
            if nsplit > 1:
                cost += _DWS_COMBINE_US + _DWS_COMBINE_ROW_US * sq * nsplit * hq
            if best is None or cost < best[0]:
                best = (cost, nsplit, chunk, bh)
    return best[1:]


def _dws_has_ws_api() -> bool:
    if not _HAS_TLE or tle_gpu is None:
        return False
    return all(
        hasattr(tle_gpu, name)
        for name in (
            "warp_specialize",
            "alloc_barriers",
            "barrier_wait",
            "barrier_arrive",
            "alloc",
            "copy",
            "local_ptr",
        )
    )


def _launch_flash_mla_dws(
    q_c,
    blocked_k_c,
    block_table_c,
    cache_seqlens_c,
    sm_scale,
    o,
    batch_size,
    h_q,
    dv,
    max_seqlen_pad,
):
    n_sm = 20
    nsplit, chunk, bh = _dws_dense_plan(
        batch_size, h_q, q_c.shape[-1], max_seqlen_pad, n_sm
    )
    n_items = batch_size * nsplit * (h_q // bh)
    part_rows = batch_size * nsplit * h_q
    if nsplit > 1:
        o_part = torch.empty((part_rows, dv), dtype=torch.float32, device=q_c.device)
        ml_part = torch.empty((part_rows, 2), dtype=torch.float32, device=q_c.device)
    else:
        o_part = ml_part = o
    dummy_ml = torch.empty((batch_size * h_q,), dtype=torch.float32, device=q_c.device)
    skv = blocked_k_c.shape[0]
    stride_om = o.stride(0)
    stride_oh = o.stride(1)
    with torch_device_fn.device(q_c.device):
        _dws_kernel[(min(n_items, n_sm),)](
            q_c,
            blocked_k_c,
            block_table_c,
            o,
            cache_seqlens_c,
            sm_scale * 1.4426950408889634,
            o,
            dummy_ml,
            dummy_ml,
            o_part,
            ml_part,
            q_c.stride(0),
            q_c.stride(1),
            blocked_k_c.stride(0),
            block_table_c.stride(0),
            stride_om,
            stride_oh,
            h_q,
            h_q,
            skv,
            max_seqlen_pad,
            n_items,
            nsplit,
            chunk,
            HQ=h_q,
            DQK=q_c.shape[-1],
            HAVE_ATTN_SINK=False,
            HAVE_TOPK_LENGTH=True,
            PARTIAL=nsplit > 1,
            BK=_DWS_BLOCK_K,
            M_FLOOR=_DWS_M_FLOOR,
            RESCALE_THR=_DWS_RESCALE_THR,
            QK_WARPS=_DWS_GROUP_WARPS,
            PV_WARPS=_DWS_GROUP_WARPS,
            KV_I64=blocked_k_c.numel() >= 2**31,
            BH=bh,
            num_warps=_DWS_GROUP_WARPS,
            num_stages=1,
        )
        if nsplit > 1:
            _dws_combine_kernel[(batch_size * (h_q // _DWS_COMBINE_HEADS),)](
                o_part,
                ml_part,
                o,
                o,
                dummy_ml,
                dummy_ml,
                stride_om,
                stride_oh,
                h_q,
                h_q,
                HQ=h_q,
                DV=dv,
                NSPLIT=nsplit,
                HAVE_ATTN_SINK=False,
                BHC=_DWS_COMBINE_HEADS,
                num_warps=8,
                num_stages=1,
            )
    return o


def flash_mla(
    q,
    block_table,
    blocked_k,
    max_seqlen_pad,
    block_size,
    b,
    s_q,
    cache_seqlens,
    h_q,
    h_kv,
    d,
    dv,
    causal,
):
    logger.debug("GEMS_THEAD FLASH_MLA")
    is_bf16 = q.dtype == torch.bfloat16 and blocked_k.dtype == torch.bfloat16
    use_direct = (
        not _force_triton_flash_mla()
        and is_bf16
        and _nn_supported(block_size, dv, d, h_q, s_q=s_q, h_kv=h_kv, causal=causal)
    )

    if use_direct:
        (
            batch_size,
            _,
            _,
            _,
            q_c,
            blocked_k_c,
            block_table_c,
            cache_seqlens_c,
            sm_scale,
            o,
        ) = prepare_flash_mla_decode(
            q,
            block_table,
            blocked_k,
            b,
            s_q,
            cache_seqlens,
            h_q,
            h_kv,
            d,
            dv,
            causal,
            require_single_token=True,
            backend_tag="thead",
        )
        if (
            not torch.cuda.is_current_stream_capturing()
            and _dws_has_ws_api()
            and q_c.data_ptr() % 16 == 0
            and blocked_k_c.data_ptr() % 16 == 0
        ):
            _launch_flash_mla_dws(
                q_c,
                blocked_k_c,
                block_table_c,
                cache_seqlens_c,
                sm_scale,
                o,
                batch_size,
                h_q,
                dv,
                max_seqlen_pad,
            )
        else:
            _launch_flash_mla_tle_bf16(
                q_c,
                blocked_k_c,
                block_table_c,
                cache_seqlens_c,
                sm_scale,
                o,
                batch_size,
                h_q,
            )
        return o.view([batch_size, s_q, h_q, dv])

    return flash_mla_generic(
        q,
        block_table,
        blocked_k,
        max_seqlen_pad,
        block_size,
        b,
        s_q,
        cache_seqlens,
        h_q,
        h_kv,
        d,
        dv,
        causal,
    )
