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

"""Sparse MLA prefill (flash_mla_sparse_fwd) for HCU.

Same ABI and semantics as ``flaggems_vllm.ops.flashmla_sparse``. gfx938 has no
warp specialization (the backend's lowering is gated to gfx946), no TMA and no
global-to-LDS direct loads, so this is a plain single-stage kernel shaped by
what BW1101 (64 CU, 64 KiB LDS, 256 VGPR/thread, wave64,
``mmac_f32_16x16x16bf16``) allows:

* One work item owns ``BH`` heads of one query token, so every gathered KV row
  feeds ``BH`` heads of both GEMMs. ``BH=64`` is the largest value the MFMA tile
  splits evenly over 4 waves; splitting heads or the value dimension would
  duplicate the gather.
* ``Q`` and the f32 accumulator take 192 of the 256 VGPRs per thread. The rest
  of the KV pipeline lives in ``DV // BD`` chunks of whole rows: wide loads for
  bandwidth, small live tiles for LDS and registers. The tile cannot be made to
  fit, since QK and PV consume it in different layouts (see
  ``BLOCK_K_BY_DQK``).
* The accumulator is rescaled on a fixed cadence rather than on a data-dependent
  gate, which removes a [BH, DV] multiply from almost every iteration. The
  result is the exact online softmax, not an approximation.
* Few query tokens are spread over the CUs by splitting TOPK; the partial
  results are recombined by a second kernel.

On gfx936 (BW1000) ``flash_mla_sparse_fwd`` dispatches to
the gfx936 kernel (``_run_bf16_sparse``); every other architecture runs the
kernel below.
"""
import collections
import functools
import logging
import math
import os
import struct
import sys
from types import BuiltinFunctionType
from typing import NamedTuple, Optional, Tuple

import torch
import triton
import triton.language as tl

from flaggems_vllm.runtime import torch_device_fn
from flaggems_vllm.utils import has_triton_tle, libentry

logger = logging.getLogger(__name__)

__all__ = ["flash_mla_sparse_fwd"]

try:
    from triton import knobs
except ImportError:
    knobs = None

# Only the LDS path needs TLE; the register kernel works on plain Triton.
_TLE_PRIMITIVES = ("gpu.alloc", "gpu.copy", "gpu.local_ptr")
if has_triton_tle(3, 6, 0):
    try:
        import triton.experimental.tle as tle_api

        HAS_TLE = bool(tle_api.is_tle_supported(_TLE_PRIMITIVES))
        tle = tle_api.language if HAS_TLE else None
    except (ImportError, AttributeError):
        tle = None
        HAS_TLE = False
else:
    tle = None
    HAS_TLE = False

LOG2E = 1.4426950408889634
LN2 = tl.constexpr(0.6931471805599453)
# Finite, so a fully masked block yields no NaN from exp2 without extra selects.
M_FLOOR = tl.constexpr(-1.0e30)
# Above this a row's sum has left f32 headroom and the work item is swept again.
L_LIMIT = tl.constexpr(1.0e19)

BLOCK_H = 64
# At DQK=576 the extra pe columns make the per-iteration cost dominate, so it
# uses a wider key block than DQK=512.
BLOCK_K_BY_DQK = {512: 32, 576: 64}
# TOPK in one block peels the loop and stops spilling.
BLOCK_K_SINGLE = 128
BLOCK_D = 128
# A 32 KiB single-block tile leaves room for only two work groups per CU;
# 64 leaves room for more. The multi-block path pays for the extra chunks on
# every iteration.
BLOCK_D_SINGLE = 64
_NUM_WARPS = 4
# Above 4 the accumulator no longer fits 256 VGPRs and spills return; three is
# used on the DQK=512 multi-block path only.
_WAVES_PER_EU = 3
# One wave is best for the peeled body under the short LDS latency assumption.
_WAVES_SINGLE = 1
_NUM_STAGES = 1
# Detecting a growing max costs a cross-wave reduction and an s_barrier per
# iteration, so rescale on a fixed cadence. m_ref lags but m_i still tracks the
# exact running max, and the epilogue divides the lag back out. A power of two,
# since the loop tests the counter against `RESCALE_PERIOD - 1` with a mask.
RESCALE_PERIOD = 32
# Read the KV tile twice - transposed for QK, natural for PV - rather than
# transposing it in registers, which costs an LDS round trip on the critical
# path and forces the tile to spill. This only pays where the gather is not the
# constraint.
QK_TRANSPOSED = True
# Register-limited to 3 work groups per CU, but each split costs a [HQ, DV] f32
# partial; target two CTAs per CU.
_CTAS_PER_CU = 2
# The combine kernel unrolls over the splits.
_MAX_SPLIT = 16
# Below this many key blocks per token the combine launch costs more host time
# than the split saves on the device.
_MIN_SPLIT_BLOCKS = 4
# Splitting fills the gap between live work items and the occupancy target; half
# full is the cutoff.
_MIN_SPLIT_GAIN = 2
# Short rows give up the peeled body too, so require a larger gain before
# splitting.
_SHORT_SPLIT_GAIN = 16


@triton.jit
def _hcu_sparse_mla_fwd_kernel(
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
    nsplit,
    chunk,
    HQ: tl.constexpr,
    DQK: tl.constexpr,
    HAVE_ATTN_SINK: tl.constexpr,
    HAVE_TOPK_LENGTH: tl.constexpr,
    PARTIAL: tl.constexpr,
    BH: tl.constexpr,
    BK: tl.constexpr,
    BD: tl.constexpr,
    DV: tl.constexpr,
    RESCALE_PERIOD: tl.constexpr,
    QK_TRANSPOSED: tl.constexpr,
    SINGLE_BLOCK: tl.constexpr = False,
):
    """One work item: BH heads of one query token over `chunk` key blocks."""
    NHB: tl.constexpr = HQ // BH
    NBD: tl.constexpr = DV // BD
    offs_h = tl.arange(0, BH)
    offs_d = tl.arange(0, BD)
    offs_t = tl.arange(0, BK)

    item = tl.program_id(0)
    hb = item % NHB
    ts = item // NHB
    split = ts % nsplit
    tok = (ts // nsplit).to(tl.int64)
    h0 = hb * BH

    q_ptr = q + tok * stride_qm + (h0 + offs_h)[:, None] * stride_qh
    qs = ()
    for c in tl.static_range(NBD):
        qs = qs + (tl.load(q_ptr + c * BD + offs_d[None, :]),)
    if DQK == 576:
        offs_td = tl.arange(0, 64)
        qt = tl.load(q_ptr + DV + offs_td[None, :])

    if HAVE_TOPK_LENGTH:
        topk_len = tl.minimum(tl.maximum(tl.load(topk_length + tok), 0), TOPK)
    else:
        topk_len = TOPK
    lo = split * chunk
    if SINGLE_BLOCK:
        # Keep the one-block loop bounds static so the body is peeled even when
        # topk_length is a runtime tensor; a runtime `hi` emits a real loop
        # around the peeled body.
        hi = 1
    else:
        hi = tl.minimum(lo + chunk, tl.cdiv(topk_len, BK))

    # online softmax in log2 units; m_ref is what the accumulator is carried
    # against, and equals m_i when the rescale period is 0.
    m_i = tl.full([BH], M_FLOOR, dtype=tl.float32)
    m_ref = tl.full([BH], M_FLOOR, dtype=tl.float32)
    l_i = tl.zeros([BH], dtype=tl.float32)
    accs = ()
    for _c in tl.static_range(NBD):
        accs = accs + (tl.zeros([BH, BD], dtype=tl.float32),)
    t_base = indices + tok * stride_tm

    if RESCALE_PERIOD == 0:
        # Single block: the loop is peeled, so accs and l_i are still zero on
        # entry and the softmax is exact with nothing to renormalise.
        for ck in range(lo, hi):
            t_offs = ck * BK + offs_t
            ids = tl.load(t_base + t_offs, mask=t_offs < topk_len, other=-1)
            valid = (ids >= 0) & (ids < SKV)
            ids = tl.where(valid, ids, 0)
            kv_ptr = kv + ids[:, None].to(tl.int64) * stride_kvn

            # whole KV rows, one chunk per load: all NBD loads are issued before the
            # first dot, which is what gives the gather its memory-level parallelism
            if QK_TRANSPOSED:
                # Swapping the indices yields [BD, BK] straight from memory, so the
                # QK operand needs no transpose. PV reads the same bytes back below
                # in their natural order, from the lines this pass leaves in L1/L2.
                i64 = ids.to(tl.int64) * stride_kvn
                base_t = kv + i64[None, :]
                ks = ()
                for c in tl.static_range(NBD):
                    ks = ks + (tl.load(base_t + c * BD + offs_d[:, None]),)
                s = tl.dot(qs[0], ks[0])
                for c in tl.static_range(1, NBD):
                    s = tl.dot(qs[c], ks[c], s)
                if DQK == 576:
                    kt = tl.load(kv_ptr + DV + offs_td[None, :])
                    s = tl.dot(qt, tl.trans(kt), s)
            else:
                ks = ()
                for c in tl.static_range(NBD):
                    ks = ks + (tl.load(kv_ptr + c * BD + offs_d[None, :]),)

                s = tl.dot(qs[0], tl.trans(ks[0]))
                for c in tl.static_range(1, NBD):
                    s = tl.dot(qs[c], tl.trans(ks[c]), s)
                if DQK == 576:
                    kt = tl.load(kv_ptr + DV + offs_td[None, :])
                    s = tl.dot(qt, tl.trans(kt), s)
            s = tl.where(valid[None, :], s * sm_scale_log2, float("-inf"))

            blk_max = tl.max(s, axis=1)
            m_i = tl.maximum(m_i, blk_max)
            m_ref = m_i
            # m_ref is m_i here; naming it would keep a second copy live.
            p = tl.math.exp2(s - m_i[:, None])
            l_i += tl.sum(p, axis=1)
            pb = p.to(tl.bfloat16)
            if QK_TRANSPOSED:
                # PV wants the natural [BK, BD]; re-read it. The first pass left it
                # in L1/L2, so this is a hit rather than a second trip to DRAM.
                pvp = kv + i64[:, None] + offs_d[None, :]
                updated = ()
                for c in tl.static_range(NBD):
                    updated = updated + (tl.dot(pb, tl.load(pvp + c * BD), accs[c]),)
            else:
                updated = ()
                for c in tl.static_range(NBD):
                    updated = updated + (tl.dot(pb, ks[c], accs[c]),)
            accs = updated
    else:
        # Multi-block. The fixed-period rescale normally keeps l_i inside f32. If
        # a row's running max jumped far enough within one period to overflow it,
        # sweep the work item once more with a rescale on every block (cad == 0).
        # The body repeats the one above instead of sharing it so the loop stays
        # statically peeled. `again` is uniform and false for any input that
        # stays in range.
        cad = RESCALE_PERIOD - 1
        again = True
        while again:
            for ck in range(lo, hi):
                t_offs = ck * BK + offs_t
                ids = tl.load(t_base + t_offs, mask=t_offs < topk_len, other=-1)
                valid = (ids >= 0) & (ids < SKV)
                ids = tl.where(valid, ids, 0)
                kv_ptr = kv + ids[:, None].to(tl.int64) * stride_kvn

                # KV gather and both dots as in the single-block body.
                if QK_TRANSPOSED:
                    i64 = ids.to(tl.int64) * stride_kvn
                    base_t = kv + i64[None, :]
                    ks = ()
                    for c in tl.static_range(NBD):
                        ks = ks + (tl.load(base_t + c * BD + offs_d[:, None]),)
                    s = tl.dot(qs[0], ks[0])
                    for c in tl.static_range(1, NBD):
                        s = tl.dot(qs[c], ks[c], s)
                    if DQK == 576:
                        kt = tl.load(kv_ptr + DV + offs_td[None, :])
                        s = tl.dot(qt, tl.trans(kt), s)
                else:
                    ks = ()
                    for c in tl.static_range(NBD):
                        ks = ks + (tl.load(kv_ptr + c * BD + offs_d[None, :]),)

                    s = tl.dot(qs[0], tl.trans(ks[0]))
                    for c in tl.static_range(1, NBD):
                        s = tl.dot(qs[c], tl.trans(ks[c]), s)
                    if DQK == 576:
                        kt = tl.load(kv_ptr + DV + offs_td[None, :])
                        s = tl.dot(qt, tl.trans(kt), s)
                s = tl.where(valid[None, :], s * sm_scale_log2, float("-inf"))

                # Rescale on a fixed cadence rather than on a data-dependent gate. m_i
                # stays the exact running max and what max_logits reports; the
                # accumulator and l_i ride on m_ref, which may trail it by up to
                # RESCALE_PERIOD blocks, so p is up to 2^period larger than exact -
                # well inside f32 range, and the epilogue divides it back out.
                blk_max = tl.max(s, axis=1)
                m_i = tl.maximum(m_i, blk_max)
                # A work item whose first block has no valid index has no
                # accumulator or sum to rescale yet. Adopt the first finite max
                # instead of keeping m_ref at M_FLOOR, where exp2(s - m_ref)
                # overflows on the next block.
                m_ref = tl.where(m_ref <= M_FLOOR * 0.5, m_i, m_ref)
                # Counted from the work item's first block, so a split never starts
                # with m_ref at M_FLOOR and overflows. The last block always
                # rescales, so that p is cast to bf16 against the exact max.
                if (((ck - lo) & cad) == 0) | (ck == hi - 1):
                    alpha = tl.math.exp2(m_ref - m_i)
                    l_i = l_i * alpha
                    rescaled = ()
                    for c in tl.static_range(NBD):
                        rescaled = rescaled + (accs[c] * alpha[:, None],)
                    accs = rescaled
                    m_ref = m_i

                p = tl.math.exp2(s - m_ref[:, None])
                l_i += tl.sum(p, axis=1)
                pb = p.to(tl.bfloat16)
                if QK_TRANSPOSED:
                    pvp = kv + i64[:, None] + offs_d[None, :]
                    updated = ()
                    for c in tl.static_range(NBD):
                        updated = updated + (
                            tl.dot(pb, tl.load(pvp + c * BD), accs[c]),
                        )
                else:
                    updated = ()
                    for c in tl.static_range(NBD):
                        updated = updated + (tl.dot(pb, ks[c], accs[c]),)
                accs = updated
            again = False
            if cad != 0:
                again = tl.max((~(l_i <= L_LIMIT)).to(tl.int32), axis=0) > 0
                if again:
                    cad = 0
                    m_i = tl.full([BH], M_FLOOR, dtype=tl.float32)
                    m_ref = tl.full([BH], M_FLOOR, dtype=tl.float32)
                    l_i = tl.zeros([BH], dtype=tl.float32)
                    fresh = ()
                    for _c in tl.static_range(NBD):
                        fresh = fresh + (tl.zeros([BH, BD], dtype=tl.float32),)
                    accs = fresh

    row_valid = l_i > 0
    inv_l = tl.where(row_valid, 1.0 / l_i, 0.0)
    if PARTIAL:
        # partial of (token, split): normalized O, (max, sum) in log2 units
        prow = (tok * nsplit + split) * HQ + h0 + offs_h
        op_ptr = o_part + prow[:, None] * DV
        for c in tl.static_range(NBD):
            tl.store(op_ptr + c * BD + offs_d[None, :], accs[c] * inv_l[:, None])
        # The combiner assumes acc and the sum share one max, so hand it m_ref.
        # With the period at 0 the two are the same tensor, and naming m_ref
        # here would keep a second copy alive across the whole kernel.
        tl.store(ml_part + prow * 2, m_ref if RESCALE_PERIOD > 0 else m_i)
        tl.store(ml_part + prow * 2 + 1, l_i)
    else:
        lse_i = (m_i + tl.math.log2(l_i)) * LN2
        factor = inv_l
        if HAVE_ATTN_SINK:
            sink = tl.load(attn_sink + h0 + offs_h)
            # no valid key: lse_i = -inf, sink - lse_i is NaN for sink = -inf
            factor = tl.where(
                row_valid, factor / (1.0 + tl.math.exp(sink - lse_i)), 0.0
            )
        tl.store(
            max_logits + tok * stride_mm + h0 + offs_h,
            tl.where(row_valid, m_i * LN2, float("-inf")),
        )
        tl.store(
            lse + tok * stride_lm + h0 + offs_h,
            tl.where(row_valid, lse_i, float("inf")),
        )
        o_ptr = output + tok * stride_om + (h0 + offs_h)[:, None] * stride_oh
        for c in tl.static_range(NBD):
            tl.store(
                o_ptr + c * BD + offs_d[None, :],
                (accs[c] * factor[:, None]).to(tl.bfloat16),
            )


@triton.jit
def _hcu_sparse_mla_lds_fwd(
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
    nsplit,
    chunk,
    HQ: tl.constexpr,
    DQK: tl.constexpr,
    HAVE_ATTN_SINK: tl.constexpr,
    HAVE_TOPK_LENGTH: tl.constexpr,
    PARTIAL: tl.constexpr,
    BH: tl.constexpr,
    BK: tl.constexpr,
    BD: tl.constexpr,
    DV: tl.constexpr,
    RESCALE_PERIOD: tl.constexpr,
):
    """`_hcu_sparse_mla_fwd_kernel` with the KV tile staged in LDS.

    The rows are gathered once into LDS, read transposed for QK and in their
    natural order for PV, instead of being gathered twice from memory.
    """
    NHB: tl.constexpr = HQ // BH
    NBD: tl.constexpr = DV // BD
    offs_h = tl.arange(0, BH)
    offs_d = tl.arange(0, BD)
    offs_t = tl.arange(0, BK)
    item = tl.program_id(0)
    hb = item % NHB
    ts = item // NHB
    split = ts % nsplit
    tok = (ts // nsplit).to(tl.int64)
    h0 = hb * BH
    q_ptr = q + tok * stride_qm + (h0 + offs_h)[:, None] * stride_qh
    qs = ()
    for c in tl.static_range(NBD):
        qs = qs + (tl.load(q_ptr + c * BD + offs_d[None, :]),)
    if HAVE_TOPK_LENGTH:
        topk_len = tl.minimum(tl.maximum(tl.load(topk_length + tok), 0), TOPK)
    else:
        topk_len = TOPK
    lo = split * chunk
    hi = tl.minimum(lo + chunk, tl.cdiv(topk_len, BK))
    m_i = tl.full([BH], M_FLOOR, dtype=tl.float32)
    m_ref = tl.full([BH], M_FLOOR, dtype=tl.float32)
    l_i = tl.zeros([BH], dtype=tl.float32)
    accs = ()
    for _c in tl.static_range(NBD):
        accs = accs + (tl.zeros([BH, BD], dtype=tl.float32),)
    t_base = indices + tok * stride_tm
    bufs = ()
    for _c in tl.static_range(NBD):
        bufs = bufs + (
            tle.gpu.alloc(
                [BK, BD],
                dtype=tl.bfloat16,
                layout=None,
                scope=tle.gpu.smem,
                nv_mma_shared_layout=False,
            ),
        )
    cad = RESCALE_PERIOD - 1 if RESCALE_PERIOD > 0 else 0
    again = True
    while again:
        # Unrolling the key-block loop twice keeps the addressing live across
        # iterations; it costs three spill slots.
        for ck in tl.range(lo, hi, loop_unroll_factor=2):
            t_offs = ck * BK + offs_t
            ids = tl.load(t_base + t_offs, mask=t_offs < topk_len, other=-1)
            valid = (ids >= 0) & (ids < SKV)
            ids = tl.where(valid, ids, 0)
            kv_ptr = kv + ids[:, None].to(tl.int64) * stride_kvn
            for c in tl.static_range(NBD):
                tle.gpu.copy(
                    kv_ptr + c * BD + offs_d[None, :],
                    bufs[c],
                    [BK, BD],
                    is_async=True,
                )
            tle.gpu.async_commit_group()
            tle.gpu.async_wait_group(0)
            tl.debug_barrier()
            # Two independent key chains over the column chunks, summed after the
            # loop. Chaining every chunk's dot onto one accumulator makes the QK
            # mmacs a single serial dependency along K; two chains balance that
            # against register pressure.
            s0 = tl.zeros([BH, BK], dtype=tl.float32)
            s1 = tl.zeros([BH, BK], dtype=tl.float32)
            for c in tl.static_range(NBD):
                k = tl.trans(tl.load(tle.gpu.local_ptr(bufs[c])))
                if c % 2 == 0:
                    s0 = tl.dot(qs[c], k, s0)
                else:
                    s1 = tl.dot(qs[c], k, s1)
            s = s0 + s1
            s = tl.where(valid[None, :], s * sm_scale_log2, float("-inf"))
            blk_max = tl.max(s, axis=1)
            m_i = tl.maximum(m_i, blk_max)
            m_ref = tl.where(m_ref <= M_FLOOR * 0.5, m_i, m_ref)
            if (((ck - lo) & cad) == 0) | (ck == hi - 1):
                alpha = tl.math.exp2(m_ref - m_i)
                l_i = l_i * alpha
                rs = ()
                for c in tl.static_range(NBD):
                    rs = rs + (accs[c] * alpha[:, None],)
                accs = rs
                m_ref = m_i
            p = tl.math.exp2(s - m_ref[:, None])
            l_i += tl.sum(p, axis=1)
            pb = p.to(tl.bfloat16)
            upd = ()
            for c in tl.static_range(NBD):
                v = tl.load(tle.gpu.local_ptr(bufs[c]))
                upd = upd + (tl.dot(pb, v, accs[c]),)
            accs = upd
        again = False
        if cad != 0:
            again = tl.max((~(l_i <= L_LIMIT)).to(tl.int32), axis=0) > 0
            if again:
                cad = 0
                m_i = tl.full([BH], M_FLOOR, dtype=tl.float32)
                m_ref = tl.full([BH], M_FLOOR, dtype=tl.float32)
                l_i = tl.zeros([BH], dtype=tl.float32)
                fresh = ()
                for _c in tl.static_range(NBD):
                    fresh = fresh + (tl.zeros([BH, BD], dtype=tl.float32),)
                accs = fresh
    row_valid = l_i > 0
    inv_l = tl.where(row_valid, 1.0 / l_i, 0.0)
    if PARTIAL:
        prow = (tok * nsplit + split) * HQ + h0 + offs_h
        op_ptr = o_part + prow[:, None] * DV
        for c in tl.static_range(NBD):
            tl.store(op_ptr + c * BD + offs_d[None, :], accs[c] * inv_l[:, None])
        tl.store(ml_part + prow * 2, m_ref if RESCALE_PERIOD > 0 else m_i)
        tl.store(ml_part + prow * 2 + 1, l_i)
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
            tl.where(row_valid, m_i * LN2, float("-inf")),
        )
        tl.store(
            lse + tok * stride_lm + h0 + offs_h,
            tl.where(row_valid, lse_i, float("inf")),
        )
        o_ptr = output + tok * stride_om + (h0 + offs_h)[:, None] * stride_oh
        for c in tl.static_range(NBD):
            tl.store(
                o_ptr + c * BD + offs_d[None, :],
                (accs[c] * factor[:, None]).to(tl.bfloat16),
            )


@libentry()
@triton.jit
def _hcu_sparse_mla_combine_kernel(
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


# LibEntry caches compiled kernels by argument values, not by launch options.
_FWD_KERNEL = libentry()(_hcu_sparse_mla_fwd_kernel)
_LDS_FWD_KERNEL = libentry()(_hcu_sparse_mla_lds_fwd)


@functools.lru_cache(maxsize=None)
def _backend_launch_options(dqk: int, split: bool, single: bool) -> dict:
    """Backend-specific launch options, skipped on backends that lack them.

    ``kpack=2`` widens the per-lane K footprint of the MFMA operands; it pays
    off for the 512-wide rows but regresses the 576-wide ones, so it is selected
    per DQK.

    ``sched_latency`` makes the scheduler assume a longer LDS latency so it
    hoists the ds_reads of the PV operand away from the mmacs that consume them.
    The multi-block loop benefits from a deeper tier; the peeled single-block
    body has nothing to hide behind and prefers a shorter one.

    ``waves_per_eu_exact`` makes ``waves_per_eu`` pin the register budget; the
    allocator otherwise sizes for occupancy and spills.

    ``in_thread_transpose`` transposes the PV operand in registers before the
    local stores instead of reading it out of LDS two bytes at a time. Both are
    opt-in on gfx938 because they cost other kernels.
    """
    try:
        import importlib

        from triton.backends import backends
    except ImportError:
        return {}
    for backend in backends.values():
        module = importlib.import_module(backend.compiler.__module__)
        fields = getattr(
            getattr(module, "HIPOptions", None), "__dataclass_fields__", {}
        )
        if "schedule_hint" not in fields:
            continue
        # Interleaves the MFMA stream with the KV gather and the LDS reads of
        # the transposed PV operand.
        options = {"schedule_hint": "attention"}
        # Fold Q's load into the dot operand layout, dropping the LDS round trip
        # it otherwise pays. Only d_qk == d_v keeps the kWidth-wide contiguous
        # read; at 576 the rope tail makes the fold cost more.
        if "fold_load_to_dot_operand" in fields and dqk == 512:
            options["fold_load_to_dot_operand"] = True
        # The gfx938 schedule model helps the peeled single-block body but
        # regresses the multi-block loop and the 576-wide query.
        v2 = bool("gfx938_sched_model_v2" in fields and single and dqk == 512)
        if v2:
            options["gfx938_sched_model_v2"] = True
        if "waves_per_eu_exact" in fields:
            options["waves_per_eu_exact"] = True
        if "in_thread_transpose" in fields:
            options["in_thread_transpose"] = True
        if dqk == 512 and "kpack" in fields:
            options["kpack"] = 2
        if not split and "sched_latency" in fields:
            # The latency tier and the waves-per-SIMD hint reach the same
            # scheduler, so they are chosen together.
            if single:
                # The peeled body wants a short tier under the gfx938 model;
                # otherwise 64.
                tier = 8 if v2 else 64
            elif dqk == 512:
                tier = 40
            else:
                tier = 80
            options["sched_latency"] = f"mmac5-ds{tier}"
        return options
    return {}


@functools.lru_cache(maxsize=None)
def _cu_count(device_index: int) -> int:
    return torch_device_fn.get_device_properties(device_index).multi_processor_count


# Compiled launchers and their replay plans, keyed the same way `_plan` is.
# `LibEntry` rebuilds a specialization key from every kernel argument on each
# call, which dominates host time on short rows. A plan keeps the launcher's C
# entry and the stride/scalar arguments that stay fixed for the key; only the
# operand arguments and the stream are supplied on replay, so the key has to
# name everything else the plan fixes.
_LAUNCH_CACHE = {}

# The generated C entry takes the cooperative flag, grid, stream, function and
# both scratch pointers before the kernel metadata, hooks and arguments:
#
#   (coop, gridX, gridY, gridZ, stream, function, global_scratch,
#    profile_scratch, packed_metadata, launch_metadata, enter_hook, exit_hook,
#    *kernel_args)
#
# `_capture_launch` accepts only this scratch-free, non-debug layout and stores
# the fixed prefix separately from the rewritten kernel operands.
_raw_stream = getattr(torch._C, "_cuda_getCurrentRawStream", None)

# Triton specializes every pointer argument on 16-byte alignment, and this
# backend additionally on whether the storage fits the 32-bit addressing that
# buffer ops use (`HIPBackend.get_tensor_specialization`). A view into a larger
# cache has the same shape and a different specialization, so a captured
# launcher is only valid for operands that agree on both.
_PTR_RANGE_MAX = 2**31 - 1


def _spec_bits(tensors):
    bits = 0
    for t in tensors:
        bits <<= 2
        if t is not None:
            if t.data_ptr() % 16:
                bits |= 1
            if t.untyped_storage().size() > _PTR_RANGE_MAX:
                bits |= 2
    return bits


# Partial-accumulator scratch for the split path. It never escapes the op, so it
# is kept across calls instead of reallocated on the short rows this path serves.
# One base buffer per (device, stream) grows to the largest shape seen, with the
# per-shape views cached. Keying on the stream keeps concurrent callers apart;
# within one stream the launches are ordered, so reuse is safe. The entry count
# is bounded because the stream is not stable in every caller, and the dict holds
# the only reference, so past `_MAX_WORKSPACE_STREAMS` the least recently used
# entry is dropped.
_WORKSPACE = collections.OrderedDict()
_MAX_WORKSPACE_STREAMS = 8


def _split_workspace(device, stream, rows, dv):
    key = (device, stream)
    state = _WORKSPACE.get(key)
    if state is None:
        state = _WORKSPACE[key] = [None, None, {}]
        while len(_WORKSPACE) > _MAX_WORKSPACE_STREAMS:
            _WORKSPACE.popitem(last=False)
    else:
        _WORKSPACE.move_to_end(key)
        pair = state[2].get(rows)
        if pair is not None:
            return pair
    views = state[2]
    if state[0] is None or state[0].numel() < rows * dv:
        state[0] = torch.empty(rows * dv, device=device, dtype=torch.float32)
        views.clear()
    if state[1] is None or state[1].numel() < rows * 2:
        state[1] = torch.empty(rows * 2, device=device, dtype=torch.float32)
        views.clear()
    pair = (
        torch.as_strided(state[0], (rows, dv), (dv, 1)),
        torch.as_strided(state[1], (rows, 2), (2, 1)),
    )
    views[rows] = pair
    return pair


class _LaunchPlan(NamedTuple):
    compiled: object  # Keeps the device module loaded.
    launch: object
    head: tuple
    metadata: tuple
    trailing: tuple


def _hook_idle(hook) -> bool:
    return hook is None or not getattr(hook, "calls", hook)


def _replay_allowed() -> bool:
    if knobs is None:
        return False
    runtime = getattr(knobs, "runtime", None)
    compilation = getattr(knobs, "compilation", None)
    prism = sys.modules.get("flagtree._flagprism")
    return (
        runtime is not None
        and not getattr(runtime, "debug", False)
        and not getattr(compilation, "instrumentation_mode", "")
        and _hook_idle(getattr(runtime, "launch_enter_hook", None))
        and _hook_idle(getattr(runtime, "launch_exit_hook", None))
        and (prism is None or not getattr(prism, "_components", True))
    )


def _capture_launch(launch_call, n_operands, grid):
    """Run one ordinary launch and return a replay plan, or None.

    The `n_operands` leading kernel arguments are rewritten by every replay, so
    only the fixed C-entry prefix and the remaining kernel arguments are kept.
    Returns None when the runtime ABI is not the plain HCU layout this plan
    targets, or when the kernel needs scratch, cooperative launch, debug
    instrumentation or tensor descriptors; the launch has still run.
    """
    try:
        from triton.backends.hcu import driver as hcu_driver
    except ImportError:  # not an HCU build, keep the portable path
        launch_call()
        return None

    result = launch_call()
    if not isinstance(result, tuple) or len(result) != 2:
        return None
    compiled, args = result
    if len(args) < n_operands:
        return None
    launcher = getattr(compiled, "run", None)
    launch = getattr(launcher, "launch", None)
    metadata = getattr(compiled, "metadata", None)
    if (
        getattr(hcu_driver, "_BASE_ARGS_FORMAT", None) != "piiiKKOOOOOO"
        or type(launcher) is not hcu_driver.HIPLauncher
        or type(launch) is not BuiltinFunctionType
        or getattr(launch, "__module__", None) != "__triton_launcher"
        or launcher.global_scratch_size
        or launcher.profile_scratch_size
        or launcher.launch_cooperative_grid
        or launcher.num_ctas != 1
        or getattr(metadata, "debug_enabled", False)
        or getattr(metadata, "debug_launch_hidden_arg", False)
        or getattr(metadata, "tensordesc_meta", None)
    ):
        return None
    grid = tuple(grid)
    if len(grid) > 3:
        return None
    grid += (1,) * (3 - len(grid))
    # LibEntry passes the constexpr parameters as trailing arguments after the
    # runtime ones; the generated C launcher parses (and ignores) them.
    signature = list(getattr(getattr(compiled, "src", None), "signature", {}).values())
    if len(signature) < len(args):
        return None
    full_args = tuple(args) + (None,) * (len(signature) - len(args))
    head = (launcher.launch_cooperative_grid, grid[0], grid[1], grid[2])
    meta = (
        compiled.function,
        None,  # global_scratch
        None,  # profile_scratch
        compiled.packed_metadata,
        None,  # launch_metadata
        None,  # enter_hook
        None,  # exit_hook
    )
    return _LaunchPlan(compiled, launch, head, meta, full_args[n_operands:])


def _compiled_kernel(result):
    return result[0] if isinstance(result, tuple) else result


def _replay(plan, stream, operands):
    plan.launch(*plan.head, stream, *plan.metadata, *operands, *plan.trailing)


@functools.lru_cache(maxsize=None)
def _plan(
    sq: int, hq: int, topk: int, dqk: int, n_cu: int
) -> Tuple[int, int, int, int]:
    """(block_k, block_d, nsplit, chunk): a work item covers `chunk` key blocks.

    TOPK is only split when BH-head items cannot fill the CUs, which is the
    regime the latency is dominated by idle CUs rather than by the gather.
    Splitting costs a second kernel launch, so it has to save more than that on
    the device.
    """
    items = sq * (hq // BLOCK_H)
    target = _CTAS_PER_CU * n_cu
    saturated = items * _MIN_SPLIT_GAIN > target
    # The peeled wide block is straight-line code that does not spill; prefer it
    # unless there are almost no work items.
    if topk <= BLOCK_K_SINGLE and items * _SHORT_SPLIT_GAIN > target:
        block_k = BLOCK_K_SINGLE
    else:
        block_k = BLOCK_K_BY_DQK[dqk]
    nblk = max(1, triton.cdiv(topk, block_k))
    if saturated or nblk < _MIN_SPLIT_BLOCKS:
        # The narrow value block only pays off where the loop runs once and the
        # CUs are saturated, which is what makes occupancy the binding
        # constraint; see BLOCK_D_SINGLE.
        narrow = nblk == 1 and items * 2 >= target
        return block_k, BLOCK_D_SINGLE if narrow else BLOCK_D, 1, nblk
    nsplit = min(nblk, _MAX_SPLIT, triton.cdiv(target, items))
    chunk = triton.cdiv(nblk, nsplit)
    return block_k, BLOCK_D, triton.cdiv(nblk, chunk), chunk


# ============================================================================
# gfx936 (BW1000) Sparse MLA kernels (pure-Triton v0 and TLE single-copy LDS v1)
# ============================================================================

_HEAD_DIM_V = 512
_HEAD_DIM_V_C = tl.constexpr(_HEAD_DIM_V)
_LN2 = tl.constexpr(0.6931471805599453)
_LOG2E = tl.constexpr(1.4426950408889634)
_WORKSPACE_LIMIT = 64 * 1024**2
_MAX_LAUNCH_CACHE = 256

_NATIVE_CACHE: "collections.OrderedDict[tuple, tuple]" = collections.OrderedDict()
_MERGE_CACHE: "collections.OrderedDict[tuple, tuple]" = collections.OrderedDict()
_FAST_LAUNCH_ENABLED = True


# ============================================================================
# Version resolution, device queries, cache & tensor guards
# ============================================================================


def _resolve_version() -> Tuple[str, bool]:
    """Return ``(version, explicit)`` from ``GET_FLAGGEMS_VERSION`` (default v1)."""
    raw_version = os.environ.get("GET_FLAGGEMS_VERSION")
    version = "v1" if raw_version is None else raw_version
    if version in ("v0", "v1"):
        return version, raw_version is not None
    if version == "v2":
        raise NotImplementedError("DCU sparse MLA v2 is reserved")
    raise ValueError(f"Invalid GET_FLAGGEMS_VERSION={version!r}; expected v0, v1 or v2")


def _load_tle_gpu(explicit_v1: bool):
    """Lazily import TLE GPU LDS primitives; never called by v0."""
    try:
        from triton.experimental.tle.language import gpu

        return gpu.alloc, gpu.local_ptr
    except (ImportError, AttributeError) as exc:
        if explicit_v1:
            raise RuntimeError(
                "DCU sparse MLA v1 requires FlagTree triton.experimental.tle.language.gpu"
            ) from exc
        return None


@functools.lru_cache(maxsize=16)
def _device_info(device_index: int) -> Tuple[str, int]:
    props = torch.cuda.get_device_properties(device_index)
    return props.gcnArchName.split(":")[0], props.multi_processor_count


def _cache_get(cache: "collections.OrderedDict[tuple, tuple]", key: tuple):
    entry = cache.get(key)
    if entry is not None:
        cache.move_to_end(key)
    return entry


def _cache_put(
    cache: "collections.OrderedDict[tuple, tuple]", key: tuple, value: tuple
) -> None:
    cache[key] = value
    cache.move_to_end(key)
    while len(cache) > _MAX_LAUNCH_CACHE:
        cache.popitem(last=False)


def _extract_fast_launch_handle(compiled_kernel, constexpr_args: tuple):
    """Inspect FlagTree HIPLauncher ABI and return a validated direct-launch tuple.

    FlagTree HCU >= 3.6 passes both ``global_scratch`` and ``profile_scratch``
    to ``HIPLauncher.launch`` (indicated by ``hasattr(runner, "profile_scratch_size")``),
    whereas earlier releases pass only ``global_scratch``. Inspect the runner
    attributes explicitly before caching a direct launch handle.
    """
    if not _FAST_LAUNCH_ENABLED or compiled_kernel is None:
        return None
    runner = getattr(compiled_kernel, "run", None)
    if runner is None or not callable(getattr(runner, "launch", None)):
        return None
    if getattr(runner, "global_scratch_size", 0) != 0:
        return None
    if getattr(runner, "profile_scratch_size", 0) != 0:
        return None
    metadata = getattr(runner, "metadata", None)
    if getattr(metadata, "debug_enabled", False):
        return None
    if getattr(compiled_kernel, "function", None) is None:
        return None
    if getattr(compiled_kernel, "packed_metadata", None) is None:
        return None
    try:
        from triton.backends.hcu import driver as hcu_driver
    except ImportError:
        return None
    if getattr(hcu_driver, "_BASE_ARGS_FORMAT", None) != "piiiKKOOOOOO":
        return None
    if type(runner) is not hcu_driver.HIPLauncher:
        return None
    if getattr(runner, "num_ctas", 1) != 1:
        return None
    if getattr(metadata, "debug_launch_hidden_arg", False):
        return None
    if getattr(metadata, "tensordesc_meta", None):
        return None
    has_profile_scratch = hasattr(runner, "profile_scratch_size")
    scratch_args = (None, None) if has_profile_scratch else (None,)
    cooperative = bool(getattr(runner, "launch_cooperative_grid", False))
    return (
        runner.launch,
        cooperative,
        scratch_args,
        compiled_kernel.function,
        compiled_kernel.packed_metadata,
        constexpr_args,
    )


def _choose_splits(
    tokens: int,
    head_tiles: int,
    total_tiles: int,
    heads: int,
    cu_count: int,
    min_tiles: int = 8,
    max_cap: int = 16,
    target_ctas: int = 0,
) -> int:
    base_ctas = max(1, tokens * head_tiles)
    cta_budget = target_ctas if target_ctas > 0 else cu_count
    if total_tiles < min_tiles or base_ctas > cta_budget // 2:
        return 1
    max_ws_splits = max(
        1, _WORKSPACE_LIMIT // max(1, tokens * heads * (_HEAD_DIM_V + 2) * 4)
    )
    tile_cap = total_tiles if base_ctas <= cu_count // 4 else (total_tiles // 2)
    return max(1, min(max_cap, tile_cap, max_ws_splits, cta_budget // base_ctas))


def _alloc_partials(tokens: int, splits: int, heads: int, device: torch.device):
    partials = torch.empty(
        (tokens, splits, heads, _HEAD_DIM_V), dtype=torch.float32, device=device
    )
    partial_stats = torch.empty(
        (2, tokens, splits, heads), dtype=torch.float32, device=device
    )
    return partials, partial_stats[0], partial_stats[1]


# ============================================================================
# gfx936 Single-copy LDS QK/PV TLE tile (v1)
# ============================================================================


@functools.lru_cache(maxsize=128)
def _native_tile_instructions(
    bf16: bool,
    has_rope: bool,
    normalize: bool,
    has_sink: bool,
    kv_fmt: str = "bf16",
    has_extra: bool = False,
    one_wave: bool = False,
) -> Tuple[str, str]:
    suffix = "bf16" if bf16 else "f16"
    num_pairs = 9 if has_rope else 8
    num_stripes = num_pairs * 2
    bk = 16 if one_wave else 32
    q_row_bytes = 1152 if has_rope else 1024
    o_row_bytes = 1024 if normalize else 2048
    kv_stride_hi = (
        "0x02900000"
        if kv_fmt == "fp8_656"
        else ("0x04800000" if has_rope else "0x04000000")
    )
    # 3-bit E4M3 mantissa * exact 2^k UE8M0 always has fp32[19:0] == 0.
    skip_rne_fp8 = kv_fmt == "fp8_584"

    operands = (
        ["={v236}", "={v237}", "={v238}"]
        + [f"{{v{r}}}" for r in range(240, 256)]
        + [f"~{{v{r}}}" for r in (*range(236), 239)]
        + [f"~{{s{r}}}" for r in range(24, 52)]
        + ["~{vcc}", "~{scc}", "~{m0}", "~{memory}"]
    )
    asm = [
        "s_mov_b32 s51, 0x07060302",
        "v_readfirstlane_b32 s46, v248",
        "v_lshrrev_b32 v238, 8, v249",
        "v_readfirstlane_b32 s44, v238",
        "v_readfirstlane_b32 s40, v250",
        "v_readfirstlane_b32 s45, v251",
        "v_readfirstlane_b32 s42, v252",
        "v_readfirstlane_b32 s41, v253",
        "v_readfirstlane_b32 s50, v254",
        "s_lshl_b32 s43, s42, 2",
        "v_readfirstlane_b32 s24, v240",
        "v_readfirstlane_b32 s25, v241",
        f"s_mul_i32 s26, s50, {q_row_bytes}",
        "s_mov_b32 s27, 0x20000",
        "v_readfirstlane_b32 s28, v242",
        "v_readfirstlane_b32 s29, v243",
    ]
    if kv_fmt != "fp8_584":
        asm.extend(
            (
                "s_and_b32 s29, s29, 0xffff",
                f"s_or_b32 s29, s29, {kv_stride_hi}",
                "s_mov_b32 s30, s40",
                "s_mov_b32 s31, 0x20000",
            )
        )
    asm.extend(
        (
            "v_readfirstlane_b32 s32, v244",
            "v_readfirstlane_b32 s33, v245",
            "s_lshl_b32 s34, s41, 2",
            "s_mov_b32 s35, 0x20000",
            "v_readfirstlane_b32 s36, v246",
            "v_readfirstlane_b32 s37, v247",
            f"s_mul_i32 s38, s50, {o_row_bytes}",
            "s_mov_b32 s39, 0x20000",
            "s_lshr_b32 s48, s46, 16",
            "s_and_b32 s46, s46, 0xffff",
            "v_and_b32 v222, 63, v249",
            "v_mov_b32 v223, 0" if one_wave else "v_bfe_u32 v223, v249, 6, 2",
            "v_and_b32 v224, 15, v222",
            "v_lshlrev_b32 v238, 4, v223",
            "v_add_u32 v224, v224, v238",
            "v_lshrrev_b32 v225, 4, v222",
            "v_lshlrev_b32 v226, 4, v225",
            "v_lshlrev_b32 v227, 10, v223",
            "v_add_u32 v227, s46, v227",
            "v_readfirstlane_b32 s47, v227",
            "v_lshrrev_b32 v238, 3, v222",
            "v_and_b32 v238, 3, v238",
            "v_xor_b32 v228, v222, v238",
            "v_lshlrev_b32 v228, 4, v228",
            "v_add_u32 v228, s46, v228",
            "v_and_b32 v229, 15, v222",
            "v_lshrrev_b32 v238, 2, v229",
            "v_and_b32 v229, 3, v229",
            "v_lshlrev_b32 v229, 2, v229",
            "v_or_b32 v229, v229, v238",
            "v_lshrrev_b32 v238, 1, v229",
            "v_and_b32 v238, 3, v238",
            "v_xor_b32 v238, v225, v238",
            "v_lshlrev_b32 v238, 4, v238",
            "v_lshlrev_b32 v229, 6, v229",
            "v_add_u32 v229, v229, v238",
            "v_add_u32 v227, s48, v229",
            "v_add_u32 v229, s46, v229",
            "v_lshlrev_b32 v238, 10, v223",
            "v_add_u32 v238, s48, v238",
            "v_readfirstlane_b32 s48, v238",
            "v_xor_b32 v230, 16, v222",
            "v_xor_b32 v231, 32, v222",
            "v_lshlrev_b32 v230, 2, v230",
            "v_lshlrev_b32 v231, 2, v231",
            "v_lshlrev_b32 v232, 2, v225",
            "v_lshrrev_b32 v233, 2, v222",
            "v_and_b32 v238, 1, v223",
            "v_lshlrev_b32 v238, 4, v238",
            "v_or_b32 v233, v233, v238",
            "v_lshlrev_b32 v233, 2, v233",
            "v_and_b32 v234, 3, v222",
            "v_lshrrev_b32 v238, 3, v222",
            "v_and_b32 v238, 3, v238",
            "v_xor_b32 v234, v234, v238",
            "v_lshlrev_b32 v234, 4, v234",
            "v_and_b32 v238, 2, v223",
            "v_lshlrev_b32 v238, 5, v238",
            "v_or_b32 v234, v234, v238",
            "v_lshlrev_b32 v238, 10, v224",
        )
    )
    if has_rope:
        asm.extend(("v_lshlrev_b32 v239, 7, v224", "v_add_u32 v238, v238, v239"))
    asm.extend(
        (
            "v_or_b32 v238, v238, v226",
            "v_mov_b32 v236, 0xff800000",
            "v_mov_b32 v237, 0",
        )
    )
    for chunk in range(num_stripes):
        reg = 128 + chunk * 4
        asm.append(
            f"buffer_load_dwordx4 v[{reg}:{reg + 3}], v238, s[24:27], 0 offen offset:{chunk * 64}"
        )
    asm.extend(f"v_mov_b32 v{r}, 0" for r in range(128))

    def emit_ps_setup(lane_idx, init_s31=False):
        asm.extend(
            (
                f"v_readlane_b32 s25, v254, {lane_idx}",
                "s_mov_b32 s26, 1",
                "s_lshl_b32 s26, s26, s25",
                "s_sub_u32 s24, s26, 1",
                "s_mul_i32 s30, s26, 584",
                "s_mul_i32 s26, s26, 576",
            )
        )
        if init_s31:
            asm.append("s_mov_b32 s31, 576")

    asm.extend((f"v_and_b32 v226, {bk - 1}, v222", "v_lshlrev_b32 v235, 2, v226"))
    if kv_fmt == "fp8_584":
        emit_ps_setup(8, init_s31=True)
    if has_extra:
        asm.append("s_mov_b32 s39, 0")
    asm.extend(
        (
            "s_cmp_eq_u32 s44, 0",
            f"s_cbranch_scc1 {'6f' if has_extra else '9f'}",
            "1:",
            "buffer_load_dword v208, v235, s[32:35], s43 offen",
            "buffer_load_dword v238, v233, s[32:35], s43 offen",
            "v_add_u32 v210, s42, v226",
            "v_cmp_gt_u32 vcc, s41, v210",
            "s_mov_b32 s50, vcc_lo",
            "v_lshrrev_b32 v239, 2, v233",
            "v_add_u32 v239, s42, v239",
            "v_cmp_gt_u32 vcc, s41, v239",
            "s_waitcnt vmcnt(0)",
            "v_cndmask_b32 v238, -1, v238, vcc",
            "v_cmp_gt_u32 vcc, s40, v208",
            "s_and_b32 s49, s50, vcc_lo",
        )
    )
    if one_wave:
        asm.append("s_and_b32 s49, s49, 0xffff")
    asm.extend(("s_cmp_eq_u32 s49, 0", "s_cbranch_scc1 8f"))

    def pack_lowp(lo, hi, dst, tmp=221, exact_bf16=False):
        if bf16:
            if not exact_bf16:
                for reg in (lo, hi):
                    asm.extend(
                        (
                            f"v_bfe_u32 v{tmp}, v{reg}, 16, 1",
                            f"v_add_u32 v{tmp}, 0x7fff, v{tmp}",
                            f"v_add_u32 v{reg}, v{reg}, v{tmp}",
                        )
                    )
            asm.append(f"v_perm_b32 v{dst}, v{hi}, v{lo}, s51")
        else:
            asm.append(f"v_cvt_pkrtz_f16_f32 v{dst}, v{lo}, v{hi}")

    def emit_fp8_to_lds(w0, w1, sc_reg, lds_off):
        for word_reg, dst_base in ((w0, 212), (w1, 214)):
            for (b0, b1), dst in (((0, 8), dst_base), ((16, 24), dst_base + 1)):
                for boff, freg in ((b0, 218), (b1, 219)):
                    asm.extend(
                        (
                            f"v_bfe_u32 v{freg}, v{word_reg}, {boff}, 7",
                            f"v_bfe_u32 v220, v{word_reg}, {boff + 7}, 1",
                            f"v_lshlrev_b32 v{freg}, 20, v{freg}",
                            f"v_lshl_or_b32 v{freg}, v220, 31, v{freg}",
                        )
                    )
                    if skip_rne_fp8:
                        asm.append(f"v_ldexp_f32 v{freg}, v{freg}, v{sc_reg}")
                    else:
                        asm.extend(
                            (
                                f"v_mul_f32 v{freg}, 0x7b800000, v{freg}",
                                f"v_mul_f32 v{freg}, v{sc_reg}, v{freg}",
                            )
                        )
                pack_lowp(218, 219, dst, tmp=220, exact_bf16=skip_rne_fp8)
        asm.append(f"ds_write_b128 v222, v[212:215] offset:{lds_off}")

    # In 1-wave + has_rope, compute Q_rope @ K_rope^T first using shared[0:2048]
    # (16 KiB total LDS -> 4 CTAs/CU).
    if one_wave and has_rope:
        rope_off = 528 if kv_fmt == "fp8_656" else 1024
        asm.extend(f"v_mov_b32 v{r}, 0" for r in range(200, 204))
        asm.extend(
            (
                "s_mov_b32 m0, s47",
                f"v_add_u32 v239, {rope_off}, v234",
                "buffer_load_dwordx4 v[238:239], s[28:31], 0 idxen offen lds",
                "s_add_u32 m0, s47, 1024",
                f"v_add_u32 v239, {rope_off + 64}, v234",
                "buffer_load_dwordx4 v[238:239], s[28:31], 0 idxen offen lds",
                "s_waitcnt vmcnt(0)",
                "ds_read_b128 v[208:211], v229 offset:0",
                "ds_read_b128 v[216:219], v229 offset:1024",
                "s_waitcnt lgkmcnt(1)",
            )
        )
        for red in range(2):
            q_reg, k_reg = 128 + 16 * 4 + red * 2, 208 + red * 2
            asm.append(
                f"v_mmac_f32_16x16x16_{suffix} v[200:203], v[{q_reg}:{q_reg + 1}], v[{k_reg}:{k_reg + 1}], v[200:203]"
            )
        asm.append("s_waitcnt lgkmcnt(0)")
        for red in range(2):
            q_reg, k_reg = 128 + 17 * 4 + red * 2, 216 + red * 2
            asm.append(
                f"v_mmac_f32_16x16x16_{suffix} v[200:203], v[{q_reg}:{q_reg + 1}], v[{k_reg}:{k_reg + 1}], v[200:203]"
            )
        if kv_fmt == "fp8_656":
            asm.extend(
                (
                    "v_mov_b32 v216, v200",
                    "v_mov_b32 v217, v201",
                    "v_mov_b32 v221, v202",
                    "v_mov_b32 v227, v203",
                )
            )

    if kv_fmt in ("fp8_656", "fp8_584"):
        asm.extend(
            (
                "v_lshrrev_b32 v222, 2, v230",
                "v_xor_b32 v222, 16, v222",
                "v_lshlrev_b32 v222, 4, v222",
                "v_add_u32 v222, s47, v222",
            )
        )

    # Load + dequant FP8 into swizzled BF16 LDS.
    if kv_fmt == "fp8_656":
        n_units, step_b, lds_step = (16, 32, 1024) if one_wave else (8, 64, 4096)

        def ld656(r, u):
            return f"buffer_load_dwordx2 v[{r}:{r + 1}], v[238:239], s[28:31], 0 idxen offen offset:{u * step_b}"

        asm.extend(
            (
                "v_lshrrev_b32 v223, 1, v234",
                "v_mov_b32 v239, 512",
                "buffer_load_dwordx4 v[200:203], v[238:239], s[28:31], 0 idxen offen",
                "v_mov_b32 v239, v223",
                ld656(204, 0),
                ld656(206, 1),
                ld656(208, 2),
                ld656(210, 3),
            )
        )
        for blk in range(0, n_units, 2):
            buf = 204 if (blk // 2) % 2 == 0 else 208
            nxt = blk + 4
            is_last_batch = blk + 2 == n_units
            if (not one_wave) and blk + 4 == n_units:
                asm.extend(
                    (
                        "s_mov_b32 m0, s48",
                        "v_add_u32 v239, 528, v234",
                        "buffer_load_dwordx4 v[238:239], s[28:31], 0 idxen offen lds",
                        "s_waitcnt vmcnt(3)",
                    )
                )
            else:
                asm.append(
                    "s_waitcnt vmcnt(0)" if is_last_batch else "s_waitcnt vmcnt(2)"
                )
            for j in range(2):
                u = blk + j
                sc_reg = 200 + (u // (4 if one_wave else 2))
                emit_fp8_to_lds(buf + j * 2, buf + j * 2 + 1, sc_reg, u * lds_step)
            if nxt < n_units:
                asm.extend((ld656(buf, nxt), ld656(buf + 2, nxt + 1)))
        asm.append("s_waitcnt lgkmcnt(0)")
        if one_wave:
            asm.extend(
                (
                    "v_mov_b32 v200, v216",
                    "v_mov_b32 v201, v217",
                    "v_mov_b32 v202, v221",
                    "v_mov_b32 v203, v227",
                )
            )
        else:
            asm.append("s_barrier")
    elif kv_fmt == "fp8_584":
        n_units, step_b, lds_step = (14, 32, 1024) if one_wave else (7, 64, 4096)

        def ld584(r, u):
            return f"global_load_dwordx2 v[{r}:{r + 1}], v[202:203], off offset:{u * step_b}"

        def ue8m0_unit(word0_reg, word1_reg, unit_idx):
            # UE8M0 byte e represents 2^(e - 127), including e == 0 -> 2^-127.
            # Shifted E4M3 bits represent val * 2^-120, so v_ldexp_f32(..., e - 7)
            # produces val * 2^(e - 127) across all exponent bytes [0, 254].
            if (not one_wave) or (unit_idx % 2 == 0):
                scale_idx = unit_idx // 2 if one_wave else unit_idx
                asm.extend(
                    (
                        f"v_bfe_u32 v216, v{200 + scale_idx // 4}, {(scale_idx % 4) * 8}, 8",
                        "v_sub_i32 v216, v216, 7",
                    )
                )
            emit_fp8_to_lds(word0_reg, word1_reg, 216, unit_idx * lds_step)

        asm.extend(
            (
                "v_cmp_gt_u32 vcc, s40, v238",
                "v_cndmask_b32 v238, 0, v238, vcc",
                "v_and_b32 v239, s24, v238",
                "v_lshrrev_b32 v238, s25, v238",
                "v_mul_lo_u32 v202, v238, s30",
                "v_mul_hi_u32 v203, v238, s30",
                "v_add_co_u32 v202, vcc, s28, v202",
                "v_addc_co_u32 v203, vcc, 0, v203, vcc",
                "v_add_u32 v203, s29, v203",
                "v_lshlrev_b32 v216, 3, v239",
                "v_add_u32 v216, s26, v216",
                "v_add_co_u32 v216, vcc, v202, v216",
                "v_addc_co_u32 v217, vcc, 0, v203, vcc",
                "global_load_dwordx2 v[200:201], v[216:217], off",
                "v_mul_lo_u32 v216, v239, s31",
                "v_add_co_u32 v202, vcc, v202, v216",
                "v_addc_co_u32 v203, vcc, 0, v203, vcc",
                "v_add_u32 v204, 448, v234",
                "v_add_co_u32 v204, vcc, v202, v204",
                "v_addc_co_u32 v205, vcc, 0, v203, vcc",
                "global_load_dwordx4 v[212:215], v[204:205], off",
            )
        )
        if one_wave:
            asm.extend(
                (
                    "global_load_dwordx4 v[216:219], v[204:205], off offset:64",
                    "v_lshrrev_b32 v220, 1, v234",
                    "v_add_co_u32 v202, vcc, v202, v220",
                    "v_addc_co_u32 v203, vcc, 0, v203, vcc",
                    ld584(204, 0),
                    ld584(206, 1),
                    ld584(208, 2),
                    ld584(210, 3),
                    "s_waitcnt vmcnt(2)",
                    "ds_write_b128 v222, v[212:215] offset:14336",
                    "ds_write_b128 v222, v[216:219] offset:15360",
                )
            )
            for blk in range(0, n_units, 2):
                buf = 204 if (blk // 2) % 2 == 0 else 208
                cnt = min(2, n_units - blk)
                if blk > 0:
                    rem = max(0, min(2, n_units - (blk + 2)))
                    asm.append(f"s_waitcnt vmcnt({rem})")
                for j in range(cnt):
                    ue8m0_unit(buf + j * 2, buf + j * 2 + 1, blk + j)
                nxt = blk + 4
                for j in range(min(2, max(0, n_units - nxt))):
                    asm.append(ld584(buf + j * 2, nxt + j))
        else:
            # All 7 units + scale + rope in a single HBM burst using free v192..v197.
            regs584 = (204, 206, 208, 210, 192, 194, 196)
            asm.extend(
                (
                    "v_lshrrev_b32 v216, 1, v234",
                    "v_add_co_u32 v202, vcc, v202, v216",
                    "v_addc_co_u32 v203, vcc, 0, v203, vcc",
                    *(ld584(r, u) for u, r in enumerate(regs584)),
                    "s_waitcnt vmcnt(5)",
                    "ds_write_b128 v222, v[212:215] offset:28672",
                )
            )
            for u, r in enumerate(regs584):
                if u in (2, 4, 6):
                    asm.append(f"s_waitcnt vmcnt({max(0, 5 - u)})")
                ue8m0_unit(r, r + 1, u)
        asm.append("s_waitcnt lgkmcnt(0)")
        if not one_wave:
            asm.append("s_barrier")

    # QK^T MMAC loop
    n_scores = 4 if one_wave else 8
    if not (one_wave and has_rope):
        asm.extend(f"v_mov_b32 v{r}, 0" for r in range(200, 200 + n_scores))
    if one_wave:
        loaded = 0
        for stripe in range(16):
            if kv_fmt == "bf16" and stripe % 4 == 0:
                ready, ahead = min(16, stripe + 4), min(16, stripe + 8)
                for nxt in range(loaded, ahead):
                    asm.extend(
                        (
                            f"s_add_u32 m0, s47, {nxt * 1024}",
                            f"v_add_u32 v239, {nxt * 64}, v234",
                            "buffer_load_dwordx4 v[238:239], s[28:31], 0 idxen offen lds",
                        )
                    )
                loaded = ahead
                asm.append(f"s_waitcnt vmcnt({loaded - ready})")
            off, dst = stripe * 1024, (216 if stripe % 2 else 208)
            if stripe == 0 or (kv_fmt == "bf16" and stripe % 4 == 0):
                asm.append(f"ds_read_b128 v[{dst}:{dst + 3}], v229 offset:{off}")
            nxt_s = stripe + 1
            prefetch = nxt_s < 16 and not (kv_fmt == "bf16" and nxt_s % 4 == 0)
            if prefetch:
                no, nd = nxt_s * 1024, (216 if nxt_s % 2 else 208)
                asm.extend(
                    (
                        f"ds_read_b128 v[{nd}:{nd + 3}], v229 offset:{no}",
                        "s_waitcnt lgkmcnt(1)",
                    )
                )
            else:
                asm.append("s_waitcnt lgkmcnt(0)")
            for red in range(2):
                q_reg, k_reg = 128 + stripe * 4 + red * 2, dst + red * 2
                asm.append(
                    f"v_mmac_f32_16x16x16_{suffix} v[200:203], "
                    f"v[{q_reg}:{q_reg + 1}], v[{k_reg}:{k_reg + 1}], v[200:203]"
                )
    else:

        def read_key(stripe):
            ptr, off, dst = (
                (229 if stripe < 16 else 227),
                stripe % 16 * 2048,
                (216 if stripe % 2 else 208),
            )
            return [
                f"ds_read_b128 v[{dst}:{dst + 3}], v{ptr} offset:{off}",
                f"ds_read_b128 v[{dst + 4}:{dst + 7}], v{ptr} offset:{off + 1024}",
            ]

        loaded = 0
        for pair in range(num_pairs):
            if kv_fmt == "bf16" and pair % 3 == 0:
                ready, ahead = min(num_pairs, pair + 3), min(num_pairs, pair + 6)
                for nxt in range(loaded, ahead):
                    asm.extend(
                        (
                            (
                                f"s_add_u32 m0, s47, {nxt * 4096}"
                                if nxt < 8
                                else "s_mov_b32 m0, s48"
                            ),
                            f"v_add_u32 v239, {nxt * 128}, v234",
                            "buffer_load_dwordx4 v[238:239], s[28:31], 0 idxen offen lds",
                        )
                    )
                loaded = ahead
                asm.extend((f"s_waitcnt vmcnt({loaded - ready})", "s_barrier"))
            asm.extend(read_key(pair * 2) + read_key(pair * 2 + 1))
            for stripe in (pair * 2, pair * 2 + 1):
                asm.append(f"s_waitcnt lgkmcnt({2 if stripe % 2 == 0 else 0})")
                base_k = 216 if stripe % 2 else 208
                for grp in range(2):
                    for red in range(2):
                        q_reg = 128 + stripe * 4 + red * 2
                        k_reg = base_k + grp * 4 + red * 2
                        acc = 200 + grp * 4
                        asm.append(
                            f"v_mmac_f32_16x16x16_{suffix} v[{acc}:{acc + 3}], "
                            f"v[{q_reg}:{q_reg + 1}], v[{k_reg}:{k_reg + 1}], "
                            f"v[{acc}:{acc + 3}]"
                        )

    # Online softmax + validity mask
    asm.extend(f"v_mul_f32 v{r}, s45, v{r}" for r in range(200, 200 + n_scores))
    full_mask = "0xffff" if one_wave else "-1"
    asm.extend(
        (
            f"s_cmp_eq_u32 s49, {full_mask}",
            "s_cbranch_scc1 4f",
            "v_lshrrev_b32 v219, v232, s49",
            "v_mov_b32 v217, 0xff800000",
        )
    )
    for s in range(n_scores):
        bit = s + (12 if s >= 4 else 0)
        asm.extend(
            (
                f"v_and_b32 v221, {1 << bit}, v219",
                "v_cmp_ne_u32 vcc, 0, v221",
                f"v_cndmask_b32 v{200 + s}, v217, v{200 + s}, vcc",
            )
        )
    asm.append("4:")

    def lane_reduce(op, reg):
        for perm in (230, 231):
            asm.extend(
                (
                    f"ds_bpermute_b32 v221, v{perm}, v{reg}",
                    "s_waitcnt lgkmcnt(0)",
                    f"v_{op}_f32 v{reg}, v{reg}, v221",
                )
            )

    asm.append("v_max_f32 v220, v200, v201")
    asm.extend(f"v_max_f32 v220, v220, v{r}" for r in range(202, 200 + n_scores))
    lane_reduce("max", 220)
    asm.extend(
        (
            "v_max_f32 v220, v220, v236",
            "v_sub_f32 v218, v236, v220",
            "v_exp_f32 v218, v218",
            "v_mov_b32 v236, v220",
        )
    )
    for r in range(200, 200 + n_scores):
        asm.extend((f"v_sub_f32 v{r}, v{r}, v220", f"v_exp_f32 v{r}, v{r}"))
    asm.append("v_add_f32 v219, v200, v201")
    asm.extend(f"v_add_f32 v219, v219, v{r}" for r in range(202, 200 + n_scores))
    lane_reduce("add", 219)
    asm.extend(
        (
            "v_fma_f32 v237, v218, v237, v219",
            "v_cmp_eq_f32 vcc, 1.0, v218",
            "s_cmp_eq_u64 vcc, exec",
            "s_cbranch_scc1 5f",
        )
    )
    asm.extend(f"v_mul_f32 v{r}, v218, v{r}" for r in range(128))
    asm.append("5:")
    for p in range(n_scores // 2):
        pack_lowp(200 + p * 2, 201 + p * 2, 212 + p)

    # PV MMAC loop
    if one_wave:

        def load_v1(col):
            buf = 200 if col % 2 else 208
            return (
                f"ds_read_m32x16_b16_alt v[{buf}:{buf + 3}], v228 offset:{col * 1024}"
            )

        asm.append(load_v1(0))
        for col in range(16):
            asm.extend(
                (load_v1(col + 1), "s_waitcnt lgkmcnt(1)")
                if col + 1 < 16
                else ("s_waitcnt lgkmcnt(0)",)
            )
            buf = 200 if col % 2 else 208
            for par in range(2):
                acc, v_reg = col * 8 + par * 4, buf + par * 2
                asm.append(
                    f"v_mmac_f32_16x16x16_{suffix} v[{acc}:{acc + 3}], "
                    f"v[212:213], v[{v_reg}:{v_reg + 1}], v[{acc}:{acc + 3}]"
                )
    else:

        def load_values(col):
            even, odd = (200, 204) if col % 2 else (208, 216)
            return [
                f"ds_read_m32x16_b16_alt v[{even}:{even + 3}], v228 offset:{col * 2048}",
                f"ds_read_m32x16_b16_alt v[{odd}:{odd + 3}], v228 offset:{col * 2048 + 1024}",
            ]

        asm.extend(load_values(0))
        for col in range(16):
            asm.extend(
                load_values(col + 1) + ["s_waitcnt lgkmcnt(2)"]
                if col + 1 < 16
                else ["s_waitcnt lgkmcnt(0)"]
            )
            buf = (200, 204) if col % 2 else (208, 216)
            for red in range(2):
                for par in range(2):
                    acc = col * 8 + par * 4
                    v_reg = buf[red] + par * 2
                    p_reg = 212 + red * 2
                    asm.append(
                        f"v_mmac_f32_16x16x16_{suffix} v[{acc}:{acc + 3}], "
                        f"v[{p_reg}:{p_reg + 1}], v[{v_reg}:{v_reg + 1}], "
                        f"v[{acc}:{acc + 3}]"
                    )

    asm.extend(
        (
            "8:",
            f"s_add_u32 s42, s42, {bk}",
            f"s_add_u32 s43, s43, {bk * 4}",
            "s_sub_u32 s44, s44, 1",
            "s_cmp_gt_u32 s44, 0",
        )
    )
    if one_wave:
        asm.append("s_cbranch_scc1 1b")
    else:
        asm.extend(
            (
                f"s_cbranch_scc0 {'6f' if has_extra else '9f'}",
                "s_barrier",
                "s_branch 1b",
            )
        )
    if has_extra:
        asm.extend(
            (
                "6:",
                "s_cmp_eq_u32 s39, 1",
                "s_cbranch_scc1 9f",
                "s_mov_b32 s39, 1",
                "v_readlane_b32 s44, v254, 7",
                "s_cmp_eq_u32 s44, 0",
                "s_cbranch_scc1 9f",
                "v_readlane_b32 s28, v254, 1",
                "v_readlane_b32 s29, v254, 2",
                "v_readlane_b32 s32, v254, 3",
                "v_readlane_b32 s33, v254, 4",
                "v_readlane_b32 s40, v254, 5",
                "v_readlane_b32 s41, v254, 6",
                "s_lshl_b32 s34, s41, 2",
                "s_mov_b32 s42, 0",
                "s_mov_b32 s43, 0",
            )
        )
        if kv_fmt == "fp8_584":
            emit_ps_setup(9)
        else:
            asm.extend(
                (
                    "s_and_b32 s29, s29, 0xffff",
                    f"s_or_b32 s29, s29, {kv_stride_hi}",
                    "s_mov_b32 s30, s40",
                    "s_mov_b32 s31, 0x20000",
                )
            )
        if not one_wave:
            asm.append("s_barrier")
        asm.append("s_branch 1b")
    asm.append("9:")
    # Ensure initial Q loads into v[128:199] have completed before reusing
    # v[192:199] for epilogue LDS addresses when num_tiles == 0 (e.g. topk_len == 0).
    asm.append("s_waitcnt vmcnt(0)")
    if has_extra:
        asm.append("s_mov_b32 s39, 0x20000")

    # Unified bank-conflict-free LDS-coalesced buffer_store_dwordx4 epilogue.
    if not one_wave:
        asm.append("s_barrier")
    if normalize:
        if has_sink:
            asm.extend(
                (
                    "v_sub_f32 v218, v255, v236",
                    "v_exp_f32 v218, v218",
                    "v_add_f32 v218, v237, v218",
                    "v_rcp_f32 v218, v218",
                )
            )
        else:
            asm.append("v_rcp_f32 v218, v237")
        asm.extend(
            (
                "v_cmp_neq_f32 vcc, 0, v237",
                "v_mov_b32 v217, 0",
                "v_cndmask_b32 v217, v217, v218, vcc",
            )
        )
    asm.extend(
        (
            "v_and_b32 v220, 63, v249",
            "v_and_b32 v221, 15, v220",
            "v_mov_b32 v222, 0" if one_wave else "v_bfe_u32 v222, v249, 6, 2",
            "v_mov_b32 v223, s46" if one_wave else "v_lshlrev_b32 v223, 13, v222",
            *([] if one_wave else ["v_add_u32 v223, s46, v223"]),
            "v_lshlrev_b32 v226, 9, v221",
            "v_add_u32 v226, v223, v226",
        )
    )
    if normalize:
        asm.extend(
            (
                "v_lshlrev_b32 v227, 2, v225",
                "v_add_u32 v226, v226, v227",
                "v_and_b32 v228, 7, v221",
            )
        )
        for k in range(8):
            src = "v228" if k == 0 else "v229"
            if k > 0:
                asm.append(f"v_xor_b32 v229, {k}, v228")
            asm.extend(
                (
                    f"v_lshlrev_b32 v229, 4, {src}",
                    f"v_add_u32 v{192 + k}, v226, v229",
                )
            )
    else:
        asm.extend(
            (
                "v_and_b32 v227, 1, v225",
                "v_lshlrev_b32 v227, 3, v227",
                "v_add_u32 v226, v226, v227",
                "v_lshrrev_b32 v227, 1, v225",
                "v_and_b32 v228, 7, v221",
                "v_xor_b32 v228, v227, v228",
            )
        )
        for comp in range(4):
            src = "v228" if comp == 0 else "v229"
            if comp > 0:
                asm.append(f"v_xor_b32 v229, {comp * 2}, v228")
            asm.extend(
                (
                    f"v_lshlrev_b32 v229, 4, {src}",
                    f"v_add_u32 v{196 + comp}, v226, v229",
                )
            )
    asm.extend(("v_lshrrev_b32 v230, 5, v220", "v_and_b32 v231, 31, v220"))
    for p in range(4):
        rp = "v230" if p == 0 else "v232"
        if p > 0:
            asm.append(f"v_add_u32 v232, {2 * p}, v230")
        asm.extend(
            (
                f"v_xor_b32 v233, v231, {rp}",
                "v_lshlrev_b32 v233, 4, v233",
                f"v_lshlrev_b32 v232, 9, {rp}",
                "v_add_u32 v232, v223, v232",
                f"v_add_u32 v{200 + p}, v232, v233",
            )
        )
    row_shift = 10 if normalize else 11
    pair_stride = 2048 if normalize else 4096
    n_chunks = 2 if normalize else 4
    asm.extend(
        (
            *(
                [f"v_lshlrev_b32 v234, {row_shift}, v230"]
                if one_wave
                else [
                    "v_lshlrev_b32 v234, 4, v222",
                    "v_add_u32 v234, v234, v230",
                    f"v_lshlrev_b32 v234, {row_shift}, v234",
                ]
            ),
            "v_lshlrev_b32 v235, 4, v231",
            "v_or_b32 v234, v234, v235",
        )
    )
    for chunk in range(n_chunks):
        if normalize:
            for ci in range(8):
                col = chunk * 8 + ci
                for comp in range(4):
                    acc, r0, r1 = col * 8 + comp, 208 + comp * 2, 209 + comp * 2
                    asm.extend(
                        (
                            f"v_mul_f32 v{r0}, v{acc}, v217",
                            f"v_mul_f32 v{r1}, v{acc + 4}, v217",
                        )
                    )
                    pack_lowp(r0, r1, r0, tmp=216)
                    asm.append(
                        f"ds_write_b32 v{192 + (ci & 1) * 4 + comp}, v{r0} offset:{(ci // 2) * 128}"
                    )
        else:
            for ci in range(4):
                col = chunk * 4 + ci
                for comp in range(4):
                    acc, r0, r1 = col * 8 + comp, 208 + comp * 2, 209 + comp * 2
                    asm.extend(
                        (
                            f"v_mov_b32 v{r0}, v{acc}",
                            f"v_mov_b32 v{r1}, v{acc + 4}",
                            f"ds_write_b64 v{196 + comp}, v[{r0}:{r1}] offset:{ci * 128}",
                        )
                    )
        asm.extend(
            (
                "s_waitcnt lgkmcnt(0)",
                "v_mov_b32 v235, v234",
                "ds_read_b128 v[208:211], v200 offset:0",
            )
        )
        for pr in range(8):
            buf = 208 if pr % 2 == 0 else 212
            if pr + 1 < 8:
                nbuf = 212 if pr % 2 == 0 else 208
                asm.extend(
                    (
                        f"ds_read_b128 v[{nbuf}:{nbuf + 3}], v{200 + (pr + 1) % 4} offset:{4096 if pr + 1 >= 4 else 0}",
                        "s_waitcnt lgkmcnt(1)",
                    )
                )
            else:
                asm.append("s_waitcnt lgkmcnt(0)")
            asm.append(
                f"buffer_store_dwordx4 v[{buf}:{buf + 3}], v235, s[36:39], 0 offen offset:{chunk * 512}"
            )
            if pr + 1 < 8:
                asm.append(f"v_add_u32 v235, {pair_stride}, v235")
    asm.append("v_and_b32 v238, 255, v249")
    return "\n".join(asm), ",".join(operands)


@triton.jit(
    do_not_specialize=[
        "num_splits",
        "num_kv_slots",
        "topk_len",
        "tiles_per_split",
        "scale_bits",
        "q_token_stride",
        "idx_token_stride",
        "out_token_stride",
        "stat_token_stride",
        "topk_len_div",
        "sq_inner",
        "main_splits",
        "extra_tiles_per_split",
        "log2_page_size",
        "extra_kv_slots",
        "extra_topk_len",
        "extra_idx_token_stride",
        "extra_log2_page_size",
    ]
)
def _sfa_native_gfx936_kernel(
    q_ptr_base,
    kv_ptr_base,
    indices_ptr,
    topk_len_ptr,
    attn_sink_ptr,
    output_ptr_base,
    out_max_ptr,
    out_lse_or_sum_ptr,
    extra_kv_ptr_base,
    extra_indices_ptr,
    extra_topk_len_ptr,
    num_splits,
    num_kv_slots,
    topk_len,
    tiles_per_split,
    scale_bits,
    q_token_stride,
    idx_token_stride,
    out_token_stride,
    stat_token_stride,
    topk_len_div,
    sq_inner,
    main_splits,
    extra_tiles_per_split,
    log2_page_size,
    extra_kv_slots,
    extra_topk_len,
    extra_idx_token_stride,
    extra_log2_page_size,
    HEADS: tl.constexpr,
    DQK: tl.constexpr,
    HAS_TOPK_LEN: tl.constexpr,
    HAS_SINK: tl.constexpr,
    HAS_ROPE: tl.constexpr,
    IS_584: tl.constexpr,
    HAS_EXTRA: tl.constexpr,
    HAS_EXTRA_LEN: tl.constexpr,
    SPLIT_DUAL: tl.constexpr,
    ONE_WAVE: tl.constexpr,
    NORMALIZE: tl.constexpr,
    WRITE_MAX: tl.constexpr,
    LSE_BHS: tl.constexpr,
    ALLOC: tl.constexpr,
    LOCAL_PTR: tl.constexpr,
    ASM: tl.constexpr,
    CONSTRAINTS: tl.constexpr,
):
    BLOCK_K: tl.constexpr = 16 if ONE_WAVE else 32
    BLOCK_HEADS: tl.constexpr = 16 if ONE_WAVE else 64
    NUM_THREADS: tl.constexpr = 64 if ONE_WAVE else 256
    program_idx = tl.program_id(1)
    token_idx = tl.program_id(0).to(tl.int64)
    split_idx = program_idx % num_splits
    first_head = (program_idx // num_splits) * BLOCK_HEADS
    tile_heads = tl.minimum(BLOCK_HEADS, HEADS - first_head).to(tl.uint32)
    length_idx = token_idx // topk_len_div if topk_len_div > 1 else token_idx

    if SPLIT_DUAL:
        # Single-launch parallel dual-cache Split-KV: split < main_splits -> main, else -> extra.
        use_extra = split_idx >= main_splits
        local_split = tl.where(use_extra, split_idx - main_splits, split_idx)
        cur_tiles_per_split = tl.where(
            use_extra, extra_tiles_per_split, tiles_per_split
        )
        kv_addr = tl.where(
            use_extra, extra_kv_ptr_base.to(tl.uint64), kv_ptr_base.to(tl.uint64)
        )
        idx_addr = tl.where(
            use_extra,
            (extra_indices_ptr + token_idx * extra_idx_token_stride).to(tl.uint64),
            (indices_ptr + token_idx * idx_token_stride).to(tl.uint64),
        )
        cur_kv_slots = tl.where(use_extra, extra_kv_slots, num_kv_slots)
        cur_log2_page_size = tl.where(use_extra, extra_log2_page_size, log2_page_size)
        main_len = (
            tl.maximum(0, tl.minimum(tl.load(topk_len_ptr + length_idx), topk_len))
            if HAS_TOPK_LEN
            else topk_len
        )
        extra_len = (
            tl.maximum(
                0,
                tl.minimum(tl.load(extra_topk_len_ptr + length_idx), extra_topk_len),
            )
            if HAS_EXTRA_LEN
            else extra_topk_len
        )
        effective_len = tl.where(use_extra, extra_len, main_len)
        first_tile = local_split * cur_tiles_per_split
        num_tiles = tl.maximum(
            0,
            tl.minimum(
                tl.cdiv(effective_len, BLOCK_K) - first_tile, cur_tiles_per_split
            ),
        ).to(tl.uint32)
    else:
        kv_addr = kv_ptr_base.to(tl.uint64)
        idx_addr = (indices_ptr + token_idx * idx_token_stride).to(tl.uint64)
        cur_kv_slots = num_kv_slots
        cur_log2_page_size = log2_page_size
        effective_len = (
            tl.maximum(0, tl.minimum(tl.load(topk_len_ptr + length_idx), topk_len))
            if HAS_TOPK_LEN
            else topk_len
        )
        first_tile = split_idx * tiles_per_split
        num_tiles = tl.maximum(
            0,
            tl.minimum(tl.cdiv(effective_len, BLOCK_K) - first_tile, tiles_per_split),
        ).to(tl.uint32)

    q_addr = (q_ptr_base + token_idx * q_token_stride + first_head * DQK).to(tl.uint64)
    out_row = (
        token_idx * out_token_stride
        + (0 if NORMALIZE else split_idx.to(tl.int64) * (HEADS * 512))
        + first_head * 512
    )
    out_addr = (output_ptr_base + out_row).to(tl.uint64)

    shared = ALLOC(
        (16384 if ONE_WAVE else 32768,), tl.uint8, nv_mma_shared_layout=False
    )
    if HAS_ROPE and (not ONE_WAVE):
        shared_rope = ALLOC((4096,), tl.uint8, nv_mma_shared_layout=False)
        local = LOCAL_PTR(shared, (0,)).to(tl.uint64).to(tl.uint32)
        local_rope = LOCAL_PTR(shared_rope, (0,)).to(tl.uint64).to(tl.uint32)
        lds_packed = (local_rope << 16) | local
    else:
        lds_packed = LOCAL_PTR(shared, (0,)).to(tl.uint64).to(tl.uint32)

    thread_idx = tl.arange(0, NUM_THREADS).to(tl.uint32)
    lane_idx = thread_idx if ONE_WAVE else (thread_idx & 63)
    head_in_tile = (
        (thread_idx & 15).to(tl.int32)
        if ONE_WAVE
        else (thread_idx // 64 * 16 + thread_idx % 16).to(tl.int32)
    )
    meta_vec = tl.full((NUM_THREADS,), tile_heads, dtype=tl.uint32)
    if IS_584:
        meta_vec = tl.where(lane_idx == 8, cur_log2_page_size.to(tl.uint32), meta_vec)
    if HAS_EXTRA:
        extra_kv_addr = extra_kv_ptr_base.to(tl.uint64)
        extra_idx_addr = (extra_indices_ptr + token_idx * extra_idx_token_stride).to(
            tl.uint64
        )
        extra_effective_len = (
            tl.maximum(
                0,
                tl.minimum(tl.load(extra_topk_len_ptr + length_idx), extra_topk_len),
            )
            if HAS_EXTRA_LEN
            else extra_topk_len
        )
        meta_vec = tl.where(lane_idx == 1, extra_kv_addr.to(tl.uint32), meta_vec)
        meta_vec = tl.where(
            lane_idx == 2, (extra_kv_addr >> 32).to(tl.uint32), meta_vec
        )
        meta_vec = tl.where(lane_idx == 3, extra_idx_addr.to(tl.uint32), meta_vec)
        meta_vec = tl.where(
            lane_idx == 4, (extra_idx_addr >> 32).to(tl.uint32), meta_vec
        )
        meta_vec = tl.where(lane_idx == 5, extra_kv_slots.to(tl.uint32), meta_vec)
        meta_vec = tl.where(lane_idx == 6, extra_effective_len.to(tl.uint32), meta_vec)
        meta_vec = tl.where(
            lane_idx == 7,
            tl.cdiv(extra_effective_len, BLOCK_K).to(tl.uint32),
            meta_vec,
        )
        if IS_584:
            meta_vec = tl.where(
                lane_idx == 9, extra_log2_page_size.to(tl.uint32), meta_vec
            )

    if HAS_SINK and NORMALIZE:
        sink_f32 = tl.load(
            attn_sink_ptr + first_head + head_in_tile,
            (first_head + head_in_tile) < HEADS,
            other=float("-inf"),
        )
        sink_bits = (sink_f32 * _LOG2E).to(tl.uint32, bitcast=True)
    else:
        sink_bits = tl.zeros((NUM_THREADS,), dtype=tl.uint32)

    peak_log2, row_sum, thread_out = tl.inline_asm_elementwise(
        ASM,
        constraints=CONSTRAINTS,
        args=(
            q_addr.to(tl.uint32),
            (q_addr >> 32).to(tl.uint32),
            kv_addr.to(tl.uint32),
            (kv_addr >> 32).to(tl.uint32),
            idx_addr.to(tl.uint32),
            (idx_addr >> 32).to(tl.uint32),
            out_addr.to(tl.uint32),
            (out_addr >> 32).to(tl.uint32),
            lds_packed,
            (num_tiles << 8) | thread_idx,
            cur_kv_slots.to(tl.uint32),
            scale_bits.to(tl.uint32),
            (first_tile * BLOCK_K).to(tl.uint32),
            effective_len.to(tl.uint32),
            meta_vec,
            sink_bits,
        ),
        dtype=(tl.float32, tl.float32, tl.uint32),
        is_pure=False,
        pack=1,
    )
    lane_out = thread_out if ONE_WAVE else (thread_out & 63)
    head_out = (
        (thread_out & 15).to(tl.int32)
        if ONE_WAVE
        else (((thread_out >> 6) * 16) + (thread_out & 15)).to(tl.int32)
    )
    store_lane = (lane_out < 16) & ((first_head + head_out) < HEADS)
    scaled_peak = peak_log2 * _LN2
    if NORMALIZE:
        has_valid_tokens = row_sum > 0.0
        if WRITE_MAX:
            tl.store(
                out_max_ptr + token_idx * stat_token_stride + first_head + head_out,
                tl.where(has_valid_tokens, scaled_peak, float("-inf")),
                store_lane,
            )
        lse_val = tl.where(
            has_valid_tokens,
            scaled_peak + tl.math.log(tl.where(has_valid_tokens, row_sum, 1.0)),
            float("inf"),
        )
        lse_offset = (
            ((token_idx // sq_inner) * HEADS + first_head + head_out) * sq_inner
            + (token_idx % sq_inner)
            if LSE_BHS
            else (token_idx * stat_token_stride + first_head + head_out)
        )
        tl.store(out_lse_or_sum_ptr + lse_offset, lse_val, store_lane)
    else:
        partial_offset = (
            (token_idx * num_splits + split_idx) * HEADS + first_head + head_out
        )
        tl.store(out_max_ptr + partial_offset, scaled_peak, store_lane)
        tl.store(out_lse_or_sum_ptr + partial_offset, row_sum, store_lane)


def _launch_native_gfx936(
    q,
    kv,
    indices,
    topk_length,
    attn_sink,
    output,
    out_max,
    out_lse_or_sum,
    sm_scale: float,
    splits: int,
    write_max: bool,
    tle_alloc,
    tle_local_ptr,
    lse_bhs: bool = False,
    sq_inner: int = 1,
    topk_len_div: int = 1,
    kv_fmt: str = "bf16",
    num_kv_slots: int = 0,
    page_size: int = 1,
    one_wave: bool = False,
    extra_kv=None,
    extra_indices=None,
    extra_topk_length=None,
    extra_kv_slots: int = 0,
    extra_page_size: int = 1,
    main_splits: int = 0,
    stream: int = 0,
):
    global _FAST_LAUNCH_ENABLED
    tokens, heads, d_qk = q.shape
    resolved_kv_slots = num_kv_slots if num_kv_slots > 0 else kv.shape[0]
    topk = indices.shape[-1]
    block_k = 16 if one_wave else 32
    block_heads = 16 if one_wave else 64
    normalize = splits == 1
    has_rope = d_qk == 576
    has_sink = attn_sink is not None
    is_584 = kv_fmt == "fp8_584"
    has_dual = extra_kv is not None and extra_indices is not None
    split_dual = has_dual and (not normalize)
    has_extra_fused = has_dual and normalize
    has_extra_len = has_dual and extra_topk_length is not None
    extra_topk = extra_indices.shape[-1] if has_dual else 0
    scale_bits = struct.unpack("<I", struct.pack("<f", sm_scale * 1.4426950408889634))[
        0
    ]
    head_tiles = (heads + block_heads - 1) // block_heads
    resolved_main_splits = main_splits if split_dual else splits
    extra_splits = max(1, splits - resolved_main_splits) if split_dual else 1
    tiles_per_split = max(
        1,
        ((topk + block_k - 1) // block_k + max(1, resolved_main_splits) - 1)
        // max(1, resolved_main_splits),
    )
    extra_tiles_per_split = (
        max(
            1,
            ((extra_topk + block_k - 1) // block_k + extra_splits - 1) // extra_splits,
        )
        if split_dual
        else 1
    )
    grid_x, grid_y = tokens, head_tiles * splits

    topk_len_tensor = topk_length if topk_length is not None else indices
    attn_sink_tensor = attn_sink if has_sink else q
    out_max_tensor = out_max if (write_max or not normalize) else out_lse_or_sum
    extra_kv_tensor = extra_kv if has_dual else kv
    extra_indices_tensor = extra_indices if has_dual else indices
    extra_topk_len_tensor = extra_topk_length if has_extra_len else indices
    out_token_stride = (splits * heads * 512) if not normalize else output.stride(0)
    stat_token_stride = out_lse_or_sum.stride(0) if not lse_bhs else heads
    extra_idx_token_stride = extra_indices.stride(0) if has_dual else 0
    log2_page_size = page_size.bit_length() - 1 if is_584 else 0
    extra_log2_page_size = (
        extra_page_size.bit_length() - 1 if (is_584 and has_dual) else 0
    )

    pointer_args = (
        q,
        kv,
        indices,
        topk_len_tensor,
        attn_sink_tensor,
        output,
        out_max_tensor,
        out_lse_or_sum,
        extra_kv_tensor,
        extra_indices_tensor,
        extra_topk_len_tensor,
    )
    scalar_args = (
        splits,
        resolved_kv_slots,
        topk,
        tiles_per_split,
        scale_bits,
        q.stride(0),
        indices.stride(0),
        out_token_stride,
        stat_token_stride,
        topk_len_div,
        sq_inner,
        resolved_main_splits,
        extra_tiles_per_split,
        log2_page_size,
        extra_kv_slots,
        extra_topk,
        extra_idx_token_stride,
        extra_log2_page_size,
    )
    all_aligned = (
        (
            indices.data_ptr()
            | topk_len_tensor.data_ptr()
            | attn_sink_tensor.data_ptr()
            | out_max_tensor.data_ptr()
            | out_lse_or_sum.data_ptr()
            | extra_indices_tensor.data_ptr()
            | extra_topk_len_tensor.data_ptr()
        )
        & 15
    ) == 0
    all_i32 = (
        (q.stride(0) < 0x80000000)
        and (out_token_stride < 0x80000000)
        and (indices.stride(0) < 0x80000000)
    )
    cache_key = (
        q.device.index or 0,
        q.dtype,
        kv.dtype,
        output.dtype,
        all_aligned,
        all_i32,
        heads,
        d_qk,
        topk_length is not None,
        has_sink,
        has_rope,
        is_584,
        has_extra_fused,
        has_extra_len,
        split_dual,
        one_wave,
        normalize,
        write_max,
        lse_bhs,
        kv_fmt,
    )
    if _FAST_LAUNCH_ENABLED:
        entry = _cache_get(_NATIVE_CACHE, cache_key)
        if entry is not None:
            (
                launch_fn,
                cooperative,
                scratch_args,
                func,
                packed_metadata,
                constexpr_args,
            ) = entry
            stream_handle = (
                stream if stream else torch.cuda.current_stream(q.device).cuda_stream
            )
            try:
                launch_fn(
                    cooperative,
                    grid_x,
                    grid_y,
                    1,
                    stream_handle,
                    func,
                    *scratch_args,
                    packed_metadata,
                    None,
                    None,
                    None,
                    *pointer_args,
                    *scalar_args,
                    *constexpr_args,
                )
                return
            except (TypeError, AttributeError):
                _FAST_LAUNCH_ENABLED = False
                _NATIVE_CACHE.clear()
                _MERGE_CACHE.clear()

    asm, constraints = _native_tile_instructions(
        q.dtype == torch.bfloat16,
        has_rope,
        normalize,
        has_sink and normalize,
        kv_fmt,
        has_extra_fused,
        one_wave,
    )
    constexpr_args = (
        heads,
        d_qk,
        topk_length is not None,
        has_sink,
        has_rope,
        is_584,
        has_extra_fused,
        has_extra_len,
        split_dual,
        one_wave,
        normalize,
        write_max,
        lse_bhs,
        tle_alloc,
        tle_local_ptr,
        asm,
        constraints,
    )
    with torch.cuda.device(q.device):
        compiled_kernel = _sfa_native_gfx936_kernel[(grid_x, grid_y)](
            *pointer_args,
            *scalar_args,
            *constexpr_args,
            num_warps=1 if one_wave else 4,
            num_stages=1,
        )
    if all_aligned and all_i32:
        handle = _extract_fast_launch_handle(compiled_kernel, constexpr_args)
        if handle is not None:
            _cache_put(_NATIVE_CACHE, cache_key, handle)


# ============================================================================
# Shared Split-KV merge kernel
# ============================================================================


@triton.jit(
    do_not_specialize=[
        "num_splits",
        "out_token_stride",
        "out_head_stride",
        "stat_token_stride",
        "sq_inner",
    ]
)
def _merge_mla_partials(
    partials_ptr,
    partial_max_ptr,
    partial_sum_ptr,
    attn_sink_ptr,
    output_ptr,
    out_max_ptr,
    out_lse_ptr,
    num_splits,
    out_token_stride,
    out_head_stride,
    stat_token_stride,
    sq_inner,
    HEADS: tl.constexpr,
    SPLIT_TILE: tl.constexpr,
    DIM_TILE: tl.constexpr,
    HEAD_GROUP: tl.constexpr,
    HAS_SINK: tl.constexpr,
    WRITE_MAX: tl.constexpr,
    LSE_BHS: tl.constexpr,
):
    token_idx = tl.program_id(0).to(tl.int64)
    dim_chunk = tl.program_id(1)
    head_indices = tl.program_id(2) * HEAD_GROUP + tl.arange(0, HEAD_GROUP)
    split_indices = tl.arange(0, SPLIT_TILE)
    partial_row = (
        token_idx * num_splits + split_indices[None, :]
    ) * HEADS + head_indices[:, None]
    in_bounds = (head_indices[:, None] < HEADS) & (split_indices[None, :] < num_splits)

    partial_max = tl.load(partial_max_ptr + partial_row, in_bounds, other=float("-inf"))
    partial_sum = tl.load(partial_sum_ptr + partial_row, in_bounds, other=0.0)
    is_valid = in_bounds & (partial_sum > 0.0)
    global_max = tl.max(tl.where(is_valid, partial_max, float("-inf")), axis=1)
    safe_max = tl.where(global_max == float("-inf"), 0.0, global_max)
    rescale_factor = tl.where(
        is_valid, tl.math.exp(partial_max - safe_max[:, None]), 0.0
    )
    global_sum = tl.sum(partial_sum * rescale_factor, axis=1)
    row_has_valid = global_sum > 0.0

    col_offsets = dim_chunk * DIM_TILE + tl.arange(0, DIM_TILE)
    partial_vals = tl.load(
        partials_ptr
        + partial_row[:, :, None] * _HEAD_DIM_V_C
        + col_offsets[None, None, :],
        is_valid[:, :, None],
        other=0.0,
    )
    merged_acc = tl.sum(partial_vals * rescale_factor[:, :, None], axis=1)

    if HAS_SINK:
        sink_vals = tl.load(
            attn_sink_ptr + head_indices, head_indices < HEADS, other=float("-inf")
        )
        inv_denom = tl.where(
            row_has_valid,
            1.0 / (global_sum + tl.math.exp(sink_vals - safe_max)),
            0.0,
        )
    else:
        inv_denom = tl.where(
            row_has_valid, 1.0 / tl.where(row_has_valid, global_sum, 1.0), 0.0
        )
    tl.store(
        output_ptr
        + token_idx * out_token_stride
        + head_indices[:, None] * out_head_stride
        + col_offsets[None, :],
        (merged_acc * inv_denom[:, None]).to(output_ptr.dtype.element_ty),
        head_indices[:, None] < HEADS,
    )

    if dim_chunk == 0:
        head_mask = head_indices < HEADS
        if WRITE_MAX:
            tl.store(
                out_max_ptr + token_idx * stat_token_stride + head_indices,
                tl.where(row_has_valid, global_max, float("-inf")),
                head_mask,
            )
        lse_val = tl.where(
            row_has_valid,
            global_max + tl.math.log(tl.where(row_has_valid, global_sum, 1.0)),
            float("inf"),
        )
        if LSE_BHS:
            tl.store(
                out_lse_ptr
                + ((token_idx // sq_inner) * HEADS + head_indices) * sq_inner
                + (token_idx % sq_inner),
                lse_val,
                head_mask,
            )
        else:
            tl.store(
                out_lse_ptr + token_idx * stat_token_stride + head_indices,
                lse_val,
                head_mask,
            )


def _launch_merge(
    partials,
    partial_max,
    partial_sum,
    attn_sink,
    output,
    out_max,
    out_lse,
    tokens: int,
    heads: int,
    splits: int,
    write_max: bool,
    lse_bhs: bool,
    sq_inner: int,
    out_token_stride: int,
    out_head_stride: int,
    stat_token_stride: int,
    use_tle: bool,
    stream: int = 0,
):
    global _FAST_LAUNCH_ENABLED
    del use_tle
    split_tile = 1 << (splits - 1).bit_length()
    dim_tile = 128
    head_group = min(1 << (heads - 1).bit_length(), 4 if split_tile <= 16 else 2)
    num_warps = 2
    grid_x, grid_y, grid_z = (
        tokens,
        _HEAD_DIM_V // dim_tile,
        (heads + head_group - 1) // head_group,
    )
    attn_sink_tensor = attn_sink if attn_sink is not None else output
    out_max_tensor = out_max if write_max else out_lse
    pointer_args = (
        partials,
        partial_max,
        partial_sum,
        attn_sink_tensor,
        output,
        out_max_tensor,
        out_lse,
    )
    scalar_args = (
        splits,
        out_token_stride,
        out_head_stride,
        stat_token_stride,
        sq_inner,
    )
    all_aligned = (
        (
            partials.data_ptr()
            | partial_max.data_ptr()
            | partial_sum.data_ptr()
            | attn_sink_tensor.data_ptr()
            | output.data_ptr()
            | out_max_tensor.data_ptr()
            | out_lse.data_ptr()
        )
        & 15
    ) == 0
    all_i32 = (
        (out_token_stride < 0x80000000)
        and (out_head_stride < 0x80000000)
        and (stat_token_stride < 0x80000000)
    )
    cache_key = (
        output.device.index or 0,
        output.dtype,
        all_aligned,
        all_i32,
        heads,
        split_tile,
        dim_tile,
        head_group,
        num_warps,
        attn_sink is not None,
        write_max,
        lse_bhs,
    )
    if _FAST_LAUNCH_ENABLED:
        entry = _cache_get(_MERGE_CACHE, cache_key)
        if entry is not None:
            (
                launch_fn,
                cooperative,
                scratch_args,
                func,
                packed_metadata,
                constexpr_args,
            ) = entry
            stream_handle = (
                stream
                if stream
                else torch.cuda.current_stream(output.device).cuda_stream
            )
            try:
                launch_fn(
                    cooperative,
                    grid_x,
                    grid_y,
                    grid_z,
                    stream_handle,
                    func,
                    *scratch_args,
                    packed_metadata,
                    None,
                    None,
                    None,
                    *pointer_args,
                    *scalar_args,
                    *constexpr_args,
                )
                return
            except (TypeError, AttributeError):
                _FAST_LAUNCH_ENABLED = False
                _NATIVE_CACHE.clear()
                _MERGE_CACHE.clear()

    constexpr_args = (
        heads,
        split_tile,
        dim_tile,
        head_group,
        attn_sink is not None,
        write_max,
        lse_bhs,
    )
    with torch.cuda.device(output.device):
        compiled_kernel = _merge_mla_partials[(grid_x, grid_y, grid_z)](
            *pointer_args, *scalar_args, *constexpr_args, num_warps=num_warps
        )
    if all_aligned and all_i32:
        handle = _extract_fast_launch_handle(compiled_kernel, constexpr_args)
        if handle is not None:
            _cache_put(_MERGE_CACHE, cache_key, handle)


# ============================================================================
# Generalized coalesced BF16/FP16 kernel (v0 & fallback; sparse + dense decode)
# ============================================================================


@triton.jit
def _bf16_chunk(
    kv_ptr,
    row_offsets,
    is_valid,
    q_row_ptr,
    head_mask,
    qk_scores,
    col_offsets,
    COL_START: tl.constexpr,
):
    key_tile = tl.load(
        kv_ptr + row_offsets[:, None] + (COL_START + col_offsets[None, :]),
        is_valid[:, None],
        other=0.0,
    )
    qk_scores = tl.dot(
        tl.load(
            q_row_ptr + (COL_START + col_offsets[None, :]),
            head_mask[:, None],
            other=0.0,
        ),
        tl.trans(key_tile),
        qk_scores,
        out_dtype=tl.float32,
    )
    return key_tile, qk_scores


@triton.jit
def _bf16_tile_step(
    q_row_ptr,
    head_mask,
    kv_ptr,
    safe_kv_ids,
    is_valid,
    stride_kv_token,
    sm_scale_log2,
    acc0,
    acc1,
    acc2,
    acc3,
    acc4,
    acc5,
    acc6,
    acc7,
    row_max,
    row_sum,
    col_offsets,
    HAS_ROPE: tl.constexpr,
    USE_I32_KV: tl.constexpr,
    OUT_DTYPE: tl.constexpr,
):
    row_offsets = (
        safe_kv_ids.to(tl.int32) * stride_kv_token.to(tl.int32)
        if USE_I32_KV
        else safe_kv_ids.to(tl.int64) * stride_kv_token
    )
    if HAS_ROPE:
        q_rope = tl.load(
            q_row_ptr + (512 + col_offsets[None, :]), head_mask[:, None], other=0.0
        )
        k_rope = tl.load(
            kv_ptr + row_offsets[:, None] + (512 + col_offsets[None, :]),
            is_valid[:, None],
            other=0.0,
        )
        qk_scores = tl.dot(q_rope, tl.trans(k_rope), out_dtype=tl.float32)
    else:
        qk_scores = tl.zeros((acc0.shape[0], safe_kv_ids.shape[0]), dtype=tl.float32)
    key0, qk_scores = _bf16_chunk(
        kv_ptr, row_offsets, is_valid, q_row_ptr, head_mask, qk_scores, col_offsets, 0
    )
    key1, qk_scores = _bf16_chunk(
        kv_ptr, row_offsets, is_valid, q_row_ptr, head_mask, qk_scores, col_offsets, 64
    )
    key2, qk_scores = _bf16_chunk(
        kv_ptr,
        row_offsets,
        is_valid,
        q_row_ptr,
        head_mask,
        qk_scores,
        col_offsets,
        128,
    )
    key3, qk_scores = _bf16_chunk(
        kv_ptr,
        row_offsets,
        is_valid,
        q_row_ptr,
        head_mask,
        qk_scores,
        col_offsets,
        192,
    )
    key4, qk_scores = _bf16_chunk(
        kv_ptr,
        row_offsets,
        is_valid,
        q_row_ptr,
        head_mask,
        qk_scores,
        col_offsets,
        256,
    )
    key5, qk_scores = _bf16_chunk(
        kv_ptr,
        row_offsets,
        is_valid,
        q_row_ptr,
        head_mask,
        qk_scores,
        col_offsets,
        320,
    )
    key6, qk_scores = _bf16_chunk(
        kv_ptr,
        row_offsets,
        is_valid,
        q_row_ptr,
        head_mask,
        qk_scores,
        col_offsets,
        384,
    )
    key7, qk_scores = _bf16_chunk(
        kv_ptr,
        row_offsets,
        is_valid,
        q_row_ptr,
        head_mask,
        qk_scores,
        col_offsets,
        448,
    )
    qk_scores = tl.where(is_valid[None, :], qk_scores * sm_scale_log2, float("-inf"))
    next_max = tl.maximum(row_max, tl.max(qk_scores, axis=1))
    safe_max = tl.where(next_max == float("-inf"), 0.0, next_max)
    alpha = tl.math.exp2(row_max - safe_max)
    probs = tl.math.exp2(qk_scores - safe_max[:, None])
    row_sum = row_sum * alpha + tl.sum(probs, axis=1)
    probs_cast = probs.to(OUT_DTYPE)
    acc0 = tl.dot(probs_cast, key0, acc0 * alpha[:, None], out_dtype=tl.float32)
    acc1 = tl.dot(probs_cast, key1, acc1 * alpha[:, None], out_dtype=tl.float32)
    acc2 = tl.dot(probs_cast, key2, acc2 * alpha[:, None], out_dtype=tl.float32)
    acc3 = tl.dot(probs_cast, key3, acc3 * alpha[:, None], out_dtype=tl.float32)
    acc4 = tl.dot(probs_cast, key4, acc4 * alpha[:, None], out_dtype=tl.float32)
    acc5 = tl.dot(probs_cast, key5, acc5 * alpha[:, None], out_dtype=tl.float32)
    acc6 = tl.dot(probs_cast, key6, acc6 * alpha[:, None], out_dtype=tl.float32)
    acc7 = tl.dot(probs_cast, key7, acc7 * alpha[:, None], out_dtype=tl.float32)
    return acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7, next_max, row_sum


@triton.jit(
    do_not_specialize=[
        "num_splits",
        "num_kv_slots",
        "topk_len",
        "extra_kv_slots",
        "extra_topk_len",
        "tiles_per_split",
        "sm_scale_log2",
        "topk_len_div",
        "sq_inner",
        "max_blocks",
    ]
)
def _mla_bf16_partials(
    q_ptr,
    kv_ptr,
    indices_ptr,
    topk_len_ptr,
    extra_kv_ptr,
    extra_indices_ptr,
    extra_topk_len_ptr,
    block_table_ptr,
    cache_seqlens_ptr,
    attn_sink_ptr,
    output_ptr,
    out_max_ptr,
    out_lse_or_sum_ptr,
    num_splits,
    num_kv_slots,
    topk_len,
    extra_kv_slots,
    extra_topk_len,
    tiles_per_split,
    sm_scale_log2,
    stride_q_token,
    stride_q_head,
    stride_kv_token,
    stride_idx_token,
    stride_extra_kv_token,
    stride_extra_idx_token,
    stride_block_table,
    stride_out_token,
    stride_out_head,
    stride_stat_token,
    topk_len_div,
    sq_inner,
    max_blocks,
    HEADS: tl.constexpr,
    DQK: tl.constexpr,
    SINGLE_SPLIT: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    HAS_TOPK_LEN: tl.constexpr,
    HAS_EXTRA: tl.constexpr,
    HAS_EXTRA_LEN: tl.constexpr,
    HAS_SINK: tl.constexpr,
    IS_DENSE: tl.constexpr,
    CAUSAL: tl.constexpr,
    WRITE_MAX: tl.constexpr,
    LSE_BHS: tl.constexpr,
    USE_I32_KV: tl.constexpr,
    BLOCK_HEADS: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    token_idx = tl.program_id(0).to(tl.int64)
    program_idx = tl.program_id(1)
    split_idx = program_idx % num_splits
    head_indices = (program_idx // num_splits) * BLOCK_HEADS + tl.arange(0, BLOCK_HEADS)
    head_mask = head_indices < HEADS
    col_offsets = tl.arange(0, 64)
    key_offsets = tl.arange(0, BLOCK_K)
    HAS_ROPE: tl.constexpr = DQK == 576

    q_row_ptr = (
        q_ptr + token_idx * stride_q_token + head_indices[:, None] * stride_q_head
    )

    row_max = tl.full((BLOCK_HEADS,), float("-inf"), dtype=tl.float32)
    row_sum = tl.zeros((BLOCK_HEADS,), dtype=tl.float32)
    acc0 = tl.zeros((BLOCK_HEADS, 64), dtype=tl.float32)
    acc1 = tl.zeros((BLOCK_HEADS, 64), dtype=tl.float32)
    acc2 = tl.zeros((BLOCK_HEADS, 64), dtype=tl.float32)
    acc3 = tl.zeros((BLOCK_HEADS, 64), dtype=tl.float32)
    acc4 = tl.zeros((BLOCK_HEADS, 64), dtype=tl.float32)
    acc5 = tl.zeros((BLOCK_HEADS, 64), dtype=tl.float32)
    acc6 = tl.zeros((BLOCK_HEADS, 64), dtype=tl.float32)
    acc7 = tl.zeros((BLOCK_HEADS, 64), dtype=tl.float32)

    batch_id = token_idx // topk_len_div if topk_len_div > 1 else token_idx
    if IS_DENSE:
        seq_len = tl.load(cache_seqlens_ptr + batch_id)
        kv_end = tl.maximum(
            0,
            (
                tl.minimum(
                    seq_len,
                    seq_len - sq_inner + (token_idx % sq_inner).to(tl.int32) + 1,
                )
                if CAUSAL
                else seq_len
            ),
        )
        num_main_tiles = tl.cdiv(kv_end, BLOCK_K)
        num_extra_tiles = 0
    else:
        effective_len = (
            tl.maximum(0, tl.minimum(tl.load(topk_len_ptr + batch_id), topk_len))
            if HAS_TOPK_LEN
            else topk_len
        )
        num_main_tiles = tl.cdiv(topk_len, BLOCK_K)
        num_extra_tiles = tl.cdiv(extra_topk_len, BLOCK_K) if HAS_EXTRA else 0
        effective_extra_len = (
            tl.maximum(
                0,
                tl.minimum(tl.load(extra_topk_len_ptr + batch_id), extra_topk_len),
            )
            if (HAS_EXTRA and HAS_EXTRA_LEN)
            else extra_topk_len
        )

    tile_start = split_idx * tiles_per_split
    tile_stop = tl.minimum(
        tile_start + tiles_per_split, num_main_tiles + num_extra_tiles
    )

    for tile_idx in tl.range(tile_start, tl.minimum(tile_stop, num_main_tiles)):
        slot_pos = tile_idx * BLOCK_K + key_offsets
        if IS_DENSE:
            is_valid = slot_pos < kv_end
            logical_block = tl.where(is_valid, slot_pos // PAGE_SIZE, 0)
            physical_block = tl.load(
                block_table_ptr + batch_id * stride_block_table + logical_block,
                is_valid & (logical_block < max_blocks),
                other=-1,
            )
            kv_ids = physical_block.to(tl.int64) * PAGE_SIZE + (slot_pos % PAGE_SIZE)
            is_valid = is_valid & (physical_block >= 0) & (kv_ids < num_kv_slots)
        else:
            in_len = slot_pos < effective_len
            raw_idx = tl.load(
                indices_ptr + token_idx * stride_idx_token + slot_pos,
                in_len,
                other=-1,
            )
            is_valid = in_len & (raw_idx >= 0) & (raw_idx < num_kv_slots)
            kv_ids = raw_idx.to(tl.int64)
        acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7, row_max, row_sum = (
            _bf16_tile_step(
                q_row_ptr,
                head_mask,
                kv_ptr,
                tl.where(is_valid, kv_ids, 0),
                is_valid,
                stride_kv_token,
                sm_scale_log2,
                acc0,
                acc1,
                acc2,
                acc3,
                acc4,
                acc5,
                acc6,
                acc7,
                row_max,
                row_sum,
                col_offsets,
                HAS_ROPE,
                USE_I32_KV,
                q_ptr.dtype.element_ty,
            )
        )

    if HAS_EXTRA:
        for tile_idx in tl.range(
            tl.maximum(tile_start - num_main_tiles, 0),
            tl.maximum(tile_stop - num_main_tiles, 0),
        ):
            slot_pos = tile_idx * BLOCK_K + key_offsets
            in_len = slot_pos < effective_extra_len
            raw_idx = tl.load(
                extra_indices_ptr + token_idx * stride_extra_idx_token + slot_pos,
                in_len,
                other=-1,
            )
            is_valid = in_len & (raw_idx >= 0) & (raw_idx < extra_kv_slots)
            acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7, row_max, row_sum = (
                _bf16_tile_step(
                    q_row_ptr,
                    head_mask,
                    extra_kv_ptr,
                    tl.where(is_valid, raw_idx.to(tl.int64), 0),
                    is_valid,
                    stride_extra_kv_token,
                    sm_scale_log2,
                    acc0,
                    acc1,
                    acc2,
                    acc3,
                    acc4,
                    acc5,
                    acc6,
                    acc7,
                    row_max,
                    row_sum,
                    col_offsets,
                    HAS_ROPE,
                    USE_I32_KV,
                    q_ptr.dtype.element_ty,
                )
            )

    peak_ln = row_max * _LN2
    if SINGLE_SPLIT:
        row_has_valid = row_sum > 0.0
        safe_max = tl.where(row_has_valid, row_max, 0.0)
        if HAS_SINK:
            sink_vals = tl.load(
                attn_sink_ptr + head_indices, head_mask, other=float("-inf")
            )
            inv_denom = tl.where(
                row_has_valid,
                1.0 / (row_sum + tl.math.exp2(sink_vals * _LOG2E - safe_max)),
                0.0,
            )
        else:
            inv_denom = tl.where(
                row_has_valid, 1.0 / tl.where(row_has_valid, row_sum, 1.0), 0.0
            )
        out_row_ptr = (
            output_ptr
            + token_idx * stride_out_token
            + head_indices[:, None] * stride_out_head
        )
        out_dtype = output_ptr.dtype.element_ty
        tl.store(
            out_row_ptr + (0 + col_offsets[None, :]),
            (acc0 * inv_denom[:, None]).to(out_dtype),
            head_mask[:, None],
        )
        tl.store(
            out_row_ptr + (64 + col_offsets[None, :]),
            (acc1 * inv_denom[:, None]).to(out_dtype),
            head_mask[:, None],
        )
        tl.store(
            out_row_ptr + (128 + col_offsets[None, :]),
            (acc2 * inv_denom[:, None]).to(out_dtype),
            head_mask[:, None],
        )
        tl.store(
            out_row_ptr + (192 + col_offsets[None, :]),
            (acc3 * inv_denom[:, None]).to(out_dtype),
            head_mask[:, None],
        )
        tl.store(
            out_row_ptr + (256 + col_offsets[None, :]),
            (acc4 * inv_denom[:, None]).to(out_dtype),
            head_mask[:, None],
        )
        tl.store(
            out_row_ptr + (320 + col_offsets[None, :]),
            (acc5 * inv_denom[:, None]).to(out_dtype),
            head_mask[:, None],
        )
        tl.store(
            out_row_ptr + (384 + col_offsets[None, :]),
            (acc6 * inv_denom[:, None]).to(out_dtype),
            head_mask[:, None],
        )
        tl.store(
            out_row_ptr + (448 + col_offsets[None, :]),
            (acc7 * inv_denom[:, None]).to(out_dtype),
            head_mask[:, None],
        )
        if WRITE_MAX:
            tl.store(
                out_max_ptr + token_idx * stride_stat_token + head_indices,
                tl.where(row_has_valid, peak_ln, float("-inf")),
                head_mask,
            )
        lse_val = tl.where(
            row_has_valid,
            peak_ln + tl.math.log(tl.where(row_has_valid, row_sum, 1.0)),
            float("inf"),
        )
        if LSE_BHS:
            tl.store(
                out_lse_or_sum_ptr
                + ((token_idx // sq_inner) * HEADS + head_indices) * sq_inner
                + (token_idx % sq_inner),
                lse_val,
                head_mask,
            )
        else:
            tl.store(
                out_lse_or_sum_ptr + token_idx * stride_stat_token + head_indices,
                lse_val,
                head_mask,
            )
    else:
        partial_row = (token_idx * num_splits + split_idx) * HEADS + head_indices
        partial_base = output_ptr + partial_row[:, None] * _HEAD_DIM_V_C
        tl.store(partial_base + (0 + col_offsets[None, :]), acc0, head_mask[:, None])
        tl.store(partial_base + (64 + col_offsets[None, :]), acc1, head_mask[:, None])
        tl.store(partial_base + (128 + col_offsets[None, :]), acc2, head_mask[:, None])
        tl.store(partial_base + (192 + col_offsets[None, :]), acc3, head_mask[:, None])
        tl.store(partial_base + (256 + col_offsets[None, :]), acc4, head_mask[:, None])
        tl.store(partial_base + (320 + col_offsets[None, :]), acc5, head_mask[:, None])
        tl.store(partial_base + (384 + col_offsets[None, :]), acc6, head_mask[:, None])
        tl.store(partial_base + (448 + col_offsets[None, :]), acc7, head_mask[:, None])
        tl.store(out_max_ptr + partial_row, peak_ln, head_mask)
        tl.store(out_lse_or_sum_ptr + partial_row, row_sum, head_mask)


# ============================================================================
# Shared dispatch helpers
# ============================================================================


def _can_native_run(
    use_tle: bool,
    arch: str,
    q_3d: torch.Tensor,
    out_3d: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    num_kv_slots: int,
    page_size: int = 1,
    need_pow2_page_size: bool = False,
    extra_kv: Optional[torch.Tensor] = None,
    extra_indices: Optional[torch.Tensor] = None,
    extra_kv_slots: int = 0,
    extra_page_size: int = 1,
) -> bool:
    def _cache_supported(cache_tensor, total_slots, ps):
        return (
            cache_tensor.is_contiguous()
            and cache_tensor.data_ptr() % 16 == 0
            and 0 < total_slots < 2**31
            and (not need_pow2_page_size or (ps > 0 and (ps & (ps - 1)) == 0))
        )

    return (
        use_tle
        and arch == "gfx936"
        and q_3d.is_contiguous()
        and q_3d.data_ptr() % 16 == 0
        and out_3d.is_contiguous()
        and out_3d.data_ptr() % 16 == 0
        and indices.is_contiguous()
        and indices.data_ptr() % 4 == 0
        and _cache_supported(kv, num_kv_slots, page_size)
        and (
            extra_kv is None
            or (
                extra_indices is not None
                and extra_indices.is_contiguous()
                and extra_indices.data_ptr() % 4 == 0
                and _cache_supported(extra_kv, extra_kv_slots, extra_page_size)
            )
        )
    )


def _run_native_sparse(
    q_3d: torch.Tensor,
    kv_main: torch.Tensor,
    idx_main: torch.Tensor,
    num_kv_slots_main: int,
    sm_scale: float,
    attn_sink: Optional[torch.Tensor],
    topk_length: Optional[torch.Tensor],
    output: torch.Tensor,
    out_max: Optional[torch.Tensor],
    out_lse: torch.Tensor,
    *,
    kv_fmt: str,
    page_size: int,
    cu_count: int,
    write_max: bool,
    lse_bhs: bool,
    sq_inner: int,
    topk_len_div: int,
    tle_alloc,
    tle_local_ptr,
    extra_kv: Optional[torch.Tensor] = None,
    extra_indices: Optional[torch.Tensor] = None,
    extra_kv_slots: int = 0,
    extra_page_size: int = 1,
    extra_topk_length: Optional[torch.Tensor] = None,
):
    tokens, heads, _ = q_3d.shape
    one_wave = heads <= 16
    block_heads, block_k = (16, 16) if one_wave else (64, 32)
    head_tiles = (heads + block_heads - 1) // block_heads
    topk = idx_main.shape[-1]
    extra_topk = extra_indices.shape[-1] if extra_indices is not None else 0
    has_extra = extra_kv is not None and extra_topk > 0
    main_tiles = (topk + block_k - 1) // block_k
    extra_tiles = ((extra_topk + block_k - 1) // block_k) if has_extra else 0
    total_tiles = main_tiles + extra_tiles
    target_ctas = (4 * cu_count) if one_wave else cu_count
    max_cap = 32 if (tokens * head_tiles <= 2 and total_tiles >= 64) else 16
    splits = _choose_splits(
        tokens,
        head_tiles,
        total_tiles,
        heads,
        cu_count,
        min_tiles=4,
        max_cap=max_cap,
        target_ctas=target_ctas,
    )
    if has_extra and splits < 4:
        splits = 1
    main_splits = (
        max(1, min(splits - 1, round(splits * main_tiles / max(1, total_tiles))))
        if (has_extra and splits > 1 and main_tiles > 0)
        else (0 if has_extra and splits > 1 else splits)
    )
    partials, partial_max, partial_sum = (
        _alloc_partials(tokens, splits, heads, q_3d.device)
        if splits > 1
        else (output, out_max, out_lse)
    )
    stream_handle = torch.cuda.current_stream(q_3d.device).cuda_stream

    _launch_native_gfx936(
        q_3d,
        kv_main,
        idx_main,
        topk_length,
        attn_sink,
        partials,
        partial_max,
        partial_sum,
        sm_scale,
        splits,
        write_max=write_max,
        tle_alloc=tle_alloc,
        tle_local_ptr=tle_local_ptr,
        lse_bhs=lse_bhs,
        sq_inner=sq_inner,
        topk_len_div=topk_len_div,
        kv_fmt=kv_fmt,
        num_kv_slots=num_kv_slots_main,
        page_size=page_size,
        one_wave=one_wave,
        extra_kv=extra_kv if has_extra else None,
        extra_indices=extra_indices if has_extra else None,
        extra_topk_length=extra_topk_length if has_extra else None,
        extra_kv_slots=extra_kv_slots,
        extra_page_size=extra_page_size,
        main_splits=main_splits,
        stream=stream_handle,
    )
    if splits > 1:
        _launch_merge(
            partials,
            partial_max,
            partial_sum,
            attn_sink,
            output,
            out_max,
            out_lse,
            tokens,
            heads,
            splits,
            write_max,
            lse_bhs,
            sq_inner,
            output.stride(0),
            output.stride(1),
            out_lse.stride(0) if not lse_bhs else heads,
            use_tle=True,
            stream=stream_handle,
        )


def _run_bf16_sparse(
    q_3d: torch.Tensor,
    kv_3d: torch.Tensor,
    idx_3d: torch.Tensor,
    sm_scale: float,
    attn_sink: Optional[torch.Tensor],
    topk_length: Optional[torch.Tensor],
    output: torch.Tensor,
    out_max: Optional[torch.Tensor],
    out_lse: torch.Tensor,
    *,
    write_max: bool,
    lse_bhs: bool,
    sq_inner: int,
    topk_len_div: int,
    extra_kv_3d: Optional[torch.Tensor] = None,
    extra_idx_3d: Optional[torch.Tensor] = None,
    extra_topk_length: Optional[torch.Tensor] = None,
):
    version, explicit = _resolve_version()
    use_tle = version == "v1"
    tokens, heads, d_qk = q_3d.shape
    num_kv_slots, topk = kv_3d.shape[0], idx_3d.shape[-1]
    extra_topk = extra_idx_3d.shape[-1] if extra_idx_3d is not None else 0
    if tokens == 0:
        return
    if (num_kv_slots == 0 or topk == 0) and extra_topk == 0:
        output.zero_()
        if write_max and out_max is not None:
            out_max.fill_(float("-inf"))
        out_lse.fill_(float("inf"))
        return

    arch, cu_count = _device_info(q_3d.device.index or 0)
    tle_pair = _load_tle_gpu(explicit) if use_tle else None
    use_native = tle_pair is not None and _can_native_run(
        use_tle,
        arch,
        q_3d,
        output,
        kv_3d,
        idx_3d,
        num_kv_slots,
        extra_kv=extra_kv_3d,
        extra_indices=extra_idx_3d,
        extra_kv_slots=extra_kv_3d.shape[0] if extra_kv_3d is not None else 0,
    )

    if use_native:
        _run_native_sparse(
            q_3d,
            kv_3d,
            idx_3d,
            num_kv_slots,
            float(sm_scale),
            attn_sink,
            topk_length,
            output,
            out_max,
            out_lse,
            kv_fmt="bf16",
            page_size=1,
            cu_count=cu_count,
            write_max=write_max,
            lse_bhs=lse_bhs,
            sq_inner=sq_inner,
            topk_len_div=topk_len_div,
            tle_alloc=tle_pair[0],
            tle_local_ptr=tle_pair[1],
            extra_kv=extra_kv_3d,
            extra_indices=extra_idx_3d,
            extra_kv_slots=extra_kv_3d.shape[0] if extra_kv_3d is not None else 0,
            extra_topk_length=extra_topk_length,
        )
        return

    with torch.cuda.device(q_3d.device):
        block_heads = 64 if heads >= 64 else (32 if heads >= 32 else 16)
        block_k = 32
        num_warps = 2 if block_heads == 16 else 4
        head_tiles = triton.cdiv(heads, block_heads)
        total_tiles = triton.cdiv(topk, block_k) + (
            triton.cdiv(extra_topk, block_k) if extra_kv_3d is not None else 0
        )
        max_cap = 32 if (tokens * head_tiles <= 4 and total_tiles >= 64) else 16
        target_ctas = 2 * cu_count
        splits = _choose_splits(
            tokens,
            head_tiles,
            total_tiles,
            heads,
            cu_count,
            min_tiles=4,
            max_cap=max_cap,
            target_ctas=target_ctas,
        )
        partials, partial_max, partial_sum = (
            _alloc_partials(tokens, splits, heads, q_3d.device)
            if splits > 1
            else (output, out_max, out_lse)
        )
        use_i32_kv = num_kv_slots * max(1, kv_3d.stride(0)) + d_qk < (1 << 31) and (
            extra_kv_3d is None
            or extra_kv_3d.shape[0] * max(1, extra_kv_3d.stride(0)) + d_qk < (1 << 31)
        )

        _mla_bf16_partials[(tokens, head_tiles * splits)](
            q_3d,
            kv_3d,
            idx_3d,
            topk_length if topk_length is not None else idx_3d,
            extra_kv_3d if extra_kv_3d is not None else kv_3d,
            extra_idx_3d if extra_idx_3d is not None else idx_3d,
            extra_topk_length if extra_topk_length is not None else idx_3d,
            idx_3d,
            idx_3d,
            attn_sink if attn_sink is not None else q_3d,
            partials,
            partial_max if (write_max or splits > 1) else partial_sum,
            partial_sum,
            splits,
            num_kv_slots,
            topk,
            extra_kv_3d.shape[0] if extra_kv_3d is not None else 0,
            extra_topk,
            max(1, triton.cdiv(total_tiles, splits)),
            float(sm_scale) * math.log2(math.e),
            q_3d.stride(0),
            q_3d.stride(1),
            kv_3d.stride(0),
            idx_3d.stride(0),
            extra_kv_3d.stride(0) if extra_kv_3d is not None else 0,
            extra_idx_3d.stride(0) if extra_idx_3d is not None else 0,
            0,
            output.stride(0),
            output.stride(1),
            out_lse.stride(0) if not lse_bhs else heads,
            topk_len_div,
            sq_inner,
            0,
            HEADS=heads,
            DQK=d_qk,
            SINGLE_SPLIT=splits == 1,
            PAGE_SIZE=1,
            HAS_TOPK_LEN=topk_length is not None,
            HAS_EXTRA=extra_kv_3d is not None,
            HAS_EXTRA_LEN=extra_topk_length is not None,
            HAS_SINK=attn_sink is not None,
            IS_DENSE=False,
            CAUSAL=False,
            WRITE_MAX=write_max,
            LSE_BHS=lse_bhs,
            USE_I32_KV=use_i32_kv,
            BLOCK_HEADS=block_heads,
            BLOCK_K=block_k,
            num_warps=num_warps,
            num_stages=1,
            kpack=2,
            matrix_instr_nonkdim=16,
        )
        if splits > 1:
            _launch_merge(
                partials,
                partial_max,
                partial_sum,
                attn_sink,
                output,
                out_max,
                out_lse,
                tokens,
                heads,
                splits,
                write_max,
                lse_bhs,
                sq_inner,
                output.stride(0),
                output.stride(1),
                out_lse.stride(0) if not lse_bhs else heads,
                use_tle=use_tle,
            )


def _device_arch(device: torch.device) -> str:
    arch = getattr(torch.cuda.get_device_properties(device), "gcnArchName", "")
    return arch.partition(":")[0]


def _is_gfx936(device: torch.device) -> bool:
    return (
        device.type == "cuda"
        and torch.version.hip is not None
        and _device_arch(device) == "gfx936"
    )


def _flash_mla_sparse_fwd_gfx936(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    sm_scale: float,
    d_v: int = 512,
    attn_sink: Optional[torch.Tensor] = None,
    topk_length: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sparse MLA forward kernel specialized for Hygon BW1000 (gfx936)."""
    _resolve_version()
    if q.ndim != 3 or kv.ndim != 3 or indices.ndim != 3:
        raise ValueError("q, kv, and indices must be 3D tensors")
    if kv.device != q.device or indices.device != q.device:
        raise ValueError("q, kv, and indices must be on the same device")
    if q.stride(-1) != 1 or kv.stride(-1) != 1 or indices.stride(-1) != 1:
        raise ValueError("q, kv, and indices must have stride(-1) == 1")
    seq_q, num_heads_q, head_dim_k = q.shape
    if (
        kv.shape[1:] != (1, head_dim_k)
        or d_v != _HEAD_DIM_V
        or head_dim_k not in (512, 576)
    ):
        raise ValueError(
            f"Unsupported shapes q={tuple(q.shape)}, kv={tuple(kv.shape)}, d_v={d_v}"
        )
    if q.dtype not in (torch.bfloat16, torch.float16) or kv.dtype != q.dtype:
        raise TypeError("q and kv must share dtype bfloat16 or float16")
    if (
        indices.dtype != torch.int32
        or indices.shape[:2] != (seq_q, 1)
        or not math.isfinite(float(sm_scale))
    ):
        raise ValueError(
            "indices must be int32 [s_q, 1, topk] and sm_scale must be finite"
        )
    if attn_sink is not None:
        if attn_sink.device != q.device:
            raise ValueError("attn_sink must be on the same device as q")
        if (
            attn_sink.dtype != torch.float32
            or attn_sink.shape != (num_heads_q,)
            or attn_sink.stride(-1) != 1
        ):
            raise ValueError(f"attn_sink must be contiguous float32 ({num_heads_q},)")
    if topk_length is not None:
        if topk_length.device != q.device:
            raise ValueError("topk_length must be on the same device as q")
        if (
            topk_length.dtype != torch.int32
            or topk_length.shape != (seq_q,)
            or topk_length.stride(-1) != 1
        ):
            raise ValueError(f"topk_length must be contiguous int32 ({seq_q},)")

    output = torch.empty((seq_q, num_heads_q, d_v), dtype=q.dtype, device=q.device)
    max_logits = torch.empty((seq_q, num_heads_q), dtype=torch.float32, device=q.device)
    lse = torch.empty((seq_q, num_heads_q), dtype=torch.float32, device=q.device)
    if seq_q > 0:
        _run_bf16_sparse(
            q,
            kv,
            indices,
            float(sm_scale),
            attn_sink,
            topk_length,
            output,
            max_logits,
            lse,
            write_max=True,
            lse_bhs=False,
            sq_inner=1,
            topk_len_div=1,
        )
    return output, max_logits, lse


def _flash_mla_sparse_fwd_default(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    sm_scale: float,
    d_v: int = 512,
    attn_sink: Optional[torch.Tensor] = None,
    topk_length: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sparse attention prefill kernel; see flaggems_vllm.ops.flashmla_sparse."""
    assert q.is_contiguous() and kv.is_contiguous() and indices.is_contiguous()
    assert (
        q.dtype == torch.bfloat16
        and kv.dtype == torch.bfloat16
        and indices.dtype == torch.int32
    )
    SQ, HQ, DQK = q.shape
    SKV, HKV, _ = kv.shape

    assert d_v == 512, "Unsupported d_v"
    DV = d_v

    assert kv.shape[-1] == DQK
    _, _, TOPK = indices.shape
    assert indices.shape == (SQ, HKV, TOPK)
    if attn_sink is not None:
        assert attn_sink.is_contiguous()
        assert attn_sink.dtype == torch.float32
        assert attn_sink.shape == (HQ,), "attn_sink error shape"
    if topk_length is not None:
        assert topk_length.is_contiguous()
        assert topk_length.dtype == torch.int32
        assert topk_length.shape == (SQ,), "topk_length error shape"

    assert HKV == 1, "h_kv is expected to be 1"
    assert HQ == 64 or HQ == 128, "Unsupported h_q"
    assert DQK == 576 or DQK == 512, "Unsupported d_qk"

    output = torch.empty((SQ, HQ, DV), device=q.device, dtype=q.dtype)
    max_logits = torch.empty((SQ, HQ), device=q.device, dtype=torch.float32)
    lse = torch.empty((SQ, HQ), device=q.device, dtype=torch.float32)
    if SQ == 0:
        return output, max_logits, lse

    device_index = q.device.index
    if device_index is None:
        device_index = torch_device_fn.current_device()
    stream = _raw_stream(device_index) if _raw_stream is not None else None
    block_k, block_d, nsplit, chunk = _plan(SQ, HQ, TOPK, DQK, _cu_count(device_index))
    if nsplit > 1:
        if stream is None:  # cannot tell callers apart, do not share scratch
            o_part = torch.empty(
                (SQ * nsplit * HQ, DV), device=q.device, dtype=torch.float32
            )
            ml_part = torch.empty(
                (SQ * nsplit * HQ, 2), device=q.device, dtype=torch.float32
            )
        else:
            o_part, ml_part = _split_workspace(q.device, stream, SQ * nsplit * HQ, DV)
    else:
        o_part = ml_part = output  # unused

    # The key names everything the replay plan fixes: the device whose module
    # and function it holds, the plan itself, the shapes it was specialized
    # against, the optional operands that select a kernel variant, and the
    # per-tensor specialization bits.
    key = (
        device_index,
        SQ,
        HQ,
        TOPK,
        DQK,
        SKV,
        nsplit,
        chunk,
        block_k,
        block_d,
        attn_sink is not None,
        topk_length is not None,
        _spec_bits((q, kv, indices, attn_sink, topk_length)),
    )
    entry = (
        _LAUNCH_CACHE.get(key)
        if _raw_stream is not None and _replay_allowed()
        else False
    )

    if entry is None or entry is False:
        # Only the cold and portable paths need the strides; a replay keeps them.
        q_s0, q_s1, _ = q.stride()
        kv_s0 = kv.stride(0)
        idx_s0 = indices.stride(0)
        out_s0, out_s1, _ = output.stride()
        ml_s0 = max_logits.stride(0)
        lse_s0 = lse.stride(0)

    def _fwd_args(last):
        return (
            q,
            kv,
            indices,
            attn_sink,
            topk_length,
            sm_scale * LOG2E,
            output,
            max_logits,
            lse,
            o_part,
            ml_part,
            q_s0,
            q_s1,
            kv_s0,
            idx_s0,
            out_s0,
            out_s1,
            ml_s0,
            lse_s0,
            SKV,
            TOPK,
            nsplit,
            last,
        )

    # The KV tile fits in LDS whole only at this block size. Keeping it there
    # lets QK and PV read the gathered rows once instead of twice, which is the
    # difference between the two layouts' gather traffic.
    lds_tile = HAS_TLE and DQK == DV == 512 and nsplit == 1 and chunk > 1

    def _fwd_launch():
        fwd_options = _backend_launch_options(DQK, nsplit > 1, chunk == 1)
        if lds_tile:
            # The tile is [16, 512] in LDS; split the work item's key range at
            # the same 16-row granularity.
            lds_chunk = triton.cdiv(chunk * block_k, 16)
            # The tile is written through a TLE local buffer, which owns the
            # shared layout; the register-transpose path assumes a plain
            # converted tensor and must stay off.
            lds_options = {
                k: v
                for k, v in fwd_options.items()
                if k not in ("in_thread_transpose", "fold_load_to_dot_operand")
            }
            args = _fwd_args(lds_chunk)
            launched = _LDS_FWD_KERNEL[(SQ * (HQ // BLOCK_H),)](
                *args,
                HQ=HQ,
                DQK=DQK,
                HAVE_ATTN_SINK=attn_sink is not None,
                HAVE_TOPK_LENGTH=topk_length is not None,
                PARTIAL=False,
                BH=BLOCK_H,
                BK=16,
                BD=128,
                DV=DV,
                RESCALE_PERIOD=RESCALE_PERIOD if lds_chunk > 1 else 0,
                num_warps=_NUM_WARPS,
                num_stages=_NUM_STAGES,
                waves_per_eu=1,
                # The LDS path prefers the deep ds80 tier across the KV range.
                **dict(
                    lds_options,
                    lds_dot_operands=True,
                    sched_latency="mmac5-ds80",
                ),
            )
            return _compiled_kernel(launched), args
        args = _fwd_args(chunk)
        launched = _FWD_KERNEL[(SQ * nsplit * (HQ // BLOCK_H),)](
            *args,
            HQ=HQ,
            DQK=DQK,
            HAVE_ATTN_SINK=attn_sink is not None,
            HAVE_TOPK_LENGTH=topk_length is not None,
            PARTIAL=nsplit > 1,
            BH=BLOCK_H,
            BK=block_k,
            BD=block_d,
            DV=DV,
            RESCALE_PERIOD=RESCALE_PERIOD if chunk > 1 else 0,
            SINGLE_BLOCK=chunk == 1 and nsplit == 1,
            # Only where the loop actually iterates: with one key block the tile
            # is never re-read from cache, so the second read is a second miss.
            # Not at DQK=576, where the deeper K extent makes the second read
            # lose across the TOPK band.
            QK_TRANSPOSED=QK_TRANSPOSED and DQK == DV and chunk > 1,
            num_warps=_NUM_WARPS,
            num_stages=_NUM_STAGES,
            # Three waves only pays on the DQK=512 multi-block path; it is flat
            # on the peeled body and costs at DQK=576.
            waves_per_eu=(
                _WAVES_PER_EU
                if QK_TRANSPOSED and DQK == DV and chunk > 1
                else _WAVES_SINGLE if fwd_options.get("gfx938_sched_model_v2") else 1
            ),
            **fwd_options,
        )
        return _compiled_kernel(launched), args

    def _combine_launch():
        args = (
            o_part,
            ml_part,
            attn_sink,
            output,
            max_logits,
            lse,
            out_s0,
            out_s1,
            ml_s0,
            lse_s0,
        )
        launched = _hcu_sparse_mla_combine_kernel[(SQ * HQ // 8,)](
            *args,
            HQ=HQ,
            DV=DV,
            NSPLIT=nsplit,
            HAVE_ATTN_SINK=attn_sink is not None,
            BHC=8,
            num_warps=4,
            num_stages=1,
        )
        return _compiled_kernel(launched), args

    if entry is None:
        with torch_device_fn.device(q.device):
            fwd = _capture_launch(_fwd_launch, 11, (SQ * nsplit * (HQ // BLOCK_H),))
            cmb = (
                _capture_launch(_combine_launch, 6, (SQ * HQ // 8,))
                if nsplit > 1
                else None
            )
        # A missing plan means the launch was not replayable; remember that so
        # the portable path is taken without retrying.
        _LAUNCH_CACHE[key] = (
            (fwd, cmb) if fwd is not None and (nsplit == 1 or cmb) else False
        )
        return output, max_logits, lse

    if entry is False:  # portable path
        with torch_device_fn.device(q.device):
            _fwd_launch()
            if nsplit > 1:
                _combine_launch()
        return output, max_logits, lse

    fwd_plan, cmb_plan = entry
    if torch_device_fn.current_device() != device_index:
        torch_device_fn.set_device(device_index)

    _replay(
        fwd_plan,
        stream,
        (
            q,
            kv,
            indices,
            attn_sink,
            topk_length,
            sm_scale * LOG2E,
            output,
            max_logits,
            lse,
            o_part,
            ml_part,
        ),
    )

    if cmb_plan is not None:
        _replay(
            cmb_plan,
            stream,
            (o_part, ml_part, attn_sink, output, max_logits, lse),
        )

    return output, max_logits, lse


def flash_mla_sparse_fwd(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    sm_scale: float,
    d_v: int = 512,
    attn_sink: Optional[torch.Tensor] = None,
    topk_length: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sparse MLA forward kernel on Hygon DCU, dispatched by gfx architecture.

    Same ABI and semantics as ``flaggems_vllm.ops.flashmla_sparse``.
    """
    logger.debug("GEMS_HYGON FLASH_MLA_SPARSE_FWD")
    if _is_gfx936(q.device):
        return _flash_mla_sparse_fwd_gfx936(
            q,
            kv,
            indices,
            sm_scale,
            d_v=d_v,
            attn_sink=attn_sink,
            topk_length=topk_length,
        )
    return _flash_mla_sparse_fwd_default(
        q,
        kv,
        indices,
        sm_scale,
        d_v=d_v,
        attn_sink=attn_sink,
        topk_length=topk_length,
    )
