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
* The accumulator is rescaled only when the running max grows, which removes a
  [BH, DV] multiply from almost every iteration. The result is the exact online
  softmax, not an approximation.
* Few query tokens are spread over the CUs by splitting TOPK; the partial
  results are recombined by a second kernel.
"""

import collections
import functools
import sys
from types import BuiltinFunctionType
from typing import NamedTuple, Optional, Tuple

import torch
import triton
import triton.language as tl

from flaggems_vllm.runtime import torch_device_fn
from flaggems_vllm.utils import libentry

try:
    from triton import knobs
except ImportError:
    knobs = None

# Probe the TLE primitives and GPU API this kernel needs via
# tle_api.is_tle_supported so builds without them still import cleanly.
_REQUIRED_TLE_PRIMITIVES = ("gpu.alloc", "gpu.copy", "gpu.local_ptr")
_REQUIRED_TLE_GPU_ATTRIBUTES = ("smem", "async_commit_group", "async_wait_group")


def _probe_tle() -> Tuple[bool, str]:
    try:
        import triton.experimental.tle as tle_api
        import triton.experimental.tle.language as tle
    except Exception as exc:
        return False, f"triton.experimental.tle unavailable: {exc}"
    try:
        supported = tle_api.is_tle_supported(_REQUIRED_TLE_PRIMITIVES)
    except Exception as exc:
        return False, f"TLE capability probe failed: {exc}"
    if not supported:
        missing = [
            name
            for name in _REQUIRED_TLE_PRIMITIVES
            if not tle_api.is_tle_supported(name)
        ]
        detail = ", ".join(missing) if missing else ", ".join(_REQUIRED_TLE_PRIMITIVES)
        return False, f"compiler does not support {detail}"
    gpu = getattr(tle, "gpu", None)
    missing = [name for name in _REQUIRED_TLE_GPU_ATTRIBUTES if not hasattr(gpu, name)]
    if missing:
        return (
            False,
            f"triton build lacks required TLE gpu attribute(s): {', '.join(missing)}",
        )
    return True, ""


HAS_TLE, TLE_DISABLED_REASON = _probe_tle()
if HAS_TLE:
    import triton.experimental.tle.language as tle
else:
    tle = None

LOG2E = 1.4426950408889634
LN2 = tl.constexpr(0.6931471805599453)
# Finite, so a fully masked block yields no NaN from exp2 without extra selects.
M_FLOOR = tl.constexpr(-1.0e30)
# Above this a row's sum has left f32 headroom and the work item is swept again.
L_LIMIT = tl.constexpr(1.0e19)

BLOCK_H = 64
# 512 prefers the narrow block (119 -> 45 spills, +3%); at 576 the extra pe
# columns make per-iteration cost dominate (15% slower).
BLOCK_K_BY_DQK = {512: 32, 576: 64}
# TOPK in one block peels the loop and stops spilling (41 vs 134), worth ~1.4x.
BLOCK_K_SINGLE = 128
BLOCK_D = 128
# At 32 KiB the single-block tile leaves room for only two work groups per CU;
# halving it buys a third and fourth (1.08-1.11x on TOPK=128). Multi-block pays
# for the extra chunks on every iteration.
BLOCK_D_SINGLE = 64
_NUM_WARPS = 4
# Above 4 the accumulator no longer fits 256 VGPRs and spills return (94 at 5,
# 506 at 8). Three is worth 3.5% on the DQK=512 multi-block path only.
_WAVES_PER_EU = 3
# One wave wins for the peeled body under the short LDS latency assumption; see
# the launch site.
_WAVES_SINGLE = 1
_NUM_STAGES = 1
# Detecting a growing max costs a cross-wave reduction and an s_barrier per
# iteration, so rescale on a fixed cadence. m_ref lags but m_i still tracks the
# exact running max, and the epilogue divides the lag back out. A power of two,
# since the loop tests the counter against `RESCALE_PERIOD - 1` with a mask.
RESCALE_PERIOD = 32
# Read the KV tile twice - transposed for QK, natural for PV - rather than
# transposing it in registers, which costs an LDS round trip on the critical
# path and forces the tile to spill. Affordable where the gather is not the
# constraint, as on the DeepSeek-V4.1-Flash replay.
QK_TRANSPOSED = True
# Register-limited to 3 work groups per CU, but each split costs a [HQ, DV] f32
# partial; measurements turn over at 2.
_CTAS_PER_CU = 2
# The combine kernel unrolls over the splits.
_MAX_SPLIT = 16
# Below this many key blocks per token the combine launch costs more host time
# than the split saves on the device.
_MIN_SPLIT_BLOCKS = 4
# Splitting fills the gap between live work items and the occupancy target; half
# full still wins (1.13-1.59x at 64 of 128 items), 96 and 120 already lose.
_MIN_SPLIT_GAIN = 2
# Short rows give up the peeled body too, so the turnover is an eighth of target.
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
        # topk_length is a runtime tensor. vLLM always passes topk_length; with
        # a runtime `hi` the compiler emits a real loop around the peeled body
        # and the TOPK=128 path regresses by ~15%.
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
        # The body repeats the one above instead of sharing it: a helper costs
        # 2-19x. `again` is uniform and false for any input that stays in range.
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
        # Unrolling the key-block loop twice is worth 0.9-2.9% (measured
        # 1112->1101, 1129->1097, 1123->1107 us at SKV 86k/32k/180k). It costs
        # three spill slots against the extra addressing the roll-up keeps live.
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
            # mmacs a single serial dependency along K, and that costs 5.1-5.3%:
            # measured 1157->1101, 1153->1097 and 1164->1106 us at SKV 86k/32k/180k.
            # Four chains are 14% worse and three are 17% worse, so two it is.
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

    ``kpack=2`` widens the per-lane K footprint of the MFMA operands, which pays
    off for the 512-wide rows (5-12%) but regresses the 576-wide ones, so it is
    selected per DQK.

    ``sched_latency`` makes the scheduler assume a longer LDS latency, so it
    hoists the ds_reads of the PV operand away from the mmacs that consume
    them; most of the inner loop's ``s_waitcnt lgkmcnt(0)`` barrier pairs sit
    immediately before an mmac without this hint, and with only 3 work groups
    per CU there is no other wave to cover that latency. The useful depth
    depends on how far the reads can be hoisted: the multi-block loop wants
    ``ds80`` (1.05-1.09x over ``ds32``), while the peeled single-block body has
    nothing to hide behind and the same value costs it 2-4%.

    ``waves_per_eu_exact`` makes ``waves_per_eu`` actually pin the register
    budget, which this kernel needs: without it the allocator keeps sizing for
    occupancy and spills 321 values instead of 45 (2.9x on the TOPK=128 rows).

    ``in_thread_transpose`` transposes the PV operand in registers before the
    local stores instead of reading it out of LDS two bytes at a time, worth
    1.17-1.35x here. Both are opt-in on gfx938 because they cost other kernels.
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
        # iglp_opt interleaves the MFMA stream with the KV gather and the LDS
        # reads of the transposed PV operand (4-11% on BW1101).
        options = {"schedule_hint": "attention"}
        # Fold Q's load into the dot operand layout, dropping the LDS round trip
        # it otherwise pays. Only d_qk == d_v keeps the kWidth-wide contiguous
        # read; at 576 the rope tail makes the fold cost ~20%.
        if "fold_load_to_dot_operand" in fields and dqk == 512:
            options["fold_load_to_dot_operand"] = True
        # Worth 2.3% on the peeled single-block body, but 27% and 36% worse on
        # the multi-block loop and the 576-wide query, so scoped to the former.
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
            # scheduler, so they are tuned as a pair.
            if single:
                # Under the gfx938 model the peeled body wants a much shorter
                # LDS latency and prefers ds8 (0.956x, against 0.945x at ds32
                # and 0.870x at ds64); it turns back over below ds8.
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
# `LibEntry` re-derives a cache key from all 34 kernel parameters on every call,
# specializing each tensor argument, which costs ~58us of host time against a
# ~7us launch - and on the short rows that entry overhead is most of the
# latency. A plan keeps the launcher's C entry and the stride/scalar arguments
# that stay fixed for the key; only the operand arguments and the stream are
# supplied on replay, so the key has to name everything else the plan fixes.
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
# is kept across calls: allocating it costs ~5us of host time against a ~7us
# kernel launch, and on the rows this path serves the host is most of the
# latency. One base buffer per (device, stream) grows to the largest shape seen,
# with the per-shape views cached. Keying on the stream keeps concurrent callers
# apart; within one stream the launches are ordered, so reuse is safe. The entry
# count is bounded because the stream is not stable in every caller, and the
# dict holds the only reference, so past `_MAX_WORKSPACE_STREAMS` the least
# recently used entry is dropped.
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
    Splitting costs a second kernel launch, which the replayed launcher brings
    down to ~7us of host time, so it has to buy back about that much of device
    time.
    """
    items = sq * (hq // BLOCK_H)
    target = _CTAS_PER_CU * n_cu
    saturated = items * _MIN_SPLIT_GAIN > target
    # The peeled wide block is straight-line code that does not spill, worth
    # more than the CUs it leaves idle - until there are almost no work items.
    # Measured on TOPK=128 against the vendor, trading it for a narrow block
    # split four ways: 0.83x -> 0.98x at 4 items and 0.88x at 8, but 0.78x at
    # 12 and 0.54x at 32.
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


def flash_mla_sparse_fwd(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    sm_scale: float,
    d_v: int = 512,
    attn_sink: Optional[torch.Tensor] = None,
    topk_length: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sparse attention prefill kernel; see flaggems_vllm.ops.flashmla_sparse."""
    if not HAS_TLE:
        raise NotImplementedError(
            f"Sparse MLA requires Hygon TLE: {TLE_DISABLED_REASON}"
        )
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

    # The key names everything the replay plan fixes: the plan itself, the
    # shapes it was specialized against, the optional operands that select a
    # kernel variant, and the per-tensor specialization bits.
    key = (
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
    lds_tile = DQK == DV == 512 and nsplit == 1 and chunk > 1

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
                # Tuned over the whole KV range, not just one band: ds80 is 0.4%
                # over ds64 and 0.8% over ds96/ds120, with the ranking the same
                # at SKV 86k and 180k.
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
            # is never re-read from cache, so the second read is a second miss
            # (0.831x -> 0.735x on the TOPK=128 band) while TOPK=640 gains
            # 1.022x -> 1.067x. Not at DQK=576, where the deeper K extent makes
            # the second read lose across the whole TOPK=2048 band.
            QK_TRANSPOSED=QK_TRANSPOSED and DQK == DV and chunk > 1,
            num_warps=_NUM_WARPS,
            num_stages=_NUM_STAGES,
            # Three waves only pays on the same DQK=512 multi-block path
            # (1.057x -> 1.093x); it is flat on the peeled body and costs 7% at
            # DQK=576.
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
