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

"""T-Head PPU Dense W8A8 FlashMLA with Paged KV Cache (FlagTree TLE).

All SMEM allocation, swizzling, double-buffered async DMA, QK INT8/BF16 MMA,
online softmax, analytical L1 error certification, GPU LPT scheduling, Split-K
combine, and exact FP32 repair are implemented in Triton / FlagTree TLE.

Only the u8 x s8 PV matrix multiply uses four single-instruction PPU inline-ASM
wrappers (ldmatrix, prmt, mma.m16n16k32.s32.u8.s8.s32) because flagtree-ppu
does not yet expose unsigned-by-signed tl.dot(uint8, int8).
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Optional

import torch
import triton
import triton.language as tl

from flaggems_vllm.ops.flash_mla_with_kvcache_w8a8 import (
    validate_dense_int8_inputs,
    validate_dense_outputs,
)
from flaggems_vllm.runtime.backend._thead.ops._flash_mla_dense_tle_kernels import (
    _DENSE_MAX_SAFE_SEQLEN,
    _dense_u8s8_tle_bh16_32_kernel,
    _dense_u8s8_tle_bh64_kernel,
)
from flaggems_vllm.runtime.backend._thead.ops._flash_mla_w8a8_common import (
    HEAD_DIM_NOPE,
    LN_2,
    PAGE_BLOCK_SIZE,
    PPU_W8A8_DENSE_TLE_PRIMITIVES,
    collect_bad_heads_kernel,
    is_ppu_tle_supported,
)

logger = logging.getLogger(__name__)

# Analytical L1 error bound threshold leaving margin for softmax and BF16/FP16 rounding.
_DENSE_L1_THRESH = 0.145
# Unified workspace cap (64 MiB) enforced across auto Split-K, explicit num_splits, and fallback.
MAX_DENSE_WORKSPACE_BYTES = 64 * 1024 * 1024
_CONC_SLOTS = 40
_COMBINE_GRID_SP = 32
_REPAIR_MAX_SPLIT_SLOTS = 512
_REPAIR_GRID_SLOTS = 64
_REPAIR_RSPLITS = 16
_REPAIR_UNROLL = 4
_CAL_Z_4K = 3.30
_CAL_Z_8K = 3.35
_CAL_Z_16K = 3.35
_PS_FACTOR = 250.0
_PS_ANCHOR_MUL = 0.95


@triton.jit
def _ks_and_p4_stats_kernel(
    KV,
    KS,
    Table,
    Seqlens,
    VSumSample,
    InvPS,
    KMean,
    KRms,
    kv_s0,
    kv_s1,
    ks_s0,
    ks_s1,
    bt_s0,
    FACTOR: tl.constexpr,
    ANCHOR_MUL: tl.constexpr,
    KS_CONTIG: tl.constexpr,
):
    """Estimate per-request scale stats and 4-page sampled KV moments."""
    b = tl.program_id(0)
    seqlen = tl.load(Seqlens + b)
    d512 = tl.arange(0, 512)
    if seqlen <= 0:
        tl.store(InvPS + b, FACTOR / 1e-30)
        tl.store(KMean + b, 0.0)
        tl.store(KRms + b, 0.0)
        tl.store(
            VSumSample + b.to(tl.int64) * 512 + d512, tl.zeros([512], dtype=tl.int32)
        )
        return
    n_pages = (seqlen + 63) // 64
    cols64 = tl.arange(0, 64)
    bt_base = Table + b.to(tl.int64) * bt_s0
    ksm = 0.0
    ks0_max = 1e-30
    acc = tl.zeros([512], dtype=tl.int32)
    acc_sq = tl.zeros([512], dtype=tl.int32)
    n_samp = tl.minimum(n_pages, 4)
    tok_cnt = 0
    for s in range(n_samp):
        pg_idx = (s * n_pages) // n_samp
        p = tl.load(bt_base + pg_idx).to(tl.int64)
        rem = tl.minimum(seqlen - pg_idx * 64, 64)
        ks_ptr = (
            KS + p * ks_s0 + cols64 if KS_CONTIG else KS + p * ks_s0 + cols64 * ks_s1
        )
        ks_v = tl.load(ks_ptr, mask=cols64 < rem, other=0.0, cache_modifier=".cg")
        ksm += tl.sum(ks_v, axis=0)
        if s == 0:
            ks0_max = tl.maximum(tl.max(ks_v, axis=0), 1e-30)
        base = KV + p * kv_s0 + d512
        for t in range(rem):
            v = tl.load(base + t * kv_s1, cache_modifier=".cg").to(tl.int32)
            acc += v
            acc_sq += v * v
        tok_cnt += rem
    seq_f = seqlen.to(tl.float32)
    tc_f = tl.maximum(tok_cnt.to(tl.float32), 1.0)
    kmean = ksm / tc_f
    anchor = tl.where(seqlen <= 64, ks0_max, tl.maximum(kmean * ANCHOR_MUL, 1e-30))
    tl.store(InvPS + b, FACTOR / anchor)
    tl.store(KMean + b, kmean)
    tl.store(
        VSumSample + b.to(tl.int64) * 512 + d512,
        (acc.to(tl.float32) * (seq_f / tc_f)).to(tl.int32),
    )
    tot_k2_mean = tl.sum(acc_sq.to(tl.float32), axis=0) / tc_f
    tl.store(KRms + b, tl.sqrt(tot_k2_mean * 1.125) * kmean * (1.0 / 24.0))


@triton.jit
def _sched_uniform_helper(
    ChunkMeta,
    SplitMeta,
    Counts,
    n_tasks,
    max_nt,
    H_GROUPS,
    CONC_SLOTS: tl.constexpr,
    MAX_CHUNKS,
    MAX_SPLITS,
    MAX_PART_SLOTS,
):
    n_full = (n_tasks // CONC_SLOTS) * CONC_SLOTS
    rem = n_tasks - n_full
    k_tail = 1
    if rem > 0 and max_nt >= 8 and MAX_SPLITS > 0:
        cand = tl.where(
            (CONC_SLOTS % rem) == 0,
            CONC_SLOTS // rem,
            tl.where(
                ((2 * CONC_SLOTS) % rem) == 0,
                (2 * CONC_SLOTS) // rem,
                tl.where(
                    ((3 * CONC_SLOTS) % rem) == 0,
                    (3 * CONC_SLOTS) // rem,
                    tl.where(
                        ((4 * CONC_SLOTS) % rem) == 0,
                        (4 * CONC_SLOTS) // rem,
                        (CONC_SLOTS + rem - 1) // rem,
                    ),
                ),
            ),
        )
        k_tail = tl.minimum(cand, tl.maximum(max_nt // 4, 1))
        fits = (
            (n_full + rem * k_tail <= MAX_CHUNKS)
            & (rem <= MAX_SPLITS)
            & (rem * k_tail <= MAX_PART_SLOTS)
        )
        k_tail = tl.where(fits, k_tail, 1)
    c64 = tl.arange(0, 64)
    for base_t in range(0, n_full, 64):
        ts = base_t + c64
        tm = ts < n_full
        tl.store(ChunkMeta + ts * 5 + 0, ts // H_GROUPS, mask=tm)
        tl.store(ChunkMeta + ts * 5 + 1, ts % H_GROUPS, mask=tm)
        tl.store(ChunkMeta + ts * 5 + 2, 0, mask=tm)
        tl.store(ChunkMeta + ts * 5 + 3, max_nt, mask=tm)
        tl.store(ChunkMeta + ts * 5 + 4, -1, mask=tm)
    cid = n_full
    slot_id = 0
    sp_id = 0
    for t in range(n_full, n_tasks):
        b = t // H_GROUPS
        hg = t % H_GROUPS
        if k_tail <= 1:
            base = ChunkMeta + cid * 5
            tl.store(base + 0, b)
            tl.store(base + 1, hg)
            tl.store(base + 2, 0)
            tl.store(base + 3, max_nt)
            tl.store(base + 4, -1)
            cid += 1
        else:
            s0 = slot_id
            for k in range(k_tail):
                lo = (k * max_nt) // k_tail
                hi = ((k + 1) * max_nt) // k_tail
                base = ChunkMeta + cid * 5
                tl.store(base + 0, b)
                tl.store(base + 1, hg)
                tl.store(base + 2, lo)
                tl.store(base + 3, hi)
                tl.store(base + 4, slot_id)
                cid += 1
                slot_id += 1
            sb = SplitMeta + sp_id * 4
            tl.store(sb + 0, b)
            tl.store(sb + 1, hg)
            tl.store(sb + 2, s0)
            tl.store(sb + 3, slot_id)
            sp_id += 1
    tl.store(Counts + 0, cid)
    tl.store(Counts + 1, sp_id)


@triton.jit
def _sched_varlen_helper(
    Seqlens,
    ChunkMeta,
    SplitMeta,
    Counts,
    B,
    total_tiles,
    max_nt,
    n_tasks,
    H_GROUPS,
    CONC_SLOTS: tl.constexpr,
    MAX_CHUNKS,
    MAX_SPLITS,
    MAX_PART_SLOTS,
):
    t_opt = (total_tiles + CONC_SLOTS - 1) // CONC_SLOTS
    cap = tl.minimum(tl.maximum(24, t_opt // 5), tl.maximum(24, (max_nt * 2) // 3))
    extra_budget = MAX_CHUNKS - n_tasks
    min_cap = (total_tiles + tl.maximum(extra_budget, 1) - 1) // tl.maximum(
        extra_budget, 1
    )
    cap = tl.maximum(cap, min_cap)
    mid = cap // 2
    cid = 0
    slot_id = 0
    sp_id = 0
    for b in range(B):
        nt = (tl.maximum(tl.load(Seqlens + b), 1) + 63) // 64
        ns = (nt + cap - 1) // cap
        can_split = (
            (ns > 1)
            & ((ns - 1) * H_GROUPS <= extra_budget)
            & (sp_id + H_GROUPS <= MAX_SPLITS)
            & (slot_id + ns * H_GROUPS <= MAX_PART_SLOTS)
        )
        if can_split:
            for hg in range(H_GROUPS):
                s0 = slot_id
                for k in range(ns):
                    lo = (k * nt) // ns
                    hi = ((k + 1) * nt) // ns
                    base = ChunkMeta + cid * 5
                    tl.store(base + 0, b)
                    tl.store(base + 1, hg)
                    tl.store(base + 2, lo)
                    tl.store(base + 3, hi)
                    tl.store(base + 4, slot_id)
                    cid += 1
                    slot_id += 1
                sb = SplitMeta + sp_id * 4
                tl.store(sb + 0, b)
                tl.store(sb + 1, hg)
                tl.store(sb + 2, s0)
                tl.store(sb + 3, slot_id)
                sp_id += 1
            extra_budget -= (ns - 1) * H_GROUPS
        elif nt > mid:
            for hg in range(H_GROUPS):
                base = ChunkMeta + cid * 5
                tl.store(base + 0, b)
                tl.store(base + 1, hg)
                tl.store(base + 2, 0)
                tl.store(base + 3, nt)
                tl.store(base + 4, -1)
                cid += 1
    for b in range(B):
        nt = (tl.maximum(tl.load(Seqlens + b), 1) + 63) // 64
        if nt <= mid:
            for hg in range(H_GROUPS):
                base = ChunkMeta + cid * 5
                tl.store(base + 0, b)
                tl.store(base + 1, hg)
                tl.store(base + 2, 0)
                tl.store(base + 3, nt)
                tl.store(base + 4, -1)
                cid += 1
    tl.store(Counts + 0, cid)
    tl.store(Counts + 1, sp_id)


@triton.jit
def _sched_lpt_kernel(
    Seqlens,
    ChunkMeta,
    SplitMeta,
    Counts,
    BadCnt,
    B,
    H_GROUPS,
    CONC_SLOTS: tl.constexpr,
    MAX_CHUNKS,
    MAX_SPLITS,
    MAX_PART_SLOTS,
):
    """GPU-side longest-processing-time Split-K scheduler (zero D2H sync)."""
    tl.store(BadCnt + 0, 0)
    c64 = tl.arange(0, 64)
    total_nt = 0
    max_nt = 0
    min_nt = 1000000000
    for base_b in range(0, B, 64):
        bs = base_b + c64
        bm = bs < B
        sl = tl.load(Seqlens + bs, mask=bm, other=1)
        nts = (tl.maximum(sl, 1) + 63) // 64
        total_nt += tl.sum(tl.where(bm, nts, 0), axis=0)
        max_nt = tl.maximum(max_nt, tl.max(tl.where(bm, nts, 0), axis=0))
        min_nt = tl.minimum(min_nt, tl.min(tl.where(bm, nts, 1000000000), axis=0))
    n_tasks = B * H_GROUPS
    if max_nt == min_nt:
        _sched_uniform_helper(
            ChunkMeta,
            SplitMeta,
            Counts,
            n_tasks,
            max_nt,
            H_GROUPS,
            CONC_SLOTS,
            MAX_CHUNKS,
            MAX_SPLITS,
            MAX_PART_SLOTS,
        )
    else:
        _sched_varlen_helper(
            Seqlens,
            ChunkMeta,
            SplitMeta,
            Counts,
            B,
            total_nt * H_GROUPS,
            max_nt,
            n_tasks,
            H_GROUPS,
            CONC_SLOTS,
            MAX_CHUNKS,
            MAX_SPLITS,
            MAX_PART_SLOTS,
        )


@triton.jit
def _dense_cal_kernel(
    Q,
    QR,
    KV,
    KR,
    QS,
    KS,
    Table,
    Seqlens,
    VSumSample,
    KMean,
    KRms,
    MShift,
    q_s0,
    q_s1,
    q_s2,
    qr_s0,
    qr_s1,
    qr_s2,
    qs_s0,
    qs_s1,
    qs_s2,
    kv_s0,
    kv_s1,
    kr_s0,
    kr_s1,
    ks_s0,
    ks_s1,
    bt_s0,
    scale_log2,
    TH,
    H_PER_Q,
    Q_CNT: tl.constexpr,
    CAUSAL: tl.constexpr,
    Z_4K: tl.constexpr,
    Z_8K: tl.constexpr,
    Z_16K: tl.constexpr,
):
    """Estimate per-head log2 logit peak MShift to center u8 probability quantization."""
    b = tl.program_id(0)
    h = tl.program_id(1)
    qrow = b.to(tl.int64) * TH + h
    raw_seqlen = tl.load(Seqlens + b)
    seqlen = (
        tl.maximum(raw_seqlen - 1, 0)
        if (CAUSAL and Q_CNT == 2 and h < H_PER_Q)
        else raw_seqlen
    )
    if seqlen <= 0:
        tl.store(MShift + qrow, 0.0)
        return
    q_idx = h // H_PER_Q
    h_idx = h % H_PER_Q
    d512 = tl.arange(0, 512)
    d64 = tl.arange(0, 64)
    q_off = (
        b.to(tl.int64) * q_s0 + q_idx.to(tl.int64) * q_s1 + h_idx.to(tl.int64) * q_s2
    )
    qr_off = (
        b.to(tl.int64) * qr_s0 + q_idx.to(tl.int64) * qr_s1 + h_idx.to(tl.int64) * qr_s2
    )
    qs_off = (
        b.to(tl.int64) * qs_s0 + q_idx.to(tl.int64) * qs_s1 + h_idx.to(tl.int64) * qs_s2
    )
    q_f = tl.load(Q + q_off + d512).to(tl.float32)
    qr_f = tl.load(QR + qr_off + d64).to(tl.float32)
    qs = tl.load(QS + qs_off) * scale_log2
    if seqlen <= 64:
        p0 = tl.load(Table + b.to(tl.int64) * bt_s0).to(tl.int64)
        m_max = -1e20
        for t in range(seqlen):
            kv = tl.load(KV + p0 * kv_s0 + t * kv_s1 + d512).to(tl.float32)
            krv = tl.load(KR + p0 * kr_s0 + t * kr_s1 + d64).to(tl.float32)
            ksv = tl.load(KS + p0 * ks_s0 + t * ks_s1)
            dot = tl.sum(q_f * kv, axis=0) + tl.sum(qr_f * krv, axis=0)
            m_max = tl.maximum(m_max, dot * qs * ksv)
        tl.store(MShift + qrow, m_max + 0.1)
        return
    vs = tl.load(VSumSample + b.to(tl.int64) * 512 + d512).to(tl.float32)
    kmean = tl.load(KMean + b)
    krms = tl.load(KRms + b)
    q2 = tl.sum(q_f * q_f, axis=0) + tl.sum(qr_f * qr_f, axis=0)
    mean_vsum = (tl.sum(q_f * vs, axis=0) / raw_seqlen.to(tl.float32)) * qs * kmean
    std_iso = tl.sqrt(tl.maximum(q2, 0.0)) * qs * krms
    ln_l = tl.where(seqlen > 2, tl.log2(seqlen.to(tl.float32)) * LN_2, LN_2)
    cap_z = tl.where(seqlen <= 4096, Z_4K, tl.where(seqlen <= 8192, Z_8K, Z_16K))
    tl.store(
        MShift + qrow,
        mean_vsum + std_iso * tl.minimum(tl.sqrt(2.0 * ln_l) * 1.01, cap_z),
    )


@triton.jit
def _combine_u8s8_l1_kernel(
    SplitMeta,
    Counts,
    Seqlens,
    PartAcc,
    PartDen,
    PartErr,
    MShift,
    InvPS,
    Out,
    LSE,
    ErrBuf,
    lse_s0,
    lse_s1,
    lse_s2,
    TH,
    H_PER_Q,
    Q_CNT: tl.constexpr,
    BH: tl.constexpr,
    CAUSAL: tl.constexpr,
    GRID_SP: tl.constexpr,
    L1_THRESH: tl.constexpr,
    OUT_DTYPE: tl.constexpr,
):
    """Combine Split-K u8 x s8 partial accumulators and certify analytical L1 bound."""
    n_sp = tl.load(Counts + 1)
    h_loc = tl.program_id(1)
    sp_id = tl.program_id(0)
    if sp_id >= n_sp:
        return
    d512 = tl.arange(0, 512)
    while sp_id < n_sp:
        sb = SplitMeta + sp_id * 4
        b = tl.load(sb + 0)
        hg = tl.load(sb + 1)
        s0 = tl.load(sb + 2)
        s1 = tl.load(sb + 3)
        h = hg * BH + h_loc
        if h < TH:
            qrow = b.to(tl.int64) * TH + h
            q_idx = h // H_PER_Q
            h_idx = h % H_PER_Q
            den = 0.0
            err = 0.0
            acc = tl.zeros([512], dtype=tl.int32)
            for sl in range(s0, s1):
                den += tl.load(PartDen + sl * BH + h_loc)
                err += tl.load(PartErr + sl * BH + h_loc)
                acc += tl.load(PartAcc + (sl.to(tl.int64) * BH + h_loc) * 512 + d512)
            raw_seqlen = tl.load(Seqlens + b)
            eff_seqlen = (
                tl.maximum(raw_seqlen - 1, 0)
                if (CAUSAL and Q_CNT == 2 and h < H_PER_Q)
                else raw_seqlen
            )
            m_shift = tl.load(MShift + qrow)
            inv_ps = tl.load(InvPS + b)
            inv = tl.where(den > 0.0, (1.0 / inv_ps) / den, 0.0)
            ebound = tl.where(
                eff_seqlen <= 0,
                0.0,
                tl.where(
                    (den > 0.0) & (eff_seqlen <= _DENSE_MAX_SAFE_SEQLEN),
                    err * (128.0 * inv),
                    float("inf"),
                ),
            )
            tl.store(Out + qrow * 512 + d512, (acc.to(tl.float32) * inv).to(OUT_DTYPE))
            tl.store(
                LSE
                + b.to(tl.int64) * lse_s0
                + h_idx.to(tl.int64) * lse_s1
                + q_idx * lse_s2,
                tl.where(den > 0.0, (m_shift + tl.log2(den)) * LN_2, -float("inf")),
            )
            tl.store(ErrBuf + qrow, tl.where(ebound <= L1_THRESH, ebound, float("inf")))
        sp_id += GRID_SP


@triton.jit
def _rep_1d_range(
    Q,
    QR,
    KV,
    KR,
    QS,
    KS,
    Table,
    b,
    q_idx,
    h_idx,
    seqlen,
    p_start,
    p_end,
    q_s0,
    q_s1,
    q_s2,
    qr_s0,
    qr_s1,
    qr_s2,
    qs_s0,
    qs_s1,
    qs_s2,
    kv_s0,
    kv_s1,
    kr_s0,
    kr_s1,
    ks_s0,
    ks_s1,
    bt_s0,
    scale_log2,
    UNROLL: tl.constexpr,
    KS_CONTIG: tl.constexpr,
):
    d512 = tl.arange(0, 512)
    d64 = tl.arange(0, 64)
    q_off = (
        b.to(tl.int64) * q_s0 + q_idx.to(tl.int64) * q_s1 + h_idx.to(tl.int64) * q_s2
    )
    qr_off = (
        b.to(tl.int64) * qr_s0 + q_idx.to(tl.int64) * qr_s1 + h_idx.to(tl.int64) * qr_s2
    )
    qs_off = (
        b.to(tl.int64) * qs_s0 + q_idx.to(tl.int64) * qs_s1 + h_idx.to(tl.int64) * qs_s2
    )
    q_v = tl.load(Q + q_off + d512).to(tl.float32)
    qr_v = tl.load(QR + qr_off + d64).to(tl.float32)
    qs = tl.load(QS + qs_off) * scale_log2
    bt_base = Table + b.to(tl.int64) * bt_s0
    m_i = -float("inf")
    l_i = 0.0
    acc = tl.zeros([512], dtype=tl.float32)
    for pg in range(p_start, p_end):
        p = tl.load(bt_base + pg).to(tl.int64)
        rem = tl.minimum(seqlen - pg * 64, 64)
        k_base = KV + p * kv_s0 + d512
        kr_base = KR + p * kr_s0 + d64
        ks_base = KS + p * ks_s0
        if rem == 64 and UNROLL > 1:
            for t in range(0, 64, UNROLL):
                for u in tl.static_range(UNROLL):
                    tu = t + u
                    k_t = tl.load(k_base + tu * kv_s1, cache_modifier=".cg").to(
                        tl.float32
                    )
                    kr_t = tl.load(kr_base + tu * kr_s1, cache_modifier=".cg").to(
                        tl.float32
                    )
                    ks_t = tl.load(
                        ks_base + tu if KS_CONTIG else ks_base + tu * ks_s1,
                        cache_modifier=".cg",
                    )
                    s = (tl.sum(q_v * k_t) + tl.sum(qr_v * kr_t)) * (qs * ks_t)
                    m_new = tl.maximum(m_i, s)
                    alpha = tl.exp2(m_i - m_new)
                    w = tl.exp2(s - m_new)
                    l_i = l_i * alpha + w
                    acc = acc * alpha + (w * ks_t) * k_t
                    m_i = m_new
        else:
            for t in range(rem):
                k_t = tl.load(k_base + t * kv_s1, cache_modifier=".cg").to(tl.float32)
                kr_t = tl.load(kr_base + t * kr_s1, cache_modifier=".cg").to(tl.float32)
                ks_t = tl.load(
                    ks_base + t if KS_CONTIG else ks_base + t * ks_s1,
                    cache_modifier=".cg",
                )
                s = (tl.sum(q_v * k_t) + tl.sum(qr_v * kr_t)) * (qs * ks_t)
                m_new = tl.maximum(m_i, s)
                alpha = tl.exp2(m_i - m_new)
                w = tl.exp2(s - m_new)
                l_i = l_i * alpha + w
                acc = acc * alpha + (w * ks_t) * k_t
                m_i = m_new
    return acc, m_i, l_i


@triton.jit
def _repair_splitk_1d_kernel(
    Q,
    QR,
    KV,
    KR,
    QS,
    KS,
    Table,
    Seqlens,
    BadIds,
    BadCnt,
    PartO,
    PartLSE,
    Out,
    LSE,
    q_s0,
    q_s1,
    q_s2,
    qr_s0,
    qr_s1,
    qr_s2,
    qs_s0,
    qs_s1,
    qs_s2,
    kv_s0,
    kv_s1,
    kr_s0,
    kr_s1,
    ks_s0,
    ks_s1,
    bt_s0,
    lse_s0,
    lse_s1,
    lse_s2,
    scale_log2,
    TH,
    H_PER_Q,
    Q_CNT: tl.constexpr,
    CAUSAL: tl.constexpr,
    MAX_SPLIT_SLOTS,
    GRID_SLOTS: tl.constexpr,
    RSPLITS: tl.constexpr,
    UNROLL: tl.constexpr,
    OUT_DTYPE: tl.constexpr,
    KS_CONTIG: tl.constexpr,
):
    """Exact FP32 repair with Split-K fast path and unbounded direct fallback."""
    n_bad = tl.load(BadCnt)
    if n_bad == 0:
        return
    slot = tl.program_id(0)
    sp = tl.program_id(1)
    d512 = tl.arange(0, 512)
    if n_bad <= MAX_SPLIT_SLOTS:
        while slot < n_bad:
            qrow = tl.load(BadIds + slot).to(tl.int64)
            b = (qrow // TH).to(tl.int32)
            h = (qrow - b.to(tl.int64) * TH).to(tl.int32)
            q_idx = h // H_PER_Q
            h_idx = h % H_PER_Q
            raw_seqlen = tl.load(Seqlens + b)
            seqlen = (
                tl.maximum(raw_seqlen - 1, 0)
                if (CAUSAL and Q_CNT == 2 and h < H_PER_Q)
                else raw_seqlen
            )
            n_pages = (seqlen + 63) // 64
            p_start = (sp * n_pages) // RSPLITS
            p_end = ((sp + 1) * n_pages) // RSPLITS
            if p_start >= p_end:
                tl.store(PartLSE + slot * RSPLITS + sp, -float("inf"))
            else:
                acc, m_i, l_i = _rep_1d_range(
                    Q,
                    QR,
                    KV,
                    KR,
                    QS,
                    KS,
                    Table,
                    b,
                    q_idx,
                    h_idx,
                    seqlen,
                    p_start,
                    p_end,
                    q_s0,
                    q_s1,
                    q_s2,
                    qr_s0,
                    qr_s1,
                    qr_s2,
                    qs_s0,
                    qs_s1,
                    qs_s2,
                    kv_s0,
                    kv_s1,
                    kr_s0,
                    kr_s1,
                    ks_s0,
                    ks_s1,
                    bt_s0,
                    scale_log2,
                    UNROLL,
                    KS_CONTIG,
                )
                inv = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
                tl.store(
                    PartO + (slot.to(tl.int64) * RSPLITS + sp) * 512 + d512, acc * inv
                )
                tl.store(
                    PartLSE + slot * RSPLITS + sp,
                    tl.where(l_i > 0.0, m_i + tl.log2(l_i), -float("inf")),
                )
            slot += GRID_SLOTS
    else:
        flat = slot * RSPLITS + sp
        stride = GRID_SLOTS * RSPLITS
        while flat < n_bad:
            qrow = tl.load(BadIds + flat).to(tl.int64)
            b = (qrow // TH).to(tl.int32)
            h = (qrow - b.to(tl.int64) * TH).to(tl.int32)
            q_idx = h // H_PER_Q
            h_idx = h % H_PER_Q
            raw_seqlen = tl.load(Seqlens + b)
            seqlen = (
                tl.maximum(raw_seqlen - 1, 0)
                if (CAUSAL and Q_CNT == 2 and h < H_PER_Q)
                else raw_seqlen
            )
            n_pages = (seqlen + 63) // 64
            lse_ptr = (
                LSE
                + b.to(tl.int64) * lse_s0
                + h_idx.to(tl.int64) * lse_s1
                + q_idx * lse_s2
            )
            if n_pages == 0:
                tl.store(Out + qrow * 512 + d512, tl.zeros([512], dtype=OUT_DTYPE))
                tl.store(lse_ptr, -float("inf"))
            else:
                acc, m_i, l_i = _rep_1d_range(
                    Q,
                    QR,
                    KV,
                    KR,
                    QS,
                    KS,
                    Table,
                    b,
                    q_idx,
                    h_idx,
                    seqlen,
                    0,
                    n_pages,
                    q_s0,
                    q_s1,
                    q_s2,
                    qr_s0,
                    qr_s1,
                    qr_s2,
                    qs_s0,
                    qs_s1,
                    qs_s2,
                    kv_s0,
                    kv_s1,
                    kr_s0,
                    kr_s1,
                    ks_s0,
                    ks_s1,
                    bt_s0,
                    scale_log2,
                    UNROLL,
                    KS_CONTIG,
                )
                inv = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
                tl.store(Out + qrow * 512 + d512, (acc * inv).to(OUT_DTYPE))
                tl.store(
                    lse_ptr,
                    tl.where(l_i > 0.0, (m_i + tl.log2(l_i)) * LN_2, -float("inf")),
                )
            flat += stride


@triton.jit
def _repair_merge_1d_kernel(
    BadIds,
    BadCnt,
    PartO,
    PartLSE,
    Out,
    LSE,
    lse_s0,
    lse_s1,
    lse_s2,
    TH,
    H_PER_Q,
    MAX_SPLIT_SLOTS,
    GRID_SLOTS: tl.constexpr,
    RSPLITS: tl.constexpr,
    OUT_DTYPE: tl.constexpr,
):
    """Merge Split-K exact FP32 repair partials for compacted bad heads."""
    n_bad = tl.load(BadCnt)
    if n_bad == 0 or n_bad > MAX_SPLIT_SLOTS:
        return
    slot = tl.program_id(0)
    s_idx = tl.arange(0, RSPLITS)
    d512 = tl.arange(0, 512)
    while slot < n_bad:
        qrow = tl.load(BadIds + slot).to(tl.int64)
        b = (qrow // TH).to(tl.int32)
        h = (qrow - b.to(tl.int64) * TH).to(tl.int32)
        q_idx = h // H_PER_Q
        h_idx = h % H_PER_Q
        lse_s = tl.load(PartLSE + slot * RSPLITS + s_idx)
        m = tl.max(lse_s, axis=0)
        m_safe = tl.where(m > -1e29, m, 0.0)
        w = tl.where(lse_s > -1e29, tl.exp2(lse_s - m_safe), 0.0)
        w_sum = tl.sum(w, axis=0)
        inv = tl.where(w_sum > 0.0, 1.0 / w_sum, 0.0)
        acc = tl.zeros([512], dtype=tl.float32)
        for sp in range(RSPLITS):
            ls = tl.load(PartLSE + slot * RSPLITS + sp)
            if ls > -1e29:
                acc += (
                    tl.exp2(ls - m_safe)
                    * inv
                    * tl.load(PartO + (slot.to(tl.int64) * RSPLITS + sp) * 512 + d512)
                )
        tl.store(Out + qrow * 512 + d512, acc.to(OUT_DTYPE))
        tl.store(
            LSE
            + b.to(tl.int64) * lse_s0
            + h_idx.to(tl.int64) * lse_s1
            + q_idx * lse_s2,
            tl.where(w_sum > 0.0, (m_safe + tl.log2(w_sum)) * LN_2, -float("inf")),
        )
        slot += GRID_SLOTS


@triton.jit
def _dense_fp32_fallback_kernel(
    Q,
    QR,
    KV,
    KR,
    QS,
    KS,
    Table,
    Seqlens,
    Out,
    LSE,
    q_s0,
    q_s1,
    q_s2,
    qr_s0,
    qr_s1,
    qr_s2,
    qs_s0,
    qs_s1,
    qs_s2,
    kv_s0,
    kv_s1,
    kr_s0,
    kr_s1,
    ks_s0,
    ks_s1,
    bt_s0,
    lse_s0,
    lse_s1,
    lse_s2,
    scale_log2,
    TH,
    H_PER_Q,
    Q_CNT: tl.constexpr,
    CAUSAL: tl.constexpr,
    OUT_DTYPE: tl.constexpr,
):
    """Pure-Triton exact FP32 fallback when FlagTree TLE primitives are unavailable."""
    b = tl.program_id(0)
    h = tl.program_id(1)
    qrow = b.to(tl.int64) * TH + h
    q_idx = h // H_PER_Q
    h_idx = h % H_PER_Q
    raw_seqlen = tl.load(Seqlens + b)
    seqlen = (
        tl.maximum(raw_seqlen - 1, 0)
        if (CAUSAL and Q_CNT == 2 and h < H_PER_Q)
        else raw_seqlen
    )
    n_pages = (seqlen + 63) // 64
    d512 = tl.arange(0, 512)
    lse_ptr = (
        LSE + b.to(tl.int64) * lse_s0 + h_idx.to(tl.int64) * lse_s1 + q_idx * lse_s2
    )
    if n_pages == 0:
        tl.store(Out + qrow * 512 + d512, tl.zeros([512], dtype=OUT_DTYPE))
        tl.store(lse_ptr, -float("inf"))
        return
    acc, m_i, l_i = _rep_1d_range(
        Q,
        QR,
        KV,
        KR,
        QS,
        KS,
        Table,
        b,
        q_idx,
        h_idx,
        seqlen,
        0,
        n_pages,
        q_s0,
        q_s1,
        q_s2,
        qr_s0,
        qr_s1,
        qr_s2,
        qs_s0,
        qs_s1,
        qs_s2,
        kv_s0,
        kv_s1,
        kr_s0,
        kr_s1,
        ks_s0,
        ks_s1,
        bt_s0,
        scale_log2,
        4,
        False,
    )
    inv = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    tl.store(Out + qrow * 512 + d512, (acc * inv).to(OUT_DTYPE))
    tl.store(lse_ptr, tl.where(l_i > 0.0, (m_i + tl.log2(l_i)) * LN_2, -float("inf")))


def parse_host_lengths(
    lengths: Optional[Sequence[int]],
    label: str,
    batch: int,
    max_capacity: int,
) -> Optional[list[int]]:
    if lengths is None:
        return None
    if isinstance(lengths, (str, bytes)) or not isinstance(lengths, Sequence):
        raise TypeError(f"{label} must be a sequence of integers")
    values: list[int] = []
    for length in lengths:
        if isinstance(length, bool) or not isinstance(length, int):
            raise TypeError(f"{label} entries must be integers")
        if length < 0 or length > max_capacity:
            raise ValueError(
                f"{label} entries must be in [0, {max_capacity}], got {length}"
            )
        values.append(length)
    if len(values) != batch:
        raise ValueError(f"{label} must hold one length per batch entry")
    return values


def _plan_dense_workspace(
    batch: int,
    total_heads: int,
    bh: int,
    h_groups: int,
    rep_rsplits: int,
    desired_rep_slots: int,
    disable_split: bool,
    max_workspace_bytes: int,
) -> tuple[bool, int, int, int, int]:
    """Compute (use_tle, max_chunks, max_splits, max_part_slots, rep_max_split_slots) under budget."""
    n_tasks = batch * h_groups
    fixed_bytes = batch * (HEAD_DIM_NOPE * 4 + 12) + batch * total_heads * 12 + 12
    slot_acc_bytes = bh * HEAD_DIM_NOPE * 4
    slot_aux_bytes = bh * 8
    rep_slot_o_bytes = rep_rsplits * HEAD_DIM_NOPE * 4
    rep_slot_lse_bytes = rep_rsplits * 4
    min_tle_bytes = (
        fixed_bytes + n_tasks * 20 + 16 + slot_aux_bytes + rep_slot_lse_bytes + 4
    )
    if min_tle_bytes > max_workspace_bytes:
        return False, 0, 0, 0, 0

    desired_chunks = max(n_tasks * 3, min(n_tasks + 384, max(n_tasks * 8, 160)))
    extra_chunks = max(0, (max_workspace_bytes - min_tle_bytes) // 20)
    max_chunks = min(desired_chunks, n_tasks + extra_chunks)
    chunk_meta_bytes = max_chunks * 20

    rem_after_chunks = max_workspace_bytes - fixed_bytes - chunk_meta_bytes
    desired_splits = 0 if disable_split else min(n_tasks, 2048)
    max_splits = min(
        desired_splits,
        max(0, (rem_after_chunks - (slot_aux_bytes + rep_slot_lse_bytes + 4)) // 16),
    )
    split_meta_bytes = max(max_splits, 1) * 16
    rem = max_workspace_bytes - fixed_bytes - chunk_meta_bytes - split_meta_bytes

    rep_lse_reserve = min(max(desired_rep_slots, 1) * rep_slot_lse_bytes, rem // 8)
    if disable_split or max_splits == 0:
        max_part_slots = 0
    else:
        avail_part = max(0, rem - rep_lse_reserve)
        max_part_slots = min(
            max_chunks, avail_part // (slot_acc_bytes + slot_aux_bytes)
        )
    part_aux_bytes = max(max_part_slots, 1) * slot_aux_bytes
    part_acc_bytes = max_part_slots * slot_acc_bytes

    avail_rep = max(0, rem - part_aux_bytes)
    cap_by_o = avail_rep // (rep_slot_o_bytes + rep_slot_lse_bytes)
    cap_by_lse = max(0, (avail_rep - part_acc_bytes) // rep_slot_lse_bytes)
    rep_max_split_slots = min(desired_rep_slots, cap_by_o, cap_by_lse)
    if (
        rep_max_split_slots == 0
        and avail_rep < max(part_acc_bytes, 4) + rep_slot_lse_bytes
    ):
        max_part_slots = max(0, max_part_slots - 1)
    return True, max_chunks, max_splits, max_part_slots, rep_max_split_slots


class FlashMLAInt8PreparedHandle:
    """Zero-reallocation replay handle for PPU dense INT8 MLA decode."""

    def __init__(
        self,
        tensors: tuple[torch.Tensor, ...],
        bh: int,
        softmax_scale: float,
        causal: bool,
        *,
        use_tle: bool = True,
        disable_split: bool = False,
        out: Optional[torch.Tensor] = None,
        lse: Optional[torch.Tensor] = None,
    ):
        q, qr, kv, kr, qs, ks, table, lengths = tensors
        self.tensors: Optional[tuple[torch.Tensor, ...]] = tensors
        self.bh = bh
        self.softmax_scale = softmax_scale
        self.scale_log2 = float(softmax_scale * 1.4426950408889634)
        self.causal = causal
        self.use_tle = use_tle
        self.disable_split = disable_split
        self.batch, self.queries, self.heads, _ = q.shape
        self.total_heads = self.queries * self.heads
        self.output_dtype = qr.dtype
        self.out_dtype_tl = tl.float16 if qr.dtype == torch.float16 else tl.bfloat16
        self.contig_q = bool(
            q.is_contiguous() and qr.is_contiguous() and qs.is_contiguous()
        )
        self.ks_contig = bool(ks.stride(1) == 1)
        table_pages = table.shape[1]
        if table_pages >= 192:
            self.rep_grid_slots = 16
            self.rep_rsplits = 64
            desired_rep_slots = 256
        elif table_pages >= 96:
            self.rep_grid_slots = 32
            self.rep_rsplits = 32
            desired_rep_slots = 512
        else:
            self.rep_grid_slots = _REPAIR_GRID_SLOTS
            self.rep_rsplits = _REPAIR_RSPLITS
            desired_rep_slots = _REPAIR_MAX_SPLIT_SLOTS

        dev = q.device
        f32 = torch.float32
        i32 = torch.int32
        self.out = (
            torch.empty(
                (self.batch, self.queries, self.heads, HEAD_DIM_NOPE),
                dtype=qr.dtype,
                device=dev,
            )
            if out is None
            else out
        )
        self.lse = (
            torch.empty((self.batch, self.heads, self.queries), dtype=f32, device=dev)
            if lse is None
            else lse
        )
        has_work = self.batch > 0 and self.total_heads > 0
        self.h_groups = triton.cdiv(self.total_heads, self.bh) if has_work else 0
        self.max_chunks = 0
        self.max_splits = 0
        self.max_part_slots = 0
        self.rep_max_split_slots = 0
        self.workspace_bytes = 0

        if has_work and self.use_tle:
            (
                can_tle,
                self.max_chunks,
                self.max_splits,
                self.max_part_slots,
                self.rep_max_split_slots,
            ) = _plan_dense_workspace(
                self.batch,
                self.total_heads,
                self.bh,
                self.h_groups,
                self.rep_rsplits,
                desired_rep_slots,
                disable_split,
                MAX_DENSE_WORKSPACE_BYTES,
            )
            self.use_tle = can_tle

        if has_work and self.use_tle:
            self.vsum_sample = torch.empty(
                (self.batch, HEAD_DIM_NOPE), dtype=i32, device=dev
            )
            self.inv_ps = torch.empty((self.batch,), dtype=f32, device=dev)
            self.k_mean = torch.empty((self.batch,), dtype=f32, device=dev)
            self.k_rms = torch.empty((self.batch,), dtype=f32, device=dev)
            self.m_shift = torch.empty(
                (self.batch, self.total_heads), dtype=f32, device=dev
            )
            self.err_buf = torch.empty(
                (self.batch, self.total_heads), dtype=f32, device=dev
            )
            self.chunk_meta = torch.empty((self.max_chunks, 5), dtype=i32, device=dev)
            self.split_meta = torch.empty(
                (max(self.max_splits, 1), 4), dtype=i32, device=dev
            )
            self.counts = torch.empty((2,), dtype=i32, device=dev)
            self.bad_cnt = torch.zeros((1,), dtype=i32, device=dev)
            self.bad_ids = torch.empty(
                (self.batch * self.total_heads,), dtype=i32, device=dev
            )
            part_acc_elems = self.max_part_slots * self.bh * HEAD_DIM_NOPE
            rep_part_elems = self.rep_max_split_slots * self.rep_rsplits * HEAD_DIM_NOPE
            shared_elems = max(part_acc_elems, rep_part_elems, 1)
            # part_acc (Phase 1 main/combine) and rep_part_o (Phase 2 repair) have
            # disjoint stream lifetimes and share one bounded workspace buffer.
            self.shared_workspace = torch.empty((shared_elems,), dtype=i32, device=dev)
            self.part_acc = (
                self.shared_workspace[:part_acc_elems].view(
                    self.max_part_slots, self.bh, HEAD_DIM_NOPE
                )
                if self.max_part_slots > 0
                else self.shared_workspace[:1]
            )
            self.rep_part_o = (
                self.shared_workspace[:rep_part_elems]
                .view(f32)
                .view(self.rep_max_split_slots, self.rep_rsplits, HEAD_DIM_NOPE)
                if self.rep_max_split_slots > 0
                else self.shared_workspace[:1].view(f32)
            )
            part_aux_slots = max(self.max_part_slots, 1)
            self.part_den = torch.empty(
                (part_aux_slots, self.bh), dtype=f32, device=dev
            )
            self.part_err = torch.empty(
                (part_aux_slots, self.bh), dtype=f32, device=dev
            )
            self.rep_part_lse = torch.empty(
                (max(self.rep_max_split_slots, 1), self.rep_rsplits),
                dtype=f32,
                device=dev,
            )
            scratch_tensors = (
                self.vsum_sample,
                self.inv_ps,
                self.k_mean,
                self.k_rms,
                self.m_shift,
                self.err_buf,
                self.chunk_meta,
                self.split_meta,
                self.counts,
                self.bad_cnt,
                self.bad_ids,
                self.shared_workspace,
                self.part_den,
                self.part_err,
                self.rep_part_lse,
            )
            self.workspace_bytes = sum(
                t.numel() * t.element_size() for t in scratch_tensors
            )

    def unbind(self) -> None:
        """Release captured caller input references."""
        self.tensors = None

    def __call__(
        self,
        *,
        out: Optional[torch.Tensor] = None,
        lse: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.tensors is None:
            raise RuntimeError("prepared handle is unbound")
        q, qr, kv, kr, qs, ks, block_table, cache_seqlens = self.tensors
        if out is not None or lse is not None:
            validate_dense_outputs(out, lse, q, self.output_dtype, HEAD_DIM_NOPE)
        output = self.out if out is None else out
        logsumexp = self.lse if lse is None else lse
        if self.batch == 0 or self.total_heads == 0:
            return output, logsumexp

        q_s0, q_s1, q_s2 = q.stride(0), q.stride(1), q.stride(2)
        qr_s0, qr_s1, qr_s2 = qr.stride(0), qr.stride(1), qr.stride(2)
        qs_s0, qs_s1, qs_s2 = qs.stride(0), qs.stride(1), qs.stride(2)
        kv_s0, kv_s1 = kv.stride(0), kv.stride(1)
        kr_s0, kr_s1 = kr.stride(0), kr.stride(1)
        ks_s0, ks_s1 = ks.stride(0), ks.stride(1)
        bt_s0 = block_table.stride(0)
        lse_s0, lse_s1, lse_s2 = logsumexp.stride()

        with torch.cuda.device(q.device):
            if not self.use_tle:
                _dense_fp32_fallback_kernel[(self.batch, self.total_heads)](
                    q,
                    qr,
                    kv,
                    kr,
                    qs,
                    ks,
                    block_table,
                    cache_seqlens,
                    output,
                    logsumexp,
                    q_s0,
                    q_s1,
                    q_s2,
                    qr_s0,
                    qr_s1,
                    qr_s2,
                    qs_s0,
                    qs_s1,
                    qs_s2,
                    kv_s0,
                    kv_s1,
                    kr_s0,
                    kr_s1,
                    ks_s0,
                    ks_s1,
                    bt_s0,
                    lse_s0,
                    lse_s1,
                    lse_s2,
                    self.scale_log2,
                    self.total_heads,
                    self.heads,
                    self.queries,
                    self.causal,
                    self.out_dtype_tl,
                    num_warps=1,
                )
                return output, logsumexp

            _ks_and_p4_stats_kernel[(self.batch,)](
                kv,
                ks,
                block_table,
                cache_seqlens,
                self.vsum_sample,
                self.inv_ps,
                self.k_mean,
                self.k_rms,
                kv_s0,
                kv_s1,
                ks_s0,
                ks_s1,
                bt_s0,
                _PS_FACTOR,
                _PS_ANCHOR_MUL,
                self.ks_contig,
                num_warps=4,
            )
            _sched_lpt_kernel[(1,)](
                cache_seqlens,
                self.chunk_meta,
                self.split_meta,
                self.counts,
                self.bad_cnt,
                self.batch,
                self.h_groups,
                _CONC_SLOTS,
                self.max_chunks,
                self.max_splits,
                self.max_part_slots,
                num_warps=1,
            )
            _dense_cal_kernel[(self.batch, self.total_heads)](
                q,
                qr,
                kv,
                kr,
                qs,
                ks,
                block_table,
                cache_seqlens,
                self.vsum_sample,
                self.k_mean,
                self.k_rms,
                self.m_shift,
                q_s0,
                q_s1,
                q_s2,
                qr_s0,
                qr_s1,
                qr_s2,
                qs_s0,
                qs_s1,
                qs_s2,
                kv_s0,
                kv_s1,
                kr_s0,
                kr_s1,
                ks_s0,
                ks_s1,
                bt_s0,
                self.scale_log2,
                self.total_heads,
                self.heads,
                self.queries,
                self.causal,
                _CAL_Z_4K,
                _CAL_Z_8K,
                _CAL_Z_16K,
                num_warps=1,
            )
            main_kernel = (
                _dense_u8s8_tle_bh64_kernel
                if self.bh == 64
                else _dense_u8s8_tle_bh16_32_kernel
            )
            main_kernel[(self.max_chunks,)](
                q,
                qr,
                kv,
                kr,
                qs,
                ks,
                block_table,
                cache_seqlens,
                self.m_shift,
                self.inv_ps,
                self.chunk_meta,
                self.counts,
                self.part_acc,
                self.part_den,
                self.part_err,
                output,
                logsumexp,
                self.err_buf,
                q_s0,
                q_s1,
                q_s2,
                qr_s0,
                qr_s1,
                qr_s2,
                qs_s0,
                qs_s1,
                qs_s2,
                kv_s0,
                kv_s1,
                kr_s0,
                kr_s1,
                ks_s0,
                ks_s1,
                bt_s0,
                self.scale_log2,
                self.total_heads,
                self.heads,
                self.queries,
                self.bh,
                PAGE_BLOCK_SIZE,
                self.causal,
                _DENSE_L1_THRESH,
                self.out_dtype_tl,
                self.contig_q,
                self.ks_contig,
                num_warps=8,
                num_stages=1,
            )
            if self.max_part_slots > 0:
                _combine_u8s8_l1_kernel[(_COMBINE_GRID_SP, self.bh)](
                    self.split_meta,
                    self.counts,
                    cache_seqlens,
                    self.part_acc,
                    self.part_den,
                    self.part_err,
                    self.m_shift,
                    self.inv_ps,
                    output,
                    logsumexp,
                    self.err_buf,
                    lse_s0,
                    lse_s1,
                    lse_s2,
                    self.total_heads,
                    self.heads,
                    self.queries,
                    self.bh,
                    self.causal,
                    _COMBINE_GRID_SP,
                    _DENSE_L1_THRESH,
                    self.out_dtype_tl,
                    num_warps=4,
                )
            total_rows = self.batch * self.total_heads
            collect_bad_heads_kernel[(triton.cdiv(total_rows, 256),)](
                self.err_buf,
                self.bad_ids,
                self.bad_cnt,
                total_rows,
                L1_THRESH=_DENSE_L1_THRESH,
                BLOCK=256,
                num_warps=4,
            )
            _repair_splitk_1d_kernel[(self.rep_grid_slots, self.rep_rsplits)](
                q,
                qr,
                kv,
                kr,
                qs,
                ks,
                block_table,
                cache_seqlens,
                self.bad_ids,
                self.bad_cnt,
                self.rep_part_o,
                self.rep_part_lse,
                output,
                logsumexp,
                q_s0,
                q_s1,
                q_s2,
                qr_s0,
                qr_s1,
                qr_s2,
                qs_s0,
                qs_s1,
                qs_s2,
                kv_s0,
                kv_s1,
                kr_s0,
                kr_s1,
                ks_s0,
                ks_s1,
                bt_s0,
                lse_s0,
                lse_s1,
                lse_s2,
                self.scale_log2,
                self.total_heads,
                self.heads,
                self.queries,
                self.causal,
                self.rep_max_split_slots,
                self.rep_grid_slots,
                self.rep_rsplits,
                _REPAIR_UNROLL,
                self.out_dtype_tl,
                self.ks_contig,
                num_warps=1,
            )
            _repair_merge_1d_kernel[(self.rep_grid_slots,)](
                self.bad_ids,
                self.bad_cnt,
                self.rep_part_o,
                self.rep_part_lse,
                output,
                logsumexp,
                lse_s0,
                lse_s1,
                lse_s2,
                self.total_heads,
                self.heads,
                self.rep_max_split_slots,
                self.rep_grid_slots,
                self.rep_rsplits,
                self.out_dtype_tl,
                num_warps=4,
            )
        return output, logsumexp


def prepare_flash_mla_with_kvcache_w8a8(
    q_nope: torch.Tensor,
    q_rope: torch.Tensor,
    k_cache_lora: torch.Tensor,
    k_cache_rope: torch.Tensor,
    q_scale: torch.Tensor,
    k_scale: torch.Tensor,
    block_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    head_dim_v: int = HEAD_DIM_NOPE,
    *,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
    num_splits: Optional[int | torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
    lse: Optional[torch.Tensor] = None,
    initial_cache_seqlens: Optional[Sequence[int]] = None,
    max_cache_seqlens: Optional[Sequence[int]] = None,
    run_initial: bool = True,
) -> tuple[FlashMLAInt8PreparedHandle, tuple[torch.Tensor, torch.Tensor]]:
    """Validate inputs, prepare a zero-reallocation replay handle, and execute once.

    RoPE inputs are divided by the content scale. Active page IDs and lengths
    must be valid; active scales must be finite and positive. Unused cache
    slots may contain NaNs. Queries correspond to the final one or two cache
    tokens, and causal masks preserve their order.
    """
    batch, queries, heads, tensors, scale = validate_dense_int8_inputs(
        q_nope,
        q_rope,
        k_cache_lora,
        k_cache_rope,
        q_scale,
        k_scale,
        block_table,
        cache_seqlens,
        head_dim_v,
        softmax_scale=softmax_scale,
        causal=causal,
        device_label="PPU",
    )
    if k_cache_lora.ndim == 4:
        k_cache_lora = k_cache_lora.squeeze(2)
        k_cache_rope = k_cache_rope.squeeze(2)
        k_scale = k_scale.squeeze(2)
    k_scale_2d = k_scale.squeeze(-1)
    tensors = (
        q_nope,
        q_rope,
        k_cache_lora,
        k_cache_rope,
        q_scale,
        k_scale_2d,
        block_table,
        cache_seqlens,
    )
    if isinstance(num_splits, torch.Tensor):
        num_splits_int: Optional[int] = None
    elif num_splits is not None:
        if isinstance(num_splits, bool) or not isinstance(num_splits, int):
            raise TypeError("PPU MLA num_splits must be an integer, Tensor, or None")
        if num_splits not in (1, 2, 4, 8, 16):
            raise ValueError("num_splits must be one of 1, 2, 4, 8, 16")
        num_splits_int = num_splits
    else:
        num_splits_int = None

    validate_dense_outputs(out, lse, q_nope, q_rope.dtype, head_dim_v)
    max_capacity = block_table.shape[1] * PAGE_BLOCK_SIZE
    parse_host_lengths(
        initial_cache_seqlens, "initial_cache_seqlens", batch, max_capacity
    )
    parse_host_lengths(max_cache_seqlens, "max_cache_seqlens", batch, max_capacity)

    use_tle = is_ppu_tle_supported(PPU_W8A8_DENSE_TLE_PRIMITIVES)
    total_heads = queries * heads
    bh = 16 if total_heads <= 16 else (32 if total_heads <= 32 else 64)
    handle = FlashMLAInt8PreparedHandle(
        tensors,
        bh,
        scale,
        causal,
        use_tle=use_tle,
        disable_split=(num_splits_int == 1),
        out=out,
        lse=lse,
    )
    return (handle, (handle.out, handle.lse)) if not run_initial else (handle, handle())


def flash_mla_with_kvcache_w8a8(
    q_nope: torch.Tensor,
    q_rope: torch.Tensor,
    k_cache_lora: torch.Tensor,
    k_cache_rope: torch.Tensor,
    q_scale: torch.Tensor,
    k_scale: torch.Tensor,
    block_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    head_dim_v: int = HEAD_DIM_NOPE,
    tile_scheduler_metadata: Optional[object] = None,
    num_splits: Optional[int | torch.Tensor] = None,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
    out: Optional[torch.Tensor] = None,
    lse: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if tile_scheduler_metadata is not None:
        logger.debug("flash_mla INT8: ignoring external scheduler metadata on PPU")
    return prepare_flash_mla_with_kvcache_w8a8(
        q_nope,
        q_rope,
        k_cache_lora,
        k_cache_rope,
        q_scale,
        k_scale,
        block_table,
        cache_seqlens,
        head_dim_v,
        softmax_scale=softmax_scale,
        causal=causal,
        num_splits=num_splits,
        out=out,
        lse=lse,
    )[1]
