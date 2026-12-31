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

"""Pure FlagTree TLE dense W8A8 FlashMLA kernels for MetaX C550."""

import functools

import triton
import triton.language as tl

try:
    import triton.experimental.tle.language as tle
except ImportError:  # pragma: no cover - non-FlagTree Triton builds
    tle = None

from flaggems_vllm.utils import libentry


@functools.lru_cache(maxsize=1)
def _get_dense_u32_16_w4_layout():
    """4-warp distributed layout for loading (64, 16) packed uint32 ScoresI8."""
    return tle.gpu.distributed_linear_layout(
        [[0, 4], [0, 8]],
        [[1, 0], [2, 0], [4, 0], [8, 0], [0, 1], [0, 2]],
        [[16, 0], [32, 0]],
        [],
        [64, 16],
    )


@libentry()
@triton.jit
def build_dense_persistent_plan_kernel(
    Lengths,
    CumPages,
    BatchFirstW,
    BatchSlotStart,
    BatchNumSplits,
    B: tl.constexpr,
    W: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Build exact-wave GPU prefix-sum page partitioning without host sync."""
    idx = tl.arange(0, BLOCK)
    mask = idx < B
    lens = tl.load(Lengths + idx, mask=mask, other=0)
    pages = tl.where(mask, tl.cdiv(tl.maximum(lens, 0), 64), 0)
    inc = tl.cumsum(pages, axis=0)
    cum = inc - pages
    total = tl.sum(pages, axis=0)
    tl.store(CumPages + idx, cum, mask=mask)
    tl.store(CumPages + B, total)

    eff_w = tl.minimum(W, total)
    safe_tot = tl.maximum(total, 1).to(tl.int64)
    ew64 = eff_w.to(tl.int64)
    has_pg = mask & (pages > 0)
    wf = (((cum.to(tl.int64) + 1) * ew64 + safe_tot - 1) // safe_tot - 1).to(tl.int32)
    wl = ((inc.to(tl.int64) * ew64 + safe_tot - 1) // safe_tot - 1).to(tl.int32)
    ns = tl.where(has_pg, wl - wf + 1, 0)
    split_cnt = tl.where(ns > 1, ns, 0)
    slot_start = tl.cumsum(split_cnt, axis=0) - split_cnt
    tl.store(BatchFirstW + idx, tl.where(has_pg, wf, 0), mask=mask)
    tl.store(BatchSlotStart + idx, slot_start, mask=mask)
    tl.store(BatchNumSplits + idx, ns, mask=mask)


@libentry()
@triton.jit
def dense_fused_32kb_w4_kernel(
    Q,
    QR,
    KV,
    KR,
    QS,
    KS,
    Table,
    Lengths,
    BatchOrder,
    Output,
    LSE,
    Partial,
    SplitStats,
    TABLE_STRIDE: tl.constexpr,
    B: tl.constexpr,
    H: tl.constexpr,
    SQ: tl.constexpr,
    SPLITS: tl.constexpr,
    SCALE_LOG2: tl.constexpr,
    BH: tl.constexpr,
    CAUSAL: tl.constexpr,
    HAS_BATCH_ORDER: tl.constexpr,
    DEFER_DEN: tl.constexpr,
    USE_IGLP: tl.constexpr,
    QK_MMA: tl.constexpr,
    PV_MMA: tl.constexpr,
    ROPE_MMA: tl.constexpr,
    QT_COPY: tl.constexpr,
    QRT_COPY: tl.constexpr,
    K_SHARED: tl.constexpr,
    R_SHARED: tl.constexpr,
    P_SHARED: tl.constexpr,
    V_LDS: tl.constexpr,
):
    """32 KB auto-aliased pure-TLE dense fused kernel with 1x-INT8 PV (BH=16/32)."""
    head_tile = tl.program_id(0)
    split = tl.program_id(1)
    raw_b = tl.program_id(2)
    batch = tl.load(BatchOrder + raw_b) if HAS_BATCH_ORDER else raw_b
    merged: tl.constexpr = H * SQ
    heads = head_tile * BH + tl.arange(0, BH)
    q_row0 = batch.to(tl.int64) * merged + heads
    d128 = tl.arange(0, 128)
    d64 = tl.arange(0, 64)
    tokens = tl.arange(0, 64)
    WM_PV: tl.constexpr = 4
    MT_PV: tl.constexpr = 2
    QK_OP_A: tl.constexpr = tle.gpu.metax.DotOperandEncoding(0, QK_MMA)
    QK_OP_B: tl.constexpr = tle.gpu.metax.DotOperandEncoding(1, QK_MMA)
    PV_OP_A: tl.constexpr = tle.gpu.metax.DotOperandEncoding(0, PV_MMA)
    PV_OP_B: tl.constexpr = tle.gpu.metax.DotOperandEncoding(1, PV_MMA)
    ROPE_OP_A: tl.constexpr = tle.gpu.metax.DotOperandEncoding(0, ROPE_MMA)
    ROPE_OP_B: tl.constexpr = tle.gpu.metax.DotOperandEncoding(1, ROPE_MMA)

    qt0 = tle.gpu.set_layout(
        tl.load(
            tle.gpu.set_layout(Q + q_row0[None, :] * 512 + 0 + d128[:, None], QT_COPY)
        ),
        QK_OP_B,
    )
    qt1 = tle.gpu.set_layout(
        tl.load(
            tle.gpu.set_layout(Q + q_row0[None, :] * 512 + 128 + d128[:, None], QT_COPY)
        ),
        QK_OP_B,
    )
    qt2 = tle.gpu.set_layout(
        tl.load(
            tle.gpu.set_layout(Q + q_row0[None, :] * 512 + 256 + d128[:, None], QT_COPY)
        ),
        QK_OP_B,
    )
    qt3 = tle.gpu.set_layout(
        tl.load(
            tle.gpu.set_layout(Q + q_row0[None, :] * 512 + 384 + d128[:, None], QT_COPY)
        ),
        QK_OP_B,
    )
    qrt = tle.gpu.set_layout(
        tl.load(tle.gpu.set_layout(QR + q_row0[None, :] * 64 + d64[:, None], QRT_COPY)),
        ROPE_OP_B,
    )
    qs = tl.load(QS + q_row0) * SCALE_LOG2
    length = tl.load(Lengths + batch)
    pages = tl.cdiv(length, 64)
    begin = pages * split // SPLITS
    end = pages * (split + 1) // SPLITS

    acc0 = tle.gpu.set_layout(tl.zeros((128, BH), tl.float32), PV_MMA)
    acc1 = tle.gpu.set_layout(tl.zeros((128, BH), tl.float32), PV_MMA)
    acc2 = tle.gpu.set_layout(tl.zeros((128, BH), tl.float32), PV_MMA)
    acc3 = tle.gpu.set_layout(tl.zeros((128, BH), tl.float32), PV_MMA)
    if DEFER_DEN:
        den_acc = tle.gpu.set_layout(tl.zeros((64, BH), tl.float32), QK_MMA)
    else:
        rden = tl.zeros((BH,), tl.float32)
    rmax = tl.full((BH,), -float("inf"), tl.float32)

    for page_idx in range(begin, end):
        k_sm0 = tle.gpu.alloc((64, 128), tl.int8, layout=K_SHARED)
        k_sm1 = tle.gpu.alloc((64, 128), tl.int8, layout=K_SHARED)
        k_sm2 = tle.gpu.alloc((64, 128), tl.int8, layout=K_SHARED)
        k_sm3 = tle.gpu.alloc((64, 128), tl.int8, layout=K_SHARED)
        pg = tl.load(Table + batch.to(tl.int64) * TABLE_STRIDE + page_idx).to(tl.int64)
        valid = page_idx * 64 + tokens < length
        row_off = (pg * 64 + tokens) * 512
        ks = tl.load(KS + pg * 64 + tokens, mask=valid, other=0.0)
        # Commit k_sm0 alone so QK chunk 0 starts as soon as the first 8 KB arrives.
        tle.gpu.copy(
            KV + row_off[:, None] + 0 + d128[None, :],
            k_sm0,
            (64, 128),
            mask=valid[:, None],
            is_async=True,
        )
        tle.gpu.async_commit_group()
        tle.gpu.copy(
            KV + row_off[:, None] + 128 + d128[None, :],
            k_sm1,
            (64, 128),
            mask=valid[:, None],
            is_async=True,
        )
        tle.gpu.async_commit_group()
        tle.gpu.copy(
            KV + row_off[:, None] + 256 + d128[None, :],
            k_sm2,
            (64, 128),
            mask=valid[:, None],
            is_async=True,
        )
        tle.gpu.copy(
            KV + row_off[:, None] + 384 + d128[None, :],
            k_sm3,
            (64, 128),
            mask=valid[:, None],
            is_async=True,
        )
        tle.gpu.async_commit_group()
        tle.gpu.async_wait_group(2)
        tle.gpu.metax.barrier()
        qk = tle.gpu.set_layout(
            tl.dot(
                tle.gpu.set_layout(k_sm0.load(), QK_OP_A),
                qt0,
                tl.zeros((64, BH), tl.int32),
                out_dtype=tl.int32,
            ),
            QK_MMA,
        )
        vt0 = tle.gpu.set_layout(
            tle.gpu.set_layout(k_sm0.load(), V_LDS)
            .reshape(64, WM_PV, 16, MT_PV)
            .permute(3, 1, 2, 0)
            .reshape(128, 64),
            PV_OP_A,
        )
        tle.gpu.metax.barrier_shared()
        r_sm = tle.gpu.alloc((64, 64), QR.dtype.element_ty, layout=R_SHARED)
        tle.gpu.copy(
            KR + (pg * 64 + tokens[:, None]) * 64 + d64[None, :],
            r_sm,
            (64, 64),
            mask=valid[:, None],
            is_async=True,
        )
        tle.gpu.async_commit_group()
        tle.gpu.async_wait_group(2)
        tle.gpu.metax.barrier()
        qk = tle.gpu.set_layout(
            tl.dot(
                tle.gpu.set_layout(k_sm1.load(), QK_OP_A),
                qt1,
                qk,
                out_dtype=tl.int32,
            ),
            QK_MMA,
        )
        tle.gpu.async_wait_group(1)
        tle.gpu.metax.barrier()
        qk = tle.gpu.set_layout(
            tl.dot(
                tle.gpu.set_layout(k_sm2.load(), QK_OP_A),
                qt2,
                qk,
                out_dtype=tl.int32,
            ),
            QK_MMA,
        )
        qk = tle.gpu.set_layout(
            tl.dot(
                tle.gpu.set_layout(k_sm3.load(), QK_OP_A),
                qt3,
                qk,
                out_dtype=tl.int32,
            ),
            QK_MMA,
        )
        tle.gpu.async_wait_group(0)
        tle.gpu.metax.barrier()
        rope_s = tle.gpu.set_layout(
            tl.dot(
                tle.gpu.set_layout(r_sm.load(), ROPE_OP_A),
                qrt,
                tl.zeros((64, BH), tl.float32),
            ),
            ROPE_MMA,
        )
        score_f = qk.to(tl.float32) + rope_s
        scores = tl.where(
            valid[:, None], score_f * qs[None, :] * ks[:, None], -float("inf")
        )
        if CAUSAL:
            if page_idx * 64 + 64 > length - SQ + 1:
                rel = length - SQ + 1 - page_idx * 64
                h_loc = head_tile * BH + tl.arange(0, BH)
                attend = tokens[:, None] < (rel + (h_loc // H))[None, :]
                scores = tl.where(attend, scores, -float("inf"))
        pmax = tl.max(scores, axis=0)
        nmax = tl.maximum(rmax, pmax)
        safe = tl.where(nmax == -float("inf"), 0.0, nmax)
        probs = tl.exp2(scores - safe[None, :])
        alpha = tl.exp2(rmax - safe)
        if DEFER_DEN:
            den_acc = den_acc * alpha[None, :] + probs
        else:
            rden = rden * alpha + tl.sum(probs, axis=0)
        rmax = nmax
        weighted = probs * ks[:, None]
        ppeak = tl.max(weighted, axis=0)
        # Per-page full-range 7-bit P quantization avoids cross-page shift loss
        # while halving PV MMA count and SMEM traffic vs 2x-INT8 PV.
        pscale = tl.maximum(ppeak * (1.0 / 127.0), 1e-30)
        q_i8 = (weighted * (1.0 / pscale[None, :]) + 0.5).to(tl.int8)
        tle.gpu.metax.barrier_shared()
        p_sm = tle.gpu.alloc((BH, 64), tl.int8, layout=P_SHARED)
        p_sm.store(tl.trans(q_i8))
        tle.gpu.metax.barrier_shared()
        pt = tle.gpu.set_layout(tl.trans(p_sm.load()), PV_OP_B)
        if USE_IGLP:
            tle.gpu.metax.iglp(0)
        acc0 = (
            acc0 * alpha[None, :]
            + tle.gpu.set_layout(
                tl.dot(vt0, pt, tl.zeros((128, BH), tl.int32), out_dtype=tl.int32),
                PV_MMA,
            ).to(tl.float32)
            * pscale[None, :]
        )
        vt1 = tle.gpu.set_layout(
            tle.gpu.set_layout(k_sm1.load(), V_LDS)
            .reshape(64, WM_PV, 16, MT_PV)
            .permute(3, 1, 2, 0)
            .reshape(128, 64),
            PV_OP_A,
        )
        if USE_IGLP:
            tle.gpu.metax.iglp(0)
        acc1 = (
            acc1 * alpha[None, :]
            + tle.gpu.set_layout(
                tl.dot(vt1, pt, tl.zeros((128, BH), tl.int32), out_dtype=tl.int32),
                PV_MMA,
            ).to(tl.float32)
            * pscale[None, :]
        )
        vt2 = tle.gpu.set_layout(
            tle.gpu.set_layout(k_sm2.load(), V_LDS)
            .reshape(64, WM_PV, 16, MT_PV)
            .permute(3, 1, 2, 0)
            .reshape(128, 64),
            PV_OP_A,
        )
        if USE_IGLP:
            tle.gpu.metax.iglp(0)
        acc2 = (
            acc2 * alpha[None, :]
            + tle.gpu.set_layout(
                tl.dot(vt2, pt, tl.zeros((128, BH), tl.int32), out_dtype=tl.int32),
                PV_MMA,
            ).to(tl.float32)
            * pscale[None, :]
        )
        vt3 = tle.gpu.set_layout(
            tle.gpu.set_layout(k_sm3.load(), V_LDS)
            .reshape(64, WM_PV, 16, MT_PV)
            .permute(3, 1, 2, 0)
            .reshape(128, 64),
            PV_OP_A,
        )
        if USE_IGLP:
            tle.gpu.metax.iglp(0)
        acc3 = (
            acc3 * alpha[None, :]
            + tle.gpu.set_layout(
                tl.dot(vt3, pt, tl.zeros((128, BH), tl.int32), out_dtype=tl.int32),
                PV_MMA,
            ).to(tl.float32)
            * pscale[None, :]
        )
        tle.gpu.metax.barrier_shared()

    if DEFER_DEN:
        rden = tl.sum(den_acc, axis=0)
    q_row = batch.to(tl.int64) * merged + heads
    if SPLITS == 1:
        inv_den = 1.0 / tl.where(rden > 0.0, rden, 1.0)
        tl.store(
            Output + q_row[None, :] * 512 + 0 + d128[:, None],
            (acc0 * inv_den[None, :])
            .to(Output.dtype.element_ty)
            .reshape(MT_PV, WM_PV, 16, BH)
            .permute(1, 2, 0, 3)
            .reshape(128, BH),
        )
        tl.store(
            Output + q_row[None, :] * 512 + 128 + d128[:, None],
            (acc1 * inv_den[None, :])
            .to(Output.dtype.element_ty)
            .reshape(MT_PV, WM_PV, 16, BH)
            .permute(1, 2, 0, 3)
            .reshape(128, BH),
        )
        tl.store(
            Output + q_row[None, :] * 512 + 256 + d128[:, None],
            (acc2 * inv_den[None, :])
            .to(Output.dtype.element_ty)
            .reshape(MT_PV, WM_PV, 16, BH)
            .permute(1, 2, 0, 3)
            .reshape(128, BH),
        )
        tl.store(
            Output + q_row[None, :] * 512 + 384 + d128[:, None],
            (acc3 * inv_den[None, :])
            .to(Output.dtype.element_ty)
            .reshape(MT_PV, WM_PV, 16, BH)
            .permute(1, 2, 0, 3)
            .reshape(128, BH),
        )
        tl.store(
            LSE + (batch.to(tl.int64) * H + heads % H) * SQ + heads // H,
            tl.where(
                rden > 0.0,
                rmax * 0.6931471805599453 + tl.log(rden),
                float("inf"),
            ),
        )
    else:
        p_base = (split.to(tl.int64) * B * merged + q_row[None, :]) * 512
        tl.store(
            Partial + p_base + 0 + d128[:, None],
            acc0.reshape(MT_PV, WM_PV, 16, BH).permute(1, 2, 0, 3).reshape(128, BH),
        )
        tl.store(
            Partial + p_base + 128 + d128[:, None],
            acc1.reshape(MT_PV, WM_PV, 16, BH).permute(1, 2, 0, 3).reshape(128, BH),
        )
        tl.store(
            Partial + p_base + 256 + d128[:, None],
            acc2.reshape(MT_PV, WM_PV, 16, BH).permute(1, 2, 0, 3).reshape(128, BH),
        )
        tl.store(
            Partial + p_base + 384 + d128[:, None],
            acc3.reshape(MT_PV, WM_PV, 16, BH).permute(1, 2, 0, 3).reshape(128, BH),
        )
        tl.store(SplitStats + (split.to(tl.int64) * 2 + 0) * B * merged + q_row, rmax)
        tl.store(SplitStats + (split.to(tl.int64) * 2 + 1) * B * merged + q_row, rden)


@libentry()
@triton.jit
def dense_fused_32kb_w4_persistent_kernel(
    Q,
    QR,
    KV,
    KR,
    QS,
    KS,
    Table,
    Lengths,
    CumPages,
    BatchFirstW,
    BatchSlotStart,
    BatchNumSplits,
    Output,
    LSE,
    Partial,
    SplitStats,
    TABLE_STRIDE: tl.constexpr,
    B: tl.constexpr,
    H: tl.constexpr,
    SQ: tl.constexpr,
    W: tl.constexpr,
    SCALE_LOG2: tl.constexpr,
    BH: tl.constexpr,
    CAUSAL: tl.constexpr,
    USE_IGLP: tl.constexpr,
    QK_MMA: tl.constexpr,
    PV_MMA: tl.constexpr,
    ROPE_MMA: tl.constexpr,
    QT_COPY: tl.constexpr,
    QRT_COPY: tl.constexpr,
    K_SHARED: tl.constexpr,
    R_SHARED: tl.constexpr,
    P_SHARED: tl.constexpr,
    V_LDS: tl.constexpr,
):
    """Exact-wave persistent 32 KB pure-TLE fused BH=16 kernel (zero tail wave)."""
    head_tile = tl.program_id(0)
    worker = tl.program_id(1)
    total = tl.load(CumPages + B)
    eff_w = tl.minimum(W, total)
    if worker >= eff_w:
        return
    lo = (total.to(tl.int64) * worker // eff_w).to(tl.int32)
    hi = (total.to(tl.int64) * (worker + 1) // eff_w).to(tl.int32)
    if lo >= hi:
        return

    # Binary search CumPages[0..B] for first batch overlapping [lo, hi).
    b_lo = 0
    b_hi = B
    for _ in tl.static_range(9):
        if b_lo + 1 < b_hi:
            mid = (b_lo + b_hi) >> 1
            if tl.load(CumPages + mid) <= lo:
                b_lo = mid
            else:
                b_hi = mid
    batch = b_lo

    merged: tl.constexpr = H * SQ
    heads = head_tile * BH + tl.arange(0, BH)
    d128 = tl.arange(0, 128)
    d64 = tl.arange(0, 64)
    tokens = tl.arange(0, 64)
    tok512 = tokens[:, None] * 512 + d128[None, :]
    tok64 = tokens[:, None] * 64 + d64[None, :]
    WM_PV: tl.constexpr = 4
    MT_PV: tl.constexpr = 2
    QK_OP_A: tl.constexpr = tle.gpu.metax.DotOperandEncoding(0, QK_MMA)
    QK_OP_B: tl.constexpr = tle.gpu.metax.DotOperandEncoding(1, QK_MMA)
    PV_OP_A: tl.constexpr = tle.gpu.metax.DotOperandEncoding(0, PV_MMA)
    PV_OP_B: tl.constexpr = tle.gpu.metax.DotOperandEncoding(1, PV_MMA)
    ROPE_OP_A: tl.constexpr = tle.gpu.metax.DotOperandEncoding(0, ROPE_MMA)
    ROPE_OP_B: tl.constexpr = tle.gpu.metax.DotOperandEncoding(1, ROPE_MMA)

    cur = lo
    while cur < hi:
        b_start = tl.load(CumPages + batch)
        b_end = tl.load(CumPages + batch + 1)
        seg_end = tl.minimum(hi, b_end)
        if cur < seg_end:
            begin = cur - b_start
            end = seg_end - b_start
            q_row0 = batch.to(tl.int64) * merged + heads
            qt0 = tle.gpu.set_layout(
                tl.load(
                    tle.gpu.set_layout(
                        Q + q_row0[None, :] * 512 + 0 + d128[:, None], QT_COPY
                    )
                ),
                QK_OP_B,
            )
            qt1 = tle.gpu.set_layout(
                tl.load(
                    tle.gpu.set_layout(
                        Q + q_row0[None, :] * 512 + 128 + d128[:, None], QT_COPY
                    )
                ),
                QK_OP_B,
            )
            qt2 = tle.gpu.set_layout(
                tl.load(
                    tle.gpu.set_layout(
                        Q + q_row0[None, :] * 512 + 256 + d128[:, None], QT_COPY
                    )
                ),
                QK_OP_B,
            )
            qt3 = tle.gpu.set_layout(
                tl.load(
                    tle.gpu.set_layout(
                        Q + q_row0[None, :] * 512 + 384 + d128[:, None], QT_COPY
                    )
                ),
                QK_OP_B,
            )
            qrt = tle.gpu.set_layout(
                tl.load(
                    tle.gpu.set_layout(
                        QR + q_row0[None, :] * 64 + d64[:, None], QRT_COPY
                    )
                ),
                ROPE_OP_B,
            )
            qs = tl.load(QS + q_row0) * SCALE_LOG2
            length = tl.load(Lengths + batch)
            tbl_base = Table + batch.to(tl.int64) * TABLE_STRIDE

            acc0 = tle.gpu.set_layout(tl.zeros((128, BH), tl.float32), PV_MMA)
            acc1 = tle.gpu.set_layout(tl.zeros((128, BH), tl.float32), PV_MMA)
            acc2 = tle.gpu.set_layout(tl.zeros((128, BH), tl.float32), PV_MMA)
            acc3 = tle.gpu.set_layout(tl.zeros((128, BH), tl.float32), PV_MMA)
            den_acc = tle.gpu.set_layout(tl.zeros((64, BH), tl.float32), QK_MMA)
            rmax = tl.full((BH,), -float("inf"), tl.float32)

            for page_idx in range(begin, end):
                k_sm0 = tle.gpu.alloc((64, 128), tl.int8, layout=K_SHARED)
                k_sm1 = tle.gpu.alloc((64, 128), tl.int8, layout=K_SHARED)
                k_sm2 = tle.gpu.alloc((64, 128), tl.int8, layout=K_SHARED)
                k_sm3 = tle.gpu.alloc((64, 128), tl.int8, layout=K_SHARED)
                pg = tl.load(tbl_base + page_idx).to(tl.int64)
                valid = page_idx * 64 + tokens < length
                kv_pg = KV + pg * 32768
                ks = tl.load(KS + pg * 64 + tokens, mask=valid, other=0.0)
                tle.gpu.copy(
                    kv_pg + tok512 + 0,
                    k_sm0,
                    (64, 128),
                    mask=valid[:, None],
                    is_async=True,
                )
                tle.gpu.async_commit_group()
                tle.gpu.copy(
                    kv_pg + tok512 + 128,
                    k_sm1,
                    (64, 128),
                    mask=valid[:, None],
                    is_async=True,
                )
                tle.gpu.async_commit_group()
                tle.gpu.copy(
                    kv_pg + tok512 + 256,
                    k_sm2,
                    (64, 128),
                    mask=valid[:, None],
                    is_async=True,
                )
                tle.gpu.copy(
                    kv_pg + tok512 + 384,
                    k_sm3,
                    (64, 128),
                    mask=valid[:, None],
                    is_async=True,
                )
                tle.gpu.async_commit_group()
                tle.gpu.async_wait_group(2)
                tle.gpu.metax.barrier()
                qk = tle.gpu.set_layout(
                    tl.dot(
                        tle.gpu.set_layout(k_sm0.load(), QK_OP_A),
                        qt0,
                        tl.zeros((64, BH), tl.int32),
                        out_dtype=tl.int32,
                    ),
                    QK_MMA,
                )
                vt0 = tle.gpu.set_layout(
                    tle.gpu.set_layout(k_sm0.load(), V_LDS)
                    .reshape(64, WM_PV, 16, MT_PV)
                    .permute(3, 1, 2, 0)
                    .reshape(128, 64),
                    PV_OP_A,
                )
                tle.gpu.metax.barrier_shared()
                r_sm = tle.gpu.alloc((64, 64), QR.dtype.element_ty, layout=R_SHARED)
                tle.gpu.copy(
                    KR + pg * 4096 + tok64,
                    r_sm,
                    (64, 64),
                    mask=valid[:, None],
                    is_async=True,
                )
                tle.gpu.async_commit_group()
                tle.gpu.async_wait_group(2)
                tle.gpu.metax.barrier()
                qk = tle.gpu.set_layout(
                    tl.dot(
                        tle.gpu.set_layout(k_sm1.load(), QK_OP_A),
                        qt1,
                        qk,
                        out_dtype=tl.int32,
                    ),
                    QK_MMA,
                )
                tle.gpu.async_wait_group(1)
                tle.gpu.metax.barrier()
                qk = tle.gpu.set_layout(
                    tl.dot(
                        tle.gpu.set_layout(k_sm2.load(), QK_OP_A),
                        qt2,
                        qk,
                        out_dtype=tl.int32,
                    ),
                    QK_MMA,
                )
                qk = tle.gpu.set_layout(
                    tl.dot(
                        tle.gpu.set_layout(k_sm3.load(), QK_OP_A),
                        qt3,
                        qk,
                        out_dtype=tl.int32,
                    ),
                    QK_MMA,
                )
                tle.gpu.async_wait_group(0)
                tle.gpu.metax.barrier()
                rope_s = tle.gpu.set_layout(
                    tl.dot(
                        tle.gpu.set_layout(r_sm.load(), ROPE_OP_A),
                        qrt,
                        tl.zeros((64, BH), tl.float32),
                    ),
                    ROPE_MMA,
                )
                score_f = qk.to(tl.float32) + rope_s
                scores = tl.where(
                    valid[:, None], score_f * qs[None, :] * ks[:, None], -float("inf")
                )
                if CAUSAL:
                    if page_idx * 64 + 64 > length - SQ + 1:
                        rel = length - SQ + 1 - page_idx * 64
                        h_loc = head_tile * BH + tl.arange(0, BH)
                        attend = tokens[:, None] < (rel + (h_loc // H))[None, :]
                        scores = tl.where(attend, scores, -float("inf"))
                pmax = tl.max(scores, axis=0)
                nmax = tl.maximum(rmax, pmax)
                safe = tl.where(nmax == -float("inf"), 0.0, nmax)
                probs = tl.exp2(scores - safe[None, :])
                alpha = tl.exp2(rmax - safe)
                den_acc = den_acc * alpha[None, :] + probs
                rmax = nmax
                weighted = probs * ks[:, None]
                ppeak = tl.max(weighted, axis=0)
                pscale = tl.maximum(ppeak * (1.0 / 127.0), 1e-30)
                q_i8 = (weighted * (1.0 / pscale[None, :]) + 0.5).to(tl.int8)
                tle.gpu.metax.barrier_shared()
                p_sm = tle.gpu.alloc((BH, 64), tl.int8, layout=P_SHARED)
                p_sm.store(tl.trans(q_i8))
                tle.gpu.metax.barrier_shared()
                pt = tle.gpu.set_layout(tl.trans(p_sm.load()), PV_OP_B)
                if USE_IGLP:
                    tle.gpu.metax.iglp(0)
                acc0 = (
                    acc0 * alpha[None, :]
                    + tle.gpu.set_layout(
                        tl.dot(
                            vt0, pt, tl.zeros((128, BH), tl.int32), out_dtype=tl.int32
                        ),
                        PV_MMA,
                    ).to(tl.float32)
                    * pscale[None, :]
                )
                vt1 = tle.gpu.set_layout(
                    tle.gpu.set_layout(k_sm1.load(), V_LDS)
                    .reshape(64, WM_PV, 16, MT_PV)
                    .permute(3, 1, 2, 0)
                    .reshape(128, 64),
                    PV_OP_A,
                )
                if USE_IGLP:
                    tle.gpu.metax.iglp(0)
                acc1 = (
                    acc1 * alpha[None, :]
                    + tle.gpu.set_layout(
                        tl.dot(
                            vt1, pt, tl.zeros((128, BH), tl.int32), out_dtype=tl.int32
                        ),
                        PV_MMA,
                    ).to(tl.float32)
                    * pscale[None, :]
                )
                vt2 = tle.gpu.set_layout(
                    tle.gpu.set_layout(k_sm2.load(), V_LDS)
                    .reshape(64, WM_PV, 16, MT_PV)
                    .permute(3, 1, 2, 0)
                    .reshape(128, 64),
                    PV_OP_A,
                )
                if USE_IGLP:
                    tle.gpu.metax.iglp(0)
                acc2 = (
                    acc2 * alpha[None, :]
                    + tle.gpu.set_layout(
                        tl.dot(
                            vt2, pt, tl.zeros((128, BH), tl.int32), out_dtype=tl.int32
                        ),
                        PV_MMA,
                    ).to(tl.float32)
                    * pscale[None, :]
                )
                vt3 = tle.gpu.set_layout(
                    tle.gpu.set_layout(k_sm3.load(), V_LDS)
                    .reshape(64, WM_PV, 16, MT_PV)
                    .permute(3, 1, 2, 0)
                    .reshape(128, 64),
                    PV_OP_A,
                )
                if USE_IGLP:
                    tle.gpu.metax.iglp(0)
                acc3 = (
                    acc3 * alpha[None, :]
                    + tle.gpu.set_layout(
                        tl.dot(
                            vt3, pt, tl.zeros((128, BH), tl.int32), out_dtype=tl.int32
                        ),
                        PV_MMA,
                    ).to(tl.float32)
                    * pscale[None, :]
                )
                tle.gpu.metax.barrier_shared()

            rden = tl.sum(den_acc, axis=0)
            ns = tl.load(BatchNumSplits + batch)
            if ns == 1:
                inv_den = 1.0 / tl.where(rden > 0.0, rden, 1.0)
                tl.store(
                    Output + q_row0[None, :] * 512 + 0 + d128[:, None],
                    (acc0 * inv_den[None, :])
                    .to(Output.dtype.element_ty)
                    .reshape(MT_PV, WM_PV, 16, BH)
                    .permute(1, 2, 0, 3)
                    .reshape(128, BH),
                )
                tl.store(
                    Output + q_row0[None, :] * 512 + 128 + d128[:, None],
                    (acc1 * inv_den[None, :])
                    .to(Output.dtype.element_ty)
                    .reshape(MT_PV, WM_PV, 16, BH)
                    .permute(1, 2, 0, 3)
                    .reshape(128, BH),
                )
                tl.store(
                    Output + q_row0[None, :] * 512 + 256 + d128[:, None],
                    (acc2 * inv_den[None, :])
                    .to(Output.dtype.element_ty)
                    .reshape(MT_PV, WM_PV, 16, BH)
                    .permute(1, 2, 0, 3)
                    .reshape(128, BH),
                )
                tl.store(
                    Output + q_row0[None, :] * 512 + 384 + d128[:, None],
                    (acc3 * inv_den[None, :])
                    .to(Output.dtype.element_ty)
                    .reshape(MT_PV, WM_PV, 16, BH)
                    .permute(1, 2, 0, 3)
                    .reshape(128, BH),
                )
                tl.store(
                    LSE + (batch.to(tl.int64) * H + heads % H) * SQ + heads // H,
                    tl.where(
                        rden > 0.0,
                        rmax * 0.6931471805599453 + tl.log(rden),
                        float("inf"),
                    ),
                )
            else:
                slot = tl.load(BatchSlotStart + batch) + (
                    worker - tl.load(BatchFirstW + batch)
                )
                p_base = (slot.to(tl.int64) * merged + heads[None, :]) * 512
                tl.store(
                    Partial + p_base + 0 + d128[:, None],
                    acc0.reshape(MT_PV, WM_PV, 16, BH)
                    .permute(1, 2, 0, 3)
                    .reshape(128, BH),
                )
                tl.store(
                    Partial + p_base + 128 + d128[:, None],
                    acc1.reshape(MT_PV, WM_PV, 16, BH)
                    .permute(1, 2, 0, 3)
                    .reshape(128, BH),
                )
                tl.store(
                    Partial + p_base + 256 + d128[:, None],
                    acc2.reshape(MT_PV, WM_PV, 16, BH)
                    .permute(1, 2, 0, 3)
                    .reshape(128, BH),
                )
                tl.store(
                    Partial + p_base + 384 + d128[:, None],
                    acc3.reshape(MT_PV, WM_PV, 16, BH)
                    .permute(1, 2, 0, 3)
                    .reshape(128, BH),
                )
                tl.store(
                    SplitStats + (slot.to(tl.int64) * 2 + 0) * merged + heads, rmax
                )
                tl.store(
                    SplitStats + (slot.to(tl.int64) * 2 + 1) * merged + heads, rden
                )
        cur = seg_end
        batch += 1


@libentry()
@triton.jit
def merge_dense_persistent_fused_kernel(
    Partial,
    SplitStats,
    BatchSlotStart,
    BatchNumSplits,
    Output,
    LSE,
    H: tl.constexpr,
    SQ: tl.constexpr,
):
    """Merge only batches split across persistent workers and zero empty rows."""
    batch = tl.program_id(0)
    h = tl.program_id(1)
    ns = tl.load(BatchNumSplits + batch)
    if ns == 1:
        return
    merged: tl.constexpr = H * SQ
    row = batch.to(tl.int64) * merged + h
    d = tl.arange(0, 512)
    if ns == 0:
        tl.store(
            Output + row * 512 + d, tl.zeros((512,), dtype=Output.dtype.element_ty)
        )
        tl.store(LSE + (batch.to(tl.int64) * H + h % H) * SQ + h // H, float("inf"))
        return
    slot0 = tl.load(BatchSlotStart + batch)
    gmax = -float("inf")
    for s in range(0, ns):
        mx = tl.load(SplitStats + ((slot0 + s).to(tl.int64) * 2 + 0) * merged + h)
        gmax = tl.maximum(gmax, mx)
    safe = tl.where(gmax == -float("inf"), 0.0, gmax)
    gden = 0.0
    acc = tl.zeros((512,), tl.float32)
    for s in range(0, ns):
        st = (slot0 + s).to(tl.int64)
        mx = tl.load(SplitStats + (st * 2 + 0) * merged + h)
        dn = tl.load(SplitStats + (st * 2 + 1) * merged + h)
        w = tl.exp2(mx - safe)
        gden += dn * w
        acc += tl.load(Partial + (st * merged + h) * 512 + d) * w
    inv = 1.0 / tl.where(gden > 0.0, gden, 1.0)
    tl.store(Output + row * 512 + d, (acc * inv).to(Output.dtype.element_ty))
    tl.store(
        LSE + (batch.to(tl.int64) * H + h % H) * SQ + h // H,
        tl.where(gden > 0.0, gmax * 0.6931471805599453 + tl.log(gden), float("inf")),
    )


# ---------------------------------------------------------------------------
# Pure-TLE 1x-INT8 Per-Page-Scale Staged Dense Kernels (BH=64, <=1200 MiB)
# ---------------------------------------------------------------------------


@triton.jit
def _load_dense_p_i8_u32(
    ScoresU32,
    ws_b,
    page_idx,
    max_pages,
    merged,
    c_off_u32,
    U32_LOAD: tl.constexpr,
    I32_SC: tl.constexpr,
):
    ws_page = (
        (ws_b * max_pages + page_idx)
        if I32_SC
        else (ws_b.to(tl.int64) * max_pages + page_idx)
    )
    packed = tl.load(
        tle.gpu.set_layout(ScoresU32 + ws_page * (merged * 16) + c_off_u32, U32_LOAD)
    )
    b0 = packed.to(tl.int8)
    b1 = (packed >> 8).to(tl.int8)
    b2 = (packed >> 16).to(tl.int8)
    b3 = (packed >> 24).to(tl.int8)
    return tl.join(tl.join(b0, b2), tl.join(b1, b3)).reshape(64, 64)


@libentry()
@triton.jit
def dense_scores_1x_i8_tle_kernel(
    Q,
    QR,
    KV,
    KR,
    QS,
    KS,
    Table,
    Lengths,
    BatchOrder,
    ScoresI8,
    PageLogScale,
    SplitStats,
    GlobalMax,
    GlobalInvDen,
    LSE,
    RowBad,
    B_OFFSET,
    TABLE_STRIDE: tl.constexpr,
    H: tl.constexpr,
    SQ: tl.constexpr,
    CAP: tl.constexpr,
    SPLITS: tl.constexpr,
    SCALE_LOG2: tl.constexpr,
    CAUSAL: tl.constexpr,
    DIRECT_EXP: tl.constexpr,
    REPAIR_ONLY: tl.constexpr,
    HAS_BATCH_ORDER: tl.constexpr,
    QK_MMA: tl.constexpr,
    ROPE_MMA: tl.constexpr,
    QT_COPY: tl.constexpr,
    QRT_COPY: tl.constexpr,
    K_SHARED: tl.constexpr,
    R_SHARED: tl.constexpr,
    I8_STORE: tl.constexpr,
    PE_LIN: tl.constexpr,
    I32_KV: tl.constexpr = True,
    I32_SC: tl.constexpr = True,
):
    """Dense 1x-INT8 scores kernel keeping <=168 VGPRs (occ=3) under CAUSAL."""
    split = tl.program_id(0)
    head_tile = tl.program_id(1)
    local_b = tl.program_id(2)
    if REPAIR_ONLY:
        bad_idx = (split * tl.num_programs(2) + local_b) * tl.num_programs(
            1
        ) + head_tile
        if tl.load(RowBad + bad_idx) == 0:
            return
    batch = (
        tl.load(BatchOrder + local_b + B_OFFSET)
        if HAS_BATCH_ORDER
        else (local_b + B_OFFSET)
    )
    ws_b = local_b
    merged: tl.constexpr = H * SQ
    heads = head_tile * 64 + tl.arange(0, 64)
    q_row = (
        (batch * merged + heads) if I32_SC else (batch.to(tl.int64) * merged + heads)
    )
    d128 = tl.arange(0, 128)
    d64 = tl.arange(0, 64)
    tokens = tl.arange(0, 64)
    QK_OP_A: tl.constexpr = tle.gpu.metax.DotOperandEncoding(0, QK_MMA)
    QK_OP_B: tl.constexpr = tle.gpu.metax.DotOperandEncoding(1, QK_MMA)
    ROPE_OP_A: tl.constexpr = tle.gpu.metax.DotOperandEncoding(0, ROPE_MMA)
    ROPE_OP_B: tl.constexpr = tle.gpu.metax.DotOperandEncoding(1, ROPE_MMA)
    qt0 = tle.gpu.set_layout(
        tl.load(
            tle.gpu.set_layout(Q + q_row[None, :] * 512 + 0 + d128[:, None], QT_COPY)
        ),
        QK_OP_B,
    )
    qt1 = tle.gpu.set_layout(
        tl.load(
            tle.gpu.set_layout(Q + q_row[None, :] * 512 + 128 + d128[:, None], QT_COPY)
        ),
        QK_OP_B,
    )
    qt2 = tle.gpu.set_layout(
        tl.load(
            tle.gpu.set_layout(Q + q_row[None, :] * 512 + 256 + d128[:, None], QT_COPY)
        ),
        QK_OP_B,
    )
    qt3 = tle.gpu.set_layout(
        tl.load(
            tle.gpu.set_layout(Q + q_row[None, :] * 512 + 384 + d128[:, None], QT_COPY)
        ),
        QK_OP_B,
    )
    qrt = tle.gpu.set_layout(
        tl.load(tle.gpu.set_layout(QR + q_row[None, :] * 64 + d64[:, None], QRT_COPY)),
        ROPE_OP_B,
    )
    qs = tl.load(QS + q_row) * SCALE_LOG2
    raw_length = tl.load(Lengths + batch)
    pages = tl.cdiv(raw_length, 64)
    # When H >= 64, all 64 heads in a tile belong to one query, folding causal
    # masking into scalar eff_length with zero extra VGPRs.
    SCALAR_CAUSAL: tl.constexpr = CAUSAL and (H >= 64) and (H % 64 == 0)
    if SCALAR_CAUSAL:
        eff_length = tl.maximum(raw_length - SQ + (head_tile * 64) // H + 1, 0)
    else:
        eff_length = raw_length
    max_pages: tl.constexpr = CAP // 64
    begin = 0 if SPLITS == 1 else (pages * split // SPLITS)
    end = pages if SPLITS == 1 else (pages * (split + 1) // SPLITS)

    k_sm1 = tle.gpu.alloc((64, 128), tl.int8, layout=K_SHARED)
    if DIRECT_EXP:
        split_den = tl.zeros((64,), tl.float32)
        split_peak = tl.zeros((64,), tl.float32)
    else:
        split_max = tl.full((64,), -float("inf"), tl.float32)
        split_den = tl.zeros((64,), tl.float32)

    for page_idx in range(begin, end):
        k_sm0 = tle.gpu.alloc((64, 128), tl.int8, layout=K_SHARED)
        pg_off = (
            (batch * TABLE_STRIDE + page_idx)
            if I32_SC
            else (batch.to(tl.int64) * TABLE_STRIDE + page_idx)
        )
        pg = tl.load(Table + pg_off)
        pg_kv = pg if I32_KV else pg.to(tl.int64)
        pg_sc = pg if I32_SC else pg.to(tl.int64)
        valid = page_idx * 64 + tokens < eff_length
        row_off = (pg_kv * 64 + tokens) * 512
        ks = tl.load(KS + pg_sc * 64 + tokens, mask=valid, other=0.0)
        tle.gpu.copy(
            KV + row_off[:, None] + 0 + d128[None, :],
            k_sm0,
            (64, 128),
            mask=valid[:, None],
            is_async=True,
        )
        tle.gpu.async_commit_group()
        tle.gpu.copy(
            KV + row_off[:, None] + 128 + d128[None, :],
            k_sm1,
            (64, 128),
            mask=valid[:, None],
            is_async=True,
        )
        tle.gpu.async_commit_group()
        tle.gpu.async_wait_group(1)
        tle.gpu.metax.barrier()
        qk = tle.gpu.set_layout(
            tl.dot(
                tle.gpu.set_layout(k_sm0.load(), QK_OP_A),
                qt0,
                tl.zeros((64, 64), tl.int32),
                out_dtype=tl.int32,
            ),
            QK_MMA,
        )
        tle.gpu.metax.barrier_shared()
        tle.gpu.copy(
            KV + row_off[:, None] + 256 + d128[None, :],
            k_sm0,
            (64, 128),
            mask=valid[:, None],
            is_async=True,
        )
        tle.gpu.async_commit_group()
        tle.gpu.async_wait_group(1)
        tle.gpu.metax.barrier()
        qk = tle.gpu.set_layout(
            tl.dot(
                tle.gpu.set_layout(k_sm1.load(), QK_OP_A),
                qt1,
                qk,
                out_dtype=tl.int32,
            ),
            QK_MMA,
        )
        tle.gpu.metax.barrier_shared()
        tle.gpu.copy(
            KV + row_off[:, None] + 384 + d128[None, :],
            k_sm1,
            (64, 128),
            mask=valid[:, None],
            is_async=True,
        )
        tle.gpu.async_commit_group()
        tle.gpu.async_wait_group(1)
        tle.gpu.metax.barrier()
        qk = tle.gpu.set_layout(
            tl.dot(
                tle.gpu.set_layout(k_sm0.load(), QK_OP_A),
                qt2,
                qk,
                out_dtype=tl.int32,
            ),
            QK_MMA,
        )
        tle.gpu.metax.barrier_shared()
        r_sm = tle.gpu.alloc((64, 64), QR.dtype.element_ty, layout=R_SHARED)
        tle.gpu.copy(
            KR + (pg_sc * 64 + tokens[:, None]) * 64 + d64[None, :],
            r_sm,
            (64, 64),
            mask=valid[:, None],
            is_async=True,
        )
        tle.gpu.async_commit_group()
        tle.gpu.async_wait_group(1)
        tle.gpu.metax.barrier()
        qk = tle.gpu.set_layout(
            tl.dot(
                tle.gpu.set_layout(k_sm1.load(), QK_OP_A),
                qt3,
                qk,
                out_dtype=tl.int32,
            ),
            QK_MMA,
        )
        tle.gpu.async_wait_group(0)
        tle.gpu.metax.barrier()
        score_f = tle.gpu.set_layout(
            tl.dot(
                tle.gpu.set_layout(r_sm.load(), ROPE_OP_A),
                qrt,
                tle.gpu.set_layout(qk.to(tl.float32), ROPE_MMA),
            ),
            ROPE_MMA,
        )
        tle.gpu.metax.barrier_shared()
        scores = tl.where(
            valid[:, None], score_f * qs[None, :] * ks[:, None], -float("inf")
        )
        if CAUSAL and not SCALAR_CAUSAL:
            # Depend on page_idx inside the boundary guard so LICM does not
            # hoist bound across the main loop and drop occupancy 3 -> 2.
            if page_idx * 64 + 64 > eff_length - SQ + 1:
                rel = eff_length - SQ + 1 - page_idx * 64
                h_loc = head_tile * 64 + tl.arange(0, 64)
                attend = tokens[:, None] < (rel + (h_loc // H))[None, :]
                scores = tl.where(attend, scores, -float("inf"))
        c_off = (
            ((heads[None, :] // 16) * 16 + (tokens[:, None] // 4)) * 16
            + (heads[None, :] % 16)
        ) * 4 + (tokens[:, None] % 4)
        ws_page = (
            (ws_b * max_pages + page_idx)
            if I32_SC
            else (ws_b.to(tl.int64) * max_pages + page_idx)
        )
        page_base = ws_page * merged * 64
        ps_ptr = tle.gpu.set_layout(PageLogScale + ws_page * merged + heads, PE_LIN)
        if DIRECT_EXP:
            probs = tl.exp2(scores)
            split_den += tl.sum(probs, axis=0)
            weighted = probs * ks[:, None]
            ppeak = tl.max(weighted, axis=0)
            pscale = tl.maximum(ppeak * (1.0 / 127.0), 1e-30)
            q_i8 = (weighted * (1.0 / pscale[None, :]) + 0.5).to(tl.int8)
            tl.store(tle.gpu.set_layout(ScoresI8 + page_base + c_off, I8_STORE), q_i8)
            log_sc = tl.where(ppeak > 0.0, tl.log2(pscale), -1e30)
            tl.store(ps_ptr, log_sc)
            split_peak = tl.maximum(split_peak, ppeak)
        else:
            pmax_raw = tl.max(scores, axis=0)
            has_valid = pmax_raw > -1e30
            safe_pmax = tl.where(has_valid, pmax_raw, 0.0)
            pmax = tl.where(has_valid, safe_pmax, -float("inf"))
            probs = tl.exp2(scores - safe_pmax[None, :])
            psum = tl.sum(probs, axis=0)
            weighted = probs * ks[:, None]
            ppeak = tl.max(weighted, axis=0)
            pscale = tl.maximum(ppeak * (1.0 / 127.0), 1e-30)
            q_i8 = (weighted * (1.0 / pscale[None, :]) + 0.5).to(tl.int8)
            tl.store(tle.gpu.set_layout(ScoresI8 + page_base + c_off, I8_STORE), q_i8)
            log_sc = tl.where(
                has_valid & (ppeak > 0.0), safe_pmax + tl.log2(pscale), -1e30
            )
            tl.store(ps_ptr, log_sc)
            raised = tl.maximum(split_max, pmax)
            safe_r = tl.where(raised == -float("inf"), 0.0, raised)
            split_den = split_den * tl.exp2(split_max - safe_r) + psum * tl.exp2(
                pmax - safe_r
            )
            split_max = raised

    sp_ep = tl.program_id(0)
    ht_ep = tl.program_id(1)
    lb_ep = tl.program_id(2)
    h_ep = ht_ep * 64 + tl.arange(0, 64)
    b_ep = (
        tl.load(BatchOrder + lb_ep + B_OFFSET)
        if HAS_BATCH_ORDER
        else (lb_ep + B_OFFSET)
    )
    if DIRECT_EXP:
        raw_len_ep = tl.load(Lengths + b_ep)
        pages_ep = tl.cdiv(raw_len_ep, 64)
        begin_ep = 0 if SPLITS == 1 else (pages_ep * sp_ep // SPLITS)
        end_ep = pages_ep if SPLITS == 1 else (pages_ep * (sp_ep + 1) // SPLITS)
        head_bound = (
            tl.maximum(raw_len_ep - SQ + (ht_ep * 64) // H + 1, 0)
            if SCALAR_CAUSAL
            else raw_len_ep
        )
        has_tokens = (begin_ep < end_ep) & (begin_ep * 64 < head_bound)
        bad_head = has_tokens & (
            (split_den <= 1e-3)
            | (split_den >= 1e14)
            | (split_den != split_den)
            | (split_peak >= 1e14)
            | (split_peak <= 1e-20)
            | (split_peak != split_peak)
        )
    if SPLITS == 1:
        if DIRECT_EXP:
            gmax = tl.zeros((64,), tl.float32)
            inv_den = 1.0 / tl.where(split_den > 0.0, split_den, 1.0)
            lse = tl.where(split_den > 0.0, tl.log(split_den), float("inf"))
            bad_ptr = RowBad + lb_ep * tl.num_programs(1) + ht_ep
            tl.store(
                tle.gpu.set_layout(bad_ptr + tl.zeros((64,), tl.int32), PE_LIN),
                tl.full((64,), 1, tl.int32),
                mask=bad_head,
            )
        else:
            gmax = tl.where(split_max == -float("inf"), 0.0, split_max)
            inv_den = 1.0 / tl.where(split_den > 0.0, split_den, 1.0)
            lse = tl.where(
                split_den > 0.0,
                split_max * 0.6931471805599453 + tl.log(split_den),
                float("inf"),
            )
            if REPAIR_ONLY:
                tl.store(RowBad + lb_ep * tl.num_programs(1) + ht_ep, 0)
        tl.store(
            tle.gpu.set_layout(GlobalMax + lb_ep.to(tl.int64) * merged + h_ep, PE_LIN),
            gmax,
        )
        tl.store(
            tle.gpu.set_layout(
                GlobalInvDen + lb_ep.to(tl.int64) * merged + h_ep, PE_LIN
            ),
            inv_den,
        )
        tl.store(
            tle.gpu.set_layout(
                LSE + (b_ep.to(tl.int64) * H + h_ep % H) * SQ + h_ep // H, PE_LIN
            ),
            lse,
        )
    else:
        st_off = (lb_ep.to(tl.int64) * SPLITS + sp_ep) * 2 * merged + h_ep
        if DIRECT_EXP:
            smax = tl.where(split_den > 0.0, 0.0, -float("inf"))
            tl.store(tle.gpu.set_layout(SplitStats + st_off, PE_LIN), smax)
            tl.store(
                tle.gpu.set_layout(SplitStats + st_off + merged, PE_LIN), split_den
            )
            bad_ptr = (
                RowBad
                + (sp_ep * tl.num_programs(2) + lb_ep) * tl.num_programs(1)
                + ht_ep
            )
            tl.store(
                tle.gpu.set_layout(bad_ptr + tl.zeros((64,), tl.int32), PE_LIN),
                tl.full((64,), 1, tl.int32),
                mask=bad_head,
            )
        else:
            tl.store(tle.gpu.set_layout(SplitStats + st_off, PE_LIN), split_max)
            tl.store(
                tle.gpu.set_layout(SplitStats + st_off + merged, PE_LIN), split_den
            )
            if REPAIR_ONLY:
                bad_idx = (sp_ep * tl.num_programs(2) + lb_ep) * tl.num_programs(
                    1
                ) + ht_ep
                tl.store(RowBad + bad_idx, 0)


@libentry()
@triton.jit
def merge_dense_1x_probs_kernel(
    SplitStats,
    GlobalMax,
    GlobalInvDen,
    LSE,
    BatchOrder,
    B_OFFSET,
    B,
    H: tl.constexpr,
    SQ: tl.constexpr,
    SPLITS: tl.constexpr,
    HAS_BATCH_ORDER: tl.constexpr,
):
    merged: tl.constexpr = H * SQ
    rows = B * merged
    r = tl.program_id(0) * 64 + tl.arange(0, 64)
    valid = r < rows
    b = r // merged
    h = r % merged
    out_b = (
        tl.load(BatchOrder + b + B_OFFSET, mask=valid, other=0)
        if HAS_BATCH_ORDER
        else (b + B_OFFSET)
    )
    sp = tl.arange(0, triton.next_power_of_2(SPLITS))
    sp_ok = (sp[None, :] < SPLITS) & valid[:, None]
    base = (b[:, None].to(tl.int64) * SPLITS + sp[None, :]) * 2 * merged + h[:, None]
    mx = tl.load(SplitStats + base, mask=sp_ok, other=-float("inf"))
    dn = tl.load(SplitStats + base + merged, mask=sp_ok, other=0.0)
    gmax = tl.max(mx, axis=1)
    safe = tl.where(gmax == -float("inf"), 0.0, gmax)
    den = tl.sum(dn * tl.exp2(mx - safe[:, None]), axis=1)
    inv_den = 1.0 / tl.where(den > 0.0, den, 1.0)
    lse = tl.where(den > 0.0, gmax * 0.6931471805599453 + tl.log(den), float("inf"))
    tl.store(GlobalMax + r, safe, mask=valid)
    tl.store(GlobalInvDen + r, inv_den, mask=valid)
    tl.store(
        LSE + (out_b.to(tl.int64) * H + h % H) * SQ + h // H,
        lse,
        mask=valid,
    )


@libentry()
@triton.jit
def dense_values_1x_i8_tle_kernel(
    KV,
    Table,
    Lengths,
    BatchOrder,
    ScoresU32,
    PageLogScale,
    SplitStats,
    GlobalMax,
    GlobalInvDen,
    Output,
    LSE,
    Partial,
    B_OFFSET,
    B_CHUNK,
    TABLE_STRIDE: tl.constexpr,
    H: tl.constexpr,
    SQ: tl.constexpr,
    CAP: tl.constexpr,
    SPLITS: tl.constexpr,
    VDIM: tl.constexpr,
    HAS_BATCH_ORDER: tl.constexpr,
    FOLD_SC_SPLITS: tl.constexpr,
    PV_MMA: tl.constexpr,
    K_SHARED: tl.constexpr,
    V_LDS: tl.constexpr,
    P_SHARED: tl.constexpr,
    U32_LOAD_16: tl.constexpr,
    I32_KV: tl.constexpr = True,
    I32_SC: tl.constexpr = True,
):
    """Dense 1x-INT8 double-buffered Values kernel with per-page FP32 scaling."""
    v_tile = tl.program_id(0)
    head_tile = tl.program_id(1)
    job = tl.program_id(2)
    local_b = job // SPLITS
    split = job % SPLITS
    batch = (
        tl.load(BatchOrder + local_b + B_OFFSET)
        if HAS_BATCH_ORDER
        else (local_b + B_OFFSET)
    )
    ws_b = local_b
    merged: tl.constexpr = H * SQ
    WM: tl.constexpr = VDIM // 64
    heads = head_tile * 64 + tl.arange(0, 64)
    tokens = tl.arange(0, 64)
    dims = v_tile * VDIM + tl.arange(0, VDIM)
    tok_quads = tl.arange(0, 16)
    PV_OP_A: tl.constexpr = tle.gpu.metax.DotOperandEncoding(0, PV_MMA)
    PV_OP_B: tl.constexpr = tle.gpu.metax.DotOperandEncoding(1, PV_MMA)
    length = tl.load(Lengths + batch)
    pages = tl.cdiv(length, 64)
    begin = 0 if SPLITS == 1 else (pages * split // SPLITS)
    end = pages if SPLITS == 1 else (pages * (split + 1) // SPLITS)
    max_pages: tl.constexpr = CAP // 64

    inv_den_folded = tl.zeros((64,), tl.float32)
    if FOLD_SC_SPLITS > 0:
        gmax_raw = tl.full((64,), -float("inf"), tl.float32)
        st_base = ws_b.to(tl.int64) * FOLD_SC_SPLITS * 2 * merged + heads
        for s in range(FOLD_SC_SPLITS):
            mx = tl.load(SplitStats + st_base + s * 2 * merged)
            gmax_raw = tl.maximum(gmax_raw, mx)
        gmax = tl.where(gmax_raw == -float("inf"), 0.0, gmax_raw)
        if (SPLITS == 1) or (split == 0 and v_tile == 0):
            den = tl.zeros((64,), tl.float32)
            for s in range(FOLD_SC_SPLITS):
                st = st_base + s * 2 * merged
                mx = tl.load(SplitStats + st)
                dn = tl.load(SplitStats + st + merged)
                den += dn * tl.exp2(mx - gmax)
            inv_den_folded = 1.0 / tl.where(den > 0.0, den, 1.0)
            lse = tl.where(
                den > 0.0, gmax_raw * 0.6931471805599453 + tl.log(den), float("inf")
            )
            if v_tile == 0:
                tl.store(
                    LSE + (batch.to(tl.int64) * H + heads % H) * SQ + heads // H,
                    lse,
                )
            if SPLITS > 1:
                tl.store(
                    GlobalInvDen + ws_b.to(tl.int64) * merged + heads, inv_den_folded
                )
    else:
        gmax = tl.load(
            GlobalMax
            + (
                (ws_b * merged + heads)
                if I32_SC
                else (ws_b.to(tl.int64) * merged + heads)
            )
        )

    v_sm = tle.gpu.alloc((64, VDIM), tl.int8, layout=K_SHARED)
    p_sm0 = tle.gpu.alloc((64, 64), tl.int8, layout=P_SHARED)
    p_sm1 = tle.gpu.alloc((64, 64), tl.int8, layout=P_SHARED)
    acc = tle.gpu.set_layout(tl.zeros((VDIM, 64), tl.float32), PV_MMA)
    c_off_u32 = ((heads[:, None] // 16) * 16 + tok_quads[None, :]) * 16 + (
        heads[:, None] % 16
    )

    ps0 = tl.zeros((64,), tl.float32)
    if begin < end:
        pg0 = tl.load(
            Table
            + (
                (batch * TABLE_STRIDE + begin)
                if I32_SC
                else (batch.to(tl.int64) * TABLE_STRIDE + begin)
            )
        )
        pg0_kv = pg0 if I32_KV else pg0.to(tl.int64)
        val0 = begin * 64 + tokens < length
        row0 = (pg0_kv * 64 + tokens) * 512
        tle.gpu.copy(
            KV + row0[:, None] + dims[None, :],
            v_sm,
            (64, VDIM),
            mask=val0[:, None],
            is_async=True,
        )
        tle.gpu.async_commit_group()
        p0 = _load_dense_p_i8_u32(
            ScoresU32, ws_b, begin, max_pages, merged, c_off_u32, U32_LOAD_16, I32_SC
        )
        p_sm0.store(p0)
        ws_p0 = (
            (ws_b * max_pages + begin)
            if I32_SC
            else (ws_b.to(tl.int64) * max_pages + begin)
        )
        ps0 = tl.exp2(tl.load(PageLogScale + ws_p0 * merged + heads) - gmax)
        tle.gpu.async_wait_group(0)
        tle.gpu.metax.barrier()

    p_idx = begin
    while p_idx < end:
        has1 = p_idx + 1 < end
        nxt1 = tl.where(has1, p_idx + 1, p_idx)
        vt_op = tle.gpu.set_layout(
            tle.gpu.set_layout(v_sm.load(), V_LDS)
            .reshape(64, WM, 16, 4)
            .permute(3, 1, 2, 0)
            .reshape(VDIM, 64),
            PV_OP_A,
        )
        tle.gpu.metax.barrier_shared()
        if has1:
            pg1 = tl.load(
                Table
                + (
                    (batch * TABLE_STRIDE + nxt1)
                    if I32_SC
                    else (batch.to(tl.int64) * TABLE_STRIDE + nxt1)
                )
            )
            pg1_kv = pg1 if I32_KV else pg1.to(tl.int64)
            val1 = nxt1 * 64 + tokens < length
            row1 = (pg1_kv * 64 + tokens) * 512
            tle.gpu.copy(
                KV + row1[:, None] + dims[None, :],
                v_sm,
                (64, VDIM),
                mask=val1[:, None],
                is_async=True,
            )
            tle.gpu.async_commit_group()
        pt0 = tle.gpu.set_layout(tl.trans(p_sm0.load()), PV_OP_B)
        tle.gpu.metax.iglp(0)
        pv0 = tle.gpu.set_layout(
            tl.dot(vt_op, pt0, tl.zeros((VDIM, 64), tl.int32), out_dtype=tl.int32),
            PV_MMA,
        )
        acc += pv0.to(tl.float32) * ps0[None, :]
        if has1:
            p1 = _load_dense_p_i8_u32(
                ScoresU32,
                ws_b,
                nxt1,
                max_pages,
                merged,
                c_off_u32,
                U32_LOAD_16,
                I32_SC,
            )
            p_sm1.store(p1)
            ws_p1 = (
                (ws_b * max_pages + nxt1)
                if I32_SC
                else (ws_b.to(tl.int64) * max_pages + nxt1)
            )
            ps1 = tl.exp2(tl.load(PageLogScale + ws_p1 * merged + heads) - gmax)
            tle.gpu.async_wait_group(0)
            tle.gpu.metax.barrier()
            has2 = p_idx + 2 < end
            nxt2 = tl.where(has2, p_idx + 2, nxt1)
            vt_op2 = tle.gpu.set_layout(
                tle.gpu.set_layout(v_sm.load(), V_LDS)
                .reshape(64, WM, 16, 4)
                .permute(3, 1, 2, 0)
                .reshape(VDIM, 64),
                PV_OP_A,
            )
            tle.gpu.metax.barrier_shared()
            if has2:
                pg2 = tl.load(
                    Table
                    + (
                        (batch * TABLE_STRIDE + nxt2)
                        if I32_SC
                        else (batch.to(tl.int64) * TABLE_STRIDE + nxt2)
                    )
                )
                pg2_kv = pg2 if I32_KV else pg2.to(tl.int64)
                val2 = nxt2 * 64 + tokens < length
                row2 = (pg2_kv * 64 + tokens) * 512
                tle.gpu.copy(
                    KV + row2[:, None] + dims[None, :],
                    v_sm,
                    (64, VDIM),
                    mask=val2[:, None],
                    is_async=True,
                )
                tle.gpu.async_commit_group()
            pt1 = tle.gpu.set_layout(tl.trans(p_sm1.load()), PV_OP_B)
            tle.gpu.metax.iglp(0)
            pv1 = tle.gpu.set_layout(
                tl.dot(vt_op2, pt1, tl.zeros((VDIM, 64), tl.int32), out_dtype=tl.int32),
                PV_MMA,
            )
            acc += pv1.to(tl.float32) * ps1[None, :]
            if has2:
                p2 = _load_dense_p_i8_u32(
                    ScoresU32,
                    ws_b,
                    nxt2,
                    max_pages,
                    merged,
                    c_off_u32,
                    U32_LOAD_16,
                    I32_SC,
                )
                p_sm0.store(p2)
                ws_p2 = (
                    (ws_b * max_pages + nxt2)
                    if I32_SC
                    else (ws_b.to(tl.int64) * max_pages + nxt2)
                )
                ps0 = tl.exp2(tl.load(PageLogScale + ws_p2 * merged + heads) - gmax)
                tle.gpu.async_wait_group(0)
                tle.gpu.metax.barrier()
        p_idx += 2

    if SPLITS == 1:
        inv_den = (
            inv_den_folded
            if FOLD_SC_SPLITS > 0
            else tl.load(
                GlobalInvDen
                + (
                    (ws_b * merged + heads)
                    if I32_SC
                    else (ws_b.to(tl.int64) * merged + heads)
                )
            )
        )
        out_t = (
            (acc * inv_den[None, :])
            .to(Output.dtype.element_ty)
            .reshape(4, WM, 16, 64)
            .permute(1, 2, 0, 3)
            .reshape(VDIM, 64)
        )
        tl.store(
            Output
            + (batch.to(tl.int64) * merged + heads[None, :]) * 512
            + dims[:, None],
            out_t,
        )
    else:
        tl.store(
            Partial
            + ((split.to(tl.int64) * B_CHUNK + ws_b) * merged + heads[None, :]) * 512
            + dims[:, None],
            acc,
        )
