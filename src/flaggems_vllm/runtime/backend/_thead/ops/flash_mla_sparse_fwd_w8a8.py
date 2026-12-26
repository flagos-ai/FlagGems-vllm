# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""FlagTree TLE sparse W8A8 FlashMLA for T-Head PPU.

Zero external C++ device code and zero LLVM IR / extern_libs.
The fast path uses a single-512 FlagTree TLE double-buffered async-copy ring
(`k_buf [2, 64, 512]` + `ks_buf [2, 64]` + `q_sm [BH, 512]` with optional RoPE
buffers, 2 CTAs/SM, 0 spills), outside-loop Tile-0 scalar anchor calibration,
a localized 4-wide elementwise PPU inline-asm softmax + INT8-quantize +
overflow-certification helper (`_ppu_softmax_pq_*_p4`, leaving QK/PV MMA,
async DMAs, swizzles, barriers, and epilogue in pure TLE), and exact FP32
repair (inlined for `BH=32` and fused into merge / check passes for `BH=64`).
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import triton
import triton.language as tl

try:
    import triton.experimental.tle.language as tle
except ImportError:
    tle = None

from flaggems_vllm.runtime.backend._thead.ops._flash_mla_w8a8_common import (
    HEAD_DIM_NOPE,
    HEAD_DIM_ROPE,
    LN_2,
    LOG2_E,
    MIN_PROBABILITY_SCALE,
    PAGE_BLOCK_SIZE,
    is_ppu_tle_supported,
    sum_and_max,
    swizzled_2d,
    swizzled_3d,
)

_SPARSE_TLE_PRIMITIVES = ("gpu.alloc", "gpu.copy", "gpu.local_ptr")
_SPARSE_L1_THRESH = 0.08
_SCRATCH_POOL: dict[tuple[int, int], dict[str, torch.Tensor]] = {}
_MAX_SCRATCH_ENTRIES = 16


def _get_sparse_scratch(
    device: torch.device,
    rows: int,
    splits: int,
    part_dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, ...]:
    """Return stream-scoped reusable scratch (fresh tensors during graph capture)."""
    heads = 64
    need_err = rows * heads if splits == 1 else 1
    need_part = splits * rows * heads if splits > 1 else 1
    if torch.cuda.is_current_stream_capturing():
        return (
            torch.empty((need_err,), dtype=torch.float32, device=device),
            torch.empty((need_part, HEAD_DIM_NOPE), dtype=part_dtype, device=device),
            torch.empty((need_part,), dtype=torch.float32, device=device),
            torch.empty((need_part,), dtype=torch.float32, device=device),
        )

    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    key = (dev_idx, torch.cuda.current_stream(dev_idx).cuda_stream)
    pool = _SCRATCH_POOL.get(key)
    if pool is None:
        if len(_SCRATCH_POOL) >= _MAX_SCRATCH_ENTRIES:
            _SCRATCH_POOL.pop(next(iter(_SCRATCH_POOL)))
        pool = {}
        _SCRATCH_POOL[key] = pool

    if "err" not in pool or pool["err"].numel() < need_err:
        pool["err"] = torch.empty(
            (max(need_err, 65536),), dtype=torch.float32, device=device
        )
    part_key = "part_o_bf16" if part_dtype == torch.bfloat16 else "part_o_f32"
    if part_key not in pool or pool[part_key].shape[0] < need_part:
        cap_p = max(need_part, 4096) if splits > 1 else 1
        pool[part_key] = torch.empty(
            (cap_p, HEAD_DIM_NOPE), dtype=part_dtype, device=device
        )
    if "part_m" not in pool or pool["part_m"].shape[0] < need_part:
        cap_p = max(need_part, 4096) if splits > 1 else 1
        pool["part_m"] = torch.empty((cap_p,), dtype=torch.float32, device=device)
        pool["part_d"] = torch.empty((cap_p,), dtype=torch.float32, device=device)

    return (
        pool["err"][:need_err],
        pool[part_key][:need_part],
        pool["part_m"][:need_part],
        pool["part_d"][:need_part],
    )


@triton.jit
def _ppu_softmax_pq_f32_p4(qk, qs, ks, neg_m, den, kinv):
    """4-wide elementwise PPU softmax + INT8 quantize + overflow certification.

    Fuses logit scaling, ks>0 validity masking (NaN-safe for masked rows),
    exp2, running denominator update, FMA bias-rounding to INT8, and ordered
    <=127.0 overflow poisoning into one tight pack=4 atom, eliminating the 16
    live w/predicate registers that otherwise spill on PPU (+5.3%..+7.6% over
    best pure TLE). Does not touch QK or PV MMA dots.
    """
    return tl.inline_asm_elementwise(
        """{
        .reg .f32 t0,t1,t2,t3, s0,s1,s2,s3, p0,p1,p2,p3, wb0,wb1,wb2,wb3, d0,d1,d2,d3;
        .reg .pred v0,v1,v2,v3, ok0,ok1,ok2,ok3;
        ppu.mul.f32 t0,$8,$12; ppu.mul.f32 t1,$9,$13;
        ppu.mul.f32 t2,$10,$14; ppu.mul.f32 t3,$11,$15;
        ppu.fma.rn.f32 s0,t0,$16,$20; ppu.fma.rn.f32 s1,t1,$17,$21;
        ppu.fma.rn.f32 s2,t2,$18,$22; ppu.fma.rn.f32 s3,t3,$19,$23;
        ppu.setp.gt.f32 v0,$16,0f00000000; ppu.setp.gt.f32 v1,$17,0f00000000;
        ppu.setp.gt.f32 v2,$18,0f00000000; ppu.setp.gt.f32 v3,$19,0f00000000;
        ppu.selp.f32 s0,s0,0fFF800000,v0; ppu.selp.f32 s1,s1,0fFF800000,v1;
        ppu.selp.f32 s2,s2,0fFF800000,v2; ppu.selp.f32 s3,s3,0fFF800000,v3;
        ppu.ex2.approx.ftz.f32 p0,s0; ppu.ex2.approx.ftz.f32 p1,s1;
        ppu.ex2.approx.ftz.f32 p2,s2; ppu.ex2.approx.ftz.f32 p3,s3;
        ppu.add.f32 d0,$24,p0; ppu.add.f32 d1,$25,p1;
        ppu.add.f32 d2,$26,p2; ppu.add.f32 d3,$27,p3;
        ppu.fma.rn.f32 wb0,p0,$28,0f4B400000; ppu.fma.rn.f32 wb1,p1,$29,0f4B400000;
        ppu.fma.rn.f32 wb2,p2,$30,0f4B400000; ppu.fma.rn.f32 wb3,p3,$31,0f4B400000;
        ppu.setp.le.f32 ok0,wb0,0f4B40007F; ppu.setp.le.f32 ok1,wb1,0f4B40007F;
        ppu.setp.le.f32 ok2,wb2,0f4B40007F; ppu.setp.le.f32 ok3,wb3,0f4B40007F;
        ppu.selp.f32 $0,d0,0f7FC00000,ok0; ppu.selp.f32 $1,d1,0f7FC00000,ok1;
        ppu.selp.f32 $2,d2,0f7FC00000,ok2; ppu.selp.f32 $3,d3,0f7FC00000,ok3;
        ppu.mov.b32 $4,wb0; ppu.mov.b32 $5,wb1;
        ppu.mov.b32 $6,wb2; ppu.mov.b32 $7,wb3;
        }""",
        "=f,=f,=f,=f,=r,=r,=r,=r,f,f,f,f,f,f,f,f,f,f,f,f,f,f,f,f,f,f,f,f,f,f,f,f",
        [qk, qs, ks, neg_m, den, kinv],
        dtype=(tl.float32, tl.int32),
        is_pure=True,
        pack=4,
    )


@triton.jit
def _ppu_softmax_pq_i32_p4(qk_i32, qs, ks, neg_m, den, kinv):
    """NoPE variant of _ppu_softmax_pq_f32_p4 fusing INT32->FP32 QK conversion."""
    return tl.inline_asm_elementwise(
        """{
        .reg .f32 q0,q1,q2,q3, t0,t1,t2,t3, s0,s1,s2,s3, p0,p1,p2,p3, wb0,wb1,wb2,wb3, d0,d1,d2,d3;
        .reg .pred v0,v1,v2,v3, ok0,ok1,ok2,ok3;
        ppu.cvt.rn.f32.s32 q0,$8; ppu.cvt.rn.f32.s32 q1,$9;
        ppu.cvt.rn.f32.s32 q2,$10; ppu.cvt.rn.f32.s32 q3,$11;
        ppu.mul.f32 t0,q0,$12; ppu.mul.f32 t1,q1,$13;
        ppu.mul.f32 t2,q2,$14; ppu.mul.f32 t3,q3,$15;
        ppu.fma.rn.f32 s0,t0,$16,$20; ppu.fma.rn.f32 s1,t1,$17,$21;
        ppu.fma.rn.f32 s2,t2,$18,$22; ppu.fma.rn.f32 s3,t3,$19,$23;
        ppu.setp.gt.f32 v0,$16,0f00000000; ppu.setp.gt.f32 v1,$17,0f00000000;
        ppu.setp.gt.f32 v2,$18,0f00000000; ppu.setp.gt.f32 v3,$19,0f00000000;
        ppu.selp.f32 s0,s0,0fFF800000,v0; ppu.selp.f32 s1,s1,0fFF800000,v1;
        ppu.selp.f32 s2,s2,0fFF800000,v2; ppu.selp.f32 s3,s3,0fFF800000,v3;
        ppu.ex2.approx.ftz.f32 p0,s0; ppu.ex2.approx.ftz.f32 p1,s1;
        ppu.ex2.approx.ftz.f32 p2,s2; ppu.ex2.approx.ftz.f32 p3,s3;
        ppu.add.f32 d0,$24,p0; ppu.add.f32 d1,$25,p1;
        ppu.add.f32 d2,$26,p2; ppu.add.f32 d3,$27,p3;
        ppu.fma.rn.f32 wb0,p0,$28,0f4B400000; ppu.fma.rn.f32 wb1,p1,$29,0f4B400000;
        ppu.fma.rn.f32 wb2,p2,$30,0f4B400000; ppu.fma.rn.f32 wb3,p3,$31,0f4B400000;
        ppu.setp.le.f32 ok0,wb0,0f4B40007F; ppu.setp.le.f32 ok1,wb1,0f4B40007F;
        ppu.setp.le.f32 ok2,wb2,0f4B40007F; ppu.setp.le.f32 ok3,wb3,0f4B40007F;
        ppu.selp.f32 $0,d0,0f7FC00000,ok0; ppu.selp.f32 $1,d1,0f7FC00000,ok1;
        ppu.selp.f32 $2,d2,0f7FC00000,ok2; ppu.selp.f32 $3,d3,0f7FC00000,ok3;
        ppu.mov.b32 $4,wb0; ppu.mov.b32 $5,wb1;
        ppu.mov.b32 $6,wb2; ppu.mov.b32 $7,wb3;
        }""",
        "=f,=f,=f,=f,=r,=r,=r,=r,r,r,r,r,f,f,f,f,f,f,f,f,f,f,f,f,f,f,f,f,f,f,f,f",
        [qk_i32, qs, ks, neg_m, den, kinv],
        dtype=(tl.float32, tl.int32),
        is_pure=True,
        pack=4,
    )


@triton.jit
def _exact_fp32_head_repair(
    Q,
    QR,
    KV,
    KR,
    QS,
    KS,
    Ids,
    Out,
    LSE,
    row,
    h,
    tokens,
    scale_log2,
    K: tl.constexpr,
    LARGE_CACHE: tl.constexpr,
    HAS_ROPE: tl.constexpr,
    OUT_DTYPE: tl.constexpr,
):
    """Exact 1-head FP32 online-softmax recomputation for any uncertified head."""
    d512 = tl.arange(0, 512)
    d64 = tl.arange(0, 64)
    qrow = row.to(tl.int64) * 64 + h
    q_v = tl.load(Q + qrow * 512 + d512).to(tl.float32)
    if HAS_ROPE:
        qr_v = tl.load(QR + qrow * 64 + d64).to(tl.float32)
    qs = tl.load(QS + qrow) * scale_log2
    ids_base = Ids + row.to(tl.int64) * K

    m_i = -float("inf")
    l_i = 0.0
    acc = tl.zeros([512], dtype=tl.float32)
    for i in range(0, K):
        idx = tl.load(ids_base + i)
        if idx >= 0 and idx < tokens:
            idx_u = idx.to(tl.int64) if LARGE_CACHE else idx
            k_t = tl.load(KV + idx_u * 512 + d512).to(tl.float32)
            ks_t = tl.load(KS + idx_u)
            dot = tl.sum(q_v * k_t, axis=0)
            if HAS_ROPE:
                kr_t = tl.load(KR + idx_u * 64 + d64).to(tl.float32)
                dot += tl.sum(qr_v * kr_t, axis=0)
            s = dot * qs * ks_t
            m_new = tl.maximum(m_i, s)
            alpha = tl.exp2(m_i - m_new)
            w = tl.exp2(s - m_new)
            l_i = l_i * alpha + w
            acc = acc * alpha + (w * ks_t) * k_t
            m_i = m_new

    inv = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    tl.store(Out + qrow * 512 + d512, (acc * inv).to(OUT_DTYPE))
    tl.store(
        LSE + qrow,
        tl.where(l_i > 0.0, (m_i + tl.log2(l_i)) * LN_2, float("inf")),
    )


@triton.jit(do_not_specialize=["tokens"])
def _sparse_tle_single512(
    Q,
    QR,
    KV,
    KR,
    QS,
    KS,
    Ids,
    Out,
    LSE,
    ErrBuf,
    PartAcc,
    PartM,
    PartDen,
    tokens,
    scale_log2,
    ROWS: tl.constexpr,
    K: tl.constexpr,
    LARGE_CACHE: tl.constexpr,
    HAS_ROPE: tl.constexpr,
    OUT_DTYPE: tl.constexpr,
    SPLITS: tl.constexpr,
    L1_THRESH: tl.constexpr,
    N_FULL: tl.constexpr = 0,
    BH: tl.constexpr = 64,
    PART_BF16: tl.constexpr = False,
):
    """Zero-spill FlagTree TLE single-512 sparse W8A8 decode kernel."""
    USE_TAIL_SPLIT: tl.constexpr = N_FULL > 0
    USE_HEAD_SPLIT: tl.constexpr = BH < 64
    if USE_TAIL_SPLIT:
        cid = tl.program_id(0)
        is_split = cid >= N_FULL
        if is_split:
            t_idx = cid - N_FULL
            row = N_FULL + t_idx // SPLITS
            sp = t_idx % SPLITS
        else:
            row = cid
            sp = 0
        hg = 0
    elif USE_HEAD_SPLIT:
        row = tl.program_id(0)
        hg = tl.program_id(1)
        sp = 0
        is_split = False
    else:
        row = tl.program_id(0)
        sp = tl.program_id(1)
        hg = 0
        is_split = SPLITS > 1
    h = hg * BH + tl.arange(0, BH)
    d512 = tl.arange(0, 512)
    d64 = tl.arange(0, 64)
    cols = tl.arange(0, 64)

    qrow = row.to(tl.int64) * 64 + h
    qs = tl.load(QS + qrow) * scale_log2

    PHASE: tl.constexpr = 32 if HAS_ROPE else 16
    q_sm = tle.gpu.alloc(
        [BH, 512], dtype=tl.int8, scope=tle.gpu.smem, layout=swizzled_2d(16, PHASE)
    )
    tle.gpu.copy(
        Q + qrow[:, None] * 512 + d512[None, :], q_sm, [BH, 512], is_async=True
    )
    if HAS_ROPE:
        qr_sm = tle.gpu.alloc(
            [BH, 64], dtype=OUT_DTYPE, scope=tle.gpu.smem, layout=swizzled_2d(8, 8)
        )
        tle.gpu.copy(
            QR + qrow[:, None] * 64 + d64[None, :], qr_sm, [BH, 64], is_async=True
        )
    tle.gpu.async_commit_group()

    k_buf = tle.gpu.alloc(
        [2, 64, 512], dtype=tl.int8, scope=tle.gpu.smem, layout=swizzled_3d(16, PHASE)
    )
    if HAS_ROPE:
        kr_buf = tle.gpu.alloc(
            [2, 64, 64], dtype=OUT_DTYPE, scope=tle.gpu.smem, layout=swizzled_3d(8, 8)
        )
    ks_buf = tle.gpu.alloc([2, 64], dtype=tl.float32, scope=tle.gpu.smem)

    NTILES_ALL: tl.constexpr = (K + 63) // 64
    K_ALIGNED: tl.constexpr = (K % 64) == 0
    if USE_TAIL_SPLIT:
        if is_split:
            lo = (NTILES_ALL * sp) // SPLITS
            hi = (NTILES_ALL * (sp + 1)) // SPLITS
            n_tiles = hi - lo
        else:
            lo = 0
            hi = NTILES_ALL
            n_tiles = NTILES_ALL
    elif SPLITS == 1:
        lo = 0
        hi = NTILES_ALL
        n_tiles = NTILES_ALL
    else:
        lo = (NTILES_ALL * sp) // SPLITS
        hi = (NTILES_ALL * (sp + 1)) // SPLITS
        n_tiles = hi - lo
    ids_base = Ids + row.to(tl.int64) * K
    tok_u32 = tokens.to(tl.uint32)

    if (not USE_TAIL_SPLIT) and (SPLITS > 1):
        if n_tiles <= 0:
            p_off = (sp * ROWS + row).to(tl.int64) * 64 + h
            zero_val = tl.zeros(
                [BH, 512], dtype=tl.bfloat16 if PART_BF16 else tl.float32
            )
            tl.store(PartAcc + p_off[:, None] * 512 + d512[None, :], zero_val)
            tl.store(PartM + p_off, -float("inf"))
            tl.store(PartDen + p_off, 0.0)
            return

    # Tile 0 outside loop: scalar calibration avoids in-loop branching (+13%).
    c0 = lo * 64 + cols
    id0 = (
        tl.load(ids_base + c0)
        if K_ALIGNED
        else tl.load(ids_base + c0, mask=c0 < K, other=-1)
    )
    v0 = id0.to(tl.uint32) < tok_u32
    idx0 = tl.where(v0, id0, 0)
    if LARGE_CACHE:
        idx0 = idx0.to(tl.int64)
    ks_c = tl.load(KS + idx0, mask=v0, other=0.0)
    tle.gpu.copy(
        KV + idx0[:, None] * 512 + d512[None, :],
        k_buf.slot(0),
        [64, 512],
        is_async=True,
    )
    if HAS_ROPE:
        # Unmasked async DMA is NaN-safe: column j of qk depends only on token j
        # and tl.where(v0[None, :], ..., -inf) discards invalid columns.
        tle.gpu.copy(
            KR + idx0[:, None] * 64 + d64[None, :],
            kr_buf.slot(0),
            [64, 64],
            is_async=True,
        )
    tle.gpu.async_commit_group()
    tle.gpu.async_wait_group(0)

    k0 = tl.load(tle.gpu.local_ptr(k_buf.slot(0)))
    qk0 = tl.dot(tl.load(tle.gpu.local_ptr(q_sm)), tl.trans(k0), out_dtype=tl.int32).to(
        tl.float32
    )
    if HAS_ROPE:
        kr0 = tl.load(tle.gpu.local_ptr(kr_buf.slot(0)))
        qk0 = tl.dot(
            tl.load(tle.gpu.local_ptr(qr_sm)), tl.trans(kr0), qk0, out_dtype=tl.float32
        )
    s0 = tl.where(v0[None, :], qk0 * qs[:, None] * ks_c[None, :], -float("inf"))
    m0 = tl.max(s0)
    ks0_max = tl.max(ks_c, axis=0)
    has_valid0 = ks0_max > 0.0
    m_shift = tl.where(m0 > -1e29, m0 + 1.5, 0.0)
    inv_ps = tl.where(has_valid0, 126.0 / (ks0_max * 1.5), 1.0)

    p0 = tl.exp2(s0 - m_shift)
    w0 = p0 * (ks_c * inv_ps)[None, :]
    den_2d = tl.where(w0 <= 127.0, p0, float("nan"))
    pq0 = ((w0 + 12582912.0).to(tl.int32, bitcast=True)).to(tl.int8)
    acc = tl.dot(pq0, k0, out_dtype=tl.int32)

    if n_tiles > 1:
        c1 = (lo + 1) * 64 + cols
        id1 = (
            tl.load(ids_base + c1)
            if K_ALIGNED
            else tl.load(ids_base + c1, mask=c1 < K, other=-1)
        )
        v1 = id1.to(tl.uint32) < tok_u32
        idx1 = tl.where(v1, id1, 0)
        if LARGE_CACHE:
            idx1 = idx1.to(tl.int64)
        tle.gpu.copy(KS + idx1, ks_buf.slot(1), [64], mask=v1, other=0.0, is_async=True)
        tle.gpu.copy(
            KV + idx1[:, None] * 512 + d512[None, :],
            k_buf.slot(1),
            [64, 512],
            is_async=True,
        )
        if HAS_ROPE:
            tle.gpu.copy(
                KR + idx1[:, None] * 64 + d64[None, :],
                kr_buf.slot(1),
                [64, 64],
                is_async=True,
            )
        tle.gpu.async_commit_group()

        qs_2d = tl.broadcast_to(qs[:, None], [BH, 64])
        nm_2d = tl.full([BH, 64], -m_shift, tl.float32)

        for step in range(1, n_tiles):
            cur = step % 2
            nxt = (step + 1) % 2
            if step + 1 < n_tiles:
                cn = (lo + step + 1) * 64 + cols
                idn = (
                    tl.load(ids_base + cn)
                    if K_ALIGNED
                    else tl.load(ids_base + cn, mask=cn < K, other=-1)
                )
                v_n = idn.to(tl.uint32) < tok_u32
                idxn = tl.where(v_n, idn, 0)
                if LARGE_CACHE:
                    idxn = idxn.to(tl.int64)
                tle.gpu.copy(
                    KS + idxn,
                    ks_buf.slot(nxt),
                    [64],
                    mask=v_n,
                    other=0.0,
                    is_async=True,
                )
                tle.gpu.copy(
                    KV + idxn[:, None] * 512 + d512[None, :],
                    k_buf.slot(nxt),
                    [64, 512],
                    is_async=True,
                )
                if HAS_ROPE:
                    tle.gpu.copy(
                        KR + idxn[:, None] * 64 + d64[None, :],
                        kr_buf.slot(nxt),
                        [64, 64],
                        is_async=True,
                    )
                tle.gpu.async_commit_group()
                tle.gpu.async_wait_group(1)
            else:
                tle.gpu.async_wait_group(0)

            k = tl.load(tle.gpu.local_ptr(k_buf.slot(cur)))
            qk_i = tl.dot(
                tl.load(tle.gpu.local_ptr(q_sm)), tl.trans(k), out_dtype=tl.int32
            )
            ks_l = tl.load(tle.gpu.local_ptr(ks_buf.slot(cur)))
            ks_2d = tl.broadcast_to(ks_l[None, :], [BH, 64])
            kinv_2d = tl.broadcast_to((ks_l * inv_ps)[None, :], [BH, 64])
            if HAS_ROPE:
                kr = tl.load(tle.gpu.local_ptr(kr_buf.slot(cur)))
                qk = tl.dot(
                    tl.load(tle.gpu.local_ptr(qr_sm)),
                    tl.trans(kr),
                    qk_i.to(tl.float32),
                    out_dtype=tl.float32,
                )
                den_2d, pq_i = _ppu_softmax_pq_f32_p4(
                    qk, qs_2d, ks_2d, nm_2d, den_2d, kinv_2d
                )
            else:
                den_2d, pq_i = _ppu_softmax_pq_i32_p4(
                    qk_i, qs_2d, ks_2d, nm_2d, den_2d, kinv_2d
                )
            acc = tl.dot(pq_i.to(tl.int8), k, acc, out_dtype=tl.int32)

    den = tl.sum(den_2d, axis=1)
    k_span = tl.minimum(hi * 64, K) - lo * 64
    inv = tl.where(den > 0.0, (1.0 / inv_ps) / den, 0.0)
    l1_bound = (63.5 * k_span.to(tl.float32)) * inv
    # Truly empty partitions have no valid Tile-0 token and den == 0; if Tile 0
    # had valid tokens yet den underflowed to 0 (huge inter-head logit spread),
    # mark uncertified so exact FP32 repair runs.
    is_ok = ((~has_valid0) & (den == 0.0)) | (
        (den > 0.0) & has_valid0 & (l1_bound <= L1_THRESH)
    )

    if USE_TAIL_SPLIT:
        p_off = (sp * (ROWS - N_FULL) + (row - N_FULL)).to(tl.int64) * 64 + h
        if PART_BF16:
            # Single unified BF16 store for both full and split CTAs keeps V32
            # shared memory <= 128 KB (2 CTAs/SM).
            dst_base = tl.where(is_split, PartAcc, Out)
            dst_row = tl.where(is_split, p_off, qrow)
            tl.store(
                dst_base + dst_row[:, None] * 512 + d512[None, :],
                (acc.to(tl.float32) * inv[:, None]).to(OUT_DTYPE),
            )
            if not is_split:
                tl.store(
                    LSE + qrow,
                    tl.where(den > 0.0, (m_shift + tl.log2(den)) * LN_2, float("inf")),
                )
                tl.store(ErrBuf + qrow, tl.where(is_ok, 0.0, float("inf")))
            else:
                tl.store(PartM + p_off, tl.where(den > 0.0, m_shift, -float("inf")))
                tl.store(PartDen + p_off, tl.where(is_ok, den, float("nan")))
        else:
            if not is_split:
                tl.store(
                    Out + qrow[:, None] * 512 + d512[None, :],
                    (acc.to(tl.float32) * inv[:, None]).to(OUT_DTYPE),
                )
                tl.store(
                    LSE + qrow,
                    tl.where(den > 0.0, (m_shift + tl.log2(den)) * LN_2, float("inf")),
                )
                tl.store(ErrBuf + qrow, tl.where(is_ok, 0.0, float("inf")))
            else:
                tl.store(
                    PartAcc + p_off[:, None] * 512 + d512[None, :],
                    acc.to(tl.float32) * (1.0 / inv_ps),
                )
                tl.store(PartM + p_off, tl.where(den > 0.0, m_shift, -float("inf")))
                tl.store(PartDen + p_off, tl.where(is_ok, den, float("nan")))
    elif USE_HEAD_SPLIT:
        tl.store(
            Out + qrow[:, None] * 512 + d512[None, :],
            (acc.to(tl.float32) * inv[:, None]).to(OUT_DTYPE),
        )
        tl.store(
            LSE + qrow,
            tl.where(den > 0.0, (m_shift + tl.log2(den)) * LN_2, float("inf")),
        )
        bad_mask = tl.sum(
            tl.where(~is_ok, (1 << tl.arange(0, BH).to(tl.int32)), 0), axis=0
        )
        if bad_mask != 0:
            for hi_idx in range(BH):
                if ((bad_mask >> hi_idx) & 1) != 0:
                    _exact_fp32_head_repair(
                        Q,
                        QR,
                        KV,
                        KR,
                        QS,
                        KS,
                        Ids,
                        Out,
                        LSE,
                        row,
                        hg * BH + hi_idx,
                        tokens,
                        scale_log2,
                        K,
                        LARGE_CACHE,
                        HAS_ROPE,
                        OUT_DTYPE,
                    )
    elif SPLITS == 1:
        tl.store(
            Out + qrow[:, None] * 512 + d512[None, :],
            (acc.to(tl.float32) * inv[:, None]).to(OUT_DTYPE),
        )
        tl.store(
            LSE + qrow,
            tl.where(den > 0.0, (m_shift + tl.log2(den)) * LN_2, float("inf")),
        )
        tl.store(ErrBuf + qrow, tl.where(is_ok, 0.0, float("inf")))
    else:
        p_off = (sp * ROWS + row).to(tl.int64) * 64 + h
        if PART_BF16:
            tl.store(
                PartAcc + p_off[:, None] * 512 + d512[None, :],
                (acc.to(tl.float32) * inv[:, None]).to(tl.bfloat16),
            )
        else:
            tl.store(
                PartAcc + p_off[:, None] * 512 + d512[None, :],
                acc.to(tl.float32) * (1.0 / inv_ps),
            )
        tl.store(PartM + p_off, tl.where(den > 0.0, m_shift, -float("inf")))
        tl.store(PartDen + p_off, tl.where(is_ok, den, float("nan")))


@triton.jit(do_not_specialize=["tokens"])
def _merge_and_repair_sparse_tle(
    PartAcc,
    PartM,
    PartDen,
    Q,
    QR,
    KV,
    KR,
    QS,
    KS,
    Ids,
    Out,
    LSE,
    tokens,
    scale_log2,
    ROWS: tl.constexpr,
    K: tl.constexpr,
    LARGE_CACHE: tl.constexpr,
    HAS_ROPE: tl.constexpr,
    SPLITS: tl.constexpr,
    SPLITS_POW2: tl.constexpr,
    OUT_DTYPE: tl.constexpr,
    ROW_OFFSET: tl.constexpr = 0,
    PART_BF16: tl.constexpr = False,
):
    """Merge Split-K partitions and inline exact FP32 repair for any bad head."""
    local_row = tl.program_id(0)
    row = ROW_OFFSET + local_row
    h = tl.program_id(1)
    s_idx = tl.arange(0, SPLITS_POW2)
    s_mask = s_idx < SPLITS
    offs = (s_idx * ROWS + local_row).to(tl.int64) * 64 + h
    ms = tl.load(PartM + offs, mask=s_mask, other=-float("inf"))
    ds = tl.load(PartDen + offs, mask=s_mask, other=0.0)
    any_nan = tl.sum((s_mask & (ds != ds)).to(tl.int32), axis=0) > 0
    m_max = tl.max(ms, axis=0)
    m_safe = tl.where(m_max > -1e29, m_max, 0.0)
    w = tl.where(s_mask & (ms > -1e29), tl.exp2(ms - m_safe), 0.0)
    den = tl.sum(w * ds, axis=0)

    if any_nan or (den != den):
        _exact_fp32_head_repair(
            Q,
            QR,
            KV,
            KR,
            QS,
            KS,
            Ids,
            Out,
            LSE,
            row,
            h,
            tokens,
            scale_log2,
            K,
            LARGE_CACHE,
            HAS_ROPE,
            OUT_DTYPE,
        )
        return

    d512 = tl.arange(0, 512)
    acc = tl.zeros([512], dtype=tl.float32)
    for sp in range(SPLITS):
        off_sp = (sp * ROWS + local_row).to(tl.int64) * 64 + h
        m_sp = tl.load(PartM + off_sp)
        if m_sp > -1e29:
            w_sp = tl.exp2(m_sp - m_safe)
            if PART_BF16:
                w_sp = w_sp * tl.load(PartDen + off_sp)
            acc += w_sp * tl.load(PartAcc + off_sp * 512 + d512).to(tl.float32)
    inv = tl.where(den > 0.0, 1.0 / den, 0.0)
    qrow = row.to(tl.int64) * 64 + h
    tl.store(Out + qrow * 512 + d512, (acc * inv).to(OUT_DTYPE))
    tl.store(
        LSE + qrow,
        tl.where(den > 0.0, (m_safe + tl.log2(den)) * LN_2, float("inf")),
    )


@triton.jit(do_not_specialize=["tokens"])
def _check_and_repair_sparse_tle(
    Q,
    QR,
    KV,
    KR,
    QS,
    KS,
    Ids,
    Out,
    LSE,
    ErrBuf,
    tokens,
    scale_log2,
    K: tl.constexpr,
    LARGE_CACHE: tl.constexpr,
    HAS_ROPE: tl.constexpr,
    OUT_DTYPE: tl.constexpr,
    L1_THRESH: tl.constexpr,
):
    """Single-launch zero-overhead check (returns in 1 L2 load when all 64 heads pass)."""
    row = tl.program_id(0)
    h64 = tl.arange(0, 64)
    err = tl.load(ErrBuf + row.to(tl.int64) * 64 + h64)
    if tl.sum((~(err <= L1_THRESH)).to(tl.int32), axis=0) == 0:
        return
    for h in range(64):
        eh = tl.load(ErrBuf + row.to(tl.int64) * 64 + h)
        if not (eh <= L1_THRESH):
            _exact_fp32_head_repair(
                Q,
                QR,
                KV,
                KR,
                QS,
                KS,
                Ids,
                Out,
                LSE,
                row,
                h,
                tokens,
                scale_log2,
                K,
                LARGE_CACHE,
                HAS_ROPE,
                OUT_DTYPE,
            )


@triton.jit(do_not_specialize=["tokens"])
def _sparse_decode(
    Q,
    QR,
    KV,
    KR,
    QS,
    KS,
    Indices,
    Lengths,
    Sink,
    Out,
    LSE,
    tokens,
    H: tl.constexpr,
    SQ: tl.constexpr,
    K: tl.constexpr,
    LARGE_CACHE: tl.constexpr,
    R: tl.constexpr,
    SCALE: tl.constexpr,
    HAS_LENGTH: tl.constexpr,
    HAS_SINK: tl.constexpr,
    BH: tl.constexpr,
    BN: tl.constexpr,
):
    """General pure-Triton sparse W8A8 decode fallback (arbitrary H, Q, sink, topk_length)."""
    row = tl.program_id(1)
    head_block = tl.program_id(0)
    heads = head_block * BH + tl.arange(0, BH)
    qrow = row.to(tl.int64) * H + heads
    dims = tl.arange(0, 512)
    q = tl.load(Q + qrow[:, None] * 512 + dims[None, :], heads[:, None] < H, 0)
    qs = tl.load(QS + qrow, heads < H, 0)
    if R:
        rd = tl.arange(0, R)
        qr = tl.load(QR + qrow[:, None] * R + rd[None, :], heads[:, None] < H, 0)
    length = tl.minimum(K, tl.load(Lengths + row // SQ)) if HAS_LENGTH else K
    maximum = tl.full((BH,), -float("inf"), tl.float32)
    denom = tl.full((BH,), 0.0, tl.float32)
    acc = tl.full((BH, 512), 0.0, tl.float32)
    for start in range(0, length, BN):
        col = start + tl.arange(0, BN)
        ids = tl.load(Indices + row.to(tl.int64) * K + col, col < length, -1)
        valid = (ids >= 0) & (ids < tokens)
        ids = tl.where(valid, ids, 0)
        if LARGE_CACHE:
            ids = ids.to(tl.int64)
        kv = tl.load(
            KV + ids[:, None] * 512 + dims[None, :],
            valid[:, None],
            0,
            cache_modifier=".cg",
        )
        logits = tl.dot(q, tl.trans(kv)).to(tl.float32)
        if R:
            kr = tl.load(KR + ids[:, None] * R + rd[None, :], valid[:, None], 0)
            logits += tl.dot(qr, tl.trans(kr))
        ks = tl.load(KS + ids, valid, 0)
        logits = tl.trans(logits) * qs[None, :] * ks[:, None] * (SCALE * LOG2_E)
        logits = tl.where(valid[:, None], logits, -float("inf"))
        next_max = tl.maximum(maximum, tl.max(logits, 0))
        safe_max = tl.where(next_max == -float("inf"), 0.0, next_max)
        correction = tl.exp2(maximum - safe_max)
        p = tl.exp2(logits - safe_max[None, :])
        weights = p * ks[:, None]
        psum, pmax = tl.reduce((p, weights), 0, sum_and_max)
        denom = denom * correction + psum
        unit = tl.maximum(pmax * (1.0 / 127.0), MIN_PROBABILITY_SCALE)
        norm = weights * (1.0 / unit)[None, :]
        encoded = tl.floor(norm * 256.0 + 0.5).to(tl.int32)
        lo = encoded.to(tl.int8)
        hi = ((encoded + 128) >> 8).to(tl.int8)
        hi_sum = tl.dot(tl.trans(hi), kv)
        pv = tl.dot(tl.trans(lo), kv, hi_sum * 256).to(tl.float32)
        unit *= 1.0 / 256.0
        acc = acc * correction[:, None] + pv * unit[:, None]
        maximum = next_max
    logsum = tl.where(denom > 0, maximum * LN_2 + tl.log(denom), float("inf"))
    inverse = 1.0 / tl.where(denom > 0, denom, 1.0)
    if HAS_SINK:
        sink = tl.load(Sink + heads, heads < H, 0.0)
        inverse *= tl.where(denom > 0, 1.0 / (1.0 + tl.exp(sink - logsum)), 0.0)
    tl.store(
        Out + qrow[:, None] * 512 + dims[None, :],
        acc * inverse[:, None],
        heads[:, None] < H,
    )
    tl.store(LSE + (row // SQ * H + heads) * SQ + row % SQ, logsum, heads < H)


def _select_tle_splits(batch: int, topk: int) -> int:
    """Choose Split-K factor to fill the 40 concurrent CTA slots on small SQ."""
    n_tiles = triton.cdiv(topk, 64)
    if n_tiles < 2:
        return 1
    if batch <= 4:
        return min(n_tiles, 10)
    if batch <= 8:
        return min(max(n_tiles // 2, 1), 5)
    if batch <= 16:
        return 5 if n_tiles >= 16 else 2
    return 1


def _select_tle_tail_split(batch: int, topk: int, splits: int) -> tuple[int, int]:
    """Return (n_full, k_tail) when wave-tail splitting avoids an underfilled last wave."""
    if splits != 1 or batch <= 40 or batch > 512:
        return 0, 1
    n_tiles = triton.cdiv(topk, 64)
    rem = batch % 40
    if rem == 0 or rem > 24 or n_tiles < 16:
        return 0, 1
    k_tail = 3 if rem > 16 else 5
    return batch - rem, k_tail


def _run_sparse_tle_fast(
    q_nope: torch.Tensor,
    q_rope: torch.Tensor,
    k_cache_lora: torch.Tensor,
    k_cache_rope: torch.Tensor,
    q_scale: torch.Tensor,
    k_scale: torch.Tensor,
    indices: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    tokens: int,
    scale: float,
    large_cache: bool,
) -> None:
    batch = q_nope.shape[0]
    topk = indices.shape[-1]
    has_rope = q_rope.shape[-1] == HEAD_DIM_ROPE
    out_tl_dtype = tl.bfloat16 if q_rope.dtype == torch.bfloat16 else tl.float16
    part_bf16 = q_rope.dtype == torch.bfloat16
    part_torch_dtype = torch.bfloat16 if part_bf16 else torch.float32
    scale_log2 = float(scale * LOG2_E.value)
    kr_arg = k_cache_rope if has_rope else q_nope
    qr_arg = q_rope if has_rope else q_nope
    tokens_i32 = min(tokens, 0x7FFFFFFF)

    # For medium-small SQ (9..20) and L2-resident topk (<=1024), splitting along
    # the 64 heads (BH=32, 2 CTAs/row) with inline exact FP32 repair eliminates
    # both the Split-K merge and the check-and-repair kernel launch.
    if (not has_rope) and 8 < batch <= 20 and topk <= 1024:
        err_buf, part_o, part_m, part_d = _get_sparse_scratch(
            q_nope.device, batch, 1, part_torch_dtype
        )
        _sparse_tle_single512[(batch, 2)](
            q_nope,
            qr_arg,
            k_cache_lora,
            kr_arg,
            q_scale,
            k_scale,
            indices,
            out,
            lse,
            err_buf,
            part_o,
            part_m,
            part_d,
            tokens_i32,
            scale_log2,
            batch,
            topk,
            large_cache,
            False,
            out_tl_dtype,
            1,
            _SPARSE_L1_THRESH,
            0,
            32,
            False,
            num_warps=8,
            num_stages=1,
        )
        return

    splits = _select_tle_splits(batch, topk)
    n_full, k_tail = _select_tle_tail_split(batch, topk, splits)

    if n_full > 0:
        rem = batch - n_full
        err_buf, _, _, _ = _get_sparse_scratch(
            q_nope.device, n_full, 1, part_torch_dtype
        )
        _, part_o, part_m, part_d = _get_sparse_scratch(
            q_nope.device, rem, k_tail, part_torch_dtype
        )
        _sparse_tle_single512[(n_full + rem * k_tail,)](
            q_nope,
            qr_arg,
            k_cache_lora,
            kr_arg,
            q_scale,
            k_scale,
            indices,
            out,
            lse,
            err_buf,
            part_o,
            part_m,
            part_d,
            tokens_i32,
            scale_log2,
            batch,
            topk,
            large_cache,
            has_rope,
            out_tl_dtype,
            k_tail,
            _SPARSE_L1_THRESH,
            n_full,
            64,
            part_bf16,
            num_warps=8,
            num_stages=1,
        )
        _merge_and_repair_sparse_tle[(rem, 64)](
            part_o,
            part_m,
            part_d,
            q_nope,
            qr_arg,
            k_cache_lora,
            kr_arg,
            q_scale,
            k_scale,
            indices,
            out,
            lse,
            tokens_i32,
            scale_log2,
            rem,
            topk,
            large_cache,
            has_rope,
            k_tail,
            triton.next_power_of_2(k_tail),
            out_tl_dtype,
            n_full,
            part_bf16,
            num_warps=4,
        )
        _check_and_repair_sparse_tle[(n_full,)](
            q_nope,
            qr_arg,
            k_cache_lora,
            kr_arg,
            q_scale,
            k_scale,
            indices,
            out,
            lse,
            err_buf,
            tokens_i32,
            scale_log2,
            topk,
            large_cache,
            has_rope,
            out_tl_dtype,
            _SPARSE_L1_THRESH,
            num_warps=1,
        )
        return

    err_buf, part_o, part_m, part_d = _get_sparse_scratch(
        q_nope.device, batch, splits, part_torch_dtype
    )
    _sparse_tle_single512[(batch, splits)](
        q_nope,
        qr_arg,
        k_cache_lora,
        kr_arg,
        q_scale,
        k_scale,
        indices,
        out,
        lse,
        err_buf,
        part_o,
        part_m,
        part_d,
        tokens_i32,
        scale_log2,
        batch,
        topk,
        large_cache,
        has_rope,
        out_tl_dtype,
        splits,
        _SPARSE_L1_THRESH,
        0,
        64,
        part_bf16,
        num_warps=8,
        num_stages=1,
    )
    if splits > 1:
        _merge_and_repair_sparse_tle[(batch, 64)](
            part_o,
            part_m,
            part_d,
            q_nope,
            qr_arg,
            k_cache_lora,
            kr_arg,
            q_scale,
            k_scale,
            indices,
            out,
            lse,
            tokens_i32,
            scale_log2,
            batch,
            topk,
            large_cache,
            has_rope,
            splits,
            triton.next_power_of_2(splits),
            out_tl_dtype,
            0,
            part_bf16,
            num_warps=4,
        )
    else:
        _check_and_repair_sparse_tle[(batch,)](
            q_nope,
            qr_arg,
            k_cache_lora,
            kr_arg,
            q_scale,
            k_scale,
            indices,
            out,
            lse,
            err_buf,
            tokens_i32,
            scale_log2,
            topk,
            large_cache,
            has_rope,
            out_tl_dtype,
            _SPARSE_L1_THRESH,
            num_warps=1,
        )


def _validate_sparse_inputs(
    q_nope: torch.Tensor,
    q_rope: torch.Tensor,
    k_cache_lora: torch.Tensor,
    k_cache_rope: torch.Tensor,
    q_scale: torch.Tensor,
    k_scale: torch.Tensor,
    indices: torch.Tensor,
    softmax_scale: Optional[float],
    attn_sink: Optional[torch.Tensor],
    topk_length: Optional[torch.Tensor],
    cache_tokens: Optional[int],
) -> tuple[float, int]:
    if q_nope.ndim != 4 or k_cache_lora.ndim not in (3, 4) or q_rope.ndim != 4:
        raise ValueError("Expected rank-4 queries and a paged single-head cache")
    batch, queries, heads, width = q_nope.shape
    if queries not in (1, 2) or heads < 1 or width != HEAD_DIM_NOPE:
        raise NotImplementedError(
            "PPU sparse MLA requires 1 or 2 queries and NoPE width 512"
        )
    rope = q_rope.shape[-1]
    if rope not in (0, HEAD_DIM_ROPE) or q_rope.shape[:-1] != q_nope.shape[:-1]:
        raise ValueError("Expected matching query rows and RoPE width 0 or 64")
    prefix = k_cache_lora.shape[:-1]
    pages = prefix[0]
    if (
        prefix not in ((pages, PAGE_BLOCK_SIZE), (pages, PAGE_BLOCK_SIZE, 1))
        or k_cache_lora.shape[-1] != HEAD_DIM_NOPE
    ):
        raise ValueError("Expected a page64, single-head, 512-wide cache")
    if k_cache_rope.shape != (*prefix, rope) or k_scale.shape != (*prefix, 1):
        raise ValueError("Cache RoPE and scales must match the content rows")
    if q_scale.shape != (*q_nope.shape[:-1], 1):
        raise ValueError("Expected one scale per query head")
    if q_nope.dtype != torch.int8 or k_cache_lora.dtype != torch.int8:
        raise TypeError("PPU sparse MLA requires INT8 NoPE")
    if (
        q_rope.dtype not in (torch.bfloat16, torch.float16)
        or k_cache_rope.dtype != q_rope.dtype
    ):
        raise TypeError("Expected matching BF16 or FP16 RoPE")
    if q_scale.dtype != torch.float32 or k_scale.dtype != torch.float32:
        raise TypeError("Query and cache scales must be FP32")
    if (
        indices.dtype != torch.int32
        or indices.ndim != 3
        or indices.shape[:2] != (batch, queries)
    ):
        raise ValueError("Expected int32 indices [batch, queries, topk]")
    if topk_length is not None and (
        topk_length.dtype != torch.int32 or topk_length.shape != (batch,)
    ):
        raise ValueError("Expected int32 topk_length [batch]")
    if attn_sink is not None and (
        attn_sink.dtype != torch.float32 or attn_sink.shape != (heads,)
    ):
        raise ValueError("Expected FP32 attn_sink [heads]")
    tensors = (
        q_nope,
        q_rope,
        k_cache_lora,
        k_cache_rope,
        q_scale,
        k_scale,
        indices,
        topk_length,
        attn_sink,
    )
    if q_nope.device.type != "cuda" or any(
        t.device != q_nope.device or not t.is_contiguous()
        for t in tensors
        if t is not None
    ):
        raise ValueError("Expected contiguous tensors on one PPU")
    if softmax_scale is not None and (
        isinstance(softmax_scale, bool) or not isinstance(softmax_scale, (int, float))
    ):
        raise TypeError("softmax_scale must be a Python number")
    scale = (512 + rope) ** -0.5 if softmax_scale is None else float(softmax_scale)
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError("softmax_scale must be finite and positive")
    max_tokens = pages * PAGE_BLOCK_SIZE
    if cache_tokens is None:
        return scale, max_tokens
    if (
        isinstance(cache_tokens, bool)
        or not isinstance(cache_tokens, int)
        or cache_tokens < 0
        or cache_tokens > max_tokens
    ):
        raise ValueError(
            f"cache_tokens must be an integer in [0, {max_tokens}], got {cache_tokens!r}"
        )
    return scale, cache_tokens


def flash_mla_sparse_fwd_w8a8(
    q_nope: torch.Tensor,
    q_rope: torch.Tensor,
    k_cache_lora: torch.Tensor,
    k_cache_rope: torch.Tensor,
    q_scale: torch.Tensor,
    k_scale: torch.Tensor,
    indices: torch.Tensor,
    softmax_scale: Optional[float] = None,
    attn_sink: Optional[torch.Tensor] = None,
    topk_length: Optional[torch.Tensor] = None,
    *,
    cache_tokens: Optional[int] = None,
):
    """Sparse INT8 decode with scaled NoPE/RoPE and absolute page64 token IDs.

    Invalid IDs are ignored. The optional per-request length bounds each query's
    index list, and cache_tokens optionally excludes padding in the last page.
    Both content and RoPE are stored divided by their positive finite FP32 scale.
    Sink logits affect output only. Empty rows return zero and +inf. Output uses
    the RoPE dtype and LSE is contiguous FP32 [batch, heads, queries].
    """
    scale, tokens = _validate_sparse_inputs(
        q_nope,
        q_rope,
        k_cache_lora,
        k_cache_rope,
        q_scale,
        k_scale,
        indices,
        softmax_scale,
        attn_sink,
        topk_length,
        cache_tokens,
    )
    batch, queries, heads, _ = q_nope.shape
    rope = q_rope.shape[-1]
    topk = indices.shape[-1]
    out = torch.empty_like(q_nope, dtype=q_rope.dtype)
    if not batch or not tokens or not topk:
        out.zero_()
        lse = torch.full(
            (batch, heads, queries),
            float("inf"),
            device=q_nope.device,
            dtype=torch.float32,
        )
        return out, lse

    lse = torch.empty(
        (batch, heads, queries), device=q_nope.device, dtype=torch.float32
    )
    large_cache = tokens > (1 << 31) // 512
    use_tle_fast = (
        tle is not None
        and is_ppu_tle_supported(_SPARSE_TLE_PRIMITIVES)
        and heads == 64
        and queries == 1
        and attn_sink is None
        and topk_length is None
        and 64 <= topk <= 32768
    )
    with torch.cuda.device(q_nope.device):
        if use_tle_fast:
            _run_sparse_tle_fast(
                q_nope,
                q_rope,
                k_cache_lora,
                k_cache_rope,
                q_scale,
                k_scale,
                indices,
                out,
                lse,
                tokens,
                scale,
                large_cache,
            )
            return out, lse

        rows = batch * queries
        bh = 64 if heads >= 128 else min(32, max(16, triton.next_power_of_2(heads)))
        bn = 256 if bh == 32 and rope and topk > 128 else 128
        short_no_rope = bh == 32 and rope == 0 and topk <= 128 and rows >= 16
        warps = 8 if bh == 16 or short_no_rope else 16
        _sparse_decode[(triton.cdiv(heads, bh), rows, 1)](
            q_nope,
            q_rope,
            k_cache_lora,
            k_cache_rope,
            q_scale,
            k_scale,
            indices,
            topk_length,
            attn_sink,
            out,
            lse,
            tokens,
            heads,
            queries,
            topk,
            large_cache,
            rope,
            scale,
            topk_length is not None,
            attn_sink is not None,
            bh,
            bn,
            num_warps=warps,
            num_stages=1,
        )
    return out, lse
