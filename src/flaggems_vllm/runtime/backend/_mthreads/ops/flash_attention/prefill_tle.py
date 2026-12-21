# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0


import torch
import triton
import triton.experimental.tle.language as tle
import triton.language as tl
from triton.language import core
from triton.tools.tensor_descriptor import TensorDescriptor

from flaggems_vllm.runtime.backend._mthreads.ops.flash_attention.common import (
    cache_extent,
    compact_tile_coords,
    current_config,
    gather_cache_kernel,
    gather_norm_cache,
    launch,
    native_exp2_options,
)
from flaggems_vllm.runtime.backend._mthreads.ops.flash_attention.decode import (
    launch_decode_exceptions,
)
from flaggems_vllm.runtime.flash_attention import norm_score_bound, packed_query_rows

_EXP2_OPTIONS = native_exp2_options()
_NATIVE_EXP2 = tl.constexpr(bool(_EXP2_OPTIONS))


@triton.jit
def fast_exp2(x):
    if _NATIVE_EXP2:
        return tl.exp2(x)
    return direct_exp2(x)


@triton.jit
def rescale_o(acc, alpha, SIMD_RESCALE: tl.constexpr):
    return acc * alpha[:, None]


@core.extern
def direct_exp2(x, _semantic=None):
    return core.extern_elementwise(
        "",
        "",
        [x],
        {(tl.float32,): ("llvm.exp2.f32", tl.float32)},
        is_pure=True,
        _semantic=_semantic,
    )


@triton.jit
def exp2_select(
    x, FAST_EXP2: tl.constexpr, SIMD_EXP2: tl.constexpr, SIMD_RESCALE: tl.constexpr
):
    if SIMD_EXP2 and len(x.shape) == 2:
        return fast_exp2(x)
    elif FAST_EXP2:
        return direct_exp2(x)
    else:
        return tl.exp2(x)


@triton.jit
def permute_probabilities(probabilities, BM: tl.constexpr, BN: tl.constexpr):
    return tl.reshape(
        tl.permute(tl.reshape(probabilities, (BM, BN // 8, 8)), (0, 2, 1)), (BM, BN)
    )


@triton.jit
def mask_prefill_scores(
    score, rows, row_base, qlen, klen, i, BN: tl.constexpr, CAUSAL: tl.constexpr
):
    full = (i + 1) * BN <= klen
    if CAUSAL:
        full &= (i + 1) * BN <= row_base + klen - qlen + 1
    if not full:
        cols = i * BN + tl.arange(0, BN)
        valid = (rows[:, None] < qlen) & (cols[None, :] < klen)
        if CAUSAL:
            valid &= cols[None, :] <= rows[:, None] + klen - qlen
        score = tl.where(valid, score, -float("inf"))
    return score


@triton.jit
def prefill_partial_sum(p, BN: tl.constexpr):
    M: tl.constexpr = p.shape[0]
    partial = tl.sum(tl.reshape(p, (M, BN // 64, 8, 8)), 2)
    return tl.reshape(partial, (M, BN // 8))


@triton.jit
def online_softmax(
    score,
    maximum,
    denominator,
    rows,
    row_base,
    qlen,
    klen,
    i,
    BN: tl.constexpr,
    SCALE: tl.constexpr,
    CAUSAL: tl.constexpr,
    RAW_MAX: tl.constexpr,
    FAST_EXP2: tl.constexpr,
    SIMD_EXP2: tl.constexpr,
    SIMD_RESCALE: tl.constexpr,
):
    if not RAW_MAX:
        score *= SCALE * 1.4426950408889634
    score = mask_prefill_scores(score, rows, row_base, qlen, klen, i, BN, CAUSAL)
    next_maximum = tl.maximum(maximum, tl.max(score, 1))
    safe_maximum = tl.where(next_maximum == -float("inf"), 0.0, next_maximum)
    if RAW_MAX:
        alpha = exp2_select(
            (maximum - safe_maximum) * (SCALE * 1.4426950408889634),
            FAST_EXP2,
            SIMD_EXP2,
            SIMD_RESCALE,
        )
        p = exp2_select(
            score * (SCALE * 1.4426950408889634)
            - (safe_maximum * (SCALE * 1.4426950408889634))[:, None],
            FAST_EXP2,
            SIMD_EXP2,
            SIMD_RESCALE,
        )
    else:
        alpha = exp2_select(maximum - safe_maximum, FAST_EXP2, SIMD_EXP2, SIMD_RESCALE)
        p = exp2_select(
            score - safe_maximum[:, None], FAST_EXP2, SIMD_EXP2, SIMD_RESCALE
        )
    denominator = denominator * alpha[:, None] + prefill_partial_sum(p, BN)
    return p, alpha, next_maximum, denominator


@triton.jit
def prefill_attention(
    Q,
    K,
    V,
    OUT,
    LSE,
    CUQ,
    USEDK,
    TQ: tl.constexpr,
    HQ: tl.constexpr,
    HK: tl.constexpr,
    NK: tl.constexpr,
    SCALE: tl.constexpr,
    CAUSAL: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    RAW_MAX: tl.constexpr,
    PREFETCH_V: tl.constexpr,
    R: tl.constexpr,
    OVERLAP_PV: tl.constexpr,
    PERMUTE: tl.constexpr,
    SKIP_RESCALE: tl.constexpr,
    FAST_EXP2: tl.constexpr,
    SIMD_EXP2: tl.constexpr,
    SIMD_RESCALE: tl.constexpr,
    PREFETCH_K: tl.constexpr,
):
    qs = tle.gpu.alloc((BM, 256), OUT.dtype.element_ty)
    qb = tle.gpu.alloc_barrier(expect_bytes=BM * 256 * 2)
    kb = tle.gpu.alloc_barriers(R, expect_bytes=256 * BN * 2)
    vb = tle.gpu.alloc_barriers(R, expect_bytes=BN * 256 * 2)
    tile, batch, head = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    qstart = tl.load(CUQ + batch)
    qlen = tl.load(CUQ + batch + 1) - qstart
    klen = tl.load(USEDK + batch)
    row_base = tile * BM
    if row_base >= qlen:
        return
    rows = row_base + tl.arange(0, BM)
    dims = tl.arange(0, 256)
    kh = batch * HK + head // (HQ // HK)
    high = klen
    if CAUSAL:
        high = tl.minimum(high, tl.minimum(row_base + BM, qlen) + klen - qlen)
    high = tl.maximum(high, 0)
    tle.gpu.copy(Q, qs, (BM, 256), (qstart + row_base, head * 256), barrier=qb)
    tle.gpu.barrier_wait(qb, phaseIdx=0)
    maximum = tl.full((BM,), -float("inf"), tl.float32)
    denominator = tl.zeros((BM, BN // 8), tl.float32)
    acc = tl.zeros((BM, 256), tl.float32)
    ps = tle.gpu.alloc((BM, BN), OUT.dtype.element_ty)
    ks = tle.gpu.alloc((256, BN), OUT.dtype.element_ty)
    vs = tle.gpu.alloc((BN, 256), OUT.dtype.element_ty)
    iterations = tl.cdiv(high, BN)
    if iterations > 0:
        tle.gpu.copy(K, ks, (256, BN), (kh * 256, 0), barrier=kb[0])
        tle.gpu.barrier_wait(kb[0], phaseIdx=0)
        score = tle.gpu.wgmma(qs, ks)
        score = tle.gpu.wgmma_wait(0, score)
        if PREFETCH_K and iterations > 1:
            tle.gpu.copy(K, ks, (256, BN), (kh * 256, BN), barrier=kb[1 % R])
        if PREFETCH_V:
            tle.gpu.copy(V, vs, (BN, 256), (kh * NK, 0), barrier=vb[0])
        p, alpha, maximum, denominator = online_softmax(
            score,
            maximum,
            denominator,
            rows,
            row_base,
            qlen,
            klen,
            0,
            BN,
            SCALE,
            CAUSAL,
            RAW_MAX,
            FAST_EXP2,
            SIMD_EXP2,
            SIMD_RESCALE,
        )
        p_store = p.to(OUT.dtype.element_ty)
        if PERMUTE:
            p_store = permute_probabilities(p_store, BM, BN)
        tl.store(tle.gpu.local_ptr(ps), p_store)
        for i in range(1, iterations):
            if not PREFETCH_K:
                tle.gpu.copy(K, ks, (256, BN), (kh * 256, i * BN), barrier=kb[i % R])
            if not PREFETCH_V:
                tle.gpu.copy(
                    V,
                    vs,
                    (BN, 256),
                    (kh * NK + (i - 1) * BN, 0),
                    barrier=vb[(i - 1) % R],
                )
            tle.gpu.barrier_wait(kb[i % R], phaseIdx=(i // R) & 1)
            score = tle.gpu.wgmma(qs, ks)
            # Wait for QK before PV; only wait-all is supported.
            score = tle.gpu.wgmma_wait(0, score)
            if PREFETCH_K and i + 1 < iterations:
                tle.gpu.copy(
                    K, ks, (256, BN), (kh * 256, (i + 1) * BN), barrier=kb[(i + 1) % R]
                )
            tle.gpu.barrier_wait(vb[(i - 1) % R], phaseIdx=((i - 1) // R) & 1)
            pending_acc = tle.gpu.wgmma(ps, vs, acc)
            if not OVERLAP_PV:
                acc = tle.gpu.wgmma_wait(0, pending_acc)
            # No acc or shared P access while the previous PV is outstanding.
            p, alpha, maximum, denominator = online_softmax(
                score,
                maximum,
                denominator,
                rows,
                row_base,
                qlen,
                klen,
                i,
                BN,
                SCALE,
                CAUSAL,
                RAW_MAX,
                FAST_EXP2,
                SIMD_EXP2,
                SIMD_RESCALE,
            )
            if OVERLAP_PV:
                acc = tle.gpu.wgmma_wait(0, pending_acc)
            if PREFETCH_V:
                tle.gpu.copy(V, vs, (BN, 256), (kh * NK + i * BN, 0), barrier=vb[i % R])
            if SKIP_RESCALE:
                if tl.sum((alpha != 1.0).to(tl.int32), 0) > 0:
                    acc = rescale_o(acc, alpha, SIMD_RESCALE)
            else:
                acc = rescale_o(acc, alpha, SIMD_RESCALE)
            p_store = p.to(OUT.dtype.element_ty)
            if PERMUTE:
                p_store = permute_probabilities(p_store, BM, BN)
            tl.store(tle.gpu.local_ptr(ps), p_store)
        last = iterations - 1
        if not PREFETCH_V:
            tle.gpu.copy(
                V, vs, (BN, 256), (kh * NK + last * BN, 0), barrier=vb[last % R]
            )
        tle.gpu.barrier_wait(vb[last % R], phaseIdx=(last // R) & 1)
        acc = tle.gpu.wgmma(ps, vs, acc)
        acc = tle.gpu.wgmma_wait(0, acc)
    denominator = tl.sum(denominator, 1)
    if RAW_MAX:
        maximum *= SCALE * 1.4426950408889634
    lse = tl.where(
        denominator > 0,
        (maximum + tl.log2(denominator)) * 0.6931471805599453,
        float("inf"),
    )
    tl.store(LSE + head * TQ + qstart + rows, lse, rows < qlen)
    output = acc / tl.where(denominator > 0, denominator, 1.0)[:, None]
    tl.store(
        OUT + ((qstart + rows[:, None]).to(tl.int64) * HQ + head) * 256 + dims[None, :],
        output,
        rows[:, None] < qlen,
    )


def launch_prefill(
    q, k, v, out, lse, cuq, usedk, table, maxq, scale, causal, maxk=None
):
    """Descriptor prefill; paged gather is part of every call."""
    config = current_config()
    if q.shape[-1] == 128:
        return launch_warp_prefill(
            q, k, v, out, lse, cuq, usedk, table, maxq, scale, causal, maxk
        )
    if (
        q.dtype == torch.bfloat16
        and scale > 0
        and (config is None or config.route != "tle")
    ):
        pass

        return launch_bounded_prefill(
            q, k, v, out, lse, cuq, usedk, table, maxq, scale, causal, maxk
        )
    bm, bn = 128, 64
    batch, hk, dim = table.shape[0], k.shape[2], q.shape[2]
    nk = cache_extent(k, table, maxk, bn)
    kc = torch.empty((batch * hk * dim, nk), device=q.device, dtype=q.dtype)
    vc = torch.empty((batch * hk * nk, dim), device=q.device, dtype=q.dtype)
    qd = TensorDescriptor(
        q, (q.shape[0], q.shape[1] * dim), (q.shape[1] * dim, 1), (bm, dim)
    )
    kd = TensorDescriptor(kc, (batch * hk * dim, nk), (nk, 1), (dim, bn))
    vd = TensorDescriptor(vc, (batch * hk * nk, dim), (dim, 1), (bn, dim))
    gn = config.gather_tile if config is not None and config.gather_tile else 32
    gw = config.gather_warps if config is not None and config.gather_warps else 4
    launch(
        gather_cache_kernel,
        ((triton.cdiv(nk, gn), batch * hk, 4)),
        k,
        v,
        kc,
        vc,
        table,
        usedk,
        hk,
        dim,
        k.shape[1],
        *k.stride()[:3],
        *v.stride()[:3],
        table.stride(0),
        nk,
        True,
        bn,
        BN=gn,
        num_warps=gw,
        num_stages=1,
    )
    return launch(
        prefill_attention,
        ((triton.cdiv(maxq, bm), batch, q.shape[1])),
        qd,
        kd,
        vd,
        out,
        lse,
        cuq,
        usedk,
        q.shape[0],
        q.shape[1],
        hk,
        nk,
        scale,
        causal,
        bm,
        bn,
        RAW_MAX=scale > 0,
        PREFETCH_V=False,
        R=4,
        OVERLAP_PV=True,
        PERMUTE=True,
        SKIP_RESCALE=False,
        FAST_EXP2=True,
        SIMD_EXP2=True,
        SIMD_RESCALE=False,
        PREFETCH_K=True,
        num_warps=16,
        num_stages=1,
        enable_backend_opt=True,
        **_EXP2_OPTIONS,
    )


@triton.jit
def affine_exp2(score, scale, bias):
    return fast_exp2(tl.fma(scale, score, bias))


@triton.jit
def bounded_softmax(
    score,
    maximum,
    denominator,
    rows,
    row_base,
    qlen,
    klen,
    i,
    SCALE: tl.constexpr,
    CAUSAL: tl.constexpr,
    bounded,
    SCALAR_BOUND: tl.constexpr = False,
):
    score = mask_prefill_scores(score, rows, row_base, qlen, klen, i, 64, CAUSAL)
    if SCALAR_BOUND:
        next_maximum = maximum
        alpha = 1.0
        p = affine_exp2(
            score, SCALE * 1.4426950408889634, -maximum * (SCALE * 1.4426950408889634)
        )
    else:
        if bounded:
            next_maximum = maximum
        else:
            next_maximum = tl.maximum(maximum, tl.max(score, 1))
        safe_maximum = tl.where(next_maximum == -float("inf"), 0.0, next_maximum)
        alpha = exp2_select(
            (maximum - safe_maximum) * (SCALE * 1.4426950408889634), True, True, False
        )
        if bounded:
            p = affine_exp2(
                score,
                SCALE * 1.4426950408889634,
                -(safe_maximum * (SCALE * 1.4426950408889634))[:, None],
            )
        else:
            p = exp2_select(
                score * (SCALE * 1.4426950408889634)
                - (safe_maximum * (SCALE * 1.4426950408889634))[:, None],
                True,
                True,
                False,
            )
    partial = prefill_partial_sum(p, 64)
    if bounded:
        denominator += partial
    else:
        denominator = denominator * alpha[:, None] + partial
    return (p, alpha, next_maximum, denominator)


@triton.jit
def attention_body(
    Q,
    K,
    V,
    OUT,
    LSE,
    CUQ,
    USEDK,
    TQ: tl.constexpr,
    HQ: tl.constexpr,
    HK: tl.constexpr,
    NK: tl.constexpr,
    SCALE: tl.constexpr,
    CAUSAL: tl.constexpr,
    PACK: tl.constexpr,
    ONLY_BOUNDED: tl.constexpr,
    SHIFT,
    tile,
    batch,
    head,
    QK_SPLITS: tl.constexpr = 1,
    SCALAR_BOUND: tl.constexpr = False,
):
    qs = tle.gpu.alloc((128, 256), OUT.dtype.element_ty)
    if PACK == 1:
        qb = tle.gpu.alloc_barrier(expect_bytes=65536)
    kb = tle.gpu.alloc_barriers(4, expect_bytes=32768)
    vb = tle.gpu.alloc_barriers(4, expect_bytes=32768)
    qstart = tl.load(CUQ + batch)
    qlen = tl.load(CUQ + batch + 1) - qstart
    klen = tl.load(USEDK + batch)
    row_base = tile * 128 // PACK
    if row_base >= qlen:
        return
    rows, qheads, kv_head = packed_query_rows(
        tile * 128 + tl.arange(0, 128), head, PACK, HQ // HK
    )
    dims = tl.arange(0, 256)
    kh = batch * HK + kv_head
    high = klen
    if CAUSAL:
        high = tl.minimum(high, tl.minimum(row_base + 128 // PACK, qlen) + klen - qlen)
    high = tl.maximum(high, 0)
    if PACK > 1:
        # Ordinary Q loads support ragged GQA packing.
        qvalues = tl.load(
            Q
            + ((qstart + rows[:, None]).to(tl.int64) * HQ + qheads[:, None]) * 256
            + dims[None, :],
            rows[:, None] < qlen,
            0,
        )
        tl.store(tle.gpu.local_ptr(qs), qvalues)
    else:
        tle.gpu.copy(Q, qs, (128, 256), (qstart + row_base, head * 256), barrier=qb)
        tle.gpu.barrier_wait(qb, phaseIdx=0)
    shift = SHIFT
    bounded: tl.constexpr = ONLY_BOUNDED
    SCALAR: tl.constexpr = SCALAR_BOUND and ONLY_BOUNDED
    if SCALAR:
        maximum = shift / (SCALE * 1.4426950408889634)
    else:
        maximum = tl.full((128,), -float("inf"), tl.float32)
        maximum = tl.where(bounded, shift / (SCALE * 1.4426950408889634), maximum)
    denominator = tl.zeros((128, 8), tl.float32)
    acc = tl.zeros((128, 256), tl.float32)
    ps = tle.gpu.alloc((2, 128, 64), OUT.dtype.element_ty)
    ks = tle.gpu.alloc((256, 64), OUT.dtype.element_ty)
    vs = tle.gpu.alloc((64, 256), OUT.dtype.element_ty)
    iterations = tl.cdiv(high, 64)
    if iterations > 0:
        tle.gpu.copy(K, ks, (256, 64), (kh * 256, 0), barrier=kb[0])
        tle.gpu.barrier_wait(kb[0], phaseIdx=0)
        if QK_SPLITS == 2:
            # Subviews preserve physical strides. Both products reduce D terms;
            # the asynchronous partial cannot cross a JIT function boundary.
            partial_score = tle.gpu.wgmma(
                qs.subslice(0, 128, dim=1), ks.subslice(0, 128, dim=0)
            )
            score = tle.gpu.wgmma(
                qs.subslice(128, 128, dim=1),
                ks.subslice(128, 128, dim=0),
                partial_score,
            )
        else:
            score = tle.gpu.wgmma(qs, ks)
        score = tle.gpu.wgmma_wait(0, score)
        if iterations > 1:
            tle.gpu.copy(K, ks, (256, 64), (kh * 256, 64), barrier=kb[1])
        (p, alpha, maximum, denominator) = bounded_softmax(
            score,
            maximum,
            denominator,
            rows,
            row_base,
            qlen,
            klen,
            0,
            SCALE,
            CAUSAL,
            bounded,
            SCALAR,
        )
        p_store = permute_probabilities(p.to(OUT.dtype.element_ty), 128, 64)
        tl.store(tle.gpu.local_ptr(ps.slot(0)), p_store)
        for i in range(1, iterations):
            tle.gpu.copy(
                V, vs, (64, 256), (kh * NK + (i - 1) * 64, 0), barrier=vb[(i - 1) % 4]
            )
            tle.gpu.barrier_wait(kb[i % 4], phaseIdx=i // 4 & 1)
            if QK_SPLITS == 2:
                partial_score = tle.gpu.wgmma(
                    qs.subslice(0, 128, dim=1), ks.subslice(0, 128, dim=0)
                )
                score = tle.gpu.wgmma(
                    qs.subslice(128, 128, dim=1),
                    ks.subslice(128, 128, dim=0),
                    partial_score,
                )
            else:
                score = tle.gpu.wgmma(qs, ks)
            if ONLY_BOUNDED:
                tle.gpu.barrier_wait(vb[(i - 1) % 4], phaseIdx=(i - 1) // 4 & 1)
                pending_acc = tle.gpu.wgmma(ps.slot((i - 1) % 2), vs, acc)
            score = tle.gpu.wgmma_wait(0, score)
            if i + 1 < iterations:
                tle.gpu.copy(
                    K, ks, (256, 64), (kh * 256, (i + 1) * 64), barrier=kb[(i + 1) % 4]
                )
            if not ONLY_BOUNDED:
                tle.gpu.barrier_wait(vb[(i - 1) % 4], phaseIdx=(i - 1) // 4 & 1)
                pending_acc = tle.gpu.wgmma(ps.slot((i - 1) % 2), vs, acc)
            (p, alpha, maximum, denominator) = bounded_softmax(
                score,
                maximum,
                denominator,
                rows,
                row_base,
                qlen,
                klen,
                i,
                SCALE,
                CAUSAL,
                bounded,
                SCALAR,
            )
            acc = tle.gpu.wgmma_wait(0, pending_acc)
            if bounded:
                pass
            else:
                acc = rescale_o(acc, alpha, False)
            p_store = permute_probabilities(p.to(OUT.dtype.element_ty), 128, 64)
            tl.store(tle.gpu.local_ptr(ps.slot(i % 2)), p_store)
        last = iterations - 1
        tle.gpu.copy(V, vs, (64, 256), (kh * NK + last * 64, 0), barrier=vb[last % 4])
        tle.gpu.barrier_wait(vb[last % 4], phaseIdx=last // 4 & 1)
        acc = tle.gpu.wgmma(ps.slot(last % 2), vs, acc)
        acc = tle.gpu.wgmma_wait(0, acc)
    denominator = tl.sum(denominator, 1)
    maximum *= SCALE * 1.4426950408889634
    lse = tl.where(
        denominator > 0,
        (maximum + tl.log2(denominator)) * 0.6931471805599453,
        float("inf"),
    )
    tl.store(LSE + qheads * TQ + qstart + rows, lse, rows < qlen)
    output = acc / tl.where(denominator > 0, denominator, 1.0)[:, None]
    tl.store(
        OUT
        + ((qstart + rows[:, None]).to(tl.int64) * HQ + qheads[:, None]) * 256
        + dims[None, :],
        output,
        rows[:, None] < qlen,
    )


@triton.jit
def bounded_attention(
    Q,
    QRAW,
    NORM,
    K,
    V,
    OUT,
    LSE,
    CUQ,
    USEDK,
    TQ: tl.constexpr,
    HQ: tl.constexpr,
    HK: tl.constexpr,
    NK: tl.constexpr,
    SCALE: tl.constexpr,
    CAUSAL: tl.constexpr,
    BATCH: tl.constexpr,
    COMPACT: tl.constexpr,
    PACK: tl.constexpr,
    GN: tl.constexpr,
    QK_SPLITS: tl.constexpr = 1,
    SCALAR_BOUND: tl.constexpr = False,
):
    (tile, batch, head) = (tl.program_id(0), tl.program_id(1), tl.program_id(2))
    if COMPACT:
        (batch, tile, valid) = compact_tile_coords(
            tile, CUQ, BATCH, max(32, triton.next_power_of_2(BATCH)), 128, PACK
        )
        if not valid:
            return
    qstart = tl.load(CUQ + batch)
    qlen = tl.load(CUQ + batch + 1) - qstart
    row_base = tile * 128 // PACK
    if row_base >= qlen:
        return
    rows, qheads, kv_head = packed_query_rows(
        tile * 128 + tl.arange(0, 128), head, PACK, HQ // HK
    )
    dims = tl.arange(0, 256)
    kh = batch * HK + kv_head
    eligible = False
    shift = 0.0
    qvalues = tl.load(
        QRAW
        + ((qstart + rows[:, None]).to(tl.int64) * HQ + qheads[:, None]) * 256
        + dims[None, :],
        rows[:, None] < qlen,
        0,
    ).to(tl.float32)
    qnorm2 = tl.max(tl.sum(qvalues * qvalues, 1), 0)
    ni = tl.arange(0, triton.next_power_of_2(triton.cdiv(NK, GN)))
    knorm2 = tl.max(
        tl.load(NORM + kh * tl.cdiv(NK, GN) + ni, ni < tl.cdiv(NK, GN), 0), 0
    )
    bound = norm_score_bound(qnorm2, knorm2, SCALE, False)
    eligible = (bound >= 0.0) & (bound <= 30.0)
    shift = tl.ceil(bound * 1.4426950408889634) + 2.0
    if eligible:
        attention_body(
            Q,
            K,
            V,
            OUT,
            LSE,
            CUQ,
            USEDK,
            TQ,
            HQ,
            HK,
            NK,
            SCALE,
            CAUSAL,
            PACK,
            True,
            shift,
            tile,
            batch,
            head,
            QK_SPLITS=QK_SPLITS,
            SCALAR_BOUND=SCALAR_BOUND,
        )
    else:
        attention_body(
            Q,
            K,
            V,
            OUT,
            LSE,
            CUQ,
            USEDK,
            TQ,
            HQ,
            HK,
            NK,
            SCALE,
            CAUSAL,
            PACK,
            False,
            0.0,
            tile,
            batch,
            head,
            QK_SPLITS=QK_SPLITS,
            SCALAR_BOUND=False,
        )


def launch_bounded_prefill(
    q, k, v, out, lse, cuq, usedk, table, maxq, scale, causal, maxk=None
):
    """Positive-scale BF16 cached route; all preparation is replayed in Graph."""
    config = current_config()
    (batch, hk, dim) = (table.shape[0], k.shape[2], q.shape[2])
    if dim == 128:
        return launch_warp_prefill(
            q, k, v, out, lse, cuq, usedk, table, maxq, scale, causal, maxk
        )
    (bm, bn) = (128, 64)
    nk = cache_extent(k, table, maxk, bn)
    # Small batches need more gather CTAs to fill the device.
    gn, gather_warps = (16, 8) if batch == 1 and nk <= 2048 else (32, 4)
    compact = batch > 1
    # Pack GQA heads to fill short-cache tiles.
    pack = 8 if compact and q.shape[1] // hk == 8 and nk <= 8192 else 1
    if compact and q.shape[1] // hk == 4 and nk <= 2048:
        pack = 4
    if config is not None:
        gn = config.gather_tile or gn
        gather_warps = config.gather_warps or gather_warps
        pack = config.pack or pack
        if config.compact != -1:
            compact = bool(config.compact)
    kc, vc, norms, nk = gather_norm_cache(
        k, v, table, usedk, maxk, bn, gn, gather_warps
    )
    qd = q
    if pack == 1:
        qd = TensorDescriptor(
            q, (q.shape[0], q.shape[1] * dim), (q.shape[1] * dim, 1), (bm, dim)
        )
    kd = TensorDescriptor(kc, (batch * hk * dim, nk), (nk, 1), (dim, bn))
    vd = TensorDescriptor(vc, (batch * hk * nk, dim), (dim, 1), (bn, dim))
    tiles = (
        triton.cdiv(min(q.shape[0], batch * maxq) * pack, bm) + batch - 1
        if compact
        else triton.cdiv(maxq * pack, bm)
    )
    return launch(
        bounded_attention,
        (tiles, 1 if compact else batch, q.shape[1] // pack),
        qd,
        q,
        norms,
        kd,
        vd,
        out,
        lse,
        cuq,
        usedk,
        q.shape[0],
        q.shape[1],
        hk,
        nk,
        scale,
        causal,
        BATCH=batch,
        COMPACT=compact,
        PACK=pack,
        GN=gn,
        QK_SPLITS=config.qk_splits if config is not None else 1,
        SCALAR_BOUND=bool(config.scalar_bound) if config is not None else False,
        num_warps=16,
        num_stages=1,
        enable_backend_opt=True,
        **_EXP2_OPTIONS,
    )


@triton.jit
def classify_tiles(
    Q,
    NORM,
    FLAGS,
    CUQ,
    HQ: tl.constexpr,
    HK: tl.constexpr,
    NK,
    GN: tl.constexpr,
    BM: tl.constexpr,
    BATCH,
    SCALE: tl.constexpr,
    D: tl.constexpr = 256,
):
    tile, batch, head = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    begin = tl.load(CUQ + batch)
    qlen = tl.load(CUQ + batch + 1) - begin
    row = tile * 3 * BM + tl.arange(0, triton.next_power_of_2(3 * BM))
    dim = tl.arange(0, D)
    valid = (row < qlen) & (row < tile * 3 * BM + 3 * BM)
    q = tl.load(
        Q + ((begin + row[:, None]).to(tl.int64) * HQ + head) * D + dim[None, :],
        valid[:, None],
        0,
    ).to(tl.float32)
    qnorm = tl.max(tl.sum(q * q, 1), 0)
    kh = batch * HK + head // (HQ // HK)
    norm_tiles = tl.cdiv(NK, GN)
    knorm = 0.0
    for norm_off in range(0, norm_tiles, 64):
        ni = norm_off + tl.arange(0, 64)
        vals = tl.load(NORM + kh * norm_tiles + ni, ni < norm_tiles, 0)
        knorm = tl.maximum(knorm, tl.max(vals, 0))
    bound = norm_score_bound(qnorm, knorm, SCALE, False)
    eligible = (bound >= 0.0) & (bound <= 30.0)
    shift = tl.ceil(bound * 1.4426950408889634) + 2.0
    offset = ((tile * BATCH + batch) * HQ + head) * 2
    tl.store(FLAGS + offset, eligible.to(tl.float32))
    tl.store(FLAGS + offset + 1, shift)


@triton.jit
def producer(
    Q,
    QRAW,
    K,
    V,
    NORM,
    QS,
    PS,
    KS,
    VS,
    QF,
    KF,
    VF,
    KE,
    VE,
    CONTROL,
    begin,
    qlen,
    klen,
    base,
    head,
    kh,
    iterations,
    HQ: tl.constexpr,
    NK,
    GN: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    NG: tl.constexpr,
    SCALE: tl.constexpr,
    BATCH,
    PRECLASSIFY: tl.constexpr,
    PACK: tl.constexpr,
    D: tl.constexpr = 256,
):
    if PRECLASSIFY:
        offset = ((base // (NG * BM) * BATCH + tl.program_id(1)) * HQ + head) * 2
        eligible = tl.load(NORM + offset) > 0.0
        shift = tl.load(NORM + offset + 1)
    else:
        dims = tl.arange(0, D)
        maximum = 0.0
        for part in tl.static_range(triton.cdiv(NG * BM, 32)):
            rows = base + part * 32 + tl.arange(0, 32)
            query = tl.load(
                QRAW
                + (
                    (begin + rows[:, None] // PACK).to(tl.int64) * HQ
                    + head * PACK
                    + rows[:, None] % PACK
                )
                * D
                + dims[None, :],
                rows[:, None] < qlen * PACK,
                0,
            ).to(tl.float32)
            maximum = tl.maximum(maximum, tl.max(tl.sum(query * query, 1), 0))
        norm_tiles = tl.cdiv(NK, GN)
        knorm = 0.0
        for norm_off in range(0, norm_tiles, 64):
            ni = norm_off + tl.arange(0, 64)
            vals = tl.load(NORM + kh * norm_tiles + ni, ni < norm_tiles, 0)
            knorm = tl.maximum(knorm, tl.max(vals, 0))
        bound = norm_score_bound(maximum, knorm, SCALE, False)
        eligible = (bound >= 0.0) & (bound <= 30.0)
        shift = tl.ceil(bound * 1.4426950408889634) + 2.0
    tl.store(tle.gpu.local_ptr(PS.slot(0), (0, 0)), eligible.to(PS.dtype))
    tl.store(tle.gpu.local_ptr(PS.slot(0), (0, 1)), shift.to(PS.dtype))
    tle.gpu.barrier_arrive(CONTROL, phaseIdx=0)
    if iterations > 0:
        for group in tl.static_range(NG):
            if D == 256 and PACK == 1:
                tle.gpu.copy(
                    Q,
                    QS.slot(group),
                    (BM, D),
                    (begin + base + group * BM, head * D),
                    barrier=QF[group],
                )
            else:
                packed = base + group * BM + tl.arange(0, BM)
                query_rows = packed // PACK
                heads = head * PACK + packed % PACK
                dims = tl.arange(0, D)
                values = tl.load(
                    QRAW
                    + ((begin + query_rows[:, None]).to(tl.int64) * HQ + heads[:, None])
                    * D
                    + dims[None, :],
                    query_rows[:, None] < qlen,
                    0,
                )
                tl.store(tle.gpu.local_ptr(QS.slot(group)), values)
                tle.gpu.barrier_arrive(QF[group], phaseIdx=0)
    for i in range(iterations):
        if i > 0:
            tle.gpu.barrier_wait(KE[i % 2], phaseIdx=((i - 1) // 2) & 1)
        tle.gpu.copy(K, KS, (D, BN), (kh * D, i * BN), barrier=KF[i % 2])
        if i > 0:
            tle.gpu.barrier_wait(VE[i % 2], phaseIdx=((i - 1) // 2) & 1)
        tle.gpu.copy(V, VS, (BN, D), (kh * NK + i * BN, 0), barrier=VF[i % 2])


@triton.jit
def consumer(
    OUT,
    LSE,
    QS,
    PS,
    KS,
    VS,
    QF,
    KF,
    VF,
    KE,
    VE,
    CONTROL,
    READERS,
    LOCAL,
    begin,
    qlen,
    klen,
    base,
    head,
    iterations,
    TQ,
    HQ: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    SCALE: tl.constexpr,
    CAUSAL: tl.constexpr,
    GROUP: tl.constexpr,
    PACK: tl.constexpr,
    D: tl.constexpr = 256,
    SCALAR_BOUND: tl.constexpr = False,
):
    tle.gpu.barrier_wait(CONTROL, phaseIdx=0)
    bounded = tl.load(tle.gpu.local_ptr(PS.slot(0), (0, 0))).to(tl.float32) > 0.0
    shift = tl.load(tle.gpu.local_ptr(PS.slot(0), (0, 1))).to(tl.float32)
    tle.gpu.barrier_arrive(READERS, phaseIdx=0)
    tle.gpu.barrier_wait(READERS, phaseIdx=0)
    # Keep barrier-bearing loops in the partition to preserve barrier types.
    for mode in tl.static_range(2):
        if bounded == (mode == 0):
            packed = base + GROUP * BM + tl.arange(0, BM)
            rowbase = (base + GROUP * BM) // PACK
            rows = packed // PACK
            heads = head * PACK + packed % PACK
            dims = tl.arange(0, D)
            if mode == 0 and SCALAR_BOUND:
                maximum = shift / (SCALE * 1.4426950408889634)
            else:
                maximum = tl.full((BM,), -float("inf"), tl.float32)
                if mode == 0:
                    maximum = tl.full(
                        (BM,), shift / (SCALE * 1.4426950408889634), tl.float32
                    )
            denominator = tl.zeros((BM, 8), tl.float32)
            acc = tl.zeros((BM, D), tl.float32)
            if iterations > 0:
                tle.gpu.barrier_wait(QF[GROUP], phaseIdx=0)
            for i in range(iterations):
                tle.gpu.barrier_wait(KF[i % 2], phaseIdx=(i // 2) & 1)
                score = tle.gpu.wgmma(QS.slot(GROUP), KS)
                score = tle.gpu.wgmma_wait(0, score)
                tle.gpu.barrier_arrive(KE[(i + 1) % 2], phaseIdx=(i // 2) & 1)
                p, alpha, maximum, denominator = bounded_softmax(
                    score,
                    maximum,
                    denominator,
                    rows,
                    rowbase,
                    qlen,
                    klen,
                    i,
                    SCALE,
                    CAUSAL,
                    (mode == 0),
                    SCALAR_BOUND and mode == 0,
                )
                if not (mode == 0):
                    acc = rescale_o(acc, alpha, False)
                values = permute_probabilities(p.to(OUT.dtype.element_ty), BM, BN)
                tl.store(tle.gpu.local_ptr(PS.slot(GROUP)), values)
                tle.gpu.barrier_arrive(LOCAL[GROUP * 2 + i % 2], phaseIdx=(i // 2) & 1)
                tle.gpu.barrier_wait(LOCAL[GROUP * 2 + i % 2], phaseIdx=(i // 2) & 1)
                tle.gpu.barrier_wait(VF[i % 2], phaseIdx=(i // 2) & 1)
                acc = tle.gpu.wgmma(PS.slot(GROUP), VS, acc)
                acc = tle.gpu.wgmma_wait(0, acc)
                tle.gpu.barrier_arrive(VE[(i + 1) % 2], phaseIdx=(i // 2) & 1)
            total = tl.sum(denominator, 1)
            finalmax = maximum * (SCALE * 1.4426950408889634)
            lse = tl.where(
                total > 0,
                (finalmax + tl.log2(total)) * 0.6931471805599453,
                float("inf"),
            )
            tl.store(LSE + heads * TQ + begin + rows, lse, rows < qlen)
            output = acc / tl.where(total > 0, total, 1.0)[:, None]
            tl.store(
                OUT
                + ((begin + rows[:, None]).to(tl.int64) * HQ + heads[:, None]) * D
                + dims[None, :],
                output,
                rows[:, None] < qlen,
            )


@triton.jit
def warp_attention(
    Q,
    QRAW,
    K,
    V,
    NORM,
    OUT,
    LSE,
    CUQ,
    USEDK,
    TQ,
    HQ: tl.constexpr,
    HK: tl.constexpr,
    NK,
    BM: tl.constexpr,
    BN: tl.constexpr,
    GN: tl.constexpr,
    CW: tl.constexpr,
    SCALE: tl.constexpr,
    CAUSAL: tl.constexpr,
    BATCH,
    PRECLASSIFY: tl.constexpr,
    REVERSE: tl.constexpr,
    PACK: tl.constexpr,
    COMPACT: tl.constexpr,
    D: tl.constexpr = 256,
    BB: tl.constexpr = 32,
    SCALAR_BOUND: tl.constexpr = False,
):
    qs = tle.gpu.alloc((3, BM, D), OUT.dtype.element_ty)
    ps = tle.gpu.alloc((3, BM, BN), OUT.dtype.element_ty)
    ks = tle.gpu.alloc((D, BN), OUT.dtype.element_ty)
    vs = tle.gpu.alloc((BN, D), OUT.dtype.element_ty)
    if D == 256 and PACK == 1:
        qf = tle.gpu.alloc_barriers(4, expect_bytes=BM * D * 2)
    else:
        qf = tle.gpu.alloc_barriers(4, arrive_count=4)
    kf = tle.gpu.alloc_barriers(2, expect_bytes=D * BN * 2)
    vf = tle.gpu.alloc_barriers(2, expect_bytes=BN * D * 2)
    ke = tle.gpu.alloc_barriers(2, arrive_count=3 * CW)
    ve = tle.gpu.alloc_barriers(2, arrive_count=3 * CW)
    control = tle.gpu.alloc_barrier(arrive_count=4)
    readers = tle.gpu.alloc_barrier(arrive_count=3 * CW)
    local = tle.gpu.alloc_barriers(8, arrive_count=CW)
    tile, batch, head = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    if REVERSE:
        tile = tl.num_programs(0) - 1 - tile
    valid = True
    if COMPACT:
        batch, tile, valid = compact_tile_coords(tile, CUQ, BATCH, BB, 3 * BM, PACK)
    begin = tl.load(CUQ + batch)
    qlen = tl.load(CUQ + batch + 1) - begin
    klen = tl.load(USEDK + batch)
    # Padding tasks must enter every partition with zero iterations.
    tile = tl.where(valid, tile, tl.cdiv(qlen * PACK, 3 * BM))
    base = tile * 3 * BM
    kh = batch * HK + head * PACK // (HQ // HK)
    high = klen
    if CAUSAL:
        high = tl.minimum(high, tl.minimum((base + 3 * BM) // PACK, qlen) + klen - qlen)
    iterations = tl.cdiv(
        tl.maximum(tl.where(valid & (base < qlen * PACK), high, 0), 0), BN
    )
    # Keep constexpr metadata in the partition argument literals.
    consumer_args = (
        OUT,
        LSE,
        qs,
        ps,
        ks,
        vs,
        qf,
        kf,
        vf,
        ke,
        ve,
        control,
        readers,
        local,
        begin,
        qlen,
        klen,
        base,
        head,
        iterations,
    )
    tle.gpu.warp_specialize(
        [
            (
                consumer,
                consumer_args
                + (TQ, HQ, BM, BN, SCALE, CAUSAL, 0, PACK, D, SCALAR_BOUND),
            ),
            (
                consumer,
                consumer_args
                + (TQ, HQ, BM, BN, SCALE, CAUSAL, 1, PACK, D, SCALAR_BOUND),
            ),
            (
                consumer,
                consumer_args
                + (TQ, HQ, BM, BN, SCALE, CAUSAL, 2, PACK, D, SCALAR_BOUND),
            ),
            (
                producer,
                (
                    Q,
                    QRAW,
                    K,
                    V,
                    NORM,
                    qs,
                    ps,
                    ks,
                    vs,
                    qf,
                    kf,
                    vf,
                    ke,
                    ve,
                    control,
                    begin,
                    qlen,
                    klen,
                    base,
                    head,
                    kh,
                    iterations,
                    HQ,
                    NK,
                    GN,
                    BM,
                    BN,
                    3,
                    SCALE,
                    BATCH,
                    PRECLASSIFY,
                    PACK,
                    D,
                ),
            ),
        ],
        [CW, CW, 4],
        [240, 240, 128],
    )


def launch_warp_prefill(
    q, k, v, out, lse, cuq, usedk, table, maxq, scale, causal, maxk=None
):
    config = current_config()
    bn, cw = 64, 4
    batch, hk, dim = table.shape[0], k.shape[2], q.shape[2]
    if dim == 128:
        bm = 32
    else:
        bm = config.plan.block_m if config is not None else 64
    preclassify = config is not None and config.route == "warp_classified"
    groups = q.shape[1] // hk
    pack = 1
    if not preclassify and batch > 1:
        pack = 8 if groups % 8 == 0 else (4 if groups % 4 == 0 else 1)
    compact = not preclassify and batch > 1
    if config is not None:
        pack = config.pack or pack
        if config.compact != -1:
            compact = bool(config.compact)
    if preclassify and (pack != 1 or compact):
        raise ValueError("Separate warp classification requires unpacked tasks")
    gn = (config.gather_tile if config else 0) or 32
    gw = (config.gather_warps if config else 0) or 4
    kc, vc, norms, nk = gather_norm_cache(k, v, table, usedk, maxk, bn, gn, gw)
    qd = q
    if pack == 1:
        qd = TensorDescriptor(
            q, (q.shape[0], q.shape[1] * dim), (q.shape[1] * dim, 1), (bm, dim)
        )
    kd = TensorDescriptor(kc, (batch * hk * dim, nk), (nk, 1), (dim, bn))
    vd = TensorDescriptor(vc, (batch * hk * nk, dim), (dim, 1), (bn, dim))
    if preclassify:
        flags = torch.empty(
            (triton.cdiv(maxq, 3 * bm) * batch * q.shape[1] * 2,),
            device=q.device,
            dtype=torch.float32,
        )
        launch(
            classify_tiles,
            (triton.cdiv(maxq, 3 * bm), batch, q.shape[1]),
            q,
            norms,
            flags,
            cuq,
            q.shape[1],
            hk,
            nk,
            gn,
            bm,
            batch,
            scale,
            dim,
            num_warps=8,
            num_stages=1,
        )
        norms = flags
    tiles = (
        triton.cdiv(min(q.shape[0], batch * maxq) * pack, 3 * bm) + batch - 1
        if compact
        else triton.cdiv(maxq * pack, 3 * bm)
    )
    return launch(
        warp_attention,
        (tiles, 1 if compact else batch, q.shape[1] // pack),
        qd,
        q,
        kd,
        vd,
        norms,
        out,
        lse,
        cuq,
        usedk,
        q.shape[0],
        q.shape[1],
        hk,
        nk,
        bm,
        bn,
        gn,
        cw,
        scale,
        causal,
        BATCH=batch,
        BB=max(32, triton.next_power_of_2(batch)),
        PRECLASSIFY=preclassify,
        REVERSE=config is not None and bool(config.task_order),
        PACK=pack,
        COMPACT=compact,
        D=dim,
        SCALAR_BOUND=bool(config.scalar_bound) if config is not None else False,
        num_warps=cw,
        num_stages=1,
        enable_backend_opt=True,
        tme_issue_warp=True,
        **_EXP2_OPTIONS,
    )


@triton.jit
def tle_decode_tile(
    Q,
    K,
    V,
    OUT,
    LSE,
    FLAGS,
    CUQ,
    USEDK,
    TABLE,
    HQ: tl.constexpr,
    HK: tl.constexpr,
    TQ: tl.constexpr,
    KP: tl.constexpr,
    KS: tl.constexpr,
    KH: tl.constexpr,
    VP: tl.constexpr,
    VS: tl.constexpr,
    VH: tl.constexpr,
    TS: tl.constexpr,
    PAGE: tl.constexpr,
    SCALE: tl.constexpr,
    BM: tl.constexpr,
):
    qs = tle.gpu.alloc((BM, 256), OUT.dtype.element_ty)
    ks = tle.gpu.alloc((256, 32), OUT.dtype.element_ty)
    vs = tle.gpu.alloc((32, 256), OUT.dtype.element_ty)
    ps = tle.gpu.alloc((BM, 32), OUT.dtype.element_ty)
    batch, kh = tl.program_id(0), tl.program_id(1)
    groups: tl.constexpr = HQ // HK
    flag_heads = kh * groups + tl.arange(0, groups)
    tl.store(FLAGS + batch * HQ + flag_heads, 0)
    begin = tl.load(CUQ + batch)
    if begin == tl.load(CUQ + batch + 1):
        return
    length = tl.load(USEDK + batch)
    m = tl.arange(0, BM)
    n = tl.arange(0, 32)
    d = tl.arange(0, 256)
    heads = kh * groups + m
    query = tl.load(
        Q + ((begin.to(tl.int64) * HQ + heads)[:, None] * 256) + d[None, :],
        m[:, None] < groups,
        0,
    )
    pages = tl.load(TABLE + batch * TS + n // PAGE, n < length, 0).to(tl.int64)
    key = tl.load(
        K + (pages * KP + n % PAGE * KS + kh * KH)[None, :] + d[:, None],
        n[None, :] < length,
        0,
    )
    value = tl.load(
        V + (pages * VP + n % PAGE * VS + kh * VH)[:, None] + d[None, :],
        n[:, None] < length,
        0,
    )
    tl.store(tle.gpu.local_ptr(qs), query)
    tl.store(tle.gpu.local_ptr(ks), key)
    tl.store(tle.gpu.local_ptr(vs), value)
    tl.debug_barrier()
    scores = tle.gpu.wgmma(qs, ks)
    scores = tle.gpu.wgmma_wait(0, scores)
    scores *= SCALE * 1.4426950408889634
    scores = tl.where(
        (m[:, None] < groups) & (n[None, :] < length), scores, -float("inf")
    )
    maximum = tl.max(scores, 1)
    bad_scores = (length > 0) & ~(tl.abs(maximum) <= 3.4028234663852886e38)
    safe = tl.where(maximum == -float("inf"), 0.0, maximum)
    p = tl.exp2(scores - safe[:, None])
    den = tl.sum(p, 1)
    tl.store(tle.gpu.local_ptr(ps), p.to(OUT.dtype.element_ty))
    tl.debug_barrier()
    acc = tle.gpu.wgmma(ps, vs)
    acc = tle.gpu.wgmma_wait(0, acc)
    bad_values = ~(tl.max(tl.abs(acc), 1) <= 3.4028234663852886e38)
    tl.store(FLAGS + batch * HQ + heads, bad_scores | bad_values, m < groups)
    output = acc / tl.where(den > 0, den, 1.0)[:, None]
    lse = tl.where(den > 0, (safe + tl.log2(den)) * 0.6931471805599453, float("inf"))
    tl.store(
        OUT + ((begin.to(tl.int64) * HQ + heads)[:, None] * 256) + d[None, :],
        output,
        m[:, None] < groups,
    )
    tl.store(LSE + heads * TQ + begin, lse, m < groups)


def launch_tle_decode_tile(q, k, v, out, lse, cuq, usedk, table, scale, bm=32, warps=4):
    flags = torch.empty(
        (table.shape[0] * q.shape[1],), device=q.device, dtype=torch.int32
    )
    launch(
        tle_decode_tile,
        (table.shape[0], k.shape[2]),
        q,
        k,
        v,
        out,
        lse,
        flags,
        cuq,
        usedk,
        table,
        q.shape[1],
        k.shape[2],
        q.shape[0],
        *k.stride()[:3],
        *v.stride()[:3],
        table.stride(0),
        k.shape[1],
        scale,
        bm,
        num_warps=warps,
        num_stages=1,
        enable_backend_opt=True,
    )
    return launch_decode_exceptions(q, k, v, out, lse, flags, cuq, usedk, table, scale)
