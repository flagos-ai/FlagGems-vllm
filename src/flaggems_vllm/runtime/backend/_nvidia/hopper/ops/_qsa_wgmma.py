# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
"""SM90 single-buffer K and V, sparse 16-byte asynchronous transfers and WGMMA."""
import torch
import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language._layouts import (
    BlockedLayout,
    NVMMADistributedLayout,
    NVMMASharedLayout,
    SliceLayout,
)
from triton.experimental.gluon.language.nvidia.ampere import async_copy as cp
from triton.experimental.gluon.language.nvidia.hopper import (
    fence_async_shared,
    warpgroup_mma,
    warpgroup_mma_wait,
)

from ._qsa_merge import qsa_splitk_merge

# Gluon renamed the CTA-wide barrier between supported toolchain versions.
_cta_barrier = gl.barrier if hasattr(gl, "barrier") else gl.thread_barrier


@gluon.jit
def _resolve(
    INDICES,
    T,
    req,
    row,
    col,
    count,
    SI: gl.constexpr,
    ST,
    PS: gl.constexpr,
    TW,
    NR,
    NP: gl.constexpr,
):
    token = gl.load(INDICES + row * SI + col, col < count, -1)
    page = gl.maximum(token, 0) // PS
    good = (token >= 0) & (req >= 0) & (req < NR) & (page < TW)
    physical = gl.load(T + gl.maximum(req, 0) * ST + page, good, -1)
    return (
        gl.maximum(physical, 0).to(gl.int64),
        gl.maximum(token, 0) % PS,
        good & (physical >= 0) & (physical < NP),
    )


@gluon.jit
def _logical_tiles(x, HEAD_TILE: gl.constexpr = 16):
    # Keep the low and high 32 packed keys in the native reduction layout.
    frag: gl.constexpr = NVMMADistributedLayout([2, 0], [4, 1], [16, 8])
    native = gl.convert_layout(gl.permute(x, (1, 0)), frag)
    pairs = gl.permute(gl.reshape(native, (HEAD_TILE, 2, 32)), (0, 2, 1))
    if HEAD_TILE == 8:
        # Keep the final pair dimension in one register thread. This
        # form has a canonical SliceLayout for the two half-tile results.
        split_layout: gl.constexpr = BlockedLayout(
            [1, 2, 2], [8, 4, 1], [4, 1, 1], [2, 1, 0]
        )
        pairs = gl.convert_layout(pairs, split_layout)
    low, high = gl.split(pairs)
    return gl.convert_layout(low, frag), gl.convert_layout(high, frag)


@gluon.jit
def _online_tile(score, valid, m, normalizer):
    next_max = gl.maximum(m, gl.max(score, 1))
    alpha = gl.exp2(m - next_max)
    p = gl.where(valid, gl.exp2(score - next_max[:, None]), 0.0)
    normalizer = normalizer * alpha + gl.sum(p, 1)
    return next_max, normalizer, alpha, p.to(gl.bfloat16)


@gluon.jit(do_not_specialize=["ST", "TW", "NR"])
def _group_p(
    Q,
    K,
    V,
    INDICES,
    T,
    R,
    G,
    OUT,
    scale,
    SQ: gl.constexpr,
    SH: gl.constexpr,
    SKP: gl.constexpr,
    SKT: gl.constexpr,
    SVP: gl.constexpr,
    SVT: gl.constexpr,
    SI: gl.constexpr,
    ST,
    SG: gl.constexpr,
    SGH: gl.constexpr,
    SO: gl.constexpr,
    SOH: gl.constexpr,
    PS: gl.constexpr,
    TW,
    NR,
    NP: gl.constexpr,
    WIDTH: gl.constexpr,
    GQ: gl.constexpr,
    KGH: gl.constexpr,
    VGH: gl.constexpr,
    COUNT_TILE: gl.constexpr,
):
    load_layout: gl.constexpr = BlockedLayout([1, 8], [1, 32], [4, 1], [1, 0])
    HEAD_TILE: gl.constexpr = 8 if GQ <= 8 else 16
    mma: gl.constexpr = NVMMADistributedLayout([3, 0], [4, 1], [16, HEAD_TILE, 16])
    native: gl.constexpr = NVMMADistributedLayout([2, 0], [4, 1], [16, 8])
    wide: gl.constexpr = NVMMASharedLayout(128, 16)
    narrow: gl.constexpr = NVMMASharedLayout(0 if HEAD_TILE == 8 else 32, 16)
    mh_layout: gl.constexpr = SliceLayout(0, mma)
    group = gl.program_id(1)
    Q = Q + group * GQ * SH
    G = G + group * GQ * SGH
    OUT = OUT + group * GQ * SOH
    K = K + group * KGH
    V = V + group * VGH
    row = gl.program_id(0)
    h = gl.arange(0, HEAD_TILE, layout=gl.constexpr(SliceLayout(1, load_layout)))
    d = gl.arange(0, 256, layout=gl.constexpr(SliceLayout(0, load_layout)))
    n = gl.arange(0, 64, layout=gl.constexpr(SliceLayout(1, load_layout)))
    q = gl.load(Q + row * SQ + h[:, None] * SH + d[None, :], h[:, None] < GQ, 0.0)
    qs = gl.allocate_shared_memory(gl.bfloat16, [HEAD_TILE, 256], wide, q)
    fence_async_shared()
    ks = gl.allocate_shared_memory(gl.bfloat16, [64, 256], wide)
    vs = gl.allocate_shared_memory(gl.bfloat16, [64, 256], wide)
    probs = gl.allocate_shared_memory(gl.bfloat16, [32, HEAD_TILE], narrow)
    req = gl.load(R + row)
    count = gl.minimum(gl.maximum(gl.load(INDICES + row * SI + WIDTH), 0), WIDTH)
    # The native count limits the number of tiles. The packed sentinel
    # determines whether a column within the final logical tile is valid.
    packed_end = gl.minimum(gl.cdiv(count, COUNT_TILE) * COUNT_TILE, WIDTH)
    page, off, valid = _resolve(
        INDICES, T, req, row, n, packed_end, SI, ST, PS, TW, NR, NP
    )
    cp.async_copy_global_to_shared(
        ks,
        K + (page * SKP + off * SKT)[:, None] + d[None, :],
        valid[:, None],
        cache_modifier=".cg",
    )
    cp.commit_group()
    cp.async_copy_global_to_shared(
        vs,
        V + (page * SVP + off * SVT)[:, None] + d[None, :],
        valid[:, None],
        cache_modifier=".cg",
    )
    cp.commit_group()
    m = gl.full(
        (HEAD_TILE,), -1.0e20, gl.float32, layout=gl.constexpr(SliceLayout(1, native))
    )
    normalizer = gl.full(
        (HEAD_TILE,), 0.0, gl.float32, layout=gl.constexpr(SliceLayout(1, native))
    )
    acc = gl.full((256, HEAD_TILE), 0.0, gl.float32, layout=mma)
    for start in range(0, packed_end, 64):
        cp.wait_group(1)
        _cta_barrier()
        qk = warpgroup_mma(
            ks,
            qs.permute((1, 0)),
            gl.full((64, HEAD_TILE), 0.0, gl.float32, layout=mma),
            use_acc=False,
            is_async=True,
        )
        npg, noff, ngood = _resolve(
            INDICES, T, req, row, start + 64 + n, packed_end, SI, ST, PS, TW, NR, NP
        )
        score = warpgroup_mma_wait(0, [qk])
        _cta_barrier()
        cp.async_copy_global_to_shared(
            ks,
            K + (npg * SKP + noff * SKT)[:, None] + d[None, :],
            ngood[:, None],
            cache_modifier=".cg",
        )
        cp.commit_group()

        valid_m = gl.convert_layout(valid, gl.constexpr(SliceLayout(1, mma)))
        score = gl.where(
            valid_m[:, None], score * (scale * 1.4426950408889634), -1.0e20
        )
        s0, s1 = _logical_tiles(score, HEAD_TILE)
        full_mask = (
            gl.full((64, HEAD_TILE), False, gl.int1, layout=mma) | valid_m[:, None]
        )
        v0, v1 = _logical_tiles(full_mask, HEAD_TILE)
        m, normalizer, alpha, p = _online_tile(s0, v0, m, normalizer)
        probs.store(gl.permute(p, (1, 0)))
        fence_async_shared()
        cp.wait_group(1)
        _cta_barrier()
        a = gl.convert_layout(alpha, mh_layout)
        pv = warpgroup_mma(
            vs.slice(0, 32).permute((1, 0)), probs, acc * a[None, :], is_async=True
        )
        acc = warpgroup_mma_wait(0, [pv])
        if start + 32 < packed_end:
            m, normalizer, alpha, p = _online_tile(s1, v1, m, normalizer)
            probs.store(gl.permute(p, (1, 0)))
            fence_async_shared()
            a = gl.convert_layout(alpha, mh_layout)
            pv = warpgroup_mma(
                vs.slice(32, 32).permute((1, 0)), probs, acc * a[None, :], is_async=True
            )
            acc = warpgroup_mma_wait(0, [pv])
        _cta_barrier()
        cp.async_copy_global_to_shared(
            vs,
            V + (npg * SVP + noff * SVT)[:, None] + d[None, :],
            ngood[:, None],
            cache_modifier=".cg",
        )
        cp.commit_group()
        valid = ngood
    cp.wait_group(0)

    denom = gl.convert_layout(normalizer, mh_layout)
    normalized = (acc * (1.0 / gl.maximum(denom, 1.0e-20))[None, :]).to(gl.bfloat16)
    attn = gl.convert_layout(gl.permute(normalized, (1, 0)), load_layout)
    gate = gl.load(
        G + row * SG + h[:, None] * SGH + d[None, :], h[:, None] < GQ, 0.0
    ).to(gl.float32)
    gl.store(
        OUT + row * SO + h[:, None] * SOH + d[None, :],
        attn.to(gl.float32) * (1.0 / (1.0 + gl.exp(-gate))),
        h[:, None] < GQ,
    )


@gluon.jit(do_not_specialize=["ST", "TW", "NR"])
def _group_d(
    Q,
    K,
    V,
    INDICES,
    T,
    R,
    G,
    OUT,
    LSE,
    scale,
    SQ: gl.constexpr,
    SH: gl.constexpr,
    SKP: gl.constexpr,
    SKT: gl.constexpr,
    SVP: gl.constexpr,
    SVT: gl.constexpr,
    SI: gl.constexpr,
    ST,
    SG: gl.constexpr,
    SGH: gl.constexpr,
    SO: gl.constexpr,
    SOH: gl.constexpr,
    PS: gl.constexpr,
    TW,
    NR,
    NP: gl.constexpr,
    WIDTH: gl.constexpr,
    ROWS: gl.constexpr,
    SPLITS: gl.constexpr,
    GQ: gl.constexpr,
    HQ: gl.constexpr,
    KGH: gl.constexpr,
    VGH: gl.constexpr,
    REDUCE_KEYS: gl.constexpr,
    COUNT_TILE: gl.constexpr,
):
    load_layout: gl.constexpr = BlockedLayout([1, 8], [1, 32], [4, 1], [1, 0])
    mma: gl.constexpr = NVMMADistributedLayout([3, 0], [4, 1], [16, 16, 16])
    wide: gl.constexpr = NVMMASharedLayout(128, 16)
    narrow: gl.constexpr = NVMMASharedLayout(32, 16)
    group = gl.program_id(1)
    Q = Q + group * GQ * SH
    K = K + group * KGH
    V = V + group * VGH
    row = gl.program_id(0)
    h = gl.arange(0, 16, layout=gl.constexpr(SliceLayout(1, load_layout)))
    d = gl.arange(0, 256, layout=gl.constexpr(SliceLayout(0, load_layout)))
    n = gl.arange(0, 64, layout=gl.constexpr(SliceLayout(1, load_layout)))
    q = gl.load(Q + row * SQ + h[:, None] * SH + d[None, :], h[:, None] < GQ, 0.0)
    qs = gl.allocate_shared_memory(gl.bfloat16, [16, 256], wide, q)
    fence_async_shared()
    ks = gl.allocate_shared_memory(gl.bfloat16, [64, 256], wide)
    vs = gl.allocate_shared_memory(gl.bfloat16, [64, 256], wide)
    probs = gl.allocate_shared_memory(gl.bfloat16, [REDUCE_KEYS, 16], narrow)
    if REDUCE_KEYS == 64:
        # Native SM90 places two warps over the key axis. Preserve that sum tree.
        frag: gl.constexpr = NVMMADistributedLayout([2, 0], [2, 2], [16, 8])
    else:
        frag: gl.constexpr = NVMMADistributedLayout([2, 0], [4, 1], [16, 8])
    hh: gl.constexpr = SliceLayout(0, mma)
    req = gl.load(R + row)
    count = gl.minimum(gl.maximum(gl.load(INDICES + row * SI + WIDTH), 0), WIDTH)
    packed_end = gl.minimum(gl.cdiv(count, COUNT_TILE) * COUNT_TILE, WIDTH)
    pair = gl.program_id(2)
    parts: gl.constexpr = 64 // REDUCE_KEYS
    tile_stride: gl.constexpr = REDUCE_KEYS * SPLITS
    # A 128-column policy tile belongs to one split and spans two WGMMA tiles.
    start = pair * (128 if COUNT_TILE == 128 else 64)
    page, off, valid = _resolve(
        INDICES, T, req, row, start + n, packed_end, SI, ST, PS, TW, NR, NP
    )
    cp.async_copy_global_to_shared(
        ks,
        K + (page * SKP + off * SKT)[:, None] + d[None, :],
        valid[:, None],
        cache_modifier=".cg",
    )
    cp.commit_group()
    cp.async_copy_global_to_shared(
        vs,
        V + (page * SVP + off * SVT)[:, None] + d[None, :],
        valid[:, None],
        cache_modifier=".cg",
    )
    cp.commit_group()
    m0 = gl.full((16,), -1.0e20, gl.float32, layout=gl.constexpr(SliceLayout(1, frag)))
    l0 = gl.full((16,), 0.0, gl.float32, layout=gl.constexpr(SliceLayout(1, frag)))
    m1 = m0
    l1 = l0
    acc0 = gl.full((256, 16), 0.0, gl.float32, layout=mma)
    acc1 = acc0
    while start < packed_end:
        if COUNT_TILE == 128:
            next_start = start + gl.where((start % 128) == 0, 64, 128 * SPLITS - 64)
        else:
            next_start = start + tile_stride
        cp.wait_group(1)
        _cta_barrier()
        qk = warpgroup_mma(
            ks,
            qs.permute((1, 0)),
            gl.full((64, 16), 0.0, gl.float32, layout=mma),
            use_acc=False,
            is_async=True,
        )
        npg, noff, ngood = _resolve(
            INDICES,
            T,
            req,
            row,
            next_start + n,
            packed_end,
            SI,
            ST,
            PS,
            TW,
            NR,
            NP,
        )
        score = warpgroup_mma_wait(0, [qk])
        _cta_barrier()
        next_valid = next_start < packed_end
        if next_valid:
            cp.async_copy_global_to_shared(
                ks,
                K + (npg * SKP + noff * SKT)[:, None] + d[None, :],
                ngood[:, None],
                cache_modifier=".cg",
            )
            cp.commit_group()

        valid_m = gl.convert_layout(valid, gl.constexpr(SliceLayout(1, mma)))
        score = gl.where(
            valid_m[:, None], score * (scale * 1.4426950408889634), -1.0e20
        )
        full_mask = gl.full((64, 16), False, gl.int1, layout=mma) | valid_m[:, None]
        if REDUCE_KEYS == 32:
            s0, s1 = _logical_tiles(score)
            v0, v1 = _logical_tiles(full_mask)
        else:
            s0 = gl.convert_layout(gl.permute(score, (1, 0)), frag)
            v0 = gl.convert_layout(gl.permute(full_mask, (1, 0)), frag)
        m0, l0, alpha, p = _online_tile(s0, v0, m0, l0)
        probs.store(gl.permute(p, (1, 0)))
        fence_async_shared()
        if next_valid:
            cp.wait_group(1)
        else:
            cp.wait_group(0)
        _cta_barrier()
        a0 = gl.convert_layout(alpha, hh)
        if REDUCE_KEYS == 32:
            v0_shared = vs.slice(0, 32).permute((1, 0))
        else:
            v0_shared = vs.permute((1, 0))
        pv = warpgroup_mma(v0_shared, probs, acc0 * a0[None, :], is_async=True)
        acc0 = warpgroup_mma_wait(0, [pv])
        if REDUCE_KEYS == 32:
            if pair * 2 + 1 < SPLITS and start + 32 < packed_end:
                m1, l1, alpha, p = _online_tile(s1, v1, m1, l1)
                probs.store(gl.permute(p, (1, 0)))
                fence_async_shared()
                a1 = gl.convert_layout(alpha, hh)
                pv = warpgroup_mma(
                    vs.slice(32, 32).permute((1, 0)),
                    probs,
                    acc1 * a1[None, :],
                    is_async=True,
                )
                acc1 = warpgroup_mma_wait(0, [pv])
        _cta_barrier()
        if next_valid:
            cp.async_copy_global_to_shared(
                vs,
                V + (npg * SVP + noff * SVT)[:, None] + d[None, :],
                ngood[:, None],
                cache_modifier=".cg",
            )
            cp.commit_group()
        valid = ngood
        start = next_start
    cp.wait_group(0)
    for part in gl.static_range(parts):
        split = pair * parts + part
        if split < SPLITS:
            if part == 0:
                normalizer, m, acc = l0, m0, acc0
            else:
                normalizer, m, acc = l1, m1, acc1
            denom = gl.convert_layout(normalizer, hh)
            logsum = gl.where(
                normalizer > 0,
                m + gl.log2(gl.maximum(normalizer, 1.0e-20)),
                -float("inf"),
            )
            output = acc * (1.0 / gl.maximum(denom, 1.0e-20))[None, :]
            attn = gl.convert_layout(gl.permute(output, (1, 0)), load_layout)
            offset = (split * ROWS + row).to(gl.int64)
            gl.store(
                OUT + (offset * HQ + group * GQ) * 256 + h[:, None] * 256 + d[None, :],
                attn,
                h[:, None] < GQ,
            )
            hv = gl.arange(0, 16, layout=hh)
            gl.store(
                LSE + offset * HQ + group * GQ + hv,
                gl.convert_layout(logsum, hh),
                hv < GQ,
            )


def run(q, k, v, indices, table, requests, gate, out, splits, count_tile):
    rows, heads, dim = q.shape
    kv_heads = k.shape[2]
    group = heads // kv_heads
    layout = (
        *q.stride()[:2],
        *k.stride()[:2],
        *v.stride()[:2],
        indices.stride(0),
        table.stride(0),
        *gate.stride()[:2],
        *out.stride()[:2],
        k.shape[1],
        table.shape[1],
        table.shape[0],
        k.shape[0],
        indices.shape[1] - 1,
    )
    if splits == 1:
        _group_p[(rows, kv_heads)](
            q,
            k,
            v,
            indices,
            table,
            requests,
            gate,
            out,
            dim**-0.5,
            *layout,
            group,
            k.stride(2),
            v.stride(2),
            count_tile,
            num_warps=4,
        )
        return out
    partial = torch.empty(
        (splits, rows, heads, dim), dtype=torch.float32, device=q.device
    )
    lse = torch.empty((splits, rows, heads), dtype=torch.float32, device=q.device)
    reduce_keys = min(count_tile, 64)
    pairs = triton.cdiv(splits, 64 // reduce_keys)
    _group_d[(rows, kv_heads, pairs)](
        q,
        k,
        v,
        indices,
        table,
        requests,
        gate,
        partial,
        lse,
        dim**-0.5,
        *layout,
        rows,
        splits,
        group,
        heads,
        k.stride(2),
        v.stride(2),
        reduce_keys,
        count_tile,
        num_warps=4,
    )
    qsa_splitk_merge(partial, lse, out, gate)
    return out
