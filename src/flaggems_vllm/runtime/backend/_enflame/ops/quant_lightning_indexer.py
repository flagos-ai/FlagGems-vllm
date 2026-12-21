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

# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 BAAI. All rights reserved.
# Adapted from vllm-plugin-FL quant_lightning_indexer.py.
"""Paged C4 index scores and logical TopK, entirely in Triton.

Only the [tokens, candidate capacity] score matrix is materialized. Cache page
strides and metadata use int64 addresses, including before masked loads.
"""

import torch
import triton
import triton.language as tl

_GRID_CORES = 24


@triton.jit
def _metadata(
    BT,
    R,
    POS,
    LEN,
    t,
    j,
    NR: tl.constexpr,
    NL: tl.constexpr,
    NC: tl.constexpr,
    BS: tl.constexpr,
    NP: tl.constexpr,
    B0: tl.constexpr,
    B1: tl.constexpr,
    R0: tl.constexpr,
    P0: tl.constexpr,
    L0: tl.constexpr,
):
    req = tl.load(R + t * R0).to(tl.int64)
    pos = tl.load(POS + t * P0).to(tl.int64)
    ok = (req >= 0) & (req < NR) & (req < NL) & (pos >= 0)
    safe_req = tl.where(ok, req, 0)
    length = tl.load(LEN + safe_req * L0, mask=ok, other=0).to(tl.int64)
    limit = pos // 4 + (pos % 4 == 3).to(tl.int64)
    valid = ok & (j < tl.minimum(limit, length)) & (j < NC * BS)
    page = tl.load(
        BT + (safe_req * B0 + (j // BS).to(tl.int64) * B1),
        mask=valid,
        other=-1,
    ).to(tl.int64)
    valid = valid & (page >= 0) & (page < NP)
    return tl.where(valid, page, 0), valid


@triton.jit
def _score(
    Q,
    K,
    W,
    BT,
    R,
    POS,
    LEN,
    QS,
    KS,
    S,
    T: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    CAP: tl.constexpr,
    NR: tl.constexpr,
    NL: tl.constexpr,
    NC: tl.constexpr,
    BS: tl.constexpr,
    NP: tl.constexpr,
    NSP: tl.constexpr,
    Q0: tl.constexpr,
    Q1: tl.constexpr,
    Q2: tl.constexpr,
    K0: tl.constexpr,
    K1: tl.constexpr,
    K2: tl.constexpr,
    W0: tl.constexpr,
    W1: tl.constexpr,
    S0: tl.constexpr,
    S1: tl.constexpr,
    B0: tl.constexpr,
    B1: tl.constexpr,
    R0: tl.constexpr,
    P0: tl.constexpr,
    L0: tl.constexpr,
    QS0: tl.constexpr,
    QS1: tl.constexpr,
    QUANT: tl.constexpr,
    HAS_QS: tl.constexpr,
    HAS_KS: tl.constexpr,
    BH: tl.constexpr,
    BN: tl.constexpr,
    BD: tl.constexpr,
):
    tiles: tl.constexpr = triton.cdiv(CAP, BN)
    for work in range(tl.program_id(0), T * tiles, tl.num_programs(0)):
        t = (work // tiles).to(tl.int64)
        tile = work % tiles
        j = tile * BN + tl.arange(0, BN)
        fast: tl.constexpr = (
            QUANT
            and D > 0
            and D <= 128
            and BS >= BN
            and BS % BN == 0
            and K2 == 1
            and Q2 == 1
            and Q1 >= D
            and K1 >= D
            and BS <= 2**31
            and (BS - 1) * K1 + (D - 1) * K2 < 2**31
            and (BH - 1) * Q1 + (BD - 1) * Q2 < 2**31
            and NP > 0
        )
        if fast:
            j0 = tile * BN
            pp0, valid0 = _metadata(
                BT, R, POS, LEN, t, j0, NR, NL, NC, BS, NP, B0, B1, R0, P0, L0
            )
            valid0 = valid0 & ((pp0 < NSP) if HAS_KS else True)
            pp0 = tl.where(valid0, pp0, 0)
        page, valid = _metadata(
            BT, R, POS, LEN, t, j, NR, NL, NC, BS, NP, B0, B1, R0, P0, L0
        )
        valid = valid & ((page < NSP) if HAS_KS else True)
        page = tl.where(valid, page, 0)
        h = tl.arange(0, BH).to(tl.int64)
        d = tl.arange(0, BD).to(tl.int64)
        if fast:
            row = ((j0 % BS) + tl.arange(0, BN)).to(tl.int64)
            off = pp0 * K0 + row[:, None] * K1 + d[None, :] * K2
            k = tl.load(K + off, mask=(d[None, :] < D), other=0)
            q = tl.load(
                Q + (t * Q0 + h[:, None] * Q1 + d[None, :] * Q2),
                mask=(h[:, None] < H) & (d[None, :] < D),
                other=0,
            )
            dots = tl.dot(q, tl.trans(k)).to(tl.float32)
        elif QUANT:
            acc = tl.zeros((BH, BN), tl.int32)
            for start in range(triton.cdiv(D, 32)):
                ds = start * 32 + tl.arange(0, 32)
                if Q2 == 1:
                    q = tl.load(
                        Q + (t * Q0 + h[:, None] * Q1 + ds[None, :].to(tl.int64) * Q2),
                        mask=(h[:, None] < H) & (ds[None, :] < D),
                        other=0,
                    )
                else:
                    q_flat = tl.arange(0, BH * 32)
                    q_head = (q_flat // 32).to(tl.int64)
                    q_col = (start * 32 + q_flat % 32).to(tl.int64)
                    q = tl.load(
                        Q + (t * Q0 + q_head * Q1 + q_col * Q2),
                        mask=(q_head < H) & (q_col < D),
                        other=0,
                    ).reshape(BH, 32)
                f = tl.arange(0, BN * 32)
                jj = tile * BN + f // 32
                pp, vv = _metadata(
                    BT, R, POS, LEN, t, jj, NR, NL, NC, BS, NP, B0, B1, R0, P0, L0
                )
                vv = vv & ((pp < NSP) if HAS_KS else True)
                pp = tl.where(vv, pp, 0)
                dd = (start * 32 + f % 32).to(tl.int64)
                off = pp * K0 + tl.where(vv, jj % BS, 0).to(tl.int64) * K1 + dd * K2
                k = tl.load(K + off, mask=vv & (dd < D), other=0).reshape(BN, 32)
                acc += tl.dot(q, tl.trans(k))
            dots = acc.to(tl.float32)
        else:
            dots = tl.full((BH, BN), 0, tl.float32)
            for d_idx in range(D):
                q = tl.load(
                    Q + (t * Q0 + h * Q1 + d_idx * Q2),
                    h < H,
                    other=0,
                ).to(tl.float32)
                off = (
                    page * K0
                    + tl.where(valid, j % BS, 0).to(tl.int64) * K1
                    + d_idx * K2
                )
                k = tl.load(K + off, valid, other=0).to(tl.float32)
                dots = dots + q[:, None] * k[None, :]
        if HAS_QS:
            qs = tl.load(QS + t * QS0 + h * QS1, h < H, other=0).to(tl.float32)
            dots = dots * qs[:, None]
        if HAS_KS:
            ks = tl.load(
                KS + (page * S0 + tl.where(valid, j % BS, 0).to(tl.int64) * S1),
                valid,
                other=0,
            ).to(tl.float32)
            dots = dots * ks[None, :]
        weight = tl.load(W + t * W0 + h * W1, h < H, other=0).to(tl.float32)
        activated = tl.maximum(dots, 0, propagate_nan=tl.PropagateNan.ALL)
        scores = tl.sum(activated * weight[:, None], axis=0)
        tl.store(S + t * CAP + j, tl.where(valid, scores, -float("inf")), j < CAP)


@triton.jit(do_not_specialize=["CAP", "NS", "START"])
def _sort_segments(S, V, INDEX, CAP, P: tl.constexpr, NS, START):
    work = tl.program_id(0).to(tl.int64) + START
    t, seg = work // NS, work % NS
    TILE: tl.constexpr = 64 if P >= 64 else P
    NT: tl.constexpr = P // TILE
    in_base = t * CAP + seg * P
    out_base = (t * NS + seg) * P
    r = tl.arange(0, TILE)
    for a in range(NT):
        pa = a * TILE + r
        va_raw = tl.load(
            S + in_base + pa, mask=(seg * P + pa) < CAP, other=-float("inf")
        )
        fin_a = (va_raw - va_raw) == 0.0
        va = tl.where(fin_a, va_raw, -float("inf"))
        ia = tl.where(fin_a, seg * P + pa, 2147483647).to(tl.int32)
        rank = tl.zeros((TILE,), tl.int32)
        for b in range(NT):
            pb = b * TILE + r
            vb_raw = tl.load(
                S + in_base + pb, mask=(seg * P + pb) < CAP, other=-float("inf")
            )
            fin_b = (vb_raw - vb_raw) == 0.0
            vb = tl.where(fin_b, vb_raw, -float("inf"))
            ib = tl.where(fin_b, seg * P + pb, 2147483647).to(tl.int32)
            better = (vb[None, :] > va[:, None]) | (
                (vb[None, :] == va[:, None])
                & (
                    (ib[None, :] < ia[:, None])
                    | ((ib[None, :] == ia[:, None]) & (pb[None, :] < pa[:, None]))
                )
            )
            rank += tl.sum(better.to(tl.int32), axis=1)
        tl.store(V + out_base + rank, va)
        tl.store(INDEX + out_base + rank, ia)


@triton.jit(do_not_specialize=["NS", "OS", "START"])
def _merge(V, INDEX, OV, OI, P: tl.constexpr, NS, OS, START):
    work = tl.program_id(0).to(tl.int64) + START
    t, seg = work // OS, work % OS
    TILE: tl.constexpr = 64 if P >= 64 else P
    NT: tl.constexpr = (2 * P) // TILE
    in_base = t * NS * P + seg * 2 * P
    out_base = (t * OS + seg) * P
    src_limit = NS * P
    r = tl.arange(0, TILE)
    for a in range(NT):
        pa = a * TILE + r
        sa = seg * 2 * P + pa
        va = tl.load(V + in_base + pa, mask=sa < src_limit, other=-float("inf"))
        ia = tl.load(INDEX + in_base + pa, mask=sa < src_limit, other=2147483647).to(
            tl.int32
        )
        rank = tl.zeros((TILE,), tl.int32)
        for b in range(NT):
            pb = b * TILE + r
            sb = seg * 2 * P + pb
            vb = tl.load(V + in_base + pb, mask=sb < src_limit, other=-float("inf"))
            ib = tl.load(
                INDEX + in_base + pb, mask=sb < src_limit, other=2147483647
            ).to(tl.int32)
            better = (vb[None, :] > va[:, None]) | (
                (vb[None, :] == va[:, None])
                & (
                    (ib[None, :] < ia[:, None])
                    | ((ib[None, :] == ia[:, None]) & (pb[None, :] < pa[:, None]))
                )
            )
            rank += tl.sum(better.to(tl.int32), axis=1)
        keep = rank < P
        tl.store(OV + out_base + rank, va, mask=keep)
        tl.store(OI + out_base + rank, ia, mask=keep)


@triton.jit(do_not_specialize=["TOP", "START"])
def _output(V, INDEX, OUT, TOP, P: tl.constexpr, B: tl.constexpr, START):
    tiles = (TOP + B - 1) // B
    work = tl.program_id(0).to(tl.int64) + START
    t, tile = work // tiles, work % tiles
    r = tile * B + tl.arange(0, B)
    v = tl.load(V + t * P + r, r < P, other=-float("inf"))
    i = tl.load(INDEX + t * P + r, r < P, other=-1)
    tl.store(
        OUT + t * TOP + r,
        tl.where((v - v) == 0.0, i, -1),
        r < TOP,
    )


def _launch_chunks(kernel, work, *args):
    for start in range(0, work, 65535):
        kernel[(min(65535, work - start),)](*args, start)


def _indexer_scores(
    query,
    key_cache,
    weights,
    block_table,
    request_ids,
    positions,
    key_lengths,
    query_scale=None,
    key_scale_cache=None,
):
    """Private score seam for independent high precision operator diagnostics."""
    t, h, d = query.shape
    cap = block_table.shape[1] * key_cache.shape[1]
    scores = torch.empty((t, cap), dtype=torch.float32, device=query.device)
    if t and cap:
        tasks = t * triton.cdiv(cap, 32)
        _score[(min(_GRID_CORES, tasks),)](
            query,
            key_cache,
            weights,
            block_table,
            request_ids,
            positions,
            key_lengths,
            query_scale if query_scale is not None else query,
            key_scale_cache if key_scale_cache is not None else key_cache,
            scores,
            t,
            h,
            d,
            cap,
            block_table.shape[0],
            key_lengths.numel(),
            block_table.shape[1],
            key_cache.shape[1],
            key_cache.shape[0],
            (
                key_scale_cache.shape[0]
                if key_scale_cache is not None
                else key_cache.shape[0]
            ),
            *query.stride(),
            *key_cache.stride(),
            *weights.stride(),
            *(key_scale_cache.stride()[:2] if key_scale_cache is not None else (0, 0)),
            *block_table.stride(),
            request_ids.stride(0),
            positions.stride(0),
            key_lengths.stride(0),
            *(
                (h * query_scale.stride(0), query_scale.stride(0))
                if query_scale is not None and query_scale.ndim == 1
                else query_scale.stride()[:2] if query_scale is not None else (0, 0)
            ),
            query.dtype == torch.int8
            and key_cache.dtype == torch.int8
            and d * 16384 < 2**31,
            query_scale is not None,
            key_scale_cache is not None,
            max(16, triton.next_power_of_2(h)),
            32,
            max(32, triton.next_power_of_2(d)),
        )
    return scores


def quant_lightning_indexer(
    query,
    key_cache,
    weights,
    block_table,
    request_ids,
    positions,
    key_lengths,
    topk,
    compress_ratio=4,
    query_scale=None,
    key_scale_cache=None,
):
    """Return logical C4 candidate IDs, sorted by score then ascending ID.

    Queries/keys accept INT8, FP16, BF16 or FP32 (including mixed dtypes).
    INT8 requires per-query/head and per-key/row multiplicative scales.
    Device-resident request IDs, positions, lengths and block tables are read
    on every call/replay. Invalid metadata and non-finite scores are excluded;
    missing ranks are padded with -1. At most 512 candidates may be selected
    per token. Wider outputs are supported when the extra ranks are padding.
    Inputs are read-only; output and scratch are independent per-call
    allocations. This forward-only API does not manage graph lifetime.
    """
    if compress_ratio != 4 or topk < 1:
        raise ValueError("The compressed indexer requires C4 and positive topk")
    if query.ndim != 3 or weights.shape != query.shape[:2]:
        raise ValueError(
            "Expected [tokens, heads, dim] queries and [tokens, heads] weights"
        )
    if key_cache.ndim != 3 or key_cache.shape[2] != query.shape[2]:
        raise ValueError("Expected paged keys [pages, block, query dim]")
    if query.shape[1] < 1 or query.shape[2] < 1:
        raise ValueError("Query head count and dimension must be positive")
    if key_cache.shape[1] < 1:
        raise ValueError("Key cache block width must be positive")
    if block_table.ndim != 2:
        raise ValueError("Expected a request block table matrix")
    if any(
        x.ndim != 1 or x.numel() != query.shape[0] for x in (request_ids, positions)
    ):
        raise ValueError("Expected request and position vectors")
    if key_lengths.ndim != 1:
        raise ValueError("Expected key lengths vector")
    metadata = (block_table, request_ids, positions, key_lengths)
    if any(x.dtype not in (torch.int32, torch.int64) for x in metadata):
        raise ValueError("Indexer metadata must be INT32 or INT64")
    tensors = (key_cache, weights, *metadata)
    tensors += tuple(x for x in (query_scale, key_scale_cache) if x is not None)
    if query.device.type != "gcu":
        raise ValueError("Indexer requires an Ascend NPU query device")
    if any(x.device != query.device for x in tensors):
        raise ValueError("All indexer tensors must be on the query device")
    supported = (torch.int8, torch.float16, torch.bfloat16, torch.float32)
    if query.dtype not in supported or key_cache.dtype not in supported:
        raise ValueError("Expected INT8 or floating point query/key tensors")
    floating = (torch.float16, torch.bfloat16, torch.float32)
    if weights.dtype not in floating:
        raise ValueError("Indexer weights must be FP16, BF16 or FP32")
    if any(
        x.dtype not in floating for x in (query_scale, key_scale_cache) if x is not None
    ):
        raise ValueError("Indexer scales must be FP16, BF16 or FP32")
    if query.dtype == torch.int8 and query_scale is None:
        raise ValueError("INT8 queries require per-token/head scales")
    if key_cache.dtype == torch.int8 and key_scale_cache is None:
        raise ValueError("INT8 keys require per-row scales")
    if query_scale is not None and query_scale.shape not in (
        (query.shape[0] * query.shape[1],),
        query.shape[:2],
        (*query.shape[:2], 1),
    ):
        raise ValueError("Expected per-token/head query scales")
    if key_scale_cache is not None and (
        key_scale_cache.ndim != 3
        or key_scale_cache.shape[1:] != (key_cache.shape[1], 1)
    ):
        raise ValueError("Expected paged per-row key scales")
    cap = block_table.shape[1] * key_cache.shape[1]
    if cap > 2**31 - 1:
        raise ValueError("Logical candidate IDs must fit in INT32")
    if min(topk, cap) > 512:
        raise ValueError("Indexer supports selecting at most 512 candidates per token")
    t = query.shape[0]
    out = torch.empty((t, topk), dtype=torch.int32, device=query.device)
    if not t:
        return out
    scores = _indexer_scores(
        query,
        key_cache,
        weights,
        block_table,
        request_ids,
        positions,
        key_lengths,
        query_scale,
        key_scale_cache,
    )
    p = triton.next_power_of_2(min(max(topk, 32), max(cap, 1)))
    ns = max(1, triton.cdiv(cap, p))
    values = torch.empty((t, ns, p), dtype=torch.float32, device=query.device)
    indices = torch.empty((t, ns, p), dtype=torch.int32, device=query.device)
    _launch_chunks(_sort_segments, t * ns, scores, values, indices, cap, p, ns)
    while ns > 1:
        os = triton.cdiv(ns, 2)
        nv = torch.empty((t, os, p), dtype=torch.float32, device=query.device)
        ni = torch.empty((t, os, p), dtype=torch.int32, device=query.device)
        _launch_chunks(_merge, t * os, values, indices, nv, ni, p, ns, os)
        values, indices, ns = nv, ni, os
    _launch_chunks(
        _output, t * triton.cdiv(topk, 256), values, indices, out, topk, p, 256
    )
    return out


__all__ = ["quant_lightning_indexer"]
