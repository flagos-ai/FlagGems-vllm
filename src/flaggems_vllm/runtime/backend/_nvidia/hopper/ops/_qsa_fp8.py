# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
"""Read selected FP8 K/V rows directly from Hopper's paged cache."""

import logging

import torch
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language._layouts import (
    BlockedLayout,
    DotOperandLayout,
    NVMMADistributedLayout,
    SliceLayout,
    SwizzledSharedLayout,
)
from triton.experimental.gluon.language.nvidia.ampere import async_copy, mma_v2

from ._qsa_merge import qsa_splitk_merge
from ._qsa_wgmma import _cta_barrier, _resolve

logger = logging.getLogger(__name__)


@gluon.jit
def _copy_panel(
    K,
    V,
    INDICES,
    TABLE,
    k_mem,
    v_mem,
    row,
    request,
    kv,
    tile,
    count,
    IS: gl.constexpr,
    TS,
    TW,
    NR,
    PAGE: gl.constexpr,
    PAGES: gl.constexpr,
    KB: gl.constexpr,
    KT: gl.constexpr,
    KH: gl.constexpr,
    VB: gl.constexpr,
    VT: gl.constexpr,
    VH: gl.constexpr,
    D: gl.constexpr,
    BK: gl.constexpr,
    NARROW: gl.constexpr,
    k_layout: gl.constexpr,
    v_layout: gl.constexpr,
):
    column = tile * BK + gl.arange(0, BK, layout=gl.constexpr(SliceLayout(0, k_layout)))
    page, local, valid = _resolve(
        INDICES, TABLE, request, row, column, count, IS, TS, PAGE, TW, NR, PAGES
    )
    page = gl.where(valid, page, 0)
    local = gl.where(valid, local, 0)
    if NARROW:
        page = page.to(gl.int32)
    k_base = page * KB + local * KT + kv * KH
    v_base = page * VB + local * VT + kv * VH
    k_dim = gl.arange(0, D, layout=gl.constexpr(SliceLayout(1, k_layout)))
    v_dim = gl.arange(0, D, layout=gl.constexpr(SliceLayout(0, v_layout)))
    v_base = gl.convert_layout(v_base, gl.constexpr(SliceLayout(1, v_layout)))
    v_mask = gl.convert_layout(valid, gl.constexpr(SliceLayout(1, v_layout)))
    async_copy.async_copy_global_to_shared(
        k_mem, K + k_dim[:, None] + k_base[None, :], valid[None, :]
    )
    async_copy.async_copy_global_to_shared(
        v_mem,
        V + v_base[:, None] + v_dim[None, :],
        v_mask[:, None],
        cache_modifier=".ca",
    )
    async_copy.commit_group()
    return valid


@gluon.jit(do_not_specialize=["rows", "TS", "TW", "NR"])
def _qsa_fp8_sparse(
    Q,
    K,
    V,
    INDICES,
    TABLE,
    REQUEST,
    GATE,
    OUT,
    PART,
    LSE,
    PREFIX,
    rows,
    TS,
    TW,
    NR,
    scale,
    vscale,
    QR: gl.constexpr,
    QH: gl.constexpr,
    KB: gl.constexpr,
    KT: gl.constexpr,
    KH: gl.constexpr,
    VB: gl.constexpr,
    VT: gl.constexpr,
    VH: gl.constexpr,
    IS: gl.constexpr,
    GR: gl.constexpr,
    GH: gl.constexpr,
    OR: gl.constexpr,
    OH: gl.constexpr,
    PAGE: gl.constexpr,
    PAGES: gl.constexpr,
    WIDTH: gl.constexpr,
    D: gl.constexpr,
    HEADS: gl.constexpr,
    GROUP: gl.constexpr,
    SPLITS: gl.constexpr,
    BK: gl.constexpr,
    NARROW: gl.constexpr,
    WIDE_V: gl.constexpr,
    SKIP_DENSE: gl.constexpr,
):
    k_layout: gl.constexpr = BlockedLayout([16, 1], [16, 2], [1, 1], [0, 1])
    if WIDE_V:
        v_layout: gl.constexpr = BlockedLayout([1, 16], [2, 16], [1, 1], [1, 0])
        v_shared: gl.constexpr = SwizzledSharedLayout(16, 1, 8, [1, 0])
    else:
        v_layout: gl.constexpr = BlockedLayout([1, 8], [1, 32], [1, 1], [1, 0])
        v_shared: gl.constexpr = SwizzledSharedLayout(8, 1, 16, [1, 0])
    q_layout: gl.constexpr = BlockedLayout([1, 8], [1, 32], [1, 1], [1, 0])
    matrix: gl.constexpr = NVMMADistributedLayout([2, 0], [1, 1], [16, 8])
    lhs: gl.constexpr = DotOperandLayout(0, matrix, 4)
    rhs: gl.constexpr = DotOperandLayout(1, matrix, 4)
    state: gl.constexpr = SliceLayout(1, matrix)

    row = gl.program_id(0).to(gl.int64)
    kv, split = gl.program_id(1), gl.program_id(2)
    if SKIP_DENSE:
        if gl.load(PREFIX + row // (64 // GROUP)) != 0:
            return

    request = gl.load(REQUEST + row).to(gl.int64)
    count = gl.maximum(0, gl.minimum(WIDTH, gl.load(INDICES + row * IS + WIDTH)))
    end = gl.cdiv(count, BK)
    d = gl.arange(0, D, layout=gl.constexpr(SliceLayout(0, q_layout)))
    head = kv * GROUP + gl.arange(
        0, GROUP, layout=gl.constexpr(SliceLayout(1, q_layout))
    )
    query = gl.load(Q + row * QR + head[:, None] * QH + d[None, :])
    q_mem = gl.allocate_shared_memory(
        gl.bfloat16,
        [GROUP, D],
        gl.constexpr(SwizzledSharedLayout(16, 1, 4, [1, 0])),
        query,
    )
    k_mem = gl.allocate_shared_memory(
        gl.float8e4nv, [D, BK], gl.constexpr(SwizzledSharedLayout(16, 1, 8, [0, 1]))
    )
    v_mem = gl.allocate_shared_memory(gl.float8e4nv, [BK, D], v_shared)
    running_max = gl.full((GROUP,), float("-inf"), gl.float32, state)
    norm = gl.full((GROUP,), 0.0, gl.float32, state)
    acc = gl.full((GROUP, D), 0.0, gl.float32, matrix)
    mask = _copy_panel(
        K,
        V,
        INDICES,
        TABLE,
        k_mem,
        v_mem,
        row,
        request,
        kv,
        split,
        count,
        IS,
        TS,
        TW,
        NR,
        PAGE,
        PAGES,
        KB,
        KT,
        KH,
        VB,
        VT,
        VH,
        D,
        BK,
        NARROW,
        k_layout,
        v_layout,
    )
    for tile in range(split, end, SPLITS):
        async_copy.wait_group(0)
        _cta_barrier()
        keys = k_mem.load(layout=rhs).to(gl.float16).to(gl.bfloat16)
        mma_query = q_mem.load(layout=lhs)
        valid = gl.convert_layout(mask, gl.constexpr(SliceLayout(0, matrix)))
        score = mma_v2(
            mma_query, keys, gl.full((GROUP, BK), 0.0, gl.float32, matrix)
        ) * (scale * 1.4426950408889634)
        score = gl.where(valid[None, :], score, float("-inf"))
        peak = gl.maximum(running_max, gl.max(score, 1))
        nonempty = peak > float("-inf")
        alpha = gl.exp2(gl.where(nonempty, running_max - peak, float("-inf")))
        prob = gl.exp2(
            gl.where(
                valid[None, :] & nonempty[:, None], score - peak[:, None], float("-inf")
            )
        )
        pv = gl.convert_layout(prob.to(gl.float16), lhs)
        values = v_mem.load(layout=rhs).to(gl.float16)
        acc = mma_v2(pv, values, acc * alpha[:, None])
        norm = norm * alpha + gl.sum(prob, 1)
        running_max = peak
        _cta_barrier()
        if tile + SPLITS < end:
            mask = _copy_panel(
                K,
                V,
                INDICES,
                TABLE,
                k_mem,
                v_mem,
                row,
                request,
                kv,
                tile + SPLITS,
                count,
                IS,
                TS,
                TW,
                NR,
                PAGE,
                PAGES,
                KB,
                KT,
                KH,
                VB,
                VT,
                VH,
                D,
                BK,
                NARROW,
                k_layout,
                v_layout,
            )
    async_copy.wait_group(0)
    result = acc * (vscale / gl.maximum(norm, 1.0e-20))[:, None]
    if SPLITS == 1:
        result = gl.convert_layout(result.to(gl.bfloat16), q_layout).to(gl.float32)
        gate = gl.load(GATE + row * GR + head[:, None] * GH + d[None, :]).to(gl.float32)
        gl.store(
            OUT + row * OR + head[:, None] * OH + d[None, :],
            result * (1.0 / (1.0 + gl.exp(-gate))),
        )
    else:
        result = gl.convert_layout(result, q_layout)
        part_row = split.to(gl.int64) * rows + row
        gl.store(PART + (part_row * HEADS + head[:, None]) * D + d[None, :], result)
        stats = gl.convert_layout(
            gl.where(
                norm > 0,
                running_max + gl.log2(gl.maximum(norm, 1.0e-20)),
                -float("inf"),
            ),
            gl.constexpr(SliceLayout(1, q_layout)),
        )
        gl.store(LSE + part_row * HEADS + head, stats)


def run(q, k, v, indices, table, requests, gate, out, splits, prefills, scale, vscale):
    """Use asynchronous FP8 gathers for sparse tiles and TMA for dense prefixes."""
    logger.debug("GEMS_NVIDIA QSA_FP8_DIRECT")
    width = indices.shape[1] - 1
    narrow = all(
        sum((size - 1) * stride for size, stride in zip(cache.shape, cache.stride()))
        < 2**31
        for cache in (k, v)
    )
    with torch.cuda.device(q.device):
        plan = None
        if prefills and splits == 1:
            try:
                from . import _qsa_fp8_prefix as prefix
            except ImportError as error:
                if not (error.name or "").startswith("triton.experimental"):
                    raise
            else:
                plan = prefix.prepare(q, k, v)

        part = lse = out
        if splits > 1:
            part = torch.empty((splits, *q.shape), device=q.device, dtype=torch.float32)
            lse = torch.empty(
                (splits, *q.shape[:-1]), device=q.device, dtype=torch.float32
            )

        flags = (
            indices
            if plan is None
            else prefix.qualify(plan, indices, table, requests, k)
        )
        _qsa_fp8_sparse[(q.shape[0], k.shape[2], splits)](
            q,
            k,
            v,
            indices,
            table,
            requests,
            gate,
            out,
            part,
            lse,
            flags,
            q.shape[0],
            table.stride(0),
            table.shape[1],
            table.shape[0],
            scale,
            vscale,
            *q.stride()[:2],
            *k.stride()[:3],
            *v.stride()[:3],
            indices.stride(0),
            *gate.stride()[:2],
            *out.stride()[:2],
            k.shape[1],
            k.shape[0],
            width,
            q.shape[-1],
            q.shape[1],
            8,
            splits,
            32,
            narrow,
            splits == 1,
            plan is not None,
            num_warps=1,
            num_stages=1,
        )
        if plan is not None:
            prefix.run(plan, q, k, indices, table, requests, gate, out, scale, vscale)
        if splits > 1:
            qsa_splitk_merge(part, lse, out, gate)
    return out
