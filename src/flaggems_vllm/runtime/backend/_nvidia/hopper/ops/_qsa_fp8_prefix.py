# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
"""Hopper TMA/WGMMA for FP8 tiles with consecutive causal prefixes."""

from dataclasses import dataclass

import torch
import triton
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language import (
    BlockedLayout,
    NVMMADistributedLayout,
    NVMMASharedLayout,
    SliceLayout,
)
from triton.experimental.gluon.language.nvidia.hopper import (
    fence_async_shared,
    mbarrier,
    tma,
    warpgroup_mma,
    warpgroup_mma_wait,
)
from triton.experimental.gluon.nvidia.hopper import TensorDescriptor

from ._qsa_wgmma import _cta_barrier

_QUERIES_PER_TILE = 8


@dataclass(frozen=True)
class DensePrefixPlan:
    k_descriptor: TensorDescriptor
    v_descriptor: TensorDescriptor
    flags: torch.Tensor


def prepare(q, k, v):
    """Prepare descriptors before issuing any GPU work."""
    if (
        q.shape[0] < _QUERIES_PER_TILE
        or k.shape[1] % 32
        or k.shape[0] * k.shape[1] >= 2**31
        or k.shape[2] * k.shape[3] >= 2**31
        or not k.is_contiguous()
        or not v.is_contiguous()
    ):
        return None
    layout = NVMMASharedLayout(128, 8, rank=2)
    k_descriptor = TensorDescriptor.from_tensor(
        k.flatten(0, 1).flatten(1, 2), [32, 256], layout
    )
    v_descriptor = TensorDescriptor.from_tensor(
        v.flatten(0, 1).flatten(1, 2), [32, 256], layout
    )
    flags = torch.empty(
        (triton.cdiv(q.shape[0], _QUERIES_PER_TILE),),
        dtype=torch.int32,
        device=q.device,
    )
    return DensePrefixPlan(k_descriptor, v_descriptor, flags)


@triton.jit(do_not_specialize=["rows", "requests", "TS", "table_width"])
def _qualify_prefix(
    INDICES,
    TABLE,
    REQUEST,
    FLAGS,
    rows,
    requests,
    TS,
    table_width,
    IS: tl.constexpr,
    WIDTH: tl.constexpr,
    PAGE: tl.constexpr,
    PAGES: tl.constexpr,
    BQ: tl.constexpr,
    BC: tl.constexpr,
):
    tile = tl.program_id(0)
    first = tile.to(tl.int64) * BQ
    row = first + tl.arange(0, BQ)
    ids = tl.load(REQUEST + row, row < rows, -1)
    request = tl.load(REQUEST + first).to(tl.int64)
    counts = tl.load(INDICES + row * IS + WIDTH, row < rows, 0).to(tl.int64)
    first_count = tl.load(INDICES + first * IS + WIDTH).to(tl.int64)
    end = first_count + BQ - 1
    eligible = (
        (first + BQ <= rows)
        & (0 <= request)
        & (request < requests)
        & (first_count > 0)
        & (end <= WIDTH)
        & (end <= table_width.to(tl.int64) * PAGE)
        & (
            tl.min(
                ((ids == request) & (counts == first_count + row - first)).to(tl.int32),
                0,
            )
            != 0
        )
    )
    if eligible:
        lanes = tl.arange(0, BC)
        for block in range(tl.cdiv(end, BC)):
            column = block * BC + lanes
            selected = column[None, :] < counts[:, None]
            token = tl.load(INDICES + row[:, None] * IS + column[None, :], selected, -1)
            canonical = (~selected) | (token == column[None, :])
            eligible = eligible & (tl.min(tl.min(canonical.to(tl.int32), 1), 0) != 0)
        # TMA consumes entire 32-token panels. Pages are a multiple of 32.
        page_count = tl.cdiv(end, PAGE)
        for block in range(tl.cdiv(page_count, BC)):
            page = block * BC + lanes
            physical = tl.load(TABLE + request * TS + page, page < page_count, -1)
            mapped = (page >= page_count) | ((physical >= 0) & (physical < PAGES))
            eligible = eligible & (tl.min(mapped.to(tl.int32), 0) != 0)
    tl.store(FLAGS + tile, eligible)


def qualify(plan, indices, table, requests, k):
    """Recheck the exact packed selection for every forward and graph replay."""
    _qualify_prefix[(plan.flags.numel(),)](
        indices,
        table,
        requests,
        plan.flags,
        indices.shape[0],
        table.shape[0],
        table.stride(0),
        table.shape[1],
        indices.stride(0),
        indices.shape[1] - 1,
        k.shape[1],
        k.shape[0],
        _QUERIES_PER_TILE,
        128,
        num_warps=4,
    )
    return plan.flags


@gluon.jit
def _prefetch(
    kd,
    vd,
    table,
    request,
    token,
    kv_head,
    raw_k,
    raw_v,
    barrier,
    TS: gl.constexpr,
    TC: gl.constexpr,
    PAGE: gl.constexpr,
    HEAD: gl.constexpr,
):
    physical = gl.load(table + request.to(gl.int64) * TS + token // PAGE * TC)
    coordinate = (physical.to(gl.int64) * PAGE + token % PAGE).to(gl.int32)
    mbarrier.expect(barrier, 2 * 32 * 256)
    tma.async_copy_global_to_shared(kd, [coordinate, kv_head * HEAD], barrier, raw_k)
    tma.async_copy_global_to_shared(vd, [coordinate, kv_head * HEAD], barrier, raw_v)


@gluon.jit
def _qsa_fp8_dense_prefix(
    Q,
    KD,
    VD,
    TABLE,
    REQ,
    COUNTS,
    VALID,
    G,
    OUT,
    scale,
    vscale,
    SQ: gl.constexpr,
    QH: gl.constexpr,
    QD: gl.constexpr,
    GT: gl.constexpr,
    GH: gl.constexpr,
    GD: gl.constexpr,
    SO: gl.constexpr,
    OH: gl.constexpr,
    OD: gl.constexpr,
    TS: gl.constexpr,
    TC: gl.constexpr,
    RS: gl.constexpr,
    PS: gl.constexpr,
    PAGE: gl.constexpr,
    HEAD: gl.constexpr,
    GROUP: gl.constexpr,
):
    load_layout: gl.constexpr = BlockedLayout([1, 8], [1, 32], [4, 1], [1, 0])
    sm32: gl.constexpr = NVMMADistributedLayout([3, 0], [4, 1], [16, 32, 16])
    sm128: gl.constexpr = NVMMADistributedLayout([3, 0], [4, 1], [16, 128, 16])
    shared_layout: gl.constexpr = NVMMASharedLayout(128, 16, rank=2)
    probability_layout: gl.constexpr = NVMMASharedLayout(64, 16, rank=2)
    fp8_layout: gl.constexpr = NVMMASharedLayout(128, 8, rank=2)
    QB: gl.constexpr = 64 // GROUP
    start = gl.program_id(0).to(gl.int64) * QB
    kv_head = gl.program_id(1)
    if gl.load(VALID + gl.program_id(0)) == 0:
        return
    request = gl.load(REQ + start.to(gl.int64) * RS)
    first = gl.load(COUNTS + start * PS).to(gl.int64) - 1
    end = first + QB
    mr = gl.arange(0, 64, layout=gl.constexpr(SliceLayout(1, load_layout)))
    dd = gl.arange(0, 256, layout=gl.constexpr(SliceLayout(0, load_layout)))
    qr = (start + mr // GROUP).to(gl.int64)
    qh = kv_head * GROUP + mr % GROUP
    q = gl.load(Q + qr[:, None] * SQ + qh[:, None] * QH + dd[None, :] * QD)
    q_shared = gl.allocate_shared_memory(gl.bfloat16, [64, 256], shared_layout, q)
    k_shared = gl.allocate_shared_memory(gl.bfloat16, [32, 256], shared_layout)
    v_shared = gl.allocate_shared_memory(gl.float16, [32, 256], shared_layout)
    raw_k = gl.allocate_shared_memory(gl.float8e4nv, [32, 256], fp8_layout)
    raw_v = gl.allocate_shared_memory(gl.float8e4nv, [32, 256], fp8_layout)
    prob = gl.allocate_shared_memory(gl.float16, [64, 32], probability_layout)
    residual_prob = gl.allocate_shared_memory(gl.float16, [64, 32], probability_layout)
    barrier = gl.allocate_shared_memory(
        gl.int64, [1], gl.constexpr(mbarrier.MBarrierLayout())
    )
    mbarrier.init(barrier, count=1)
    fence_async_shared()
    _cta_barrier()
    _prefetch(
        KD, VD, TABLE, request, 0, kv_head, raw_k, raw_v, barrier, TS, TC, PAGE, HEAD
    )
    max_now = gl.full(
        (64,), float("-inf"), gl.float32, layout=gl.constexpr(SliceLayout(1, sm32))
    )
    normalizer = gl.full(
        (64,), 0.0, gl.float32, layout=gl.constexpr(SliceLayout(1, sm32))
    )
    accumulator = gl.full((64, 256), 0.0, gl.float32, layout=sm128)
    m = gl.arange(0, 64, layout=gl.constexpr(SliceLayout(1, sm32)))
    n = gl.arange(0, 32, layout=gl.constexpr(SliceLayout(0, sm32)))
    kv_row = gl.arange(0, 32, layout=gl.constexpr(SliceLayout(1, load_layout)))
    first_nan = gl.full(
        (256,),
        9223372036854775807,
        gl.int64,
        layout=gl.constexpr(SliceLayout(0, load_layout)),
    )
    for tile in range(gl.cdiv(end, 32)):
        mbarrier.wait(barrier, (tile % 2).to(gl.int32), deps=(raw_k, raw_v))
        _cta_barrier()
        token = tile * 32 + kv_row
        keys = raw_k.load(load_layout).to(gl.bfloat16)
        values = raw_v.load(load_layout).to(gl.float16)
        # TMA reads full panels; unwritten page tails are not attention inputs.
        keys = gl.where(token[:, None] < end, keys, 0.0)
        values = gl.where(token[:, None] < end, values, 0.0)
        if tile * 32 + 31 > first:
            # Zero-times-NaN in a future V row must not contaminate an earlier
            # query. Only the final one or two panels need this correction.
            is_nan = values != values
            nan_token = gl.where(is_nan, token[:, None], 9223372036854775807).to(
                gl.int64
            )
            first_nan = gl.minimum(first_nan, gl.min(nan_token, 0))
            values = gl.where(is_nan, 0.0, values)
        k_shared.store(keys)
        v_shared.store(values)
        fence_async_shared()
        _cta_barrier()
        if (tile + 1) * 32 < end:
            _prefetch(
                KD,
                VD,
                TABLE,
                request,
                (tile + 1) * 32,
                kv_head,
                raw_k,
                raw_v,
                barrier,
                TS,
                TC,
                PAGE,
                HEAD,
            )
        scores = warpgroup_mma(
            q_shared,
            k_shared.permute((1, 0)),
            gl.full((64, 32), 0.0, gl.float32, layout=sm32),
            use_acc=False,
            is_async=True,
        )
        scores = warpgroup_mma_wait(0, [scores]) * (scale * 1.4426950408889634)
        visible = tile * 32 + n[None, :] <= first + m[:, None] // GROUP
        scores = gl.where(visible, scores, float("-inf"))
        peak = gl.maximum(max_now, gl.max(scores, 1))
        alpha = gl.exp2(max_now - peak)
        probabilities = gl.where(visible, gl.exp2(scores - peak[:, None]), 0.0)
        rounded_probabilities = probabilities.to(gl.float16)
        prob.store(rounded_probabilities)
        # Recover the rounding residual in PV, including near-zero outputs
        # where cancellation amplifies the relative error of FP16 weights.
        residual = (probabilities - rounded_probabilities.to(gl.float32)) * 4096.0
        residual_prob.store(residual.to(gl.float16))
        fence_async_shared()
        rescale = gl.convert_layout(alpha, gl.constexpr(SliceLayout(1, sm128)))
        accumulator = warpgroup_mma(
            prob, v_shared, accumulator * rescale[:, None], is_async=True
        )
        correction = warpgroup_mma(
            residual_prob,
            v_shared,
            gl.full((64, 256), 0.0, gl.float32, layout=sm128),
            use_acc=False,
            is_async=True,
        )
        accumulator, correction = warpgroup_mma_wait(0, [accumulator, correction])
        accumulator += correction * (1.0 / 4096.0)
        normalizer = normalizer * alpha + gl.sum(probabilities, 1)
        max_now = peak
        _cta_barrier()
    mbarrier.invalidate(barrier)
    normalizer = gl.convert_layout(normalizer, gl.constexpr(SliceLayout(1, sm128)))
    result = (accumulator * (vscale / gl.maximum(normalizer, 1.0e-20))[:, None]).to(
        gl.bfloat16
    )
    result = gl.convert_layout(result, load_layout).to(gl.float32)
    result = gl.where(
        first + mr[:, None] // GROUP >= first_nan[None, :], float("nan"), result
    )
    gate = gl.load(G + qr[:, None] * GT + qh[:, None] * GH + dd[None, :] * GD).to(
        gl.float32
    )
    gl.store(
        OUT + qr[:, None] * SO + qh[:, None] * OH + dd[None, :] * OD,
        result * (1.0 / (1.0 + gl.exp(-gate))),
    )


def run(plan, q, k, indices, table, requests, gate, out, scale, vscale):
    """Write eligible causal-prefix tiles. Sparse attention writes the rest."""
    counts = indices[:, -1]
    _qsa_fp8_dense_prefix[(plan.flags.numel(), k.shape[2])](
        q,
        plan.k_descriptor,
        plan.v_descriptor,
        table,
        requests,
        counts,
        plan.flags,
        gate,
        out,
        scale,
        vscale,
        *q.stride(),
        *gate.stride(),
        *out.stride(),
        *table.stride(),
        requests.stride(0),
        counts.stride(0),
        k.shape[1],
        k.stride(2),
        8,
        num_warps=4,
    )
