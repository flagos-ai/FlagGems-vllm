# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Routing, small-batch fused MoE, SwiGLU, packing, and combine kernels for Ascend Marlin MoE."""

import os
from functools import lru_cache

import torch
import triton
import triton.language as tl
import triton.language.extra.cann.extension as al

from flaggems_vllm.runtime.backend._ascend.device import get_device_core_counts
from flaggems_vllm.runtime.backend._ascend.ops.fused_marlin_moe_gemm_ring import (
    cube_gemm,
    cube_tile,
    cube_tile_pair,
    dequantize_k_stages,
    dequantize_weights,
    drain_weight_ring,
    load_cube_weight_stage,
    silu_mul,
    streaming_weight_pointer,
)
from flaggems_vllm.runtime.backend._ascend.ops.fused_marlin_moe_weights import (
    GROUP_SIZE,
    no_auto_blockify_kwargs,
    resolve_device_index,
    supports_cann91_pipeline,
    supports_raw_decode,
    sync_ring_set,
    sync_ring_wait,
    tle,
    weight_cache_offset,
)


def _env_int(name, default):
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


@triton.jit
def _lower_bounds_pow2(
    sorted_f32,
    queries_f32,
    EP: tl.constexpr,
    B: tl.constexpr,
    LOG2_B: tl.constexpr,
):
    """Vectorized lower_bound over a length-B power-of-2 sorted array (returns [0, B])."""
    tl.static_assert((1 << LOG2_B) == B)
    lo = tl.full((EP,), 0, tl.int32)
    for s in tl.static_range(LOG2_B):
        step = B >> (s + 1)
        val = tl.gather(sorted_f32, lo + (step - 1), 0)
        lo = tl.where(val < queries_f32, lo + step, lo)
    last = tl.gather(sorted_f32, lo, 0)
    return tl.where(last < queries_f32, lo + 1, lo)


@triton.jit(do_not_specialize=["R", "E", "CHUNKS"])
def count_routes(
    IDs,
    ChunkCounts,
    Inv,
    Offsets,
    R,
    E,
    CHUNKS,
    EP: tl.constexpr,
    B: tl.constexpr,
    LOG2_B: tl.constexpr,
    BM: tl.constexpr,
    WRITE_OFFSETS: tl.constexpr = False,
):
    lane = tl.arange(0, B)
    bins = tl.arange(0, EP)
    bins_f32 = bins.to(tl.float32)
    next_idx = tl.minimum(bins + 1, EP - 1)
    for chunk in range(tl.program_id(0), CHUNKS, tl.num_programs(0)):
        route = chunk * B + lane
        valid_lanes = tl.minimum(B, R - chunk * B)
        expert = tl.load(IDs + route, route < R, other=E).to(tl.int32)
        # The low bits keep routes stable within an expert. All keys fit FP32 exactly.
        key = al.sort((expert * B + lane).to(tl.float32), descending=False).to(tl.int32)
        group = key // B
        begin = _lower_bounds_pow2(group.to(tl.float32), bins_f32, EP, B, LOG2_B)
        following = tl.gather(begin.to(tl.float32), next_idx, 0).to(tl.int32)
        next_begin = tl.where(bins + 1 < E, following, valid_lanes)
        count = tl.where(bins < E, next_begin - begin, 0)
        tl.store(ChunkCounts + chunk * E + bins, count, bins < E)
        if WRITE_OFFSETS:
            padded = tl.cdiv(count, BM) * BM
            end = tl.cumsum(padded, 0)
            tl.store(Offsets + bins, end - padded, bins < E)
            tl.store(Offsets + E, tl.sum(padded, 0))
        rank = lane - tl.gather(
            begin.to(tl.float32), tl.minimum(group, EP - 1), 0
        ).to(tl.int32)
        # A second on-chip sort restores input order for a contiguous GM write.
        ordered = al.sort(((key % B) * B + rank).to(tl.float32), descending=False).to(
            tl.int32
        )
        tl.store(Inv + route, ordered % B, route < R)


@triton.jit(do_not_specialize=["E", "CHUNKS"])
def prefix_route_chunks(ChunkCounts, Counts, E, CHUNKS, C: tl.constexpr):
    group = tl.program_id(0) * 16 + tl.arange(0, 16)
    lane = tl.arange(0, C)
    total = tl.full((16,), 0, tl.int32)
    for start in range(0, CHUNKS, C):
        chunk = start + lane
        ptr = ChunkCounts + chunk[:, None] * E + group[None, :]
        mask = (chunk < CHUNKS)[:, None] & (group < E)[None, :]
        count = tl.load(ptr, mask, other=0)
        tl.store(ptr, total[None, :] + tl.cumsum(count, 0) - count, mask)
        total += tl.sum(count, 0)
    tl.store(Counts + group, total, group < E)


@triton.jit(do_not_specialize=["R", "E", "CHUNKS", "TILES"])
def scatter_routes(
    IDs,
    ChunkStarts,
    Offsets,
    Inv,
    Routes,
    Experts,
    R,
    E,
    EP: tl.constexpr,
    BM: tl.constexpr,
    B: tl.constexpr,
    CHUNKS,
    TILES,
):
    pid = tl.program_id(0)
    nprogs = tl.num_programs(0)
    bins = tl.arange(0, EP)
    base_offsets = tl.load(Offsets + bins, bins < E, other=0)
    for chunk in range(pid, CHUNKS, nprogs):
        route = chunk * B + tl.arange(0, B)
        expert = tl.load(IDs + route, route < R, other=0).to(tl.int32)
        starts = base_offsets
        if CHUNKS > 1:
            starts = starts + tl.load(
                ChunkStarts + chunk * E + bins, bins < E, other=0
            )
        begin = tl.gather(starts.to(tl.float32, bitcast=True), expert, 0).to(
            tl.int32, bitcast=True
        )
        row = begin + tl.load(Inv + route, route < R, other=0)
        tl.store(Inv + route, row, route < R)
        if Routes is not None:
            tl.store(Routes + row, route, route < R)
    tile_lane = tl.arange(0, 64)
    for ex in range(pid, E + 1, nprogs):
        first = tl.load(Offsets + ex) // BM
        if ex < E:
            end = tl.load(Offsets + ex + 1) // BM
            expert_id = ex
        else:
            end = TILES
            expert_id = -1
        for start in range(first, end, 64):
            tile = start + tile_lane
            tl.store(Experts + tile, expert_id, tile < end)


@triton.jit(do_not_specialize=["E", "R"])
def sort_route_indices(
    IDs,
    Keys,
    Starts,
    Counts,
    Offsets,
    E,
    EP: tl.constexpr,
    R,
    B: tl.constexpr,
    BM: tl.constexpr,
    STEPS: tl.constexpr,
):
    # The composite key orders routes by expert and then by input position.
    lane = tl.arange(0, B)
    expert = tl.load(IDs + lane, lane < R, other=E).to(tl.int32)
    keys = al.sort((expert * B + lane).to(tl.float32), descending=False)
    tl.store(Keys + lane, keys.to(tl.int32), lane < R)
    bins = tl.arange(0, EP)
    lo = tl.full((EP,), 0, tl.int32)
    hi = tl.full((EP,), R, tl.int32)
    for _ in tl.static_range(STEPS):
        mid = (lo + hi) // 2
        val = tl.gather(keys, tl.minimum(mid, B - 1), 0)
        before = val < (bins * B).to(tl.float32)
        lo = tl.where((lo < hi) & before, mid + 1, lo)
        hi = tl.where(~before & (mid < hi), mid, hi)
    following = tl.gather(lo.to(tl.float32), tl.minimum(bins + 1, EP - 1), 0).to(
        tl.int32
    )
    count = tl.where(bins < E, tl.where(bins + 1 < E, following, R) - lo, 0)
    padded = tl.cdiv(count, BM) * BM
    end = tl.cumsum(padded.to(tl.float32), 0).to(tl.int32)
    tl.store(Starts + bins, lo, bins < E)
    tl.store(Counts + bins, count, bins < E)
    tl.store(Offsets + bins, end - padded, bins < E)
    tl.store(Offsets + E, tl.sum(padded, 0))


@triton.jit(do_not_specialize=["E", "TILES"])
def unpack_route_indices(
    Keys,
    Starts,
    Counts,
    Offsets,
    Routes,
    Experts,
    Inv,
    E,
    B: tl.constexpr,
    BM: tl.constexpr,
    TILES,
):
    lane = tl.arange(0, BM)
    for e in range(tl.program_id(0), E, tl.num_programs(0)):
        count = tl.load(Counts + e)
        start = tl.load(Starts + e)
        begin = tl.load(Offsets + e)
        for i in range(tl.cdiv(count, BM)):
            off = i * BM + lane
            route = tl.load(Keys + start + off, off < count, other=0) % B
            tl.store(Routes + begin + off, route, off < count)
            tl.store(Inv + route, begin + off, off < count)
            tl.store(Experts + begin // BM + i, e)
    if tl.program_id(0) == 0:
        used = tl.load(Offsets + E) // BM
        for i in range(used, TILES, 128):
            cols = i + tl.arange(0, 128)
            tl.store(Experts + cols, -1, cols < TILES)


def route_experts(ids, e, bm, padded, block, need_routes, sorted_routes=False):
    r = ids.numel()
    chunks = triton.cdiv(r, block)
    ep = max(32, triton.next_power_of_2(e))
    options = {"device": ids.device, "dtype": torch.int32}
    counts = torch.empty(e, **options)
    offsets = torch.empty(e + 1, **options)
    routes = torch.empty(padded, **options) if need_routes else None
    experts = torch.empty(padded // bm, **options)
    inv = torch.empty(r, **options)
    if sorted_routes:
        size = triton.next_power_of_2(r)
        keys = torch.empty(r, **options)
        starts = torch.empty(e, **options)
        sort_route_indices[(1,)](
            ids,
            keys,
            starts,
            counts,
            offsets,
            e,
            ep,
            r,
            size,
            bm,
            size.bit_length(),
            num_warps=1,
            multibuffer=False,
            **no_auto_blockify_kwargs(),
        )
        unpack_route_indices[(min(e, get_device_core_counts(ids.device)[1]),)](
            keys,
            starts,
            counts,
            offsets,
            routes,
            experts,
            inv,
            e,
            size,
            bm,
            padded // bm,
            num_warps=1,
            multibuffer=False,
            **no_auto_blockify_kwargs(),
        )
        return routes, counts, offsets, experts, inv
    chunk_counts = torch.empty((chunks, e), **options) if chunks > 1 else counts
    vector_cores = get_device_core_counts(ids.device)[1]
    write_offsets = chunks == 1
    count_routes[(min(chunks, vector_cores),)](
        ids,
        chunk_counts,
        inv,
        offsets,
        r,
        e,
        chunks,
        ep,
        block,
        block.bit_length() - 1,
        bm,
        write_offsets,
        num_warps=1,
        multibuffer=False,
        **no_auto_blockify_kwargs(),
    )
    if chunks > 1:
        prefix_route_chunks[(triton.cdiv(e, 16),)](
            chunk_counts, counts, e, chunks, min(32, triton.next_power_of_2(chunks)),
            **no_auto_blockify_kwargs(),
        )
    if not write_offsets:
        write_expert_offsets[(1,)](counts, offsets, e, ep, bm, **no_auto_blockify_kwargs())
    scatter_grid = min(max(chunks, e + 1), vector_cores)
    scatter_routes[(scatter_grid,)](
        ids,
        chunk_counts,
        offsets,
        inv,
        routes,
        experts,
        r,
        e,
        ep,
        bm,
        block,
        chunks,
        padded // bm,
        num_warps=1,
        multibuffer=False,
        **no_auto_blockify_kwargs(),
    )
    return routes, counts, offsets, experts, inv


@triton.jit
def split_route_projection(
    X,
    Partial,
    Work,
    pid,
    R: tl.constexpr,
    T: tl.constexpr,
    GRID: tl.constexpr,
    SPLITS: tl.constexpr,
    K_MAJOR: tl.constexpr,
    CONTIG_BN512: tl.constexpr = False,
):
    # Distribute the 32 quantization groups across Cube cores for a small batch.
    KP: tl.constexpr = 4096 // SPLITS
    iteration = 0
    for task in range(pid, R * SPLITS, GRID):
        route = task // SPLITS
        activation = X + (route // T) * 4096 + (task % SPLITS) * KP
        iteration = cube_tile_pair(
            activation,
            Work,
            Partial + task * 512,
            pid * 0,
            pid * 0,
            pid,
            iteration,
            KP,
            512,
            1,
            512,
            K_MAJOR=K_MAJOR,
            CONTIG_BN512=CONTIG_BN512,
        )


@triton.jit
def decode_route_projection(
    Q,
    S,
    IDs,
    Work,
    pid,
    sub,
    R: tl.constexpr,
    GRID: tl.constexpr,
    SPLITS: tl.constexpr,
    RAW_DECODE: tl.constexpr = False,
    CONTIG_BN512: tl.constexpr = False,
):
    K_MAJOR: tl.constexpr = Q.dtype.element_ty == tl.int8
    KP: tl.constexpr = 4096 // SPLITS
    iteration = 0
    for task in range(pid, R * SPLITS, GRID):
        expert = tl.load(IDs + task // SPLITS).to(tl.int32)
        group = expert.to(tl.int64) * 32 + (task % SPLITS) * (KP // 128)
        iteration = dequantize_k_stages(
            Q + group * 512 * 128,
            S + group * 512,
            Work,
            pid * 0,
            0,
            pid,
            sub,
            iteration,
            512,
            KP,
            512,
            8,
            K_MAJOR=K_MAJOR,
            RAW_DECODE=RAW_DECODE,
            CONTIG_BN512=CONTIG_BN512,
        )
    drain_weight_ring(
        iteration, 4 if K_MAJOR or Work.dtype.element_ty == tl.float16 else 2
    )


@triton.jit
def small_fused_kernel(
    X,
    Q1,
    S1,
    Q2,
    S2,
    IDs,
    P,
    EP,
    AX,
    H,
    Act,
    Z,
    W,
    O,
    K: tl.constexpr,
    N: tl.constexpr,
    M: tl.constexpr,
    T: tl.constexpr,
    G: tl.constexpr,
    PK: tl.constexpr,
    BN2: tl.constexpr,
    BITS: tl.constexpr,
    BN1: tl.constexpr,
    SPLITS: tl.constexpr = 1,
    RAW_DECODE: tl.constexpr = False,
    CONTIG_BN512: tl.constexpr = False,
    CROSS_PREFETCH: tl.constexpr = False,
):
    SM: tl.constexpr = 1 if BITS == 8 else 16
    K_MAJOR: tl.constexpr = SPLITS > 1 and Q1.dtype.element_ty == tl.int8
    TILE: tl.constexpr = cube_tile_pair if BN2 == 512 else cube_tile
    ep = EP
    ax = AX
    h = H
    a = Act
    z = Z
    work = W
    pid = tl.program_id(0)
    # Every physical pair enters each barrier, including pairs with no routes.
    # Global barrier 10 is separate from the GEMM ring flags 2 and 3.
    with tle.scope(core_mode="cube"):
        if SPLITS > 1:
            split_route_projection(
                X, h, work, pid, M * T, T, G, SPLITS, K_MAJOR, CONTIG_BN512
            )
        else:
            tle.dsa.ascend.sync_block_all("all", 10)
            cube_gemm(
                ax,
                work,
                ep,
                h,
                pid,
                2 * N,
                K,
                SM,
                BN1,
                M * T * (2 * N // BN1),
                G,
                False,
                TILE,
            )
        tle.dsa.ascend.sync_block_all("all", 10)
        tle.dsa.ascend.sync_block_all("all", 10)
        cube_gemm(
            a,
            work,
            ep,
            z,
            pid,
            K,
            N,
            SM,
            BN2,
            M * T * (K // BN2),
            G,
            False,
            TILE,
            K_MAJOR=K_MAJOR,
            CONTIG_BN512=CONTIG_BN512,
        )
        tle.dsa.ascend.sync_block_all("all", 10)
        if SPLITS == 1:
            tle.dsa.ascend.sync_block_all("all", 10)
    with tle.scope(core_mode="vector"):
        sub = tle.dsa.ascend.sub_vec_id()
        vp = pid * 2 + sub
        kk = tl.arange(0, PK)
        if SPLITS > 1:
            decode_route_projection(
                Q1,
                S1,
                IDs,
                work,
                pid,
                sub,
                M * T,
                G,
                SPLITS,
                RAW_DECODE=RAW_DECODE,
                CONTIG_BN512=CONTIG_BN512,
            )
        else:
            for route in range(vp, M * T, G * 2):
                expert = tl.load(IDs + route).to(tl.int32)
                tl.store(ep + route, expert)
                x = tl.load(X + (route // T) * K + kk, kk < K, other=0)
                tl.store(ax + route * SM * K + kk, x, kk < K)
                for row in range(1, SM):
                    tl.store(ax + (route * SM + row) * K + kk, 0, kk < K)
            tle.dsa.ascend.sync_block_all("all", 10)
            dequantize_weights(
                Q1,
                S1,
                ep,
                work,
                pid,
                sub,
                2 * N,
                K,
                BN1,
                M * T * (2 * N // BN1),
                G,
                False,
                BITS,
                RAW_DECODE=RAW_DECODE,
            )
        tle.dsa.ascend.sync_block_all("all", 10)
        for act_block in range(vp, M * T * SM * tl.cdiv(N, 256), G * 2):
            act_row = act_block // tl.cdiv(N, 256)
            act_col = act_block % tl.cdiv(N, 256) * 256 + tl.arange(0, 256)
            if SPLITS > 1:
                # Accumulate partial products in FP32, then apply the original
                # activation dtype boundary before evaluating SwiGLU in FP32.
                av = tl.full((256,), 0, tl.float32)
                bv = tl.full((256,), 0, tl.float32)
                for part in tl.static_range(SPLITS):
                    base = (act_row * SPLITS + part) * 512 + act_col
                    av += tl.load(h + base)
                    bv += tl.load(h + base + 256)
                av = av.to(X.dtype.element_ty).to(tl.float32)
                bv = bv.to(X.dtype.element_ty).to(tl.float32)
            else:
                av = tl.load(h + act_row * N * 2 + act_col, act_col < N, other=0).to(
                    tl.float32
                )
                bv = tl.load(
                    h + act_row * N * 2 + act_col + N, act_col < N, other=0
                ).to(tl.float32)
            value = silu_mul(av, bv)
            tl.store(a + act_row * N + act_col, value, act_col < N)
        tle.dsa.ascend.sync_block_all("all", 10)
        dequantize_weights(
            Q2,
            S2,
            ep,
            work,
            pid,
            sub,
            K,
            N,
            BN2,
            M * T * (K // BN2),
            G,
            False,
            BITS,
            K_MAJOR=K_MAJOR,
            RAW_DECODE=RAW_DECODE,
            CONTIG_BN512=CONTIG_BN512,
            CROSS_PREFETCH=CROSS_PREFETCH,
            ALL_ACTIVE=True,
        )
        tle.dsa.ascend.sync_block_all("all", 10)
        COLUMNS: tl.constexpr = 512 if SPLITS > 1 else 256
        for combine_block in range(vp, M * tl.cdiv(K, COLUMNS), G * 2):
            combine_row = combine_block // tl.cdiv(K, COLUMNS)
            combine_col = combine_block % tl.cdiv(K, COLUMNS) * COLUMNS + tl.arange(
                0, COLUMNS
            )
            total = tl.full((COLUMNS,), 0, tl.float32)
            for j in tl.range(T, loop_unroll_factor=T if SPLITS > 1 and T <= 8 else 1):
                restore_route = combine_row * T + j
                zv = tl.load(
                    z + restore_route * SM * K + combine_col, combine_col < K, other=0
                ).to(tl.float32)
                prob = tl.load(P + restore_route).to(tl.float32)
                total = total + zv * prob
            tl.store(O + combine_row * K + combine_col, total, combine_col < K)
        if SPLITS == 1:
            tle.dsa.ascend.sync_block_all("all", 10)


@triton.jit
def project_route_intervals(
    A,
    Q,
    S,
    IDs,
    Work,
    Partial,
    K: tl.constexpr,
    N: tl.constexpr,
    R: tl.constexpr,
    TOP: tl.constexpr,
    GRID: tl.constexpr,
    VECTOR: tl.constexpr,
    RAW_DECODE: tl.constexpr = False,
    CONTIG_BN512: tl.constexpr = False,
):
    # Partition the flattened (route, output tile, K pair) space across cores.
    # A core writes one FP32 fragment for each output tile its interval touches.
    pid = tl.program_id(0)
    K_MAJOR: tl.constexpr = Q.dtype.element_ty == tl.int8
    pairs: tl.constexpr = K // 256
    tiles: tl.constexpr = R * (N // 512)
    total: tl.constexpr = tiles * pairs
    start = pid * total // GRID
    stop = (pid + 1) * total // GRID
    iteration = 0
    for tile in range(start // pairs, tl.cdiv(stop, pairs)):
        route = tile // (N // 512)
        first_pair = tl.maximum(0, start - tile * pairs)
        stop_pair = tl.minimum(pairs, stop - tile * pairs)
        if VECTOR:
            col = (tile % (N // 512)) * 512
            expert = tl.load(IDs + route).to(tl.int32)
            offset = first_pair * 2 * N
            iteration = dequantize_k_stages(
                Q + offset * 128,
                S + offset,
                Work,
                expert,
                col,
                pid,
                tle.dsa.ascend.sub_vec_id(),
                iteration,
                N,
                K,
                512,
                8,
                groups=2 * (stop_pair - first_pair),
                K_MAJOR=K_MAJOR,
                RAW_DECODE=RAW_DECODE,
                CONTIG_BN512=CONTIG_BN512,
            )
        else:
            row = A + (route // TOP) * K
            k_offsets = tl.arange(0, 128)[None, :]
            if K_MAJOR and CONTIG_BN512:
                ki = tl.arange(0, 128)
                ni256 = tl.arange(0, 256)
                acc_l = tl.full((1, 256), 0, tl.float32)
                acc_r = tl.full((1, 256), 0, tl.float32)
                for pair in range(first_pair, stop_pair):
                    a0 = tl.load(row + pair * 256 + k_offsets)
                    sync_ring_wait("vector", "cube", 2)
                    s0 = Work + (pid * 4 + (iteration & 3)) * 128 * 512
                    b0_l = tl.load(s0 + ki[:, None] * 256 + ni256[None, :])
                    b0_r = tl.load(s0 + 32768 + ki[:, None] * 256 + ni256[None, :])
                    sync_ring_set("cube", "vector", 3)
                    a1 = tl.load(row + pair * 256 + 128 + k_offsets)
                    sync_ring_wait("vector", "cube", 2)
                    s1 = Work + (pid * 4 + ((iteration + 1) & 3)) * 128 * 512
                    b1_l = tl.load(s1 + ki[:, None] * 256 + ni256[None, :])
                    b1_r = tl.load(s1 + 32768 + ki[:, None] * 256 + ni256[None, :])
                    sync_ring_set("cube", "vector", 3)
                    acc_l = tl.dot(a0, b0_l, acc_l)
                    acc_r = tl.dot(a0, b0_r, acc_r)
                    acc_l = tl.dot(a1, b1_l, acc_l)
                    acc_r = tl.dot(a1, b1_r, acc_r)
                    iteration += 2
                tl.store(Partial + (tile + pid) * 512 + ni256[None, :], acc_l)
                tl.store(Partial + (tile + pid) * 512 + 256 + ni256[None, :], acc_r)
            else:
                acc = tl.full((1, 512), 0, tl.float32)
                for pair in range(first_pair, stop_pair):
                    a0 = tl.load(row + pair * 256 + k_offsets)
                    b0 = load_cube_weight_stage(
                        Work, pid, iteration, 512, K_MAJOR=K_MAJOR
                    )
                    a1 = tl.load(row + pair * 256 + 128 + k_offsets)
                    b1 = load_cube_weight_stage(
                        Work, pid, iteration + 1, 512, K_MAJOR=K_MAJOR
                    )
                    acc = tl.dot(a0, b0, acc)
                    acc = tl.dot(a1, b1, acc)
                    iteration += 2
                tl.store(
                    Partial + (tile + pid) * 512 + tl.arange(0, 512)[None, :], acc
                )
    if VECTOR:
        drain_weight_ring(
            iteration, 4 if K_MAJOR or Work.dtype.element_ty == tl.float16 else 2
        )


@triton.jit
def read_route_projection(
    Partial,
    tile,
    lanes,
    K: tl.constexpr,
    TILES: tl.constexpr,
    GRID: tl.constexpr,
    DTYPE: tl.constexpr,
):
    # Invert the integer interval partition. Fragments for a tile are adjacent
    # at tile + core_id and are added in their original K order.
    pairs: tl.constexpr = K // 256
    total: tl.constexpr = TILES * pairs
    first = tl.cdiv((tile * pairs + 1) * GRID, total) - 1
    last = tl.cdiv((tile + 1) * pairs * GRID, total) - 1
    offset = Partial + (tile + first) * 512 + lanes
    value = tl.load(offset)
    for fragment in range(1, last - first + 1):
        value += tl.load(offset + fragment * 512)
    return value.to(DTYPE).to(tl.float32)


@triton.jit(do_not_specialize=["WEIGHT_OFFSET"])
def small_route_interval_kernel(
    X,
    Q1,
    S1,
    Q2,
    S2,
    IDs,
    Probabilities,
    Work,
    GateUp,
    Activated,
    Projected,
    Output,
    K: tl.constexpr,
    N: tl.constexpr,
    M: tl.constexpr,
    T: tl.constexpr,
    GRID: tl.constexpr,
    WEIGHT_OFFSET=0,
    RAW_DECODE: tl.constexpr = False,
    CONTIG_BN512: tl.constexpr = False,
):
    routes: tl.constexpr = M * T
    with tle.scope(core_mode="cube"):
        project_route_intervals(
            X,
            Q1,
            S1,
            IDs,
            Work,
            GateUp,
            K,
            2 * N,
            routes,
            T,
            GRID,
            False,
            CONTIG_BN512=CONTIG_BN512,
        )
        tle.dsa.ascend.sync_block_all("all", 10)
        tle.dsa.ascend.sync_block_all("all", 10)
        project_route_intervals(
            Activated,
            Q2,
            S2,
            IDs,
            Work,
            Projected,
            N,
            K,
            routes,
            1,
            GRID,
            False,
            CONTIG_BN512=CONTIG_BN512,
        )
        tle.dsa.ascend.sync_block_all("all", 10)
    with tle.scope(core_mode="vector"):
        Q1 = streaming_weight_pointer(Q1, WEIGHT_OFFSET)
        S1 = streaming_weight_pointer(S1, WEIGHT_OFFSET)
        Q2 = streaming_weight_pointer(Q2, WEIGHT_OFFSET)
        S2 = streaming_weight_pointer(S2, WEIGHT_OFFSET)
        vector_id = 2 * tl.program_id(0) + tle.dsa.ascend.sub_vec_id()
        project_route_intervals(
            X,
            Q1,
            S1,
            IDs,
            Work,
            GateUp,
            K,
            2 * N,
            routes,
            T,
            GRID,
            True,
            RAW_DECODE=RAW_DECODE,
            CONTIG_BN512=CONTIG_BN512,
        )
        tle.dsa.ascend.sync_block_all("all", 10)
        lanes = tl.arange(0, 256)
        for block in range(vector_id, routes * (N // 256), 2 * GRID):
            route = block // (N // 256)
            col = block % (N // 256) * 256
            tile = route * (2 * N // 512) + col // 512
            gate = read_route_projection(
                GateUp,
                tile,
                col % 512 + lanes,
                K,
                routes * (2 * N // 512),
                GRID,
                X.dtype.element_ty,
            )
            up = read_route_projection(
                GateUp,
                tile + N // 512,
                col % 512 + lanes,
                K,
                routes * (2 * N // 512),
                GRID,
                X.dtype.element_ty,
            )
            tl.store(Activated + route * N + col + lanes, silu_mul(gate, up))
        tle.dsa.ascend.sync_block_all("all", 10)
        project_route_intervals(
            Activated,
            Q2,
            S2,
            IDs,
            Work,
            Projected,
            N,
            K,
            routes,
            1,
            GRID,
            True,
            RAW_DECODE=RAW_DECODE,
            CONTIG_BN512=CONTIG_BN512,
        )
        tle.dsa.ascend.sync_block_all("all", 10)
        for block in range(vector_id, M * (K // 256), 2 * GRID):
            row = block // (K // 256)
            col = block % (K // 256) * 256
            acc = tl.full((256,), 0, tl.float32)
            for slot in range(T):
                route = row * T + slot
                tile = route * (K // 512) + col // 512
                value = read_route_projection(
                    Projected,
                    tile,
                    col % 512 + lanes,
                    N,
                    routes * (K // 512),
                    GRID,
                    X.dtype.element_ty,
                )
                acc += value * tl.load(Probabilities + route).to(tl.float32)
            tl.store(Output + row * K + col + lanes, acc)


@lru_cache(maxsize=128)
def small_route_workspace_sizes(m, k, n, t, g, bits, first_columns, second_columns):
    r = m * t
    sm = 1 if bits == 8 else 16
    sizes = (
        r * sm * k,
        r * sm * 2 * n,
        r * sm * n,
        r * sm * k,
        g
        * (4 if max(first_columns, second_columns) == 512 else 2)
        * max(first_columns, second_columns)
        * GROUP_SIZE,
    )
    return sizes


def small_route_moe(x, w1, w2, s1, s2, p, ids, out, bits):
    m, k = x.shape
    n = s1.shape[2] // 2
    t = ids.shape[1]
    g = get_device_core_counts(x.device)[0]
    fp16_int8 = bits == 8 and x.dtype == torch.float16
    split_projection = bits == 8 and k == 4096 and n == 256
    wide_projection = (
        bits == 8
        and k % 1024 == 0
        and n % 1024 == 0
        and (fp16_int8 or supports_cann91_pipeline())
    )
    if wide_projection:
        routes = m * t
        g = min(
            g, routes * (2 * n // 512) * (k // 256), routes * (k // 512) * (n // 256)
        )
        # Each of the G-1 interval boundaries adds at most one extra fragment.
        gate_up = torch.empty(
            routes * 2 * n + (g - 1) * 512, device=x.device, dtype=torch.float32
        )
        projected = torch.empty(
            routes * k + (g - 1) * 512, device=x.device, dtype=torch.float32
        )
        activated = torch.empty((routes, n), device=x.device, dtype=x.dtype)
        stages = 4 if fp16_int8 or w1.ndim == 5 else 2
        decode_buffer = torch.empty(
            g * stages * 512 * 128, device=x.device, dtype=x.dtype
        )
        contig_bn512 = (
            _env_int("FLAGGEMS_ASCEND_MARLIN_CONTIG_BN512", 1) != 0
            and w1.dtype == torch.int8
        )
        small_route_interval_kernel[(g,)](
            x,
            w1,
            s1,
            w2,
            s2,
            ids,
            p,
            decode_buffer,
            gate_up,
            activated,
            projected,
            out,
            k,
            n,
            m,
            t,
            g,
            WEIGHT_OFFSET=weight_cache_offset(resolve_device_index(x.device)),
            RAW_DECODE=supports_raw_decode(),
            CONTIG_BN512=contig_bn512,
            disable_auto_inject_block_sync=True,
            num_warps=1,
            enable_fp_fusion=False,
            multibuffer=False,
            **no_auto_blockify_kwargs(),
        )
        return
    first_columns = (
        512
        if split_projection and m * t > g // 2
        else (256 if bits == 8 or k > 4096 else GROUP_SIZE)
    )
    second_columns = min(k & -k, 512 if split_projection else 256)
    sizes = small_route_workspace_sizes(
        m, k, n, t, g, bits, first_columns, second_columns
    )
    splits = (16 if m * t <= g else 4) if split_projection else 1
    if splits > 1:
        meta = ids
        buffers = [
            x,
            torch.empty((m * t, splits, 2 * n), device=x.device, dtype=torch.float32),
        ]
        buffers.extend(
            torch.empty(size, device=x.device, dtype=x.dtype) for size in sizes[2:]
        )
    else:
        meta = torch.empty(m * t, device=x.device, dtype=torch.int32)
        buffers = [torch.empty(size, device=x.device, dtype=x.dtype) for size in sizes]
    contig_bn512 = (
        splits > 1
        and _env_int("FLAGGEMS_ASCEND_MARLIN_CONTIG_BN512", 1) != 0
        and w1.dtype == torch.int8
    )
    cross_prefetch = False
    small_fused_kernel[(g,)](
        x,
        w1,
        s1,
        w2,
        s2,
        ids,
        p,
        meta,
        *buffers,
        out,
        k,
        n,
        m,
        t,
        g,
        triton.next_power_of_2(k),
        second_columns,
        bits,
        first_columns,
        SPLITS=splits,
        RAW_DECODE=supports_raw_decode(),
        CONTIG_BN512=contig_bn512,
        CROSS_PREFETCH=cross_prefetch,
        disable_auto_inject_block_sync=True,
        num_warps=1,
        enable_fp_fusion=False,
        multibuffer=False,
        **no_auto_blockify_kwargs(),
    )


@triton.jit(do_not_specialize=["N", "TOTAL", "E"])
def silu_kernel(
    H,
    Offsets,
    O,
    N,
    TOTAL,
    E,
    RB: tl.constexpr,
    NC: tl.constexpr,
    TileExperts=None,
    Counts=None,
    BM: tl.constexpr = 128,
):
    active = TOTAL // N
    if Offsets is not None:
        active = tl.load(Offsets + E)
    for block in range(
        tl.program_id(0), tl.cdiv(active, RB) * tl.cdiv(N, NC), tl.num_programs(0)
    ):
        row = (block // tl.cdiv(N, NC)) * RB
        col = (block % tl.cdiv(N, NC)) * NC
        input_rows = active
        if TileExperts is not None:
            expert = tl.load(TileExperts + row // BM)
            input_rows = tl.load(Offsets + expert) + tl.load(Counts + expert)
        pa = tl.make_block_ptr(
            H,
            shape=(input_rows, 2 * N),
            strides=(2 * N, 1),
            offsets=(row, col),
            block_shape=(RB, NC),
            order=(1, 0),
        )
        pb = tl.make_block_ptr(
            H,
            shape=(input_rows, 2 * N),
            strides=(2 * N, 1),
            offsets=(row, col + N),
            block_shape=(RB, NC),
            order=(1, 0),
        )
        po = tl.make_block_ptr(
            O,
            shape=(active, N),
            strides=(N, 1),
            offsets=(row, col),
            block_shape=(RB, NC),
            order=(1, 0),
        )
        a = tl.load(pa, boundary_check=(0, 1), padding_option="zero").to(tl.float32)
        b = tl.load(pb, boundary_check=(0, 1), padding_option="zero").to(tl.float32)
        out = silu_mul(a, b)
        tl.store(po, out.to(O.dtype.element_ty), boundary_check=(0, 1))


@triton.jit
def _route_pos(Inv, route, HAS_INV: tl.constexpr):
    if HAS_INV:
        return tl.load(Inv + route).to(tl.int64)
    return route


@triton.jit
def _combine_pow2_chunk(
    A,
    P,
    Inv,
    O,
    route_base,
    row_out_base,
    K: tl.constexpr,
    T: tl.constexpr,
    HAS_INV: tl.constexpr,
    CHUNK: tl.constexpr,
    COL_OFF: tl.constexpr,
):
    cols = COL_OFF + tl.arange(0, CHUNK)
    pos0 = _route_pos(Inv, route_base, HAS_INV)
    with tle.dsa.hint(inter_no_alias=True):
        cur0 = tl.load(A + pos0 * K + cols)
    if T > 1:
        pos1 = _route_pos(Inv, route_base + 1, HAS_INV)
        with tle.dsa.hint(inter_no_alias=True):
            cur1 = tl.load(A + pos1 * K + cols)
    else:
        cur1 = cur0
    if T > 2:
        pos2 = _route_pos(Inv, route_base + 2, HAS_INV)
        with tle.dsa.hint(inter_no_alias=True):
            v_next = tl.load(A + pos2 * K + cols)
    else:
        v_next = cur1
    prob0 = tl.load(P + route_base).to(tl.float32)
    total = cur0.to(tl.float32) * prob0
    cur0 = cur1
    cur1 = v_next
    for t in tl.static_range(1, T):
        if t + 2 < T:
            posn = _route_pos(Inv, route_base + t + 2, HAS_INV)
            with tle.dsa.hint(inter_no_alias=True):
                v_next = tl.load(A + posn * K + cols)
        else:
            v_next = cur1
        probt = tl.load(P + route_base + t).to(tl.float32)
        total = total + cur0.to(tl.float32) * probt
        cur0 = cur1
        cur1 = v_next
    # Static unrolling / algebraic folding can leave -0.0; normalize to +0.0.
    total = tl.where(total == 0.0, 0.0, total)
    with tle.dsa.hint(inter_no_alias=True):
        tl.store(O + row_out_base + cols, total.to(O.dtype.element_ty))


@triton.jit(do_not_specialize=["OUTPUT_STRIDE", "M"])
def combine_pow2_chunks_kernel(
    A,
    P,
    Inv,
    O,
    K: tl.constexpr,
    OUTPUT_STRIDE,
    T: tl.constexpr,
    M,
    HAS_INV: tl.constexpr,
):
    # Pure Triton/TLE router combine: unmasked compile-time power-of-2 bit chunks
    # (4096/2048/1024/512/256) with a 3-slot sliding-window gather prefetch,
    # exact t=0..T-1 FP32 accumulation, and -0.0 -> +0.0 normalization.
    tl.static_assert(K >= 256 and K % 256 == 0 and K <= 8192 and T >= 1 and T <= 10)
    pid = tl.program_id(0)
    nprogs = tl.num_programs(0)
    base = M // nprogs
    rem = M % nprogs
    start_m = pid * base + tl.minimum(pid, rem)
    end_m = start_m + base + tl.where(pid < rem, 1, 0)
    os64 = tl.full((), 0, tl.int64) + OUTPUT_STRIDE
    for row in range(start_m, end_m):
        row64 = tl.full((), 0, tl.int64) + row
        route_base = row64 * T
        row_out_base = row64 * os64
        if K >= 4096:
            _combine_pow2_chunk(
                A, P, Inv, O, route_base, row_out_base, K, T, HAS_INV, 4096, 0
            )
        if K >= 8192:
            _combine_pow2_chunk(
                A, P, Inv, O, route_base, row_out_base, K, T, HAS_INV, 4096, 4096
            )
        if (K & 2048) != 0:
            _combine_pow2_chunk(
                A,
                P,
                Inv,
                O,
                route_base,
                row_out_base,
                K,
                T,
                HAS_INV,
                2048,
                (K // 4096) * 4096,
            )
        if (K & 1024) != 0:
            _combine_pow2_chunk(
                A,
                P,
                Inv,
                O,
                route_base,
                row_out_base,
                K,
                T,
                HAS_INV,
                1024,
                (K // 2048) * 2048,
            )
        if (K & 512) != 0:
            _combine_pow2_chunk(
                A,
                P,
                Inv,
                O,
                route_base,
                row_out_base,
                K,
                T,
                HAS_INV,
                512,
                (K // 1024) * 1024,
            )
        if (K & 256) != 0:
            _combine_pow2_chunk(
                A,
                P,
                Inv,
                O,
                route_base,
                row_out_base,
                K,
                T,
                HAS_INV,
                256,
                (K // 512) * 512,
            )


@triton.jit(do_not_specialize=["K", "OUTPUT_STRIDE", "M"])
def combine_kernel(
    A,
    P,
    Inv,
    O,
    K,
    OUTPUT_STRIDE,
    T: tl.constexpr,
    M,
    B: tl.constexpr,
    HAS_INV: tl.constexpr,
    PREFETCH_ROWS: tl.constexpr = False,
):
    if PREFETCH_ROWS:
        # Queue the indirect BF16 loads before the ordered FP32 reduction.
        tl.static_assert(HAS_INV and B <= 4096 and T <= 10)
        cols = tl.arange(0, B)
        for row in range(tl.program_id(0), M, tl.num_programs(0)):
            values = ()
            for t in tl.static_range(T):
                pos = tl.load(Inv + row * T + t)
                values += (tl.load(A + pos * B + cols),)
            total = tl.full((B,), 0, tl.float32)
            for t in tl.static_range(T):
                prob = tl.load(P + row * T + t).to(tl.float32)
                total += values[t].to(tl.float32) * prob
            # Static unrolling may fold away the initial +0 and leave a -0.
            total = tl.where(total == 0.0, 0.0, total)
            tl.store(O + row * OUTPUT_STRIDE + cols, total)
        return
    UNROLL: tl.constexpr = T if A.dtype.element_ty == tl.float16 and T <= 8 else 1
    k64 = tl.full((), 0, tl.int64) + K
    os64 = tl.full((), 0, tl.int64) + OUTPUT_STRIDE
    tiles_k = tl.cdiv(K, B)
    for block in range(tl.program_id(0), M * tiles_k, tl.num_programs(0)):
        row = block // tiles_k
        cols = block % tiles_k * B + tl.arange(0, B)
        acc = tl.full((B,), 0, tl.float32)
        for t in tl.range(T, loop_unroll_factor=UNROLL):
            route = row * T + t
            pos = route
            if HAS_INV:
                pos = tl.load(Inv + route)
            prob = tl.load(P + route).to(tl.float32)
            a = tl.load(A + pos.to(tl.int64) * k64 + cols, cols < K, other=0).to(
                tl.float32
            )
            acc += a * prob
        tl.store(O + row.to(tl.int64) * os64 + cols, acc, cols < K)


def apply_swiglu(
    h, out, off=None, b=32, tile_experts=None, counts=None, bm=128, multibuffer=False
):
    silu_kernel[(get_device_core_counts(h.device)[1],)](
        h,
        off,
        out,
        out.shape[1],
        out.numel(),
        off.numel() - 1 if off is not None else -1,
        b,
        min(out.shape[1], 256),
        tile_experts,
        counts,
        bm,
        num_warps=1,
        multibuffer=multibuffer,
        enable_fp_fusion=False,
        **no_auto_blockify_kwargs(),
    )


def combine_expert_outputs(a, p, out, inv=None, b=4096, prefetch_rows=False):
    m, k = out.shape
    topk = p.shape[1]
    if (
        m > 0
        and a.dtype in (torch.bfloat16, torch.float16)
        and a.dtype == out.dtype
        and k >= 256
        and k % 256 == 0
        and k <= 8192
        and 1 <= topk <= 10
        and a.stride(0) == k
        and a.stride(1) == 1
        and out.stride(1) == 1
        and p.is_contiguous()
        and (inv is None or inv.is_contiguous())
    ):
        grid = min(m, get_device_core_counts(a.device)[1])
        combine_pow2_chunks_kernel[(grid,)](
            a,
            p,
            inv if inv is not None else p,
            out,
            k,
            out.stride(0),
            topk,
            m,
            inv is not None,
            num_warps=1,
            multibuffer=True,
            enable_fp_fusion=False,
            **no_auto_blockify_kwargs(),
        )
        return
    combine_kernel[(get_device_core_counts(a.device)[1],)](
        a,
        p,
        inv if inv is not None else p,
        out,
        k,
        out.stride(0),
        topk,
        m,
        min(b, triton.next_power_of_2(k)),
        inv is not None,
        PREFETCH_ROWS=prefetch_rows,
        num_warps=1,
        multibuffer=True,
        enable_fp_fusion=False,
        **no_auto_blockify_kwargs(),
    )


@triton.jit(do_not_specialize=["K", "T", "TILES"])
def pack_kernel(
    X,
    R,
    C,
    Offsets,
    Experts,
    O,
    K,
    T,
    BM: tl.constexpr,
    TILES,
    BR: tl.constexpr,
    PK: tl.constexpr,
    SKIP_PAD: tl.constexpr = False,
):
    k64 = tl.full((), 0, tl.int64) + K
    kk = tl.arange(0, PK)
    for task in range(tl.program_id(0), TILES * (BM // BR), tl.num_programs(0)):
        tile = task // (BM // BR)
        ex = tl.load(Experts + tile)
        if ex >= 0:
            begin = tl.load(Offsets + ex)
            count = tl.load(C + ex)
            row = task * BR + tl.arange(0, BR)
            local = row - begin
            if (not SKIP_PAD) or (task * BR - begin < count):
                route = tl.load(R + row, local < count, other=0)
                x = tl.load(
                    X + (route // T).to(tl.int64)[:, None] * k64 + kk[None, :],
                    (local < count)[:, None] & (kk < K)[None, :],
                    other=0,
                )
                if SKIP_PAD:
                    tl.store(
                        O + row.to(tl.int64)[:, None] * k64 + kk[None, :],
                        x,
                        (local < count)[:, None] & (kk < K)[None, :],
                    )
                else:
                    tl.store(
                        O + row.to(tl.int64)[:, None] * k64 + kk[None, :],
                        x,
                        (kk < K)[None, :],
                    )


@triton.jit
def _scatter_seg_pow2_chunk(
    X,
    Inv,
    Out,
    src_base,
    inv_base,
    SEG_START,
    hit_mask,
    K: tl.constexpr,
    T: tl.constexpr,
    CHUNK: tl.constexpr,
    COL_OFF: tl.constexpr,
):
    cols = COL_OFF + tl.arange(0, CHUNK)
    with tle.dsa.hint(inter_no_alias=True):
        x = tl.load(X + src_base + cols)
    for r in tl.static_range(T):
        if (hit_mask & (1 << r)) != 0:
            row = tl.load(Inv + inv_base + r)
            dst_off = (row - SEG_START).to(tl.int64) * K
            with tle.dsa.hint(inter_no_alias=True):
                tl.store(Out + dst_off + cols, x)


@triton.jit(do_not_specialize=["M", "SEG_START", "SEG_ROWS"])
def scatter_seg_tokens_kernel(
    X,
    Inv,
    Out,
    M,
    SEG_START,
    SEG_ROWS,
    K: tl.constexpr,
    T: tl.constexpr,
):
    # Pure Triton/TLE segmented token scatter: filters Inv[m*T + 0..T-1] against
    # [SEG_START, SEG_START + SEG_ROWS) into a bitmask, reads X[m] once per active
    # power-of-2 chunk, and scatters directly to matching local destinations.
    tl.static_assert(K >= 128 and K % 128 == 0 and K <= 8192 and T >= 1 and T <= 10)
    pid = tl.program_id(0)
    nprogs = tl.num_programs(0)
    base = M // nprogs
    rem = M % nprogs
    start_m = pid * base + tl.minimum(pid, rem)
    end_m = start_m + base + tl.where(pid < rem, 1, 0)
    seg_end = SEG_START + SEG_ROWS
    for token in range(start_m, end_m):
        tok64 = tl.full((), 0, tl.int64) + token
        inv_base = tok64 * T
        hit_mask = tl.full((), 0, tl.int32)
        for r in tl.static_range(T):
            row = tl.load(Inv + inv_base + r)
            hit = (row >= SEG_START) & (row < seg_end)
            hit_mask = hit_mask | tl.where(hit, 1 << r, 0)
        if hit_mask != 0:
            src_base = tok64 * K
            if K >= 4096:
                _scatter_seg_pow2_chunk(
                    X, Inv, Out, src_base, inv_base, SEG_START, hit_mask, K, T, 4096, 0
                )
            if K >= 8192:
                _scatter_seg_pow2_chunk(
                    X,
                    Inv,
                    Out,
                    src_base,
                    inv_base,
                    SEG_START,
                    hit_mask,
                    K,
                    T,
                    4096,
                    4096,
                )
            if (K & 2048) != 0:
                _scatter_seg_pow2_chunk(
                    X,
                    Inv,
                    Out,
                    src_base,
                    inv_base,
                    SEG_START,
                    hit_mask,
                    K,
                    T,
                    2048,
                    (K // 4096) * 4096,
                )
            if (K & 1024) != 0:
                _scatter_seg_pow2_chunk(
                    X,
                    Inv,
                    Out,
                    src_base,
                    inv_base,
                    SEG_START,
                    hit_mask,
                    K,
                    T,
                    1024,
                    (K // 2048) * 2048,
                )
            if (K & 512) != 0:
                _scatter_seg_pow2_chunk(
                    X,
                    Inv,
                    Out,
                    src_base,
                    inv_base,
                    SEG_START,
                    hit_mask,
                    K,
                    T,
                    512,
                    (K // 1024) * 1024,
                )
            if (K & 256) != 0:
                _scatter_seg_pow2_chunk(
                    X,
                    Inv,
                    Out,
                    src_base,
                    inv_base,
                    SEG_START,
                    hit_mask,
                    K,
                    T,
                    256,
                    (K // 512) * 512,
                )
            if (K & 128) != 0:
                _scatter_seg_pow2_chunk(
                    X,
                    Inv,
                    Out,
                    src_base,
                    inv_base,
                    SEG_START,
                    hit_mask,
                    K,
                    T,
                    128,
                    (K // 256) * 256,
                )


def pack_hidden_states(x, r, c, off, e, out, bm, t, br=4, skip_pad=False):
    if x.shape[0] * t <= c.numel() * bm // 2:
        # Sparse routing produces mostly padding: skip input loads for zero rows.
        pack_rows_kernel[(min(e.numel(), get_device_core_counts(x.device)[1]),)](
            x,
            r,
            c,
            off,
            e,
            out,
            x.shape[1],
            t,
            bm,
            e.numel(),
            triton.next_power_of_2(x.shape[1]),
            num_warps=1,
            multibuffer=False,
            **no_auto_blockify_kwargs(),
        )
        return
    # Padded 8192-column dense loads need room for masks and temporary buffers.
    if x.shape[1] > 4096:
        br = min(br, 2)
    pack_kernel[(get_device_core_counts(x.device)[1],)](
        x,
        r,
        c,
        off,
        e,
        out,
        x.shape[1],
        t,
        bm,
        e.numel(),
        br,
        triton.next_power_of_2(x.shape[1]),
        SKIP_PAD=skip_pad,
        num_warps=1,
        multibuffer=True,
        **no_auto_blockify_kwargs(),
    )


@triton.jit(do_not_specialize=["K", "T", "TILES"])
def pack_rows_kernel(
    X,
    R,
    C,
    Offsets,
    Experts,
    O,
    K,
    T,
    BM: tl.constexpr,
    TILES,
    PK: tl.constexpr,
):
    kk = tl.arange(0, PK)
    for tile in range(tl.program_id(0), TILES, tl.num_programs(0)):
        ex = tl.load(Experts + tile)
        if ex >= 0:
            begin = tl.load(Offsets + ex)
            count = tl.load(C + ex)
            for row in range(BM):
                local = tile * BM + row - begin
                value = tl.full((PK,), 0, X.dtype.element_ty)
                if local < count:
                    route = tl.load(R + tile * BM + row)
                    value = tl.load(X + (route // T) * K + kk, kk < K, other=0)
                tl.store(O + (tile * BM + row) * K + kk, value, kk < K)


@triton.jit(do_not_specialize=["E"])
def write_expert_offsets(Counts, Offsets, E, EP: tl.constexpr, BM: tl.constexpr):
    ei = tl.arange(0, EP)
    count = tl.load(Counts + ei, ei < E, other=0)
    padded = tl.cdiv(count, BM) * BM
    end = tl.cumsum(padded)
    tl.store(Offsets + ei, end - padded, ei < E)
    total = tl.sum(padded, 0)
    tl.store(Offsets + E, total)


@triton.jit
def _scatter_row_pow2_chunk(
    X,
    Inv,
    PackedX,
    src_base,
    inv_base,
    K: tl.constexpr,
    T: tl.constexpr,
    CHUNK: tl.constexpr,
    COL_OFF: tl.constexpr,
):
    cols = COL_OFF + tl.arange(0, CHUNK)
    with tle.dsa.hint(inter_no_alias=True):
        x = tl.load(X + src_base + cols)
    for r in tl.static_range(T):
        pos = tl.load(Inv + inv_base + r).to(tl.int64)
        with tle.dsa.hint(inter_no_alias=True):
            tl.store(PackedX + pos * K + cols, x)


@triton.jit(do_not_specialize=["M"])
def scatter_token_rows(X, Inv, PackedX, M, K: tl.constexpr, T: tl.constexpr):
    tl.static_assert(K >= 128 and K % 128 == 0 and K <= 8192 and T >= 1 and T <= 10)
    pid = tl.program_id(0)
    nprogs = tl.num_programs(0)
    base = M // nprogs
    rem = M % nprogs
    start_m = pid * base + tl.minimum(pid, rem)
    end_m = start_m + base + tl.where(pid < rem, 1, 0)
    for token in range(start_m, end_m):
        tok64 = tl.full((), 0, tl.int64) + token
        inv_base = tok64 * T
        src_base = tok64 * K
        if K >= 4096:
            _scatter_row_pow2_chunk(X, Inv, PackedX, src_base, inv_base, K, T, 4096, 0)
        if K >= 8192:
            _scatter_row_pow2_chunk(
                X, Inv, PackedX, src_base, inv_base, K, T, 4096, 4096
            )
        if (K & 2048) != 0:
            _scatter_row_pow2_chunk(
                X, Inv, PackedX, src_base, inv_base, K, T, 2048, (K // 4096) * 4096
            )
        if (K & 1024) != 0:
            _scatter_row_pow2_chunk(
                X, Inv, PackedX, src_base, inv_base, K, T, 1024, (K // 2048) * 2048
            )
        if (K & 512) != 0:
            _scatter_row_pow2_chunk(
                X, Inv, PackedX, src_base, inv_base, K, T, 512, (K // 1024) * 1024
            )
        if (K & 256) != 0:
            _scatter_row_pow2_chunk(
                X, Inv, PackedX, src_base, inv_base, K, T, 256, (K // 512) * 512
            )
        if (K & 128) != 0:
            _scatter_row_pow2_chunk(
                X, Inv, PackedX, src_base, inv_base, K, T, 128, (K // 256) * 256
            )


@triton.jit
def _zero_pad_pow2_chunk(
    PackedX,
    first_pad,
    end,
    K: tl.constexpr,
    CHUNK: tl.constexpr,
    COL_OFF: tl.constexpr,
    PAD_ROWS: tl.constexpr,
):
    cols = COL_OFF + tl.arange(0, CHUNK)
    zeros = tl.full((CHUNK,), 0, PackedX.dtype.element_ty)
    if PAD_ROWS > 1:
        zero_rows = tl.full((PAD_ROWS, CHUNK), 0, PackedX.dtype.element_ty)
        pad_lane = tl.arange(0, PAD_ROWS)
        tail_begin = first_pad + (end - first_pad) // PAD_ROWS * PAD_ROWS
        for row in range(first_pad, tail_begin, PAD_ROWS):
            row64 = tl.full((), 0, tl.int64) + row
            with tle.dsa.hint(inter_no_alias=True):
                tl.store(
                    PackedX + (row64 + pad_lane[:, None]) * K + cols[None, :],
                    zero_rows,
                )
    else:
        tail_begin = first_pad
    for row in range(tail_begin, end):
        row64 = tl.full((), 0, tl.int64) + row
        with tle.dsa.hint(inter_no_alias=True):
            tl.store(PackedX + row64 * K + cols, zeros)


@triton.jit(do_not_specialize=["E"])
def zero_expert_padding(Counts, Offsets, PackedX, E, BM: tl.constexpr, K: tl.constexpr):
    tl.static_assert(K >= 128 and K % 128 == 0 and K <= 8192)
    PAD_BIG: tl.constexpr = 8 if (BM >= 32 and K > 4096) else (16 if BM >= 32 else 1)
    PAD_SMALL: tl.constexpr = 16 if BM >= 32 else 1
    for expert in range(tl.program_id(0), E, tl.num_programs(0)):
        count = tl.load(Counts + expert)
        begin = tl.load(Offsets + expert)
        end = tl.load(Offsets + expert + 1)
        first_pad = begin + count
        if first_pad < end:
            if K >= 4096:
                _zero_pad_pow2_chunk(PackedX, first_pad, end, K, 4096, 0, PAD_BIG)
            if K >= 8192:
                _zero_pad_pow2_chunk(PackedX, first_pad, end, K, 4096, 4096, PAD_BIG)
            if (K & 2048) != 0:
                _zero_pad_pow2_chunk(
                    PackedX, first_pad, end, K, 2048, (K // 4096) * 4096, PAD_SMALL
                )
            if (K & 1024) != 0:
                _zero_pad_pow2_chunk(
                    PackedX, first_pad, end, K, 1024, (K // 2048) * 2048, PAD_SMALL
                )
            if (K & 512) != 0:
                _zero_pad_pow2_chunk(
                    PackedX, first_pad, end, K, 512, (K // 1024) * 1024, PAD_SMALL
                )
            if (K & 256) != 0:
                _zero_pad_pow2_chunk(
                    PackedX, first_pad, end, K, 256, (K // 512) * 512, PAD_SMALL
                )
            if (K & 128) != 0:
                _zero_pad_pow2_chunk(
                    PackedX, first_pad, end, K, 128, (K // 256) * 256, PAD_SMALL
                )


@triton.jit(do_not_specialize=["start", "rows", "E"])
def clip_expert_ranges(
    Counts, Offsets, LocalCounts, LocalOffsets, start, rows, E, EP: tl.constexpr
):
    expert = tl.arange(0, EP)
    begin = tl.load(Offsets + expert, expert < E, other=0)
    count = tl.load(Counts + expert, expert < E, other=0)
    local_begin = tl.minimum(rows, tl.maximum(0, begin - start))
    local_end = tl.minimum(rows, tl.maximum(0, begin + count - start))
    tl.store(LocalCounts + expert, local_end - local_begin, expert < E)
    tl.store(LocalOffsets + expert, local_begin, expert < E)
    tl.store(
        LocalOffsets + E, tl.minimum(rows, tl.maximum(0, tl.load(Offsets + E) - start))
    )


