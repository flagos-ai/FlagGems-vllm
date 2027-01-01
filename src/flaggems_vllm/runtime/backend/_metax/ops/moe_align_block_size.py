# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors

import logging

import torch
import triton
import triton.language as tl

from flaggems_vllm.ops.moe_align_block_size import (
    _moe_align_block_size_triton_4stage,
    moe_align_block_size_stage2_vec,
    moe_align_block_size_stage3,
    moe_align_block_size_stage4,
)
from flaggems_vllm.runtime import torch_device_fn
from flaggems_vllm.utils import libentry

logger = logging.getLogger(__name__)


@triton.jit
def _load_owned_routes(
    topk_ids, expert_map, offsets, num_routes, EXPERTS: tl.constexpr
):
    global_ids = tl.load(topk_ids + offsets, mask=offsets < num_routes, other=-1)
    local_ids = tl.load(
        expert_map + global_ids,
        mask=(global_ids >= 0) & (global_ids < EXPERTS),
        other=-1,
    )
    owned = (local_ids >= 0) & (local_ids < EXPERTS)
    return global_ids.to(tl.int32), owned


@triton.jit
def _count_owned_routes(
    topk_ids, expert_map, offsets, num_routes, EXPERTS: tl.constexpr
):
    global_ids, owned = _load_owned_routes(
        topk_ids, expert_map, offsets, num_routes, EXPERTS
    )
    # Keep global-ID order so local remapping does not change block ordering.
    counts = tl.histogram(tl.where(owned, global_ids, 0), EXPERTS)
    invalid_count = tl.sum((~owned).to(tl.int32), axis=0)
    return counts - tl.where(tl.arange(0, EXPERTS) == 0, invalid_count, 0)


@triton.jit
def _count_route_tiles(
    topk_ids,
    expert_map,
    partial_counts,
    num_routes,
    EXPERTS: tl.constexpr,
    TILE: tl.constexpr,
):
    tile = tl.program_id(0)
    offsets = tile * TILE + tl.arange(0, TILE)
    counts = _count_owned_routes(topk_ids, expert_map, offsets, num_routes, EXPERTS)
    tl.store(partial_counts + tile * EXPERTS + tl.arange(0, EXPERTS), counts)


@triton.jit
def _write_aligned_blocks(
    topk_ids,
    expert_map,
    sorted_ids,
    expert_ids,
    num_tokens_post_pad,
    cursors,
    partial_counts,
    num_routes,
    capacity,
    num_expert_slots,
    EXPERTS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    TILE: tl.constexpr,
    COUNT_TILES: tl.constexpr,
):
    pid = tl.program_id(0)
    offsets = tl.arange(0, TILE)
    if pid == 0:
        experts = tl.arange(0, EXPERTS)
        num_tiles = tl.cdiv(num_routes, TILE)
        if COUNT_TILES > 0:
            tile = tl.arange(0, COUNT_TILES)[:, None]
            counts_by_tile = tl.load(
                partial_counts + tile * EXPERTS + experts[None, :],
                mask=tile < num_tiles,
                other=0,
            )
            counts = tl.sum(counts_by_tile, axis=0)
        else:
            counts = tl.full((EXPERTS,), 0, tl.int32)
            for tile in range(num_tiles):
                counts += _count_owned_routes(
                    topk_ids, expert_map, tile * TILE + offsets, num_routes, EXPERTS
                )
        blocks = tl.cdiv(counts, BLOCK_SIZE)
        starts = tl.cumsum(blocks) - blocks
        tl.store(cursors + experts, starts * BLOCK_SIZE)
        total_blocks = tl.sum(blocks, axis=0)
        tl.store(num_tokens_post_pad, total_blocks * BLOCK_SIZE)

        for tile in range(tl.cdiv(num_expert_slots, TILE)):
            slots = tile * TILE + offsets
            tl.store(
                expert_ids + slots,
                -1,
                mask=(slots >= total_blocks) & (slots < num_expert_slots),
            )
        local_ids = tl.load(expert_map + experts)
        for block in range(tl.max(blocks, axis=0)):
            tl.store(expert_ids + starts + block, local_ids, mask=block < blocks)
    else:
        slots = (pid - 1) * TILE + offsets
        tl.store(sorted_ids + slots, num_routes, mask=slots < capacity)


@triton.jit
def _scatter_owned_routes(
    topk_ids,
    expert_map,
    sorted_ids,
    cursors,
    num_routes,
    EXPERTS: tl.constexpr,
    TILE: tl.constexpr,
):
    offsets = tl.program_id(0) * TILE + tl.arange(0, TILE)
    global_ids, owned = _load_owned_routes(
        topk_ids, expert_map, offsets, num_routes, EXPERTS
    )
    cursor = cursors + tl.where(owned, global_ids, 0)
    slots = tl.atomic_add(cursor, 1, mask=owned, sem="relaxed")
    tl.store(sorted_ids + tl.where(owned, slots, 0), offsets, mask=owned)


def align_local_experts(topk_ids, block_size, num_experts, expert_map, pad_sorted_ids):
    if not (
        num_experts == 256
        and topk_ids.ndim == 2
        and topk_ids.shape[1] == 8
        and topk_ids.shape[0] <= 4096
        and type(block_size) is int
        and 1 <= block_size <= 128
        and topk_ids.dtype in (torch.int32, torch.int64)
        and topk_ids.device.type == "cuda"
        and topk_ids.is_contiguous()
        and expert_map.shape == (num_experts,)
        and expert_map.dtype == torch.int32
        and expert_map.device == topk_ids.device
        and expert_map.is_contiguous()
    ):
        raise NotImplementedError(
            "MetaX local expert alignment requires 256 experts, contiguous "
            "INT32/INT64 Top8 routes with at most 4096 rows, block size 1..128 "
            "and a contiguous INT32 expert map on the routes device"
        )

    num_routes = topk_ids.numel()
    capacity = min(num_routes * block_size, num_routes + num_experts * (block_size - 1))
    num_expert_slots = triton.cdiv(capacity, block_size)
    if pad_sorted_ids:
        capacity = num_expert_slots * block_size

    options = {"dtype": torch.int32, "device": topk_ids.device}
    sorted_ids = torch.empty((capacity,), **options)
    expert_ids = torch.empty((num_expert_slots,), **options)
    if not num_routes:
        return sorted_ids, expert_ids, torch.zeros((1,), **options)

    total = torch.empty((1,), **options)
    cursors = torch.empty((num_experts,), **options)
    # Small batches count inline. Larger batches use one histogram per route tile.
    tile = 256
    num_tiles = triton.cdiv(num_routes, tile)
    count_tiles = triton.next_power_of_2(num_tiles) if num_routes > 1024 else 0
    with torch_device_fn.device(topk_ids.device):
        if count_tiles:
            partial_counts = torch.empty((num_tiles, num_experts), **options)
            _count_route_tiles[(num_tiles,)](
                topk_ids,
                expert_map,
                partial_counts,
                num_routes,
                num_experts,
                tile,
                num_warps=4,
            )
        else:
            partial_counts = None
        _write_aligned_blocks[(1 + triton.cdiv(capacity, tile),)](
            topk_ids,
            expert_map,
            sorted_ids,
            expert_ids,
            total,
            cursors,
            partial_counts,
            num_routes,
            capacity,
            num_expert_slots,
            num_experts,
            block_size,
            tile,
            count_tiles,
            num_warps=4,
        )
        _scatter_owned_routes[(num_tiles,)](
            topk_ids,
            expert_map,
            sorted_ids,
            cursors,
            num_routes,
            num_experts,
            tile,
            num_warps=4,
        )
    return sorted_ids, expert_ids, total


@libentry()
@triton.jit
def _count_routes(Ids, Counts, N: tl.constexpr, R: tl.constexpr):
    offsets = tl.arange(0, R)
    ids = tl.load(Ids + offsets, offsets < N, other=-1)
    expert = tl.program_id(0)
    count = tl.sum(((offsets < N) & (ids == expert)).to(tl.int32), 0)
    tl.store(Counts + expert, count)


@libentry()
@triton.jit
def _scatter_routes(
    Ids,
    Counts,
    Sorted,
    Experts,
    Total,
    N: tl.constexpr,
    E: tl.constexpr,
    B: tl.constexpr,
    CAP: tl.constexpr,
    ECAP: tl.constexpr,
    R: tl.constexpr,
):
    expert = tl.program_id(0)
    es = tl.arange(0, E)
    counts = tl.load(Counts + es)
    padded = tl.cdiv(counts, B) * B
    start = tl.sum(tl.where(es < expert, padded, 0), 0)
    count = tl.sum(tl.where(es == expert, counts, 0), 0)
    end = start + tl.cdiv(count, B) * B
    total = tl.sum(padded, 0)

    offsets = tl.arange(0, R)
    ids = tl.load(Ids + offsets, offsets < N, other=-1)
    match = (offsets < N) & (ids == expert)
    rank = tl.cumsum(match.to(tl.int32), 0) - 1
    tl.store(Sorted + start + rank, offsets, match)
    # Padding writes are disjoint from valid-route writes, including between warps.
    for base in range(tl.cdiv(N + B - 1, 256)):
        off = base * 256 + tl.arange(0, 256)
        tl.store(Sorted + start + off, N, (off >= count) & (start + off < end))
    blocks = tl.arange(0, triton.next_power_of_2(triton.cdiv(N, B) + 1))
    tl.store(Experts + start // B + blocks, expert, start // B + blocks < end // B)
    if expert == 0:
        tl.store(Total, total)
    for base in range(tl.cdiv(CAP, E * 256)):
        off = total + (base * E + expert) * 256 + tl.arange(0, 256)
        tl.store(Sorted + off, N, off < CAP)
    for base in range(tl.cdiv(ECAP, E)):
        off = total // B + base * E + expert
        tl.store(Experts + off, -1, off < ECAP)


@libentry()
@triton.jit
def _stage1_with_init(
    Ids,
    Counts,
    Cumsum,
    Sorted,
    Experts,
    E: tl.constexpr,
    N: tl.constexpr,
    TOKENS: tl.constexpr,
    CAP: tl.constexpr,
    ECAP: tl.constexpr,
    SORTED_TILE: tl.constexpr,
    EXPERT_TILE: tl.constexpr,
):
    pid = tl.program_id(0)
    es = tl.arange(0, E)
    # Each CTA owns one count row; row zero is the exclusive-prefix identity.
    tl.store(Counts + (pid + 1) * E + es, 0)
    if pid == 0:
        tl.store(Counts + es, 0)
        tl.store(Cumsum, 0)
    tl.debug_barrier()
    offsets = pid * SORTED_TILE + tl.arange(0, SORTED_TILE)
    tl.store(Sorted + offsets, N, offsets < CAP)
    offsets = pid * EXPERT_TILE + tl.arange(0, EXPERT_TILE)
    tl.store(Experts + offsets, -1, offsets < ECAP)
    offsets = pid * TOKENS + tl.arange(0, TOKENS)
    ids = tl.load(Ids + offsets, offsets < N, other=-1)
    valid = (ids >= 0) & (ids < E)
    safe_ids = tl.where(valid, ids, 0)
    tl.atomic_add(Counts + (pid + 1) * E + safe_ids, 1, mask=valid)


def moe_align_block_size(
    topk_ids,
    block_size,
    num_experts,
    expert_map=None,
    pad_sorted_ids=False,
    SUPPORT_ATOMIC_MASK=True,
    *,
    ignore_invalid_experts=False,
    compact=False,
):
    """Align routes without TLE. The fused MoE caller uses compact small-batch buffers."""
    logger.debug("GEMS_METAX MOE_ALIGN_BLOCK_SIZE")
    if ignore_invalid_experts and expert_map is not None:
        return align_local_experts(
            topk_ids, block_size, num_experts, expert_map, pad_sorted_ids
        )

    n = topk_ids.numel()
    capacity = n + num_experts * (block_size - 1)
    if pad_sorted_ids:
        capacity = triton.cdiv(capacity, block_size) * block_size
    if compact and n < num_experts:
        capacity = min(capacity, n * block_size)
    sorted_ids = torch.empty(capacity, dtype=torch.int32, device=topk_ids.device)
    expert_ids = torch.empty(
        triton.cdiv(capacity, block_size), dtype=torch.int32, device=topk_ids.device
    )
    total = torch.empty(1, dtype=torch.int32, device=topk_ids.device)
    if (
        num_experts != 256
        or expert_map is not None
        or not topk_ids.is_contiguous()
        or not SUPPORT_ATOMIC_MASK
    ):
        _moe_align_block_size_triton_4stage(
            topk_ids.contiguous(),
            num_experts,
            block_size,
            sorted_ids,
            expert_ids,
            total,
            SUPPORT_ATOMIC_MASK=SUPPORT_ATOMIC_MASK,
        )
        if expert_map is not None:
            expert_ids = expert_map[expert_ids]
        return sorted_ids, expert_ids, total
    if n <= 512:
        counts = torch.empty(num_experts, dtype=torch.int32, device=topk_ids.device)
        r = triton.next_power_of_2(max(n, 1))
        _count_routes[(num_experts,)](topk_ids, counts, n, r, num_warps=4, num_stages=1)
        _scatter_routes[(num_experts,)](
            topk_ids,
            counts,
            sorted_ids,
            expert_ids,
            total,
            n,
            num_experts,
            block_size,
            capacity,
            expert_ids.numel(),
            r,
            num_warps=4,
            num_stages=1,
        )
    else:
        cumsum = torch.empty(num_experts + 1, dtype=torch.int32, device=topk_ids.device)
        counts = torch.empty(
            (num_experts + 1, num_experts), dtype=torch.int32, device=topk_ids.device
        )
        tokens = triton.next_power_of_2(triton.cdiv(n, num_experts))
        _stage1_with_init[(num_experts,)](
            topk_ids,
            counts,
            cumsum,
            sorted_ids,
            expert_ids,
            num_experts,
            n,
            tokens,
            capacity,
            expert_ids.numel(),
            triton.next_power_of_2(triton.cdiv(capacity, num_experts)),
            triton.next_power_of_2(triton.cdiv(expert_ids.numel(), num_experts)),
            num_warps=4,
            num_stages=1,
        )
        moe_align_block_size_stage2_vec[(num_experts,)](
            counts, num_experts, num_warps=4, num_stages=1
        )
        moe_align_block_size_stage3[(1,)](
            total,
            counts,
            cumsum,
            num_experts,
            num_experts,
            block_size,
            num_warps=4,
            num_stages=1,
        )
        moe_align_block_size_stage4[(num_experts,)](
            topk_ids,
            sorted_ids,
            expert_ids,
            counts,
            cumsum,
            num_experts,
            block_size,
            n,
            tokens,
            SUPPORT_ATOMIC_MASK=SUPPORT_ATOMIC_MASK,
            num_warps=4,
            num_stages=1,
        )
    return sorted_ids, expert_ids, total
