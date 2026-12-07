# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors

import torch
import triton
import triton.language as tl

from flaggems_vllm.runtime import torch_device_fn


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
