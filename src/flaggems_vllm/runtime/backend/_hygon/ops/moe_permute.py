# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
"""Stable grouped-MoE routing and packed activation movement on Hygon DCUs."""

from functools import lru_cache

import torch
import triton
import triton.language as tl

from flaggems_vllm.ops.moe_permute import _reserve_native_fields, _route
from flaggems_vllm.ops.moe_permute import moe_permute as _generic_moe_permute


@triton.jit
def _write_maps(
    IDS,
    INV,
    FWD,
    KEYS,
    ORDER,
    MAPPED,
    CAST,
    row,
    key,
    dst,
    mask,
    R: tl.constexpr,
    L: tl.constexpr,
    EP: tl.constexpr,
):
    tl.store(INV + row, dst, mask)
    tl.store(FWD + dst, tl.where((not EP) | (key < L), row, R), mask)
    if ORDER is not None:
        tl.store(ORDER + dst, row, mask)
        tl.store(KEYS + dst, key, mask)
        if EP:
            tl.store(MAPPED + row, key, mask)
        if CAST is not None:
            tl.store(CAST + row, tl.load(IDS + row, mask, other=0).to(tl.int32), mask)


@triton.jit(
    do_not_specialize_on_alignment=[
        "IDS",
        "MAP",
        "SCALE",
        "SOUT",
        "INV",
        "FWD",
        "OFF",
        "KEYS",
        "ORDER",
        "MAPPED",
        "CAST",
    ]
)
def _decode(
    X,
    IDS,
    MAP,
    SCALE,
    Y,
    SOUT,
    INV,
    FWD,
    OFF,
    KEYS,
    ORDER,
    MAPPED,
    CAST,
    R: tl.constexpr,
    H: tl.constexpr,
    K: tl.constexpr,
    E: tl.constexpr,
    L: tl.constexpr,
    S: tl.constexpr,
    BR: tl.constexpr,
    BH: tl.constexpr,
):
    p = tl.program_id(0)
    rows = tl.arange(0, BR)
    keys = _route(IDS, MAP, rows, R, E, MAP is not None)
    if p <= L:
        tl.store(OFF + p, tl.sum(((rows < R) & (keys < p)).to(tl.int32)))
    if p < R:
        key = _route(IDS, MAP, p, R, E, MAP is not None)
        dst = tl.sum(
            ((rows < R) & ((keys < key) | ((keys == key) & (rows < p)))).to(tl.int32)
        )
        _write_maps(
            IDS,
            INV,
            FWD,
            KEYS,
            ORDER,
            MAPPED,
            CAST,
            p,
            key,
            dst,
            True,
            R,
            L,
            MAP is not None,
        )
        if MAP is None or key < L:
            col = tl.arange(0, BH)
            v = tl.load(X + (p // K) * H + col, col < H, other=0)
            tl.store(Y + dst * H + col, v, col < H)
        if S:
            sc = tl.arange(0, triton.next_power_of_2(S))
            token = tl.where((MAP is None) | (key < L), p, R - 1) // K
            v = tl.load(SCALE + token * S + sc, sc < S, other=0)
            tl.store(SOUT + dst * S + sc, v, sc < S)


@triton.jit(
    do_not_specialize_on_alignment=[
        "IDS",
        "MAP",
        "INV",
        "FWD",
        "OFF",
        "KEYS",
        "ORDER",
        "MAPPED",
        "CAST",
    ]
)
def _plan(
    IDS,
    MAP,
    INV,
    FWD,
    OFF,
    KEYS,
    ORDER,
    MAPPED,
    CAST,
    R: tl.constexpr,
    E: tl.constexpr,
    L: tl.constexpr,
    B: tl.constexpr,
):
    expert = tl.program_id(0)
    row = tl.arange(0, B)
    key = _route(IDS, MAP, row, R, E, MAP is not None)
    key = tl.maximum(0, tl.minimum(key, 2 * E if MAP is not None else E))
    match = (row < R) & (key == expert)
    start = tl.sum(((row < R) & (key < expert)).to(tl.int32))
    if expert <= L:
        tl.store(OFF + expert, start)
    dst = start + tl.cumsum(match.to(tl.int32)) - 1
    _write_maps(
        IDS,
        INV,
        FWD,
        KEYS,
        ORDER,
        MAPPED,
        CAST,
        row,
        key,
        dst,
        match,
        R,
        L,
        MAP is not None,
    )


@triton.jit(do_not_specialize_on_alignment=["INV", "FWD", "OFF", "SCALE", "SOUT"])
def _copy_rows(
    X,
    Y,
    INV,
    FWD,
    OFF,
    SCALE,
    SOUT,
    R: tl.constexpr,
    H: tl.constexpr,
    K: tl.constexpr,
    L: tl.constexpr,
    EP: tl.constexpr,
    S: tl.constexpr,
    M: tl.constexpr,
    B: tl.constexpr,
):
    tile = tl.program_id(0)
    tiles: tl.constexpr = tl.cdiv(H, B)
    first = tile // tiles * M
    row = first + tl.arange(0, M)
    col = tile % tiles * B + tl.arange(0, B)
    if EP:
        live = tl.load(OFF + L).to(tl.int32)
    else:
        live = R
    if first < live:
        if EP:
            src = tl.load(FWD + row, row < live, other=0) // K
            dst = row
        else:
            src = row // K
            dst = tl.load(INV + row, row < R, other=0)
        mask = (row[:, None] < live) & (col[None, :] < H)
        x = tl.load(X + src[:, None] * H + col[None, :], mask, other=0)
        tl.store(Y + dst[:, None] * H + col[None, :], x, mask)
    if S and tile % tiles == 0:
        src = tl.minimum(tl.load(FWD + row, row < R, other=0), R - 1) // K
        sc = tl.arange(0, triton.next_power_of_2(S))
        mask = (row[:, None] < R) & (sc[None, :] < S)
        scales = tl.load(SCALE + src[:, None] * S + sc[None, :], mask, other=0)
        tl.store(SOUT + row[:, None] * S + sc[None, :], scales, mask)


@triton.jit(do_not_specialize_on_alignment=["IDS", "MAP"])
def _partition(
    IDS,
    MAP,
    BUF,
    R: tl.constexpr,
    E: tl.constexpr,
    N: tl.constexpr,
    B: tl.constexpr,
    BINS: tl.constexpr,
):
    part = tl.program_id(0)
    lane = tl.arange(0, B)
    row = part * B + lane
    key = _route(IDS, MAP, row, R, E, MAP is not None)
    key = tl.maximum(0, tl.minimum(key, 2 * E if MAP is not None else E))
    # BW masks the high bits of histogram indices. Put padding in the last
    # real bin and subtract its count before computing the exclusive scan.
    expert = tl.arange(0, BINS)
    sort_key = tl.where(row < R, key, BINS - 1)
    hist = tl.histogram(sort_key, BINS)
    hist -= tl.where(expert == BINS - 1, tl.maximum((part + 1) * B - R, 0), 0)
    before = tl.cumsum(hist) - hist
    tl.store(BUF + R + expert * N + part, (before << 16) | hist)
    ordered = tl.sort(sort_key * B + lane, descending=False)
    src = part * B + ordered % B
    rank = lane - tl.gather(before, ordered // B, axis=0)
    tl.store(BUF + src, rank, src < R)


@triton.jit(do_not_specialize_on_alignment=["OFF"])
def _prefix(BUF, OFF, R: tl.constexpr, N: tl.constexpr, L: tl.constexpr):
    expert = tl.program_id(0)
    part = tl.arange(0, triton.next_power_of_2(N))
    ptr = BUF + R + expert * N + part
    packed = tl.load(ptr, part < N, other=0)
    counts = packed & 65535
    start = tl.sum(packed >> 16)
    tl.store(ptr, start + tl.cumsum(counts) - counts, part < N)
    if expert <= L:
        tl.store(OFF + expert, start)


@triton.jit(
    do_not_specialize_on_alignment=[
        "IDS",
        "MAP",
        "SCALE",
        "SOUT",
        "INV",
        "FWD",
        "KEYS",
        "ORDER",
        "MAPPED",
        "CAST",
    ]
)
def _scatter(
    X,
    Y,
    IDS,
    MAP,
    BUF,
    SCALE,
    SOUT,
    INV,
    FWD,
    KEYS,
    ORDER,
    MAPPED,
    CAST,
    R: tl.constexpr,
    H: tl.constexpr,
    K: tl.constexpr,
    E: tl.constexpr,
    L: tl.constexpr,
    S: tl.constexpr,
    N: tl.constexpr,
    PART: tl.constexpr,
    M: tl.constexpr,
    B: tl.constexpr,
):
    tile = tl.program_id(0)
    tiles: tl.constexpr = tl.cdiv(H, B) if X is not None else 1
    row = tile // tiles * M + tl.arange(0, M)
    key = _route(IDS, MAP, row, R, E, MAP is not None)
    key = tl.maximum(0, tl.minimum(key, 2 * E if MAP is not None else E))
    pos = key * N + row // PART
    dst = tl.load(BUF + R + pos, row < R, other=0) + tl.load(
        BUF + row, row < R, other=0
    )
    if tile % tiles == 0:
        _write_maps(
            IDS,
            INV,
            FWD,
            KEYS,
            ORDER,
            MAPPED,
            CAST,
            row,
            key,
            dst,
            row < R,
            R,
            L,
            MAP is not None,
        )
        if S:
            sc = tl.arange(0, triton.next_power_of_2(S))
            token = tl.where((MAP is None) | (key < L), row, R - 1) // K
            mask = (row[:, None] < R) & (sc[None, :] < S)
            v = tl.load(SCALE + token[:, None] * S + sc[None, :], mask, other=0)
            tl.store(SOUT + dst[:, None] * S + sc[None, :], v, mask)
    if X is not None:
        col = tile % tiles * B + tl.arange(0, B)
        live = (row < R) & ((MAP is None) | (key < L))
        mask = live[:, None] & (col[None, :] < H)
        x = tl.load(X + (row // K)[:, None] * H + col[None, :], mask, other=0)
        tl.store(Y + dst[:, None] * H + col[None, :], x, mask)


@triton.jit(do_not_specialize_on_alignment=["FWD", "OFF"])
def _gather_local(
    X,
    Y,
    FWD,
    OFF,
    H: tl.constexpr,
    K: tl.constexpr,
    L: tl.constexpr,
    M: tl.constexpr,
    B: tl.constexpr,
):
    # EP can discard most routes. Schedule only the live prefix on a bounded
    # grid; the contents of the expert map can change between calls.
    live = tl.load(OFF + L).to(tl.int32)
    tiles: tl.constexpr = tl.cdiv(H, B)
    for tile in range(tl.program_id(0), tl.cdiv(live, M) * tiles, tl.num_programs(0)):
        row = tile // tiles * M + tl.arange(0, M)
        col = tile % tiles * B + tl.arange(0, B)
        src = tl.load(FWD + row, row < live, other=0) // K
        mask = (row[:, None] < live) & (col[None, :] < H)
        v = tl.load(X + src[:, None] * H + col[None, :], mask, other=0)
        tl.store(Y + row[:, None] * H + col[None, :], v, mask)


_DTYPES = (
    torch.float16,
    torch.float32,
    torch.bfloat16,
    torch.uint8,
    torch.float8_e4m3fn,
    torch.float8_e5m2,
)


@lru_cache(maxsize=2048)
def _launcher(kernel, device_index, grid, types, meta, warps):
    """Cache compiled code per DCU, never a tensor, result or execution stream."""
    compiled = kernel.warmup(*types, *meta, grid=grid, num_warps=warps)
    return compiled[grid + (1,) * (3 - len(grid))]


@lru_cache(maxsize=2048)
def _schedule(
    device_index, rows, width, topk, experts, local, scale_width, id_type, ep, scratch
):
    """Compile a shape once. The returned launches resolve the current stream on each call."""
    i32 = torch.int32
    map_type = i32 if ep else None
    scale_type = torch.float32 if scale_width else None
    scratch_types = (
        i32 if scratch else None,
        i32 if scratch else None,
        i32 if ep and scratch else None,
        i32 if id_type != i32 and scratch else None,
    )

    def bind(kernel, programs, types, meta, warps=4):
        run = _launcher(kernel, device_index, (programs,), types, meta, warps)

        def launch(*pointers):
            run(*pointers, *meta)

        return launch

    if rows <= 2048 and width <= 8192:
        decode = bind(
            _decode,
            max(rows, local + 1),
            (
                i32,
                id_type,
                map_type,
                scale_type,
                i32,
                scale_type,
                i32,
                i32,
                torch.int64,
                *scratch_types,
            ),
            (
                rows,
                width,
                topk,
                experts,
                local,
                scale_width,
                triton.next_power_of_2(rows),
                triton.next_power_of_2(width),
            ),
            # Two wavefronts suffice for short dense reductions and row copies on BW.
            2 if not ep and max(rows, width) <= 1024 else 4,
        )

        def run_decode(
            x, y, ids, mapping, scale, out_scale, inv, fwd, off, fields, buf
        ):
            decode(x, ids, mapping, scale, y, out_scale, inv, fwd, off, *fields)

        return run_decode, 0

    num_bins = 2 * experts + 1 if ep else experts + 1
    columns = min(1024, triton.next_power_of_2(width))
    col_tiles = triton.cdiv(width, columns)
    warps = 8 if width >= 1024 else 4

    if rows <= 8192:
        plan = bind(
            _plan,
            num_bins,
            (id_type, map_type, i32, i32, torch.int64, *scratch_types),
            (rows, experts, local, triton.next_power_of_2(rows)),
        )
        tile_rows = 32 if width <= 128 else 4
        copy = bind(
            _copy_rows,
            triton.cdiv(rows, tile_rows) * col_tiles,
            (i32, i32, i32, i32, torch.int64, scale_type, scale_type),
            (rows, width, topk, local, ep, scale_width, tile_rows, columns),
            warps,
        )

        def run_plan(x, y, ids, mapping, scale, out_scale, inv, fwd, off, fields, buf):
            plan(ids, mapping, inv, fwd, off, *fields)
            copy(x, y, inv, fwd, off, scale, out_scale)

        return run_plan, 0

    block = 256
    parts = triton.cdiv(rows, block)
    bins = triton.next_power_of_2(num_bins)
    partition = bind(
        _partition, parts, (id_type, map_type, i32), (rows, experts, parts, block, bins)
    )
    prefix = bind(_prefix, bins, (i32, torch.int64), (rows, parts, local))
    # Wide EP rows are cheaper to gather in destination order after routing.
    gather = ep and width >= 512
    if gather:
        tile_rows, tiles, act_type = 128, 1, None
        copy = bind(
            _gather_local,
            320,
            (i32, i32, i32, torch.int64),
            (width, topk, local, 4, 512),
        )
    else:
        tile_rows, tiles, act_type = 16 if width <= 128 else 4, col_tiles, i32
    scatter = bind(
        _scatter,
        triton.cdiv(rows, tile_rows) * tiles,
        (
            act_type,
            act_type,
            id_type,
            map_type,
            i32,
            scale_type,
            scale_type,
            i32,
            i32,
            *scratch_types,
        ),
        (
            rows,
            width,
            topk,
            experts,
            local,
            scale_width,
            parts,
            block,
            tile_rows,
            columns,
        ),
        warps,
    )

    def run_partition(x, y, ids, mapping, scale, out_scale, inv, fwd, off, fields, buf):
        partition(ids, mapping, buf)
        prefix(buf, off)
        scatter(
            None if gather else x,
            None if gather else y,
            ids,
            mapping,
            buf,
            scale,
            out_scale,
            inv,
            fwd,
            *fields,
        )
        if gather:
            copy(x, y, fwd, off)

    return run_partition, rows + parts * bins


def moe_permute(
    hidden_states,
    a1q_scale,
    topk_ids,
    n_expert,
    n_local_expert=-1,
    expert_map=None,
    permuted_hidden_states=None,
    scratch=None,
):
    x, ids, scale = hidden_states, topk_ids, a1q_scale
    local = n_expert if n_local_expert == -1 else n_local_expert
    rows = ids.numel()
    device = x.device
    row_bytes = x.size(1) * x.element_size() if x.ndim == 2 else 0
    out = permuted_hidden_states
    if not (
        x.ndim == ids.ndim == 2
        and x.shape[0] == ids.shape[0]
        and device.type == "cuda"
        and device == ids.device
        and device.index == torch.cuda.current_device()
        and x.dtype in _DTYPES
        and ids.dtype in (torch.int32, torch.int64)
        and x.is_contiguous()
        and ids.is_contiguous()
        and x.data_ptr() % 16 == 0
        and 0 < rows <= 65536
        and 0 < n_expert <= 256
        and 0 <= local <= n_expert
        and x.shape[1] > 0
        and row_bytes % 16 == 0
        and rows * row_bytes < 2**31
        and (
            expert_map is None
            or (
                expert_map.device == x.device
                and expert_map.dtype == torch.int32
                and expert_map.is_contiguous()
                and expert_map.numel() >= n_expert
            )
        )
        and (
            scale is None
            or scale.ndim <= 1
            or (
                scale.device == x.device
                and scale.dtype == torch.float32
                and scale.ndim == 2
                and scale.is_contiguous()
                and not scale.is_neg()
                and scale.size(0) >= x.size(0)
                and 0 < scale.size(1) <= 128
            )
        )
        and (
            out is None
            or (
                out.device == device
                and out.dtype == x.dtype
                and out.shape == (rows, x.size(1))
                and out.is_contiguous()
                and out.data_ptr() % 16 == 0
                and out.untyped_storage().data_ptr() != x.untyped_storage().data_ptr()
            )
        )
    ):
        return _generic_moe_permute(
            x,
            scale,
            ids,
            n_expert,
            n_local_expert,
            expert_map,
            permuted_hidden_states,
            scratch,
        )
    topk, hidden = ids.size(1), x.size(1)
    width = row_bytes // 4
    if out is None:
        out = x.new_empty((rows, hidden))
    # The two activation pointers carry packed 32-bit words for all dtypes.
    # Their rows are 16-byte aligned and all addressed spans fit 32-bit indices.
    keys = order = mapped = cast = None
    if scratch is None:
        inv = ids.new_empty((rows,), dtype=torch.int32)
        fwd = torch.empty_like(inv)
        offsets = ids.new_empty((local + 1,), dtype=torch.int64)
    else:
        assert x.device == scratch.device
        assert n_expert == scratch.num_experts
        assert local == scratch.num_local_experts
        _reserve_native_fields(scratch, rows)
        inv, fwd = scratch.inv_permuted_idx, scratch.permuted_idx
        if inv.numel() != rows:
            inv, fwd = inv[:rows], fwd[:rows]
        offsets = scratch.expert_first_token_offset
        keys, order = scratch.permuted_experts_id, scratch.sorted_row_idx
        mapped = scratch.topk_ids_for_sort if expert_map is not None else None
        cast = scratch.topk_ids_int32 if ids.dtype != torch.int32 else None

    scale_width = scale.size(1) if scale is not None and scale.ndim > 1 else 0
    scale_out = scale.new_empty((rows, scale_width)) if scale_width else scale
    run, workspace_size = _schedule(
        device.index,
        rows,
        width,
        topk,
        n_expert,
        local,
        scale_width,
        ids.dtype,
        expert_map is not None,
        scratch is not None,
    )
    workspace = None
    if workspace_size:
        workspace = getattr(scratch, "_hygon_route_buffer", None)
        if workspace is None or workspace.numel() < workspace_size:
            workspace = inv.new_empty((workspace_size,))
            if scratch is not None:
                scratch._hygon_route_buffer = workspace
    run(
        x,
        out,
        ids,
        expert_map,
        scale if scale_width else None,
        scale_out if scale_width else None,
        inv,
        fwd,
        offsets,
        (keys, order, mapped, cast),
        workspace,
    )
    return out, scale_out, offsets, inv, fwd
