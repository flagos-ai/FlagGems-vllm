# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors

import torch
import triton
import triton.language as tl

from . import _qsa_generic_mma, _qsa_vendor_triton
from ._qsa_generic_mma import _generic_mma, _merge_mma
from ._qsa_grouped_mma import _grouped_mma
from ._qsa_paired_subpages import _mapped_mma
from ._qsa_subpages import _check_inputs


@triton.jit
def _read_groups(
    indices,
    row,
    stride,
    WIDTH: tl.constexpr,
    GROUP_TILE: tl.constexpr,
    TRUST_GROUPS: tl.constexpr,
):
    count = tl.load(indices + row * stride + WIDTH)
    count = tl.minimum(tl.maximum(count, 0), WIDTH)
    first_col = tl.arange(0, GROUP_TILE) * 4
    first = tl.load(indices + row * stride + first_col, first_col < count, other=-1)
    if TRUST_GROUPS:
        grouped = True
    else:
        lane = tl.arange(0, 4)
        columns = first_col[:, None] + lane[None, :]
        tokens = tl.load(indices + row * stride + columns, columns < count, other=-1)
        consecutive = ((first >= 0) & (first % 4 == 0))[:, None] & (
            tokens == first[:, None] + lane[None, :]
        )
        invalid_group = (first[:, None] < 0) & (tokens < 0)
        mismatch = (columns < count) & ~(consecutive | invalid_group)
        grouped = tl.sum(tl.sum(mismatch.to(tl.int32), 1), 0) == 0
    return count, first, grouped


@triton.jit
def _row_is_grouped(
    indices, row, stride, WIDTH: tl.constexpr, GROUP_TILE: tl.constexpr
):
    _, _, grouped = _read_groups(indices, row, stride, WIDTH, GROUP_TILE, False)
    return grouped


@triton.jit
def _prepare_subpages(
    indices,
    table,
    requests,
    flags,
    subpages,
    index_stride,
    table_stride,
    num_requests,
    num_pages,
    WIDTH: tl.constexpr,
    GROUP_TILE: tl.constexpr,
    FULL_GROUP_TILE: tl.constexpr,
    SUBPAGES: tl.constexpr,
    PAGE: tl.constexpr,
    TABLE_WIDTH: tl.constexpr,
    TRUST_GROUPS: tl.constexpr,
    SORT_SUBPAGES: tl.constexpr,
):
    row = tl.program_id(0)
    if TRUST_GROUPS:
        count, first, grouped = _read_groups(
            indices, row, index_stride, WIDTH, FULL_GROUP_TILE, True
        )
    else:
        count, first, grouped = _read_groups(
            indices, row, index_stride, WIDTH, GROUP_TILE, False
        )
    if not TRUST_GROUPS:
        tl.store(flags + row, grouped.to(tl.int8))
    if grouped:
        group = tl.arange(0, FULL_GROUP_TILE)
        if not TRUST_GROUPS and FULL_GROUP_TILE != GROUP_TILE:
            first_col = group * 4
            mapping_tokens = tl.load(
                indices + row * index_stride + first_col,
                first_col < count,
                other=-1,
            )
        else:
            mapping_tokens = first
        request = tl.load(requests + row)
        # Only full 16-token tiles use this table. The masked tail retains its
        # original token order and is processed by the existing tail kernel.
        full_groups = count // 16 * 4
        token = tl.maximum(mapping_tokens, 0)
        logical_page = token // PAGE
        valid = (
            (group < full_groups)
            & (mapping_tokens >= 0)
            & (logical_page < TABLE_WIDTH)
            & (request >= 0)
            & (request < num_requests)
        )
        phys_page = tl.load(
            table + request * table_stride + logical_page, valid, other=-1
        )
        valid = valid & (phys_page >= 0) & (phys_page < num_pages)
        physical_subpage = phys_page * (PAGE // 4) + (token % PAGE) // 4
        if SORT_SUBPAGES:
            sentinel: tl.constexpr = 2147483647
            # Push padding to the end and retain duplicate selections.
            slot = tl.sort(
                tl.where(valid, physical_subpage, sentinel), descending=False
            )
            slot = tl.where(slot != sentinel, slot, -1)
        else:
            slot = tl.where(valid, physical_subpage, -1)
        tl.store(subpages + row * SUBPAGES + group, slot, group < SUBPAGES)


@triton.jit
def _classify_rows(
    indices, flags, stride, WIDTH: tl.constexpr, GROUP_TILE: tl.constexpr
):
    row = tl.program_id(0)
    grouped = _row_is_grouped(indices, row, stride, WIDTH, GROUP_TILE)
    tl.store(flags + row, grouped.to(tl.int8))


@triton.jit(do_not_specialize=["rows", "nrequests"])
def _dispatch_mma(
    q,
    k,
    v,
    indices,
    table,
    requests,
    out,
    gate,
    partial,
    lse,
    flags,
    subpages,
    rows,
    q_row,
    q_head,
    k_page,
    k_token,
    k_head,
    v_page,
    v_token,
    v_head,
    out_row,
    out_head,
    index_row,
    table_row,
    nrequests,
    npages,
    WIDTH: tl.constexpr,
    PAGE: tl.constexpr,
    TABLE_WIDTH: tl.constexpr,
    DIM: tl.constexpr,
    HEADS: tl.constexpr,
    HEADS_PER_KV: tl.constexpr,
    HEAD_GROUPS: tl.constexpr,
    SHARED_STRIDES: tl.constexpr,
    SPLITS: tl.constexpr,
    PAIRED: tl.constexpr,
    GATED: tl.constexpr,
    SUBPAGES: tl.constexpr,
    PREMAP: tl.constexpr,
    FLASH_SCHEDULE: tl.constexpr,
    OFFSET_I32: tl.constexpr,
    TRUST_GROUPS: tl.constexpr,
):
    row = tl.program_id(0)
    if TRUST_GROUPS:
        grouped = True
    else:
        grouped = tl.load(flags + row) != 0

    if grouped:
        if PREMAP:
            _mapped_mma(
                q,
                k,
                v,
                indices,
                table,
                requests,
                partial,
                lse,
                out,
                gate,
                subpages,
                k,
                q_row,
                q_head,
                k_page,
                k_token,
                k_head,
                v_page,
                v_token,
                v_head,
                index_row,
                table_row,
                out_row,
                out_head,
                rows,
                npages,
                nrequests,
                TOPK=WIDTH,
                PAGE=PAGE,
                TABLE_WIDTH=TABLE_WIDTH,
                DIM=DIM,
                TILES=tl.cdiv(WIDTH, 16),
                SPLITS=SPLITS,
                NUM_QUERY_HEADS=HEADS,
                GQA_GROUP_SIZE=HEADS_PER_KV,
                HEAD_GROUPS=HEAD_GROUPS,
                PAIR_TILES=PAIRED,
                GATED=GATED,
                SUBPAGES=SUBPAGES,
                OFFSET_I32=OFFSET_I32,
                CACHE_MODIFIER="",
                FLAT_KV=False,
                HEAD_TILE=16,
                NATIVE_ACC=False,
                PACK_K=False,
                FORWARD=FLASH_SCHEDULE,
                FIX_FULL_PAIRS=FLASH_SCHEDULE,
                PAIR_UNROLL=(8 if FLASH_SCHEDULE else None),
                FOUR_TILES=False,
                EVICTION="",
                CONTIGUOUS_SPLITS=False,
            )
        else:
            _grouped_mma(
                q,
                k,
                v,
                indices,
                table,
                requests,
                partial,
                lse,
                out,
                gate,
                q_row,
                q_head,
                k_page,
                k_token,
                k_head,
                v_page,
                v_token,
                v_head,
                index_row,
                table_row,
                out_row,
                out_head,
                rows,
                npages,
                nrequests,
                TOPK=WIDTH,
                PAGE=PAGE,
                TABLE_WIDTH=TABLE_WIDTH,
                DIM=DIM,
                TILES=tl.cdiv(WIDTH, 16),
                SPLITS=SPLITS,
                NUM_QUERY_HEADS=HEADS,
                GQA_GROUP_SIZE=HEADS_PER_KV,
                HEAD_GROUPS=HEAD_GROUPS,
                PAIR_TILES=PAIRED,
                GATED=GATED,
                K64=False,
            )
    if not TRUST_GROUPS and not grouped:
        _generic_mma(
            q,
            k,
            v,
            indices,
            table,
            requests,
            out,
            gate,
            partial,
            lse,
            rows,
            q_row,
            q_head,
            k_page,
            k_token,
            k_head,
            v_page,
            v_token,
            v_head,
            out_row,
            out_head,
            index_row,
            table_row,
            nrequests,
            npages,
            WIDTH=WIDTH,
            PAGE=PAGE,
            TABLE_WIDTH=TABLE_WIDTH,
            DIM=DIM,
            HEADS=HEADS,
            HEADS_PER_KV=HEADS_PER_KV,
            HEAD_GROUPS=HEAD_GROUPS,
            SHARED_STRIDES=SHARED_STRIDES,
            SPLITS=SPLITS,
            PAIRED=PAIRED,
            GATED=GATED,
        )


def _run_attention(
    q,
    k_cache,
    v_cache,
    logical_indices,
    block_table,
    token_to_req,
    use_prefill_config,
    out=None,
    compress_ratio=None,
    selection_count_hint=None,
    *,
    output_gate=None,
    flash_schedule=False,
):
    _check_inputs(q, k_cache, v_cache, logical_indices, block_table, token_to_req, out)
    rows, heads, dim = q.shape
    kv_heads = k_cache.shape[2]
    heads_per_kv = heads // kv_heads
    width = logical_indices.shape[1] - 1
    page_size = k_cache.shape[1]
    if dim != 256 or heads_per_kv < 2 or page_size % 4 or width > 8192:
        return _qsa_generic_mma._run_attention(
            q,
            k_cache,
            v_cache,
            logical_indices,
            block_table,
            token_to_req,
            use_prefill_config,
            out,
            compress_ratio,
            selection_count_hint,
            output_gate=output_gate,
        )
    if out is None:
        out = torch.empty_like(q)
    if not rows:
        return out

    head_groups = triton.cdiv(heads_per_kv, 16)
    streams = kv_heads * head_groups
    _, _, _, splits = _qsa_vendor_triton._select_config(
        rows,
        streams,
        use_prefill_config,
        width,
        backend="mma",
        selection_count_hint=selection_count_hint,
    )
    partial = lse = out
    if splits > 1:
        partial = torch.empty(
            (splits, rows, heads, dim), device=q.device, dtype=torch.float32
        )
        lse = torch.empty((splits, rows, heads), device=q.device, dtype=torch.float32)

    gate = out if output_gate is None else output_gate
    group_tile = triton.next_power_of_2(triton.cdiv(width, 4))
    premap = all(
        cache.stride(0) == page_size * cache.stride(1) for cache in (k_cache, v_cache)
    )
    sort_subpages = rows >= 4096 and block_table.shape[0] <= 64
    subpages_per_row = triton.cdiv(width, 4)
    subpages = out
    trusted = compress_ratio == 4
    flags = out
    if not trusted:
        flags = torch.empty((rows,), dtype=torch.int8, device=q.device)
        if not premap:
            _classify_rows[(rows,)](
                logical_indices,
                flags,
                logical_indices.stride(0),
                width,
                group_tile,
                num_warps=4,
                num_stages=1,
            )

    if premap:
        full_group_tile = (
            triton.next_power_of_2(max(1, (width // 16) * 4))
            if flash_schedule
            else group_tile
        )
        subpages = torch.empty(
            (rows, subpages_per_row), dtype=torch.int32, device=q.device
        )
        _prepare_subpages[(rows,)](
            logical_indices,
            block_table,
            token_to_req,
            flags,
            subpages,
            logical_indices.stride(0),
            block_table.stride(0),
            block_table.shape[0],
            k_cache.shape[0],
            width,
            group_tile,
            full_group_tile,
            subpages_per_row,
            page_size,
            block_table.shape[1],
            trusted,
            sort_subpages,
            num_warps=4,
            num_stages=1,
        )
    # Bound all element displacements relative to the cache view's data pointer.
    offset_i32 = premap and all(
        sum((size - 1) * stride for size, stride in zip(cache.shape, cache.stride()))
        < 2**31
        for cache in (k_cache, v_cache)
    )

    width_for_policy = (
        width if selection_count_hint is None else min(width, selection_count_hint)
    )
    _dispatch_mma[(rows, streams, splits)](
        q,
        k_cache,
        v_cache,
        logical_indices,
        block_table,
        token_to_req,
        out,
        gate,
        partial,
        lse,
        flags,
        subpages,
        rows,
        *q.stride()[:2],
        *k_cache.stride()[:3],
        *v_cache.stride()[:3],
        *out.stride()[:2],
        logical_indices.stride(0),
        block_table.stride(0),
        block_table.shape[0],
        k_cache.shape[0],
        WIDTH=width,
        PAGE=page_size,
        TABLE_WIDTH=block_table.shape[1],
        DIM=dim,
        HEADS=heads,
        HEADS_PER_KV=heads_per_kv,
        HEAD_GROUPS=head_groups,
        SHARED_STRIDES=k_cache.stride()[:2] == v_cache.stride()[:2],
        SPLITS=splits,
        PAIRED=width_for_policy >= 1024 or rows * width_for_policy >= 400_000,
        GATED=output_gate is not None,
        SUBPAGES=subpages_per_row,
        PREMAP=premap,
        FLASH_SCHEDULE=flash_schedule,
        OFFSET_I32=offset_i32,
        TRUST_GROUPS=trusted,
        num_warps=2,
        num_stages=1,
    )
    if splits > 1:
        _merge_mma[(rows, heads)](
            partial,
            lse,
            out,
            gate,
            rows,
            *out.stride()[:2],
            HEADS=heads,
            DIM=dim,
            SPLITS=splits,
            S=triton.next_power_of_2(splits),
            GATED=output_gate is not None,
            num_warps=_qsa_vendor_triton._merge_warps(splits),
            num_stages=1,
        )
    return out


def qsa_sparse_paged_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    logical_indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    use_prefill_config: bool,
    out: torch.Tensor | None = None,
    compress_ratio: int | None = None,
    selection_count_hint: int | None = None,
) -> torch.Tensor:
    """Vendor-compatible BF16 small operator."""
    return _run_attention(
        q,
        k_cache,
        v_cache,
        logical_indices,
        block_table,
        token_to_req,
        use_prefill_config,
        out,
        compress_ratio,
        selection_count_hint,
    )
