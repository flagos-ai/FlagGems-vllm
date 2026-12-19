# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors

"""MThreads sparse paged QSA with BF16 and FP8 KV."""

from functools import lru_cache

import torch
import triton
import triton.language as tl

# MUSA three-pass Triton path based on a shared FlagOS C550 experiment.
# Source revision: sha256:7083d41dcd28e7267793d376ceb62a57a436204ce98264d4e4e90bc116087585.
# Changes: MUSA tl.trans compatibility, unified QSA interface, and launch tiles.
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors

RESOURCE_SINK = None
_PREFILL_WORKSPACE_BYTES = 128 * 1024**2


@triton.jit
def _resolve(
    indices,
    table,
    mapping,
    row,
    columns,
    stride_indices,
    stride_table,
    num_requests,
    num_blocks,
    TOPK: tl.constexpr,
    PAGE: tl.constexpr,
    TABLE_WIDTH: tl.constexpr,
):
    count = tl.load(indices + row * stride_indices + TOPK)
    active = (columns < TOPK) & (columns < tl.maximum(count, 0))
    logical = tl.load(indices + row * stride_indices + columns, mask=active, other=-1)
    request = tl.load(mapping + row)
    safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)
    token = tl.maximum(logical, 0)
    logical_page = token // PAGE
    page_offset = token % PAGE
    valid = active & (logical >= 0) & (logical_page < TABLE_WIDTH)
    valid &= (request >= 0) & (request < num_requests)
    physical = tl.load(
        table + safe_request * stride_table + tl.minimum(logical_page, TABLE_WIDTH - 1),
        mask=valid,
        other=-1,
    )
    valid &= (physical >= 0) & (physical < num_blocks)
    return tl.maximum(physical, 0).to(tl.int64), page_offset, valid


@triton.jit
def _qk(
    q,
    k,
    indices,
    table,
    mapping,
    scores,
    q_row,
    q_head,
    k_block,
    k_token,
    index_row,
    table_row,
    num_requests,
    num_blocks,
    score_scale,
    TOPK: tl.constexpr,
    PAGE: tl.constexpr,
    TABLE_WIDTH: tl.constexpr,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    N: tl.constexpr,
    K_DN: tl.constexpr,
):
    row = tl.program_id(0)
    columns = tl.program_id(1) * N + tl.arange(0, N)
    physical, offset, valid = _resolve(
        indices,
        table,
        mapping,
        row,
        columns,
        index_row,
        table_row,
        num_requests,
        num_blocks,
        TOPK,
        PAGE,
        TABLE_WIDTH,
    )
    heads = tl.arange(0, 16)
    dims = tl.arange(0, DIM)
    query = tl.load(
        q + row * q_row + heads[:, None] * q_head + dims[None, :],
        mask=heads[:, None] < HEADS,
        other=0.0,
    )
    if K_DN:
        keys = tl.load(
            k + physical[None, :] * k_block + offset[None, :] * k_token + dims[:, None],
            mask=valid[None, :],
            other=0.0,
        ).to(query.dtype)
    else:
        keys_nd = tl.load(
            k + physical[:, None] * k_block + offset[:, None] * k_token + dims[None, :],
            mask=valid[:, None],
            other=0.0,
        ).to(query.dtype)
        keys = tl.trans(keys_nd)
    logits = tl.dot(query, keys) * score_scale
    logits = tl.where(valid[None, :], logits, -float("inf"))
    address = (row.to(tl.int64) * HEADS + heads[:, None]) * TOPK + columns[None, :]
    tl.store(
        scores + address,
        logits,
        mask=(heads[:, None] < HEADS) & (columns[None, :] < TOPK),
    )


@triton.jit
def _qk_reduce(
    q,
    k,
    indices,
    table,
    mapping,
    scores,
    q_row,
    q_head,
    k_block,
    k_token,
    index_row,
    table_row,
    num_requests,
    num_blocks,
    score_scale,
    TOPK: tl.constexpr,
    PAGE: tl.constexpr,
    TABLE_WIDTH: tl.constexpr,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    N: tl.constexpr,
):
    row = tl.program_id(0)
    columns = tl.program_id(1) * N + tl.arange(0, N)
    physical, offset, valid = _resolve(
        indices,
        table,
        mapping,
        row,
        columns,
        index_row,
        table_row,
        num_requests,
        num_blocks,
        TOPK,
        PAGE,
        TABLE_WIDTH,
    )
    dims = tl.arange(0, DIM)
    # Contiguous channel loads; one key tile feeds all six real query heads.
    keys = tl.load(
        k + physical[:, None] * k_block + offset[:, None] * k_token + dims[None, :],
        mask=valid[:, None],
        other=0.0,
    ).to(tl.float32)
    for head in tl.static_range(HEADS):
        query = tl.load(q + row * q_row + head * q_head + dims).to(tl.float32)
        logits = tl.sum(keys * query[None, :], 1) * score_scale
        logits = tl.where(valid, logits, -float("inf"))
        address = (row.to(tl.int64) * HEADS + head) * TOPK + columns
        tl.store(scores + address, logits, mask=columns < TOPK)


@triton.jit
def _qk_chunked(
    q,
    k,
    indices,
    table,
    mapping,
    scores,
    q_row,
    q_head,
    k_block,
    k_token,
    index_row,
    table_row,
    num_requests,
    num_blocks,
    score_scale,
    TOPK: tl.constexpr,
    PAGE: tl.constexpr,
    TABLE_WIDTH: tl.constexpr,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    N: tl.constexpr,
    K_CHUNK: tl.constexpr,
):
    row = tl.program_id(0)
    columns = tl.program_id(1) * N + tl.arange(0, N)
    physical, offset, valid = _resolve(
        indices,
        table,
        mapping,
        row,
        columns,
        index_row,
        table_row,
        num_requests,
        num_blocks,
        TOPK,
        PAGE,
        TABLE_WIDTH,
    )
    heads = tl.arange(0, 16)
    dims = tl.arange(0, K_CHUNK)
    accumulator = tl.zeros((16, N), tl.float32)
    # A smaller reduction tile reduces operand/shared-memory pressure, allowing
    # wider selection tiles without loading a full 256-channel operand at once.
    for part in range(DIM // K_CHUNK):
        channels = part * K_CHUNK + dims
        query = tl.load(
            q + row * q_row + heads[:, None] * q_head + channels[None, :],
            mask=heads[:, None] < HEADS,
            other=0.0,
        )
        keys_nd = tl.load(
            k
            + physical[:, None] * k_block
            + offset[:, None] * k_token
            + channels[None, :],
            mask=valid[:, None],
            other=0.0,
        ).to(query.dtype)
        accumulator = tl.dot(query, tl.trans(keys_nd), acc=accumulator)
    logits = tl.where(valid[None, :], accumulator * score_scale, -float("inf"))
    address = (row.to(tl.int64) * HEADS + heads[:, None]) * TOPK + columns[None, :]
    tl.store(
        scores + address,
        logits,
        mask=(heads[:, None] < HEADS) & (columns[None, :] < TOPK),
    )


@triton.jit
def _softmax(scores, probabilities, TOPK: tl.constexpr, WIDTH: tl.constexpr):
    item = tl.program_id(0).to(tl.int64)
    columns = tl.arange(0, WIDTH)
    logits = tl.load(
        scores + item * TOPK + columns, mask=columns < TOPK, other=-float("inf")
    )
    maximum = tl.max(logits, 0)
    # An all-invalid selection must yield exact zeros rather than NaNs.
    safe_maximum = tl.where(maximum == -float("inf"), 0.0, maximum)
    weights = tl.exp2(logits - safe_maximum)
    total = tl.sum(weights, 0)
    weights /= tl.maximum(total, 1.0e-20)
    tl.store(probabilities + item * TOPK + columns, weights, mask=columns < TOPK)


@triton.jit
def _pv(
    v,
    indices,
    table,
    mapping,
    probabilities,
    out,
    gate,
    v_block,
    v_token,
    index_row,
    table_row,
    out_row,
    out_head,
    num_requests,
    num_blocks,
    value_scale,
    TOPK: tl.constexpr,
    PAGE: tl.constexpr,
    TABLE_WIDTH: tl.constexpr,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    N: tl.constexpr,
    OUT_DIM: tl.constexpr,
    IS_FP8: tl.constexpr,
    HAS_OUTPUT_GATE: tl.constexpr,
):
    row = tl.program_id(0)
    dims = tl.program_id(1) * OUT_DIM + tl.arange(0, OUT_DIM)
    heads = tl.arange(0, 16)
    column_offsets = tl.arange(0, N)
    count = tl.load(indices + row * index_row + TOPK)
    tile_end = tl.cdiv(tl.minimum(tl.maximum(count, 0), TOPK), N)
    accumulator = tl.zeros((16, OUT_DIM), tl.float32)
    for tile in range(tile_end):
        columns = tile * N + column_offsets
        physical, offset, valid = _resolve(
            indices,
            table,
            mapping,
            row,
            columns,
            index_row,
            table_row,
            num_requests,
            num_blocks,
            TOPK,
            PAGE,
            TABLE_WIDTH,
        )
        p_address = (row.to(tl.int64) * HEADS + heads[:, None]) * TOPK + columns[
            None, :
        ]
        weights = tl.load(
            probabilities + p_address,
            mask=(heads[:, None] < HEADS) & (columns[None, :] < TOPK),
            other=0.0,
        )
        values = tl.load(
            v + physical[:, None] * v_block + offset[:, None] * v_token + dims[None, :],
            mask=valid[:, None] & (dims[None, :] < DIM),
            other=0.0,
        )
        if IS_FP8:
            values = values.to(tl.float16)
        # The FP8 route keeps both weights and values in FP16, as the prior
        # best does. BF16 caches keep BF16 PV operands.
        accumulator = tl.dot(weights.to(values.dtype), values, acc=accumulator)
    attention = (accumulator * value_scale).to(out.dtype.element_ty)
    mask = (heads[:, None] < HEADS) & (dims[None, :] < DIM)
    result = attention
    if HAS_OUTPUT_GATE:
        gates = tl.load(
            gate + (row * HEADS + heads[:, None]) * DIM + dims[None, :],
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        result = attention.to(tl.float32) * tl.sigmoid(gates)
    tl.store(
        out + row * out_row + heads[:, None] * out_head + dims[None, :],
        result,
        mask=mask,
    )


@triton.jit
def _pv_split(
    v,
    indices,
    table,
    mapping,
    probabilities,
    partial,
    v_block,
    v_token,
    index_row,
    table_row,
    num_rows,
    num_requests,
    num_blocks,
    TOPK: tl.constexpr,
    PAGE: tl.constexpr,
    TABLE_WIDTH: tl.constexpr,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    N: tl.constexpr,
    OUT_DIM: tl.constexpr,
    IS_FP8: tl.constexpr,
    SPLITS: tl.constexpr,
):
    row = tl.program_id(0)
    dims = tl.program_id(1) * OUT_DIM + tl.arange(0, OUT_DIM)
    split = tl.program_id(2)
    heads = tl.arange(0, 16)
    column_offsets = tl.arange(0, N)
    count = tl.load(indices + row * index_row + TOPK)
    count_tiles = tl.cdiv(tl.minimum(tl.maximum(count, 0), TOPK), N)
    tiles_per_split: tl.constexpr = tl.cdiv(tl.cdiv(TOPK, N), SPLITS)
    first = split * tiles_per_split
    end = tl.minimum(count_tiles, first + tiles_per_split)
    accumulator = tl.zeros((16, OUT_DIM), tl.float32)
    for tile in range(first, end):
        columns = tile * N + column_offsets
        physical, offset, valid = _resolve(
            indices,
            table,
            mapping,
            row,
            columns,
            index_row,
            table_row,
            num_requests,
            num_blocks,
            TOPK,
            PAGE,
            TABLE_WIDTH,
        )
        p_address = (row.to(tl.int64) * HEADS + heads[:, None]) * TOPK + columns[
            None, :
        ]
        weights = tl.load(
            probabilities + p_address,
            mask=(heads[:, None] < HEADS) & (columns[None, :] < TOPK),
            other=0.0,
        )
        values = tl.load(
            v + physical[:, None] * v_block + offset[:, None] * v_token + dims[None, :],
            mask=valid[:, None] & (dims[None, :] < DIM),
            other=0.0,
        )
        if IS_FP8:
            values = values.to(tl.float16)
        accumulator = tl.dot(weights.to(values.dtype), values, acc=accumulator)
    address = (
        (split.to(tl.int64) * num_rows + row) * HEADS + heads[:, None]
    ) * DIM + dims[None, :]
    tl.store(
        partial + address,
        accumulator,
        mask=(heads[:, None] < HEADS) & (dims[None, :] < DIM),
    )


@triton.jit
def _pv_merge(
    partial,
    out,
    gate,
    num_rows,
    out_row,
    out_head,
    value_scale,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    SPLITS: tl.constexpr,
    HAS_OUTPUT_GATE: tl.constexpr,
):
    row = tl.program_id(0)
    head = tl.program_id(1)
    splits = tl.arange(0, SPLITS)
    dims = tl.arange(0, DIM)
    address = (
        (splits[:, None].to(tl.int64) * num_rows + row) * HEADS + head
    ) * DIM + dims[None, :]
    partials = tl.load(partial + address)
    attention = (tl.sum(partials, 0) * value_scale).to(out.dtype.element_ty)
    result = attention
    if HAS_OUTPUT_GATE:
        gates = tl.load(gate + (row * HEADS + head) * DIM + dims).to(tl.float32)
        result = attention.to(tl.float32) * tl.sigmoid(gates)
    tl.store(out + row * out_row + head * out_head + dims, result)


@triton.jit
def _prepare_offsets(
    indices,
    table,
    mapping,
    precomputed,
    index_row,
    table_row,
    k_block,
    k_token,
    num_requests,
    num_blocks,
    TOPK: tl.constexpr,
    PAGE: tl.constexpr,
    TABLE_WIDTH: tl.constexpr,
    PRE_BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    columns = tl.program_id(1) * PRE_BLOCK + tl.arange(0, PRE_BLOCK)
    physical, offset, valid = _resolve(
        indices,
        table,
        mapping,
        row,
        columns,
        index_row,
        table_row,
        num_requests,
        num_blocks,
        TOPK,
        PAGE,
        TABLE_WIDTH,
    )
    address = tl.where(
        valid, physical.to(tl.int32) * k_block + offset.to(tl.int32) * k_token, -1
    ).to(tl.int32)
    tl.store(
        precomputed + row.to(tl.int64) * TOPK + columns, address, mask=columns < TOPK
    )


@triton.jit
def _qk_offsets(
    q,
    k,
    indices,
    table,
    mapping,
    precomputed,
    scores,
    q_row,
    q_head,
    k_block,
    k_token,
    index_row,
    table_row,
    num_requests,
    num_blocks,
    score_scale,
    TOPK: tl.constexpr,
    PAGE: tl.constexpr,
    TABLE_WIDTH: tl.constexpr,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    N: tl.constexpr,
    K_CHUNK: tl.constexpr,
):
    row = tl.program_id(0)
    columns = tl.program_id(1) * N + tl.arange(0, N)
    physical = tl.load(
        precomputed + row.to(tl.int64) * TOPK + columns, mask=columns < TOPK, other=-1
    ).to(tl.int32)
    valid = physical >= 0
    physical = tl.maximum(physical, 0)
    heads = tl.arange(0, 16)
    dims = tl.arange(0, K_CHUNK)
    accumulator = tl.zeros((16, N), tl.float32)
    # A smaller reduction tile reduces operand/shared-memory pressure, allowing
    # wider selection tiles without loading a full 256-channel operand at once.
    for part in range(DIM // K_CHUNK):
        channels = part * K_CHUNK + dims
        query = tl.load(
            q + row * q_row + heads[:, None] * q_head + channels[None, :],
            mask=heads[:, None] < HEADS,
            other=0.0,
        )
        keys_nd = tl.load(
            k + physical[:, None] + channels[None, :], mask=valid[:, None], other=0.0
        ).to(query.dtype)
        accumulator = tl.dot(query, tl.trans(keys_nd), acc=accumulator)
    logits = tl.where(valid[None, :], accumulator * score_scale, -float("inf"))
    address = (row.to(tl.int64) * HEADS + heads[:, None]) * TOPK + columns[None, :]
    tl.store(
        scores + address,
        logits,
        mask=(heads[:, None] < HEADS) & (columns[None, :] < TOPK),
    )


@triton.jit
def _pv_offsets(
    v,
    indices,
    table,
    mapping,
    precomputed,
    probabilities,
    out,
    gate,
    v_block,
    v_token,
    index_row,
    table_row,
    out_row,
    out_head,
    num_requests,
    num_blocks,
    value_scale,
    TOPK: tl.constexpr,
    PAGE: tl.constexpr,
    TABLE_WIDTH: tl.constexpr,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    N: tl.constexpr,
    OUT_DIM: tl.constexpr,
    IS_FP8: tl.constexpr,
    HAS_OUTPUT_GATE: tl.constexpr,
):
    row = tl.program_id(0)
    dims = tl.program_id(1) * OUT_DIM + tl.arange(0, OUT_DIM)
    heads = tl.arange(0, 16)
    column_offsets = tl.arange(0, N)
    count = tl.load(indices + row * index_row + TOPK)
    tile_end = tl.cdiv(tl.minimum(tl.maximum(count, 0), TOPK), N)
    accumulator = tl.zeros((16, OUT_DIM), tl.float32)
    for tile in range(tile_end):
        columns = tile * N + column_offsets
        physical = tl.load(
            precomputed + row.to(tl.int64) * TOPK + columns,
            mask=columns < TOPK,
            other=-1,
        ).to(tl.int32)
        valid = physical >= 0
        physical = tl.maximum(physical, 0)
        p_address = (row.to(tl.int64) * HEADS + heads[:, None]) * TOPK + columns[
            None, :
        ]
        weights = tl.load(
            probabilities + p_address,
            mask=(heads[:, None] < HEADS) & (columns[None, :] < TOPK),
            other=0.0,
        )
        values = tl.load(
            v + physical[:, None] + dims[None, :],
            mask=valid[:, None] & (dims[None, :] < DIM),
            other=0.0,
        )
        if IS_FP8:
            values = values.to(tl.float16)
        # The FP8 route keeps both weights and values in FP16, as the prior
        # best does. BF16 caches keep BF16 PV operands.
        accumulator = tl.dot(weights.to(values.dtype), values, acc=accumulator)
    attention = (accumulator * value_scale).to(out.dtype.element_ty)
    mask = (heads[:, None] < HEADS) & (dims[None, :] < DIM)
    result = attention
    if HAS_OUTPUT_GATE:
        gates = tl.load(
            gate + (row * HEADS + heads[:, None]) * DIM + dims[None, :],
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        result = attention.to(tl.float32) * tl.sigmoid(gates)
    tl.store(
        out + row * out_row + heads[:, None] * out_head + dims[None, :],
        result,
        mask=mask,
    )


@triton.jit
def _pv_split_offsets(
    v,
    indices,
    table,
    mapping,
    precomputed,
    probabilities,
    partial,
    v_block,
    v_token,
    index_row,
    table_row,
    num_rows,
    num_requests,
    num_blocks,
    TOPK: tl.constexpr,
    PAGE: tl.constexpr,
    TABLE_WIDTH: tl.constexpr,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    N: tl.constexpr,
    OUT_DIM: tl.constexpr,
    IS_FP8: tl.constexpr,
    SPLITS: tl.constexpr,
):
    row = tl.program_id(0)
    dims = tl.program_id(1) * OUT_DIM + tl.arange(0, OUT_DIM)
    split = tl.program_id(2)
    heads = tl.arange(0, 16)
    column_offsets = tl.arange(0, N)
    count = tl.load(indices + row * index_row + TOPK)
    count_tiles = tl.cdiv(tl.minimum(tl.maximum(count, 0), TOPK), N)
    tiles_per_split: tl.constexpr = tl.cdiv(tl.cdiv(TOPK, N), SPLITS)
    first = split * tiles_per_split
    end = tl.minimum(count_tiles, first + tiles_per_split)
    accumulator = tl.zeros((16, OUT_DIM), tl.float32)
    for tile in range(first, end):
        columns = tile * N + column_offsets
        physical = tl.load(
            precomputed + row.to(tl.int64) * TOPK + columns,
            mask=columns < TOPK,
            other=-1,
        ).to(tl.int32)
        valid = physical >= 0
        physical = tl.maximum(physical, 0)
        p_address = (row.to(tl.int64) * HEADS + heads[:, None]) * TOPK + columns[
            None, :
        ]
        weights = tl.load(
            probabilities + p_address,
            mask=(heads[:, None] < HEADS) & (columns[None, :] < TOPK),
            other=0.0,
        )
        values = tl.load(
            v + physical[:, None] + dims[None, :],
            mask=valid[:, None] & (dims[None, :] < DIM),
            other=0.0,
        )
        if IS_FP8:
            values = values.to(tl.float16)
        accumulator = tl.dot(weights.to(values.dtype), values, acc=accumulator)
    address = (
        (split.to(tl.int64) * num_rows + row) * HEADS + heads[:, None]
    ) * DIM + dims[None, :]
    tl.store(
        partial + address,
        accumulator,
        mask=(heads[:, None] < HEADS) & (dims[None, :] < DIM),
    )


def _resource(name, compiled, grid, kwargs):
    if RESOURCE_SINK is None:
        return
    metadata = getattr(compiled, "metadata", None)
    RESOURCE_SINK.append(
        {
            "kernel": name,
            "grid": list(grid),
            "launch": kwargs,
            "shared_bytes": getattr(metadata, "shared", None),
            "n_regs_reported": getattr(compiled, "n_regs", None),
            "n_spills_reported": getattr(compiled, "n_spills", None),
            "compiled_hash": str(getattr(compiled, "hash", "")),
        }
    )


def _prefill_attention(
    q,
    k_cache,
    v_cache,
    logical_indices,
    block_table,
    token_to_req,
    use_prefill_config,
    out=None,
    k_scale=None,
    v_scale=None,
    *,
    output_gate,
):
    """Three-pass BF16 screening; all scratch, launches and gate are timed."""
    qk_n, pv_n, qk_warps, pv_warps, out_dim = 128, 64, 4, 4, 128
    k_dn, qk_mode, qk_chunk, pv_splits = True, "chunked", 64, 1
    use_offsets, pre_block, offset_mode = False, 256, "both"

    if q.ndim != 3 or q.shape[1:] != (6, 256) or q.dtype != torch.bfloat16:
        raise ValueError("Trial requires BF16 Q[T,6,256]")
    if (
        k_cache.ndim != 4
        or k_cache.shape[2:] != (1, 256)
        or v_cache.shape != k_cache.shape
    ):
        raise ValueError("Trial requires K/V[B,page,1,256]")
    if k_cache.dtype != v_cache.dtype or k_cache.dtype not in (
        torch.bfloat16,
        torch.float8_e4m3fn,
    ):
        raise ValueError("Trial requires BF16 or FP8 e4m3fn KV")
    if not use_prefill_config:
        raise ValueError("Trial only implements the measured prefill contract")
    if (
        qk_n not in (16, 32, 64, 128, 256, 512)
        or pv_n not in (32, 64, 128)
        or out_dim not in (64, 128, 256)
    ):
        raise ValueError("Unexpected experimental tile sizes")
    if qk_mode not in ("dot", "reduce", "chunked") or qk_chunk not in (32, 64, 128):
        raise ValueError("Unexpected QK algorithm")
    if pv_splits not in (1, 2, 4, 8):
        raise ValueError("Unexpected PV split count")
    if use_offsets and (
        qk_mode != "chunked"
        or k_cache.stride(0) != v_cache.stride(0)
        or k_cache.stride(1) != v_cache.stride(1)
    ):
        raise ValueError(
            "Offsets trial requires chunked QK and equal K/V block/token strides"
        )
    if pre_block not in (256, 1024):
        raise ValueError("Unexpected offset preprocessing block")
    if offset_mode not in ("both", "qk", "pv"):
        raise ValueError("Unexpected offset mode")
    rows, heads, dim = q.shape
    if (
        logical_indices.ndim != 2
        or logical_indices.shape[0] != rows
        or logical_indices.shape[1] < 2
    ):
        raise ValueError("Invalid packed selections")
    if (
        block_table.ndim != 2
        or not all(block_table.shape)
        or not all(k_cache.shape[:2])
    ):
        raise ValueError("Nonempty cache and table required")
    if token_to_req.shape != (rows,):
        raise ValueError("Invalid token mapping")
    if any(
        x.dtype != torch.int32 for x in (logical_indices, block_table, token_to_req)
    ):
        raise ValueError("Metadata must be int32")
    if any(
        x.device != q.device
        for x in (
            k_cache,
            v_cache,
            logical_indices,
            block_table,
            token_to_req,
        )
    ) or (output_gate is not None and output_gate.device != q.device):
        raise ValueError("All tensors must share a device")
    if any(
        x.stride(-1) != 1
        for x in (q, k_cache, v_cache, logical_indices, block_table, token_to_req)
    ):
        raise ValueError("Unsupported inner stride")
    if output_gate is not None and (
        output_gate.dtype not in (torch.bfloat16, torch.float32)
        or output_gate.numel() != q.numel()
        or not output_gate.is_contiguous()
    ):
        raise ValueError("Invalid gate")
    fp8 = k_cache.dtype == torch.float8_e4m3fn
    if fp8 and (k_scale is None or v_scale is None):
        raise ValueError("FP8 requires K and V scales")
    score_scale = (dim**-0.5) * (float(k_scale) if fp8 else 1.0) * 1.4426950408889634
    value_scale = float(v_scale) if fp8 else 1.0
    if out is None:
        out = torch.empty_like(q)
    elif (
        out.shape != q.shape
        or out.dtype != q.dtype
        or out.device != q.device
        or out.stride(-1) != 1
    ):
        raise ValueError("Invalid output")
    else:
        for tensor in (
            q,
            k_cache,
            v_cache,
            logical_indices,
            block_table,
            token_to_req,
            output_gate,
        ):
            if (
                tensor is not None
                and tensor.untyped_storage().data_ptr()
                == out.untyped_storage().data_ptr()
            ):
                raise ValueError("Output may not share storage with inputs")
        # Trial accepts strided rows/heads when their address ranges do not overlap.
        if out.stride(1) < dim or out.stride(0) < (heads - 1) * out.stride(1) + dim:
            raise ValueError("Output rows/heads overlap")
    if rows == 0:
        return out
    topk = logical_indices.shape[1] - 1
    # Scores are FP32 and probabilities are BF16/FP16. Reuse both buffers
    # across successive chunks on the same stream. Softmax still sees the
    # full selection for each query, and every chunk writes to its own rows.
    bytes_per_row = heads * topk * (4 + 2)
    chunk_rows = min(rows, max(1, _PREFILL_WORKSPACE_BYTES // bytes_per_row))
    scores = torch.empty(
        (chunk_rows, heads, topk), dtype=torch.float32, device=q.device
    )
    probabilities = torch.empty(
        (chunk_rows, heads, topk),
        dtype=torch.float16 if fp8 else torch.bfloat16,
        device=q.device,
    )
    meta = dict(
        TOPK=topk,
        PAGE=k_cache.shape[1],
        TABLE_WIDTH=block_table.shape[1],
        HEADS=heads,
        DIM=dim,
    )
    total_rows = rows
    full_q, full_indices, full_mapping, result = q, logical_indices, token_to_req, out
    full_gate = output_gate.view(rows, heads, dim) if output_gate is not None else None
    for start in range(0, total_rows, chunk_rows):
        if chunk_rows != total_rows:
            stop = min(start + chunk_rows, total_rows)
            rows = stop - start
            q = full_q[start:stop]
            logical_indices = full_indices[start:stop]
            token_to_req = full_mapping[start:stop]
            out = result[start:stop]
            output_gate = full_gate[start:stop] if full_gate is not None else None
        precomputed = None
        if use_offsets:
            block_stride, token_stride = k_cache.stride(0), k_cache.stride(1)
            max_offset = (
                (k_cache.shape[0] - 1) * block_stride
                + (k_cache.shape[1] - 1) * token_stride
                + dim
                - 1
            )
            if (
                min(block_stride, token_stride) < 0
                or max(block_stride, token_stride, max_offset) > 2147483647
            ):
                raise ValueError("K/V element offsets do not fit in signed int32")
            precomputed = torch.empty((rows, topk), dtype=torch.int32, device=q.device)
            grid = (rows, triton.cdiv(topk, pre_block))
            launch = dict(
                TOPK=topk,
                PAGE=k_cache.shape[1],
                TABLE_WIDTH=block_table.shape[1],
                PRE_BLOCK=pre_block,
                num_warps=4,
                num_stages=1,
            )
            compiled = _prepare_offsets[grid](
                logical_indices,
                block_table,
                token_to_req,
                precomputed,
                logical_indices.stride(0),
                block_table.stride(0),
                k_cache.stride(0),
                k_cache.stride(1),
                block_table.shape[0],
                k_cache.shape[0],
                **launch,
            )
            if RESOURCE_SINK is not None:
                _resource("prepare_offsets", compiled, grid, launch)
        grid = (rows, triton.cdiv(topk, qk_n))
        if qk_mode == "dot":
            qk_kernel = _qk
            launch = dict(N=qk_n, K_DN=k_dn, num_warps=qk_warps, num_stages=1)
        elif qk_mode == "reduce":
            qk_kernel = _qk_reduce
            launch = dict(N=qk_n, num_warps=qk_warps, num_stages=1)
        else:
            qk_kernel = _qk_chunked
            launch = dict(N=qk_n, K_CHUNK=qk_chunk, num_warps=qk_warps, num_stages=1)
        if use_offsets and offset_mode != "pv":
            qk_kernel = _qk_offsets
        qk_args = (q, k_cache, logical_indices, block_table, token_to_req)
        if use_offsets and offset_mode != "pv":
            qk_args += (precomputed,)
        compiled = qk_kernel[grid](
            *qk_args,
            scores,
            q.stride(0),
            q.stride(1),
            k_cache.stride(0),
            k_cache.stride(1),
            logical_indices.stride(0),
            block_table.stride(0),
            block_table.shape[0],
            k_cache.shape[0],
            score_scale,
            **meta,
            **launch,
        )
        if RESOURCE_SINK is not None:
            _resource("qk_" + qk_mode, compiled, grid, launch)
        grid = (rows * heads,)
        launch = dict(WIDTH=triton.next_power_of_2(topk), num_warps=4, num_stages=1)
        compiled = _softmax[grid](scores, probabilities, TOPK=topk, **launch)
        if RESOURCE_SINK is not None:
            _resource("softmax", compiled, grid, launch)
        if use_offsets and offset_mode != "qk" and pv_splits == 1:
            grid = (rows, triton.cdiv(dim, out_dim))
            launch = dict(
                N=pv_n, OUT_DIM=out_dim, IS_FP8=fp8, num_warps=pv_warps, num_stages=1
            )
            compiled = _pv_offsets[grid](
                v_cache,
                logical_indices,
                block_table,
                token_to_req,
                precomputed,
                probabilities,
                out,
                output_gate if output_gate is not None else out,
                v_cache.stride(0),
                v_cache.stride(1),
                logical_indices.stride(0),
                block_table.stride(0),
                out.stride(0),
                out.stride(1),
                block_table.shape[0],
                k_cache.shape[0],
                value_scale,
                **meta,
                HAS_OUTPUT_GATE=output_gate is not None,
                **launch,
            )
            if RESOURCE_SINK is not None:
                _resource("pv_offsets", compiled, grid, launch)
        elif use_offsets and offset_mode != "qk":
            partial = torch.empty(
                (pv_splits, rows, heads, dim), dtype=torch.float32, device=q.device
            )
            grid = (rows, triton.cdiv(dim, out_dim), pv_splits)
            launch = dict(
                N=pv_n,
                OUT_DIM=out_dim,
                IS_FP8=fp8,
                SPLITS=pv_splits,
                num_warps=pv_warps,
                num_stages=1,
            )
            compiled = _pv_split_offsets[grid](
                v_cache,
                logical_indices,
                block_table,
                token_to_req,
                precomputed,
                probabilities,
                partial,
                v_cache.stride(0),
                v_cache.stride(1),
                logical_indices.stride(0),
                block_table.stride(0),
                rows,
                block_table.shape[0],
                k_cache.shape[0],
                **meta,
                **launch,
            )
            if RESOURCE_SINK is not None:
                _resource("pv_split_offsets", compiled, grid, launch)
            grid = (rows, heads)
            launch = dict(
                HEADS=heads, DIM=dim, SPLITS=pv_splits, num_warps=4, num_stages=1
            )
            compiled = _pv_merge[grid](
                partial,
                out,
                output_gate if output_gate is not None else out,
                rows,
                out.stride(0),
                out.stride(1),
                value_scale,
                HAS_OUTPUT_GATE=output_gate is not None,
                **launch,
            )
            if RESOURCE_SINK is not None:
                _resource("pv_merge", compiled, grid, launch)
        elif pv_splits == 1:
            grid = (rows, triton.cdiv(dim, out_dim))
            launch = dict(
                N=pv_n, OUT_DIM=out_dim, IS_FP8=fp8, num_warps=pv_warps, num_stages=1
            )
            compiled = _pv[grid](
                v_cache,
                logical_indices,
                block_table,
                token_to_req,
                probabilities,
                out,
                output_gate if output_gate is not None else out,
                v_cache.stride(0),
                v_cache.stride(1),
                logical_indices.stride(0),
                block_table.stride(0),
                out.stride(0),
                out.stride(1),
                block_table.shape[0],
                k_cache.shape[0],
                value_scale,
                **meta,
                HAS_OUTPUT_GATE=output_gate is not None,
                **launch,
            )
            if RESOURCE_SINK is not None:
                _resource("pv", compiled, grid, launch)
        else:
            partial = torch.empty(
                (pv_splits, rows, heads, dim), dtype=torch.float32, device=q.device
            )
            grid = (rows, triton.cdiv(dim, out_dim), pv_splits)
            launch = dict(
                N=pv_n,
                OUT_DIM=out_dim,
                IS_FP8=fp8,
                SPLITS=pv_splits,
                num_warps=pv_warps,
                num_stages=1,
            )
            compiled = _pv_split[grid](
                v_cache,
                logical_indices,
                block_table,
                token_to_req,
                probabilities,
                partial,
                v_cache.stride(0),
                v_cache.stride(1),
                logical_indices.stride(0),
                block_table.stride(0),
                rows,
                block_table.shape[0],
                k_cache.shape[0],
                **meta,
                **launch,
            )
            if RESOURCE_SINK is not None:
                _resource("pv_split", compiled, grid, launch)
            grid = (rows, heads)
            launch = dict(
                HEADS=heads, DIM=dim, SPLITS=pv_splits, num_warps=4, num_stages=1
            )
            compiled = _pv_merge[grid](
                partial,
                out,
                output_gate if output_gate is not None else out,
                rows,
                out.stride(0),
                out.stride(1),
                value_scale,
                HAS_OUTPUT_GATE=output_gate is not None,
                **launch,
            )
            if RESOURCE_SINK is not None:
                _resource("pv_merge", compiled, grid, launch)
    return result


# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from vLLM QSA sparse paged attention, v0.32.0:
# https://github.com/vllm-project/vllm/blob/v0.32.0/vllm/models/qwen4_exp/nvidia/ops/qsa.py
# Changes: MUSA scheduling and K loading, selection-count masking, and split merge.


QSA_GROUP_TILE = 32  # serial trial overrides to 32 for the matrix-oriented shape


@lru_cache(maxsize=1)
def _is_sm120() -> "bool":
    """True on sm_120 (RTX PRO 6000 Blackwell): selects the sm_120 tuning table."""
    return False  # Private MUSA trial: do not apply NVIDIA SM-specific tuning.


@lru_cache(maxsize=1)
def _is_sm90() -> "bool":
    """True on sm_90 (H100/H200/H20): selects the sm_90 tuning table."""
    return False  # Private MUSA trial: do not apply NVIDIA SM-specific tuning.


@triton.jit(do_not_specialize=["num_rows", "num_requests"])
def _qsa_sparse_paged_gqa_splitk_kernel(
    q_ptr,
    k_cache_ptr,
    v_cache_ptr,
    indices_ptr,
    block_table_ptr,
    token_to_req_ptr,
    partial_output_ptr,
    partial_lse_ptr,
    output_ptr,
    softmax_scale,
    output_scale,
    output_gate_ptr,
    stride_q_row,
    stride_q_head,
    stride_k_block,
    stride_k_token,
    stride_k_head,
    stride_v_block,
    stride_v_token,
    stride_v_head,
    stride_indices_row,
    stride_table_req,
    stride_output_row,
    stride_output_head,
    stride_output_gate_row,
    stride_output_gate_head,
    num_rows,
    num_cache_blocks,
    num_requests,
    TOPK: "tl.constexpr",
    PAGE_SIZE: "tl.constexpr",
    PAGE_TABLE_WIDTH: "tl.constexpr",
    GROUP_SIZE: "tl.constexpr",
    HEAD_DIM: "tl.constexpr",
    NUM_QUERY_HEADS: "tl.constexpr",
    NUM_SPLITS: "tl.constexpr",
    NUM_TILES: "tl.constexpr",
    BLOCK_M: "tl.constexpr",
    BLOCK_N: "tl.constexpr",
    REF_BLOCK_N: "tl.constexpr",
    IS_FP8: "tl.constexpr",
    HAS_OUTPUT_GATE: "tl.constexpr",
) -> "None":
    row = tl.program_id(0)
    kv_head = tl.program_id(1)
    split_id = tl.program_id(2)
    request = tl.load(token_to_req_ptr + row)
    safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)

    # The packed selection buffer carries one TRAILING COUNT COLUMN per row
    # (column TOPK of a TOPK+1-wide buffer): the row's valid-entry count,
    # written by the expand kernel. It is never a token index — the tile loop
    # and the index load below only ever cover columns [0, TOPK).
    valid_count = tl.load(indices_ptr + row * stride_indices_row + TOPK)

    head_offsets = tl.arange(0, BLOCK_M)
    dim_offsets = tl.arange(0, HEAD_DIM)
    column_offsets = tl.arange(0, BLOCK_N)
    first_head = kv_head * GROUP_SIZE
    # D=256 trial: keep four 64-wide query tiles for the split QK reduction.
    if HEAD_DIM == 256:
        qk_dim = tl.arange(0, 64)
        query_0 = tl.load(
            q_ptr
            + row * stride_q_row
            + (first_head + head_offsets[:, None]) * stride_q_head
            + (qk_dim[None, :] + 0),
            mask=head_offsets[:, None] < GROUP_SIZE,
            other=0.0,
        )
        query_1 = tl.load(
            q_ptr
            + row * stride_q_row
            + (first_head + head_offsets[:, None]) * stride_q_head
            + (qk_dim[None, :] + 64),
            mask=head_offsets[:, None] < GROUP_SIZE,
            other=0.0,
        )
        query_2 = tl.load(
            q_ptr
            + row * stride_q_row
            + (first_head + head_offsets[:, None]) * stride_q_head
            + (qk_dim[None, :] + 128),
            mask=head_offsets[:, None] < GROUP_SIZE,
            other=0.0,
        )
        query_3 = tl.load(
            q_ptr
            + row * stride_q_row
            + (first_head + head_offsets[:, None]) * stride_q_head
            + (qk_dim[None, :] + 192),
            mask=head_offsets[:, None] < GROUP_SIZE,
            other=0.0,
        )
    else:
        query = tl.load(
            q_ptr
            + row * stride_q_row
            + (first_head + head_offsets[:, None]) * stride_q_head
            + dim_offsets[None, :],
            mask=head_offsets[:, None] < GROUP_SIZE,
            other=0.0,
        )
    max_value = tl.full((BLOCK_M,), -1.0e20, dtype=tl.float32)
    normalizer = tl.zeros((BLOCK_M,), dtype=tl.float32)
    accumulator = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)
    # softmax_scale is the host-side attention scale (1/sqrt(head_dim), with the
    # fp8 K dequant scale already pre-multiplied in); convert to log2 units once
    # here for the exp2-based online softmax.
    score_scale = softmax_scale * 1.4426950408889634

    tile_end = tl.minimum(NUM_TILES, tl.cdiv(tl.minimum(valid_count, TOPK), BLOCK_N))

    for tile in range(split_id, tile_end, NUM_SPLITS):
        columns = tile * BLOCK_N + column_offsets
        logical_token = tl.load(
            indices_ptr + row * stride_indices_row + columns,
            mask=columns < TOPK,
            other=-1,
        )
        safe_token = tl.maximum(logical_token, 0)
        logical_page = safe_token // PAGE_SIZE
        page_offset = safe_token % PAGE_SIZE
        valid = (
            (request >= 0)
            & (request < num_requests)
            & (logical_token >= 0)
            & (logical_page < PAGE_TABLE_WIDTH)
        )
        physical_page = tl.load(
            block_table_ptr
            + safe_request * stride_table_req
            + tl.minimum(logical_page, PAGE_TABLE_WIDTH - 1),
            mask=valid,
            other=-1,
        )
        valid &= (physical_page >= 0) & (physical_page < num_cache_blocks)
        # PR #335 semantics: ignore every selection column at or beyond count.
        valid &= columns < tl.minimum(tl.maximum(valid_count, 0), TOPK)
        # physical_page * block stride can overflow int32 for large caches.
        safe_page = tl.maximum(physical_page, 0).to(tl.int64)
        # Split the QK reduction dimension into four K=64 products for D=256.
        # This is an unvalidated S5000 trial; other head dimensions use 267's path.
        if HEAD_DIM == 256:
            scores = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
            for chunk in tl.static_range(0, 4):
                if chunk == 0:
                    query_chunk = query_0
                elif chunk == 1:
                    query_chunk = query_1
                elif chunk == 2:
                    query_chunk = query_2
                else:
                    query_chunk = query_3
                kdim = chunk * 64 + tl.arange(0, 64)
                keys_chunk_nd = tl.load(
                    k_cache_ptr
                    + safe_page[:, None] * stride_k_block
                    + page_offset[:, None] * stride_k_token
                    + kv_head * stride_k_head
                    + kdim[None, :],
                    mask=valid[:, None],
                    other=0.0,
                )
                keys_chunk = tl.trans(keys_chunk_nd)
                if IS_FP8:
                    keys_chunk = keys_chunk.to(query_chunk.dtype)
                scores = tl.dot(query_chunk, keys_chunk, acc=scores)
        else:
            keys_nd = tl.load(
                k_cache_ptr
                + safe_page[:, None] * stride_k_block
                + page_offset[:, None] * stride_k_token
                + kv_head * stride_k_head
                + dim_offsets[None, :],
                mask=valid[:, None],
                other=0.0,
            )
            keys = tl.trans(keys_nd)
            if IS_FP8:
                keys = keys.to(query.dtype)
            scores = tl.dot(query, keys)
        values = tl.load(
            v_cache_ptr
            + safe_page[:, None] * stride_v_block
            + page_offset[:, None] * stride_v_token
            + kv_head * stride_v_head
            + dim_offsets[None, :],
            mask=valid[:, None],
            other=0.0,
        )
        # Scaling scores avoids re-quantizing a scaled query to BF16; for fp8
        # caches the K dequant scale is already folded into softmax_scale on the
        # host.
        scores *= score_scale
        scores = tl.where(valid[None, :], scores, -1.0e20)
        next_max = tl.maximum(max_value, tl.max(scores, axis=1))
        alpha = tl.math.exp2(max_value - next_max)
        probabilities = tl.where(
            valid[None, :], tl.math.exp2(scores - next_max[:, None]), 0.0
        )
        if IS_FP8:
            # Dequant V to fp16 (not bf16) for the PV dot: P <= 1 (online
            # softmax) so fp16 has the range, its wider mantissa is more
            # accurate, and the fp8->fp16 upcast with an fp16 PV dot is faster.
            values = values.to(tl.float16)
        accumulator = tl.dot(
            probabilities.to(values.dtype),
            values,
            acc=accumulator * alpha[:, None],
        )
        normalizer = normalizer * alpha + tl.sum(probabilities, axis=1)
        max_value = next_max

    has_values = normalizer > 0
    # Fold the fp8 V dequant scale (output_scale, 1.0 for bf16) into a per-row
    # reciprocal normalizer, so the output is a per-row multiply rather than a
    # HEAD_DIM-wide scale. The split-K LSE below keeps the unscaled normalizer,
    # so the merge stays correct.
    inv_normalizer = output_scale / tl.maximum(normalizer, 1.0e-20)
    normalized_output = tl.where(
        has_values[:, None],
        accumulator * inv_normalizer[:, None],
        0.0,
    )
    output_mask = head_offsets[:, None] < GROUP_SIZE
    if NUM_SPLITS == 1:
        # Preserve the unfused path's BF16 attention-output rounding before
        # applying the gate in FP32.
        normalized_output = normalized_output.to(output_ptr.dtype.element_ty)
        if HAS_OUTPUT_GATE:
            output_gate = tl.load(
                output_gate_ptr
                + row * stride_output_gate_row
                + (first_head + head_offsets[:, None]) * stride_output_gate_head
                + dim_offsets[None, :],
                mask=output_mask,
                other=0.0,
            ).to(tl.float32)
            normalized_output = normalized_output.to(tl.float32) * tl.sigmoid(
                output_gate
            )
        tl.store(
            output_ptr
            + row * stride_output_row
            + (first_head + head_offsets[:, None]) * stride_output_head
            + dim_offsets[None, :],
            normalized_output,
            mask=output_mask,
        )
    else:
        partial_lse = tl.where(
            has_values,
            max_value + tl.math.log2(tl.maximum(normalizer, 1.0e-20)),
            -float("inf"),
        )
        partial_row = (split_id * num_rows + row).to(tl.int64)
        tl.store(
            partial_output_ptr
            + (partial_row * NUM_QUERY_HEADS + first_head + head_offsets[:, None])
            * HEAD_DIM
            + dim_offsets[None, :],
            normalized_output,
            mask=output_mask,
        )
        tl.store(
            partial_lse_ptr + partial_row * NUM_QUERY_HEADS + first_head + head_offsets,
            partial_lse,
            mask=head_offsets < GROUP_SIZE,
        )


@triton.jit(do_not_specialize=["num_rows"])
def _qsa_merge_splitk_kernel(
    partial_output_ptr,
    partial_lse_ptr,
    output_ptr,
    output_gate_ptr,
    stride_output_row,
    stride_output_head,
    stride_output_gate_row,
    stride_output_gate_head,
    num_rows,
    HEAD_DIM: "tl.constexpr",
    NUM_QUERY_HEADS: "tl.constexpr",
    NUM_SPLITS: "tl.constexpr",
    BLOCK_SPLITS: "tl.constexpr",
    HAS_OUTPUT_GATE: "tl.constexpr",
) -> "None":
    row = tl.program_id(0)
    head = tl.program_id(1)
    split_offsets = tl.arange(0, BLOCK_SPLITS)
    dim_offsets = tl.arange(0, HEAD_DIM)
    split_mask = split_offsets < NUM_SPLITS
    lse = tl.load(
        partial_lse_ptr + (split_offsets * num_rows + row) * NUM_QUERY_HEADS + head,
        mask=split_mask,
        other=-float("inf"),
    )
    lse_max = tl.max(lse, axis=0)
    has_values = lse_max > -float("inf")
    shifted = tl.where(split_mask & has_values, lse - lse_max, -float("inf"))
    weights = tl.math.exp2(shifted)
    denominator = tl.sum(weights, axis=0)
    split_rows = split_offsets.to(tl.int64) * num_rows + row
    partial_output = tl.load(
        partial_output_ptr
        + (split_rows[:, None] * NUM_QUERY_HEADS + head) * HEAD_DIM
        + dim_offsets[None, :],
        mask=split_mask[:, None],
        other=0.0,
    )
    merged = tl.sum(partial_output * weights[:, None], axis=0)
    merged = tl.where(denominator > 0, merged / denominator, 0.0)
    # Preserve the unfused path's BF16 attention-output rounding before
    # applying the gate in FP32.
    merged = merged.to(output_ptr.dtype.element_ty)
    if HAS_OUTPUT_GATE:
        output_gate = tl.load(
            output_gate_ptr
            + row * stride_output_gate_row
            + head * stride_output_gate_head
            + dim_offsets
        ).to(tl.float32)
        merged = merged.to(tl.float32) * tl.sigmoid(output_gate)
    tl.store(
        output_ptr + row * stride_output_row + head * stride_output_head + dim_offsets,
        merged,
    )


def _select_sm120_config(
    base_programs: "int", use_prefill_config: "bool", is_fp8: "bool"
) -> "tuple[int, int, int]":
    """(block_n, target_splits, num_warps) retuned on sm_120 (RTX PRO 6000
    Blackwell), split by cache dtype: bf16 and fp8 favour different configs on
    sm_120, most visibly on the large-prefill region. Each entry is the fastest
    config that stays correct on its own path; the main win is more warps.
    """
    if is_fp8:
        if base_programs > 2048:
            return (32, 2, 1) if use_prefill_config else (64, 1, 2)
        if base_programs <= 24:
            return 64, 64, 8
        if base_programs <= 32:
            return 128, 8, 4
        if base_programs <= 64:
            return 64, 8, 4
        if base_programs <= 128:
            return 32, 4, 4
        if base_programs <= 256:
            return 128, 4, 4
        if base_programs <= 512:
            return 64, 4, 4
        return 32, 2, 1
    # bf16 K/V cache.
    if base_programs > 2048:
        return 64, 2, 2
    if base_programs <= 24:
        return 64, 64, 8
    if base_programs <= 64:
        return 64, 8, 8
    if base_programs <= 128:
        return 32, 8, 8
    if base_programs <= 256:
        return 32, 8, 1
    if base_programs <= 512:
        return 64, 4, 2
    return 32, 4, 1


def _select_sm90_config(
    base_programs: "int", use_prefill_config: "bool", is_fp8: "bool"
) -> "tuple[int, int, int]":
    """(block_n, target_splits, num_warps) tuned on sm_90 (H20)."""
    if base_programs > 2048:
        return (32, 1, 1) if use_prefill_config else (64, 1, 2)
    if is_fp8:
        if base_programs <= 24:
            return 64, 64, 2
        if base_programs <= 32:
            return 32, 16, 1
        if base_programs <= 64:
            return 32, 8, 1
        if base_programs <= 128:
            return 32, 4, 1
        if base_programs <= 256:
            return 32, 8, 1
        return 32, 4, 1
    if base_programs <= 32:
        return 64, 64, 2
    if base_programs <= 64:
        return 32, 16, 1
    if base_programs <= 256:
        return 32, 8, 1
    return 32, 4, 1


def _select_config(
    num_rows: "int",
    num_kv_heads: "int",
    use_prefill_config: "bool",
    num_columns: "int",
    is_fp8: "bool" = False,
) -> "tuple[int, int, int, int]":
    """Select (block_n, num_warps, num_tiles, num_splits) for the kernel.

    Keyed on base_programs = num_rows * num_kv_heads. The bp > 2048 region splits
    on use_prefill_config (capture-stable: at FULL-graph capture max_query_len is
    the uniform decode/verify length). This default table was tuned on GB300;
    sm_120 (RTX PRO 6000 Blackwell) dispatches to _select_sm120_config instead,
    and sm_90 (Hopper) to _select_sm90_config.
    """
    base_programs = num_rows * num_kv_heads
    if _is_sm120():
        BLOCK_N, target_splits, num_warps = _select_sm120_config(
            base_programs, use_prefill_config, is_fp8
        )
    elif _is_sm90():
        BLOCK_N, target_splits, num_warps = _select_sm90_config(
            base_programs, use_prefill_config, is_fp8
        )
    elif base_programs > 2048:
        BLOCK_N, target_splits, num_warps = (
            (32, 1, 1) if use_prefill_config else (64, 1, 2)
        )
    elif base_programs <= 24:
        BLOCK_N, target_splits, num_warps = 32, 64, 4
    elif base_programs <= 32:
        BLOCK_N, target_splits, num_warps = 32, 16, 1
    elif base_programs <= 64:
        BLOCK_N, target_splits, num_warps = 32, 8, 1
    elif base_programs <= 128:
        BLOCK_N, target_splits, num_warps = 32, 4, 1
    elif base_programs <= 256:
        BLOCK_N, target_splits, num_warps = 32, 8, 1
    elif base_programs <= 512:
        BLOCK_N, target_splits, num_warps = 64, 4, 2
    else:
        BLOCK_N, target_splits, num_warps = 64, 1, 2
    num_tiles = triton.cdiv(num_columns, BLOCK_N)
    # Never more splits than tiles, never empty.
    num_splits = min(target_splits, num_tiles)
    return BLOCK_N, num_warps, num_tiles, num_splits


def _split_attention(
    q: "torch.Tensor",
    k_cache: "torch.Tensor",
    v_cache: "torch.Tensor",
    logical_indices: "torch.Tensor",
    block_table: "torch.Tensor",
    token_to_req: "torch.Tensor",
    use_prefill_config: "bool",
    out: "torch.Tensor | None" = None,
    k_scale: "float | None" = None,
    v_scale: "float | None" = None,
    *,
    output_gate: "torch.Tensor",
) -> "torch.Tensor":
    """Run sparse GQA directly over paged BF16 or FP8-e4m3 K/V caches.

    With fp8 caches, k_scale/v_scale are the layer's per-tensor dequant scales
    as host floats (e.g. layer._k_scale_float/_v_scale_float): k_scale is
    pre-multiplied into the softmax scale and v_scale becomes the kernel's
    output scale, so the kernel needs no device scale buffers.

    logical_indices is the PACKED selection buffer: [rows, selection_width + 1]
    with the trailing column holding each row's valid-entry count (written by
    the expand kernel; never a token index). The kernel reads it as the
    tile-loop bound. use_prefill_config only steers the top of the config table; see
    _select_config.
    """
    if q.ndim != 3 or k_cache.ndim != 4 or v_cache.shape != k_cache.shape:
        raise ValueError("QSA sparse attention received invalid Q/K/V shapes")
    if logical_indices.ndim != 2 or logical_indices.shape[0] != q.shape[0]:
        raise ValueError("QSA indices must have one row per query")
    if token_to_req.shape != (q.shape[0],) or block_table.ndim != 2:
        raise ValueError("QSA sparse attention metadata has invalid shapes")
    if not all(k_cache.shape[:3]) or not all(block_table.shape):
        raise ValueError("QSA sparse attention cache and block table must be nonempty")
    if logical_indices.shape[1] < 2:
        raise ValueError(
            "QSA packed indices need selection columns plus the count column"
        )
    if q.shape[2] != k_cache.shape[3] or q.shape[1] % k_cache.shape[2]:
        raise ValueError("QSA sparse attention requires valid grouped-query heads")
    head_dim = q.shape[2]
    assert head_dim >= 16 and (head_dim & (head_dim - 1)) == 0
    assert q.dtype == torch.bfloat16
    assert k_cache.dtype == v_cache.dtype
    is_fp8 = k_cache.dtype == torch.float8_e4m3fn
    if is_fp8:
        assert k_scale is not None and v_scale is not None
        # Host pre-multiply: fold the K dequant scale into the attention scale
        # and pass V's dequant scale as the kernel's output scale.
        softmax_scale = (head_dim**-0.5) * float(k_scale)
        output_scale = float(v_scale)
    else:
        assert k_cache.dtype == torch.bfloat16
        softmax_scale = head_dim**-0.5
        output_scale = 1.0
    assert logical_indices.dtype == block_table.dtype == torch.int32
    assert token_to_req.dtype == torch.int32
    assert q.device == k_cache.device == v_cache.device
    assert q.device == logical_indices.device == block_table.device
    assert q.device == token_to_req.device
    assert q.stride(2) == k_cache.stride(3) == v_cache.stride(3) == 1
    assert logical_indices.stride(1) == block_table.stride(1) == 1
    assert token_to_req.stride(0) == 1

    if out is None:
        out = torch.empty_like(q)
    if out.shape != q.shape:
        raise ValueError("QSA sparse output must match its query")
    assert out.dtype == q.dtype and out.device == q.device
    assert out.stride(2) == 1
    output_gate_view = out
    if output_gate is not None:
        assert output_gate.is_contiguous()
        output_gate_view = output_gate.view_as(q)
    if not q.shape[0]:
        return out

    group_size = q.shape[1] // k_cache.shape[2]
    block_m = max(QSA_GROUP_TILE, triton.next_power_of_2(group_size))
    selection_width = logical_indices.shape[1] - 1  # trailing column is the count
    reference_block_n, _, _, reference_splits = _select_config(
        q.shape[0], k_cache.shape[2], use_prefill_config, selection_width, is_fp8
    )
    block_n, partial_warps = 64, 8
    num_tiles = triton.cdiv(selection_width, block_n)
    num_splits = min(reference_splits, num_tiles)

    # Split=1 writes output directly and compiles out all workspace accesses.
    if num_splits == 1:
        partial_output = out
        partial_lse = out
    else:
        # FP32 partials preserve accuracy when merging independently normalized
        # splits.
        partial_output = torch.empty(
            (num_splits, *q.shape), dtype=torch.float32, device=q.device
        )
        partial_lse = torch.empty(
            (num_splits, q.shape[0], q.shape[1]),
            dtype=torch.float32,
            device=q.device,
        )

    partial_grid = (q.shape[0], k_cache.shape[2], num_splits)
    _qsa_sparse_paged_gqa_splitk_kernel[partial_grid](
        q,
        k_cache,
        v_cache,
        logical_indices,
        block_table,
        token_to_req,
        partial_output,
        partial_lse,
        out,
        softmax_scale,
        output_scale,
        output_gate_view,
        q.stride(0),
        q.stride(1),
        k_cache.stride(0),
        k_cache.stride(1),
        k_cache.stride(2),
        v_cache.stride(0),
        v_cache.stride(1),
        v_cache.stride(2),
        logical_indices.stride(0),
        block_table.stride(0),
        out.stride(0),
        out.stride(1),
        output_gate_view.stride(0),
        output_gate_view.stride(1),
        q.shape[0],
        k_cache.shape[0],
        block_table.shape[0],
        TOPK=selection_width,
        PAGE_SIZE=k_cache.shape[1],
        PAGE_TABLE_WIDTH=block_table.shape[1],
        GROUP_SIZE=group_size,
        HEAD_DIM=q.shape[2],
        NUM_QUERY_HEADS=q.shape[1],
        NUM_SPLITS=num_splits,
        NUM_TILES=num_tiles,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        REF_BLOCK_N=reference_block_n,
        IS_FP8=is_fp8,
        HAS_OUTPUT_GATE=output_gate is not None,
        num_warps=partial_warps,
        num_stages=2,
    )
    if num_splits == 1:
        return out

    _qsa_merge_splitk_kernel[(q.shape[0], q.shape[1])](
        partial_output,
        partial_lse,
        out,
        output_gate_view,
        out.stride(0),
        out.stride(1),
        output_gate_view.stride(0),
        output_gate_view.stride(1),
        q.shape[0],
        HEAD_DIM=q.shape[2],
        NUM_QUERY_HEADS=q.shape[1],
        NUM_SPLITS=num_splits,
        BLOCK_SPLITS=triton.next_power_of_2(num_splits),
        HAS_OUTPUT_GATE=output_gate is not None,
        num_warps=2,
        num_stages=1,
    )
    return out


# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors


def qsa_sparse_paged_attention_vllm(
    q,
    k_cache,
    v_cache,
    logical_indices,
    block_table,
    token_to_req,
    use_prefill_config,
    out=None,
    k_scale=None,
    v_scale=None,
    *,
    output_gate,
):
    if not (
        q.ndim == 3
        and q.shape[1:] == (6, 256)
        and q.dtype == torch.bfloat16
        and k_cache.ndim == 4
        and k_cache.shape[2:] == (1, 256)
        and k_cache.dtype in (torch.bfloat16, torch.float8_e4m3fn)
        and v_cache.dtype == k_cache.dtype
    ):
        from flaggems_vllm.ops.qwen4.qsa_sparse_paged_attention import (
            qsa_sparse_paged_attention as generic_qsa,
        )

        return generic_qsa(
            q,
            k_cache,
            v_cache,
            logical_indices,
            block_table,
            token_to_req,
            use_prefill_config,
            out,
            k_scale,
            v_scale,
            output_gate=output_gate,
        )
    if (
        use_prefill_config
        and q.ndim == 3
        and q.shape[0] > 32
        and q.shape[1:] == (6, 256)
        and q.dtype == torch.bfloat16
        and k_cache.ndim == 4
        and k_cache.shape[2:] == (1, 256)
        and k_cache.dtype == torch.bfloat16
        and v_cache.dtype == torch.bfloat16
    ):
        fn = _prefill_attention
    else:
        fn = _split_attention
    return fn(
        q,
        k_cache,
        v_cache,
        logical_indices,
        block_table,
        token_to_req,
        use_prefill_config,
        out,
        k_scale,
        v_scale,
        output_gate=output_gate,
    )
