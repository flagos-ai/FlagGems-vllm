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

"""Hygon DCU backend for ``sparse_flash_attention``.

Implements the shared-KV MLA ``sparse_flash_attention`` contract (matching the
Ascend backend interface and tuple outputs ``(attention_out, softmax_max,
softmax_sum)``) without re-exporting unrelated FlashMLA or index-helper ops.
"""

import functools
import logging
import math
import os
from typing import Tuple

import torch
import triton
import triton.language as tl

_WORKSPACE_LIMIT = 64 * 1024**2


@functools.lru_cache(maxsize=16)
def _device_info(device_index: int) -> Tuple[str, int]:
    props = torch.cuda.get_device_properties(device_index)
    return props.gcnArchName.split(":")[0], props.multi_processor_count


logger = logging.getLogger(__name__)

__all__ = ["sparse_flash_attention"]

_MAIN_DIM = 512
_ROPE_DIM = 64
_INT64_MAX = 2**63 - 1
_SUPPORTED_HEADS = (1, 2, 4, 8, 16, 32, 64, 128)


@triton.jit
def _query_metadata(
    token_idx,
    query_lengths_ptr,
    kv_lengths_ptr,
    num_requests,
    query_capacity,
    kv_capacity,
    query_len_stride,
    kv_len_stride,
    REQ_LANES: tl.constexpr,
    QUERY_IS_TND: tl.constexpr,
    KV_IS_TND: tl.constexpr,
    HAS_QUERY_LENGTHS: tl.constexpr,
    HAS_KV_LENGTHS: tl.constexpr,
    CAUSAL: tl.constexpr,
    EXTRACT_TILE: tl.constexpr,
):
    if QUERY_IS_TND:
        if EXTRACT_TILE is not None:
            req_ids = tl.arange(0, REQ_LANES)
            ends = tl.load(
                query_lengths_ptr + req_ids * query_len_stride,
                req_ids < num_requests,
                other=0,
            )
            request_idx = tl.minimum(
                tl.sum(
                    ((ends <= token_idx) & (req_ids < num_requests)).to(tl.int32), 0
                ),
                num_requests - 1,
            )
            query_end = tl.sum(EXTRACT_TILE(ends, request_idx, (1,)), 0)
            query_start = tl.where(
                request_idx > 0,
                tl.sum(EXTRACT_TILE(ends, tl.maximum(request_idx - 1, 0), (1,)), 0),
                0,
            )
        else:
            left = tl.full((), 0, tl.int32)
            right = (num_requests - 1).to(tl.int32)
            while left < right:
                mid = left + (right - left) // 2
                end_val = tl.load(query_lengths_ptr + mid * query_len_stride)
                left = tl.where(end_val <= token_idx, mid + 1, left)
                right = tl.where(end_val > token_idx, mid, right)
            request_idx = left
            query_end = tl.load(query_lengths_ptr + request_idx * query_len_stride)
            query_start = tl.load(
                query_lengths_ptr + (request_idx - 1) * query_len_stride,
                request_idx > 0,
                other=0,
            )
        query_pos = token_idx.to(tl.int64) - query_start
        query_len = query_end.to(tl.int64) - query_start
    else:
        request_idx = token_idx // query_capacity
        query_pos = (token_idx % query_capacity).to(tl.int64)
        query_len = (
            tl.load(query_lengths_ptr + request_idx * query_len_stride).to(tl.int64)
            if HAS_QUERY_LENGTHS
            else query_capacity.to(tl.int64)
        )

    kv_start = tl.full((), 0, tl.int64)
    kv_cap_i64 = tl.full((), 0, tl.int64) + kv_capacity
    if HAS_KV_LENGTHS:
        kv_len = tl.load(kv_lengths_ptr + request_idx * kv_len_stride).to(tl.int64)
        if KV_IS_TND:
            prev_end = tl.load(
                kv_lengths_ptr + (request_idx - 1) * kv_len_stride,
                request_idx > 0,
                other=0,
            ).to(tl.int64)
            kv_start = tl.minimum(tl.maximum(prev_end, 0), kv_cap_i64)
            kv_len -= kv_start
        kv_len = tl.minimum(kv_len, kv_cap_i64 - kv_start)
    else:
        kv_len = kv_cap_i64
    kv_end = (
        tl.minimum(kv_len, kv_len - query_len + query_pos + 1) if CAUSAL else kv_len
    )
    kv_end = tl.where(
        (query_pos >= 0) & (query_pos < query_len), tl.maximum(kv_end, 0), 0
    )
    return request_idx.to(tl.int64), query_pos, kv_start, kv_end


@triton.jit(
    do_not_specialize=[
        "scale_value",
        "query_capacity",
        "kv_capacity",
        "physical_pages",
        "tiles_per_split",
        "num_requests",
        "sparse_count",
        "num_splits",
        "idx_s0",
        "idx_s1",
        "table_s0",
    ]
)
def _sfa_attention_partials(
    query_ptr,
    key_ptr,
    query_rope_ptr,
    key_rope_ptr,
    indices_ptr,
    page_table_ptr,
    query_lengths_ptr,
    kv_lengths_ptr,
    output_ptr,
    row_max_ptr,
    row_sum_ptr,
    scale_value,
    query_capacity,
    kv_capacity,
    physical_pages,
    tiles_per_split,
    num_requests,
    sparse_count,
    num_splits,
    q_s0,
    q_s1,
    q_s2,
    q_s3,
    k_s0,
    k_s1,
    k_s2,
    qr_s0,
    qr_s1,
    qr_s2,
    qr_s3,
    kr_s0,
    kr_s1,
    kr_s2,
    idx_s0,
    idx_s1,
    idx_s2,
    table_s0,
    table_s1,
    query_len_stride,
    kv_len_stride,
    HEADS: tl.constexpr,
    SPARSE_BLOCK: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    PAGE_LOG2: tl.constexpr,
    REQ_LANES: tl.constexpr,
    QUERY_IS_TND: tl.constexpr,
    KV_IS_TND: tl.constexpr,
    HAS_QUERY_LENGTHS: tl.constexpr,
    HAS_KV_LENGTHS: tl.constexpr,
    CAUSAL: tl.constexpr,
    RETURN_STATS: tl.constexpr,
    HEAD_TILE: tl.constexpr,
    KEY_TILE: tl.constexpr,
    MAIN_DIM: tl.constexpr,
    ROPE_DIM: tl.constexpr,
    SINGLE_SPLIT: tl.constexpr,
    EXTRACT_TILE: tl.constexpr,
    Q_LAST_CONTIG: tl.constexpr,
    K_LAST_CONTIG: tl.constexpr,
    QR_LAST_CONTIG: tl.constexpr,
    KR_LAST_CONTIG: tl.constexpr,
    KV_CONTIG: tl.constexpr,
    NARROW_KV_OFFSETS: tl.constexpr = False,
):
    token_idx = tl.program_id(0)
    split_idx = 0 if SINGLE_SPLIT else (tl.program_id(1) % num_splits)
    head_block_idx = (
        tl.program_id(1) if SINGLE_SPLIT else (tl.program_id(1) // num_splits)
    )
    head_indices = head_block_idx * HEAD_TILE + tl.arange(0, HEAD_TILE)
    request_idx, query_pos, kv_start, kv_end = _query_metadata(
        token_idx,
        query_lengths_ptr,
        kv_lengths_ptr,
        num_requests,
        query_capacity,
        kv_capacity,
        query_len_stride,
        kv_len_stride,
        REQ_LANES,
        QUERY_IS_TND,
        KV_IS_TND,
        HAS_QUERY_LENGTHS,
        HAS_KV_LENGTHS,
        CAUSAL,
        EXTRACT_TILE,
    )
    if QUERY_IS_TND:
        query_pos = token_idx.to(tl.int64)
    rope_cols = tl.arange(0, ROPE_DIM)
    main_cols = tl.arange(0, MAIN_DIM)
    q_col_offs = main_cols[None, :] if Q_LAST_CONTIG else main_cols[None, :] * q_s3
    qr_col_offs = rope_cols[None, :] if QR_LAST_CONTIG else rope_cols[None, :] * qr_s3
    k_col_offs = main_cols[None, :] if K_LAST_CONTIG else main_cols[None, :] * k_s2
    kr_col_offs = rope_cols[None, :] if KR_LAST_CONTIG else rope_cols[None, :] * kr_s2
    query_base = (
        query_ptr
        + request_idx * q_s0
        + query_pos * q_s1
        + head_indices.to(tl.int64) * q_s2
    )
    query_tile = tl.load(
        query_base[:, None] + q_col_offs,
        head_indices[:, None] < HEADS,
        other=0,
    )
    query_rope_tile = tl.load(
        query_rope_ptr
        + request_idx * qr_s0
        + query_pos * qr_s1
        + head_indices[:, None].to(tl.int64) * qr_s2
        + qr_col_offs,
        head_indices[:, None] < HEADS,
        other=0,
    )
    numerator = tl.zeros((HEAD_TILE, MAIN_DIM), tl.float32)
    score_max = tl.full((HEAD_TILE,), float("-inf"), tl.float32)
    weight_sum = tl.zeros((HEAD_TILE,), tl.float32)

    indices_row_ptr = indices_ptr + request_idx * idx_s0 + query_pos * idx_s1
    page_table_row_ptr = page_table_ptr + request_idx * table_s0
    sparse_count_i64 = sparse_count.to(tl.int64)
    selected_slots = (
        tl.minimum(sparse_count_i64, tl.cdiv(kv_end, SPARSE_BLOCK)) * SPARSE_BLOCK
    )
    tile_start = split_idx * tiles_per_split
    tile_stop = tl.minimum(
        tile_start + tiles_per_split, tl.cdiv(selected_slots, KEY_TILE)
    )
    key_row_offsets = tl.arange(0, KEY_TILE)
    for tile_idx in tl.range(tile_start, tile_stop):
        sparse_pos = tile_idx * KEY_TILE + key_row_offsets
        block_indices = tl.load(
            indices_row_ptr + (sparse_pos // SPARSE_BLOCK).to(tl.int64) * idx_s2,
            sparse_pos < selected_slots,
            other=-1,
        )
        logical_row = block_indices.to(tl.int64) * SPARSE_BLOCK + (
            sparse_pos % SPARSE_BLOCK
        )
        is_valid = (block_indices >= 0) & (logical_row < kv_end)
        if PAGE_SIZE > 0:
            logical_page = (
                (logical_row >> PAGE_LOG2)
                if PAGE_LOG2 >= 0
                else (logical_row // PAGE_SIZE)
            )
            row_in_page = (
                (logical_row & (PAGE_SIZE - 1))
                if PAGE_LOG2 >= 0
                else (logical_row % PAGE_SIZE)
            )
            physical_page = tl.load(
                page_table_row_ptr + logical_page * table_s1,
                is_valid,
                other=-1,
            ).to(tl.int64)
            is_valid &= (physical_page >= 0) & (physical_page < physical_pages)
            if KV_CONTIG:
                kv_slot = (
                    (physical_page << PAGE_LOG2) + row_in_page
                    if PAGE_LOG2 >= 0
                    else physical_page * PAGE_SIZE + row_in_page
                )
                key_row_off = kv_slot * MAIN_DIM
                rope_row_off = kv_slot * ROPE_DIM
            else:
                key_row_off = physical_page * k_s0 + row_in_page * k_s1
                rope_row_off = physical_page * kr_s0 + row_in_page * kr_s1
        elif KV_IS_TND:
            if KV_CONTIG:
                kv_slot = kv_start + logical_row
                key_row_off = kv_slot * MAIN_DIM
                rope_row_off = kv_slot * ROPE_DIM
            else:
                key_row_off = (kv_start + logical_row) * k_s0
                rope_row_off = (kv_start + logical_row) * kr_s0
        else:
            key_row_off = request_idx * k_s0 + logical_row * k_s1
            rope_row_off = request_idx * kr_s0 + logical_row * kr_s1
        if NARROW_KV_OFFSETS:
            key_row_off = key_row_off.to(tl.int32)
            rope_row_off = rope_row_off.to(tl.int32)

        key_tile = tl.load(
            key_ptr + key_row_off[:, None] + k_col_offs,
            is_valid[:, None],
            other=0,
        )
        rope_tile = tl.load(
            key_rope_ptr + rope_row_off[:, None] + kr_col_offs,
            is_valid[:, None],
            other=0,
        )
        scores = tl.dot(query_tile, tl.trans(key_tile))
        scores = tl.where(
            is_valid[None, :],
            tl.dot(query_rope_tile, tl.trans(rope_tile), scores) * scale_value,
            float("-inf"),
        )
        next_max = tl.maximum(score_max, tl.max(scores, 1))
        safe_max = tl.where(next_max == float("-inf"), 0.0, next_max)
        prior_scale = tl.exp(score_max - safe_max)
        weights = tl.exp(scores - safe_max[:, None])
        weight_sum = weight_sum * prior_scale + tl.sum(weights, 1)
        numerator = tl.dot(
            weights.to(key_ptr.dtype.element_ty),
            key_tile,
            numerator * prior_scale[:, None],
        )
        score_max = next_max

    stats_offset = (
        token_idx.to(tl.int64) * num_splits + split_idx
    ) * HEADS + head_indices
    denom = tl.where(weight_sum > 0, weight_sum, 1.0)
    tl.store(
        output_ptr + stats_offset[:, None] * MAIN_DIM + main_cols[None, :],
        numerator / denom[:, None] if SINGLE_SPLIT else numerator,
        head_indices[:, None] < HEADS,
    )
    if SINGLE_SPLIT:
        if RETURN_STATS:
            empty_sum = (
                tl.minimum(kv_end, sparse_count_i64 * SPARSE_BLOCK).to(tl.float32)
                if SPARSE_BLOCK <= 4
                else 0.0
            )
            empty_max = tl.where(empty_sum > 0, -2.0e38, 0.0)
            tl.store(
                row_max_ptr + stats_offset,
                tl.where(weight_sum > 0, score_max, empty_max),
                head_indices < HEADS,
            )
            tl.store(
                row_sum_ptr + stats_offset,
                tl.where(weight_sum > 0, weight_sum, empty_sum),
                head_indices < HEADS,
            )
    else:
        if RETURN_STATS and SPARSE_BLOCK <= 4:
            empty_sum = tl.minimum(kv_end, sparse_count_i64 * SPARSE_BLOCK).to(
                tl.float32
            )
            weight_sum = tl.where(
                (split_idx == 0) & (weight_sum == 0), -empty_sum, weight_sum
            )
        tl.store(row_max_ptr + stats_offset, score_max, head_indices < HEADS)
        tl.store(row_sum_ptr + stats_offset, weight_sum, head_indices < HEADS)


@triton.jit(do_not_specialize=["num_splits"])
def _sfa_merge_partials(
    partials_ptr,
    partial_max_ptr,
    partial_sum_ptr,
    output_ptr,
    row_max_ptr,
    row_sum_ptr,
    num_splits,
    HEADS: tl.constexpr,
    SPLIT_TILE: tl.constexpr,
    MAIN_DIM: tl.constexpr,
    DIM_TILE: tl.constexpr,
    RETURN_STATS: tl.constexpr,
    HEAD_GROUP: tl.constexpr,
):
    token_idx = tl.program_id(0).to(tl.int64)
    dim_chunk = tl.program_id(1)
    head_indices = tl.program_id(2) * HEAD_GROUP + tl.arange(0, HEAD_GROUP)
    split_indices = tl.arange(0, SPLIT_TILE)
    partial_row = (token_idx * num_splits + split_indices[None, :]) * HEADS + (
        head_indices[:, None]
    )
    in_bounds = (head_indices[:, None] < HEADS) & (split_indices[None, :] < num_splits)
    max_by_split = tl.load(
        partial_max_ptr + partial_row, in_bounds, other=float("-inf")
    )
    sum_by_split = tl.load(partial_sum_ptr + partial_row, in_bounds, other=0.0)
    is_valid = sum_by_split > 0
    global_max = tl.max(tl.where(is_valid, max_by_split, float("-inf")), 1)
    safe_max = tl.where(global_max == float("-inf"), 0.0, global_max)
    rescale_factor = tl.where(is_valid, tl.exp(max_by_split - safe_max[:, None]), 0.0)
    normalizer = tl.sum(tl.maximum(sum_by_split, 0.0) * rescale_factor, 1)
    col_offsets = dim_chunk * DIM_TILE + tl.arange(0, DIM_TILE)
    partial_vals = tl.load(
        partials_ptr + partial_row[:, :, None] * MAIN_DIM + col_offsets[None, None, :],
        is_valid[:, :, None],
        other=0,
    )
    merged = tl.sum(partial_vals * rescale_factor[:, :, None], 1)
    out_row = token_idx * HEADS + head_indices
    tl.store(
        output_ptr + out_row[:, None] * MAIN_DIM + col_offsets[None, :],
        merged / tl.where(normalizer > 0, normalizer, 1.0)[:, None],
        head_indices[:, None] < HEADS,
    )
    if RETURN_STATS and dim_chunk == 0:
        empty_sum = tl.max(tl.maximum(-sum_by_split, 0.0), 1)
        empty_max = tl.where(empty_sum > 0, -2.0e38, 0.0)
        tl.store(
            row_max_ptr + out_row,
            tl.where(normalizer > 0, global_max, empty_max),
            head_indices < HEADS,
        )
        tl.store(
            row_sum_ptr + out_row,
            tl.where(normalizer > 0, normalizer, empty_sum),
            head_indices < HEADS,
        )


def _resolve_extract_tile():
    raw_version = os.environ.get("GET_FLAGGEMS_VERSION")
    version = "v1" if raw_version is None else raw_version
    if version == "v0":
        return None
    if version == "v2":
        raise NotImplementedError("Sparse flash attention v2 is reserved")
    if version != "v1":
        raise ValueError(
            f"Invalid GET_FLAGGEMS_VERSION={version!r}; expected v0, v1 or v2"
        )
    try:
        from triton.experimental.tle import get_supported_primitives
        from triton.experimental.tle.language import extract_tile

        if "extract_tile" in get_supported_primitives():
            return extract_tile
    except (ImportError, AttributeError):
        pass
    if raw_version is not None:
        raise RuntimeError(
            "DCU sparse_flash_attention v1 requires FlagTree TLE extract_tile"
        )
    return None


def _tnd_or_bsnd_strides(tensor: torch.Tensor, is_tnd: bool):
    return (0, *tensor.stride()) if is_tnd else tensor.stride()


def _byte_extent(tensor: torch.Tensor) -> int:
    return tensor.element_size() * (
        1
        + sum((dim - 1) * stride for dim, stride in zip(tensor.shape, tensor.stride()))
    )


def sparse_flash_attention(
    query,
    key,
    value,
    sparse_indices,
    scale_value,
    *,
    block_table=None,
    actual_seq_lengths_query=None,
    actual_seq_lengths_kv=None,
    query_rope=None,
    key_rope=None,
    sparse_block_size=1,
    layout_query="BSND",
    layout_kv="BSND",
    sparse_mode=3,
    pre_tokens=_INT64_MAX,
    next_tokens=_INT64_MAX,
    attention_mode=2,
    return_softmax_lse=False,
):
    """Compute shared-KV sparse MLA and optional FP32 softmax statistics on Hygon DCU."""
    logger.debug("GEMS_HYGON SPARSE_FLASH_ATTENTION")
    extract_tile = _resolve_extract_tile()
    optional = (
        block_table,
        actual_seq_lengths_query,
        actual_seq_lengths_kv,
        query_rope,
        key_rope,
    )
    tensors = (query, key, value, sparse_indices) + tuple(
        tensor for tensor in optional if tensor is not None
    )
    if not all(isinstance(tensor, torch.Tensor) for tensor in tensors):
        raise TypeError(
            "SFA tensor arguments must be tensors or None for optional arguments"
        )
    if query.device.type != "cuda" or torch.version.hip is None:
        raise NotImplementedError("DCU sparse flash attention requires a HIP device")
    if any(tensor.device != query.device for tensor in tensors):
        raise ValueError("all tensors must be on the query device")
    if any(tensor.numel() == 0 for tensor in tensors):
        raise ValueError("provided tensors must be nonempty")
    if any(tensor.requires_grad for tensor in tensors):
        raise NotImplementedError("sparse flash attention is forward-only")
    if layout_query not in ("TND", "BSND") or layout_kv not in (
        "TND",
        "BSND",
        "PA_BSND",
    ):
        raise NotImplementedError("unsupported query/cache layout")
    query_is_tnd = layout_query == "TND"
    key_is_tnd = layout_kv == "TND"
    paged = layout_kv == "PA_BSND"
    if not paged and layout_query != layout_kv:
        raise ValueError("nonpaged query and cache layouts must match")
    if attention_mode != 2 or sparse_mode not in (0, 3):
        raise NotImplementedError("only MLA absorb and sparse_mode 0/3 are supported")
    if pre_tokens != _INT64_MAX or next_tokens != _INT64_MAX:
        raise NotImplementedError("pre_tokens and next_tokens require their defaults")
    if (
        not isinstance(sparse_block_size, int)
        or sparse_block_size not in _SUPPORTED_HEADS
    ):
        raise NotImplementedError(
            "sparse_block_size must be a power of two in [1, 128]"
        )
    if not isinstance(return_softmax_lse, bool):
        raise TypeError("return_softmax_lse must be a bool")
    if not isinstance(scale_value, (int, float)) or not math.isfinite(scale_value):
        raise ValueError("scale_value must be a finite scalar")
    if query_rope is None or key_rope is None:
        raise NotImplementedError("this MLA interface requires separate query/key RoPE")
    if query.dtype not in (torch.float16, torch.bfloat16):
        raise NotImplementedError("floating inputs must be FP16 or BF16")
    if any(
        tensor.dtype != query.dtype for tensor in (key, value, query_rope, key_rope)
    ):
        raise ValueError("all floating inputs must have the same dtype")
    if any(
        tensor is not None and tensor.dtype != torch.int32
        for tensor in (
            sparse_indices,
            block_table,
            actual_seq_lengths_query,
            actual_seq_lengths_kv,
        )
    ):
        raise NotImplementedError("indices, page tables and lengths must be int32")
    if (
        value.shape != key.shape
        or value.stride() != key.stride()
        or value.data_ptr() != key.data_ptr()
    ):
        raise NotImplementedError("shared-KV MLA requires value to alias key")
    if query.ndim != (3 if query_is_tnd else 4) or query.shape[-1] != _MAIN_DIM:
        raise ValueError("query rank must match its layout, with main dimension 512")
    if key.ndim != (3 if key_is_tnd else 4) or key.shape[-2:] != (1, _MAIN_DIM):
        raise ValueError(
            "cache rank must match its layout, with one KV head and dimension 512"
        )
    heads = query.shape[-2]
    if heads not in _SUPPORTED_HEADS:
        raise NotImplementedError("query heads must be a power of two in [1, 128]")
    if query_rope.shape != (*query.shape[:-1], _ROPE_DIM) or key_rope.shape != (
        *key.shape[:-1],
        _ROPE_DIM,
    ):
        raise ValueError("RoPE must match query/cache with dimension 64")
    if (
        sparse_indices.ndim != query.ndim
        or sparse_indices.shape[:-2] != query.shape[:-2]
        or sparse_indices.shape[-2] != 1
    ):
        raise ValueError("sparse_indices must match query tokens with one KV head")

    if query_is_tnd:
        if actual_seq_lengths_query is None or actual_seq_lengths_query.ndim != 1:
            raise ValueError("TND query requires cumulative query lengths")
        requests = actual_seq_lengths_query.numel()
        query_capacity = 0
        tokens = query.shape[0]
        stats_shape = (1, tokens, heads)
    else:
        requests, query_capacity = query.shape[:2]
        tokens = requests * query_capacity
        stats_shape = (requests, 1, query_capacity, heads)
    if any(
        lengths is not None and lengths.shape != (requests,)
        for lengths in (actual_seq_lengths_query, actual_seq_lengths_kv)
    ):
        raise ValueError("length tensors must have shape [batch_size]")
    if (key_is_tnd or paged) and actual_seq_lengths_kv is None:
        raise ValueError("TND/paged KV requires actual_seq_lengths_kv")

    page_size = 0
    if paged:
        page_size = key.shape[1]
        if page_size > 1024 or page_size % 16 or page_size % sparse_block_size:
            raise ValueError(
                "page size must be 16-aligned, <=1024 and divisible by sparse_block_size"
            )
        if (
            block_table is None
            or block_table.ndim != 2
            or block_table.shape[0] != requests
        ):
            raise ValueError(
                "paged KV requires block_table [batch_size,pages_per_request]"
            )
        kv_capacity = page_size * block_table.shape[1]
    else:
        if block_table is not None:
            raise ValueError("block_table is only used with paged KV")
        if not key_is_tnd and key.shape[0] != requests:
            raise ValueError("query and cache batch sizes must match")
        kv_capacity = key.shape[0] if key_is_tnd else key.shape[1]

    sparse_count = sparse_indices.shape[-1]
    selected_rows = (
        min(triton.cdiv(kv_capacity, sparse_block_size), sparse_count)
        * sparse_block_size
    )
    page_log2 = (
        (page_size.bit_length() - 1)
        if (page_size > 0 and (page_size & (page_size - 1)) == 0)
        else -1
    )
    _, cu_count = _device_info(query.device.index or 0)
    head_tile = 64 if heads >= 64 else (32 if heads >= 32 else 16)
    key_tile = 32
    head_tiles = triton.cdiv(heads, head_tile)
    max_ws_splits = max(
        1, _WORKSPACE_LIMIT // max(1, tokens * heads * (_MAIN_DIM + 2) * 4)
    )
    splits = max(
        1,
        min(
            16,
            triton.cdiv(selected_rows, key_tile),
            triton.cdiv(2 * cu_count, max(1, tokens * head_tiles)),
            max_ws_splits,
        ),
    )

    output = torch.empty(query.shape, dtype=query.dtype, device=query.device)
    row_max = torch.empty(
        stats_shape if return_softmax_lse else (0,),
        dtype=torch.float32,
        device=query.device,
    )
    row_sum = torch.empty_like(row_max)
    if splits > 1:
        partials = torch.empty(
            (tokens, splits, heads, _MAIN_DIM), dtype=torch.float32, device=query.device
        )
        partial_max = torch.empty(
            (tokens, splits, heads), dtype=torch.float32, device=query.device
        )
        partial_sum = torch.empty_like(partial_max)
    else:
        partials, partial_max, partial_sum = output, row_max, row_sum

    q_strides = _tnd_or_bsnd_strides(query, query_is_tnd)
    qr_strides = _tnd_or_bsnd_strides(query_rope, query_is_tnd)
    idx_strides = _tnd_or_bsnd_strides(sparse_indices, query_is_tnd)
    k_strides = (key.stride(0), 0 if key_is_tnd else key.stride(1), key.stride(-1))
    kr_strides = (
        key_rope.stride(0),
        0 if key_is_tnd else key_rope.stride(1),
        key_rope.stride(-1),
    )
    query_len_stride = (
        actual_seq_lengths_query.stride(0)
        if actual_seq_lengths_query is not None
        else 0
    )
    kv_len_stride = (
        actual_seq_lengths_kv.stride(0) if actual_seq_lengths_kv is not None else 0
    )
    query_extract_tile = extract_tile if (query_is_tnd and requests <= 128) else None
    req_lanes = 128 if query_extract_tile is not None else 0
    table_strides = block_table.stride() if paged else (0, 0)
    physical_pages = key.shape[0] if paged else 0
    causal = sparse_mode == 3
    query_lengths_tensor = (
        actual_seq_lengths_query
        if actual_seq_lengths_query is not None
        else sparse_indices
    )
    kv_lengths_tensor = (
        actual_seq_lengths_kv if actual_seq_lengths_kv is not None else sparse_indices
    )
    narrow_kv_offsets = max(_byte_extent(key), _byte_extent(key_rope)) < 2**31
    kv_contig = (
        k_strides == (page_size * _MAIN_DIM, _MAIN_DIM, 1)
        and kr_strides == (page_size * _ROPE_DIM, _ROPE_DIM, 1)
        if paged
        else (
            key_is_tnd
            and k_strides == (_MAIN_DIM, 0, 1)
            and kr_strides == (_ROPE_DIM, 0, 1)
        )
    )

    with torch.cuda.device(query.device):
        _sfa_attention_partials[(tokens, head_tiles * splits)](
            query,
            key,
            query_rope,
            key_rope,
            sparse_indices,
            block_table if paged else sparse_indices,
            query_lengths_tensor,
            kv_lengths_tensor,
            partials,
            partial_max,
            partial_sum,
            float(scale_value),
            query_capacity,
            kv_capacity,
            physical_pages,
            max(1, triton.cdiv(selected_rows, splits * key_tile)),
            requests,
            sparse_count,
            splits,
            q_strides[0],
            q_strides[1],
            q_strides[2],
            q_strides[3],
            k_strides[0],
            k_strides[1],
            k_strides[2],
            qr_strides[0],
            qr_strides[1],
            qr_strides[2],
            qr_strides[3],
            kr_strides[0],
            kr_strides[1],
            kr_strides[2],
            idx_strides[0],
            idx_strides[1],
            idx_strides[-1],
            table_strides[0],
            table_strides[1],
            query_len_stride,
            kv_len_stride,
            HEADS=heads,
            SPARSE_BLOCK=sparse_block_size,
            PAGE_SIZE=page_size,
            PAGE_LOG2=page_log2,
            REQ_LANES=req_lanes,
            QUERY_IS_TND=query_is_tnd,
            KV_IS_TND=key_is_tnd,
            HAS_QUERY_LENGTHS=actual_seq_lengths_query is not None,
            HAS_KV_LENGTHS=actual_seq_lengths_kv is not None,
            CAUSAL=causal,
            RETURN_STATS=return_softmax_lse,
            HEAD_TILE=head_tile,
            KEY_TILE=key_tile,
            MAIN_DIM=_MAIN_DIM,
            ROPE_DIM=_ROPE_DIM,
            SINGLE_SPLIT=splits == 1,
            EXTRACT_TILE=query_extract_tile,
            Q_LAST_CONTIG=q_strides[3] == 1,
            K_LAST_CONTIG=k_strides[2] == 1,
            QR_LAST_CONTIG=qr_strides[3] == 1,
            KR_LAST_CONTIG=kr_strides[2] == 1,
            KV_CONTIG=kv_contig,
            NARROW_KV_OFFSETS=narrow_kv_offsets,
            num_warps=2 if head_tile == 16 else 4,
            num_stages=1,
        )
        if splits > 1:
            head_group = 2 if heads >= 2 else 1
            _sfa_merge_partials[(tokens, 2, triton.cdiv(heads, head_group))](
                partials,
                partial_max,
                partial_sum,
                output,
                row_max,
                row_sum,
                splits,
                HEADS=heads,
                SPLIT_TILE=16,
                MAIN_DIM=_MAIN_DIM,
                DIM_TILE=256,
                RETURN_STATS=return_softmax_lse,
                HEAD_GROUP=head_group,
                num_warps=4,
            )
    return output, row_max, row_sum
