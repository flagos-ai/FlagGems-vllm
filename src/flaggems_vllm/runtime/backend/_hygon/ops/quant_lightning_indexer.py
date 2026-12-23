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

"""Hygon v0/v1/v2 optimized Quant LightningIndexer."""

from __future__ import annotations

import importlib
import os

import torch
import triton
import triton.language as tl

INT64_MAX = (1 << 63) - 1
_META_NUM_ELEMS = 13
_META_CACHE: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}


def _get_meta_bufs(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Return cached ``(dev_meta, host_meta)`` int32 buffers for device-side validation."""
    dev_idx = device.index or 0
    entry = _META_CACHE.get(dev_idx)
    if entry is None or entry[0].device != device:
        dev_buf = torch.empty((_META_NUM_ELEMS,), dtype=torch.int32, device=device)
        try:
            host_buf = torch.empty(
                (_META_NUM_ELEMS,), dtype=torch.int32, pin_memory=True
            )
        except RuntimeError:
            host_buf = torch.empty((_META_NUM_ELEMS,), dtype=torch.int32)
        entry = (dev_buf, host_buf)
        _META_CACHE[dev_idx] = entry
    return entry


def _raise_if_meta_invalid(status: int) -> None:
    """Raise the canonical ValueError for a non-zero device metadata status code."""
    if status == 1:
        raise ValueError(
            "TND endpoints must be rank-local physical cumulative endpoints ending at T"
        )
    if status == 2:
        raise ValueError("insufficient block table width for raw key lengths")
    if status == 3:
        raise ValueError("block table contains an out-of-range physical page")


@triton.jit(
    do_not_specialize=[
        "num_tokens",
        "num_reqs",
        "table_width",
        "table_stride",
        "num_kv_pages",
    ]
)
def _validate_and_reduce_meta(
    ends_ptr,
    key_lens_ptr,
    table_ptr,
    out_meta_ptr,
    num_tokens,
    num_reqs,
    table_width,
    table_stride,
    num_kv_pages,
    BLOCK_SIZE: tl.constexpr = 256,
):
    """Validate TND endpoints and block-table page IDs and reduce launch metadata on device."""
    lane_offs = tl.arange(0, BLOCK_SIZE)
    bad_end = tl.full((), 0, dtype=tl.int32)
    max_k = tl.full((), 0, dtype=tl.int32)
    needed_pages = tl.full((), 0, dtype=tl.int32)
    active_reqs = tl.full((), 0, dtype=tl.int32)
    bad_mod4 = tl.full((), 0, dtype=tl.int32)
    bad_mod2 = tl.full((), 0, dtype=tl.int32)
    groups4 = tl.full((), 0, dtype=tl.int32)
    groups2 = tl.full((), 0, dtype=tl.int32)

    for base in range(0, num_reqs, BLOCK_SIZE):
        idx = base + lane_offs
        mask = idx < num_reqs
        req_end = tl.load(ends_ptr + idx, mask=mask, other=num_tokens)
        prev_end = tl.load(
            ends_ptr + tl.maximum(idx - 1, 0), mask=mask & (idx > 0), other=0
        )
        prev_end = tl.where(idx == 0, 0, prev_end)
        local_len = req_end - prev_end
        bad_end = bad_end | tl.max(
            tl.where(mask & ((req_end < 0) | (local_len < 0)), 1, 0), 0
        )
        raw_k = tl.maximum(tl.load(key_lens_ptr + idx, mask=mask, other=0), 0)
        pool_k = raw_k >> 2
        table_pages = ((raw_k.to(tl.int64) + 511) >> 9).to(tl.int32)
        act = mask & (local_len > 0)
        max_k = tl.maximum(max_k, tl.max(tl.where(act, pool_k, 0), 0))
        needed_pages = tl.maximum(
            needed_pages, tl.max(tl.where(mask, table_pages, 0), 0)
        )
        active_reqs = active_reqs + tl.sum(tl.where(act, 1, 0), 0)
        bad_mod4 = bad_mod4 | tl.max(tl.where(act & ((local_len & 3) != 0), 1, 0), 0)
        bad_mod2 = bad_mod2 | tl.max(tl.where(act & ((local_len & 1) != 0), 1, 0), 0)
        req_groups4 = (local_len + 3) >> 2
        req_groups2 = (local_len + 1) >> 1
        groups4 = groups4 + tl.sum(tl.where(act, req_groups4, 0), 0)
        groups2 = groups2 + tl.sum(tl.where(act, req_groups2, 0), 0)

    last_end = tl.load(ends_ptr + num_reqs - 1)
    if (bad_end != 0) | (last_end != num_tokens):
        status = tl.full((), 1, dtype=tl.int32)
    elif needed_pages > table_width:
        status = tl.full((), 2, dtype=tl.int32)
    else:
        bad_page = tl.full((), 0, dtype=tl.int32)
        for req_idx in range(num_reqs):
            raw_k = tl.maximum(tl.load(key_lens_ptr + req_idx), 0)
            page_cnt = ((raw_k.to(tl.int64) + 511) >> 9).to(tl.int32)
            req_table_base = req_idx.to(tl.int64) * table_stride
            for page_base in range(0, page_cnt, BLOCK_SIZE):
                page_idx = page_base + lane_offs
                page_mask = page_idx < page_cnt
                phys_page = tl.load(
                    table_ptr + req_table_base + page_idx, mask=page_mask, other=0
                )
                bad_page = bad_page | tl.max(
                    tl.where(
                        page_mask & ((phys_page < 0) | (phys_page >= num_kv_pages)),
                        1,
                        0,
                    ),
                    0,
                )
        status = tl.where(bad_page != 0, 3, 0).to(tl.int32)

    use_meta4 = tl.where((active_reqs <= 1) | (bad_mod4 == 0), 0, 1).to(tl.int32)
    use_meta2 = tl.where((active_reqs <= 1) | (bad_mod2 == 0), 0, 1).to(tl.int32)
    use_meta_flags = (use_meta4 << 1) | use_meta2

    tl.store(out_meta_ptr + 0, status)
    tl.store(out_meta_ptr + 1, max_k)
    tl.store(out_meta_ptr + 3, groups4)
    tl.store(out_meta_ptr + 4, groups2)
    tl.store(out_meta_ptr + 12, use_meta_flags)


@triton.jit
def _row_request(ends_ptr, key_lens_ptr, row_idx, num_reqs):
    """Locate request index and cmp4 causal candidate pool count for physical query ``row_idx``."""
    req_idx = 0
    req_end = tl.load(ends_ptr)
    while req_idx + 1 < num_reqs and row_idx >= req_end:
        req_idx += 1
        req_end = tl.load(ends_ptr + req_idx)
    raw_len = tl.load(key_lens_ptr + req_idx) - req_end + row_idx + 1
    return req_idx, tl.maximum(raw_len, 0) >> 2


@triton.jit
def _group_from_ends_n(ends_ptr, group_idx, num_reqs, GROUP_ROWS: tl.constexpr):
    """Map ragged ``GROUP_ROWS``-row ``group_idx`` to ``(row_start, num_rows, req_idx)``."""
    g_acc = 0
    prev_end = 0
    req_idx = 0
    row_start = 0
    num_rows = 0
    found_req = 0
    found = 0
    while req_idx < num_reqs and found == 0:
        req_end = tl.load(ends_ptr + req_idx)
        req_len = req_end - prev_end
        req_groups = (req_len + GROUP_ROWS - 1) // GROUP_ROWS
        if group_idx >= g_acc and group_idx < g_acc + req_groups:
            local_g = group_idx - g_acc
            row_start = prev_end + local_g * GROUP_ROWS
            num_rows = tl.minimum(GROUP_ROWS, req_end - row_start)
            found_req = req_idx
            found = 1
        g_acc += req_groups
        prev_end = req_end
        req_idx += 1
    return row_start, num_rows, found_req


@triton.jit
def _ord_u32(val):
    """Map IEEE FP32 values to order-preserving uint32 keys (canonicalizing -0.0 to +0.0)."""
    bits = val.to(tl.uint32, bitcast=True)
    bits = tl.where((bits & 0x7FFFFFFF) == 0, 0, bits)
    return bits ^ tl.where((bits >> 31) != 0, 0xFFFFFFFF, 0x80000000).to(tl.uint32)


def _validate_quant_lightning_indexer_inputs(
    query,
    key,
    weights,
    query_dequant_scale,
    key_dequant_scale,
    *,
    actual_seq_lengths_query=None,
    actual_seq_lengths_key=None,
    block_table=None,
    metadata=None,
    query_quant_mode=0,
    key_quant_mode=0,
    layout_query="TND",
    layout_key="PA_BSND",
    sparse_count=512,
    sparse_mode=3,
    pre_tokens=INT64_MAX,
    next_tokens=INT64_MAX,
    cmp_ratio=4,
    return_value=False,
    local_query_lengths=None,
    stride=None,
    scale_stride=None,
    expand_tokens=False,
):
    """Validate Quant LightningIndexer ABI and normalize optional local query lengths."""
    version = os.environ.get("GET_FLAGGEMS_VERSION", "v1")
    if version not in ("v0", "v1", "v2"):
        raise ValueError("GET_FLAGGEMS_VERSION must be v0, v1 or v2")
    if (
        query_quant_mode != 0
        or key_quant_mode != 0
        or layout_query != "TND"
        or layout_key != "PA_BSND"
        or sparse_mode != 3
        or pre_tokens != INT64_MAX
        or next_tokens != INT64_MAX
        or cmp_ratio != 4
        or return_value
    ):
        raise NotImplementedError(
            "quant_lightning_indexer supports the INT8 TND/PA_BSND cmp4 causal ABI"
        )
    if (
        isinstance(sparse_count, bool)
        or not isinstance(sparse_count, int)
        or not 1 <= sparse_count <= 2048
    ):
        raise ValueError("sparse_count must be an integer in [1, 2048]")
    if not isinstance(expand_tokens, bool):
        raise TypeError("expand_tokens must be a bool")

    if (
        query is None
        or key is None
        or weights is None
        or query_dequant_scale is None
        or key_dequant_scale is None
        or actual_seq_lengths_query is None
        or actual_seq_lengths_key is None
        or block_table is None
        or metadata is None
    ):
        raise ValueError("all quant tensors and metadata are required")
    dev = query.device
    if (
        dev.type != "cuda"
        or key.device != dev
        or weights.device != dev
        or query_dequant_scale.device != dev
        or key_dequant_scale.device != dev
        or actual_seq_lengths_query.device != dev
        or actual_seq_lengths_key.device != dev
        or block_table.device != dev
        or metadata.device != dev
    ):
        raise ValueError("all tensors must use the same GPU device")
    q_shape = query.shape
    k_shape = key.shape
    if (
        query.ndim != 3
        or q_shape[1] not in (32, 64)
        or q_shape[2] != 128
        or key.ndim != 4
        or k_shape[1] != 128
        or k_shape[2] != 1
        or k_shape[3] != 128
    ):
        raise ValueError("expected query[T,H,128], H in {32,64}, and key[P,128,1,128]")
    num_tokens = q_shape[0]
    heads = q_shape[1]
    if (
        weights.shape != (num_tokens, heads)
        or query_dequant_scale.shape != (num_tokens, heads)
        or key_dequant_scale.shape != (k_shape[0], 128, 1)
    ):
        raise ValueError("weight/scale shapes must match query and paged key")
    if query.dtype != torch.int8 or key.dtype != torch.int8:
        raise TypeError("query/key must be INT8")
    if (
        weights.dtype != torch.float16
        or query_dequant_scale.dtype != torch.float16
        or key_dequant_scale.dtype != torch.float16
    ):
        raise TypeError("weights and scales must be FP16")
    if (
        actual_seq_lengths_query.dtype != torch.int32
        or actual_seq_lengths_key.dtype != torch.int32
        or block_table.dtype != torch.int32
        or metadata.dtype != torch.int32
    ):
        raise TypeError("lengths, block_table and metadata must be INT32")
    if (
        metadata.shape != (1024,)
        or actual_seq_lengths_key.ndim != 1
        or actual_seq_lengths_query.shape != actual_seq_lengths_key.shape
    ):
        raise ValueError("metadata must be [1024]; lengths must be matching vectors")
    num_reqs = actual_seq_lengths_key.numel()
    if num_reqs == 0 or block_table.ndim != 2 or block_table.shape[0] != num_reqs:
        raise ValueError("block_table batch must match nonempty length metadata")
    if (
        not actual_seq_lengths_query.is_contiguous()
        or not actual_seq_lengths_key.is_contiguous()
        or block_table.stride(1) != 1
    ):
        raise ValueError(
            "length vectors and the block_table inner axis must be contiguous"
        )
    if stride is not None and int(stride) != key.stride(0):
        raise ValueError("stride must equal key.stride(0)")
    if scale_stride is not None and int(scale_stride) != key_dequant_scale.stride(0):
        raise ValueError("scale_stride must equal key_dequant_scale.stride(0)")
    for tensor in (
        query,
        key,
        weights,
        query_dequant_scale,
        key_dequant_scale,
        actual_seq_lengths_query,
        actual_seq_lengths_key,
        block_table,
        metadata,
    ):
        for stride_val in tensor.stride():
            if stride_val <= 0:
                raise ValueError("positive strides are required")

    if local_query_lengths is not None:
        local = (
            local_query_lengths.cpu().tolist()
            if isinstance(local_query_lengths, torch.Tensor)
            else list(local_query_lengths)
        )
        if (
            len(local) != num_reqs
            or any(int(val) != val or val < 0 for val in local)
            or sum(local) != num_tokens
        ):
            raise ValueError(
                "explicit local lengths must be nonnegative and sum to physical T"
            )
        ends_list, end_acc = [], 0
        for length in local:
            end_acc += int(length)
            ends_list.append(end_acc)
        actual_seq_lengths_query = torch.tensor(
            ends_list, dtype=torch.int32, device=query.device
        )

    return version, actual_seq_lengths_query, None, None


tle = None
_HCU_SYNC_CACHE: dict[int, tuple[torch.cuda.Stream, torch.cuda.Event]] = {}


def _init_hcu_tle() -> None:
    """Lazily load FlagTree TLE language extension for Hygon v1/v2."""
    global tle
    if tle is None:
        tle = importlib.import_module("triton.experimental.tle.language")


def _get_hcu_sync(device: torch.device) -> tuple[torch.cuda.Stream, torch.cuda.Event]:
    """Return cached side stream and event for overlapping device metadata D2H."""
    idx = device.index or 0
    entry = _HCU_SYNC_CACHE.get(idx)
    if entry is None:
        entry = (torch.cuda.Stream(device=device), torch.cuda.Event())
        _HCU_SYNC_CACHE[idx] = entry
    return entry


@triton.jit(
    do_not_specialize=[
        "num_reqs",
        "score_stride",
        "num_tokens",
        "total_pages",
        "table_stride",
    ]
)
def _score_hcu_tiled(
    query_ptr,
    key_ptr,
    weights_ptr,
    qscale_ptr,
    kscale_ptr,
    ends_ptr,
    key_lens_ptr,
    table_ptr,
    scores_ptr,
    num_reqs,
    score_stride,
    num_tokens,
    total_pages,
    table_stride,
    q_tok_stride,
    q_head_stride,
    q_dim_stride,
    k_page_stride,
    k_tok_stride,
    k_dim_stride,
    w_tok_stride,
    w_head_stride,
    qs_tok_stride,
    qs_head_stride,
    ks_page_stride,
    ks_tok_stride,
    NUM_HEADS: tl.constexpr,
    QUERY_TILE: tl.constexpr,
    PAGE_STEP: tl.constexpr,
    USE_META: tl.constexpr,
    CONTIG_INNER: tl.constexpr,
    PAGE_TILE: tl.constexpr = 128,
):
    """Transposed ``K @ Q^T`` INT8 MatrixCore scoring for HCU (``M=128`` always, in-wavefront reduction)."""
    group_idx = tl.program_id(0)
    page_base = tl.program_id(1) * PAGE_STEP
    if USE_META:
        row_start, num_rows, req_idx = _group_from_ends_n(
            ends_ptr, group_idx, num_reqs, QUERY_TILE
        )
    else:
        row_start = group_idx * QUERY_TILE
        num_rows = tl.minimum(QUERY_TILE, num_tokens - row_start)
        req_idx, _ = _row_request(ends_ptr, key_lens_ptr, row_start, num_reqs)

    raw0 = tl.load(key_lens_ptr + req_idx) - tl.load(ends_ptr + req_idx) + row_start + 1
    last_valid = tl.maximum(raw0 + num_rows - 1, 0) >> 2
    lane_offs = tl.arange(0, PAGE_TILE)
    query_offs = tl.arange(0, QUERY_TILE)
    query_mask = query_offs < num_rows
    neg_inf_1d = tl.full((PAGE_TILE,), float("-inf"), tl.float32)
    neg_inf_tile = tl.full((QUERY_TILE, PAGE_TILE), float("-inf"), tl.float32)
    req_table_base = req_idx.to(tl.int64) * table_stride

    if page_base * PAGE_TILE < last_valid:
        M_ROWS: tl.constexpr = QUERY_TILE * NUM_HEADS
        mh_offs = tl.arange(0, M_ROWS)
        mq_offs = mh_offs // NUM_HEADS
        mhead_offs = mh_offs % NUM_HEADS
        dim_offs = tl.arange(0, 128)
        hm_mask = mq_offs < num_rows
        row_mq_i64 = (row_start + mq_offs).to(tl.int64)
        if CONTIG_INNER:
            query_bp = tl.make_block_ptr(
                query_ptr + row_start.to(tl.int64) * (NUM_HEADS * 128),
                (num_rows * NUM_HEADS, 128),
                (128, 1),
                (0, 0),
                (M_ROWS, 128),
                (1, 0),
            )
            query_block = tl.load(query_bp, boundary_check=(0,), padding_option="zero")
        else:
            query_block = tl.load(
                query_ptr
                + row_mq_i64[:, None] * q_tok_stride
                + mhead_offs[:, None] * q_head_stride
                + dim_offs[None, :] * q_dim_stride,
                mask=hm_mask[:, None],
                other=0,
            )
        query_t = tl.trans(query_block)
        weight_vals = tl.load(
            weights_ptr + row_mq_i64 * w_tok_stride + mhead_offs * w_head_stride,
            mask=hm_mask,
            other=0.0,
        ).to(tl.float32)
        qscale_vals = tl.load(
            qscale_ptr + row_mq_i64 * qs_tok_stride + mhead_offs * qs_head_stride,
            mask=hm_mask,
            other=0.0,
        ).to(tl.float32)
        wq_flat = (weight_vals * qscale_vals).to(tl.float16).to(tl.float32)
        if QUERY_TILE == 1:
            wq_1d = wq_flat[None, :]
        else:
            wq_3d = tl.reshape(wq_flat, (1, QUERY_TILE, NUM_HEADS))
            valid_lens = tl.maximum(raw0 + query_offs, 0) >> 2
        for step_idx in range(PAGE_STEP):
            page_idx = page_base + step_idx
            if page_idx < total_pages:
                col_offs = page_idx * PAGE_TILE + lane_offs
                if page_idx * PAGE_TILE < last_valid:
                    phys_page = tl.load(table_ptr + req_table_base + page_idx).to(
                        tl.int64
                    )
                    if CONTIG_INNER:
                        key_bp = tl.make_block_ptr(
                            key_ptr + phys_page * k_page_stride,
                            (128, 128),
                            (128, 1),
                            (0, 0),
                            (128, 128),
                            (1, 0),
                        )
                        key_tile = tl.load(key_bp)
                    else:
                        key_tile = tl.load(
                            key_ptr
                            + phys_page * k_page_stride
                            + lane_offs[:, None] * k_tok_stride
                            + dim_offs[None, :] * k_dim_stride
                        )
                    dot_t = tl.dot(key_tile, query_t, out_dtype=tl.int32)
                    deq_t = (
                        (tl.maximum(dot_t, 0).to(tl.float32) * 0.0009765625)
                        .to(tl.float16)
                        .to(tl.float32)
                    )
                    kscale_vec = tl.load(
                        kscale_ptr
                        + phys_page * ks_page_stride
                        + lane_offs * ks_tok_stride
                    ).to(tl.float32)
                    if QUERY_TILE == 1:
                        reduced = tl.sum(deq_t * wq_1d, 1)
                        out_1d = tl.where(
                            col_offs < last_valid, reduced * kscale_vec, float("-inf")
                        )
                        tl.store(
                            scores_ptr
                            + row_start.to(tl.int64) * score_stride
                            + col_offs,
                            out_1d,
                        )
                    else:
                        reduced_t = tl.sum(
                            tl.reshape(deq_t, (PAGE_TILE, QUERY_TILE, NUM_HEADS))
                            * wq_3d,
                            2,
                        )
                        scaled_scores = tl.trans(reduced_t * kscale_vec[:, None])
                        out_scores = tl.where(
                            col_offs[None, :] < valid_lens[:, None],
                            scaled_scores,
                            float("-inf"),
                        )
                        tl.store(
                            scores_ptr
                            + (row_start + query_offs).to(tl.int64)[:, None]
                            * score_stride
                            + col_offs[None, :],
                            out_scores,
                            mask=query_mask[:, None],
                        )
                else:
                    if QUERY_TILE == 1:
                        tl.store(
                            scores_ptr
                            + row_start.to(tl.int64) * score_stride
                            + col_offs,
                            neg_inf_1d,
                        )
                    else:
                        tl.store(
                            scores_ptr
                            + (row_start + query_offs).to(tl.int64)[:, None]
                            * score_stride
                            + col_offs[None, :],
                            neg_inf_tile,
                            mask=query_mask[:, None],
                        )
    else:
        for step_idx in range(PAGE_STEP):
            page_idx = page_base + step_idx
            if page_idx < total_pages:
                col_offs = page_idx * PAGE_TILE + lane_offs
                if QUERY_TILE == 1:
                    tl.store(
                        scores_ptr + row_start.to(tl.int64) * score_stride + col_offs,
                        neg_inf_1d,
                    )
                else:
                    tl.store(
                        scores_ptr
                        + (row_start + query_offs).to(tl.int64)[:, None] * score_stride
                        + col_offs[None, :],
                        neg_inf_tile,
                        mask=query_mask[:, None],
                    )


@triton.jit(
    do_not_specialize=[
        "num_tokens",
        "w_tok_stride",
        "w_head_stride",
        "qs_tok_stride",
        "qs_head_stride",
        "wq_t_stride",
    ]
)
def _precompute_wq_transposed(
    weights_ptr,
    qscale_ptr,
    wq_t_ptr,
    dev_meta_ptr,
    num_tokens,
    w_tok_stride,
    w_head_stride,
    qs_tok_stride,
    qs_head_stride,
    wq_t_stride,
    NUM_HEADS: tl.constexpr,
    TOKEN_BLOCK: tl.constexpr = 64,
    CHECK_DEV_META: tl.constexpr = False,
):
    """Pre-multiply and transpose ``(weights * query_dequant_scale).half()`` to ``[H, T_pad]``."""
    if CHECK_DEV_META:
        if tl.load(dev_meta_ptr) != 0:
            return
    token_block_id = tl.program_id(0)
    token_offs = token_block_id * TOKEN_BLOCK + tl.arange(0, TOKEN_BLOCK)
    head_offs = tl.arange(0, NUM_HEADS)
    token_mask = token_offs < num_tokens
    tok_i64 = token_offs.to(tl.int64)
    weight_vals = tl.load(
        weights_ptr
        + tok_i64[:, None] * w_tok_stride
        + head_offs[None, :] * w_head_stride,
        mask=token_mask[:, None],
        other=0.0,
    ).to(tl.float32)
    qscale_vals = tl.load(
        qscale_ptr
        + tok_i64[:, None] * qs_tok_stride
        + head_offs[None, :] * qs_head_stride,
        mask=token_mask[:, None],
        other=0.0,
    ).to(tl.float32)
    wq_fp16 = (weight_vals * qscale_vals).to(tl.float16)
    tl.store(
        wq_t_ptr + head_offs.to(tl.int64)[:, None] * wq_t_stride + tok_i64[None, :],
        tl.trans(wq_fp16),
        mask=token_mask[None, :],
    )


@triton.jit(
    do_not_specialize=[
        "num_reqs",
        "score_stride",
        "num_tokens",
        "total_pages",
        "table_stride",
        "wq_t_stride",
    ]
)
def _score_hcu_head_loop(
    query_ptr,
    key_ptr,
    wq_t_ptr,
    kscale_ptr,
    ends_ptr,
    key_lens_ptr,
    table_ptr,
    dev_meta_ptr,
    scores_ptr,
    num_reqs,
    score_stride,
    num_tokens,
    total_pages,
    table_stride,
    wq_t_stride,
    k_page_stride,
    ks_page_stride,
    ks_tok_stride,
    NUM_HEADS: tl.constexpr,
    QUERY_TILE: tl.constexpr,
    PAGE_STEP: tl.constexpr,
    PAGE_TILE: tl.constexpr = 128,
    USE_DEV_META: tl.constexpr = False,
):
    """K-stationary head-loop MatrixCore scoring (2 K-pages x 32 queries, register FP32 accumulation)."""
    page_base = tl.program_id(0) * PAGE_STEP
    query_block_id = tl.program_id(1)
    if USE_DEV_META:
        if tl.load(dev_meta_ptr) != 0:
            return
        max_k_dev = tl.load(dev_meta_ptr + 1)
        if max_k_dev > score_stride:
            return
        total_pages_eff = (max_k_dev + 127) >> 7
    else:
        total_pages_eff = total_pages
    if page_base >= total_pages_eff:
        return
    row_start = query_block_id * QUERY_TILE
    if row_start >= num_tokens:
        return
    req_idx, _ = _row_request(ends_ptr, key_lens_ptr, row_start, num_reqs)
    key_raw = tl.load(key_lens_ptr + req_idx)
    req_end = tl.load(ends_ptr + req_idx)
    num_rows = tl.minimum(QUERY_TILE, num_tokens - row_start)
    last_valid = tl.maximum(key_raw - req_end + row_start + num_rows, 0) >> 2
    lane_offs = tl.arange(0, PAGE_TILE)
    query_offs = tl.arange(0, QUERY_TILE)
    query_mask = query_offs < num_rows
    aligned_score_stride = tl.multiple_of(score_stride, 128)
    valid_lens = tl.maximum(key_raw - req_end + row_start + query_offs + 1, 0) >> 2

    if page_base * PAGE_TILE >= last_valid:
        neg_inf = tl.full((QUERY_TILE, PAGE_TILE), float("-inf"), tl.float32)
        for step_idx in tl.static_range(PAGE_STEP):
            page_idx = page_base + step_idx
            if page_idx < total_pages_eff:
                score_bp = tl.make_block_ptr(
                    scores_ptr,
                    (num_tokens, aligned_score_stride),
                    (aligned_score_stride, 1),
                    (row_start, page_idx * PAGE_TILE),
                    (QUERY_TILE, PAGE_TILE),
                    (1, 0),
                )
                tl.store(score_bp, neg_inf, boundary_check=(0,))
        return

    req_table_base = req_idx.to(tl.int64) * table_stride
    phys_page0 = tl.load(table_ptr + req_table_base + page_base).to(tl.int64)
    key0_bp = tl.make_block_ptr(
        key_ptr + phys_page0 * k_page_stride,
        (PAGE_TILE, 128),
        (128, 1),
        (0, 0),
        (PAGE_TILE, 128),
        (1, 0),
    )
    key0_t = tl.trans(tl.load(key0_bp))
    acc0 = tl.zeros((QUERY_TILE, PAGE_TILE), dtype=tl.float32)

    if PAGE_STEP == 2:
        has_page1 = (page_base + 1 < total_pages_eff) & (
            (page_base + 1) * PAGE_TILE < last_valid
        )
        safe_page1 = tl.where(has_page1, page_base + 1, page_base)
        phys_page1 = tl.load(table_ptr + req_table_base + safe_page1).to(tl.int64)
        key1_bp = tl.make_block_ptr(
            key_ptr + phys_page1 * k_page_stride,
            (PAGE_TILE, 128),
            (128, 1),
            (0, 0),
            (PAGE_TILE, 128),
            (1, 0),
        )
        key1_t = tl.trans(tl.load(key1_bp))
        acc1 = tl.zeros((QUERY_TILE, PAGE_TILE), dtype=tl.float32)

    aligned_wq_stride = tl.multiple_of(wq_t_stride, 16)
    for head_idx in range(NUM_HEADS):
        query_bp = tl.make_block_ptr(
            query_ptr + head_idx * 128,
            (num_tokens, 128),
            (NUM_HEADS * 128, 1),
            (row_start, 0),
            (QUERY_TILE, 128),
            (1, 0),
        )
        query_block = tl.load(query_bp, boundary_check=(0,), padding_option="zero")
        wq_vec = tl.load(
            wq_t_ptr
            + head_idx * aligned_wq_stride.to(tl.int64)
            + row_start
            + query_offs,
            mask=query_mask,
            other=0.0,
        ).to(tl.float32)
        dot0 = tl.dot(query_block, key0_t, out_dtype=tl.int32)
        deq0 = (
            (tl.maximum(dot0, 0).to(tl.float32) * 0.0009765625)
            .to(tl.float16)
            .to(tl.float32)
        )
        acc0 = tl.fma(deq0, wq_vec[:, None], acc0)
        if PAGE_STEP == 2:
            dot1 = tl.dot(query_block, key1_t, out_dtype=tl.int32)
            deq1 = (
                (tl.maximum(dot1, 0).to(tl.float32) * 0.0009765625)
                .to(tl.float16)
                .to(tl.float32)
            )
            acc1 = tl.fma(deq1, wq_vec[:, None], acc1)

    kscale0 = tl.load(
        kscale_ptr + phys_page0 * ks_page_stride + lane_offs * ks_tok_stride
    ).to(tl.float32)
    col_offs0 = page_base * PAGE_TILE + lane_offs
    out_tile0 = tl.where(
        col_offs0[None, :] < valid_lens[:, None],
        acc0 * kscale0[None, :],
        float("-inf"),
    )
    score_bp0 = tl.make_block_ptr(
        scores_ptr,
        (num_tokens, aligned_score_stride),
        (aligned_score_stride, 1),
        (row_start, page_base * PAGE_TILE),
        (QUERY_TILE, PAGE_TILE),
        (1, 0),
    )
    tl.store(score_bp0, out_tile0, boundary_check=(0,))

    if PAGE_STEP == 2:
        page1 = page_base + 1
        if page1 < total_pages_eff:
            col_offs1 = page1 * PAGE_TILE + lane_offs
            if has_page1:
                kscale1 = tl.load(
                    kscale_ptr + phys_page1 * ks_page_stride + lane_offs * ks_tok_stride
                ).to(tl.float32)
                out_tile1 = tl.where(
                    col_offs1[None, :] < valid_lens[:, None],
                    acc1 * kscale1[None, :],
                    float("-inf"),
                )
            else:
                out_tile1 = tl.full((QUERY_TILE, PAGE_TILE), float("-inf"), tl.float32)
            score_bp1 = tl.make_block_ptr(
                scores_ptr,
                (num_tokens, aligned_score_stride),
                (aligned_score_stride, 1),
                (row_start, page1 * PAGE_TILE),
                (QUERY_TILE, PAGE_TILE),
                (1, 0),
            )
            tl.store(score_bp1, out_tile1, boundary_check=(0,))


@triton.jit
def _ord_u16_from_f32(val):
    """Map IEEE FP32 values monotonically to unsigned 16-bit FP16 bucket keys in ``[1023, 65535]``."""
    fp16_val = val.to(tl.float16)
    bits = fp16_val.to(tl.uint16, bitcast=True).to(tl.uint32)
    bits = tl.where((bits & 0x7FFF) == 0, 0, bits)
    return bits ^ tl.where((bits & 0x8000) != 0, 0xFFFF, 0x8000).to(tl.uint32)


@triton.jit(do_not_specialize=["num_reqs", "score_stride", "keep_count"])
def _select_bsearch_fp16(
    scores_ptr,
    ends_ptr,
    key_lens_ptr,
    dev_meta_ptr,
    out_ptr,
    num_reqs,
    score_stride,
    keep_count,
    BLOCK_N: tl.constexpr,
    KEEP_BLOCK: tl.constexpr,
    EXPAND_TOKENS: tl.constexpr,
    USE_DEV_META: tl.constexpr = False,
):
    """Zero-scratch, zero-sort FP16-narrowed binary-search TopK with exact FP32 tie-break.

    Guarantees the exact TopK pool/token multiset (written in ascending column
    order rather than score-descending order) with ``-1`` padding for invalid slots.
    """
    if USE_DEV_META:
        if tl.load(dev_meta_ptr) != 0:
            return
        if tl.load(dev_meta_ptr + 1) > score_stride:
            return
    row_idx = tl.program_id(0)
    req_idx = 0
    req_end = tl.load(ends_ptr)
    while req_idx + 1 < num_reqs and row_idx >= req_end:
        req_idx += 1
        req_end = tl.load(ends_ptr + req_idx)
    raw_len = tl.maximum(tl.load(key_lens_ptr + req_idx) - req_end + row_idx + 1, 0)
    valid_pools = raw_len >> 2
    v_cap = tl.minimum(score_stride, valid_pools)
    aligned_stride = tl.multiple_of(score_stride, 128)
    row_i64 = row_idx.to(tl.int64)
    row_score_base = row_i64 * aligned_stride

    if v_cap <= keep_count:
        if not EXPAND_TOKENS:
            out_offs = tl.arange(0, KEEP_BLOCK)
            tl.store(
                out_ptr + row_i64 * keep_count + out_offs,
                tl.where(out_offs < v_cap, out_offs.to(tl.int32), -1),
                mask=out_offs < keep_count,
            )
        else:
            out_stride = keep_count * 4 + 3
            row_out_base = row_i64 * out_stride
            hist_len = v_cap * 4
            tail_cnt = raw_len & 3
            tok_offs = tl.arange(0, KEEP_BLOCK * 4)
            tail_off = tok_offs - hist_len
            tok_vals = tl.where(
                tok_offs < hist_len,
                tok_offs.to(tl.int32),
                tl.where(
                    (tail_off >= 0) & (tail_off < tail_cnt), hist_len + tail_off, -1
                ),
            )
            tl.store(
                out_ptr + row_out_base + tok_offs,
                tok_vals,
                mask=tok_offs < keep_count * 4,
            )
            tail_cols = keep_count * 4 + tl.arange(0, 4)
            tail_col_off = tail_cols - hist_len
            tail_vals = tl.where(
                (tail_col_off >= 0) & (tail_col_off < tail_cnt),
                hist_len + tail_col_off,
                -1,
            )
            tl.store(
                out_ptr + row_out_base + tail_cols,
                tail_vals,
                mask=tail_cols < out_stride,
            )
        return

    score_bp = tl.make_block_ptr(
        scores_ptr + row_score_base, (v_cap,), (1,), (0,), (BLOCK_N,), (0,)
    )
    score_vals = tl.load(score_bp, boundary_check=(0,), padding_option="zero")
    col_offs = tl.arange(0, BLOCK_N)
    valid_mask = col_offs < v_cap
    # Every valid IEEE FP16 value (including -inf) maps to >= 1023, so 0 strictly marks invalid lanes.
    key_u16 = tl.where(valid_mask, _ord_u16_from_f32(score_vals), 0)
    key_max = tl.max(key_u16, 0)
    key_min = tl.min(tl.where(valid_mask, key_u16, 65535), 0)
    key_diff = key_max ^ key_min
    if key_diff == 0:
        thresh_u16 = key_min
    else:
        bit_step = tl.full((), 32768, dtype=tl.uint32)
        while bit_step > key_diff:
            bit_step = bit_step >> 1
        lower_mask = (bit_step << 1) - 1
        thresh_u16 = key_min & (~lower_mask)
        while bit_step > 0:
            cand_u16 = thresh_u16 | bit_step
            ge_count = tl.sum((key_u16 >= cand_u16).to(tl.int32), 0)
            thresh_u16 = tl.where(ge_count >= keep_count, cand_u16, thresh_u16)
            bit_step = bit_step >> 1

    gt_mask = valid_mask & (key_u16 > thresh_u16)
    eq_mask = valid_mask & (key_u16 == thresh_u16)
    gt_eq_pack = tl.sum(gt_mask.to(tl.int32) + (eq_mask.to(tl.int32) << 16), 0)
    gt_count = gt_eq_pack & 0xFFFF
    eq_count = (gt_eq_pack >> 16) & 0xFFFF
    rem_keep = keep_count - gt_count

    if rem_keep >= eq_count:
        selected = gt_mask | eq_mask
    else:
        ord_u32 = _ord_u32(score_vals)
        if eq_count <= 16:
            selected = gt_mask
            rem_ties = rem_keep
            tie_pool = eq_mask
            while rem_ties > 0:
                max_u32 = tl.max(tl.where(tie_pool, ord_u32, 0), 0)
                at_max = tie_pool & (ord_u32 == max_u32)
                max_cnt = tl.sum(at_max.to(tl.int32), 0)
                if max_cnt <= rem_ties:
                    selected = selected | at_max
                    tie_pool = tie_pool & (~at_max)
                    rem_ties = rem_ties - max_cnt
                else:
                    tie_rank = tl.cumsum(at_max.to(tl.int32), 0)
                    selected = selected | (at_max & (tie_rank <= rem_ties))
                    rem_ties = 0
        else:
            u32_max = tl.max(tl.where(eq_mask, ord_u32, 0), 0)
            u32_min = tl.min(tl.where(eq_mask, ord_u32, 0xFFFFFFFF), 0)
            u32_diff = u32_max ^ u32_min
            if u32_diff == 0:
                thresh_u32 = u32_min
            else:
                step_u32 = tl.full((), 0x80000000, dtype=tl.uint32)
                while step_u32 > u32_diff:
                    step_u32 = step_u32 >> 1
                low_mask_u32 = ((step_u32 - 1) << 1) | 1
                thresh_u32 = u32_min & (~low_mask_u32)
                while step_u32 > 0:
                    cand_u32 = thresh_u32 | step_u32
                    cnt_u32 = tl.sum((eq_mask & (ord_u32 >= cand_u32)).to(tl.int32), 0)
                    thresh_u32 = tl.where(cnt_u32 >= rem_keep, cand_u32, thresh_u32)
                    step_u32 = step_u32 >> 1
            gt_u32 = eq_mask & (ord_u32 > thresh_u32)
            eq_u32 = eq_mask & (ord_u32 == thresh_u32)
            rem_u32 = rem_keep - tl.sum(gt_u32.to(tl.int32), 0)
            rank_u32 = tl.cumsum(eq_u32.to(tl.int32), 0)
            selected = gt_mask | gt_u32 | (eq_u32 & (rank_u32 <= rem_u32))

    out_pos = tl.cumsum(selected.to(tl.int32), 0) - 1
    if not EXPAND_TOKENS:
        tl.store(
            out_ptr + row_i64 * keep_count + out_pos,
            col_offs.to(tl.int32),
            mask=selected,
        )
    else:
        out_stride = keep_count * 4 + 3
        row_out_base = row_i64 * out_stride
        stage_offset = keep_count * 3
        # Stage winning pool IDs into the upper quarter of Out, then expand contiguously.
        tl.store(
            out_ptr + row_out_base + stage_offset + out_pos,
            col_offs.to(tl.int32),
            mask=selected,
        )
        tl.debug_barrier()
        pool_offs = tl.arange(0, KEEP_BLOCK)
        pool_ids = tl.load(
            out_ptr + row_out_base + stage_offset + pool_offs,
            mask=pool_offs < keep_count,
            other=-1,
        )
        tl.debug_barrier()
        expanded_toks = tl.reshape(
            pool_ids[:, None] * 4 + tl.arange(0, 4)[None, :], (KEEP_BLOCK * 4,)
        )
        tok_cols = tl.arange(0, KEEP_BLOCK * 4)
        tl.store(
            out_ptr + row_out_base + tok_cols,
            expanded_toks,
            mask=tok_cols < keep_count * 4,
        )
        tail_cols = keep_count * 4 + tl.arange(0, 4)
        tail_cnt = raw_len & 3
        tail_off = tail_cols - keep_count * 4
        tail_vals = tl.where(
            (tail_off >= 0) & (tail_off < tail_cnt), valid_pools * 4 + tail_off, -1
        )
        tl.store(
            out_ptr + row_out_base + tail_cols,
            tail_vals,
            mask=tail_cols < out_stride,
        )


@triton.jit(do_not_specialize=["num_reqs", "score_stride", "keep_count"])
def _select_hcu(
    scores_ptr,
    ends_ptr,
    key_lens_ptr,
    out_ptr,
    num_reqs,
    score_stride,
    keep_count,
    BLOCK_N: tl.constexpr,
    TAKE: tl.constexpr,
    USE_TLE: tl.constexpr,
    EXPAND_TOKENS: tl.constexpr = False,
):
    """Stable descending selection with bounded power-of-two TLE tile extraction."""
    row_idx = tl.program_id(0)
    req_idx = 0
    req_end = tl.load(ends_ptr)
    while req_idx + 1 < num_reqs and row_idx >= req_end:
        req_idx += 1
        req_end = tl.load(ends_ptr + req_idx)
    raw_len = tl.maximum(tl.load(key_lens_ptr + req_idx) - req_end + row_idx + 1, 0)
    valid_pools = raw_len >> 2
    col_offs = tl.arange(0, BLOCK_N)
    row_i64 = row_idx.to(tl.int64)
    score_vals = tl.load(
        scores_ptr + row_i64 * score_stride + col_offs,
        (col_offs < score_stride) & (col_offs < valid_pools),
        other=float("-inf"),
    )
    ordered_v = _ord_u32(score_vals)
    pack_key = (ordered_v.to(tl.uint64) << 32) | (
        0xFFFFFFFF - col_offs.to(tl.uint32)
    ).to(tl.uint64)
    ordered = tl.sort(pack_key, descending=True)
    if USE_TLE:
        top = tle.extract_tile(ordered, [0], [TAKE])
        pool_ids = (0xFFFFFFFF - (top & 0xFFFFFFFF)).to(tl.int32)
        OUT_WIDTH: tl.constexpr = TAKE
    else:
        pool_ids = (0xFFFFFFFF - (ordered & 0xFFFFFFFF)).to(tl.int32)
        OUT_WIDTH: tl.constexpr = BLOCK_N
    if not EXPAND_TOKENS:
        out_offs = tl.arange(0, OUT_WIDTH)
        tl.store(
            out_ptr + row_i64 * keep_count + out_offs,
            tl.where(out_offs < valid_pools, pool_ids, -1),
            out_offs < keep_count,
        )
    else:
        out_stride = keep_count * 4 + 3
        hist_len = tl.minimum(valid_pools, keep_count) * 4
        tail_cnt = raw_len & 3
        tok4 = tl.reshape(
            pool_ids[:, None] * 4 + tl.arange(0, 4)[None, :], (OUT_WIDTH * 4,)
        )
        tok_offs = tl.arange(0, OUT_WIDTH * 4)
        tail_off = tok_offs - hist_len
        tok_vals = tl.where(
            tok_offs < hist_len,
            tok4,
            tl.where(
                (tail_off >= 0) & (tail_off < tail_cnt),
                valid_pools * 4 + tail_off,
                -1,
            ),
        )
        tl.store(
            out_ptr + row_i64 * out_stride + tok_offs,
            tok_vals,
            tok_offs < keep_count * 4,
        )
        tail_cols = keep_count * 4 + tl.arange(0, 4)
        tail_col_off = tail_cols - hist_len
        tail_vals = tl.where(
            (tail_col_off >= 0) & (tail_col_off < tail_cnt),
            valid_pools * 4 + tail_col_off,
            -1,
        )
        tl.store(
            out_ptr + row_i64 * out_stride + tail_cols,
            tail_vals,
            tail_cols < out_stride,
        )


@triton.jit
def _radix_digit_scan(
    scores_ptr,
    row_idx,
    score_stride,
    v_cap,
    prefix,
    rem_k,
    SCAN: tl.constexpr,
    DIGIT: tl.constexpr,
):
    """Run one 8-bit MSB radix histogram pass over ``scores_ptr[row_idx, :v_cap]``."""
    shift: tl.constexpr = 24 - 8 * DIGIT
    hist = tl.zeros((256,), dtype=tl.int32)
    scan_offs = tl.arange(0, SCAN)
    row_base = row_idx.to(tl.int64) * score_stride
    for base in range(0, v_cap, SCAN):
        col = base + scan_offs
        valid = col < v_cap
        score_vals = tl.load(
            scores_ptr + row_base + col, mask=valid, other=float("-inf")
        )
        ord_v = _ord_u32(score_vals)
        if DIGIT > 0:
            valid = valid & ((ord_v >> (shift + 8)) == prefix)
        bucket_idx = ((ord_v >> shift) & 255).to(tl.int32)
        hist = hist + tl.histogram(bucket_idx, 256, mask=valid)
    cum = tl.cumsum(hist, 0)
    total = tl.sum(hist, 0)
    cutoff = total - rem_k
    bucket = tl.arange(0, 256)
    chosen = tl.min(tl.where(cum > cutoff, bucket, 256), 0)
    gt = tl.sum(tl.where(bucket > chosen, hist, 0), 0)
    eq = tl.sum(tl.where(bucket == chosen, hist, 0), 0)
    return (prefix << 8) | chosen.to(tl.uint32), rem_k - gt, eq


@triton.jit(do_not_specialize=["num_reqs", "active_cols", "score_stride", "keep_count"])
def _select_radix_tle(
    scores_ptr,
    ends_ptr,
    key_lens_ptr,
    scratch_ptr,
    out_ptr,
    num_reqs,
    active_cols,
    score_stride,
    keep_count,
    SCAN: tl.constexpr,
    CAP: tl.constexpr,
    FINISH_BLOCK: tl.constexpr,
    TAKE: tl.constexpr,
    USE_TLE: tl.constexpr = True,
    EXPAND_TOKENS: tl.constexpr = False,
):
    """Single-CTA HCU radix shortlist + ``tl.sort`` (+ optional ``tle.extract_tile``) TopK."""
    row_idx = tl.program_id(0)
    req_idx = 0
    req_end = tl.load(ends_ptr)
    while req_idx + 1 < num_reqs and row_idx >= req_end:
        req_idx += 1
        req_end = tl.load(ends_ptr + req_idx)
    raw_len = tl.maximum(tl.load(key_lens_ptr + req_idx) - req_end + row_idx + 1, 0)
    valid_pools = raw_len >> 2
    v_cap = tl.minimum(active_cols, valid_pools)
    scan_offs = tl.arange(0, SCAN)
    row_i64 = row_idx.to(tl.int64)
    row_score_base = row_i64 * score_stride
    row_scratch_base = row_i64 * CAP
    if v_cap <= keep_count:
        for base in range(0, v_cap, SCAN):
            col = base + scan_offs
            mask = col < v_cap
            score_vals = tl.load(
                scores_ptr + row_score_base + col, mask=mask, other=float("-inf")
            )
            ord_v = _ord_u32(score_vals)
            pack_key = (ord_v.to(tl.uint64) << 32) | (
                0xFFFFFFFF - col.to(tl.uint32)
            ).to(tl.uint64)
            tl.store(scratch_ptr + row_scratch_base + col, pack_key, mask=mask)
        count = v_cap
    else:
        prefix = tl.full((), 0, dtype=tl.uint32)
        rem_k = keep_count
        prefix, rem_k, eq = _radix_digit_scan(
            scores_ptr, row_idx, score_stride, v_cap, prefix, rem_k, SCAN, 0
        )
        prefix, rem_k, eq = _radix_digit_scan(
            scores_ptr, row_idx, score_stride, v_cap, prefix, rem_k, SCAN, 1
        )
        sel_cnt = keep_count + eq - rem_k
        exact = sel_cnt > CAP
        thresh = prefix
        if exact:
            thresh, rem_k, eq = _radix_digit_scan(
                scores_ptr, row_idx, score_stride, v_cap, thresh, rem_k, SCAN, 2
            )
            thresh, rem_k, eq = _radix_digit_scan(
                scores_ptr, row_idx, score_stride, v_cap, thresh, rem_k, SCAN, 3
            )
        prior_gt = tl.full((), 0, dtype=tl.int32)
        prior_eq = tl.full((), 0, dtype=tl.int32)
        ties = tl.where(exact, rem_k, v_cap)
        for base in range(0, v_cap, SCAN):
            col = base + scan_offs
            mask = col < v_cap
            score_vals = tl.load(
                scores_ptr + row_score_base + col, mask=mask, other=float("-inf")
            )
            ord_v = _ord_u32(score_vals)
            cmp_key = tl.where(exact, ord_v, ord_v >> 16)
            gt_m = mask & (cmp_key > thresh)
            eq_m = mask & (cmp_key == thresh)
            eq_rk = tl.cumsum(eq_m.to(tl.int32), 0)
            sel = gt_m | (eq_m & (prior_eq + eq_rk <= ties))
            pos = (
                prior_gt
                + tl.minimum(prior_eq, ties)
                + tl.cumsum(sel.to(tl.int32), 0)
                - 1
            )
            pack_key = (ord_v.to(tl.uint64) << 32) | (
                0xFFFFFFFF - col.to(tl.uint32)
            ).to(tl.uint64)
            tl.store(scratch_ptr + row_scratch_base + pos, pack_key, mask=sel)
            prior_gt = prior_gt + tl.sum(gt_m.to(tl.int32), 0)
            prior_eq = prior_eq + tl.sum(eq_m.to(tl.int32), 0)
        count = tl.where(exact, keep_count, sel_cnt)
    tl.debug_barrier()
    fin_offs = tl.arange(0, FINISH_BLOCK)
    cand = tl.load(
        scratch_ptr + row_scratch_base + fin_offs, mask=fin_offs < count, other=0
    )
    ordered = tl.sort(cand, descending=True)
    if USE_TLE:
        top = tle.extract_tile(ordered, [0], [TAKE])
        pool_ids = (0xFFFFFFFF - (top & 0xFFFFFFFF)).to(tl.int32)
        OUT_WIDTH: tl.constexpr = TAKE
    else:
        pool_ids = (0xFFFFFFFF - (ordered & 0xFFFFFFFF)).to(tl.int32)
        OUT_WIDTH: tl.constexpr = FINISH_BLOCK
    if not EXPAND_TOKENS:
        out_offs = tl.arange(0, OUT_WIDTH)
        tl.store(
            out_ptr + row_i64 * keep_count + out_offs,
            tl.where(out_offs < valid_pools, pool_ids, -1),
            mask=out_offs < keep_count,
        )
    else:
        out_stride = keep_count * 4 + 3
        hist_len = tl.minimum(valid_pools, keep_count) * 4
        tail_cnt = raw_len & 3
        tok4 = tl.reshape(
            pool_ids[:, None] * 4 + tl.arange(0, 4)[None, :], (OUT_WIDTH * 4,)
        )
        tok_offs = tl.arange(0, OUT_WIDTH * 4)
        tail_off = tok_offs - hist_len
        tok_vals = tl.where(
            tok_offs < hist_len,
            tok4,
            tl.where(
                (tail_off >= 0) & (tail_off < tail_cnt),
                valid_pools * 4 + tail_off,
                -1,
            ),
        )
        tl.store(
            out_ptr + row_i64 * out_stride + tok_offs,
            tok_vals,
            mask=tok_offs < keep_count * 4,
        )
        tail_cols = keep_count * 4 + tl.arange(0, 4)
        tail_col_off = tail_cols - hist_len
        tail_vals = tl.where(
            (tail_col_off >= 0) & (tail_col_off < tail_cnt),
            valid_pools * 4 + tail_col_off,
            -1,
        )
        tl.store(
            out_ptr + row_i64 * out_stride + tail_cols,
            tail_vals,
            mask=tail_cols < out_stride,
        )


@triton.jit(do_not_specialize=["num_reqs", "active_cols", "score_stride", "num_chunks"])
def _hcu_chunk_sort_scores(
    scores_ptr,
    ends_ptr,
    key_lens_ptr,
    out_keys_ptr,
    num_reqs,
    active_cols,
    score_stride,
    num_chunks,
    CHUNK_SIZE: tl.constexpr,
    TAKE: tl.constexpr,
    USE_TLE: tl.constexpr,
):
    """Parallel per-(row, chunk) sort extracting top ``TAKE`` packed uint64 keys."""
    row_idx = tl.program_id(0)
    chunk_idx = tl.program_id(1)
    _, valid_pools = _row_request(ends_ptr, key_lens_ptr, row_idx, num_reqs)
    v_cap = tl.minimum(active_cols, valid_pools)
    base = chunk_idx * CHUNK_SIZE
    if base < v_cap:
        chunk_offs = tl.arange(0, CHUNK_SIZE)
        col = base + chunk_offs
        mask = col < v_cap
        row_i64 = row_idx.to(tl.int64)
        score_vals = tl.load(
            scores_ptr + row_i64 * score_stride + col, mask=mask, other=float("-inf")
        )
        ord_v = _ord_u32(score_vals)
        pack_key = tl.where(
            mask,
            (ord_v.to(tl.uint64) << 32)
            | (0xFFFFFFFF - col.to(tl.uint32)).to(tl.uint64),
            0,
        )
        ordered = tl.sort(pack_key, descending=True)
        out_base = (row_i64 * num_chunks + chunk_idx) * TAKE
        if USE_TLE:
            top = tle.extract_tile(ordered, [0], [TAKE])
            tl.store(out_keys_ptr + out_base + tl.arange(0, TAKE), top)
        else:
            tl.store(
                out_keys_ptr + out_base + chunk_offs, ordered, mask=chunk_offs < TAKE
            )


@triton.jit(
    do_not_specialize=[
        "num_reqs",
        "active_cols",
        "in_chunks",
        "out_chunks",
        "span",
        "keep_count",
    ]
)
def _hcu_chunk_reduce_keys(
    in_keys_ptr,
    ends_ptr,
    key_lens_ptr,
    out_keys_ptr,
    out_ids_ptr,
    num_reqs,
    active_cols,
    in_chunks,
    out_chunks,
    span,
    keep_count,
    FANIN: tl.constexpr,
    TAKE: tl.constexpr,
    USE_TLE: tl.constexpr,
    IS_FINAL: tl.constexpr,
    EXPAND_TOKENS: tl.constexpr = False,
):
    """Multi-CTA tree reduction merging ``FANIN`` chunks of ``TAKE`` uint64 keys."""
    row_idx = tl.program_id(0)
    out_c = tl.program_id(1)
    req_idx = 0
    req_end = tl.load(ends_ptr)
    while req_idx + 1 < num_reqs and row_idx >= req_end:
        req_idx += 1
        req_end = tl.load(ends_ptr + req_idx)
    raw_len = tl.maximum(tl.load(key_lens_ptr + req_idx) - req_end + row_idx + 1, 0)
    valid_pools = raw_len >> 2
    v_cap = tl.minimum(active_cols, valid_pools)
    active_in = tl.minimum(in_chunks, (v_cap + span - 1) // span)
    in_base = out_c * FANIN
    CHUNK_SIZE: tl.constexpr = FANIN * TAKE
    row_i64 = row_idx.to(tl.int64)
    if v_cap <= 0:
        if IS_FINAL:
            if not EXPAND_TOKENS:
                out_offs = tl.arange(0, TAKE)
                tl.store(
                    out_ids_ptr + row_i64 * keep_count + out_offs,
                    tl.full((TAKE,), -1, tl.int32),
                    mask=out_offs < keep_count,
                )
            else:
                out_stride = keep_count * 4 + 3
                tail_cnt = raw_len & 3
                tok_offs = tl.arange(0, TAKE * 4)
                tok_vals = tl.where(tok_offs < tail_cnt, tok_offs.to(tl.int32), -1)
                tl.store(
                    out_ids_ptr + row_i64 * out_stride + tok_offs,
                    tok_vals,
                    mask=tok_offs < keep_count * 4,
                )
                tail_cols = keep_count * 4 + tl.arange(0, 4)
                tl.store(
                    out_ids_ptr + row_i64 * out_stride + tail_cols,
                    tl.full((4,), -1, tl.int32),
                    mask=tail_cols < out_stride,
                )
    elif in_base < active_in:
        ways = tl.minimum(FANIN, active_in - in_base)
        chunk_offs = tl.arange(0, CHUNK_SIZE)
        in_ptr = in_keys_ptr + (row_i64 * in_chunks + in_base) * TAKE + chunk_offs
        cand = tl.load(in_ptr, mask=chunk_offs < ways * TAKE, other=0)
        ordered = tl.sort(cand, descending=True)
        if not IS_FINAL:
            out_base = (row_i64 * out_chunks + out_c) * TAKE
            if USE_TLE:
                top = tle.extract_tile(ordered, [0], [TAKE])
                tl.store(out_keys_ptr + out_base + tl.arange(0, TAKE), top)
            else:
                tl.store(
                    out_keys_ptr + out_base + chunk_offs,
                    ordered,
                    mask=chunk_offs < TAKE,
                )
        else:
            if USE_TLE:
                top = tle.extract_tile(ordered, [0], [TAKE])
                pool_ids = (0xFFFFFFFF - (top & 0xFFFFFFFF)).to(tl.int32)
                OUT_WIDTH: tl.constexpr = TAKE
            else:
                pool_ids = (0xFFFFFFFF - (ordered & 0xFFFFFFFF)).to(tl.int32)
                OUT_WIDTH: tl.constexpr = CHUNK_SIZE
            if not EXPAND_TOKENS:
                out_offs = tl.arange(0, OUT_WIDTH)
                tl.store(
                    out_ids_ptr + row_i64 * keep_count + out_offs,
                    tl.where(out_offs < valid_pools, pool_ids, -1),
                    mask=out_offs < keep_count,
                )
            else:
                out_stride = keep_count * 4 + 3
                hist_len = tl.minimum(valid_pools, keep_count) * 4
                tail_cnt = raw_len & 3
                tok4 = tl.reshape(
                    pool_ids[:, None] * 4 + tl.arange(0, 4)[None, :], (OUT_WIDTH * 4,)
                )
                tok_offs = tl.arange(0, OUT_WIDTH * 4)
                tail_off = tok_offs - hist_len
                tok_vals = tl.where(
                    tok_offs < hist_len,
                    tok4,
                    tl.where(
                        (tail_off >= 0) & (tail_off < tail_cnt),
                        valid_pools * 4 + tail_off,
                        -1,
                    ),
                )
                tl.store(
                    out_ids_ptr + row_i64 * out_stride + tok_offs,
                    tok_vals,
                    mask=tok_offs < keep_count * 4,
                )
                tail_cols = keep_count * 4 + tl.arange(0, 4)
                tail_col_off = tail_cols - hist_len
                tail_vals = tl.where(
                    (tail_col_off >= 0) & (tail_col_off < tail_cnt),
                    valid_pools * 4 + tail_col_off,
                    -1,
                )
                tl.store(
                    out_ids_ptr + row_i64 * out_stride + tail_cols,
                    tail_vals,
                    mask=tail_cols < out_stride,
                )


def _hcu_parallel_topk(
    scores,
    ends,
    keys,
    out,
    num_reqs,
    active_cols,
    sparse_count,
    *,
    use_tle: bool,
    expand_tokens: bool,
    score_stride: int | None = None,
):
    """Multi-CTA pure-Triton/TLE chunk-sort tree TopK (replaces torch.argsort on long N)."""
    t = scores.shape[0]
    n_stride = scores.shape[1] if score_stride is None else score_stride
    take = max(16, triton.next_power_of_2(sparse_count))
    chunk = max(2048, 2 * take)
    fanin = chunk // take
    num_chunks = triton.cdiv(active_cols, chunk)
    sort_opts = {
        "num_warps": 8 if chunk >= 4096 else 4,
        "num_stages": 1,
        "enable_fp_fusion": False,
    }
    buf_a = torch.empty(
        (t, num_chunks * take), dtype=torch.uint64, device=scores.device
    )
    buf_b = torch.empty(
        (t, max(1, triton.cdiv(num_chunks, fanin)) * take),
        dtype=torch.uint64,
        device=scores.device,
    )
    _hcu_chunk_sort_scores[(t, num_chunks)](
        scores,
        ends,
        keys,
        buf_a,
        num_reqs,
        active_cols,
        n_stride,
        num_chunks,
        CHUNK_SIZE=chunk,
        TAKE=take,
        USE_TLE=use_tle,
        **sort_opts,
    )
    cur_buf, nxt_buf, cur_c, span = buf_a, buf_b, num_chunks, chunk
    while True:
        out_c = triton.cdiv(cur_c, fanin)
        is_final = out_c == 1
        _hcu_chunk_reduce_keys[(t, out_c)](
            cur_buf,
            ends,
            keys,
            nxt_buf,
            out,
            num_reqs,
            active_cols,
            cur_c,
            out_c,
            span,
            sparse_count,
            FANIN=fanin,
            TAKE=take,
            USE_TLE=use_tle,
            IS_FINAL=is_final,
            EXPAND_TOKENS=expand_tokens,
            **sort_opts,
        )
        if is_final:
            break
        cur_buf, nxt_buf, cur_c, span = nxt_buf, cur_buf, out_c, span * fanin


def quant_lightning_indexer(
    query,
    key,
    weights,
    query_dequant_scale,
    key_dequant_scale,
    actual_seq_lengths_query=None,
    actual_seq_lengths_key=None,
    block_table=None,
    metadata=None,
    query_quant_mode=0,
    key_quant_mode=0,
    layout_query="TND",
    layout_key="PA_BSND",
    sparse_count=512,
    sparse_mode=3,
    pre_tokens=INT64_MAX,
    next_tokens=INT64_MAX,
    cmp_ratio=4,
    return_value=False,
    local_query_lengths=None,
    stride=None,
    scale_stride=None,
    expand_tokens=False,
):
    """Hygon v0/v1/v2 Quant LightningIndexer entry registered in backend._hygon.ops.

    Returns ``(topk_indices, empty_values)`` guaranteeing the exact TopK
    compressed-pool (or expanded-token) multiset per query row with ``-1``
    padding for invalid slots; element ordering within the selected TopK set
    is unspecified across dispatch paths.
    """
    version, actual_seq_lengths_query, _, _ = _validate_quant_lightning_indexer_inputs(
        query,
        key,
        weights,
        query_dequant_scale,
        key_dequant_scale,
        actual_seq_lengths_query=actual_seq_lengths_query,
        actual_seq_lengths_key=actual_seq_lengths_key,
        block_table=block_table,
        metadata=metadata,
        query_quant_mode=query_quant_mode,
        key_quant_mode=key_quant_mode,
        layout_query=layout_query,
        layout_key=layout_key,
        sparse_count=sparse_count,
        sparse_mode=sparse_mode,
        pre_tokens=pre_tokens,
        next_tokens=next_tokens,
        cmp_ratio=cmp_ratio,
        return_value=return_value,
        local_query_lengths=local_query_lengths,
        stride=stride,
        scale_stride=scale_stride,
        expand_tokens=expand_tokens,
    )
    t, heads = query.shape[0], query.shape[1]
    b = actual_seq_lengths_key.numel()
    out_width = sparse_count * 4 + 3 if expand_tokens else sparse_count
    out = torch.empty((t, 1, out_width), dtype=torch.int32, device=query.device)
    empty = torch.empty((0,), dtype=torch.float32, device=query.device)
    opts = {"num_warps": 4, "num_stages": 1, "enable_fp_fusion": False}

    with torch.cuda.device(query.device):
        dev_meta, host_meta = _get_meta_bufs(query.device)
        _validate_and_reduce_meta[(1,)](
            actual_seq_lengths_query,
            actual_seq_lengths_key,
            block_table,
            dev_meta,
            t,
            b,
            block_table.shape[1],
            block_table.stride(0),
            key.shape[0],
            **opts,
        )

        use_tle = version != "v0"
        contig_inner = (
            query.stride() == (heads * 128, 128, 1)
            and key.stride(1) == 128
            and key.stride(3) == 1
            and key.stride(0) % 16 == 0
        )

        # Bounded speculative buffer cap (<= 64 pages = 8192 pools, independent of block_table width)
        # hides the D2H validation round-trip on large prefills without over-allocating on wide tables.
        spec_pages = min(block_table.shape[1], 64)
        n_spec = max(128, spec_pages * 128)
        can_async = (
            t >= 512
            and b == 1
            and contig_inner
            and spec_pages > 0
            and (t * n_spec <= 64 * 1024 * 1024)
        )

        if can_async:
            meta_stream, meta_event = _get_hcu_sync(query.device)
            meta_event.record(torch.cuda.current_stream(query.device))
            scores = torch.empty((t, n_spec), device=query.device, dtype=torch.float32)
            wq_t_stride = triton.cdiv(t, 16) * 16
            wq_t = torch.empty(
                (heads, wq_t_stride), dtype=torch.float16, device=query.device
            )
            _precompute_wq_transposed[(triton.cdiv(t, 64),)](
                weights,
                query_dequant_scale,
                wq_t,
                dev_meta,
                t,
                *weights.stride(),
                *query_dequant_scale.stride(),
                wq_t_stride,
                NUM_HEADS=heads,
                CHECK_DEV_META=True,
                num_warps=4,
                num_stages=1,
            )
            page_step = 2 if spec_pages >= 2 else 1
            query_tile = 32
            _score_hcu_head_loop[
                (triton.cdiv(spec_pages, page_step), triton.cdiv(t, query_tile))
            ](
                query,
                key,
                wq_t,
                key_dequant_scale,
                actual_seq_lengths_query,
                actual_seq_lengths_key,
                block_table,
                dev_meta,
                scores,
                b,
                n_spec,
                t,
                spec_pages,
                block_table.stride(0),
                wq_t_stride,
                key.stride(0),
                key_dequant_scale.stride(0),
                key_dequant_scale.stride(1),
                NUM_HEADS=heads,
                QUERY_TILE=query_tile,
                PAGE_STEP=page_step,
                USE_DEV_META=True,
                num_warps=4,
                num_stages=1,
                matrix_instr_nonkdim=16,
                enable_fp_fusion=True,
            )
            keep_blk = max(16, triton.next_power_of_2(sparse_count))
            block_n_async = max(128, triton.next_power_of_2(n_spec))
            _select_bsearch_fp16[(t,)](
                scores,
                actual_seq_lengths_query,
                actual_seq_lengths_key,
                dev_meta,
                out,
                b,
                n_spec,
                sparse_count,
                BLOCK_N=block_n_async,
                KEEP_BLOCK=keep_blk,
                EXPAND_TOKENS=expand_tokens,
                USE_DEV_META=True,
                num_warps=4,
                num_stages=1,
                enable_fp_fusion=False,
            )
            with torch.cuda.stream(meta_stream):
                meta_stream.wait_event(meta_event)
                host_meta.copy_(dev_meta, non_blocking=True)
            meta_stream.synchronize()
            meta_vals = host_meta.tolist()
            _raise_if_meta_invalid(meta_vals[0])
            max_k = meta_vals[1]
            if max_k <= n_spec:
                return out, empty

            # True long context (max_k > n_spec): speculative kernels exited early;
            # free the compact buffer before allocating exact n = cdiv(max_k, 128) * 128.
            del scores
            n = max(128, triton.cdiv(max_k, 128) * 128)
            total_pages = n // 128
            scores = torch.empty((t, n), device=query.device, dtype=torch.float32)
            page_step = 2 if total_pages >= 2 else 1
            _score_hcu_head_loop[
                (triton.cdiv(total_pages, page_step), triton.cdiv(t, query_tile))
            ](
                query,
                key,
                wq_t,
                key_dequant_scale,
                actual_seq_lengths_query,
                actual_seq_lengths_key,
                block_table,
                dev_meta,
                scores,
                b,
                n,
                t,
                total_pages,
                block_table.stride(0),
                wq_t_stride,
                key.stride(0),
                key_dequant_scale.stride(0),
                key_dequant_scale.stride(1),
                NUM_HEADS=heads,
                QUERY_TILE=query_tile,
                PAGE_STEP=page_step,
                USE_DEV_META=False,
                num_warps=4,
                num_stages=1,
                matrix_instr_nonkdim=16,
                enable_fp_fusion=True,
            )
            if use_tle:
                _init_hcu_tle()
            take = max(16, triton.next_power_of_2(sparse_count))
            cap = take + 64 if take <= 512 else (take + 128 if take == 1024 else take)
            finish_block = triton.next_power_of_2(cap)
            radix_opts = {
                "num_warps": 8 if finish_block >= 2048 else 4,
                "num_stages": 1,
                "enable_fp_fusion": False,
            }
            scratch = torch.empty((t, cap), dtype=torch.uint64, device=query.device)
            _select_radix_tle[(t,)](
                scores,
                actual_seq_lengths_query,
                actual_seq_lengths_key,
                scratch,
                out,
                b,
                n,
                n,
                sparse_count,
                SCAN=2048,
                CAP=cap,
                FINISH_BLOCK=finish_block,
                TAKE=take,
                USE_TLE=use_tle,
                EXPAND_TOKENS=expand_tokens,
                **radix_opts,
            )
            return out, empty

        host_meta.copy_(dev_meta)
        meta_vals = host_meta.tolist()
        _raise_if_meta_invalid(meta_vals[0])
        max_k = meta_vals[1]
        groups4 = meta_vals[3]
        groups2 = meta_vals[4]
        use_meta_flags = meta_vals[12]
        use_meta4 = bool((use_meta_flags >> 1) & 1)
        use_meta2 = bool(use_meta_flags & 1)

        if t == 0:
            return out, empty
        if max_k == 0 and not expand_tokens:
            out.fill_(-1)
            return out, empty

        n = max(128, triton.cdiv(max_k, 128) * 128)
        total_pages = n // 128
        scores = torch.empty((t, n), device=query.device, dtype=torch.float32)

        if t >= 512 and b == 1 and contig_inner:
            wq_t_stride = triton.cdiv(t, 16) * 16
            wq_t = torch.empty(
                (heads, wq_t_stride), dtype=torch.float16, device=query.device
            )
            _precompute_wq_transposed[(triton.cdiv(t, 64),)](
                weights,
                query_dequant_scale,
                wq_t,
                dev_meta,
                t,
                *weights.stride(),
                *query_dequant_scale.stride(),
                wq_t_stride,
                NUM_HEADS=heads,
                CHECK_DEV_META=False,
                num_warps=4,
                num_stages=1,
            )
            page_step = 2 if total_pages >= 2 else 1
            query_tile = 32
            _score_hcu_head_loop[
                (triton.cdiv(total_pages, page_step), triton.cdiv(t, query_tile))
            ](
                query,
                key,
                wq_t,
                key_dequant_scale,
                actual_seq_lengths_query,
                actual_seq_lengths_key,
                block_table,
                dev_meta,
                scores,
                b,
                n,
                t,
                total_pages,
                block_table.stride(0),
                wq_t_stride,
                key.stride(0),
                key_dequant_scale.stride(0),
                key_dequant_scale.stride(1),
                NUM_HEADS=heads,
                QUERY_TILE=query_tile,
                PAGE_STEP=page_step,
                USE_DEV_META=False,
                num_warps=4,
                num_stages=1,
                matrix_instr_nonkdim=16,
                enable_fp_fusion=True,
            )
        else:
            q_tile = 1 if t == 1 else (4 if heads == 32 else 2)
            use_m = False if q_tile == 1 else (use_meta4 if q_tile == 4 else use_meta2)
            hcu_groups = (
                1
                if q_tile == 1
                else (
                    (groups4 if q_tile == 4 else groups2)
                    if use_m
                    else triton.cdiv(t, q_tile)
                )
            )
            total_tasks = hcu_groups * total_pages
            if total_tasks >= 2048 and total_pages >= 8:
                p_step = 8
            elif total_tasks >= 512 and total_pages >= 4:
                p_step = 4
            else:
                p_step = 1
            hcu_opts = {
                "num_warps": 4,
                "num_stages": 2 if p_step >= 4 else 1,
                "enable_fp_fusion": False,
            }
            _score_hcu_tiled[(hcu_groups, triton.cdiv(total_pages, p_step))](
                query,
                key,
                weights,
                query_dequant_scale,
                key_dequant_scale,
                actual_seq_lengths_query,
                actual_seq_lengths_key,
                block_table,
                scores,
                b,
                n,
                t,
                total_pages,
                block_table.stride(0),
                *query.stride(),
                key.stride(0),
                key.stride(1),
                key.stride(3),
                *weights.stride(),
                *query_dequant_scale.stride(),
                key_dequant_scale.stride(0),
                key_dequant_scale.stride(1),
                NUM_HEADS=heads,
                QUERY_TILE=q_tile,
                PAGE_STEP=p_step,
                USE_META=use_m,
                CONTIG_INNER=contig_inner,
                **hcu_opts,
            )

        block = triton.next_power_of_2(max(sparse_count, n))
        if 2048 <= block <= 8192:
            keep_blk = max(16, triton.next_power_of_2(sparse_count))
            _select_bsearch_fp16[(t,)](
                scores,
                actual_seq_lengths_query,
                actual_seq_lengths_key,
                dev_meta,
                out,
                b,
                n,
                sparse_count,
                BLOCK_N=block,
                KEEP_BLOCK=keep_blk,
                EXPAND_TOKENS=expand_tokens,
                USE_DEV_META=False,
                num_warps=4 if t >= 64 else 8,
                num_stages=1,
                enable_fp_fusion=False,
            )
        elif block >= 2048 and t >= 4:
            if use_tle:
                _init_hcu_tle()
            take = max(16, triton.next_power_of_2(sparse_count))
            cap = take + 64 if take <= 512 else (take + 128 if take == 1024 else take)
            finish_block = triton.next_power_of_2(cap)
            scan = 2048 if n > 8192 else 1024
            radix_opts = {
                "num_warps": 8 if finish_block >= 2048 else 4,
                "num_stages": 1,
                "enable_fp_fusion": False,
            }
            scratch = torch.empty((t, cap), dtype=torch.uint64, device=query.device)
            _select_radix_tle[(t,)](
                scores,
                actual_seq_lengths_query,
                actual_seq_lengths_key,
                scratch,
                out,
                b,
                n,
                n,
                sparse_count,
                SCAN=scan,
                CAP=cap,
                FINISH_BLOCK=finish_block,
                TAKE=take,
                USE_TLE=use_tle,
                EXPAND_TOKENS=expand_tokens,
                **radix_opts,
            )
        elif block > 4096:
            if use_tle:
                _init_hcu_tle()
            _hcu_parallel_topk(
                scores,
                actual_seq_lengths_query,
                actual_seq_lengths_key,
                out,
                b,
                n,
                sparse_count,
                use_tle=use_tle,
                expand_tokens=expand_tokens,
                score_stride=n,
            )
        else:
            if use_tle:
                _init_hcu_tle()
            _select_hcu[(t,)](
                scores,
                actual_seq_lengths_query,
                actual_seq_lengths_key,
                out,
                b,
                n,
                sparse_count,
                BLOCK_N=block,
                TAKE=triton.next_power_of_2(sparse_count),
                USE_TLE=use_tle,
                EXPAND_TOKENS=expand_tokens,
                **opts,
            )
        return out, empty
