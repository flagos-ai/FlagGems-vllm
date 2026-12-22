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

"""Ascend v0/v1/v2 optimized Quant LightningIndexer (EVENT_ID4..7 Dual-Cube + Tree TLE TopK)."""

from __future__ import annotations

import hashlib
import importlib
import logging
import os
import shutil
import subprocess
import tempfile
from functools import lru_cache
from itertools import product
from pathlib import Path
from threading import Lock

import torch
import triton
import triton.language as tl
from triton.runtime.cache import get_cache_manager

INT64_MAX = (1 << 63) - 1
_META_NUM_ELEMS = 13
_META_CACHE: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}


def _get_meta_bufs(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Return cached ``(dev_meta, host_meta)`` int32 buffers for device-side validation."""
    dev_idx = device.index or 0
    entry = _META_CACHE.get(dev_idx)
    if entry is None or entry[0].device != device:
        dev_buf = torch.empty((_META_NUM_ELEMS,), dtype=torch.int32, device=device)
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


def _launch_plain_tasks(kernel, axes, args, options):
    """Launch a 1D/2D kernel in grid chunks staying within 65535 total blocks."""
    remaining = 65535
    sizes = []
    for extent in reversed(axes):
        size = min(extent, remaining)
        sizes.append(size)
        remaining //= size
    sizes.reverse()
    ranges = [range(0, extent, size) for extent, size in zip(axes, sizes)]
    for starts in product(*ranges):
        grid = tuple(
            min(size, extent - start)
            for start, size, extent in zip(starts, sizes, axes)
        )
        kernel[grid](*args, *starts, **options)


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
    COLLECT_ASCEND_META: tl.constexpr = False,
):
    """Validate TND endpoints and block-table page IDs and reduce launch metadata on device."""
    lane_offs = tl.arange(0, BLOCK_SIZE)
    bad_end = tl.full((), 0, dtype=tl.int32)
    max_k = tl.full((), 0, dtype=tl.int32)
    needed_pages = tl.full((), 0, dtype=tl.int32)
    active_reqs = tl.full((), 0, dtype=tl.int32)
    max_local_q = tl.full((), 0, dtype=tl.int32)
    bad_mod8 = tl.full((), 0, dtype=tl.int32)
    bad_mod4 = tl.full((), 0, dtype=tl.int32)
    bad_mod2 = tl.full((), 0, dtype=tl.int32)
    groups8 = tl.full((), 0, dtype=tl.int32)
    groups4 = tl.full((), 0, dtype=tl.int32)
    groups2 = tl.full((), 0, dtype=tl.int32)
    min_pool_pages = tl.full((), 2147483647, dtype=tl.int32)
    max_pool_pages = tl.full((), 0, dtype=tl.int32)
    work_pages8 = tl.full((), 0, dtype=tl.int32)
    work_pages4 = tl.full((), 0, dtype=tl.int32)
    work_pages2 = tl.full((), 0, dtype=tl.int32)
    work_pages1 = tl.full((), 0, dtype=tl.int32)
    active_vec_chunks = tl.full((), 0, dtype=tl.int32)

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
        if COLLECT_ASCEND_META:
            pool_pages = (pool_k + 127) >> 7
            max_local_q = tl.maximum(
                max_local_q, tl.max(tl.where(act, local_len, 0), 0)
            )
            bad_mod8 = bad_mod8 | tl.max(
                tl.where(act & ((local_len & 7) != 0), 1, 0), 0
            )
            req_groups8 = (local_len + 7) >> 3
            groups8 = groups8 + tl.sum(tl.where(act, req_groups8, 0), 0)
            min_pool_pages = tl.minimum(
                min_pool_pages, tl.min(tl.where(act, pool_pages, 2147483647), 0)
            )
            max_pool_pages = tl.maximum(
                max_pool_pages, tl.max(tl.where(act, pool_pages, 0), 0)
            )
            work_pages8 = work_pages8 + tl.sum(
                tl.where(act, pool_pages * req_groups8, 0), 0
            )
            work_pages4 = work_pages4 + tl.sum(
                tl.where(act, pool_pages * req_groups4, 0), 0
            )
            work_pages2 = work_pages2 + tl.sum(
                tl.where(act, pool_pages * req_groups2, 0), 0
            )
            work_pages1 = work_pages1 + tl.sum(
                tl.where(act, pool_pages * local_len, 0), 0
            )
            vec_chunks = (pool_k + 2047) >> 11
            active_vec_chunks = active_vec_chunks + tl.sum(
                tl.where(act & (pool_k > 0), vec_chunks * local_len, 0), 0
            )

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

    use_meta8 = tl.where((active_reqs <= 1) | (bad_mod8 == 0), 0, 1).to(tl.int32)
    use_meta4 = tl.where((active_reqs <= 1) | (bad_mod4 == 0), 0, 1).to(tl.int32)
    use_meta2 = tl.where((active_reqs <= 1) | (bad_mod2 == 0), 0, 1).to(tl.int32)
    uniform_pages = tl.where(
        (active_reqs == 0) | (min_pool_pages == max_pool_pages), 1, 0
    ).to(tl.int32)
    use_meta_flags = (use_meta8 << 2) | (use_meta4 << 1) | use_meta2

    tl.store(out_meta_ptr + 0, status)
    tl.store(out_meta_ptr + 1, max_k)
    tl.store(out_meta_ptr + 3, groups4)
    tl.store(out_meta_ptr + 4, groups2)
    tl.store(out_meta_ptr + 12, use_meta_flags)
    if COLLECT_ASCEND_META:
        tl.store(out_meta_ptr + 2, groups8)
        tl.store(out_meta_ptr + 5, max_local_q)
        tl.store(out_meta_ptr + 6, uniform_pages)
        tl.store(out_meta_ptr + 7, work_pages8)
        tl.store(out_meta_ptr + 8, work_pages4)
        tl.store(out_meta_ptr + 9, work_pages2)
        tl.store(out_meta_ptr + 10, work_pages1)
        tl.store(out_meta_ptr + 11, active_vec_chunks)


@triton.jit
def _advance_row_cursor(ends_ptr, row_idx, num_reqs, cur_req, cur_req_end):
    """Advance a monotonic request cursor so ``row_idx < cur_req_end`` (or at last request)."""
    while cur_req + 1 < num_reqs and row_idx >= cur_req_end:
        cur_req += 1
        cur_req_end = tl.load(ends_ptr + cur_req)
    return cur_req, cur_req_end


@triton.jit
def _advance_group_cursor(
    ends_ptr,
    target_group,
    num_reqs,
    cur_req,
    cur_g_acc,
    cur_prev_end,
    cur_req_end,
    cur_req_groups,
    GROUP_ROWS: tl.constexpr,
):
    """Advance a monotonic request cursor to the request covering ``target_group``."""
    while cur_req + 1 < num_reqs and target_group >= cur_g_acc + cur_req_groups:
        cur_g_acc += cur_req_groups
        cur_prev_end = cur_req_end
        cur_req += 1
        cur_req_end = tl.load(ends_ptr + cur_req)
        req_len = cur_req_end - cur_prev_end
        cur_req_groups = (req_len + GROUP_ROWS - 1) // GROUP_ROWS
    local_g = target_group - cur_g_acc
    row_start = cur_prev_end + local_g * GROUP_ROWS
    num_rows = tl.minimum(GROUP_ROWS, cur_req_end - row_start)
    return (
        row_start,
        num_rows,
        cur_req,
        cur_g_acc,
        cur_prev_end,
        cur_req_end,
        cur_req_groups,
    )


@triton.jit
def _ord_i32(val):
    """Map IEEE FP32 values monotonically into signed int32 (canonicalizing -0.0 to +0.0)."""
    bits = val.to(tl.int32, bitcast=True)
    bits = tl.where((bits & 0x7FFFFFFF) == 0, 0, bits)
    return tl.where(bits < 0, bits ^ 0x7FFFFFFF, bits)


@triton.jit(do_not_specialize=["num_reqs", "score_stride", "keep_count", "row_base"])
def _select_topk_radix_pure(
    scores_ptr,
    ends_ptr,
    key_lens_ptr,
    out_ptr,
    num_reqs,
    score_stride,
    keep_count,
    CHUNK_SIZE: tl.constexpr,
    EXPAND_TOKENS: tl.constexpr,
    row_base,
):
    """Pure-Triton exact TopK multiset selection via 32-step order-preserving binary search."""
    row_idx = tl.program_id(0) + row_base
    req_idx = 0
    req_end = tl.load(ends_ptr)
    while req_idx + 1 < num_reqs and row_idx >= req_end:
        req_idx += 1
        req_end = tl.load(ends_ptr + req_idx)
    raw_len = tl.maximum(tl.load(key_lens_ptr + req_idx) - req_end + row_idx + 1, 0)
    valid_pools = raw_len >> 2
    v_cap = tl.minimum(score_stride, valid_pools)
    row_in = row_idx.to(tl.int64) * score_stride
    out_stride = keep_count * 4 + 3 if EXPAND_TOKENS else keep_count
    row_out = row_idx.to(tl.int64) * out_stride
    lane_offs = tl.arange(0, CHUNK_SIZE)

    if v_cap <= keep_count:
        if not EXPAND_TOKENS:
            for base in range(0, keep_count, CHUNK_SIZE):
                pos = base + lane_offs
                tl.store(
                    out_ptr + row_out + pos,
                    tl.where(pos < v_cap, pos, -1),
                    mask=pos < keep_count,
                )
        else:
            hist_len = v_cap * 4
            tail_cnt = raw_len & 3
            for base in range(0, out_stride, CHUNK_SIZE):
                col = base + lane_offs
                in_hist = col < hist_len
                tail_off = col - hist_len
                in_tail = (tail_off >= 0) & (tail_off < tail_cnt)
                val = tl.where(
                    in_hist,
                    col,
                    tl.where(in_tail, valid_pools * 4 + tail_off, -1),
                )
                tl.store(out_ptr + row_out + col, val, mask=col < out_stride)
        return

    lo_bound = tl.full((), -2147483648, tl.int64)
    hi_bound = tl.full((), 2147483647, tl.int64)
    for _ in range(32):
        mid = (lo_bound + hi_bound + 1) >> 1
        mid32 = mid.to(tl.int32)
        cnt = tl.full((), 0, tl.int32)
        for base in range(0, v_cap, CHUNK_SIZE):
            col = base + lane_offs
            active = col < v_cap
            score_vals = tl.load(
                scores_ptr + row_in + col, mask=active, other=float("-inf")
            )
            ord_key = _ord_i32(score_vals)
            cnt += tl.sum((active & (ord_key >= mid32)).to(tl.int32), 0)
        if cnt >= keep_count:
            lo_bound = mid
        else:
            hi_bound = mid - 1

    thresh = lo_bound.to(tl.int32)
    gt_total = tl.full((), 0, tl.int32)
    for base in range(0, v_cap, CHUNK_SIZE):
        col = base + lane_offs
        active = col < v_cap
        score_vals = tl.load(
            scores_ptr + row_in + col, mask=active, other=float("-inf")
        )
        ord_key = _ord_i32(score_vals)
        gt_total += tl.sum((active & (ord_key > thresh)).to(tl.int32), 0)

    eq_need = keep_count - gt_total
    gt_seen = tl.full((), 0, tl.int32)
    eq_seen = tl.full((), 0, tl.int32)
    for base in range(0, v_cap, CHUNK_SIZE):
        col = base + lane_offs
        active = col < v_cap
        score_vals = tl.load(
            scores_ptr + row_in + col, mask=active, other=float("-inf")
        )
        ord_key = _ord_i32(score_vals)
        is_gt = active & (ord_key > thresh)
        is_eq = active & (ord_key == thresh)
        gt_i = is_gt.to(tl.int32)
        eq_i = is_eq.to(tl.int32)
        gt_pos = gt_seen + tl.cumsum(gt_i, 0) - 1
        eq_pos = eq_seen + tl.cumsum(eq_i, 0) - 1
        take_eq = is_eq & (eq_pos < eq_need)
        emit = is_gt | take_eq
        out_pos = tl.where(is_gt, gt_pos, gt_total + eq_pos)
        if not EXPAND_TOKENS:
            tl.store(out_ptr + row_out + out_pos, col, mask=emit)
        else:
            out_tok = row_out + out_pos * 4
            col_tok = col * 4
            tl.store(out_ptr + out_tok + 0, col_tok + 0, mask=emit)
            tl.store(out_ptr + out_tok + 1, col_tok + 1, mask=emit)
            tl.store(out_ptr + out_tok + 2, col_tok + 2, mask=emit)
            tl.store(out_ptr + out_tok + 3, col_tok + 3, mask=emit)
        gt_seen += tl.sum(gt_i, 0)
        eq_seen += tl.sum(eq_i, 0)

    if EXPAND_TOKENS:
        hist_len = keep_count * 4
        tail_cnt = raw_len & 3
        tl.store(
            out_ptr + row_out + hist_len + 0,
            tl.where(0 < tail_cnt, valid_pools * 4 + 0, -1),
        )
        tl.store(
            out_ptr + row_out + hist_len + 1,
            tl.where(1 < tail_cnt, valid_pools * 4 + 1, -1),
        )
        tl.store(
            out_ptr + row_out + hist_len + 2,
            tl.where(2 < tail_cnt, valid_pools * 4 + 2, -1),
        )


def select_topk_sorted(
    scores,
    ends,
    keys,
    out,
    num_reqs,
    sparse_count,
    *,
    expand_tokens: bool = False,
):
    """Pure-Triton exact TopK multiset selection via 32-step radix binary search."""
    rows, width = scores.shape
    _launch_plain_tasks(
        _select_topk_radix_pure,
        (rows,),
        (scores, ends, keys, out, num_reqs, width, sparse_count, 2048, expand_tokens),
        {},
    )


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
    validate_host_meta=True,
    return_key_lens=False,
):
    """Validate Quant LightningIndexer ABI and optionally perform host metadata checks."""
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
        dev.type != "npu"
        or key.device != dev
        or weights.device != dev
        or query_dequant_scale.device != dev
        or key_dequant_scale.device != dev
        or actual_seq_lengths_query.device != dev
        or actual_seq_lengths_key.device != dev
        or block_table.device != dev
        or metadata.device != dev
    ):
        raise ValueError("all tensors must use the same NPU device")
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

    if not validate_host_meta:
        return version, actual_seq_lengths_query, None, None

    ends = actual_seq_lengths_query.cpu().tolist()
    keys = actual_seq_lengths_key.cpu().tolist()
    if (
        any(end_val < 0 for end_val in ends)
        or any(prev_end > cur_end for prev_end, cur_end in zip(ends, ends[1:]))
        or ends[-1] != num_tokens
    ):
        raise ValueError(
            "TND endpoints must be rank-local physical cumulative endpoints ending at T"
        )
    local_lens = [end - start for end, start in zip(ends, [0] + ends[:-1])]
    max_k = max(
        (
            max(raw_k, 0) // 4
            for raw_k, local_len in zip(keys, local_lens)
            if local_len > 0
        ),
        default=0,
    )
    pages_per_request = [triton.cdiv(max(raw_k, 0), 512) for raw_k in keys]
    needed = max(pages_per_request, default=0)
    if block_table.shape[1] < needed:
        raise ValueError("insufficient block table width for raw key lengths")
    if needed:
        used_rows = block_table[:, :needed].cpu().tolist()
        num_kv_pages = key.shape[0]
        for row_pages, page_count in zip(used_rows, pages_per_request):
            if page_count:
                active_pages = row_pages[:page_count]
                if min(active_pages) < 0 or max(active_pages) >= num_kv_pages:
                    raise ValueError(
                        "block table contains an out-of-range physical page"
                    )
    if return_key_lens:
        return version, actual_seq_lengths_query, max_k, (local_lens, keys)
    return version, actual_seq_lengths_query, max_k, local_lens


logger = logging.getLogger(__name__)
tle = None
al = None
ascend_sort = None
_CUBE_OP_REGISTERED = False
_CUBE_OP_LOCK = Lock()
_DUAL_CUBE_WARNED = False
_MARKER_CACHE: dict[int, torch.Tensor] = {}

# Full 64KB x 2 Double-Buffered L0C Dual-Cube supporting heads in {32, 64} on Ascend 910B:
#   - heads == 64: up to 4 queries/group (2 per half, M_h in {64, 128}, w_half_elems = 256)
#   - heads == 32: up to 8 queries/group (4 per half, M_h in {32, 64, 96, 128}, w_half_elems = 512)
# Uses the full 128KB L0C as two 64KB ping-pong buffers (L0C_0 at 0x00000, L0C_1 at 0x10000)
# shared between MM1 (INT8->INT32 QK) and MM2 (FP16->FP32 WS) so PIPE_M and PIPE_FIX overlap
# across halves and across pages. Uses EVENT_ID4..7 exclusively (disjoint from BiShengIR 0..3).
_QUANT_QK_SCORE_GROUP_SOURCE = r"""
#include <stdint.h>

template <typename T> struct MemRef1D {
  T *allocated;
  T *aligned;
  int64_t offset;
  int64_t sizes[1];
  int64_t strides[1];
};

namespace {

constexpr uint64_t DEQ_SCALE_2_NEG10 = 0x3a800000ULL;

constexpr uint64_t L1_Q_OFF    = 0x00000ULL;
constexpr uint64_t L1_W_OFF    = 0x08000ULL;
constexpr uint64_t L1_K0_OFF   = 0x0A000ULL;
constexpr uint64_t L1_K1_OFF   = 0x0E000ULL;
constexpr uint64_t L1_DEQ0_OFF = 0x12000ULL;
constexpr uint64_t L1_DEQ1_OFF = 0x1A000ULL;

constexpr uint64_t L0A_Q0_OFF  = 0x00000ULL;
constexpr uint64_t L0A_Q1_OFF  = 0x04000ULL;
constexpr uint64_t L0A_W0_OFF  = 0x08000ULL;
constexpr uint64_t L0A_W1_OFF  = 0x09000ULL;

constexpr uint64_t L0B_K_OFF   = 0x00000ULL;
constexpr uint64_t L0B_D_OFF   = 0x04000ULL;

constexpr uint64_t L0C_0_OFF   = 0x00000ULL;
constexpr uint64_t L0C_1_OFF   = 0x10000ULL;

__aicore__ __attribute__((always_inline)) void
quant_qk_score_group_impl(
    __gm__ int8_t *q_gm,
    __gm__ int8_t *k_gm,
    __gm__ half *w_pair_gm,
    __gm__ int32_t *table_gm,
    __gm__ float *out_gm,
    int64_t row_start,
    int64_t num_rows,
    int64_t batch_idx,
    int64_t w_pair_base,
    int64_t table_stride,
    int64_t k_page_stride,
    int64_t out_row_stride,
    int64_t page_start,
    int64_t page_end,
    int64_t heads) {
  if (num_rows <= 0 || page_start >= page_end) {
    return;
  }

  const int64_t rows_per_half = (heads == 32) ? 4 : 2;
  const int64_t q_row_stride = heads * 128;
  const int64_t w_half_elems = rows_per_half * 128;
  const int64_t num_halves = (num_rows > rows_per_half) ? 2 : 1;
  const uint16_t rows_h[2] = {
      static_cast<uint16_t>(num_rows >= rows_per_half ? rows_per_half : num_rows),
      static_cast<uint16_t>(num_rows > rows_per_half ? (num_rows - rows_per_half) : 0),
  };
  const uint16_t M_h[2] = {
      static_cast<uint16_t>(rows_h[0] * heads),
      static_cast<uint16_t>(rows_h[1] * heads),
  };
  const uint16_t M1_h[2] = {
      static_cast<uint16_t>(M_h[0] >> 4),
      static_cast<uint16_t>(M_h[1] >> 4),
  };

  __cbuf__ int8_t *l1_q[2] = {
      reinterpret_cast<__cbuf__ int8_t *>(L1_Q_OFF),
      reinterpret_cast<__cbuf__ int8_t *>(L1_Q_OFF + 16384ULL),
  };
  __cbuf__ half *l1_w[2] = {
      reinterpret_cast<__cbuf__ half *>(L1_W_OFF),
      reinterpret_cast<__cbuf__ half *>(L1_W_OFF + 4096ULL),
  };
  __cbuf__ int8_t *l1_k[2] = {
      reinterpret_cast<__cbuf__ int8_t *>(L1_K0_OFF),
      reinterpret_cast<__cbuf__ int8_t *>(L1_K1_OFF),
  };
  __cbuf__ half *l1_deq[2] = {
      reinterpret_cast<__cbuf__ half *>(L1_DEQ0_OFF),
      reinterpret_cast<__cbuf__ half *>(L1_DEQ1_OFF),
  };

  __ca__ int8_t *l0a_q[2] = {
      reinterpret_cast<__ca__ int8_t *>(L0A_Q0_OFF),
      reinterpret_cast<__ca__ int8_t *>(L0A_Q1_OFF),
  };
  __ca__ half *l0a_w[2] = {
      reinterpret_cast<__ca__ half *>(L0A_W0_OFF),
      reinterpret_cast<__ca__ half *>(L0A_W1_OFF),
  };

  __cb__ int8_t *l0b_k = reinterpret_cast<__cb__ int8_t *>(L0B_K_OFF);
  __cb__ half   *l0b_d = reinterpret_cast<__cb__ half *>(L0B_D_OFF);

  __cc__ int32_t *l0c_i32[2] = {
      reinterpret_cast<__cc__ int32_t *>(L0C_0_OFF),
      reinterpret_cast<__cc__ int32_t *>(L0C_1_OFF),
  };
  __cc__ float   *l0c_f32[2] = {
      reinterpret_cast<__cc__ float *>(L0C_0_OFF),
      reinterpret_cast<__cc__ float *>(L0C_1_OFF),
  };

  set_quant_pre(DEQ_SCALE_2_NEG10);
  set_nd_para((uint64_t)(1ULL | (1ULL << 16) | (1ULL << 32)));

  for (int64_t h = 0; h < num_halves; ++h) {
    copy_gm_to_cbuf_multi_nd2nz_b8(
        l1_q[h], q_gm + (row_start + h * rows_per_half) * q_row_stride,
        0, 1, M_h[h], 128, 0, 128, M_h[h], 1, 0);
    copy_gm_to_cbuf_multi_nd2nz_b16(
        l1_w[h], w_pair_gm + (w_pair_base + h) * w_half_elems,
        0, 1, rows_h[h], M_h[h], 0, 128, 16, 1, 0);
  }
  set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID6);

  int64_t phys0 = static_cast<int64_t>(table_gm[batch_idx * table_stride + page_start]);
  copy_gm_to_cbuf_multi_nd2nz_b8(
      l1_k[0], k_gm + phys0 * k_page_stride,
      0, 1, 128, 128, 0, 128, 128, 1, 0);
  set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);

  wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID6);
  for (int64_t h = 0; h < num_halves; ++h) {
    for (uint16_t m1 = 0; m1 < M1_h[h]; ++m1) {
      load_cbuf_to_ca(
          l0a_q[h] + m1 * 4 * 512,
          l1_q[h] + m1 * 512,
          0, 4, M1_h[h], 0, 0, false, inc);
    }
    load_cbuf_to_ca(l0a_w[h], l1_w[h], 0, M1_h[h], 1, 0, 0, false, inc);
  }

  set_flag(PIPE_FIX, PIPE_M, EVENT_ID4);
  set_flag(PIPE_FIX, PIPE_M, EVENT_ID5);
  set_flag(PIPE_MTE1, PIPE_FIX, EVENT_ID4);
  set_flag(PIPE_MTE1, PIPE_FIX, EVENT_ID5);
  set_flag(PIPE_M, PIPE_MTE1, EVENT_ID6);
  set_flag(PIPE_M, PIPE_MTE1, EVENT_ID7);

  const int64_t num_pages = page_end - page_start;
  for (int64_t p_idx = 0; p_idx < num_pages; ++p_idx) {
    const int64_t page = page_start + p_idx;
    const int64_t cur = p_idx & 1;
    const int64_t nxt = cur ^ 1;

    if (cur == 0) {
      wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);
    } else {
      wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID5);
    }

    if (p_idx + 1 < num_pages) {
      if (p_idx >= 1) {
        if (nxt == 0) {
          wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID4);
        } else {
          wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID5);
        }
      }
      int64_t phys_next = static_cast<int64_t>(table_gm[batch_idx * table_stride + page + 1]);
      copy_gm_to_cbuf_multi_nd2nz_b8(
          l1_k[nxt], k_gm + phys_next * k_page_stride,
          0, 1, 128, 128, 0, 128, 128, 1, 0);
      if (nxt == 0) {
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);
      } else {
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID5);
      }
    }

    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID6);
    load_cbuf_to_cb(l0b_k, l1_k[cur], 0, 32, 1, 0, 0, false, inc);
    if (cur == 0) {
      set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID4);
    } else {
      set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID5);
    }
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID6);
    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID6);

    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID4);
    mad(l0c_i32[0], l0a_q[0], l0b_k, M_h[0], 128, 128, 0, false, false, true);
    if (num_halves == 1) {
      set_flag(PIPE_M, PIPE_MTE1, EVENT_ID6);
    }
    set_flag(PIPE_M, PIPE_FIX, EVENT_ID4);
    wait_flag(PIPE_M, PIPE_FIX, EVENT_ID4);
    wait_flag(PIPE_MTE1, PIPE_FIX, EVENT_ID4);
    copy_matrix_cc_to_cbuf(
        l1_deq[0], l0c_i32[0],
        0, 128, M_h[0], M_h[0], M_h[0], 0,
        QuantMode_t::DEQF16, 1, false, false);
    set_flag(PIPE_FIX, PIPE_MTE1, EVENT_ID4);
    set_flag(PIPE_FIX, PIPE_M, EVENT_ID4);

    if (num_halves == 2) {
      wait_flag(PIPE_FIX, PIPE_M, EVENT_ID5);
      mad(l0c_i32[1], l0a_q[1], l0b_k, M_h[1], 128, 128, 0, false, false, true);
      set_flag(PIPE_M, PIPE_MTE1, EVENT_ID6);
      set_flag(PIPE_M, PIPE_FIX, EVENT_ID5);
      wait_flag(PIPE_M, PIPE_FIX, EVENT_ID5);
      wait_flag(PIPE_MTE1, PIPE_FIX, EVENT_ID5);
      copy_matrix_cc_to_cbuf(
          l1_deq[1], l0c_i32[1],
          0, 128, M_h[1], M_h[1], M_h[1], 0,
          QuantMode_t::DEQF16, 1, false, false);
      set_flag(PIPE_FIX, PIPE_MTE1, EVENT_ID5);
      set_flag(PIPE_FIX, PIPE_M, EVENT_ID5);
    }

    wait_flag(PIPE_FIX, PIPE_MTE1, EVENT_ID4);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID7);
    for (uint16_t k1 = 0; k1 < M1_h[0]; ++k1) {
      load_cbuf_to_cb(
          l0b_d + k1 * 8 * 256,
          l1_deq[0] + k1 * 256,
          0, 8, M1_h[0], 0, 0, true, inc);
    }
    set_flag(PIPE_MTE1, PIPE_FIX, EVENT_ID4);
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID7);
    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID7);
    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID4);
    mad(l0c_f32[0], l0a_w[0], l0b_d, 16, M_h[0], 128, 0, false, false, true);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID7);
    set_flag(PIPE_M, PIPE_FIX, EVENT_ID4);
    wait_flag(PIPE_M, PIPE_FIX, EVENT_ID4);
    copy_matrix_cc_to_gm(
        out_gm + row_start * out_row_stride + page * 128,
        l0c_f32[0],
        0, 128, rows_h[0], static_cast<uint32_t>(out_row_stride), 16, 0,
        QuantMode_t::NoQuant, 0, false, true);
    set_flag(PIPE_FIX, PIPE_M, EVENT_ID4);

    if (num_halves == 2) {
      wait_flag(PIPE_FIX, PIPE_MTE1, EVENT_ID5);
      wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID7);
      for (uint16_t k1 = 0; k1 < M1_h[1]; ++k1) {
        load_cbuf_to_cb(
            l0b_d + k1 * 8 * 256,
            l1_deq[1] + k1 * 256,
            0, 8, M1_h[1], 0, 0, true, inc);
      }
      set_flag(PIPE_MTE1, PIPE_FIX, EVENT_ID5);
      set_flag(PIPE_MTE1, PIPE_M, EVENT_ID7);
      wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID7);
      wait_flag(PIPE_FIX, PIPE_M, EVENT_ID5);
      mad(l0c_f32[1], l0a_w[1], l0b_d, 16, M_h[1], 128, 0, false, false, true);
      set_flag(PIPE_M, PIPE_MTE1, EVENT_ID7);
      set_flag(PIPE_M, PIPE_FIX, EVENT_ID5);
      wait_flag(PIPE_M, PIPE_FIX, EVENT_ID5);
      copy_matrix_cc_to_gm(
          out_gm + (row_start + rows_per_half) * out_row_stride + page * 128,
          l0c_f32[1],
          0, 128, rows_h[1], static_cast<uint32_t>(out_row_stride), 16, 0,
          QuantMode_t::NoQuant, 0, false, true);
      set_flag(PIPE_FIX, PIPE_M, EVENT_ID5);
    }
  }

  wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID4);
  if (num_pages >= 2) {
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID5);
  }
  wait_flag(PIPE_FIX, PIPE_M, EVENT_ID4);
  wait_flag(PIPE_FIX, PIPE_M, EVENT_ID5);
  wait_flag(PIPE_MTE1, PIPE_FIX, EVENT_ID4);
  wait_flag(PIPE_MTE1, PIPE_FIX, EVENT_ID5);
  wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID6);
  wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID7);
  pipe_barrier(PIPE_ALL);
}

}  // namespace

extern "C" {

__aicore__ __attribute__((always_inline)) void
_mlir_ciface_custom_quant_qk_score_group(
    MemRef1D<__gm__ int8_t> *Q_gm,
    MemRef1D<__gm__ int8_t> *K_gm,
    MemRef1D<__gm__ half> *W_pair_gm,
    MemRef1D<__gm__ int32_t> *Table_gm,
    MemRef1D<__gm__ float> *Out_gm,
    int64_t row_start,
    int64_t num_rows,
    int64_t batch_idx,
    int64_t w_pair_base,
    int64_t table_stride,
    int64_t k_page_stride,
    int64_t out_row_stride,
    int64_t page_start,
    int64_t page_end,
    int64_t heads) {
  quant_qk_score_group_impl(
      Q_gm->aligned + Q_gm->offset,
      K_gm->aligned + K_gm->offset,
      W_pair_gm->aligned + W_pair_gm->offset,
      Table_gm->aligned + Table_gm->offset,
      Out_gm->aligned + Out_gm->offset,
      row_start, num_rows, batch_idx, w_pair_base, table_stride,
      k_page_stride, out_row_stride, page_start, page_end, heads);
}

}  // extern "C"
"""

_CUBE_CCEC_FLAGS = (
    "-O2",
    "-x",
    "cce",
    "--cce-auto-sync=off",
    "--cce-aicore-only",
    "--cce-generic-addrspace=off",
    "-mllvm",
    "-disable-llvm-optzns",
    "--cce-aicore-arch=dav-c220-cube",
    "--cce-enable-print",
    "--cce-enable-sanitizer",
    "-std=c++17",
)


@lru_cache(maxsize=1)
def _dual_cube_available() -> bool:
    """Return whether Ascend910B Dual-Cube bitcode can be loaded or compiled."""
    try:
        from triton.backends.ascend.driver import NPUUtils

        arch = NPUUtils().get_arch()
    except Exception:
        return False
    if not (isinstance(arch, str) and arch.startswith("Ascend910B")):
        return False
    if os.environ.get("QUANT_LI_CUBE_BITCODE"):
        return True
    return shutil.which("ccec") is not None and shutil.which("llvm-link") is not None


def _cube_bitcode_path() -> str:
    env_path = os.environ.get("QUANT_LI_CUBE_BITCODE")
    if env_path:
        return env_path
    ccec = shutil.which("ccec")
    llvm_link = shutil.which("llvm-link")
    if not ccec or not llvm_link:
        raise NotImplementedError(
            "Ascend Dual-Cube bitcode requires Ascend910B with CANN ccec and "
            "llvm-link in PATH; set GET_FLAGGEMS_VERSION=v0 for the pure-Triton path"
        )
    version = subprocess.check_output([ccec, "--version"], stderr=subprocess.STDOUT)
    key = hashlib.sha256(
        _QUANT_QK_SCORE_GROUP_SOURCE.encode()
        + repr(_CUBE_CCEC_FLAGS).encode()
        + ccec.encode()
        + version
    ).hexdigest()
    cache = get_cache_manager(key)
    filename = "quant_qk_score_cube.linked.bc"
    cached = cache.get_file(filename)
    if cached:
        return cached
    with tempfile.TemporaryDirectory(prefix="quant-li-cube-") as directory:
        root = Path(directory)
        cpp = root / "quant_qk_score_cube.cpp"
        plain_bc = root / "quant_qk_score_cube.bc"
        mix_bc = root / "quant_qk_score_cube.mix.bc"
        linked_bc = root / filename
        cpp.write_text(_QUANT_QK_SCORE_GROUP_SOURCE, encoding="utf-8")
        try:
            subprocess.run(
                [
                    ccec,
                    *_CUBE_CCEC_FLAGS,
                    "-emit-llvm",
                    "-c",
                    str(cpp),
                    "-o",
                    str(plain_bc),
                ],
                check=True,
                capture_output=True,
            )
            subprocess.run(
                [
                    ccec,
                    *_CUBE_CCEC_FLAGS,
                    "-cce-enable-mix",
                    "-mllvm",
                    "-enable-mix=true",
                    "-emit-llvm",
                    "-c",
                    str(cpp),
                    "-o",
                    str(mix_bc),
                ],
                check=True,
                capture_output=True,
            )
            subprocess.run(
                [llvm_link, str(plain_bc), str(mix_bc), "-o", str(linked_bc)],
                check=True,
                capture_output=True,
            )
        except subprocess.CalledProcessError as error:
            raise RuntimeError(error.stderr.decode(errors="replace")) from error
        return cache.put(linked_bc.read_bytes(), filename, binary=True)


def _init_ascend_tle(*, custom_cube: bool = False) -> None:
    """Lazily initialize Ascend TLE / CANN custom ops (only called for v1/v2)."""
    global tle, al, ascend_sort
    if tle is None:
        tle = importlib.import_module("triton.experimental.tle.language")
    if ascend_sort is None:
        ascend_sort = importlib.import_module(
            "triton.experimental.tle.language.dsa.ascend.custom_ops"
        )
    if al is None:
        al = importlib.import_module("triton.language.extra.cann.extension")
    if custom_cube and not _CUBE_OP_REGISTERED:
        with _CUBE_OP_LOCK:
            _register_cube()


def _register_cube() -> None:
    global _CUBE_OP_REGISTERED
    if _CUBE_OP_REGISTERED:
        return
    bc_path = _cube_bitcode_path()

    @al.register_custom_op
    class quant_qk_score_group:
        core = al.CORE.CUBE
        pipe = al.PIPE.PIPE_ALL
        mode = al.MODE.SIMD

        def __init__(
            self,
            q_gm,
            k_gm,
            w_pair_gm,
            table_gm,
            out_gm,
            row_start,
            num_rows,
            batch_idx,
            w_pair_base,
            table_stride,
            k_page_stride,
            out_row_stride,
            page_start,
            page_end,
            heads,
        ):
            for name in (
                "row_start",
                "num_rows",
                "batch_idx",
                "w_pair_base",
                "table_stride",
                "k_page_stride",
                "out_row_stride",
                "page_start",
                "page_end",
                "heads",
            ):
                self.arg_type[name] = tl.int64
            self.symbol = "custom_quant_qk_score_group"
            self.bitcode = bc_path

    _CUBE_OP_REGISTERED = True


def _get_marker(device: torch.device) -> torch.Tensor:
    idx = device.index or 0
    m = _MARKER_CACHE.get(idx)
    if m is None or m.device != device or m.dtype != torch.int32:
        m = torch.zeros((256,), dtype=torch.int32, device=device)
        _MARKER_CACHE[idx] = m
    return m


@triton.jit(
    do_not_specialize=["num_reqs", "score_stride", "table_stride", "page_chunk"]
)
def _score_packed(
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
    table_stride,
    w_tok_stride,
    w_head_stride,
    qs_tok_stride,
    qs_head_stride,
    k_page_stride,
    k_tok_stride: tl.constexpr,
    k_dim_stride: tl.constexpr,
    ks_page_stride,
    ks_tok_stride,
    page_chunk,
    NUM_HEADS: tl.constexpr,
    QUERY_TILE: tl.constexpr,
):
    """Active-chunk packed multi-query INT8 Cube scoring for TLE-free v0 (``NUM_HEADS in {32, 64}``)."""
    core_id = tl.program_id(0)
    num_cores = tl.num_programs(0)
    total_pages = score_stride // 128
    qi_offs = tl.arange(0, QUERY_TILE)
    lane_offs = tl.arange(0, 128)
    dim_offs = tl.arange(0, 128)
    M_ROWS: tl.constexpr = NUM_HEADS * QUERY_TILE
    mh_offs = tl.arange(0, M_ROWS)
    q_idx = mh_offs // NUM_HEADS
    h_idx = mh_offs % NUM_HEADS
    chunk_id = 0
    prev_end = 0
    for req_idx in range(0, num_reqs):
        req_end = tl.load(ends_ptr + req_idx)
        req_len = req_end - prev_end
        if req_len > 0:
            req_key_raw = tl.load(key_lens_ptr + req_idx)
            req_groups = (req_len + QUERY_TILE - 1) // QUERY_TILE
            req_table_base = req_idx.to(tl.int64) * table_stride
            for local_g in range(0, req_groups):
                row_start = prev_end + local_g * QUERY_TILE
                num_rows = tl.minimum(QUERY_TILE, req_end - row_start)
                raw0 = req_key_raw - req_end + row_start + 1
                last_valid = tl.maximum(raw0 + num_rows - 1, 0) >> 2
                valid_pages = tl.minimum(total_pages, (last_valid + 127) >> 7)
                n_chunks = (valid_pages + page_chunk - 1) // page_chunk
                for c_idx in range(0, n_chunks):
                    if chunk_id % num_cores == core_id:
                        p_start = c_idx * page_chunk
                        p_end = tl.minimum(p_start + page_chunk, valid_pages)
                        hm_mask = q_idx < num_rows
                        row_q_i64 = (row_start + q_idx).to(tl.int64)
                        query_block = tl.load(
                            query_ptr
                            + (row_start.to(tl.int64) * NUM_HEADS + mh_offs)[:, None]
                            * 128
                            + dim_offs[None, :],
                            mask=hm_mask[:, None],
                            other=0,
                        )
                        zero_f16 = tl.full((), 0.0, tl.float16)
                        weight_vals = tl.load(
                            weights_ptr
                            + row_q_i64 * w_tok_stride
                            + h_idx * w_head_stride,
                            mask=hm_mask,
                            other=zero_f16,
                        )
                        qscale_vals = tl.load(
                            qscale_ptr
                            + row_q_i64 * qs_tok_stride
                            + h_idx * qs_head_stride,
                            mask=hm_mask,
                            other=zero_f16,
                        )
                        wq_3d = tl.reshape(
                            (weight_vals * qscale_vals).to(tl.float32),
                            (QUERY_TILE, NUM_HEADS, 1),
                        )
                        valid_lens = tl.maximum(raw0 + qi_offs, 0) >> 2
                        first_valid = tl.maximum(raw0, 0) >> 2
                        q_mask = qi_offs < num_rows
                        row_qi_i64 = (row_start + qi_offs).to(tl.int64)
                        for page_idx in range(p_start, p_end):
                            col_offs = page_idx * 128 + lane_offs
                            phys_page = tl.load(
                                table_ptr + req_table_base + page_idx
                            ).to(tl.int64)
                            key_bp = tl.make_block_ptr(
                                key_ptr + phys_page * k_page_stride,
                                (128, 128),
                                (k_tok_stride, k_dim_stride),
                                (0, 0),
                                (128, 128),
                                (1, 0),
                            )
                            qk_dot = tl.dot(
                                query_block,
                                tl.trans(tl.load(key_bp)),
                                out_dtype=tl.int32,
                            )
                            # Apply ReLU in FP16 after truncating to preserve IEEE DEQF16
                            # rounding against extf(truncf) elimination in BiShengIR.
                            deq_tile = tl.maximum(
                                (qk_dot.to(tl.float32) * 0.0009765625).to(tl.float16),
                                zero_f16,
                            )
                            reduced = tl.sum(
                                tl.reshape(
                                    deq_tile.to(tl.float32),
                                    (QUERY_TILE, NUM_HEADS, 128),
                                )
                                * wq_3d,
                                1,
                            )
                            kscale_vec = tl.load(
                                kscale_ptr
                                + phys_page * ks_page_stride
                                + lane_offs * ks_tok_stride
                            ).to(tl.float32)
                            scaled_scores = reduced * kscale_vec[None, :]
                            if (page_idx + 1) * 128 <= first_valid:
                                tl.store(
                                    scores_ptr
                                    + row_qi_i64[:, None] * score_stride
                                    + col_offs[None, :],
                                    scaled_scores,
                                    mask=q_mask[:, None],
                                )
                            else:
                                tl.store(
                                    scores_ptr
                                    + row_qi_i64[:, None] * score_stride
                                    + col_offs[None, :],
                                    tl.where(
                                        col_offs[None, :] < valid_lens[:, None],
                                        scaled_scores,
                                        float("-inf"),
                                    ),
                                    mask=q_mask[:, None],
                                )
                    chunk_id += 1
        prev_end = req_end


@triton.jit
def _store_wpair_half(
    weights_ptr,
    qscale_ptr,
    wpair_ptr,
    w_tok_stride,
    w_head_stride,
    qs_tok_stride,
    qs_head_stride,
    row_start,
    num_rows,
    pair_idx,
    sub_id,
    NUM_HEADS: tl.constexpr,
    RPH: tl.constexpr,
):
    """Write one sub-vector's half of the block-diagonal FP16 ``WPair`` matrix."""
    W_HALF_ELEMS: tl.constexpr = RPH * 128
    if sub_id == 0 or num_rows > RPH:
        head_offs = tl.arange(0, NUM_HEADS)
        zero_vec = tl.zeros((NUM_HEADS,), dtype=tl.float16)
        base_off = (pair_idx.to(tl.int64) * 2 + sub_id) * W_HALF_ELEMS
        for r_idx in tl.static_range(RPH):
            local_row = sub_id * RPH + r_idx
            if local_row < num_rows:
                row_i64 = (row_start + local_row).to(tl.int64)
                weight_vec = tl.load(
                    weights_ptr + row_i64 * w_tok_stride + head_offs * w_head_stride
                ).to(tl.float32)
                qscale_vec = tl.load(
                    qscale_ptr + row_i64 * qs_tok_stride + head_offs * qs_head_stride
                ).to(tl.float32)
                wq_vec = (weight_vec * qscale_vec).to(tl.float16)
            else:
                wq_vec = zero_vec
            for c_blk in tl.static_range(RPH):
                tl.store(
                    wpair_ptr + base_off + r_idx * 128 + c_blk * NUM_HEADS + head_offs,
                    wq_vec if c_blk == r_idx else zero_vec,
                )


@triton.jit
def _gather_ks_chunk(
    kscale_ptr,
    table_ptr,
    req_idx,
    table_stride,
    ks_page_stride,
    ks_tok_stride,
    max_pages,
    page_base,
    CHUNK_PAGES: tl.constexpr,
):
    """Gather up to ``CHUNK_PAGES`` pages of 128 FP16 key scales into a flat FP32 vector."""
    lane_offs = tl.arange(0, 128)
    req_table_base = req_idx.to(tl.int64) * table_stride
    if CHUNK_PAGES == 1:
        page_valid = page_base < max_pages
        phys_page = tl.load(
            table_ptr + req_table_base + page_base, mask=page_valid, other=0
        ).to(tl.int64)
        lane_mask = (lane_offs >= 0) & page_valid
        return tl.load(
            kscale_ptr + phys_page * ks_page_stride + lane_offs * ks_tok_stride,
            mask=lane_mask,
            other=0.0,
        ).to(tl.float32)
    p_offs = tl.arange(0, CHUNK_PAGES)
    page_mask = (page_base + p_offs) < max_pages
    phys_pages = tl.load(
        table_ptr + req_table_base + page_base + p_offs, mask=page_mask, other=0
    ).to(tl.int64)
    ks_2d = tl.load(
        kscale_ptr
        + phys_pages[:, None] * ks_page_stride
        + lane_offs[None, :] * ks_tok_stride,
        mask=page_mask[:, None],
        other=0.0,
    ).to(tl.float32)
    return tl.reshape(ks_2d, (CHUNK_PAGES * 128,))


@triton.jit(
    do_not_specialize=[
        "num_tokens",
        "num_reqs",
        "score_stride",
        "table_stride",
        "wq_blocks",
        "total_tasks",
    ]
)
def _prep_wq_and_ks_kernel(
    weights_ptr,
    qscale_ptr,
    wpair_ptr,
    kscale_ptr,
    ends_ptr,
    key_lens_ptr,
    table_ptr,
    ks_flat_ptr,
    num_tokens,
    num_reqs,
    score_stride,
    w_tok_stride,
    w_head_stride,
    qs_tok_stride,
    qs_head_stride,
    table_stride,
    ks_page_stride,
    ks_tok_stride,
    wq_blocks,
    total_tasks,
    NUM_HEADS: tl.constexpr,
    USE_META: tl.constexpr,
):
    """Persistent AIV preparation of block-diagonal FP16 ``WPair`` and ``KSFlat[B, N]``."""
    core_id = tl.program_id(0)
    num_cores = tl.num_programs(0)
    G_ROWS: tl.constexpr = 8 if NUM_HEADS == 32 else 4
    RPH: tl.constexpr = 4 if NUM_HEADS == 32 else 2
    W_HALF_ELEMS: tl.constexpr = RPH * 128
    head_offs = tl.arange(0, NUM_HEADS)
    zero_vec = tl.zeros((NUM_HEADS,), dtype=tl.float16)
    lane_offs = tl.arange(0, 128)
    pages_per_req = score_stride // 128

    cur_req = 0
    cur_g_acc = 0
    cur_prev_end = 0
    cur_req_end = tl.load(ends_ptr)
    cur_req_groups = (cur_req_end + G_ROWS - 1) // G_ROWS

    for task_id in range(core_id, total_tasks, num_cores):
        if task_id < wq_blocks:
            if USE_META:
                (
                    row_start,
                    num_rows,
                    cur_req,
                    cur_g_acc,
                    cur_prev_end,
                    cur_req_end,
                    cur_req_groups,
                ) = _advance_group_cursor(
                    ends_ptr,
                    task_id,
                    num_reqs,
                    cur_req,
                    cur_g_acc,
                    cur_prev_end,
                    cur_req_end,
                    cur_req_groups,
                    G_ROWS,
                )
                for pair_i in tl.static_range(2):
                    base_off = (task_id.to(tl.int64) * 2 + pair_i) * W_HALF_ELEMS
                    for r_idx in tl.static_range(RPH):
                        local_row = pair_i * RPH + r_idx
                        if local_row < num_rows:
                            row_i64 = (row_start + local_row).to(tl.int64)
                            weight_vec = tl.load(
                                weights_ptr
                                + row_i64 * w_tok_stride
                                + head_offs * w_head_stride
                            ).to(tl.float32)
                            qscale_vec = tl.load(
                                qscale_ptr
                                + row_i64 * qs_tok_stride
                                + head_offs * qs_head_stride
                            ).to(tl.float32)
                            wq_vec = (weight_vec * qscale_vec).to(tl.float16)
                        else:
                            wq_vec = zero_vec
                        for c_blk in tl.static_range(RPH):
                            tl.store(
                                wpair_ptr
                                + base_off
                                + r_idx * 128
                                + c_blk * NUM_HEADS
                                + head_offs,
                                wq_vec if c_blk == r_idx else zero_vec,
                            )
            else:
                row0 = task_id * RPH
                base_off = task_id.to(tl.int64) * W_HALF_ELEMS
                for r_idx in tl.static_range(RPH):
                    row_abs = row0 + r_idx
                    if row_abs < num_tokens:
                        row_i64 = row_abs.to(tl.int64)
                        weight_vec = tl.load(
                            weights_ptr
                            + row_i64 * w_tok_stride
                            + head_offs * w_head_stride
                        ).to(tl.float32)
                        qscale_vec = tl.load(
                            qscale_ptr
                            + row_i64 * qs_tok_stride
                            + head_offs * qs_head_stride
                        ).to(tl.float32)
                        wq_vec = (weight_vec * qscale_vec).to(tl.float16)
                    else:
                        wq_vec = zero_vec
                    for c_blk in tl.static_range(RPH):
                        tl.store(
                            wpair_ptr
                            + base_off
                            + r_idx * 128
                            + c_blk * NUM_HEADS
                            + head_offs,
                            wq_vec if c_blk == r_idx else zero_vec,
                        )
        else:
            ks_idx = task_id - wq_blocks
            req_idx = ks_idx // pages_per_req
            page_idx = ks_idx % pages_per_req
            if req_idx < num_reqs:
                max_k_req = tl.maximum(tl.load(key_lens_ptr + req_idx), 0) >> 2
                col_offs = page_idx * 128 + lane_offs
                req_i64 = req_idx.to(tl.int64)
                if page_idx * 128 < max_k_req:
                    phys_page = tl.load(
                        table_ptr + req_i64 * table_stride + page_idx
                    ).to(tl.int64)
                    ks_vals = tl.load(
                        kscale_ptr
                        + phys_page * ks_page_stride
                        + lane_offs * ks_tok_stride
                    ).to(tl.float32)
                else:
                    ks_vals = tl.zeros((128,), dtype=tl.float32)
                tl.store(ks_flat_ptr + req_i64 * score_stride + col_offs, ks_vals)


@triton.jit(
    do_not_specialize=[
        "num_reqs",
        "score_stride",
        "num_pages",
        "table_stride",
        "num_tokens",
        "num_groups",
        "keep_count",
    ]
)
def _fused_mix_cube_select_kernel(
    query_ptr,
    key_ptr,
    weights_ptr,
    qscale_ptr,
    wpair_ptr,
    kscale_ptr,
    ends_ptr,
    key_lens_ptr,
    table_ptr,
    scores_ptr,
    out_ptr,
    marker_ptr,
    num_reqs,
    score_stride,
    num_pages,
    table_stride,
    k_page_stride,
    w_tok_stride,
    w_head_stride,
    qs_tok_stride,
    qs_head_stride,
    ks_page_stride,
    ks_tok_stride,
    num_tokens,
    num_groups,
    keep_count,
    NUM_HEADS: tl.constexpr,
    K_OUT: tl.constexpr,
    BLOCK_N: tl.constexpr,
    MAX_CHUNKS: tl.constexpr,
    USE_META: tl.constexpr,
    SINGLE_BATCH: tl.constexpr,
    BALANCED_1B: tl.constexpr,
):
    """Single-launch fused MIX prep + Cube(g) || Vector(g-1) for ``N <= 8192``, ``H in {32, 64}``, ``K <= 512``."""
    core_id = tl.program_id(0)
    num_cores = tl.num_programs(0)
    G_ROWS: tl.constexpr = 8 if NUM_HEADS == 32 else 4
    RPH: tl.constexpr = 4 if NUM_HEADS == 32 else 2
    pipe: tl.constexpr = al.PIPE
    with al.scope("cube"):
        if BALANCED_1B:
            base_rows = num_tokens // num_cores
            rem_rows = num_tokens % num_cores
            c_start = core_id * base_rows + tl.minimum(core_id, rem_rows)
            c_rows = base_rows + tl.where(core_id < rem_rows, 1, 0)
            n_iters = (c_rows + G_ROWS - 1) // G_ROWS
        else:
            c_start = 0
            c_rows = 0
            n_iters = tl.where(
                core_id < num_groups,
                (num_groups - core_id + num_cores - 1) // num_cores,
                0,
            )
        c_req = 0
        c_g_acc = 0
        c_prev_end = 0
        c_req_end = tl.load(ends_ptr)
        c_req_groups = (c_req_end + G_ROWS - 1) // G_ROWS

        for iter_idx in range(0, n_iters):
            if BALANCED_1B:
                row_start = c_start + iter_idx * G_ROWS
                num_rows = tl.minimum(G_ROWS, c_rows - iter_idx * G_ROWS)
                req_idx = 0
                pair_idx = core_id * num_groups + iter_idx
            else:
                group_idx = core_id + iter_idx * num_cores
                if USE_META:
                    (
                        row_start,
                        num_rows,
                        c_req,
                        c_g_acc,
                        c_prev_end,
                        c_req_end,
                        c_req_groups,
                    ) = _advance_group_cursor(
                        ends_ptr,
                        group_idx,
                        num_reqs,
                        c_req,
                        c_g_acc,
                        c_prev_end,
                        c_req_end,
                        c_req_groups,
                        G_ROWS,
                    )
                    req_idx = c_req
                else:
                    row_start = group_idx * G_ROWS
                    num_rows = tl.minimum(G_ROWS, num_tokens - row_start)
                    if SINGLE_BATCH:
                        req_idx = 0
                    else:
                        c_req, c_req_end = _advance_row_cursor(
                            ends_ptr, row_start, num_reqs, c_req, c_req_end
                        )
                        req_idx = c_req
                pair_idx = group_idx
            raw0 = (
                tl.load(key_lens_ptr + req_idx)
                - tl.load(ends_ptr + req_idx)
                + row_start
                + 1
            )
            last_valid = tl.maximum(raw0 + num_rows - 1, 0) >> 2
            active_pages = tl.minimum(num_pages, (last_valid + 127) >> 7)
            al.sync_block_wait("vector", "cube", 1, pipe.PIPE_MTE3, pipe.PIPE_MTE2)
            if active_pages > 0:
                tle.dsa.ascend.raw(
                    "quant_qk_score_group",
                    query_ptr,
                    key_ptr,
                    wpair_ptr,
                    table_ptr,
                    scores_ptr,
                    row_start,
                    num_rows,
                    req_idx,
                    pair_idx * 2,
                    table_stride,
                    k_page_stride,
                    score_stride,
                    0,
                    active_pages,
                    NUM_HEADS,
                )
            al.sync_block_set("cube", "vector", 0, pipe.PIPE_FIX, pipe.PIPE_MTE2)
        if core_id < 0:
            q_bp = tl.make_block_ptr(
                query_ptr, (16, 128), (128, 1), (0, 0), (16, 128), (1, 0)
            )
            k_bp = tl.make_block_ptr(
                key_ptr, (128, 16), (16, 1), (0, 0), (128, 16), (1, 0)
            )
            dummy = tl.dot(tl.load(q_bp), tl.load(k_bp), out_dtype=tl.int32)
            tl.store(
                marker_ptr + tl.arange(0, 16)[:, None] * 16 + tl.arange(0, 16)[None, :],
                dummy,
            )
    with al.scope("vector"):
        sub_id = al.sub_vec_id()
        out_offs = tl.arange(0, K_OUT)
        neg1_out = tl.full((K_OUT,), -1, tl.int32)
        if BALANCED_1B:
            base_rows = num_tokens // num_cores
            rem_rows = num_tokens % num_cores
            c_start = core_id * base_rows + tl.minimum(core_id, rem_rows)
            c_rows = base_rows + tl.where(core_id < rem_rows, 1, 0)
            n_iters = (c_rows + G_ROWS - 1) // G_ROWS
        else:
            c_start = 0
            c_rows = 0
            n_iters = tl.where(
                core_id < num_groups,
                (num_groups - core_id + num_cores - 1) // num_cores,
                0,
            )

        init_end = tl.load(ends_ptr)
        init_groups = (init_end + G_ROWS - 1) // G_ROWS
        w_req = 0
        w_g_acc = 0
        w_prev_end = 0
        w_req_end = init_end
        w_req_groups = init_groups

        for pre_it in tl.static_range(2):
            if pre_it < n_iters:
                if BALANCED_1B:
                    p_row = c_start + pre_it * G_ROWS
                    p_nr = tl.minimum(G_ROWS, c_rows - pre_it * G_ROWS)
                    p_idx = core_id * num_groups + pre_it
                else:
                    p_grp = core_id + pre_it * num_cores
                    if USE_META:
                        (
                            p_row,
                            p_nr,
                            w_req,
                            w_g_acc,
                            w_prev_end,
                            w_req_end,
                            w_req_groups,
                        ) = _advance_group_cursor(
                            ends_ptr,
                            p_grp,
                            num_reqs,
                            w_req,
                            w_g_acc,
                            w_prev_end,
                            w_req_end,
                            w_req_groups,
                            G_ROWS,
                        )
                    else:
                        p_row = p_grp * G_ROWS
                        p_nr = tl.minimum(G_ROWS, num_tokens - p_row)
                    p_idx = p_grp
                _store_wpair_half(
                    weights_ptr,
                    qscale_ptr,
                    wpair_ptr,
                    w_tok_stride,
                    w_head_stride,
                    qs_tok_stride,
                    qs_head_stride,
                    p_row,
                    p_nr,
                    p_idx,
                    sub_id,
                    NUM_HEADS,
                    RPH,
                )
                al.sync_block_set("vector", "cube", 1, pipe.PIPE_MTE3, pipe.PIPE_MTE2)

        prev_req = -1
        if MAX_CHUNKS == 1:
            ks_vec = tl.zeros((BLOCK_N,), dtype=tl.float32)
        else:
            ks_c0 = tl.zeros((2048,), dtype=tl.float32)
            if MAX_CHUNKS == 2:
                ks_c1 = tl.zeros((2048,), dtype=tl.float32)

        v_req = 0
        v_g_acc = 0
        v_prev_end = 0
        v_req_end = init_end
        v_req_groups = init_groups

        for iter_idx in range(0, n_iters):
            if BALANCED_1B:
                row_start = c_start + iter_idx * G_ROWS
                num_rows = tl.minimum(G_ROWS, c_rows - iter_idx * G_ROWS)
                req_idx = 0
            else:
                group_idx = core_id + iter_idx * num_cores
                if USE_META:
                    (
                        row_start,
                        num_rows,
                        v_req,
                        v_g_acc,
                        v_prev_end,
                        v_req_end,
                        v_req_groups,
                    ) = _advance_group_cursor(
                        ends_ptr,
                        group_idx,
                        num_reqs,
                        v_req,
                        v_g_acc,
                        v_prev_end,
                        v_req_end,
                        v_req_groups,
                        G_ROWS,
                    )
                    req_idx = v_req
                else:
                    row_start = group_idx * G_ROWS
                    num_rows = tl.minimum(G_ROWS, num_tokens - row_start)
                    if SINGLE_BATCH:
                        req_idx = 0
                    else:
                        v_req, v_req_end = _advance_row_cursor(
                            ends_ptr, row_start, num_reqs, v_req, v_req_end
                        )
                        req_idx = v_req
            req_key_raw = tl.load(key_lens_ptr + req_idx)
            raw0 = req_key_raw - tl.load(ends_ptr + req_idx) + row_start + 1
            max_pages_req = tl.minimum(
                num_pages, ((tl.maximum(req_key_raw, 0) >> 2) + 127) >> 7
            )
            if req_idx != prev_req:
                if MAX_CHUNKS == 1:
                    ks_vec = _gather_ks_chunk(
                        kscale_ptr,
                        table_ptr,
                        req_idx,
                        table_stride,
                        ks_page_stride,
                        ks_tok_stride,
                        max_pages_req,
                        0,
                        BLOCK_N // 128,
                    )
                else:
                    ks_c0 = _gather_ks_chunk(
                        kscale_ptr,
                        table_ptr,
                        req_idx,
                        table_stride,
                        ks_page_stride,
                        ks_tok_stride,
                        max_pages_req,
                        0,
                        16,
                    )
                    if MAX_CHUNKS == 2:
                        ks_c1 = _gather_ks_chunk(
                            kscale_ptr,
                            table_ptr,
                            req_idx,
                            table_stride,
                            ks_page_stride,
                            ks_tok_stride,
                            max_pages_req,
                            16,
                            16,
                        )
                prev_req = req_idx

            nxt_it = iter_idx + 2
            if nxt_it < n_iters:
                if BALANCED_1B:
                    n_row = c_start + nxt_it * G_ROWS
                    n_nr = tl.minimum(G_ROWS, c_rows - nxt_it * G_ROWS)
                    n_idx = core_id * num_groups + nxt_it
                else:
                    n_grp = core_id + nxt_it * num_cores
                    if USE_META:
                        (
                            n_row,
                            n_nr,
                            w_req,
                            w_g_acc,
                            w_prev_end,
                            w_req_end,
                            w_req_groups,
                        ) = _advance_group_cursor(
                            ends_ptr,
                            n_grp,
                            num_reqs,
                            w_req,
                            w_g_acc,
                            w_prev_end,
                            w_req_end,
                            w_req_groups,
                            G_ROWS,
                        )
                    else:
                        n_row = n_grp * G_ROWS
                        n_nr = tl.minimum(G_ROWS, num_tokens - n_row)
                    n_idx = n_grp
                _store_wpair_half(
                    weights_ptr,
                    qscale_ptr,
                    wpair_ptr,
                    w_tok_stride,
                    w_head_stride,
                    qs_tok_stride,
                    qs_head_stride,
                    n_row,
                    n_nr,
                    n_idx,
                    sub_id,
                    NUM_HEADS,
                    RPH,
                )
                al.sync_block_set("vector", "cube", 1, pipe.PIPE_MTE3, pipe.PIPE_MTE2)

            al.sync_block_wait("cube", "vector", 0, pipe.PIPE_FIX, pipe.PIPE_MTE2)
            if MAX_CHUNKS == 1:
                col_offs = tl.arange(0, BLOCK_N)
                k_sort: tl.constexpr = BLOCK_N if BLOCK_N < K_OUT else K_OUT
                k_offs = tl.arange(0, k_sort)
                neg1_k = tl.full((k_sort,), -1, tl.int32)
                for local_q in tl.static_range(RPH):
                    qr = local_q * 2 + sub_id
                    if qr < num_rows:
                        row_i64 = (row_start + qr).to(tl.int64)
                        valid_pools = tl.maximum(raw0 + qr, 0) >> 2
                        if valid_pools <= 0:
                            tl.store(
                                out_ptr + row_i64 * keep_count + out_offs,
                                neg1_out,
                                mask=out_offs < keep_count,
                            )
                        else:
                            mask = (col_offs < score_stride) & (col_offs < valid_pools)
                            score_vals = (
                                tl.load(
                                    scores_ptr + row_i64 * score_stride + col_offs,
                                    mask,
                                    other=0.0,
                                )
                                * ks_vec
                            )
                            score_vals = tl.where(mask, score_vals, float("-inf"))
                            scratch = tl.zeros([4 * BLOCK_N], tl.float32)
                            pairs = tl.zeros([2 * k_sort], tl.float32)
                            pairs = tle.dsa.ascend.raw(
                                "sort_1d_pack",
                                score_vals,
                                scratch,
                                True,
                                k_sort,
                                0,
                                0,
                                out=pairs,
                            )
                            vals = tl.zeros([k_sort], tl.float32)
                            ids = tl.zeros([k_sort], tl.int32)
                            vals, ids = tle.dsa.ascend.raw(
                                "unpack_sort", pairs, k_sort, out=[vals, ids]
                            )
                            tl.store(
                                out_ptr + row_i64 * keep_count + k_offs,
                                tl.where(k_offs < valid_pools, ids, -1),
                                mask=k_offs < keep_count,
                            )
                            if k_sort < K_OUT:
                                for pad_c in tl.static_range(1, K_OUT // k_sort):
                                    pad_col = pad_c * k_sort + k_offs
                                    tl.store(
                                        out_ptr + row_i64 * keep_count + pad_col,
                                        neg1_k,
                                        mask=pad_col < keep_count,
                                    )
            else:
                chunk_offs = tl.arange(0, 2048)
                for local_q in tl.static_range(RPH):
                    qr = local_q * 2 + sub_id
                    if qr < num_rows:
                        row_i64 = (row_start + qr).to(tl.int64)
                        valid_pools = tl.maximum(raw0 + qr, 0) >> 2
                        if valid_pools <= 0:
                            tl.store(
                                out_ptr + row_i64 * keep_count + out_offs,
                                neg1_out,
                                mask=out_offs < keep_count,
                            )
                        elif valid_pools <= 2048:
                            mask = (chunk_offs < score_stride) & (
                                chunk_offs < valid_pools
                            )
                            score_vals = (
                                tl.load(
                                    scores_ptr + row_i64 * score_stride + chunk_offs,
                                    mask=mask,
                                    other=0.0,
                                )
                                * ks_c0
                            )
                            score_vals = tl.where(mask, score_vals, float("-inf"))
                            scratch = tl.zeros([4 * 2048], tl.float32)
                            pairs = tl.zeros([2 * K_OUT], tl.float32)
                            pairs = tle.dsa.ascend.raw(
                                "sort_1d_pack",
                                score_vals,
                                scratch,
                                True,
                                K_OUT,
                                0,
                                0,
                                out=pairs,
                            )
                            vals = tl.zeros([K_OUT], tl.float32)
                            ids = tl.zeros([K_OUT], tl.int32)
                            vals, ids = tle.dsa.ascend.raw(
                                "unpack_sort", pairs, K_OUT, out=[vals, ids]
                            )
                            tl.store(
                                out_ptr + row_i64 * keep_count + out_offs,
                                tl.where(out_offs < valid_pools, ids, -1),
                                mask=out_offs < keep_count,
                            )
                        else:
                            packed = tl.full(
                                [MAX_CHUNKS * 2 * K_OUT],
                                float("-inf"),
                                tl.float32,
                            )
                            active_chunks = tl.minimum(
                                MAX_CHUNKS,
                                (tl.minimum(score_stride, valid_pools) + 2047) // 2048,
                            )
                            for c_idx in tl.static_range(MAX_CHUNKS):
                                base = c_idx * 2048
                                if base < valid_pools and base < score_stride:
                                    col_offs = base + chunk_offs
                                    mask = (col_offs < score_stride) & (
                                        col_offs < valid_pools
                                    )
                                    if c_idx == 0:
                                        ks_cur = ks_c0
                                    elif MAX_CHUNKS == 2 and c_idx == 1:
                                        ks_cur = ks_c1
                                    else:
                                        ks_cur = _gather_ks_chunk(
                                            kscale_ptr,
                                            table_ptr,
                                            req_idx,
                                            table_stride,
                                            ks_page_stride,
                                            ks_tok_stride,
                                            max_pages_req,
                                            c_idx * 16,
                                            16,
                                        )
                                    score_vals = (
                                        tl.load(
                                            scores_ptr
                                            + row_i64 * score_stride
                                            + col_offs,
                                            mask=mask,
                                            other=0.0,
                                        )
                                        * ks_cur
                                    )
                                    score_vals = tl.where(
                                        mask, score_vals, float("-inf")
                                    )
                                    scratch = tl.zeros([4 * 2048], tl.float32)
                                    pairs = tl.zeros([2 * K_OUT], tl.float32)
                                    pairs = tle.dsa.ascend.raw(
                                        "sort_1d_pack",
                                        score_vals,
                                        scratch,
                                        True,
                                        K_OUT,
                                        base,
                                        0,
                                        out=pairs,
                                    )
                                    packed = al.insert_slice(
                                        packed,
                                        pairs,
                                        (c_idx * 2 * K_OUT,),
                                        (2 * K_OUT,),
                                        (1,),
                                    )
                            merged = tl.zeros([MAX_CHUNKS * 2 * K_OUT], tl.float32)
                            consumed = tl.zeros([4], tl.int32)
                            n1 = tl.where(active_chunks >= 2, K_OUT, 0)
                            n2 = (
                                tl.where(active_chunks >= 3, K_OUT, 0)
                                if MAX_CHUNKS >= 4
                                else 0
                            )
                            n3 = (
                                tl.where(active_chunks >= 4, K_OUT, 0)
                                if MAX_CHUNKS >= 4
                                else 0
                            )
                            off2 = 2 * K_OUT if MAX_CHUNKS >= 4 else 0
                            off3 = 3 * K_OUT if MAX_CHUNKS >= 4 else 0
                            merged, consumed = tle.dsa.ascend.raw(
                                "merge_exhaust_sort4",
                                packed,
                                active_chunks,
                                0,
                                K_OUT,
                                off2,
                                off3,
                                K_OUT,
                                n1,
                                n2,
                                n3,
                                out=[merged, consumed],
                            )
                            top = al.extract_slice(merged, (0,), (2 * K_OUT,), (1,))
                            vals = tl.zeros([K_OUT], tl.float32)
                            ids = tl.zeros([K_OUT], tl.int32)
                            vals, ids = tle.dsa.ascend.raw(
                                "unpack_sort", top, K_OUT, out=[vals, ids]
                            )
                            tl.store(
                                out_ptr + row_i64 * keep_count + out_offs,
                                tl.where(out_offs < valid_pools, ids, -1),
                                mask=out_offs < keep_count,
                            )


@triton.jit(
    do_not_specialize=["num_reqs", "score_stride", "table_stride", "page_chunk"]
)
def _pure_aic_score_kernel(
    query_ptr,
    key_ptr,
    wpair_ptr,
    ends_ptr,
    key_lens_ptr,
    table_ptr,
    scores_ptr,
    marker_ptr,
    num_reqs,
    score_stride,
    table_stride,
    k_page_stride,
    page_chunk,
    NUM_HEADS: tl.constexpr,
):
    """Pure AIC active-chunk Dual-Cube kernel (``bs_task_type=20``, ``EVENT_ID4..7``)."""
    core_id = tl.program_id(0)
    num_cores = tl.num_programs(0)
    G_ROWS: tl.constexpr = 8 if NUM_HEADS == 32 else 4
    total_pages = score_stride // 128
    with al.scope("cube"):
        chunk_id = 0
        group_idx = 0
        prev_end = 0
        for req_idx in range(0, num_reqs):
            req_end = tl.load(ends_ptr + req_idx)
            req_len = req_end - prev_end
            if req_len > 0:
                req_key_raw = tl.load(key_lens_ptr + req_idx)
                req_groups = (req_len + G_ROWS - 1) // G_ROWS
                for local_g in range(0, req_groups):
                    row_start = prev_end + local_g * G_ROWS
                    num_rows = tl.minimum(G_ROWS, req_end - row_start)
                    raw0 = req_key_raw - req_end + row_start + 1
                    last_valid = tl.maximum(raw0 + num_rows - 1, 0) >> 2
                    valid_pages = tl.minimum(total_pages, (last_valid + 127) >> 7)
                    n_chunks = (valid_pages + page_chunk - 1) // page_chunk
                    for c_idx in range(0, n_chunks):
                        if chunk_id % num_cores == core_id:
                            p_start = c_idx * page_chunk
                            p_end = tl.minimum(p_start + page_chunk, valid_pages)
                            tle.dsa.ascend.raw(
                                "quant_qk_score_group",
                                query_ptr,
                                key_ptr,
                                wpair_ptr,
                                table_ptr,
                                scores_ptr,
                                row_start,
                                num_rows,
                                req_idx,
                                group_idx * 2,
                                table_stride,
                                k_page_stride,
                                score_stride,
                                p_start,
                                p_end,
                                NUM_HEADS,
                            )
                        chunk_id += 1
                    group_idx += 1
            prev_end = req_end
        if core_id < 0:
            q_bp = tl.make_block_ptr(
                query_ptr, (16, 128), (128, 1), (0, 0), (16, 128), (1, 0)
            )
            k_bp = tl.make_block_ptr(
                key_ptr, (128, 16), (16, 1), (0, 0), (128, 16), (1, 0)
            )
            dummy = tl.dot(tl.load(q_bp), tl.load(k_bp), out_dtype=tl.int32)
            tl.store(
                marker_ptr + tl.arange(0, 16)[:, None] * 16 + tl.arange(0, 16)[None, :],
                dummy,
            )


@triton.jit(do_not_specialize=["num_reqs", "score_stride", "num_pages", "total_tasks"])
def _scale_scores_aiv(
    scores_ptr,
    ks_flat_ptr,
    ends_ptr,
    key_lens_ptr,
    num_reqs,
    score_stride,
    num_pages,
    total_tasks,
):
    """Persistent AIV scaling by ``KSFlat`` and causal ``-inf`` mask across ``Scores[T, N]``."""
    core_id = tl.program_id(0)
    num_cores = tl.num_programs(0)
    lane_offs = tl.arange(0, 128)
    neg_inf = tl.full((128,), float("-inf"), tl.float32)
    cur_req = 0
    cur_req_end = tl.load(ends_ptr)
    for task_id in range(core_id, total_tasks, num_cores):
        row_idx = task_id // num_pages
        page_idx = task_id % num_pages
        cur_req, cur_req_end = _advance_row_cursor(
            ends_ptr, row_idx, num_reqs, cur_req, cur_req_end
        )
        valid_pools = (
            tl.maximum(tl.load(key_lens_ptr + cur_req) - cur_req_end + row_idx + 1, 0)
            >> 2
        )
        col_offs = page_idx * 128 + lane_offs
        row_score_base = row_idx.to(tl.int64) * score_stride
        if page_idx * 128 < valid_pools:
            ks_vals = tl.load(
                ks_flat_ptr + cur_req.to(tl.int64) * score_stride + col_offs
            )
            score_vals = tl.load(scores_ptr + row_score_base + col_offs) * ks_vals
            tl.store(
                scores_ptr + row_score_base + col_offs,
                tl.where(col_offs < valid_pools, score_vals, float("-inf")),
            )
        else:
            tl.store(scores_ptr + row_score_base + col_offs, neg_inf)


@triton.jit(do_not_specialize=["num_tokens", "num_reqs", "score_stride", "keep_count"])
def _scale_and_select_tle(
    scores_ptr,
    ks_flat_ptr,
    ends_ptr,
    key_lens_ptr,
    out_ptr,
    num_tokens,
    num_reqs,
    score_stride,
    keep_count,
    K_OUT: tl.constexpr,
    BLOCK_N: tl.constexpr,
    MAX_CHUNKS: tl.constexpr,
):
    """Persistent pure-AIV fused ``KSFlat`` scaling + TLE TopK (``N <= 8192``, ``K <= 512``)."""
    core_id = tl.program_id(0)
    num_cores = tl.num_programs(0)
    out_offs = tl.arange(0, K_OUT)
    neg1_out = tl.full((K_OUT,), -1, tl.int32)
    cur_req = 0
    cur_req_end = tl.load(ends_ptr)
    for row_idx in range(core_id, num_tokens, num_cores):
        cur_req, cur_req_end = _advance_row_cursor(
            ends_ptr, row_idx, num_reqs, cur_req, cur_req_end
        )
        valid_pools = (
            tl.maximum(tl.load(key_lens_ptr + cur_req) - cur_req_end + row_idx + 1, 0)
            >> 2
        )
        row_i64 = row_idx.to(tl.int64)
        req_i64 = cur_req.to(tl.int64)
        if valid_pools <= 0:
            tl.store(
                out_ptr + row_i64 * keep_count + out_offs,
                neg1_out,
                mask=out_offs < keep_count,
            )
        elif MAX_CHUNKS == 1:
            col_offs = tl.arange(0, BLOCK_N)
            k_sort: tl.constexpr = BLOCK_N if BLOCK_N < K_OUT else K_OUT
            k_offs = tl.arange(0, k_sort)
            mask = (col_offs < score_stride) & (col_offs < valid_pools)
            ks_vals = tl.load(
                ks_flat_ptr + req_i64 * score_stride + col_offs, mask=mask, other=0.0
            )
            score_vals = (
                tl.load(
                    scores_ptr + row_i64 * score_stride + col_offs,
                    mask=mask,
                    other=0.0,
                )
                * ks_vals
            )
            score_vals = tl.where(mask, score_vals, float("-inf"))
            scratch = tl.zeros([4 * BLOCK_N], tl.float32)
            pairs = tl.zeros([2 * k_sort], tl.float32)
            pairs = tle.dsa.ascend.raw(
                "sort_1d_pack", score_vals, scratch, True, k_sort, 0, 0, out=pairs
            )
            vals = tl.zeros([k_sort], tl.float32)
            ids = tl.zeros([k_sort], tl.int32)
            vals, ids = tle.dsa.ascend.raw(
                "unpack_sort", pairs, k_sort, out=[vals, ids]
            )
            tl.store(
                out_ptr + row_i64 * keep_count + k_offs,
                tl.where(k_offs < valid_pools, ids, -1),
                mask=k_offs < keep_count,
            )
            if k_sort < K_OUT:
                neg1_k = tl.full((k_sort,), -1, tl.int32)
                for pad_c in tl.static_range(1, K_OUT // k_sort):
                    pad_col = pad_c * k_sort + k_offs
                    tl.store(
                        out_ptr + row_i64 * keep_count + pad_col,
                        neg1_k,
                        mask=pad_col < keep_count,
                    )
        else:
            chunk_offs = tl.arange(0, 2048)
            packed = tl.full([MAX_CHUNKS * 2 * K_OUT], float("-inf"), tl.float32)
            active_chunks = tl.minimum(
                MAX_CHUNKS, (tl.minimum(score_stride, valid_pools) + 2047) // 2048
            )
            for c_idx in tl.static_range(MAX_CHUNKS):
                base = c_idx * 2048
                if base < valid_pools and base < score_stride:
                    col_offs = base + chunk_offs
                    mask = (col_offs < score_stride) & (col_offs < valid_pools)
                    ks_vals = tl.load(
                        ks_flat_ptr + req_i64 * score_stride + col_offs,
                        mask=mask,
                        other=0.0,
                    )
                    score_vals = (
                        tl.load(
                            scores_ptr + row_i64 * score_stride + col_offs,
                            mask=mask,
                            other=0.0,
                        )
                        * ks_vals
                    )
                    score_vals = tl.where(mask, score_vals, float("-inf"))
                    scratch = tl.zeros([4 * 2048], tl.float32)
                    pairs = tl.zeros([2 * K_OUT], tl.float32)
                    pairs = tle.dsa.ascend.raw(
                        "sort_1d_pack",
                        score_vals,
                        scratch,
                        True,
                        K_OUT,
                        base,
                        0,
                        out=pairs,
                    )
                    packed = al.insert_slice(
                        packed, pairs, (c_idx * 2 * K_OUT,), (2 * K_OUT,), (1,)
                    )
            merged = tl.zeros([MAX_CHUNKS * 2 * K_OUT], tl.float32)
            consumed = tl.zeros([4], tl.int32)
            n1 = tl.where(active_chunks >= 2, K_OUT, 0)
            n2 = tl.where(active_chunks >= 3, K_OUT, 0) if MAX_CHUNKS >= 4 else 0
            n3 = tl.where(active_chunks >= 4, K_OUT, 0) if MAX_CHUNKS >= 4 else 0
            off2 = 2 * K_OUT if MAX_CHUNKS >= 4 else 0
            off3 = 3 * K_OUT if MAX_CHUNKS >= 4 else 0
            merged, consumed = tle.dsa.ascend.raw(
                "merge_exhaust_sort4",
                packed,
                active_chunks,
                0,
                K_OUT,
                off2,
                off3,
                K_OUT,
                n1,
                n2,
                n3,
                out=[merged, consumed],
            )
            top = al.extract_slice(merged, (0,), (2 * K_OUT,), (1,))
            vals = tl.zeros([K_OUT], tl.float32)
            ids = tl.zeros([K_OUT], tl.int32)
            vals, ids = tle.dsa.ascend.raw("unpack_sort", top, K_OUT, out=[vals, ids])
            tl.store(
                out_ptr + row_i64 * keep_count + out_offs,
                tl.where(out_offs < valid_pools, ids, -1),
                mask=out_offs < keep_count,
            )


@triton.jit(do_not_specialize=["num_reqs", "score_stride", "num_chunks"])
def _stage1_chunk_sort_tle(
    scores_ptr,
    ks_flat_ptr,
    ends_ptr,
    key_lens_ptr,
    stage_buf_ptr,
    num_reqs,
    score_stride,
    num_chunks,
    K_OUT: tl.constexpr,
):
    """Persistent load-balanced per-(row, 2048-chunk) fused ``KSFlat`` scaling + ``sort_1d_pack``."""
    core_id = tl.program_id(0)
    num_cores = tl.num_programs(0)
    chunk_offs = tl.arange(0, 2048)
    pair_offs = tl.arange(0, 2 * K_OUT)
    active_id = 0
    prev_end = 0
    for req_idx in range(0, num_reqs):
        req_end = tl.load(ends_ptr + req_idx)
        raw_k = tl.load(key_lens_ptr + req_idx)
        req_i64 = req_idx.to(tl.int64)
        for row_idx in range(prev_end, req_end):
            valid_pools = tl.maximum(raw_k - req_end + row_idx + 1, 0) >> 2
            v_cap = tl.minimum(score_stride, valid_pools)
            row_chunks = (v_cap + 2047) >> 11
            row_i64 = row_idx.to(tl.int64)
            for chunk_idx in range(0, row_chunks):
                if active_id % num_cores == core_id:
                    base = chunk_idx * 2048
                    col_offs = base + chunk_offs
                    mask = (col_offs < score_stride) & (col_offs < valid_pools)
                    ks_vals = tl.load(
                        ks_flat_ptr + req_i64 * score_stride + col_offs,
                        mask=mask,
                        other=0.0,
                    )
                    score_vals = (
                        tl.load(
                            scores_ptr + row_i64 * score_stride + col_offs,
                            mask=mask,
                            other=0.0,
                        )
                        * ks_vals
                    )
                    score_vals = tl.where(mask, score_vals, float("-inf"))
                    scratch = tl.zeros([4 * 2048], tl.float32)
                    pairs = tl.zeros([2 * K_OUT], tl.float32)
                    pairs = tle.dsa.ascend.raw(
                        "sort_1d_pack",
                        score_vals,
                        scratch,
                        True,
                        K_OUT,
                        base,
                        0,
                        out=pairs,
                    )
                    tl.store(
                        stage_buf_ptr
                        + (row_i64 * num_chunks + chunk_idx) * (2 * K_OUT)
                        + pair_offs,
                        pairs,
                    )
                active_id += 1
        prev_end = req_end


@triton.jit(
    do_not_specialize=[
        "num_reqs",
        "score_stride",
        "in_chunks",
        "out_chunks",
        "span",
        "keep_count",
        "total_tasks",
    ]
)
def _merge_tree_step_tle(
    in_buf_ptr,
    ends_ptr,
    key_lens_ptr,
    out_buf_ptr,
    out_ids_ptr,
    num_reqs,
    score_stride,
    in_chunks,
    out_chunks,
    span,
    keep_count,
    total_tasks,
    K_OUT: tl.constexpr,
    FANIN: tl.constexpr,
    IS_FINAL: tl.constexpr,
):
    """Persistent tree reduction step merging up to ``FANIN`` (2 or 4) sorted ``K_OUT`` lists."""
    core_id = tl.program_id(0)
    num_cores = tl.num_programs(0)
    pair_offs = tl.arange(0, 2 * K_OUT)
    out_offs = tl.arange(0, K_OUT)
    neg1_out = tl.full((K_OUT,), -1, tl.int32)
    cur_req = 0
    cur_req_end = tl.load(ends_ptr)

    for task_id in range(core_id, total_tasks, num_cores):
        row_idx = task_id // out_chunks
        out_c = task_id % out_chunks
        cur_req, cur_req_end = _advance_row_cursor(
            ends_ptr, row_idx, num_reqs, cur_req, cur_req_end
        )
        valid_pools = (
            tl.maximum(tl.load(key_lens_ptr + cur_req) - cur_req_end + row_idx + 1, 0)
            >> 2
        )
        v_cap = tl.minimum(score_stride, valid_pools)
        active_in = tl.minimum(in_chunks, (v_cap + span - 1) // span)
        in_base = out_c * FANIN
        row_i64 = row_idx.to(tl.int64)
        if v_cap <= 0:
            if IS_FINAL:
                tl.store(
                    out_ids_ptr + row_i64 * keep_count + out_offs,
                    neg1_out,
                    mask=out_offs < keep_count,
                )
        elif in_base < active_in:
            ways = tl.minimum(FANIN, active_in - in_base)
            packed = tl.full([FANIN * 2 * K_OUT], float("-inf"), tl.float32)
            for j_idx in tl.static_range(FANIN):
                if j_idx < ways:
                    chunk_pairs = tl.load(
                        in_buf_ptr
                        + (row_i64 * in_chunks + in_base + j_idx) * (2 * K_OUT)
                        + pair_offs
                    )
                    packed = al.insert_slice(
                        packed, chunk_pairs, (j_idx * 2 * K_OUT,), (2 * K_OUT,), (1,)
                    )
            merged = tl.zeros([FANIN * 2 * K_OUT], tl.float32)
            consumed = tl.zeros([4], tl.int32)
            n1 = tl.where(ways >= 2, K_OUT, 0)
            n2 = tl.where(ways >= 3, K_OUT, 0) if FANIN >= 4 else 0
            n3 = tl.where(ways >= 4, K_OUT, 0) if FANIN >= 4 else 0
            off2 = 2 * K_OUT if FANIN >= 4 else 0
            off3 = 3 * K_OUT if FANIN >= 4 else 0
            merged, consumed = tle.dsa.ascend.raw(
                "merge_exhaust_sort4",
                packed,
                ways,
                0,
                K_OUT,
                off2,
                off3,
                K_OUT,
                n1,
                n2,
                n3,
                out=[merged, consumed],
            )
            top = al.extract_slice(merged, (0,), (2 * K_OUT,), (1,))
            if not IS_FINAL:
                tl.store(
                    out_buf_ptr
                    + (row_i64 * out_chunks + out_c) * (2 * K_OUT)
                    + pair_offs,
                    top,
                )
            else:
                vals = tl.zeros([K_OUT], tl.float32)
                ids = tl.zeros([K_OUT], tl.int32)
                vals, ids = tle.dsa.ascend.raw(
                    "unpack_sort", top, K_OUT, out=[vals, ids]
                )
                tl.store(
                    out_ids_ptr + row_i64 * keep_count + out_offs,
                    tl.where(out_offs < valid_pools, ids, -1),
                    mask=out_offs < keep_count,
                )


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
    """Ascend v0/v1/v2 Quant LightningIndexer entry registered in backend._ascend.ops.

    Returns ``(topk_indices, empty_values)`` guaranteeing the exact TopK
    compressed-pool (or expanded-token) multiset per query row with ``-1``
    padding for invalid slots; element ordering within the selected TopK set
    is unspecified across dispatch paths.
    """
    global _DUAL_CUBE_WARNED
    use_device_meta = (
        actual_seq_lengths_key is not None
        and isinstance(actual_seq_lengths_key, torch.Tensor)
        and actual_seq_lengths_key.numel() > 16
    )
    version, actual_seq_lengths_query, max_k, host_lens = (
        _validate_quant_lightning_indexer_inputs(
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
            validate_host_meta=not use_device_meta,
            return_key_lens=not use_device_meta,
        )
    )
    t, heads = query.shape[0], query.shape[1]
    b = actual_seq_lengths_key.numel()
    out_width = sparse_count * 4 + 3 if expand_tokens else sparse_count
    out = torch.empty((t, 1, out_width), dtype=torch.int32, device=query.device)
    empty = torch.empty((0,), dtype=torch.float32, device=query.device)

    with torch.npu.device(query.device):
        if use_device_meta:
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
                COLLECT_ASCEND_META=True,
            )
            host_meta.copy_(dev_meta)
            meta_vals = host_meta.tolist()
            _raise_if_meta_invalid(meta_vals[0])
            max_k = meta_vals[1]
            groups8 = meta_vals[2]
            groups4 = meta_vals[3]
            groups2 = meta_vals[4]
            max_local_q = meta_vals[5]
            uniform_pages = bool(meta_vals[6])
            work_pages8 = meta_vals[7]
            work_pages4 = meta_vals[8]
            work_pages2 = meta_vals[9]
            work_pages1 = meta_vals[10]
            active_vec_chunks = meta_vals[11]
            use_meta_flags = meta_vals[12]
            use_meta8 = bool((use_meta_flags >> 2) & 1)
            use_meta4 = bool((use_meta_flags >> 1) & 1)
            use_meta2 = bool(use_meta_flags & 1)
        else:
            local_lens, key_lens = host_lens
            active_pairs = [
                (ln, max(k, 0) // 4) for ln, k in zip(local_lens, key_lens) if ln > 0
            ]
            max_local_q = max((ln for ln, _ in active_pairs), default=0)
            n_act = len(active_pairs)
            use_meta8 = n_act > 1 and any(ln % 8 != 0 for ln, _ in active_pairs)
            use_meta4 = n_act > 1 and any(ln % 4 != 0 for ln, _ in active_pairs)
            use_meta2 = n_act > 1 and any(ln % 2 != 0 for ln, _ in active_pairs)
            groups8 = sum(triton.cdiv(ln, 8) for ln, _ in active_pairs)
            groups4 = sum(triton.cdiv(ln, 4) for ln, _ in active_pairs)
            groups2 = sum(triton.cdiv(ln, 2) for ln, _ in active_pairs)
            req_pages = [triton.cdiv(pk, 128) for _, pk in active_pairs]
            uniform_pages = len(set(req_pages)) <= 1
            work_pages8 = sum(
                rp * triton.cdiv(ln, 8) for (ln, _), rp in zip(active_pairs, req_pages)
            )
            work_pages4 = sum(
                rp * triton.cdiv(ln, 4) for (ln, _), rp in zip(active_pairs, req_pages)
            )
            work_pages2 = sum(
                rp * triton.cdiv(ln, 2) for (ln, _), rp in zip(active_pairs, req_pages)
            )
            work_pages1 = sum(rp * ln for (ln, _), rp in zip(active_pairs, req_pages))
            active_vec_chunks = sum(
                triton.cdiv(pk, 2048) * ln for ln, pk in active_pairs if pk > 0
            )

        if t == 0:
            return out, empty
        if max_k == 0 and not expand_tokens:
            out.fill_(-1)
            return out, empty

        if query.stride(2) != 1 or query.stride(1) != 128 or query.stride(0) % 32:
            query = query.contiguous()
        if key.stride(3) != 1 or key.stride(1) != 128 or key.stride(0) % 32:
            key = key.contiguous()
        if weights.stride(1) != 1 or (weights.stride(0) * 2) % 32:
            weights = weights.contiguous()
        if (
            query_dequant_scale.stride(1) != 1
            or (query_dequant_scale.stride(0) * 2) % 32
        ):
            query_dequant_scale = query_dequant_scale.contiguous()
        if key_dequant_scale.stride(1) != 1 or (key_dequant_scale.stride(0) * 2) % 32:
            key_dequant_scale = key_dequant_scale.contiguous()

        use_tle = version != "v0"
        dual_cube = False
        if use_tle and not expand_tokens:
            if _dual_cube_available():
                dual_cube = True
                _init_ascend_tle(custom_cube=True)
            elif not _DUAL_CUBE_WARNED:
                _DUAL_CUBE_WARNED = True
                logger.warning(
                    "Ascend Dual-Cube fast path requires Ascend910B with CANN "
                    "ccec and llvm-link; falling back to the pure-Triton path."
                )

        n = max(128, triton.cdiv(max_k, 128) * 128)
        properties = triton.runtime.driver.active.utils.get_device_properties(
            query.device.index or 0
        )
        cube_cores = properties["num_aicore"]
        vec_cores = properties.get("num_vectorcore", cube_cores * 2)

        # Ascend v1/v2 fast path: generalized H in {32, 64} Disjoint-L0C Dual-Cube (EVENT_ID4..7)
        # works identically under both TRITON_ALL_BLOCKS_PARALLEL=1 and =0.
        if dual_cube:
            if query.stride() != (heads * 128, 128, 1):
                query = query.contiguous()
            if heads == 32:
                rph = 4
                g_rows = 8
                use_meta = use_meta8
                groups = groups8 if use_meta else triton.cdiv(t, 8)
                active_work_pages = work_pages8
            else:
                rph = 2
                g_rows = 4
                use_meta = use_meta4
                groups = groups4 if use_meta else triton.cdiv(t, 4)
                active_work_pages = work_pages4
            k_out = max(128, triton.next_power_of_2(sparse_count))
            aligned_k_tle = (k_out <= 512) and (sparse_count % 8 == 0)
            max_chunks = 1 if n <= 2048 else (2 if n <= 4096 else 4)
            sel_block = max(128, triton.next_power_of_2(n)) if max_chunks == 1 else 2048
            use_fused_mix = aligned_k_tle and n <= 8192 and groups >= 4
            scores = torch.empty((t, n), device=query.device, dtype=torch.float32)
            marker = _get_marker(query.device)

            if use_fused_mix:
                balanced_1b = (
                    b == 1 and groups > cube_cores and (groups % cube_cores != 0)
                )
                if balanced_1b:
                    bal_g = triton.cdiv((t + cube_cores - 1) // cube_cores, g_rows)
                    wpair_groups = cube_cores * bal_g
                    cores = cube_cores
                else:
                    bal_g = groups
                    wpair_groups = groups
                    cores = min(groups, cube_cores)
                wpair = torch.empty(
                    (wpair_groups * 2, rph, 128),
                    device=query.device,
                    dtype=torch.float16,
                )
                _fused_mix_cube_select_kernel[(cores,)](
                    query,
                    key,
                    weights,
                    query_dequant_scale,
                    wpair,
                    key_dequant_scale,
                    actual_seq_lengths_query,
                    actual_seq_lengths_key,
                    block_table,
                    scores,
                    out,
                    marker,
                    b,
                    n,
                    n // 128,
                    block_table.stride(0),
                    key.stride(0),
                    *weights.stride(),
                    *query_dequant_scale.stride(),
                    key_dequant_scale.stride(0),
                    key_dequant_scale.stride(1),
                    t,
                    bal_g,
                    sparse_count,
                    NUM_HEADS=heads,
                    K_OUT=k_out,
                    BLOCK_N=sel_block,
                    MAX_CHUNKS=max_chunks,
                    USE_META=use_meta,
                    SINGLE_BATCH=(b == 1),
                    BALANCED_1B=balanced_1b,
                    use_bytecode=True,
                    disable_auto_inject_block_sync=True,
                    enable_auto_bind_sub_block=False,
                    enable_ubuf_saving=True,
                    multibuffer=False,
                )
                return out, empty

            total_pages = n // 128
            wq_blocks = groups if use_meta else groups * 2
            ks_blocks = b * total_pages
            total_prep_tasks = wq_blocks + ks_blocks
            prep_cores = max(1, min(total_prep_tasks, vec_cores))
            wpair = torch.empty(
                (groups * 2, rph, 128), device=query.device, dtype=torch.float16
            )
            ks_flat = torch.empty((b, n), device=query.device, dtype=torch.float32)

            _prep_wq_and_ks_kernel[(prep_cores,)](
                weights,
                query_dequant_scale,
                wpair,
                key_dequant_scale,
                actual_seq_lengths_query,
                actual_seq_lengths_key,
                block_table,
                ks_flat,
                t,
                b,
                n,
                *weights.stride(),
                *query_dequant_scale.stride(),
                block_table.stride(0),
                key_dequant_scale.stride(0),
                key_dequant_scale.stride(1),
                wq_blocks,
                total_prep_tasks,
                NUM_HEADS=heads,
                USE_META=use_meta,
            )

            if uniform_pages and groups <= cube_cores:
                splits = min(max(1, cube_cores // max(1, groups)), total_pages)
                page_chunk = max(1, triton.cdiv(total_pages, splits))
            elif active_work_pages <= cube_cores * 8:
                page_chunk = max(1, triton.cdiv(active_work_pages, cube_cores))
            else:
                page_chunk = max(
                    8, min(32, triton.cdiv(active_work_pages, cube_cores * 4))
                )
            active_chunks_cube = (
                groups * triton.cdiv(total_pages, page_chunk)
                if uniform_pages
                else max(groups, triton.cdiv(active_work_pages, page_chunk))
            )
            split_cores = max(1, min(active_chunks_cube, cube_cores))
            _pure_aic_score_kernel[(split_cores,)](
                query,
                key,
                wpair,
                actual_seq_lengths_query,
                actual_seq_lengths_key,
                block_table,
                scores,
                marker,
                b,
                n,
                block_table.stride(0),
                key.stride(0),
                page_chunk,
                NUM_HEADS=heads,
                use_bytecode=True,
                enable_auto_bind_sub_block=False,
                multibuffer=False,
            )
            if aligned_k_tle and n <= 8192:
                sel_cores = max(1, min(t, vec_cores))
                _scale_and_select_tle[(sel_cores,)](
                    scores,
                    ks_flat,
                    actual_seq_lengths_query,
                    actual_seq_lengths_key,
                    out,
                    t,
                    b,
                    n,
                    sparse_count,
                    K_OUT=k_out,
                    BLOCK_N=sel_block,
                    MAX_CHUNKS=max_chunks,
                    use_bytecode=True,
                    enable_auto_bind_sub_block=False,
                    enable_ubuf_saving=True,
                )
                return out, empty

            if sparse_count % 8 == 0 and k_out <= 2048:
                fanin = 2 if k_out >= 1024 else 4
                num_chunks = triton.cdiv(n, 2048)
                stage1_cores = max(1, min(active_vec_chunks, vec_cores))
                buf_a = torch.empty(
                    (t, num_chunks, 2 * k_out),
                    dtype=torch.float32,
                    device=query.device,
                )
                buf_b = torch.empty(
                    (t, max(1, triton.cdiv(num_chunks, fanin)), 2 * k_out),
                    dtype=torch.float32,
                    device=query.device,
                )
                _stage1_chunk_sort_tle[(stage1_cores,)](
                    scores,
                    ks_flat,
                    actual_seq_lengths_query,
                    actual_seq_lengths_key,
                    buf_a,
                    b,
                    n,
                    num_chunks,
                    K_OUT=k_out,
                    use_bytecode=True,
                    enable_auto_bind_sub_block=False,
                    enable_ubuf_saving=True,
                )
                cur_buf, nxt_buf, cur_c, span = buf_a, buf_b, num_chunks, 2048
                while True:
                    out_c = triton.cdiv(cur_c, fanin)
                    is_final = out_c == 1
                    merge_tasks = t * out_c
                    merge_cores = max(1, min(merge_tasks, vec_cores))
                    _merge_tree_step_tle[(merge_cores,)](
                        cur_buf,
                        actual_seq_lengths_query,
                        actual_seq_lengths_key,
                        nxt_buf,
                        out,
                        b,
                        n,
                        cur_c,
                        out_c,
                        span,
                        sparse_count,
                        merge_tasks,
                        K_OUT=k_out,
                        FANIN=fanin,
                        IS_FINAL=is_final,
                        use_bytecode=True,
                        enable_auto_bind_sub_block=False,
                        enable_ubuf_saving=True,
                    )
                    if is_final:
                        break
                    cur_buf, nxt_buf, cur_c, span = (
                        nxt_buf,
                        cur_buf,
                        out_c,
                        span * fanin,
                    )
                return out, empty

            scale_tasks = t * total_pages
            scale_cores = max(1, min(scale_tasks, vec_cores))
            _scale_scores_aiv[(scale_cores,)](
                scores,
                ks_flat,
                actual_seq_lengths_query,
                actual_seq_lengths_key,
                b,
                n,
                total_pages,
                scale_tasks,
            )
            select_topk_sorted(
                scores,
                actual_seq_lengths_query,
                actual_seq_lengths_key,
                out,
                b,
                sparse_count,
                expand_tokens=expand_tokens,
            )
            return out, empty

        # TLE-free v0 (or expand_tokens=True / non-910B fallback):
        # active-chunk packed Cube scoring + pure-Triton radix TopK.
        if query.stride() != (heads * 128, 128, 1):
            query = query.contiguous()
        scores = torch.empty((t, n), device=query.device, dtype=torch.float32)
        max_q_eff = max_local_q if max_local_q > 0 else 1
        if heads == 32:
            if max_q_eff == 1:
                q_tile_v0, groups_v0, active_work_pages = 1, t, work_pages1
            elif max_q_eff <= 2:
                q_tile_v0 = 2
                groups_v0 = groups2 if use_meta2 else triton.cdiv(t, 2)
                active_work_pages = work_pages2
            elif max_q_eff <= 4:
                q_tile_v0 = 4
                groups_v0 = groups4 if use_meta4 else triton.cdiv(t, 4)
                active_work_pages = work_pages4
            else:
                q_tile_v0 = 8
                groups_v0 = groups8 if use_meta8 else triton.cdiv(t, 8)
                active_work_pages = work_pages8
        else:
            if max_q_eff == 1:
                q_tile_v0, groups_v0, active_work_pages = 1, t, work_pages1
            elif max_q_eff <= 2:
                q_tile_v0 = 2
                groups_v0 = groups2 if use_meta2 else triton.cdiv(t, 2)
                active_work_pages = work_pages2
            else:
                q_tile_v0 = 4
                groups_v0 = groups4 if use_meta4 else triton.cdiv(t, 4)
                active_work_pages = work_pages4
        total_pages = n // 128
        if active_work_pages > 0:
            if uniform_pages and groups_v0 <= cube_cores:
                splits = min(max(1, cube_cores // max(1, groups_v0)), total_pages)
                page_chunk = max(1, triton.cdiv(total_pages, splits))
            elif active_work_pages <= cube_cores * 8:
                page_chunk = max(1, triton.cdiv(active_work_pages, cube_cores))
            else:
                page_chunk = max(
                    8, min(32, triton.cdiv(active_work_pages, cube_cores * 4))
                )
            active_chunks_v0 = (
                groups_v0 * triton.cdiv(total_pages, page_chunk)
                if uniform_pages
                else max(groups_v0, triton.cdiv(active_work_pages, page_chunk))
            )
            split_cores = max(1, min(active_chunks_v0, cube_cores))
            _score_packed[(split_cores,)](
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
                block_table.stride(0),
                *weights.stride(),
                *query_dequant_scale.stride(),
                key.stride(0),
                key.stride(1),
                key.stride(3),
                key_dequant_scale.stride(0),
                key_dequant_scale.stride(1),
                page_chunk,
                NUM_HEADS=heads,
                QUERY_TILE=q_tile_v0,
            )

        select_topk_sorted(
            scores,
            actual_seq_lengths_query,
            actual_seq_lengths_key,
            out,
            b,
            sparse_count,
            expand_tokens=expand_tokens,
        )
        return out, empty
