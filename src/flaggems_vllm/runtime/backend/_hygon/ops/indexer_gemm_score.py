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

"""Hygon DCU v0/v1/v2 optimized GLM lightning indexer GEMM scorer.

The version switch (``GET_FLAGGEMS_VERSION``) is evaluated on every call:
- ``v0``: pure-Triton Hygon DCU path with zero operator TLE calls (includes
  single-kernel K-stationary IEEE FP32 GEMM, flat M-chunk mixed/small GEMM,
  causal tile skipping, L2 streaming stores, and persistent matvec).
- ``v1``: adds Hygon TLE ``tle.extract_tile`` half-channel splitting on the
  persistent matvec path.
- ``v2``: reuses the ``v1`` computation path identically.
"""

from __future__ import annotations

import importlib
import logging
import os
import threading
from functools import lru_cache

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)


@lru_cache(None)
def _hygon_num_sms(device_index: int) -> int:
    """Query and cache DCU SM count once per device index."""
    return int(torch.cuda.get_device_properties(device_index).multi_processor_count)


@triton.jit
def _paged_k_coords(
    block_table_ptr,
    req_idx,
    pool_start,
    pool_offs,
    key_valid_mask,
    num_cache_blocks,
    block_table_stride_req,
    max_pool_len,
    req_pool_len,
    PAGE_SIZE: tl.constexpr,
    BLOCK_N: tl.constexpr,
    PAGE_COVERS_BLOCK_N: tl.constexpr,
):
    """Resolve logical pool indices to clamped (physical_block, page_offset) coordinates."""
    if PAGE_COVERS_BLOCK_N:
        # At most two pages span BLOCK_N when PAGE_SIZE >= BLOCK_N; avoid vector div/mod.
        first_page_idx = pool_start // PAGE_SIZE
        first_page_offset = pool_start % PAGE_SIZE
        split_offset = PAGE_SIZE - first_page_offset
        first_block = tl.minimum(
            tl.maximum(
                tl.load(
                    block_table_ptr + req_idx * block_table_stride_req + first_page_idx
                ).to(tl.int64),
                0,
            ),
            num_cache_blocks - 1,
        )
        has_second_page = (
            (split_offset < BLOCK_N)
            & ((pool_start + split_offset) < req_pool_len)
            & ((pool_start + split_offset) < max_pool_len)
        )
        second_block = tl.minimum(
            tl.maximum(
                tl.load(
                    block_table_ptr
                    + req_idx * block_table_stride_req
                    + (first_page_idx + 1),
                    mask=has_second_page,
                    other=0,
                ).to(tl.int64),
                0,
            ),
            num_cache_blocks - 1,
        )
        tile_lane = tl.arange(0, BLOCK_N)
        in_first_page = tile_lane < split_offset
        phys_block = tl.where(in_first_page, first_block, second_block)
        page_offset = tl.where(
            in_first_page, first_page_offset + tile_lane, tile_lane - split_offset
        )
        return phys_block, page_offset
    phys_block = tl.load(
        block_table_ptr + req_idx * block_table_stride_req + (pool_offs // PAGE_SIZE),
        mask=key_valid_mask,
        other=0,
    ).to(tl.int64)
    return tl.minimum(tl.maximum(phys_block, 0), num_cache_blocks - 1), (
        pool_offs % PAGE_SIZE
    )


@triton.jit
def _find_req(cum_query_lens_ptr, num_reqs, global_token_idx):
    """Binary search the first request index whose cumulative end exceeds global_token_idx."""
    low_req = 0
    high_req = num_reqs
    while low_req < high_req:
        mid_req = (low_req + high_req) >> 1
        if tl.load(cum_query_lens_ptr + mid_req).to(tl.int32) <= global_token_idx:
            low_req = mid_req + 1
        else:
            high_req = mid_req
    return low_req


@triton.jit(do_not_specialize=["num_elems"])
def _reduce_minmax_i32_kernel(
    input_ptr, output_ptr, num_elems, BLOCK_SIZE: tl.constexpr
):
    """Compute (max, min) of a 1D integer tensor on device without torch compute ops."""
    lane_offs = tl.arange(0, BLOCK_SIZE)
    max_acc = tl.full((BLOCK_SIZE,), -2147483648, tl.int32)
    min_acc = tl.full((BLOCK_SIZE,), 2147483647, tl.int32)
    for elem_start in range(0, num_elems, BLOCK_SIZE):
        elem_idx = elem_start + lane_offs
        valid_mask = elem_idx < num_elems
        values = tl.load(input_ptr + elem_idx, mask=valid_mask, other=0).to(tl.int32)
        max_acc = tl.maximum(max_acc, tl.where(valid_mask, values, -2147483648))
        min_acc = tl.minimum(min_acc, tl.where(valid_mask, values, 2147483647))
    tl.store(output_ptr + 0, tl.max(max_acc, 0))
    tl.store(output_ptr + 1, tl.min(min_acc, 0))


@triton.jit(
    do_not_specialize=[
        "num_tokens",
        "max_pool_len",
        "num_reqs",
        "token_start",
        "num_cache_blocks",
        "cache_stride_block",
        "cache_stride_offset",
        "cache_stride_dim",
        "block_table_stride_req",
    ]
)
def _chunked_k_score_hcu(
    qbar_ptr,
    cache_ptr,
    cum_query_lens_ptr,
    seq_lens_ptr,
    block_table_ptr,
    positions_ptr,
    scores_ptr,
    num_tokens,
    max_pool_len,
    num_reqs,
    token_start,
    num_cache_blocks,
    cache_stride_block,
    cache_stride_offset,
    cache_stride_dim,
    block_table_stride_req,
    HEAD_DIM: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    PAGE_COVERS_BLOCK_N: tl.constexpr,
    CACHE_ALIGN_ELEMS: tl.constexpr,
):
    """Pure-Triton chunked-K Hygon scorer for wide channel dimensions (head_dim_pad > 1024)."""
    num_pool_tiles = tl.cdiv(max_pool_len, BLOCK_N)
    last_req_end = tl.load(cum_query_lens_ptr + (num_reqs - 1)).to(tl.int32)
    neg_inf = tl.full((BLOCK_N,), float("-inf"), tl.float32)

    for task_idx in range(
        tl.program_id(0), num_tokens * num_pool_tiles, tl.num_programs(0)
    ):
        row_idx = task_idx // num_pool_tiles
        pool_start = (task_idx % num_pool_tiles) * BLOCK_N
        pool_offs = pool_start + tl.arange(0, BLOCK_N)
        pool_mask = pool_offs < max_pool_len
        global_token_idx = row_idx + token_start
        if global_token_idx >= last_req_end:
            tl.store(
                scores_ptr + row_idx.to(tl.int64) * max_pool_len + pool_offs,
                neg_inf,
                mask=pool_mask,
            )
        else:
            req_idx = tl.minimum(
                _find_req(cum_query_lens_ptr, num_reqs, global_token_idx), num_reqs - 1
            )
            req_pool_len = tl.load(seq_lens_ptr + req_idx).to(tl.int32)
            visible_len = tl.minimum(
                (tl.load(positions_ptr + global_token_idx).to(tl.int32) + 1) // 4,
                req_pool_len,
            )
            if pool_start >= visible_len:
                tl.store(
                    scores_ptr + row_idx.to(tl.int64) * max_pool_len + pool_offs,
                    neg_inf,
                    mask=pool_mask,
                )
            else:
                key_valid_mask = pool_mask & (pool_offs < visible_len)
                phys_block, page_offset = _paged_k_coords(
                    block_table_ptr,
                    req_idx,
                    pool_start,
                    pool_offs,
                    key_valid_mask,
                    num_cache_blocks,
                    block_table_stride_req,
                    max_pool_len,
                    visible_len,
                    PAGE_SIZE,
                    BLOCK_N,
                    PAGE_COVERS_BLOCK_N,
                )
                if CACHE_ALIGN_ELEMS > 1:
                    cache_row_base = (
                        cache_ptr
                        + (
                            phys_block[:, None]
                            * (cache_stride_block // CACHE_ALIGN_ELEMS)
                            + page_offset[:, None].to(tl.int64)
                            * (cache_stride_offset // CACHE_ALIGN_ELEMS)
                        )
                        * CACHE_ALIGN_ELEMS
                    )
                else:
                    cache_row_base = (
                        cache_ptr
                        + phys_block[:, None] * cache_stride_block
                        + page_offset[:, None].to(tl.int64) * cache_stride_offset
                    )
                qbar_row_base = qbar_ptr + row_idx.to(tl.int64) * HEAD_DIM
                score_acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
                for dim_start in range(0, HEAD_DIM, BLOCK_K):
                    dim_offs = dim_start + tl.arange(0, BLOCK_K)
                    dim_mask = dim_offs < HEAD_DIM
                    cache_dim_offs = (
                        dim_offs[None, :]
                        if CACHE_ALIGN_ELEMS >= 1
                        else dim_offs[None, :].to(tl.int64) * cache_stride_dim
                    )
                    q_chunk = tl.load(
                        qbar_row_base + dim_offs, mask=dim_mask, other=0.0
                    )
                    k_chunk = tl.load(
                        cache_row_base + cache_dim_offs,
                        mask=key_valid_mask[:, None] & dim_mask[None, :],
                        other=0.0,
                    ).to(tl.float32)
                    score_acc += tl.sum(k_chunk * q_chunk[None, :], axis=1)
                tl.store(
                    scores_ptr + row_idx.to(tl.int64) * max_pool_len + pool_offs,
                    tl.where(key_valid_mask, score_acc, float("-inf")),
                    mask=pool_mask,
                )


def _launch_chunked_k_score_hcu(
    qbar: torch.Tensor,
    cache: torch.Tensor,
    cum_query_lens: torch.Tensor,
    seq_lens: torch.Tensor,
    block_table: torch.Tensor,
    positions: torch.Tensor,
    token_start: int,
    num_tokens: int,
    head_dim: int,
    max_pool_len: int,
    num_reqs: int,
    num_sms: int,
) -> torch.Tensor:
    """Launch the chunked-K pure-Triton Hygon scorer for wide channels."""
    scores = torch.empty(
        (num_tokens, max_pool_len), dtype=torch.float32, device=qbar.device
    )
    page_size = cache.shape[1]
    block_n = 16
    block_k = 128
    num_pool_tiles = (max_pool_len + block_n - 1) // block_n
    total_tasks = num_tokens * num_pool_tiles
    num_programs = min(total_tasks, max(1, 8 * num_sms))
    cache_stride_block = cache.stride(0)
    cache_stride_offset = cache.stride(1)
    cache_stride_dim = cache.stride(3)
    cache_align_elems = (
        8
        if (
            cache_stride_dim == 1
            and cache_stride_block % 8 == 0
            and cache_stride_offset % 8 == 0
        )
        else (1 if cache_stride_dim == 1 else 0)
    )
    _chunked_k_score_hcu[(num_programs,)](
        qbar,
        cache,
        cum_query_lens,
        seq_lens,
        block_table,
        positions,
        scores,
        num_tokens,
        max_pool_len,
        num_reqs,
        token_start,
        cache.shape[0],
        cache_stride_block,
        cache_stride_offset,
        cache_stride_dim,
        block_table.stride(0),
        head_dim,
        page_size,
        block_n,
        block_k,
        page_size >= block_n,
        cache_align_elems,
        num_warps=4,
        num_stages=1,
    )
    return scores


def _resolve_pool_bounds(seq_lens: torch.Tensor, num_reqs: int) -> tuple[int, int]:
    """Compute (max_pool_len, min_pool_len) from 1D seq_lens without torch compute ops."""
    if num_reqs == 0:
        return 0, 0
    if num_reqs == 1:
        pool_len = int(seq_lens.item())
        return pool_len, pool_len
    if num_reqs <= 64:
        lens_list = seq_lens.tolist()
        return max(lens_list), min(lens_list)
    minmax_buf = torch.empty((2,), dtype=torch.int32, device=seq_lens.device)
    contiguous_lens = seq_lens if seq_lens.is_contiguous() else seq_lens.contiguous()
    _reduce_minmax_i32_kernel[(1,)](contiguous_lens, minmax_buf, num_reqs, 1024)
    max_pool_len, min_pool_len = minmax_buf.tolist()
    return int(max_pool_len), int(min_pool_len)


def _validate_indexer_gemm_score_inputs(
    qbar: torch.Tensor,
    cache: torch.Tensor,
    cum_query_lens: torch.Tensor,
    seq_lens: torch.Tensor,
    block_table: torch.Tensor,
    positions: torch.Tensor,
    token_start: int,
    max_pool_len: int | None = None,
) -> tuple[str, int, int, int, int]:
    """Validate ABI, dtypes, shapes, devices, and metadata bounds."""
    version = os.environ.get("GET_FLAGGEMS_VERSION", "v1")
    if version not in ("v0", "v1", "v2"):
        raise ValueError("GET_FLAGGEMS_VERSION must be v0, v1 or v2")
    if qbar.ndim != 2 or qbar.dtype != torch.float32:
        raise ValueError("qbar must be FP32 [T,D], with head weighting already applied")
    if cache.ndim != 4 or cache.shape[2] != 1 or cache.dtype != torch.bfloat16:
        raise ValueError("cache must be BF16 [blocks,page,1,D]")
    if qbar.shape[1] != cache.shape[3] or qbar.shape[1] < 1 or cache.shape[1] < 1:
        raise ValueError("cache and qbar must have the same positive channel dimension")
    device = qbar.device
    if (
        cache.device != device
        or cum_query_lens.device != device
        or seq_lens.device != device
        or block_table.device != device
        or positions.device != device
    ):
        raise ValueError("all tensors must share a device")
    if device.type != "cuda":
        raise NotImplementedError("Hygon indexer_gemm_score requires a DCU/CUDA device")
    if (
        cum_query_lens.dtype not in (torch.int32, torch.int64)
        or seq_lens.dtype not in (torch.int32, torch.int64)
        or block_table.dtype not in (torch.int32, torch.int64)
        or positions.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError("metadata must be int32 or int64")
    num_reqs = cum_query_lens.numel()
    if (
        cum_query_lens.ndim != 1
        or seq_lens.ndim != 1
        or block_table.ndim != 2
        or positions.ndim != 1
        or seq_lens.numel() != num_reqs
        or block_table.shape[0] != num_reqs
    ):
        raise ValueError("metadata shape mismatch")
    num_tokens, head_dim = qbar.shape[0], qbar.shape[1]
    if (
        isinstance(token_start, bool)
        or not isinstance(token_start, int)
        or token_start < 0
        or positions.numel() < token_start + num_tokens
    ):
        raise ValueError("token_start must be nonnegative and covered by positions")
    if num_tokens and not num_reqs:
        raise ValueError("nonempty queries require request endpoints")
    if max_pool_len is None:
        resolved_max, resolved_min = _resolve_pool_bounds(seq_lens, num_reqs)
    else:
        if (
            isinstance(max_pool_len, bool)
            or not isinstance(max_pool_len, int)
            or max_pool_len < 0
        ):
            raise ValueError("max_pool_len must be a nonnegative integer")
        if num_reqs == 0 and max_pool_len != 0:
            raise ValueError("empty requests require max_pool_len == 0")
        resolved_max = max_pool_len
        resolved_min = 0
    if (
        resolved_max < 0
        or resolved_min < 0
        or (
            resolved_max > 0
            and block_table.shape[1]
            < (resolved_max + cache.shape[1] - 1) // cache.shape[1]
        )
    ):
        raise ValueError("negative pool length or incomplete page table")
    return version, num_tokens, head_dim, resolved_max, num_reqs


def _normalize_inputs(
    qbar: torch.Tensor,
    cache: torch.Tensor,
    cum_query_lens: torch.Tensor,
    seq_lens: torch.Tensor,
    block_table: torch.Tensor,
    positions: torch.Tensor,
) -> tuple[torch.Tensor, ...]:
    """Ensure contiguous layouts for small metadata/query inputs without copying cache."""
    qbar, cum_query_lens, seq_lens, positions = (
        tensor if tensor.is_contiguous() else tensor.contiguous()
        for tensor in (qbar, cum_query_lens, seq_lens, positions)
    )
    if block_table.stride(1) != 1:
        block_table = block_table.contiguous()
    if any(stride < 0 for stride in cache.stride()):
        cache = cache.contiguous()
    return qbar, cache, cum_query_lens, seq_lens, block_table, positions


_TLE_INIT_LOCK = threading.Lock()
_TLE_AVAILABLE: bool | None = None
tle = None


def _init_hcu_tle() -> bool:
    """Lazily initialize FlagTree TLE extension; return False to fall back to v0 if unavailable."""
    global tle, _TLE_AVAILABLE
    if _TLE_AVAILABLE is not None:
        return _TLE_AVAILABLE
    with _TLE_INIT_LOCK:
        if _TLE_AVAILABLE is not None:
            return _TLE_AVAILABLE
        try:
            tle_mod = importlib.import_module("triton.experimental.tle.language")
        except ImportError as exc:
            logger.warning(
                "Hygon TLE extension unavailable (%s); falling back to pure-Triton v0 path.",
                exc,
            )
            _TLE_AVAILABLE = False
            return False
        tle = tle_mod
        _TLE_AVAILABLE = True
        return True


@triton.jit
def _scan_vis_range(
    positions_ptr, seg_row_start, seg_row_end, token_start, req_pool_len
):
    """Compute exact (min_visible, max_visible) across [seg_row_start, seg_row_end)."""
    max_visible = 0
    min_visible = req_pool_len
    for row_start in range(seg_row_start, seg_row_end, 256):
        row_offs = row_start + tl.arange(0, 256)
        row_mask = row_offs < seg_row_end
        token_pos = tl.load(
            positions_ptr + (row_offs + token_start), mask=row_mask, other=-1
        ).to(tl.int32)
        visible_len = tl.minimum((token_pos + 1) // 4, req_pool_len)
        max_visible = tl.maximum(
            max_visible, tl.max(tl.where(row_mask, visible_len, 0), 0)
        )
        min_visible = tl.minimum(
            min_visible, tl.min(tl.where(row_mask, visible_len, req_pool_len), 0)
        )
    return min_visible, max_visible


@triton.jit
def _store_neginf_2d(
    scores_ptr,
    row_begin,
    row_end,
    scores_row_stride,
    pool_offs,
    pool_mask,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    STREAM_STORES: tl.constexpr,
):
    """Store -inf across rows [row_begin, row_end) and columns pool_offs."""
    for row_start in range(row_begin, row_end, BLOCK_M):
        row_offs = row_start + tl.arange(0, BLOCK_M)
        tl.store(
            scores_ptr + row_offs[:, None] * scores_row_stride + pool_offs[None, :],
            tl.full((BLOCK_M, BLOCK_N), float("-inf"), tl.float32),
            mask=(row_offs[:, None] < row_end) & pool_mask[None, :],
            eviction_policy="evict_first" if STREAM_STORES else "",
        )


@triton.jit
def _hcu_gemm_loop(
    qbar_ptr,
    positions_ptr,
    scores_ptr,
    k_tile_t,
    seg_row_start,
    seg_row_end,
    token_start,
    req_pool_len,
    max_pool_len,
    scores_row_stride,
    pool_start,
    pool_offs,
    pool_mask,
    dim_offs,
    min_visible,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    STREAM_STORES: tl.constexpr,
):
    """Run K-stationary IEEE FP32 matmul across rows [seg_row_start, seg_row_end) on Hygon."""
    all_visible = tl.minimum(pool_start + BLOCK_N, max_pool_len) <= min_visible
    for row_start in range(seg_row_start, seg_row_end, BLOCK_M):
        row_offs = row_start + tl.arange(0, BLOCK_M)
        row_mask = row_offs < seg_row_end
        q_tile = tl.load(
            qbar_ptr + row_offs[:, None] * HEAD_DIM + dim_offs[None, :],
            mask=row_mask[:, None] & (dim_offs[None, :] < HEAD_DIM),
            other=0.0,
            eviction_policy="evict_last" if STREAM_STORES else "",
        )
        score_tile = tl.dot(q_tile, k_tile_t, input_precision="ieee")
        if not all_visible:
            token_pos = tl.load(
                positions_ptr + (row_offs + token_start), mask=row_mask, other=-1
            ).to(tl.int32)
            visible_len = tl.minimum((token_pos + 1) // 4, req_pool_len)
            score_tile = tl.where(
                pool_offs[None, :] < visible_len[:, None], score_tile, float("-inf")
            )
        tl.store(
            scores_ptr + row_offs[:, None] * scores_row_stride + pool_offs[None, :],
            score_tile,
            mask=row_mask[:, None] & pool_mask[None, :],
            eviction_policy="evict_first" if STREAM_STORES else "",
        )


@triton.jit
def _hcu_score_seg(
    qbar_ptr,
    cache_ptr,
    seq_lens_ptr,
    block_table_ptr,
    positions_ptr,
    scores_ptr,
    req_idx,
    seg_row_start,
    seg_row_end,
    token_start,
    num_cache_blocks,
    cache_stride_block,
    cache_stride_offset,
    cache_stride_dim,
    block_table_stride_req,
    max_pool_len,
    scores_row_stride,
    pool_start,
    pool_offs,
    pool_mask,
    dim_offs,
    HEAD_DIM: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    PAGE_COVERS_BLOCK_N: tl.constexpr,
    CACHE_ALIGN_ELEMS: tl.constexpr,
    STREAM_STORES: tl.constexpr,
    FAST_DECODE: tl.constexpr,
):
    """Score one request segment [seg_row_start, seg_row_end) against pool tile [pool_start, pool_start+BLOCK_N)."""
    req_pool_len = tl.load(seq_lens_ptr + req_idx).to(tl.int32)
    if pool_start >= req_pool_len:
        _store_neginf_2d(
            scores_ptr,
            seg_row_start,
            seg_row_end,
            scores_row_stride,
            pool_offs,
            pool_mask,
            BLOCK_M,
            BLOCK_N,
            STREAM_STORES,
        )
    else:
        min_visible, max_visible = _scan_vis_range(
            positions_ptr, seg_row_start, seg_row_end, token_start, req_pool_len
        )
        if pool_start >= max_visible:
            _store_neginf_2d(
                scores_ptr,
                seg_row_start,
                seg_row_end,
                scores_row_stride,
                pool_offs,
                pool_mask,
                BLOCK_M,
                BLOCK_N,
                STREAM_STORES,
            )
        else:
            key_valid_mask = pool_mask & (pool_offs < req_pool_len)
            phys_block, page_offset = _paged_k_coords(
                block_table_ptr,
                req_idx,
                pool_start,
                pool_offs,
                key_valid_mask,
                num_cache_blocks,
                block_table_stride_req,
                max_pool_len,
                req_pool_len,
                PAGE_SIZE,
                BLOCK_N,
                PAGE_COVERS_BLOCK_N,
            )
            if CACHE_ALIGN_ELEMS > 1:
                cache_row_base = (
                    cache_ptr
                    + (
                        phys_block[:, None] * (cache_stride_block // CACHE_ALIGN_ELEMS)
                        + page_offset[:, None].to(tl.int64)
                        * (cache_stride_offset // CACHE_ALIGN_ELEMS)
                    )
                    * CACHE_ALIGN_ELEMS
                )
                k_tile = tl.load(
                    cache_row_base + dim_offs[None, :],
                    mask=key_valid_mask[:, None] & (dim_offs[None, :] < HEAD_DIM),
                    other=0.0,
                ).to(tl.float32)
            else:
                cache_dim_offs = (
                    dim_offs[None, :]
                    if CACHE_ALIGN_ELEMS == 1
                    else dim_offs[None, :].to(tl.int64) * cache_stride_dim
                )
                k_tile = tl.load(
                    cache_ptr
                    + phys_block[:, None] * cache_stride_block
                    + page_offset[:, None].to(tl.int64) * cache_stride_offset
                    + cache_dim_offs,
                    mask=key_valid_mask[:, None] & (dim_offs[None, :] < HEAD_DIM),
                    other=0.0,
                ).to(tl.float32)
            if FAST_DECODE:
                if seg_row_end - seg_row_start <= 4:
                    # Short decode segments in mixed batches avoid padded matrix multiply.
                    for row_idx in range(seg_row_start, seg_row_end):
                        q_vec = tl.load(
                            qbar_ptr + row_idx * HEAD_DIM + dim_offs,
                            mask=dim_offs < HEAD_DIM,
                            other=0.0,
                        )
                        dot_scores = tl.sum(k_tile * q_vec[None, :], axis=1)
                        row_visible_len = tl.minimum(
                            (
                                tl.load(positions_ptr + (row_idx + token_start)).to(
                                    tl.int32
                                )
                                + 1
                            )
                            // 4,
                            req_pool_len,
                        )
                        tl.store(
                            scores_ptr + row_idx * scores_row_stride + pool_offs,
                            tl.where(
                                pool_offs < row_visible_len, dot_scores, float("-inf")
                            ),
                            mask=pool_mask,
                        )
                else:
                    _hcu_gemm_loop(
                        qbar_ptr,
                        positions_ptr,
                        scores_ptr,
                        tl.trans(k_tile),
                        seg_row_start,
                        seg_row_end,
                        token_start,
                        req_pool_len,
                        max_pool_len,
                        scores_row_stride,
                        pool_start,
                        pool_offs,
                        pool_mask,
                        dim_offs,
                        min_visible,
                        HEAD_DIM,
                        BLOCK_M,
                        BLOCK_N,
                        STREAM_STORES,
                    )
            else:
                _hcu_gemm_loop(
                    qbar_ptr,
                    positions_ptr,
                    scores_ptr,
                    tl.trans(k_tile),
                    seg_row_start,
                    seg_row_end,
                    token_start,
                    req_pool_len,
                    max_pool_len,
                    scores_row_stride,
                    pool_start,
                    pool_offs,
                    pool_mask,
                    dim_offs,
                    min_visible,
                    HEAD_DIM,
                    BLOCK_M,
                    BLOCK_N,
                    STREAM_STORES,
                )


@triton.jit(
    do_not_specialize=[
        "num_tokens",
        "max_pool_len",
        "num_reqs",
        "token_start",
        "num_cache_blocks",
        "cache_stride_block",
        "cache_stride_offset",
        "cache_stride_dim",
        "num_m_splits",
        "block_table_stride_req",
    ]
)
def _gemm_hcu(
    qbar_ptr,
    cache_ptr,
    cum_query_lens_ptr,
    seq_lens_ptr,
    block_table_ptr,
    positions_ptr,
    scores_ptr,
    num_tokens,
    max_pool_len,
    num_reqs,
    token_start,
    num_cache_blocks,
    cache_stride_block,
    cache_stride_offset,
    cache_stride_dim,
    num_m_splits,
    block_table_stride_req,
    HEAD_DIM: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    HEAD_DIM_PAD: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    PAGE_COVERS_BLOCK_N: tl.constexpr,
    CACHE_ALIGN_ELEMS: tl.constexpr,
    POOL_ALIGN4: tl.constexpr,
):
    """K-stationary IEEE FP32 GEMM with causal tile skipping and L2 streaming stores on Hygon."""
    pool_tile_idx = tl.program_id(0)
    req_idx = tl.program_id(1)
    split_idx = tl.program_id(2)
    scores_row_stride = tl.multiple_of(max_pool_len, 4) if POOL_ALIGN4 else max_pool_len
    pool_start = pool_tile_idx * BLOCK_N
    pool_offs = pool_start + tl.arange(0, BLOCK_N)
    pool_mask = pool_offs < max_pool_len

    req_global_end = tl.load(cum_query_lens_ptr + req_idx).to(tl.int32)
    req_global_start = (
        0 if req_idx == 0 else tl.load(cum_query_lens_ptr + (req_idx - 1)).to(tl.int32)
    )
    req_row_start = tl.maximum(req_global_start - token_start, 0)
    req_row_end = tl.minimum(req_global_end - token_start, num_tokens)
    if req_idx == num_reqs - 1:
        # Fold padded trailing rows into the last request to avoid empty grid slices.
        pad_row_start = tl.maximum(req_global_end - token_start, 0)
        if pad_row_start < num_tokens:
            pad_rows_per_split = (
                tl.cdiv(tl.cdiv(num_tokens - pad_row_start, num_m_splits), BLOCK_M)
                * BLOCK_M
            )
            _store_neginf_2d(
                scores_ptr,
                pad_row_start + split_idx * pad_rows_per_split,
                tl.minimum(
                    pad_row_start + (split_idx + 1) * pad_rows_per_split, num_tokens
                ),
                scores_row_stride,
                pool_offs,
                pool_mask,
                BLOCK_M,
                BLOCK_N,
                True,
            )
    if req_row_start >= req_row_end:
        return
    rows_per_split = (
        tl.cdiv(tl.cdiv(req_row_end - req_row_start, num_m_splits), BLOCK_M) * BLOCK_M
    )
    seg_row_start = req_row_start + split_idx * rows_per_split
    seg_row_end = tl.minimum(
        req_row_start + (split_idx + 1) * rows_per_split, req_row_end
    )
    if seg_row_start >= seg_row_end:
        return
    dim_offs = tl.arange(0, HEAD_DIM_PAD)
    _hcu_score_seg(
        qbar_ptr,
        cache_ptr,
        seq_lens_ptr,
        block_table_ptr,
        positions_ptr,
        scores_ptr,
        req_idx,
        seg_row_start,
        seg_row_end,
        token_start,
        num_cache_blocks,
        cache_stride_block,
        cache_stride_offset,
        cache_stride_dim,
        block_table_stride_req,
        max_pool_len,
        scores_row_stride,
        pool_start,
        pool_offs,
        pool_mask,
        dim_offs,
        HEAD_DIM,
        PAGE_SIZE,
        BLOCK_M,
        BLOCK_N,
        PAGE_COVERS_BLOCK_N,
        CACHE_ALIGN_ELEMS,
        True,
        False,
    )


@triton.jit(
    do_not_specialize=[
        "num_tokens",
        "max_pool_len",
        "num_reqs",
        "token_start",
        "num_cache_blocks",
        "cache_stride_block",
        "cache_stride_offset",
        "cache_stride_dim",
        "m_chunk_size",
        "block_table_stride_req",
    ]
)
def _gemm_flat_hcu(
    qbar_ptr,
    cache_ptr,
    cum_query_lens_ptr,
    seq_lens_ptr,
    block_table_ptr,
    positions_ptr,
    scores_ptr,
    num_tokens,
    max_pool_len,
    num_reqs,
    token_start,
    num_cache_blocks,
    cache_stride_block,
    cache_stride_offset,
    cache_stride_dim,
    m_chunk_size,
    block_table_stride_req,
    HEAD_DIM: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    HEAD_DIM_PAD: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    PAGE_COVERS_BLOCK_N: tl.constexpr,
    CACHE_ALIGN_ELEMS: tl.constexpr,
    POOL_ALIGN4: tl.constexpr,
):
    """Flat M-chunk GEMM for small/mixed batches on Hygon with fast <=4-row decode path."""
    pool_tile_idx = tl.program_id(0)
    m_chunk_idx = tl.program_id(1)
    scores_row_stride = tl.multiple_of(max_pool_len, 4) if POOL_ALIGN4 else max_pool_len
    pool_start = pool_tile_idx * BLOCK_N
    pool_offs = pool_start + tl.arange(0, BLOCK_N)
    pool_mask = pool_offs < max_pool_len
    chunk_row_start = m_chunk_idx * m_chunk_size
    chunk_row_end = tl.minimum((m_chunk_idx + 1) * m_chunk_size, num_tokens)
    if chunk_row_start >= chunk_row_end:
        return
    req_idx = _find_req(cum_query_lens_ptr, num_reqs, chunk_row_start + token_start)
    dim_offs = tl.arange(0, HEAD_DIM_PAD)
    cur_row = chunk_row_start
    while cur_row < chunk_row_end:
        if req_idx >= num_reqs:
            _store_neginf_2d(
                scores_ptr,
                cur_row,
                chunk_row_end,
                scores_row_stride,
                pool_offs,
                pool_mask,
                BLOCK_M,
                BLOCK_N,
                False,
            )
            cur_row = chunk_row_end
        else:
            seg_row_end = tl.minimum(
                tl.load(cum_query_lens_ptr + req_idx).to(tl.int32) - token_start,
                chunk_row_end,
            )
            if seg_row_end > cur_row:
                _hcu_score_seg(
                    qbar_ptr,
                    cache_ptr,
                    seq_lens_ptr,
                    block_table_ptr,
                    positions_ptr,
                    scores_ptr,
                    req_idx,
                    cur_row,
                    seg_row_end,
                    token_start,
                    num_cache_blocks,
                    cache_stride_block,
                    cache_stride_offset,
                    cache_stride_dim,
                    block_table_stride_req,
                    max_pool_len,
                    scores_row_stride,
                    pool_start,
                    pool_offs,
                    pool_mask,
                    dim_offs,
                    HEAD_DIM,
                    PAGE_SIZE,
                    BLOCK_M,
                    BLOCK_N,
                    PAGE_COVERS_BLOCK_N,
                    CACHE_ALIGN_ELEMS,
                    False,
                    True,
                )
                cur_row = seg_row_end
            req_idx += 1


@triton.jit(
    do_not_specialize=[
        "num_tokens",
        "max_pool_len",
        "num_reqs",
        "token_start",
        "num_cache_blocks",
        "cache_stride_block",
        "cache_stride_offset",
        "cache_stride_dim",
        "pool_chunk_size",
        "block_table_stride_req",
    ]
)
def _matvec_hcu(
    qbar_ptr,
    cache_ptr,
    cum_query_lens_ptr,
    seq_lens_ptr,
    block_table_ptr,
    positions_ptr,
    scores_ptr,
    num_tokens,
    max_pool_len,
    num_reqs,
    token_start,
    num_cache_blocks,
    cache_stride_block,
    cache_stride_offset,
    cache_stride_dim,
    pool_chunk_size,
    block_table_stride_req,
    HEAD_DIM: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    HEAD_DIM_PAD: tl.constexpr,
    BLOCK_N: tl.constexpr,
    PAGE_COVERS_BLOCK_N: tl.constexpr,
    CACHE_ALIGN_ELEMS: tl.constexpr,
    USE_TLE: tl.constexpr,
):
    """Persistent chunked matvec on Hygon with scalar 2-page table lookup and TLE channel split."""
    num_pool_chunks = tl.cdiv(max_pool_len, pool_chunk_size)
    dim_offs = tl.arange(0, HEAD_DIM_PAD)
    last_req_end = tl.load(cum_query_lens_ptr + (num_reqs - 1)).to(tl.int32)

    for task_idx in range(
        tl.program_id(0), num_tokens * num_pool_chunks, tl.num_programs(0)
    ):
        row_idx = task_idx // num_pool_chunks
        chunk_idx = task_idx % num_pool_chunks
        global_token_idx = row_idx + token_start
        req_idx = tl.minimum(
            _find_req(cum_query_lens_ptr, num_reqs, global_token_idx), num_reqs - 1
        )
        req_pool_len = tl.load(seq_lens_ptr + req_idx).to(tl.int32)
        visible_len = tl.minimum(
            (tl.load(positions_ptr + global_token_idx).to(tl.int32) + 1) // 4,
            req_pool_len,
        )
        chunk_pool_start = chunk_idx * pool_chunk_size
        num_subtiles = tl.cdiv(
            tl.minimum(chunk_pool_start + pool_chunk_size, max_pool_len)
            - chunk_pool_start,
            BLOCK_N,
        )
        if (global_token_idx >= last_req_end) | (chunk_pool_start >= visible_len):
            for subtile_idx in range(0, num_subtiles):
                pool_offs = (
                    chunk_pool_start + subtile_idx * BLOCK_N + tl.arange(0, BLOCK_N)
                )
                tl.store(
                    scores_ptr + row_idx * max_pool_len + pool_offs,
                    tl.full((BLOCK_N,), float("-inf"), tl.float32),
                    mask=pool_offs < max_pool_len,
                )
        else:
            q_vec = tl.load(
                qbar_ptr + row_idx * HEAD_DIM + dim_offs,
                mask=dim_offs < HEAD_DIM,
                other=0.0,
            )
            if USE_TLE:
                q_lo = tle.extract_tile(q_vec, [0], [HEAD_DIM_PAD // 2])
                q_hi = tle.extract_tile(q_vec, [1], [HEAD_DIM_PAD // 2])
            for subtile_idx in range(0, num_subtiles):
                pool_start = chunk_pool_start + subtile_idx * BLOCK_N
                pool_offs = pool_start + tl.arange(0, BLOCK_N)
                pool_mask = pool_offs < max_pool_len
                if pool_start >= visible_len:
                    tl.store(
                        scores_ptr + row_idx * max_pool_len + pool_offs,
                        tl.full((BLOCK_N,), float("-inf"), tl.float32),
                        mask=pool_mask,
                    )
                else:
                    key_valid_mask = pool_mask & (pool_offs < visible_len)
                    phys_block, page_offset = _paged_k_coords(
                        block_table_ptr,
                        req_idx,
                        pool_start,
                        pool_offs,
                        key_valid_mask,
                        num_cache_blocks,
                        block_table_stride_req,
                        max_pool_len,
                        visible_len,
                        PAGE_SIZE,
                        BLOCK_N,
                        PAGE_COVERS_BLOCK_N,
                    )
                    if CACHE_ALIGN_ELEMS > 1:
                        cache_row_base = (
                            cache_ptr
                            + (
                                phys_block[:, None]
                                * (cache_stride_block // CACHE_ALIGN_ELEMS)
                                + page_offset[:, None].to(tl.int64)
                                * (cache_stride_offset // CACHE_ALIGN_ELEMS)
                            )
                            * CACHE_ALIGN_ELEMS
                        )
                    else:
                        cache_row_base = (
                            cache_ptr
                            + phys_block[:, None] * cache_stride_block
                            + page_offset[:, None].to(tl.int64) * cache_stride_offset
                        )
                    if USE_TLE:
                        half_dim_offs = tl.arange(0, HEAD_DIM_PAD // 2)
                        if CACHE_ALIGN_ELEMS >= 1:
                            lo_dim_offs = half_dim_offs[None, :]
                            hi_dim_offs = half_dim_offs[None, :] + HEAD_DIM_PAD // 2
                        else:
                            lo_dim_offs = (
                                half_dim_offs[None, :].to(tl.int64) * cache_stride_dim
                            )
                            hi_dim_offs = (
                                half_dim_offs[None, :] + HEAD_DIM_PAD // 2
                            ).to(tl.int64) * cache_stride_dim
                        k_lo = tl.load(
                            cache_row_base + lo_dim_offs,
                            mask=key_valid_mask[:, None]
                            & (half_dim_offs[None, :] < HEAD_DIM),
                            other=0.0,
                        ).to(tl.float32)
                        k_hi = tl.load(
                            cache_row_base + hi_dim_offs,
                            mask=key_valid_mask[:, None]
                            & ((half_dim_offs[None, :] + HEAD_DIM_PAD // 2) < HEAD_DIM),
                            other=0.0,
                        ).to(tl.float32)
                        dot_scores = tl.sum(k_lo * q_lo[None, :], 1) + tl.sum(
                            k_hi * q_hi[None, :], 1
                        )
                    else:
                        cache_dim_offs = (
                            dim_offs[None, :]
                            if CACHE_ALIGN_ELEMS >= 1
                            else dim_offs[None, :].to(tl.int64) * cache_stride_dim
                        )
                        k_tile = tl.load(
                            cache_row_base + cache_dim_offs,
                            mask=key_valid_mask[:, None]
                            & (dim_offs[None, :] < HEAD_DIM),
                            other=0.0,
                        ).to(tl.float32)
                        dot_scores = tl.sum(k_tile * q_vec[None, :], 1)
                    tl.store(
                        scores_ptr + row_idx * max_pool_len + pool_offs,
                        tl.where(key_valid_mask, dot_scores, float("-inf")),
                        mask=pool_mask,
                    )


def _run_hygon(
    qbar,
    cache,
    cum_query_lens,
    seq_lens,
    block_table,
    positions,
    token_start,
    num_tokens,
    head_dim,
    max_pool_len,
    num_reqs,
    head_dim_pad,
    use_tle,
    num_sms,
):
    """Dispatch Hygon DCU execution across flat/large IEEE FP32 GEMM and persistent matvec."""
    scores = torch.empty(
        (num_tokens, max_pool_len), dtype=torch.float32, device=qbar.device
    )
    page_size = cache.shape[1]
    cache_stride_block = cache.stride(0)
    cache_stride_offset = cache.stride(1)
    cache_stride_dim = cache.stride(3)
    cache_align_elems = (
        8
        if (
            cache_stride_dim == 1
            and cache_stride_block % 8 == 0
            and cache_stride_offset % 8 == 0
        )
        else (1 if cache_stride_dim == 1 else 0)
    )
    if (
        num_tokens >= 64
        and num_tokens >= 16 * num_reqs
        and max_pool_len >= 128
        and head_dim_pad <= 256
    ):
        pool_align4 = (max_pool_len & 3) == 0
        if num_tokens <= 1024:
            block_m, block_n = 32, 64
            num_pool_tiles = (max_pool_len + block_n - 1) // block_n
            m_chunk_size = (
                32
                if num_tokens <= 160
                else (
                    128
                    if num_pool_tiles * ((num_tokens + 127) // 128) >= 3 * num_sms
                    else 64
                )
            )
            page_covers_block_n = page_size >= block_n
            _gemm_flat_hcu[
                (num_pool_tiles, (num_tokens + m_chunk_size - 1) // m_chunk_size)
            ](
                qbar,
                cache,
                cum_query_lens,
                seq_lens,
                block_table,
                positions,
                scores,
                num_tokens,
                max_pool_len,
                num_reqs,
                token_start,
                cache.shape[0],
                cache_stride_block,
                cache_stride_offset,
                cache_stride_dim,
                m_chunk_size,
                block_table.stride(0),
                head_dim,
                page_size,
                head_dim_pad,
                block_m,
                block_n,
                page_covers_block_n,
                cache_align_elems,
                pool_align4,
                num_warps=4,
                num_stages=1,
            )
        else:
            block_m, block_n = 32, 64
            num_pool_tiles = (max_pool_len + 63) // 64
            base_blocks = num_reqs * num_pool_tiles
            raw_splits = max(
                max(1, (max(block_m, num_tokens // num_reqs) + 511) // 512),
                max(1, (4 * num_sms + base_blocks - 1) // base_blocks),
            )
            num_m_splits = min(
                max(1, (num_tokens + block_m - 1) // block_m),
                1 << (raw_splits - 1).bit_length(),
            )
            page_covers_block_n = page_size >= block_n
            num_stages = 1 if head_dim_pad >= 256 else 2
            _gemm_hcu[(num_pool_tiles, num_reqs, num_m_splits)](
                qbar,
                cache,
                cum_query_lens,
                seq_lens,
                block_table,
                positions,
                scores,
                num_tokens,
                max_pool_len,
                num_reqs,
                token_start,
                cache.shape[0],
                cache_stride_block,
                cache_stride_offset,
                cache_stride_dim,
                num_m_splits,
                block_table.stride(0),
                head_dim,
                page_size,
                head_dim_pad,
                block_m,
                block_n,
                page_covers_block_n,
                cache_align_elems,
                pool_align4,
                num_warps=4,
                num_stages=num_stages,
            )
        return scores
    block_n_matvec = max(1, min(32, 4096 // head_dim_pad))
    max_programs = 8 * num_sms
    pool_chunk_size = max(
        block_n_matvec,
        min(
            128,
            1
            << max(
                0, ((num_tokens * max_pool_len + max_programs - 1) // max_programs) - 1
            ).bit_length(),
        ),
    )
    page_covers_block_n = page_size >= block_n_matvec
    num_programs = min(
        num_tokens * ((max_pool_len + pool_chunk_size - 1) // pool_chunk_size),
        max_programs,
    )
    _matvec_hcu[(num_programs,)](
        qbar,
        cache,
        cum_query_lens,
        seq_lens,
        block_table,
        positions,
        scores,
        num_tokens,
        max_pool_len,
        num_reqs,
        token_start,
        cache.shape[0],
        cache_stride_block,
        cache_stride_offset,
        cache_stride_dim,
        pool_chunk_size,
        block_table.stride(0),
        head_dim,
        page_size,
        head_dim_pad,
        block_n_matvec,
        page_covers_block_n,
        cache_align_elems,
        use_tle,
        num_warps=4,
        num_stages=1,
    )
    return scores


def indexer_gemm_score(
    qbar: torch.Tensor,
    cache: torch.Tensor,
    cum_query_lens: torch.Tensor,
    seq_lens: torch.Tensor,
    block_table: torch.Tensor,
    positions: torch.Tensor,
    token_start: int = 0,
    max_pool_len: int | None = None,
) -> torch.Tensor:
    """Hygon DCU v0/v1/v2 optimized GLM lightning indexer scorer."""
    logger.debug("GEMS_HYGON INDEXER_GEMM_SCORE")
    version, num_tokens, head_dim, resolved_max_pool_len, num_reqs = (
        _validate_indexer_gemm_score_inputs(
            qbar,
            cache,
            cum_query_lens,
            seq_lens,
            block_table,
            positions,
            token_start,
            max_pool_len=max_pool_len,
        )
    )
    if num_tokens == 0 or resolved_max_pool_len == 0:
        return torch.empty(
            (num_tokens, resolved_max_pool_len),
            dtype=torch.float32,
            device=qbar.device,
        )
    if cache.shape[0] == 0:
        raise ValueError("visible pools require cache storage")
    qbar, cache, cum_query_lens, seq_lens, block_table, positions = _normalize_inputs(
        qbar, cache, cum_query_lens, seq_lens, block_table, positions
    )
    num_sms = _hygon_num_sms(qbar.device.index or 0)
    head_dim_pad = 32 if head_dim <= 32 else (1 << (head_dim - 1).bit_length())
    if head_dim_pad > 1024:
        return _launch_chunked_k_score_hcu(
            qbar,
            cache,
            cum_query_lens,
            seq_lens,
            block_table,
            positions,
            token_start,
            num_tokens,
            head_dim,
            resolved_max_pool_len,
            num_reqs,
            num_sms,
        )
    use_tle = (version != "v0") and _init_hcu_tle()
    return _run_hygon(
        qbar,
        cache,
        cum_query_lens,
        seq_lens,
        block_table,
        positions,
        token_start,
        num_tokens,
        head_dim,
        resolved_max_pool_len,
        num_reqs,
        head_dim_pad,
        use_tle,
        num_sms,
    )
