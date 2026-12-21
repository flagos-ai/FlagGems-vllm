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

"""Ascend v0/v1/v2 optimized GLM lightning indexer GEMM scorer.

The version switch (``GET_FLAGGEMS_VERSION``) is evaluated on every call:
- ``v0``: pure-Triton Ascend path with zero operator TLE or CANN-Extension calls.
- ``v1``: enables Ascend TLE async loads (``tle.load(..., is_async=True)``) on
  the Cube-Vector GEMM path and page-aligned 2D DMA (``dsa.copy``) on the
  request-grouped matvec path.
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
def _ascend_core_counts(device_index: int) -> tuple[int, int]:
    """Query and cache Ascend AIC/AIV core counts once per device index."""
    props = triton.runtime.driver.active.utils.get_device_properties(device_index)
    num_aic = int(props["num_aicore"])
    return num_aic, int(props.get("num_vectorcore", 2 * num_aic))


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
def _chunked_k_score_ascend(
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
    """Pure-Triton chunked-K Ascend scorer for wide channel dimensions (head_dim_pad > 1024)."""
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


def _launch_chunked_k_score_ascend(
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
) -> torch.Tensor:
    """Launch the chunked-K pure-Triton Ascend scorer for wide channels."""
    scores = torch.empty(
        (num_tokens, max_pool_len), dtype=torch.float32, device=qbar.device
    )
    page_size = cache.shape[1]
    block_n = 16
    block_k = 128
    num_pool_tiles = (max_pool_len + block_n - 1) // block_n
    total_tasks = num_tokens * num_pool_tiles
    _, num_aiv = _ascend_core_counts(qbar.device.index or 0)
    num_programs = min(total_tasks, num_aiv)
    cache_stride_block = cache.stride(0)
    cache_stride_offset = cache.stride(1)
    cache_stride_dim = cache.stride(3)
    cache_align_elems = (
        16
        if (
            cache_stride_dim == 1
            and cache_stride_block % 16 == 0
            and cache_stride_offset % 16 == 0
        )
        else (1 if cache_stride_dim == 1 else 0)
    )
    _chunked_k_score_ascend[(num_programs,)](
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
        multibuffer=False,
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
    if device.type != "npu":
        raise NotImplementedError("Ascend indexer_gemm_score requires an NPU device")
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
dsa = None
tle = None


def _init_ascend_tle() -> bool:
    """Lazily initialize Ascend TLE/DSA modules; return False to fall back to v0 if unavailable."""
    global dsa, tle, _TLE_AVAILABLE
    if _TLE_AVAILABLE is not None:
        return _TLE_AVAILABLE
    with _TLE_INIT_LOCK:
        if _TLE_AVAILABLE is not None:
            return _TLE_AVAILABLE
        try:
            dsa_mod = importlib.import_module("triton.experimental.tle.language.dsa")
            tle_mod = importlib.import_module("triton.experimental.tle.language")
            # A v0-first JIT object retains the pre-TLE compiler entrypoint;
            # refresh only our TLE kernels after the dialect registers.
            compiler = importlib.import_module("triton.compiler").compile
        except ImportError as exc:
            logger.warning(
                "Ascend TLE/DSA extension unavailable (%s); falling back to pure-Triton v0 path.",
                exc,
            )
            _TLE_AVAILABLE = False
            return False
        dsa = dsa_mod
        tle = tle_mod
        _gemm_ascend.compile = compiler
        _matvec_ascend.compile = compiler
        _TLE_AVAILABLE = True
        return True


@triton.jit(do_not_specialize=["num_tokens", "token_start"])
def _req_max_visible_ascend(
    cum_query_lens_ptr,
    seq_lens_ptr,
    positions_ptr,
    req_max_vis_ptr,
    num_tokens,
    token_start,
    BLOCK_SIZE: tl.constexpr,
):
    """Compute per-request visible pool upper bound on device without host sync."""
    req_idx = tl.program_id(0)
    req_global_end = tl.load(cum_query_lens_ptr + req_idx).to(tl.int32)
    req_global_start = (
        0 if req_idx == 0 else tl.load(cum_query_lens_ptr + (req_idx - 1)).to(tl.int32)
    )
    req_row_start = tl.maximum(req_global_start - token_start, 0)
    req_row_end = tl.minimum(req_global_end - token_start, num_tokens)
    req_pool_len = tl.load(seq_lens_ptr + req_idx).to(tl.int32)
    max_vis_acc = tl.zeros((BLOCK_SIZE,), dtype=tl.int32)
    if req_row_start < req_row_end:
        if req_pool_len > 0:
            for row_start in range(req_row_start, req_row_end, BLOCK_SIZE):
                row_offs = row_start + tl.arange(0, BLOCK_SIZE)
                row_mask = row_offs < req_row_end
                token_pos = tl.load(
                    positions_ptr + (row_offs + token_start), mask=row_mask, other=-1
                ).to(tl.int32)
                visible_len = tl.minimum((token_pos + 1) // 4, req_pool_len)
                max_vis_acc = tl.maximum(
                    max_vis_acc, tl.where(row_mask, visible_len, 0)
                )
    tl.store(req_max_vis_ptr + req_idx, tl.max(max_vis_acc, 0))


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
def _gemm_ascend(
    qbar_ptr,
    cache_ptr,
    cum_query_lens_ptr,
    req_max_vis_ptr,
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
    USE_TLE: tl.constexpr,
):
    """K-stationary single-loop Cube-Vector GEMM over visible pool tiles on Ascend."""
    req_idx = tl.program_id(0)
    pool_start = tl.program_id(1) * BLOCK_N
    split_idx = tl.program_id(2)
    pool_offs = pool_start + tl.arange(0, BLOCK_N)
    pool_mask = pool_offs < max_pool_len

    req_vis_len = tl.load(req_max_vis_ptr + req_idx).to(tl.int32)
    if pool_start >= req_vis_len:
        return
    req_global_end = tl.load(cum_query_lens_ptr + req_idx).to(tl.int32)
    req_global_start = (
        0 if req_idx == 0 else tl.load(cum_query_lens_ptr + (req_idx - 1)).to(tl.int32)
    )
    req_row_start = tl.maximum(req_global_start - token_start, 0)
    req_row_end = tl.minimum(req_global_end - token_start, num_tokens)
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
    key_valid_mask = pool_mask & (pool_offs < req_vis_len)
    phys_block, page_offset = _paged_k_coords(
        block_table_ptr,
        req_idx,
        pool_start,
        pool_offs,
        key_valid_mask,
        num_cache_blocks,
        block_table_stride_req,
        max_pool_len,
        req_vis_len,
        PAGE_SIZE,
        BLOCK_N,
        PAGE_COVERS_BLOCK_N,
    )
    if CACHE_ALIGN_ELEMS > 1:
        cache_ptrs = (
            cache_ptr
            + (
                phys_block[:, None] * (cache_stride_block // CACHE_ALIGN_ELEMS)
                + page_offset[:, None].to(tl.int64)
                * (cache_stride_offset // CACHE_ALIGN_ELEMS)
            )
            * CACHE_ALIGN_ELEMS
            + dim_offs[None, :]
        )
    else:
        cache_dim_offs = (
            dim_offs[None, :]
            if CACHE_ALIGN_ELEMS == 1
            else dim_offs[None, :].to(tl.int64) * cache_stride_dim
        )
        cache_ptrs = (
            cache_ptr
            + phys_block[:, None] * cache_stride_block
            + page_offset[:, None].to(tl.int64) * cache_stride_offset
            + cache_dim_offs
        )
    cache_mask = key_valid_mask[:, None] & (dim_offs[None, :] < HEAD_DIM)
    if USE_TLE:
        k_tile = tle.load(cache_ptrs, mask=cache_mask, other=0.0, is_async=True).to(
            tl.float32
        )
    else:
        k_tile = tl.load(cache_ptrs, mask=cache_mask, other=0.0).to(tl.float32)
    k_tile_t = tl.trans(k_tile)

    # Single branchless M-loop preserves Ascend Cube-Vector auto-pipelining.
    for row_start in range(seg_row_start, seg_row_end, BLOCK_M):
        row_offs = row_start + tl.arange(0, BLOCK_M)
        row_mask = row_offs < seg_row_end
        qbar_ptrs = qbar_ptr + row_offs[:, None] * HEAD_DIM + dim_offs[None, :]
        qbar_mask = row_mask[:, None] & (dim_offs[None, :] < HEAD_DIM)
        if USE_TLE:
            q_tile = tle.load(qbar_ptrs, mask=qbar_mask, other=0.0, is_async=True)
        else:
            q_tile = tl.load(qbar_ptrs, mask=qbar_mask, other=0.0)
        score_tile = tl.dot(q_tile, k_tile_t, input_precision="ieee")
        token_pos = tl.load(
            positions_ptr + (row_offs + token_start), mask=row_mask, other=-1
        ).to(tl.int32)
        visible_len = tl.minimum((token_pos + 1) // 4, req_vis_len)
        tl.store(
            scores_ptr + row_offs[:, None] * max_pool_len + pool_offs[None, :],
            tl.where(
                pool_offs[None, :] < visible_len[:, None], score_tile, float("-inf")
            ),
            mask=row_mask[:, None] & pool_mask[None, :],
        )


@triton.jit
def _dsa_load_k(
    cache_ptrs,
    live_rows,
    HEAD_DIM: tl.constexpr,
    SUBPAGE_SIZE: tl.constexpr,
    HEAD_DIM_PAD: tl.constexpr,
):
    """Load a contiguous BF16 subpage slice into UB via Ascend DSA DMA and cast to FP32."""
    ub_buf = dsa.alloc([SUBPAGE_SIZE, HEAD_DIM_PAD], tl.bfloat16, dsa.ascend.UB)
    dsa.copy(cache_ptrs, ub_buf, [live_rows, HEAD_DIM])
    return dsa.to_tensor(ub_buf).to(tl.float32)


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
        "pages_per_task",
    ]
)
def _matvec_ascend(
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
    pages_per_task,
    HEAD_DIM: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    HEAD_DIM_PAD: tl.constexpr,
    SUBPAGE_SIZE: tl.constexpr,
    CACHE_ALIGN_ELEMS: tl.constexpr,
    USE_DSA: tl.constexpr,
):
    """Request-grouped page-aligned matvec using contiguous scalar-block DMA on Ascend."""
    num_pages = tl.cdiv(max_pool_len, PAGE_SIZE)
    num_page_chunks = tl.cdiv(num_pages, pages_per_task)
    num_subpages = tl.cdiv(PAGE_SIZE, SUBPAGE_SIZE)
    num_req_tasks = num_reqs + 1
    dim_offs = tl.arange(0, HEAD_DIM_PAD)
    neg_inf = tl.full((SUBPAGE_SIZE,), float("-inf"), tl.float32)

    total_tasks = num_req_tasks * num_page_chunks
    for task_idx in range(tl.program_id(0), total_tasks, tl.num_programs(0)):
        chunk_idx = task_idx // num_req_tasks
        req_idx = task_idx % num_req_tasks
        page_idx_begin = chunk_idx * pages_per_task
        page_idx_end = tl.minimum((chunk_idx + 1) * pages_per_task, num_pages)
        if req_idx == num_reqs:
            pad_row_start = tl.maximum(
                tl.load(cum_query_lens_ptr + (num_reqs - 1)).to(tl.int32) - token_start,
                0,
            )
            for row_idx in range(pad_row_start, num_tokens):
                for page_idx in range(page_idx_begin, page_idx_end):
                    for subpage_idx in range(0, num_subpages):
                        in_page_offs = subpage_idx * SUBPAGE_SIZE + tl.arange(
                            0, SUBPAGE_SIZE
                        )
                        pool_offs = page_idx * PAGE_SIZE + in_page_offs
                        tl.store(
                            scores_ptr + row_idx * max_pool_len + pool_offs,
                            neg_inf,
                            mask=(in_page_offs < PAGE_SIZE)
                            & (pool_offs < max_pool_len),
                        )
        else:
            req_global_end = tl.load(cum_query_lens_ptr + req_idx).to(tl.int32)
            req_global_start = (
                0
                if req_idx == 0
                else tl.load(cum_query_lens_ptr + (req_idx - 1)).to(tl.int32)
            )
            req_row_start = tl.maximum(req_global_start - token_start, 0)
            req_row_end = tl.minimum(req_global_end - token_start, num_tokens)
            if req_row_start < req_row_end:
                req_pool_len = tl.load(seq_lens_ptr + req_idx).to(tl.int32)
                max_visible = 0
                for row_idx in range(req_row_start, req_row_end):
                    token_pos = tl.load(positions_ptr + (row_idx + token_start)).to(
                        tl.int32
                    )
                    max_visible = tl.maximum(
                        max_visible,
                        tl.minimum((token_pos + 1) // 4, req_pool_len),
                    )
                for page_idx in range(page_idx_begin, page_idx_end):
                    page_pool_start = page_idx * PAGE_SIZE
                    if page_pool_start >= max_visible:
                        for row_idx in range(req_row_start, req_row_end):
                            for subpage_idx in range(0, num_subpages):
                                in_page_offs = subpage_idx * SUBPAGE_SIZE + tl.arange(
                                    0, SUBPAGE_SIZE
                                )
                                pool_offs = page_pool_start + in_page_offs
                                tl.store(
                                    scores_ptr + row_idx * max_pool_len + pool_offs,
                                    neg_inf,
                                    mask=(in_page_offs < PAGE_SIZE)
                                    & (pool_offs < max_pool_len),
                                )
                    else:
                        # Scalar block id yields a contiguous 2D cache slice per page.
                        phys_block = tl.minimum(
                            tl.maximum(
                                tl.load(
                                    block_table_ptr
                                    + req_idx * block_table_stride_req
                                    + page_idx
                                ).to(tl.int64),
                                0,
                            ),
                            num_cache_blocks - 1,
                        )
                        for subpage_idx in range(0, num_subpages):
                            subpage_start = subpage_idx * SUBPAGE_SIZE
                            in_page_offs = subpage_start + tl.arange(0, SUBPAGE_SIZE)
                            pool_offs = page_pool_start + in_page_offs
                            in_subpage_mask = (in_page_offs < PAGE_SIZE) & (
                                pool_offs < max_pool_len
                            )
                            live_rows = tl.maximum(
                                0,
                                tl.minimum(
                                    SUBPAGE_SIZE,
                                    tl.minimum(
                                        PAGE_SIZE - subpage_start,
                                        tl.minimum(max_visible, max_pool_len)
                                        - page_pool_start
                                        - subpage_start,
                                    ),
                                ),
                            )
                            if live_rows <= 0:
                                for row_idx in range(req_row_start, req_row_end):
                                    tl.store(
                                        scores_ptr + row_idx * max_pool_len + pool_offs,
                                        neg_inf,
                                        mask=in_subpage_mask,
                                    )
                            else:
                                if USE_DSA:
                                    dsa_cache_ptrs = (
                                        cache_ptr
                                        + (phys_block * (cache_stride_block // 16)) * 16
                                        + in_page_offs[:, None] * HEAD_DIM
                                        + dim_offs[None, :]
                                    )
                                    k_tile = _dsa_load_k(
                                        dsa_cache_ptrs,
                                        live_rows,
                                        HEAD_DIM,
                                        SUBPAGE_SIZE,
                                        HEAD_DIM_PAD,
                                    )
                                elif CACHE_ALIGN_ELEMS > 1:
                                    cache_ptrs = (
                                        cache_ptr
                                        + (
                                            phys_block
                                            * (cache_stride_block // CACHE_ALIGN_ELEMS)
                                            + in_page_offs[:, None].to(tl.int64)
                                            * (cache_stride_offset // CACHE_ALIGN_ELEMS)
                                        )
                                        * CACHE_ALIGN_ELEMS
                                        + dim_offs[None, :]
                                    )
                                    k_tile = tl.load(
                                        cache_ptrs,
                                        mask=(
                                            in_page_offs[:, None]
                                            < subpage_start + live_rows
                                        )
                                        & (dim_offs[None, :] < HEAD_DIM),
                                        other=0.0,
                                    ).to(tl.float32)
                                else:
                                    cache_dim_offs = (
                                        dim_offs[None, :]
                                        if CACHE_ALIGN_ELEMS == 1
                                        else dim_offs[None, :].to(tl.int64)
                                        * cache_stride_dim
                                    )
                                    cache_ptrs = (
                                        cache_ptr
                                        + phys_block * cache_stride_block
                                        + in_page_offs[:, None].to(tl.int64)
                                        * cache_stride_offset
                                        + cache_dim_offs
                                    )
                                    k_tile = tl.load(
                                        cache_ptrs,
                                        mask=(
                                            in_page_offs[:, None]
                                            < subpage_start + live_rows
                                        )
                                        & (dim_offs[None, :] < HEAD_DIM),
                                        other=0.0,
                                    ).to(tl.float32)
                                for row_idx in range(req_row_start, req_row_end):
                                    visible_len = tl.minimum(
                                        (
                                            tl.load(
                                                positions_ptr + (row_idx + token_start)
                                            ).to(tl.int32)
                                            + 1
                                        )
                                        // 4,
                                        req_pool_len,
                                    )
                                    q_vec = tl.load(
                                        qbar_ptr + row_idx * HEAD_DIM + dim_offs,
                                        mask=dim_offs < HEAD_DIM,
                                        other=0.0,
                                    )
                                    dot_scores = tl.sum(k_tile * q_vec[None, :], axis=1)
                                    tl.store(
                                        scores_ptr + row_idx * max_pool_len + pool_offs,
                                        tl.where(
                                            pool_offs < visible_len,
                                            dot_scores,
                                            float("-inf"),
                                        ),
                                        mask=in_subpage_mask,
                                    )


def _launch_matvec_ascend(
    qbar,
    cache,
    cum_query_lens,
    seq_lens,
    block_table,
    positions,
    scores,
    token_start,
    num_tokens,
    max_pool_len,
    num_reqs,
    head_dim,
    page_size,
    head_dim_pad,
    num_aiv,
    use_tle,
):
    """Launch page-aligned Ascend matvec with UB-safe subpage tile and DSA alignment guard."""
    if max_pool_len == 0:
        return
    cache_stride_block = cache.stride(0)
    cache_stride_offset = cache.stride(1)
    cache_stride_dim = cache.stride(3)
    cache_align_elems = (
        16
        if (
            cache_stride_dim == 1
            and cache_stride_block % 16 == 0
            and cache_stride_offset % 16 == 0
        )
        else (1 if cache_stride_dim == 1 else 0)
    )
    # Gather-strided inner dim (stride(3) != 1) needs a smaller UB tile to avoid overflow.
    subpage_size = (
        max(1, min(8, 1024 // head_dim_pad))
        if cache_align_elems == 0
        else max(1, min(64, 8192 // head_dim_pad))
    )
    num_pages = (max_pool_len + page_size - 1) // page_size
    pages_per_task = min(
        8 if num_reqs >= 4 else 16,
        max(1, (num_reqs * num_pages + 2 * num_aiv - 1) // (2 * num_aiv)),
    )
    num_programs = min(
        (num_reqs + 1) * ((num_pages + pages_per_task - 1) // pages_per_task),
        num_aiv,
    )
    # dsa.copy requires contiguous 32-byte aligned rows per subpage slice.
    cache_subpage_contig = (
        cache_stride_offset == head_dim
        and cache_stride_dim == 1
        and (cache_stride_block % 16 == 0)
    )
    use_dsa = (
        use_tle
        and cache_subpage_contig
        and (head_dim == head_dim_pad)
        and (head_dim % 16 == 0)
    )
    _matvec_ascend[(num_programs,)](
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
        pages_per_task,
        head_dim,
        page_size,
        head_dim_pad,
        subpage_size,
        cache_align_elems,
        use_dsa,
        multibuffer=(head_dim_pad <= 256) and (cache_align_elems >= 1),
    )


def _run_ascend(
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
):
    """Dispatch Ascend execution across CV GEMM and page-aligned matvec without host syncs."""
    page_size = cache.shape[1]
    num_aic, num_aiv = _ascend_core_counts(qbar.device.index or 0)

    if (
        num_tokens >= 64
        and num_tokens >= 16 * num_reqs
        and max_pool_len >= 64
        and head_dim_pad <= 256
    ):
        req_max_vis = torch.empty((num_reqs,), dtype=torch.int32, device=qbar.device)
        _req_max_visible_ascend[(num_reqs,)](
            cum_query_lens,
            seq_lens,
            positions,
            req_max_vis,
            num_tokens,
            token_start,
            256,
            multibuffer=True,
        )
        scores = torch.full(
            (num_tokens, max_pool_len),
            float("-inf"),
            dtype=torch.float32,
            device=qbar.device,
        )
        block_m, block_n, use_multibuffer = (
            (32, 64, False)
            if head_dim_pad >= 256
            else (
                (32, 32, True)
                if max_pool_len <= 48
                else (
                    (64, 64, True)
                    if (
                        max_pool_len <= 96
                        or (
                            num_reqs * ((max_pool_len + 127) // 128) < num_aic
                            and num_tokens <= 1024
                        )
                    )
                    else (64, 128, True)
                )
            )
        )
        num_pool_tiles = (max_pool_len + block_n - 1) // block_n
        base_blocks = num_reqs * num_pool_tiles
        num_m_splits = (
            1
            if base_blocks * 2 > num_aic
            else min(
                max(1, (num_tokens + block_m - 1) // block_m),
                max(1, num_aic // base_blocks),
            )
        )
        cache_stride_block = cache.stride(0)
        cache_stride_offset = cache.stride(1)
        cache_stride_dim = cache.stride(3)
        cache_align_elems = (
            16
            if (
                cache_stride_dim == 1
                and cache_stride_block % 16 == 0
                and cache_stride_offset % 16 == 0
            )
            else (1 if cache_stride_dim == 1 else 0)
        )
        _gemm_ascend[(num_reqs, num_pool_tiles, num_m_splits)](
            qbar,
            cache,
            cum_query_lens,
            req_max_vis,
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
            page_size >= block_n,
            cache_align_elems,
            use_tle,
            multibuffer=use_multibuffer and (cache_align_elems >= 1),
        )
        return scores

    scores = torch.empty(
        (num_tokens, max_pool_len), dtype=torch.float32, device=qbar.device
    )
    _launch_matvec_ascend(
        qbar,
        cache,
        cum_query_lens,
        seq_lens,
        block_table,
        positions,
        scores,
        token_start,
        num_tokens,
        max_pool_len,
        num_reqs,
        head_dim,
        page_size,
        head_dim_pad,
        num_aiv,
        use_tle,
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
    """Ascend v0/v1/v2 optimized GLM lightning indexer scorer."""
    logger.debug("GEMS_ASCEND INDEXER_GEMM_SCORE")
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
    head_dim_pad = 32 if head_dim <= 32 else (1 << (head_dim - 1).bit_length())
    if head_dim_pad > 1024:
        return _launch_chunked_k_score_ascend(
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
        )
    use_tle = (version != "v0") and _init_ascend_tle()
    return _run_ascend(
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
    )
