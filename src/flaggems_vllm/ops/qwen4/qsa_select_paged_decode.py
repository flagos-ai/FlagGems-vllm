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

import functools
import importlib
import logging
from dataclasses import dataclass
from typing import Callable

import torch
import triton
import triton.language as tl

from flaggems_vllm import runtime as _runtime
from flaggems_vllm.runtime import torch_device_fn

try:
    from flaggems_vllm.ops.top_k_per_row_decode import top_k_per_row_decode

    _HAS_TOP_K_PER_ROW = True
except Exception:
    _HAS_TOP_K_PER_ROW = False

_VENDOR_NAME = _runtime.device.vendor_name
_PERSISTENT_TOPK_IMPORT_ERROR = ""
_HAS_PERSISTENT_TOPK = False
persistent_topk = None
_per_row_cta_topk_wrapper = None
HAS_TLE = False

logger = logging.getLogger(__name__)


@triton.jit
def _paged_page_lookup(
    page_table_ptr,
    columns,
    request,
    live,
    stride_table_req,
    stride_table_page,
    num_pages,
    PAGE_SIZE: tl.constexpr,
    PAGE_TABLE_WIDTH: tl.constexpr,
    CHECK_PAGE_BOUNDS: tl.constexpr,
):
    logical_page = tl.minimum(columns // PAGE_SIZE, PAGE_TABLE_WIDTH - 1)
    page_offset = columns % PAGE_SIZE
    physical_page = tl.load(
        page_table_ptr + request * stride_table_req + logical_page * stride_table_page,
        mask=live,
        other=0,
    )
    if CHECK_PAGE_BOUNDS:
        live &= (physical_page >= 0) & (physical_page < num_pages)
    safe_page = tl.maximum(physical_page, 0).to(tl.int64)
    return safe_page, page_offset, live


@triton.jit
def _sum_relu_heads(scores, AXIS: tl.constexpr):
    return tl.sum(tl.maximum(scores, 0.0), axis=AXIS)


_MAX_BLOCK_TOPK = 4096
_QSA_SUPPORTED_DTYPES = (torch.bfloat16, torch.float8_e4m3fn)
_SCORE_BLOCK_N = 128
_SCORE_NUM_WARPS = 4
_SMALL_POOL_MAX_BLOCKS = 1000
_TOPK_WORKSPACE_BYTES = 1024 * 1024

_LOGITS_CACHE = {}
_LOGITS_CACHE_MAX = 64
_TOPK_WORKSPACE_CACHE = {}
_TOPK_WORKSPACE_CACHE_MAX = 16


def _get_logits(rows, columns, device):
    key = (rows, columns, device)
    buf = _LOGITS_CACHE.get(key)
    if buf is None:
        if len(_LOGITS_CACHE) >= _LOGITS_CACHE_MAX:
            _LOGITS_CACHE.clear()
        buf = torch.empty((rows, columns), dtype=torch.float32, device=device)
        _LOGITS_CACHE[key] = buf
    return buf


def _get_topk_workspace(device):
    workspace = _TOPK_WORKSPACE_CACHE.get(device)
    if workspace is None:
        if len(_TOPK_WORKSPACE_CACHE) >= _TOPK_WORKSPACE_CACHE_MAX:
            _TOPK_WORKSPACE_CACHE.clear()
        workspace = torch.empty(
            (_TOPK_WORKSPACE_BYTES,), dtype=torch.uint8, device=device
        )
        _TOPK_WORKSPACE_CACHE[device] = workspace
    return workspace


def _check_top_k_per_row():
    if not _HAS_TOP_K_PER_ROW:
        raise NotImplementedError(
            "QSA decode: top_k_per_row_decode backend is unavailable"
        )


def _top_k_per_row(logits, visible_blocks, block_indices, block_topk):
    with torch_device_fn.device(logits.device):
        top_k_per_row_decode(
            logits,
            1,
            visible_blocks,
            block_indices,
            logits.shape[0],
            logits.stride(0),
            logits.stride(1),
            block_topk,
        )


def _load_persistent_topk():
    global HAS_TLE
    global _HAS_PERSISTENT_TOPK, _PERSISTENT_TOPK_IMPORT_ERROR
    global _per_row_cta_topk_wrapper, persistent_topk

    if _HAS_PERSISTENT_TOPK or _PERSISTENT_TOPK_IMPORT_ERROR:
        return
    try:
        module = importlib.import_module(
            f"flaggems_vllm.runtime.backend._{_VENDOR_NAME}.ops.persistent_topk"
        )
        persistent_topk = module.persistent_topk
        _per_row_cta_topk_wrapper = getattr(module, "_per_row_cta_topk_wrapper", None)
        HAS_TLE = getattr(module, "HAS_TLE", False)
        _HAS_PERSISTENT_TOPK = True
    except ImportError as exc:
        _PERSISTENT_TOPK_IMPORT_ERROR = f"{type(exc).__name__}: {exc}"


def _check_persistent_topk():
    _load_persistent_topk()
    if not _HAS_PERSISTENT_TOPK:
        detail = (
            f" ({_PERSISTENT_TOPK_IMPORT_ERROR})"
            if _PERSISTENT_TOPK_IMPORT_ERROR
            else ""
        )
        raise NotImplementedError(
            f"QSA decode on {_VENDOR_NAME} requires persistent_topk and FlagTree TLE"
            + detail
        )


def _check_thead():
    _load_persistent_topk()
    if not _HAS_PERSISTENT_TOPK:
        raise NotImplementedError(
            "QSA decode on PPU requires FlagTree TLE: " + _PERSISTENT_TOPK_IMPORT_ERROR
        )
    if not HAS_TLE:
        raise NotImplementedError(
            "QSA decode on PPU requires FlagTree TLE (module present, TLE absent)"
        )


def _persistent_topk_impl(logits, visible_blocks, block_indices, block_topk):
    with torch_device_fn.device(logits.device):
        persistent_topk(
            logits,
            visible_blocks,
            block_indices,
            _get_topk_workspace(logits.device),
            k=block_topk,
            max_seq_len=logits.shape[1],
        )


def _metax_topk_impl(logits, visible_blocks, block_indices, block_topk):
    from flaggems_vllm.runtime.backend._metax.ops._qsa_topk import _select, _supports

    with torch_device_fn.device(logits.device):
        if logits.shape[1] > 32768 and _supports(
            logits, visible_blocks, block_indices, block_topk
        ):
            return _select(logits, visible_blocks, block_indices, block_topk)
        # Select before launch; errors from either execution path propagate.
        _check_persistent_topk()
        return _persistent_topk_impl(logits, visible_blocks, block_indices, block_topk)


def _thead_topk(logits, visible_blocks, block_indices, block_topk):
    rows = logits.shape[0]
    columns = logits.shape[1]
    with torch_device_fn.device(logits.device):
        if rows > 32:
            _per_row_cta_topk_wrapper[(rows,)](
                x_ptr=logits,
                out_ptr=block_indices,
                seq_lens_ptr=visible_blocks,
                next_n=1,
                stride_xm=logits.stride(0),
                stride_xn=1,
                vocab_size=columns,
                TOPK=block_topk,
                TOPKP=max(block_topk, 2048),
                BLOCK_SIZE=1024,
                USE_RADIX_FINAL=False,
                num_warps=32,
            )
        else:
            _persistent_topk_impl(logits, visible_blocks, block_indices, block_topk)


def _base_score_plan(num_blocks, num_requests):
    if num_blocks <= _SMALL_POOL_MAX_BLOCKS:
        buckets = (
            (16, ("loop", 64, 1, 4, 2)),
            (80, ("loop", 256, 4, 4, 2)),
            (192, ("loop", 64, 8, 2, 2)),
            (367, ("loop", 64, 8, 4, 2)),
            (None, ("loop", 128, 8, 2, 2)),
        )
    else:
        buckets = (
            (6, ("loop", 64, 1, 4, 2)),
            (44, ("loop", 64, 2, 4, 2)),
            (80, ("loop", 64, 16, 4, 2)),
            (112, ("loop", 64, 16, 2, 3)),
            (148, ("loop", 64, 16, 2, 2)),
            (212, ("loop", 64, 16, 4, 3)),
            (288, ("loop", 64, 8, 2, 2)),
            (385, ("loop", 256, 8, 4, 2)),
            (None, ("tile", _SCORE_BLOCK_N, _SCORE_NUM_WARPS)),
        )
    for limit, plan in buckets:
        if limit is None or num_requests <= limit:
            return plan
    raise AssertionError("unreachable")


def _generic_score_plan(q, k_cache, page_table, decode_query_len):
    num_requests = q.shape[0] // decode_query_len
    return _base_score_plan(k_cache.shape[0], num_requests)


def _mthreads_score_plan(q, k_cache, page_table, decode_query_len):
    num_blocks = k_cache.shape[0]
    num_requests = q.shape[0] // decode_query_len
    if num_requests >= 128:
        if num_blocks > 1000 or q.dtype != torch.bfloat16:
            return "tile", 128, 4
        if not 193 <= num_requests <= 367:
            return "tile", 128, 4
    return _base_score_plan(num_blocks, num_requests)


def _thead_score_plan(q, k_cache, page_table, decode_query_len):
    if decode_query_len != 1 or q.shape[1] != 4:
        return "tile", 128, 4
    num_blocks = k_cache.shape[0]
    num_requests = q.shape[0]
    if num_requests >= 289:
        columns = page_table.shape[1] * k_cache.shape[1]
        programs = num_requests * triton.cdiv(columns, 64)
        if programs < 16384:
            tiles_per_program = 1
        elif programs < 32768:
            tiles_per_program = 2
        elif programs < 131072:
            tiles_per_program = 4
        else:
            tiles_per_program = 8
        return "loop", 64, tiles_per_program, 2, 2
    return _base_score_plan(num_blocks, num_requests)


def _score_impl(spec, q, k_cache, page_table, visible_blocks, decode_query_len):
    rows = q.shape[0]
    num_requests = rows // decode_query_len
    columns = page_table.shape[1] * k_cache.shape[1]
    logits = _get_logits(rows, columns, q.device)

    with torch_device_fn.device(q.device):
        if spec.score_kind == "ew":
            logical_tiles = triton.cdiv(columns, _SCORE_BLOCK_N)
            # A wide 1M-capacity table need not launch a CTA for every hidden
            # column. Each MetaX CTA scans visible tiles at a fixed stride.
            persistent_tiles = spec.name == "MetaX" and columns > 32768
            tiles = min(logical_tiles, 32) if persistent_tiles else logical_tiles
            row_progs = min(rows, max(1, 32768 // tiles))
            score_divisor = float(q.shape[2] ** 0.5) if spec.scale_scores else 1.0
            score_kernel = (
                _qsa_mqa_paged_score_ew_visible_kernel
                if persistent_tiles
                else _qsa_mqa_paged_score_ew_kernel
            )
            extra = (
                {"PERSISTENT_TILES": True, "LOGICAL_TILES": logical_tiles}
                if persistent_tiles
                else {}
            )
            score_kernel[(row_progs * tiles,)](
                q,
                k_cache,
                page_table,
                visible_blocks,
                logits,
                q.stride(0),
                q.stride(1),
                k_cache.stride(0),
                k_cache.stride(1),
                page_table.stride(0),
                logits.stride(0),
                columns,
                rows,
                k_cache.shape[0],
                decode_query_len,
                score_divisor,
                PAGE_SIZE=k_cache.shape[1],
                PAGE_TABLE_WIDTH=page_table.shape[1],
                NUM_HEADS=q.shape[1],
                HEAD_DIM=q.shape[2],
                BLOCK_N=_SCORE_BLOCK_N,
                BLOCK_D=max(16, triton.next_power_of_2(q.shape[2])),
                NUM_TILES=tiles,
                ROW_PROGS=row_progs,
                num_warps=_SCORE_NUM_WARPS,
                **extra,
            )
            return logits

        plan = spec.pick_score_plan(q, k_cache, page_table, decode_query_len)
        if plan[0] == "loop":
            _, block_n, tiles_per_program, num_warps, stages = plan
            _qsa_mqa_paged_score_loop_kernel[
                (num_requests, triton.cdiv(columns, block_n * tiles_per_program))
            ](
                q,
                k_cache,
                page_table,
                visible_blocks,
                logits,
                q.stride(0),
                q.stride(1),
                k_cache.stride(0),
                k_cache.stride(1),
                page_table.stride(0),
                logits.stride(0),
                k_cache.shape[0],
                PAGE_SIZE=k_cache.shape[1],
                PAGE_TABLE_WIDTH=page_table.shape[1],
                NUM_HEADS=q.shape[1],
                HEAD_DIM=q.shape[2],
                DECODE_QUERY_LEN=decode_query_len,
                BLOCK_N=block_n,
                TILES_PER_PROG=tiles_per_program,
                STAGES=stages,
                num_warps=num_warps,
            )
        else:
            _, block_n, num_warps = plan
            _qsa_mqa_paged_score_tile_kernel[(rows, triton.cdiv(columns, block_n))](
                q,
                k_cache,
                page_table,
                visible_blocks,
                logits,
                q.stride(0),
                q.stride(1),
                k_cache.stride(0),
                k_cache.stride(1),
                page_table.stride(0),
                logits.stride(0),
                columns,
                decode_query_len,
                k_cache.shape[0],
                PAGE_SIZE=k_cache.shape[1],
                PAGE_TABLE_WIDTH=page_table.shape[1],
                NUM_HEADS=q.shape[1],
                HEAD_DIM=q.shape[2],
                BLOCK_H=max(16, triton.next_power_of_2(q.shape[1])),
                BLOCK_N=block_n,
                BLOCK_D=max(16, triton.next_power_of_2(q.shape[2])),
                num_warps=num_warps,
            )
    return logits


@triton.jit
def _qsa_mqa_paged_score_ew_kernel(
    q_ptr,
    k_cache_ptr,
    page_table_ptr,
    visible_blocks_ptr,
    logits_ptr,
    stride_q_row,
    stride_q_head,
    stride_cache_block,
    stride_cache_token,
    stride_table_req,
    stride_logits_row,
    columns,
    num_rows,
    num_pages,
    decode_query_len,
    score_divisor,
    PAGE_SIZE: tl.constexpr,
    PAGE_TABLE_WIDTH: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    NUM_TILES: tl.constexpr,
    ROW_PROGS: tl.constexpr,
) -> None:
    pid = tl.program_id(0)
    tile = pid % NUM_TILES
    cols = tile * BLOCK_N + tl.arange(0, BLOCK_N)
    dims = tl.arange(0, BLOCK_D)
    for row in range(pid // NUM_TILES, num_rows, ROW_PROGS):
        visible = tl.load(visible_blocks_ptr + row)
        if tile * BLOCK_N < visible:
            request = row // decode_query_len
            live = (cols < columns) & (cols < visible)
            safe_page, page_offset, live = _paged_page_lookup(
                page_table_ptr,
                cols,
                request,
                live,
                stride_table_req,
                1,
                num_pages,
                PAGE_SIZE,
                PAGE_TABLE_WIDTH,
                True,
            )
            keys = tl.load(
                k_cache_ptr
                + safe_page[:, None] * stride_cache_block
                + page_offset[:, None] * stride_cache_token
                + dims[None, :],
                mask=live[:, None] & (dims[None, :] < HEAD_DIM),
                other=0.0,
            ).to(tl.float32)
            score = tl.zeros((BLOCK_N,), dtype=tl.float32)
            for head in tl.static_range(0, NUM_HEADS):
                query = tl.load(
                    q_ptr + row * stride_q_row + head * stride_q_head + dims,
                    mask=dims < HEAD_DIM,
                    other=0.0,
                ).to(tl.float32)
                dot = tl.sum(keys * query[None, :], axis=1)
                score += tl.maximum(dot, 0.0)
            tl.store(
                logits_ptr + row * stride_logits_row + cols,
                tl.where(live, score / score_divisor, -float("inf")),
                mask=cols < columns,
            )
        else:
            tl.store(
                logits_ptr + row * stride_logits_row + cols,
                tl.full((BLOCK_N,), -float("inf"), dtype=tl.float32),
                mask=cols < columns,
            )


@triton.jit
def _qsa_ew_score_tile(
    q_ptr,
    k_cache_ptr,
    page_table_ptr,
    logits_ptr,
    row,
    cols,
    visible,
    columns,
    num_pages,
    decode_query_len,
    score_divisor,
    stride_q_row,
    stride_q_head,
    stride_cache_block,
    stride_cache_token,
    stride_table_req,
    stride_logits_row,
    PAGE_SIZE: tl.constexpr,
    PAGE_TABLE_WIDTH: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    dims = tl.arange(0, BLOCK_D)
    request = row // decode_query_len
    live = (cols < columns) & (cols < visible)
    safe_page, page_offset, live = _paged_page_lookup(
        page_table_ptr,
        cols,
        request,
        live,
        stride_table_req,
        1,
        num_pages,
        PAGE_SIZE,
        PAGE_TABLE_WIDTH,
        True,
    )
    keys = tl.load(
        k_cache_ptr
        + safe_page[:, None] * stride_cache_block
        + page_offset[:, None] * stride_cache_token
        + dims[None, :],
        mask=live[:, None] & (dims[None, :] < HEAD_DIM),
        other=0.0,
    ).to(tl.float32)
    score = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for head in tl.static_range(0, NUM_HEADS):
        query = tl.load(
            q_ptr + row * stride_q_row + head * stride_q_head + dims,
            mask=dims < HEAD_DIM,
            other=0.0,
        ).to(tl.float32)
        dot = tl.sum(keys * query[None, :], axis=1)
        score += tl.maximum(dot, 0.0)
    tl.store(
        logits_ptr + row * stride_logits_row + cols,
        tl.where(live, score / score_divisor, -float("inf")),
        mask=cols < columns,
    )


@triton.jit
def _qsa_mqa_paged_score_ew_visible_kernel(
    q_ptr,
    k_cache_ptr,
    page_table_ptr,
    visible_blocks_ptr,
    logits_ptr,
    stride_q_row,
    stride_q_head,
    stride_cache_block,
    stride_cache_token,
    stride_table_req,
    stride_logits_row,
    columns,
    num_rows,
    num_pages,
    decode_query_len,
    score_divisor,
    PAGE_SIZE: tl.constexpr,
    PAGE_TABLE_WIDTH: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    NUM_TILES: tl.constexpr,
    ROW_PROGS: tl.constexpr,
    PERSISTENT_TILES: tl.constexpr = False,
    LOGICAL_TILES: tl.constexpr = 0,
) -> None:
    pid = tl.program_id(0)
    tile = pid % NUM_TILES
    for row in range(pid // NUM_TILES, num_rows, ROW_PROGS):
        visible = tl.load(visible_blocks_ptr + row)
        if PERSISTENT_TILES:
            end = tl.minimum(tl.cdiv(tl.maximum(visible, 0), BLOCK_N), LOGICAL_TILES)
            for current in range(tile, end, NUM_TILES):
                cols = current * BLOCK_N + tl.arange(0, BLOCK_N)
                _qsa_ew_score_tile(
                    q_ptr,
                    k_cache_ptr,
                    page_table_ptr,
                    logits_ptr,
                    row,
                    cols,
                    visible,
                    columns,
                    num_pages,
                    decode_query_len,
                    score_divisor,
                    stride_q_row,
                    stride_q_head,
                    stride_cache_block,
                    stride_cache_token,
                    stride_table_req,
                    stride_logits_row,
                    PAGE_SIZE,
                    PAGE_TABLE_WIDTH,
                    NUM_HEADS,
                    HEAD_DIM,
                    BLOCK_N,
                    BLOCK_D,
                )
        elif tile * BLOCK_N < visible:
            cols = tile * BLOCK_N + tl.arange(0, BLOCK_N)
            _qsa_ew_score_tile(
                q_ptr,
                k_cache_ptr,
                page_table_ptr,
                logits_ptr,
                row,
                cols,
                visible,
                columns,
                num_pages,
                decode_query_len,
                score_divisor,
                stride_q_row,
                stride_q_head,
                stride_cache_block,
                stride_cache_token,
                stride_table_req,
                stride_logits_row,
                PAGE_SIZE,
                PAGE_TABLE_WIDTH,
                NUM_HEADS,
                HEAD_DIM,
                BLOCK_N,
                BLOCK_D,
            )
        else:
            cols = tile * BLOCK_N + tl.arange(0, BLOCK_N)
            tl.store(
                logits_ptr + row * stride_logits_row + cols,
                tl.full((BLOCK_N,), -float("inf"), dtype=tl.float32),
                mask=cols < columns,
            )


@triton.jit(do_not_specialize=["columns", "decode_query_len"])
def _qsa_mqa_paged_score_tile_kernel(
    q_ptr,
    k_cache_ptr,
    page_table_ptr,
    visible_blocks_ptr,
    logits_ptr,
    stride_q_row,
    stride_q_head,
    stride_cache_block,
    stride_cache_token,
    stride_table_req,
    stride_logits_row,
    columns,
    decode_query_len,
    num_pages,
    PAGE_SIZE: tl.constexpr,
    PAGE_TABLE_WIDTH: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
) -> None:
    row = tl.program_id(0)
    tile_columns = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    visible = tl.load(visible_blocks_ptr + row)
    if tl.program_id(1) * BLOCK_N >= visible:
        return
    request = row // decode_query_len
    dims = tl.arange(0, BLOCK_D)
    heads = tl.arange(0, BLOCK_H)

    live = (tile_columns < columns) & (tile_columns < visible)
    safe_page, page_offset, live = _paged_page_lookup(
        page_table_ptr,
        tile_columns,
        request,
        live,
        stride_table_req,
        1,
        num_pages,
        PAGE_SIZE,
        PAGE_TABLE_WIDTH,
        True,
    )
    query = tl.load(
        q_ptr + row * stride_q_row + heads[:, None] * stride_q_head + dims[None, :],
        mask=(heads[:, None] < NUM_HEADS) & (dims[None, :] < HEAD_DIM),
        other=0.0,
    )
    keys = tl.load(
        k_cache_ptr
        + safe_page[None, :] * stride_cache_block
        + page_offset[None, :] * stride_cache_token
        + dims[:, None],
        mask=(dims[:, None] < HEAD_DIM) & live[None, :],
        other=0.0,
    )
    dots = tl.dot(query, keys, out_dtype=tl.float32)
    score = _sum_relu_heads(dots, 0)
    tl.store(
        logits_ptr + row * stride_logits_row + tile_columns,
        score,
        mask=live,
    )


@triton.jit
def _qsa_mqa_paged_score_loop_kernel(
    q_ptr,
    k_cache_ptr,
    page_table_ptr,
    visible_blocks_ptr,
    logits_ptr,
    stride_q_row,
    stride_q_head,
    stride_cache_block,
    stride_cache_token,
    stride_table_req,
    stride_logits_row,
    num_pages,
    PAGE_SIZE: tl.constexpr,
    PAGE_TABLE_WIDTH: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    DECODE_QUERY_LEN: tl.constexpr,
    BLOCK_N: tl.constexpr,
    TILES_PER_PROG: tl.constexpr,
    STAGES: tl.constexpr,
) -> None:
    NUM_COLUMNS: tl.constexpr = PAGE_TABLE_WIDTH * PAGE_SIZE
    DQL_P: tl.constexpr = triton.next_power_of_2(DECODE_QUERY_LEN)
    HEADS_P: tl.constexpr = triton.next_power_of_2(NUM_HEADS)
    BLOCK_D: tl.constexpr = max(16, triton.next_power_of_2(HEAD_DIM))
    request = tl.program_id(0)
    tile_start = tl.program_id(1) * TILES_PER_PROG
    query_offsets = tl.arange(0, DQL_P)
    valid_qoff = query_offsets < DECODE_QUERY_LEN
    rows = request * DECODE_QUERY_LEN + query_offsets
    visible = tl.load(visible_blocks_ptr + rows, mask=valid_qoff, other=0)
    max_visible = tl.max(visible, axis=0)
    if tile_start * BLOCK_N >= max_visible:
        return
    tile_end = tl.minimum(tile_start + TILES_PER_PROG, tl.cdiv(max_visible, BLOCK_N))
    tile_end = tl.minimum(tile_end, tl.cdiv(NUM_COLUMNS, BLOCK_N))

    dims = tl.arange(0, BLOCK_D)
    n = tl.arange(0, DQL_P * HEADS_P)
    query_offset = n // HEADS_P
    head = n % HEADS_P
    valid_query = (query_offset < DECODE_QUERY_LEN) & (head < NUM_HEADS)
    query = tl.load(
        q_ptr
        + (request * DECODE_QUERY_LEN + query_offset)[None, :] * stride_q_row
        + head[None, :] * stride_q_head
        + dims[:, None],
        mask=valid_query[None, :] & (dims[:, None] < HEAD_DIM),
        other=0.0,
    )
    column_offsets = tl.arange(0, BLOCK_N)
    for tile in tl.range(tile_start, tile_end, num_stages=STAGES):
        columns = tile * BLOCK_N + column_offsets
        live = columns < max_visible
        safe_page, page_offset, live = _paged_page_lookup(
            page_table_ptr,
            columns,
            request,
            live,
            stride_table_req,
            1,
            num_pages,
            PAGE_SIZE,
            PAGE_TABLE_WIDTH,
            False,
        )
        keys = tl.load(
            k_cache_ptr
            + safe_page[:, None] * stride_cache_block
            + page_offset[:, None] * stride_cache_token
            + dims[None, :],
            mask=live[:, None] & (dims[None, :] < HEAD_DIM),
            other=0.0,
            eviction_policy="evict_first",
        )
        scores = tl.dot(keys, query, out_dtype=tl.float32)
        scores = tl.where(valid_query[None, :], scores, 0.0)
        scores = tl.reshape(scores, (BLOCK_N, DQL_P, HEADS_P))
        score = _sum_relu_heads(scores, 2)
        tl.store(
            logits_ptr + rows[None, :] * stride_logits_row + columns[:, None],
            score,
            mask=valid_qoff[None, :]
            & (columns[:, None] < NUM_COLUMNS)
            & (columns[:, None] < visible[None, :]),
        )


def _validate_inputs(
    spec,
    q,
    k_cache,
    page_table,
    visible_blocks,
    token_topk,
    compress_ratio,
    decode_query_len,
    block_indices,
):
    if q.dtype != k_cache.dtype:
        raise ValueError("QSA decode: q and k_cache must have the same dtype")
    if q.dtype not in _QSA_SUPPORTED_DTYPES:
        raise NotImplementedError(
            f"QSA decode: unsupported dtype {q.dtype}; "
            f"supported: {_QSA_SUPPORTED_DTYPES}"
        )
    if q.ndim != 3:
        raise ValueError("QSA decode: q must be [rows, heads, head_dim]")
    if k_cache.ndim != 4 or k_cache.shape[2] != 1:
        raise ValueError("QSA decode: k_cache must be [blocks, page_size, 1, dim]")
    if page_table.ndim != 2 or page_table.dtype != torch.int32:
        raise ValueError("QSA decode: page_table must be int32 [requests, pages]")
    if visible_blocks.dtype != torch.int32:
        raise NotImplementedError(
            f"QSA decode: visible_blocks must be int32, got {visible_blocks.dtype}"
        )
    if block_indices.dtype != torch.int32:
        raise TypeError("QSA decode: block_indices must be int32")
    if (
        q.stride(-1) != 1
        or k_cache.stride(-1) != 1
        or page_table.stride(-1) != 1
        or visible_blocks.stride(0) != 1
        or block_indices.stride(-1) != 1
    ):
        raise ValueError(
            "QSA decode: tensors must be contiguous in their innermost dim"
        )
    if compress_ratio <= 0 or token_topk % compress_ratio != 0:
        raise ValueError("QSA decode: token_topk must be a multiple of ratio")
    block_topk = token_topk // compress_ratio
    if spec.block_topk_values is not None:
        if block_topk not in spec.block_topk_values:
            raise NotImplementedError(
                f"QSA decode on {spec.name} supports "
                f"block_topk={spec.block_topk_values}, got {block_topk}"
            )
    elif block_topk < 1 or block_topk > spec.max_block_topk:
        raise NotImplementedError(
            f"QSA decode: block_topk must be in [1, {spec.max_block_topk}], "
            f"got {block_topk}"
        )
    rows = q.shape[0]
    if decode_query_len <= 0 or rows % decode_query_len != 0:
        raise ValueError("QSA decode: rows must be a multiple of query len")
    num_requests = rows // decode_query_len
    if page_table.shape[0] != num_requests:
        raise ValueError("QSA decode: page_table rows must equal num_requests")
    if visible_blocks.shape != (rows,):
        raise ValueError("QSA decode: visible_blocks must match query rows")
    if block_indices.shape != (rows, block_topk):
        raise ValueError(
            f"QSA decode: block_indices must be {(rows, block_topk)}, "
            f"got {tuple(block_indices.shape)}"
        )
    if not block_indices.is_contiguous():
        raise ValueError("QSA decode: block_indices must be contiguous")
    if rows and spec.require_nonempty_cache and k_cache.shape[0] == 0:
        raise ValueError("QSA decode: k_cache must be nonempty for a nonempty batch")
    return block_topk


@dataclass(frozen=True)
class _LaunchSpec:
    name: str
    pick_score_plan: Callable = _generic_score_plan
    topk: Callable = _top_k_per_row
    check_backend: Callable = _check_top_k_per_row
    score_kind: str = "dot"
    scale_scores: bool = False
    block_topk_values: tuple = None
    max_block_topk: int = _MAX_BLOCK_TOPK
    require_nonempty_cache: bool = False


def _qsa_select_paged_decode(
    spec,
    q,
    k_cache,
    page_table,
    visible_blocks,
    token_topk,
    compress_ratio,
    decode_query_len,
    block_indices,
) -> None:
    logger.debug("GEMS_%s QSA_SELECT_PAGED_DECODE", spec.name.upper())
    block_topk = _validate_inputs(
        spec,
        q,
        k_cache,
        page_table,
        visible_blocks,
        token_topk,
        compress_ratio,
        decode_query_len,
        block_indices,
    )
    if q.shape[0] == 0:
        return
    # MetaX chooses the narrow internal exact route or the existing provider
    # after inspecting the actual logits metadata, before any TopK writes.
    if spec.name != "MetaX":
        spec.check_backend()
    logits = _score_impl(spec, q, k_cache, page_table, visible_blocks, decode_query_len)
    spec.topk(logits, visible_blocks, block_indices, block_topk)


def _build(spec):
    @functools.wraps(_qsa_select_paged_decode)
    def qsa_select_paged_decode(*args, **kwargs):
        return _qsa_select_paged_decode(spec, *args, **kwargs)

    return qsa_select_paged_decode


_GENERIC_SPEC = _LaunchSpec(name="NVIDIA")
_HYGON_SPEC = _LaunchSpec(name="Hygon", score_kind="ew", scale_scores=True)
_METAX_SPEC = _LaunchSpec(
    name="MetaX",
    topk=_metax_topk_impl,
    check_backend=_check_persistent_topk,
    score_kind="ew",
    scale_scores=True,
    block_topk_values=(512, 1024, 2048),
)
_MTHREADS_SPEC = _LaunchSpec(
    name="MUSA",
    pick_score_plan=_mthreads_score_plan,
    topk=_persistent_topk_impl,
    check_backend=_check_persistent_topk,
    block_topk_values=(512, 1024, 2048),
)
_THEAD_SPEC = _LaunchSpec(
    name="PPU",
    pick_score_plan=_thead_score_plan,
    topk=_thead_topk,
    check_backend=_check_thead,
    block_topk_values=(512, 1024, 2048),
    require_nonempty_cache=True,
)
_VENDOR_SPECS = {
    "hygon": _HYGON_SPEC,
    "metax": _METAX_SPEC,
    "mthreads": _MTHREADS_SPEC,
    "thead": _THEAD_SPEC,
}

qsa_select_paged_decode = _build(_VENDOR_SPECS.get(_VENDOR_NAME, _GENERIC_SPEC))

__all__ = ["qsa_select_paged_decode"]
