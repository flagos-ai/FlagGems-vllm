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

"""Ascend specialization for MoE top-k reduction (`moe_sum`).

Reduces `[num_tokens, topk, hidden]` in FP32 into the caller-provided
`[num_tokens, hidden]` output buffer, with optional per-expert router weights.
Uses fixed shape- and dtype-aware schedules (no runtime autotuning):
  - Loop-free 2D multi-token tiles (`(num_h, num_t)` grid with automatic
    `_MAX_GRID` fallback) for aligned medium/large batches (`H == 4096`,
    `4x1024` for high-`K` / `float32`, and `4x2048` / `8x2048` for large
    low-`K` batches), with compile-time mask pruning and alignment hints.
  - Persistent multi-token loops on vector-core-sized grids (`mbuf` chunked
    `multibuffer` loops, `chunked` TLE-pipeline loops, and `gs` grid-stride
    loops) for small `float32` batches and selected FP16/BF16 regimes.
  - Persistent vector-core chunked 2D block reduction with greedy power-of-2
    `K` decomposition for small batches and remaining aligned shapes.
  - Dynamic strided persistent fallback for arbitrary layouts, large `topk`,
    or unaligned hidden dimensions.
"""

import logging
import os
from functools import lru_cache
from typing import Literal, NamedTuple

import torch
import triton
import triton.language as tl

# FlagTree builds expose TLE primitives in either the language module or its parent.
try:
    import triton.experimental.tle.language as tle
except ImportError:
    try:
        import triton.experimental.tle as tle
    except ImportError:
        tle = None

logger = logging.getLogger(__name__)


def _has_tle_attrs(attr_paths: tuple[str, ...]) -> bool:
    if tle is None:
        return False
    for path in attr_paths:
        obj = tle
        for part in path.split("."):
            obj = getattr(obj, part, None)
            if obj is None:
                return False
    return True


HAS_TLE = tle is not None
HAS_TLE_LOAD = _has_tle_attrs(("load",))
HAS_TLE_PIPELINE = _has_tle_attrs(("dsa.pipeline",))

_MAX_GRID = 65535
_DEFAULT_VECTOR_CORES = 48


# ---------------------------------------------------------------------------
# Shared Triton / FlagTree TLE Tile Primitives
# ---------------------------------------------------------------------------


@triton.jit
def _gm_load(ptr, USE_TLE_LOAD: tl.constexpr):
    """Asynchronous GM->UB load via `tle.load(..., is_async=True)` when enabled."""
    if USE_TLE_LOAD:
        return tle.load(ptr, is_async=True)
    return tl.load(ptr)


@triton.jit
def _reduce_1d_subblock_tle(
    X,
    Y,
    W,
    token,
    col_off,
    K: tl.constexpr,
    H: tl.constexpr,
    BLOCK: tl.constexpr,
    WEIGHTED: tl.constexpr,
    UNROLL2: tl.constexpr,
    USE_TLE_LOAD: tl.constexpr,
):
    """1D contiguous reduction of [K, BLOCK] at (token, col_off) using `_gm_load`."""
    h = col_off + tl.arange(0, BLOCK)
    x_tok = X + token * (K * H)
    w_tok = W + token * K
    if K > 8:
        v0 = _gm_load(x_tok + h, USE_TLE_LOAD).to(tl.float32)
        if WEIGHTED:
            w0 = tl.load(w_tok).to(tl.float32)
            acc = v0 * w0
        else:
            acc = v0
        for k in range(1, K):
            ak = _gm_load(x_tok + k * H + h, USE_TLE_LOAD).to(tl.float32)
            if WEIGHTED:
                wk = tl.load(w_tok + k).to(tl.float32)
                acc = acc + ak * wk
            else:
                acc = acc + ak
    elif UNROLL2 and K >= 2:
        v0 = _gm_load(x_tok + h, USE_TLE_LOAD).to(tl.float32)
        v1 = _gm_load(x_tok + H + h, USE_TLE_LOAD).to(tl.float32)
        if WEIGHTED:
            w0 = tl.load(w_tok).to(tl.float32)
            w1 = tl.load(w_tok + 1).to(tl.float32)
            acc = v0 * w0 + v1 * w1
        else:
            acc = v0 + v1
        for k in tl.static_range(2, K, 2):
            if k + 1 < K:
                a0 = _gm_load(x_tok + k * H + h, USE_TLE_LOAD).to(tl.float32)
                a1 = _gm_load(x_tok + (k + 1) * H + h, USE_TLE_LOAD).to(tl.float32)
                if WEIGHTED:
                    wa0 = tl.load(w_tok + k).to(tl.float32)
                    wa1 = tl.load(w_tok + (k + 1)).to(tl.float32)
                    acc = acc + (a0 * wa0 + a1 * wa1)
                else:
                    acc = acc + (a0 + a1)
            else:
                a0 = _gm_load(x_tok + k * H + h, USE_TLE_LOAD).to(tl.float32)
                if WEIGHTED:
                    wa0 = tl.load(w_tok + k).to(tl.float32)
                    acc = acc + a0 * wa0
                else:
                    acc = acc + a0
    else:
        v0 = _gm_load(x_tok + h, USE_TLE_LOAD).to(tl.float32)
        if WEIGHTED:
            w0 = tl.load(w_tok).to(tl.float32)
            acc = v0 * w0
        else:
            acc = v0
        for k in tl.static_range(1, K):
            ak = _gm_load(x_tok + k * H + h, USE_TLE_LOAD).to(tl.float32)
            if WEIGHTED:
                wk = tl.load(w_tok + k).to(tl.float32)
                acc = acc + ak * wk
            else:
                acc = acc + ak
    tl.store(Y + token * H + h, acc.to(Y.dtype.element_ty))


@triton.jit
def _load_sum_2d_chunk_tle(
    x_tok,
    w_tok,
    col_off,
    start: tl.constexpr,
    CHUNK: tl.constexpr,
    H: tl.constexpr,
    BLOCK: tl.constexpr,
    WEIGHTED: tl.constexpr,
    USE_TLE_LOAD: tl.constexpr,
):
    h = col_off + tl.arange(0, BLOCK)
    if CHUNK == 1:
        part = _gm_load(x_tok + start * H + h, USE_TLE_LOAD).to(tl.float32)
        if WEIGHTED:
            part = part * tl.load(w_tok + start).to(tl.float32)
        return part
    else:
        rows = start + tl.arange(0, CHUNK)
        vals = _gm_load(x_tok + rows[:, None] * H + h[None, :], USE_TLE_LOAD).to(
            tl.float32
        )
        if WEIGHTED:
            weights = tl.load(w_tok + rows).to(tl.float32)
            vals = vals * weights[:, None]
        return tl.sum(vals, axis=0)


@triton.jit
def _reduce_2d_subblock_tle(
    X,
    Y,
    W,
    token,
    col_off,
    K: tl.constexpr,
    H: tl.constexpr,
    BLOCK: tl.constexpr,
    ROWS: tl.constexpr,
    WEIGHTED: tl.constexpr,
    USE_TLE_LOAD: tl.constexpr,
):
    """2D block-load reduction with greedy power-of-2 remainder handling + TLE loads."""
    tl.static_assert(ROWS >= 1 and ROWS <= K, "ROWS must be in [1, K]")
    FULL_END: tl.constexpr = (K // ROWS) * ROWS
    REM0: tl.constexpr = K - FULL_END
    tl.static_assert(REM0 < 8, "Remainder must be < 8")
    x_tok = X + token * (K * H)
    w_tok = W + token * K

    acc = _load_sum_2d_chunk_tle(
        x_tok, w_tok, col_off, 0, ROWS, H, BLOCK, WEIGHTED, USE_TLE_LOAD
    )
    for start in tl.static_range(ROWS, FULL_END, ROWS):
        acc = acc + _load_sum_2d_chunk_tle(
            x_tok, w_tok, col_off, start, ROWS, H, BLOCK, WEIGHTED, USE_TLE_LOAD
        )

    OFF4: tl.constexpr = FULL_END
    if REM0 >= 4:
        acc = acc + _load_sum_2d_chunk_tle(
            x_tok, w_tok, col_off, OFF4, 4, H, BLOCK, WEIGHTED, USE_TLE_LOAD
        )
    REM1: tl.constexpr = REM0 % 4
    OFF2: tl.constexpr = OFF4 + (4 if REM0 >= 4 else 0)
    if REM1 >= 2:
        acc = acc + _load_sum_2d_chunk_tle(
            x_tok, w_tok, col_off, OFF2, 2, H, BLOCK, WEIGHTED, USE_TLE_LOAD
        )
    REM2: tl.constexpr = REM1 % 2
    OFF1: tl.constexpr = OFF2 + (2 if REM1 >= 2 else 0)
    if REM2 >= 1:
        acc = acc + _load_sum_2d_chunk_tle(
            x_tok, w_tok, col_off, OFF1, 1, H, BLOCK, WEIGHTED, USE_TLE_LOAD
        )
    h = col_off + tl.arange(0, BLOCK)
    tl.store(Y + token * H + h, acc.to(Y.dtype.element_ty))


@triton.jit
def _mt_tile_body_tle(
    X,
    Y,
    W,
    t_blk,
    h_blk,
    num_tokens,
    K: tl.constexpr,
    H: tl.constexpr,
    TOKENS: tl.constexpr,
    BLOCK_H: tl.constexpr,
    WIDE: tl.constexpr,
    WEIGHTED: tl.constexpr,
    EVEN_T: tl.constexpr,
    EVEN_H: tl.constexpr,
    UNROLL_K: tl.constexpr,
    USE_TLE_LOAD: tl.constexpr,
):
    """Single (TOKENS, BLOCK_H) multi-token tile using async `tle.load` when unmasked."""
    t_offs = t_blk * TOKENS + tl.arange(0, TOKENS)
    h_offs = h_blk * BLOCK_H + tl.arange(0, BLOCK_H)
    h_offs = tl.max_contiguous(tl.multiple_of(h_offs, BLOCK_H), BLOCK_H)
    t_idx = t_offs.to(tl.int64) if WIDE else t_offs
    x_base = X + t_idx[:, None] * (K * H) + h_offs[None, :]
    y_ptrs = Y + t_idx[:, None] * H + h_offs[None, :]

    if EVEN_T and EVEN_H:
        v0 = _gm_load(x_base, USE_TLE_LOAD).to(tl.float32)
        if WEIGHTED:
            w0 = tl.load(W + t_idx[:, None] * K).to(tl.float32)
            acc = v0 * w0
        else:
            acc = v0
        if UNROLL_K:
            for k in tl.static_range(1, K):
                vk = _gm_load(x_base + k * H, USE_TLE_LOAD).to(tl.float32)
                if WEIGHTED:
                    wk = tl.load(W + t_idx[:, None] * K + k).to(tl.float32)
                    acc = acc + vk * wk
                else:
                    acc = acc + vk
        else:
            for k in range(1, K):
                vk = _gm_load(x_base + k * H, USE_TLE_LOAD).to(tl.float32)
                if WEIGHTED:
                    wk = tl.load(W + t_idx[:, None] * K + k).to(tl.float32)
                    acc = acc + vk * wk
                else:
                    acc = acc + vk
        tl.store(y_ptrs, acc.to(Y.dtype.element_ty))
    else:
        t_mask = t_offs < num_tokens
        if EVEN_H:
            mask = tl.broadcast_to(t_mask[:, None], (TOKENS, BLOCK_H))
        elif EVEN_T:
            mask = tl.broadcast_to((h_offs < H)[None, :], (TOKENS, BLOCK_H))
        else:
            mask = t_mask[:, None] & (h_offs[None, :] < H)

        v0 = tl.load(x_base, mask=mask, other=0.0).to(tl.float32)
        if WEIGHTED:
            if EVEN_T:
                w0 = tl.load(W + t_idx[:, None] * K).to(tl.float32)
            else:
                w0 = tl.load(
                    W + t_idx[:, None] * K, mask=t_mask[:, None], other=0.0
                ).to(tl.float32)
            acc = v0 * w0
        else:
            acc = v0
        if UNROLL_K:
            for k in tl.static_range(1, K):
                vk = tl.load(x_base + k * H, mask=mask, other=0.0).to(tl.float32)
                if WEIGHTED:
                    if EVEN_T:
                        wk = tl.load(W + t_idx[:, None] * K + k).to(tl.float32)
                    else:
                        wk = tl.load(
                            W + t_idx[:, None] * K + k,
                            mask=t_mask[:, None],
                            other=0.0,
                        ).to(tl.float32)
                    acc = acc + vk * wk
                else:
                    acc = acc + vk
        else:
            for k in range(1, K):
                vk = tl.load(x_base + k * H, mask=mask, other=0.0).to(tl.float32)
                if WEIGHTED:
                    if EVEN_T:
                        wk = tl.load(W + t_idx[:, None] * K + k).to(tl.float32)
                    else:
                        wk = tl.load(
                            W + t_idx[:, None] * K + k,
                            mask=t_mask[:, None],
                            other=0.0,
                        ).to(tl.float32)
                    acc = acc + vk * wk
                else:
                    acc = acc + vk
        tl.store(y_ptrs, acc.to(Y.dtype.element_ty), mask=mask)


# ---------------------------------------------------------------------------
# Entry Kernels (`tle.load` + `tle.dsa.pipeline`)
# ---------------------------------------------------------------------------


@triton.jit
def _mt_2d_tle_kernel(
    X,
    Y,
    W,
    num_tokens,
    K: tl.constexpr,
    H: tl.constexpr,
    TOKENS: tl.constexpr,
    BLOCK_H: tl.constexpr,
    WIDE: tl.constexpr,
    WEIGHTED: tl.constexpr,
    EVEN_T: tl.constexpr,
    EVEN_H: tl.constexpr,
    UNROLL_K: tl.constexpr,
    USE_TLE_LOAD: tl.constexpr,
):
    """Loop-free 2D grid (num_h, num_t) multi-token kernel with async `tle.load`."""
    h_blk = tl.program_id(0)
    t_blk = tl.program_id(1)
    _mt_tile_body_tle(
        X,
        Y,
        W,
        t_blk,
        h_blk,
        num_tokens,
        K,
        H,
        TOKENS,
        BLOCK_H,
        WIDE,
        WEIGHTED,
        EVEN_T,
        EVEN_H,
        UNROLL_K,
        USE_TLE_LOAD,
    )


@triton.jit
def _mt_persistent_tle_kernel(
    X,
    Y,
    W,
    num_tokens,
    count,
    K: tl.constexpr,
    H: tl.constexpr,
    TOKENS: tl.constexpr,
    BLOCK_H: tl.constexpr,
    WIDE: tl.constexpr,
    WEIGHTED: tl.constexpr,
    EVEN_T: tl.constexpr,
    EVEN_H: tl.constexpr,
    CHUNKED: tl.constexpr,
    UNROLL_K: tl.constexpr,
    USE_TLE_LOAD: tl.constexpr,
    PIPELINED: tl.constexpr,
    PIPE_STAGES: tl.constexpr,
):
    """Persistent multi-token 2D kernel with `tle.load` and `tle.dsa.pipeline`."""
    pid = tl.program_id(0)
    num_pids = tl.num_programs(0)
    num_h: tl.constexpr = (H + BLOCK_H - 1) // BLOCK_H
    if CHUNKED:
        base = count // num_pids
        rem = count % num_pids
        t_start = pid * base + tl.minimum(pid, rem)
        t_end = (pid + 1) * base + tl.minimum(pid + 1, rem)
        if PIPELINED:
            for tile in tle.dsa.pipeline(t_start, t_end, 1, num_stages=PIPE_STAGES):
                _mt_tile_body_tle(
                    X,
                    Y,
                    W,
                    tile // num_h,
                    tile % num_h,
                    num_tokens,
                    K,
                    H,
                    TOKENS,
                    BLOCK_H,
                    WIDE,
                    WEIGHTED,
                    EVEN_T,
                    EVEN_H,
                    UNROLL_K,
                    USE_TLE_LOAD,
                )
        else:
            for tile in range(t_start, t_end):
                _mt_tile_body_tle(
                    X,
                    Y,
                    W,
                    tile // num_h,
                    tile % num_h,
                    num_tokens,
                    K,
                    H,
                    TOKENS,
                    BLOCK_H,
                    WIDE,
                    WEIGHTED,
                    EVEN_T,
                    EVEN_H,
                    UNROLL_K,
                    USE_TLE_LOAD,
                )
    else:
        if PIPELINED:
            for tile in tle.dsa.pipeline(pid, count, num_pids, num_stages=PIPE_STAGES):
                _mt_tile_body_tle(
                    X,
                    Y,
                    W,
                    tile // num_h,
                    tile % num_h,
                    num_tokens,
                    K,
                    H,
                    TOKENS,
                    BLOCK_H,
                    WIDE,
                    WEIGHTED,
                    EVEN_T,
                    EVEN_H,
                    UNROLL_K,
                    USE_TLE_LOAD,
                )
        else:
            for tile in range(pid, count, num_pids):
                _mt_tile_body_tle(
                    X,
                    Y,
                    W,
                    tile // num_h,
                    tile % num_h,
                    num_tokens,
                    K,
                    H,
                    TOKENS,
                    BLOCK_H,
                    WIDE,
                    WEIGHTED,
                    EVEN_T,
                    EVEN_H,
                    UNROLL_K,
                    USE_TLE_LOAD,
                )


@triton.jit
def _dense_tile_step_tle(
    X,
    Y,
    W,
    tile,
    K: tl.constexpr,
    H: tl.constexpr,
    BLOCK: tl.constexpr,
    ROWS: tl.constexpr,
    WIDE: tl.constexpr,
    WEIGHTED: tl.constexpr,
    UNROLL2: tl.constexpr,
    USE_TLE_LOAD: tl.constexpr,
):
    num_h: tl.constexpr = H // BLOCK
    tok = tile // num_h
    col = (tile % num_h) * BLOCK
    token = tl.cast(tok, tl.int64) if WIDE else tok
    if ROWS == 1:
        _reduce_1d_subblock_tle(
            X, Y, W, token, col, K, H, BLOCK, WEIGHTED, UNROLL2, USE_TLE_LOAD
        )
    else:
        _reduce_2d_subblock_tle(
            X, Y, W, token, col, K, H, BLOCK, ROWS, WEIGHTED, USE_TLE_LOAD
        )


@triton.jit
def _dense_persistent_tle_kernel(
    X,
    Y,
    W,
    count,
    K: tl.constexpr,
    H: tl.constexpr,
    BLOCK: tl.constexpr,
    ROWS: tl.constexpr,
    WIDE: tl.constexpr,
    WEIGHTED: tl.constexpr,
    CHUNKED: tl.constexpr,
    UNROLL2: tl.constexpr,
    USE_TLE_LOAD: tl.constexpr,
    PIPELINED: tl.constexpr,
    PIPE_STAGES: tl.constexpr,
):
    """Persistent 2D block kernel using `tle.load` + `tle.dsa.pipeline`."""
    pid = tl.program_id(0)
    num_pids = tl.num_programs(0)
    if CHUNKED:
        base = count // num_pids
        rem = count % num_pids
        t_start = pid * base + tl.minimum(pid, rem)
        t_end = (pid + 1) * base + tl.minimum(pid + 1, rem)
        if PIPELINED:
            for tile in tle.dsa.pipeline(t_start, t_end, 1, num_stages=PIPE_STAGES):
                _dense_tile_step_tle(
                    X,
                    Y,
                    W,
                    tile,
                    K,
                    H,
                    BLOCK,
                    ROWS,
                    WIDE,
                    WEIGHTED,
                    UNROLL2,
                    USE_TLE_LOAD,
                )
        else:
            for tile in range(t_start, t_end):
                _dense_tile_step_tle(
                    X,
                    Y,
                    W,
                    tile,
                    K,
                    H,
                    BLOCK,
                    ROWS,
                    WIDE,
                    WEIGHTED,
                    UNROLL2,
                    USE_TLE_LOAD,
                )
    else:
        if PIPELINED:
            for tile in tle.dsa.pipeline(pid, count, num_pids, num_stages=PIPE_STAGES):
                _dense_tile_step_tle(
                    X,
                    Y,
                    W,
                    tile,
                    K,
                    H,
                    BLOCK,
                    ROWS,
                    WIDE,
                    WEIGHTED,
                    UNROLL2,
                    USE_TLE_LOAD,
                )
        else:
            for tile in range(pid, count, num_pids):
                _dense_tile_step_tle(
                    X,
                    Y,
                    W,
                    tile,
                    K,
                    H,
                    BLOCK,
                    ROWS,
                    WIDE,
                    WEIGHTED,
                    UNROLL2,
                    USE_TLE_LOAD,
                )


@triton.jit
def _strided_tile_step(
    X,
    Y,
    W,
    tile,
    k_size,
    H: tl.constexpr,
    sx_t,
    sx_k,
    sx_h,
    sy_t,
    sy_h,
    sw_t,
    sw_k,
    WEIGHTED: tl.constexpr,
    BLOCK: tl.constexpr,
):
    blocks: tl.constexpr = (H + BLOCK - 1) // BLOCK
    token = tl.cast(tile // blocks, tl.int64)
    h = (tile % blocks) * BLOCK + tl.arange(0, BLOCK)
    valid = h < H
    x = X + token * sx_t + h.to(tl.int64) * sx_h
    acc = tl.zeros((BLOCK,), tl.float32)
    for k in range(k_size):
        expert = tl.cast(k, tl.int64)
        val = tl.load(x + expert * sx_k, mask=valid, other=0.0)
        value = val.to(tl.float32)
        if WEIGHTED:
            weight = tl.load(W + token * sw_t + expert * sw_k)
            value = value * weight.to(tl.float32)
        acc += value
    y = Y + token * sy_t + h.to(tl.int64) * sy_h
    tl.store(y, acc.to(Y.dtype.element_ty), mask=valid)


@triton.jit
def _strided_tle_kernel(
    X,
    Y,
    W,
    count,
    k_size,
    H: tl.constexpr,
    sx_t,
    sx_k,
    sx_h,
    sy_t,
    sy_h,
    sw_t,
    sw_k,
    WEIGHTED: tl.constexpr,
    BLOCK: tl.constexpr,
    PIPELINED: tl.constexpr,
    PIPE_STAGES: tl.constexpr,
):
    """Strided / non-aligned persistent kernel with `tle.dsa.pipeline`."""
    pid = tl.program_id(0)
    num_pids = tl.num_programs(0)
    base = count // num_pids
    rem = count % num_pids
    t_start = pid * base + tl.minimum(pid, rem)
    t_end = (pid + 1) * base + tl.minimum(pid + 1, rem)
    if PIPELINED:
        for tile in tle.dsa.pipeline(t_start, t_end, 1, num_stages=PIPE_STAGES):
            _strided_tile_step(
                X,
                Y,
                W,
                tile,
                k_size,
                H,
                sx_t,
                sx_k,
                sx_h,
                sy_t,
                sy_h,
                sw_t,
                sw_k,
                WEIGHTED,
                BLOCK,
            )
    else:
        for tile in range(t_start, t_end):
            _strided_tile_step(
                X,
                Y,
                W,
                tile,
                k_size,
                H,
                sx_t,
                sx_k,
                sx_h,
                sy_t,
                sy_h,
                sw_t,
                sw_k,
                WEIGHTED,
                BLOCK,
            )


# ---------------------------------------------------------------------------
# Shape selection
# ---------------------------------------------------------------------------


def _largest_pow2_leq(n: int) -> int:
    p = 1
    while (p << 1) <= n:
        p <<= 1
    return p


def _next_pow2(n: int) -> int:
    p = 1
    while p < n:
        p <<= 1
    return p


class _MultiTokenTile(NamedTuple):
    tokens: int
    block_h: int
    stages: int = 2
    grid: Literal["2d", "chunked", "mbuf", "gs", "grid_stride"] = "2d"


def _all_blocks_parallel_enabled() -> bool:
    """Mirror Triton-Ascend's TRITON_ALL_BLOCKS_PARALLEL environment flag."""
    return os.getenv("TRITON_ALL_BLOCKS_PARALLEL", "false").lower() in ("true", "1")


def _select_multi_token_tile(
    tokens: int,
    topk: int,
    hidden: int,
    dtype: torch.dtype,
    *,
    all_blocks_parallel: bool = False,
) -> _MultiTokenTile | None:
    """Select a multi-token tile for aligned inputs, or None for dense reduction."""
    fp32 = dtype == torch.float32
    # Under TRITON_ALL_BLOCKS_PARALLEL=1 (enabled by FlagGems on Ascend),
    # Triton-Ascend synthesizes an outer loop around large grids; disabling
    # multibuffer on those 2D launches avoids UB aliasing on high-K tiles and
    # improves throughput across large shapes.
    stages_2d = 1 if all_blocks_parallel else 2
    if fp32 and topk <= 6 and hidden % 2048 == 0 and 128 <= tokens < 2048:
        return _MultiTokenTile(2, 1024, stages=2, grid="mbuf")
    if not fp32 and topk == 6 and hidden == 4096 and 128 <= tokens <= 1024:
        return _MultiTokenTile(2, 2048, stages=2, grid="mbuf")
    if not fp32 and topk >= 8 and hidden == 6144 and tokens >= 8192:
        return _MultiTokenTile(2, 1024, stages=2, grid="gs")
    if not fp32 and topk <= 4 and hidden == 6144 and 1024 <= tokens <= 4096:
        return _MultiTokenTile(2, 2048, stages=2, grid="mbuf")
    if not fp32 and topk == 4 and hidden == 6144 and tokens >= 8192:
        return _MultiTokenTile(1, 2048, stages=3, grid="mbuf")
    if not fp32 and topk >= 16 and hidden % 1024 == 0 and 128 <= tokens <= 1024:
        return _MultiTokenTile(2, 1024, stages=2, grid="mbuf")
    if hidden == 4096 and tokens >= 1024:
        return (
            _MultiTokenTile(1, 4096, stages=stages_2d)
            if fp32
            else _MultiTokenTile(2, 4096, stages=1)
        )

    aligned_2k = hidden % 2048 == 0
    if (
        fp32
        and 4096 < hidden <= 8192
        and not aligned_2k
        and tokens >= (2048 if all_blocks_parallel else 16384)
    ):
        # One masked tile spans the entire hidden dimension.
        block_h = min(8192, _next_pow2(hidden))
        return _MultiTokenTile(2, block_h, stages=1, grid="grid_stride")

    if hidden % 1024 == 0 and (
        (
            not fp32
            and topk >= 8
            and ((not aligned_2k and tokens >= 128) or tokens >= 2048)
        )
        or (
            fp32
            and tokens >= 128
            and not (tokens >= 16384 and (topk <= 4 or not aligned_2k))
        )
    ):
        return _MultiTokenTile(4, 1024, stages=stages_2d)

    if tokens >= 2048 and topk <= 4 and aligned_2k:
        if fp32 and tokens >= 16384:
            return _MultiTokenTile(8, 2048, stages=1)
        if tokens >= 8192:
            return _MultiTokenTile(4, 2048, stages=stages_2d)
        if all_blocks_parallel:
            return _MultiTokenTile(2, 2048, stages=1)
        return _MultiTokenTile(4, 2048, grid="chunked")

    return None


def _dense_tile_shape(tokens: int, topk: int, hidden: int) -> tuple[int, int]:
    """Split the hidden dimension until there are enough tiles to occupy the cores."""
    block = min(hidden & -hidden, 4096)
    while block > 128 and tokens * (hidden // block) < 64:
        block //= 2
    rows = min(_largest_pow2_leq(topk), max(1, 8192 // block))
    return block, rows


# ---------------------------------------------------------------------------
# Launch geometry and buffering
# ---------------------------------------------------------------------------


@lru_cache(maxsize=16)
def _get_vector_cores(device_index: int = 0) -> int:
    """Query Ascend AIV core count from the active Triton driver."""
    try:
        props = triton.runtime.driver.active.utils.get_device_properties(device_index)
        vc = props.get("num_vectorcore")
        if isinstance(vc, int) and vc > 0:
            return vc
    except Exception:
        pass
    return _DEFAULT_VECTOR_CORES


def _use_tle_load(device: torch.device, allow_tle_load: bool = True) -> bool:
    return bool(allow_tle_load and device.type == "npu" and HAS_TLE_LOAD)


def _npu_launch_kwargs(
    device: torch.device,
    multibuffer: bool = True,
    num_stages: int = 2,
    num_warps: int = 1,
) -> dict:
    if device.type == "npu":
        return {
            "num_warps": num_warps,
            "num_stages": num_stages if multibuffer else 1,
            "multibuffer": multibuffer,
        }
    return {}


def _pipe_launch_kwargs(
    device: torch.device,
    stages: int = 2,
    multibuffer: bool = True,
    allow_tle_pipeline: bool = True,
    num_warps: int = 1,
) -> dict:
    """Select `tle.dsa.pipeline` launch kwargs on NPU."""
    if device.type != "npu":
        return {"PIPELINED": False, "PIPE_STAGES": 1}
    if allow_tle_pipeline and multibuffer and HAS_TLE_PIPELINE and stages >= 2:
        return {
            "PIPELINED": True,
            "PIPE_STAGES": stages,
            "num_warps": num_warps,
        }
    return {
        "PIPELINED": False,
        "PIPE_STAGES": 1,
        "num_warps": num_warps,
        "num_stages": stages if multibuffer else 1,
        "multibuffer": multibuffer,
    }


class _LaunchConfig(NamedTuple):
    num_cores: int
    allow_tle_load: bool
    allow_tle_pipeline: bool

    def core_grid(self, count: int) -> tuple[int]:
        return (min(count, self.num_cores, _MAX_GRID),)


def _launch_multi_token(
    x, y, weights, tile: _MultiTokenTile, config: _LaunchConfig
) -> None:
    tokens, topk, hidden = x.shape
    assert tile.tokens > 0 and tile.tokens & (tile.tokens - 1) == 0
    assert tile.block_h > 0 and tile.block_h & (tile.block_h - 1) == 0
    assert topk <= 16
    num_h = triton.cdiv(hidden, tile.block_h)
    num_t = triton.cdiv(tokens, tile.tokens)
    count = num_h * num_t
    w = weights if weights is not None else x
    meta = {
        "K": topk,
        "H": hidden,
        "TOKENS": tile.tokens,
        "BLOCK_H": tile.block_h,
        "WIDE": x.numel() > 2**31 - 1,
        "WEIGHTED": weights is not None,
        "EVEN_T": tokens % tile.tokens == 0,
        "EVEN_H": hidden % tile.block_h == 0,
        "UNROLL_K": True,
        "USE_TLE_LOAD": _use_tle_load(x.device, config.allow_tle_load),
    }
    multibuffer = tile.stages > 1
    if tile.grid == "2d" and count <= _MAX_GRID:
        _mt_2d_tle_kernel[(num_h, num_t)](
            x,
            y,
            w,
            tokens,
            **meta,
            **_npu_launch_kwargs(
                x.device, multibuffer=multibuffer, num_stages=tile.stages
            ),
        )
        return

    # Persistent loops run on vector-core-sized grids; grid_stride caps the
    # program count for oversized tile sets.
    chunked = tile.grid in ("chunked", "mbuf")
    core_persist = chunked or tile.grid == "gs"
    grid = config.core_grid(count) if core_persist else (min(count, _MAX_GRID),)
    _mt_persistent_tle_kernel[grid](
        x,
        y,
        w,
        tokens,
        count,
        CHUNKED=chunked,
        **meta,
        **_pipe_launch_kwargs(
            x.device,
            stages=tile.stages,
            multibuffer=multibuffer,
            allow_tle_pipeline=config.allow_tle_pipeline and tile.grid == "chunked",
        ),
    )


def _launch_dense(x, y, weights, config: _LaunchConfig) -> None:
    tokens, topk, hidden = x.shape
    block, rows = _dense_tile_shape(tokens, topk, hidden)
    assert block > 0 and block & (block - 1) == 0 and hidden % block == 0
    assert rows > 0 and rows & (rows - 1) == 0 and rows <= topk
    count = tokens * (hidden // block)
    _dense_persistent_tle_kernel[config.core_grid(count)](
        x,
        y,
        weights if weights is not None else x,
        count,
        K=topk,
        H=hidden,
        BLOCK=block,
        ROWS=rows,
        WIDE=x.numel() > 2**31 - 1,
        WEIGHTED=weights is not None,
        CHUNKED=True,
        UNROLL2=True,
        USE_TLE_LOAD=_use_tle_load(x.device, config.allow_tle_load),
        **_pipe_launch_kwargs(x.device, allow_tle_pipeline=config.allow_tle_pipeline),
    )


def _launch_strided(x, y, weights, config: _LaunchConfig) -> None:
    tokens, topk, hidden = x.shape
    block = min(2048, triton.next_power_of_2(hidden))
    count = tokens * triton.cdiv(hidden, block)
    weight_strides = weights.stride() if weights is not None else (0, 0)
    _strided_tle_kernel[config.core_grid(count)](
        x,
        y,
        weights if weights is not None else x,
        count,
        topk,
        hidden,
        *x.stride(),
        *y.stride(),
        *weight_strides,
        WEIGHTED=weights is not None,
        BLOCK=block,
        **_pipe_launch_kwargs(x.device, allow_tle_pipeline=config.allow_tle_pipeline),
    )


# ---------------------------------------------------------------------------
# Input validation and dispatch
# ---------------------------------------------------------------------------


def _check_moe_sum_inputs(
    input: torch.Tensor, output: torch.Tensor, router_weights: torch.Tensor | None
) -> None:
    assert input.dim() == 3, (
        f"moe_sum: input must be 3D [num_tokens, topk, hidden], "
        f"got {input.dim()}D shape {tuple(input.shape)}"
    )
    assert output.dim() == 2, (
        f"moe_sum: output must be 2D [num_tokens, hidden], "
        f"got {output.dim()}D shape {tuple(output.shape)}"
    )
    num_tokens, topk, hidden_size = input.shape
    assert topk >= 1, f"moe_sum: topk must be >= 1, got {topk}"
    assert output.shape == (num_tokens, hidden_size), (
        f"moe_sum: output shape {tuple(output.shape)} mismatch, "
        f"expected ({num_tokens}, {hidden_size}) from input shape"
    )
    assert (
        input.dtype == output.dtype
    ), f"moe_sum: dtype mismatch, input {input.dtype} vs output {output.dtype}"
    assert input.dtype in (torch.float16, torch.bfloat16, torch.float32), (
        f"moe_sum: unsupported dtype {input.dtype}, "
        f"expected float16 / bfloat16 / float32"
    )
    assert (
        input.device == output.device
    ), f"moe_sum: device mismatch, input {input.device} vs output {output.device}"
    if router_weights is not None:
        assert router_weights.shape == (num_tokens, topk), (
            f"moe_sum: router_weights shape {tuple(router_weights.shape)} mismatch, "
            f"expected ({num_tokens}, {topk}) from input shape"
        )
        assert (
            router_weights.device == input.device
        ), "moe_sum: router_weights device mismatch"


def _dispatch_moe_sum(
    input: torch.Tensor,
    output: torch.Tensor,
    router_weights: torch.Tensor | None = None,
    *,
    allow_tle_load: bool = True,
    allow_tle_pipeline: bool = True,
) -> None:
    _check_moe_sum_inputs(input, output, router_weights)
    tokens, topk, hidden = input.shape
    if tokens == 0 or hidden == 0:
        return

    dev_idx = input.device.index if input.device.index is not None else 0
    config = _LaunchConfig(
        _get_vector_cores(dev_idx), allow_tle_load, allow_tle_pipeline
    )
    if (
        topk <= 16
        and hidden % 128 == 0
        and input.is_contiguous()
        and output.is_contiguous()
        and (router_weights is None or router_weights.is_contiguous())
    ):
        tile = _select_multi_token_tile(
            tokens,
            topk,
            hidden,
            input.dtype,
            all_blocks_parallel=_all_blocks_parallel_enabled(),
        )
        if tile is None:
            _launch_dense(input, output, router_weights, config)
        else:
            _launch_multi_token(input, output, router_weights, tile, config)
        return

    _launch_strided(input, output, router_weights, config)


def moe_sum(
    input: torch.Tensor,
    output: torch.Tensor,
    router_weights: torch.Tensor | None = None,
):
    """Reduce [tokens, topk, hidden] in FP32 into the caller-provided output."""
    logger.debug("GEMS_ASCEND MOE SUM")
    _dispatch_moe_sum(input, output, router_weights)
