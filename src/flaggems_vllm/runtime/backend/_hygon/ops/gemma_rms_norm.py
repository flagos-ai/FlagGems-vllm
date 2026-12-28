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

"""Hygon BW1000 optimized Gemma RMSNorm.

BW1000 (gfx936, 80 CUs, Wave64) optimizations:
1. Wave64-aware warp sizing (``num_warps=1`` for single-wave intra-wave
   reduction on small/medium N without cross-warp SMEM barriers; ``num_warps=2``
   for high CU occupancy and 128-bit vectorized loads on mid-size N).
2. Equal-width two-tile single-pass kernel for non-power-of-two hidden sizes
   (1024 < N <= 8192): accumulates squared values across both tiles in
   registers and performs a single ``tl.sum`` reduction per row.
3. 2D multi-row kernel for small N and large M to amortize weight loads and
   program launch overhead.
4. Vectorized single-reduction loop kernel for ultra-wide rows (N > 16384),
   eliminating per-tile cross-warp barriers inside the K loop.
5. Cached pre-bound Triton compiled launchers (``compiled[grid]``) to eliminate
   autotuner and host launch overhead on latency-sensitive small shapes.
"""

import threading

import torch
import triton
import triton.language as tl

_LAUNCH_CACHE_LIMIT = 512
_LAUNCH_CACHE: dict[tuple, tuple] = {}
_LAUNCH_CACHE_LOCK = threading.Lock()


def _store_launch_cache(key: tuple, value: tuple) -> None:
    with _LAUNCH_CACHE_LOCK:
        if len(_LAUNCH_CACHE) >= _LAUNCH_CACHE_LIMIT:
            _LAUNCH_CACHE.pop(next(iter(_LAUNCH_CACHE)))
        _LAUNCH_CACHE[key] = value


@triton.jit(do_not_specialize=["eps"])
def _gemma_rms_norm_row_kernel(
    x_ptr,
    w_ptr,
    out_ptr,
    N: tl.constexpr,
    eps,
    BLOCK_N: tl.constexpr,
    EXACT: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    base = row * N
    offs = tl.arange(0, BLOCK_N)
    if EXACT:
        x = tl.load(x_ptr + base + offs).to(tl.float32)
        w = tl.load(w_ptr + offs).to(tl.float32)
        rrms = tl.rsqrt(tl.sum(x * x, axis=0) * (1.0 / N) + eps)
        y = x * rrms * (1.0 + w)
        tl.store(out_ptr + base + offs, y.to(out_ptr.dtype.element_ty))
    else:
        mask = offs < N
        x = tl.load(x_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        rrms = tl.rsqrt(tl.sum(x * x, axis=0) * (1.0 / N) + eps)
        y = x * rrms * (1.0 + w)
        tl.store(out_ptr + base + offs, y.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["eps"])
def _gemma_rms_norm_2tile_kernel(
    x_ptr,
    w_ptr,
    out_ptr,
    N: tl.constexpr,
    eps,
    TILE: tl.constexpr,
):
    """Single-pass two-tile kernel with one reduction for TILE < N <= 2*TILE."""
    row = tl.program_id(0).to(tl.int64)
    base = row * N
    o0 = tl.arange(0, TILE)
    o1 = TILE + o0
    m1 = o1 < N
    x0 = tl.load(x_ptr + base + o0).to(tl.float32)
    x1 = tl.load(x_ptr + base + o1, mask=m1, other=0.0).to(tl.float32)
    rrms = tl.rsqrt(tl.sum(x0 * x0 + x1 * x1, axis=0) * (1.0 / N) + eps)
    w0 = tl.load(w_ptr + o0).to(tl.float32)
    w1 = tl.load(w_ptr + o1, mask=m1, other=0.0).to(tl.float32)
    tl.store(
        out_ptr + base + o0,
        (x0 * rrms * (1.0 + w0)).to(out_ptr.dtype.element_ty),
    )
    tl.store(
        out_ptr + base + o1,
        (x1 * rrms * (1.0 + w1)).to(out_ptr.dtype.element_ty),
        mask=m1,
    )


@triton.jit(do_not_specialize=["eps"])
def _gemma_rms_norm_multirow_kernel(
    x_ptr,
    w_ptr,
    out_ptr,
    M,
    N: tl.constexpr,
    eps,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    EXACT: tl.constexpr,
):
    m_offs = tl.program_id(0).to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = m_offs < M
    n_offs = tl.arange(0, BLOCK_N)
    if EXACT:
        ld_mask = m_mask[:, None]
        w1 = 1.0 + tl.load(w_ptr + n_offs).to(tl.float32)
    else:
        n_mask = n_offs < N
        ld_mask = m_mask[:, None] & n_mask[None, :]
        w1 = 1.0 + tl.load(w_ptr + n_offs, mask=n_mask, other=0.0).to(tl.float32)
    ptrs = m_offs[:, None] * N + n_offs[None, :]
    x = tl.load(x_ptr + ptrs, mask=ld_mask, other=0.0).to(tl.float32)
    rrms = tl.rsqrt(tl.sum(x * x, axis=1) * (1.0 / N) + eps)
    y = x * rrms[:, None] * w1[None, :]
    tl.store(out_ptr + ptrs, y.to(out_ptr.dtype.element_ty), mask=ld_mask)


@triton.jit(do_not_specialize=["eps"])
def _gemma_rms_norm_loop_kernel(
    x_ptr,
    w_ptr,
    out_ptr,
    N,
    eps,
    TILE_N: tl.constexpr,
):
    """Two-pass tiled kernel for N > 16384 with a single reduction across tiles."""
    row = tl.program_id(0).to(tl.int64)
    base = row * N
    tile = tl.arange(0, TILE_N)

    acc_sq = tl.zeros((TILE_N,), dtype=tl.float32)
    for start in range(0, N, TILE_N):
        offs = start + tile
        x = tl.load(x_ptr + base + offs, mask=offs < N, other=0.0).to(tl.float32)
        acc_sq += x * x
    rrms = tl.rsqrt(tl.sum(acc_sq, axis=0) * (1.0 / N) + eps)

    for start in range(0, N, TILE_N):
        offs = start + tile
        mask = offs < N
        x = tl.load(x_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        y = x * rrms * (1.0 + w)
        tl.store(out_ptr + base + offs, y.to(out_ptr.dtype.element_ty), mask=mask)


def _select_hygon_policy(m: int, n: int) -> tuple:
    """Select (kind, param, num_warps) tuned for BW1000 Wave64."""
    block_n = triton.next_power_of_2(n)
    exact = n == block_n

    # Large-M x narrow-N: share weight loads across BLOCK_M rows per CTA.
    if n <= 256 and m >= 64:
        block_m = 8 if m >= 256 else 4
        return ("multirow", (block_m, block_n, exact), 2)
    if n <= 1152 and 64 <= m <= 512:
        return ("multirow", (2, block_n, exact), 2)

    # Ultra-wide rows: two-pass loop with single reduction.
    if block_n > 16384:
        return ("loop", (8192,), 8)

    # Single-row exact powers of two.
    if exact:
        if n <= 1024:
            nw = 1
        elif n == 2048:
            nw = 2
        elif n == 4096:
            nw = 2 if m >= 512 else 4
        elif n == 8192:
            nw = 4 if m < 64 else 8
        else:
            nw = 4 if m < 64 else 16
        return ("row", (block_n, True), nw)

    # Non-power-of-two rows in (1024, 8192]: equal-width 2-tile single-pass.
    if 1024 < n <= 8192:
        tile = triton.next_power_of_2((n + 1) // 2)
        nw = 4 if m < 64 else 2
        return ("2tile", (tile,), nw)

    # Remaining non-power-of-two rows (N <= 1024 or 8192 < N < 16384).
    if block_n <= 1024:
        nw = 1
    elif block_n <= 4096:
        nw = 2
    else:
        nw = 4 if m < 64 else 8
    return ("row", (block_n, False), nw)


def gemma_rms_norm(x: torch.Tensor, w: torch.Tensor, eps=1e-6) -> torch.Tensor:
    assert x.is_contiguous()
    assert w.is_contiguous()
    n = x.shape[-1]
    if n == 0:
        return torch.empty_like(x)
    m = x.numel() // n
    out = torch.empty_like(x)
    if m == 0:
        return out

    dev_idx = (
        x.device.index if x.device.index is not None else torch.cuda.current_device()
    )
    kind, params, num_warps = _select_hygon_policy(m, n)

    cache_key = (
        kind,
        dev_idx,
        x.dtype,
        w.dtype,
        m,
        n,
        params,
        num_warps,
        x.data_ptr() % 16 == 0,
        w.data_ptr() % 16 == 0,
        out.data_ptr() % 16 == 0,
    )
    cached = _LAUNCH_CACHE.get(cache_key)
    if cached is not None:
        runner, tail = cached
        if kind == "multirow":
            runner(x, w, out, m, n, eps, *tail)
        elif kind == "loop":
            runner(x, w, out, n, eps, *tail)
        else:
            runner(x, w, out, n, eps, *tail)
        return out

    if kind == "multirow":
        block_m, block_n, exact = params
        grid = (triton.cdiv(m, block_m), 1, 1)
        tail = (block_m, block_n, exact)
        compiled = _gemma_rms_norm_multirow_kernel[grid](
            x,
            w,
            out,
            m,
            n,
            eps,
            *tail,
            num_warps=num_warps,
        )
    elif kind == "2tile":
        (tile,) = params
        grid = (m, 1, 1)
        tail = (tile,)
        compiled = _gemma_rms_norm_2tile_kernel[grid](
            x,
            w,
            out,
            n,
            eps,
            *tail,
            num_warps=num_warps,
        )
    elif kind == "row":
        block_n, exact = params
        grid = (m, 1, 1)
        tail = (block_n, exact)
        compiled = _gemma_rms_norm_row_kernel[grid](
            x,
            w,
            out,
            n,
            eps,
            *tail,
            num_warps=num_warps,
        )
    else:
        (tile_n,) = params
        grid = (m, 1, 1)
        tail = (tile_n,)
        compiled = _gemma_rms_norm_loop_kernel[grid](
            x,
            w,
            out,
            n,
            eps,
            *tail,
            num_warps=num_warps,
        )

    _store_launch_cache(cache_key, (compiled[grid], tail))
    return out
