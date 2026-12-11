# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""MThreads (MTT S5000) ``try_low_latency_gemm`` for Kimi-K3 decode projections.

Same vLLM 0.32 interface, token table and ``None`` fallback as
``flaggems_vllm.ops.try_low_latency_gemm``, tuned for the S5000 (MUSA, 60 SMs,
warp size 32, ~1.2 TB/s copy bandwidth):

* ``M == 1`` runs a streaming dot-product kernel: each program owns
  ``BLOCK_N`` output columns, streams the ``[BLOCK_N, BLOCK_K]`` weight tile once
  and reuses the single activation chunk.  A skinny GEMM at ``M == 1`` is a
  weight-read plus a multiply-accumulate, so this is the memory-optimal shape
  of the problem and it measures faster than the ``tl.dot`` path on every M=1
  projection.
* ``2 <= M <= 16`` runs a ``tl.dot`` kernel that loads the weight tile in
  ``[BLOCK_N, BLOCK_K]`` order (contiguous along K) and transposes only the tiny
  activation tile, so the weight stream stays vectorized.  ``BLOCK_M = 16``
  covers the whole decode batch without extra weight traffic.
* The ``N = 6288`` shapes have a row stride that is not 128-byte aligned, which
  makes the MMA tile loads uncoalesced; they use the vector paths instead.
* The mid-size and unaligned projections that measured slower on the MMA path
  run a row-unrolled kernel for ``2 <= M <= 4``: one elementwise
  ``[BLOCK_N, BLOCK_K]`` accumulator per row, reduced once after the K loop, so
  the loop body is loads plus FMA with no cross-lane reduction.
* Narrow projections split the reduction over K: ``x[M, K] @ weight[N, K].T``
  only has ``N / BLOCK_N`` independent tiles, which leaves most of the 60 SMs
  idle.  Split-K writes FP32 partials that a small second kernel reduces into
  the BF16 output (the same structure as the Hopper specialization).
* ``BLOCK_N`` divides ``N`` and ``BLOCK_K`` divides ``K`` for every entry of the
  measured tables, so the weight tile is loaded without a mask.  Masking that
  load costs ~40 % on this backend.
* Configs are measured on the S5000 over the vLLM 0.32 SM90 projection table,
  one entry per ``(N, K)`` and separately for ``M == 1`` / ``M > 1``.
* Compiled kernels are cached per launch specialization, so repeat calls skip
  Triton's per-call signature hashing; at these token counts the host dispatch
  would otherwise be a large fraction of the measured time.

The benchmark compares against the optest vLLM 0.32 recording on H800 with the
S5000 achievable-bandwidth factor (0.42387), matching the other MThreads
equivalent-performance benchmarks.
"""

import torch
import triton
import triton.language as tl

from flaggems_vllm.ops.try_low_latency_gemm import (
    PROJECTIONS,
    RESIDUAL_PROJECTIONS,
    _batch_invariant_enabled,
    _residual_ok,
    _runtime_ok,
)
from flaggems_vllm.ops.try_low_latency_gemm import (
    try_low_latency_gemm as _generic_try_low_latency_gemm,
)
from flaggems_vllm.runtime import torch_device_fn

BLOCK_M = 16
REDUCE_BLOCK = 1024

# M == 1: local (N, K) -> (BLOCK_N, BLOCK_K, num_warps, num_stages, SPLIT_K)
# measured on the S5000.
_DP_CONFIGS = {
    (1536, 128): (32, 128, 8, 3, 1),
    (3072, 128): (16, 128, 8, 4, 1),
    (1536, 7168): (16, 256, 8, 3, 1),
    (3072, 7168): (16, 256, 8, 2, 1),
    (2112, 7168): (16, 256, 8, 2, 1),
    (2304, 1536): (16, 128, 8, 2, 1),
    (4608, 1536): (16, 256, 8, 3, 1),
    (3584, 7168): (16, 256, 8, 2, 1),
    (6288, 7168): (16, 128, 8, 2, 1),
    (12448, 7168): (16, 256, 8, 2, 1),
    (7168, 768): (16, 128, 8, 3, 1),
    (7168, 1536): (16, 128, 8, 4, 1),
    (7168, 3072): (16, 256, 8, 3, 1),
    (7168, 3584): (16, 128, 8, 3, 1),
    (7168, 4224): (16, 128, 8, 3, 1),
    (7168, 8448): (16, 128, 4, 4, 1),
    (7168, 14336): (16, 128, 4, 4, 1),
    (20480, 7168): (16, 128, 4, 2, 2),
}

# M > 1: local (N, K) -> (kernel, BLOCK_N, BLOCK_K, num_warps, num_stages,
# SPLIT_K).  ``kernel`` is "dot" for the MMA path, "gv" for the vector row-loop
# path and "row" for the row-unrolled elementwise accumulators (2 <= M <= 4).
_MN_CONFIGS = {
    (1536, 128): ("dot", 64, 128, 4, 2, 1),
    (3072, 128): ("dot", 64, 128, 4, 2, 1),
    (1536, 7168): ("dot", 64, 256, 4, 2, 2),
    (3072, 7168): ("dot", 64, 256, 4, 2, 2),
    (2112, 7168): ("dot", 64, 256, 4, 2, 2),
    (2304, 1536): ("dot", 64, 128, 4, 2, 1),
    (4608, 1536): ("dot", 64, 128, 4, 2, 1),
    (3584, 7168): ("row", 8, 128, 8, 2, 1),
    (6288, 7168): ("row", 16, 128, 8, 3, 1),
    (12448, 7168): ("row", 16, 32, 4, 2, 1),
    (7168, 768): ("dot", 64, 128, 4, 2, 1),
    (7168, 1536): ("row", 16, 128, 8, 3, 1),
    (7168, 3072): ("dot", 64, 256, 4, 2, 1),
    (7168, 3584): ("dot", 64, 128, 4, 2, 1),
    (7168, 4224): ("row", 16, 128, 8, 2, 1),
    (7168, 8448): ("row", 16, 128, 8, 3, 1),
    (7168, 14336): ("dot", 64, 256, 4, 2, 1),
    (20480, 7168): ("dot", 64, 128, 4, 2, 2),
}

# Compiled runners keyed by the launch specialization.  Only pointer alignment
# bits and the integer/constexpr values select a compiled kernel, so a new
# activation tensor still hits the same entry.
_RUNNERS = {}
_MAX_RUNNERS = 1024


def _aligned(tensor):
    return tensor.data_ptr() % 16 == 0


@triton.jit
def _dp_kernel(
    x_ptr,
    w_ptr,
    out_ptr,
    residual_ptr,
    N,
    K,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SPLIT_K: tl.constexpr,
    HAS_RESIDUAL: tl.constexpr,
):
    """M == 1: stream the weight once, reduce it against the activation row."""
    pid = tl.program_id(0)
    num_n = tl.cdiv(N, BLOCK_N)
    pid_n = pid % num_n
    pid_k = pid // num_n
    k_per = (K // BLOCK_K // SPLIT_K) * BLOCK_K
    k_start = pid_k * k_per
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    x_ptrs = x_ptr + k_start + offs_k
    w_ptrs = w_ptr + offs_n[:, None] * K + k_start + offs_k[None, :]
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for _ in range(K // BLOCK_K // SPLIT_K):
        x = tl.load(x_ptrs)
        w = tl.load(w_ptrs)
        acc += tl.sum(w.to(tl.float32) * x.to(tl.float32)[None, :], axis=1)
        x_ptrs += BLOCK_K
        w_ptrs += BLOCK_K
    if SPLIT_K == 1:
        if HAS_RESIDUAL:
            acc += tl.load(residual_ptr + offs_n).to(tl.float32)
        tl.store(out_ptr + offs_n, acc.to(tl.bfloat16))
    else:
        tl.store(out_ptr + pid_k * N + offs_n, acc)


@triton.jit
def _dot_kernel(
    x_ptr,
    w_ptr,
    out_ptr,
    residual_ptr,
    M,
    N,
    K,
    stride_xm,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SPLIT_K: tl.constexpr,
    HAS_RESIDUAL: tl.constexpr,
):
    """2 <= M <= 16 through the MMA path."""
    pid = tl.program_id(0)
    num_n = tl.cdiv(N, BLOCK_N)
    pid_n = pid % num_n
    pid_k = pid // num_n
    k_per = (K // BLOCK_K // SPLIT_K) * BLOCK_K
    k_start = pid_k * k_per
    offs_m = tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    x_ptrs = x_ptr + offs_m[:, None] * stride_xm + k_start + offs_k[None, :]
    w_ptrs = w_ptr + offs_n[:, None] * K + k_start + offs_k[None, :]
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(K // BLOCK_K // SPLIT_K):
        x = tl.load(x_ptrs, mask=offs_m[:, None] < M, other=0.0)
        w = tl.load(w_ptrs)
        acc = tl.dot(x, tl.trans(w), acc)
        x_ptrs += BLOCK_K
        w_ptrs += BLOCK_K
    mask = offs_m[:, None] < M
    if SPLIT_K == 1:
        if HAS_RESIDUAL:
            acc += tl.load(
                residual_ptr + offs_m[:, None] * N + offs_n[None, :],
                mask=mask,
                other=0.0,
            ).to(tl.float32)
        tl.store(
            out_ptr + offs_m[:, None] * N + offs_n[None, :],
            acc.to(tl.bfloat16),
            mask=mask,
        )
    else:
        tl.store(
            out_ptr + (pid_k * M + offs_m[:, None]) * N + offs_n[None, :],
            acc,
            mask=mask,
        )


@triton.jit
def _gv_kernel(
    x_ptr,
    w_ptr,
    out_ptr,
    residual_ptr,
    M,
    N,
    K,
    stride_xm,
    ROWS: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SPLIT_K: tl.constexpr,
    HAS_RESIDUAL: tl.constexpr,
):
    """Vector row loop for the projections whose rows break the MMA alignment.

    ``ROWS`` is ``M`` rounded up to a power of two; rows past ``M`` are masked
    out of the activation loads, the accumulation and the store.
    """
    pid = tl.program_id(0)
    num_n = tl.cdiv(N, BLOCK_N)
    pid_n = pid % num_n
    pid_k = pid // num_n
    k_per = (K // BLOCK_K // SPLIT_K) * BLOCK_K
    k_start = pid_k * k_per
    offs_m = tl.arange(0, ROWS)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    w_ptrs = w_ptr + offs_n[:, None] * K + k_start + offs_k[None, :]
    acc = tl.zeros((ROWS, BLOCK_N), dtype=tl.float32)
    for _ in range(K // BLOCK_K // SPLIT_K):
        w = tl.load(w_ptrs)
        for row in tl.static_range(ROWS):
            x = tl.load(
                x_ptr + row * stride_xm + k_start + offs_k,
                mask=row < M,
                other=0.0,
            )
            part = tl.sum(w.to(tl.float32) * x.to(tl.float32)[None, :], axis=1)
            acc = tl.where(offs_m[:, None] == row, acc + part[None, :], acc)
        w_ptrs += BLOCK_K
        k_start += BLOCK_K
    mask = offs_m[:, None] < M
    if SPLIT_K == 1:
        if HAS_RESIDUAL:
            acc += tl.load(
                residual_ptr + offs_m[:, None] * N + offs_n[None, :],
                mask=mask,
                other=0.0,
            ).to(tl.float32)
        tl.store(
            out_ptr + offs_m[:, None] * N + offs_n[None, :],
            acc.to(tl.bfloat16),
            mask=mask,
        )
    else:
        tl.store(
            out_ptr + (pid_k * M + offs_m[:, None]) * N + offs_n[None, :],
            acc,
            mask=mask,
        )


@triton.jit
def _row_kernel(
    x_ptr,
    w_ptr,
    out_ptr,
    residual_ptr,
    M,
    N,
    K,
    stride_xm,
    ROWS: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SPLIT_K: tl.constexpr,
    HAS_RESIDUAL: tl.constexpr,
):
    """2 <= M <= 4: one accumulator tile per row, no reduce inside the K loop.

    The weight tile is read once per K chunk and multiplied into ``ROWS``
    elementwise ``[BLOCK_N, BLOCK_K]`` accumulators; each row is reduced once
    after the loop.  ``ROWS == M`` exactly, so no row mask is needed.  This is
    the fastest path for the unaligned and mid-size projections, where the MMA
    path pays 20-50 % extra and the per-row reduce of ``_gv_kernel`` dominates.
    """
    pid = tl.program_id(0)
    num_n = tl.cdiv(N, BLOCK_N)
    pid_n = pid % num_n
    pid_k = pid // num_n
    k_per = (K // BLOCK_K // SPLIT_K) * BLOCK_K
    k_start = pid_k * k_per
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    w_ptrs = w_ptr + offs_n[:, None] * K + k_start + offs_k[None, :]
    x_base = x_ptr + k_start + offs_k
    acc0 = tl.zeros((BLOCK_N, BLOCK_K), dtype=tl.float32)
    acc1 = tl.zeros((BLOCK_N, BLOCK_K), dtype=tl.float32)
    acc2 = tl.zeros((BLOCK_N, BLOCK_K), dtype=tl.float32)
    acc3 = tl.zeros((BLOCK_N, BLOCK_K), dtype=tl.float32)
    for _ in range(K // BLOCK_K // SPLIT_K):
        w = tl.load(w_ptrs).to(tl.float32)
        acc0 += w * tl.load(x_base).to(tl.float32)[None, :]
        if ROWS > 1:
            acc1 += w * tl.load(x_base + stride_xm).to(tl.float32)[None, :]
        if ROWS > 2:
            acc2 += w * tl.load(x_base + 2 * stride_xm).to(tl.float32)[None, :]
        if ROWS > 3:
            acc3 += w * tl.load(x_base + 3 * stride_xm).to(tl.float32)[None, :]
        w_ptrs += BLOCK_K
        x_base += BLOCK_K
    if SPLIT_K == 1:
        row = tl.sum(acc0, axis=1)
        if HAS_RESIDUAL:
            row += tl.load(residual_ptr + offs_n).to(tl.float32)
        tl.store(out_ptr + offs_n, row.to(tl.bfloat16))
        if ROWS > 1:
            row = tl.sum(acc1, axis=1)
            if HAS_RESIDUAL:
                row += tl.load(residual_ptr + N + offs_n).to(tl.float32)
            tl.store(out_ptr + N + offs_n, row.to(tl.bfloat16))
        if ROWS > 2:
            row = tl.sum(acc2, axis=1)
            if HAS_RESIDUAL:
                row += tl.load(residual_ptr + 2 * N + offs_n).to(tl.float32)
            tl.store(out_ptr + 2 * N + offs_n, row.to(tl.bfloat16))
        if ROWS > 3:
            row = tl.sum(acc3, axis=1)
            if HAS_RESIDUAL:
                row += tl.load(residual_ptr + 3 * N + offs_n).to(tl.float32)
            tl.store(out_ptr + 3 * N + offs_n, row.to(tl.bfloat16))
    else:
        part = out_ptr + pid_k * M * N
        tl.store(part + offs_n, tl.sum(acc0, axis=1))
        if ROWS > 1:
            tl.store(part + N + offs_n, tl.sum(acc1, axis=1))
        if ROWS > 2:
            tl.store(part + 2 * N + offs_n, tl.sum(acc2, axis=1))
        if ROWS > 3:
            tl.store(part + 3 * N + offs_n, tl.sum(acc3, axis=1))


@triton.jit
def _reduce_kernel(
    partial_ptr,
    out_ptr,
    residual_ptr,
    M,
    N,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SPLIT_K: tl.constexpr,
    HAS_RESIDUAL: tl.constexpr,
):
    """Fold the ``SPLIT_K`` FP32 partials of a ``BLOCK_M``-row tile into BF16."""
    pid_n = tl.program_id(0)
    offs_m = tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for split in tl.static_range(SPLIT_K):
        acc += tl.load(
            partial_ptr + (split * M + offs_m[:, None]) * N + offs_n[None, :],
            mask=mask,
            other=0.0,
        )
    if HAS_RESIDUAL:
        acc += tl.load(
            residual_ptr + offs_m[:, None] * N + offs_n[None, :],
            mask=mask,
            other=0.0,
        ).to(tl.float32)
    tl.store(
        out_ptr + offs_m[:, None] * N + offs_n[None, :],
        acc.to(tl.bfloat16),
        mask=mask,
    )


@triton.jit
def _reduce_dp_kernel(
    partial_ptr,
    out_ptr,
    residual_ptr,
    N,
    BLOCK_N: tl.constexpr,
    SPLIT_K: tl.constexpr,
    HAS_RESIDUAL: tl.constexpr,
):
    """M == 1 variant of :func:`_reduce_kernel` (a single row of outputs)."""
    pid_n = tl.program_id(0)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = offs_n < N
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for split in tl.static_range(SPLIT_K):
        acc += tl.load(partial_ptr + split * N + offs_n, mask=mask, other=0.0)
    if HAS_RESIDUAL:
        acc += tl.load(residual_ptr + offs_n, mask=mask, other=0.0).to(tl.float32)
    tl.store(out_ptr + offs_n, acc.to(tl.bfloat16), mask=mask)


def _cached(key, build):
    """Return ``(runner, fresh)`` for ``key``; ``build`` compiles on first use."""
    runner = _RUNNERS.get(key)
    if runner is None:
        if len(_RUNNERS) >= _MAX_RUNNERS:
            _RUNNERS.clear()
        runner = _RUNNERS[key] = build()
        return runner, True
    return runner, False


def _launch_reduce_dp(partial, out, residual_arg, n, split_k, has_residual):
    grid = (triton.cdiv(n, REDUCE_BLOCK),)
    key = (
        "reduce_dp",
        n,
        split_k,
        has_residual,
        _aligned(partial),
        _aligned(out),
        _aligned(residual_arg),
    )
    runner, fresh = _cached(
        key,
        lambda: _reduce_dp_kernel[grid](
            partial,
            out,
            residual_arg,
            n,
            REDUCE_BLOCK,
            split_k,
            has_residual,
            num_warps=4,
        ),
    )
    if not fresh:
        runner[grid + (1, 1)](
            partial, out, residual_arg, n, REDUCE_BLOCK, split_k, has_residual
        )


def _launch_reduce(partial, out, residual_arg, m, n, rows, split_k, has_residual):
    grid = (triton.cdiv(n, REDUCE_BLOCK),)
    key = (
        "reduce",
        rows,
        m,
        n,
        split_k,
        has_residual,
        _aligned(partial),
        _aligned(out),
        _aligned(residual_arg),
    )
    runner, fresh = _cached(
        key,
        lambda: _reduce_kernel[grid](
            partial,
            out,
            residual_arg,
            m,
            n,
            rows,
            REDUCE_BLOCK,
            split_k,
            has_residual,
            num_warps=4,
        ),
    )
    if not fresh:
        runner[grid + (1, 1)](
            partial, out, residual_arg, m, n, rows, REDUCE_BLOCK, split_k, has_residual
        )


def _launch_dp(x, weight, out, residual, config):
    n, k = weight.shape
    block_n, block_k, num_warps, num_stages, split_k = config
    has_residual = residual is not None
    residual_arg = residual if has_residual else out
    if split_k == 1:
        grid = (n // block_n,)
        key = (
            "dp",
            n,
            k,
            block_n,
            block_k,
            num_warps,
            num_stages,
            has_residual,
            _aligned(x),
            _aligned(weight),
            _aligned(out),
            _aligned(residual_arg),
        )
        runner, fresh = _cached(
            key,
            lambda: _dp_kernel[grid](
                x,
                weight,
                out,
                residual_arg,
                n,
                k,
                block_n,
                block_k,
                1,
                has_residual,
                num_warps=num_warps,
                num_stages=num_stages,
            ),
        )
        if not fresh:
            runner[grid + (1, 1)](
                x, weight, out, residual_arg, n, k, block_n, block_k, 1, has_residual
            )
        return
    partial = torch.empty((split_k, n), dtype=torch.float32, device=x.device)
    grid = (n // block_n * split_k,)
    key = (
        "dp_split",
        n,
        k,
        block_n,
        block_k,
        num_warps,
        num_stages,
        split_k,
        _aligned(x),
        _aligned(weight),
        _aligned(partial),
    )
    runner, fresh = _cached(
        key,
        lambda: _dp_kernel[grid](
            x,
            weight,
            partial,
            partial,
            n,
            k,
            block_n,
            block_k,
            split_k,
            False,
            num_warps=num_warps,
            num_stages=num_stages,
        ),
    )
    if not fresh:
        runner[grid + (1, 1)](
            x, weight, partial, partial, n, k, block_n, block_k, split_k, False
        )
    _launch_reduce_dp(partial, out, residual_arg, n, split_k, has_residual)


def _launch_rows(kernel, kind, rows, x, weight, out, residual, config):
    m, k = x.shape
    n = weight.shape[0]
    block_n, block_k, num_warps, num_stages, split_k = config
    has_residual = residual is not None
    residual_arg = residual if has_residual else out
    if split_k == 1:
        grid = (n // block_n,)
        key = (
            kind,
            rows,
            m,
            n,
            k,
            x.stride(0),
            block_n,
            block_k,
            num_warps,
            num_stages,
            has_residual,
            _aligned(x),
            _aligned(weight),
            _aligned(out),
            _aligned(residual_arg),
        )
        runner, fresh = _cached(
            key,
            lambda: kernel[grid](
                x,
                weight,
                out,
                residual_arg,
                m,
                n,
                k,
                x.stride(0),
                rows,
                block_n,
                block_k,
                1,
                has_residual,
                num_warps=num_warps,
                num_stages=num_stages,
            ),
        )
        if not fresh:
            runner[grid + (1, 1)](
                x,
                weight,
                out,
                residual_arg,
                m,
                n,
                k,
                x.stride(0),
                rows,
                block_n,
                block_k,
                1,
                has_residual,
            )
        return
    partial = torch.empty((split_k, m, n), dtype=torch.float32, device=x.device)
    grid = (n // block_n * split_k,)
    key = (
        kind + "_split",
        rows,
        m,
        n,
        k,
        x.stride(0),
        block_n,
        block_k,
        num_warps,
        num_stages,
        split_k,
        _aligned(x),
        _aligned(weight),
        _aligned(partial),
    )
    runner, fresh = _cached(
        key,
        lambda: kernel[grid](
            x,
            weight,
            partial,
            partial,
            m,
            n,
            k,
            x.stride(0),
            rows,
            block_n,
            block_k,
            split_k,
            False,
            num_warps=num_warps,
            num_stages=num_stages,
        ),
    )
    if not fresh:
        runner[grid + (1, 1)](
            x,
            weight,
            partial,
            partial,
            m,
            n,
            k,
            x.stride(0),
            rows,
            block_n,
            block_k,
            split_k,
            False,
        )
    _launch_reduce(partial, out, residual_arg, m, n, rows, split_k, has_residual)


def _run(x, weight, residual):
    num_tokens, k = x.shape
    n = weight.shape[0]
    out = torch.empty((num_tokens, n), dtype=torch.bfloat16, device=x.device)
    with torch_device_fn.device(x.device):
        if num_tokens == 1:
            _launch_dp(x, weight, out, residual, _DP_CONFIGS[(n, k)])
            return out
        kind, block_n, block_k, num_warps, num_stages, split_k = _MN_CONFIGS[(n, k)]
        config = (block_n, block_k, num_warps, num_stages, split_k)
        if kind == "row":
            _launch_rows(
                _row_kernel, "row", num_tokens, x, weight, out, residual, config
            )
        elif kind == "gv":
            rows = 1
            while rows < num_tokens:
                rows *= 2
            _launch_rows(_gv_kernel, "gv", rows, x, weight, out, residual, config)
        else:
            _launch_rows(_dot_kernel, "dot", BLOCK_M, x, weight, out, residual, config)
    return out


def try_low_latency_gemm(
    x: torch.Tensor,
    weight: torch.Tensor,
    residual: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """S5000 shape-selected skinny GEMM, or ``None`` to fall back."""
    if _batch_invariant_enabled() or not _runtime_ok(x, weight):
        return None
    num_tokens = x.shape[0]
    shape = (weight.shape[0], weight.shape[1])
    if shape not in PROJECTIONS:
        return None
    if residual is None:
        if num_tokens not in PROJECTIONS[shape]:
            return None
        config = _DP_CONFIGS.get(shape) if num_tokens == 1 else _MN_CONFIGS.get(shape)
    else:
        residual_tokens = RESIDUAL_PROJECTIONS.get(shape)
        if (
            residual_tokens is None
            or num_tokens not in residual_tokens
            or not _residual_ok(x, weight, residual)
        ):
            return None
        config = _DP_CONFIGS.get(shape) if num_tokens == 1 else _MN_CONFIGS.get(shape)
    if config is None:
        # Not in the measured S5000 table: use the portable implementation.
        return _generic_try_low_latency_gemm(x, weight, residual)
    return _run(x, weight, residual)
