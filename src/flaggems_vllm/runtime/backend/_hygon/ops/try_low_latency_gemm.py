# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Hygon BW1000 (gfx936) ``try_low_latency_gemm`` for Kimi-K3 decode projections.

Same vLLM 0.32 interface, projection table and ``None`` fallback as
``flaggems_vllm.ops.try_low_latency_gemm``, tuned for the BW1000 (80 CUs, 8 MB
L2, wave64):

* ``M == 1`` runs a streaming dot-product kernel: one program owns ``RPP``
  output rows, so the single activation row is read once per K chunk and
  reused across those rows, while the weight tile is streamed with
  ``evict_first`` (it is read exactly once and must not evict the reused
  activation row).  The accumulation stays in FP32 and the final reduction is
  ``tl.sum`` in registers; this avoids the 16-row MMA padding of the portable
  implementation, which spends most of its time converting and padding a
  single activation row.
* ``2 <= M <= 8`` runs a multi-row streaming kernel: one output row per
  program with one FP32 accumulator per token.  The weight row is streamed
  once and reused across the activation rows, so it keeps the ``M == 1``
  bandwidth; the dot kernel's 16-row MMA tile would otherwise leave too few
  CTAs in flight on these memory-bound shapes.
* ``M > 8`` and the short-reduction projections (``K <= 1536``, where the
  whole weight is smaller than the per-row activation traffic) run a
  ``tl.dot`` kernel that loads both operands K-major (contiguous along K) and
  transposes only the tiny activation tile.  This keeps the weight stream
  vectorized and removes the per-iteration weight layout conversion.
* Narrow projections split the reduction over K: ``x[M, K] @ weight[N, K].T``
  only has ``N / BLOCK_N`` independent output tiles, which leaves most of the
  80 CUs idle on these memory-bound shapes.  Split-K writes FP32 partials that
  a small second kernel reduces into the BF16 output.
* Configs below are measured on BW1000 over the vLLM 0.32 SM90 projection
  table, one entry per ``(N, K)`` for each dispatch regime (``M == 1``,
  ``2 <= M <= 8``, ``M > 8``).  Shapes outside the measured table fall back to
  the portable implementation.
* Compiled kernels are cached per specialization, so repeat calls skip
  Triton's per-call signature hashing; at these token counts the host dispatch
  would otherwise be a large fraction of the measured time.

The benchmark compares against the optest vLLM 0.32 recording on H800 with the
BW1000 achievable-bandwidth factor from ``_scaling_factors`` (mem-bound rows),
i.e. the same equivalent-performance ruler used by the other Hygon benchmarks.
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
REDUCE_BLOCK_N = 1024

# ``M == 1`` streaming kernel, measured on BW1000:
# (N, K) -> (BLOCK, ROWS_PER_PROGRAM, num_warps, num_stages, loop_unroll_factor).
_DP_CONFIGS = {
    (1536, 128): (256, 4, 4, 3, 1),
    (3072, 128): (256, 4, 1, 3, 1),
    (1536, 7168): (1024, 1, 2, 3, 1),
    (3072, 7168): (512, 4, 1, 2, 1),
    (2112, 7168): (1024, 1, 2, 2, 1),
    (2304, 1536): (512, 2, 1, 3, 1),
    (4608, 1536): (1024, 2, 1, 3, 1),
    (3584, 7168): (4096, 2, 4, 3, 1),
    (6288, 7168): (1024, 1, 2, 3, 1),
    (12448, 7168): (4096, 4, 4, 2, 1),
    (7168, 768): (1024, 4, 1, 2, 1),
    (7168, 1536): (256, 2, 1, 2, 1),
    (7168, 3072): (1024, 1, 2, 2, 1),
    (7168, 3584): (1024, 1, 2, 2, 4),
    (7168, 4224): (1024, 1, 2, 3, 1),
    (7168, 8448): (256, 1, 2, 3, 4),
    (7168, 14336): (1024, 4, 8, 3, 4),
    (20480, 7168): (4096, 4, 4, 2, 1),
}

# ``M > 1`` dot kernel, measured on BW1000:
# (N, K) -> (BLOCK_N, BLOCK_K, num_warps, num_stages, SPLIT_K).
# Only the short-reduction projections and the 16-token shapes use it: the
# streaming kernel below owns 2..8 tokens everywhere else.
_DOT_CONFIGS = {
    (1536, 128): (32, 64, 1, 2, 1),
    (3072, 128): (32, 64, 1, 2, 1),
    (1536, 7168): (64, 128, 1, 2, 8),
    (2112, 7168): (64, 128, 1, 2, 4),
    (2304, 1536): (32, 256, 1, 3, 1),
    (4608, 1536): (32, 128, 1, 3, 1),
    (7168, 768): (32, 64, 1, 2, 1),
    (7168, 1536): (32, 64, 1, 2, 1),
}

# 2..8 tokens run the multi-row streaming kernel (one output row per program,
# one FP32 accumulator per token): the padded 16-row MMA tile of the dot kernel
# leaves too few CTAs in flight on these memory-bound shapes.  Measured on
# BW1000, (N, K) -> (BLOCK, num_warps, num_stages, loop_unroll_factor).  K <= 1536
# projections stay on the dot kernel: their whole weight is smaller than the
# per-row activation traffic, so streaming wins there.
_MROW_CONFIGS = {
    (1536, 7168): (512, 1, 3, 1),
    (3072, 7168): (1024, 1, 3, 1),
    (2112, 7168): (512, 1, 3, 1),
    (3584, 7168): (1024, 1, 2, 1),
    (6288, 7168): (1024, 1, 2, 1),
    (12448, 7168): (1024, 1, 2, 1),
    (7168, 3072): (1024, 1, 2, 1),
    (7168, 3584): (1024, 1, 3, 1),
    (7168, 4224): (1024, 1, 2, 1),
    (7168, 8448): (1024, 2, 3, 1),
    (7168, 14336): (1024, 1, 2, 1),
    (20480, 7168): (1024, 1, 3, 1),
}

# Compiled runners keyed by the launch specialization.  Only pointer alignment
# bits and the integer/constexpr values select a compiled kernel, so a new
# activation tensor still hits the same entry.
_RUNNERS = {}
_MAX_RUNNERS = 1024


@triton.jit
def _llg_stream_kernel(
    x_ptr,
    w_ptr,
    out_ptr,
    residual_ptr,
    N,
    K,
    HAS_RESIDUAL: tl.constexpr,
    BLOCK: tl.constexpr,
    RPP: tl.constexpr,
    UNROLL: tl.constexpr,
    EVEN_K: tl.constexpr,
):
    """``RPP`` output rows per program, K reduced in registers (``M == 1``)."""
    n0 = tl.program_id(0) * RPP
    rows = n0 + tl.arange(0, RPP)
    row_mask = rows < N
    offs_k = tl.arange(0, BLOCK)
    acc = tl.zeros((RPP, BLOCK), dtype=tl.float32)
    x_ptrs = x_ptr + offs_k
    w_ptrs = w_ptr + rows[:, None] * K + offs_k[None, :]
    for k in tl.range(0, K, BLOCK, loop_unroll_factor=UNROLL):
        if EVEN_K:
            x = tl.load(x_ptrs).to(tl.float32)
            w = tl.load(
                w_ptrs,
                mask=row_mask[:, None],
                other=0.0,
                eviction_policy="evict_first",
            ).to(tl.float32)
        else:
            k_mask = offs_k < K - k
            x = tl.load(x_ptrs, mask=k_mask, other=0.0).to(tl.float32)
            w = tl.load(
                w_ptrs,
                mask=row_mask[:, None] & k_mask[None, :],
                other=0.0,
                eviction_policy="evict_first",
            ).to(tl.float32)
        acc += x[None, :] * w
        x_ptrs += BLOCK
        w_ptrs += BLOCK
    result = tl.sum(acc, axis=1)
    if HAS_RESIDUAL:
        result += tl.load(residual_ptr + rows, mask=row_mask, other=0.0).to(
            tl.float32
        )
    tl.store(out_ptr + rows, result.to(tl.bfloat16), mask=row_mask)


@triton.jit
def _llg_mrow_kernel(
    x_ptr,
    w_ptr,
    out_ptr,
    residual_ptr,
    M,
    N,
    K,
    stride_xm,
    HAS_RESIDUAL: tl.constexpr,
    MT: tl.constexpr,
    BLOCK: tl.constexpr,
    UNROLL: tl.constexpr,
    EVEN_K: tl.constexpr,
):
    """One output row per program, ``MT`` FP32 accumulators (``M > 1``).

    The weight row is streamed once with ``evict_first`` and reused across the
    ``MT`` activation rows, so this matches the ``M == 1`` streaming bandwidth
    while avoiding the 16-row MMA padding of the dot kernel on small batches.
    """
    n = tl.program_id(0)
    offs_k = tl.arange(0, BLOCK)
    offs_m = tl.arange(0, MT)
    mask_m = offs_m < M
    acc = tl.zeros((MT, BLOCK), dtype=tl.float32)
    x_ptrs = x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :]
    w_ptrs = w_ptr + n * K + offs_k
    for k in tl.range(0, K, BLOCK, loop_unroll_factor=UNROLL):
        if EVEN_K:
            w = tl.load(w_ptrs, eviction_policy="evict_first").to(tl.float32)
            x = tl.load(x_ptrs, mask=mask_m[:, None], other=0.0).to(tl.float32)
        else:
            k_mask = offs_k < K - k
            w = tl.load(
                w_ptrs,
                mask=k_mask,
                other=0.0,
                eviction_policy="evict_first",
            ).to(tl.float32)
            x = tl.load(
                x_ptrs, mask=mask_m[:, None] & k_mask[None, :], other=0.0
            ).to(tl.float32)
        acc += x * w[None, :]
        x_ptrs += BLOCK
        w_ptrs += BLOCK
    result = tl.sum(acc, axis=1)
    if HAS_RESIDUAL:
        result += tl.load(
            residual_ptr + offs_m * N + n, mask=mask_m, other=0.0
        ).to(tl.float32)
    tl.store(out_ptr + offs_m * N + n, result.to(tl.bfloat16), mask=mask_m)


@triton.jit
def _llg_dot_kernel(
    x_ptr,
    w_ptr,
    out_ptr,
    residual_ptr,
    M,
    N,
    K,
    stride_xm,
    HAS_RESIDUAL: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SPLIT_K: tl.constexpr,
):
    """``M > 1`` tile GEMM; both operands are loaded K-major.

    The weight tile is the streamed operand, so it keeps the contiguous K
    dimension as its last axis; only the 16-row activation tile is transposed
    before the MMA.
    """
    pid = tl.program_id(0)
    num_n = tl.cdiv(N, BLOCK_N)
    pid_n = pid % num_n
    pid_k = pid // num_n
    k_per = tl.cdiv(tl.cdiv(K, BLOCK_K), SPLIT_K) * BLOCK_K
    k_start = pid_k * k_per
    k_end = tl.minimum(k_start + k_per, K)
    offs_m = tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    x_ptrs = x_ptr + offs_m[None, :] * stride_xm + k_start + offs_k[:, None]
    w_ptrs = w_ptr + offs_n[None, :] * K + k_start + offs_k[:, None]
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(k_start, k_end, BLOCK_K):
        remain = k_end - k
        x = tl.load(
            x_ptrs,
            mask=(offs_m[None, :] < M) & (offs_k[:, None] < remain),
            other=0.0,
        )
        w = tl.load(
            w_ptrs,
            mask=(offs_n[None, :] < N) & (offs_k[:, None] < remain),
            other=0.0,
            eviction_policy="evict_first",
        )
        acc = tl.dot(tl.trans(x), w, acc)
        x_ptrs += BLOCK_K
        w_ptrs += BLOCK_K
    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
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
def _llg_reduce_kernel(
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


def _aligned(tensor):
    return tensor.data_ptr() % 16 == 0


def _cache_runner(key, launch):
    if len(_RUNNERS) >= _MAX_RUNNERS:
        _RUNNERS.clear()
    _RUNNERS[key] = launch()
    return _RUNNERS[key]


def _run_stream(x, weight, residual, config):
    """``M == 1`` streaming dot product."""
    M, K = x.shape
    N = weight.shape[0]
    block, rpp, num_warps, num_stages, unroll = config
    grid = (triton.cdiv(N, rpp),)
    out = torch.empty((M, N), dtype=torch.bfloat16, device=x.device)
    residual_ptr = residual if residual is not None else out
    has_residual = residual is not None
    key = (
        "stream",
        N,
        K,
        has_residual,
        block,
        rpp,
        unroll,
        num_warps,
        num_stages,
        _aligned(x),
        _aligned(weight),
        _aligned(out),
        _aligned(residual_ptr),
    )
    runner = _RUNNERS.get(key)
    with torch_device_fn.device(x.device):
        if runner is None:
            runner = _cache_runner(
                key,
                lambda: _llg_stream_kernel[grid](
                    x,
                    weight,
                    out,
                    residual_ptr,
                    N,
                    K,
                    has_residual,
                    block,
                    rpp,
                    unroll,
                    K % block == 0,
                    num_warps=num_warps,
                    num_stages=num_stages,
                ),
            )
            return out
        runner[(grid[0], 1, 1)](
            x,
            weight,
            out,
            residual_ptr,
            N,
            K,
            has_residual,
            block,
            rpp,
            unroll,
            K % block == 0,
        )
    return out


def _run_mrow(x, weight, residual, config):
    """2..8 tokens, one output row per program with per-token accumulators."""
    M, K = x.shape
    N = weight.shape[0]
    block, num_warps, num_stages, unroll = config
    mt = triton.next_power_of_2(M)
    out = torch.empty((M, N), dtype=torch.bfloat16, device=x.device)
    residual_ptr = residual if residual is not None else out
    has_residual = residual is not None
    key = (
        "mrow",
        M,
        N,
        K,
        x.stride(0),
        has_residual,
        block,
        unroll,
        num_warps,
        num_stages,
        _aligned(x),
        _aligned(weight),
        _aligned(out),
        _aligned(residual_ptr),
    )
    runner = _RUNNERS.get(key)
    with torch_device_fn.device(x.device):
        if runner is None:
            runner = _cache_runner(
                key,
                lambda: _llg_mrow_kernel[(N,)](
                    x,
                    weight,
                    out,
                    residual_ptr,
                    M,
                    N,
                    K,
                    x.stride(0),
                    has_residual,
                    mt,
                    block,
                    unroll,
                    K % block == 0,
                    num_warps=num_warps,
                    num_stages=num_stages,
                ),
            )
            return out
        runner[(N, 1, 1)](
            x,
            weight,
            out,
            residual_ptr,
            M,
            N,
            K,
            x.stride(0),
            has_residual,
            mt,
            block,
            unroll,
            K % block == 0,
        )
    return out


def _run_dot(x, weight, residual, config):
    """``M > 1`` tile GEMM, optionally split over K."""
    M, K = x.shape
    N = weight.shape[0]
    block_n, block_k, num_warps, num_stages, split_k = config
    num_n = triton.cdiv(N, block_n)
    out = torch.empty((M, N), dtype=torch.bfloat16, device=x.device)
    residual_ptr = residual if residual is not None else out
    has_residual = residual is not None
    with torch_device_fn.device(x.device):
        if split_k == 1:
            key = (
                "dot",
                M,
                N,
                K,
                x.stride(0),
                has_residual,
                block_n,
                block_k,
                num_warps,
                num_stages,
                _aligned(x),
                _aligned(weight),
                _aligned(out),
                _aligned(residual_ptr),
            )
            runner = _RUNNERS.get(key)
            if runner is None:
                runner = _cache_runner(
                    key,
                    lambda: _llg_dot_kernel[(num_n,)](
                        x,
                        weight,
                        out,
                        residual_ptr,
                        M,
                        N,
                        K,
                        x.stride(0),
                        has_residual,
                        BLOCK_M,
                        block_n,
                        block_k,
                        1,
                        num_warps=num_warps,
                        num_stages=num_stages,
                    ),
                )
                return out
            runner[(num_n, 1, 1)](
                x,
                weight,
                out,
                residual_ptr,
                M,
                N,
                K,
                x.stride(0),
                has_residual,
                BLOCK_M,
                block_n,
                block_k,
                1,
            )
            return out
        partial = torch.empty((split_k, M, N), dtype=torch.float32, device=x.device)
        key = (
            "dot_split",
            M,
            N,
            K,
            x.stride(0),
            has_residual,
            block_n,
            block_k,
            num_warps,
            num_stages,
            split_k,
            _aligned(x),
            _aligned(weight),
            _aligned(partial),
            _aligned(out),
            _aligned(residual_ptr),
        )
        runner = _RUNNERS.get(key)
        if runner is None:
            runner = _cache_runner(
                key,
                lambda: _llg_dot_kernel[(num_n * split_k,)](
                    x,
                    weight,
                    partial,
                    partial,
                    M,
                    N,
                    K,
                    x.stride(0),
                    False,
                    BLOCK_M,
                    block_n,
                    block_k,
                    split_k,
                    num_warps=num_warps,
                    num_stages=num_stages,
                ),
            )
        else:
            runner[(num_n * split_k, 1, 1)](
                x,
                weight,
                partial,
                partial,
                M,
                N,
                K,
                x.stride(0),
                False,
                BLOCK_M,
                block_n,
                block_k,
                split_k,
            )
        _run_reduce(partial, out, residual_ptr, M, N, split_k, has_residual)
    return out


def _run_reduce(partial, out, residual_ptr, M, N, split_k, has_residual):
    grid = (triton.cdiv(N, REDUCE_BLOCK_N),)
    key = (
        "reduce",
        M,
        N,
        split_k,
        has_residual,
        _aligned(partial),
        _aligned(out),
        _aligned(residual_ptr),
    )
    runner = _RUNNERS.get(key)
    if runner is None:
        _cache_runner(
            key,
            lambda: _llg_reduce_kernel[grid](
                partial,
                out,
                residual_ptr,
                M,
                N,
                BLOCK_M,
                REDUCE_BLOCK_N,
                split_k,
                has_residual,
                num_warps=4,
            ),
        )
        return
    runner[(grid[0], 1, 1)](
        partial,
        out,
        residual_ptr,
        M,
        N,
        BLOCK_M,
        REDUCE_BLOCK_N,
        split_k,
        has_residual,
    )


def try_low_latency_gemm(
    x: torch.Tensor,
    weight: torch.Tensor,
    residual: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """BW1000 shape-selected skinny GEMM, or ``None`` to fall back."""
    if _batch_invariant_enabled() or not _runtime_ok(x, weight):
        return None
    num_tokens = x.shape[0]
    shape = (weight.shape[0], weight.shape[1])
    if shape not in PROJECTIONS:
        return None
    if residual is None:
        if num_tokens not in PROJECTIONS[shape]:
            return None
    else:
        residual_tokens = RESIDUAL_PROJECTIONS.get(shape)
        if (
            residual_tokens is None
            or num_tokens not in residual_tokens
            or not _residual_ok(x, weight, residual)
        ):
            return None
    if num_tokens == 1:
        config = _DP_CONFIGS.get(shape)
        if config is None:
            return _generic_try_low_latency_gemm(x, weight, residual)
        return _run_stream(x, weight, residual, config)
    if num_tokens <= 8:
        config = _MROW_CONFIGS.get(shape)
        if config is not None:
            return _run_mrow(x, weight, residual, config)
    config = _DOT_CONFIGS.get(shape)
    if config is None:
        # Not in the measured BW1000 table: use the portable implementation.
        return _generic_try_low_latency_gemm(x, weight, residual)
    return _run_dot(x, weight, residual, config)
