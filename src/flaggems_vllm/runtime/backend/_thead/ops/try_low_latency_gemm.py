# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""T-Head PPU (ZW810E) ``try_low_latency_gemm`` for Kimi-K3 decode projections.

Same vLLM 0.32 interface, token table and ``None`` fallback as
``flaggems_vllm.ops.try_low_latency_gemm``, tuned for the PPU:

* 64 SMs, no FP8 tensor cores and a relatively low BF16 tensor-core peak
  (measured ~0.13x of the H800), so every shape in the table is bandwidth
  bound: the weight stream (``N * K * 2`` bytes) costs far more than the
  ``M <= 16`` rows of MMA.
* ``M == 1`` is served by a streaming dot-product kernel. One program owns
  ``RPP`` output rows and walks K in ``BLOCK``-wide chunks, so the activation
  row stays in registers and the weight is read exactly once with
  ``evict_first``. On the PPU this beats ``tl.dot`` for every wide-K
  projection (e.g. ``3584x7168`` at one token: 25.3 us streaming versus 38.7 us
  for the ``tl.dot`` kernel) because the 16-row MMA tile only wastes lanes and
  the deeper K loop keeps more loads in flight.
* ``M >= 2`` uses the 16-row ``tl.dot`` kernel with the weight tile loaded as
  ``[BLOCK_N, BLOCK_K]`` (contiguous along K) and transposed into ``tl.dot``,
  so the weight stream stays vectorized. ``BLOCK_N = 64`` already yields
  ``N / 64`` tiles, which covers all 64 SMs for every projection with
  ``N >= 4096``; the narrow ``N`` entries use ``BLOCK_N = 32`` and the
  ``1536x7168`` entry also raises the pipeline depth, which is what its
  16-token case needs.
* The per-shape ``(BLOCK, RPP, UNROLL, warps, stages)`` / ``(BLOCK_N, BLOCK_K,
  warps, stages)`` values below are measured on the device over the vLLM 0.32
  SM90 projection table at the smallest and largest served token count, with the
  cache evicted by a read-only sweep (see ``benchmark/test_try_low_latency_gemm_thead.py``
  for why the zero-fill flush that Triton's ``do_bench`` uses is not a fair
  comparison against the optest recording). Both kernels are also correct for
  the shapes/configs they are not tuned for, so a table miss falls back to the
  measured default instead of the generic kernel.
* The launch config is resolved from the shape once and the compiled
  ``CompiledKernel`` is cached, because at ``M <= 16`` a launch on this backend
  costs ~3 us and Triton's per-call signature hashing would be visible at
  ``K = 128``.

Guards, the served ``(N, K)``/token-count table and the residual contract are
imported from the generic module, so the two implementations accept exactly the
same calls and return ``None`` in the same cases.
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
from flaggems_vllm.runtime import torch_device_fn

BLOCK_M = 16

# Measured on the PPU over vLLM 0.32's SM90 projection table:
# local (N, K) -> (BLOCK_N, BLOCK_K, num_warps, num_stages) for the M >= 2 path.
# Entries missing here use _DEFAULT_GEMM_CONFIG, which is the measured optimum
# for the wide-K projections.
_DEFAULT_GEMM_CONFIG = (64, 128, 4, 3)
_GEMM_CONFIGS = {
    (1536, 128): (64, 128, 4, 2),
    (3072, 128): (64, 128, 4, 2),
    (1536, 7168): (32, 256, 2, 4),
    (3072, 7168): (32, 128, 2, 4),
    (2112, 7168): (64, 256, 4, 4),
    (2304, 1536): (32, 128, 2, 4),
    (4608, 1536): (64, 128, 4, 3),
    (3584, 7168): (64, 128, 4, 4),
    (6288, 7168): (64, 128, 4, 3),
    (12448, 7168): (64, 128, 2, 2),
    (7168, 768): (64, 128, 4, 3),
    (7168, 1536): (64, 128, 4, 3),
    (7168, 3072): (128, 128, 4, 3),
    (7168, 3584): (64, 128, 4, 3),
    (7168, 4224): (64, 128, 4, 3),
    (7168, 8448): (64, 128, 4, 3),
    (7168, 14336): (64, 128, 4, 3),
    (20480, 7168): (64, 128, 4, 4),
}

# ``M == 1`` shapes served by the streaming dot-product kernel:
# local (N, K) -> (BLOCK, ROWS_PER_PROGRAM, loop_unroll_factor, num_warps,
# num_stages). These are the projections where streaming beats the ``tl.dot``
# kernel above; the two narrow ``K = 128`` entries are faster as a single
# narrow tile, so they are left to the GEMM table.
_DP_CONFIGS = {
    (1536, 7168): (512, 1, 1, 2, 2),
    (2112, 7168): (512, 2, 1, 2, 2),
    (2304, 1536): (512, 2, 1, 2, 2),
    (3072, 7168): (512, 2, 1, 2, 3),
    (3584, 7168): (512, 2, 1, 2, 2),
    (4608, 1536): (512, 1, 1, 2, 2),
    (6288, 7168): (1024, 1, 1, 4, 3),
    (7168, 768): (512, 2, 1, 2, 2),
    (7168, 1536): (512, 2, 1, 2, 3),
    (7168, 3072): (512, 1, 1, 2, 2),
    (7168, 3584): (512, 2, 1, 2, 3),
    (7168, 4224): (512, 2, 1, 2, 2),
    (7168, 8448): (512, 2, 1, 2, 3),
    (7168, 14336): (2048, 1, 1, 2, 2),
    (12448, 7168): (1024, 2, 1, 2, 3),
    (20480, 7168): (1024, 1, 1, 4, 3),
}

# Compiled runners keyed by the launch specialization. Only pointer alignment
# bits and the integer/constexpr values select a compiled kernel, so a new
# tensor with the same layout still hits the same entry.
_RUNNERS = {}
_MAX_RUNNERS = 1024


@triton.jit
def _gemm_kernel(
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
    EVEN_K: tl.constexpr,
):
    pid_n = tl.program_id(0)
    offs_m = tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    x_ptrs = x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :]
    w_ptrs = w_ptr + offs_n[:, None] * K + offs_k[None, :]
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k_start in range(0, K, BLOCK_K):
        x = tl.load(
            x_ptrs, mask=offs_m[:, None] < M, other=0.0, eviction_policy="evict_last"
        )
        if EVEN_K:
            w = tl.load(
                w_ptrs,
                mask=offs_n[:, None] < N,
                other=0.0,
                eviction_policy="evict_first",
            )
        else:
            w = tl.load(
                w_ptrs,
                mask=(offs_n[:, None] < N) & (offs_k[None, :] < K - k_start),
                other=0.0,
                eviction_policy="evict_first",
            )
        acc = tl.dot(x, tl.trans(w), acc)
        x_ptrs += BLOCK_K
        w_ptrs += BLOCK_K
    out_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    if HAS_RESIDUAL:
        acc += tl.load(
            residual_ptr + offs_m[:, None] * N + offs_n[None, :],
            mask=out_mask,
            other=0.0,
        ).to(tl.float32)
    tl.store(
        out_ptr + offs_m[:, None] * N + offs_n[None, :],
        acc.to(tl.bfloat16),
        mask=out_mask,
    )


@triton.jit
def _dp_kernel(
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
    EVEN: tl.constexpr,
):
    """``RPP`` output rows per program with K reduced in registers (M == 1).

    The weight row is streamed once with ``evict_first`` and the single
    activation row is re-read from the (L2-resident) activation buffer every K
    chunk, which is the cheapest way to move ``N * K`` BF16 values on a backend
    whose MMA peak does not pay off for a one-row product.
    """
    n0 = tl.program_id(0) * RPP
    offs_k = tl.arange(0, BLOCK)
    offs_r = tl.arange(0, RPP)
    acc = tl.zeros((RPP, BLOCK), dtype=tl.float32)
    x_ptrs = x_ptr + offs_k
    w_ptrs = w_ptr + (n0 + offs_r)[:, None] * K + offs_k[None, :]
    for k_start in tl.range(0, K, BLOCK, loop_unroll_factor=UNROLL):
        if EVEN:
            x = tl.load(x_ptrs).to(tl.float32)
            w = tl.load(w_ptrs, eviction_policy="evict_first").to(tl.float32)
        else:
            k_mask = offs_k < K - k_start
            x = tl.load(x_ptrs, mask=k_mask, other=0.0).to(tl.float32)
            w = tl.load(
                w_ptrs, mask=k_mask[None, :], other=0.0, eviction_policy="evict_first"
            ).to(tl.float32)
        acc += x[None, :] * w
        x_ptrs += BLOCK
        w_ptrs += BLOCK
    result = tl.sum(acc, axis=1)
    rows = n0 + offs_r
    row_mask = rows < N
    if HAS_RESIDUAL:
        result += tl.load(residual_ptr + rows, mask=row_mask, other=0.0).to(tl.float32)
    tl.store(out_ptr + rows, result.to(tl.bfloat16), mask=row_mask)


def _aligned(tensor):
    return tensor.data_ptr() % 16 == 0


def _cached(key, launch):
    """Return the cached runner for ``key``, compiling (and caching) on a miss."""
    runner = _RUNNERS.get(key)
    if runner is None:
        if len(_RUNNERS) >= _MAX_RUNNERS:
            _RUNNERS.clear()
        _RUNNERS[key] = launch()
        return None
    return runner


def _run_gemm(x, weight, residual, config):
    M, K = x.shape
    N = weight.shape[0]
    block_n, block_k, num_warps, num_stages = config
    out = torch.empty((M, N), dtype=torch.bfloat16, device=x.device)
    residual_ptr = residual if residual is not None else out
    has_residual = residual is not None
    num_n = triton.cdiv(N, block_n)
    key = (
        "gemm",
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

    def launch():
        return _gemm_kernel[(num_n,)](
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
            K % block_k == 0,
            num_warps=num_warps,
            num_stages=num_stages,
        )

    with torch_device_fn.device(x.device):
        runner = _cached(key, launch)
        if runner is not None:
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
                K % block_k == 0,
            )
    return out


def _run_dp(x, weight, residual, config):
    M, K = x.shape
    N = weight.shape[0]
    block, rpp, unroll, num_warps, num_stages = config
    out = torch.empty((M, N), dtype=torch.bfloat16, device=x.device)
    residual_ptr = residual if residual is not None else out
    has_residual = residual is not None
    grid = (triton.cdiv(N, rpp),)
    even = K % block == 0
    key = (
        "dp",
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

    def launch():
        return _dp_kernel[grid](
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
            even,
            num_warps=num_warps,
            num_stages=num_stages,
        )

    with torch_device_fn.device(x.device):
        runner = _cached(key, launch)
        if runner is not None:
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
                even,
            )
    return out


def try_low_latency_gemm(
    x: torch.Tensor,
    weight: torch.Tensor,
    residual: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """PPU shape-selected skinny GEMM, or ``None`` to fall back."""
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
        dp_config = _DP_CONFIGS.get(shape)
        if dp_config is not None:
            return _run_dp(x, weight, residual, dp_config)
    return _run_gemm(
        x, weight, residual, _GEMM_CONFIGS.get(shape, _DEFAULT_GEMM_CONFIG)
    )
