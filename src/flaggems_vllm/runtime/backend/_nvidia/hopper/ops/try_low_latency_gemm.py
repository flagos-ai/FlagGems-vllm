# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Hopper (SM90) ``try_low_latency_gemm`` for Kimi-K3 decode projections.

Same vLLM 0.32 interface, token table and ``None`` fallback as
``flaggems_vllm.ops.try_low_latency_gemm``, tuned for H100:

* Every shape in the table has a measured ``(BLOCK_N, BLOCK_K, num_warps,
  num_stages, SPLIT_K)`` config. ``SPLIT_K`` is what keeps the short-``N``
  projections busy: ``x[M, K] @ weight[N, K].T`` only has ``N / BLOCK_N``
  independent tiles, so 128-wide projections would otherwise run on a handful
  of the 132 SMs. The K split writes FP32 partials and a tiny second kernel
  reduces them, which is cheaper than reading the weight at low occupancy.
* The tile loads ``weight`` as ``[BLOCK_N, BLOCK_K]`` (contiguous along K) and
  feeds ``tl.dot`` the transposed tile, so the weight stream stays vectorized.
* The launch config is resolved from the shape once and the compiled
  ``CompiledKernel`` is cached, so repeat calls skip Triton's per-call signature
  hashing. At ``M <= 16`` a single launch costs ~6 us; the generic dispatch
  overhead would double it. This is the same pattern as
  ``dsv41_o_proj_single_launch.py``.

Kernels and the reduce step are re-exported through the generic module's guards
so the two implementations accept exactly the same calls.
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

# Measured on H100 over the vLLM 0.32 SM90 projection table (M = 1..16):
# local (N, K) -> (BLOCK_N, BLOCK_K, num_warps, num_stages, SPLIT_K).
_CONFIGS = {
    (1536, 128): (32, 64, 4, 4, 1),
    (3072, 128): (32, 128, 4, 3, 1),
    (1536, 7168): (32, 128, 4, 5, 4),
    (3072, 7168): (32, 256, 4, 5, 1),
    (2112, 7168): (32, 128, 4, 5, 4),
    (2304, 1536): (32, 128, 4, 6, 1),
    (4608, 1536): (64, 128, 4, 5, 1),
    (3584, 7168): (16, 256, 4, 5, 1),
    (6288, 7168): (32, 128, 4, 5, 1),
    (12448, 7168): (32, 128, 4, 4, 1),
    (7168, 768): (32, 128, 4, 3, 1),
    (7168, 1536): (32, 128, 4, 4, 1),
    (7168, 3072): (32, 128, 4, 5, 1),
    (7168, 3584): (32, 128, 4, 5, 1),
    (7168, 4224): (32, 128, 4, 5, 1),
    (7168, 8448): (32, 128, 4, 5, 1),
    (7168, 14336): (32, 128, 4, 3, 2),
    (20480, 7168): (32, 128, 4, 3, 1),
}

# Compiled runners keyed by the launch specialization. Only the pointer
# alignment bits and the integer/constexpr values select a compiled kernel, so a
# new activation tensor still hits the same entry.
_RUNNERS = {}
_MAX_RUNNERS = 1024


# M == 1 shapes served by the streaming dot-product kernel:
# local (N, K) -> (BLOCK, num_warps, num_stages, loop_unroll_factor, ROWS_PER_PROGRAM).
# Streaming the weight with ``evict_first`` is what makes this kernel competitive:
# the weight is read once, so keeping it out of L1/L2 leaves those caches for the
# reused activation row. Shapes missing here are faster on the `tl.dot` kernel.
_DP1_CONFIGS = {
    (1536, 7168): (512, 4, 2, 4, 1),
    (3072, 7168): (256, 1, 2, 1, 1),
    (2112, 7168): (512, 4, 3, 1, 1),
    (2304, 1536): (256, 1, 3, 1, 1),
    (4608, 1536): (256, 1, 2, 1, 1),
    (3584, 7168): (256, 1, 2, 4, 1),
    (6288, 7168): (256, 1, 3, 1, 1),
    (12448, 7168): (256, 2, 2, 4, 1),
    (7168, 768): (256, 1, 2, 1, 2),
    (7168, 1536): (256, 1, 2, 1, 1),
    (7168, 3072): (256, 1, 3, 1, 1),
    (7168, 3584): (256, 1, 2, 1, 1),
    (7168, 4224): (128, 1, 2, 1, 2),
    (7168, 8448): (256, 1, 2, 1, 1),
    (7168, 14336): (512, 4, 3, 4, 1),
    (20480, 7168): (512, 4, 3, 1, 1),
}

# Shapes with 2-4 tokens served by the unrolled dot-product kernel:
# local (N, K) -> (BLOCK, num_warps, num_stages, loop_unroll_factor).
_DPM_CONFIGS = {
    (7168, 1536): (128, 1, 2, 1),
    (7168, 4224): (128, 1, 2, 1),
    (4608, 1536): (128, 1, 4, 1),
    (3584, 7168): (128, 1, 3, 1),
    (6288, 7168): (256, 1, 3, 4),
    (7168, 3072): (128, 1, 2, 1),
    (7168, 3584): (128, 1, 2, 1),
    (7168, 8448): (256, 1, 3, 4),
    (7168, 14336): (512, 2, 2, 4),
    (12448, 7168): (256, 1, 2, 4),
    (3072, 7168): (256, 1, 3, 4),
}


@triton.jit
def _llg_gemm_kernel(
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
):
    pid_n = tl.program_id(0)
    offs_m = tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    x_ptrs = x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :]
    w_ptrs = w_ptr + offs_n[:, None] * K + offs_k[None, :]
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(0, K, BLOCK_K):
        x = tl.load(
            x_ptrs,
            mask=offs_m[:, None] < M,
            other=0.0,
            eviction_policy="evict_last",
        )
        w = tl.load(
            w_ptrs,
            mask=offs_n[:, None] < N,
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
def _llg_splitk_kernel(
    x_ptr,
    w_ptr,
    partial_ptr,
    M,
    N,
    K,
    stride_xm,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SPLIT_K: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    offs_m = tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    num_k_blocks = tl.cdiv(K, BLOCK_K)
    per_split = tl.cdiv(num_k_blocks, SPLIT_K)
    k_start = pid_k * per_split
    k_end = tl.minimum(k_start + per_split, num_k_blocks)
    x_ptrs = x_ptr + offs_m[:, None] * stride_xm + (k_start * BLOCK_K + offs_k)[None, :]
    w_ptrs = w_ptr + offs_n[:, None] * K + (k_start * BLOCK_K + offs_k)[None, :]
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(k_start, k_end):
        x = tl.load(
            x_ptrs,
            mask=offs_m[:, None] < M,
            other=0.0,
            eviction_policy="evict_last",
        )
        w = tl.load(
            w_ptrs,
            mask=offs_n[:, None] < N,
            other=0.0,
            eviction_policy="evict_first",
        )
        acc = tl.dot(x, tl.trans(w), acc)
        x_ptrs += BLOCK_K
        w_ptrs += BLOCK_K
    out_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tl.store(
        partial_ptr + pid_k * M * N + offs_m[:, None] * N + offs_n[None, :],
        acc,
        mask=out_mask,
    )


@triton.jit
def _llg_reduce_kernel(
    partial_ptr,
    out_ptr,
    residual_ptr,
    M,
    N,
    SPLIT_K: tl.constexpr,
    HAS_RESIDUAL: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < M * N
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for split in range(SPLIT_K):
        acc += tl.load(partial_ptr + split * M * N + offs, mask=mask, other=0.0)
    if HAS_RESIDUAL:
        acc += tl.load(residual_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    tl.store(out_ptr + offs, acc.to(tl.bfloat16), mask=mask)


@triton.jit
def _llg_dp1_kernel(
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
):
    """``RPP`` output rows per program, K reduced in registers (M == 1).

    This is the same streaming dot product vLLM's CuTe ``LLBf16Dotprod`` runs at
    ``M == 1``: one program per ``RPP`` weight rows, the activation row is read
    once per K chunk and reused across those rows, and the weight is loaded with
    ``evict_first`` because it is streamed exactly once (keeping it out of
    L1/L2 is what lets the reused activation row stay resident).
    """
    n0 = tl.program_id(0) * RPP
    offs_k = tl.arange(0, BLOCK)
    offs_r = tl.arange(0, RPP)
    acc = tl.zeros((RPP, BLOCK), dtype=tl.float32)
    x_ptrs = x_ptr + offs_k
    w_ptrs = w_ptr + (n0 + offs_r)[:, None] * K + offs_k[None, :]
    for _ in tl.range(0, K, BLOCK, loop_unroll_factor=UNROLL):
        x = tl.load(x_ptrs).to(tl.float32)
        w = tl.load(w_ptrs, eviction_policy="evict_first").to(tl.float32)
        acc += x[None, :] * w
        x_ptrs += BLOCK
        w_ptrs += BLOCK
    result = tl.sum(acc, axis=1)
    rows = n0 + offs_r
    row_mask = rows < N
    if HAS_RESIDUAL:
        result += tl.load(residual_ptr + rows, mask=row_mask, other=0.0).to(tl.float32)
    tl.store(out_ptr + rows, result.to(tl.bfloat16), mask=row_mask)


@triton.jit
def _llg_dpm_kernel(
    x_ptr,
    w_ptr,
    out_ptr,
    residual_ptr,
    N,
    K,
    stride_xm,
    HAS_RESIDUAL: tl.constexpr,
    MT: tl.constexpr,
    BLOCK: tl.constexpr,
    UNROLL: tl.constexpr,
):
    """2-4 tokens with one unrolled 1D accumulator per token, one row per program.

    A ``[MT, BLOCK]`` accumulator would broadcast the weight across the token
    axis every K step and Triton materializes that as a layout conversion. Four
    separate 1D accumulators keep every step thread-local, so this runs at the
    same per-row bandwidth as the ``M == 1`` kernel.
    """
    n = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    a0 = tl.zeros((BLOCK,), dtype=tl.float32)
    a1 = tl.zeros((BLOCK,), dtype=tl.float32)
    a2 = tl.zeros((BLOCK,), dtype=tl.float32)
    a3 = tl.zeros((BLOCK,), dtype=tl.float32)
    x0 = x_ptr + offs
    x1 = x0 + stride_xm
    x2 = x1 + stride_xm
    x3 = x2 + stride_xm
    w_ptrs = w_ptr + n * K + offs
    for _ in tl.range(0, K, BLOCK, loop_unroll_factor=UNROLL):
        w = tl.load(w_ptrs, eviction_policy="evict_first").to(tl.float32)
        a0 += w * tl.load(x0).to(tl.float32)
        if MT >= 2:
            a1 += w * tl.load(x1).to(tl.float32)
        if MT >= 3:
            a2 += w * tl.load(x2).to(tl.float32)
        if MT >= 4:
            a3 += w * tl.load(x3).to(tl.float32)
        w_ptrs += BLOCK
        x0 += BLOCK
        x1 += BLOCK
        x2 += BLOCK
        x3 += BLOCK
    r0 = tl.sum(a0)
    if HAS_RESIDUAL:
        r0 += tl.load(residual_ptr + n).to(tl.float32)
    tl.store(out_ptr + n, r0.to(tl.bfloat16))
    if MT >= 2:
        r1 = tl.sum(a1)
        if HAS_RESIDUAL:
            r1 += tl.load(residual_ptr + N + n).to(tl.float32)
        tl.store(out_ptr + N + n, r1.to(tl.bfloat16))
    if MT >= 3:
        r2 = tl.sum(a2)
        if HAS_RESIDUAL:
            r2 += tl.load(residual_ptr + 2 * N + n).to(tl.float32)
        tl.store(out_ptr + 2 * N + n, r2.to(tl.bfloat16))
    if MT >= 4:
        r3 = tl.sum(a3)
        if HAS_RESIDUAL:
            r3 += tl.load(residual_ptr + 3 * N + n).to(tl.float32)
        tl.store(out_ptr + 3 * N + n, r3.to(tl.bfloat16))


def _aligned(tensor):
    return tensor.data_ptr() % 16 == 0


def _run_gemm(x, w, out, residual_ptr, M, N, K, stride_xm, has_residual, config):
    block_n, block_k, num_warps, num_stages, split_k = config
    num_n = triton.cdiv(N, block_n)
    key = (
        "gemm",
        M,
        N,
        K,
        stride_xm,
        has_residual,
        block_n,
        block_k,
        num_warps,
        num_stages,
        split_k,
        _aligned(x),
        _aligned(w),
        _aligned(out),
        _aligned(residual_ptr),
    )
    runner = _RUNNERS.get(key)
    if split_k == 1:
        if runner is None:
            if len(_RUNNERS) >= _MAX_RUNNERS:
                _RUNNERS.clear()
            _RUNNERS[key] = _llg_gemm_kernel[(num_n,)](
                x,
                w,
                out,
                residual_ptr,
                M,
                N,
                K,
                stride_xm,
                has_residual,
                BLOCK_M,
                block_n,
                block_k,
                num_warps=num_warps,
                num_stages=num_stages,
            )
            return
        runner[(num_n, 1, 1)](
            x,
            w,
            out,
            residual_ptr,
            M,
            N,
            K,
            stride_xm,
            has_residual,
            BLOCK_M,
            block_n,
            block_k,
        )
        return
    if runner is None:
        if len(_RUNNERS) >= _MAX_RUNNERS:
            _RUNNERS.clear()
        _RUNNERS[key] = _llg_splitk_kernel[(num_n, split_k)](
            x,
            w,
            out,
            M,
            N,
            K,
            stride_xm,
            BLOCK_M,
            block_n,
            block_k,
            split_k,
            num_warps=num_warps,
            num_stages=num_stages,
        )
        return
    runner[(num_n, split_k, 1)](
        x,
        w,
        out,
        M,
        N,
        K,
        stride_xm,
        BLOCK_M,
        block_n,
        block_k,
        split_k,
    )


def _run_reduce(partial, out, residual_ptr, M, N, split_k, has_residual):
    grid = (triton.cdiv(M * N, REDUCE_BLOCK),)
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
        if len(_RUNNERS) >= _MAX_RUNNERS:
            _RUNNERS.clear()
        _RUNNERS[key] = _llg_reduce_kernel[grid](
            partial,
            out,
            residual_ptr,
            M,
            N,
            split_k,
            has_residual,
            REDUCE_BLOCK,
            num_warps=4,
        )
        return
    runner[(grid[0], 1, 1)](
        partial,
        out,
        residual_ptr,
        M,
        N,
        split_k,
        has_residual,
        REDUCE_BLOCK,
    )


def _run_dp1(x, weight, residual, config):
    """M == 1 streaming dot product, one program per output row."""
    M, K = x.shape
    N = weight.shape[0]
    block, num_warps, num_stages, unroll, rpp = config
    grid = (triton.cdiv(N, rpp),)
    out = torch.empty((M, N), dtype=torch.bfloat16, device=x.device)
    residual_ptr = residual if residual is not None else out
    has_residual = residual is not None
    key = (
        "dp1",
        N,
        K,
        has_residual,
        block,
        rpp,
        num_warps,
        num_stages,
        unroll,
        _aligned(x),
        _aligned(weight),
        _aligned(out),
        _aligned(residual_ptr),
    )
    runner = _RUNNERS.get(key)
    with torch_device_fn.device(x.device):
        if runner is None:
            if len(_RUNNERS) >= _MAX_RUNNERS:
                _RUNNERS.clear()
            _RUNNERS[key] = _llg_dp1_kernel[grid](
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
                num_warps=num_warps,
                num_stages=num_stages,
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
        )
    return out


def _run_dpm(x, weight, residual, config):
    """2-4 tokens, unrolled dot-product kernel."""
    M, K = x.shape
    N = weight.shape[0]
    block, num_warps, num_stages, unroll = config
    out = torch.empty((M, N), dtype=torch.bfloat16, device=x.device)
    residual_ptr = residual if residual is not None else out
    has_residual = residual is not None
    key = (
        "dpm",
        M,
        N,
        K,
        x.stride(0),
        has_residual,
        block,
        num_warps,
        num_stages,
        unroll,
        _aligned(x),
        _aligned(weight),
        _aligned(out),
        _aligned(residual_ptr),
    )
    runner = _RUNNERS.get(key)
    with torch_device_fn.device(x.device):
        if runner is None:
            if len(_RUNNERS) >= _MAX_RUNNERS:
                _RUNNERS.clear()
            _RUNNERS[key] = _llg_dpm_kernel[(N,)](
                x,
                weight,
                out,
                residual_ptr,
                N,
                K,
                x.stride(0),
                has_residual,
                M,
                block,
                unroll,
                num_warps=num_warps,
                num_stages=num_stages,
            )
            return out
        runner[(N, 1, 1)](
            x,
            weight,
            out,
            residual_ptr,
            N,
            K,
            x.stride(0),
            has_residual,
            M,
            block,
            unroll,
        )
    return out


# Shapes whose split-K path folds the partial reduction into the GEMM launch
# (the last CTA of each output tile reduces and resets the tile counter).
_FUSED_SHAPES = {(1536, 7168), (2112, 7168)}
_COUNTERS = {}


def _tile_counter(num_n, device, stream):
    """Zeroed arrival counters for one output tile set on one stream.

    The counter is per ``(device, stream, num_n)``: kernels on different streams
    can overlap, and sharing a counter between them would let one launch consume
    another launch's arrivals. Kernels on the same stream are ordered by the
    stream, so a single buffer is safe there. The fused kernel resets each
    counter to 0 before returning, so no memset is needed per call.
    """
    key = (str(device), int(stream), num_n)
    buf = _COUNTERS.get(key)
    if buf is None:
        buf = torch.zeros(num_n, dtype=torch.int32, device=device)
        _COUNTERS[key] = buf
    return buf


@triton.jit
def _llg_fused_splitk_kernel(
    x_ptr,
    w_ptr,
    out_ptr,
    residual_ptr,
    partial_ptr,
    counter_ptr,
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
    """Split-K GEMM whose last CTA per output tile reduces the partials.

    A second reduce launch costs ~2 us, which is the whole gap to the vLLM
    baseline on the M=16 projections. Each tile counts arrivals; the CTA that
    sees the last arrival loads the SPLIT_K partials in order, adds the
    residual and writes the bf16 tile, then resets its counter so the next call
    sees a clean tile. ``counter_ptr`` belongs to one stream (see
    ``_tile_counter``), so overlapping launches on other streams cannot consume
    this launch's arrivals.
    """
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    offs_m = tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    total_k = tl.cdiv(K, BLOCK_K)
    per_split = tl.cdiv(total_k, SPLIT_K)
    k_start = pid_k * per_split
    k_end = tl.minimum(k_start + per_split, total_k)
    x_ptrs = x_ptr + offs_m[:, None] * stride_xm + (k_start * BLOCK_K + offs_k)[None, :]
    w_ptrs = w_ptr + offs_n[:, None] * K + (k_start * BLOCK_K + offs_k)[None, :]
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(k_start, k_end):
        x = tl.load(
            x_ptrs,
            mask=offs_m[:, None] < M,
            other=0.0,
            eviction_policy="evict_last",
        )
        w = tl.load(
            w_ptrs,
            mask=offs_n[:, None] < N,
            other=0.0,
            eviction_policy="evict_first",
        )
        acc = tl.dot(x, tl.trans(w), acc)
        x_ptrs += BLOCK_K
        w_ptrs += BLOCK_K
    out_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tl.store(
        partial_ptr + pid_k * M * N + offs_m[:, None] * N + offs_n[None, :],
        acc,
        mask=out_mask,
    )
    tl.debug_barrier()
    old = tl.atomic_add(counter_ptr + pid_n, 1, sem="acq_rel", scope="gpu")
    if old == SPLIT_K - 1:
        total = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for split in tl.static_range(SPLIT_K):
            total += tl.load(
                partial_ptr + split * M * N + offs_m[:, None] * N + offs_n[None, :],
                mask=out_mask,
                other=0.0,
            )
        if HAS_RESIDUAL:
            total += tl.load(
                residual_ptr + offs_m[:, None] * N + offs_n[None, :],
                mask=out_mask,
                other=0.0,
            ).to(tl.float32)
        tl.store(
            out_ptr + offs_m[:, None] * N + offs_n[None, :],
            total.to(tl.bfloat16),
            mask=out_mask,
        )
        tl.store(counter_ptr + pid_n, 0)


def _run_fused(x, weight, residual, config):
    """Split-K GEMM with the reduction folded into the same launch."""
    M, K = x.shape
    N = weight.shape[0]
    block_n, block_k, num_warps, num_stages, split_k = config
    num_n = triton.cdiv(N, block_n)
    out = torch.empty((M, N), dtype=torch.bfloat16, device=x.device)
    residual_ptr = residual if residual is not None else out
    has_residual = residual is not None
    partial = torch.empty((split_k, M, N), dtype=torch.float32, device=x.device)
    counter = _tile_counter(
        num_n, x.device, torch.cuda.current_stream(x.device).cuda_stream
    )
    key = (
        "fused",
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
        _aligned(out),
        _aligned(residual_ptr),
    )
    runner = _RUNNERS.get(key)
    with torch_device_fn.device(x.device):
        if runner is None:
            if len(_RUNNERS) >= _MAX_RUNNERS:
                _RUNNERS.clear()
            _RUNNERS[key] = _llg_fused_splitk_kernel[(num_n, split_k)](
                x,
                weight,
                out,
                residual_ptr,
                partial,
                counter,
                M,
                N,
                K,
                x.stride(0),
                has_residual,
                BLOCK_M,
                block_n,
                block_k,
                split_k,
                num_warps=num_warps,
                num_stages=num_stages,
            )
            return out
        runner[(num_n, split_k, 1)](
            x,
            weight,
            out,
            residual_ptr,
            partial,
            counter,
            M,
            N,
            K,
            x.stride(0),
            has_residual,
            BLOCK_M,
            block_n,
            block_k,
            split_k,
        )
    return out


def _run(x, weight, residual, config):
    M, K = x.shape
    N = weight.shape[0]
    split_k = config[4]
    out = torch.empty((M, N), dtype=torch.bfloat16, device=x.device)
    residual_ptr = residual if residual is not None else out
    with torch_device_fn.device(x.device):
        if split_k == 1:
            _run_gemm(
                x,
                weight,
                out,
                residual_ptr,
                M,
                N,
                K,
                x.stride(0),
                residual is not None,
                config,
            )
        else:
            partial = torch.empty((split_k, M, N), dtype=torch.float32, device=x.device)
            _run_gemm(
                x,
                weight,
                partial,
                residual_ptr,
                M,
                N,
                K,
                x.stride(0),
                False,
                config,
            )
            _run_reduce(partial, out, residual_ptr, M, N, split_k, residual is not None)
    return out


def try_low_latency_gemm(
    x: torch.Tensor,
    weight: torch.Tensor,
    residual: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """H100 shape-selected skinny GEMM, or ``None`` to fall back."""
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
    if num_tokens == 1 and shape in _DP1_CONFIGS:
        return _run_dp1(x, weight, residual, _DP1_CONFIGS[shape])
    if 1 < num_tokens <= 4 and shape in _DPM_CONFIGS:
        return _run_dpm(x, weight, residual, _DPM_CONFIGS[shape])
    config = _CONFIGS.get(shape)
    if config is None:
        # Not in the measured Hopper table: use the portable implementation.
        return _generic_try_low_latency_gemm(x, weight, residual)
    if shape in _FUSED_SHAPES and config[4] > 1:
        return _run_fused(x, weight, residual, config)
    return _run(x, weight, residual, config)
