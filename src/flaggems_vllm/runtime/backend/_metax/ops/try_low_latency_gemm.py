# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""MetaX C550 ``try_low_latency_gemm`` for Kimi-K3 decode projections.

Same vLLM 0.32 interface, projection table and ``None`` fallback as
``flaggems_vllm.ops.try_low_latency_gemm``, tuned for the C550 (104 SMs, 8 MB
L2, MACA 3.8):

* ``M == 1`` runs a streaming dot-product kernel: each program keeps only the
  ``BLOCK_N`` output accumulators, loads the weight tile once and reuses the
  single activation chunk.  ``tl.sum`` is evaluated in FP32 (FlagTree's MACA
  backend currently rejects a BF16 reduction), and the decoder shapes are all
  memory-bound, so this matches a pure weight-read kernel while avoiding the
  16-row MMA padding of the generic implementation.
* ``M > 1`` runs a ``tl.dot`` kernel that loads the weight tile in ``[K, N]``
  order and transposes only the tiny activation tile.  This removes the
  per-iteration weight-layout conversion that dominated the generic path.
* ``K == 128`` shapes use a multi-row dot-product kernel instead: with such a
  short reduction the MMA/layout overhead dominates, while the
  ``[M, BLOCK_N, BLOCK_K]`` temporary is small enough to stay in registers.
* Narrow projections (``N <= 4608``) split the reduction over K: only
  ``N / BLOCK_N`` programs exist otherwise, which leaves most of the 104 SMs
  idle on a memory-bound kernel.  Split-K writes FP32 partials that a small
  second kernel reduces into the BF16 output (the same structure as the Hopper
  specialization).
* Configs below are measured on C550 over the vLLM 0.32 SM90 projection table,
  one entry per ``(N, K)`` and separately for ``M == 1`` / ``M > 1``.  Shapes
  outside the measured table fall back to the portable implementation.
* Compiled kernels are cached per specialization, so repeat calls skip
  Triton's per-call signature hashing; at these token counts the host dispatch
  would otherwise be a large fraction of the measured time.

The benchmark compares against the optest vLLM 0.32 recording on H800 with the
C550 achievable-bandwidth factor (0.46525), matching the other MetaX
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
REDUCE_BLOCK_N = 64

# (N, K) -> (BLOCK_N, BLOCK_K, num_warps, num_stages, SPLIT_K) measured on C550.
_DP1_CONFIGS = {
    (1536, 128): (16, 256, 8, 3, 1),
    (3072, 128): (16, 128, 4, 6, 1),
    (1536, 7168): (16, 256, 8, 3, 1),
    (3072, 7168): (16, 128, 4, 6, 1),
    (2112, 7168): (32, 256, 8, 3, 1),
    (2304, 1536): (64, 128, 4, 3, 1),
    (4608, 1536): (16, 128, 4, 4, 1),
    (3584, 7168): (16, 128, 4, 4, 1),
    (6288, 7168): (32, 128, 4, 4, 1),
    (12448, 7168): (64, 128, 4, 3, 1),
    (7168, 768): (16, 128, 4, 6, 1),
    (7168, 1536): (16, 128, 4, 6, 1),
    (7168, 3072): (16, 128, 4, 6, 1),
    (7168, 3584): (32, 128, 4, 3, 2),
    (7168, 4224): (16, 256, 8, 4, 2),
    (7168, 8448): (16, 256, 8, 4, 2),
    (7168, 14336): (16, 128, 4, 4, 2),
    (20480, 7168): (16, 128, 4, 6, 1),
}

_DOT_CONFIGS = {
    (1536, 128): (32, 256, 4, 4, 1),
    (3072, 128): (32, 128, 4, 4, 1),
    (1536, 7168): (16, 128, 4, 4, 4),
    (3072, 7168): (32, 128, 4, 4, 2),
    (2112, 7168): (32, 128, 4, 6, 4),
    (2304, 1536): (32, 256, 4, 4, 1),
    (4608, 1536): (32, 128, 4, 4, 1),
    (3584, 7168): (32, 128, 4, 4, 4),
    (6288, 7168): (32, 128, 4, 4, 4),
    (12448, 7168): (32, 128, 4, 4, 4),
    (7168, 768): (32, 128, 4, 4, 1),
    (7168, 1536): (32, 128, 4, 4, 1),
    (7168, 3072): (32, 128, 4, 4, 1),
    (7168, 3584): (32, 128, 4, 4, 4),
    (7168, 4224): (32, 128, 4, 4, 4),
    (7168, 8448): (32, 128, 4, 4, 4),
    (7168, 14336): (32, 128, 4, 4, 4),
    (20480, 7168): (32, 128, 4, 4, 4),
}

# K=128 projections use the multi-row dot-product kernel: with such a short
# reduction the tl.dot kernel is dominated by MMA/layout overhead (15.7 us vs
# 10.7 us), and the [M, BLOCK_N, BLOCK_K] temporary is tiny enough to stay in
# registers.  The M=1 entry is kept separate because the streaming kernel wants
# a wider tile when it does not have to hold M rows.
# (BLOCK_N, BLOCK_K, num_warps, num_stages).
_TINY_CONFIGS = {
    (1536, 128): (8, 16, 4, 3),
    (3072, 128): (8, 16, 4, 3),
}
_TINY_DP_CONFIGS = {
    (1536, 128): (16, 32, 2, 3),
    (3072, 128): (16, 16, 4, 3),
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
    pid = tl.program_id(0)
    num_n = tl.cdiv(N, BLOCK_N)
    pid_n = pid % num_n
    pid_k = pid // num_n
    k_per = tl.cdiv(tl.cdiv(K, BLOCK_K), SPLIT_K) * BLOCK_K
    k_start = pid_k * k_per
    k_end = tl.minimum(k_start + k_per, K)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    x_ptrs = x_ptr + k_start + offs_k
    w_ptrs = w_ptr + offs_n[:, None] * K + k_start + offs_k[None, :]
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for k in range(k_start, k_end, BLOCK_K):
        remain = k_end - k
        x = tl.load(x_ptrs, mask=offs_k < remain, other=0.0).to(tl.float32)
        w = tl.load(
            w_ptrs,
            mask=(offs_n[:, None] < N) & (offs_k[None, :] < remain),
            other=0.0,
        ).to(tl.float32)
        acc += tl.sum(w * x[None, :], axis=1)
        x_ptrs += BLOCK_K
        w_ptrs += BLOCK_K
    mask = offs_n < N
    if HAS_RESIDUAL and SPLIT_K == 1:
        acc += tl.load(residual_ptr + offs_n, mask=mask, other=0.0).to(tl.float32)
    tl.store(out_ptr + pid_k * N + offs_n, acc, mask=mask)


@triton.jit
def _mdp_kernel(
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
    HAS_RESIDUAL: tl.constexpr,
):
    pid_n = tl.program_id(0)
    offs_m = tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    x_ptrs = x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :]
    w_ptrs = w_ptr + offs_n[:, None] * K + offs_k[None, :]
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, K, BLOCK_K):
        remain = K - k
        x = tl.load(
            x_ptrs,
            mask=(offs_m[:, None] < M) & (offs_k[None, :] < remain),
            other=0.0,
        ).to(tl.float32)
        w = tl.load(
            w_ptrs,
            mask=(offs_n[:, None] < N) & (offs_k[None, :] < remain),
            other=0.0,
        ).to(tl.float32)
        acc += tl.sum(x[:, None, :] * w[None, :, :], axis=2)
        x_ptrs += BLOCK_K
        w_ptrs += BLOCK_K
    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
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
    # Load both operands K-major; transposing the 16-row activation tile is far
    # cheaper than converting the weight tile on every K step.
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
    pid_n = tl.program_id(0)
    offs_m = tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for s in tl.static_range(SPLIT_K):
        acc += tl.load(
            partial_ptr + (s * M + offs_m[:, None]) * N + offs_n[None, :],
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


def _launch_reduce(partial, out, residual_arg, m, n, split_k, has_residual):
    grid = (triton.cdiv(n, REDUCE_BLOCK_N),)
    key = (
        "reduce",
        m,
        n,
        split_k,
        has_residual,
        _aligned(partial),
        _aligned(out),
        _aligned(residual_arg),
    )
    runner = _RUNNERS.get(key)
    if runner is None:
        if len(_RUNNERS) >= _MAX_RUNNERS:
            _RUNNERS.clear()
        _RUNNERS[key] = _reduce_kernel[grid](
            partial,
            out,
            residual_arg,
            m,
            n,
            BLOCK_M,
            REDUCE_BLOCK_N,
            split_k,
            has_residual,
            num_warps=4,
        )
        return
    runner[grid + (1, 1)](
        partial,
        out,
        residual_arg,
        m,
        n,
        BLOCK_M,
        REDUCE_BLOCK_N,
        split_k,
        has_residual,
    )


def _launch_dp(x, weight, out, residual, config):
    m, k = x.shape
    n = weight.shape[0]
    block_n, block_k, num_warps, num_stages, split_k = config
    has_residual = residual is not None
    residual_arg = residual if has_residual else out
    if split_k == 1:
        grid = (triton.cdiv(n, block_n),)
        key = (
            "dp",
            m,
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
        runner = _RUNNERS.get(key)
        if runner is None:
            if len(_RUNNERS) >= _MAX_RUNNERS:
                _RUNNERS.clear()
            _RUNNERS[key] = _dp_kernel[grid](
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
            )
            return
        runner[grid + (1, 1)](
            x, weight, out, residual_arg, n, k, block_n, block_k, 1, has_residual
        )
        return
    partial = torch.empty((split_k, m, n), dtype=torch.float32, device=x.device)
    grid = (triton.cdiv(n, block_n) * split_k,)
    key = (
        "dp_split",
        m,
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
    runner = _RUNNERS.get(key)
    if runner is None:
        if len(_RUNNERS) >= _MAX_RUNNERS:
            _RUNNERS.clear()
        _RUNNERS[key] = _dp_kernel[grid](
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
        )
    else:
        runner[grid + (1, 1)](
            x, weight, partial, partial, n, k, block_n, block_k, split_k, False
        )
    _launch_reduce(partial, out, residual_arg, m, n, split_k, has_residual)


def _launch_mdp(x, weight, out, residual, config):
    m, k = x.shape
    n = weight.shape[0]
    block_n, block_k, num_warps, num_stages = config
    block_m = 1
    while block_m < m:
        block_m *= 2
    block_m = min(block_m, BLOCK_M)
    has_residual = residual is not None
    residual_arg = residual if has_residual else out
    grid = (triton.cdiv(n, block_n),)
    key = (
        "mdp",
        block_m,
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
    runner = _RUNNERS.get(key)
    if runner is None:
        if len(_RUNNERS) >= _MAX_RUNNERS:
            _RUNNERS.clear()
        _RUNNERS[key] = _mdp_kernel[grid](
            x,
            weight,
            out,
            residual_arg,
            m,
            n,
            k,
            x.stride(0),
            block_m,
            block_n,
            block_k,
            has_residual,
            num_warps=num_warps,
            num_stages=num_stages,
        )
        return
    runner[grid + (1, 1)](
        x,
        weight,
        out,
        residual_arg,
        m,
        n,
        k,
        x.stride(0),
        block_m,
        block_n,
        block_k,
        has_residual,
    )


def _launch_dot(x, weight, out, residual, config):
    m, k = x.shape
    n = weight.shape[0]
    block_n, block_k, num_warps, num_stages, split_k = config
    has_residual = residual is not None
    residual_arg = residual if has_residual else out
    if split_k == 1:
        grid = (triton.cdiv(n, block_n),)
        key = (
            "dot",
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
        runner = _RUNNERS.get(key)
        if runner is None:
            if len(_RUNNERS) >= _MAX_RUNNERS:
                _RUNNERS.clear()
            _RUNNERS[key] = _dot_kernel[grid](
                x,
                weight,
                out,
                residual_arg,
                m,
                n,
                k,
                x.stride(0),
                BLOCK_M,
                block_n,
                block_k,
                1,
                has_residual,
                num_warps=num_warps,
                num_stages=num_stages,
            )
            return
        runner[grid + (1, 1)](
            x,
            weight,
            out,
            residual_arg,
            m,
            n,
            k,
            x.stride(0),
            BLOCK_M,
            block_n,
            block_k,
            1,
            has_residual,
        )
        return
    partial = torch.empty((split_k, m, n), dtype=torch.float32, device=x.device)
    grid = (triton.cdiv(n, block_n) * split_k,)
    key = (
        "dot_split",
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
    runner = _RUNNERS.get(key)
    if runner is None:
        if len(_RUNNERS) >= _MAX_RUNNERS:
            _RUNNERS.clear()
        _RUNNERS[key] = _dot_kernel[grid](
            x,
            weight,
            partial,
            partial,
            m,
            n,
            k,
            x.stride(0),
            BLOCK_M,
            block_n,
            block_k,
            split_k,
            False,
            num_warps=num_warps,
            num_stages=num_stages,
        )
    else:
        runner[grid + (1, 1)](
            x,
            weight,
            partial,
            partial,
            m,
            n,
            k,
            x.stride(0),
            BLOCK_M,
            block_n,
            block_k,
            split_k,
            False,
        )
    _launch_reduce(partial, out, residual_arg, m, n, split_k, has_residual)


def _run(x, weight, residual, config, tiny=False):
    m, _ = x.shape
    n = weight.shape[0]
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    with torch_device_fn.device(x.device):
        if tiny:
            _launch_mdp(x, weight, out, residual, config)
        elif m == 1:
            _launch_dp(x, weight, out, residual, config)
        else:
            _launch_dot(x, weight, out, residual, config)
    return out


def try_low_latency_gemm(
    x: torch.Tensor,
    weight: torch.Tensor,
    residual: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """C550 shape-selected skinny GEMM, or ``None`` to fall back."""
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
    if shape in _TINY_CONFIGS and num_tokens <= 8:
        config = _TINY_DP_CONFIGS[shape] if num_tokens == 1 else _TINY_CONFIGS[shape]
        tiny = True
    elif num_tokens == 1:
        config = _DP1_CONFIGS.get(shape)
        tiny = False
    else:
        config = _DOT_CONFIGS.get(shape)
        tiny = False
    if config is None:
        # Not in the measured C550 table: use the portable implementation.
        return _generic_try_low_latency_gemm(x, weight, residual)
    return _run(x, weight, residual, config, tiny=tiny)

