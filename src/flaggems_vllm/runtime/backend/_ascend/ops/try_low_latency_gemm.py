# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Ascend 910B ``try_low_latency_gemm`` for Kimi-K3 decode projections.

Same vLLM 0.32 interface, projection table and ``None`` fallback as
``flaggems_vllm.ops.try_low_latency_gemm``, tuned for the Ascend 910B4
(220x architecture, 40 vector cores):

* Every projection runs one ``tl.dot`` kernel with ``BLOCK_M = 16``.  At these
  token counts the weight read dominates (``M <= 16`` does not change the
  weight traffic), so the cube forms the product from a 16-row activation tile
  while the weight tile stays contiguous along ``K`` and reaches HBM bandwidth.
  A hand-written streaming dot product (``tl.sum(w * x)``) is ~2x slower on this
  backend: the vector reduction does not overlap the K stream the way the cube
  pipeline does.
* The weight tile is loaded as ``[BLOCK_N, BLOCK_K]`` and fed to ``tl.dot`` as
  ``tl.trans(w)``, which Ascend lowers into the cube's native transposed-B
  operand, so the weight stream stays vectorized.
* Each measured ``BLOCK_K`` divides its projection's ``K``, so the kernel takes
  no K tail.  ``K = 4224`` (not a multiple of 256) runs a 128-wide K tile.
  Shapes outside the measured table fall back to the portable implementation.

The configs are measured on 910B4 over the vLLM 0.32 SM90 projection table, one
entry per ``(N, K)``: ``N <= 3072`` and ``N = 20480`` want 256 output rows per
program, the other projections 128, and a 256-wide K tile keeps the DMA stream
long enough wherever it divides ``K``.  The benchmark compares against the
optest vLLM 0.32 H800 recording with this chip's achievable-bandwidth factor
from ``_scaling_factors`` (Ascend910B4), matching the other Ascend
equivalent-performance benchmarks.
"""

import logging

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

logger = logging.getLogger(__name__)

BLOCK_M = 16

# local (N, K) -> (BLOCK_N, BLOCK_K, num_warps, num_stages), measured on 910B4
# over the vLLM 0.32 SM90 projection table.
_CONFIGS = {
    (1536, 128): (256, 128, 4, 2),
    (3072, 128): (256, 128, 4, 2),
    (1536, 7168): (128, 256, 4, 2),
    (3072, 7168): (256, 256, 4, 2),
    (2112, 7168): (128, 256, 4, 2),
    (2304, 1536): (128, 256, 4, 2),
    (4608, 1536): (256, 256, 4, 2),
    (3584, 7168): (256, 256, 4, 2),
    (6288, 7168): (128, 256, 4, 2),
    (12448, 7168): (128, 256, 4, 2),
    (7168, 768): (128, 256, 4, 2),
    (7168, 1536): (128, 256, 4, 2),
    (7168, 3072): (128, 256, 4, 2),
    (7168, 3584): (128, 256, 4, 2),
    (7168, 4224): (128, 128, 4, 2),
    (7168, 8448): (128, 256, 4, 2),
    (7168, 14336): (128, 256, 4, 2),
    (20480, 7168): (256, 256, 4, 2),
}


@triton.jit
def _low_latency_gemm_kernel(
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
    """Cube ``tl.dot`` over a 16-row activation tile and a streamed weight tile."""
    pid_n = tl.program_id(0)
    offs_m = tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    x_ptrs = x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :]
    w_ptrs = w_ptr + offs_n[:, None] * K + offs_k[None, :]
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in tl.range(0, tl.cdiv(K, BLOCK_K)):
        x = tl.load(x_ptrs, mask=offs_m[:, None] < M, other=0.0)
        w = tl.load(w_ptrs, mask=offs_n[:, None] < N, other=0.0)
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


def _run(x, weight, residual, config):
    m, k = x.shape
    n = weight.shape[0]
    block_n, block_k, num_warps, num_stages = config
    residual_arg = residual if residual is not None else x
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    grid = (triton.cdiv(n, block_n),)
    with torch_device_fn.device(x.device):
        _low_latency_gemm_kernel[grid](
            x,
            weight,
            out,
            residual_arg,
            m,
            n,
            k,
            x.stride(0),
            residual is not None,
            BLOCK_M,
            block_n,
            block_k,
            num_warps=num_warps,
            num_stages=num_stages,
        )
    return out


def try_low_latency_gemm(
    x: torch.Tensor,
    weight: torch.Tensor,
    residual: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """Ascend 910B shape-selected skinny GEMM, or ``None`` to fall back."""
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
    config = _CONFIGS.get(shape)
    if config is None or shape[1] % config[1] != 0:
        # Not in the measured 910B table (or a K tail the kernel does not take):
        # use the portable implementation.
        return _generic_try_low_latency_gemm(x, weight, residual)
    logger.debug(
        "GEMS_ASCEND TRY_LOW_LATENCY_GEMM, shape: [%s, %s, %s](M, N, K)",
        num_tokens,
        weight.shape[0],
        weight.shape[1],
    )
    return _run(x, weight, residual, config)
