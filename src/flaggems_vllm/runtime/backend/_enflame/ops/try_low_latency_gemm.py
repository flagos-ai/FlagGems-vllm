# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Shape-selected low-latency BF16 GEMM (vLLM 0.32 ``try_low_latency_gemm``).

Kimi-K3 decode projections run ``x[M, K] @ weight[N, K].T`` with ``M <= 16``,
where the dense path is dominated by reading the weight and the kernel launch.
vLLM 0.32 exposes :func:`vllm.models.kimi_k3.nvidia.low_latency_gemm.
try_low_latency_gemm` for this case: it resolves a per-``(N, K)``/token-count
plan and returns ``None`` when the shape is not in the table, so the caller can
fall back to ``F.linear``.

This module is the portable implementation of that interface:

* the same input guards (packed row-major BF16 operands, same device, matching
  ``K``, ``M == 1`` or an 8-element-aligned row stride),
* the same per-projection token table as vLLM's SM90 (H100/H200) table, i.e. the
  same shapes return a tensor and the rest return ``None``,
* an optional ``residual`` added in FP32 before the BF16 store. vLLM's SM100
  and SM103 tables define that variant for ``7168x3584`` at 1-4 tokens; SM90 has
  no residual configs, so on H100 this is an available extension rather than a
  behavior vLLM itself uses.

The kernel is a plain blocked Triton GEMM with ``BLOCK_M = 16``. It is portable
and exact; the vendor modules under ``runtime/backend`` replace it with measured
tile configs (``_nvidia/hopper``, ``_hygon``, ``_metax``, ``_mthreads``, ``_thead``
and ``_ascend``).
"""

import logging
import os

import torch
import triton
import triton.language as tl

from flaggems_vllm import runtime
from flaggems_vllm.runtime import torch_device_fn

logger = logging.getLogger(__name__)

# The dense path only ever uses 16 or fewer rows for these projections; a 16-row
# MMA tile covers the whole batch without changing the weight traffic.
BLOCK_M = 16
BLOCK_N = 64
BLOCK_K = 64
NUM_WARPS = 4
NUM_STAGES = 4

# Local (N, K) -> token counts that vLLM 0.32 serves from this interface on SM90
# (``KIMI_K3_PROJECTIONS_SM90``): the union of the CuTe and ``dsv3_fused_a``
# entries. Shapes and token counts outside this table fall back to ``F.linear``.
PROJECTIONS = {
    (1536, 128): frozenset(range(1, 9)),
    (3072, 128): frozenset({1, 2, 5, 6, 7, 8, 9}),
    (1536, 7168): frozenset(range(1, 17)),
    (3072, 7168): frozenset(range(1, 5)),
    (2112, 7168): frozenset(range(1, 17)),
    (2304, 1536): frozenset(range(1, 9)),
    (4608, 1536): frozenset(range(1, 4)),
    (3584, 7168): frozenset(range(1, 4)),
    (6288, 7168): frozenset(range(1, 4)),
    (12448, 7168): frozenset(range(1, 4)),
    (7168, 768): frozenset(range(1, 3)),
    (7168, 1536): frozenset(range(1, 3)),
    (7168, 3072): frozenset(range(1, 4)),
    (7168, 3584): frozenset(range(1, 4)),
    (7168, 4224): frozenset(range(1, 3)),
    (7168, 8448): frozenset(range(1, 3)),
    (7168, 14336): frozenset(range(1, 3)),
    (20480, 7168): frozenset(range(1, 4)),
}

# Shapes with a residual variant in vLLM's SM100/SM103 tables and their token
# counts. The SM90 table has no ``residual_configs`` entry, so on H100 vLLM
# returns ``None`` for every residual call; serving these here is an extension,
# not a mirror of the SM90 fallback behavior.
RESIDUAL_PROJECTIONS = {
    (7168, 3584): frozenset(range(1, 5)),
}


def _is_packed_row_major(tensor):
    return tensor.dim() == 2 and tensor.stride() == (tensor.shape[1], 1)


def _batch_invariant_enabled():
    """Mirror ``envs.VLLM_BATCH_INVARIANT``: batch-invariant runs skip this op."""
    return bool(int(os.getenv("VLLM_BATCH_INVARIANT", "0")))


def _on_active_device(tensor):
    """True when ``tensor`` lives on the backend FlagGems is running on.

    ``tensor.is_cuda`` is only meaningful on NVIDIA; the vendor backends expose
    their own device namespace (``musa``, ``npu``, ...) through
    ``flaggems_vllm.runtime.device``.
    """
    return tensor.device.type == runtime.device.name


def _runtime_ok(x, weight):
    """Same operand guards as vLLM's ``_runtime_ok``."""
    return (
        x.dim() == 2
        and x.stride(1) == 1
        and (x.shape[0] == 1 or x.stride(0) % 8 == 0)
        and _is_packed_row_major(weight)
        and x.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and _on_active_device(x)
        and _on_active_device(weight)
        and x.device == weight.device
        and x.shape[1] == weight.shape[1]
    )


def _residual_ok(x, weight, residual):
    """Same residual guards as vLLM's ``_residual_ok``."""
    return (
        _is_packed_row_major(x)
        and residual.dim() == 2
        and residual.dtype == torch.bfloat16
        and _on_active_device(residual)
        and residual.device == x.device
        and residual.is_contiguous()
        and residual.shape == (x.shape[0], weight.shape[0])
    )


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
    EVEN_K: tl.constexpr,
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
    for k_start in range(0, K, BLOCK_K):
        x = tl.load(x_ptrs, mask=offs_m[:, None] < M, other=0.0)
        if EVEN_K:
            w = tl.load(w_ptrs, mask=offs_n[:, None] < N, other=0.0)
        else:
            w = tl.load(
                w_ptrs,
                mask=(offs_n[:, None] < N) & (offs_k[None, :] < K - k_start),
                other=0.0,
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


def _run(x, weight, residual):
    M, K = x.shape
    N = weight.shape[0]
    out = torch.empty((M, N), dtype=torch.bfloat16, device=x.device)
    residual_arg = residual if residual is not None else out
    grid = (triton.cdiv(N, BLOCK_N),)
    with torch_device_fn.device(x.device):
        _low_latency_gemm_kernel[grid](
            x,
            weight,
            out,
            residual_arg,
            M,
            N,
            K,
            x.stride(0),
            HAS_RESIDUAL=residual is not None,
            EVEN_K=K % BLOCK_K == 0,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            BLOCK_K=BLOCK_K,
            num_warps=NUM_WARPS,
            num_stages=NUM_STAGES,
        )
    return out


def try_low_latency_gemm(
    x: torch.Tensor,
    weight: torch.Tensor,
    residual: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """Run the shape-selected skinny GEMM, or return ``None`` to fall back.

    Args:
        x: Packed activations ``[M, K]``, BF16, ``M <= 16``.
        weight: Packed row-major weight ``[N, K]``, BF16.
        residual: Optional ``[M, N]`` BF16 tensor added to the product.

    Returns:
        ``x @ weight.T`` (plus ``residual``) as ``[M, N]`` BF16, or ``None``
        when this shape is not served by the low-latency table.
    """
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
    logger.debug(
        "GEMS_ENFLAME FlagGems-vllm try_low_latency_gemm, general, "
        "shape: [%s, %s, %s](M, N, K)",
        num_tokens,
        weight.shape[0],
        weight.shape[1],
    )
    return _run(x, weight, residual)
