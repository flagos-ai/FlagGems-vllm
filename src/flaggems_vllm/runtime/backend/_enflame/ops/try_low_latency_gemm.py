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
BLOCK_N = 128
BLOCK_K = 1024
NUM_WARPS = 1
NUM_STAGES = 2

# Measured (N, K) -> (BLOCK_N, BLOCK_K, warps, stages, grid_cap, small_n).
_CONFIGS = {
    (1536, 128): (128, 128, 1, 2, 48, 0),
    (3072, 128): (128, 128, 1, 2, 48, 0),
    (1536, 7168): (32, 2048, 1, 2, 48, 0),
    (3072, 7168): (64, 1024, 1, 2, 48, 0),
    (2112, 7168): (64, 2048, 1, 2, 48, 0),
    (2304, 1536): (64, 1024, 1, 2, 48, 0),
    (4608, 1536): (128, 512, 1, 2, 48, 0),
    (3584, 7168): (128, 1024, 1, 2, 48, 0),
    (6288, 7168): (64, 2048, 1, 2, 48, 16),
    (12448, 7168): (64, 2048, 1, 2, 48, 16),
    (7168, 768): (128, 1024, 1, 2, 48, 0),
    (7168, 1536): (64, 2048, 1, 2, 40, 0),
    (7168, 3072): (64, 2048, 1, 2, 40, 0),
    (7168, 3584): (64, 2048, 1, 2, 40, 0),
    (7168, 4224): (64, 2048, 1, 2, 40, 0),
    (7168, 8448): (64, 2048, 1, 2, 40, 0),
    (7168, 14336): (64, 2048, 1, 2, 40, 0),
    (20480, 7168): (64, 2048, 1, 2, 48, 0),
}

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
    BULK_TILES,
    HAS_RESIDUAL: tl.constexpr,
    HAS_N_TAIL: tl.constexpr,
    HAS_SMALL: tl.constexpr,
    M_IS_1: tl.constexpr,
    ROWS: tl.constexpr,
    FULL_M: tl.constexpr,
    TAIL_K: tl.constexpr,
    TAIL_EXACT: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SMALL_N: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    k_full_end = (K // BLOCK_K) * BLOCK_K
    offs_m = tl.arange(0, BLOCK_M)
    offs_k = tl.arange(0, BLOCK_K)
    for tile_id in range(pid, BULK_TILES, num_progs):
        offs_n = tile_id * BLOCK_N + tl.arange(0, BLOCK_N)
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k_start in range(0, k_full_end, BLOCK_K):
            offs_kc = k_start + offs_k
            w_ptrs = w_ptr + offs_n[:, None] * K + offs_kc[None, :]
            if M_IS_1:
                x_row = tl.load(x_ptr + offs_kc)
                x = tl.broadcast_to(x_row[None, :], (BLOCK_M, BLOCK_K))
            else:
                if BLOCK_M <= 4 and BLOCK_K >= 1024:
                    x = tl.zeros((BLOCK_M, BLOCK_K), dtype=tl.bfloat16)
                    for r in tl.static_range(0, ROWS):
                        xr = tl.load(x_ptr + r * stride_xm + offs_kc)
                        x = tl.where(offs_m[:, None] == r, xr[None, :], x)
                else:
                    x_ptrs = x_ptr + offs_m[:, None] * stride_xm + offs_kc[None, :]
                    if FULL_M:
                        x = tl.load(x_ptrs)
                    else:
                        x = tl.load(x_ptrs, mask=offs_m[:, None] < M, other=0.0)
            w = tl.load(w_ptrs)
            acc = tl.dot(x, tl.trans(w), acc)
        if TAIL_K > 0:
            k_tail = k_full_end + tl.arange(0, TAIL_K)
            w_ptrs = w_ptr + offs_n[:, None] * K + k_tail[None, :]
            if M_IS_1:
                if TAIL_EXACT:
                    x_row = tl.load(x_ptr + k_tail)
                else:
                    x_row = tl.load(x_ptr + k_tail, mask=k_tail < K, other=0.0)
                x = tl.broadcast_to(x_row[None, :], (BLOCK_M, TAIL_K))
            else:
                if BLOCK_M <= 4 and TAIL_K >= 256:
                    x = tl.zeros((BLOCK_M, TAIL_K), dtype=tl.bfloat16)
                    for r in tl.static_range(0, ROWS):
                        if TAIL_EXACT:
                            xr = tl.load(x_ptr + r * stride_xm + k_tail)
                        else:
                            xr = tl.load(
                                x_ptr + r * stride_xm + k_tail,
                                mask=k_tail < K,
                                other=0.0,
                            )
                        x = tl.where(offs_m[:, None] == r, xr[None, :], x)
                else:
                    x_ptrs = x_ptr + offs_m[:, None] * stride_xm + k_tail[None, :]
                    if TAIL_EXACT:
                        if FULL_M:
                            x = tl.load(x_ptrs)
                        else:
                            x = tl.load(x_ptrs, mask=offs_m[:, None] < M, other=0.0)
                    else:
                        x = tl.load(
                            x_ptrs,
                            mask=(offs_m[:, None] < M) & (k_tail[None, :] < K),
                            other=0.0,
                        )
            if TAIL_EXACT:
                w = tl.load(w_ptrs)
            else:
                w = tl.load(w_ptrs, mask=k_tail[None, :] < K, other=0.0)
            acc = tl.dot(x, tl.trans(w), acc)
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
    if HAS_N_TAIL:
        tail_owner = BULK_TILES % num_progs
        if pid == tail_owner:
            offs_n = BULK_TILES * BLOCK_N + tl.arange(0, BLOCK_N)
            n_mask = offs_n < N
            acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
            for k_start in range(0, k_full_end, BLOCK_K):
                offs_kc = k_start + offs_k
                w_ptrs = w_ptr + offs_n[:, None] * K + offs_kc[None, :]
                if M_IS_1:
                    x_row = tl.load(x_ptr + offs_kc)
                    x = tl.broadcast_to(x_row[None, :], (BLOCK_M, BLOCK_K))
                else:
                    if BLOCK_M <= 4 and BLOCK_K >= 1024:
                        x = tl.zeros((BLOCK_M, BLOCK_K), dtype=tl.bfloat16)
                        for r in tl.static_range(0, ROWS):
                            xr = tl.load(x_ptr + r * stride_xm + offs_kc)
                            x = tl.where(offs_m[:, None] == r, xr[None, :], x)
                    else:
                        x_ptrs = x_ptr + offs_m[:, None] * stride_xm + offs_kc[None, :]
                        if FULL_M:
                            x = tl.load(x_ptrs)
                        else:
                            x = tl.load(x_ptrs, mask=offs_m[:, None] < M, other=0.0)
                w = tl.load(w_ptrs, mask=n_mask[:, None], other=0.0)
                acc = tl.dot(x, tl.trans(w), acc)
            if TAIL_K > 0:
                k_tail = k_full_end + tl.arange(0, TAIL_K)
                w_ptrs = w_ptr + offs_n[:, None] * K + k_tail[None, :]
                if M_IS_1:
                    if TAIL_EXACT:
                        x_row = tl.load(x_ptr + k_tail)
                    else:
                        x_row = tl.load(x_ptr + k_tail, mask=k_tail < K, other=0.0)
                    x = tl.broadcast_to(x_row[None, :], (BLOCK_M, TAIL_K))
                else:
                    if BLOCK_M <= 4 and TAIL_K >= 256:
                        x = tl.zeros((BLOCK_M, TAIL_K), dtype=tl.bfloat16)
                        for r in tl.static_range(0, ROWS):
                            if TAIL_EXACT:
                                xr = tl.load(x_ptr + r * stride_xm + k_tail)
                            else:
                                xr = tl.load(
                                    x_ptr + r * stride_xm + k_tail,
                                    mask=k_tail < K,
                                    other=0.0,
                                )
                            x = tl.where(offs_m[:, None] == r, xr[None, :], x)
                    else:
                        x_ptrs = x_ptr + offs_m[:, None] * stride_xm + k_tail[None, :]
                        if TAIL_EXACT:
                            if FULL_M:
                                x = tl.load(x_ptrs)
                            else:
                                x = tl.load(x_ptrs, mask=offs_m[:, None] < M, other=0.0)
                        else:
                            x = tl.load(
                                x_ptrs,
                                mask=(offs_m[:, None] < M) & (k_tail[None, :] < K),
                                other=0.0,
                            )
                if TAIL_EXACT:
                    w = tl.load(w_ptrs, mask=n_mask[:, None], other=0.0)
                else:
                    w = tl.load(
                        w_ptrs,
                        mask=(k_tail[None, :] < K) & n_mask[None, :],
                        other=0.0,
                    )
                acc = tl.dot(x, tl.trans(w), acc)
            out_mask = (offs_m[:, None] < M) & n_mask[None, :]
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

    if HAS_SMALL:
        rem_base = BULK_TILES * BLOCK_N
        n_small = (N - rem_base) // SMALL_N
        offs_s = tl.arange(0, SMALL_N)
        for s_id in range(pid, n_small, num_progs):
            offs_ns = rem_base + s_id * SMALL_N + offs_s
            accs = tl.zeros((BLOCK_M, SMALL_N), dtype=tl.float32)
            for k_start in range(0, k_full_end, BLOCK_K):
                offs_kc = k_start + offs_k
                w_ptrs = w_ptr + offs_ns[:, None] * K + offs_kc[None, :]
                if M_IS_1:
                    x_row = tl.load(x_ptr + offs_kc)
                    x = tl.broadcast_to(x_row[None, :], (BLOCK_M, BLOCK_K))
                else:
                    if BLOCK_M <= 4 and BLOCK_K >= 1024:
                        x = tl.zeros((BLOCK_M, BLOCK_K), dtype=tl.bfloat16)
                        for r in tl.static_range(0, ROWS):
                            xr = tl.load(x_ptr + r * stride_xm + offs_kc)
                            x = tl.where(offs_m[:, None] == r, xr[None, :], x)
                    else:
                        x_ptrs = x_ptr + offs_m[:, None] * stride_xm + offs_kc[None, :]
                        if FULL_M:
                            x = tl.load(x_ptrs)
                        else:
                            x = tl.load(x_ptrs, mask=offs_m[:, None] < M, other=0.0)
                w = tl.load(w_ptrs)
                accs = tl.dot(x, tl.trans(w), accs)
            if TAIL_K > 0:
                k_tail = k_full_end + tl.arange(0, TAIL_K)
                w_ptrs = w_ptr + offs_ns[:, None] * K + k_tail[None, :]
                if M_IS_1:
                    if TAIL_EXACT:
                        x_row = tl.load(x_ptr + k_tail)
                    else:
                        x_row = tl.load(x_ptr + k_tail, mask=k_tail < K, other=0.0)
                    x = tl.broadcast_to(x_row[None, :], (BLOCK_M, TAIL_K))
                else:
                    if BLOCK_M <= 4 and TAIL_K >= 256:
                        x = tl.zeros((BLOCK_M, TAIL_K), dtype=tl.bfloat16)
                        for r in tl.static_range(0, ROWS):
                            if TAIL_EXACT:
                                xr = tl.load(x_ptr + r * stride_xm + k_tail)
                            else:
                                xr = tl.load(
                                    x_ptr + r * stride_xm + k_tail,
                                    mask=k_tail < K,
                                    other=0.0,
                                )
                            x = tl.where(offs_m[:, None] == r, xr[None, :], x)
                    else:
                        x_ptrs = x_ptr + offs_m[:, None] * stride_xm + k_tail[None, :]
                        if TAIL_EXACT:
                            if FULL_M:
                                x = tl.load(x_ptrs)
                            else:
                                x = tl.load(x_ptrs, mask=offs_m[:, None] < M, other=0.0)
                        else:
                            x = tl.load(
                                x_ptrs,
                                mask=(offs_m[:, None] < M) & (k_tail[None, :] < K),
                                other=0.0,
                            )
                if TAIL_EXACT:
                    w = tl.load(w_ptrs)
                else:
                    w = tl.load(w_ptrs, mask=k_tail[None, :] < K, other=0.0)
                accs = tl.dot(x, tl.trans(w), accs)
            out_mask = (offs_m[:, None] < M) & (offs_ns[None, :] < N)
            if HAS_RESIDUAL:
                accs += tl.load(
                    residual_ptr + offs_m[:, None] * N + offs_ns[None, :],
                    mask=out_mask,
                    other=0.0,
                ).to(tl.float32)
            tl.store(
                out_ptr + offs_m[:, None] * N + offs_ns[None, :],
                accs.to(tl.bfloat16),
                mask=out_mask,
            )


def _run(x, weight, residual):
    M, K = x.shape
    N = weight.shape[0]
    block_n, block_k, num_warps, num_stages, grid_cap, small_n = _CONFIGS.get(
        (N, K), (BLOCK_N, BLOCK_K, NUM_WARPS, NUM_STAGES, 48, 0)
    )
    rem_k = K % block_k
    tail_k = 0
    if rem_k:
        tail_k = max(16, 1 << (rem_k - 1).bit_length())
    grid_n = min(triton.cdiv(N, block_n), grid_cap)
    has_small = bool(small_n) and N % block_n != 0 and N % small_n == 0
    if has_small:
        bulk_tiles = (N // block_n // grid_n) * grid_n
        has_n_tail = False
    else:
        bulk_tiles = N // block_n
        has_n_tail = N % block_n != 0
    block_m = 8 if M == 1 else 1 << (M - 1).bit_length()
    out = torch.empty((M, N), dtype=torch.bfloat16, device=x.device)
    residual_arg = residual if residual is not None else out
    grid = (grid_n,)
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
            bulk_tiles,
            HAS_RESIDUAL=residual is not None,
            HAS_N_TAIL=has_n_tail,
            HAS_SMALL=has_small,
            M_IS_1=M == 1 and K > 128,
            ROWS=M,
            FULL_M=M > 1 and M == block_m,
            TAIL_K=tail_k,
            TAIL_EXACT=rem_k == tail_k,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            SMALL_N=small_n if has_small else 16,
            num_warps=num_warps,
            num_stages=num_stages,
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
