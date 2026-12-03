# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
"""Qwen4 hyperconnection operators for T-Head PPU."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from flaggems_vllm.ops.qwen4.hc_combine import _combine
from flaggems_vllm.ops.qwen4.hyperconnection import can_use_hc_combine_norm_triton
from flaggems_vllm.ops.qwen4.hyperconnection import (
    qwen4_hc_combine_norm as _generic_hc_combine_norm,
)


def qwen4_hc_inject_combine(
    injection_logits: torch.Tensor,
    block_output: torch.Tensor,
    residual: torch.Tensor,
    hc_count: int,
) -> torch.Tensor:
    return _combine(residual, block_output, injection_logits, hc_count, legacy=True)


@triton.jit
def _hc_combine_norm_single_tile_kernel(
    block_ptr,
    residual_ptr,
    injection_ptr,
    weight_ptr,
    output_ptr,
    normed_ptr,
    stride_injection_row,
    hidden_size: tl.constexpr,
    block_h: tl.constexpr,
    hc_count: tl.constexpr,
    weight_shared: tl.constexpr,
    eps: tl.constexpr,
):
    row = tl.program_id(0)
    branch = tl.program_id(1)
    cols = tl.arange(0, block_h)
    valid_cols = cols < hidden_size
    branch_cols = branch * hidden_size + cols
    offsets = row * (hc_count * hidden_size) + branch_cols

    residual = tl.load(residual_ptr + offsets, mask=valid_cols, other=0).to(tl.float32)
    block = tl.load(block_ptr + row * hidden_size + cols, mask=valid_cols, other=0).to(
        tl.float32
    )
    injection = tl.load(injection_ptr + row * stride_injection_row + branch)
    gate = 2.0 * tl.sigmoid(injection.to(tl.float32) / hc_count)

    combined = (residual + block * gate).to(output_ptr.dtype.element_ty)
    tl.store(output_ptr + offsets, combined, mask=valid_cols)

    rounded = combined.to(tl.float32)
    inv_rms = tl.rsqrt(tl.sum(rounded * rounded, axis=0) / hidden_size + eps)
    weight_offsets = cols if weight_shared else branch_cols
    weight = tl.load(weight_ptr + weight_offsets, mask=valid_cols, other=0).to(
        tl.float32
    )
    normalized = rounded * inv_rms
    tl.store(normed_ptr + offsets, normalized + normalized * weight, mask=valid_cols)


def _hc_combine_norm_warps(
    hidden_size: int, programs: int, dtype: torch.dtype
) -> int | None:
    # Wide tiles need more warps when the grid is small. Large grids benefit
    # from lighter CTAs or the shared tiled reduction.
    if hidden_size <= 1024:
        return 4 if 64 < programs <= 512 else 1
    if hidden_size <= 2048 and programs <= 2048:
        if programs <= 128:
            return 8
        return 4 if programs <= 256 else 2
    if hidden_size <= 8192 and programs <= 1024:
        if programs <= 64:
            return 16
        if programs <= 128:
            return 8
        if programs <= 512:
            return 4
        if hidden_size <= 3072 or (hidden_size == 4096 and dtype == torch.float16):
            return 2
        return 8
    return None


def qwen4_hc_combine_norm(
    residual: torch.Tensor,
    block_output: torch.Tensor,
    injection_logits: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    hc_count: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Choose a combine-norm reduction layout for the T-Head PPU."""
    rows, hidden_size = block_output.shape if block_output.ndim == 2 else (0, 0)
    block_h = triton.next_power_of_2(hidden_size)
    num_warps = (
        _hc_combine_norm_warps(hidden_size, rows * hc_count, residual.dtype)
        if rows and hidden_size and hc_count > 0
        else None
    )
    if (
        num_warps is None
        or residual.shape != (rows, hc_count * hidden_size)
        or injection_logits.shape != (rows, hc_count)
        or norm_weight.numel() not in (hidden_size, residual.shape[1])
        or not can_use_hc_combine_norm_triton(
            injection_logits, block_output, residual, norm_weight
        )
        or eps <= 0
    ):
        return _generic_hc_combine_norm(
            residual, block_output, injection_logits, norm_weight, eps, hc_count
        )

    output = torch.empty_like(residual)
    normalized = torch.empty_like(residual)
    _hc_combine_norm_single_tile_kernel[(rows, hc_count)](
        block_output,
        residual,
        injection_logits,
        norm_weight,
        output,
        normalized,
        injection_logits.stride(0),
        hidden_size=hidden_size,
        block_h=block_h,
        hc_count=hc_count,
        weight_shared=norm_weight.numel() == hidden_size,
        eps=eps,
        num_warps=num_warps,
    )
    return output, normalized
