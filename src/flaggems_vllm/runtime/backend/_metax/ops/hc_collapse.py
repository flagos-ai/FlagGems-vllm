# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""MetaX Triton implementation of BF16 weighted HC Collapse."""

from __future__ import annotations

import logging

import torch
import triton
import triton.language as tl

from flaggems_vllm.ops.hc_collapse import validate_inputs
from flaggems_vllm.runtime import torch_device_fn

logger = logging.getLogger(__name__)


@triton.jit
def _hc4_wide_kernel(
    X, P, Y, H: tl.constexpr, BLOCK: tl.constexpr, SINGLE: tl.constexpr
):
    row = tl.program_id(1)
    col = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = X + row * (4 * H) + col
    p = P + row * 4
    # Round each product before summing, as in the model.
    # On MACA, disabling FP fusion alone can still contract a multiply-add.
    a = tl.fma(tl.load(x).to(tl.float32), tl.load(p), 0.0)
    b = tl.fma(tl.load(x + H).to(tl.float32), tl.load(p + 1), 0.0)
    c = tl.fma(tl.load(x + 2 * H).to(tl.float32), tl.load(p + 2), 0.0)
    d = tl.fma(tl.load(x + 3 * H).to(tl.float32), tl.load(p + 3), 0.0)
    # On C588, the source reduction pairs even and odd channels for a single row.
    if SINGLE:
        acc = (a + c) + (b + d)
    else:
        acc = a + b + c + d
    tl.store(Y + row * H + col, acc.to(tl.bfloat16))


@triton.jit
def _hc4_wave64_kernel(
    X,
    P,
    Y,
    N: tl.constexpr,
    H: tl.constexpr,
    ST: tl.constexpr,
    SC: tl.constexpr,
    SH: tl.constexpr,
    PT: tl.constexpr,
    PC: tl.constexpr,
    BLOCK: tl.constexpr,
    WIDE_INPUT_OFFSETS: tl.constexpr,
):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = idx < N
    # Zero the final block's inactive indices before computing input addresses.
    input_idx = tl.where(valid, idx, 0)
    token = input_idx // H
    hidden = input_idx % H
    if WIDE_INPUT_OFFSETS:
        token = token.to(tl.int64)
        hidden = hidden.to(tl.int64)
    x_base = X + token * ST + hidden * SH
    p_base = P + token * PT

    # Each output lane owns its four channel products and FP32 accumulation.
    acc = tl.full((BLOCK,), 0.0, tl.float32)
    for channel in tl.static_range(4):
        weight = tl.load(p_base + channel * PC, valid, 0.0).to(tl.float32)
        value = tl.load(x_base + channel * SC, valid, 0.0).to(tl.float32)
        acc += value * weight
    tl.store(Y + idx, acc.to(Y.dtype.element_ty), valid)


@triton.jit
def _hc_collapse_metax_kernel(
    X,
    P,
    Y,
    T: tl.constexpr,
    HC: tl.constexpr,
    H: tl.constexpr,
    ST: tl.constexpr,
    SC: tl.constexpr,
    SH: tl.constexpr,
    PT: tl.constexpr,
    PC: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_C: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Compute [BLOCK_T, BLOCK_H] outputs using FP32 partial reductions."""
    pid_t = tl.program_id(0)
    pid_h = tl.program_id(1)

    t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
    c = tl.arange(0, BLOCK_C)
    h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)

    acc = tl.full((BLOCK_T, BLOCK_H), 0.0, tl.float32)

    # Keep HC grouping: reduce each channel group, then accumulate its FP32
    # partial result across groups.
    for cb in range(tl.cdiv(HC, BLOCK_C)):
        cc = cb * BLOCK_C + c
        weight = tl.load(
            P + t[:, None] * PT + cc[None, :] * PC,
            mask=(t[:, None] < T) & (cc[None, :] < HC),
            other=0.0,
        ).to(tl.float32)
        x = tl.load(
            X + t[:, None, None] * ST + cc[None, :, None] * SC + h[None, None, :] * SH,
            mask=(t[:, None, None] < T)
            & (cc[None, :, None] < HC)
            & (h[None, None, :] < H),
            other=0.0,
        ).to(tl.float32)
        partial = tl.sum(x * weight[:, :, None], axis=1)
        acc += partial

    tl.store(
        Y + t[:, None] * H + h[None, :],
        acc.to(Y.dtype.element_ty),
        mask=(t[:, None] < T) & (h[None, :] < H),
    )


def _launch_config(t: int, hc: int, h: int) -> tuple[int, int, int]:
    """Conservative first-pass C550 launch policy; tune with the supplied bench."""
    block_h = min(1024, triton.next_power_of_2(h))
    block_c = min(4, triton.next_power_of_2(hc))

    # The previous C550 implementation groups four tokens for narrow rows.
    block_t = 4 if t >= 4096 and h <= 128 else 1
    return block_t, block_c, block_h


def _use_wide_hc4(x, pre_mix):
    t, hc, h = x.shape
    return (
        hc == 4
        and 2048 <= h <= 8192
        and h % 512 == 0
        and 0 < t <= 65535
        and x.numel() < 2**31
        and x.is_contiguous()
        and pre_mix.is_contiguous()
    )


def _use_wave64(shape):
    t, hc, h = shape
    return hc == 4 and t >= 4096 and 0 < h <= 128 and t * h < 2**31


def hc_collapse(x: torch.Tensor, pre_mix: torch.Tensor) -> torch.Tensor:
    """MetaX override for flaggems_vllm.hc_collapse."""
    logger.debug("GEMS_METAX HC_COLLAPSE")
    return _launch(x, pre_mix, wave64=True)


def _launch(x, pre_mix, *, block_t_override=None, wave64=False):
    validate_inputs(x, pre_mix)
    if x.device.type != "cuda":
        raise NotImplementedError("MetaX hc_collapse requires a MACA cuda device")

    t, hc, h = x.shape
    if hc == 0:
        return x.new_zeros((t, h))
    if t == 0 or h == 0:
        return x.new_empty((t, h))

    if t * h >= 2**31:
        raise NotImplementedError("hc_collapse output exceeds int32 indexing")
    out = x.new_empty((t, h))
    if wave64 and _use_wide_hc4(x, pre_mix):
        # One wave owns a full hidden tile and shares four scalar weights.
        with torch_device_fn.device(x.device):
            _hc4_wide_kernel[(h // 512, t)](
                x,
                pre_mix,
                out,
                h,
                512,
                t == 1,
                num_warps=1,
                num_stages=1,
                enable_fp_fusion=False,
            )
        return out

    max_x_offset = sum((size - 1) * stride for size, stride in zip(x.shape, x.stride()))
    max_p_offset = sum(
        (size - 1) * stride for size, stride in zip(pre_mix.shape, pre_mix.stride())
    )
    if wave64 and _use_wave64(x.shape):
        block = 256
        with torch_device_fn.device(x.device):
            _hc4_wave64_kernel[(triton.cdiv(t * h, block),)](
                x,
                pre_mix,
                out,
                t * h,
                h,
                *x.stride(),
                *pre_mix.stride(),
                block,
                max(max_x_offset, max_p_offset) >= 2**31,
                num_warps=4,
                num_stages=1,
                enable_fp_fusion=False,
            )
        return out

    if max(max_x_offset, max_p_offset) >= 2**31:
        raise NotImplementedError("general HC path requires int32 input offsets")
    block_t, block_c, block_h = _launch_config(t, hc, h)
    if block_t_override is not None:
        block_t = block_t_override
    grid = (triton.cdiv(t, block_t), triton.cdiv(h, block_h))

    with torch_device_fn.device(x.device):
        _hc_collapse_metax_kernel[grid](
            x,
            pre_mix,
            out,
            t,
            hc,
            h,
            *x.stride(),
            *pre_mix.stride(),
            block_t,
            block_c,
            block_h,
            num_warps=4,
            num_stages=1,
            enable_fp_fusion=False,
        )
    return out


__all__ = ["hc_collapse"]
