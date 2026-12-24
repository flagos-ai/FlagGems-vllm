# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
import logging
import os
from pathlib import Path

import torch
import triton
import triton.language as tl

from flaggems_vllm import runtime

logger = logging.getLogger(__name__)


def dsv4_topk(logits, bias, scale=1.0):
    """Return FP32 weights and int32 IDs for dynamic DeepSeek-V4 Top-6 routing."""
    logger.debug("GEMS DSV4_TOPK")
    if logits.ndim != 2 or logits.shape[1] < 6 or bias.shape != logits.shape[1:]:
        raise ValueError("Expected [T, E] logits and [E] bias with E >= 6")
    if logits.device != bias.device:
        raise ValueError("Logits and bias must be on the same device")
    scale = float(scale)
    rows, experts = logits.shape
    launch = None
    if (
        rows > 0
        and experts in (256, 384)
        and logits.dtype == bias.dtype == torch.float32
        and logits.device.type == runtime.device.name
        and logits.is_contiguous()
        and bias.is_contiguous()
        and logits.data_ptr() % 16 == bias.data_ptr() % 16 == 0
    ):
        vendor = runtime.device.vendor_name
        try:
            if vendor == "metax":
                from flaggems_vllm.runtime.backend._metax.ops.dsv4_topk import (
                    launch_dsv4_topk,
                )

                launch = launch_dsv4_topk
            elif vendor == "hygon":
                from flaggems_vllm.runtime.backend._hygon.ops.dsv4_topk import (
                    launch_dsv4_topk,
                )

                launch = launch_dsv4_topk
            elif vendor == "mthreads":
                from flaggems_vllm.runtime.backend._mthreads.ops.dsv4_topk import (
                    launch_dsv4_topk,
                )

                launch = launch_dsv4_topk
            elif vendor == "thead":
                from flaggems_vllm.runtime.backend._thead.ops.dsv4_topk import (
                    launch_dsv4_topk,
                )

                launch = launch_dsv4_topk
            elif vendor == "ascend":
                bitcode = os.environ.get("FLAGGEMS_DSV4_TOPK_ASCEND_BITCODE")
                if bitcode and Path(bitcode).is_file():
                    from flaggems_vllm.runtime.backend._ascend.ops.dsv4_topk import (
                        launch_dsv4_topk,
                    )

                    launch = launch_dsv4_topk
                else:
                    from flaggems_vllm.runtime.backend._ascend.ops.dsv4_topk_builtin import (
                        launch_dsv4_topk,
                    )

                    launch = launch_dsv4_topk
        except ImportError:
            logger.debug("Optional dsv4_topk backend unavailable", exc_info=True)
    if launch is None:
        launch = _launch_generic
    weights = logits.new_empty((rows, 6), dtype=torch.float32)
    ids = torch.empty((rows, 6), device=logits.device, dtype=torch.int32)
    if rows:
        launch(logits, bias, weights, ids, scale)
    return weights, ids


@triton.jit
def _pick(score_a, id_a, raw_a, score_b, id_b, raw_b):
    take_a = (score_a > score_b) | ((score_a == score_b) & (id_a < id_b))
    return (
        tl.where(take_a, score_a, score_b),
        tl.where(take_a, id_a, id_b),
        tl.where(take_a, raw_a, raw_b),
    )


@triton.jit
def _topk(
    logits,
    bias,
    weights,
    ids,
    scale,
    experts: tl.constexpr,
    row_stride: tl.constexpr,
    expert_stride: tl.constexpr,
    bias_stride: tl.constexpr,
    block: tl.constexpr,
    separate_reductions: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.arange(0, block)
    valid = col < experts
    x = tl.load(logits + row * row_stride + col * expert_stride, valid, 0).to(
        tl.float32
    )
    correction = tl.load(bias + col * bias_stride, valid, 0).to(tl.float32)
    exp_x = tl.exp(tl.minimum(x, 20.0))
    # Preserve small positive values when 1 + exp(x) rounds to 1.
    softplus = tl.where(exp_x < 1e-4, exp_x * (1.0 - 0.5 * exp_x), tl.log(1.0 + exp_x))
    raw = tl.sqrt(tl.where((x > 20.0) | (x != x), x, softplus))
    score = raw + correction
    score = tl.where(score != score, float("inf"), score)
    score = tl.where(valid, score, -float("inf"))
    expert = tl.where(valid, col, 2147483647)

    total = 0.0
    selected = ()
    for slot in tl.static_range(6):
        if separate_reductions:
            best = tl.max(score, axis=0)
            winner = tl.min(tl.where(score == best, expert, 2147483647), axis=0)
            weight = tl.sum(tl.where(col == winner, raw, 0.0), axis=0)
        else:
            _, winner, weight = tl.reduce((score, expert, raw), 0, _pick)
        tl.store(ids + row * 6 + slot, winner)
        selected += (weight,)
        total += weight
        score = tl.where(col == winner, -float("inf"), score)
        expert = tl.where(col == winner, 2147483647, expert)

    factor = scale / tl.where(total > 0, total, 1.0)
    for slot in tl.static_range(6):
        tl.store(weights + row * 6 + slot, selected[slot] * factor)


def _launch_generic(logits, bias, weights, ids, scale):
    rows, experts = logits.shape
    # CANN limits coreDim to 65535. Use aligned chunks so every launch
    # keeps the same pointer alignment and writes its own output rows.
    if logits.device.type == "npu" and rows > 65535:
        for start in range(0, rows, 32768):
            part = slice(start, start + 32768)
            _launch_generic(logits[part], bias, weights[part], ids[part], scale)
        return
    _topk[(rows,)](
        logits,
        bias,
        weights,
        ids,
        scale,
        experts,
        logits.stride(0),
        logits.stride(1),
        bias.stride(0),
        triton.next_power_of_2(experts),
        logits.device.type == "npu",
    )
