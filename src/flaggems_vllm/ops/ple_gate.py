# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

import logging
import math

import torch
import triton

from flaggems_vllm import runtime
from flaggems_vllm.ops.qwen4.ple_fusion import (
    _ple_gate_norm_kernel,
    can_use_ple_gate_norm_triton,
)

logger = logging.getLogger(__name__)


def ple_gate(
    key: torch.Tensor,
    query: torch.Tensor,
    value: torch.Tensor,
    key_weight: torch.Tensor,
    query_weight: torch.Tensor,
    conv_weight: torch.Tensor,
    hc_count: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply the Per-Layer Embedding gate and return both output tensors."""

    logger.debug("GEMS PLE_GATE")
    if not can_use_ple_gate_norm_triton(
        key,
        query,
        value,
        key_weight,
        query_weight,
        conv_weight,
        hc_count,
    ):
        raise NotImplementedError("PLE gate/norm received unsupported tensors")
    if eps <= 0:
        raise ValueError("PLE gate/norm epsilon must be positive")
    gated = torch.empty_like(key)
    normalized = torch.empty_like(key)
    if not key.numel():
        return gated, normalized

    if key.shape[1:] == (4, 2560) and key.dtype in (torch.bfloat16, torch.float16):
        vendor = runtime.device.vendor_name
        if vendor == "ascend" and key.device.type == "npu" and key.shape[0] >= 128:
            from flaggems_vllm.runtime.backend._ascend.ops.ple_gate import (
                launch_ple_gate,
            )
        elif vendor == "metax" and key.device.type == runtime.device.name:
            from flaggems_vllm.runtime.backend._metax.ops.ple_gate import (
                launch_ple_gate,
            )
        elif vendor == "hygon" and key.device.type == runtime.device.name:
            from flaggems_vllm.runtime.backend._hygon.ops.ple_gate import (
                launch_ple_gate,
            )
        elif vendor == "mthreads" and key.device.type == runtime.device.name:
            from flaggems_vllm.runtime.backend._mthreads.ops.ple_gate import (
                launch_ple_gate,
            )
        elif vendor == "thead" and key.device.type == runtime.device.name:
            from flaggems_vllm.runtime.backend._thead.ops.ple_gate import (
                launch_ple_gate,
            )
        else:
            launch_ple_gate = None
        if launch_ple_gate is not None:
            launch_ple_gate(
                key,
                query,
                value,
                key_weight,
                query_weight,
                conv_weight,
                gated,
                normalized,
                eps,
            )
            return gated, normalized

    hidden_size = key.shape[-1]
    block_h = triton.next_power_of_2(hidden_size)
    rows = key.shape[0] * hc_count
    _ple_gate_norm_kernel[(rows,)](
        key,
        query,
        value,
        key_weight,
        query_weight,
        conv_weight,
        gated,
        normalized,
        hidden_size=hidden_size,
        hc_count=hc_count,
        eps=eps,
        inv_sqrt_hidden=1.0 / math.sqrt(hidden_size),
        block_h=block_h,
        num_warps=8 if block_h > 2048 else 4,
    )
    return gated, normalized
