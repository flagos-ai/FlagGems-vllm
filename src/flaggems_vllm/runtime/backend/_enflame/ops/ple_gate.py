# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

import logging

import torch

from flaggems_vllm.runtime.backend._enflame.ops.qwen4.ple_fusion import ple_gate_norm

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

    logger.debug("GEMS_ENFLAME PLE_GATE")
    return ple_gate_norm(
        key,
        query,
        value,
        key_weight,
        query_weight,
        conv_weight,
        hc_count,
        eps,
    )
