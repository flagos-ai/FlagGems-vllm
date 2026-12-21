# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
import logging
import os
from pathlib import Path

import torch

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
        except ImportError:
            logger.debug("Optional dsv4_topk backend unavailable", exc_info=True)
    if launch is None:
        from flaggems_vllm.ops._dsv4_topk_triton import launch_generic

        launch = launch_generic
    weights = logits.new_empty((rows, 6), dtype=torch.float32)
    ids = torch.empty((rows, 6), device=logits.device, dtype=torch.int32)
    if rows:
        launch(logits, bias, weights, ids, scale)
    return weights, ids
