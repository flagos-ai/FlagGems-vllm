# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
import logging

import torch

logger = logging.getLogger(__name__)


def mimo_align_routes(ids, block_size, experts, *, ignore_invalid_experts=False):
    """Align global top-8 expert routes via the existing no-TLE implementation."""
    logger.debug("GEMS_METAX MIMO_ALIGN_ROUTES")
    from flaggems_vllm import moe_align_block_size_no_tle as candidate

    if not ids.is_cuda:
        raise ValueError("MetaX device required")
    if type(block_size) is not int or block_size <= 0:
        raise ValueError("invalid MoE block size")
    if type(experts) is not int or experts <= 0:
        raise ValueError("invalid MoE expert count")
    if ids.dtype not in (torch.int32, torch.int64) or ids.ndim != 2:
        raise TypeError("expected 2D int32/int64 route indices")
    if (
        experts != 256
        or ids.shape[1] != 8
        or not 1 <= ids.shape[0] <= 16384
        or not ids.is_contiguous()
        or block_size not in (16, 32, 64, 128)
        or ignore_invalid_experts is not True
    ):
        raise ValueError("unsupported C550 route alignment")
    # Same-device precondition for expert-indexed atomic updates. No host readback.
    # The caller has no local expert map and must pass global router indices.
    torch._assert_async(
        ((ids >= 0) & (ids < experts)).all(), "invalid MiMo expert index"
    )
    # The no-TLE implementation resets local counts each call. Do not share its
    # mutable workspace across streams or graph captures. No retry on failure.
    return candidate(ids, block_size, experts, expert_map=None, pad_sorted_ids=False)
