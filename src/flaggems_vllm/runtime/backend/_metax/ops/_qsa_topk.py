# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Private exact selection for the existing wide-table MetaX QSA entry."""

import logging
from functools import lru_cache

import torch
import triton

from flaggems_vllm.utils.triton_version_utils import has_triton_tle_attrs

logger = logging.getLogger(__name__)


@lru_cache(maxsize=None)
def _shared_memory_limit(device_index):
    return triton.runtime.driver.active.utils.get_device_properties(device_index)[
        "max_shared_mem"
    ]


def _supports(logits, lengths, output, k):
    if k != 512 or not has_triton_tle_attrs(("gpu.alloc", "gpu.copy", "gpu.local_ptr")):
        return False
    if not all(isinstance(t, torch.Tensor) for t in (logits, lengths, output)):
        return False
    if (
        logits.device.type != "cuda"
        or lengths.device != logits.device
        or output.device != logits.device
    ):
        return False
    if torch.cuda.current_device() != logits.device.index:
        return False
    if (
        logits.dtype != torch.float32
        or lengths.dtype != torch.int32
        or output.dtype != torch.int32
    ):
        return False
    if (
        logits.ndim != 2
        or lengths.shape != (logits.shape[0],)
        or output.shape != (logits.shape[0], k)
    ):
        return False
    if not 32768 < logits.shape[1] <= (1 << 20) + 4096:
        return False
    if (
        logits.stride(1) != 1
        or not lengths.is_contiguous()
        or not output.is_contiguous()
    ):
        return False
    if output.numel() and any(
        t.numel()
        and t.untyped_storage().data_ptr() == output.untyped_storage().data_ptr()
        for t in (logits, lengths)
    ):
        return False
    return _shared_memory_limit(logits.device.index) >= 65536


def _select(logits, lengths, output, k):
    """Execute only after capability selection; do not retry execution errors."""
    if not _supports(logits, lengths, output, k):
        raise ValueError("unsupported QSA exact selection contract")
    logger.debug("GEMS_METAX QSA_TOPK_EXACT_WIDE")
    from ._qsa_topk_tle import wide_ragged_topk

    return wide_ragged_topk(logits, lengths, output, k)
