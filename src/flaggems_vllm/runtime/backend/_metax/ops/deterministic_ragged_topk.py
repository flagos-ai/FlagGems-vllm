# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Exact MetaX ragged TopK with optional FlagTree TLE acceleration."""

import logging

import torch

from flaggems_vllm.ops.deterministic_ragged_topk import (
    deterministic_ragged_topk as _portable_select,
)
from flaggems_vllm.ops.deterministic_ragged_topk import (
    supports_deterministic_ragged_topk as _supports,
)
from flaggems_vllm.utils.triton_version_utils import has_triton_tle_attrs

logger = logging.getLogger(__name__)


def deterministic_ragged_topk(
    logits: torch.Tensor,
    lengths: torch.Tensor,
    output: torch.Tensor,
    k: int,
) -> None:
    """Select a supported implementation before launch; execution errors propagate."""
    logger.debug("GEMS_METAX DETERMINISTIC_RAGGED_TOPK TLE_OR_PORTABLE")
    if not _supports(logits, lengths, output, k):
        raise ValueError("unsupported deterministic ragged top-k contract")
    if not has_triton_tle_attrs(("gpu.alloc", "gpu.copy", "gpu.local_ptr")):
        return _portable_select(logits, lengths, output, k)
    from ._deterministic_ragged_topk_tle import radix_ragged_topk as _tle_select
    from ._deterministic_ragged_topk_tle import wide_ragged_topk

    if logits.shape[1] > 32768:
        return wide_ragged_topk(logits, lengths, output, k)
    return _tle_select(logits, lengths, output, k)
