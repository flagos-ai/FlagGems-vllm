# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
import logging

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)


@triton.jit
def _publish_intervals(buffer, pitch, updates, data, N: tl.constexpr):
    j = tl.program_id(0)
    slot = tl.load(updates + 4 * j)
    begin = tl.load(updates + 4 * j + 1)
    base = tl.load(updates + 4 * j + 2)
    n = tl.load(updates + 4 * j + 3)
    for offset in tl.range(0, n, N):
        k = offset + tl.arange(0, N)
        val = tl.load(data + base + k, k < n, other=0)
        tl.store(buffer + slot * pitch + begin + k, val, mask=k < n)


def mimo_publish(storage, edits, data):
    """Publish host-validated, disjoint intervals into persistent worker storage."""
    logger.debug("GEMS_METAX MIMO_PUBLISH")
    """FL validates host edit contents before staging on its owner stream."""
    if (
        storage.ndim != 2
        or storage.dtype not in (torch.int32, torch.int64, torch.float32)
        or edits.ndim != 2
        or edits.shape[1] != 4
        or edits.dtype != torch.int32
        or data.ndim != 1
        or data.dtype != storage.dtype
        or not storage.is_cuda
        or not 1 <= storage.shape[0] <= 64
        or not 1 <= storage.shape[1] <= 66560
        or edits.shape[0] > storage.shape[0]
        or data.numel() > storage.numel()
        or bool(data.numel()) != bool(edits.numel())
        or any(
            t.device != storage.device or not t.is_contiguous()
            for t in (edits, data, storage)
        )
    ):
        raise ValueError("invalid persistent write layout")
    if edits.numel():
        _publish_intervals[(edits.shape[0],)](
            storage, storage.shape[1], edits, data, N=256
        )
