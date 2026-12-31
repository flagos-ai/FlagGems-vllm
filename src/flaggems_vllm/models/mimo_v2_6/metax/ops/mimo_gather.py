# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
import logging

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)


@triton.jit
def _gather_physical_pages(storage, mapping, out, pitch, N: tl.constexpr):
    row = tl.program_id(0)
    src = tl.load(mapping + row)
    for offset in tl.range(0, pitch, N):
        k = offset + tl.arange(0, N)
        x = tl.load(storage + src * pitch + k, k < pitch, other=0)
        tl.store(out + row * pitch + k, x, mask=k < pitch)


def mimo_gather(storage, slots, out):
    """Gather live rows into caller-owned contiguous output."""
    logger.debug("GEMS_METAX MIMO_GATHER")
    if (
        storage.ndim != 2
        or not storage.is_cuda
        or out.ndim != 2
        or out.shape[1] != storage.shape[1]
        or out.dtype != storage.dtype
        or slots.ndim != 1
        or slots.dtype != torch.int32
        or not 1 <= slots.numel() <= min(64, out.shape[0], storage.shape[0])
        or any(
            t.device != storage.device or not t.is_contiguous()
            for t in (storage, slots, out)
        )
    ):
        raise ValueError("invalid gather layout")
    _gather_physical_pages[(slots.numel(),)](
        storage, slots, out, storage.shape[1], N=256
    )
