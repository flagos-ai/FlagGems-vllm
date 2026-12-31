# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
import logging

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)


@triton.jit
def _mimo_restore_sample_and_logits(
    input_ids,
    old_rows,
    previous,
    bounds,
    indices,
    step,
    accepted,
    rejected,
    HAS_ROWS: tl.constexpr,
    HAS_COUNTS: tl.constexpr,
):
    i = tl.program_id(0)
    last = tl.load(indices + i)
    if HAS_ROWS:
        row = tl.load(old_rows + i)
        if row >= 0:
            token = tl.load(previous + row * step)
            if not HAS_COUNTS:
                tl.store(input_ids + last, token)
            else:
                # No draft tokens. Consume the prior sampler decision on device.
                used = (tl.load(accepted + row) == 1) & (tl.load(rejected + row) == 0)
                tl.store(input_ids + last, token, mask=used)


def mimo_restore_sample_and_logits(
    ids, mapping, previous, bounds, indices, accepted=None, rejected=None
):
    """Restore sampled IDs using worker-provided previous rows and token offsets."""
    logger.debug("GEMS_METAX MIMO_RESTORE_SAMPLE_AND_LOGITS")
    if previous is None or mapping is None:
        if (
            previous is not None
            or mapping is not None
            or accepted is not None
            or rejected is not None
        ):
            raise ValueError("partial initial state")
        n = indices.numel()
        if (
            not 0 < n <= 64
            or bounds.numel() != n + 1
            or not ids.is_cuda
            or any(
                v.dtype != torch.int32
                or v.device != ids.device
                or v.ndim != 1
                or not v.is_contiguous()
                for v in (ids, bounds, indices)
            )
        ):
            raise ValueError("invalid initial state")
        # last_offsets already returned the live logit indices; no prior tokens.
        return
    n = mapping.numel()
    if (
        not ids.is_cuda
        or not 0 < n <= 64
        or previous.ndim != 2
        or previous.shape[1] != 1
        or previous.dtype not in (torch.int32, torch.int64)
        or previous.stride(0) <= 0
        or ids.dtype != torch.int32
        or mapping.dtype != torch.int64
        or bounds.dtype != torch.int32
        or indices.dtype != torch.int32
        or bounds.numel() != n + 1
        or indices.numel() != n
        or any(
            t.ndim != 1 or not t.is_contiguous()
            for t in (ids, mapping, bounds, indices)
        )
        or any(t.device != ids.device for t in (mapping, previous, bounds, indices))
    ):
        raise ValueError("unexpected asynchronous input layout")
    if (accepted is None) != (rejected is None):
        raise ValueError("incomplete sampler state")
    if accepted is not None and any(
        x.shape != (previous.shape[0],)
        or x.dtype != torch.int32
        or x.device != ids.device
        or not x.is_contiguous()
        for x in (accepted, rejected)
    ):
        raise ValueError("invalid counts layout")
    _mimo_restore_sample_and_logits[(n,)](
        ids,
        mapping,
        previous,
        bounds,
        indices,
        previous.stride(0),
        accepted,
        rejected,
        True,
        accepted is not None,
        num_warps=1,
    )
