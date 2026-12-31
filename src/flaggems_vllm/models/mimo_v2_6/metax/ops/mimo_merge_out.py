# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import logging

import torch
import triton
import triton.language as tl

from .._checks import _check

logger = logging.getLogger(__name__)


@triton.jit
def _merge_identity_8(D, W, Y, BLOCK: tl.constexpr):
    # Adjacent CTAs touch adjacent strips of the same token.
    pid = tl.program_id(0)
    token = pid // (4096 // BLOCK)
    c = pid % (4096 // BLOCK) * BLOCK + tl.arange(0, BLOCK)
    acc = tl.full((BLOCK,), 0.0, tl.float32)
    for i in tl.static_range(8):
        row = token * 8 + i
        v = tl.load(D + row * 4096 + c)
        weight = tl.load(W + row)
        acc += (v.to(tl.float32) * weight).to(tl.bfloat16).to(tl.float32)
    tl.store(Y + token * 4096 + c, acc)


def mimo_merge_out(down, weights, out):
    """Eight dense physical routes per row, in identity order, no overflow bank."""
    logger.debug("GEMS_METAX MIMO_MERGE_OUT")

    n = out.shape[0]
    if not 8192 <= n <= 16384:
        raise ValueError("Unsupported prefill length")
    _check(
        [
            (down, torch.bfloat16, (n * 8, 4096), None),
            (weights, torch.float32, (n, 8), None),
            (out, torch.bfloat16, (n, 4096), None),
        ]
    )
    return _merge_identity_8[(n * 4,)](
        down, weights, out, 1024, num_warps=4, num_stages=1
    )
