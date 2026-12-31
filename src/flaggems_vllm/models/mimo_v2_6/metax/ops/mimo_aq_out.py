# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import logging

import torch
import triton
import triton.language as tl

from .._checks import _check

logger = logging.getLogger(__name__)


@triton.jit
def aq(X, Q, S, R: tl.constexpr):
    # Native identity arange, no dropped routes. Keep original BF16 write rounding.
    row = tl.program_id(0)
    i = tl.arange(0, 256)
    a = tl.load(X + row * 512 + i).to(tl.float32)
    b = tl.load(X + row * 512 + i + 256).to(tl.float32)
    z = (a / (1.0 + tl.exp(-a)) * b).to(tl.bfloat16).to(tl.float32)
    mx = tl.max(tl.abs(z))
    scale = tl.where(mx > 0, mx / 127.0, 1.0)
    v = tl.maximum(-127.0, tl.minimum(127.0, z / scale))
    lo = tl.floor(v)
    frac = v - lo
    up = (frac > 0.5) | ((frac == 0.5) & (lo.to(tl.int32) % 2 != 0))
    tl.store(Q + row * 256 + i, (lo + up.to(tl.float32)).to(tl.int8))
    tl.store(S + row, scale)


def mimo_aq_out(gate_up, quant, scale):
    """Write per-token INT8 and FP32 scale for all physical rows in order."""
    logger.debug("GEMS_METAX MIMO_AQ_OUT")

    rows = gate_up.shape[0]
    if rows % 8 or not 65536 <= rows <= 131072:
        raise ValueError("Unsupported route count")
    _check(
        [
            (gate_up, torch.bfloat16, (rows, 512), None),
            (quant, torch.int8, (rows, 256), None),
            (scale, torch.float32, (rows, 1), None),
        ]
    )
    return aq[(rows,)](gate_up, quant, scale, rows, num_warps=1)
