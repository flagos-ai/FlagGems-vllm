# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import logging

import torch
import triton
import triton.language as tl

from .._checks import _check

logger = logging.getLogger(__name__)


@triton.jit
def vt32(V, E, BT, Y, STEP: tl.constexpr):
    j = tl.program_id(0)
    sid = tl.program_id(1)
    end = tl.load(E + sid)
    if j * 32 >= end:
        return
    page = tl.load(BT + sid * STEP + j // 2)
    tok = tl.arange(0, 32)
    col = tl.arange(0, 128)
    pos = page * 20480 + ((j % 2) * 32 + tok[:, None]) * 320 + col[None, :]
    vv = tl.load(V + pos, mask=(j * 32 + tok[:, None]) < end, other=0.0)
    tl.store(Y + (sid * 2080 + j) * 4096 + tok[:, None] + col[None, :] * 32, vv)


def mimo_pack_v_out(value, ends, table, out):
    """Pack active 32-row tiles only. Unused tiles are undefined.

    The caller guarantees 1..66560 valid rows and in-range physical pages.
    Final partial tile lanes are zero. out is [batch,2080,128,32].
    """
    logger.debug("GEMS_METAX MIMO_PACK_V_OUT")

    n, pages = ends.numel(), value.shape[0]
    if not 1 <= n <= 64 or not 0 < pages * 20480 < 2**31:
        raise ValueError("Invalid KV size")
    if table.ndim != 2 or table.shape[1] < 1040 or table.stride(0) < table.shape[1]:
        raise ValueError("Invalid KV page table")
    step = table.stride(0)
    if n * step >= 2**31:
        raise ValueError("Index overflow")
    _check(
        [
            (value, torch.bfloat16, (pages, 64, 1, 128), (20480, 320, 320, 1)),
            (ends, torch.int32, (n,), None),
            (table, torch.int32, (n, table.shape[1]), (step, 1)),
            (out, torch.bfloat16, (n, 2080, 128, 32), None),
        ]
    )
    return vt32[(2080, n)](value, ends, table, out, step, num_warps=4)
