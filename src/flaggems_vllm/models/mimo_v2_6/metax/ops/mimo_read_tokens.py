# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
import logging

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)


@triton.jit
def _read_prompt_chunk(tokens, pitch, slots, starts, computed, dst, N: tl.constexpr):
    i = tl.program_id(0)
    begin = tl.load(starts + i)
    end = tl.load(starts + i + 1)
    base = tl.load(computed + i)
    src = tl.load(slots + i)
    for offset in tl.range(0, end - begin, N):
        k = offset + tl.arange(0, N)
        take = k < end - begin
        val = tl.load(tokens + src * pitch + base + k, take, other=0)
        tl.store(dst + begin + k, val, mask=take)


def mimo_read_tokens(tokens, slots, starts, computed, dst):
    """Read validated prompt spans from resident token rows."""
    logger.debug("GEMS_METAX MIMO_READ_TOKENS")
    n = slots.numel()
    if (
        tokens.ndim != 2
        or not tokens.is_cuda
        or not 1 <= n <= min(64, tokens.shape[0])
        or starts.numel() != n + 1
        or computed.numel() != n
        or any(t.ndim != 1 for t in (slots, starts, computed, dst))
        or any(
            t.device != tokens.device or not t.is_contiguous() or t.dtype != torch.int32
            for t in (tokens, slots, starts, computed, dst)
        )
    ):
        raise ValueError("invalid token layout")
    _read_prompt_chunk[(slots.numel(),)](
        tokens, tokens.shape[1], slots, starts, computed, dst, N=256
    )
