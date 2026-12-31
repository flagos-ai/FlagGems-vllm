# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors

import logging

import torch

from flaggems_vllm import runtime

logger = logging.getLogger(__name__)


def paged_kv_block_gather_packed(
    cache: torch.Tensor,
    block_table: torch.Tensor,
    cu_seq_lens: torch.Tensor,
    num_tokens: int,
    *,
    start: int = 0,
    pad_to_block: bool = False,
) -> torch.Tensor:
    """Gather a packed window of BF16 indexer keys on MetaX.

    Cache is BF16 [pages, 64, 128] or [pages, 64, 1, 128]. The int32
    block table maps each request's logical blocks to physical pages.
    The contiguous int32 cu_seq_lens[requests + 1] contains nondecreasing
    cumulative token counts beginning at zero. Repeated prefix values
    represent empty requests. All tensors use the same device and have
    contiguous innermost dimensions.

    Return contiguous BF16 [num_tokens, 128] for the packed interval
    [start, start + num_tokens). With pad_to_block, round the number of
    output rows up to a multiple of 64 and zero-fill the added rows.
    Out-of-range blocks and positions outside the packed batch yield zero.
    start and num_tokens are host integers. The caller keeps the prefix
    and block table valid during execution, including graph replay.
    """
    logger.debug("GEMS PAGED_KV_BLOCK_GATHER_PACKED")
    if runtime.device.vendor_name != "metax" or not cache.is_cuda:
        raise NotImplementedError("packed BF16 KV gather requires a MetaX device")

    from flaggems_vllm.runtime.backend._metax.ops.paged_kv_block_gather_packed import (
        paged_kv_block_gather_packed as metax_gather,
    )

    return metax_gather(
        cache,
        block_table,
        cu_seq_lens,
        num_tokens,
        start=start,
        pad_to_block=pad_to_block,
    )
