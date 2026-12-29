# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import logging

from flaggems_vllm.utils.kda_intra_gpu import gpu_kda_intra

logger = logging.getLogger(__name__)


def _config(dk, chunk, work):
    # ZW810E Warp32. Use a wider group for fused and short grids.
    if chunk == 32:
        return 64, 8
    if chunk == 64 and dk == 128:
        return 128, 8 if work <= 4096 else 4
    return 64, 4


def chunk_kda_fwd_intra(
    q,
    k,
    gk=None,
    beta=None,
    scale=None,
    cu_seqlens=None,
    chunk_size=64,
    chunk_indices=None,
    safe_gate=False,
):
    logger.debug("GEMS_THEAD CHUNK_KDA_FWD_INTRA")
    return gpu_kda_intra(
        q, k, gk, beta, scale, cu_seqlens, chunk_size, chunk_indices, _config
    )
