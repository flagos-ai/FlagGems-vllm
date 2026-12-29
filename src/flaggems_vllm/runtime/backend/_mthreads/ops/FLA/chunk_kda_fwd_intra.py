# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import logging

from flaggems_vllm.utils.kda_intra_gpu import gpu_kda_intra

logger = logging.getLogger(__name__)


def _config(dk, chunk, work):
    # S5000 Warp32. Keep the K panel narrow even at K=256.
    return 64, 8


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
    logger.debug("GEMS_MTHREADS CHUNK_KDA_FWD_INTRA")
    return gpu_kda_intra(
        q, k, gk, beta, scale, cu_seqlens, chunk_size, chunk_indices, _config
    )
