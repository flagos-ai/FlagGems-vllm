# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import logging

from flaggems_vllm.utils.kda_intra_gpu import gpu_kda_intra

logger = logging.getLogger(__name__)


def _config(dk, chunk, work):
    # BW1000 Wave64. Limit the feature panel to 128 columns.
    return 128 if dk >= 128 else 64, 4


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
    logger.debug("GEMS_HYGON CHUNK_KDA_FWD_INTRA")
    return gpu_kda_intra(
        q,
        k,
        gk,
        beta,
        scale,
        cu_seqlens,
        chunk_size,
        chunk_indices,
        _config,
        fuse_single=True,
    )
