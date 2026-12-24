# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Ascend KDA intra entry for the backend registrar."""

import logging

logger = logging.getLogger(__name__)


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
    """Return intra-chunk QK scores and the triangular inverse on Ascend."""
    # Other ops import this backend before the generic FLA package has finished
    # initializing. Defer the FLA import to avoid entering it from both sides.
    from flaggems_vllm.runtime.backend._ascend.FLA.chunk_kda_fwd_intra import (
        launch_kda_intra,
    )

    logger.debug("GEMS_ASCEND CHUNK_KDA_FWD_INTRA")
    return launch_kda_intra(
        q, k, gk, beta, scale, cu_seqlens, chunk_size, chunk_indices, safe_gate
    )
