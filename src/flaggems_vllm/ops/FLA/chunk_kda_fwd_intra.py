# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""KDA intra-chunk QK scores and triangular inverse, before WY recomputation."""

import logging

from flaggems_vllm.utils.kda_intra import portable_kda_intra, validate_kda_intra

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
    """Return (Aqk, (I + L)^-1), both [B,T,HV,chunk_size] in q.dtype.

    q/k are [B,T,H,K], gk is chunk-local cumulative log2 gate in
    [B,T,HV,K] and beta is [B,T,HV]. L is the strict lower triangular
    gated KKT multiplied by row beta. Aqk is lower inclusive and scaled.
    Q/K may already be normalized; this operation does not normalize them.
    Packed CU must be monotonic, span [0,T], and supply all chunk indices
    exactly once if indices are passed. safe_gate is the vLLM algorithm
    hint; both paths compute the same mathematical operation.
    """
    logger.debug("GEMS CHUNK_KDA_FWD_INTRA")
    validate_kda_intra(q, k, gk, beta, scale, cu_seqlens, chunk_indices, chunk_size)
    scale = q.shape[-1] ** -0.5 if scale is None else float(scale)
    return portable_kda_intra(
        q, k, gk, beta, scale, cu_seqlens, chunk_size, chunk_indices
    )
