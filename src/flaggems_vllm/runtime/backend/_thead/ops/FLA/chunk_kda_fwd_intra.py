# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import logging
from typing import Optional, Tuple

import torch

from flaggems_vllm.ops.FLA.chunk_kda_fwd_intra import _gpu_kda_intra, _score_config

logger = logging.getLogger(__name__)


def _config(dk: int, chunk: int, work: int) -> Tuple[int, int, int]:
    # ZW810E Warp32: choose profiles using the existing shape policy.
    if chunk == 32:
        return _score_config("chunk32")
    if chunk == 64 and dk == 128:
        return _score_config("k128_short" if work <= 4096 else "k128_long")
    return _score_config("default")


def chunk_kda_fwd_intra(
    q: torch.Tensor,
    k: torch.Tensor,
    gk: Optional[torch.Tensor] = None,
    beta: Optional[torch.Tensor] = None,
    scale: Optional[float] = None,
    cu_seqlens: Optional[torch.Tensor] = None,
    chunk_size: int = 64,
    chunk_indices: Optional[torch.Tensor] = None,
    safe_gate: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    logger.debug("GEMS_THEAD CHUNK_KDA_FWD_INTRA")
    return _gpu_kda_intra(
        q, k, gk, beta, scale, cu_seqlens, chunk_size, chunk_indices, _config
    )
