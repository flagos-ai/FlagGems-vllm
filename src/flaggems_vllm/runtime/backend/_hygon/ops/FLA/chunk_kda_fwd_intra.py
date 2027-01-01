# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import logging
from typing import Optional, Tuple

import torch

from flaggems_vllm.ops.FLA.chunk_kda_fwd_intra import _gpu_kda_intra, _score_config

logger = logging.getLogger(__name__)


def _config(dk: int, chunk: int, work: int) -> Tuple[int, int, int]:
    # BW1000 Wave64: choose the measured panel profile by feature dimension.
    return _score_config("wide" if dk >= 128 else "default")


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
    logger.debug("GEMS_HYGON CHUNK_KDA_FWD_INTRA")
    return _gpu_kda_intra(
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
