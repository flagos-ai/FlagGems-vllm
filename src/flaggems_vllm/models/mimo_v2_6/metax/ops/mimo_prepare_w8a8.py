# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
import logging

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

_EXPERTS = 256
_HIDDEN = 4096
_INTERMEDIATE = 256
_TOPK = 8
_MAX_CHUNK = 64
_MAX_TOKENS = 16384

def _prepare_native_moe(device):
    from mctlassEx.FusedMoeGEMM import FusedMoeGEMM
    with torch.cuda.device(device):
        route_ids = torch.arange(_MAX_CHUNK * _TOPK, dtype=torch.int32, device=device)
        handles = FusedMoeGEMM(), FusedMoeGEMM()
    logger.info("Using native MetaX per-channel W8A8 MoE for MiMo decode on %s.", device)
    return handles, route_ids

def _prepare_native_prefill_moe(device):
    from mctlassEx.FusedMoeGEMM import FusedMoeGEMM

    with torch.cuda.device(device):
        handles = FusedMoeGEMM(), FusedMoeGEMM()
    logger.info("Using native MetaX per-channel W8A8 MoE for MiMo prefill on %s.", device)
    return handles

def mimo_prepare_w8a8(device):
    """Create a per-worker pair of decode and prefill SDK resources."""
    logger.debug("GEMS_METAX MIMO_PREPARE_W8A8")
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("prepare W8A8 resources outside capture")
    return _prepare_native_moe(device), _prepare_native_prefill_moe(device)
