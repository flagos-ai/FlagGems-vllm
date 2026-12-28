# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors

from __future__ import annotations

import logging

import torch

from flaggems_vllm.ops.fused_kv_compress_norm_rope_insert_sparse_attn_cutedsl import (
    _C4LaunchCache,
    _dispatch_c4,
)

logger = logging.getLogger(__name__)


class _MusaLaunchCache(_C4LaunchCache):
    # FlagTree's MUSA compiler specializes on equal pointer arguments.
    # With no scale the dispatcher passes State for the unused Scale pointer.
    def remember(self, tensors, options, compiled, grid, args):
        expected_aliases = "0:9" if len(tensors) == 9 else ""
        metadata = getattr(compiled, "metadata", None)
        if getattr(metadata, "inplace_alias_pairs", None) == expected_aliases:
            super().remember(tensors, options, compiled, grid, args)

    def try_launch(self, tensors, options):
        if self.plan is None or len(set(map(torch.Tensor.data_ptr, tensors))) != len(
            tensors
        ):
            return False
        return super().try_launch(tensors, options)


_launch_cache = _MusaLaunchCache()


def fused_kv_compress_norm_rope_insert_sparse_attn_cutedsl(
    state_cache: torch.Tensor,
    token_to_req_indices: torch.Tensor,
    positions: torch.Tensor,
    slot_mapping: torch.Tensor,
    block_table: torch.Tensor,
    block_size: int,
    rms_norm_weight: torch.Tensor,
    rms_norm_eps: float,
    cos_sin_cache: torch.Tensor,
    k_cache: torch.Tensor,
    kv_slot_mapping: torch.Tensor,
    kv_cache_block_size: int,
    kv_block_stride: int,
    head_size: int = 512,
    state_width: int = 1024,
    rope_head_dim: int = 64,
    fp8_max: float = 448.0,
    quant_block: int = 64,
    token_stride: int = 576,
    scale_dim: int = 8,
    compress_ratio: int = 4,
    overlap: bool = True,
    store_full_kv: bool = False,
    store_full_fp8: bool = False,
    fp8_scale: torch.Tensor | None = None,
) -> None:
    """Compress overlapping C4 windows and insert the boundary rows into k_cache.

    State rows hold two 512-element value banks followed by their logit banks.
    Packed pages have a separate scale plane. Full pages use the supplied
    tensor's byte strides. The upstream ABI retains kv_block_stride in both modes.
    """
    logger.debug("GEMS_MTHREADS FUSED_KV_COMPRESS_NORM_ROPE_INSERT_SPARSE_ATTN_CUTEDSL")
    _dispatch_c4(
        state_cache,
        token_to_req_indices,
        positions,
        slot_mapping,
        block_table,
        block_size,
        rms_norm_weight,
        rms_norm_eps,
        cos_sin_cache,
        k_cache,
        kv_slot_mapping,
        kv_cache_block_size,
        head_size,
        state_width,
        rope_head_dim,
        fp8_max,
        quant_block,
        token_stride,
        scale_dim,
        compress_ratio,
        overlap,
        store_full_kv,
        store_full_fp8,
        fp8_scale,
        launch_cache=_launch_cache,
    )
