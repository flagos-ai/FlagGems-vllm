# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""MiniMax M3 operators shared across backends."""

# The existing custom op owns validation, mutation and backend launches.
from flaggems_vllm.ops.fused_minimax_m3_qknorm_rope_kv_insert import (
    fused_minimax_m3_qknorm_rope_kv_insert,
)

from .gather_nvfp4_index_k import gather_nvfp4_index_k_fp8

__all__ = ["fused_minimax_m3_qknorm_rope_kv_insert", "gather_nvfp4_index_k_fp8"]
