# SPDX-License-Identifier: Apache-2.0
"""NVIDIA FLA operator implementations."""

from flaggems_vllm.runtime.backend._nvidia.FLA.chunk_kda import (
    chunk_kda,
    chunk_kda_fwd,
    chunk_kda_fwd_with_cumulative_g,
    fused_kda_gate,
    fused_kda_gate_beta,
)

__all__ = [
    "chunk_kda",
    "chunk_kda_fwd",
    "chunk_kda_fwd_with_cumulative_g",
    "fused_kda_gate",
    "fused_kda_gate_beta",
]
