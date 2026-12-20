# SPDX-License-Identifier: Apache-2.0
"""MetaX FLA operator implementations."""

from flaggems_vllm.runtime.backend._metax.FLA.chunk_kda import (
    chunk_kda,
    chunk_kda_fwd,
    chunk_kda_fwd_with_cumulative_g,
    fused_kda_gate,
    fused_kda_gate_beta,
)
from flaggems_vllm.runtime.backend._metax.FLA.chunk_kda_fwd_intra import (
    chunk_kda_fwd_intra,
)
from flaggems_vllm.runtime.backend._metax.FLA.chunk_kda_with_fused_gate import (
    chunk_kda_with_fused_gate,
)
from flaggems_vllm.runtime.backend._metax.FLA.fused_recurrent_kda_fwd import (
    fused_recurrent_kda_fwd,
)
from flaggems_vllm.runtime.backend._metax.FLA.fused_recurrent_kda_packed_decode import (
    fused_recurrent_kda_packed_decode,
)
from flaggems_vllm.runtime.backend._metax.FLA.fused_sigmoid_gating_delta_rule_update import (
    fused_sigmoid_gating_delta_rule_update,
)
from flaggems_vllm.runtime.backend._metax.FLA.recompute_w_u_fwd import recompute_w_u_fwd

__all__ = [
    "chunk_kda",
    "chunk_kda_fwd",
    "chunk_kda_fwd_intra",
    "chunk_kda_fwd_with_cumulative_g",
    "chunk_kda_with_fused_gate",
    "fused_kda_gate",
    "fused_kda_gate_beta",
    "fused_recurrent_kda_fwd",
    "fused_recurrent_kda_packed_decode",
    "fused_sigmoid_gating_delta_rule_update",
    "recompute_w_u_fwd",
]
