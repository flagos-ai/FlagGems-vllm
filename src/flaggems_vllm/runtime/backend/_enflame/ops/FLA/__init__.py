# This file contains code copied from the flash-linear-attention project.
# The original source code was licensed under the MIT license and included
# the following copyright notice:
# Copyright (c) 2023-2025, Songlin Yang, Yu Zhang
from flaggems_vllm.runtime.backend._enflame.ops.FLA.bwd_preprocess import (
    parallel_attn_bwd_preprocess,
)
from flaggems_vllm.runtime.backend._enflame.ops.FLA.chunk import (
    chunk_gated_delta_rule_fwd,
)
from flaggems_vllm.runtime.backend._enflame.ops.FLA.chunk_gdn2 import chunk_gdn2
from flaggems_vllm.runtime.backend._enflame.ops.FLA.chunk_gla import chunk_gla
from flaggems_vllm.runtime.backend._enflame.ops.FLA.chunk_kda import (
    chunk_kda,
    chunk_kda_fwd,
    chunk_kda_fwd_with_cumulative_g,
    chunk_kda_with_fused_gate_fwd,
)
from flaggems_vllm.runtime.backend._enflame.ops.FLA.chunk_kda_fwd_intra import (
    chunk_kda_fwd_intra,
)
from flaggems_vllm.runtime.backend._enflame.ops.FLA.chunk_kda_intra_token_parallel import (
    chunk_kda_fwd_intra_token_parallel,
)
from flaggems_vllm.runtime.backend._enflame.ops.FLA.chunk_kda_scaled_dot_kkt_fwd import (
    chunk_kda_scaled_dot_kkt_fwd,
)
from flaggems_vllm.runtime.backend._enflame.ops.FLA.chunk_kda_with_fused_gate import (
    chunk_kda_with_fused_gate,
)
from flaggems_vllm.runtime.backend._enflame.ops.FLA.fused_recurrent_gated_delta_rule import (
    fused_recurrent_gated_delta_rule_fwd,
)
from flaggems_vllm.runtime.backend._enflame.ops.FLA.fused_recurrent_gated_delta_rule_packed_decode import (
    fused_recurrent_gated_delta_rule_packed_decode,
)
from flaggems_vllm.runtime.backend._enflame.ops.FLA.fused_recurrent_kda import (
    fused_recurrent_kda,
)
from flaggems_vllm.runtime.backend._enflame.ops.FLA.fused_sigmoid_gating_delta_rule_update import (
    fused_sigmoid_gating_delta_rule_update,
)
from flaggems_vllm.runtime.backend._enflame.ops.FLA.index import (
    prepare_chunk_indices,
    prepare_chunk_offsets,
    prepare_token_indices,
)
from flaggems_vllm.runtime.backend._enflame.ops.FLA.kda_gate import (
    fused_kda_gate,
    fused_kda_gate_beta,
)
from flaggems_vllm.runtime.backend._enflame.ops.FLA.parallel_nsa import parallel_nsa
from flaggems_vllm.runtime.backend._enflame.ops.FLA.parallel_nsa_compression import (
    parallel_nsa_compression,
)
from flaggems_vllm.runtime.backend._enflame.ops.FLA.triton_ops_helper import (
    autotune_cache_kwargs,
    exp,
    log,
)

__all__ = [
    "autotune_cache_kwargs",
    "chunk_gated_delta_rule_fwd",
    "exp",
    "chunk_gdn2",
    "chunk_gla",
    "chunk_kda",
    "chunk_kda_fwd",
    "chunk_kda_fwd_intra",
    "chunk_kda_fwd_intra_token_parallel",
    "chunk_kda_fwd_with_cumulative_g",
    "chunk_kda_scaled_dot_kkt_fwd",
    "chunk_kda_with_fused_gate",
    "chunk_kda_with_fused_gate_fwd",
    "fused_kda_gate",
    "fused_kda_gate_beta",
    "fused_recurrent_gated_delta_rule_fwd",
    "fused_recurrent_gated_delta_rule_packed_decode",
    "fused_recurrent_kda",
    "fused_sigmoid_gating_delta_rule_update",
    "log",
    "parallel_attn_bwd_preprocess",
    "parallel_nsa",
    "parallel_nsa_compression",
    "prepare_chunk_indices",
    "prepare_chunk_offsets",
    "prepare_token_indices",
]
