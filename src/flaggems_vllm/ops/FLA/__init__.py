# This file contains code copied from the flash-linear-attention project.
# The original source code was licensed under the MIT license and included
# the following copyright notice:
# Copyright (c) 2023-2025, Songlin Yang, Yu Zhang
from flaggems_vllm.ops.FLA.bwd_preprocess import parallel_attn_bwd_preprocess
from flaggems_vllm.ops.FLA.chunk import chunk_gated_delta_rule_fwd
from flaggems_vllm.ops.FLA.chunk_gdn2 import chunk_gdn2
from flaggems_vllm.ops.FLA.chunk_gla_fwd_o_gk import chunk_gla_fwd_o_gk
from flaggems_vllm.ops.FLA.chunk_kda import (
    chunk_kda,
    chunk_kda_fwd,
    chunk_kda_fwd_with_cumulative_g,
    chunk_kda_with_fused_gate_fwd,
    fused_kda_gate,
    fused_kda_gate_beta,
)
from flaggems_vllm.ops.FLA.chunk_kda_fwd_intra import chunk_kda_fwd_intra
from flaggems_vllm.ops.FLA.chunk_kda_intra_token_parallel import (
    chunk_kda_fwd_intra_token_parallel,
)
from flaggems_vllm.ops.FLA.chunk_kda_scaled_dot_kkt_fwd import (
    chunk_kda_scaled_dot_kkt_fwd,
)
from flaggems_vllm.ops.FLA.chunk_kda_with_fused_gate import chunk_kda_with_fused_gate
from flaggems_vllm.ops.FLA.fused_recurrent_gated_delta_rule import (
    fused_recurrent_gated_delta_rule_fwd,
)
from flaggems_vllm.ops.FLA.fused_recurrent_gated_delta_rule_packed_decode import (
    fused_recurrent_gated_delta_rule_packed_decode,
)
from flaggems_vllm.ops.FLA.fused_recurrent_kda import fused_recurrent_kda
from flaggems_vllm.ops.FLA.fused_recurrent_kda_fwd import fused_recurrent_kda_fwd
from flaggems_vllm.ops.FLA.fused_recurrent_kda_packed_decode import (
    fused_recurrent_kda_packed_decode,
)
from flaggems_vllm.ops.FLA.fused_sigmoid_gating_delta_rule_update import (
    fused_sigmoid_gating_delta_rule_update,
)
from flaggems_vllm.ops.FLA.index import (
    prepare_chunk_indices,
    prepare_chunk_offsets,
    prepare_token_indices,
)
from flaggems_vllm.ops.FLA.parallel_nsa import parallel_nsa
from flaggems_vllm.ops.FLA.parallel_nsa_compression import parallel_nsa_compression
from flaggems_vllm.ops.FLA.recompute_w_u_fwd import recompute_w_u_fwd
from flaggems_vllm.ops.FLA.triton_ops_helper import autotune_cache_kwargs, exp, log

__all__ = [
    "autotune_cache_kwargs",
    "chunk_gated_delta_rule_fwd",
    "chunk_gdn2",
    "chunk_gla_fwd_o_gk",
    "chunk_kda",
    "chunk_kda_fwd",
    "chunk_kda_fwd_intra",
    "chunk_kda_fwd_with_cumulative_g",
    "chunk_kda_fwd_intra_token_parallel",
    "chunk_kda_scaled_dot_kkt_fwd",
    "chunk_kda_with_fused_gate",
    "chunk_kda_with_fused_gate_fwd",
    "exp",
    "fused_kda_gate",
    "fused_kda_gate_beta",
    "fused_recurrent_gated_delta_rule_fwd",
    "fused_recurrent_gated_delta_rule_packed_decode",
    "fused_recurrent_kda",
    "fused_recurrent_kda_fwd",
    "fused_recurrent_kda_packed_decode",
    "fused_sigmoid_gating_delta_rule_update",
    "log",
    "parallel_attn_bwd_preprocess",
    "parallel_nsa",
    "parallel_nsa_compression",
    "prepare_chunk_indices",
    "prepare_chunk_offsets",
    "prepare_token_indices",
    "recompute_w_u_fwd",
]

# Select backend implementations before ops and the top-level package import
# these bindings. Backend FLA packages are not scanned by the ops registrar.
from flaggems_vllm import runtime as _runtime

if _runtime.device.vendor_name == "ascend":
    from flaggems_vllm.runtime.backend import BackendArchEvent
    from flaggems_vllm.runtime.backend._ascend.FLA import (  # noqa: F811
        chunk_kda_scaled_dot_kkt_fwd,
        chunk_kda_with_fused_gate,
        fused_recurrent_gated_delta_rule_fwd,
        fused_recurrent_gated_delta_rule_packed_decode,
        fused_recurrent_kda_fwd,
        fused_recurrent_kda_packed_decode,
        fused_sigmoid_gating_delta_rule_update,
        recompute_w_u_fwd,
    )

    if BackendArchEvent().arch == "a5":
        from flaggems_vllm.runtime.backend._ascend.a5.FLA import (  # noqa: F811
            chunk_kda,
            fused_recurrent_kda,
        )
    else:
        from flaggems_vllm.runtime.backend._ascend.FLA import (  # noqa: F811
            chunk_kda,
            fused_recurrent_kda,
        )

        # The pre-activated vLLM entries share the TLE pipeline of the raw-gate
        # ``chunk_kda`` above, so they are only rebound for the arch whose
        # ``chunk_kda`` is this module's; A5 keeps the portable implementation.
        from flaggems_vllm.runtime.backend._ascend.FLA.chunk_kda import (  # noqa: F811
            chunk_kda_fwd,
            chunk_kda_fwd_with_cumulative_g,
            chunk_kda_with_fused_gate_fwd,
            fused_kda_gate,
            fused_kda_gate_beta,
        )
elif _runtime.device.vendor_name == "hygon":
    from flaggems_vllm.runtime.backend._hygon.FLA import (  # noqa: F811
        chunk_kda_fwd_intra_token_parallel,
        fused_recurrent_kda,
        fused_recurrent_kda_fwd,
        fused_recurrent_kda_packed_decode,
        fused_sigmoid_gating_delta_rule_update,
        recompute_w_u_fwd,
    )
    from flaggems_vllm.runtime.backend._hygon.FLA.chunk_kda import (  # noqa: F811
        chunk_kda_fwd,
        chunk_kda_fwd_with_cumulative_g,
        chunk_kda_with_fused_gate_fwd,
        fused_kda_gate,
        fused_kda_gate_beta,
    )

elif _runtime.device.vendor_name == "metax":
    from flaggems_vllm.runtime.backend._metax.ops.FLA import (  # noqa: F811
        chunk_kda_with_fused_gate,
        fused_recurrent_gated_delta_rule_fwd,
        fused_recurrent_kda_fwd,
        fused_recurrent_kda_packed_decode,
        fused_sigmoid_gating_delta_rule_update,
        recompute_w_u_fwd,
    )
    from flaggems_vllm.runtime.backend._metax.ops.FLA.chunk_kda import (  # noqa: F811
        chunk_kda,
        chunk_kda_fwd,
        chunk_kda_fwd_with_cumulative_g,
        chunk_kda_with_fused_gate_fwd,
        fused_kda_gate,
        fused_kda_gate_beta,
    )

elif _runtime.device.vendor_name == "mthreads":
    from flaggems_vllm.runtime.backend._mthreads.FLA import (  # noqa: F811
        chunk_kda_fwd_intra_token_parallel,
        fused_recurrent_kda_fwd,
        fused_recurrent_kda_packed_decode,
        fused_sigmoid_gating_delta_rule_update,
        recompute_w_u_fwd,
    )
    from flaggems_vllm.runtime.backend._mthreads.FLA.chunk_kda import (  # noqa: F811
        chunk_kda_fwd,
        chunk_kda_fwd_with_cumulative_g,
        chunk_kda_with_fused_gate_fwd,
        fused_kda_gate,
        fused_kda_gate_beta,
    )

elif _runtime.device.vendor_name == "thead":
    from flaggems_vllm.runtime.backend._thead.FLA import (  # noqa: F811
        chunk_kda_with_fused_gate,
        fused_recurrent_kda_fwd,
        fused_recurrent_kda_packed_decode,
        fused_sigmoid_gating_delta_rule_update,
        recompute_w_u_fwd,
    )
    from flaggems_vllm.runtime.backend._thead.FLA.chunk_kda import (  # noqa: F811
        chunk_kda,
        chunk_kda_fwd,
        chunk_kda_fwd_with_cumulative_g,
        chunk_kda_with_fused_gate_fwd,
        fused_kda_gate,
        fused_kda_gate_beta,
    )

elif _runtime.device.vendor_name == "nvidia":
    from flaggems_vllm.runtime.backend._nvidia.FLA.chunk_kda import (  # noqa: F811
        chunk_kda_fwd,
        chunk_kda_fwd_with_cumulative_g,
        chunk_kda_with_fused_gate_fwd,
        fused_kda_gate,
        fused_kda_gate_beta,
    )
