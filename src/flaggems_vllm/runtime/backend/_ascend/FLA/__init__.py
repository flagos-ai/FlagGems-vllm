# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from flaggems_vllm.runtime.backend._ascend.FLA.chunk_kda import (
    chunk_kda,
    chunk_kda_fwd,
    chunk_kda_fwd_with_cumulative_g,
    fused_kda_gate,
    fused_kda_gate_beta,
)
from flaggems_vllm.runtime.backend._ascend.FLA.chunk_kda_fwd_intra import (
    chunk_kda_fwd_intra,
)
from flaggems_vllm.runtime.backend._ascend.FLA.chunk_kda_scaled_dot_kkt_fwd import (
    chunk_kda_scaled_dot_kkt_fwd,
)
from flaggems_vllm.runtime.backend._ascend.FLA.chunk_kda_with_fused_gate import (
    chunk_kda_with_fused_gate,
)
from flaggems_vllm.runtime.backend._ascend.FLA.fused_recurrent_gated_delta_rule import (
    fused_recurrent_gated_delta_rule_fwd,
)
from flaggems_vllm.runtime.backend._ascend.FLA.fused_recurrent_gated_delta_rule_packed_decode import (
    fused_recurrent_gated_delta_rule_packed_decode,
)
from flaggems_vllm.runtime.backend._ascend.FLA.fused_recurrent_kda import (
    fused_recurrent_kda,
)
from flaggems_vllm.runtime.backend._ascend.FLA.fused_recurrent_kda_fwd import (
    fused_recurrent_kda_fwd,
)
from flaggems_vllm.runtime.backend._ascend.FLA.fused_recurrent_kda_packed_decode import (
    fused_recurrent_kda_packed_decode,
)
from flaggems_vllm.runtime.backend._ascend.FLA.fused_sigmoid_gating_delta_rule_update import (
    fused_sigmoid_gating_delta_rule_update,
)
from flaggems_vllm.runtime.backend._ascend.FLA.recompute_w_u_fwd import (
    recompute_w_u_fwd,
)

__all__ = [
    "chunk_kda",
    "chunk_kda_fwd",
    "chunk_kda_fwd_intra",
    "chunk_kda_fwd_with_cumulative_g",
    "chunk_kda_scaled_dot_kkt_fwd",
    "chunk_kda_with_fused_gate",
    "fused_kda_gate",
    "fused_kda_gate_beta",
    "fused_recurrent_gated_delta_rule_fwd",
    "fused_recurrent_gated_delta_rule_packed_decode",
    "fused_recurrent_kda",
    "fused_recurrent_kda_fwd",
    "fused_recurrent_kda_packed_decode",
    "fused_sigmoid_gating_delta_rule_update",
    "recompute_w_u_fwd",
]
