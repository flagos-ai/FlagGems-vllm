# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from flaggems_vllm.runtime.backend.ple_gate_tiled import launch_tiled


def launch_ple_gate(
    key, query, value, key_weight, query_weight, conv_weight, gated, normalized, eps
):
    launch_tiled(
        key,
        query,
        value,
        key_weight,
        query_weight,
        conv_weight,
        gated,
        normalized,
        eps,
        num_warps=4,
    )
