# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""NVIDIA vLLM CUDA reference for the MiniMax M3 sparse BF16 workload."""


def native():
    from vllm import _custom_ops

    return _custom_ops.fused_minimax_m3_qknorm_rope_kv_insert
