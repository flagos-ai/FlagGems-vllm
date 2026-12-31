# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
"""Backend launch policies for the standalone GLM KDA gate."""

from flaggems_vllm.ops.fused_kda_gate import (
    _build_gate_kernel,
    _flat_configs,
    _fused_kda_gate_kernel,
    _fused_kda_gate_tiled_kernel,
    _make_fused_kda_gate,
    _prune_flat_configs,
    _tiled_configs,
)


def _use_tiled_kernel(tokens, heads, head_k_dim, safe_gate):
    # BW1000 benefits from head-parameter reuse earlier for these model shapes.
    return tokens * heads * head_k_dim >= 4 * 1024 * 1024 or (
        safe_gate and heads == 16 and head_k_dim == 128 and tokens >= 128
    )


_flat_kernel = _build_gate_kernel(
    _fused_kda_gate_kernel,
    _flat_configs(),
    prune=_prune_flat_configs,
    use_cuda_graph=False,
)
_tiled_kernel = _build_gate_kernel(
    _fused_kda_gate_tiled_kernel, _tiled_configs(), use_cuda_graph=True
)
fused_kda_gate = _make_fused_kda_gate(
    _flat_kernel, _tiled_kernel, prefer_int32_index=True, use_tiled=_use_tiled_kernel
)
