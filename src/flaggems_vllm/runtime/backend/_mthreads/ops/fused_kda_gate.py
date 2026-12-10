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

_flat_kernel = _build_gate_kernel(
    _fused_kda_gate_kernel,
    _flat_configs(),
    prune=_prune_flat_configs,
    use_cuda_graph=True,
)
_tiled_kernel = _build_gate_kernel(
    _fused_kda_gate_tiled_kernel, _tiled_configs(), use_cuda_graph=True
)
fused_kda_gate = _make_fused_kda_gate(
    _flat_kernel, _tiled_kernel, prefer_int32_index=True
)
