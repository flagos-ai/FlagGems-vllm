# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
"""Backend launch policies for the standalone GLM KDA gate."""

import triton

from flaggems_vllm.ops.fused_kda_gate import (
    _build_gate_kernel,
    _flat_configs,
    _fused_kda_gate_kernel,
    _fused_kda_gate_tiled_kernel,
    _make_fused_kda_gate,
    _prune_flat_configs,
    _tiled_configs,
)


def _prune_ppu_flat(configs, named_args, **kwargs):
    retained = _prune_flat_configs(configs, named_args, **kwargs)
    # Bound live FP32 vectors to at most 16 elements/thread. In particular,
    # a 4096-element, one-warp tile needs 128 elements/thread and creates
    # excessive register pressure during PPU code generation.
    retained = [
        config
        for config in retained
        if config.num_warps * 32 <= config.kwargs["BLOCK"] <= config.num_warps * 32 * 16
    ]
    return retained or [min(configs, key=lambda config: config.kwargs["BLOCK"])]


def _prune_tiled_configs(configs, named_args, **kwargs):
    width = triton.next_power_of_2(named_args["D"])
    retained = [
        config
        for config in configs
        if config.kwargs["BT"] * width <= config.num_warps * 32 * 16
    ]
    return retained or [
        min(configs, key=lambda config: config.kwargs["BT"] / config.num_warps)
    ]


_flat_kernel = _build_gate_kernel(
    _fused_kda_gate_kernel,
    _flat_configs(warps=(8, 4, 2, 1)),
    use_cuda_graph=True,
    prune=_prune_ppu_flat,
)
_tiled_kernel = _build_gate_kernel(
    _fused_kda_gate_tiled_kernel,
    _tiled_configs(warps=(8, 4, 2)),
    use_cuda_graph=True,
    prune=_prune_tiled_configs,
)
fused_kda_gate = _make_fused_kda_gate(
    _flat_kernel, _tiled_kernel, prefer_int32_index=True
)
