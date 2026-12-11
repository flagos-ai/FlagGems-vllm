# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
"""Backend scheduling and tuning for KDA gate plus chunk cumsum."""

import triton

from flaggems_vllm import runtime
from flaggems_vllm.ops.fused_kda_gate_chunk_cumsum import (
    _BASE_CONFIGS,
    _build_cumsum_kernel,
    _kda_gate_cumsum_dot_kernel,
    _make_fused_kda_gate_chunk_cumsum,
    kda_gate_cumsum_fwd_kernel,
)

_HCU_SCAN_CONFIGS = [
    triton.Config({"BD": bd}, num_warps=warps, num_stages=1)
    for bd, warps in (
        (32, 1),
        (32, 2),
        (32, 4),
        (64, 1),
        (64, 2),
        (64, 4),
        (128, 2),
        (128, 4),
    )
]
_MIN_SCAN_WARPS = min(config.num_warps for config in _BASE_CONFIGS)
_scan_kernel = _build_cumsum_kernel(kda_gate_cumsum_fwd_kernel, _HCU_SCAN_CONFIGS)
_dot_kernel = _build_cumsum_kernel(_kda_gate_cumsum_dot_kernel, _BASE_CONFIGS)


def _select_kernel(
    device,
    heads,
    chunks,
    batches,
    chunk_size,
    auto_indices,
    tokens=None,
    safe_gate=None,
):
    """Choose an algorithm before tuning its tile/warp configuration.

    On HCU/MACA, short launches favor the native matrix-prefix schedule. Use
    scan after a conservative launch-coverage estimate reaches one quarter of
    the device thread capacity, counted in minimum-warp full-head chunk groups.
    This is a coverage heuristic, not an achieved-occupancy or capacity claim.
    """
    if chunk_size > 64:
        return _scan_kernel
    if tokens is not None and 0 < tokens <= chunk_size // 2:
        return _scan_kernel
    if auto_indices:
        return _dot_kernel
    props = runtime.torch_device_fn.get_device_properties(device)
    units = getattr(props, "multi_processor_count", 0)
    threads = getattr(props, "max_threads_per_multi_processor", 0)
    warp_size = getattr(props, "warp_size", 0)
    if not (units and threads and warp_size):
        return _scan_kernel
    minimum_groups = triton.cdiv(units * threads, 4 * _MIN_SCAN_WARPS * warp_size)
    if chunks * batches * heads < minimum_groups:
        return _dot_kernel
    return _scan_kernel


fused_kda_gate_chunk_cumsum = _make_fused_kda_gate_chunk_cumsum(
    _scan_kernel,
    kernel_selector=_select_kernel,
    head_first=True,
    prefer_int32_index=True,
)
