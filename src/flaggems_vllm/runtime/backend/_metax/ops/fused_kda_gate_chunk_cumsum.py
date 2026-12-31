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
from flaggems_vllm.utils.triton_version_utils import has_triton_tle_attrs

_MACA_SCAN_CONFIGS = [
    triton.Config({"BD": bd, "LANE_T": lane}, num_warps=warps, num_stages=1)
    for bd, lane, warps in (
        (32, 16, 1),
        (32, 16, 2),
        (32, 32, 2),
        (64, 16, 2),
        (64, 32, 2),
        (64, 16, 4),
        (128, 16, 4),
        (128, 32, 4),
    )
]
_MIN_SCAN_WARPS = min(config.num_warps for config in _BASE_CONFIGS)
_scan_kernel = _build_cumsum_kernel(kda_gate_cumsum_fwd_kernel, _BASE_CONFIGS)
_dot_kernel = _build_cumsum_kernel(_kda_gate_cumsum_dot_kernel, _BASE_CONFIGS)


def _has_layout_support():
    if not has_triton_tle_attrs(
        ("gpu.set_layout", "gpu.BlockEncoding", "gpu.SlicedEncoding")
    ):
        return False
    try:
        from triton.experimental.tle import is_primitive_supported
    except ImportError:
        return False
    return is_primitive_supported("metax", "gpu.set_layout")


# The portable short-tile path remains available on compiler builds without
# TLE layout support; only the layout metadata is optional.
_short_configs = {(c.kwargs["BD"], c.num_warps) for c in _MACA_SCAN_CONFIGS}
_wave64_scan_kernel = _build_cumsum_kernel(
    kda_gate_cumsum_fwd_kernel,
    [
        triton.Config({"BD": bd}, num_warps=w, num_stages=1)
        for bd, w in sorted(_short_configs)
    ],
)
if _has_layout_support():
    import triton.experimental.tle.language as tle

    configs = []
    for config in _MACA_SCAN_CONFIGS:
        lane = config.kwargs["LANE_T"]
        layout = tle.gpu.BlockEncoding(
            [1, 1], [lane, 64 // lane], [1, config.num_warps], [1, 0]
        )
        configs.append(
            triton.Config(
                {
                    "BD": config.kwargs["BD"],
                    "ROW_LAYOUT": tle.gpu.SlicedEncoding(1, layout),
                    "COL_LAYOUT": tle.gpu.SlicedEncoding(0, layout),
                },
                num_warps=config.num_warps,
                num_stages=1,
            )
        )
    _wave64_scan_kernel = _build_cumsum_kernel(kda_gate_cumsum_fwd_kernel, configs)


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
    if (
        _wave64_scan_kernel is not None
        and safe_gate
        and tokens is not None
        and 0 < tokens <= chunk_size // 2
    ):
        return _wave64_scan_kernel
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
