# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import ctypes
from functools import lru_cache
from threading import Lock
from typing import NamedTuple

import torch
import triton

from .kernels import (
    _biased_pruned_megagate,
    _direct_megagate,
    _qwen_pruned_megagate,
    _tiled_megagate,
)


class _Profile(NamedTuple):
    hidden: int
    experts: int
    topk: int
    scale: float
    route: int


_SQRT_SOFTPLUS = 0
_GROUPED_SIGMOID = 1
_SOFTMAX = 2
_PROFILES = {
    "dsv4_flash": _Profile(4096, 256, 6, 1.5, _SQRT_SOFTPLUS),
    "dsv32": _Profile(7168, 256, 8, 2.5, _GROUPED_SIGMOID),
    "qwen_h2048_e256_k8": _Profile(2048, 256, 8, 1.0, _SOFTMAX),
    "qwen_h4096_e512_k10": _Profile(4096, 512, 10, 1.0, _SOFTMAX),
}


class _Tile(NamedTuple):
    m: int
    n: int
    splits: int
    warps: int
    transpose: bool = False
    route_rows: int = 4
    prune: bool = False
    reduce_splits: bool = False
    active_rows: int | None = None
    block_k: int = 128
    stages: int = 1
    group_m: int = 0
    split_prune_rows: bool = False
    merge_sorted: bool = False
    projection_unroll: int | None = None
    expert_groups: int = 0
    activation_order: str | None = None

    @property
    def rows_per_tile(self) -> int:
        return self.active_rows or self.m


def _grouped_tile(m, n, route_rows=16, *, block_k=64):
    return _Tile(
        m,
        n,
        1,
        4,
        route_rows=route_rows,
        prune=True,
        block_k=block_k,
        stages=2,
        group_m=8,
    )


def _qwen_split_tile(n, splits, rows):
    return _Tile(
        16,
        n,
        splits,
        4,
        route_rows=rows,
        reduce_splits=True,
        active_rows=rows,
        block_k=64,
        stages=2,
        group_m=1,
    )


def _select_short_qwen_tile(tokens, experts):
    if experts == 512:
        if tokens <= 24:
            return _qwen_split_tile(128, 8, 2 if tokens <= 8 else 4)
        if tokens <= 48:
            return _qwen_split_tile(128, 4, 4)
        if tokens < 88:
            return _qwen_split_tile(128, 4, 8)
        block_m = 16 if tokens < 144 else 32
        return _grouped_tile(block_m, 64, block_m, block_k=128)

    if tokens <= 24:
        return _qwen_split_tile(64, 8, 4)
    if tokens <= 64:
        return _qwen_split_tile(64, 8 if tokens <= 32 else 4, 8)
    if tokens <= 128:
        return _qwen_split_tile(128, 8 if tokens <= 112 else 4, 8)
    block_m = 16 if tokens < 320 else 32
    return _grouped_tile(block_m, 64, block_m, block_k=128)


def _select_long_qwen_tile(tokens):
    if tokens <= 1280:
        # Four expert blocks per token tile fit in one wave of workgroups here.
        return _Tile(
            64,
            128,
            1,
            4,
            True,
            16,
            prune=True,
            block_k=64,
            stages=2,
            split_prune_rows=True,
            merge_sorted=True,
            projection_unroll=2,
            activation_order="activation_first",
        )
    if tokens < 1536:
        return _grouped_tile(32, 128, 32)._replace(group_m=16, merge_sorted=True)
    if 3072 <= tokens < 4096:
        return _grouped_tile(64, 64, 32)._replace(group_m=2)
    if tokens <= 16384:
        block_m, warps = (64, 4) if tokens < 3072 else (128, 8)
        # Fewer expert workgroups avoid the measured occupancy cliffs.
        expert_groups = 0
        if 5120 < tokens <= 6784:
            expert_groups = 3
        elif 7680 < tokens <= 10240 or 15360 < tokens <= 16384:
            expert_groups = 2
        elif 12800 < tokens <= 15360:
            block_m = 256
        activation_order = None
        if 1920 <= tokens <= 2496:
            activation_order = "activation_first"
        elif 4096 <= tokens <= 5120 or block_m == 256:
            activation_order = "weight_first"
        return _Tile(
            block_m,
            128,
            1,
            warps,
            True,
            min(block_m // 4, 32),
            prune=True,
            block_k=32,
            stages=2,
            split_prune_rows=True,
            projection_unroll=(
                2
                if expert_groups != 2 and (block_m == 128 or 1920 <= tokens <= 2496)
                else None
            ),
            expert_groups=expert_groups,
            activation_order=activation_order,
        )
    return _grouped_tile(64, 128, 32)


def _select_tile(tokens, profile):
    if profile.route == _SQRT_SOFTPLUS:
        if 32 <= tokens < 64:
            return _Tile(16, 64, 8, 4, True, 8, reduce_splits=True, active_rows=8)
        if 112 <= tokens <= 128:
            return _Tile(
                16,
                128,
                4,
                4,
                route_rows=8,
                reduce_splits=True,
                active_rows=8,
                block_k=64,
                stages=2,
                group_m=1,
            )
        if 64 <= tokens < 112:
            return _Tile(16, 128, 4, 4, True, 8, reduce_splits=True, active_rows=8)
        if tokens >= 8192:
            return _grouped_tile(64, 64, 64)._replace(group_m=4)
        if tokens >= 4096:
            return _grouped_tile(128, 64, 32)
        if tokens >= 3072:
            return _grouped_tile(64, 64, 64)
        if tokens >= 1536:
            return _grouped_tile(64, 64, 32)
        if tokens >= 768:
            return _grouped_tile(32, 64, block_k=128)
        if tokens >= 256:
            return _Tile(32, 64, 1, 4, True, 16, prune=True)
    if (
        profile.route == _SOFTMAX
        and tokens < 768
        and (tokens > 8 or profile.experts == 512)
    ):
        return _select_short_qwen_tile(tokens, profile.experts)
    if tokens <= 128:
        splits = 8 if profile.route == _GROUPED_SIGMOID else 16
        return _Tile(16, 32, splits, 2)
    if profile.route == _SOFTMAX:
        if profile.experts == 256:
            route_rows = 32 if 3072 <= tokens <= 6144 else 64
            return _grouped_tile(64, 64, route_rows)._replace(merge_sorted=True)
        return _select_long_qwen_tile(tokens)
    if profile.route == _GROUPED_SIGMOID:
        if tokens >= 7680:
            return _grouped_tile(64, 128, 64)
        if tokens >= 4096:
            return _Tile(64, 64, 1, 4, True, 16, prune=True)
        if tokens >= 1920:
            return _grouped_tile(64, 64, 64)
        if tokens >= 768:
            return _grouped_tile(32, 64)
        return _Tile(32, 128, 2, 4, True, 16)
    return _Tile(16, 128, 2, 4, True)


def _scratch(tokens, profile, tile, device):
    # This allocation lives only for one launch. In a graph, the capture pool
    # owns its address and reuses it across serial layers and compatible shapes.
    if not tile.prune:
        dtype = (
            torch.float32
            if tile.splits > 1 or profile.route == _SQRT_SOFTPLUS
            else torch.bfloat16
        )
        partial = torch.empty(
            (tile.splits, tokens, profile.experts), dtype=dtype, device=device
        )
        return partial, None, None

    grouped = profile.route == _GROUPED_SIGMOID
    group_width = 32 if grouped else tile.n
    width = profile.experts // group_width * triton.next_power_of_2(profile.topk)
    entries = tokens * width
    if profile.route == _SOFTMAX:
        return torch.empty(entries, dtype=torch.int32, device=device), None, None

    # One chunk holds the 64-bit keys and the 32-bit score payload.
    words = 2 * entries
    payload = tokens * 8 if grouped else entries
    chunk = torch.empty(words + payload, dtype=torch.int32, device=device)
    keys = chunk[:words].view(torch.int64)
    scores = chunk[words:].view(torch.float32)
    return (keys, None, scores) if grouped else (keys, scores, None)


@lru_cache(maxsize=1)
def _capture_info():
    # Resolve the HIP runtime linked to PyTorch, independent of DTK's soname.
    return ctypes.CDLL(torch._C.__file__).hipStreamGetCaptureInfo


def _capture_id(stream):
    # A stream can capture multiple independent graphs. PyTorch exposes the
    # capture flag but not its unique ID.
    status = ctypes.c_int()
    uid = ctypes.c_ulonglong()
    err = _capture_info()(
        ctypes.c_void_p(stream.cuda_stream), ctypes.byref(status), ctypes.byref(uid)
    )
    if err or status.value != 1:
        raise RuntimeError("Cannot identify the active HIP graph capture")
    return uid.value


class MegaGateContext:
    """Reusable plan for one shape, one eager stream and one graph capture.

    Prepare and warm up on the eager stream before capture. The capture may
    use another stream. Calls in that capture share counters in stream order.
    Keep the context alive for the graph's lifetime. Use separate contexts
    for independent captures and eager streams.
    """

    def __init__(self, profile: str = "dsv4_flash"):
        if profile not in _PROFILES:
            raise NotImplementedError(f"Unsupported Hygon MegaGate profile: {profile}")
        self._profile = profile
        self._arrivals = None
        self._graph_owner = None
        self._lock = Lock()

    @property
    def profile(self) -> str:
        return self._profile

    def prepare(self, x: torch.Tensor) -> None:
        """Choose the tile and zero the eager and graph counters outside capture."""
        config = _PROFILES[self.profile]
        if x.ndim != 2 or x.shape[1] != config.hidden or x.device.type != "cuda":
            raise ValueError(
                "Prepare MegaGate with the input shape and destination device"
            )
        with self._lock, torch.cuda.device(x.device):
            if self._arrivals is not None:
                raise RuntimeError(
                    "Use a new MegaGate context for a different shape or graph"
                )
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("Prepare the MegaGate context before graph capture")
            self._tokens = x.shape[0]
            self._tile = _select_tile(self._tokens, config)
            self._stream = torch.cuda.current_stream().cuda_stream
            count = triton.cdiv(self._tokens, self._tile.rows_per_tile)
            # Keep both pointers 16-byte aligned so the eager warmup also
            # compiles the specialization used during graph capture.
            stride = triton.cdiv(count, 4) * 4
            self._arrivals = torch.zeros(
                (2, stride), dtype=torch.int32, device=x.device
            )

    def _bind(self, x):
        if self._arrivals is None:
            raise ValueError("Prepare the MegaGate context before calling megagate")
        if x.shape[0] != self._tokens or self._arrivals.device != x.device:
            raise ValueError("MegaGate context must match the input shape and device")
        stream = torch.cuda.current_stream(x.device)
        if torch.cuda.is_current_stream_capturing():
            owner = (stream.cuda_stream, _capture_id(stream))
            with self._lock:
                if self._graph_owner is None:
                    self._graph_owner = owner
                elif self._graph_owner != owner:
                    raise RuntimeError(
                        "Use a separate MegaGate context for each graph capture and stream"
                    )
            return self._tile, self._arrivals[1]
        if stream.cuda_stream != self._stream:
            raise RuntimeError("Use a separate MegaGate context for each eager stream")
        return self._tile, self._arrivals[0]


def _launch(x, weight, bias, config, scale, context):
    tokens = x.shape[0]
    shape = (tokens, config.topk)
    weights = torch.empty(shape, dtype=torch.float32, device=x.device)
    index_dtype = torch.int64 if config.route == _SQRT_SOFTPLUS else torch.int32
    indices = torch.empty(shape, dtype=index_dtype, device=x.device)
    if not tokens:
        return weights, indices

    common = (
        weights,
        indices,
        tokens,
        config.hidden,
        config.experts,
        config.topk,
        scale,
    )
    options = dict(num_stages=1, matrix_instr_nonkdim=16, kpack=2)
    if context is None:
        _direct_megagate[(triton.cdiv(tokens, 16),)](
            x, weight, bias, *common, config.route, 16, num_warps=4, **options
        )
        return weights, indices

    tile, arrivals = context._bind(x)
    partial, scores, group_scores = _scratch(tokens, config, tile, x.device)
    blocks = tile.expert_groups or config.experts // tile.n
    grid = triton.cdiv(tokens, tile.rows_per_tile) * blocks
    options.update(num_stages=tile.stages, num_warps=tile.warps, num_ldmatrixes=0)
    if not tile.prune:
        _tiled_megagate[(grid, tile.splits)](
            x,
            weight,
            bias,
            partial,
            arrivals,
            *common,
            config.route,
            tile.m,
            tile.n,
            tile.splits,
            tile.transpose,
            tile.route_rows,
            tile.reduce_splits,
            tile.rows_per_tile,
            tile.block_k,
            bool(tile.group_m),
            tile.warps,
            **options,
        )
    elif config.route == _SOFTMAX:
        _qwen_pruned_megagate[(grid,)](
            x,
            weight,
            partial,
            arrivals,
            *common,
            tile.m,
            tile.n,
            tile.transpose,
            tile.route_rows,
            tile.block_k,
            tile.group_m,
            tile.warps,
            tile.split_prune_rows,
            tile.merge_sorted,
            tile.projection_unroll,
            tile.expert_groups,
            tile.activation_order,
            **options,
        )
    else:
        _biased_pruned_megagate[(grid,)](
            x,
            weight,
            bias,
            partial,
            scores,
            group_scores,
            arrivals,
            *common,
            tile.m,
            tile.n,
            tile.transpose,
            tile.route_rows,
            config.route == _GROUPED_SIGMOID,
            tile.block_k,
            tile.group_m,
            tile.warps,
            **options,
        )
    return weights, indices


def megagate(
    x: torch.Tensor,
    gate_weight: torch.Tensor,
    correction_bias: torch.Tensor | None = None,
    *,
    profile: str = "dsv4_flash",
    routed_scaling_factor: float | None = None,
    context: MegaGateContext | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the normalized MoE weights and expert indices for one Hygon profile.

    Activations and gate weights are contiguous BF16 tensors. One Triton
    kernel runs on the current stream. A prepared context enables tiled
    cooperative execution and can be captured after warmup.
    """
    if profile not in _PROFILES:
        raise NotImplementedError(f"Unsupported Hygon MegaGate profile: {profile}")
    config = _PROFILES[profile]
    if (
        not torch.version.hip
        or x.device.type != "cuda"
        or x.device != gate_weight.device
        or x.dtype != torch.bfloat16
        or gate_weight.dtype != torch.bfloat16
        or x.ndim != 2
        or x.shape[1] != config.hidden
        or gate_weight.shape != (config.experts, config.hidden)
        or not x.is_contiguous()
        or not gate_weight.is_contiguous()
    ):
        raise ValueError(
            "Expected contiguous BF16 gate tensors on the same Hygon device"
        )
    if config.route == _SOFTMAX:
        if correction_bias is not None:
            raise ValueError("The Qwen MegaGate profiles do not take correction bias")
    elif (
        correction_bias is None
        or correction_bias.device != x.device
        or correction_bias.dtype != torch.float32
        or correction_bias.shape != (config.experts,)
        or not correction_bias.is_contiguous()
    ):
        raise ValueError("Expected contiguous FP32 correction bias on the gate device")
    if x.numel() >= 2**31:
        raise ValueError("MegaGate input exceeds the 32-bit index range")
    scale = config.scale if routed_scaling_factor is None else routed_scaling_factor
    if context is not None and context.profile != profile:
        raise ValueError(
            "MegaGate context profile does not match the requested profile"
        )
    with torch.cuda.device(x.device):
        return _launch(x, gate_weight, correction_bias, config, scale, context)
