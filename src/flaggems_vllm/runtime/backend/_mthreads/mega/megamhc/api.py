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

"""DeepSeek-V4-Flash Normal BF16 MegaMHC dispatch for Moore Threads MP31."""

from __future__ import annotations

import ctypes
import os
from dataclasses import dataclass, field
from functools import lru_cache, partial
from pathlib import Path
from typing import Callable, Tuple

import torch

_HIDDEN = 4096
_STREAMS = 4
_HEADS = 24
_NUMERICS = (1e-6, 1e-6, 1e-6, 2.0, 1e-6)
_ATOMIC_CONFIG = {1: (8, 2), 2: (8, 4), 4: (8, 8), 8: (4, 8), 16: (2, 8)}
_WARP_HEAD_TOKENS = (24, 32, 40, 48, 56, 64)
_FIXED_SPLITS = {128: 32, 256: 16}
_EAGER_TOKENS = (1028, 2048, 3076, 3805, 4100, 12991, 13005, 13021, 16384)
_GRAPH_TOKENS = (*_ATOMIC_CONFIG, *range(24, 257, 8), *range(272, 513, 16))
_SUPPORTED_TOKENS = frozenset((*_GRAPH_TOKENS, *_EAGER_TOKENS))

_RANGE_GEOMETRY = {
    232: (64, 16),
    240: (64, 16),
    248: (64, 16),
    272: (32, 13),
    288: (32, 13),
    304: (32, 12),
    320: (32, 11),
    496: (32, 7),
    512: (32, 7),
    1028: (32, 3),
    2048: (32, 3),
    3076: (64, 2),
    3805: (64, 2),
    4100: (32, 3),
}
_UPPER_TOKENS = (12991, 13005, 13021, 16384)
_ABI_MARKERS = {
    2048: "cohort16_2048_native_bf16_version",
    12991: "upper_prefetch_x_version",
    13005: "upper_prefetch_x_version",
    13021: "eager13021_native_bf16_pack_version",
    16384: "upper_prefetch_x_version",
}
_GRID_MARKERS = {
    104: "graph104_120_k128_ctas",
    120: "graph104_120_k128_ctas",
    272: "graph272_288_split_major_ctas",
    288: "graph272_288_split_major_ctas",
    304: "graph304_s12_ctas",
    464: "graph464_split_major_ctas",
    1028: "eager1028_ctas",
    3076: "eager3076_ctas",
    3805: "hetero3805_ctas",
    4100: "cohort11_4100_ctas",
}
_RESIDENT_SLOTS = {2048: 32, 4100: 33}
_FIXED_LIB = "FLAGGEMS_MTHREADS_MEGAMHC_FIXED_LIB"
_RANGE_LIB = "FLAGGEMS_MTHREADS_MEGAMHC_RANGE_LIB"
_LAUNCH_POINTERS = (ctypes.c_void_p,) * 16

TensorTuple = Tuple[torch.Tensor, ...]
MegaMHCOutputs = Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]


@dataclass(eq=False)
class MegaMHCContext:
    """A launch prepared for one token bucket, MUSA stream and model binding."""

    tokens: int
    device: torch.device
    _stream: int
    _static: TensorTuple
    _static_pointers: tuple[int, ...]
    _kernel: Callable
    _scratch: TensorTuple
    _native: bool
    _failed: bool = field(init=False, default=False)


@lru_cache(maxsize=None)
def _load_library(path: str) -> ctypes.CDLL:
    return ctypes.CDLL(path)


def _native_library(env: str) -> ctypes.CDLL:
    path = os.environ.get(env)
    if not path:
        raise NotImplementedError(
            f"MP31 MegaMHC requires {env} to name its MUSA library"
        )
    try:
        return _load_library(str(Path(path).resolve(strict=True)))
    except OSError as exc:
        raise NotImplementedError(
            f"Cannot load the MP31 MegaMHC library in {env}"
        ) from exc


def _symbol(library: ctypes.CDLL, suffix: str, *argtypes) -> Callable:
    name = f"zhiyuan_megamhc_{suffix}"
    try:
        function = getattr(library, name)
    except AttributeError as exc:
        raise NotImplementedError(
            f"Incompatible MP31 MegaMHC library: missing {name}"
        ) from exc
    function.argtypes = argtypes
    function.restype = ctypes.c_int
    return function


def _prepare_fixed(tokens: int) -> tuple[Callable, int, int]:
    library = _native_library(_FIXED_LIB)
    optimized = _symbol(library, "tile_cooperative_t256_optimized")
    if optimized() != 1:
        raise NotImplementedError("MP31 MegaMHC requires the compact BF16x8 library")
    admit = _symbol(
        library,
        "tile_cooperative_admission",
        ctypes.c_int,
        *((ctypes.POINTER(ctypes.c_int),) * 3),
    )
    launch = _symbol(
        library, "tile_cooperative_launch", ctypes.c_int, *_LAUNCH_POINTERS
    )
    active, mps, grid = (ctypes.c_int() for _ in range(3))
    status = admit(tokens, ctypes.byref(active), ctypes.byref(mps), ctypes.byref(grid))
    tiles, splits = tokens // 64, _FIXED_SPLITS[tokens]
    if (
        status
        or min(active.value, mps.value) <= 0
        or grid.value != tiles * splits
        or grid.value > active.value * mps.value
    ):
        raise NotImplementedError(
            f"MP31 MegaMHC T={tokens} launch not admitted "
            f"(status {status}, grid {grid.value}, {active.value} blocks/MP, {mps.value} MPs)"
        )
    return partial(launch, tokens), splits, tiles


def _prepare_range(tokens: int) -> tuple[Callable, int, int]:
    library = _native_library(_RANGE_LIB)
    admit = _symbol(
        library,
        "range_admission",
        ctypes.c_int,
        *((ctypes.POINTER(ctypes.c_int),) * 5),
    )
    launch = _symbol(
        library,
        "range_launch",
        ctypes.c_int,
        ctypes.c_int,
        *_LAUNCH_POINTERS,
    )
    upper = tokens in _UPPER_TOKENS
    rows, splits = (
        (32, 2)
        if upper
        else _RANGE_GEOMETRY.get(tokens, (32, 16 if tokens <= 256 else 8))
    )
    tiles = (tokens + rows - 1) // rows
    if (
        tokens in _ABI_MARKERS
        and _symbol(library, f"range_{_ABI_MARKERS[tokens]}")() != 1
    ):
        raise NotImplementedError(f"Incompatible MP31 MegaMHC T={tokens} library ABI")
    active, mps, admitted_slots, admitted_rows, admitted_splits = (
        ctypes.c_int() for _ in range(5)
    )
    status = admit(
        tokens,
        ctypes.byref(active),
        ctypes.byref(mps),
        ctypes.byref(admitted_slots),
        ctypes.byref(admitted_rows),
        ctypes.byref(admitted_splits),
    )
    capacity = active.value * mps.value
    slots = (
        min(tiles, (capacity - 1) // splits)
        if upper
        else _RESIDENT_SLOTS.get(tokens, tiles)
    )
    # T=3805's final partial tile is projected with a single CTA.
    grid = slots * splits - int(tokens == 3805)
    if (
        tokens in _GRID_MARKERS
        and _symbol(library, f"range_{_GRID_MARKERS[tokens]}")() != grid
    ):
        raise NotImplementedError(f"Incompatible MP31 MegaMHC T={tokens} library grid")
    if (
        status
        or min(active.value, mps.value, slots) <= 0
        or (admitted_slots.value, admitted_rows.value, admitted_splits.value)
        != (slots, rows, splits)
        or grid >= capacity
    ):
        raise NotImplementedError(
            f"MP31 MegaMHC T={tokens} launch not admitted "
            f"(status {status}, grid {grid}, {active.value} blocks/MP, {mps.value} MPs)"
        )
    return partial(launch, tokens, slots), splits, tiles


def _prepare_small(tokens: int) -> Callable:
    try:
        if tokens in _ATOMIC_CONFIG:
            from flaggems_vllm.runtime.backend._mthreads.mega.megamhc.t1_atomic_accum_fast_tail import (
                atomic_accum_fast_tail_kernel,
            )

            splits, heads = _ATOMIC_CONFIG[tokens]
            return atomic_accum_fast_tail_kernel(
                tokens,
                splits=splits,
                heads_per_cta=heads,
            )
        from flaggems_vllm.runtime.backend._mthreads.mega.megamhc.token_warp_heads import (
            token_warp_heads_kernel,
        )

        return token_warp_heads_kernel()
    except ImportError as exc:
        raise NotImplementedError(
            "MP31 MegaMHC small-token kernels require the TileLang MUSA runtime"
        ) from exc


def _validate_tensor(
    name: str,
    tensor: torch.Tensor,
    device: torch.device,
    shape: tuple[int, ...],
    dtype: torch.dtype,
) -> None:
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"MegaMHC {name} must be a torch.Tensor")
    if (
        tensor.device != device
        or tensor.shape != shape
        or tensor.dtype != dtype
        or tensor.layout != torch.strided
        or tensor.requires_grad
        or not tensor.is_contiguous()
        or tensor.is_neg()
        or tensor.data_ptr() % 16
    ):
        raise NotImplementedError(
            f"MegaMHC {name} requires contiguous, 16-byte aligned {dtype} "
            f"with shape {shape} on {device} and without gradients"
        )


def _validate_inputs(inputs: TensorTuple, tokens: int, device: torch.device) -> None:
    bf16, fp32 = torch.bfloat16, torch.float32
    specs = (
        ("x", (tokens, _HIDDEN), bf16),
        ("residual", (tokens, _STREAMS, _HIDDEN), bf16),
        ("post_layer_mix", (tokens, _STREAMS, 1), fp32),
        ("comb_res_mix", (tokens, _STREAMS, _STREAMS), fp32),
        ("fn", (_HEADS, _STREAMS * _HIDDEN), fp32),
        ("hc_scale", (3,), fp32),
        ("hc_base", (_HEADS,), fp32),
        ("norm_weight", (_HIDDEN,), bf16),
    )
    for tensor, (name, shape, dtype) in zip(inputs, specs):
        _validate_tensor(name, tensor, device, shape, dtype)


def create_mega_mhc_context(
    x: torch.Tensor,
    residual: torch.Tensor,
    post_layer_mix: torch.Tensor,
    comb_res_mix: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    norm_weight: torch.Tensor,
) -> MegaMHCContext:
    """Prepare one exact token bucket on its executing stream outside capture.

    The last four tensors are retained as the model binding. Prepare a separate
    context for each bucket, model binding or in-flight MUSA stream and keep it
    alive through graph replays.
    """
    if not isinstance(x, torch.Tensor):
        raise TypeError("MegaMHC x must be a torch.Tensor")
    device = x.device
    if device.type != "musa" or not hasattr(torch, "musa"):
        raise NotImplementedError("MP31 MegaMHC requires MUSA tensors")
    if x.ndim != 2 or x.shape[0] not in _SUPPORTED_TOKENS:
        raise NotImplementedError("Unsupported MP31 MegaMHC input shape")
    tokens = x.shape[0]
    inputs = (
        x,
        residual,
        post_layer_mix,
        comb_res_mix,
        fn,
        hc_scale,
        hc_base,
        norm_weight,
    )
    _validate_inputs(inputs, tokens, device)
    with torch.musa.device(device):
        if torch.musa.get_device_capability(device) != (3, 1):
            raise NotImplementedError("MThreads MegaMHC requires the MP31 architecture")
        is_capturing = getattr(torch.musa, "is_current_stream_capturing", None)
        if is_capturing is not None and is_capturing():
            raise RuntimeError("Prepare the MegaMHC context before MUSA Graph capture")
        stream = torch.musa.current_stream(device).musa_stream
        native = tokens not in _ATOMIC_CONFIG and tokens not in _WARP_HEAD_TOKENS
        if native:
            prepare = _prepare_fixed if tokens in _FIXED_SPLITS else _prepare_range
            kernel, splits, tiles = prepare(tokens)
            scratch = (
                torch.empty(
                    (splits, tokens, _HEADS), dtype=torch.float32, device=device
                ),
                torch.empty((splits, tokens), dtype=torch.float32, device=device),
                torch.zeros(tiles, dtype=torch.int32, device=device),
            )
        else:
            kernel = _prepare_small(tokens)
            scratch = (
                (
                    torch.zeros(tokens * _HEADS, dtype=torch.float32, device=device),
                    torch.zeros(tokens, dtype=torch.float32, device=device),
                    torch.zeros(tokens, dtype=torch.int32, device=device),
                )
                if tokens in _ATOMIC_CONFIG
                else ()
            )
    return MegaMHCContext(
        tokens,
        device,
        stream,
        inputs[4:],
        tuple(t.data_ptr() for t in inputs[4:]),
        kernel,
        scratch,
        native,
    )


def _span(tensor: torch.Tensor) -> tuple[int, int]:
    start = tensor.data_ptr()
    return start, start + tensor.numel() * tensor.element_size()


def _check_outputs(
    out: MegaMHCOutputs, inputs: TensorTuple, context: MegaMHCContext
) -> None:
    if not isinstance(out, tuple) or len(out) != 4:
        raise ValueError("MegaMHC out must be a four-tensor tuple")
    protected = [_span(tensor) for tensor in (*inputs, *context._scratch)]
    for index, (tensor, template) in enumerate(
        zip(out, (inputs[1], inputs[2], inputs[3], inputs[0]))
    ):
        _validate_tensor(
            f"out[{index}]", tensor, context.device, template.shape, template.dtype
        )
        start, end = _span(tensor)
        if any(
            start < protected_end and end > protected_start
            for protected_start, protected_end in protected
        ):
            raise ValueError(
                "MegaMHC out must not overlap inputs, workspace or other outputs"
            )
        protected.append((start, end))


def mega_mhc(
    x: torch.Tensor,
    residual: torch.Tensor,
    post_layer_mix: torch.Tensor,
    comb_res_mix: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rms_eps: float = 1e-6,
    hc_pre_eps: float = 1e-6,
    hc_sinkhorn_eps: float = 1e-6,
    hc_post_mult_value: float = 2.0,
    sinkhorn_repeat: int = 20,
    n_splits: int = 1,
    tile_n: int = 1,
    norm_weight: torch.Tensor | None = None,
    norm_eps: float = 1e-6,
    *,
    context: MegaMHCContext,
    out: MegaMHCOutputs | None = None,
) -> MegaMHCOutputs:
    """Enqueue one fused kernel and return residual, post mix, comb mix and BF16 y.

    Combination weights use vLLM's stored-transposed [source, destination]
    convention. The token bucket, model tensors and MUSA stream must match the
    prepared context.
    """
    numerics = (rms_eps, hc_pre_eps, hc_sinkhorn_eps, hc_post_mult_value, norm_eps)
    launch_settings = (sinkhorn_repeat, n_splits, tile_n)
    if (
        not all(type(value) in (float, int) for value in numerics)
        or numerics != _NUMERICS
        or not all(type(value) is int for value in launch_settings)
        or launch_settings != (20, 1, 1)
        or norm_weight is None
    ):
        raise NotImplementedError("Unsupported MP31 MegaMHC numerical profile")
    if not isinstance(context, MegaMHCContext):
        raise TypeError("MegaMHC requires a MThreads context")
    if context._failed:
        raise RuntimeError("Prepare a new MegaMHC context after a failed launch")
    inputs = (
        x,
        residual,
        post_layer_mix,
        comb_res_mix,
        fn,
        hc_scale,
        hc_base,
        norm_weight,
    )
    _validate_inputs(inputs, context.tokens, context.device)
    if any(
        tensor is not bound or tensor.data_ptr() != ptr
        for tensor, bound, ptr in zip(
            inputs[4:], context._static, context._static_pointers
        )
    ):
        raise ValueError("MegaMHC static tensors must match the context binding")
    stream = torch.musa.current_stream()
    if stream.device != context.device or stream.musa_stream != context._stream:
        raise ValueError("MegaMHC context belongs to a different MUSA device or stream")
    if out is None:
        out = tuple(torch.empty_like(inputs[index]) for index in (1, 2, 3, 0))
    else:
        _check_outputs(out, inputs, context)
    try:
        if context._native:
            status = context._kernel(
                *(tensor.data_ptr() for tensor in (*inputs, *out, *context._scratch)),
                context._stream,
            )
            if status:
                raise RuntimeError(
                    f"MP31 MegaMHC launch failed with MUSA status {status}"
                )
        else:
            context._kernel(
                *inputs[:4],
                fn.view(_HEADS, _STREAMS, _HIDDEN),
                *inputs[5:],
                *context._scratch,
                *out,
                *_NUMERICS,
            )
    except BaseException:
        context._failed = True
        raise
    return out


__all__ = ["create_mega_mhc_context", "mega_mhc"]
