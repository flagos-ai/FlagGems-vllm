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

"""Ascend v0/v1/v2 optimized Grouped MatMul, selected by GET_FLAGGEMS_VERSION.

v1 (default on Ascend) enables Ascend ``compile_hint(..., "dot_pad_only_k")``
via a boolean constexpr so Triton's disk cache keys stay deterministic across
processes (preferring FlagTree Ascend TLE, falling back to
``triton.language.extra.cann.extension.compile_hint`` in pure ``triton-ascend``
environments, and degrading cleanly without hints if neither is installed) and
applies CANN runtime ``rtGetL2CacheOffset`` no-allocate weight reads on
Ascend 910B/910C when total weight bytes exceed the device L2 cache capacity
and per-group row count is small (``average_group_m <= BLOCK_M``, or
``<= 2 * BLOCK_M`` on the wide-N panel path).
v0 is standard Triton with persistent AIC-core scheduling, diagonal block
swizzling or weight-major panel traversal, and K-tile rotation. v2 is reserved
and raises NotImplementedError. No weight is prepacked and no framework GEMM
is called.
"""

from __future__ import annotations

import ctypes
import logging
import os
from typing import Optional

import torch
import triton
import triton.language as tl

from flaggems_vllm.runtime import torch_device_fn

logger = logging.getLogger(__name__)

FALLBACK_AIC_CORES = 24
BLOCK_M = 128
BLOCK_N = 256
BLOCK_K = 256

_ASCEND_COMPILE_HINT = None
_COMPILE_HINT_RESOLVED = False
_L2_CACHE_BYTES: dict[int, int] = {}
_L2_NOALLOC_OFFSETS: dict[int, int] = {}
_RT_GET_L2_CACHE_OFFSET = None
_RT_GET_L2_CACHE_OFFSET_RESOLVED = False


def _grouped_matmul_version(default: str = "v1") -> str:
    """Read GET_FLAGGEMS_VERSION; runs before examining tensor inputs."""
    version = os.environ.get("GET_FLAGGEMS_VERSION", default)
    if version == "v2":
        raise NotImplementedError("Grouped MatMul v2 is reserved")
    if version not in ("v0", "v1"):
        raise ValueError("GET_FLAGGEMS_VERSION must be v0, v1 or v2")
    return version


def _storage_byte_range(tensor: torch.Tensor) -> tuple[int, int]:
    """Return half-open ``[start, end)`` device byte span accessed by ``tensor``."""
    if tensor.numel() == 0:
        return (0, 0)
    start = tensor.data_ptr()
    max_offset = sum(
        (size - 1) * stride for size, stride in zip(tensor.shape, tensor.stride())
    )
    return (start, start + (max_offset + 1) * tensor.element_size())


def _tensors_overlap(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a.device != b.device or a.numel() == 0 or b.numel() == 0:
        return False
    a_start, a_end = _storage_byte_range(a)
    b_start, b_end = _storage_byte_range(b)
    return a_start < b_end and b_start < a_end


def _validate_grouped_matmul_inputs(
    x,
    weight,
    group_list,
    group_list_type,
    trans_weight: bool = False,
    out=None,
    *,
    default_version: str = "v1",
):
    """Validate Grouped MatMul arguments and allocate ``out`` when None."""
    version = _grouped_matmul_version(default_version)
    if not isinstance(trans_weight, bool):
        raise TypeError("trans_weight must be a bool")
    if not all(isinstance(t, torch.Tensor) for t in (x, weight, group_list)):
        raise TypeError("x, weight and group_list must be tensors")
    if x.ndim != 2 or weight.ndim != 3 or group_list.ndim != 1:
        expected_w = "Weight[G,N,K]" if trans_weight else "Weight[G,K,N]"
        raise ValueError(f"expected X[M,K], {expected_w}, group_list[G]")
    if weight.device != x.device or group_list.device != x.device:
        raise ValueError("all inputs must be on the same device")
    if x.device.type == "cpu":
        raise NotImplementedError("grouped_matmul needs an accelerator device")
    if x.dtype not in (torch.float16, torch.bfloat16) or weight.dtype != x.dtype:
        raise TypeError("X and Weight must have the same FP16/BF16 dtype")
    if group_list.dtype not in (torch.int32, torch.int64):
        raise TypeError("group_list must be int32 or int64")
    if not all(t.is_contiguous() for t in (x, weight, group_list)):
        raise ValueError("all inputs must be contiguous")
    if group_list_type not in (0, 1):
        raise ValueError("group_list_type must be 0 or 1")
    m, k = x.shape
    if trans_weight:
        groups, n, weight_k = weight.shape
    else:
        groups, weight_k, n = weight.shape
    if weight_k != k or group_list.numel() != groups or (groups == 0 and m != 0):
        raise ValueError("incompatible K, group count or empty-group dimensions")
    if out is None:
        out = torch.empty((m, n), device=x.device, dtype=x.dtype)
    elif (
        not isinstance(out, torch.Tensor)
        or out.shape != (m, n)
        or out.dtype != x.dtype
        or out.device != x.device
        or not out.is_contiguous()
    ):
        raise ValueError("out must be contiguous [M,N], matching input dtype/device")
    else:
        for operand in (x, weight, group_list):
            if _tensors_overlap(out, operand):
                raise ValueError(
                    "out must not share overlapping storage with x, weight, or group_list"
                )
    return version, m, k, n, groups, out


def _ensure_compile_hint():
    """Resolve Ascend compile_hint: prefer TLE, fall back to CANN extension, else None."""
    global _ASCEND_COMPILE_HINT, _COMPILE_HINT_RESOLVED
    if not _COMPILE_HINT_RESOLVED:
        hint = None
        try:
            from triton.experimental.tle.language.dsa.ascend import compile_hint as hint
        except ImportError:
            try:
                from triton.language.extra.cann.extension import compile_hint as hint
            except ImportError:
                hint = None
        _ASCEND_COMPILE_HINT = hint
        _COMPILE_HINT_RESOLVED = True
    return _ASCEND_COMPILE_HINT


def _get_aic_core_num(device_index):
    try:
        cores = torch_device_fn.get_device_limit(device_index)["cube_core_num"]
        if isinstance(cores, int) and not isinstance(cores, bool) and cores > 0:
            return cores
    except (AttributeError, KeyError, TypeError, RuntimeError):
        pass
    try:
        props = triton.runtime.driver.active.utils.get_device_properties(device_index)
        cores = props.get("num_aicore")
        if isinstance(cores, int) and not isinstance(cores, bool) and cores > 0:
            return cores
    except (AttributeError, KeyError, TypeError, RuntimeError):
        pass
    return FALLBACK_AIC_CORES


def _get_l2_cache_bytes(device_index: int) -> int:
    """Return device L2 cache size in bytes when exposed by torch_npu, else 0."""
    cached = _L2_CACHE_BYTES.get(device_index)
    if cached is not None:
        return cached
    size = 0
    try:
        props = torch.npu.get_device_properties(device_index)
        raw = getattr(props, "L2_cache_size", 0)
        if isinstance(raw, int) and not isinstance(raw, bool) and raw > 0:
            size = raw
    except (AttributeError, TypeError, RuntimeError):
        size = 0
    initialized = getattr(getattr(torch, "npu", None), "is_initialized", None)
    if size > 0 or (initialized() if callable(initialized) else True):
        _L2_CACHE_BYTES[device_index] = size
    return size


def _get_l2_noalloc_query():
    """Resolve CANN runtime ``rtGetL2CacheOffset`` once per process."""
    global _RT_GET_L2_CACHE_OFFSET, _RT_GET_L2_CACHE_OFFSET_RESOLVED
    if not _RT_GET_L2_CACHE_OFFSET_RESOLVED:
        query = None
        try:
            query = ctypes.CDLL("libruntime.so").rtGetL2CacheOffset
            query.argtypes = (ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint64))
            query.restype = ctypes.c_uint32
        except (AttributeError, OSError):
            query = None
        _RT_GET_L2_CACHE_OFFSET = query
        _RT_GET_L2_CACHE_OFFSET_RESOLVED = True
    return _RT_GET_L2_CACHE_OFFSET


def _get_l2_noalloc_offset(device_index: int) -> int:
    """Return CANN runtime L2 no-allocate alias offset on Ascend 910B/910C, else 0.

    ``rtGetL2CacheOffset`` expects the CANN logical device index (matching
    ``x.device.index`` even under ``ASCEND_RT_VISIBLE_DEVICES`` remapping),
    not the physical chip ID.
    """
    cached = _L2_NOALLOC_OFFSETS.get(device_index)
    if cached is not None:
        return cached
    initialized = getattr(getattr(torch, "npu", None), "is_initialized", None)
    can_cache = initialized() if callable(initialized) else True
    try:
        props = torch.npu.get_device_properties(device_index)
    except (AttributeError, TypeError, RuntimeError):
        if can_cache:
            _L2_NOALLOC_OFFSETS[device_index] = 0
        return 0
    if not str(getattr(props, "name", "")).startswith(("Ascend910B", "Ascend910_93")):
        _L2_NOALLOC_OFFSETS[device_index] = 0
        return 0
    query = _get_l2_noalloc_query()
    if query is None:
        _L2_NOALLOC_OFFSETS[device_index] = 0
        return 0
    offset = ctypes.c_uint64()
    rc = query(device_index, ctypes.byref(offset))
    value = offset.value if rc == 0 and offset.value > 0 else 0
    if value > 0 or can_cache:
        _L2_NOALLOC_OFFSETS[device_index] = value
    return value


@triton.jit
def _block_indexer(
    tile_idx,
    num_m_tiles,
    num_n_tiles: tl.constexpr,
    BLOCK_THRESHOLD: tl.constexpr,
):
    if BLOCK_THRESHOLD == 1:
        return tile_idx % num_m_tiles, tile_idx // num_m_tiles
    if num_m_tiles == 1:
        tile_m = tile_idx * 0
        tile_n = tile_idx
    else:
        threshold_n: tl.constexpr = BLOCK_THRESHOLD * num_n_tiles
        full_panel_tasks = num_m_tiles * num_n_tiles // threshold_n * threshold_n
        panel_m = (
            BLOCK_THRESHOLD
            if tile_idx < full_panel_tasks
            else num_m_tiles % BLOCK_THRESHOLD
        )
        square_tasks = panel_m * BLOCK_THRESHOLD
        in_strip = tile_idx % threshold_n
        local_tile = in_strip % square_tasks
        tile_m = local_tile % panel_m + tile_idx // threshold_n * BLOCK_THRESHOLD

        full_cols = panel_m * num_n_tiles // square_tasks * square_tasks
        panel_n = (
            BLOCK_THRESHOLD if in_strip < full_cols else num_n_tiles % BLOCK_THRESHOLD
        )
        x, y = panel_m, panel_n
        while y != 0:
            x, y = y, x % y
        lcm = panel_m * panel_n // x
        tile_n = (
            local_tile + local_tile // lcm
        ) % panel_n + in_strip // square_tasks * BLOCK_THRESHOLD
    return tile_m, tile_n


@triton.jit
def _grouped_matmul_core(
    A,
    B,
    C,
    group_list,
    GROUPS: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    GROUP_LIST_TYPE: tl.constexpr,
    TRANS_B: tl.constexpr,
    USE_PANEL: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_THRESHOLD: tl.constexpr,
    PANEL_M: tl.constexpr,
    USE_COMPILE_HINT: tl.constexpr,
    B_L2_OFFSET: tl.constexpr = 0,
):
    total_cores = tl.num_programs(0)
    core_idx = tl.program_id(0)
    num_n_tiles: tl.constexpr = (N + BLOCK_N - 1) // BLOCK_N
    num_k_tiles: tl.constexpr = (K + BLOCK_K - 1) // BLOCK_K
    even_k: tl.constexpr = (K % BLOCK_K) == 0
    even_n: tl.constexpr = (N % BLOCK_N) == 0
    panel_tasks: tl.constexpr = PANEL_M * num_n_tiles

    offsets_k = tl.arange(0, BLOCK_K).to(tl.int64)
    b_ptr = tl.cast(tl.cast(B, tl.uint64) + B_L2_OFFSET, B.dtype) if B_L2_OFFSET else B
    last_count = 0
    group_start = 0
    group_end = 0

    for group_idx in range(GROUPS):
        cur_val = tl.load(group_list + group_idx).to(tl.int32)
        group_m = cur_val - group_end if GROUP_LIST_TYPE == 0 else cur_val
        group_end = group_start + group_m
        if group_m > 0:
            num_m_tiles = tl.cdiv(group_m, BLOCK_M)
            current_count = last_count + num_m_tiles * num_n_tiles
            current_block = (
                core_idx if core_idx >= last_count else core_idx + total_cores
            )
            group_base = group_idx.to(tl.int64) * K * N

            for block_idx in range(current_block, current_count, total_cores):
                local_tile = block_idx - last_count
                if USE_PANEL:
                    panel_start_m = (local_tile // panel_tasks) * PANEL_M
                    rem_m = num_m_tiles - panel_start_m
                    panel_m = PANEL_M if rem_m >= PANEL_M else rem_m
                    tile_in_panel = local_tile % panel_tasks
                    tile_m = panel_start_m + tile_in_panel % panel_m
                    tile_n = tile_in_panel // panel_m
                else:
                    tile_m, tile_n = _block_indexer(
                        local_tile, num_m_tiles, num_n_tiles, BLOCK_THRESHOLD
                    )

                offsets_m = (group_start + tile_m * BLOCK_M + tl.arange(0, BLOCK_M)).to(
                    tl.int64
                )
                offsets_n = tile_n * BLOCK_N + tl.arange(0, BLOCK_N)
                mask_m = offsets_m < group_end
                a_base = A + offsets_m[:, None] * K + offsets_k[None, :]
                if TRANS_B:
                    b_base = (
                        b_ptr
                        + group_base
                        + offsets_n.to(tl.int64)[:, None] * K
                        + offsets_k[None, :]
                    )
                else:
                    b_base = (
                        b_ptr + group_base + offsets_k[:, None] * N + offsets_n[None, :]
                    )
                acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

                for k_idx in tl.range(num_k_tiles):
                    rotated_k = ((k_idx + tile_m + tile_n) % num_k_tiles).to(tl.int64)
                    a_ptrs = a_base + rotated_k * BLOCK_K
                    if TRANS_B:
                        b_ptrs = b_base + rotated_k * BLOCK_K
                    else:
                        b_ptrs = b_base + rotated_k * BLOCK_K * N
                    if even_k:
                        a = tl.load(a_ptrs, mask=mask_m[:, None], other=0.0)
                        if even_n:
                            b = tl.load(b_ptrs)
                        elif TRANS_B:
                            b = tl.load(
                                b_ptrs, mask=(offsets_n < N)[:, None], other=0.0
                            )
                        else:
                            b = tl.load(
                                b_ptrs, mask=(offsets_n < N)[None, :], other=0.0
                            )
                    else:
                        mask_k = offsets_k < K - rotated_k * BLOCK_K
                        a = tl.load(
                            a_ptrs,
                            mask=mask_m[:, None] & mask_k[None, :],
                            other=0.0,
                        )
                        if TRANS_B:
                            if even_n:
                                b = tl.load(b_ptrs, mask=mask_k[None, :], other=0.0)
                            else:
                                b = tl.load(
                                    b_ptrs,
                                    mask=(offsets_n < N)[:, None] & mask_k[None, :],
                                    other=0.0,
                                )
                        else:
                            if even_n:
                                b = tl.load(b_ptrs, mask=mask_k[:, None], other=0.0)
                            else:
                                b = tl.load(
                                    b_ptrs,
                                    mask=mask_k[:, None] & (offsets_n < N)[None, :],
                                    other=0.0,
                                )
                    if USE_COMPILE_HINT:
                        _ASCEND_COMPILE_HINT(a, "dot_pad_only_k")
                        _ASCEND_COMPILE_HINT(b, "dot_pad_only_k")
                    if TRANS_B:
                        acc = tl.dot(a, tl.trans(b), acc)
                    else:
                        acc = tl.dot(a, b, acc)

                out_ptrs = C + offsets_m[:, None] * N + offsets_n[None, :]
                out_mask = (
                    mask_m[:, None]
                    if even_n
                    else mask_m[:, None] & (offsets_n < N)[None, :]
                )
                tl.store(out_ptrs, acc.to(C.dtype.element_ty), mask=out_mask)
            last_count = current_count % total_cores
        group_start = group_end


@triton.jit
def _grouped_matmul_nd_kernel(
    A,
    B,
    C,
    group_list,
    GROUPS: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    GROUP_LIST_TYPE: tl.constexpr,
    TRANS_B: tl.constexpr = False,
    BLOCK_M: tl.constexpr = 128,
    BLOCK_N: tl.constexpr = 256,
    BLOCK_K: tl.constexpr = 256,
    BLOCK_THRESHOLD: tl.constexpr = 8,
    USE_COMPILE_HINT: tl.constexpr = False,
    B_L2_OFFSET: tl.constexpr = 0,
):
    _grouped_matmul_core(
        A,
        B,
        C,
        group_list,
        GROUPS=GROUPS,
        N=N,
        K=K,
        GROUP_LIST_TYPE=GROUP_LIST_TYPE,
        TRANS_B=TRANS_B,
        USE_PANEL=False,
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        BLOCK_K=BLOCK_K,
        BLOCK_THRESHOLD=BLOCK_THRESHOLD,
        PANEL_M=4,
        USE_COMPILE_HINT=USE_COMPILE_HINT,
        B_L2_OFFSET=B_L2_OFFSET,
    )


@triton.jit
def _grouped_matmul_panel_kernel(
    A,
    B,
    C,
    group_list,
    GROUPS: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    GROUP_LIST_TYPE: tl.constexpr,
    PANEL_M: tl.constexpr = 4,
    BLOCK_M: tl.constexpr = 128,
    BLOCK_N: tl.constexpr = 256,
    BLOCK_K: tl.constexpr = 256,
    USE_COMPILE_HINT: tl.constexpr = False,
    B_L2_OFFSET: tl.constexpr = 0,
):
    _grouped_matmul_core(
        A,
        B,
        C,
        group_list,
        GROUPS=GROUPS,
        N=N,
        K=K,
        GROUP_LIST_TYPE=GROUP_LIST_TYPE,
        TRANS_B=False,
        USE_PANEL=True,
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        BLOCK_K=BLOCK_K,
        BLOCK_THRESHOLD=1,
        PANEL_M=PANEL_M,
        USE_COMPILE_HINT=USE_COMPILE_HINT,
        B_L2_OFFSET=B_L2_OFFSET,
    )


def grouped_matmul(
    x: torch.Tensor,
    weight: torch.Tensor,
    group_list: torch.Tensor,
    group_list_type: int = 0,
    trans_weight: bool = False,
    *,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Compute each ``Y_i = X_i @ W_i`` (or ``X_i @ W_i^T``) on Ascend.

    FP16/BF16 inputs with FP32 accumulation. ``weight`` is contiguous
    ``[G, K, N]`` when ``trans_weight=False`` or ``[G, N, K]`` when
    ``trans_weight=True``. ``group_list`` is int32 or int64 with one entry per
    group: ``group_list_type == 0`` holds cumulative row boundaries (the last
    one is M), ``1`` holds per-group row counts. Returns a contiguous ``[M, N]``
    tensor, or ``out`` (which must not share overlapping storage with ``x``,
    ``weight``, or ``group_list``).
    """
    logger.debug("GEMS_ASCEND GROUPED_MATMUL")
    version, m, k, n, groups, out = _validate_grouped_matmul_inputs(
        x,
        weight,
        group_list,
        group_list_type,
        trans_weight=trans_weight,
        out=out,
        default_version="v1",
    )
    use_compile_hint = version == "v1" and _ensure_compile_hint() is not None
    if m == 0 or n == 0:
        return out
    if k == 0:
        out.zero_()
        return out

    average_group_m = (m + groups - 1) // groups
    use_weight_major_panel = (
        average_group_m > BLOCK_M and n > 2 * k and not trans_weight
    )
    block_threshold = 1 if average_group_m < BLOCK_M // 2 else 8

    with torch_device_fn.device(x.device):
        device_index = (
            x.device.index
            if x.device.index is not None
            else torch_device_fn.current_device()
        )
        num_cores = _get_aic_core_num(device_index)
        l2_bytes = _get_l2_cache_bytes(device_index) if version == "v1" else 0
        max_noalloc_m = 2 * BLOCK_M if use_weight_major_panel else BLOCK_M
        b_l2_offset = (
            _get_l2_noalloc_offset(device_index)
            if (
                version == "v1"
                and average_group_m <= max_noalloc_m
                and l2_bytes > 0
                and weight.numel() * weight.element_size() > l2_bytes
            )
            else 0
        )
        if use_weight_major_panel:
            _grouped_matmul_panel_kernel[(num_cores,)](
                x,
                weight,
                out,
                group_list,
                GROUPS=groups,
                N=n,
                K=k,
                GROUP_LIST_TYPE=group_list_type,
                PANEL_M=4,
                BLOCK_M=BLOCK_M,
                BLOCK_N=BLOCK_N,
                BLOCK_K=BLOCK_K,
                USE_COMPILE_HINT=use_compile_hint,
                B_L2_OFFSET=b_l2_offset,
                multibuffer=True,
                unit_flag=True,
                sync_solver=False,
            )
        else:
            _grouped_matmul_nd_kernel[(num_cores,)](
                x,
                weight,
                out,
                group_list,
                GROUPS=groups,
                N=n,
                K=k,
                GROUP_LIST_TYPE=group_list_type,
                TRANS_B=trans_weight,
                BLOCK_M=BLOCK_M,
                BLOCK_N=BLOCK_N,
                BLOCK_K=BLOCK_K,
                BLOCK_THRESHOLD=block_threshold,
                USE_COMPILE_HINT=use_compile_hint,
                B_L2_OFFSET=b_l2_offset,
                multibuffer=True,
                unit_flag=True,
                sync_solver=False,
            )
    return out


__all__ = ["grouped_matmul"]
