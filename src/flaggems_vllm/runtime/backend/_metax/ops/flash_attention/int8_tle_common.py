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

"""Shared MetaX CommonIR TLE capability probes, layouts, and workspace pool for FA2 INT8."""

import functools
import math
import threading
from collections import OrderedDict
from typing import Optional

import torch
import triton

try:
    import triton.experimental.tle.language as tle
except ImportError:  # pragma: no cover - non-FlagTree Triton builds
    tle = None

LOG2E = 1.4426950408889634
MAX_WORKSPACE_BYTES = 256 * 1024 * 1024
# Device-side threshold above which kernels switch from 1x INT8 PV to 2x 14-bit
# INT8 PV to bound worst-case probability quantization error under large V scales.
SAFE_1X_PV_VSCALE_LIMIT = 0.08

_METAX_TLE_PRIMITIVES = (
    "gpu.alloc",
    "gpu.async_commit_group",
    "gpu.async_wait_group",
    "gpu.copy",
    "gpu.set_layout",
    "gpu.metax.barrier",
    "gpu.metax.barrier_shared",
)

_DTYPE_ITEMSIZE = {
    torch.uint8: 1,
    torch.int8: 1,
    torch.float16: 2,
    torch.bfloat16: 2,
    torch.int32: 4,
    torch.float32: 4,
    torch.int64: 8,
    torch.float64: 8,
}

_MAX_POOLED_STREAMS = 16
_MAX_VIEW_CACHE = 256
_WORKSPACE_LOCK = threading.Lock()
_WORKSPACE_POOL: OrderedDict[tuple[int, int], torch.Tensor] = OrderedDict()
_WORKSPACE_POOL_BYTES = 0
_VIEW_CACHE: OrderedDict[
    tuple[int, int, tuple[tuple[tuple[int, ...], torch.dtype], ...]],
    tuple[int, tuple[torch.Tensor, ...]],
] = OrderedDict()

try:
    _GET_RAW_STREAM = torch._C._cuda_getCurrentRawStream
except AttributeError:
    _GET_RAW_STREAM = None


def device_index_of(tensor: torch.Tensor) -> int:
    index = tensor.device.index
    return torch.cuda.current_device() if index is None else index


@functools.lru_cache(maxsize=None)
def is_supported_metax_device(device_index: int) -> bool:
    return torch.cuda.get_device_capability(device_index) == (8, 0)


@functools.lru_cache(maxsize=None)
def get_num_sms(device_index: int) -> int:
    return int(torch.cuda.get_device_properties(device_index).multi_processor_count)


@functools.lru_cache(maxsize=1)
def has_metax_commonir_tle() -> bool:
    """Return True when FlagTree MetaX CommonIR TLE primitives are available."""
    if tle is None:
        return False
    try:
        import triton._common_ir as common_ir
        import triton.experimental.tle as tle_api

        if not common_ir.ENABLED:
            return False
        if not tle_api.is_tle_supported(_METAX_TLE_PRIMITIVES):
            return False
        _ = (
            tle.gpu.distributed_linear_layout,
            tle.gpu.swizzled_shared_layout,
            tle.gpu.metax.DotOperandEncoding,
            tle.gpu.metax.MmaEncoding,
        )
        return True
    except (ImportError, AttributeError, RuntimeError):
        return False


@functools.lru_cache(maxsize=1)
def has_metax_iglp() -> bool:
    """Return True when tle.gpu.metax.iglp scheduling hint is available."""
    if tle is None:
        return False
    try:
        return tle.gpu.metax.iglp is not None
    except AttributeError:
        return False


@functools.lru_cache(maxsize=1)
def has_metax_sched_tle() -> bool:
    """Return True when both iglp and sched_bound MetaX TLE hints are available."""
    if tle is None:
        return False
    try:
        return tle.gpu.metax.iglp is not None and tle.gpu.metax.sched_bound is not None
    except AttributeError:
        return False


def _hook_empty(hook: object) -> bool:
    if hook is None:
        return True
    try:
        return not hook.calls
    except AttributeError:
        return False


def fast_launch_allowed() -> bool:
    try:
        runtime = triton.knobs.runtime
        return _hook_empty(runtime.launch_enter_hook) and _hook_empty(
            runtime.launch_exit_hook
        )
    except AttributeError:
        return True


_FOUR_GIB = 1 << 32


def cpasync_scenario(*tensors: Optional[torch.Tensor], base: str = "") -> str:
    """Return MetaX scenario string, appending noaddropt if any tensor exceeds 4 GiB."""
    for tensor in tensors:
        if tensor is None:
            continue
        numel = tensor.numel()
        if numel == 0:
            continue
        elem_size = _DTYPE_ITEMSIZE.get(tensor.dtype)
        if elem_size is None:
            elem_size = tensor.element_size()
        if tensor.is_contiguous():
            if numel * elem_size > _FOUR_GIB:
                return f"{base};noaddropt" if base else "noaddropt"
            continue
        last_element = 0
        for size, stride in zip(tensor.shape, tensor.stride()):
            last_element += (size - 1) * stride
        if (last_element + 1) * elem_size > _FOUR_GIB:
            return f"{base};noaddropt" if base else "noaddropt"
    return base


def _is_stream_capturing() -> bool:
    try:
        return bool(torch.cuda.is_current_stream_capturing())
    except (AttributeError, RuntimeError):
        return False


def _current_stream_ptr(dev_idx: int) -> int:
    if _GET_RAW_STREAM is not None:
        return int(_GET_RAW_STREAM(dev_idx))
    return int(torch.cuda.current_stream(dev_idx).cuda_stream)


def _evict_views_for_pool(pool_key: tuple[int, int]) -> None:
    stale = [k for k in _VIEW_CACHE if k[0] == pool_key[0] and k[1] == pool_key[1]]
    for k in stale:
        del _VIEW_CACHE[k]


def _lookup_cached_views(
    dev_idx: int,
    stream_ptr: int,
    specs: tuple[tuple[tuple[int, ...], torch.dtype], ...],
) -> Optional[tuple[torch.Tensor, ...]]:
    pool_key = (dev_idx, stream_ptr)
    vkey = (dev_idx, stream_ptr, specs)
    with _WORKSPACE_LOCK:
        cached = _VIEW_CACHE.get(vkey)
        if cached is None:
            return None
        existing = _WORKSPACE_POOL.get(pool_key)
        if existing is None or existing.data_ptr() != cached[0]:
            del _VIEW_CACHE[vkey]
            return None
        _VIEW_CACHE.move_to_end(vkey)
        _WORKSPACE_POOL.move_to_end(pool_key)
        return cached[1]


def clear_int8_workspace_pool() -> None:
    """Release all cached per-stream INT8 workspace buffers."""
    global _WORKSPACE_POOL_BYTES
    with _WORKSPACE_LOCK:
        _WORKSPACE_POOL.clear()
        _VIEW_CACHE.clear()
        _WORKSPACE_POOL_BYTES = 0


def get_int8_workspace(device: torch.device, num_bytes: int) -> Optional[torch.Tensor]:
    """Return a 1D uint8 workspace buffer of num_bytes, or None if over cap.

    During CUDA Graph capture, allocates a fresh graph-private buffer without
    reading or mutating the stream pool.
    """
    global _WORKSPACE_POOL_BYTES
    if num_bytes <= 0:
        return torch.empty((0,), dtype=torch.uint8, device=device)
    if num_bytes > MAX_WORKSPACE_BYTES:
        return None
    aligned = (num_bytes + 255) & ~255
    if _is_stream_capturing():
        return torch.empty((aligned,), dtype=torch.uint8, device=device)[:num_bytes]

    dev_idx = device.index
    if dev_idx is None:
        dev_idx = torch.cuda.current_device()
    stream_ptr = _current_stream_ptr(dev_idx)
    key = (dev_idx, stream_ptr)

    with _WORKSPACE_LOCK:
        existing = _WORKSPACE_POOL.get(key)
        if existing is not None and existing.numel() >= num_bytes:
            _WORKSPACE_POOL.move_to_end(key)
            return existing[:num_bytes]

        alloc_bytes = min(MAX_WORKSPACE_BYTES, (aligned + 4095) & ~4095)
        if existing is not None:
            _WORKSPACE_POOL_BYTES -= existing.numel()
            del _WORKSPACE_POOL[key]
            _evict_views_for_pool(key)

        while _WORKSPACE_POOL and (
            len(_WORKSPACE_POOL) >= _MAX_POOLED_STREAMS
            or _WORKSPACE_POOL_BYTES + alloc_bytes > MAX_WORKSPACE_BYTES
        ):
            evicted_key, evicted = _WORKSPACE_POOL.popitem(last=False)
            _WORKSPACE_POOL_BYTES -= evicted.numel()
            _evict_views_for_pool(evicted_key)

        buf = torch.empty((alloc_bytes,), dtype=torch.uint8, device=device)
        _WORKSPACE_POOL[key] = buf
        _WORKSPACE_POOL_BYTES += alloc_bytes
        return buf[:num_bytes]


def alloc_workspace_views(
    device: torch.device,
    specs: tuple[tuple[tuple[int, ...], torch.dtype], ...],
) -> Optional[tuple[torch.Tensor, ...]]:
    """Allocate 256-byte-aligned tensor views from a single pooled workspace."""
    capturing = _is_stream_capturing()
    dev_idx = device.index
    if dev_idx is None:
        dev_idx = torch.cuda.current_device()
    stream_ptr = 0 if capturing else _current_stream_ptr(dev_idx)
    specs_key = specs if type(specs) is tuple else tuple(specs)
    if not capturing:
        cached_views = _lookup_cached_views(dev_idx, stream_ptr, specs_key)
        if cached_views is not None:
            return cached_views

    offsets: list[tuple[int, int, tuple[int, ...], torch.dtype]] = []
    total_bytes = 0
    for shape, dtype in specs_key:
        itemsize = _DTYPE_ITEMSIZE.get(dtype)
        if itemsize is None:
            itemsize = torch.empty((), dtype=dtype).element_size()
        nbytes = math.prod(shape) * itemsize
        aligned_offset = (total_bytes + 255) & ~255
        offsets.append((aligned_offset, nbytes, shape, dtype))
        total_bytes = aligned_offset + nbytes

    if total_bytes > MAX_WORKSPACE_BYTES:
        return None
    buf = get_int8_workspace(device, total_bytes)
    if buf is None:
        return None
    views = tuple(
        buf[start : start + nbytes].view(dtype).view(shape)
        for start, nbytes, shape, dtype in offsets
    )
    if not capturing and total_bytes > 0:
        vkey = (dev_idx, stream_ptr, specs_key)
        with _WORKSPACE_LOCK:
            _VIEW_CACHE[vkey] = (buf.data_ptr(), views)
            _VIEW_CACHE.move_to_end(vkey)
            while len(_VIEW_CACHE) > _MAX_VIEW_CACHE:
                _VIEW_CACHE.popitem(last=False)
    return views


def make_qt_copy_layout(k_dim: int, bh: int, wm: int, wn: int) -> object:
    """Build distributed linear copy layout for transposed INT8 Q [k_dim, bh]."""
    regs = [[1, 0], [2, 0], [4, 0], [8, 0]]
    k_bit = 64
    while k_bit < k_dim:
        regs.append([k_bit, 0])
        k_bit <<= 1
    lanes = [[0, 1], [0, 2], [0, 4], [0, 8], [16, 0], [32, 0]]
    n_warps = [[0, 16 << i] for i in range(wn.bit_length() - 1)]
    m_warps = [[0, 0] for _ in range(wm.bit_length() - 1)]
    return tle.gpu.distributed_linear_layout(
        regs, lanes, n_warps + m_warps, [], [k_dim, bh]
    )


def make_v_lds_i8(vdim: int, wm: int, wn: int) -> object:
    """Build v4i8 packed LDS transpose layout for INT8 V [64, vdim]."""
    m_tiles = vdim // (16 * wm)
    if m_tiles == 4:
        regs = [[0, 1], [0, 2], [1, 0], [2, 0], [4, 0], [8, 0]]
        lanes = [[0, 4], [0, 8], [0, 16], [0, 32], [16, 0], [32, 0]]
        w_stride = 64
    else:
        regs = [[0, 1], [1, 0], [2, 0], [4, 0], [8, 0]]
        lanes = [[0, 2], [0, 4], [0, 8], [0, 16], [16, 0], [32, 0]]
        w_stride = 32
    n_warps = [[0, 0] for _ in range(wn.bit_length() - 1)]
    m_warps = [[0, w_stride << i] for i in range(wm.bit_length() - 1)]
    return tle.gpu.distributed_linear_layout(
        regs, lanes, n_warps + m_warps, [], [64, vdim]
    )


def make_mma_out_lin(m_dim: int, n_dim: int, wm: int, wn: int) -> object:
    """Build distributed linear layout matching MetaX MMA output [m_dim, n_dim]."""
    regs = [[1, 0], [2, 0]]
    n_bit = 16 * wn
    while n_bit < n_dim:
        regs.append([0, n_bit])
        n_bit <<= 1
    m_bit = 16 * wm
    while m_bit < m_dim:
        regs.append([m_bit, 0])
        m_bit <<= 1
    lanes = [[0, 1], [0, 2], [0, 4], [0, 8], [4, 0], [8, 0]]
    n_warps = [[0, 16 << i] for i in range(wn.bit_length() - 1)]
    m_warps = [[16 << i, 0] for i in range(wm.bit_length() - 1)]
    return tle.gpu.distributed_linear_layout(
        regs, lanes, n_warps + m_warps, [], [m_dim, n_dim]
    )


def make_swizzled_shared_layout(vec: int, per_phase: int, max_phase: int) -> object:
    """Build MetaX swizzled shared-memory layout with row-major [1, 0] order."""
    return tle.gpu.swizzled_shared_layout(
        vec, per_phase, max_phase, [1, 0], [1, 1], [1, 1], [1, 1], [1, 0]
    )
