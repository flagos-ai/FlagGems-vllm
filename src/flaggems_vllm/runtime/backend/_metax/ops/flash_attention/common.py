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

import functools
import math
import threading
from collections import OrderedDict
from typing import Optional

import torch
import triton
import triton.language as tl

from flaggems_vllm.runtime import torch_device_fn
from flaggems_vllm.utils import libentry

try:
    import triton.experimental.tle.language as tle
except ImportError:  # pragma: no cover - non-FlagTree Triton builds
    tle = None


@triton.jit
def compact_ragged_tile_coords(
    tile_idx,
    cu_seqlens_q_ptr,
    batch_size,
    BLOCK_M: tl.constexpr,
):
    """Map one compact Q-tile id to request-local ``(m_block, bid)``."""

    # tl.cumsum benefits from a power-of-two vector.  Use 31 requests per
    # group so bids + 1 remains a naturally masked cu_seqlens_q load.
    lane = tl.arange(0, 32)
    group_bid = 0
    group_start = 0
    found = False
    selected_bid = 0
    selected_m_block = 0

    while (group_bid < batch_size) & (~found):
        bids = group_bid + lane
        valid = (lane < 31) & (bids < batch_size)
        q_bos = tl.load(cu_seqlens_q_ptr + bids, mask=valid, other=0).to(tl.int32)
        q_eos = tl.load(cu_seqlens_q_ptr + bids + 1, mask=valid, other=0).to(tl.int32)
        m_blocks = tl.cdiv(q_eos - q_bos, BLOCK_M)
        group_prefix = tl.cumsum(tl.where(valid, m_blocks, 0), axis=0)
        work_before = group_prefix - m_blocks
        group_work = tl.sum(tl.where(valid, m_blocks, 0), axis=0)
        local_idx = tile_idx - group_start
        in_group = (local_idx >= 0) & (local_idx < group_work)
        hit = valid & (local_idx >= work_before) & (local_idx < group_prefix)

        selected_bid = tl.where(
            in_group, tl.sum(tl.where(hit, bids, 0), axis=0), selected_bid
        )
        selected_m_block = tl.where(
            in_group,
            tl.sum(tl.where(hit, local_idx - work_before, 0), axis=0),
            selected_m_block,
        )
        found = found | in_group
        group_start += group_work
        group_bid += 31

    return selected_m_block, selected_bid, found


@triton.jit
def paged_tile_coords(
    start_n,
    k_len,
    page_table_ptr,
    BLOCK_N: tl.constexpr,
    BOUNDARY_CHECK: tl.constexpr,
    PAGE_SIZE: tl.constexpr = 32,
):
    """Resolve physical rows from the page table."""
    if PAGE_SIZE == 16:
        tl.static_assert(BLOCK_N == 128, "page16 scalar gather requires BN128")
        page_slot = tl.arange(0, BLOCK_N) // 16
        virtual_page = start_n // 16
        if BOUNDARY_CHECK:
            page0 = tl.load(
                page_table_ptr + virtual_page + 0, mask=start_n + 0 < k_len, other=0
            )
        else:
            page0 = tl.load(page_table_ptr + virtual_page + 0)
        if BOUNDARY_CHECK:
            page1 = tl.load(
                page_table_ptr + virtual_page + 1, mask=start_n + 16 < k_len, other=0
            )
        else:
            page1 = tl.load(page_table_ptr + virtual_page + 1)
        if BOUNDARY_CHECK:
            page2 = tl.load(
                page_table_ptr + virtual_page + 2, mask=start_n + 32 < k_len, other=0
            )
        else:
            page2 = tl.load(page_table_ptr + virtual_page + 2)
        if BOUNDARY_CHECK:
            page3 = tl.load(
                page_table_ptr + virtual_page + 3, mask=start_n + 48 < k_len, other=0
            )
        else:
            page3 = tl.load(page_table_ptr + virtual_page + 3)
        if BOUNDARY_CHECK:
            page4 = tl.load(
                page_table_ptr + virtual_page + 4, mask=start_n + 64 < k_len, other=0
            )
        else:
            page4 = tl.load(page_table_ptr + virtual_page + 4)
        if BOUNDARY_CHECK:
            page5 = tl.load(
                page_table_ptr + virtual_page + 5, mask=start_n + 80 < k_len, other=0
            )
        else:
            page5 = tl.load(page_table_ptr + virtual_page + 5)
        if BOUNDARY_CHECK:
            page6 = tl.load(
                page_table_ptr + virtual_page + 6, mask=start_n + 96 < k_len, other=0
            )
        else:
            page6 = tl.load(page_table_ptr + virtual_page + 6)
        if BOUNDARY_CHECK:
            page7 = tl.load(
                page_table_ptr + virtual_page + 7, mask=start_n + 112 < k_len, other=0
            )
        else:
            page7 = tl.load(page_table_ptr + virtual_page + 7)
        page_id = tl.where(
            page_slot < 4,
            tl.where(
                page_slot < 2,
                tl.where(page_slot == 0, page0, page1),
                tl.where(page_slot == 2, page2, page3),
            ),
            tl.where(
                page_slot < 6,
                tl.where(page_slot == 4, page4, page5),
                tl.where(page_slot == 6, page6, page7),
            ),
        ).to(tl.int64)
        col_idx = start_n + tl.arange(0, BLOCK_N)
        col_idx = tl.max_contiguous(tl.multiple_of(col_idx, BLOCK_N), BLOCK_N)
        return (col_idx, page_id, col_idx % 16)
    else:
        page_slot = tl.arange(0, BLOCK_N) // 32
        virtual_page = start_n // 32
        if BOUNDARY_CHECK:
            page0 = tl.load(
                page_table_ptr + virtual_page, mask=start_n < k_len, other=0
            ).to(tl.int64)
        else:
            page0 = tl.load(page_table_ptr + virtual_page).to(tl.int64)
        if BLOCK_N == 32:
            page_id = page0
        elif BLOCK_N == 64:
            if BOUNDARY_CHECK:
                page1 = tl.load(
                    page_table_ptr + virtual_page + 1,
                    mask=start_n + 32 < k_len,
                    other=0,
                ).to(tl.int64)
            else:
                page1 = tl.load(page_table_ptr + virtual_page + 1).to(tl.int64)
            page_id = tl.where(page_slot == 0, page0, page1)
        elif BLOCK_N == 128:
            if BOUNDARY_CHECK:
                page1 = tl.load(
                    page_table_ptr + virtual_page + 1,
                    mask=start_n + 32 < k_len,
                    other=0,
                ).to(tl.int64)
                page2 = tl.load(
                    page_table_ptr + virtual_page + 2,
                    mask=start_n + 64 < k_len,
                    other=0,
                ).to(tl.int64)
                page3 = tl.load(
                    page_table_ptr + virtual_page + 3,
                    mask=start_n + 96 < k_len,
                    other=0,
                ).to(tl.int64)
            else:
                page1 = tl.load(page_table_ptr + virtual_page + 1).to(tl.int64)
                page2 = tl.load(page_table_ptr + virtual_page + 2).to(tl.int64)
                page3 = tl.load(page_table_ptr + virtual_page + 3).to(tl.int64)
            page_id = tl.where(
                page_slot == 0,
                page0,
                tl.where(page_slot == 1, page1, tl.where(page_slot == 2, page2, page3)),
            )
        else:
            tl.static_assert(False, "Async-TN BLOCK_N must be 32, 64, or 128")
        col_idx = start_n + tl.arange(0, BLOCK_N)
        col_idx = tl.max_contiguous(tl.multiple_of(col_idx, BLOCK_N), BLOCK_N)
        page_offset = col_idx % 32
        return (col_idx, page_id, page_offset)


@triton.jit
def online_softmax_stats(
    scores, row_max, row_sum, scale_softmax_log2, IS_BORDER: tl.constexpr
):
    previous_max = row_max
    row_max = tl.maximum(row_max, tl.max(scores, 1))
    if IS_BORDER:
        current_max = tl.where(row_max == float("-inf"), 0.0, row_max)
    else:
        current_max = row_max
    accumulator_scale = tl.math.exp2((previous_max - current_max) * scale_softmax_log2)
    row_sum *= accumulator_scale
    max_scaled = tl.where(row_max == float("-inf"), 0.0, row_max * scale_softmax_log2)
    probabilities = tl.math.exp2(scores * scale_softmax_log2 - max_scaled[:, None])
    row_sum += tl.sum(probabilities, 1)
    return (accumulator_scale, probabilities, row_max, row_sum)


@triton.jit
def scaled_online_softmax_stats(
    scores, row_max, row_sum, scale_softmax_log2, IS_BORDER: tl.constexpr
):
    scores *= scale_softmax_log2
    previous_max = row_max
    row_max = tl.maximum(row_max, tl.max(scores, 1))
    if IS_BORDER:
        current_max = tl.where(row_max == float("-inf"), 0.0, row_max)
    else:
        current_max = row_max
    accumulator_scale = tl.math.exp2(previous_max - current_max)
    row_sum *= accumulator_scale
    max_scaled = tl.where(row_max == float("-inf"), 0.0, row_max)
    probabilities = tl.math.exp2(scores - max_scaled[:, None])
    row_sum += tl.sum(probabilities, 1)
    return (accumulator_scale, probabilities, row_max, row_sum)


@libentry()
@triton.jit
def _copy_or_fill(
    source,
    destination,
    count,
    SHAPE: tl.constexpr,
    SOURCE_STRIDES: tl.constexpr,
    DESTINATION_STRIDES: tl.constexpr,
    FILL: tl.constexpr,
    VALUE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # Widen before multiplying by strides: paged tensors may span above 4 GiB.
    index = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    remaining = index
    source_offset = tl.full((BLOCK,), 0, tl.int64)
    destination_offset = tl.full((BLOCK,), 0, tl.int64)
    for axis in tl.static_range(len(SHAPE) - 1, -1, -1):
        # MetaX Triton 3.0 supports indexing the underlying compile-time tuple.
        coordinate = remaining % SHAPE.value[axis]
        remaining = remaining // SHAPE.value[axis]
        destination_offset += coordinate * DESTINATION_STRIDES.value[axis]
        if not FILL:
            source_offset += coordinate * SOURCE_STRIDES.value[axis]
    if FILL:
        value = tl.full((BLOCK,), VALUE, tl.float32)
    else:
        value = tl.load(source + source_offset, index < count, other=0)
    tl.store(destination + destination_offset, value, index < count)


def _launch(source, destination, *, fill=False, value=0.0):
    count = destination.numel()
    if count == 0:
        return destination
    with torch_device_fn.device(destination.device):
        # A memory-only helper: 256 C550 threads, no MMA/staging or tuning search.
        _copy_or_fill[(triton.cdiv(count, 1024),)](
            source,
            destination,
            count,
            tuple(destination.shape),
            tuple(source.stride()),
            tuple(destination.stride()),
            fill,
            value,
            1024,
            num_warps=4,
            num_stages=1,
        )
    return destination


def copy_tensor(source, destination):
    assert source.shape == destination.shape
    assert source.dtype == destination.dtype and source.device == destination.device
    return _launch(source, destination)


def fill_tensor(destination, value):
    return _launch(destination, destination, fill=True, value=value)


def _contiguous_copy(source):
    destination = torch.empty(source.shape, dtype=source.dtype, device=source.device)
    return copy_tensor(source, destination)


def ensure_last_dim_contiguous(source):
    if source.stride(-1) == 1:
        return source
    return _contiguous_copy(source)


def _contiguous_strides(shape):
    strides = [1] * len(shape)
    for axis in range(len(shape) - 2, -1, -1):
        strides[axis] = strides[axis + 1] * max(shape[axis + 1], 1)
    return tuple(strides)


def _view_strides(source, shape):
    """Partition contiguous stride chunks using metadata only."""
    assert all(size >= 0 for size in shape)
    assert math.prod(shape) == source.numel()
    sizes, strides = tuple(source.shape), source.stride()
    if source.numel() == 0:
        return strides if sizes == shape else _contiguous_strides(shape)
    if not sizes:
        return (1,) * len(shape)
    result = [0] * len(shape)
    view_axis = len(shape) - 1
    chunk_stride = strides[-1]
    chunk_elements = view_elements = 1
    for axis in range(len(sizes) - 1, -1, -1):
        chunk_elements *= sizes[axis]
        if axis == 0 or (
            sizes[axis - 1] != 1 and strides[axis - 1] != chunk_elements * chunk_stride
        ):
            while view_axis >= 0 and (
                view_elements < chunk_elements or shape[view_axis] == 1
            ):
                result[view_axis] = view_elements * chunk_stride
                view_elements *= shape[view_axis]
                view_axis -= 1
            if view_elements != chunk_elements:
                return None
            if axis > 0:
                chunk_stride = strides[axis - 1]
                chunk_elements = view_elements = 1
    return tuple(result) if view_axis == -1 else None


def view_tensor(source, shape):
    shape = tuple(shape)
    strides = _view_strides(source, shape)
    if strides is None:
        raise ValueError("output layout cannot be represented as a no-copy view")
    return source.as_strided(shape, strides)


def reshape_view_or_copy(source, shape):
    shape = tuple(shape)
    strides = _view_strides(source, shape)
    if strides is not None:
        return source.as_strided(shape, strides)
    # mcPyTorch may silently copy inside Tensor.view. Decide from strides first.
    return _contiguous_copy(source).as_strided(shape, _contiguous_strides(shape))


def tn_compile_scenario(*tensors):
    """Enable the 4 GiB address optimization only for bounded byte spans."""
    for tensor in tensors:
        if tensor is None or tensor.numel() == 0:
            continue
        # numel() misses holes in noncontiguous caches. The origin is the
        # pointer passed to the kernel, so storage_offset is not added again.
        last_element = sum(
            (size - 1) * stride for size, stride in zip(tensor.shape, tensor.stride())
        )
        if (last_element + 1) * tensor.element_size() > (1 << 32):
            # cpasync otherwise enables metaxgpu-aggressive-4g-addr-opt,
            # which truncates large K/V byte offsets even with int64 source.
            return "storeCoalesce;noaddropt"
    return "storeCoalesce"


# W8A8 INT8 capability checks, per-stream workspaces and MMA layouts.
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
