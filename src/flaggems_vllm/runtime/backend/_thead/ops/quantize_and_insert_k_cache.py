# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
"""PPU paged K-cache insertion with software OCP E4M3 byte encoding."""

import logging
from threading import RLock

import torch
import triton
import triton.language as tl
from triton import knobs as triton_knobs

from flaggems_vllm import runtime
from flaggems_vllm.runtime.backend._thead.ops.per_token_group_quant_fp8 import (
    _f32_to_fp8_e4m3fn,
)


@triton.jit
def _maximum_ignore_nan(a, b):
    return tl.maximum(a, b, propagate_nan=tl.PropagateNan.NONE)


@triton.jit
def _quantize_group(values):
    # fmax ignores NaNs inside the reduction. The outer fmax also bounds an
    # entirely NaN group, avoiding a per-element NaN compare/select.
    amax = tl.maximum(
        tl.reduce(tl.abs(values), axis=-1, combine_fn=_maximum_ignore_nan),
        1e-4,
        propagate_nan=tl.PropagateNan.NONE,
    )
    bits = amax.to(tl.int32, bitcast=True)
    # 448 = 1.75 * 2**8. For amax = m * 2**e, the rounded-up
    # scale exponent is e - 8 + (m > 1.75). BF16 inputs make the
    # threshold exact; the 1e-4 floor keeps the inverse scale normal.
    exponent = (bits >> 23) - 135 + ((bits & 0x7FFFFF) > 0x600000).to(tl.int32)
    infinite = bits == 0x7F800000
    inverse = tl.where(infinite, 0, (127 - exponent) << 23).to(tl.float32, bitcast=True)
    if len(values.shape) == 2:
        inverse = inverse[:, None]
    # Division by a power of two is exact multiplication by its inverse.
    # Inf groups use inverse zero, preserving finite signed zeros and the
    # native NaN -> -448 non-propagating clamp for Inf/NaN inputs.
    quantized = tl.minimum(tl.maximum(values * inverse, -448.0), 448.0)
    payload = _f32_to_fp8_e4m3fn(quantized)
    code = tl.where(infinite, 255, exponent + 127).to(tl.uint8)
    return payload, code


@triton.jit
def _quantize_and_insert_k_cache_kernel(
    k_ptr,
    cache_ptr,
    slots_ptr,
    block_size: tl.constexpr,
    block_stride: tl.constexpr,
):
    token = tl.program_id(0)
    slot = tl.load(slots_ptr + token)
    if slot == -1:
        return

    page = slot // block_size
    position = slot % block_size
    base = cache_ptr + page.to(tl.int64) * block_stride
    data = base + position * 576
    scales = base + block_size * 576 + position * 8
    row = k_ptr + token * 512

    # Match the native group/tail load-store order for single-token aliases.
    # The cache contains E4M3 bytes; no unsupported Triton FP8 type is needed.
    for group in tl.static_range(7):
        offsets = group * 64 + tl.arange(0, 64)
        values = tl.load(row + offsets).to(tl.float32)
        payload, code = _quantize_group(values)
        tl.store(data + offsets, payload)
        tl.store(scales + group, code)

    tl.store(scales + 7, tl.full((), 0, tl.uint8))
    tail = (data + 448).to(tl.pointer_type(tl.bfloat16))
    for first in tl.static_range(0, 64, 16):
        offsets = first + tl.arange(0, 16)
        values = tl.load(row + 448 + offsets)
        tl.store(tail + offsets, values)


@triton.jit
def _quantize_and_insert_k_cache_tiled_kernel(
    k_ptr,
    cache_ptr,
    slots_ptr,
    num_tokens: tl.constexpr,
    block_size: tl.constexpr,
    block_stride: tl.constexpr,
    TOKENS: tl.constexpr,
):
    # Independent quantization groups share a CTA and reduce in parallel.
    # The eighth row only writes the zero padding scale. This path requires
    # disjoint input/output storage, since its load/store order is different.
    rows = tl.arange(0, TOKENS * 8)
    groups = rows % 8
    tokens = tl.program_id(0) * TOKENS + rows // 8
    columns = tl.arange(0, 64)
    slots = tl.load(slots_ptr + tokens, tokens < num_tokens, other=-1)
    valid = (tokens < num_tokens) & (slots != -1)
    values = tl.load(
        k_ptr + tokens[:, None] * 512 + groups[:, None] * 64 + columns[None, :],
        valid[:, None] & (groups[:, None] < 7),
        other=0.0,
    ).to(tl.float32)
    payload, code = _quantize_group(values)
    page = slots // block_size
    position = slots % block_size
    base = cache_ptr + page.to(tl.int64) * block_stride
    tl.store(
        base[:, None]
        + position[:, None] * 576
        + groups[:, None] * 64
        + columns[None, :],
        payload,
        valid[:, None] & (groups[:, None] < 7),
    )
    tl.store(
        base + block_size * 576 + position * 8 + groups,
        tl.where(groups < 7, code, 0),
        valid,
    )

    tail_tokens = tl.program_id(0) * TOKENS + tl.arange(0, TOKENS)
    tail_slots = tl.load(slots_ptr + tail_tokens, tail_tokens < num_tokens, other=-1)
    tail_valid = (tail_tokens < num_tokens) & (tail_slots != -1)
    tail_base = (
        cache_ptr
        + (tail_slots // block_size).to(tl.int64) * block_stride
        + (tail_slots % block_size) * 576
        + 448
    ).to(tl.pointer_type(tl.bfloat16))
    tail = tl.load(
        k_ptr + tail_tokens[:, None] * 512 + 448 + columns[None, :],
        tail_valid[:, None],
        other=0,
    )
    tl.store(tail_base[:, None] + columns[None, :], tail, tail_valid[:, None])


# Cache compiled launchers, never tensor addresses or output contents. Include
# pointer alignment because Triton specializes loads/stores on divisibility.
_launchers = {}
_compile_lock = RLock()
_get_raw_stream = getattr(torch._C, "_cuda_getCurrentRawStream", None)
_get_current_device = getattr(
    torch._C, "_cuda_getDevice", runtime.torch_device_fn.current_device
)
_host_prepare = None

# Optional CPU metadata bridge; it never reads tensor contents or computes on
# the device. Tensor subclasses and unusual dtypes keep the Python entry.
_HOST_SOURCE = r"""
#include <torch/csrc/autograd/python_variable.h>
#include <pybind11/pybind11.h>
#include <cstdint>
namespace py = pybind11;

static py::object prepare(py::handle k_obj, py::handle cache_obj,
                          py::handle slots_obj, int64_t block_size) {
    if (!THPVariable_CheckExact(k_obj.ptr())
        || !THPVariable_CheckExact(cache_obj.ptr())
        || !THPVariable_CheckExact(slots_obj.ptr())) return py::none();
    const auto& k = THPVariable_Unpack(k_obj.ptr());
    const auto& cache = THPVariable_Unpack(cache_obj.ptr());
    const auto& slots = THPVariable_Unpack(slots_obj.ptr());
    if (k.dim() != 2 || k.size(1) != 512 || cache.dim() < 1 || slots.dim() < 1
        || k.scalar_type() != at::ScalarType::BFloat16
        || cache.scalar_type() != at::ScalarType::Byte
        || slots.scalar_type() != at::ScalarType::Long
        || !k.is_cuda() || cache.device() != k.device() || slots.device() != k.device()
        || k.layout() != c10::kStrided || cache.layout() != c10::kStrided
        || slots.layout() != c10::kStrided) return py::none();
    const int64_t n = slots.size(0), stride = cache.stride(0);
    if (n == 0) return py::none();
    const uintptr_t kp = reinterpret_cast<uintptr_t>(k.const_data_ptr());
    const uintptr_t cp = reinterpret_cast<uintptr_t>(cache.const_data_ptr());
    const uintptr_t sp = reinterpret_cast<uintptr_t>(slots.const_data_ptr());
    bool tiled = n >= 4096 && (block_size == 16 || block_size == 64);
    if (tiled) {
        const auto& out_storage = cache.storage();
        const uintptr_t first = reinterpret_cast<uintptr_t>(out_storage.data_ptr().get());
        const __int128 last = static_cast<__int128>(first) + out_storage.nbytes();
        for (const at::Tensor* input : {&k, &slots}) {
            const auto& storage = input->storage();
            const uintptr_t start = reinterpret_cast<uintptr_t>(storage.data_ptr().get());
            if (start < last && first < static_cast<__int128>(start) + storage.nbytes())
                tiled = false;
        }
    }
    auto key = py::make_tuple(k.device().index(), n, block_size, stride, tiled,
                             kp % 16, cp % 16, sp % 16);
    return py::make_tuple(key, py::make_tuple(kp, cp, sp));
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("prepare", &prepare); }
"""


def _python_metadata(*args):
    return None


def _initialize_host_prepare():
    global _host_prepare
    with _compile_lock:
        if _host_prepare is None:
            try:
                from torch.utils.cpp_extension import load_inline

                _host_prepare = load_inline(
                    name="_fg_thead_kcache_host",
                    cpp_sources=_HOST_SOURCE,
                    extra_cflags=["-O3"],
                    with_cuda=False,
                    no_implicit_headers=True,
                ).prepare
            except Exception as exc:
                logging.getLogger(__name__).warning(
                    "PPU K-cache metadata bridge unavailable; using Python: %s", exc
                )
                _host_prepare = _python_metadata


def _prepare_launcher(kernel, grid, tensors, constants, num_warps, key):
    runner = _launchers.get(key)
    if runner is None:
        with _compile_lock:
            runner = _launchers.get(key)
            if runner is None:
                compiled = kernel.warmup(
                    *tensors, *constants, grid=grid, num_warps=num_warps
                )
                runner = compiled[grid]
                runner.grid = grid
                runner.constants = constants
                launcher = compiled.run
                # This is the FlagTree PPU ABI. Other launchers and kernels
                # requiring scratch allocations retain the compiled runner.
                direct = (
                    type(launcher).__module__ == "triton.backends.ppu.driver"
                    and getattr(launcher, "global_scratch_size", 1) == 0
                    and getattr(launcher, "profile_scratch_size", 1) == 0
                )
                runner.native_launch = launcher.launch if direct else None
                runner.native_args = (
                    compiled.function,
                    getattr(launcher, "launch_cooperative_grid", False),
                    getattr(launcher, "launch_pdl", False),
                    None,
                    None,
                    compiled.packed_metadata,
                    None,
                    None,
                    None,
                )
                if len(_launchers) >= 512:
                    _launchers.clear()
                _launchers[key] = runner
    return runner


def _run_prepared(runner, addresses, device):
    stream = (
        _get_raw_stream(device)
        if _get_raw_stream is not None
        else runtime.torch_device_fn.current_stream(device).cuda_stream
    )
    enter = triton_knobs.runtime.launch_enter_hook
    exit = triton_knobs.runtime.launch_exit_hook
    if (
        runner.native_launch is not None
        and (enter is None or type(enter) is triton_knobs.HookChain and not enter.calls)
        and (exit is None or type(exit) is triton_knobs.HookChain and not exit.calls)
    ):
        runner.native_launch(
            *runner.grid, stream, *runner.native_args, *addresses, *runner.constants
        )
    else:
        # Preserve instrumentation hooks and scratch allocation handling.
        runner(*addresses, *runner.constants, stream=stream)


def _launch(kernel, grid, tensors, constants, num_warps):
    k, cache, slots = tensors
    device = k.device.index
    addresses = (k.data_ptr(), cache.data_ptr(), slots.data_ptr())
    key = (
        kernel,
        device,
        k.dtype,
        cache.dtype,
        slots.dtype,
        addresses[0] % 16,
        addresses[1] % 16,
        addresses[2] % 16,
        constants,
        grid,
        num_warps,
    )
    runner = _prepare_launcher(kernel, grid, tensors, constants, num_warps, key)
    _run_prepared(runner, addresses, device)


def _launch_metadata(k, cache, slots, key, addresses):
    device = key[0]
    if _get_current_device() != device:
        with runtime.torch_device_fn.device(device):
            return _launch_metadata(k, cache, slots, key, addresses)
    runner = _launchers.get(key)
    if runner is None:
        _, n, block_size, stride, tiled, *_ = key
        kernel = (
            _quantize_and_insert_k_cache_tiled_kernel
            if tiled
            else _quantize_and_insert_k_cache_kernel
        )
        tokens = 8 if n >= 8192 else 1
        grid = (triton.cdiv(n, tokens) if tiled else n, 1, 1)
        constants = (n, block_size, stride, tokens) if tiled else (block_size, stride)
        warps = 2 if tiled and tokens == 8 else (4 if n < 128 else 1)
        runner = _prepare_launcher(
            kernel, grid, (k, cache, slots), constants, warps, key
        )
    _run_prepared(runner, addresses, device)


def _cache_storage_overlaps_inputs(k, cache, slots):
    """Conservative host-only guard for the reordered tiled schedule."""
    storage = cache.untyped_storage()
    first = storage.data_ptr()
    last = first + storage.nbytes()
    for tensor in (k, slots):
        other = tensor.untyped_storage()
        start = other.data_ptr()
        if start < last and first < start + other.nbytes():
            return True
    return False


def quantize_and_insert_k_cache(
    k: torch.Tensor,
    k_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    block_size: int = 64,
    is_ue8m0: bool = True,
    use_fnuz: bool = False,
) -> None:
    """Insert BF16 [N,512] K into a UE8M0/OCP E4M3 byte cache on PPU.

    K and slots are read linearly from their data pointers. Cache pages use
    stride(0), preserving storage offsets, padding and native alias semantics.
    Valid slots must be unique and in bounds; -1 skips a token. The last 64
    BF16 values are copied exactly. Only forward inference is supported.

    Non-aliasing batches from 4096 tokens use parallel group reductions:
    one token/one warp per CTA below 8192 tokens, eight tokens/two warps
    otherwise. Other inputs retain the native group/tail order, using four
    warps below 128 tokens and one warp otherwise. Scale exponents
    are computed exactly from FP32 bits, without logarithms or division.
    Schedules are fixed by offline measurement. Compiled launchers are cached
    by device, dtype, alignment and launch constants, never by tensor contents
    or addresses. An optional C++ bridge batches CPU metadata reads; if its
    compiler is unavailable, the Python metadata path remains available.
    No runtime autotuning, workspace or torch compute fallback;
    cold/warm Graph capture never replays a mutating call during tuning.
    """
    if is_ue8m0 and not use_fnuz:
        if _host_prepare is None and slot_mapping.shape[0] != 0:
            _initialize_host_prepare()
        prepared = (
            _host_prepare(k, k_cache, slot_mapping, block_size)
            if _host_prepare is not None
            else None
        )
        if prepared is not None:
            key, addresses = prepared
            _launch_metadata(k, k_cache, slot_mapping, key, addresses)
            return
    assert (
        k.dim() == 2 and k.shape[1] == 512
    ), f"K must be [num_tokens, 512], got {k.shape}"
    assert k.dtype == torch.bfloat16, f"K must be bf16, got {k.dtype}"
    assert is_ue8m0, "Only support ue8m0 quantization."
    num_tokens = slot_mapping.shape[0]
    block_stride = k_cache.stride(0)
    if use_fnuz:
        raise ValueError("use_fnuz=True requires a platform using FNUZ FP8")
    if num_tokens == 0:
        return

    device_fn = runtime.torch_device_fn
    if device_fn.current_device() != k.device.index:
        with device_fn.device(k.device):
            return quantize_and_insert_k_cache(
                k, k_cache, slot_mapping, block_size, is_ue8m0, use_fnuz
            )
    if (
        num_tokens >= 4096
        and block_size in (16, 64)
        and k_cache.dtype == torch.uint8
        and slot_mapping.dtype == torch.int64
        and not _cache_storage_overlaps_inputs(k, k_cache, slot_mapping)
    ):
        tokens = 8 if num_tokens >= 8192 else 1
        _launch(
            _quantize_and_insert_k_cache_tiled_kernel,
            (triton.cdiv(num_tokens, tokens), 1, 1),
            (k, k_cache, slot_mapping),
            (num_tokens, block_size, block_stride, tokens),
            2 if tokens == 8 else 1,
        )
        return
    _launch(
        _quantize_and_insert_k_cache_kernel,
        (num_tokens, 1, 1),
        (k, k_cache, slot_mapping),
        (block_size, block_stride),
        4 if num_tokens < 128 else 1,
    )
