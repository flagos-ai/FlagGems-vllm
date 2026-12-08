# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
"""PPU MoE unpermute with native storage semantics and software FP8 rounding.

Backend registration selects this implementation only on T-Head. NVIDIA and
MUSA keep their original kernels, launchers and tuning configurations.
"""

import logging
import os
from pathlib import Path
from threading import RLock

import torch
import triton
import triton.language as tl
from triton import knobs as triton_knobs

from flaggems_vllm import runtime
from flaggems_vllm.ops.moe_unpermute import (
    _SUPPORTED_DTYPES,
    _available,
    _check_storage,
    _native_cast,
    _snapshot_if_overlap,
)
from flaggems_vllm.utils import libentry, libtuner


@triton.jit
def _decode_e4m3fn(bits):
    """Decode E4M3FN storage without requiring an FP8 compiler type."""
    bits = bits.to(tl.uint32)
    magnitude = bits & 127
    normal = (magnitude << 20) + (120 << 23)
    subnormal = magnitude.to(tl.float32) * 0.001953125
    value = tl.where(magnitude < 8, subnormal.to(tl.uint32, bitcast=True), normal)
    value = tl.where(magnitude == 127, 0x7FC00000, value)
    return (value | ((bits & 128) << 24)).to(tl.float32, bitcast=True)


@triton.jit
def _decode_e5m2(bits):
    bits = bits.to(tl.uint32)
    magnitude = bits & 127
    normal = (magnitude << 21) + (112 << 23)
    subnormal = magnitude.to(tl.float32) * 0.0000152587890625
    value = tl.where(magnitude < 4, subnormal.to(tl.uint32, bitcast=True), normal)
    value = tl.where(magnitude >= 124, 0x7F800000 | ((magnitude & 3) << 21), value)
    return (value | ((bits & 128) << 24)).to(tl.float32, bitcast=True)


@triton.jit
def _encode_fp8(value, E4M3: tl.constexpr):
    """Round to nearest even, saturate finite, and preserve signed NaNs."""
    max_bits: tl.constexpr = 0x43E00000 if E4M3 else 0x47600000
    bias_bits: tl.constexpr = 0x3C000000 if E4M3 else 0x38000000
    min_normal_bits: tl.constexpr = 0x3C800000 if E4M3 else 0x38800000
    shift: tl.constexpr = 20 if E4M3 else 21
    subnormal_scale: tl.constexpr = 512.0 if E4M3 else 65536.0
    bits = value.to(tl.uint32, bitcast=True)
    magnitude = bits & 0x7FFFFFFF
    clipped = tl.minimum(magnitude, max_bits)
    normal = clipped - bias_bits
    normal += ((1 << (shift - 1)) - 1) + ((normal >> shift) & 1)
    normal >>= shift
    subnormal = (clipped.to(tl.float32, bitcast=True) * subnormal_scale + 8388608.0).to(
        tl.uint32, bitcast=True
    ) - 0x4B000000
    encoded = tl.where(clipped >= min_normal_bits, normal, subnormal)
    encoded = tl.where(magnitude > 0x7F800000, 127, encoded)
    return (encoded | ((bits >> 24) & 128)).to(tl.uint8)


@triton.jit
def _unpermute_impl(
    Y,
    W,
    INV,
    OFF,
    OUT,
    N: tl.constexpr,
    H: tl.constexpr,
    K: tl.constexpr,
    L: tl.constexpr,
    EP: tl.constexpr,
    ROWS: tl.constexpr,
    USE_PTX: tl.constexpr,
    B: tl.constexpr,
    SOFT_FP8: tl.constexpr,
):
    SOFT_E4M3: tl.constexpr = SOFT_FP8 and OUT.dtype.element_ty == tl.uint8
    token = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1) * B + tl.arange(0, B)
    width: tl.constexpr = (
        H
        // (128 // OUT.dtype.element_ty.primitive_bitwidth)
        * (128 // OUT.dtype.element_ty.primitive_bitwidth)
    )
    if EP:
        valid_rows = tl.load(OFF + L)
    else:
        valid_rows = ROWS
    acc = tl.full((B,), 0, tl.float32)
    for j in tl.static_range(K):
        index = token * K + j
        row = tl.load(INV + index).to(tl.int64)
        valid = (row >= 0) & (row < valid_rows) & (row < ROWS)
        weight = tl.load(W + index, valid, other=0)
        value = tl.load(Y + row * width + h, valid & (h < width), other=0.0)
        if SOFT_E4M3:
            value32 = _decode_e4m3fn(value)
        else:
            value32 = value.to(tl.float32)
        if not USE_PTX and (
            SOFT_E4M3
            or OUT.dtype.element_ty == tl.float8e4nv
            or OUT.dtype.element_ty == tl.float8e5
        ):
            sign = (value.to(tl.uint8, bitcast=True).to(tl.uint32) & 0x80) << 24
            signed_nan = (sign | 0x7FC00000).to(tl.float32, bitcast=True)
            value32 = tl.where(value32 != value32, signed_nan, value32)
        updated = tl.fma(weight, value32, acc)
        if not USE_PTX and (
            SOFT_E4M3
            or OUT.dtype.element_ty == tl.float8e4nv
            or OUT.dtype.element_ty == tl.float8e5
        ):
            nan_value = tl.where(value32 != value32, value32, weight)
            nan_value = tl.where(
                (value32 != value32) | (weight != weight), nan_value, acc
            )
            updated = tl.where(
                (value32 != value32) | (weight != weight) | (acc != acc),
                nan_value,
                updated,
            )
        # Native skips the whole FMA on remote routes, including signed zeros.
        acc = tl.where(valid, updated, acc)
    if SOFT_FP8:
        result = _encode_fp8(acc, SOFT_E4M3).to(OUT.dtype.element_ty, bitcast=True)
    else:
        result = _native_cast(acc, OUT.dtype.element_ty, USE_PTX)
    tl.store(OUT + token * H + h, result, h < width)


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("thead_moe_unpermute"),
    key=["N", "H", "K", "EP"],
)
@triton.jit
def _unpermute(
    Y,
    W,
    INV,
    OFF,
    OUT,
    N: tl.constexpr,
    H: tl.constexpr,
    K: tl.constexpr,
    L: tl.constexpr,
    EP: tl.constexpr,
    ROWS: tl.constexpr,
    USE_PTX: tl.constexpr,
    B: tl.constexpr,
):
    _unpermute_impl(Y, W, INV, OFF, OUT, N, H, K, L, EP, ROWS, USE_PTX, B, False)


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("thead_moe_unpermute"),
    key=["N", "H", "K", "EP"],
)
@triton.jit
def _unpermute_fp8(
    Y,
    W,
    INV,
    OFF,
    OUT,
    N: tl.constexpr,
    H: tl.constexpr,
    K: tl.constexpr,
    L: tl.constexpr,
    EP: tl.constexpr,
    ROWS: tl.constexpr,
    USE_PTX: tl.constexpr,
    B: tl.constexpr,
):
    _unpermute_impl(Y, W, INV, OFF, OUT, N, H, K, L, EP, ROWS, USE_PTX, B, True)


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("thead_moe_unpermute_fp8_lookup"),
    key=["N", "H", "K", "EP", "E4"],
)
@triton.jit
def _unpermute_fp8_lookup(
    Y,
    W,
    INV,
    OFF,
    OUT,
    N: tl.constexpr,
    H: tl.constexpr,
    K: tl.constexpr,
    L: tl.constexpr,
    EP: tl.constexpr,
    ROWS: tl.constexpr,
    E4: tl.constexpr,
    B: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1) * B + tl.arange(0, B)
    width: tl.constexpr = H // 16 * 16
    limit = tl.load(OFF + L) if EP else ROWS
    bits = tl.arange(0, 256)
    table = _decode_e4m3fn(bits) if E4 else _decode_e5m2(bits)
    acc = tl.full((B,), 0, tl.float32)
    # Each CTA constructs an exact 256-entry register table. Gather lowering
    # replaces per-element software decoding; no global table or extra launch.
    for j in tl.range(0, K, loop_unroll_factor=1 if EP else K):
        index = token * K + j
        row = tl.load(INV + index).to(tl.int64)
        valid = (row >= 0) & (row < limit) & (row < ROWS)
        if valid:
            weight = tl.load(W + index)
            raw = tl.load(Y + row * width + h, h < width, other=0)
            value = tl.gather(table, raw.to(tl.int32), axis=0)
            updated = tl.fma(weight, value, acc)
            nan_value = tl.where(value != value, value, weight)
            nan_value = tl.where((value != value) | (weight != weight), nan_value, acc)
            acc = tl.where(
                (value != value) | (weight != weight) | (acc != acc),
                nan_value,
                updated,
            )
    tl.store(OUT + token * H + h, _encode_fp8(acc, E4), h < width)


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("thead_moe_unpermute_tiled"),
    key=["N", "H", "K", "EP"],
)
@triton.jit
def _unpermute_tiled(
    Y,
    W,
    INV,
    OFF,
    OUT,
    N: tl.constexpr,
    H: tl.constexpr,
    K: tl.constexpr,
    L: tl.constexpr,
    EP: tl.constexpr,
    ROWS: tl.constexpr,
    USE_PTX: tl.constexpr,
    B: tl.constexpr,
    T: tl.constexpr,
):
    token = tl.program_id(0) * T + tl.arange(0, T)
    h = tl.program_id(1) * B + tl.arange(0, B)
    width: tl.constexpr = (
        H
        // (128 // OUT.dtype.element_ty.primitive_bitwidth)
        * (128 // OUT.dtype.element_ty.primitive_bitwidth)
    )
    limit = tl.load(OFF + L) if EP else ROWS
    acc = tl.full((T, B), 0, tl.float32)
    for j in tl.range(0, K, loop_unroll_factor=1):
        index = token * K + j
        row = tl.load(INV + index, token < N, other=-1).to(tl.int64)
        valid = (row >= 0) & (row < limit) & (row < ROWS) & (token < N)
        weight = tl.load(W + index, valid, other=0.0)
        value = tl.load(
            Y + row[:, None] * width + h[None, :],
            valid[:, None] & (h[None, :] < width),
            other=0.0,
        )
        acc = tl.where(
            valid[:, None], tl.fma(weight[:, None], value.to(tl.float32), acc), acc
        )
    tl.store(
        OUT + token[:, None].to(tl.int64) * H + h[None, :],
        _native_cast(acc, OUT.dtype.element_ty, False),
        (token[:, None] < N) & (h[None, :] < width),
    )


def _prune_stream_configs(configs, named_args, **kwargs):
    # Small top-k needs fewer CTAs; large top-k needs enough independent
    # requests to hide the gather latency without excessive register pressure.
    k = named_args["K"]
    output_bytes = named_args["N"] * named_args["H"] * named_args["OUT"].element_size()
    if k == 2 and output_bytes > 16777216:
        # Output/reset traffic pushes the working set past the cache-resident
        # regime. A whole-row CTA wins in a warm loop but loses with resets.
        return [config for config in configs if config.kwargs["B"] == 512]
    return [
        config
        for config in configs
        if (config.kwargs["B"] >= 1024 if k <= 2 else config.kwargs["B"] <= 1024)
    ]


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("thead_moe_unpermute"),
    key=["N", "H", "K", "EP"],
    prune_configs_by={"early_config_prune": _prune_stream_configs},
    use_cuda_graph=True,
    cache_version="reset-aware-v1",
)
@triton.jit
def _unpermute_stream(
    Y,
    W,
    INV,
    OFF,
    OUT,
    N: tl.constexpr,
    H: tl.constexpr,
    K: tl.constexpr,
    L: tl.constexpr,
    EP: tl.constexpr,
    ROWS: tl.constexpr,
    USE_PTX: tl.constexpr,
    B: tl.constexpr,
):
    if K <= 2:
        token = tl.program_id(0)
        block = tl.program_id(1)
    else:
        # Finish the hidden slices of eight nearby tokens before moving to
        # the next group, improving locality for both gathered rows and stores.
        tiles: tl.constexpr = triton.cdiv(H, B)
        pid = tl.program_id(0)
        first = pid // (8 * tiles) * 8
        group_size = tl.minimum(N - first, 8)
        within = pid % (8 * tiles)
        token = first + within % group_size
        block = within // group_size
    h = block * B + tl.arange(0, B)
    width: tl.constexpr = (
        H
        // (128 // OUT.dtype.element_ty.primitive_bitwidth)
        * (128 // OUT.dtype.element_ty.primitive_bitwidth)
    )
    limit = tl.load(OFF + L) if EP else ROWS
    cache: tl.constexpr = (
        ".cg"
        if K == 2 and N * H * OUT.dtype.element_ty.primitive_bitwidth > 134217728
        else ""
    )
    acc = tl.full((B,), 0, tl.float32)
    for j in tl.static_range(K):
        row = tl.load(INV + token * K + j)
        valid = (row >= 0) & (row < limit) & (row < ROWS)
        weight = tl.load(W + token * K + j, valid, other=0.0)
        value = tl.load(
            Y + row * width + h,
            valid & (h < width),
            other=0.0,
            cache_modifier=cache,
        ).to(tl.float32)
        acc = tl.where(valid, tl.fma(weight, value, acc), acc)
    tl.store(OUT + token * H + h, acc.to(OUT.dtype.element_ty), h < width)


# Cache only code and shape/alignment constants. Storage, alias decisions,
# tensor addresses and the current stream are checked anew on every call.
_launchers = {}
_compile_lock = RLock()
_host_prepare = None
_host_make_plan = None
_get_current_device = getattr(
    torch._C, "_cuda_getDevice", runtime.torch_device_fn.current_device
)
_get_raw_stream = getattr(torch._C, "_cuda_getCurrentRawStream", None)


# CPU validation and launch bridge: no device reads or device allocation.
# Computation stays in Triton; launches use FlagTree's PPU driver ABI. Keep
# this optional extension local to T-Head, including its SDK header dependency.
_HOST_SOURCE = r"""
#include <torch/csrc/autograd/python_variable.h>
#include <pybind11/pybind11.h>
#include <cstdint>
#include <dlfcn.h>
#include <hggc.h>
#include <limits>
#include <stdexcept>
#include <string>

namespace py = pybind11;

struct Driver {
    void* library = dlopen("libhggc.so", RTLD_LAZY | RTLD_LOCAL);
    decltype(&hgLaunchKernelEx) launch = library
        ? reinterpret_cast<decltype(launch)>(dlsym(library, "hgLaunchKernelEx")) : nullptr;
    decltype(&hgCtxGetCurrent) context = library
        ? reinterpret_cast<decltype(context)>(dlsym(library, "hgCtxGetCurrent")) : nullptr;
    decltype(&hgGetErrorString) error = library
        ? reinterpret_cast<decltype(error)>(dlsym(library, "hgGetErrorString")) : nullptr;
};

static Driver& native_driver() {
    static Driver driver;
    return driver;
}

struct LaunchPlan {
    HGfunction function;
    HGlaunchConfig config{};
    bool has_offsets;
};

static py::object make_plan(uintptr_t function, py::tuple grid,
                            py::tuple metadata, bool has_offsets) {
    auto& driver = native_driver();
    if (metadata.size() != 3 || !driver.launch || !driver.context || !driver.error
        || metadata[1].cast<int>() != 1) return py::none();
    auto* plan = new LaunchPlan;
    plan->function = reinterpret_cast<HGfunction>(function);
    plan->config.gridDimX = grid[0].cast<unsigned>();
    plan->config.gridDimY = grid[1].cast<unsigned>();
    plan->config.gridDimZ = grid[2].cast<unsigned>();
    plan->config.blockDimX = 32 * metadata[0].cast<unsigned>();
    plan->config.blockDimY = plan->config.blockDimZ = 1;
    plan->config.sharedMemBytes = metadata[2].cast<unsigned>();
    plan->has_offsets = has_offsets;
    return py::capsule(plan, "thead_unpermute_launch", [](PyObject* capsule) {
        delete static_cast<LaunchPlan*>(
            PyCapsule_GetPointer(capsule, "thead_unpermute_launch"));
    });
}

static bool plain_tensor(py::handle obj) {
    // Tensor subclasses can override Python metadata access. Keep their
    // existing Python entry semantics rather than bypassing those overrides.
    return THPVariable_CheckExact(obj.ptr());
}

static int64_t available(const at::Tensor& t) {
    const __int128 bytes = static_cast<__int128>(t.storage().nbytes())
        - static_cast<__int128>(t.storage_offset()) * t.element_size();
    if (bytes < 0 || bytes > std::numeric_limits<int64_t>::max()) return -1;
    return static_cast<int64_t>(bytes);
}

static bool readable(const at::Tensor& t, __int128 bytes) {
    return bytes >= 0 && bytes <= available(t);
}

static bool inactive_hook(py::handle hook, py::handle chain_type) {
    return hook.is_none()
        || (py::type::of(hook).is(chain_type) && py::len(hook.attr("calls")) == 0);
}

static py::object prepare(py::handle out_obj, py::handle y_obj,
                          py::handle w_obj, py::handle inv_obj,
                          py::handle off_obj, py::dict launchers,
                          py::handle get_device, py::handle get_stream,
                          py::handle hooks, py::handle chain_type) {
    const bool ep = !off_obj.is_none();
    if (!plain_tensor(out_obj) || !plain_tensor(y_obj)
        || !plain_tensor(w_obj) || !plain_tensor(inv_obj)
        || (ep && !plain_tensor(off_obj))) return py::none();
    const auto& out = THPVariable_Unpack(out_obj.ptr());
    const auto& y = THPVariable_Unpack(y_obj.ptr());
    const auto& w = THPVariable_Unpack(w_obj.ptr());
    const auto& inv = THPVariable_Unpack(inv_obj.ptr());
    const at::Tensor* off = ep ? &THPVariable_Unpack(off_obj.ptr()) : nullptr;
    if (!out.is_cuda() || out.dim() < 2 || y.dim() < 1 || w.dim() < 2
        || (ep && off->dim() < 1)) return py::none();
    for (const at::Tensor* t : {&out, &y, &w, &inv, off}) {
        if (!t) continue;
        if (t->device() != out.device() || t->layout() != c10::kStrided
            || t->is_neg() || t->is_conj()) return py::none();
    }
    if (y.scalar_type() != out.scalar_type()) return py::none();
    switch (out.scalar_type()) {
        case at::ScalarType::Half:
        case at::ScalarType::BFloat16:
        case at::ScalarType::Float:
        case at::ScalarType::Float8_e4m3fn:
        case at::ScalarType::Float8_e5m2:
        case at::ScalarType::Byte: break;
        default: return py::none();
    }
    const int64_t n = out.size(0), h = out.size(1), k = w.size(1);
    const int64_t size = out.element_size();
    if ((static_cast<__int128>(y.size(-1)) * size) % 16 != 0
        || n == 0 || h == 0 || h % 4 != 0) return py::none();
    const int64_t width = h / (16 / size) * (16 / size);
    if (width == 0) return py::none();
    const int64_t local = ep ? off->size(0) - 1 : 0;
    if (local < 0) return py::none();
    const __int128 output_bytes = static_cast<__int128>(n) * h * size;
    const __int128 route_bytes = static_cast<__int128>(n) * k * 4;
    const __int128 offset_bytes = ep ? (static_cast<__int128>(local) + 1) * 8 : 0;
    const int64_t y_bytes = available(y);
    if (y_bytes < 0 || !readable(out, output_bytes)
        || !readable(w, route_bytes) || !readable(inv, route_bytes)
        || (ep && !readable(*off, offset_bytes))) return py::none();
    const int64_t rows = y_bytes / (static_cast<__int128>(width) * size);
    const uintptr_t yp = reinterpret_cast<uintptr_t>(y.const_data_ptr());
    const uintptr_t wp = reinterpret_cast<uintptr_t>(w.const_data_ptr());
    const uintptr_t ip = reinterpret_cast<uintptr_t>(inv.const_data_ptr());
    const uintptr_t op = ep ? reinterpret_cast<uintptr_t>(off->const_data_ptr()) : 0;
    const uintptr_t target = reinterpret_cast<uintptr_t>(out.const_data_ptr());
    const __int128 end = static_cast<__int128>(target) + output_bytes;
    auto overlaps = [&](uintptr_t ptr, __int128 bytes) {
        return bytes > 0 && ptr < end
            && target < static_cast<__int128>(ptr) + bytes;
    };
    if (overlaps(yp, y_bytes) || overlaps(wp, route_bytes)
        || overlaps(ip, route_bytes) || overlaps(op, offset_bytes)) return py::none();
    py::object off_alignment = ep ? py::object(py::bool_(op % 16 == 0)) : py::none();
    auto alignment = py::make_tuple(yp % 16 == 0, wp % 16 == 0, ip % 16 == 0,
                                     off_alignment, target % 16 == 0);
    auto key = py::make_tuple(out.device().index(), out_obj.attr("dtype"),
                             n, h, k, local, ep, rows, alignment);
    // Reuse code only. Validate storage and reconstruct every address above,
    // then obtain this thread's current device/stream on every invocation.
    // The plan uses the same HGGC launch ABI as FlagTree, without Python
    // argument packing. Keep the owning runner alive while releasing the GIL.
    PyObject* cached = PyDict_GetItemWithError(launchers.ptr(), key.ptr());
    if (!cached && PyErr_Occurred()) throw py::error_already_set();
    py::object current_device;
    if (cached && !get_stream.is_none()
        && inactive_hook(hooks.attr("launch_enter_hook"), chain_type)
        && inactive_hook(hooks.attr("launch_exit_hook"), chain_type)) {
        current_device = py::reinterpret_steal<py::object>(
            PyObject_CallNoArgs(get_device.ptr()));
        if (!current_device) throw py::error_already_set();
    }
    if (current_device && current_device.cast<int>() == out.device().index()) {
        auto runner = py::reinterpret_borrow<py::object>(cached);
        auto capsule = runner.attr("host_plan");
        if (!capsule.is_none()) {
            auto* plan = static_cast<LaunchPlan*>(
                PyCapsule_GetPointer(capsule.ptr(), "thead_unpermute_launch"));
            if (!plan) throw py::error_already_set();
            auto stream = py::reinterpret_steal<py::object>(PyObject_CallOneArg(
                get_stream.ptr(), PyTuple_GET_ITEM(key.ptr(), 0)));
            if (!stream) throw py::error_already_set();
            HGlaunchConfig config = plan->config;
            config.hStream = reinterpret_cast<HGstream>(stream.cast<uintptr_t>());
            uintptr_t y_arg = yp, w_arg = wp, inv_arg = ip, off_arg = op;
            uintptr_t out_arg = target, global_scratch = 0, profile_scratch = 0;
            void* params[7] = {&y_arg, &w_arg, &inv_arg};
            int count = 3;
            if (plan->has_offsets) params[count++] = &off_arg;
            params[count++] = &out_arg;
            params[count++] = &global_scratch;
            params[count++] = &profile_scratch;
            auto& driver = native_driver();
            HGcontext context = nullptr;
            HGresult status;
            {
                py::gil_scoped_release release;
                status = driver.context(&context);
                if (status == HGGC_SUCCESS && context) {
                    status = driver.launch(&config, plan->function, params, nullptr);
                }
            }
            if (status != HGGC_SUCCESS) {
                const char* message = "unknown error";
                driver.error(status, &message);
                throw std::runtime_error(std::string("PPU moe_unpermute: ") + message);
            }
            if (context) return py::bool_(true);
        }
    }
    // Only the general launcher needs boxed pointers. The native plan above
    // consumes the freshly validated C++ addresses directly.
    py::object off_address = ep ? py::object(py::int_(op)) : py::none();
    return py::make_tuple(key, py::make_tuple(yp, wp, ip, off_address, target));
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("prepare", &prepare);
    m.def("make_plan", &make_plan);
}
"""


def _python_metadata(*args):
    return None


def _initialize_host_prepare():
    global _host_prepare, _host_make_plan
    with _compile_lock:
        if _host_prepare is None:
            try:
                from torch.utils.cpp_extension import load_inline

                bridge = load_inline(
                    name="_fg_thead_moe_unpermute_host",
                    cpp_sources=_HOST_SOURCE,
                    extra_cflags=["-O3"],
                    extra_include_paths=[
                        str(
                            Path(os.environ.get("PPU_SDK", "/usr/local/PPU_SDK"))
                            / "include"
                        )
                    ],
                    extra_ldflags=["-ldl"],
                    with_cuda=False,
                    no_implicit_headers=True,
                )
                _host_prepare = bridge.prepare
                _host_make_plan = bridge.make_plan
            except Exception as exc:
                logging.getLogger(__name__).warning(
                    "PPU moe_unpermute metadata bridge unavailable; "
                    "using Python validation: %s",
                    exc,
                )
                _host_prepare = _python_metadata


def _prepare_launcher(y, w, inv, off, out, n, h, k, local, rows, addresses, key=None):
    ep = off is not None
    if key is None:
        alignment = tuple(p % 16 == 0 if p is not None else None for p in addresses)
        key = (out.device.index, out.dtype, n, h, k, local, ep, rows, alignment)
    runner = _launchers.get(key)
    if runner is None:
        if _get_current_device() != out.device.index:
            with runtime.torch_device_fn.device(out.device):
                return _prepare_launcher(
                    y, w, inv, off, out, n, h, k, local, rows, addresses, key
                )
        with _compile_lock:
            runner = _launchers.get(key)
            if runner is None:
                entry = _unpermute
                fp8 = out.dtype in (torch.float8_e4m3fn, torch.float8_e5m2)
                lookup = fp8 and n * h >= 1048576
                tiled = out.dtype == torch.uint8 and k >= 4 and n * h >= 16777216
                # All element offsets below are proven to fit signed i32. Keep
                # FP8/UINT8 conversions, small inputs and wide storage on
                # their original general kernels.
                stream = (
                    out.dtype in (torch.float16, torch.bfloat16, torch.float32)
                    and h >= 1024
                    and n * h >= 1048576
                    and k <= 8
                    and max(rows * h, n * h, n * k) < 2147483648
                )
                e4 = out.dtype == torch.float8_e4m3fn
                if fp8:
                    entry = _unpermute_fp8_lookup if lookup else _unpermute_fp8
                    if lookup or e4:
                        y = triton.reinterpret(y, tl.uint8)
                        out = triton.reinterpret(out, tl.uint8)
                elif tiled:
                    entry = _unpermute_tiled
                elif stream:
                    entry = _unpermute_stream
                if w.dtype != torch.float32:
                    w = triton.reinterpret(w, tl.float32)
                if inv.dtype != torch.int32:
                    inv = triton.reinterpret(inv, tl.int32)
                if ep and off.dtype != torch.int64:
                    off = triton.reinterpret(off, tl.int64)
                constants = (n, h, k, local, ep, rows, e4 if lookup else False)

                def grid_fn(meta):
                    if stream and k > 2:
                        return (n * triton.cdiv(h, meta["B"]), 1, 1)
                    return (
                        triton.cdiv(n, meta["T"]) if tiled else n,
                        triton.cdiv(h, meta["B"]),
                        1,
                    )

                compiled, meta = entry.run(
                    y,
                    w,
                    inv,
                    off,
                    out,
                    *constants,
                    grid=grid_fn,
                    enable_fp_fusion=True,
                    warmup=False,
                )
                runner = compiled[grid_fn(meta)]
                runner.constants = (*constants, meta["B"])
                if tiled:
                    runner.constants = (*runner.constants, meta["T"])
                runner.grid = grid_fn(meta)
                launcher = compiled.run
                # This is FlagTree's PPU launcher ABI, not the NVIDIA binding.
                # Retain the full launcher for other versions, descriptors,
                # scratch allocations, and active instrumentation hooks.
                direct = (
                    type(launcher).__module__ == "triton.backends.ppu.driver"
                    and getattr(launcher, "global_scratch_size", 1) == 0
                    and getattr(launcher, "profile_scratch_size", 1) == 0
                    and not any(
                        str(s).startswith("tensordesc")
                        for s in compiled.src.signature.values()
                    )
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
                runner.host_plan = (
                    _host_make_plan(
                        compiled.function, runner.grid, compiled.packed_metadata, ep
                    )
                    if direct
                    and _host_make_plan is not None
                    and not getattr(launcher, "launch_cooperative_grid", False)
                    and not getattr(launcher, "launch_pdl", False)
                    and all(
                        str(signature).startswith("*") or str(signature) == "constexpr"
                        for signature in compiled.src.signature.values()
                    )
                    else None
                )
                runner.launch_config = dict(
                    kernel=compiled.name, grid=runner.grid, **meta
                )
                if len(_launchers) >= 1024:
                    _launchers.clear()
                _launchers[key] = runner
    return runner


def _run_prepared(runner, addresses, device):
    if _get_current_device() != device:
        with runtime.torch_device_fn.device(device):
            return _run_prepared(runner, addresses, device)
    stream = (
        _get_raw_stream(device)
        if _get_raw_stream is not None
        else runtime.torch_device_fn.current_stream(device).cuda_stream
    )
    args = (*addresses, *runner.constants)
    enter = triton_knobs.runtime.launch_enter_hook
    exit = triton_knobs.runtime.launch_exit_hook
    if (
        runner.native_launch is not None
        and (enter is None or type(enter) is triton_knobs.HookChain and not enter.calls)
        and (exit is None or type(exit) is triton_knobs.HookChain and not exit.calls)
    ):
        runner.native_launch(*runner.grid, stream, *runner.native_args, *args)
    else:
        runner(*args, stream=stream)


def _launch(y, w, inv, off, out, n, h, k, local, rows, addresses):
    if addresses is None:
        addresses = (
            y.data_ptr(),
            w.data_ptr(),
            inv.data_ptr(),
            off.data_ptr() if off is not None else None,
            out.data_ptr(),
        )
    runner = _prepare_launcher(y, w, inv, off, out, n, h, k, local, rows, addresses)
    _run_prepared(runner, addresses, out.device.index)


def moe_unpermute(
    out: torch.Tensor,
    permuted_hidden_states: torch.Tensor,
    topk_weights: torch.Tensor,
    inv_permuted_idx: torch.Tensor,
    expert_first_token_offset: torch.Tensor | None = None,
) -> None:
    """Write the native vLLM 0.32 weighted expert reduction to ``out``.

    PPU: FP16/BF16/FP32, FP8 E4M3FN/E5M2 and UINT8. FP8 output
    saturates finite; UINT8 uses CUDA's float-to-u32 conversion then narrowing.
    Like native, shapes only supply N=out.size(0), H=out.size(1),
    K=weights.size(1) and the offset index=offsets.size(0)-1. Tensor strides
    are ignored: all data is accessed linearly from data_ptr(). Weights,
    inverse indices and offsets are interpreted as float32/int32/int64 bytes.
    This is native storage behavior, not logical strided-tensor arithmetic.
    Lazy negative/conjugate bits are first materialized by preserve-format
    copies, as in PyTorch's native custom-op dispatcher.

    Compact EP buffers, disjoint shared storage, storage offsets and tensors
    carrying requires_grad are accepted. Overlapping reads are snapshotted.
    This forward-only API does not provide an autograd formula. Returns None.
    Native out-of-storage/cross-device accesses remain unsupported. Routing
    indices/offset values must describe valid readable storage, as in vLLM.
    """
    if runtime.device.vendor_name == "thead":
        if _host_prepare is None:
            _initialize_host_prepare()
        prepared = _host_prepare(
            out,
            permuted_hidden_states,
            topk_weights,
            inv_permuted_idx,
            expert_first_token_offset,
            _launchers,
            _get_current_device,
            _get_raw_stream,
            triton_knobs.runtime,
            triton_knobs.HookChain,
        )
        if prepared is True:
            return
        if prepared is not None:
            key, addresses = prepared
            runner = _launchers.get(key)
            if runner is None:
                runner = _prepare_launcher(
                    permuted_hidden_states,
                    topk_weights,
                    inv_permuted_idx,
                    expert_first_token_offset,
                    out,
                    key[2],
                    key[3],
                    key[4],
                    key[5],
                    key[7],
                    addresses,
                    key,
                )
            _run_prepared(runner, addresses, key[0])
            return
    y, w, inv, off = (
        permuted_hidden_states,
        topk_weights,
        inv_permuted_idx,
        expert_first_token_offset,
    )
    # Keep native Python-entry order and its alignment assertion.
    k = w.size(1)
    width = y.size(-1)
    assert (
        width * y.element_size()
    ) % 16 == 0, "unpermue kernel need hidden dim align to 16B"
    if y.dtype != out.dtype:
        raise RuntimeError("permuted_hidden_states dtype must be same as hidden_states")
    dtype = out.dtype
    if dtype not in _SUPPORTED_DTYPES:
        raise RuntimeError("[moe permute]data type dispatch fail!")
    vendor = runtime.device.vendor_name
    if vendor != "thead" or out.device.type != "cuda":
        raise NotImplementedError("PPU moe_unpermute requires T-Head hardware")
    device = out.device
    if (
        y.device != device
        or w.device != device
        or inv.device != device
        or (off is not None and off.device != device)
    ):
        raise NotImplementedError("native cross-device raw-pointer access is undefined")
    # PyTorch's native custom-op dispatcher materializes lazy negative/conjugate
    # view bits before calling CUDA, using preserve-format copies. clone/copy_
    # are permitted memory operations, and match that dispatch normalization.
    original_out = out
    # Activation/output dtypes are real; only metadata may be conjugated.
    if out.is_neg():
        out = out.clone()
    if y.is_neg():
        y = y.clone()
    if w.is_neg() or w.is_conj():
        w = w.clone()
    if inv.is_neg() or inv.is_conj():
        inv = inv.clone()
    if off is not None and (off.is_neg() or off.is_conj()):
        off = off.clone()
    n, h = out.size(0), out.size(1)
    if n == 0 or h == 0:
        return
    size = out.element_size()
    output_bytes = n * h * size
    _check_storage(out, output_bytes)
    y_bytes = _available(y)
    if h % 4:
        raise NotImplementedError(
            "native CUDA asserts that output width is divisible by 4"
        )
    vector_width = h // (16 // size) * (16 // size)
    if vector_width == 0:
        return
    rows = y_bytes // (vector_width * size)
    local = 0 if off is None else off.size(0) - 1
    if local < 0:
        raise NotImplementedError("native expert offset index precedes backing storage")
    weights_bytes, inverse_bytes = n * k * 4, n * k * 4
    offset_bytes = 0 if off is None else (local + 1) * 8
    _check_storage(w, weights_bytes)
    _check_storage(inv, inverse_bytes)
    if off is not None:
        _check_storage(off, offset_bytes)
    # Resolve current pointers once; alias/storage decisions are never cached.
    target = out.data_ptr()
    end = target + output_bytes
    yp, wp, ip = y.data_ptr(), w.data_ptr(), inv.data_ptr()
    op = off.data_ptr() if off is not None else 0
    addresses = (yp, wp, ip, op if off is not None else None, target)
    if (
        (yp < end and target < yp + y_bytes)
        or (wp < end and target < wp + weights_bytes)
        or (ip < end and target < ip + inverse_bytes)
        or (op < end and target < op + offset_bytes)
    ):
        y = _snapshot_if_overlap(y, target, output_bytes, y_bytes)
        w = _snapshot_if_overlap(w, target, output_bytes, weights_bytes)
        inv = _snapshot_if_overlap(inv, target, output_bytes, inverse_bytes)
        if off is not None:
            off = _snapshot_if_overlap(off, target, output_bytes, offset_bytes)
        addresses = None
    if _get_current_device() == device.index:
        _launch(y, w, inv, off, out, n, h, k, local, rows, addresses)
    else:
        with runtime.torch_device_fn.device(device):
            _launch(y, w, inv, off, out, n, h, k, local, rows, addresses)
    if out is not original_out:
        with torch.no_grad():
            original_out.copy_(out)
