# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors

import logging
import os
import sys
from functools import lru_cache, partial
from pathlib import Path

import torch
import triton
import triton.language as tl

from flaggems_vllm import runtime
from flaggems_vllm.runtime.backend._ascend.ops.per_token_group_quant_fp8 import (
    _f32_to_fp8_e4m3fn,
)

logger = logging.getLogger(__name__)
_last_plan = None


try:
    from triton.backends.ascend.compiler import NPUOptions
except ImportError:
    NPUOptions = None

_C128_GRID_OPTIONS = (
    {"enable_auto_blockify": False}
    if hasattr(NPUOptions, "enable_auto_blockify")
    else {}
)

try:
    from triton.language.extra.cann.extension import insert_slice as _insert_slice
except ImportError:
    _insert_slice = None


# Ascend flattens all grid dimensions into a 16-bit coreDim.
_MAX_GRID = 65535


@triton.jit
def _compress_c128_strided(
    State,
    Request,
    Position,
    Slot,
    Table,
    Work,
    N: tl.constexpr,
    N_REQ: tl.constexpr,
    TABLE_WIDTH: tl.constexpr,
    N_PAGES: tl.constexpr,
    STATE_PAGE: tl.constexpr,
    STATE_ROW: tl.constexpr,
    STATE_COL: tl.constexpr,
    REQ_STRIDE: tl.constexpr,
    POS_STRIDE: tl.constexpr,
    SLOT_STRIDE: tl.constexpr,
    TABLE_ROW: tl.constexpr,
    TABLE_COL: tl.constexpr,
    WORK_ROW: tl.constexpr,
    WORK_COL: tl.constexpr,
    BLOCK_D: tl.constexpr,
    PAGE_GATHER: tl.constexpr,
    COMPRESS_KERNEL: tl.constexpr,
):
    tiles: tl.constexpr = 512 // BLOCK_D
    first_row = tl.program_id(0).to(tl.int64) // tiles
    # Whole rows per wave preserve the feature tile selected by the inlined
    # kernel's program_id. Advance only the tensors indexed by token.
    for row in range(first_row, N, tl.num_programs(0) // tiles):
        base = row - first_row
        COMPRESS_KERNEL(
            State,
            Request + base * REQ_STRIDE,
            Position + base * POS_STRIDE,
            Slot + base * SLOT_STRIDE,
            Table,
            Work + base * WORK_ROW,
            N,
            N_REQ,
            TABLE_WIDTH,
            N_PAGES,
            STATE_PAGE,
            STATE_ROW,
            STATE_COL,
            REQ_STRIDE,
            POS_STRIDE,
            SLOT_STRIDE,
            TABLE_ROW,
            TABLE_COL,
            WORK_ROW,
            WORK_COL,
            BLOCK_D,
            PAGE_GATHER,
        )


@triton.jit
def _encode_group(x, FP8_MAX: tl.constexpr):
    if FP8_MAX < 448.0:
        x = tl.minimum(tl.maximum(x, 0.0 - FP8_MAX), FP8_MAX)
    else:
        x = tl.minimum(tl.maximum(x, -448.0), 448.0)
    return _f32_to_fp8_e4m3fn(x)


@triton.jit
def _write_bf16(ptr, index, values):
    bits = values.to(tl.float32).to(tl.int32, bitcast=True)
    tl.store(ptr + index * 2, ((bits >> 16) & 255).to(tl.uint8))
    tl.store(ptr + index * 2 + 1, ((bits >> 24) & 255).to(tl.uint8))


@triton.jit
def _store_c128_kernel(
    Work,
    Position,
    Slot,
    Weight,
    Rotary,
    Cache,
    KvSlot,
    Scale,
    eps,
    N: tl.constexpr,
    WORK_ROW: tl.constexpr,
    WORK_COL: tl.constexpr,
    POS_STRIDE: tl.constexpr,
    SLOT_STRIDE: tl.constexpr,
    W_STRIDE: tl.constexpr,
    ROTARY_ROW: tl.constexpr,
    ROTARY_COL: tl.constexpr,
    ROTARY_LEN: tl.constexpr,
    KV_STRIDE: tl.constexpr,
    N_PAGES: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    PAGE_BYTES: tl.constexpr,
    ROW_BYTES: tl.constexpr,
    SCALE_DIM: tl.constexpr,
    FULL: tl.constexpr,
    FP8: tl.constexpr,
    HAS_SCALE: tl.constexpr,
    FP8_MAX: tl.constexpr,
):
    for item in range(tl.program_id(0).to(tl.int64), N * 8, tl.num_programs(0)):
        token = item // 8
        group = (item % 8).to(tl.int32)
        slot = tl.load(Slot + token * SLOT_STRIDE)
        position = tl.load(Position + token * POS_STRIDE)
        dst = tl.load(KvSlot + token * KV_STRIDE)
        rotary_pos = position - 127
        active = (slot >= 0) & (position >= 127) & ((position & 127) == 127)
        active &= (dst >= 0) & (dst < N_PAGES * PAGE_SIZE) & (rotary_pos < ROTARY_LEN)
        if active:
            work = Work + token * WORK_ROW
            row = tl.load(work + tl.arange(0, 512).to(tl.int64) * WORK_COL)
            rrms = tl.rsqrt(tl.sum(row * row, 0) * (1.0 / 512.0) + eps)
            dst_row = dst % PAGE_SIZE
            page = Cache + (dst // PAGE_SIZE) * PAGE_BYTES
            payload = page + dst_row * ROW_BYTES
            scale_row = page + PAGE_SIZE * ROW_BYTES + dst_row * SCALE_DIM
            scale_inv = 1.0
            if HAS_SCALE:
                scale_inv = 1.0 / tl.load(Scale)
            if group == 7:
                pair = tl.arange(0, 32)
                even_col = (448 + pair * 2).to(tl.int64)
                odd_col = even_col + 1
                even = tl.load(work + even_col * WORK_COL) * rrms
                odd = tl.load(work + odd_col * WORK_COL) * rrms
                even *= tl.load(Weight + even_col * W_STRIDE).to(tl.float32)
                odd *= tl.load(Weight + odd_col * W_STRIDE).to(tl.float32)
                cs = Rotary + rotary_pos * ROTARY_ROW + pair.to(tl.int64) * ROTARY_COL
                cosine = tl.load(cs)
                sine = tl.load(cs + 32 * ROTARY_COL)
                real = (even * cosine - odd * sine).to(tl.bfloat16)
                imag = (even * sine + odd * cosine).to(tl.bfloat16)
                if FULL and FP8:
                    tl.store(
                        payload + even_col,
                        _encode_group(real.to(tl.float32) * scale_inv, FP8_MAX),
                    )
                    tl.store(
                        payload + odd_col,
                        _encode_group(imag.to(tl.float32) * scale_inv, FP8_MAX),
                    )
                else:
                    if FULL:
                        tail = payload + 896
                    else:
                        tail = payload + 448
                        tl.store(scale_row + 7, 0)
                    _write_bf16(tail, pair * 2, real)
                    _write_bf16(tail, pair * 2 + 1, imag)
            else:
                col = group * 64 + tl.arange(0, 64)
                x = tl.load(work + col.to(tl.int64) * WORK_COL) * rrms
                x *= tl.load(Weight + col.to(tl.int64) * W_STRIDE).to(tl.float32)
                rounded = x.to(tl.bfloat16)
                if FULL and not FP8:
                    _write_bf16(payload, col, rounded)
                else:
                    group_f32 = rounded.to(tl.float32)
                    if FULL:
                        scaled = group_f32 * scale_inv
                    else:
                        raw_scale = tl.maximum(
                            tl.max(tl.abs(group_f32), 0) / FP8_MAX, 1e-4
                        )
                        bits = raw_scale.to(tl.int32, bitcast=True)
                        code = ((bits + 0x7FFFFF) >> 23) & 255
                        inv = ((254 - code) << 23).to(tl.float32, bitcast=True)
                        scaled = group_f32 * inv
                        tl.store(scale_row + group, code.to(tl.uint8))
                    tl.store(payload + col, _encode_group(scaled, FP8_MAX))


if _insert_slice is None:

    @triton.jit
    def _with_rope_tail(x, tail, col):
        return tl.where(col >= 448, tl.gather(tail, col % 64, 0), x)

else:

    @triton.jit
    def _with_rope_tail(x, tail, col):
        return _insert_slice(x, tail, [448], [64], [1])


@triton.jit
def _store_c128_row(
    Work,
    Position,
    Slot,
    Weight,
    Rotary,
    Cache,
    KvSlot,
    Scale,
    eps,
    N: tl.constexpr,
    WORK_ROW: tl.constexpr,
    WORK_COL: tl.constexpr,
    POS_STRIDE: tl.constexpr,
    SLOT_STRIDE: tl.constexpr,
    W_STRIDE: tl.constexpr,
    ROTARY_ROW: tl.constexpr,
    ROTARY_COL: tl.constexpr,
    ROTARY_LEN: tl.constexpr,
    KV_STRIDE: tl.constexpr,
    N_PAGES: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    PAGE_BYTES: tl.constexpr,
    ROW_BYTES: tl.constexpr,
    SCALE_DIM: tl.constexpr,
    FULL: tl.constexpr,
    FP8: tl.constexpr,
    HAS_SCALE: tl.constexpr,
    FP8_MAX: tl.constexpr,
):
    # A single program owns the whole row, including RoPE and all scale bytes.
    token = tl.program_id(0).to(tl.int64)
    pos = tl.load(Position + token * POS_STRIDE)
    slot = tl.load(Slot + token * SLOT_STRIDE)
    destination = tl.load(KvSlot + token * KV_STRIDE)
    rotary_pos = pos - 127
    active = (
        (slot >= 0)
        & (pos >= 127)
        & ((pos & 127) == 127)
        & (destination >= 0)
        & (destination < N_PAGES * PAGE_SIZE)
        & (rotary_pos < ROTARY_LEN)
    )
    if active:
        col = tl.arange(0, 512)
        work = Work + token * WORK_ROW
        values = tl.load(work + col.to(tl.int64) * WORK_COL)
        rrms = tl.rsqrt(tl.sum(values * values, 0) * (1.0 / 512.0) + eps)
        x = values * rrms * tl.load(Weight + col.to(tl.int64) * W_STRIDE).to(tl.float32)
        pair = tl.arange(0, 32)
        even = tl.gather(x, 448 + pair * 2, 0)
        odd = tl.gather(x, 449 + pair * 2, 0)
        rotary = Rotary + rotary_pos * ROTARY_ROW + pair.to(tl.int64) * ROTARY_COL
        cosine = tl.load(rotary)
        sine = tl.load(rotary + 32 * ROTARY_COL)
        real = even * cosine - odd * sine
        imag = even * sine + odd * cosine
        tail = tl.interleave(real, imag)
        rounded = _with_rope_tail(x, tail, col).to(tl.bfloat16)
        page = Cache + (destination // PAGE_SIZE) * PAGE_BYTES
        row = destination % PAGE_SIZE
        payload = page + row * ROW_BYTES
        if FULL and FP8:
            scale_inv = 1.0
            if HAS_SCALE:
                scale_inv = 1.0 / tl.load(Scale)
            tl.store(
                payload + col,
                _encode_group(rounded.to(tl.float32) * scale_inv, FP8_MAX),
            )
        else:
            bits = rounded.to(tl.float32).to(tl.int32, bitcast=True)
            encoded = tl.interleave(
                (bits >> 16).to(tl.uint8), (bits >> 24).to(tl.uint8)
            )
            offset = tl.arange(0, 1024)
            if FULL:
                tl.store(payload + offset, encoded)
            else:
                tl.store(payload + offset - 448, encoded, offset >= 896)
                groups = tl.reshape(rounded.to(tl.float32), (8, 64))
                scales = tl.maximum(tl.max(tl.abs(groups), 1) / FP8_MAX, 1e-4)
                code = ((scales.to(tl.int32, bitcast=True) + 0x7FFFFF) >> 23) & 255
                scale_inv = ((254 - code) << 23).to(tl.float32, bitcast=True)
                quantized = tl.reshape(groups * scale_inv[:, None], (512,))
                tl.store(payload + col, _encode_group(quantized, FP8_MAX), col < 448)
                group = tl.arange(0, 8)
                tl.store(
                    page + PAGE_SIZE * ROW_BYTES + row * SCALE_DIM + group,
                    tl.where(group < 7, code, 0).to(tl.uint8),
                )


_QUEUE_SOURCE = r"""
// SPDX-License-Identifier: Apache-2.0
#include <array>
#include <cstdint>
#include <memory>
#include <vector>
#include <pybind11/pybind11.h>
#include <runtime/runtime/rt.h>
#include <torch/csrc/Exceptions.h>
#include <torch/csrc/autograd/python_variable.h>
#include <torch_npu/csrc/core/npu/NPUCachingAllocator.h>
#include <torch_npu/csrc/core/npu/NPUGraphsUtils.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>

namespace py = pybind11;

struct CompressArgs {
    uint64_t control{};
    void *lock{}, *workspace{};
    std::array<uintptr_t, 6> pointers{};
    uint32_t x{}, y{1}, z{1};
};
struct StoreArgs {
    uint64_t control{};
    void *lock{}, *workspace{};
    std::array<uintptr_t, 8> pointers{};
    float eps{};
    uint32_t x{}, y{1}, z{1};
};
static_assert(offsetof(CompressArgs, x) == 72 && sizeof(CompressArgs) == 88);
static_assert(offsetof(StoreArgs, eps) == 88 && sizeof(StoreArgs) == 104);

struct Geometry {
    at::ScalarType dtype;
    std::vector<int64_t> sizes, strides;
};

// Keep this order in sync with the normalized public Python signature.
enum Slot {
    State, Request, Position, StateSlot, Table, StateBlock, Work, Weight, Eps,
    Rotary, Cache, DestSlot, CacheBlock, CacheStride, HeadSize, StateWidth,
    RopeDim, Fp8Max, QuantBlock, TokenStride, ScaleDim, CompressRatio, Overlap,
    StoreFull, StoreFp8, Scale, ArgumentCount
};

struct LaunchPlan {
    uintptr_t compress, store;
    uint32_t compress_grid, store_grid;
    float eps;
    bool has_control;
    c10::Device device;
    std::vector<Geometry> geometry;
    py::tuple options;
    py::object hooks_allow_launch;
};

static PyObject *try_launch(PyObject *capsule, PyObject *const *args, Py_ssize_t nargs) {
    HANDLE_TH_ERRORS
    auto *plan = static_cast<LaunchPlan *>(PyCapsule_GetPointer(capsule, "flaggems.c128"));
    if (!plan) return nullptr;
    const size_t count = plan->geometry.size();
    // The public signature has 26 normalized positional arguments. Internal
    // callers can also supply the geometry-checked tensor tuple.
    const bool flat = nargs == ArgumentCount;
    if (flat) {
        constexpr size_t options[] = {StateBlock, Eps, CacheBlock, CacheStride, HeadSize,
            StateWidth, RopeDim, Fp8Max, QuantBlock, TokenStride, ScaleDim, CompressRatio,
            Overlap, StoreFull, StoreFp8};
        for (size_t i = 0; i < 15; ++i) {
            PyObject *actual = args[options[i]];
            PyObject *expected = PyTuple_GET_ITEM(plan->options.ptr(), i);
            if (actual == expected) continue;
            if (Py_TYPE(actual) != Py_TYPE(expected) ||
                !(PyLong_CheckExact(actual) || PyFloat_CheckExact(actual))) Py_RETURN_FALSE;
            int equal = PyObject_RichCompareBool(actual, expected, Py_EQ);
            if (equal < 0) return nullptr;
            if (!equal) Py_RETURN_FALSE;
        }
        if ((args[StoreFp8] == Py_True && args[Scale] != Py_None) != (count == 11)) Py_RETURN_FALSE;
    } else if (nargs != 1 || !PyTuple_CheckExact(args[0]) ||
               static_cast<size_t>(PyTuple_GET_SIZE(args[0])) != count) {
        Py_RETURN_FALSE;
    }
    auto hooks = py::reinterpret_steal<py::object>(PyObject_CallNoArgs(plan->hooks_allow_launch.ptr()));
    if (!hooks) return nullptr;
    if (hooks.ptr() != Py_True) Py_RETURN_FALSE;
    auto stream = c10_npu::getCurrentNPUStream();
    if (stream.device_index() != plan->device.index()) Py_RETURN_FALSE;
    const auto handle = stream.stream(false);
    aclmdlRICaptureStatus status{};
    aclmdlRI model{};
    if (aclmdlRICaptureGetInfo(handle, &status, &model) != ACL_SUCCESS ||
        status != ACL_MODEL_RI_CAPTURE_STATUS_NONE) Py_RETURN_FALSE;
    constexpr size_t slots[] = {State, Request, Position, StateSlot, Table, Work,
                                Weight, Rotary, Cache, DestSlot, Scale};
    auto owners = std::make_shared<std::array<at::Tensor, 11>>();
    std::array<uintptr_t, 11> p{};
    for (size_t i = 0; i < count; ++i) {
        PyObject *arg = flat ? args[slots[i]] : PyTuple_GET_ITEM(args[0], i);
        if (!THPVariable_CheckExact(arg)) Py_RETURN_FALSE;
        const auto &t = THPVariable_Unpack(arg);
        const auto &g = plan->geometry[i];
        if (t.layout() != at::kStrided || t.device() != plan->device ||
            t.scalar_type() != g.dtype || t.is_conj() || t.is_neg() ||
            !t.sizes().equals(g.sizes) || !t.strides().equals(g.strides)) Py_RETURN_FALSE;
        p[i] = reinterpret_cast<uintptr_t>(t.const_data_ptr());
        if (p[i] & 15) Py_RETURN_FALSE;
        (*owners)[i] = t;
    }
    for (size_t i = 0; i < count; ++i)
        c10_npu::NPUCachingAllocator::recordStream((*owners)[i].storage().data_ptr(), stream);
    CompressArgs c;
    c.pointers = {p[0], p[1], p[2], p[3], p[4], p[5]};
    c.x = plan->compress_grid;
    StoreArgs s;
    s.pointers = {p[5], p[2], p[3], p[6], p[7], p[8], p[9], count == 11 ? p[10] : p[5]};
    s.eps = plan->eps;
    s.x = plan->store_grid;
    auto compress = plan->compress, store = plan->store;
    const auto has_control = plan->has_control;
    static const std::string name("flaggems_split_kv_compress_c128");
    at_npu::native::OpCommand::RunOpApiV3(name, [c, s, compress, store, handle, owners, has_control]() mutable -> int {
        // Keep each invocation's storage live through ordered submission.
        (void)owners;
        // The SIMD launch ABI has an optional leading FFTS control pointer.
        const size_t prefix = has_control ? 0 : sizeof(c.control);
        if (has_control) {
            uint32_t size{};
            auto rc = rtGetC2cCtrlAddr(&c.control, &size);
            if (rc != RT_ERROR_NONE) return rc;
            s.control = c.control;
        }
        auto rc = rtKernelLaunch(reinterpret_cast<const void*>(compress), c.x,
                                 reinterpret_cast<char*>(&c) + prefix,
                                 sizeof(c) - prefix, nullptr, handle);
        if (rc != RT_ERROR_NONE) return rc;
        return rtKernelLaunch(reinterpret_cast<const void*>(store), s.x,
                              reinterpret_cast<char*>(&s) + prefix,
                              sizeof(s) - prefix, nullptr, handle);
    }, false, &stream);
    Py_RETURN_TRUE;
    END_HANDLE_TH_ERRORS
}

py::object bind(uintptr_t compress, uintptr_t store, uint32_t c_grid, uint32_t s_grid,
                py::tuple tensors, py::tuple options, bool has_control, py::object hooks) {
    const size_t count = tensors.size();
    if ((count != 10 && count != 11) || options.size() != 16) return py::none();
    const auto device = THPVariable_Unpack(tensors[0].ptr()).device();
    if (device.type() != c10::DeviceType::PrivateUse1) return py::none();
    std::vector<Geometry> geometry;
    for (auto tensor : tensors) {
        if (!THPVariable_CheckExact(tensor.ptr())) return py::none();
        const auto& t = THPVariable_Unpack(tensor.ptr());
        if (t.layout() != at::kStrided || t.device() != device ||
            t.is_conj() || t.is_neg()) return py::none();
        geometry.push_back({t.scalar_type(), t.sizes().vec(), t.strides().vec()});
    }
    auto plan = std::unique_ptr<LaunchPlan>(new LaunchPlan{
        compress, store, c_grid, s_grid, options[1].cast<float>(), has_control, device,
        std::move(geometry), options, hooks});
    py::capsule self(plan.get(), "flaggems.c128", [](PyObject *o) {
        delete static_cast<LaunchPlan *>(PyCapsule_GetPointer(o, "flaggems.c128"));
    });
    plan.release();
    static PyMethodDef method = {"try_launch", reinterpret_cast<PyCFunction>(try_launch), METH_FASTCALL, nullptr};
    auto fn = py::reinterpret_steal<py::object>(PyCFunction_NewEx(&method, self.ptr(), nullptr));
    if (!fn) throw py::error_already_set();
    return fn;
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("bind", &bind); }
"""


@lru_cache(maxsize=16)
def _c128_vector_cores(device):
    try:
        from triton.backends.ascend.driver import NPUUtils

        with torch.npu.device(device):
            cores = NPUUtils().get_aivector_core_num()
    except (ImportError, AttributeError):
        return _MAX_GRID
    return cores if 0 < cores <= _MAX_GRID else _MAX_GRID


@lru_cache(maxsize=1)
def _queue_builder():
    import torch_npu
    from torch.utils.cpp_extension import load_inline

    cann = Path(
        os.getenv("ASCEND_HOME_PATH", "/usr/local/Ascend/ascend-toolkit/latest")
    )
    npu = Path(torch_npu.__file__).parent
    try:
        return load_inline(
            name="flaggems_sparse_c128_queue",
            cpp_sources=_QUEUE_SOURCE,
            extra_cflags=["-O2"],
            extra_include_paths=[
                str(cann / "include"),
                str(cann / "pkg_inc"),
                str(cann / "pkg_inc/profiling"),
                str(npu / "include"),
            ],
            extra_ldflags=[
                f"-L{npu}/lib",
                f"-L{cann}/lib64",
                "-ltorch_npu",
                "-lruntime",
                "-lascendcl",
            ],
            with_cuda=False,
            no_implicit_headers=True,
        ).bind
    except (ImportError, OSError, RuntimeError, TypeError) as exc:
        logging.getLogger(__name__).debug("C128 queue unavailable: %s", exc)
        return None


def _hooks_allow_launch(jits):
    hooks = triton.knobs.runtime
    return not (
        getattr(hooks.launch_enter_hook, "calls", True)
        or getattr(hooks.launch_exit_hook, "calls", True)
        or hooks.debug
        or hooks.jit_cache_hook
        or hooks.jit_post_compile_hook
        or getattr(sys.modules.get("flagtree._flagprism"), "_components", None)
        or jits[0].pre_run_hooks
        or jits[1].pre_run_hooks
        or jits[0].debug
        or jits[1].debug
        or torch.autograd._profiler_enabled()  # allow-torch-compute: profiler state query
    )


class _AscendPlan:
    def __init__(
        self, tensors, options, compress, store, bind, c_grid, s_grid, has_control
    ):
        self.options = options
        self.kernels = (compress, store)
        self.jits = (compress.src.fn, store.src.fn)
        self.run = bind(
            compress.function,
            store.function,
            c_grid,
            s_grid,
            tensors,
            options,
            has_control,
            partial(_hooks_allow_launch, self.jits),
        )

    def try_launch(self, tensors, options):
        return self.options == options and self.run(tensors)


def _make_ascend_plan(tensors, options, compress, store, c_grid, s_grid):
    try:
        return _bind_plan(tensors, options, compress, store, c_grid, s_grid)
    except (ImportError, AttributeError, TypeError):
        # Other compiler builds retain the standard Triton launcher.
        return None


def _bind_plan(tensors, options, compress, store, c_grid, s_grid):
    from triton.backends.ascend import utils

    # Only the queue shortcut depends on this FlagTree launcher ABI. The
    # tiled kernels and core-aware grids use the normal launcher on other builds.
    if (
        triton.__version__ != "3.5.1"
        or getattr(utils, "backend_policy", None) != "torch_npu"
        or any(type(x) not in (bool, int, float) for x in options)
        or any(type(x) is not bool for x in options[12:])
        or torch.autograd._profiler_enabled()  # allow-torch-compute: profiler state query
        or torch.npu.is_current_stream_capturing()  # allow-torch-compute: stream metadata
        or any(type(x) is not torch.Tensor or x.data_ptr() % 16 for x in tensors)
    ):
        return None
    if os.getenv("TRITON_ENABLE_TASKQUEUE", "true").lower() not in ("true", "1") or any(
        os.getenv(k, "").lower() in ("true", "1")
        for k in ("TRITON_DEVICE_PRINT", "TRITON_ENABLE_SANITIZER", "TRITON_INTERPRET")
    ):
        return None
    weight = "*bf16" if tensors[6].dtype == torch.bfloat16 else "*fp32"
    signatures = (
        ("*fp32", "*i32", "*i64", "*i64", "*i32", "*fp32"),
        ("*fp32", "*i64", "*i64", weight, "*fp32", "*u8", "*i64", "*fp32", "fp32"),
    )
    for k, signature in zip((compress, store), signatures):
        md = k.metadata
        if (
            md.mix_mode != "aiv"
            or md.force_simt_only
            or md.parallel_mode != "simd"
            or md.num_ctas != 1
            or tuple(md.cluster_dims) != (1, 1, 1)
            or md.bs_task_type != 10
            or getattr(md, "enable_sync_block_lock", False)
            or getattr(md, "global_scratch_size", 0)
            or md.enable_auto_blockify is not False
            or md.debug
            or getattr(md, "debug_enabled", False)
            or getattr(md, "instrumentation_mode", "")
            or getattr(md, "lock_num", 0) > 0
            or getattr(md, "workspace_size", 0) > 0
            or k.run.compile_only
            or k.run.enable_msprof_register_tensor
            or type(k.run).__module__ != "triton.backends.ascend.driver"
        ):
            return None
        # A non-constexpr argument folded into the binary is absent from the
        # generated launch packet, even when its type remains in src.signature.
        for i, name in enumerate(k.src.fn.arg_names[: len(signature)]):
            if any(key in k.src.constants for key in (i, (i,), name)):
                return None
        types = tuple(k.src.signature.values())
        if (
            tuple(k.src.signature) != tuple(k.src.fn.arg_names)
            or types[: len(signature)] != signature
            or any(t != "constexpr" for t in types[len(signature) :])
            or any(
                tuple(a) != ("tt.divisibility", 16)
                for v in k.src.attrs.values()
                for a in v
            )
        ):
            return None
    bind = _queue_builder()
    if bind is None:
        return None
    plan = _AscendPlan(
        tensors,
        options,
        compress,
        store,
        bind,
        c_grid,
        s_grid,
        utils.triton_support_ffts(),
    )
    return plan if plan.run is not None else None


def split_kv_compress_norm_rope_insert_sparse_attn_cutedsl(
    state_cache: torch.Tensor,
    token_to_req_indices: torch.Tensor,
    positions: torch.Tensor,
    slot_mapping: torch.Tensor,
    block_table: torch.Tensor,
    block_size: int,
    compressed_kv: torch.Tensor,
    rms_norm_weight: torch.Tensor,
    rms_norm_eps: float,
    cos_sin_cache: torch.Tensor,
    k_cache: torch.Tensor,
    kv_slot_mapping: torch.Tensor,
    kv_cache_block_size: int,
    kv_block_stride: int,
    head_size: int = 512,
    state_width: int = 512,
    rope_head_dim: int = 64,
    fp8_max: float = 448.0,
    quant_block: int = 64,
    token_stride: int = 576,
    scale_dim: int = 8,
    compress_ratio: int = 128,
    overlap: bool = False,
    store_full_kv: bool = False,
    store_full_fp8: bool = False,
    fp8_scale: torch.Tensor | None = None,
) -> None:
    """Write C128 boundary rows into the FP32 workspace and the paged K cache.

    Each state row contains 512 values followed by their 512 scores. Packed
    pages contain all token payloads followed by all scale rows. Full caches
    use the physical token and page strides of the supplied tensor.
    """
    global _last_plan
    logger.debug("GEMS_ASCEND SPLIT_KV_COMPRESS_NORM_ROPE_INSERT_SPARSE_ATTN_CUTEDSL")
    plan = _last_plan
    if plan is not None and plan.run(
        state_cache,
        token_to_req_indices,
        positions,
        slot_mapping,
        block_table,
        block_size,
        compressed_kv,
        rms_norm_weight,
        rms_norm_eps,
        cos_sin_cache,
        k_cache,
        kv_slot_mapping,
        kv_cache_block_size,
        kv_block_stride,
        head_size,
        state_width,
        rope_head_dim,
        fp8_max,
        quant_block,
        token_stride,
        scale_dim,
        compress_ratio,
        overlap,
        store_full_kv,
        store_full_fp8,
        fp8_scale,
    ):
        return

    from flaggems_vllm.ops.split_kv_compress_norm_rope_insert_sparse_attn_cutedsl import (
        _c128_plan_inputs,
        _compress_c128_kernel,
        _prepare_c128,
    )

    args = (
        state_cache,
        token_to_req_indices,
        positions,
        slot_mapping,
        block_table,
        block_size,
        compressed_kv,
        rms_norm_weight,
        rms_norm_eps,
        cos_sin_cache,
        k_cache,
        kv_slot_mapping,
        kv_cache_block_size,
        kv_block_stride,
        head_size,
        state_width,
        rope_head_dim,
        fp8_max,
        quant_block,
        token_stride,
        scale_dim,
        compress_ratio,
        overlap,
        store_full_kv,
        store_full_fp8,
        fp8_scale,
    )
    c_args, s_args = _prepare_c128(*args)
    if not c_args:
        return
    n_compress, n_store = c_args[0], s_args[1]
    compression = storage = None
    device = state_cache.device
    with runtime.torch_device_fn.device(device):
        if n_compress and state_cache.shape[0] and block_table.numel():
            block = 16
            if 8 <= n_compress <= 64 and state_cache.stride(2) == 1:
                block = 64 if n_compress >= 16 else 32
            tiles = 512 // block
            limit = (
                max(tiles, _c128_vector_cores(device))
                if n_compress <= 64
                else _MAX_GRID
            )
            c_grid = min(n_compress, limit // tiles) * tiles
            opts = dict(_C128_GRID_OPTIONS)
            compress_kernel = _compress_c128_kernel
            if n_compress * tiles > limit:
                compress_kernel = _compress_c128_strided
                opts["COMPRESS_KERNEL"] = _compress_c128_kernel
            compression = compress_kernel[(c_grid,)](
                state_cache,
                token_to_req_indices,
                positions,
                slot_mapping,
                block_table,
                compressed_kv,
                *c_args,
                BLOCK_D=block,
                PAGE_GATHER=False,
                num_warps=4,
                num_stages=1,
                **opts,
            )
        if n_store and k_cache.shape[0] and cos_sin_cache.shape[0]:
            if 8 <= n_store <= 64 and (
                _C128_GRID_OPTIONS or n_store <= _c128_vector_cores(device)
            ):
                store_kernel = _store_c128_row
                s_grid = n_store
            else:
                store_kernel = _store_c128_kernel
                limit = _c128_vector_cores(device) if n_store <= 64 else _MAX_GRID
                s_grid = min(n_store * 8, limit)
            storage = store_kernel[(s_grid,)](
                compressed_kv,
                positions,
                slot_mapping,
                rms_norm_weight,
                cos_sin_cache,
                k_cache.view(torch.uint8),
                kv_slot_mapping,
                (
                    fp8_scale
                    if store_full_fp8 and fp8_scale is not None
                    else compressed_kv
                ),
                *s_args,
                num_warps=4,
                num_stages=1,
                **_C128_GRID_OPTIONS,
            )
        if compression is not None and storage is not None:
            inputs, options = _c128_plan_inputs(*args)
            _last_plan = _make_ascend_plan(
                inputs, options, compression, storage, c_grid, s_grid
            )


__all__ = ["split_kv_compress_norm_rope_insert_sparse_attn_cutedsl"]
