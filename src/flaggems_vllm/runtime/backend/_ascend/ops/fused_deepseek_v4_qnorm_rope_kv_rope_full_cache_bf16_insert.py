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

import logging
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from threading import Lock

import torch
import triton
import triton.language as tl

from flaggems_vllm.ops.fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_bf16_insert import (
    _check_args,
)
from flaggems_vllm.runtime import torch_device_fn
from flaggems_vllm.runtime.backend._ascend import DISABLE_AUTO_BLOCKIFY
from flaggems_vllm.runtime.backend._ascend.ops.fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert import (
    launch_group_size,
)
from flaggems_vllm.utils import libentry

logger = logging.getLogger(__name__)


@triton.jit
def _two_sum(a, b):
    """FP32 sum and its exact rounding residual (Knuth TwoSum)."""
    s = a + b
    b_part = s - a
    return s, (a - (s - b_part)) + (b - b_part)


@triton.jit
def _bf16_fma(x, y, z):
    # 910B1 tl.fma rounds the product before adding. Split the FP32
    # coefficient so both products with the 8-significand-bit KV are exact.
    y_hi = (y.to(tl.int32, bitcast=True) & -256).to(tl.float32, bitcast=True)
    hi = x * y_hi
    lo = x * (y - y_hi)
    product = hi + lo
    product_error = (hi - product) + lo

    total, sum_error = _two_sum(product, z)
    correction, residual = _two_sum(product_error, sum_error)
    # Round the correction to odd, preserving which side of a final FP32
    # midpoint the exact sum lies on even when the exponents are far apart.
    bits = correction.to(tl.int32, bitcast=True)
    step = tl.where((correction < 0) == (residual < 0), 1, -1)
    bits = tl.where(((bits & 1) == 0) & (residual != 0), bits + step, bits)
    corrected = total + bits.to(tl.float32, bitcast=True)
    # Non-finite inputs can make the split itself undefined (e.g. inf - inf).
    return tl.where(tl.abs(total) < float("inf"), corrected, tl.fma(x, y, z))


@triton.jit
def _query_block(
    token,
    head_base,
    q,
    positions,
    table,
    eps,
    H: tl.constexpr,
    B: tl.constexpr,
    NORM: tl.constexpr,
    ROWS: tl.constexpr = 1,
):
    if ROWS == 1:
        if H < 2**22:
            head_base = head_base.to(tl.int32)
        heads = head_base + tl.arange(0, B)
        valid = (heads < H)[:, None]
        row = q + token * (H * 512) + (heads * 512)[:, None]
        # Issue the table and suffix loads before the prefix store. Both
        # the RMS reduction and RoPE consume the original FP32-converted Q.
        freq = table + tl.load(positions + token) * 64 + tl.arange(0, 32)
        cos = tl.load(freq)[None, :]
        sin = tl.load(freq + 32)[None, :]
    else:
        # One head per token. Each row needs its own RoPE position.
        tl.static_assert(B == 1)
        tokens = token + tl.arange(0, ROWS)
        row = q + ((tokens * H + head_base) * 512)[:, None]
        valid = tl.full((ROWS, 1), True, tl.int1)
        pos = tl.load(positions + tokens)
        freq = table + (pos * 64)[:, None] + tl.arange(0, 32)[None, :]
        cos = tl.load(freq)
        sin = tl.load(freq + 32)
    # A two-lane pair axis issues contiguous RoPE loads and stores on 910B.
    pair_col = 448 + 2 * tl.arange(0, 32)[:, None] + tl.arange(0, 2)[None, :]
    pair_ptr = row[:, :, None] + pair_col[None, :, :]
    pair = tl.load(pair_ptr, valid[:, :, None], other=0).to(tl.float32)
    even, odd = tl.split(pair)
    if NORM:
        dims = tl.arange(0, 512)[None, :]
        x = tl.load(row + dims, valid, other=0).to(tl.float32)
        scale = tl.rsqrt(tl.sum(x * x, 1) * (1.0 / 512.0) + eps)[:, None]
        tl.store(row + dims, x * scale, valid & (dims < 448))
        even = even * scale
        odd = odd * scale
    re = tl.fma(even, cos, -(odd * sin))
    im = tl.fma(even, sin, odd * cos)
    tl.store(pair_ptr, tl.join(re, im), valid[:, :, None])


@triton.jit
def _query_tail(
    pid,
    cores,
    tokens,
    q,
    positions,
    table,
    eps,
    H: tl.constexpr,
    TAIL: tl.constexpr,
    NORM: tl.constexpr,
):
    head = tl.full((), H - TAIL, tl.int64)
    width: tl.constexpr = triton.next_power_of_2(TAIL)
    if TAIL == 1:
        # Group complete rows only. Keep a partial group in the single-row loop
        # so it cannot read a position or a head past the end of Q.
        rows: tl.constexpr = 4
        batches = tokens // rows
        for batch in range(pid * batches // cores, (pid + 1) * batches // cores):
            _query_block(batch * rows, head, q, positions, table, eps, H, 1, NORM, rows)
        lo = batches * rows + pid
        hi = tokens
        step = cores
    else:
        lo = pid * tokens // cores
        hi = (pid + 1) * tokens // cores
        step = 1
    for token in range(lo, hi, step):
        _query_block(token, head, q, positions, table, eps, H, width, NORM)


@triton.jit
def _insert_row(
    token, kv, cache, slots, positions, table, page_stride, row_stride, S: tl.constexpr
):
    slot = tl.load(slots + token)
    if slot >= 0:
        src = kv + token * 512
        dst = cache + (slot // S) * page_stride + (slot % S) * row_stride
        col = tl.arange(0, 512)
        prefix = col < 448
        freq = table + tl.load(positions + token) * 64 + tl.arange(0, 32)
        cos = tl.load(freq)
        sin = tl.load(freq + 32)
        pair_col = 448 + 2 * tl.arange(0, 32)[:, None] + tl.arange(0, 2)[None, :]
        even, odd = tl.split(tl.load(src + pair_col).to(tl.float32))
        tl.store(dst + col, tl.load(src + col, prefix, other=0), prefix)
        # Run the same compensated arithmetic for both lanes together.
        rotated = _bf16_fma(
            tl.join(even, even), tl.join(cos, sin), tl.join(-(odd * sin), odd * cos)
        )
        tl.store(dst + pair_col, rotated)


@libentry()
@triton.jit
def _full_cache_kernel(
    q,
    kv,
    cache,
    slots,
    positions,
    table,
    eps,
    query_tiles,
    insert_count,
    page_stride,
    row_stride,
    H: tl.constexpr,
    B: tl.constexpr,
    S: tl.constexpr,
    NORM: tl.constexpr,
    PERSIST: tl.constexpr,
):
    groups: tl.constexpr = triton.cdiv(H, B)
    pid = tl.program_id(0).to(tl.int64)
    if PERSIST:
        # Partition the lists independently. A cyclic walk can keep mapping
        # partial head tiles or alternating negative slots to the same cores.
        cores = tl.num_programs(0)
        if H == 1:
            _query_tail(pid, cores, query_tiles, q, positions, table, eps, H, 1, NORM)
        elif H:
            # Separate full tiles and short tails so neither loop branches on
            # every tile. The tail uses the smallest legal vector width.
            split: tl.constexpr = B == 16 and H % B != 0 and H % B <= B // 2
            full_groups: tl.constexpr = H // B if split else groups
            if split:
                tokens = query_tiles // groups
                main_tiles = tokens * full_groups
            else:
                main_tiles = query_tiles
            for tile in range(
                pid * main_tiles // cores, (pid + 1) * main_tiles // cores
            ):
                _query_block(
                    tile // full_groups,
                    (tile % full_groups) * B,
                    q,
                    positions,
                    table,
                    eps,
                    H,
                    B,
                    NORM,
                )
            if split:
                # Reverse the tail partition so the same cores do not
                # always receive both an extra full tile and an extra tail.
                _query_tail(
                    cores - 1 - pid,
                    cores,
                    tokens,
                    q,
                    positions,
                    table,
                    eps,
                    H,
                    H % B,
                    NORM,
                )
        # Query boundaries round down. Round insertion boundaries to the
        # nearest row to spread the extra work when both lists are similar.
        bias = cores // 2
        for token in range(
            (pid * insert_count + bias) // cores,
            ((pid + 1) * insert_count + bias) // cores,
        ):
            _insert_row(
                token, kv, cache, slots, positions, table, page_stride, row_stride, S
            )
    else:
        if pid < query_tiles:
            if H:
                _query_block(
                    pid // groups,
                    (pid % groups) * B,
                    q,
                    positions,
                    table,
                    eps,
                    H,
                    B,
                    NORM,
                )
        else:
            _insert_row(
                pid - query_tiles,
                kv,
                cache,
                slots,
                positions,
                table,
                page_stride,
                row_stride,
                S,
            )


# Keep the Triton kernel and the torch-npu task queue. A compiled host stub
# validates the layout and submits the kernel in one call on repeated inputs.
_QUEUE_SOURCE = r"""
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>
#include <c10/util/SmallVector.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <runtime/runtime/rt.h>
#include <torch/csrc/autograd/python_variable.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
namespace py = pybind11;

// FlagTree SIMD: FFTS, lock, workspace, six data pointers, FP32 epsilon,
// non-constexpr i32 scalars, and three grid dimensions.
struct Args {
    uint64_t control{};
    void *lock{}, *workspace{};
    std::array<const void*, 6> data{};
    float eps{};
    std::array<uint32_t, 7> scalars{};
};
static_assert(offsetof(Args, eps) == 72 && sizeof(Args) == 104);

struct Layout {
    at::ScalarType dtype;
    c10::SmallVector<int64_t, 3> size;
};

// The kernel indexes cache pages and RoPE positions using slots and
// position IDs. Their capacities may change without changing the launch.
static at::IntArrayRef kernel_shape(const at::Tensor& t, int j) {
    const auto dims = t.sizes();
    return (j == 2 || j == 5) && !dims.empty() ? dims.slice(1) : dims;
}

struct Plan {
    Args base;
    std::array<Layout, 6> layouts;
    c10::SmallVector<int64_t, 3> cache_strides;
    c10::Device device;
    uintptr_t fn;
    uint32_t blocks, bytes;
    double eps;
    int64_t block_size;
    bool norm;

    explicit Plan(c10::Device target) : device(target) {}

    bool launch(PyObject* const* values) const {
        if (!PyFloat_CheckExact(values[6]) || PyFloat_AS_DOUBLE(values[6]) != eps ||
            !PyLong_CheckExact(values[7]) || !PyBool_Check(values[8]) ||
            (values[8] == Py_True) != norm) return false;
        int overflow = 0;
        const auto block = PyLong_AsLongLongAndOverflow(values[7], &overflow);
        if (overflow || block != block_size) return false;
        // Only prefetch metadata. Check every live tensor and load its
        // current data pointer below.
        for (int j = 0; j < 6; ++j) {
            if (!THPVariable_CheckExact(values[j])) return false;
            __builtin_prefetch(THPVariable_Unpack(values[j]).unsafeGetTensorImpl());
        }
        Args args = base;
        for (int j = 0; j < 6; ++j) {
            auto obj = values[j];
            const auto& t = THPVariable_Unpack(obj);
            const auto& spec = layouts[j];
            if (t.device() != device || t.scalar_type() != spec.dtype ||
                t.layout() != c10::kStrided || !kernel_shape(t, j).equals(spec.size) ||
                (j == 2 ? !t.strides().equals(cache_strides) : !t.is_contiguous()))
                return false;
            // Only Q and the destination cache are writable.
            args.data[j] = (j == 0 || j == 2) ? t.mutable_data_ptr() : t.const_data_ptr();
            if (reinterpret_cast<uintptr_t>(args.data[j]) & 15) return false;
        }
        auto stream = c10_npu::getCurrentNPUStream();
        if (stream.device_index() != device.index()) return false;
        // Use the caller's stream even when the task queue defers execution.
        const auto raw = stream.stream(false);
        static const std::string name("bf16_full_cache");
        at_npu::native::OpCommand::RunOpApiV3(
            name, [args, fn = fn, raw, blocks = blocks, bytes = bytes]() mutable -> int {
                uint32_t len = 0;
                auto rc = rtGetC2cCtrlAddr(&args.control, &len);
                if (rc != RT_ERROR_NONE) return rc;
                return rtKernelLaunch(reinterpret_cast<const void*>(fn), blocks,
                                      &args, bytes, nullptr, raw);
            }, false, &stream);
        return true;
    }
};

// The hot call takes the nine arguments directly. The capsule owns metadata
// only, and neither input tensors nor the current stream survive in the plan.
static PyObject* submit(PyObject* self, PyObject* const* values, Py_ssize_t count) {
    if (count != 9) Py_RETURN_FALSE;
    HANDLE_TH_ERRORS
    auto* plan = static_cast<Plan*>(PyCapsule_GetPointer(self, "full_cache.plan"));
    if (!plan) return nullptr;
    return PyBool_FromLong(plan->launch(values));
    END_HANDLE_TH_ERRORS
}

static py::object bind(py::tuple inputs, uintptr_t fn, double eps,
                       int64_t block_size, bool norm,
                       std::vector<uint32_t> params, uint32_t blocks) {
    if (inputs.size() != 6 || params.size() > 4 || !fn || !blocks)
        throw py::value_error("Invalid full-cache launch layout");
    for (auto obj : inputs)
        if (!THPVariable_CheckExact(obj.ptr())) throw py::type_error("Expected Tensor");
    const auto device = THPVariable_Unpack(inputs[0].ptr()).device();
    auto plan = std::make_unique<Plan>(device);
    auto& base = plan->base;
    plan->fn = fn;
    plan->blocks = blocks;
    plan->eps = eps;
    plan->block_size = block_size;
    plan->norm = norm;
    base.eps = static_cast<float>(eps);
    for (int j = 0; j < 6; ++j) {
        const auto& t = THPVariable_Unpack(inputs[j].ptr());
        const auto shape = kernel_shape(t, j);
        plan->layouts[j] = {t.scalar_type(), {shape.begin(), shape.end()}};
        if (j == 2) plan->cache_strides.assign(t.strides().begin(), t.strides().end());
    }
    auto end = std::copy(params.begin(), params.end(), base.scalars.begin());
    *end++ = blocks;
    *end++ = 1;
    *end = 1;
    // The generated SIMD argument struct is padded to pointer alignment.
    const size_t used = offsetof(Args, scalars) + (params.size() + 3) * sizeof(uint32_t);
    plan->bytes = (used + 7) & ~7u;
    static PyMethodDef method = {
        "submit", reinterpret_cast<PyCFunction>(submit), METH_FASTCALL, nullptr};
    py::capsule owner(plan.get(), "full_cache.plan",
                      [](void* ptr) { delete static_cast<Plan*>(ptr); });
    plan.release();
    auto* func = PyCFunction_New(&method, owner.ptr());
    if (!func) throw py::error_already_set();
    return py::reinterpret_steal<py::object>(func);
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("bind_plan", &bind); }
"""


_build_lock = Lock()


def _queue_binder():
    # Concurrent first calls may run in separate Python threads. Serialize
    # the extension build without holding a lock on the steady-state path.
    with _build_lock:
        return _load_queue_binder()


@lru_cache(1)
def _load_queue_binder():
    try:
        import torch_npu
        from torch.utils.cpp_extension import load_inline

        cann = Path(
            os.environ.get(
                "ASCEND_HOME_PATH", "/usr/local/Ascend/ascend-toolkit/latest"
            )
        )
        npu = Path(torch_npu.__file__).parent
        return load_inline(
            name="_fg_full_cache_bf16_fast",
            cpp_sources=_QUEUE_SOURCE,
            extra_cflags=[
                "-O3",
                "-fvisibility=hidden",
                "-fno-semantic-interposition",
                "-fno-plt",
                "-funroll-loops",
            ],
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
            ],
            with_cuda=False,
            no_implicit_headers=True,
        ).bind_plan
    except (ImportError, OSError, RuntimeError, TypeError) as exc:
        logger.warning("Using the standard BF16 cache launcher: %s", exc)
        return None


_runtime = getattr(getattr(triton, "knobs", None), "runtime", None)
_last_launch = None
_standby = None


@dataclass(frozen=True)
class _Launch:
    __slots__ = ("key", "runner", "submit")

    key: tuple
    runner: object
    submit: object


def _plain_launch():
    try:
        return not (
            _runtime.launch_enter_hook.calls
            or _runtime.launch_exit_hook.calls
            or _runtime.debug
        )
    except AttributeError:
        return False


def _queue_enabled():
    return (
        triton.__version__ == "3.5.1"
        and os.getenv("TRITON_ENABLE_TASKQUEUE", "true").lower() in {"true", "1"}
        and not any(
            os.getenv(k, "").lower() in {"1", "true"}
            for k in (
                "TRITON_DEVICE_PRINT",
                "TRITON_ENABLE_SANITIZER",
                "TRITON_INTERPRET",
            )
        )
    )


def _first_launch(grid, tensors, scalars):
    # Only the host stub builds in the worker. Triton still compiles and
    # launches on the caller's device and stream. Join before returning.
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=1) as pool:
        try:
            pending = pool.submit(_queue_binder)
        except RuntimeError as exc:
            logger.warning("Building BF16 cache launcher synchronously: %s", exc)
            pending = None
        compiled, _ = _full_cache_kernel[grid](
            *tensors, *scalars, multibuffer=False, **DISABLE_AUTO_BLOCKIFY
        )
        if pending is not None:
            pending.result()
    return compiled


def _bind(compiled, tensors, scalars, blocks):
    # Only use the argument layout of the verified FlagTree SIMD launcher.
    function = getattr(compiled, "function", None)
    run = getattr(compiled, "run", None)
    if (
        not _queue_enabled()
        or not _plain_launch()
        or type(function) is not int
        or not 0 < function < 2**64
        or tensors[0].device.type != "npu"
        or not all(type(t) is torch.Tensor for t in tensors)
        or getattr(torch.npu, "is_current_stream_capturing", lambda: True)()
    ):
        return None
    try:
        from triton.backends.ascend import driver, utils
    except ImportError:
        return None

    if type(run) is not getattr(driver, "NPULauncher", None):
        return None

    md = getattr(compiled, "metadata", None)
    src = getattr(compiled, "src", None)
    if not all(
        isinstance(getattr(src, key, None), dict)
        for key in ("signature", "constants", "attrs")
    ):
        return None
    names = list(src.signature)
    sig = list(src.signature.values())
    if (
        getattr(utils, "backend_policy", None) != "torch_npu"
        or not getattr(utils, "triton_support_ffts", lambda: False)()
        or getattr(md, "mix_mode", None) != "aiv"
        or getattr(md, "enable_auto_blockify", False)
        or getattr(md, "force_simt_only", True)
        or getattr(md, "parallel_mode", None) != "simd"
        or getattr(md, "debug", True)
        or getattr(run, "compile_only", True)
        or getattr(run, "enable_msprof_register_tensor", True)
        or getattr(md, "debug_enabled", False)
        or getattr(md, "debug_launch_hidden_arg", False)
        or getattr(md, "instrumentation_mode", "")
        or getattr(md, "workspace_size", 0) != 0
        or getattr(md, "lock_num", 0) != 0
        or names != getattr(getattr(src, "fn", None), "arg_names", None)
        or sig[:7] != ["*bf16"] * 3 + ["*i64"] * 2 + ["*fp32", "fp32"]
        or any(t not in ("i32", "constexpr") for t in sig[7:11])
        or sig[11:] != ["constexpr"] * 5
        or any(
            tuple(attr) != ("tt.divisibility", 16)
            for attrs in src.attrs.values()
            for attr in attrs
        )
    ):
        return None
    # FlagTree may fold unit counts. Only omit a scalar from the packet
    # if its compile-time value agrees with the requested launch.
    for i, name in enumerate(names):
        if sig[i] == "constexpr":
            if src.constants.get((i,)) != scalars[i - 6]:
                return None
        elif any(key in src.constants for key in (i, (i,), name)):
            return None
    bind = _queue_binder()
    if bind is None:
        return None
    params = [v for i, v in enumerate(scalars[1:5], 7) if sig[i] != "constexpr"]
    eps, block_size, norm = scalars[0], scalars[7], scalars[8]
    return bind(tensors, function, eps, block_size, norm, params, blocks)


def _launch(query, kv, cache, slots, positions, table, eps, block_size, norm):
    global _last_launch, _standby
    n, h, _ = query.shape
    i = slots.numel()
    if (not n or not h) and not i:
        return
    device_index = query.get_device()
    cores = launch_group_size(device_index)
    # Full-row normalization limits the tile to 16 heads. Without it
    # only the 64 RoPE columns are live, so aligned tiles can be wider.
    if not norm and h % 32 == 0 and n * (h // 32) >= cores:
        head_block = 64 if h % 64 == 0 else 32
    elif n * (h // 16) >= cores or (h % 16 == 0 and n * (h // 8) >= cores):
        head_block = 16
    else:
        head_block = triton.next_power_of_2(max(1, min(h, 8)))
    q_tiles = n * triton.cdiv(h, head_block)
    persistent = q_tiles + i > cores
    programs = min(cores, max(q_tiles, i)) if persistent else q_tiles + i
    grid = (programs,)
    scalars = (
        float(eps),
        q_tiles,
        i,
        cache.stride(0),
        cache.stride(1),
        h,
        head_block,
        block_size,
        bool(norm),
        persistent,
    )
    tensors = (query, kv, cache, slots, positions, table)
    aligned = all(t.data_ptr() % 16 == 0 for t in tensors)
    key = (device_index, programs, scalars)
    previous = _last_launch
    if aligned and previous is not None:
        # Hooks can also run on the interleaved layout. Keep both compiled
        # runners usable while the fast submitters are temporarily disabled.
        for plan in (previous, _standby):
            if plan is not None and plan.key == key:
                plan.runner(*tensors, *scalars)
                return
    reusable = (
        aligned
        and all(type(t) is torch.Tensor for t in tensors)
        and not getattr(torch.npu, "is_current_stream_capturing", lambda: False)()
    )
    if (
        previous is None
        and reusable
        and query.device.type == "npu"
        and hasattr(torch.npu, "is_current_stream_capturing")
        and _plain_launch()
        and _queue_enabled()
    ):
        compiled = _first_launch(grid, tensors, scalars)
    else:
        compiled, _ = _full_cache_kernel[grid](
            *tensors, *scalars, multibuffer=False, **DISABLE_AUTO_BLOCKIFY
        )
    # A hook or graph capture must not replace a working plan with a
    # permanently disabled submitter after tracing ends.
    if reusable and _plain_launch():
        # The regular runner retains the binary and handles unsupported ABIs,
        # launch hooks and systems without a C++ compiler.
        runner = compiled[programs, 1, 1]
        submit = _bind(compiled, tensors, scalars, programs)
        ready = _Launch(key, runner, submit)
        _standby, _last_launch = _last_launch, ready


def fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_bf16_insert(
    q: torch.Tensor,
    kv: torch.Tensor,
    k_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    position_ids: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    eps: float,
    cache_block_size: int,
    apply_q_norm: bool = True,
) -> None:
    logger.debug(
        "GEMS_ASCEND FUSED_DEEPSEEK_V4_QNORM_ROPE_KV_ROPE_FULL_CACHE_BF16_INSERT"
    )
    # Check the most recent plan first without building a tuple on each hit.
    plan = _last_launch
    if plan is not None:
        try:
            enabled = not (
                _runtime.launch_enter_hook.calls
                or _runtime.launch_exit_hook.calls
                or _runtime.debug
            )
        except AttributeError:
            enabled = False
        if enabled:
            submit = plan.submit
            if submit is not None and submit(
                q,
                kv,
                k_cache,
                slot_mapping,
                position_ids,
                cos_sin_cache,
                eps,
                cache_block_size,
                apply_q_norm,
            ):
                return
            # Interleaved prefill and decode can alternate between two layouts.
            backup = _standby
            if (
                backup is not None
                and backup.submit is not None
                and backup.submit(
                    q,
                    kv,
                    k_cache,
                    slot_mapping,
                    position_ids,
                    cos_sin_cache,
                    eps,
                    cache_block_size,
                    apply_q_norm,
                )
            ):
                return
    tensors = (q, kv, k_cache, slot_mapping, position_ids, cos_sin_cache)
    _check_args(*tensors, cache_block_size)
    args = (*tensors, eps, cache_block_size, apply_q_norm)
    if torch_device_fn.current_device() == q.get_device():
        _launch(*args)
    else:
        with torch_device_fn.device(q.device):
            _launch(*args)
