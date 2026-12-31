# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors

import logging
import os
import subprocess
from functools import lru_cache
from pathlib import Path
from threading import RLock

import torch
import torch_npu
import triton
import triton.language as tl

from flaggems_vllm.ops.fused_kimi_k3_mla_decode_q_concat_kv_cache_insert import (
    _decode_checked,
)
from flaggems_vllm.ops.fused_kimi_k3_mla_decode_q_concat_kv_cache_insert import (
    _launch as _generic_launch,
)

try:
    from flagtree import _flagprism
except ImportError:
    _flagprism = None

logger = logging.getLogger(__name__)
_MAX_PLANS = 8
_plans = ()
_active = None
_jit_lock = RLock()
_knobs = getattr(triton, "knobs", None)
_runtime = getattr(_knobs, "runtime", None)
_hook_chain = getattr(_knobs, "HookChain", None)
_enter = getattr(_runtime, "launch_enter_hook", None)
_exit = getattr(_runtime, "launch_exit_hook", None)


@triton.jit
def _rotate(x, cos, sin, ROWS: tl.constexpr):
    even, odd = tl.split(tl.reshape(x.to(tl.float32), (ROWS, 32, 2)))
    return tl.interleave(even * cos - odd * sin, odd * cos + even * sin)


@triton.jit
def _decode_tiled_kernel(
    QL,
    QPE,
    KV,
    KPE,
    Q,
    CACHE,
    SLOTS,
    POS,
    TABLE,
    QS0: tl.constexpr,
    QS1: tl.constexpr,
    PS0: tl.constexpr,
    PS1: tl.constexpr,
    KS0: tl.constexpr,
    CS0: tl.constexpr,
    CS1: tl.constexpr,
    SLOT_STRIDE: tl.constexpr,
    POS_STRIDE: tl.constexpr,
    HEADS: tl.constexpr,
    PAGE: tl.constexpr,
    ROPE: tl.constexpr,
    COUNT: tl.constexpr,
    TILE: tl.constexpr,
    EXTRA: tl.constexpr,
):
    # Each program owns a contiguous range of head tiles.
    pid = tl.program_id(0)
    GROUPS: tl.constexpr = (HEADS + TILE - 1) // TILE
    if GROUPS == 1:
        start = pid * COUNT
        end = start + COUNT
        if EXTRA:
            end -= (pid == tl.num_programs(0) - 1).to(tl.int32) * EXTRA
    else:
        start = pid * COUNT + tl.minimum(pid, EXTRA)
        end = start + COUNT + (pid < EXTRA).to(tl.int32)
    for work in range(start, end):
        batch = work // GROUPS
        group = work - batch * GROUPS
        token = batch.to(tl.int64)
        if GROUPS == 1:
            slot = tl.load(SLOTS + token * SLOT_STRIDE)
        head = group * TILE + tl.arange(0, TILE)
        col = tl.arange(0, 512)
        pe = tl.arange(0, 64)
        latent = QL + token * QS0 + head[:, None] * QS1
        query_pe = QPE + token * PS0 + head[:, None] * PS1
        out = Q + (token * HEADS + head[:, None]) * 576
        # Complete the large contiguous copy before rotating the small tail.
        if HEADS == GROUPS * TILE:
            x = tl.load(latent + col[None, :])
            tl.store(out + col[None, :], x)
            y = tl.load(query_pe + pe[None, :])
        else:
            valid = head[:, None] < HEADS
            x = tl.load(latent + col[None, :], valid, 0)
            tl.store(out + col[None, :], x, valid)
            y = tl.load(query_pe + pe[None, :], valid, 0)
        if ROPE:
            row = TABLE + tl.load(POS + token * POS_STRIDE) * 64
            pair = tl.arange(0, 32)
            cos = tl.load(row + pair)[None, :]
            sin = tl.load(row + 32 + pair)[None, :]
            y = _rotate(y, cos, sin, TILE)
        if HEADS == GROUPS * TILE:
            tl.store(out + 512 + pe[None, :], y)
        else:
            tl.store(out + 512 + pe[None, :], y, valid)

        # Only the first tile reads the slot and writes the shared key.
        if group == 0:
            if GROUPS != 1:
                slot = tl.load(SLOTS + token * SLOT_STRIDE)
            if slot >= 0:
                page = slot // PAGE
                dst = CACHE + page * CS0 + (slot - page * PAGE) * CS1
                tl.store(dst + col, tl.load(KV + token * 512 + col))
                key = tl.load(KPE + token * KS0 + pe)
                if ROPE:
                    key = tl.reshape(_rotate(key, cos, sin, 1), (64,))
                tl.store(dst + 512 + pe, key)


_DECODE_LAUNCH_SOURCE = r"""// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 FlagOS Contributors
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>
#include <pybind11/pybind11.h>
#include <runtime/runtime/rt.h>
#include <torch/csrc/autograd/python_variable.h>
#include <torch/csrc/profiler/api.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>

namespace py = pybind11;

// FlagTree SIMD launch with FFTS enabled. Strides and sizes are constexpr.
struct Args {
    uint64_t control{};
    void *lock{}, *workspace{};
    const void *ptr[9]{};
    uint32_t x{}, y{1}, z{1};
};
static_assert(offsetof(Args, x) == 12 * sizeof(uint64_t));
static_assert(sizeof(Args) == 112);

// Every tensor in this operator has rank <= 3. Store metadata only.
struct Spec {
    at::ScalarType dtype;
    int rank;
    std::array<int64_t, 3> shape, stride;

    bool matches(const at::Tensor& t) const {
        if (t.scalar_type() != dtype || t.dim() != rank || t.layout() != at::kStrided ||
            t.is_conj() || t.is_neg()) return false;
        auto sizes = t.sizes(), strides = t.strides();
        for (int j = 0; j < rank; ++j)
            if (sizes[j] != shape[j] || strides[j] != stride[j]) return false;
        return true;
    }
};

struct Launch {
    std::array<Spec, 9> specs{};
    at::Device device{at::kCPU};
    py::object owner;  // Keep the compiled module alive for this function handle.
    PyTypeObject* tensor_type;
    int count;
    int64_t page;
    uint32_t blocks;
    const void *function;
};

static PyObject* submit(PyObject* self, PyObject* const* a, Py_ssize_t n) {
    auto* p = static_cast<Launch*>(PyCapsule_GetPointer(self, "kimi.decode"));
    if (!p) return nullptr;
    try {
        if (n != 10 || !PyLong_CheckExact(a[7]) ||
            (a[8] == Py_None) != (p->count == 7) ||
            (a[9] == Py_None) != (p->count == 7)) Py_RETURN_FALSE;
        int overflow;
        if (PyLong_AsLongLongAndOverflow(a[7], &overflow) != p->page || overflow)
            Py_RETURN_FALSE;
        Args args;
        for (int i = 0; i < p->count; ++i) {
            auto* obj = a[i + (i >= 7)];  // Skip cache_block_size.
            if (Py_TYPE(obj) != p->tensor_type) Py_RETURN_FALSE;
            const auto& t = THPVariable_Unpack(obj);
            if (t.device() != p->device || !p->specs[i].matches(t)) Py_RETURN_FALSE;
            auto ptr = t.const_data_ptr();
            if (!ptr || (reinterpret_cast<uintptr_t>(ptr) & 15)) Py_RETURN_FALSE;
            args.ptr[i] = ptr;
        }
        if (p->count == 7) { args.ptr[7] = args.ptr[6]; args.ptr[8] = args.ptr[3]; }
        if (torch::profiler::impl::profilerEnabled()) Py_RETURN_FALSE;
        auto stream = c10_npu::getCurrentNPUStream();
        if (stream.device_index() != p->device.index()) Py_RETURN_FALSE;
        args.x = p->blocks;
        const auto raw = stream.stream(false);
        const auto function = p->function;
        static const std::string name("fg_kimi_decode");
        at_npu::native::OpCommand::RunOpApiV3(
            name, [args, raw, function]() mutable -> int {
                uint32_t length = 0;
                auto status = rtGetC2cCtrlAddr(&args.control, &length);
                if (status != RT_ERROR_NONE) return status;
                return rtKernelLaunch(function, args.x, &args, sizeof(args), nullptr, raw);
            }, false, &stream);
        Py_RETURN_TRUE;
    } catch (const std::exception& e) {
        PyErr_SetString(PyExc_RuntimeError, e.what());
        return nullptr;
    }
}

static py::object bind(py::object owner, uintptr_t address, int device, uint32_t blocks,
                       int64_t page, py::tuple tensors) {
    auto p = std::make_unique<Launch>();
    p->owner = std::move(owner);
    p->function = reinterpret_cast<const void*>(address);
    p->page = page;
    p->blocks = blocks;
    p->count = tensors.size();
    if (p->count != 7 && p->count != 9) return py::none();
    for (int i = 0; i < p->count; ++i) {
        auto* obj = tensors[i].ptr();
        if (!THPVariable_CheckExact(obj)) return py::none();
        const auto& t = THPVariable_Unpack(obj);
        if (t.dim() > 3 || t.device().type() != c10::DeviceType::PrivateUse1 ||
            t.get_device() != device) return py::none();
        if (i == 0) {
            p->device = t.device();
            p->tensor_type = Py_TYPE(obj);
        }
        if (Py_TYPE(obj) != p->tensor_type) return py::none();
        Spec& s = p->specs[i];
        s.dtype = t.scalar_type();
        s.rank = t.dim();
        for (int j = 0; j < s.rank; ++j) {
            s.shape[j] = t.size(j);
            s.stride[j] = t.stride(j);
        }
    }
    py::capsule capsule(p.get(), "kimi.decode", [](void* obj) {
        delete static_cast<Launch*>(obj);
    });
    p.release();
    static PyMethodDef def = {
        "submit", reinterpret_cast<PyCFunction>(submit), METH_FASTCALL, nullptr
    };
    auto* fn = PyCFunction_NewEx(&def, capsule.ptr(), nullptr);
    if (!fn) throw py::error_already_set();
    return py::reinterpret_steal<py::object>(fn);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("bind", &bind); }
"""


@lru_cache(1)
def _load_binder():
    if (
        triton.__version__ != "3.5.1"
        or _hook_chain is None
        or type(_enter) is not _hook_chain
        or type(_exit) is not _hook_chain
        or not hasattr(_runtime, "debug")
        or not hasattr(_decode_tiled_kernel, "pre_run_hooks")
    ):
        return None
    try:
        from triton.backends.ascend import utils
    except ImportError:
        return None
    if not getattr(utils, "triton_support_ffts", lambda: False)():
        return None
    if os.getenv("TRITON_ENABLE_TASKQUEUE", "true").lower() not in {"true", "1"} or any(
        os.getenv(k, "").lower() in {"1", "true"}
        for k in (
            "TRITON_DEVICE_PRINT",
            "TRITON_ENABLE_SANITIZER",
            "TRITON_INTERPRET",
        )
    ):
        return None
    from concurrent.futures import ThreadPoolExecutor

    # Host and device compilation are independent. Only the first launch
    # starts a worker, and it waits for the result before returning.
    try:
        pool = ThreadPoolExecutor(max_workers=1)
        try:
            return pool.submit(_compile_binder)
        finally:
            pool.shutdown(wait=False)
    except (OSError, RuntimeError) as exc:
        logger.warning("Using standard Triton launch (%s)", exc)
        return None


def _compile_binder():
    from inspect import signature

    try:
        from torch.utils.cpp_extension import load_inline
    except ImportError:
        return None

    cann = Path(
        os.getenv("ASCEND_HOME_PATH", "/usr/local/Ascend/ascend-toolkit/latest")
    )
    npu = Path(torch_npu.__file__).parent
    # Older torch versions always prepend torch/extension.h.
    header_options = (
        {"no_implicit_headers": True}
        if "no_implicit_headers" in signature(load_inline).parameters
        else {}
    )
    try:
        return load_inline(
            name="_fg_ascend_kimi_decode_submit",
            cpp_sources=_DECODE_LAUNCH_SOURCE,
            extra_cflags=["-O3", "-fvisibility=hidden"],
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
            **header_options,
        ).bind
    except (OSError, RuntimeError, ImportError, subprocess.CalledProcessError) as exc:
        logger.warning("Using standard Triton launch (%s)", exc)
        return None


def _bind(compiled, device, blocks, pointers, page, rope, bind):
    # Only the plain FFTS SIMD ABI has the argument layout above. Use the
    # normal Triton launcher for other compiler versions and instrumentation.
    if bind is None or (
        _flagprism is not None and getattr(_flagprism, "_components", True)
    ):
        return None
    md, launcher = compiled.metadata, compiled.run
    attrs = getattr(compiled.src, "attrs", None)
    signature = tuple(compiled.src.signature.values())
    if (
        type(launcher).__module__ != "triton.backends.ascend.driver"
        or type(launcher).__name__ != "NPULauncher"
        or not isinstance(getattr(compiled, "function", None), int)
        or not compiled.function
        or getattr(md, "mix_mode", None) != "aiv"
        or getattr(md, "force_simt_only", True)
        or getattr(md, "enable_auto_blockify", None) is not False
        or getattr(md, "debug", True)
        or getattr(launcher, "compile_only", True)
        or getattr(launcher, "enable_msprof_register_tensor", True)
        or getattr(md, "debug_enabled", False)
        or getattr(md, "debug_launch_hidden_arg", False)
        or getattr(md, "instrumentation_mode", "")
        or getattr(md, "workspace_size", 0)
        or getattr(md, "lock_num", 0)
        or not 0 < page < 2**63
        or len(signature) < 9
        or any(not isinstance(t, str) or not t.startswith("*") for t in signature[:9])
        or any(t != "constexpr" for t in signature[9:])
        or not isinstance(attrs, dict)
        or any(
            not isinstance(index, tuple)
            or len(index) != 1
            or (
                index[0] < 9
                and any(tuple(a) != ("tt.divisibility", 16) for a in values)
            )
            for index, values in attrs.items()
        )
        or any(type(t) is not torch.Tensor or t.data_ptr() % 16 for t in pointers)
    ):
        return None
    return bind(
        compiled,
        compiled.function,
        device,
        blocks,
        page,
        pointers if rope else pointers[:7],
    )


def _supports_tile(rows):
    # Ascend SIMD can lower a non-power-of-two arange. Other front ends
    # keep the masked, power-of-two tile.
    try:
        from triton._utils import validate_block_shape
        from triton.backends.ascend.compiler import NPUOptions
    except ImportError:
        return False
    if getattr(NPUOptions, "compile_mode", None) != "simd":
        return False
    try:
        return validate_block_shape([rows, 512]) == rows * 512
    except (TypeError, ValueError):
        return False


def _launch(grid, pointers, scalars):
    heads, page, rope = scalars[9:12]
    global _plans, _active
    # The generic dispatcher already splits oversized grids into ranges.
    # Keep that partition and the cache-only case on the generic path.
    if (
        scalars[-1]
        or heads == 0
        or triton.next_power_of_2(heads) * max(scalars[1], scalars[3]) >= 2**31
    ):
        with _jit_lock:
            _generic_launch(grid, pointers, scalars)
        return
    device = pointers[0].get_device()
    get_props = getattr(
        triton.runtime.driver.active.utils, "get_device_properties", None
    )
    props = get_props(device) if callable(get_props) else {}
    cores = props.get("num_vectorcore") if isinstance(props, dict) else None
    if not isinstance(cores, int) or cores <= 0:
        with _jit_lock:
            _generic_launch(grid, pointers, scalars)
        return
    batch = pointers[0].size(0)
    # A full tile of 16 heads amortizes rotation-table and DMA setup.
    # Use smaller tiles when there is little parallel work or a partial row.
    tile = min(8, triton.next_power_of_2(heads))
    if heads % 16 == 0 and batch * heads >= 16 * cores:
        tile = 16
    if batch * heads < cores * tile:
        tile = min(tile, triton.next_power_of_2(triton.cdiv(batch * heads, cores)))
    # A complete short row needs no tail mask on compilers that support it.
    if tile > heads and _supports_tile(heads):
        tile = heads
    work = batch * triton.cdiv(heads, tile)
    # A single tile covers a short row. Give each program a whole
    # number of rows and shorten only the last range. With multiple
    # tiles per row, balance the remainder across all available cores.
    if heads <= tile:
        count = triton.cdiv(work, cores)
        blocks = triton.cdiv(work, count)
        extra = blocks * count - work
    else:
        blocks = min(cores, work)
        count, extra = divmod(work, blocks)
    grid = (blocks, 1, 1)
    params = (*scalars[:12], count, tile, extra)
    # FlagTree can share an MLIR context across first-time compilations.
    # Serialize JIT misses, while the host compiler works independently.
    with _jit_lock:
        pending = _load_binder()
        compiled = _decode_tiled_kernel[grid](
            *pointers, *params, enable_auto_blockify=False, enable_fp_fusion=False
        )
    bind = pending.result() if pending is not None else None
    run = _bind(compiled, device, blocks, pointers, page, rope, bind)
    if run is not None:
        # Decode batches often alternate. Each immutable entry owns its
        # compiled module and revalidates all inputs before submission.
        _plans = (run, *_plans[: _MAX_PLANS - 1])
        _active = run


def fused_kimi_k3_mla_decode_q_concat_kv_cache_insert(
    ql_nope: torch.Tensor,
    q_pe: torch.Tensor,
    kv_c_normed: torch.Tensor,
    k_pe: torch.Tensor,
    mqa_q: torch.Tensor,
    k_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    cache_block_size: int,
    position_ids: torch.Tensor | None = None,
    cos_sin_cache: torch.Tensor | None = None,
) -> None:
    """Write all queries and one 576-element cache row per valid slot.

    Outputs must be disjoint from inputs and each other. Nonnegative slots
    must be unique and in range, and positions must index the RoPE table.
    """
    if logger.isEnabledFor(logging.DEBUG):
        logger.debug("GEMS_ASCEND FUSED_KIMI_K3_MLA_DECODE_Q_CONCAT_KV_CACHE_INSERT")
    global _active
    active = _active
    clear = False
    if active is not None:
        # Keep the normal JIT path for live hooks and nonstandard callbacks.
        try:
            clear = not (
                _decode_tiled_kernel.pre_run_hooks
                or _decode_tiled_kernel.debug
                or _runtime.debug
                or _runtime.launch_enter_hook is not _enter
                or _runtime.launch_exit_hook is not _exit
                or _enter.calls
                or _exit.calls
                or (_flagprism is not None and _flagprism._components)
            )
        except AttributeError:
            clear = False
        # The common case needs no argument tuple or scan.
        if clear and active(
            ql_nope,
            q_pe,
            kv_c_normed,
            k_pe,
            mqa_q,
            k_cache,
            slot_mapping,
            cache_block_size,
            position_ids,
            cos_sin_cache,
        ):
            return
    args = (
        ql_nope,
        q_pe,
        kv_c_normed,
        k_pe,
        mqa_q,
        k_cache,
        slot_mapping,
        cache_block_size,
        position_ids,
        cos_sin_cache,
    )
    if clear:
        # Remember hits without rebuilding the whole cache on alternating batches.
        plans = _plans
        for launch in plans:
            if launch is not active and launch(*args):
                if plans is _plans:
                    _active = launch
                return
    _decode_checked(*args, _launch)


__all__ = ["fused_kimi_k3_mla_decode_q_concat_kv_cache_insert"]
