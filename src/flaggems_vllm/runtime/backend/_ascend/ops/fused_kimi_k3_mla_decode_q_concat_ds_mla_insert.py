# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors

import logging
import os
from functools import lru_cache
from pathlib import Path

import torch
import triton
import triton.language as tl

from flaggems_vllm.ops.fused_kimi_k3_mla_decode_q_concat_ds_mla_insert import (
    _ascend_fma,
    _decode_checked,
    _launch_decode,
)
from flaggems_vllm.ops.fused_kimi_k3_mla_key_concat_ds_mla_insert import (
    _write_cache_prefix,
)
from flaggems_vllm.runtime.backend._ascend import DISABLE_AUTO_BLOCKIFY
from flaggems_vllm.runtime.backend._ascend.ops.fused_kimi_k3_mla_key_concat_ds_mla_insert import (
    _bounded_fma,
    _outside,
)
from flaggems_vllm.utils import libentry

logger = logging.getLogger(__name__)


@triton.jit
def _checked_fma(x, a, c):
    # The prefill helper expects its caller to check the operand range.
    outside = _outside(x) | _outside(a) | _outside(c)
    if tl.max(outside.to(tl.float32), 0) != 0:
        result = _ascend_fma(x, a, c)
    else:
        result = _bounded_fma(x, a, c)
    return result


@triton.jit
def _rotate_heads(values, pos, table, TILE: tl.constexpr, CACHE: tl.constexpr):
    # Keep each 64-lane load contiguous and reuse one phase row across the tile.
    even, odd = tl.split(tl.reshape(values, (TILE * 32, 2)))
    x = even.to(tl.float32)
    y = odd.to(tl.float32)
    phase = table + tl.load(pos) * 64 + tl.arange(0, 32)
    cs = tl.load(phase)
    sn = tl.load(phase + 32)
    cos = tl.reshape(tl.broadcast_to(cs[None, :], (TILE, 32)), (TILE * 32,))
    sin = tl.reshape(tl.broadcast_to(sn[None, :], (TILE, 32)), (TILE * 32,))
    neg = ((y * sin).to(tl.int32, bitcast=True) ^ -2147483648).to(
        tl.float32, bitcast=True
    )

    # BF16 and FP16 carry 8 and 11 significant bits. Coefficients with at
    # most 16 and 13 bits, respectively, give exact FP32 products whenever
    # nonzero operands are in [2**-32, 2**32). Otherwise compensate as for
    # prefill. In particular the two odd lanes fuse different products.
    mask: tl.constexpr = 0xFF if values.dtype == tl.bfloat16 else 0x7FF
    low = (cs.to(tl.int32, bitcast=True) | sn.to(tl.int32, bitcast=True)) & mask
    # Combine the phase and operand checks in a single vector reduction.
    # _outside returns 0..7, so every mask fits exactly in FP32 (at most 11 bits).
    phase_bad = low | _outside(cs) | _outside(sn)
    data_bad = tl.reshape(_outside(x) | _outside(y), (TILE, 32))
    flags = tl.reshape(data_bad | phase_bad[None, :], (TILE * 32,))
    if tl.max(flags.to(tl.float32), 0) != 0:
        first = _checked_fma(x, cos, neg)
        if CACHE:
            second = _checked_fma(y, cos, x * sin)
        else:
            second = _checked_fma(x, sin, y * cos)
    else:
        first = x * cos + neg
        second = y * cos + x * sin
    return tl.interleave(first.to(values.dtype), second.to(values.dtype))


@libentry()
@triton.jit(
    do_not_specialize_on_alignment=list(range(9)),
    do_not_specialize=list(range(20)),
)
def _ascend_decode_kernel(
    QL,
    QPE,
    KV,
    KPE,
    OUT,
    CACHE,
    SLOTS,
    POS,
    TABLE,
    QS0,
    QS1,
    PS0,
    PS1,
    KS0,
    CS0,
    CS1,
    SS0,
    IDS0,
    HEADS,
    PAGE,
    ROPE: tl.constexpr,
    HEAD_TILE: tl.constexpr,
):
    # X identifies the token. Y covers query tiles and, on short grids,
    # one extra program per token. The first row always writes the record.
    token = tl.program_id(0).to(tl.int64)
    item = tl.program_id(1)
    groups = tl.cdiv(HEADS, HEAD_TILE)
    group = item + groups - tl.num_programs(1)
    pos = POS + token * IDS0
    if item == 0:
        slot = tl.load(SLOTS + token * SS0)
        if slot >= 0:
            page = slot // PAGE
            row = CACHE + page * CS0 + (slot - page * PAGE) * CS1
            _write_cache_prefix(KV + token * 512, row)
            pe = tl.load(KPE + token * KS0 + tl.arange(0, 64))
            if ROPE:
                pe = _rotate_heads(pe, pos, TABLE, 1, True)
            bits = pe.to(tl.uint16, bitcast=True)
            tail = tl.interleave(bits.to(tl.uint8), (bits >> 8).to(tl.uint8))
            tl.store(row + 528 + tl.arange(0, 128), tail)

    # With a dedicated cache row the first program has group -1.
    # Query output is independent of slot validity.
    if group >= 0:
        head = group * HEAD_TILE
        h = tl.arange(0, HEAD_TILE)[:, None]
        col = tl.arange(0, 512)[None, :]
        lane = tl.arange(0, 64)[None, :]
        dst = OUT + (token * HEADS + head) * 576 + h * 576
        latent = QL + token * QS0 + head.to(tl.int64) * QS1 + h * QS1 + col
        src = QPE + token * PS0 + head.to(tl.int64) * PS1 + h * PS1 + lane
        live = h < HEADS - head
        tl.store(dst + col, tl.load(latent, mask=live, other=0), mask=live)
        pe = tl.load(src, mask=live, other=0)
        if ROPE:
            pe = tl.reshape(
                _rotate_heads(pe, pos, TABLE, HEAD_TILE, False), (HEAD_TILE, 64)
            )
        tl.store(dst + 512 + lane, pe, mask=live)


_last_plan = None
_hooks = getattr(getattr(triton, "knobs", None), "runtime", None)
_jit = getattr(_ascend_decode_kernel, "jit_function", None)
_enter = getattr(_hooks, "launch_enter_hook", None)
_leave = getattr(_hooks, "launch_exit_hook", None)


def _plain_launch():
    return (
        _hooks.launch_enter_hook is _enter
        and _hooks.launch_exit_hook is _leave
        and not (_hooks.debug or _enter.calls or _leave.calls or _jit.pre_run_hooks)
    )


def _packet_matches(source):
    # Check the concrete host stub, including optional hidden fields. A
    # release number alone does not identify a vendor's kernel packet.
    start = "struct __attribute__((packed)) {"
    end = "} args = {"
    if source.count(start) != 1 or source.count(end) != 1:
        return False
    fields = source.split(start, 1)[1].split(end, 1)[0]
    fields = " ".join(line.partition("//")[0] for line in fields.splitlines())
    ptrs = ["ffts_addr", "syncBlockLock", "workspace_addr"]
    ptrs.extend(f"arg{i}" for i in range(9))
    ints = [f"arg{i}" for i in range(9, 20)] + ["gridX", "gridY", "gridZ"]
    layout = [f"void* {key} __attribute__((aligned(8)));" for key in ptrs]
    layout.extend(f"int32_t {key} __attribute__((aligned(4)));" for key in ints)
    return fields.split() == " ".join(layout).split() and (
        "rtKernelLaunch(func, blockNum, static_cast<void*>(&args), sizeof(args), NULL, stream);"
        in source
    )


@lru_cache(maxsize=8)
def _known_packet(compiled):
    try:
        from triton.backends.ascend.driver import make_launcher

        src = compiled.src
        signature = dict(enumerate(src.signature.values()))
        return _packet_matches(
            make_launcher(src.constants, signature, compiled.metadata)
        )
    except (ImportError, AttributeError, KeyError, TypeError, ValueError):
        return False


def _can_plan(compiled, tensors):
    # This bridge only accepts the uninstrumented FlagTree FFTS SIMD ABI.
    # A compiler with different arguments, scheduling or scratch buffers
    # continues to use its own launcher.
    if (
        triton.__version__ != "3.5.1"
        or not hasattr(_hooks, "debug")
        or not hasattr(_jit, "pre_run_hooks")
        or not hasattr(_enter, "calls")
        or not hasattr(_leave, "calls")
        or not _plain_launch()
    ):
        return False
    launcher = getattr(compiled, "run", None)
    if (
        (type(launcher).__module__, type(launcher).__name__)
        != ("triton.backends.ascend.driver", "NPULauncher")
        or getattr(launcher, "compile_only", True)
        or getattr(launcher, "enable_msprof_register_tensor", True)
        or getattr(getattr(launcher, "launch", None), "__module__", None)
        != "__triton_launcher"
        or type(getattr(compiled, "function", None)) is not int
        or not compiled.function
        or any(type(t) is not torch.Tensor for t in tensors)
        or os.getenv("TRITON_ENABLE_TASKQUEUE", "true").lower() not in ("true", "1")
        or any(
            os.getenv(key, "").lower() in ("true", "1")
            for key in (
                "TRITON_DEVICE_PRINT",
                "TRITON_ENABLE_SANITIZER",
                "TRITON_INTERPRET",
            )
        )
    ):
        return False
    try:
        from triton.backends.ascend.utils import (
            _is_auto_map_parallel_blocks_enabled,
            triton_support_ffts,
        )
    except ImportError:
        return False

    md = compiled.metadata
    src = compiled.src
    if not isinstance(getattr(src, "attrs", None), dict):
        return False
    signature = tuple(src.signature.values())
    return (
        getattr(md, "mix_mode", None) == "aiv"
        and getattr(md, "parallel_mode", None) == "simd"
        and not getattr(md, "force_simt_only", True)
        and not getattr(md, "debug", True)
        and not getattr(md, "debug_enabled", False)
        and not getattr(md, "debug_launch_hidden_arg", False)
        and not getattr(md, "instrumentation_mode", "")
        and getattr(md, "lock_num", 0) <= 0
        and getattr(md, "workspace_size", 0) <= 0
        and triton_support_ffts()
        and not _is_auto_map_parallel_blocks_enabled(
            getattr(md, "enable_auto_blockify", None)
        )
        and all(t.startswith("*") for t in signature[:9])
        and signature[9:] == ("i32",) * 11 + ("constexpr",) * 2
        and set(src.constants) == {(20,), (21,)}
        and not any(attrs for (index,), attrs in src.attrs.items() if index < 9)
        and _known_packet(compiled)
    )


_HOST_SOURCE = r"""
// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <runtime/runtime/rt.h>
#include <torch/csrc/autograd/python_variable.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>

namespace py = pybind11;

// FlagTree SIMD ABI with FFTS enabled. Only the tensor addresses and the
// stream change between calls with identical layouts. Neither is retained.
struct Packet {
    uint64_t control{};
    void *lock{}, *workspace{};
    const void* ptr[9]{};
    int32_t scalar[11]{};
    uint32_t gx{}, gy{}, gz{1};
};
static_assert(sizeof(Packet) == 152 && offsetof(Packet, ptr) == 24);
static_assert(offsetof(Packet, scalar) == 96 && offsetof(Packet, gx) == 140);

struct Layout {
    c10::ScalarType dtype;
    int64_t dims[3], strides[3];

    void set(const at::Tensor& t, int rank) {
        dtype = t.scalar_type();
        TORCH_CHECK(t.dim() == rank && t.layout() == c10::kStrided);
        std::copy_n(t.sizes().data(), rank, dims);
        std::copy_n(t.strides().data(), rank, strides);
    }

    inline __attribute__((always_inline)) bool matches(const at::Tensor& t, int n) const {
        if (t.unsafeGetTensorImpl()->has_symbolic_sizes_strides() ||
            t.dim() != n || t.scalar_type() != dtype || t.layout() != c10::kStrided) return false;
        auto* a = t.sizes().data();
        auto* b = t.strides().data();
        return a[0] == dims[0] && b[0] == strides[0] &&
               (n < 2 || (a[1] == dims[1] && b[1] == strides[1])) &&
               (n < 3 || (a[2] == dims[2] && b[2] == strides[2]));
    }
};

struct Plan {
    const void* function;
    static constexpr int rank[] = {3, 3, 2, 2, 3, 3, 1, 1, 2};
    c10::Device target{c10::DeviceType::PrivateUse1};
    int count;
    Packet base;
    Layout inputs[9];

    template<int N>
    bool run(PyObject* const* args) const {
        // The page size is argument 7 of the public API and the last i32
        // of the kernel. A mismatch returns to the shared Python validator.
        if (!PyLong_CheckExact(args[7]) || (args[8] == Py_None) != (N == 7) ||
            (args[9] == Py_None) != (N == 7)) return false;
        int overflow;
        if (PyLong_AsLongAndOverflow(args[7], &overflow) != base.scalar[10] || overflow) return false;

        Packet p = base;
        #pragma GCC unroll 1
        for (int i = 0; i < N; ++i) {
            auto* obj = args[i + (i >= 7)];
            if (reinterpret_cast<PyObject*>(Py_TYPE(obj)) != THPVariableClass) return false;
            const auto& t = THPVariable_Unpack(obj);
            if (C10_UNLIKELY(t.device() != target || !inputs[i].matches(t, rank[i]))) return false;
            p.ptr[i] = t.const_data_ptr();
        }
        if constexpr (N == 7) {
            p.ptr[7] = p.ptr[6];
            p.ptr[8] = p.ptr[3];
        }

        auto queue = c10_npu::getCurrentNPUStream();
        if (queue.device_index() != target.index()) return false;
        auto stream = queue.stream(false);
        static const std::string name("kimi_mla_decode");
        // Copy the packet into the queue, never the plan or its Python objects.
        at_npu::native::OpCommand::RunOpApiV3(
            name, [p, func = function, stream]() mutable -> int {
                return rtKernelLaunch(func, p.gx * p.gy, &p, sizeof(p), nullptr, stream);
            }, false, &queue);
        return true;
    }
};

static PyObject* execute(PyObject* self, PyObject* const* args, Py_ssize_t n) {
    auto* capsule = PyTuple_GET_ITEM(self, 0);
    auto* plan = static_cast<Plan*>(PyCapsule_GetPointer(capsule, "fg.kimi_decode"));
    if (!plan) return nullptr;
    try {
        if (n != 10) Py_RETURN_FALSE;
        return PyBool_FromLong(plan->count == 9 ? plan->run<9>(args) : plan->run<7>(args));
    } catch (py::error_already_set& e) {
        e.restore();
    } catch (const std::exception& e) {
        PyErr_SetString(PyExc_RuntimeError, e.what());
    } catch (...) {
        PyErr_SetString(PyExc_RuntimeError, "NPU decode launch failed");
    }
    return nullptr;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    static PyMethodDef method = {
        "run", reinterpret_cast<PyCFunction>(execute), METH_FASTCALL, nullptr
    };
    m.def("bind", [](py::object owner, uintptr_t stub, std::array<uint32_t, 2> grid, int device,
                     py::tuple scalars, py::tuple tensors) -> py::object {
        TORCH_CHECK(stub && grid[0] && grid[1] && (tensors.size() == 7 || tensors.size() == 9));
        auto* plan = new Plan{};
        py::capsule keep(plan, "fg.kimi_decode", [](void* p) { delete static_cast<Plan*>(p); });
        plan->function = reinterpret_cast<const void*>(stub);
        plan->target = c10::Device(c10::DeviceType::PrivateUse1, device);
        plan->count = tensors.size();
        // FFTS control belongs to the device. Only reuse it on a matching
        // current device, with the stream and tensor pointers resolved anew.
        uint32_t size = 0;
        if (c10_npu::getCurrentNPUStream().device_index() != device ||
            rtGetC2cCtrlAddr(&plan->base.control, &size) != RT_ERROR_NONE ||
            !size || !plan->base.control) return py::none();
        plan->base.gx = grid[0];
        plan->base.gy = grid[1];
        TORCH_CHECK(scalars.size() == 13);
        // HEAD_TILE and ROPE are baked into the binary.
        for (int i = 0; i < 11; ++i)
            plan->base.scalar[i] = scalars[i].cast<int32_t>();
        for (int i = 0; i < plan->count; ++i) {
            auto* obj = PyTuple_GET_ITEM(tensors.ptr(), i);
            TORCH_CHECK(THPVariable_CheckExact(obj));
            plan->inputs[i].set(THPVariable_Unpack(obj), Plan::rank[i]);
        }
        // An immutable bound method owns the layout and the compiled module.
        // The queue receives a value copy of the packet, never Python objects.
        auto state = py::make_tuple(keep, owner, scalars);
        auto* run = PyCFunction_NewEx(&method, state.ptr(), nullptr);
        if (!run) throw py::error_already_set();
        return py::reinterpret_steal<py::object>(run);
    });
}
"""


@lru_cache(maxsize=1)
def _get_binder():
    # The optional host extension only submits an already compiled Triton
    # kernel. If unavailable, keep using the standard FlagTree launcher.
    try:
        import torch_npu
        from torch.utils.cpp_extension import load_inline

        cann = Path(
            os.getenv("ASCEND_HOME_PATH", "/usr/local/Ascend/ascend-toolkit/latest")
        )
        npu = Path(torch_npu.__file__).parent
        return load_inline(
            name="_fg_ascend_kimi_ds_mla_decode",
            cpp_sources=_HOST_SOURCE,
            extra_cflags=[
                "-O3",
                "-fvisibility=hidden",
                "-fvisibility-inlines-hidden",
                "-fno-semantic-interposition",
                "-fno-plt",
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
        ).bind
    except (OSError, RuntimeError, ImportError, TypeError) as exc:
        logger.warning("Using the standard Ascend decode launcher: %s", exc)
        return None


def _dispatch(tensors, pointers, metadata):
    global _last_plan
    heads, _, rope = metadata[9:]
    batch = tensors[0].shape[0]
    device = tensors[0].device.index
    # A short RoPE row can use a single smaller tile, reducing the
    # number of masked lanes in the rotation and its range checks.
    max_tile = 32
    tile = 8 if rope and heads <= 8 else max_tile
    groups = (heads + tile - 1) // tile
    # On small grids, independent cache programs use otherwise idle cores.
    separate = groups <= 1 or batch * groups < 128
    width = groups + int(separate)
    total = batch * width
    # Keep the same launch and stride limits for both tile widths.
    if total > 65535 or max(metadata[1], metadata[3]) * max_tile >= 2**31:
        return _launch_decode(tensors, pointers, metadata)
    scalars = (*metadata, tile)
    # _bounded_fma requires separate RN32 operations.
    compiled, _ = _ascend_decode_kernel[(batch, width, 1)](
        *pointers, *scalars, enable_fp_fusion=False, **DISABLE_AUTO_BLOCKIFY
    )
    if not _can_plan(compiled, tensors):
        return
    bind = _get_binder()
    if bind is not None:
        _last_plan = bind(
            compiled, compiled.function, (batch, width), device, scalars, tensors
        )


def fused_kimi_k3_mla_decode_q_concat_ds_mla_insert(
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
    """Concatenate queries and write valid 656-byte DS-MLA slots on Ascend.

    Nonnegative slots must be unique and in range. Positions index the
    provided RoPE table. The two outputs must not overlap any other tensor.
    """
    if logger.isEnabledFor(logging.DEBUG):
        logger.debug("GEMS_ASCEND FUSED_KIMI_K3_MLA_DECODE_Q_CONCAT_DS_MLA_INSERT")
    # The immutable plan owns its binary. Keep a strong local reference
    # even if a concurrent call replaces the cached layout.
    plan = _last_plan
    if (
        plan is not None
        and _hooks.launch_enter_hook is _enter
        and _hooks.launch_exit_hook is _leave
        and not (_hooks.debug or _enter.calls or _leave.calls or _jit.pre_run_hooks)
        and plan(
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
    ):
        return
    if (position_ids is None) != (cos_sin_cache is None):
        raise ValueError("position_ids and cos_sin_cache must be provided together")
    rope = position_ids is not None
    tensors = (ql_nope, q_pe, kv_c_normed, k_pe, mqa_q, k_cache, slot_mapping)
    if rope:
        tensors += (position_ids, cos_sin_cache)
    _decode_checked(tensors, cache_block_size, rope, _dispatch)


__all__ = ["fused_kimi_k3_mla_decode_q_concat_ds_mla_insert"]
