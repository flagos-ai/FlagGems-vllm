# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors

import logging
import os
from functools import lru_cache
from pathlib import Path
from typing import Callable, NamedTuple, Optional

import torch
import triton

from flaggems_vllm.ops.fused_kimi_k3_mla_key_concat_kv_cache_insert import _fixed_kernel
from flaggems_vllm.ops.fused_kimi_k3_mla_key_concat_kv_cache_insert import (
    fused_kimi_k3_mla_key_concat_kv_cache_insert as _checked_prefill,
)

logger = logging.getLogger(__name__)


class _Plan(NamedTuple):
    launch: Callable
    compiled: object


# Immutable snapshots hold only launchers and their compiled Triton kernels.
# Bound the retained specializations for requests of varying sequence lengths.
_MAX_PLANS = 16
_plans = ()
_submit = None  # Direct callable for the most recent specialization.

# Submit the compiled Triton kernel through torch-npu's current stream. Keep
# no input tensors. Re-read each address, including the storage offset, even
# if the sizes and strides of a packed view match a cached plan.
_QUEUE_SOURCE = r"""
// SPDX-License-Identifier: Apache-2.0
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <string>
#include <pybind11/pybind11.h>
#include <runtime/runtime/rt.h>
#include <ATen/PythonTorchFunctionTLS.h>
#include <c10/core/impl/TorchDispatchModeTLS.h>
#include <torch/csrc/autograd/python_variable.h>
#include <torch/csrc/Exceptions.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>

namespace py = pybind11;

struct Geometry {
    int64_t sizes[3], strides[3];
    uint64_t dispatch_keys;
    caffe2::TypeMeta dtype;
    uint8_t rank, element_size;
};

// FlagTree SIMD with FFTS, no scratch or sync buffers, nine pointer arguments.
// All non-pointer kernel parameters are constexpr.
struct Args {
    uint64_t control{};
    void *lock{}, *workspace{};
    std::array<const void*, 9> pointers{};
    uint32_t x{}, y{1}, z{1};
};
static_assert(offsetof(Args, x) == 96 && sizeof(Args) == 112);

// RunOpApiV3 transfers the callable to the queue. Each launch owns a
// fresh packet, independent of plan eviction and the other submitters.
struct Launch {
    Args args;
    const void* function;
    aclrtStream stream;

    int operator()() {
        return rtKernelLaunch(function, args.x, &args, sizeof(args), nullptr, stream);
    }
};

struct Plan {
    uintptr_t function;
    uint32_t blocks;
    c10::Device device;
    bool rope;
    Geometry geometry[9]{};
    uint64_t control{};
    py::object page;  // Immutable page dimension, independent of tensor storage.
};

static PyObject* launch(PyObject* capsule, PyObject* const* inputs, Py_ssize_t nargs) try {
    auto plan = static_cast<Plan*>(PyCapsule_GetPointer(capsule, "kimi.prefill"));
    if (!plan) return nullptr;
    const size_t count = plan->rope ? 9 : 7;
    if (C10_UNLIKELY(
        nargs != 10 ||
        (inputs[8] != Py_None) != plan->rope ||
        (inputs[9] != Py_None) != plan->rope ||
        at::impl::torch_function_mode_enabled() || c10::impl::TorchDispatchModeTLS::stack_len()))
        Py_RETURN_FALSE;

    // Common page sizes reuse an integer object. Accept distinct integers
    // with the same value, including pages outside the small-int cache.
    if (C10_UNLIKELY(inputs[7] != plan->page.ptr())) {
        if (!PyLong_CheckExact(inputs[7])) Py_RETURN_FALSE;
        int equal = PyObject_RichCompareBool(inputs[7], plan->page.ptr(), Py_EQ);
        if (equal < 0) return nullptr;
        if (!equal) Py_RETURN_FALSE;
    }

    Launch task;
    auto& args = task.args;
    args.x = plan->blocks;
    args.control = plan->control;
    task.function = reinterpret_cast<const void*>(plan->function);

    // Packed views often come from separate Python objects. Prefetch the
    // metadata for the following checks, without assuming address stability.
    const c10::TensorImpl* impls[9];
    for (size_t i = 0; i < count; ++i) {
        auto obj = inputs[i < 7 ? i : i + 1];
        if (C10_UNLIKELY(reinterpret_cast<PyObject*>(Py_TYPE(obj)) != THPVariableClass))
            Py_RETURN_FALSE;
        impls[i] = THPVariable_Unpack(obj).unsafeGetTensorImpl();
        __builtin_prefetch(impls[i]);
    }
    // Resolve the caller's stream while the tensor metadata is prefetched.
    auto stream = c10_npu::getCurrentNPUStream();
    if (C10_UNLIKELY(stream.device_index() != plan->device.index())) Py_RETURN_FALSE;

    uintptr_t addresses = 0;
    for (size_t i = 0; i < count; ++i) {
        const auto* impl = impls[i];
        const auto& g = plan->geometry[i];
        // A change of layout or a neg/conj view changes the dispatch keys.
        if (C10_UNLIKELY(
            impl->key_set().raw_repr() != g.dispatch_keys ||
            impl->device() != plan->device || impl->dtype() != g.dtype))
            Py_RETURN_FALSE;
        const auto sizes = impl->sizes();
        const auto strides = impl->strides();
        if (C10_UNLIKELY(
            sizes.size() != g.rank || strides.size() != g.rank ||
            sizes[0] != g.sizes[0] || strides[0] != g.strides[0] ||
            (g.rank > 1 && (sizes[1] != g.sizes[1] || strides[1] != g.strides[1])) ||
            (g.rank > 2 && (sizes[2] != g.sizes[2] || strides[2] != g.strides[2]))))
            Py_RETURN_FALSE;
        // The plan fixes a nonempty shape and the element size, but not the
        // storage or its element offset. Both can change even on the same tensor.
        const auto& storage = impl->storage();
        if (C10_UNLIKELY(!storage)) Py_RETURN_FALSE;
        auto base = static_cast<const char*>(storage.data());
        if (C10_UNLIKELY(!base)) Py_RETURN_FALSE;
        auto ptr = base + impl->storage_offset() * g.element_size;
        addresses |= reinterpret_cast<uintptr_t>(ptr);
        args.pointers[i] = ptr;
    }
    // Require the alignment of every freshly resolved address.
    if (C10_UNLIKELY((addresses & 15) != 0)) Py_RETURN_FALSE;
    if (count == 7) {
        args.pointers[7] = args.pointers[6];
        args.pointers[8] = args.pointers[2];
    }
    // Do not drain the stream or bypass the caller's task queue.
    task.stream = stream.stream(false);
    static const std::string name("kimi_prefill");
    at_npu::native::OpCommand::RunOpApiV3(name, task, false, &stream);
    Py_RETURN_TRUE;
} catch (const std::exception&) {
    torch::translate_exception_to_python(std::current_exception());
    return nullptr;
}

static py::object bind(uintptr_t function, uint32_t blocks, py::tuple tensors) {
    if (!function || !blocks || (tensors.size() != 7 && tensors.size() != 9)) return py::none();
    for (auto item : tensors)
        if (!THPVariable_CheckExact(item.ptr())) return py::none();
    auto device = THPVariable_Unpack(tensors[0].ptr()).device();
    if (device.type() != c10::DeviceType::PrivateUse1 ||
        c10_npu::getCurrentNPUStream().device_index() != device.index()) return py::none();
    auto plan = std::make_unique<Plan>(Plan{function, blocks, device, tensors.size() == 9});
    for (size_t i = 0; i < tensors.size(); ++i) {
        const auto& t = THPVariable_Unpack(tensors[i].ptr());
        auto& g = plan->geometry[i];
        if (t.layout() != at::kStrided || t.is_neg() || t.is_conj()) return py::none();
        g.dispatch_keys = t.unsafeGetTensorImpl()->key_set().raw_repr();
        g.dtype = t.dtype();
        g.element_size = static_cast<uint8_t>(t.element_size());
        auto rank = t.sizes().size();
        if (!rank || rank > 3 || t.strides().size() != rank) return py::none();
        g.rank = static_cast<uint8_t>(rank);
        std::copy(t.sizes().begin(), t.sizes().end(), g.sizes);
        std::copy(t.strides().begin(), t.strides().end(), g.strides);
    }
    plan->page = py::int_(plan->geometry[5].sizes[1]);
    // The runtime caches this FFTS control address per device. Bind it on
    // the tensor device and require a matching current stream on every hit.
    uint32_t size{};
    if (rtGetC2cCtrlAddr(&plan->control, &size) != RT_ERROR_NONE || !size || !plan->control)
        return py::none();
    py::capsule self(plan.get(), "kimi.prefill", [](PyObject* obj) {
        delete static_cast<Plan*>(PyCapsule_GetPointer(obj, "kimi.prefill"));
    });
    plan.release();
    static PyMethodDef method = {
        "launch", reinterpret_cast<PyCFunction>(launch), METH_FASTCALL, nullptr
    };
    auto fn = py::reinterpret_steal<py::object>(PyCFunction_NewEx(&method, self.ptr(), nullptr));
    if (!fn) throw py::error_already_set();
    return fn;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("bind", &bind); }
"""


@lru_cache(maxsize=1)
def _queue_builder():
    try:
        import torch_npu
        from torch.utils.cpp_extension import load_inline

        cann = Path(os.environ["ASCEND_HOME_PATH"])
        npu = Path(torch_npu.__file__).parent
        return load_inline(
            name="flaggems_kimi_prefill_queue",
            cpp_sources=_QUEUE_SOURCE,
            extra_cflags=[
                "-O3",
                "-fvisibility=hidden",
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
                "-lascendcl",
            ],
            with_cuda=False,
            no_implicit_headers=True,
        ).bind
    except (ImportError, KeyError, OSError, RuntimeError, TypeError) as exc:
        logger.warning("Using the standard Triton prefill launcher: %s", exc)
        return None


def _compatible(compiled, dtype, rope):
    from triton.backends.ascend.driver import NPULauncher

    md = compiled.metadata
    q_type = "*bf16" if dtype == torch.bfloat16 else "*fp16"
    expected = (q_type,) + ("*i16",) * 5 + ("*i64", "*i64", "*fp32" if rope else "*i16")
    src = compiled.src
    signature = tuple(src.signature.values())
    return (
        type(compiled.run) is NPULauncher
        and not compiled.run.compile_only
        and not compiled.run.enable_msprof_register_tensor
        and md.mix_mode == "aiv"
        and md.num_ctas == 1
        and tuple(md.cluster_dims) == (1, 1, 1)
        and md.bs_task_type == 10
        and md.parallel_mode == "simd"
        and not md.force_simt_only
        and md.enable_auto_blockify is False
        and not md.debug
        and not getattr(md, "debug_enabled", False)
        and not getattr(md, "debug_launch_hidden_arg", False)
        and not getattr(md, "instrumentation_mode", "")
        and not getattr(md, "lock_num", 0)
        and not getattr(md, "workspace_size", 0)
        and not getattr(md, "enable_sync_block_lock", False)
        and not getattr(md, "global_scratch_size", 0)
        and not getattr(md, "profile_scratch_size", 0)
        and tuple(src.signature) == tuple(src.fn.arg_names)
        and signature[:9] == expected
        and all(t == "constexpr" for t in signature[9:])
        and not any(
            key in src.constants
            for i, name in enumerate(src.fn.arg_names[:9])
            for key in (i, (i,), name)
        )
        and all(
            tuple(attr) == ("tt.divisibility", 16)
            for attrs in src.attrs.values()
            for attr in attrs
        )
    )


def _prepare(tensors, page, rope):
    q, kn, pe, _, _, cache, slots = tensors[:7]
    tokens, heads, _ = q.shape
    if not tokens or not heads or not cache.size(0):
        return None
    if any(type(x) is not torch.Tensor or x.data_ptr() % 16 for x in tensors):
        return None
    from triton.backends.ascend import utils

    if (
        utils.backend_policy != "torch_npu"
        or not utils.triton_support_ffts()
        or torch.npu.is_current_stream_capturing()
        or os.getenv("TRITON_ENABLE_TASKQUEUE", "true").lower() not in ("true", "1")
        or any(
            os.getenv(k, "").lower() in ("true", "1")
            for k in (
                "TRITON_DEVICE_PRINT",
                "TRITON_ENABLE_SANITIZER",
                "TRITON_INTERPRET",
            )
        )
    ):
        return None
    with torch.npu.device(q.device), _fixed_kernel.lock:
        limit = min(65535, triton.runtime.driver.active.utils.get_aivector_core_num())
        if limit <= 0:
            return None
        # Size groups from the work per vector core. Copy can group more
        # heads because it needs neither FP32 RoPE temporaries nor Q tails.
        per_core = triton.cdiv(tokens * heads, limit)
        tile = triton.next_power_of_2(min(heads, 32 if rope else 128, max(4, per_core)))
        # The same limit is the grid cap and the loop stride for all batches.
        blocks = min(tokens * triton.cdiv(heads, tile), limit)
        # BiSheng needs the original global element width. Equal-size views
        # keep all strides and offsets. Q remains floating point for RoPE.
        pointers = (q, *(x.view(torch.int16) for x in tensors[1:6]), slots)
        pointers += tensors[7:] if rope else (slots, pointers[2])
        compiled = _fixed_kernel.jit_function.warmup(
            *pointers,
            tokens,
            heads,
            *q.stride()[:2],
            *kn.stride()[:2],
            pe.stride(0),
            *cache.stride()[:2],
            slots.stride(0),
            tensors[7].stride(0) if rope else 1,
            page,
            rope,
            True,
            limit,
            tile,
            grid=(blocks,),
            enable_auto_blockify=False,
        )
        if not _compatible(compiled, q.dtype, rope):
            return None
    bind = _queue_builder()
    if bind is None:
        return None
    run = bind(compiled.function, blocks, tensors)
    # Keep the binary alive with the bound submission function.
    return _Plan(run, compiled) if run is not None else None


_jit = getattr(_fixed_kernel, "jit_function", None)
_knobs = getattr(triton, "knobs", None)
_hooks = getattr(_knobs, "runtime", None)
_enabled = (
    getattr(triton, "__version__", None) == "3.5.1"
    and hasattr(torch._C, "_len_torch_dispatch_stack")
    and hasattr(torch._C, "_is_torch_function_mode_enabled")
    and hasattr(_hooks, "debug")
    and hasattr(getattr(_hooks, "launch_enter_hook", None), "calls")
    and hasattr(getattr(_hooks, "launch_exit_hook", None), "calls")
    and hasattr(_jit, "pre_run_hooks")
)


def _dispatch(args, eligible):
    global _plans, _submit
    plans = _plans
    if eligible:
        # The most recent plan was tried directly by the public entry.
        for i in range(1, len(plans)):
            if plans[i].launch(*args):
                _plans = (plans[i], *plans[:i], *plans[i + 1 :])
                _submit = plans[i].launch
                return

    # Execute the checked path exactly once. Preparing a new specialization
    # must not replay the in-place query rotation.
    _checked_prefill(*args)
    page = args[7]
    if (
        eligible
        and type(page) is int
        and not torch._C._len_torch_dispatch_stack()
        and not torch._C._is_torch_function_mode_enabled()
    ):
        rope = args[8] is not None
        tensors = args[:7] + args[8:] if rope else args[:7]
        try:
            plan = _prepare(tensors, page, rope)
        except (AttributeError, ImportError, TypeError):
            logger.debug("Unsupported Ascend prefill launcher ABI", exc_info=True)
            return
        if plan is not None:
            _plans = (plan, *_plans[: _MAX_PLANS - 1])
            _submit = plan.launch


def fused_kimi_k3_mla_key_concat_kv_cache_insert(
    q: torch.Tensor,
    k_nope: torch.Tensor,
    k_pe: torch.Tensor,
    kv_c_normed: torch.Tensor,
    k_out: torch.Tensor,
    k_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    cache_block_size: int,
    position_ids: Optional[torch.Tensor] = None,
    cos_sin_cache: Optional[torch.Tensor] = None,
) -> None:
    """Assemble prefill keys, optionally rotating the query tails in place.

    Negative slots skip only the cache write. Nonnegative slots must be unique
    and in range. Positions index the supplied table. Packed projections may
    share storage provided their written regions do not overlap other inputs.
    """
    logger.debug("GEMS_ASCEND FUSED_KIMI_K3_MLA_KEY_CONCAT_KV_CACHE_INSERT")
    # Keep runtime replacements and dynamically installed hooks observable.
    try:
        hooks = _knobs.runtime
        if (
            _jit.pre_run_hooks
            or hooks.launch_enter_hook.calls
            or hooks.launch_exit_hook.calls
            or hooks.debug
        ):
            eligible = False
        else:
            eligible = _enabled
    except AttributeError:
        eligible = False
    if (
        eligible
        and _submit is not None
        and _submit(
            q,
            k_nope,
            k_pe,
            kv_c_normed,
            k_out,
            k_cache,
            slot_mapping,
            cache_block_size,
            position_ids,
            cos_sin_cache,
        )
    ):
        return
    _dispatch(
        (
            q,
            k_nope,
            k_pe,
            kv_c_normed,
            k_out,
            k_cache,
            slot_mapping,
            cache_block_size,
            position_ids,
            cos_sin_cache,
        ),
        eligible,
    )


__all__ = ["fused_kimi_k3_mla_key_concat_kv_cache_insert"]
