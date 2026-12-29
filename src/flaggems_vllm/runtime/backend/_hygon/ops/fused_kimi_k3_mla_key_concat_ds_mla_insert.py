# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors

import logging
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple, Optional

import torch
import triton

from flaggems_vllm.ops.fused_kimi_k3_mla_key_concat_ds_mla_insert import (
    _fixed_kernel,
    _prefill,
)

logger = logging.getLogger(__name__)

_plans = {}
_recent = (None, None, None, None)
_tensor_guards = None
_current_device = getattr(torch._C, "_cuda_getDevice", None)
_current_stream = getattr(torch._C, "_cuda_getCurrentRawStream", None)
if triton.__version__.split(".")[:2] == ["3", "6"] and hasattr(triton.backends, "hcu"):
    try:
        from triton import knobs

        try:
            from flagtree._flagprism import _registered_components
        except ImportError:
            _registered_components = tuple

        _hooks = knobs.runtime
        _hook_chain_type = getattr(knobs, "HookChain", None)
        if (
            hasattr(_hooks, "launch_enter_hook")
            and hasattr(_hooks, "launch_exit_hook")
            and callable(_current_device)
            and callable(_current_stream)
        ):
            _tensor_guards = torch._C._dynamo.guards.TensorGuards
    except (ImportError, AttributeError, TypeError):
        # The backend package also loads on HCU builds with different ABIs.
        pass


class _Launch(NamedTuple):
    check: object
    buffer_ops: bool
    module: object
    submit: object


@lru_cache(maxsize=1)
def _host_adapter():
    try:
        from torch.utils.cpp_extension import ROCM_HOME, load_inline

        sdk = Path(ROCM_HOME)
        return load_inline(
            name="_fgv_hygon_ds_mla_insert_launch",
            cpp_sources=_HOST_SOURCE,
            with_cuda=False,
            no_implicit_headers=True,
            extra_include_paths=[str(sdk / "include")],
            extra_cflags=["-O2", "-D__HIP_PLATFORM_AMD__"],
            extra_ldflags=["-ltorch_hip", f"-L{sdk / 'lib'}", "-lamdhip64"],
        ).bind
    except Exception as exc:
        logger.debug("HCU prefill host adapter unavailable: %s", exc)
        return None


def _hooks_active():
    enter, leave = _hooks.launch_enter_hook, _hooks.launch_exit_hook
    return (
        (enter is not None and (type(enter) is not _hook_chain_type or enter.calls))
        or (leave is not None and (type(leave) is not _hook_chain_type or leave.calls))
        or getattr(_hooks, "debug", False)
        or getattr(triton.knobs.compilation, "instrumentation_mode", "")
        or _fixed_kernel.jit_function.pre_run_hooks
        or _registered_components()
    )


def _select_config(q, head_tile):
    tokens, heads, _ = q.shape
    if _tensor_guards and tokens * heads >= 4096:
        if heads % 16 == 0:
            return 16, {"num_warps": 2}
        return head_tile, {"num_warps": 1 if head_tile <= 4 else 2}
    return head_tile, {}


def _bind_native(compiled, programs, device, ranges, alignments):
    launcher = compiled.run
    metadata = compiled.metadata
    inputs = [(k, ty) for k, ty in compiled.src.signature.items() if ty != "constexpr"]
    if (
        len(inputs) != 10
        or not all(ty.startswith("*") for _, ty in inputs[:9])
        or inputs[-1] != ("work_base", "i32")
        or getattr(launcher, "global_scratch_size", -1) != 0
        or getattr(launcher, "profile_scratch_size", -1) != 0
        or getattr(launcher, "launch_cooperative_grid", True)
        or metadata.num_ctas != 1
    ):
        return None
    bind = _host_adapter()
    if bind is None:
        return None
    return bind(
        compiled.function,
        programs,
        metadata.num_warps * metadata.warp_size,
        metadata.shared,
        device,
        ranges,
        alignments,
    )


def _bind_triton(compiled, programs, device, ranges, alignments, scalars, rope):
    run = compiled[programs, 1, 1]

    def submit(tensors):
        try:
            if _current_device() != device or torch.cuda.is_current_stream_capturing():
                return False
            args = tensors if rope else (*tensors, tensors[6], tensors[2])
            for i, (tensor, alignment) in enumerate(zip(args, alignments)):
                if tensor.data_ptr() % alignment or (
                    ranges & (1 << i) and tensor.untyped_storage().nbytes() > 2**31 - 1
                ):
                    return False
            stream = _current_stream(device)
        except (AttributeError, RuntimeError, TypeError):
            return False
        # The driver owns its scratch and hidden arguments. Never retry an enqueue.
        run(*args, *scalars, stream=stream)
        return True

    return submit


def _remember(compiled, programs, tensors, scalars, page, rope):
    global _recent
    if _tensor_guards is None:
        return
    try:
        launcher = compiled.run
        metadata = compiled.metadata
        if (
            type(launcher).__module__ != "triton.backends.hcu.driver"
            or type(launcher).__name__ != "HIPLauncher"
            or list(compiled.src.signature) != _fixed_kernel.arg_names
            or scalars[-1] != 0
            or getattr(metadata, "debug_enabled", False)
            or getattr(metadata, "debug_launch_hidden_arg", False)
            or getattr(metadata, "instrumentation_mode", "")
            or _hooks_active()
            or torch.cuda.is_current_stream_capturing()
            or any(type(t) is not torch.Tensor for t in tensors)
        ):
            return
        check = _tensor_guards(
            *tensors, dynamic_dims_sizes=None, dynamic_dims_strides=None
        ).check
        if not check(*tensors):
            return
        attrs = compiled.src.attrs
        ranges = 0
        alignments = []
        for index in range(9):
            constraints = dict(attrs.get((index,), ()))
            if constraints.keys() - {"tt.pointer_range", "tt.divisibility"}:
                return
            width = constraints.get("tt.pointer_range")
            if width is not None:
                if width != 32:
                    return
                ranges |= 1 << index
            alignment = constraints.get("tt.divisibility", 1)
            if type(alignment) is not int or alignment < 1:
                return
            alignments.append(alignment)
        device = tensors[0].device.index
        try:
            submit = _bind_native(compiled, programs, device, ranges, alignments)
        except (AttributeError, RuntimeError, TypeError, ValueError):
            submit = None
        if submit is None:
            submit = _bind_triton(
                compiled, programs, device, ranges, alignments, scalars, rope
            )
        plan = _Launch(check, knobs.hcu.use_buffer_ops, compiled, submit)
    except Exception:
        # The validated call already ran. Failure to construct an optional
        # launch plan must never replay its in-place writes.
        return
    if len(_plans) >= 64:
        _plans.clear()
    _plans[tensors[0].numel(), page, rope] = plan
    _recent = (_plans, page, rope, plan)


def _launch(tensors, page, rope):
    global _recent
    cache, cached_page, cached_rope, plan = _recent
    try:
        if _hooks_active():
            return False
        buffer_ops = knobs.hcu.use_buffer_ops
        # Check the most recently used specification before computing a shape key.
        if (
            cache is not _plans
            or page != cached_page
            or rope is not cached_rope
            or buffer_ops != plan.buffer_ops
            or not plan.check(*tensors)
        ):
            plan = _plans.get((tensors[0].numel(), page, rope))
            if (
                plan is None
                or buffer_ops != plan.buffer_ops
                or not plan.check(*tensors)
            ):
                return False
            _recent = (_plans, page, rope, plan)
    except (AttributeError, RuntimeError, TypeError):
        return False
    return plan.submit(tensors)


def fused_kimi_k3_mla_key_concat_ds_mla_insert(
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
    """Write full keys, optionally rotate Q in place, and insert 656-byte cache rows."""
    logger.debug("GEMS_HYGON FUSED_KIMI_K3_MLA_KEY_CONCAT_DS_MLA_INSERT")
    rope = position_ids is not None
    if rope != (cos_sin_cache is not None):
        raise ValueError("position_ids and cos_sin_cache must be provided together")
    tensors = (q, k_nope, k_pe, kv_c_normed, k_out, k_cache, slot_mapping)
    if rope:
        tensors += (position_ids, cos_sin_cache)
    if (
        _plans
        and type(q) is torch.Tensor
        and type(cache_block_size) is int
        and _launch(tensors, cache_block_size, rope)
    ):
        return
    _prefill(tensors, cache_block_size, rope, _remember, _select_config)


_HOST_SOURCE = r"""
#include <array>
#include <climits>
#include <hip/hip_runtime_api.h>
#include <pybind11/stl.h>
#include <torch/csrc/autograd/python_variable.h>
#include <torch/csrc/inductor/aoti_torch/c/shim.h>

namespace py = pybind11;

// The Python side validates the compiled signature and retains its module.
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("bind", [](uintptr_t fn, unsigned grid, unsigned threads,
                     unsigned shared, int device, unsigned range_mask,
                     std::array<unsigned, 9> alignment) {
        return py::cpp_function([=](py::tuple tensors) {
            const bool rotary = tensors.size() == 9;
            if (!rotary && tensors.size() != 7) return false;
            std::array<uintptr_t, 9> pointers{};
            for (size_t i = 0; i < pointers.size(); ++i) {
                size_t src = rotary || i < 7 ? i : (i == 7 ? 6 : 2);
                if (!THPVariable_CheckExact(tensors[src].ptr())) return false;
                const at::Tensor& t = THPVariable_Unpack(tensors[src].ptr());
                pointers[i] = reinterpret_cast<uintptr_t>(t.const_data_ptr());
                if (alignment[i] == 0 || pointers[i] % alignment[i] ||
                    ((range_mask & (1U << i)) && t.storage().nbytes() > INT32_MAX))
                    return false;
            }
            int current;
            void* stream;
            if (hipGetDevice(&current) != hipSuccess || current != device ||
                aoti_torch_get_current_cuda_stream(device, &stream))
                return false;
            hipStreamCaptureStatus capture;
            if (hipStreamIsCapturing(static_cast<hipStream_t>(stream), &capture) != hipSuccess ||
                capture != hipStreamCaptureStatusNone) return false;
            int32_t work_base = 0;
            uintptr_t scratch = 0;
            void* args[] = {&pointers[0], &pointers[1], &pointers[2], &pointers[3],
                            &pointers[4], &pointers[5], &pointers[6], &pointers[7],
                            &pointers[8], &work_base, &scratch, &scratch};
            auto status = hipModuleLaunchKernel(reinterpret_cast<hipFunction_t>(fn),
                grid, 1, 1, threads, 1, 1, shared,
                static_cast<hipStream_t>(stream), args, nullptr);
            if (status != hipSuccess) throw std::runtime_error(hipGetErrorString(status));
            return true;
        });
    });
}
"""
