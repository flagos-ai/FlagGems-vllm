# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors

import logging
import os
from copy import copy
from functools import lru_cache, reduce
from inspect import Parameter, isbuiltin, signature
from operator import or_
from threading import local
from typing import NamedTuple, Optional

import torch
import triton

from flaggems_vllm.ops.fused_kimi_k3_mla_key_concat_ds_mla_insert import (
    _fixed_kernel,
    _prefill,
)

logger = logging.getLogger(__name__)

try:
    from flagtree import _flagprism
    from triton.runtime._distributed import DistributedRtContext

    _distributed = DistributedRtContext()
    _guard = torch._C._dynamo.guards.TensorGuards
    _runtime = triton.knobs.runtime
    _compilation = triton.knobs.compilation
    _get_device = torch._C._cuda_getDevice
    _get_stream = torch._C._cuda_getCurrentRawStream
except (ImportError, AttributeError):
    _guard = None

_state = local()


class _Launch(NamedTuple):
    page: int
    rope: bool
    device: int
    matches: object
    module: object  # Keep the device function alive.
    submit: object


def _can_reuse():
    try:
        jit = _fixed_kernel.jit_function
        return (
            triton.__version__ == "3.6.0"
            and not jit.pre_run_hooks
            and not jit.debug
            and not _runtime.launch_enter_hook.calls
            and not _runtime.launch_exit_hook.calls
            and not _runtime.debug
            and not _runtime.add_stages_inspection_hook
            and not _compilation.instrumentation_mode
            and not _flagprism._components
            # FlagTree cannot append distributed arguments before a context
            # is initialized. Decline reuse for any initialized context.
            and _distributed._init_count == 0
        )
    except AttributeError:
        return False


def _select_config(q, head_tile):
    tokens, heads, _ = q.shape
    if tokens * (heads // head_tile + 1) < 1024:
        return head_tile, {}
    # On a full grid a single wavefront avoids cross-wave reductions for
    # narrow tiles. Wider tiles amortize the shared key over more heads.
    if heads >= 16 and heads % 16 == 0:
        head_tile = 16
    return head_tile, {"num_warps": 1 if head_tile == 4 else 2}


@lru_cache(maxsize=1)
def _host_adapter():
    try:
        from torch.utils.cpp_extension import load_inline

        sdk = os.environ["MACA_PATH"]
        return load_inline(
            name="_fgv_metax_ds_mla_insert_launch",
            cpp_sources=_HOST_SOURCE,
            with_cuda=False,
            no_implicit_headers=True,
            extra_include_paths=[os.path.join(sdk, "include")],
            extra_cflags=["-O2", "-D__MACA__"],
            extra_ldflags=["-L" + os.path.join(sdk, "lib"), "-lmcruntime"],
        ).bind
    except Exception as exc:
        logger.debug("MACA prefill host adapter unavailable: %s", exc)
        return None


def _bind_submit(compiled, programs, prefix, scalars):
    # The MACA driver omits constexpr arguments and appends two scratch
    # pointers. Specialize only the exact, single-CTA signature used here.
    meta = compiled.metadata
    signature = compiled.src.signature
    args = [(name, ty) for name, ty in signature.items() if ty != "constexpr"]
    if (
        list(signature) == _fixed_kernel.arg_names
        and len(args) == 10
        and all(ty.startswith("*") for _, ty in args[:9])
        and args[-1] == ("work_base", "i32")
        and scalars[-1] == 0
        and meta.target.backend == "maca"
        and meta.warp_size == meta.target.warp_size == 64
        and meta.num_ctas == 1
        and not meta.debug
        and not meta.instrumentation_mode
        and not meta.launch_cooperative_grid
        and not getattr(meta, "debug_launch_hidden_arg", False)
        and compiled.packed_metadata == (meta.num_warps, 1, meta.shared, 1, 1, 1)
    ):
        bind = _host_adapter()
        if bind is not None:
            return bind(
                compiled.function,
                programs,
                meta.num_warps * meta.warp_size,
                meta.shared,
            )

    # Retain the driver's built-in launcher when no host compiler is available.
    launch = compiled.run.launch

    def submit(tensors):
        pointers = tuple(map(torch.Tensor.data_ptr, tensors))
        if reduce(or_, pointers) % 16:
            return False
        if len(pointers) == 7:
            pointers += (pointers[6], pointers[2])
        launch(*(prefix + pointers + scalars))
        return True

    return submit


def _remember(compiled, programs, tensors, scalars, page, rope):
    # The kernel has already updated the caller's tensors. Recording a launch
    # is optional and must neither fail the call nor replay those writes.
    try:
        if (
            not _can_reuse()
            or _distributed.is_lite_mode
            or _get_stream(tensors[0].get_device()) != 0
        ):
            return
        if any(type(t) is not torch.Tensor for t in tensors):
            return
        from triton.backends.metax.driver import MacaLauncher

        launcher = compiled.run
        if type(launcher) is not MacaLauncher:
            return
        # Only the ordinary, scratch-free ABI has a fixed launch prefix.
        params = signature(launcher).parameters
        expected = ("gridX", "gridY", "gridZ", "stream", "function", "args")
        if (
            tuple(params) != expected
            or params["args"].kind is not Parameter.VAR_POSITIONAL
            or launcher.global_scratch_size != 0
            or launcher.profile_scratch_size != 0
            or launcher._debug_enabled
            or not isbuiltin(launcher.launch)
            or launcher.launch.__module__ != "__triton_launcher"
        ):
            return
        # MACA specializes pointer alignment. Accept only the observed 16-byte
        # specialization and recheck live addresses on every hit.
        attrs = getattr(getattr(compiled, "src", None), "attrs", None)
        if not isinstance(attrs, dict) or any(
            not isinstance(index, tuple)
            or len(index) != 1
            or index[0] < 9
            and any(tuple(a) != ("tt.divisibility", 16) for a in values)
            for index, values in attrs.items()
        ):
            return
        if reduce(or_, map(torch.Tensor.data_ptr, tensors)) % 16:
            return
        guard = _guard(
            *tensors,
            dynamic_dims_sizes=[list(t.shape) for t in tensors],
            dynamic_dims_strides=[list(t.stride()) for t in tensors],
        )
        if not guard.check(*tensors):
            return
        # Observe the driver's argument packing without enqueuing a second
        # kernel. Only the private copy sees markers instead of live pointers.
        probe = copy(launcher)
        if probe is launcher:
            return
        seen = []
        probe.launch = lambda *args: seen.append(args)
        markers = tuple(object() for _ in range(9 + len(scalars)))
        grid = (programs, 1, 1, 0, compiled.function)
        metadata = (compiled.packed_metadata, None, None, None)
        probe(*grid, *metadata, *markers)
        prefix = grid + (None, None) + metadata
        if seen != [prefix + markers]:
            return
        _state.plan = _Launch(
            page,
            rope,
            tensors[0].get_device(),
            guard.check,
            compiled,
            _bind_submit(compiled, programs, prefix, scalars),
        )
    except Exception:
        _state.plan = None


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
    """Write full keys, optionally rotate Q, and insert 656-byte cache rows."""
    logger.debug("GEMS_METAX FUSED_KIMI_K3_MLA_KEY_CONCAT_DS_MLA_INSERT")
    rope = position_ids is not None
    if rope != (cos_sin_cache is not None):
        raise ValueError("position_ids and cos_sin_cache must be provided together")
    if rope:
        tensors = (
            q,
            k_nope,
            k_pe,
            kv_c_normed,
            k_out,
            k_cache,
            slot_mapping,
            position_ids,
            cos_sin_cache,
        )
    else:
        tensors = (q, k_nope, k_pe, kv_c_normed, k_out, k_cache, slot_mapping)
    plan = getattr(_state, "plan", None)
    if (
        plan is not None
        and type(cache_block_size) is int
        and cache_block_size == plan.page
        and rope == plan.rope
        and plan.matches(*tensors)
        and _get_device() == plan.device
        and _get_stream(plan.device) == 0
        and _can_reuse()
        # False means the address checks declined the call before enqueue.
        # Propagate launch errors without replaying the in-place rotation.
        and plan.submit(tensors)
    ):
        return
    _prefill(
        tensors, cache_block_size, rope, _remember if _guard else None, _select_config
    )


_HOST_SOURCE = r"""
#include <torch/csrc/autograd/python_variable.h>
#include <mcr/mc_runtime_api.h>

// The compiled Triton function expects nine device pointers, an i32 work
// offset and two scratch pointers. No storage is held between submissions.
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("bind", [](uintptr_t fn, unsigned grid, unsigned threads, unsigned shared) {
        return py::cpp_function([=](py::tuple tensors) {
            const auto count = tensors.size();
            if (count != 7 && count != 9) return false;
            uintptr_t pointers[9];
            for (size_t i = 0; i < count; ++i) {
                PyObject* obj = PyTuple_GET_ITEM(tensors.ptr(), i);
                if (!THPVariable_CheckExact(obj)) return false;
                auto ptr = THPVariable_Unpack(obj).const_data_ptr();
                pointers[i] = reinterpret_cast<uintptr_t>(ptr);
                if (!ptr || pointers[i] % 16) return false;
            }
            if (count == 7) {
                pointers[7] = pointers[6];
                pointers[8] = pointers[2];
            }
            int32_t base = 0;
            uintptr_t scratch = 0;
            void* args[] = {&pointers[0], &pointers[1], &pointers[2], &pointers[3],
                            &pointers[4], &pointers[5], &pointers[6], &pointers[7],
                            &pointers[8], &base, &scratch, &scratch};
            mcError_t status;
            {
                py::gil_scoped_release release;
                status = mcModuleLaunchKernel(
                    reinterpret_cast<mcFunction_t>(fn), grid, 1, 1, threads, 1, 1,
                    shared, nullptr, args, nullptr);
            }
            if (status != mcSuccess) throw std::runtime_error(mcGetErrorString(status));
            return true;
        });
    });
}
"""
