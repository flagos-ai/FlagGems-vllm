# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors

import logging
from functools import partial
from types import BuiltinFunctionType
from typing import NamedTuple

import torch
import triton

from flaggems_vllm.ops.fused_kimi_k3_mla_decode_q_concat_ds_mla_insert import (
    _decode_checked,
    _decode_kernel,
    _grouped_decode_kernel,
    _launch_decode,
)

logger = logging.getLogger(__name__)
_last_plan = None
_plans = {}
_tensor_guards = None
_kernels = {}
if triton.__version__.split(".")[:2] == ["3", "6"] and hasattr(triton.backends, "hcu"):
    try:
        from flagtree import _flagprism
        from triton import knobs
        from triton.backends.hcu import driver as hcu_driver

        _current_device = torch._C._cuda_getDevice
        _current_stream = torch._C._cuda_getCurrentRawStream
        _hooks = knobs.runtime
        if (
            getattr(hcu_driver, "_BASE_ARGS_FORMAT", None) == "piiiKKOOOOOO"
            and type(getattr(_flagprism, "_components", None)) is dict
            and all(
                not kernel._has_flagtune_tuner
                and not getattr(kernel.fn, "shared_config_pre_hook", None)
                and all(config.pre_hook is None for config in kernel.fn.configs)
                for kernel in (_decode_kernel, _grouped_decode_kernel)
            )
        ):
            for kernel in (_decode_kernel, _grouped_decode_kernel):
                # Preserve the generic computation while making its compiled
                # kernel valid for fresh, unaligned and large HCU allocations.
                fn = kernel.jit_function
                pointers = fn.arg_names[:9]
                _kernels[kernel] = triton.jit(
                    fn.fn,
                    do_not_specialize=pointers,
                    do_not_specialize_on_alignment=pointers,
                )
            _tensor_guards = torch._C._dynamo.guards.TensorGuards
    except (ImportError, AttributeError, TypeError):
        pass


class _Plan(NamedTuple):
    check: object
    device: int
    page: int
    rope: bool
    compiled: object  # Keeps the device module loaded.
    launch: object
    metadata: tuple
    scalars: tuple


def _plain_launch():
    # Instrumentation may need the original tensor arguments and JIT metadata.
    return not (
        type(_hooks.launch_enter_hook) is not knobs.HookChain
        or _hooks.launch_enter_hook.calls
        or type(_hooks.launch_exit_hook) is not knobs.HookChain
        or _hooks.launch_exit_hook.calls
        or _hooks.debug
        or knobs.compilation.instrumentation_mode
        or _hooks.jit_cache_hook
        or _hooks.jit_post_compile_hook
        or _hooks.add_stages_inspection_hook
        or _flagprism._components
        or _decode_kernel.jit_function.pre_run_hooks
        or _grouped_decode_kernel.jit_function.pre_run_hooks
    )


def _checked_launch(tensors, pointers, metadata):
    global _last_plan
    heads, page, rope = metadata[9:12]
    batch = pointers[0].shape[0]
    head_tile = 1
    if (
        heads % 8 == 0
        and batch * heads >= 512
        and all(s % 8 == 0 for s in metadata[:4])
    ):
        head_tile = 8
    total = batch * (heads // head_tile + 1)
    if total >= 2**31:
        return _launch_decode(tensors, pointers, metadata)
    grid = (total, 1, 1)
    scalars = (*metadata, head_tile, 0)
    kernel = _grouped_decode_kernel if head_tile > 1 else _decode_kernel
    compiled = _kernels[kernel][grid](*pointers, *scalars, num_warps=4, num_stages=1)
    launcher = compiled.run
    if (
        type(launcher) is not hcu_driver.HIPLauncher
        or type(launcher.launch) is not BuiltinFunctionType
        or launcher.launch.__module__ != "__triton_launcher"
        or launcher.global_scratch_size
        or launcher.profile_scratch_size
        or launcher.launch_cooperative_grid
        or launcher.num_ctas != 1
        or getattr(compiled.metadata, "debug_launch_hidden_arg", False)
        or getattr(compiled.metadata, "tensordesc_meta", None)
        or any(type(t) is not torch.Tensor for t in tensors)
        or getattr(compiled.metadata, "debug_enabled", False)
        or not isinstance(compiled.src.attrs, dict)
        or any(attrs for (index,), attrs in compiled.src.attrs.items() if index < 9)
    ):
        return
    try:
        check = _tensor_guards(
            *tensors, dynamic_dims_sizes=None, dynamic_dims_strides=None
        ).check
    except (TypeError, RuntimeError):
        return
    if check(*tensors):
        first = tensors[0]
        # HCU's ordinary launcher takes the stream after the fixed grid.
        # No scratch or instrumentation arguments are needed for these kernels.
        plan = _Plan(
            check,
            first.device.index,
            page,
            rope,
            compiled,
            partial(launcher.launch, False, *grid),
            (compiled.function, None, None, compiled.packed_metadata, None, None, None),
            scalars,
        )
        _last_plan = plan
        if len(_plans) >= 64:
            _plans.clear()
        key = (first.numel(), page, rope)
        _plans[key] = (plan, *_plans.get(key, ())[:3])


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
    """Write decode queries and paged cache rows on Hygon."""
    logger.debug("GEMS_HYGON FUSED_KIMI_K3_MLA_DECODE_Q_CONCAT_DS_MLA_INSERT")
    rope = position_ids is not None
    if rope != (cos_sin_cache is not None):
        raise ValueError("position_ids and cos_sin_cache must be provided together")
    tensors = (ql_nope, q_pe, kv_c_normed, k_pe, mqa_q, k_cache, slot_mapping)
    if rope:
        tensors = (*tensors, position_ids, cos_sin_cache)
    # Keep a strong local reference from validation through launch. Another
    # thread can replace the last plan or evict the cached kernel meanwhile.
    global _last_plan
    plan = _last_plan
    plain = _tensor_guards is not None and _plain_launch()
    if plain and plan is not None and type(cache_block_size) is int:
        if not (
            plan.rope == rope and plan.page == cache_block_size and plan.check(*tensors)
        ):
            # The common case repeats the latest call. Keep a bounded list for
            # alternating batches and equal-numel queries with different strides.
            plan = None
            if type(ql_nope) is torch.Tensor:
                for other in _plans.get((ql_nope.numel(), cache_block_size, rope), ()):
                    if other.check(*tensors):
                        plan = _last_plan = other
                        break
        if plan is not None and _current_device() == plan.device:
            pointers = tuple(map(torch.Tensor.data_ptr, tensors))
            if not rope:
                pointers = (*pointers, pointers[6], pointers[3])
            plan.launch(
                _current_stream(plan.device), *plan.metadata, *pointers, *plan.scalars
            )
            return
    launch = _checked_launch if plain else _launch_decode
    _decode_checked(tensors, cache_block_size, rope, launch)


__all__ = ["fused_kimi_k3_mla_decode_q_concat_ds_mla_insert"]
