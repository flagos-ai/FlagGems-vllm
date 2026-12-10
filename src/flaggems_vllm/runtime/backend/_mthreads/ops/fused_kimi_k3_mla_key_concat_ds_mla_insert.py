# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors

import logging
from functools import reduce
from operator import or_
from typing import NamedTuple, Optional

import torch
import triton

from flaggems_vllm.ops.fused_kimi_k3_mla_key_concat_ds_mla_insert import (
    _fixed_kernel,
    _prefill,
)
from flaggems_vllm.runtime import torch_device_fn

logger = logging.getLogger(__name__)

_musac = getattr(torch_device_fn, "_MUSAC", None)
_device = getattr(_musac, "_musa_getDevice", None)
_stream = getattr(_musac, "_musa_getCurrentRawStream", None)
_guard = getattr(
    getattr(getattr(torch._C, "_dynamo", None), "guards", None), "TensorGuards", None
)
_knobs = getattr(triton, "knobs", None)

try:
    from flagtree._flagprism import _registered_components
except ImportError:
    _registered_components = None


class _Launch(NamedTuple):
    check: object
    types: tuple
    device: int
    page: int
    rope: bool
    run: object
    scalars: tuple


_recent = None


def _plain_launch():
    try:
        return (
            not _registered_components()
            and not _fixed_kernel.jit_function.pre_run_hooks
            and not _knobs.runtime.debug
            and not _knobs.compilation.instrumentation_mode
            and not _knobs.runtime.add_stages_inspection_hook
            and not _knobs.runtime.launch_enter_hook.calls
            and not _knobs.runtime.launch_exit_hook.calls
        )
    except (AttributeError, TypeError):
        # Older FlagTree builds use different debugging and profiling interfaces.
        return False


def _select_config(q, head_tile):
    tokens, heads, _ = q.shape
    if tokens * heads >= 8192 and heads % 16 == 0:
        return 16, {"num_warps": 2}
    return head_tile, {}


def _remember(compiled, programs, tensors, scalars, page, rope):
    global _recent
    try:
        launcher = compiled.run
        if (
            _guard is None
            or _device is None
            or _stream is None
            or type(launcher).__module__ != "triton.backends.mthreads.driver"
            or type(launcher).__name__ != "MusaLauncher"
            or launcher._debug_enabled
            or launcher._needs_runtime_expansion
            or not _plain_launch()
            or any(type(t) is not torch.Tensor for t in tensors)
            or reduce(or_, map(torch.Tensor.data_ptr, tensors))
            % _fixed_kernel.divisibility
        ):
            return
        check = _guard(
            *tensors, dynamic_dims_sizes=None, dynamic_dims_strides=None
        ).check
        if check(*tensors):
            _recent = _Launch(
                check,
                tuple(map(type, tensors)),
                tensors[0].get_device(),
                page,
                rope,
                compiled[programs, 1, 1],
                scalars,
            )
    except (AttributeError, TypeError, ValueError, RuntimeError):
        # The normal call has already modified its outputs. An unsupported
        # optional guard or launcher simply leaves subsequent calls on that path.
        return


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
    logger.debug("GEMS_MTHREADS FUSED_KIMI_K3_MLA_KEY_CONCAT_DS_MLA_INSERT")
    rope = position_ids is not None
    if rope != (cos_sin_cache is not None):
        raise ValueError("position_ids and cos_sin_cache must be provided together")
    tensors = (q, k_nope, k_pe, kv_c_normed, k_out, k_cache, slot_mapping)
    if rope:
        tensors += (position_ids, cos_sin_cache)
    plan = _recent
    if (
        plan is not None
        and type(cache_block_size) is int
        and cache_block_size == plan.page
        and rope == plan.rope
        and tuple(map(type, tensors)) == plan.types
        and plan.check(*tensors)
        and _device() == plan.device
        and _plain_launch()
    ):
        # Matching shapes, strides and dtypes can refer to fresh allocations
        # or to views that no longer satisfy the compiled pointer alignment.
        pointers = tuple(map(torch.Tensor.data_ptr, tensors))
        if not reduce(or_, pointers) % _fixed_kernel.divisibility:
            if not rope:
                pointers += (pointers[6], pointers[2])
            plan.run(*pointers, *plan.scalars, stream=_stream(plan.device))
            return
    _prefill(
        tensors,
        cache_block_size,
        rope,
        record_launch=_remember,
        select_config=_select_config,
    )
