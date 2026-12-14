# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors

import logging
from functools import partial, reduce
from operator import or_
from typing import NamedTuple, Optional

import torch
import triton

from flaggems_vllm.ops.fused_kimi_k3_mla_key_concat_ds_mla_insert import (
    _fixed_kernel,
    _prefill,
)

logger = logging.getLogger(__name__)

_plans = {}
_guards = None
_device = getattr(torch._C, "_cuda_getDevice", None)
_stream = getattr(torch._C, "_cuda_getCurrentRawStream", None)
if (
    triton.__version__.split(".")[:2] == ["3", "6"]
    and torch.__version__.split(".")[:2] == ["2", "13"]
    and _device is not None
    and _stream is not None
    and hasattr(getattr(triton, "knobs", None), "runtime")
):
    _hooks = triton.knobs.runtime
    _guards = getattr(
        getattr(getattr(torch._C, "_dynamo", None), "guards", None),
        "TensorGuards",
        None,
    )


class _Plan(NamedTuple):
    check: object
    types: tuple
    device: int
    module: object  # Owns the device function.
    launch: object
    prefix: tuple
    scalars: tuple


def _hooks_active():
    return getattr(
        getattr(_hooks, "launch_enter_hook", None), "calls", True
    ) or getattr(getattr(_hooks, "launch_exit_hook", None), "calls", True)


def _remember(compiled, programs, tensors, scalars, page, rope):
    try:
        launcher = getattr(compiled, "run", None)
        if (
            type(launcher).__module__ != "triton.backends.ppu.driver"
            or type(launcher).__name__ != "HggcLauncher"
            or getattr(compiled.metadata, "debug_enabled", False)
            or getattr(compiled.metadata, "debug_launch_hidden_arg", False)
            or getattr(compiled.metadata, "instrumentation_mode", "")
            or _hooks_active()
            or any(type(t) is not torch.Tensor for t in tensors)
            or reduce(or_, map(torch.Tensor.data_ptr, tensors))
            % _fixed_kernel.divisibility
        ):
            return
        check = _guards(
            *tensors, dynamic_dims_sizes=None, dynamic_dims_strides=None
        ).check
        if not check(*tensors):
            return
        # Keep the PPU driver in charge of its hidden arguments and scratch.
        # With launch hooks disabled, this kernel has no launch metadata.
        prefix = (compiled.function, compiled.packed_metadata, None, None, None)
    except (TypeError, RuntimeError, AttributeError):
        return
    if len(_plans) >= 64:
        _plans.clear()
    _plans[tensors[0].numel(), page, rope] = _Plan(
        check,
        tuple(map(type, tensors)),
        tensors[0].device.index,
        compiled,
        partial(launcher, programs, 1, 1),
        prefix,
        scalars,
    )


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
    logger.debug("GEMS_THEAD FUSED_KIMI_K3_MLA_KEY_CONCAT_DS_MLA_INSERT")
    rope = position_ids is not None
    if rope != (cos_sin_cache is not None):
        raise ValueError("position_ids and cos_sin_cache must be provided together")
    tensors = (q, k_nope, k_pe, kv_c_normed, k_out, k_cache, slot_mapping)
    if rope:
        tensors += (position_ids, cos_sin_cache)

    if _plans and type(q) is torch.Tensor and type(cache_block_size) is int:
        plan = _plans.get((q.numel(), cache_block_size, rope))
        if (
            plan is not None
            and tuple(map(type, tensors)) == plan.types
            and plan.check(*tensors)
            and _device() == plan.device
            and not _hooks_active()
        ):
            # TensorGuards checks sizes, strides, dtype and device. Replacement
            # storage or a different offset can independently change alignment.
            pointers = tuple(map(torch.Tensor.data_ptr, tensors))
            if not reduce(or_, pointers) % _fixed_kernel.divisibility:
                if not rope:
                    pointers += (pointers[6], pointers[2])
                plan.launch(
                    _stream(plan.device), *plan.prefix, *pointers, *plan.scalars
                )
                return
    _prefill(tensors, cache_block_size, rope, _remember if _guards else None)
