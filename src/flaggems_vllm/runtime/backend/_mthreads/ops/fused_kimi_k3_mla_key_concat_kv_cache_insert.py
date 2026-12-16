# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors

import logging
import operator
import threading
from functools import reduce
from typing import Callable, NamedTuple, Optional

import torch
import triton

from flaggems_vllm.ops.fused_kimi_k3_mla_key_concat_kv_cache_insert import _fixed_kernel
from flaggems_vllm.ops.fused_kimi_k3_mla_key_concat_kv_cache_insert import (
    fused_kimi_k3_mla_key_concat_kv_cache_insert as _generic,
)
from flaggems_vllm.runtime import torch_device_fn

logger = logging.getLogger(__name__)
_state = threading.local()
_tensor_guard = getattr(
    getattr(getattr(torch._C, "_dynamo", None), "guards", None), "TensorGuards", None
)
_knobs = getattr(triton, "knobs", None)
try:
    from flagtree import _flagprism
except ImportError:
    _flagprism = None


class _Plan(NamedTuple):
    check: Callable
    grid: tuple
    run: Optional[Callable]
    constants: tuple
    page: int
    rope: bool
    device: int


def _can_specialize():
    return (
        _tensor_guard is not None
        and getattr(_fixed_kernel.jit_function, "pre_run_hooks", None) == []
        and getattr(getattr(_knobs, "runtime", None), "debug", True) is False
        and not getattr(
            getattr(_knobs, "compilation", None), "instrumentation_mode", True
        )
        and not getattr(
            getattr(_knobs, "runtime", None), "add_stages_inspection_hook", True
        )
        and (
            _flagprism is None
            or not getattr(_flagprism, "_registered_components", lambda: True)()
        )
    )


def _aligned(tensors):
    addresses = map(torch.Tensor.data_ptr, tensors)
    return reduce(operator.or_, addresses) % _fixed_kernel.divisibility == 0


def _make_plan(tensors, page, rope):
    q, kn, pe, _, _, cache, slots = tensors[:7]
    t, h, _ = q.shape
    if (
        not (t and h and cache.size(0))
        or q.device.type != "musa"
        or not _aligned(tensors)
    ):
        return
    guard = _tensor_guard(
        *tensors,
        dynamic_dims_sizes=[list(x.shape) for x in tensors],
        dynamic_dims_strides=[list(x.stride()) for x in tensors],
    )
    if not guard.check(*tensors):
        return
    tile = 4
    limit = 2**31 - 1
    grid = (min(t * triton.cdiv(h, tile), limit), 1, 1)
    constants = (
        t,
        h,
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
    )
    return _Plan(guard.check, grid, None, constants, page, rope, q.get_device())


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
    """Insert prefill keys into paged MUSA storage and rotate Q in place."""
    logger.debug("GEMS_MTHREADS FUSED_KIMI_K3_MLA_KEY_CONCAT_KV_CACHE_INSERT")
    tensors = (q, k_nope, k_pe, kv_c_normed, k_out, k_cache, slot_mapping)
    rope = position_ids is not None
    if rope:
        tensors += (position_ids, cos_sin_cache)
    cacheable = (
        rope == (cos_sin_cache is not None)
        and type(cache_block_size) is int
        and all(type(t) is torch.Tensor for t in tensors)
        and _can_specialize()
    )
    if cacheable:
        plan = getattr(_state, "plan", None)
        if (
            plan is not None
            and plan.page == cache_block_size
            and plan.rope == rope
            and plan.device == torch_device_fn.current_device()
            and plan.check(*tensors)
            and _aligned(tensors)
        ):
            # Passing the current tensors to Triton keeps launch-hook metadata,
            # addresses and the MUSA stream up to date across rebinding.
            pointers = tensors if rope else (*tensors, slot_mapping, k_pe)
            if plan.run is None:
                compiled, _ = _fixed_kernel[plan.grid](*pointers, *plan.constants)
                try:
                    _state.plan = plan._replace(run=compiled[plan.grid])
                except Exception:
                    _state.plan = None
                    logger.debug("Could not cache MUSA kernel runner", exc_info=True)
            else:
                plan.run(*pointers, *plan.constants)
            return
    _generic(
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
    if cacheable:
        # The outputs are already written. Only preparing the next launch is optional.
        try:
            _state.plan = _make_plan(tensors, cache_block_size, rope)
        except Exception:
            _state.plan = None
            logger.debug("Could not cache MUSA launch plan", exc_info=True)
