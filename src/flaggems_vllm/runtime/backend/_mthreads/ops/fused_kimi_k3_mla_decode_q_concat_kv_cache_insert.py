# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors

import logging
from threading import local
from typing import Callable, NamedTuple

import torch
import triton

from flaggems_vllm.ops.fused_kimi_k3_mla_decode_q_concat_kv_cache_insert import (
    _decode_checked,
    _decode_four_heads_kernel,
    _decode_kernel,
)
from flaggems_vllm.runtime import torch_device_fn

logger = logging.getLogger(__name__)
_state = local()
_tensor_guards = getattr(
    getattr(getattr(torch._C, "_dynamo", None), "guards", None), "TensorGuards", None
)
_knobs = getattr(triton, "knobs", None)
try:
    from flagtree import _flagprism

    _components = _flagprism._registered_components
except (ImportError, AttributeError):
    _components = None


class _Plan(NamedTuple):
    check: Callable[..., bool]
    page_size: int
    rope: bool
    device: int
    kernel: object
    run: Callable[..., None]
    scalars: tuple


def _can_reuse(kernel):
    # Re-enter the checked dispatch when tuning or instrumentation owns a hook.
    return (
        _knobs is not None
        and _components is not None
        and not _components()
        and not _knobs.runtime.debug
        and not _knobs.compilation.instrumentation_mode
        and not _knobs.runtime.add_stages_inspection_hook
        and not kernel.jit_function.pre_run_hooks
        and not kernel._has_flagtune_tuner
        and not getattr(kernel.fn, "shared_config_pre_hook", None)
        and all(cfg.pre_hook is None for cfg in kernel.fn.configs)
    )


def _aligned(tensors):
    return all(t.data_ptr() % _decode_kernel.divisibility == 0 for t in tensors)


def _launch(grid, pointers, scalars):
    heads, page_size, rope = scalars[9:12]
    batch = pointers[0].shape[0]
    kernel = _decode_kernel
    # Keep each query row intact. Large head groups share a position and table.
    if heads >= 32 and heads % 4 == 0 and heads // 4 < 65535:
        kernel = _decode_four_heads_kernel
        grid = (batch, heads // 4 + 1, 1)
        scalars = scalars[:12]
    elif heads < 65535:
        grid = (batch, heads + 1, 1)
        scalars = (*scalars[:12], False, 0, False)
    compiled, _ = kernel[grid](*pointers, *scalars)
    tensors = pointers if rope else pointers[:7]
    if (
        _tensor_guards is None
        or not _can_reuse(kernel)
        or any(type(t) is not torch.Tensor for t in tensors)
        or not _aligned(tensors)
    ):
        return
    try:
        guard = _tensor_guards(
            *tensors, dynamic_dims_sizes=None, dynamic_dims_strides=None
        ).check
    except TypeError:
        return
    if guard(*tensors):
        _state.plan = _Plan(
            guard,
            page_size,
            rope,
            tensors[0].get_device(),
            kernel,
            compiled[grid],
            scalars,
        )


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
    """Write decode queries and paged KV cache rows on MThreads."""
    logger.debug("GEMS_MTHREADS FUSED_KIMI_K3_MLA_DECODE_Q_CONCAT_KV_CACHE_INSERT")
    plan = getattr(_state, "plan", None)
    rope = position_ids is not None
    if (
        plan is not None
        and type(cache_block_size) is int
        and cache_block_size == plan.page_size
        and rope == plan.rope
        and rope == (cos_sin_cache is not None)
    ):
        tensors = (ql_nope, q_pe, kv_c_normed, k_pe, mqa_q, k_cache, slot_mapping)
        if rope:
            tensors = (*tensors, position_ids, cos_sin_cache)
        # TensorGuards checks dtype, shape, strides and device. Storage can be
        # rebound with set_(), so check alignment and pass the live tensors.
        if (
            plan.check(*tensors)
            and _aligned(tensors)
            and torch_device_fn.current_device() == plan.device
            and _can_reuse(plan.kernel)
        ):
            if not rope:
                tensors = (*tensors, slot_mapping, k_pe)
            plan.run(*tensors, *plan.scalars)
            return
    _decode_checked(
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
        _launch,
    )


__all__ = ["fused_kimi_k3_mla_decode_q_concat_kv_cache_insert"]
