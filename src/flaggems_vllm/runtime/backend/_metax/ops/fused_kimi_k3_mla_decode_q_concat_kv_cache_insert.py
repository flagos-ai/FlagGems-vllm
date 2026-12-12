# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors

import logging
from functools import reduce
from operator import or_
from threading import local
from typing import Callable, NamedTuple

import torch

from flaggems_vllm.ops.fused_kimi_k3_mla_decode_q_concat_kv_cache_insert import (
    _decode_checked,
    _decode_four_heads_kernel,
    _decode_kernel,
)

logger = logging.getLogger(__name__)
_state = local()
_tensor_guards = getattr(
    getattr(getattr(torch._C, "_dynamo", None), "guards", None), "TensorGuards", None
)


class _Plan(NamedTuple):
    page_size: int
    rope: bool
    check: Callable
    device: int
    run: Callable
    scalars: tuple


def _aligned(tensors):
    # A storage rebind can change alignment without changing tensor metadata.
    return (
        reduce(or_, map(torch.Tensor.data_ptr, tensors)) % _decode_kernel.divisibility
        == 0
    )


def _launch(grid, pointers, scalars):
    heads, page_size, rope = scalars[9:12]
    batch = pointers[0].shape[0]
    kernel = _decode_kernel
    if batch > 1 and heads >= 32 and heads % 4 == 0 and heads // 4 < 65535:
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
        or kernel._has_flagtune_tuner
        or getattr(kernel.fn, "shared_config_pre_hook", None)
        or any(cfg.pre_hook is not None for cfg in kernel.fn.configs)
        or any(type(t) is not torch.Tensor for t in tensors)
        or not _aligned(tensors)
    ):
        return
    try:
        guard = _tensor_guards(
            *tensors,
            dynamic_dims_sizes=[list(t.shape) for t in tensors],
            dynamic_dims_strides=[list(t.stride()) for t in tensors],
        ).check
    except (TypeError, RuntimeError):
        return
    if guard(*tensors):
        _state.plan = _Plan(
            page_size, rope, guard, tensors[0].get_device(), compiled[grid], scalars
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
    """Write decode queries and valid paged cache rows on MetaX."""
    logger.debug("GEMS_METAX FUSED_KIMI_K3_MLA_DECODE_Q_CONCAT_KV_CACHE_INSERT")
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
        if (
            plan.check(*tensors)
            and _aligned(tensors)
            and torch.cuda.current_device() == plan.device
        ):
            pointers = tensors if rope else (*tensors, slot_mapping, k_pe)
            # The compiled launcher resolves the current stream and hooks on every call.
            plan.run(*pointers, *plan.scalars)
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
