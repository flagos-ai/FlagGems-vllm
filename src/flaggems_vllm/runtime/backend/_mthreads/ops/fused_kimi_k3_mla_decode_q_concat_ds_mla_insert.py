# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors

import logging
from threading import local
from typing import NamedTuple

import torch

from flaggems_vllm.ops.fused_kimi_k3_mla_decode_q_concat_ds_mla_insert import (
    _decode_checked,
    _decode_kernel,
    _grouped_decode_kernel,
)
from flaggems_vllm.runtime import torch_device_fn
from flaggems_vllm.runtime.backend._mthreads.ops.fused_kimi_k3_mla_decode_q_concat_kv_cache_insert import (
    _can_reuse,
    _tensor_guards,
)

logger = logging.getLogger(__name__)
_state = local()


class _Plan(NamedTuple):
    check: object
    page_size: int
    rope: bool
    device: int
    kernel: object
    run: object
    scalars: tuple
    alignment: tuple


def _alignment(tensors):
    return tuple(t.data_ptr() % _decode_kernel.divisibility for t in tensors)


def _launch(tensors, pointers, metadata):
    device = tensors[0].device
    batch = tensors[0].shape[0]
    heads, cache_block_size, rope = metadata[9:]
    head_tile = 4 if heads >= 32 and heads % 4 == 0 else 1
    total = batch * (heads // head_tile + 1)
    limit = 2**31 - 1
    launch = _grouped_decode_kernel if head_tile > 1 else _decode_kernel
    for base in range(0, total, limit):
        programs = min(total - base, limit)
        scalars = (*metadata, head_tile, base)
        kernel, _ = launch[(programs,)](*pointers, *scalars)
        if (
            _tensor_guards is not None
            and total <= limit
            and _can_reuse(launch)
            and all(type(t) is torch.Tensor for t in tensors)
        ):
            try:
                check = _tensor_guards(
                    *tensors, dynamic_dims_sizes=None, dynamic_dims_strides=None
                ).check
            except (TypeError, RuntimeError):
                return
            if check(*tensors):
                _state.plan = _Plan(
                    check,
                    cache_block_size,
                    rope,
                    device.index,
                    launch,
                    kernel[(programs, 1, 1)],
                    scalars,
                    _alignment(tensors),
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
    """Write the decode query and pack one 656-byte cache row per valid slot.

    The model uses BF16. The low-level FP16 variant stores its PE tail in FP16.
    Nonnegative slots must be unique and in range, positions must index the
    RoPE table, and outputs must have disjoint storage from all other tensors.
    """
    logger.debug("GEMS_MTHREADS FUSED_KIMI_K3_MLA_DECODE_Q_CONCAT_DS_MLA_INSERT")
    if (position_ids is None) != (cos_sin_cache is None):
        raise ValueError("position_ids and cos_sin_cache must be provided together")
    rope = position_ids is not None
    tensors = (ql_nope, q_pe, kv_c_normed, k_pe, mqa_q, k_cache, slot_mapping)
    if rope:
        tensors = (*tensors, position_ids, cos_sin_cache)
    plan = getattr(_state, "plan", None)
    if (
        plan is not None
        and type(cache_block_size) is int
        and cache_block_size == plan.page_size
        and rope == plan.rope
        and plan.check(*tensors)
        and _alignment(tensors) == plan.alignment
        and torch_device_fn.current_device() == plan.device
        and _can_reuse(plan.kernel)
    ):
        pointers = tensors if rope else (*tensors, slot_mapping, k_pe)
        plan.run(*pointers, *plan.scalars)
        return
    _decode_checked(tensors, cache_block_size, rope, _launch)


__all__ = ["fused_kimi_k3_mla_decode_q_concat_ds_mla_insert"]
