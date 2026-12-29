# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors

import logging
from functools import reduce
from operator import or_
from threading import local
from typing import NamedTuple

import torch

from flaggems_vllm.ops.fused_kimi_k3_mla_decode_q_concat_ds_mla_insert import (
    _decode_checked,
    _decode_kernel,
    _grouped_decode_kernel,
    _launch_decode,
)
from flaggems_vllm.runtime import torch_device_fn

logger = logging.getLogger(__name__)
_state = local()
_tensor_guards = getattr(
    getattr(getattr(torch._C, "_dynamo", None), "guards", None), "TensorGuards", None
)


class _Plan(NamedTuple):
    page: int
    rope: bool
    kernel: object
    guard: object
    device: int
    run: object
    scalars: tuple


def _aligned(tensors):
    return (
        reduce(or_, map(torch.Tensor.data_ptr, tensors)) % _decode_kernel.divisibility
        == 0
    )


def _launch(tensors, pointers, metadata):
    device = tensors[0].device
    batch = tensors[0].shape[0]
    heads, cache_block_size, rope = metadata[9:]
    query_strides = metadata[:4]
    head_tile = 1
    if (
        heads % 4 == 0
        and batch * heads >= 512
        and all(s % 8 == 0 for s in query_strides)
    ):
        head_tile = 8 if heads % 8 == 0 and batch * heads >= 4096 else 4
    total = batch * (heads // head_tile + 1)
    if total >= 2**31:
        return _launch_decode(tensors, pointers, metadata)
    launch = _grouped_decode_kernel if head_tile > 1 else _decode_kernel
    scalars = (*metadata, head_tile, 0)
    kernel, _ = launch[(total,)](*pointers, *scalars)
    if (
        _tensor_guards is not None
        and not launch.jit_function.pre_run_hooks
        and not launch._has_flagtune_tuner
        and not getattr(launch.fn, "shared_config_pre_hook", None)
        and all(cfg.pre_hook is None for cfg in launch.fn.configs)
        and all(type(t) is torch.Tensor for t in tensors)
        and _aligned(tensors)
    ):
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
                cache_block_size,
                rope,
                launch,
                guard,
                device.index,
                kernel[(total, 1, 1)],
                scalars,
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
    logger.debug("GEMS_METAX FUSED_KIMI_K3_MLA_DECODE_Q_CONCAT_DS_MLA_INSERT")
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
        and cache_block_size == plan.page
        and rope == plan.rope
        and all(type(t) is torch.Tensor for t in tensors)
        and not plan.kernel.jit_function.pre_run_hooks
        and plan.guard(*tensors)
        and _aligned(tensors)
        and torch_device_fn.current_device() == plan.device
    ):
        pointers = tensors if rope else (*tensors, slot_mapping, k_pe)
        plan.run(*pointers, *plan.scalars)
        return
    _decode_checked(tensors, cache_block_size, rope, _launch)


__all__ = ["fused_kimi_k3_mla_decode_q_concat_ds_mla_insert"]
