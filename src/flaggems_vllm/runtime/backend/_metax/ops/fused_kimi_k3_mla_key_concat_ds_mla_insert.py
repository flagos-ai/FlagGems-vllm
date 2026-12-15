# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors

import logging
from functools import partial, reduce
from inspect import Parameter, signature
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
    run: object
    prefix: tuple
    scalars: tuple


def _can_reuse():
    return (
        triton.__version__ == "3.6.0"
        and not getattr(_fixed_kernel.jit_function, "pre_run_hooks", True)
        and not getattr(_fixed_kernel.jit_function, "debug", True)
        and not getattr(getattr(_runtime, "launch_enter_hook", None), "calls", True)
        and not getattr(getattr(_runtime, "launch_exit_hook", None), "calls", True)
        and not getattr(_runtime, "debug", True)
        and not getattr(_runtime, "add_stages_inspection_hook", True)
        and not getattr(_compilation, "instrumentation_mode", True)
        and not getattr(_flagprism, "_components", True)
        and not getattr(_distributed, "is_lite_mode", True)
    )


def _select_config(q, head_tile):
    tokens, heads, _ = q.shape
    if tokens * (heads // head_tile + 1) < 1024:
        return head_tile, {}
    # For a full grid, two wavefronts cover the cache row and improve
    # head-copy throughput. Wide, divisible rows reuse the tail across 16 heads.
    return (16 if heads >= 16 and heads % 16 == 0 else head_tile), {"num_warps": 2}


def _remember(compiled, programs, tensors, scalars, page, rope):
    # The kernel has already updated the caller's tensors. Recording a launch
    # is optional and must neither fail the call nor replay those writes.
    try:
        if not _can_reuse() or _get_stream(tensors[0].get_device()) != 0:
            return
        if any(type(t) is not torch.Tensor for t in tensors):
            return
        from triton.backends.metax.driver import MacaLauncher

        launcher = compiled.run
        if type(launcher) is not MacaLauncher:
            return
        # FlagTree 3.6 forwards metadata, hooks and kernel arguments after the
        # device function. The MACA launcher itself handles any scratch buffers.
        params = signature(launcher).parameters
        expected = ("gridX", "gridY", "gridZ", "stream", "function", "args")
        if (
            tuple(params) != expected
            or params["args"].kind is not Parameter.VAR_POSITIONAL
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
        # With hooks inactive, the normal runner requests no launch metadata.
        prefix = (compiled.function, compiled.packed_metadata, None, None, None)
        launch = partial(launcher, programs, 1, 1)
        if not guard.check(*tensors):
            return
        _state.plan = _Launch(
            page,
            rope,
            tensors[0].get_device(),
            guard.check,
            compiled,
            launch,
            prefix,
            scalars,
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
    tensors = (q, k_nope, k_pe, kv_c_normed, k_out, k_cache, slot_mapping)
    if rope:
        tensors += (position_ids, cos_sin_cache)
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
    ):
        pointers = tuple(map(torch.Tensor.data_ptr, tensors))
        if not reduce(or_, pointers) % 16:
            # TensorGuards checked the device of every tensor. Pass current
            # addresses so the MACA launcher need not query each pointer again.
            if not rope:
                pointers += (pointers[6], pointers[2])
            plan.run(0, *plan.prefix, *pointers, *plan.scalars)
            return
    _prefill(
        tensors, cache_block_size, rope, _remember if _guard else None, _select_config
    )
