# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors

import logging
from copy import copy
from functools import partial
from typing import NamedTuple, Optional

import torch
import triton

from flaggems_vllm.ops.fused_kimi_k3_mla_key_concat_kv_cache_insert import (
    _prefill_kernel,
)
from flaggems_vllm.ops.fused_kimi_k3_mla_key_concat_kv_cache_insert import (
    fused_kimi_k3_mla_key_concat_kv_cache_insert as _checked_prefill,
)

logger = logging.getLogger(__name__)


class _Launch(NamedTuple):
    check: object
    device: int
    kernel: object
    run: object
    stream: int
    constants: tuple


_plans = {}
_guards = None
if torch.__version__.split(".")[:2] == ["2", "13"] and triton.__version__.split(".")[
    :2
] == ["3", "6"]:
    try:
        from flagtree import _flagprism
        from triton import knobs
        from triton.backends.hcu.driver import HIPLauncher
        from triton.knobs import HookChain
        from triton.runtime.jit import MockTensor

        class _UnboundedPointer(MockTensor):
            @staticmethod
            def data_ptr():
                # Compile without the optional 16-byte alignment specialization.
                return 1

            @staticmethod
            def ptr_range():
                # Generate full-width pointer arithmetic for every backing allocation.
                return 2**31

        _runtime = knobs.runtime
        _compilation = knobs.compilation
        _device = torch._C._cuda_getDevice
        _stream = torch._C._cuda_getCurrentRawStream
        if (
            hasattr(_runtime, "launch_enter_hook")
            and hasattr(_runtime, "launch_exit_hook")
            and hasattr(_flagprism, "_components")
            and callable(_device)
            and callable(_stream)
        ):
            _guards = torch._C._dynamo.guards.TensorGuards
    except (ImportError, AttributeError):
        pass


def _hooks_active():
    enter = _runtime.launch_enter_hook
    exit_hook = _runtime.launch_exit_hook
    return (
        (enter is not None and (type(enter) is not HookChain or enter.calls))
        or (
            exit_hook is not None
            and (type(exit_hook) is not HookChain or exit_hook.calls)
        )
        or getattr(_runtime, "add_stages_inspection_hook", True)
        or _runtime.debug
        or _compilation.instrumentation_mode
        or _prefill_kernel.debug
        or _prefill_kernel.pre_run_hooks
        or _flagprism._components
    )


def _remember(tensors, page, rope):
    q, kn, pe, _, _, cache, slots = tensors[:7]
    t, h, _ = q.shape
    if not t or not h or not cache.size(0) or q.device.index != _device():
        return
    guard = _guards(*tensors, dynamic_dims_sizes=None, dynamic_dims_strides=None).check
    if not guard(*tensors):
        return
    tile = (8 if rope else 16) if t * h >= 4096 else 4
    grid = (min(t * triton.cdiv(h, tile), 2**31 - 1), 1, 1)
    constants = (
        t,
        h,
        q.stride(0),
        q.stride(1),
        kn.stride(0),
        kn.stride(1),
        pe.stride(0),
        cache.stride(0),
        cache.stride(1),
        slots.stride(0),
        tensors[7].stride(0) if rope else 1,
        page,
        rope,
        True,
        2**31 - 1,
        tile,
    )
    pointers = tensors if rope else (*tensors, slots, pe)
    # Validation has already run the in-place operation. Warmup only compiles
    # or retrieves this specialization, so Q is rotated exactly once.
    kernel = _prefill_kernel.warmup(
        *(_UnboundedPointer(t.dtype) for t in pointers), *constants, grid=grid
    )
    launcher = kernel.run
    if type(launcher) is not HIPLauncher:
        return
    stream = _stream(q.device.index)
    launch = partial(
        launcher,
        *grid,
        stream,
        kernel.function,
        kernel.packed_metadata,
        None,
        None,
        None,
    )
    if (
        not launcher.global_scratch_size
        and not launcher.profile_scratch_size
        and not launcher.launch_cooperative_grid
        and not kernel.metadata.debug
        and not kernel.metadata.instrumentation_mode
        and not getattr(kernel.metadata, "debug_enabled", False)
        and not getattr(kernel.metadata, "debug_launch_hidden_arg", False)
        and callable(getattr(launcher, "launch", None))
    ):
        # Ask this driver's own adapter for its low-level call prefix. A
        # recorder has no kernel handle and cannot issue a real launch.
        recorder = copy(launcher)
        recorder.launch = lambda *args: args
        marker = object()
        payload = object()
        packet = recorder(
            *grid, stream, marker, kernel.packed_metadata, None, None, None, payload
        )
        if (
            isinstance(packet, tuple)
            and packet[-1] is payload
            and sum(x is marker for x in packet) == 1
        ):
            prefix = tuple(kernel.function if x is marker else x for x in packet[:-1])
            launch = partial(launcher.launch, *prefix)
    plan = _Launch(
        guard,
        q.device.index,
        kernel,
        launch,
        stream,
        constants,
    )
    if len(_plans) >= 64:
        _plans.clear()
    _plans[q.numel(), page, rope] = plan
    _plans[page, rope] = plan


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
    """Write the full keys and paged cache, rotating Q tails when requested."""
    logger.debug("GEMS_HYGON FUSED_KIMI_K3_MLA_KEY_CONCAT_KV_CACHE_INSERT")
    rope = position_ids is not None
    tensors = (q, k_nope, k_pe, kv_c_normed, k_out, k_cache, slot_mapping)
    if rope:
        tensors += (position_ids, cos_sin_cache)
    eligible = (
        _guards is not None
        and type(cache_block_size) is int
        and rope == (cos_sin_cache is not None)
        and type(q) is torch.Tensor
        and not _hooks_active()
    )
    if eligible:
        plan = _plans.get((cache_block_size, rope))
        if plan is not None and not plan.check(*tensors):
            plan = _plans.get((q.numel(), cache_block_size, rope))
            if plan is not None and not plan.check(*tensors):
                plan = None
        if (
            plan is not None
            and _device() == plan.device
            and _stream(plan.device) == plan.stream
        ):
            plan.run(
                q.data_ptr(),
                k_nope.data_ptr(),
                k_pe.data_ptr(),
                kv_c_normed.data_ptr(),
                k_out.data_ptr(),
                k_cache.data_ptr(),
                slot_mapping.data_ptr(),
                (position_ids if rope else slot_mapping).data_ptr(),
                (cos_sin_cache if rope else k_pe).data_ptr(),
                *plan.constants,
            )
            return
    _checked_prefill(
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
    if eligible and all(type(t) is torch.Tensor for t in tensors):
        try:
            _remember(tensors, cache_block_size, rope)
        except Exception:
            # A missing optional launcher ABI must never replay in-place writes.
            return
