# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors

import logging
import sys
from functools import partial, reduce
from operator import or_
from types import BuiltinFunctionType
from typing import Callable, NamedTuple

import torch
import triton

from flaggems_vllm.ops.fused_kimi_k3_mla_decode_q_concat_kv_cache_insert import (
    _decode_checked,
    _decode_four_heads_kernel,
    _decode_kernel,
    _launch,
)

logger = logging.getLogger(__name__)
_guards = getattr(getattr(torch._C, "_dynamo", None), "guards", None)
_TensorGuards = getattr(_guards, "TensorGuards", None)
_current_device = getattr(torch._C, "_cuda_getDevice", None)
_current_stream = getattr(torch._C, "_cuda_getCurrentRawStream", None)
_prism_components = getattr(sys.modules.get("flagtree._flagprism"), "_components", None)
_cache_launch = (
    triton.__version__.split(".")[:2] == ["3", "6"]
    and _TensorGuards is not None
    and _current_device is not None
    and all(
        not kernel._has_flagtune_tuner
        and not getattr(kernel.fn, "shared_config_pre_hook", None)
        and all(config.pre_hook is None for config in kernel.fn.configs)
        for kernel in (_decode_kernel, _decode_four_heads_kernel)
    )
)


if _cache_launch:
    from triton import knobs


class _Plan(NamedTuple):
    check: Callable[..., bool]
    device: int
    run: Callable[..., None]
    scalars: tuple
    direct: Callable[..., None] | None
    metadata: tuple


_plans = {}


def _aligned_addresses(tensors):
    # A view can change its storage offset while retaining sizes and strides.
    addresses = tuple(map(torch.Tensor.data_ptr, tensors))
    return (
        addresses if reduce(or_, addresses) % _decode_kernel.divisibility == 0 else None
    )


def _has_launch_hooks():
    enter = knobs.runtime.launch_enter_hook
    exit_hook = knobs.runtime.launch_exit_hook
    return not (
        (enter is None or (type(enter) is knobs.HookChain and not enter.calls))
        and (
            exit_hook is None
            or (type(exit_hook) is knobs.HookChain and not exit_hook.calls)
        )
    )


def _direct_launcher(compiled, grid):
    # The generated PPU extension parses thirteen fixed arguments before the
    # kernel signature. Descriptor wrappers and scratch allocators use a
    # different call path and must retain the public launcher's behavior.
    driver = sys.modules.get("triton.backends.ppu.driver")
    launcher = compiled.run
    extension = getattr(launcher, "launch", None)
    metadata = compiled.metadata
    if (
        _current_stream is None
        or type(_prism_components) is not dict
        or getattr(driver, "_BASE_ARGS_FORMAT", None) != "iiiKKppOOOOOO"
        or type(launcher) is not getattr(driver, "HggcLauncher", None)
        or type(extension) is not BuiltinFunctionType
        or extension.__module__ != "__triton_launcher"
        or getattr(metadata, "backend_name", None) != "ppu"
        or compiled.packed_metadata != (metadata.num_warps, 1, metadata.shared)
        or getattr(metadata, "debug", True)
        or getattr(metadata, "instrumentation_mode", None) != ""
        or getattr(launcher, "num_ctas", 0) != 1
        or getattr(launcher, "global_scratch_size", None) != 0
        or getattr(launcher, "profile_scratch_size", None) != 0
        or getattr(launcher, "launch_cooperative_grid", True)
        or getattr(launcher, "launch_pdl", True)
        or any(
            str(sig).startswith("tensordesc") for sig in compiled.src.signature.values()
        )
    ):
        return None, ()
    # Function, cooperative/PDL, scratch buffers, packed kernel metadata,
    # and the launch metadata/enter/exit hook slots of HggcLauncher.
    fixed = (
        compiled.function,
        False,
        False,
        None,
        None,
        compiled.packed_metadata,
        None,
        None,
        None,
    )
    return partial(extension, *grid), fixed


def _launch_checked(grid, pointers, scalars):
    heads, page_size, rope, split = scalars[9:13]
    batch = pointers[0].shape[0]
    kernel = _decode_kernel
    if heads >= 32 and heads % 4 == 0 and heads // 4 < 65535:
        # Four heads use the same position and table row, with one cache CTA.
        kernel = _decode_four_heads_kernel
        grid = (batch, heads // 4 + 1, 1)
        scalars = scalars[:12]
    elif split and 1 < heads < 65535:
        # Keep the complete 576-element query row in one program.
        grid = (batch, heads + 1, 1)
        scalars = (*scalars[:12], False, 0, False)
    compiled, _ = kernel[grid](*pointers, *scalars)
    tensors = pointers if rope else pointers[:7]
    if (
        any(type(t) is not torch.Tensor for t in tensors)
        or _aligned_addresses(tensors) is None
    ):
        return
    try:
        check = _TensorGuards(
            *tensors, dynamic_dims_sizes=None, dynamic_dims_strides=None
        ).check
    except TypeError:
        return
    if not check(*tensors):
        return
    if len(_plans) >= 128:
        _plans.clear()
    first = tensors[0]
    key = (first.numel(), page_size, rope)
    direct, metadata = _direct_launcher(compiled, grid)
    _plans[key] = _Plan(
        check, first.device.index, compiled[grid], scalars, direct, metadata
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
    """Write decode queries and paged cache rows on THead."""
    logger.debug("GEMS_THEAD FUSED_KIMI_K3_MLA_DECODE_Q_CONCAT_KV_CACHE_INSERT")
    if _plans and type(ql_nope) is torch.Tensor and type(cache_block_size) is int:
        rope = position_ids is not None
        if rope == (cos_sin_cache is not None):
            plan = _plans.get((ql_nope.numel(), cache_block_size, rope))
            tensors = (ql_nope, q_pe, kv_c_normed, k_pe, mqa_q, k_cache, slot_mapping)
            if rope:
                tensors = (*tensors, position_ids, cos_sin_cache)
            if (
                plan is not None
                and _current_device() == plan.device
                and plan.check(*tensors)
                and (addresses := _aligned_addresses(tensors)) is not None
            ):
                if (
                    plan.direct is not None
                    and not knobs.runtime.debug
                    and not knobs.compilation.instrumentation_mode
                    and not _prism_components
                    and sys.gettrace() is None
                    and sys.getprofile() is None
                    and not _has_launch_hooks()
                ):
                    if not rope:
                        addresses = (*addresses, addresses[6], addresses[3])
                    plan.direct(
                        _current_stream(plan.device),
                        *plan.metadata,
                        *addresses,
                        *plan.scalars,
                    )
                else:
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
        _launch_checked if _cache_launch else _launch,
    )


__all__ = ["fused_kimi_k3_mla_decode_q_concat_kv_cache_insert"]
