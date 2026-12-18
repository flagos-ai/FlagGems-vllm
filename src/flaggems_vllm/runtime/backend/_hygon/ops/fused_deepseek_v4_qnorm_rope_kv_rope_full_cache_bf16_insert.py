# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors

import logging
import os
import sys
from functools import partial
from types import BuiltinFunctionType
from typing import Callable, NamedTuple

import torch
import triton

from flaggems_vllm.ops.fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_bf16_insert import (
    _check_args,
    _full_cache_kernel,
    _large_qnorm_full_cache_kernel,
)

try:
    from triton import knobs
except ImportError:
    knobs = None

logger = logging.getLogger(__name__)
_generic = _full_cache_kernel.jit_function
_generic_flat = _large_qnorm_full_cache_kernel.jit_function
_flat = _generic_flat
_runtime = getattr(knobs, "runtime", None)
_compilation = getattr(knobs, "compilation", None)
_hcu = getattr(knobs, "hcu", None)
_hook_chain = getattr(knobs, "HookChain", None)
_tensor_guard = getattr(
    getattr(getattr(torch._C, "_dynamo", None), "guards", None), "TensorGuards", None
)
_current_device = getattr(torch._C, "_cuda_getDevice", None)
_current_stream = getattr(torch._C, "_cuda_getCurrentRawStream", None)
_kernel = _generic
if triton.__version__.split(".")[:2] == ["3", "6"] and _hcu is not None:
    try:
        # Small decode tiles take the same time without pointer specialization.
        # A single binary then handles every alignment and backing storage size.
        _pointers = _generic.arg_names[:6]
        _kernel = triton.jit(
            _generic.fn,
            do_not_specialize=_pointers,
            do_not_specialize_on_alignment=_pointers,
        )
        # The vectorized query path benefits from aligned Q and RoPE loads.
        # Leave KV, cache and index pointers unspecialized across allocations.
        _dynamic = _generic_flat.arg_names[1:5]
        _flat = triton.jit(
            _generic_flat.fn,
            do_not_specialize=_dynamic,
            do_not_specialize_on_alignment=_dynamic,
        )
    except (AttributeError, TypeError):
        _kernel = _generic


class _Launch(NamedTuple):
    options: tuple
    matches: Callable
    compact: bool
    device: int
    scalars: tuple
    compiled: object
    launch: Callable
    metadata: tuple


_last = None


def _idle(hook):
    return hook is None or (type(hook) is _hook_chain and not hook.calls)


def _can_reuse():
    prism = sys.modules.get("flagtree._flagprism")
    return (
        _kernel is not _generic
        and _tensor_guard is not None
        and _current_device is not None
        and _current_stream is not None
        and not _runtime.debug
        and not _runtime.interpret
        and not _compilation.instrumentation_mode
        and not _runtime.jit_cache_hook
        and not _runtime.jit_post_compile_hook
        and not _runtime.add_stages_inspection_hook
        and _idle(_runtime.launch_enter_hook)
        and _idle(_runtime.launch_exit_hook)
        and _hcu.use_buffer_ops
        and not _generic.debug
        and not _generic.pre_run_hooks
        and not _kernel.debug
        and not _kernel.pre_run_hooks
        and not _generic_flat.debug
        and not _generic_flat.pre_run_hooks
        and not _flat.debug
        and not _flat.pre_run_hooks
        and (prism is None or not getattr(prism, "_components", True))
        and not os.environ.get("FLAGTREE_LITE_DIST")
    )


def _compact(t):
    # HCU's D/S specialization describes the address and the whole storage.
    return (
        type(t) is torch.Tensor
        and not hasattr(t, "ptr_range")
        and t.data_ptr() % 16 == 0
        and t.untyped_storage().nbytes() < 2**31
    )


def _known_pointers(compiled, compact):
    attrs = getattr(getattr(compiled, "src", None), "attrs", None)
    allowed = (("tt.divisibility", 16), ("tt.pointer_range", 32))
    if not isinstance(attrs, dict):
        return False
    for index, values in attrs.items():
        if not isinstance(index, tuple) or len(index) != 1:
            return False
        if index[0] >= 6 or not values:
            continue
        if not compact or index[0] not in (0, 5):
            return False
        if any(tuple(attr) not in allowed for attr in values):
            return False
    return True


def _bind(compiled, grid, tensors, options, compact, scalars):
    # Only the plain HCU ABI has a fixed prefix and two null scratch buffers.
    # Keep the compiled module alive. No argument tensor or stream is captured.
    driver = sys.modules.get("triton.backends.hcu.driver")
    launcher = compiled.run
    meta = compiled.metadata
    if (
        getattr(driver, "_BASE_ARGS_FORMAT", None) != "piiiKKOOOOOO"
        or type(launcher) is not driver.HIPLauncher
        or type(launcher.launch) is not BuiltinFunctionType
        or launcher.launch.__module__ != "__triton_launcher"
        or launcher.global_scratch_size
        or launcher.profile_scratch_size
        or launcher.num_ctas != 1
        or launcher.launch_cooperative_grid
        or getattr(meta, "debug_enabled", False)
        or getattr(meta, "debug_launch_hidden_arg", False)
        or getattr(meta, "tensordesc_meta", None)
        or getattr(meta, "instrumentation_mode", "")
        or compiled.src.signature.get("eps") != "fp32"
        or not _known_pointers(compiled, compact)
        or any(type(t) is not torch.Tensor for t in tensors)
    ):
        return None
    check = _tensor_guard(
        *tensors, dynamic_dims_sizes=None, dynamic_dims_strides=None
    ).check
    if not check(*tensors):
        return None
    return _Launch(
        options,
        check,
        compact,
        tensors[0].get_device(),
        scalars[1:],
        compiled,
        partial(launcher.launch, False, *grid),
        (compiled.function, None, None, compiled.packed_metadata, None, None, None),
    )


def fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_bf16_insert(
    q: torch.Tensor,
    kv: torch.Tensor,
    k_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    position_ids: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    eps: float,
    cache_block_size: int,
    apply_q_norm: bool = True,
) -> None:
    """Launch BF16 full-cache updates on the caller's current HCU stream."""
    logger.debug(
        "GEMS_HYGON FUSED_DEEPSEEK_V4_QNORM_ROPE_KV_ROPE_FULL_CACHE_BF16_INSERT"
    )
    global _last
    tensors = (q, kv, k_cache, slot_mapping, position_ids, cos_sin_cache)
    eps = float(eps)
    options = (cache_block_size, bool(apply_q_norm))
    try:
        reuse = type(cache_block_size) is int and _can_reuse()
    except AttributeError:
        reuse = False
    plan = _last
    if (
        reuse
        and plan is not None
        and options == plan.options
        and plan.matches(*tensors)
        and _current_device() == plan.device
        and (not plan.compact or (_compact(q) and _compact(cos_sin_cache)))
    ):
        # Pass live tensors through HIPLauncher's pointer checks on every hit.
        plan.launch(
            _current_stream(plan.device), *plan.metadata, *tensors, eps, *plan.scalars
        )
        return

    _check_args(*tensors, cache_block_size)
    n, h, _ = q.shape
    rows = n * h
    inserts = slot_mapping.numel()
    compact = options[1] and rows >= 4096 and _compact(q) and _compact(cos_sin_cache)
    if compact:
        kernel = _flat if reuse else _generic_flat
        qt, count, mode, warps = triton.cdiv(rows, 8), rows, rows >= 2**31 - 8, 8
    else:
        kernel = (
            _generic
            if getattr(_generic, "pre_run_hooks", ())
            or getattr(_generic, "debug", None)
            else _kernel
        )
        qt = n * triton.cdiv(h, 8)
        count, mode, warps = qt, options[1], 4
    grid = (qt + triton.cdiv(inserts, 8), 1, 1)
    if not grid[0]:
        return
    scalars = (
        eps,
        count,
        inserts,
        *k_cache.stride()[:2],
        h,
        cache_block_size,
        mode,
    )
    with torch.cuda.device(q.device):
        if not reuse:
            kernel[grid](*tensors, *scalars, num_warps=warps)
            return
        # A miss launches exactly once on real tensors before publishing the runner.
        with _full_cache_kernel.lock:
            compiled = kernel[grid](*tensors, *scalars, num_warps=warps)
        try:
            _last = _bind(compiled, grid, tensors, options, compact, scalars)
        except (AttributeError, RuntimeError, TypeError, ValueError):
            # The validated launch already updated Q. Never retry it.
            _last = None
