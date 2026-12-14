# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors

import logging
import sys
from functools import partial
from threading import RLock, local
from typing import Callable, NamedTuple

import torch
import triton

from flaggems_vllm.ops.fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_bf16_insert import (
    _check_args,
    _full_cache_kernel,
)

logger = logging.getLogger(__name__)
_state = local()
_compile_lock = RLock()
_guards = getattr(
    getattr(getattr(torch._C, "_dynamo", None), "guards", None), "TensorGuards", None
)
_current_stream = getattr(torch._C, "_cuda_getCurrentRawStream", None)
_current_device = getattr(torch._C, "_cuda_getDevice", torch.cuda.current_device)
_knobs = getattr(triton, "knobs", None)
_runtime = getattr(_knobs, "runtime", None)
_compilation = getattr(_knobs, "compilation", None)
_hook_chain = getattr(_knobs, "HookChain", None)


# These launcher and hook interfaces are specific to the tested FlagTree ABI.
_fast_launch = (
    triton.__version__ == "3.6.0"
    and _guards is not None
    and _current_stream is not None
    and _hook_chain is not None
    and hasattr(_compilation, "instrumentation_mode")
    and all(
        hasattr(_runtime, name)
        for name in (
            "debug",
            "jit_cache_hook",
            "jit_post_compile_hook",
            "add_stages_inspection_hook",
            "launch_enter_hook",
            "launch_exit_hook",
        )
    )
)


class _Launch(NamedTuple):
    options: tuple
    device: int
    matches: Callable
    scalars: tuple
    prefix: tuple
    run: Callable
    compiled: object


def _plain_launch():
    # Hooks receive the original tensors and normal JIT launch metadata.
    jit = _full_cache_kernel.jit_function
    prism = sys.modules.get("flagtree._flagprism")
    return (
        _fast_launch
        and (prism is None or not getattr(prism, "_components", True))
        and not getattr(jit, "pre_run_hooks", True)
        and not getattr(jit, "debug", True)
        and not _runtime.debug
        and not _compilation.instrumentation_mode
        and not _runtime.add_stages_inspection_hook
        and not _runtime.jit_cache_hook
        and not _runtime.jit_post_compile_hook
        and type(_runtime.launch_enter_hook) is _hook_chain
        and not _runtime.launch_enter_hook.calls
        and type(_runtime.launch_exit_hook) is _hook_chain
        and not _runtime.launch_exit_hook.calls
    )


def _cacheable(compiled):
    # TensorGuards covers dtype, device, sizes and strides. The sole extra
    # property checked when passing fresh device addresses is 16-byte alignment.
    attrs = getattr(getattr(compiled, "src", None), "attrs", None)
    launcher = getattr(compiled, "run", None)
    return (
        type(launcher).__module__ == "triton.backends.ppu.driver"
        and type(launcher).__name__ == "HggcLauncher"
        and getattr(launcher, "num_ctas", None) == 1
        and getattr(launcher, "global_scratch_size", None) == 0
        and getattr(launcher, "profile_scratch_size", None) == 0
        and getattr(launcher, "launch_cooperative_grid", None) is False
        and getattr(launcher, "launch_pdl", None) is False
        and isinstance(attrs, dict)
        and all(
            isinstance(index, tuple)
            and len(index) == 1
            and (
                index[0] >= 6
                or all(tuple(attr) == ("tt.divisibility", 16) for attr in values)
            )
            for index, values in attrs.items()
        )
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
    """Rotate Q in place and insert valid KV rows on the current PPU stream."""
    logger.debug(
        "GEMS_THEAD FUSED_DEEPSEEK_V4_QNORM_ROPE_KV_ROPE_FULL_CACHE_BF16_INSERT"
    )
    tensors = (q, kv, k_cache, slot_mapping, position_ids, cos_sin_cache)
    options = (float(eps), cache_block_size, bool(apply_q_norm))
    plan = getattr(_state, "plan", None)
    reuse = type(cache_block_size) is int and _plain_launch()
    if (
        reuse
        and plan is not None
        and options == plan.options
        and plan.matches(*tensors)
        and _current_device() == plan.device
    ):
        q_ptr, kv_ptr, cache_ptr = q.data_ptr(), kv.data_ptr(), k_cache.data_ptr()
        slot_ptr, pos_ptr, table_ptr = (
            slot_mapping.data_ptr(),
            position_ids.data_ptr(),
            cos_sin_cache.data_ptr(),
        )
        if (q_ptr | kv_ptr | cache_ptr | slot_ptr | pos_ptr | table_ptr) & 15 == 0:
            plan.run(
                _current_stream(plan.device),
                *plan.prefix,
                q_ptr,
                kv_ptr,
                cache_ptr,
                slot_ptr,
                pos_ptr,
                table_ptr,
                *plan.scalars,
            )
            return

    _check_args(*tensors, cache_block_size)
    n, heads, _ = q.shape
    inserts = slot_mapping.numel()
    query_tiles = n * triton.cdiv(heads, 8)
    grid = (query_tiles + triton.cdiv(inserts, 8), 1, 1)
    if not grid[0]:
        return
    scalars = (
        options[0],
        query_tiles,
        inserts,
        *k_cache.stride()[:2],
        heads,
        cache_block_size,
        options[2],
    )
    with torch.cuda.device(q.device):
        # The miss both compiles and executes this in-place operation exactly once.
        if not reuse:
            _full_cache_kernel.jit_function[grid](*tensors, *scalars)
            return
        with _compile_lock:
            compiled = _full_cache_kernel.jit_function[grid](*tensors, *scalars)
        if not all(type(t) is torch.Tensor for t in tensors):
            return
        if not _cacheable(compiled):
            return
        try:
            guard = _guards(
                *tensors,
                dynamic_dims_sizes=[list(t.shape) for t in tensors],
                dynamic_dims_strides=[list(t.stride()) for t in tensors],
            )
        except (TypeError, RuntimeError):
            return
        # PPU 3.6 takes cooperative/PDL flags and two scratch slots before
        # the packed metadata and instrumentation arguments. Keep the owner
        # alive while the cached launcher holds its device function handle.
        prefix = (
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
        _state.plan = _Launch(
            options,
            q.get_device(),
            guard.check,
            scalars,
            prefix,
            partial(compiled.run.launch, *grid),
            compiled,
        )
