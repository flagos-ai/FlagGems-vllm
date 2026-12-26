# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors

import logging
from functools import partial
from threading import local
from typing import Callable, NamedTuple

import torch
import triton
import triton.language as tl

from flaggems_vllm.ops.fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_bf16_insert import (
    _check_args,
    _full_cache_kernel,
    _large_qnorm_full_cache_kernel,
)
from flaggems_vllm.utils import libentry

logger = logging.getLogger(__name__)
_state = local()
_tensor_guard = getattr(
    getattr(getattr(torch._C, "_dynamo", None), "guards", None), "TensorGuards", None
)
_get_device = getattr(torch._C, "_cuda_getDevice", torch.cuda.current_device)
_get_stream = getattr(torch._C, "_cuda_getCurrentRawStream", None)
_knobs = getattr(triton, "knobs", None)
_runtime = getattr(_knobs, "runtime", None)
_compilation = getattr(_knobs, "compilation", None)
_hook_chain = getattr(_knobs, "HookChain", None)
# Older FlagTree builds can run the fused JIT without these launch interfaces.
_cache_supported = (
    _tensor_guard is not None
    and _get_stream is not None
    and _hook_chain is not None
    and hasattr(_compilation, "instrumentation_mode")
    and all(
        hasattr(_runtime, name)
        for name in (
            "debug",
            "add_stages_inspection_hook",
            "launch_enter_hook",
            "launch_exit_hook",
        )
    )
)
try:
    from flagtree import _flagprism
except ImportError:
    _flagprism = None


class _Launch(NamedTuple):
    options: tuple
    matches: Callable
    device: int
    launch: Callable
    compiled: object
    scalars: tuple
    entry: object


def _hook_active(hook):
    return hook is not None and (type(hook) is not _hook_chain or bool(hook.calls))


def _can_reuse(entry):
    jit = entry.jit_function
    return (
        _cache_supported
        and not getattr(jit, "pre_run_hooks", True)
        and not getattr(jit, "debug", True)
        and not _runtime.debug
        and not _compilation.instrumentation_mode
        and not _runtime.add_stages_inspection_hook
        and not _hook_active(_runtime.launch_enter_hook)
        and not _hook_active(_runtime.launch_exit_hook)
        and (_flagprism is None or not getattr(_flagprism, "_components", True))
    )


@triton.jit
def _rotate_group(src, dst, freq, valid, scale, GROUP: tl.constexpr):
    tail = 448 + tl.arange(0, 64)[None, :]
    x = tl.load(src + tail, valid, other=0).to(tl.float32) * scale
    even, odd = tl.split(tl.reshape(x, (GROUP, 32, 2)))
    cos = tl.load(freq)
    sin = tl.load(freq + 32)
    # Two separately rounded products can change the last BF16 bit.
    re = tl.fma(even, cos, -(odd * sin))
    im = tl.fma(even, sin, odd * cos)
    tl.store(dst + tail, tl.reshape(tl.join(re, im), (GROUP, 64)), valid)


@libentry()
@triton.jit
def _grouped_full_cache_kernel(
    q,
    kv,
    cache,
    slots,
    positions,
    table,
    eps,
    query_tiles,
    cache_rows,
    max_pos,
    PAGE_STRIDE: tl.constexpr,
    GROUP: tl.constexpr,
):
    # Each query group shares one rotary table row. The KV programs handle
    # exactly GROUP inserts each, including negative slots on graph replay.
    tile = tl.program_id(0)
    col = tl.arange(0, 512)[None, :]
    pair = tl.arange(0, 32)[None, :]
    if tile < query_tiles:
        token = tile // (16 // GROUP)
        pos = tl.load(positions + token)
        if (pos < 0) | (pos >= max_pos):
            return
        row = q + ((tile * GROUP + tl.arange(0, GROUP)) * 512)[:, None]
        x = tl.load(row + col).to(tl.float32)
        scale = tl.rsqrt(tl.sum(x * x, 1) * (1.0 / 512) + eps)[:, None]
        tl.store(row + col, x * scale, col < 448)
        _rotate_group(row, row, table + pos * 64 + pair, True, scale, GROUP)
        return

    tokens = (tile - query_tiles) * GROUP + tl.arange(0, GROUP)
    slot = tl.load(slots + tokens)
    pos = tl.load(positions + tokens)
    active = (slot >= 0) & (slot < cache_rows) & (pos >= 0) & (pos < max_pos)
    safe_slot = tl.where(active, slot, 0).to(tl.int64)
    safe_pos = tl.where(active, pos, 0).to(tl.int64)
    # A live 8658-page cache exceeds 2**31 BF16 elements including page gaps.
    page = safe_slot // 64
    offset = page * PAGE_STRIDE + (safe_slot % 64) * 512
    src = kv + (tokens * 512)[:, None]
    dst = cache + offset[:, None]
    mask = active[:, None] & (col < 448)
    tl.store(dst + col, tl.load(src + col, mask, other=0), mask)
    freq = table + (safe_pos * 64)[:, None] + pair
    _rotate_group(src, dst, freq, active[:, None], 1.0, GROUP)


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
    """Update Q and paged BF16 cache on the calling thread's current MACA stream."""
    logger.debug(
        "GEMS_METAX FUSED_DEEPSEEK_V4_QNORM_ROPE_KV_ROPE_FULL_CACHE_BF16_INSERT"
    )
    tensors = (q, kv, k_cache, slot_mapping, position_ids, cos_sin_cache)
    options = (float(eps), cache_block_size, bool(apply_q_norm))
    plan = getattr(_state, "plan", None)
    if (
        plan is not None
        and _can_reuse(plan.entry)
        and type(cache_block_size) is int
        and options == plan.options
        and plan.matches(*tensors)
        and _get_device() == plan.device
    ):
        # TensorGuards checks metadata, including strides, but not addresses.
        # Validate the sole MACA pointer specialization on each fresh tensor.
        q_ptr, kv_ptr, cache_ptr = q.data_ptr(), kv.data_ptr(), k_cache.data_ptr()
        slots_ptr, pos_ptr, table_ptr = (
            slot_mapping.data_ptr(),
            position_ids.data_ptr(),
            cos_sin_cache.data_ptr(),
        )
        if (q_ptr | kv_ptr | cache_ptr | slots_ptr | pos_ptr | table_ptr) & 15 == 0:
            # MACA accepts validated device addresses and two null scratch slots.
            plan.launch(
                _get_stream(plan.device),
                plan.compiled.function,
                None,
                None,
                plan.compiled.packed_metadata,
                None,
                None,
                None,
                q_ptr,
                kv_ptr,
                cache_ptr,
                slots_ptr,
                pos_ptr,
                table_ptr,
                *plan.scalars,
            )
            return

    _check_args(*tensors, cache_block_size)
    n, h, _ = q.shape
    inserts = slot_mapping.numel()
    rows = n * h
    if (
        n == 1024
        and inserts == n
        and h == 16
        and options == (1e-6, 64, True)
        and k_cache.shape[0] > 0
        and k_cache.stride() in ((32768, 512, 1), (267136, 512, 1))
        and cos_sin_cache.shape[0] > 0
        and triton.__version__ == "3.6.0"
        and torch.cuda.get_device_name(q.device) == "MetaX C550"
    ):
        # Four rows per program share a rotary row for full prefill tiles.
        entry = _grouped_full_cache_kernel
        group, warps = 4, 2
        query_tiles = rows // group
        grid = (query_tiles + n // group, 1, 1)
        scalars = (
            options[0],
            query_tiles,
            k_cache.shape[0] * 64,
            cos_sin_cache.shape[0],
            k_cache.stride(0),
            group,
        )
    else:
        if options[2] and rows >= 4096:
            # Flat groups avoid padded head tiles and reuse the loaded rotary tail.
            entry = _large_qnorm_full_cache_kernel
            query_tiles = triton.cdiv(rows, 8)
            count, mode, warps = rows, rows >= 2**31 - 8, 8
        else:
            entry = _full_cache_kernel
            query_tiles = n * triton.cdiv(h, 8)
            count, mode, warps = query_tiles, options[2], 4
        grid = (query_tiles + triton.cdiv(inserts, 8), 1, 1)
        if not grid[0]:
            return
        scalars = (
            options[0],
            count,
            inserts,
            *k_cache.stride()[:2],
            h,
            cache_block_size,
            mode,
        )
    with torch.cuda.device(q.device):
        with entry.lock:
            compiled = entry.jit_function[grid](*tensors, *scalars, num_warps=warps)
        if not _can_reuse(entry) or not all(type(t) is torch.Tensor for t in tensors):
            return
        # The plain MACA 3.6 launcher needs no scratch buffers, hidden debug
        # argument or launch metadata. Keep every other ABI on its JIT path.
        launcher = compiled.run
        if not (
            type(launcher).__module__ == "triton.backends.metax.driver"
            and type(launcher).__name__ == "MacaLauncher"
            and triton.__version__ == "3.6.0"
            and getattr(launcher, "_debug_enabled", None) is False
            and getattr(launcher, "num_ctas", None) == 1
            and getattr(launcher, "global_scratch_size", None) == 0
            and getattr(launcher, "profile_scratch_size", None) == 0
        ):
            return
        # Accept only MACA's 16-byte pointer specialization. Other codegen
        # assumptions must be checked by the JIT on the next invocation.
        pointer_attrs = getattr(getattr(compiled, "src", None), "attrs", None)
        if not isinstance(pointer_attrs, dict):
            return
        if any(
            not isinstance(index, tuple)
            or len(index) != 1
            or index[0] < 6
            and any(tuple(attr) != ("tt.divisibility", 16) for attr in attrs)
            for index, attrs in pointer_attrs.items()
        ) or not all(t.data_ptr() % 16 == 0 for t in tensors):
            return
        try:
            guard = _tensor_guard(
                *tensors,
                dynamic_dims_sizes=[list(t.shape) for t in tensors],
                dynamic_dims_strides=[list(t.stride()) for t in tensors],
            )
        except (TypeError, RuntimeError):
            return
        _state.plan = _Launch(
            options,
            guard.check,
            q.get_device(),
            partial(launcher.launch, *grid),
            compiled,
            scalars,
            entry,
        )
