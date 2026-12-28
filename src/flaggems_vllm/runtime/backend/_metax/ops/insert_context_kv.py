# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors

import logging
from threading import local

import torch
import triton
import triton.language as tl

from flaggems_vllm.ops.fused_deepseek_v4_kv_rope_insert import (
    _insert_kv_gpu_tile,
    _validate_inputs,
)
from flaggems_vllm.ops.insert_context_kv import insert_context_kv as _generic
from flaggems_vllm.runtime import torch_device_fn
from flaggems_vllm.runtime.backend._metax.ops.fused_deepseek_v4_kv_rope_insert import (
    _fp8_bytes,
)
from flaggems_vllm.runtime.backend._metax.ops.fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_bf16_insert import (
    _can_reuse,
    _get_device,
    _tensor_guard,
)
from flaggems_vllm.utils import libentry

logger = logging.getLogger(__name__)
_state = local()


@libentry()
@triton.jit
def _insert_context_kv_kernel(
    kv,
    cache,
    slots,
    positions,
    table,
    scale,
    count,
    page_stride,
    token_stride,
    BLOCK_SIZE: tl.constexpr,
    KIND: tl.constexpr,
):
    # One wave per slot. The composition rounds odd*cos before the sine FMA.
    _insert_kv_gpu_tile(
        kv,
        cache,
        slots,
        positions,
        table,
        scale,
        count,
        page_stride,
        token_stride,
        BLOCK_SIZE,
        KIND,
        1,
        _fp8_bytes,
        SCALAR_SLOT_CHECK=True,
        PRESERVE_ZERO=True,
        FUSE_ODD_SINE=True,
        DIVIDE_ABSMAX=True,
        INLINE_MXFP8_SCALE=False,
    )


def _aligned(tensors):
    return all(type(t) is torch.Tensor and t.data_ptr() % 16 == 0 for t in tensors)


def insert_context_kv(attn, kv, positions, slot_mapping) -> None:
    """Rotate normalized context KV and write mapped SWA slots without queries."""
    logger.debug("GEMS_METAX INSERT_CONTEXT_KV")
    if kv.shape[0] == 0:
        return
    if kv.dtype != torch.bfloat16 or attn.head_dim != 512:
        return _generic(attn, kv, positions, slot_mapping)

    layer = attn.swa_cache_layer
    cache, block = layer.kv_cache, layer.block_size
    table = attn.rotary_emb.cos_sin_cache
    tensors = (kv, cache, slot_mapping, positions, table)
    scale = None
    if cache.dtype == torch.float8_e4m3fn:
        scale = attn._flashinfer_fp8_kv_scale
        tensors += (scale,)

    # Reuse the checked layout, never addresses or streams. The cache view
    # below has the same base pointer and dtype as the original allocation.
    plan = getattr(_state, "plan", None)
    if plan is not None:
        page, dtype, device, matches, launch, args = plan
        if (
            type(block) is int
            and block == page
            and _get_device() == device
            and _can_reuse(_insert_context_kv_kernel)
            and cache.dtype == dtype
            and matches(*tensors)
            and _aligned(tensors)
        ):
            launch(*tensors, *args)
            return

    if cache.dtype == torch.uint8:
        # V4 allocator padding is outside the logical payload and scale area.
        pages = cache.shape[0]
        cache = cache.view(pages, -1)[:, : block * 584].view(pages, block, 584)
    elif cache.dtype in (torch.bfloat16, torch.float8_e4m3fn):
        cache = cache.view(-1, block, 512)
    else:
        raise NotImplementedError(
            "insert_context_kv supports BF16, E4M3FN and V4 uint8 caches"
        )
    kind = _validate_inputs(kv, cache, slot_mapping, positions, table, block, scale)
    if kind is None:
        return
    count = slot_mapping.numel()
    grid = (count, 1, 1)
    args = (count, cache.stride(0), cache.stride(1), block, kind)
    with torch_device_fn.device(kv.device):
        compiled, _ = _insert_context_kv_kernel[grid](
            kv,
            cache,
            slot_mapping,
            positions,
            table,
            scale,
            *args,
            num_warps=1,
            enable_fp_fusion=False,
        )

    # MACA specializes pointers on 16-byte alignment. Guard the original
    # shapes and strides so packed pages retain their allocator padding.
    if (
        type(block) is int
        and triton.__version__ == "3.6.0"
        and _can_reuse(_insert_context_kv_kernel)
        and _aligned(tensors)
    ):
        try:
            guard = _tensor_guard(
                *tensors,
                dynamic_dims_sizes=[list(t.shape) for t in tensors],
                dynamic_dims_strides=[list(t.stride()) for t in tensors],
            )
        except (TypeError, RuntimeError):
            return
        if scale is None:
            args = (None, *args)
        _state.plan = (
            block,
            cache.dtype,
            kv.get_device(),
            guard.check,
            compiled[grid],
            args,
        )
