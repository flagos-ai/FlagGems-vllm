# SPDX-License-Identifier: Apache-2.0

import logging
from threading import local

import torch
import triton
import triton.language as tl

from flaggems_vllm.ops.fused_deepseek_v4_kv_rope_insert import (
    _insert_kv_gpu_tile,
    _validate_inputs,
)
from flaggems_vllm.ops.insert_context_kv import insert_context_kv as _generic_insert
from flaggems_vllm.runtime import torch_device_fn
from flaggems_vllm.runtime.backend._thead.ops.fused_deepseek_v4_kv_rope_insert import (
    _fp8_bytes,
)

logger = logging.getLogger(__name__)
_state = local()
_guards = getattr(getattr(torch._C, "_dynamo", None), "guards", None)
_tensor_guards = getattr(_guards, "TensorGuards", None)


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
    # Match the composition's odd lane: fma(even, sine, odd * cosine).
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
        SCALAR_SLOT_CHECK=False,
        PRESERVE_ZERO=True,
        FUSE_ODD_SINE=True,
        DIVIDE_ABSMAX=False,
        INLINE_MXFP8_SCALE=False,
    )


def insert_context_kv(attn, kv, positions, slot_mapping) -> None:
    """Rotate normalized KV and update the SWA cache without a query tensor."""
    logger.debug("GEMS_THEAD INSERT_CONTEXT_KV")
    if kv.shape[0] == 0:
        return
    if kv.dtype != torch.bfloat16 or attn.head_dim != 512:
        return _generic_insert(attn, kv, positions, slot_mapping)

    layer = attn.swa_cache_layer
    cache = layer.kv_cache
    block = layer.block_size
    table = attn.rotary_emb.cos_sin_cache

    fp8 = cache.dtype == torch.float8_e4m3fn
    scale = attn._flashinfer_fp8_kv_scale if fp8 else None
    tensors = (kv, cache, slot_mapping, positions, table)
    if fp8:
        tensors += (scale,)

    # Cache just the last validated specialization per thread. TensorGuards
    # checks sizes, strides, dtype and device, but not storage offset/alignment.
    plan = getattr(_state, "plan", None)
    if (
        plan is not None
        and type(block) is int
        and not _insert_context_kv_kernel.pre_run_hooks
    ):
        key, check, device, launch, scalars = plan
        if (
            key == (block, fp8)
            and check(*tensors)
            and torch_device_fn.current_device() == device
            and all(t.data_ptr() % 16 == 0 for t in tensors)
        ):
            # Use the current stream and fresh pointers, including the KV scale.
            launch(
                kv,
                cache.view(torch.uint8) if fp8 else cache,
                slot_mapping,
                positions,
                table,
                scale,
                *scalars,
            )
            return

    if cache.dtype == torch.uint8:
        # V4 pages may include allocator padding after the scale plane.
        pages = cache.shape[0]
        if cache.numel() != pages * block * 584:
            cache = cache.view(pages, -1)[:, : block * 584]
        cache = cache.view(pages, block, 584)
    elif cache.dtype == torch.bfloat16 or fp8:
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
    scalars = (count, cache.stride(0), cache.stride(1), block, kind)
    with torch_device_fn.device(kv.device):
        compiled = _insert_context_kv_kernel[grid](
            kv,
            cache.view(torch.uint8) if fp8 else cache,
            slot_mapping,
            positions,
            table,
            scale,
            *scalars,
            num_warps=1,
            num_stages=1,
            enable_fp_fusion=False,
        )

    if (
        _tensor_guards is not None
        and triton.__version__ == "3.6.0"
        and type(block) is int
        and all(type(t) is torch.Tensor and t.data_ptr() % 16 == 0 for t in tensors)
    ):
        try:
            check = _tensor_guards(
                *tensors,
                dynamic_dims_sizes=[list(t.shape) for t in tensors],
                dynamic_dims_strides=[list(t.stride()) for t in tensors],
            ).check
            launch = compiled[grid]
        except (AttributeError, TypeError, RuntimeError):
            return
        _state.plan = (block, fp8), check, kv.get_device(), launch, scalars
