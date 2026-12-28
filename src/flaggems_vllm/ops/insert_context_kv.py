# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import logging
from threading import local

import torch
import triton

from flaggems_vllm.ops.fused_deepseek_v4_kv_rope_insert import (
    _fused_deepseek_v4_kv_rope_insert_kernel as _kv_kernel,
)
from flaggems_vllm.ops.fused_deepseek_v4_kv_rope_insert import _validate_inputs
from flaggems_vllm.ops.fused_deepseek_v4_kv_rope_insert import (
    fused_deepseek_v4_kv_rope_insert as _generic_kv_insert,
)
from flaggems_vllm.ops.fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert import (
    _check_support_fp8e4nv_cast,
)
from flaggems_vllm.runtime import torch_device_fn

logger = logging.getLogger(__name__)


_state = local()
_guards = getattr(
    getattr(getattr(torch._C, "_dynamo", None), "guards", None), "TensorGuards", None
)


def _insert_quantized(kv, cache, slots, positions, table, block, scale):
    """Launch only the KV tile for the standard FP8 and packed V4 layouts."""
    tensors = (kv, cache, slots, positions, table)
    if cache.dtype == torch.float8_e4m3fn:
        tensors += (scale,)
    # Check dtype first: only FP8 supplies the sixth (scale) tensor.
    # Keep one shape per thread. Rebind live pointers on the current stream.
    # Only 16-byte aligned inputs can reuse an aligned specialization.
    plan = getattr(_state, "plan", None)
    if plan is not None and type(block) is int and not _kv_kernel.pre_run_hooks:
        page, dtype, device, matches, runner, args = plan
        if (
            page == block
            and cache.dtype == dtype
            and torch_device_fn.current_device() == device
            and matches(*tensors)
            and all(t.data_ptr() % 16 == 0 for t in tensors)
        ):
            runner(kv, cache, slots, positions, table, scale, *args)
            return
    if cache.dtype == torch.uint8:
        pages = cache.shape[0]
        cache = cache.view(pages, -1)[:, : block * 584].view(pages, block, 584)
    else:
        cache = cache.view(-1, block, 512)
    kind = _validate_inputs(kv, cache, slots, positions, table, block, scale)
    if kind is None:
        return
    grid = (slots.numel(), 1, 1)
    args = (block, cache.stride(0), cache.stride(1), kind)
    with torch_device_fn.device(kv.device):
        compiled = _kv_kernel[grid](
            kv, cache, slots, positions, table, scale, *args, num_warps=1
        )
    if (
        _guards is not None
        and triton.__version__ == "3.6.0"
        and type(block) is int
        and all(type(t) is torch.Tensor and t.data_ptr() % 16 == 0 for t in tensors)
    ):
        try:
            matches = _guards(
                *tensors, dynamic_dims_sizes=None, dynamic_dims_strides=None
            ).check
            _state.plan = (
                block,
                cache.dtype,
                kv.get_device(),
                matches,
                compiled[grid],
                args,
            )
        except (AttributeError, TypeError, RuntimeError):
            # A successful in-place launch must not be retried.
            return


def insert_context_kv(attn, kv, positions, slot_mapping) -> None:
    """Rotate normalized context KV and update DeepSeek V4's SWA cache.

    Matches ``vllm.models.deepseek_v4.nvidia.dspark._insert_context_kv``.
    ``attn`` supplies the sliding-window cache, RoPE table, head counts and
    scales. The cache is updated in place; KV, positions and slots are read-only.
    Use a direct quantized KV tile where available, or zero query heads
    with the public fused ops. Empty token batches are a no-op.
    Supported caches are BF16, E4M3FN and V4 uint8 (584 bytes per token).
    """
    logger.debug("GEMS INSERT_CONTEXT_KV")
    if kv.shape[0] == 0:
        return None

    # Resolve the public functions at call time so vendor replacements apply.
    import flaggems_vllm

    swa_cache = attn.swa_cache_layer.kv_cache
    block_size = attn.swa_cache_layer.block_size
    cos_sin_cache = attn.rotary_emb.cos_sin_cache
    cache_dtype = swa_cache.dtype
    if cache_dtype not in (torch.uint8, torch.bfloat16, torch.float8_e4m3fn):
        raise NotImplementedError(
            "insert_context_kv supports BF16, E4M3FN and V4 uint8 caches"
        )
    # A backend with its own KV kernel may use a different encoding or
    # layout. Leave those implementations on their public dispatch path.
    if (
        cache_dtype != torch.bfloat16
        and kv.is_cuda
        and kv.dtype == torch.bfloat16
        and attn.head_dim == 512
        and flaggems_vllm.fused_deepseek_v4_kv_rope_insert is _generic_kv_insert
        # Packed V4 also needs E4M3 conversion. The fused path below
        # can encode the bytes in software when the direct tile cannot.
        and _check_support_fp8e4nv_cast()
    ):
        scale = (
            attn._flashinfer_fp8_kv_scale
            if cache_dtype == torch.float8_e4m3fn
            else None
        )
        return _insert_quantized(
            kv, swa_cache, slot_mapping, positions, cos_sin_cache, block_size, scale
        )

    # Only KV is observable. Keep the token axis for the slot-mapping ABI.
    dummy_q = kv.new_empty((kv.shape[0], 0, attn.head_dim))
    if cache_dtype == torch.uint8:
        swa_2d = swa_cache.view(swa_cache.shape[0], -1)
        flaggems_vllm.fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert_v2(
            dummy_q,
            kv,
            swa_2d,
            slot_mapping,
            positions,
            cos_sin_cache,
            0,
            attn.eps,
            block_size,
        )
    elif cache_dtype == torch.bfloat16:
        swa_3d = swa_cache.view(-1, block_size, attn.head_dim)
        flaggems_vllm.fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_bf16_insert(
            dummy_q,
            kv,
            swa_3d,
            slot_mapping,
            positions,
            cos_sin_cache,
            attn.eps,
            block_size,
        )
    else:
        swa_3d = swa_cache.view(-1, block_size, attn.head_dim)
        if flaggems_vllm.vendor_name in ("hygon", "metax", "thead", "ascend"):
            # These implementations write E4M3 bytes into uint8 storage.
            swa_3d = swa_3d.view(torch.uint8)
        dummy_q_fp8 = kv.new_empty(dummy_q.shape, dtype=swa_3d.dtype)
        flaggems_vllm.fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_fp8_insert(
            dummy_q,
            kv,
            dummy_q_fp8,
            swa_3d,
            slot_mapping,
            positions,
            cos_sin_cache,
            attn._flashinfer_fp8_kv_scale,
            attn._flashinfer_fp8_q_scale_inv,
            attn.eps,
            block_size,
        )
    return None
