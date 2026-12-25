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
import triton.language as tl

from flaggems_vllm.ops.fused_deepseek_v4_kv_rope_insert import (
    _insert_kv_gpu_tile,
    _validate_inputs,
)
from flaggems_vllm.ops.insert_context_kv import insert_context_kv as _generic
from flaggems_vllm.runtime import torch_device_fn
from flaggems_vllm.runtime.backend._hygon.ops.fused_deepseek_v4_kv_rope_insert import (
    _fp8_bytes,
)
from flaggems_vllm.runtime.backend._hygon.ops.fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_bf16_insert import (
    _known_pointers,
)

logger = logging.getLogger(__name__)


_state = local()
_guards = None
_options = {}
if triton.__version__.split(".")[:2] == ["3", "6"]:
    try:
        from triton import knobs

        # TensorGuards records metadata, not pointer alignment or the size of
        # a backing allocation. Avoid HCU pointer specialization entirely.
        _pointers = ["kv", "cache", "slots", "positions", "table", "scale"]
        if hasattr(knobs, "hcu"):
            _guards = torch._C._dynamo.guards.TensorGuards
            _options = dict(
                do_not_specialize=_pointers, do_not_specialize_on_alignment=_pointers
            )
    except (AttributeError, ImportError):
        pass


@triton.jit(**_options)
def _insert_context_kv_kernel(
    kv,
    cache,
    slots,
    positions,
    table,
    scale,
    n,
    page_stride,
    token_stride,
    BLOCK: tl.constexpr,
    KIND: tl.constexpr,
):
    # Context insertion rounds odd*cos before fma(even, sin, odd*cos).
    # The public KV-only Hygon op fuses the other product instead.
    _insert_kv_gpu_tile(
        kv,
        cache,
        slots,
        positions,
        table,
        scale,
        n,
        page_stride,
        token_stride,
        BLOCK,
        KIND,
        1,
        _fp8_bytes,
        SCALAR_SLOT_CHECK=True,
        PRESERVE_ZERO=False,
        FUSE_ODD_SINE=True,
        DIVIDE_ABSMAX=False,
        INLINE_MXFP8_SCALE=True,
    )


def _reusable():
    if _guards is None:
        return False
    rt = knobs.runtime
    return not (
        rt.interpret
        or rt.debug
        or rt.jit_cache_hook
        or rt.jit_post_compile_hook
        or rt.add_stages_inspection_hook
        or knobs.compilation.instrumentation_mode
        or _insert_context_kv_kernel.debug
        or _insert_context_kv_kernel.pre_run_hooks
    )


def insert_context_kv(attn, kv, positions, slot_mapping) -> None:
    """Use the zero-head BF16 path and write quantized pages in one KV launch."""
    logger.debug("GEMS_HYGON INSERT_CONTEXT_KV")
    if kv.shape[0] == 0:
        return

    layer = attn.swa_cache_layer
    cache = layer.kv_cache
    block = layer.block_size
    if kv.dtype != torch.bfloat16 or attn.head_dim != 512:
        return _generic(attn, kv, positions, slot_mapping)
    fp8 = cache.dtype == torch.float8_e4m3fn
    if not fp8 and cache.dtype != torch.uint8:
        return _generic(attn, kv, positions, slot_mapping)
    table = attn.rotary_emb.cos_sin_cache
    scale = attn._flashinfer_fp8_kv_scale if fp8 else None
    tensors = (kv, cache, slot_mapping, positions, table)
    if fp8:
        tensors += (scale,)

    # Only remember a launch for static metadata. Pass the current tensors
    # every time and let CompiledKernel select the caller's current stream.
    reuse = type(block) is int and _reusable()
    plan = getattr(_state, "plan", None)
    if reuse and plan is not None:
        key, check, device, runner, scalars = plan
        if (
            key == (block, fp8)
            and check(*tensors)
            and torch_device_fn.current_device() == device
            and (fp8 or cache.data_ptr() % 2 == 0)
        ):
            runner(
                kv,
                cache.view(torch.uint8) if fp8 else cache,
                slot_mapping,
                positions,
                table,
                scale,
                *scalars,
            )
            return

    if fp8:
        cache = cache.view(-1, block, 512)
    else:
        # Preserve the page stride: alignment bytes follow the scale plane.
        pages = cache.shape[0]
        cache = cache.view(pages, -1)[:, : block * 584].view(pages, block, 584)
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
            num_warps=2,
            num_stages=1,
            enable_fp_fusion=False,
        )
    if reuse and all(type(t) is torch.Tensor for t in tensors):
        # Unknown pointer attributes require normal JIT dispatch on the next call.
        if not _known_pointers(compiled, compact=False):
            return
        try:
            check = _guards(
                *tensors, dynamic_dims_sizes=None, dynamic_dims_strides=None
            ).check
            if check(*tensors):
                _state.plan = (
                    (block, fp8),
                    check,
                    kv.get_device(),
                    compiled[grid],
                    scalars,
                )
        except (AttributeError, RuntimeError, TypeError):
            # The write has already completed. Do not replay on a cache miss.
            return
