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

import torch

from flaggems_vllm.ops.fused_deepseek_v4_kv_rope_insert import (
    _insert_kv_gpu_tile,
    _validate_inputs,
)
from flaggems_vllm.ops.insert_context_kv import insert_context_kv as _generic
from flaggems_vllm.runtime import torch_device_fn
from flaggems_vllm.runtime.backend._mthreads.ops.fused_deepseek_v4_kv_rope_insert import (
    _fp8_bytes,
)
from flaggems_vllm.utils import libentry

logger = logging.getLogger(__name__)

_insert_kv = libentry()(_insert_kv_gpu_tile)


def insert_context_kv(attn, kv, positions, slot_mapping) -> None:
    """Insert context KV into the sliding-window cache on the current stream."""
    logger.debug("GEMS_MTHREADS INSERT_CONTEXT_KV")
    if kv.shape[0] == 0:
        return
    if kv.dtype != torch.bfloat16 or attn.head_dim != 512:
        return _generic(attn, kv, positions, slot_mapping)

    layer = attn.swa_cache_layer
    cache = layer.kv_cache
    block = layer.block_size
    if cache.dtype == torch.uint8:
        # V4 pages may include trailing padding beyond the data and scales.
        page = cache.view(cache.shape[0], -1)[:, : block * 584]
        cache = page.view(-1, block, 584)
        scale = None
    elif cache.dtype == torch.float8_e4m3fn:
        cache = cache.view(-1, block, 512)
        scale = attn._flashinfer_fp8_kv_scale
    else:
        # Keep the optimized BF16 leaf and the public unsupported-dtype error.
        return _generic(attn, kv, positions, slot_mapping)

    table = attn.rotary_emb.cos_sin_cache
    kind = _validate_inputs(kv, cache, slot_mapping, positions, table, block, scale)
    if kind is None:
        return

    # One warp per 512-element KV row. Only mapped tokens need a program.
    count = slot_mapping.numel()
    with torch_device_fn.device(kv.device):
        _insert_kv[(count,)](
            kv,
            cache.view(torch.uint8) if kind == 1 else cache,
            slot_mapping,
            positions,
            table,
            scale,
            count,
            cache.stride(0),
            cache.stride(1),
            CACHE_BLOCK_SIZE=block,
            CACHE_KIND=kind,
            BLOCK_TOKENS=1,
            ENCODE_FP8=_fp8_bytes,
            SCALAR_SLOT_CHECK=True,
            PRESERVE_ZERO=False,
            FUSE_ODD_SINE=True,
            DIVIDE_ABSMAX=False,
            INLINE_MXFP8_SCALE=False,
            enable_fp_fusion=False,
            num_warps=1,
            num_stages=1,
        )
