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

"""MetaX KV-only RoPE and paged cache insertion for DeepSeek V4."""

import logging
from typing import Optional

import torch
import triton
import triton.language as tl

from flaggems_vllm import runtime
from flaggems_vllm.ops.fused_deepseek_v4_kv_rope_insert import (
    _insert_kv_gpu_tile,
    _validate_inputs,
)
from flaggems_vllm.runtime import torch_device_fn
from flaggems_vllm.utils import libentry, libtuner

logger = logging.getLogger(__name__)


@triton.jit
def _fp8_bytes(values, unscaled):
    # Recover the sign before scaling, which can canonicalize negative zero.
    sign = (unscaled.to(tl.int32, bitcast=True) >> 24) & 0x80
    bits = values.to(tl.float8e4nv).to(tl.uint8, bitcast=True)
    return ((bits & 0x7F) | sign).to(tl.uint8)


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("fused_deepseek_v4_kv_rope_insert"),
    key=[
        "num_tokens",
        "CACHE_KIND",
        "CACHE_BLOCK_SIZE",
        "cache_block_stride",
        "cache_token_stride",
    ],
    use_cuda_graph=True,
)
@triton.jit
def _fused_deepseek_v4_kv_rope_insert_kernel(
    kv,
    k_cache,
    slot_mapping,
    position_ids,
    cos_sin_cache,
    fp8_scale,
    num_tokens,
    cache_block_stride,
    cache_token_stride,
    CACHE_BLOCK_SIZE: tl.constexpr,
    CACHE_KIND: tl.constexpr,
    BLOCK_TOKENS: tl.constexpr,
):
    _insert_kv_gpu_tile(
        kv,
        k_cache,
        slot_mapping,
        position_ids,
        cos_sin_cache,
        fp8_scale,
        num_tokens,
        cache_block_stride,
        cache_token_stride,
        CACHE_BLOCK_SIZE,
        CACHE_KIND,
        BLOCK_TOKENS,
        _fp8_bytes,
        SCALAR_SLOT_CHECK=False,
        PRESERVE_ZERO=True,
        FUSE_ODD_SINE=False,
        DIVIDE_ABSMAX=True,
        INLINE_MXFP8_SCALE=False,
    )


def fused_deepseek_v4_kv_rope_insert(
    kv: torch.Tensor,
    k_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    position_ids: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    cache_block_size: int,
    fp8_scale: Optional[torch.Tensor] = None,
    kv_mxfp8: bool = False,
) -> None:
    """Apply KV RoPE and insert BF16/FP8/V4/MXFP8 rows into the SWA cache.

    The MetaX backend tunes the token tile and warp count together, instead
    of assuming NVIDIA's one-warp/token launch maps to the 64-lane device.
    MXFP8 stores scales at the end of each page.
    Live slots must be unique and in range; their positions must be valid.
    """
    logger.debug("GEMS_METAX FUSED_DEEPSEEK_V4_KV_ROPE_INSERT")
    cache_kind = _validate_inputs(
        kv,
        k_cache,
        slot_mapping,
        position_ids,
        cos_sin_cache,
        cache_block_size,
        fp8_scale,
        kv_mxfp8,
    )
    if cache_kind is None:
        return
    if kv.device.type != "cuda":
        raise RuntimeError("the MetaX override requires a CUDA-compatible device")

    with torch_device_fn.device(kv.device):
        _fused_deepseek_v4_kv_rope_insert_kernel[
            lambda meta: (triton.cdiv(slot_mapping.numel(), meta["BLOCK_TOKENS"]),)
        ](
            kv,
            k_cache,
            slot_mapping,
            position_ids,
            cos_sin_cache,
            fp8_scale,
            slot_mapping.numel(),
            k_cache.stride(0),
            k_cache.stride(1),
            CACHE_BLOCK_SIZE=cache_block_size,
            CACHE_KIND=cache_kind,
            enable_fp_fusion=False,
        )
