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

import flag_gems
import torch


def insert_context_kv(attn, kv, positions, slot_mapping) -> None:
    """Insert normalized context KV using DeepSeek V4's fused query/KV ops.

    Matches ``vllm.models.deepseek_v4.nvidia.dspark._insert_context_kv``.
    ``attn`` supplies the sliding-window cache, RoPE table, head counts and
    scales. The cache is updated in place; KV, positions and slots are read-only.
    Temporary zero queries are processed and discarded, as in vLLM. Empty
    token batches are a no-op. Supported cache formats are BF16, E4M3FN and
    the V4 uint8 paged layout (584 bytes per token).
    """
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
    dummy_q = flag_gems.zeros(
        (kv.shape[0], attn.n_local_heads, attn.head_dim),
        dtype=kv.dtype,
        device=kv.device,
    )
    if cache_dtype == torch.uint8:
        swa_2d = swa_cache.view(swa_cache.shape[0], -1)
        flaggems_vllm.fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert_v2(
            dummy_q,
            kv,
            swa_2d,
            slot_mapping,
            positions,
            cos_sin_cache,
            attn.padded_heads,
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
        # Zero has the same byte encoding in uint8 and E4M3FN. A dtype view
        # avoids requiring the backend's fill kernel to support FP8 stores.
        dummy_q_fp8 = flag_gems.zeros(
            dummy_q.shape, dtype=torch.uint8, device=kv.device
        ).view(torch.float8_e4m3fn)
        if flaggems_vllm.vendor_name in ("hygon", "metax", "thead", "ascend"):
            # These public FP8 implementations write E4M3 bit patterns into
            # uint8 containers. Keep the attention cache's dtype and aliasing.
            dummy_q_fp8 = dummy_q_fp8.view(torch.uint8)
            swa_3d = swa_3d.view(torch.uint8)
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
