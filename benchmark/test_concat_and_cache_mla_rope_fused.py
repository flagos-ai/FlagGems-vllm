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

import random

import pytest
import torch
import vllm._custom_ops  # noqa: F401

import flaggems_vllm

from . import base, consts


class ConcatAndCacheMLARopeFusedBenchmark(base.GenericBenchmark):
    def set_more_shapes(self):
        return None


@pytest.mark.concat_and_cache_mla_rope_fused
def test_concat_and_cache_mla_rope_fused():
    num_q_heads = 16
    is_neox = True

    def input_kwargs(shape, dtype, device):
        kv_lora_rank, rot_dim, num_tokens, block_size, num_blocks = shape
        total_slots = num_blocks * block_size
        slot_mapping = torch.tensor(
            random.sample(range(total_slots), num_tokens),
            dtype=torch.long,
            device=device,
        )
        max_position = 4096
        positions = torch.randint(
            0, max_position, (num_tokens,), dtype=torch.long, device=device
        )
        q_pe = torch.randn(num_tokens, num_q_heads, rot_dim, dtype=dtype, device=device)
        k_pe = torch.randn(num_tokens, rot_dim, dtype=dtype, device=device)
        kv_c = torch.randn(num_tokens, kv_lora_rank, dtype=dtype, device=device)
        cos_sin_cache = torch.randn(max_position, rot_dim, dtype=dtype, device=device)
        kv_cache = torch.zeros(
            num_blocks, block_size, kv_lora_rank + rot_dim, dtype=dtype, device=device
        )
        scale = torch.tensor(0.1, dtype=torch.float32, device=device)
        yield (
            positions,
            q_pe,
            k_pe,
            kv_c,
            cos_sin_cache,
            is_neox,
            slot_mapping,
            kv_cache,
            {"kv_cache_dtype": "auto", "kv_cache_scale": scale},
        )

    bench = ConcatAndCacheMLARopeFusedBenchmark(
        op_name="concat_and_cache_mla_rope_fused",
        input_fn=input_kwargs,
        # Native vLLM CUDA baseline, not an eager PyTorch composition.
        torch_op=(torch.ops._C_cache_ops.concat_and_cache_mla_rope_fused),
        gems_op=flaggems_vllm.concat_and_cache_mla_rope_fused,
        dtypes=consts.FLOAT_DTYPES,
    )
    bench.run()
