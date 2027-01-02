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
from typing import Any

import pytest
import torch

import flaggems_vllm

from . import base, consts


def torch_reshape_and_cache_flash_ref(
    key: Any,
    value: Any,
    key_cache: Any,
    value_cache: Any,
    slot_mapping: Any,
    kv_cache_dtype: Any = "auto",
    k_scale: Any = None,
    v_scale: Any = None,
):
    block_size = key_cache.size(1)
    num_tokens = slot_mapping.numel()
    for i in range(num_tokens):
        slot = slot_mapping[i].item()
        block_idx = slot // block_size
        block_offset = slot % block_size
        key_cache[block_idx, block_offset] = key[i]
        value_cache[block_idx, block_offset] = value[i]


class ReshapeAndCacheFlashBenchmark(base.GenericBenchmark):
    def set_more_shapes(self):
        return []


@pytest.mark.reshape_and_cache_flash
def test_reshape_and_cache_flash():
    def input_kwargs(shape, dtype, device):
        (
            num_tokens,
            num_heads,
            head_size,
            block_size,
            num_blocks,
        ) = shape
        num_slots = block_size * num_blocks
        slot_mapping_lst = random.sample(range(num_slots), num_tokens)
        slot_mapping = torch.tensor(slot_mapping_lst, dtype=torch.long, device=device)
        qkv = torch.randn(
            num_tokens, 3, num_heads, head_size, dtype=dtype, device=device
        )
        _, key, value = qkv.unbind(dim=1)

        key_value_cache_shape = (
            num_blocks,
            2,
            block_size,
            num_heads,
            head_size,
        )
        scale = head_size**-0.5
        key_caches: list[torch.Tensor] = []
        value_caches: list[torch.Tensor] = []
        key_value_cache = torch.empty(
            size=key_value_cache_shape, dtype=dtype, device=device
        )
        key_value_cache.uniform_(-scale, scale)
        key_caches.append(key_value_cache[:, 0])
        value_caches.append(key_value_cache[:, 1])
        key_cache, value_cache = (
            key_caches[0].contiguous(),
            value_caches[0].contiguous(),
        )
        del key_caches
        del value_caches

        k_scale = (key.amax() / 64.0).to(torch.float32)
        v_scale = (value.amax() / 64.0).to(torch.float32)

        yield (
            key,
            value,
            key_cache,
            value_cache,
            slot_mapping,
            {
                "kv_cache_dtype": "auto",
                "k_scale": k_scale,
                "v_scale": v_scale,
            },
        )

    bench = ReshapeAndCacheFlashBenchmark(
        op_name="reshape_and_cache_flash",
        input_fn=input_kwargs,
        torch_op=torch_reshape_and_cache_flash_ref,
        gems_op=flaggems_vllm.reshape_and_cache_flash,
        dtypes=consts.FLOAT_DTYPES,
    )
    bench.run()


class InterleavedCacheBenchmark(base.Benchmark):
    def set_shapes(self, shape_file_path=None):
        self.shapes = [(1,), (304,), (1043,), (2048,)]
        self.shape_desc = "tokens"

    def get_input_iter(self, dtype):
        opts = dict(device=self.device, dtype=dtype)
        for (tokens,) in self.shapes:
            key = torch.randn(tokens, 8, 128, **opts)
            value = torch.randn(tokens, 6144, **opts)[:, 5120:].view(tokens, 8, 128)
            cache = torch.empty(19285, 16, 8, 256, **opts)
            kc, vc = cache.split(128, dim=-1)
            slots = torch.arange(tokens, dtype=torch.int64, device=self.device)
            scale = torch.ones((), dtype=torch.float32, device=self.device)
            yield key, value, kc, vc, slots, {
                "kv_cache_dtype": "auto",
                "k_scale": scale,
                "v_scale": scale,
            }


@pytest.mark.reshape_and_cache_flash
@pytest.mark.skipif(flaggems_vllm.vendor_name != "metax", reason="MetaX BF16 KV layout")
def test_interleaved_bf16_cache():
    pytest.importorskip("mcoplib._C")

    def native(key, value, kc, vc, slots, kv_cache_dtype, k_scale, v_scale):
        torch.ops._C_cache_ops.reshape_and_cache_flash.default(
            key, value, kc, vc, slots, kv_cache_dtype, k_scale, v_scale
        )

    InterleavedCacheBenchmark(
        op_name="reshape_and_cache_flash",
        torch_op=native,
        gems_op=flaggems_vllm.reshape_and_cache_flash,
        dtypes=[torch.bfloat16],
        is_inplace=True,
    ).run()
