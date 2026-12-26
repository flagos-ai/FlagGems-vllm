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

import flaggems_vllm

from . import accuracy_utils as utils

device = flaggems_vllm.device


def create_kv_caches_with_random_flash(
    num_blocks,
    block_size,
    num_layers,
    num_heads,
    head_size,
    cache_dtype,
    model_dtype,
    seed,
    device,
):
    utils.init_seed(seed)
    torch_dtype = model_dtype
    key_value_cache_shape = (num_blocks, 2, block_size, num_heads, head_size)
    scale = head_size**-0.5

    key_caches: list[torch.Tensor] = []
    value_caches: list[torch.Tensor] = []

    for _ in range(num_layers):
        key_value_cache = torch.empty(
            size=key_value_cache_shape, dtype=torch_dtype, device=device
        )

        if cache_dtype in ["auto", "half", "bfloat16", "float"]:
            key_value_cache.uniform_(-scale, scale)
        else:
            raise ValueError(f"Key cache type {cache_dtype} is not supported")

        key_caches.append(key_value_cache[:, 0])
        value_caches.append(key_value_cache[:, 1])

    return key_caches, value_caches


@pytest.mark.reshape_and_cache_flash
@pytest.mark.parametrize("num_tokens", [42])
@pytest.mark.parametrize("num_heads", [8])
@pytest.mark.parametrize("head_size", [64, 80, 120, 256])
@pytest.mark.parametrize("block_size", [8, 16, 32])
@pytest.mark.parametrize("num_blocks", [1024, 10000])
@pytest.mark.parametrize("dtype", [torch.half, torch.bfloat16, torch.float])
@pytest.mark.parametrize("kv_cache_dtype", ["auto"])
@pytest.mark.parametrize("seed", [2025])
@torch.inference_mode()
def test_reshape_and_cache_flash(
    num_tokens: int,
    num_heads: int,
    head_size: int,
    block_size: int,
    num_blocks: int,
    dtype: torch.dtype,
    kv_cache_dtype: str,
    seed: int,
) -> None:
    utils.init_seed(seed)

    with torch.device(device):
        # Create a random slot mapping.
        num_slots = block_size * num_blocks
        slot_mapping_lst = random.sample(range(num_slots), num_tokens)
        slot_mapping = torch.tensor(slot_mapping_lst, dtype=torch.long, device=device)
        qkv = torch.randn(
            num_tokens, 3, num_heads, head_size, dtype=dtype, device=device
        )
        _, key, value = qkv.unbind(dim=1)

        # Create the KV caches.
        key_caches, value_caches = create_kv_caches_with_random_flash(
            num_blocks,
            block_size,
            1,
            num_heads,
            head_size,
            kv_cache_dtype,
            dtype,
            seed=seed,
            device=device,
        )
        key_cache, value_cache = (
            key_caches[0].contiguous(),
            value_caches[0].contiguous(),
        )
        del key_caches
        del value_caches

        k_scale = (key.amax() / 64.0).to(torch.float32)
        v_scale = (value.amax() / 64.0).to(torch.float32)

        # Clone the KV caches.
        cloned_key_cache = key_cache.clone()
        cloned_value_cache = value_cache.clone()

        # Call the reshape_and_cache kernel.
        flaggems_vllm.reshape_and_cache_flash(
            key,
            value,
            key_cache,
            value_cache,
            slot_mapping,
            kv_cache_dtype,
            k_scale,
            v_scale,
        )

        # Run the reference implementation.
        block_indicies = torch.div(slot_mapping, block_size, rounding_mode="floor")
        block_indicies_lst = block_indicies.cpu().tolist()
        block_offsets = slot_mapping % block_size
        block_offsets_lst = block_offsets.cpu().tolist()

        for i in range(num_tokens):
            block_idx = block_indicies_lst[i]
            block_offset = block_offsets_lst[i]
            cloned_key_cache[block_idx, block_offset, :, :] = key[i]
            cloned_value_cache[block_idx, block_offset, :, :] = value[i]

        torch.testing.assert_close(key_cache.cpu(), cloned_key_cache.cpu())
        torch.testing.assert_close(value_cache.cpu(), cloned_value_cache.cpu())


@pytest.mark.reshape_and_cache_flash
@pytest.mark.skipif(flaggems_vllm.vendor_name != "metax", reason="MetaX BF16 KV layout")
@pytest.mark.parametrize("tokens, active", [(1, 1), (17, 0), (304, 297), (2048, 2048)])
@torch.inference_mode()
def test_interleaved_bf16_cache(tokens, active):
    # V is a slice of the QKV projection. K and V cache views share a
    # backing allocation with guard pages on both ends.
    opts = dict(device=device, dtype=torch.bfloat16)
    key = torch.randn(tokens, 8, 128, **opts)
    value = torch.randn(tokens, 6144, **opts)[:, 5120:].view(tokens, 8, 128)
    pages = (tokens + 15) // 16
    cache = torch.full((pages + 2, 16, 8, 256), -41, **opts)
    kc, vc = cache[1:-1].split(128, dim=-1)
    slots = torch.arange(active, device=device, dtype=torch.long)
    scale = torch.ones((), device=device, dtype=torch.float32)

    def write():
        return flaggems_vllm.reshape_and_cache_flash(
            key, value, kc, vc, slots, "auto", scale, scale
        )

    def check():
        expected = torch.full_like(cache, -41)
        live = slots >= 0
        expected[1:-1].view(-1, 8, 256)[slots[live]] = torch.cat(
            (key[:active][live], value[:active][live]), dim=-1
        )
        torch.testing.assert_close(cache, expected, rtol=0, atol=0)

    assert write() is None
    check()
    if not active:
        return

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        write()
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        write()
    cache.fill_(-41)
    slots.copy_(pages * 16 - 1 - slots)
    slots[4::7] = -1
    key.neg_()
    value.add_(1)
    graph.replay()
    check()


@pytest.mark.reshape_and_cache_flash
@pytest.mark.skipif(flaggems_vllm.vendor_name != "metax", reason="MetaX BF16 KV layout")
def test_interleaved_cache_rejects_overlapping_views():
    key = torch.ones(1, 8, 128, dtype=torch.bfloat16, device=device)
    cache = torch.zeros(1, 16, 8, 256, dtype=key.dtype, device=device)
    slots = torch.zeros(1, dtype=torch.long, device=device)
    scale = torch.ones((), dtype=torch.float32, device=device)
    with pytest.raises(ValueError, match="disjoint"):
        flaggems_vllm.reshape_and_cache_flash(
            key, key, cache[..., :128], cache[..., 1:129], slots, "auto", scale, scale
        )
    with pytest.raises(ValueError, match="separate"):
        flaggems_vllm.reshape_and_cache_flash(
            cache[0, :1, :, :128],
            key,
            cache[..., :128],
            cache[..., 128:],
            slots,
            "auto",
            scale,
            scale,
        )
    assert not torch.count_nonzero(cache)
