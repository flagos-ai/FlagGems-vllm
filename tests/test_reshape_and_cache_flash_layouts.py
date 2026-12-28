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

"""Cache-layout coverage for ``reshape_and_cache_flash``.

vLLM can hand the operator either a plain ``[blocks, slots, heads, dim]``
cache, or views of a combined ``[blocks, slots, heads, 2, dim]`` buffer.  The
combined views have inner strides twice the contiguous ones, so a writer that
reconstructs addresses from ``heads``/``dim`` overwrites neighbouring slots and
heads.  Every case checks the exact destination elements against a reference
that addresses the parent buffer directly.
"""

import pytest
import torch

import flaggems_vllm

from . import accuracy_utils as utils

device = flaggems_vllm.device
reshape_and_cache_flash = flaggems_vllm.reshape_and_cache_flash

NUM_BLOCKS, BLOCK_SIZE, HEADS, HEAD_DIM = 4, 8, 4, 16


def _slot_mapping(num_tokens, seed):
    utils.init_seed(seed)
    slots = torch.randperm(NUM_BLOCKS * BLOCK_SIZE)[:num_tokens].to(torch.int32)
    slots[::7] = -1  # padding slots must be skipped
    return slots.to(device)


def _combined_storage(transposed, dtype):
    if transposed:
        # Slot-major-inner storage, exposed as an NHD-shaped view.
        return torch.zeros(
            NUM_BLOCKS, HEADS, BLOCK_SIZE, 2 * HEAD_DIM, device=device, dtype=dtype
        ).transpose(1, 2)
    return torch.zeros(
        NUM_BLOCKS, BLOCK_SIZE, HEADS, 2 * HEAD_DIM, device=device, dtype=dtype
    )


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("layout", ["contiguous", "combined", "combined_transposed"])
@pytest.mark.reshape_and_cache_flash
def test_writes_every_slot_for_all_cache_layouts(layout, dtype):
    utils.init_seed(0)
    num_tokens = 12
    key = torch.randn(num_tokens, HEADS, HEAD_DIM, device=device, dtype=dtype)
    value = torch.randn_like(key)
    slots = _slot_mapping(num_tokens, seed=7)

    if layout == "contiguous":
        key_cache = torch.zeros(
            NUM_BLOCKS, BLOCK_SIZE, HEADS, HEAD_DIM, device=device, dtype=dtype
        )
        value_cache = torch.zeros_like(key_cache)
        expected = torch.zeros(
            NUM_BLOCKS,
            BLOCK_SIZE,
            HEADS,
            2 * HEAD_DIM,
            device=device,
            dtype=dtype,
        )
    else:
        transposed = layout == "combined_transposed"
        storage = _combined_storage(transposed, dtype)
        key_cache = storage[..., :HEAD_DIM]
        value_cache = storage[..., HEAD_DIM:]
        expected = _combined_storage(transposed, dtype)
        # The generic kernel reconstructs offsets from heads/dim; a combined
        # view has different inner strides, which is the regression.
        if transposed:
            assert key_cache.stride(1) == 2 * HEAD_DIM
            assert key_cache.stride(2) == BLOCK_SIZE * 2 * HEAD_DIM
        else:
            assert key_cache.stride(1) == HEADS * 2 * HEAD_DIM
            assert key_cache.stride(2) == 2 * HEAD_DIM

    reshape_and_cache_flash(
        key, value, key_cache, value_cache, slots, "auto", None, None
    )

    for token, slot in enumerate(slots.tolist()):
        if slot < 0:
            continue
        block, offset = divmod(slot, BLOCK_SIZE)
        expected[block, offset, :, :HEAD_DIM] = key[token]
        expected[block, offset, :, HEAD_DIM:] = value[token]

    if layout == "contiguous":
        torch.testing.assert_close(
            key_cache.float().cpu(), expected[..., :HEAD_DIM].float().cpu()
        )
        torch.testing.assert_close(
            value_cache.float().cpu(), expected[..., HEAD_DIM:].float().cpu()
        )
    else:
        torch.testing.assert_close(storage.float().cpu(), expected.float().cpu())


@pytest.mark.reshape_and_cache_flash
def test_rejects_quantized_cache_contract():
    dtype = torch.bfloat16
    key = torch.randn(4, HEADS, HEAD_DIM, device=device, dtype=dtype)
    value = torch.randn_like(key)
    key_cache = torch.zeros(
        NUM_BLOCKS, BLOCK_SIZE, HEADS, HEAD_DIM, device=device, dtype=dtype
    )
    value_cache = torch.zeros_like(key_cache)
    slots = _slot_mapping(4, seed=3)

    with pytest.raises(NotImplementedError):
        reshape_and_cache_flash(
            key, value, key_cache, value_cache, slots, "fp8", None, None
        )
    with pytest.raises(NotImplementedError):
        reshape_and_cache_flash(
            key, value, key_cache, value_cache, slots, "float8_e4m3fn", None, None
        )


@pytest.mark.reshape_and_cache_flash
def test_device_scale_buffers_are_accepted_with_auto_dtype():
    dtype = torch.bfloat16
    key = torch.randn(4, HEADS, HEAD_DIM, device=device, dtype=dtype)
    value = torch.randn_like(key)
    key_cache = torch.zeros(
        NUM_BLOCKS, BLOCK_SIZE, HEADS, HEAD_DIM, device=device, dtype=dtype
    )
    value_cache = torch.zeros_like(key_cache)
    slots = torch.tensor([0, 1, 2, 3], device=device, dtype=torch.int32)
    k_scale = key.amax() / 64.0
    v_scale = value.amax() / 64.0

    reshape_and_cache_flash(
        key, value, key_cache, value_cache, slots, "auto", k_scale, v_scale
    )

    torch.testing.assert_close(key_cache[0, :4].cpu(), key.cpu())
    torch.testing.assert_close(value_cache[0, :4].cpu(), value.cpu())


@pytest.mark.reshape_and_cache_flash
def test_head_dim_strided_cache_and_transposed_inputs():
    dtype = torch.bfloat16
    num_tokens = 8
    key_base = torch.randn(num_tokens, HEADS, HEAD_DIM, device=device, dtype=dtype)
    value_base = torch.randn_like(key_base)
    key = torch.empty(
        num_tokens, HEAD_DIM, HEADS, device=device, dtype=dtype
    ).transpose(1, 2)
    key.copy_(key_base)
    value = torch.empty(
        num_tokens, HEAD_DIM, HEADS, device=device, dtype=dtype
    ).transpose(1, 2)
    value.copy_(value_base)
    assert key.stride(1) == 1 and key.stride(2) == HEADS

    slots = _slot_mapping(num_tokens, seed=11)
    k_store = torch.zeros(
        NUM_BLOCKS, BLOCK_SIZE, HEADS, HEAD_DIM, 2, device=device, dtype=dtype
    )
    v_store = torch.zeros_like(k_store)
    key_cache = k_store[..., 0]
    value_cache = v_store[..., 0]
    assert key_cache.stride(3) == 2

    reshape_and_cache_flash(
        key, value, key_cache, value_cache, slots, "auto", None, None
    )

    expected_k = torch.zeros(
        NUM_BLOCKS, BLOCK_SIZE, HEADS, HEAD_DIM, device=device, dtype=dtype
    )
    expected_v = torch.zeros_like(expected_k)
    for token, slot in enumerate(slots.tolist()):
        if slot < 0:
            continue
        block, offset = divmod(slot, BLOCK_SIZE)
        expected_k[block, offset] = key[token]
        expected_v[block, offset] = value[token]
    torch.testing.assert_close(key_cache.float().cpu(), expected_k.float().cpu())
    torch.testing.assert_close(value_cache.float().cpu(), expected_v.float().cpu())


@pytest.mark.reshape_and_cache_flash
@pytest.mark.parametrize("slot_dtype", [torch.int32, torch.int64])
def test_slot_mapping_dtype_and_padded_key_rows(slot_dtype):
    dtype = torch.bfloat16
    mapped_tokens = 10
    padded_tokens = 16
    key = torch.randn(padded_tokens, HEADS, HEAD_DIM, device=device, dtype=dtype)
    value = torch.randn_like(key)
    storage = _combined_storage(False, dtype)
    expected = _combined_storage(False, dtype)
    key_cache = storage[..., :HEAD_DIM]
    value_cache = storage[..., HEAD_DIM:]
    slots = _slot_mapping(mapped_tokens, seed=13).to(slot_dtype)

    reshape_and_cache_flash(
        key, value, key_cache, value_cache, slots, "auto", None, None
    )

    for token, slot in enumerate(slots.tolist()):
        if slot < 0:
            continue
        block, offset = divmod(slot, BLOCK_SIZE)
        expected[block, offset, :, :HEAD_DIM] = key[token]
        expected[block, offset, :, HEAD_DIM:] = value[token]
    torch.testing.assert_close(storage.float().cpu(), expected.float().cpu())


@pytest.mark.reshape_and_cache_flash
@pytest.mark.skipif(
    not hasattr(torch, "musa") or not torch.musa.is_available(),
    reason="requires a MUSA device for graph capture/replay",
)
def test_combined_view_graph_capture_and_replay():
    dtype = torch.bfloat16
    num_tokens = 12
    key = torch.randn(num_tokens, HEADS, HEAD_DIM, device=device, dtype=dtype)
    value = torch.randn_like(key)
    storage = _combined_storage(False, dtype)
    key_cache = storage[..., :HEAD_DIM]
    value_cache = storage[..., HEAD_DIM:]
    slots = _slot_mapping(num_tokens, seed=7)
    k_scale = torch.tensor(1.0, dtype=torch.float32, device=device)
    v_scale = torch.tensor(1.0, dtype=torch.float32, device=device)

    graph_cls = getattr(torch.musa, "MUSAGraph", None)
    if graph_cls is None:
        graph_cls = getattr(torch.musa, "CUDAGraph", None)
    if graph_cls is None:
        pytest.skip("the MUSA runtime exposes no graph handle")

    def run():
        reshape_and_cache_flash(
            key, value, key_cache, value_cache, slots, "auto", k_scale, v_scale
        )

    side_stream = torch.musa.Stream()
    side_stream.wait_stream(torch.musa.current_stream())
    with torch.musa.stream(side_stream):
        for _ in range(3):
            run()
    torch.musa.current_stream().wait_stream(side_stream)
    torch.musa.synchronize()

    graph = graph_cls()
    with torch.musa.graph(graph):
        run()
    torch.musa.synchronize()

    new_key = torch.randn_like(key)
    new_value = torch.randn_like(value)
    new_slots = _slot_mapping(num_tokens, seed=19)
    key.copy_(new_key)
    value.copy_(new_value)
    slots.copy_(new_slots)
    storage.fill_(float("nan"))
    torch.musa.synchronize()

    graph.replay()
    torch.musa.synchronize()

    expected = torch.full_like(storage, float("nan"))
    for token, slot in enumerate(new_slots.tolist()):
        if slot < 0:
            continue
        block, offset = divmod(slot, BLOCK_SIZE)
        expected[block, offset, :, :HEAD_DIM] = new_key[token]
        expected[block, offset, :, HEAD_DIM:] = new_value[token]
    torch.testing.assert_close(
        storage.float().cpu(),
        expected.float().cpu(),
        equal_nan=True,
    )


@pytest.mark.reshape_and_cache_flash
def test_combined_view_bypasses_c_extension(monkeypatch):
    import importlib

    # Monkeypatch the module decision flag to exercise combined-view wiring.
    module = importlib.import_module(  # noqa: flaggems_vllm_dispatch
        "flaggems_vllm.ops.reshape_and_cache_flash"
    )
    monkeypatch.setattr(module, "use_c_extension", True)
    dtype = torch.bfloat16
    key = torch.randn(4, HEADS, HEAD_DIM, device=device, dtype=dtype)
    value = torch.randn_like(key)
    storage = _combined_storage(False, dtype)
    slots = torch.tensor([0, 1, 2, 3], device=device, dtype=torch.int32)

    reshape_and_cache_flash(
        key,
        value,
        storage[..., :HEAD_DIM],
        storage[..., HEAD_DIM:],
        slots,
        "auto",
        None,
        None,
    )

    expected = _combined_storage(False, dtype)
    expected[0, :4, :, :HEAD_DIM] = key
    expected[0, :4, :, HEAD_DIM:] = value
    torch.testing.assert_close(storage.cpu(), expected.cpu())


@pytest.mark.reshape_and_cache_flash
def test_empty_slot_mapping_is_noop_and_invalid_slots_raise():
    dtype = torch.bfloat16
    key = torch.randn(4, HEADS, HEAD_DIM, device=device, dtype=dtype)
    value = torch.randn_like(key)
    key_cache = torch.zeros(
        NUM_BLOCKS, BLOCK_SIZE, HEADS, HEAD_DIM, device=device, dtype=dtype
    )
    value_cache = torch.zeros_like(key_cache)
    empty = torch.empty(0, device=device, dtype=torch.int32)

    reshape_and_cache_flash(
        key, value, key_cache, value_cache, empty, "auto", None, None
    )
    assert torch.count_nonzero(key_cache) == 0

    bad_slots = torch.tensor([0, 1, 2, 3], device=device, dtype=torch.int32)[::2]
    with pytest.raises(ValueError):
        reshape_and_cache_flash(
            key, value, key_cache, value_cache, bad_slots, "auto", None, None
        )
    with pytest.raises(ValueError):
        reshape_and_cache_flash(
            key,
            value,
            key_cache,
            value_cache,
            torch.zeros(5, device=device, dtype=torch.int32),
            "auto",
            None,
            None,
        )


@pytest.mark.reshape_and_cache_flash
def test_outer_strided_views_match_reference():
    dtype = torch.bfloat16
    num_tokens, blocks, block_size = 8, 2, 4
    qkv = torch.randn(num_tokens, 3, HEADS, HEAD_DIM, device=device, dtype=dtype)
    key = qkv[:, 0]
    value = qkv[:, 2]
    storage = torch.zeros(
        blocks, 2, block_size, HEADS, HEAD_DIM, device=device, dtype=dtype
    )
    key_cache = storage[:, 0]
    value_cache = storage[:, 1]
    slots = torch.arange(num_tokens, device=device, dtype=torch.int32)

    assert key.stride(1) == HEAD_DIM and key.stride(2) == 1
    assert key_cache.stride(1) == HEADS * HEAD_DIM
    assert key_cache.stride(2) == HEAD_DIM and key_cache.stride(3) == 1

    reshape_and_cache_flash(
        key, value, key_cache, value_cache, slots, "auto", None, None
    )

    expected = torch.zeros_like(storage.cpu())
    for token, slot in enumerate(slots.tolist()):
        block, offset = divmod(slot, block_size)
        expected[block, 0, offset] = key[token].cpu()
        expected[block, 1, offset] = value[token].cpu()
    torch.testing.assert_close(storage.cpu().float(), expected.float())


@pytest.mark.reshape_and_cache_flash
def test_common_validation_runs_before_c_extension(monkeypatch):
    import importlib

    # Monkeypatch the module decision flag to exercise validation ordering.
    module = importlib.import_module(  # noqa: flaggems_vllm_dispatch
        "flaggems_vllm.ops.reshape_and_cache_flash"
    )
    monkeypatch.setattr(module, "use_c_extension", True)
    dtype = torch.bfloat16
    key = torch.randn(4, HEADS, HEAD_DIM, device=device, dtype=dtype)
    value = torch.randn_like(key)
    key_cache = torch.zeros(
        NUM_BLOCKS, BLOCK_SIZE, HEADS, HEAD_DIM, device=device, dtype=dtype
    )
    value_cache = torch.zeros_like(key_cache)
    slots = torch.tensor([0, 1, 2, 3], device=device, dtype=torch.int32)

    with pytest.raises(ValueError):
        reshape_and_cache_flash(
            key, value, key_cache, value_cache, slots[::2], "auto", None, None
        )
    with pytest.raises(ValueError):
        reshape_and_cache_flash(
            key,
            value,
            key_cache.cpu(),
            value_cache.cpu(),
            slots,
            "auto",
            None,
            None,
        )


@pytest.mark.reshape_and_cache_flash
def test_combined_view_capability_marker():
    """Framework adapters use this marker to reject older writer builds."""
    assert reshape_and_cache_flash.SUPPORTS_COMBINED_VIEW_STRIDES is True
