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

import pytest
import torch

import flaggems_vllm
import flaggems_vllm.testing as fg_testing
from flaggems_vllm.ops.deepseek_v4_attention_compute_global_topk_indices_and_lens import (
    compute_global_topk_indices_and_lens,
)

pytestmark = pytest.mark.compute_global_topk_indices_and_lens

try:
    from vllm.models.deepseek_v4.common.ops import (
        compute_global_topk_indices_and_lens as vllm_compute_global_topk_indices_and_lens,
    )

    _HAS_VLLM_COMPUTE_GLOBAL_TOPK_INDICES_AND_LENS = True
except Exception:
    vllm_compute_global_topk_indices_and_lens = None
    _HAS_VLLM_COMPUTE_GLOBAL_TOPK_INDICES_AND_LENS = False

device = flaggems_vllm.device
_device_module = getattr(torch, device, None)
_HAS_DEVICE = _device_module is not None and _device_module.is_available()
if not _HAS_DEVICE:
    _HAS_DEVICE = bool(flaggems_vllm.runtime.torch_device_fn.device_count())


@pytest.mark.parametrize(
    (
        "topk_values",
        "req_values",
        "block_table_values",
        "valid_values",
        "block_size",
    ),
    [
        (
            [[0, 3, -1, 7], [2, -1, 4, 5], [1, 0, -1, -1]],
            [0, 1, 0],
            [[5, 6], [9, 10]],
            [1, 1, 0],
            4,
        ),
        (
            [[0, 63, 64, 127], [128, -1, 191, 255], [7, 8, -1, -1]],
            [0, 1, 1],
            [[11, 12, 13, 14], [21, 22, 23, 24]],
            [1, 1, 0],
            64,
        ),
    ],
)
@pytest.mark.skipif(not _HAS_DEVICE, reason="requires an available accelerator")
def test_compute_global_topk_indices_and_lens_accuracy(
    topk_values, req_values, block_table_values, valid_values, block_size
):
    topk_indices = torch.tensor(topk_values, device=device, dtype=torch.int32)
    token_to_req_indices = torch.tensor(req_values, device=device, dtype=torch.int32)
    block_table = torch.tensor(block_table_values, device=device, dtype=torch.int32)
    is_valid_token = torch.tensor(valid_values, device=device, dtype=torch.int32)

    actual_indices, actual_lens = compute_global_topk_indices_and_lens(
        topk_indices,
        token_to_req_indices,
        block_table,
        block_size,
        is_valid_token,
    )

    expected = torch.full_like(topk_indices, -1)
    expected_lens = torch.zeros(
        (topk_indices.shape[0],), device=device, dtype=torch.int32
    )
    for token in range(topk_indices.shape[0]):
        req = int(token_to_req_indices[token].item())
        count = 0
        for i in range(topk_indices.shape[1]):
            local = int(topk_indices[token, i].item())
            if local >= 0:
                block_idx = local // block_size
                block_off = local % block_size
                expected[token, i] = (
                    block_table[req, block_idx] * block_size + block_off
                )
                count += 1
        expected_lens[token] = count if int(is_valid_token[token].item()) else 0

    fg_testing.assert_equal(actual_indices, expected)
    fg_testing.assert_equal(actual_lens, expected_lens)


@pytest.mark.skipif(
    (not _HAS_DEVICE) or (not _HAS_VLLM_COMPUTE_GLOBAL_TOPK_INDICES_AND_LENS),
    reason="requires an accelerator and vllm compute_global_topk_indices_and_lens",
)
def test_compute_global_topk_indices_and_lens_vllm_accuracy():
    topk_indices = torch.tensor(
        [[0, 63, 64, 127], [128, -1, 191, 255], [7, 8, -1, -1]],
        device=device,
        dtype=torch.int32,
    )
    token_to_req_indices = torch.tensor([0, 1, 1], device=device, dtype=torch.int32)
    block_table = torch.tensor(
        [[11, 12, 13, 14], [21, 22, 23, 24]], device=device, dtype=torch.int32
    )
    is_valid_token = torch.tensor([1, 1, 0], device=device, dtype=torch.int32)
    args = (
        topk_indices,
        token_to_req_indices,
        block_table,
        64,
        is_valid_token,
    )

    actual_indices, actual_lens = compute_global_topk_indices_and_lens(*args)
    expected_indices, expected_lens = vllm_compute_global_topk_indices_and_lens(*args)

    fg_testing.assert_equal(actual_indices, expected_indices)
    fg_testing.assert_equal(actual_lens, expected_lens)


@pytest.mark.skipif(flaggems_vllm.vendor_name != "metax", reason="MetaX compact mode")
@pytest.mark.parametrize("width", [0, 7, 1024, 1031])
@pytest.mark.parametrize("with_mask", [False, True])
def test_metax_compact_indices(width, with_mask):
    table = torch.tensor([[5, -1, 6, 7], [4, 9, 3, 12]], dtype=torch.int32)
    requests = torch.tensor([0, 1, -1, 2, 0], dtype=torch.int32)
    flags = torch.tensor([True, True, True, True, False]) if with_mask else None
    pattern = torch.tensor([3, -1, 7, 8, 8, 16, 15], dtype=torch.int32)
    local = pattern.repeat(5, (width + 6) // 7)[:, :width]
    expected = torch.full((5, width), -1, dtype=torch.int32)
    counts = torch.zeros(5, dtype=torch.int32)
    for row, request in enumerate(requests.tolist()):
        if not (0 <= request < table.shape[0]) or (with_mask and not flags[row]):
            continue
        mapped = []
        for index in local[row].tolist():
            if not 0 <= index < table.shape[1] * 4:
                continue
            page = int(table[request, index // 4])
            if page >= 0:
                mapped.append(page * 4 + index % 4)
        expected[row, : len(mapped)] = torch.tensor(mapped, dtype=torch.int32)
        counts[row] = len(mapped)

    # Include row padding and sliced token metadata.
    x = torch.empty((5, width + 3), device=device, dtype=torch.int32)[:, :width]
    x.copy_(local)
    req = requests.to(device).repeat_interleave(2)[::2]
    actual, lens = flaggems_vllm.compute_global_topk_indices_and_lens(
        x,
        req,
        table.to(device),
        4,
        None if flags is None else flags.to(device),
        compact=True,
    )
    torch.testing.assert_close(actual.cpu(), expected, atol=0, rtol=0)
    torch.testing.assert_close(lens.cpu(), counts, atol=0, rtol=0)


@pytest.mark.skipif(flaggems_vllm.vendor_name != "metax", reason="MetaX compact mode")
def test_metax_compact_is_optional():
    op = flaggems_vllm.compute_global_topk_indices_and_lens
    x = torch.full((2, 128), -1, device=device, dtype=torch.int32)
    x[:, :3] = torch.tensor([0, -1, 5], device=device, dtype=x.dtype)
    table = torch.tensor([[2, 5]], device=device, dtype=x.dtype)
    req = torch.zeros(2, device=device, dtype=x.dtype)
    flags = torch.tensor([1, 0], device=device, dtype=x.dtype)
    regular, lens = op(x, req, table, 4, flags)
    assert regular[:, :3].cpu().tolist() == [[8, -1, 21], [8, -1, 21]]
    assert lens.cpu().tolist() == [2, 0]
    packed, lens = op(x, req, table, 4, flags, compact=True)
    assert packed[:, :3].cpu().tolist() == [[8, 21, -1], [-1, -1, -1]]
    assert lens.cpu().tolist() == [2, 0]
    with pytest.raises(ValueError, match="block size"):
        op(x, req, table, 0, compact=True)
    with pytest.raises(TypeError, match="INT32"):
        op(x.long(), req, table, 4, compact=True)
