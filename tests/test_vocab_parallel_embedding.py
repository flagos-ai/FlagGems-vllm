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

pytestmark = pytest.mark.skipif(
    flaggems_vllm.vendor_name != "enflame"
    and (
        flaggems_vllm.vendor_name != "metax"
        or not torch.cuda.is_available()
        or torch.cuda.get_device_name() != "MetaX C550"
    ),
    reason="requires MetaX C550",
)


@pytest.mark.vocab_parallel_embedding
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_vocab_parallel_embedding_handles_appended_vocab_and_padding(dtype):
    weight = torch.arange(90, device="cuda").reshape(9, 10).bfloat16()[:, :7]
    ids = torch.tensor([[10, 11, 14], [100, 102, -1]], device="cuda", dtype=dtype)
    actual = flaggems_vllm.vocab_parallel_embedding(ids, weight, 11, 15, 2, 100, 102)
    expected = torch.zeros((2, 3, 7), device="cuda", dtype=torch.bfloat16)
    expected[0, 1] = weight[0]
    expected[0, 2] = weight[3]
    expected[1, 0] = weight[6]
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    empty = ids[:0]
    assert flaggems_vllm.vocab_parallel_embedding(
        empty,
        weight,
        11,
        15,
        2,
        100,
        102,
    ).shape == (0, 3, 7)
    with pytest.raises(ValueError, match="exceed available shard"):
        flaggems_vllm.vocab_parallel_embedding(ids, weight, 11, 15, 2, 100, 104)


@pytest.mark.vocab_parallel_embedding
def test_vocab_parallel_embedding_replays_changed_token_ids():
    weight = torch.randn((4, 513), device="cuda", dtype=torch.bfloat16)
    ids = torch.tensor([20, 21, 0, 24, 22], device="cuda")
    op = flaggems_vllm.vocab_parallel_embedding
    args = (ids, weight, 20, 24, 0, 0, 0)
    op(*args)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = op(*args)
    ids.copy_(torch.tensor([23, 42, 20, 21, -1], device="cuda"))
    graph.replay()

    zero = torch.zeros_like(weight[0])
    torch.testing.assert_close(
        actual,
        torch.stack((weight[3], zero, weight[0], weight[1], zero)),
        atol=0,
        rtol=0,
    )
