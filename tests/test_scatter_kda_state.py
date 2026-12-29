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

import math

import pytest
import torch

import flaggems_vllm

from .conftest import QUICK_MODE

FULL_CASES = (
    # S slots, N seqs, H heads, V, K (head dims)
    (8256, 4, 4, 128, 128),
    (8256, 8, 4, 128, 128),
    (8256, 12, 4, 128, 128),
    (8256, 16, 4, 128, 128),
    (8256, 32, 4, 128, 128),
    (8256, 64, 4, 128, 128),
    (16384, 16, 4, 128, 128),
    (8256, 16, 8, 128, 128),
    (8256, 16, 4, 64, 32),
    (8256, 1, 4, 128, 128),
    (376, 1, 64, 128, 128),
    (376, 8, 64, 128, 128),
)
CASES = (FULL_CASES[0], FULL_CASES[1]) if QUICK_MODE else FULL_CASES

pytestmark = pytest.mark.skipif(
    flaggems_vllm.vendor_name not in ("ascend", "hygon"),
    reason="the optimized KDA state scatter targets Ascend and Hygon",
)


def pytorch_scatter_states(
    state: torch.Tensor,
    indices: torch.Tensor,
    src: torch.Tensor,
) -> None:
    """In-place PyTorch reference matching vllm-ascend non-NPU scatter_states."""
    if indices.numel() == 0 or math.prod(state.shape[1:]) == 0:
        return
    src_cast = src if src.dtype == state.dtype else src.to(state.dtype)
    state.index_copy_(0, indices.to(torch.int64), src_cast)


def ascend_scatter_states(
    state: torch.Tensor,
    indices: torch.Tensor,
    src: torch.Tensor,
) -> None:
    """Verbatim vllm-ascend ``scatter_states`` backed by ``torch_npu.npu_scatter_nd_update_``."""
    if state.device.type != "npu":
        pytorch_scatter_states(state, indices, src)
        return
    if indices.numel() == 0 or math.prod(state.shape[1:]) == 0:
        return
    import torch_npu

    assert state.ndim >= 2 and src.ndim == state.ndim
    assert indices.ndim == 1 and indices.device == state.device
    assert src.shape == (indices.numel(), *state.shape[1:])
    assert indices.dtype in (torch.int32, torch.int64)
    assert state[0].is_contiguous() and src[0].is_contiguous()
    row_size = math.prod(state.shape[1:])
    src_cast = src if src.dtype == state.dtype else src.to(state.dtype)
    torch_npu.npu_scatter_nd_update_(
        state.view(state.shape[0], row_size),
        indices.unsqueeze(-1),
        src_cast.view(indices.numel(), row_size),
    )


def _sync():
    flaggems_vllm.runtime.torch_device_fn.synchronize()


def _ref_for_vendor(state, indices, src):
    if flaggems_vllm.vendor_name == "ascend":
        ascend_scatter_states(state, indices, src)
    else:
        pytorch_scatter_states(state, indices, src)


@pytest.mark.scatter_kda_state
@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("dtype", (torch.float32, torch.bfloat16))
@pytest.mark.parametrize("index_dtype", (torch.int32, torch.int64))
def test_scatter_kda_state_accuracy(case, dtype, index_dtype):
    device = flaggems_vllm.device
    S, N, H, V, K = case
    torch.manual_seed(1)
    state = torch.randn(S, H, V, K, dtype=torch.float32, device=device).to(dtype)
    indices = torch.randperm(S, device="cpu")[:N].to(index_dtype).to(device)
    src = torch.randn(N, H, V, K, dtype=torch.float32, device=device).to(dtype)

    ref_state = state.clone()
    _ref_for_vendor(ref_state, indices, src)

    new_state = state.clone()
    ret = flaggems_vllm.scatter_kda_state(new_state, indices, src)
    _sync()
    assert ret is None
    assert torch.equal(new_state, ref_state)


@pytest.mark.scatter_kda_state
@pytest.mark.parametrize("dtype", (torch.float32, torch.bfloat16))
def test_scatter_kda_state_padded_storage_and_strided_inputs(dtype):
    """Matches vllm-ascend test_scatter_preserves_padded_storage_and_unselected_rows."""
    device = flaggems_vllm.device
    raw = torch.full((7, 83), -19.0, dtype=dtype, device=device)
    state = torch.as_strided(raw, (7, 2, 3, 5), (83, 15, 5, 1), storage_offset=4)
    source = (
        torch.arange(120, dtype=torch.float32, device=device)
        .to(dtype)
        .reshape(4, 2, 3, 5)[::2]
    )
    indices = torch.tensor([5, 0, 2, 0], dtype=torch.int32, device=device)[::2]

    expected_raw = raw.clone()
    expected_state = torch.as_strided(
        expected_raw, state.shape, state.stride(), storage_offset=4
    )
    expected_state[5].copy_(source[0])
    expected_state[2].copy_(source[1])

    flaggems_vllm.scatter_kda_state(state, indices, source)
    _sync()
    torch.testing.assert_close(raw, expected_raw, rtol=0, atol=0)

    # Empty batch must be a no-op
    flaggems_vllm.scatter_kda_state(state, indices[:0], source[:0])
    _sync()
    torch.testing.assert_close(raw, expected_raw, rtol=0, atol=0)


@pytest.mark.scatter_kda_state
@pytest.mark.parametrize("dtype", (torch.float32, torch.bfloat16))
def test_scatter_kda_state_skips_invalid_slots_and_preserves_nan(dtype):
    device = flaggems_vllm.device
    state = torch.full((6, 2, 8, 8), 3.0, dtype=dtype, device=device)
    state[0] = float("nan")
    src = torch.full((4, 2, 8, 8), 9.0, dtype=dtype, device=device)
    src[2] = float("inf")
    indices = torch.tensor([-1, 4, 2, 99], dtype=torch.int32, device=device)

    expected = state.clone()
    expected[4] = src[1]
    expected[2] = src[2]

    flaggems_vllm.scatter_kda_state(state, indices, src)
    _sync()
    torch.testing.assert_close(
        state.cpu(), expected.cpu(), rtol=0, atol=0, equal_nan=True
    )


@pytest.mark.scatter_kda_state
def test_scatter_kda_state_glm5next_tp1_padded_geometry():
    """Exercise GLM-5.3-Flash TP1 padded page stride + storage offset geometry."""
    device = flaggems_vllm.device
    num_blocks = 8
    page_stride = 1_146_880
    offset = 98_304
    raw = torch.full(
        (num_blocks * page_stride,), -7.0, dtype=torch.float32, device=device
    )
    state = torch.as_strided(
        raw,
        (num_blocks, 64, 128, 128),
        (page_stride, 128 * 128, 128, 1),
        storage_offset=offset,
    )
    torch.manual_seed(11)
    src = torch.randn(2, 64, 128, 128, dtype=torch.float32, device=device)
    indices = torch.tensor([6, 2], dtype=torch.int32, device=device)

    ref_raw = raw.clone()
    ref_state = torch.as_strided(
        ref_raw, state.shape, state.stride(), storage_offset=offset
    )
    _ref_for_vendor(ref_state, indices, src)

    flaggems_vllm.scatter_kda_state(state, indices, src)
    _sync()
    assert torch.equal(raw, ref_raw)


@pytest.mark.scatter_kda_state
def test_scatter_kda_state_graph_replay():
    device = flaggems_vllm.device
    state = torch.zeros((6, 4, 16, 16), dtype=torch.float32, device=device)
    src = torch.full((2, 4, 16, 16), 5.0, dtype=torch.float32, device=device)
    indices = torch.tensor([1, 4], dtype=torch.int32, device=device)

    flaggems_vllm.scatter_kda_state(state, indices, src)
    _sync()
    state.zero_()

    if flaggems_vllm.vendor_name == "ascend":
        graph = torch.npu.NPUGraph()
        ctx = torch.npu.graph(graph)
    else:
        graph = torch.cuda.CUDAGraph()
        ctx = torch.cuda.graph(graph)

    with ctx:
        flaggems_vllm.scatter_kda_state(state, indices, src)
    graph.replay()
    _sync()
    expected = torch.zeros((6, 4, 16, 16), dtype=torch.float32)
    expected[1] = 5.0
    expected[4] = 5.0
    torch.testing.assert_close(state.cpu(), expected, rtol=0, atol=0)

    # Mutate inputs in place and replay the captured graph
    src.fill_(9.0)
    indices.copy_(torch.tensor([0, 3], dtype=torch.int32, device=device))
    graph.replay()
    _sync()
    expected[0] = 9.0
    expected[3] = 9.0
    torch.testing.assert_close(state.cpu(), expected, rtol=0, atol=0)
    graph.reset()
