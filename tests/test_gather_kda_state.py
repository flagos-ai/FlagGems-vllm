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
import triton
import triton.language as tl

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
    reason="the optimized KDA state gather targets Ascend and Hygon",
)

STATE_COPY_BLOCK_BYTES = 16384


def pytorch_gather_initial_states(
    state: torch.Tensor,
    indices: torch.Tensor,
    has_initial_state: torch.Tensor,
) -> torch.Tensor:
    """PyTorch reference matching vllm-ascend gather_initial_states non-NPU path.

    Masks out fresh-row indices before ``index_select`` so sentinel indices
    (e.g. ``-1`` or out-of-range values) do not cause OOB indexing, then zeroes
    fresh rows via ``torch.where`` to avoid propagating stale NaN/Inf.
    """
    has_bool = has_initial_state.to(torch.bool)
    idx = indices.to(torch.int64) * has_bool.to(torch.int64)
    out = state.index_select(0, idx)
    keep = has_bool.view([-1] + [1] * (state.dim() - 1))
    return torch.where(keep, out, 0)


@triton.jit
def _fallback_ascend_gather_initial_states_kernel(
    state,
    output,
    indices,
    has_initial_state,
    stride_state_batch,
    stride_indices,
    stride_has_initial_state,
    ROW_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(1)
    offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    has_state = tl.load(has_initial_state + row * stride_has_initial_state).to(tl.int1)
    source_row = tl.load(indices + row * stride_indices, mask=has_state, other=0).to(
        tl.int64
    )
    values = tl.load(
        state + source_row * stride_state_batch + offsets,
        mask=has_state & (offsets < ROW_SIZE),
        other=0,
    )
    tl.store(output + row * ROW_SIZE + offsets, values, offsets < ROW_SIZE)


def _fallback_ascend_gather_initial_states(
    state: torch.Tensor,
    indices: torch.Tensor,
    has_initial_state: torch.Tensor,
) -> torch.Tensor:
    """Fallback mirror of vllm-ascend v0.32.0rc1 gather_initial_states when
    vllm_ascend is not installed in a runtime-only container."""
    if state.device.type != "npu":
        return pytorch_gather_initial_states(state, indices, has_initial_state)
    output = torch.empty(
        (indices.numel(), *state.shape[1:]), dtype=state.dtype, device=state.device
    )
    row_elements = math.prod(state.shape[1:])
    if indices.numel() == 0 or row_elements == 0:
        return output
    block_size = min(
        triton.next_power_of_2(row_elements),
        STATE_COPY_BLOCK_BYTES // state.element_size(),
    )
    _fallback_ascend_gather_initial_states_kernel[
        (triton.cdiv(row_elements, block_size), indices.numel())
    ](
        state,
        output,
        indices,
        has_initial_state,
        state.stride(0),
        indices.stride(0),
        has_initial_state.stride(0),
        row_elements,
        block_size,
    )
    return output


def load_vllm_ascend_gather_initial_states():
    """Load upstream ``vllm_ascend.ops.triton.mamba.state_ops.gather_initial_states``
    when available in the Ascend environment, falling back to the standalone
    mirror only in vllm-free runtime-only images."""
    if flaggems_vllm.vendor_name != "ascend":
        return None
    try:
        from vllm_ascend.ops.triton.mamba.state_ops import gather_initial_states

        return gather_initial_states
    except Exception:
        return _fallback_ascend_gather_initial_states


VLLM_ASCEND_GATHER_INITIAL_STATES = load_vllm_ascend_gather_initial_states()


def _sync():
    flaggems_vllm.runtime.torch_device_fn.synchronize()


def _ref_for_vendor(state, indices, has_initial_state):
    if (
        flaggems_vllm.vendor_name == "ascend"
        and VLLM_ASCEND_GATHER_INITIAL_STATES is not None
    ):
        return VLLM_ASCEND_GATHER_INITIAL_STATES(state, indices, has_initial_state)
    return pytorch_gather_initial_states(state, indices, has_initial_state)


@pytest.mark.gather_kda_state
@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("dtype", (torch.float32, torch.bfloat16))
@pytest.mark.parametrize("has_dtype", (torch.bool, torch.int32))
def test_gather_kda_state_accuracy(case, dtype, has_dtype):
    device = flaggems_vllm.device
    S, N, H, V, K = case
    torch.manual_seed(0)
    state = torch.randn(S, H, V, K, dtype=torch.float32, device=device).to(dtype)
    indices = torch.randperm(S, device="cpu")[:N].to(torch.int32).to(device)
    has = (torch.rand(N) > 0.3).to(has_dtype).to(device)

    expected = _ref_for_vendor(state, indices, has)
    actual = flaggems_vllm.gather_kda_state(state, indices, has)
    _sync()
    assert actual.shape == (N, H, V, K)
    assert actual.dtype == dtype
    assert actual.is_contiguous()
    assert not torch._C._is_alias_of(actual, state)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.gather_kda_state
@pytest.mark.parametrize("poison", (float("nan"), float("inf"), -float("inf")))
@pytest.mark.parametrize("dtype", (torch.float32, torch.bfloat16))
@pytest.mark.parametrize("row_shape", ((2, 3), (1, 4, 4), (4, 128, 128)))
@pytest.mark.parametrize("index_dtype", (torch.int32, torch.int64))
def test_gather_kda_state_fresh_rows_ignore_poison_and_sentinels(
    poison, dtype, row_shape, index_dtype
):
    device = flaggems_vllm.device
    state = torch.full((4, *row_shape), 7.0, dtype=dtype, device=device)
    state[0] = poison
    state[1] = poison
    saved = state.clone()
    indices = torch.tensor([-1, 3, 100, 1, 0], dtype=index_dtype, device=device)
    has_initial = torch.tensor(
        [False, True, False, True, False], dtype=torch.bool, device=device
    )
    saved_indices = indices.clone()
    saved_mask = has_initial.clone()

    actual = flaggems_vllm.gather_kda_state(state, indices, has_initial)
    _sync()

    expected = torch.zeros((5, *row_shape), dtype=dtype)
    expected[1] = 7.0
    expected[3] = poison
    assert actual.shape == expected.shape and actual.dtype == dtype
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0, equal_nan=True)
    assert torch.isfinite(actual[[0, 2, 4]]).all()
    assert torch.count_nonzero(actual[[0, 2, 4]]) == 0
    torch.testing.assert_close(state.cpu(), saved.cpu(), rtol=0, atol=0, equal_nan=True)
    torch.testing.assert_close(indices.cpu(), saved_indices.cpu())
    torch.testing.assert_close(has_initial.cpu(), saved_mask.cpu())


@pytest.mark.gather_kda_state
@pytest.mark.parametrize("dtype", (torch.float32, torch.bfloat16))
def test_gather_kda_state_empty_batch(dtype):
    device = flaggems_vllm.device
    state = torch.full((4, 1, 4, 4), float("nan"), dtype=dtype, device=device)
    result = flaggems_vllm.gather_kda_state(
        state,
        torch.empty(0, dtype=torch.int64, device=device),
        torch.empty(0, dtype=torch.bool, device=device),
    )
    assert result.shape == (0, 1, 4, 4)
    assert result.dtype == dtype
    assert result.device == state.device


@pytest.mark.gather_kda_state
@pytest.mark.parametrize("dtype", (torch.float32, torch.bfloat16))
def test_gather_kda_state_padded_storage_and_strided_1d(dtype):
    device = flaggems_vllm.device
    raw = torch.full((7, 83), float("nan"), dtype=dtype, device=device)
    state = torch.as_strided(raw, (7, 2, 3, 5), (83, 15, 5, 1), storage_offset=4)
    state[5].copy_(torch.arange(30, dtype=dtype, device=device).view(2, 3, 5))
    indices = torch.tensor([5, 0, -1, 0, 100, 0], dtype=torch.int64, device=device)[::2]
    has_initial = torch.tensor(
        [True, True, False, True, False, True], dtype=torch.bool, device=device
    )[::2]
    saved = raw.clone()

    actual = flaggems_vllm.gather_kda_state(state, indices, has_initial)
    _sync()

    expected = torch.zeros((3, 2, 3, 5), dtype=dtype, device=device)
    expected[0] = state[5]
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert actual.is_contiguous()
    torch.testing.assert_close(raw.cpu(), saved.cpu(), rtol=0, atol=0, equal_nan=True)


@pytest.mark.gather_kda_state
def test_gather_kda_state_glm5next_tp1_padded_geometry():
    """Exercise GLM-5.3-Flash TP1 padded page stride + storage offset geometry."""
    device = flaggems_vllm.device
    num_blocks = 8
    page_stride = 1_146_880
    offset = 98_304
    raw = torch.full(
        (num_blocks * page_stride,), float("nan"), dtype=torch.float32, device=device
    )
    state = torch.as_strided(
        raw,
        (num_blocks, 64, 128, 128),
        (page_stride, 128 * 128, 128, 1),
        storage_offset=offset,
    )
    torch.manual_seed(7)
    state[3].copy_(torch.randn(64, 128, 128, dtype=torch.float32, device=device))
    state[6].copy_(torch.randn(64, 128, 128, dtype=torch.float32, device=device))
    indices = torch.tensor([-1, 3, 6, 3], dtype=torch.int32, device=device)
    has = torch.tensor([False, True, True, True], dtype=torch.bool, device=device)

    actual = flaggems_vllm.gather_kda_state(state, indices, has)
    expected = pytorch_gather_initial_states(state, indices, has)
    _sync()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.gather_kda_state
def test_gather_kda_state_graph_replay():
    device = flaggems_vllm.device
    state = torch.full((4, 4, 16, 16), float("nan"), dtype=torch.float32, device=device)
    state[2] = 5.0
    indices = torch.tensor([-1, 2], dtype=torch.int32, device=device)
    has = torch.tensor([False, True], dtype=torch.bool, device=device)

    # Warmup outside graph
    flaggems_vllm.gather_kda_state(state, indices, has)
    _sync()

    if flaggems_vllm.vendor_name == "ascend":
        graph = torch.npu.NPUGraph()
        ctx = torch.npu.graph(graph)
    else:
        graph = torch.cuda.CUDAGraph()
        ctx = torch.cuda.graph(graph)

    with ctx:
        result = flaggems_vllm.gather_kda_state(state, indices, has)
    graph.replay()
    _sync()
    expected = torch.zeros((2, 4, 16, 16), dtype=torch.float32)
    expected[1] = 5.0
    torch.testing.assert_close(result.cpu(), expected, rtol=0, atol=0)

    # Mutate inputs in place and replay the captured graph
    state[0] = float("inf")
    state[3] = 9.0
    indices.copy_(torch.tensor([3, 100], dtype=torch.int32, device=device))
    has.copy_(torch.tensor([True, False], dtype=torch.bool, device=device))
    graph.replay()
    _sync()
    expected[0] = 9.0
    expected[1] = 0.0
    torch.testing.assert_close(result.cpu(), expected, rtol=0, atol=0)
    graph.reset()
