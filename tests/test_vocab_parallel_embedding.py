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
"""Functional tests for the fused vocab-parallel embedding operator."""

import pytest
import torch

import flaggems_vllm
from baseline import vocab_parallel_embedding as baseline
from flaggems_vllm import vocab_parallel_embedding

from . import accuracy_utils as utils
from . import conftest as cfg

DEVICE = flaggems_vllm.device
BASIC_DTYPES = (torch.float32, torch.float16, torch.bfloat16, torch.float64)
INT_DTYPES = (torch.int8, torch.uint8, torch.int16, torch.int32, torch.int64)
FP8_DTYPES = tuple(
    dtype
    for dtype in (
        getattr(torch, "float8_e4m3fn", None),
        getattr(torch, "float8_e5m2", None),
    )
    if dtype is not None
)
BLOCK_BOUNDARY_DIMS = (
    [1, 3, 33] if cfg.QUICK_MODE else [1, 3, 7, 31, 33, 255, 257, 1023, 1025]
)

_METAX_C550 = (
    flaggems_vllm.vendor_name == "metax"
    and torch.cuda.is_available()
    and torch.cuda.get_device_name() == "MetaX C550"
)
_GENERIC_ONLY = pytest.mark.skipif(
    _METAX_C550, reason="generic implementation tests; MetaX uses the _metax override"
)
_METAX_ONLY = pytest.mark.skipif(not _METAX_C550, reason="requires MetaX C550")
_ENFLAME_OR_METAX_ONLY = pytest.mark.skipif(
    flaggems_vllm.vendor_name != "enflame" and not _METAX_C550,
    reason="requires MetaX C550 or Enflame",
)

_NATIVE_OP = None
_NATIVE_RESOLVED = False


def _dtype_id(dtype):
    return str(dtype).split(".")[-1]


def _native_op():
    global _NATIVE_OP, _NATIVE_RESOLVED
    if not _NATIVE_RESOLVED:
        _NATIVE_OP = baseline.usable_native(DEVICE)
        _NATIVE_RESOLVED = True
    return _NATIVE_OP


def _assert_exact(actual, expected):
    """Exact comparison that also works with ``pytest --ref cpu`` and fp8."""
    if actual.dtype in FP8_DTYPES:
        actual_u8 = actual.view(torch.uint8)
        expected_u8 = expected.view(torch.uint8)
        utils.gems_assert_equal(actual_u8, utils.to_reference(expected_u8))
    else:
        utils.gems_assert_equal(
            actual,
            utils.to_reference(expected),
            equal_nan=actual.dtype.is_floating_point,
        )


def _check(args, compare_native=True):
    expected = baseline.torch_reference(*args)
    original_input_ids = args[0].clone()
    original_weight = args[1].clone()
    actual = vocab_parallel_embedding(*args)
    assert isinstance(actual, torch.Tensor)
    # All backends: FlagGems must match the torch reference.
    _assert_exact(actual, expected)
    utils.gems_assert_equal(args[0], utils.to_reference(original_input_ids))
    _assert_exact(args[1], original_weight)

    native_op = _native_op() if compare_native else None
    if native_op is not None and args[0].dim() == 1:
        native_out = native_op(*args)
        assert isinstance(native_out, torch.Tensor)
        # vLLM baseline must match the torch reference and FlagGems.
        _assert_exact(native_out, expected)
        _assert_exact(native_out, actual)
    return actual


def _make_case(
    *,
    num_tokens=0,
    embedding_dim=0,
    rows=None,
    dtype=baseline.DTYPES[0],
    ids=None,
    id_dtype=torch.int32,
    org_vocab_start_index=0,
    org_vocab_end_index=0,
    num_org_vocab_padding=0,
    added_vocab_start_index=0,
    added_vocab_end_index=0,
    seed=0,
    **kwargs,
):
    input_ids = None
    if ids is not None:
        input_ids = torch.tensor(ids, dtype=id_dtype, device=DEVICE)
        num_tokens = len(ids)
    return baseline.make_case(
        device=DEVICE,
        num_tokens=num_tokens,
        embedding_dim=embedding_dim,
        rows=rows,
        dtype=dtype,
        input_ids=input_ids,
        id_dtype=id_dtype,
        org_vocab_start_index=org_vocab_start_index,
        org_vocab_end_index=org_vocab_end_index,
        num_org_vocab_padding=num_org_vocab_padding,
        added_vocab_start_index=added_vocab_start_index,
        added_vocab_end_index=added_vocab_end_index,
        seed=seed,
        **kwargs,
    )


# (num_tokens, embedding_dim, rows, org_start, org_end, num_pad, added_start,
#  added_end, id_dtype, ids)
_SIMPLE_CASES = [
    # Mixed original and added-vocabulary rows.
    (4, 8, 8, 0, 4, 0, 4, 8, torch.int32, [0, 1, 4, 7]),
    # Original boundary, padding and added-vocabulary offset.
    (5, 33, 16, 8, 12, 2, 100, 103, torch.int64, [7, 8, 11, 100, 102]),
    # Empty original range; added rows map to local row zero.
    (3, 7, 8, 5, 5, 0, 100, 104, torch.int32, [4, 5, 100]),
    # Empty added range with original padding.
    (3, 7, 8, 10, 14, 3, 50, 50, torch.int64, [9, 10, 13]),
    # Negative and high ids outside every shard write zero rows.
    (4, 5, 4, 0, 2, 0, 4, 6, torch.int32, [-1, -100, 2, 6]),
    # Overlapping org/added ids prefer the original range like vLLM.
    (2, 8, 8, 0, 4, 0, 2, 6, torch.int32, [2, 4]),
    # Exact-size weight table.
    (3, 16, 9, 0, 4, 2, 100, 103, torch.int32, [0, 3, 102]),
    # Single token and zero tokens.
    (1, 17, 8, 0, 4, 0, 10, 12, torch.int64, [1]),
    (0, 17, 8, 0, 4, 0, 10, 12, torch.int32, []),
]

# Keep in sync with benchmark/test_vocab_parallel_embedding.py workloads.
_BENCHMARK_CASES = [
    workload.name
    for workload in (baseline.SMALL_WORKLOADS if cfg.QUICK_MODE else baseline.WORKLOADS)
]
_CASE_ARGS = _SIMPLE_CASES + _BENCHMARK_CASES


@pytest.mark.parametrize("case_args", _CASE_ARGS)
@pytest.mark.vocab_parallel_embedding
@_GENERIC_ONLY
def test_cases(case_args):
    if isinstance(case_args, (str, dict)):
        name = case_args if isinstance(case_args, str) else case_args["name"]
        workload = baseline.PERF_CASES[name]
        _check(baseline.make_inputs(workload, baseline.DTYPES[0], DEVICE))
        return
    (
        num_tokens,
        embedding_dim,
        rows,
        org_start,
        org_end,
        num_pad,
        added_start,
        added_end,
        id_dtype,
        ids,
    ) = case_args
    args = _make_case(
        num_tokens=num_tokens,
        embedding_dim=embedding_dim,
        rows=rows,
        ids=ids,
        id_dtype=id_dtype,
        org_vocab_start_index=org_start,
        org_vocab_end_index=org_end,
        num_org_vocab_padding=num_pad,
        added_vocab_start_index=added_start,
        added_vocab_end_index=added_end,
        seed=num_tokens * 17 + embedding_dim,
    )
    _check(args)


@pytest.mark.parametrize("dim", BLOCK_BOUNDARY_DIMS)
@pytest.mark.vocab_parallel_embedding
@_GENERIC_ONLY
def test_tile_boundaries(dim):
    args = _make_case(
        rows=8,
        embedding_dim=dim,
        ids=[0, 3, 100],
        org_vocab_start_index=0,
        org_vocab_end_index=4,
        num_org_vocab_padding=1,
        added_vocab_start_index=100,
        added_vocab_end_index=103,
        seed=dim,
    )
    _check(args)


@pytest.mark.parametrize(
    "dtype", (*BASIC_DTYPES, *INT_DTYPES, *FP8_DTYPES, torch.bool), ids=_dtype_id
)
@pytest.mark.vocab_parallel_embedding
@_GENERIC_ONLY
def test_dtypes(dtype):
    if dtype == torch.bfloat16 and not flaggems_vllm.runtime.device.support_bf16:
        pytest.skip("backend does not support bfloat16")
    if dtype == torch.float64 and not getattr(
        flaggems_vllm.runtime.device, "support_fp64", True
    ):
        pytest.skip("backend does not support float64")
    if dtype in FP8_DTYPES:
        from flaggems_vllm.utils.device_info import kernel_supports_fp8_e4m3

        if not kernel_supports_fp8_e4m3():
            pytest.skip("runtime does not support fp8")
        try:
            torch.empty(1, dtype=dtype, device=DEVICE)
        except Exception as exc:
            pytest.skip(f"device does not support {dtype}: {exc}")
    args = _make_case(
        rows=12,
        embedding_dim=65,
        dtype=dtype,
        ids=[0, 2, 9, 10, 13, 50],
        org_vocab_start_index=0,
        org_vocab_end_index=4,
        num_org_vocab_padding=2,
        added_vocab_start_index=10,
        added_vocab_end_index=14,
        seed=7,
    )
    _check(args)


@pytest.mark.vocab_parallel_embedding
@_GENERIC_ONLY
def test_nd_input_ids_and_column_contiguous_weight():
    weight = torch.arange(90, device=DEVICE).reshape(9, 10).bfloat16()[:, :7]
    assert weight.shape == (9, 7)
    assert weight.stride() == (10, 1)
    ids = torch.tensor([[10, 11, 14], [100, 102, -1]], device=DEVICE, dtype=torch.int32)
    args = (ids, weight, 11, 15, 2, 100, 102)
    actual = _check(args, compare_native=False)
    assert actual.shape == (2, 3, 7)
    expected = torch.zeros((2, 3, 7), device=DEVICE, dtype=torch.bfloat16)
    expected[0, 1] = weight[0]
    expected[0, 2] = weight[3]
    expected[1, 0] = weight[6]
    _assert_exact(actual, expected)

    empty = ids[:0]
    actual_empty = vocab_parallel_embedding(empty, weight, 11, 15, 2, 100, 102)
    assert actual_empty.shape == (0, 3, 7)

    # A narrower column slice from a wider contiguous table is also accepted.
    wide = torch.arange(16 * 12, device=DEVICE).reshape(16, 12).bfloat16()
    sliced = wide[:, :8]
    assert sliced.stride() == (12, 1)
    sliced_args = (
        torch.tensor([0, 3, 6, 9], device=DEVICE, dtype=torch.int64),
        sliced,
        0,
        4,
        2,
        6,
        10,
    )
    _check(sliced_args, compare_native=False)


@pytest.mark.vocab_parallel_embedding
@_GENERIC_ONLY
def test_edges():
    # Zero rows with all ids outside the empty shard write zeros.
    _check(
        _make_case(
            rows=0,
            embedding_dim=16,
            ids=[5, 6],
            org_vocab_start_index=10,
            org_vocab_end_index=20,
            added_vocab_start_index=100,
            added_vocab_end_index=110,
            seed=1,
        )
    )

    # Zero embedding dimension is a no-op (vLLM's native grid degenerates).
    args = _make_case(
        rows=4,
        embedding_dim=0,
        ids=[0, 1],
        org_vocab_start_index=0,
        org_vocab_end_index=2,
        added_vocab_start_index=10,
        added_vocab_end_index=12,
        seed=2,
    )
    actual = _check(args, compare_native=False)
    assert actual.shape == (2, 0)

    # Every output row is overwritten, including the final partial tile.
    args = _make_case(
        num_tokens=5,
        rows=9,
        embedding_dim=257,
        ids=[0, 2, 4, 100, 102],
        org_vocab_start_index=0,
        org_vocab_end_index=4,
        num_org_vocab_padding=2,
        added_vocab_start_index=100,
        added_vocab_end_index=103,
        seed=3,
    )
    actual = _check(args)
    assert actual.shape == (5, 257)

    # NaN/Inf/signed-zero payload bits are copied exactly.
    values = torch.tensor(
        [
            [
                float("nan"),
                float("inf"),
                float("-inf"),
                -0.0,
                0.0,
                1.5,
                -1.5,
                2.0,
            ]
        ],
        dtype=torch.float32,
        device=DEVICE,
    )
    ids = torch.tensor([1], dtype=torch.int32, device=DEVICE)
    args = (
        ids,
        values,
        1,
        2,
        0,
        10,
        10,
    )
    actual = _check(args)
    assert actual.view(torch.int32).cpu().tolist() == (
        values.view(torch.int32).cpu().tolist()
    )

    # Unaligned (storage-offset) contiguous tensors still copy correctly.
    rows, dim = 10, 69
    weight_buf = torch.arange(rows * dim + 1, dtype=torch.float32).to(torch.bfloat16)
    weight = weight_buf[1:].view(rows, dim).to(DEVICE)
    ids_buf = torch.tensor([-1, 0, 3, 6, 9], dtype=torch.int32, device=DEVICE)
    ids = ids_buf[1:]
    args = (ids, weight, 0, 4, 2, 6, 10)
    _check(args)


@pytest.mark.vocab_parallel_embedding
@_GENERIC_ONLY
def test_replays_changed_token_ids():
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA graph capture")
    weight = torch.randn((4, 513), device=DEVICE, dtype=torch.bfloat16)
    ids = torch.tensor([20, 21, 0, 24, 22], device=DEVICE)
    op = vocab_parallel_embedding
    args = (ids, weight, 20, 24, 0, 0, 0)
    op(*args)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = op(*args)
    ids.copy_(torch.tensor([23, 42, 20, 21, -1], device=DEVICE))
    graph.replay()

    zero = torch.zeros_like(weight[0])
    _assert_exact(
        actual,
        torch.stack((weight[3], zero, weight[0], weight[1], zero)),
    )


@pytest.mark.vocab_parallel_embedding
@_GENERIC_ONLY
def test_invalid_inputs():
    input_ids, weight, org_start, org_end, num_pad, added_start, added_end = _make_case(
        rows=12,
        embedding_dim=16,
        ids=[0, 1, 10],
        org_vocab_start_index=0,
        org_vocab_end_index=4,
        num_org_vocab_padding=2,
        added_vocab_start_index=10,
        added_vocab_end_index=12,
        seed=5,
    )
    base = dict(
        input_ids=input_ids,
        weight=weight,
        org_vocab_start_index=org_start,
        org_vocab_end_index=org_end,
        num_org_vocab_padding=num_pad,
        added_vocab_start_index=added_start,
        added_vocab_end_index=added_end,
    )
    noncontiguous_weight = torch.empty((16, 12), dtype=weight.dtype, device=DEVICE).t()
    invalid = [
        (dict(input_ids=input_ids.cpu()), NotImplementedError),
        (dict(input_ids=input_ids.to("meta")), NotImplementedError),
        (dict(input_ids=input_ids.to(torch.int16)), TypeError),
        (dict(input_ids=input_ids.to(torch.float32)), TypeError),
        (
            dict(
                input_ids=torch.tensor([0, 1, 2, 3], dtype=torch.int32, device=DEVICE)[
                    ::2
                ]
            ),
            ValueError,
        ),
        (dict(input_ids=input_ids.cpu().tolist()), TypeError),
        (dict(input_ids=None), TypeError),
        (dict(weight=weight.cpu()), ValueError),
        (dict(weight=weight.to("meta")), ValueError),
        (dict(weight=weight.to(torch.complex64)), TypeError),
        (dict(weight=weight.flatten()), ValueError),
        (dict(weight=weight.unsqueeze(0)), ValueError),
        (dict(weight=noncontiguous_weight), ValueError),
        (dict(weight=weight.cpu().tolist()), TypeError),
        (dict(weight=None), TypeError),
        (dict(org_vocab_start_index=1.0), TypeError),
        (dict(org_vocab_end_index=None), TypeError),
        (dict(num_org_vocab_padding="2"), TypeError),
        (dict(added_vocab_start_index=1.5), TypeError),
        (dict(added_vocab_end_index=[1]), TypeError),
    ]
    for overrides, error in invalid:
        params = {**base, **overrides}
        with pytest.raises(error):
            vocab_parallel_embedding(
                params["input_ids"],
                params["weight"],
                params["org_vocab_start_index"],
                params["org_vocab_end_index"],
                params["num_org_vocab_padding"],
                params["added_vocab_start_index"],
                params["added_vocab_end_index"],
            )


@pytest.mark.vocab_parallel_embedding
@_ENFLAME_OR_METAX_ONLY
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
@_ENFLAME_OR_METAX_ONLY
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
