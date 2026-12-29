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
"""Functional tests for the ngram_compute_n_gram_ids operator."""

import pytest
import torch

import flaggems_vllm
from baseline import ngram_compute_n_gram_ids as baseline
from flaggems_vllm import ngram_compute_n_gram_ids

from . import accuracy_utils as utils
from . import conftest as cfg

DEVICE = flaggems_vllm.device

_NATIVE_OP = None
_NATIVE_RESOLVED = False


def _native_op():
    global _NATIVE_OP, _NATIVE_RESOLVED
    if not _NATIVE_RESOLVED:
        _NATIVE_OP = baseline.usable_native(DEVICE)
        _NATIVE_RESOLVED = True
    return _NATIVE_OP


def _assert_equal(actual, expected):
    utils.gems_assert_equal(actual, utils.to_reference(expected))


def _check(args):
    initial_out = args[-1].clone()
    source_snapshots = [tensor.clone() for tensor in args[2:9]]
    expected = baseline.torch_reference(*args)

    assert ngram_compute_n_gram_ids(*args) is None
    # All backends: FlagGems must match the torch reference.
    _assert_equal(args[-1], expected)
    for tensor, snapshot in zip(args[2:9], source_snapshots):
        _assert_equal(tensor, snapshot)

    native_op = _native_op()
    if native_op is not None:
        native_out = initial_out.clone()
        native_args = (*args[:-1], native_out)
        assert native_op(*native_args) is None
        # vLLM baseline must match the torch reference and FlagGems.
        _assert_equal(native_out, expected)
        _assert_equal(native_out, args[-1])
        for tensor, snapshot in zip(args[2:9], source_snapshots):
            _assert_equal(tensor, snapshot)


def _make_case(
    *,
    ne_n,
    ne_k,
    qsl,
    table,
    row_indices,
    column_starts,
    vocab_size=17,
    mod_base=101,
    weights=None,
    mods=None,
    sizes=None,
    token_num=None,
    out=None,
):
    if weights is None and mods is None and sizes is None:
        weights, mods, sizes = baseline.embedder_tables(
            ne_n, ne_k, vocab_size, mod_base
        )
    return baseline.make_case(
        ne_n=ne_n,
        ne_k=ne_k,
        weights=weights,
        mods=mods,
        exclusive_ne_embedder_size_sums=sizes,
        exclusive_req_len_sums=qsl,
        ne_token_table=table,
        row_indices=row_indices,
        column_starts=column_starts,
        n_gram_ids=out,
        token_num=token_num,
        device=DEVICE,
    )


# Keep in sync with benchmark/test_ngram_compute_n_gram_ids.py workloads.
_BENCHMARK_CASES = [
    workload.name
    for workload in (baseline.SMALL_WORKLOADS if cfg.QUICK_MODE else baseline.WORKLOADS)
]


@pytest.mark.parametrize("workload_name", _BENCHMARK_CASES)
@pytest.mark.ngram_compute_n_gram_ids
def test_workloads(workload_name):
    workload = baseline.PERF_CASES[workload_name]
    _check(baseline.make_inputs(workload, baseline.DTYPES[0], DEVICE))


@pytest.mark.ngram_compute_n_gram_ids
def test_ragged_semantics():
    # Row 0 has full context; row 2 starts at column 1 with a negative current
    # token followed by tokens whose backward walk stops at that negative entry.
    _check(
        _make_case(
            ne_n=3,
            ne_k=2,
            qsl=[0, 3, 6],
            table=[
                [1, 2, 3, 4, 5, -1],
                [-1, -1, -1, -1, -1, -1],
                [6, -7, 8, 9, 10, 11],
            ],
            row_indices=[0, 2],
            column_starts=[2, 1],
        )
    )

    # Row boundary breaks the walk even when the token table has earlier data.
    _check(
        _make_case(
            ne_n=4,
            ne_k=2,
            qsl=[0, 3],
            table=[
                [91, 92, 93, 94, 95],
                [1, 2, 3, -1, -1],
                [-1, -1, -1, -1, -1],
            ],
            row_indices=[1],
            column_starts=[0],
        )
    )

    # Empty requests duplicate prefix-sum boundaries; row_indices is permuted
    # and the token table has extra row padding on the right.
    _check(
        _make_case(
            ne_n=3,
            ne_k=2,
            qsl=[0, 0, 2, 2, 5],
            table=[
                [1, 2, 3, 4, -1, -1, -1],
                [-1, -1, 10, 11, 12, -1, -1],
                [-1, -1, -1, -1, -1, -1, -1],
                [-1, -1, -1, -1, -1, -1, -1],
            ],
            row_indices=[2, 0, 3, 1],
            column_starts=[2, 2, 2, 2],
        )
    )

    # Nonzero qsl start/end leaves rows outside every request range untouched.
    out = torch.full((6, 4), baseline.OUTPUT_SENTINEL, dtype=torch.int32, device=DEVICE)
    _check(
        _make_case(
            ne_n=3,
            ne_k=2,
            qsl=[1, 4],
            table=[[1, 2, 3, 4, 5, -1]],
            row_indices=[0],
            column_starts=[2],
            token_num=6,
            out=out,
        )
    )

    # EOS-like negative tokens inside the context stop the walk early.
    _check(
        _make_case(
            ne_n=5,
            ne_k=2,
            qsl=[0, 2],
            table=[[2, -3, 4, 5, -1]],
            row_indices=[0],
            column_starts=[2],
        )
    )


@pytest.mark.ngram_compute_n_gram_ids
def test_uint64_overflow_and_negative_weights():
    # 99999 * 100000 exceeds 2^32; the kernel must use the same uint64
    # multiply/modulo arithmetic as the CUDA kernel.
    weights = torch.tensor([[[1, 100_000]]], dtype=torch.int32)
    mods = torch.tensor([[2_147_483_647]], dtype=torch.int32)
    sizes = torch.tensor([0, 2_147_483_647], dtype=torch.int32)
    _check(
        _make_case(
            ne_n=2,
            ne_k=1,
            qsl=[0, 2],
            table=[[99_999, 99_998, -1]],
            row_indices=[0],
            column_starts=[0],
            weights=weights,
            mods=mods,
            sizes=sizes,
        )
    )

    # Negative int32 weights are converted to uint64 (sign-extended) exactly
    # like the native C++ casts; the exclusive-size offset is also arbitrary.
    weights = torch.tensor([[[-5, 123_456_789]]], dtype=torch.int32)
    mods = torch.tensor([[97]], dtype=torch.int32)
    sizes = torch.tensor([0, 1_000_000_007], dtype=torch.int32)
    _check(
        _make_case(
            ne_n=2,
            ne_k=1,
            qsl=[0, 3],
            table=[[3, 4, 5, -1]],
            row_indices=[0],
            column_starts=[0],
            weights=weights,
            mods=mods,
            sizes=sizes,
        )
    )


@pytest.mark.ngram_compute_n_gram_ids
def test_numeric_modulo_edges():
    # Unreduced token and positive weight larger than the modulus.
    _check(
        _make_case(
            ne_n=2,
            ne_k=1,
            qsl=[0, 2],
            table=[[100, -1]],
            row_indices=[0],
            column_starts=[0],
            weights=torch.tensor([[[123_456_789, 1]]], dtype=torch.int32),
            mods=torch.tensor([[97]], dtype=torch.int32),
            sizes=torch.tensor([0, 1_000_000], dtype=torch.int32),
        )
    )

    # Full int32 operands with the largest positive modulus.
    _check(
        _make_case(
            ne_n=2,
            ne_k=1,
            qsl=[0, 1],
            table=[[2_147_483_646, -1]],
            row_indices=[0],
            column_starts=[0],
            weights=torch.tensor([[[2_147_483_646, 1]]], dtype=torch.int32),
            mods=torch.tensor([[2_147_483_647]], dtype=torch.int32),
            sizes=torch.tensor([0, 2_147_483_647], dtype=torch.int32),
        )
    )

    # INT32_MIN weight is a valid sign-extended uint64 weight.
    _check(
        _make_case(
            ne_n=2,
            ne_k=1,
            qsl=[0, 1],
            table=[[3, -1]],
            row_indices=[0],
            column_starts=[0],
            weights=torch.tensor([[[-2_147_483_648, 1]]], dtype=torch.int32),
            mods=torch.tensor([[97]], dtype=torch.int32),
            sizes=torch.tensor([0, 1_000_000], dtype=torch.int32),
        )
    )

    # A request that overruns its row follows the flat-table reference/native
    # contract and continues into the next row.
    _check(
        _make_case(
            ne_n=3,
            ne_k=2,
            qsl=[0, 2],
            table=[[1, 2, 3, 4], [5, 6, 7, 8]],
            row_indices=[0],
            column_starts=[3],
        )
    )


@pytest.mark.ngram_compute_n_gram_ids
def test_zero_config_and_empty_batches():
    # ne_n == 1 -> no configurations, output has zero columns.
    _check(
        _make_case(
            ne_n=1,
            ne_k=2,
            qsl=[0, 2],
            table=[[1, 2, -1]],
            row_indices=[0],
            column_starts=[0],
        )
    )

    # ne_k == 0 -> no configurations, output has zero columns.
    _check(
        _make_case(
            ne_n=3,
            ne_k=0,
            qsl=[0, 2],
            table=[[1, 2, -1]],
            row_indices=[0],
            column_starts=[0],
        )
    )

    # batch_size == 0 is an early return leaving every output sentinel.
    weights, mods, sizes = baseline.embedder_tables(3, 2, 17, 101)
    out = torch.full((3, 4), baseline.OUTPUT_SENTINEL, dtype=torch.int32, device=DEVICE)
    _check(
        _make_case(
            ne_n=3,
            ne_k=2,
            qsl=[0],
            table=torch.empty((0, 4), dtype=torch.int32, device=DEVICE),
            row_indices=torch.empty((0,), dtype=torch.int64, device=DEVICE),
            column_starts=torch.empty((0,), dtype=torch.int32, device=DEVICE),
            weights=weights,
            mods=mods,
            sizes=sizes,
            out=out,
        )
    )

    # Empty token table columns/rows with zero tokens.
    out0 = torch.empty((0, 4), dtype=torch.int32, device=DEVICE)
    _check(
        _make_case(
            ne_n=3,
            ne_k=2,
            qsl=[0, 0],
            table=torch.empty((1, 0), dtype=torch.int32, device=DEVICE),
            row_indices=[0],
            column_starts=[0],
            weights=weights,
            mods=mods,
            sizes=sizes,
            out=out0,
        )
    )


@pytest.mark.ngram_compute_n_gram_ids
def test_invalid_inputs():
    weights, mods, sizes = baseline.embedder_tables(3, 2, 17, 101)
    table = torch.tensor([[1, 2, 3, 4]], dtype=torch.int32, device=DEVICE)
    qsl = torch.tensor([0, 2], dtype=torch.int32, device=DEVICE)
    row_indices = torch.tensor([0], dtype=torch.int64, device=DEVICE)
    column_starts = torch.tensor([0], dtype=torch.int32, device=DEVICE)
    out = torch.zeros((2, 4), dtype=torch.int32, device=DEVICE)
    base = dict(
        ne_n=3,
        ne_k=2,
        ne_weights=weights.to(DEVICE),
        ne_mods=mods.to(DEVICE),
        exclusive_ne_embedder_size_sums=sizes.to(DEVICE),
        exclusive_req_len_sums=qsl,
        ne_token_table=table,
        row_indices=row_indices,
        column_starts=column_starts,
        n_gram_ids=out,
    )
    w = base["ne_weights"]
    m = base["ne_mods"]
    es = base["exclusive_ne_embedder_size_sums"]
    noncontig_table = torch.zeros((4, 2), dtype=torch.int32, device=DEVICE).t()
    noncontig_out = torch.zeros((4, 2), dtype=torch.int32, device=DEVICE).t()
    invalid = [
        (dict(ne_n=3.0), TypeError),
        (dict(ne_n=None), TypeError),
        (dict(ne_n=0), ValueError),
        (dict(ne_n=-1), ValueError),
        (dict(ne_k=2.0), TypeError),
        (dict(ne_k=-1), ValueError),
        (dict(ne_weights=w.cpu()), NotImplementedError),
        (dict(ne_weights=w.to("meta")), NotImplementedError),
        (dict(ne_weights=w.to(torch.int64)), TypeError),
        (dict(ne_weights=w.reshape(2, 6)), ValueError),
        (dict(ne_weights=w.reshape(1, 2, 2, 3)), ValueError),
        (dict(ne_weights=w.transpose(0, 1)), ValueError),
        (dict(ne_weights=None), TypeError),
        (dict(ne_mods=m.cpu()), ValueError),
        (dict(ne_mods=m.to(torch.int64)), TypeError),
        (dict(ne_mods=m.reshape(4)), ValueError),
        (dict(ne_mods=m.reshape(1, 2, 2)), ValueError),
        (dict(ne_mods=m[:, ::2]), ValueError),
        (dict(ne_mods=None), TypeError),
        (dict(ne_mods=torch.zeros_like(m)), ValueError),
        (dict(ne_mods=torch.full_like(m, -5)), ValueError),
        (dict(exclusive_ne_embedder_size_sums=es.cpu()), ValueError),
        (
            dict(exclusive_ne_embedder_size_sums=es.to(torch.int64)),
            TypeError,
        ),
        (
            dict(exclusive_ne_embedder_size_sums=es[:4]),
            ValueError,
        ),
        (
            dict(exclusive_ne_embedder_size_sums=es.unsqueeze(0)),
            ValueError,
        ),
        (dict(exclusive_ne_embedder_size_sums=None), TypeError),
        (dict(exclusive_req_len_sums=qsl.cpu()), ValueError),
        (dict(exclusive_req_len_sums=qsl.to(torch.int64)), TypeError),
        (dict(exclusive_req_len_sums=qsl[:1]), ValueError),
        (
            dict(
                exclusive_req_len_sums=torch.empty(0, dtype=torch.int32, device=DEVICE)
            ),
            ValueError,
        ),
        (dict(exclusive_req_len_sums=qsl.unsqueeze(0)), ValueError),
        (dict(exclusive_req_len_sums=None), TypeError),
        (dict(ne_token_table=table.cpu()), ValueError),
        (dict(ne_token_table=table.to(torch.int64)), TypeError),
        (dict(ne_token_table=table.flatten()), ValueError),
        (dict(ne_token_table=noncontig_table), ValueError),
        (dict(ne_token_table=None), TypeError),
        (dict(row_indices=row_indices.cpu()), ValueError),
        (dict(row_indices=row_indices.to(torch.int32)), TypeError),
        (dict(row_indices=row_indices.tolist()), TypeError),
        (
            dict(row_indices=torch.tensor([[0]], dtype=torch.int64, device=DEVICE)),
            ValueError,
        ),
        (
            dict(row_indices=torch.tensor([0, 1], dtype=torch.int64, device=DEVICE)),
            ValueError,
        ),
        (dict(row_indices=None), TypeError),
        (dict(column_starts=column_starts.cpu()), ValueError),
        (dict(column_starts=column_starts.to(torch.int64)), TypeError),
        (dict(column_starts=column_starts.tolist()), TypeError),
        (
            dict(column_starts=torch.tensor([[0]], dtype=torch.int32, device=DEVICE)),
            ValueError,
        ),
        (
            dict(column_starts=torch.tensor([0, 1], dtype=torch.int32, device=DEVICE)),
            ValueError,
        ),
        (dict(column_starts=None), TypeError),
        (dict(n_gram_ids=out.cpu()), ValueError),
        (dict(n_gram_ids=out.to(torch.int64)), TypeError),
        (dict(n_gram_ids=out.flatten()), ValueError),
        (dict(n_gram_ids=noncontig_out), ValueError),
        (
            dict(n_gram_ids=torch.zeros((2, 3), dtype=torch.int32, device=DEVICE)),
            ValueError,
        ),
        (dict(n_gram_ids=None), TypeError),
    ]
    for overrides, error in invalid:
        params = {**base, **overrides}
        with pytest.raises(error):
            ngram_compute_n_gram_ids(
                params["ne_n"],
                params["ne_k"],
                params["ne_weights"],
                params["ne_mods"],
                params["exclusive_ne_embedder_size_sums"],
                params["exclusive_req_len_sums"],
                params["ne_token_table"],
                params["row_indices"],
                params["column_starts"],
                params["n_gram_ids"],
            )
