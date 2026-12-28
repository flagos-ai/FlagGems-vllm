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

"""Functional tests for the gather_block_tables operator."""

import pytest
import torch

import flaggems_vllm
from baseline import gather_block_tables as baseline
from flaggems_vllm import gather_block_tables
from flaggems_vllm.runtime import torch_device_fn

DEVICE = flaggems_vllm.device


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
# A case is the tuple
# (widths, max_reqs, idx_mapping, num_blocks, num_reqs_padded,
#  sliding_window_reach, block_sizes, num_computed_tokens, idx_dtype).
def _make_case(case_args):
    return baseline.make_case(case_args, DEVICE)


def _reference(case):
    return baseline.torch_reference(*case)


def _call(case):
    args, _, _ = case
    assert gather_block_tables(*args) is None


_NATIVE_OP = None
_NATIVE_RESOLVED = False


def _native_op():
    global _NATIVE_OP, _NATIVE_RESOLVED
    if not _NATIVE_RESOLVED:
        _NATIVE_OP = baseline.usable_native(DEVICE)
        _NATIVE_RESOLVED = True
    return _NATIVE_OP


def _native_reference(case):
    """Run vLLM's native BlockTables.gather_block_tables on fresh outputs."""
    native_op = _native_op()
    if native_op is None:
        return None
    args, sources, outputs = case
    (
        idx_mapping,
        src_ptrs,
        dst_ptrs,
        strides,
        blocks,
        num_reqs_padded,
        reach,
        sizes,
        computed,
        hint,
    ) = args
    if computed is not None and not baseline.native_supports_sliding_window():
        return None
    native_outputs = [tensor.clone() for tensor in outputs]
    if native_outputs:
        native_dst_ptrs = torch.tensor(
            [tensor.data_ptr() for tensor in native_outputs],
            dtype=torch.uint64,
            device=torch.device(DEVICE),
        )
    else:
        native_dst_ptrs = dst_ptrs
    keepalive = (tuple(sources), tuple(native_outputs))
    returned = native_op(
        idx_mapping,
        src_ptrs,
        native_dst_ptrs,
        strides,
        blocks,
        num_reqs_padded,
        reach,
        sizes,
        computed,
        hint,
        keepalive,
    )
    torch_device_fn.synchronize()
    return native_outputs, returned


def _check(case, native=False):
    expected = _reference(case)
    native_result = _native_reference(case) if native else None
    _call(case)
    _, _, outputs = case
    for actual, exp in zip(outputs, expected):
        torch.testing.assert_close(actual.cpu(), exp, rtol=0, atol=0)
    if native_result is not None:
        native_outputs, returned = native_result
        assert len(returned) == len(expected)
        num_reqs_padded = case[0][5]
        for actual, exp, table in zip(native_outputs, expected, returned):
            torch.testing.assert_close(actual.cpu(), exp, rtol=0, atol=0)
            assert table.shape == (num_reqs_padded, actual.shape[1])
            if table.numel() > 0:
                assert table.data_ptr() == actual.data_ptr()


# ---------------------------------------------------------------------------
# Layout cases
# ---------------------------------------------------------------------------
_CASES = [
    # Single group: active rows copy only num_blocks entries; trailing entries
    # and padded rows are preserved/zeroed per kernel semantics.
    (
        (4,),
        4,
        [2, 0],
        [[3, 1, 4, 2]],
        3,
        (0,),
        (16,),
        None,
        torch.int32,
    ),
    # Multi-group with different widths and int64 idx_mapping.
    (
        (5, 3, 7),
        4,
        [3, 1, 0],
        [[3, 1, 4, 2], [2, 0, 3, 1], [5, 2, 7, 0]],
        4,
        (0, 0, 0),
        (16, 8, 32),
        None,
        torch.int64,
    ),
    # Sliding window masking with per-group reach/block size and a reach=0 group.
    (
        (12, 12, 12),
        4,
        [0, 2],
        [[12, 12, 12, 12]] * 3,
        3,
        (0, 31, 8),
        (16, 16, 32),
        [145, 0, 120, 0],
        torch.int32,
    ),
    # num_null exceeding num_blocks zeros only the written prefix; trailing
    # destinations stay untouched.
    (
        (12,),
        4,
        [1],
        [[3, 6, 2, 0]],
        2,
        (31,),
        (16,),
        [0, 145, 0, 0],
        torch.int64,
    ),
    # reach/first_pos clamping and non-sliding reach=0 group when computed
    # tokens are provided.
    (
        (9, 9),
        3,
        [2],
        [[9, 4, 5], [9, 4, 5]],
        1,
        (16, 0),
        (8, 8),
        [0, 0, 3],
        torch.int32,
    ),
    # Sliding-window args present but num_computed_tokens is None: verbatim copy.
    (
        (10,),
        3,
        [2, 0],
        [[5, 4, 6]],
        3,
        (31,),
        (16,),
        None,
        torch.int64,
    ),
]


@pytest.mark.parametrize("case_args", _CASES)
@pytest.mark.gather_block_tables
def test_cases(case_args):
    _check(_make_case(case_args), native=True)


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------
@pytest.mark.gather_block_tables
def test_edges():
    # Empty active batch: every padded row is zeroed.
    _check(
        _make_case(
            (
                (6,),
                3,
                [],
                [[2, 1, 0]],
                2,
                (0,),
                (16,),
                None,
                torch.int32,
            )
        ),
        native=True,
    )
    # Zero padded rows is an early no-op.
    _check(
        _make_case(
            (
                (6,),
                3,
                [1, 0],
                [[1, 2, 0]],
                0,
                (0,),
                (16,),
                None,
                torch.int32,
            )
        ),
        native=True,
    )
    # Zero KV-cache groups is a no-op.
    _check(
        _make_case(
            (
                (),
                0,
                [],
                [],
                2,
                (),
                (),
                None,
                torch.int32,
            )
        ),
        native=True,
    )


# ---------------------------------------------------------------------------
# Launcher cache and sliding-window flag
# ---------------------------------------------------------------------------
@pytest.mark.gather_block_tables
def test_launcher_cache_reuse_and_mask_switch():
    # Two distinct batches with the same shape/scalar key exercise the cached
    # CompiledLauncher hit path.
    _check(
        _make_case(
            (
                (6,),
                3,
                [0, 1],
                [[3, 2, 1]],
                2,
                (0,),
                (16,),
                None,
                torch.int32,
            )
        )
    )
    _check(
        _make_case(
            (
                (6,),
                3,
                [1, 2],
                [[1, 3, 2]],
                2,
                (0,),
                (16,),
                None,
                torch.int32,
            )
        )
    )
    # The same shape/scalar key with masking enabled and disabled must select
    # different compiled kernels.
    _check(
        _make_case(
            (
                (6,),
                3,
                [1, 2],
                [[1, 3, 2]],
                2,
                (16,),
                (16,),
                [0, 40, 80],
                torch.int32,
            )
        )
    )
    _check(
        _make_case(
            (
                (6,),
                3,
                [1, 2],
                [[1, 3, 2]],
                2,
                (16,),
                (16,),
                None,
                torch.int32,
            )
        )
    )


@pytest.mark.gather_block_tables
def test_has_sliding_window_groups_false_disables_mask():
    args, _, outputs = _make_case(
        (
            (6,),
            3,
            [0, 1],
            [[3, 2, 1]],
            2,
            (16,),
            (16,),
            [48, 48, 48],
            torch.int32,
        )
    )
    assert gather_block_tables(*args, False) is None
    expected = _reference(
        _make_case(
            (
                (6,),
                3,
                [0, 1],
                [[3, 2, 1]],
                2,
                (16,),
                (16,),
                None,
                torch.int32,
            )
        )
    )
    for actual, exp in zip(outputs, expected):
        torch.testing.assert_close(actual.cpu(), exp, rtol=0, atol=0)


# ---------------------------------------------------------------------------
# Invalid inputs
# ---------------------------------------------------------------------------
@pytest.mark.gather_block_tables
def test_invalid_inputs():
    device = torch.device(DEVICE)
    args, _, _ = _make_case(
        (
            (4, 4),
            3,
            [0, 1],
            [[2, 1, 0], [3, 1, 2]],
            2,
            (0, 0),
            (16, 16),
            None,
            torch.int32,
        )
    )
    (
        idx,
        src_ptrs,
        dst_ptrs,
        strides,
        blocks,
        padded,
        reach,
        sizes,
        computed,
        hint,
    ) = args
    invalid = [
        ((0,), dict(idx_mapping=idx.cpu()), NotImplementedError),
        ((0,), dict(idx_mapping=idx.to("meta")), NotImplementedError),
        ((0,), dict(idx_mapping=[[0, 1]]), TypeError),
        (
            (0,),
            dict(idx_mapping=torch.zeros((2,), dtype=torch.float32, device=device)),
            TypeError,
        ),
        (
            (0,),
            dict(
                idx_mapping=torch.tensor([0, 1, 2], dtype=torch.int32, device=device)[
                    ::2
                ]
            ),
            ValueError,
        ),
        ((1,), dict(src_block_table_ptrs=src_ptrs.to(torch.int64)), TypeError),
        ((1,), dict(src_block_table_ptrs=src_ptrs[:1]), ValueError),
        ((1,), dict(dst_block_table_ptrs=dst_ptrs.to(torch.int64)), TypeError),
        ((1,), dict(dst_block_table_ptrs=dst_ptrs[:1]), ValueError),
        ((1,), dict(dst_block_table_ptrs=dst_ptrs.cpu()), ValueError),
        ((3,), dict(block_table_strides=strides.to(torch.int32)), TypeError),
        ((3,), dict(block_table_strides=strides[:1]), ValueError),
        ((4,), dict(num_blocks=blocks.to(torch.int64)), TypeError),
        (
            (4,),
            dict(num_blocks=torch.zeros((2, 4, 1), dtype=torch.int32, device=device)),
            TypeError,
        ),
        (
            (4,),
            dict(num_blocks=torch.zeros((1, 3), dtype=torch.int32, device=device)),
            ValueError,
        ),
        (
            (4,),
            dict(num_blocks=torch.zeros((2, 0), dtype=torch.int32, device=device)),
            ValueError,
        ),
        (
            (4,),
            dict(num_blocks=torch.zeros((2, 1), dtype=torch.int32, device=device)),
            ValueError,
        ),
        (
            (4,),
            dict(
                num_blocks=torch.zeros((2, 6), dtype=torch.int32, device=device)[:, ::2]
            ),
            ValueError,
        ),
        (
            (4,),
            dict(
                num_blocks=torch.zeros(8, dtype=torch.int32, device=device).as_strided(
                    (2, 4), (2, 1)
                )
            ),
            ValueError,
        ),
        ((5,), dict(num_reqs_padded=-1), ValueError),
        ((5,), dict(num_reqs_padded=2.0), TypeError),
        ((6,), dict(sliding_window_reach=reach.to(torch.int64)), TypeError),
        ((6,), dict(sliding_window_reach=reach[:1]), ValueError),
        ((7,), dict(block_sizes=sizes.to(torch.int64)), TypeError),
        ((7,), dict(block_sizes=sizes[:1]), ValueError),
        (
            (9,),
            dict(num_computed_tokens=torch.zeros(1, dtype=torch.int32, device=device)),
            ValueError,
        ),
        (
            (9,),
            dict(
                num_computed_tokens=torch.zeros(3, dtype=torch.int32, device=device)[
                    ::2
                ]
            ),
            ValueError,
        ),
        (
            (9,),
            dict(num_computed_tokens=torch.zeros(3, dtype=torch.int64, device=device)),
            TypeError,
        ),
        (
            (9,),
            dict(
                num_computed_tokens=torch.zeros(
                    3, dtype=torch.int32, device=device
                ).cpu()
            ),
            ValueError,
        ),
        ((9,), dict(max_num_blocks_hint=-1), ValueError),
    ]
    for index, overrides, error in invalid:
        params = {
            "idx_mapping": idx,
            "src_block_table_ptrs": src_ptrs,
            "dst_block_table_ptrs": dst_ptrs,
            "block_table_strides": strides,
            "num_blocks": blocks,
            "num_reqs_padded": padded,
            "sliding_window_reach": reach,
            "block_sizes": sizes,
            "num_computed_tokens": computed,
            "max_num_blocks_hint": hint,
        }
        params.update(overrides)
        with pytest.raises(error):
            gather_block_tables(
                params["idx_mapping"],
                params["src_block_table_ptrs"],
                params["dst_block_table_ptrs"],
                params["block_table_strides"],
                params["num_blocks"],
                params["num_reqs_padded"],
                params["sliding_window_reach"],
                params["block_sizes"],
                params["num_computed_tokens"],
                params["max_num_blocks_hint"],
            )
