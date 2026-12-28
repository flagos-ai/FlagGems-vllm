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

"""Functional tests for the from_logits sampling-support operator."""

import numpy as np
import pytest
import torch

import flaggems_vllm
from baseline import from_logits as baseline
from flaggems_vllm import from_logits

from . import accuracy_utils as utils
from . import conftest as cfg

DEVICE = flaggems_vllm.device
NEG_INF = -float("inf")
BASIC_DTYPES = (torch.float32, torch.float16, torch.bfloat16, torch.float64)
BLOCK_BOUNDARY_VOCABS = [8, 9, 70] if cfg.QUICK_MODE else [7, 8, 9, 70, 8_193, 16_385]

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


def _allocate(logits, num_sampled_tokens, max_num_kept, rows_per_request):
    return baseline.allocate_outputs(
        logits, num_sampled_tokens, max_num_kept, rows_per_request, sentinel=True
    )


def _make_logits(vocab_size, finite_counts, dtype=torch.float32, seed=0):
    return baseline.make_logits(
        vocab_size, finite_counts, dtype=dtype, seed=seed, device=DEVICE
    )


def _assert_native_matches_torch(
    native, expected_token_ids, expected_packed_mask, expected_counts, active
):
    assert native.token_ids.shape == expected_token_ids.shape
    assert native.packed_mask.shape == expected_packed_mask.shape
    assert native.counts.shape == expected_counts.shape
    _assert_equal(native.counts, expected_counts)
    if not active.any():
        return
    _assert_equal(native.packed_mask[active], expected_packed_mask[active])
    valid = (
        torch.arange(expected_token_ids.shape[1], device=expected_token_ids.device)[
            None, :
        ]
        < expected_counts[active][:, None]
    )
    _assert_equal(native.token_ids[active][valid], expected_token_ids[active][valid])


def _assert_gems_matches_native(token_ids, packed_mask, counts, native, active):
    _assert_equal(counts, native.counts)
    if not active.any():
        return
    _assert_equal(packed_mask[active], native.packed_mask[active])
    valid = (
        torch.arange(token_ids.shape[1], device=token_ids.device)[None, :]
        < counts[active][:, None]
    )
    _assert_equal(token_ids[active][valid], native.token_ids[active][valid])


def _check(logits, cu_num_logits, num_sampled_tokens, max_num_kept, rows):
    expected_token_ids, expected_packed_mask, expected_counts, clamped = (
        baseline.torch_reference(
            logits, cu_num_logits, num_sampled_tokens, max_num_kept, rows
        )
    )
    token_ids, packed_mask, counts, _ = _allocate(
        logits, num_sampled_tokens, max_num_kept, rows
    )
    assert (
        from_logits(
            token_ids,
            packed_mask,
            counts,
            logits,
            cu_num_logits,
            num_sampled_tokens,
            logits.shape[1],
            clamped,
            rows,
        )
        is None
    )
    # All backends: FlagGems must match the torch reference.
    _assert_equal(counts, expected_counts)
    _assert_equal(token_ids, expected_token_ids)
    _assert_equal(packed_mask, expected_packed_mask)

    native_op = _native_op()
    if native_op is not None:
        native = native_op(
            logits, cu_num_logits, num_sampled_tokens, max_num_kept, rows
        )
        active = baseline.active_rows(num_sampled_tokens, rows)
        # vLLM baseline must match the torch reference and FlagGems.
        _assert_native_matches_torch(
            native,
            expected_token_ids,
            expected_packed_mask,
            expected_counts,
            active,
        )
        _assert_gems_matches_native(token_ids, packed_mask, counts, native, active)
    return token_ids, packed_mask, counts


# (vocab_size, max_num_kept, rows_per_request, num_sampled, cu_num_logits,
#  finite_counts)
_SIMPLE_CASES = [
    # single token vocabulary
    (1, 1, 1, (1,), (0, 1), (1,)),
    # small vocabulary boundaries with inactive and empty rows
    (7, 4, 1, (1, 0, 1), (0, 1, 2, 3), (7, 3, 0)),
    (8, 8, 1, (1, 1), (0, 1, 2), (8, 4)),
    # multi-block vocabulary and truncation to max_num_kept
    (70, 3, 1, (1, 1, 1), (0, 1, 2, 3), (70, 5, 1)),
    # multirow request layout with inactive slots
    (16, 2, 4, (1, 2, 4, 0), (0, 4, 8, 12, 16), (3,) * 16),
    # irregular per-request row ranges with varying active slots
    (20, 4, 2, (1, 2, 1), (0, 2, 5, 7), (3, 4, 2, 5, 1, 6, 0)),
    # large vocabulary truncation and max_num_kept clamp
    (8_193, 4_096, 1, (1, 1), (0, 1, 2), (513, 8_193)),
    # vocabularies around byte block boundaries
    *[
        (vocab, min(vocab, 512), 1, (1,), (0, 1), (min(vocab, 513),))
        for vocab in BLOCK_BOUNDARY_VOCABS
    ],
]


# Keep in sync with benchmark/test_from_logits.py performance workloads.
_BENCHMARK_CASES = [
    workload.name
    for workload in (baseline.SMALL_WORKLOADS if cfg.QUICK_MODE else baseline.WORKLOADS)
]
_CASE_ARGS = _SIMPLE_CASES + _BENCHMARK_CASES


@pytest.mark.parametrize("case_args", _CASE_ARGS)
@pytest.mark.from_logits
def test_from_logits_scenarios(case_args):
    if isinstance(case_args, str):
        _check_perf_workload(case_args)
        return
    vocab_size, max_num_kept, rows, sampled, cu_counts, finite_counts = case_args
    logits = _make_logits(vocab_size, finite_counts)
    cu_num_logits = torch.tensor(cu_counts, dtype=torch.int32, device=DEVICE)
    num_sampled_tokens = torch.tensor(sampled, dtype=torch.int32, device=DEVICE)
    _check(logits, cu_num_logits, num_sampled_tokens, max_num_kept, rows)


@pytest.mark.parametrize("dtype", BASIC_DTYPES, ids=lambda d: str(d).split(".")[-1])
@pytest.mark.from_logits
def test_from_logits_dtypes(dtype):
    if dtype == torch.bfloat16 and not flaggems_vllm.runtime.device.support_bf16:
        pytest.skip("backend does not support bfloat16")
    if dtype == torch.float64 and not getattr(
        flaggems_vllm.runtime.device, "support_fp64", True
    ):
        pytest.skip("backend does not support float64")
    values = torch.tensor(
        [
            [NEG_INF, 0.0, float("nan"), 1.5, float("inf")],
            [2.0, NEG_INF, -0.0, float("-inf"), 4.0],
        ],
        device=DEVICE,
    )
    logits = torch.full((2, 70), NEG_INF, dtype=dtype, device=DEVICE)
    logits[:, :5] = values.to(dtype)
    cu_num_logits = torch.tensor([0, 1, 2], dtype=torch.int32, device=DEVICE)
    num_sampled_tokens = torch.tensor([1, 1], dtype=torch.int32, device=DEVICE)
    _check(logits, cu_num_logits, num_sampled_tokens, 5, 1)


@pytest.mark.from_logits
def test_from_logits_edges():
    # NaN and infinities are excluded; signed zero is finite.
    logits = torch.tensor(
        [[float("nan"), float("inf"), NEG_INF, -0.0, 1.0]],
        device=DEVICE,
    )
    cu_num_logits = torch.tensor([0, 1], dtype=torch.int32, device=DEVICE)
    num_sampled_tokens = torch.tensor([1], dtype=torch.int32, device=DEVICE)
    token_ids, _, _ = _check(logits, cu_num_logits, num_sampled_tokens, 5, 1)
    assert token_ids[0, :2].cpu().tolist() == [3, 4]

    # Non-contiguous logits columns on the main (vocab_size > 8) kernel.
    raw = torch.full((2, 32), NEG_INF, device=DEVICE)
    logits = raw[:, ::2]
    logits[0, [1, 6]] = 0.0
    logits[1, [0, 3]] = 0.0
    _check(
        logits,
        torch.tensor([0, 1, 2], dtype=torch.int32, device=DEVICE),
        torch.tensor([1, 1], dtype=torch.int32, device=DEVICE),
        4,
        1,
    )

    # Padded output row strides.
    logits = _make_logits(20, (3, 2), seed=3)
    token_base = torch.full((2, 5), -99, dtype=torch.int32, device=DEVICE)
    packed_base = torch.full((2, 5), 255, dtype=torch.uint8, device=DEVICE)
    counts = torch.full((2,), -99, dtype=torch.int32, device=DEVICE)
    token_ids = token_base[:, :4]
    packed_mask = packed_base[:, :3]
    assert (
        from_logits(
            token_ids,
            packed_mask,
            counts,
            logits,
            torch.tensor([0, 1, 2], dtype=torch.int32, device=DEVICE),
            torch.tensor([1, 1], dtype=torch.int32, device=DEVICE),
            20,
            4,
            1,
        )
        is None
    )
    assert (token_base[:, 4] == -99).all()
    assert (packed_base[:, 3:] == 255).all()

    # max_num_kept == 0 still fills counts and the full bitmask.
    logits = _make_logits(20, (3, 2), seed=4)
    token_ids, packed_mask, counts, clamped = _allocate(
        logits,
        torch.tensor([1, 1], dtype=torch.int32, device=DEVICE),
        0,
        1,
    )
    assert clamped == 0
    from_logits(
        token_ids,
        packed_mask,
        counts,
        logits,
        torch.tensor([0, 1, 2], dtype=torch.int32, device=DEVICE),
        torch.tensor([1, 1], dtype=torch.int32, device=DEVICE),
        20,
        clamped,
        1,
    )
    assert counts.cpu().tolist() == [3, 2]

    # vocab_size == 0 and empty request batches.
    logits = torch.empty((2, 0), device=DEVICE)
    token_ids, packed_mask, counts, clamped = _allocate(
        logits,
        torch.tensor([1, 1], dtype=torch.int32, device=DEVICE),
        0,
        1,
    )
    from_logits(
        token_ids,
        packed_mask,
        counts,
        logits,
        torch.tensor([0, 1, 2], dtype=torch.int32, device=DEVICE),
        torch.tensor([1, 1], dtype=torch.int32, device=DEVICE),
        0,
        clamped,
        1,
    )
    assert counts.cpu().tolist() == [0, 0]

    empty_logits = torch.empty((0, 16), device=DEVICE)
    empty_tokens = torch.empty((0, 4), dtype=torch.int32, device=DEVICE)
    empty_mask = torch.empty((0, 2), dtype=torch.uint8, device=DEVICE)
    empty_counts = torch.empty((0,), dtype=torch.int32, device=DEVICE)
    from_logits(
        empty_tokens,
        empty_mask,
        empty_counts,
        empty_logits,
        torch.tensor([0], dtype=torch.int32, device=DEVICE),
        torch.empty((0,), dtype=torch.int32, device=DEVICE),
        16,
        4,
        1,
    )


@pytest.mark.from_logits
def test_from_logits_invalid_inputs():
    logits = _make_logits(16, (4, 2))
    cu_num_logits = torch.tensor([0, 1, 2], dtype=torch.int32, device=DEVICE)
    num_sampled = torch.tensor([1, 1], dtype=torch.int32, device=DEVICE)
    token_ids, packed_mask, counts, clamped = _allocate(logits, num_sampled, 4, 1)
    base = dict(
        token_ids=token_ids,
        packed_mask=packed_mask,
        counts=counts,
        logits=logits,
        cu_num_logits=cu_num_logits,
        num_sampled_tokens=num_sampled,
        vocab_size=16,
        max_num_kept=clamped,
        rows_per_request=1,
    )
    invalid = [
        (dict(logits=logits.cpu()), NotImplementedError),
        (dict(logits=logits.to("meta")), NotImplementedError),
        (dict(logits=logits.to(torch.int32)), TypeError),
        (dict(logits=logits[0]), ValueError),
        (dict(vocab_size=15), ValueError),
        (
            dict(token_ids=torch.empty((2, 3), dtype=torch.int32, device=DEVICE)),
            ValueError,
        ),
        (
            dict(packed_mask=torch.empty((2, 3), dtype=torch.uint8, device=DEVICE)),
            ValueError,
        ),
        (
            dict(counts=torch.empty((2,), dtype=torch.int64, device=DEVICE)),
            TypeError,
        ),
        (
            dict(cu_num_logits=torch.tensor([0, 2], dtype=torch.int32, device=DEVICE)),
            ValueError,
        ),
        (
            dict(
                num_sampled_tokens=torch.tensor(
                    [1, 1], dtype=torch.int64, device=DEVICE
                )
            ),
            TypeError,
        ),
        (dict(rows_per_request=0), ValueError),
        (dict(rows_per_request=-1), ValueError),
        (dict(vocab_size=-1), ValueError),
        (dict(max_num_kept=-1), ValueError),
        (dict(max_num_kept=17), ValueError),
        (dict(logits=[[0.0] * 16] * 2), TypeError),
        (dict(cu_num_logits=None), TypeError),
        (dict(num_sampled_tokens=[1, 1]), TypeError),
        (
            dict(
                cu_num_logits=torch.tensor(
                    [0, 1, 2, 3, 4], dtype=torch.int32, device=DEVICE
                )[::2]
            ),
            ValueError,
        ),
        (
            dict(
                num_sampled_tokens=torch.tensor(
                    [1, 1, 1], dtype=torch.int32, device=DEVICE
                )[::2]
            ),
            ValueError,
        ),
        (
            dict(
                token_ids=torch.empty((2, 8), dtype=torch.int32, device=DEVICE)[:, ::2]
            ),
            ValueError,
        ),
        (
            dict(
                packed_mask=torch.empty((2, 4), dtype=torch.uint8, device=DEVICE)[
                    :, ::2
                ]
            ),
            ValueError,
        ),
        (
            dict(
                token_ids=torch.empty(8, dtype=torch.int32, device=DEVICE).as_strided(
                    (2, 4), (2, 1)
                )
            ),
            ValueError,
        ),
        (
            dict(
                packed_mask=torch.empty(4, dtype=torch.uint8, device=DEVICE).as_strided(
                    (2, 2), (1, 1)
                )
            ),
            ValueError,
        ),
        (
            dict(counts=torch.empty((4,), dtype=torch.int32, device=DEVICE)[::2]),
            ValueError,
        ),
        (dict(token_ids=None), TypeError),
        (dict(packed_mask=None), TypeError),
        (dict(counts=None), TypeError),
    ]
    for overrides, error in invalid:
        params = {**base, **overrides}
        with pytest.raises(error):
            from_logits(
                params["token_ids"],
                params["packed_mask"],
                params["counts"],
                params["logits"],
                params["cu_num_logits"],
                params["num_sampled_tokens"],
                params["vocab_size"],
                params["max_num_kept"],
                params["rows_per_request"],
            )


@pytest.mark.parametrize(
    "vocab_size,max_num_kept,rows,finite_counts",
    [
        (70, 3, 1, (70, 5, 1)),
        (16, 2, 4, (3,) * 16),
        (8_193, 512, 1, (513, 8_193)),
    ],
)
@pytest.mark.from_logits
def test_from_logits_matches_vllm_native(vocab_size, max_num_kept, rows, finite_counts):
    if _native_op() is None:
        pytest.skip("requires vLLM's native SamplingMaskTensors.from_logits")
    num_reqs = len(finite_counts) // rows if rows > 1 else len(finite_counts)
    logits = _make_logits(vocab_size, finite_counts)
    cu_num_logits = torch.arange(
        0,
        num_reqs * rows + 1,
        rows if rows > 1 else 1,
        dtype=torch.int32,
        device=DEVICE,
    )
    if rows > 1:
        num_sampled = torch.tensor([1, 2, 4, 0], dtype=torch.int32, device=DEVICE)
    else:
        num_sampled = torch.ones(num_reqs, dtype=torch.int32, device=DEVICE)
    _check(logits, cu_num_logits, num_sampled, max_num_kept, rows)


def _check_perf_workload(workload_name):
    workload = baseline.PERF_CASES[workload_name]
    num_reqs = workload.num_reqs
    rows_per_request = workload.rows_per_request
    active_slots = workload.active_slots
    max_num_kept = workload.max_num_kept
    vocab_size = workload.vocab_size
    active_reqs = workload.sampled_reqs
    finite_ratio = workload.finite_ratio
    step = max(1, int(round(1.0 / finite_ratio)))
    total_logits = workload.num_logits
    logits = torch.full(
        (total_logits, vocab_size), NEG_INF, dtype=torch.float32, device=DEVICE
    )
    # Give each logits source row a distinct shifted finite support so wrong
    # source-row mapping is observable while keeping benchmark shapes unchanged.
    for source_row in range(total_logits):
        if source_row < vocab_size:
            logits[source_row, source_row::step] = 1.0

    cu_num_logits = torch.arange(
        0, total_logits + 1, active_slots, dtype=torch.int32, device=DEVICE
    )
    num_sampled_tokens = torch.zeros(num_reqs, dtype=torch.int32, device=DEVICE)
    active_indices = [(index * num_reqs) // active_reqs for index in range(active_reqs)]
    num_sampled_tokens[
        torch.tensor(active_indices, dtype=torch.int32, device=DEVICE)
    ] = active_slots

    token_ids, packed_mask, counts, clamped = _allocate(
        logits, num_sampled_tokens, max_num_kept, rows_per_request
    )
    from_logits(
        token_ids,
        packed_mask,
        counts,
        logits,
        cu_num_logits,
        num_sampled_tokens,
        vocab_size,
        clamped,
        rows_per_request,
    )
    native = None
    native_op = _native_op()
    if native_op is not None:
        native = native_op(
            logits,
            cu_num_logits,
            num_sampled_tokens,
            max_num_kept,
            rows_per_request,
        )

    mask_bytes = (vocab_size + 7) // 8
    finite_cols = {}
    token_patterns = {}
    mask_patterns = {}
    cu = cu_num_logits.tolist()
    sampled = num_sampled_tokens.tolist()
    counts_expected = []
    rows_by_offset = {}
    inactive_rows = []
    num_rows = num_reqs * rows_per_request
    for row in range(num_rows):
        req_idx, slot_idx = divmod(row, rows_per_request)
        if slot_idx >= sampled[req_idx]:
            counts_expected.append(0)
            inactive_rows.append(row)
            continue
        source_row = cu[req_idx] + slot_idx
        offset = source_row % vocab_size if vocab_size else 0
        if offset not in finite_cols:
            count = 0 if offset >= vocab_size else (vocab_size - 1 - offset) // step + 1
            finite_cols[offset] = count
            prefix_len = min(count, clamped)
            token_patterns[offset] = (
                torch.arange(prefix_len, dtype=torch.int32, device=DEVICE) * step
                + offset
            )
            padded = np.zeros(mask_bytes * 8, dtype=np.uint8)
            if offset < vocab_size:
                padded[offset:vocab_size:step] = 1
            mask_patterns[offset] = torch.from_numpy(
                np.packbits(padded, bitorder="little")
            ).to(DEVICE)
        counts_expected.append(finite_cols[offset])
        rows_by_offset.setdefault(offset, []).append(row)

    expected_counts = torch.tensor(counts_expected, dtype=torch.int32, device=DEVICE)
    _assert_equal(counts, expected_counts)
    if native is not None:
        assert tuple(native.counts.shape) == (num_rows,)
        assert tuple(native.token_ids.shape) == (num_rows, clamped)
        assert tuple(native.packed_mask.shape) == (num_rows, mask_bytes)
        _assert_equal(native.counts, expected_counts)
    for offset, rows in rows_by_offset.items():
        if not rows:
            continue
        row_tensor = torch.tensor(rows, dtype=torch.long, device=DEVICE)
        token_rows = token_ids.index_select(0, row_tensor)
        prefix = token_patterns[offset]
        mask_pattern = mask_patterns[offset].unsqueeze(0).expand(len(rows), mask_bytes)
        if prefix.numel():
            _assert_equal(
                token_rows[:, : prefix.numel()],
                prefix.unsqueeze(0).expand(len(rows), prefix.numel()),
            )
        if prefix.numel() < clamped:
            assert (token_rows[:, prefix.numel() :] == -99).all()
        _assert_equal(packed_mask.index_select(0, row_tensor), mask_pattern)
        if native is not None:
            native_tokens = native.token_ids.index_select(0, row_tensor)
            native_mask = native.packed_mask.index_select(0, row_tensor)
            if prefix.numel():
                _assert_equal(
                    native_tokens[:, : prefix.numel()],
                    prefix.unsqueeze(0).expand(len(rows), prefix.numel()),
                )
                _assert_equal(
                    native_tokens[:, : prefix.numel()],
                    token_rows[:, : prefix.numel()],
                )
            _assert_equal(native_mask, mask_pattern)
            _assert_equal(native_mask, packed_mask.index_select(0, row_tensor))
    if inactive_rows:
        row_tensor = torch.tensor(inactive_rows, dtype=torch.long, device=DEVICE)
        assert (counts.index_select(0, row_tensor) == 0).all()
        assert (token_ids.index_select(0, row_tensor) == -99).all()
        assert (packed_mask.index_select(0, row_tensor) == 255).all()
