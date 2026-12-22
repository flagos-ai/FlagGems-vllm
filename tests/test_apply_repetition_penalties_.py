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

"""Functional tests for the apply_repetition_penalties_ operator."""

import pytest
import torch

import flaggems_vllm
from baseline import apply_repetition_penalties_ as baseline
from flaggems_vllm import apply_repetition_penalties_

from . import accuracy_utils as utils
from . import conftest as cfg

DEVICE = flaggems_vllm.device
BASIC_DTYPES = (torch.float32, torch.float16, torch.bfloat16)
BLOCK_BOUNDARY_VOCABS = (
    [31, 33, 70]
    if cfg.QUICK_MODE
    else [17, 31, 32, 33, 127, 128, 129, 255, 257, 1023, 1025]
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


def _assert_close(actual, expected, *, dtype, equal_nan=True):
    """Exact comparison that also works with ``pytest --ref cpu``."""
    utils.gems_assert_close(
        actual,
        utils.to_reference(expected),
        dtype=dtype,
        equal_nan=equal_nan,
        rtol=0,
        atol=0,
    )


def _assert_equal(actual, expected):
    utils.gems_assert_equal(actual, utils.to_reference(expected))


def _check(logits, prompt_mask, output_mask, repetition_penalties):
    dtype = logits.dtype
    expected = baseline.torch_reference(
        logits, prompt_mask, output_mask, repetition_penalties
    )
    original = logits.clone()
    assert (
        apply_repetition_penalties_(
            logits, prompt_mask, output_mask, repetition_penalties
        )
        is None
    )
    # All backends: FlagGems must match the torch reference.
    _assert_close(logits, expected, dtype=dtype)

    native_op = _native_op()
    if native_op is not None:
        native = original.clone()
        assert native_op(native, prompt_mask, output_mask, repetition_penalties) is None
        # vLLM baseline must match the torch reference and FlagGems.
        _assert_close(native, expected, dtype=dtype)
        _assert_close(native, logits, dtype=dtype)


def _make_case(**kwargs):
    return baseline.make_case(device=DEVICE, **kwargs)


# (num_seqs, vocab_size, prompt_ratio, output_ratio, penalty)
_SIMPLE_CASES = [
    # empty batch and single-element layouts
    (0, 17, 0.0, 0.0, None),
    (1, 1, 0.0, 0.0, None),
    (1, 1, 1.0, 0.0, 1.2),
    (1, 1, 0.0, 1.0, 0.5),
    # small vocabularies and mask-mode combinations
    (3, 17, 0.5, 0.5, 1.05),
    (4, 31, 0.25, 0.0, 1.2),
    (4, 33, 0.0, 0.25, 2.0),
    (8, 70, 0.5, 0.5, None),
    (17, 1019, 0.1, 0.1, 1.05),
    # vocabularies around tile boundaries
    *[(2, vocab, 0.25, 0.25, 1.5) for vocab in BLOCK_BOUNDARY_VOCABS],
    # upstream stress shape: many sequences with a tiny vocabulary
    (1025, 17, 0.05, 0.05, None),
    # gridDim.y boundary: CUDA grid y dimension is limited to 65535
    (65536, 17, 0.05, 0.05, None),
]

# Keep in sync with benchmark/test_apply_repetition_penalties_.py workloads.
_BENCHMARK_CASES = [
    workload.name
    for workload in (baseline.SMALL_WORKLOADS if cfg.QUICK_MODE else baseline.WORKLOADS)
]
_CASE_ARGS = _SIMPLE_CASES + _BENCHMARK_CASES


@pytest.mark.parametrize("case_args", _CASE_ARGS)
@pytest.mark.apply_repetition_penalties_
def test_cases(case_args):
    if isinstance(case_args, str):
        workload = baseline.PERF_CASES[case_args]
        args = baseline.make_inputs(workload, dtype=torch.float32, device=DEVICE)
        _check(*args)
        return

    num_seqs, vocab_size, prompt_ratio, output_ratio, penalty = case_args
    args = _make_case(
        num_seqs=num_seqs,
        vocab_size=vocab_size,
        prompt_ratio=prompt_ratio,
        output_ratio=output_ratio,
        penalty=penalty,
        seed=num_seqs * 31 + vocab_size,
    )
    _check(*args)


@pytest.mark.parametrize("dtype", BASIC_DTYPES, ids=_dtype_id)
@pytest.mark.apply_repetition_penalties_
def test_dtypes(dtype):
    if dtype == torch.bfloat16 and not flaggems_vllm.runtime.device.support_bf16:
        pytest.skip("backend does not support bfloat16")

    values = torch.tensor(
        [
            [0.0, -0.0, 1.0, -1.0, 2.5, -2.5, 1e-3, -1e-3],
            [
                65504.0,
                -65504.0,
                float("nan"),
                float("inf"),
                float("-inf"),
                3.0,
                -4.0,
                0.0,
            ],
            [-0.0, 1.5, -1.5, 0.0, 2.0, -2.0, float("inf"), float("nan")],
            [7.0, -7.0, 0.0, -0.0, 1.25, -1.25, 9.0, -9.0],
        ],
        device=DEVICE,
        dtype=torch.float32,
    ).to(dtype)
    prompt_mask = torch.tensor(
        [
            [True, False, True, False, False, True, False, False],
            [True, True, False, True, False, False, False, True],
            [False, True, True, False, True, False, True, False],
            [False, False, False, True, True, True, False, True],
        ],
        dtype=torch.bool,
        device=DEVICE,
    )
    output_mask = torch.tensor(
        [
            [False, True, False, True, False, False, True, False],
            [False, True, True, False, True, False, True, False],
            [True, False, True, True, False, True, False, True],
            [True, False, False, False, True, True, True, False],
        ],
        dtype=torch.bool,
        device=DEVICE,
    )
    penalties = torch.tensor([1.0, 1.05, 1.2, 2.0], device=DEVICE).to(dtype)
    _check(values, prompt_mask, output_mask, penalties)

    # Distinct per-row penalties verify the sequence-to-penalty mapping.
    row_logits = torch.tensor(
        [
            [4.0, -4.0, 0.0, 1.0, -1.0, 8.0],
            [3.0, -3.0, 2.0, -2.0, 0.5, -0.5],
            [1.0, 2.0, 3.0, -1.0, -2.0, -3.0],
            [5.0, -5.0, 0.0, -0.0, 10.0, -10.0],
        ],
        device=DEVICE,
        dtype=torch.float32,
    ).to(dtype)
    row_prompt = torch.zeros((4, 6), dtype=torch.bool, device=DEVICE)
    row_output = torch.zeros((4, 6), dtype=torch.bool, device=DEVICE)
    row_prompt[0, [0, 2, 4]] = True
    row_output[1, [1, 3, 5]] = True
    row_prompt[2, [0, 1, 2]] = True
    row_output[2, [1, 2, 3]] = True
    row_output[3, [0, 5]] = True
    row_penalties = torch.tensor([1.0, 1.1, 1.5, 2.0], device=DEVICE).to(dtype)
    _check(row_logits, row_prompt, row_output, row_penalties)


@pytest.mark.apply_repetition_penalties_
def test_edges():
    # Empty masks must leave every logit untouched.
    logits = torch.tensor(
        [
            [float("nan"), float("inf"), float("-inf"), -0.0, 0.0, 1.5, -1.5],
            [3.0, -3.0, float("nan"), 0.0, -0.0, float("inf"), float("-inf")],
        ],
        device=DEVICE,
    )
    empty = torch.zeros_like(logits, dtype=torch.bool)
    penalties = torch.tensor([1.2, 2.0], device=DEVICE)
    _check(logits, empty, empty, penalties)

    # All prompt repeated, all output repeated, overlap, and penalty=1.0.
    logits = torch.tensor(
        [
            [4.0, -4.0, 0.0, -0.0, float("nan"), float("inf"), float("-inf")],
            [2.0, -2.0, 1.0, -1.0, 0.25, -0.25, 8.0],
        ],
        device=DEVICE,
    )
    prompt_all = torch.ones_like(logits, dtype=torch.bool)
    output_none = torch.zeros_like(logits, dtype=torch.bool)
    _check(logits.clone(), prompt_all, output_none, penalties)
    _check(logits.clone(), output_none, prompt_all, penalties)
    _check(logits.clone(), prompt_all, prompt_all, penalties)

    prompt_only = torch.zeros_like(logits, dtype=torch.bool)
    output_only = torch.zeros_like(logits, dtype=torch.bool)
    prompt_only[0, [0, 1, 2, 3, 4, 5, 6]] = True
    output_only[1, [0, 1, 2, 3, 4, 5, 6]] = True
    _check(logits.clone(), prompt_only, output_only, penalties)
    _check(
        logits.clone(),
        prompt_only,
        output_only,
        torch.ones((2,), device=DEVICE),
    )

    # Penalty=1.0 repeated positions remain numerically unchanged.
    scaled = logits.clone()
    one_penalties = torch.ones((2,), device=DEVICE)
    expected = baseline.torch_reference(scaled, prompt_all, output_none, one_penalties)
    original = scaled.clone()
    assert (
        apply_repetition_penalties_(scaled, prompt_all, output_none, one_penalties)
        is None
    )
    _assert_close(scaled, expected, dtype=scaled.dtype)
    _assert_close(expected, original, dtype=original.dtype, equal_nan=True)

    # Masks and penalties must not be mutated.
    masks_before = (prompt_only.clone(), output_only.clone())
    penalties_before = penalties.clone()
    case_logits = logits.clone()
    _check(case_logits, prompt_only, output_only, penalties)
    _assert_equal(prompt_only, masks_before[0])
    _assert_equal(output_only, masks_before[1])
    _assert_close(penalties, penalties_before, dtype=penalties.dtype)

    # Empty sequence count and empty vocabulary are no-ops.
    empty_logits = torch.empty((0, 17), device=DEVICE)
    empty_masks = torch.empty((0, 17), dtype=torch.bool, device=DEVICE)
    empty_penalties = torch.empty((0,), device=DEVICE)
    assert (
        apply_repetition_penalties_(
            empty_logits, empty_masks, empty_masks, empty_penalties
        )
        is None
    )
    zero_vocab = torch.empty((2, 0), device=DEVICE)
    zero_masks = torch.empty((2, 0), dtype=torch.bool, device=DEVICE)
    zero_penalties = torch.tensor([1.2, 1.5], device=DEVICE)
    assert (
        apply_repetition_penalties_(zero_vocab, zero_masks, zero_masks, zero_penalties)
        is None
    )


@pytest.mark.apply_repetition_penalties_
def test_invalid_inputs():
    logits = torch.randn((2, 16), device=DEVICE)
    prompt_mask = torch.zeros((2, 16), dtype=torch.bool, device=DEVICE)
    output_mask = torch.zeros_like(prompt_mask)
    penalties = torch.ones((2,), dtype=logits.dtype, device=DEVICE)
    base = dict(
        logits=logits,
        prompt_mask=prompt_mask,
        output_mask=output_mask,
        repetition_penalties=penalties,
    )
    noncontiguous_masks = torch.zeros((16, 2), dtype=torch.bool, device=DEVICE).t()
    invalid = [
        (dict(logits=logits.cpu()), NotImplementedError),
        (dict(logits=logits.to("meta")), NotImplementedError),
        (dict(logits=logits.to(torch.int32)), TypeError),
        (dict(logits=logits.to(torch.float64)), TypeError),
        (dict(logits=logits.t()), ValueError),
        (dict(logits=logits.flatten()), ValueError),
        (dict(logits=logits[0]), ValueError),
        (dict(logits=[[0.0] * 16, [0.0] * 16]), TypeError),
        (dict(logits=None), TypeError),
        (dict(prompt_mask=prompt_mask.int()), TypeError),
        (dict(prompt_mask=prompt_mask.float()), TypeError),
        (dict(prompt_mask=prompt_mask[:1]), ValueError),
        (dict(prompt_mask=prompt_mask.unsqueeze(0)), ValueError),
        (dict(prompt_mask=prompt_mask.cpu()), ValueError),
        (dict(prompt_mask=noncontiguous_masks), ValueError),
        (dict(prompt_mask=[[False] * 16] * 2), TypeError),
        (dict(prompt_mask=None), TypeError),
        (dict(output_mask=output_mask.int()), TypeError),
        (dict(output_mask=output_mask[:1]), ValueError),
        (dict(output_mask=output_mask.cpu()), ValueError),
        (dict(output_mask=noncontiguous_masks), ValueError),
        (dict(output_mask=None), TypeError),
        (
            dict(
                repetition_penalties=torch.ones(2, dtype=torch.float64, device=DEVICE)
            ),
            TypeError,
        ),
        (
            dict(repetition_penalties=torch.ones(3, dtype=logits.dtype, device=DEVICE)),
            ValueError,
        ),
        (
            dict(
                repetition_penalties=torch.ones(
                    (2, 1), dtype=logits.dtype, device=DEVICE
                )
            ),
            ValueError,
        ),
        (
            dict(
                repetition_penalties=torch.ones(4, dtype=logits.dtype, device=DEVICE)[
                    ::2
                ]
            ),
            ValueError,
        ),
        (dict(repetition_penalties=penalties.cpu()), ValueError),
        (dict(repetition_penalties=[1.0, 1.0]), TypeError),
        (dict(repetition_penalties=None), TypeError),
    ]
    for overrides, error in invalid:
        params = {**base, **overrides}
        with pytest.raises(error):
            apply_repetition_penalties_(
                params["logits"],
                params["prompt_mask"],
                params["output_mask"],
                params["repetition_penalties"],
            )
