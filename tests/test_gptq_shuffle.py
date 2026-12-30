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
"""Functional tests for the in-place GPTQ weight shuffle operator."""

import pytest
import torch

import flaggems_vllm
from baseline import gptq_shuffle as baseline
from flaggems_vllm import gptq_shuffle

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


def _assert_exact(actual, expected):
    utils.gems_assert_equal(actual, utils.to_reference(expected))


def _check(args, compare_native=True):
    q_weight, bit = args
    original = q_weight.clone()
    expected = baseline.torch_reference(original, bit)
    native_expected = None
    if compare_native and bit == 4 and q_weight.numel() > 0:
        native_op = _native_op()
        if native_op is not None:
            native_expected = original.clone()
            native_op(native_expected, bit)
    actual = gptq_shuffle(*args)
    assert actual is None
    _assert_exact(q_weight, expected)
    if native_expected is not None:
        _assert_exact(native_expected, expected)
        _assert_exact(q_weight, native_expected)
    return expected


def _make_case(rows, cols, bit, seed=0, device=DEVICE):
    return baseline.make_case(device=device, rows=rows, cols=cols, bit=bit, seed=seed)


_SIMPLE_CASES = [
    (1, 1, 4, 0),
    (1, 17, 4, 1),
    (7, 13, 4, 2),
    (256, 33, 4, 3),
    (3, 1, 3, 4),
    (3, 2049, 3, 15),
    (6, 17, 3, 5),
    (9, 33, 3, 6),
    (5, 19, 2, 7),
    (37, 64, 2, 8),
    (4, 17, 8, 9),
    (16, 33, 8, 10),
    (0, 17, 4, 11),
    (4, 0, 4, 12),
    (0, 0, 2, 13),
    (0, 0, 3, 14),
    (3, 2048, 3, 16),
    (6, 4097, 3, 17),
    (2050, 769, 4, 18),
    (4097, 385, 2, 19),
]

_BENCHMARK_CASES = [
    workload.name
    for workload in (baseline.SMALL_WORKLOADS if cfg.QUICK_MODE else baseline.WORKLOADS)
]


@pytest.mark.parametrize("case_args", _SIMPLE_CASES)
@pytest.mark.gptq_shuffle
def test_cases(case_args):
    rows, cols, bit, seed = case_args
    _check(_make_case(rows, cols, bit, seed))


@pytest.mark.parametrize("bit", baseline.SUPPORTED_BITS)
@pytest.mark.gptq_shuffle
def test_patterns(bit):
    rows, cols = 9, 12
    words = [
        0,
        1,
        0xFFFFFFFF,
        0x80000000,
        0x7FFFFFFF,
        0x12345678,
        0x80000001,
        0xAAAAAAAA,
        0x55555555,
        0x0F0F0F0F,
        0xF0F0F0F0,
        0x00FF00FF,
    ]
    raw = torch.tensor(words, dtype=torch.int64).to(torch.uint32).view(torch.int32)
    q_weight = raw.unsqueeze(0).repeat(rows, cols // len(words) + 1)[:, :cols]
    q_weight = q_weight.to(DEVICE).contiguous()
    _check((q_weight, bit))


@pytest.mark.parametrize("workload_name", _BENCHMARK_CASES)
@pytest.mark.gptq_shuffle
def test_workloads(workload_name):
    workload = baseline.PERF_CASES[workload_name]
    _check(baseline.make_inputs(workload, baseline.DTYPES[0], DEVICE))


@pytest.mark.gptq_shuffle
def test_edges():
    # All-zero and all-one words stay in their respective shuffled patterns.
    for bit in baseline.SUPPORTED_BITS:
        rows = 9 if bit == 3 else 6
        for fill in (0, -1):
            q_weight = torch.full((rows, 23), fill, dtype=torch.int32, device=DEVICE)
            _check((q_weight, bit))

    # Unaligned (storage-offset) contiguous tensors are shuffled in place.
    rows, cols = 12, 31
    buf = torch.arange(rows * cols + 1, dtype=torch.int32, device=DEVICE)
    q_weight = buf[1:].view(rows, cols)
    assert q_weight.storage_offset() == 1
    assert q_weight.is_contiguous()
    _check((q_weight, 4))

    # 8-bit shuffle is the identity operation.
    q_weight = torch.randint(-(2**31), 2**31, (8, 19), dtype=torch.int32, device=DEVICE)
    before = q_weight.clone()
    assert gptq_shuffle(q_weight, 8) is None
    _assert_exact(q_weight, before)


@pytest.mark.gptq_shuffle
def test_invalid_inputs():
    q_weight = torch.randint(-(2**31), 2**31, (6, 12), dtype=torch.int32, device=DEVICE)
    noncontiguous_weight = torch.empty((12, 16), dtype=torch.int32, device=DEVICE).t()
    invalid = [
        (dict(q_weight=None, bit=4), TypeError),
        (dict(q_weight=q_weight.cpu().tolist(), bit=4), TypeError),
        (dict(q_weight=q_weight.cpu(), bit=4), NotImplementedError),
        (dict(q_weight=q_weight.to("meta"), bit=4), NotImplementedError),
        (dict(q_weight=q_weight.to(torch.int64), bit=4), TypeError),
        (dict(q_weight=q_weight.to(torch.float32), bit=4), TypeError),
        (dict(q_weight=q_weight.to(torch.uint32), bit=4), TypeError),
        (dict(q_weight=q_weight.to(torch.bool), bit=4), TypeError),
        (dict(q_weight=q_weight.flatten(), bit=4), ValueError),
        (dict(q_weight=q_weight.unsqueeze(0), bit=4), ValueError),
        (dict(q_weight=noncontiguous_weight, bit=4), ValueError),
        (dict(q_weight=q_weight[:, ::2], bit=4), ValueError),
        (dict(q_weight=q_weight, bit=-1), ValueError),
        (dict(q_weight=q_weight, bit=0), ValueError),
        (dict(q_weight=q_weight, bit=1), ValueError),
        (dict(q_weight=q_weight, bit=5), ValueError),
        (dict(q_weight=q_weight, bit=16), ValueError),
        (dict(q_weight=q_weight, bit=True), ValueError),
        (dict(q_weight=q_weight, bit="4"), TypeError),
        (dict(q_weight=q_weight, bit=4.0), TypeError),
        (dict(q_weight=q_weight, bit=None), TypeError),
        (
            dict(
                q_weight=torch.zeros((4, 8), dtype=torch.int32, device=DEVICE),
                bit=3,
            ),
            ValueError,
        ),
    ]
    for overrides, error in invalid:
        params = {"q_weight": q_weight, "bit": 4, **overrides}
        with pytest.raises(error):
            gptq_shuffle(params["q_weight"], params["bit"])
