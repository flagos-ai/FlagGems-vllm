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
"""Functional tests for the Muse-Spark fp32 soft-cap activation."""

import pytest
import torch

import flaggems_vllm
from baseline import muse_spark_mul_tanh_soft_cap as baseline
from flaggems_vllm import muse_spark_mul_tanh_soft_cap

from . import accuracy_utils as utils
from . import conftest as cfg

DEVICE = flaggems_vllm.device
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


def _assert_close(actual, expected):
    utils.gems_assert_close(
        actual,
        utils.to_reference(expected),
        torch.float32,
        equal_nan=True,
        atol=1e-5,
        rtol=1e-5,
    )


def _check(args, compare_native=True):
    out, input_tensor, multiplier, soft_cap_temp = args
    expected = baseline.torch_reference(*args)
    original_input = input_tensor.clone()
    native_out = None
    native_op = _native_op() if compare_native else None
    if native_op is not None:
        native_out = torch.empty_like(out)
        native_op(native_out, input_tensor, multiplier, soft_cap_temp)
        torch.cuda.synchronize()
    actual = muse_spark_mul_tanh_soft_cap(*args)
    assert actual is None
    _assert_close(out, expected)
    utils.gems_assert_equal(
        input_tensor, utils.to_reference(original_input), equal_nan=True
    )
    if native_out is not None:
        _assert_close(native_out, expected)
        _assert_close(out, native_out)
    return expected


def _make_case(
    *,
    shape=(4, 17),
    dtype=baseline.DTYPES[1],
    multiplier=1.2,
    soft_cap_temp=30.0,
    seed=0,
    device=DEVICE,
    **kwargs,
):
    return baseline.make_case(
        device=device,
        shape=shape,
        dtype=dtype,
        multiplier=multiplier,
        soft_cap_temp=soft_cap_temp,
        seed=seed,
        **kwargs,
    )


_SIMPLE_SHAPES = [
    (1,),
    (17,),
    (257,),
    (1, 33),
    (4, 257),
    (2, 3, 65),
    (0, 257),
    (4, 0),
]

_BENCHMARK_CASES = [
    workload.name
    for workload in (baseline.SMALL_WORKLOADS if cfg.QUICK_MODE else baseline.WORKLOADS)
]

_SCALAR_CASES = [
    (1.0, 1.0),
    (1.2, 30.0),
    (2.0, 10.0),
    (-1.5, 2.0),
    (0.5, -3.0),
    (0.0, 5.0),
]


@pytest.mark.parametrize("shape", _SIMPLE_SHAPES)
@pytest.mark.parametrize("dtype", baseline.DTYPES, ids=_dtype_id)
@pytest.mark.muse_spark_mul_tanh_soft_cap
def test_shapes(shape, dtype):
    _check(_make_case(shape=shape, dtype=dtype, seed=shape[-1]))


@pytest.mark.parametrize("scalars", _SCALAR_CASES)
@pytest.mark.muse_spark_mul_tanh_soft_cap
def test_scalars(scalars):
    multiplier, soft_cap_temp = scalars
    _check(
        _make_case(
            shape=(5, 257),
            dtype=torch.bfloat16,
            multiplier=multiplier,
            soft_cap_temp=soft_cap_temp,
            seed=19,
        )
    )


@pytest.mark.parametrize("dtype", baseline.DTYPES, ids=_dtype_id)
@pytest.mark.muse_spark_mul_tanh_soft_cap
def test_dtypes(dtype):
    _check(_make_case(shape=(4, 257), dtype=dtype, seed=7))


@pytest.mark.muse_spark_mul_tanh_soft_cap
def test_special_values():
    values = torch.tensor(
        [
            float("nan"),
            float("inf"),
            float("-inf"),
            0.0,
            -0.0,
            1e10,
            -1e10,
            1e-20,
            -1e-20,
            30.0,
        ],
        dtype=torch.float32,
        device=DEVICE,
    ).reshape(2, 5)
    out = torch.empty_like(values)
    _check((out, values, 1.2, 30.0))

    values_bf16 = values.to(torch.bfloat16)
    out_bf16_in = torch.empty_like(values)
    _check((out_bf16_in, values_bf16, 1.2, 30.0))


@pytest.mark.muse_spark_mul_tanh_soft_cap
def test_shape_and_storage_edges():
    # Same numel with different input/out shapes is accepted.
    input_tensor = torch.randn((4, 8), dtype=torch.bfloat16, device=DEVICE)
    out = torch.empty((32,), dtype=torch.float32, device=DEVICE)
    _check((out, input_tensor, 1.2, 30.0))

    # Contiguous views with a nonzero storage offset work in place.
    rows, cols = 3, 19
    numel = rows * cols
    input_buf = torch.randn(numel + 1, dtype=torch.bfloat16, device=DEVICE)
    input_tensor = input_buf[1:].view(rows, cols)
    out_buf = torch.full((numel + 1,), float("nan"), dtype=torch.float32, device=DEVICE)
    out = out_buf[1:].view(rows, cols)
    assert input_tensor.storage_offset() == 1
    assert out.storage_offset() == 1
    _check((out, input_tensor, 1.2, 30.0))

    # In-place alias (out is input) works for float32 tensors.
    alias = torch.randn((4, 33), dtype=torch.float32, device=DEVICE)
    expected = baseline.torch_reference(alias.clone(), alias.clone(), 1.2, 30.0)
    before = alias.clone()
    assert muse_spark_mul_tanh_soft_cap(alias, alias, 1.2, 30.0) is None
    _assert_close(alias, expected)
    # Sanity: the eager reference really changed the tensor.
    assert not torch.equal(alias, before)

    # Disjoint slices of one storage are allowed and do not alias.
    shared = torch.randn(64, dtype=torch.float32, device=DEVICE)
    input_view = shared[:16]
    out_view = shared[32:48]
    expected = baseline.torch_reference(out_view, input_view.clone(), 1.2, 30.0)
    before = shared.clone()
    assert muse_spark_mul_tanh_soft_cap(out_view, input_view, 1.2, 30.0) is None
    _assert_close(out_view, expected)
    assert torch.equal(shared[:32], before[:32])
    assert torch.equal(shared[48:], before[48:])


@pytest.mark.parametrize("workload_name", _BENCHMARK_CASES)
@pytest.mark.muse_spark_mul_tanh_soft_cap
def test_workloads(workload_name):
    workload = baseline.PERF_CASES[workload_name]
    _check(baseline.make_inputs(workload, baseline.DTYPES[1], DEVICE))


@pytest.mark.muse_spark_mul_tanh_soft_cap
def test_invalid_inputs():
    out, input_tensor, multiplier, soft_cap_temp = _make_case(
        shape=(4, 17), dtype=torch.bfloat16, seed=5
    )
    noncontiguous_out = torch.empty((17, 4), dtype=torch.float32, device=DEVICE).t()
    noncontiguous_input = torch.empty((17, 4), dtype=torch.bfloat16, device=DEVICE).t()
    invalid = [
        (dict(out=None), TypeError),
        (dict(out=out.cpu().tolist()), TypeError),
        (dict(out=out.cpu()), NotImplementedError),
        (dict(out=out.to("meta")), NotImplementedError),
        (dict(out=out.to(torch.float16)), TypeError),
        (dict(out=out.to(torch.bfloat16)), TypeError),
        (dict(out=out.to(torch.int32)), TypeError),
        (dict(out=out.to(torch.bool)), TypeError),
        (dict(out=out.t()), ValueError),
        (dict(out=noncontiguous_out), ValueError),
        (
            dict(out=torch.empty((4, 16), dtype=torch.float32, device=DEVICE)),
            ValueError,
        ),
        (dict(input=None), TypeError),
        (dict(input=input_tensor.cpu().tolist()), TypeError),
        (dict(input=input_tensor.cpu()), NotImplementedError),
        (dict(input=input_tensor.to("meta")), NotImplementedError),
        (dict(input=input_tensor.to(torch.int32)), TypeError),
        (dict(input=input_tensor.to(torch.bool)), TypeError),
        (dict(input=input_tensor.t()), ValueError),
        (dict(input=noncontiguous_input), ValueError),
        (dict(soft_cap_temp=0.0), ValueError),
        (dict(soft_cap_temp=-0.0), ValueError),
        (dict(multiplier="1.2"), TypeError),
        (dict(multiplier=None), TypeError),
        (dict(multiplier=[1.2]), TypeError),
        (dict(multiplier=True), TypeError),
        (dict(soft_cap_temp="30"), TypeError),
        (dict(soft_cap_temp=None), TypeError),
        (dict(soft_cap_temp=[30]), TypeError),
        (dict(soft_cap_temp=False), TypeError),
    ]
    if getattr(flaggems_vllm.runtime.device, "support_fp64", True):
        invalid.append((dict(input=input_tensor.to(torch.float64)), TypeError))

    # Partially overlapping same-storage views must be rejected.
    overlap_f32 = torch.randn(64, dtype=torch.float32, device=DEVICE)
    invalid.append((dict(out=overlap_f32[16:48], input=overlap_f32[:32]), ValueError))
    overlap_bytes = torch.empty(256, dtype=torch.uint8, device=DEVICE)
    invalid.append(
        (
            dict(
                out=overlap_bytes[16:144].view(torch.float32),
                input=overlap_bytes[:64].view(torch.float16),
            ),
            ValueError,
        )
    )
    for overrides, error in invalid:
        params = {
            "out": out,
            "input": input_tensor,
            "multiplier": multiplier,
            "soft_cap_temp": soft_cap_temp,
            **overrides,
        }
        with pytest.raises(error):
            muse_spark_mul_tanh_soft_cap(
                params["out"],
                params["input"],
                params["multiplier"],
                params["soft_cap_temp"],
            )
