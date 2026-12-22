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

"""Hygon DCU performance benchmark for causal_conv1d_fn."""

import pytest
import torch

import flaggems_vllm
from tests.test_causal_conv1d_fn import (
    BENCHMARK_PREFILL_CASES,
    causal_conv1d_fn_hygon_golden,
    make_prefill_case,
)

from . import base

pytestmark = pytest.mark.skipif(
    flaggems_vllm.vendor_name != "hygon",
    reason="causal_conv1d_fn Hygon benchmark requires Hygon DCU",
)


class CausalConv1dFnHygonBenchmark(base.GenericBenchmark):
    """Benchmark runner using explicit Hygon prefill workload definitions."""

    def set_shapes(self, shape_file_path=None):
        del shape_file_path

    def record_shapes(self, *args, **kwargs):
        del kwargs
        input_tensor, weight, _bias, conv_states, _starts = args
        return [
            list(input_tensor.shape),
            list(weight.shape),
            list(conv_states.shape),
        ]


def _prefill_input_fn(case, current_dtype, device):
    if case[4] != current_dtype:
        return
    args, kwargs, _lengths, _slots, _initial = make_prefill_case(case, device)
    yield (
        *args,
        {
            **kwargs,
            "_golden_states": args[3].clone(),
        },
    )


def _prefill_torch_op(*args, **kwargs):
    clean_kwargs = dict(kwargs)
    golden_states = clean_kwargs.pop("_golden_states")
    x, weight, bias, _conv_states, starts = args
    return causal_conv1d_fn_hygon_golden(
        x,
        weight,
        bias,
        golden_states,
        starts,
        **clean_kwargs,
    )


def _prefill_gems_op(*args, **kwargs):
    clean_kwargs = dict(kwargs)
    clean_kwargs.pop("_golden_states", None)
    return flaggems_vllm.causal_conv1d_fn(*args, **clean_kwargs)


@pytest.mark.causal_conv1d_fn
def test_causal_conv1d_fn_perf():
    bench = CausalConv1dFnHygonBenchmark(
        op_name="causal_conv1d_fn",
        torch_op=_prefill_torch_op,
        gems_op=_prefill_gems_op,
        input_fn=_prefill_input_fn,
        dtypes=[torch.bfloat16, torch.float16],
        shapes=BENCHMARK_PREFILL_CASES,
        shape_desc="input, weight, conv_state",
    )
    bench.run()
