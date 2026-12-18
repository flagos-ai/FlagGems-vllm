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

"""Hygon DCU performance benchmark for causal_conv1d_update."""

import pytest
import torch

import flaggems_vllm
from tests.test_causal_conv1d_update import (
    BENCHMARK_UPDATE_CASES,
    causal_conv1d_update_hygon_golden,
    make_update_case,
)

from . import base

pytestmark = pytest.mark.skipif(
    flaggems_vllm.vendor_name != "hygon",
    reason="causal_conv1d_update Hygon benchmark requires Hygon DCU",
)


class CausalConv1dUpdateHygonBenchmark(base.GenericBenchmark):
    """Benchmark runner using explicit Hygon decode workload definitions."""

    def set_shapes(self, shape_file_path=None):
        del shape_file_path

    def record_shapes(self, *args, **kwargs):
        del kwargs
        input_tensor, conv_state, weight, _bias = args
        return [
            list(input_tensor.shape),
            list(weight.shape),
            list(conv_state.shape),
        ]


def _update_input_fn(case, current_dtype, device):
    if case[5] != current_dtype:
        return
    args, kwargs, lengths, _slots = make_update_case(case, device)
    yield (
        *args,
        {
            **kwargs,
            "_golden_x": args[0].clone(),
            "_golden_state": args[1].clone(),
            "_max_query_len": max(lengths) if "query_start_loc" in kwargs else -1,
        },
    )


def _update_torch_op(*args, **kwargs):
    clean_kwargs = dict(kwargs)
    golden_x = clean_kwargs.pop("_golden_x")
    golden_state = clean_kwargs.pop("_golden_state")
    max_query_len = clean_kwargs.pop("_max_query_len")
    _x, _conv_state, weight, bias = args
    return causal_conv1d_update_hygon_golden(
        golden_x,
        golden_state,
        weight,
        bias,
        max_query_len=max_query_len,
        **clean_kwargs,
    )


def _update_gems_op(*args, **kwargs):
    clean_kwargs = dict(kwargs)
    clean_kwargs.pop("_golden_x", None)
    clean_kwargs.pop("_golden_state", None)
    clean_kwargs.pop("_max_query_len", None)
    return flaggems_vllm.causal_conv1d_update(*args, **clean_kwargs)


@pytest.mark.causal_conv1d_update
def test_causal_conv1d_update_perf():
    bench = CausalConv1dUpdateHygonBenchmark(
        op_name="causal_conv1d_update",
        torch_op=_update_torch_op,
        gems_op=_update_gems_op,
        input_fn=_update_input_fn,
        dtypes=[torch.bfloat16, torch.float16],
        shapes=BENCHMARK_UPDATE_CASES,
        shape_desc="input, weight, conv_state",
    )
    bench.run()
