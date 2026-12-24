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

from functools import partial

import pytest
import torch

import flaggems_vllm
from baseline import rms_norm_dynamic_per_token_quant as workloads

from . import base

FP8_QUANT_DTYPE = workloads._fp8_quant_dtype()
QUANT_DTYPES = [torch.int8] + ([FP8_QUANT_DTYPE] if FP8_QUANT_DTYPE else [])


def _input_fn(shape, dtype, device, quant_dtype):
    binding = {
        "shape": list(shape),
        "quant_dtype": str(quant_dtype).split(".")[-1],
        "scale_ub": None if quant_dtype == torch.int8 else workloads.FP8_SCALE_UB,
    }
    args, kwargs = workloads.build_inputs(binding, dtype, device)
    yield (*args, kwargs)


class RMSNormDynamicPerTokenQuantBenchmark(base.Benchmark):
    def __init__(self, *args, input_fn, **kwargs):
        super().__init__(*args, **kwargs)
        self.input_fn = input_fn

    def get_input_iter(self, dtype):
        for shape in self.shapes:
            yield from self.input_fn(shape, dtype, self.device)

    def set_more_shapes(self):
        return []


@pytest.mark.rms_norm_dynamic_per_token_quant
@pytest.mark.parametrize("quant_dtype", QUANT_DTYPES)
def test_rms_norm_dynamic_per_token_quant_perf(quant_dtype):
    bench = RMSNormDynamicPerTokenQuantBenchmark(
        op_name="rms_norm_dynamic_per_token_quant",
        torch_op=workloads.native(),
        input_fn=partial(_input_fn, quant_dtype=quant_dtype),
        dtypes=[torch.bfloat16],
        is_inplace=True,
    )
    bench.set_gems(flaggems_vllm.rms_norm_dynamic_per_token_quant)
    bench.run()
