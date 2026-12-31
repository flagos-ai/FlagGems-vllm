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
from tests.test_fp8_einsum import (
    CUDA_AVAILABLE,
    DEFAULT_BLOCK_SHAPE,
    _make_fp8_einsum_inputs,
    vllm_fp8_einsum_reference,
)

from . import base


class FP8EinsumBenchmark(base.Benchmark):
    """Compare against vLLM using identical inputs and a preallocated output.

    Use ``--mode cudagraph`` to measure CUDA Graph replay on both sides.
    ``--level core`` and ``--shape_file`` use the repository shape loader.
    """

    DEFAULT_METRICS = base.consts.DEFAULT_METRICS[:] + ["tflops"]

    def set_more_shapes(self):
        # (b, h, r, d)
        batches = (1, 4, 8, 16, 32, 64, 128, 4096, 8192, 16384, 32768)
        hrd_groups = {
            "flash": (8, 4096, 1024),
            "pro": (16, 7168, 1024),
        }
        return [(b, h, r, d) for (h, r, d) in hrd_groups.values() for b in batches]

    def get_input_iter(self, cur_dtype):
        del cur_dtype
        device = flaggems_vllm.device
        for b, h, r, d in self.shapes:
            inputs = _make_fp8_einsum_inputs(b, h, r, d, DEFAULT_BLOCK_SHAPE, device)
            out = torch.empty((b, h, d), device=device, dtype=torch.bfloat16)
            # Compile and tune outside graph capture and latency measurements.
            if flaggems_vllm.vendor_name != "enflame" or self.torch_op is not None:
                self.torch_op(*inputs, out)
            _gems_fp8_einsum_wrapper(*inputs, out)
            torch.cuda.synchronize()
            yield (*inputs, out)

    def get_tflops(self, op, *args, **kwargs):
        x_data, _, y_data, _, _ = args
        b, h, r = x_data.shape
        d = y_data.shape[1]
        return 2.0 * b * h * r * d


def _vllm_fp8_einsum_wrapper(reference, x_data, x_scale, y_data, y_scale, out):
    """Native FP8 einsum: MATE on MUSA, vLLM DeepGEMM on Hopper."""
    reference(
        "bhr,hdr->bhd",
        (x_data, x_scale),
        (y_data, y_scale),
        out,
        recipe=(1, 128, 128),
    )
    return out


def _gems_fp8_einsum_wrapper(x_data, x_scale, y_data, y_scale, out):
    return flaggems_vllm.fp8_einsum(
        "bhr,hdr->bhd",
        x_data,
        x_scale,
        y_data,
        y_scale,
        block_size=DEFAULT_BLOCK_SHAPE,
        out=out,
    )


@pytest.mark.fp8_einsum
@pytest.mark.skipif(
    not CUDA_AVAILABLE and flaggems_vllm.vendor_name != "enflame",
    reason="requires NVIDIA Hopper with DeepGEMM or MUSA with MATE",
)
def test_perf_fp8_einsum_gems_vs_vllm():
    torch_op = None
    if flaggems_vllm.vendor_name != "enflame":
        torch_op = partial(_vllm_fp8_einsum_wrapper, vllm_fp8_einsum_reference())
    bench = FP8EinsumBenchmark(
        op_name="fp8_einsum",
        torch_op=torch_op,
        dtypes=[torch.bfloat16],
    )
    bench.set_gems(_gems_fp8_einsum_wrapper)
    bench.run()
