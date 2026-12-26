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

import pytest
import torch

import flaggems_vllm as gems

from . import base


def _torch_split_projection(x, fn, out, sq, splits):
    """Compute both caller-owned outputs on the benchmark device."""
    m, k = x.shape
    a = x.float().view(m, splits, k // splits).transpose(0, 1)
    b = fn.view(24, splits, k // splits).permute(1, 2, 0)
    torch.bmm(a, b, out=out)
    torch.sum(a.square(), dim=-1, out=sq)


class MhcPrenormBenchmark(base.Benchmark):
    def set_shapes(self, shape_file_path=None):
        self.shapes = [
            (16, 7168, 16),
            (272, 28672, 64),
            (512, 28672, 16),
            (528, 28672, 16),
            (1024, 7168, 16),
            (1024, 28672, 16),
        ]
        self.shape_desc = "tokens, hidden width, K splits"

    def record_shapes(self, *args, **kwargs):
        # Keep reference-only runs separate from vendor measurements.
        return super().record_shapes(*args, baseline=self.torch_op.__name__, **kwargs)

    def get_input_iter(self, dtype):
        for m, k, s in self.shapes:
            x = torch.randn(m, k, dtype=dtype, device=self.device)
            fn = torch.randn(24, k, dtype=torch.float32, device=self.device) * 0.01
            out = torch.empty(s, m, 24, dtype=torch.float32, device=self.device)
            sq = torch.empty(s, m, dtype=torch.float32, device=self.device)
            yield x, fn, out, sq, s


@pytest.mark.mhc_prenorm_gemm
@pytest.mark.skipif(gems.vendor_name != "metax", reason="MetaX only")
def test_mhc_prenorm_gemm():
    try:
        from vllm_metax.utils.deep_gemm import tf32_hc_prenorm_gemm as reference
    except ModuleNotFoundError as exc:
        if exc.name not in (
            "vllm_metax",
            "vllm_metax.utils",
            "vllm_metax.utils.deep_gemm",
        ):
            raise
        reference = _torch_split_projection
    bench = MhcPrenormBenchmark(
        op_name="mhc_prenorm_gemm",
        torch_op=reference,
        gems_op=gems.mhc_prenorm_gemm,
        dtypes=[torch.bfloat16],
        is_inplace=True,
    )
    bench.strict_vendor_baseline = True
    bench.run()
