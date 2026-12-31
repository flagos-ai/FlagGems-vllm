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

import flaggems_vllm
from tests.compressor_cases import (
    PRODUCTION_CASES,
    ascendc_norm_rope_dtype,
    ascendc_th_inputs,
    make_inputs,
)
from tests.test_compressor import (
    _paged_check_full_compressor,
    _paged_full_compressor_case,
    _paged_full_to_device,
    _paged_public_call,
)

from . import base

try:
    import vllm_ascend.utils as vllm_ascend_utils

    HAS_VLLM_ASCEND = True
except ImportError:
    vllm_ascend_utils = None
    HAS_VLLM_ASCEND = False


def _input_fn(case_name, dtype, device):
    inputs = make_inputs(
        case_name,
        device=device,
        seed=42,
        norm_rope_dtype=ascendc_norm_rope_dtype(),
    )
    yield (inputs,)


class CompressorBenchmark(base.GenericBenchmark):
    def get_latency(self, op, *args, **kwargs):
        # Prepare the TH reference outside the timed region. Keep Gems in BSH.
        if op is self.torch_op:
            kwargs = ascendc_th_inputs(kwargs)
        return super().get_latency(op, *args, **kwargs)

    def record_shapes(self, *args, **kwargs):
        shapes = super().record_shapes(*args, **kwargs)
        if kwargs["x"].ndim == 3:
            shapes["layout"] = "AscendC TH vs FlagGems BSH"
        return shapes

    def set_shapes(self, shape_file_path=None):
        # Each "shape" is a production case name; the concrete layout comes
        # from the shared case registry (see tests/compressor_cases.py).
        self.shapes = list(PRODUCTION_CASES)
        self.shape_desc = "case(B,S,T,H,D,R,C)"

    def set_more_shapes(self):
        return []


@pytest.mark.compressor
@pytest.mark.skipif(
    flaggems_vllm.vendor_name != "enflame"
    and (not HAS_VLLM_ASCEND or flaggems_vllm.vendor_name != "ascend"),
    reason="compressor benchmark needs the ascend vendor and the vllm-ascend AscendC baseline",
)
def test_compressor():
    if flaggems_vllm.vendor_name == "enflame":
        # enflame has no vllm-ascend AscendC baseline; measure FlagGems latency only.
        baseline = None
    else:
        if not vllm_ascend_utils.enable_custom_op():
            pytest.skip("vllm-ascend custom operators are unavailable")
        baseline = torch.ops._C_ascend.compressor

    bench = CompressorBenchmark(
        op_name="compressor",
        input_fn=_input_fn,
        torch_op=baseline,
        dtypes=[torch.bfloat16],
    )
    bench.set_gems(flaggems_vllm.compressor)
    bench.run()


class PagedCompressorBenchmark(base.Benchmark):
    DEFAULT_METRICS = ["latency"]

    def set_shapes(self, shape_file_path=None):
        self.shapes = [(4, 128), (4, 512), (128, 512)]
        self.shape_desc = "compression ratio, head dimension"

    def get_input_iter(self, dtype):
        for ratio, dim in self.shapes:
            args = _paged_full_to_device(
                _paged_full_compressor_case(ratio=ratio, dim=dim, dtype=dtype)
            )
            _paged_check_full_compressor(args)
            # Each call overwrites the same slots with identical values.
            yield (args,)


@pytest.mark.compressor
@pytest.mark.skipif(
    flaggems_vllm.vendor_name != "ascend", reason="Requires Ascend paged Compressor"
)
def test_paged_compressor_perf():
    # The legacy AscendC interface cannot consume this explicit metadata.
    PagedCompressorBenchmark(
        op_name="compressor",
        gems_op=lambda args: _paged_public_call(*args),
        torch_op=None,
        dtypes=[torch.bfloat16],
    ).run()
