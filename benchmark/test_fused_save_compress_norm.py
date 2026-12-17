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

 """Benchmark fused_save_compress_norm against the vendor-native baseline."""

import pytest
import torch

import flaggems_vllm
from baseline.fused_save_compress_norm import (
    ASCEND_STATE_BLOCK,
    DTYPES,
    IS_INPLACE,
    OP_NAME,
    SHAPE_TRIPLES,
    build_inputs,
    native,
)

from . import base

VENDOR = flaggems_vllm.vendor_name

# Vendors whose native implementation can be resolved by the baseline module.
VLLM_NATIVE_VENDORS = {
    "nvidia",
    "hygon",
    "metax",
    "mthreads",
    "thead",
    "ascend",
}

_SHAPES = [
    (num_tokens, num_reqs, block_nums, compress_ratio)
    for num_tokens, num_reqs, block_nums in SHAPE_TRIPLES
    for compress_ratio in (1, 2)
]


def _get_supported_dtypes():
    return list(DTYPES)


def _get_baseline_op():
    if VENDOR not in VLLM_NATIVE_VENDORS:
        return None
    op = native()
    return op if callable(op) else None


def _input_fn(shape, dtype, device):
    num_tokens, num_reqs, block_nums, compress_ratio = shape
    binding = {
        "num_tokens": int(num_tokens),
        "num_reqs": int(num_reqs),
        "block_nums": int(block_nums),
        "compress_ratio": int(compress_ratio),
    }
    if VENDOR == "ascend" and compress_ratio == 2:
        binding.update(
            {
                "capacity": ASCEND_STATE_BLOCK,
                "reserve_block_zero": True,
            }
        )
    args, _ = build_inputs(binding, dtype, device)
    yield args


class FusedSaveCompressNormBenchmark(base.GenericBenchmarkExcluse1D):
    DEFAULT_SHAPE_DESC = "num_tokens, num_reqs, block_nums, compress_ratio"
    BASELINE_METRICS = ("latency_base", "speedup")

    def init_user_config(self):
        super().init_user_config()
        if self.torch_op is None:
            self.to_bench_metrics = [
                metric
                for metric in self.to_bench_metrics
                if metric not in self.BASELINE_METRICS
            ]

    def set_shapes(self, shape_file_path=None):
        _ = shape_file_path
        self.shapes = list(_SHAPES)

    def get_latency(self, op, *args, **kwargs):
        # The operator is in-place. Give each implementation an independent
        # copy so baseline state updates cannot affect the FlagGems timing.
        isolated_args = tuple(
            value.clone() if isinstance(value, torch.Tensor) else value
            for value in args
        )
        return super().get_latency(op, *isolated_args, **kwargs)


@pytest.mark.fused_save_compress_norm
def test_fused_save_compress_norm():
    baseline_op = _get_baseline_op()

    bench = FusedSaveCompressNormBenchmark(
        input_fn=_input_fn,
        op_name=OP_NAME,
        torch_op=baseline_op,
        gems_op=flaggems_vllm.fused_save_compress_norm,
        dtypes=_get_supported_dtypes(),
        is_inplace=IS_INPLACE,
    )

    bench.run()
