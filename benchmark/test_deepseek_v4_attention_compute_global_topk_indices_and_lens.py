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

"""Benchmark FlagGems-vllm compute_global_topk_indices_and_lens against vLLM."""

import pytest
import torch

import flaggems_vllm

from . import base

VENDOR = flaggems_vllm.vendor_name

# Vendors whose vLLM build ships the native compute_global_topk_indices_and_lens
# implementation in vllm.models.deepseek_v4.common.ops.
VLLM_NATIVE_VENDORS = {
    "nvidia",
    "mthreads",
    "hygon",
    "thead",
    "ascend",
}

if VENDOR in VLLM_NATIVE_VENDORS:
    try:
        from vllm.models.deepseek_v4.common.ops import (
            compute_global_topk_indices_and_lens as _vllm_native_op,
        )
    except Exception:
        _vllm_native_op = None
else:
    _vllm_native_op = None


_SHAPES = [
    (5, 4, 2, 4, 64),
    (128, 32, 1, 64, 64),
    (512, 64, 2, 128, 64),
    (4096, 128, 1, 640, 64),
    (4096, 128, 4, 640, 64),
    (8192, 128, 8, 1280, 64),
]


def _get_supported_dtypes():
    return [torch.int32]


def _input_fn(shape, dtype, device):
    _ = dtype
    (
        num_tokens,
        topk,
        num_reqs,
        blocks_per_req,
        block_size,
    ) = shape
    topk_indices = torch.randint(
        -1,
        blocks_per_req * block_size,
        (num_tokens, topk),
        device=device,
        dtype=torch.int32,
    )
    token_to_req_indices = (
        torch.arange(num_tokens, device=device, dtype=torch.int32) % num_reqs
    )
    block_table = torch.arange(
        num_reqs * blocks_per_req, device=device, dtype=torch.int32
    ).view(num_reqs, blocks_per_req)
    is_valid_token = torch.ones((num_tokens,), device=device, dtype=torch.int32)
    yield (
        topk_indices,
        token_to_req_indices,
        block_table,
        block_size,
        is_valid_token,
    )


def _get_baseline_op():
    if VENDOR in VLLM_NATIVE_VENDORS and _vllm_native_op is not None:
        return _vllm_native_op
    return None


class ComputeGlobalTopkIndicesAndLensBenchmark(base.GenericBenchmarkExcluse1D):
    DEFAULT_SHAPE_DESC = "num_tokens, topk, num_reqs, blocks_per_req, block_size"

    def init_user_config(self):
        super().init_user_config()
        if self.torch_op is None:
            self.to_bench_metrics = [
                metric
                for metric in self.to_bench_metrics
                if metric not in ("latency_base", "speedup")
            ]

    def set_shapes(self, shape_file_path=None):
        _ = shape_file_path
        self.shapes = list(_SHAPES)


@pytest.mark.compute_global_topk_indices_and_lens
def test_compute_global_topk_indices_and_lens_benchmark():
    baseline_op = _get_baseline_op()

    bench = ComputeGlobalTopkIndicesAndLensBenchmark(
        input_fn=_input_fn,
        op_name="compute_global_topk_indices_and_lens",
        torch_op=baseline_op,
        gems_op=flaggems_vllm.compute_global_topk_indices_and_lens,
        dtypes=_get_supported_dtypes(),
    )

    bench.run()


class MetaxCompactIndicesBenchmark(ComputeGlobalTopkIndicesAndLensBenchmark):
    def set_shapes(self, shape_file_path=None):
        self.shapes = [
            (16, 1024, 16, 256, 64),
            (1024, 1024, 16, 256, 64),
            (1008, 1152, 16, 256, 64),
        ]


def _compact_inputs(shape, dtype, device):
    for args in _input_fn(shape, dtype, device):
        args[0][:, 1::8] = -1
        yield (*args, {"compact": True})


@pytest.mark.compute_global_topk_indices_and_lens
@pytest.mark.skipif(VENDOR != "metax", reason="MetaX compact mode")
def test_metax_compact_indices_benchmark():
    # The positional vendor interface has different output semantics.
    MetaxCompactIndicesBenchmark(
        input_fn=_compact_inputs,
        op_name="compute_global_topk_indices_and_lens",
        torch_op=None,
        gems_op=flaggems_vllm.compute_global_topk_indices_and_lens,
        dtypes=_get_supported_dtypes(),
    ).run()
