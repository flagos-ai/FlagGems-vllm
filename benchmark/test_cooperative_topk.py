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

from . import base

OP_NAME = "cooperative_topk"


def _make_inputs(rows, width, k, dtype, device):
    """Stride-aligned layout identical to the benchmark's input iterator."""
    stride = (width + 3) // 4 * 4
    logits = torch.randn(rows, stride, dtype=dtype, device=device)[:, :width]
    lengths = torch.full((rows,), width, dtype=torch.int32, device=device)
    output = torch.empty(rows, k, dtype=torch.int32, device=device)
    workspace = torch.empty(rows * 16384, dtype=torch.uint8, device=device)
    return logits, lengths, output, workspace, k, width


def _vllm_native_available():
    if flaggems_vllm.vendor_name != "nvidia":
        return False
    if not torch.cuda.is_available():
        return False
    major, _ = torch.cuda.get_device_capability()
    if major < 9 or major == 12:
        # vLLM cooperative_topk requires SM90+ and excludes SM12x.
        return False
    try:
        import vllm._custom_ops  # noqa: F401 - loads torch.ops._C
    except (ImportError, OSError):
        return False
    return hasattr(torch.ops, "_C") and hasattr(torch.ops._C, OP_NAME)


def _get_baseline_op():
    """vLLM's CUDA kernel as the NVIDIA-native baseline, else None.

    A registered op can still fail to launch (build mismatch, missing
    symbols), so probe it once with the smallest benchmarked shape; a failure
    means "no usable native baseline" and the harness falls back to the
    recorded H800 baseline from ``--base-data``.
    """
    if not _vllm_native_available():
        return None
    ref = getattr(torch.ops._C, OP_NAME)
    try:
        ref(*_make_inputs(1, 127, 512, torch.float32, flaggems_vllm.device))
        flaggems_vllm.runtime.torch_device_fn.synchronize()
    except Exception:
        return None
    return ref


class CooperativeTopKBenchmark(base.Benchmark):
    BASELINE_METRICS = ("latency_base", "speedup")

    DEFAULT_SHAPE_DESC = "rows, width, k"
    DEFAULT_SHAPES = [
        (1, 127, 512),
        (4, 4097, 512),
        (16, 16383, 1024),
        (16, 16384, 1024),
        (16, 16385, 1024),
        (4, 65539, 2048),
        (1, 262144, 512),
        (64, 262144, 2048),
        (1, 1048576, 1024),
    ]

    def __init__(self):
        super().__init__(
            OP_NAME,
            _get_baseline_op(),
            gems_op=flaggems_vllm.cooperative_topk,
            dtypes=[torch.float32],
        )
        if self.torch_op is None:
            # No usable native baseline: report the FlagGems-vllm latency only;
            # --base-data still adds the normalized vs-base speedup.
            self.metrics = [
                metric for metric in self.metrics if metric not in self.BASELINE_METRICS
            ]
            self.to_bench_metrics = self.metrics

    def set_more_shapes(self):
        return [
            (rows, width, k)
            for rows in (1, 4, 16, 64)
            for width in (4096, 8192, 8193, 16384, 16385, 65536, 262144, 1048576)
            for k in (512, 1024, 2048)
        ] + [(17, 16384, 1024)]

    def get_input_iter(self, dtype):
        for rows, width, k in self.shapes:
            yield _make_inputs(rows, width, k, dtype, self.device)


@pytest.mark.cooperative_topk
@pytest.mark.skipif(
    (
        flaggems_vllm.device not in ("cuda", "musa", "npu")
        and flaggems_vllm.vendor_name != "enflame"
    )
    or not flaggems_vllm.runtime.torch_device_fn.is_available(),
    reason="CUDA, MUSA or NPU device required",
)
def test_cooperative_topk_perf():
    CooperativeTopKBenchmark().run()
