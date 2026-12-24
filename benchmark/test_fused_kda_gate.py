# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
"""Standalone KDA gate benchmark using the installed vLLM baseline."""

from functools import partial
from pathlib import Path

import pytest
import torch

import flaggems_vllm
from flaggems_vllm import fused_kda_gate

from . import base


class FusedKdaGateBenchmark(base.Benchmark):
    DEFAULT_SHAPE_FILES = str(Path(__file__).with_name("core_shapes.yaml"))

    def get_input_iter(self, dtype):
        for T, H, D in self.shapes:
            torch.manual_seed(42)
            g = torch.randn(T, H * D).to(device=self.device, dtype=dtype)
            A = (torch.randn(H) * 0.5).to(self.device)
            bias = (torch.randn(H * D) * 0.1).to(self.device)
            yield g, A, D, bias


@pytest.mark.fused_kda_gate
def test_fused_kda_gate():
    if flaggems_vllm.vendor_name == "ascend":
        baseline = pytest.importorskip("vllm_ascend.ops.triton.kda.kda").fused_kda_gate

        safe_gate = False  # The native Ascend standalone gate exposes softplus.
    else:
        baseline = pytest.importorskip(
            "vllm.models.glm5next.nvidia.ops.third_party.kda.kernels"
        ).fused_kda_gate

        safe_gate = True
        baseline = partial(baseline, safe_gate=True)
    bench = FusedKdaGateBenchmark(
        op_name="fused_kda_gate",
        torch_op=baseline,
        gems_op=partial(fused_kda_gate, safe_gate=safe_gate),
        dtypes=[torch.bfloat16],
    )
    bench.run()
