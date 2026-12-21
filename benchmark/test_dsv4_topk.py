# SPDX-License-Identifier: Apache-2.0
from pathlib import Path

import pytest
import torch

import flaggems_vllm as gems
from baseline import dsv4_topk as workload
from benchmark.base import GenericBenchmark


class Dsv4TopKBenchmark(GenericBenchmark):
    DEFAULT_SHAPES = workload.SHAPES
    DEFAULT_SHAPE_DESC = "tokens, experts"

    def set_metrics(self, user_desired_metrics):
        super().set_metrics(user_desired_metrics)
        if self.torch_op is None:
            self.to_bench_metrics = [
                metric
                for metric in self.to_bench_metrics
                if metric not in ("latency_base", "speedup")
            ]

    def set_more_shapes(self):
        return []

    def set_shapes(self, shape_file_path=None):
        if shape_file_path and Path(shape_file_path).is_file():
            super().set_shapes(shape_file_path)
        else:
            self.shapes = self.DEFAULT_SHAPES
            self.shape_desc = self.DEFAULT_SHAPE_DESC


def _inputs(shape, dtype, device):
    args, _ = workload.build_inputs({"shape": shape}, dtype, device)
    yield args


def _baseline():
    unavailable = (None, "latency only (native vLLM unavailable)")
    if gems.vendor_name == "ascend":
        try:
            from vllm_ascend.utils import enable_custom_op

            enable_custom_op()
            op = torch.ops._C_ascend.moe_gating_top_k_hash
        except (ImportError, OSError, AttributeError, RuntimeError):
            return unavailable
        else:

            def ascend(x, bias, scale):
                w, ids, _ = op(
                    x,
                    k=6,
                    bias=bias,
                    input_ids=None,
                    tid2eid=None,
                    k_group=1,
                    group_count=1,
                    routed_scaling_factor=scale,
                    eps=1e-20,
                    group_select_mode=0,
                    renorm=0,
                    norm_type=2,
                )
                return w, ids

            return ascend, "vllm-ascend"
    else:
        # Includes Hygon's ROCm build of _moe_C, when actually registered.
        try:
            op = workload.native()
        except (ImportError, OSError, RuntimeError):
            op = None
        if op is not None:
            return op, "vllm-native"
    return unavailable


@pytest.mark.dsv4_topk
def test_dsv4_topk_perf():
    baseline, name = _baseline()
    print(f"dsv4_topk benchmark baseline: {name}")
    Dsv4TopKBenchmark(
        input_fn=_inputs,
        op_name="dsv4_topk",
        torch_op=baseline,
        gems_op=gems.dsv4_topk,
        dtypes=(torch.float32,),
    ).run()
