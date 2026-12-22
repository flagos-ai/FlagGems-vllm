# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

import flaggems_vllm as gems
from baseline import dsv4_topk as workload
from baseline import topk_softplus_sqrt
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

    def get_input_iter(self, dtype):
        for args in super().get_input_iter(dtype):
            if gems.vendor_name == "nvidia" and self.torch_op is not None:
                logits, bias, scale = args
                # A clear cutoff makes exact expert-set comparison independent
                # of implementation-specific rounding near the sixth score.
                ordered = torch.linspace(
                    -2, 2, logits.shape[1], dtype=dtype, device=logits.device
                )
                check_logits = ordered.expand_as(logits).contiguous()
                check_bias = torch.zeros_like(bias)
                native_w, native_ids = self.torch_op(check_logits, check_bias, scale)
                gems_w, gems_ids = gems.dsv4_topk(check_logits, check_bias, scale)
                native_ids, native_order = native_ids.sort(dim=-1)
                gems_ids, gems_order = gems_ids.sort(dim=-1)
                torch.testing.assert_close(gems_ids, native_ids)
                torch.testing.assert_close(
                    gems_w.gather(-1, gems_order),
                    native_w.gather(-1, native_order),
                    atol=2e-5,
                    rtol=1e-4,
                )
            yield args

    def set_more_shapes(self):
        return []

    def set_shapes(self, shape_file_path=None):
        # Use the same matrix as the NVIDIA collector on every platform.
        # Platform shape files can supply unrelated default dimensions.
        self.shapes = self.DEFAULT_SHAPES
        self.shape_desc = self.DEFAULT_SHAPE_DESC


def _inputs(shape, dtype, device):
    args, _ = workload.build_inputs({"shape": shape}, dtype, device)
    yield args


def _vendor_native():
    op = topk_softplus_sqrt.native()
    if op is None:
        return None

    def run(x, bias, scale):
        w = x.new_empty((x.shape[0], 6))
        ids = torch.empty_like(w, dtype=torch.int32)
        src = torch.empty_like(ids)
        op(w, ids, src, x, True, scale, bias, None, None)
        return w, ids

    return run


def _baseline():
    unavailable = (None, "latency only (native vLLM unavailable)")
    if gems.vendor_name == "nvidia":
        op = workload.native()
        return (op, "vllm-cuda-native") if op is not None else unavailable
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
            op = _vendor_native()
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
