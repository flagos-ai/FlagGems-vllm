# SPDX-License-Identifier: Apache-2.0
from pathlib import Path

import pytest
import torch

import flaggems_vllm as gems
from baseline import dsv4_topk as workload
from benchmark.base import (
    GenericBenchmark,
    _vendor_native_unavailable,
    _vendor_signature_mismatch,
)


class Dsv4TopKBenchmark(GenericBenchmark):
    DEFAULT_SHAPES = workload.SHAPES
    DEFAULT_SHAPE_DESC = "tokens, experts"

    def __init__(self, *, native_baseline, native_name, **kwargs):
        super().__init__(torch_op=_torch_reference, **kwargs)
        self.native_baseline = native_baseline
        self.native_name = native_name
        self.baseline_source = "torch-reference"

    def get_input_iter(self, dtype):
        for args in super().get_input_iter(dtype):
            self.torch_op = _torch_reference
            self.baseline_source = "torch-reference"
            if self.native_baseline is not None:
                try:
                    self.native_baseline(*args)
                    gems.runtime.torch_device_fn.synchronize()
                except (
                    AttributeError,
                    NotImplementedError,
                    RuntimeError,
                    TypeError,
                ) as exc:
                    if not (
                        _vendor_native_unavailable(exc)
                        or _vendor_signature_mismatch(exc)
                    ):
                        raise
                    print(
                        f"dsv4_topk native unavailable for {tuple(args[0].shape)}: {exc}"
                    )
                else:
                    self.torch_op = self.native_baseline
                    self.baseline_source = self.native_name
            print(
                f"dsv4_topk shape={tuple(args[0].shape)} source={self.baseline_source}"
            )
            yield args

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


def _torch_reference(x, bias, scale):
    raw = torch.nn.functional.softplus(x).sqrt()
    ids = (raw + bias).argsort(dim=-1, descending=True, stable=True)[..., :6]
    weights = raw.gather(1, ids)
    return weights * (scale / weights.sum(1, keepdim=True)), ids.to(torch.int32)


def _baseline():
    if gems.vendor_name == "ascend":
        try:
            from vllm_ascend.utils import enable_custom_op

            enable_custom_op()
            op = torch.ops._C_ascend.moe_gating_top_k_hash
        except (ImportError, OSError, AttributeError, RuntimeError):
            pass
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
    return None, "torch-reference"


@pytest.mark.dsv4_topk
def test_dsv4_topk_perf():
    baseline, name = _baseline()
    print(f"dsv4_topk benchmark baseline: {name}")
    Dsv4TopKBenchmark(
        input_fn=_inputs,
        op_name="dsv4_topk",
        native_baseline=baseline,
        native_name=name,
        gems_op=gems.dsv4_topk,
        dtypes=(torch.float32,),
    ).run()
