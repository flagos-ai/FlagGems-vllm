# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
"""KDA RecoverSSM verify benchmark using the repository's latency protocols."""

import pytest
import torch

import flaggems_vllm as gems
from baseline import kda_recoverssm_verify as baseline
from flaggems_vllm.runtime import torch_device_fn
from tests.test_kda_recoverssm_verify import (
    OUT_TOL,
    assert_records_match,
    records_by_request,
    reference,
)

from . import base

VENDOR = gems.vendor_name

# Vendors whose native implementation can be resolved by the baseline module.
VLLM_NATIVE_VENDORS = {
    "nvidia",
    "hygon",
    "metax",
    "mthreads",
    "thead",
    "ascend",
}


def _get_supported_dtypes():
    return list(baseline.DTYPES)


def _get_baseline_op():
    if VENDOR not in VLLM_NATIVE_VENDORS:
        return None
    try:
        op = baseline.native()
    except Exception:
        return None
    return op if callable(op) else None


class KDARecoverSSMVerifyBenchmark(base.GenericBenchmarkExcluse1D):
    DEFAULT_DTYPES = list(baseline.DTYPES)
    DEFAULT_SHAPES = [(case.name,) for case in baseline.PERF_CASES]
    DEFAULT_SHAPE_DESC = "case (baseline.PERF_CASES)"
    BASELINE_METRICS = ("latency_base", "speedup")

    def __init__(self):
        self._cases = {case.name: case for case in baseline.PERF_CASES}
        self.case = None
        self.reference_data = None
        self.dtype = None
        self.base_variant = None
        super().__init__(
            input_fn=self._input_fn,
            op_name=baseline.OP_NAME,
            torch_op=_get_baseline_op(),
            gems_op=gems.kda_recoverssm_verify,
            dtypes=_get_supported_dtypes(),
            is_inplace=baseline.IS_INPLACE,
        )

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
        self.shapes = list(self.DEFAULT_SHAPES)

    def _input_fn(self, shape, dtype, device):
        case = self._cases[shape[0]]
        self.case = case
        self.base_variant = baseline.key_shape({"case": tuple(case)})
        self.dtype = dtype
        self.reference_data = None
        inputs = baseline.build(
            case,
            dtype,
            device,
            vendor=VENDOR,
            for_native=self.torch_op is not None,
        )
        inputs["out"] = torch.empty_like(inputs["v"])
        yield (inputs,)

    def record_shapes(self, *args, **kwargs):
        return dict(
            baseline_key=baseline.key_shape({"case": tuple(self.case)}),
            case=self.case.name,
            inputs=super().record_shapes(*args, **kwargs),
        )

    def get_latency(self, op, *args, **kwargs):
        if self.reference_data is None:
            self.reference_data = reference(self.case, kwargs)
        expected, ref_corr, written = self.reference_data
        if op is self.torch_op:
            kwargs = baseline.native_inputs(kwargs)
        kwargs["out"] = torch.empty_like(kwargs["v"])
        out = op(**kwargs)
        torch_device_fn.synchronize()
        torch.testing.assert_close(
            out.to(expected.device).to(expected.dtype),
            expected,
            rtol=OUT_TOL[self.dtype],
            atol=OUT_TOL[self.dtype],
        )
        assert_records_match(
            self.case, kwargs, records_by_request(kwargs), ref_corr, written
        )
        return super().get_latency(op, *args, **kwargs)


@pytest.mark.kda_recoverssm_verify
def test_kda_recoverssm_verify():
    with pytest.MonkeyPatch.context() as patch:
        if gems.vendor_name == "ascend":
            patch.setenv("TRITON_ALL_BLOCKS_PARALLEL", "1")
        KDARecoverSSMVerifyBenchmark().run()
