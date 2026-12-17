# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
"""HC gated mixing measured by the repository's common non-graph timers."""

import pytest

import flaggems_vllm as gems
from baseline import hc_gate_mix as baseline
from benchmark import base, conftest, consts


class HCGateMixBenchmark(base.Benchmark):
    DEFAULT_SHAPE_DESC = "N, HC, H; upstream test + synthetic decode/prefill"

    def set_more_shapes(self):
        return baseline.shape_keys()

    def init_user_config(self):
        super().init_user_config()
        if self.mode == consts.BenchMode.CUDAGRAPH:
            raise ValueError(
                "hc_gate_mix baseline measurements must not use CUDA Graph"
            )
        if not set(self.shapes) <= set(baseline.shape_keys()):
            raise ValueError("unknown workload; use baseline.hc_gate_mix.grid() shapes")

    def get_input_iter(self, dtype):
        for case in baseline.grid():
            if (case["n"], case["hc"], case["h"]) not in self.shapes:
                continue
            self.binding, self.binding_dtype = case, dtype
            args, kwargs = baseline.build_inputs(case, dtype, device=gems.device)
            yield (*args, kwargs)

    def record_shapes(self, *args, **kwargs):
        return {
            "args": super().record_shapes(*args, **kwargs),
            "config": baseline.config(self.binding, self.binding_dtype),
        }


@pytest.mark.hc_gate_mix
def test_hc_gate_mix():
    native = baseline.native()
    if native is None and conftest.Config.base_data is None:
        pytest.skip(f"{baseline.NATIVE_UNAVAILABLE_REASON}; supply --base-data")
    assert native is not gems.hc_gate_mix
    bench = HCGateMixBenchmark(
        op_name=baseline.OP_NAME,
        torch_op=native,
        gems_op=gems.hc_gate_mix,
        dtypes=baseline.DTYPES,
        is_inplace=baseline.IS_INPLACE,
    )
    bench.run()
