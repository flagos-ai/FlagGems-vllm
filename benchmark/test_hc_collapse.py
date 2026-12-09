# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""MetaX vLLM wheel reference versus public FlagGems HC Collapse."""

import pytest
import torch

import flaggems_vllm as gems
from benchmark.base import Benchmark
from tests.test_hc_collapse import SHAPES, build_inputs, reference


class HCCollapseBenchmark(Benchmark):
    def set_shapes(self, shape_file_path=None):
        self.shapes = [(t, hc, h, s) for t, hc, h in SHAPES if t for s in (0, 1)]
        self.shape_desc = "T, HC, H, stride2 (0/1)"

    def get_input_iter(self, dtype):
        for t, hc, h, strided in self.shapes:
            self.base_variant = "stride2" if strided else "contiguous"
            torch.manual_seed(0)
            x, p = build_inputs((t, hc, h), bool(strided), self.device)
            expected = reference(x, p)
            torch.testing.assert_close(
                self.gems_op(x, p).cpu(), expected, atol=0.016, rtol=0.01
            )
            if self.torch_op is not None:
                torch.testing.assert_close(
                    self.torch_op(x, p).cpu(), expected, atol=0.016, rtol=0.01
                )
            yield x, p


@pytest.mark.hc_collapse
@pytest.mark.skipif(gems.vendor_name != "metax", reason="MetaX backend required")
def test_perf_hc_collapse():
    try:
        from vllm_metax.model_executor.kernels.mhc.torch import mhc_pre_apply_mix_ref
    except (ImportError, OSError) as exc:
        pytest.skip(f"vLLM-MetaX wheel reference is unavailable: {exc}")

    def native(x, p):
        return mhc_pre_apply_mix_ref(x, p.unsqueeze(-1))

    HCCollapseBenchmark(
        op_name="hc_collapse",
        torch_op=native,
        gems_op=gems.hc_collapse,
        dtypes=[torch.bfloat16],
    ).run()
