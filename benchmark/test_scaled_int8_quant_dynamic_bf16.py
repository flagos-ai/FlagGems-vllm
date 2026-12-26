# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors

import pytest
import torch

import flaggems_vllm

from . import base

SHAPES = [(1, 256), (41, 2048), (68, 6144), (451, 2304), (803, 6144), (2048, 6144)]


def _native(x):
    from vllm._custom_ops import scaled_int8_quant

    codes, scales, _ = scaled_int8_quant(x, symmetric=True)
    return codes, scales


def _make_input(shape, dtype, device):
    yield (torch.randn(shape, device=device, dtype=dtype),)


class DynamicInt8BF16Benchmark(base.GenericBenchmark):
    def set_shapes(self, shape_file_path=None):
        self.shapes = SHAPES
        self.shape_desc = "tokens, width"

    def set_more_shapes(self):
        return []


@pytest.mark.scaled_int8_quant_dynamic_bf16
@pytest.mark.skipif(flaggems_vllm.vendor_name != "metax", reason="requires MetaX")
def test_scaled_int8_quant_dynamic_bf16_benchmark():
    DynamicInt8BF16Benchmark(
        op_name="scaled_int8_quant_dynamic_bf16",
        torch_op=_native,
        gems_op=flaggems_vllm.scaled_int8_quant_dynamic_bf16,
        input_fn=_make_input,
        dtypes=[torch.bfloat16],
    ).run()
