# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors

import pytest
import torch

import flaggems_vllm

from . import base


def _separate_ops(gate_up):
    from vllm._custom_ops import scaled_int8_quant

    gate, up = gate_up.chunk(2, dim=1)
    activated = flaggems_vllm.silu_and_mul(gate, up)
    codes, scales, _ = scaled_int8_quant(activated, symmetric=True)
    return codes, scales


def _input_fn(shape, dtype, device):
    rows, width = shape
    yield (torch.randn((rows, 2 * width), dtype=dtype, device=device),)


class SiluAndMulInt8Benchmark(base.GenericBenchmark):
    def set_more_shapes(self):
        return []


@pytest.mark.silu_and_mul_dynamic_int8_quant
@pytest.mark.skipif(
    flaggems_vllm.vendor_name not in ("metax", "enflame"),
    reason="requires MetaX",
)
def test_silu_and_mul_dynamic_int8_quant_perf():
    benchmark = SiluAndMulInt8Benchmark(
        op_name="silu_and_mul_dynamic_int8_quant",
        torch_op=_separate_ops,
        gems_op=flaggems_vllm.silu_and_mul_dynamic_int8_quant,
        input_fn=_input_fn,
        dtypes=[torch.bfloat16],
    )
    benchmark.run()
