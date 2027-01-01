# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Measure main Q/K on a projection with trailing index heads."""

import pytest

import flaggems_vllm
from benchmark.test_fused_minimax_m3_qknorm_rope_kv_insert import (
    OperatorWorkload,
    _benchmark,
    reference,
)
from flaggems_vllm.models import minimax_m3


class PaddedWorkload(OperatorWorkload):
    def get_input_iter(self, dtype):
        for x, weight, phase, pos in super().get_input_iter(dtype):
            padded = x.new_zeros((len(x), 10 * 128))
            padded[:, : x.size(1)].copy_(x)
            yield padded, weight, phase, pos


def _reference(padded, weight, phase, pos):
    x = padded.clone()
    x[:, :1024].copy_(reference(x[:, :1024], weight, phase, pos))
    return x


def _candidate(padded, weight, phase, pos):
    x = padded.clone()
    minimax_m3.fused_minimax_m3_qknorm_rope_kv_insert(
        x[:, :1024], weight, weight, phase, pos, 4, 2, 64, 1e-6
    )
    return x


@pytest.mark.fused_minimax_m3_qknorm_rope_kv_insert
@pytest.mark.skipif(flaggems_vllm.vendor_name != "ascend", reason="Ascend padded QKV")
def test_padded_main_qk():
    _benchmark(PaddedWorkload, _reference, _candidate).run()
