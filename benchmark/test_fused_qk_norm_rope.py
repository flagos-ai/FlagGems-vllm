# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Kernel benchmark for ``fused_qk_norm_rope`` (DeepSeek MLA in-place QKV fuse).

Delivery contract (operator test spec, section 6 — test capability build-out):

* the timed baseline is the vendor-native callable resolved by
  ``baseline.fused_qk_norm_rope.native()`` — vLLM's C++ ``fused_qk_norm_rope`` on
  NVIDIA, or the vendor plugin equivalent on other chips;
* when that callable is unavailable the benchmark keeps ``torch_op=None`` and the
  reported speedup is the ``[vs Base]`` value computed from the collected NVIDIA
  baseline (``--base-data``); a torch composition is never timed as baseline;
* bindings are taken from the same baseline module (shape x rope layout), so
  benchmark and baseline shapes cannot drift apart;
* performance is measured with ``do_bench``/wall clock only — no CUDA graph.
"""

import pytest

import flaggems_vllm
from baseline import fused_qk_norm_rope as workloads

from . import base


def _shape(binding):
    return (
        binding["tokens"],
        binding["num_heads_q"],
        binding["num_heads_k"],
        binding["num_heads_v"],
        binding["head_dim"],
        binding["rotary_dim"],
        1 if binding["is_neox"] else 0,
    )


class FusedQKNormRoPEBenchmark(base.Benchmark):
    DEFAULT_SHAPE_DESC = (
        "tokens, num_heads_q, num_heads_k, num_heads_v, head_dim, rotary_dim, "
        "is_neox"
    )

    def __init__(self):
        super().__init__(
            workloads.OP_NAME,
            workloads.native(),
            list(workloads.DTYPES),
            gems_op=flaggems_vllm.fused_qk_norm_rope,
            is_inplace=workloads.IS_INPLACE,
        )
        self._bindings = []

    def set_shapes(self, shape_file_path=None):
        _ = shape_file_path
        self._bindings = list(workloads.grid())
        self.shapes = [_shape(binding) for binding in self._bindings]

    def get_input_iter(self, dtype):
        device = flaggems_vllm.runtime.device.name
        for binding in self._bindings:
            args, kwargs = workloads.build_inputs(binding, dtype, device)
            yield (*args, kwargs)


@pytest.mark.fused_qk_norm_rope
def test_fused_qk_norm_rope():
    FusedQKNormRoPEBenchmark().run()
