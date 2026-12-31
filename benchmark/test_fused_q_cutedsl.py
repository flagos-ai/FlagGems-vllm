# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Kernel benchmark for ``fused_q_cutedsl`` (DeepSeek-V3.2 fused query path).

Delivery contract (operator test spec, section 6 — test capability build-out):

* the timed baseline is the vendor-native callable resolved by
  ``baseline.fused_q_cutedsl.native()`` — vLLM's cuTe-DSL ``fused_q_cutedsl`` on
  NVIDIA (SM100 + cutlass), or the vendor plugin equivalent on other chips;
* when that callable is unavailable the benchmark keeps ``torch_op=None`` and the
  reported speedup is the ``[vs Base]`` value computed from the collected NVIDIA
  baseline (``--base-data``); a torch composition is never timed as baseline;
* bindings are taken from the same baseline module, so benchmark and baseline
  shapes cannot drift apart;
* performance is measured with ``do_bench``/wall clock only — no CUDA graph.

The candidate is a Triton port of the ``fused_q`` kernel that ships with vLLM for
this path; the upstream cuTe-DSL version needs an SM100 device plus the cutlass
Python package, so Triton is the portable implementation.
"""

import pytest

import flaggems_vllm
from baseline import fused_q_cutedsl as workloads

from . import base


def _shape(binding):
    return (
        binding["tokens"],
        binding["num_q_heads"],
        binding["num_idx_heads"] if binding["has_indexer"] else 0,
        binding["idx_rope_dim"],
        1 if binding["has_indexer"] else 0,
        1 if binding["quantize_mqa"] else 0,
        1 if binding["index_rope_interleave"] else 0,
    )


class FusedQCuTeDSLBenchmark(base.Benchmark):
    DEFAULT_SHAPE_DESC = (
        "tokens, num_q_heads, num_idx_heads, idx_rope_dim, has_indexer, "
        "quantize_mqa, index_rope_interleave"
    )

    def __init__(self):
        super().__init__(
            workloads.OP_NAME,
            workloads.native(),
            list(workloads.DTYPES),
            gems_op=flaggems_vllm.fused_q_cutedsl,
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


@pytest.mark.fused_q_cutedsl
def test_fused_q_cutedsl():
    FusedQCuTeDSLBenchmark().run()
