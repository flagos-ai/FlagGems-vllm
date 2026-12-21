# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
"""Standard kernel-mode benchmark for fused_indexer_k_norm.

Uses base.Benchmark.get_latency, like the other operator benchmarks.
The shared framework selects the backend timer (do_bench_npu on Ascend).
G5 correctness is handled separately in
``tests/test_fused_indexer_k_norm.py``.
JSON records merge both output modes per dtype, with ``out_mode`` identifying
each detail. The summary's dtype-level speedup averages both output modes.

Run with::

    pytest -q -s benchmark/test_fused_indexer_k_norm.py --mode kernel
    pytest -q -s benchmark/test_fused_indexer_k_norm.py::test_fused_indexer_k_norm_benchmark_out_provided --mode kernel
"""

import gc
import math

import pytest
import torch

import flaggems_vllm
from baseline import fused_indexer_k_norm as workload
from benchmark import base, consts
from benchmark.conftest import TEST_RESULTS, Config
from tests.test_fused_indexer_k_norm import (
    _assert_close,
    _assert_fresh_contiguous,
    cpu_fp64_oracle,
)


def _native_slot(*args, **kwargs):
    raise RuntimeError("native slot must be resolved by get_latency")


class FusedIndexerKNormBenchmark(base.Benchmark):
    DEFAULT_SHAPE_FILES = str(workload.SHAPE_FILE)
    DEFAULT_DTYPES = workload.DTYPES
    DEFAULT_METRICS = ["latency_base", "latency", "speedup"]
    DEFAULT_SHAPE_DESC = "M, D, row_gap"

    def __init__(self, use_out_provided=False, **kwargs):
        self._use_out_provided = use_out_provided
        self._out_buffer = None
        _gems = flaggems_vllm.fused_indexer_k_norm
        if use_out_provided:

            def _gems_op(x, weight, bias, dim, eps):
                buf = self._out_buffer
                if (
                    buf is None
                    or buf.shape != x.shape
                    or buf.dtype != x.dtype
                    or buf.device != x.device
                ):
                    buf = torch.empty(x.shape, dtype=x.dtype, device=x.device)
                    self._out_buffer = buf
                return flaggems_vllm.fused_indexer_k_norm(
                    x, weight, bias, dim, eps, buf
                )

            _gems = _gems_op
        super().__init__(
            op_name=workload.OP_NAME,
            torch_op=_native_slot,
            gems_op=_gems,
            **kwargs,
        )

    def init_user_config(self):
        # Use the project's kernel benchmark mode without CUDA Graph.
        if Config.mode != consts.BenchMode.KERNEL:
            raise ValueError(
                "fused_indexer_k_norm benchmark requires --mode kernel "
                "without CUDA Graph."
            )
        super().init_user_config()
        self._native = None
        self._native_error = None
        self._misses = {}
        if "latency_base" in self.to_bench_metrics:
            self._native = workload.native()
            self._native_error = workload.NATIVE_UNAVAILABLE_REASON

    def run(self):
        super().run()
        if not Config.record_json or Config.query:
            return

        # The summary parser retains only the last record per dtype. Merge the
        # two tests' results so all out_mode-tagged details survive parsing.
        records = TEST_RESULTS.get(self.op_name, {}).get("details", [])
        merged = {}
        for record in records:
            key = (record["dtype"], record["mode"], record["level"])
            if key in merged:
                merged[key]["result"].extend(record["result"])
            else:
                merged[key] = record
        records[:] = merged.values()
        for record in records:
            misses = self._misses.get(record["dtype"])
            if misses:
                record.setdefault("native_baseline_misses", []).extend(misses)
                record["native_baseline_skip_reason"] = "; ".join(
                    dict.fromkeys(m["reason"] for m in record["native_baseline_misses"])
                )

    def get_latency(self, op, *args, **kwargs):
        if op is not _native_slot:
            return super().get_latency(op, *args, **kwargs)
        x, weight, bias, dim, eps = args
        reason = self._native_error
        if self._native is not None:
            expected = cpu_fp64_oracle(x, weight, bias, eps)
            # Preserve the padded input stride and isolate candidate storage.
            probe = torch.empty_strided(
                x.shape, x.stride(), dtype=x.dtype, device=x.device
            )
            inputs = (probe.copy_(x), weight.clone(), bias.clone())
            try:
                result = self._native(*inputs, dim, eps)
                _assert_fresh_contiguous(result, *inputs)
                _assert_close(result, expected, x.dtype)
                torch.testing.assert_close(inputs, args[:3], rtol=0, atol=0)
                latency = super().get_latency(self._native, *inputs, dim, eps)
                if not math.isfinite(latency) or latency <= 0:
                    raise ValueError(f"invalid native latency: {latency}")
                return latency
            except Exception as exc:
                reason = f"native qualification or timing: {exc!r}"
        self._misses.setdefault(str(x.dtype), []).append(
            {"shape": self.record_shapes(*args), "reason": reason}
        )
        return None

    def get_input_iter(self, dtype):
        for binding in workload.grid(self.shapes):
            args, _ = workload.build_inputs(binding, dtype, self.device)
            gc.collect()
            yield args

    def record_shapes(self, *args, **kwargs):
        x = args[0]
        rows, dim = x.shape
        binding = {"M": rows, "D": dim, "row_gap": x.stride(0) - dim}
        return {
            **binding,
            "baseline_key": workload.key_shape(binding),
            "dtype": str(x.dtype),
            "x_stride": list(x.stride()),
            "out_mode": "out_provided" if self._use_out_provided else "default",
        }


@pytest.mark.fused_indexer_k_norm
def test_fused_indexer_k_norm_benchmark():
    """Default mode: fresh output allocation per call (out=None)."""
    FusedIndexerKNormBenchmark().run()


@pytest.mark.fused_indexer_k_norm
def test_fused_indexer_k_norm_benchmark_out_provided():
    """Pre-allocated output buffer (vLLM production pattern)."""
    FusedIndexerKNormBenchmark(use_out_provided=True).run()
