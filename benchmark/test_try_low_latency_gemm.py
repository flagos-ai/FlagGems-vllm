# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Performance tests for ``try_low_latency_gemm`` against vLLM 0.32.

Four reports are recorded under distinct op names so they are never aggregated
into one operator score:

* ``try_low_latency_gemm`` -- the official score: our op against vLLM 0.32's
  public ``try_low_latency_gemm``. Shapes, weight shapes and token counts come
  from its SM90 (H100/H200) projection table, so every point is a case vLLM
  serves. They are recorded under ``benchmark/core_shapes.yaml``. The public
  function rebuilds its dispatch plan on every call.
* ``try_low_latency_gemm_vs_vllm_plan`` -- the same vLLM kernels through the
  production path: build each ``(N, K)`` plan once and reuse it via
  ``_run_plan``. Device time matches the public call; this row documents that
  the comparison is kernel-vs-kernel and does not depend on host dispatch.
* ``try_low_latency_gemm_vs_linear`` -- ``F.linear``, the dense fallback this
  interface replaces (vLLM's ``default_unquantized_gemm`` for the default
  ``linear_backend=auto``).
* ``try_low_latency_gemm_residual`` -- ``torch.addmm(residual, x, weight.t())``,
  the beta-add path vLLM 0.32 actually runs for the routed-expert up projection.
  Its SM90 table defines no residual configs, so the low-latency residual path
  returns ``None`` on H100 and our residual support is an extension there.

The benchmark harness times with ``triton.testing.do_bench`` (median, L2
flushed between calls), so the numbers are device time per call.

vLLM ships no Hygon build of this operator (``_low_latency_table()`` is
``None`` there), so the BW1000 backend is timed on its own and compared with
``optest/data``'s vLLM 0.32 H800 recording through the same
``vs_base = (base_ms / gems_ms) / factor`` ruler as the other Hygon
benchmarks.
"""

import json
import os

import pytest
import torch

import flaggems_vllm

from . import base, consts
from .conftest import Config


def _is_hygon():
    return flaggems_vllm.vendor_name == "hygon" and torch.cuda.is_available()


_DEFAULT_HYGON_BASE_DATA = "/home/zhangbin/optest/data/op_vllm_perf_baseline.json"


def _ensure_hygon_base_data():
    """Load the optest vLLM H800 recording so ``vs Base`` is always available."""
    if Config.base_data is not None:
        return
    path = os.environ.get("FLAGGEMS_LLG_BASE_DATA", _DEFAULT_HYGON_BASE_DATA)
    if os.path.isfile(path):
        with open(path, "r") as f:
            Config.base_data = json.load(f)
        print(f"[base-data] 已加载基线 {path}（等效性能对比）")


def addmm_baseline(x, weight, residual):
    """vLLM's residual fallback when no low-latency residual kernel is installed."""
    return torch.addmm(residual, x, weight.t())


def vllm_module():
    """Import vLLM 0.32's Kimi-K3 low-latency module, skipping when absent."""
    return base.import_vllm_benchmark_baseline(
        "vllm.models.kimi_k3.nvidia.low_latency_gemm"
    )


def vllm_precomputed_plan_op(module):
    """vLLM's production dispatch: build each ``(N, K)`` plan once and reuse it."""
    table = module._low_latency_table()
    plans = {}

    def run(x, weight):
        key = (weight.shape[0], weight.shape[1])
        plan = plans.get(key)
        if plan is None:
            spec = table.get(key) if table is not None else None
            if spec is None:
                return None
            plan = module._build_plan(spec)
            plans[key] = plan
        return module._run_plan(plan, x, weight)

    return run


class LowLatencyGemmBenchmark(base.Benchmark):
    DEFAULT_METRICS = consts.DEFAULT_METRICS[:]
    DEFAULT_SHAPE_DESC = "M, N, K"

    def get_input_iter(self, dtype):
        for m, n, k in self.shapes:
            x = torch.randn(m, k, dtype=torch.bfloat16, device=self.device)
            weight = torch.randn(n, k, dtype=torch.bfloat16, device=self.device)
            yield x, weight


class LowLatencyGemmResidualBenchmark(LowLatencyGemmBenchmark):
    def get_input_iter(self, dtype):
        for m, n, k in self.shapes:
            x = torch.randn(m, k, dtype=torch.bfloat16, device=self.device)
            weight = torch.randn(n, k, dtype=torch.bfloat16, device=self.device)
            residual = torch.randn(m, n, dtype=torch.bfloat16, device=self.device)
            yield x, weight, residual


@pytest.mark.try_low_latency_gemm
def test_perf_try_low_latency_gemm():
    """Official score: vLLM 0.32 on NVIDIA, latency-only elsewhere."""
    torch_op = None
    if not _is_hygon():
        module = vllm_module()
        torch_op = module.try_low_latency_gemm
    bench = LowLatencyGemmBenchmark(
        op_name="try_low_latency_gemm",
        torch_op=torch_op,
        gems_op=flaggems_vllm.try_low_latency_gemm,
        dtypes=[torch.bfloat16],
    )
    bench.run()


@pytest.mark.try_low_latency_gemm
@pytest.mark.skipif(
    not _is_hygon(),
    reason="Hygon-only: equivalent performance vs the optest vLLM H800 record",
)
def test_perf_try_low_latency_gemm_hygon_vs_base():
    """Cross-chip equivalent score for the BW1000 specialization.

    ``optest/data/op_vllm_perf_baseline.json`` holds the native vLLM 0.32.0
    latency on the reference H800 plus the per-chip ``_scaling_factors``. The
    harness prints ``vs_base = (base_ms / gems_ms) / factor`` with ``factor``
    the BW1000/H800 bandwidth ratio of the record's bottleneck resource
    (``mem`` for every shape here), i.e. the same ruler as the other Hygon
    benchmarks. Override the file with ``FLAGGEMS_LLG_BASE_DATA``.
    """
    _ensure_hygon_base_data()
    bench = LowLatencyGemmBenchmark(
        op_name="try_low_latency_gemm",
        torch_op=None,
        gems_op=flaggems_vllm.try_low_latency_gemm,
        dtypes=[torch.bfloat16],
    )
    bench.run()


@pytest.mark.try_low_latency_gemm
def test_perf_try_low_latency_gemm_vs_vllm_plan():
    """vLLM's production path: one precomputed plan per (N, K), reused."""
    module = vllm_module()
    if module._low_latency_table() is None:
        pytest.skip("installed vLLM has no low-latency table on this device")
    bench = LowLatencyGemmBenchmark(
        op_name="try_low_latency_gemm_vs_vllm_plan",
        torch_op=vllm_precomputed_plan_op(module),
        gems_op=flaggems_vllm.try_low_latency_gemm,
        dtypes=[torch.bfloat16],
    )
    bench.run()


@pytest.mark.try_low_latency_gemm
def test_perf_try_low_latency_gemm_vs_linear():
    bench = LowLatencyGemmBenchmark(
        op_name="try_low_latency_gemm_vs_linear",
        torch_op=torch.nn.functional.linear,
        gems_op=flaggems_vllm.try_low_latency_gemm,
        dtypes=[torch.bfloat16],
    )
    bench.run()


@pytest.mark.try_low_latency_gemm
def test_perf_try_low_latency_gemm_residual():
    bench = LowLatencyGemmResidualBenchmark(
        op_name="try_low_latency_gemm_residual",
        torch_op=addmm_baseline,
        gems_op=flaggems_vllm.try_low_latency_gemm,
        dtypes=[torch.bfloat16],
    )
    bench.run()
