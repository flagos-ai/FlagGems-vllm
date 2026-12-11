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

MThreads has no vLLM build, so the S5000 is timed on its own
(``torch_op=None``) and compared with the *equivalent* baseline:
``op_vllm_perf_baseline.json`` under ``optest/data`` holds the native vLLM 0.32
latency on the reference H800 plus the per-chip ``_scaling_factors``.
``benchmark/base.py`` then prints

    vs_base = (base_ms / gems_ms) / factor

with ``factor`` = S5000/H800 achievable-bandwidth ratio for the record's
bottleneck resource (``mem`` for every projection), i.e. the 折算 the MThreads
acceptance doc prescribes. The file is auto-loaded from
``FLAGGEMS_LLG_BASE_DATA`` or the default optest path. The residual variant has
no optest recording, so it is scored against the same-device ``torch.addmm``.
"""

import json
import os

import pytest
import torch

import flaggems_vllm

from . import base, consts
from .conftest import Config


def addmm_baseline(x, weight, residual):
    """vLLM's residual fallback when no low-latency residual kernel is installed."""
    return torch.addmm(residual, x, weight.t())


# MThreads: the reference is the optest vLLM 0.32 recording on H800.
_MTHREADS_BASE_DATA = "/home/zhangbin/optest/data/op_vllm_perf_baseline.json"


def _is_mthreads():
    return flaggems_vllm.vendor_name == "mthreads"


def _ensure_base_data():
    """Load the optest recording once so ``vs Base`` is available on MThreads."""
    if Config.base_data is not None:
        return
    path = os.environ.get("FLAGGEMS_LLG_BASE_DATA", _MTHREADS_BASE_DATA)
    if os.path.isfile(path):
        with open(path) as handle:
            Config.base_data = json.load(handle)
        print(f"[base-data] loaded baseline {path} (equivalent performance)")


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


class _OptestKeyedShapes:
    """Key each point the way the optest collector does: ``m{tokens}_n{n}_k{k}``.

    ``x`` alone is ``[M, K]`` and shared by many projections, so the plain
    first-tensor shape cannot identify an offline baseline row.
    """

    def record_shapes(self, *args, **kwargs):
        x, weight = args[0], args[1]
        key = f"m{x.shape[0]}_n{weight.shape[0]}_k{weight.shape[1]}"
        return {
            "case": key,
            "baseline_key": key,
            "inputs": super().record_shapes(*args, **kwargs),
        }


class MThreadsLowLatencyGemmBenchmark(_OptestKeyedShapes, LowLatencyGemmBenchmark):
    pass


@pytest.mark.try_low_latency_gemm
def test_perf_try_low_latency_gemm():
    """Official score: the public vLLM 0.32 operator on the same shapes."""
    module = vllm_module()
    bench = LowLatencyGemmBenchmark(
        op_name="try_low_latency_gemm",
        torch_op=module.try_low_latency_gemm,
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


@pytest.mark.try_low_latency_gemm
@pytest.mark.skipif(not _is_mthreads(), reason="MThreads-only: optest baseline")
def test_perf_try_low_latency_gemm_mthreads():
    """S5000 latency against the optest H800 vLLM 0.32 recording.

    ``torch_op=None`` because vLLM has no MUSA build; the residual variant keeps
    using the generic ``addmm`` comparison above.
    """
    _ensure_base_data()
    bench = MThreadsLowLatencyGemmBenchmark(
        op_name="try_low_latency_gemm",
        torch_op=None,
        gems_op=flaggems_vllm.try_low_latency_gemm,
        dtypes=[torch.bfloat16],
    )
    bench.run()
