# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Performance tests for ``try_low_latency_gemm`` against vLLM 0.32.

Four reports are recorded under distinct op names so they are never aggregated
into one operator score:

* ``try_low_latency_gemm`` -- the official score: our op against vLLM 0.32's
  public ``try_low_latency_gemm``. Shapes, weight shapes and token counts come
  from its SM90 (H100/H200) projection table, so every point is a case vLLM
  serves. The public function rebuilds its dispatch plan on every call.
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
"""

import pytest
import torch

import flaggems_vllm

from . import base, consts

# (M, N, K) from vLLM's SM90 table: the smallest and largest served token count.
SHAPES = [
    (1, 1536, 128),
    (8, 1536, 128),
    (1, 3072, 128),
    (9, 3072, 128),
    (1, 1536, 7168),
    (16, 1536, 7168),
    (1, 3072, 7168),
    (4, 3072, 7168),
    (1, 2112, 7168),
    (16, 2112, 7168),
    (1, 2304, 1536),
    (8, 2304, 1536),
    (1, 4608, 1536),
    (3, 4608, 1536),
    (1, 3584, 7168),
    (3, 3584, 7168),
    (1, 6288, 7168),
    (3, 6288, 7168),
    (1, 12448, 7168),
    (3, 12448, 7168),
    (1, 7168, 768),
    (2, 7168, 768),
    (1, 7168, 1536),
    (2, 7168, 1536),
    (1, 7168, 3072),
    (3, 7168, 3072),
    (1, 7168, 3584),
    (3, 7168, 3584),
    (1, 7168, 4224),
    (2, 7168, 4224),
    (1, 7168, 8448),
    (2, 7168, 8448),
    (1, 7168, 14336),
    (2, 7168, 14336),
    (1, 20480, 7168),
    (3, 20480, 7168),
]

RESIDUAL_SHAPES = [(m, 7168, 3584) for m in (1, 2, 3, 4)]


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

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.shape_desc = "M, N, K"

    def set_shapes(self, shape_file_path=None):
        self.shapes = SHAPES[:]
        self.shape_desc = "M, N, K"

    def get_input_iter(self, dtype):
        for m, n, k in self.shapes:
            x = torch.randn(m, k, dtype=torch.bfloat16, device=self.device)
            weight = torch.randn(n, k, dtype=torch.bfloat16, device=self.device)
            yield x, weight


class LowLatencyGemmResidualBenchmark(LowLatencyGemmBenchmark):
    def set_shapes(self, shape_file_path=None):
        self.shapes = RESIDUAL_SHAPES[:]
        self.shape_desc = "M, N, K"

    def get_input_iter(self, dtype):
        for m, n, k in self.shapes:
            x = torch.randn(m, k, dtype=torch.bfloat16, device=self.device)
            weight = torch.randn(n, k, dtype=torch.bfloat16, device=self.device)
            residual = torch.randn(m, n, dtype=torch.bfloat16, device=self.device)
            yield x, weight, residual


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
