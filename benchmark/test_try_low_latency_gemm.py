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

The T-Head PPU has no vLLM build whose CuTe kernel could be timed in-process,
so ``test_perf_try_low_latency_gemm_thead_vs_h100`` reports the same op name
against the optest vLLM 0.32 recording (``vs Base = (base_ms / latency) /
factor``, the equivalent-performance column). It also times with a cold but
*clean* cache: ``do_bench`` zero-fills 256 MB before every call, which leaves
L2 (64 MB) full of dirty lines, and these projection kernels stream 12-300 MB
of weights, so every read miss also pays a writeback of a dirty line. For
weights that fit in L2 that doubles the measured time (``7168x3584`` at one
token: 52.3 us with the zero-fill flush, 27.2 us with a read-only flush of the
same footprint), a cost the recording - five warmups, 25 sampled calls, cache
left clean - never paid. ``cold_latency`` therefore evicts the cache by reading
the same 256 MB footprint. Set ``FLAGGEMS_LLG_TIMING=kernel`` to reproduce the
raw ``do_bench`` number on the PPU.
"""

import json
import os

import pytest
import torch

import flaggems_vllm
from flaggems_vllm.runtime import torch_device_fn

from . import base, consts
from .conftest import Config

DEFAULT_OPTEST_BASE_DATA = "/home/zhangbin/optest/data/op_vllm_perf_baseline.json"
WARMUPS = 5
SAMPLES = 25
FLUSH_BYTES = 256 << 20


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


def _is_thead():
    """The PPU has its own kernels but no in-process vLLM to time against."""
    return flaggems_vllm.vendor_name == "thead" and torch.cuda.is_available()


_FLUSH_BUFFERS = {}


def _flush_buffer(device):
    """One 256 MB buffer per device, read (not written) to evict the cache."""
    key = str(device)
    buf = _FLUSH_BUFFERS.get(key)
    if buf is None:
        buf = torch.zeros(FLUSH_BYTES // 4, dtype=torch.int32, device=device)
        _FLUSH_BUFFERS[key] = buf
    return buf


def cold_latency(fn, *args):
    """Median per-call device time with a cold, clean L2.

    The cache is evicted by reading ``FLUSH_BYTES`` instead of zero-filling it,
    so evicting the flush footprint costs reads the following call would have
    paid anyway instead of writebacks it never triggered. Warmups and sample
    count match the optest native collector (5 warmups, 25 samples, median).
    """
    device = None
    for arg in args:
        if torch.is_tensor(arg):
            device = arg.device
            break
    device = device or torch.device(flaggems_vllm.device, 0)
    flush_buf = _flush_buffer(device)
    fn()
    torch_device_fn.synchronize()
    for _ in range(WARMUPS):
        fn()
    torch_device_fn.synchronize()
    samples = []
    with torch_device_fn.device(device):
        for _ in range(SAMPLES):
            flush_buf.sum()
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            fn()
            end.record()
            torch_device_fn.synchronize()
            samples.append(start.elapsed_time(end))
    samples.sort()
    return samples[len(samples) // 2]


def _optest_base_data():
    """Return the optest vLLM baseline dict, or skip when it is unavailable."""
    if Config.base_data is not None:
        return Config.base_data
    path = os.environ.get("FLAGGEMS_OPTEST_BASE_DATA", DEFAULT_OPTEST_BASE_DATA)
    if not os.path.isfile(path):
        pytest.skip(f"optest baseline not found: {path}")
    with open(path) as handle:
        return json.load(handle)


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


class TheadLowLatencyGemmBenchmark(LowLatencyGemmBenchmark):
    """PPU variant: optest recording keys and a cold, clean L2 timer."""

    def record_shapes(self, x, weight, residual=None):
        """Use the optest recording key ``m<M>_n<N>_k<K>`` for the lookup."""
        m, n, k = x.shape[0], weight.shape[0], weight.shape[1]
        detail = {"baseline_key": f"m{m}_n{n}_k{k}", "tokens": m, "n": n, "k": k}
        if residual is not None:
            detail["residual"] = True
        return detail

    def get_latency(self, op, *args, **kwargs):
        if os.environ.get("FLAGGEMS_LLG_TIMING", "cold").strip().lower() == "kernel":
            return super().get_latency(op, *args, **kwargs)
        return cold_latency(lambda: op(*args, **kwargs), *args)


class TheadLowLatencyGemmResidualBenchmark(
    TheadLowLatencyGemmBenchmark, LowLatencyGemmResidualBenchmark
):
    """PPU timing/keys from the first base, residual inputs from the second."""


def _benchmark_cls():
    """Class used to time one call: the PPU variant on the T-Head backend."""
    return TheadLowLatencyGemmBenchmark if _is_thead() else LowLatencyGemmBenchmark


def _residual_benchmark_cls():
    if _is_thead():
        return TheadLowLatencyGemmResidualBenchmark
    return LowLatencyGemmResidualBenchmark


@pytest.mark.try_low_latency_gemm
def test_perf_try_low_latency_gemm():
    """Official score: the public vLLM 0.32 operator on the same shapes."""
    module = vllm_module()
    bench = _benchmark_cls()(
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
    bench = _benchmark_cls()(
        op_name="try_low_latency_gemm_vs_vllm_plan",
        torch_op=vllm_precomputed_plan_op(module),
        gems_op=flaggems_vllm.try_low_latency_gemm,
        dtypes=[torch.bfloat16],
    )
    bench.run()


@pytest.mark.try_low_latency_gemm
def test_perf_try_low_latency_gemm_vs_linear():
    bench = _benchmark_cls()(
        op_name="try_low_latency_gemm_vs_linear",
        torch_op=torch.nn.functional.linear,
        gems_op=flaggems_vllm.try_low_latency_gemm,
        dtypes=[torch.bfloat16],
    )
    bench.run()


@pytest.mark.try_low_latency_gemm
def test_perf_try_low_latency_gemm_residual():
    bench = _residual_benchmark_cls()(
        op_name="try_low_latency_gemm_residual",
        torch_op=addmm_baseline,
        gems_op=flaggems_vllm.try_low_latency_gemm,
        dtypes=[torch.bfloat16],
    )
    bench.run()


@pytest.mark.try_low_latency_gemm
@pytest.mark.skipif(
    not _is_thead(),
    reason="T-Head PPU only: H100-equivalent speedup against the optest record",
)
def test_perf_try_low_latency_gemm_thead_vs_h100():
    """Equivalent performance of every served shape against the vLLM record.

    vLLM's CuTe kernel cannot run on the PPU, so every point of the SM90
    projection table is compared with the vLLM 0.32 H800 recording under
    ``optest/data`` normalised by this chip's bandwidth factor (all records of
    this operator are memory-bound). Run with::

        pytest benchmark/test_try_low_latency_gemm.py \
            --base-data /home/zhangbin/optest/data/op_vllm_perf_baseline.json
    """
    data = _optest_base_data()
    Config.base_data = data
    bench = TheadLowLatencyGemmBenchmark(
        op_name="try_low_latency_gemm",
        torch_op=None,
        gems_op=flaggems_vllm.try_low_latency_gemm,
        dtypes=[torch.bfloat16],
    )
    bench.run()
