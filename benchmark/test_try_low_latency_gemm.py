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

On MetaX there is no MACA build of the vLLM Kimi-K3 kernel, so the C550
implementation is timed on its own (``torch_op=None``) and compared with the
optest vLLM 0.32 H800 record through the C550 achievable-bandwidth factor.
``test_perf_try_low_latency_gemm_metax_vs_base`` uses one event pair around
``FLAGGEMS_LLG_WINDOW_ITERS`` back-to-back launches, because a C550 event pair
costs 11-13 us by itself and would otherwise dominate every decode shape; the
single-launch ``do_bench`` number is printed next to it.

The T-Head PPU has no vLLM build either, so
``test_perf_try_low_latency_gemm_thead_vs_h100`` reports the same op name
against the same optest record through the PPU bandwidth factor. It also times
with a cold but *clean* cache: ``do_bench`` zero-fills 256 MB before every
call, which leaves L2 (64 MB) full of dirty lines, and these projection kernels
stream 12-300 MB of weights, so every read miss also pays a writeback of a
dirty line. For weights that fit in L2 that doubles the measured time
(``7168x3584`` at one token: 52.3 us with the zero-fill flush, 27.2 us with a
read-only flush of the same footprint), a cost the recording - five warmups, 25
sampled calls, cache left clean - never paid. ``cold_latency`` therefore evicts
the cache by reading the same 256 MB footprint. Set ``FLAGGEMS_LLG_TIMING=kernel``
to reproduce the raw ``do_bench`` number on the PPU.

The benchmark harness times with ``triton.testing.do_bench`` (median, L2
flushed between calls), so the numbers are device time per call.

vLLM has no Hygon or MThreads build of this operator (``_low_latency_table()``
is ``None`` there), so those backends are timed on their own (``torch_op=None``)
and compared with the *equivalent* baseline: ``op_vllm_perf_baseline.json``
under ``optest/data`` holds the native vLLM 0.32 latency on the reference H800
plus the per-chip ``_scaling_factors``.  ``benchmark/base.py`` then prints

    vs_base = (base_ms / gems_ms) / factor

with ``factor`` the BW1000/S5000-vs-H800 achievable-bandwidth ratio for the
record's bottleneck resource (``mem`` for every projection), i.e. the same
折算 as the other Hygon/MThreads benchmarks.  The file is auto-loaded from
``FLAGGEMS_LLG_BASE_DATA`` or the default optest path.  The residual variant has
no optest recording, so it is scored against the same-device ``torch.addmm``.
"""

import json
import os

import pytest
import torch
import triton

import flaggems_vllm
from flaggems_vllm.runtime import torch_device_fn

from . import base, consts


def _is_hygon():
    return flaggems_vllm.vendor_name == "hygon" and torch.cuda.is_available()


def _is_metax():
    return flaggems_vllm.vendor_name == "metax" and torch.cuda.is_available()


def _is_thead():
    """The PPU has its own kernels but no in-process vLLM to time against."""
    return flaggems_vllm.vendor_name == "thead" and torch.cuda.is_available()


def _is_ascend():
    """Ascend 910B has its own kernels but no in-process vLLM to time against."""
    return flaggems_vllm.vendor_name == "ascend"


_DEFAULT_OPTEST_BASE_DATA = "/home/zhangbin/optest/data/op_vllm_perf_baseline.json"
# 1 = one do_bench median (default); N > 1 = min of N medians (low-noise mode).
_LOW_NOISE_REPEAT = max(1, int(os.environ.get("FLAGGEMS_LLG_LOW_NOISE", "1")))
# Back-to-back launches per timed window (1 = plain single-launch do_bench).
_WINDOW_ITERS = max(1, int(os.environ.get("FLAGGEMS_LLG_WINDOW_ITERS", "20")))
_WINDOW_REPS = max(1, int(os.environ.get("FLAGGEMS_LLG_WINDOW_REPS", "20")))
_L2_BUF = None

# Cold, clean-cache sampling used by the PPU comparison (see module docstring).
_COLD_WARMUPS = 5
_COLD_SAMPLES = 25
_COLD_FLUSH_BYTES = 256 << 20
_COLD_FLUSH_BUFFERS = {}


def _l2_flush_buffer():
    global _L2_BUF
    if _L2_BUF is None:
        try:
            _L2_BUF = triton.runtime.driver.active.get_empty_cache_for_benchmark()
        except Exception:  # pragma: no cover - older/other triton builds
            _L2_BUF = torch.empty(256 * 1024 * 1024, device="cuda", dtype=torch.int8)
    return _L2_BUF


def _cold_flush_buffer(device):
    """One 256 MB buffer per device, read (not written) to evict the cache."""
    key = str(device)
    buf = _COLD_FLUSH_BUFFERS.get(key)
    if buf is None:
        buf = torch.zeros(_COLD_FLUSH_BYTES // 4, dtype=torch.int32, device=device)
        _COLD_FLUSH_BUFFERS[key] = buf
    return buf


def cold_latency(fn, *args):
    """Median per-call device time with a cold, clean L2.

    The cache is evicted by reading ``_COLD_FLUSH_BYTES`` instead of zero-filling
    it, so evicting the flush footprint costs reads the following call would
    have paid anyway instead of writebacks it never triggered. Warmups and
    sample count match the optest native collector (5 warmups, 25 samples,
    median).
    """
    device = None
    for arg in args:
        if torch.is_tensor(arg):
            device = arg.device
            break
    device = device or torch.device(flaggems_vllm.device, 0)
    flush_buf = _cold_flush_buffer(device)
    fn()
    torch_device_fn.synchronize()
    for _ in range(_COLD_WARMUPS):
        fn()
    torch_device_fn.synchronize()
    samples = []
    with torch_device_fn.device(device):
        for _ in range(_COLD_SAMPLES):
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


def _ensure_optest_base_data():
    """Load the optest baseline once so ``vs Base`` is available on the vendor."""
    if base.Config.base_data is not None:
        return
    path = os.environ.get("FLAGGEMS_LLG_BASE_DATA", _DEFAULT_OPTEST_BASE_DATA)
    if not os.path.isfile(path):
        pytest.skip(f"optest baseline not found: {path}")
    with open(path, "r") as handle:
        base.Config.base_data = json.load(handle)
    print(f"[base-data] 已加载基线 {path}（等效性能对比）")


def addmm_baseline(x, weight, residual):
    """vLLM's residual fallback when no low-latency residual kernel is installed."""
    return torch.addmm(residual, x, weight.t())


def _is_mthreads():
    return flaggems_vllm.vendor_name == "mthreads"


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


class MetaxLowLatencyGemmBenchmark(LowLatencyGemmBenchmark):
    """Windowed timing for the C550, where an event pair costs 11-13 us."""

    def get_latency(self, op, *args, **kwargs):
        latency = self._measure(op, args, kwargs)
        if _LOW_NOISE_REPEAT <= 1:
            return latency
        runs = [latency]
        for _ in range(_LOW_NOISE_REPEAT - 1):
            runs.append(self._measure(op, args, kwargs))
        best = min(runs)
        spread = (max(runs) - best) / best * 100.0 if best > 0 else 0.0
        print(
            "[low-noise] x%d min=%.2fus spread=%.1f%% runs=%s"
            % (
                _LOW_NOISE_REPEAT,
                best * 1000.0,
                spread,
                ",".join("%.2f" % (r * 1000.0) for r in runs),
            )
        )
        return best

    def _measure(self, op, args, kwargs):
        single = base.Benchmark.get_latency(self, op, *args, **kwargs)
        if _WINDOW_ITERS <= 1:
            return single
        windowed = self._window_latency(op, args, kwargs)
        print(
            "[window] x%d per-call=%.2fus  single-launch=%.2fus  event bias=%.2fus"
            % (
                _WINDOW_ITERS,
                windowed * 1000.0,
                single * 1000.0,
                (single - windowed) * 1000.0,
            )
        )
        return windowed

    def _window_latency(self, op, args, kwargs):
        """One event pair around ``_WINDOW_ITERS`` launches, per-launch median."""
        fn = lambda: op(*args, **kwargs)  # noqa: E731
        for _ in range(3):
            fn()
        torch.cuda.synchronize()
        cache = _l2_flush_buffer()
        times = []
        for _ in range(_WINDOW_REPS):
            cache.zero_()
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(_WINDOW_ITERS):
                fn()
            end.record()
            end.synchronize()
            times.append(start.elapsed_time(end) / _WINDOW_ITERS)
        times.sort()
        return times[len(times) // 2]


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


class MThreadsLowLatencyGemmBenchmark(_OptestKeyedShapes, LowLatencyGemmBenchmark):
    """S5000 variant: optest recording keys, standard ``do_bench`` timing."""


@pytest.mark.try_low_latency_gemm
def test_perf_try_low_latency_gemm():
    """Official score: vLLM 0.32 on NVIDIA, latency-only elsewhere."""
    torch_op = None
    if flaggems_vllm.vendor_name != "enflame" and not (_is_hygon() or _is_ascend()):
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
    _ensure_optest_base_data()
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
    if flaggems_vllm.vendor_name == "enflame":
        pytest.skip("enflame GCU has no vLLM build for the Kimi-K3 low-latency path")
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
@pytest.mark.skipif(not _is_metax(), reason="MetaX C550: H800-equivalent speedup")
def test_perf_try_low_latency_gemm_metax_vs_base():
    """C550 kernels vs the optest vLLM 0.32 H800 baseline (equivalent perf)."""
    _ensure_optest_base_data()
    bench = MetaxLowLatencyGemmBenchmark(
        op_name="try_low_latency_gemm",
        torch_op=None,
        gems_op=flaggems_vllm.try_low_latency_gemm,
        dtypes=[torch.bfloat16],
    )
    bench.run()


@pytest.mark.try_low_latency_gemm
@pytest.mark.skipif(
    not _is_thead(),
    reason="T-Head PPU: H800-equivalent speedup against the optest record",
)
def test_perf_try_low_latency_gemm_thead_vs_h100():
    """PPU kernels vs the optest vLLM 0.32 H800 baseline (equivalent perf).

    vLLM's CuTe kernel cannot run on the PPU, so every point of the SM90
    projection table is compared with the vLLM 0.32 H800 recording under
    ``optest/data`` normalised by this chip's bandwidth factor (all records of
    this operator are memory-bound). Run with::

        pytest benchmark/test_try_low_latency_gemm.py \
            --base-data /home/zhangbin/optest/data/op_vllm_perf_baseline.json
    """
    _ensure_optest_base_data()
    bench = TheadLowLatencyGemmBenchmark(
        op_name="try_low_latency_gemm",
        torch_op=None,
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
    _ensure_optest_base_data()
    bench = MThreadsLowLatencyGemmBenchmark(
        op_name="try_low_latency_gemm",
        torch_op=None,
        gems_op=flaggems_vllm.try_low_latency_gemm,
        dtypes=[torch.bfloat16],
    )
    bench.run()


@pytest.mark.try_low_latency_gemm
@pytest.mark.skipif(not _is_ascend(), reason="Ascend 910B: H800-equivalent speedup")
def test_perf_try_low_latency_gemm_ascend_vs_base():
    """Ascend 910B kernels vs the optest vLLM 0.32 H800 baseline.

    vLLM has no Ascend build of this interface, so every projection of the SM90
    table is timed on its own (``torch_op=None``) and compared with the H800
    recording under ``optest/data`` normalised by the Ascend910B4 bandwidth
    factor (all records of this operator are memory-bound). Run with::

        pytest benchmark/test_try_low_latency_gemm.py \
            --base-data /home/zhangbin/optest/data/op_vllm_perf_baseline.json
    """
    _ensure_optest_base_data()
    bench = LowLatencyGemmBenchmark(
        op_name="try_low_latency_gemm",
        torch_op=None,
        gems_op=flaggems_vllm.try_low_latency_gemm,
        dtypes=[torch.bfloat16],
    )
    bench.run()
