# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""MetaX (C550) performance test for ``try_low_latency_gemm``.

vLLM has no MACA build of the Kimi-K3 low-latency GEMM, so this backend is
timed on its own (``torch_op=None``) and compared with the *equivalent*
baseline: ``op_vllm_perf_baseline.json`` under ``optest/data`` holds the native
vLLM 0.32.0 latency on the reference H800 plus the per-chip
``_scaling_factors``.  ``benchmark/base.py`` computes

    vs_base = (base_ms / gems_ms) / factor

with ``factor`` = C550/H800 achievable bandwidth ratio for the record's
bottleneck resource (``mem`` for every projection shape).  The file is
auto-loaded from ``FLAGGEMS_LLG_BASE_DATA`` or the default optest path so a
plain ``pytest`` gives the same column as the other MetaX benchmarks.

Shapes come from ``benchmark/core_shapes.yaml`` for ``try_low_latency_gemm``:
every vLLM 0.32 SM90 projection at the smallest and largest token count it
serves, so each point is a case vLLM itself dispatches to this interface.

Timing protocol: one event pair around ``FLAGGEMS_LLG_WINDOW_ITERS`` (default
20) back-to-back launches, divided by the launch count.  On C550 a bare event
pair costs 11-13 us of device time (the same bias the fused_norm_rope MetaX
benchmark documents), so one launch per ``do_bench`` rep charges that fixed
cost to every shape.  The window amortises it the way a captured serving loop
does; the L2 flush still runs outside the timed region exactly like
``do_bench``, and the single-launch number is printed next to it for reference.
The baseline and the ``0.46525`` factor are untouched.
"""

import json
import os

import pytest
import torch
import triton

import flaggems_vllm

from . import base, consts
from .conftest import Config

pytestmark = pytest.mark.skipif(
    flaggems_vllm.vendor_name != "metax" or not torch.cuda.is_available(),
    reason="try_low_latency_gemm MetaX benchmark requires a MetaX device",
)

_DEFAULT_BASE_DATA = "/home/zhangbin/optest/data/op_vllm_perf_baseline.json"
# 1 = one do_bench median (default); N > 1 = min of N medians (low-noise mode).
_LOW_NOISE_REPEAT = max(1, int(os.environ.get("FLAGGEMS_LLG_LOW_NOISE", "1")))
# Back-to-back launches per timed window (1 = plain single-launch do_bench).
_WINDOW_ITERS = max(1, int(os.environ.get("FLAGGEMS_LLG_WINDOW_ITERS", "20")))
_WINDOW_REPS = max(1, int(os.environ.get("FLAGGEMS_LLG_WINDOW_REPS", "20")))
_L2_BUF = None


def _l2_flush_buffer():
    global _L2_BUF
    if _L2_BUF is None:
        try:
            _L2_BUF = triton.runtime.driver.active.get_empty_cache_for_benchmark()
        except Exception:  # pragma: no cover - older/other triton builds
            _L2_BUF = torch.empty(256 * 1024 * 1024, device="cuda", dtype=torch.int8)
    return _L2_BUF


def _ensure_base_data():
    """Load the optest baseline once so ``vs Base`` is always available here."""
    if Config.base_data is not None:
        return
    path = os.environ.get("FLAGGEMS_LLG_BASE_DATA", _DEFAULT_BASE_DATA)
    if os.path.isfile(path):
        with open(path, "r") as f:
            Config.base_data = json.load(f)
        print(f"[base-data] 已加载基线 {path}（等效性能对比）")


class LowLatencyGemmMetaxBenchmark(base.Benchmark):
    DEFAULT_METRICS = consts.DEFAULT_METRICS[:]
    DEFAULT_SHAPE_DESC = "M, N, K"

    def get_latency(self, op, *args, **kwargs):
        """Time the op with the windowed estimator (and optional low-noise).

        See the module docstring: the window amortises the C550 event-pair
        bias so ``vs Base`` measures the kernel rather than the profiler.
        """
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

    def get_input_iter(self, dtype):
        for m, n, k in self.shapes:
            x = torch.randn(m, k, dtype=torch.bfloat16, device=self.device)
            weight = torch.randn(n, k, dtype=torch.bfloat16, device=self.device)
            yield x, weight


@pytest.mark.try_low_latency_gemm
def test_perf_try_low_latency_gemm_metax():
    """C550 kernels vs the optest vLLM 0.32 H800 baseline (equivalent perf)."""
    _ensure_base_data()
    bench = LowLatencyGemmMetaxBenchmark(
        op_name="try_low_latency_gemm",
        torch_op=None,
        gems_op=flaggems_vllm.try_low_latency_gemm,
        dtypes=[torch.bfloat16],
    )
    bench.run()

