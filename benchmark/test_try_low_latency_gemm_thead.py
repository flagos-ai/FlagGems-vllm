# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""T-Head PPU performance test for ``try_low_latency_gemm``.

The comparison is the repository's equivalent-performance ("vs Base") column:
the PPU kernel is timed locally and compared against the vLLM 0.32 H800
baseline under ``optest/data/op_vllm_perf_baseline.json``, normalised by this
chip's memory-bandwidth scaling factor (every record of this operator is
memory-bound, so ``vs Base = (base_ms / latency) / factor``). Run with::

    pytest benchmark/test_try_low_latency_gemm_thead.py \
        --base-data /home/zhangbin/optest/data/op_vllm_perf_baseline.json

Shapes, dtypes and tensors mirror ``benchmark/test_try_low_latency_gemm.py`` and
the recording keys (``m<M>_n<N>_k<K>``) of the optest baseline. vLLM's CuTe
kernel is not callable on the PPU, so ``torch_op`` is ``None`` for the
equivalent comparison and only the "vs Base" column is reported.

Timing: this file measures a cold but *clean* cache. The harness default
(``triton.testing.do_bench``) zero-fills a 256 MB buffer before every timed
call; on this backend that leaves L2 (64 MB) full of dirty lines, and the
projection kernels below stream 12-300 MB of weights, so each read miss also
pays a writeback of a dirty line. For weights that fit in L2 that doubles the
measured time (``7168x3584`` at one token: 52.3 us with the zero-fill flush,
27.2 us with a read-only flush of the same footprint), which the optest
recording - five warmups, 25 sampled calls, cache left clean - never paid.
``cold_latency`` therefore evicts the cache by *reading* the same 256 MB
footprint, and samples the per-call device time with events. Set
``FLAGGEMS_LLG_TIMING=kernel`` to reproduce the raw ``do_bench`` number.
"""

import json
import os

import pytest
import torch

import flaggems_vllm
from flaggems_vllm.runtime import torch_device_fn

from . import base, consts
from .conftest import Config

_DEVICE_AVAILABLE = torch.cuda.is_available()

# The optest vLLM recording; --base-data wins, else this container default.
DEFAULT_OPTEST_BASE_DATA = "/home/zhangbin/optest/data/op_vllm_perf_baseline.json"

WARMUPS = 5
SAMPLES = 25
FLUSH_BYTES = 256 << 20

pytestmark = [
    pytest.mark.try_low_latency_gemm,
    pytest.mark.skipif(
        flaggems_vllm.vendor_name != "thead" or not _DEVICE_AVAILABLE,
        reason="try_low_latency_gemm PPU benchmark requires an available T-Head PPU",
    ),
]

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


def addmm_baseline(x, weight, residual):
    """Dense fallback vLLM runs when no low-latency residual kernel exists."""
    return torch.addmm(residual, x, weight.t())


class LowLatencyGemmBenchmark(base.Benchmark):
    DEFAULT_METRICS = consts.DEFAULT_METRICS[:]
    DEFAULT_SHAPE_DESC = "M, N, K"

    def get_input_iter(self, dtype):
        for m, n, k in self.shapes:
            x = torch.randn(m, k, dtype=torch.bfloat16, device=self.device)
            weight = torch.randn(n, k, dtype=torch.bfloat16, device=self.device)
            yield x, weight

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


class LowLatencyGemmResidualBenchmark(LowLatencyGemmBenchmark):
    def get_input_iter(self, dtype):
        for m, n, k in self.shapes:
            x = torch.randn(m, k, dtype=torch.bfloat16, device=self.device)
            weight = torch.randn(n, k, dtype=torch.bfloat16, device=self.device)
            residual = torch.randn(m, n, dtype=torch.bfloat16, device=self.device)
            yield x, weight, residual


def _optest_base_data():
    """Return the optest vLLM baseline dict, or skip when it is unavailable."""
    if Config.base_data is not None:
        return Config.base_data
    path = os.environ.get("FLAGGEMS_OPTEST_BASE_DATA", DEFAULT_OPTEST_BASE_DATA)
    if not os.path.isfile(path):
        pytest.skip(f"optest baseline not found: {path}")
    with open(path) as handle:
        return json.load(handle)


@pytest.mark.try_low_latency_gemm
def test_perf_try_low_latency_gemm_thead_vs_h100():
    """Equivalent performance of every served shape against the vLLM record."""
    data = _optest_base_data()
    Config.base_data = data
    bench = LowLatencyGemmBenchmark(
        op_name="try_low_latency_gemm",
        torch_op=None,
        gems_op=flaggems_vllm.try_low_latency_gemm,
        dtypes=[torch.bfloat16],
    )
    bench.run()


@pytest.mark.try_low_latency_gemm
def test_perf_try_low_latency_gemm_thead_residual():
    """Residual path against the dense ``addmm`` fallback on the same PPU.

    vLLM's SM90 table defines no residual configs, so the optest recording has
    no row to compare with; the reference here is the in-process dense path the
    caller falls back to when the low-latency kernel returns ``None``.
    """
    bench = LowLatencyGemmResidualBenchmark(
        op_name="try_low_latency_gemm_residual",
        torch_op=addmm_baseline,
        gems_op=flaggems_vllm.try_low_latency_gemm,
        dtypes=[torch.bfloat16],
    )
    bench.run()
