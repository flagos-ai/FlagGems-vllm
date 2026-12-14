# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Benchmark the public single-kernel MegaMHC operator on Hopper and MP31."""

from __future__ import annotations

import importlib
import statistics
import warnings

import pytest
import torch

import flaggems_vllm
from flaggems_vllm.utils.triton_version_utils import has_triton_tle
from tests.test_megamhc import (
    CORE_TOKENS,
    EAGER_TOKENS,
    GRAPH_TOKENS,
    _capture_musa_graph,
    _make_inputs,
    _require_mp31,
)

from . import base
from .conftest import Config
from .consts import BenchLevel, BenchMode

COMPREHENSIVE_TOKENS = (*GRAPH_TOKENS, *EAGER_TOKENS)
_NATIVE = None


def _native_operator():
    try:
        if flaggems_vllm.vendor_name == "mthreads":
            module = importlib.import_module("vllm_musa.deepseek_v4_mhc")
            return module.mhc_fused_post_pre_musa
        module = importlib.import_module("vllm.model_executor.kernels.mhc")
        return module.mhc_fused_post_pre_tilelang
    except (AttributeError, ImportError):
        return None


def _candidate(x, residual, post, comb, fn, scale, base_value, norm, context):
    return flaggems_vllm.mega_mhc(
        x,
        residual,
        post,
        comb,
        fn,
        scale,
        base_value,
        1e-6,
        1e-6,
        1e-6,
        2.0,
        20,
        1,
        1,
        norm,
        1e-6,
        context=context,
    )


def _baseline(x, residual, post, comb, fn, scale, base_value, norm, context):
    del context
    if _NATIVE is None:
        raise RuntimeError("vLLM MegaMHC baseline is unavailable")
    return _NATIVE(
        x,
        residual,
        post,
        comb,
        fn,
        scale,
        base_value,
        1e-6,
        1e-6,
        1e-6,
        2.0,
        20,
        1,
        1,
        norm,
        1e-6,
    )


class MegaMHCBenchmark(base.Benchmark):
    DEFAULT_METRICS = ["latency_base", "latency", "speedup"]
    DEFAULT_DTYPES = [torch.bfloat16]
    DEFAULT_SHAPE_DESC = (
        "T, execution mode" if flaggems_vllm.vendor_name == "mthreads" else "T"
    )

    def set_shapes(self, shape_file_path=None):
        del shape_file_path
        tokens = (
            COMPREHENSIVE_TOKENS
            if Config.bench_level is BenchLevel.COMPREHENSIVE
            else CORE_TOKENS
        )
        self.shapes = [(tokens_value,) for tokens_value in tokens]
        self.shape_desc = self.DEFAULT_SHAPE_DESC

    def record_shapes(self, x, *args, **kwargs):
        if x.device.type != "musa":
            return super().record_shapes(x, *args, **kwargs)
        tokens = x.shape[0]
        return (tokens, "graph" if tokens in GRAPH_TOKENS else "eager")

    def get_latency(self, op, x, *args, **kwargs):
        if x.device.type != "musa" or x.shape[0] not in GRAPH_TOKENS:
            return super().get_latency(op, x, *args, **kwargs)
        stream = torch.musa.current_stream(x.device)
        calls_per_graph = 16
        graph, outputs = _capture_musa_graph(
            lambda: op(x, *args, **kwargs), stream, calls=calls_per_graph
        )
        for _ in range(Config.warm_up):
            graph.replay()
        start = torch.musa.Event(enable_timing=True)
        stop = torch.musa.Event(enable_timing=True)
        times = []
        for _ in range(max(1, Config.repetition)):
            start.record(stream)
            graph.replay()
            stop.record(stream)
            stop.synchronize()
            times.append(start.elapsed_time(stop) / calls_per_graph)
        del outputs
        return statistics.median(times)

    def get_input_iter(self, dtype):
        from flaggems_vllm.runtime.backend._nvidia.hopper.mega.megamhc.tle.prepared_launcher import (
            UnsupportedPreparedRuntimeError,
        )

        assert dtype is torch.bfloat16
        admitted = False
        for (tokens,) in self.shapes:
            values = tuple(_make_inputs(tokens, self.device).values())
            try:
                context = flaggems_vllm.create_mega_mhc_context(*values)
            except NotImplementedError as exc:
                if not isinstance(exc.__cause__, UnsupportedPreparedRuntimeError):
                    raise
                warnings.warn(
                    f"Skipping MegaMHC benchmark for T={tokens} because {exc}",
                    RuntimeWarning,
                    stacklevel=2,
                )
                continue
            admitted = True
            yield (*values, {"context": context})
        if not admitted:
            pytest.skip("No MegaMHC benchmark shape passed launch admission")


@pytest.mark.megamhc
def test_megamhc():
    global _NATIVE

    if Config.mode is not BenchMode.KERNEL:
        raise ValueError("MegaMHC benchmark requires --mode kernel")
    if flaggems_vllm.vendor_name == "mthreads":
        _require_mp31()
    elif flaggems_vllm.vendor_name == "nvidia":
        if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9:
            pytest.skip("requires SM90")
        if not has_triton_tle(3, 6, 0):
            pytest.skip("requires FlagTree TLE >= 3.6")
    else:
        pytest.skip("MegaMHC requires NVIDIA Hopper or MThreads MP31")
    _NATIVE = _native_operator()
    if _NATIVE is None:
        pytest.skip("MegaMHC benchmark requires the vLLM production baseline")
    benchmark = MegaMHCBenchmark(
        op_name="megamhc",
        torch_op=_baseline,
        gems_op=_candidate,
        dtypes=[torch.bfloat16],
    )
    if flaggems_vllm.vendor_name == "mthreads":
        with torch.musa.stream(torch.musa.Stream()):
            benchmark.run()
    else:
        benchmark.run()
