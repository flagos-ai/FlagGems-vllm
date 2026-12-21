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

"""MegaMHC benchmarks for NVIDIA Hopper, Ascend, Enflame, and T-Head."""

from __future__ import annotations

import importlib
import statistics
import warnings
from dataclasses import asdict
from functools import partial
from statistics import mean

import pytest
import torch

import flaggems_vllm
from flaggems_vllm.ops.mhc.mhc_post import MixLayout
from flaggems_vllm.utils.triton_version_utils import has_triton_tle
from tests.test_megamhc import EPS, candidate, make_inputs

from . import base
from .conftest import Config, update_result
from .consts import BenchLevel, BenchmarkMetrics, BenchmarkResult, BenchMode

CORE_TOKENS = (1, 24, 64, 128, 512, 1028, 2048, 3076, 16384)
COMPREHENSIVE_TOKENS = (
    1,
    2,
    4,
    8,
    16,
    *range(24, 257, 8),
    *range(272, 513, 16),
    1028,
    2048,
    3076,
    3805,
    4100,
    12991,
    13005,
    13021,
    16384,
)
_NATIVE = None


def _native_operator():
    if flaggems_vllm.vendor_name != "nvidia":
        return None
    try:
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
    DEFAULT_SHAPE_DESC = "T"

    def set_shapes(self, shape_file_path=None):
        del shape_file_path
        tokens = (
            COMPREHENSIVE_TOKENS
            if Config.bench_level is BenchLevel.COMPREHENSIVE
            else CORE_TOKENS
        )
        self.shapes = [(tokens_value,) for tokens_value in tokens]
        self.shape_desc = self.DEFAULT_SHAPE_DESC

    def get_input_iter(self, dtype):
        from flaggems_vllm.runtime.backend._nvidia.hopper.mega.megamhc.tle.prepared_launcher import (
            UnsupportedPreparedRuntimeError,
        )

        assert dtype is torch.bfloat16
        admitted = False
        for (tokens,) in self.shapes:
            generator = torch.Generator(device=self.device).manual_seed(
                20261111 + tokens
            )

            def randn(shape, tensor_dtype):
                return torch.randn(
                    shape,
                    dtype=tensor_dtype,
                    device=self.device,
                    generator=generator,
                )

            comb = torch.rand((tokens, 4, 4), device=self.device, generator=generator)
            for _ in range(3):
                comb /= comb.sum(-1, keepdim=True)
                comb /= comb.sum(-2, keepdim=True)
            values = (
                randn((tokens, 4096), torch.bfloat16),
                randn((tokens, 4, 4096), torch.bfloat16),
                randn((tokens, 4, 1), torch.float32).sigmoid(),
                comb,
                randn((24, 16384), torch.float32).mul_(1e-2),
                randn((3,), torch.float32).mul_(0.1),
                randn((24,), torch.float32).mul_(0.1),
                randn((4096,), torch.float32).mul_(0.1).add_(1).bfloat16(),
            )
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

    if flaggems_vllm.vendor_name == "enflame":
        # No vLLM tilelang baseline exists on GCU; measure the enflame Triton latency only.
        if Config.mode is not BenchMode.KERNEL:
            raise ValueError("MegaMHC benchmark requires --mode kernel")
        benchmark = MegaMHCBenchmark(
            op_name="megamhc",
            torch_op=None,
            gems_op=_candidate,
            dtypes=[torch.bfloat16],
        )
        benchmark.run()
        return
    if flaggems_vllm.vendor_name != "nvidia":
        pytest.skip("MegaMHC is currently implemented for NVIDIA Hopper")
    if Config.mode is not BenchMode.KERNEL:
        raise ValueError("MegaMHC benchmark requires --mode kernel")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9:
        pytest.skip("requires SM90")
    if not has_triton_tle(3, 6, 0):
        pytest.skip("requires FlagTree TLE >= 3.6")
    _NATIVE = _native_operator()
    if _NATIVE is None:
        pytest.skip("MegaMHC benchmark requires the vLLM production baseline")
    benchmark = MegaMHCBenchmark(
        op_name="megamhc",
        torch_op=_baseline,
        gems_op=_candidate,
        dtypes=[torch.bfloat16],
    )
    benchmark.run()


def pytest_generate_tests(metafunc):
    if "ascend_case" in metafunc.fixturenames and flaggems_vllm.vendor_name == "ascend":
        from tests.test_megamhc import load_mhc_cases

        cases = load_mhc_cases(
            quick=metafunc.config.getoption("--level") == "core",
            shape_file=metafunc.config.getoption("--shape_file"),
        )
        metafunc.parametrize("ascend_case", cases, ids=[case.id for case in cases])


@pytest.mark.megamhc
@pytest.mark.skipif(
    flaggems_vllm.vendor_name != "ascend", reason="requires Ascend ACL Graph"
)
@torch.inference_mode()
def test_mega_mhc_latency(ascend_case):
    # Capture prepared launches on the same non-default stream that owns the context.
    if Config.mode == BenchMode.CUDAGRAPH:
        with torch.npu.stream(torch.npu.Stream()):
            _measure_ascend_mhc(ascend_case)
    else:
        _measure_ascend_mhc(ascend_case)


def _measure_ascend_mhc(case):
    from tests.test_megamhc import _to_npu, mhc_eps, mhc_inputs, mhc_operations

    mode = Config.mode
    inputs = _to_npu(mhc_inputs(case, 2026))
    calls = {name: partial(op, *inputs) for name, op, _ in mhc_operations(case)}
    baseline = next(iter(calls))
    candidate = calls["candidate"]
    if mode == BenchMode.OPERATOR:
        context = flaggems_vllm.create_mega_mhc_context(*inputs, rms_eps=mhc_eps(case))
        calls["candidate"] = partial(candidate, context=context)
    if mode in (BenchMode.OPERATOR, BenchMode.CUDAGRAPH):
        prepared = flaggems_vllm.create_mega_mhc_context(
            *inputs, rms_eps=mhc_eps(case), fixed_weights=True
        )
        calls["prepacked"] = partial(candidate, context=prepared)
    if mode == BenchMode.OPERATOR:
        for call in calls.values():
            call()  # Exclude initialization and JIT from eager calibration.
        torch.npu.synchronize()

    benchmark = base.Benchmark("megamhc", calls[baseline])
    samples = {name: [] for name in calls}
    names = list(calls)
    for index in range(3):
        first = index % len(names)
        for name in names[first:] + names[:first]:
            samples[name].append(1000 * benchmark.get_latency(calls[name]))

    us = {name: mean(values) for name, values in samples.items()}
    mode_name, metric = {
        BenchMode.CUDAGRAPH: ("acl_graph", "event_us"),
        BenchMode.OPERATOR: ("eager", "host_us"),
        BenchMode.KERNEL: ("kernel", "kernel_us"),
        BenchMode.WRAPPER: ("wrapper", "host_us"),
    }[mode]
    result = {
        "shape": asdict(case),
        "case_id": case.id,
        "mode": mode_name,
        "latencies": {name: {metric: value} for name, value in us.items()},
        "samples": {
            name: [{metric: v} for v in values] for name, values in samples.items()
        },
    }
    speedup = us[baseline] / us["candidate"]
    if mode == BenchMode.CUDAGRAPH:
        result.update(
            warmup=Config.warm_up,
            iterations=Config.repetition,
            speedup_event=speedup,
        )
    elif mode == BenchMode.OPERATOR:
        result.update(
            warmup_ms=Config.warm_up,
            repetition_ms=Config.repetition,
            speedup_host=speedup,
        )
    if "prepacked" in us:
        result["speedup_prepacked"] = us[baseline] / us["prepacked"]
        result["raw_over_prepacked"] = us["candidate"] / us["prepacked"]
    metrics = BenchmarkMetrics(
        shape_detail=(case.tokens, case.hidden, int(case.shifted)),
        latency_base=us[baseline] / 1000,
        latency=us["candidate"] / 1000,
        speedup=speedup,
    )
    report = asdict(
        BenchmarkResult(
            op_name="megamhc",
            dtype=str(inputs[0].dtype),
            mode=mode.value,
            level=Config.bench_level.value,
            result=[metrics],
        )
    )
    report["result"][0].update(result)
    update_result("megamhc", report, merge_by_dtype=True)


# Normal BF16 token buckets shared with the NVIDIA and Ascend MegaMHC PRs,
# plus the aligned 4K, 8K, and 32K prefill cases.
PREPACKED_TOKENS = sorted(
    {
        1,
        2,
        4,
        8,
        16,
        *range(24, 257, 8),
        *range(272, 513, 16),
        1028,
        2048,
        3076,
        3805,
        4096,
        4100,
        8192,
        12991,
        13005,
        13021,
        16384,
        32768,
    }
)

requires_ppu = pytest.mark.skipif(
    flaggems_vllm.vendor_name != "thead" or not torch.cuda.is_available(),
    reason="requires T-Head PPU",
)


def split(args):
    x, residual, post, comb, fn, scale, base, norm = args
    residual = flaggems_vllm.mhc_post(
        x, residual, post, comb, mix_layout=MixLayout.TRANSPOSED
    )
    post, comb, y = flaggems_vllm.mhc_pre(residual, fn, scale, base, *EPS)
    return residual, post, comb, flaggems_vllm.mhc_rms_norm(y, norm, 1e-6)


def _capture(call, args, warmup):
    for _ in range(warmup):
        call(args)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outputs = call(args)
    return graph, outputs


def _paired_graph_medians(args, fused_op):
    runs = [_capture(op, args, 20) for op in (split, fused_op)]
    graphs = [graph for graph, _ in runs]
    samples = [[], []]
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for i in range(100):
        for j in (i % 2, 1 - i % 2):
            start.record()
            graphs[j].replay()
            end.record()
            end.synchronize()
            samples[j].append(start.elapsed_time(end) * 1000)
    return tuple(map(statistics.median, samples))


@pytest.mark.parametrize(
    "tokens", [1, 24, 64, 128, 512, 1028, 2048, 3076, 4096, 8192, 16384, 32768]
)
@pytest.mark.megamhc
@requires_ppu
def test_mega_mhc(tokens):
    args = make_inputs(tokens, 4096, 4)
    baseline, fused = _paired_graph_medians(args, candidate)
    print(
        f"MegaMHC CUDA Graph T={tokens} split={baseline:.3f} us fused={fused:.3f} us {baseline / fused:.4f}x"
    )


@pytest.mark.parametrize("implementation", ["auto", "triton"])
@pytest.mark.parametrize("tokens", PREPACKED_TOKENS)
@pytest.mark.megamhc
@requires_ppu
def test_mega_mhc_prepacked(tokens, implementation):
    args = make_inputs(tokens, 4096, 4)
    # Both operators prepare their weights before capture. Keep the packed
    # tensor alive until all replays have finished.
    packed = flaggems_vllm.pack_mega_mhc_weights(args[4])

    def fused_op(inputs):
        return candidate(inputs, packed_fn=packed, implementation=implementation)

    baseline, fused = _paired_graph_medians(args, fused_op)
    print(
        f"MegaMHC prepacked CUDA Graph T={tokens} implementation={implementation} "
        f"split={baseline:.3f} us fused={fused:.3f} us {baseline / fused:.4f}x"
    )
