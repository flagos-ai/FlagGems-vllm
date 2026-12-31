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

"""MegaMHC benchmarks for Hopper, Ascend, Enflame, Hygon, MThreads, T-Head, and MetaX."""

from __future__ import annotations

import importlib
import importlib.metadata
import importlib.util
import json
import os
import shutil
import warnings
from dataclasses import asdict
from functools import partial
from pathlib import Path
from statistics import mean, median

import pytest
import torch

import flaggems_vllm
from flaggems_vllm.utils.triton_version_utils import has_triton_tle
from tests.test_megamhc import (
    COMPREHENSIVE_TOKENS,
    CORE_TOKENS,
    PPU_EPS,
    _make_inputs,
    _require_mp31,
    candidate,
    make_ppu_inputs,
)

from . import base
from .conftest import Config, emit_record_logger, update_result
from .consts import BenchLevel, BenchmarkMetrics, BenchmarkResult, BenchMode

_NATIVE = None


def _configure_deep_gemm_toolkit(monkeypatch):
    """Find pip's CUDA toolkit before vLLM caches the DeepGEMM compiler path."""
    if os.getenv("CUDA_HOME") or os.getenv("CUDA_PATH") or shutil.which("nvcc"):
        return
    if os.access("/usr/local/cuda/bin/nvcc", os.X_OK):
        return
    try:
        compiler = importlib.metadata.distribution("nvidia-cuda-nvcc")
        runtime = importlib.metadata.version("nvidia-cuda-runtime")
    except importlib.metadata.PackageNotFoundError:
        return
    home = compiler.locate_file(f"nvidia/cu{compiler.version.split('.')[0]}")
    if not os.access(home / "bin" / "nvcc", os.X_OK):
        return
    monkeypatch.setenv("CUDA_HOME", str(home))
    monkeypatch.setenv("PATH", str(home / "bin"), prepend=os.pathsep)
    # The H800 image pairs pip nvcc 13.5 with CUDA 13.0 runtime headers.
    # Limit the CCCL workaround to that pairing and this benchmark.
    if compiler.version.startswith("13.5.") and runtime.startswith("13.0."):
        monkeypatch.setenv(
            "NVCC_PREPEND_FLAGS", "-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK", prepend=" "
        )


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
    DEFAULT_SHAPE_DESC = "T"
    # Keep graph capture on the stream that owns the prepared MUSA context.
    fixed_graph_replay = flaggems_vllm.vendor_name == "mthreads"
    strict_vendor_baseline = flaggems_vllm.vendor_name in {"mthreads", "nvidia"}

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


if flaggems_vllm.vendor_name == "hygon":
    from tests.test_megamhc import (
        MAX_DIFF,
        OUTPUTS,
        difference,
        invoke,
        make_inputs,
        reference,
    )

    GRAPH_CALLS = 16
    GRAPH_WARMUP = 5
    SAMPLES = 21
    EAGER_TRIALS = 3
    EAGER_WARMUP_MS = 100
    EAGER_MEASURE_MS = 300

    def _hygon_versions():
        version = importlib.metadata.version
        packages = importlib.metadata.packages_distributions()
        flagtree = packages.get("flagtree", ["flagtree"])[0]
        return {
            "vllm": version("vllm"),
            "aiter": version("aiter"),
            "torch": version("torch"),
            "flagtree_package": flagtree,
            "flagtree": version(flagtree),
        }

    def _configure_aiter(env, arch, versions):
        import sys

        if arch != "gfx936" or "dtk2610" not in versions["aiter"]:
            return

        # DTK 26.10 ships V6 binaries that older gfx936 drivers cannot load.
        # AITER resolves its JIT directory on first import, before warmup.
        cache = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
        cache = cache / "flaggems_vllm" / "megamhc" / f"{arch}-v5"
        cache /= sys.implementation.cache_tag
        cache /= f"{versions['torch']}-{versions['aiter']}"
        env.setenv("GPU_ARCHS", arch)
        env.setenv("AITER_CODE_OBJECT_VERSION", "5")
        env.setenv("CK_CODE_OBJECT_VERSION", "5")
        env.setenv("AITER_JIT_DIR", str(cache))
        # The default AITER 0.1.9 Pre kernel gives incorrect comb_mix at T=1.
        env.setenv("AITER_MHC_PRE_KERNEL", "tlstyle")
        if "MAX_JOBS" not in os.environ:
            env.setenv("MAX_JOBS", "48")

    def _hygon_baseline():
        from aiter.ops.mhc import mhc_pre
        from vllm._aiter_ops import rocm_aiter_ops
        from vllm.model_executor.kernels.mhc import mhc_post_aiter

        def vendor_megamhc(
            x,
            residual,
            post,
            comb,
            weight,
            scale,
            bias,
            rms_eps,
            pre_eps,
            sinkhorn_eps,
            multiplier,
            iterations,
            _splits,
            _tile_n,
            norm,
            norm_eps,
        ):
            updated = mhc_post_aiter(x, residual, post, comb)
            # The bundled vLLM pre wrapper passes RMSNorm arguments this AITER
            # build does not accept. Call its registered op and apply RMSNorm here.
            new_post, new_comb, layer_input = mhc_pre(
                updated,
                weight,
                scale,
                bias,
                rms_eps,
                pre_eps,
                sinkhorn_eps,
                multiplier,
                iterations,
            )
            normalized = rocm_aiter_ops.rms_norm(layer_input, norm, norm_eps)
            return updated, new_post, new_comb, normalized

        return vendor_megamhc

    def capture(op, inputs, stream):
        for _ in range(3):
            invoke(op, inputs)
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            for _ in range(GRAPH_CALLS):
                outputs = invoke(op, inputs)
        return graph, outputs

    def verify_outputs(outputs, expected):
        errors = {
            name: difference(actual, target)
            for name, actual, target in zip(OUTPUTS, outputs, expected, strict=True)
        }
        if not all(error < MAX_DIFF for error in errors.values()):
            raise ValueError(
                f"MegaMHC output exceeded the reference threshold: {errors}"
            )
        return max(errors.values())

    def prepare_candidate(candidate, inputs, prepare):
        if prepare is None:
            return candidate
        prepared = prepare(inputs[4])
        workspace = flaggems_vllm.create_mega_mhc_workspace(inputs[0].device)
        return partial(candidate, prepared=prepared, workspace=workspace)

    def compare(baseline, candidate, tokens, *, prepare=None):
        inputs = make_inputs(tokens)
        expected = reference(inputs)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            candidate = prepare_candidate(candidate, inputs, prepare)
            base_graph, base_output = capture(baseline, inputs, stream)
            test_graph, test_output = capture(candidate, inputs, stream)
            for _ in range(GRAPH_WARMUP):
                base_graph.replay()
                test_graph.replay()
            stream.synchronize()
            base_error = verify_outputs(base_output, expected)
            test_error = verify_outputs(test_output, expected)
            stream.synchronize()

            events = tuple(torch.cuda.Event(enable_timing=True) for _ in range(2))
            tasks = ((base_graph, []), (test_graph, []))
            for sample in range(SAMPLES):
                order = tasks if sample % 2 == 0 else reversed(tasks)
                for graph, times in order:
                    start, end = events
                    start.record(stream)
                    graph.replay()
                    end.record(stream)
                    end.synchronize()
                    times.append(start.elapsed_time(end) * 1000 / GRAPH_CALLS)

        latency_base = median(tasks[0][1])
        latency_test = median(tasks[1][1])
        return {
            "tokens": tokens,
            "baseline_us": latency_base,
            "flagtree_us": latency_test,
            "speedup": latency_base / latency_test,
            "baseline_max_error": base_error,
            "flagtree_max_error": test_error,
        }

    def compare_eager(baseline, candidate, tokens, *, prepare=None):
        import triton.testing

        inputs = make_inputs(tokens)
        expected = reference(inputs)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        samples = ([], [])
        with torch.cuda.stream(stream):
            candidate = prepare_candidate(candidate, inputs, prepare)
            operators = (baseline, candidate)
            errors = [verify_outputs(invoke(op, inputs), expected) for op in operators]
            stream.synchronize()
            for trial in range(EAGER_TRIALS):
                order = (0, 1) if (trial + tokens) % 2 == 0 else (1, 0)
                for index in order:
                    op = operators[index]
                    elapsed = triton.testing.do_bench(
                        lambda: invoke(op, inputs),
                        warmup=EAGER_WARMUP_MS,
                        rep=EAGER_MEASURE_MS,
                        return_mode="median",
                    )
                    samples[index].append(elapsed * 1000)

        latency_base, latency_test = map(median, samples)
        return {
            "tokens": tokens,
            "baseline_us": latency_base,
            "flagtree_us": latency_test,
            "speedup": latency_base / latency_test,
            "baseline_max_error": errors[0],
            "flagtree_max_error": errors[1],
            "baseline_trials_us": samples[0],
            "flagtree_trials_us": samples[1],
        }

    @torch.inference_mode()
    def _benchmark_hygon(baseline, prepare, versions):
        graph = Config.mode is BenchMode.CUDAGRAPH
        runner = compare if graph else compare_eager
        rows = []
        for tokens in CORE_TOKENS:
            row = runner(baseline, flaggems_vllm.mega_mhc, tokens, prepare=prepare)
            # The repository report stores latency in milliseconds.
            row["shape_detail"] = (tokens,)
            row["latency_base"] = row.pop("baseline_us") / 1000
            row["latency"] = row.pop("flagtree_us") / 1000
            rows.append(row)

        speedups = [row["speedup"] for row in rows]
        report = {
            "op_name": "megamhc",
            "dtype": str(torch.bfloat16),
            "level": BenchLevel.CORE.value,
            "mode": Config.mode.value,
            "variant": "prepared" if prepare else "raw",
            "device": torch.cuda.get_device_properties(0).gcnArchName,
            "baseline": "Hygon vLLM image: AITER post + pre + weighted RMSNorm",
            "baseline_image": os.environ.get("MEGAMHC_BASELINE_IMAGE"),
            "aiter_mhc_pre_kernel": os.environ.get("AITER_MHC_PRE_KERNEL", "auto"),
            "aiter_jit_code_object_version": (
                os.environ.get("AITER_CODE_OBJECT_VERSION")
                if os.environ.get("AITER_JIT_DIR")
                else None
            ),
            **versions,
            "arithmetic_mean_speedup": mean(speedups),
            "wins": sum(value > 1 for value in speedups),
            "result": rows,
        }
        if graph:
            report.update(
                graph_calls=GRAPH_CALLS, graph_warmup=GRAPH_WARMUP, samples=SAMPLES
            )
        else:
            report.update(
                eager_trials=EAGER_TRIALS,
                eager_warmup_ms=EAGER_WARMUP_MS,
                eager_measure_ms=EAGER_MEASURE_MS,
            )
        update_result("megamhc", report)
        emit_record_logger(json.dumps(report))

    def _run_hygon():
        if Config.mode not in (BenchMode.KERNEL, BenchMode.CUDAGRAPH):
            pytest.skip("MegaMHC supports --mode kernel and --mode cudagraph")
        if any(importlib.util.find_spec(name) is None for name in ("vllm", "aiter")):
            pytest.skip("Hygon MegaMHC requires vLLM and AITER")
        if torch.cuda.device_count() != 1:
            pytest.fail("Expose one Hygon DCU via HIP_VISIBLE_DEVICES")
        variant = os.environ.get("MEGAMHC_VARIANT", "raw")
        if variant not in {"raw", "prepared"}:
            pytest.fail("MEGAMHC_VARIANT must be raw or prepared")
        prepare = flaggems_vllm.mega_mhc_prepare if variant == "prepared" else None
        versions = _hygon_versions()
        arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
        with pytest.MonkeyPatch.context() as env:
            _configure_aiter(env, arch, versions)
            _benchmark_hygon(_hygon_baseline(), prepare, versions)


@pytest.mark.megamhc
def test_megamhc(monkeypatch):
    global _NATIVE

    if flaggems_vllm.vendor_name == "hygon":
        return _run_hygon()
    if flaggems_vllm.vendor_name == "enflame":
        if Config.mode is not BenchMode.KERNEL:
            raise ValueError("MegaMHC benchmark requires --mode kernel")
        # No vLLM tilelang baseline exists on GCU; measure the enflame Triton latency only.
        benchmark = MegaMHCBenchmark(
            op_name="megamhc",
            torch_op=None,
            gems_op=_candidate,
            dtypes=[torch.bfloat16],
        )
        benchmark.run()
        return
    if flaggems_vllm.vendor_name == "mthreads":
        _require_mp31()
    elif flaggems_vllm.vendor_name == "nvidia":
        if Config.mode is not BenchMode.KERNEL:
            raise ValueError("MegaMHC benchmark requires --mode kernel")
        if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9:
            pytest.skip("requires SM90")
        if not has_triton_tle(3, 6, 0):
            pytest.skip("requires FlagTree TLE >= 3.6")
        _configure_deep_gemm_toolkit(monkeypatch)
    else:
        pytest.skip(f"MegaMHC benchmark unavailable for {flaggems_vllm.vendor_name}")
    _NATIVE = _native_operator()
    if _NATIVE is None:
        pytest.skip("MegaMHC benchmark requires the vLLM production baseline")
    benchmark = MegaMHCBenchmark(
        op_name="megamhc",
        torch_op=_baseline,
        gems_op=_candidate,
        dtypes=[torch.bfloat16],
    )
    if flaggems_vllm.vendor_name == "mthreads" and Config.mode == BenchMode.CUDAGRAPH:
        with torch.musa.stream(torch.musa.Stream()):
            benchmark.run()
    else:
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
_THEAD_PREPACKED_TOKENS = tuple(sorted({*COMPREHENSIVE_TOKENS, 4096, 8192, 32768}))
_THEAD_ONLINE_TOKENS = (1, 24, 64, 128, 512, 1028, 2048, 3076, 4096, 8192, 16384, 32768)

requires_ppu = pytest.mark.skipif(
    flaggems_vllm.vendor_name != "thead" or not torch.cuda.is_available(),
    reason="requires T-Head PPU",
)


def _thead_split(*args, packed_fn=None):
    del packed_fn
    x, residual, post, comb, fn, scale, base, norm = args
    residual = flaggems_vllm.mhc_post(
        x, residual, post, comb, mix_layout=flaggems_vllm.MixLayout.TRANSPOSED
    )
    post, comb, y = flaggems_vllm.mhc_pre(residual, fn, scale, base, *PPU_EPS)
    return residual, post, comb, flaggems_vllm.mhc_rms_norm(y, norm, 1e-6)


def _thead_candidate(*args, packed_fn=None):
    return candidate(args, packed_fn=packed_fn)


class TheadMegaMHCBenchmark(base.Benchmark):
    DEFAULT_METRICS = ["latency_base", "latency", "speedup"]
    DEFAULT_DTYPES = [torch.bfloat16]
    DEFAULT_SHAPE_DESC = "T"
    DEFAULT_SHAPE_FILES = str(Path(__file__).with_name("core_shapes.yaml"))

    def __init__(self, *, prepacked):
        self.prepacked = prepacked
        tokens = CORE_TOKENS
        if Config.bench_level is BenchLevel.COMPREHENSIVE:
            tokens = _THEAD_PREPACKED_TOKENS if prepacked else _THEAD_ONLINE_TOKENS
        self.DEFAULT_SHAPES = [(value,) for value in tokens]
        super().__init__(
            op_name="megamhc_prepacked" if prepacked else "megamhc",
            torch_op=_thead_split,
            gems_op=_thead_candidate,
        )

    def get_input_iter(self, dtype):
        assert dtype is torch.bfloat16
        for (tokens,) in self.shapes:
            args = make_ppu_inputs(tokens, 4096, 4)
            if self.prepacked:
                # Prepare fixed weights outside both event timing and Graph capture.
                packed = flaggems_vllm.pack_mega_mhc_weights(args[4])
                yield (*args, {"packed_fn": packed})
            else:
                yield args

    def record_shapes(self, x, *args, **kwargs):
        return (x.shape[0],)


@pytest.mark.parametrize("prepacked", [False, True], ids=["online", "prepacked"])
@pytest.mark.megamhc
@requires_ppu
def test_mega_mhc_thead(prepacked):
    TheadMegaMHCBenchmark(prepacked=prepacked).run()


class MetaXMegaMHCBenchmark(MegaMHCBenchmark):
    def get_input_iter(self, dtype):
        from tests.test_megamhc import make_metax_inputs

        assert dtype is torch.bfloat16
        for (tokens,) in self.shapes:
            values = make_metax_inputs(tokens)
            fn = values[4]
            prepared = flaggems_vllm.mega_mhc_prepare(fn, max_decode_tokens=128)
            yield (*values, {"prepared": prepared})


@pytest.mark.megamhc(recommended_shapes=CORE_TOKENS, shape_desc="T")
def test_megamhc_metax():
    if flaggems_vllm.vendor_name != "metax" or not torch.cuda.is_available():
        pytest.skip("MegaMHC requires a MetaX C550")
    if Config.mode not in (BenchMode.KERNEL, BenchMode.CUDAGRAPH):
        pytest.skip("MegaMHC supports --mode kernel and --mode cudagraph")
    if torch.cuda.device_count() != 1:
        pytest.fail("Expose one MetaX C550 via CUDA_VISIBLE_DEVICES")

    from tests.test_megamhc import invoke_metax

    try:
        from vllm_metax.model_executor.kernels.mhc.tilelang import (
            mhc_fused_post_pre_tilelang,
        )
    except ImportError as error:
        raise RuntimeError(
            "The MegaMHC comparison requires vllm-metax with "
            "mhc_fused_post_pre_tilelang and its dependencies in this Python environment."
        ) from error

    def baseline(*values, prepared):
        del prepared
        return invoke_metax(mhc_fused_post_pre_tilelang, values)

    def candidate(*values, prepared):
        return invoke_metax(flaggems_vllm.mega_mhc, values, prepared=prepared)

    benchmark = MetaXMegaMHCBenchmark(
        op_name="megamhc",
        torch_op=baseline,
        gems_op=candidate,
        dtypes=[torch.bfloat16],
    )
    benchmark.run()
