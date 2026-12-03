# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
"""Device Event timing: 10 warmups, mean of 50 timed calls, without Graph capture.

Fixed call counts apply to both Gems and native vLLM. State resets are outside events.
Historical baselines must be recollected with the matching Event mean protocol.
"""

import hashlib
import importlib.metadata
import json
import math
import os
import re
import statistics
from functools import lru_cache
from pathlib import Path

import pytest
import torch
import triton
import yaml

import flaggems_vllm as gems
from baseline import moe_permute as workload
from benchmark.base import Benchmark
from benchmark.conftest import (
    NVIDIA_REFERENCE_CHIPS,
    Config,
    report_below_target,
    update_result,
)
from benchmark.consts import (
    BenchLevel,
    _chip_matches,
    chip_scaling_factor,
    lookup_base_record_ex,
)
from benchmark.utils import TIMED_CALLS, TIMING_PROTOCOL, WARMUP_CALLS, event_samples
from flaggems_vllm import MoEPermuteScratch, moe_permute

device_fn = gems.runtime.torch_device_fn
MIN_NORMALIZED_SPEEDUP = 0.9
REPORT_ONLY_THRESHOLDS = {
    "mthreads": MIN_NORMALIZED_SPEEDUP,
    "thead": 0.95,
    "ascend": 0.95,
}
EQUIVALENT_VENDORS = ("mthreads", "thead", "metax", "hygon", "ascend")
HYGON_TARGET = "BW1000"

pytestmark = pytest.mark.moe_permute


@pytest.fixture(scope="module", autouse=True)
def _require_accelerator():
    if gems.device == "cpu" or not device_fn.is_available():
        pytest.fail(
            "moe_permute benchmark requires an available accelerator", pytrace=False
        )


def _positive_finite(value):
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value > 0
    )


def _hygon_target(device_name):
    # DTK can report only the BW family on this BW1000-only workload.
    if device_name.strip().upper() == "BW" or re.search(
        rf"\b{HYGON_TARGET}\b", device_name, re.IGNORECASE
    ):
        return HYGON_TARGET
    raise ValueError(f"Hygon moe_permute targets {HYGON_TARGET}, got {device_name!r}")


def _input_specs(data):
    return {
        name: (
            dict(shape=list(t.shape), stride=list(t.stride()), dtype=str(t.dtype))
            if isinstance(t, torch.Tensor)
            else None
        )
        for name in ("hidden_states", "topk_ids", "a1q_scale", "expert_map")
        for t in (data[name],)
    }


def _event_name():
    if gems.vendor_name == "ascend":
        return "Ascend NPU Event (torch.npu.Event)"
    if gems.vendor_name == "mthreads":
        return "MUSA Event"
    if gems.vendor_name == "thead":
        return "PPU Event (torch.cuda.Event)"
    if gems.vendor_name == "metax":
        return "MetaX Event (torch.cuda.Event)"
    if gems.vendor_name == "hygon":
        return "Hygon Event (torch.cuda.Event)"
    return "CUDA Event"


def _event_api():
    if gems.vendor_name == "ascend":
        if device_fn.Event is not torch.npu.Event:
            raise RuntimeError("Ascend moe_permute requires torch.npu.Event")
        return "torch.npu.Event"
    return f"{device_fn.__name__}.Event"


@lru_cache(None)
def _equivalent_environment():
    versions = {}
    packages = ("flagtree", "vllm")
    if gems.vendor_name == "ascend":
        packages += ("torch-npu",)
    else:
        packages += ("torch_musa",)
    if gems.vendor_name == "metax":
        packages += ("vllm-metax", "mcoplib")
    for package in packages:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    repo = Path(__file__).resolve().parents[1]
    backend = repo / f"src/flaggems_vllm/runtime/backend/_{gems.vendor_name}"
    paths = (
        Path(__file__).resolve(),
        Path(workload.__file__).resolve(),
        repo / "src/flaggems_vllm/ops/moe_permute.py",
        backend / "ops/moe_permute.py",
        backend / "ops/__init__.py",
        backend / "tune_configs.yaml",
        repo / "src/flaggems_vllm/runtime/backend/_nvidia/tune_configs.yaml",
    )
    environment = dict(
        torch=torch.__version__,
        torch_distribution=importlib.metadata.version("torch"),
        triton=triton.__version__,
        backend=gems.vendor_name,
        event_api=_event_api(),
        cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
        musa_visible_devices=os.environ.get("MUSA_VISIBLE_DEVICES"),
        cuda_runtime_version=getattr(torch.version, "cuda", None),
        musa_sdk_version=getattr(torch.version, "musa", None),
        **versions,
        source_sha256={
            str(p.relative_to(repo)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in paths
            if p.is_file()
        },
    )
    if gems.vendor_name == "hygon":
        environment.update(
            hip_runtime_version=getattr(torch.version, "hip", None),
            hip_visible_devices=os.environ.get("HIP_VISIBLE_DEVICES"),
            configured_chip=HYGON_TARGET,
        )
    elif gems.vendor_name == "ascend":
        environment.update(
            cann_version=getattr(torch.version, "cann", None),
            npu_device=device_fn.current_device(),
            ascend_rt_visible_devices=os.environ.get("ASCEND_RT_VISIBLE_DEVICES"),
        )
    return environment


def _equivalent_baseline(binding, dtype, data, details):
    """Validate the exact case and concrete chip before timing or normalizing.

    MoE records predate Mamba's status/graph fields. Their explicit no-Graph
    timing protocol, positive latency, complete config and absent error fields
    establish validity; an explicit unsuccessful status is still rejected.
    """
    baseline = Config.base_data
    record, reason = lookup_base_record_ex(baseline, "moe_permute", dtype, details)
    if record is None:
        raise RuntimeError(
            "MoE vendor-native unavailable; provide a matching NVIDIA baseline record "
            f"through --base-data ({reason})"
        )
    if (
        record.get("status") not in (None, "success")
        or record.get("error")
        or record.get("error_msg")
        or not _positive_finite(record.get("latency_ms"))
    ):
        raise ValueError(
            "MoE baseline record is unsuccessful or has invalid latency_ms"
        )
    if (
        record.get("timing_protocol") != TIMING_PROTOCOL
        or record.get("graph", False) is not False
    ):
        raise ValueError("MoE baseline must use matching no-Graph Event mean timing")
    if gems.vendor_name == "ascend" and record.get("timing_device") != "CUDA Event":
        raise ValueError("Ascend MoE comparison requires a CUDA Event baseline latency")
    expected = workload.reference_config(binding, dtype)
    recorded = record.get("config", {})
    for name, value in expected.items():
        if name not in recorded or recorded[name] != value:
            raise ValueError(f"MoE baseline config mismatch at {name}")
    if _input_specs(data) != expected["inputs"]:
        raise ValueError(
            "MoE actual input shape/stride/dtype differs from baseline config.inputs"
        )
    for name, value in (
        ("n_expert", expected["dims"]["E"]),
        ("n_local_expert", expected["dims"]["E"] // expected["dims"]["EP"]),
    ):
        if data[name] != value:
            raise ValueError(f"MoE actual {name} differs from the baseline workload")
    factors = baseline.get("_scaling_factors", {})
    scaling_reference = factors.get("reference_chip")
    if scaling_reference not in NVIDIA_REFERENCE_CHIPS:
        raise ValueError(
            f"Unsupported MoE scaling reference_chip: {scaling_reference!r}"
        )
    collection = baseline["moe_permute"].get("_collection", {})
    reference_gpu = (
        collection.get("environment", {}).get("hardware", {}).get("gpu", {}).get("name")
    )
    reference_chip = collection.get("reference_chip")
    if reference_chip is None:
        reference_chip = next(
            (
                name
                for name in NVIDIA_REFERENCE_CHIPS
                if _chip_matches(name, reference_gpu)
            ),
            scaling_reference,
        )
    if reference_chip not in NVIDIA_REFERENCE_CHIPS:
        raise ValueError(f"Unsupported MoE latency reference_chip: {reference_chip!r}")
    if reference_gpu and not _chip_matches(reference_chip, reference_gpu):
        raise ValueError(
            f"MoE latency collection GPU {reference_gpu!r} does not match {reference_chip}"
        )
    target = _hygon_target(details["gpu"]) if gems.vendor_name == "hygon" else None
    chip = next(
        (
            c
            for c in factors.get("chips", [])
            if c.get("vendor") == gems.vendor_name
            and (
                c.get("chip", "").upper() == target
                if target
                else _chip_matches(c.get("chip"), details["gpu"])
            )
        ),
        None,
    )
    if chip is None:
        raise ValueError(
            f"MoE baseline has no exact hardware factor for {target or details['gpu']}"
        )
    factor = chip_scaling_factor(chip, record.get("bottle_neck_unit"), dtype)
    if not _positive_finite(factor):
        raise ValueError("MoE hardware factor must be present, positive and finite")
    # optest can combine H100 latency records with a table normalized to H800.
    # (target / table reference) / (collector / table reference) = target / collector.
    if reference_chip != scaling_reference:
        collector = next(
            (
                c
                for c in factors["chips"]
                if c.get("vendor") == "nvidia" and c.get("chip") == reference_chip
            ),
            {},
        )
        collector_factor = chip_scaling_factor(
            collector, record["bottle_neck_unit"], dtype
        )
        if not _positive_finite(collector_factor):
            raise ValueError(
                f"Missing valid {reference_chip} hardware factor for {record['bottle_neck_unit']} and {dtype}"
            )
        factor /= collector_factor
    details.update(
        performance_reference=f"{reference_chip} baseline",
        comparison_source=f"{reference_chip} hardware-normalized",
        reference_chip=reference_chip,
        scaling_reference_chip=scaling_reference,
        target_chip=chip["chip"],
        hardware_factor=factor,
        factor_source=factors.get("source_specs"),
        baseline_latency_ms=record["latency_ms"],
        baseline_bottleneck=record["bottle_neck_unit"],
        baseline_geometry="MATCHED",
        baseline_timing_protocol=record["timing_protocol"],
        baseline_collection=collection,
    )
    if reference_chip == "H100":
        details.update(h100_latency_ms=record["latency_ms"], h100_collection=collection)
    return record["latency_ms"], factor


class MoEPermuteBenchmark(Benchmark):
    def __init__(self, reuse):
        self.reuse = reuse
        self.measurements = []
        self.baseline_sha256 = None
        native = None if gems.vendor_name in EQUIVALENT_VENDORS else workload.native()
        if native is None and gems.vendor_name not in EQUIVALENT_VENDORS:
            raise RuntimeError(workload.NATIVE_UNAVAILABLE_REASON)
        super().__init__(
            op_name="moe_permute",
            torch_op=native,
            gems_op=self.candidate,
            dtypes=workload.DTYPES,
        )

    def set_shapes(self, shape_file_path=None):
        self.shapes = workload.benchmark_bindings("legacy", self.reuse)
        path = Path(shape_file_path or Config.shape_file).resolve()
        default = Path(__file__).with_name("core_shapes.yaml").resolve()
        if Config.bench_level == BenchLevel.CORE or path != default:
            with path.open() as stream:
                names = yaml.safe_load(stream)["moe_permute"]["shapes"]
            by_name = {b["case"][0]: b for b in self.shapes}
            self.shapes = [by_name[name] for (name,) in names]
        self.to_bench_dtypes = [
            dtype
            for dtype in self.to_bench_dtypes
            if any(dtype in workload.dtypes_for(binding) for binding in self.shapes)
        ]
        if not self.to_bench_dtypes:
            raise ValueError("No selected dtype is covered by the requested MoE shapes")

    def candidate(self, **data):
        if self.reuse:
            data["scratch"] = self.gems_scratch
        return moe_permute(**data)

    def get_input_iter(self, dtype):
        for binding in self.shapes:
            if dtype not in workload.dtypes_for(binding):
                continue
            _, data = workload.build_inputs(binding, dtype, self.device)
            self.current_binding = binding
            if self.reuse:
                e, local = data["n_expert"], data["n_local_expert"]
                self.gems_scratch = (
                    data["scratch"]
                    if gems.vendor_name in EQUIVALENT_VENDORS
                    else MoEPermuteScratch(e, local, data["hidden_states"].device)
                )
            if gems.vendor_name in EQUIVALENT_VENDORS:
                # Compilation, autotuning and persistent-capacity growth are
                # outside Event intervals. There is no PyTorch perf reference.
                self.candidate(**data)
            elif binding["suite"] == "legacy":
                self.torch_op(**data)
                self.candidate(**data)
            else:
                expected = self.torch_op(**data)
                actual = self.candidate(**data)
                valid = expected[2][-1].item()
                for i in (0, 2, 3, 4):
                    a, b = actual[i], expected[i]
                    if i == 0:
                        a, b = a[:valid], b[:valid]
                    torch.testing.assert_close(
                        a.contiguous().view(torch.uint8),
                        b.contiguous().view(torch.uint8),
                        rtol=0,
                        atol=0,
                    )
            yield (data,)

    def record_shapes(self, *args, **kwargs):
        config = (
            workload.reference_config
            if gems.vendor_name in EQUIVALENT_VENDORS
            else workload.config
        )
        self.current_details = config(
            self.current_binding, kwargs["hidden_states"].dtype
        )
        self.current_details.update(
            graph=False,
            timing_protocol=TIMING_PROTOCOL,
            timing_device=_event_name(),
            timing_api=_event_api(),
            warmup_calls=WARMUP_CALLS,
            timed_calls=TIMED_CALLS,
            aggregation="mean",
        )
        return self.current_details

    def get_baseline_scaling_factor(self, record, dtype):
        if gems.vendor_name in EQUIVALENT_VENDORS:
            return self.current_details["hardware_factor"]
        return super().get_baseline_scaling_factor(record, dtype)

    def get_latency(self, op, **data):
        if gems.vendor_name not in EQUIVALENT_VENDORS:
            return statistics.mean(event_samples(lambda: op(**data), device_fn))
        if Config.mode.value != "kernel":
            raise ValueError(
                "MoE equivalent performance requires --mode kernel, without Graph"
            )
        details = self.current_details
        details.update(
            backend=gems.vendor_name,
            gpu=device_fn.get_device_name(),
            timing_device=_event_name(),
            accuracy="NOT_RUN (separate correctness suite)",
            accuracy_reference=None,
            correctness_test="tests/test_moe_permute.py",
            input_generator=(
                f"seeded {gems.vendor_name} device tensors"
                if self.current_binding["suite"] == "legacy"
                else "CPU softmax/topk/quantization fixture, outside timing"
            ),
            baseline_input_content="not recorded; geometry and routing profile matched",
        )
        dtype = data["hidden_states"].dtype
        if (
            gems.vendor_name == "ascend"
            and self.current_binding["suite"] == "legacy"
            and dtype in (torch.float8_e4m3fn, torch.float8_e5m2)
        ):
            details["input_generator"] = "seeded CPU FP8 tensors copied to NPU"
        try:
            base_ms, factor = _equivalent_baseline(
                self.current_binding, dtype, data, details
            )
            if self.baseline_sha256 is None:
                self.baseline_sha256 = hashlib.sha256(
                    json.dumps(Config.base_data, sort_keys=True).encode()
                ).hexdigest()
            details.update(
                baseline_content_sha256=self.baseline_sha256,
                environment=_equivalent_environment(),
            )
            samples = event_samples(lambda: op(**data), device_fn)
            if not samples or not all(_positive_finite(v) for v in samples):
                raise ValueError("MoE device Event samples must be positive and finite")
            latency = statistics.mean(samples)
            quintiles = (
                statistics.quantiles(samples, n=5, method="inclusive")
                if len(samples) > 1
                else [latency] * 4
            )
            normalized = base_ms / latency / factor
            threshold = REPORT_ONLY_THRESHOLDS.get(
                gems.vendor_name, MIN_NORMALIZED_SPEEDUP
            )
            details.update(
                gems_latency_ms=latency,
                sample_count=len(samples),
                sample_min_ms=min(samples),
                sample_p20_ms=quintiles[0],
                sample_p80_ms=quintiles[-1],
                sample_max_ms=max(samples),
                sample_preview_ms=samples[:8],
                samples_ms=list(samples),
                raw_speedup=base_ms / latency,
                normalized_speedup=normalized,
                performance_threshold=threshold,
                performance_status=(
                    "PASS" if normalized >= threshold else "BELOW_TARGET"
                ),
            )
            self.measurements.append(details)
            status = (
                ""
                if gems.vendor_name in REPORT_ONLY_THRESHOLDS
                else f" {details['performance_status']}"
            )
            print(
                f"[equivalent] {details['baseline_key']} {dtype}: "
                f"{details['reference_chip']}={base_ms:.6f}ms {gems.vendor_name}={latency:.6f}ms "
                f"bottleneck={details['baseline_bottleneck']} factor={factor:.6f} "
                f"speedup={normalized:.3f}{status}"
            )
            return latency
        except Exception as exc:
            details.update(performance_status="ERROR", error_msg=str(exc))
            raise


def _record_performance_summary(bench):
    threshold = REPORT_ONLY_THRESHOLDS.get(gems.vendor_name, MIN_NORMALIZED_SPEEDUP)
    summary = Config.performance_summaries.setdefault(
        "moe_permute",
        dict(
            backend_label={
                "mthreads": "MThreads",
                "thead": "PPU",
                "ascend": "Ascend",
                "hygon": "Hygon",
            }[gems.vendor_name],
            threshold=threshold,
            measured_points=0,
            below_threshold=[],
        ),
    )
    summary["measured_points"] += len(bench.measurements)
    for row in bench.measurements:
        if row["normalized_speedup"] < threshold:
            summary["below_threshold"].append(
                {
                    name: row[name]
                    for name in (
                        "baseline_key",
                        "dims",
                        "dtype",
                        "scratch",
                        "reference_chip",
                        "baseline_latency_ms",
                        "gems_latency_ms",
                        "hardware_factor",
                        "normalized_speedup",
                    )
                }
            )


def _run_benchmark(bench):
    if gems.vendor_name not in EQUIVALENT_VENDORS or Config.query:
        return bench.run()
    try:
        bench.run()
    except (Exception, pytest.fail.Exception) as exc:
        details = dict(getattr(bench, "current_details", {}))
        details.update(performance_status="ERROR", error_msg=str(exc))
        update_result("moe_permute", details)
        raise
    finally:
        if gems.vendor_name in REPORT_ONLY_THRESHOLDS or gems.vendor_name == "hygon":
            _record_performance_summary(bench)
    if not bench.measurements:
        pytest.fail("MoE equivalent performance requires a measured Gems latency")
    if gems.vendor_name in REPORT_ONLY_THRESHOLDS:
        # Slow points are reported once at session end, without failing pytest.
        return
    below = [r for r in bench.measurements if r["performance_status"] != "PASS"]
    if below:
        worst = min(below, key=lambda r: r["normalized_speedup"])
        report_below_target(
            f"{len(below)}/{len(bench.measurements)} MoE points below "
            f"{MIN_NORMALIZED_SPEEDUP}; worst {worst['baseline_key']} {worst['dtype']}: "
            f"normalized speedup={worst['normalized_speedup']:.4f}"
        )


@pytest.mark.op_timeout(12600)
@pytest.mark.parametrize("reuse", [False, True], ids=["allocate", "scratch"])
def test_moe_permute(reuse):
    _run_benchmark(MoEPermuteBenchmark(reuse))


class VLLM032MoEPermuteBenchmark(MoEPermuteBenchmark):
    """Upstream correctness shapes and model-dependent benchmark batch sweep.

    The input workload follows vLLM 0.32; timing uses the requested repository
    mode. In particular --mode kernel does not capture a CUDA graph.
    """

    def __init__(self, reuse, suite, config_path):
        self.suite = suite
        self.config_path = config_path
        self.model = workload.model_config(config_path)
        super().__init__(reuse)
        binding = workload.benchmark_bindings(suite, reuse, config_path)[0]
        self.suite_dtype = workload.dtypes_for(binding)[0]

    def set_dtypes(self, user_desired_dtypes):
        if user_desired_dtypes and self.suite_dtype not in user_desired_dtypes:
            raise ValueError(
                f"{self.suite}: dtype {self.suite_dtype} excluded by --dtypes"
            )
        self.to_bench_dtypes = [self.suite_dtype]

    def set_shapes(self, shape_file_path=None):
        self.shapes = workload.benchmark_bindings(
            self.suite, self.reuse, self.config_path
        )


@pytest.mark.parametrize("reuse", [False, True], ids=["allocate", "scratch"])
@pytest.mark.parametrize("suite", ["test_matrix", "auto", "fp8_w8a8", "int8_w8a16"])
def test_moe_permute_vllm032(reuse, suite, request):
    _run_benchmark(
        VLLM032MoEPermuteBenchmark(
            reuse, suite, request.config.getoption("--moe-model-config")
        )
    )
