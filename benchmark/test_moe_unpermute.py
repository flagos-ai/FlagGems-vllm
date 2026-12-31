# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
"""MoE unpermute timing with recorded NVIDIA Event baselines.

Ascend uses do_bench_npu device-kernel means with 5 warmups and 30 active calls.
Hygon uses triton.testing.do_bench with CLI duration budgets and median latency.
PPU uses 10 warmups and the median of 50 device Event intervals.
Other backends use 10 warmups and the mean of 50 device Event intervals.
"""

import hashlib
import importlib.metadata
import json
import math
import os
import statistics
from functools import lru_cache
from importlib.metadata import version
from pathlib import Path

import pytest
import torch
import triton

import flaggems_vllm as gems
from baseline import moe_unpermute as workload
from benchmark.base import Benchmark
from benchmark.conftest import NVIDIA_REFERENCE_CHIPS, Config, update_result
from benchmark.consts import (
    BenchLevel,
    BenchMode,
    _chip_matches,
    collector_relative_scaling_factor,
    lookup_base_record_ex,
)
from benchmark.utils import (
    ASCEND_PROFILER_API,
    ASCEND_PROFILER_PROTOCOL,
    ASCEND_TIMED_CALLS,
    ASCEND_WARMUP_CALLS,
    ascend_profiler_latency,
    event_samples,
)
from flaggems_vllm import moe_unpermute, vendor_name

device_fn = gems.runtime.torch_device_fn
MIN_NORMALIZED_SPEEDUP = 0.9
REPORT_ONLY_THRESHOLDS = {"thead": 0.95, "ascend": 0.95}
PLATFORM_NAMES = {
    "mthreads": "MUSA",
    "thead": "PPU",
    "metax": "MetaX",
    "hygon": "Hygon",
    "ascend": "Ascend",
}
EQUIVALENT_VENDORS = tuple(PLATFORM_NAMES)
PPU_EVENT_PROTOCOL = "no-graph-device-event-reset-outside-10warmup-50sample-median"
TRITON_BENCH_API = "triton.testing.do_bench"
TRITON_BENCH_PROTOCOL = "no-graph-triton-do-bench-median"

pytestmark = [
    pytest.mark.moe_unpermute,
    pytest.mark.usefixtures("require_moe_unpermute_accelerator"),
]


def _positive_finite(value):
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value > 0
    )


def _compact_ascend_report(details):
    """Keep the public performance report focused on cases and measurements."""
    for name in tuple(details):
        if "timing" in name or name in (
            "comparison_sampling",
            "environment",
            "baseline_collection",
            "h100_collection",
            "h100_event_latency_ms",
            "h100_ncu_kernel_latency_ms",
            "baseline_ncu_kernel_latency_ms",
            "gems_samples_ms",
            "sample_min_ms",
            "sample_max_ms",
            "samples_available",
        ):
            details.pop(name)


def _input_specs(data):
    return {
        name: (
            dict(shape=list(t.shape), stride=list(t.stride()), dtype=str(t.dtype))
            if isinstance(t, torch.Tensor)
            else None
        )
        for name, t in data.items()
    }


def _event_name(vendor):
    if vendor == "ascend":
        return "Ascend NPU Event (torch.npu.Event)"
    if vendor == "mthreads":
        return "MUSA Event"
    return f"{PLATFORM_NAMES[vendor]} Event (torch.cuda.Event)"


def _event_api(vendor):
    if vendor == "ascend":
        if device_fn.Event is not torch.npu.Event:
            raise RuntimeError("Ascend moe_unpermute requires torch.npu.Event")
        return "torch.npu.Event"
    module = getattr(
        device_fn,
        "__name__",
        "torch.musa" if vendor == "mthreads" else "torch.cuda",
    )
    return f"{module}.Event"


def _timing_api(vendor):
    if vendor == "hygon":
        return TRITON_BENCH_API
    if vendor == "ascend":
        return ASCEND_PROFILER_API
    return _event_api(vendor)


@lru_cache(None)
def _equivalent_environment(vendor):
    packages = {}
    package_names = (
        "torch-npu" if vendor == "ascend" else "torch_musa",
        "flagtree",
        "vllm",
    )
    if vendor == "metax":
        package_names += ("vllm-metax", "mcoplib")
    for package in package_names:
        try:
            packages[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            packages[package] = None
    repo = Path(__file__).resolve().parents[1]
    backend = repo / f"src/flaggems_vllm/runtime/backend/_{vendor}"
    paths = [
        Path(__file__).resolve(),
        Path(workload.__file__).resolve(),
        repo / "src/flaggems_vllm/ops/moe_unpermute.py",
        backend / "ops/moe_unpermute.py",
        backend / "ops/__init__.py",
        backend / "tune_configs.yaml",
        repo / "benchmark/core_shapes.yaml",
        repo / "benchmark/utils.py",
    ]
    environment = {}
    if vendor in ("hygon", "ascend"):
        # Model fixtures use the backend's permute implementation before timing.
        paths.extend(
            [
                backend / "ops/moe_permute.py",
                repo / "baseline/moe_permute.py",
            ]
        )
    if vendor == "ascend":
        environment.update(
            cann_version=getattr(torch.version, "cann", None),
            npu_device=device_fn.current_device(),
            ascend_rt_visible_devices=os.environ.get("ASCEND_RT_VISIBLE_DEVICES"),
            task_queue_enable=os.environ.get("TASK_QUEUE_ENABLE"),
        )
    if vendor == "hygon":
        environment.update(
            hip_runtime_version=torch.version.hip,
            hip_visible_devices=os.environ.get("HIP_VISIBLE_DEVICES"),
            configured_chip=os.environ.get("HYGON_CHIP_MODEL"),
        )
    if vendor == "metax":
        environment.update(
            maca_runtime_version=getattr(torch.version, "maca", None),
            maca_visible_devices=os.environ.get("MACA_VISIBLE_DEVICES"),
        )
    return dict(
        torch=torch.__version__,
        triton=triton.__version__,
        backend=vendor,
        event_api=None if vendor == "ascend" else _event_api(vendor),
        benchmark_api=_timing_api(vendor),
        cuda_runtime_version=getattr(torch.version, "cuda", None),
        cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
        musa_visible_devices=os.environ.get("MUSA_VISIBLE_DEVICES"),
        musa_sdk_version=getattr(torch.version, "musa", None),
        **packages,
        **environment,
        source_sha256={
            str(p.relative_to(repo)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in paths
        },
    )


def _equivalent_baseline(binding, dtype, data, details):
    """Require matching NVIDIA Event timing and this concrete chip's factor."""
    baseline = Config.base_data
    record, reason = lookup_base_record_ex(baseline, "moe_unpermute", dtype, details)
    if record is None:
        raise RuntimeError(
            "moe_unpermute vendor-native unavailable; provide a matching NVIDIA "
            f"record through --base-data ({reason})"
        )
    if (
        record.get("status") not in (None, "success")
        or record.get("error")
        or record.get("error_msg")
    ):
        raise ValueError("Unpermute NVIDIA record has invalid status")
    event_ms = record.get("latency_ms")
    if not _positive_finite(event_ms):
        raise ValueError(
            "Unpermute NVIDIA Event latency_ms must be positive and finite"
        )
    expected = workload.config(binding, dtype)
    timing = expected["timing"]
    if vendor_name == "ascend" and not {
        "graph",
        "timing_device",
        "warmup_calls",
        "timed_calls",
        "aggregation",
    }.issubset(record):
        raise ValueError(
            "Ascend comparison requires an explicit NVIDIA CUDA Event protocol"
        )
    if (
        record.get("graph", False) is not False
        or record.get("timing_protocol") != workload.NO_GRAPH_PROTOCOL
        or record.get("timing_device", "CUDA Event") != "CUDA Event"
        or any(
            field in record and record[field] != timing[field]
            for field in ("warmup_calls", "timed_calls", "aggregation")
        )
    ):
        raise ValueError(
            "Unpermute NVIDIA baseline requires the matching no-Graph source workload"
        )
    recorded = record.get("config", {})
    for name, value in expected.items():
        if name not in recorded or recorded[name] != value:
            raise ValueError(f"Unpermute NVIDIA config mismatch at {name}")
    if _input_specs(data) != expected["inputs"]:
        raise ValueError(
            "Unpermute actual input shape/stride/dtype differs from baseline config"
        )
    factors = baseline.get("_scaling_factors", {})
    collection = baseline["moe_unpermute"].get("collection_environment", {})
    reference_gpu = collection.get("hardware", {}).get("gpu", {}).get("name")
    scaling_reference = factors.get("reference_chip")
    if scaling_reference not in NVIDIA_REFERENCE_CHIPS:
        raise ValueError(
            f"Unsupported unpermute scaling reference_chip: {scaling_reference!r}"
        )
    reference_chip = next(
        (name for name in NVIDIA_REFERENCE_CHIPS if _chip_matches(name, reference_gpu)),
        None,
    )
    if reference_chip is None:
        raise ValueError(f"Unknown unpermute latency collection GPU: {reference_gpu!r}")
    chip = next(
        (
            c
            for c in factors.get("chips", [])
            if c.get("vendor") == vendor_name
            and _chip_matches(c.get("chip"), details["gpu"])
        ),
        None,
    )
    if chip is None:
        if vendor_name == "hygon" and details["gpu"].strip().upper() == "BW":
            raise ValueError("Set HYGON_CHIP_MODEL to the board model in --base-data")
        raise ValueError(f"Unpermute has no exact hardware factor for {details['gpu']}")
    factor = collector_relative_scaling_factor(
        factors, chip, reference_chip, record.get("bottle_neck_unit"), dtype
    )
    target_platform = PLATFORM_NAMES[vendor_name]
    baseline_sampling = f"{reference_chip}: mean of 50 Event intervals, 10 warmups"
    if vendor_name == "thead":
        comparison_sampling = (
            f"{baseline_sampling}. PPU uses the median of 50 Event intervals "
            "after 10 warmups with output reset outside timing."
        )
    elif vendor_name == "hygon":
        comparison_sampling = (
            f"{baseline_sampling}. Hygon uses the {TRITON_BENCH_API} median."
        )
    elif vendor_name == "ascend":
        comparison_sampling = (
            f"{baseline_sampling}; {target_platform}: mean device-kernel duration over "
            f"{ASCEND_TIMED_CALLS} active calls, {ASCEND_WARMUP_CALLS} warmups"
        )
    else:
        comparison_sampling = (
            f"{reference_chip} and {target_platform}: mean of 50 Event "
            "intervals, 10 warmups, reset outside timing"
        )
    details.update(
        performance_reference=f"{reference_chip} baseline",
        comparison_source=f"{reference_chip} hardware-normalized",
        reference_chip=reference_chip,
        scaling_reference_chip=scaling_reference,
        target_chip=chip["chip"],
        hardware_factor=factor,
        factor_source=factors.get("source_specs"),
        baseline_latency_ms=event_ms,
        baseline_latency_field="latency_ms",
        baseline_ncu_kernel_latency_ms=record.get("ncu_kernel_latency_ms"),
        baseline_kernel_count=record.get("num_kernels"),
        baseline_timing_device="CUDA Event",
        comparison_sampling=comparison_sampling,
        comparison_timing_compatible=vendor_name not in ("ascend", "hygon", "thead"),
        baseline_bottleneck=record["bottle_neck_unit"],
        baseline_geometry="MATCHED",
        baseline_timing_protocol=record["timing_protocol"],
        baseline_source_timing_protocol=record["timing_protocol"],
        baseline_collection=collection,
    )
    if reference_chip == "H100":
        details.update(
            h100_latency_ms=event_ms,
            h100_latency_field="latency_ms",
            h100_event_latency_ms=event_ms,
            h100_ncu_kernel_latency_ms=record.get("ncu_kernel_latency_ms"),
            h100_collection=collection,
        )
    return event_ms, factor


def event_latency(op, args, kwargs, warmup=10, repetitions=50):
    """Aggregate 50 Event intervals and retain the samples in acquisition order."""
    out = kwargs["out"]
    saved = out.clone()
    with device_fn.device(out.device):
        samples = event_samples(
            lambda: op(*args, **kwargs), device_fn, lambda: out.copy_(saved)
        )
    aggregate = statistics.median if vendor_name == "thead" else statistics.mean
    return aggregate(samples), samples


def profiler_latency(op, args, kwargs):
    """Mean summed kernel duration per call using Ascend's profiler helper."""
    out = kwargs["out"]
    with device_fn.device(out.device):
        saved = out.clone()
        try:
            return ascend_profiler_latency(lambda: op(*args, **kwargs))
        finally:
            # Restoration runs after the profiler stops collecting device tasks.
            out.copy_(saved)
            device_fn.synchronize()


def kernel_latency(op, args, kwargs, warmup=10, repetitions=50):
    """Measure a public operator call with the selected backend timer."""
    if vendor_name == "hygon":
        out = kwargs["out"]
        with device_fn.device(out.device):
            saved = out.clone()
            try:
                # Unpermute overwrites out, so repeated calls reuse it directly.
                return triton.testing.do_bench(
                    lambda: op(*args, **kwargs),
                    warmup=Config.warm_up,
                    rep=Config.repetition,
                    return_mode="median",
                )
            finally:
                out.copy_(saved)
                device_fn.synchronize()
    if vendor_name == "ascend":
        return profiler_latency(op, args, kwargs)
    return event_latency(op, args, kwargs)[0]


def kernel_config(binding, dtype):
    config = workload.config(binding, dtype)
    config["baseline_key"] += "-event-mean-live"
    config["timing"] = dict(
        protocol="no-graph-device-event-reset-outside-10warmup-50sample-mean",
        cuda_graph=False,
        warmup_calls=10,
        timed_calls=50,
        aggregation="mean",
        unit="ms",
        comparison="live-vllm-0.32.0",
        hardware_scaling=False,
        reset="outside Event interval",
    )
    return config


class MoEUnpermuteBenchmark(Benchmark):
    def __init__(self):
        self.measurements = []
        self.baseline_sha256 = None
        native = None
        if vendor_name not in EQUIVALENT_VENDORS:
            if version("vllm").split("+")[0] != "0.32.0":
                raise RuntimeError("This benchmark requires native vLLM 0.32.0")
            native = workload.native()
            if native is None:
                pytest.fail(workload.NATIVE_UNAVAILABLE_REASON, pytrace=False)
        super().__init__(
            op_name="moe_unpermute",
            torch_op=native,
            gems_op=moe_unpermute,
            dtypes=workload.DTYPES,
            is_inplace=True,
        )

    def run(self):
        if vendor_name in EQUIVALENT_VENDORS:
            return self._run_equivalent()
        # NVIDIA retains live native comparison and never consumes historical
        # Event baselines in its live comparison.
        saved_base = Config.base_data
        try:
            if saved_base is not None:
                print(
                    "[moe_unpermute] Ignoring --base-data: live native comparison only"
                )
            Config.base_data = None
            return super().run()
        finally:
            Config.base_data = saved_base

    def _run_equivalent(self):
        if Config.query:
            return super().run()
        original_base = Config.base_data
        try:
            if Config.mode != BenchMode.KERNEL:
                raise ValueError(
                    "Unpermute equivalent performance requires --mode kernel, without Graph"
                )
            if Config.base_data is None:
                raise RuntimeError(
                    "Unpermute equivalent performance requires --base-data with NVIDIA records"
                )
            self.baseline_sha256 = hashlib.sha256(
                json.dumps(original_base, sort_keys=True).encode()
            ).hexdigest()
            result = super().run()
        except (Exception, pytest.fail.Exception) as exc:
            details = dict(getattr(self, "current_details", {}))
            details.update(performance_status="ERROR", error_msg=str(exc))
            if vendor_name == "ascend":
                _compact_ascend_report(details)
            update_result("moe_unpermute", details)
            raise
        finally:
            Config.base_data = original_base
            if vendor_name in ("thead", "metax", "hygon", "ascend"):
                _record_summary(self)
        if not self.measurements:
            pytest.fail(
                "Unpermute equivalent performance requires a measured Gems latency"
            )

        return result

    def _prepare(self, dtype, binding):
        builder = (
            workload.build_portable_inputs
            if vendor_name in EQUIVALENT_VENDORS
            else workload.build_inputs
        )
        _, data = builder(binding, dtype, self.device)
        if vendor_name in EQUIVALENT_VENDORS:
            # Compile/autotune outside timed samples. Correctness has its own suite;
            # PyTorch reference arithmetic is never measured as a baseline.
            self.gems_op(**data)
        else:
            self.torch_op(**data)
            expected = data["out"].clone()
            self.gems_op(**data)
            torch.testing.assert_close(
                data["out"].float(), expected.float(), rtol=0, atol=0
            )
        return data

    def get_input_iter(self, dtype):
        for shape in self.shapes:
            self.current_binding = dict(shape=shape)
            if dtype not in workload.dtypes_for(self.current_binding):
                continue
            data = self._prepare(dtype, self.current_binding)
            yield (data,)

    def set_more_shapes(self):
        return list(workload.CORE_PERF_DTYPES)

    def set_shapes(self, shape_file_path=None):
        super().set_shapes(shape_file_path)
        active_dtypes = {
            dtype
            for shape in self.shapes
            for dtype in workload.dtypes_for(dict(shape=shape))
        }
        self.to_bench_dtypes = [
            dtype for dtype in self.to_bench_dtypes if dtype in active_dtypes
        ]
        if not self.to_bench_dtypes:
            raise ValueError(
                "No active core performance cases for the selected dtypes and shapes"
            )

    def get_latency(self, op, *args, **kwargs):
        if vendor_name in EQUIVALENT_VENDORS:
            return self._equivalent_latency(op, args, kwargs)
        return event_latency(op, args, kwargs)[0]

    def get_baseline_scaling_factor(self, record, dtype, *args, **kwargs):
        if vendor_name in EQUIVALENT_VENDORS:
            return self.current_details["hardware_factor"]
        return super().get_baseline_scaling_factor(record, dtype, *args, **kwargs)

    def _equivalent_latency(self, op, args, kwargs):
        if Config.mode != BenchMode.KERNEL:
            raise ValueError("Unpermute equivalent performance requires --mode kernel")
        details = self.current_details
        dtype = kwargs["out"].dtype
        base_ms, factor = _equivalent_baseline(
            self.current_binding, dtype, kwargs, details
        )
        if self.baseline_sha256 is None:
            self.baseline_sha256 = hashlib.sha256(
                json.dumps(Config.base_data, sort_keys=True).encode()
            ).hexdigest()
        details.update(
            baseline_content_sha256=self.baseline_sha256,
            environment=_equivalent_environment(vendor_name),
        )
        if vendor_name in ("ascend", "hygon"):
            latency = kernel_latency(op, args, kwargs)
            sampling = dict(
                timing_scope=details["timing"]["scope"],
                gems_samples_ms=None,
                sample_count=details["timed_calls"],
                sample_min_ms=None,
                sample_max_ms=None,
                samples_available=False,
            )
        else:
            latency, samples = event_latency(op, args, kwargs, 10, 50)
            sampling = dict(
                timing_scope="device Event interval around each public operator call",
                gems_samples_ms=samples,
                sample_count=len(samples),
                sample_min_ms=min(samples),
                sample_max_ms=max(samples),
            )
        normalized = base_ms / latency / factor
        threshold = REPORT_ONLY_THRESHOLDS.get(vendor_name, MIN_NORMALIZED_SPEEDUP)
        details.update(
            **sampling,
            gems_latency_ms=latency,
            raw_speedup=base_ms / latency,
            normalized_speedup=normalized,
            performance_threshold=threshold,
            performance_status="PASS" if normalized >= threshold else "BELOW_TARGET",
        )
        if vendor_name == "ascend":
            _compact_ascend_report(details)
        self.measurements.append(details)
        timer_suffix = "" if vendor_name == "ascend" else "-event"
        target_suffix = "-do_bench" if vendor_name == "hygon" else timer_suffix
        if vendor_name == "thead":
            timer_suffix, target_suffix = "-event-mean", "-event-median"
        print(
            f"[equivalent] {details['baseline_key']} {dtype}: "
            f"{details['reference_chip']}{timer_suffix}={base_ms:.6f}ms "
            f"{vendor_name}{target_suffix}={latency:.6f}ms factor={factor:.6f} "
            f"speedup={normalized:.3f}"
        )
        return latency

    def record_shapes(self, *args, **kwargs):
        if vendor_name in EQUIVALENT_VENDORS:
            self.current_details = workload.config(
                self.current_binding, kwargs["out"].dtype
            )
            is_ppu = vendor_name == "thead"
            event_protocol = (
                PPU_EVENT_PROTOCOL if is_ppu else workload.NO_GRAPH_PROTOCOL
            )
            self.current_details.update(
                backend=vendor_name,
                gpu=device_fn.get_device_name(),
                graph=False,
                timing_device=(
                    "Ascend NPU profiler"
                    if vendor_name == "ascend"
                    else _event_name(vendor_name)
                ),
                timing_api=_timing_api(vendor_name),
                timing_protocol=event_protocol,
                timing=dict(
                    protocol=event_protocol,
                    cuda_graph=False,
                    warmup_calls=10,
                    timed_calls=50,
                    aggregation="median" if is_ppu else "mean",
                    unit="ms",
                    reset="outside Event interval",
                    scope="device Event interval around each public operator call",
                ),
                warmup_calls=10,
                timed_calls=50,
                accuracy="NOT_RUN (separate correctness suite)",
                accuracy_reference=None,
                correctness_test="tests/test_moe_unpermute.py",
                input_generator=(
                    "CPU seeded routing/quantization and Gems permute, outside timing"
                    if "mode" in self.current_binding
                    else "CPU seeded core tensors copied to device, outside timing"
                ),
                baseline_input_content="not recorded; geometry and routing profile matched",
            )
            if vendor_name == "hygon":
                self.current_details.update(
                    timing_protocol=TRITON_BENCH_PROTOCOL,
                    timing=dict(
                        protocol=TRITON_BENCH_PROTOCOL,
                        cuda_graph=False,
                        warmup_ms=Config.warm_up,
                        rep_ms=Config.repetition,
                        aggregation="median",
                        unit="ms",
                        reset="restore output once after do_bench",
                        scope="device Event interval around each public operator call",
                    ),
                    warmup_calls=None,
                    timed_calls=None,
                )
            elif vendor_name == "ascend":
                self.current_details.update(
                    timing_protocol=ASCEND_PROFILER_PROTOCOL,
                    timing=dict(
                        protocol=ASCEND_PROFILER_PROTOCOL,
                        cuda_graph=False,
                        warmup_calls=ASCEND_WARMUP_CALLS,
                        timed_calls=ASCEND_TIMED_CALLS,
                        aggregation="mean",
                        unit="ms",
                        clear_l2_cache=False,
                        reset="restore output once after profiling",
                        scope="sum of device-kernel durations per public operator call",
                    ),
                    warmup_calls=ASCEND_WARMUP_CALLS,
                    timed_calls=ASCEND_TIMED_CALLS,
                )
            return self.current_details
        result = kernel_config(self.current_binding, kwargs["out"].dtype)
        return result


def _record_summary(bench):
    threshold = REPORT_ONLY_THRESHOLDS.get(vendor_name, MIN_NORMALIZED_SPEEDUP)
    summary = Config.performance_summaries.setdefault(
        "moe_unpermute",
        dict(
            threshold=threshold,
            backend_label=PLATFORM_NAMES[vendor_name],
            measured_points=0,
            below_threshold=[],
        ),
    )
    summary["measured_points"] += len(bench.measurements)
    for row in bench.measurements:
        if row["normalized_speedup"] < threshold:
            entry = {
                name: row[name]
                for name in (
                    "baseline_key",
                    "dims",
                    "dtype",
                    "baseline_latency_ms",
                    "reference_chip",
                    "gems_latency_ms",
                    "hardware_factor",
                    "normalized_speedup",
                )
            }
            if row["reference_chip"] == "H100":
                entry["h100_latency_ms"] = row["baseline_latency_ms"]
            summary["below_threshold"].append(entry)


@pytest.mark.op_timeout(12600)
@pytest.mark.moe_unpermute
def test_moe_unpermute():
    if vendor_name == "enflame":
        pytest.skip(
            "enflame: vLLM 0.32.0 native moe_unpermute baseline is "
            "unavailable; benchmark cannot be timed"
        )
    MoEUnpermuteBenchmark().run()


def vllm032_latency(op, data):
    """Use the same non-Graph CUDA Event protocol for vLLM 0.32.0."""
    return event_latency(op, (), data)[0]


class MoEUnpermuteSweepBenchmark(MoEUnpermuteBenchmark):
    """Run one dtype over explicit core or model input bindings."""

    def __init__(self, bindings, dtype):
        self.bindings = bindings
        self.suite_dtype = dtype
        super().__init__()

    def set_dtypes(self, user_desired_dtypes):
        if user_desired_dtypes and self.suite_dtype not in user_desired_dtypes:
            raise ValueError(f"output dtype {self.suite_dtype} excluded by --dtypes")
        self.to_bench_dtypes = [self.suite_dtype]

    def set_shapes(self, shape_file_path=None):
        self.shapes = self.bindings

    def get_input_iter(self, dtype):
        for binding in self.shapes:
            self.current_binding = binding
            data = self._prepare(dtype, binding)
            yield (data,)


class VLLM032MoEUnpermuteBenchmark(MoEUnpermuteSweepBenchmark):
    """Model profiles for no-Graph acceptance or upstream Graph comparison."""

    def __init__(self, profile, config_path=None):
        self.profile = profile
        bindings = workload.upstream_bindings(profile, config_path)
        super().__init__(bindings, getattr(torch, bindings[0]["dtype"]))

    def set_shapes(self, shape_file_path=None):
        if Config.bench_level == BenchLevel.CORE:
            raise ValueError("vLLM 0.32 sweeps require --level comprehensive")
        if Config.mode not in (BenchMode.KERNEL, BenchMode.CUDAGRAPH):
            raise ValueError("vLLM 0.32 sweeps require --mode kernel or cudagraph")
        super().set_shapes(shape_file_path)

    def get_latency(self, op, *args, **kwargs):
        if args:
            raise ValueError("upstream unpermute benchmark uses keyword arguments")
        if vendor_name in EQUIVALENT_VENDORS:
            return super().get_latency(op, **kwargs)
        if Config.mode == BenchMode.CUDAGRAPH:
            return vllm032_latency(op, kwargs)
        return event_latency(op, args, kwargs)[0]

    def record_shapes(self, *args, **kwargs):
        if vendor_name in EQUIVALENT_VENDORS:
            return super().record_shapes(*args, **kwargs)
        return kernel_config(self.current_binding, kwargs["out"].dtype)


@pytest.mark.parametrize("profile", workload.UPSTREAM_MODES)
def test_moe_unpermute_vllm032(profile, request):
    if vendor_name == "enflame":
        pytest.skip(
            "enflame: vLLM 0.32.0 native moe_unpermute baseline is "
            "unavailable; benchmark cannot be timed"
        )
    VLLM032MoEUnpermuteBenchmark(
        profile, request.config.getoption("--moe-model-config")
    ).run()
