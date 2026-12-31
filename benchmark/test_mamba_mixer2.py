# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
"""Ascend profiles 5 warmups and 30 active calls with do_bench_npu.
Other backends use the mean of 50 state-restored device Events after 10 warmups.
"""

import hashlib
import importlib.metadata
import json
import math
import os
import statistics
from functools import lru_cache
from pathlib import Path

import pytest
import torch
import triton

import flaggems_vllm as gems
from baseline import mamba_mixer2 as workload
from benchmark.base import Benchmark
from benchmark.conftest import NVIDIA_REFERENCE_CHIPS, Config, update_result
from benchmark.utils import (
    ASCEND_PROFILER_API,
    ASCEND_PROFILER_TIMING,
    TIMING_PROTOCOL,
    ascend_profiler_latency,
    event_samples,
)

device_fn = gems.runtime.torch_device_fn
MIN_SPEEDUP = 0.9
THEAD_REPORT_THRESHOLD = 0.95
ASCEND_REPORT_THRESHOLD = 0.95
EQUIVALENT_VENDORS = ("metax", "hygon", "ascend")
SAME_DEVICE_VENDORS = ("mthreads", "thead")
NATIVE_VENDORS = ("nvidia", *SAME_DEVICE_VENDORS)


pytestmark = pytest.mark.usefixtures("require_mamba_mixer2_accelerator")


def pytest_generate_tests(metafunc):
    if "case" not in metafunc.fixturenames:
        return
    try:
        cases = workload.benchmark_cases(
            metafunc.config.getoption("--level"),
            metafunc.config.getoption("--shape_file"),
        )
    except (FileNotFoundError, ValueError) as exc:
        raise pytest.UsageError(str(exc)) from exc
    dtypes = metafunc.config.getoption("--dtypes")
    if dtypes:
        cases = tuple(
            case for case in cases if str(case.dtype).split(".")[-1] in dtypes
        )
    if not cases:
        raise pytest.UsageError(
            "No native Mamba2 testcase matches the requested shapes/dtypes; "
            "the upstream SSU/SSD unit tests use float32/bfloat16"
        )
    metafunc.parametrize("case", cases, ids=[case.name for case in cases])


def _measure(fn, data, saved):
    return event_samples(fn, device_fn, lambda: workload.restore(data, saved))


def _prepare_thead_candidate(data, context):
    """Match the public vLLM entry, including its forward context."""
    from vllm.forward_context import override_forward_context

    entry = gems.mamba_mixer2

    def call():
        with override_forward_context(context):
            entry(data["projected_states"], data["output"], "fixture")

    return call


def _describe(value):
    """Device-independent input metadata, including nested recurrent buffers."""
    if isinstance(value, torch.Tensor):
        return dict(
            shape=list(value.shape),
            stride=list(value.stride()),
            dtype=str(value.dtype),
            storage_offset=value.storage_offset(),
        )
    if isinstance(value, dict):
        return {
            str(k): _describe(v) for k, v in value.items() if not str(k).startswith("_")
        }
    if isinstance(value, (tuple, list)):
        return [_describe(v) for v in value]
    if hasattr(value, "__dict__") and not isinstance(value, torch.dtype):
        return _describe(vars(value))
    return str(value) if isinstance(value, torch.dtype) else value


def _flatten_metadata(value, path=""):
    # The collector supports both nested metadata and metadata.field keys.
    if isinstance(value, dict):
        if {"shape", "stride", "dtype"} <= value.keys():
            return {path: value}
        if set(value) == {"scalar"}:
            return {path: value["scalar"]}
        items = value.items()
    elif isinstance(value, list):
        items = enumerate(value)
    else:
        return {path: value}
    result = {}
    for key, child in items:
        result.update(_flatten_metadata(child, f"{path}.{key}"))
    return result


def _positive_finite(value):
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value > 0
    )


@lru_cache(None)
def _mthreads_environment():
    versions = {}
    for package in ("torch_musa", "flagtree", "vllm", "vllm-musa"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    repo = Path(__file__).resolve().parents[1]
    paths = (
        Path(__file__).resolve(),
        Path(workload.__file__).resolve(),
        repo / "benchmark/utils.py",
        repo / "src/flaggems_vllm/runtime/backend/_mthreads/tune_configs.yaml",
    )
    return dict(
        torch=torch.__version__,
        triton=triton.__version__,
        musa_visible_devices=os.environ.get("MUSA_VISIBLE_DEVICES"),
        musa_sdk_version=getattr(torch.version, "musa", None),
        torch_musa_runtime=getattr(device_fn, "__version__", None),
        **versions,
        source_sha256={
            str(p.relative_to(repo)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in paths
        },
    )


@lru_cache(None)
def _thead_environment():
    import vllm

    repo = Path(__file__).resolve().parents[1]
    paths = (
        Path(__file__).resolve(),
        Path(workload.__file__).resolve(),
        repo / "benchmark/utils.py",
        repo / "src/flaggems_vllm/ops/mamba_mixer2.py",
        repo / "src/flaggems_vllm/runtime/backend/_thead/tune_configs.yaml",
        repo / "src/flaggems_vllm/runtime/backend/_thead/ops/mamba_mixer2.py",
        repo / "src/flaggems_vllm/runtime/backend/_nvidia/tune_configs.yaml",
    )
    return dict(
        torch=torch.__version__,
        torch_distribution=importlib.metadata.version("torch"),
        triton=triton.__version__,
        backend="thead",
        vllm=importlib.metadata.version("vllm"),
        vllm_runtime=vllm.__version__,
        event_api=f"{device_fn.__name__}.Event",
        cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
        cuda_runtime_version=getattr(torch.version, "cuda", None),
        source_sha256={
            str(p.relative_to(repo)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in paths
        },
    )


@lru_cache(None)
def _device_environment(vendor):
    versions = {}
    packages = ("flagtree", "vllm")
    if vendor == "ascend":
        packages += ("torch-npu",)
        platform = dict(
            benchmark_api=ASCEND_PROFILER_API,
            cann_version=getattr(torch.version, "cann", None),
            npu_device=device_fn.current_device(),
            ascend_rt_visible_devices=os.environ.get("ASCEND_RT_VISIBLE_DEVICES"),
        )
    elif vendor == "metax":
        packages += ("vllm-metax", "mcoplib")
        platform = dict(
            maca_visible_devices=os.environ.get("MACA_VISIBLE_DEVICES"),
            maca_runtime_version=getattr(torch.version, "maca", None),
        )
    else:
        platform = dict(
            hip_visible_devices=os.environ.get("HIP_VISIBLE_DEVICES"),
            hip_runtime_version=getattr(torch.version, "hip", None),
            configured_chip=os.environ.get("HYGON_CHIP_MODEL"),
        )
    if vendor != "ascend":
        platform.update(
            cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
            cuda_runtime_version=getattr(torch.version, "cuda", None),
        )
    for package in packages:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    repo = Path(__file__).resolve().parents[1]
    paths = (
        Path(__file__).resolve(),
        Path(workload.__file__).resolve(),
        repo / "benchmark/utils.py",
        repo / "benchmark/core_shapes.yaml",
        repo / "src/flaggems_vllm/ops/mamba_mixer2.py",
        repo / f"src/flaggems_vllm/runtime/backend/_{vendor}/tune_configs.yaml",
        repo / "src/flaggems_vllm/runtime/backend/_nvidia/tune_configs.yaml",
    )
    if vendor == "ascend":
        paths += (
            repo / "src/flaggems_vllm/runtime/backend/_ascend/ops/mamba_mixer2.py",
        )
    return dict(
        backend=vendor,
        torch=torch.__version__,
        torch_distribution=importlib.metadata.version("torch"),
        triton=triton.__version__,
        event_api=(None if vendor == "ascend" else f"{device_fn.__name__}.Event"),
        **platform,
        **versions,
        source_sha256={
            str(p.relative_to(repo)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in paths
        },
    )


def _event_name():
    return {
        "mthreads": "MUSA",
        "thead": "PPU",
        "metax": "MetaX",
        "hygon": "Hygon",
        "ascend": "Ascend NPU",
    }.get(gems.vendor_name, "CUDA")


def _timing_device():
    if gems.vendor_name == "ascend":
        return ASCEND_PROFILER_TIMING["timing_device"]
    name = f"{_event_name()} events"
    if gems.vendor_name in ("thead", "metax", "hygon"):
        name += " (torch.cuda.Event)"
    return name


def _equivalent_chip(factors, device_name):
    from benchmark.consts import _chip_matches

    for chip in factors.get("chips", []):
        if chip.get("vendor") == gems.vendor_name and _chip_matches(
            chip.get("chip"), device_name
        ):
            return chip
    if gems.vendor_name == "hygon" and device_name.strip().upper() == "BW":
        raise ValueError(
            "Hygon reports only the BW series. Set HYGON_CHIP_MODEL to the "
            "board's verified model listed in the baseline scaling factors."
        )
    raise ValueError(f"Mamba2 baseline has no hardware factors for {device_name}")


def _equivalent_baseline(case, data, details):
    """Match the selected baseline and its hardware factors before timing."""
    from benchmark.consts import chip_scaling_factor, lookup_base_record_ex

    baseline = Config.base_data
    record, reason = lookup_base_record_ex(
        baseline, "mamba_mixer2", case.dtype, details
    )
    if record is None or record.get("status") != "success":
        raise RuntimeError(
            "Mamba2 vendor-native unavailable; provide a successful baseline record "
            f"through --base-data ({reason or 'invalid record'})"
        )
    if not _positive_finite(record.get("latency_ms")):
        raise ValueError("Mamba2 baseline latency_ms must be positive and finite")
    factors = baseline.get("_scaling_factors", {})
    reference_chip = factors.get("reference_chip")
    if reference_chip not in NVIDIA_REFERENCE_CHIPS:
        raise ValueError(
            f"Unsupported Mamba2 baseline reference_chip: {reference_chip!r}"
        )
    if (
        record.get("graph") is not False
        or record.get("timing_protocol") != TIMING_PROTOCOL
    ):
        raise ValueError(
            "Mamba2 baseline must use matching no-Graph state-restored event timing"
        )
    chip = _equivalent_chip(factors, details["gpu"])
    factor = chip_scaling_factor(chip, record.get("bottle_neck_unit"), case.dtype)
    if not _positive_finite(factor):
        raise ValueError("Mamba2 hardware factor must be present, positive and finite")
    expected = _flatten_metadata(record.get("config", {}).get("inputs", {}))
    actual = _flatten_metadata(_describe(data))
    if not expected:
        raise ValueError("Mamba2 baseline record is missing config.inputs")
    for path, value in expected.items():
        got = actual.get(path)
        if isinstance(value, dict) and {"shape", "stride", "dtype"} <= value.keys():
            matches = isinstance(got, dict) and all(
                got.get(k) == v for k, v in value.items()
            )
        else:
            matches = got == value and path in actual
        if not matches:
            raise ValueError(
                f"Mamba2 baseline input mismatch at {path}: expected {value}, got {got}"
            )
    details.update(
        performance_reference=f"{reference_chip} baseline",
        comparison_source=f"{reference_chip} hardware-normalized",
        reference_chip=reference_chip,
        target_chip=chip["chip"],
        hardware_factor=factor,
        factor_source=factors.get("source_specs"),
        baseline_latency_ms=record["latency_ms"],
        baseline_bottleneck=record["bottle_neck_unit"],
        baseline_geometry="MATCHED",
        baseline_content_sha256=hashlib.sha256(
            json.dumps(baseline, sort_keys=True).encode()
        ).hexdigest(),
        baseline_run=baseline.get("_run"),
        baseline_timing_protocol=record["timing_protocol"],
    )
    if reference_chip == "H100":
        # Preserve existing H100 report fields for downstream consumers.
        details.update(
            h100_latency_ms=record["latency_ms"], h100_run=baseline.get("_run")
        )
    return record["latency_ms"], factor


class MambaMixer2Benchmark(Benchmark):
    def __init__(self, case):
        self.case = case
        self.native_op = (
            workload.native() if gems.vendor_name in NATIVE_VENDORS else None
        )
        if gems.vendor_name in SAME_DEVICE_VENDORS and self.native_op is None:
            pytest.fail(workload.NATIVE_UNAVAILABLE_REASON or "vLLM Mamba2 unavailable")
        super().__init__(
            op_name="mamba_mixer2",
            torch_op=self._native if self.native_op is not None else None,
            gems_op=self._gems,
            dtypes=[case.dtype],
            is_inplace=True,
        )

    def set_shapes(self, shape_file=None):
        # Collection already applies --level, --shape_file and --dtypes.
        self.shapes = [(self.case.name,)]
        self.shape_desc = "native test binding or supplemental parameter sweep ID"

    def set_dtypes(self, user_desired_dtypes):
        # The selected native binding has its own dtype; a CLI list filters
        # bindings at collection rather than expanding each into unrelated dtypes.
        self.to_bench_dtypes = [self.case.dtype]

    def record_result(self, data):
        # Each pytest case runs separately, but optest reads one group per dtype.
        update_result(self.op_name, data, merge_by_dtype=True)

    def unpack_to_args_kwargs(self, input_tuple):
        return input_tuple, {}

    def get_input_iter(self, dtype):
        timing = (
            ASCEND_PROFILER_TIMING
            if gems.vendor_name == "ascend"
            else dict(warmup_calls=10, timed_calls=50, aggregation="mean")
        )
        for (name,) in self.shapes:
            self._name = name
            self._pair = None
            self._details = dict(
                case=name,
                baseline_key=name,
                dtype=str(dtype),
                backend=gems.vendor_name,
                gpu=device_fn.get_device_name(),
                graph=False,
                **timing,
                protocol=timing.get("timing_protocol", TIMING_PROTOCOL),
                shape_source=self.case.source,
                source_parameters=self.case.parameters,
                sequence_lengths=self.case.lengths,
                num_decodes=self.case.nd,
                adaptation="native SSM dimensions; full-mixer convolution/cache fixture",
                **workload.provenance(),
            )
            if name.startswith("mamba032_"):
                self._details.update(
                    shape_source_vllm_version="0.32.0",
                    shape_source_commit=None,
                    shape_source_sha256=hashlib.sha256(
                        Path(workload.__file__).read_bytes()
                    ).hexdigest(),
                )
            if gems.vendor_name in SAME_DEVICE_VENDORS:
                self._details.update(
                    timing_device=_timing_device(),
                    timing_api=f"{device_fn.__name__}.Event",
                    timing_protocol=TIMING_PROTOCOL,
                    environment=(
                        _thead_environment()
                        if gems.vendor_name == "thead"
                        else _mthreads_environment()
                    ),
                    comparison_source=f"vLLM on the same {_event_name()} device",
                    baseline_op=self.native_op.native_api,
                    baseline_timing_device=_timing_device(),
                    baseline_timing_protocol=TIMING_PROTOCOL,
                    performance_reference=f"vLLM {self._details['vllm_version']}",
                )
            elif gems.vendor_name in EQUIVALENT_VENDORS:
                self._details.update(
                    timing_device=_timing_device(),
                    warmup=timing["warmup_calls"],
                    iterations=timing["timed_calls"],
                    environment=_device_environment(gems.vendor_name),
                    accuracy="NOT_RUN (no vendor-native reference)",
                    accuracy_reference=None,
                    correctness_test="tests/test_mamba_mixer2.py",
                )
                if gems.vendor_name == "ascend":
                    self._details["state_reset"] = "restore once after profiling"
                elif gems.vendor_name in ("metax", "hygon"):
                    self._details.update(
                        timing_api=self._details["environment"]["event_api"],
                        timing_protocol=TIMING_PROTOCOL,
                    )
            data = workload.build(
                self.case.nd,
                self.case.lengths,
                dtype=dtype,
                device=gems.device,
                **self.case.parameters,
            )
            yield (data,)

    def record_shapes(self, data):
        if gems.vendor_name in (*EQUIVALENT_VENDORS, *SAME_DEVICE_VENDORS):
            self._details["inputs"] = _describe(data)
            return self._details
        self._details["inputs"] = {
            name: dict(shape=list(t.shape), stride=list(t.stride()), dtype=str(t.dtype))
            for name, t in data.items()
            if isinstance(t, torch.Tensor)
        }
        return self._details

    def _native(self, data):
        self.native_op(data)

    def _gems(self, data):
        gems.mamba_mixer2_forward(**data)

    def get_baseline_scaling_factor(self, record, dtype, *args, **kwargs):
        if gems.vendor_name in EQUIVALENT_VENDORS:
            # Use the same file-supplied factor in the vs Base column and case report.
            return self._details["hardware_factor"]
        return super().get_baseline_scaling_factor(record, dtype, *args, **kwargs)

    def get_latency(self, op, data):
        if Config.mode.value != "kernel":
            raise ValueError("Mamba2 requires --mode kernel, without Graph")
        if gems.vendor_name in EQUIVALENT_VENDORS and self._pair is None:
            base_ms, factor = _equivalent_baseline(self.case, data, self._details)
            saved = workload.snapshot(data)
            try:
                if gems.vendor_name == "ascend":
                    # The scheduler metadata is fixed across calls. Keep state
                    # copies out of the device tasks collected by the profiler.
                    latency = ascend_profiler_latency(lambda: op(data))
                else:
                    samples = _measure(lambda: op(data), data, saved)
                    if not samples or not all(_positive_finite(v) for v in samples):
                        raise ValueError(
                            f"Mamba2 {_event_name()} event samples must be positive and finite"
                        )
                    latency = statistics.mean(samples)
                    self._details["gems_samples_ms"] = samples
            finally:
                workload.restore(data, saved)
                if gems.vendor_name == "ascend":
                    device_fn.synchronize()
            normalized = base_ms / latency / factor
            self._details.update(
                gems_latency_ms=latency,
                raw_speedup=base_ms / latency,
                normalized_speedup=normalized,
            )
            self._pair = (None, latency)
            if gems.vendor_name == "ascend":
                self._details["report_threshold"] = ASCEND_REPORT_THRESHOLD
                return latency
            self._details.update(
                performance_threshold=MIN_SPEEDUP,
                performance_status=(
                    "PASS" if normalized >= MIN_SPEEDUP else "BELOW_TARGET"
                ),
            )
            if gems.vendor_name in ("metax", "hygon"):
                print(
                    f"[equivalent] {self.case.name} {self.case.dtype}: "
                    f"{_event_name()}={latency:.6f}ms {self._details['reference_chip']}={base_ms:.6f}ms "
                    f"bottleneck={self._details['baseline_bottleneck']} "
                    f"factor={factor:.6f} raw={base_ms / latency:.6f} "
                    f"normalized={normalized:.6f}"
                )
            return latency
        if self._pair is None:
            saved = workload.snapshot(data)
            native_op = self.native_op
            candidate_op = gems.mamba_mixer2_forward
            candidate = lambda: candidate_op(**data)
            if native_op is None:
                # Benchmark.run resolves the semantic case key and hardware
                # factor using --base-data after measuring the Gems callable.
                # A missing baseline is an error, never an unmeasured skip.
                from benchmark.consts import lookup_base_record_ex

                record, reason = lookup_base_record_ex(
                    Config.base_data, self.op_name, self.case.dtype, self._details
                )
                if record is None or record.get("status") != "success":
                    raise RuntimeError(
                        "Mamba2 vendor-native unavailable; provide a successful "
                        f"baseline record through --base-data ({reason or 'invalid record'})"
                    )
                samples = _measure(candidate, data, saved)
                self._details.update(
                    accuracy="NOT_RUN (no vendor-native reference)",
                    accuracy_reference=None,
                    performance_reference="NVIDIA baseline",
                    gems_samples_ms=samples,
                )
                self._pair = (None, statistics.mean(samples))
                return self._pair[1]
            native = native_op.prepare(data)
            if gems.vendor_name == "thead":
                candidate = _prepare_thead_candidate(data, native.context)
            # Correctness uses active requests and read-only private histories.
            # Timed native calls retain the exact baseline collection workload.
            reference = workload.native_reference_inputs(data)
            native_op.prepare(reference)()
            pool = data["ssm_state"].shape[0]
            expected = (
                reference["output"].clone(),
                reference["conv_state"][:pool].clone(),
                reference["ssm_state"][:pool].clone(),
            )
            del reference
            workload.restore(data, saved)
            candidate()
            rtol, atol = (
                (5e-2, 5e-2) if data["output"].dtype == torch.bfloat16 else (1e-2, 1e-2)
            )
            for name, ref in zip(("output", "conv_state", "ssm_state"), expected):
                torch.testing.assert_close(data[name], ref, rtol=rtol, atol=atol)
            self._details["accuracy"] = "PASS (native output and both caches)"
            self._details["accuracy_reference"] = (
                "scheduled requests; native output and conv/SSM caches"
            )
            native_samples = _measure(native, data, saved)
            gems_samples = _measure(candidate, data, saved)
            self._details.update(
                native_samples_ms=native_samples, gems_samples_ms=gems_samples
            )
            self._pair = (
                statistics.mean(native_samples),
                statistics.mean(gems_samples),
            )
            if gems.vendor_name in SAME_DEVICE_VENDORS:
                base_ms, gems_ms = self._pair
                speedup = base_ms / gems_ms
                threshold = (
                    THEAD_REPORT_THRESHOLD
                    if gems.vendor_name == "thead"
                    else MIN_SPEEDUP
                )
                self._details.update(
                    baseline_latency_ms=base_ms,
                    gems_latency_ms=gems_ms,
                    raw_speedup=speedup,
                    performance_threshold=threshold,
                    performance_status=(
                        "PASS" if speedup >= threshold else "BELOW_TARGET"
                    ),
                )
        return self._pair[0 if op == self.torch_op else 1]


def _record_performance_summary(case, details, threshold=MIN_SPEEDUP):
    native = gems.vendor_name in SAME_DEVICE_VENDORS
    ratio = "raw_speedup" if native else "normalized_speedup"
    summary = Config.performance_summaries.setdefault(
        "mamba_mixer2",
        dict(
            backend_label="FlagGems" if native else _event_name(),
            threshold=threshold,
            measured_points=0,
            below_threshold=[],
        ),
    )
    if native:
        summary["speedup_key"] = ratio
    summary["measured_points"] += 1
    if details[ratio] < summary["threshold"]:
        point = dict(
            baseline_key=case.name,
            dtype=str(case.dtype),
            dims=dict(num_decodes=case.nd, sequence_lengths=case.lengths),
            reference_chip="vLLM" if native else details["reference_chip"],
            gems_latency_ms=details["gems_latency_ms"],
            baseline_latency_ms=details["baseline_latency_ms"],
        )
        point[ratio] = details[ratio]
        if not native:
            point["hardware_factor"] = details["hardware_factor"]
        summary["below_threshold"].append(point)


def _run_case(case):
    reason = workload.unsupported_reason(
        {"case": case.name},
        case.dtype,
        require_native=gems.vendor_name in NATIVE_VENDORS,
    )
    if reason:
        pytest.fail(f"{case.name}: {reason}", pytrace=False)
    if gems.vendor_name == "enflame" and Config.base_data is None:
        from benchmark.conftest import baseline_path, read_baseline

        Config.base_data = read_baseline(baseline_path("mamba_mixer2"))
    bench = MambaMixer2Benchmark(case)
    if (
        gems.vendor_name not in (*EQUIVALENT_VENDORS, *SAME_DEVICE_VENDORS)
        or Config.query
    ):
        return bench.run()
    try:
        bench.run()
    except (Exception, pytest.fail.Exception) as exc:
        details = dict(getattr(bench, "_details", {}))
        details.update(
            case=case.name,
            dtype=str(case.dtype),
            performance_status="ERROR",
            error_msg=str(exc),
        )
        bench.record_result(
            dict(
                op_name=bench.op_name,
                dtype=str(case.dtype),
                mode=Config.mode.value,
                level=Config.bench_level.value,
                result=[dict(shape_detail=details, error_msg=str(exc))],
            )
        )
        raise
    if gems.vendor_name in SAME_DEVICE_VENDORS:
        _record_performance_summary(
            case, bench._details, bench._details["performance_threshold"]
        )
        return
    if "normalized_speedup" not in getattr(bench, "_details", {}):
        pytest.fail(f"{case.name}: equivalent benchmark requires a measured speedup")
    if gems.vendor_name == "ascend":
        _record_performance_summary(case, bench._details, ASCEND_REPORT_THRESHOLD)
        return
    if gems.vendor_name in ("metax", "hygon"):
        _record_performance_summary(case, bench._details)


# optest looks for op_timeout and the operator marker on the same function.
@pytest.mark.op_timeout(12600)
@pytest.mark.mamba_mixer2
def test_mamba_mixer2(case):
    _run_case(case)


@pytest.mark.mamba_mixer2
@pytest.mark.parametrize(
    "modern_case",
    workload.modern_cases(),
    ids=lambda case: case.name,
)
def test_mamba_mixer2_032(modern_case):
    _run_case(modern_case)
