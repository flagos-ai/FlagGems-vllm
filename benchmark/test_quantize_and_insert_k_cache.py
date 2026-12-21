# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
"""T-Head, MThreads and Hygon time the vLLM V4 writer and Gems on the same device.
Ascend uses do_bench_npu with 5 warmups and 30 active calls.
Other backends use the mean of 50 device Events after 10 warmups.
"""

import copy
import hashlib
import importlib.metadata
import json
import math
import os
import statistics
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import triton
import yaml

import flaggems_vllm as gems
from baseline import quantize_and_insert_k_cache as workload
from benchmark.base import Benchmark
from benchmark.conftest import NVIDIA_REFERENCE_CHIPS, Config, update_result
from benchmark.consts import (
    BenchLevel,
    _chip_matches,
    collector_relative_scaling_factor,
    lookup_base_record_ex,
    lookup_scaling_factor,
)
from benchmark.utils import (
    ASCEND_PROFILER_API,
    ASCEND_PROFILER_TIMING,
    ascend_profiler_latency,
    event_samples,
)
from tools import collect_baseline_nvidia as collector

pytestmark = pytest.mark.quantize_and_insert_k_cache
EVENT_PROTOCOL = "no-graph-device-event-reset-outside-10warmup-50sample-mean"
MIN_SPEEDUP = 0.9
REPORT_ONLY_THRESHOLDS = {
    "thead": 0.95,
    "ascend": 0.95,
}
EQUIVALENT_VENDORS = workload.EQUIVALENT_VENDORS
SAME_DEVICE_VENDORS = workload.SAME_DEVICE_VENDORS


def _positive_finite(value):
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value > 0
    )


def _timing_device():
    if gems.vendor_name == "ascend":
        return ASCEND_PROFILER_TIMING["timing_device"]
    if gems.vendor_name == "mthreads":
        return "MUSA Event"
    if gems.vendor_name == "thead":
        return "PPU Event (torch.cuda.Event)"
    if gems.vendor_name == "metax":
        return "MACA Event (torch.cuda.Event)"
    if gems.vendor_name == "hygon":
        return "Hygon DTK Event (torch.cuda.Event)"
    return "CUDA Event"


def _check_equivalent_protocol():
    if Config.mode.value != "kernel":
        raise ValueError(
            f"{_timing_device()} comparison requires --mode kernel, without Graph"
        )
    if Config.base_data is None:
        raise ValueError(
            f"{_timing_device()} comparison requires --base-data with NVIDIA Event latency_ms"
        )


@lru_cache(None)
def _benchmark_environment():
    versions = {}
    packages = ("flagtree", "vllm")
    if gems.vendor_name == "thead":
        import vllm

        packages += ("vllm-sail",)
        versions["vllm_runtime"] = vllm.__version__
    elif gems.vendor_name == "mthreads":
        packages += ("torch_musa",)
    if gems.vendor_name == "ascend":
        packages += ("torch-npu",)
        versions.update(
            benchmark_api=ASCEND_PROFILER_API,
            cann_version=getattr(torch.version, "cann", None),
            npu_device=gems.runtime.torch_device_fn.current_device(),
            ascend_rt_visible_devices=os.environ.get("ASCEND_RT_VISIBLE_DEVICES"),
            task_queue_enable=os.environ.get("TASK_QUEUE_ENABLE"),
        )
    if gems.vendor_name == "metax":
        packages += ("mcoplib", "vllm_metax")
    if gems.vendor_name == "hygon":
        versions.update(
            hip_runtime_version=torch.version.hip,
            hip_visible_devices=os.environ.get("HIP_VISIBLE_DEVICES"),
            configured_chip=os.environ.get("HYGON_CHIP_MODEL"),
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
        repo / "src/flaggems_vllm/ops/quantize_and_insert_k_cache.py",
        repo
        / f"src/flaggems_vllm/runtime/backend/_{gems.vendor_name}/tune_configs.yaml",
        repo / "benchmark/core_shapes.yaml",
    )
    if gems.vendor_name in ("thead", "hygon", "ascend", "mthreads"):
        backend = repo / f"src/flaggems_vllm/runtime/backend/_{gems.vendor_name}/ops"
        paths += (
            backend / "quantize_and_insert_k_cache.py",
            backend / "per_token_group_quant_fp8.py",
            backend / "__init__.py",
        )
        if gems.vendor_name == "ascend":
            paths += (repo / "benchmark/utils.py",)
    environment = dict(
        backend=gems.vendor_name,
        event_api=(
            None
            if gems.vendor_name == "ascend"
            else f"{gems.runtime.torch_device_fn.__name__}.Event"
        ),
        cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
        musa_visible_devices=os.environ.get("MUSA_VISIBLE_DEVICES"),
        torch=torch.__version__,
        triton=triton.__version__,
        cuda_runtime_version=getattr(torch.version, "cuda", None),
        musa_sdk_version=getattr(torch.version, "musa", None),
        ppu_sdk_version=os.environ.get("PPU_VERSION"),
        **versions,
        source_sha256={
            str(p.relative_to(repo)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in paths
        },
    )
    if gems.vendor_name == "ascend":
        # optest can use a partial checkout with a separately installed runtime.
        # The scale helper moved from fused/ to ops/. Keep the original report key.
        ascend = Path("runtime/backend/_ascend")
        name = "fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert.py"
        key = f"src/flaggems_vllm/{ascend}/fused/{name}"
        installed = Path(gems.__file__).resolve().parent / ascend
        for path in (
            backend / name,
            repo / key,
            installed / "ops" / name,
            installed / "fused" / name,
        ):
            try:
                source = path.read_bytes()
            except FileNotFoundError:
                continue
            environment["source_sha256"][key] = hashlib.sha256(source).hexdigest()
            break
        else:
            environment["missing_source_files"] = [key]
    return environment


def _equivalent_baseline(base_data, binding, dtype, data, chip):
    """Match the latency collector, workload and target chip before timing."""
    factors = base_data.get("_scaling_factors", {})
    if factors.get("reference_chip") not in NVIDIA_REFERENCE_CHIPS:
        raise ValueError(
            f"Unsupported scaling reference_chip: {factors.get('reference_chip')!r}"
        )
    collection = base_data.get(workload.OP_NAME, {}).get("_collection", {})
    reference_gpu = (
        collection.get("environment", {}).get("hardware", {}).get("gpu", {}).get("name")
    )
    reference_chip = collection.get("reference_chip")
    if (
        reference_chip not in NVIDIA_REFERENCE_CHIPS
        or collection.get("graph") is not False
        or collection.get("timing_protocol") != EVENT_PROTOCOL
        or not reference_gpu
        or not _chip_matches(reference_chip, reference_gpu)
    ):
        raise ValueError(
            "NVIDIA baseline lacks matching non-Graph CUDA Event provenance"
        )
    target_chip = next(
        (
            c
            for c in factors.get("chips", [])
            if c.get("vendor") == gems.vendor_name
            and _chip_matches(c.get("chip"), chip)
        ),
        None,
    )
    if target_chip is None:
        raise ValueError(f"No exact {gems.vendor_name} hardware factor for {chip}")
    record = _validate_baseline_record(base_data, binding, dtype)
    factor = collector_relative_scaling_factor(
        factors, target_chip, reference_chip, record["bottle_neck_unit"], dtype
    )
    if gems.vendor_name == "ascend":
        protocol = dict(
            timing_device="CUDA Event",
            warmup_calls=10,
            timed_calls=50,
            aggregation="mean",
        )
        if any(
            source.get(key) != value
            for source in (collection, record)
            for key, value in protocol.items()
        ):
            raise ValueError(
                "Expected NVIDIA CUDA Event mean with 10 warmups and 50 samples"
            )
    if record.get("error") or record.get("error_msg"):
        raise ValueError("NVIDIA baseline contains an unsuccessful measurement")
    expected = workload.config(binding, dtype)["inputs"]
    for name in ("k", "k_cache", "slot_mapping"):
        tensor = data[name]
        actual = dict(
            shape=list(tensor.shape),
            stride=list(tensor.stride()),
            dtype=str(tensor.dtype),
        )
        if actual != {key: expected[name][key] for key in actual}:
            raise ValueError(
                f"Actual {name} shape/stride/dtype differs from the baseline"
            )
    for name, default in (("block_size", 64), ("is_ue8m0", True), ("use_fnuz", False)):
        if data.get(name, default) != expected[name]["scalar"]:
            raise ValueError(f"Actual {name} differs from the baseline")
    return record, factor, target_chip["chip"]


def _validate_baseline_record(base_data, binding, dtype):
    """Require a matching workload and successful Event and NCU measurements."""
    details = dict(
        baseline_key=workload.key_shape(binding), **workload.config(binding, dtype)
    )
    record, reason = lookup_base_record_ex(base_data, workload.OP_NAME, dtype, details)
    if record is None:
        raise ValueError(f"NVIDIA baseline unmatched: {reason}")
    if record.get("config") != workload.config(binding, dtype):
        raise ValueError("NVIDIA baseline config differs from the actual workload")
    if record.get("status") != "success" or record.get("graph") is not False:
        raise ValueError("NVIDIA baseline must be a successful non-Graph collection")
    if record.get("timing_protocol") != EVENT_PROTOCOL:
        raise ValueError("NVIDIA baseline timing protocol differs from this benchmark")
    for key in ("latency_ms", "ncu_time_us", "B_mem"):
        value = record.get(key)
        if (
            not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value <= 0
        ):
            raise ValueError(f"NVIDIA baseline has invalid {key}")
    if record.get("bottle_neck_unit") not in ("cuda", "tensor", "mem"):
        raise ValueError("NVIDIA baseline lacks a valid NCU bottleneck")
    return record


def _nvidia_factor(base_data, record, dtype, self_chip=None):
    factor = lookup_scaling_factor(
        base_data,
        gems.vendor_name,
        record["bottle_neck_unit"],
        dtype,
        self_chip=self_chip,
    )
    if factor is None or not math.isfinite(factor) or factor <= 0:
        raise ValueError(
            "NVIDIA baseline has no valid factor for the concrete target chip"
        )
    return factor


class QuantizeAndInsertKCacheBenchmark(Benchmark):
    def __init__(self):
        self.measurements = []
        self.baseline_sha256 = None
        native = None if gems.vendor_name in EQUIVALENT_VENDORS else workload.native()
        if native is None and gems.vendor_name not in EQUIVALENT_VENDORS:
            pytest.fail(workload.NATIVE_UNAVAILABLE_REASON)
        if (
            gems.vendor_name in SAME_DEVICE_VENDORS
            and native is gems.quantize_and_insert_k_cache
        ):
            pytest.fail("The benchmark requires an independent vLLM writer")
        super().__init__(
            workload.OP_NAME,
            native,
            workload.DTYPES,
            is_inplace=True,
            gems_op=gems.quantize_and_insert_k_cache,
        )

    def set_shapes(self, shape_file_path=None):
        self.shapes = workload.benchmark_cases(
            Config.bench_level.value, shape_file_path or Config.shape_file
        )

    def get_input_iter(self, dtype):
        if gems.vendor_name in EQUIVALENT_VENDORS:
            _check_equivalent_protocol()
        elif gems.vendor_name in SAME_DEVICE_VENDORS and Config.mode.value != "kernel":
            raise ValueError(
                "Same-device vLLM comparison requires --mode kernel, without Graph"
            )
        for binding in self.shapes:
            self.current_binding = binding
            self.current_details = dict(baseline_key=workload.key_shape(binding))
            self.baseline_context = {}
            _, data = workload.build_inputs(binding, dtype, self.device)
            if Config.base_data is not None:
                if Config.mode.value != "kernel":
                    raise ValueError(
                        "--base-data acceptance requires --mode kernel (no Graph)"
                    )
                factors = Config.base_data["_scaling_factors"]
                scaling_reference = factors["reference_chip"]
                collection = Config.base_data.get(workload.OP_NAME, {}).get(
                    "_collection"
                )
                if gems.vendor_name in EQUIVALENT_VENDORS or collection:
                    record, factor, target_chip = _equivalent_baseline(
                        Config.base_data,
                        binding,
                        dtype,
                        data,
                        gems.runtime.torch_device_fn.get_device_name(),
                    )
                    reference_chip = collection["reference_chip"]
                    self.baseline_context.update(
                        target_chip=target_chip,
                        factor_source=factors.get("source_specs"),
                    )
                else:
                    record = _validate_baseline_record(Config.base_data, binding, dtype)
                    factor = _nvidia_factor(Config.base_data, record, dtype)
                    reference_chip = scaling_reference
                self.baseline_context.update(
                    reference_chip=reference_chip,
                    scaling_reference_chip=scaling_reference,
                    baseline_reference_chip=reference_chip,
                    baseline_bottleneck=record["bottle_neck_unit"],
                    baseline_bottleneck_category=record["bottleneck_category"],
                    baseline_factor=factor,
                    baseline_latency_ms=record["latency_ms"],
                    baseline_graph=False,
                )
            # Both writers are idempotent for unique slots. Untouched bytes
            # remain sentinel bytes; no resets or allocations are timed.
            if self.torch_op is not None:
                expected = data["k_cache"].clone()
                self.torch_op(**dict(data, k_cache=expected))
                self.gems_op(**data)
                torch.testing.assert_close(data["k_cache"], expected, rtol=0, atol=0)
            else:
                # Compile and autotune before timing. Accuracy has a separate suite.
                self.gems_op(**data)
                gems.runtime.torch_device_fn.synchronize()
            yield (data,)

    def record_shapes(self, *args, **kwargs):
        self.current_details = dict(
            baseline_key=workload.key_shape(self.current_binding),
            **workload.config(self.current_binding, kwargs["k"].dtype),
            **self.baseline_context,
        )
        self.current_details["graph"] = False
        if gems.vendor_name == "ascend":
            self.current_details.update(ASCEND_PROFILER_TIMING)
        else:
            self.current_details.update(
                timing_protocol=EVENT_PROTOCOL,
                timing_device=_timing_device(),
                timing_api=f"{gems.runtime.torch_device_fn.__name__}.Event",
                warmup_calls=10,
                timed_calls=50,
                aggregation="mean",
            )
        if gems.vendor_name in SAME_DEVICE_VENDORS:
            label = {"mthreads": "MUSA", "hygon": "Hygon", "thead": "PPU"}[
                gems.vendor_name
            ]
            self.current_details.update(
                backend=gems.vendor_name,
                gpu=gems.runtime.torch_device_fn.get_device_name(),
                environment=_benchmark_environment(),
                comparison_source=f"vLLM on the same {label} device",
                baseline_op=f"{self.torch_op.__module__}.{self.torch_op.__name__}",
                baseline_timing_device=_timing_device(),
                baseline_timing_protocol=EVENT_PROTOCOL,
                accuracy="PASS (byte-exact cache comparison before timing)",
            )
            if gems.vendor_name in ("mthreads", "thead"):
                self.current_details.update(
                    shape_source_vllm_version="0.32.0",
                    vllm_version=self.current_details["environment"]["vllm"],
                )
        elif gems.vendor_name in EQUIVALENT_VENDORS:
            if self.baseline_sha256 is None:
                self.baseline_sha256 = hashlib.sha256(
                    json.dumps(Config.base_data, sort_keys=True).encode()
                ).hexdigest()
            self.current_details.update(
                backend=gems.vendor_name,
                gpu=gems.runtime.torch_device_fn.get_device_name(),
                environment=_benchmark_environment(),
                comparison_source=f"{self.current_details['reference_chip']} hardware-normalized",
                baseline_latency_field="latency_ms",
                baseline_timing_device="CUDA Event",
                baseline_timing_protocol=EVENT_PROTOCOL,
                baseline_content_sha256=self.baseline_sha256,
                accuracy="NOT_RUN (separate correctness suite)",
                correctness_test="tests/test_quantize_and_insert_k_cache.py",
                baseline_input_content="not recorded; input specs and generator matched",
            )
        return self.current_details

    def get_baseline_scaling_factor(self, record, dtype, *args, **kwargs):
        # get_input_iter already validated the factor for this chip and workload.
        return self.baseline_context["baseline_factor"]

    def get_latency(self, op, *args, **kwargs):
        if gems.vendor_name not in EQUIVALENT_VENDORS:
            samples = event_samples(
                lambda: op(*args, **kwargs), gems.runtime.torch_device_fn
            )
            latency = statistics.mean(samples)
            if gems.vendor_name in SAME_DEVICE_VENDORS:
                self._record_native_latency(op, latency, samples)
            return latency
        _check_equivalent_protocol()
        details = self.current_details
        if gems.vendor_name == "ascend":
            latency = ascend_profiler_latency(lambda: op(*args, **kwargs))
        else:
            samples = event_samples(
                lambda: op(*args, **kwargs), gems.runtime.torch_device_fn
            )
            if not samples or not all(_positive_finite(v) for v in samples):
                raise ValueError(
                    f"{_timing_device()} samples must be positive and finite"
                )
            latency = statistics.mean(samples)
            details.update(
                sample_count=len(samples),
                sample_min_ms=min(samples),
                sample_max_ms=max(samples),
                samples_ms=list(samples),
            )
        base_ms = details["baseline_latency_ms"]
        factor = details["baseline_factor"]
        normalized = base_ms / latency / factor
        threshold = REPORT_ONLY_THRESHOLDS.get(gems.vendor_name, MIN_SPEEDUP)
        details.update(
            gems_latency_ms=latency,
            raw_speedup=base_ms / latency,
            normalized_speedup=normalized,
            performance_threshold=threshold,
            performance_status=("PASS" if normalized >= threshold else "BELOW_TARGET"),
        )
        self.measurements.append(details)
        print(
            f"[equivalent] {details['baseline_key']}: "
            f"{details['reference_chip']}_Event={base_ms:.6f}ms {_timing_device()}={latency:.6f}ms "
            f"factor={factor:.6f} raw={base_ms / latency:.3f} "
            f"normalized={normalized:.3f}"
        )
        return latency

    def _record_native_latency(self, op, latency, samples):
        details = self.current_details
        if op is self.torch_op:
            details.update(baseline_latency_ms=latency, baseline_samples_ms=samples)
            return
        details.update(gems_latency_ms=latency, samples_ms=samples)
        if "baseline_latency_ms" not in details:  # --metrics latency
            return
        speedup = details["baseline_latency_ms"] / latency
        threshold = REPORT_ONLY_THRESHOLDS.get(gems.vendor_name, MIN_SPEEDUP)
        details.update(
            raw_speedup=speedup,
            performance_threshold=threshold,
            performance_status="PASS" if speedup >= threshold else "BELOW_TARGET",
        )
        self.measurements.append(details)


def _record_summary(bench, threshold, backend_label, *, native=False):
    ratio = "raw_speedup" if native else "normalized_speedup"
    summary = Config.performance_summaries.setdefault(
        workload.OP_NAME,
        dict(
            threshold=threshold,
            backend_label=backend_label,
            measured_points=0,
            below_threshold=[],
        ),
    )
    if native:
        summary["speedup_key"] = ratio
    summary["measured_points"] += len(bench.measurements)
    for row in bench.measurements:
        if row[ratio] < threshold:
            point = dict(
                baseline_key=row["baseline_key"],
                dtype=row["dtype"],
                dims=dict(N=row["dims"]["num_tokens"], block_size=row["block_size"]),
                reference_chip="vLLM" if native else row["reference_chip"],
                baseline_latency_ms=row["baseline_latency_ms"],
                gems_latency_ms=row["gems_latency_ms"],
            )
            point[ratio] = row[ratio]
            if not native:
                point["hardware_factor"] = row["baseline_factor"]
            summary["below_threshold"].append(point)


@pytest.mark.op_timeout(12600)
@pytest.mark.quantize_and_insert_k_cache
@pytest.mark.usefixtures("require_quantize_and_insert_k_cache_accelerator")
def test_quantize_and_insert_k_cache():
    bench = QuantizeAndInsertKCacheBenchmark()
    try:
        bench.run()
    except (Exception, pytest.fail.Exception) as exc:
        if gems.vendor_name in (*EQUIVALENT_VENDORS, *SAME_DEVICE_VENDORS):
            details = dict(getattr(bench, "current_details", {}))
            details.update(performance_status="ERROR", error_msg=str(exc))
            update_result(workload.OP_NAME, details)
        raise
    finally:
        if not Config.query:
            if gems.vendor_name in SAME_DEVICE_VENDORS and bench.measurements:
                _record_summary(
                    bench,
                    REPORT_ONLY_THRESHOLDS.get(gems.vendor_name, MIN_SPEEDUP),
                    "FlagGems",
                    native=True,
                )
            elif gems.vendor_name == "ascend":
                _record_summary(bench, REPORT_ONLY_THRESHOLDS["ascend"], "Ascend")
    if not Config.query and (
        gems.vendor_name in EQUIVALENT_VENDORS
        or (
            gems.vendor_name in SAME_DEVICE_VENDORS
            and "speedup" in bench.to_bench_metrics
        )
    ):
        if len(bench.measurements) != len(bench.shapes) * len(bench.to_bench_dtypes):
            pytest.fail(
                f"{_timing_device()} benchmark did not measure the complete selected grid"
            )
        if not bench.measurements:
            pytest.fail("Benchmark requires measured Gems latencies")


# Baseline integrity: NCU row assignment, workload metadata and chip factors.


def _profile():
    return {
        "num_kernels": 1,
        "per_kernel": [
            dict(
                name="quantize_and_insert_k_kernel",
                ncu_time_us=2.0,
                F_cuda=100.0,
                F_tensor=0.0,
                B_mem=1000.0,
                U_cuda=5.0,
                U_tensor=0.0,
                U_mem=10.0,
                dur_frac=1.0,
            )
        ],
    }


def _baseline(binding):
    record = dict(
        config=workload.config(binding, torch.bfloat16),
        status="success",
        graph=False,
        latency_ms=0.01,
        ncu_time_us=2.0,
        B_mem=1000.0,
        bottle_neck_unit="mem",
        bottleneck_category="mem",
        timing_protocol=EVENT_PROTOCOL,
    )
    return {
        workload.OP_NAME: {
            "shapes": {workload.key_shape(binding): {"torch.bfloat16": record}}
        },
        "_scaling_factors": collector.build_scaling_factors(reference_chip="H100"),
    }, record


def test_batch_rates_and_bottleneck():
    result = collector._split_single_kernel_batch(_profile(), 1)[0]
    assert result["bottle_neck_unit"] == "mem"
    assert result["bandwidth_gbps"] == 0.5
    assert result["F_tensor"] == 0
    assert result["per_kernel"][0]["dur_frac"] == 1.0


@pytest.mark.parametrize(
    "bad", ["count", "duration", "utilization", "nan", "invalid_percentage"]
)
def test_batch_rejects_incomplete_measurements(bad):
    profile = _profile()
    if bad == "count":
        profile["num_kernels"] = 2
    elif bad == "duration":
        profile["per_kernel"][0]["ncu_time_us"] = 0
    elif bad == "nan":
        profile["per_kernel"][0]["F_cuda"] = float("nan")
    elif bad == "invalid_percentage":
        profile["per_kernel"][0]["U_mem"] = 101
    else:
        for name in ("U_cuda", "U_tensor", "U_mem"):
            profile["per_kernel"][0][name] = 0
    with pytest.raises(ValueError):
        collector._split_single_kernel_batch(profile, 1)


@pytest.mark.usefixtures("require_quantize_and_insert_k_cache_accelerator")
def test_config_and_keys_cover_actual_workloads():
    assert gems.runtime.torch_device_fn.is_available()
    keys = set()
    for binding in workload.grid():
        key = workload.key_shape(binding)
        assert key not in keys
        keys.add(key)
        _, data = workload.build_inputs(binding, torch.bfloat16, gems.device)
        config = workload.config(binding, torch.bfloat16)
        for name in ("k", "k_cache", "slot_mapping"):
            spec = config["inputs"][name]
            assert spec["shape"] == list(data[name].shape)
            assert spec["stride"] == list(data[name].stride())
            assert spec["dtype"] == str(data[name].dtype)
        assert config["outputs"]["k_cache"]["alias_of"] == "k_cache"
        assert config["inputs"]["block_size"]["scalar"] == data["block_size"]
    assert len(keys) == 133


def test_semantic_key_preserves_routing_distinctions():
    binding = workload.synthetic_grid()[0]
    base, record = _baseline(binding)
    details = dict(
        baseline_key=workload.key_shape(binding),
        **workload.config(binding, torch.bfloat16),
    )
    found, reason = lookup_base_record_ex(
        base, workload.OP_NAME, torch.bfloat16, details
    )
    assert found is record and reason is None
    details["baseline_key"] = workload.key_shape(dict(binding, random=True))
    found, reason = lookup_base_record_ex(
        base, workload.OP_NAME, torch.bfloat16, details
    )
    assert found is None and "shape key" in reason


@pytest.mark.parametrize("unit", ["mem", "cuda"])
@pytest.mark.parametrize("chip", ["NVIDIA H100 80GB HBM3", "NVIDIA H800"])
def test_real_hardware_factors(chip, unit, monkeypatch, capsys):
    monkeypatch.setattr(
        "benchmark.test_quantize_and_insert_k_cache.gems",
        SimpleNamespace(vendor_name="nvidia"),
    )
    binding = workload.synthetic_grid()[0]
    base, expected = _baseline(binding)
    expected["bottle_neck_unit"] = unit
    expected["bottleneck_category"] = "vector" if unit == "cuda" else "mem"
    record = _validate_baseline_record(base, binding, torch.bfloat16)
    factor = _nvidia_factor(base, record, torch.bfloat16, chip)
    assert record is expected
    assert factor > 0
    if "H100" in chip or unit == "mem":
        assert factor == 1.0
    else:
        assert factor != 1.0
    result = _mock_benchmark_result(binding, base, chip, monkeypatch)
    capsys.readouterr()  # Discard the table and ratios from the mock timings.
    assert result["compared_speedup"] == pytest.approx(
        record["latency_ms"] / 0.005 / factor
    )
    assert result["base_miss_reason"] is None


@pytest.mark.parametrize(
    "bad", ["config", "graph", "status", "ncu", "latency", "factor", "timing"]
)
def test_rejects_unusable_baseline(bad, monkeypatch):
    monkeypatch.setattr(
        "benchmark.test_quantize_and_insert_k_cache.gems",
        SimpleNamespace(vendor_name="nvidia"),
    )
    base, record = _baseline(workload.synthetic_grid()[0])
    base = copy.deepcopy(base)
    record = base[workload.OP_NAME]["shapes"][
        workload.key_shape(workload.synthetic_grid()[0])
    ]["torch.bfloat16"]
    if bad == "config":
        record["config"]["inputs"]["k"]["stride"][0] += 1
    elif bad == "graph":
        record["graph"] = True
    elif bad == "status":
        record["status"] = "pending_ncu"
    elif bad == "ncu":
        record["ncu_time_us"] = 0
    elif bad == "latency":
        record["latency_ms"] = float("nan")
    elif bad == "timing":
        record["timing_protocol"] = "other"
    else:
        base["_scaling_factors"]["chips"] = []
    with pytest.raises(ValueError):
        record = _validate_baseline_record(
            base, workload.synthetic_grid()[0], torch.bfloat16
        )
        _nvidia_factor(base, record, torch.bfloat16, "NVIDIA H100")


def _mock_benchmark_result(binding, baseline, chip, monkeypatch):
    from benchmark import base as benchmark_base
    from benchmark.consts import BenchMode

    # This arithmetic-only case explicitly models NVIDIA H100/H800, even
    # when the containing correctness suite runs on a MUSA accelerator.
    monkeypatch.setattr(benchmark_base, "vendor_name", "nvidia")
    captured = []
    monkeypatch.setattr(
        benchmark_base,
        "Config",
        SimpleNamespace(
            query=False,
            base_data=baseline,
            bench_level=BenchLevel.CORE,
            mode=BenchMode.KERNEL,
            model_profile=None,
        ),
    )
    monkeypatch.setattr(
        benchmark_base,
        "lookup_scaling_factor",
        lambda data, vendor, unit, dtype: lookup_scaling_factor(
            data, vendor, unit, dtype, self_chip=chip
        ),
    )
    monkeypatch.setattr(
        benchmark_base, "update_result", lambda op, result: captured.append(result)
    )
    monkeypatch.setattr(benchmark_base, "emit_record_logger", lambda result: None)
    bench = benchmark_base.Benchmark(
        workload.OP_NAME, None, [torch.bfloat16], gems_op=lambda: None
    )
    bench.init_user_config = lambda: None
    bench.to_bench_metrics = ["latency"]
    bench.get_input_iter = lambda dtype: iter([({},)])
    bench.record_shapes = lambda: dict(baseline_key=workload.key_shape(binding))
    bench.get_latency = lambda op: 0.005
    bench.run()
    return captured[0]["result"][0]


# Simulate only the platforms that use hardware-normalized reference records.
_REFERENCE_CHIPS = {
    "metax": "MetaX C550",
}


@pytest.mark.parametrize("level", [BenchLevel.CORE, BenchLevel.COMPREHENSIVE])
@pytest.mark.parametrize("vendor", ("nvidia", *SAME_DEVICE_VENDORS, *_REFERENCE_CHIPS))
def test_event_benchmark_preserves_nvidia_grid(level, vendor, monkeypatch):
    monkeypatch.setattr(__name__ + ".gems", SimpleNamespace(vendor_name=vendor))
    shape_file = Path(__file__).with_name("core_shapes.yaml")
    monkeypatch.setattr(
        __name__ + ".Config",
        SimpleNamespace(bench_level=level, shape_file=str(shape_file)),
    )
    bench = object.__new__(QuantizeAndInsertKCacheBenchmark)
    bench.set_shapes()
    if level == BenchLevel.COMPREHENSIVE:
        assert bench.shapes == workload.grid()
        assert len(bench.shapes) == 133
    else:
        with shape_file.open() as stream:
            core = yaml.safe_load(stream)[workload.OP_NAME]["shapes"]
        assert bench.shapes == [dict(n=n, block_size=b, random=r) for n, b, r in core]
        assert len(bench.shapes) == 8
        assert all(binding in workload.grid() for binding in bench.shapes)


@pytest.mark.parametrize(
    "mode,warmup,repetitions,baseline",
    [
        ("operator", 25, 100, {}),
        ("cudagraph", 25, 100, {}),
        ("cudagraph", 10, 50, {}),
        ("operator", 10, 50, {}),
        ("kernel", 25, 100, None),
    ],
)
@pytest.mark.parametrize("vendor", _REFERENCE_CHIPS)
def test_equivalent_rejects_mismatched_event_protocol(
    mode, warmup, repetitions, baseline, vendor, monkeypatch
):
    monkeypatch.setattr(__name__ + ".gems", SimpleNamespace(vendor_name=vendor))
    monkeypatch.setattr(
        __name__ + ".Config",
        SimpleNamespace(
            mode=SimpleNamespace(value=mode),
            warm_up=warmup,
            repetition=repetitions,
            base_data=baseline,
        ),
    )
    with pytest.raises(ValueError):
        _check_equivalent_protocol()


@pytest.mark.parametrize(
    "bad",
    [
        None,
        "chip",
        "reference",
        "collection_gpu",
        "graph",
        "timing",
        "latency",
        "status",
        "shape",
        "stride",
        "dtype",
        "block_size",
    ],
)
@pytest.mark.parametrize("vendor,chip", _REFERENCE_CHIPS.items())
def test_equivalent_validates_h100_event_workload(bad, vendor, chip, monkeypatch):
    monkeypatch.setattr(
        "benchmark.consts.flaggems_vllm", SimpleNamespace(vendor_name=vendor)
    )
    monkeypatch.setattr(
        __name__ + ".gems",
        SimpleNamespace(
            vendor_name=vendor, runtime=SimpleNamespace(torch_device_fn=object())
        ),
    )
    binding = workload.synthetic_grid()[0]
    baseline, record = _baseline(binding)
    baseline[workload.OP_NAME]["_collection"] = collection = dict(
        reference_chip="H100",
        graph=False,
        timing_protocol=EVENT_PROTOCOL,
        environment={"hardware": {"gpu": {"name": "NVIDIA H100 80GB HBM3"}}},
    )
    _, data = workload.build_inputs(binding, torch.bfloat16, "cpu")
    if bad == "chip":
        chip = "UNKNOWN CHIP"
    elif bad == "reference":
        baseline["_scaling_factors"]["reference_chip"] = "unknown"
    elif bad == "collection_gpu":
        collection["environment"]["hardware"]["gpu"]["name"] = "NVIDIA H800"
    elif bad == "graph":
        collection["graph"] = True
    elif bad == "timing":
        record["timing_protocol"] = "ncu-gpu-kernel-sum"
    elif bad == "latency":
        record["latency_ms"] = float("nan")
    elif bad == "status":
        record["status"] = "pending_ncu"
    elif bad == "shape":
        data["k"] = data["k"][:1]
    elif bad == "stride":
        data["k"] = data["k"].t().contiguous().t()
    elif bad == "dtype":
        data["k"] = data["k"].float()
    elif bad == "block_size":
        data["block_size"] = 64
    if bad is None:
        matched, factor, target_chip = _equivalent_baseline(
            baseline, binding, torch.bfloat16, data, chip
        )
        assert matched is record
        assert _chip_matches(target_chip, chip)
        assert matched["latency_ms"] == 0.01  # CUDA Event, not ncu_time_us / 1000.
        assert factor > 0
    else:
        with pytest.raises(ValueError):
            _equivalent_baseline(baseline, binding, torch.bfloat16, data, chip)


@pytest.mark.parametrize(
    "vendor,chip", {**_REFERENCE_CHIPS, "ascend": "Ascend910B4-1"}.items()
)
@pytest.mark.parametrize("collector_chip", NVIDIA_REFERENCE_CHIPS)
def test_h800_scaling_table_uses_latency_collector(
    vendor, chip, collector_chip, monkeypatch
):
    monkeypatch.setattr(__name__ + ".gems", SimpleNamespace(vendor_name=vendor))
    binding = workload.synthetic_grid()[0]
    baseline, record = _baseline(binding)
    factors = collector.build_scaling_factors(reference_chip="H800")
    baseline["_scaling_factors"] = factors
    record["bottle_neck_unit"] = "cuda"
    protocol = dict(
        timing_device="CUDA Event", warmup_calls=10, timed_calls=50, aggregation="mean"
    )
    record.update(protocol)
    baseline[workload.OP_NAME]["_collection"] = dict(
        reference_chip=collector_chip,
        graph=False,
        timing_protocol=EVENT_PROTOCOL,
        environment={"hardware": {"gpu": {"name": f"NVIDIA {collector_chip}"}}},
        **protocol,
    )
    _, data = workload.build_inputs(binding, torch.bfloat16, "cpu")
    matched, factor, target = _equivalent_baseline(
        baseline, binding, torch.bfloat16, data, chip
    )
    vector = {c["chip"]: c["measured"]["vector"]["bf16"] for c in factors["chips"]}
    assert matched is record
    assert _chip_matches(target, chip)
    assert factor == pytest.approx(vector[target] / vector[collector_chip])


@pytest.mark.parametrize(
    "vendor,op",
    [
        ("hygon", workload.OP_NAME),
        ("mthreads", workload.OP_NAME),
        ("mthreads", "mamba_mixer2"),
        ("thead", workload.OP_NAME),
        ("thead", "mamba_mixer2"),
    ],
)
def test_same_device_ignores_historical_baseline(monkeypatch, vendor, op):
    from benchmark import conftest

    monkeypatch.setattr(conftest, "vendor_name", vendor)
    monkeypatch.setattr(conftest.Config, "base_data", {"stale": 1})
    config = SimpleNamespace(getoption=lambda name: pytest.fail("read --base-data"))
    conftest._configure_baseline(config, Path(__file__).with_name(f"test_{op}.py"))
    assert conftest.Config.base_data is None


def test_thead_mixed_run_selects_baseline_per_operator(monkeypatch):
    from benchmark import conftest

    monkeypatch.setattr(conftest, "vendor_name", "thead")
    monkeypatch.setattr(conftest.Config, "base_data", None)
    override = Path("moe.json")
    records = {"moe_permute": {}, "moe_unpermute": {}}
    monkeypatch.setattr(conftest, "read_baseline", {override: records}.__getitem__)
    config = SimpleNamespace(getoption=lambda name: str(override))
    for op in ("moe_permute", "mamba_mixer2", "moe_unpermute", workload.OP_NAME):
        conftest._configure_baseline(config, Path(__file__).with_name(f"test_{op}.py"))
        expected = records if op in records else None
        assert conftest.Config.base_data is expected


@pytest.mark.parametrize("vendor", SAME_DEVICE_VENDORS)
def test_same_device_times_both_writers_without_scaling(monkeypatch, vendor):
    calls = []

    def reference(**kwargs):
        calls.append("vllm")

    def candidate(**kwargs):
        calls.append("gems")

    def sample(fn, device):
        fn()
        return [0.002, 0.006] if calls[-1] == "vllm" else [0.008, 0.012]

    is_musa = vendor == "mthreads"
    chip, version = {
        "mthreads": ("MTT S5000", "0.32.0+musa"),
        "hygon": ("BW", "0.32.0"),
        "thead": ("PPU-ZW810E", "0.33.0+v0.1.0.ppu2.2.1"),
    }[vendor]
    device = SimpleNamespace(
        __name__="torch.musa" if is_musa else "torch.cuda",
        get_device_name=lambda: chip,
    )
    backend = SimpleNamespace(
        vendor_name=vendor,
        runtime=SimpleNamespace(torch_device_fn=device),
        quantize_and_insert_k_cache=candidate,
    )
    monkeypatch.setattr(__name__ + ".gems", backend)
    monkeypatch.setattr(
        __name__ + "._benchmark_environment",
        lambda: {"vllm": version},
    )
    monkeypatch.setattr(__name__ + ".event_samples", sample)
    monkeypatch.setattr(workload, "native", lambda: reference)
    monkeypatch.setattr(Config, "base_data", None)
    monkeypatch.setattr(Config, "mode", SimpleNamespace(value="kernel"))
    bench = QuantizeAndInsertKCacheBenchmark()
    bench.device = "cpu"
    bench.shapes = workload.synthetic_grid()[:1]
    (data,) = next(bench.get_input_iter(torch.bfloat16))
    details = bench.record_shapes(**data)
    assert calls == ["vllm", "gems"]  # Byte comparison precedes both timers.
    assert bench.get_latency(bench.torch_op, **data) == pytest.approx(0.004)
    assert bench.get_latency(bench.gems_op, **data) == pytest.approx(0.010)
    assert calls == ["vllm", "gems"] * 2
    assert details["raw_speedup"] == pytest.approx(0.4)
    assert details["vllm_version"] == version
    if vendor == "thead":
        assert details["comparison_source"] == "vLLM on the same PPU device"
        assert details["performance_threshold"] == 0.95
        assert details["timing_api"] == "torch.cuda.Event"
    if is_musa:
        assert details["timing_api"] == "torch.musa.Event"
    assert details["performance_status"] == "BELOW_TARGET"
    assert "normalized_speedup" not in details and "baseline_factor" not in details


@pytest.mark.parametrize("samples", [[0.005, 0.007, 0.015], [], [float("nan")], [-1.0]])
@pytest.mark.parametrize("vendor", _REFERENCE_CHIPS)
def test_equivalent_times_with_device_events(samples, vendor, monkeypatch, capsys):
    monkeypatch.setattr(
        __name__ + ".gems",
        SimpleNamespace(
            vendor_name=vendor, runtime=SimpleNamespace(torch_device_fn=object())
        ),
    )
    monkeypatch.setattr(
        __name__ + ".Config",
        SimpleNamespace(
            mode=SimpleNamespace(value="kernel"),
            warm_up=25,
            repetition=100,
            base_data={},
        ),
    )
    calls = []

    def sample_events(fn, device_fn):
        calls.append(device_fn)
        fn()
        return samples

    monkeypatch.setattr(__name__ + ".event_samples", sample_events)
    bench = object.__new__(QuantizeAndInsertKCacheBenchmark)
    bench.measurements = []
    bench.current_details = dict(
        reference_chip="H800",
        baseline_key="event_protocol_probe",
        baseline_latency_ms=0.01,
        baseline_factor=0.5,
    )
    if samples and all(_positive_finite(v) for v in samples):
        assert bench.get_latency(lambda: None) == pytest.approx(0.009)
        assert bench.current_details["normalized_speedup"] == pytest.approx(
            0.01 / 0.009 / 0.5
        )
        assert len(bench.measurements) == 1
    else:
        with pytest.raises(ValueError, match="samples must be positive and finite"):
            bench.get_latency(lambda: None)
    assert len(calls) == 1
    capsys.readouterr()  # Mocked latencies are not performance measurements.


def test_thead_summary_lists_slow_points_and_preserves_moe_output(monkeypatch):
    from benchmark import conftest

    monkeypatch.setattr(__name__ + ".Config", SimpleNamespace(performance_summaries={}))
    row = dict(
        baseline_key="n17_b64_random1",
        dtype="torch.bfloat16",
        dims={"num_tokens": 17},
        block_size=64,
        baseline_latency_ms=0.01,
        gems_latency_ms=0.02,
        raw_speedup=0.5,
    )
    _record_summary(
        SimpleNamespace(measurements=[row, dict(row, raw_speedup=1.2)]),
        REPORT_ONLY_THRESHOLDS["thead"],
        "FlagGems",
        native=True,
    )
    summary = Config.performance_summaries[workload.OP_NAME]
    assert summary["measured_points"] == 2
    assert len(summary["below_threshold"]) == 1
    assert summary["speedup_key"] == "raw_speedup"
    assert summary["below_threshold"][0]["reference_chip"] == "vLLM"
    assert "hardware_factor" not in summary["below_threshold"][0]
    summaries = dict(Config.performance_summaries)
    summaries["moe_permute"] = dict(
        threshold=0.95,
        measured_points=1,
        below_threshold=[
            dict(
                baseline_key="moe_case",
                dtype="torch.bfloat16",
                scratch=False,
                dims=dict(T=17, H=4096, E=8, K=2, EP=1),
                h100_latency_ms=0.01,
                gems_latency_ms=0.02,
                hardware_factor=0.66226,
                normalized_speedup=0.755,
            )
        ],
    )
    reporting_config = copy.copy(conftest.Config)
    reporting_config.performance_summaries = summaries
    monkeypatch.setattr(conftest, "Config", reporting_config)
    lines = []
    conftest._write_performance_summaries(
        SimpleNamespace(section=lambda text: None, write_line=lines.append)
    )
    assert "1. n17_b64_random1 | torch.bfloat16" in lines
    assert any("N=17 block_size=64" in line for line in lines)
    assert "1. moe_case | torch.bfloat16 | allocate" in lines
    assert any("T=17 H=4096 E=8 Top-K=2 EP=1" in line for line in lines)
