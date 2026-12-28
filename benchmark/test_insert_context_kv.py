# SPDX-License-Identifier: Apache-2.0
"""Time the complete four-argument V4 composition with restored cache state."""

from __future__ import annotations

import json
import math
import os
import re
import statistics
import warnings
from dataclasses import asdict, dataclass

import pytest
import torch

import flaggems_vllm
from baseline import insert_context_kv as workload

from . import base, consts
from .conftest import Config, emit_record_logger, update_result

OP_NAME = "insert_context_kv"
torch_device_fn = flaggems_vllm.runtime.torch_device_fn


def canonical_chip(name):
    """Normalize spelling, preserving capacity, interface and model suffixes."""
    if not isinstance(name, str):
        return ""
    name = name.lower().strip()
    name = re.sub(r"^(?:nvidia|huawei|metax|iluvatar|moore\s+threads|ppu)\s+", "", name)
    return re.sub(r"[\s_-]+", "", name)


def _positive(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def _mapping(value):
    return value if isinstance(value, dict) else {}


def _chip_model(vendor, chip):
    if not isinstance(chip, str):
        return ""
    if vendor == "hygon":
        chip = re.sub(r"\s+\d+\s*Gi?B?$", "", chip.strip(), flags=re.IGNORECASE)
    if vendor == "iluvatar" and chip.casefold() == "iluvatar bi-v150 oam":
        chip = "BI-V150"
    if vendor == "ascend":
        # Keep foreign vendor prefixes. Resolve the torch_npu alias before
        # removing separators so a literal 910B41 cannot match 910B4.
        name = re.sub(r"^huawei\s+", "", chip.strip().lower())
        if re.fullmatch(r"(?:ascend[\s_-]*)?910b4-1", name):
            return "ascend910b4"
        model = re.sub(r"[\s_-]+", "", name)
        if re.fullmatch(r"9\d\d[a-z]?\d*", model):
            return "ascend" + model
        return model
    return canonical_chip(chip)


def _target_chip(vendor, chip):
    model = _chip_model(vendor, chip)
    if vendor == "hygon" and model == "bw":
        warnings.warn(
            "Hygon runtime reports device 'BW'; treating it as BW1000 because "
            "the current Hygon backend inventory and optest factors contain "
            "only BW1000.",
            RuntimeWarning,
            stacklevel=2,
        )
        return "bw1000"
    generic = {"", "n/a", "unknown", "gpu", "npu", "xpu", "bw", "ascend910b"}
    if model not in generic and vendor != "ascend":
        return model
    # ops-test exports the vendor and device model from flagos-gpu-check.
    probe_vendor = os.environ.get("FLAGOS_GPU_VENDOR", "").strip().lower()
    if probe_vendor and probe_vendor != vendor:
        return ""
    detected = os.environ.get("FLAGOS_GPU_DEVICE", "") if probe_vendor else ""
    if not detected.strip() and vendor == "hygon":
        detected = os.environ.get("HYGON_CHIP_MODEL", "")
    target = _chip_model(vendor, detected)
    if model not in generic:
        # A concrete Ascend model must agree with any explicit optest probe.
        return model if not detected.strip() or target == model else ""
    if model == "ascend910b" and not re.fullmatch(r"ascend910b\d+", target):
        return ""
    return "" if target in generic else target


def compare_nvidia(base_data, binding, dtype, candidate_ms, vendor, chip, source):
    """Keep the raw ratio separate when the H800 comparison cannot be scaled."""
    key = workload.key_shape(binding)
    comparison = {
        "compared_speedup": None,
        "base_data_source": source,
        "base_shape_key": key,
        "base_miss_reason": None,
    }

    def missing(reason):
        comparison["base_miss_reason"] = reason
        return comparison

    if not _positive(candidate_ms):
        return missing("candidate did not produce a qualified latency")
    if not isinstance(base_data, dict):
        return missing("NVIDIA baseline not supplied or unreadable")
    record, reason = consts.lookup_base_record_ex(
        base_data, workload.OP_NAME, dtype, {"baseline_key": key}
    )
    if not isinstance(record, dict):
        return missing(reason or "invalid NVIDIA case")
    if record.get("status") not in (None, "passed", "ok"):
        return missing(record.get("reason") or "NVIDIA case has no valid measurement")
    entry = base_data[workload.OP_NAME]
    if entry.get("native_api") != workload.NATIVE_SYMBOL:
        return missing("unknown NVIDIA four-argument composition reference")
    record_config = _mapping(record.get("config"))
    if record_config != workload.config(binding, dtype):
        return missing("NVIDIA case config differs from this workload")
    # Baseline snapshots have stored timing_protocol on the shape record, in
    # its config, or on the operator entry. Accept these locations while
    # requiring an exact protocol match.
    timing_protocol = record.get(
        "timing_protocol",
        record_config.get("timing_protocol", entry.get("timing_protocol")),
    )
    if timing_protocol != workload.TIMING_PROTOCOL:
        return missing("NVIDIA timing protocol differs from candidate")
    environment = _mapping(base_data.get("_environment"))
    hardware = _mapping(environment.get("hardware"))
    gpu = _mapping(hardware.get("gpu"))
    if canonical_chip(gpu.get("name")) != "h800":
        return missing("NVIDIA latency was not measured on the H800 reference chip")
    base_ms = record.get("latency_ms")
    if not _positive(base_ms):
        return missing("invalid H800 latency")
    raw = base_ms / candidate_ms
    if not _positive(raw):
        return missing("invalid raw cross-device ratio")
    comparison.update(base_latency_ms=base_ms, base_raw_speedup=raw)

    factors = _mapping(base_data.get("_scaling_factors"))
    if canonical_chip(factors.get("reference_chip")) != "h800":
        return missing("hardware scaling factors are not relative to H800")
    target = _target_chip(vendor, chip)
    chips = factors.get("chips")
    if not isinstance(chips, list):
        return missing("missing hardware scaling factor chip list")
    matches = [
        row
        for row in chips
        if isinstance(row, dict)
        and target
        and row.get("vendor") == vendor
        and canonical_chip(row.get("chip")) == target
    ]
    if len(matches) != 1:
        return missing(f"no unique measured factor for {vendor}/{chip!r}")
    unit = record.get("bottle_neck_unit")
    if unit not in ("mem", "cuda"):
        return missing(f"unqualified H800 bottleneck for KV insertion: {unit!r}")
    resource = "bandwidth_gbps" if unit == "mem" else "vector.fp32"
    # Use the shared resource/dtype lookup, restricted to this board's measured
    # factors. RoPE and scale calculation use FP32 even for BF16 input.
    target_chip = matches[0]
    try:
        factor = consts.chip_scaling_factor(
            {"measured": target_chip.get("measured")}, unit, torch.float32
        )
    except AttributeError:
        factor = None  # Malformed resource block in the supplied JSON.
    if not _positive(factor):
        return missing(f"no valid measured {resource} factor for {target_chip['chip']}")
    normalized = raw / factor
    if not _positive(normalized):
        return missing("invalid normalized speedup")
    comparison.update(
        compared_speedup=normalized,
        base_scaling_factor=factor,
        base_reference_chip="H800",
        base_target_chip=target_chip["chip"],
        base_bottleneck=unit,
        base_factor_resource=resource,
    )
    return comparison


@dataclass
class InsertMetrics(consts.BenchmarkMetrics):
    candidate_status: str = "NOT_RUN"
    native_status: str = "NOT_RUN"
    native_reason: str | None = None
    candidate_timing: dict | None = None
    native_timing: dict | None = None


def _candidate(attn, kv, positions, slot_mapping, *, cache_backing):
    # Expose storage for replay while preserving the production four-argument API.
    return flaggems_vllm.insert_context_kv(attn, kv, positions, slot_mapping)


def _readonly_tensors(args, backing):
    """Snapshot the small synthetic layer object without importing device tests."""
    tensors, seen = [], set()
    cache_ptr = backing.untyped_storage().data_ptr()

    def visit(value, path):
        if id(value) in seen:
            return
        seen.add(id(value))
        if isinstance(value, torch.Tensor):
            if value.untyped_storage().data_ptr() != cache_ptr:
                snapshot = value.detach().cpu().contiguous().view(torch.uint8).clone()
                tensors.append((path, value, snapshot))
        elif isinstance(value, dict):
            for key, item in value.items():
                visit(item, f"{path}.{key}")
        elif isinstance(value, (list, tuple)):
            for key, item in enumerate(value):
                visit(item, f"{path}.{key}")
        elif hasattr(value, "__dict__"):
            visit(vars(value), path)

    visit(args, "inputs")
    return tensors


class InsertContextKVBenchmark(base.Benchmark):
    def set_shapes(self, shape_file_path=None):
        self.shape_desc = "format,tokens,block_size"
        self.shapes = workload.grid()

    def get_input_iter(self, dtype):
        for binding in self.shapes:
            yield (
                binding,
                workload.build_inputs(
                    binding, dtype, self.device, qualify_native=False
                ),
            )

    def get_latency(self, op, args, kwargs, expected):
        backing = kwargs["cache_backing"]
        initial = backing.clone()
        cache = args[0].swa_cache_layer.kv_cache
        cache_identity = (cache.data_ptr(), cache.shape, cache.stride())
        storage_ptr = backing.untyped_storage().data_ptr()
        assert cache.untyped_storage().data_ptr() == storage_ptr
        readonly = _readonly_tensors(args, backing)

        def reset():
            backing.copy_(initial)
            torch_device_fn.synchronize()

        def check(result):
            torch_device_fn.synchronize()
            assert result is None, "four-argument composition must return None"
            cache = args[0].swa_cache_layer.kv_cache
            assert (cache.data_ptr(), cache.shape, cache.stride()) == cache_identity
            assert cache.untyped_storage().data_ptr() == storage_ptr
            workload.assert_cache_matches(args[0], args[3], backing, expected)
            for name, observed, original in readonly:
                torch.testing.assert_close(
                    observed.detach().cpu().contiguous().view(torch.uint8),
                    original,
                    atol=0,
                    rtol=0,
                    msg=f"read-only input changed: {name}",
                )

        reset()
        check(op(*args, **kwargs))
        for _ in range(workload.WARMUP):
            reset()
            op(*args, **kwargs)
        begin = torch_device_fn.Event(enable_timing=True)
        end = torch_device_fn.Event(enable_timing=True)
        samples = []
        for _ in range(workload.SAMPLES):
            reset()
            begin.record()
            result = op(*args, **kwargs)
            end.record()
            end.synchronize()
            samples.append(begin.elapsed_time(end))
        # Check the final timed invocation without hiding its state with a replay.
        check(result)
        latency = statistics.median(samples)
        if not _positive(latency) or not all(_positive(s) for s in samples):
            raise ValueError(f"invalid device-event samples {samples}")
        self._last_timing = {
            "samples_ms": samples,
            "median_ms": latency,
            "min_ms": min(samples),
            "max_ms": max(samples),
        }
        return latency

    def run(self, base_data_source=None):
        if Config.query:
            return super().run()
        self.init_user_config()
        if self.mode != consts.BenchMode.KERNEL:
            raise ValueError("insert_context_kv requires --mode kernel")
        dtype = torch.bfloat16
        if self.to_bench_dtypes != [dtype]:
            raise ValueError("insert_context_kv requires bfloat16 input")
        metrics, pending_native, candidate_errors = [], [], []
        candidate_runtime_failure = None
        for binding in self.shapes:
            key = workload.key_shape(binding)
            metric = InsertMetrics(shape_detail={**binding, "baseline_key": key})
            metrics.append(metric)
            if candidate_runtime_failure:
                metric.error_msg = candidate_runtime_failure
                metric.candidate_status = "NOT_RUN_AFTER_CANDIDATE_FAILURE"
                continue
            try:
                args, kwargs = workload.build_inputs(
                    binding, dtype, self.device, qualify_native=False
                )
                expected = workload.cpu_insert_context_kv(*args, **kwargs)
                metric.latency = self.get_latency(self.gems_op, args, kwargs, expected)
            except (
                Exception
            ) as exc:  # noqa: BLE001 - record every candidate failure, then fail pytest
                metric.error_msg = str(exc).strip() or type(exc).__name__
                candidate_errors.append(f"{key}: {metric.error_msg}")
                metric.candidate_status = (
                    "FAILED_QUALIFICATION"
                    if isinstance(exc, AssertionError)
                    else "FAILED_EXECUTION"
                )
                if isinstance(exc, RuntimeError):
                    candidate_runtime_failure = (
                        f"candidate runtime failed on {key}: {metric.error_msg}"
                    )
            else:
                metric.candidate_status = "PASS"
                metric.candidate_timing = self._last_timing
                pending_native.append((binding, expected, metric))

        # Finish candidate timing before resolving/importing device extensions.
        native = None
        native_reason = candidate_runtime_failure
        if not candidate_runtime_failure:
            try:
                native = workload.native(self.device)
            except (
                Exception
            ) as exc:  # noqa: BLE001 - native is optional, preserve its failure reason
                native_reason = f"native resolution failed: {type(exc).__name__}: {exc}"
        if native is None and not native_reason:
            native_reason = (
                workload.NATIVE_UNAVAILABLE_REASON
                or "independent native composition unavailable"
            )
        for binding, metric in zip(self.shapes, metrics):
            if metric.candidate_status != "PASS":
                metric.native_status = "NOT_RUN_CANDIDATE_FAILED"
                metric.native_reason = metric.error_msg
            elif native is None:
                metric.native_status = "UNAVAILABLE"
                metric.native_reason = (
                    workload.NATIVE_REASONS.get(binding["format"]) or native_reason
                )

        launch_failure = None
        for binding, expected, metric in pending_native if native is not None else ():
            if launch_failure:
                metric.native_status = "NOT_RUN_AFTER_NATIVE_FAILURE"
                metric.native_reason = launch_failure
                continue
            try:
                # Rebuild independent deterministic state rather than reusing candidate state.
                args, kwargs = workload.build_inputs(
                    binding, dtype, self.device, qualify_native=False
                )
                reason = workload.qualify_native(
                    binding, dtype, self.device, args=args, kwargs=kwargs
                )
                if reason:
                    metric.native_status = "UNAVAILABLE"
                    metric.native_reason = reason
                    if "qualification failed: RuntimeError" in reason:
                        launch_failure = reason
                    continue
                metric.latency_base = self.get_latency(native, args, kwargs, expected)
            except (AssertionError, ValueError) as exc:
                metric.native_reason = str(exc).strip() or type(exc).__name__
                metric.native_status = "FAILED_QUALIFICATION"
            except (
                Exception
            ) as exc:  # noqa: BLE001 - stop native replay after launch failure
                launch_failure = (
                    f"native launch/sync failed: {type(exc).__name__}: {exc}"
                )
                metric.native_reason = launch_failure
                metric.native_status = "FAILED_EXECUTION"
            else:
                metric.speedup = metric.latency_base / metric.latency
                metric.native_status = "PASS"
                metric.native_timing = self._last_timing

        try:
            chip = torch_device_fn.get_device_name()
        except Exception:  # noqa: BLE001 - unknown chip must leave scaling unavailable
            chip = None
        comparisons = []
        for binding, metric in zip(self.shapes, metrics):
            comparison = compare_nvidia(
                Config.base_data,
                binding,
                dtype,
                metric.latency,
                flaggems_vllm.vendor_name,
                chip,
                base_data_source,
            )
            metric.compared_speedup = comparison["compared_speedup"]
            comparisons.append(comparison)

        result = consts.BenchmarkResult(
            level=Config.bench_level.value,
            op_name=self.op_name,
            dtype=str(dtype),
            mode=Config.mode.value,
            result=metrics,
        )
        detail = asdict(result)
        detail.update(
            native_identity=workload.NATIVE_PROVENANCE,
            timing_protocol=workload.TIMING_PROTOCOL,
            metric_unit="ms",
            aggregation="median",
            speedup_direction="higher_is_better",
            coverage=workload.coverage_summary(),
        )
        for binding, row, comparison in zip(self.shapes, detail["result"], comparisons):
            row.update(comparison)
            row["config"] = workload.config(binding, dtype)
        reasons = dict.fromkeys(m.native_reason for m in metrics if m.native_reason)
        if reasons:
            # optest uses the dtype-group reason to retain latency-only rows and
            # aggregate available origin/normalized ratios instead of nulls.
            detail["native_baseline_skip_reason"] = "; ".join(reasons)
        detail["format_coverage"] = {}
        for binding, metric in zip(self.shapes, metrics):
            counts = detail["format_coverage"].setdefault(
                binding["format"],
                {
                    "candidate_pass": 0,
                    "native_pass": 0,
                    "normalized": 0,
                    "without_reference": 0,
                },
            )
            counts["candidate_pass"] += metric.candidate_status == "PASS"
            counts["native_pass"] += metric.native_status == "PASS"
            counts["normalized"] += metric.compared_speedup is not None
            counts["without_reference"] += (
                metric.speedup is None and metric.compared_speedup is None
            )
        print(result)
        update_result(self.op_name, detail)
        emit_record_logger(json.dumps(detail))
        if candidate_errors:
            pytest.fail("\n".join(candidate_errors))


@pytest.mark.insert_context_kv
def test_insert_context_kv(request):
    InsertContextKVBenchmark(
        op_name=OP_NAME,
        torch_op=None,
        gems_op=_candidate,
        dtypes=[torch.bfloat16],
        is_inplace=True,
    ).run(base_data_source=request.config.getoption("--base-data"))
