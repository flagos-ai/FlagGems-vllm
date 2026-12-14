# SPDX-License-Identifier: Apache-2.0
"""Measure KV-only insertion with a private, restored cache for each replay."""

import json
import math
import os
import re
import statistics
from dataclasses import asdict, dataclass
from typing import Optional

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
    model = canonical_chip(chip)
    if vendor == "ascend" and re.fullmatch(r"9\d\d[a-z]?\d*", model):
        return "ascend" + model
    return model


def _target_chip(vendor, chip):
    model = _chip_model(vendor, chip)
    generic = {"", "n/a", "unknown", "gpu", "npu", "xpu", "bw", "ascend910b"}
    if model not in generic:
        return model
    # ops-test exports the vendor and device model from flagos-gpu-check.
    probe_vendor = os.environ.get("FLAGOS_GPU_VENDOR", "").strip().lower()
    if probe_vendor and probe_vendor != vendor:
        return ""
    detected = os.environ.get("FLAGOS_GPU_DEVICE", "") if probe_vendor else ""
    if not detected.strip() and vendor == "hygon":
        detected = os.environ.get("HYGON_CHIP_MODEL", "")
    target = _chip_model(vendor, detected)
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
    if entry.get("native_api") != "ops.insert_context_kv":
        return missing("unknown NVIDIA reference implementation")
    label = _mapping(entry.get("label"))
    layout_reason = workload.v41_layout_reason(
        binding["format"], str(label.get("vllm") or "")
    )
    if layout_reason:
        return missing(layout_reason)
    if record.get("config") != workload.config(binding, dtype):
        return missing("NVIDIA case config differs from this workload")
    if record.get("timing_protocol") != workload.TIMING_PROTOCOL:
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
    native_reason: Optional[str] = None
    candidate_timing: Optional[dict] = None
    native_timing: Optional[dict] = None


class InsertContextKVBenchmark(base.Benchmark):
    def set_shapes(self, shape_file_path=None):
        self.shape_desc = "format,tokens,block_size"
        self.shapes = workload.grid()

    def get_input_iter(self, dtype):
        for binding in self.shapes:
            yield binding, workload.make_case(
                binding["format"],
                tokens=binding["tokens"],
                block_size=binding["block_size"],
            )

    def get_latency(self, op, case, expected):
        actual = case.to(self.device)
        args = actual.arguments()
        initial = actual.backing.clone()

        def reset():
            actual.backing.copy_(initial)
            torch_device_fn.synchronize()

        def check(result):
            torch_device_fn.synchronize()
            assert result is None
            torch.testing.assert_close(actual.backing.cpu(), expected, atol=0, rtol=0)
            for name in (
                "kv",
                "slot_mapping",
                "position_ids",
                "cos_sin_cache",
                "fp8_scale",
            ):
                observed = getattr(actual, name)
                original = getattr(case, name)
                if observed is not None:
                    torch.testing.assert_close(
                        observed.cpu().reshape(-1).view(torch.uint8),
                        original.reshape(-1).view(torch.uint8),
                        atol=0,
                        rtol=0,
                        msg=f"read-only input changed: {name}",
                    )

        reset()
        check(op(*args))
        for _ in range(workload.WARMUP):
            reset()
            op(*args)
        begin = torch_device_fn.Event(enable_timing=True)
        end = torch_device_fn.Event(enable_timing=True)
        samples = []
        for _ in range(workload.SAMPLES):
            reset()
            begin.record()
            result = op(*args)
            end.record()
            end.synchronize()
            samples.append(begin.elapsed_time(end))
        # Check the final timed invocation itself, without another write that
        # could hide a bad final cache state.
        check(result)
        latency = statistics.median(samples)
        if not math.isfinite(latency) or latency <= 0:
            raise ValueError(f"invalid device-event latency {latency}")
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
        if dtype not in self.to_bench_dtypes:
            raise ValueError("insert_context_kv requires bfloat16 input")
        metrics = []
        pending_native = []
        candidate_errors = []
        candidate_runtime_failure = None
        for binding, case in self.get_input_iter(dtype):
            key = workload.key_shape(binding)
            metric = InsertMetrics(shape_detail={**binding, "baseline_key": key})
            metrics.append(metric)
            if candidate_runtime_failure:
                metric.error_msg = candidate_runtime_failure
                continue
            expected = workload.cpu_insert_context_kv(case)
            try:
                metric.latency = self.get_latency(self.gems_op, case, expected)
            except (AssertionError, ValueError, RuntimeError) as exc:
                metric.error_msg = str(exc).strip() or type(exc).__name__
                candidate_errors.append(f"{key}: {metric.error_msg}")
                if isinstance(exc, RuntimeError):
                    candidate_runtime_failure = (
                        f"candidate runtime failed on {key}: {metric.error_msg}"
                    )
                    metric.candidate_status = "FAILED_EXECUTION"
                else:
                    metric.candidate_status = (
                        "FAILED_QUALIFICATION"
                        if isinstance(exc, AssertionError)
                        else "FAILED_TIMING"
                    )
            else:
                metric.candidate_status = "PASS"
                metric.candidate_timing = self._last_timing
                pending_native.append((case, expected, metric))

        # Finish candidate measurements before importing a device extension.
        if candidate_runtime_failure:
            native, identity, reason = None, None, candidate_runtime_failure
        else:
            native, identity, reason = workload.resolve_native(
                flaggems_vllm.runtime.device.dispatch_key
            )

        for metric in metrics:
            if metric.candidate_status != "PASS":
                metric.native_status = "NOT_RUN_CANDIDATE_FAILED"
                metric.native_reason = metric.error_msg
            elif native is None:
                metric.native_status = "UNAVAILABLE"
                metric.native_reason = reason

        launch_failure = None
        for case, expected, metric in pending_native if native is not None else ():
            if launch_failure:
                metric.native_status = "NOT_RUN_AFTER_NATIVE_FAILURE"
                metric.native_reason = launch_failure
                continue
            layout_reason = workload.v41_layout_reason(
                case.cache_format, identity.get("version")
            )
            if layout_reason:
                metric.native_status = "UNAVAILABLE"
                metric.native_reason = layout_reason
                continue
            try:
                metric.latency_base = self.get_latency(native, case, expected)
            except (AssertionError, ValueError) as exc:
                metric.native_reason = str(exc).strip() or type(exc).__name__
                metric.native_status = (
                    "FAILED_QUALIFICATION"
                    if isinstance(exc, AssertionError)
                    else "FAILED_TIMING"
                )
            except Exception as exc:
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
        except Exception:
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
            native_identity=identity, timing_protocol=workload.TIMING_PROTOCOL
        )
        for row, comparison in zip(detail["result"], comparisons):
            row.update(comparison)
        reasons = dict.fromkeys(m.native_reason for m in metrics if m.native_reason)
        if reasons:
            # optest uses the dtype-group reason to retain latency-only rows and
            # aggregate available origin/normalized ratios instead of nulls.
            detail["native_baseline_skip_reason"] = "; ".join(reasons)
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
        gems_op=flaggems_vllm.insert_context_kv,
        dtypes=[torch.bfloat16],
        is_inplace=True,
    ).run(base_data_source=request.config.getoption("--base-data"))
