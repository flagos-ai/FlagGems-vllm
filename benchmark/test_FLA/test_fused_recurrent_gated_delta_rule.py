# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
"""No-Graph, reset-outside-event recurrent GDN benchmark with independent oracle."""

import importlib.util
import inspect
import json
import math
import os
import statistics
from pathlib import Path

import pytest
import torch

import flaggems_vllm as gems
from baseline import fused_recurrent_gated_delta_rule as workload
from benchmark import base, consts
from benchmark.conftest import Config, update_result
from flaggems_vllm.runtime import torch_device_fn
from tests.test_FLA.test_fused_recurrent_gated_delta_rule import (
    assert_result,
    reference,
)


def _measure(fn, data, state0):
    for _ in range(5):
        data["initial_state"].copy_(state0)
        fn(**data)
    torch_device_fn.synchronize()
    samples = []
    for _ in range(25):
        data["initial_state"].copy_(state0)
        torch_device_fn.synchronize()
        start = torch_device_fn.Event(enable_timing=True)
        end = torch_device_fn.Event(enable_timing=True)
        start.record()
        fn(**data)
        end.record()
        torch_device_fn.synchronize()
        samples.append(start.elapsed_time(end))
    return samples


class RecurrentGDNBenchmark(base.Benchmark):
    DEFAULT_SHAPE_FILES = str(Path(__file__).resolve().parents[1] / "core_shapes.yaml")
    DEFAULT_DTYPES = workload.DTYPES
    DEFAULT_SHAPES = [(case[0],) for case in workload.PERF_CASES]
    DEFAULT_SHAPE_DESC = "case (baseline.PERF_CASES)"

    def __init__(self):
        self._native_fn = None
        super().__init__(
            op_name=workload.OP_NAME, torch_op=self._native_op, is_inplace=True
        )

    def init_user_config(self):
        if Config.mode != consts.BenchMode.KERNEL:
            raise ValueError(
                "Recurrent GDN uses --mode kernel with no-Graph device events."
            )
        super().init_user_config()

    def _native_op(self, **data):
        # _measure_pair resolves and validates the actual native per input. Missing
        # native remains N/A without making the optional --base-data match fatal.
        if self._native_fn is None:
            raise RuntimeError(self._native_result["reason"])
        return self._native_fn(**data)

    def run(self):
        # A failure can leave the input generator suspended at yield.
        self._base_data = Config.base_data
        try:
            super().run()
        finally:
            Config.base_data = self._base_data

    def _select_baseline(self):
        # The explicit-key lookup can return (unsupported_record, None).
        # Benchmark.run expects a string miss reason if latency_ms is absent.
        # Keep the exact key: strided and decode16 have identical tensor shapes.
        if self._base_data is None or self.to_bench_metrics == ["latency"]:
            return None
        key = workload.key_shape({"case": self._case})
        record, _ = consts.lookup_base_record_ex(
            self._base_data,
            self.op_name,
            self._dtype,
            {"baseline_key": key},
            self.base_variant,
        )
        if record is None:
            return self._base_data
        reason = consts._unsupported_baseline_reason(record)
        ms = record.get("latency_ms")
        if reason:
            self._nv_misses[key] = f"{base._UNSUPPORTED_ROW_PREFIX} {reason}"
        elif not isinstance(ms, (int, float)) or not math.isfinite(ms) or ms <= 0:
            self._nv_misses[key] = "NVIDIA baseline has no valid latency_ms"
        elif record.get("config") != workload.config({"case": self._case}, self._dtype):
            self._nv_misses[key] = "NVIDIA baseline config differs from this workload"
        else:
            factor = self.get_baseline_scaling_factor(record, self._dtype)
            if factor and math.isfinite(factor) and factor > 0:
                return self._base_data
            self._nv_misses[key] = "No valid NVIDIA scaling factor for this device"
        return None

    def record_result(self, data):
        for row in data["result"]:
            reason = self._nv_misses.get(row["shape_detail"]["baseline_key"])
            if reason and row["latency_base"] is None:
                row["base_miss_reason"] = reason
                if reason.startswith(base._UNSUPPORTED_ROW_PREFIX):
                    row["unsupported_reason"] = reason
        super().record_result(data)

    def get_input_iter(self, dtype):
        self._nv_misses = {}
        misses = []
        cases = {case[0]: case for case in workload.PERF_CASES}
        for entry in ("generic", "top"):
            for (name,) in self.shapes:
                case = cases[name]
                self._case, self._dtype, self._entry = case, dtype, entry
                self._native_fn = None
                self._native_result = dict(
                    accuracy="NOT_RUN", performance="N/A", reason=None
                )
                self.set_gems(
                    getattr(
                        gems.ops if entry == "generic" else gems,
                        "fused_recurrent_gated_delta_rule_fwd",
                    )
                )
                data = workload.build(case, dtype, self.device)
                # Keep candidate failures outside the base class's vendor-only
                # exception handler. Both latencies come from this single pair.
                self._latencies = self._measure_pair(data)
                Config.base_data = self._select_baseline()
                yield (data,)
                Config.base_data = self._base_data
                reason = self._native_result["reason"]
                if reason:
                    misses.append(dict(shape=f"{entry}/{name}", reason=reason))
        if misses:
            # Benchmark.run owns all metrics and dtype aggregation. This extra
            # metadata lets the weekly parser retain null native speedups.
            update_result(
                self.op_name,
                dict(
                    dtype=str(dtype),
                    native_baseline_skip_reason="; ".join(
                        f"{m['shape']}: {m['reason']}" for m in misses
                    ),
                    native_baseline_misses=misses,
                ),
            )

    def record_shapes(self, *args, **kwargs):
        return dict(
            baseline_key=workload.key_shape({"case": self._case}),
            case=self._case[0],
            entry=self._entry,
            native=self._native_result,
            inputs=super().record_shapes(*args, **kwargs),
        )

    def get_latency(self, op, *args, **kwargs):
        # Keep the established 5 warmups / 25 samples and alternating case order.
        # Base.run requests native and Gems separately; measure the pair once so
        # state restores remain outside each event, unlike the generic timer.
        return self._latencies.get("native" if op == self.torch_op else "gems")

    def _measure_pair(self, data):
        case, dtype, entry = self._case, self._dtype, self._entry
        state0 = data["initial_state"].clone()
        expected = reference(data)
        readonly = {
            k: v.clone()
            for k, v in data.items()
            if isinstance(v, torch.Tensor) and k != "initial_state"
        }
        # All core cases update a state pool in place. Compute the mask from
        # the oracle once, including the holes in ragged index tables.
        original = state0.cpu()
        untouched = (expected[1] == original).flatten(1).all(1)

        def validate(fn):
            data["initial_state"].copy_(state0)
            result = fn(**data)
            assert isinstance(result, tuple) and len(result) == 2
            out, final = result
            state = data["initial_state"]
            assert out.device == data["v"].device and final.device == state.device
            assert (
                final.data_ptr() == state.data_ptr()
                and final.stride() == state.stride()
            )
            assert_result(result, expected, dtype)
            # Chunk the exact comparison to bound scratch space on decode256.
            for start in range(0, len(state), 32):
                rows = slice(start, start + 32)
                mask = untouched[rows]
                assert torch.equal(state[rows].cpu()[mask], original[rows][mask])
            for k, value in readonly.items():
                assert torch.equal(data[k], value), f"{k} was modified"

        candidate = self.gems_op
        row = dict(
            case=case[0],
            dtype=str(dtype),
            entry=entry,
            backend=gems.vendor_name,
            graph=False,
            unit="ms",
            protocol="device-event-reset-outside-5warmup-25sample-median",
            config={
                k: (
                    dict(
                        shape=list(v.shape), stride=list(v.stride()), dtype=str(v.dtype)
                    )
                    if isinstance(v, torch.Tensor)
                    else v
                )
                for k, v in data.items()
            },
            candidate_accuracy="NOT_RUN",
            native_accuracy="NOT_RUN",
            native_performance="N/A",
            native_ms=None,
            native_speedup=None,
            before_accuracy="NOT_RUN",
        )
        functions = {"gems": candidate}
        compare = "latency_base" in self.to_bench_metrics
        native = workload.native() if compare else None
        if not compare:
            row["native_error"] = "native timing disabled by --metrics"
        elif native is None:
            row["native_error"] = workload.NATIVE_UNAVAILABLE_REASON
        elif native is candidate:
            row["native_error"] = "native resolves to the Gems candidate"
        else:
            self._native_fn = native
            row["native_file"] = inspect.getfile(native)
            row["native_module"] = native.__module__
            indices = data["ssm_state_indices"]
            if indices.ndim == 2 and indices.stride(1) != 1:
                # vLLM 0.24 reads table + row*stride(0) + token, ignoring
                # stride(1). This caused device illegal accesses in the native
                # baseline; retain the case, but never launch that unsafe path.
                row["native_accuracy"] = "NOT_RUN"
                row["native_error"] = (
                    "Unsupported token stride: native ignores stride_indices_tok; observed device illegal access"
                )
            elif gems.vendor_name == "enflame" and getattr(
                self, "_native_compile_error", None
            ):
                row["native_accuracy"] = "NOT_RUN"
                row["native_error"] = (
                    "enflame: vLLM native baseline fails GCU compilation: "
                    + self._native_compile_error
                )
            else:
                functions["native"] = native
        before = os.environ.get("GDN_BEFORE")
        if (
            before
            and entry == "generic"
            and case[0] in ("decode1", "decode16", "decode64", "decode256")
        ):
            spec = importlib.util.spec_from_file_location("gdn_before", before)
            old = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(old)
            functions["before"] = old.fused_recurrent_gated_delta_rule_fwd
        # Alternating per-case order avoids always warming one implementation first.
        if case[0] in ("decode16", "decode256", "mtp", "tail"):
            functions = dict(reversed(list(functions.items())))
        candidate_error = None
        for name, fn in functions.items():
            for k, value in readonly.items():
                data[k].copy_(value)
            key = "candidate_accuracy" if name == "gems" else name + "_accuracy"
            try:
                validate(fn)
                row[key] = "PASS"
            except (AssertionError, NotImplementedError, TypeError) as exc:
                row[key] = "FAIL"
                row[name + "_error"] = repr(exc)
                if name == "gems":
                    candidate_error = exc
                # Retain the failed accuracy result, but never time an invalid baseline.
                continue
            except Exception as exc:
                if (
                    gems.vendor_name == "enflame"
                    and name == "native"
                    and base._vendor_native_unavailable(exc)
                ):
                    detail = str(exc).strip()
                    self._native_compile_error = (
                        detail.splitlines()[0] if detail else type(exc).__name__
                    )
                    row["native_error"] = (
                        "enflame: vLLM native baseline fails GCU compilation: "
                        + self._native_compile_error
                    )
                    continue
                raise
            try:
                # Only implementations passing the oracle are eligible for timing.
                values = _measure(fn, data, state0)
                validate(fn)
                latency = statistics.median(values)
                if not math.isfinite(latency) or latency <= 0:
                    if name == "native":
                        row["native_timing_error"] = (
                            f"Invalid native latency: {latency}"
                        )
                        continue
                    raise ValueError(f"Invalid {name} event latency: {latency}")
                row[name + "_samples_ms"] = values
                row[name + "_ms"] = latency
                if name == "native":
                    row["native_performance"] = "PASS"
            except (AssertionError, NotImplementedError, TypeError) as exc:
                row[name + "_timing_error"] = repr(exc)
                if isinstance(exc, AssertionError):
                    row[key] = "FAIL"
                    row[name + "_error"] = repr(exc)
                if name == "gems":
                    candidate_error = exc
        if (
            row["candidate_accuracy"] == "PASS"
            and row["native_accuracy"] == "PASS"
            and (row.get("native_ms") or 0) > 0
            and (row.get("gems_ms") or 0) > 0
        ):
            row["native_speedup"] = row["native_ms"] / row["gems_ms"]
            row["selected_source"] = "native"
        else:
            row["selected_source"] = None
        self._native_result.update(
            accuracy=row["native_accuracy"],
            performance=row["native_performance"],
            reason=row.get("native_error") or row.get("native_timing_error"),
        )
        print(json.dumps(row))
        target = os.environ.get("GDN_RESULTS")
        if target:
            with Path(target).open("a") as f:
                f.write(json.dumps(row) + "\n")
        if candidate_error is not None:
            raise candidate_error
        return {"native": row["native_ms"], "gems": row.get("gems_ms")}


@pytest.mark.fused_recurrent_gated_delta_rule_fwd
@pytest.mark.fused_recurrent_gated_delta_rule
def test_perf_fused_recurrent_gated_delta_rule():
    RecurrentGDNBenchmark().run()
