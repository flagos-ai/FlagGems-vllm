# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
"""State-restored, no-Graph timing of the complete fp8_ds_mla prefill call."""

import math
import statistics
import time
from pathlib import Path

import pytest
import torch

import flaggems_vllm as gems
from baseline import fused_kimi_k3_mla_key_concat_ds_mla_insert as workload
from benchmark import conftest as report
from benchmark import consts
from benchmark.base import Benchmark
from benchmark.consts import BenchMode
from flaggems_vllm.runtime import torch_device_fn
from tests.test_fused_kimi_k3_mla_key_concat_ds_mla_insert import reference_inplace


def _storage(tensor):
    n = tensor.untyped_storage().nbytes() // tensor.element_size()
    return tensor.as_strided((n,), (1,), 0)


@workload.single_cpu_thread()
def _expected(binding, dtype):
    args, kwargs = workload.build_inputs(binding, dtype, "cpu")
    reference_inplace(*args, **kwargs)
    return args


@workload.single_cpu_thread()
def _qualify(op, args, expected):
    pairs = [(x, ref) for x, ref in zip(args, expected) if isinstance(x, torch.Tensor)]
    pointers = [x.data_ptr() for x, _ in pairs]
    torch_device_fn.synchronize()
    started = time.perf_counter()
    result = op(*args)
    torch_device_fn.synchronize()
    first_call_ms = (time.perf_counter() - started) * 1000
    assert result is None, "prefill epilogue must return None"
    for (x, ref), original_pointer in zip(pairs, pointers):
        assert x.data_ptr() == original_pointer
        assert (x.shape, x.stride(), x.storage_offset(), x.dtype) == (
            ref.shape,
            ref.stride(),
            ref.storage_offset(),
            ref.dtype,
        )
        # Check the whole backing buffer, including read-only projection slices,
        # page/row padding, unused slots and the unrotated portion of Q.
        actual, wanted = _storage(x).cpu().view(torch.uint8), _storage(ref).view(
            torch.uint8
        )
        if not torch.equal(actual, wanted):
            torch.testing.assert_close(actual, wanted, rtol=0, atol=0)
    return first_call_ms


def _measure(op, args, snapshots):
    # Benchmark.get_latency has no untimed reset hook and may use a
    # graph-based backend timer. Use identical device events for both providers.
    buffers = [_storage(args[i]) for i in workload.MUTATED_INPUTS]
    start = torch_device_fn.Event(enable_timing=True)
    end = torch_device_fn.Event(enable_timing=True)

    def reset():
        for tensor, initial in zip(buffers, snapshots):
            tensor.copy_(initial)
        torch_device_fn.synchronize()

    deadline = time.perf_counter() + report.Config.warm_up / 1000
    warmups = 0
    while warmups < 5 or time.perf_counter() < deadline:
        reset()
        op(*args)
        torch_device_fn.synchronize()
        warmups += 1

    samples = []
    deadline = time.perf_counter() + report.Config.repetition / 1000
    while len(samples) < 25 or time.perf_counter() < deadline:
        reset()
        start.record()
        op(*args)
        end.record()
        torch_device_fn.synchronize()
        samples.append(float(start.elapsed_time(end)))
    if any(not math.isfinite(t) or t <= 0 for t in samples):
        raise ValueError(f"invalid device-event samples in ms: {samples}")
    return statistics.median(samples), samples, warmups


def _native_slot(*args):
    raise RuntimeError("the benchmark must resolve native before dispatch")


class PrefillBenchmark(Benchmark):
    DEFAULT_SHAPES = workload.CASES
    DEFAULT_SHAPE_DESC = ", ".join(workload.FIELDS)
    DEFAULT_SHAPE_FILES = str(Path(__file__).with_name("core_shapes.yaml"))
    DEFAULT_DTYPES = workload.DTYPES
    DEFAULT_METRICS = ["latency_base", "latency", "speedup"]

    def init_default_config(self):
        self.set_shapes(report.Config.shape_file or self.DEFAULT_SHAPE_FILES)

    def set_metrics(self, user_desired_metrics):
        # The common dependency validator expects prerequisites before speedup.
        if user_desired_metrics:
            ordered = dict.fromkeys([*self.DEFAULT_METRICS, *user_desired_metrics])
            user_desired_metrics = [m for m in ordered if m in user_desired_metrics]
        super().set_metrics(user_desired_metrics)

    def set_shapes(self, shape_file_path=None):
        shape_file_path = shape_file_path or self.DEFAULT_SHAPE_FILES
        if Path(shape_file_path).resolve() == Path(self.DEFAULT_SHAPE_FILES).resolve():
            self.shapes = workload.CASES
        else:
            super().set_shapes(shape_file_path)
        if not self.shapes or any(
            len(row) != len(workload.FIELDS) for row in self.shapes
        ):
            raise ValueError(
                f"expected [{self.DEFAULT_SHAPE_DESC}] for each configuration"
            )
        if len(set(self.shapes)) != len(self.shapes):
            raise ValueError("duplicate prefill benchmark configurations")

    def init_user_config(self):
        super().init_user_config()
        if (
            self.mode != BenchMode.KERNEL
            or report.Config.warm_up < 0
            or report.Config.repetition <= 0
        ):
            raise ValueError(
                "prefill requires --mode kernel, --warmup >= 0, and --iter > 0"
            )
        self.native_op = None
        self.native_reason = "native timing disabled by --metrics"
        if "latency_base" in self.to_bench_metrics:
            self.native_op = workload.native()
            self.native_reason = workload.NATIVE_UNAVAILABLE_REASON
        self.protocol = dict(
            graph=False,
            timer="device events enclosing one preallocated public call",
            reset="complete q, k_out, k_cache backing buffers; synchronize before start event",
            unit="ms",
            reduction="median",
            warmup_budget_ms=report.Config.warm_up,
            sample_budget_ms=report.Config.repetition,
            budget_clock="wall time including untimed restores",
            minimum_warmups=5,
            minimum_samples=25,
        )

    def get_input_iter(self, dtype):
        for shape in self.shapes:
            self.binding = dict(zip(workload.FIELDS, shape))
            config = workload.config(self.binding, dtype)
            report.Config.base_data = None
            self.row_key = (config["case"], str(dtype))
            self.scaling_dtype = torch.float32  # RoPE and per-tile scale computation
            args, kwargs = workload.build_inputs(self.binding, dtype, self.device)
            self.expected = _expected(self.binding, dtype)
            self.snapshots = [
                _storage(args[i]).clone() for i in workload.MUTATED_INPUTS
            ]
            first_ms = _qualify(self.gems_op, args, self.expected)
            self.row = dict(
                config=config,
                candidate_accuracy="PASS",
                candidate_first_call_wall_ms=first_ms,
                native_status="NOT_RUN",
                native_reason=self.native_reason,
                native_provenance=(
                    workload.NATIVE_PROVENANCE
                    if "latency_base" in self.to_bench_metrics
                    else None
                ),
                timing_protocol=self.protocol,
            )
            self.row["offline_reason"] = None
            self.rows[self.row_key] = self.row
            yield (*args, kwargs)

    def _select_offline(self, key, dtype, config, info):
        data = self.offline
        if not data or "speedup" not in self.to_bench_metrics:
            return None
        row, reason = consts.lookup_base_record_ex(
            data, self.op_name, dtype, {"baseline_key": key}
        )
        if not row:
            return reason
        if row.get("config") != config:
            return "offline workload configuration mismatch"
        entry = data[self.op_name]
        protocol = row.get("timing_protocol", entry.get("timing_protocol"))
        if "timing_protocol" in entry and protocol != entry["timing_protocol"]:
            return "conflicting offline timing protocols"
        if protocol != self.protocol and not (
            self.mode == consts.BenchMode.KERNEL
            and protocol
            == "no-graph-device-event-reset-outside-5warmup-25sample-median"
        ):
            return "offline timing protocol mismatch"
        # Public collector rows may omit the local native qualification fields.
        for field in (
            "status",
            "native_status",
            "accuracy",
            "native_accuracy",
            "native_timing",
        ):
            if field in row and str(row[field]).lower() not in ("pass", "passed", "ok"):
                return row.get("reason") or f"invalid offline {field}"
        ms = row.get("latency_ms")
        if (
            row.get("error_msg")
            or row.get("unsupported_reason")
            or type(ms) not in (float, int)
            or not math.isfinite(ms)
            or ms <= 0
        ):
            return "invalid offline measurement"
        # Benchmark.run otherwise reports an unscaled ratio for a missing factor.
        factor = consts.lookup_scaling_factor(
            data,
            gems.vendor_name,
            row.get("bottle_neck_unit"),
            self.scaling_dtype or dtype,
        )
        if not factor or not math.isfinite(factor) or factor <= 0:
            return "missing device scaling factor"
        info.update(
            base_latency_ms=ms,
            base_scaling_factor=factor,
            base_bottleneck=row.get("bottle_neck_unit"),
        )
        report.Config.base_data = data
        return None

    def record_shapes(self, *args, **kwargs):
        return dict(
            case=self.row_key[0],
            baseline_key=self.row_key[0],
            inputs=super().record_shapes(*args, **kwargs),
        )

    def get_latency(self, op, *args, **kwargs):
        if op is not self.torch_op:
            if self.row["native_status"] != "PASS":
                try:
                    self.row["offline_reason"] = self._select_offline(
                        *self.row_key, self.row["config"], self.row
                    )
                except (AttributeError, TypeError, ValueError) as exc:
                    self.row["offline_reason"] = f"invalid offline metadata: {exc}"
            latency, samples, warmups = _measure(op, args, self.snapshots)
            self.row.update(candidate_samples_ms=samples, candidate_warmups=warmups)
            if "base_latency_ms" in self.row:
                self.row["base_raw_speedup"] = self.row["base_latency_ms"] / latency
            return latency
        if self.native_op is None:
            return None
        # A failing native may write through a read-only argument. Its entire
        # input set is independent of the candidate and the reference.
        native_args, _ = workload.build_inputs(self.binding, args[0].dtype, self.device)
        phase = "qualification"
        try:
            self.row["native_first_call_wall_ms"] = _qualify(
                self.native_op, native_args, self.expected
            )
            self.row["native_accuracy"] = "PASS"
            phase = "timing"
            latency, samples, warmups = _measure(
                self.native_op, native_args, self.snapshots
            )
        except Exception as exc:
            unavailable = phase == "qualification" and isinstance(
                exc, NotImplementedError
            )
            self.row.update(
                native_status="NOT_RUN" if unavailable else "FAIL",
                native_reason=f"native {phase}: {exc!r}",
            )
            return None
        self.row.update(
            native_status="PASS", native_samples_ms=samples, native_warmups=warmups
        )
        return latency

    def run(self):
        with pytest.MonkeyPatch.context() as patch:
            self.rows = {}
            self.offline = report.Config.base_data
            patch.setattr(report.Config, "base_data", None)
            first = len(report.TEST_RESULTS.get(self.op_name, {}).get("details", []))
            super().run()

        # Preserve the standard per-dtype result and decorate its measured rows.
        for detail in report.TEST_RESULTS.get(self.op_name, {}).get("details", [])[
            first:
        ]:
            misses = []
            for row in detail["result"]:
                row.update(self.rows[row["shape_detail"]["case"], detail["dtype"]])
                if row["compared_speedup"] is None and row["offline_reason"]:
                    row["base_miss_reason"] = row["offline_reason"]
                if row["native_reason"]:
                    misses.append(
                        dict(shape=row["shape_detail"], reason=row["native_reason"])
                    )
                    if row["compared_speedup"] is None:
                        row["base_miss_reason"] = "; ".join(
                            filter(None, (row["native_reason"], row["offline_reason"]))
                        )
            if misses:
                detail.update(
                    native_baseline_misses=misses,
                    native_baseline_skip_reason="; ".join(
                        dict.fromkeys(m["reason"] for m in misses)
                    ),
                )


@pytest.mark.fused_kimi_k3_mla_key_concat_ds_mla_insert
def test_fused_kimi_k3_mla_key_concat_ds_mla_insert():
    PrefillBenchmark(
        op_name=workload.OP_NAME,
        torch_op=_native_slot,
        gems_op=gems.fused_kimi_k3_mla_key_concat_ds_mla_insert,
        is_inplace=workload.IS_INPLACE,
    ).run()
