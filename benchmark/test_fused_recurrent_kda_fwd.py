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

from __future__ import annotations

import math
import statistics

import pytest
import torch

import flaggems_vllm
from baseline import fused_recurrent_kda_fwd as baseline
from flaggems_vllm.runtime import torch_device_fn
from tests.test_fused_recurrent_kda_fwd import (
    _clone_outputs,
    assert_outputs_close,
    assert_readonly_unchanged,
    cpu_reference,
    snapshot_readonly,
)

from . import base, consts
from .conftest import Config, update_result

gems_op = flaggems_vllm.fused_recurrent_kda_fwd


def _native_slot(*args, **kwargs):
    raise RuntimeError("Native slot must be handled by get_latency.")


def _measure_ascend_single(bench_fn, fn, kwargs: dict, dev, restore) -> float:
    prepare = True

    def call():
        nonlocal prepare
        if prepare:
            # Both upstream helpers invoke once before profiling; restore state
            # outside the timed region (same protocol as test_gdn_w8a16.py).
            restore()
            torch_device_fn.synchronize()
            prepare = False
        else:
            with torch_device_fn.device(dev):
                fn(**kwargs)

    return bench_fn(call, warmup=0, active=1)


class FusedRecurrentKDAFwdBenchmark(base.Benchmark):
    BASELINE_METRICS = ("latency_base", "speedup")
    DEFAULT_DTYPES = baseline.DTYPES
    DEFAULT_SHAPES = [(name,) for name in tuple(baseline.PERF_CASES)[:12]]
    DEFAULT_SHAPE_DESC = "case"

    def __init__(self, warmup: int = 5, repetitions: int = 25):
        self.warmup = warmup
        self.repetitions = repetitions
        self._latencies = None
        self._case_name = None
        self.native_op = None
        self.native_reason = None
        self._native_import_reason = None
        super().__init__(
            op_name=baseline.OP_NAME,
            torch_op=_native_slot,
            dtypes=baseline.DTYPES,
            gems_op=gems_op,
            is_inplace=True,
        )

    def init_user_config(self):
        if Config.mode != consts.BenchMode.KERNEL:
            raise ValueError(
                "fused_recurrent_kda_fwd uses --mode kernel "
                "with no-Graph device events."
            )
        super().init_user_config()
        self.native_op = None
        self.native_reason = None
        if "latency_base" not in self.to_bench_metrics:
            self.torch_op = None
            self._native_import_reason = "Native timing disabled by --metrics"
            return
        self.native_op = baseline.native()
        if self.native_op is gems_op:
            raise RuntimeError("Native baseline must not alias FlagGems candidate.")
        if self.native_op is None:
            self._native_import_reason = (
                baseline.NATIVE_UNAVAILABLE_REASON or "Native import unavailable"
            )
            self.torch_op = None
            self.to_bench_metrics = [
                m for m in self.to_bench_metrics if m not in self.BASELINE_METRICS
            ]
        else:
            self._native_import_reason = None

    def run(self):
        with pytest.MonkeyPatch.context() as patch:
            if Config.user_desired_metrics == ["latency"]:
                patch.setattr(Config, "base_data", None)
            super().run()

    def set_more_shapes(self):
        core = {s[0] for s in self.shapes}
        return [(name,) for name in baseline.PERF_CASES if name not in core]

    def record_shapes(self, *args, **kwargs):
        return {
            "case": self._case_name,
            "inputs": super().record_shapes(*args, **kwargs),
        }

    def get_input_iter(self, dtype):
        # Upstream vLLM 0.32 fused_recurrent_kda_fwd_kernel autotune starts with
        # (BV=4, num_warps=1), which crashes PPU SDK 2.0 ppu-llc (rc=139) on FP32;
        # keep gems_op verification + H100 vs_base measurement active for FP32.
        upstream_ppu_fp32_bug = (
            flaggems_vllm.vendor_name == "thead" and dtype == torch.float32
        )
        ppu_skip_reason = (
            "Upstream vLLM 0.32 fused_recurrent_kda_fwd autotune num_warps=1 "
            "triggers PPU SDK 2.0 ppu-llc segfault (rc=139) on FP32"
        )
        has_native = self.native_op is not None and not upstream_ppu_fp32_bug
        misses = []
        for (name,) in self.shapes:
            self._case_name = name
            self._latencies = None
            self.native_reason = (
                self._native_import_reason
                if self._native_import_reason is not None
                else (ppu_skip_reason if upstream_ppu_fp32_bug else None)
            )
            self.torch_op = _native_slot if has_native else None
            _, kwargs = baseline.build_inputs({"case": name}, dtype, self.device)
            yield (kwargs,)
            if self.native_reason:
                misses.append(
                    {
                        "shape": self.record_shapes(**kwargs),
                        "reason": self.native_reason,
                    }
                )
        if misses:
            update_result(
                self.op_name,
                {
                    "dtype": str(dtype),
                    "native_baseline_skip_reason": "; ".join(
                        dict.fromkeys(row["reason"] for row in misses)
                    ),
                    "native_baseline_misses": misses,
                },
            )

    def get_latency(self, op, *args, **kwargs):
        # Keep the established fixed-count protocol (5 warmups / 25 samples);
        # generic --warmup/--iter duration budgets do not apply here.
        if self._latencies is None:
            self._latencies = self._measure_pair(kwargs)
        return self._latencies.get("native" if op is _native_slot else "gems")

    def _exclude_native(
        self, exc: Exception, functions: dict, samples: dict | None = None
    ) -> None:
        self.native_reason = f"{type(exc).__name__}: {exc}"
        functions.pop("native", None)
        if samples is not None:
            samples.pop("native", None)
        self.torch_op = None

    def _measure_pair(self, kwargs: dict) -> dict[str, float | None]:
        dev = kwargs["q"].device
        state0 = kwargs["initial_state"].clone()
        out0 = None
        if kwargs["out"] is not None:
            kwargs["out"].fill_(float("nan"))
            out0 = kwargs["out"].clone()

        def restore():
            kwargs["initial_state"].copy_(state0)
            if out0 is not None:
                kwargs["out"].copy_(out0)

        expected = cpu_reference(**kwargs)
        functions = {"gems": self.gems_op}
        if self.torch_op is not None and self.native_op is not None:
            functions["native"] = self.native_op

        snapshots = {}
        for name, fn in list(functions.items()):
            restore()
            saved = snapshot_readonly(kwargs)
            try:
                with torch_device_fn.device(dev):
                    out = fn(**kwargs)
                    torch_device_fn.synchronize()
                assert_readonly_unchanged(saved)
                assert_outputs_close(out, expected)
            except Exception as exc:
                if name == "gems":
                    raise
                self._exclude_native(exc, functions)
                continue
            snapshots[name] = _clone_outputs(out)
        if "native" in snapshots:
            assert_outputs_close(snapshots["gems"], snapshots["native"])

        samples: dict[str, list[float]] = {name: [] for name in functions}
        for name, fn in list(functions.items()):
            try:
                for _ in range(self.warmup):
                    restore()
                    with torch_device_fn.device(dev):
                        fn(**kwargs)
            except Exception as exc:
                if name == "gems":
                    raise
                self._exclude_native(exc, functions, samples)

        torch_device_fn.synchronize()
        if flaggems_vllm.vendor_name == "ascend":
            from triton.backends.ascend.testing import (
                KernelMonitor,
                do_bench_npu_mspti,
                do_bench_npu_profiler,
            )

            timers = (
                [("mspti", do_bench_npu_mspti), ("profiler", do_bench_npu_profiler)]
                if KernelMonitor is not None
                else [("profiler", do_bench_npu_profiler)]
            )
            for timer_idx, (timer_name, bench_fn) in enumerate(timers):
                samples = {name: [] for name in functions}
                mspti_err = None
                for i in range(self.repetitions):
                    names = list(functions) if i % 2 == 0 else list(reversed(functions))
                    for name in names:
                        try:
                            lat = _measure_ascend_single(
                                bench_fn, functions[name], kwargs, dev, restore
                            )
                            if not math.isfinite(lat) or lat <= 0:
                                raise ValueError(
                                    f"Invalid {name} {timer_name} latency: {lat}"
                                )
                            samples[name].append(lat)
                        except Exception as exc:
                            if name != "gems":
                                self._exclude_native(exc, functions, samples)
                                continue
                            if timer_idx + 1 < len(timers):
                                mspti_err = f"{type(exc).__name__}: {exc}"
                                break
                            raise
                    if mspti_err is not None:
                        break
                if mspti_err is None:
                    break
                print(
                    f"[NPU Timer Fallback] case={self._case_name} "
                    f"mspti failed ({mspti_err}); "
                    f"re-sampling all {self.repetitions} reps with profiler"
                )
        else:
            for i in range(self.repetitions):
                names = list(functions) if i % 2 == 0 else list(reversed(functions))
                for name in names:
                    try:
                        restore()
                        torch_device_fn.synchronize()
                        start = torch_device_fn.Event(enable_timing=True)
                        end = torch_device_fn.Event(enable_timing=True)
                        with torch_device_fn.device(dev):
                            start.record()
                            functions[name](**kwargs)
                            end.record()
                        torch_device_fn.synchronize()
                        lat = start.elapsed_time(end)
                        if not math.isfinite(lat) or lat <= 0:
                            raise ValueError(f"Invalid {name} latency: {lat}")
                        samples[name].append(lat)
                    except Exception as exc:
                        if name == "gems":
                            raise
                        self._exclude_native(exc, functions, samples)

        for name, fn in list(functions.items()):
            restore()
            try:
                with torch_device_fn.device(dev):
                    out = fn(**kwargs)
                    torch_device_fn.synchronize()
                assert_outputs_close(out, expected)
            except Exception as exc:
                if name == "gems":
                    raise
                self._exclude_native(exc, functions, samples)

        return {name: statistics.median(vals) for name, vals in samples.items()}


@pytest.mark.fused_recurrent_kda_fwd
def test_fused_recurrent_kda_fwd_benchmark():
    FusedRecurrentKDAFwdBenchmark().run()
