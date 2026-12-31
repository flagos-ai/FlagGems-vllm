# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
"""Standard report path with per-call cache reset and no Graph timing."""

import math
import statistics
import time
from pathlib import Path

import pytest
import torch

import flaggems_vllm
from baseline import triton_reshape_and_cache_flash as workloads
from flaggems_vllm.runtime import torch_device_fn

from . import base, conftest, consts

# The base runner can keep a Gems-only row when this slot returns None.
_NATIVE_SLOT = object()
_SHAPE_FIELDS = workloads.SHAPE_FIELDS
_TIMING_PROTOCOL = {
    "graph": False,
    "reset": "full allocations before every invocation, outside event interval",
    "minimum_samples": 25,
    "budget_clock": "wall clock including untimed reset/synchronize",
    "reduction": "median",
    "unit": "ms",
}


def _positive_finite(value):
    return (
        isinstance(value, (float, int))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value > 0
    )


def _ascend_scatter(
    key, value, key_cache, value_cache, slot_mapping, kv_cache_dtype, k_scale, v_scale
):
    # Same Norm-mode operation as vllm_ascend's BaseDeviceAdaptor.
    return torch.ops.npu.npu_scatter_pa_kv_cache.default(
        key, value, key_cache, value_cache, slot_mapping, cache_mode="Norm"
    )


class CacheFlashBenchmark(base.Benchmark):
    DEFAULT_SHAPE_FILES = str(Path(__file__).with_name("core_shapes.yaml"))
    DEFAULT_SHAPE_DESC = ",".join(_SHAPE_FIELDS)

    def set_shapes(self, shape_file_path=None):
        # The baseline owns the matrix. Preserve explicit external shape files.
        if Path(shape_file_path).resolve() != Path(self.DEFAULT_SHAPE_FILES).resolve():
            super().set_shapes(shape_file_path)
            return
        self.shape_desc = self.DEFAULT_SHAPE_DESC
        self.shapes = list(workloads.CORE_SHAPES)
        if (
            conftest.Config.bench_level == consts.BenchLevel.COMPREHENSIVE
            and not conftest.Config.query
        ):
            self.shapes.extend(workloads.COMPREHENSIVE_EXTRA_SHAPES)

    def init_user_config(self):
        super().init_user_config()
        if self.mode != consts.BenchMode.KERNEL:
            raise ValueError("cache benchmark requires --mode kernel with no Graph")
        self._records = {}
        self._native = None
        self._native_reason = "native timing disabled by --metrics"
        if "latency_base" in self.to_bench_metrics:
            try:
                native = workloads.native()
                if native is self.gems_op:
                    raise RuntimeError("native resolves to the Gems candidate")
                self._native = native
                self._native_reason = workloads.NATIVE_UNAVAILABLE_REASON
                if native is None and self._native_reason is None:
                    self._native_reason = "installed vLLM callable unavailable"
            except Exception as exc:
                self._native_reason = (
                    f"native resolution failed: {type(exc).__name__}: {exc}"
                )

    def run(self):
        config = conftest.Config
        details = conftest.TEST_RESULTS.get(self.op_name, {}).get("details", [])
        first_new_detail = len(details)
        if config.user_desired_metrics == ["latency"]:
            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(config, "base_data", None)
                super().run()
        else:
            super().run()
        for detail in conftest.TEST_RESULTS.get(self.op_name, {}).get("details", [])[
            first_new_detail:
        ]:
            misses = []
            for row in detail["result"]:
                shape = row["shape_detail"]
                row.update(self._records[detail["dtype"], shape["case"]])
                if row["speedup"] is not None:
                    row["selected_source"] = "native"
                elif row["compared_speedup"] is not None:
                    row["selected_source"] = "nv_baseline"
                else:
                    row["selected_source"] = None
                if row["native_reason"]:
                    misses.append({"shape": shape, "reason": row["native_reason"]})
            # Optest uses this field for latency-only rows and mixed sources.
            if misses:
                detail["native_baseline_skip_reason"] = "; ".join(
                    dict.fromkeys(miss["reason"] for miss in misses)
                )
                detail["native_baseline_misses"] = misses

    def record_shapes(self, *args, **kwargs):
        # Stable, actual tensor shapes with variant metadata for optest keys.
        case = workloads.key_shape(self._binding)
        return {
            "case": case,
            "baseline_key": case,
            "inputs": super().record_shapes(*args, **kwargs),
            "config": workloads.config(self._binding, self._dtype),
        }

    @staticmethod
    def _bytes(tensor):
        return workloads.backing(tensor).view(torch.uint8)

    def _reset(self, args):
        for cache, saved in zip(args[2:4], self._poison):
            self._bytes(cache).copy_(saved)
        torch_device_fn.synchronize()

    @staticmethod
    def _identity(tensor):
        return (
            tensor.data_ptr(),
            tensor.untyped_storage().data_ptr(),
            tensor.storage_offset(),
            tensor.shape,
            tensor.stride(),
            tensor.dtype,
        )

    def _check_result(self, result, tensors, identities):
        assert result is None
        for tensor, identity, expected in zip(tensors, identities, self._expected):
            assert self._identity(tensor) == identity
            torch.testing.assert_close(
                self._bytes(tensor).cpu(), expected, rtol=0, atol=0
            )

    def _build_inputs(self, dtype):
        args, kwargs = workloads.build_inputs(self._binding, dtype, self.device)
        # Benchmark.unpack_to_args_kwargs ignores bare strings. Use the same
        # kwargs convention for both implementations.
        return args[:5], dict(
            kv_cache_dtype=args[5], k_scale=args[6], v_scale=args[7], **kwargs
        )

    def get_input_iter(self, dtype):
        for shape in self.shapes:
            if len(shape) != len(_SHAPE_FIELDS):
                raise ValueError(
                    f"cache flash shapes must have {self.DEFAULT_SHAPE_DESC}"
                )
            self._binding, self._dtype = dict(zip(_SHAPE_FIELDS, shape)), dtype
            args, kwargs = self._build_inputs(dtype)
            self._poison = [self._bytes(t).clone() for t in args[2:4]]
            self._expected = [
                *(self._bytes(t).cpu().clone() for t in args[:2]),
                *workloads.reference((*args, *kwargs.values())),
                *(
                    self._bytes(t).cpu().clone()
                    for t in (args[4], kwargs["k_scale"], kwargs["v_scale"])
                ),
            ]
            self._row_metadata = {
                "native_status": (
                    "NOT_RUN"
                    if "latency_base" not in self.to_bench_metrics
                    else "UNAVAILABLE"
                ),
                "native_reason": self._native_reason,
                "native_provenance": (
                    workloads.NATIVE_PROVENANCE if self._native else None
                ),
                "timing_protocol": {
                    **_TIMING_PROTOCOL,
                    "warmup_budget_ms": conftest.Config.warm_up,
                    "sample_budget_ms": conftest.Config.repetition,
                },
            }
            self._records[str(dtype), workloads.key_shape(self._binding)] = (
                self._row_metadata
            )
            yield (*args, kwargs)

    def get_latency(self, op, *args, **kwargs):
        # The common timer has no reset hook outside the measured interval.
        candidate = op is self.gems_op
        if op is _NATIVE_SLOT:
            op = self._native
            if op is None and args[0].device.type == "npu":
                key, value, kc, vc, slots = args
                if (
                    kwargs["kv_cache_dtype"] != "auto"
                    or key.dtype not in (torch.float16, torch.bfloat16)
                    or key.dtype != value.dtype
                    or kc.dtype != key.dtype
                    or vc.dtype != key.dtype
                    or kc.ndim != 4
                    or slots.numel() != key.shape[0]
                    or not all(t.is_contiguous() for t in args)
                ):
                    self._row_metadata["native_reason"] = (
                        "NPU Norm scatter requires dense ordinary 4D FP16/BF16 caches"
                    )
                    return None
                op = _ascend_scatter
                self._row_metadata["native_provenance"] = {
                    "module": "torch.ops.npu",
                    "op": "npu_scatter_pa_kv_cache.default",
                    "cache_mode": "Norm",
                }
            if op is None:
                return None
        phase = "qualification"
        try:
            if not candidate:
                # A failed native call must not contaminate the candidate's
                # input allocations or tensor metadata.
                args, kwargs = self._build_inputs(self._dtype)
            tensors = (*args, kwargs["k_scale"], kwargs["v_scale"])
            identities = [self._identity(t) for t in tensors]
            self._reset(args)
            result = op(*args, **kwargs)
            torch_device_fn.synchronize()
            self._check_result(result, tensors, identities)
            # A native byte copy of prequantized input can pass the bit check
            # even if its platform interprets those bytes as a different FP8.
            if not candidate and kwargs["kv_cache_dtype"].startswith("fp8"):
                native_fmt = workloads.NATIVE_PROVENANCE["fp8_dtype"]
                expected_fmt = self._binding.get("format", workloads.fp8_dtype())
                if native_fmt != str(expected_fmt):
                    raise ValueError(
                        f"native cache format {native_fmt} differs from {expected_fmt}"
                    )
            phase = "timing"
            start_budget = time.perf_counter()
            while time.perf_counter() - start_budget < conftest.Config.warm_up / 1000:
                self._reset(args)
                op(*args, **kwargs)
                torch_device_fn.synchronize()
            samples = []
            start_budget = time.perf_counter()
            while (
                len(samples) < _TIMING_PROTOCOL["minimum_samples"]
                or time.perf_counter() - start_budget
                < conftest.Config.repetition / 1000
            ):
                self._reset(args)
                begin = torch_device_fn.Event(enable_timing=True)
                end = torch_device_fn.Event(enable_timing=True)
                begin.record()
                result = op(*args, **kwargs)
                end.record()
                end.synchronize()
                samples.append(begin.elapsed_time(end))
            self._check_result(result, tensors, identities)
            latency = statistics.median(samples)
            if not _positive_finite(latency):
                raise ValueError(f"invalid median latency: {latency}")
        except Exception as exc:
            if candidate:
                raise
            self._row_metadata.update(
                native_status="FAIL",
                native_reason=f"native {phase} failed: {type(exc).__name__}: {exc}",
            )
            return None

        self._row_metadata.setdefault("samples_ms", {})[
            "candidate" if candidate else "native"
        ] = samples
        if candidate:
            self._row_metadata["candidate_accuracy"] = "PASS"
            if "speedup" not in self.to_bench_metrics:
                self._row_metadata["base_miss_reason"] = "speedup disabled by --metrics"
        else:
            self._row_metadata.update(native_status="PASS", native_reason=None)
        return latency


@pytest.mark.triton_reshape_and_cache_flash
def test_triton_reshape_and_cache_flash():
    bench = CacheFlashBenchmark(
        op_name=workloads.OP_NAME,
        torch_op=_NATIVE_SLOT,
        gems_op=flaggems_vllm.triton_reshape_and_cache_flash,
        dtypes=workloads.DTYPES,
        is_inplace=workloads.IS_INPLACE,
    )
    bench.run()
