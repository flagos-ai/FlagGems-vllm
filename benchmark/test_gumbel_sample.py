# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
"""Cumulative vLLM feature benchmarks; raw calls use the same no-Graph timer."""

import inspect
import json
import math
import os
import re
from functools import lru_cache

import pytest
import torch
import triton

import flaggems_vllm
from flaggems_vllm.runtime import torch_device_fn

from . import base, conftest
from . import gumbel_workload as workload
from .gumbel_baseline import normalize_case
from .gumbel_reference import load_reference

pytestmark = pytest.mark.gumbel_sample
_DETAIL = None
_NATIVE_SKIP_REASONS = []

# Cumulative coverage is explicit here: 0.24 -> 16, 0.31 -> 17,
# 0.32 -> 18, latest with bias -> 19. Version AND signature must allow a
# feature. Explicit source trees have no release version; use their signature.
VERSION_CASES = (
    ("0.24", (0, 24), None, ()),
    ("0.31", (0, 31), "draft", ("is_drafting",)),
    (
        "0.32",
        (0, 32),
        "cache_source_col0",
        ("is_drafting", "logits_cache", "logits_cache_col", "logits_cache_source"),
    ),
    ("latest", (0, 32), "bias", ("is_drafting", "bias")),
)


@lru_cache(maxsize=1)
def reference():
    try:
        if os.environ.get("GUMBEL_BENCH_DISABLE_NATIVE"):
            raise RuntimeError(os.environ["GUMBEL_BENCH_DISABLE_NATIVE"])
        op, version = load_reference()
        parameters = inspect.signature(op).parameters
        if "is_drafting" in parameters and tuple(parameters)[6] != "is_drafting":
            raise ValueError("is_drafting must be the seventh input")
        if version is not None:
            match = re.match(r"^(\d+)\.(\d+)", version)
            if match is None or tuple(map(int, match.groups())) < (0, 24):
                raise ValueError(
                    f"vLLM {version!r} is outside the 0.24+ benchmark scope"
                )
        prefix = (
            "logits",
            "expanded_idx_mapping",
            "temperature",
            "seed",
            "pos",
            "apply_temperature",
        )
        if tuple(parameters)[:6] != prefix:
            raise ValueError("incompatible gumbel_sample input signature")
        inspect.signature(op).bind(
            *((None,) * 5 + (True,) + ((False,) if "is_drafting" in parameters else ()))
        )
        return op, version, None
    except Exception as exc:
        return None, None, f"{type(exc).__name__}: {exc}"


def versioned_grid():
    cases = workload.grid()
    op, version, _ = reference()
    if op is None:
        return cases
    match = re.match(r"^(\d+)\.(\d+)", version or "")
    release = tuple(map(int, match.groups())) if match else None
    parameters = inspect.signature(op).parameters
    for group, minimum, feature, required in VERSION_CASES[1:]:
        if (version is None or (release is not None and release >= minimum)) and all(
            name in parameters for name in required
        ):
            cases.append(
                {
                    "shape": [4, 4097],
                    "temperature": 0.8,
                    "feature": feature,
                    "version_group": group,
                }
            )
    return cases


def _chip_name():
    try:
        return torch_device_fn.get_device_name()
    except Exception:
        return None


def _record(row, metric, native_reason):
    """Keep base and feature rows under one dtype with unique case keys."""
    global _DETAIL
    if _DETAIL is None:
        _DETAIL = {
            "op_name": "gumbel_sample",
            "dtype": "torch.float32",
            "mode": "kernel",
            "level": conftest.Config.bench_level.value,
            "result": [],
        }
        conftest.update_result("gumbel_sample", _DETAIL)
    if native_reason and native_reason not in _NATIVE_SKIP_REASONS:
        _NATIVE_SKIP_REASONS.append(native_reason)
    if _NATIVE_SKIP_REASONS:
        _DETAIL["native_baseline_skip_reason"] = "; ".join(_NATIVE_SKIP_REASONS)
    _DETAIL["result"].append(metric)
    print("GUMBEL_BENCH " + json.dumps(row, sort_keys=True))
    output = os.environ.get("GUMBEL_BENCH_OUTPUT")
    if output:
        with open(output, "a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, sort_keys=True) + "\n")


class GumbelSampleBenchmark(base.Benchmark):
    """Keep the frozen timer and failure policy separate from the generic loop."""

    def __init__(self, binding, request):
        super().__init__(
            op_name=workload.OP_NAME,
            torch_op=None,
            gems_op=flaggems_vllm.gumbel_sample,
            dtypes=workload.DTYPES,
            is_inplace=workload.IS_INPLACE,
        )
        self.binding, self.request = binding, request

    def get_latency(self, op, *args, **kwargs):
        return triton.testing.do_bench(
            lambda: op(*args, **kwargs), warmup=25, rep=100, return_mode="median"
        )

    def _measure(self, op, args, kwargs):
        latency_ms = self.get_latency(op, *args, **kwargs)
        if not math.isfinite(latency_ms) or latency_ms <= 0:
            raise ValueError(f"invalid gumbel latency: {latency_ms!r}")
        return {
            "median_us": latency_ms * 1000,
            "latency_ms": latency_ms,
            "timing_protocol": workload.TIMING_PROTOCOL,
        }

    def run(self):
        binding, request = self.binding, self.request
        if conftest.Config.mode.value != "kernel":
            raise ValueError("gumbel supports only the frozen no-Graph kernel mode")
        requested = conftest.Config.user_desired_dtypes
        if requested and requested != [torch.float32]:
            raise ValueError("gumbel performance coverage is FP32 only")
        self.set_dtypes(requested)
        fixture = workload.Case(binding, flaggems_vllm.device)
        fixture.qualify(self.gems_op, fixture.args)
        candidate = self._measure(self.gems_op, fixture.args, fixture.kwargs)
        fixture.check_state()  # Check timed writes before qualification resets.
        fixture.qualify(self.gems_op, fixture.args)
        cfg = workload.config(binding, torch.float32)
        native, version, native_reason = reference()
        self.torch_op = native
        identity = {
            "version": version,
            "source": inspect.getsourcefile(native) if native is not None else None,
            "signature": str(inspect.signature(native)) if native is not None else None,
            "kind": (
                "source_tree"
                if native is not None and version is None
                else "installed_vllm"
            ),
        }
        metric = {
            "shape_detail": workload.key_shape(binding),
            "latency": candidate["latency_ms"],
            "latency_base": None,
            "speedup": None,
            "timing_protocol": workload.TIMING_PROTOCOL,
            "workload_config": cfg,
            "native_identity": identity,
            "baseline_kind": "unavailable",
            "native_baseline_skip_reason": native_reason,
        }
        row = {
            "vendor": flaggems_vllm.vendor_name,
            "device": str(flaggems_vllm.device),
            "chip": _chip_name(),
            "shape": binding["shape"],
            "case_key": workload.key_shape(binding),
            "dtype": "float32",
            "stride": fixture.args[0].stride(),
            "temperature": binding["temperature"],
            "version_group": binding.get("version_group", "0.24"),
            "graph": False,
            "scope": cfg["timing"]["scope"],
            "rng": cfg["rng"],
            "timing_protocol": workload.TIMING_PROTOCOL,
            "candidate": candidate,
            "native_identity": identity,
            "baseline_kind": "unavailable",
            "native_baseline_skip_reason": native_reason,
            "native_ratio": None,
        }
        if conftest.Config.base_data is not None:
            comparison = normalize_case(
                conftest.Config.base_data,
                metric["shape_detail"],
                torch.float32,
                cfg,
                candidate["latency_ms"],
                row["vendor"],
                row["chip"],
                base_data_source=request.config.getoption("--base-data"),
                timing_protocol=workload.TIMING_PROTOCOL,
            )
            metric.update(comparison)
            row.update(comparison)
        if native is not None:
            try:
                # Separate allocations give both implementations identical initial
                # cache contents; neither side can inherit the other's writes.
                native_fixture = workload.Case(binding, flaggems_vllm.device)
                legacy = "is_drafting" not in inspect.signature(native).parameters
                native_args = native_fixture.args[:6] if legacy else native_fixture.args
                different_rng = legacy and binding["temperature"] != 0
                probe = (
                    workload.categorical_probe(native, native_fixture.device)
                    if different_rng
                    else None
                )
                policy = {
                    "different_rng": different_rng,
                    "allow_accuracy_warning": flaggems_vllm.vendor_name == "ascend"
                    and not legacy,
                }
                qualifications = {}
                qualifications["pre_timing"] = native_fixture.qualify(
                    native, native_args, **policy
                )
                metric["native_qualification"] = row["native_qualification"] = (
                    qualifications
                )
                native_time = self._measure(native, native_args, native_fixture.kwargs)
                native_fixture.check_state()
                qualifications["post_timing"] = native_fixture.qualify(
                    native, native_args, **policy
                )
                warning = any(
                    item["status"] == "accuracy_warning"
                    for item in qualifications.values()
                )
                qualification = {
                    "status": "accuracy_warning" if warning else "passed",
                    **qualifications,
                }
                if probe is not None:
                    qualification["categorical_probe"] = probe
                if warning:
                    print(
                        "WARNING gumbel native accuracy: "
                        + json.dumps(qualification, sort_keys=True)
                    )
                baseline_kind = (
                    "native_vllm_different_rng_operator_task"
                    if different_rng
                    else "native_vllm_accuracy_warning" if warning else "native_vllm"
                )
                metric.update(
                    baseline_kind=baseline_kind,
                    latency_base=native_time["latency_ms"],
                    speedup=native_time["latency_ms"] / candidate["latency_ms"],
                    native_qualification=qualification,
                )
                row.update(
                    native=native_time,
                    speedup=metric["speedup"],
                    native_ratio=None if different_rng else metric["speedup"],
                    baseline_kind=baseline_kind,
                    native_qualification=qualification,
                )
            except Exception as exc:
                native_reason = f"native qualification/execution failed: {type(exc).__name__}: {exc}"
                metric.update(
                    error_msg=native_reason, native_baseline_skip_reason=native_reason
                )
                row.update(
                    native_error=native_reason,
                    native_baseline_skip_reason=native_reason,
                )
                _record(row, metric, native_reason)
                conftest.TEST_RESULTS.setdefault("gumbel_sample", {}).update(
                    result="failed", reason=native_reason, test_case=request.node.nodeid
                )
                pytest.exit(native_reason, returncode=1)
        _record(row, metric, native_reason)
        if metric["speedup"] is not None:
            assert metric["speedup"] >= 0.9, row


@pytest.mark.parametrize("binding", versioned_grid(), ids=workload.key_shape)
def test_gumbel_sample_benchmark(binding, request):
    GumbelSampleBenchmark(binding, request).run()
