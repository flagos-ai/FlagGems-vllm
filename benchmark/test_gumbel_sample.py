# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
"""Cumulative vLLM feature benchmarks; raw calls use the same no-Graph timer."""

import ast
import builtins
import inspect
import json
import math
import os
import re
import sys
from functools import lru_cache
from importlib import import_module
from importlib.metadata import version as installed_version
from pathlib import Path
from types import ModuleType, SimpleNamespace
from uuid import uuid4

import pytest
import torch
import triton

import flaggems_vllm
from flaggems_vllm.runtime import torch_device_fn

from . import base, conftest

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


TIMING_PROTOCOL = "triton-do-bench-no-graph-25ms-warmup-100ms-median"
SHAPES = (
    (1, 127),
    (1, 1024),
    (4, 4097),
    (16, 32000),
    (64, 32768),
    (1, 128256),
    (16, 128256),
    (128, 151936),
)


SEED = 0x123456789ABCDEF


def load_reference():
    reason = os.environ.get("GUMBEL_BENCH_DISABLE_NATIVE")
    if reason:
        raise RuntimeError(f"vLLM reference disabled: {reason}")
    checkout = os.environ.get("GUMBEL_NATIVE_SOURCE_ROOT")
    if checkout:
        # The installed wheel's version does not describe a separate checkout.
        return _from_checkout(Path(checkout).resolve()), None

    module = import_module("vllm.v1.worker.gpu.sample.gumbel")
    return _sampler(module), installed_version("vllm")


def _sampler(module):
    op = module.gumbel_sample
    if getattr(op, "__globals__", None) is not vars(module):
        raise ValueError(
            "vLLM sampler was replaced; cannot time it as an independent reference"
        )
    return op


def _module(path):
    module = ModuleType(f"_gumbel_benchmark_{path.stem}_{uuid4().hex}")
    module.__file__ = str(path)
    # Triton looks up the defining module and the original source when compiling.
    sys.modules[module.__name__] = module
    return module


@lru_cache(maxsize=None)
def _from_checkout(root):
    """Allow the existing source-only override without replacing installed vLLM."""
    import triton
    import triton.language as tl

    gpu = root / "vllm/v1/worker/gpu"
    path = gpu / "sample/gumbel.py"
    source = path.read_bytes()

    def source_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "vllm.triton_utils" and set(fromlist) == {"tl", "triton"}:
            return SimpleNamespace(tl=tl, triton=triton)
        if name == "vllm.v1.worker.gpu.spec_decode.draft_logits":
            # This file also imports the distributed model runner. The sampler
            # only needs this one JIT helper, including its original decorator.
            helper_path = gpu / "spec_decode/draft_logits.py"
            tree = ast.parse(helper_path.read_bytes(), filename=str(helper_path))
            nodes = [
                n
                for n in tree.body
                if isinstance(n, ast.FunctionDef) and n.name == "draft_logits_row"
            ]
            if len(nodes) != 1 or tuple(fromlist) != ("draft_logits_row",):
                raise ImportError(f"Unsupported sampler dependency in {helper_path}")
            helper = _module(helper_path)
            helper.__dict__.update(triton=triton, tl=tl)
            exec(
                compile(
                    ast.Module(body=nodes, type_ignores=[]), str(helper_path), "exec"
                ),
                helper.__dict__,
            )
            return helper
        return builtins.__import__(name, globals, locals, fromlist, level)

    sampler = _module(path)
    sampler.__dict__["__builtins__"] = {**vars(builtins), "__import__": source_import}
    exec(compile(source, str(path), "exec"), sampler.__dict__)
    return _sampler(sampler)


def grid():
    return [
        {"shape": [n, v], "temperature": temperature}
        for n, v in SHAPES
        for temperature in (0.0, 0.8)
    ]


def _case(binding, dtype=torch.float32):
    shape = tuple(binding["shape"])
    temperature = binding["temperature"]
    if shape not in SHAPES or temperature not in (0.0, 0.8):
        raise ValueError(f"outside frozen gumbel performance grid: {binding}")
    if dtype != torch.float32:
        raise ValueError("gumbel native performance coverage is FP32 only")
    return shape[0], shape[1], temperature


def key_shape(binding):
    n, v, temperature = _case(binding)
    key = f"n{n}_v{v}_t{'0' if temperature == 0 else '08'}"
    return key + ("_" + binding["feature"] if binding.get("feature") else "")


def _build_inputs(binding, dtype, device):
    """Build seven candidate arguments; never execute a reference implicitly."""
    n, v, temperature = _case(binding, dtype)
    feature = binding.get("feature")
    cpu_logits = ((torch.arange(v, device="cpu") * 37) % 101).float() / 10
    logits = cpu_logits.to(device).expand(n, v)
    requests = n if feature == "cache_source_col0" else 1
    mapping = (
        torch.arange(n, dtype=torch.int32, device=device)
        if requests == n
        else torch.zeros(n, dtype=torch.int32, device=device)
    )
    args = (
        logits,
        mapping,
        torch.full((requests,), temperature, dtype=torch.float32, device=device),
        torch.full((requests,), SEED, dtype=torch.int64, device=device),
        torch.arange(n, dtype=torch.int64, device=device),
        True,
        feature == "draft",
    )
    kwargs = {}
    if feature == "cache_source_col0":
        source = ((torch.arange(n * v) * 17) % 31 - 15).float().reshape(n, v)
        kwargs = {
            "logits_cache": torch.full((n, 2, v + 3), -77, dtype=dtype, device=device),
            "logits_cache_col": torch.tensor(0, dtype=torch.int32, device=device),
            "logits_cache_source": source.to(device),
        }
    elif feature == "bias":
        bias = ((torch.arange(n * v) * 7) % 13).float().reshape(n, v) / 10
        kwargs["bias"] = bias.to(device)
    elif feature not in (None, "draft"):
        raise ValueError(f"unknown gumbel feature: {feature}")
    return args, kwargs


def _reference_murmur3(seed, position, offsets, domain=0):
    """Vectorized unsigned integer oracle, independent of any Triton helper."""
    import numpy as np

    mask = np.uint64(0xFFFFFFFF)
    h = np.full(np.shape(offsets), domain, dtype=np.uint64)
    seed = int(seed) & ((1 << 64) - 1)
    for word in (seed & 0xFFFFFFFF, seed >> 32, int(position) & 0xFFFFFFFF, offsets):
        k = np.asarray(word, dtype=np.uint64)
        k = (k * np.uint64(0xCC9E2D51)) & mask
        k = ((k << np.uint64(15)) | (k >> np.uint64(17))) & mask
        h ^= (k * np.uint64(0x1B873593)) & mask
        h = ((h << np.uint64(13)) | (h >> np.uint64(19))) & mask
        h = (h * np.uint64(5) + np.uint64(0xE6546B64)) & mask
    h ^= np.uint64(16)
    h ^= h >> np.uint64(16)
    h = (h * np.uint64(0x85EBCA6B)) & mask
    h ^= h >> np.uint64(13)
    h = (h * np.uint64(0xC2B2AE35)) & mask
    return (h ^ (h >> np.uint64(16))).astype(np.uint32)


@lru_cache(maxsize=32)
def _expected_ids(n, v, temperature, feature):
    """Independent CPU winners for these fixed inputs. Untimed and cached."""
    import numpy as np

    indices = np.arange(v, dtype=np.int64)
    logits = ((indices * 37) % 101).astype(np.float32) / np.float32(10)
    if not temperature:
        return [int(np.argmax(logits))] * n
    winners = []
    for row in range(n):
        values = logits
        if feature == "bias":
            bias = (((row * v + indices) * 7) % 13).astype(np.float32) / np.float32(10)
            values = logits + bias
        position = row + (1 << 30) if feature == "draft" else row
        hashed = _reference_murmur3(SEED, position, indices)
        uniform = (hashed >> 16).astype(np.float32) * np.float32(2.0**-16)
        uniform += (
            (hashed & 0xFFFF).astype(np.float32) + np.float32(0.5)
        ) * np.float32(2.0**-32)
        with np.errstate(divide="ignore"):
            noise = -np.log(-np.log1p(-uniform.astype(np.float64)))
        scores = (values / np.float32(temperature) + noise).astype(np.float32)
        top = np.partition(scores, -2)[-2:]
        if np.max(top) - np.min(top) <= 2e-3:
            raise ValueError(f"independent oracle has ambiguous row {row}")
        winners.append(int(np.argmax(scores)))
    return winners


def expected_ids(binding):
    return list(_expected_ids(*_case(binding), binding.get("feature")))


def _metadata(tensor):
    return tensor.shape, tensor.stride(), tensor.dtype, tensor.device, tensor.data_ptr()


class InputState:
    """Check that a timed sampler leaves read-only tensors and default RNGs intact."""

    def __init__(self, tensors):
        self.tensors = [(t, _metadata(t), t.detach().cpu().clone()) for t in tensors]
        self.device = tensors[0].device
        self.api = getattr(torch, self.device.type)
        self.cpu_rng = torch.get_rng_state().clone()
        self.device_rng = self.api.get_rng_state(self.device).clone()

    def check(self):
        for tensor, metadata, contents in self.tensors:
            if _metadata(tensor) != metadata or not torch.equal(
                tensor.detach().cpu(), contents
            ):
                raise AssertionError("gumbel mutated a read-only input")
        if not torch.equal(self.cpu_rng, torch.get_rng_state()) or not torch.equal(
            self.device_rng, self.api.get_rng_state(self.device)
        ):
            raise AssertionError("gumbel advanced a default RNG state")


class Case:
    """Inputs plus independent expectations; one instance per measured side."""

    def __init__(self, binding, device):
        self.binding = binding
        self.args, self.kwargs = _build_inputs(binding, torch.float32, device)
        self.device = self.args[0].device
        self.expected = expected_ids(binding)
        readonly = list(self.args[:5]) + [
            value for name, value in self.kwargs.items() if name != "logits_cache"
        ]
        self.input_state = InputState(readonly)
        self.cache = self.kwargs.get("logits_cache")
        self.expected_cache = None
        if self.cache is not None:
            n, v, _ = _case(binding)
            self.expected_cache = torch.full((n, 2, v + 3), -77, dtype=torch.float32)
            # Independently construct the source, including untouched padding/col1.
            source = ((torch.arange(n * v) * 17) % 31 - 15).float().reshape(n, v)
            self.expected_cache[:, 0, :v] = source

    def check_state(self):
        self.input_state.check()
        if self.cache is None:
            return True
        cache = self.cache.cpu()
        if cache.shape != self.expected_cache.shape:
            raise AssertionError("gumbel cache shape differs")
        _, v, _ = _case(self.binding)
        if not torch.equal(
            cache[:, 1, :], self.expected_cache[:, 1, :]
        ) or not torch.equal(cache[:, 0, v:], self.expected_cache[:, 0, v:]):
            raise AssertionError("gumbel mutated a read-only cache region")
        return torch.equal(cache[:, 0, :v], self.expected_cache[:, 0, :v])

    def qualify(self, op, args, *, role, different_rng=False):
        outputs = []
        cache_matches = True
        for _ in range(2):
            if self.cache is not None:
                # No cache reads and no aliases: resetting is qualification-only.
                self.cache.fill_(-77)
            result = op(*args, **self.kwargs)
            self.input_state.api.synchronize(self.device)
            n, v, _ = _case(self.binding)
            if (
                not isinstance(result, torch.Tensor)
                or result.dtype != torch.int64
                or result.shape != (n,)
                or result.device != self.device
            ):
                raise AssertionError("gumbel output metadata differs")
            tokens = result.cpu().tolist()
            if any(token < 0 or token >= v for token in tokens):
                raise AssertionError("gumbel token is outside vocabulary range")
            outputs.append(tokens)
            cache_matches = self.check_state() and cache_matches
        if outputs[0] != outputs[1]:
            raise AssertionError("gumbel fixed-input replay changed")
        wrong = not different_rng and outputs[0] != self.expected
        return {
            "status": "accuracy_warning" if wrong or not cache_matches else "passed",
            "oracle": (
                "fixed-input replay; different RNG"
                if different_rng
                else "independent CPU Murmur3/argmax"
            ),
            "oracle_winners": None if different_rng else self.expected,
            f"{role}_winners": outputs[0],
            "replay": "passed: two identical calls",
            "inputs_and_default_rng_immutable": True,
            "full_cache_checked": self.cache is not None,
            "cache_matches": cache_matches,
        }


@lru_cache(maxsize=1)
def reference():
    try:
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
    cases = grid()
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


@lru_cache(maxsize=None)
def categorical_probe(op, device):
    """Check the sampling distribution outside timing once per callable/device."""
    n, temperature = 2048, 0.8
    args = (
        torch.tensor(
            [[0.0, temperature * math.log(3)]], dtype=torch.float32, device=device
        ).expand(n, 2),
        torch.zeros(n, dtype=torch.int32, device=device),
        torch.tensor([temperature], dtype=torch.float32, device=device),
        torch.tensor([SEED], dtype=torch.int64, device=device),
        torch.arange(n, dtype=torch.int64, device=device),
        True,
    )
    state = InputState(args[:5])
    output = op(*args)
    if (
        not isinstance(output, torch.Tensor)
        or output.dtype != torch.int64
        or output.shape != (n,)
        or output.device != args[0].device
    ):
        raise AssertionError("categorical probe metadata differs")
    tokens = output.cpu().tolist()
    state.check()
    fraction = tokens.count(1) / n
    # >7 binomial standard deviations at p=.75; fixed before device execution.
    if any(token not in (0, 1) for token in tokens):
        raise AssertionError("categorical probe token is outside vocabulary range")
    return {
        "status": "passed" if 0.68 <= fraction <= 0.82 else "accuracy_warning",
        "samples": n,
        "token1_fraction": fraction,
        "expected_probability": 0.75,
        "accepted_interval": [0.68, 0.82],
    }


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
    def __init__(self, binding, request):
        native, version, reason = reference()
        super().__init__(
            op_name="gumbel_sample",
            torch_op=native,
            gems_op=flaggems_vllm.gumbel_sample,
            dtypes=[torch.float32],
        )
        self.binding, self.request = binding, request
        self.native_reason = reason
        self.native_identity = {
            "version": version,
            "source": inspect.getsourcefile(native) if native is not None else None,
            "signature": str(inspect.signature(native)) if native is not None else None,
            "kind": (
                "source_tree"
                if native is not None and version is None
                else "installed_vllm"
            ),
        }

    def set_shapes(self, shape_file_path=None):
        self.shapes = [key_shape(self.binding)]
        self.shape_desc = (
            "case key (n=batch, v=vocabulary, t=temperature, optional feature)"
        )

    def init_user_config(self):
        if conftest.Config.mode.value != "kernel":
            raise ValueError("gumbel supports only the frozen no-Graph kernel mode")
        requested = conftest.Config.user_desired_dtypes
        if requested and requested != [torch.float32]:
            raise ValueError("gumbel performance coverage is FP32 only")
        super().init_user_config()

    def get_input_iter(self, dtype):
        yield ({"fixture": Case(self.binding, flaggems_vllm.device)},)

    def record_shapes(self, *, fixture):
        return key_shape(fixture.binding)

    def _measure(self, op, fixture, args, qualifications, *, role, **policy):
        qualifications["pre_timing"] = fixture.qualify(op, args, role=role, **policy)
        latency = triton.testing.do_bench(
            lambda: op(*args, **fixture.kwargs),
            warmup=25,
            rep=100,
            return_mode="median",
        )
        if not math.isfinite(latency) or latency <= 0:
            raise ValueError(f"invalid gumbel latency: {latency!r}")
        qualifications["timed_cache_matches"] = fixture.check_state()
        qualifications["post_timing"] = fixture.qualify(op, args, role=role, **policy)
        warning = not qualifications["timed_cache_matches"] or any(
            qualifications.get(stage, {}).get("status") == "accuracy_warning"
            for stage in ("pre_timing", "post_timing", "categorical_probe")
        )
        qualifications["status"] = "accuracy_warning" if warning else "passed"
        if warning:
            print(
                f"WARNING gumbel {role} accuracy: "
                + json.dumps(qualifications, sort_keys=True)
            )
        return latency

    def measure_latencies(self, metric, dtype, args, kwargs):
        fixture = kwargs["fixture"]
        self.stride = fixture.args[0].stride()
        self.baseline_kind = "unavailable"
        self.qualification = {}
        self.candidate_qualification = {}
        if "latency" in self.to_bench_metrics:
            metric.latency = self._measure(
                self.gems_op,
                fixture,
                fixture.args,
                self.candidate_qualification,
                role="candidate",
            )
        if "latency_base" not in self.to_bench_metrics:
            self.native_reason = "native timing disabled by --metrics"
            return
        native = self.torch_op
        if native is None:
            return

        try:
            # The candidate may have written the cache; start native from a fresh copy.
            fixture = Case(self.binding, flaggems_vllm.device)
            legacy = "is_drafting" not in inspect.signature(native).parameters
            different_rng = legacy and self.binding["temperature"] != 0
            if different_rng:
                self.qualification["categorical_probe"] = categorical_probe(
                    native, fixture.device
                )
            latency = self._measure(
                native,
                fixture,
                fixture.args[:6] if legacy else fixture.args,
                self.qualification,
                role="native",
                different_rng=different_rng,
            )
            warning = self.qualification["status"] == "accuracy_warning"
            self.baseline_kind = (
                "native_vllm_different_rng_operator_task"
                if different_rng
                else "native_vllm_accuracy_warning" if warning else "native_vllm"
            )
            metric.latency_base = latency
        except Exception as exc:
            # Preserve the measured candidate and the failing stage in both reports.
            self.native_reason = (
                f"native qualification/execution failed: {type(exc).__name__}: {exc}"
            )
            metric.error_msg = self.native_reason

    def record_result(self, result):
        # pytest selects individual cases; optest reads one group per operator/dtype.
        (metric,) = result.result
        binding = self.binding
        common = {
            "timing_protocol": TIMING_PROTOCOL,
            "native_identity": self.native_identity,
            "baseline_kind": self.baseline_kind,
            "native_baseline_skip_reason": self.native_reason,
        }
        if self.qualification:
            common["native_qualification"] = self.qualification
        if self.candidate_qualification:
            common["candidate_qualification"] = self.candidate_qualification
        standard = {
            **common,
            "shape_detail": metric.shape_detail,
            "latency": metric.latency,
            "latency_base": metric.latency_base,
            "speedup": metric.speedup,
        }
        row = {
            **common,
            "vendor": flaggems_vllm.vendor_name,
            "device": str(flaggems_vllm.device),
            "chip": _chip_name(),
            "shape": binding["shape"],
            "case_key": metric.shape_detail,
            "dtype": "float32",
            "stride": self.stride,
            "temperature": binding["temperature"],
            "version_group": binding.get("version_group", "0.24"),
            "graph": False,
            "scope": "operator allocation + launches + combine; events may include host gaps",
            "rng": "Murmur3 fixed explicit seed/pos; identical stream replay; no generator advance",
            "speedup": metric.speedup,
            "native_ratio": (
                None
                if self.baseline_kind == "native_vllm_different_rng_operator_task"
                else metric.speedup
            ),
        }
        for role, ms in (
            ("candidate", metric.latency),
            ("native", metric.latency_base),
        ):
            if ms is not None:
                row[role] = {
                    "median_us": ms * 1000,
                    "latency_ms": ms,
                    "timing_protocol": TIMING_PROTOCOL,
                }
        if metric.error_msg:
            standard["error_msg"] = row["native_error"] = metric.error_msg
        group_reason = self.native_reason
        if not group_reason and "speedup" not in self.to_bench_metrics:
            group_reason = "speedup disabled by --metrics"
        _record(row, standard, group_reason)
        conftest.emit_record_logger(result.to_json())
        if metric.error_msg:
            conftest.TEST_RESULTS.setdefault(self.op_name, {}).update(
                result="failed",
                reason=metric.error_msg,
                test_case=self.request.node.nodeid,
            )
            pytest.exit(metric.error_msg, returncode=1)

    def run(self):
        # Reuse the read-only query path; timing and native-only reporting stay local.
        if conftest.Config.query:
            return super().run()

        self.init_user_config()
        for dtype in self.to_bench_dtypes:
            for inputs in self.get_input_iter(dtype):
                args, kwargs = self.unpack_to_args_kwargs(inputs)
                metric = base.BenchmarkMetrics(
                    shape_detail=self.record_shapes(*args, **kwargs)
                )
                self.measure_latencies(metric, dtype, args, kwargs)
                if (
                    "speedup" in self.to_bench_metrics
                    and metric.latency_base is not None
                    and metric.latency is not None
                ):
                    metric.speedup = metric.latency_base / metric.latency
                self.record_result(
                    base.BenchmarkResult(
                        level=conftest.Config.bench_level.value,
                        op_name=self.op_name,
                        dtype=str(dtype),
                        mode=conftest.Config.mode.value,
                        result=[metric],
                    )
                )


@pytest.mark.parametrize("binding", versioned_grid(), ids=key_shape)
def test_gumbel_sample_benchmark(binding, request):
    GumbelSampleBenchmark(binding, request).run()
