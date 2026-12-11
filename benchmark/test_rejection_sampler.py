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

"""Ordinary-chain candidate latency via Benchmark, with external per-call reset.

--warmup and --iter are millisecond budgets (not iteration counts). Each case
uses at least 5 warmups and 25 samples. kernel uses synchronized device events;
operator uses synchronized wall time. CUDA Graph/wrapper modes are rejected.
The installed vLLM ordinary-chain callable supplies the same-device baseline
when available. Both implementations use the same inputs, timer and reset.
Each timed case first passes independent point-mass output/state assertions.

The local baseline loader adapts older draft-logits interfaces without tensor
computation or copies. If vLLM package initialization fails, it can load the
unchanged installed sampler source and records that loading method.
"""

from __future__ import annotations

import ast
import builtins
import hashlib
import importlib
import importlib.metadata
import inspect
import json
import math
import os
import statistics
import sys
import time
import types
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import flaggems_vllm
from benchmark import base
from benchmark import conftest as benchmark_config
from benchmark import consts
from flaggems_vllm.runtime import torch_device_fn

SOURCE_COMMIT = "vllm-project/vllm@428c371b32c18a788def35abea1cb9f579278381"


_MODULE = "vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils"
_RELATIVE = "v1/worker/gpu/spec_decode/rejection_sampler_utils.py"
_GUMBEL = "v1/worker/gpu/sample/gumbel.py"
_COMMON = (
    "target_logits",
    "draft_sampled",
    "cu_num_logits",
    "pos",
    "idx_mapping",
    "expanded_idx_mapping",
    "expanded_local_pos",
    "temperature",
    "seed",
    "num_speculative_steps",
)


class NativeSourceChanged(RuntimeError):
    """The measured callable no longer has the recorded installed identity."""


class InvalidLatencyError(ValueError):
    """A completed measurement did not produce a finite positive duration."""


class DeviceExecutionError(RuntimeError):
    """The device context cannot safely be used for another measurement."""


def _device_failure(error):
    # Inspect chained errors as vendor compilers may wrap a device failure.
    seen = set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        if isinstance(error, DeviceExecutionError):
            return True
        message = str(error).lower()
        if any(
            marker in message
            for marker in (
                "illegal memory access",
                "illegal address",
                "device-side assert",
                "device side assert",
                "launch failure",
                "launch timeout",
                "context is destroyed",
                "context lost",
                "device lost",
                "memory access fault",
                "hardware exception",
                "synchronize failed",
            )
        ):
            return True
        error = error.__cause__ or error.__context__
    return False


def _native_failure_reason(error):
    """Return a recoverable baseline reason; unknown/fatal errors propagate."""
    if isinstance(error, NativeSourceChanged) or _device_failure(error):
        return None
    recoverable = isinstance(
        error, (ImportError, NotImplementedError, AssertionError, InvalidLatencyError)
    )
    if isinstance(error, TypeError):
        recoverable = any(
            text in str(error)
            for text in (
                "unexpected keyword argument",
                "required positional argument",
                "required keyword-only argument",
                "positional arguments but",
            )
        )
    recoverable |= type(error).__name__ in {"CompilationError", "OutOfResources"}
    recoverable |= any(
        text in str(error)
        for text in (
            "Failures have been detected while processing an MLIR pass pipeline",
            "PassManager::run failed",
            "not supported in this architecture",
            "no kernel image is available",
        )
    )
    if recoverable:
        return f"{type(error).__name__}: {error}"
    return None


def _placeholder_capability(source):
    """Recognize the audited guards, independently of the cache API/version.

    Unknown implementations remain unqualified; do not probe negative indices
    until both verification and target-only resampling guards are present.
    """
    functions = {
        node.name: node
        for node in ast.parse(source).body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    required = {
        "_rejection_kernel": (
            "is_valid_draft = draft_sampled >= 0",
            "draft_sampled = tl.maximum(0, draft_sampled)",
            "verifying &= is_valid_draft",
        ),
        "_resample_kernel": ("is_valid_rejected_draft = rejected_draft_token >= 0",),
    }
    for name, statements in required.items():
        function = functions.get(name)
        if function is None:
            return False
        nodes = {ast.dump(node) for node in ast.walk(function)}
        if not all(ast.dump(ast.parse(stmt).body[0]) in nodes for stmt in statements):
            return False
    # The invalid token must select target logits, not a draft residual law.
    return any(
        isinstance(node, ast.If)
        and ast.dump(node.test)
        == ast.dump(
            ast.parse("is_bonus or not is_valid_rejected_draft", mode="eval").body
        )
        and any(
            ast.dump(stmt)
            == ast.dump(ast.parse("residual_logits = target_logits").body[0])
            for stmt in node.body
        )
        for node in ast.walk(functions["_resample_kernel"])
    )


def _synchronize():
    try:
        torch_device_fn.synchronize()
    except Exception as error:
        raise DeviceExecutionError(f"device synchronization failed: {error}") from error


def _file_identity(path):
    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def _private_source(root, files):
    """Execute unchanged installed files with verified Triton import aliases."""
    utils_path = root / "triton_utils/__init__.py"
    tree = ast.parse(utils_path.read_bytes())
    imports = {
        (alias.name, alias.asname)
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for alias in node.names
    }
    required = {
        ("triton", None),
        ("triton.language", "tl"),
        ("triton.language.extra.libdevice", "tldevice"),
    }
    if not required <= imports:
        raise ImportError("Installed vLLM does not expose the expected Triton aliases")
    files["triton_utils/__init__.py"] = _file_identity(utils_path)
    triton = importlib.import_module("triton")
    tl = importlib.import_module("triton.language")
    tldevice = importlib.import_module("triton.language.extra.libdevice")
    # This queries the real active compiler backend before enabling GPU code.
    triton.runtime.driver.active.get_current_target()
    aliases = types.SimpleNamespace(
        triton=triton, tl=tl, tldevice=tldevice, HAS_TRITON=True
    )
    modules = {}
    allowed = {
        "vllm.v1.worker.gpu.sample.gumbel": _GUMBEL,
        "vllm.v1.worker.gpu.sample.watermark": "v1/worker/gpu/sample/watermark.py",
        "vllm.v1.watermarking.prfs.philox": "v1/watermarking/prfs/philox.py",
        "vllm.v1.watermarking.prfs.base": "v1/watermarking/prfs/base.py",
        "vllm.v1.worker.gpu.spec_decode.draft_logits": "v1/worker/gpu/spec_decode/draft_logits.py",
        "vllm.v1.worker.gpu.spec_decode.fly": "v1/worker/gpu/spec_decode/fly.py",
        _MODULE: _RELATIVE,
    }
    prefix = "_flaggems_installed_rejection_" + files[_RELATIVE]["sha256"][:16]

    def native_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "vllm.triton_utils" and set(fromlist) <= set(vars(aliases)):
            return aliases
        if name in allowed and not level:
            return load(name)
        if name.split(".")[0] in ("vllm", "flaggems_vllm", "flag_gems"):
            raise ImportError("Unsupported native dependency: " + name)
        return builtins.__import__(name, globals, locals, fromlist, level)

    created = []
    loading = set()

    def load(module_name):
        if module_name in modules:
            return modules[module_name]
        if module_name in loading:
            raise ImportError("Cyclic private native dependency: " + module_name)
        loading.add(module_name)
        relative = allowed[module_name]
        path = root / relative
        files[relative] = _file_identity(path)
        name = prefix + "_" + module_name.replace(".", "_")
        module = types.ModuleType(name)
        module.__file__ = str(path)
        module.__dict__["__builtins__"] = {
            **vars(builtins),
            "__import__": native_import,
        }
        sys.modules[name] = module
        created.append(name)
        # Compile the unchanged installed source with its own future flags.
        exec(
            compile(path.read_bytes(), str(path), "exec", dont_inherit=True),
            module.__dict__,
        )
        modules[module_name] = module
        loading.remove(module_name)
        return module

    try:
        return load(_MODULE)
    except Exception:
        for name in created:
            sys.modules.pop(name, None)
        raise


def native():
    """Return (callable, provenance), or (None, the precise availability reason)."""
    identity = {"kind": "installed_vllm", "status": "unavailable", "files": {}}
    skip_reason = os.environ.get("FLAGGEMS_REJECTION_NATIVE_SKIP_REASON")
    if skip_reason:
        identity.update(status="explicitly_disabled", reason=skip_reason)
        return None, identity
    try:
        distribution = importlib.metadata.distribution("vllm")
        root = Path(distribution.locate_file("vllm")).resolve()
        path = root / _RELATIVE
        identity.update(version=distribution.version, root=str(root))
        if not path.is_file():
            raise ImportError("Installed vLLM lacks " + _RELATIVE)
        identity["files"][_RELATIVE] = _file_identity(path)
        try:
            module = importlib.import_module(_MODULE)
            identity["loading"] = "package_import"
        except Exception as error:
            if _device_failure(error):
                raise
            identity["package_import_error"] = f"{type(error).__name__}: {error}"
            module = _private_source(root, identity["files"])
            identity["loading"] = "unchanged_installed_source_with_private_imports"
        function = module.rejection_sample
        actual_path = Path(inspect.getfile(function)).resolve()
        if actual_path != path:
            raise NativeSourceChanged("vLLM sampler redirected to " + str(actual_path))
        signature = inspect.signature(function)
        if not set(_COMMON) <= set(signature.parameters):
            raise TypeError("Installed rejection_sample has an incompatible signature")
        legacy = "draft_logits_cache" not in signature.parameters
        if legacy and "draft_logits" not in signature.parameters:
            raise TypeError("Installed sampler lacks draft_logits/cache input")
        supplied = set(_COMMON) | {"draft_logits" if legacy else "draft_logits_cache"}
        for parameter in signature.parameters.values():
            if parameter.kind == inspect.Parameter.POSITIONAL_ONLY:
                raise TypeError("Installed sampler requires positional-only arguments")
            if (
                parameter.name not in supplied
                and parameter.default is inspect.Parameter.empty
                and parameter.kind
                not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
            ):
                raise TypeError(
                    "Installed sampler requires unsupported argument: " + parameter.name
                )
        # Record the original sampling helper that the sampler actually calls.
        helper = getattr(module, "gumbel_block_argmax", None)
        helper = getattr(helper, "fn", helper)
        if (
            not callable(helper)
            or Path(inspect.getfile(helper)).resolve() != root / _GUMBEL
        ):
            raise NativeSourceChanged(
                "vLLM sampling helper was redirected outside its source"
            )
        identity["files"][_GUMBEL] = _file_identity(root / _GUMBEL)
        for node in ast.parse(path.read_bytes()).body:
            if not isinstance(node, ast.ImportFrom) or not node.module:
                continue
            if not node.module.startswith("vllm."):
                continue
            relative = node.module[len("vllm.") :].replace(".", "/") + ".py"
            dependency = root / relative
            if not dependency.is_file():
                dependency = root / relative[:-3] / "__init__.py"
                relative = relative[:-3] + "/__init__.py"
            identity["files"][relative] = _file_identity(dependency)
            if node.module == "vllm.triton_utils":
                continue
            for alias in node.names:
                imported = getattr(module, alias.asname or alias.name)
                imported = getattr(imported, "fn", imported)
                if (
                    callable(imported)
                    and Path(inspect.getfile(imported)).resolve()
                    != dependency.resolve()
                ):
                    raise NativeSourceChanged(
                        "vLLM dependency redirected: " + alias.name
                    )
        identity.update(
            status="resolved_unqualified",
            signature=str(signature),
            callable_module=function.__module__,
            callable_file=str(actual_path),
            adapter="cache.values_to_draft_logits" if legacy else "none",
            supports_placeholder=_placeholder_capability(path.read_text()),
            placeholder_evidence="audited_verification_and_resampling_guards",
        )

        def invoke(**kwargs):
            if legacy:
                kwargs = dict(kwargs)
                cache = kwargs.pop("draft_logits_cache")
                if (
                    cache is not None
                    and getattr(cache, "row_mapping", None) is not None
                ):
                    raise NotImplementedError(
                        "Installed sampler has no cache row_mapping"
                    )
                kwargs["draft_logits"] = None if cache is None else cache.values
            return function(**kwargs)

        return invoke, identity
    except Exception as error:
        if isinstance(error, NativeSourceChanged) or _device_failure(error):
            raise
        identity["reason"] = f"{type(error).__name__}: {error}"
        return None, identity


def _make_case(batch, steps, vocab, path, full_cache, greedy, device):
    """Literal point-mass laws give exact independent per-case qualification."""
    rows = steps + 1
    target = torch.full((batch, rows, vocab), float("-inf"), dtype=torch.float32)
    target[:, :, 1] = 0
    draft = torch.full((batch, steps, vocab), float("-inf"), dtype=torch.float32)
    if steps:
        draft[:, :, 1] = 0
    proposed = torch.ones((batch, steps), dtype=torch.int64)
    rejection = None
    if path == "first":
        rejection = 0
    elif path == "middle":
        rejection = steps // 2
    elif path == "last":
        rejection = steps - 1
    elif path == "placeholder":
        rejection = 0
    if rejection is not None:
        proposed[:, rejection] = -1 if path == "placeholder" else 0
        draft[:, rejection, :] = float("-inf")
        draft[:, rejection, 0] = 0
    packed = torch.zeros((batch, rows), dtype=torch.int64)
    packed[:, 1:] = proposed
    values = draft.to(device) if full_cache else None
    inputs = dict(
        target_logits=target.reshape(batch * rows, vocab).to(device),
        draft_logits_cache=(
            None if values is None else SimpleNamespace(values=values, row_mapping=None)
        ),
        draft_sampled=packed.flatten().to(device),
        cu_num_logits=(torch.arange(batch + 1, dtype=torch.int32) * rows).to(device),
        pos=(torch.arange(batch * rows, dtype=torch.int64) + 97).to(device),
        idx_mapping=torch.arange(batch, dtype=torch.int32, device=device),
        expanded_idx_mapping=torch.arange(
            batch, dtype=torch.int32, device=device
        ).repeat_interleave(rows),
        expanded_local_pos=torch.arange(rows, dtype=torch.int32, device=device).repeat(
            batch
        ),
        temperature=torch.full(
            (batch,), 0.0 if greedy else 1.0, dtype=torch.float32, device=device
        ),
        seed=(torch.arange(batch, dtype=torch.int64) + 20261119).to(device),
        num_speculative_steps=steps,
    )
    expected_count = rows if rejection is None else rejection + 1
    return inputs, expected_count


class RejectionSampleBenchmark(base.Benchmark):
    DEFAULT_DTYPES = (torch.float32,)
    DEFAULT_METRICS = ["latency_base", "latency", "speedup"]
    # Local synthetic contract matrix; no production workload/performance claim.
    DEFAULT_SHAPES = (
        (1, 0, 128, "bonus", False, False),
        (1, 1, 128, "all", True, False),
        (8, 3, 257, "all", True, False),
        (8, 3, 257, "first", True, False),
        (32, 5, 1025, "middle", True, False),
        (32, 5, 1025, "last", True, False),
        (128, 3, 257, "placeholder", True, False),
        (8, 3, 257, "first", False, False),
        (8, 3, 257, "all", False, True),
    )
    DEFAULT_SHAPE_DESC = "batch, steps, vocab, path, full_cache, greedy"

    def __init__(self):
        self._candidate = flaggems_vllm.rejection_sample
        self._native, self._native_identity = native()
        super().__init__(
            op_name="rejection_sample", torch_op=self._native, gems_op=self._candidate
        )

    def set_shapes(self, shape_file):
        # This initial matrix is frozen locally rather than taking unrelated
        # two-dimensional fallback shapes from the common shape YAML.
        if shape_file and Path(shape_file).resolve() not in (
            Path(self.DEFAULT_SHAPE_FILES).resolve(),
            Path(__file__).with_name("core_shapes.yaml").resolve(),
        ):
            raise ValueError("rejection_sample uses its explicit local contract matrix")
        self.shapes = self.DEFAULT_SHAPES

    def init_user_config(self):
        super().init_user_config()
        cfg = benchmark_config.Config
        if self.mode not in (consts.BenchMode.KERNEL, consts.BenchMode.OPERATOR):
            raise ValueError(
                "rejection_sample requires kernel or operator mode, no Graph"
            )
        if cfg.parallel:
            raise ValueError(
                "rejection_sample measurements must run serially on one device"
            )
        if (
            not math.isfinite(cfg.warm_up)
            or not math.isfinite(cfg.repetition)
            or cfg.warm_up < 0
            or cfg.repetition <= 0
        ):
            raise ValueError(
                "--warmup must be nonnegative and --iter positive (milliseconds)"
            )

    def run(self):
        cfg = benchmark_config.Config
        original_base_data = cfg.base_data
        self._offline_base_data_ignored = original_base_data is not None
        try:
            cfg.base_data = None
            if cfg.query:
                self.init_default_config()
                attribute = consts.OperationAttribute(
                    op_name=self.op_name,
                    recommended_core_shapes=self.shapes,
                    shape_desc=self.shape_desc,
                )
                print(attribute)
                benchmark_config.emit_record_logger(attribute.to_dict())
                return
            self.init_user_config()
            self._run_cases()
        finally:
            cfg.base_data = original_base_data

    def _record_result(self, dtype, metrics, misses):
        cfg = benchmark_config.Config
        result = consts.BenchmarkResult(
            level=cfg.bench_level.value,
            op_name=self.op_name,
            dtype=str(dtype),
            mode=cfg.mode.value,
            result=metrics,
        )
        record = asdict(result)
        # optest uses the entire shape_detail as the case key. Preserve rich
        # measurement evidence separately so timings never change that key.
        for row in record["result"]:
            detail = row["shape_detail"]
            if detail is not None:
                row["measurement_detail"] = detail
                row["shape_detail"] = {
                    "case_id": detail["case_id"],
                    "shape": detail["shape"],
                }
        compared = [metric for metric in metrics if metric.speedup is not None]
        record.update(
            baseline_kind="installed_vllm",
            offline_base_data_ignored=self._offline_base_data_ignored,
            candidate_case_count=sum(metric.latency is not None for metric in metrics),
            native_comparison_count=len(compared),
            base_comparison_count=sum(
                metric.shape_detail["shape"][3] != "placeholder" for metric in compared
            ),
            extended_comparison_count=sum(
                metric.shape_detail["shape"][3] == "placeholder" for metric in compared
            ),
        )
        skip_reasons = list(dict.fromkeys(miss["reason"] for miss in misses))
        if "speedup" not in self.to_bench_metrics:
            reason = "Comparison was not requested by --metrics (speedup omitted)"
            record["comparison_skip_reason"] = reason
            skip_reasons.append(reason)
        if skip_reasons:
            # This existing optest flag selects its nullable-comparison parser.
            # State the actual reason, including deliberately unrequested metrics.
            record["native_baseline_skip_reason"] = "; ".join(skip_reasons)
            record["native_baseline_misses"] = misses
        print(result)
        benchmark_config.update_result(self.op_name, record)
        benchmark_config.emit_record_logger(json.dumps(record))

    def _run_cases(self):
        for dtype in self.to_bench_dtypes:
            metrics, misses = [], []
            try:
                for inputs in self.get_input_iter(dtype):
                    metric = consts.BenchmarkMetrics()
                    metrics.append(metric)
                    try:
                        args, kwargs = self.unpack_to_args_kwargs(inputs)
                        metric.shape_detail = self.record_shapes(*args, **kwargs)
                        profile = benchmark_config.Config.model_profile
                        if profile and self.op_name in profile:
                            metric.shape_detail["model_time_share"] = profile[
                                self.op_name
                            ]
                        if "latency" in self.to_bench_metrics:
                            latency = self.get_latency(self.gems_op, *args, **kwargs)
                            self._validate_latency(latency)
                            metric.latency = latency
                        reason = self._case_baseline_reason
                        if "latency_base" in self.to_bench_metrics:
                            if self.torch_op is not None:
                                # A failed reference must never mutate candidate inputs.
                                native_inputs, expected = _make_case(
                                    *self.case, torch.device(self.device)
                                )
                                if expected != self.expected_count:
                                    raise RuntimeError(
                                        "Reference case construction changed"
                                    )
                                try:
                                    metric.latency_base = self.get_latency(
                                        self.torch_op, **native_inputs
                                    )
                                    self._validate_latency(metric.latency_base)
                                except Exception as error:
                                    reason = _native_failure_reason(error)
                                    if reason is None:
                                        raise
                                    metric.latency_base = None
                                    self.detail.update(
                                        baseline_status="unavailable",
                                        baseline_reason=reason,
                                    )
                            if metric.latency_base is None:
                                reason = (
                                    reason or "Installed vLLM baseline is unavailable"
                                )
                                metric.base_miss_reason = reason
                                misses.append(
                                    {
                                        "case_id": self.detail["case_id"],
                                        "shape": list(self.case),
                                        "reason": reason,
                                    }
                                )
                        else:
                            reason = "Native baseline measurement was not requested"
                            misses.append(
                                {
                                    "case_id": self.detail["case_id"],
                                    "shape": list(self.case),
                                    "reason": reason,
                                }
                            )
                        if (
                            "speedup" in self.to_bench_metrics
                            and metric.latency_base is not None
                            and metric.latency is not None
                        ):
                            speedup = metric.latency_base / metric.latency
                            self._validate_latency(speedup)
                            metric.speedup = speedup
                        # compared_speedup denotes an offline NV comparison to optest.
                        # This operator only reports same-device installed-vLLM speedup.
                    except Exception as error:
                        metric.error_msg = f"{type(error).__name__}: {error}"
                        raise
            finally:
                if metrics:
                    self._record_result(dtype, metrics, misses)

    @staticmethod
    def _validate_latency(latency):
        if not math.isfinite(latency) or latency <= 0:
            raise InvalidLatencyError(
                "timer returned a nonfinite or nonpositive duration"
            )

    def get_input_iter(self, dtype):
        for shape in self.shapes:
            self.case = shape
            self.torch_op = self._native
            self._case_baseline_reason = self._native_identity.get("reason")
            if (
                self._native
                and shape[3] == "placeholder"
                and not self._native_identity.get("supports_placeholder", False)
            ):
                self.torch_op = None
                self._case_baseline_reason = (
                    "Installed vLLM negative-token verification/resampling guards "
                    "were not recognized; placeholder baseline was not executed"
                )
            inputs, self.expected_count = _make_case(*shape, torch.device(self.device))
            # Base.unpack_to_args_kwargs iterates a tuple. A bare dict would
            # iterate its keys and silently produce no arguments.
            yield (inputs,)

    def record_shapes(self, *args, **kwargs):
        cfg = benchmark_config.Config
        module_path = Path(inspect.getfile(self._candidate))
        common = importlib.import_module("flaggems_vllm.ops.rejection_sampler")
        source_paths = {module_path, Path(common.__file__)}
        candidate_sources = {
            str(path): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(source_paths)
        }
        previous_sources = getattr(self, "_candidate_sources", candidate_sources)
        if candidate_sources != previous_sources:
            raise NativeSourceChanged("candidate source changed between cases")
        self._candidate_sources = candidate_sources
        self.detail = dict(
            case_id="rejection_sample/" + "/".join(map(str, self.case)),
            shape=list(self.case),
            target_stride=list(kwargs["target_logits"].stride()),
            source=SOURCE_COMMIT,
            candidate_file=str(module_path),
            candidate_sources=candidate_sources,
            candidate_sha256=hashlib.sha256(module_path.read_bytes()).hexdigest(),
            baseline_kind="installed_vllm" if self.torch_op else "missing",
            baseline_status="unqualified" if self.torch_op else "N/A",
            baseline_reason=self._case_baseline_reason,
            native_identity=self._native_identity,
            graph=False,
            reset="all input tensors, seed, pos and cache before every call",
            output="private allocation per call; only returned valid prefix is defined",
            timer=(
                "device-events"
                if self.mode == consts.BenchMode.KERNEL
                else "synchronized-wall"
            ),
            warmup_budget_ms=cfg.warm_up,
            timing_budget_ms=cfg.repetition,
            minimum_warmups=5,
            minimum_samples=25,
        )
        return self.detail

    def _check_source_identity(self, is_native):
        if is_native:
            sources = {
                entry["path"]: entry["sha256"]
                for entry in self._native_identity["files"].values()
            }
        else:
            sources = self.detail["candidate_sources"]
        for path, expected in sources.items():
            try:
                actual = hashlib.sha256(Path(path).read_bytes()).hexdigest()
            except OSError as error:
                raise NativeSourceChanged(
                    "measured source became unreadable: " + path
                ) from error
            if actual != expected:
                raise NativeSourceChanged("measured source changed: " + path)

    def get_latency(self, op, *args, **kwargs):
        cfg = benchmark_config.Config
        is_native = op is self._native
        self._check_source_identity(is_native)
        tensors = [value for value in kwargs.values() if torch.is_tensor(value)]
        cache = kwargs["draft_logits_cache"]
        if cache is not None:
            tensors.append(cache.values)
            if cache.row_mapping is not None:
                tensors.append(cache.row_mapping)
        snapshots = [value.clone() for value in tensors]
        cpu_rng = torch.random.get_rng_state().clone()
        device_rng = torch_device_fn.get_rng_state().clone()

        def reset():
            for tensor, snapshot in zip(tensors, snapshots):
                tensor.copy_(snapshot)
            _synchronize()

        def assert_state():
            for tensor, snapshot in zip(tensors, snapshots):
                assert torch.equal(tensor, snapshot), "measured callable mutated input"
            assert torch.equal(
                torch.random.get_rng_state(), cpu_rng
            ), "CPU random state changed"
            assert torch.equal(
                torch_device_fn.get_rng_state(), device_rng
            ), "device random state changed"

        def qualify():
            reset()
            sampled, counts = op(*args, **kwargs)
            _synchronize()
            assert (
                sampled.dtype == torch.int64 and counts.dtype == torch.int32
            ), "output dtype mismatch"
            assert tuple(sampled.shape) == (
                self.case[0],
                self.case[1] + 1,
            ), "sampled shape mismatch"
            assert tuple(counts.shape) == (self.case[0],), "count shape mismatch"
            assert (
                sampled.device == kwargs["target_logits"].device
            ), "sampled device mismatch"
            assert (
                counts.device == kwargs["target_logits"].device
            ), "count device mismatch"
            assert bool(
                torch.all(counts == self.expected_count)
            ), "accepted count mismatch"
            assert bool(
                torch.all(sampled[:, : self.expected_count] == 1)
            ), "sampled valid prefix mismatch"
            assert_state()

        try:
            qualify()
            warmups, warmed_ms = 0, 0.0
            while warmups < 5 or warmed_ms < cfg.warm_up:
                reset()
                begin = time.perf_counter()
                op(*args, **kwargs)
                _synchronize()
                warmed_ms += (time.perf_counter() - begin) * 1000
                warmups += 1
            samples = []
            elapsed_ms = 0.0
            if self.mode == consts.BenchMode.KERNEL:
                begin_event = torch_device_fn.Event(enable_timing=True)
                end_event = torch_device_fn.Event(enable_timing=True)
            while len(samples) < 25 or elapsed_ms < cfg.repetition:
                reset()
                if self.mode == consts.BenchMode.KERNEL:
                    begin_event.record()
                    op(*args, **kwargs)
                    end_event.record()
                    try:
                        end_event.synchronize()
                    except Exception as error:
                        raise DeviceExecutionError(
                            f"event synchronization failed: {error}"
                        ) from error
                    latency = float(begin_event.elapsed_time(end_event))
                else:
                    begin = time.perf_counter()
                    op(*args, **kwargs)
                    _synchronize()
                    latency = (time.perf_counter() - begin) * 1000
                self._validate_latency(latency)
                samples.append(latency)
                elapsed_ms += latency
            assert_state()
            qualify()
            ordered = sorted(samples)
            timing = dict(
                qualification="PASS",
                actual_warmups=warmups,
                actual_samples=len(samples),
                samples_ms=samples,
                p10_ms=ordered[int(0.1 * (len(ordered) - 1))],
                p90_ms=ordered[int(0.9 * (len(ordered) - 1))],
                median_ms=statistics.median(samples),
            )
            self._check_source_identity(is_native)
            if is_native:
                self.detail["native_timing"] = timing
                self.detail["baseline_status"] = "PASS"
            else:
                self.detail.update(timing)
            return statistics.median(samples)
        except Exception as error:
            self._check_source_identity(is_native)
            if _native_failure_reason(error) is not None:
                # Recovery is outside all timed regions. Unknown/device errors
                # propagate without further work on a possibly damaged context.
                reset()
                torch.random.set_rng_state(cpu_rng)
                torch_device_fn.set_rng_state(device_rng)
            raise


@pytest.mark.rejection_sample
def test_rejection_sample_benchmark():
    RejectionSampleBenchmark().run()
