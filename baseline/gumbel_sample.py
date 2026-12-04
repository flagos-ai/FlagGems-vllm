# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
"""NVIDIA gumbel_sample collector and inputs shared with the performance test."""

import ast
import builtins
import copy
import inspect
import json
import os
import sys
from functools import lru_cache
from importlib import import_module
from importlib.metadata import version
from pathlib import Path
from types import ModuleType, SimpleNamespace
from uuid import uuid4

import torch

OP_NAME = "gumbel_sample"
DTYPES = [torch.float32]
IS_INPLACE = False
MUTATED_INPUTS = ()
TIMING_PROTOCOL = "triton-do-bench-no-graph-25ms-warmup-100ms-median"
NATIVE_SOURCE = {
    "repository": "https://github.com/vllm-project/vllm",
    "commit": "0ef2a95cc861adfae9a92ba104bdfd40ede8cbaa",
    "callable": "vllm.v1.worker.gpu.sample.gumbel.gumbel_sample",
}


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
    return _sampler(module), version("vllm")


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


NATIVE_UNAVAILABLE_REASON = None

_NATIVE_OP = None
_NATIVE_DEVICE = None
_NATIVE_IDENTITY = {"status": "not_resolved"}
_QUALIFICATIONS = {}
_PARAMETERS = (
    "logits",
    "expanded_idx_mapping",
    "temperature",
    "seed",
    "pos",
    "apply_temperature",
    "is_drafting",
)


def native(device="cuda", vendor="nvidia"):
    """Resolve the vLLM sampler for the complete NVIDIA collection grid."""
    global _NATIVE_OP, _NATIVE_DEVICE, _NATIVE_IDENTITY, NATIVE_UNAVAILABLE_REASON
    _NATIVE_OP = None
    _NATIVE_DEVICE = None
    _NATIVE_IDENTITY = {"status": "not_resolved"}
    NATIVE_UNAVAILABLE_REASON = None
    _QUALIFICATIONS.clear()
    try:
        device = torch.device(device)
        if (
            vendor != "nvidia"
            or device.type != "cuda"
            or not torch.version.cuda
            or torch.version.hip
            or not torch.cuda.is_available()
        ):
            raise RuntimeError("gumbel_sample collection requires NVIDIA CUDA")
        if device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        device_name = torch.cuda.get_device_name(device)
        nvidia_names = ("nvidia", "tesla", "geforce", "quadro")
        if not any(name in device_name.lower() for name in nvidia_names):
            raise RuntimeError(f"expected an NVIDIA device, got {device_name!r}")

        op, version = load_reference()
        signature = inspect.signature(op)
        if tuple(signature.parameters)[: len(_PARAMETERS)] != _PARAMETERS:
            raise ValueError(f"incompatible gumbel_sample input signature: {signature}")
        signature.bind(None, None, None, None, None, True, False)
        for name, default in (
            ("use_fp64", False),
            ("logits_cache", None),
            ("logits_cache_col", None),
            ("logits_cache_source", None),
            ("logits_cache_row_mapping", None),
            ("bias", None),
        ):
            parameter = signature.parameters.get(name)
            if parameter is not None and parameter.default is not default:
                raise ValueError(f"incompatible gumbel_sample default: {name}")

        _NATIVE_IDENTITY = {
            "status": "resolved_unqualified",
            "version": version,
            "path": inspect.getsourcefile(op),
            "callable_module": op.__module__,
            "device": str(device),
            "device_name": device_name,
        }
        print(
            "[gumbel_sample] " + json.dumps(_NATIVE_IDENTITY, sort_keys=True),
            flush=True,
        )
        _NATIVE_OP = op
        _NATIVE_DEVICE = device
        return op
    except Exception as exc:
        NATIVE_UNAVAILABLE_REASON = f"{type(exc).__name__}: {exc}"
        _NATIVE_IDENTITY = {
            "status": "unavailable",
            "reason": NATIVE_UNAVAILABLE_REASON,
        }
        return None


def native_identity():
    return copy.deepcopy(_NATIVE_IDENTITY)


def build_inputs(binding, dtype, device, *, qualify=True):
    """Build the original arguments and qualify a collected case once per process."""
    args, kwargs = _build_inputs(binding, dtype, device)
    if qualify and _NATIVE_OP is not None:
        if args[0].device != _NATIVE_DEVICE:
            raise ValueError(
                "qualification device differs from the resolved NVIDIA device"
            )
        if key_shape(binding) not in _QUALIFICATIONS:
            qualify_native(binding, args, kwargs, _NATIVE_OP)
    return args, kwargs


def qualify_native(binding, args, kwargs, op):
    """Check the real NVIDIA call against the independent CPU winner."""
    if op is not _NATIVE_OP or _NATIVE_OP is None:
        raise ValueError("qualify_native requires the resolved NVIDIA callable")
    if args[0].device != _NATIVE_DEVICE:
        raise ValueError("qualification device differs from the resolved NVIDIA device")
    case = Case(binding, _NATIVE_DEVICE, inputs=(args, kwargs))
    key = key_shape(binding)
    receipt = {
        **case.qualify(op, args),
        "case_key": key,
        "dtype": str(args[0].dtype),
        "native_identity": native_identity(),
    }
    _QUALIFICATIONS[key] = receipt
    return copy.deepcopy(receipt)


def qualification(binding, dtype):
    """Return the proof recorded for this operator and case, when available."""
    if dtype not in DTYPES:
        return None
    return copy.deepcopy(_QUALIFICATIONS.get(key_shape(binding)))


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


def config(binding, dtype):
    """Static JSON identity; runtime paths and qualification live separately."""
    n, v, temperature = _case(binding, dtype)

    def tensor(shape, dt, stride, values):
        return {"shape": shape, "dtype": str(dt), "stride": stride, "values": values}

    result = {
        "schema_version": 3,
        "case_key": key_shape(binding),
        "inputs": {
            "logits": tensor(
                [n, v],
                dtype,
                [v if n == 1 else 0, 1],
                "CPU int64 arange(V)*37%101 -> FP32 / 10; to(device); expand(N,V)",
            ),
            "expanded_idx_mapping": tensor([n], torch.int32, [1], "all zero"),
            "temperature": tensor([1], torch.float32, [1], [temperature]),
            "seed": tensor([1], torch.int64, [1], [SEED]),
            "pos": tensor([n], torch.int64, [1], "arange(N)"),
            "apply_temperature": True,
            "is_drafting": False,
            "use_fp64": False,
            "logits_cache": None,
            "logits_cache_col": None,
            "logits_cache_source": None,
            "logits_cache_row_mapping": None,
            "bias": None,
        },
        "outputs": {"shape": [n], "dtype": "torch.int64", "stride": [1]},
        "mutation": [],
        "rng": "Murmur3 fixed explicit seed/pos; identical stream replay; no generator advance",
        "semantic_reference": copy.deepcopy(NATIVE_SOURCE),
        "timing_protocol": TIMING_PROTOCOL,
        "timing": {
            "timer": "triton.testing.do_bench",
            "warmup_ms": 25,
            "rep_ms": 100,
            "return_mode": "median",
            "graph": False,
            "unit": "ms",
            "scope": "operator allocation + launches + combine; events may include host gaps",
            "reset": "none; immutable input and stateless RNG replay",
        },
    }
    feature = binding.get("feature")
    if feature:
        result["feature"] = feature
        result["inputs"]["is_drafting"] = feature == "draft"
        if feature == "cache_source_col0":
            result["inputs"]["expanded_idx_mapping"]["values"] = "arange(N)"
            for name in ("temperature", "seed"):
                result["inputs"][name]["shape"] = [n]
                result["inputs"][name]["values"] = [
                    temperature if name == "temperature" else SEED
                ] * n
            result["inputs"]["logits_cache"] = tensor(
                [n, 2, v + 3], dtype, [2 * (v + 3), v + 3, 1], "sentinel -77"
            )
            result["inputs"]["logits_cache_col"] = tensor([], torch.int32, [], 0)
            result["inputs"]["logits_cache_source"] = tensor(
                [n, v], dtype, [v, 1], "(arange(N*V)*17%31)-15"
            )
            result["mutation"] = ["logits_cache[:,0,:V] <- logits_cache_source"]
            result["timing"]["reset"] = (
                "outside timing: sentinel -77; timed repeated writes are idempotent, "
                "cache never read and never aliases inputs"
            )
        elif feature == "bias":
            result["inputs"]["bias"] = tensor(
                [n, v], dtype, [v, 1], "(arange(N*V)*7%13)/10"
            )
    return result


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


def _check_collector_inputs(binding, args, kwargs):
    """Reject a collector call that differs from the recorded base workload."""
    if len(args) != 7 or kwargs or args[5:] != (True, False):
        raise ValueError("expected seven arguments for the NVIDIA collection grid")
    expected, _ = _build_inputs(binding, args[0].dtype, "cpu")
    for actual, cpu in zip(args[:5], expected):
        if (
            actual.device != args[0].device
            or actual.dtype != cpu.dtype
            or actual.stride() != cpu.stride()
            or not torch.equal(actual.cpu(), cpu)
        ):
            raise ValueError("NVIDIA inputs differ from the recorded workload")


class Case:
    """Inputs plus independent expectations; one instance per measured side."""

    def __init__(self, binding, device, *, inputs=None):
        self.binding = binding
        self.args, self.kwargs = (
            _build_inputs(binding, torch.float32, device) if inputs is None else inputs
        )
        self.device = self.args[0].device
        if inputs is not None:
            _check_collector_inputs(binding, self.args, self.kwargs)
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
        if self.cache is not None and not torch.equal(
            self.cache.cpu(), self.expected_cache
        ):
            raise AssertionError(
                "gumbel full cache differs from independent CPU expectation"
            )

    def qualify(self, op, args, *, different_rng=False, allow_accuracy_warning=False):
        outputs = []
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
            self.check_state()
        if outputs[0] != outputs[1]:
            raise AssertionError("gumbel fixed-input replay changed")
        wrong = not different_rng and outputs[0] != self.expected
        if wrong and not allow_accuracy_warning:
            raise AssertionError(
                f"gumbel differs from CPU oracle: {outputs[0]} != {self.expected}"
            )
        return {
            "status": "accuracy_warning" if wrong else "passed",
            "oracle": (
                "fixed-input replay; different RNG"
                if different_rng
                else "independent CPU Murmur3/argmax"
            ),
            "oracle_winners": None if different_rng else self.expected,
            "native_winners": outputs[0],
            "replay": "passed: two identical calls",
            "inputs_and_default_rng_immutable": True,
            "full_cache_checked": self.cache is not None,
        }
