# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
"""NVIDIA collector entry for the frozen gumbel_sample workload."""

import copy
import inspect
import json
import sys
from pathlib import Path

import torch

# optest and its Nsight Compute subprocess import providers by filename.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmark.gumbel_reference import load_reference  # noqa: E402
from benchmark.gumbel_workload import DTYPES, IS_INPLACE, MUTATED_INPUTS, OP_NAME, Case
from benchmark.gumbel_workload import build_inputs as _build_inputs  # noqa: E402
from benchmark.gumbel_workload import config, grid, key_shape

__all__ = [
    "DTYPES",
    "IS_INPLACE",
    "MUTATED_INPUTS",
    "OP_NAME",
    "build_inputs",
    "config",
    "grid",
    "key_shape",
    "native",
    "native_identity",
    "qualification",
    "qualify_native",
]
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
