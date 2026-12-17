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
"""Pinned apply_repetition_penalties_ workloads and vLLM-native resolution.

vLLM's native path is ``torch.ops._C.apply_repetition_penalties_`` from
``csrc/sampler.cu`` (the function bound as ``apply_repetition_penalties_``).
``native()`` resolves and returns that compiled CUDA op directly; importing
``vllm._custom_ops`` triggers its registration. If the op or its CUDA kernel is
unavailable, ``native()`` returns ``None`` with ``NATIVE_UNAVAILABLE_REASON``
set, and no local substitute is used.

This module also owns the workload definitions, input constructors, torch
reference, and native probing shared by the functional tests and benchmark.
"""

import importlib
from functools import lru_cache
from importlib import metadata
from typing import NamedTuple

import numpy as np
import torch

OP_NAME = "apply_repetition_penalties_"
DTYPES = [torch.float32, torch.float16, torch.bfloat16]
IS_INPLACE = True
# The op mutates logits in place; repeated calls keep changing marked logits,
# so the collector must restore logits between samples.
MUTATED_INPUTS = (0,)

NATIVE_MODULE = "vllm._custom_ops"
NATIVE_OP = "apply_repetition_penalties_"
NATIVE_QUALIFIED = "_C::apply_repetition_penalties_"
NATIVE_HOST_LAYER = "vllm._custom_ops.apply_repetition_penalties"
NATIVE_UNAVAILABLE_REASON = None
NATIVE_ARTIFACT = None

MASK_SEED_OFFSET = 1009


class Workload(NamedTuple):
    name: str
    scenario: str
    num_seqs: int
    vocab_size: int
    prompt_ratio: float = 0.005
    output_ratio: float = 0.005
    seed: int = 0

    @property
    def num_elements(self) -> int:
        return self.num_seqs * self.vocab_size


SMALL_WORKLOADS = (
    # latency-oriented: single request or small decode batch
    Workload("small_decode_1", "small", 1, 128_256, 0.005, 0.005, 0),
    Workload("small_decode_8", "small", 8, 151_936, 0.005, 0.005, 1),
    Workload("small_decode_1_32k", "small", 1, 32_000, 0.01, 0.01, 2),
    # many requests with a tiny vocabulary (vLLM kernel stress layout)
    Workload("small_stress_1025x17", "small", 1025, 17, 0.05, 0.05, 3),
)

MEDIUM_WORKLOADS = (
    # typical online serving concurrency
    Workload("medium_decode_32", "medium", 32, 151_936, 0.005, 0.005, 4),
    Workload("medium_decode_64", "medium", 64, 128_256, 0.01, 0.01, 5),
    Workload("medium_decode_128", "medium", 128, 128_256, 0.005, 0.005, 6),
    Workload("medium_wide_16", "medium", 16, 262_144, 0.005, 0.005, 7),
    # dense prompt/output masks exercise the logits load/store path
    Workload("medium_dense_32", "medium", 32, 128_256, 0.25, 0.25, 8),
)

LARGE_WORKLOADS = (
    # high concurrency or wide vocabulary
    Workload("large_decode_256", "large", 256, 129_280, 0.005, 0.005, 9),
    Workload("large_decode_512", "large", 512, 128_256, 0.005, 0.005, 10),
    Workload("large_decode_512_32k", "large", 512, 32_000, 0.01, 0.01, 11),
    Workload("large_dense_128", "large", 128, 151_936, 0.25, 0.25, 12),
    Workload("large_dense_512_32k", "large", 512, 32_000, 0.5, 0.5, 13),
)

WORKLOADS = SMALL_WORKLOADS + MEDIUM_WORKLOADS + LARGE_WORKLOADS
PERF_CASES = {workload.name: workload for workload in WORKLOADS}
_WORKLOAD_BY_NAME = PERF_CASES
_PROBE_WORKLOAD = Workload("probe", "probe", 1, 17, 0.25, 0.25, 0)


def _workload(binding) -> Workload:
    if isinstance(binding, Workload):
        workload = binding
    else:
        if not isinstance(binding, dict):
            raise ValueError(
                f"outside the pinned apply_repetition_penalties_ grid: {binding}"
            )
        name = binding.get("name", binding.get("case"))
        workload = PERF_CASES.get(name)
        if workload is None:
            raise ValueError(
                f"outside the pinned apply_repetition_penalties_ grid: {binding}"
            )
        fields = {key: value for key, value in binding.items() if key != "case"}
        if fields and fields != {"name": name}:
            try:
                matches = workload == Workload(**fields)
            except TypeError:
                matches = False
            if not matches:
                raise ValueError(
                    f"outside the pinned apply_repetition_penalties_ grid: {binding}"
                )
    if (
        workload.num_seqs < 0
        or workload.vocab_size <= 0
        or not 0.0 <= workload.prompt_ratio <= 1.0
        or not 0.0 <= workload.output_ratio <= 1.0
    ):
        raise ValueError(f"invalid apply_repetition_penalties_ workload: {workload}")
    return workload


def _device_type(device):
    try:
        return torch.device(device).type
    except (RuntimeError, TypeError, ValueError):
        return str(device).split(":", 1)[0]


@lru_cache(maxsize=1)
def native():
    """Resolve vLLM's compiled torch.ops._C.apply_repetition_penalties_."""
    global NATIVE_UNAVAILABLE_REASON, NATIVE_ARTIFACT
    try:
        importlib.import_module(NATIVE_MODULE)
    except Exception as exc:
        NATIVE_UNAVAILABLE_REASON = f"{NATIVE_MODULE}: {type(exc).__name__}: {exc}"
        return None
    op = getattr(getattr(torch.ops, "_C", None), NATIVE_OP, None)
    if not callable(op):
        NATIVE_UNAVAILABLE_REASON = (
            f"{NATIVE_MODULE}: torch.ops._C.{NATIVE_OP} is not callable"
        )
        return None
    try:
        has_cuda = torch._C._dispatch_has_kernel_for_dispatch_key(
            NATIVE_QUALIFIED, "CUDA"
        )
    except Exception as exc:
        NATIVE_UNAVAILABLE_REASON = (
            f"{NATIVE_QUALIFIED}: dispatch check failed: "
            f"{type(exc).__name__}: {exc}"
        )
        return None
    if not has_cuda:
        NATIVE_UNAVAILABLE_REASON = (
            f"{NATIVE_QUALIFIED} has no CUDA kernel in this vLLM build"
        )
        return None

    NATIVE_UNAVAILABLE_REASON = None
    NATIVE_ARTIFACT = {
        "resolved_api": f"torch.ops._C.{NATIVE_OP}",
        "host_layer": NATIVE_HOST_LAYER,
        "callable_module": getattr(op, "__module__", None),
    }
    try:
        NATIVE_ARTIFACT["vllm_version"] = metadata.version("vllm")
    except Exception as exc:
        NATIVE_ARTIFACT["version_error"] = f"{type(exc).__name__}: {exc}"
    return op


def usable_native(device=None):
    """Return the vLLM native callable when runnable on this CUDA device."""
    global NATIVE_UNAVAILABLE_REASON
    target = "cuda" if device is None else device
    if _device_type(target) != "cuda":
        if NATIVE_UNAVAILABLE_REASON is None:
            NATIVE_UNAVAILABLE_REASON = (
                f"{NATIVE_MODULE}: native requires CUDA device, got {target}"
            )
        return None
    op = native()
    if op is None:
        return None
    try:
        args = make_inputs(_PROBE_WORKLOAD, DTYPES[0], target)
        op(*args)
        torch.cuda.synchronize(target)
    except Exception as exc:
        NATIVE_UNAVAILABLE_REASON = (
            f"{NATIVE_MODULE}: native probe failed: {type(exc).__name__}: {exc}"
        )
        return None
    NATIVE_UNAVAILABLE_REASON = None
    return op


def shape_detail(workload):
    workload = _workload(workload)
    return {
        "baseline_key": (
            f"{workload.scenario}-{workload.name}"
            f"-n{workload.num_seqs}-v{workload.vocab_size}"
            f"-p{workload.prompt_ratio:g}-o{workload.output_ratio:g}"
            f"-s{workload.seed}"
        ),
        "scenario": workload.scenario,
        "workload": workload.name,
        "num_seqs": workload.num_seqs,
        "vocab_size": workload.vocab_size,
        "prompt_ratio": workload.prompt_ratio,
        "output_ratio": workload.output_ratio,
        "seed": workload.seed,
    }


def make_penalties(num_seqs, dtype=DTYPES[0], device="cuda", seed=0, penalty=None):
    """Build deterministic per-sequence repetition penalties."""
    if penalty is None:
        values = [
            1.0 + ((seed * 7 + index * 37) % 45) / 100.0 for index in range(num_seqs)
        ]
    else:
        values = [float(penalty)] * num_seqs
    return torch.tensor(values, dtype=dtype).to(device)


def make_logits(num_seqs, vocab_size, dtype=DTYPES[0], device="cuda", seed=0):
    """Build deterministic logits on CPU then move them to ``device``."""
    if dtype not in DTYPES:
        raise ValueError(f"apply_repetition_penalties_ supports {DTYPES}, got {dtype}")
    generator = torch.Generator(device="cpu").manual_seed(seed)
    logits = torch.randn(
        (num_seqs, vocab_size), generator=generator, dtype=torch.float32
    ).to(dtype)
    return logits.to(device)


def _mask_from_ratio(num_seqs, vocab_size, ratio, seed):
    if num_seqs == 0 or vocab_size == 0 or ratio <= 0.0:
        return torch.zeros((num_seqs, vocab_size), dtype=torch.bool)
    if ratio >= 1.0:
        return torch.ones((num_seqs, vocab_size), dtype=torch.bool)
    threshold = max(1, min(256, int(round(ratio * 256))))
    rng = np.random.default_rng(seed)
    data = rng.integers(0, 256, size=(num_seqs, vocab_size), dtype=np.uint8)
    return torch.from_numpy(data < threshold)


def make_masks(
    num_seqs,
    vocab_size,
    prompt_ratio=0.005,
    output_ratio=0.005,
    device="cuda",
    seed=0,
):
    """Build deterministic prompt/output bool masks on CPU then move to device."""
    prompt_mask = _mask_from_ratio(
        num_seqs, vocab_size, prompt_ratio, seed + MASK_SEED_OFFSET
    ).to(device)
    output_mask = _mask_from_ratio(
        num_seqs, vocab_size, output_ratio, seed + 2 * MASK_SEED_OFFSET
    ).to(device)
    return prompt_mask, output_mask


def make_case(
    *,
    device="cuda",
    num_seqs=0,
    vocab_size=0,
    dtype=DTYPES[0],
    seed=0,
    logits=None,
    prompt_mask=None,
    output_mask=None,
    repetition_penalties=None,
    prompt_ratio=0.005,
    output_ratio=0.005,
    penalty=None,
):
    """Build functional-test arguments for one repetition-penalty case."""
    if logits is not None:
        num_seqs, vocab_size = logits.shape
    if logits is None:
        logits = make_logits(num_seqs, vocab_size, dtype, device, seed)
    if prompt_mask is None or output_mask is None:
        default_prompt, default_output = make_masks(
            logits.shape[0],
            logits.shape[1],
            prompt_ratio,
            output_ratio,
            device,
            seed,
        )
        if prompt_mask is None:
            prompt_mask = default_prompt
        if output_mask is None:
            output_mask = default_output
    if repetition_penalties is None:
        repetition_penalties = make_penalties(
            logits.shape[0], logits.dtype, device, seed, penalty
        )
    return logits, prompt_mask, output_mask, repetition_penalties


def torch_reference(logits, prompt_mask, output_mask, repetition_penalties):
    """Exact direct-division torch reference for the native kernel."""
    repeated = prompt_mask | output_mask
    penalties = repetition_penalties.unsqueeze(1).expand_as(logits)
    ones = torch.ones_like(repetition_penalties).unsqueeze(1)
    safe_penalties = torch.where(repeated, penalties, ones)
    changed = torch.where(logits > 0, logits / safe_penalties, logits * safe_penalties)
    return torch.where(repeated, changed, logits)


def make_inputs(workload, dtype=DTYPES[0], device="cuda"):
    """Build pinned-workload operator arguments (4 positional args)."""
    workload = _workload(workload)
    if dtype not in DTYPES:
        raise ValueError(f"apply_repetition_penalties_ supports {DTYPES}, got {dtype}")
    logits = make_logits(
        workload.num_seqs,
        workload.vocab_size,
        dtype,
        device,
        workload.seed,
    )
    prompt_mask, output_mask = make_masks(
        workload.num_seqs,
        workload.vocab_size,
        workload.prompt_ratio,
        workload.output_ratio,
        device,
        workload.seed,
    )
    repetition_penalties = make_penalties(
        workload.num_seqs, dtype, device, workload.seed
    )
    return logits, prompt_mask, output_mask, repetition_penalties


def grid():
    """One binding per pinned serving workload."""
    return [workload._asdict() for workload in WORKLOADS]


def key_shape(binding):
    return shape_detail(_workload(binding))["baseline_key"]


def build_inputs(binding, dtype, device):
    """Side-effect-free constructor for the baseline collector."""
    return make_inputs(_workload(binding), dtype, device), {}


def config(binding, dtype):
    """Static JSON identity for the collected row."""
    workload = _workload(binding)
    return {
        "inputs": {
            "logits": {
                "shape": [workload.num_seqs, workload.vocab_size],
                "dtype": str(dtype),
                "stride": [workload.vocab_size, 1],
                "storage_offset": 0,
            },
            "prompt_mask": {
                "shape": [workload.num_seqs, workload.vocab_size],
                "dtype": "torch.bool",
                "stride": [workload.vocab_size, 1],
                "prompt_ratio": workload.prompt_ratio,
            },
            "output_mask": {
                "shape": [workload.num_seqs, workload.vocab_size],
                "dtype": "torch.bool",
                "stride": [workload.vocab_size, 1],
                "output_ratio": workload.output_ratio,
            },
            "repetition_penalties": {
                "shape": [workload.num_seqs],
                "dtype": str(dtype),
                "range": [1.0, 1.44],
                "seed": workload.seed,
            },
        },
        "outputs": {
            "logits": {
                "shape": [workload.num_seqs, workload.vocab_size],
                "dtype": str(dtype),
                "inplace": True,
                "aliases": "logits",
            }
        },
        "dims": {
            "num_seqs": workload.num_seqs,
            "vocab_size": workload.vocab_size,
            "num_elements": workload.num_elements,
            "prompt_ratio": workload.prompt_ratio,
            "output_ratio": workload.output_ratio,
        },
        "mutation": ["logits"],
        "host_work": "in-place native CUDA repetition-penalty kernel",
    }
