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
"""Pinned from_logits workloads, shared inputs, and vLLM-native resolution.

vLLM's native path is ``SamplingMaskTensors.from_logits`` in
``vllm.v1.worker.gpu.sample.output``: it allocates ``token_ids``, ``packed_mask``
and ``counts`` on the logits device and launches the Triton sampling-support
kernel. ``native()`` resolves that classmethod directly, so the collected
baseline includes output allocation and the native kernel launch cost.

This module also owns the workload definitions, input constructors, torch
reference, and native probing shared by the functional tests and benchmark:
``WORKLOADS``/``PERF_CASES`` and ``build_inputs``/``make_inputs`` for the
pinned workloads, ``shape_detail`` for the collector/key layout,
``make_logits``/``allocate_outputs`` helpers, and ``torch_reference`` /
``active_rows`` / ``usable_native`` for correctness checks.
"""

import importlib
from functools import lru_cache
from importlib import metadata
from typing import NamedTuple

import numpy as np
import torch

OP_NAME = "from_logits"
DTYPES = [torch.float32]
IS_INPLACE = False
MAX_COMPACT_SUPPORT = 2048

NATIVE_MODULE = "vllm.v1.worker.gpu.sample.output"
NATIVE_CLASS = "SamplingMaskTensors"
NATIVE_METHOD = "from_logits"
NATIVE_HOST_LAYER = f"{NATIVE_CLASS}.{NATIVE_METHOD}"
NATIVE_UNAVAILABLE_REASON = None
NATIVE_ARTIFACT = None


class Workload(NamedTuple):
    name: str
    scenario: str
    num_reqs: int
    rows_per_request: int
    active_slots: int
    max_num_kept: int
    vocab_size: int
    active_reqs: int = 0
    finite_ratio: float = 0.5
    seed: int = 0

    @property
    def num_logits(self) -> int:
        return self.num_reqs * self.active_slots

    @property
    def sampled_reqs(self) -> int:
        return self.active_reqs or self.num_reqs

    @property
    def num_rows(self) -> int:
        return self.num_reqs * self.rows_per_request


SMALL_WORKLOADS = (
    # latency-oriented: single request or a small batch
    Workload("small_json_decode", "small", 1, 1, 1, 512, 151_936, 1, 0.01, 0),
    Workload("small_spec4_decode", "small", 1, 4, 4, 512, 128_256, 1, 0.5, 1),
    Workload("small_json_batch8", "small", 8, 1, 1, 512, 128_256, 8, 0.01, 2),
    Workload("small_decode_128k", "small", 1, 1, 1, 512, 128_256, 1, 0.5, 13),
)

MEDIUM_WORKLOADS = (
    # typical online serving concurrency
    Workload("medium_json_32", "medium", 32, 1, 1, 512, 151_936, 32, 0.01, 3),
    Workload("medium_mixed_64", "medium", 64, 1, 1, 512, 128_256, 16, 0.5, 4),
    Workload("medium_spec4_32", "medium", 32, 4, 4, 512, 128_256, 32, 0.5, 5),
    Workload("medium_spec4_trimmed_32", "medium", 32, 4, 1, 512, 128_256, 32, 0.5, 6),
    Workload("medium_json_128", "medium", 128, 1, 1, 512, 128_256, 128, 0.01, 7),
    Workload("medium_decode_32_128k", "medium", 32, 1, 1, 512, 128_256, 32, 0.5, 14),
    Workload("medium_decode_128_wide", "medium", 128, 1, 1, 512, 151_936, 128, 0.5, 15),
)

LARGE_WORKLOADS = (
    # high concurrency, mixed active requests, or wide vocabulary
    Workload("large_mixed_512", "large", 512, 1, 1, 512, 151_936, 64, 0.5, 8),
    Workload("large_json_512_32k", "large", 512, 1, 1, 512, 32_000, 512, 0.01, 9),
    Workload("large_json_256_dsv3", "large", 256, 1, 1, 512, 129_280, 256, 0.5, 10),
    Workload("large_spec4_128", "large", 128, 4, 4, 512, 128_256, 128, 0.01, 11),
    Workload("large_spec8_wide_32", "large", 32, 8, 8, 512, 262_144, 32, 0.5, 12),
    Workload("large_decode_512_128k", "large", 512, 1, 1, 512, 128_256, 512, 0.5, 16),
)

WORKLOADS = SMALL_WORKLOADS + MEDIUM_WORKLOADS + LARGE_WORKLOADS
PERF_CASES = {workload.name: workload for workload in WORKLOADS}
_WORKLOAD_BY_NAME = PERF_CASES


def _workload(binding) -> Workload:
    if isinstance(binding, Workload):
        return binding
    if not isinstance(binding, dict):
        raise ValueError(f"outside the pinned from_logits grid: {binding}")
    name = binding.get("name", binding.get("case"))
    workload = PERF_CASES.get(name)
    if workload is None:
        raise ValueError(f"outside the pinned from_logits grid: {binding}")
    fields = {key: value for key, value in binding.items() if key != "case"}
    if fields and fields != {"name": name}:
        try:
            matches = workload == Workload(**fields)
        except TypeError:
            matches = False
        if not matches:
            raise ValueError(f"outside the pinned from_logits grid: {binding}")
    return workload


@lru_cache(maxsize=1)
def native():
    """Resolve vLLM's SamplingMaskTensors.from_logits classmethod."""
    global NATIVE_UNAVAILABLE_REASON, NATIVE_ARTIFACT
    try:
        module = importlib.import_module(NATIVE_MODULE)
    except Exception as exc:
        NATIVE_UNAVAILABLE_REASON = f"{NATIVE_MODULE}: {type(exc).__name__}: {exc}"
        return None
    cls = getattr(module, NATIVE_CLASS, None)
    op = getattr(cls, NATIVE_METHOD, None) if callable(cls) else None
    if not callable(op):
        NATIVE_UNAVAILABLE_REASON = (
            f"{NATIVE_MODULE}: {NATIVE_CLASS}.{NATIVE_METHOD} is not callable"
        )
        return None

    NATIVE_UNAVAILABLE_REASON = None
    NATIVE_ARTIFACT = {
        "resolved_api": f"{NATIVE_MODULE}.{NATIVE_CLASS}.{NATIVE_METHOD}",
        "host_layer": f"{NATIVE_MODULE}.{NATIVE_HOST_LAYER}",
        "callable_module": getattr(op, "__module__", None),
    }
    try:
        NATIVE_ARTIFACT["vllm_version"] = metadata.version("vllm")
    except Exception as exc:
        NATIVE_ARTIFACT["version_error"] = f"{type(exc).__name__}: {exc}"
    return op


def _device_type(device):
    try:
        return torch.device(device).type
    except (RuntimeError, TypeError, ValueError):
        return str(device).split(":", 1)[0]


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
        logits = torch.zeros((1, 16), dtype=torch.float32, device=target)
        op(
            logits,
            torch.tensor([0, 1], dtype=torch.int32, device=target),
            torch.tensor([1], dtype=torch.int32, device=target),
            4,
            1,
        )
        torch.cuda.synchronize()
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
            f"-r{workload.num_reqs}-s{workload.rows_per_request}"
            f"-a{workload.active_slots}-k{workload.max_num_kept}"
            f"-v{workload.vocab_size}-g{workload.sampled_reqs}"
            f"-p{workload.finite_ratio:g}"
        ),
        "scenario": workload.scenario,
        "workload": workload.name,
        "num_reqs": workload.num_reqs,
        "rows_per_request": workload.rows_per_request,
        "active_slots": workload.active_slots,
        "active_reqs": workload.sampled_reqs,
        "max_num_kept": workload.max_num_kept,
        "vocab_size": workload.vocab_size,
        "finite_ratio": workload.finite_ratio,
    }


def make_logits(vocab_size, finite_counts, dtype=torch.float32, seed=0, device="cuda"):
    """Build logits whose finite support sizes match ``finite_counts``."""
    logits = torch.full(
        (len(finite_counts), vocab_size), float("-inf"), dtype=dtype, device=device
    )
    if vocab_size == 0:
        return logits
    generator = torch.Generator().manual_seed(seed)
    for row, count in enumerate(finite_counts):
        count = min(count, vocab_size)
        if count == vocab_size:
            kept = torch.arange(vocab_size)
        else:
            kept = torch.randperm(vocab_size, generator=generator)[:count].sort().values
        values = torch.randn(count, generator=generator, dtype=torch.float32).to(dtype)
        logits[row, kept.to(device)] = values.to(device)
    return logits


def allocate_outputs(
    logits, num_sampled_tokens, max_num_kept, rows_per_request, sentinel=False
):
    """Allocate the three from_logits output tensors and return clamped width."""
    num_reqs = num_sampled_tokens.shape[0]
    vocab_size = logits.shape[1]
    clamped = min(max_num_kept, vocab_size, MAX_COMPACT_SUPPORT)
    num_rows = num_reqs * rows_per_request
    mask_bytes = (vocab_size + 7) // 8
    device = logits.device
    if sentinel:
        token_ids = torch.full(
            (num_rows, clamped), -99, dtype=torch.int32, device=device
        )
        packed_mask = torch.full(
            (num_rows, mask_bytes), 255, dtype=torch.uint8, device=device
        )
        counts = torch.full((num_rows,), -99, dtype=torch.int32, device=device)
    else:
        token_ids = torch.empty((num_rows, clamped), dtype=torch.int32, device=device)
        packed_mask = torch.empty(
            (num_rows, mask_bytes), dtype=torch.uint8, device=device
        )
        counts = torch.empty(num_rows, dtype=torch.int32, device=device)
    return token_ids, packed_mask, counts, clamped


def active_rows(num_sampled_tokens, rows_per_request):
    sampled = num_sampled_tokens.tolist()
    num_rows = num_sampled_tokens.shape[0] * rows_per_request
    active = torch.zeros(num_rows, dtype=torch.bool, device=num_sampled_tokens.device)
    for row in range(num_rows):
        req_idx, slot = divmod(row, rows_per_request)
        if slot < sampled[req_idx]:
            active[row] = True
    return active


def torch_reference(
    logits, cu_num_logits, num_sampled_tokens, max_num_kept, rows_per_request
):
    """Torch reference outputs (sentinel-filled) for functional tests."""
    token_ids, packed_mask, counts, clamped = allocate_outputs(
        logits, num_sampled_tokens, max_num_kept, rows_per_request, sentinel=True
    )
    logits_cpu = logits.detach().cpu()
    cu = cu_num_logits.tolist()
    sampled = num_sampled_tokens.tolist()
    vocab_size = logits.shape[1]
    mask_bytes = (vocab_size + 7) // 8
    device = logits.device
    for output_row in range(token_ids.shape[0]):
        req_idx, slot_idx = divmod(output_row, rows_per_request)
        if slot_idx >= sampled[req_idx]:
            counts[output_row] = 0
            continue
        source_row = cu[req_idx] + slot_idx
        support = torch.isfinite(logits_cpu[source_row])
        kept = torch.nonzero(support, as_tuple=False).flatten().to(torch.int32)
        counts[output_row] = kept.numel()
        num_compact = min(kept.numel(), clamped)
        if num_compact:
            token_ids[output_row, :num_compact] = kept[:num_compact].to(device)
        padded = np.zeros(mask_bytes * 8, dtype=np.uint8)
        padded[:vocab_size] = support.numpy().astype(np.uint8)
        if mask_bytes:
            packed_mask[output_row] = torch.from_numpy(
                np.packbits(padded, bitorder="little")
            ).to(device)
    return token_ids, packed_mask, counts, clamped


def make_inputs(workload, dtype=DTYPES[0], device="cuda"):
    """Build pinned-workload operator arguments (5 positional args)."""
    workload = _workload(workload)
    if dtype not in DTYPES:
        raise ValueError("from_logits workloads are FP32 only")

    total_logits = workload.num_logits
    step = max(1, int(round(1.0 / workload.finite_ratio)))
    finite_cols = (workload.vocab_size + step - 1) // step
    generator = torch.Generator(device="cpu")
    generator.manual_seed(workload.seed)
    logits = torch.full(
        (total_logits, workload.vocab_size),
        float("-inf"),
        dtype=dtype,
        device=device,
    )
    if finite_cols:
        logits[:, ::step] = torch.randn(
            (total_logits, finite_cols),
            generator=generator,
            dtype=dtype,
            device="cpu",
        ).to(device)
    if workload.active_slots > 0:
        cu_num_logits = torch.arange(
            0,
            total_logits + 1,
            workload.active_slots,
            dtype=torch.int32,
            device=device,
        )
    else:
        cu_num_logits = torch.zeros(
            workload.num_reqs + 1, dtype=torch.int32, device=device
        )
    num_sampled_tokens = torch.zeros(
        workload.num_reqs, dtype=torch.int32, device=device
    )
    active_reqs = workload.sampled_reqs
    if workload.active_slots > 0 and active_reqs > 0:
        active_indices = [
            (index * workload.num_reqs) // active_reqs for index in range(active_reqs)
        ]
        num_sampled_tokens[
            torch.tensor(active_indices, dtype=torch.int32, device=device)
        ] = workload.active_slots
    return (
        logits,
        cu_num_logits,
        num_sampled_tokens,
        workload.max_num_kept,
        workload.rows_per_request,
    )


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
    clamped = min(workload.max_num_kept, workload.vocab_size, MAX_COMPACT_SUPPORT)
    words = (workload.vocab_size + 7) // 8
    return {
        "inputs": {
            "logits": {
                "shape": [workload.num_logits, workload.vocab_size],
                "dtype": str(dtype),
                "stride": [workload.vocab_size, 1],
                "storage_offset": 0,
                "finite_ratio": workload.finite_ratio,
            },
            "cu_num_logits": {
                "shape": [workload.num_reqs + 1],
                "dtype": "torch.int32",
            },
            "num_sampled_tokens": {
                "shape": [workload.num_reqs],
                "dtype": "torch.int32",
                "active_reqs": workload.sampled_reqs,
                "active_slots": workload.active_slots,
            },
            "max_num_kept": {"scalar": workload.max_num_kept},
            "rows_per_request": {"scalar": workload.rows_per_request},
        },
        "outputs": {
            "token_ids": {
                "shape": [workload.num_rows, clamped],
                "dtype": "torch.int32",
            },
            "packed_mask": {
                "shape": [workload.num_rows, words],
                "dtype": "torch.uint8",
            },
            "counts": {"shape": [workload.num_rows], "dtype": "torch.int32"},
            "vocab_size": {"scalar": workload.vocab_size},
            "rows_per_request": {"scalar": workload.rows_per_request},
        },
        "dims": {
            "num_reqs": workload.num_reqs,
            "rows_per_request": workload.rows_per_request,
            "active_slots": workload.active_slots,
            "active_reqs": workload.sampled_reqs,
            "max_num_kept": workload.max_num_kept,
            "vocab_size": workload.vocab_size,
            "num_logits": workload.num_logits,
            "num_rows": workload.num_rows,
            "finite_ratio": workload.finite_ratio,
        },
        "mutation": [],
        "host_work": "output allocation + native sampling-support kernel",
    }
