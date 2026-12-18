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

"""Pinned apply_grammar_bitmask workloads, shared inputs, and vLLM-native resolution.

vLLM's native path is ``StructuredOutputsWorker.apply_grammar_bitmask`` in
``vllm.v1.worker.gpu.structured_outputs``: it resolves the per-request
bitmask-row -> (request, position) mapping, stages the mapping and the packed
bitmask asynchronously, and launches ``_apply_grammar_bitmask_kernel``.
``native()`` resolves and invokes that worker method directly. If the method is
unavailable or the installed vLLM's worker does not use the vLLM master API
(``StructuredOutputsWorker(vocab_size, mask_stride)``), ``native()`` returns
``None`` with ``NATIVE_UNAVAILABLE_REASON`` set; no local copy of the host path
or direct kernel fallback is used.

This module also owns the workload definitions and input constructors shared
by the functional tests and benchmark:
``PERF_CASES``/``WORKLOADS``/``build_inputs`` for the pinned serving shapes,
``make_case`` for functional-test case layouts, and ``random_bitmask``,
``packed_bitmask``, ``mapping``, ``int32_tensor`` and ``cpu_int32`` helpers.
"""

import importlib
import inspect
from functools import lru_cache
from importlib import metadata
from types import SimpleNamespace
from typing import NamedTuple

import numpy as np
import torch

OP_NAME = "apply_grammar_bitmask"
DTYPES = [torch.float32]
IS_INPLACE = True
# The kernel only writes -inf into logits; repeating a call writes identical
# bytes and never reads the mutated values, so the collector can time without
# restoring between samples.
IDEMPOTENT_MUTATION = True
# Only logits (0) is mutated by vLLM's worker path; the workspaces are ignored.
MUTATED_INPUTS = (0,)

NATIVE_MODULE = "vllm.v1.worker.gpu.structured_outputs"
NATIVE_HOST_LAYER = "StructuredOutputsWorker.apply_grammar_bitmask"
NATIVE_UNAVAILABLE_REASON = None
NATIVE_ARTIFACT = None

_FP8_DTYPES = tuple(
    dtype
    for dtype in (
        getattr(torch, "float8_e4m3fn", None),
        getattr(torch, "float8_e5m2", None),
    )
    if dtype is not None
)


class Workload(NamedTuple):
    scenario: str
    name: str
    num_reqs: int
    mask_stride: int
    active_positions: int
    vocab_size: int
    num_grammar_reqs: int
    allowed_ratio: float = 0.5
    seed: int = 0

    @property
    def num_logits(self) -> int:
        return self.num_reqs * self.active_positions

    @property
    def num_masks(self) -> int:
        return self.num_grammar_reqs * self.mask_stride

    @property
    def words(self) -> int:
        return (self.vocab_size + 31) // 32


SMALL_WORKLOADS = (
    # latency-oriented: single request or a small batch
    Workload("small", "small_json_decode", 1, 1, 1, 151_936, 1, 0.01, 0),
    Workload("small", "small_spec4_decode", 1, 4, 4, 128_256, 1, 0.5, 1),
    Workload("small", "small_json_batch8", 8, 1, 1, 128_256, 8, 0.01, 2),
)

MEDIUM_WORKLOADS = (
    # typical online serving concurrency
    Workload("medium", "medium_json_32", 32, 1, 1, 151_936, 32, 0.01, 3),
    Workload("medium", "medium_mixed_64", 64, 1, 1, 128_256, 16, 0.5, 4),
    Workload("medium", "medium_spec4_32", 32, 4, 4, 128_256, 32, 0.5, 5),
    Workload("medium", "medium_spec4_trimmed_32", 32, 4, 1, 128_256, 32, 0.5, 6),
    Workload("medium", "medium_json_128", 128, 1, 1, 128_256, 128, 0.01, 7),
)

LARGE_WORKLOADS = (
    # high concurrency, maximum mask count, or wide vocabulary
    Workload("large", "large_mixed_512", 512, 1, 1, 151_936, 64, 0.5, 8),
    Workload("large", "large_json_512_32k", 512, 1, 1, 32_000, 512, 0.01, 9),
    Workload("large", "large_json_256_dsv3", 256, 1, 1, 129_280, 256, 0.5, 10),
    Workload("large", "large_spec4_128", 128, 4, 4, 128_256, 128, 0.01, 11),
    Workload("large", "large_spec8_wide_32", 32, 8, 8, 262_144, 32, 0.5, 12),
)

WORKLOADS = SMALL_WORKLOADS + MEDIUM_WORKLOADS + LARGE_WORKLOADS
PERF_CASES = {workload.name: workload for workload in WORKLOADS}
_WORKLOAD_BY_NAME = PERF_CASES


def _workload(binding) -> Workload:
    if isinstance(binding, Workload):
        return binding
    if not isinstance(binding, dict):
        raise ValueError(f"outside the pinned grammar-bitmask grid: {binding}")
    name = binding.get("name", binding.get("case"))
    workload = PERF_CASES.get(name)
    if workload is None:
        raise ValueError(f"outside the pinned grammar-bitmask grid: {binding}")
    fields = {key: value for key, value in binding.items() if key != "case"}
    if fields and fields != {"name": name}:
        try:
            matches = workload == Workload(**fields)
        except TypeError:
            matches = False
        if not matches:
            raise ValueError(f"outside the pinned grammar-bitmask grid: {binding}")
    return workload


def int32_tensor(data, device):
    return torch.tensor(data, device=device, dtype=torch.int32)


def cpu_int32(data):
    return torch.tensor(data, dtype=torch.int32)


def random_bitmask(num_rows, words, seed):
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    return torch.randint(
        0, 2**31 - 1, (num_rows, words), generator=generator, dtype=torch.int32
    )


def packed_bitmask(words):
    """Build int32 words from unsigned 32-bit patterns (sign bit included)."""
    signed = [word - 2**32 if word >= 2**31 else word for row in words for word in row]
    return torch.tensor(signed, dtype=torch.int32).reshape(len(words), len(words[0]))


def bitmask_with_ratio(num_rows, words, allowed_ratio, seed):
    """Pack per-token allowed bits at the requested density into int32 words."""
    generator = np.random.default_rng(seed)
    if abs(allowed_ratio - 0.5) < 1e-9:
        data = generator.integers(0, 2**32, size=(num_rows, words), dtype=np.uint32)
        return torch.from_numpy(data.view(np.int32))

    shifts = np.arange(32, dtype=np.uint32)
    flat = np.empty(num_rows * words, dtype=np.uint32)
    chunk = 1 << 18
    for start in range(0, flat.size, chunk):
        end = min(start + chunk, flat.size)
        bits = (generator.random((end - start, 32)) < allowed_ratio).astype(np.uint32)
        flat[start:end] = (bits << shifts).sum(axis=1, dtype=np.uint32)
    return torch.from_numpy(flat.reshape(num_rows, words).view(np.int32))


def mapping(grammar_req_indices, mask_stride):
    return [
        req_idx * mask_stride + position
        for req_idx in grammar_req_indices.tolist()
        for position in range(mask_stride)
    ]


def make_workspaces(grammar_bitmask, device):
    num_masks, words = grammar_bitmask.shape
    return (
        torch.zeros(num_masks, dtype=torch.int32, device=device),
        torch.zeros((num_masks, words), dtype=torch.int32, device=device),
    )


_WORKERS = {}
_LAST_BATCH = {"entry": None}


def _make_vllm_worker(worker_cls, vocab_size, mask_stride, device):
    key = (worker_cls, str(device), vocab_size, mask_stride)
    worker = _WORKERS.get(key)
    if worker is not None:
        return worker
    worker = worker_cls(vocab_size=vocab_size, mask_stride=mask_stride)
    _WORKERS[key] = worker
    return worker


def _prepare_worker_batch(
    grammar_req_indices, cu_num_logits, grammar_bitmask, mask_stride
):
    key = (id(grammar_req_indices), id(cu_num_logits), id(grammar_bitmask), mask_stride)
    entry = _LAST_BATCH["entry"]
    if entry is not None and entry[0] == key:
        return entry[4], entry[5], entry[6]
    num_reqs = cu_num_logits.numel() - 1
    req_ids = [str(index) for index in range(num_reqs)]
    grammar_req_ids = [str(index) for index in grammar_req_indices.tolist()]
    np_bitmask = np.ascontiguousarray(grammar_bitmask.detach().cpu().numpy())
    batch = SimpleNamespace(req_ids=req_ids, cu_num_logits=cu_num_logits)
    # Keep the source tensors alive so their ids stay unique while cached.
    entry = (
        key,
        grammar_req_indices,
        cu_num_logits,
        grammar_bitmask,
        batch,
        grammar_req_ids,
        np_bitmask,
    )
    _LAST_BATCH["entry"] = entry
    return batch, grammar_req_ids, np_bitmask


@lru_cache(maxsize=1)
def native():
    """Resolve vLLM's StructuredOutputsWorker.apply_grammar_bitmask method."""
    global NATIVE_UNAVAILABLE_REASON, NATIVE_ARTIFACT
    try:
        module = importlib.import_module(NATIVE_MODULE)
    except Exception as exc:
        NATIVE_UNAVAILABLE_REASON = f"{NATIVE_MODULE}: {type(exc).__name__}: {exc}"
        return None
    worker_cls = getattr(module, "StructuredOutputsWorker", None)
    method = (
        getattr(worker_cls, "apply_grammar_bitmask", None)
        if callable(worker_cls)
        else None
    )
    if not callable(worker_cls) or not callable(method):
        NATIVE_UNAVAILABLE_REASON = (
            f"{NATIVE_MODULE}: StructuredOutputsWorker.apply_grammar_bitmask "
            "is not callable"
        )
        return None

    try:
        worker_signature = inspect.signature(worker_cls)
    except (TypeError, ValueError) as exc:
        NATIVE_UNAVAILABLE_REASON = (
            f"{NATIVE_MODULE}.StructuredOutputsWorker signature unavailable: {exc}"
        )
        return None
    try:
        worker_signature.bind(vocab_size=1, mask_stride=1)
    except TypeError as exc:
        NATIVE_UNAVAILABLE_REASON = (
            f"{NATIVE_MODULE}.StructuredOutputsWorker{worker_signature} is "
            f"incompatible with the vLLM master worker API: {exc}"
        )
        return None

    NATIVE_UNAVAILABLE_REASON = None
    NATIVE_ARTIFACT = {
        "resolved_api": f"{NATIVE_MODULE}.{NATIVE_HOST_LAYER}",
        "host_layer": f"{NATIVE_MODULE}.{NATIVE_HOST_LAYER}",
        "callable_module": getattr(method, "__module__", None),
    }
    try:
        NATIVE_ARTIFACT["vllm_version"] = metadata.version("vllm")
    except Exception as exc:
        NATIVE_ARTIFACT["version_error"] = f"{type(exc).__name__}: {exc}"

    def apply_grammar_bitmask_native(
        logits,
        grammar_req_indices,
        cu_num_logits,
        grammar_bitmask,
        mask_stride,
        logits_indices,
        bitmask,
    ):
        if logits.device.type != "cuda":
            raise RuntimeError(
                "vLLM StructuredOutputsWorker.apply_grammar_bitmask requires CUDA logits"
            )
        worker = _make_vllm_worker(
            worker_cls, logits.shape[-1], mask_stride, logits.device
        )
        batch, grammar_req_ids, np_bitmask = _prepare_worker_batch(
            grammar_req_indices, cu_num_logits, grammar_bitmask, mask_stride
        )
        worker.apply_grammar_bitmask(logits, batch, grammar_req_ids, np_bitmask)

    return apply_grammar_bitmask_native


def shape_detail(workload):
    workload = _workload(workload)
    return {
        "baseline_key": (
            f"{workload.scenario}-{workload.name}"
            f"-r{workload.num_reqs}-s{workload.mask_stride}"
            f"-a{workload.active_positions}-v{workload.vocab_size}"
            f"-g{workload.num_grammar_reqs}-p{workload.allowed_ratio:g}"
        ),
        "scenario": workload.scenario,
        "workload": workload.name,
        "num_reqs": workload.num_reqs,
        "mask_stride": workload.mask_stride,
        "active_positions": workload.active_positions,
        "vocab_size": workload.vocab_size,
        "num_masks": workload.num_masks,
        "allowed_ratio": workload.allowed_ratio,
    }


def grid():
    """One binding per pinned serving workload."""
    return [workload._asdict() for workload in WORKLOADS]


def key_shape(binding):
    return shape_detail(_workload(binding))["baseline_key"]


def make_inputs(workload, dtype=DTYPES[0], device="cuda"):
    """Build pinned-workload operator arguments (7 positional args)."""
    workload = _workload(workload)
    if dtype not in DTYPES:
        raise ValueError("apply_grammar_bitmask workloads are FP32 only")

    grammar_req_indices = torch.tensor(
        [
            (index * workload.num_reqs) // workload.num_grammar_reqs
            for index in range(workload.num_grammar_reqs)
        ],
        dtype=torch.int32,
    )
    cu_num_logits = torch.arange(
        0,
        workload.num_logits + 1,
        workload.active_positions,
        dtype=torch.int32,
        device=device,
    )
    grammar_bitmask = bitmask_with_ratio(
        workload.num_masks,
        workload.words,
        workload.allowed_ratio,
        seed=workload.seed,
    )

    generator = torch.Generator(device="cpu")
    generator.manual_seed(workload.seed)
    logits = torch.randn(
        (workload.num_logits, workload.vocab_size), generator=generator, dtype=dtype
    ).to(device)
    logits_indices = torch.zeros(workload.num_masks, dtype=torch.int32, device=device)
    bitmask = torch.zeros(
        (workload.num_masks, workload.words), dtype=torch.int32, device=device
    )
    return (
        logits,
        grammar_req_indices,
        cu_num_logits,
        grammar_bitmask,
        workload.mask_stride,
        logits_indices,
        bitmask,
    )


def build_inputs(binding, dtype, device):
    """Side-effect-free constructor for the baseline collector."""
    return make_inputs(_workload(binding), dtype, device), {}


def make_case(
    *,
    device,
    num_reqs,
    mask_stride,
    vocab_size,
    grammar_req_indices=None,
    cu_counts=None,
    dtype=torch.float32,
    bitmask=None,
    seed=0,
    logits=None,
    row_padding=0,
    workspaces=None,
):
    """Build functional-test case args and padded logits backing storage."""
    reqs = (
        tuple(range(num_reqs))
        if grammar_req_indices is None
        else tuple(grammar_req_indices)
    )
    counts = [mask_stride] * num_reqs if cu_counts is None else list(cu_counts)
    storage = None
    if logits is None:
        gen_dtype = torch.float32 if dtype in _FP8_DTYPES else dtype
        raw = torch.randn(
            (sum(counts), vocab_size + row_padding), dtype=gen_dtype, device=device
        ).to(dtype)
        if row_padding:
            raw[:, vocab_size:] = 7.0
            logits, storage = raw[:, :vocab_size], raw
        else:
            logits = raw
    words = (vocab_size + 31) // 32
    if bitmask is None:
        bitmask = random_bitmask(len(reqs) * mask_stride, words, seed)
    if workspaces is None:
        workspaces = make_workspaces(bitmask, device=device)
    cu = [0]
    for count in counts:
        cu.append(cu[-1] + count)
    args = (
        logits,
        cpu_int32(reqs),
        int32_tensor(cu, device=device),
        bitmask,
        mask_stride,
        workspaces[0],
        workspaces[1],
    )
    return args, storage


def config(binding, dtype):
    """Static JSON identity for the collected row."""
    workload = _workload(binding)
    return {
        "inputs": {
            "logits": {
                "shape": [workload.num_logits, workload.vocab_size],
                "dtype": str(dtype),
                "stride": [workload.vocab_size, 1],
                "storage_offset": 0,
            },
            "grammar_req_indices": {
                "shape": [workload.num_grammar_reqs],
                "dtype": "torch.int32",
            },
            "cu_num_logits": {
                "shape": [workload.num_reqs + 1],
                "dtype": "torch.int32",
            },
            "grammar_bitmask": {
                "shape": [workload.num_masks, workload.words],
                "dtype": "torch.int32",
                "allowed_ratio": workload.allowed_ratio,
            },
            "mask_stride": {"scalar": workload.mask_stride},
            "logits_indices": {
                "shape": [workload.num_masks],
                "dtype": "torch.int32",
            },
            "bitmask": {
                "shape": [workload.num_masks, workload.words],
                "dtype": "torch.int32",
            },
        },
        "outputs": {
            "logits": {
                "shape": [workload.num_logits, workload.vocab_size],
                "dtype": str(dtype),
                "inplace": True,
            }
        },
        "dims": {
            "num_logits": workload.num_logits,
            "num_reqs": workload.num_reqs,
            "mask_stride": workload.mask_stride,
            "num_masks": workload.num_masks,
            "vocab_size": workload.vocab_size,
            "num_grammar_reqs": workload.num_grammar_reqs,
            "allowed_ratio": workload.allowed_ratio,
        },
        "mutation": ["logits"],
        "host_work": (
            "vLLM StructuredOutputsWorker.apply_grammar_bitmask mapping + "
            "UVA staging + native kernel"
        ),
    }
