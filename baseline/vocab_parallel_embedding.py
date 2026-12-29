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
"""Pinned vocab_parallel_embedding workloads and vLLM-native resolution.

vLLM's native path is the public ``vllm._custom_ops.vocab_parallel_embedding``
wrapper, which allocates the output tensor and invokes the compiled
``torch.ops._C.vocab_parallel_embedding`` kernel from
``csrc/vocab_parallel_embedding_kernels.cu``. ``native()`` resolves and returns
that wrapper, so both the vLLM baseline and the FlagGems operator share the
same allocating public contract. If the wrapper or its CUDA kernel is
unavailable, ``native()`` returns ``None`` with ``NATIVE_UNAVAILABLE_REASON``
set; no local substitute is used.

This module also owns the workload definitions, input constructors, torch
reference, and native probing shared by the functional tests and benchmark.
"""

import importlib
from functools import lru_cache
from importlib import metadata
from typing import NamedTuple

import torch

OP_NAME = "vocab_parallel_embedding"
DTYPES = [torch.bfloat16]
IS_INPLACE = False

NATIVE_MODULE = "vllm._custom_ops"
NATIVE_OP = "vocab_parallel_embedding"
NATIVE_HOST_LAYER = "vllm._custom_ops.vocab_parallel_embedding"
NATIVE_UNAVAILABLE_REASON = None
NATIVE_ARTIFACT = None


class Workload(NamedTuple):
    name: str
    scenario: str
    num_tokens: int
    embedding_dim: int
    vocab_size: int
    org_vocab_size: int
    tp_size: int
    tp_rank: int = 0
    padding_size: int = 64
    id_dtype: str = "int32"
    owned_fraction: float = 0.0
    seed: int = 0
    added_fraction: float = 0.0

    @property
    def added_vocab_size(self) -> int:
        return self.vocab_size - self.org_vocab_size

    @property
    def num_rows(self) -> int:
        return self.shard_indices()["rows_per_rank"]

    def shard_indices(self):
        return _shard_indices(
            self.vocab_size,
            self.org_vocab_size,
            self.tp_rank,
            self.tp_size,
            self.padding_size,
        )


SMALL_WORKLOADS = (
    # latency-oriented single-token and tiny decode batches
    Workload(
        "small_decode_1_4096_tp8",
        "small",
        1,
        4096,
        128_256,
        128_256,
        8,
        0,
        64,
        "int32",
        0.0,
        0,
    ),
    Workload(
        "small_decode_4_4096_tp8",
        "small",
        4,
        4096,
        128_256,
        128_256,
        8,
        3,
        64,
        "int32",
        0.25,
        1,
    ),
    Workload(
        "small_decode_8_7168_tp8",
        "small",
        8,
        7168,
        32_256,
        32_000,
        8,
        5,
        64,
        "int64",
        0.5,
        2,
    ),
    Workload(
        "small_decode_1_3584_tp8_added",
        "small",
        1,
        3584,
        32_256,
        32_000,
        8,
        7,
        64,
        "int64",
        1.0,
        3,
        1.0,
    ),
    Workload(
        "small_padded_decode_1_3584_tp8",
        "small",
        1,
        3584,
        32_257,
        32_001,
        8,
        7,
        64,
        "int32",
        0.0,
        15,
        1.0,
    ),
)

MEDIUM_WORKLOADS = (
    # online-serving decode/prefill concurrency
    Workload(
        "medium_decode_32_4096_tp8",
        "medium",
        32,
        4096,
        128_256,
        128_256,
        8,
        2,
        64,
        "int32",
        0.0,
        4,
    ),
    Workload(
        "medium_decode_64_3584_tp4",
        "medium",
        64,
        3584,
        32_256,
        32_000,
        4,
        1,
        64,
        "int32",
        0.0,
        5,
    ),
    Workload(
        "medium_prefill_257_4096_tp8",
        "medium",
        257,
        4096,
        128_256,
        128_256,
        8,
        1,
        64,
        "int64",
        0.0,
        6,
    ),
    Workload(
        "medium_prefill_257_3584_tp8",
        "medium",
        257,
        3584,
        32_256,
        32_000,
        8,
        3,
        64,
        "int32",
        0.0,
        7,
    ),
    Workload(
        "medium_owned_decode_128_tp2",
        "medium",
        128,
        4096,
        32_256,
        32_000,
        2,
        0,
        64,
        "int64",
        1.0,
        8,
    ),
    Workload(
        "medium_prefill_512_4096_tp8",
        "medium",
        512,
        4096,
        128_256,
        128_256,
        8,
        0,
        64,
        "int32",
        0.0,
        9,
    ),
)

LARGE_WORKLOADS = (
    # large prefill batches and copy-heavy workloads
    Workload(
        "large_prefill_1024_4096_tp8",
        "large",
        1024,
        4096,
        128_256,
        128_256,
        8,
        0,
        64,
        "int32",
        0.0,
        10,
    ),
    Workload(
        "large_prefill_2048_3584_tp4",
        "large",
        2048,
        3584,
        32_256,
        32_000,
        4,
        1,
        64,
        "int64",
        0.0,
        11,
    ),
    Workload(
        "large_prefill_4096_4096_tp8",
        "large",
        4096,
        4096,
        128_256,
        128_256,
        8,
        3,
        64,
        "int32",
        0.0,
        12,
    ),
    Workload(
        "large_prefill_8192_2048_tp2",
        "large",
        8192,
        2048,
        32_256,
        32_000,
        2,
        0,
        64,
        "int32",
        0.0,
        13,
    ),
    Workload(
        "large_owned_prefill_512_4096_tp8",
        "large",
        512,
        4096,
        128_256,
        128_256,
        8,
        0,
        64,
        "int64",
        1.0,
        14,
    ),
)

WORKLOADS = SMALL_WORKLOADS + MEDIUM_WORKLOADS + LARGE_WORKLOADS
PERF_CASES = {workload.name: workload for workload in WORKLOADS}
_WORKLOAD_BY_NAME = PERF_CASES
_PROBE_WORKLOAD = Workload("probe", "probe", 1, 16, 64, 64, 1, 0, 64, "int32", 1.0, 0)


def _pad_vocab_size(size, padding_size):
    return ((size + padding_size - 1) // padding_size) * padding_size


def _shard_indices(vocab_size, org_vocab_size, tp_rank, tp_size, padding_size=64):
    """Mirror VocabParallelEmbedding._get_indices and its shard layout."""
    if tp_size <= 0:
        raise ValueError(f"tp_size must be positive, got {tp_size}")
    if not 0 <= tp_rank < tp_size:
        raise ValueError(f"tp_rank {tp_rank} is outside [0, {tp_size})")
    if org_vocab_size < 0 or vocab_size < org_vocab_size:
        raise ValueError(
            f"invalid vocab sizes: vocab_size={vocab_size}, "
            f"org_vocab_size={org_vocab_size}"
        )
    added_vocab_size = vocab_size - org_vocab_size
    padded_org = _pad_vocab_size(org_vocab_size, padding_size)
    padded_total = _pad_vocab_size(padded_org + added_vocab_size, padding_size)
    if padded_org % tp_size or (padded_total - padded_org) % tp_size:
        raise ValueError(
            f"padded vocab {padded_total} (org {padded_org}) is not divisible by "
            f"tp_size={tp_size}"
        )
    org_per_rank = padded_org // tp_size
    padded_org_start = tp_rank * org_per_rank
    padded_org_end = padded_org_start + org_per_rank
    org_start = min(padded_org_start, org_vocab_size)
    org_end = min(padded_org_end, org_vocab_size)

    added_per_rank = (padded_total - padded_org) // tp_size
    padded_added_start = org_vocab_size + tp_rank * added_per_rank
    padded_added_end = padded_added_start + added_per_rank
    added_start = min(padded_added_start, vocab_size)
    added_end = min(padded_added_end, vocab_size)
    num_org_vocab_padding = org_per_rank - (org_end - org_start)
    return {
        "rows_per_rank": padded_total // tp_size,
        "org_vocab_start_index": org_start,
        "org_vocab_end_index": org_end,
        "num_org_vocab_padding": num_org_vocab_padding,
        "added_vocab_start_index": added_start,
        "added_vocab_end_index": added_end,
    }


def _workload(binding) -> Workload:
    if isinstance(binding, Workload):
        workload = binding
    else:
        if not isinstance(binding, dict):
            raise ValueError(
                f"outside the pinned vocab_parallel_embedding grid: {binding}"
            )
        name = binding.get("name", binding.get("case"))
        workload = PERF_CASES.get(name)
        if workload is None:
            raise ValueError(
                f"outside the pinned vocab_parallel_embedding grid: {binding}"
            )
        fields = {key: value for key, value in binding.items() if key != "case"}
        if fields and fields != {"name": name}:
            try:
                matches = workload == Workload(**fields)
            except TypeError:
                matches = False
            if not matches:
                raise ValueError(
                    f"outside the pinned vocab_parallel_embedding grid: {binding}"
                )
    if workload.num_tokens < 0 or workload.embedding_dim < 0:
        raise ValueError(f"invalid vocab_parallel_embedding workload: {workload}")
    if not 0.0 <= workload.owned_fraction <= 1.0:
        raise ValueError(f"invalid owned_fraction: {workload.owned_fraction}")
    if not 0.0 <= workload.added_fraction <= 1.0:
        raise ValueError(f"invalid added_fraction: {workload.added_fraction}")
    if workload.id_dtype not in ("int32", "int64"):
        raise ValueError(f"invalid id_dtype: {workload.id_dtype}")
    workload.shard_indices()
    return workload


def _device_type(device):
    try:
        return torch.device(device).type
    except (RuntimeError, TypeError, ValueError):
        return str(device).split(":", 1)[0]


@lru_cache(maxsize=1)
def native():
    """Resolve vLLM's public vllm._custom_ops.vocab_parallel_embedding wrapper."""
    global NATIVE_UNAVAILABLE_REASON, NATIVE_ARTIFACT
    try:
        module = importlib.import_module(NATIVE_MODULE)
    except Exception as exc:
        NATIVE_UNAVAILABLE_REASON = f"{NATIVE_MODULE}: {type(exc).__name__}: {exc}"
        return None
    op = getattr(module, NATIVE_OP, None)
    if not callable(op):
        NATIVE_UNAVAILABLE_REASON = f"{NATIVE_MODULE}: {NATIVE_OP} is not callable"
        return None

    NATIVE_UNAVAILABLE_REASON = None
    NATIVE_ARTIFACT = {
        "resolved_api": f"{NATIVE_MODULE}.{NATIVE_OP}",
        "host_layer": NATIVE_HOST_LAYER,
        "callable_module": getattr(op, "__module__", None),
    }
    try:
        NATIVE_ARTIFACT["vllm_version"] = metadata.version("vllm")
    except Exception as exc:
        NATIVE_ARTIFACT["version_error"] = f"{type(exc).__name__}: {exc}"
    return op


def usable_native(device=None):
    """Return vLLM's native callable when runnable on this CUDA device."""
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


def _id_torch_dtype(name):
    if name == "int32":
        return torch.int32
    if name == "int64":
        return torch.int64
    raise ValueError(f"unsupported id_dtype: {name}")


def _make_weight(rows, dim, dtype, seed, device):
    generator = torch.Generator(device="cpu").manual_seed(seed + 20261223)
    if dtype.is_floating_point:
        weight = torch.randn((rows, dim), generator=generator, dtype=torch.float32).to(
            dtype
        )
    else:
        weight = torch.randint(
            -100, 101, (rows, dim), generator=generator, dtype=torch.int32
        ).to(dtype)
    return weight.to(device)


def make_input_ids(workload, device="cuda"):
    workload = _workload(workload)
    indices = workload.shard_indices()
    generator = torch.Generator(device="cpu").manual_seed(workload.seed + 1009)
    ids = torch.randint(
        0,
        max(workload.vocab_size, 1),
        (workload.num_tokens,),
        generator=generator,
        dtype=torch.int64,
    )
    num_added = min(
        int(round(workload.num_tokens * workload.added_fraction)),
        workload.num_tokens,
    )
    added_lo = indices["added_vocab_start_index"]
    added_hi = indices["added_vocab_end_index"]
    if num_added > 0 and added_hi > added_lo:
        ids[:num_added] = torch.randint(
            added_lo, added_hi, (num_added,), generator=generator, dtype=torch.int64
        )
    else:
        num_added = 0
    num_owned = min(
        int(round(workload.num_tokens * workload.owned_fraction)),
        workload.num_tokens - num_added,
    )
    org_lo = indices["org_vocab_start_index"]
    org_hi = indices["org_vocab_end_index"]
    if num_owned > 0 and org_hi > org_lo:
        ids[num_added : num_added + num_owned] = torch.randint(
            org_lo, org_hi, (num_owned,), generator=generator, dtype=torch.int64
        )
    return ids.to(dtype=_id_torch_dtype(workload.id_dtype), device=torch.device(device))


def make_inputs(workload, dtype=DTYPES[0], device="cuda"):
    """Build pinned-workload operator arguments (7 positional args)."""
    workload = _workload(workload)
    if dtype not in DTYPES:
        raise ValueError(
            f"vocab_parallel_embedding workloads require {DTYPES}, got {dtype}"
        )
    device = torch.device(device)
    indices = workload.shard_indices()
    rows = indices["rows_per_rank"]
    weight = _make_weight(rows, workload.embedding_dim, dtype, workload.seed, device)
    input_ids = make_input_ids(workload, device)
    return (
        input_ids,
        weight,
        indices["org_vocab_start_index"],
        indices["org_vocab_end_index"],
        indices["num_org_vocab_padding"],
        indices["added_vocab_start_index"],
        indices["added_vocab_end_index"],
    )


def make_case(
    *,
    device="cuda",
    num_tokens=0,
    embedding_dim=0,
    rows=None,
    dtype=DTYPES[0],
    input_ids=None,
    weight=None,
    org_vocab_start_index=0,
    org_vocab_end_index=0,
    num_org_vocab_padding=0,
    added_vocab_start_index=0,
    added_vocab_end_index=0,
    id_dtype=torch.int32,
    seed=0,
):
    """Build functional-test arguments with explicit scalar ranges."""
    device = torch.device(device)
    if input_ids is not None:
        num_tokens = input_ids.numel()
    if weight is not None:
        rows, embedding_dim = weight.shape
        dtype = weight.dtype
    if rows is None:
        rows = 0
    if input_ids is None:
        generator = torch.Generator(device="cpu").manual_seed(seed)
        input_ids = torch.randint(
            0,
            256,
            (num_tokens,),
            generator=generator,
            dtype=torch.int64,
        ).to(dtype=id_dtype, device=device)
    if weight is None:
        weight = _make_weight(rows, embedding_dim, dtype, seed, device)
    return (
        input_ids,
        weight,
        org_vocab_start_index,
        org_vocab_end_index,
        num_org_vocab_padding,
        added_vocab_start_index,
        added_vocab_end_index,
    )


def torch_reference(
    input_ids,
    weight,
    org_vocab_start_index,
    org_vocab_end_index,
    num_org_vocab_padding,
    added_vocab_start_index,
    added_vocab_end_index,
):
    """Eager mask + shift + gather + zero-fill reference."""
    row_offset = (
        org_vocab_end_index
        - org_vocab_start_index
        + num_org_vocab_padding
        - added_vocab_start_index
    )
    ids = input_ids.to(torch.int64)
    in_org = (ids >= org_vocab_start_index) & (ids < org_vocab_end_index)
    in_added = (ids >= added_vocab_start_index) & (ids < added_vocab_end_index)
    valid = in_org | in_added
    rows = torch.where(in_org, ids - org_vocab_start_index, ids + row_offset)
    safe_rows = torch.where(valid, rows, 0)
    if weight.shape[0] == 0:
        expected = torch.zeros(
            (*input_ids.shape, weight.shape[1]),
            dtype=weight.dtype,
            device=weight.device,
        )
    else:
        expected = weight[safe_rows]
    zeros = torch.zeros_like(expected)
    return torch.where(valid.unsqueeze(-1), expected, zeros)


def shape_detail(workload):
    workload = _workload(workload)
    indices = workload.shard_indices()
    return {
        "baseline_key": (
            f"{workload.scenario}-{workload.name}"
            f"-t{workload.num_tokens}-d{workload.embedding_dim}"
            f"-v{workload.vocab_size}-o{workload.org_vocab_size}"
            f"-tp{workload.tp_size}-r{workload.tp_rank}"
            f"-p{workload.padding_size}-{workload.id_dtype}"
            f"-u{workload.owned_fraction:g}-a{workload.added_fraction:g}"
            f"-s{workload.seed}"
        ),
        "scenario": workload.scenario,
        "workload": workload.name,
        "num_tokens": workload.num_tokens,
        "embedding_dim": workload.embedding_dim,
        "vocab_size": workload.vocab_size,
        "org_vocab_size": workload.org_vocab_size,
        "added_vocab_size": workload.added_vocab_size,
        "tp_size": workload.tp_size,
        "tp_rank": workload.tp_rank,
        "padding_size": workload.padding_size,
        "id_dtype": workload.id_dtype,
        "owned_fraction": workload.owned_fraction,
        "added_fraction": workload.added_fraction,
        "seed": workload.seed,
        "rows_per_rank": indices["rows_per_rank"],
        "org_vocab_start_index": indices["org_vocab_start_index"],
        "org_vocab_end_index": indices["org_vocab_end_index"],
        "num_org_vocab_padding": indices["num_org_vocab_padding"],
        "added_vocab_start_index": indices["added_vocab_start_index"],
        "added_vocab_end_index": indices["added_vocab_end_index"],
    }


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
    indices = workload.shard_indices()
    rows = indices["rows_per_rank"]
    return {
        "inputs": {
            "input_ids": {
                "shape": [workload.num_tokens],
                "dtype": f"torch.{workload.id_dtype}",
            },
            "weight": {
                "shape": [rows, workload.embedding_dim],
                "dtype": str(dtype),
                "stride": [workload.embedding_dim, 1],
                "storage_offset": 0,
            },
            "org_vocab_start_index": {"scalar": indices["org_vocab_start_index"]},
            "org_vocab_end_index": {"scalar": indices["org_vocab_end_index"]},
            "num_org_vocab_padding": {"scalar": indices["num_org_vocab_padding"]},
            "added_vocab_start_index": {"scalar": indices["added_vocab_start_index"]},
            "added_vocab_end_index": {"scalar": indices["added_vocab_end_index"]},
        },
        "outputs": {
            "out": {
                "shape": [workload.num_tokens, workload.embedding_dim],
                "dtype": str(dtype),
                "inplace": False,
            }
        },
        "dims": {
            "num_tokens": workload.num_tokens,
            "embedding_dim": workload.embedding_dim,
            "rows_per_rank": rows,
            "vocab_size": workload.vocab_size,
            "org_vocab_size": workload.org_vocab_size,
            "added_vocab_size": workload.added_vocab_size,
            "tp_size": workload.tp_size,
            "tp_rank": workload.tp_rank,
            "owned_fraction": workload.owned_fraction,
            "added_fraction": workload.added_fraction,
        },
        "mutation": [],
        "host_work": "vLLM public vocab-parallel embedding wrapper + fused row-copy kernel",
    }
