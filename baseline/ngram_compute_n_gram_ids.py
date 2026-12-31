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
"""Pinned ngram_compute_n_gram_ids workloads and vLLM-native resolution.

vLLM's native path is ``torch.ops._C.ngram_compute_n_gram_ids`` from
``csrc/ngram_embedding_kernels.cu`` (the op invoked by
``vllm._custom_ops.ngram_compute_n_gram_ids``). ``native()`` resolves and
returns that compiled CUDA op directly. If the op or its CUDA kernel is
unavailable, ``native()`` returns ``None`` with ``NATIVE_UNAVAILABLE_REASON``
set; no local substitute is used.

This module also owns the workload definitions, input constructors, torch
reference, and native probing shared by the functional tests and benchmark.
"""

import importlib
from functools import lru_cache
from importlib import metadata
from typing import NamedTuple

import numpy as np
import torch

OP_NAME = "ngram_compute_n_gram_ids"
DTYPES = [torch.int32]
IS_INPLACE = True
# Only n_gram_ids (arg 9) is written; repeated calls write identical bytes and
# the output is never read as input.
IDEMPOTENT_MUTATION = True
MUTATED_INPUTS = (9,)

NATIVE_MODULE = "vllm._custom_ops"
NATIVE_OP = "ngram_compute_n_gram_ids"
NATIVE_QUALIFIED = "_C::ngram_compute_n_gram_ids"
NATIVE_HOST_LAYER = "vllm._custom_ops.ngram_compute_n_gram_ids"
NATIVE_UNAVAILABLE_REASON = None
NATIVE_ARTIFACT = None

OUTPUT_SENTINEL = -999


class Workload(NamedTuple):
    name: str
    scenario: str
    ne_n: int
    ne_k: int
    batch_size: int
    min_req_len: int
    max_req_len: int
    vocab_size: int = 128_256
    mod_base: int = 1_000_000
    fresh_context_ratio: float = 0.0
    width_padding: int = 0
    seed: int = 0

    @property
    def num_configs(self) -> int:
        return (self.ne_n - 1) * self.ne_k

    @property
    def context_len(self) -> int:
        return self.ne_n - 1

    @property
    def max_context_len(self) -> int:
        return self.context_len + self.max_req_len + self.width_padding


SMALL_WORKLOADS = (
    Workload(
        "small_decode_b1_n4k4",
        "small",
        4,
        4,
        1,
        1,
        1,
        128_256,
        1_000_000,
        0.0,
        0,
        0,
    ),
    Workload(
        "small_decode_b8_n4k4",
        "small",
        4,
        4,
        8,
        1,
        1,
        128_256,
        1_000_000,
        0.0,
        0,
        1,
    ),
    Workload(
        "small_prefill_b1_128_n4k4",
        "small",
        4,
        4,
        1,
        128,
        128,
        128_256,
        1_000_000,
        0.0,
        0,
        2,
    ),
    Workload(
        "small_prefill_b1_512_n5k4",
        "small",
        5,
        4,
        1,
        512,
        512,
        128_256,
        1_000_000,
        0.0,
        0,
        3,
    ),
)

MEDIUM_WORKLOADS = (
    Workload(
        "medium_decode_b32_n4k4",
        "medium",
        4,
        4,
        32,
        1,
        1,
        128_256,
        1_000_000,
        0.0,
        0,
        4,
    ),
    Workload(
        "medium_decode_b64_n5k4",
        "medium",
        5,
        4,
        64,
        1,
        1,
        128_256,
        1_000_000,
        0.0,
        0,
        5,
    ),
    Workload(
        "medium_decode_b128_n4k8",
        "medium",
        4,
        8,
        128,
        1,
        1,
        128_256,
        1_000_000,
        0.0,
        0,
        6,
    ),
    Workload(
        "medium_ragged_b4_32_256_n4k4",
        "medium",
        4,
        4,
        4,
        32,
        256,
        128_256,
        1_000_000,
        0.0,
        8,
        7,
    ),
    Workload(
        "medium_prefill_b1_2048_n4k4",
        "medium",
        4,
        4,
        1,
        2048,
        2048,
        128_256,
        1_000_000,
        0.0,
        0,
        8,
    ),
    Workload(
        "medium_ragged_b16_1_128_n5k4",
        "medium",
        5,
        4,
        16,
        1,
        128,
        128_256,
        1_000_000,
        0.0,
        0,
        9,
    ),
    Workload(
        "medium_fresh_decode_b64_n4k4",
        "medium",
        4,
        4,
        64,
        1,
        1,
        128_256,
        1_000_000,
        1.0,
        0,
        10,
    ),
)

LARGE_WORKLOADS = (
    Workload(
        "large_decode_b256_n5k4",
        "large",
        5,
        4,
        256,
        1,
        1,
        128_256,
        7_500_000,
        0.0,
        0,
        11,
    ),
    Workload(
        "large_decode_b512_n4k4",
        "large",
        4,
        4,
        512,
        1,
        1,
        128_256,
        1_000_000,
        0.0,
        0,
        12,
    ),
    Workload(
        "large_prefill_b1_8192_n4k4",
        "large",
        4,
        4,
        1,
        8192,
        8192,
        128_256,
        7_500_000,
        0.0,
        0,
        13,
    ),
    Workload(
        "large_ragged_b64_1_512_n4k4",
        "large",
        4,
        4,
        64,
        1,
        512,
        128_256,
        1_000_000,
        0.0,
        0,
        14,
    ),
    Workload(
        "large_ragged_b16_32_1024_n5k4",
        "large",
        5,
        4,
        16,
        32,
        1024,
        128_256,
        1_000_000,
        0.0,
        0,
        15,
    ),
    Workload(
        "large_prefill_b1_16384_n4k4",
        "large",
        4,
        4,
        1,
        16384,
        16384,
        128_256,
        1_000_000,
        0.0,
        0,
        16,
    ),
)

WORKLOADS = SMALL_WORKLOADS + MEDIUM_WORKLOADS + LARGE_WORKLOADS
PERF_CASES = {workload.name: workload for workload in WORKLOADS}
_WORKLOAD_BY_NAME = PERF_CASES
_PROBE_WORKLOAD = Workload("probe", "probe", 3, 2, 2, 1, 4, 256, 97, 0.0, 0, 0)


def _workload(binding) -> Workload:
    if isinstance(binding, Workload):
        workload = binding
    else:
        if not isinstance(binding, dict):
            raise ValueError(
                f"outside the pinned ngram_compute_n_gram_ids grid: {binding}"
            )
        name = binding.get("name", binding.get("case"))
        workload = PERF_CASES.get(name)
        if workload is None:
            raise ValueError(
                f"outside the pinned ngram_compute_n_gram_ids grid: {binding}"
            )
        fields = {key: value for key, value in binding.items() if key != "case"}
        if fields and fields != {"name": name}:
            try:
                matches = workload == Workload(**fields)
            except TypeError:
                matches = False
            if not matches:
                raise ValueError(
                    f"outside the pinned ngram_compute_n_gram_ids grid: {binding}"
                )
    if workload.ne_n < 1 or workload.ne_k < 0:
        raise ValueError(f"invalid ngram dimensions: {workload}")
    if workload.batch_size < 0:
        raise ValueError(f"invalid batch_size: {workload.batch_size}")
    if workload.min_req_len < 0 or workload.min_req_len > workload.max_req_len:
        raise ValueError(f"invalid request lengths: {workload}")
    if workload.width_padding < 0:
        raise ValueError(f"invalid width_padding: {workload.width_padding}")
    if not 0.0 <= workload.fresh_context_ratio <= 1.0:
        raise ValueError(f"invalid fresh_context_ratio: {workload.fresh_context_ratio}")
    if workload.vocab_size <= 0 or workload.mod_base <= 0:
        raise ValueError(f"invalid vocab/mod size: {workload}")
    return workload


def _device_type(device):
    try:
        return torch.device(device).type
    except (RuntimeError, TypeError, ValueError):
        return str(device).split(":", 1)[0]


@lru_cache(maxsize=1)
def native():
    """Resolve vLLM's compiled torch.ops._C.ngram_compute_n_gram_ids."""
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


def embedder_tables(ne_n, ne_k, vocab_size, mod_base):
    """Build CPU weights/mods/exclusive-size-sum tensors for one embedding."""
    num_configs = (ne_n - 1) * ne_k
    mods = np.array(
        [mod_base + 2 * index + 1 for index in range(num_configs)],
        dtype=np.int64,
    )
    weights = np.zeros((ne_n - 1, ne_k, ne_n), dtype=np.int64)
    for i in range(ne_n - 1):
        for j in range(ne_k):
            config = i * ne_k + j
            mod = int(mods[config])
            for delta in range(ne_n):
                weights[i, j, delta] = pow(vocab_size, delta, mod)
    offsets = np.zeros(num_configs + 1, dtype=np.int64)
    offsets[1:] = np.cumsum(mods)
    return (
        torch.from_numpy(weights.astype(np.int32)),
        torch.from_numpy(mods.astype(np.int32).reshape(ne_n - 1, ne_k)),
        torch.from_numpy(offsets.astype(np.int32)),
    )


def _build_embedder_tables(workload):
    return embedder_tables(
        workload.ne_n,
        workload.ne_k,
        workload.vocab_size,
        workload.mod_base,
    )


def make_inputs(workload, dtype=DTYPES[0], device="cuda"):
    """Build pinned-workload operator arguments (10 positional args)."""
    workload = _workload(workload)
    if dtype != DTYPES[0]:
        raise ValueError(
            f"ngram_compute_n_gram_ids workloads are INT32 only, got {dtype}"
        )
    device = torch.device(device)
    rng = np.random.default_rng(workload.seed)
    lengths = rng.integers(
        workload.min_req_len,
        workload.max_req_len + 1,
        size=workload.batch_size,
        dtype=np.int64,
    )
    qsl = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int32)
    total_tokens = int(qsl[-1])
    context_len = workload.context_len
    table = np.full((workload.batch_size, workload.max_context_len), -1, dtype=np.int32)
    for req in range(workload.batch_size):
        if rng.random() >= workload.fresh_context_ratio and context_len > 0:
            table[req, :context_len] = rng.integers(
                0, workload.vocab_size, size=context_len, dtype=np.int32
            )
        req_len = int(lengths[req])
        if req_len > 0:
            table[req, context_len : context_len + req_len] = rng.integers(
                0, workload.vocab_size, size=req_len, dtype=np.int32
            )
    weights, mods, exclusive_sizes = _build_embedder_tables(workload)
    row_indices = torch.arange(workload.batch_size, dtype=torch.int64)
    column_starts = torch.full((workload.batch_size,), context_len, dtype=torch.int32)
    n_gram_ids = torch.full(
        (total_tokens, workload.num_configs),
        OUTPUT_SENTINEL,
        dtype=torch.int32,
    )
    tensors = (
        weights,
        mods,
        exclusive_sizes,
        torch.from_numpy(qsl),
        torch.from_numpy(table),
        row_indices,
        column_starts,
        n_gram_ids,
    )
    return (
        workload.ne_n,
        workload.ne_k,
        *(tensor.to(device) for tensor in tensors),
    )


def make_case(
    *,
    ne_n,
    ne_k,
    weights,
    mods,
    exclusive_ne_embedder_size_sums=None,
    exclusive_req_len_sums,
    ne_token_table,
    row_indices,
    column_starts,
    n_gram_ids=None,
    token_num=None,
    device="cuda",
    sentinel=OUTPUT_SENTINEL,
):
    """Build functional-test arguments from explicit values/lists/tensors."""
    device = torch.device(device)
    num_configs = (ne_n - 1) * ne_k

    def _tensor(value, dtype, shape=None):
        if isinstance(value, torch.Tensor):
            tensor = value.to(device=device, dtype=dtype)
        else:
            tensor = torch.tensor(value, dtype=dtype, device=device)
        if shape is not None:
            tensor = tensor.reshape(shape)
        return tensor

    weights_t = _tensor(weights, torch.int32, (ne_n - 1, ne_k, ne_n))
    mods_t = _tensor(mods, torch.int32, (ne_n - 1, ne_k))
    if exclusive_ne_embedder_size_sums is None:
        flat = mods_t.reshape(-1).to(torch.int64).cpu().numpy()
        prefix = np.concatenate([[0], np.cumsum(flat)]).astype(np.int32)
        exclusive_sizes_t = torch.from_numpy(prefix).to(device)
    else:
        exclusive_sizes_t = _tensor(
            exclusive_ne_embedder_size_sums,
            torch.int32,
            (num_configs + 1,),
        )
    qsl_t = _tensor(exclusive_req_len_sums, torch.int32)
    batch_size = qsl_t.shape[0] - 1
    table_t = _tensor(ne_token_table, torch.int32)
    rows_t = _tensor(row_indices, torch.int64, (batch_size,))
    cols_t = _tensor(column_starts, torch.int32, (batch_size,))
    if n_gram_ids is not None:
        out_t = _tensor(n_gram_ids, torch.int32)
        if token_num is None:
            token_num = out_t.shape[0]
    elif token_num is not None:
        out_t = torch.full(
            (token_num, num_configs), sentinel, dtype=torch.int32, device=device
        )
    else:
        token_num = int(qsl_t[-1].item()) if batch_size >= 0 else 0
        out_t = torch.full(
            (token_num, num_configs), sentinel, dtype=torch.int32, device=device
        )
    return (
        ne_n,
        ne_k,
        weights_t,
        mods_t,
        exclusive_sizes_t,
        qsl_t,
        table_t,
        rows_t,
        cols_t,
        out_t,
    )


def _to_u64(values):
    mask = (1 << 64) - 1
    return np.array([int(value) & mask for value in values], dtype=np.uint64)


def torch_reference(
    ne_n,
    ne_k,
    ne_weights,
    ne_mods,
    exclusive_ne_embedder_size_sums,
    exclusive_req_len_sums,
    ne_token_table,
    row_indices,
    column_starts,
    n_gram_ids,
):
    """Exact vectorized numpy reference for the native CUDA kernel."""
    num_configs = (ne_n - 1) * ne_k
    result = n_gram_ids.detach().clone()
    if num_configs <= 0:
        return result
    qsl = exclusive_req_len_sums.detach().cpu().numpy().astype(np.int64)
    batch_size = qsl.size - 1
    token_num = n_gram_ids.shape[0]
    if batch_size <= 0 or token_num == 0:
        return result

    lengths = np.maximum(qsl[1:] - qsl[:-1], 0).astype(np.int64)
    total = int(lengths.sum())
    if total == 0:
        return result
    req_of = np.repeat(np.arange(batch_size, dtype=np.int64), lengths)
    req_offsets = np.repeat(np.cumsum(lengths) - lengths, lengths)
    pos_in_req = np.arange(total, dtype=np.int64) - req_offsets
    token_indices = qsl[:-1][req_of] + pos_in_req
    valid_tokens = (token_indices >= 0) & (token_indices < token_num)
    if not valid_tokens.any():
        return result
    token_indices = token_indices[valid_tokens]
    req_of = req_of[valid_tokens]
    token_offsets = token_indices - qsl[:-1][req_of]

    table = ne_token_table.detach().cpu().numpy().astype(np.int64)
    max_context_len = table.shape[1]
    rows = row_indices.detach().cpu().numpy().astype(np.int64)
    cols = column_starts.detach().cpu().numpy().astype(np.int64)
    req_table_start = rows[req_of] * max_context_len
    table_idx = req_table_start + cols[req_of] + token_offsets

    mods = ne_mods.detach().cpu().numpy().reshape(-1).astype(np.int32)
    mod_u = _to_u64(mods)
    weights = ne_weights.detach().cpu().numpy().reshape(-1)
    weight_u = _to_u64(weights)
    sizes = exclusive_ne_embedder_size_sums.detach().cpu().numpy()
    size_u = _to_u64(sizes[:num_configs])

    config_ids = np.arange(num_configs, dtype=np.int64)
    num_terms = config_ids // ne_k + 2
    n_gram_id = np.zeros((total, num_configs), dtype=np.uint64)
    active = np.ones((total, num_configs), dtype=bool)
    flat_table = table.reshape(-1)
    for j in range(ne_n):
        step_active = active & (j < num_terms[None, :])
        pos = table_idx[:, None] - j
        step_active &= pos >= req_table_start[:, None]
        in_table = (pos >= 0) & (pos < flat_table.size)
        safe_pos = np.where(step_active & in_table, pos, 0)
        tok = np.where(step_active & in_table, flat_table[safe_pos], -1).astype(
            np.int64
        )
        keep = step_active & (tok >= 0)
        weight_row = weight_u[config_ids * ne_n + j]
        tok_u = np.where(keep, tok, 0).astype(np.uint64)
        term = (tok_u * weight_row[None, :]) % mod_u[None, :]
        n_gram_id = np.where(keep, n_gram_id + term, n_gram_id)
        active = keep
    n_gram_id = n_gram_id % mod_u[None, :]
    n_gram_id = n_gram_id + size_u[None, :]
    out_vals = (n_gram_id & np.uint64(0xFFFFFFFF)).astype(np.uint32).view(np.int32)
    result_np = result.detach().cpu().numpy()
    result_np[token_indices, :] = out_vals
    return torch.from_numpy(result_np).to(n_gram_ids.device)


def shape_detail(workload):
    workload = _workload(workload)
    total_tokens = _workload_total_tokens(workload)
    return {
        "baseline_key": (
            f"{workload.scenario}-{workload.name}"
            f"-n{workload.ne_n}-k{workload.ne_k}"
            f"-b{workload.batch_size}-l{workload.min_req_len}-{workload.max_req_len}"
            f"-w{workload.max_context_len}-v{workload.vocab_size}"
            f"-m{workload.mod_base}-f{workload.fresh_context_ratio:g}"
            f"-p{workload.width_padding}-s{workload.seed}-t{total_tokens}"
        ),
        "scenario": workload.scenario,
        "workload": workload.name,
        "ne_n": workload.ne_n,
        "ne_k": workload.ne_k,
        "num_configs": workload.num_configs,
        "batch_size": workload.batch_size,
        "min_req_len": workload.min_req_len,
        "max_req_len": workload.max_req_len,
        "max_context_len": workload.max_context_len,
        "total_tokens": total_tokens,
        "vocab_size": workload.vocab_size,
        "mod_base": workload.mod_base,
        "fresh_context_ratio": workload.fresh_context_ratio,
        "width_padding": workload.width_padding,
        "seed": workload.seed,
    }


def _workload_total_tokens(workload):
    rng = np.random.default_rng(workload.seed)
    lengths = rng.integers(
        workload.min_req_len,
        workload.max_req_len + 1,
        size=workload.batch_size,
        dtype=np.int64,
    )
    return int(lengths.sum())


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
    detail = shape_detail(workload)
    return {
        "inputs": {
            "ne_n": {"scalar": workload.ne_n},
            "ne_k": {"scalar": workload.ne_k},
            "ne_weights": {
                "shape": [workload.ne_n - 1, workload.ne_k, workload.ne_n],
                "dtype": "torch.int32",
            },
            "ne_mods": {
                "shape": [workload.ne_n - 1, workload.ne_k],
                "dtype": "torch.int32",
                "base": workload.mod_base,
            },
            "exclusive_ne_embedder_size_sums": {
                "shape": [workload.num_configs + 1],
                "dtype": "torch.int32",
            },
            "exclusive_req_len_sums": {
                "shape": [workload.batch_size + 1],
                "dtype": "torch.int32",
            },
            "ne_token_table": {
                "shape": [workload.batch_size, workload.max_context_len],
                "dtype": "torch.int32",
                "fresh_context_ratio": workload.fresh_context_ratio,
            },
            "row_indices": {
                "shape": [workload.batch_size],
                "dtype": "torch.int64",
                "values": "arange(batch_size)",
            },
            "column_starts": {
                "shape": [workload.batch_size],
                "dtype": "torch.int32",
                "values": [workload.context_len] * workload.batch_size,
            },
            "n_gram_ids": {
                "shape": [detail["total_tokens"], workload.num_configs],
                "dtype": "torch.int32",
                "inplace": True,
            },
        },
        "outputs": {
            "n_gram_ids": {
                "shape": [detail["total_tokens"], workload.num_configs],
                "dtype": "torch.int32",
                "inplace": True,
                "aliases": "n_gram_ids",
            }
        },
        "dims": {
            "ne_n": workload.ne_n,
            "ne_k": workload.ne_k,
            "num_configs": workload.num_configs,
            "batch_size": workload.batch_size,
            "total_tokens": detail["total_tokens"],
            "max_context_len": workload.max_context_len,
            "vocab_size": workload.vocab_size,
            "mod_base": workload.mod_base,
            "fresh_context_ratio": workload.fresh_context_ratio,
        },
        "mutation": ["n_gram_ids"],
        "host_work": "native CUDA ComputeNGramIdsKernel launch",
    }


def unsupported_reason(binding, dtype):
    workload = _workload(binding)
    if dtype != DTYPES[0]:
        return f"ngram_compute_n_gram_ids workloads are INT32 only, got {dtype}"
    if workload.ne_n <= 1 or workload.ne_k == 0:
        return "no n-gram configurations to compute"
    return None
