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
"""Pinned gather_block_tables workloads and exact vLLM-native resolution.

vLLM's native path is ``BlockTables.gather_block_tables`` in
``vllm.v1.worker.gpu.block_table``. It updates the shared input-table dirty-row
bookkeeping when ``out`` is omitted and launches ``_gather_block_tables_kernel``.
``native()`` invokes the unbound method on a lightweight state view carrying the
same block-table pointers, strides, counts, and optional sliding-window tensors
as the FlagGems operator inputs.

This module also owns the workload definitions, input constructors, torch
reference, and native probing shared by the functional tests and benchmark.
"""

import importlib
import inspect
from functools import lru_cache
from importlib import metadata
from types import SimpleNamespace
from typing import NamedTuple

import torch

OP_NAME = "gather_block_tables"
DTYPES = [torch.int32]
IS_INPLACE = True
# The kernel writes only the active block prefix and zeroes padded rows; a
# repeated call writes identical bytes and never reads the mutated outputs.
IDEMPOTENT_MUTATION = True

NATIVE_MODULE = "vllm.v1.worker.gpu.block_table"
NATIVE_CLASS = "BlockTables"
NATIVE_METHOD = "gather_block_tables"
NATIVE_HOST_LAYER = f"{NATIVE_CLASS}.{NATIVE_METHOD}"
NATIVE_UNAVAILABLE_REASON = None
NATIVE_ARTIFACT = None

_NATIVE_SUPPORTS_SLIDING_WINDOW = None


class Workload(NamedTuple):
    name: str
    scenario: str
    num_groups: int
    max_num_reqs: int
    max_num_blocks: int
    num_reqs: int
    num_reqs_padded: int
    active_blocks: int
    block_size: int = 16
    sliding_window_groups: int = 0
    sliding_window_reach: int = 0
    seed: int = 0


SMALL_WORKLOADS = (
    # latency-oriented single request or small decode batch
    Workload("small_decode_single", "small", 1, 8, 256, 1, 1, 16, 16, 0, 0, 0),
    Workload("small_decode_batch8", "small", 1, 32, 256, 8, 8, 32, 16, 0, 0, 1),
    Workload("small_hybrid_batch8", "small", 2, 32, 256, 8, 8, 32, 16, 1, 256, 2),
    Workload("small_swa_single", "small", 1, 8, 1024, 1, 1, 256, 16, 1, 2048, 3),
)

MEDIUM_WORKLOADS = (
    # typical online serving concurrency and hybrid layouts
    Workload("medium_decode_32", "medium", 1, 64, 1024, 32, 32, 128, 16, 0, 0, 4),
    Workload("medium_decode_64", "medium", 1, 128, 1024, 64, 64, 256, 16, 0, 0, 5),
    Workload("medium_hybrid_32", "medium", 2, 64, 2048, 32, 32, 256, 16, 1, 1024, 6),
    Workload(
        "medium_hybrid_3g_64", "medium", 3, 128, 2048, 64, 64, 512, 16, 2, 2048, 7
    ),
    Workload("medium_padded_32_96", "medium", 1, 128, 2048, 32, 96, 512, 16, 0, 0, 8),
    Workload(
        "medium_swa_64_long", "medium", 2, 128, 4096, 64, 64, 1024, 16, 1, 4096, 9
    ),
)

LARGE_WORKLOADS = (
    # high concurrency, wider tables, and padded-row clearing
    Workload("large_decode_256", "large", 1, 512, 2048, 256, 256, 512, 16, 0, 0, 10),
    Workload("large_decode_512", "large", 1, 512, 2048, 512, 512, 256, 16, 0, 0, 11),
    Workload(
        "large_hybrid_512", "large", 2, 512, 4096, 512, 512, 1024, 16, 1, 4096, 12
    ),
    Workload(
        "large_hybrid_3g_256", "large", 3, 512, 4096, 256, 256, 1024, 16, 2, 8192, 13
    ),
    Workload(
        "large_padded_128_512", "large", 1, 512, 8192, 128, 512, 2048, 16, 0, 0, 14
    ),
    Workload(
        "large_swa_512_long", "large", 2, 512, 8192, 512, 512, 2048, 16, 1, 8192, 15
    ),
)

WORKLOADS = SMALL_WORKLOADS + MEDIUM_WORKLOADS + LARGE_WORKLOADS
PERF_CASES = {workload.name: workload for workload in WORKLOADS}
_WORKLOAD_BY_NAME = PERF_CASES
_PROBE_WORKLOAD = Workload("probe", "probe", 1, 4, 8, 1, 1, 2, 4, 0, 0, 0)


def _workload(binding) -> Workload:
    if isinstance(binding, Workload):
        return binding
    if not isinstance(binding, dict):
        raise ValueError(f"outside the pinned gather_block_tables grid: {binding}")
    name = binding.get("name", binding.get("case"))
    workload = PERF_CASES.get(name)
    if workload is None:
        raise ValueError(f"outside the pinned gather_block_tables grid: {binding}")
    fields = {key: value for key, value in binding.items() if key != "case"}
    if fields and fields != {"name": name}:
        try:
            matches = workload == Workload(**fields)
        except TypeError:
            matches = False
        if not matches:
            raise ValueError(f"outside the pinned gather_block_tables grid: {binding}")
    if (
        workload.num_groups <= 0
        or workload.num_reqs > workload.num_reqs_padded
        or workload.num_reqs_padded > workload.max_num_reqs
        or workload.active_blocks > workload.max_num_blocks
        or workload.sliding_window_groups > workload.num_groups
    ):
        raise ValueError(f"invalid gather_block_tables workload: {workload}")
    return workload


def _uses_sliding_window(workload: Workload) -> bool:
    return workload.sliding_window_groups > 0 and workload.sliding_window_reach > 0


def _reach_values(workload: Workload):
    if not _uses_sliding_window(workload):
        return [0] * workload.num_groups
    full_groups = workload.num_groups - workload.sliding_window_groups
    return [0] * full_groups + [workload.sliding_window_reach] * (
        workload.sliding_window_groups
    )


def _build_stub(args):
    (
        _idx_mapping,
        src_ptrs,
        dst_ptrs,
        strides,
        blocks,
        _padded,
        reach,
        sizes,
        computed,
        _hint,
        keepalive,
    ) = args
    if not isinstance(keepalive, (tuple, list)) or len(keepalive) != 2:
        raise TypeError("keepalive must be (sources, destinations)")
    dst_tables = keepalive[1]
    return SimpleNamespace(
        num_kv_cache_groups=len(dst_tables),
        has_sliding_window_groups=computed is not None,
        input_block_tables=tuple(dst_tables),
        input_block_table_ptrs=dst_ptrs,
        _num_dirty_rows=0,
        block_table_ptrs=src_ptrs,
        block_table_strides=strides,
        num_blocks=SimpleNamespace(gpu=blocks),
        sliding_window_reach=reach,
        block_sizes_tensor=sizes,
    )


@lru_cache(maxsize=1)
def native():
    """Resolve vLLM's BlockTables.gather_block_tables method."""
    global NATIVE_UNAVAILABLE_REASON, NATIVE_ARTIFACT, _NATIVE_SUPPORTS_SLIDING_WINDOW
    _NATIVE_SUPPORTS_SLIDING_WINDOW = False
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
    try:
        params = inspect.signature(op).parameters
        supports_sliding = "num_computed_tokens" in params
    except (TypeError, ValueError):
        supports_sliding = False
    _NATIVE_SUPPORTS_SLIDING_WINDOW = supports_sliding

    NATIVE_UNAVAILABLE_REASON = None
    NATIVE_ARTIFACT = {
        "resolved_api": f"{NATIVE_MODULE}.{NATIVE_CLASS}.{NATIVE_METHOD}",
        "host_layer": f"{NATIVE_MODULE}.{NATIVE_HOST_LAYER}",
        "callable_module": getattr(op, "__module__", None),
        "supports_sliding_window": supports_sliding,
    }
    try:
        NATIVE_ARTIFACT["vllm_version"] = metadata.version("vllm")
    except Exception as exc:
        NATIVE_ARTIFACT["version_error"] = f"{type(exc).__name__}: {exc}"

    cache = {"key": None, "stub": None}

    def gather_block_tables_native(
        idx_mapping,
        src_block_table_ptrs,
        dst_block_table_ptrs,
        block_table_strides,
        num_blocks,
        num_reqs_padded,
        sliding_window_reach,
        block_sizes,
        num_computed_tokens,
        max_num_blocks_hint,
        keepalive,
    ):
        args = (
            idx_mapping,
            src_block_table_ptrs,
            dst_block_table_ptrs,
            block_table_strides,
            num_blocks,
            num_reqs_padded,
            sliding_window_reach,
            block_sizes,
            num_computed_tokens,
            max_num_blocks_hint,
            keepalive,
        )
        key = (
            id(idx_mapping),
            id(src_block_table_ptrs),
            id(dst_block_table_ptrs),
            id(block_table_strides),
            id(num_blocks),
            id(sliding_window_reach),
            id(block_sizes),
            0 if num_computed_tokens is None else id(num_computed_tokens),
            id(keepalive),
        )
        if cache["key"] == key:
            stub = cache["stub"]
        else:
            stub = _build_stub(args)
            cache["key"] = key
            cache["stub"] = stub
        if supports_sliding:
            return op(
                stub,
                idx_mapping,
                num_reqs_padded,
                num_computed_tokens=num_computed_tokens,
            )
        if num_computed_tokens is not None:
            raise TypeError(
                "gather_block_tables() got an unexpected keyword argument "
                "'num_computed_tokens'"
            )
        return op(stub, idx_mapping, num_reqs_padded)

    return gather_block_tables_native


def _device_type(device):
    try:
        return torch.device(device).type
    except (RuntimeError, TypeError, ValueError):
        return str(device).split(":", 1)[0]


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
        torch.cuda.synchronize()
    except Exception as exc:
        NATIVE_UNAVAILABLE_REASON = (
            f"{NATIVE_MODULE}: native probe failed: {type(exc).__name__}: {exc}"
        )
        return None
    NATIVE_UNAVAILABLE_REASON = None
    return op


def native_supports_sliding_window():
    native()
    return bool(_NATIVE_SUPPORTS_SLIDING_WINDOW)


def shape_detail(workload):
    workload = _workload(workload)
    return {
        "baseline_key": (
            f"{workload.scenario}-{workload.name}"
            f"-g{workload.num_groups}-m{workload.max_num_reqs}"
            f"-w{workload.max_num_blocks}-r{workload.num_reqs}"
            f"-p{workload.num_reqs_padded}-a{workload.active_blocks}"
            f"-b{workload.block_size}-s{workload.sliding_window_groups}"
            f"-t{workload.sliding_window_reach}"
        ),
        "scenario": workload.scenario,
        "workload": workload.name,
        "num_groups": workload.num_groups,
        "max_num_reqs": workload.max_num_reqs,
        "max_num_blocks": workload.max_num_blocks,
        "num_reqs": workload.num_reqs,
        "num_reqs_padded": workload.num_reqs_padded,
        "active_blocks": workload.active_blocks,
        "block_size": workload.block_size,
        "sliding_window_groups": workload.sliding_window_groups,
        "sliding_window_reach": workload.sliding_window_reach,
    }


def unsupported_reason(binding, dtype):
    workload = _workload(binding)
    if dtype not in DTYPES:
        return f"gather_block_tables workloads are INT32 only, got {dtype}"
    if native() is None:
        return f"vLLM native baseline unavailable: {NATIVE_UNAVAILABLE_REASON}"
    if _uses_sliding_window(workload) and not _NATIVE_SUPPORTS_SLIDING_WINDOW:
        return (
            "installed vLLM BlockTables.gather_block_tables has no "
            "sliding-window num_computed_tokens support"
        )
    return None


def grid():
    """One binding per pinned serving workload."""
    return [workload._asdict() for workload in WORKLOADS]


def key_shape(binding):
    return shape_detail(_workload(binding))["baseline_key"]


def make_inputs(workload, dtype=DTYPES[0], device="cuda"):
    """Build pinned-workload operator arguments (11 positional args)."""
    workload = _workload(workload)
    if dtype != DTYPES[0]:
        raise ValueError("gather_block_tables workloads are INT32 only")
    device = torch.device(device)
    widths = [workload.max_num_blocks] * workload.num_groups
    sources = []
    outputs = []
    for group_idx, width in enumerate(widths):
        base = torch.arange(
            workload.max_num_reqs * width, dtype=torch.int32, device=device
        ).reshape(workload.max_num_reqs, width)
        sources.append(base + group_idx * 10_000_000)
        outputs.append(
            torch.full(
                (workload.max_num_reqs, width),
                -1,
                dtype=torch.int32,
                device=device,
            )
        )
    src_ptrs = torch.tensor(
        [tensor.data_ptr() for tensor in sources],
        dtype=torch.uint64,
        device=device,
    )
    dst_ptrs = torch.tensor(
        [tensor.data_ptr() for tensor in outputs],
        dtype=torch.uint64,
        device=device,
    )
    strides = torch.tensor(
        [tensor.stride(0) for tensor in sources],
        dtype=torch.int64,
        device=device,
    )
    blocks = torch.full(
        (workload.num_groups, workload.max_num_reqs),
        min(workload.active_blocks, workload.max_num_blocks),
        dtype=torch.int32,
        device=device,
    )
    generator = torch.Generator(device="cpu")
    generator.manual_seed(workload.seed)
    idx = torch.randperm(workload.max_num_reqs, generator=generator)[
        : workload.num_reqs
    ].to(dtype=torch.int32, device=device)
    reach = torch.tensor(_reach_values(workload), dtype=torch.int32, device=device)
    sizes = torch.full(
        (workload.num_groups,),
        workload.block_size,
        dtype=torch.int32,
        device=device,
    )
    if _uses_sliding_window(workload):
        computed_len = min(workload.active_blocks, workload.max_num_blocks) * (
            workload.block_size
        )
        computed = torch.full(
            (workload.max_num_reqs,),
            computed_len,
            dtype=torch.int32,
            device=device,
        )
    else:
        computed = None
    keepalive = (tuple(sources), tuple(outputs))
    return (
        idx,
        src_ptrs,
        dst_ptrs,
        strides,
        blocks,
        workload.num_reqs_padded,
        reach,
        sizes,
        computed,
        workload.max_num_blocks,
        keepalive,
    )


def build_inputs(binding, dtype, device):
    """Side-effect-free constructor for the baseline collector."""
    return make_inputs(_workload(binding), dtype, device), {}


def make_case(case_args, device="cuda"):
    """Build a functional-test case: (args, sources, outputs)."""
    (
        widths,
        max_reqs,
        idx_mapping,
        num_blocks,
        num_reqs_padded,
        sliding_window_reach,
        block_sizes,
        num_computed_tokens,
        idx_dtype,
    ) = case_args
    device = torch.device(device)
    sources = []
    outputs = []
    for group_idx, width in enumerate(widths):
        base = torch.arange(max_reqs * width, dtype=torch.int32, device=device).reshape(
            max_reqs, width
        )
        sources.append(base + group_idx * 1000)
        outputs.append(
            torch.full(
                (max_reqs, width),
                -77,
                dtype=torch.int32,
                device=device,
            )
        )
    src_ptrs = torch.tensor(
        [tensor.data_ptr() for tensor in sources],
        dtype=torch.uint64,
        device=device,
    )
    dst_ptrs = torch.tensor(
        [tensor.data_ptr() for tensor in outputs],
        dtype=torch.uint64,
        device=device,
    )
    strides = torch.tensor(
        [tensor.stride(0) for tensor in sources],
        dtype=torch.int64,
        device=device,
    )
    if widths:
        blocks = torch.tensor(num_blocks, dtype=torch.int32, device=device)
    else:
        blocks = torch.zeros((0, max_reqs), dtype=torch.int32, device=device)
    idx = torch.tensor(idx_mapping, dtype=idx_dtype, device=device)
    reach = torch.tensor(sliding_window_reach, dtype=torch.int32, device=device)
    sizes = torch.tensor(block_sizes, dtype=torch.int32, device=device)
    computed = (
        None
        if num_computed_tokens is None
        else torch.tensor(num_computed_tokens, dtype=torch.int32, device=device)
    )
    args = (
        idx,
        src_ptrs,
        dst_ptrs,
        strides,
        blocks,
        num_reqs_padded,
        reach,
        sizes,
        computed,
        max(widths, default=0),
    )
    return args, sources, outputs


def torch_reference(args, sources, outputs):
    """Torch composition of gather_block_tables for all backends."""
    idx_mapping, _, _, _, blocks, num_reqs_padded, reach, block_sizes, computed, _ = (
        args
    )
    idx_cpu = idx_mapping.cpu()
    blocks_cpu = blocks.cpu()
    reach_cpu = reach.cpu()
    sizes_cpu = block_sizes.cpu()
    computed_cpu = None if computed is None else computed.cpu()
    expected = [tensor.cpu().clone() for tensor in outputs]
    num_reqs = idx_cpu.numel()
    for group_idx, source in enumerate(sources):
        src_cpu = source.cpu()
        out = expected[group_idx]
        for batch_idx in range(num_reqs_padded):
            if batch_idx >= num_reqs:
                out[batch_idx].zero_()
                continue
            req_idx = int(idx_cpu[batch_idx])
            num_row_blocks = int(blocks_cpu[group_idx, req_idx])
            if num_row_blocks <= 0:
                continue
            num_null = 0
            if computed_cpu is not None and int(reach_cpu[group_idx]) > 0:
                num_null = max(
                    int(computed_cpu[req_idx]) - int(reach_cpu[group_idx]), 0
                ) // int(sizes_cpu[group_idx])
            row = src_cpu[req_idx, :num_row_blocks].clone()
            nulled = min(num_null, num_row_blocks)
            if nulled:
                row[:nulled] = 0
            out[batch_idx, :num_row_blocks] = row
    return expected


def config(binding, dtype):
    """Static JSON identity for the collected row."""
    workload = _workload(binding)
    sliding = _uses_sliding_window(workload)
    table_shape = [workload.max_num_reqs, workload.max_num_blocks]
    inputs = {
        "idx_mapping": {
            "shape": [workload.num_reqs],
            "dtype": "torch.int32",
            "source": "deterministic randperm slice",
        },
        "src_block_table_ptrs": {
            "shape": [workload.num_groups],
            "dtype": "torch.uint64",
        },
        "dst_block_table_ptrs": {
            "shape": [workload.num_groups],
            "dtype": "torch.uint64",
        },
        "block_table_strides": {
            "shape": [workload.num_groups],
            "dtype": "torch.int64",
            "values": [workload.max_num_blocks] * workload.num_groups,
        },
        "num_blocks": {
            "shape": [workload.num_groups, workload.max_num_reqs],
            "dtype": "torch.int32",
            "active_blocks": min(workload.active_blocks, workload.max_num_blocks),
        },
        "num_reqs_padded": {"scalar": workload.num_reqs_padded},
        "sliding_window_reach": {
            "shape": [workload.num_groups],
            "dtype": "torch.int32",
            "values": _reach_values(workload),
        },
        "block_sizes": {
            "shape": [workload.num_groups],
            "dtype": "torch.int32",
            "values": [workload.block_size] * workload.num_groups,
        },
        "num_computed_tokens": (
            {
                "shape": [workload.max_num_reqs],
                "dtype": "torch.int32",
                "value": min(workload.active_blocks, workload.max_num_blocks)
                * workload.block_size,
            }
            if sliding
            else {"scalar": None}
        ),
        "max_num_blocks_hint": {"scalar": workload.max_num_blocks},
    }
    outputs = {}
    for group_idx in range(workload.num_groups):
        inputs[f"src_block_table_{group_idx}"] = {
            "shape": table_shape,
            "dtype": "torch.int32",
        }
        inputs[f"dst_block_table_{group_idx}"] = {
            "shape": table_shape,
            "dtype": "torch.int32",
            "inplace": True,
        }
        outputs[f"dst_block_table_{group_idx}"] = {
            "shape": table_shape,
            "dtype": "torch.int32",
            "inplace": True,
        }
    return {
        "inputs": inputs,
        "outputs": outputs,
        "dims": {
            "num_groups": workload.num_groups,
            "max_num_reqs": workload.max_num_reqs,
            "max_num_blocks": workload.max_num_blocks,
            "num_reqs": workload.num_reqs,
            "num_reqs_padded": workload.num_reqs_padded,
            "active_blocks": workload.active_blocks,
            "block_size": workload.block_size,
            "sliding_window_groups": workload.sliding_window_groups,
            "sliding_window_reach": workload.sliding_window_reach,
        },
        "mutation": list(outputs),
        "host_work": (
            "native BlockTables.gather_block_tables dirty-row/out bookkeeping "
            "+ Triton kernel launch"
        ),
    }
