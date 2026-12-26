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
"""Pinned gather_and_maybe_dequant_cache workloads and vLLM-native resolution.

The public vLLM entry is ``vllm._custom_ops.gather_and_maybe_dequant_cache``,
which delegates to the compiled ``torch.ops._C_cache_ops`` kernel.  The
operator gathers paged MLA KV-cache rows into a contiguous output workspace
and optionally dequantizes FP8 E4M3/E5M2 cache bytes with a scalar storage
scale.

This module owns the pinned workload grid used by the benchmark and baseline
collector, deterministic input constructors, the torch reference used by the
functional tests, and exact vLLM-native resolution.  A binding fixes the
batch size, per-request length, block size, entry size, KV-cache dtype, and an
optional block-aligned ``seq_starts`` offset.
"""

import math
from functools import lru_cache
from importlib import metadata
from typing import NamedTuple, Optional

import torch

OP_NAME = "gather_and_maybe_dequant_cache"
DTYPES = [torch.bfloat16]
IS_INPLACE = True
AUTO_KV_CACHE_DTYPES = ("auto", "float16", "bfloat16")
# The destination tensor is positional argument 1; all other inputs are read-only.
MUTATED_INPUTS = (1,)
# Repeating the same gather overwrites identical destination bytes and never
# reads the previous destination contents.
IDEMPOTENT_MUTATION = True

NATIVE_MODULE = "vllm._custom_ops"
NATIVE_NAME = "gather_and_maybe_dequant_cache"
NATIVE_HOST_LAYER = f"{NATIVE_MODULE}.{NATIVE_NAME}"
NATIVE_UNAVAILABLE_REASON = None
NATIVE_ARTIFACT = None


class Workload(NamedTuple):
    name: str
    scenario: str
    batch_size: int
    seq_len: int
    block_size: int
    entry_size: int
    kv_cache_dtype: str
    seq_starts: Optional[int] = None

    @property
    def num_tokens(self):
        return self.batch_size * self.seq_len

    @property
    def block_table_width(self):
        offset = self.seq_starts if self.seq_starts is not None else 0
        return math.ceil((offset + self.seq_len) / self.block_size)

    @property
    def num_blocks(self):
        return self.batch_size * self.block_table_width


def _make_workload(scenario, spec):
    batch_size, seq_len, block_size, entry_size, kv_cache_dtype = spec[:5]
    seq_starts = spec[5] if len(spec) == 6 else None
    name = f"b{batch_size}_s{seq_len}_blk{block_size}_d{entry_size}_{kv_cache_dtype}"
    if seq_starts is not None:
        name += f"_start{seq_starts}"
    return Workload(
        name,
        scenario,
        batch_size,
        seq_len,
        block_size,
        entry_size,
        kv_cache_dtype,
        seq_starts,
    )


# (batch_size, seq_len, block_size, entry_size, kv_cache_dtype[, seq_starts])
CORE_SPECS = (
    (1, 1024, 64, 576, "fp8"),
    (8, 512, 16, 576, "fp8"),
    (16, 1024, 16, 576, "fp8"),
    (32, 512, 16, 576, "fp8"),
    (64, 256, 16, 576, "fp8"),
    (8, 4096, 16, 576, "fp8"),
    (16, 1024, 16, 576, "auto"),
    (16, 1024, 16, 512, "fp8"),
    (16, 1024, 16, 320, "fp8"),
    (16, 1024, 16, 576, "fp8", 64),
)

_EXTENDED_SPEC_GROUPS = (
    (
        "decode",
        (
            (1, 1, 16, 576, "fp8"),
            (8, 16, 16, 576, "fp8"),
            (32, 32, 16, 576, "fp8"),
            (64, 64, 16, 576, "fp8"),
            (128, 128, 16, 576, "fp8"),
            (256, 64, 16, 576, "fp8"),
            (512, 32, 16, 576, "fp8"),
            (256, 128, 16, 576, "fp8"),
        ),
    ),
    (
        "boundary",
        (
            (1, 4095, 16, 576, "fp8"),
            (1, 4097, 16, 576, "fp8"),
            (8, 1024, 16, 576, "fp8"),
            (8, 1025, 16, 576, "fp8"),
            (1, 16385, 16, 576, "fp8"),
            (1, 32769, 16, 576, "fp8"),
            (1, 65537, 16, 576, "fp8"),
        ),
    ),
    (
        "prefill",
        (
            (4, 4096, 16, 576, "fp8"),
            (8, 8192, 16, 576, "fp8"),
            (16, 8192, 16, 576, "fp8"),
            (32, 2048, 16, 576, "fp8"),
            (64, 1024, 16, 576, "fp8"),
            (128, 512, 16, 576, "fp8"),
        ),
    ),
    (
        "block",
        (
            (16, 1024, 32, 576, "fp8"),
            (16, 1024, 64, 576, "fp8"),
            (16, 1024, 128, 576, "fp8"),
            (16, 1024, 256, 576, "fp8"),
        ),
    ),
    (
        "tail",
        (
            (8, 4096, 16, 320, "fp8"),
            (8, 4096, 16, 512, "fp8"),
            (64, 256, 16, 320, "fp8"),
            (64, 256, 16, 512, "fp8"),
        ),
    ),
    (
        "dtype",
        (
            (16, 1024, 16, 576, "fp8_e5m2"),
            (8, 4096, 16, 576, "fp8_e5m2"),
            (16, 1024, 16, 320, "fp8_e5m2"),
            (16, 1024, 16, 512, "auto"),
            (16, 1024, 16, 320, "auto"),
            (8, 4096, 16, 576, "auto"),
        ),
    ),
    (
        "starts",
        (
            (16, 1024, 16, 576, "fp8", 16),
            (16, 1024, 16, 576, "fp8", 128),
            (32, 512, 16, 576, "fp8", 256),
            (8, 512, 64, 576, "fp8", 64),
            (8, 4096, 16, 576, "fp8", 128),
            (16, 1024, 16, 576, "auto", 64),
            (16, 1024, 16, 320, "fp8", 16),
            (16, 1024, 16, 512, "fp8", 16),
        ),
    ),
)

CORE_WORKLOADS = tuple(_make_workload("core", spec) for spec in CORE_SPECS)
EXTENDED_WORKLOADS = tuple(
    _make_workload(scenario, spec)
    for scenario, specs in _EXTENDED_SPEC_GROUPS
    for spec in specs
)
WORKLOADS = CORE_WORKLOADS + EXTENDED_WORKLOADS
PERF_CASES = {workload.name: workload for workload in WORKLOADS}


def _workload(binding):
    if isinstance(binding, Workload):
        return binding
    if isinstance(binding, str):
        binding = {"case": binding}
    if not isinstance(binding, dict):
        raise ValueError(
            f"outside the pinned gather_and_maybe_dequant_cache grid: {binding}"
        )
    name = binding.get("name", binding.get("case"))
    workload = PERF_CASES.get(name)
    if workload is None:
        raise ValueError(
            f"outside the pinned gather_and_maybe_dequant_cache grid: {binding}"
        )
    fields = {key: value for key, value in binding.items() if key != "case"}
    if fields and fields != {"name": name}:
        try:
            matches = Workload(**fields) == workload
        except TypeError:
            matches = False
        if not matches:
            raise ValueError(
                f"outside the pinned gather_and_maybe_dequant_cache grid: {binding}"
            )
    return workload


@lru_cache(maxsize=1)
def native():
    """Resolve vLLM's compiled gather_and_maybe_dequant_cache callable."""
    global NATIVE_UNAVAILABLE_REASON, NATIVE_ARTIFACT
    try:
        from vllm import _custom_ops as vllm_ops

        wrapper = getattr(vllm_ops, NATIVE_NAME)
        getattr(torch.ops._C_cache_ops, OP_NAME)
    except Exception as exc:  # noqa: BLE001 - reported, never raised
        NATIVE_UNAVAILABLE_REASON = (
            f"{NATIVE_MODULE}.{NATIVE_NAME}: {type(exc).__name__}: {exc}"
        )
        NATIVE_ARTIFACT = None
        return None
    if not callable(wrapper):
        NATIVE_UNAVAILABLE_REASON = (
            f"{NATIVE_MODULE}.{NATIVE_NAME} is not callable "
            f"({type(wrapper).__name__})"
        )
        NATIVE_ARTIFACT = None
        return None

    NATIVE_UNAVAILABLE_REASON = None
    NATIVE_ARTIFACT = {"resolved_api": f"{NATIVE_MODULE}.{NATIVE_NAME}"}
    try:
        NATIVE_ARTIFACT["vllm_version"] = metadata.version("vllm")
    except Exception as exc:  # noqa: BLE001 - provenance is best effort
        NATIVE_ARTIFACT["version_error"] = f"{type(exc).__name__}: {exc}"
    return wrapper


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
                f"{NATIVE_MODULE}.{NATIVE_NAME}: native requires CUDA device, "
                f"got {target}"
            )
        return None
    op = native()
    if op is None:
        return None
    try:
        src = torch.zeros((1, 1, 320), dtype=torch.float32, device=target)
        dst = torch.empty((1, 320), dtype=torch.float32, device=target)
        block_table = torch.zeros((1, 1), dtype=torch.int32, device=target)
        cu_seq_lens = torch.tensor([0, 1], dtype=torch.int32, device=target)
        token_to_seq = torch.zeros(1, dtype=torch.int32, device=target)
        scale = torch.ones((), dtype=torch.float32, device=target)
        op(
            src,
            dst,
            block_table,
            cu_seq_lens,
            token_to_seq,
            1,
            "auto",
            scale,
            None,
        )
        torch.cuda.synchronize()
    except Exception as exc:  # noqa: BLE001 - a failed probe reports native unavailable
        NATIVE_UNAVAILABLE_REASON = (
            f"{NATIVE_MODULE}.{NATIVE_NAME}: native probe failed: "
            f"{type(exc).__name__}: {exc}"
        )
        return None
    NATIVE_UNAVAILABLE_REASON = None
    return op


def shape_detail(workload):
    workload = _workload(workload)
    return {
        "baseline_key": f"{workload.scenario}-{workload.name}",
        "scenario": workload.scenario,
        "workload": workload.name,
        "batch_size": workload.batch_size,
        "seq_len": workload.seq_len,
        "num_tokens": workload.num_tokens,
        "block_size": workload.block_size,
        "entry_size": workload.entry_size,
        "kv_cache_dtype": workload.kv_cache_dtype,
        "seq_starts": workload.seq_starts,
        "block_table_width": workload.block_table_width,
        "num_blocks": workload.num_blocks,
    }


def grid():
    """One binding per pinned benchmark workload."""
    return [workload._asdict() for workload in WORKLOADS]


def key_shape(binding):
    return shape_detail(binding)["baseline_key"]


def build_inputs(binding, dtype, device):
    """Side-effect-free constructor for the baseline collector."""
    inputs = make_inputs(_workload(binding), dtype, device)
    args = inputs[:6]
    kwargs = {
        "kv_cache_dtype": inputs[6],
        "scale": inputs[7],
        "seq_starts": inputs[8],
    }
    return args, kwargs


def make_inputs(workload, dtype=DTYPES[0], device="cuda"):
    """Build pinned-workload operator arguments (9 positional arguments)."""
    workload = _workload(workload)
    if dtype not in DTYPES:
        raise ValueError(
            "gather_and_maybe_dequant_cache workloads are BF16 only, " f"got {dtype}"
        )
    device = torch.device(device)
    generator = torch.Generator(device=device).manual_seed(0)
    src_shape = (
        workload.num_blocks,
        workload.block_size,
        workload.entry_size,
    )
    if workload.kv_cache_dtype in AUTO_KV_CACHE_DTYPES:
        src_cache = torch.randn(
            src_shape, dtype=dtype, device=device, generator=generator
        )
    else:
        values = torch.randn(
            src_shape, dtype=torch.float16, device=device, generator=generator
        )
        if workload.kv_cache_dtype == "fp8_e5m2":
            values = values.clamp(-50000.0, 50000.0).to(torch.float8_e5m2)
        else:
            values = values.to(torch.float8_e4m3fn)
        src_cache = values.view(torch.uint8)
    block_table = torch.arange(
        workload.num_blocks, dtype=torch.int32, device=device
    ).view(workload.batch_size, workload.block_table_width)
    cu_seq_lens = torch.arange(
        0,
        (workload.batch_size + 1) * workload.seq_len,
        workload.seq_len,
        dtype=torch.int32,
        device=device,
    )
    token_to_seq = torch.zeros(workload.num_tokens, dtype=torch.int32, device=device)
    seq_starts = None
    if workload.seq_starts is not None:
        seq_starts = torch.full(
            (workload.batch_size,),
            workload.seq_starts,
            dtype=torch.int32,
            device=device,
        )
    dst = torch.empty(
        (workload.num_tokens, workload.entry_size),
        dtype=dtype,
        device=device,
    )
    scale = torch.tensor(0.05, dtype=torch.float32, device=device)
    return (
        src_cache,
        dst,
        block_table,
        cu_seq_lens,
        token_to_seq,
        workload.num_tokens,
        workload.kv_cache_dtype,
        scale,
        seq_starts,
    )


def make_case(
    dtype,
    kv_cache_dtype,
    entry_size,
    block_size,
    seq_lens,
    seed=0,
    starts=None,
    extra_width=1,
    device="cuda",
):
    """Build arbitrary functional-test inputs without constructing ``dst``."""
    device = torch.device(device)
    batch_size = len(seq_lens)
    lengths = torch.tensor(seq_lens, dtype=torch.int32, device=device)
    cu_seq_lens = torch.zeros(batch_size + 1, dtype=torch.int32, device=device)
    cu_seq_lens[1:] = torch.cumsum(lengths, dim=0)
    max_first = max(starts) // block_size if starts else 0
    max_blocks = (max(seq_lens) + block_size - 1) // block_size
    width = max_first + max_blocks + extra_width
    num_blocks = batch_size * width + 5
    generator = torch.Generator(device=device).manual_seed(seed)
    shape = (num_blocks, block_size, entry_size)
    if kv_cache_dtype in AUTO_KV_CACHE_DTYPES:
        src_cache = torch.randn(shape, dtype=dtype, device=device, generator=generator)
    else:
        values = torch.randn(
            shape, dtype=torch.float16, device=device, generator=generator
        )
        if kv_cache_dtype == "fp8_e5m2":
            values = values.clamp(-50000.0, 50000.0)
            src_cache = values.to(torch.float8_e5m2).view(torch.uint8)
        else:
            src_cache = values.to(torch.float8_e4m3fn).view(torch.uint8)
    perm = torch.randperm(num_blocks, device=device, generator=generator)
    block_table = perm[: batch_size * width].view(batch_size, width).to(torch.int32)
    if starts is not None:
        seq_starts = torch.tensor(starts, dtype=torch.int32, device=device)
    else:
        seq_starts = None
    token_to_seq = torch.repeat_interleave(
        torch.arange(batch_size, dtype=torch.int32, device=device), lengths
    )
    scale = torch.tensor(0.037, dtype=torch.float32, device=device)
    return src_cache, block_table, cu_seq_lens, token_to_seq, scale, seq_starts


def torch_reference(
    src_cache,
    dst_init,
    block_table,
    cu_seq_lens,
    num_tokens,
    kv_cache_dtype,
    scale,
    seq_starts=None,
):
    """Reference for the current upstream page-task mapping semantics."""
    out = dst_init.clone()
    block_size = src_cache.size(1)
    num_blocks = src_cache.size(0)
    cu = cu_seq_lens.cpu().tolist()
    starts = seq_starts.cpu().tolist() if seq_starts is not None else None
    num_reqs = len(cu) - 1
    for rid in range(num_reqs):
        output_begin = min(cu[rid], num_tokens)
        output_end = min(cu[rid + 1], num_tokens)
        seq_len = max(output_end - output_begin, 0)
        if seq_len == 0:
            continue
        source_begin = starts[rid] if starts is not None else 0
        offsets = torch.arange(seq_len, dtype=torch.int32, device=src_cache.device)
        positions = source_begin + offsets
        logical_blocks = positions // block_size
        valid = logical_blocks < block_table.size(1)
        if not bool(valid.any()):
            continue
        rows = offsets[valid]
        logical = logical_blocks[valid].to(torch.int64)
        physical = block_table[rid, logical].to(torch.int64)
        in_cache = (physical >= 0) & (physical < num_blocks)
        rows = rows[in_cache]
        physical = physical[in_cache]
        if rows.numel() == 0:
            continue
        in_page = (source_begin + rows) % block_size
        values = src_cache[physical, in_page.to(torch.int64)]
        if kv_cache_dtype not in AUTO_KV_CACHE_DTYPES:
            fp8_dtype = (
                torch.float8_e5m2
                if kv_cache_dtype == "fp8_e5m2"
                else torch.float8_e4m3fn
            )
            values = values.view(fp8_dtype).to(torch.float32) * scale
        values = values.to(out.dtype)
        out[output_begin + rows.to(torch.int64)] = values
    return out


def config(binding, dtype):
    """Static JSON identity for the collected row."""
    workload = _workload(binding)
    source_dtype = (
        str(dtype) if workload.kv_cache_dtype in AUTO_KV_CACHE_DTYPES else "torch.uint8"
    )
    seq_starts = (
        {"scalar": None}
        if workload.seq_starts is None
        else {
            "shape": [workload.batch_size],
            "dtype": "torch.int32",
            "value": workload.seq_starts,
        }
    )
    return {
        "inputs": {
            "src_cache": {
                "shape": [
                    workload.num_blocks,
                    workload.block_size,
                    workload.entry_size,
                ],
                "dtype": source_dtype,
            },
            "block_table": {
                "shape": [workload.batch_size, workload.block_table_width],
                "dtype": "torch.int32",
            },
            "cu_seq_lens": {
                "shape": [workload.batch_size + 1],
                "dtype": "torch.int32",
            },
            "token_to_seq": {
                "shape": [workload.num_tokens],
                "dtype": "torch.int32",
            },
            "num_tokens": {"scalar": workload.num_tokens},
            "kv_cache_dtype": {"scalar": workload.kv_cache_dtype},
            "scale": {"scalar": 0.05},
            "seq_starts": seq_starts,
        },
        "outputs": {
            "dst": {
                "shape": [workload.num_tokens, workload.entry_size],
                "dtype": str(dtype),
                "inplace": True,
            }
        },
        "dims": {
            "batch_size": workload.batch_size,
            "seq_len": workload.seq_len,
            "block_size": workload.block_size,
            "entry_size": workload.entry_size,
            "num_tokens": workload.num_tokens,
            "num_blocks": workload.num_blocks,
            "block_table_width": workload.block_table_width,
            "seq_starts": workload.seq_starts,
        },
        "mutation": ["dst"],
        "host_work": "native gather_and_maybe_dequant_cache kernel launch",
    }
