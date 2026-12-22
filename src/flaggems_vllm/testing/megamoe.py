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

"""Standalone multi-rank MegaMoE test support for NVIDIA and MThreads."""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import re
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch


class StandaloneNvshmem:
    """Own process-level NVSHMEM resources for tests and benchmarks."""

    def __init__(self):
        from triton.experimental.tle.raw.nvshmem.utils import (
            init_nvshmem_by_torch_pg,
            init_torch_distributed,
            load_common_host,
        )

        self.group = init_torch_distributed()
        self.rank = self.group.rank()
        self.world_size = self.group.size()
        self.device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
        self.common = load_common_host()
        init_nvshmem_by_torch_pg(self.common, self.group)
        self.library = self.common.library
        self.library.nvshmem_malloc.argtypes = [ctypes.c_size_t]
        self.library.nvshmem_malloc.restype = ctypes.c_void_p
        self.library.nvshmem_free.argtypes = [ctypes.c_void_p]
        self.library.nvshmem_free.restype = None
        self.library.nvshmem_ptr.argtypes = [ctypes.c_void_p, ctypes.c_int]
        self.library.nvshmem_ptr.restype = ctypes.c_void_p
        self.library.nvshmemx_barrier_all_on_stream.argtypes = [ctypes.c_void_p]
        self.library.nvshmemx_barrier_all_on_stream.restype = None

        self._allocations: list[int] = []
        self._closed = False
        self._timing_events = None
        self._timing_barriers = 0

    def malloc(self, nbytes: int) -> int:
        pointer = self.library.nvshmem_malloc(nbytes)
        if not pointer:
            raise MemoryError(f"NVSHMEM allocation failed for {nbytes} bytes")
        address = int(pointer)
        self._allocations.append(address)
        return address

    def peer_addresses(self, pointer: int) -> tuple[int, ...]:
        addresses = []
        for peer in range(self.world_size):
            address = (
                pointer
                if peer == self.rank
                else self.library.nvshmem_ptr(ctypes.c_void_p(pointer), peer)
            )
            if not address:
                raise RuntimeError(f"rank {peer} is not directly addressable")
            addresses.append(int(address))
        return tuple(addresses)

    def peer_table(self, pointer: int) -> torch.Tensor:
        return torch.tensor(
            self.peer_addresses(pointer), dtype=torch.int64, device=self.device
        )

    def barrier_all_on_stream(self, stream: torch.cuda.Stream) -> None:
        if self._timing_events is not None and self._timing_barriers == 1:
            self._timing_events[1].record(stream)
        self.library.nvshmemx_barrier_all_on_stream(ctypes.c_void_p(stream.cuda_stream))
        if self._timing_events is not None and self._timing_barriers == 0:
            self._timing_events[0].record(stream)
        if self._timing_events is not None:
            self._timing_barriers += 1

    def arm_kernel_timing(self) -> None:
        assert self._timing_events is None
        self._timing_events = (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
        self._timing_barriers = 0

    def finish_kernel_timing(self) -> float:
        assert self._timing_events is not None and self._timing_barriers == 2
        start, end = self._timing_events
        end.synchronize()
        elapsed_us = start.elapsed_time(end) * 1e3
        self._timing_events = None
        self._timing_barriers = 0
        return elapsed_us

    def close(self) -> None:
        if self._closed:
            return
        stream = torch.cuda.current_stream(self.device)
        self.barrier_all_on_stream(stream)
        stream.synchronize()
        for pointer in reversed(self._allocations):
            self.library.nvshmem_free(ctypes.c_void_p(pointer))
        self._allocations.clear()
        torch.distributed.barrier(group=self.group)
        result = self.common.nvshmem_finalize_from_torch_distributed()
        assert result == 0
        torch.distributed.destroy_process_group()
        self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()


def interleave_l1_gate_up_rows(weight: torch.Tensor) -> torch.Tensor:
    """Pack logical ``[gate, up]`` rows into the kernel's 8-row interleave."""

    experts, rows, hidden = weight.shape
    half = rows // 2
    gate = weight[:, :half].reshape(experts, half // 8, 8, hidden)
    up = weight[:, half:].reshape(experts, half // 8, 8, hidden)
    return torch.stack((gate, up), dim=2).reshape(experts, rows, hidden).contiguous()


def pool_tokens(topk_all, config) -> int:
    """Compute the padded receive-pool capacity required by a route plan."""

    experts_per_rank = config.num_experts // config.num_ranks
    counts = [
        [[0] * config.num_ranks for _ in range(experts_per_rank)]
        for _ in range(config.num_ranks)
    ]
    for source_rank, experts in enumerate(
        topk_all.reshape(config.num_ranks, -1).tolist()
    ):
        for expert in experts:
            if expert < 0:
                continue
            counts[expert // experts_per_rank][expert % experts_per_rank][
                source_rank
            ] += 1
    peak_recv = max(
        count
        for rank_counts in counts
        for expert_counts in rank_counts
        for count in expert_counts
    )
    if peak_recv > config.max_recv:
        raise ValueError(
            f"max_recv={config.max_recv} is smaller than the observed "
            f"per-source expert load {peak_recv}"
        )
    blocks_per_rank = [
        sum((sum(expert) + 127) // 128 for expert in rank_counts)
        for rank_counts in counts
    ]
    return max(max(blocks_per_rank) * 128, 128)


def make_context(config, runtime: StandaloneNvshmem, pool_size: int):
    """Allocate the caller-owned context used by a standalone invocation."""

    from flaggems_vllm.runtime.backend._nvidia.hopper.mega.megamoe.api import (
        MegaMoEContext,
    )

    device = runtime.device
    world_size = runtime.world_size
    experts_per_rank = config.num_experts // world_size
    scale_columns = config.hidden // 128
    n_l1_tiles = config.intermediate // 64
    num_sms = torch.cuda.get_device_properties(device).multi_processor_count

    pointers = (
        runtime.malloc(config.tokens * config.hidden),
        runtime.malloc(config.tokens * scale_columns * 4),
        runtime.malloc(config.tokens * config.topk * 4),
        runtime.malloc(experts_per_rank * world_size * config.max_recv * 4),
        runtime.malloc(world_size * experts_per_rank * 8),
        runtime.malloc(experts_per_rank * 8),
        runtime.malloc(config.topk * config.tokens * config.hidden * 2),
        runtime.malloc(16 * 4),
        runtime.malloc(pool_size * 3 * 4),
    )
    tables = tuple(runtime.peer_table(pointer) for pointer in pointers)

    def local(*shape, dtype):
        return torch.empty(shape, dtype=dtype, device=device)

    return MegaMoEContext(
        rank=runtime.rank,
        world_size=world_size,
        num_sms=num_sms,
        num_experts=config.num_experts,
        hidden_size=config.hidden,
        intermediate_size=config.intermediate,
        max_tokens=config.tokens,
        max_topk=config.topk,
        max_recv=config.max_recv,
        pool_tokens=pool_size,
        token_ptrs=tables[0],
        scale_ptrs=tables[1],
        route_weight_ptrs=tables[2],
        queue_ptrs=tables[3],
        recv_count_ptrs=tables[4],
        recv_sum_ptrs=tables[5],
        combine_ptrs=tables[6],
        signal_ptrs=tables[7],
        metadata_ptrs=tables[8],
        combine_local=pointers[6],
        token_peer_ptrs=runtime.peer_addresses(pointers[0]),
        expert_send_count=local(config.num_experts, dtype=torch.int64),
        l1_arrival_count=local(pool_size // 128, dtype=torch.int32),
        l2_arrival_mask=local(pool_size // 128, dtype=torch.int64),
        global_counters=local(8, dtype=torch.int32),
        metadata_ready=local(num_sms, dtype=torch.int32),
        l1_tokens=local(pool_size, config.hidden, dtype=torch.float8_e4m3fn),
        l1_scales=local(scale_columns * pool_size, dtype=torch.float32),
        l1_weights=local(pool_size, dtype=torch.float32),
        l2_activations=local(pool_size, config.intermediate, dtype=torch.float8_e4m3fn),
        l2_scales=local(n_l1_tiles * pool_size, dtype=torch.float32),
        barrier_all_on_stream=runtime.barrier_all_on_stream,
    )


def configure_descriptor_allocator(device: torch.device) -> None:
    """Install the descriptor workspace allocator used by standalone workers."""

    import triton

    def allocate(size: int, alignment: int, stream):
        return torch.empty(size, dtype=torch.int8, device=device)

    triton.set_allocator(allocate)


__all__ = [
    "StandaloneNvshmem",
    "configure_descriptor_allocator",
    "interleave_l1_gate_up_rows",
    "make_context",
    "pool_tokens",
    "MtshmemRuntime",
    "MusaIpcRuntime",
    "MtsVllmBaseline",
]


class _IpcHandle(ctypes.Structure):
    _fields_ = [("reserved", ctypes.c_byte * 64)]


class MusaIpcRuntime:
    """Single-node benchmark allocator using public MUSA IPC and Gloo."""

    def __init__(self, lib, rank, world, device):
        import torch.distributed as dist

        self.lib = lib
        self.rank = rank
        self.world = world
        self.device = torch.device("musa", device)
        self.local = []
        self.remote = []
        dist.init_process_group("gloo")
        self.barrier = dist.barrier

    def _call(self, name, *args):
        error = getattr(self.lib, name)(*args)
        if error:
            raise RuntimeError(f"{name} failed with MUSA status {error}")

    def allocate(self, shape, dtype):
        from math import prod

        import torch.distributed as dist

        nbytes = prod(shape) * torch.empty((), dtype=dtype).element_size()
        address = ctypes.c_void_p()
        self._call("musaMalloc", ctypes.byref(address), ctypes.c_size_t(nbytes))
        self.local.append(address)
        handle = _IpcHandle()
        self._call("musaIpcGetMemHandle", ctypes.byref(handle), address)
        handles = [None] * self.world
        dist.all_gather_object(handles, bytes(handle))
        pointers = []
        for peer, raw in enumerate(handles):
            if peer == self.rank:
                pointers.append(address.value)
            else:
                ptr = ctypes.c_void_p()
                self._call(
                    "musaIpcOpenMemHandle",
                    ctypes.byref(ptr),
                    _IpcHandle.from_buffer_copy(raw),
                    1,
                )
                self.remote.append(ptr)
                pointers.append(ptr.value)
        storage = torch._C._construct_storage_from_data_pointer(
            address.value, self.device, nbytes
        )
        tensor = torch.empty(0, dtype=dtype, device=self.device).set_(storage, 0, shape)
        return tensor, torch.tensor(pointers, dtype=torch.int64, device=self.device)

    def close(self):
        torch.musa.synchronize()
        self.barrier()
        for ptr in self.remote:
            self._call("musaIpcCloseMemHandle", ptr)
        self.barrier()
        for ptr in self.local:
            self._call("musaFree", ptr)
        torch.distributed.destroy_process_group()


class MtshmemRuntime:
    """Own symmetric allocations for a rank initialized by the MT-SHMEM shim."""

    def __init__(self, lib: ctypes.CDLL, rank: int, world: int, device: int) -> None:
        import torch

        self.torch = torch
        self.lib = lib
        self.rank = rank
        self.world = world
        self.device = torch.device("musa", device)
        self.allocations = []
        self.views = []
        self._configure_api()
        self.opened = True

    def close(self) -> None:
        """Synchronize, free allocations collectively and finalize explicitly."""
        if not self.opened:
            return
        self.torch.musa.synchronize()
        self.barrier()
        self.views.clear()
        for address in reversed(self.allocations):
            self.lib.probe_nvshmem_free(address)
        self.allocations.clear()
        self.lib.probe_nvshmem_finalize()
        self.opened = False

    def barrier(self) -> None:
        """Perform a host all-rank rendezvous after caller stream synchronization."""
        if not self.opened:
            raise RuntimeError("MT-SHMEM runtime is not open")
        self.lib.probe_nvshmem_barrier_all()

    def allocate(self, shape: Tuple[int, ...], dtype: Any) -> Tuple[Any, Any]:
        """Return a borrowed symmetric tensor and its rank-ordered peer table."""
        if not self.opened:
            raise RuntimeError("MT-SHMEM runtime is not open")
        torch = self.torch
        elements = 1
        for dimension in shape:
            elements *= dimension
        nbytes = elements * torch.empty((), dtype=dtype).element_size()
        address = int(self.lib.probe_nvshmem_malloc(nbytes) or 0)
        if not address:
            raise MemoryError(f"Symmetric allocation failed: {nbytes} bytes")
        # Match the validated probe: complete collective allocation before peer lookup.
        self.barrier()
        self.allocations.append(address)
        storage = torch._C._construct_storage_from_data_pointer(
            address, self.device, nbytes
        )
        tensor = torch.empty(0, dtype=dtype, device=self.device)
        tensor.set_(storage, 0, shape)
        self.views.append(tensor)
        addresses = [
            int(
                address
                if rank == self.rank
                else self.lib.probe_nvshmem_ptr(address, rank) or 0
            )
            for rank in range(self.world)
        ]
        if not all(addresses):
            raise RuntimeError(f"Missing symmetric peer mapping: {addresses}")
        table = torch.tensor(addresses, dtype=torch.int64, device=self.device)
        return tensor, table

    def _configure_api(self) -> None:
        for name in ["barrier_all", "finalize"]:
            fn = getattr(self.lib, "probe_nvshmem_" + name)
            fn.argtypes = []
            fn.restype = None
        for name in ["my_pe", "n_pes"]:
            fn = getattr(self.lib, "probe_nvshmem_" + name)
            fn.argtypes = []
            fn.restype = ctypes.c_int
        self.lib.probe_nvshmem_malloc.argtypes = [ctypes.c_size_t]
        self.lib.probe_nvshmem_malloc.restype = ctypes.c_void_p
        self.lib.probe_nvshmem_free.argtypes = [ctypes.c_void_p]
        self.lib.probe_nvshmem_free.restype = None
        self.lib.probe_nvshmem_ptr.argtypes = [ctypes.c_void_p, ctypes.c_int]
        self.lib.probe_nvshmem_ptr.restype = ctypes.c_void_p


def load_case(
    shared_path: str, weights_path: str, rank: int, world: int, tokens: int
) -> Dict[str, Any]:
    """Load external Qwen layer-zero data and prepare the FP64 CPU oracle."""
    import torch

    shared = torch.load(shared_path, mmap=True, map_location="cpu", weights_only=True)
    if shared["topk_idx"].shape[0] != world:
        raise ValueError("Frozen input world size differs from requested ranks")
    if not 0 < tokens <= shared["topk_idx"].shape[1]:
        raise ValueError("Requested tokens exceed frozen input capacity")
    x = shared["input_fp8_bits"][rank, :tokens].contiguous().view(torch.float8_e4m3fn)
    scales = shared["input_scales"][rank, :tokens].contiguous()
    ids = shared["topk_idx"][rank, :tokens].int().contiguous()
    weights = shared["topk_weights"][rank, :tokens].contiguous()
    all_ids = shared["topk_idx"][:, :tokens].contiguous()
    active = sorted(set(ids.flatten().tolist()) - {-1})
    oracle_weights = _read_experts(weights_path, active)
    reference, parts = fp64_oracle(x, scales, ids, weights, active, oracle_weights)
    local = _read_experts(
        weights_path, range(rank * (256 // world), (rank + 1) * (256 // world))
    )
    return dict(
        x=x,
        scales=scales,
        ids=ids,
        weights=weights,
        all_ids=all_ids,
        local_weights=local,
        reference=reference,
        reference_parts=parts,
    )


def fp64_oracle(
    x: Any, scales: Any, ids: Any, route_weights: Any, active: Any, expert_weights: Any
) -> Tuple[Any, Any]:
    """Match SRC FP64 gate/up, FP8 block64 activation and BF16 partial rounding."""
    import torch

    w1, s1, w2, s2 = expert_weights
    tokens, hidden = x.shape
    top = ids.shape[1]
    intermediate = w2.shape[-1]
    xref = x.double() * scales.double().repeat_interleave(128, -1)
    parts = torch.zeros(tokens, top, hidden, dtype=torch.bfloat16)
    for offset, expert in enumerate(active):
        where = (ids == expert).nonzero()
        tok, slot = where[:, 0], where[:, 1]
        value = xref[tok] @ _dequantize(w1[offset], s1[offset]).T
        gate, up = value.chunk(2, -1)
        sw = torch.nn.functional.silu(gate) * up
        magnitude = (
            sw.reshape(-1, intermediate // 64, 64).abs().amax(-1)
            * route_weights[tok, slot].double().abs()[:, None]
            / 448
        )
        scale = torch.where(
            magnitude > 0,
            torch.exp2(torch.ceil(torch.log2(magnitude))),
            torch.ones_like(magnitude),
        )
        quant = (
            sw
            * route_weights[tok, slot].double()[:, None]
            / scale.repeat_interleave(64, -1)
        ).to(torch.float8_e4m3fn)
        activation = quant.double() * scale.repeat_interleave(64, -1)
        parts[tok, slot] = (
            activation @ _dequantize(w2[offset], s2[offset]).T
        ).bfloat16()
    reference = torch.zeros(tokens, hidden)
    for slot in range(top):
        reference += parts[:, slot].float()
    return reference.bfloat16(), parts


def make_mthreads_context(
    runtime: MtshmemRuntime | MusaIpcRuntime, case: Dict[str, Any]
) -> Dict[str, Any]:
    """Allocate worst-case chunk scratch independently of the frozen routing."""
    from flaggems_vllm.runtime.backend._mthreads.mega.megamoe.api import (
        MegaMoEContext,
        workspace_plan,
    )

    t, h = case["x"].shape
    world = runtime.world
    top, intermediate, experts = 8, 512, 256 // world
    plan = workspace_plan(t, world)
    cap, pool = plan.cap, plan.pool
    tensors = {}
    tables = {}
    for name, shape, dtype in [
        ("input", (t, h), torch.float8_e4m3fn),
        ("input_scale", (t, h // 128), torch.float32),
        ("route_weight", (t, top), torch.float32),
        ("queue", (experts, cap), torch.int32),
        ("count", (experts,), torch.int32),
        ("partial", (plan.chunk, top, h), torch.bfloat16),
        ("signal", (3,), torch.int32),
    ]:
        tensors[name], tables[name] = runtime.allocate(shape, dtype)
    tensors["input"].copy_(case["x"])
    tensors["input_scale"].copy_(case["scales"])
    tensors["route_weight"].copy_(case["weights"])
    tensors["count"].zero_()
    tensors["signal"].zero_()
    tensors["partial"].fill_(float("nan"))
    w1, s1, w2, s2 = [x.to(runtime.device) for x in case["local_weights"]]
    packed = (
        w1.reshape(experts, 2, intermediate // 128, 128, h)
        .permute(0, 2, 1, 3, 4)
        .contiguous()
        .reshape(experts * 2 * intermediate, h)
    )
    p = pool * 128
    rows = plan.input_rows
    quant_scale_size = plan.quant_scales
    context = MegaMoEContext(
        **{name + "_ptrs": table for name, table in tables.items()},
        grid=torch.zeros(10, dtype=torch.int32, device=runtime.device),
        input_workspace=torch.empty(
            rows, h, dtype=torch.float8_e4m3fn, device=runtime.device
        ),
        input_scale_workspace=torch.empty(
            rows * (h // 128), dtype=torch.float32, device=runtime.device
        ),
        route_weight_workspace=torch.empty(
            p, dtype=torch.float32, device=runtime.device
        ),
        quant_workspace=torch.empty(
            plan.quant_rows,
            intermediate,
            dtype=torch.float8_e4m3fn,
            device=runtime.device,
        ),
        quant_scale_workspace=torch.empty(
            quant_scale_size, dtype=torch.float32, device=runtime.device
        ),
        ready=torch.empty(pool, dtype=torch.int32, device=runtime.device),
        quant_ready=torch.empty(pool, dtype=torch.int32, device=runtime.device),
        barrier=runtime.barrier,
        E=experts,
        CAP=cap,
        MY=runtime.rank,
        R=world,
        POOL=pool,
        EPW=16,
        max_tokens=t,
        chunk_size=plan.chunk,
    )
    inputs = (
        tensors["input"],
        tensors["input_scale"],
        case["ids"].to(runtime.device),
        tensors["route_weight"],
        packed,
        s1,
        w2.reshape(experts * h, intermediate),
        s2,
    )
    output = torch.empty(t, h, dtype=torch.bfloat16, device=runtime.device)
    torch.musa.synchronize()
    runtime.barrier()
    return dict(context=context, inputs=inputs, output=output, symmetric=tensors)


def verify_mthreads_replay(runtime, case, fixture):
    """Stress graph replay, layer switches and repeated/inactive expert IDs."""
    from flaggems_vllm import megamoe_fp8

    context = fixture["context"]
    inputs = fixture["inputs"]
    output = fixture["output"]
    ids = inputs[2]
    original = ids.clone()
    expected = output.clone()
    # Changing the weight address must change the result. A distinct
    # context may be interleaved without inheriting this one's generation.
    zero_w2 = torch.zeros_like(inputs[6])
    megamoe_fp8(*inputs[:6], zero_w2, inputs[7], context, output)
    assert not output.count_nonzero().item()
    other = make_mthreads_context(runtime, case)
    # Start this independent context at the last unsigned generation.
    # The first launch must wait for the counters to wrap to zero.
    grid = other["context"].grid
    grid[:6].fill_(-context.CTAS)
    grid[6:8].fill_(-2 * context.CTAS)
    grid[8:].fill_(-1)
    other["symmetric"]["signal"].fill_(-runtime.world)
    torch.musa.synchronize()
    runtime.barrier()
    megamoe_fp8(*other["inputs"], other["context"], other["output"])
    assert torch.equal(other["output"], expected)
    chunks = (ids.shape[0] + context.chunk_size - 1) // context.chunk_size
    last_routes = (
        (ids.shape[0] - (chunks - 1) * context.chunk_size) * context.TOP * runtime.world
    )
    assert other["context"].grid[8].item() == chunks - 1

    # Switch shape on the same context, including across the schedule cutoff
    # when testing a prefill bucket.
    one = tuple(x[:1] for x in inputs[:4]) + inputs[4:]
    megamoe_fp8(*one, context, output[:1])
    assert torch.equal(output[:1], expected[:1])
    megamoe_fp8(*inputs, context, output)
    assert torch.equal(output, expected)
    torch.musa.synchronize()
    runtime.barrier()
    before = context.grid[8].item()
    graph = torch.musa.MUSAGraph()
    with torch.musa.graph(graph):
        megamoe_fp8(*inputs, context, output)
    for _ in range(3):
        ids.fill_(0)
        graph.replay()
        count = fixture["symmetric"]["count"]
        assert count[0].item() == (last_routes if runtime.rank == 0 else 0)
        assert output.isfinite().all()
        ids.fill_(-1)
        graph.replay()
        assert not output.count_nonzero().item()
        ids.copy_(original)
        graph.replay()
        assert torch.equal(output, expected)
    for _ in range(4):
        graph.replay()
    assert torch.equal(output, expected)
    assert context.grid[8].item() == before + 13 * chunks


def assert_accuracy(
    case: Dict[str, Any], fixture: Dict[str, Any], rank: int, world: int
) -> Dict[str, Any]:
    """Enforce source route, partial, ordered-combine and finite assertions.

    Every assertion runs for NP1 as well as NP>=2. For NP1, partial ownership
    is local; NP>=2 additionally exercises remote partial writes. Combining
    TOP route partials is meaningful even with one rank and is never skipped.
    """
    import torch

    out = fixture["output"].cpu().double()
    expected = case["reference"].double()
    # The full output is compared to FP64. Scratch retains the last chunk only.
    total = out.shape[0]
    chunk = fixture["context"].chunk_size
    start = (total - 1) // chunk * chunk
    partials = fixture["symmetric"]["partial"][: total - start].cpu()
    partial_reference = case["reference_parts"][start:].double()
    relative = _relative_l2(out, expected)
    partial_relative = _relative_l2(partials.double(), partial_reference)
    assert torch.isfinite(out).all() and torch.isfinite(partials).all()
    assert relative <= 0.003 and partial_relative <= 0.003, (
        rank,
        relative,
        partial_relative,
    )
    combined = torch.zeros_like(case["reference"][start:], dtype=torch.float32)
    for slot in range(case["ids"].shape[1]):
        combined += partials[:, slot].float()
    exact = torch.equal(
        out[start:].bfloat16().view(torch.int16), combined.bfloat16().view(torch.int16)
    )
    assert exact
    count = fixture["symmetric"]["count"].cpu().long()
    queue = fixture["symmetric"]["queue"].cpu()
    all_ids = case["all_ids"][:, start:].contiguous()
    experts = 256 // world
    expected_counts = torch.bincount(all_ids.flatten().long(), minlength=256)[
        rank * experts : (rank + 1) * experts
    ]
    assert torch.equal(count, expected_counts)
    t, top = case["ids"][start:].shape
    for local_expert in range(experts):
        routes = queue[local_expert, : int(count[local_expert])].long()
        assert routes.numel() == torch.unique(routes).numel()
        source = routes // (t * top)
        local = routes % (t * top)
        assert bool(((source >= 0) & (source < world)).all())
        assert bool(
            (
                all_ids.reshape(world, t * top)[source, local]
                == rank * experts + local_expert
            ).all()
        )
    valid = case["ids"][start:] >= 0
    written = torch.isfinite(partials).all(-1)
    missing = int((valid & ~written).sum())
    assert missing == 0
    return dict(
        status="PASS",
        rank=rank,
        world=world,
        tokens=total,
        scratch_tokens_checked=t,
        relative_l2=relative,
        partial_relative_l2=partial_relative,
        token_order_exact=exact,
        combine_bitwise_exact=exact,
        route_counts_exact=True,
        queue_unique_and_expert_exact=True,
        cross_rank_partial_pass=True,
        missing_route_slots=missing,
        duplicate_queue_slots=0,
        finite=True,
        output_nan=int(torch.isnan(out).sum()),
        output_inf=int(torch.isinf(out).sum()),
        partial_nan=int(torch.isnan(partials).sum()),
        partial_inf=int(torch.isinf(partials).sum()),
    )


def _read_experts(path: str, experts: Any) -> Tuple[Any, Any, Any, Any]:
    import torch
    from safetensors import safe_open

    first, first_scale, second, second_scale = [], [], [], []
    with safe_open(path, framework="pt", device="cpu") as source:
        for expert in experts:
            prefix = f"model.language_model.layers.0.mlp.experts.{expert}."
            first.append(
                torch.cat(
                    [
                        source.get_tensor(prefix + "gate_proj.weight"),
                        source.get_tensor(prefix + "up_proj.weight"),
                    ]
                )
            )
            first_scale.append(
                torch.cat(
                    [
                        source.get_tensor(prefix + "gate_proj.weight_scale_inv"),
                        source.get_tensor(prefix + "up_proj.weight_scale_inv"),
                    ]
                ).float()
            )
            second.append(source.get_tensor(prefix + "down_proj.weight"))
            second_scale.append(
                source.get_tensor(prefix + "down_proj.weight_scale_inv").float()
            )
    return tuple(torch.stack(v) for v in [first, first_scale, second, second_scale])


def _dequantize(weight: Any, scale: Any) -> Any:
    return weight.double() * scale.double().repeat_interleave(
        128, -2
    ).repeat_interleave(128, -1)


def _relative_l2(actual: Any, expected: Any) -> float:
    import torch

    denominator = torch.linalg.vector_norm(expected)
    if not denominator:
        return float(torch.linalg.vector_norm(actual - expected))
    return float(torch.linalg.vector_norm(actual - expected) / denominator)


# Native vLLM-MUSA baseline. Its runtime is loaded only in the baseline process.
_MTHREADS_NATIVE_WARMUP = 20
_MTHREADS_NATIVE_ITERS = 100

# vLLM symbols resolved by :func:`_require_runtime`.
dist: Any = None
parallel_state: Any = None
AgRsAll2AllManager: Any = None
VllmConfig: Any = None
set_current_vllm_config: Any = None
get_forward_context: Any = None
set_forward_context: Any = None
current_platform: Any = None
safe_open: Any = None
MCCL_ABI_PATH: Optional[str] = None
_RUNTIME: Optional[Dict[str, Any]] = None


def _require_runtime() -> Dict[str, Any]:
    """Import the vLLM-MUSA runtime once, after applying the MCCL ABI shim."""
    global _RUNTIME, dist, parallel_state, AgRsAll2AllManager, VllmConfig
    global set_current_vllm_config, get_forward_context, set_forward_context
    global current_platform, safe_open, MCCL_ABI_PATH
    if _RUNTIME is not None:
        return _RUNTIME
    import torch.distributed as _dist

    dist = _dist
    MCCL_ABI_PATH = configure_musa_vllm_collective_abi()
    # The vLLM dtype registry references FP4 even on builds without it; this
    # FP8-only baseline never allocates an FP4 tensor.
    if not hasattr(torch, "float4_e2m1fn_x2"):
        torch.float4_e2m1fn_x2 = torch.float8_e4m3fn
    import vllm_musa  # noqa: F401
    from safetensors import safe_open as _safe_open
    from vllm.config import VllmConfig as _VllmConfig
    from vllm.config import set_current_vllm_config as _set_vllm_config
    from vllm.distributed import parallel_state as _parallel_state
    from vllm.distributed.device_communicators.all2all import (
        AgRsAll2AllManager as _AgRsAll2AllManager,
    )
    from vllm.forward_context import get_forward_context as _get_forward_context
    from vllm.forward_context import set_forward_context as _set_forward_context
    from vllm.platforms import current_platform as _current_platform

    safe_open = _safe_open
    VllmConfig = _VllmConfig
    set_current_vllm_config = _set_vllm_config
    parallel_state = _parallel_state
    AgRsAll2AllManager = _AgRsAll2AllManager
    get_forward_context = _get_forward_context
    set_forward_context = _set_forward_context
    current_platform = _current_platform
    _RUNTIME = {
        "mccl": MCCL_ABI_PATH,
        "vllm_musa": vllm_musa,
        "torch": torch,
    }
    return _RUNTIME


def configure_musa_vllm_collective_abi() -> str | None:
    """Configure vLLM PyNccl wrapper to load Moore Threads' MCCL library.

    vLLM's CudaCommunicator uses the PyNccl interface for all_gatherv/reduce_scatterv.
    On MUSA there is no NVIDIA NCCL backend; vLLM-MUSA deployments expose MCCL through
    the NCCL ABI by setting VLLM_NCCL_SO_PATH to libmccl.so.2. The official MUSA serving
    environment uses this mechanism, so the benchmark must reproduce it before vLLM
    imports vllm.envs. We do NOT implement a new communication layer here.
    """
    if os.environ.get("VLLM_NCCL_SO_PATH"):
        return os.environ["VLLM_NCCL_SO_PATH"]

    candidates: list[Path] = []
    musa_home = os.environ.get("MUSA_HOME")
    if musa_home:
        candidates.append(Path(musa_home) / "lib" / "libmccl.so.2")
        candidates.append(Path(musa_home) / "lib64" / "libmccl.so.2")

    for raw in os.environ.get("LD_LIBRARY_PATH", "").split(os.pathsep):
        if raw:
            candidates.append(Path(raw) / "libmccl.so.2")

    candidates.extend(
        [
            Path("/usr/local/musa/lib/libmccl.so.2"),
            Path("/usr/local/musa/lib64/libmccl.so.2"),
        ]
    )

    for candidate in candidates:
        if candidate.is_file():
            path = str(candidate.resolve())
            os.environ["VLLM_NCCL_SO_PATH"] = path
            # Do not let a stale environment setting disable the communicator.
            os.environ.setdefault("VLLM_DISABLE_PYNCCL", "0")
            return path

    raise RuntimeError(
        "MUSA EP requires vLLM PyNcclCommunicator to load MCCL through the NCCL ABI, "
        "but libmccl.so.2 was not found. Set VLLM_NCCL_SO_PATH explicitly, e.g. "
        "VLLM_NCCL_SO_PATH=/usr/local/musa/lib/libmccl.so.2"
    )


@contextmanager
def parallel_context(world_size, rank, local_rank):
    cfg = VllmConfig()
    parallel = cfg.parallel_config
    parallel.data_parallel_size = world_size
    parallel.enable_expert_parallel = True
    parallel.distributed_executor_backend = "external_launcher"
    with set_current_vllm_config(cfg):
        parallel_state.init_distributed_environment(
            world_size=world_size,
            rank=rank,
            local_rank=local_rank,
            distributed_init_method="env://",
            backend="mccl",
        )
        try:
            parallel_state.initialize_model_parallel(
                tensor_model_parallel_size=1,
                pipeline_model_parallel_size=1,
                prefill_context_model_parallel_size=1,
                decode_context_model_parallel_size=1,
                backend="mccl",
            )
            ep = parallel_state.get_ep_group()
            if (
                ep.world_size != world_size
                or parallel_state.get_dp_group().world_size != world_size
            ):
                raise RuntimeError("vLLM did not initialize the requested DP/EP groups")
            if parallel.use_sequence_parallel_moe:
                raise RuntimeError("The TP=1 baseline expects non-SP inputs")
            if world_size > 1:
                communicator = ep.device_communicator
                manager = getattr(communicator, "all2all_manager", None)
                # AG/RS uses the DP communicator for TP=1, PCP=1.
                dp_comm = parallel_state.get_dp_group().device_communicator
                pynccl = getattr(dp_comm, "pynccl_comm", None)
                if not isinstance(manager, AgRsAll2AllManager) or getattr(
                    pynccl, "disabled", True
                ):
                    raise RuntimeError(
                        f"Expected the vLLM AgRs manager backed by MCCL ({MCCL_ABI_PATH})"
                    )
            yield cfg, ep if world_size > 1 else None
        finally:
            parallel_state.destroy_model_parallel()
            parallel_state.destroy_distributed_environment()


@contextmanager
def forward_context(tokens, world_size, cfg):
    sizes = torch.full((world_size,), tokens, dtype=torch.int64, device="cpu")
    with set_forward_context(
        attn_metadata=None,
        vllm_config=cfg,
        num_tokens=tokens,
        num_tokens_across_dp=sizes,
    ):
        if world_size == 1:
            yield
        else:
            dp = get_forward_context().dp_metadata
            with dp.sp_local_sizes(sequence_parallel_size=1):
                yield


def load_inputs(
    shared, rank, tokens, hidden_size, num_experts, top_k, world_size, device
):
    fields = (
        ("input_fp8_bits", torch.uint8, hidden_size),
        ("input_scales", torch.float32, hidden_size // 128),
        ("topk_weights", torch.float32, top_k),
        ("topk_idx", torch.int64, top_k),
    )
    tensors = []
    for field, dtype, width in fields:
        tensor = shared[field]
        if (
            tensor.dtype != dtype
            or tensor.ndim != 3
            or tensor.shape[0] != world_size
            or tensor.shape[2] != width
        ):
            raise ValueError(
                f"Unexpected frozen {field}: {tensor.shape}, {tensor.dtype}"
            )
        if tokens > tensor.shape[1]:
            raise ValueError(f"{field} has only {tensor.shape[1]} tokens per rank")
        tensors.append(tensor[rank, :tokens].clone().contiguous())
    bits, scales, weights, ids = tensors
    if int(ids.min()) < 0 or int(ids.max()) >= num_experts:
        raise ValueError("Frozen top-k contains an invalid expert ID")
    if not torch.isfinite(weights).all() or (weights.sum(dim=-1) <= 0).any():
        raise ValueError("Frozen top-k contains invalid routing weights")
    return (
        bits.view(torch.float8_e4m3fn).to(device),
        scales.to(device),
        weights.to(device),
        ids.to(device=device, dtype=torch.int32),
    )


def pad_inputs(inputs, target_tokens):
    hidden, scales, weights, ids = inputs
    pad = target_tokens - hidden.shape[0]
    if pad <= 0:
        return inputs
    padded = tuple(
        torch.cat((tensor, tensor.new_zeros((pad, tensor.shape[1]))))
        for tensor in (hidden, scales, weights)
    )
    return (*padded, torch.cat((ids, ids[-1:].expand(pad, -1))))


def load_qwen36_layer0_real_weights(
    *,
    model_dir: Path,
    layer_idx: int,
    rank: int,
    world_size: int,
    local_experts: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Load only this EP rank's real Qwen3.6 FP8 expert weights.

    The checkpoint stores one gate/up/down tensor per expert. vLLM fused-MoE
    expects packed local tensors:
      W1       [E_local, 2*I, H]  = concat(gate_proj, up_proj)
      W2       [E_local, H, I]    = down_proj
      W1_scale [E_local, 2*I/128, H/128]
      W2_scale [E_local, H/128, I/128]

    Memory policy for v20:
      * inspect checkpoint keys only (metadata),
      * read/pack ONLY experts owned by this EP rank,
      * never construct a 256-expert global tensor on every rank.
    """
    index_path = model_dir / "model.safetensors.index.json"
    config_path = model_dir / "config.json"
    if not index_path.exists():
        raise FileNotFoundError(f"Missing {index_path}")
    if not config_path.exists():
        raise FileNotFoundError(f"Missing {config_path}")

    config_json = json.loads(config_path.read_text(encoding="utf-8"))
    text_cfg = config_json.get("text_config", config_json)
    expected_global_experts = int(text_cfg["num_experts"])
    if expected_global_experts % world_size != 0:
        raise ValueError(
            f"num_experts={expected_global_experts} must be divisible by EP={world_size}"
        )
    if local_experts != expected_global_experts // world_size:
        raise ValueError(
            f"local_experts={local_experts} inconsistent with E={expected_global_experts}, EP={world_size}"
        )

    local_start = rank * local_experts
    local_end = local_start + local_experts
    prefix = f"model.language_model.layers.{layer_idx}.mlp.experts."

    direct_layer_file = model_dir / f"layers-{layer_idx}.safetensors"
    candidate_files: list[Path] = []
    if direct_layer_file.exists():
        candidate_files.append(direct_layer_file)

    index = json.loads(index_path.read_text(encoding="utf-8"))
    weight_map = index.get("weight_map", {})
    layer_markers = (f"layers.{layer_idx}.", f"layer.{layer_idx}.")
    for key, fn in weight_map.items():
        if any(marker in key for marker in layer_markers):
            candidate = model_dir / fn
            if candidate.exists() and candidate not in candidate_files:
                candidate_files.append(candidate)

    if not candidate_files:
        raise FileNotFoundError(
            f"No checkpoint shard found for layer {layer_idx}; expected {direct_layer_file}"
        )

    # Key discovery only: no tensor payload is materialized here.
    key_to_shard: dict[str, Path] = {}
    expert_pat = re.compile(
        re.escape(prefix) + r"(\d+)\.(gate_proj|up_proj|down_proj)\.weight$"
    )
    local_keys: dict[tuple[int, str], str] = {}
    discovered_ids: set[int] = set()
    for shard in candidate_files:
        with safe_open(str(shard), framework="pt", device="cpu") as f:
            for key in f.keys():
                m = expert_pat.match(key)
                if m:
                    e = int(m.group(1))
                    kind = m.group(2)
                    discovered_ids.add(e)
                    key_to_shard[key] = shard
                    if local_start <= e < local_end:
                        local_keys[(e, kind)] = key

    expected_ids = set(range(expected_global_experts))
    if not expected_ids.issubset(discovered_ids):
        missing = sorted(expected_ids - discovered_ids)
        raise KeyError(
            "Qwen3.6 checkpoint expert ids are incomplete. "
            f"Expected {expected_global_experts} experts, found {len(discovered_ids)}; "
            f"missing={missing[:32]}"
        )

    incomplete = [
        (e, kind)
        for e in range(local_start, local_end)
        for kind in ("gate_proj", "up_proj", "down_proj")
        if (e, kind) not in local_keys
    ]
    if incomplete:
        raise KeyError(
            "Missing local Qwen3.6 expert tensors: "
            + ", ".join(f"expert {e} {kind}" for e, kind in incomplete[:32])
        )

    def read(key: str) -> torch.Tensor:
        shard = key_to_shard[key]
        with safe_open(str(shard), framework="pt", device="cpu") as f:
            return f.get_tensor(key).contiguous()

    def scale_key_for(weight_key: str) -> str:
        base = weight_key[: -len(".weight")]
        candidates = (
            base + ".weight_scale_inv",
            weight_key + "_scale_inv",
            base + "_weight_scale_inv",
            base + "_scale_inv",
        )
        for candidate in candidates:
            if candidate in key_to_shard:
                return candidate
        # weight_scale_inv may not be matched by expert_pat, so search the
        # local shard key set explicitly without loading the tensor.
        shard = key_to_shard[weight_key]
        with safe_open(str(shard), framework="pt", device="cpu") as f:
            key_set = set(f.keys())
        for candidate in candidates:
            if candidate in key_set:
                key_to_shard[candidate] = shard
                return candidate
        raise KeyError(f"Missing FP8 weight_scale_inv for {weight_key}")

    gate_up_local: list[torch.Tensor] = []
    down_local: list[torch.Tensor] = []
    w1_scale_local: list[torch.Tensor] = []
    w2_scale_local: list[torch.Tensor] = []

    expected_gate_shape = None
    expected_up_shape = None
    expected_down_shape = None

    for e in range(local_start, local_end):
        gate_key = local_keys[(e, "gate_proj")]
        up_key = local_keys[(e, "up_proj")]
        down_key = local_keys[(e, "down_proj")]

        gate = read(gate_key)
        up = read(up_key)
        down = read(down_key)

        if expected_gate_shape is None:
            expected_gate_shape = tuple(gate.shape)
            expected_up_shape = tuple(up.shape)
            expected_down_shape = tuple(down.shape)
        if tuple(gate.shape) != expected_gate_shape:
            raise ValueError(
                f"Inconsistent gate_proj shape at expert {e}: {tuple(gate.shape)} vs {expected_gate_shape}"
            )
        if tuple(up.shape) != expected_up_shape:
            raise ValueError(
                f"Inconsistent up_proj shape at expert {e}: {tuple(up.shape)} vs {expected_up_shape}"
            )
        if tuple(down.shape) != expected_down_shape:
            raise ValueError(
                f"Inconsistent down_proj shape at expert {e}: {tuple(down.shape)} vs {expected_down_shape}"
            )

        if (
            gate.dtype != torch.float8_e4m3fn
            or up.dtype != torch.float8_e4m3fn
            or down.dtype != torch.float8_e4m3fn
        ):
            raise TypeError(
                f"Expected FP8 E4M3 weights at expert {e}, got "
                f"gate={gate.dtype}, up={up.dtype}, down={down.dtype}"
            )

        gate_scale = read(scale_key_for(gate_key)).float().contiguous()
        up_scale = read(scale_key_for(up_key)).float().contiguous()
        down_scale = read(scale_key_for(down_key)).float().contiguous()

        gate_up_local.append(torch.cat([gate, up], dim=0).contiguous())
        down_local.append(down)
        w1_scale_local.append(torch.cat([gate_scale, up_scale], dim=0).contiguous())
        w2_scale_local.append(down_scale)

    # Only E_local tensors are stacked.
    gate_up = torch.stack(gate_up_local, dim=0).contiguous()
    down = torch.stack(down_local, dim=0).contiguous()
    w1_scale = torch.stack(w1_scale_local, dim=0).contiguous()
    w2_scale = torch.stack(w2_scale_local, dim=0).contiguous()

    block_shape = [128, 128]
    expected_w1_scale = (
        local_experts,
        gate_up.shape[1] // 128,
        gate_up.shape[2] // 128,
    )
    expected_w2_scale = (local_experts, down.shape[1] // 128, down.shape[2] // 128)
    if tuple(w1_scale.shape) != expected_w1_scale:
        raise ValueError(
            f"W1 scale shape mismatch: {tuple(w1_scale.shape)} vs {expected_w1_scale}"
        )
    if tuple(w2_scale.shape) != expected_w2_scale:
        raise ValueError(
            f"W2 scale shape mismatch: {tuple(w2_scale.shape)} vs {expected_w2_scale}"
        )

    gate_up = gate_up.to(device=device, non_blocking=True).contiguous()
    down = down.to(device=device, non_blocking=True).contiguous()
    w1_scale = w1_scale.to(device=device, non_blocking=True).contiguous()
    w2_scale = w2_scale.to(device=device, non_blocking=True).contiguous()
    block_shape_tensor = torch.tensor(block_shape, device=device, dtype=torch.int32)

    return gate_up, down, w1_scale, w2_scale, block_shape_tensor


def expand_down_weight_scales_k64(scale, down_k):
    """Losslessly expose K128 checkpoint scales to the K64 native GEMM."""
    if scale.ndim != 3 or down_k % 128 or scale.shape[-1] != down_k // 128:
        raise ValueError(f"Expected checkpoint N128/K128 down scales: {scale.shape}")
    return scale.repeat_interleave(2, dim=-1).contiguous()


def aggregate_rank_samples(rank_samples):
    """Keep raw [rank][iteration][field]; field 3 is full infer GPU event."""
    from math import isfinite

    if not rank_samples or not rank_samples[0]:
        raise ValueError("Missing rank samples")
    count = len(rank_samples[0])
    if any(len(rows) != count for rows in rank_samples):
        raise ValueError("Different iteration counts across ranks")
    if any(
        len(row) != 5 or any(not isfinite(v) or v < 0 for v in row) or row[3] <= 0
        for rows in rank_samples
        for row in rows
    ):
        raise ValueError("Invalid event samples")
    critical = [
        [max(rows[i][field] for rows in rank_samples) for field in range(5)]
        for i in range(count)
    ]
    totals = [row[3] for row in critical]
    return {
        "aggregation": "mean_iteration_max_rank_event",
        "sample_fields": [
            "dispatch_ms",
            "expert_ms",
            "combine_ms",
            "total_ms",
            "wall_ms",
        ],
        "rank_samples_ms": rank_samples,
        "iteration_max_rank_event_ms": totals,
        "total_mean_ms": sum(totals) / count,
        "total_min_ms": min(totals),
        "total_max_ms": max(totals),
        "dispatch_mean_ms": sum(row[0] for row in critical) / count,
        "expert_mean_ms": sum(row[1] for row in critical) / count,
        "combine_mean_ms": sum(row[2] for row in critical) / count,
        "wall_mean_ms": sum(row[4] for row in critical) / count,
        "rank_event_means_ms": [
            sum(row[3] for row in rows) / count for rows in rank_samples
        ],
        "stage_note": "stage maxima may come from different ranks; do not sum stage means",
    }


def expert_forward(
    moe,
    hidden,
    scales,
    weights,
    ids,
    w1,
    w2,
    w1_scale,
    w2_scale,
    expert_map,
    num_experts,
):
    """Run the prequantized vLLM expert path with both native MUSA helpers."""
    from vllm_musa.jit_kernel.csrc.moe import (
        maybe_fast_moe_sum,
        maybe_fast_silu_and_mul,
    )

    block_shape = [128, 128]
    down_block_shape = [128, 64]
    tokens = hidden.shape[0]
    width = w1.shape[1]
    output_width = w2.shape[1]
    top_k = ids.shape[1]
    config_dtype = moe._get_config_dtype_str(
        use_fp8_w8a8=True,
        use_int8_w8a16=False,
        use_int4_w4a16=False,
        dtype=torch.bfloat16,
    )
    config = moe.try_get_optimal_moe_config(
        w1.size(),
        w2.size(),
        top_k,
        config_dtype,
        tokens,
        block_shape=block_shape,
    )
    cache = torch.empty(
        tokens * top_k * max(width, output_width),
        device=hidden.device,
        dtype=torch.bfloat16,
    )
    gate_up = cache[: tokens * top_k * width].view(tokens, top_k, width)
    partials = cache[: tokens * top_k * output_width].view(tokens, top_k, output_width)
    activation = moe.MoEActivation.from_str("silu")
    activation_width = moe.mk.FusedMoEExpertsModular.adjust_N_for_activation(
        width, activation
    )
    activated = torch.empty(
        (tokens * top_k, activation_width), device=hidden.device, dtype=torch.bfloat16
    )
    output = torch.empty(
        (tokens, output_width), device=hidden.device, dtype=torch.bfloat16
    )
    assignment = moe._prepare_expert_assignment(
        ids,
        config,
        tokens,
        top_k,
        num_experts,
        expert_map,
        use_int8_w8a16=False,
        use_int4_w4a16=False,
        block_shape=block_shape,
        ignore_invalid_experts=True,
    )
    options = dict(
        compute_type=moe.tl.bfloat16,
        use_fp8_w8a8=True,
        use_int8_w8a8=False,
        use_int8_w8a16=False,
        use_int4_w4a16=False,
        per_channel_quant=False,
        block_shape=block_shape,
        B_bias=None,
    )
    moe.dispatch_fused_moe_kernel(
        hidden,
        w1,
        gate_up,
        scales,
        w1_scale,
        None,
        weights,
        *assignment,
        False,
        top_k,
        config,
        **options,
    )
    # apply_moe_activation silently switches to eager SiLU on a native miss.
    if not maybe_fast_silu_and_mul(activated, gate_up.view(-1, width)):
        raise RuntimeError("vLLM-MUSA baseline requires native SiLU and Mul")
    quantized, a2_scale = moe.moe_kernel_quantize_input(
        A=activated,
        A_scale=None,
        quant_dtype=moe._get_config_quant_dtype(use_fp8_w8a8=True, use_int8_w8a8=False),
        per_act_token_quant=False,
        block_shape=down_block_shape,
    )
    if tuple(a2_scale.shape) != (tokens * top_k, w2.shape[-1] // 64):
        raise RuntimeError(f"Expected independent K64 A2 scales, got {a2_scale.shape}")
    down_options = dict(options, block_shape=down_block_shape)
    down_config = dict(config, BLOCK_SIZE_K=64)
    partials.zero_()
    moe.dispatch_fused_moe_kernel(
        quantized,
        w2,
        partials,
        a2_scale,
        w2_scale,
        None,
        weights,
        *assignment,
        True,
        1,
        down_config,
        **down_options,
    )
    if not maybe_fast_moe_sum(partials, output):
        raise RuntimeError("vLLM-MUSA baseline requires native MoE Sum")
    return output


def infer(ep_group, moe, inputs, expert_args, tokens, events=None):
    """Dispatch A1 and its scales, run vLLM experts, then return local BF16 output."""
    hidden, scales, weights, ids = inputs
    if ep_group is not None:
        local_output = torch.empty_like(hidden, dtype=torch.bfloat16)
        hidden, weights, ids, (scales,) = ep_group.dispatch(
            hidden,
            weights,
            ids,
            is_sequence_parallel=False,
            extra_tensors=[scales],
        )[:4]
    if events is not None:
        events[1].record()
    output = expert_forward(moe, hidden, scales, weights, ids, *expert_args)
    if events is not None:
        events[2].record()
    if ep_group is not None:
        ep_group.combine_into_output(output, local_output, is_sequence_parallel=False)
        output = local_output
    return output[:tokens]


def benchmark(ep_group, moe, inputs, expert_args, tokens, warmup, iters):
    for _ in range(warmup):
        infer(ep_group, moe, inputs, expert_args, tokens)
        torch.musa.synchronize()

    samples = []
    for _ in range(iters):
        events = [torch.musa.Event(enable_timing=True) for _ in range(4)]
        wall_start = time.perf_counter_ns()
        dist.barrier()
        events[0].record()
        output = infer(ep_group, moe, inputs, expert_args, tokens, events)
        events[-1].record()
        events[-1].synchronize()
        wall_ms = (time.perf_counter_ns() - wall_start) / 1e6
        stages = [a.elapsed_time(b) for a, b in zip(events, events[1:])]
        samples.append([*stages, events[0].elapsed_time(events[-1]), wall_ms])
    return output, samples


@dataclass(frozen=True)
class MtsBaselineContract:
    """Shape and placement contract shared with the candidate measurement."""

    hidden_size: int
    intermediate_size: int
    num_experts: int
    top_k: int
    world_size: int
    ep_min_tokens: int = 32
    layer_index: int = 0

    def __post_init__(self) -> None:
        if self.world_size not in (1, 2, 4, 8):
            raise ValueError(f"unsupported world size {self.world_size}")
        if self.num_experts % self.world_size:
            raise ValueError("num_experts must be divisible by world size")
        if self.top_k < 1 or self.top_k > self.num_experts:
            raise ValueError(f"invalid top_k {self.top_k}")
        if self.ep_min_tokens < 1:
            raise ValueError("ep_min_tokens must be positive")

    @property
    def local_experts(self) -> int:
        return self.num_experts // self.world_size


def _dist_env() -> Dict[str, int]:
    """Return the torchrun rank layout, failing loudly outside torchrun."""
    try:
        return {
            key: int(os.environ[key]) for key in ("RANK", "LOCAL_RANK", "WORLD_SIZE")
        }
    except KeyError as error:
        raise RuntimeError(
            f"{error.args[0]} is unset; start this baseline with torchrun"
        ) from error


class MtsVllmBaseline:
    """Open vLLM-MUSA's native EP MoE path once and time it per token count."""

    def __init__(
        self, contract: MtsBaselineContract, model_dir: Path, input_dir: Path
    ) -> None:
        self.contract = contract
        self.model_dir = Path(model_dir)
        self.input_dir = Path(input_dir)
        self._ep_group: Any = None
        self._moe: Any = None
        self._expert_args: Any = None
        self._shared: Any = None
        self._cfg: Any = None
        self._parallel: Any = None
        self._device: Any = None
        self._manifest: Dict[str, Any] = {}

    def __enter__(self) -> "MtsVllmBaseline":
        _require_runtime()
        dist_env = _dist_env()
        rank = dist_env["RANK"]
        local_rank = dist_env["LOCAL_RANK"]
        world_size = dist_env["WORLD_SIZE"]
        if world_size != self.contract.world_size:
            raise ValueError(
                f"torchrun world {world_size} != contract world {self.contract.world_size}"
            )
        torch.musa.set_device(local_rank)
        self._device = torch.device("musa", local_rank)
        if type(current_platform).__module__ != "vllm_musa.platform":
            raise RuntimeError(
                f"expected the vLLM-MUSA platform, got {current_platform}"
            )
        os.environ["VLLM_MUSA_FUSED_MOE_DISPATCH"] = "upstream"
        import vllm.model_executor.layers.fused_moe.fused_moe as moe
        import vllm_musa.model_executor.layers.fused_moe.fused_moe as musa_moe

        if hasattr(musa_moe, "install_hooks"):
            musa_moe.install_hooks()

        if moe.fused_experts_impl.__name__ != "_musa_fused_experts_impl_dispatch":
            raise RuntimeError("the vLLM-MUSA expert API patch is not active")
        self._moe = moe

        config = json.loads((self.model_dir / "config.json").read_text())
        config = config.get("text_config", config)
        expected = (
            int(config["hidden_size"]),
            int(config["moe_intermediate_size"]),
            int(config["num_experts"]),
            int(config["num_experts_per_tok"]),
            world_size,
        )
        actual = (
            self.contract.hidden_size,
            self.contract.intermediate_size,
            self.contract.num_experts,
            self.contract.top_k,
            self.contract.world_size,
        )
        if actual != expected:
            raise ValueError(
                f"contract {actual} does not match model config {expected}"
            )

        manifest_path = self.input_dir / "manifest.json"
        self._manifest = (
            json.loads(manifest_path.read_text()) if manifest_path.is_file() else {}
        )
        self._shared_path = self.input_dir / "shared.pt"
        self._shared = torch.load(
            self._shared_path, mmap=True, map_location="cpu", weights_only=True
        )

        self._parallel = parallel_context(world_size, rank, local_rank)
        self._cfg, self._ep_group = self._parallel.__enter__()
        w1, w2, w1_scale, w2_scale, _ = load_qwen36_layer0_real_weights(
            model_dir=self.model_dir,
            layer_idx=self.contract.layer_index,
            rank=rank,
            world_size=world_size,
            local_experts=self.contract.local_experts,
            device=self._device,
        )
        expert_map = torch.full(
            (self.contract.num_experts,), -1, device=self._device, dtype=torch.int32
        )
        begin = rank * self.contract.local_experts
        end = begin + self.contract.local_experts
        expert_map[begin:end] = torch.arange(
            self.contract.local_experts, device=self._device, dtype=torch.int32
        )
        # Checkpoint down weights retain their original N128/K128 scales.
        # Expose each K128 scale twice so native K64 down blocks use the
        # identical original scale for both adjacent K64 weight slices.
        w2_scale = expand_down_weight_scales_k64(w2_scale, w2.shape[-1])
        self._expert_args = (
            w1,
            w2,
            w1_scale,
            w2_scale,
            expert_map,
            self.contract.num_experts,
        )
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._parallel is not None:
            self._parallel.__exit__(exc_type, exc, tb)
            self._parallel = None

    def _padded(self, tokens: int) -> int:
        padded = max(tokens, self.contract.ep_min_tokens)
        return padded if self._ep_group is not None else tokens

    def _inputs(self, tokens: int) -> Any:
        padded = self._padded(tokens)
        inputs = load_inputs(
            self._shared,
            _dist_env()["RANK"],
            tokens,
            self.contract.hidden_size,
            self.contract.num_experts,
            self.contract.top_k,
            self.contract.world_size,
            self._device,
        )
        return pad_inputs(inputs, padded), padded

    def forward(self, tokens: int) -> Any:
        """Return the vLLM-MUSA MoE output for ``tokens`` tokens per rank."""
        inputs, padded = self._inputs(tokens)
        with forward_context(padded, self.contract.world_size, self._cfg):
            output, _samples = benchmark(
                self._ep_group, self._moe, inputs, self._expert_args, tokens, 0, 1
            )
        return output

    def benchmark(
        self,
        tokens: int,
        warmup: int = _MTHREADS_NATIVE_WARMUP,
        iters: int = _MTHREADS_NATIVE_ITERS,
    ) -> Dict[str, Any]:
        """Time all ranks; take the slowest rank on EACH call, then mean."""
        inputs, padded = self._inputs(tokens)
        started = time.monotonic()
        with forward_context(padded, self.contract.world_size, self._cfg):
            output, samples = benchmark(
                self._ep_group,
                self._moe,
                inputs,
                self._expert_args,
                tokens,
                warmup,
                iters,
            )
        if output.shape != (tokens, self.contract.hidden_size):
            raise RuntimeError(f"Unexpected output shape {output.shape}")
        finite = bool(output.isfinite().all().item())
        timings = torch.tensor(samples, dtype=torch.float64, device=self._device)
        all_timings = [
            torch.empty_like(timings) for _ in range(self.contract.world_size)
        ]
        dist.all_gather(all_timings, timings)
        local_finite = torch.tensor(int(finite), dtype=torch.int32, device=self._device)
        dist.all_reduce(local_finite, op=dist.ReduceOp.MIN)
        if not local_finite.item():
            raise RuntimeError("Nonfinite output on at least one rank")
        rank_samples = torch.stack(all_timings).cpu().tolist()
        summary = aggregate_rank_samples(rank_samples)
        return {
            "rank": _dist_env()["RANK"],
            "world": self.contract.world_size,
            "tokens": tokens,
            "padded_tokens": padded,
            "samples": iters,
            "warmup": warmup,
            **summary,
            "elapsed_s": time.monotonic() - started,
            "finite": True,
            "gate_up_activation_group_k": 128,
            "intermediate_activation_group_k": 64,
            "checkpoint_weight_group_n": 128,
            "checkpoint_weight_group_k": 128,
            "down_weight_scale_view_group_k": 64,
            "routing_weight_stage": "native_down_gemm_after_accumulation",
        }

    def metadata(self) -> Dict[str, Any]:
        """Return environment evidence for the recorded numbers."""
        import resource
        from importlib import metadata as importlib_metadata

        versions = {}
        for name in (
            "torch",
            "vllm",
            "vllm-musa",
            "apache-tvm-ffi",
            "flagtree",
            "triton",
        ):
            try:
                versions[name] = importlib_metadata.version(name)
            except importlib_metadata.PackageNotFoundError:
                versions[name] = "unavailable"
        return {
            "baseline": "vllm-musa native EP eager; independent K64 qA2",
            "required_native_helpers": [
                "maybe_fast_silu_and_mul",
                "maybe_fast_moe_sum",
            ],
            "aggregation": "mean_iteration_max_rank_event",
            "gate_up_activation_group_k": 128,
            "intermediate_activation_group_k": 64,
            "checkpoint_weight_group_k": 128,
            "down_weight_scale_view_group_k": 64,
            "python": sys.version.split()[0],
            "versions": versions,
            "mccl_library": MCCL_ABI_PATH,
            "all2all_backend": self._cfg.parallel_config.all2all_backend,
            "sequence_parallel": self._cfg.parallel_config.use_sequence_parallel_moe,
            "stack_soft_limit_bytes": resource.getrlimit(resource.RLIMIT_STACK)[0],
            "mccl_env": {
                k: v
                for k, v in os.environ.items()
                if k.startswith(("MCCL_P2P_", "MCCL_MUMEM_", "MCCL_IB_", "MCCL_MTLS_"))
                or k == "MCCL_SOCKET_IFNAME"
            },
            "contract": {
                "hidden_size": self.contract.hidden_size,
                "intermediate_size": self.contract.intermediate_size,
                "num_experts": self.contract.num_experts,
                "top_k": self.contract.top_k,
                "world_size": self.contract.world_size,
                "ep_min_tokens": self.contract.ep_min_tokens,
                "layer_index": self.contract.layer_index,
            },
            "model_dir": str(self.model_dir),
            "input_dir": str(self.input_dir),
        }


def compare(
    candidate: Callable[[int], float],
    baseline: Callable[[int], float],
    tokens: Sequence[int],
    repeats: int = 3,
) -> List[Dict[str, Any]]:
    """Alternate candidate and baseline per token count to cancel drift."""
    if repeats < 1:
        raise ValueError("repeats must be positive")
    rows = []
    for count in tokens:
        candidate_samples = []
        baseline_samples = []
        for _ in range(repeats):
            candidate_samples.append(float(candidate(count)))
            baseline_samples.append(float(baseline(count)))
        candidate_mean = sum(candidate_samples) / len(candidate_samples)
        baseline_mean = sum(baseline_samples) / len(baseline_samples)
        rows.append(
            {
                "tokens": count,
                "candidate_ms": candidate_mean,
                "baseline_ms": baseline_mean,
                "ratio_baseline_over_candidate": (
                    baseline_mean / candidate_mean if candidate_mean else float("inf")
                ),
                "candidate_samples": candidate_samples,
                "baseline_samples": baseline_samples,
            }
        )
    return rows


def _token_list(value: str) -> List[int]:
    return [int(part) for part in value.split(",") if part.strip()]


def _mthreads_native_main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run the native vLLM-MUSA EP baseline."
    )
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--tokens", type=_token_list, default=[1])
    parser.add_argument("--warmup", type=int, default=_MTHREADS_NATIVE_WARMUP)
    parser.add_argument("--iters", type=int, default=_MTHREADS_NATIVE_ITERS)
    parser.add_argument("--ep-min-tokens", type=int, default=32)
    parser.add_argument("--layer-index", type=int, default=0)
    parser.add_argument("--output", type=Path)
    arguments = parser.parse_args(argv)

    dist_env = _dist_env()
    rank = dist_env["RANK"]
    config = json.loads((arguments.model_dir / "config.json").read_text())
    config = config.get("text_config", config)
    contract = MtsBaselineContract(
        hidden_size=int(config["hidden_size"]),
        intermediate_size=int(config["moe_intermediate_size"]),
        num_experts=int(config["num_experts"]),
        top_k=int(config["num_experts_per_tok"]),
        world_size=dist_env["WORLD_SIZE"],
        ep_min_tokens=arguments.ep_min_tokens,
        layer_index=arguments.layer_index,
    )
    results = []
    with MtsVllmBaseline(
        contract, arguments.model_dir, arguments.input_dir
    ) as baseline:
        for tokens in arguments.tokens:
            summary = baseline.benchmark(tokens, arguments.warmup, arguments.iters)
            results.append(summary)
            if rank == 0:
                print(
                    "MEGAMOE_BASELINE " + json.dumps(summary, sort_keys=True),
                    flush=True,
                )
        metadata = baseline.metadata()
    if rank == 0 and arguments.output:
        arguments.output.parent.mkdir(parents=True, exist_ok=True)
        arguments.output.write_text(
            json.dumps({"metadata": metadata, "results": results}, indent=2) + "\n"
        )
    return 0


if __name__ == "__main__":
    # With an unlimited startup stack, MCCL 2.30.4 can fault during
    # recursive topology search on S5000. Set the soft limit before exec
    # so the worker starts with a finite stack and the normal mmap layout.
    # Only change this CLI worker, never the importing application.
    import resource

    soft, hard = resource.getrlimit(resource.RLIMIT_STACK)
    if soft == resource.RLIM_INFINITY and int(os.environ.get("WORLD_SIZE", "1")) > 1:
        resource.setrlimit(resource.RLIMIT_STACK, (8 * 1024 * 1024, hard))
        os.execv(sys.executable, [sys.executable, *sys.orig_argv[1:]])
    raise SystemExit(_mthreads_native_main(sys.argv[1:]))
