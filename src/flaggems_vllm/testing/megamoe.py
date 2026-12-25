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

"""Standalone multi-rank test support for MegaMoE."""

from __future__ import annotations

import ctypes
import os
import signal
import socket
import subprocess
import sys
from contextlib import nullcontext, suppress
from pathlib import Path
from typing import Any, Dict, Tuple

import torch

SHAPE_DESC = "tokens_per_rank, hidden, intermediate, num_experts, topk, ep_size"


def run_workers(
    ep, *worker_args, timeout=1800, rendezvous=("--standalone",), log_path=None
):
    """Run a single-node torchrun job and reap its process group on timeout."""
    command = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        *rendezvous,
        f"--nproc-per-node={ep}",
        *worker_args,
    ]
    if log_path is None:
        output = nullcontext(subprocess.PIPE)
    else:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        output = log_path.open("w")
    with output as stdout:
        with subprocess.Popen(
            command,
            stdout=stdout,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
        ) as process:
            try:
                log, _ = process.communicate(timeout=timeout)
            except BaseException:
                with suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGKILL)
                process.wait()
                raise
    if process.returncode:
        detail = f"see {log_path}" if log_path is not None else log
        raise RuntimeError(f"MegaMoE workers failed ({process.returncode}): {detail}")
    return log


def run_ascend_workers(ep, module, directory):
    directory = Path(directory)
    run_workers(
        ep,
        "-m",
        module,
        "--ascend-worker",
        str(directory),
        rendezvous=("--standalone", "--local-addr=127.0.0.1"),
        log_path=directory / "workers.log",
    )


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


def require_ascend(ep):
    import pytest

    try:
        import shmem  # noqa: F401
        import torch_npu  # noqa: F401
    except ModuleNotFoundError as error:
        pytest.skip(f"optional MegaMoE dependency missing: {error.name}")
    if not torch.npu.is_available() or torch.npu.device_count() < ep:
        pytest.skip(f"MegaMoE requires {ep} visible NPUs")


def load_ascend_shapes(path):
    import yaml

    with open(path) as stream:
        document = yaml.safe_load(stream)
    if not isinstance(document, dict) or "megamoe" not in document:
        raise ValueError("shape file must contain a megamoe section")
    section = document["megamoe"]
    if not isinstance(section, dict) or section.get("dtype", "bfloat16") != "bfloat16":
        raise ValueError("megamoe supports BF16 shape files only")
    shapes = section.get("shapes")
    if not isinstance(shapes, (list, tuple)) or not shapes:
        raise ValueError("megamoe requires a non-empty shape list")
    result = []
    for shape in shapes:
        if (
            not isinstance(shape, (list, tuple))
            or len(shape) != 6
            or any(type(value) is not int for value in shape)
            or shape[0] < 0
            or any(value <= 0 for value in shape[1:])
        ):
            raise ValueError(
                f"expected nonnegative tokens and five positive integers ({SHAPE_DESC}): {shape}"
            )
        _, _, _, experts, topk, ep = shape
        if ep not in (2, 4, 8) or experts % ep or topk > experts:
            raise ValueError(f"invalid expert partition/topk/EP: {shape}")
        if tuple(shape) in result:
            raise ValueError(f"duplicate megamoe shape: {shape}")
        result.append(tuple(shape))
    return result


def shmem_rendezvous():
    """Choose a free single-node SHMEM port and share it with all workers."""
    import torch.distributed as dist

    endpoint = [None]
    if dist.get_rank() == 0:
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            endpoint[0] = f"tcp://127.0.0.1:{listener.getsockname()[1]}"
    dist.broadcast_object_list(endpoint, src=0)
    return endpoint[0]


def make_ascend_inputs(shape, seed, rank, routing="random"):

    tokens, hidden, intermediate, experts, topk, ep = shape
    generator = torch.Generator(device="cpu").manual_seed(seed + 1200 + rank)
    w1 = [
        torch.randn(hidden, intermediate * 2, generator=generator, dtype=torch.bfloat16)
        * 0.02
        for _ in range(experts // ep)
    ]
    w2 = [
        torch.randn(intermediate, hidden, generator=generator, dtype=torch.bfloat16)
        * 0.02
        for _ in range(experts // ep)
    ]
    x = torch.randn(tokens, hidden, generator=generator, dtype=torch.bfloat16) * 0.1
    ids = (
        torch.rand(tokens, experts, generator=generator).topk(topk, dim=1).indices.int()
    )
    if routing == "balanced":
        ids = (
            (torch.arange(tokens)[:, None] * topk + torch.arange(topk)) % experts
        ).int()
    elif routing in ("remote", "hotspot"):
        if topk > experts // ep:
            raise ValueError("single-rank routing requires topk <= local experts")
        target = (rank + 1) % ep if routing == "remote" else 0
        ids = torch.arange(topk) + target * (experts // ep)
        ids = ids.expand(tokens, topk).contiguous().int()
    probs = torch.softmax(torch.randn(tokens, topk, generator=generator), dim=1)
    # CPU fixtures keep device RNG out of accuracy/benchmark setup.
    return (
        x.to("npu"),
        ids.to("npu"),
        probs.to("npu"),
        [w.to("npu") for w in w1],
        [w.to("npu") for w in w2],
    )


def ascend_reference(inputs, shape, rank):
    """Compute every output from original tensors in FP32, independent of CANN."""
    import torch.distributed as dist

    x, ids, probs, w1, w2 = inputs
    _, hidden, _, experts, _, ep = shape
    gathered = [None] * ep
    dist.all_gather_object(gathered, tuple(t.cpu() for t in (x, ids, probs)))
    lengths = [values[0].shape[0] for values in gathered]
    gathered = [
        torch.cat([values[j] for values in gathered]).to(x.device) for j in range(3)
    ]
    xs, routes, weights = gathered
    output = torch.zeros(sum(lengths), hidden, dtype=torch.float32, device=x.device)
    for local in range(experts // ep):
        row, slot = torch.where(routes == rank * (experts // ep) + local)
        if row.numel():
            gate, up = (xs[row].float() @ w1[local].float()).chunk(2, dim=1)
            partial = (torch.nn.functional.silu(gate) * up) @ w2[local].float()
            output.index_add_(0, row, partial * weights[row, slot, None])
    if sum(lengths):
        dist.all_reduce(output)
    counts = torch.bincount(routes.flatten().long(), minlength=experts).int()
    return (
        output[sum(lengths[:rank]) : sum(lengths[: rank + 1])],
        counts[rank * (experts // ep) : (rank + 1) * (experts // ep)],
    )


def check_ascend_output(result, expected, inputs):

    output, counts = result
    reference_output, reference_counts = expected
    assert output.shape == inputs[0].shape and output.dtype == torch.bfloat16
    assert torch.isfinite(output).all().item(), "non-finite output"
    assert counts.dtype == torch.int32 and counts.shape == reference_counts.shape
    assert counts.device == output.device
    assert torch.equal(counts, reference_counts), "expert counts differ"
    delta = output.float() - reference_output
    error = (delta.norm() / reference_output.norm().clamp_min(1e-12)).item()
    assert error < 0.03, f"relative L2 {error} >= 0.03"
    row_errors = delta.norm(dim=1) / reference_output.norm(dim=1).clamp_min(1e-12)
    maxrow = float(row_errors.max()) if output.shape[0] else 0.0
    assert maxrow < 0.03, f"maximum row relative L2 {maxrow} >= 0.03"
    return {
        "relative_l2": error,
        "max_row_relative_l2": maxrow,
        "expert_counts_match": True,
        "all_outputs_finite": True,
    }


__all__ = [
    "MtshmemRuntime",
    "MusaIpcRuntime",
    "SHAPE_DESC",
    "StandaloneNvshmem",
    "ascend_reference",
    "check_ascend_output",
    "configure_descriptor_allocator",
    "interleave_l1_gate_up_rows",
    "load_ascend_shapes",
    "make_ascend_inputs",
    "make_context",
    "pool_tokens",
    "require_ascend",
    "run_ascend_workers",
    "run_workers",
    "shmem_rendezvous",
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


def mthreads_workspace_plan(tokens, ranks, *, pool=None):
    """Use the same capacity calculation for the MUSA fixture and its tests."""
    from flaggems_vllm.runtime.backend._mthreads.mega.megamoe import workspace_plan

    return workspace_plan(tokens, ranks, pool=pool)


def prepare_mthreads_candidate(*args) -> Path:
    """Warm the chunk schedules and identify the kernel used for this run."""
    from flaggems_vllm.runtime.backend._mthreads.mega.megamoe import kernel

    kernel.prepare_megamoe_fp8(*args)
    return Path(kernel.__file__).resolve()


def make_mthreads_context(
    runtime: MtshmemRuntime | MusaIpcRuntime, case: Dict[str, Any]
) -> Dict[str, Any]:
    """Allocate worst-case chunk scratch independently of the frozen routing."""
    from flaggems_vllm.runtime.backend._mthreads.mega.megamoe import MegaMoEContext

    t, h = case["x"].shape
    world = runtime.world
    top, intermediate, experts = 8, 512, 256 // world
    plan = mthreads_workspace_plan(t, world)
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
