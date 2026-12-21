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

"""Shared Hygon INT8 MegaMoE setup, DUSHMEM runtime, and CPU reference helpers.

Centralizes canonical Qwen3.6 data loading, DUSHMEM symmetric workspace
lifecycle, weight/context construction, and the exact integer CPU reference so
both ``tests/test_megamoe.py`` and ``benchmark/test_megamoe.py`` depend one-way
on ``baseline/`` without cross-importing each other.
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import math
import os
import subprocess
from pathlib import Path

import torch
import torch.distributed as dist

DEFAULT_DATA_DIR = Path(
    os.environ.get(
        "FLAGGEMS_MEGAMOE_DATA_DIR",
        "/workspace/data/qwen36_int8/canonical",
    )
)
HOST_SOURCE = (
    Path(__file__).resolve().parents[1]
    / "src/flaggems_vllm/testing/megamoe_hygon_host.hip"
)
DEFAULT_HOST_LIBRARY = Path("/tmp/flaggems-vllm-megamoe-hygon-host.so")
SUPPORTED_WORLD_SIZES = (2, 4, 8)
MODEL_HIDDEN = 2048
MODEL_INTERMEDIATE = 512
MODEL_EXPERTS = 256
MODEL_TOP_K = 8
_ALIGNMENT = 256
_NUM_LOCAL_PHASES = 9
_NUM_RANK_PHASES = 2

# gfx936, canonical W8A8, two ranks x 16384 tokens x 2048 channels. Against
# native vLLM EP, |error| was 2^-14 at p99, 2^-13 at p99.9 and 2^-11 max.
# Allow one BF16 epsilon at scale. The maximum of |error| - rtol * |reference|
# was 3.6931e-4 near zero. Round up to the next power of two for atol.
W8A8_RTOL = 2**-7
VLLM_ATOL = 2**-11


def align(value: int, alignment: int = _ALIGNMENT) -> int:
    return (value + alignment - 1) // alignment * alignment


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def torch_load(path: Path):
    kwargs = {"map_location": "cpu", "weights_only": True}
    try:
        return torch.load(path, mmap=True, **kwargs)
    except TypeError:
        return torch.load(path, **kwargs)


def compile_host_library(output: Path, *, force: bool = False) -> Path:
    if (
        not force
        and output.is_file()
        and output.stat().st_mtime_ns >= HOST_SOURCE.stat().st_mtime_ns
    ):
        return output
    output.parent.mkdir(parents=True, exist_ok=True)
    command = [
        "/opt/dtk/bin/hipcc",
        "-shared",
        "-fPIC",
        "-fgpu-rdc",
        "--offload-arch=gfx936",
        "-O3",
        "-DHIP_ENABLE_WARP_SYNC_BUILTINS",
        "-mcode-object-version=4",
        "-I/opt/dtk/include",
        "-I/opt/dtk/include/dushmem",
        "-L/opt/dtk/lib/dushmem",
        "-Wl,-rpath,/opt/dtk/lib/dushmem",
        str(HOST_SOURCE),
        "-o",
        str(output),
        "-ldushmem_host",
        "-ldushmem_device",
    ]
    build = subprocess.run(command, capture_output=True, text=True)
    if build.returncode:
        raise RuntimeError(
            "failed to build the DUSHMEM shim:\n"
            f"command: {' '.join(command)}\n"
            f"stdout:\n{build.stdout}\nstderr:\n{build.stderr}"
        )
    return output


class DushmemRuntime:
    """Process-owned DUSHMEM state and one symmetric allocation."""

    def __init__(
        self,
        library: ctypes.CDLL,
        rank: int,
        world_size: int,
        local_rank: int,
        group=None,
    ):
        self.library = library
        self.rank = rank
        self.world_size = world_size
        self.local_rank = local_rank
        self.group = group
        self.allocation = ctypes.c_void_p()
        self.initialized = False
        self._configure_signatures()

    def _configure_signatures(self) -> None:
        lib = self.library
        lib.flaggems_megamoe_unique_id_nbytes.argtypes = []
        lib.flaggems_megamoe_unique_id_nbytes.restype = ctypes.c_size_t
        lib.flaggems_megamoe_get_unique_id.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        lib.flaggems_megamoe_get_unique_id.restype = ctypes.c_int
        lib.flaggems_megamoe_init.argtypes = [
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_size_t,
        ]
        lib.flaggems_megamoe_init.restype = ctypes.c_int
        lib.flaggems_megamoe_rank_info.argtypes = [
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
        ]
        lib.flaggems_megamoe_rank_info.restype = ctypes.c_int
        lib.flaggems_megamoe_is_single_node.argtypes = []
        lib.flaggems_megamoe_is_single_node.restype = ctypes.c_int
        lib.flaggems_megamoe_symmetric_alloc.argtypes = [
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_void_p),
        ]
        lib.flaggems_megamoe_symmetric_alloc.restype = ctypes.c_int
        lib.flaggems_megamoe_peer_pointer.argtypes = [ctypes.c_void_p, ctypes.c_int]
        lib.flaggems_megamoe_peer_pointer.restype = ctypes.c_void_p
        lib.flaggems_megamoe_symmetric_free.argtypes = [ctypes.c_void_p]
        lib.flaggems_megamoe_symmetric_free.restype = ctypes.c_int
        lib.flaggems_megamoe_finalize.argtypes = []
        lib.flaggems_megamoe_finalize.restype = ctypes.c_int

    def initialize(self) -> None:
        if os.environ.get("DUSHMEM_REMOTE_TRANSPORT") != "none":
            raise RuntimeError(
                "single-node MegaMoE requires DUSHMEM_REMOTE_TRANSPORT=none"
            )
        nbytes = int(self.library.flaggems_megamoe_unique_id_nbytes())
        if not 0 < nbytes <= 4096:
            raise RuntimeError(f"unexpected DUSHMEM unique-id size: {nbytes}")
        payload: bytes | None = None
        if self.rank == 0:
            buffer = ctypes.create_string_buffer(nbytes)
            status = self.library.flaggems_megamoe_get_unique_id(buffer, nbytes)
            if status:
                raise RuntimeError(f"dushmemx_get_uniqueid failed: {status}")
            payload = bytes(buffer.raw)
        objects = [payload]
        dist.broadcast_object_list(objects, src=0, group=self.group)
        payload = objects[0]
        if not isinstance(payload, bytes) or len(payload) != nbytes:
            raise RuntimeError("broadcast DUSHMEM unique ID is invalid")
        buffer = ctypes.create_string_buffer(payload, nbytes)
        status = self.library.flaggems_megamoe_init(
            self.rank,
            self.world_size,
            self.local_rank,
            buffer,
            nbytes,
        )
        if status:
            raise RuntimeError(f"DUSHMEM initialization failed: {status}")

        rank = ctypes.c_int()
        world = ctypes.c_int()
        local = ctypes.c_int()
        status = self.library.flaggems_megamoe_rank_info(
            ctypes.byref(rank), ctypes.byref(world), ctypes.byref(local)
        )
        observed = (rank.value, world.value, local.value)
        expected = (self.rank, self.world_size, self.local_rank)
        if status or observed != expected:
            raise RuntimeError(
                f"Torch/DUSHMEM identity mismatch: expected={expected}, observed={observed}"
            )
        if self.library.flaggems_megamoe_is_single_node() != 1:
            raise RuntimeError("all MegaMoE ranks must be in one DUSHMEM node team")
        self.initialized = True

    def allocate(self, nbytes: int) -> int:
        status = self.library.flaggems_megamoe_symmetric_alloc(
            nbytes, ctypes.byref(self.allocation)
        )
        if status or not self.allocation.value:
            raise RuntimeError(f"DUSHMEM symmetric allocation failed: {status}")
        return int(self.allocation.value)

    def peer_bases(self) -> list[int]:
        bases = []
        for peer in range(self.world_size):
            pointer = self.library.flaggems_megamoe_peer_pointer(self.allocation, peer)
            if not pointer:
                raise RuntimeError(f"rank {peer} is not directly peer-addressable")
            bases.append(int(pointer))
        return bases

    def close(self) -> None:
        if self.allocation.value:
            status = self.library.flaggems_megamoe_symmetric_free(self.allocation)
            if status:
                raise RuntimeError(f"DUSHMEM symmetric free failed: {status}")
            self.allocation = ctypes.c_void_p()
        if self.initialized:
            status = self.library.flaggems_megamoe_finalize()
            if status:
                raise RuntimeError(f"DUSHMEM finalize failed: {status}")
            self.initialized = False


def tensor_from_pointer(pointer: int, shape: tuple[int, ...], dtype, device):
    elements = math.prod(shape)
    storage = torch._C._construct_storage_from_data_pointer(
        pointer, device, elements * dtype.itemsize
    )
    return torch.empty(0, dtype=dtype, device=device).set_(storage).view(shape)


def load_canonical(
    data_dir: Path, rank: int, world_size: int, tokens: int, verify: bool
):
    manifest_path = data_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    shape = manifest["shape"]
    expected = {
        "hidden_size": MODEL_HIDDEN,
        "moe_intermediate_size": MODEL_INTERMEDIATE,
        "num_experts": MODEL_EXPERTS,
        "num_experts_per_tok": MODEL_TOP_K,
    }
    mismatches = {
        key: (shape.get(key), value)
        for key, value in expected.items()
        if int(shape.get(key, -1)) != value
    }
    if mismatches:
        raise ValueError(f"canonical model shape mismatch: {mismatches}")
    capacity = int(shape["tokens_per_rank_capacity"])
    if not 0 < tokens <= capacity:
        raise ValueError(f"tokens must be in [1,{capacity}], got {tokens}")

    files = manifest["files"]
    shared_path = data_dir / files["shared"]["name"]
    experts_path = data_dir / files["experts"]["name"]
    if verify:
        for key, path in (("shared", shared_path), ("experts", experts_path)):
            expected_hash = files[key].get("sha256")
            if expected_hash and sha256(path) != expected_hash:
                raise ValueError(f"SHA256 mismatch for {path}")
    shared = torch_load(shared_path)
    experts = torch_load(experts_path)
    experts_per_rank = MODEL_EXPERTS // world_size
    begin = rank * experts_per_rank
    end = begin + experts_per_rank
    local = {name: tensor[begin:end] for name, tensor in experts.items()}
    return manifest, shared, local


def make_weights(local: dict[str, torch.Tensor], device, block_k: int = 128):
    from flaggems_vllm.runtime.backend._hygon.mega.megamoe.api import MegaMoEWeights

    def pack(w):
        # One conversion per weight at model load, outside the forward timer.
        e, n, k = w.shape
        return (
            w.reshape(e, n, k // block_k, block_k)
            .transpose(1, 2)
            .contiguous()
            .to(device)
        )

    w13 = local["l1_weight_int8"]
    w13_scale = local["l1_weight_scale"].reshape(w13.shape[0], 2 * MODEL_INTERMEDIATE)
    return MegaMoEWeights(
        w1_gate_t=pack(w13[:, :MODEL_INTERMEDIATE]),
        w1_up_t=pack(w13[:, MODEL_INTERMEDIATE:]),
        w2_t=pack(local["l2_weight_int8"]),
        w1_gate_scale=w13_scale[:, :MODEL_INTERMEDIATE].contiguous().to(device),
        w1_up_scale=w13_scale[:, MODEL_INTERMEDIATE:].contiguous().to(device),
        w2_scale=local["l2_weight_scale"]
        .reshape(w13.shape[0], MODEL_HIDDEN)
        .contiguous()
        .to(device),
    )


def symmetric_workspace(runtime: DushmemRuntime, tokens: int, device):
    definitions = (
        ("q_local", (tokens, MODEL_HIDDEN), torch.int8, "q_table"),
        ("qscale_local", (tokens,), torch.float32, "qscale_table"),
        ("ids_local", (tokens, MODEL_TOP_K), torch.int32, "ids_table"),
        (
            "route_weights_local",
            (tokens, MODEL_TOP_K),
            torch.float32,
            "route_weights_table",
        ),
        (
            "partials_local",
            (tokens, MODEL_TOP_K, MODEL_HIDDEN),
            torch.bfloat16,
            "partials_table",
        ),
        (
            "flags_local",
            (_NUM_RANK_PHASES, runtime.world_size),
            torch.int32,
            "flag_table",
        ),
    )
    offsets = {}
    cursor = 0
    for local_name, shape, dtype, table_name in definitions:
        cursor = align(cursor)
        offsets[local_name] = (cursor, shape, dtype, table_name)
        cursor += math.prod(shape) * dtype.itemsize
    base = runtime.allocate(align(cursor))
    peer_bases = runtime.peer_bases()
    values = {}
    for local_name, (offset, shape, dtype, table_name) in offsets.items():
        values[local_name] = tensor_from_pointer(base + offset, shape, dtype, device)
        values[table_name] = torch.tensor(
            [peer_base + offset for peer_base in peer_bases],
            dtype=torch.int64,
            device=device,
        )
    return values


def make_context(runtime: DushmemRuntime, tokens: int, device, ncta: int, spins: int):
    from flaggems_vllm.runtime.backend._hygon.mega.megamoe.api import (
        MegaMoEContext,
        default_tile_config,
    )

    tile = default_tile_config(tokens)
    symmetric = symmetric_workspace(runtime, tokens, device)
    experts_per_rank = MODEL_EXPERTS // runtime.world_size
    total_tokens = runtime.world_size * tokens
    total_routes = total_tokens * MODEL_TOP_K
    ni = MODEL_INTERMEDIATE // tile.block_n
    empty = lambda shape, dtype: torch.empty(shape, dtype=dtype, device=device)
    zeros = lambda shape, dtype: torch.zeros(shape, dtype=dtype, device=device)
    properties = torch.cuda.get_device_properties(device)
    architecture = getattr(properties, "gcnArchName", "gfx936")
    return MegaMoEContext(
        rank=runtime.rank,
        world_size=runtime.world_size,
        tokens_per_rank=tokens,
        hidden_size=MODEL_HIDDEN,
        intermediate_size=MODEL_INTERMEDIATE,
        num_experts=MODEL_EXPERTS,
        top_k=MODEL_TOP_K,
        architecture=architecture,
        ncta=ncta,
        sync_max_spins=spins,
        tile=tile,
        **symmetric,
        expert_counts=zeros((experts_per_rank,), torch.int32),
        expert_offsets=zeros((experts_per_rank + 1,), torch.int32),
        expert_write=zeros((experts_per_rank,), torch.int32),
        expert_block_offsets=zeros((experts_per_rank + 1,), torch.int32),
        route_queue=empty((total_routes,), torch.int32),
        gathered_q=empty((total_tokens, MODEL_HIDDEN), torch.int8),
        block_to_expert=empty((total_routes,), torch.int32),
        gathered_qscale=empty((total_tokens,), torch.float32),
        queue_route_weight=empty((total_routes,), torch.float32),
        activation_tmp=empty((total_routes, MODEL_INTERMEDIATE), torch.bfloat16),
        activation_amax=empty((total_routes, ni), torch.float32),
        q2=empty((total_routes, MODEL_INTERMEDIATE), torch.int8),
        q2_scale=empty((total_routes,), torch.float32),
        owner_accum=empty((1,), torch.float32),
        phase_done=zeros((_NUM_LOCAL_PHASES, ncta), torch.int32),
        phase_released=zeros((_NUM_LOCAL_PHASES,), torch.int32),
        rank_released=zeros((_NUM_RANK_PHASES,), torch.int32),
        sync_status=zeros((1,), torch.int32),
        output=empty((tokens, MODEL_HIDDEN), torch.bfloat16),
    )


@torch.no_grad()
def cpu_reference(
    shared: dict[str, torch.Tensor],
    local: dict[str, torch.Tensor],
    rank: int,
    world_size: int,
    tokens: int,
):
    """Compute a small exact integer reference and sum owner contributions."""

    experts_per_rank = MODEL_EXPERTS // world_size
    expert_begin = rank * experts_per_rank
    expert_end = expert_begin + experts_per_rank
    result = torch.zeros(
        (world_size, tokens, MODEL_HIDDEN), dtype=torch.float32, device="cpu"
    )
    w13 = local["l1_weight_int8"]
    s13 = local["l1_weight_scale"].reshape(experts_per_rank, 2 * MODEL_INTERMEDIATE)
    w2 = local["l2_weight_int8"]
    s2 = local["l2_weight_scale"].reshape(experts_per_rank, MODEL_HIDDEN)

    for source_rank in range(world_size):
        for token in range(tokens):
            q1 = shared["input_int8"][source_rank, token].to(torch.int32)
            q1_scale = shared["input_scales"][source_rank, token].float()
            for slot in range(MODEL_TOP_K):
                expert = int(shared["topk_idx"][source_rank, token, slot])
                if not expert_begin <= expert < expert_end:
                    continue
                local_expert = expert - expert_begin
                gu = torch.mv(w13[local_expert].to(torch.int32), q1).float()
                gu = (gu * q1_scale * s13[local_expert]).bfloat16()
                gate = gu[:MODEL_INTERMEDIATE].float()
                up = gu[MODEL_INTERMEDIATE:].float()
                activation = (
                    torch.nn.functional.silu(gate).bfloat16().float() * up
                ).bfloat16()
                absolute_max = activation.float().abs().max()
                scale = absolute_max / 127.0 if absolute_max > 0 else torch.tensor(1.0)
                q2 = (
                    torch.round(activation.float() / scale)
                    .clamp(-127, 127)
                    .to(torch.int32)
                )
                partial = torch.mv(w2[local_expert].to(torch.int32), q2).float()
                route_weight = shared["topk_weights"][source_rank, token, slot]
                partial = (partial * scale * s2[local_expert] * route_weight).bfloat16()
                result[source_rank, token].add_(partial.float())
    dist.all_reduce(result, op=dist.ReduceOp.SUM)
    return result[rank].bfloat16()
