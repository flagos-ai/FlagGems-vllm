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

"""Standalone PPU MegaMoE support for tests and benchmarks."""

from __future__ import annotations

import ctypes
import ctypes.util
import os
from pathlib import Path

import torch
import triton
import triton.language as tl

import flaggems_vllm

# This helper is imported by the shared NVIDIA and Hygon test entry points.
if flaggems_vllm.vendor_name == "thead":
    from triton.language.extra.cuda import libdevice

    from flaggems_vllm.runtime.backend._thead.mega import megamoe as api


class _SailshmemUniqueId(ctypes.Structure):
    _fields_ = [
        ("version", ctypes.c_int),
        ("id", ctypes.c_void_p),
        ("rank", ctypes.c_int),
        ("world_size", ctypes.c_int),
    ]


class _SailshmemInitArgs(ctypes.Structure):
    _fields_ = [
        ("version", ctypes.c_int),
        ("unique_id", _SailshmemUniqueId),
        ("content", ctypes.c_char * 96),
    ]


class _SailshmemInitAttr(ctypes.Structure):
    _fields_ = [
        ("version", ctypes.c_int),
        ("mpi_comm", ctypes.c_void_p),
        ("args", _SailshmemInitArgs),
    ]


def _load_sailshmem():
    """Locate the PPU SDK or system installation without changing the process environment."""
    sdk = Path(os.environ.get("PPU_SDK", "/usr/local/PPU_SDK"))
    roots = [
        Path(os.environ[key])
        for key in ("SAILSHMEM_HOME", "SAILSHMEM_DIR", "NVSHMEM_DIR")
        if os.environ.get(key)
    ]
    roots.append(sdk / "sailSHMEM")
    # The SDK bundles the MPI bootstrap plugin next to the host library.
    for root in roots:
        for subdir in ("lib", "lib64", "lib/x86_64-linux-gnu"):
            for soname in ("libnvshmem_host.so", "libnvshmem_host.so.2"):
                path = root / subdir / soname
                if path.is_file():
                    return ctypes.CDLL(str(path), mode=ctypes.RTLD_GLOBAL)

    name = ctypes.util.find_library("nvshmem_host") or "libnvshmem_host.so"
    try:
        return ctypes.CDLL(name, mode=ctypes.RTLD_GLOBAL)
    except OSError as exc:
        raise RuntimeError(
            "PPU MegaMoE requires sailSHMEM with MPI bootstrap. Install "
            "eic-sailshmem or set SAILSHMEM_HOME to the SDK's sailSHMEM "
            f"directory. Could not load {name}: {exc}"
        ) from exc


class StandaloneSailshmem:
    """Test-side owner of the installed sailSHMEM host ABI, without a C++ shim."""

    def __init__(self, config):
        self.rank = int(os.environ.get("OMPI_COMM_WORLD_RANK", "0"))
        self.world_size = int(os.environ.get("OMPI_COMM_WORLD_SIZE", "1"))
        local_rank = int(os.environ.get("OMPI_COMM_WORLD_LOCAL_RANK", "0"))
        self.device = torch.device("cuda", local_rank)
        torch.cuda.set_device(self.device)
        if self.world_size != config.num_ranks:
            raise ValueError("MPI world size does not match --num-ranks")
        self.library = None
        self.allocations = []
        if self.world_size == 1:
            return
        self.library = _load_sailshmem()
        signatures = {
            "nvshmemx_hostlib_init_attr": (
                [ctypes.c_uint, ctypes.c_void_p],
                ctypes.c_int,
            ),
            "nvshmem_my_pe": ([], ctypes.c_int),
            "nvshmem_n_pes": ([], ctypes.c_int),
            "nvshmem_malloc": ([ctypes.c_size_t], ctypes.c_void_p),
            "nvshmem_ptr": ([ctypes.c_void_p, ctypes.c_int], ctypes.c_void_p),
            "nvshmem_free": ([ctypes.c_void_p], None),
            "nvshmem_barrier_all": ([], None),
            "nvshmemx_barrier_all_on_stream": ([ctypes.c_void_p], None),
            "nvshmemx_hostlib_finalize": ([], None),
        }
        for symbol, (arguments, result) in signatures.items():
            function = getattr(self.library, symbol)
            function.argtypes, function.restype = arguments, result
        attr = _SailshmemInitAttr()
        # Version 1 of the installed sailSHMEM host ABI, also used by the SDK bridge.
        attr.version = (1 << 16) + ctypes.sizeof(attr)
        attr.args.version = (1 << 16) + ctypes.sizeof(attr.args)
        attr.args.unique_id.version = (1 << 16) + ctypes.sizeof(attr.args.unique_id)
        attr.args.unique_id.rank = attr.args.unique_id.world_size = -1
        status = self.library.nvshmemx_hostlib_init_attr(0, ctypes.byref(attr))
        if status:
            raise RuntimeError(f"sailSHMEM initialization failed: {status}")
        if (self.library.nvshmem_my_pe(), self.library.nvshmem_n_pes()) != (
            self.rank,
            self.world_size,
        ):
            raise RuntimeError("sailSHMEM rank mapping does not match MPI")

    def allocate(self, sizes):
        if self.library is None:
            return None
        tables = {}
        for name, size in sizes.items():
            self.library.nvshmem_barrier_all()
            pointer = self.library.nvshmem_malloc(size)
            if not pointer:
                raise MemoryError(f"sailSHMEM allocation failed: {name} ({size} bytes)")
            self.allocations.append(pointer)
            self.library.nvshmem_barrier_all()
            peers = [
                (
                    pointer
                    if peer == self.rank
                    else self.library.nvshmem_ptr(pointer, peer)
                )
                for peer in range(self.world_size)
            ]
            if not all(peers):
                raise RuntimeError("all EP peers must be directly addressable")
            tables[name] = torch.tensor(peers, device=self.device, dtype=torch.int64)
        return tables

    def barrier(self, stream):
        if self.library is not None:
            self.library.nvshmemx_barrier_all_on_stream(ctypes.c_void_p(stream))

    def synchronize(self):
        torch.cuda.synchronize(self.device)
        if self.library is not None:
            self.library.nvshmem_barrier_all()

    def close(self):
        self.synchronize()
        if self.library is not None:
            for pointer in reversed(self.allocations):
                self.library.nvshmem_free(pointer)
            self.library.nvshmemx_hostlib_finalize()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        if exc_type is None:
            self.close()


class _LocalView:
    """Non-owning CUDA view of one local sailSHMEM allocation."""

    def __init__(self, addr, shape, typestr):
        self.__cuda_array_interface__ = dict(
            shape=shape, typestr=typestr, data=(addr, False), version=2
        )


def ppu_input_views(context):
    """Map caller-owned inputs once before capture. Lifetime is the EP runtime."""
    config = context.config
    t, ep = config.tokens, config.num_ranks

    def view(table, shape, typestr):
        addr = table[config.rank].item()
        array = _LocalView(addr, shape, typestr)
        tensor = torch.as_tensor(array, device=context.device)
        if tensor.data_ptr() != addr:
            raise RuntimeError("PPU input view must alias the symmetric allocation")
        return tensor

    tok, sf, routes = context.tables[:3]
    return (
        view(tok, (t, 2048), "|i1"),
        view(sf, (ep, t, 1), "<f4"),
        view(routes, (ep, t, 8), "<i4"),
    )


@triton.jit
def _pre_dispatch(X, Ids, Q, SfTab, IdTab, pe, t, EP: tl.constexpr):
    # Prepare inputs only. Mirror copies and return-weight transfers stay
    # in the timed operator. One FP32 scale covers all 2048 columns.
    i = tl.program_id(0)
    if i < tl.cdiv(t * 8, 256) * EP:
        d = i // EP * 256 + tl.arange(0, 256)
        ids = tl.load(Ids + d, mask=d < t * 8, other=-1).to(tl.int32)
        route = tl.load(IdTab + i % EP).to(tl.pointer_type(tl.int32))
        tl.store(route + pe * t * 8 + d, ids, mask=d < t * 8)
    if i < t:
        off = i * 2048 + tl.arange(0, 2048)
        v = tl.load(X + off).to(tl.float32)
        peak = tl.maximum(tl.max(tl.abs(v), 0), 1e-6)
        inv = tl.div_rn(1.0, peak) * 127.0
        tl.store(Q + off, libdevice.rint(v * inv).to(tl.int8))
        sf = tl.load(SfTab + tl.arange(0, EP)).to(tl.pointer_type(tl.float32))
        tl.store(sf + pe * t + i, peak * (1.0 / 127.0))


def pre_dispatch(context, x, ids, quantized):
    """Prepare the benchmark inputs on every replay before the start event."""
    t, ep = context.config.tokens, context.config.num_ranks
    _, sf, routes = context.tables[:3]
    grid = max(t, triton.cdiv(t, 32) * ep)
    _pre_dispatch[(grid,)](
        x, ids, quantized, sf, routes, context.config.rank, t, EP=ep, num_warps=4
    )


def reference_int8_moe(quantized, scales, w1, s1, w2, s2, router, ids):
    """CPU reference for INT8 activations and unpacked INT8 expert weights."""
    output = torch.zeros_like(quantized, dtype=torch.float32)
    for expert in range(w1.shape[0]):
        tokens, slots = torch.where(ids == expert)
        if not tokens.numel():
            continue
        first = quantized[tokens].float() @ w1[expert].float().T
        gate, up = (first * scales[tokens] * s1[expert].T).chunk(2, dim=-1)
        activated = (gate * torch.sigmoid(gate) * up).bfloat16().float()
        # The second quantizer truncates towards zero, unlike the input quantizer.
        scale = activated.abs().amax(-1, keepdim=True).clamp_min(1e-10) * (1.0 / 127.0)
        hidden = (activated / scale).to(torch.int8)
        second = hidden.float() @ w2[expert].float().T
        values = (second * scale * s2[expert].T).bfloat16().float()
        output.index_add_(0, tokens, values * router[tokens, slots, None])
    return output.bfloat16()


def make_ppu_cpu_inputs(config):
    """Use the same seeded global inputs on every rank, without external datasets."""
    generator = torch.Generator().manual_seed(1234)
    world, t, h, i, e, k = (
        config.num_ranks,
        config.tokens,
        config.hidden,
        config.intermediate,
        config.num_experts,
        config.topk,
    )
    return dict(
        x=torch.randn(world, t, h, generator=generator).bfloat16(),
        ids=torch.topk(
            torch.randn(world, t, e, generator=generator), k, dim=-1
        ).indices,
        router=torch.rand(world, t, k, generator=generator),
        w1=torch.randint(-8, 9, (e, 2 * i, h), generator=generator, dtype=torch.int8),
        s1=torch.rand(e, 2 * i, 1, generator=generator) * 0.02 + 0.01,
        w2=torch.randint(-8, 9, (e, h, i), generator=generator, dtype=torch.int8),
        s2=torch.rand(e, h, 1, generator=generator) * 0.02 + 0.01,
    )


def make_ppu_context(config, runtime, peer_tables=None):
    """Create a collective context with optional caller-owned symmetric tables."""
    if (config.rank, config.num_ranks) != (runtime.rank, runtime.world_size):
        raise ValueError("MegaMoE rank or world size does not match sailSHMEM")
    if peer_tables is None:
        peer_tables = runtime.allocate(api.MegaMoEContext.peer_buffer_sizes(config))
    return api.MegaMoEContext(config, runtime.device, peer_tables, runtime.barrier)


def assert_relative_l2(actual, reference):
    difference = (actual.double() - reference.double()).square().sum()
    denominator = reference.double().square().sum().clamp_min(1e-30)
    error = (difference / denominator).sqrt().item()
    assert error < 0.005, f"relative L2 error {error:.6f} exceeds 0.005"
