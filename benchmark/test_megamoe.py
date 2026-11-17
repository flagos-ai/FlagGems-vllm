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

"""Shared multi-rank MegaMoE benchmark for NVIDIA and Hygon backends.

The NVIDIA worker owns distributed/NVSHMEM setup and input prepacking.  The
Hygon worker owns the corresponding DUSHMEM lifecycle and may also compare the
candidate with vLLM native expert parallelism.  Both paths keep communication,
expert compute, and the final combine inside the measured operator boundary.

Run the Hygon path with ``torchrun --module``::

    DUSHMEM_REMOTE_TRANSPORT=none PYTHONPATH=src:. \
      python -m torch.distributed.run --standalone --nproc-per-node=8 \
      --module benchmark.test_megamoe \
      --master-addr=127.0.0.1 --master-port=29500 \
      --world-size 8 --tokens 512 \
      --data-dir /workspace/data/qwen36_int8/canonical \
      --warmup 20 --iterations 100 --output /tmp/megamoe-np8-t512.json

The canonical Qwen3.6 bundle is the same ``INT8 A1 + FP32 scale + TopK``
contract used by the migrated kernel. Correctness uses a deliberately small
CPU integer reference before the performance loop; it is never timed.

Add ``--compare-vllm-eager --repeats 5`` to measure the operator and the
included vLLM 0.18.1 native-EP eager baseline in the same ``torchrun``. That
paired mode excludes qA1/router from both paths, keeps dynamic qA2 inside both
timed regions, alternates trial order, and reports ``baseline / candidate``.
Graph comparison is intentionally unsupported because the caller-owned epoch
is advanced on the host for every MegaMoE collective launch.
"""

from __future__ import annotations

import argparse
import ctypes
import ctypes.util
import faulthandler
import hashlib
import json
import math
import os
import re
import shutil
import signal
import socket
import statistics
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

# FlagTree's raw CUDA cache must be private to each worker process. Establish
# this before importing Triton through the benchmark harness or MegaMoE module.
_IS_WORKER = "--worker" in sys.argv
_IS_PPU_WORKER = _IS_WORKER and "--ppu" in sys.argv
if _IS_WORKER:
    _local_rank = os.environ.get(
        "OMPI_COMM_WORLD_LOCAL_RANK" if _IS_PPU_WORKER else "LOCAL_RANK", "0"
    )
    if not _IS_PPU_WORKER:
        _cache_root = Path(
            os.environ.get("TRITON_CACHE_DIR", Path.home() / ".triton" / "cache")
        )
        os.environ["TRITON_CACHE_DIR"] = str(
            _cache_root.parent / f"{_cache_root.name}-megamoe-rank-{_local_rank}"
        )
elif "LOCAL_RANK" in os.environ:
    _cache_root = os.environ.get(
        "FLAGGEMS_MEGAMOE_CACHE_ROOT",
        "/tmp/flaggems-vllm-megamoe-cache",
    )
    os.environ.setdefault(
        "TRITON_CACHE_DIR",
        os.path.join(_cache_root, f"rank-{os.environ['LOCAL_RANK']}"),
    )

import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402
import triton  # noqa: E402
import triton.language as tl  # noqa: E402

if _IS_WORKER:
    torch.cuda.set_device(int(_local_rank))

import pytest  # noqa: E402

import flaggems_vllm  # noqa: E402
from flaggems_vllm.testing.megamoe import StandaloneNvshmem  # noqa: E402
from flaggems_vllm.testing.megamoe import (  # noqa: E402
    configure_descriptor_allocator,
    interleave_l1_gate_up_rows,
    make_context,
    pool_tokens,
)

from . import base  # noqa: E402
from .conftest import Config  # noqa: E402
from .consts import DEFAULT_WARMUP_TIME  # noqa: E402
from .consts import DEFAULT_ITER_TIME, BenchLevel, BenchMode  # noqa: E402

OP_NAME = "megamoe"
NUM_RANKS = 8
STAGES = 4
CORE_TOKENS = (1, 64, 128, 256, 512, 2048, 16384)
COMPREHENSIVE_TOKENS = (
    1,
    2,
    4,
    8,
    16,
    *range(24, 257, 8),
    *range(272, 513, 16),
    2048,
    16384,
)
DEFAULT_WARMUP = 10
DEFAULT_ITERS = 30
DEFAULT_TIMEOUT_S = 1800
DEFAULT_MAX_RECV = 4096
_RESULT = re.compile(
    r"MEGAMOE_RESULT scope=kernel rank=(\d+) world=(\d+) latency_us=([0-9.]+)"
)


@dataclass(frozen=True)
class _BenchmarkConfig:
    num_ranks: int
    tokens: int
    hidden: int
    intermediate: int
    num_experts: int
    topk: int
    stages: int
    warmup: int
    iterations: int
    timeout: int = DEFAULT_TIMEOUT_S
    max_recv: int = DEFAULT_MAX_RECV


def _make_inputs(config: _BenchmarkConfig, runtime: StandaloneNvshmem):
    rank = runtime.rank
    world_size = runtime.world_size
    device = runtime.device
    experts_per_rank = config.num_experts // world_size
    n_l1_tiles = config.intermediate // 64
    n_l2_tiles = config.hidden // 128
    n_k1_tiles = config.hidden // 128
    n_k2_tiles = config.intermediate // 128
    scale_columns = config.hidden // 128
    fp8 = torch.float8_e4m3fn

    cpu_generator = torch.Generator().manual_seed(1234)
    scores = torch.randn(
        world_size * config.tokens,
        config.num_experts,
        generator=cpu_generator,
    )
    topk_all = torch.topk(
        scores, config.topk, dim=-1, largest=True, sorted=False
    ).indices.reshape(world_size, config.tokens, config.topk)
    x = torch.randn(config.tokens, config.hidden, generator=cpu_generator) * 0.5
    x = x.to(device=device, dtype=fp8)
    x_scales = (
        torch.rand(config.tokens, scale_columns, generator=cpu_generator).mul_(0.5)
        + 0.5
    ).to(device)
    topk_weights = (
        torch.rand(config.tokens, config.topk, generator=cpu_generator).mul_(0.8) + 0.2
    ).to(device)

    gpu_generator = torch.Generator(device=device).manual_seed(9000 + rank)
    w1 = torch.randn(
        experts_per_rank,
        n_l1_tiles * 128,
        config.hidden,
        generator=gpu_generator,
        device=device,
    ).mul_(0.4)
    w1 = interleave_l1_gate_up_rows(w1.to(fp8))
    w1_scales = (
        torch.rand(
            experts_per_rank,
            n_l1_tiles,
            n_k1_tiles,
            generator=gpu_generator,
            device=device,
        ).mul_(0.4)
        + 0.3
    )
    w2 = torch.randn(
        experts_per_rank,
        n_l2_tiles * 128,
        config.intermediate,
        generator=gpu_generator,
        device=device,
    ).mul_(0.4)
    w2 = w2.to(fp8)
    w2_scales = (
        torch.rand(
            experts_per_rank,
            n_l2_tiles,
            n_k2_tiles,
            generator=gpu_generator,
            device=device,
        ).mul_(0.4)
        + 0.3
    )

    return (
        x,
        x_scales,
        topk_all[rank].to(device),
        topk_weights,
        w1,
        w1_scales,
        w2,
        w2_scales,
        topk_all,
    )


def _run_worker(config: _BenchmarkConfig) -> None:
    from flaggems_vllm.runtime.backend._nvidia.hopper.ops.megamoe import megamoe_fp8

    assert config.num_experts % config.num_ranks == 0
    with StandaloneNvshmem() as runtime:
        assert runtime.world_size == config.num_ranks
        configure_descriptor_allocator(runtime.device)
        inputs = _make_inputs(config, runtime)
        pool_size = pool_tokens(inputs[-1], config)
        context = make_context(config, runtime, pool_size)
        output = torch.empty(
            (config.tokens, config.hidden),
            dtype=torch.bfloat16,
            device=runtime.device,
        )
        operands = (*inputs[:-1], context, output)

        for _ in range(config.warmup):
            megamoe_fp8(*operands, stages=config.stages)
        torch.cuda.synchronize(runtime.device)

        samples = []
        for _ in range(config.iterations):
            runtime.arm_kernel_timing()
            megamoe_fp8(*operands, stages=config.stages)
            samples.append(runtime.finish_kernel_timing())

        latency = sum(samples) / len(samples)
        print(
            f"MEGAMOE_RESULT scope=kernel rank={runtime.rank} "
            f"world={runtime.world_size} "
            f"latency_us={latency:.3f}",
            flush=True,
        )


def _worker_arguments(config: _BenchmarkConfig) -> list[str]:
    arguments = [
        "--worker",
        "--num-ranks",
        str(config.num_ranks),
        "--tokens",
        str(config.tokens),
        "--hidden",
        str(config.hidden),
        "--intermediate",
        str(config.intermediate),
        "--num-experts",
        str(config.num_experts),
        "--topk",
        str(config.topk),
        "--stages",
        str(config.stages),
        "--warmup",
        str(config.warmup),
        "--iterations",
        str(config.iterations),
        "--max-recv",
        str(config.max_recv),
    ]
    return arguments


def _launch_megamoe(config: _BenchmarkConfig) -> float:
    command = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nproc-per-node",
        str(config.num_ranks),
        "--module",
        "benchmark.test_megamoe",
        *_worker_arguments(config),
    ]
    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    )
    try:
        stdout, _ = process.communicate(timeout=config.timeout)
    except BaseException:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
        raise
    if process.returncode:
        raise subprocess.CalledProcessError(process.returncode, command, output=stdout)
    latencies = {
        int(rank): float(latency) / 1e3
        for rank, world, latency in _RESULT.findall(stdout)
        if int(world) == config.num_ranks
    }
    if set(latencies) != set(range(config.num_ranks)):
        raise RuntimeError(f"missing rank results:\n{stdout}")
    return max(latencies.values())


def _launch_hygon_megamoe(config: _BenchmarkConfig) -> float:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(("127.0.0.1", 0))
        master_port = listener.getsockname()[1]
    command = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--master-addr",
        "127.0.0.1",
        "--master-port",
        str(master_port),
        "--nproc-per-node",
        str(config.num_ranks),
        "--module",
        "benchmark.test_megamoe",
        "--world-size",
        str(config.num_ranks),
        "--tokens",
        str(config.tokens),
        "--data-dir",
        str(DEFAULT_DATA_DIR),
        "--warmup",
        str(config.warmup),
        "--iterations",
        str(config.iterations),
    ]
    environment = os.environ.copy()
    environment.setdefault("DUSHMEM_REMOTE_TRANSPORT", "none")
    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
        env=environment,
    )
    try:
        stdout, _ = process.communicate(timeout=config.timeout)
    except BaseException:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
        raise
    if process.returncode:
        raise subprocess.CalledProcessError(process.returncode, command, output=stdout)
    latencies = {
        int(rank): float(latency) / 1e3
        for rank, world, latency in _RESULT.findall(stdout)
        if int(world) == config.num_ranks
    }
    if set(latencies) != set(range(config.num_ranks)):
        raise RuntimeError(f"missing Hygon rank results:\n{stdout}")
    return max(latencies.values())


def _iteration_count(option, configured, default, fallback):
    explicitly_set = any(
        arg == option or arg.startswith(f"{option}=") for arg in sys.argv
    )
    return configured if explicitly_set or configured != default else fallback


class MegaMoEBenchmark(base.Benchmark):
    DEFAULT_METRICS = ["latency"]
    DEFAULT_DTYPES = [torch.float8_e4m3fn]
    DEFAULT_SHAPE_DESC = "tokens, hidden, intermediate, num_experts, topk, num_ranks"

    def __init__(self):
        super().__init__(
            op_name=OP_NAME,
            torch_op=None,
            gems_op=_launch_megamoe,
            dtypes=self.DEFAULT_DTYPES,
        )

    def set_shapes(self, shape_file_path=None):
        tokens = (
            COMPREHENSIVE_TOKENS
            if Config.bench_level is BenchLevel.COMPREHENSIVE
            else CORE_TOKENS
        )
        self.shapes = [(value, 2048, 512, 256, 8, NUM_RANKS) for value in tokens]
        self.shape_desc = self.DEFAULT_SHAPE_DESC

    def get_input_iter(self, dtype):
        yield from self.shapes

    def get_latency(
        self,
        op,
        tokens,
        hidden,
        intermediate,
        num_experts,
        topk,
        num_ranks,
    ):
        assert Config.mode is BenchMode.KERNEL
        return op(
            _BenchmarkConfig(
                num_ranks=num_ranks,
                tokens=tokens,
                hidden=hidden,
                intermediate=intermediate,
                num_experts=num_experts,
                topk=topk,
                stages=STAGES,
                warmup=_iteration_count(
                    "--warmup", Config.warm_up, DEFAULT_WARMUP_TIME, DEFAULT_WARMUP
                ),
                iterations=_iteration_count(
                    "--iter", Config.repetition, DEFAULT_ITER_TIME, DEFAULT_ITERS
                ),
            )
        )


class HygonMegaMoEBenchmark(MegaMoEBenchmark):
    DEFAULT_DTYPES = [torch.int8]

    def __init__(self):
        base.Benchmark.__init__(
            self,
            op_name=OP_NAME,
            torch_op=None,
            gems_op=_launch_hygon_megamoe,
            dtypes=self.DEFAULT_DTYPES,
        )

    def set_shapes(self, shape_file_path=None):
        tokens = (
            COMPREHENSIVE_TOKENS
            if Config.bench_level is BenchLevel.COMPREHENSIVE
            else CORE_TOKENS
        )
        self.shapes = [
            (value, 2048, 512, 256, 8, num_ranks)
            for num_ranks in SUPPORTED_WORLD_SIZES
            for value in tokens
        ]
        self.shape_desc = self.DEFAULT_SHAPE_DESC


def _active_benchmark():
    if flaggems_vllm.vendor_name == "thead":
        return PPUMegaMoEBenchmark()
    if flaggems_vllm.vendor_name == "hygon":
        return HygonMegaMoEBenchmark()
    return MegaMoEBenchmark()


@pytest.mark.megamoe
def test_megamoe():
    if Config.query:
        _active_benchmark().run()
        return
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    if flaggems_vllm.vendor_name == "thead":
        if not torch.cuda.get_device_name().startswith("PPU"):
            pytest.skip("requires PPU")
        benchmark = PPUMegaMoEBenchmark()
        benchmark.set_shapes(Config.shape_file)
        if torch.cuda.device_count() < max(shape[-1] for shape in benchmark.shapes):
            pytest.skip("not enough visible PPUs for the requested EP shapes")
        benchmark.run()
        return
    if flaggems_vllm.vendor_name == "hygon":
        architecture = str(
            getattr(torch.cuda.get_device_properties(0), "gcnArchName", "")
        ).split(":", 1)[0]
        if architecture != "gfx936":
            pytest.skip(f"requires gfx936, got {architecture or 'unknown'}")
        if torch.cuda.device_count() < max(SUPPORTED_WORLD_SIZES):
            pytest.skip("requires 8 visible Hygon GPUs")
        if not (DEFAULT_DATA_DIR / "manifest.json").is_file():
            pytest.skip(f"canonical data not found at {DEFAULT_DATA_DIR}")
        HygonMegaMoEBenchmark().run()
        return
    if flaggems_vllm.vendor_name != "nvidia":
        pytest.skip("MegaMoE benchmark is available on NVIDIA, Hygon, and PPU only")
    major, _ = torch.cuda.get_device_capability()
    if major != 9:
        pytest.skip(f"requires SM90, got SM{major}0")
    if torch.cuda.device_count() < NUM_RANKS:
        pytest.skip(f"requires {NUM_RANKS} visible GPUs")
    MegaMoEBenchmark().run()


def _parse_worker_config() -> _BenchmarkConfig:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", action="store_true", required=True)
    parser.add_argument("--num-ranks", type=int, required=True)
    parser.add_argument("--tokens", type=int, required=True)
    parser.add_argument("--hidden", type=int, required=True)
    parser.add_argument("--intermediate", type=int, required=True)
    parser.add_argument("--num-experts", type=int, required=True)
    parser.add_argument("--topk", type=int, required=True)
    parser.add_argument("--stages", type=int, required=True)
    parser.add_argument("--warmup", type=int, required=True)
    parser.add_argument("--iterations", type=int, required=True)
    parser.add_argument("--max-recv", type=int, required=True)
    arguments = vars(parser.parse_args())
    arguments.pop("worker")
    return _BenchmarkConfig(**arguments)


TIMING_PROTOCOL = "hygon-single-launch-max-rank-event-v1"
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


def _align(value: int, alignment: int = _ALIGNMENT) -> int:
    return (value + alignment - 1) // alignment * alignment


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _torch_load(path: Path):
    kwargs = {"map_location": "cpu", "weights_only": True}
    try:
        return torch.load(path, mmap=True, **kwargs)
    except TypeError:
        return torch.load(path, **kwargs)


def _compile_host_library(output: Path, *, force: bool = False) -> Path:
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
            "failed to build the benchmark DUSHMEM shim:\n"
            f"command: {' '.join(command)}\n"
            f"stdout:\n{build.stdout}\nstderr:\n{build.stderr}"
        )
    return output


class _DushmemRuntime:
    """Benchmark-owned DUSHMEM process state and one symmetric allocation."""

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
                "single-node benchmark requires DUSHMEM_REMOTE_TRANSPORT=none"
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


def _tensor_from_pointer(pointer: int, shape: tuple[int, ...], dtype, device):
    elements = math.prod(shape)
    storage = torch._C._construct_storage_from_data_pointer(
        pointer, device, elements * dtype.itemsize
    )
    return torch.empty(0, dtype=dtype, device=device).set_(storage).view(shape)


def _load_canonical(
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
            if expected_hash and _sha256(path) != expected_hash:
                raise ValueError(f"SHA256 mismatch for {path}")
    shared = _torch_load(shared_path)
    experts = _torch_load(experts_path)
    experts_per_rank = MODEL_EXPERTS // world_size
    begin = rank * experts_per_rank
    end = begin + experts_per_rank
    local = {name: tensor[begin:end] for name, tensor in experts.items()}
    return manifest, shared, local


def _make_weights(local: dict[str, torch.Tensor], device, block_k=128):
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


def _symmetric_workspace(runtime: _DushmemRuntime, tokens: int, device):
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
        cursor = _align(cursor)
        offsets[local_name] = (cursor, shape, dtype, table_name)
        cursor += math.prod(shape) * dtype.itemsize
    base = runtime.allocate(_align(cursor))
    peer_bases = runtime.peer_bases()
    values = {}
    for local_name, (offset, shape, dtype, table_name) in offsets.items():
        values[local_name] = _tensor_from_pointer(base + offset, shape, dtype, device)
        values[table_name] = torch.tensor(
            [peer_base + offset for peer_base in peer_bases],
            dtype=torch.int64,
            device=device,
        )
    return values


def _make_context(runtime: _DushmemRuntime, tokens: int, device, ncta: int, spins: int):
    from flaggems_vllm.runtime.backend._hygon.mega.megamoe.api import (
        MegaMoEContext,
        default_tile_config,
    )

    tile = default_tile_config(tokens)
    symmetric = _symmetric_workspace(runtime, tokens, device)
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
def _cpu_reference(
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


# gfx936, canonical W8A8, two ranks x 16384 tokens x 2048 channels. Against
# native vLLM EP, |error| was 2^-14 at p99, 2^-13 at p99.9 and 2^-11 max.
# Allow one BF16 epsilon at scale. The maximum of |error| - rtol * |reference|
# was 3.6931e-4 near zero. Round up to the next power of two for atol.
_W8A8_RTOL = 2**-7
_VLLM_ATOL = 2**-11


def _correctness(
    actual: torch.Tensor, expected: torch.Tensor, *, atol: float = _VLLM_ATOL
) -> dict[str, Any]:
    # Return failures for the caller to gather before any rank raises.
    if actual.shape != expected.shape:
        return {
            "passed": False,
            "actual_shape": list(actual.shape),
            "expected_shape": list(expected.shape),
        }
    # Long FP32 reductions can produce a cosine above one. The oracle runs
    # outside the timer, so use CPU FP64 for both norms and the dot product.
    actual = actual.cpu().double()
    expected = expected.cpu().double()
    delta = (actual - expected).abs_()
    expected_norm = float(torch.linalg.vector_norm(expected))
    actual_norm = float(torch.linalg.vector_norm(actual))
    relative_l2 = float(torch.linalg.vector_norm(delta)) / max(expected_norm, 1.0e-12)
    if actual_norm == 0.0 or expected_norm == 0.0:
        cosine = float(actual_norm == expected_norm)
    else:
        cosine = float(torch.sum(actual * expected)) / (actual_norm * expected_norm)

    finite = torch.isfinite(actual) & torch.isfinite(expected)
    limit = expected.abs().mul_(_W8A8_RTOL).add_(atol)
    mismatches = ~finite | (delta > limit)
    count = int(torch.count_nonzero(mismatches))
    report = {
        "finite": bool(finite.all()),
        "relative_l2": relative_l2,
        "cosine_similarity": cosine,
        "max_absolute_error": float(delta.max()),
        "atol": atol,
        "rtol": _W8A8_RTOL,
        "total_elements": actual.numel(),
        "mismatched_elements": count,
        "mismatched_tokens": int(torch.count_nonzero(mismatches.any(dim=1))),
        "passed": count == 0 and relative_l2 <= 0.005 and cosine >= 0.999,
    }
    if count:
        # Prioritize nonfinite entries, then the largest tolerance violation.
        excess = delta.sub_(limit).masked_fill_(~finite, float("inf"))
        token, channel = divmod(int(excess.argmax()), actual.shape[1])
        report["worst_mismatch"] = {
            "token": token,
            "channel": channel,
            "actual": float(actual[token, channel]),
            "expected": float(expected[token, channel]),
            "limit": float(limit[token, channel]),
        }
    return report


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--world-size", type=int, choices=SUPPORTED_WORLD_SIZES, required=True
    )
    parser.add_argument("--tokens", type=int, required=True, help="tokens per rank")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument(
        "--repeats",
        type=int,
        default=5,
        help="paired vLLM comparison repeats",
    )
    parser.add_argument(
        "--compare-vllm-eager",
        action="store_true",
        help=(
            "measure this PR and the prequantized vLLM native-EP eager "
            "baseline in one torchrun"
        ),
    )
    parser.add_argument("--correctness-tokens", type=int, default=1)
    parser.add_argument("--ncta", type=int, choices=range(1, 81), default=80)
    parser.add_argument("--sync-max-spins", type=int, default=100_000_000)
    parser.add_argument("--host-library", type=Path, default=DEFAULT_HOST_LIBRARY)
    parser.add_argument("--rebuild-host-library", action="store_true")
    parser.add_argument("--verify-sha256", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if args.tokens <= 0:
        parser.error("--tokens must be positive")
    if args.warmup < 1 or args.iterations < 1:
        parser.error("--warmup and --iterations must be positive")
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    if not 0 < args.correctness_tokens <= args.tokens:
        parser.error("--correctness-tokens must be in [1,--tokens]")
    if args.sync_max_spins <= 0:
        parser.error("--sync-max-spins must be positive")
    return args


def _run_candidate(args) -> None:
    required = ("RANK", "LOCAL_RANK", "WORLD_SIZE")
    missing = [name for name in required if name not in os.environ]
    if missing:
        raise RuntimeError(
            f"run with torchrun; missing environment variables: {missing}"
        )
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    if world_size != args.world_size:
        raise ValueError(
            f"torchrun WORLD_SIZE={world_size} does not match --world-size={args.world_size}"
        )

    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    runtime = None
    try:
        if rank == 0:
            _compile_host_library(args.host_library, force=args.rebuild_host_library)
        dist.barrier()
        runtime = _DushmemRuntime(
            ctypes.CDLL(str(args.host_library)), rank, world_size, local_rank
        )
        runtime.initialize()

        manifest, shared_cpu, local_cpu = _load_canonical(
            args.data_dir,
            rank,
            world_size,
            args.tokens,
            args.verify_sha256,
        )
        weights = _make_weights(local_cpu, device)
        context = _make_context(
            runtime, args.tokens, device, args.ncta, args.sync_max_spins
        )
        input_int8 = (
            shared_cpu["input_int8"][rank, : args.tokens].contiguous().to(device)
        )
        input_scales = (
            shared_cpu["input_scales"][rank, : args.tokens].contiguous().to(device)
        )
        topk_ids = shared_cpu["topk_idx"][rank, : args.tokens].contiguous().to(device)
        topk_weights = (
            shared_cpu["topk_weights"][rank, : args.tokens].contiguous().to(device)
        )

        from flaggems_vllm.runtime.backend._hygon.mega.megamoe.api import megamoe_int8

        expected = _cpu_reference(
            shared_cpu,
            local_cpu,
            rank,
            world_size,
            args.correctness_tokens,
        )
        dist.barrier()
        output = megamoe_int8(
            input_int8,
            input_scales,
            topk_ids,
            topk_weights,
            weights,
            context,
        )
        context.raise_if_sync_failed()
        # The integer CPU reference matched all 8,388,608 BF16 outputs at
        # two ranks x 2048 tokens, so it needs no absolute error floor.
        correctness = _correctness(
            output[: args.correctness_tokens], expected, atol=0.0
        )
        gathered_correctness = [None] * world_size
        dist.all_gather_object(gathered_correctness, correctness)
        if not all(item["passed"] for item in gathered_correctness):
            raise AssertionError(f"MegaMoE correctness failed: {gathered_correctness}")

        for _ in range(args.warmup):
            megamoe_int8(
                input_int8,
                input_scales,
                topk_ids,
                topk_weights,
                weights,
                context,
            )
        context.raise_if_sync_failed()

        latencies_us = []
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        for _ in range(args.iterations):
            dist.barrier()
            start.record()
            megamoe_int8(
                input_int8,
                input_scales,
                topk_ids,
                topk_weights,
                weights,
                context,
            )
            end.record()
            end.synchronize()
            rank_latency = torch.tensor(
                [start.elapsed_time(end) * 1.0e3], dtype=torch.float64
            )
            dist.all_reduce(rank_latency, op=dist.ReduceOp.MAX)
            latencies_us.append(float(rank_latency.item()))
        context.raise_if_sync_failed()
        mean_latency_us = statistics.fmean(latencies_us)
        print(
            f"MEGAMOE_RESULT scope=kernel rank={rank} "
            f"world={world_size} latency_us={mean_latency_us:.3f}",
            flush=True,
        )

        payload = {
            "operator": "megamoe_int8",
            "backend": "hygon",
            "timing_protocol": TIMING_PROTOCOL,
            "timing_scope": "one megamoe_int8 launch; rank barriers outside events",
            "world_size": world_size,
            "tokens_per_rank": args.tokens,
            "model": {
                "hidden_size": MODEL_HIDDEN,
                "intermediate_size": MODEL_INTERMEDIATE,
                "num_experts": MODEL_EXPERTS,
                "top_k": MODEL_TOP_K,
            },
            "tile": vars(context.tile),
            "ncta": context.ncta,
            "warmup": args.warmup,
            "iterations": args.iterations,
            "latency_us": {
                "mean": mean_latency_us,
                "median": statistics.median(latencies_us),
                "minimum": min(latencies_us),
                "maximum": max(latencies_us),
                "samples": latencies_us,
            },
            "correctness": {
                "tokens_per_rank": args.correctness_tokens,
                "per_rank": gathered_correctness,
                "all_ranks_passed": True,
            },
            "canonical_data": {
                "root": str(args.data_dir.resolve()),
                "format": manifest.get("format"),
                "format_version": manifest.get("format_version"),
                "sha256_verified": args.verify_sha256,
            },
        }
        if rank == 0:
            rendered = json.dumps(payload, indent=2, sort_keys=True) + "\n"
            if args.output is not None:
                args.output.parent.mkdir(parents=True, exist_ok=True)
                temporary = args.output.with_suffix(args.output.suffix + ".tmp")
                temporary.write_text(rendered, encoding="utf-8")
                temporary.replace(args.output)
            print(rendered, end="")
    finally:
        if runtime is not None:
            torch.cuda.synchronize(device)
            dist.barrier()
            runtime.close()
        if dist.is_initialized():
            dist.destroy_process_group()


def _gather_objects(value, *, group, world_size: int):
    gathered = [None] * world_size
    dist.all_gather_object(gathered, value, group=group)
    return gathered


def _aggregate_rank_samples(rank_samples):
    """Return mean iteration latency after taking the slowest rank each time."""

    if not rank_samples or not rank_samples[0]:
        raise ValueError("rank_samples must contain at least one sample")
    iterations = len(rank_samples[0])
    if any(len(samples) != iterations for samples in rank_samples):
        raise ValueError("rank sample lists must have the same iteration count")
    iteration_rank_max_us = [
        max(samples[iteration] for samples in rank_samples)
        for iteration in range(iterations)
    ]
    return statistics.fmean(iteration_rank_max_us), iteration_rank_max_us


def _measure_paired_repeat(
    function: Callable[[], torch.Tensor],
    *,
    device,
    group,
    world_size: int,
    warmup: int,
    iterations: int,
    repeat_index: int,
    order_index: int,
):
    output = None
    for _ in range(warmup):
        output = function()
    torch.cuda.synchronize(device)
    dist.barrier(group=group)

    local_samples_us = []
    for _ in range(iterations):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        output = function()
        end.record()
        end.synchronize()
        elapsed_us = float(start.elapsed_time(end)) * 1.0e3
        if not math.isfinite(elapsed_us) or elapsed_us <= 0.0:
            raise RuntimeError(f"invalid HCU event latency: {elapsed_us!r} us")
        local_samples_us.append(elapsed_us)
        dist.barrier(group=group)

    if output is None:
        raise AssertionError("paired measurement produced no output")
    torch.cuda.synchronize(device)
    dist.barrier(group=group)
    rank_samples = _gather_objects(
        local_samples_us,
        group=group,
        world_size=world_size,
    )
    rank_means = [statistics.fmean(samples) for samples in rank_samples]
    repeat_latency_us, iteration_rank_max_us = _aggregate_rank_samples(rank_samples)
    return output, {
        "repeat_index": repeat_index,
        "measurement_order_index": order_index,
        "rank_samples_us": rank_samples,
        "rank_mean_us": rank_means,
        "iteration_rank_max_us": iteration_rank_max_us,
        "repeat_latency_us": repeat_latency_us,
        "rank_latency_aggregation": "arithmetic mean of per-iteration rank maxima",
    }


def _summarize_paired(reports, *, warmup: int, iterations: int):
    latencies = [float(report["repeat_latency_us"]) for report in reports]
    primary = statistics.fmean(latencies)
    return {
        "warmup_per_repeat": warmup,
        "iterations_per_repeat": iterations,
        "repeats": len(reports),
        "repeat_latency_us": latencies,
        "primary_latency_us": primary,
        "primary_latency_ms": primary / 1.0e3,
        "timer": "HCU events around complete eager forward",
        "rank_latency_aggregation": "arithmetic mean of per-iteration rank maxima",
        "repeat_details": reports,
    }


def _run_paired(args) -> None:
    from vllm.config import ParallelConfig, VllmConfig, set_current_vllm_config
    from vllm.distributed.parallel_state import (
        destroy_distributed_environment,
        destroy_model_parallel,
        init_distributed_environment,
        initialize_model_parallel,
    )
    from vllm.forward_context import get_forward_context, set_forward_context
    from vllm.v1.worker.workspace import init_workspace_manager, reset_workspace_manager

    from flaggems_vllm.runtime.backend._hygon.mega.megamoe.api import megamoe_int8
    from flaggems_vllm.testing.megamoe_hygon_baseline import (
        HcuNativeEpInt8Baseline,
        NativeEpContract,
    )

    required = ("RANK", "LOCAL_RANK", "WORLD_SIZE")
    missing = [name for name in required if name not in os.environ]
    if missing:
        raise RuntimeError(
            f"run paired comparison with torchrun; missing variables: {missing}"
        )
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    if world_size != args.world_size:
        raise ValueError(
            f"torchrun WORLD_SIZE={world_size} does not match "
            f"--world-size={args.world_size}"
        )
    if not torch.cuda.is_available():
        raise RuntimeError("Hygon CUDA-compatible device runtime is unavailable")

    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    torch.set_grad_enabled(False)
    parallel = ParallelConfig(
        tensor_parallel_size=1,
        data_parallel_size=world_size,
        data_parallel_size_local=world_size,
        data_parallel_rank=rank,
        data_parallel_rank_local=local_rank,
        enable_expert_parallel=True,
        is_moe_model=True,
        all2all_backend="allgather_reducescatter",
        distributed_executor_backend="external_launcher",
    )
    vllm_config = VllmConfig(parallel_config=parallel)

    distributed_initialized = False
    control_group = None
    runtime = None
    with set_current_vllm_config(vllm_config):
        try:
            init_workspace_manager(device, num_ubatches=1)
            init_distributed_environment(
                world_size,
                rank,
                "env://",
                local_rank,
                "nccl",
            )
            distributed_initialized = True
            initialize_model_parallel(1, 1, 1, 1, backend="nccl")
            control_group = dist.new_group(
                ranks=list(range(world_size)),
                backend="gloo",
            )

            if rank == 0:
                _compile_host_library(
                    args.host_library,
                    force=args.rebuild_host_library,
                )
            dist.barrier(group=control_group)
            runtime = _DushmemRuntime(
                ctypes.CDLL(str(args.host_library)),
                rank,
                world_size,
                local_rank,
                group=control_group,
            )
            runtime.initialize()

            manifest, shared_cpu, local_cpu = _load_canonical(
                args.data_dir,
                rank,
                world_size,
                args.tokens,
                args.verify_sha256,
            )
            candidate_weights = _make_weights(local_cpu, device)
            candidate_context = _make_context(
                runtime,
                args.tokens,
                device,
                args.ncta,
                args.sync_max_spins,
            )
            input_int8 = (
                shared_cpu["input_int8"][rank, : args.tokens].contiguous().to(device)
            )
            input_scales = (
                shared_cpu["input_scales"][rank, : args.tokens].contiguous().to(device)
            )
            topk_ids = (
                shared_cpu["topk_idx"][rank, : args.tokens].contiguous().to(device)
            )
            topk_weights = (
                shared_cpu["topk_weights"][rank, : args.tokens].contiguous().to(device)
            )
            baseline = HcuNativeEpInt8Baseline(
                contract=NativeEpContract(
                    world_size=world_size,
                    rank=rank,
                    tokens_per_rank=args.tokens,
                    hidden_size=MODEL_HIDDEN,
                    intermediate_size=MODEL_INTERMEDIATE,
                    num_experts=MODEL_EXPERTS,
                    top_k=MODEL_TOP_K,
                ),
                w13=local_cpu["l1_weight_int8"].contiguous().to(device),
                w2=local_cpu["l2_weight_int8"].contiguous().to(device),
                w13_scale=local_cpu["l1_weight_scale"].contiguous().to(device),
                w2_scale=local_cpu["l2_weight_scale"].contiguous().to(device),
            )
            input_audit = baseline.audit_input_values(
                input_int8,
                input_scales,
                topk_weights,
                topk_ids,
            )

            candidate_reports = []
            baseline_reports = []
            trial_order = []
            latest_candidate = None
            latest_baseline = None
            with set_forward_context(
                attn_metadata=None,
                vllm_config=vllm_config,
                num_tokens=args.tokens,
            ):
                dp_metadata = get_forward_context().dp_metadata
                if dp_metadata is None:
                    raise RuntimeError("vLLM did not create native-EP DP metadata")
                with dp_metadata.sp_local_sizes(1):
                    latest_candidate = megamoe_int8(
                        input_int8,
                        input_scales,
                        topk_ids,
                        topk_weights,
                        candidate_weights,
                        candidate_context,
                    ).clone()
                    candidate_context.raise_if_sync_failed()
                    dist.barrier(group=control_group)
                    latest_baseline = baseline(
                        input_int8,
                        input_scales,
                        topk_weights,
                        topk_ids,
                    ).clone()
                    torch.cuda.synchronize(device)
                    dist.barrier(group=control_group)

                    initial_local = _correctness(
                        latest_candidate,
                        latest_baseline,
                    )
                    initial_by_rank = _gather_objects(
                        initial_local,
                        group=control_group,
                        world_size=world_size,
                    )
                    if not all(item["passed"] for item in initial_by_rank):
                        raise RuntimeError(
                            "candidate/vLLM correctness failed before timing: "
                            f"{initial_by_rank}"
                        )

                    functions = {
                        "candidate": lambda: megamoe_int8(
                            input_int8,
                            input_scales,
                            topk_ids,
                            topk_weights,
                            candidate_weights,
                            candidate_context,
                        ),
                        "vllm_native_ep_eager": lambda: baseline(
                            input_int8,
                            input_scales,
                            topk_weights,
                            topk_ids,
                        ),
                    }
                    first_order = (
                        ["candidate", "vllm_native_ep_eager"]
                        if hashlib.sha256(
                            f"np{world_size}-t{args.tokens}".encode()
                        ).digest()[0]
                        % 2
                        == 0
                        else ["vllm_native_ep_eager", "candidate"]
                    )
                    for repeat_index in range(args.repeats):
                        order = (
                            list(first_order)
                            if repeat_index % 2 == 0
                            else list(reversed(first_order))
                        )
                        trial_order.append(order)
                        for order_index, name in enumerate(order):
                            output, report = _measure_paired_repeat(
                                functions[name],
                                device=device,
                                group=control_group,
                                world_size=world_size,
                                warmup=args.warmup,
                                iterations=args.iterations,
                                repeat_index=repeat_index,
                                order_index=order_index,
                            )
                            if name == "candidate":
                                candidate_context.raise_if_sync_failed()
                                latest_candidate = output
                                candidate_reports.append(report)
                            else:
                                latest_baseline = output
                                baseline_reports.append(report)

            final_local = _correctness(latest_candidate, latest_baseline)
            final_by_rank = _gather_objects(
                final_local,
                group=control_group,
                world_size=world_size,
            )
            if not all(item["passed"] for item in final_by_rank):
                raise RuntimeError(
                    "candidate/vLLM correctness failed after timing: "
                    f"{final_by_rank}"
                )

            candidate_performance = _summarize_paired(
                candidate_reports,
                warmup=args.warmup,
                iterations=args.iterations,
            )
            baseline_performance = _summarize_paired(
                baseline_reports,
                warmup=args.warmup,
                iterations=args.iterations,
            )
            speedup = (
                baseline_performance["primary_latency_us"]
                / candidate_performance["primary_latency_us"]
            )
            payload = {
                "schema_version": 1,
                "operator": "megamoe_int8",
                "backend": "hygon",
                "timing_protocol": "hygon-paired-native-ep-event-v1",
                "comparison": ("FlagGems-vllm MegaMoE vs vLLM 0.18.1 native EP eager"),
                "shape": {
                    "world_size": world_size,
                    "tokens_per_rank": args.tokens,
                    "global_tokens": args.tokens * world_size,
                    "hidden_size": MODEL_HIDDEN,
                    "intermediate_size": MODEL_INTERMEDIATE,
                    "num_experts": MODEL_EXPERTS,
                    "experts_per_rank": MODEL_EXPERTS // world_size,
                    "top_k": MODEL_TOP_K,
                    "token_semantics": "per_rank",
                },
                "paired_protocol": {
                    "same_torchrun": True,
                    "same_prequantized_tensors": True,
                    "trial_order": trial_order,
                    "timer": "HCU events around each complete eager forward",
                    "barriers_inside_event_interval": False,
                    "first_activation_quantization_in_timed_region": False,
                    "router_in_timed_region": False,
                    "candidate_graph_capture_supported": False,
                },
                "input_audit_rank0": input_audit,
                "correctness": {
                    "relative_l2_max": 0.005,
                    "cosine_min": 0.999,
                    "pre_measurement_by_rank": initial_by_rank,
                    "post_measurement_by_rank": final_by_rank,
                    "passed_all_ranks": True,
                },
                "candidate": {
                    "performance": candidate_performance,
                    "primary_latency_us": candidate_performance["primary_latency_us"],
                    "tile": vars(candidate_context.tile),
                    "ncta": candidate_context.ncta,
                    "timed_boundary": (
                        "one persistent launch including DUSHMEM communication, "
                        "both INT8 expert GEMMs, qA2, return, and TopK combine"
                    ),
                },
                "baseline": {
                    "performance": baseline_performance,
                    "primary_latency_us": baseline_performance["primary_latency_us"],
                    "metadata": baseline.metadata(include_source_hashes=True),
                    "timed_boundary": (
                        "native all-gather dispatch, local W8A8 experts with "
                        "dynamic qA2, and reduce-scatter finalize"
                    ),
                },
                "speedup_baseline_over_candidate": speedup,
                "candidate_faster_than_eager_baseline": speedup > 1.0,
                "canonical_data": {
                    "root": str(args.data_dir.resolve()),
                    "format": manifest.get("format"),
                    "format_version": manifest.get("format_version"),
                    "sha256_verified": args.verify_sha256,
                },
                "source_sha256": {
                    "benchmark/test_megamoe.py": _sha256(Path(__file__)),
                    "src/flaggems_vllm/testing/megamoe_hygon_baseline.py": _sha256(
                        Path(__file__).resolve().parents[1]
                        / "src/flaggems_vllm/testing/megamoe_hygon_baseline.py"
                    ),
                    "src/flaggems_vllm/testing/megamoe_hygon_host.hip": _sha256(
                        HOST_SOURCE
                    ),
                    "src/flaggems_vllm/runtime/backend/_hygon/mega/"
                    "megamoe/api.py": _sha256(
                        Path(__file__).resolve().parents[1]
                        / "src/flaggems_vllm/runtime/backend/_hygon/mega/"
                        "megamoe/api.py"
                    ),
                    "src/flaggems_vllm/runtime/backend/_hygon/mega/"
                    "megamoe/kernel.py": _sha256(
                        Path(__file__).resolve().parents[1]
                        / "src/flaggems_vllm/runtime/backend/_hygon/mega/"
                        "megamoe/kernel.py"
                    ),
                },
            }
            if rank == 0:
                rendered = json.dumps(payload, indent=2, sort_keys=True) + "\n"
                if args.output is not None:
                    args.output.parent.mkdir(parents=True, exist_ok=True)
                    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
                    temporary.write_text(rendered, encoding="utf-8")
                    temporary.replace(args.output)
                print(rendered, end="")

            torch.cuda.synchronize(device)
            dist.barrier(group=control_group)
            runtime.close()
            runtime = None
            dist.barrier(group=control_group)
            dist.destroy_process_group(control_group)
            control_group = None
        finally:
            if distributed_initialized:
                try:
                    destroy_model_parallel()
                finally:
                    destroy_distributed_environment()
            reset_workspace_manager()


def _main(argv=None) -> None:
    args = _parse_args(argv)
    if args.compare_vllm_eager:
        _run_paired(args)
    else:
        _run_candidate(args)


@pytest.mark.megamoe
@pytest.mark.megamoe_int8
def test_megamoe_benchmark_cli_contract():
    args = _parse_args(
        [
            "--world-size",
            "8",
            "--tokens",
            "512",
            "--correctness-tokens",
            "1",
        ]
    )
    assert args.world_size == 8
    assert args.tokens == 512
    assert args.repeats == 5
    assert not args.compare_vllm_eager
    assert TIMING_PROTOCOL.endswith("event-v1")


def test_megamoe_rank_sample_aggregation():
    latency, per_iteration = _aggregate_rank_samples([[100.0, 200.0], [200.0, 100.0]])
    assert latency == 200.0
    assert per_iteration == [200.0, 200.0]


@pytest.mark.parametrize(
    "rank_samples",
    [[], [[]], [[1.0], [1.0, 2.0]]],
)
def test_megamoe_rank_sample_aggregation_rejects_invalid_input(rank_samples):
    with pytest.raises(ValueError):
        _aggregate_rank_samples(rank_samples)


DEFAULT_SHAPES = [
    (512, 2048, 512, 256, 8, NUM_RANKS),
    (1024, 2048, 512, 256, 8, NUM_RANKS),
    (2048, 2048, 512, 256, 8, NUM_RANKS),
]


@dataclass(frozen=True)
class _PPUBenchmarkConfig:
    num_ranks: int
    tokens: int
    hidden: int
    intermediate: int
    num_experts: int
    topk: int
    stages: int
    warmup: int
    iterations: int
    timeout: int = DEFAULT_TIMEOUT_S
    max_recv: int = 512
    data_dir: Path | None = None
    ppu: bool = False
    validate: bool = False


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


class _StandaloneSailshmem:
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
        self.start_event = None
        if self.world_size == 1:
            return
        name = ctypes.util.find_library("nvshmem_host") or "libnvshmem_host.so"
        self.library = ctypes.CDLL(name, mode=ctypes.RTLD_GLOBAL)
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
        if self.start_event is not None:
            self.start_event.record(torch.cuda.current_stream(self.device))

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


def _reference_int8_moe(x, scales, w1, s1, w2, s2, router, ids):
    """Independent CPU reference, including the two BF16 rounding boundaries."""
    t, h = x.shape
    partial = torch.zeros((ids.shape[1], t, h), dtype=torch.bfloat16)
    for expert in range(w1.shape[0]):
        tokens, slots = torch.where(ids == expert)
        if not len(tokens):
            continue
        first = x[tokens].float() @ w1[expert].float().T
        first = (first * scales[tokens] * s1[expert].T).bfloat16().float()
        gate, up = first.chunk(2, dim=-1)
        silu = (gate / (1 + torch.exp(-gate))).bfloat16().float()
        activated = (silu * up).bfloat16().float()
        amax = activated.abs().amax(-1, keepdim=True).clamp_min(1e-10)
        scale = amax / 127
        scaled = activated * (127 / amax)
        quantized = (scaled.sign() * (scaled.abs() + 0.5).floor()).to(torch.int8)
        second = quantized.float() @ w2[expert].float().T
        values = second * scale * s2[expert].T * router[tokens, slots, None]
        partial[slots, tokens] = values.bfloat16()
    return partial.float().sum(0).bfloat16()


def _make_ppu_cpu_inputs(config):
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
        x=torch.randint(-8, 9, (world, t, h), generator=generator, dtype=torch.int8),
        scales=torch.rand(world, t, 1, generator=generator) * 0.02 + 0.01,
        ids=torch.topk(
            torch.randn(world, t, e, generator=generator), k, dim=-1
        ).indices,
        router=torch.rand(world, t, k, generator=generator),
        w1=torch.randint(-8, 9, (e, 2 * i, h), generator=generator, dtype=torch.int8),
        s1=torch.rand(e, 2 * i, 1, generator=generator) * 0.02 + 0.01,
        w2=torch.randint(-8, 9, (e, h, i), generator=generator, dtype=torch.int8),
        s2=torch.rand(e, h, 1, generator=generator) * 0.02 + 0.01,
    )


@triton.jit
def _write_tables(
    table,
    buffers,
    sizes: tl.constexpr,
    peer_tables=(),
    peer_sizes: tl.constexpr = (),
    RANK: tl.constexpr = 0,
):
    for index in tl.static_range(len(buffers)):
        tl.store(table + index * 2, buffers[index].to(tl.int64))
        tl.store(table + index * 2 + 1, sizes[index])
    for index in tl.static_range(len(peer_sizes)):
        row = len(sizes) + index
        tl.store(table + row * 2, tl.load(peer_tables[index] + RANK))
        tl.store(table + row * 2 + 1, peer_sizes[index])


def _make_ppu_context(
    config,
    device,
    peer_tables=None,
    barrier=None,
    *,
    all_ranks_true=None,
    l1_tok_offset=0,
):
    """Allocate the PPU context in the caller, outside timed invocations."""
    from flaggems_vllm.runtime.backend._thead.mega.megamoe.api import (
        MegaMoEContext,
        _buffer_sizes,
        _is_tuned_shape,
        _tiles,
    )

    sizes = _buffer_sizes(config)
    if barrier is not None and not callable(barrier):
        raise TypeError("barrier must be a stream barrier callable")
    if config.num_ranks > 1 and (peer_tables is None or barrier is None):
        raise ValueError(
            "multiple ranks require explicit peer tables and a stream barrier"
        )
    with torch.cuda.device(device):
        references = []
        tables = dict(peer_tables or {})
        if config.num_ranks == 1 and not tables:
            for name, size in sizes.items():
                memory = torch.empty(size, device=device, dtype=torch.int8)
                table = torch.empty(2, device=device, dtype=torch.int64)
                _write_tables[(1,)](table, (memory,), (size,))
                tables[name] = table[:1]
                references.extend((memory, table))
        for name in sizes:
            if name not in tables:
                raise ValueError(f"missing peer pointer table: {name}")
            table = tables[name]
            if (
                table.dtype != torch.int64
                or table.device != device
                or table.shape != (config.num_ranks,)
                or not table.is_contiguous()
            ):
                raise ValueError(
                    f"{name} must be a contiguous INT64 pointer table of shape (num_ranks,) on {device}"
                )

        block_m, block_n, l2_block_n, l2_group_m = _tiles(config)
        epr = config.num_experts // config.num_ranks
        max_blocks = sizes["meta_tab"] // (block_m * 12)
        pool_tokens = sizes["meta_tab"] // 12
        route_chunks = triton.cdiv(config.tokens * config.topk, 32)
        nl1n = config.intermediate_size // (block_n // 2)
        nl2n = config.hidden_size // l2_block_n
        l1_tasks = max_blocks * nl1n
        l2_tasks = max_blocks * nl2n
        buffers = {}

        def allocate(name, shape, dtype=torch.int32):
            result = torch.empty(shape, device=device, dtype=dtype)
            buffers[name] = result
            return result

        allocate("block_base_tab", epr)
        allocate("active_routes", config.num_ranks * config.tokens * config.topk)
        allocate("active_count", config.num_ranks)
        allocate("block_rows", max_blocks)
        allocate("dispatch_counts", epr * config.num_ranks)
        allocate("dispatch_chunk_counts", config.num_ranks * route_chunks * epr)
        allocate("dispatch_chunk_offsets", config.num_ranks * route_chunks * epr)
        allocate("dispatch_block_arrived", max_blocks)
        allocate("dispatch_phase", 4)
        allocate("dispatch_cursor", 3)
        if l1_tok_offset:
            storage = torch.empty(
                pool_tokens * config.hidden_size + l1_tok_offset,
                device=device,
                dtype=torch.int8,
            )
            buffers["l1_tok"] = storage[l1_tok_offset:].view(
                pool_tokens, config.hidden_size
            )
        else:
            allocate("l1_tok", (pool_tokens, config.hidden_size), torch.int8)
        allocate("l1_sf", pool_tokens, torch.float32)
        allocate("l1_w", pool_tokens, torch.float32)
        allocate("l2_acts", (pool_tokens, config.intermediate_size), torch.int8)
        allocate("l2_bf16", (pool_tokens, config.intermediate_size), torch.bfloat16)
        allocate("l2_sf", pool_tokens, torch.float32)
        allocate("l2_mask", max_blocks, torch.int64)
        allocate("l1_meta", (l1_tasks, 4))
        allocate("l2_meta", (l2_tasks, 4))
        for name, size in (
            ("l2_done", 1),
            ("l1_done", 1),
            ("l1_ready", l1_tasks),
            ("task_cursor", 3),
            ("combine_ready", 1),
        ):
            allocate(name, size)
        output = allocate(
            "final_y", (config.tokens, config.hidden_size), torch.bfloat16
        )
        sms = torch.cuda.get_device_properties(device).multi_processor_count
        canonical = _is_tuned_shape(config)
        large_np2 = canonical and config.num_ranks == 2 and config.tokens >= 2048
        packed_routes = (
            large_np2 and epr <= 128 and config.tokens * config.topk <= 1 << 19
        )
        options = dict(
            MY_PE=config.rank,
            NPES=config.num_ranks,
            NTOK=config.tokens,
            TOPK=config.topk,
            K=config.hidden_size,
            INTER=config.intermediate_size,
            L1_N=2 * config.intermediate_size,
            L2_N=config.hidden_size,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_K=128,
            L1_OUT_N=block_n // 2,
            NPAIR=block_n // 16,
            NK1=config.hidden_size // 128,
            NK2=config.intermediate_size // 128,
            POOL_TOKENS=pool_tokens,
            K_POW2=config.hidden_size,
            NL1N=nl1n,
            NL2N=nl2n,
            L2_GROUP_M=32 if packed_routes else l2_group_m,
            LARGE_NP2_TUNE=large_np2,
            PACK_ROUTE_META=packed_routes,
            AGGREGATE_COMPLETION=canonical
            and config.tokens > 512
            and config.num_ranks in (2, 4, 8),
            NSF=1,
            EPR=epr,
            EPR_POW2=triton.next_power_of_2(epr),
            ROLE_BUDGET=sms,
            ROUTE_CHUNK=32,
            ROUTE_CHUNKS=route_chunks,
            num_warps=4,
            launch_cooperative_grid=True,
        )
        reset_names = (
            "l2_mask",
            "dispatch_counts",
            "dispatch_chunk_counts",
            "dispatch_chunk_offsets",
            "active_count",
            "dispatch_block_arrived",
            "block_rows",
            "dispatch_phase",
            "dispatch_cursor",
            "l2_done",
            "l1_done",
            "l1_ready",
            "task_cursor",
            "combine_ready",
        )
        reset_items = [
            (
                buffers[name],
                buffers[name].numel() * buffers[name].element_size(),
            )
            for name in reset_names
        ]
        # Peer-buffer reset pointers are resolved on-device; no raw pointer table is
        # copied to the CPU by this module.
        peer_reset_names = ("meta_tab", "sig_tab", "cb_tab")
        reset_table = torch.empty(
            (len(reset_items) + len(peer_reset_names), 2),
            device=device,
            dtype=torch.int64,
        )
        _write_tables[(1,)](
            reset_table,
            tuple(x[0] for x in reset_items),
            tuple(x[1] for x in reset_items),
            tuple(tables[name] for name in peer_reset_names),
            tuple(sizes[name] for name in peer_reset_names),
            config.rank,
        )
        return MegaMoEContext(
            config,
            device,
            buffers,
            tables,
            options,
            reset_table,
            min(
                sms * 4,
                sum(
                    triton.cdiv(size, 4096)
                    for size in [x[1] for x in reset_items]
                    + [sizes[name] for name in peer_reset_names]
                ),
            ),
            barrier,
            tuple(references),
            output,
            all_ranks_true=all_ranks_true,
        )


def _run_ppu_worker(config):
    from flaggems_vllm.runtime.backend._thead.ops.megamoe import (
        MegaMoEConfig,
        megamoe,
        pack_gate_up_rows,
        peer_buffer_sizes,
    )

    if config.data_dir is not None:
        raise ValueError("PPU CI inputs are seeded synthetic tensors; omit --data-dir")
    cpu = _make_ppu_cpu_inputs(config)
    with _StandaloneSailshmem(config) as runtime:
        rank, device = runtime.rank, runtime.device
        epr = config.num_experts // config.num_ranks
        local = slice(rank * epr, (rank + 1) * epr)
        x, scales, ids, router = [
            cpu[name][rank].to(device) for name in ("x", "scales", "ids", "router")
        ]
        w1 = pack_gate_up_rows(cpu["w1"][local].to(device))
        s1 = pack_gate_up_rows(cpu["s1"][local].to(device))
        w2, s2 = [cpu[name][local].to(device) for name in ("w2", "s2")]
        tables = runtime.allocate(
            peer_buffer_sizes(
                config.tokens,
                config.hidden,
                config.intermediate,
                config.num_experts,
                config.topk,
                config.num_ranks,
            )
        )

        context = _make_ppu_context(
            MegaMoEConfig(
                config.tokens,
                config.hidden,
                config.intermediate,
                config.num_experts,
                config.topk,
                config.num_ranks,
                rank,
            ),
            device,
            tables,
            runtime.barrier,
        )

        def invoke():
            return megamoe(
                x,
                scales,
                w1,
                s1,
                w2,
                s2,
                router,
                ids,
                context=context,
            )

        if config.validate:
            actual = invoke()
            runtime.synchronize()
            reference = _reference_int8_moe(
                cpu["x"][rank],
                cpu["scales"][rank],
                cpu["w1"],
                cpu["s1"],
                cpu["w2"],
                cpu["s2"],
                cpu["router"][rank],
                cpu["ids"][rank],
            )
            _assert_relative_l2(actual.cpu(), reference)
            print(
                f"MEGAMOE_ACCURACY_PASS rank={rank} world={runtime.world_size}",
                flush=True,
            )
        for _ in range(config.warmup):
            invoke()
            runtime.synchronize()
        samples = []
        for _ in range(config.iterations):
            runtime.synchronize()
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            # The API barrier follows all setup kernels and immediately precedes
            # the persistent kernel. Only that kernel is bracketed by the events.
            runtime.start_event = start
            output = invoke()
            end.record()
            end.synchronize()
            runtime.start_event = None
            samples.append(start.elapsed_time(end) * 1000)
        assert output.shape == (config.tokens, config.hidden)
        if config.validate:
            runtime.synchronize()
            _assert_relative_l2(output.cpu(), reference)
        print(
            f"MEGAMOE_RESULT scope=kernel rank={rank} world={runtime.world_size} "
            f"latency_us={sum(samples) / len(samples):.3f}",
            flush=True,
        )


def _assert_relative_l2(actual, reference):
    difference = (actual.double() - reference.double()).square().sum()
    denominator = reference.double().square().sum().clamp_min(1e-30)
    error = (difference / denominator).sqrt().item()
    assert error < 0.005, f"relative L2 error {error:.6f} exceeds 0.005"


def _run_ppu_benchmark_worker(config):
    faulthandler.dump_traceback_later(max(1, config.timeout - 10))
    try:
        if config.ppu:
            _run_ppu_worker(config)
        else:
            raise ValueError("select --ppu for the PPU INT8 benchmark")
    finally:
        faulthandler.cancel_dump_traceback_later()


def _parse_rank_latencies(stdout, num_ranks):
    results = _RESULT.findall(stdout)
    if len(results) != num_ranks or any(
        int(world) != num_ranks for _, world, _ in results
    ):
        raise RuntimeError(f"expected results for every rank:\n{stdout}")
    latencies = {int(rank): float(latency) / 1000 for rank, _, latency in results}
    if set(latencies) != set(range(num_ranks)):
        raise RuntimeError(f"expected unique results for every rank:\n{stdout}")
    return tuple(latencies[rank] for rank in range(num_ranks))


def _ppu_worker_arguments(config: _PPUBenchmarkConfig) -> list[str]:
    arguments = [
        "--worker",
        "--num-ranks",
        str(config.num_ranks),
        "--tokens",
        str(config.tokens),
        "--hidden",
        str(config.hidden),
        "--intermediate",
        str(config.intermediate),
        "--num-experts",
        str(config.num_experts),
        "--topk",
        str(config.topk),
        "--stages",
        str(config.stages),
        "--warmup",
        str(config.warmup),
        "--iterations",
        str(config.iterations),
        "--max-recv",
        str(config.max_recv),
        "--timeout",
        str(config.timeout),
    ]
    if config.ppu:
        arguments.append("--ppu")
    if config.validate:
        arguments.append("--validate")
    if config.data_dir is not None:
        arguments.extend(("--data-dir", str(config.data_dir)))
    return arguments


def _launch_ppu_megamoe(config: _PPUBenchmarkConfig) -> float:
    worker = [
        sys.executable,
        "-m",
        "benchmark.test_megamoe",
        *_ppu_worker_arguments(config),
    ]
    if config.ppu and config.num_ranks > 1:
        mpirun = shutil.which("mpirun")
        if mpirun is None:
            raise RuntimeError("PPU EP requires mpirun on PATH")
        command = [mpirun, "--bind-to", "none", "-np", str(config.num_ranks)]
        if os.geteuid() == 0:
            command.append("--allow-run-as-root")
        # Select MPI bootstrap explicitly; paths and SDK configuration belong to
        # the installed environment, not this benchmark or the operator.
        command += ["-x", "NVSHMEM_BOOTSTRAP=MPI", *worker]
    elif config.ppu:
        command = worker
    else:
        raise ValueError("select ppu=True for the PPU INT8 benchmark")
    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    )
    try:
        stdout, _ = process.communicate(timeout=config.timeout)
    except BaseException as error:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGKILL)
        stdout, _ = process.communicate()
        if isinstance(error, subprocess.TimeoutExpired):
            raise TimeoutError(
                f"MegaMoE workers timed out after {config.timeout}s:\n{stdout}"
            ) from error
        raise
    if process.returncode:
        raise RuntimeError(
            f"MegaMoE workers exited with status {process.returncode}:\n{stdout}"
        )
    return max(_parse_rank_latencies(stdout, config.num_ranks))


class PPUMegaMoEBenchmark(base.Benchmark):
    DEFAULT_METRICS = ["latency"]
    DEFAULT_DTYPES = [torch.int8]
    DEFAULT_SHAPES = DEFAULT_SHAPES
    DEFAULT_SHAPE_DESC = "tokens, hidden, intermediate, num_experts, topk, num_ranks"

    def __init__(self):
        super().__init__(
            op_name=OP_NAME,
            torch_op=None,
            gems_op=_launch_ppu_megamoe,
            dtypes=self.DEFAULT_DTYPES,
        )

    def set_shapes(self, shape_file_path=None):
        super().set_shapes(shape_file_path)

    def get_input_iter(self, dtype):
        yield from self.shapes

    def get_latency(
        self,
        op,
        tokens,
        hidden,
        intermediate,
        num_experts,
        topk,
        num_ranks,
    ):
        if Config.mode is not BenchMode.KERNEL:
            raise ValueError("MegaMoE requires --mode kernel")
        if any(
            metric in self.to_bench_metrics for metric in ("latency_base", "speedup")
        ):
            raise ValueError(
                "This harness reports kernel latency; no vLLM speedup baseline is defined"
            )
        return op(
            _PPUBenchmarkConfig(
                num_ranks=num_ranks,
                ppu=True,
                tokens=tokens,
                hidden=hidden,
                intermediate=intermediate,
                num_experts=num_experts,
                topk=topk,
                stages=STAGES,
                warmup=_iteration_count(
                    "--warmup", Config.warm_up, DEFAULT_WARMUP_TIME, DEFAULT_WARMUP
                ),
                iterations=_iteration_count(
                    "--iter", Config.repetition, DEFAULT_ITER_TIME, DEFAULT_ITERS
                ),
            )
        )


def _parse_ppu_worker_config() -> _PPUBenchmarkConfig:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", action="store_true", required=True)
    parser.add_argument("--num-ranks", type=int, required=True)
    parser.add_argument("--tokens", type=int, required=True)
    parser.add_argument("--hidden", type=int, required=True)
    parser.add_argument("--intermediate", type=int, required=True)
    parser.add_argument("--num-experts", type=int, required=True)
    parser.add_argument("--topk", type=int, required=True)
    parser.add_argument("--stages", type=int, required=True)
    parser.add_argument("--warmup", type=int, required=True)
    parser.add_argument("--iterations", type=int, required=True)
    parser.add_argument("--max-recv", type=int, required=True)
    parser.add_argument("--timeout", type=int, default=DEFAULT_TIMEOUT_S)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--ppu", action="store_true")
    parser.add_argument("--validate", action="store_true")
    arguments = vars(parser.parse_args())
    arguments.pop("worker")
    return _PPUBenchmarkConfig(**arguments)


if __name__ == "__main__":
    if _IS_PPU_WORKER:
        _run_ppu_benchmark_worker(_parse_ppu_worker_config())
    elif _IS_WORKER:
        _run_worker(_parse_worker_config())
    else:
        _main(sys.argv[1:])
