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

"""Shared multi-rank MegaMoE benchmark for NVIDIA, Hygon and MThreads backends.

The NVIDIA worker owns distributed/NVSHMEM setup and input prepacking.  The
Hygon worker owns the corresponding DUSHMEM lifecycle and may also compare the
candidate with vLLM native expert parallelism.  Both paths keep communication,
expert compute, and the final combine inside the measured operator boundary.

Run the MThreads path with ``python benchmark/test_megamoe.py mthreads --help``.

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
The Hygon comparison covers eager mode. For MThreads, --verify-replay adds
untimed graph and context checks before timing eager execution.
"""

from __future__ import annotations

import argparse
import csv
import ctypes
import hashlib
import json
import math
import os
import re
import signal
import socket
import statistics
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


_MTHREADS_REPO_ROOT = Path(__file__).resolve().parent.parent
_MTHREADS_SOURCE = _MTHREADS_REPO_ROOT / "src" / "flaggems_vllm"
MTHREADS_FULL_TOKENS = (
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
_MTHREADS_KERNEL = "abivalidwide"
_MTHREADS_INPUT_NAMES = {2: "np2-perrank16384", 4: "np4-perrank16384", 8: "np8"}
_MTHREADS_INPUT_ROOT = Path("/data/qwen36_fp8_inputs")
_MTHREADS_MODEL = Path("/data/Qwen3.6-35B-A3B-FP8")


def _write_mthreads_json(path, obj):
    temp = path.with_suffix(".pending")
    temp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def _mthreads_int_list(value):
    try:
        return [int(item) for item in value.split(",")]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected comma-separated integers") from exc


def _parse_mthreads_args(argv):
    parser = argparse.ArgumentParser(
        description="MThreads MegaMoE correctness, timing and native vLLM comparison.",
        prog="test_megamoe.py mthreads",
    )
    parser.add_argument(
        "--devices",
        required=True,
        type=_mthreads_int_list,
        help="2, 4 or 8 distinct physical MUSA device IDs",
    )
    shapes = parser.add_mutually_exclusive_group()
    shapes.add_argument(
        "--tokens",
        type=_mthreads_int_list,
        help="tokens per rank, comma-separated (default: 16)",
    )
    shapes.add_argument(
        "--full53", action="store_true", help="run the frozen 53-shape suite"
    )
    parser.add_argument(
        "--mode", choices=("correctness", "performance", "compare"), default="compare"
    )
    parser.add_argument(
        "--candidate",
        choices=(_MTHREADS_KERNEL,),
        default=_MTHREADS_KERNEL,
        help=argparse.SUPPRESS,
    )
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--verify-replay", action="store_true")
    parser.add_argument("--transport", choices=("ipc", "mtshmem"), default="ipc")
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=os.getenv("MEGAMOE_MODEL_DIR", _MTHREADS_MODEL),
    )
    parser.add_argument(
        "--input-root",
        type=Path,
        default=os.getenv("MEGAMOE_INPUT_ROOT", _MTHREADS_INPUT_ROOT),
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        help="override the frozen dataset directory for this EP size",
    )
    parser.add_argument("--baseline-runtime", type=Path, default=None)
    parser.add_argument(
        "--mtshmem-shim",
        type=Path,
        default=os.getenv("MEGAMOE_TEST_SHIM", "libmtshmem_host_shim.so"),
    )
    parser.add_argument(
        "--mtshmem-launcher",
        type=Path,
        default=Path("/usr/local/mtshmem/bin/nvshmrun.hydra"),
    )
    parser.add_argument(
        "--timeout", type=float, default=1800, help="seconds per distributed launch"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="new output directory for results and raw samples",
    )
    args = parser.parse_args(argv)
    if (
        len(args.devices) not in _MTHREADS_INPUT_NAMES
        or len(set(args.devices)) != len(args.devices)
        or min(args.devices) < 0
    ):
        parser.error(
            "--devices requires 2, 4 or 8 distinct nonnegative physical device IDs"
        )
    args.tokens = list(MTHREADS_FULL_TOKENS) if args.full53 else (args.tokens or [16])
    if len(set(args.tokens)) != len(args.tokens) or not all(
        1 <= t <= 16384 for t in args.tokens
    ):
        parser.error("--tokens must be distinct integers from 1 to 16384")
    if (
        min(args.warmup, args.iterations, args.repeats) < 1
        or not math.isfinite(args.timeout)
        or args.timeout <= 0
    ):
        parser.error("warmup, iterations, repeats and timeout must be positive")
    if args.baseline_runtime is not None:
        args.baseline_runtime = args.baseline_runtime.resolve()
    args.world = len(args.devices)
    if args.input_dir is None:
        args.input_dir = (
            args.input_root
            / f"qwen36-35b-a3b-layer0-real-fp8-{_MTHREADS_INPUT_NAMES[args.world]}"
        )
    args.shared_path = args.input_dir / "shared.pt"
    args.weights_path = args.model_dir / "layers-0.safetensors"
    args.runtime_library = "libmusart.so"
    return args


def _summarize_mthreads_events(rank_samples, world, iterations):
    if (
        len(rank_samples) != world
        or any(len(samples) != iterations for samples in rank_samples)
        or not all(
            math.isfinite(x) and x > 0 for samples in rank_samples for x in samples
        )
    ):
        raise ValueError(
            "expected positive finite event samples from every rank and iteration"
        )
    maxima = [max(sample) for sample in zip(*rank_samples)]
    return {
        "rank_events_us": rank_samples,
        "iteration_max_rank_event_us": maxima,
        "event_mean_us": statistics.fmean(maxima),
    }


def _launch_mthreads_processes(command, env, log_path, timeout):
    with log_path.open("w") as log, subprocess.Popen(
        command,
        cwd=_MTHREADS_REPO_ROOT,
        env=env,
        stdout=log,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    ) as child:
        try:
            status = child.wait(timeout=timeout)
        except (subprocess.TimeoutExpired, KeyboardInterrupt):
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            child.wait()
            raise
        if status:
            raise RuntimeError(f"distributed launch exited {status}; see {log_path}")


def _mthreads_candidate_worker(job_path):
    job = json.loads(Path(job_path).read_text())
    if job["candidate"] != _MTHREADS_KERNEL:
        raise ValueError(f"expected {_MTHREADS_KERNEL} for every MThreads rank")
    ipc = job["transport"] == "ipc"
    if ipc:
        rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    else:
        rank = int(
            os.environ.get("PMI_RANK", os.environ.get("OMPI_COMM_WORLD_RANK", "-1"))
        )
        world = int(
            os.environ.get("PMI_SIZE", os.environ.get("OMPI_COMM_WORLD_SIZE", "0"))
        )
    if world != len(job["devices"]) or not 0 <= rank < world:
        raise RuntimeError("Rank layout differs from the benchmark request")
    device = job["devices"][rank]
    os.environ.setdefault(
        "TRITON_CACHE_DIR", str(Path(job_path).parent / "triton-cache" / f"rank{rank}")
    )
    device_runtime = ctypes.CDLL(job["runtime_library"], mode=ctypes.RTLD_GLOBAL)
    if device_runtime.musaSetDevice(device) != 0:
        raise RuntimeError(f"musaSetDevice failed for physical device {device}")
    if not ipc:
        lib = ctypes.CDLL(job["shim"], mode=ctypes.RTLD_GLOBAL)
        # Match the audited MPI worker: initialize the shim before importing Torch.
        lib.probe_nvshmem_init.restype = None
        lib.probe_nvshmem_init()
    sys.path.insert(0, str(_MTHREADS_SOURCE.parent))
    import torch
    import torch_musa

    import flaggems_vllm
    from flaggems_vllm.runtime.backend._mthreads.mega.megamoe import kernel
    from flaggems_vllm.testing import megamoe as support

    torch.set_num_threads(2)
    torch.musa.set_device(device)
    runtime = (
        support.MusaIpcRuntime(device_runtime, rank, world, device)
        if ipc
        else support.MtshmemRuntime(lib, rank, world, device)
    )
    try:
        if not ipc and (lib.probe_nvshmem_my_pe(), lib.probe_nvshmem_n_pes()) != (
            rank,
            world,
        ):
            raise RuntimeError("MT-SHMEM initialized an unexpected rank")
        case = support.load_case(
            job["shared"], job["weights"], rank, world, job["tokens"]
        )
        fixture = support.make_mthreads_context(runtime, case)
        args = (*fixture["inputs"], fixture["context"], fixture["output"])
        kernel.prepare_megamoe_fp8(*args)
        for _ in range(job["checks"]):
            fixture["symmetric"]["partial"].fill_(float("nan"))
            torch.musa.synchronize()
            runtime.barrier()
            flaggems_vllm.megamoe_fp8(*args)
            torch.musa.synchronize()
            runtime.barrier()
            correctness = support.assert_accuracy(case, fixture, rank, world)
        if job["verify_replay"]:
            support.verify_mthreads_replay(runtime, case, fixture)
            correctness["graph_replays"] = 13
        samples = []
        if job["mode"] != "correctness":
            for _ in range(job["warmup"]):
                runtime.barrier()
                flaggems_vllm.megamoe_fp8(*args)
                torch.musa.synchronize()
            for _ in range(job["iterations"]):
                start, end = (torch.musa.Event(enable_timing=True) for _ in range(2))
                runtime.barrier()
                start.record()
                flaggems_vllm.megamoe_fp8(*args)
                end.record()
                end.synchronize()
                samples.append(start.elapsed_time(end) * 1000)
            runtime.barrier()
            support.assert_accuracy(case, fixture, rank, world)
        path = Path(kernel.__file__).resolve()
        _write_mthreads_json(
            Path(job_path).parent / f"rank-{rank}.json",
            {
                "rank": rank,
                "world": world,
                "device": device,
                "tokens": job["tokens"],
                "candidate": _MTHREADS_KERNEL,
                "source": str(path),
                "source_sha256": _sha256(path),
                "torch_version": torch.__version__,
                "torch_musa_version": getattr(torch_musa, "__version__", None),
                "correctness": correctness,
                "events_us": samples,
            },
        )
    finally:
        runtime.close()


def _run_mthreads_candidate(args, directory, tokens, *, checks=1):
    directory.mkdir()
    job = directory / "job.json"
    _write_mthreads_json(
        job,
        {
            "mode": args.mode,
            "tokens": tokens,
            "devices": args.devices,
            "candidate": _MTHREADS_KERNEL,
            "warmup": args.warmup,
            "iterations": args.iterations,
            "transport": args.transport,
            "shim": str(args.mtshmem_shim),
            "shared": str(args.shared_path),
            "weights": str(args.weights_path),
            "runtime_library": args.runtime_library,
            "checks": checks,
            "verify_replay": args.verify_replay,
        },
    )
    env = os.environ.copy()
    env.pop("MUSA_VISIBLE_DEVICES", None)
    env.update(TMPDIR="/tmp", PYTHONDONTWRITEBYTECODE="1")
    worker = [str(Path(__file__).resolve()), "_candidate-worker", str(job)]
    if args.transport == "ipc":
        command = [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            f"--nproc-per-node={args.world}",
            *worker,
        ]
    else:
        env.update(
            LD_LIBRARY_PATH="/usr/local/mtshmem/lib:/usr/local/musa/lib:"
            + env.get("LD_LIBRARY_PATH", ""),
            NVSHMEM_REMOTE_TRANSPORT="none",
        )
        command = [
            str(args.mtshmem_launcher),
            "-launcher",
            "fork",
            "-np",
            str(args.world),
            sys.executable,
            "-B",
            "-u",
            *worker,
        ]
    _launch_mthreads_processes(command, env, directory / "run.log", args.timeout)
    raw = [directory / f"rank-{rank}.json" for rank in range(args.world)]
    ranks = [json.loads(path.read_text()) for path in raw]
    expected = _MTHREADS_SOURCE / "runtime/backend/_mthreads/mega/megamoe/kernel.py"
    digest = _sha256(expected)
    for rank, row in enumerate(ranks):
        if (
            (
                row["rank"],
                row["world"],
                row["device"],
                row["tokens"],
                row["source_sha256"],
            )
            != (rank, args.world, args.devices[rank], tokens, digest)
            or Path(row["source"]) != expected.resolve()
            or row["correctness"]["status"] != "PASS"
        ):
            raise RuntimeError(f"candidate rank result failed validation: {raw[rank]}")
    report = {
        "correctness": [row["correctness"] for row in ranks],
        "raw": [str(path) for path in raw],
    }
    if args.mode != "correctness":
        report.update(
            _summarize_mthreads_events(
                [row["events_us"] for row in ranks], args.world, args.iterations
            )
        )
    return report


def _run_mthreads_baseline(args, directory, tokens):
    directory.mkdir()
    raw = directory / "result.json"
    env = os.environ.copy()
    python = sys.executable
    if args.baseline_runtime is not None:
        env.update(json.loads((args.baseline_runtime / "launch-env.json").read_text()))
        python = str(args.baseline_runtime / "venv/bin/python")
    env.update(
        MUSA_VISIBLE_DEVICES=",".join(map(str, args.devices)),
        TMPDIR="/tmp",
        PYTHONDONTWRITEBYTECODE="1",
    )
    program = _MTHREADS_SOURCE / "testing/megamoe.py"
    command = [
        python,
        "-B",
        "-m",
        "torch.distributed.run",
        "--standalone",
        f"--nproc-per-node={args.world}",
        str(program),
        "--model-dir",
        str(args.model_dir),
        "--input-dir",
        str(args.input_dir),
        "--tokens",
        str(tokens),
        "--warmup",
        str(args.warmup),
        "--iters",
        str(args.iterations),
        "--output",
        str(raw),
    ]
    _launch_mthreads_processes(command, env, directory / "run.log", args.timeout)
    data = json.loads(raw.read_text())
    (point,) = data["results"]
    if (
        point["world"],
        point["tokens"],
        point["warmup"],
        point["samples"],
        point["finite"],
    ) != (args.world, tokens, args.warmup, args.iterations, True):
        raise RuntimeError(f"native vLLM result failed validation: {raw}")
    events = [[event[3] * 1000 for event in rank] for rank in point["rank_samples_ms"]]
    report = _summarize_mthreads_events(events, args.world, args.iterations)
    if report["iteration_max_rank_event_us"] != [
        event * 1000 for event in point["iteration_max_rank_event_ms"]
    ]:
        raise RuntimeError(f"native vLLM event aggregation mismatch: {raw}")
    return {
        **report,
        "raw": str(raw),
        "effective_tokens_per_rank": point["padded_tokens"],
        "metadata": data["metadata"],
        "source_sha256": _sha256(program),
    }


def _mthreads_trial_order(mode, trial):
    if mode != "compare":
        return ("megamoe",)
    return ("megamoe", "vllm") if trial % 2 == 0 else ("vllm", "megamoe")


def _benchmark_mthreads(args):
    for name in (
        "input_dir",
        "model_dir",
        "mtshmem_shim",
        "mtshmem_launcher",
        "shared_path",
        "weights_path",
        "output_dir",
    ):
        setattr(args, name, getattr(args, name).resolve())
    args.output_dir.mkdir(parents=True)
    report = {
        "schema_version": 1,
        "backend": "mthreads",
        "transport": args.transport,
        "verify_replay": args.verify_replay,
        "mode": args.mode,
        "np": args.world,
        "physical_devices": args.devices,
        "candidate": _MTHREADS_KERNEL,
        "tokens_per_rank": args.tokens,
        "model_dir": str(args.model_dir),
        "frozen_input_dir": str(args.input_dir),
        "warmup": args.warmup,
        "iterations": args.iterations,
        "repeats": args.repeats,
        "megamoe_statistic": "mean",
        "baseline_statistic": "mean",
        "point_timing": "device event around full expert-parallel MoE; reduce rank maxima per iteration",
        "rows": [],
    }
    _write_mthreads_json(args.output_dir / "summary.json", report)
    for tokens in args.tokens:
        trials = []
        for trial in range(args.repeats):
            row = {
                "repeat": trial + 1,
                "order": _mthreads_trial_order(args.mode, trial),
            }
            for name in row["order"]:
                directory = args.output_dir / f"t{tokens}-repeat{trial + 1}-{name}"
                launch = (
                    _run_mthreads_candidate
                    if name == "megamoe"
                    else _run_mthreads_baseline
                )
                row[name] = launch(args, directory, tokens)
            trials.append(row)
        point = {
            "tokens_per_rank": tokens,
            "megamoe_correctness": "PASS",
            "trials": trials,
        }
        if args.mode != "correctness":
            point["megamoe_us"] = statistics.fmean(
                t["megamoe"]["event_mean_us"] for t in trials
            )
        if args.mode == "compare":
            effective = {t["vllm"]["effective_tokens_per_rank"] for t in trials}
            (point["vllm_effective_tokens_per_rank"],) = effective
            point["vllm_us"] = statistics.fmean(
                t["vllm"]["event_mean_us"] for t in trials
            )
            point["speedup"] = point["vllm_us"] / point["megamoe_us"]
        report["rows"].append(point)
        _write_mthreads_json(args.output_dir / "summary.json", report)
        print(
            json.dumps({key: value for key, value in point.items() if key != "trials"}),
            flush=True,
        )
    if args.mode != "correctness":
        keys = ["tokens_per_rank", "megamoe_us"]
        if args.mode == "compare":
            keys.extend(("vllm_us", "speedup"))
        with (args.output_dir / "points.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            writer.writerows({key: row[key] for key in keys} for row in report["rows"])
        report["across_shapes"] = {
            "shape_count": len(report["rows"]),
            "megamoe_mean_us": statistics.fmean(
                row["megamoe_us"] for row in report["rows"]
            ),
        }
        if args.mode == "compare":
            ratios = [row["speedup"] for row in report["rows"]]
            vllm_mean = statistics.fmean(row["vllm_us"] for row in report["rows"])
            report["across_shapes"].update(
                vllm_mean_us=vllm_mean,
                speedup_min=min(ratios),
                speedup_max=max(ratios),
                speedup_mean=statistics.fmean(ratios),
                ratio_of_means=vllm_mean / report["across_shapes"]["megamoe_mean_us"],
            )
        _write_mthreads_json(args.output_dir / "summary.json", report)
    return report


def _mthreads_main(argv=None):
    _benchmark_mthreads(_parse_mthreads_args(argv))
    return 0


# MT-SHMEM must initialize before the candidate worker imports Torch.
if __name__ == "__main__":
    if sys.argv[1:2] == ["mthreads"]:
        raise SystemExit(_mthreads_main(sys.argv[2:]))
    if sys.argv[1:2] == ["_candidate-worker"]:
        _mthreads_candidate_worker(sys.argv[2])
        raise SystemExit(0)


# FlagTree's raw CUDA cache must be private to each worker process. Establish
# this before importing Triton through the benchmark harness or MegaMoE module.
_IS_WORKER = "--worker" in sys.argv
if _IS_WORKER:
    _local_rank = os.environ.get("LOCAL_RANK", "0")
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
    if flaggems_vllm.vendor_name == "hygon":
        return HygonMegaMoEBenchmark()
    return MegaMoEBenchmark()


def _run_mthreads_benchmark(tmp_path):
    if Config.query:
        print("MThreads MegaMoE FP8 EP2/EP4/EP8, H2048/I512/E256/TopK8")
        return
    import torch_musa  # noqa: F401

    if not torch.musa.is_available() or torch.musa.device_count() < 2:
        pytest.skip("requires at least two MUSA devices")
    selected = os.environ.get("FLAGGEMS_MEGAMOE_MTHREADS_DEVICES") or os.environ.get(
        "MEGAMOE_TEST_DEVICES"
    )
    if selected is None:
        visible = os.environ.get("MUSA_VISIBLE_DEVICES") or "0,1"
        selected = ",".join(visible.split(",")[:2])
    args = _parse_mthreads_args(
        [
            "--devices",
            selected,
            "--tokens",
            "16",
            "--mode",
            "compare",
            "--warmup",
            str(_iteration_count("--warmup", Config.warm_up, DEFAULT_WARMUP_TIME, 2)),
            "--iterations",
            str(_iteration_count("--iter", Config.repetition, DEFAULT_ITER_TIME, 5)),
            "--output-dir",
            str(tmp_path / "mthreads-compare"),
        ]
    )
    required_files = (
        args.shared_path,
        args.weights_path,
        args.model_dir / "config.json",
    )
    for path in required_files:
        if not path.is_file():
            pytest.skip(f"MThreads MegaMoE benchmark requires {path}")
    _benchmark_mthreads(args)


@pytest.mark.megamoe
def test_megamoe(tmp_path):
    if flaggems_vllm.vendor_name == "mthreads":
        _run_mthreads_benchmark(tmp_path)
        return
    if Config.query:
        _active_benchmark().run()
        return
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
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
        pytest.skip("MegaMoE benchmark is available on NVIDIA and Hygon only")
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


def _make_weights(local: dict[str, torch.Tensor], device):
    from flaggems_vllm.runtime.backend._hygon.mega.megamoe.api import MegaMoEWeights

    w13 = local["l1_weight_int8"]
    w13_scale = local["l1_weight_scale"].reshape(w13.shape[0], 2 * MODEL_INTERMEDIATE)
    return MegaMoEWeights(
        w1_gate_t=w13[:, :MODEL_INTERMEDIATE].transpose(1, 2).contiguous().to(device),
        w1_up_t=w13[:, MODEL_INTERMEDIATE:].transpose(1, 2).contiguous().to(device),
        w2_t=local["l2_weight_int8"].transpose(1, 2).contiguous().to(device),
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


def _correctness(actual: torch.Tensor, expected: torch.Tensor) -> dict[str, Any]:
    actual = actual.float().cpu()
    expected = expected.float().cpu()
    delta = actual - expected
    expected_norm = float(torch.linalg.vector_norm(expected))
    actual_norm = float(torch.linalg.vector_norm(actual))
    relative_l2 = float(torch.linalg.vector_norm(delta)) / max(expected_norm, 1.0e-12)
    cosine = float(torch.sum(actual * expected)) / max(
        actual_norm * expected_norm, 1.0e-12
    )
    return {
        "finite": bool(torch.isfinite(actual).all()),
        "relative_l2": relative_l2,
        "cosine_similarity": cosine,
        "max_absolute_error": float(delta.abs().max()),
        "passed": bool(torch.isfinite(actual).all())
        and relative_l2 <= 0.005
        and cosine >= 0.999,
    }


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
        correctness = _correctness(
            output[: args.correctness_tokens], expected.to(device)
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


if __name__ == "__main__":
    if _IS_WORKER:
        _run_worker(_parse_worker_config())
    else:
        _main(sys.argv[1:])
