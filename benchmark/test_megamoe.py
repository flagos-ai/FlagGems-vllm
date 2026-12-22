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

"""Shared multi-rank MegaMoE benchmark for NVIDIA, Hygon, Ascend and MThreads.

The NVIDIA worker owns distributed/NVSHMEM setup and input prepacking.  The
Hygon worker owns the corresponding DUSHMEM lifecycle and may also compare the
candidate with vLLM native expert parallelism.  Both paths keep communication,
expert compute, and the final combine inside the measured operator boundary.

Ascend times the complete BF16 call with a synchronized host clock or ACL Graph
replay with device events.

Run the MThreads path with ``python benchmark/test_megamoe.py mthreads --help``.
Use ``--verify-replay`` for untimed MUSA graph and context checks.

Run the Hygon path with ``torchrun --module``::

    DUSHMEM_REMOTE_TRANSPORT=none PYTHONPATH=src:. \
      python -m torch.distributed.run --standalone --nproc-per-node=8 \
      --module benchmark.test_megamoe \
      --master-addr=127.0.0.1 --master-port=29500 \
      --world-size 8 --tokens 512 \
      --data-dir /workspace/data/qwen36_int8/canonical \
      --warmup 20 --iterations 100 --output /tmp/megamoe-np8-t512.json

The canonical Qwen3.6 bundle is the same ``INT8 A1 + FP32 scale + TopK``
contract used by the migrated kernel. This module measures performance only;
numerical accuracy is verified separately in ``tests/test_megamoe.py``.

Add ``--compare-vllm-eager --repeats 5`` to measure the operator and the
included vLLM 0.18.1 native-EP eager baseline in the same ``torchrun``. That
paired mode excludes qA1/router from both paths, keeps dynamic qA2 inside both
timed regions, alternates trial order, and reports ``baseline / candidate``.
Hygon INT8 graph comparison is unsupported because the caller advances
the epoch on the host for every collective launch.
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
import tempfile
import time
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Any, Callable


def _mthreads_sha256(path: Path) -> str:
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
                "source_sha256": _mthreads_sha256(path),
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
    digest = _mthreads_sha256(expected)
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
    program = _MTHREADS_REPO_ROOT / "baseline/megamoe_fp8_mthreads.py"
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
        "source_sha256": _mthreads_sha256(program),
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
_IS_FP8_HYGON_WORKER = "--fp8-hygon-worker" in sys.argv
if _IS_WORKER:
    _local_rank = os.environ.get("LOCAL_RANK", "0")
    _cache_root = Path(
        os.environ.get("TRITON_CACHE_DIR", Path.home() / ".triton" / "cache")
    )
    os.environ["TRITON_CACHE_DIR"] = str(
        _cache_root.parent / f"{_cache_root.name}-megamoe-rank-{_local_rank}"
    )
elif "LOCAL_RANK" in os.environ and not _IS_FP8_HYGON_WORKER:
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
elif _IS_FP8_HYGON_WORKER:
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))

import pytest  # noqa: E402

import flaggems_vllm  # noqa: E402
from baseline import megamoe_fp8 as _fp8_baseline  # noqa: E402
from baseline import megamoe_int8 as _int8_baseline  # noqa: E402
from flaggems_vllm.testing.megamoe import SHAPE_DESC  # noqa: E402
from flaggems_vllm.testing.megamoe import StandaloneNvshmem  # noqa: E402
from flaggems_vllm.testing.megamoe import (  # noqa: E402
    configure_descriptor_allocator,
    interleave_l1_gate_up_rows,
    load_ascend_shapes,
    make_ascend_inputs,
    make_context,
    pool_tokens,
    require_ascend,
    run_ascend_workers,
    run_workers,
    shmem_rendezvous,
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
    stdout = run_workers(
        config.num_ranks,
        "--module",
        "benchmark.test_megamoe",
        *_worker_arguments(config),
        timeout=config.timeout,
    )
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


def _default_shapes(ep):
    tokens = (
        COMPREHENSIVE_TOKENS
        if Config.bench_level is BenchLevel.COMPREHENSIVE
        else CORE_TOKENS
    )
    return [(tokens_per_rank, 2048, 512, 256, 8, ep) for tokens_per_rank in tokens]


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
        self.shapes = _default_shapes(NUM_RANKS)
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


def _hygon_arch() -> str:
    if flaggems_vllm.vendor_name != "hygon" or not torch.cuda.is_available():
        return ""
    return str(getattr(torch.cuda.get_device_properties(0), "gcnArchName", "")).split(
        ":", 1
    )[0]


def _active_benchmark():
    if flaggems_vllm.vendor_name == "hygon":
        if _hygon_arch() == "gfx938":
            return HygonFP8MegaMoEBenchmark()
        return HygonMegaMoEBenchmark()
    return MegaMoEBenchmark()


@pytest.mark.megamoe
@pytest.mark.megamoe_fp8_mthreads
@pytest.mark.skipif(flaggems_vllm.vendor_name != "mthreads", reason="requires MUSA")
def test_megamoe_mthreads(tmp_path):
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
@pytest.mark.megamoe_fp8_hygon
def test_megamoe():
    if flaggems_vllm.vendor_name == "mthreads":
        pytest.skip("use test_megamoe_mthreads on MThreads")
    if flaggems_vllm.vendor_name == "ascend":
        pytest.skip("use test_megamoe_ascend on Ascend")
    if Config.query:
        _active_benchmark().run()
        return
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    if flaggems_vllm.vendor_name == "hygon":
        architecture = _hygon_arch()
        if architecture == "gfx938":
            if torch.cuda.device_count() < NUM_RANKS:
                pytest.skip("requires 8 visible gfx938 GPUs")
            if _fp8_baseline.load_native_megamoe() is None:
                pytest.skip("requires installed deepgemm.mega.mega_moe baseline")
            HygonFP8MegaMoEBenchmark().run()
            return
        if architecture != "gfx936":
            pytest.skip(f"requires gfx936 or gfx938, got {architecture or 'unknown'}")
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


_DEFAULT_SHAPE_FILE = Path(__file__).resolve().with_name("core_shapes.yaml")


def _measure_ascend(ep, shapes, directory):
    config = dict(
        shapes=shapes,
        warmup=Config.warm_up,
        iterations=Config.repetition,
        graph=Config.mode.value == "cudagraph",
    )
    (directory / "config.json").write_text(json.dumps(config))
    run_ascend_workers(ep, __name__, directory)
    ranks = [
        json.loads((directory / f"rank{rank}.json").read_text()) for rank in range(ep)
    ]
    if any(
        len(latencies) != len(shapes)
        or any(not math.isfinite(value) or value <= 0 for value in latencies)
        for latencies in ranks
    ):
        raise RuntimeError("missing or invalid MegaMoE timing results")
    return dict(zip(shapes, map(max, zip(*ranks))))


@torch.inference_mode()
def _run_ascend_worker(directory):
    import torch.distributed as dist
    import torch_npu  # noqa: F401

    from flaggems_vllm import megamoe, prepare_megamoe

    directory = Path(directory)
    config = json.loads((directory / "config.json").read_text())
    rank = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(rank)
    dist.init_process_group("hccl")
    group = dist.group.WORLD
    latencies = []
    try:
        for shape in config["shapes"]:
            tokens, _, _, _, topk, ep = shape
            if ep != dist.get_world_size(group):
                raise ValueError(f"shape {shape} does not match the worker group")
            x, ids, probs, w1, w2 = make_ascend_inputs(shape, seed=0, rank=rank)
            workspace = prepare_megamoe(
                w1,
                w2,
                group=group,
                capacity_tokens=max(1, tokens),
                topk=topk,
                rendezvous=shmem_rendezvous(),
            )

            def launch():
                return megamoe(x, ids, probs, workspace)

            try:
                workspace.compile(x, ids, probs)
                if config["graph"]:
                    latencies.append(
                        base.do_bench_cudagraph(
                            launch,
                            replay_count=config["iterations"],
                            warmup_replay_count=config["warmup"],
                            return_mode="mean",
                            rank_barrier=dist.barrier,
                        )
                    )
                    continue
                for _ in range(config["warmup"]):
                    launch()
                torch.npu.synchronize()
                samples = []
                for _ in range(config["iterations"]):
                    dist.barrier(group=group)
                    torch.npu.synchronize()
                    start = time.perf_counter_ns()
                    result = launch()
                    torch.npu.synchronize()
                    samples.append((time.perf_counter_ns() - start) / 1e6)
                    del result
                latencies.append(statistics.mean(samples))
            finally:
                workspace.close()
    finally:
        dist.destroy_process_group()
    (directory / f"rank{rank}.json").write_text(json.dumps(latencies))


class MegaMoEAscendBenchmark(base.Benchmark):
    DEFAULT_METRICS = ["latency"]
    DEFAULT_DTYPES = [torch.bfloat16]
    DEFAULT_SHAPE_DESC = SHAPE_DESC

    def __init__(self, ep, directory):
        super().__init__(OP_NAME, torch_op=None, gems_op=_measure_ascend)
        self.ep = ep
        self.directory = directory
        self.latencies = None

    def init_default_config(self):
        self.set_shapes(Config.shape_file)

    def set_shapes(self, shape_file_path=None):
        self.shape_desc = self.DEFAULT_SHAPE_DESC
        if (
            shape_file_path is None
            or Path(shape_file_path).resolve() == _DEFAULT_SHAPE_FILE
        ):
            self.shapes = _default_shapes(self.ep)
        else:
            self.shapes = [
                shape
                for shape in load_ascend_shapes(shape_file_path)
                if shape[5] == self.ep
            ]
            if not self.shapes:
                pytest.skip(f"no EP{self.ep} shapes in {shape_file_path}")

    def get_input_iter(self, dtype):
        if Config.mode.value not in ("operator", "cudagraph"):
            raise ValueError("MegaMoE requires --mode operator or cudagraph")
        if Config.parallel:
            raise ValueError("MegaMoE runs all ranks together")
        if Config.warm_up < 0 or Config.repetition < 1:
            raise ValueError("MegaMoE requires --warmup >= 0 and --iter > 0")
        yield from self.shapes

    def get_latency(self, op, *shape):
        if self.latencies is None:
            self.latencies = op(self.ep, self.shapes, self.directory)
        return self.latencies[shape]


@pytest.mark.megamoe
@pytest.mark.parametrize("ep", [2, 4, 8], ids=["ep2", "ep4", "ep8"])
def test_megamoe_ascend(tmp_path, ep):
    if flaggems_vllm.vendor_name != "ascend":
        pytest.skip("requires the Ascend backend")
    if not Config.query:
        require_ascend(ep)
    MegaMoEAscendBenchmark(ep, tmp_path).run()


TIMING_PROTOCOL = "hygon-single-launch-max-rank-event-v1"
DEFAULT_DATA_DIR = _int8_baseline.DEFAULT_DATA_DIR
HOST_SOURCE = _int8_baseline.HOST_SOURCE
DEFAULT_HOST_LIBRARY = _int8_baseline.DEFAULT_HOST_LIBRARY
SUPPORTED_WORLD_SIZES = _int8_baseline.SUPPORTED_WORLD_SIZES
MODEL_HIDDEN = _int8_baseline.MODEL_HIDDEN
MODEL_INTERMEDIATE = _int8_baseline.MODEL_INTERMEDIATE
MODEL_EXPERTS = _int8_baseline.MODEL_EXPERTS
MODEL_TOP_K = _int8_baseline.MODEL_TOP_K
_sha256 = _int8_baseline.sha256
_compile_host_library = _int8_baseline.compile_host_library
_DushmemRuntime = _int8_baseline.DushmemRuntime
_load_canonical = _int8_baseline.load_canonical
_make_weights = _int8_baseline.make_weights
_make_context = _int8_baseline.make_context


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

        dist.barrier()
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
            with set_forward_context(
                attn_metadata=None,
                vllm_config=vllm_config,
                num_tokens=args.tokens,
            ):
                dp_metadata = get_forward_context().dp_metadata
                if dp_metadata is None:
                    raise RuntimeError("vLLM did not create native-EP DP metadata")
                with dp_metadata.sp_local_sizes(1):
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
                            _, report = _measure_paired_repeat(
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
                                candidate_reports.append(report)
                            else:
                                baseline_reports.append(report)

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


class HygonFP8InputPreparationBenchmark(base.Benchmark):
    def __init__(self, native_preprocess):
        from flaggems_vllm.runtime.backend._hygon.mega.megamoe import prepare_hidden

        super().__init__(
            op_name="megamoe_fp8_hygon_preprocess",
            torch_op=native_preprocess,
            gems_op=prepare_hidden,
            dtypes=[torch.bfloat16],
        )

    def set_shapes(self, shape_file_path=None):
        self.shapes = [(rows, 5120, 6) for rows in (8, 32, 304, 1024)]
        self.shape_desc = "tokens, hidden, top_k"

    def get_input_iter(self, dtype):
        for rows, hidden_size, top_k in self.shapes:
            generator = torch.Generator(device=self.device).manual_seed(21)
            hidden = torch.randn(
                (rows, hidden_size),
                dtype=dtype,
                device=self.device,
                generator=generator,
            )
            ids = (
                torch.rand((rows, 384), device=self.device, generator=generator)
                .topk(top_k)
                .indices
            )
            weights = torch.randn(
                (rows, top_k), device=self.device, generator=generator
            ).softmax(dim=1)
            yield (
                hidden,
                ids,
                weights,
                torch.empty_like(hidden, dtype=torch.float8_e4m3fn),
                torch.empty(rows, dtype=torch.float32, device=self.device),
                torch.empty_like(ids),
                torch.empty_like(ids, dtype=torch.int32),
                torch.empty_like(weights),
            )


@pytest.mark.megamoe
@pytest.mark.megamoe_fp8_hygon
def test_megamoe_fp8_hygon_preprocess():
    if _hygon_arch() != "gfx938":
        pytest.skip("requires gfx938")
    if _fp8_baseline.load_native_megamoe() is None:
        pytest.skip("requires installed deepgemm.mega.mega_moe baseline")
    HygonFP8InputPreparationBenchmark(_fp8_baseline.native_preprocess).run()


_HYGON_FP8_INFERENCE_SHAPES = _fp8_baseline.INFERENCE_SHAPES
_HYGON_FP8_CORE_CASE_IDS = _fp8_baseline.CORE_CASE_IDS


def _hygon_fp8_bench_inputs(rows, seed, active_rows):
    generator = torch.Generator().manual_seed(seed)
    hidden = torch.randn((rows, 5120), dtype=torch.bfloat16, generator=generator)
    ids = torch.rand((rows, 384), generator=generator).topk(6).indices
    weights = torch.randn((rows, 6), generator=generator).softmax(dim=1)
    if active_rows < rows:
        hidden[active_rows:].zero_()
        ids[active_rows:] = -1
        weights[active_rows:].zero_()
    return hidden.cuda(), ids.cuda(), weights.cuda()


def _hygon_fp8_bench_weights(device, seed):
    generator = torch.Generator(device=device).manual_seed(seed)
    out = []
    for n, k in ((4608, 5120), (5120, 2304)):
        w = torch.empty((48, n, k), dtype=torch.float8_e4m3fn, device=device)
        for expert in range(48):
            values = torch.randn(
                (n, k), device=device, generator=generator, dtype=torch.bfloat16
            )
            w[expert].copy_((values * 24).to(torch.float8_e4m3fn))
        scale = (
            torch.rand((48, n), device=device, generator=generator) * 0.0004 + 0.0003
        )
        out.extend((w, scale))
    return tuple(out)


def _hygon_fp8_summarize_timing(
    cand_max: list[float], ref_max: list[float]
) -> dict[str, float]:
    """Summarize slowest-rank latency using ``base.Benchmark`` ratio-of-medians."""
    candidate_ms = statistics.median(cand_max)
    deepgemm_ms = statistics.median(ref_max)
    return {
        "candidate_ms": candidate_ms,
        "deepgemm_ms": deepgemm_ms,
        "speedup": deepgemm_ms / candidate_ms,
    }


def _hygon_fp8_pair_timing(candidate, incumbent, mode, pairs, repeats):
    """Run alternating AB/BA paired timing and aggregate slowest-rank latency."""
    cand_local_ms = []
    ref_local_ms = []
    if mode == "graph":
        for pair in range(pairs):
            elapsed = [0.0, 0.0]
            for index in (0, 1) if pair % 2 == 0 else (1, 0):
                fn = candidate if index == 0 else incumbent
                elapsed[index] = base.do_bench_cudagraph(
                    fn,
                    replay_count=repeats,
                    warmup_replay_count=1,
                    return_mode="mean",
                    rank_barrier=dist.barrier,
                )
            cand_local_ms.append(elapsed[0])
            ref_local_ms.append(elapsed[1])
    else:
        for call in (candidate, incumbent):
            for _ in range(2):
                call()
            torch.cuda.synchronize()
            dist.barrier()
        events = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        for pair in range(pairs):
            elapsed = [0.0, 0.0]
            for index in (0, 1) if pair % 2 == 0 else (1, 0):
                dist.barrier()
                events[0].record()
                fn = candidate if index == 0 else incumbent
                for _ in range(repeats):
                    fn()
                events[1].record()
                events[1].synchronize()
                elapsed[index] = events[0].elapsed_time(events[1]) / repeats
            cand_local_ms.append(elapsed[0])
            ref_local_ms.append(elapsed[1])

    cand_by_rank = _gather_objects(
        cand_local_ms, group=dist.group.WORLD, world_size=NUM_RANKS
    )
    ref_by_rank = _gather_objects(
        ref_local_ms, group=dist.group.WORLD, world_size=NUM_RANKS
    )
    _, cand_max = _aggregate_rank_samples(cand_by_rank)
    _, ref_max = _aggregate_rank_samples(ref_by_rank)
    return _hygon_fp8_summarize_timing(cand_max, ref_max)


def _check_hygon_fp8_rank_sync(workspace, *, case_id: str) -> None:
    """Gather sync_status across all ranks before raising on a sync failure."""
    if workspace._slab is None or workspace.sync_status is None:
        local_sync_status = -1
    else:
        torch.cuda.synchronize(workspace.device)
        local_sync_status = int(workspace.sync_status.item())
    by_rank = _gather_objects(
        local_sync_status, group=dist.group.WORLD, world_size=NUM_RANKS
    )
    if any(status != 0 for status in by_rank):
        raise RuntimeError(
            f"FP8 MegaMoE sync failed during timing on {case_id}: {by_rank}"
        )


def _run_hygon_fp8_bench_worker(args):
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    torch.backends.cuda.matmul.allow_tf32 = False
    dist.init_process_group("gloo", timeout=timedelta(seconds=300))
    try:
        from flaggems_vllm.runtime.backend._hygon.mega import (
            megamoe as _hygon_fp8_backend,
        )

        device = torch.device("cuda", rank)
        weights = _hygon_fp8_bench_weights(device, 387223 + rank)
        w1, s1, w2, s2 = weights
        with _fp8_baseline.HygonFP8NativeMegaMoEBaseline(
            weights,
            max_tokens=1024,
            group=dist.group.WORLD,
            cuda_graph_max_tokens_per_rank=1024,
        ) as native_baseline:
            local_pool = _hygon_fp8_backend.HygonFP8MegaMoELocalScratchPool(
                1024, device=device
            )
            w1_in = w1.clone()
            w2_in = w2.clone()
            with _hygon_fp8_backend.HygonFP8MegaMoEWorkspace(
                8, local_scratch_pool=local_pool
            ) as pack_ws:
                packed = pack_ws.prepare_weights_in_place(w1_in, s1, w2_in, s2)

            cases = (
                tuple(
                    case
                    for case in _HYGON_FP8_INFERENCE_SHAPES
                    if case[0] in _HYGON_FP8_CORE_CASE_IDS
                )
                if args.level == "core"
                else _HYGON_FP8_INFERENCE_SHAPES
            )
            results = {}
            for idx, (case_id, tokens, active_rows, mode) in enumerate(cases):
                inputs = _hygon_fp8_bench_inputs(
                    tokens, 10037 + idx * 97 + rank, active_rows
                )
                native_out = torch.empty_like(inputs[0])
                incumbent = native_baseline.make_runner(inputs, native_out)

                with _hygon_fp8_backend.HygonFP8MegaMoEWorkspace(
                    tokens, local_scratch_pool=local_pool
                ) as workspace:
                    workspace.warmup(*inputs, packed)

                    def candidate():
                        return flaggems_vllm.megamoe_fp8(*inputs, packed, workspace)

                    timing = _hygon_fp8_pair_timing(
                        candidate, incumbent, mode, args.pairs, args.repeats
                    )
                    _check_hygon_fp8_rank_sync(workspace, case_id=case_id)

                    if rank == 0:
                        results[case_id] = {
                            "case_id": case_id,
                            "tokens": tokens,
                            "active_rows": active_rows,
                            "mode": mode,
                            **timing,
                        }
                    torch.cuda.synchronize()
                    dist.barrier()
            if rank == 0:
                (args.output / "results.json").write_text(
                    json.dumps(results, indent=2) + "\n"
                )
    finally:
        dist.destroy_process_group()


class HygonFP8MegaMoEBenchmark(base.Benchmark):
    DEFAULT_METRICS = ["latency_base", "latency", "speedup"]
    DEFAULT_DTYPES = [torch.bfloat16]
    DEFAULT_SHAPE_DESC = (
        "tokens, active_rows, hidden, intermediate, num_experts, topk, num_ranks"
    )

    def __init__(self):
        self._results: dict[str, dict[str, Any]] | None = None
        super().__init__(
            op_name="megamoe_fp8",
            torch_op=self._baseline_latency,
            gems_op=self._candidate_latency,
            dtypes=self.DEFAULT_DTYPES,
        )

    def set_shapes(self, shape_file_path=None):
        cases = (
            _HYGON_FP8_INFERENCE_SHAPES
            if Config.bench_level is BenchLevel.COMPREHENSIVE
            else tuple(
                case
                for case in _HYGON_FP8_INFERENCE_SHAPES
                if case[0] in _HYGON_FP8_CORE_CASE_IDS
            )
        )
        self.shapes = [
            (tokens, active_rows, 5120, 2304, 384, 6, NUM_RANKS, case_id, mode)
            for case_id, tokens, active_rows, mode in cases
        ]
        self.shape_desc = self.DEFAULT_SHAPE_DESC

    def get_input_iter(self, dtype):
        for (
            tokens,
            active_rows,
            hidden,
            intermediate,
            num_experts,
            topk,
            num_ranks,
            case_id,
            mode,
        ) in self.shapes:
            yield (
                tokens,
                active_rows,
                hidden,
                intermediate,
                num_experts,
                topk,
                num_ranks,
                {"case_id": case_id, "mode": mode},
            )

    def _ensure_measured(self) -> dict[str, dict[str, Any]]:
        if self._results is not None:
            return self._results
        level = (
            "comprehensive"
            if Config.bench_level is BenchLevel.COMPREHENSIVE
            else "core"
        )
        with tempfile.TemporaryDirectory(prefix="megamoe_fp8_bench_") as tmpdir:
            out_dir = Path(tmpdir)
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
                str(NUM_RANKS),
                "--module",
                "benchmark.test_megamoe",
                "--fp8-hygon-worker",
                "--level",
                level,
                "--output",
                str(out_dir),
                "--pairs",
                "8",
                "--repeats",
                "4",
            ]
            completed = subprocess.run(
                command,
                capture_output=True,
                text=True,
                timeout=DEFAULT_TIMEOUT_S,
            )
            if completed.returncode:
                raise RuntimeError(completed.stdout + completed.stderr)
            self._results = json.loads((out_dir / "results.json").read_text())
        return self._results

    def _baseline_latency(self, case_id):
        return float(self._ensure_measured()[case_id]["deepgemm_ms"])

    def _candidate_latency(self, case_id):
        return float(self._ensure_measured()[case_id]["candidate_ms"])

    def get_latency(
        self,
        op,
        tokens,
        active_rows,
        hidden,
        intermediate,
        num_experts,
        topk,
        num_ranks,
        *,
        case_id,
        mode,
    ):
        return op(case_id)


@pytest.mark.megamoe
@pytest.mark.megamoe_fp8_hygon
def test_megamoe_fp8_speedup_matches_base_benchmark_ratio_of_medians():
    cand = [1.0, 2.0, 10.0]
    ref = [4.0, 3.0, 5.0]
    summary = _hygon_fp8_summarize_timing(cand, ref)
    assert summary["candidate_ms"] == pytest.approx(2.0)
    assert summary["deepgemm_ms"] == pytest.approx(4.0)
    assert summary["speedup"] == pytest.approx(
        summary["deepgemm_ms"] / summary["candidate_ms"]
    )


@pytest.mark.megamoe
@pytest.mark.megamoe_fp8_hygon
def test_megamoe_fp8_rank_sync_gathers_before_raising(monkeypatch):
    """A single-rank sync failure must still gather across all ranks before raising."""
    from types import SimpleNamespace

    gathered = []
    fake_ws = SimpleNamespace(
        _slab=object(),
        device=torch.device("cpu"),
        sync_status=torch.tensor([1], dtype=torch.int32),
    )
    monkeypatch.setattr(torch.cuda, "synchronize", lambda _dev=None: None)
    monkeypatch.setattr(dist, "group", SimpleNamespace(WORLD="world"), raising=False)

    def fake_gather(local_status, *, group, world_size):
        gathered.append((local_status, group, world_size))
        return [local_status] + [0] * (world_size - 1)

    monkeypatch.setattr(sys.modules[__name__], "_gather_objects", fake_gather)

    with pytest.raises(RuntimeError, match="sync failed"):
        _check_hygon_fp8_rank_sync(fake_ws, case_id="decode8")
    assert len(gathered) == 1
    assert gathered[0][0] == 1


@pytest.mark.megamoe
@pytest.mark.megamoe_fp8_hygon
def test_megamoe_hygon_benchmark_arch_isolation(monkeypatch):
    """Verify gfx936 selects HygonMegaMoEBenchmark and gfx938 selects HygonFP8MegaMoEBenchmark."""
    from types import SimpleNamespace

    monkeypatch.setattr(flaggems_vllm, "vendor_name", "hygon")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda idx=0: SimpleNamespace(
            gcnArchName="gfx936:sramecc+:xnack-", major=9, minor=0
        ),
    )
    assert isinstance(_active_benchmark(), HygonMegaMoEBenchmark)

    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda idx=0: SimpleNamespace(
            gcnArchName="gfx938:sramecc+:xnack-", major=9, minor=0
        ),
    )
    assert isinstance(_active_benchmark(), HygonFP8MegaMoEBenchmark)


if __name__ == "__main__":
    if _IS_WORKER:
        _run_worker(_parse_worker_config())
    elif _IS_FP8_HYGON_WORKER:
        cli = argparse.ArgumentParser(description=__doc__)
        cli.add_argument("--fp8-hygon-worker", action="store_true", required=True)
        cli.add_argument("--level", choices=("core", "comprehensive"), required=True)
        cli.add_argument("--output", type=Path, required=True)
        cli.add_argument("--pairs", type=int, default=8)
        cli.add_argument("--repeats", type=int, default=4)
        _run_hygon_fp8_bench_worker(cli.parse_args())
    elif "--ascend-worker" in sys.argv:
        _run_ascend_worker(sys.argv[-1])
    else:
        _main(sys.argv[1:])
