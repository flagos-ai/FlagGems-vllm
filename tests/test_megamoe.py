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

"""Shared tests for the public NVIDIA, Hygon and Ascend MegaMoE entry points."""

from __future__ import annotations

import argparse
import ctypes
import faulthandler
import inspect
import json
import os
import socket
import subprocess
import sys
from contextlib import ExitStack
from dataclasses import FrozenInstanceError, dataclass, fields
from datetime import timedelta
from pathlib import Path
from typing import Any
from unittest import TestCase

_IS_ACCURACY_WORKER = "--accuracy-worker" in sys.argv
_IS_INT8_HYGON_ACCURACY_WORKER = "--int8-hygon-accuracy-worker" in sys.argv
_IS_FP8_HYGON_WORKER = "--ep8-worker" in sys.argv
if _IS_ACCURACY_WORKER or _IS_INT8_HYGON_ACCURACY_WORKER:
    _local_rank = os.environ.get("LOCAL_RANK", "0")
    _cache_root = Path(
        os.environ.get("TRITON_CACHE_DIR", Path.home() / ".triton" / "cache")
    )
    os.environ["TRITON_CACHE_DIR"] = str(
        _cache_root.parent / f"{_cache_root.name}-megamoe-test-rank-{_local_rank}"
    )

import pytest  # noqa: E402
import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402
import triton  # noqa: E402
import triton.language as tl  # noqa: E402
from triton import knobs  # noqa: E402

if _IS_ACCURACY_WORKER or _IS_INT8_HYGON_ACCURACY_WORKER:
    torch.cuda.set_device(int(_local_rank))

# The worker cache and CUDA device must be selected before these imports.
# isort: off
import flaggems_vllm  # noqa: E402
from baseline import megamoe_fp8 as _fp8_baseline  # noqa: E402
from baseline import megamoe_int8 as _int8_baseline  # noqa: E402

_IS_ASCEND = flaggems_vllm.vendor_name == "ascend"
if flaggems_vllm.vendor_name == "nvidia":
    from flaggems_vllm.runtime.backend._nvidia.hopper.ops import (  # noqa: E402
        megamoe as hopper_megamoe,
    )
else:
    hopper_megamoe = None
from flaggems_vllm.testing.megamoe import StandaloneNvshmem  # noqa: E402
from flaggems_vllm.testing.megamoe import (  # noqa: E402
    ascend_reference,
    check_ascend_output,
    configure_descriptor_allocator,
    interleave_l1_gate_up_rows,
    make_ascend_inputs,
    make_context,
    pool_tokens,
    require_ascend,
    run_ascend_workers,
    shmem_rendezvous,
)
from flaggems_vllm.utils.triton_version_utils import has_triton_tle  # noqa: E402

# isort: on

pytestmark = pytest.mark.megamoe
HYGON_CANONICAL_DATA = _int8_baseline.DEFAULT_DATA_DIR
_W8A8_RTOL = _int8_baseline.W8A8_RTOL
_VLLM_ATOL = _int8_baseline.VLLM_ATOL


def _correctness(
    actual: torch.Tensor,
    expected: torch.Tensor,
    *,
    atol: float = _VLLM_ATOL,
    rtol: float = _W8A8_RTOL,
    rel_l2_limit: float = 0.005,
    cosine_min: float = 0.999,
) -> dict[str, Any]:
    # Return failures for the caller to gather before any rank raises.
    if actual.shape != expected.shape:
        return {
            "passed": False,
            "actual_shape": list(actual.shape),
            "expected_shape": list(expected.shape),
        }
    # Long FP32 reductions can produce a cosine above one; use CPU FP64 for
    # norms and inner products so the accuracy check stays exact.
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
    limit = expected.abs().mul_(rtol).add_(atol)
    mismatches = ~finite | (delta > limit)
    count = int(torch.count_nonzero(mismatches))
    report = {
        "finite": bool(finite.all()),
        "relative_l2": relative_l2,
        "cosine_similarity": cosine,
        "max_absolute_error": float(delta.max()),
        "atol": atol,
        "rtol": rtol,
        "total_elements": actual.numel(),
        "mismatched_elements": count,
        "mismatched_tokens": int(torch.count_nonzero(mismatches.any(dim=1))),
        "passed": count == 0 and relative_l2 <= rel_l2_limit and cosine >= cosine_min,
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


def _is_hopper():
    return (
        flaggems_vllm.vendor_name == "nvidia"
        and torch.cuda.is_available()
        and torch.cuda.get_device_capability()[0] == 9
    )


def _hygon_arch() -> str:
    if flaggems_vllm.vendor_name != "hygon" or not torch.cuda.is_available():
        return ""
    properties = torch.cuda.get_device_properties(0)
    return str(getattr(properties, "gcnArchName", "")).split(":", 1)[0]


def _is_hygon_gfx936() -> bool:
    return _hygon_arch() == "gfx936"


def _is_hygon_gfx938() -> bool:
    return _hygon_arch() == "gfx938"


def _run_torchrun(worker_arguments, *, num_ranks=2, timeout=900):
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
        str(num_ranks),
        *worker_arguments,
    ]
    repo_root = str(Path(__file__).resolve().parent.parent)
    env = os.environ.copy()
    existing_pythonpath = env.get("PYTHONPATH")
    if existing_pythonpath:
        entries = existing_pythonpath.split(os.pathsep)
        if repo_root not in entries:
            env["PYTHONPATH"] = os.pathsep.join([repo_root, existing_pythonpath])
    else:
        env["PYTHONPATH"] = repo_root
    completed = subprocess.run(
        command,
        capture_output=True,
        text=True,
        timeout=timeout,
        env=env,
    )
    if completed.returncode:
        pytest.fail(completed.stdout + completed.stderr)


@pytest.mark.skipif(
    not (_is_hopper() and has_triton_tle(3, 6, 0)),
    reason="requires Hopper with FlagTree TLE",
)
def test_megamoe_fp8_is_exported_on_hopper():
    assert callable(hopper_megamoe.megamoe_fp8)
    assert flaggems_vllm.megamoe_fp8 is hopper_megamoe.megamoe_fp8


@dataclass(frozen=True)
class _AccuracyConfig:
    num_ranks: int = 2
    tokens: int = 2
    hidden: int = 128
    intermediate: int = 128
    num_experts: int = 2
    topk: int = 1
    stages: int = 2
    max_recv: int = 128


def _make_accuracy_inputs(config: _AccuracyConfig, rank: int, device):
    generator = torch.Generator().manual_seed(20261105)
    fp8 = torch.float8_e4m3fn

    inputs = torch.randn(
        config.num_ranks,
        config.tokens,
        config.hidden,
        generator=generator,
    ).mul_(0.25)
    input_scales = (
        torch.rand(
            config.num_ranks,
            config.tokens,
            config.hidden // 128,
            generator=generator,
        )
        .mul_(0.25)
        .add_(0.75)
    )
    w1_logical = torch.randn(
        config.num_experts,
        2 * config.intermediate,
        config.hidden,
        generator=generator,
    ).mul_(0.125)
    w1_scales = (
        torch.rand(
            config.num_experts,
            config.intermediate // 64,
            config.hidden // 128,
            generator=generator,
        )
        .mul_(0.25)
        .add_(0.75)
    )
    w2 = torch.randn(
        config.num_experts,
        config.hidden,
        config.intermediate,
        generator=generator,
    ).mul_(0.125)
    w2_scales = (
        torch.rand(
            config.num_experts,
            config.hidden // 128,
            config.intermediate // 128,
            generator=generator,
        )
        .mul_(0.25)
        .add_(0.75)
    )

    inputs = inputs.to(device=device, dtype=fp8)
    input_scales = input_scales.to(device)
    w1_logical = w1_logical.to(device=device, dtype=fp8)
    w1_scales = w1_scales.to(device)
    w2 = w2.to(device=device, dtype=fp8)
    w2_scales = w2_scales.to(device)
    w1_packed = interleave_l1_gate_up_rows(w1_logical)

    topk_all = torch.empty(
        config.num_ranks,
        config.tokens,
        config.topk,
        dtype=torch.int64,
    )
    for source_rank in range(config.num_ranks):
        topk_all[source_rank].fill_(1 - source_rank)
    topk_weights = torch.tensor([[0.75], [1.25]], dtype=torch.float32, device=device)

    local_slice = slice(rank, rank + 1)
    operands = (
        inputs[rank].contiguous(),
        input_scales[rank].contiguous(),
        topk_all[rank].to(device),
        topk_weights,
        w1_packed[local_slice].contiguous(),
        w1_scales[local_slice].contiguous(),
        w2[local_slice].contiguous(),
        w2_scales[local_slice].contiguous(),
    )
    reference_inputs = (
        inputs[rank],
        input_scales[rank],
        topk_all[rank].to(device),
        topk_weights,
        w1_logical,
        w1_scales,
        w2,
        w2_scales,
    )
    return operands, reference_inputs, topk_all


def _reference_megamoe(
    input_fp8,
    input_scales,
    topk_ids,
    topk_weights,
    w1,
    w1_scales,
    w2,
    w2_scales,
):
    tokens, hidden = input_fp8.shape
    intermediate = w2.shape[-1]
    output = torch.zeros(tokens, hidden, dtype=torch.float32, device=input_fp8.device)

    for token in range(tokens):
        for route in range(topk_ids.shape[1]):
            expert = int(topk_ids[token, route])
            l1 = torch.zeros(
                2 * intermediate, dtype=torch.float32, device=input_fp8.device
            )
            for n_block in range((2 * intermediate) // 128):
                n_start = n_block * 128
                for k_block in range(hidden // 128):
                    k_start = k_block * 128
                    product = (
                        input_fp8[token, k_start : k_start + 128].float()
                        @ w1[
                            expert,
                            n_start : n_start + 128,
                            k_start : k_start + 128,
                        ]
                        .float()
                        .T
                    )
                    l1[n_start : n_start + 128] += product * (
                        input_scales[token, k_block]
                        * w1_scales[expert, n_block, k_block]
                    )

            gate, up = l1.chunk(2)
            swiglu = gate / (1.0 + torch.exp(-gate)) * up
            route_weight = topk_weights[token, route]
            segments = swiglu.reshape(intermediate // 64, 64)
            amax = segments.abs().amax(dim=1) * route_weight.abs()
            scaled = amax / 448.0
            segment_scales = torch.where(
                scaled > 0,
                torch.exp2(torch.ceil(torch.log2(scaled))),
                torch.ones_like(scaled),
            )
            quantized = (segments * (route_weight / segment_scales)[:, None]).to(
                torch.float8_e4m3fn
            )

            partial = torch.zeros(hidden, dtype=torch.float32, device=input_fp8.device)
            for n_block in range(hidden // 128):
                n_start = n_block * 128
                for k_block in range(intermediate // 128):
                    k_start = k_block * 128
                    weight_scale = w2_scales[expert, n_block, k_block]
                    low = (
                        quantized[2 * k_block].float()
                        @ w2[
                            expert,
                            n_start : n_start + 128,
                            k_start : k_start + 64,
                        ]
                        .float()
                        .T
                    )
                    high = (
                        quantized[2 * k_block + 1].float()
                        @ w2[
                            expert,
                            n_start : n_start + 128,
                            k_start + 64 : k_start + 128,
                        ]
                        .float()
                        .T
                    )
                    partial[n_start : n_start + 128] += weight_scale * (
                        low * segment_scales[2 * k_block]
                        + high * segment_scales[2 * k_block + 1]
                    )
            output[token] += partial.to(torch.bfloat16).float()

    return output.to(torch.bfloat16)


def _run_accuracy_worker() -> None:
    config = _AccuracyConfig()
    with StandaloneNvshmem() as runtime:
        assert runtime.world_size == config.num_ranks
        configure_descriptor_allocator(runtime.device)
        operands, reference_inputs, topk_all = _make_accuracy_inputs(
            config, runtime.rank, runtime.device
        )
        pool_size = pool_tokens(topk_all, config)
        context = make_context(config, runtime, pool_size)
        output = hopper_megamoe.megamoe_fp8(
            *operands,
            context,
            stages=config.stages,
        )
        torch.cuda.synchronize(runtime.device)
        reference = _reference_megamoe(*reference_inputs)

        relative_l2 = (
            output.float() - reference.float()
        ).norm() / reference.float().norm().clamp_min(1e-12)
        cosine = torch.nn.functional.cosine_similarity(
            output.float().flatten(), reference.float().flatten(), dim=0
        )
        assert float(relative_l2) < 0.02, relative_l2
        assert float(cosine) > 0.999, cosine


@pytest.mark.skipif(
    not (_is_hopper() and has_triton_tle(3, 6, 0)),
    reason="requires Hopper with FlagTree TLE",
)
def test_megamoe_fp8_accuracy(monkeypatch):
    if torch.cuda.device_count() < 2:
        pytest.skip("requires two visible Hopper GPUs")

    # This single-node accuracy case communicates through CUDA P2P.
    monkeypatch.setenv("NVSHMEM_REMOTE_TRANSPORT", "none")
    _run_torchrun(
        [str(Path(__file__).resolve()), "--accuracy-worker"],
    )


def _run_int8_hygon_accuracy_worker(args) -> None:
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
            _int8_baseline.compile_host_library(args.host_library)
        dist.barrier()
        runtime = _int8_baseline.DushmemRuntime(
            ctypes.CDLL(str(args.host_library)), rank, world_size, local_rank
        )
        runtime.initialize()

        _, shared_cpu, local_cpu = _int8_baseline.load_canonical(
            args.data_dir,
            rank,
            world_size,
            args.tokens,
            verify=False,
        )
        weights = _int8_baseline.make_weights(local_cpu, device)
        context = _int8_baseline.make_context(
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

        expected = _int8_baseline.cpu_reference(
            shared_cpu,
            local_cpu,
            rank,
            world_size,
            args.tokens,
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
        correctness = _correctness(output, expected, atol=0.0)
        gathered_correctness = [None] * world_size
        dist.all_gather_object(gathered_correctness, correctness)
        if not all(item["passed"] for item in gathered_correctness):
            raise AssertionError(
                f"MegaMoE INT8 correctness failed: {gathered_correctness}"
            )
    finally:
        if runtime is not None:
            torch.cuda.synchronize(device)
            dist.barrier()
            runtime.close()
        if dist.is_initialized():
            dist.destroy_process_group()


@pytest.mark.megamoe_int8
def test_megamoe_int8_rejects_isolated_error():
    expected = torch.ones((2, 2048), dtype=torch.bfloat16)
    actual = expected.clone()
    actual[1, 17] = 1.0625
    report = _correctness(actual, expected)
    assert report["relative_l2"] <= 0.005
    assert report["cosine_similarity"] >= 0.999
    assert not report["passed"]
    assert report["mismatched_elements"] == report["mismatched_tokens"] == 1
    assert report["worst_mismatch"]["token"] == 1
    assert report["worst_mismatch"]["channel"] == 17


@pytest.mark.megamoe_int8
def test_megamoe_int8_rejects_global_drift():
    expected = torch.ones((2, 2048), dtype=torch.bfloat16)
    report = _correctness(expected + 2**-7, expected)
    assert report["mismatched_elements"] == 0
    assert report["relative_l2"] > 0.005
    assert not report["passed"]


@pytest.mark.megamoe_int8
def test_megamoe_int8_elementwise_tolerances():
    expected = torch.ones((2, 2048), dtype=torch.float64)
    expected[0, :2] = torch.tensor([0.0, -1.0])
    actual = expected.clone()
    actual[0, 0] = _VLLM_ATOL
    actual[0, 1] -= _VLLM_ATOL + _W8A8_RTOL
    assert _correctness(actual, expected)["passed"]
    assert not _correctness(actual, expected, atol=0.0)["passed"]
    actual[0, :2] *= 1.0001
    report = _correctness(actual, expected)
    assert not report["passed"]
    assert report["mismatched_elements"] == 2
    assert report["mismatched_tokens"] == 1


@pytest.mark.megamoe_int8
def test_megamoe_int8_finite_and_shape_checks():
    zeros = torch.zeros((2, 16))
    assert _correctness(zeros, zeros)["passed"]
    tiny = torch.full_like(zeros, 1e-8)
    assert _correctness(tiny, tiny)["passed"]
    assert not _correctness(zeros, tiny)["passed"]
    assert not _correctness(zeros[:1], zeros)["passed"]
    for value in (float("inf"), float("nan")):
        invalid = zeros.clone()
        invalid[0, 0] = value
        for actual, expected in (
            (invalid, zeros),
            (zeros, invalid),
            (invalid, invalid),
        ):
            report = _correctness(actual, expected)
            assert not report["finite"]
            assert not report["passed"]
            assert report["mismatched_elements"] == 1


@pytest.mark.megamoe_int8
@pytest.mark.skipif(not _is_hygon_gfx936(), reason="requires Hygon gfx936")
def test_megamoe_int8_accuracy(monkeypatch):
    """Verify multi-rank W8A8 MegaMoE accuracy against the exact integer CPU reference."""

    if torch.cuda.device_count() < 2:
        pytest.skip("requires two visible Hygon GPUs")
    if not (HYGON_CANONICAL_DATA / "manifest.json").is_file():
        pytest.skip(f"canonical W8A8 data not found at {HYGON_CANONICAL_DATA}")
    monkeypatch.setenv("DUSHMEM_REMOTE_TRANSPORT", "none")
    _run_torchrun(
        [
            str(Path(__file__).resolve()),
            "--int8-hygon-accuracy-worker",
            "--world-size",
            "2",
            "--tokens",
            "2",
            "--data-dir",
            str(HYGON_CANONICAL_DATA),
            "--ncta",
            "8",
        ],
        timeout=1200,
    )


from flaggems_vllm.runtime import device  # noqa: E402
from flaggems_vllm.runtime.backend._hygon.mega.megamoe.api import (  # noqa: E402
    MegaMoEContext,
    MegaMoETileConfig,
    MegaMoEWeights,
    default_tile_config,
    megamoe_int8,
    prepare_megamoe_int8,
)
from flaggems_vllm.runtime.backend._hygon.mega.megamoe.kernel import (  # noqa: E402
    _local_epoch_barrier,
)

# The native EP baseline is written against the HCU vLLM build, so it is only
# imported on Hygon. Other vLLM versions do not provide the classes it extends.
if flaggems_vllm.vendor_name == "hygon":
    from flaggems_vllm.testing.megamoe_hygon_baseline import (  # noqa: E402
        COMMUNICATION_BACKEND,
        VLLM_REQUIRED_VERSION,
        HcuNativeEpInt8Baseline,
        NativeEpContract,
        PrequantizedHcuTritonExperts,
    )

_requires_hygon_baseline = pytest.mark.skipif(
    flaggems_vllm.vendor_name != "hygon",
    reason="the native EP baseline is only available on Hygon",
)


@triton.jit
def _hygon_local_barrier_fault_probe(
    done,
    released,
    sync_status,
    result,
    EPOCH: tl.constexpr,
    DECLARED_NCTA: tl.constexpr,
    NCTA_POW2: tl.constexpr,
    MAX_SPINS: tl.constexpr,
):
    ready = _local_epoch_barrier(
        done,
        released,
        sync_status,
        EPOCH,
        0,
        DECLARED_NCTA,
        NCTA_POW2,
        MAX_SPINS,
    )
    tl.store(result + tl.program_id(0), tl.where(ready, 1, -1))


@triton.jit
def _hygon_local_barrier_visibility_probe(
    payload,
    observed,
    done,
    released,
    sync_status,
    WIDTH: tl.constexpr,
    NCTA: tl.constexpr,
    NCTA_POW2: tl.constexpr,
    ITERATIONS: tl.constexpr,
    MAX_SPINS: tl.constexpr,
):
    """Exercise multi-warp producer visibility across a reusable grid barrier."""

    pid = tl.program_id(0)
    offsets = tl.arange(0, WIDTH)
    peer = (pid + 1) % NCTA
    for iteration in tl.range(0, ITERATIONS):
        epoch = iteration + 1
        values = epoch * 1_000_000 + pid * WIDTH + offsets
        tl.store(payload + pid * WIDTH + offsets, values)
        _local_epoch_barrier(
            done,
            released,
            sync_status,
            epoch,
            0,
            NCTA,
            NCTA_POW2,
            MAX_SPINS,
        )
        peer_values = tl.load(payload + peer * WIDTH + offsets)
        destination = (iteration * NCTA + pid) * WIDTH + offsets
        tl.store(observed + destination, peer_values)
        _local_epoch_barrier(
            done,
            released,
            sync_status,
            epoch,
            1,
            NCTA,
            NCTA_POW2,
            MAX_SPINS,
        )


@pytest.mark.megamoe
@pytest.mark.megamoe_int8
def test_megamoe_int8_python_contract():
    assert list(inspect.signature(megamoe_int8).parameters) == [
        "input_int8",
        "input_scales",
        "topk_ids",
        "topk_weights",
        "weights",
        "context",
        "output",
    ]
    assert [field.name for field in fields(MegaMoEWeights)] == [
        "w1_gate_t",
        "w1_up_t",
        "w2_t",
        "w1_gate_scale",
        "w1_up_scale",
        "w2_scale",
    ]
    context_fields = {field.name for field in fields(MegaMoEContext)}
    assert {
        "rank",
        "world_size",
        "tokens_per_rank",
        "tile",
        "q_local",
        "q_table",
        "route_queue",
        "sync_status",
        "output",
        "epoch",
        "lock",
        "_poisoned",
    } <= context_fields
    assert callable(MegaMoEContext.raise_if_sync_failed)


@pytest.mark.megamoe_int8
def test_hygon_barrier_uses_cooperative_fail_closed_launch():
    from flaggems_vllm.runtime.backend._hygon.mega.megamoe import kernel

    assert "prepare_megamoe_int8" in inspect.getsource(megamoe_int8)
    launch_source = inspect.getsource(prepare_megamoe_int8)
    publish_source = kernel._publish_epoch.src
    local_barrier_source = kernel._local_epoch_barrier.src
    rank_barrier_source = kernel._rank_epoch_barrier.src
    kernel_source = kernel.hcu_megamoe.src
    assert "launch_cooperative_grid=True" in launch_source
    assert "tl.atomic_cas" in publish_source
    assert "tl.abs(observed) < epoch" in publish_source
    assert "spins < MAX_SPINS" in local_barrier_source
    assert "_publish_epoch" in local_barrier_source
    assert "-epoch" in local_barrier_source
    assert "spins < MAX_SPINS" in rank_barrier_source
    assert "_publish_epoch" in rank_barrier_source
    assert "-epoch" in rank_barrier_source
    assert local_barrier_source.count("tl.debug_barrier()") == 2
    assert rank_barrier_source.count("tl.debug_barrier()") == 2
    local_publish = local_barrier_source.index("tl.atomic_xchg(")
    local_success = local_barrier_source.rindex("success = decision == epoch")
    local_release = local_barrier_source.rindex("return success")
    assert local_barrier_source.index("tl.debug_barrier()") < local_publish
    assert (
        local_success
        < local_barrier_source.rindex("tl.debug_barrier()")
        < local_release
    )
    rank_single_cta = rank_barrier_source.index("if NCTA == 1:")
    rank_single_cta_ready = rank_barrier_source.index("local_ready = True")
    rank_success = rank_barrier_source.rindex("success = decision == epoch")
    rank_release = rank_barrier_source.rindex("return success")
    assert (
        rank_single_cta
        < rank_barrier_source.index("tl.debug_barrier()")
        < rank_single_cta_ready
    )
    assert (
        rank_success < rank_barrier_source.rindex("tl.debug_barrier()") < rank_release
    )
    assert kernel_source.count("if not local_ready:") == 6
    assert kernel_source.count("if not rank_ready:") == 2


@pytest.mark.megamoe_int8
@pytest.mark.skipif(not _is_hygon_gfx936(), reason="requires Hygon gfx936")
def test_hygon_local_barrier_missing_cta_fails_closed():
    """A missing CTA must publish abort instead of fake success or hanging."""

    launched_ncta = 8
    declared_ncta = launched_ncta + 1
    device = torch.device("cuda:0")
    done = torch.zeros(declared_ncta, dtype=torch.int32, device=device)
    released = torch.zeros(1, dtype=torch.int32, device=device)
    sync_status = torch.zeros(1, dtype=torch.int32, device=device)
    result = torch.zeros(launched_ncta, dtype=torch.int32, device=device)

    _hygon_local_barrier_fault_probe[(launched_ncta,)](
        done,
        released,
        sync_status,
        result,
        EPOCH=1,
        DECLARED_NCTA=declared_ncta,
        NCTA_POW2=16,
        MAX_SPINS=128,
        num_warps=4,
        launch_cooperative_grid=True,
    )
    torch.cuda.synchronize(device)

    assert done.cpu().tolist() == [1] * launched_ncta + [0]
    assert int(released.item()) == -1
    assert int(sync_status.item()) == 1
    assert result.cpu().tolist() == [-1] * launched_ncta


@pytest.mark.megamoe_int8
@pytest.mark.skipif(not _is_hygon_gfx936(), reason="requires Hygon gfx936")
def test_hygon_local_barrier_preserves_multi_warp_visibility():
    """Every producer warp must finish before a peer CTA consumes its row."""

    ncta = 8
    width = 4096
    iterations = 32
    device = torch.device("cuda:0")
    payload = torch.full((ncta, width), -1, dtype=torch.int32, device=device)
    observed = torch.full(
        (iterations, ncta, width), -1, dtype=torch.int32, device=device
    )
    done = torch.zeros((2, ncta), dtype=torch.int32, device=device)
    released = torch.zeros(2, dtype=torch.int32, device=device)
    sync_status = torch.zeros(1, dtype=torch.int32, device=device)

    _hygon_local_barrier_visibility_probe[(ncta,)](
        payload,
        observed,
        done,
        released,
        sync_status,
        WIDTH=width,
        NCTA=ncta,
        NCTA_POW2=ncta,
        ITERATIONS=iterations,
        MAX_SPINS=1_000_000,
        num_warps=8,
        launch_cooperative_grid=True,
    )
    torch.cuda.synchronize(device)

    epochs = torch.arange(1, iterations + 1, dtype=torch.int32)[:, None, None]
    peers = (torch.arange(ncta, dtype=torch.int32) + 1) % ncta
    columns = torch.arange(width, dtype=torch.int32)[None, None, :]
    expected = epochs * 1_000_000 + peers[None, :, None] * width + columns
    torch.testing.assert_close(observed.cpu(), expected)
    assert int(sync_status.item()) == 0
    assert done.cpu().tolist() == [[iterations] * ncta] * 2
    assert released.cpu().tolist() == [iterations, iterations]


@pytest.mark.megamoe
@pytest.mark.megamoe_int8
@pytest.mark.parametrize(
    "tokens,expected",
    [
        (1, MegaMoETileConfig(32, 64, 128, 64, 32, 4)),
        (4, MegaMoETileConfig(32, 64, 128, 64, 32, 4)),
        (5, MegaMoETileConfig(32, 128, 128, 64, 32, 4)),
        (64, MegaMoETileConfig(32, 128, 128, 64, 32, 4)),
        (65, MegaMoETileConfig(32, 128, 128, 64, 32, 8)),
        (256, MegaMoETileConfig(32, 128, 128, 64, 32, 8)),
        (257, MegaMoETileConfig(64, 128, 128, 256, 8, 8)),
        (512, MegaMoETileConfig(64, 128, 128, 256, 8, 8)),
        (513, MegaMoETileConfig(128, 128, 128, 64, 64, 8)),
        (16384, MegaMoETileConfig(128, 128, 128, 64, 64, 8)),
    ],
)
def test_default_tile_config_boundaries(tokens, expected):
    assert default_tile_config(tokens) == expected


@pytest.mark.megamoe
@pytest.mark.megamoe_int8
@pytest.mark.parametrize(
    "tokens,error",
    [
        (False, TypeError),
        (1.0, TypeError),
        (0, ValueError),
        (-1, ValueError),
        (16385, ValueError),
    ],
)
def test_default_tile_config_rejects_unsupported_values(tokens, error):
    with pytest.raises(error):
        default_tile_config(tokens)


@pytest.mark.megamoe
@pytest.mark.megamoe_int8
def test_prepacked_weight_descriptor_is_frozen():
    marker = object()
    weights = MegaMoEWeights(marker, marker, marker, marker, marker, marker)
    with pytest.raises(FrozenInstanceError):
        weights.w2_t = object()


@pytest.mark.megamoe
@pytest.mark.megamoe_int8
@_requires_hygon_baseline
def test_native_ep_baseline_contract_is_device_independent():
    """The paired benchmark contract must remain inspectable without HCU."""

    contract = NativeEpContract(
        world_size=4,
        rank=2,
        tokens_per_rank=64,
        hidden_size=2048,
        intermediate_size=512,
        num_experts=256,
        top_k=8,
    )
    assert contract.experts_per_rank == 64
    assert contract.local_expert_begin == 128
    assert contract.local_expert_end == 192
    assert VLLM_REQUIRED_VERSION == "0.18.1"
    assert COMMUNICATION_BACKEND == "allgather_reducescatter"
    assert HcuNativeEpInt8Baseline.first_input_quantization_in_timed_region is False
    assert HcuNativeEpInt8Baseline.intermediate_quantization_in_timed_region is True

    source = inspect.getsource(PrequantizedHcuTritonExperts.apply)
    assert "ignore_invalid_experts=True" in source


@pytest.mark.megamoe
@pytest.mark.megamoe_int8
@_requires_hygon_baseline
def test_native_ep_baseline_contract_rejects_unsupported_world_size():
    with pytest.raises(ValueError, match="world_size"):
        NativeEpContract(
            world_size=3,
            rank=0,
            tokens_per_rank=8,
            hidden_size=2048,
            intermediate_size=512,
            num_experts=256,
            top_k=8,
        )


@pytest.mark.megamoe
@pytest.mark.megamoe_int8
def test_hygon_public_export_smoke():
    """Hygon dispatch must expose exactly the backend implementation."""

    if device.vendor_name != "hygon":
        pytest.skip("public MegaMoE dispatch is installed only on Hygon")

    import flaggems_vllm
    from flaggems_vllm.runtime.backend._hygon.ops import megamoe as backend

    assert callable(backend.megamoe_int8)
    assert backend.prepare_megamoe_int8 is prepare_megamoe_int8
    assert flaggems_vllm.megamoe_int8 is backend.megamoe_int8


@pytest.mark.megamoe
@pytest.mark.megamoe_fp8_hygon
def test_megamoe_fp8_hygon_public_export():
    """Hygon must export megamoe_fp8_hygon bound to megamoe_fp8."""
    import importlib

    import flaggems_vllm

    if flaggems_vllm.vendor_name != "hygon":
        assert not hasattr(flaggems_vllm, "megamoe_fp8_hygon")
        return

    mod = importlib.import_module(  # noqa: flaggems_vllm_dispatch
        "flaggems_vllm.runtime.backend._hygon.mega.megamoe.megamoe_fp8"
    )
    hygon_ops = importlib.import_module(  # noqa: flaggems_vllm_dispatch
        "flaggems_vllm.runtime.backend._hygon.ops"
    )
    assert callable(flaggems_vllm.megamoe_fp8_hygon)
    assert flaggems_vllm.megamoe_fp8_hygon is mod.megamoe_fp8
    assert hygon_ops.megamoe_fp8_hygon is mod.megamoe_fp8
    assert flaggems_vllm.megamoe_fp8 is mod.megamoe_fp8
    assert hygon_ops.__all__.count("megamoe_fp8_hygon") == 1
    assert len(set(hygon_ops.__all__)) == len(hygon_ops.__all__)


@pytest.mark.megamoe_int8
def test_hygon_megamoe_input_tile_width():
    tile = default_tile_config(480)
    assert tile._input_tile_width(2048) == 256
    assert tile._input_tile_width(1152) == 128
    with pytest.raises(ValueError, match="tile.block_q"):
        tile._input_tile_width(1120)


@pytest.mark.megamoe_int8
def test_hygon_megamoe_prepack_axes():
    h, i = _int8_baseline.MODEL_HIDDEN, _int8_baseline.MODEL_INTERMEDIATE
    gu = torch.randint(-127, 128, (2, 2 * i, h), dtype=torch.int8)
    down = torch.randint(-127, 128, (2, h, i), dtype=torch.int8)
    buffers = dict(
        l1_weight_int8=gu,
        l2_weight_int8=down,
        l1_weight_scale=torch.ones(2, 2 * i),
        l2_weight_scale=torch.ones(2, h),
    )
    packed = _int8_baseline.make_weights(buffers, "cpu")
    for w, original in zip(
        (packed.w1_gate_t, packed.w1_up_t, packed.w2_t), (gu[:, :i], gu[:, i:], down)
    ):
        assert w.is_contiguous()
        assert w.shape == (2, original.shape[-1] // 128, original.shape[1], 128)
        assert torch.equal(w.transpose(1, 2).reshape_as(original), original)


@pytest.mark.skipif(not _IS_ASCEND, reason="requires Ascend")
def test_megamoe_is_exported():
    require_ascend(1)
    import flaggems_vllm as fg
    from flaggems_vllm.runtime.backend._ascend.ops.megamoe import (
        megamoe,
        prepare_megamoe,
    )

    assert fg.megamoe is megamoe
    assert fg.prepare_megamoe is prepare_megamoe
    assert {"megamoe", "prepare_megamoe"}.isdisjoint(fg.ops.__all__)


@pytest.mark.skipif(not _IS_ASCEND, reason="requires Ascend")
@pytest.mark.parametrize("ep", [2, 4], ids=["ep2", "ep4"])
def test_megamoe_accuracy(tmp_path, ep):
    require_ascend(ep)
    run_ascend_workers(ep, __name__, tmp_path)
    expected = sorted(
        (name, f"torch.{dtype}", graph)
        for name, tokens, _, _, _, _, strided, _ in _ASCEND_CASES
        for dtype in ("float32", "bfloat16", "float16")
        if name == "strided" or dtype == "float32"
        for graph in ((False, True) if strided and tokens else (False,))
    )
    for rank in range(ep):
        report = json.loads((tmp_path / f"rank{rank}.json").read_text())
        assert sorted((r["case"], r["dtype"], r["graph"]) for r in report) == expected


# name, tokens, hidden, intermediate, local experts, topk, strided, ragged
_ASCEND_CASES = [
    ("aligned", 7, 256, 128, 2, 2, False, False),
    ("strided", 7, 257, 129, 2, 2, True, False),
    ("tiny", 1, 1, 1, 2, 1, True, False),
    ("empty", 0, 257, 129, 2, 2, True, False),
    ("ragged", 7, 257, 129, 2, 2, True, True),
    ("wide_topk", 1, 256, 128, 20, 33, True, False),
    ("large_tokens", 16385, 256, 128, 1, 1, False, False),
    ("balanced", 7, 256, 128, 2, 2, False, False),
    ("remote", 7, 256, 128, 2, 2, False, False),
    ("hotspot", 7, 256, 128, 2, 2, False, False),
    ("atomic", 128, 256, 128, 2, 2, False, False),
]


def _strided(value):
    import torch

    backing = torch.empty(
        (value.shape[1] * 2, value.shape[0] * 2), dtype=value.dtype, device=value.device
    )
    view = backing[::2, ::2].t()
    view.copy_(value)
    return view


def _check_ascend_layers(fg, group, rank, ep):
    """The worker owns SHMEM, each layer owns weights, one workspace runs both."""
    from contextlib import closing
    from unittest.mock import patch

    import shmem

    shape = (64 if ep == 2 else 7, 512, 512, 2 * ep, 2, ep)
    x, ids, probs, w1, w2 = make_ascend_inputs(shape, 0, rank)
    attr = shmem.InitAttr()
    attr.my_rank, attr.n_ranks = rank, ep
    attr.local_mem_size = 128 << 20
    attr.ip_port = shmem_rendezvous()
    attr.option_attr.data_op_engine_type = shmem.OpEngineType.MTE
    shmem.set_conf_store_tls(False, "")
    status = shmem.aclshmem_init(attr)
    assert status == 0
    try:
        opts = dict(group=group, capacity_tokens=4096, topk=shape[4], rendezvous=None)
        # One wrong PE must reject the borrowed heap on every rank.
        with patch.object(shmem, "my_pe", return_value=1 if rank == 0 else rank):
            with pytest.raises(ValueError, match="SHMEM rank"):
                fg.prepare_megamoe(w1, w2, **opts)
        with closing(fg.prepare_megamoe(w1, w2, **opts)) as ws:
            # Another arena on the same worker must not finalize our heap.
            with closing(fg.prepare_megamoe(w1, w2, **opts)) as other:
                assert other.returned.data_ptr() != ws.returned.data_ptr()
            small = x[:1], ids[:1], probs[:1]
            ws.compile(*small)
            assert ws.local_slots.numel() == ep * shape[4] * shape[1]
            assert ws.merged_packed.shape == (64, shape[1])
            assert ws.merged_headers.shape == (64, 8)

            def scratch_ptrs():
                return (
                    ws.merged_packed.data_ptr(),
                    ws.merged_headers.data_ptr(),
                    ws.local_slots.data_ptr(),
                )

            inputs = (*small, w1[::-1], w2[::-1])
            layer = ws.pack_weights(*inputs[3:])
            graph = torch.npu.NPUGraph()
            try:
                with torch.npu.graph(graph):
                    captured = fg.megamoe(*small, ws, weights=layer)
                # Grow past the atomic threshold and route every token to rank 0.
                ws.compile(x, ids, probs)
                assert ws.local_slots.numel() == ep * opts["capacity_tokens"] * shape[1]
                assert ws.merged_packed.shape[0] == ws._max_pool_rows > ws.pool_rows
                assert ws.merged_headers.shape == (ws._max_pool_rows, 8)
                grown = scratch_ptrs()
                ws.compile(x, ids, probs)
                assert scratch_ptrs() == grown
                ids.copy_(torch.arange(shape[4], device=ids.device, dtype=ids.dtype))
                reference = (x, ids, probs, w1, w2)
                check_ascend_output(
                    fg.megamoe(x, ids, probs, ws),
                    ascend_reference(reference, shape, rank),
                    reference,
                )
                x.mul_(0.5)
                ids.add_(shape[4])
                graph.replay()
                torch.npu.synchronize()
                check_ascend_output(
                    captured, ascend_reference(inputs, (1, *shape[1:]), rank), inputs
                )
            finally:
                graph.reset()
        assert shmem.aclshmemx_init_status() == shmem.InitStatus.INITIALIZED
    finally:
        shmem.aclshmem_finalize()


def _run_ascend_accuracy_worker(directory):
    import torch.distributed as dist
    import torch_npu  # noqa: F401

    rank = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(rank)
    dist.init_process_group("hccl")
    import flaggems_vllm as fg
    from tests.accuracy_utils import gems_log_logger, gems_log_prefix

    ep = dist.get_world_size()
    entry = fg.megamoe
    dispatch_log = f"{gems_log_prefix(entry)} MEGAMOE"
    records = []
    try:
        for name, tokens, h, i, e, k, layout, ragged in _ASCEND_CASES:
            t = 0 if ragged and rank == 0 else tokens
            shape = (t, h, i, e * ep, k, ep)
            x, ids, probabilities, w1, w2 = make_ascend_inputs(
                shape,
                0,
                rank,
                name if name in ("balanced", "remote", "hotspot") else "random",
            )
            if layout:
                x, ids = _strided(x), _strided(ids.long())
                w1, w2 = ([_strided(w) for w in values] for values in (w1, w2))
            if name == "aligned":
                with pytest.raises(ValueError, match="capacity_tokens"):
                    fg.prepare_megamoe(
                        w1, w2, group=dist.group.WORLD, capacity_tokens=0, topk=shape[4]
                    )
            ws = fg.prepare_megamoe(
                w1,
                w2,
                group=dist.group.WORLD,
                capacity_tokens=max(1, tokens),
                topk=shape[4],
                rendezvous=shmem_rendezvous(),
            )
            try:
                if name == "aligned":
                    with pytest.raises(RuntimeError, match="compile collectively"):
                        entry(x, ids, probabilities, ws)
                dtypes = (
                    (torch.float32, torch.bfloat16, torch.float16)
                    if name == "strided"
                    else (torch.float32,)
                )
                for dtype in dtypes:
                    probs = probabilities.to(dtype)
                    if layout:
                        probs = _strided(probs)
                    inputs = (x, ids, probs, w1, w2)
                    ws.compile(x, ids, probs)
                    with TestCase().assertLogs(gems_log_logger(entry), "DEBUG") as logs:
                        result = entry(x, ids, probs, ws)
                    assert dispatch_log in [
                        record.getMessage() for record in logs.records
                    ]
                    torch.npu.synchronize()
                    check = check_ascend_output(
                        result, ascend_reference(inputs, shape, rank), inputs
                    )
                    records.append(
                        dict(case=name, dtype=str(dtype), graph=False, **check)
                    )
                    if layout and tokens:
                        graph = torch.npu.NPUGraph()
                        with torch.npu.graph(graph):
                            result = entry(x, ids, probs, ws)
                        x.mul_(0.5)
                        ids.add_(1).remainder_(e * ep)
                        probs.mul_(0.75)
                        expected = ascend_reference(inputs, shape, rank)
                        graph.replay()
                        torch.npu.synchronize()
                        check = check_ascend_output(result, expected, inputs)
                        records.append(
                            dict(case=name, dtype=str(dtype), graph=True, **check)
                        )
                        del result, graph
                    assert not bool(ws.errors.any())
                with pytest.raises(NotImplementedError, match="rank-two strided"):
                    entry(x.flatten(), ids, probs, ws)
            finally:
                ws.close()
        _check_ascend_layers(fg, dist.group.WORLD, rank, ep)
        Path(directory).mkdir(parents=True, exist_ok=True)
        (Path(directory) / f"rank{rank}.json").write_text(json.dumps(records, indent=2))
    finally:
        dist.destroy_process_group()


# ===========================================================================
# Hygon BW1101 (gfx938) FP8 MegaMoE full-element accuracy & deep tests
# ===========================================================================


# Real-inference EP8 shape coverage on BW1101 (gfx938):
# 6 Decode Graph buckets (including C=1/C=4/C=8 active-row densities inside
# the T=8 capture bucket) + 38 Prefill Eager token counts = 44 shapes total.
_HYGON_FP8_INFERENCE_SHAPES = tuple(
    (case_id, tokens, active_rows, mode != "graph")
    for case_id, tokens, active_rows, mode in _fp8_baseline.INFERENCE_SHAPES
)


def _fp8_hygon_inputs(
    rows, seed, expert_pool=None, *, mask_edges=False, active_rows=None
):
    generator = torch.Generator().manual_seed(seed)
    hidden = torch.randn((rows, 5120), dtype=torch.bfloat16, generator=generator)
    num_experts = 384 if expert_pool is None else expert_pool.numel()
    ids = torch.rand((rows, num_experts), generator=generator).topk(6).indices
    if expert_pool is not None:
        ids = expert_pool[ids]
    weights = torch.randn((rows, 6), generator=generator).softmax(dim=1)
    if mask_edges:
        # Test each mask independently, including a token with no live routes.
        hidden[0].zero_()
        ids[1::4, 0] = -1
        weights[2::4, 1] = 0
        ids[3::4, :] = -1
    else:
        live_rows = rows if active_rows is None else active_rows
        assert 1 <= live_rows <= rows
        if live_rows < rows:
            # Pad inactive graph-bucket rows the same way Decode Graph does.
            hidden[live_rows:].zero_()
            ids[live_rows:] = -1
            weights[live_rows:].zero_()
        ordered = ids[:live_rows].sort(dim=1).values
        assert (ordered[:, 1:] != ordered[:, :-1]).all()
        assert (
            (ids[:live_rows] >= 0) & (ids[:live_rows] < 384) & (weights[:live_rows] > 0)
        ).all()
    return hidden.cuda(), ids.cuda(), weights.cuda()


def _fp8_hygon_random_weights(device, seed):
    generator = torch.Generator(device=device).manual_seed(seed)
    for n, k in ((4608, 5120), (5120, 2304)):
        w = torch.empty((48, n, k), dtype=torch.float8_e4m3fn, device=device)
        for expert in range(48):
            values = torch.randn(
                (n, k), device=device, generator=generator, dtype=torch.bfloat16
            )
            w[expert].copy_((values * 24).to(torch.float8_e4m3fn))
        yield w
        yield torch.rand((48, n), device=device, generator=generator) * 0.0004 + 0.0003


def _gather_cpu(tensor):
    local = tensor.cpu().contiguous()
    buffers = [torch.empty_like(local) for _ in range(8)]
    dist.all_gather(buffers, local)
    return torch.cat(buffers)


def _fp8_hygon_reference(inputs, weights, rank, *, output_scale=1.0):
    # Pure PyTorch FP32 mathematical reference (no Triton kernels, independent
    # of packing, IPC and scratch). Batch routes by expert; only active slots
    # travel back.
    hidden, experts, mixing = inputs
    device = hidden.device
    rows = len(hidden)
    w1, s1, w2, s2 = weights
    activations = _gather_cpu(hidden).to(device).float()
    ids = _gather_cpu(experts)
    valid = (ids >= 0) & (ids < 384) & (_gather_cpu(mixing) != 0)
    owned = valid & (ids // 48 == rank)
    source_rows = owned.nonzero(as_tuple=True)[0]
    local_ids = ids[owned] % 48
    fp8 = torch.float8_e4m3fn
    qscale = activations.abs().amax(1).clamp_min(1.0e-4) / 448.0
    qa = (activations / qscale[:, None]).clamp(-448.0, 448.0).to(fp8).float()
    # FP8 geometry depends on the bucket capacity, not the active route count.
    dense = rows * 8 * 6 >= 13 * 384
    group = 384 if dense else 128
    partials = torch.empty((len(local_ids), 5120), dtype=torch.bfloat16, device=device)
    for expert in local_ids.unique().tolist():
        positions = (local_ids == expert).nonzero(as_tuple=True)[0]
        gate_up, down = w1[expert].float(), w2[expert].float()
        for batch in positions.split(256):
            idx = source_rows[batch].to(device)
            projection = qa[idx] @ gate_up.T
            gate, up = (projection * qscale[idx, None] * s1[expert]).chunk(2, dim=1)
            gate = gate.clamp_max(10.0)
            up = up.clamp(-10.0, 10.0)
            z = (gate * up) * torch.reciprocal(1.0 + torch.exp(-gate))
            z = z.reshape(-1, group)
            peak = z.abs().amax(1, keepdim=True).clamp_min(1.0e-4)
            unscaled = z.bfloat16().float() if dense else z
            qz = (
                ((unscaled * 448.0) * torch.reciprocal(peak))
                .clamp(-448.0, 448.0)
                .to(fp8)
            )
            dequantized = (qz.float() * (peak / 448.0)).reshape(len(batch), -1)
            contribution = (dequantized @ down.T) * s2[expert]
            partials[batch.to(device)] = contribution.bfloat16()

    # Gloo sends source-major rows in slot order. Undo the owner-major
    # receive order explicitly before combining all six slots in FP32.
    send_sizes = owned.reshape(8, -1).sum(1).tolist()
    live = valid.reshape(8, -1)[rank].nonzero(as_tuple=True)[0]
    owners = experts.cpu().flatten()[live] // 48
    recv_sizes = torch.bincount(owners, minlength=8).tolist()
    received = torch.empty((len(live), 5120), dtype=torch.float32)
    dist.all_to_all_single(received, partials.cpu().float(), recv_sizes, send_sizes)
    slots = torch.zeros((rows * 6, 5120), dtype=torch.float32)
    slots[live[owners.argsort(stable=True)]] = received
    combined = torch.zeros((rows, 5120), dtype=torch.float32)
    mixing = mixing.cpu()
    for slot in range(6):
        combined += slots[slot::6] * mixing[:, slot : slot + 1]
    out_bf16 = combined.bfloat16()
    if output_scale != 1.0:
        out_bf16 = (out_bf16.float() * float(output_scale)).bfloat16()
    return out_bf16.float()


# Bounds against pure PyTorch FP32 reference (same qA2 group geometry).
# Allow two BF16 relative spacings plus an absolute floor near cancellation.
# Enforce both whole-tensor relative L2 / cosine (matching the Hopper MegaMoE
# accuracy test above) and per-row L2 / element-wise atol+rtol / max_abs caps.
_ROW_L2_LIMIT = 1.0 / 64
_COSINE_MIN = 0.999
_RTOL = 1.0 / 64
_ATOL = 3.0 / 256
_MAX_ABS = 1.0 / 64

# Native DeepGEMM bounds live in baseline.megamoe_fp8 as a single source of truth.
_NATIVE_ROW_L2_LIMIT = 0.05


def _fp8_native_bounds():
    return (
        _fp8_baseline.FP8_NATIVE_ATOL,
        _fp8_baseline.FP8_NATIVE_RTOL,
        _fp8_baseline.FP8_NATIVE_REL_L2_LIMIT,
    )


def _fp8_hygon_measure_error(
    actual,
    expected,
    output_scale,
    *,
    atol=_ATOL,
    rtol=_RTOL,
    max_abs=_MAX_ABS,
):
    assert actual.shape == expected.shape and actual.ndim == 2
    assert actual.shape[1] == 5120
    magnitude = abs(output_scale)
    # Reuse CPU FP64 whole-tensor norm/cosine/finite/atol+rtol check.
    base_report = _correctness(
        actual.detach(),
        expected,
        atol=atol * magnitude,
        rtol=rtol,
    )
    actual_d = actual.detach().cpu().double()
    expected_d = expected.cpu().double()
    finite = torch.isfinite(actual_d) & torch.isfinite(expected_d)
    error = (actual_d - expected_d).abs().masked_fill(~finite, float("inf"))
    bound = atol * magnitude + rtol * expected_d.abs()
    norm = expected_d.norm(dim=1)
    zero = norm == 0
    bad = ~finite | (error > bound) | (zero[:, None] & (error != 0))
    row_l2 = error.norm(dim=1) / norm.masked_fill(zero, 1.0)
    row_l2[zero] = 0
    all_finite = base_report["finite"]
    if not all_finite:
        index = int((~finite).int().argmax())
    elif error.max() > max_abs * magnitude:
        index = int(error.argmax())
    elif bad.any():
        excess = error - bound
        index = int(excess.masked_fill(~bad, -torch.inf).argmax())
    else:
        worst = int(row_l2.argmax())
        index = worst * actual_d.shape[1] + int(error[worst].argmax())
    row, col = divmod(index, actual_d.shape[1])
    return {
        "checked_elements": base_report["total_elements"],
        "finite": all_finite,
        "relative_l2": base_report["relative_l2"] if all_finite else None,
        "worst_row_relative_l2": float(row_l2.max()) if all_finite else None,
        "cosine": base_report["cosine_similarity"] if all_finite else None,
        "max_absolute_error": (
            base_report["max_absolute_error"] if all_finite else None
        ),
        "out_of_tolerance": int(bad.sum()),
        "row": row,
        "channel": col,
        "actual": float(actual_d[row, col]) if finite[row, col] else None,
        "expected": float(expected_d[row, col]) if finite[row, col] else None,
    }


def _fp8_hygon_assert_error(
    metrics,
    tokens,
    output_scale,
    *,
    rel_l2_limit=_ROW_L2_LIMIT,
    row_l2_limit=_ROW_L2_LIMIT,
    cosine_min=_COSINE_MIN,
    max_abs_limit=_MAX_ABS,
):
    assert metrics["checked_elements"] == tokens * 5120, metrics
    assert metrics["finite"], metrics
    assert metrics["relative_l2"] <= rel_l2_limit, metrics
    assert metrics["worst_row_relative_l2"] <= row_l2_limit, metrics
    assert metrics["cosine"] >= cosine_min, metrics
    assert metrics["max_absolute_error"] <= max_abs_limit * abs(output_scale), metrics
    assert metrics["out_of_tolerance"] == 0, metrics


def _fp8_hygon_assert_native_error(metrics, tokens, output_scale):
    native_atol, _, native_rel_l2 = _fp8_native_bounds()
    _fp8_hygon_assert_error(
        metrics,
        tokens,
        output_scale,
        rel_l2_limit=native_rel_l2,
        row_l2_limit=_NATIVE_ROW_L2_LIMIT,
        cosine_min=_COSINE_MIN,
        max_abs_limit=native_atol,
    )


def _route_coverage(inputs, active_rows=None):
    _, ids, weights = inputs
    ids = ids.cpu()
    valid = (ids >= 0) & (ids < 384) & (weights.cpu() != 0)
    counts = valid.sum(dim=1)
    live_rows = ids.shape[0] if active_rows is None else active_rows
    return {
        "experts_hit": ids[valid].unique().numel(),
        "min_routes": int(counts.min()),
        "max_routes": int(counts.max()),
        "active_rows": int(live_rows),
        "active_min_routes": int(counts[:live_rows].min()),
        "padded_max_routes": (
            int(counts[live_rows:].max()) if live_rows < ids.shape[0] else 0
        ),
    }


def _accuracy(
    call,
    inputs,
    workspace,
    *,
    expected_outputs,
    changed_inputs,
    eager_only,
    output_scale,
    baseline="torch_fp32",
    on_before_launch=None,
    extra_replays=0,
    active_rows=None,
):
    checks = []
    measure_kwargs = (
        dict(
            atol=_fp8_native_bounds()[0],
            rtol=_fp8_native_bounds()[1],
            max_abs=_fp8_native_bounds()[0],
        )
        if baseline == "deepgemm_native"
        else {}
    )

    def check(output, idx, stage):
        metrics = _fp8_hygon_measure_error(
            output, expected_outputs[idx], output_scale, **measure_kwargs
        )
        checks.append(dict(stage=stage, **metrics))

    routes = [
        _route_coverage(batch, active_rows=active_rows)
        for batch in (inputs, changed_inputs)
    ]
    if on_before_launch is not None:
        on_before_launch()
    eager = call().clone()
    check(eager, 0, "eager")
    graph = None
    graph_equal = None
    torch.cuda.synchronize()
    dist.barrier()
    if not eager_only:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            result = call()
        if on_before_launch is not None:
            on_before_launch()
        graph.replay()
        graph_equal = torch.equal(result, eager)
        check(result, 0, "graph")

    for target, value in zip(inputs, changed_inputs):
        target.copy_(value)
    torch.cuda.synchronize()
    dist.barrier()
    for _ in range(1 + extra_replays):
        if on_before_launch is not None:
            on_before_launch()
        if graph is None:
            check(call(), 1, "changed_eager")
        else:
            graph.replay()
            check(result, 1, "changed_graph")
    if graph is not None:
        graph.reset()
    return {
        "baseline": baseline,
        "checks": checks,
        "routes": routes,
        "graph_matches_eager": graph_equal,
        "sync_status": int(workspace.sync_status.item()),
    }


_HYGON_FP8_EP8_SUITES = {
    "boundaries": {
        "tokens": (1, 8, 32, 33, 42, 43, 96, 97, 103, 104, 200, 201, 304, 1024),
        "route_edges": False,
        "shared_pool": False,
        "contention": False,
        "output_scale": 1.0,
        "check_output_scale_bitwise": False,
    },
    "route_edges": {
        "tokens": (8, 97, 104, 256),
        "route_edges": True,
        "shared_pool": False,
        "contention": False,
        "output_scale": 1.0,
        "check_output_scale_bitwise": False,
    },
    "shared_pool_graph": {
        "tokens": (8, 16, 24, 32, 256, 1024),
        "route_edges": False,
        "shared_pool": True,
        "contention": False,
        "output_scale": 1.0,
        "check_output_scale_bitwise": False,
    },
    "contention": {
        "tokens": (8, 16, 24, 32, 256, 1024),
        "route_edges": False,
        "shared_pool": False,
        "contention": True,
        "output_scale": 1.0,
        "check_output_scale_bitwise": False,
    },
    "output_scale": {
        "tokens": (8, 32, 256, 1024),
        "route_edges": False,
        "shared_pool": False,
        "contention": False,
        "output_scale": 1.5,
        "check_output_scale_bitwise": True,
    },
}


def _run_hygon_fp8_worker(args):
    if args.mode in (
        "adversarial",
        "multilayer_graph_and_guards",
        "determinism_pathological_lifecycle",
        "dynamic_shared",
        "independent_graphs",
        "cpp_eager_capture_replay_resume",
        "real_triton_hooks_and_exit_poison",
    ):
        _run_hygon_fp8_deep_worker(args)
        return

    rank = int(os.environ["LOCAL_RANK"])
    if rank == 0 and os.environ.get("MEGAMOE_EP8_STACKS") == "1":
        faulthandler.dump_traceback_later(40, repeat=True)
    torch.cuda.set_device(rank)
    torch.backends.cuda.matmul.allow_tf32 = False
    dist.init_process_group("gloo", timeout=timedelta(seconds=120))
    try:
        import flaggems_vllm
        from flaggems_vllm.runtime.backend._hygon.mega import (
            megamoe as _hygon_fp8_backend,
        )

        device = torch.device("cuda", rank)
        weights = tuple(_fp8_hygon_random_weights(device, 387223 + rank))
        if args.mode == "inference_44":
            # Cover all 44 real-inference shapes (6 Decode Graph + 38 Prefill
            # Eager). Prefer installed Hygon native deepgemm.mega.mega_moe as
            # ground-truth baseline, falling back to pure PyTorch FP32 when
            # the vendor library is unavailable.
            native_baseline = _fp8_baseline.HygonFP8NativeMegaMoEBaseline.try_create(
                weights,
                max_tokens=1024,
                group=dist.group.WORLD,
                cuda_graph_max_tokens_per_rank=1024,
            )
            baseline_name = (
                "deepgemm_native" if native_baseline is not None else "torch_fp32"
            )
            try:
                local_pool = _hygon_fp8_backend.HygonFP8MegaMoELocalScratchPool(
                    1024, device=device
                )
                pool = torch.randperm(
                    384, generator=torch.Generator().manual_seed(4201)
                )[:12]
                w1_in = weights[0].clone()
                w2_in = weights[2].clone()
                w1_ptr, w2_ptr = w1_in.data_ptr(), w2_in.data_ptr()
                with _hygon_fp8_backend.HygonFP8MegaMoEWorkspace(
                    8, local_scratch_pool=local_pool
                ) as pack_ws:
                    shared_packed = pack_ws.prepare_weights_in_place(
                        w1_in, weights[1], w2_in, weights[3]
                    )
                assert shared_packed._storage[0].data_ptr() == w1_ptr
                assert shared_packed._storage[2].data_ptr() == w2_ptr
                assert shared_packed._storage[2].ndim == 11
                assert not hasattr(shared_packed, "_compact_storage")

                for case_idx, (case_id, tokens, active_rows, eager_only) in enumerate(
                    _HYGON_FP8_INFERENCE_SHAPES
                ):
                    if rank == 0:
                        print(
                            f"Running real-inference FP8 MegaMoE EP8 "
                            f"[{case_idx + 1}/{len(_HYGON_FP8_INFERENCE_SHAPES)}] "
                            f"{case_id} (T={tokens}, active={active_rows}, "
                            f"graph={not eager_only}, baseline={baseline_name})",
                            flush=True,
                        )
                    original = _fp8_hygon_inputs(
                        tokens,
                        10037 + case_idx * 97 + rank,
                        active_rows=active_rows,
                    )
                    if case_idx % 2 == 1:
                        original = (
                            original[0],
                            original[1].to(torch.int32),
                            original[2],
                        )
                    alternate = _fp8_hygon_inputs(
                        tokens,
                        6129 + case_idx * 97 + rank,
                        pool,
                        active_rows=active_rows,
                    )
                    alternate = (
                        alternate[0],
                        alternate[1].to(original[1].dtype),
                        alternate[2],
                    )
                    if native_baseline is not None:
                        references = tuple(
                            native_baseline.run(batch, output_scale=1.0)
                            for batch in (original, alternate)
                        )
                    else:
                        references = tuple(
                            _fp8_hygon_reference(batch, weights, rank, output_scale=1.0)
                            for batch in (original, alternate)
                        )
                    with _hygon_fp8_backend.HygonFP8MegaMoEWorkspace(
                        tokens, local_scratch_pool=local_pool
                    ) as workspace:
                        assert workspace._persistent_sync.ncta == 256
                        workspace.warmup(*original, shared_packed, output_scale=1.0)

                        def candidate():
                            return flaggems_vllm.megamoe_fp8(
                                *original,
                                shared_packed,
                                workspace,
                                output_scale=1.0,
                            )

                        record = _accuracy(
                            candidate,
                            original,
                            workspace,
                            eager_only=eager_only,
                            expected_outputs=references,
                            baseline=baseline_name,
                            changed_inputs=alternate,
                            output_scale=1.0,
                            active_rows=active_rows,
                        )
                        torch.cuda.synchronize()
                        dist.barrier()
                    record.update(
                        case_id=case_id,
                        tokens=tokens,
                        active_rows=active_rows,
                        eager_only=eager_only,
                        rank=rank,
                    )
                    path = args.output / f"{case_id}-rank{rank}.json"
                    path.write_text(json.dumps(record, indent=2) + "\n")
            finally:
                if native_baseline is not None:
                    native_baseline.close()
            return

        suite = _HYGON_FP8_EP8_SUITES[args.mode]
        suite_tokens = suite["tokens"]
        route_edges = suite["route_edges"]
        shared_pool = suite["shared_pool"]
        contention = suite["contention"]
        output_scale = suite["output_scale"]
        check_output_scale_bitwise = suite["check_output_scale_bitwise"]

        frozen = {}
        native_baseline = (
            None
            if route_edges
            else _fp8_baseline.HygonFP8NativeMegaMoEBaseline.try_create(
                weights,
                max_tokens=max(suite_tokens),
                group=dist.group.WORLD,
                cuda_graph_max_tokens_per_rank=max(suite_tokens),
            )
        )
        baseline_name = (
            "deepgemm_native" if native_baseline is not None else "torch_fp32"
        )
        # Compute baseline references before allocating candidate IPC
        # workspaces; retain both inputs for exact reuse.
        pool = torch.randperm(384, generator=torch.Generator().manual_seed(4201))[:12]
        if route_edges:
            # One owner receives all six contributions; seven ranks own none.
            pool = torch.arange(6)
        try:
            for tokens in suite_tokens:
                original = _fp8_hygon_inputs(
                    tokens, 10037 + rank, mask_edges=route_edges
                )
                if tokens in (33, 304):
                    original = (original[0], original[1].to(torch.int32), original[2])
                alternate = _fp8_hygon_inputs(tokens, 6129 + rank, pool)
                alternate = (
                    alternate[0],
                    alternate[1].to(original[1].dtype),
                    alternate[2],
                )
                if native_baseline is not None:
                    references = tuple(
                        native_baseline.run(batch, output_scale=output_scale)
                        for batch in (original, alternate)
                    )
                else:
                    references = tuple(
                        _fp8_hygon_reference(
                            batch, weights, rank, output_scale=output_scale
                        )
                        for batch in (original, alternate)
                    )
                frozen[tokens] = (original, alternate, references)
        finally:
            if native_baseline is not None:
                native_baseline.close()
                native_baseline = None

        with ExitStack() as workspaces:
            cases = []
            local_pool = (
                _hygon_fp8_backend.HygonFP8MegaMoELocalScratchPool(
                    max(suite_tokens), device=device
                )
                if shared_pool
                else None
            )
            shared_packed = None
            for tokens in suite_tokens:
                if rank == 0:
                    print(f"Loading public FP8 MegaMoE on EP8, T={tokens}", flush=True)
                inputs = frozen[tokens][0]
                workspace = workspaces.enter_context(
                    _hygon_fp8_backend.HygonFP8MegaMoEWorkspace(
                        tokens, local_scratch_pool=local_pool
                    )
                )
                assert workspace._persistent_sync.ncta == 256
                if tokens in (42, 43):
                    # At top-6, these buckets straddle the 256 route-slot limit.
                    assert workspace._mask_words == (8 if tokens == 42 else 0)
                if tokens <= 103:
                    # Sparse path fuses W1 + qA2 in registers (no activation scratch).
                    assert workspace._activation.numel() == 16
                    assert workspace._w1_piece_peaks.numel() == 16
                if tokens <= 96:
                    # Compact M=16 W2 computes ratios on-the-fly from a2_scale.
                    assert workspace._activation_peaks.numel() == 16

                if shared_packed is None:
                    if shared_pool:
                        w1_in = weights[0].clone()
                        w2_in = weights[2].clone()
                        w1_ptr, w2_ptr = w1_in.data_ptr(), w2_in.data_ptr()
                        shared_packed = workspace.prepare_weights_in_place(
                            w1_in, weights[1], w2_in, weights[3]
                        )
                        assert shared_packed._storage[0].data_ptr() == w1_ptr
                        assert shared_packed._storage[2].data_ptr() == w2_ptr
                    else:
                        shared_packed = workspace.prepare_weights(*weights)
                    # Single universal 11-D MM16 W2 layout (no dual W2 copy).
                    assert shared_packed._storage[2].ndim == 11
                    assert not hasattr(shared_packed, "_compact_storage")
                packed = shared_packed

                workspace.warmup(*inputs, packed, output_scale=output_scale)
                if check_output_scale_bitwise:
                    workspace.warmup(*inputs, packed, output_scale=1.0)
                cases.append((tokens, inputs, workspace, packed))

            interference_stream = None
            interference_out = None
            if contention:
                interference_stream = torch.cuda.Stream(device=device)
                gen = torch.Generator(device=device).manual_seed(9001 + rank)
                int_a = torch.randn(
                    (512, 5120), dtype=torch.bfloat16, device=device, generator=gen
                )
                int_b = torch.randn(
                    (5120, 2304), dtype=torch.bfloat16, device=device, generator=gen
                )
                interference_out = torch.empty(
                    (512, 2304), dtype=torch.bfloat16, device=device
                )
                copy_src = torch.ones(
                    (4 * 1024 * 1024,), dtype=torch.uint8, device=device
                )
                copy_dst = torch.empty_like(copy_src)
                # Warm up the interference GEMM outside the measured launches.
                with torch.cuda.stream(interference_stream):
                    torch.matmul(int_a, int_b, out=interference_out)
                    copy_dst.copy_(copy_src)
                interference_stream.synchronize()

                def submit_interference():
                    with torch.cuda.stream(interference_stream):
                        for _ in range(4):
                            torch.matmul(int_a, int_b, out=interference_out)
                            copy_dst.copy_(copy_src)

            else:
                submit_interference = None

            for tokens, inputs, workspace, packed in cases:
                if rank == 0:
                    print(f"Running public FP8 MegaMoE on EP8, T={tokens}", flush=True)

                def candidate():
                    return flaggems_vllm.megamoe_fp8(
                        *inputs,
                        packed,
                        workspace,
                        output_scale=output_scale,
                    )

                bitwise_equal = None
                bitwise_max_abs = None
                if check_output_scale_bitwise:
                    unscaled = flaggems_vllm.megamoe_fp8(
                        *inputs, packed, workspace, output_scale=1.0
                    ).clone()
                    torch.cuda.synchronize()
                    dist.barrier()
                    scaled = flaggems_vllm.megamoe_fp8(
                        *inputs,
                        packed,
                        workspace,
                        output_scale=output_scale,
                    ).clone()
                    torch.cuda.synchronize()
                    dist.barrier()
                    expected_scaled = unscaled.mul(output_scale)
                    bitwise_equal = bool(torch.equal(scaled, expected_scaled))
                    bitwise_max_abs = float(
                        (scaled.float() - expected_scaled.float()).abs().max()
                    )
                record = _accuracy(
                    candidate,
                    inputs,
                    workspace,
                    eager_only=tokens > 32,
                    expected_outputs=frozen[tokens][2],
                    baseline=baseline_name,
                    changed_inputs=frozen[tokens][1],
                    on_before_launch=submit_interference,
                    extra_replays=5 if contention else 0,
                    output_scale=output_scale,
                )
                if check_output_scale_bitwise:
                    record["output_scale"] = output_scale
                    record["bitwise_equal_to_mul"] = bitwise_equal
                    record["bitwise_max_abs_diff"] = bitwise_max_abs
                if interference_stream is not None:
                    interference_stream.synchronize()
                    record["interference_finite"] = bool(
                        torch.isfinite(interference_out).all()
                    )
                    record["gpu_max_hw_queues"] = os.environ.get("GPU_MAX_HW_QUEUES")
                record.update(tokens=tokens, rank=rank)
                path = args.output / f"t{tokens}-rank{rank}.json"
                path.write_text(json.dumps(record, indent=2) + "\n")
    finally:
        dist.destroy_process_group()


def _launch_hygon_fp8_ep8(output, mode, *, timeout=900):
    if not _is_hygon_gfx938():
        pytest.skip("requires one gfx938 device")
    if torch.cuda.device_count() < 8:
        pytest.skip("requires eight gfx938 devices")
    worker_args = [
        str(Path(__file__).resolve()),
        "--ep8-worker",
        "--mode",
        mode,
        "--output",
        str(output),
    ]
    _run_torchrun(worker_args, num_ranks=8, timeout=timeout)


def _check_inference_44_results(output, *, scale=1.0):
    assert len(_HYGON_FP8_INFERENCE_SHAPES) == 44
    for case_id, tokens, active_rows, eager_only in _HYGON_FP8_INFERENCE_SHAPES:
        for rank in range(8):
            result = json.loads((output / f"{case_id}-rank{rank}.json").read_text())
            assert result["case_id"] == case_id
            assert result["rank"] == rank and result["tokens"] == tokens
            assert result["active_rows"] == active_rows
            assert result["eager_only"] == eager_only
            assert result["sync_status"] == 0, result
            if not eager_only:
                assert result["graph_matches_eager"], result
            original, changed = result["routes"]
            assert original["active_rows"] == active_rows, result
            assert original["active_min_routes"] == 6, result
            assert original["padded_max_routes"] == 0, result
            assert changed["active_rows"] == active_rows, result
            assert changed["active_min_routes"] == 6, result
            assert changed["padded_max_routes"] == 0, result
            assert changed["experts_hit"] <= 12, result
            if active_rows == tokens:
                assert original["min_routes"] == 6, result
                assert changed["min_routes"] == 6, result
            steps = (
                ["eager", "changed_eager"]
                if eager_only
                else ["eager", "graph", "changed_graph"]
            )
            assert [c["stage"] for c in result["checks"]] == steps
            assert_fn = (
                _fp8_hygon_assert_native_error
                if result["baseline"] == "deepgemm_native"
                else _fp8_hygon_assert_error
            )
            for n, check in enumerate(result["checks"]):
                assert_fn(
                    dict(
                        check,
                        baseline=result["baseline"],
                        case_id=case_id,
                        rank=rank,
                        tokens=tokens,
                        step=n,
                    ),
                    tokens,
                    scale,
                )


def _check_results(output, tokens, *, scale=1.0, edges=False, contention=False):
    for token in tokens:
        for rank in range(8):
            result = json.loads((output / f"t{token}-rank{rank}.json").read_text())
            assert result["rank"] == rank and result["tokens"] == token
            assert result["sync_status"] == 0, result
            if contention:
                assert result["gpu_max_hw_queues"] is None, result
                assert result["interference_finite"], result
            if scale != 1.0:
                assert result["bitwise_equal_to_mul"], result
                assert result["bitwise_max_abs_diff"] == 0.0, result
            if token <= 32:
                assert result["graph_matches_eager"], result
            original, changed = result["routes"]
            if edges:
                assert original["min_routes"] == 0, result
                assert changed["experts_hit"] == 6, result
            else:
                assert original["min_routes"] == 6, result
                assert changed["experts_hit"] <= 12, result
            assert changed["min_routes"] == 6, result
            steps = ["eager", "graph"] if token <= 32 else ["eager"]
            kind = "changed_graph" if token <= 32 else "changed_eager"
            steps.extend([kind] * (6 if contention else 1))
            assert [c["stage"] for c in result["checks"]] == steps
            assert_fn = (
                _fp8_hygon_assert_native_error
                if result.get("baseline") == "deepgemm_native"
                else _fp8_hygon_assert_error
            )
            for n, check in enumerate(result["checks"]):
                assert_fn(
                    dict(
                        check,
                        baseline=result.get("baseline", "torch_fp32"),
                        rank=rank,
                        tokens=token,
                        step=n,
                    ),
                    token,
                    scale,
                )


@pytest.mark.skipif(not _is_hygon_gfx938(), reason="requires one gfx938 device")
@pytest.mark.megamoe
@pytest.mark.megamoe_fp8_hygon
def test_megamoe_fp8_hygon_ep8(tmp_path):
    # Compact slots, M16/M32, quantization group and M32/M64 transitions.
    _launch_hygon_fp8_ep8(tmp_path, "boundaries")
    _check_results(tmp_path, _HYGON_FP8_EP8_SUITES["boundaries"]["tokens"])


@pytest.mark.skipif(not _is_hygon_gfx938(), reason="requires one gfx938 device")
@pytest.mark.megamoe
@pytest.mark.megamoe_fp8_hygon
def test_megamoe_fp8_hygon_ep8_inference_shapes(tmp_path):
    # Full 44 real-inference shape coverage (6 Decode Graph + 38 Prefill Eager):
    # compares against installed Hygon native deepgemm.mega.mega_moe when
    # available, falling back to pure PyTorch FP32 reference otherwise.
    _launch_hygon_fp8_ep8(tmp_path, "inference_44", timeout=1200)
    _check_inference_44_results(tmp_path)


@pytest.mark.skipif(not _is_hygon_gfx938(), reason="requires one gfx938 device")
@pytest.mark.megamoe
@pytest.mark.megamoe_fp8_hygon
def test_megamoe_fp8_hygon_ep8_route_edges(tmp_path):
    _launch_hygon_fp8_ep8(tmp_path, "route_edges")
    _check_results(tmp_path, _HYGON_FP8_EP8_SUITES["route_edges"]["tokens"], edges=True)


@pytest.mark.skipif(not _is_hygon_gfx938(), reason="requires one gfx938 device")
@pytest.mark.megamoe
@pytest.mark.megamoe_fp8_hygon
def test_megamoe_fp8_hygon_ep8_shared_pool_graph(tmp_path):
    _launch_hygon_fp8_ep8(tmp_path, "shared_pool_graph")
    _check_results(tmp_path, _HYGON_FP8_EP8_SUITES["shared_pool_graph"]["tokens"])


@pytest.mark.skipif(not _is_hygon_gfx938(), reason="requires one gfx938 device")
@pytest.mark.megamoe
@pytest.mark.megamoe_fp8_hygon
def test_megamoe_fp8_hygon_ep8_multistream_contention(tmp_path):
    _launch_hygon_fp8_ep8(tmp_path, "contention")
    _check_results(
        tmp_path, _HYGON_FP8_EP8_SUITES["contention"]["tokens"], contention=True
    )


@pytest.mark.skipif(not _is_hygon_gfx938(), reason="requires one gfx938 device")
@pytest.mark.megamoe
@pytest.mark.megamoe_fp8_hygon
def test_megamoe_fp8_hygon_ep8_output_scale_contract(tmp_path):
    _launch_hygon_fp8_ep8(tmp_path, "output_scale")
    _check_results(tmp_path, _HYGON_FP8_EP8_SUITES["output_scale"]["tokens"], scale=1.5)


@pytest.mark.megamoe
@pytest.mark.megamoe_fp8_hygon
def test_megamoe_fp8_hygon_error_detection():
    # Row 1 was never covered by the old three-row check at T=8.
    ref = torch.ones((8, 5120))
    ref[1, 7] = 0
    ref[2].zero_()
    _fp8_hygon_assert_error(_fp8_hygon_measure_error(ref, ref, 1.0), 8, 1.0)
    for row, col, value in (
        (1, 7, 0.013),  # Near zero: inside the global max, outside element tolerance.
        (1, 8, 1.02),  # Inside relative tolerance + floor, outside the absolute cap.
        (2, 9, 1.0e-6),  # A fully masked row must stay exactly zero.
        (1, 7, float("nan")),
        (1, 7, float("inf")),
    ):
        actual = ref.clone()
        actual[row, col] = value
        check = _fp8_hygon_measure_error(actual, ref, 1.0)
        assert (check["row"], check["channel"]) == (row, col)
        with pytest.raises(AssertionError):
            _fp8_hygon_assert_error(check, 8, 1.0)
    actual = ref.clone()
    actual[1].fill_(0.25)
    ref[1].fill_(0.245)
    check = _fp8_hygon_measure_error(actual, ref, 1.0)
    assert check["out_of_tolerance"] == 0
    with pytest.raises(AssertionError):
        _fp8_hygon_assert_error(check, 8, 1.0)
    zeros = torch.zeros((8, 5120))
    zero_check = _fp8_hygon_measure_error(zeros, zeros, 0.0)
    assert zero_check["relative_l2"] == 0.0 and zero_check["cosine"] == 1.0
    _fp8_hygon_assert_error(zero_check, 8, 0.0)
    bad_zero = zeros.clone()
    bad_zero[0, 0] = 1.0e-6
    with pytest.raises(AssertionError):
        _fp8_hygon_assert_error(_fp8_hygon_measure_error(bad_zero, zeros, 0.0), 8, 0.0)
    bad_cosine = dict(zero_check, cosine=_COSINE_MIN - 1.0e-4)
    with pytest.raises(AssertionError):
        _fp8_hygon_assert_error(bad_cosine, 8, 1.0)
    # Also verify _correctness with FP8 native tolerances.
    _FP8_NATIVE_ATOL = _fp8_baseline.FP8_NATIVE_ATOL
    _FP8_NATIVE_RTOL = _fp8_baseline.FP8_NATIVE_RTOL
    _FP8_NATIVE_REL_L2_LIMIT = _fp8_baseline.FP8_NATIVE_REL_L2_LIMIT

    fp8_ref = torch.ones((8, 5120), dtype=torch.bfloat16)
    fp8_bad = fp8_ref.clone()
    fp8_bad[3, 19] = 1.25
    fp8_rep = _correctness(
        fp8_bad,
        fp8_ref,
        atol=_FP8_NATIVE_ATOL,
        rtol=_FP8_NATIVE_RTOL,
        rel_l2_limit=_FP8_NATIVE_REL_L2_LIMIT,
    )
    assert fp8_rep["relative_l2"] <= _FP8_NATIVE_REL_L2_LIMIT
    assert not fp8_rep["passed"]
    assert fp8_rep["mismatched_elements"] == fp8_rep["mismatched_tokens"] == 1
    assert fp8_rep["worst_mismatch"]["token"] == 3
    assert fp8_rep["worst_mismatch"]["channel"] == 19


@pytest.mark.megamoe_fp8_hygon
@pytest.mark.skipif(not _is_hygon_gfx938(), reason="requires one gfx938 device")
def test_megamoe_fp8_hygon_workspace_limits():
    from flaggems_vllm.runtime.backend._hygon.mega.megamoe import (
        HygonFP8MegaMoELocalScratchPool,
        HygonFP8MegaMoEWorkspace,
    )

    with pytest.raises(ValueError, match="rows per rank"):
        HygonFP8MegaMoEWorkspace(0)
    with pytest.raises(ValueError, match="rows per rank"):
        HygonFP8MegaMoEWorkspace(1025)
    with pytest.raises(ValueError, match="rows per rank"):
        HygonFP8MegaMoELocalScratchPool(0, device="cuda")
    with pytest.raises(ValueError, match="rows per rank"):
        HygonFP8MegaMoELocalScratchPool(1025, device="cuda")


def _fp8_hygon_prep_outputs(hidden, ids, weights):
    return (
        torch.empty_like(hidden, dtype=torch.float8_e4m3fn),
        torch.empty(hidden.shape[0], dtype=torch.float32, device=hidden.device),
        torch.empty_like(ids, dtype=torch.int64),
        torch.empty_like(ids, dtype=torch.int32),
        torch.empty_like(weights),
    )


def _fp8_hygon_prep_check(inputs, outputs, placement):
    hidden, ids, weights = inputs
    quantized, scales, remapped_ids, active_ids, route_weights = outputs
    x = hidden.float()
    expected_scales = x.abs().amax(dim=1).clamp_min(1.0e-4) / 448.0
    torch.testing.assert_close(scales, expected_scales, rtol=2e-7, atol=0)
    normalized = (x / expected_scales[:, None]).clamp(-448.0, 448.0)

    # The hardware reciprocal can select either FP8 neighbor at a midpoint.
    # Check distance to the independently rounded value in FP8 ULPs.
    reference = normalized.to(torch.float8_e4m3fn).float()
    actual = quantized.float()
    _, exponent = torch.frexp(reference.abs())
    ulp = torch.exp2((exponent - 4).float()).clamp_min(2.0**-9)
    assert torch.isfinite(actual).all()
    assert ((actual - reference).abs() <= ulp).all()
    # Away from a midpoint the selected FP8 value must agree.
    distance = (normalized - reference).abs()
    stable = distance < 0.20 * ulp
    assert torch.equal(actual[stable], reference[stable])
    assert torch.count_nonzero(actual[0]) == 0

    expected_ids = ids
    if placement is not None:
        expected_ids = torch.where(ids >= 0, placement[ids.clamp_min(0)], ids)
    torch.testing.assert_close(remapped_ids, expected_ids.long(), rtol=0, atol=0)
    torch.testing.assert_close(
        active_ids, torch.where(weights != 0, expected_ids, -1).int(), rtol=0, atol=0
    )
    torch.testing.assert_close(route_weights, weights, rtol=0, atol=0)


@pytest.mark.megamoe_fp8_hygon
@pytest.mark.skipif(not _is_hygon_gfx938(), reason="requires one gfx938 device")
@pytest.mark.parametrize(
    ("rows", "remap"),
    [(1, False), (17, True), (1024, True)],
    ids=["zero", "tail", "long"],
)
@pytest.mark.parametrize("route_dtype", (torch.int32, torch.int64), ids=["i32", "i64"])
def test_megamoe_fp8_hygon_prepare_hidden(rows, remap, route_dtype):
    hidden, ids, weights = _fp8_hygon_inputs(rows, seed=21, mask_edges=True)
    inputs = hidden, ids.to(route_dtype), weights
    outputs = _fp8_hygon_prep_outputs(*inputs)
    placement = torch.arange(383, -1, -1, device="cuda") if remap else None
    from flaggems_vllm.runtime.backend._hygon.mega.megamoe import prepare_hidden

    prepare_hidden(*inputs, *outputs, placement=placement)
    _fp8_hygon_prep_check(inputs, outputs, placement)


@pytest.mark.megamoe_fp8_hygon
@pytest.mark.skipif(not _is_hygon_gfx938(), reason="requires one gfx938 device")
def test_megamoe_fp8_hygon_prepare_hidden_graph():
    inputs = _fp8_hygon_inputs(17, seed=21, mask_edges=True)
    changed = _fp8_hygon_inputs(17, seed=42, mask_edges=True)
    outputs = _fp8_hygon_prep_outputs(*inputs)
    placement = torch.arange(383, -1, -1, device="cuda")
    epoch = torch.zeros(1, dtype=torch.int32, device="cuda")
    status = torch.zeros_like(epoch)

    def prepare():
        from flaggems_vllm.runtime.backend._hygon.mega.megamoe import prepare_hidden

        prepare_hidden(
            *inputs,
            *outputs,
            placement=placement,
            device_epoch=epoch,
            sync_status=status,
        )

    prepare()
    epoch.zero_()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        prepare()

    graph.replay()
    _fp8_hygon_prep_check(inputs, outputs, placement)
    assert epoch.item() == 1
    for destination, source in zip(inputs, changed):
        destination.copy_(source)
    graph.replay()
    _fp8_hygon_prep_check(inputs, outputs, placement)
    assert epoch.item() == 2
    assert status.item() == 0

    epoch.fill_(0x3FFFFFFE)
    graph.replay()
    assert epoch.item() == 0x3FFFFFFE
    assert status.item() == 1


def _poison_pool_nan(pool):
    raw = pool._raw
    n4 = (raw.numel() // 4) * 4
    raw[:n4].view(torch.int32).fill_(0x7FC07FC0)
    if n4 < raw.numel():
        raw[n4:].fill_(0x7F)


def _run_hygon_fp8_deep_worker(args):
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    torch.backends.cuda.matmul.allow_tf32 = False
    dist.init_process_group("gloo", timeout=timedelta(seconds=300))
    try:
        import flaggems_vllm
        from flaggems_vllm.runtime.backend._hygon.mega import (
            megamoe as _hygon_fp8_backend,
        )

        device = torch.device("cuda", rank)
        weights = tuple(_fp8_hygon_random_weights(device, 487223 + rank))
        pool = _hygon_fp8_backend.HygonFP8MegaMoELocalScratchPool(1024, device=device)
        with _hygon_fp8_backend.HygonFP8MegaMoEWorkspace(
            8, local_scratch_pool=pool
        ) as ws0:
            packed = ws0.prepare_weights(*weights)
            # 1. prepare_weights_in_place bitwise parity & scratch reuse
            w1_c, w2_c = weights[0].clone(), weights[2].clone()
            w1_ptr, w2_ptr = w1_c.data_ptr(), w2_c.data_ptr()
            scratch = torch.full(
                (max(w1_c[0].numel(), w2_c[0].numel()),),
                0xA5,
                dtype=torch.uint8,
                device=device,
            )
            packed_ip = ws0.prepare_weights_in_place(
                w1_c, weights[1], w2_c, weights[3], scratch=scratch
            )
            assert packed_ip._storage[0].data_ptr() == w1_ptr
            assert packed_ip._storage[2].data_ptr() == w2_ptr
            assert torch.equal(
                packed._storage[0].view(torch.uint8),
                packed_ip._storage[0].view(torch.uint8),
            )
            assert torch.equal(
                packed._storage[2].view(torch.uint8),
                packed_ip._storage[2].view(torch.uint8),
            )

        out_summary = {"rank": rank, "mode": args.mode, "checks": []}

        if args.mode == "adversarial":
            # WHOLE_TOKEN combine boundary (255,256,257) + placement + 6 adversarial route patterns
            perm = torch.arange(383, -1, -1, dtype=torch.int64, device=device)
            for tok in (1, 8, 32, 42, 43, 96, 97, 103, 104, 200, 201, 255, 256, 257):
                with _hygon_fp8_backend.HygonFP8MegaMoEWorkspace(
                    tok, local_scratch_pool=pool
                ) as ws:
                    h, ids, w = _fp8_hygon_inputs(tok, 15001 + tok * 17 + rank)
                    # Cross-rank placement permutation
                    ws.warmup(h, ids, w, packed, placement=perm)
                    remapped = perm[ids]
                    ref_pl = _fp8_hygon_reference((h, remapped, w), weights, rank)
                    _poison_pool_nan(pool)
                    torch.cuda.synchronize()
                    dist.barrier()
                    y_pl = flaggems_vllm.megamoe_fp8(
                        h, ids, w, packed, ws, placement=perm
                    ).clone()
                    torch.cuda.synchronize()
                    dist.barrier()
                    m_pl = _fp8_hygon_measure_error(y_pl, ref_pl, 1.0)
                    _fp8_hygon_assert_error(m_pl, tok, 1.0)
                    assert int(ws.sync_status.item()) == 0
                    out_summary["checks"].append(
                        {"case": f"placement_poison_T{tok}", **m_pl}
                    )

                    # All-masked (blocks == 0) with NaN-poisoned pool
                    ws.warmup(h, ids, w, packed)
                    all_m = (h, torch.full_like(ids, -1), w)
                    _poison_pool_nan(pool)
                    torch.cuda.synchronize()
                    dist.barrier()
                    y_z = flaggems_vllm.megamoe_fp8(*all_m, packed, ws).clone()
                    torch.cuda.synchronize()
                    dist.barrier()
                    assert torch.isfinite(y_z).all() and torch.count_nonzero(y_z) == 0
                    assert int(ws.sync_status.item()) == 0

                    # All 6 slots on Rank 0 experts {0..5} (extreme skew + multi-lap wrap)
                    ids_r0 = (
                        torch.arange(6, dtype=torch.int64, device=device)
                        .unsqueeze(0)
                        .expand(tok, 6)
                        .contiguous()
                    )
                    ref_r0 = _fp8_hygon_reference((h, ids_r0, w), weights, rank)
                    y_r0 = flaggems_vllm.megamoe_fp8(h, ids_r0, w, packed, ws).clone()
                    torch.cuda.synchronize()
                    dist.barrier()
                    m_r0 = _fp8_hygon_measure_error(y_r0, ref_r0, 1.0)
                    _fp8_hygon_assert_error(m_r0, tok, 1.0)
                    assert int(ws.sync_status.item()) == 0
                    out_summary["checks"].append({"case": f"all6_r0_T{tok}", **m_r0})

                    # Single live slot in cluster (rank 0 row 0 slot 5 -> expert 383/r7)
                    ids_1s = torch.full_like(ids, -1)
                    if rank == 0:
                        ids_1s[0, 5] = 383
                    ref_1s = _fp8_hygon_reference((h, ids_1s, w), weights, rank)
                    y_1s = flaggems_vllm.megamoe_fp8(h, ids_1s, w, packed, ws).clone()
                    torch.cuda.synchronize()
                    dist.barrier()
                    m_1s = _fp8_hygon_measure_error(y_1s, ref_1s, 1.0)
                    _fp8_hygon_assert_error(m_1s, tok, 1.0)
                    assert int(ws.sync_status.item()) == 0

                    # Duplicate expert IDs within same token
                    ids_dup = torch.empty_like(ids)
                    ex_a = (rank * 48 + 7) % 384
                    ex_b = ((rank + 3) % 8) * 48 + 19
                    ids_dup[:, 0::2] = ex_a
                    ids_dup[:, 1::2] = ex_b
                    ref_dup = _fp8_hygon_reference((h, ids_dup, w), weights, rank)
                    y_dup = flaggems_vllm.megamoe_fp8(h, ids_dup, w, packed, ws).clone()
                    torch.cuda.synchronize()
                    dist.barrier()
                    m_dup = _fp8_hygon_measure_error(y_dup, ref_dup, 1.0)
                    _fp8_hygon_assert_error(m_dup, tok, 1.0)
                    assert int(ws.sync_status.item()) == 0
                    out_summary["checks"].append({"case": f"dup_ex_T{tok}", **m_dup})

        elif args.mode == "multilayer_graph_and_guards":
            # 1. Multi-layer single HIP Graph (16 sequential calls, 1 pool, NaN poison)
            for tok in (8, 32, 104, 256):
                with ExitStack() as st_ctx:
                    wss = [
                        st_ctx.enter_context(
                            _hygon_fp8_backend.HygonFP8MegaMoEWorkspace(
                                tok, local_scratch_pool=pool
                            )
                        )
                        for _ in range(4)
                    ]
                    inps = [
                        _fp8_hygon_inputs(tok, 21001 + tok * 19 + i * 7 + rank)
                        for i in range(4)
                    ]
                    alts = [
                        _fp8_hygon_inputs(tok, 25001 + tok * 23 + i * 11 + rank)
                        for i in range(4)
                    ]
                    for ws_i, inp_i in zip(wss, inps):
                        ws_i.warmup(*inp_i, packed)
                    eager = [
                        flaggems_vllm.megamoe_fp8(*inp_i, packed, ws_i).clone()
                        for _ in range(4)
                        for ws_i, inp_i in zip(wss, inps)
                    ]
                    torch.cuda.synchronize()
                    dist.barrier()
                    g = torch.cuda.CUDAGraph()
                    g_outs = [
                        torch.empty((tok, 5120), dtype=torch.bfloat16, device=device)
                        for _ in range(16)
                    ]
                    with torch.cuda.graph(g):
                        idx = 0
                        for _ in range(4):
                            for ws_i, inp_i in zip(wss, inps):
                                g_outs[idx].copy_(
                                    flaggems_vllm.megamoe_fp8(*inp_i, packed, ws_i)
                                )
                                idx += 1
                    _poison_pool_nan(pool)
                    torch.cuda.synchronize()
                    dist.barrier()
                    g.replay()
                    torch.cuda.synchronize()
                    dist.barrier()
                    for a, b in zip(eager, g_outs):
                        assert torch.equal(a, b)
                    for inp_i, alt_i in zip(inps, alts):
                        for d_t, s_t in zip(inp_i, alt_i):
                            d_t.copy_(s_t)
                    refs = [
                        _fp8_hygon_reference(inp_i, weights, rank) for inp_i in inps
                    ]
                    _poison_pool_nan(pool)
                    torch.cuda.synchronize()
                    dist.barrier()
                    g.replay()
                    torch.cuda.synchronize()
                    dist.barrier()
                    for k_i in range(16):
                        m = _fp8_hygon_measure_error(g_outs[k_i], refs[k_i % 4], 1.0)
                        _fp8_hygon_assert_error(m, tok, 1.0)
                    g.reset()
                    for ws_i in wss:
                        assert int(ws_i.sync_status.item()) == 0
                    out_summary["checks"].append(
                        {"case": f"graph16_T{tok}", "ok": True}
                    )

            # 2. output_scale in {0.0, -1.5, 1.5} bitwise contract
            for tok in (8, 256):
                with _hygon_fp8_backend.HygonFP8MegaMoEWorkspace(
                    tok, local_scratch_pool=pool
                ) as ws:
                    inp = _fp8_hygon_inputs(tok, 31001 + tok + rank)
                    ws.warmup(*inp, packed, output_scale=1.0)
                    base_y = flaggems_vllm.megamoe_fp8(
                        *inp, packed, ws, output_scale=1.0
                    ).clone()
                    torch.cuda.synchronize()
                    dist.barrier()
                    for sc in (0.0, -1.5, 1.5):
                        ws.warmup(*inp, packed, output_scale=sc)
                        y_sc = flaggems_vllm.megamoe_fp8(
                            *inp, packed, ws, output_scale=sc
                        ).clone()
                        torch.cuda.synchronize()
                        dist.barrier()
                        assert torch.equal(y_sc, base_y.mul(sc))
                        ref_sc = _fp8_hygon_reference(
                            inp, weights, rank, output_scale=sc
                        )
                        _fp8_hygon_assert_error(
                            _fp8_hygon_measure_error(y_sc, ref_sc, sc), tok, sc
                        )
                        assert int(ws.sync_status.item()) == 0
                    out_summary["checks"].append({"case": f"scales_T{tok}", "ok": True})

            # 3. Epoch overflow guard (0x3FFFFFFD -> valid -> 0x3FFFFFFE -> sync_status=1 + all NaN)
            for tok in (8, 256):
                with _hygon_fp8_backend.HygonFP8MegaMoEWorkspace(
                    tok, local_scratch_pool=pool
                ) as ws:
                    inp = _fp8_hygon_inputs(tok, 33001 + tok + rank)
                    ws.warmup(*inp, packed)
                    ref = _fp8_hygon_reference(inp, weights, rank)
                    ws._epoch.fill_(0x3FFFFFFD)
                    torch.cuda.synchronize()
                    dist.barrier()
                    y_ok = flaggems_vllm.megamoe_fp8(*inp, packed, ws).clone()
                    torch.cuda.synchronize()
                    dist.barrier()
                    _fp8_hygon_assert_error(
                        _fp8_hygon_measure_error(y_ok, ref, 1.0), tok, 1.0
                    )
                    assert int(ws._epoch.item()) == 0x3FFFFFFE
                    assert int(ws.sync_status.item()) == 0
                    y_ov = flaggems_vllm.megamoe_fp8(*inp, packed, ws).clone()
                    torch.cuda.synchronize()
                    dist.barrier()
                    assert int(ws._epoch.item()) == 0x3FFFFFFE
                    assert int(ws.sync_status.item()) == 1
                    assert torch.isnan(y_ov).all()
                    out_summary["checks"].append(
                        {"case": f"epoch_guard_T{tok}", "ok": True}
                    )

            # 4. Negative API guards
            with _hygon_fp8_backend.HygonFP8MegaMoEWorkspace(
                8, local_scratch_pool=pool
            ) as ws:
                h, ids, w = _fp8_hygon_inputs(8, 35001 + rank)
                ws.warmup(h, ids, w, packed)
                for bad_sc in (float("nan"), float("inf"), float("-inf")):
                    with pytest.raises(ValueError, match="finite"):
                        flaggems_vllm.megamoe_fp8(
                            h, ids, w, packed, ws, output_scale=bad_sc
                        )
                with pytest.raises(NotImplementedError):
                    flaggems_vllm.megamoe_fp8(
                        h, ids, w, packed, ws, activation_clamp=8.0
                    )
                with pytest.raises(ValueError):
                    flaggems_vllm.megamoe_fp8(h.half(), ids, w, packed, ws)
                with pytest.raises(ValueError):
                    flaggems_vllm.megamoe_fp8(h.T.contiguous().T, ids, w, packed, ws)
                h_big = torch.randn(
                    (8 * 5120 + 1,), dtype=torch.bfloat16, device=device
                )
                h_unaligned = h_big[1:].view(8, 5120)
                assert h_unaligned.data_ptr() % 16 != 0
                with pytest.raises(ValueError, match="16-byte-aligned"):
                    flaggems_vllm.megamoe_fp8(h_unaligned, ids, w, packed, ws)
                with pytest.raises(RuntimeError, match="warm up"):
                    flaggems_vllm.megamoe_fp8(h, ids, w, packed, ws, output_scale=2.25)
            with pytest.raises(ValueError, match="open"):
                flaggems_vllm.megamoe_fp8(h, ids, w, packed, ws)
            out_summary["checks"].append({"case": "api_negative_guards", "ok": True})

        elif args.mode == "determinism_pathological_lifecycle":
            # 1. Run-to-run bitwise determinism (Decode G=128 & Prefill G=384 skew)
            for tok in (32, 256):
                with _hygon_fp8_backend.HygonFP8MegaMoEWorkspace(
                    tok, local_scratch_pool=pool
                ) as ws:
                    h, ids, w = _fp8_hygon_inputs(tok, 41001 + tok * 13 + rank)
                    ids = (ids % 6) * 8 + (ids // 6) % 2
                    ws.warmup(h, ids, w, packed, output_scale=1.5)
                    _poison_pool_nan(pool)
                    torch.cuda.synchronize()
                    dist.barrier()
                    base = flaggems_vllm.megamoe_fp8(
                        h, ids, w, packed, ws, output_scale=1.5
                    ).clone()
                    torch.cuda.synchronize()
                    dist.barrier()
                    for _ in range(5):
                        _poison_pool_nan(pool)
                        torch.cuda.synchronize()
                        dist.barrier()
                        cur = flaggems_vllm.megamoe_fp8(
                            h, ids, w, packed, ws, output_scale=1.5
                        ).clone()
                        torch.cuda.synchronize()
                        dist.barrier()
                        assert torch.equal(base, cur), f"non-det T={tok}"
                        assert int(ws.sync_status.item()) == 0
                    out_summary["checks"].append(
                        {"case": f"determinism_6x_T{tok}", "ok": True}
                    )

            # 2. Pathological IEEE-754 regimes (neg-gate exp(+inf), subnormals,
            #    signed +/-0.0, canceling +/-50 weights, +/-448 saturation)
            for tok in (32, 256):
                with _hygon_fp8_backend.HygonFP8MegaMoEWorkspace(
                    tok, local_scratch_pool=pool
                ) as ws:
                    h0, ids0, w0 = _fp8_hygon_inputs(tok, 43001 + tok * 19 + rank)
                    ws.warmup(h0, ids0, w0, packed, output_scale=1.0)
                    cases = [
                        (
                            "neg_gate_extreme",
                            (h0.float() * 80.0).to(torch.bfloat16),
                            ids0,
                            w0,
                        ),
                        ("subnormal_1e38", torch.full_like(h0, 1e-38), ids0, w0),
                        (
                            "signed_zero",
                            torch.where(
                                (torch.arange(tok, device=device)[:, None] % 2) == 0,
                                torch.zeros_like(h0),
                                -torch.zeros_like(h0),
                            ),
                            ids0,
                            w0,
                        ),
                        (
                            "cancel_pm50_w",
                            h0,
                            ids0,
                            torch.where(
                                (torch.arange(6, device=device)[None, :] % 2) == 0,
                                torch.full_like(w0, 50.0),
                                torch.full_like(w0, -50.0),
                            ),
                        ),
                        (
                            "sat_pm448",
                            h0.sign().mul(448.0).to(torch.bfloat16),
                            ids0,
                            w0,
                        ),
                    ]
                    for cname, hc, idsc, wc in cases:
                        hc = hc.contiguous()
                        wc = wc.contiguous()
                        _poison_pool_nan(pool)
                        torch.cuda.synchronize()
                        dist.barrier()
                        yc = flaggems_vllm.megamoe_fp8(hc, idsc, wc, packed, ws).clone()
                        torch.cuda.synchronize()
                        dist.barrier()
                        assert torch.isfinite(yc).all(), f"non-finite {cname} T={tok}"
                        assert int(ws.sync_status.item()) == 0
                        if cname == "signed_zero":
                            assert torch.count_nonzero(yc) == 0
                        else:
                            refc = _fp8_hygon_reference((hc, idsc, wc), weights, rank)
                            mc = _fp8_hygon_measure_error(yc, refc, 1.0)
                            if cname in (
                                "neg_gate_extreme",
                                "cancel_pm50_w",
                                "sat_pm448",
                            ):
                                assert mc["worst_row_relative_l2"] <= 0.015625, mc
                            else:
                                _fp8_hygon_assert_error(mc, tok, 1.0)
                        out_summary["checks"].append(
                            {"case": f"ieee754_{cname}_T{tok}", "ok": True}
                        )

            # 3. Multi-cycle IPC slab + Decode/Prefill HIP Graph lifecycle zero-leak
            cap_stream = torch.cuda.Stream(device=device)
            fd_start = len(os.listdir("/proc/self/fd"))
            alloc_c1 = None
            for cyc in range(6):
                for tok in (32, 256):
                    with _hygon_fp8_backend.HygonFP8MegaMoEWorkspace(
                        tok, local_scratch_pool=pool
                    ) as ws:
                        h, ids, w = _fp8_hygon_inputs(
                            tok, 47001 + cyc * 97 + tok + rank
                        )
                        ids_i32 = ids.to(torch.int32).contiguous()
                        gh, gids, gw = h.clone(), ids_i32.clone(), w.clone()
                        ws.warmup(gh, gids, gw, packed, output_scale=1.5)
                        cap_stream.wait_stream(torch.cuda.current_stream())
                        with torch.cuda.stream(cap_stream):
                            for _ in range(2):
                                flaggems_vllm.megamoe_fp8(
                                    gh, gids, gw, packed, ws, output_scale=1.5
                                )
                        torch.cuda.current_stream().wait_stream(cap_stream)
                        torch.cuda.synchronize()
                        dist.barrier()
                        gr = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(gr, stream=cap_stream):
                            gout = flaggems_vllm.megamoe_fp8(
                                gh, gids, gw, packed, ws, output_scale=1.5
                            )
                        torch.cuda.synchronize()
                        dist.barrier()
                        _poison_pool_nan(pool)
                        torch.cuda.synchronize()
                        dist.barrier()
                        gr.replay()
                        torch.cuda.synchronize()
                        yg = gout.clone()
                        dist.barrier()
                        ye = flaggems_vllm.megamoe_fp8(
                            gh, gids, gw, packed, ws, output_scale=1.5
                        ).clone()
                        torch.cuda.synchronize()
                        dist.barrier()
                        assert torch.equal(yg, ye), f"graph!=eager cyc={cyc} T={tok}"
                        assert int(ws.sync_status.item()) == 0
                        del gr
                if cyc == 0:
                    alloc_c1 = torch.cuda.memory_allocated(device)
            fd_end = len(os.listdir("/proc/self/fd"))
            alloc_end = torch.cuda.memory_allocated(device)
            assert fd_end == fd_start, f"FD drift {fd_start} -> {fd_end}"
            assert alloc_end == alloc_c1, f"VRAM drift {alloc_c1} -> {alloc_end}"
            out_summary["checks"].append(
                {"case": "ipc_graph_lifecycle_6cyc_zero_leak", "ok": True}
            )

        elif args.mode == "independent_graphs":
            with (
                _hygon_fp8_backend.HygonFP8MegaMoEWorkspace(16) as ws_a,
                _hygon_fp8_backend.HygonFP8MegaMoEWorkspace(16) as ws_b,
            ):
                packed_a = packed
                raw_b = tuple(_fp8_hygon_random_weights(device, 82900 + rank))
                packed_b = ws_b.prepare_weights(*raw_b)
                assert (
                    packed_a._storage[0].data_ptr() != packed_b._storage[0].data_ptr()
                )
                inp_a = _fp8_hygon_inputs(16, 81000 + rank)
                inp_b = _fp8_hygon_inputs(16, 82000 + rank)
                ws_a.warmup(*inp_a, packed_a)
                ws_b.warmup(*inp_b, packed_b)
                ref_a = flaggems_vllm.megamoe_fp8(*inp_a, packed_a, ws_a).clone()
                ref_b = flaggems_vllm.megamoe_fp8(*inp_b, packed_b, ws_b).clone()
                assert not torch.equal(ref_a, ref_b)
                torch.cuda.synchronize()
                dist.barrier()

                s_a = torch.cuda.Stream(device=device)
                s_b = torch.cuda.Stream(device=device)
                g_a, g_b = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
                out_a = torch.empty_like(ref_a)
                out_b = torch.empty_like(ref_b)
                with torch.cuda.graph(g_a, stream=s_a):
                    out_a.copy_(flaggems_vllm.megamoe_fp8(*inp_a, packed_a, ws_a))
                torch.cuda.synchronize()
                dist.barrier()
                with torch.cuda.graph(g_b, stream=s_b):
                    out_b.copy_(flaggems_vllm.megamoe_fp8(*inp_b, packed_b, ws_b))
                torch.cuda.synchronize()
                dist.barrier()
                ep_a0 = int(ws_a._epoch.item())
                ep_b0 = int(ws_b._epoch.item())
                for step in range(1, 3):
                    g_a.replay()
                    torch.cuda.synchronize()
                    dist.barrier()
                    assert torch.equal(out_a, ref_a)
                    assert int(ws_a._epoch.item()) == ep_a0 + step
                    assert int(ws_b._epoch.item()) == ep_b0 + step - 1
                    g_b.replay()
                    torch.cuda.synchronize()
                    dist.barrier()
                    assert torch.equal(out_b, ref_b)
                    assert int(ws_b._epoch.item()) == ep_b0 + step
                ws_a.raise_if_sync_failed()
                ws_b.raise_if_sync_failed()
                del g_a, g_b, packed_b, raw_b
                out_summary["checks"].append(
                    {"case": "independent_graphs_interleaved_replay", "ok": True}
                )
        elif args.mode == "cpp_eager_capture_replay_resume":
            os.environ["FLAGGEMS_MEGAMOE_CPP_LAUNCH"] = "1"
            with _hygon_fp8_backend.HygonFP8MegaMoEWorkspace(16) as ws:
                inp = _fp8_hygon_inputs(16, 83000 + rank)
                ws.warmup(*inp, packed)
                ws.reset_host_launch_stats()
                side = torch.cuda.Stream(device=device)
                default_stream = torch.cuda.current_stream(device)
                init_ev = torch.cuda.Event()
                done_ev = torch.cuda.Event()
                orig_hidden = inp[0].clone()
                inp[0].zero_()
                init_ev.record(default_stream)
                side.wait_event(init_ev)
                with torch.cuda.stream(side):
                    inp[0].copy_(orig_hidden)
                    eager_before = flaggems_vllm.megamoe_fp8(*inp, packed, ws).clone()
                    done_ev.record(side)
                default_stream.wait_event(done_ev)
                default_stream.synchronize()
                assert done_ev.query()
                assert eager_before.abs().sum().item() > 0
                dist.barrier()
                st_before = ws.host_launch_stats()
                assert st_before["cpp_launches"] == 1
                plan = ws._fast_host_plan
                assert plan is not None
                assert plan.last_launch_stream == side.cuda_stream
                assert plan.last_launch_stream != default_stream.cuda_stream
                g = torch.cuda.CUDAGraph()
                captured = torch.empty_like(eager_before)
                with torch.cuda.graph(g, stream=side):
                    captured.copy_(flaggems_vllm.megamoe_fp8(*inp, packed, ws))
                torch.cuda.synchronize()
                dist.barrier()
                st_cap = ws.host_launch_stats()
                assert st_cap["cpp_launches"] == 1 and st_cap["triton_launches"] >= 1
                g.replay()
                torch.cuda.synchronize()
                dist.barrier()
                assert torch.equal(captured, eager_before)
                with torch.cuda.stream(side):
                    eager_after = flaggems_vllm.megamoe_fp8(*inp, packed, ws).clone()
                torch.cuda.synchronize()
                dist.barrier()
                assert ws.host_launch_stats()["cpp_launches"] == 2
                assert plan.last_launch_stream == side.cuda_stream
                assert torch.equal(eager_after, eager_before)
                ws.raise_if_sync_failed()
                del g
                out_summary["checks"].append(
                    {"case": "cpp_eager_capture_replay_resume_side_stream", "ok": True}
                )
        elif args.mode == "real_triton_hooks_and_exit_poison":
            import importlib

            import triton

            _mm = importlib.import_module(  # noqa: flaggems_vllm_dispatch
                "flaggems_vllm.runtime.backend._hygon.mega.megamoe.megamoe_fp8"
            )
            os.environ["FLAGGEMS_MEGAMOE_CPP_LAUNCH"] = "1"
            with _hygon_fp8_backend.HygonFP8MegaMoEWorkspace(16) as ws:
                inp = _fp8_hygon_inputs(16, 84000 + rank)
                ws.warmup(*inp, packed)
                trace = []

                def _on_enter(md):
                    name = md.get().get("name", "")
                    if "prepare" in name:
                        trace.append("prep:enter")
                    elif "persistent_fp8_megamoe" in name:
                        trace.append("main:enter")

                def _on_exit(md):
                    name = md.get().get("name", "")
                    if "prepare" in name:
                        trace.append("prep:exit")
                    elif "persistent_fp8_megamoe" in name:
                        trace.append("main:exit")

                def _prep_pre(*_a, **_kw):
                    trace.append("prep:pre_run")

                def _main_pre(*_a, **_kw):
                    trace.append("main:pre_run")

                orig_prep_pre = list(
                    getattr(_mm._prepare_bitmap_dispatch, "pre_run_hooks", ())
                )
                orig_main_pre = list(
                    getattr(_mm._persistent_fp8_megamoe, "pre_run_hooks", ())
                )
                try:
                    _mm._prepare_bitmap_dispatch.pre_run_hooks = [
                        *orig_prep_pre,
                        _prep_pre,
                    ]
                    _mm._persistent_fp8_megamoe.pre_run_hooks = [
                        *orig_main_pre,
                        _main_pre,
                    ]
                    with triton.knobs.runtime.scope():
                        triton.knobs.runtime.launch_enter_hook.add(_on_enter)
                        triton.knobs.runtime.launch_exit_hook.add(_on_exit)
                        out_h = flaggems_vllm.megamoe_fp8(*inp, packed, ws)
                        torch.cuda.synchronize()
                        dist.barrier()
                        assert out_h.shape == (16, 5120)
                        assert trace == [
                            "prep:pre_run",
                            "prep:enter",
                            "prep:exit",
                            "main:pre_run",
                            "main:enter",
                            "main:exit",
                        ], f"Unexpected real HCU hook order: {trace}"

                        def _boom_exit(md):
                            if "persistent_fp8_megamoe" in md.get().get("name", ""):
                                raise RuntimeError("injected real exit hook failure")

                        triton.knobs.runtime.launch_exit_hook.add(_boom_exit)
                        raised = False
                        try:
                            flaggems_vllm.megamoe_fp8(*inp, packed, ws)
                        except RuntimeError as exc:
                            raised = "injected real exit hook failure" in str(exc)
                        assert raised and ws._poisoned is True
                        reuse_blocked = False
                        try:
                            flaggems_vllm.megamoe_fp8(*inp, packed, ws)
                        except RuntimeError as exc:
                            reuse_blocked = "poisoned" in str(exc)
                        assert reuse_blocked
                finally:
                    _mm._prepare_bitmap_dispatch.pre_run_hooks = orig_prep_pre
                    _mm._persistent_fp8_megamoe.pre_run_hooks = orig_main_pre
                out_summary["checks"].append(
                    {"case": "real_triton_hooks_and_exit_poison", "ok": True}
                )
        elif args.mode == "dynamic_shared":
            # 4-regime real EP8 dynamic CAP_TOKENS reuse + zero-concat shared_base
            # + output_scale contract + multi-layer distinct shared_base HIP Graph.
            import importlib

            _hygon_fp8_impl = importlib.import_module(  # noqa: flaggems_vllm_dispatch
                "flaggems_vllm.runtime.backend._hygon.mega.megamoe.megamoe_fp8"
            )

            def _make_shared_weights(seed):
                gg = torch.Generator(device=device).manual_seed(seed)
                fp8 = torch.float8_e4m3fn
                sw1 = (
                    torch.randn(
                        4608, 5120, generator=gg, device=device, dtype=torch.bfloat16
                    )
                    * 24
                ).to(fp8)
                ss1 = torch.rand(4608, generator=gg, device=device) * 0.0004 + 0.0003
                sw2 = (
                    torch.randn(
                        5120, 2304, generator=gg, device=device, dtype=torch.bfloat16
                    )
                    * 24
                ).to(fp8)
                ss2 = torch.rand(5120, generator=gg, device=device) * 0.0004 + 0.0003
                return sw1, ss1, sw2, ss2

            def _shared_fp32_ref(hidden, sw1, ss1, sw2, ss2, *, dense):
                fp8 = torch.float8_e4m3fn
                x = hidden.to(torch.float32)
                amax = x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-4)
                x_s = amax / 448.0
                x_q = (x / x_s).clamp(-448.0, 448.0).to(fp8).to(torch.float32)
                gu = (x_q @ sw1.to(torch.float32).T) * x_s * ss1[None, :]
                gate = gu[:, :2304].clamp(max=10.0)
                up = gu[:, 2304:].clamp(-10.0, 10.0)
                z = (gate * up) * torch.reciprocal(1.0 + torch.exp(-gate))
                group = 384 if dense else 128
                z = z.reshape(-1, group)
                peak = z.abs().amax(1, keepdim=True).clamp_min(1.0e-4)
                unscaled = z.bfloat16().float() if dense else z
                qz = (
                    ((unscaled * 448.0) * torch.reciprocal(peak))
                    .clamp(-448.0, 448.0)
                    .to(fp8)
                )
                dequantized = (qz.float() * (peak / 448.0)).reshape(hidden.shape[0], -1)
                return (
                    ((dequantized @ sw2.to(torch.float32).T) * ss2[None, :])
                    .bfloat16()
                    .float()
                    .cpu()
                )

            sw1_a, ss1_a, sw2_a, ss2_a = _make_shared_weights(71001 + rank)
            sw1_b, ss1_b, sw2_b, ss2_b = _make_shared_weights(72001 + rank)

            with _hygon_fp8_backend.HygonFP8MegaMoEWorkspace(
                1024, local_scratch_pool=pool
            ) as ws_pack:
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats(device)
                base_alloc = torch.cuda.memory_allocated(device)
                packed_sh_a = ws_pack.append_shared_expert_to_packed_weights(
                    packed, sw1_a, ss1_a, sw2_a, ss2_a
                )
                torch.cuda.synchronize()
                peak_delta_mib = (
                    torch.cuda.max_memory_allocated(device) - base_alloc
                ) / (1024**2)
                assert peak_delta_mib <= 48.0, f"peak delta too high: {peak_delta_mib}"
                for a_t, b_t in zip(packed._storage, packed_sh_a._storage):
                    assert a_t.data_ptr() == b_t.data_ptr()
                packed_sh_b = ws_pack.append_shared_expert_to_packed_weights(
                    packed, sw1_b, ss1_b, sw2_b, ss2_b
                )

            regime_seqs = [
                (42, (42, 27, 32, 42)),
                (96, (96, 52, 73, 96)),
                (200, (200, 104, 137, 200)),
                (1024, (1024, 256, 365, 1024)),
            ]
            for cap, seq in regime_seqs:
                with _hygon_fp8_backend.HygonFP8MegaMoEWorkspace(
                    cap, local_scratch_pool=pool
                ) as ws:
                    warm_inp = _fp8_hygon_inputs(cap, 73000 + cap + rank)
                    ws.warmup(*warm_inp, packed_sh_a, output_scale=1.5)
                    ws.warmup(*warm_inp, packed, output_scale=1.5)
                    cc_before = _hygon_fp8_impl.get_compile_counts()
                    dense = cap * 8 * 6 >= 13 * 384
                    for step_idx, tok in enumerate(seq):
                        inp = _fp8_hygon_inputs(tok, 74000 + cap * 10 + step_idx + rank)
                        y_r = flaggems_vllm.megamoe_fp8(
                            *inp, packed, ws, output_scale=1.5
                        ).clone()
                        y_sh = flaggems_vllm.megamoe_fp8(
                            *inp, packed_sh_a, ws, output_scale=1.5
                        ).clone()
                        torch.cuda.synchronize()
                        dist.barrier()
                        assert int(ws.sync_status.item()) == 0
                        ref_r = _fp8_hygon_reference(
                            inp, weights, rank, output_scale=1.5
                        )
                        ref_sh = (
                            (
                                ref_r
                                + _shared_fp32_ref(
                                    inp[0], sw1_a, ss1_a, sw2_a, ss2_a, dense=dense
                                )
                            )
                            .bfloat16()
                            .float()
                        )
                        _fp8_hygon_assert_error(
                            _fp8_hygon_measure_error(y_r, ref_r, 1.5), tok, 1.5
                        )
                        _fp8_hygon_assert_error(
                            _fp8_hygon_measure_error(y_sh, ref_sh, 1.5), tok, 1.5
                        )
                    cc_after = _hygon_fp8_impl.get_compile_counts()
                    assert (
                        cc_after == cc_before
                    ), f"online recompile: {cc_before} -> {cc_after}"
                    out_summary["checks"].append(
                        {"case": f"dyn_cap{cap}_shared_and_routed", "ok": True}
                    )

            with _hygon_fp8_backend.HygonFP8MegaMoEWorkspace(
                42, local_scratch_pool=pool
            ) as ws:
                h_m, ids_m, w_m = _fp8_hygon_inputs(32, 76001 + rank)
                ids_masked = torch.full_like(ids_m, -1)
                w_zero = torch.zeros_like(w_m)
                scale_suite = (0.0, 0.125, 1.0, 1.5, -1.5)
                warm_42 = _fp8_hygon_inputs(42, 76100 + rank)
                ws.warmup(*warm_42, packed, output_scale=1.0)
                for sc in scale_suite:
                    ws.warmup(*warm_42, packed_sh_a, output_scale=sc)

                # Boundary check: all-masked routing with output_scale=0.0 returns shared only.
                y_masked_s0 = flaggems_vllm.megamoe_fp8(
                    h_m, ids_masked, w_zero, packed_sh_a, ws, output_scale=0.0
                ).clone()
                torch.cuda.synchronize()
                dist.barrier()
                assert int(ws.sync_status.item()) == 0
                ref_sh_only = _shared_fp32_ref(
                    h_m, sw1_a, ss1_a, sw2_a, ss2_a, dense=False
                )
                assert torch.count_nonzero(y_masked_s0) > 0
                _fp8_hygon_assert_error(
                    _fp8_hygon_measure_error(y_masked_s0, ref_sh_only, 1.0), 32, 1.0
                )

                # Active valid-routing shared fusion output_scale contract (Eager + HIP Graph):
                # verify routed experts are strictly active, output_scale=0 leaves only shared,
                # positive/fractional/negative scales scale ONLY routed (not shared) with
                # BF16(BF16(BF16(routed_fp32) * output_scale) + BF16(shared_fp32)) rounding.
                assert bool((ids_m >= 0).all()) and int(torch.count_nonzero(w_m)) > 0
                y_routed_1 = flaggems_vllm.megamoe_fp8(
                    h_m, ids_m, w_m, packed, ws, output_scale=1.0
                ).clone()
                torch.cuda.synchronize()
                dist.barrier()
                assert int(torch.count_nonzero(y_routed_1)) > 0

                eager_by_scale = {}
                for sc in scale_suite:
                    y_sc = flaggems_vllm.megamoe_fp8(
                        h_m, ids_m, w_m, packed_sh_a, ws, output_scale=sc
                    ).clone()
                    torch.cuda.synchronize()
                    dist.barrier()
                    assert int(ws.sync_status.item()) == 0
                    eager_by_scale[sc] = y_sc
                    if sc == 0.0:
                        assert torch.equal(y_sc, y_masked_s0)
                        _fp8_hygon_assert_error(
                            _fp8_hygon_measure_error(y_sc, ref_sh_only, 1.0), 32, 1.0
                        )
                    else:
                        ref_r_sc = _fp8_hygon_reference(
                            (h_m, ids_m, w_m), weights, rank, output_scale=sc
                        )
                        ref_sc = (ref_r_sc + ref_sh_only).bfloat16().float()
                        err_scale = max(1.0, abs(sc))
                        _fp8_hygon_assert_error(
                            _fp8_hygon_measure_error(y_sc, ref_sc, err_scale),
                            32,
                            err_scale,
                        )

                # Confirm output_scale scales only routed experts (not shared):
                # (y(+1.5) + y(-1.5)) / 2 cancels routed and recovers unscaled shared.
                assert not torch.equal(eager_by_scale[0.0], eager_by_scale[1.0])
                assert not torch.equal(eager_by_scale[1.5], eager_by_scale[-1.5])
                shared_recovered = (
                    (eager_by_scale[1.5].float() + eager_by_scale[-1.5].float()) * 0.5
                ).bfloat16()
                _fp8_hygon_assert_error(
                    _fp8_hygon_measure_error(shared_recovered, ref_sh_only, 1.0),
                    32,
                    1.0,
                )

                ea = eager_by_scale[1.5]
                eb = flaggems_vllm.megamoe_fp8(
                    h_m, ids_m, w_m, packed_sh_b, ws, output_scale=1.5
                ).clone()
                assert not torch.equal(ea, eb)
                cap_stream = torch.cuda.Stream(device=device)
                cap_stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(cap_stream):
                    for sc in scale_suite:
                        flaggems_vllm.megamoe_fp8(
                            h_m, ids_m, w_m, packed_sh_a, ws, output_scale=sc
                        )
                    flaggems_vllm.megamoe_fp8(
                        h_m, ids_m, w_m, packed_sh_b, ws, output_scale=1.5
                    )
                torch.cuda.current_stream().wait_stream(cap_stream)
                torch.cuda.synchronize()
                dist.barrier()
                gr = torch.cuda.CUDAGraph()
                g_by_scale = {sc: torch.empty_like(ea) for sc in scale_suite}
                gb = torch.empty_like(eb)
                with torch.cuda.graph(gr, stream=cap_stream):
                    for sc in scale_suite:
                        g_by_scale[sc].copy_(
                            flaggems_vllm.megamoe_fp8(
                                h_m, ids_m, w_m, packed_sh_a, ws, output_scale=sc
                            )
                        )
                    gb.copy_(
                        flaggems_vllm.megamoe_fp8(
                            h_m, ids_m, w_m, packed_sh_b, ws, output_scale=1.5
                        )
                    )
                torch.cuda.synchronize()
                dist.barrier()
                gr.replay()
                torch.cuda.synchronize()
                dist.barrier()
                for sc in scale_suite:
                    assert torch.equal(g_by_scale[sc], eager_by_scale[sc])
                assert torch.equal(gb, eb)
                assert int(ws.sync_status.item()) == 0
                del gr
                out_summary["checks"].append(
                    {
                        "case": "shared_scale_suite_and_multilayer_graph_T32_cap42",
                        "ok": True,
                    }
                )

        (args.output / f"{args.mode}-rank{rank}.json").write_text(
            json.dumps(out_summary, indent=2) + "\n"
        )
    finally:
        dist.destroy_process_group()


def _launch_hygon_fp8_deep(output, mode):
    _launch_hygon_fp8_ep8(output, mode, timeout=600)
    for r in range(8):
        rec = json.loads((output / f"{mode}-rank{r}.json").read_text())
        assert rec["rank"] == r and len(rec["checks"]) > 0


@pytest.mark.skipif(not _is_hygon_gfx938(), reason="requires one gfx938 device")
@pytest.mark.megamoe
@pytest.mark.megamoe_fp8_hygon
def test_megamoe_fp8_hygon_ep8_adversarial_routing_and_placement(tmp_path):
    _launch_hygon_fp8_deep(tmp_path, "adversarial")


@pytest.mark.skipif(not _is_hygon_gfx938(), reason="requires one gfx938 device")
@pytest.mark.megamoe
@pytest.mark.megamoe_fp8_hygon
def test_megamoe_fp8_hygon_ep8_multilayer_graph_scales_and_guards(tmp_path):
    _launch_hygon_fp8_deep(tmp_path, "multilayer_graph_and_guards")


@pytest.mark.skipif(not _is_hygon_gfx938(), reason="requires one gfx938 device")
@pytest.mark.megamoe
@pytest.mark.megamoe_fp8_hygon
def test_megamoe_fp8_hygon_ep8_determinism_pathological_and_lifecycle(tmp_path):
    _launch_hygon_fp8_deep(tmp_path, "determinism_pathological_lifecycle")


@pytest.mark.megamoe_fp8_hygon
@pytest.mark.skipif(not _is_hygon_gfx938(), reason="requires one gfx938 device")
def test_megamoe_fp8_hygon_gfx938_capability_guard(monkeypatch):
    """Export only megamoe_fp8 via _hygon/ops and reject non-gfx938 calls."""
    from types import SimpleNamespace

    from flaggems_vllm.runtime.backend import _hygon
    from flaggems_vllm.runtime.backend._hygon import ops as hygon_ops
    from flaggems_vllm.runtime.backend._hygon.mega import megamoe as hygon_fp8_pkg
    from flaggems_vllm.runtime.backend._hygon.ops import megamoe as hygon_ops_megamoe

    assert not hasattr(_hygon, "ARCH_MAP")
    assert flaggems_vllm.megamoe_fp8 is hygon_ops.megamoe_fp8
    assert not hasattr(flaggems_vllm, "HygonFP8MegaMoEWorkspace")
    assert not hasattr(flaggems_vllm, "HygonFP8MegaMoELocalScratchPool")
    assert "megamoe_fp8" in hygon_ops.__all__
    assert "HygonFP8MegaMoEWorkspace" not in hygon_ops.__all__
    assert "HygonFP8MegaMoELocalScratchPool" not in hygon_ops.__all__
    assert not hasattr(hygon_ops_megamoe, "megamoe_fp8")
    assert hasattr(hygon_fp8_pkg.HygonFP8MegaMoEWorkspace, "raise_if_sync_failed")

    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda idx=0: SimpleNamespace(
            gcnArchName="gfx936:sramecc+:xnack-", major=9, minor=0
        ),
    )
    with pytest.raises(NotImplementedError, match="gfx938"):
        flaggems_vllm.megamoe_fp8(None, None, None, None, None)


@pytest.mark.megamoe
@pytest.mark.megamoe_fp8_hygon
def test_megamoe_hygon_arch_isolation(monkeypatch):
    """Verify gfx936/gfx938 arch detection and FP8 MegaMoE entry guard isolation."""
    from types import SimpleNamespace

    from flaggems_vllm.runtime.backend._hygon import ops as hygon_ops
    from flaggems_vllm.runtime.backend._hygon.mega import megamoe as hygon_mega
    from flaggems_vllm.runtime.backend._hygon.ops import megamoe as hygon_ops_megamoe

    assert "megamoe_fp8" in hygon_ops.__all__
    assert not hasattr(hygon_ops_megamoe, "megamoe_fp8")
    monkeypatch.setattr(flaggems_vllm, "vendor_name", "hygon")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.version, "hip", "6.0")

    # Simulate gfx936: FP8 entry raises NotImplementedError.
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda idx=0: SimpleNamespace(
            gcnArchName="gfx936:sramecc+:xnack-", major=9, minor=0
        ),
    )
    assert _is_hygon_gfx936() and not _is_hygon_gfx938()
    with pytest.raises(NotImplementedError, match="gfx938"):
        hygon_mega.megamoe_fp8(None, None, None, None, None)

    # Simulate gfx938: architecture helper classifies as gfx938, not gfx936.
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda idx=0: SimpleNamespace(
            gcnArchName="gfx938:sramecc+:xnack-", major=9, minor=0
        ),
    )
    assert _is_hygon_gfx938() and not _is_hygon_gfx936()


@pytest.mark.megamoe
@pytest.mark.megamoe_fp8_hygon
@pytest.mark.parametrize(
    ("tokens", "expected"),
    [
        (1, (128, 16, True, False, False)),
        (42, (128, 16, True, False, False)),
        (43, (128, 16, False, False, False)),
        (96, (128, 16, False, False, False)),
        (97, (128, 32, False, False, True)),
        (103, (128, 32, False, False, True)),
        (104, (384, 32, False, True, True)),
        (200, (384, 32, False, True, True)),
        (201, (384, 64, False, True, True)),
        (1024, (384, 64, False, True, True)),
    ],
)
def test_megamoe_fp8_hygon_bucket_geometry(tokens, expected):
    from flaggems_vllm.runtime.backend._hygon.mega.megamoe.megamoe_fp8 import (
        _bucket_geometry,
    )

    _, _, quant_group, block_m, _, _, compact, _, _, needs_act, needs_ratios = (
        _bucket_geometry(tokens)
    )
    assert (quant_group, block_m, compact, needs_act, needs_ratios) == expected


@pytest.mark.megamoe
@pytest.mark.megamoe_fp8_hygon
def test_megamoe_fp8_hygon_dynamic_token_parameters():
    """Exact lengths must not specialize the JIT on value or alignment."""
    from flaggems_vllm.runtime.backend._hygon.mega.megamoe.megamoe_fp8 import (
        _persistent_fp8_megamoe,
        _prepare_bitmap_dispatch,
        _prepare_routed_dispatch,
    )

    for kernel, lengths in (
        (_prepare_bitmap_dispatch, ("ROWS", "CAP_TOKENS", "MAX_BLOCKS")),
        (
            _prepare_routed_dispatch,
            ("ROWS", "CAP_TOKENS", "MAX_BLOCKS", "SH_BASE_CLR"),
        ),
        (_persistent_fp8_megamoe, ("TOKENS", "CAP_TOKENS")),
    ):
        params = {p.name: p for p in kernel.params}
        for name in lengths:
            param = params[name]
            assert not param.is_constexpr
            assert param.do_not_specialize
            assert param.do_not_specialize_on_alignment

    # The slot count is derived from TOKENS. Only layout choices stay static.
    main = {p.name: p for p in _persistent_fp8_megamoe.params}
    assert "RANK_SLOTS" not in main
    for name in ("COMPACT", "BITMAP_STRIDE", "WHOLE_TOKEN"):
        assert main[name].is_constexpr


@pytest.mark.megamoe
@pytest.mark.megamoe_fp8_hygon
def test_megamoe_fp8_hygon_weights_descriptor_is_frozen():
    from flaggems_vllm.runtime.backend._hygon.mega.megamoe import HygonFP8MegaMoEWeights

    weights = HygonFP8MegaMoEWeights(_storage=())
    with pytest.raises(FrozenInstanceError):
        weights._storage = ()


@pytest.mark.megamoe
@pytest.mark.megamoe_fp8_hygon
def test_megamoe_fp8_hygon_scopes_use_buffer_ops():
    import importlib

    mod = importlib.import_module(
        "flaggems_vllm.runtime.backend._hygon.mega.megamoe.megamoe_fp8"
    )

    hcu_knobs = getattr(knobs, "hcu", None)
    if hcu_knobs is None or not hasattr(hcu_knobs, "use_buffer_ops"):
        pytest.skip("requires FlagTree HCU knobs.hcu.use_buffer_ops")

    with hcu_knobs.scope():
        hcu_knobs.use_buffer_ops = True
        assert hcu_knobs.use_buffer_ops is True
        with mod._disable_hcu_buffer_ops():
            assert hcu_knobs.use_buffer_ops is False
        assert hcu_knobs.use_buffer_ops is True

        with pytest.raises(RuntimeError, match="sentinel"):
            with mod._disable_hcu_buffer_ops():
                assert hcu_knobs.use_buffer_ops is False
                raise RuntimeError("sentinel")
        assert hcu_knobs.use_buffer_ops is True


@pytest.mark.megamoe
@pytest.mark.megamoe_fp8_hygon
def test_megamoe_fp8_hygon_raise_if_sync_failed(monkeypatch):
    """raise_if_sync_failed must report self._epoch and raise RuntimeError, not AttributeError."""
    from flaggems_vllm.runtime.backend._hygon.mega.megamoe.megamoe_fp8 import (
        HygonFP8MegaMoEWorkspace,
    )

    monkeypatch.setattr(torch.cuda, "synchronize", lambda _dev=None: None)
    ws = object.__new__(HygonFP8MegaMoEWorkspace)
    ws.device = torch.device("cpu")
    ws._slab = object()
    ws._epoch = torch.tensor([7], dtype=torch.int32)
    ws.sync_status = torch.tensor([0], dtype=torch.int32)

    ws.raise_if_sync_failed()

    ws.sync_status.fill_(1)
    with pytest.raises(RuntimeError, match=r"status=1, epoch=7"):
        ws.raise_if_sync_failed()

    ws._slab = None
    with pytest.raises(RuntimeError, match="closed"):
        ws.raise_if_sync_failed()


def _load_hygon_fp8_mod():
    import importlib

    return importlib.import_module(  # noqa: flaggems_vllm_dispatch
        "flaggems_vllm.runtime.backend._hygon.mega.megamoe.megamoe_fp8"
    )


_CPU_PACKED_WEIGHT_TEMPLATE = None


def _make_test_packed_weights(mod, *, has_shared=True):
    """Create valid MM16 packed weights on CPU with minimal physical RSS."""
    global _CPU_PACKED_WEIGHT_TEMPLATE
    if _CPU_PACKED_WEIGHT_TEMPLATE is None:
        _CPU_PACKED_WEIGHT_TEMPLATE = (
            torch.empty(mod._PACKED_W1_SHAPE, dtype=torch.float8_e4m3fn),
            torch.empty(mod._PACKED_S1_SHAPE, dtype=torch.float32),
            torch.empty(mod._PACKED_W2_SHAPE, dtype=torch.float8_e4m3fn),
            torch.empty(mod._PACKED_S2_SHAPE, dtype=torch.float32),
            torch.empty(mod._SHARED_BASE_BYTES, dtype=torch.uint8),
        )
    w1, s1, w2, s2, sb_base = _CPU_PACKED_WEIGHT_TEMPLATE
    return mod.HygonFP8MegaMoEWeights(
        (w1, s1, w2, s2), _shared_base=(sb_base if has_shared else None)
    )


def _make_fake_ipc_slab(mod, base_addr, pg):
    import ctypes as ct

    slab = object.__new__(mod._HipIpcSlab)
    slab.device = torch.device("cpu")
    slab.group = pg
    slab._group_identity = (pg, True)
    slab.base = ct.c_void_p(base_addr)
    slab._mapped = [ct.c_void_p(base_addr + 0x10)]
    slab.peer_bases = [base_addr, base_addr + 0x10]
    return slab


def _require_native_cpp_ops(mod):
    ext = mod._host.extension()
    if ext is None:
        pytest.skip(
            f"flaggems_vllm._cpp_ops unavailable ({mod._host.last_load_error()})"
        )
    return ext


def _make_fake_host_plan_workspace(
    mod,
    *,
    cap_tokens=1024,
    block_m=64,
    is_bitmap=False,
    has_placement=False,
    has_shared=True,
    ids_dtype=torch.int32,
    output_scale=1.0,
    host_launcher=None,
    prep_fn_addr=0x11110000,
    main_fn_addr=0x22220000,
):
    """Construct a pure-CPU fake workspace with realistic kernel metadata."""
    import types

    ws = mod.HygonFP8MegaMoEWorkspace.__new__(mod.HygonFP8MegaMoEWorkspace)
    ws.tokens = cap_tokens
    ws.rank = 0
    ws.device = torch.device("cpu")
    ws._device_index = 0
    ws._device_is_gfx938 = True
    ws._hidden_shape = (cap_tokens, 5120)
    ws._route_shape = (cap_tokens, 6)
    ws._slab = object()
    ws._route_slab = None
    ws._poisoned = False
    ws._block_m = block_m
    ws._quant_group = 128 if is_bitmap else 384
    ws._ring_slots = 128 if is_bitmap else 256
    ws._mask_words = ((cap_tokens * 6 + 31) // 32) if is_bitmap else 0
    ws._regime_sig = mod.regime_signature(cap_tokens, 256)
    ws._persistent_sync = types.SimpleNamespace(ncta=256)
    ws._output = torch.empty((cap_tokens, 5120), dtype=torch.bfloat16)
    ws._output_orig = ws._output
    ws._output_data_ptr = int(ws._output.data_ptr())
    ws._failed_host_plan_keys = set()
    ws._prepared_weights_class = mod.HygonFP8MegaMoEWeights
    ws._host_launcher = host_launcher
    ws._host_plans = {}
    ws._fast_host_plan = None
    ws._fast_host_plan_tle = None
    ws._valid_rows_mask_bytes = None
    ws._dynamic_launchers = {}
    ws._warmed_tle_requests = {}
    ws._triton_launches = 0
    ws._prewarm_weights_ok = 0
    ws._prewarm_weights_failed = 0
    ws.last_prewarm_error = None

    class _FakeRun:
        def __call__(self, *args, **kwargs):
            return None

    _FakeRun.__module__ = "triton.backends.hcu.driver"
    fake_run = _FakeRun()

    prep_kernel = (
        mod._prepare_bitmap_dispatch if is_bitmap else mod._prepare_routed_dispatch
    )
    n_prep_ptrs = 21 if is_bitmap else 23
    prep_arg_names = tuple(prep_kernel.arg_names)
    prep_sig = {
        name: (
            "*i32"
            if idx < n_prep_ptrs
            else (
                "i32"
                if name in ("ROWS", "CAP_TOKENS", "MAX_BLOCKS", "SH_BASE_CLR")
                else "constexpr"
            )
        )
        for idx, name in enumerate(prep_arg_names)
    }
    main_arg_names = tuple(mod._persistent_fp8_megamoe.arg_names)
    main_sig = {
        name: (
            "*i32"
            if idx < 41
            else ("i32" if name in ("TOKENS", "CAP_TOKENS") else "constexpr")
        )
        for idx, name in enumerate(main_arg_names)
    }

    dummy_t = torch.empty((16,), dtype=torch.int32)
    prep_base_args = (dummy_t,) * (n_prep_ptrs - 4)
    main_base_args = (dummy_t,) * 7 + (ws._output,) + (dummy_t,) * (41 - 5 - 8)

    sh_base_cap = (8 * cap_tokens * 6) // block_m + 48
    max_blocks_cap = sh_base_cap + (cap_tokens + block_m - 1) // block_m
    tle_enabled = mod._tle_set_layout_enabled()
    base_prep_params = {
        "HAS_PLACEMENT": has_placement,
        "ADVANCE_EPOCH": True,
        "ROWS": cap_tokens,
        "CAP_TOKENS": cap_tokens,
        "MAX_BLOCKS": max_blocks_cap,
        "M": block_m,
        "HAS_SHARED": has_shared,
        "USE_TLE_SET_LAYOUT": tle_enabled,
        "PE": 0,
        "RING_SLOTS": ws._ring_slots,
    }
    if is_bitmap:
        base_prep_params.update(TILE_E=16, NCTA=256)
        prep_grid_x = cap_tokens + (384 // 16) * ws._mask_words
    else:
        base_prep_params.update(
            SHARE_PROJECTION=ws._quant_group == 384,
            GROUPS=2304 // ws._quant_group,
            SH_BASE_CLR=sh_base_cap,
        )
        prep_grid_x = cap_tokens + (cap_tokens * 6 + 255) // 256

    base_main_params = {
        "PE": 0,
        "WORLD": 8,
        "WORLD_POW2": 8,
        "NCTA": 256,
        "LIMIT": mod._MAX_SPINS,
        "TOKENS": cap_tokens,
        "CAP_TOKENS": cap_tokens,
        "COMPACT": is_bitmap,
        "BITMAP_STRIDE": triton.next_power_of_2(max(1, ws._mask_words)),
        "WHOLE_TOKEN": cap_tokens >= 256,
        "E": 48,
        "EXPERTS": 384,
        "EPAD": 64,
        "H": 5120,
        "I": 2304,
        "TOP": 6,
        "M": block_m,
        "W1K": 128,
        "W2K": 128,
        "W2N": 128,
        "GROUP": ws._quant_group,
        "COMBINE_WIDTH": ws._regime_sig[5],
        "OUTPUT_SCALE": float(output_scale),
        "RING_SLOTS": ws._ring_slots,
        "HAS_SHARED": has_shared,
    }

    prep_param_tuple = tuple(
        base_prep_params[name] for name in prep_arg_names[n_prep_ptrs:]
    )
    main_param_tuple = tuple(base_main_params[name] for name in main_arg_names[41:])

    class _FakeCompiled:
        def __init__(self, sig, fn_addr, md):
            self.run = fake_run
            self.metadata = md
            self.src = types.SimpleNamespace(signature=sig)
            self.function = fn_addr
            self.packed_metadata = md

        def __getitem__(self, _grid):
            return lambda *a, **kw: None

    def _mk_compiled(sig, fn_addr, warps, shared_bytes):
        md = types.SimpleNamespace(
            warp_size=64,
            num_ctas=1,
            num_warps=warps,
            shared=shared_bytes,
            launch_cooperative_grid=False,
            global_scratch_size=0,
            profile_scratch_size=0,
            tensordesc_meta=None,
            debug_enabled=False,
            debug_launch_hidden_arg=False,
        )
        return _FakeCompiled(sig, fn_addr, md)

    prep_compiled = _mk_compiled(
        prep_sig, prep_fn_addr, 8 if (is_bitmap or has_shared) else 4, 32
    )
    main_compiled = _mk_compiled(main_sig, main_fn_addr, 4, 8192)
    prep_entry = mod._CompiledLauncher(
        runner=lambda *a, **kw: None,
        fast=mod._FastKernelHandle(
            run=fake_run,
            grid_x=prep_grid_x,
            grid_y=1,
            grid_z=1,
            function=prep_fn_addr,
            packed_metadata=prep_compiled.metadata,
        ),
        fixed_args=prep_base_args + prep_param_tuple,
    )
    main_entry = mod._CompiledLauncher(
        runner=lambda *a, **kw: None,
        fast=mod._FastKernelHandle(
            run=fake_run,
            grid_x=256,
            grid_y=1,
            grid_z=1,
            function=main_fn_addr,
            packed_metadata=main_compiled.metadata,
        ),
        fixed_args=main_base_args + main_param_tuple,
    )
    key = (ids_dtype, bool(has_placement), float(output_scale), bool(has_shared))
    ws._persistent_launchers = mod._LauncherCache(
        {
            key: (
                (prep_entry, main_entry),
                (
                    prep_compiled,
                    main_compiled,
                    prep_base_args,
                    main_base_args,
                    prep_kernel,
                    base_prep_params,
                    base_main_params,
                ),
            )
        }
    )
    ws._warmed_tle_requests[key] = tle_enabled
    return ws, key


@pytest.mark.megamoe
@pytest.mark.megamoe_fp8_hygon
def test_megamoe_fp8_hygon_dynamic_regimes_and_cache_reuse(monkeypatch):
    """Regime reps cover 1..1024 and reuse binaries without stale length args."""
    from types import SimpleNamespace

    mod = _load_hygon_fp8_mod()
    reps = mod.regime_representative_tokens()
    assert len(reps) == 11
    assert {mod.regime_signature(t) for t in reps} == {
        mod.regime_signature(t) for t in range(1, 1025)
    }

    monkeypatch.setattr(mod, "_COMPILED_PREP_CACHE", {})
    monkeypatch.setattr(mod, "_COMPILED_MAIN_CACHE", {})
    monkeypatch.setattr(mod, "_COMPILE_COUNTS", {"prep": 0, "main": 0})
    monkeypatch.setattr(
        mod.dist,
        "all_gather_object",
        lambda out, obj, group=None: out.__setitem__(slice(None), [obj] * len(out)),
    )

    class _AlignedTensor:
        def __init__(self, ptr, dtype=torch.bfloat16):
            self._ptr = ptr
            self.dtype = dtype

        def data_ptr(self):
            return self._ptr

    class _FakeCompiled:
        def __init__(self, tag):
            self.tag = tag

        def __getitem__(self, grid):
            return lambda *args, stream=None: (self.tag, grid, stream, args)

    class _FakeJit:
        def __init__(self, tag, arg_names):
            self.tag = tag
            self.arg_names = arg_names
            self.warmups = []

        def warmup(self, *args, grid=None, **kwargs):
            self.warmups.append((grid, dict(kwargs)))
            return _FakeCompiled(f"{self.tag}-{len(self.warmups)}")

    fake_prep = _FakeJit(
        "prep",
        [
            "h",
            "ids",
            "w",
            "p",
            "tail",
            "HAS_PLACEMENT",
            "ADVANCE_EPOCH",
            "ROWS",
            "CAP_TOKENS",
            "PE",
            "MAX_BLOCKS",
            "RING_SLOTS",
            "M",
            "HAS_SHARED",
            "SHARE_PROJECTION",
            "GROUPS",
            "SH_BASE_CLR",
        ],
    )
    fake_main = _FakeJit(
        "main",
        [
            "w1",
            "s1",
            "w2",
            "s2",
            "shared_base",
            "tail",
            "PE",
            "WORLD",
            "WORLD_POW2",
            "NCTA",
            "LIMIT",
            "TOKENS",
            "CAP_TOKENS",
            "COMPACT",
            "BITMAP_STRIDE",
            "WHOLE_TOKEN",
            "E",
            "EXPERTS",
            "EPAD",
            "H",
            "I",
            "TOP",
            "M",
            "W1K",
            "W2K",
            "W2N",
            "GROUP",
            "COMBINE_WIDTH",
            "OUTPUT_SCALE",
            "RING_SLOTS",
            "HAS_SHARED",
        ],
    )
    monkeypatch.setattr(mod, "_prepare_routed_dispatch", fake_prep)
    monkeypatch.setattr(mod, "_persistent_fp8_megamoe", fake_main)

    def _make_ws(tokens):
        ws = mod.HygonFP8MegaMoEWorkspace.__new__(mod.HygonFP8MegaMoEWorkspace)
        ws.tokens = tokens
        ws.rank = 0
        ws.device = torch.device("cpu")
        ws._device_index = 0
        ws._mask_words = 0
        ws._block_m = 64
        ws._quant_group = 384
        ws._ring_slots = 128
        ws._slab = SimpleNamespace(group="g")
        ws._persistent_sync = SimpleNamespace(ncta=256)
        ws._block_input_ready = SimpleNamespace(numel=lambda: (48 * tokens) // 64 + 48)
        ws._persistent_launchers = {}
        return ws

    args_prep = (
        _AlignedTensor(0x100, torch.bfloat16),
        _AlignedTensor(0x200, torch.int32),
        _AlignedTensor(0x300, torch.float32),
        _AlignedTensor(0x400, torch.int32),
        _AlignedTensor(0x500, torch.int32),
    )
    args_main = tuple(_AlignedTensor(0x1000 + 0x100 * i) for i in range(6))
    key = (torch.int32, False, 1.0, True)

    ws256, ws365 = _make_ws(256), _make_ws(365)
    assert not ws256.is_warmed(torch.int32, False, 1.0, has_shared=True)
    ws256._warmup_persistent(key, args_prep, args_main)
    ws365._warmup_persistent(key, args_prep, args_main)
    assert ws256.is_warmed(torch.int32, False, 1.0, has_shared=True)
    assert ws365.is_warmed(torch.int32, False, 1.0, has_shared=True)
    assert mod.get_compile_counts() == {"prep": 1, "main": 1}
    assert fake_main.warmups[0][1]["waves_per_eu"] == 2
    assert "sanitize_overflow" not in fake_main.warmups[0][1]

    ((p256_run, _, p256_fix), (_, _, m256_fix)), meta256 = ws256._persistent_launchers[
        key
    ]
    ((p365_run, _, p365_fix), (_, _, m365_fix)), meta365 = ws365._persistent_launchers[
        key
    ]
    assert meta256[0] is meta365[0] and meta256[1] is meta365[1]
    _, grid256, _, _ = p256_run(stream=0)
    _, grid365, _, _ = p365_run(stream=0)
    assert grid256 == (256 + triton.cdiv(256 * 6, 256), 1, 1)
    assert grid365 == (365 + triton.cdiv(365 * 6, 256), 1, 1)
    rows_idx = (len(args_prep) - 4) + fake_prep.arg_names.index("ROWS") - len(args_prep)
    cap_p_idx = (
        (len(args_prep) - 4) + fake_prep.arg_names.index("CAP_TOKENS") - len(args_prep)
    )
    tok_idx = (
        (len(args_main) - 5) + fake_main.arg_names.index("TOKENS") - len(args_main)
    )
    cap_m_idx = (
        (len(args_main) - 5) + fake_main.arg_names.index("CAP_TOKENS") - len(args_main)
    )
    assert p256_fix[rows_idx] == 256 and p256_fix[cap_p_idx] == 256
    assert p365_fix[rows_idx] == 365 and p365_fix[cap_p_idx] == 365
    assert m256_fix[tok_idx] == 256 and m256_fix[cap_m_idx] == 256
    assert m365_fix[tok_idx] == 365 and m365_fix[cap_m_idx] == 365

    (dyn_p_run, _, dyn_p_fix), (_, _, dyn_m_fix) = ws365._bind_dynamic_launchers(
        key, ws365._persistent_launchers[key], 300
    )
    assert mod.get_compile_counts() == {"prep": 1, "main": 1}
    assert dyn_p_run(stream=0)[1] == (300 + triton.cdiv(300 * 6, 256), 1, 1)
    assert dyn_p_fix[rows_idx] == 300 and dyn_p_fix[cap_p_idx] == 365
    assert dyn_m_fix[tok_idx] == 300 and dyn_m_fix[cap_m_idx] == 365


@pytest.mark.megamoe
@pytest.mark.megamoe_fp8_hygon
def test_megamoe_fp8_hygon_weights_and_shared_packing_contracts():
    """Verify zero-concat shared_base append, immutability, and in-place alias guards."""
    if not hasattr(torch, "float8_e4m3fn"):
        pytest.skip("float8_e4m3fn not supported")
    mod = _load_hygon_fp8_mod()
    ws = mod.HygonFP8MegaMoEWorkspace.__new__(mod.HygonFP8MegaMoEWorkspace)
    ws._slab = object()
    ws.device = torch.device("cpu")
    ws._prepared_weights_class = mod.HygonFP8MegaMoEWeights
    ws._prepared_w1_k = 128

    # 1. Zero-concat append_shared_expert_to_packed_weights preserves routed storage.
    pw_routed = _make_test_packed_weights(mod, has_shared=False)
    g = torch.Generator(device="cpu").manual_seed(2026)
    h, i_dim = mod._HIDDEN, mod._INTERMEDIATE
    sh_w1_u8 = torch.randint(0, 127, (2 * i_dim, h), dtype=torch.uint8, generator=g)
    sh_s1 = torch.rand(2 * i_dim, generator=g) * 0.02 + 0.01
    sh_w2_u8 = torch.randint(0, 127, (h, i_dim), dtype=torch.uint8, generator=g)
    sh_s2 = torch.rand(h, generator=g) * 0.02 + 0.01

    pw_appended = ws.append_shared_expert_to_packed_weights(
        pw_routed,
        sh_w1_u8.view(torch.float8_e4m3fn),
        sh_s1,
        sh_w2_u8.view(torch.float8_e4m3fn),
        sh_s2,
    )
    assert pw_appended.has_shared and not pw_routed.has_shared
    for a, b in zip(pw_routed._storage, pw_appended._storage):
        assert a is b and a.data_ptr() == b.data_ptr()
    sb = pw_appended._shared_base
    assert sb.dtype is torch.uint8 and sb.numel() == mod._SHARED_BASE_BYTES
    ref_w1 = (
        sh_w1_u8.reshape(2, (2 * i_dim) // 256, 2, 4, 16, h // 128, 2, 2, 2, 2, 8)
        .permute(1, 5, 0, 2, 6, 3, 7, 8, 4, 9, 10)
        .contiguous()
        .view(-1)
    )
    ref_w2 = (
        sh_w2_u8.reshape(h // 128, 2, 4, 16, i_dim // 128, 2, 2, 2, 2, 8)
        .permute(0, 4, 1, 5, 2, 6, 7, 3, 8, 9)
        .contiguous()
        .view(-1)
    )
    assert torch.equal(sb[: mod._SHARED_W1_BYTES], ref_w1)
    assert torch.equal(sb[mod._SHARED_W2_OFF : mod._SHARED_S1_OFF], ref_w2)
    assert torch.equal(
        sb[mod._SHARED_S1_OFF : mod._SHARED_S2_OFF].view(torch.float32), sh_s1
    )
    assert torch.equal(
        sb[mod._SHARED_S2_OFF : mod._SHARED_BASE_BYTES].view(torch.float32), sh_s2
    )

    # 2. Packed weights reject mutation.
    with pytest.raises((AttributeError, TypeError)):
        pw_appended._storage = ()

    # 3. prepare_weights_in_place rejects double-packing (including view/detach aliases)
    #    and rejects overlapping weight/scale storages before mutating memory.
    ws._validate_raw_weights = lambda *_a, **_kw: None
    w1_marked = torch.zeros(1, dtype=torch.float8_e4m3fn).expand(48, 4608, 5120)
    w2_sep = torch.zeros(1, dtype=torch.float8_e4m3fn).expand(48, 5120, 2304)
    s1_sep = torch.zeros(1, dtype=torch.float32).expand(48, 4608)
    s2_sep = torch.zeros(1, dtype=torch.float32).expand(48, 5120)
    mod._mark_storage_packed_in_place(w1_marked)
    with pytest.raises(RuntimeError, match="already packed in place"):
        ws.prepare_weights_in_place(w1_marked.detach(), s1_sep, w2_sep, s2_sep)

    base = torch.zeros(1024, dtype=torch.uint8)
    w1_alias = base[:1].view(torch.float8_e4m3fn).expand(48, 4608, 5120)
    w2_alias = base[:1].view(torch.float8_e4m3fn).expand(48, 5120, 2304)
    s1_alias = base[:4].view(torch.float32).expand(48, 4608)
    with pytest.raises(ValueError, match="must not alias each other"):
        ws.prepare_weights_in_place(w1_alias, s1_sep, w2_alias, s2_sep)
    with pytest.raises(ValueError, match="must not alias each other"):
        ws.prepare_weights_in_place(w1_alias, s1_alias, w2_sep, s2_sep)


@pytest.mark.megamoe
@pytest.mark.megamoe_fp8_hygon
def test_megamoe_fp8_hygon_tle_is_tle_supported_gate(monkeypatch):
    """Verify TLE capability detection honors tle.is_tle_supported('gpu.set_layout')."""
    import types

    mod = _load_hygon_fp8_mod()
    fake_lang = types.SimpleNamespace(
        gpu=types.SimpleNamespace(
            set_layout=object(),
            BlockEncoding=object(),
            SlicedEncoding=object(),
        )
    )
    seen_queries = []

    def _supported(name):
        seen_queries.append(name)
        return True

    monkeypatch.setattr(mod, "tle", fake_lang)
    monkeypatch.setattr(
        mod, "tle_api", types.SimpleNamespace(is_tle_supported=_supported)
    )
    assert mod._detect_tle_set_layout_support() is True
    assert seen_queries == ["gpu.set_layout"]

    monkeypatch.setattr(
        mod,
        "tle_api",
        types.SimpleNamespace(is_tle_supported=lambda _name: False),
    )
    assert mod._detect_tle_set_layout_support() is False

    def _boom(_name):
        raise RuntimeError("backend query failed")

    monkeypatch.setattr(mod, "tle_api", types.SimpleNamespace(is_tle_supported=_boom))
    assert mod._detect_tle_set_layout_support() is False


@pytest.mark.megamoe
@pytest.mark.megamoe_fp8_hygon
def test_megamoe_fp8_hygon_tle_set_layout_env_toggle_and_fallback(monkeypatch):
    """Verify TLE env parsing, ON->OFF->ON workspace invalidation, and compile fallback."""
    import types

    mod = _load_hygon_fp8_mod()
    monkeypatch.setattr(mod, "_HAS_TLE_SET_LAYOUT_HOST", True)
    monkeypatch.delenv("FLAGGEMS_MEGAMOE_ENABLE_TLE_SET_LAYOUT", raising=False)
    assert mod._tle_set_layout_enabled() is True
    for val in ("0", "false", "no", "off"):
        monkeypatch.setenv("FLAGGEMS_MEGAMOE_ENABLE_TLE_SET_LAYOUT", val)
        assert mod._tle_set_layout_enabled() is False
    for val in ("1", "true", "YES", "on"):
        monkeypatch.setenv("FLAGGEMS_MEGAMOE_ENABLE_TLE_SET_LAYOUT", val)
        assert mod._tle_set_layout_enabled() is True
    mod._WARNED_BAD_TLE_ENV.clear()
    monkeypatch.setenv("FLAGGEMS_MEGAMOE_ENABLE_TLE_SET_LAYOUT", "maybe")
    with pytest.warns(UserWarning, match="Unrecognized"):
        assert mod._tle_set_layout_enabled() is True
    monkeypatch.setattr(mod, "_HAS_TLE_SET_LAYOUT_HOST", False)
    assert mod._tle_set_layout_enabled() is False

    monkeypatch.setattr(mod, "_HAS_TLE_SET_LAYOUT_HOST", True)
    monkeypatch.setattr(mod, "_COMPILED_PREP_CACHE", {})
    monkeypatch.setattr(mod, "_COMPILED_MAIN_CACHE", {})
    monkeypatch.setattr(mod, "_COMPILE_COUNTS", {"prep": 0, "main": 0})
    monkeypatch.setattr(
        dist,
        "all_gather_object",
        lambda out, obj, group=None: out.__setitem__(slice(None), [obj] * len(out)),
    )

    class _FakeKernel:
        def __init__(self, arg_names):
            self.arg_names = arg_names
            self.fail_when_tle = False

        def warmup(self, *args, grid, **kw):
            del args, grid
            if self.fail_when_tle and kw.get("USE_TLE_SET_LAYOUT"):
                raise RuntimeError("synthetic TLE lowering failure")
            return types.SimpleNamespace(run=None, metadata=None)

    fake_prep = _FakeKernel(mod._prepare_bitmap_dispatch.arg_names)
    fake_main = _FakeKernel(mod._persistent_fp8_megamoe.arg_names)
    monkeypatch.setattr(mod, "_prepare_bitmap_dispatch", fake_prep)
    monkeypatch.setattr(mod, "_persistent_fp8_megamoe", fake_main)
    monkeypatch.setattr(
        mod,
        "_pack_compiled_launcher",
        lambda compiled, grid, base, params: (
            lambda *a, **k: None,
            None,
            base + params,
        ),
    )

    ws, key = _make_fake_host_plan_workspace(
        mod, cap_tokens=16, block_m=16, is_bitmap=True, has_shared=False
    )
    ws._slab = types.SimpleNamespace(group=None)
    ws._block_input_ready = torch.empty((128,), dtype=torch.int32)
    ws._persistent_launchers = mod._LauncherCache()
    ws._warmed_tle_requests = {}

    dummy_t = torch.empty((16,), dtype=torch.int32)
    args_prep, args_main = (dummy_t,) * 21, (dummy_t,) * 41

    monkeypatch.setenv("FLAGGEMS_MEGAMOE_ENABLE_TLE_SET_LAYOUT", "1")
    ws._warmup_persistent(key, args_prep, args_main)
    assert ws.is_warmed(torch.int32, False, 1.0, False) is True
    assert ws._persistent_launchers[key][1][5]["USE_TLE_SET_LAYOUT"] is True

    monkeypatch.setenv("FLAGGEMS_MEGAMOE_ENABLE_TLE_SET_LAYOUT", "0")
    assert ws.is_warmed(torch.int32, False, 1.0, False) is False
    ws._warmup_persistent(key, args_prep, args_main)
    assert ws._persistent_launchers[key][1][5]["USE_TLE_SET_LAYOUT"] is False

    monkeypatch.setenv("FLAGGEMS_MEGAMOE_ENABLE_TLE_SET_LAYOUT", "1")
    before = mod._COMPILE_COUNTS["prep"]
    ws._warmup_persistent(key, args_prep, args_main)
    assert mod._COMPILE_COUNTS["prep"] == before

    monkeypatch.setattr(mod, "_COMPILED_PREP_CACHE", {})
    fake_prep.fail_when_tle = True
    with pytest.warns(UserWarning, match="falling back to USE_TLE_SET_LAYOUT=False"):
        ws._warmup_persistent(key, args_prep, args_main)
    assert ws._persistent_launchers[key][1][5]["USE_TLE_SET_LAYOUT"] is False


@pytest.mark.megamoe
@pytest.mark.megamoe_fp8_hygon
@pytest.mark.parametrize(
    "mode,expected_substr",
    [
        ("import_error", "ImportError"),
        ("os_error", "OSError"),
        ("wrong_backend", "unexpected _cpp_ops.backend"),
        ("missing_factory", "missing create_megamoe_host_plan"),
        ("abi_mismatch", "HOST_PLAN_ABI_VERSION"),
        ("factory_raises", "ValueError"),
    ],
)
def test_megamoe_fp8_hygon_cpp_preload_failure(monkeypatch, mode, expected_substr):
    """Preload failures must record diagnostics, warn once, and fall back safely to Triton."""
    import builtins
    import types

    mod = _load_hygon_fp8_mod()
    mod._host.clear_cache()
    monkeypatch.setattr(mod, "_WARNED_NO_CPP_OPS", False)
    monkeypatch.setenv("FLAGGEMS_MEGAMOE_CPP_LAUNCH", "1")

    real_import = builtins.__import__
    if mode in ("import_error", "os_error"):
        monkeypatch.delitem(sys.modules, "flaggems_vllm._cpp_ops", raising=False)
        monkeypatch.delattr(sys.modules["flaggems_vllm"], "_cpp_ops", raising=False)

        def _failing_import(name, globals=None, locals=None, fromlist=(), level=0):
            if name == "flaggems_vllm" and fromlist and "_cpp_ops" in fromlist:
                if mode == "import_error":
                    raise ImportError("no _cpp_ops")
                raise OSError("libtriton_jit.so missing")
            return real_import(name, globals, locals, fromlist, level)

        monkeypatch.setattr(builtins, "__import__", _failing_import)
        with pytest.warns(UserWarning, match=expected_substr):
            assert mod._load_host_launcher() is None
        assert expected_substr in (mod._host.last_load_error() or "")
        assert mod._load_host_launcher() is None  # Warn only once.
    elif mode in ("wrong_backend", "missing_factory", "abi_mismatch"):
        if mode == "wrong_backend":
            fake_mod = types.SimpleNamespace(
                backend="CUDA", create_megamoe_host_plan=lambda *a: None
            )
        elif mode == "missing_factory":
            fake_mod = types.SimpleNamespace(backend="HCU")
        else:
            fake_mod = types.SimpleNamespace(
                backend="HCU",
                HOST_PLAN_ABI_VERSION=1,
                create_megamoe_host_plan=lambda *_a: None,
            )
        monkeypatch.setitem(sys.modules, "flaggems_vllm._cpp_ops", fake_mod)
        monkeypatch.setattr(
            sys.modules["flaggems_vllm"], "_cpp_ops", fake_mod, raising=False
        )
        with pytest.warns(UserWarning, match=expected_substr):
            assert mod._load_host_launcher() is None
        assert expected_substr in (mod._host.last_load_error() or "")
    else:

        def _boom(*_a):
            raise ValueError("synthetic create_megamoe_host_plan error")

        fake_mod = types.SimpleNamespace(
            backend="HCU",
            HOST_PLAN_ABI_VERSION=mod._host.HOST_PLAN_ABI_VERSION,
            create_megamoe_host_plan=_boom,
        )
        ws, key = _make_fake_host_plan_workspace(
            mod,
            cap_tokens=16,
            block_m=16,
            is_bitmap=True,
            has_shared=False,
            host_launcher=fake_mod,
        )
        with pytest.warns(UserWarning, match=expected_substr):
            assert ws._build_host_plan(key) is None
        assert ws._fast_host_plan is None

    mod._host.clear_cache()


@pytest.mark.megamoe
@pytest.mark.megamoe_fp8_hygon
def test_megamoe_fp8_hygon_cpp_launch_default_on_and_opt_out(monkeypatch):
    """C++ Eager host launcher defaults to ON when installed and opts out via =0."""
    mod = _load_hygon_fp8_mod()
    monkeypatch.delenv("FLAGGEMS_MEGAMOE_CPP_LAUNCH", raising=False)
    assert mod._host.is_enabled() is True
    monkeypatch.setenv("FLAGGEMS_MEGAMOE_CPP_LAUNCH", "1")
    assert mod._host.is_enabled() is True
    monkeypatch.setenv("FLAGGEMS_MEGAMOE_CPP_LAUNCH", "0")
    assert mod._host.is_enabled() is False

    ws, _ = _make_fake_host_plan_workspace(
        mod, cap_tokens=16, block_m=16, is_bitmap=True, has_shared=False
    )
    load_calls = []
    monkeypatch.setattr(mod, "_load_host_launcher", lambda: load_calls.append(1))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    assert ws.prewarm_host_plans() == 0
    assert load_calls == []


@pytest.mark.megamoe
@pytest.mark.megamoe_fp8_hygon
def test_megamoe_fp8_hygon_host_plan_exhaustive_1_to_1024_dynamic_t_parity():
    """Every T in 1..1024 across all 11 regimes must match _bind_dynamic_launchers()."""
    import struct

    mod = _load_hygon_fp8_mod()
    ext = _require_native_cpp_ops(mod)
    by_regime: dict[tuple, list[int]] = {}
    for t in range(1, 1025):
        by_regime.setdefault(mod.regime_signature(t, 256), []).append(t)
    assert len(by_regime) == len(mod.regime_representative_tokens(1024, 256)) == 11

    w_sh = _make_test_packed_weights(mod, has_shared=True)
    checked = 0
    for sig, ts in by_regime.items():
        cap = max(ts)
        is_bitmap, _bstride, _whole, block_m, _qg, _cw, _rs = sig
        ws, key = _make_fake_host_plan_workspace(
            mod,
            cap_tokens=cap,
            block_m=block_m,
            is_bitmap=is_bitmap,
            has_shared=True,
            ids_dtype=torch.int32,
            output_scale=1.0,
            host_launcher=ext,
        )
        plan = ws._build_host_plan(key)
        assert plan is not None
        entry = ws._persistent_launchers[key]
        prep_kernel = entry[1][4]
        n_prep_ptrs = 21 if is_bitmap else 23
        prep_param_names = tuple(prep_kernel.arg_names[n_prep_ptrs:])
        main_param_names = tuple(mod._persistent_fp8_megamoe.arg_names[41:])
        prep_sig = entry[1][0].src.signature
        main_sig = entry[1][1].src.signature

        prep_word_idx = {}
        w_idx = 6 + n_prep_ptrs
        for name in prep_param_names:
            if prep_sig[name] != "constexpr":
                prep_word_idx[name] = w_idx
                w_idx += 1
        main_word_idx = {}
        w_idx = 6 + 41
        for name in main_param_names:
            if main_sig[name] != "constexpr":
                main_word_idx[name] = w_idx
                w_idx += 1

        for t in ts:
            py_prep, py_main = ws._bind_dynamic_launchers(key, entry, t)
            py_prep_scalars = dict(
                zip(prep_param_names, py_prep.fixed_args[n_prep_ptrs - 4 :])
            )
            py_main_scalars = dict(zip(main_param_names, py_main.fixed_args[41 - 5 :]))

            res = plan.pack_for_test(
                torch.empty((t, 5120), dtype=torch.bfloat16),
                torch.zeros((t, 6), dtype=torch.int32),
                torch.ones((t, 6), dtype=torch.float32),
                w_sh,
                None,
                1.0,
            )
            assert res is not None, f"HostPlan rejected valid T={t} in cap={cap}"
            cpp_pgx, p_bytes, cpp_mgx, m_bytes, out = res
            p_words = struct.unpack(f"<{len(p_bytes) // 8}Q", p_bytes)
            m_words = struct.unpack(f"<{len(m_bytes) // 8}Q", m_bytes)

            assert cpp_pgx == py_prep.fast.grid_x
            assert cpp_mgx == py_main.fast.grid_x == 256
            for name, idx in prep_word_idx.items():
                assert p_words[idx] == py_prep_scalars[name]
            for name, idx in main_word_idx.items():
                assert m_words[idx] == py_main_scalars[name]
            assert out.shape == (t, 5120)
            checked += 1

        for bad_t in (min(ts) - 1, cap + 1):
            if 1 <= bad_t <= 1024:
                assert (
                    plan.pack_for_test(
                        torch.empty((bad_t, 5120), dtype=torch.bfloat16),
                        torch.zeros((bad_t, 6), dtype=torch.int32),
                        torch.ones((bad_t, 6), dtype=torch.float32),
                        w_sh,
                        None,
                        1.0,
                    )
                    is None
                )
    assert checked == 1024


@pytest.mark.megamoe
@pytest.mark.megamoe_fp8_hygon
def test_megamoe_fp8_hygon_host_plan_contracts_and_guards(monkeypatch):
    """Verify FlagPrism debug rejection, capture/hook fallback, output guard, telemetry, and poison."""
    import types

    mod = _load_hygon_fp8_mod()
    ws, key = _make_fake_host_plan_workspace(
        mod, cap_tokens=16, block_m=16, is_bitmap=True, has_shared=False
    )
    w = _make_test_packed_weights(mod, has_shared=False)
    h = torch.empty((16, 5120), dtype=torch.bfloat16)
    ids = torch.zeros((16, 6), dtype=torch.int32)
    mix = torch.ones((16, 6), dtype=torch.float32)

    # 1. FlagPrism debug metadata must prevent _host_plan() construction.
    entry = ws._persistent_launchers[key]
    for flag_name in ("debug_enabled", "debug_launch_hidden_arg"):
        setattr(entry[1][0].metadata, flag_name, True)
        assert mod._host_plan(entry[1][0], entry[0][0], 4) is None
        setattr(entry[1][0].metadata, flag_name, False)

    # 2. Capture, opaque runtime hook, and kernel pre_run_hook bypass C++ plan cleanly.
    plan_calls, triton_runs = [], []

    class _FakePlan:
        def __init__(self):
            self.poisoned = False

        def prewarm_weights(self, _w):
            return True

        def launch_live(self, *_a):
            plan_calls.append(1)
            return ws._output

        def stats(self):
            return (len(plan_calls), 0, 0, 0)

        def reset_stats(self):
            plan_calls.clear()

    fake_plan = _FakePlan()
    ws._host_launcher = types.SimpleNamespace(
        create_megamoe_host_plan=lambda *_a: fake_plan
    )
    monkeypatch.setattr(mod._host, "is_enabled", lambda: True)
    monkeypatch.setattr(ws, "_run", lambda *a, **kw: triton_runs.append(1))
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    assert ws.prewarm_host_plans(w, ids_dtype=torch.int32) == 1
    assert ws.host_launch_stats()["prewarm_weights_ok"] == 1
    assert mod.megamoe_fp8(h, ids, mix, w, ws) is ws._output
    assert len(plan_calls) == 1 and len(triton_runs) == 0

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    assert mod.megamoe_fp8(h, ids, mix, w, ws) is ws._output
    assert len(plan_calls) == 1 and len(triton_runs) == 1

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    fake_rt = types.SimpleNamespace(
        debug=False, launch_enter_hook=object(), launch_exit_hook=None
    )
    monkeypatch.setattr(
        mod._host.triton,
        "knobs",
        types.SimpleNamespace(runtime=fake_rt, compilation=None),
    )
    assert mod.megamoe_fp8(h, ids, mix, w, ws) is ws._output
    assert len(plan_calls) == 1 and len(triton_runs) == 2

    fake_rt.launch_enter_hook = None
    monkeypatch.setattr(
        mod._prepare_bitmap_dispatch, "pre_run_hooks", [lambda *_a: None], raising=False
    )
    assert mod.megamoe_fp8(h, ids, mix, w, ws) is ws._output
    assert len(plan_calls) == 1 and len(triton_runs) == 3
    monkeypatch.setattr(
        mod._prepare_bitmap_dispatch, "pre_run_hooks", [], raising=False
    )

    # 3. Tampered workspace._output must raise before any C++ build or Triton launch.
    orig_out = ws._output
    ws._output = torch.empty_like(orig_out)
    with pytest.raises(RuntimeError, match="output buffer"):
        ws.prewarm_host_plans(w, ids_dtype=torch.int32)
    ws._fast_host_plan = None
    with pytest.raises(RuntimeError, match="output buffer"):
        mod.megamoe_fp8(h, ids, mix, w, ws)
    assert len(plan_calls) == 1 and len(triton_runs) == 3
    ws._output = orig_out
    ws._fast_host_plan = fake_plan

    # 4. C++ launch failure poisons workspace and blocks subsequent reuse.
    def _fail_launch(*_a):
        fake_plan.poisoned = True
        raise RuntimeError("MegaMoE main launch failed; workspace is now poisoned")

    fake_plan.launch_live = _fail_launch
    with pytest.raises(RuntimeError, match="poisoned"):
        mod.megamoe_fp8(h, ids, mix, w, ws)
    assert ws._poisoned is True and len(triton_runs) == 3
    with pytest.raises(RuntimeError, match="poisoned"):
        mod.megamoe_fp8(h, ids, mix, w, ws)


@pytest.mark.megamoe
@pytest.mark.megamoe_fp8_hygon
def test_megamoe_fp8_hygon_real_hooks_contract_and_no_orig_globals(monkeypatch):
    """Verify real Triton CompiledKernel.__getitem__, HookChain, and JIT pre_run_hooks."""
    import types

    import triton.compiler.compiler as tc

    mod = _load_hygon_fp8_mod()
    for dead_name in ("_ORIG_HAS_HOOKS", "_ORIG_GET_STREAM", "_ORIG_IS_CAPTURING"):
        assert not hasattr(mod, dead_name)

    ws, key = _make_fake_host_plan_workspace(
        mod, cap_tokens=16, block_m=16, is_bitmap=True, has_shared=False
    )
    w = _make_test_packed_weights(mod, has_shared=False)
    h = torch.empty((16, 5120), dtype=torch.bfloat16)
    ids = torch.zeros((16, 6), dtype=torch.int32)
    mix = torch.ones((16, 6), dtype=torch.float32)

    trace = []

    def _make_real_compiled_kernel(tag):
        ck = object.__new__(tc.CompiledKernel)
        ck.name = tag
        ck.module = object()
        ck.function = 0x1234
        ck.packed_metadata = (4, 1, 0)
        ck.metadata = types.SimpleNamespace(shared=0)
        ck.src = types.SimpleNamespace(
            fn=types.SimpleNamespace(launch_metadata=None, arg_names=())
        )

        def _launcher_abi(
            gx, gy, gz, stream, fn, meta, launch_md, enter_hook, exit_hook, *args
        ):
            del gx, gy, gz, stream, fn, meta, args
            if enter_hook is not None:
                enter_hook(launch_md)
            trace.append((tag, "run"))
            if exit_hook is not None:
                exit_hook(launch_md)

        ck._run = _launcher_abi
        return ck

    prep_entry = mod._pack_compiled_launcher(
        _make_real_compiled_kernel("prep"), (16, 1, 1), (), ()
    )
    main_entry = mod._pack_compiled_launcher(
        _make_real_compiled_kernel("main"), (256, 1, 1), (), ()
    )
    ws._persistent_launchers[key] = ((prep_entry, main_entry), None)

    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(mod, "_current_raw_stream", lambda _d, _i: 0x1000)

    with triton.knobs.runtime.scope():
        triton.knobs.runtime.launch_enter_hook.add(
            lambda md: trace.append((md.get()["name"], "enter"))
        )
        triton.knobs.runtime.launch_exit_hook.add(
            lambda md: trace.append((md.get()["name"], "exit"))
        )
        monkeypatch.setattr(
            mod._prepare_bitmap_dispatch,
            "pre_run_hooks",
            [lambda *_a, **_kw: trace.append(("prep", "pre_run"))],
            raising=False,
        )
        monkeypatch.setattr(
            mod._persistent_fp8_megamoe,
            "pre_run_hooks",
            [lambda *_a, **_kw: trace.append(("main", "pre_run"))],
            raising=False,
        )
        assert mod._host.hooks_clear(mod._MEGAMOE_JIT_ENTRIES) is False
        assert mod.megamoe_fp8(h, ids, mix, w, ws) is ws._output
        assert trace == [
            ("prep", "pre_run"),
            ("prep", "enter"),
            ("prep", "run"),
            ("prep", "exit"),
            ("main", "pre_run"),
            ("main", "enter"),
            ("main", "run"),
            ("main", "exit"),
        ]

        def _boom_exit(md):
            if md.get()["name"] == "main":
                raise ValueError("real exit hook failure")

        triton.knobs.runtime.launch_exit_hook.add(_boom_exit)
        with pytest.raises(ValueError, match="real exit hook failure"):
            mod.megamoe_fp8(h, ids, mix, w, ws)
        assert ws._poisoned is True


@pytest.mark.megamoe
@pytest.mark.megamoe_fp8_hygon
def test_megamoe_fp8_hygon_init_geometry_and_ipc_version(monkeypatch):
    """EP8 workspace construction must fail collectively when rank capacities differ."""
    import types

    mod = _load_hygon_fp8_mod()
    assert mod._IPC_LAYOUT_VERSION == 2

    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda _g=None: 8)
    monkeypatch.setattr(dist, "get_rank", lambda _g=None: 0)
    monkeypatch.setattr(torch.version, "hip", "6.0", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _d: types.SimpleNamespace(gcnArchName="gfx938:sramecc+"),
    )

    def _fake_gather(out, local_obj, group=None):
        del group
        for i in range(len(out)):
            out[i] = (
                local_obj
                if i != 3
                else (None, (mod._IPC_LAYOUT_VERSION, 32, True, 16, 8, 256))
            )

    monkeypatch.setattr(dist, "all_gather_object", _fake_gather)
    with pytest.raises(ValueError, match="identical geometry"):
        mod.HygonFP8MegaMoEWorkspace(16)


@pytest.mark.megamoe
@pytest.mark.megamoe_fp8_hygon
def test_megamoe_fp8_hygon_close_sync_before_clear_ordering(monkeypatch):
    """Verify 3-phase close() ordering, sync-before-clear, and safe abort paths."""
    import contextlib
    import types

    mod = _load_hygon_fp8_mod()
    pg = object()
    active_pg = [pg]
    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda _g=None: 8)
    monkeypatch.setattr(
        mod, "_resolve_ep8_group_identity", lambda _g: (active_pg[0], True)
    )
    monkeypatch.setattr(torch.cuda, "device", lambda _d: contextlib.nullcontext())

    def _make_sync(base_addr, trace):
        sync = object.__new__(mod._PersistentSyncState)
        sync._slab = _make_fake_ipc_slab(mod, base_addr, pg)
        sync.flags = torch.zeros(4, dtype=torch.int32)
        sync.flag_peers = torch.zeros(8, dtype=torch.int64)
        sync.token_arrived = torch.zeros(4, dtype=torch.int32)
        sync.token_arrived_peers = torch.zeros(8, dtype=torch.int64)
        sync.released = torch.zeros(4, dtype=torch.int32)
        sync.rank_released = torch.zeros(1, dtype=torch.int32)
        orig_clear = sync._clear_views

        def _traced_clear():
            trace.append("sync_clear_views")
            orig_clear()

        sync._clear_views = _traced_clear
        return sync

    def _make_ws(base_addr, trace):
        ws, key = _make_fake_host_plan_workspace(
            mod, cap_tokens=16, block_m=16, is_bitmap=True, has_shared=False
        )
        ws._group_identity = (pg, True)
        ws._slab = _make_fake_ipc_slab(mod, base_addr, pg)
        ws._route_slab = _make_fake_ipc_slab(mod, base_addr + 0x1000, pg)
        ws._persistent_sync = _make_sync(base_addr + 0x2000, trace)
        ws._partials = torch.zeros(4, dtype=torch.bfloat16)
        ws._staging = (torch.zeros(4, dtype=torch.int64),)
        ws._peers = (torch.zeros(8, dtype=torch.int64),)
        ws._output_orig = ws._output
        ws._host_plans[key] = types.SimpleNamespace(marker="live")
        return ws, key

    # 1. Normal close: synchronize -> Phase 1 consensus -> _clear_views -> unmap -> hipFree.
    trace = []
    ws, key = _make_ws(0x1000, trace)
    phase = {"n": 0}

    def _sync_ok(_d=None):
        trace.append("cuda_synchronize")
        assert (
            ws._persistent_sync is not None
            and ws._persistent_sync.flag_peers is not None
        )
        assert (
            ws._slab is not None
            and key in ws._host_plans
            and ws._output_orig is not None
        )

    def _gather_ok(out, local_obj, group=None):
        del group
        phase["n"] += 1
        trace.append(f"gather_p{phase['n']}")
        if phase["n"] == 1:
            assert ws._persistent_sync is not None and key in ws._host_plans
        for i in range(len(out)):
            out[i] = local_obj

    monkeypatch.setattr(torch.cuda, "synchronize", _sync_ok)
    monkeypatch.setattr(dist, "all_gather_object", _gather_ok)
    monkeypatch.setattr(mod, "_hip_call", lambda name, *_a: trace.append(name))

    ws.close()
    assert ws._slab is None and ws._route_slab is None and ws._persistent_sync is None
    assert len(ws._persistent_launchers) == 0 and len(ws._host_plans) == 0
    assert trace.index("cuda_synchronize") < trace.index("gather_p1")
    assert trace.index("gather_p1") < trace.index("sync_clear_views")
    assert trace.index("sync_clear_views") < trace.index("hipIpcCloseMemHandle")
    assert trace.index("hipIpcCloseMemHandle") < trace.index("hipFree")

    # 2. Phase 1 synchronize failure: 0 unmap, 0 hipFree, poisoned, retains non-IPC refs.
    trace_p1 = []
    ws_p1, _ = _make_ws(0x4000, trace_p1)
    flag_ref = ws_p1._persistent_sync.flag_peers
    rel_ref = ws_p1._persistent_sync.released
    out_ref = ws_p1._output
    monkeypatch.setattr(
        torch.cuda,
        "synchronize",
        lambda _d=None: (_ for _ in ()).throw(RuntimeError("synthetic sync fail")),
    )
    monkeypatch.setattr(
        dist,
        "all_gather_object",
        lambda out, obj, group=None: out.__setitem__(slice(None), [obj] * len(out)),
    )
    monkeypatch.setattr(mod, "_hip_call", lambda name, *_a: trace_p1.append(name))
    with pytest.warns(UserWarning, match="Phase 1 synchronize failed"):
        with pytest.raises(RuntimeError, match="Phase 1 synchronize failed"):
            ws_p1.close()
    assert (
        ws_p1._poisoned is True
        and ws_p1._slab is None
        and ws_p1._persistent_sync is None
    )
    assert all(ev not in ("hipIpcCloseMemHandle", "hipFree") for ev in trace_p1)
    abandoned_ids = {id(t) for t in ws_p1._abandoned_device_refs}
    assert {id(flag_ref), id(rel_ref), id(out_ref)} <= abandoned_ids

    # 3. Phase 2 unmap failure -> 0 hipFree, poisoned.
    trace_p2 = []
    ws_p2, _ = _make_ws(0x8000, trace_p2)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda _d=None: None)

    def _fail_unmap(name, *_a):
        trace_p2.append(name)
        if name == "hipIpcCloseMemHandle":
            raise RuntimeError("synthetic unmap fail")

    monkeypatch.setattr(mod, "_hip_call", _fail_unmap)
    with pytest.warns(UserWarning, match="Phase 2 hipIpcCloseMemHandle failed"):
        with pytest.raises(RuntimeError, match="Phase 2 remote IPC unmap failed"):
            ws_p2.close()
    assert ws_p2._poisoned is True and ws_p2._slab is None
    assert "hipFree" not in trace_p2

    # 4. Replaced ProcessGroup and force_local_abort -> 0 IPC calls, 0 hipFree.
    trace_pg = []
    ws_pg, _ = _make_ws(0xC000, trace_pg)
    monkeypatch.setattr(mod, "_hip_call", lambda name, *_a: trace_pg.append(name))
    active_pg[0] = object()
    with pytest.warns(UserWarning, match="no longer active or was replaced"):
        with pytest.raises(RuntimeError, match="no longer active or was replaced"):
            ws_pg.close()
    assert ws_pg._poisoned is True and ws_pg._slab is None
    assert all(ev not in ("hipIpcCloseMemHandle", "hipFree") for ev in trace_pg)
    assert len(ws_pg._abandoned_device_refs) > 0
    active_pg[0] = pg

    trace_abort = []
    ws_abort, _ = _make_ws(0x10000, trace_abort)
    with pytest.warns(UserWarning, match="Force-aborting"):
        ws_abort.close(force_local_abort=True)
    assert ws_abort._poisoned is True and ws_abort._slab is None
    assert all(ev not in ("hipIpcCloseMemHandle", "hipFree") for ev in trace_abort)

    # 5. Standalone _PersistentSyncState.close() honors sync-before-clear ordering.
    sync_trace = []
    sync_only = _make_sync(0x14000, sync_trace)

    def _sync_only_ok(_d=None):
        sync_trace.append("cuda_synchronize")
        assert sync_only.flag_peers is not None

    monkeypatch.setattr(torch.cuda, "synchronize", _sync_only_ok)
    monkeypatch.setattr(mod, "_hip_call", lambda name, *_a: sync_trace.append(name))
    sync_only.close()
    assert sync_only._slab is None and sync_only.flag_peers is None
    assert sync_trace.index("cuda_synchronize") < sync_trace.index("sync_clear_views")
    assert sync_trace.index("sync_clear_views") < sync_trace.index(
        "hipIpcCloseMemHandle"
    )


@pytest.mark.megamoe
@pytest.mark.megamoe_fp8_hygon
@pytest.mark.skipif(not _is_hygon_gfx938(), reason="requires one gfx938 device")
def test_megamoe_fp8_hygon_prepare_routed_sticky_status_and_bounds_gpu():
    """Sticky status!=0 must not increment send_counts or overflow inbox across calls."""
    mod = _load_hygon_fp8_mod()
    device = torch.device("cuda", torch.cuda.current_device())
    rows = 8
    cap_tokens = 8
    max_inbox = cap_tokens * 6
    hidden = torch.randn((rows, 5120), dtype=torch.bfloat16, device=device)
    topk_ids = torch.zeros((rows, 6), dtype=torch.int32, device=device)
    topk_weights = torch.ones((rows, 6), dtype=torch.float32, device=device)
    quantized = torch.empty((rows, 5120), dtype=torch.float8_e4m3fn, device=device)
    scales = torch.empty((rows, 40), dtype=torch.float32, device=device)
    remapped_ids = torch.empty((rows, 6), dtype=torch.int32, device=device)
    active_ids = torch.empty((rows, 6), dtype=torch.int32, device=device)
    route_weights = torch.empty((rows, 6), dtype=torch.float32, device=device)
    a1 = torch.empty((rows, 5120), dtype=torch.float8_e4m3fn, device=device)
    a1_scale = torch.empty((rows, 40), dtype=torch.float32, device=device)

    send_counts = torch.zeros((2, 384), dtype=torch.int32, device=device)
    sentinel = 0x5A5A5A5A
    inbox_slots = 2 * 48 * 8 * max_inbox
    inbox_backing = torch.full(
        (inbox_slots + 256,), sentinel, dtype=torch.int32, device=device
    )
    inbox_peers = torch.full(
        (8,), inbox_backing.data_ptr(), dtype=torch.int64, device=device
    )
    completion = torch.zeros((64,), dtype=torch.int32, device=device)
    flags = torch.zeros((8,), dtype=torch.int32, device=device)
    flag_table = torch.full((8,), flags.data_ptr(), dtype=torch.int64, device=device)
    tickets = torch.zeros((8,), dtype=torch.int32, device=device)
    ring_ready = torch.zeros((16,), dtype=torch.int32, device=device)
    ring_retired = torch.zeros((16,), dtype=torch.int32, device=device)
    w1_mask = torch.zeros((64,), dtype=torch.int32, device=device)
    w2_block_done = torch.zeros((64,), dtype=torch.int32, device=device)
    w1_piece_mask = torch.zeros((64,), dtype=torch.int32, device=device)
    epoch = torch.zeros((1,), dtype=torch.int32, device=device)
    status = torch.ones((1,), dtype=torch.int32, device=device)

    def _launch():
        mod._prepare_routed_dispatch[(rows + 1,)](
            hidden,
            topk_ids,
            topk_weights,
            topk_ids,
            quantized,
            scales,
            remapped_ids,
            active_ids,
            route_weights,
            epoch,
            status,
            a1,
            a1_scale,
            send_counts,
            inbox_peers,
            completion,
            flag_table,
            tickets,
            ring_ready,
            ring_retired,
            w1_mask,
            w2_block_done,
            w1_piece_mask,
            HAS_PLACEMENT=False,
            ADVANCE_EPOCH=True,
            ROWS=rows,
            CAP_TOKENS=cap_tokens,
            PE=0,
            MAX_BLOCKS=64,
            RING_SLOTS=16,
            M=32,
            HAS_SHARED=False,
            SHARE_PROJECTION=False,
            GROUPS=6,
            SH_BASE_CLR=0,
            num_warps=4,
        )
        torch.cuda.synchronize(device)

    for call_idx in range(1, 11):
        _launch()
        assert int(flags[0].item()) == -call_idx
    assert int(send_counts.abs().sum().item()) == 0
    assert torch.all(inbox_backing == sentinel)

    epoch.zero_()
    status.zero_()
    send_counts.zero_()
    flags.zero_()
    inbox_backing.fill_(sentinel)
    send_counts[1, 0] = max_inbox - 1
    _launch()
    assert int(status.item()) != 0
    assert int(flags[0].item()) == -1
    peer0_start = ((1 * 48 + 0) * 8 + 0) * max_inbox
    assert torch.all(inbox_backing[peer0_start + max_inbox :] == sentinel)
    assert torch.all(inbox_backing[: peer0_start + max_inbox - 1] == sentinel)


@pytest.mark.skipif(not _is_hygon_gfx938(), reason="requires one gfx938 device")
@pytest.mark.megamoe
@pytest.mark.megamoe_fp8_hygon
def test_megamoe_fp8_hygon_ep8_dynamic_shared_and_multilayer_graph(tmp_path):
    """EP8 4-regime dynamic CAP_TOKENS reuse, zero-concat shared_base, and Graph."""
    _launch_hygon_fp8_deep(tmp_path, "dynamic_shared")


@pytest.mark.skipif(not _is_hygon_gfx938(), reason="requires one gfx938 device")
@pytest.mark.megamoe
@pytest.mark.megamoe_fp8_hygon
def test_megamoe_fp8_hygon_ep8_independent_graphs(tmp_path):
    """Two independent HIP Graphs with separate workspaces must replay without interference."""
    _launch_hygon_fp8_deep(tmp_path, "independent_graphs")


@pytest.mark.skipif(not _is_hygon_gfx938(), reason="requires one gfx938 device")
@pytest.mark.megamoe
@pytest.mark.megamoe_fp8_hygon
def test_megamoe_fp8_hygon_ep8_cpp_eager_capture_replay_resume(tmp_path):
    """Verify live C++ HostPlan on non-default stream -> Graph capture/replay -> Eager resume."""
    _launch_hygon_fp8_deep(tmp_path, "cpp_eager_capture_replay_resume")


@pytest.mark.skipif(not _is_hygon_gfx938(), reason="requires one gfx938 device")
@pytest.mark.megamoe
@pytest.mark.megamoe_fp8_hygon
def test_megamoe_fp8_hygon_ep8_real_triton_hooks_and_exit_poison(tmp_path):
    """Verify real warmed HCU kernels trigger pre_run/enter/exit hooks in order and poison on exit error."""
    _launch_hygon_fp8_deep(tmp_path, "real_triton_hooks_and_exit_poison")


if __name__ == "__main__":
    if _IS_ACCURACY_WORKER:
        _run_accuracy_worker()
    elif _IS_INT8_HYGON_ACCURACY_WORKER:
        cli = argparse.ArgumentParser(description=__doc__)
        cli.add_argument(
            "--int8-hygon-accuracy-worker", action="store_true", required=True
        )
        cli.add_argument(
            "--world-size",
            type=int,
            choices=_int8_baseline.SUPPORTED_WORLD_SIZES,
            required=True,
        )
        cli.add_argument("--tokens", type=int, required=True)
        cli.add_argument(
            "--data-dir", type=Path, default=_int8_baseline.DEFAULT_DATA_DIR
        )
        cli.add_argument("--ncta", type=int, choices=range(1, 81), default=80)
        cli.add_argument("--sync-max-spins", type=int, default=100_000_000)
        cli.add_argument(
            "--host-library",
            type=Path,
            default=_int8_baseline.DEFAULT_HOST_LIBRARY,
        )
        _run_int8_hygon_accuracy_worker(cli.parse_args())
    elif _IS_FP8_HYGON_WORKER:
        cli = argparse.ArgumentParser(description=__doc__)
        cli.add_argument("--ep8-worker", action="store_true", required=True)
        cli.add_argument("--mode", required=True)
        cli.add_argument("--output", type=Path, required=True)
        _run_hygon_fp8_worker(cli.parse_args())
    elif "--ascend-worker" in sys.argv:
        _run_ascend_accuracy_worker(sys.argv[-1])
