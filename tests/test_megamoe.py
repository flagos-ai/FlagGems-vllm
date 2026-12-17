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

import inspect
import json
import os
import socket
import subprocess
import sys
from dataclasses import FrozenInstanceError, dataclass, fields
from pathlib import Path
from unittest import TestCase

_IS_ACCURACY_WORKER = "--accuracy-worker" in sys.argv
if _IS_ACCURACY_WORKER:
    _local_rank = os.environ.get("LOCAL_RANK", "0")
    _cache_root = Path(
        os.environ.get("TRITON_CACHE_DIR", Path.home() / ".triton" / "cache")
    )
    os.environ["TRITON_CACHE_DIR"] = str(
        _cache_root.parent / f"{_cache_root.name}-megamoe-test-rank-{_local_rank}"
    )

import pytest  # noqa: E402
import torch  # noqa: E402
import triton  # noqa: E402
import triton.language as tl  # noqa: E402

if _IS_ACCURACY_WORKER:
    torch.cuda.set_device(int(_local_rank))

# The worker cache and CUDA device must be selected before these imports.
# isort: off
import flaggems_vllm  # noqa: E402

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
HYGON_CANONICAL_DATA = Path(
    os.environ.get(
        "FLAGGEMS_MEGAMOE_DATA_DIR",
        "/workspace/data/qwen36_int8/canonical",
    )
)


def _is_hopper():
    return (
        flaggems_vllm.vendor_name == "nvidia"
        and torch.cuda.is_available()
        and torch.cuda.get_device_capability()[0] == 9
    )


def _is_hygon_gfx936():
    if flaggems_vllm.vendor_name != "hygon" or not torch.cuda.is_available():
        return False
    properties = torch.cuda.get_device_properties(0)
    return str(getattr(properties, "gcnArchName", "")).split(":", 1)[0] == "gfx936"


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
    completed = subprocess.run(
        command,
        capture_output=True,
        text=True,
        timeout=timeout,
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


@pytest.mark.megamoe_int8
def test_megamoe_int8_rejects_isolated_error():
    from benchmark.test_megamoe import _correctness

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
    from benchmark.test_megamoe import _correctness

    expected = torch.ones((2, 2048), dtype=torch.bfloat16)
    report = _correctness(expected + 2**-7, expected)
    assert report["mismatched_elements"] == 0
    assert report["relative_l2"] > 0.005
    assert not report["passed"]


@pytest.mark.megamoe_int8
def test_megamoe_int8_elementwise_tolerances():
    from benchmark.test_megamoe import _VLLM_ATOL, _W8A8_RTOL, _correctness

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
    from benchmark.test_megamoe import _correctness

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
def test_megamoe_int8_accuracy():
    """Reuse the shared distributed-test launcher with the W8A8 reference."""

    if torch.cuda.device_count() < 2:
        pytest.skip("requires two visible Hygon GPUs")
    if not (HYGON_CANONICAL_DATA / "manifest.json").is_file():
        pytest.skip(f"canonical W8A8 data not found at {HYGON_CANONICAL_DATA}")
    _run_torchrun(
        [
            "--module",
            "benchmark.test_megamoe",
            "--world-size",
            "2",
            "--tokens",
            "2",
            "--data-dir",
            str(HYGON_CANONICAL_DATA),
            "--warmup",
            "1",
            "--iterations",
            "1",
            "--correctness-tokens",
            "2",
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


@pytest.mark.megamoe_int8
def test_hygon_megamoe_input_tile_width():
    tile = default_tile_config(480)
    assert tile._input_tile_width(2048) == 256
    assert tile._input_tile_width(1152) == 128
    with pytest.raises(ValueError, match="tile.block_q"):
        tile._input_tile_width(1120)


@pytest.mark.megamoe_int8
def test_hygon_megamoe_prepack_axes():
    from benchmark.test_megamoe import MODEL_HIDDEN, MODEL_INTERMEDIATE, _make_weights

    h, i = MODEL_HIDDEN, MODEL_INTERMEDIATE
    gu = torch.randint(-127, 128, (2, 2 * i, h), dtype=torch.int8)
    down = torch.randint(-127, 128, (2, h, i), dtype=torch.int8)
    buffers = dict(
        l1_weight_int8=gu,
        l2_weight_int8=down,
        l1_weight_scale=torch.ones(2, 2 * i),
        l2_weight_scale=torch.ones(2, h),
    )
    packed = _make_weights(buffers, "cpu")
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


if __name__ == "__main__":
    if _IS_ACCURACY_WORKER:
        _run_accuracy_worker()
    elif "--ascend-worker" in sys.argv:
        _run_ascend_accuracy_worker(sys.argv[-1])
