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

"""Shared tests for the public NVIDIA, Hygon and PPU MegaMoE entry points."""

from __future__ import annotations

import importlib
import inspect
import os
import socket
import subprocess
import sys
from dataclasses import FrozenInstanceError, dataclass, fields
from pathlib import Path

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

if flaggems_vllm.vendor_name == "nvidia":
    from flaggems_vllm.runtime.backend._nvidia.hopper.ops import (  # noqa: E402
        megamoe as hopper_megamoe,
    )
else:
    hopper_megamoe = None
from flaggems_vllm.testing.megamoe import StandaloneNvshmem  # noqa: E402
from flaggems_vllm.testing.megamoe import (  # noqa: E402
    configure_descriptor_allocator,
    interleave_l1_gate_up_rows,
    make_context,
    pool_tokens,
)
from flaggems_vllm.testing.megamoe_ppu import (  # noqa: E402
    StandaloneSailshmem,
    assert_relative_l2,
    make_ppu_context,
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


def _ppu_api():
    if flaggems_vllm.vendor_name != "thead":
        pytest.skip("requires the PPU backend")
    return importlib.import_module("flaggems_vllm.runtime.backend._thead.ops.megamoe")


def _require_ppu_device():
    api = _ppu_api()
    if not torch.cuda.is_available():
        pytest.skip("requires a PPU device")
    return api


@pytest.mark.megamoe
def test_megamoe_is_exported_on_ppu():
    api = _ppu_api()
    assert callable(api.megamoe)
    assert flaggems_vllm.megamoe is api.megamoe
    package = importlib.import_module(
        "flaggems_vllm.runtime.backend._thead.mega.megamoe"
    )
    assert package.megamoe is api.megamoe
    assert package.pack_gate_up_rows is api.pack_gate_up_rows
    assert package.peer_buffer_sizes is api.peer_buffer_sizes
    assert package.MegaMoEContext is api.MegaMoEContext
    assert package.FusedMegaMoEContext is api.FusedMegaMoEContext
    assert api.FusedMegaMoEContext is api.MegaMoEContext
    assert package.MegaMoEConfig is api.MegaMoEConfig


@pytest.mark.parametrize("dtype", [torch.int8, torch.float32])
@pytest.mark.parametrize("shape", [(1, 32, 1), (2, 64, 3)])
def test_megamoe_w1_layout(dtype, shape):
    api = _require_ppu_device()
    source = (
        torch.arange(shape[0] * shape[1] * shape[2], dtype=torch.int32)
        .reshape(shape)
        .to(dtype)
    )
    expected = interleave_l1_gate_up_rows(source)
    actual = api.pack_gate_up_rows(source.cuda())
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    "shape,error",
    [
        ((4, 8), "rank 3"),
        ((1, 15, 2), "even row count"),
        ((1, 20, 2), "divisible by 8"),
    ],
)
def test_megamoe_w1_layout_rejects_invalid_shape(shape, error):
    api = _ppu_api()
    with pytest.raises(ValueError, match=error):
        api.pack_gate_up_rows(torch.empty(shape, dtype=torch.int8))


@pytest.mark.parametrize(
    "values,error_type",
    [
        ((0, 256, 128, 8, 2, 2), ValueError),
        ((True, 256, 128, 8, 2, 2), ValueError),
        ((17, 192, 128, 8, 2, 2), NotImplementedError),
        ((17, 256, 192, 8, 2, 2), NotImplementedError),
        ((17, 256, 128, 7, 2, 2), ValueError),
        ((17, 256, 128, 8, 9, 2), ValueError),
        ((17, 256, 512, 256, 8, 2), NotImplementedError),
        ((17, 2048, 384, 256, 8, 2), NotImplementedError),
        ((17, 2048, 512, 128, 8, 2), NotImplementedError),
        ((17, 2048, 512, 256, 3, 2), NotImplementedError),
    ],
)
def test_megamoe_rejects_unsupported_contract(values, error_type):
    api = _ppu_api()
    with pytest.raises(error_type):
        api.peer_buffer_sizes(*values)


@pytest.mark.parametrize("ep", [2, 4, 8])
@pytest.mark.parametrize("t", [17, 256, 513, 16384])
def test_megamoe_peer_capacity_covers_routing_skew(ep, t):
    """All ranks allocate the same layout, independent of routing skew."""
    api = _ppu_api()
    sizes = api.peer_buffer_sizes(t, 2048, 512, 256, 8, ep)
    for rank in range(ep):
        config = api.MegaMoEConfig(t, 2048, 512, 256, 8, ep, rank)
        assert api.MegaMoEContext.peer_buffer_sizes(config) == sizes
    mirror = ep == 8 and 128 < t <= 512
    assert sizes["tok_tab"] == t * 2048 * (2 if mirror else 1)
    assert sizes["sf_tab"] == t * ep * 4
    assert sizes["route_tab"] == t * ep * 8 * 4
    assert sizes["sig_tab"] >= 16 * 4
    if t <= 512:
        rows = t * 8
    elif ep == 8:
        rows = t * 17
        assert sizes["w_tab"] >= t * 8 * 4
    else:
        direct = t * ep // 8
        rows = direct * 8 + (t - direct) * ep
        assert sizes["w_tab"] >= t * ep * 8 * 4
    assert sizes["cb_tab"] == rows * 2048 * 2


def test_megamoe_context_rejects_invalid_peer_tables():
    api = _require_ppu_device()
    dev = torch.device("cuda", torch.cuda.current_device())
    config = api.MegaMoEConfig(17, 2048, 512, 256, 8, 2)
    for invalid in (
        torch.empty(2, dtype=torch.int32, device=dev),
        torch.empty(2, dtype=torch.int64),
        torch.empty(3, dtype=torch.int64, device=dev)[1:],
        torch.empty(1, dtype=torch.int64, device=dev),
    ):
        with pytest.raises(ValueError, match="tok_tab"):
            api.MegaMoEContext(config, dev, {"tok_tab": invalid}, lambda stream: None)


@pytest.mark.parametrize("num_ranks", [2, 4, 8])
def test_megamoe_expert_parallel(num_ranks):
    _require_ppu_device()
    if torch.cuda.device_count() < num_ranks:
        pytest.skip(f"requires {num_ranks} visible PPU devices")
    from benchmark.test_megamoe import _BenchmarkConfig, _launch_ppu_megamoe

    config = _BenchmarkConfig(
        num_ranks=num_ranks,
        tokens=17,
        hidden=2048,
        intermediate=512,
        num_experts=256,
        topk=8,
        stages=4,
        warmup=0,
        iterations=1,
        timeout=120,
        validate=True,
    )
    assert _launch_ppu_megamoe(config) > 0


@pytest.mark.parametrize("tokens", [216, 448])
def test_megamoe_ep4_repeated_combine(tokens):
    _require_ppu_device()
    if torch.cuda.device_count() < 4:
        pytest.skip("requires four visible PPU devices")
    from benchmark.test_megamoe import _BenchmarkConfig, _launch_ppu_megamoe

    config = _BenchmarkConfig(
        num_ranks=4,
        tokens=tokens,
        hidden=2048,
        intermediate=512,
        num_experts=256,
        topk=8,
        stages=4,
        warmup=10,
        iterations=500,
        timeout=120,
        validate=True,
    )
    assert _launch_ppu_megamoe(config) > 0


@pytest.mark.megamoe
@pytest.mark.parametrize("ep", [2, 4, 8])
@pytest.mark.parametrize("level", ["core", "comprehensive"])
def test_megamoe_ppu_benchmark_shapes(monkeypatch, ep, level):
    from types import SimpleNamespace

    from benchmark import test_megamoe as bench_module

    config = SimpleNamespace(bench_level=bench_module.BenchLevel(level))
    monkeypatch.setattr(bench_module, "Config", config)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: ep)
    bench = bench_module.PPUMegaMoEBenchmark()
    defaults = Path(__file__).resolve().parents[1] / "benchmark" / "core_shapes.yaml"
    bench.set_shapes(defaults)
    tokens = (
        bench_module.CORE_TOKENS
        if level == "core"
        else bench_module.COMPREHENSIVE_TOKENS
    )
    assert len(tokens) == (7 if level == "core" else 53)
    assert bench.shapes == [(t, 2048, 512, 256, 8, ep) for t in tokens]


def test_megamoe_launcher_parses_every_rank():
    from benchmark.test_megamoe import _parse_rank_latencies

    stdout = "\n".join(
        [
            "MEGAMOE_RESULT scope=kernel rank=1 world=2 latency_us=1500.000",
            "MEGAMOE_RESULT scope=kernel rank=0 world=2 latency_us=1250.000",
        ]
    )
    assert _parse_rank_latencies(stdout, 2) == (1.25, 1.5)
    with pytest.raises(RuntimeError, match="every rank"):
        _parse_rank_latencies(stdout.splitlines()[0], 2)
    with pytest.raises(RuntimeError, match="every rank"):
        _parse_rank_latencies("\n".join([stdout.splitlines()[0]] * 2), 2)


@pytest.mark.parametrize("ppu", [False, True])
def test_megamoe_worker_cli_preserves_test_config(monkeypatch, ppu):
    from benchmark.test_megamoe import (
        DEFAULT_TIMEOUT_S,
        _BenchmarkConfig,
        _parse_worker_config,
        _worker_arguments,
    )

    config = _BenchmarkConfig(
        num_ranks=2,
        tokens=17,
        hidden=2048,
        intermediate=512,
        num_experts=256,
        topk=8,
        stages=4,
        warmup=2,
        iterations=3,
        timeout=90 if ppu else DEFAULT_TIMEOUT_S,
        validate=ppu,
    )
    monkeypatch.setattr("sys.argv", ["worker", *_worker_arguments(config, ppu=ppu)])
    assert _parse_worker_config(ppu=ppu) == config


@pytest.mark.megamoe
@pytest.mark.parametrize("ep,t", [(1, 64), (16, 64), (4, 16385)])
def test_megamoe_fused_rejects_unsupported_shapes(ep, t):
    api = _ppu_api()
    config = api.MegaMoEConfig(t, 2048, 512, 256, 8, ep)
    with pytest.raises(NotImplementedError):
        api.MegaMoEContext.peer_buffer_sizes(config)


@pytest.mark.megamoe
@pytest.mark.parametrize(
    "ep,sizes",
    [
        (2, [1, 17, 241, 345, 2048, 4097]),
        (4, [4, 61, 209, 321, 513, 2049]),
        (8, [1, 22, 91, 231, 512, 549, 4099]),
    ],
)
def test_megamoe_fused_graph_reuse(ep, sizes):
    _require_ppu_device()
    if torch.cuda.device_count() < ep or torch.cuda.get_device_name() != "PPU-ZW810E":
        pytest.skip(f"requires {ep} PPU-ZW810E devices")
    command = ["mpirun", "--bind-to", "none", "-np", str(ep)]
    if os.geteuid() == 0:
        command.append("--allow-run-as-root")
    command += [
        "-x",
        "NVSHMEM_BOOTSTRAP=MPI",
        sys.executable,
        str(Path(__file__).resolve()),
        "--ppu-fused-worker",
        *map(str, sizes),
    ]
    subprocess.run(command, check=True, timeout=300)


def _run_ppu_fused_worker(ep, sizes):
    """Exercise graph reuse with a closed-form answer on every rank.

    The positive gate saturates sigmoid. W1 gives gate=64*x and up=x,
    with x in {0, 1, 2}. W2 scales select a small integer per expert.
    All weighted partials are exactly representable in BF16.
    """
    from types import SimpleNamespace

    from flaggems_vllm.runtime.backend._thead.ops.megamoe import (
        MegaMoEConfig,
        MegaMoEContext,
        megamoe,
        pack_gate_up_rows,
    )

    with StandaloneSailshmem(SimpleNamespace(num_ranks=ep)) as runtime:
        rank, dev = runtime.rank, runtime.device
        epr = 256 // ep
        configs = [MegaMoEConfig(t, 2048, 512, 256, 8, ep, rank) for t in sizes]
        sizes_by_t = [MegaMoEContext.peer_buffer_sizes(c) for c in configs]
        tables = runtime.allocate(
            {name: max(row[name] for row in sizes_by_t) for name in sizes_by_t[0]}
        )
        w1 = torch.ones((epr, 1024, 2048), device=dev, dtype=torch.int8)
        w2 = torch.ones((epr, 2048, 512), device=dev, dtype=torch.int8)
        # The two GEMM2 teams must publish and combine disjoint columns.
        # Uniform weights would hide swapped or duplicated output stripes.
        w2[:, 1024:].fill_(-1)
        s1 = torch.ones((epr, 1024, 1), dtype=torch.float32) / 2048
        s1[:, :512] *= 64
        s1 = pack_gate_up_rows(s1.to(dev))
        experts = torch.arange(256)
        code = 1 + (3 * (experts // epr) + 5 * experts) % 8
        s2 = (
            (code[rank * epr : (rank + 1) * epr].float() / (512 * 64))[:, None, None]
            .expand(-1, 2048, 1)
            .contiguous()
            .to(dev)
        )
        layouts = {}
        rng = torch.Generator().manual_seed(2207 + rank)
        for config in configs:
            ctx = make_ppu_context(config, runtime, tables)
            if ctx.weight_tiles not in layouts:
                layouts[ctx.weight_tiles] = ctx.pack_weights(w1, w2)
            w1p, w2p = layouts[ctx.weight_tiles]
            t = config.tokens
            x = torch.ones((t, 2048), device=dev, dtype=torch.int8)
            input_scales = torch.ones((t, 1), device=dev, dtype=torch.float32)
            router = torch.ones((t, 8), device=dev, dtype=torch.float32)
            ids = torch.zeros(
                (t, 8), device=dev, dtype=torch.int32 if t % 2 else torch.int64
            )

            def run(hidden=x, scales=input_scales, first=w1p, context=ctx, routes=ids):
                return megamoe(
                    hidden,
                    scales,
                    first,
                    s1,
                    w2p,
                    s2,
                    router,
                    routes,
                    context=context,
                )

            with pytest.raises(TypeError, match="MegaMoEContext"):
                run(context=None)
            with pytest.raises(ValueError, match="hidden_states"):
                run(hidden=x.float())
            with pytest.raises(ValueError, match="hidden_states"):
                run(hidden=x.bfloat16())
            with pytest.raises(ValueError, match="input_scales"):
                run(scales=None)
            with pytest.raises(ValueError, match="input_scales"):
                run(scales=input_scales.bfloat16())
            with pytest.raises(ValueError, match="input_scales"):
                run(scales=input_scales.flatten())
            with pytest.raises(ValueError, match="input_scales"):
                run(scales=s1)
            with pytest.raises(ValueError, match="W1"):
                run(first=w1)
            with pytest.raises(ValueError, match="hidden_states"):
                run(hidden=x[:, ::2])
            with pytest.raises(ValueError, match="hidden_states"):
                run(hidden=x[:-1])
            calls = []

            def record(metadata):
                calls.append(metadata.get()["name"])

            triton.knobs.runtime.launch_enter_hook.add(record)
            try:
                run()
                runtime.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    out = run()
            finally:
                triton.knobs.runtime.launch_enter_hook.remove(record)
            assert calls == ["stream_moe"] * 2, calls
            assert out.dtype == torch.bfloat16 and out.shape == (t, 2048)
            assert out is ctx.output
            runtime.synchronize()
            for i, case in enumerate(
                (
                    "normal",
                    "empty",
                    "skew",
                    "duplicate",
                    "normal",
                    "empty",
                    "sparse",
                    "tails",
                    "empty",
                    "tails",
                )
            ):
                rid = torch.randint(0, 256, (t, 8), generator=rng)
                if case == "tails":
                    # Only one source contributes. Exercise both sides of the
                    # 16-row cutoff, including short tails in a second block.
                    rid.fill_(-1)
                    if rank == 0:
                        for slot, rows in enumerate((1, 15, 16, 17, 31, 32, 48, 49)):
                            rid[:rows, slot] = slot * 31 + 4
                if case == "skew":
                    rid.fill_(255)
                if case == "empty":
                    rid.fill_(-1)
                if case == "duplicate":
                    rid[:, 1:] = rid[:, 0:1].clone()
                if case == "sparse":
                    rid[:, 1:] = -1
                if case == "normal":
                    rid[::5, ::3] = -1
                value = (torch.arange(t) + i + rank) % 3
                weight = torch.randint(1, 3, (t, 8), generator=rng).float() / 8
                x.copy_(value[:, None].expand(-1, 2048).to(torch.int8).contiguous())
                input_scales.fill_(1.0)
                ids.copy_(rid.to(ids.dtype))
                router.copy_(weight)
                out.fill_(float("nan"))
                for _ in range(5):
                    graph.replay()
                expect = ((rid >= 0) * code[rid] * weight).sum(1) * value.square()
                expected = expect[:, None].expand(-1, 2048).bfloat16().contiguous()
                expected[:, 1024:].neg_()
                torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)

                # Change only the token scales on the same captured inputs.
                # With the gate saturated, scaling both projections by 1/2
                # divides the output by four on the selected rows.
                row_scale = torch.ones((t, 1), dtype=torch.float32)
                row_scale[(i + rank) % 2 :: 2] = 0.5
                input_scales.copy_(row_scale)
                out.fill_(float("nan"))
                graph.replay()
                scaled = (expected.float() * row_scale.square()).bfloat16()
                torch.testing.assert_close(out.cpu(), scaled, rtol=0, atol=0)
                out.fill_(float("nan"))
                torch.testing.assert_close(run().cpu(), scaled, rtol=0, atol=0)

            if t == 17:
                # Already-exchanged metadata must come from the supplied
                # tensors, even when none of them aliases a symmetric buffer.
                x.fill_(1)
                router.fill_(1 / 8)
                routes = torch.arange(ep)[:, None, None] * epr
                routes = routes.expand(ep, t, 8).contiguous().to(dev)
                scales = torch.ones((ep, t, 1), dtype=torch.float32)
                scales[:, ::2] = 0.5
                scales = scales.to(dev)
                with pytest.raises(ValueError, match="input_scales"):
                    run(routes=routes)
                with pytest.raises(ValueError, match="input_scales"):
                    run(scales=scales)
                y = run(scales=scales, routes=routes)
                want = scales[rank].cpu().square() * code[rank * epr]
                want = want.expand(t, 2048).bfloat16().contiguous()
                want[:, 1024:].neg_()
                torch.testing.assert_close(y.cpu(), want, rtol=0, atol=0)
                # Non-saturated SiLU across negative and positive gates. A single
                # expert and equal hidden columns give a scalar CPU reference.
                gate = torch.arange(-8, 9).float()
                value = gate / 64
                x.copy_(gate[:, None].expand(-1, 2048).to(torch.int8).contiguous())
                input_scales.fill_(1.0 / 64)
                ids.zero_()
                router.fill_(1 / 8)
                graph.replay()
                activated = (torch.nn.functional.silu(gate) * value).bfloat16().float()
                scale = activated.abs().clamp_min(1e-10) * (1.0 / 127.0)
                expected = (activated / scale).trunc() * scale / 64
                expected = expected[:, None].expand(-1, 2048).bfloat16().contiguous()
                expected[:, 1024:].neg_()
                assert_relative_l2(out.cpu(), expected)
            graph.reset()
            runtime.synchronize()
            if rank == 0:
                print(f"Validated fused EP{ep} at T={t}", flush=True)


if __name__ == "__main__" and "--ppu-fused-worker" in sys.argv:
    _run_ppu_fused_worker(
        int(os.environ["OMPI_COMM_WORLD_SIZE"]), [int(t) for t in sys.argv[2:]]
    )


if __name__ == "__main__" and _IS_ACCURACY_WORKER:
    _run_accuracy_worker()
