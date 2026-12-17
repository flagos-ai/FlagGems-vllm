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

"""Shared tests for the public NVIDIA and Hygon MegaMoE entry points."""

from __future__ import annotations

import argparse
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
from statistics import median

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
import torch.distributed as dist  # noqa: E402
import triton  # noqa: E402
import triton.language as tl  # noqa: E402
from triton import knobs  # noqa: E402

_IS_FP8_HYGON_WORKER = "--ep8-worker" in sys.argv or "--ep8-deep-worker" in sys.argv
if _IS_ACCURACY_WORKER:
    torch.cuda.set_device(int(_local_rank))
elif _IS_FP8_HYGON_WORKER:
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))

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


def _hygon_arch():
    if flaggems_vllm.vendor_name != "hygon" or not torch.cuda.is_available():
        return ""
    properties = torch.cuda.get_device_properties(0)
    return str(getattr(properties, "gcnArchName", "")).split(":", 1)[0]


def _is_hygon_gfx936():
    return _hygon_arch() == "gfx936"


def _is_hygon_gfx938():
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

    launch_source = inspect.getsource(megamoe_int8)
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
    assert kernel_source.count("if not local_ready:") == 7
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
        (512, MegaMoETileConfig(32, 128, 128, 64, 32, 8)),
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
    assert flaggems_vllm.megamoe_int8 is backend.megamoe_int8


# ===========================================================================
# Hygon BW1101 (gfx938) FP8 MegaMoE full-element accuracy & deep tests
# ===========================================================================


# Real-inference EP8 shape coverage on BW1101 (gfx938):
# 6 Decode Graph buckets (including C=1/C=4/C=8 active-row densities inside
# the T=8 capture bucket) + 38 Prefill Eager token counts = 44 shapes total.
_HYGON_FP8_DECODE_SHAPES = (
    ("decode8", 8, 1, False),
    ("decode8c4", 8, 4, False),
    ("decode8c8", 8, 8, False),
    ("decode16", 16, 16, False),
    ("decode24", 24, 24, False),
    ("decode32", 32, 32, False),
)
_HYGON_FP8_PREFILL_TOKENS = (
    16,
    32,
    120,
    128,
    232,
    240,
    248,
    256,
    296,
    304,
    312,
    344,
    352,
    376,
    384,
    432,
    488,
    496,
    504,
    512,
    560,
    632,
    640,
    664,
    672,
    680,
    688,
    696,
    744,
    752,
    760,
    768,
    888,
    896,
    1000,
    1008,
    1016,
    1024,
)
_HYGON_FP8_PREFILL_SHAPES = tuple(
    (f"prefill{tokens}", tokens, tokens, True) for tokens in _HYGON_FP8_PREFILL_TOKENS
)
_HYGON_FP8_INFERENCE_SHAPES = _HYGON_FP8_DECODE_SHAPES + _HYGON_FP8_PREFILL_SHAPES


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
            (ids[:live_rows] >= 0)
            & (ids[:live_rows] < 384)
            & (weights[:live_rows] > 0)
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


@triton.jit
def _logical_fp8_dot(a, b, c, rows, N: tl.constexpr, K: tl.constexpr):
    # Unpacked FP8 dot on a single logical expert. Ascending K matters at
    # BF16 activation boundaries. No production packing, IPC, or routing.
    i = tl.program_id(0) * 32 + tl.arange(0, 32)
    j = tl.program_id(1) * 64 + tl.arange(0, 64)
    k = tl.arange(0, 128)
    acc = tl.full((32, 64), 0.0, tl.float32)
    for start in range(0, K, 128):
        x = tl.load(a + i[:, None] * K + (start + k)[None, :], i[:, None] < rows, 0.0)
        w = tl.load(b + j[:, None] * K + (start + k)[None, :])
        acc = tl.dot(x, tl.trans(w), acc)
    tl.store(c + i[:, None] * N + j[None, :], acc, i[:, None] < rows)


def _reference_w1(x, w):
    m, k = x.shape
    n = w.shape[0]
    assert w.shape[1] == k and x.is_contiguous() and w.is_contiguous()
    assert k % 128 == 0 and n % 64 == 0 and x.dtype == w.dtype == torch.float8_e4m3fn
    out = torch.empty((m, n), device=x.device, dtype=torch.float32)
    _logical_fp8_dot[(triton.cdiv(m, 32), n // 64)](
        x, w, out, m, n, k, num_warps=4, num_stages=1
    )
    return out


def _gather_cpu(tensor):
    local = tensor.cpu().contiguous()
    buffers = [torch.empty_like(local) for _ in range(8)]
    dist.all_gather(buffers, local)
    return torch.cat(buffers)


def _fp8_hygon_reference(inputs, weights, rank, *, output_scale=1.0):
    # Keep the oracle independent of the kernel's packing, IPC and scratch.
    # Batch routes by expert. Only the products for active slots travel back.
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
        gate_up, down = w1[expert], w2[expert].float()
        for batch in positions.split(256):
            idx = source_rows[batch].to(device)
            # FP32 GEMM can reorder the reduction enough to cross a qA2
            # rounding boundary. Keep the W1 operands in their original format.
            projection = _reference_w1(qa[idx].to(fp8), gate_up)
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


# Bounds for this test's fixed FP8 weight generator and normalized routing.
# Allow two BF16 relative spacings plus an absolute floor near cancellation.
# Enforce both whole-tensor relative L2 / cosine (matching the Hopper MegaMoE
# accuracy test above) and per-row L2 / element-wise atol+rtol / max_abs caps.
_ROW_L2_LIMIT = 1.0 / 64
_COSINE_MIN = 0.999
_RTOL = 1.0 / 64
_ATOL = 1.0 / 128
_MAX_ABS = 1.0 / 64


def _fp8_hygon_measure_error(actual, expected, output_scale):
    assert actual.shape == expected.shape and actual.ndim == 2
    assert actual.shape[1] == 5120
    actual = actual.detach().cpu().float()
    expected = expected.cpu().float()
    finite = torch.isfinite(actual) & torch.isfinite(expected)
    # Keep non-finite failures visible even when a reduction would return NaN.
    error = (actual - expected).abs().masked_fill(~finite, float("inf"))
    magnitude = abs(output_scale)
    bound = _ATOL * magnitude + _RTOL * expected.abs()
    norm = expected.norm(dim=1)
    zero = norm == 0
    bad = ~finite | (error > bound) | (zero[:, None] & (error != 0))
    row_l2 = error.norm(dim=1) / norm.masked_fill(zero, 1.0)
    row_l2[zero] = 0
    all_finite = bool(finite.all())
    if all_finite:
        total_norm = float(expected.norm())
        if total_norm == 0.0:
            exact_zero = bool((error == 0).all())
            relative_l2 = 0.0 if exact_zero else float("inf")
            cosine = 1.0 if exact_zero else 0.0
        else:
            relative_l2 = float(error.norm()) / total_norm
            cosine = float(
                torch.nn.functional.cosine_similarity(
                    actual.flatten(), expected.flatten(), dim=0
                )
            )
    else:
        relative_l2 = None
        cosine = None
    # Locate a failing element even if the largest error is within its tolerance.
    excess = error - bound
    if not all_finite:
        index = int((~finite).int().argmax())
    elif error.max() > _MAX_ABS * magnitude:
        index = int(error.argmax())
    elif bad.any():
        index = int(excess.masked_fill(~bad, -torch.inf).argmax())
    else:
        worst = int(row_l2.argmax())
        index = worst * actual.shape[1] + int(error[worst].argmax())
    row, col = divmod(index, actual.shape[1])
    return {
        "checked_elements": actual.numel(),
        "finite": all_finite,
        "relative_l2": relative_l2,
        "worst_row_relative_l2": float(row_l2.max()) if all_finite else None,
        "cosine": cosine,
        "max_absolute_error": float(error.max()) if all_finite else None,
        "out_of_tolerance": int(bad.sum()),
        "row": row,
        "channel": col,
        "actual": float(actual[row, col]) if finite[row, col] else None,
        "expected": float(expected[row, col]) if finite[row, col] else None,
    }


def _fp8_hygon_assert_error(metrics, tokens, output_scale):
    assert metrics["checked_elements"] == tokens * 5120, metrics
    assert metrics["finite"], metrics
    assert metrics["relative_l2"] <= _ROW_L2_LIMIT, metrics
    assert metrics["worst_row_relative_l2"] <= _ROW_L2_LIMIT, metrics
    assert metrics["cosine"] >= _COSINE_MIN, metrics
    assert metrics["max_absolute_error"] <= _MAX_ABS * abs(output_scale), metrics
    assert metrics["out_of_tolerance"] == 0, metrics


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
        "padded_max_routes": int(counts[live_rows:].max())
        if live_rows < ids.shape[0]
        else 0,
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
    on_before_launch=None,
    extra_replays=0,
    active_rows=None,
):
    checks = []

    def check(output, expected, stage):
        metrics = _fp8_hygon_measure_error(output, expected, output_scale)
        checks.append(dict(stage=stage, **metrics))

    routes = [
        _route_coverage(batch, active_rows=active_rows)
        for batch in (inputs, changed_inputs)
    ]
    if on_before_launch is not None:
        on_before_launch()
    eager = call().clone()
    check(eager, expected_outputs[0], "eager")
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
        check(result, expected_outputs[0], "graph")

    for target, value in zip(inputs, changed_inputs):
        target.copy_(value)
    torch.cuda.synchronize()
    dist.barrier()
    for _ in range(1 + extra_replays):
        if on_before_launch is not None:
            on_before_launch()
        if graph is None:
            check(call(), expected_outputs[1], "changed_eager")
        else:
            graph.replay()
            check(result, expected_outputs[1], "changed_graph")
    if graph is not None:
        graph.reset()
    return {
        "checks": checks,
        "routes": routes,
        "graph_matches_eager": graph_equal,
        "sync_status": int(workspace.sync_status.item()),
    }


def _pair_graphs(candidate, incumbent, pairs, repeats):
    graphs = []
    for call in (candidate, incumbent):
        torch.cuda.synchronize()
        dist.barrier()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for _ in range(repeats):
                call()
        graph.replay()
        torch.cuda.synchronize()
        graphs.append(graph)
    events = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    measurements = []
    for pair in range(pairs):
        elapsed = [0.0, 0.0]
        for index in (0, 1) if pair % 2 == 0 else (1, 0):
            dist.barrier()
            events[0].record()
            graphs[index].replay()
            events[1].record()
            events[1].synchronize()
            elapsed[index] = events[0].elapsed_time(events[1]) / repeats
        critical = torch.tensor(elapsed, dtype=torch.float64)
        dist.all_reduce(critical, op=dist.ReduceOp.MAX)
        measurements.append(critical.tolist())
    for graph in graphs:
        graph.reset()
    return {
        "pair_ms": measurements,
        "candidate_ms": median(pair[0] for pair in measurements),
        "deepgemm_ms": median(pair[1] for pair in measurements),
        "speedup": median(reference / result for result, reference in measurements),
    }


def _prepare_incumbent(native, inputs, w1, w2, stack):
    tokens = inputs[0].shape[0]
    symm = native.get_symm_buffer_for_mega_moe(
        dist.group.WORLD,
        384,
        1024,
        6,
        5120,
        2304,
        cuda_graph_max_tokens_per_rank=tokens,
    )
    output = torch.empty_like(inputs[0])

    def close():
        torch.cuda.synchronize()
        dist.barrier()
        symm.destroy()

    stack.callback(close)

    def call():
        native.mega_moe_preprocess(*inputs, symm, tokens)
        native.fp8_mega_moe(
            output,
            w1,
            w2,
            symm,
            activation_clamp=10.0,
            tokens_all_ranks=8 * tokens,
        )

    for _ in range(2):
        call()
        torch.cuda.synchronize()
        dist.barrier()
    return call


def _run_hygon_fp8_worker(args):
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
        if args.inference_44:
            # Cover all 44 real-inference shapes (6 Decode Graph + 38 Prefill
            # Eager) sequentially with one shared scratch pool and one in-place
            # packed weight copy so VRAM and IPC handles stay bounded.
            local_pool = _hygon_fp8_backend.HygonFP8MegaMoELocalScratchPool(
                1024, device=device
            )
            pool = torch.randperm(384, generator=torch.Generator().manual_seed(4201))[
                :12
            ]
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
                        f"graph={not eager_only})",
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
                references = tuple(
                    _fp8_hygon_reference(
                        batch, weights, rank, output_scale=args.output_scale
                    )
                    for batch in (original, alternate)
                )
                with _hygon_fp8_backend.HygonFP8MegaMoEWorkspace(
                    tokens, local_scratch_pool=local_pool
                ) as workspace:
                    assert workspace._persistent_sync.ncta == 256
                    workspace.warmup(
                        *original, shared_packed, output_scale=args.output_scale
                    )

                    def candidate():
                        return flaggems_vllm.megamoe_fp8(
                            *original,
                            shared_packed,
                            workspace,
                            output_scale=args.output_scale,
                        )

                    record = _accuracy(
                        candidate,
                        original,
                        workspace,
                        eager_only=eager_only,
                        expected_outputs=references,
                        changed_inputs=alternate,
                        output_scale=args.output_scale,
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
            return

        if args.benchmark:
            from deepgemm.mega import mega_moe as native

            w1, s1, w2, s2 = weights
            native_w1, native_w2 = native.transform_weights_for_mega_moe(
                (w1, s1), (w2, s2)
            )
        frozen = {}
        if not args.benchmark:
            # Compute independent references before allocating multiple IPC
            # workspaces; retain both inputs for exact reuse.
            pool = torch.randperm(384, generator=torch.Generator().manual_seed(4201))[
                :12
            ]
            if args.route_edges:
                # One owner receives all six contributions; seven ranks own none.
                pool = torch.arange(6)
            for tokens in args.tokens:
                original = _fp8_hygon_inputs(
                    tokens, 10037 + rank, mask_edges=args.route_edges
                )
                if tokens in (33, 304):
                    original = (original[0], original[1].to(torch.int32), original[2])
                alternate = _fp8_hygon_inputs(tokens, 6129 + rank, pool)
                alternate = (
                    alternate[0],
                    alternate[1].to(original[1].dtype),
                    alternate[2],
                )
                references = tuple(
                    _fp8_hygon_reference(
                        batch, weights, rank, output_scale=args.output_scale
                    )
                    for batch in (original, alternate)
                )

                frozen[tokens] = (original, alternate, references)

        with ExitStack() as workspaces:
            cases = []
            local_pool = (
                _hygon_fp8_backend.HygonFP8MegaMoELocalScratchPool(
                    max(args.tokens), device=device
                )
                if args.shared_pool
                else None
            )
            shared_packed = None
            for tokens in args.tokens:
                if rank == 0:
                    print(f"Loading public FP8 MegaMoE on EP8, T={tokens}", flush=True)
                inputs = (
                    _fp8_hygon_inputs(tokens, 10037 + rank)
                    if args.benchmark
                    else frozen[tokens][0]
                )

                workspace = workspaces.enter_context(
                    _hygon_fp8_backend.HygonFP8MegaMoEWorkspace(
                        tokens, local_scratch_pool=local_pool
                    )
                )
                expected_ctas = 256
                assert workspace._persistent_sync.ncta == expected_ctas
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
                    if args.shared_pool:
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

                workspace.warmup(*inputs, packed, output_scale=args.output_scale)
                if args.check_output_scale_bitwise:
                    workspace.warmup(*inputs, packed, output_scale=1.0)
                incumbent = (
                    _prepare_incumbent(native, inputs, native_w1, native_w2, workspaces)
                    if args.benchmark
                    else None
                )
                cases.append((tokens, inputs, workspace, packed, incumbent))

            interference_stream = None
            interference_out = None
            if args.contention:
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

            for tokens, inputs, workspace, packed, incumbent in cases:
                if rank == 0:
                    print(f"Running public FP8 MegaMoE on EP8, T={tokens}", flush=True)

                def candidate():
                    return flaggems_vllm.megamoe_fp8(
                        *inputs,
                        packed,
                        workspace,
                        output_scale=args.output_scale,
                    )

                if incumbent is not None:
                    for _ in range(2):
                        candidate()
                        torch.cuda.synchronize()
                        dist.barrier()
                    record = _pair_graphs(
                        candidate, incumbent, args.pairs, args.repeats
                    )
                    record["sync_status"] = int(workspace.sync_status.item())
                else:
                    bitwise_equal = None
                    bitwise_max_abs = None
                    if args.check_output_scale_bitwise:
                        unscaled = flaggems_vllm.megamoe_fp8(
                            *inputs, packed, workspace, output_scale=1.0
                        ).clone()
                        torch.cuda.synchronize()
                        dist.barrier()
                        scaled = flaggems_vllm.megamoe_fp8(
                            *inputs,
                            packed,
                            workspace,
                            output_scale=args.output_scale,
                        ).clone()
                        torch.cuda.synchronize()
                        dist.barrier()
                        expected_scaled = unscaled.mul(args.output_scale)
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
                        changed_inputs=frozen[tokens][1],
                        on_before_launch=submit_interference,
                        extra_replays=5 if args.contention else 0,
                        output_scale=args.output_scale,
                    )
                    if args.check_output_scale_bitwise:
                        record["output_scale"] = args.output_scale
                        record["bitwise_equal_to_mul"] = bitwise_equal
                        record["bitwise_max_abs_diff"] = bitwise_max_abs
                    if interference_stream is not None:
                        interference_stream.synchronize()
                        record["interference_finite"] = bool(
                            torch.isfinite(interference_out).all()
                        )
                        record["gpu_max_hw_queues"] = os.environ.get(
                            "GPU_MAX_HW_QUEUES"
                        )
                record.update(tokens=tokens, rank=rank)
                path = args.output / f"t{tokens}-rank{rank}.json"
                path.write_text(json.dumps(record, indent=2) + "\n")
    finally:
        dist.destroy_process_group()


def launch_hygon_fp8_ep8(
    output,
    tokens,
    *,
    benchmark=False,
    route_edges=False,
    shared_pool=False,
    contention=False,
    inference_44=False,
    output_scale=1.0,
    check_output_scale_bitwise=False,
    pairs=8,
    repeats=4,
):
    if not _is_hygon_gfx938():
        pytest.skip("requires one gfx938 device")
    if torch.cuda.device_count() < 8:
        pytest.skip("requires eight gfx938 devices")
    if knobs.hcu.use_buffer_ops:
        pytest.skip("requires AMDGCN_USE_BUFFER_OPS=0")
    worker_args = [
        str(Path(__file__).resolve()),
        "--ep8-worker",
        "--output",
        str(output),
        "--output-scale",
        str(output_scale),
        "--pairs",
        str(pairs),
        "--repeats",
        str(repeats),
    ]
    if tokens:
        worker_args.extend(["--tokens", *(str(token) for token in tokens)])
    if benchmark:
        worker_args.append("--benchmark")
    if route_edges:
        worker_args.append("--route-edges")
    if shared_pool:
        worker_args.append("--shared-pool")
    if contention:
        worker_args.append("--contention")
    if inference_44:
        worker_args.append("--inference-44")
    if check_output_scale_bitwise:
        worker_args.append("--check-output-scale-bitwise")
    _run_torchrun(worker_args, num_ranks=8, timeout=1200 if inference_44 else 900)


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
            for n, check in enumerate(result["checks"]):
                _fp8_hygon_assert_error(
                    dict(check, case_id=case_id, rank=rank, tokens=tokens, step=n),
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
            for n, check in enumerate(result["checks"]):
                _fp8_hygon_assert_error(
                    dict(check, rank=rank, tokens=token, step=n), token, scale
                )


@pytest.mark.skipif(not _is_hygon_gfx938(), reason="requires one gfx938 device")
@pytest.mark.megamoe
@pytest.mark.megamoe_fp8_hygon
def test_megamoe_fp8_hygon_ep8(tmp_path):
    # Compact slots, M16/M32, quantization group and M32/M64 transitions.
    tokens = (1, 8, 32, 33, 42, 43, 96, 97, 103, 104, 200, 201, 304, 1024)
    launch_hygon_fp8_ep8(tmp_path, tokens)
    _check_results(tmp_path, tokens)


@pytest.mark.skipif(not _is_hygon_gfx938(), reason="requires one gfx938 device")
@pytest.mark.megamoe
@pytest.mark.megamoe_fp8_hygon
def test_megamoe_fp8_hygon_ep8_inference_shapes(tmp_path):
    # Full 44 real-inference shape coverage (6 Decode Graph + 38 Prefill Eager).
    launch_hygon_fp8_ep8(tmp_path, (), inference_44=True)
    _check_inference_44_results(tmp_path)


@pytest.mark.skipif(not _is_hygon_gfx938(), reason="requires one gfx938 device")
@pytest.mark.megamoe
@pytest.mark.megamoe_fp8_hygon
def test_megamoe_fp8_hygon_ep8_route_edges(tmp_path):
    tokens = (8, 97, 104, 256)
    launch_hygon_fp8_ep8(tmp_path, tokens, route_edges=True)
    _check_results(tmp_path, tokens, edges=True)


@pytest.mark.skipif(not _is_hygon_gfx938(), reason="requires one gfx938 device")
@pytest.mark.megamoe
@pytest.mark.megamoe_fp8_hygon
def test_megamoe_fp8_hygon_ep8_shared_pool_graph(tmp_path):
    tokens = (8, 16, 24, 32, 256, 1024)
    launch_hygon_fp8_ep8(tmp_path, tokens, shared_pool=True)
    _check_results(tmp_path, tokens)


@pytest.mark.skipif(not _is_hygon_gfx938(), reason="requires one gfx938 device")
@pytest.mark.megamoe
@pytest.mark.megamoe_fp8_hygon
def test_megamoe_fp8_hygon_ep8_multistream_contention(tmp_path):
    tokens = (8, 16, 24, 32, 256, 1024)
    launch_hygon_fp8_ep8(tmp_path, tokens, contention=True)
    _check_results(tmp_path, tokens, contention=True)


@pytest.mark.skipif(not _is_hygon_gfx938(), reason="requires one gfx938 device")
@pytest.mark.megamoe
@pytest.mark.megamoe_fp8_hygon
def test_megamoe_fp8_hygon_ep8_output_scale_contract(tmp_path):
    tokens = (8, 32, 256, 1024)
    launch_hygon_fp8_ep8(
        tmp_path, tokens, output_scale=1.5, check_output_scale_bitwise=True
    )
    _check_results(tmp_path, tokens, scale=1.5)


@pytest.mark.skipif(not _is_hygon_gfx938(), reason="requires one gfx938 device")
@pytest.mark.megamoe
@pytest.mark.megamoe_fp8_hygon
def test_megamoe_fp8_hygon_reference_w1():
    # Independent CPU check of gfx938 FP8 reduction order. Accumulate each
    # 16-product interval exactly in FP64 before rounding the sum back to FP32.
    gen = torch.Generator().manual_seed(1337)
    x = (torch.randn((3, 5120), generator=gen) * 64).to(torch.float8_e4m3fn)
    w = (torch.randn((64, 5120), generator=gen) * 24).to(torch.float8_e4m3fn)
    actual = _reference_w1(x.cuda(), w.cuda())
    partials = (
        (x.double()[:, None, :] * w.double()[None, :, :]).view(3, 64, -1, 16).sum(-1)
    )
    expected = torch.zeros((3, 64), dtype=torch.float32)
    for partial in partials.unbind(-1):
        expected = (expected + partial).float()
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


@pytest.mark.skipif(not _is_hygon_gfx938(), reason="requires one gfx938 device")
@pytest.mark.megamoe
@pytest.mark.megamoe_fp8_hygon
def test_megamoe_fp8_hygon_error_detection():
    # Row 1 was never covered by the old three-row check at T=8.
    ref = torch.ones((8, 5120))
    ref[1, 7] = 0
    ref[2].zero_()
    _fp8_hygon_assert_error(_fp8_hygon_measure_error(ref, ref, 1.0), 8, 1.0)
    for row, col, value in (
        (1, 7, 0.01),  # Near zero: inside the global max, outside element tolerance.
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

        (args.output / f"{args.mode}-rank{rank}.json").write_text(
            json.dumps(out_summary, indent=2) + "\n"
        )
    finally:
        dist.destroy_process_group()


def _launch_hygon_fp8_deep(output, mode):
    if not _is_hygon_gfx938():
        pytest.skip("requires one gfx938 device")
    if torch.cuda.device_count() < 8:
        pytest.skip("requires eight gfx938 devices")
    if knobs.hcu.use_buffer_ops:
        pytest.skip("requires AMDGCN_USE_BUFFER_OPS=0")
    worker_args = [
        str(Path(__file__).resolve()),
        "--ep8-deep-worker",
        "--mode",
        mode,
        "--output",
        str(output),
    ]
    _run_torchrun(worker_args, num_ranks=8, timeout=600)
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
    """Only register megamoe_fp8 via _hygon/gfx938; block non-gfx938 targets."""
    from types import SimpleNamespace

    from flaggems_vllm.runtime.backend import _hygon
    from flaggems_vllm.runtime.backend._hygon import ops as hygon_ops
    from flaggems_vllm.runtime.backend._hygon.gfx938 import ops as hygon_gfx938_ops
    from flaggems_vllm.runtime.backend._hygon.mega import megamoe as hygon_fp8_pkg

    assert _hygon.ARCH_MAP == {"gfx938": "gfx938"}
    assert _hygon.get_arch_key(torch.cuda, 0) == "gfx938"
    assert flaggems_vllm.megamoe_fp8 is hygon_gfx938_ops.megamoe_fp8
    assert not hasattr(flaggems_vllm, "HygonFP8MegaMoEWorkspace")
    assert not hasattr(flaggems_vllm, "HygonFP8MegaMoELocalScratchPool")
    assert "megamoe_fp8" in hygon_gfx938_ops.__all__
    assert "megamoe_fp8" not in hygon_ops.__all__
    assert "HygonFP8MegaMoEWorkspace" not in hygon_ops.__all__
    assert "HygonFP8MegaMoELocalScratchPool" not in hygon_ops.__all__

    monkeypatch.delenv("ARCH", raising=False)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda idx=0: SimpleNamespace(
            gcnArchName="gfx936:sramecc+:xnack-", major=9, minor=0
        ),
    )
    assert _hygon.get_arch_key(torch.cuda, 0) is None
    with pytest.raises(NotImplementedError, match="gfx938"):
        hygon_fp8_pkg.megamoe_fp8(None, None, None, None, None)


if __name__ == "__main__":
    if _IS_ACCURACY_WORKER:
        _run_accuracy_worker()
    elif "--ep8-worker" in sys.argv:
        cli = argparse.ArgumentParser(description=__doc__)
        cli.add_argument("--ep8-worker", action="store_true", required=True)
        cli.add_argument("--output", type=Path, required=True)
        cli.add_argument("--tokens", type=int, nargs="*", default=[])
        cli.add_argument("--benchmark", action="store_true")
        cli.add_argument("--route-edges", action="store_true")
        cli.add_argument("--shared-pool", action="store_true")
        cli.add_argument("--contention", action="store_true")
        cli.add_argument("--inference-44", action="store_true")
        cli.add_argument("--output-scale", type=float, default=1.0)
        cli.add_argument("--check-output-scale-bitwise", action="store_true")
        cli.add_argument("--pairs", type=int, default=8)
        cli.add_argument("--repeats", type=int, default=4)
        _run_hygon_fp8_worker(cli.parse_args())
    elif "--ep8-deep-worker" in sys.argv:
        cli = argparse.ArgumentParser(description=__doc__)
        cli.add_argument("--ep8-deep-worker", action="store_true", required=True)
        cli.add_argument("--mode", required=True)
        cli.add_argument("--output", type=Path, required=True)
        _run_hygon_fp8_deep_worker(cli.parse_args())
