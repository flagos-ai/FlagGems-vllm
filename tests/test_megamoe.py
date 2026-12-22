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

"""Shared tests for the public NVIDIA, Hygon and MThreads MegaMoE entry points."""

from __future__ import annotations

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
from flaggems_vllm.utils.triton_version_utils import has_triton_tle  # noqa: E402

# isort: on

pytestmark = pytest.mark.megamoe
HYGON_CANONICAL_DATA = Path(
    os.environ.get(
        "FLAGGEMS_MEGAMOE_DATA_DIR",
        "/workspace/data/qwen36_int8/canonical",
    )
)


def test_megamoe_hopper_weight_packing_on_cpu():
    weight = torch.arange(32, device="cpu").reshape(1, 32, 1)
    expected = weight[:, [*range(8), *range(16, 24), *range(8, 16), *range(24, 32)]]

    torch.testing.assert_close(interleave_l1_gate_up_rows(weight), expected)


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
def test_megamoe_fp8_accuracy():
    if torch.cuda.device_count() < 2:
        pytest.skip("requires two visible Hopper GPUs")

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


if __name__ == "__main__" and _IS_ACCURACY_WORKER:
    _run_accuracy_worker()

# ---- MUSA (MThreads) MegaMoE -------------------------------------------------
_MTHREADS_DEVICES = [
    value
    for value in os.environ.get("MEGAMOE_TEST_DEVICES", "").split(",")
    if value.strip()
]
_MTHREADS_ENABLED = os.environ.get("MEGAMOE_MTHREADS_TEST") == "1"


def _is_mthreads():
    return getattr(flaggems_vllm, "vendor_name", "") == "mthreads"


@pytest.mark.skipif(
    not (_MTHREADS_ENABLED and _is_mthreads() and _MTHREADS_DEVICES),
    reason=(
        "Opt in with MEGAMOE_MTHREADS_TEST=1 and an explicit MEGAMOE_TEST_DEVICES "
        "list on an MTS host"
    ),
)
@pytest.mark.megamoe_fp8
def test_megamoe_fp8_mthreads_accuracy(tmp_path):
    """Validate the MUSA MegaMoE public API against the FP64 oracle."""
    from benchmark import test_megamoe as bench

    tokens = int(os.environ.get("MEGAMOE_TEST_TOKENS", "1"))
    iterations = int(os.environ.get("MEGAMOE_TEST_ITERATIONS", "25"))
    assert iterations >= 1
    output_dir = tmp_path / "accuracy"
    args = bench._parse_mthreads_args(
        [
            "--devices",
            ",".join(_MTHREADS_DEVICES),
            "--tokens",
            str(tokens),
            "--mode",
            "correctness",
            "--output-dir",
            str(output_dir),
        ]
    )
    args.verify_replay = True
    args.transport = os.environ.get("MEGAMOE_TEST_TRANSPORT", "ipc")
    args.mtshmem_shim = Path(
        os.environ.get("MEGAMOE_TEST_SHIM", args.mtshmem_shim)
    ).resolve()
    args.shared_path = Path(
        os.environ.get("MEGAMOE_TEST_SHARED", args.shared_path)
    ).resolve()
    args.weights_path = Path(
        os.environ.get("MEGAMOE_TEST_WEIGHTS", args.weights_path)
    ).resolve()
    args.runtime_library = os.environ.get("MEGAMOE_TEST_MUSART", args.runtime_library)
    records = bench._run_mthreads_candidate(
        args, output_dir, tokens, checks=iterations
    )["correctness"]
    assert len(records) == len(_MTHREADS_DEVICES)
    for record in records:
        assert record["status"] == "PASS"
        assert record["relative_l2"] <= 0.003
        assert record["graph_replays"] == 13


@pytest.mark.skipif(not _is_mthreads(), reason="requires the MThreads backend")
def test_megamoe_fp8_is_exported_on_mthreads():
    from flaggems_vllm.runtime.backend._mthreads.ops import megamoe_fp8

    assert flaggems_vllm.megamoe_fp8 is megamoe_fp8


def test_mthreads_native_tp1_collectives(monkeypatch):
    from flaggems_vllm.testing import megamoe as support

    hidden = torch.ones((32, 16), dtype=torch.uint8)
    scales = torch.ones((32, 1))
    weights = torch.ones((32, 2))
    ids = torch.zeros((32, 2), dtype=torch.int32)

    class EpGroup:
        def dispatch(self, x, w, idx, *, is_sequence_parallel, extra_tensors):
            assert not is_sequence_parallel
            assert extra_tensors[0] is scales
            return (
                x.repeat(8, 1),
                w.repeat(8, 1),
                idx.repeat(8, 1),
                [scales.repeat(8, 1)],
            )

        def combine_into_output(self, x, output, *, is_sequence_parallel):
            assert not is_sequence_parallel
            assert x.shape == (256, 16)
            assert output.shape == hidden.shape
            assert output.dtype == torch.bfloat16
            output.copy_(x.view(8, 32, 16).sum(0))

    def experts(moe, x, s, w, idx):
        assert s.shape == (256, 1)
        assert w.shape == idx.shape == (256, 2)
        return x.to(torch.bfloat16)

    monkeypatch.setattr(support, "expert_forward", experts)
    output = support.infer(EpGroup(), None, (hidden, scales, weights, ids), (), 3)
    torch.testing.assert_close(output, torch.full((3, 16), 8, dtype=torch.bfloat16))


def test_mthreads_native_event_mean():
    from flaggems_vllm.testing.megamoe import aggregate_rank_samples

    rank0 = [[0, 0, 0, 1, 1], [0, 0, 0, 4, 4]]
    rank1 = [[0, 0, 0, 3, 3], [0, 0, 0, 2, 2]]
    result = aggregate_rank_samples([rank0, rank1])
    assert result["iteration_max_rank_event_ms"] == [3, 4]
    assert result["total_mean_ms"] == 3.5


def test_mthreads_benchmark_compare(tmp_path, monkeypatch):
    from benchmark import test_megamoe as bench

    summarize = bench._summarize_mthreads_events
    candidate = summarize([[1.0, 1.0, 10.0], [2.0, 2.0, 11.0]], 2, 3)
    baseline = summarize([[3.0, 3.0, 27.0], [4.0, 4.0, 31.0]], 2, 3)
    # Unequal repeats distinguish arithmetic means from medians on both sides.
    candidates = iter([candidate, candidate, summarize([[11.0] * 3] * 2, 2, 3)])
    baselines = iter([baseline, baseline, summarize([[19.0] * 3] * 2, 2, 3)])
    monkeypatch.setattr(bench, "_run_mthreads_candidate", lambda *_: next(candidates))
    monkeypatch.setattr(
        bench,
        "_run_mthreads_baseline",
        lambda *_: dict(next(baselines), effective_tokens_per_rank=32),
    )
    args = bench._parse_mthreads_args(
        [
            "--devices",
            "0,1",
            "--tokens",
            "16",
            "--iterations",
            "3",
            "--repeats",
            "3",
            "--output-dir",
            str(tmp_path / "compare"),
        ]
    )

    report = bench._benchmark_mthreads(args)
    (point,) = report["rows"]
    assert point["megamoe_us"] == 7.0
    assert point["vllm_us"] == 15.0
    assert point["speedup"] == pytest.approx(15.0 / 7.0)
    assert report["across_shapes"]["ratio_of_means"] == point["speedup"]
    assert [trial["order"] for trial in point["trials"]] == [
        ("megamoe", "vllm"),
        ("vllm", "megamoe"),
        ("megamoe", "vllm"),
    ]


@pytest.mark.parametrize("world", (2, 4, 8))
def test_mthreads_benchmark_cli_contract(tmp_path, world):
    from benchmark import test_megamoe as bench

    args = bench._parse_mthreads_args(
        [
            "--devices",
            ",".join(str(device) for device in range(world)),
            "--full53",
            "--output-dir",
            str(tmp_path),
        ]
    )
    assert (args.mode, args.candidate) == ("compare", "abivalidwide")
    assert (args.world, len(args.tokens)) == (world, 53)


@pytest.mark.megamoe_fp8
@pytest.mark.parametrize("ranks", (1, 2, 4, 8))
@pytest.mark.parametrize("tokens", (1, 31, 1023, 1024, 2048, 8192, 8193, 16384))
def test_mthreads_workspace_plan(tokens, ranks):
    from flaggems_vllm.runtime.backend._mthreads.mega.megamoe import workspace_plan

    plan = workspace_plan(tokens, ranks)
    routes = min(tokens, 1023) * ranks * 8
    experts = 256 // ranks
    # All repeated IDs, and the maximum possible number of singleton tails.
    active = min(routes, experts)
    padded = (active - 1) * 32 + ((routes - active + 32) // 32) * 32
    assert plan.cap == min(tokens, 8192) * ranks * 8
    assert padded <= plan.pool * 128
    assert plan.input_rows >= padded + (ranks * plan.chunk if ranks in (2, 4) else 0)
    assert plan.quant_rows * 512 >= plan.pool * 128 * (512 + 4)
    assert plan.quant_scales >= plan.pool * (128 * 8 + 32)
    if tokens > 8192:
        assert plan == workspace_plan(8192, ranks)
    with pytest.raises(ValueError, match="POOL"):
        workspace_plan(tokens, ranks, pool=plan.pool - 1)


@pytest.mark.megamoe_fp8
@pytest.mark.skipif(not _is_mthreads(), reason="requires MUSA FlagTree")
def test_mthreads_reject_unsupported_tle(monkeypatch):
    from flaggems_vllm.runtime.backend._mthreads.mega.megamoe import kernel

    # Reject a backend that advertises every required primitive except slot.
    monkeypatch.setattr(
        kernel.tle_api,
        "is_tle_supported",
        lambda primitives: "gpu.buffered_tensor.slot" not in primitives,
    )
    with pytest.raises(NotImplementedError, match="TLE"):
        kernel.prepare_megamoe_fp8(*([None] * 10))


@pytest.mark.megamoe_fp8
@pytest.mark.skipif(not _is_mthreads(), reason="requires MUSA FlagTree")
def test_mthreads_reject_short_queue_before_launch():
    from types import SimpleNamespace

    from flaggems_vllm.runtime.backend._mthreads.mega.megamoe import (
        kernel,
        workspace_plan,
    )

    plan = workspace_plan(1024, 8)
    context = SimpleNamespace(
        H=2048,
        I=512,
        E=32,
        TOP=8,
        CTAS=60,
        EPW=16,
        R=8,
        MY=0,
        CAP=plan.cap - 1,
        POOL=plan.pool,
        chunk_size=1024,
        max_tokens=1024,
    )

    def validate():
        kernel._validate_call(torch.empty(1024, 1), *([None] * 7), context, None)

    with pytest.raises(ValueError, match="CAP"):
        validate()
    context.CAP = plan.cap
    context.POOL -= 1
    with pytest.raises(ValueError, match="POOL"):
        validate()
    context.max_tokens = 1023
    with pytest.raises(ValueError, match="capacity"):
        validate()
