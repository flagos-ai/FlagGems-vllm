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

"""Check gfx938 FP8 MegaMoE preprocessing and its public EP8 entry point."""

import argparse
import faulthandler
import json
import os
import subprocess
import sys
from contextlib import ExitStack
from datetime import timedelta
from pathlib import Path
from statistics import median

import pytest
import torch
import torch.distributed as dist
from triton import knobs

from flaggems_vllm.runtime.backend._hygon.mega.megamoe_fp8 import prepare_hidden

if "--ep8-worker" in sys.argv:
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))


def _is_gfx938():
    if not torch.cuda.is_available() or torch.version.hip is None:
        return False
    return torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] == "gfx938"


pytestmark = pytest.mark.skipif(not _is_gfx938(), reason="requires one gfx938 device")


def _inputs(rows, seed, expert_pool=None, *, mask_edges=True):
    generator = torch.Generator().manual_seed(seed)
    hidden = torch.randn((rows, 5120), dtype=torch.bfloat16, generator=generator)
    num_experts = 384 if expert_pool is None else expert_pool.numel()
    ids = torch.rand((rows, num_experts), generator=generator).topk(6).indices
    if expert_pool is not None:
        ids = expert_pool[ids]
    weights = torch.randn((rows, 6), generator=generator).softmax(dim=1)
    if mask_edges:
        hidden[0].zero_()
        ids[:, 0] = -1
        weights[:, 0] = 0
        weights[:, 1] = 0
    return hidden.cuda(), ids.cuda(), weights.cuda()


def _random_expert_weights(device, seed):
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


def _reference(inputs, weights, sample, rank, rows, *, output_scale=1.0):
    hidden, experts, mixing = inputs
    packet = tuple(t[sample].cpu() for t in inputs)
    packets = [None] * 8
    dist.all_gather_object(packets, packet)
    w1, s1, w2, s2 = weights
    activations = torch.cat([p[0] for p in packets]).to(hidden.device).float()
    ids = torch.cat([p[1] for p in packets])
    route_weights = torch.cat([p[2] for p in packets])
    fp8 = torch.float8_e4m3fn
    qscale = activations.abs().amax(1).clamp_min(1.0e-4) / 448.0
    qa = (activations / qscale[:, None]).clamp(-448.0, 448.0).to(fp8).float()
    partials = torch.zeros((8 * len(sample), 6, 5120), dtype=torch.float32)

    # Compute only the expert-local routes, then exchange unweighted partials
    # with a CPU collective independent of the kernel's HIP IPC transport.
    mask = (ids >= rank * 48) & (ids < (rank + 1) * 48) & (route_weights != 0)
    for source, slot in mask.nonzero().tolist():
        expert = ids[source, slot].item() - rank * 48
        projection = (
            torch.mv(w1[expert].float(), qa[source]) * qscale[source] * s1[expert]
        )
        gate, up = projection.chunk(2)
        z = torch.nn.functional.silu(gate.clamp_max(10.0)) * up.clamp(-10.0, 10.0)
        # Dense dispatch quantizes a BF16 intermediate over 384 channels.
        # Sparse dispatch keeps the intermediate in FP32 and uses 128 channels.
        dense = rows * 8 * 6 >= 13 * 384
        block = 384 if dense else 128
        z = z.view(-1, block)
        peak = z.abs().amax(1).clamp_min(1.0e-4)
        unscaled = z.bfloat16().float() if dense else z
        qz = (unscaled * (448.0 / peak[:, None])).clamp(-448.0, 448.0).to(fp8)
        dequantized = (qz.float() * (peak / 448.0)[:, None]).reshape(-1)
        partials[source, slot] = (
            (torch.mv(w2[expert].float(), dequantized) * s2[expert])
            .bfloat16()
            .cpu()
            .float()
        )
    dist.all_reduce(partials)
    combined = torch.zeros((len(sample), 5120), dtype=torch.float32)
    own = partials[rank * len(sample) : (rank + 1) * len(sample)]
    for slot in range(6):
        combined += own[:, slot] * mixing[sample, slot : slot + 1].cpu()
    out_bf16 = combined.bfloat16()
    if output_scale != 1.0:
        out_bf16 = (out_bf16.float() * float(output_scale)).bfloat16()
    return out_bf16.float()


def _accuracy(
    call,
    inputs,
    weights,
    workspace,
    rank,
    tokens,
    *,
    eager_only=False,
    expected_outputs=None,
    changed_inputs=None,
    on_before_launch=None,
    extra_replays=0,
    output_scale=1.0,
):
    sample = [0, tokens // 2, tokens - 1]

    def compare(output, expected=None):
        if expected is None:
            expected = _reference(
                inputs, weights, sample, rank, tokens, output_scale=output_scale
            )
        if eager_only:
            output_cpu = output.detach().cpu()
            actual = output_cpu[sample].float()
            finite = bool(torch.isfinite(output_cpu).all())
        else:
            actual = output[sample].float().cpu()
            finite = bool(torch.isfinite(output).all())
        delta = actual - expected
        row_l2 = delta.norm(dim=1) / expected.norm(dim=1).clamp_min(1.0e-8)
        return (
            float(row_l2.max()),
            float(delta.abs().max()),
            finite,
        )

    if on_before_launch is not None:
        on_before_launch()
    eager = call().clone()
    first = compare(eager, None if expected_outputs is None else expected_outputs[0])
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
    expert_pool = None
    if tokens == 48 or eager_only:
        # Keep the inputs random while exercising skew and empty expert queues.
        shuffle = torch.Generator().manual_seed(4201)
        expert_pool = torch.randperm(384, generator=shuffle)[:12]
    if changed_inputs is None:
        changed_inputs = _inputs(tokens, 6129 + rank, expert_pool)
    for target, value in zip(inputs, changed_inputs):
        target.copy_(value)
    torch.cuda.synchronize()
    dist.barrier()
    expected_changed = None if expected_outputs is None else expected_outputs[1]
    worst_l2 = first[0]
    max_abs = first[1]
    all_finite = first[2]
    if graph is None:
        for _ in range(1 + extra_replays):
            if on_before_launch is not None:
                on_before_launch()
            changed = compare(call(), expected_changed)
            worst_l2 = max(worst_l2, changed[0])
            max_abs = max(max_abs, changed[1])
            all_finite = all_finite and changed[2]
    else:
        for _ in range(1 + extra_replays):
            if on_before_launch is not None:
                on_before_launch()
            graph.replay()
            changed = compare(result, expected_changed)
            worst_l2 = max(worst_l2, changed[0])
            max_abs = max(max_abs, changed[1])
            all_finite = all_finite and changed[2]
        graph.reset()
    return {
        "sampled_rows": sample,
        "worst_sampled_row_relative_l2": worst_l2,
        "max_absolute_error": max_abs,
        "finite": all_finite,
        "graph_matches_eager": graph_equal,
        "changed_graph_expert_pool": (
            384 if expert_pool is None else expert_pool.numel()
        ),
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


def _run_worker(args):
    rank = int(os.environ["LOCAL_RANK"])
    if rank == 0 and os.environ.get("MEGAMOE_EP8_STACKS") == "1":
        faulthandler.dump_traceback_later(40, repeat=True)
    torch.cuda.set_device(rank)
    torch.backends.cuda.matmul.allow_tf32 = False
    dist.init_process_group("gloo", timeout=timedelta(seconds=120))
    try:
        import flaggems_vllm

        device = torch.device("cuda", rank)
        weights = tuple(_random_expert_weights(device, 387223 + rank))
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
            for tokens in args.tokens:
                original = _inputs(tokens, 10037 + rank, mask_edges=True)
                if tokens in (33, 304):
                    original = (original[0], original[1].to(torch.int32), original[2])
                alternate = _inputs(tokens, 6129 + rank, pool)
                alternate = (
                    alternate[0],
                    alternate[1].to(original[1].dtype),
                    alternate[2],
                )
                sample = [0, tokens // 2, tokens - 1]
                references = (
                    _reference(
                        original,
                        weights,
                        sample,
                        rank,
                        tokens,
                        output_scale=args.output_scale,
                    ),
                    _reference(
                        alternate,
                        weights,
                        sample,
                        rank,
                        tokens,
                        output_scale=args.output_scale,
                    ),
                )
                frozen[tokens] = (original, alternate, references)

        with ExitStack() as workspaces:
            cases = []
            local_pool = (
                flaggems_vllm.HygonFP8MegaMoELocalScratchPool(
                    max(args.tokens), device=device
                )
                if args.shared_pool
                else None
            )
            shared_packed = None
            for tokens in args.tokens:
                if rank == 0:
                    print(f"Loading public FP8 MegaMoE on EP8, T={tokens}", flush=True)
                if tokens in frozen:
                    inputs = frozen[tokens][0]
                else:
                    inputs = _inputs(
                        tokens, 10037 + rank, mask_edges=not args.benchmark
                    )
                    if not args.benchmark and tokens in (33, 304):
                        hidden, ids, route_weights = inputs
                        inputs = hidden, ids.to(torch.int32), route_weights
                workspace = workspaces.enter_context(
                    flaggems_vllm.HygonFP8MegaMoEWorkspace(
                        tokens, local_scratch_pool=local_pool
                    )
                )
                expected_ctas = 192 if tokens <= 103 else 256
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
                    # Single universal 5-D compact W2 layout (no dual W2 copy).
                    assert shared_packed._storage[2].ndim == 5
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
                        weights,
                        workspace,
                        rank,
                        tokens,
                        eager_only=tokens > 32,
                        expected_outputs=(
                            frozen[tokens][2] if tokens in frozen else None
                        ),
                        changed_inputs=frozen[tokens][1] if tokens in frozen else None,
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


def launch_ep8(
    output,
    tokens,
    *,
    benchmark=False,
    pairs=8,
    repeats=4,
    shared_pool=False,
    contention=False,
    output_scale=1.0,
    check_output_scale_bitwise=False,
):
    if torch.cuda.device_count() < 8 or any(
        getattr(torch.cuda.get_device_properties(i), "gcnArchName", "").split(":")[0]
        != "gfx938"
        for i in range(8)
    ):
        pytest.skip("requires eight gfx938 devices")
    if knobs.hcu.use_buffer_ops:
        pytest.skip("requires AMDGCN_USE_BUFFER_OPS=0")
    command = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nproc-per-node=8",
        str(Path(__file__).resolve()),
        "--ep8-worker",
        "--output",
        str(output),
        "--tokens",
        *map(str, tokens),
        "--output-scale",
        str(output_scale),
    ]
    if benchmark:
        command.extend(
            ("--benchmark", "--pairs", str(pairs), "--repeats", str(repeats))
        )
    if shared_pool:
        command.append("--shared-pool")
    if check_output_scale_bitwise:
        command.append("--check-output-scale-bitwise")
    env = None
    if contention:
        command.append("--contention")
        env = os.environ.copy()
        env.pop("GPU_MAX_HW_QUEUES", None)
    subprocess.run(command, check=True, timeout=580, env=env)


@pytest.mark.megamoe
@pytest.mark.megamoe_fp8_hygon
def test_megamoe_fp8_hygon_ep8(tmp_path):
    # Cover compact routing capacity, both density boundaries, Graph decode, and long prefill.
    tokens = (8, 32, 33, 42, 43, 96, 97, 103, 104, 304, 1024)
    launch_ep8(tmp_path, tokens)
    for token in tokens:
        for rank in range(8):
            result = json.loads((tmp_path / f"t{token}-rank{rank}.json").read_text())
            assert result["finite"] and result["sync_status"] == 0, result
            if token <= 32:
                assert result["graph_matches_eager"], result
            assert result["worst_sampled_row_relative_l2"] <= 0.03, result


@pytest.mark.megamoe
@pytest.mark.megamoe_fp8_hygon
def test_megamoe_fp8_hygon_ep8_shared_pool_graph(tmp_path):
    # Cover Decode Full Graph buckets [8, 16, 24, 32] and Prefill Eager [256, 1024]
    # sharing one in-place single-W2 weight layout and one HygonFP8MegaMoELocalScratchPool.
    tokens = (8, 16, 24, 32, 256, 1024)
    launch_ep8(tmp_path, tokens, shared_pool=True)
    for token in tokens:
        for rank in range(8):
            result = json.loads((tmp_path / f"t{token}-rank{rank}.json").read_text())
            assert result["finite"] and result["sync_status"] == 0, result
            if token <= 32:
                assert result["graph_matches_eager"], result
            assert result["worst_sampled_row_relative_l2"] <= 0.03, result


@pytest.mark.megamoe
@pytest.mark.megamoe_fp8_hygon
def test_megamoe_fp8_hygon_ep8_multistream_contention(tmp_path):
    # Verify lock-free forward progress WITHOUT GPU_MAX_HW_QUEUES=1 while a second HIP
    # stream continuously submits GEMM + copy interference kernels alongside Decode Full
    # Graph [8, 16, 24, 32] replays and Prefill Persistent Eager [256, 1024].
    tokens = (8, 16, 24, 32, 256, 1024)
    launch_ep8(tmp_path, tokens, shared_pool=True, contention=True)
    for token in tokens:
        for rank in range(8):
            result = json.loads((tmp_path / f"t{token}-rank{rank}.json").read_text())
            assert result["gpu_max_hw_queues"] is None, result
            assert result["interference_finite"], result
            assert result["finite"] and result["sync_status"] == 0, result
            if token <= 32:
                assert result["graph_matches_eager"], result
            assert result["worst_sampled_row_relative_l2"] <= 0.03, result


@pytest.mark.megamoe
@pytest.mark.megamoe_fp8_hygon
def test_megamoe_fp8_hygon_ep8_output_scale_contract(tmp_path):
    # Verify megamoe_fp8(..., output_scale=1.5) is bitwise identical to
    # megamoe_fp8(..., output_scale=1.0).mul_(1.5) across Sparse and Dense buckets.
    tokens = (8, 32, 256, 1024)
    launch_ep8(
        tmp_path,
        tokens,
        output_scale=1.5,
        check_output_scale_bitwise=True,
    )
    for token in tokens:
        for rank in range(8):
            result = json.loads((tmp_path / f"t{token}-rank{rank}.json").read_text())
            assert result["finite"] and result["sync_status"] == 0, result
            assert result["bitwise_equal_to_mul"], result
            assert result["bitwise_max_abs_diff"] == 0.0, result
            if token <= 32:
                assert result["graph_matches_eager"], result
            assert result["worst_sampled_row_relative_l2"] <= 0.03, result


def test_megamoe_fp8_hygon_workspace_limits():
    from flaggems_vllm.runtime.backend._hygon.ops.megamoe import (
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


def _outputs(hidden, ids, weights):
    return (
        torch.empty_like(hidden, dtype=torch.float8_e4m3fn),
        torch.empty(hidden.shape[0], dtype=torch.float32, device=hidden.device),
        torch.empty_like(ids, dtype=torch.int64),
        torch.empty_like(ids, dtype=torch.int32),
        torch.empty_like(weights),
    )


def _check(inputs, outputs, placement):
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


@pytest.mark.parametrize(
    ("rows", "remap"),
    [(1, False), (17, True), (1024, True)],
    ids=["zero", "tail", "long"],
)
@pytest.mark.parametrize("route_dtype", (torch.int32, torch.int64), ids=["i32", "i64"])
def test_megamoe_fp8_hygon_prepare_hidden(rows, remap, route_dtype):
    hidden, ids, weights = _inputs(rows, seed=21)
    inputs = hidden, ids.to(route_dtype), weights
    outputs = _outputs(*inputs)
    placement = torch.arange(383, -1, -1, device="cuda") if remap else None
    prepare_hidden(*inputs, *outputs, placement=placement)
    _check(inputs, outputs, placement)


def test_megamoe_fp8_hygon_prepare_hidden_graph():
    inputs = _inputs(17, seed=21)
    changed = _inputs(17, seed=42)
    outputs = _outputs(*inputs)
    placement = torch.arange(383, -1, -1, device="cuda")
    epoch = torch.zeros(1, dtype=torch.int32, device="cuda")
    status = torch.zeros_like(epoch)

    def prepare():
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
    _check(inputs, outputs, placement)
    assert epoch.item() == 1
    for destination, source in zip(inputs, changed):
        destination.copy_(source)
    graph.replay()
    _check(inputs, outputs, placement)
    assert epoch.item() == 2
    assert status.item() == 0

    epoch.fill_(0x3FFFFFFE)
    graph.replay()
    assert epoch.item() == 0x3FFFFFFE
    assert status.item() == 1


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--ep8-worker", action="store_true", required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--tokens", type=int, nargs="+", required=True)
    cli.add_argument("--benchmark", action="store_true")
    cli.add_argument("--shared-pool", action="store_true")
    cli.add_argument("--contention", action="store_true")
    cli.add_argument("--output-scale", type=float, default=1.0)
    cli.add_argument("--check-output-scale-bitwise", action="store_true")
    cli.add_argument("--pairs", type=int, default=8)
    cli.add_argument("--repeats", type=int, default=4)
    _run_worker(cli.parse_args())
