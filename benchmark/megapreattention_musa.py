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

"""Benchmark MP31 MegaPreAttention against MUSA SymmMem under BF16 Graph replay.

Run on one machine with the native libraries built:

    PYTHONPATH=src:. FLAGGEMS_MUSA_MEGA_NATIVE_DIR=/path/to/libraries \
        python -m benchmark.megapreattention_musa --tp 2 4

The external event interval covers one replay (K=1). Each round starts fresh
processes and checks both implementations against a separate oracle.
The JSON lines retain every rank's samples and report pooled rank-max times.
"""

import argparse
import hashlib
import inspect
import json
import os
import statistics
from contextlib import contextmanager
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm
import torch.multiprocessing as mp
import triton
import triton.language as tl

from tests.test_megapreattention import (
    Output,
    capture_musa_candidate,
    check_outputs,
    independent_reference,
    make_inputs,
    run_candidate,
)

from .test_megapreattention import measure_window, summarize_samples

MODEL_DIMS = {"35B": (2048, 16, 2), "27B": (5120, 24, 4)}
GLOBAL_TOKENS = (4096, 8192, 16384, 32768)
PATHS = ("single", "symm_triton")
CACHE_FILL = 0.375


def _postprocess(
    qkv,
    positions,
    q_norm,
    k_norm,
    rope,
    cache,
    slots,
    query,
    key,
    value,
    gate,
    T: tl.constexpr,
    Q_HEADS: tl.constexpr,
    KV_HEADS: tl.constexpr,
    POS_AXIS: tl.constexpr,
    POS_TOKEN: tl.constexpr,
    ROPE_ROW: tl.constexpr,
    SLOT_TOKEN: tl.constexpr,
    CACHE_BLOCK: tl.constexpr,
    CACHE_HEAD: tl.constexpr,
    CACHE_TOKEN: tl.constexpr,
    CACHE_DIM: tl.constexpr,
    CACHE_BLOCK_SIZE: tl.constexpr,
    SECTION_Y: tl.constexpr,
    SECTION_Z: tl.constexpr,
    EPS: tl.constexpr,
    ROWS: tl.constexpr,
):
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    head = tl.program_id(1)
    dims = tl.arange(0, 256)
    width: tl.constexpr = (2 * Q_HEADS + 2 * KV_HEADS) * 256
    valid = rows < T
    block = tl.load(
        qkv + rows[:, None] * width + head * 256 + dims[None, :],
        mask=valid[:, None],
        other=0,
    )
    _store_output(
        block,
        rows,
        valid,
        head,
        positions,
        q_norm,
        k_norm,
        rope,
        cache,
        slots,
        query,
        key,
        value,
        gate,
        Q_HEADS,
        KV_HEADS,
        POS_AXIS,
        POS_TOKEN,
        ROPE_ROW,
        SLOT_TOKEN,
        CACHE_BLOCK,
        CACHE_HEAD,
        CACHE_TOKEN,
        CACHE_DIM,
        CACHE_BLOCK_SIZE,
        SECTION_Y,
        SECTION_Z,
        EPS,
        ROWS,
    )


class SymmMemBaseline:
    """MCCL SymmMem AG/GEMM and one 16-row, 4-warp Triton epilogue."""

    def __init__(self, inputs):
        global _store_output
        from flaggems_vllm.runtime.backend._mthreads.ops.megapreattention import (
            _store_output,
        )

        self.inputs = inputs
        self.group_name = inputs.group.group_name
        self.weight_t = inputs.weight.t()
        symm.enable_symm_mem_for_group(self.group_name)
        self.triton_kernel = triton.jit(_postprocess)

    def __call__(self):
        gathered, products = torch.ops.symm_mem.fused_all_gather_matmul.default(
            self.inputs.hidden, [self.weight_t], 0, self.group_name
        )
        qkv = products[0]
        return Output(*self.triton_postprocess(qkv), workspace=(gathered, qkv))

    def triton_postprocess(self, qkv):
        inputs = self.inputs
        config = inputs.config
        tokens = qkv.shape[0]
        q = qkv.new_empty((tokens, config.q_size))
        k = qkv.new_empty((tokens, config.kv_size))
        v = qkv.new_empty((tokens, config.kv_size))
        gate = qkv.new_empty((tokens, config.num_q_heads, config.head_dim))
        rows = 16
        self.triton_kernel[
            (triton.cdiv(tokens, rows), qkv.shape[1] // config.head_dim)
        ](
            qkv,
            inputs.positions,
            inputs.q_norm,
            inputs.k_norm,
            inputs.rope,
            inputs.cache,
            inputs.slots,
            q,
            k,
            v,
            gate,
            tokens,
            config.num_q_heads,
            config.num_kv_heads,
            *inputs.positions.stride(),
            inputs.rope.stride(0),
            inputs.slots.stride(0),
            *inputs.cache.stride(),
            inputs.cache.shape[2],
            config.mrope_section[1],
            config.mrope_section[2],
            config.eps,
            rows,
            num_warps=4,
        )
        return q, k, v, gate


@contextmanager
def runtime_fork_events():
    """Use runtime peer copies and fork per-peer events during Graph capture."""
    assert torch._C._dispatch_has_kernel_for_dispatch_key(
        "symm_mem::fused_all_gather_matmul", "PrivateUse1"
    )
    backend = symm._pipelined_multi_all_gather_and_consume
    assert backend.__module__.startswith("torch_musa."), backend
    assert "TORCH_SYMM_MEM_ENABLE_NATIVE_ASYNC_TP" not in os.environ
    assert not symm._is_test_mode
    provider = inspect.getmodule(backend)
    original = provider._musa_pipelined_multi_all_gather_and_consume
    copy_async = provider._musa_memcpy_async

    def runtime_copy(dst, src, use_ce=True):
        return copy_async(dst, src, use_ce=False)

    def pipeline(shard, consume, ag_out, group_name, ag_out_needed=True):
        if not torch.musa.is_current_stream_capturing():
            return original(shard, consume, ag_out, group_name, ag_out_needed)

        assert len(shard) == len(ag_out) == 1
        source = shard[0]
        assert source.is_contiguous() and ag_out[0].is_contiguous()
        memory = provider.musa_get_symm_mem_workspace(
            group_name, min_size=source.nbytes
        )
        rank, size = memory.rank, memory.world_size
        stream = torch.musa.current_stream()
        memory.barrier(channel=0)
        memory.get_buffer(rank, source.shape, source.dtype).copy_(source)
        memory.barrier(channel=1)
        output = ag_out[0].chunk(size)
        peers = [(rank + step) % size for step in range(1, size)]
        peer_source = [
            memory.get_buffer(peer, source.shape, source.dtype) for peer in peers
        ]
        branches = [torch.musa.Stream(priority=-1) for _ in peers]
        published = [stream.record_event() for _ in branches]
        consume(shard, rank)
        completed = []
        for peer, peer_buffer, branch, event in zip(
            peers, peer_source, branches, published
        ):
            branch.wait_event(event)
            with torch.musa.stream(branch):
                runtime_copy(output[peer], peer_buffer)
                completed.append(branch.record_event())
        if ag_out_needed:
            with torch.musa.stream(branches[0]):
                runtime_copy(output[rank], source)
                self_copied = branches[0].record_event()
        for peer, event in zip(peers, completed):
            stream.wait_event(event)
            consume([output[peer]], peer)
        if ag_out_needed:
            stream.wait_event(self_copied)
        memory.barrier(channel=0)

    with (
        patch.object(provider, "_musa_memcpy_async", runtime_copy),
        patch.object(symm, "_pipelined_multi_all_gather_and_consume", pipeline),
    ):
        yield pipeline, inspect.getsourcefile(backend)


def _worker(rank, tp, model, tokens, report, rendezvous, args, round_index):
    import torch_musa

    from flaggems_vllm import megapreattention

    torch.musa.set_device(rank)
    timeout = timedelta(seconds=240)
    dist.init_process_group(
        "gloo", init_method=rendezvous, rank=rank, world_size=tp, timeout=timeout
    )
    mccl = dist.new_group(backend="mccl", timeout=timeout)
    graphs = {}
    try:
        inputs, rope = make_inputs(
            tokens, tp, rank, model_dims=MODEL_DIMS[model], device=f"musa:{rank}"
        )
        reference = replace(
            inputs, group=mccl, cache=torch.full_like(inputs.cache, CACHE_FILL)
        )
        baseline_inputs = replace(
            reference, cache=torch.full_like(inputs.cache, CACHE_FILL)
        )
        caches = {"single": inputs.cache, "symm_triton": baseline_inputs.cache}
        baseline = SymmMemBaseline(baseline_inputs)
        calls = {"single": lambda: run_candidate(inputs), "symm_triton": baseline}
        with runtime_fork_events() as (pipeline, provider_file):
            if rank == 0:
                candidate_file = Path(inspect.getsourcefile(megapreattention))
                print(
                    json.dumps(
                        {
                            "status": "validating",
                            "tp": tp,
                            "model": model,
                            "tokens": tokens,
                            "round": round_index,
                            "candidate_source_sha256": hashlib.sha256(
                                candidate_file.read_bytes()
                            ).hexdigest(),
                            "torch": torch.__version__,
                            "torch_musa": torch_musa.__version__,
                            "triton": triton.__version__,
                            "symm_pipeline_source": provider_file,
                        }
                    ),
                    flush=True,
                )

            expected = independent_reference(reference, rope)
            with patch.object(
                symm, "_pipelined_multi_all_gather_and_consume", wraps=pipeline
            ) as real_pipeline:
                for name, launch in calls.items():
                    eager_output = launch()
                    torch.musa.synchronize()
                    check_outputs(eager_output, expected, caches[name], reference.cache)
            real_pipeline.assert_called_once()
            del eager_output, expected

            for _ in range(args.warmup):
                for launch in calls.values():
                    launch()
            torch.musa.synchronize()

            dist.barrier()
            graphs["single"], candidate_out = capture_musa_candidate(inputs)
            dist.barrier()
            graphs["symm_triton"] = torch.musa.MUSAGraph()
            with torch.musa.graph(graphs["symm_triton"]):
                baseline_out = baseline()
            outputs = {"single": candidate_out, "symm_triton": baseline_out}

            for index, scale in enumerate((1.0, -0.75, -1.25)):
                inputs.hidden.mul_(scale)
                if index:
                    inputs.positions.add_(1)
                    inputs.slots[1::7].fill_(-1)
                reference.cache.fill_(CACHE_FILL)
                expected = independent_reference(reference, rope)
                hidden = inputs.hidden.new_empty((tokens, inputs.hidden.shape[1]))
                dist.all_gather_into_tensor(hidden, inputs.hidden, group=mccl)
                for name, graph in graphs.items():
                    caches[name].fill_(CACHE_FILL)
                    dist.barrier()
                    graph.replay()
                    torch.musa.synchronize()
                    check_outputs(
                        outputs[name], expected, caches[name], reference.cache
                    )
                assert torch.equal(
                    baseline_out.workspace[0], hidden
                ), "SymmMem gather differs"
            del expected, hidden

            samples = measure_window(
                {name: graph.replay for name, graph in graphs.items()},
                PATHS,
                args.samples,
                device_api=torch.musa,
                record_host_timestamps=True,
            )
            ranks = [None] * tp
            dist.all_gather_object(ranks, {"samples": samples})
            if rank == 0:
                metrics = summarize_samples(ranks, PATHS, args.samples)
                print(
                    json.dumps(
                        {
                            "status": "measured",
                            "tp": tp,
                            "model": model,
                            "tokens": tokens,
                            "round": round_index,
                            "graph_batch": 1,
                            "rank_samples": ranks,
                            "results": {
                                name: metrics[name]["device"]["rank_max_distribution"]
                                for name in PATHS
                            },
                        }
                    ),
                    flush=True,
                )
                Path(report).write_text(
                    json.dumps(
                        {
                            name: {
                                "rank_max_ms": list(
                                    map(
                                        max,
                                        zip(
                                            *(
                                                rank["samples"][name]["device"]
                                                for rank in ranks
                                            )
                                        ),
                                    )
                                ),
                                "stable": metrics[name]["device"][
                                    "rank_max_distribution"
                                ]["stable"],
                            }
                            for name in PATHS
                        }
                    )
                )
            dist.barrier()
    finally:
        for graph in graphs.values():
            graph.reset()
        dist.destroy_process_group(mccl)
        dist.destroy_process_group()


def _summarize(rounds):
    pooled = {
        name: [sample for result in rounds for sample in result[name]["rank_max_ms"]]
        for name in PATHS
    }
    mean = {name: statistics.mean(pooled[name]) for name in PATHS}
    median = {name: statistics.median(pooled[name]) for name in PATHS}
    return {
        "mean_ms": mean,
        "p50_ms": median,
        "mean_speedup": mean["symm_triton"] / mean["single"],
        "p50_speedup": median["symm_triton"] / median["single"],
        "stable_all": {
            name: all(result[name]["stable"] for result in rounds) for name in PATHS
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tp", nargs="+", type=int, choices=(2, 4), default=[2, 4])
    parser.add_argument(
        "--model", nargs="+", choices=tuple(MODEL_DIMS), default=list(MODEL_DIMS)
    )
    parser.add_argument(
        "--tokens",
        nargs="+",
        type=int,
        choices=GLOBAL_TOKENS,
        default=list(GLOBAL_TOKENS),
    )
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--rounds", type=int, default=5)
    args = parser.parse_args()
    if min(args.warmup, args.samples, args.rounds) < 1:
        parser.error("--warmup, --samples, and --rounds must all be positive")
    if not os.environ.get("FLAGGEMS_MUSA_MEGA_NATIVE_DIR"):
        parser.error(
            "FLAGGEMS_MUSA_MEGA_NATIVE_DIR must point to the built MP31 libraries"
        )

    import torch_musa  # noqa: F401

    if torch.musa.device_count() < max(args.tp) or any(
        torch.musa.get_device_capability(rank) != (3, 1)
        or torch.musa.get_device_properties(rank).multi_processor_count != 60
        for rank in range(max(args.tp))
    ):
        parser.error(f"requires {max(args.tp)} MP31 devices with 60 multiprocessors")
    for tp in args.tp:
        for model in args.model:
            for tokens in args.tokens:
                rounds = []
                for index in range(args.rounds):
                    with TemporaryDirectory() as directory:
                        rendezvous = (Path(directory) / "rendezvous").as_uri()
                        report = Path(directory) / "report.json"
                        mp.spawn(
                            _worker,
                            (tp, model, tokens, str(report), rendezvous, args, index),
                            nprocs=tp,
                        )
                        rounds.append(json.loads(report.read_text()))
                print(
                    json.dumps(
                        {
                            "status": "summary",
                            "tp": tp,
                            "model": model,
                            "tokens": tokens,
                            "rounds": args.rounds,
                            "samples_per_round": args.samples,
                            "warmup": args.warmup,
                            "graph_batch": 1,
                            "window": "outside",
                            "symm_copy": "runtime",
                            "symm_schedule": "fork-events",
                            **_summarize(rounds),
                        }
                    ),
                    flush=True,
                )


if __name__ == "__main__":
    main()
