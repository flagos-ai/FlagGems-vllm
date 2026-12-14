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

"""Benchmark BF16 MegaPreAttention against the installed MUSA SymmMem operator.

    PYTHONPATH=src:. python -m benchmark.megapreattention_musa --tp 2 4

The default times both paths eagerly, including host dispatch and completion.
Use --mode graph to time one replay per sample on runtimes supporting SymmMem
capture. Validation fails if the native gather replays stale input shards.
Every round starts fresh processes and checks results against a separate oracle.
Each JSON report retains every rank's samples and summarizes rank-max latency.
"""

import argparse
import hashlib
import inspect
import json
import statistics
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch.distributed as dist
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

from .test_megapreattention import measure_device_window, summarize_samples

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


def _worker(rank, tp, model, tokens, report, rendezvous, args, round_index):
    import torch_musa

    from flaggems_vllm import megapreattention
    from flaggems_vllm.runtime.backend._mthreads.ops.megapreattention import (
        _supports_tle,
        release_workspace,
    )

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
        latency_kind = "device" if args.mode == "graph" else "wall"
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
                        "mode": args.mode,
                        "candidate_source_sha256": hashlib.sha256(
                            candidate_file.read_bytes()
                        ).hexdigest(),
                        "torch": torch.__version__,
                        "torch_musa": torch_musa.__version__,
                        "triton": triton.__version__,
                        "tle_supported": _supports_tle(),
                        "baseline": "torch.ops.symm_mem.fused_all_gather_matmul.default",
                    }
                ),
                flush=True,
            )

        expected = independent_reference(reference, rope)
        for name, launch in calls.items():
            actual = launch()
            torch.musa.synchronize()
            check_outputs(actual, expected, caches[name], reference.cache)
        del actual, expected

        for _ in range(args.warmup):
            for launch in calls.values():
                launch()
        torch.musa.synchronize()

        if args.mode == "graph":
            dist.barrier()
            graphs["single"], candidate_out = capture_musa_candidate(inputs)
            dist.barrier()
            graphs["symm_triton"] = torch.musa.MUSAGraph()
            with torch.musa.graph(graphs["symm_triton"]):
                baseline_out = baseline()
            outputs = {"single": candidate_out, "symm_triton": baseline_out}
            calls = {name: graph.replay for name, graph in graphs.items()}

        for index, scale in enumerate((1.0, -0.75, -1.25)):
            inputs.hidden.mul_(scale)
            if index:
                inputs.positions.add_(1)
                inputs.slots[1::7].fill_(-1)
            reference.cache.fill_(CACHE_FILL)
            expected = independent_reference(reference, rope)
            hidden = inputs.hidden.new_empty((tokens, inputs.hidden.shape[1]))
            dist.all_gather_into_tensor(hidden, inputs.hidden, group=mccl)
            for name, launch in calls.items():
                caches[name].fill_(CACHE_FILL)
                dist.barrier()
                result = launch()
                torch.musa.synchronize()
                actual = outputs[name] if args.mode == "graph" else result
                if name == "symm_triton":
                    assert torch.equal(
                        actual.workspace[0], hidden
                    ), f"SymmMem gather differs in {args.mode} validation {index}"
                try:
                    check_outputs(actual, expected, caches[name], reference.cache)
                except AssertionError as exc:
                    raise AssertionError(
                        f"{name} failed {args.mode} validation {index}"
                    ) from exc
        del actual, result, expected, hidden

        samples = measure_device_window(
            calls, PATHS, args.samples, torch.musa, record_host_timestamps=True
        )
        ranks = [None] * tp
        dist.all_gather_object(ranks, {"samples": samples})
        if rank == 0:
            metrics = summarize_samples(ranks, PATHS, args.samples)
            results = {
                name: metrics[name][latency_kind]["rank_max_distribution"]
                for name in PATHS
            }
            print(
                json.dumps(
                    {
                        "status": "measured",
                        "tp": tp,
                        "model": model,
                        "tokens": tokens,
                        "round": round_index,
                        "mode": args.mode,
                        "latency_kind": latency_kind,
                        "rank_samples": ranks,
                        "results": results,
                    }
                ),
                flush=True,
            )
            Path(report).write_text(json.dumps(results))
        dist.barrier()
        for graph in graphs.values():
            graph.reset()
        release_workspace(dist.group.WORLD, torch.device("musa", rank))
    finally:
        dist.destroy_process_group(mccl)
        dist.destroy_process_group()


def _summarize(rounds):
    pooled = {
        name: [sample for result in rounds for sample in result[name]["samples_ms"]]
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
    parser.add_argument("--mode", choices=("graph", "eager"), default="eager")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--rounds", type=int, default=5)
    args = parser.parse_args()
    if min(args.warmup, args.samples, args.rounds) < 1:
        parser.error("--warmup, --samples, and --rounds must all be positive")

    import torch_musa  # noqa: F401

    if torch.musa.device_count() < max(args.tp) or any(
        torch.musa.get_device_capability(rank) != (3, 1) for rank in range(max(args.tp))
    ):
        parser.error(f"requires {max(args.tp)} MP31 devices")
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
                            "mode": args.mode,
                            "latency_kind": (
                                "device" if args.mode == "graph" else "wall"
                            ),
                            "baseline": "torch.ops.symm_mem.fused_all_gather_matmul.default",
                            **_summarize(rounds),
                        }
                    ),
                    flush=True,
                )


if __name__ == "__main__":
    main()
