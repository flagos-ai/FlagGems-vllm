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

"""Benchmark BF16 MegaPreAttention against the MUSA vLLM operator sequence.

    PYTHONPATH=src:. python -m benchmark.megapreattention_musa --tp 2 4

The default vLLM path uses TP all-gather, QKVParallelLinear, the MUSA fused
QK norm + MRoPE branch of Qwen3NextAttention and reshape_and_cache_flash.
Use --baseline symm_triton for the original SymmMem + Triton comparison or
--baseline vllm symm_triton to time both in the same rotation.

The default measures eager wall time. --mode graph times a single replay on
runtimes supporting capture. Validation fails if the gather replays stale data.
Each TP degree starts fresh workers per round and reuses them across shapes.
Python cyclic garbage collection is paused only during the timed window.
--report appends one JSON record with rank samples per shape and round.
"""

import argparse
import gc
import hashlib
import inspect
import json
import os
import statistics
from contextlib import contextmanager
from dataclasses import replace
from datetime import timedelta
from importlib.metadata import version
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import triton
import triton.language as tl

from flaggems_vllm.testing import RESOLUTION
from tests.test_megapreattention import (
    BF16_ATOL,
    Output,
    _reference_postprocess,
    capture_musa_candidate,
    check_outputs,
    independent_reference,
    make_inputs,
    run_candidate,
)

from .test_megapreattention import measure_device_window, summarize_samples

MODEL_DIMS = {"35B": (2048, 16, 2), "27B": (5120, 24, 4)}
GLOBAL_TOKENS = (4096, 8192, 16384, 32768)
BASELINES = ("vllm", "symm_triton")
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


def _vllm_baseline(inputs, model_dims):
    from vllm import _custom_ops
    from vllm.distributed.communication_op import tensor_model_parallel_all_gather
    from vllm.model_executor.layers.linear import QKVParallelLinear
    from vllm.model_executor.models.qwen3_next import Qwen3NextAttention

    c = inputs.config
    hidden, heads, kv_heads = model_dims
    with torch.device(inputs.hidden.device):
        # Each Q head has an adjacent output gate of the same width.
        linear = QKVParallelLinear(
            hidden,
            c.head_dim,
            2 * heads,
            kv_heads,
            bias=False,
            params_dtype=inputs.weight.dtype,
            prefix="model.layers.0.self_attn.qkv_proj",
        )
        linear.weight.copy_(inputs.weight)
        linear.quant_method.process_weights_after_loading(linear)

    # Only the layer attributes read by vLLM's MUSA fused branch are needed.
    project = Qwen3NextAttention._project_qkv_gate
    if "_musa_fused_qk_mrope" not in inspect.getsource(project):
        raise RuntimeError("Requires vLLM with MUSA fused QK norm + MRoPE support")
    context = SimpleNamespace(
        use_fused_qk_norm_rope_gate=False,
        attn_output_gate=True,
        _musa_fused_qk_mrope=True,
        _musa_fused_qk_mrope_cache=False,
        _musa_mrope_cos_sin_cache=inputs.rope,
        _musa_mrope_section=c.mrope_section,
        num_heads=c.num_q_heads,
        num_kv_heads=c.num_kv_heads,
        head_dim=c.head_dim,
        q_size=c.q_size,
        kv_size=c.kv_size,
        q_norm=SimpleNamespace(weight=inputs.q_norm, variance_epsilon=c.eps),
        k_norm=SimpleNamespace(weight=inputs.k_norm, variance_epsilon=c.eps),
        rotary_emb=SimpleNamespace(is_neox_style=True),
    )
    key_cache, value_cache = inputs.cache.transpose(1, 2).split(c.head_dim, dim=-1)

    def launch():
        gathered = tensor_model_parallel_all_gather(inputs.hidden, dim=0)
        qkv, _ = linear(gathered)
        q, k, v, gate, dependency = project(context, qkv, inputs.positions)
        assert dependency is None
        _custom_ops.reshape_and_cache_flash(
            k.view(-1, c.num_kv_heads, c.head_dim),
            v.view(-1, c.num_kv_heads, c.head_dim),
            key_cache,
            value_cache,
            inputs.slots,
            "auto",
            inputs.scale,
            inputs.scale,
        )
        return Output(
            q, k, v, gate.view(-1, c.num_q_heads, c.head_dim), (gathered, qkv)
        )

    return launch


@contextmanager
def _baseline_group(rank, tp, rendezvous, baselines):
    if "vllm" not in baselines:
        yield dist.new_group(backend="mccl", timeout=timedelta(seconds=240))
        return

    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.distributed import parallel_state as ps

    with set_current_vllm_config(VllmConfig()), torch.inference_mode():
        ps.init_distributed_environment(tp, rank, rendezvous, rank, backend="mccl")
        ps.initialize_model_parallel(tensor_model_parallel_size=tp, backend="mccl")
        try:
            yield ps.get_tp_group().device_group
        finally:
            ps.destroy_model_parallel()
            ps.destroy_distributed_environment()


def _check_vllm(actual, cache, reference, expected):
    # Both oracles start with the independent projection. Only the fused
    # baseline delays the BF16 cast until after the rotary transform.
    fused = replace(reference, cache=torch.full_like(cache, CACHE_FILL))
    target = _reference_postprocess(
        fused, None, expected.workspace[0], round_norm=False
    )
    check_outputs(actual, target, cache, fused.cache)
    # Also expose any differences from the candidate's stricter rounding contract.
    return {
        name: int(
            (~torch.isclose(x, y, atol=BF16_ATOL, rtol=RESOLUTION[x.dtype]))
            .sum()
            .item()
        )
        for name, x, y in zip(
            ("q", "k", "v", "gate", "cache"),
            actual.tensors() + (cache,),
            expected.tensors() + (reference.cache,),
        )
    }


def _measure(rank, tp, model, tokens, mccl, args):
    from flaggems_vllm.runtime.backend._mthreads.ops.megapreattention import (
        release_workspace,
    )

    inputs, rope = make_inputs(
        tokens, tp, rank, model_dims=MODEL_DIMS[model], device=f"musa:{rank}"
    )
    reference = replace(
        inputs, group=mccl, cache=torch.full_like(inputs.cache, CACHE_FILL)
    )
    caches = {"single": inputs.cache}
    # Keep the layers and their weights alive until all captured graphs reset.
    launches = {"single": lambda: run_candidate(inputs)}
    for name in args.baseline:
        caches[name] = torch.full_like(inputs.cache, CACHE_FILL)
        source = replace(reference, cache=caches[name])
        launches[name] = (
            _vllm_baseline(source, MODEL_DIMS[model])
            if name == "vllm"
            else SymmMemBaseline(source)
        )

    for _ in range(args.warmup):
        for launch in launches.values():
            launch()
    torch.musa.synchronize()

    graphs, outputs = {}, {}
    if args.mode == "graph":
        dist.barrier()
        graphs["single"], outputs["single"] = capture_musa_candidate(inputs)
        for name in args.baseline:
            dist.barrier()
            graphs[name] = torch.musa.MUSAGraph()
            with torch.musa.graph(graphs[name]):
                outputs[name] = launches[name]()
        calls = {name: graph.replay for name, graph in graphs.items()}
    else:
        calls = launches

    differences = []
    for index, scale in enumerate((1.0, -0.75, -1.25)):
        if index:
            inputs.hidden.mul_(scale)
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
            actual = outputs[name] if graphs else result
            if name in args.baseline:
                assert torch.equal(
                    actual.workspace[0], hidden
                ), f"{name} gather differs in {args.mode} validation {index}"
            try:
                if name == "vllm":
                    differences.append(
                        _check_vllm(actual, caches[name], reference, expected)
                    )
                else:
                    check_outputs(actual, expected, caches[name], reference.cache)
            except AssertionError as exc:
                raise AssertionError(
                    f"{name} failed {args.mode} validation {index}"
                ) from exc
        del actual, result, expected, hidden

    names = tuple(calls)
    # A cyclic collection on any one rank stalls every peer in a collective.
    # Apply the same timing window to all paths and restore the worker state.
    collect = gc.isenabled()
    if collect:
        gc.disable()
    try:
        samples = measure_device_window(
            calls, names, args.samples, torch.musa, record_host_timestamps=True
        )
    finally:
        if collect:
            gc.enable()
    ranks = [None] * tp
    dist.all_gather_object(ranks, {"samples": samples, "vllm_vs_bf16": differences})
    for graph in graphs.values():
        graph.reset()
    release_workspace(dist.group.WORLD, inputs.hidden.device)
    return ranks


def _worker(rank, tp, report, rendezvous, args, round_index):
    os.environ.update(LOCAL_RANK=str(rank), RANK=str(rank), WORLD_SIZE=str(tp))
    import torch_musa

    from flaggems_vllm import megapreattention
    from flaggems_vllm.runtime.backend._mthreads.ops.megapreattention import (
        _supports_tle,
    )

    torch.musa.set_device(rank)
    dist.init_process_group(
        "gloo",
        init_method=rendezvous,
        rank=rank,
        world_size=tp,
        timeout=timedelta(seconds=240),
    )
    try:
        with _baseline_group(rank, tp, rendezvous, args.baseline) as mccl:
            names = ("single", *args.baseline)
            latency_kind = "device" if args.mode == "graph" else "wall"
            meta = dict(
                tp=tp,
                round=round_index,
                mode=args.mode,
                latency_kind=latency_kind,
                baseline=args.baseline,
                warmup=args.warmup,
                samples=args.samples,
                cyclic_gc_during_timing=False,
                candidate_source_sha256=hashlib.sha256(
                    Path(inspect.getsourcefile(megapreattention)).read_bytes()
                ).hexdigest(),
                torch=torch.__version__,
                torch_musa=torch_musa.__version__,
                triton=triton.__version__,
                tle_supported=_supports_tle(),
            )
            if "vllm" in args.baseline:
                meta.update(vllm=version("vllm"), vllm_musa=version("vllm-musa"))
            for model, tokens in product(args.model, args.tokens):
                meta.update(model=model, tokens=tokens)
                if rank == 0:
                    print(json.dumps(dict(status="validating", **meta)), flush=True)
                ranks = _measure(rank, tp, model, tokens, mccl, args)
                if rank == 0:
                    metrics = summarize_samples(ranks, names, args.samples)
                    results = {
                        name: metrics[name][latency_kind]["rank_max_distribution"]
                        for name in names
                    }
                    record = json.dumps(
                        dict(
                            status="measured",
                            rank_samples=ranks,
                            results=results,
                            **meta,
                        )
                    )
                    if args.report:
                        with args.report.open("a") as output:
                            print(record, file=output)
                    else:
                        print(record, flush=True)
                    with report.open("a") as output:
                        print(json.dumps(results), file=output)
                dist.barrier()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def _summarize(rounds, baseline):
    names = ("single", baseline)
    pooled = {
        name: [sample for result in rounds for sample in result[name]["samples_ms"]]
        for name in names
    }
    mean = {name: statistics.mean(pooled[name]) for name in names}
    median = {name: statistics.median(pooled[name]) for name in names}
    return {
        "mean_ms": mean,
        "p50_ms": median,
        "mean_speedup": mean[baseline] / mean["single"],
        "p50_speedup": median[baseline] / median["single"],
        "stable_all": {
            name: all(result[name]["stable"] for result in rounds) for name in names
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
    parser.add_argument("--baseline", nargs="+", choices=BASELINES, default=["vllm"])
    parser.add_argument(
        "--report", type=Path, help="append measured JSON lines to this file"
    )
    parser.add_argument("--mode", choices=("graph", "eager"), default="eager")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--rounds", type=int, default=5)
    args = parser.parse_args()
    if min(args.warmup, args.samples, args.rounds) < 1:
        parser.error("--warmup, --samples, and --rounds must all be positive")
    if len(set(args.baseline)) != len(args.baseline):
        parser.error("specify each baseline only once")

    import torch_musa  # noqa: F401

    if torch.musa.device_count() < max(args.tp) or any(
        torch.musa.get_device_capability(rank) != (3, 1) for rank in range(max(args.tp))
    ):
        parser.error(f"requires {max(args.tp)} MP31 devices")
    shapes = list(product(args.model, args.tokens))
    for tp in args.tp:
        rounds = []
        for index in range(args.rounds):
            with TemporaryDirectory() as directory:
                rendezvous = (Path(directory) / "rendezvous").as_uri()
                report = Path(directory) / "report.jsonl"
                mp.spawn(_worker, (tp, report, rendezvous, args, index), nprocs=tp)
                rounds.append(
                    [json.loads(line) for line in report.read_text().splitlines()]
                )
        for i, (model, tokens) in enumerate(shapes):
            for baseline in args.baseline:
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
                            "baseline": baseline,
                            **_summarize([r[i] for r in rounds], baseline),
                        }
                    ),
                    flush=True,
                )


if __name__ == "__main__":
    main()
