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

"""CUDA Graph benchmarks for Hopper TLE MiniMax Lightning Attention kernels."""

import gc
import json
import statistics
import time

import pytest
import torch

import flaggems_vllm
from benchmark.conftest import update_result
from tests.test_linear_attention import (
    DECODE_CASES,
    IS_ASCEND,
    PREFIX_CASES,
    PrefixCase,
    case_id,
    make_decode_inputs,
    make_initial,
    make_qkv,
    make_slope,
    make_state,
    prefix_reference,
)

pytestmark = pytest.mark.skipif(
    not hasattr(flaggems_vllm, "lightning_attention_decode"),
    reason="requires Ascend or Hopper with FlagTree TLE",
)


def _measure(fns, reset, repeats):
    graphs = {}
    for name, fn in fns.items():
        if reset:
            reset()
        for _ in range(5):
            fn()
        if reset:
            reset()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for _ in range(repeats[name]):
                fn()
        graphs[name] = graph
    for graph in graphs.values():
        if reset:
            reset()
        for _ in range(3):
            graph.replay()
    torch.cuda.synchronize()
    samples = {name: [] for name in fns}
    for round_idx in range(11):
        order = list(fns)
        shift = round_idx % len(order)
        order = order[shift:] + order[:shift]
        if round_idx % 2:
            order.reverse()
        for name in order:
            if reset:
                reset()
            begin = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            begin.record()
            graphs[name].replay()
            end.record()
            end.synchronize()
            samples[name].append(begin.elapsed_time(end) * 1000 / repeats[name])
    return {name: statistics.median(times) for name, times in samples.items()}


def _measure_ascend(fns, reset, repeats, mode, rounds):
    """Measure both providers with the Decode cache reset outside timing."""
    samples = {name: [] for name in fns}
    with torch.inference_mode():
        for fn in fns.values():
            if reset:
                reset()
            for _ in range(3):
                fn()
            torch.npu.synchronize()
        for round_id in range(rounds):
            order = fns.items() if round_id % 2 == 0 else reversed(fns.items())
            for name, fn in order:
                if reset:
                    reset()
                calls = repeats[name]
                torch.npu.synchronize()
                if mode == "operator":
                    begin = time.perf_counter_ns()
                    for _ in range(calls):
                        fn()
                    torch.npu.synchronize()
                    elapsed_us = (time.perf_counter_ns() - begin) / 1e3
                else:
                    begin = torch.npu.Event(enable_timing=True)
                    end = torch.npu.Event(enable_timing=True)
                    begin.record()
                    for _ in range(calls):
                        fn()
                    end.record()
                    end.synchronize()
                    elapsed_us = begin.elapsed_time(end) * 1e3
                samples[name].append(elapsed_us / calls)
    return {name: statistics.median(times) for name, times in samples.items()}


def benchmark_case(case, native, candidates, include_torch=True, *, mode="cudagraph"):
    """Measure identical tensors, layouts, and state-update contract across providers."""
    gc.collect()
    (torch.npu if IS_ASCEND else torch.cuda).empty_cache()
    torch.manual_seed(932)
    device = flaggems_vllm.device
    q, k, v = make_qkv(case, device)
    fns = {}
    if isinstance(case, PrefixCase):
        reset = None
        phase = "prefix"
        initial = make_initial(case, device)
        slope = make_slope(case, device)
        if include_torch:

            def torch_prefix():
                y, states = prefix_reference(q, k, v, slope, initial, torch.float32)
                return y.to(q.dtype), states

            fns["torch"] = torch_prefix
        if IS_ASCEND:
            fns["vllm"] = lambda: native.lightning_attention_npu(
                q, k, v, slope, 256, initial
            )
        else:
            fns["vllm"] = lambda: native.lightning_attention(
                q, k, v, slope, kv_history=initial
            )
        for name, (prefix, _) in candidates.items():
            fns[name] = lambda prefix=prefix: prefix(q, k, v, slope, kv_history=initial)
        calls = (
            (8 if case.t <= 1024 else 3) if IS_ASCEND else (12 if case.t < 4096 else 6)
        )
        rounds = 9
    else:
        phase = "decode"
        slope, slots, initial = make_decode_inputs(case, device, active_only=IS_ASCEND)

        # Replay all graphs serially on the same physical cache buffer so L2/DRAM
        # footprint is identical across providers.
        cache = make_state(case, case.cache_rows, device)
        state = cache[-case.b :] if IS_ASCEND else cache

        def reset():
            state.copy_(initial)

        if include_torch:
            rows = (slots >= 0).nonzero().flatten()
            ids = slots.index_select(0, rows).long()

            def torch_decode():
                state = cache.index_select(0, ids).float()
                ks = k.index_select(0, rows)[:, :, 0, :, None].float()
                vs = v.index_select(0, rows)[:, :, 0, None, :].float()
                state = torch.exp(-slope.reshape(1, -1, 1, 1)) * state + ks * vs
                cache.index_copy_(0, ids, state.to(cache.dtype))
                product = q.index_select(0, rows).float() @ state
                y = q.new_zeros((case.b, case.h * case.d))
                y.index_copy_(
                    0, rows, product.reshape(rows.numel(), case.h * case.d).to(q.dtype)
                )
                return y

            fns["torch"] = torch_decode
        fns["vllm"] = lambda: native.linear_decode_forward_triton(
            q, k, v, cache, slope, slots, case.block
        )
        for name, (_, decode) in candidates.items():
            fns[name] = lambda decode=decode: decode(
                q, k, v, cache, slope, slots, case.block
            )
        calls = 32
        rounds = 11
    repeats = {
        key: (1 if key == "torch" and getattr(case, "t", 1) >= 512 else calls)
        for key in fns
    }
    times = (
        _measure_ascend(fns, reset, repeats, mode, rounds)
        if IS_ASCEND
        else _measure(fns, reset, repeats)
    )
    speedup = times["vllm"] / times["tle"]
    return dict(
        id=case_id(case),
        shape=[case.b, case.h, getattr(case, "t", 1), case.d],
        dtype=str(case.dtype).removeprefix("torch."),
        state_dtype=str(case.state_dtype).removeprefix("torch."),
        timing={
            "operator": "operator",
            "kernel": "device_event",
            "cudagraph": "cudagraph",
        }[mode],
        latency_base=times["vllm"] / 1e3,
        latency=times["tle"] / 1e3,
        speedup=speedup,
        phase=phase,
        group=case.group,
        median_us=times,
        vllm_over_tle=speedup,
        torch_over_tle=times["torch"] / times["tle"] if "torch" in times else None,
    )


_CORE = {
    "p-minimax-tp8-b1h8t128d128e128",
    "p-minimax-tp8-b1h8t1024d128e128",
    "d-minimax-tp8-b1h8t1d128e128",
    "d-minimax-tp8-b8h8t1d128e128",
}


@pytest.mark.parametrize(
    "case",
    [pytest.param(c, marks=pytest.mark.lightning_attention) for c in PREFIX_CASES]
    + [
        pytest.param(c, marks=pytest.mark.lightning_attention_decode)
        for c in DECODE_CASES
    ],
    ids=case_id,
)
def test_lightning_attention_benchmark(case, request):
    if request.config.getoption("--level") == "core" and case_id(case) not in _CORE:
        pytest.skip("comprehensive shape")
    mode = request.config.getoption("--mode") if IS_ASCEND else "cudagraph"
    if IS_ASCEND and mode not in {"operator", "kernel"}:
        pytest.skip(
            "Ascend Lightning Attention supports operator and device-event timing"
        )
    native_module = (
        "vllm_ascend.ops.triton.mamba.lightning_attn"
        if IS_ASCEND and isinstance(case, PrefixCase)
        else "vllm.model_executor.layers.lightning_attn"
    )
    native = pytest.importorskip(native_module)
    row = benchmark_case(
        case,
        native,
        {
            "tle": (
                flaggems_vllm.lightning_attention,
                flaggems_vllm.lightning_attention_decode,
            )
        },
        include_torch=not IS_ASCEND,
        mode=mode,
    )
    print("LIGHTNING_BENCH " + json.dumps(row), flush=True)
    op = (
        "lightning_attention_decode"
        if row["phase"] == "decode"
        else "lightning_attention"
    )
    update_result(op, row)
