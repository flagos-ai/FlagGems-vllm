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


"""Measure full Lightning Attention against the shared PyTorch reference."""

import json
import statistics
import time

import pytest
import torch

import flaggems_vllm
from benchmark.conftest import update_result
from tests.test_linear_attention import (
    DECODE_CASES,
    PREFIX_CASES,
    PrefixCase,
    assert_relative,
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
    reason="requires a Lightning Attention backend",
)

_CORE = {
    "p-minimax-tp8-b1h8t128d128e128",
    "p-minimax-tp8-b1h8t1024d128e128",
    "d-minimax-tp8-b1h8t1d128e128",
    "d-minimax-tp8-b8h8t1d128e128",
}


def _measure(fns, reset, repeats, mode, warmup, iterations):
    calls = fns
    for fn in fns.values():
        reset()
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
    graphs = {}
    if mode == "cudagraph":
        for name, fn in fns.items():
            reset()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                for _ in range(repeats):
                    fn()
            graphs[name] = graph
            reset()
            graph.replay()
        calls = {name: graph.replay for name, graph in graphs.items()}
    samples = {name: [] for name in calls}
    for iteration in range(iterations):
        order = list(calls) if iteration % 2 == 0 else list(reversed(calls))
        for name in order:
            reset()
            if mode == "operator":
                torch.cuda.synchronize()
                begin = time.perf_counter_ns()
                for _ in range(repeats):
                    calls[name]()
                torch.cuda.synchronize()
                elapsed = (time.perf_counter_ns() - begin) / 1000
            else:
                begin = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                begin.record()
                for _ in range(1 if mode == "cudagraph" else repeats):
                    calls[name]()
                end.record()
                end.synchronize()
                elapsed = begin.elapsed_time(end) * 1000
            samples[name].append(elapsed / repeats)
    return {name: statistics.median(times) for name, times in samples.items()}


@pytest.mark.parametrize(
    "case",
    [pytest.param(c, marks=pytest.mark.lightning_attention) for c in PREFIX_CASES]
    + [
        pytest.param(c, marks=pytest.mark.lightning_attention_decode)
        for c in DECODE_CASES
    ],
    ids=case_id,
)
@torch.inference_mode()
def test_lightning_attention_benchmark(case, request):
    identifier = case_id(case)
    if request.config.getoption("--level") == "core" and identifier not in _CORE:
        pytest.skip("comprehensive shape")
    mode = request.config.getoption("--mode")
    if mode not in {"cudagraph", "operator", "kernel"}:
        pytest.skip("requires cudagraph, operator or kernel timing")
    warmup = min(int(request.config.getoption("--warmup")), 20)
    iterations = int(request.config.getoption("--iter"))
    assert warmup >= 1 and iterations >= 1

    torch.manual_seed(932)
    device = flaggems_vllm.device
    q, k, v = make_qkv(case, device)
    if isinstance(case, PrefixCase):
        op = "lightning_attention"
        initial, slope = make_initial(case, device), make_slope(case, device)

        def reset():
            pass

        def torch_call():
            return prefix_reference(q, k, v, slope, initial, torch.float32)

        def triton_call():
            return flaggems_vllm.lightning_attention(q, k, v, slope, kv_history=initial)

        out, states = triton_call()
        expected, expected_states = torch_call()
        assert_relative(out, expected, 5e-4)
        assert_relative(states, expected_states, 0.001)
        del out, states, expected, expected_states
        repeats = 4 if case.t <= 256 else 1
    else:
        op = "lightning_attention_decode"
        slope, slots, initial = make_decode_inputs(case, device, active_only=True)
        cache = make_state(case, case.cache_rows, device)
        live_cache = cache[-case.b :]
        indices = slots.long()

        def reset():
            live_cache.copy_(initial)

        def torch_call():
            old = cache.index_select(0, indices).float()
            state = torch.exp(-slope.reshape(1, -1, 1, 1)) * old
            state = state + k[:, :, 0, :, None] * v[:, :, 0, None, :]
            out = (q @ state).reshape(case.b, -1)
            cache.index_copy_(0, indices, state.to(cache.dtype))
            return out

        def triton_call():
            return flaggems_vllm.lightning_attention_decode(
                q, k, v, cache, slope, slots
            )

        reset()
        ref = torch_call()
        expected_cache = live_cache.clone()
        reset()
        assert_relative(triton_call(), ref, 2e-4)
        assert_relative(live_cache, expected_cache, 2e-4)
        repeats = 8

    times = _measure(
        {"torch": torch_call, "triton": triton_call},
        reset,
        repeats,
        mode,
        warmup,
        iterations,
    )
    row = {
        "id": identifier,
        "shape": list(q.shape),
        "latency_base": times["torch"] / 1000,
        "latency": times["triton"] / 1000,
        "speedup": times["torch"] / times["triton"],
        "median_us": times,
        "timing": mode,
    }
    print("LIGHTNING_BENCH " + json.dumps(row), flush=True)
    update_result(op, row)
