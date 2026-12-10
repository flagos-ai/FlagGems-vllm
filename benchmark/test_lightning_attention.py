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

"""Device-graph timing for the MiniMax Lightning Attention TP8 workloads."""

import gc
import json
import statistics

import pytest
import torch

import flaggems_vllm
from benchmark.conftest import update_result
from flaggems_vllm.runtime import torch_device_fn
from tests.test_lightning_attention import (
    DECODE_CASES,
    PREFIX_CASES,
    PrefixCase,
    case_id,
    make_decode_inputs,
    make_graph,
    make_initial,
    make_qkv,
    make_slope,
    make_state,
    native_prefix,
    prefill_baseline,
)

pytestmark = [
    pytest.mark.lightning_attention,
    pytest.mark.skipif(
        flaggems_vllm.vendor_name != "mthreads"
        or not hasattr(flaggems_vllm, "lightning_attention_decode"),
        reason="requires the MThreads Lightning Attention backend",
    ),
]

_CORE = {
    "p-minimax-tp8-b1h8t128d128e128",
    "p-minimax-tp8-b1h8t1024d128e128",
    "d-minimax-tp8-b1h8t1d128e128",
    "d-minimax-tp8-b8h8t1d128e128",
}


def _measure(providers, calls, reset=None):
    graphs = {}
    for name, run in providers.items():
        if reset is not None:
            reset()
        for _ in range(5):
            run()
        if reset is not None:
            reset()
        torch_device_fn.synchronize()
        graph = make_graph()
        with torch_device_fn.graph(graph):
            for _ in range(calls):
                run()
        graphs[name] = graph
    for graph in graphs.values():
        if reset is not None:
            reset()
        for _ in range(3):
            graph.replay()
    torch_device_fn.synchronize()

    samples = {name: [] for name in graphs}
    for round_idx in range(11):
        order = graphs if round_idx % 2 == 0 else reversed(graphs)
        for name in order:
            if reset is not None:
                reset()
            begin = torch_device_fn.Event(enable_timing=True)
            end = torch_device_fn.Event(enable_timing=True)
            begin.record()
            graphs[name].replay()
            end.record()
            end.synchronize()
            samples[name].append(begin.elapsed_time(end) * 1000 / calls)
    return samples


def benchmark_case(case, native, prefix, decode):
    gc.collect()
    torch_device_fn.empty_cache()
    torch.manual_seed(932)
    device = flaggems_vllm.device
    q, k, v = make_qkv(case, device)
    if isinstance(case, PrefixCase):
        phase = "prefix"
        slope = make_slope(case, device)
        initial = make_initial(case, device)
        baseline = prefill_baseline(case.t, initial)
        calls = 12 if case.t < 4096 else 6
        samples = _measure(
            {
                baseline: lambda: native_prefix(native, q, k, v, slope, initial),
                "flag_gems": lambda: prefix(q, k, v, slope, kv_history=initial),
            },
            calls,
        )
    else:
        phase = "decode"
        baseline = "vllm"
        slope, slots, initial = make_decode_inputs(case, device)
        cache = make_state(case, initial.size(0), device)
        calls = 32

        def reset():
            # Both graphs operate on the same physical cache. Reset before the event.
            cache.copy_(initial)

        samples = _measure(
            {
                baseline: lambda: native.linear_decode_forward_triton(
                    q, k, v, cache, slope, slots, case.block
                ),
                "flag_gems": lambda: decode(q, k, v, cache, slope, slots, case.block),
            },
            calls,
            reset,
        )

    times = {name: statistics.median(values) for name, values in samples.items()}
    return {
        "id": case_id(case),
        "phase": phase,
        "group": case.group,
        "baseline": baseline,
        "calls_per_replay": calls,
        "median_us": times,
        "samples_us": samples,
        "speedup": times[baseline] / times["flag_gems"],
    }


@pytest.fixture(scope="module")
def benchmark_results():
    results = {}
    yield results
    for dtype, rows in results.items():
        update_result("lightning_attention", {"dtype": dtype, "result": rows})


@pytest.mark.parametrize("case", PREFIX_CASES + DECODE_CASES, ids=case_id)
def test_lightning_attention_graph(case, request, benchmark_results):
    if request.config.getoption("--level") == "core" and case_id(case) not in _CORE:
        pytest.skip("comprehensive shape")
    native = pytest.importorskip("vllm.model_executor.layers.lightning_attn")
    row = benchmark_case(
        case,
        native,
        flaggems_vllm.lightning_attention,
        flaggems_vllm.lightning_attention_decode,
    )
    print("LIGHTNING_BENCH " + json.dumps(row), flush=True)
    bench_row = dict(
        row,
        shape_detail=row["id"],
        latency_base=row["median_us"][row["baseline"]] / 1000,
        latency=row["median_us"]["flag_gems"] / 1000,
    )
    benchmark_results.setdefault(str(case.dtype), []).append(bench_row)
