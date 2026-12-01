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

"""CUDA Graph benchmarks for MiniMax Lightning Attention kernels."""

import gc
import json
import statistics

import pytest
import torch

import flaggems_vllm
from benchmark.conftest import update_result
from tests.test_linear_attention import (
    DECODE_CASES,
    PREFIX_CASES,
    PrefixCase,
    case_id,
    make_decode_inputs,
    make_initial,
    make_qkv,
    make_slope,
    make_state,
    native_prefix,
    prefix_reference,
)

pytestmark = pytest.mark.skipif(
    not hasattr(flaggems_vllm, "lightning_attention_decode"),
    reason="requires a Lightning Attention backend",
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
    return samples


def benchmark_case(case, native, candidates, include_torch=True):
    """Measure identical tensors, layouts, and state-update contract across providers."""
    gc.collect()
    torch.cuda.empty_cache()
    torch.manual_seed(932)
    device = flaggems_vllm.device
    q, k, v = make_qkv(case, device)
    fns = {}
    baseline = "vllm"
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
        if (
            flaggems_vllm.vendor_name == "hygon"
            and 0 < case.t <= 256
            and initial is not None
            and initial.dtype == torch.bfloat16
        ):
            baseline = "vllm_bf16_barrier"
        fns[baseline] = lambda: native_prefix(native, q, k, v, slope, initial)
        for name, (prefix, _) in candidates.items():
            fns[name] = lambda prefix=prefix: prefix(q, k, v, slope, kv_history=initial)
        calls = 12 if case.t < 4096 else 6
    else:
        phase = "decode"
        slope, slots, initial = make_decode_inputs(case, device)

        # Replay all graphs serially on the same physical cache buffer so L2/DRAM
        # footprint is identical across providers.
        cache = make_state(case, initial.size(0), device)

        def reset():
            cache.copy_(initial)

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
    repeats = {
        key: (1 if key == "torch" and getattr(case, "t", 1) >= 512 else calls)
        for key in fns
    }
    if "hygon" in candidates:
        repeats = dict.fromkeys(fns, calls)
    samples = _measure(fns, reset, repeats)
    times = {name: statistics.median(values) for name, values in samples.items()}
    provider = "hygon" if "hygon" in candidates else "tle"
    row = dict(
        id=case_id(case),
        phase=phase,
        group=case.group,
        median_us=times,
    )
    row[f"vllm_over_{provider}"] = times[baseline] / times[provider]
    row[f"torch_over_{provider}"] = (
        times["torch"] / times[provider] if "torch" in times else None
    )
    if provider == "hygon":
        # Device events bracket a single replay. Decode cache reset precedes
        # the start event; all providers repeat the same inputs and slots.
        row.update(baseline=baseline, calls_per_replay=calls, samples_us=samples)
    return row


_CORE = {
    "p-minimax-tp8-b1h8t128d128e128",
    "p-minimax-tp8-b1h8t1024d128e128",
    "d-minimax-tp8-b1h8t1d128e128",
    "d-minimax-tp8-b8h8t1d128e128",
}


@pytest.mark.parametrize("case", PREFIX_CASES + DECODE_CASES, ids=case_id)
def test_lightning_attention_cudagraph(case, request):
    if request.config.getoption("--level") == "core" and case_id(case) not in _CORE:
        pytest.skip("comprehensive shape")
    native = pytest.importorskip("vllm.model_executor.layers.lightning_attn")
    row = benchmark_case(
        case,
        native,
        {
            ("hygon" if flaggems_vllm.vendor_name == "hygon" else "tle"): (
                flaggems_vllm.lightning_attention,
                flaggems_vllm.lightning_attention_decode,
            )
        },
    )
    print("LIGHTNING_BENCH " + json.dumps(row), flush=True)
    update_result("lightning_attention_" + row["phase"], row)
