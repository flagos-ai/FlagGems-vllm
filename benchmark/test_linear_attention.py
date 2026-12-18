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

"""Multi-backend benchmarks for MiniMax Lightning Attention kernels."""

import gc
import json
import statistics
import time

import pytest
import torch

import flaggems_vllm
from benchmark.conftest import update_result
from flaggems_vllm.runtime import torch_device_fn
from tests.test_linear_attention import configure_metax_prefill  # noqa: F401
from tests.test_linear_attention import (
    DECODE_CASES,
    IS_ASCEND,
    IS_MTHREADS,
    IS_THEAD,
    PREFIX_CASES,
    PrefixCase,
    assert_relative,
    case_id,
    make_decode_inputs,
    make_graph,
    make_initial,
    make_qkv,
    make_slope,
    make_state,
    native_prefix,
    needs_kv_barrier,
    prefix_reference,
)

pytestmark = pytest.mark.skipif(
    flaggems_vllm.vendor_name
    not in {"ascend", "hygon", "metax", "mthreads", "nvidia", "thead"}
    or not hasattr(flaggems_vllm, "lightning_attention")
    or not hasattr(flaggems_vllm, "lightning_attention_decode"),
    reason="requires a Lightning Attention backend with shared benchmarks",
)


def _measure(fns, reset, repeats, mode, warmup, rounds):
    graphs = {}
    for name, fn in fns.items():
        if reset:
            reset()
        for _ in range(warmup):
            fn()
        if mode == "cudagraph" and reset:
            reset()
        torch_device_fn.synchronize()
        if mode == "cudagraph":
            graph = make_graph()
            with torch_device_fn.graph(graph):
                for _ in range(repeats[name]):
                    fn()
            graphs[name] = graph
    for graph in graphs.values():
        if reset:
            reset()
        for _ in range(1 if IS_THEAD else 3):
            graph.replay()
    torch_device_fn.synchronize()

    samples = {name: [] for name in fns}
    for round_idx in range(rounds):
        order = list(fns)
        shift = round_idx % len(order)
        order = order[shift:] + order[:shift]
        if len(order) > 2 and round_idx % 2:
            order.reverse()
        for name in order:
            if reset:
                reset()
            fn = fns[name]
            if mode == "operator":
                torch_device_fn.synchronize()
                start = time.perf_counter_ns()
                for _ in range(repeats[name]):
                    fn()
                torch_device_fn.synchronize()
                elapsed_us = (time.perf_counter_ns() - start) / 1000
            else:
                begin = torch_device_fn.Event(enable_timing=True)
                end = torch_device_fn.Event(enable_timing=True)
                begin.record()
                if graphs:
                    graphs[name].replay()
                else:
                    for _ in range(repeats[name]):
                        fn()
                end.record()
                end.synchronize()
                elapsed_us = begin.elapsed_time(end) * 1000
            samples[name].append(elapsed_us / repeats[name])
    return samples


@torch.inference_mode()
def benchmark_case(
    case,
    native,
    candidates,
    include_torch=True,
    *,
    mode="cudagraph",
    warmup=5,
    rounds=11,
):
    """Measure each provider with the same inputs and cache reset outside timing."""
    gc.collect()
    torch_device_fn.empty_cache()
    torch.manual_seed(932)
    device = flaggems_vllm.device
    q, k, v = make_qkv(case, device)
    fns = {}
    baseline = "torch" if IS_THEAD else "vllm"
    include_torch = include_torch and not (IS_ASCEND or IS_MTHREADS)
    if isinstance(case, PrefixCase):
        reset = None
        phase = "prefix"
        initial = make_initial(case, device)
        slope = make_slope(case, device)
        if include_torch or IS_THEAD:

            def torch_prefix():
                y, states = prefix_reference(q, k, v, slope, initial, torch.float32)
                return y.to(q.dtype), states

            fns["torch"] = torch_prefix
        if IS_ASCEND:
            fns[baseline] = lambda: native.lightning_attention_npu(
                q, k, v, slope, 256, initial
            )
        elif not IS_THEAD:
            if needs_kv_barrier(case.t, initial):
                baseline = "vllm_bf16_barrier"
            fns[baseline] = lambda: native_prefix(native, q, k, v, slope, initial)
        for name, (prefix, _) in candidates.items():
            fns[name] = lambda prefix=prefix: prefix(q, k, v, slope, kv_history=initial)
        calls = 12 if case.t < 4096 else 6
        if IS_ASCEND:
            calls = 8 if case.t <= 1024 else 3
        elif IS_THEAD:
            calls = 4 if case.t <= 256 else 1
            expected, expected_states = fns["torch"]()
            for name in candidates:
                out, states = fns[name]()
                assert_relative(out, expected, 5e-4)
                assert_relative(states, expected_states, 0.001)
                del out, states
            del expected, expected_states
    else:
        phase = "decode"
        active_only = IS_ASCEND or IS_THEAD
        slope, slots, initial = make_decode_inputs(
            case, device, active_only=active_only
        )
        # Use one physical cache across providers, including the high slot offsets.
        cache = make_state(case, case.cache_rows, device)
        live_cache = cache[-case.b :] if active_only else cache

        def reset():
            live_cache.copy_(initial)

        if IS_THEAD:
            indices = slots.long()

            def torch_decode():
                old = cache.index_select(0, indices).float()
                state = torch.exp(-slope.reshape(1, -1, 1, 1)) * old
                state = state + k[:, :, 0, :, None] * v[:, :, 0, None, :]
                out = (q @ state).reshape(case.b, -1)
                cache.index_copy_(0, indices, state.to(cache.dtype))
                return out

            fns["torch"] = torch_decode
        elif include_torch:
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
        if not IS_THEAD:
            fns[baseline] = lambda: native.linear_decode_forward_triton(
                q, k, v, cache, slope, slots, case.block
            )
        for name, (_, decode) in candidates.items():
            fns[name] = lambda decode=decode: decode(
                q, k, v, cache, slope, slots, case.block
            )
        calls = 32
        if IS_THEAD:
            calls = 8
            reset()
            ref = fns["torch"]()
            expected_cache = live_cache.clone()
            for name in candidates:
                reset()
                assert_relative(fns[name](), ref, 2e-4)
                assert_relative(live_cache, expected_cache, 2e-4)
            del ref, expected_cache

    repeats = dict.fromkeys(fns, calls)
    if "hygon" not in candidates and "torch" in fns and getattr(case, "t", 1) >= 512:
        repeats["torch"] = 1
    samples = _measure(fns, reset, repeats, mode, warmup, rounds)
    times = {name: statistics.median(values) for name, values in samples.items()}
    provider = next(iter(candidates))
    row = dict(
        id=case_id(case),
        shape_detail=case_id(case),
        shape=list(q.shape),
        dtype=str(case.dtype).split(".")[-1],
        state_dtype=str(case.state_dtype).split(".")[-1],
        timing="device_event" if mode == "kernel" else mode,
        baseline=baseline,
        latency_base=times[baseline] / 1000,
        latency=times[provider] / 1000,
        speedup=times[baseline] / times[provider],
        phase=phase,
        group=case.group,
        median_us=times,
    )
    if not IS_THEAD:
        row[f"vllm_over_{provider}"] = row["speedup"]
    row[f"torch_over_{provider}"] = (
        times["torch"] / times[provider] if "torch" in times else None
    )
    if provider == "hygon" or IS_MTHREADS:
        row.update(calls_per_replay=calls, samples_us=samples)
    return row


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
    mode = "cudagraph"
    warmup, rounds = 5, 11
    if IS_ASCEND or IS_THEAD:
        mode = request.config.getoption("--mode")
        if mode == "wrapper" or (IS_ASCEND and mode == "cudagraph"):
            pytest.skip(f"unsupported timing mode: {mode}")
        if IS_ASCEND:
            warmup = 3
            rounds = 9 if isinstance(case, PrefixCase) else 11
        else:
            warmup = min(int(request.config.getoption("--warmup")), 20)
            rounds = int(request.config.getoption("--iter"))
            assert warmup >= 1 and rounds >= 1

    # THead compares to the recurrent reference (incoming state decays at t=0).
    native = None
    if not IS_THEAD:
        native_module = (
            "vllm_ascend.ops.triton.mamba.lightning_attn"
            if IS_ASCEND and isinstance(case, PrefixCase)
            else "vllm.model_executor.layers.lightning_attn"
        )
        native = pytest.importorskip(native_module)
    vendor = flaggems_vllm.vendor_name
    provider = {"nvidia": "tle", "thead": "triton", "mthreads": "flag_gems"}.get(
        vendor, vendor
    )
    row = benchmark_case(
        case,
        native,
        {
            provider: (
                flaggems_vllm.lightning_attention,
                flaggems_vllm.lightning_attention_decode,
            )
        },
        mode=mode,
        warmup=warmup,
        rounds=rounds,
    )
    print("LIGHTNING_BENCH " + json.dumps(row), flush=True)
    op = (
        "lightning_attention_decode"
        if row["phase"] == "decode"
        else "lightning_attention"
    )
    update_result(op, {"dtype": str(case.dtype), "result": [row]}, merge_by_dtype=True)
