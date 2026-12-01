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

"""Graph replay latency and accuracy for the MiniMax workloads from PR #1490."""

import hashlib
import json
import statistics
from importlib.metadata import version
from pathlib import Path

import pytest
import torch
import triton

import flaggems_vllm
from benchmark.conftest import update_result
from benchmark.hygon_lightning_attn import _fwd_kv_reduce

pytestmark = pytest.mark.skipif(
    flaggems_vllm.vendor_name != "hygon" or not torch.cuda.is_available(),
    reason="requires a Hygon device with graph replay",
)

HEADS = 8
HEAD_DIM = 128
HISTORY_BLOCK = 256
DECODE_BLOCK = 32
CACHE_ROWS = 10749
SEED = 932
EAGER_WARMUPS = 5
GRAPH_WARMUPS = 3
TIMING_SAMPLES = 11
PREFILL_LENGTHS = (
    2,
    16,
    31,
    64,
    65,
    127,
    128,
    129,
    255,
    256,
    257,
    512,
    1023,
    1024,
    1025,
    1536,
    2048,
    4095,
    4096,
    4097,
    8191,
    8192,
    12185,
    16383,
    16384,
)
DECODE_BATCHES = (
    1,
    2,
    3,
    4,
    5,
    7,
    8,
    9,
    10,
    14,
    15,
    16,
    17,
    24,
    25,
    31,
    32,
    33,
    48,
    63,
    64,
    65,
    96,
    127,
    128,
)
# MiniMax-Text-01 TP8, rank zero, from PR #1490.
SLOPES = (
    0.91701323,
    0.84090483,
    0.77111316,
    0.70711386,
    0.64842629,
    0.59460950,
    0.54525936,
    0.50000501,
)


@pytest.fixture(scope="module")
def native():
    return pytest.importorskip("vllm.model_executor.layers.lightning_attn")


@pytest.fixture(scope="module")
def hygon_ops():
    from flaggems_vllm.runtime.backend._hygon.ops import (
        lightning_attention,
        linear_decode_forward_triton,
    )

    return lightning_attention, linear_decode_forward_triton


@pytest.fixture(scope="module")
def environment(native):
    return {
        "device": torch.cuda.get_device_name(),
        "arch": triton.runtime.driver.active.get_current_target().arch,
        "torch": torch.__version__,
        "flagtree": version("flagtree"),
        "vllm": version("vllm"),
        "vllm_lightning_attn_sha256": hashlib.sha256(
            Path(native.__file__).read_bytes()
        ).hexdigest(),
    }


def make_qkv(batch, tokens):
    return tuple(
        torch.randn(
            batch, HEADS, tokens, HEAD_DIM, device="cuda", dtype=torch.float32
        ).mul_(0.125)
        for _ in range(3)
    )


def make_slope():
    return torch.tensor(SLOPES, device="cuda", dtype=torch.float32).view(HEADS, 1, 1)


def make_state(rows):
    return torch.empty(
        rows, HEADS, HEAD_DIM, HEAD_DIM, device="cuda", dtype=torch.bfloat16
    )


def prefill_reference(q, k, v, slope, initial, dtype):
    """Dense causal attention within each vLLM history block."""
    q, k, v = (x.to(dtype) for x in (q, k, v))
    slope = slope.reshape(1, HEADS, 1, 1).to(dtype)
    state = initial.to(dtype)
    outputs, snapshots = [], []
    for start in range(0, q.size(2), HISTORY_BLOCK):
        stop = min(start + HISTORY_BLOCK, q.size(2))
        positions = torch.arange(stop - start, device=q.device)
        age = positions[:, None] - positions[None, :]
        weights = torch.exp(-slope * age.clamp_min(0)) * (age >= 0)
        qs, ks, vs = (x[:, :, start:stop] for x in (q, k, v))
        inner = ((qs @ ks.transpose(-1, -2)) * weights) @ vs
        outputs.append(inner + (qs @ state) * torch.exp(-slope * positions[:, None]))
        snapshots.append(state)
        tail = torch.exp(-slope * (len(positions) - 1 - positions[:, None])) * vs
        state = torch.exp(-slope * len(positions)) * state + ks.transpose(-1, -2) @ tail
    snapshots.append(state)
    return torch.cat(outputs, dim=2), torch.stack(snapshots, dim=2)


def decode_reference(q, k, v, slope, cache, slots, dtype):
    state = cache.index_select(0, slots).to(dtype)
    k = k[:, :, 0, :, None].to(dtype)
    v = v[:, :, 0, None, :].to(dtype)
    state = torch.exp(-slope.reshape(1, HEADS, 1, 1).to(dtype)) * state + k * v
    cache.index_copy_(0, slots, state.to(cache.dtype))
    return (q.to(dtype) @ state).reshape(q.size(0), HEADS * HEAD_DIM).to(q.dtype)


def relative_l2(actual, expected):
    assert actual.shape == expected.shape
    actual = actual.detach().cpu().double()
    expected = expected.double()
    return ((actual - expected).norm() / expected.norm().clamp_min(1e-12)).item()


def history_error(actual, expected):
    assert actual.shape == expected.shape
    assert actual.dtype == torch.float32
    return max(relative_l2(a, b) for a, b in zip(actual.unbind(2), expected.unbind(2)))


def measure_graphs(providers, calls, reset=None, *, return_samples=False):
    """Time one graph replay between device events, then divide by operator calls.

    Every provider captures the entire public call on identical inputs and uses
    the same unroll. Decode mutates the same cache for each step within a graph.
    A reset precedes each timed replay on the event stream. Input setup, JIT,
    capture, warmups, resets, accuracy checks and host sync are outside the events.
    """
    graphs = {}
    for name, fn in providers.items():
        if reset is not None:
            reset()
        for _ in range(EAGER_WARMUPS):
            fn()
        if reset is not None:
            reset()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for _ in range(calls):
                fn()
        graphs[name] = graph
    for graph in graphs.values():
        if reset is not None:
            reset()
        for _ in range(GRAPH_WARMUPS):
            graph.replay()
    torch.cuda.synchronize()

    samples = {name: [] for name in providers}
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    order = list(providers)
    for _ in range(TIMING_SAMPLES):
        for name in order:
            if reset is not None:
                reset()
            begin.record()
            graphs[name].replay()
            end.record()
            end.synchronize()
            samples[name].append(begin.elapsed_time(end) * 1000 / calls)
        order = order[1:] + order[:1]
    if return_samples:
        return samples
    return {name: statistics.median(values) for name, values in samples.items()}


def record_baseline(
    phase, batch, tokens, environment, samples_us, accuracy, baseline, calls
):
    for samples in samples_us.values():
        assert len(samples) == TIMING_SAMPLES and all(value > 0 for value in samples)
    median_us = {name: statistics.median(values) for name, values in samples_us.items()}
    row = {
        "phase": phase,
        "shape": [batch, HEADS, tokens, HEAD_DIM],
        "qkv_dtype": "float32",
        "state_dtype": "bfloat16",
        "seed": SEED,
        "environment": environment,
        "baseline": baseline,
        "speedup": median_us[baseline] / median_us["hygon"],
        "timing": {
            "interval": "device events around one full operator graph replay",
            "unit": "microseconds per operator call",
            "inputs": "same input tensors and decode slots repeated within each graph",
            "excluded": "Python operator calls, graph capture and allocator setup",
            "calls_per_replay": calls,
            "eager_warmups": EAGER_WARMUPS,
            "graph_warmups": GRAPH_WARMUPS,
            "samples": TIMING_SAMPLES,
            "decode_cache_reset": "before start event" if phase == "decode" else None,
        },
        "samples_us": samples_us,
        "median_us": median_us,
        "relative_l2": accuracy,
    }
    if phase == "decode":
        row.update(cache_rows=CACHE_ROWS, block_size=DECODE_BLOCK)
    print("LIGHTNING_BASELINE " + json.dumps(row), flush=True)
    update_result("lightning_attention_" + phase, row)


@pytest.mark.lightning_attention
@pytest.mark.parametrize("tokens", PREFILL_LENGTHS, ids=lambda t: f"T={t}")
def test_lightning_attention_prefill_baseline(
    tokens, request, native, hygon_ops, environment, monkeypatch
):
    if request.config.getoption("--level") == "core" and tokens not in (128, 257, 1024):
        pytest.skip("comprehensive workload")
    torch.manual_seed(SEED)
    q, k, v = make_qkv(1, tokens)
    slope = make_slope()
    initial = make_state(1).normal_(std=0.125)
    initial_cpu = initial.cpu()
    expected, expected_history = prefill_reference(
        q.cpu(), k.cpu(), v.cpu(), slope.cpu(), initial_cpu, torch.float64
    )

    def torch_prefill():
        y, history = prefill_reference(q, k, v, slope, initial, torch.float32)
        history[:, :, -1].copy_(history[:, :, -1].to(initial.dtype))
        return y, history

    baseline = "vllm_bf16_barrier" if tokens <= HISTORY_BLOCK else "vllm"

    def vllm_prefill():
        if tokens <= HISTORY_BLOCK:
            with monkeypatch.context() as patch:
                patch.setattr(native, "_fwd_kv_reduce", _fwd_kv_reduce)
                return native.lightning_attention(q, k, v, slope, kv_history=initial)
        return native.lightning_attention(q, k, v, slope, kv_history=initial)

    lightning_attention, _ = hygon_ops

    def hygon_prefill():
        return lightning_attention(q, k, v, slope, kv_history=initial)

    providers = {baseline: vllm_prefill, "hygon": hygon_prefill}
    accuracy = {}
    for name, fn in providers.items():
        output, history = fn()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            graph_output, graph_history = fn()
        errors = {"output": 0.0, "history": 0.0}
        for step in range(4):
            if step:
                graph.replay()
                output, history = graph_output, graph_history
            assert output.dtype == torch.float32
            y_err = relative_l2(output, expected)
            h_err = history_error(history, expected_history)
            assert y_err <= 0.0025 and h_err <= 0.003, (name, step, y_err, h_err)
            errors["output"] = max(errors["output"], y_err)
            errors["history"] = max(errors["history"], h_err)
        assert torch.equal(initial.cpu(), initial_cpu), name
        accuracy[name] = errors

    calls = 12 if tokens < 4096 else 6
    samples_us = measure_graphs(
        {**providers, "torch": torch_prefill}, calls, return_samples=True
    )
    record_baseline(
        "prefill", 1, tokens, environment, samples_us, accuracy, baseline, calls
    )


@pytest.mark.linear_decode_forward_triton
@pytest.mark.parametrize("batch", DECODE_BATCHES, ids=lambda b: f"B={b}")
def test_lightning_attention_decode_baseline(
    batch, request, native, hygon_ops, environment
):
    if request.config.getoption("--level") == "core" and batch not in (1, 8):
        pytest.skip("comprehensive workload")
    torch.cuda.empty_cache()
    torch.manual_seed(SEED)
    q, k, v = make_qkv(batch, 1)
    slope = make_slope()
    slots = torch.arange(
        CACHE_ROWS - batch, CACHE_ROWS, device="cuda", dtype=torch.int32
    )
    torch_slots = slots.long()
    initial = make_state(CACHE_ROWS).normal_(std=0.125)
    cache = make_state(CACHE_ROWS)

    def reset():
        cache.copy_(initial)

    def vllm_decode():
        return native.linear_decode_forward_triton(
            q, k, v, cache, slope, slots, DECODE_BLOCK
        )

    def torch_decode():
        return decode_reference(q, k, v, slope, cache, torch_slots, torch.float32)

    _, linear_decode_forward_triton = hygon_ops

    def hygon_decode():
        return linear_decode_forward_triton(q, k, v, cache, slope, slots, DECODE_BLOCK)

    providers = {"vllm": vllm_decode, "hygon": hygon_decode}
    qc, kc, vc, sc = (tensor.cpu() for tensor in (q, k, v, slope))
    cpu_slots = torch.arange(batch)
    expected_cache = initial[-batch:].cpu()
    expected_steps = []
    for _ in range(3):
        y = decode_reference(qc, kc, vc, sc, expected_cache, cpu_slots, torch.float64)
        expected_steps.append((y, expected_cache.clone()))

    accuracy = {}
    for name, fn in providers.items():
        reset()
        fn()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            graph_output = fn()
        errors = {"output": 0.0, "cache": 0.0}
        for mode in ("eager", "graph"):
            reset()
            for expected, state in expected_steps:
                if mode == "graph":
                    graph.replay()
                    output = graph_output
                else:
                    output = fn()
                assert output.dtype == torch.float32
                y_err = relative_l2(output, expected)
                c_err = relative_l2(cache[-batch:], state)
                assert y_err <= 0.0002 and c_err <= 0.0002, (name, mode, y_err, c_err)
                errors["output"] = max(errors["output"], y_err)
                errors["cache"] = max(errors["cache"], c_err)
        accuracy[name] = errors

    calls = 32
    samples_us = measure_graphs(
        {**providers, "torch": torch_decode}, calls, reset, return_samples=True
    )
    record_baseline(
        "decode", batch, 1, environment, samples_us, accuracy, "vllm", calls
    )
