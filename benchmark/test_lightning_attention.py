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

import pytest
import torch

import flaggems_vllm
from benchmark.base import Benchmark, do_bench_cudagraph
from benchmark.conftest import update_result
from flaggems_vllm.runtime import torch_device_fn
from tests.test_lightning_attention import configure_metax_prefill  # noqa: F401
from tests.test_lightning_attention import (
    DECODE_CASES,
    IS_ASCEND,
    IS_MTHREADS,
    IS_THEAD,
    PREFIX_CASES,
    PrefixCase,
    assert_relative,
    case_id,
    make_decode_inputs,
    make_initial,
    make_qkv,
    make_slope,
    make_state,
    native_prefix,
    needs_kv_barrier,
    prefix_reference,
)

pytestmark = pytest.mark.skipif(
    (
        flaggems_vllm.vendor_name
        not in {"ascend", "hygon", "metax", "mthreads", "nvidia", "thead"}
        and flaggems_vllm.vendor_name != "enflame"
    )
    or not hasattr(flaggems_vllm, "lightning_attention")
    or not hasattr(flaggems_vllm, "lightning_attention_decode"),
    reason="requires a Lightning Attention backend with shared benchmarks",
)


class LightningAttentionBenchmark(Benchmark):
    """Time a provider on a fixed input, with state restoration between replays."""

    def samples_us(self, reset, calls, mode, warmup, rounds):
        if reset is not None:
            reset()
        if mode != "cudagraph":
            return [self.get_latency(self.torch_op) * 1000]

        # Amortize graph launch overhead. Decode mutates a single cache across
        # the captured steps, starting each timed replay from the same inputs.
        def run_steps():
            for _ in range(calls - 1):
                self.torch_op()
            return self.torch_op()

        latencies = do_bench_cudagraph(
            run_steps,
            replay_count=rounds,
            warmup_replay_count=warmup,
            before_replay=reset,
            return_mode="all",
        )
        return [ms * 1000 / calls for ms in latencies]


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
        if IS_THEAD:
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

        if IS_THEAD or include_torch:
            # All benchmark slots are active and distinct.
            indices = slots.long()

            def torch_decode():
                old = cache.index_select(0, indices).float()
                state = torch.exp(-slope.reshape(1, -1, 1, 1)) * old
                state = (
                    state + k[:, :, 0, :, None].float() * v[:, :, 0, None, :].float()
                )
                out = (q.float() @ state).reshape(case.b, -1).to(q.dtype)
                cache.index_copy_(0, indices, state.to(cache.dtype))
                return out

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
    op = "lightning_attention" if phase == "prefix" else "lightning_attention_decode"
    samples = {
        name: LightningAttentionBenchmark(op, fn).samples_us(
            reset, repeats[name], mode, warmup, rounds
        )
        for name, fn in fns.items()
    }
    times = {name: statistics.median(values) for name, values in samples.items()}
    provider = next(iter(candidates))
    row = dict(
        id=case_id(case),
        shape_detail=case_id(case),
        shape=list(q.shape),
        dtype=str(case.dtype).split(".")[-1],
        state_dtype=str(case.state_dtype).split(".")[-1],
        timing=mode,
        baseline=baseline,
        latency_base=times[baseline] / 1000,
        latency=times[provider] / 1000,
        speedup=times[baseline] / times[provider],
        phase=phase,
        group=case.group,
    )
    if not IS_THEAD:
        row[f"vllm_over_{provider}"] = row["speedup"]
    row[f"torch_over_{provider}"] = (
        times["torch"] / times[provider] if "torch" in times else None
    )
    row["median_us" if mode == "cudagraph" else "latency_us"] = times
    if mode == "cudagraph" and (provider == "hygon" or IS_MTHREADS):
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
        if mode == "cudagraph":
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
