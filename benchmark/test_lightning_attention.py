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

"""MiniMax Lightning Attention prefill benchmark."""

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
    IS_ASCEND,
    IS_MTHREADS,
    IS_THEAD,
    PREFIX_CASES,
    assert_relative,
    case_id,
    make_initial,
    make_qkv,
    make_slope,
    native_prefix,
    needs_kv_barrier,
    prefix_reference,
)

pytestmark = pytest.mark.skipif(
    flaggems_vllm.vendor_name
    not in {"ascend", "enflame", "hygon", "metax", "mthreads", "nvidia", "thead"}
    or not hasattr(flaggems_vllm, "lightning_attention"),
    reason="requires a supported Lightning Attention backend",
)

_CORE = {
    "p-minimax-tp8-b1h8t128d128e128",
    "p-minimax-tp8-b1h8t1024d128e128",
}


class AttentionBenchmark:
    """Select the backend and time all implementations of one attention case."""

    def __init__(self, case, request, core_cases):
        if (
            request.config.getoption("--level") == "core"
            and case_id(case) not in core_cases
        ):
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
        self.case = case
        self.mode = mode
        self.warmup = warmup
        self.rounds = rounds
        vendor = flaggems_vllm.vendor_name
        self.provider = {
            "nvidia": "tle",
            "thead": "triton",
            "mthreads": "flag_gems",
        }.get(vendor, vendor)

    def make_inputs(self):
        gc.collect()
        torch_device_fn.empty_cache()
        torch.manual_seed(932)
        return make_qkv(self.case, flaggems_vllm.device)

    def _samples_us(self, op, fn, calls, reset):
        if reset is not None:
            reset()
        if self.mode != "cudagraph":
            return [Benchmark(op, fn).get_latency(fn) * 1000]

        # Amortize graph launch overhead. Decode mutates a single cache across
        # the captured steps, starting each timed replay from the same inputs.
        def run_steps():
            for _ in range(calls - 1):
                fn()
            return fn()

        latencies = do_bench_cudagraph(
            run_steps,
            replay_count=self.rounds,
            warmup_replay_count=self.warmup,
            before_replay=reset,
            return_mode="all",
        )
        return [ms * 1000 / calls for ms in latencies]

    def run(self, op, phase, shape, fns, baseline, calls, *, reset=None):
        """Measure identical inputs for each provider and restore the cache outside timing."""
        case, provider, mode = self.case, self.provider, self.mode
        repeats = dict.fromkeys(fns, calls)
        if provider != "hygon" and "torch" in fns and getattr(case, "t", 1) >= 512:
            repeats["torch"] = 1
        samples = {
            name: self._samples_us(op, fn, repeats[name], reset)
            for name, fn in fns.items()
        }
        times = {name: statistics.median(values) for name, values in samples.items()}
        row = dict(
            id=case_id(case),
            shape_detail=case_id(case),
            shape=list(shape),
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
        print("LIGHTNING_BENCH " + json.dumps(row), flush=True)
        update_result(
            op, {"dtype": str(case.dtype), "result": [row]}, merge_by_dtype=True
        )


@pytest.mark.lightning_attention
@pytest.mark.parametrize("case", PREFIX_CASES, ids=case_id)
@torch.inference_mode()
def test_lightning_attention_benchmark(case, request):
    bench = AttentionBenchmark(case, request, _CORE)
    # THead compares to the recurrent reference (incoming state decays at t=0).
    native = None
    if not IS_THEAD:
        native_module = (
            "vllm_ascend.ops.triton.mamba.lightning_attn"
            if IS_ASCEND
            else "vllm.model_executor.layers.lightning_attn"
        )
        native = pytest.importorskip(native_module)

    device = flaggems_vllm.device
    q, k, v = bench.make_inputs()
    fns = {}
    baseline = "torch" if IS_THEAD else "vllm"
    initial = make_initial(case, device)
    slope = make_slope(case, device)
    if not (IS_ASCEND or IS_MTHREADS):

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
    fns[bench.provider] = lambda: flaggems_vllm.lightning_attention(
        q, k, v, slope, kv_history=initial
    )
    calls = 12 if case.t < 4096 else 6
    if IS_THEAD:
        calls = 4 if case.t <= 256 else 1
        expected, expected_states = fns["torch"]()
        out, states = fns[bench.provider]()
        assert_relative(out, expected, 5e-4)
        assert_relative(states, expected_states, 0.001)
        del out, states, expected, expected_states

    bench.run("lightning_attention", "prefix", q.shape, fns, baseline, calls)
