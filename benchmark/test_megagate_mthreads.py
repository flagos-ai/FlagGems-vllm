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


"""Eager MUSA MegaGate operator timing with a paired vLLM MUSA baseline."""

import json
import os
import statistics

import pytest
import torch

import flaggems_vllm
from flaggems_vllm.runtime import torch_device_fn
from flaggems_vllm.runtime.backend._mthreads.ops.megagate import PROFILES

pytestmark = [
    pytest.mark.megagate,
    pytest.mark.skipif(
        flaggems_vllm.vendor_name != "mthreads"
        or not torch_device_fn.is_available()
        or torch_device_fn.get_device_capability() != (3, 1),
        reason="requires MUSA MP31",
    ),
]


def _event_sample(fn):
    start = torch_device_fn.Event(enable_timing=True)
    end = torch_device_fn.Event(enable_timing=True)
    start.record()
    for _ in range(100):
        fn()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) * 10  # ms per 100 calls -> us per call


_CASES = [
    (name, tokens)
    for name, profile in PROFILES.items()
    for tokens in profile.supported_tokens
]


@pytest.mark.parametrize(("profile", "tokens"), _CASES)
def test_megagate_mthreads(profile, tokens):
    grouped = profile == "dsv32"
    softplus = profile == "dsv4_flash"
    if grouped:
        grouped_router = pytest.importorskip(
            "vllm_musa.model_executor.layers.fused_moe.router.grouped_topk_router"
        )
    elif softplus:
        softplus_router = pytest.importorskip(
            "vllm_musa.jit_kernel.csrc.sqrtsoftplus_topk"
        )
    else:
        softmax_router = pytest.importorskip("vllm_musa.jit_kernel.csrc.topk")
    context = flaggems_vllm.create_megagate_context(profile=profile)
    spec = context.profile_spec
    seed = int(os.environ.get("MEGAGATE_BENCH_SEED", "2026"))
    generator = torch.Generator(device="musa").manual_seed(seed)
    x = torch.randn(
        (tokens, spec.hidden), device="musa", dtype=torch.bfloat16, generator=generator
    )
    weight = (
        torch.randn(
            (spec.experts, spec.hidden),
            device="musa",
            dtype=torch.bfloat16,
            generator=generator,
        )
        / spec.hidden**0.5
    )
    bias = (
        torch.randn((spec.experts,), device="musa", generator=generator) * 0.1
        if spec.uses_correction_bias
        else None
    )
    context.prepare(x, weight, bias)
    # Time both paths with the addresses used after prepare.
    x = x.clone()

    def baseline():
        if softplus:
            logits = torch.mm(x, weight.T, out_dtype=torch.float32)
            return softplus_router.sqrtsoftplus_topk(
                logits, bias, spec.topk, True, spec.routed_scaling_factor
            )[:2]
        logits = x @ weight.T
        if grouped:
            return grouped_router.grouped_topk(
                x,
                logits,
                spec.topk,
                True,
                8,
                4,
                "sigmoid",
                spec.routed_scaling_factor,
                bias,
            )
        weights = torch.empty((tokens, spec.topk), device=x.device, dtype=torch.float32)
        ids = torch.empty((tokens, spec.topk), device=x.device, dtype=torch.int32)
        softmax_router._topk_softmax_impl(weights, ids, logits, renormalize=True)
        return weights, ids

    def candidate():
        return flaggems_vllm.megagate(x, weight, bias, context=context)

    arms = (baseline, candidate)
    for _ in range(50):
        for arm in arms:
            arm()

    samples = ([], [])
    for order in ((0, 1, 1, 0), (1, 0, 0, 1), (0, 1, 1, 0), (1, 0, 0, 1), (0, 1, 1, 0)):
        for arm in order:
            samples[arm].append(_event_sample(arms[arm]))
    baseline_us, candidate_us = map(statistics.median, samples)
    print(
        json.dumps(
            {
                "profile": profile,
                "tokens": tokens,
                "seed": seed,
                "baseline_us": baseline_us,
                "candidate_us": candidate_us,
                "speedup": baseline_us / candidate_us,
            }
        ),
        flush=True,
    )
