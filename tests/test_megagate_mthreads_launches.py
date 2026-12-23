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


"""Run with MEGAGATE_PROFILE_LAUNCHES=1 on an MP31 device with MUPTI."""

import json
import os

import pytest
import torch

import flaggems_vllm
from flaggems_vllm.runtime import torch_device_fn
from flaggems_vllm.runtime.backend._mthreads.ops.megagate import PROFILES

pytestmark = [
    pytest.mark.megagate,
    pytest.mark.skipif(
        os.environ.get("MEGAGATE_PROFILE_LAUNCHES") != "1",
        reason="set MEGAGATE_PROFILE_LAUNCHES=1 to collect MUPTI activities",
    ),
    pytest.mark.skipif(
        flaggems_vllm.vendor_name != "mthreads"
        or not torch_device_fn.is_available()
        or torch_device_fn.get_device_capability() != (3, 1),
        reason="requires MUSA MP31",
    ),
]


def test_megagate_mthreads_one_kernel_per_case(tmp_path):
    activities = torch.profiler.supported_activities()
    assert activities - {
        torch.profiler.ProfilerActivity.CPU
    }, "Torch profiler did not expose a GPU activity collector"
    activities = list(activities | {torch.profiler.ProfilerActivity.CPU})

    contexts = []
    calls = {}
    try:
        for name, spec in PROFILES.items():
            context = flaggems_vllm.create_megagate_context(profile=name)
            contexts.append(context)
            # Use slices of one activation per profile to limit memory while
            # all exact shapes are prepared outside the profiler session.
            x = torch.zeros(
                (max(spec.supported_tokens), spec.hidden),
                dtype=torch.bfloat16,
                device="musa",
            )
            rebound = x.clone()
            weight = torch.zeros(
                (spec.experts, spec.hidden), dtype=torch.bfloat16, device=x.device
            )
            bias = (
                torch.zeros((spec.experts,), dtype=torch.float32, device=x.device)
                if spec.uses_correction_bias
                else None
            )
            for tokens in spec.supported_tokens:
                inputs = x[:tokens], weight, bias
                context.prepare(*inputs)
                flaggems_vllm.megagate(*inputs, context=context)
                label = f"megagate_{name}_t{tokens}"
                calls[label] = ((rebound[:tokens], weight, bias), context)
        torch_device_fn.synchronize()

        trace = tmp_path / "megagate_launches.json"
        warmup_args, warmup_context = next(iter(calls.values()))
        with torch.profiler.profile(activities=activities) as profile:
            flaggems_vllm.megagate(*warmup_args, context=warmup_context)
            torch_device_fn.synchronize()
            for label, (inputs, context) in calls.items():
                with torch.profiler.record_function(label):
                    flaggems_vllm.megagate(*inputs, context=context)
                    torch_device_fn.synchronize()
            # Drain the last range before stopping MUPTI.
            flaggems_vllm.megagate(*warmup_args, context=warmup_context)
            torch_device_fn.synchronize()
        profile.export_chrome_trace(str(trace))
    finally:
        for context in contexts:
            context.close()

    _assert_one_kernel_per_case(trace, calls)


def _assert_one_kernel_per_case(trace, labels):
    events = json.loads(trace.read_text())["traceEvents"]
    # Torch-MUSA 2.9 emits only the CPU record_function range. Synchronizing
    # inside each range makes its time bounds cover the completed GPU work.
    annotation_category = "gpu_user_annotation"
    if not any(
        event.get("ph") == "X"
        and event.get("cat") == annotation_category
        and event.get("name") in labels
        for event in events
    ):
        annotation_category = "user_annotation"
    hardware_events = [
        event
        for event in events
        if event.get("ph") == "X"
        and event.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")
    ]
    failures = []
    for label in labels:
        ranges = [
            (event["ts"], event["ts"] + event["dur"])
            for event in events
            if event.get("ph") == "X"
            and event.get("cat") == annotation_category
            and event.get("name") == label
        ]
        active = [
            (event["cat"], event["name"])
            for event in hardware_events
            if any(
                event["ts"] >= begin - 0.01 and event["ts"] + event["dur"] <= end + 0.01
                for begin, end in ranges
            )
        ]
        kernels = [name for category, name in active if category == "kernel"]
        print(
            json.dumps(
                {"case": label, "kernels": kernels, "activity_count": len(active)}
            ),
            flush=True,
        )
        if len(active) != 1 or len(kernels) != 1:
            failures.append(
                f"{label}: expected one GPU kernel activity, observed {active}"
            )
    assert not failures, "\n".join(failures) + f"\nMUPTI trace: {trace}"
