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

import importlib.util
import math
from importlib import metadata

import torch

WARMUP_CALLS = 10
TIMED_CALLS = 50
TIMING_PROTOCOL = "no-graph-device-event-reset-outside-10warmup-50sample-mean"

ASCEND_PROFILER_API = "triton.backends.ascend.testing.do_bench_npu"
ASCEND_WARMUP_CALLS = 5
ASCEND_TIMED_CALLS = 30
ASCEND_PROFILER_PROTOCOL = "no-graph-npu-profiler-5warmup-30active-kernel-mean"
ASCEND_PROFILER_TIMING = dict(
    timing_device="Ascend NPU profiler",
    timing_api=ASCEND_PROFILER_API,
    timing_protocol=ASCEND_PROFILER_PROTOCOL,
    warmup_calls=ASCEND_WARMUP_CALLS,
    timed_calls=ASCEND_TIMED_CALLS,
    aggregation="mean",
    clear_l2_cache=False,
    timing_scope="sum of device-kernel durations per operator call",
    sample_count=ASCEND_TIMED_CALLS,
    samples_available=False,
)


def ascend_profiler_latency(fn):
    """Return the mean device-kernel time per call in milliseconds."""
    from triton.backends.ascend.testing import do_bench_npu

    latency = float(
        do_bench_npu(
            fn,
            warmup=ASCEND_WARMUP_CALLS,
            active=ASCEND_TIMED_CALLS,
            clear_l2_cache=False,
        )
    )
    if not math.isfinite(latency) or latency <= 0:
        raise ValueError(
            f"Ascend do_bench_npu returned an invalid kernel latency: {latency}"
        )
    return latency


def event_samples(fn, device_fn, reset=None):
    """Return 50 Event samples in ms after 10 warmups, excluding state resets.

    Accepts torch.cuda (NVIDIA/PPU/MetaX/Hygon), torch.musa, and torch.npu.
    Uses no Graph or CLI duration budgets.
    """
    reset = reset or (lambda: None)
    start = device_fn.Event(enable_timing=True)
    end = device_fn.Event(enable_timing=True)
    samples = []
    try:
        for _ in range(WARMUP_CALLS):
            reset()
            fn()
        device_fn.synchronize()
        for _ in range(TIMED_CALLS):
            reset()
            device_fn.synchronize()
            start.record()
            fn()
            end.record()
            end.synchronize()
            samples.append(start.elapsed_time(end))
    finally:
        reset()
        device_fn.synchronize()
    if not all(math.isfinite(t) and t > 0 for t in samples):
        raise ValueError("Device Event samples must be positive and finite")
    return samples


def SkipVersion(module_name, pattern):
    if importlib.util.find_spec(module_name) is None:
        return True

    op = pattern[0]
    assert op in ("=", "<", ">"), f"Invalid comparison operator: {op}"
    try:
        M, N = pattern[1:].split(".")
        M, N = int(M), int(N)
    except Exception:
        raise ValueError("Cannot parse version number from pattern.")

    try:
        version = metadata.version(module_name)
        major, minor = map(int, version.split(".")[:2])
    except Exception:
        raise ImportError(f"Cannot determine version of module: {module_name}")

    if op == "=":
        return major == M and minor == N

    if op == "<":
        return (major, minor) < (M, N)

    return (major, minor) > (M, N)


def generate_tensor_input(shape, dtype, device):
    from . import consts

    if dtype in consts.FLOAT_DTYPES:
        return torch.randn(shape, dtype=dtype, device=device)

    if dtype in consts.INT_DTYPES:
        return torch.randint(
            torch.iinfo(dtype).min,
            torch.iinfo(dtype).max,
            shape,
            dtype=dtype,
            device="cpu",
        ).to(device)

    if dtype in consts.BOOL_DTYPES:
        return torch.randint(0, 2, size=shape, dtype=dtype, device="cpu").to(device)

    if dtype in consts.COMPLEX_DTYPES:
        return torch.randn(shape, dtype=dtype, device=device)


def binary_input_fn(shape, dtype, device):
    inp1 = generate_tensor_input(shape, dtype, device)
    inp2 = generate_tensor_input(shape, dtype, device)
    yield inp1, inp2


def unary_input_fn(shape, dtype, device):
    yield generate_tensor_input(shape, dtype, device),
