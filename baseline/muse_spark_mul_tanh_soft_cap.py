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
"""Pinned muse_spark_mul_tanh_soft_cap workloads and vLLM-native resolution.

vLLM's native path is ``torch.ops._C.muse_spark_mul_tanh_soft_cap`` from
``csrc/muse_spark_mul_tanh_soft_cap_kernel.cu`` (the low-level op invoked by
``vllm._custom_ops.muse_spark_mul_tanh_soft_cap``). It takes a preallocated
float32 ``out`` and a contiguous float32/float16/bfloat16 ``input`` and writes
``soft_cap_temp * tanh(input * multiplier / soft_cap_temp)`` in fp32.
``native()`` resolves that compiled CUDA op directly; if unavailable it returns
``None`` with ``NATIVE_UNAVAILABLE_REASON`` set and no local substitute is used.
"""

import importlib
from functools import lru_cache
from importlib import metadata
from typing import NamedTuple

import torch

OP_NAME = "muse_spark_mul_tanh_soft_cap"
DTYPES = [torch.float16, torch.bfloat16, torch.float32]
IS_INPLACE = True
# Only out (arg 0) is written; repeated calls write identical values and out is
# never read as input.
IDEMPOTENT_MUTATION = True
MUTATED_INPUTS = (0,)

NATIVE_MODULE = "vllm._custom_ops"
NATIVE_OP = "muse_spark_mul_tanh_soft_cap"
NATIVE_QUALIFIED = "_C::muse_spark_mul_tanh_soft_cap"
NATIVE_HOST_LAYER = "vllm._custom_ops.muse_spark_mul_tanh_soft_cap"
NATIVE_UNAVAILABLE_REASON = None
NATIVE_ARTIFACT = None


class Workload(NamedTuple):
    name: str
    scenario: str
    num_tokens: int
    vocab_size: int
    multiplier: float = 1.2
    soft_cap_temp: float = 30.0
    seed: int = 0

    @property
    def numel(self) -> int:
        return self.num_tokens * self.vocab_size


SMALL_WORKLOADS = (
    # single-request and tiny decode batches
    Workload("small_decode_1_202048", "small", 1, 202048, 1.2, 30.0, 0),
    Workload("small_decode_2_202048", "small", 2, 202048, 1.2, 30.0, 1),
    Workload("small_decode_4_202048", "small", 4, 202048, 1.2, 30.0, 2),
    Workload("small_decode_8_202048", "small", 8, 202048, 1.2, 30.0, 3),
    Workload("small_decode_16_202048", "small", 16, 202048, 1.2, 30.0, 4),
)

MEDIUM_WORKLOADS = (
    # online-serving prefill concurrency
    Workload("medium_prefill_32_202048", "medium", 32, 202048, 1.2, 30.0, 5),
    Workload("medium_prefill_64_202048", "medium", 64, 202048, 1.2, 30.0, 6),
    Workload("medium_prefill_128_202048", "medium", 128, 202048, 1.2, 30.0, 7),
    Workload("medium_prefill_256_202048", "medium", 256, 202048, 1.2, 30.0, 8),
    Workload("medium_prefill_64_151936", "medium", 64, 151936, 1.1, 20.0, 9),
)

LARGE_WORKLOADS = (
    # large prefill batches and wide vocabularies
    Workload("large_prefill_512_202048", "large", 512, 202048, 1.2, 30.0, 10),
    Workload("large_prefill_512_151936", "large", 512, 151936, 1.1, 20.0, 11),
    Workload("large_prefill_256_128256", "large", 256, 128256, 1.2, 30.0, 12),
    Workload("large_prefill_128_128256", "large", 128, 128256, 1.2, 30.0, 13),
)

WORKLOADS = SMALL_WORKLOADS + MEDIUM_WORKLOADS + LARGE_WORKLOADS
PERF_CASES = {workload.name: workload for workload in WORKLOADS}
_WORKLOAD_BY_NAME = PERF_CASES
_PROBE_WORKLOAD = Workload("probe", "probe", 1, 64, 1.2, 30.0, 0)


def _workload(binding) -> Workload:
    if isinstance(binding, Workload):
        workload = binding
    else:
        if not isinstance(binding, dict):
            raise ValueError(
                f"outside the pinned muse_spark_mul_tanh_soft_cap grid: {binding}"
            )
        name = binding.get("name", binding.get("case"))
        workload = PERF_CASES.get(name)
        if workload is None:
            raise ValueError(
                f"outside the pinned muse_spark_mul_tanh_soft_cap grid: {binding}"
            )
        fields = {key: value for key, value in binding.items() if key != "case"}
        if fields and fields != {"name": name}:
            try:
                matches = workload == Workload(**fields)
            except TypeError:
                matches = False
            if not matches:
                raise ValueError(
                    f"outside the pinned muse_spark_mul_tanh_soft_cap grid: {binding}"
                )
    if workload.num_tokens < 0 or workload.vocab_size < 0:
        raise ValueError(f"invalid muse_spark_mul_tanh_soft_cap workload: {workload}")
    if workload.soft_cap_temp == 0.0:
        raise ValueError(f"soft_cap_temp must be nonzero: {workload}")
    return workload


def _device_type(device):
    try:
        return torch.device(device).type
    except (RuntimeError, TypeError, ValueError):
        return str(device).split(":", 1)[0]


@lru_cache(maxsize=1)
def native():
    """Resolve vLLM's compiled torch.ops._C.muse_spark_mul_tanh_soft_cap."""
    global NATIVE_UNAVAILABLE_REASON, NATIVE_ARTIFACT
    try:
        importlib.import_module(NATIVE_MODULE)
    except Exception as exc:
        NATIVE_UNAVAILABLE_REASON = f"{NATIVE_MODULE}: {type(exc).__name__}: {exc}"
        return None
    op = getattr(getattr(torch.ops, "_C", None), NATIVE_OP, None)
    if not callable(op):
        NATIVE_UNAVAILABLE_REASON = (
            f"{NATIVE_MODULE}: torch.ops._C.{NATIVE_OP} is not callable"
        )
        return None
    try:
        has_cuda = torch._C._dispatch_has_kernel_for_dispatch_key(
            NATIVE_QUALIFIED, "CUDA"
        )
    except Exception as exc:
        NATIVE_UNAVAILABLE_REASON = (
            f"{NATIVE_QUALIFIED}: dispatch check failed: "
            f"{type(exc).__name__}: {exc}"
        )
        return None
    if not has_cuda:
        NATIVE_UNAVAILABLE_REASON = (
            f"{NATIVE_QUALIFIED} has no CUDA kernel in this vLLM build"
        )
        return None

    NATIVE_UNAVAILABLE_REASON = None
    NATIVE_ARTIFACT = {
        "resolved_api": f"torch.ops._C.{NATIVE_OP}",
        "host_layer": NATIVE_HOST_LAYER,
        "callable_module": getattr(op, "__module__", None),
    }
    try:
        NATIVE_ARTIFACT["vllm_version"] = metadata.version("vllm")
    except Exception as exc:
        NATIVE_ARTIFACT["version_error"] = f"{type(exc).__name__}: {exc}"
    return op


def usable_native(device=None):
    """Return vLLM's native callable when runnable on this CUDA device."""
    global NATIVE_UNAVAILABLE_REASON
    target = "cuda" if device is None else device
    if _device_type(target) != "cuda":
        if NATIVE_UNAVAILABLE_REASON is None:
            NATIVE_UNAVAILABLE_REASON = (
                f"{NATIVE_MODULE}: native requires CUDA device, got {target}"
            )
        return None
    op = native()
    if op is None:
        return None
    try:
        args = make_inputs(_PROBE_WORKLOAD, DTYPES[0], target)
        op(*args)
        torch.cuda.synchronize(target)
    except Exception as exc:
        NATIVE_UNAVAILABLE_REASON = (
            f"{NATIVE_MODULE}: native probe failed: {type(exc).__name__}: {exc}"
        )
        return None
    NATIVE_UNAVAILABLE_REASON = None
    return op


def make_inputs(workload, dtype=DTYPES[0], device="cuda"):
    """Build pinned-workload operator arguments (4 positional args)."""
    workload = _workload(workload)
    if dtype not in DTYPES:
        raise ValueError(
            f"muse_spark_mul_tanh_soft_cap workloads require {DTYPES}, got {dtype}"
        )
    device = torch.device(device)
    generator = torch.Generator(device="cpu").manual_seed(workload.seed + 20261223)
    input_cpu = torch.randn(
        (workload.num_tokens, workload.vocab_size),
        generator=generator,
        dtype=torch.float32,
    ).to(dtype)
    input_tensor = input_cpu.to(device)
    out = torch.full(
        (workload.num_tokens, workload.vocab_size),
        float("nan"),
        dtype=torch.float32,
        device=device,
    )
    return (out, input_tensor, workload.multiplier, workload.soft_cap_temp)


def make_case(
    *,
    device="cuda",
    num_tokens=0,
    vocab_size=0,
    shape=None,
    dtype=DTYPES[0],
    out=None,
    input=None,
    multiplier=1.2,
    soft_cap_temp=30.0,
    seed=0,
):
    """Build functional-test arguments with explicit shape and scalars."""
    device = torch.device(device)
    if shape is None:
        shape = (num_tokens, vocab_size)
    if out is not None:
        if not isinstance(out, torch.Tensor):
            raise TypeError("out must be a torch.Tensor")
        if input is None:
            shape = tuple(out.shape)
        out_dtype = out.dtype
    else:
        out_dtype = torch.float32
    if input is not None:
        if not isinstance(input, torch.Tensor):
            raise TypeError("input must be a torch.Tensor")
        shape = tuple(input.shape)
        dtype = input.dtype
    if input is None:
        generator = torch.Generator(device="cpu").manual_seed(seed + 20261223)
        numel = 1
        for dim in shape:
            numel *= dim
        input_cpu = torch.randn(numel, generator=generator, dtype=torch.float32).to(
            dtype
        )
        input = input_cpu.reshape(shape).to(device)
    if out is None:
        out = torch.full(shape, float("nan"), dtype=out_dtype, device=device)
    return (out, input, multiplier, soft_cap_temp)


def torch_reference(out, input, multiplier, soft_cap_temp):
    """Eager fp32 reference with multiply-then-divide rounding."""
    x = input.to(torch.float32)
    scaled = (x * multiplier) / soft_cap_temp
    expected = soft_cap_temp * torch.tanh(scaled)
    if expected.numel() != out.numel():
        raise ValueError("out and input must have the same number of elements")
    return expected.reshape(out.shape) if expected.shape != out.shape else expected


def shape_detail(workload):
    workload = _workload(workload)
    return {
        "baseline_key": (
            f"{workload.scenario}-{workload.name}"
            f"-t{workload.num_tokens}-v{workload.vocab_size}"
            f"-m{workload.multiplier:g}-c{workload.soft_cap_temp:g}"
            f"-s{workload.seed}"
        ),
        "scenario": workload.scenario,
        "workload": workload.name,
        "num_tokens": workload.num_tokens,
        "vocab_size": workload.vocab_size,
        "numel": workload.numel,
        "multiplier": workload.multiplier,
        "soft_cap_temp": workload.soft_cap_temp,
        "seed": workload.seed,
    }


def grid():
    """One binding per pinned workload."""
    return [workload._asdict() for workload in WORKLOADS]


def key_shape(binding):
    return shape_detail(_workload(binding))["baseline_key"]


def build_inputs(binding, dtype, device):
    """Side-effect-free constructor for the baseline collector."""
    return make_inputs(_workload(binding), dtype, device), {}


def config(binding, dtype):
    """Static JSON identity for the collected row."""
    workload = _workload(binding)
    return {
        "inputs": {
            "out": {
                "shape": [workload.num_tokens, workload.vocab_size],
                "dtype": "torch.float32",
                "stride": [workload.vocab_size, 1],
                "storage_offset": 0,
                "inplace": True,
            },
            "input": {
                "shape": [workload.num_tokens, workload.vocab_size],
                "dtype": str(dtype),
                "stride": [workload.vocab_size, 1],
                "storage_offset": 0,
            },
            "multiplier": {"scalar": workload.multiplier},
            "soft_cap_temp": {"scalar": workload.soft_cap_temp},
        },
        "outputs": {
            "out": {
                "shape": [workload.num_tokens, workload.vocab_size],
                "dtype": "torch.float32",
                "inplace": True,
                "aliases": "out",
            }
        },
        "dims": {
            "num_tokens": workload.num_tokens,
            "vocab_size": workload.vocab_size,
            "numel": workload.numel,
        },
        "mutation": ["out"],
        "host_work": "native fused fp32 mul-tanh-soft-cap kernel",
    }
