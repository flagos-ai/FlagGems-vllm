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
"""Pinned gptq_shuffle workloads and vLLM-native resolution.

vLLM's native path is ``torch.ops._C.gptq_shuffle`` from
``csrc/quantization/gptq/shuffle.cu`` (invoked by
``vllm._custom_ops.gptq_shuffle``). It mutates a contiguous int32 packed GPTQ
weight tensor in place. ``native()`` resolves and returns that compiled CUDA op
directly; if unavailable, it returns ``None`` with
``NATIVE_UNAVAILABLE_REASON`` set and no local substitute is used.
"""

import importlib
from functools import lru_cache
from importlib import metadata
from typing import NamedTuple

import torch

OP_NAME = "gptq_shuffle"
DTYPES = [torch.int32]
IS_INPLACE = True
MUTATED_INPUTS = (0,)

NATIVE_MODULE = "vllm._custom_ops"
NATIVE_OP = "gptq_shuffle"
NATIVE_QUALIFIED = "_C::gptq_shuffle"
NATIVE_HOST_LAYER = "vllm._custom_ops.gptq_shuffle"
NATIVE_UNAVAILABLE_REASON = None
NATIVE_ARTIFACT = None

SUPPORTED_BITS = (2, 3, 4, 8)


class Workload(NamedTuple):
    name: str
    scenario: str
    rows: int
    cols: int
    bit: int = 4
    seed: int = 0

    @property
    def num_words(self) -> int:
        return self.rows * self.cols


SMALL_WORKLOADS = (
    # small layers and individual MoE expert matrices
    Workload("small_k2048_n4096", "small", 256, 4096, 4, 0),
    Workload("small_k4096_n4096", "small", 512, 4096, 4, 1),
    Workload("small_k4096_n11008", "small", 512, 11008, 4, 2),
    Workload("small_k4096_n14336", "small", 512, 14336, 4, 3),
    Workload("small_k4096_n32000", "small", 512, 32000, 4, 4),
    Workload("small_k2048_n4096_2bit", "small", 256, 4096, 2, 14),
    Workload("small_k768_n4096_3bit", "small", 96, 4096, 3, 15),
    Workload("small_k2048_n4096_8bit", "small", 256, 4096, 8, 16),
)

MEDIUM_WORKLOADS = (
    # typical 7B/13B linear-layer weight shapes
    Workload("medium_k8192_n4096", "medium", 1024, 4096, 4, 5),
    Workload("medium_k11008_n4096", "medium", 1376, 4096, 4, 6),
    Workload("medium_k16384_n4096", "medium", 2048, 4096, 4, 7),
    Workload("medium_k8192_n8192", "medium", 1024, 8192, 4, 8),
    Workload("medium_k8192_n11008", "medium", 1024, 11008, 4, 9),
    Workload("medium_k8192_n4096_2bit", "medium", 1024, 4096, 2, 17),
    Workload("medium_k6144_n11008_3bit", "medium", 768, 11008, 3, 18),
)

LARGE_WORKLOADS = (
    # large hidden dimensions and wide projection matrices
    Workload("large_k32768_n4096", "large", 4096, 4096, 4, 10),
    Workload("large_k16384_n8192", "large", 2048, 8192, 4, 11),
    Workload("large_k11008_n11008", "large", 1376, 11008, 4, 12),
    Workload("large_k16384_n11008", "large", 2048, 11008, 4, 13),
    Workload("large_k32768_n4096_2bit", "large", 4096, 4096, 2, 19),
    Workload("large_k24576_n4096_3bit", "large", 3072, 4096, 3, 20),
    Workload("large_k32768_n4096_8bit", "large", 4096, 4096, 8, 21),
)

WORKLOADS = SMALL_WORKLOADS + MEDIUM_WORKLOADS + LARGE_WORKLOADS
PERF_CASES = {workload.name: workload for workload in WORKLOADS}
_WORKLOAD_BY_NAME = PERF_CASES
_PROBE_WORKLOAD = Workload("probe", "probe", 8, 32, 4, 0)


def _workload(binding) -> Workload:
    if isinstance(binding, Workload):
        workload = binding
    else:
        if not isinstance(binding, dict):
            raise ValueError(f"outside the pinned gptq_shuffle grid: {binding}")
        name = binding.get("name", binding.get("case"))
        workload = PERF_CASES.get(name)
        if workload is None:
            raise ValueError(f"outside the pinned gptq_shuffle grid: {binding}")
        fields = {key: value for key, value in binding.items() if key != "case"}
        if fields and fields != {"name": name}:
            try:
                matches = workload == Workload(**fields)
            except TypeError:
                matches = False
            if not matches:
                raise ValueError(f"outside the pinned gptq_shuffle grid: {binding}")
    if workload.rows < 0 or workload.cols < 0:
        raise ValueError(f"invalid gptq_shuffle workload: {workload}")
    if workload.bit not in SUPPORTED_BITS:
        raise ValueError(f"invalid bit width: {workload.bit}")
    if workload.bit == 3 and workload.rows % 3 != 0:
        raise ValueError(f"bit=3 requires rows divisible by 3: {workload}")
    return workload


def _device_type(device):
    try:
        return torch.device(device).type
    except (RuntimeError, TypeError, ValueError):
        return str(device).split(":", 1)[0]


@lru_cache(maxsize=1)
def native():
    """Resolve vLLM's compiled torch.ops._C.gptq_shuffle."""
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


def _make_weight(rows, cols, dtype, seed, device):
    if dtype != torch.int32:
        raise ValueError(f"gptq_shuffle workloads require int32, got {dtype}")
    generator = torch.Generator(device="cpu").manual_seed(seed + 20261223)
    weight = torch.randint(
        -(2**31),
        2**31,
        (rows, cols),
        generator=generator,
        dtype=torch.int32,
    )
    return weight.to(device)


def make_inputs(workload, dtype=DTYPES[0], device="cuda"):
    """Build pinned-workload operator arguments (2 positional args)."""
    workload = _workload(workload)
    device = torch.device(device)
    weight = _make_weight(workload.rows, workload.cols, dtype, workload.seed, device)
    return (weight, workload.bit)


def make_case(
    *,
    device="cuda",
    rows=0,
    cols=0,
    bit=4,
    dtype=DTYPES[0],
    q_weight=None,
    seed=0,
):
    """Build functional-test arguments with explicit shape and bit width."""
    device = torch.device(device)
    if q_weight is not None:
        if not isinstance(q_weight, torch.Tensor):
            raise TypeError("q_weight must be a torch.Tensor")
        rows, cols = q_weight.shape if q_weight.dim() == 2 else (rows, cols)
        dtype = q_weight.dtype
        weight = q_weight
    else:
        weight = _make_weight(rows, cols, dtype, seed, device)
    return (weight, bit)


def _to_signed_int32(values):
    values = values & 0xFFFFFFFF
    values = torch.where(values >= 2**31, values - 2**32, values)
    return values.to(torch.int32)


def torch_reference(q_weight, bit):
    """Return the eagerly shuffled tensor matching the vLLM CUDA kernels."""
    if q_weight.dtype != torch.int32:
        raise ValueError(f"q_weight must be int32, got {q_weight.dtype}")
    if q_weight.dim() != 2:
        raise ValueError(f"q_weight must be 2D, got {q_weight.dim()}D")
    if bit not in SUPPORTED_BITS:
        raise ValueError(f"bit must be one of {SUPPORTED_BITS}, got {bit}")
    if bit == 8:
        return q_weight.clone()

    rows, cols = q_weight.shape
    if bit in (2, 4):
        x = q_weight.to(torch.int64) & 0xFFFFFFFF
        qa = x.clone()
        qb = torch.zeros_like(x)
        if bit == 4:
            for i in range(4):
                qa0 = qa & 0xF
                qa1 = (qa >> 4) & 0xF
                qa = qa >> 8
                qb |= qa0 << (i * 4)
                qb |= qa1 << (i * 4 + 16)
        else:
            for i in range(8):
                qa0 = qa & 0x3
                qa1 = (qa >> 2) & 0x3
                qa = qa >> 4
                qb |= qa0 << (i * 2)
                qb |= qa1 << (i * 2 + 16)
        return _to_signed_int32(qb)

    if rows % 3 != 0:
        raise ValueError(
            f"bit=3 shuffle requires q_weight rows divisible by 3, got {rows}"
        )
    groups = rows // 3
    x = q_weight.reshape(groups, 3, cols).to(torch.int64) & 0xFFFFFFFF
    qa, qb, qc = x[:, 0], x[:, 1], x[:, 2]
    qd = qc >> 26
    qc = (qc << 4) | (qb >> 28)
    qb = (qb << 2) | (qa >> 30)
    za = torch.zeros_like(qa)
    zb = torch.zeros_like(qa)
    zc = torch.zeros_like(qa)
    for i in range(5):
        t0 = qa & 0x7
        t1 = (qa >> 3) & 0x7
        qa = qa >> 6
        za |= (t0 << (i * 3)) | (t1 << (i * 3 + 16))
        t0 = qb & 0x7
        t1 = (qb >> 3) & 0x7
        qb = qb >> 6
        zb |= (t0 << (i * 3)) | (t1 << (i * 3 + 16))
        t0 = qc & 0x7
        t1 = (qc >> 3) & 0x7
        qc = qc >> 6
        zc |= (t0 << (i * 3)) | (t1 << (i * 3 + 16))
    za |= ((qd & 0x1) >> 0) << 15
    zb |= ((qd & 0x2) >> 1) << 15
    zc |= ((qd & 0x4) >> 2) << 15
    za |= ((qd & 0x8) >> 3) << 31
    zb |= ((qd & 0x10) >> 4) << 31
    zc |= ((qd & 0x20) >> 5) << 31
    out = torch.stack((za, zb, zc), dim=1).reshape(rows, cols)
    return _to_signed_int32(out)


def shape_detail(workload):
    workload = _workload(workload)
    return {
        "baseline_key": (
            f"{workload.scenario}-{workload.name}"
            f"-r{workload.rows}-c{workload.cols}-b{workload.bit}"
            f"-s{workload.seed}"
        ),
        "scenario": workload.scenario,
        "workload": workload.name,
        "rows": workload.rows,
        "cols": workload.cols,
        "num_words": workload.num_words,
        "bit": workload.bit,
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
            "q_weight": {
                "shape": [workload.rows, workload.cols],
                "dtype": str(dtype),
                "stride": [workload.cols, 1],
                "storage_offset": 0,
            },
            "bit": {"scalar": workload.bit},
        },
        "outputs": {
            "q_weight": {
                "shape": [workload.rows, workload.cols],
                "dtype": str(dtype),
                "inplace": True,
                "aliases": "q_weight",
            }
        },
        "dims": {
            "rows": workload.rows,
            "cols": workload.cols,
            "num_words": workload.num_words,
            "bit": workload.bit,
        },
        "mutation": ["q_weight"],
        "host_work": "native in-place GPTQ packed-weight shuffle kernel",
    }
