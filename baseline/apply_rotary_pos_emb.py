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

"""Shared in-place RoPE workloads for the NVIDIA collector and benchmarks."""

import importlib
from pathlib import Path

import torch
import yaml

OP_NAME = "apply_rotary_pos_emb"
DTYPES = [torch.float16, torch.float32, torch.bfloat16]
IS_INPLACE = True
MUTATED_INPUTS = (1, 2)  # positions, query, key, head_size, cache, is_neox
NATIVE_UNAVAILABLE_REASON = None
VIEW_TOKENS = (1, 8, 16, 32, 64, 128, 256, 257, 2048, 8192)
HEAD_SIZE = 64
SHAPE_FILE = Path(__file__).resolve().parents[1] / "benchmark" / "core_shapes.yaml"


def native(vendor="nvidia", *, is_neox=True):
    """Resolve an in-place device kernel. The collector always uses NVIDIA."""
    global NATIVE_UNAVAILABLE_REASON
    NATIVE_UNAVAILABLE_REASON = None
    try:
        if vendor == "mthreads":
            op = importlib.import_module("vllm_musa.jit_kernel").rotary_embedding
        elif vendor == "ascend":
            # Flattening the padded interleaved Q heads would copy them and
            # the NPU kernel would update the copy instead of the original Q.
            if not is_neox:
                raise NotImplementedError("NPU RoPE needs contiguous heads")
            op = importlib.import_module("torch_npu")._npu_rotary_embedding
        elif vendor in ("nvidia", "thead", "hygon"):
            # Import vLLM for extension registration. The Python wrapper also
            # ships in empty wheels, so require the kernel it dispatches to.
            if not hasattr(torch.ops._C, "rotary_embedding"):
                importlib.import_module("vllm._custom_ops")
            op = torch.ops._C.rotary_embedding
            if not torch._C._dispatch_has_kernel_for_dispatch_key(
                "_C::rotary_embedding", "CUDA"
            ):
                raise RuntimeError("no CUDA dispatch kernel for _C::rotary_embedding")
        else:
            raise NotImplementedError(f"no native RoPE adapter for {vendor}")
        if not callable(op):
            raise TypeError("native rotary embedding is not callable")
        return op
    except (ImportError, AttributeError, OSError, RuntimeError, TypeError) as exc:
        NATIVE_UNAVAILABLE_REASON = f"{vendor}: {exc}"
        return None


def grid():
    shapes = yaml.safe_load(SHAPE_FILE.read_text())["RopeBenchmark"]["shapes"]
    return [{"length": n, "is_neox": True} for (n,) in shapes] + [
        {"length": n, "is_neox": False} for n in VIEW_TOKENS
    ]


def dtypes_for(binding):
    return DTYPES if binding["is_neox"] else [torch.bfloat16]


def key_shape(binding):
    """Q uniquely identifies the layout, including when token counts match."""
    n = binding["length"]
    return [4, n, 8, HEAD_SIZE] if binding["is_neox"] else [n, 16, HEAD_SIZE]


def build_inputs(binding, dtype, device):
    n = binding["length"]
    positions = torch.arange(n, device=device, dtype=torch.int64)
    if binding["is_neox"]:
        positions = positions.repeat(4, 1)
        q = torch.randn(key_shape(binding), device=device, dtype=dtype)
        k = torch.randn((4, n, 1, HEAD_SIZE), device=device, dtype=dtype)
        freq = torch.arange(0, HEAD_SIZE, 2, device=device).float() / HEAD_SIZE
        angles = torch.outer(positions[0].float(), 1.0 / (10000**freq))
        cache = torch.cat((angles.cos(), angles.sin()), dim=-1).to(dtype)
    else:
        # Preserve the projection views, including head and token padding.
        q = torch.randn((n, 16, 192), device=device, dtype=dtype)[..., 128:]
        k = torch.randn((n, 1344), device=device, dtype=dtype)[:, -64:].unsqueeze(1)
        cache = torch.rand((8192, HEAD_SIZE), device=device, dtype=dtype)
    return (positions, q, k, HEAD_SIZE, cache, binding["is_neox"]), {}


def config(binding, dtype):
    # Derive metadata from the same views without allocating device storage.
    (positions, q, k, head_size, cache, is_neox), _ = build_inputs(
        binding, dtype, "meta"
    )

    def tensor(t):
        return dict(
            shape=list(t.shape),
            stride=list(t.stride()),
            dtype=str(t.dtype),
            storage_offset=t.storage_offset(),
        )

    return {
        "inputs": {
            "positions": tensor(positions),
            "query": tensor(q),
            "key": tensor(k),
            "head_size": {"scalar": head_size},
            "cos_sin_cache": tensor(cache),
            "is_neox": {"scalar": is_neox},
        },
        "outputs": {
            "query": dict(tensor(q), aliases="query"),
            "key": dict(tensor(k), aliases="key"),
        },
        "compute_dtype": "float32",
        "mutated_inputs": list(MUTATED_INPUTS),
    }
