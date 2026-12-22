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
"""Direct vLLM / vllm-ascend baseline contract for KDA ``chunk_gla_fwd_o_gk``."""

import importlib
import inspect
import itertools

import torch

OP_NAME = "chunk_gla_fwd_o_gk"
DTYPES = (torch.bfloat16, torch.float16)
IS_INPLACE = True
NATIVE_UNAVAILABLE_REASON = None


def native(vendor=None):
    """Resolve the native vLLM / vllm-ascend KDA kernel; return None if absent."""
    global NATIVE_UNAVAILABLE_REASON
    if vendor is None:
        try:
            import flaggems_vllm

            vendor = flaggems_vllm.vendor_name
        except Exception:
            vendor = None

    if vendor == "ascend":
        # Never fall through to CUDA vllm.* Triton kernels on Ascend.
        modules = ("vllm_ascend.ops.triton.kda.kda",)
    else:
        modules = (
            "vllm.models.glm5next.nvidia.ops.third_party.kda.kernels",
            "vllm.model_executor.layers.fla.ops.kda",
            "vllm.third_party.flash_linear_attention.ops.kda",
        )

    misses = []
    for mod_path in modules:
        try:
            mod = importlib.import_module(mod_path)
            op = getattr(mod, OP_NAME, None)
            if callable(op):
                source = getattr(inspect.unwrap(op), "__module__", "")
                if source.startswith("flaggems_vllm."):
                    misses.append(f"{mod_path}.{OP_NAME} redirected to {source}")
                    continue
                NATIVE_UNAVAILABLE_REASON = None
                return op
            misses.append(f"{mod_path}.{OP_NAME} absent")
        except Exception as exc:
            misses.append(f"{mod_path}: {exc!r}")
    NATIVE_UNAVAILABLE_REASON = "; ".join(misses)
    return None


def grid():
    return [
        {"lengths": [4, 19], "H": 64, "K": 128, "V": 128, "BT": 64},
        {"lengths": [64, 127, 257], "H": 32, "K": 128, "V": 128, "BT": 64},
        {"lengths": [1024] * 4, "H": 32, "K": 128, "V": 128, "BT": 64},
        {"lengths": [8192], "H": 32, "K": 128, "V": 128, "BT": 64},
        {"lengths": [8192], "H": 64, "K": 128, "V": 128, "BT": 64},
        {
            "lengths": [1300, 547, 2048, 963, 271, 3063],
            "H": 64,
            "K": 128,
            "V": 128,
            "BT": 64,
        },
        {"lengths": [8192], "H": 96, "K": 128, "V": 128, "BT": 64},
    ]


def build_inputs(binding, dtype, device, *, a_dtype=torch.float32):
    lengths = binding["lengths"]
    h_dim, dk, dv, bt = binding["H"], binding["K"], binding["V"], binding["BT"]
    t = sum(lengths)
    torch.manual_seed(20261201)
    q = torch.randn(1, t, h_dim, dk, device=device, dtype=dtype) * 0.2
    v = torch.randn(1, t, h_dim, dv, device=device, dtype=dtype) * 0.2
    g = -torch.rand(1, t, h_dim, dk, device=device, dtype=torch.float32) * 0.5
    A = torch.randn(1, t, h_dim, bt, device=device, dtype=a_dtype) * 0.05
    o = torch.empty_like(v)
    cu = torch.tensor(
        [0, *itertools.accumulate(lengths)], dtype=torch.int32, device=device
    )
    pairs = [
        (seq_id, local_idx)
        for seq_id, length in enumerate(lengths)
        for local_idx in range((length + bt - 1) // bt)
    ]
    ci = torch.tensor(pairs, dtype=torch.int64, device=device).reshape(-1, 2)
    h = torch.randn(len(pairs), h_dim, dv, dk, device=device, dtype=dtype) * 0.1
    scale = dk**-0.5
    return (q, v, g, A, h, o, scale), dict(
        cu_seqlens=cu, chunk_indices=ci, chunk_size=bt
    )


def key_shape(binding):
    return (
        1,
        sum(binding["lengths"]),
        binding["H"],
        binding["K"],
        binding["V"],
        binding["BT"],
        *(binding["lengths"] if len(binding["lengths"]) > 1 else []),
    )


def config(binding, dtype):
    t = sum(binding["lengths"])
    return dict(
        op=OP_NAME,
        dtype=str(dtype),
        q_shape=[1, t, binding["H"], binding["K"]],
        v_shape=[1, t, binding["H"], binding["V"]],
        chunk_size=binding["BT"],
        lengths=list(binding["lengths"]),
        a_dtype="torch.float32",
    )
