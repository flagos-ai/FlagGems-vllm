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
"""Direct vLLM baseline contract for ``recompute_w_u_fwd``."""

import itertools

import torch

OP_NAME = "recompute_w_u_fwd"
DTYPES = (torch.bfloat16, torch.float16)
IS_INPLACE = False
NATIVE_UNAVAILABLE_REASON = None


def native():
    global NATIVE_UNAVAILABLE_REASON
    for mod_path in (
        "vllm.models.glm5next.nvidia.ops.third_party.kda.kernels",
        "vllm.model_executor.layers.fla.ops.kda",
        "vllm.third_party.flash_linear_attention.ops.kda.wy_fast",
    ):
        try:
            mod = __import__(mod_path, fromlist=["recompute_w_u_fwd"])
            op = getattr(mod, "recompute_w_u_fwd", None)
            if callable(op):
                NATIVE_UNAVAILABLE_REASON = None
                return op
            NATIVE_UNAVAILABLE_REASON = f"{mod_path}.recompute_w_u_fwd absent"
        except (ImportError, AttributeError) as exc:
            NATIVE_UNAVAILABLE_REASON = repr(exc)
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


def build_inputs(binding, dtype, device):
    lengths = binding["lengths"]
    h, dk, dv, bt = binding["H"], binding["K"], binding["V"], binding["BT"]
    t = sum(lengths)
    torch.manual_seed(20261125)
    k = torch.randn(1, t, h, dk, device=device, dtype=dtype) * 0.2
    v = torch.randn(1, t, h, dv, device=device, dtype=dtype) * 0.2
    beta = torch.rand(1, t, h, device=device, dtype=dtype) * 0.5
    A = torch.randn(1, t, h, bt, device=device, dtype=dtype) * 0.05
    gk = -torch.rand(1, t, h, dk, device=device, dtype=torch.float32) * 0.5
    cu = torch.tensor(
        [0, *itertools.accumulate(lengths)], dtype=torch.int32, device=device
    )
    pairs = [
        (seq_id, local_idx)
        for seq_id, length in enumerate(lengths)
        for local_idx in range((length + bt - 1) // bt)
    ]
    ci = torch.tensor(pairs, dtype=torch.int64, device=device).reshape(-1, 2)
    return (k, v, beta, A), dict(gk=gk, cu_seqlens=cu, chunk_indices=ci)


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
        k_shape=[1, t, binding["H"], binding["K"]],
        v_shape=[1, t, binding["H"], binding["V"]],
        chunk_size=binding["BT"],
        lengths=list(binding["lengths"]),
    )
