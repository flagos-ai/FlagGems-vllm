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

"""selective_scan_fwd baseline, aligned with the FlagGems-vllm benchmark.

native: ``vllm._custom_ops.selective_scan_fwd``, the Mamba-1 selective scan
        forward kernel (torch.ops._C.selective_scan_fwd).

Shapes mirror ``benchmark/test_selective_scan_fwd.py``: (batch, dim, dstate,
seqlen) with a single group and no paged state, matching the benchmark's
input constructor.
"""

import torch

OP_NAME = "selective_scan_fwd"
DTYPES = [torch.float16, torch.bfloat16, torch.float32]
IS_INPLACE = True  # writes the result into delta, gated result into z, and the
# final state into ssm_states
# delta (arg 1), z (arg 6) and ssm_states (arg 12) are mutated.
MUTATED_INPUTS = (1, 6, 12)
NATIVE_UNAVAILABLE_REASON = None

# (batch, dim, dstate, seqlen): exactly the benchmark grid.
_SHAPES = [
    (1, 1024, 16, 128),
    (1, 2048, 16, 512),
    (1, 4096, 16, 1024),
    (4, 2048, 16, 1024),
    (8, 2048, 16, 2048),
]


def native():
    """Resolve the native vLLM implementation, without loading FlagGems kernels."""
    global NATIVE_UNAVAILABLE_REASON
    try:
        from vllm import _custom_ops

        fn = getattr(_custom_ops, "selective_scan_fwd", None)
        if not callable(fn):
            raise AttributeError("vllm._custom_ops.selective_scan_fwd is unavailable")
    except (ImportError, AttributeError, RuntimeError) as exc:
        NATIVE_UNAVAILABLE_REASON = f"{type(exc).__name__}: {exc}"
        return None
    NATIVE_UNAVAILABLE_REASON = None
    return fn


def grid():
    return [
        {"batch": batch, "dim": dim, "dstate": dstate, "seqlen": seqlen}
        for (batch, dim, dstate, seqlen) in _SHAPES
    ]


def build_inputs(binding, dtype, device):
    batch = binding["batch"]
    dim = binding["dim"]
    dstate = binding["dstate"]
    seqlen = binding["seqlen"]
    u = torch.randn(batch, dim, seqlen, dtype=dtype, device=device)
    delta = torch.randn(batch, dim, seqlen, dtype=dtype, device=device) * 0.05
    A = -torch.rand(dim, dstate, dtype=torch.float32, device=device) * 0.5
    B = torch.randn(batch, 1, dstate, seqlen, dtype=dtype, device=device)
    C = torch.randn(batch, 1, dstate, seqlen, dtype=dtype, device=device)
    D = torch.randn(dim, dtype=torch.float32, device=device)
    z = torch.randn(batch, dim, seqlen, dtype=dtype, device=device)
    delta_bias = torch.randn(dim, dtype=torch.float32, device=device) * 0.05
    ssm_states = torch.zeros(batch, dim, dstate, dtype=torch.float32, device=device)
    args = (
        u,
        delta,
        A,
        B,
        C,
        D,
        z,
        delta_bias,
        True,  # delta_softplus
        None,  # query_start_loc
        None,  # cache_indices
        None,  # has_initial_state
        ssm_states,
        0,  # null_block_id
        1024,  # block_size
        None,  # block_idx_first_scheduled_token
        None,  # block_idx_last_scheduled_token
        None,  # initial_state_idx
        None,  # cu_chunk_seqlen
        None,  # last_chunk_indices
    )
    return args, {}


def key_shape(binding):
    """Key by all dims: the same (dim, seqlen) can occur with different batches."""
    return "b{}_d{}_s{}_t{}".format(
        binding["batch"],
        binding["dim"],
        binding["dstate"],
        binding["seqlen"],
    )


def config(binding, dtype):
    batch = binding["batch"]
    dim = binding["dim"]
    dstate = binding["dstate"]
    seqlen = binding["seqlen"]
    dt = str(dtype)
    return {
        "inputs": {
            "u": {"shape": [batch, dim, seqlen], "dtype": dt, "fill": "randn"},
            "delta": {
                "shape": [batch, dim, seqlen],
                "dtype": dt,
                "fill": "randn*0.05",
            },
            "A": {"shape": [dim, dstate], "dtype": "torch.float32"},
            "B": {"shape": [batch, 1, dstate, seqlen], "dtype": dt},
            "C": {"shape": [batch, 1, dstate, seqlen], "dtype": dt},
            "D": {"shape": [dim], "dtype": "torch.float32"},
            "z": {"shape": [batch, dim, seqlen], "dtype": dt},
            "delta_bias": {"shape": [dim], "dtype": "torch.float32"},
            "delta_softplus": {"scalar": True},
            "ssm_states": {
                "shape": [batch, dim, dstate],
                "dtype": "torch.float32",
            },
        },
        "outputs": {
            "delta": {"shape": [batch, dim, seqlen], "dtype": dt},
            "z": {"shape": [batch, dim, seqlen], "dtype": dt},
            "ssm_states": {
                "shape": [batch, dim, dstate],
                "dtype": "torch.float32",
            },
        },
        "dims": {
            "batch": batch,
            "dim": dim,
            "dstate": dstate,
            "seqlen": seqlen,
        },
    }
