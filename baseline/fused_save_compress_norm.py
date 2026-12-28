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

"""NV baseline contract for fused_save_compress_norm."""

import torch

OP_NAME = "fused_save_compress_norm"
DTYPES = [torch.float32]
IS_INPLACE = True
NATIVE_UNAVAILABLE_REASON = None

BASE_SHAPES = [
    (1, 1),
    (8, 8),
    (512, 128),
    (1024, 64),
    (2048, 512),
    (4096, 1),
    (8192, 64),
    (16384, 256),
    (32768, 512),
]

SHAPE_TRIPLES = [
    (num_tokens, num_reqs, 2 * num_reqs) for num_tokens, num_reqs in BASE_SHAPES
]

SHAPE_IDS = [
    f"t{num_tokens}_r{num_reqs}_b{block_nums}"
    for num_tokens, num_reqs, block_nums in SHAPE_TRIPLES
]


def native():
    """Resolve the NV vLLM native callable, or return None with the reason."""
    global NATIVE_UNAVAILABLE_REASON
    try:
        from vllm.models.deepseek_v41.common.ops.fused_compress_quant_cache import (
            fused_save_compress_norm,
        )
    except Exception as exc:
        NATIVE_UNAVAILABLE_REASON = f"{type(exc).__name__}: {exc}"
        return None
    if not callable(fused_save_compress_norm):
        NATIVE_UNAVAILABLE_REASON = "vllm fused_save_compress_norm is not callable"
        return None
    NATIVE_UNAVAILABLE_REASON = None
    return fused_save_compress_norm


def grid():
    bindings = []
    for num_tokens, num_reqs, block_nums in SHAPE_TRIPLES:
        for compress_ratio in (1, 2):
            bindings.append(
                {
                    "num_tokens": num_tokens,
                    "num_reqs": num_reqs,
                    "block_nums": block_nums,
                    "compress_ratio": compress_ratio,
                }
            )
    return bindings


def _packed_requests(num_tokens, num_reqs):
    # Uniformly sample a positive composition of T with R parts. Deriving the
    # seed from T/R keeps the functional and benchmark workloads reproducible.
    if num_reqs == 1:
        boundaries = [0, num_tokens]
    else:
        generator = torch.Generator(device="cpu").manual_seed(
            num_tokens * 1009 + num_reqs * 9176
        )
        cuts = torch.randperm(num_tokens - 1, generator=generator)[: num_reqs - 1]
        boundaries = [
            0,
            *(int(cut) + 1 for cut in cuts.sort().values),
            num_tokens,
        ]
    lengths = [boundaries[index + 1] - boundaries[index] for index in range(num_reqs)]

    query_start_loc = torch.tensor(boundaries, dtype=torch.int32, device="cpu")
    token_to_req = torch.repeat_interleave(
        torch.arange(num_reqs, dtype=torch.int32),
        torch.tensor(lengths, dtype=torch.int64),
    )
    return lengths, query_start_loc, token_to_req


def build_inputs(binding, dtype, device, *, invalid_slot_every=0):
    """Create positional arguments shared by functional and performance tests."""
    del dtype  # kv_score is fixed FP32 by the vLLM operator contract.
    num_tokens = binding["num_tokens"]
    num_reqs = binding["num_reqs"]
    block_nums = binding.get("block_nums", num_reqs)
    compress_ratio = binding["compress_ratio"]
    capacity = binding.get("capacity", 8)
    reserve_block_zero = binding.get("reserve_block_zero", False)
    if compress_ratio not in (1, 2):
        raise ValueError("compress_ratio must be 1 or 2")
    if not 1 <= num_reqs <= num_tokens:
        raise ValueError("num_reqs must be in [1, num_tokens]")
    min_blocks = num_reqs + int(reserve_block_zero)
    if block_nums < min_blocks:
        raise ValueError(f"block_nums must be at least {min_blocks}")

    lengths, query_start_loc_cpu, token_to_req_cpu = _packed_requests(
        num_tokens,
        num_reqs,
    )
    query_start_loc = query_start_loc_cpu.to(device)
    token_to_req = token_to_req_cpu.to(device)
    positions = torch.empty(num_tokens, dtype=torch.int64, device=device)
    slot_mapping = torch.empty(num_tokens, dtype=torch.int64, device=device)
    if reserve_block_zero:
        request_blocks = torch.randperm(block_nums - 1, device=device)[:num_reqs] + 1
    else:
        request_blocks = torch.randperm(block_nums, device=device)[:num_reqs]

    cursor = 0
    for req, length in enumerate(lengths):
        req_positions = torch.arange(
            length,
            dtype=torch.int64,
            device=device,
        )
        rows = slice(cursor, cursor + length)
        positions[rows] = req_positions
        slot_mapping[rows] = request_blocks[req] * capacity + req_positions % capacity
        cursor += length

    if invalid_slot_every > 0:
        slot_mapping[::invalid_slot_every] = -1

    kv_score = torch.randn(
        num_tokens,
        512 * compress_ratio,
        dtype=torch.float32,
        device=device,
    )
    rms_norm_weight = torch.randn(512, dtype=torch.bfloat16, device=device)
    latent_out = torch.empty(
        num_tokens,
        512,
        dtype=torch.bfloat16,
        device=device,
    )

    if compress_ratio == 2:
        state_cache = torch.randn(
            block_nums,
            capacity,
            1024,
            dtype=torch.float32,
            device=device,
        )
        args = (
            kv_score,
            positions,
            state_cache,
            slot_mapping,
            query_start_loc,
            token_to_req,
            rms_norm_weight,
            1e-20,
            compress_ratio,
            latent_out,
        )
    else:
        args = (
            kv_score,
            positions,
            None,
            slot_mapping,
            None,
            None,
            rms_norm_weight,
            1e-20,
            compress_ratio,
            latent_out,
        )
    return args, {}


def key_shape(binding):
    return (
        f"tokens{binding['num_tokens']}_reqs{binding['num_reqs']}_"
        f"blocks{binding.get('block_nums', binding['num_reqs'])}_"
        f"cr{binding['compress_ratio']}"
    )


def _contiguous_strides(shape):
    strides = []
    stride = 1
    for dimension in reversed(shape):
        strides.append(stride)
        stride *= dimension
    return list(reversed(strides))


def config(binding, dtype):
    compress_ratio = binding["compress_ratio"]
    num_tokens = binding["num_tokens"]
    num_reqs = binding["num_reqs"]
    block_nums = binding.get("block_nums", num_reqs)
    capacity = binding.get("capacity", 8)

    def tensor(shape, dt):
        return {
            "shape": list(shape),
            "dtype": str(dt),
            "stride": _contiguous_strides(shape),
        }

    outputs = {
        "latent_out": tensor([num_tokens, 512], torch.bfloat16),
    }
    if compress_ratio == 2:
        outputs["state_cache"] = tensor([block_nums, capacity, 1024], torch.float32)
    for name, value in outputs.items():
        value["aliases"] = name

    inputs = {
        "kv_score": tensor([num_tokens, 512 * compress_ratio], dtype),
        "positions": tensor([num_tokens], torch.int64),
        "slot_mapping": tensor([num_tokens], torch.int64),
        "rms_norm_weight": tensor([512], torch.bfloat16),
        "rms_norm_eps": {"scalar": 1e-20},
        "compress_ratio": {"scalar": compress_ratio},
        "latent_out": dict(outputs["latent_out"]),
    }
    if compress_ratio == 2:
        inputs.update(
            {
                "state_cache": dict(outputs["state_cache"]),
                "query_start_loc": tensor([num_reqs + 1], torch.int32),
                "token_to_req_indices": tensor([num_tokens], torch.int32),
            }
        )
    return {
        "inputs": inputs,
        "outputs": outputs,
        "dims": dict(binding),
        "accumulate_dtype": "torch.float32",
        "mutation": list(outputs),
        "graph": False,
    }
