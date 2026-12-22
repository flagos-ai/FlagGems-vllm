# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""NVIDIA vLLM native MiniMax M3 BF16 cache insertion workload.

Native uses the packed cache layout and mutates QKV. Separate-cache Ascend
and NVIDIA native timings are not identical ABI timings; the collector
records the actual native input layout.
"""

import torch

OP_NAME = "minimax_qknorm_rope_cache"
DTYPES = [torch.bfloat16]
IS_INPLACE = True
MUTATED_INPUTS = (0, 14, 15, 17, 18)
NATIVE_UNAVAILABLE_REASON = None


def native():
    global NATIVE_UNAVAILABLE_REASON
    try:
        from vllm import _custom_ops

        op = getattr(_custom_ops, "fused_minimax_m3_qknorm_rope_kv_insert", None)
        if not callable(op) or not hasattr(
            torch.ops._C, "fused_minimax_m3_qknorm_rope_kv_insert"
        ):
            raise AttributeError("vLLM MiniMax CUDA operator unavailable")
    except (ImportError, OSError, AttributeError) as exc:
        NATIVE_UNAVAILABLE_REASON = str(exc)
        return None
    NATIVE_UNAVAILABLE_REASON = None
    return op


def ascend_native():
    """The installed vLLM-Ascend separate-cache API, if available."""
    try:
        from vllm_ascend.ops.triton.msa.minimax_qknorm_rope_cache import (
            minimax_qknorm_rope_cache,
        )
    except (ImportError, OSError, AttributeError):
        return None
    return minimax_qknorm_rope_cache


def grid():
    return [
        {"tokens": t, "heads": q, "block_size": 16}
        for q in (8, 16)
        for t in (1, 4, 8, 16, 32, 64, 128, 192, 256, 512)
    ]


def key_shape(binding):
    return [binding["tokens"], binding["heads"], binding["block_size"]]


def separate_inputs(binding, dtype, device):
    tokens, heads, block_size = key_shape(binding)
    blocks = (tokens + block_size - 1) // block_size + 1
    gen = torch.Generator(device="cpu").manual_seed(1)
    positions = torch.randint(4096, (tokens,), generator=gen)
    slots = torch.randperm(blocks * block_size, generator=gen)[:tokens]
    freq = 5_000_000.0 ** (-torch.arange(0, 64, 2).float() / 64)
    phase = torch.outer(torch.arange(4096).float(), freq)
    table = torch.cat((phase.cos(), phase.sin()), -1).to(dtype)
    weights = [
        (torch.randn(128, generator=gen, dtype=dtype) * 0.1).to(device)
        for _ in range(4)
    ]
    cache_shape = (blocks, block_size, 1, 128)
    return dict(
        packed=torch.randn(tokens, (heads + 4) * 128, generator=gen, dtype=dtype).to(
            device
        ),
        cos_sin_cache=table.to(device),
        positions=positions.to(device),
        q_weight=weights[0],
        k_weight=weights[1],
        index_q_weight=weights[2],
        index_k_weight=weights[3],
        key_cache=torch.zeros(cache_shape, dtype=dtype, device=device),
        value_cache=torch.zeros(cache_shape, dtype=dtype, device=device),
        index_cache=torch.zeros((blocks, block_size, 128), dtype=dtype, device=device),
        slot_mapping=slots.to(device),
        index_slot_mapping=slots.roll(1).to(device),
        num_actual_tokens=tokens,
        num_q_heads=heads,
        num_kv_heads=1,
        num_index_heads=1,
        eps=1e-6,
    )


def build_inputs(binding, dtype, device):
    data = separate_inputs(binding, dtype, device)
    tokens, heads, block = key_shape(binding)
    blocks = data["key_cache"].shape[0]
    cache = torch.zeros((blocks, 1, block, 256), device=device, dtype=dtype)
    q = torch.zeros((tokens, heads * 128), device=device, dtype=dtype)
    iq = torch.zeros((tokens, 128), device=device, dtype=dtype)
    return (
        data["packed"],
        data["q_weight"],
        data["k_weight"],
        data["cos_sin_cache"],
        data["positions"],
        heads,
        1,
        64,
        data["eps"],
        data["index_q_weight"],
        data["index_k_weight"],
        1,
        data["slot_mapping"],
        data["index_slot_mapping"],
        cache,
        data["index_cache"],
        block,
        q,
        iq,
        "auto",
    ), {}


def config(binding, dtype):
    t, q, b = key_shape(binding)
    blocks = (t + b - 1) // b + 1
    return {
        "inputs": {
            "qkv": {"shape": [t, (q + 4) * 128], "dtype": str(dtype)},
            **{
                name: {"shape": [128], "dtype": str(dtype)}
                for name in ("q_weight", "k_weight", "index_q_weight", "index_k_weight")
            },
            "cos_sin_cache": {"shape": [4096, 64], "dtype": str(dtype)},
            **{
                name: {"shape": [t], "dtype": "torch.int64"}
                for name in ("positions", "slot_mapping", "index_slot_mapping")
            },
        },
        "outputs": {
            "kv_cache": {"shape": [blocks, 1, b, 256], "dtype": str(dtype)},
            "index_cache": {"shape": [blocks, b, 128], "dtype": str(dtype)},
            "q_out": {"shape": [t, q * 128], "dtype": str(dtype)},
            "index_q_out": {"shape": [t, 128], "dtype": str(dtype)},
        },
        "dims": {
            "heads": [q, 1, 1],
            "rotary_dim": 64,
            "block_size": b,
            "layout": "native-head-major",
            "eps": 1e-6,
        },
    }
