# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
"""Shared vLLM 0.32 insertion workloads; all construction is outside timing."""

from pathlib import Path

import torch

OP_NAME = "quantize_and_insert_k_cache"
EQUIVALENT_VENDORS = ("metax", "ascend")
SAME_DEVICE_VENDORS = ("mthreads", "hygon", "thead")
SUPPORTED_VENDORS = ("nvidia", *SAME_DEVICE_VENDORS, *EQUIVALENT_VENDORS)
DTYPES = [torch.bfloat16]
IS_INPLACE = True
# The fixed grid has unique valid slots and immutable K/slot inputs. Repeated
# calls overwrite identical bytes, so no per-sample restore is needed.
IDEMPOTENT_MUTATION = True
# Every native call in this workload launches exactly one insertion kernel.
NCU_BATCH_SINGLE_KERNEL = True
NCU_KERNEL_NAME = "quantize_and_insert_k_kernel"
MUTATED_INPUTS = ("k_cache",)
NATIVE_UNAVAILABLE_REASON = None


def native():
    global NATIVE_UNAVAILABLE_REASON
    try:
        from vllm.models.deepseek_v4.common.ops import cache_utils

        writer = cache_utils.quantize_and_insert_k_cache
        if writer.__module__ != cache_utils.__name__:
            raise RuntimeError(f"Expected an independent vLLM V4 writer, got {writer}")
        NATIVE_UNAVAILABLE_REASON = None
        return writer
    except (ImportError, AttributeError, RuntimeError) as exc:
        NATIVE_UNAVAILABLE_REASON = str(exc)
        return None


def synthetic_grid():
    return [
        dict(n=n, block_size=b, random=random)
        for n in (1, 17, 64, 65, 1024, 4096, 16384)
        for b in (16, 64)
        for random in (False, True)
    ]


def _synthetic_build_inputs(binding, dtype, device):
    n, b = binding["n"], binding["block_size"]
    blocks = (n + b - 1) // b + 1
    width = cache_block_bytes(b)
    gen = torch.Generator(device=device).manual_seed(2026)
    k = torch.randn(n + 3, 512, dtype=dtype, device=device, generator=gen)
    slots = (
        torch.randperm(blocks * b, device=device, generator=gen)[:n]
        if binding["random"]
        else torch.arange(n, device=device)
    )
    slots[6::7] = -1
    cache = torch.full((blocks, width), 165, dtype=torch.uint8, device=device)
    return (), dict(k=k, k_cache=cache, slot_mapping=slots, block_size=b)


def cache_block_bytes(block_size):
    return ((block_size * 584 + 575) // 576) * 576


def _synthetic_key_shape(binding):
    return f"n{binding['n']}_b{binding['block_size']}_random{int(binding['random'])}"


def _synthetic_config(binding, dtype):
    n, b = binding["n"], binding["block_size"]
    return dict(
        **binding,
        dtype=str(dtype),
        k_shape=[n + 3, 512],
        cache_shape=[(n + b - 1) // b + 1, cache_block_bytes(b)],
        slot_shape=[n],
        invalid_every=7,
        initial_cache_byte=165,
        vllm_version="0.32.0",
        is_ue8m0=True,
        use_fnuz=False,
    )


def upstream_cases():
    """V4 insertion inputs projected from vLLM v0.32.0 tests.

    Original standalone assertions and their 11-case inventory are embedded
    in tests/test_quantize_and_insert_k_cache.py (VLLM032_REFERENCE_CASES).

    Q-only dimensions are retained in binding IDs but are not allocated or
    timed: Q norm/rotation/fusion is outside this operator's scope. V4.1
    MXFP8/NVFP4 record tests and ROCm-only attention tests are excluded.
    """
    cases = []
    for n in (1, 4, 8, 17):
        for b in (16, 64):
            cases.append(dict(suite="roundtrip", n=n, block_size=b, pad=0))
    for n in (1, 4, 17, 64, 2048):
        for b in (16, 64):
            cases.append(dict(suite="kv_reference", n=n, block_size=b, pad=0))
    for n in (4, 17, 2048):
        for pad in (1, 5):
            for b in (16, 64):
                cases.append(dict(suite="dp_padding", n=n, block_size=b, pad=pad))
    for n in (1, 4, 17, 2048):
        for heads, padded in (
            (1, 8),
            (8, 8),
            (8, 16),
            (16, 16),
            (16, 32),
            (32, 32),
            (8, 64),
            (64, 64),
            (64, 128),
        ):
            for b in (16, 64):
                cases.append(
                    dict(
                        suite="combined",
                        n=n,
                        block_size=b,
                        pad=0,
                        heads=heads,
                        padded_heads=padded,
                    )
                )
    for seqs, gathers, offset in (
        ([9, 23, 7], None, 0),
        ([19, 8, 257], [6, 8, 129], 5),
    ):
        cases.append(
            dict(
                suite="paged_gather",
                n=sum(seqs),
                block_size=64,
                pad=0,
                seq_lens=seqs,
                gather_lens=gathers,
                offset=offset,
            )
        )
    cases.append(dict(suite="magnitude", n=4, block_size=16, pad=0))
    return cases


# Preserve the original supplemental workload grid, and expose upstream input
# projections to the native collector and comprehensive benchmark as well.


def grid():
    return synthetic_grid() + upstream_cases()


def benchmark_cases(level, shape_file=None):
    if level != "core":
        return grid()

    import yaml

    path = (
        shape_file or Path(__file__).resolve().parents[1] / "benchmark/core_shapes.yaml"
    )
    with open(path, encoding="utf-8") as stream:
        shapes = yaml.safe_load(stream)[OP_NAME]["shapes"]
    return [dict(n=n, block_size=b, random=r) for n, b, r in shapes]


def key_shape(binding):
    if "suite" not in binding:
        return _synthetic_key_shape(binding)
    suffix = (
        f"_h{binding['heads']}_p{binding['padded_heads']}" if "heads" in binding else ""
    )
    return f"upstream_{binding['suite']}_n{binding['n']}_b{binding['block_size']}_pad{binding['pad']}{suffix}"


def _rotated_k(k, n):
    """Upstream GPT-J RoPE reference on the BF16 tail, outside measurement."""
    positions = torch.arange(n, device=k.device, dtype=torch.float32)
    inv = 1.0 / (10000.0 ** (torch.arange(0, 64, 2, device=k.device).float() / 64))
    angles = torch.outer(positions, inv)
    cos, sin = angles.cos(), angles.sin()
    tail = k[:n, 448:].float().reshape(n, 32, 2)
    even, odd = tail[..., 0], tail[..., 1]
    rotated = torch.stack(
        (torch.addcmul(-odd * sin, even, cos), torch.addcmul(odd * cos, even, sin)), -1
    ).reshape(n, 64)
    k[:n, 448:] = rotated.to(torch.bfloat16)
    return k


def build_inputs(binding, dtype, device):
    if "suite" not in binding:
        return _synthetic_build_inputs(binding, dtype, device)
    n, b, suite = binding["n"], binding["block_size"], binding["suite"]
    gen = torch.Generator(device=device).manual_seed(3 if suite == "dp_padding" else 1)
    k = torch.randn(n + binding["pad"], 512, dtype=dtype, device=device, generator=gen)
    if suite in ("kv_reference", "dp_padding", "combined"):
        k = _rotated_k(k, n)
    if suite == "magnitude":
        k[0].fill_(0.001)
        k[1].fill_(1.0)
        k[2].fill_(100.0)
    if suite == "paged_gather":
        seqs = binding["seq_lens"]
        blocks = sum((s + b - 1) // b for s in seqs)
        pages = torch.randperm(blocks, device=device, generator=gen)
        parts, page_start = [], 0
        for length in seqs:
            pos = torch.arange(length, device=device, dtype=torch.int64)
            parts.append(pages[page_start + pos // b] * b + pos % b)
            page_start += (length + b - 1) // b
        slots = torch.cat(parts)
    else:
        blocks = (n + b - 1) // b + 1
        slots = torch.arange(n, device=device, dtype=torch.int64)
    # All upstream V4 cases use compact 584-byte/token block storage.
    cache = torch.zeros(blocks, b * 584, dtype=torch.uint8, device=device)
    return (), dict(k=k, k_cache=cache, slot_mapping=slots, block_size=b)


def _workload_config(binding, dtype):
    if "suite" not in binding:
        return _synthetic_config(binding, dtype)
    b, n = binding["block_size"], binding["n"]
    blocks = (
        sum((s + b - 1) // b for s in binding["seq_lens"])
        if "seq_lens" in binding
        else (n + b - 1) // b + 1
    )
    return dict(
        **binding,
        dtype=str(dtype),
        k_shape=[n + binding["pad"], 512],
        slot_shape=[n],
        cache_shape=[blocks, b * 584],
        initial_cache_byte=0,
        vllm_version="0.32.0",
        provenance="vLLM V4 insertion input projection; excludes fused Q computation",
        is_ue8m0=True,
        use_fnuz=False,
    )


def config(binding, dtype):
    """Full argument contract shared by collector and benchmark matching."""
    details = _workload_config(binding, dtype)
    k_shape, cache_shape = details["k_shape"], details["cache_shape"]
    inputs = {
        "k": {"shape": k_shape, "stride": [512, 1], "dtype": str(dtype)},
        "k_cache": {
            "shape": cache_shape,
            "stride": [cache_shape[1], 1],
            "dtype": "torch.uint8",
            "mutation": "inplace",
        },
        "slot_mapping": {
            "shape": details["slot_shape"],
            "stride": [1],
            "dtype": "torch.int64",
        },
        "block_size": {"scalar": binding["block_size"]},
        "is_ue8m0": {"scalar": True},
        "use_fnuz": {"scalar": False},
    }
    details.update(
        inputs=inputs,
        outputs={
            "k_cache": dict(inputs["k_cache"], alias_of="k_cache"),
            "return": None,
        },
        dims={
            "num_tokens": binding["n"],
            "input_dim": 512,
            "fp8_dim": 448,
            "bf16_dim": 64,
            "scale_slots": 8,
        },
    )
    return details
