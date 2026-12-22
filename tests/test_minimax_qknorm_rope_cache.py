# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import os

import pytest
import torch

import flaggems_vllm
from benchmark.minimax_m3_cache_benchmark_utils import ascend_native

CACHE_NAMES = ("key_cache", "value_cache", "index_cache")


@pytest.fixture
def device():
    vendor = flaggems_vllm.vendor_name
    if vendor == "ascend":
        device = torch.device("npu", int(os.environ.get("MINIMAX_DEVICE", "0")))
        with torch.npu.device(device):
            if not torch.npu.get_device_name(device).startswith("Ascend910B"):
                pytest.skip("Ascend 910B correctness tests")
            config = torch.npu.config
            if hasattr(config, "allow_internal_format"):
                previous = config.allow_internal_format
                config.allow_internal_format = False
                try:
                    yield device
                finally:
                    config.allow_internal_format = previous
            else:
                yield device
    elif vendor == "nvidia" and torch.cuda.is_available():
        yield torch.device("cuda", torch.cuda.current_device())
    elif vendor == "enflame":
        yield torch.device(flaggems_vllm.device, torch.gcu.current_device())
    else:
        pytest.skip("MiniMax requires NVIDIA CUDA or Ascend 910B")


def build_case(tokens, heads, device, *, layout="public", edge=False):
    generator = torch.Generator().manual_seed(1701 + tokens + heads)

    def randn(*shape, dtype=torch.bfloat16):
        return torch.randn(shape, dtype=dtype, generator=generator)

    def copy_to_device(source, row_padding=0):
        if row_padding:
            target = torch.empty(
                (source.shape[0], source.shape[1] + row_padding),
                dtype=source.dtype,
                device=device,
            )[:, : source.shape[1]]
            target.copy_(source)
            return target
        return source.to(device)

    width = (heads + 2) * 128
    main, index = randn(tokens, width), randn(tokens, 256)
    positions = torch.arange(tokens, dtype=torch.int64)
    table = randn(1024, 64)
    weights = [
        (
            randn(128, dtype=torch.float32 if layout == "padded" else torch.bfloat16)
            * 0.1
            if edge or layout == "padded"
            else torch.zeros(128, dtype=torch.bfloat16)
        )
        for _ in range(4)
    ]
    blocks, block_size = (5392, 128) if layout == "public" else (16, 128)
    capacity = blocks * block_size
    main_slots = torch.arange(capacity - tokens, capacity, dtype=torch.int64)
    index_slots = main_slots.clone()
    actual = max(0, tokens - 3) if edge else tokens
    if edge:
        main_slots[::5] = -1
        index_slots[::7] = -1

    if layout == "padded":
        packed = copy_to_device(torch.cat((main, index), dim=1), row_padding=32)
        index_packed = None
        position_storage = torch.empty((tokens, 2), dtype=torch.int64, device=device)
        position_input = position_storage[:, 0]
        position_input.copy_(positions)
        cos_sin = copy_to_device(table, row_padding=16)
    else:
        packed, index_packed = copy_to_device(main), copy_to_device(index)
        position_input, cos_sin = copy_to_device(positions), copy_to_device(table)

    main_cache_shape = (blocks, block_size, 1, 128)
    cache_shapes = (main_cache_shape, main_cache_shape, (blocks, block_size, 128))
    kwargs = dict(
        packed=packed,
        index_packed=index_packed,
        cos_sin_cache=cos_sin,
        positions=position_input,
        q_weight=weights[0].to(device),
        k_weight=weights[1].to(device),
        index_q_weight=weights[2].to(device),
        index_k_weight=weights[3].to(device),
        slot_mapping=main_slots.to(device),
        index_slot_mapping=index_slots.to(device),
        num_actual_tokens=actual,
        num_q_heads=heads,
        num_kv_heads=1,
        num_index_heads=1,
        eps=1e-6,
    )
    for name, shape in zip(CACHE_NAMES, cache_shapes):
        kwargs[name] = torch.empty(shape, dtype=torch.bfloat16, device=device)

    phase = table[positions].float().unsqueeze(1)
    c, s = phase.split(32, dim=-1)

    def norm_rope(x, weight):
        x = x.reshape(tokens, x.shape[1] // 128, 128).float()
        norm = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + kwargs["eps"])
        norm = (norm * (1 + weight.float())).bfloat16().float()
        a, b, tail = norm.split((32, 32, 64), dim=-1)
        return torch.cat((a * c - b * s, b * c + a * s, tail), dim=-1).bfloat16()

    q, k, v = main.split((heads * 128, 128, 128), dim=1)
    iq, ik = index.split(128, dim=1)
    query = norm_rope(q, weights[0]).reshape(tokens, heads * 128)
    index_query = norm_rope(iq, weights[2]).reshape(tokens, 128)
    expected_writes = []
    for slots, values in zip(
        (main_slots, main_slots, index_slots),
        (norm_rope(k, weights[1]), v, norm_rope(ik, weights[3])),
    ):
        valid = slots[:actual] >= 0
        expected_writes.append(
            (slots[:actual][valid], values.reshape(tokens, 128)[:actual][valid])
        )

    return kwargs, (query, index_query), expected_writes


def check_call(op, case, *, check_untouched=True):
    kwargs, expected_queries, expected_writes = case
    for name in CACHE_NAMES:
        kwargs[name].fill_(-7)
    queries = op(**kwargs)
    for output, expected in zip(queries, expected_queries, strict=True):
        actual = output.cpu()
        assert torch.isfinite(actual).all().item()
        torch.testing.assert_close(actual, expected, atol=0.032, rtol=0.01)
    for name, (slots, expected) in zip(CACHE_NAMES, expected_writes, strict=True):
        cache = kwargs[name].view(-1, 128)
        if check_untouched:
            cache = cache.cpu()
            keep = torch.ones(cache.shape[0], dtype=torch.bool)
            keep[slots] = False
            assert (
                (cache[keep] == -7).all().item()
            ), f"{name}: untouched row was modified"
        actual = cache[slots.to(cache.device)].cpu()
        assert torch.isfinite(actual).all().item()
        torch.testing.assert_close(actual, expected, atol=0.032, rtol=0.01)


@pytest.mark.parametrize(
    "tokens,heads", [(0, 8), (1, 8), (3, 16), (16, 8), (17, 16), (128, 8)]
)
@pytest.mark.parametrize("layout", ["compact", "padded"])
@pytest.mark.minimax_qknorm_rope_cache
@torch.inference_mode()
def test_minimax_qknorm_rope_cache(tokens, heads, layout, device, caplog):
    case = build_case(tokens, heads, device, layout=layout, edge=tokens != 1)
    # Check the installed vLLM-Ascend API against the same independent oracle.
    # Keep the oracle even when the original implementation is not installed.
    original = ascend_native() if device.type == "npu" else None
    if original is not None and tokens:
        check_call(original, case)
    with caplog.at_level(
        "DEBUG", logger=flaggems_vllm.minimax_qknorm_rope_cache.__module__
    ):
        check_call(flaggems_vllm.minimax_qknorm_rope_cache, case)
    prefix = "GEMS_ASCEND" if device.type == "npu" else "GEMS"
    if flaggems_vllm.vendor_name == "enflame":
        prefix = "GEMS_ENFLAME"
    assert f"{prefix} MINIMAX_QKNORM_ROPE_CACHE" in caplog.messages


@pytest.mark.minimax_qknorm_rope_cache
@torch.inference_mode()
def test_minimax_rejects_unsupported_heads(device):
    kwargs, _, _ = build_case(1, 8, device, layout="compact")
    kwargs["num_q_heads"] = 4
    with pytest.raises(NotImplementedError, match="Q8 or Q16"):
        flaggems_vllm.minimax_qknorm_rope_cache(**kwargs)


@pytest.mark.minimax_qknorm_rope_cache
@torch.inference_mode()
def test_minimax_rejects_int32_positions(device):
    kwargs, _, _ = build_case(1, 8, device, layout="compact")
    kwargs["positions"] = kwargs["positions"].int()
    with pytest.raises(ValueError, match="positions"):
        flaggems_vllm.minimax_qknorm_rope_cache(**kwargs)


@pytest.mark.minimax_qknorm_rope_cache
@pytest.mark.skipif(flaggems_vllm.vendor_name != "ascend", reason="Ascend required")
@torch.inference_mode()
def test_minimax_without_tensorview(device, monkeypatch):
    from flaggems_vllm.runtime.backend._ascend import tensorview

    monkeypatch.setattr(tensorview, "HAS_TENSORVIEW", False)
    case = build_case(17, 8, device, layout="padded", edge=True)
    check_call(flaggems_vllm.minimax_qknorm_rope_cache, case)
