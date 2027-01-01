# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

import flaggems_vllm
from flaggems_vllm.models import minimax_m3
from tests.accuracy_utils import gems_assert_close, gems_assert_equal

pytestmark = [
    pytest.mark.skipif(flaggems_vllm.vendor_name != "ascend", reason="requires Ascend"),
]


def reference(x, weight, phase, rotary_dim):
    x = x.double()
    x = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6)
    x = x * (1 + weight.double())
    cos, sin = phase.double().unsqueeze(1).chunk(2, -1)
    a, b = x[..., :rotary_dim].chunk(2, -1)
    return torch.cat(
        (a * cos - b * sin, b * cos + a * sin, x[..., rotary_dim:]), -1
    ).bfloat16()


@pytest.mark.parametrize("rotary_dim", [8, 16, 32, 64, 128])
@pytest.mark.parametrize("gather", [False, True])
@pytest.mark.fused_minimax_m3_qknorm_rope_kv_insert
def test_main_qk(rotary_dim, gather):
    gen = torch.Generator().manual_seed(53)

    def rand(*shape):
        return torch.randn(shape, generator=gen, dtype=torch.bfloat16)

    qkv = rand(7, 8, 128)
    qw, kw, cache = rand(128), rand(128), rand(19, rotary_dim)
    pos = torch.tensor([11, 2, 18, 0, 2, 9, 6])
    # A sparse layer appends index Q/K to each projected row.
    storage = torch.full((7, 10 * 128), 17, dtype=qkv.dtype, device="npu")
    packed = storage[:, : 8 * 128]
    packed.copy_(qkv.flatten(1))
    out = (
        torch.full((7, 4, 128), float("nan"), dtype=qkv.dtype, device="npu")
        if gather
        else None
    )
    assert (
        minimax_m3.fused_minimax_m3_qknorm_rope_kv_insert(
            packed,
            qw.npu(),
            kw.npu(),
            cache.npu(),
            pos.npu(),
            4,
            2,
            rotary_dim,
            1e-6,
            q_out=out,
        )
        is None
    )
    got = packed.cpu().view_as(qkv)
    gems_assert_close(
        out.cpu() if gather else got[:, :4],
        reference(qkv[:, :4], qw, cache[pos], rotary_dim),
        dtype=torch.bfloat16,
        atol=0.016,
        rtol=0.008,
    )
    gems_assert_close(
        got[:, 4:6],
        reference(qkv[:, 4:6], kw, cache[pos], rotary_dim),
        dtype=torch.bfloat16,
        atol=0.016,
        rtol=0.008,
    )
    gems_assert_equal(got[:, 6:], qkv[:, 6:])
    if gather:
        gems_assert_equal(got[:, :4], qkv[:, :4])
    assert (storage[:, 8 * 128 :] == 17).all().item()


@pytest.mark.parametrize("tokens", [3, 64, 65])
@pytest.mark.fused_minimax_m3_qknorm_rope_kv_insert
def test_replay_main_qk(tokens):
    packed = torch.zeros(tokens, 6 * 128, dtype=torch.bfloat16, device="npu")
    out = torch.empty_like(packed[:, :512]).contiguous()
    qw = torch.zeros(128, dtype=packed.dtype, device="npu")
    kw = torch.full_like(qw, -0.25)
    phase = torch.randn(9, 64, dtype=packed.dtype, device="npu")
    positions = torch.zeros(tokens, dtype=torch.int64, device="npu")

    def run(**kwargs):
        return minimax_m3.fused_minimax_m3_qknorm_rope_kv_insert(
            packed, qw, kw, phase, positions, 4, 1, 64, 1e-6, q_out=out, **kwargs
        )

    with pytest.raises(AssertionError):
        run(num_index_heads=1)
    run()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        run()
    for offset in (1, 7):
        pos = (torch.arange(tokens) + offset) % phase.shape[0]
        original = torch.randn(tokens, 6, 128, dtype=packed.dtype)
        packed.copy_(original.flatten(1))
        positions.copy_(pos)
        out.fill_(float("nan"))
        graph.replay()
        expected_q = reference(original[:, :4], qw.cpu(), phase.cpu()[pos], 64)
        expected_k = reference(original[:, 4:5], kw.cpu(), phase.cpu()[pos], 64)
        got = packed.cpu().view_as(original)
        gems_assert_close(
            out.cpu().view_as(expected_q),
            expected_q,
            dtype=torch.bfloat16,
            atol=0.016,
            rtol=0.008,
        )
        gems_assert_close(
            got[:, 4:5], expected_k, dtype=torch.bfloat16, atol=0.016, rtol=0.008
        )
        gems_assert_equal(got[:, :4], original[:, :4])
        gems_assert_equal(got[:, 5:], original[:, 5:])


@pytest.mark.parametrize("tokens", [0, 1])
@pytest.mark.fused_minimax_m3_qknorm_rope_kv_insert
def test_main_qk_write_contract(tokens):
    packed = torch.ones(tokens, 768, dtype=torch.bfloat16, device="npu")
    weight = torch.zeros(128, dtype=packed.dtype, device=packed.device)
    phase = torch.ones(1, 64, dtype=packed.dtype, device=packed.device)
    positions = torch.zeros(tokens, dtype=torch.int64, device=packed.device)
    args = (packed, weight, weight, phase, positions, 4, 1, 64, 1e-6)
    op = minimax_m3.fused_minimax_m3_qknorm_rope_kv_insert
    with pytest.raises(NotImplementedError, match="BF16 KV cache only"):
        op(*args, kv_cache_dtype="fp8")
    if tokens:
        with pytest.raises(ValueError, match="share storage"):
            op(*args, q_out=packed[:, :512])
    else:
        assert op(*args, q_out=packed[:, :512]) is None
    gems_assert_equal(packed.cpu(), torch.ones(packed.shape, dtype=packed.dtype))
