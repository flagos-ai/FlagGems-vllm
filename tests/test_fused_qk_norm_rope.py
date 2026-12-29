# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Functional tests for the in-place fused QK-RMSNorm + RoPE op.

The reference is a literal torch transcription of vLLM's C++ kernel
(``csrc/fused_qknorm_rope_kernel.cu``): RMSNorm over the whole head in fp32,
RoPE on the first ``rotary_dim`` lanes (NeoX or interleaved), everything kept in
fp32 until a single rounding at the store.
"""

import pytest
import torch

import flaggems_vllm

# Device-independent guard: on a non-CUDA vendor stack `torch.cuda.is_available()`
# is False even though the accelerator is usable, which silently skipped every
# case and made the suite look green. Follow the repo convention instead:
# `flaggems_vllm.device` is the device the backend actually runs on.
_DEVICE = str(flaggems_vllm.device)
_ACCEL_AVAILABLE = _DEVICE != "cpu"


def _graph_api():
    """Return ``(graph class, capture context)`` for the active device, or None.

    Vendor stacks expose graph capture under their own module: MUSA has
    ``torch.musa.MUSAGraph`` while ``torch.cuda.CUDAGraph`` there is only a
    dummy base class whose constructor raises ``RuntimeError: Tried to
    instantiate dummy base class CUDAGraph``.  Probing ``torch.cuda`` alone
    therefore under-reports the capability and turned a working runtime into
    a skip.  Instantiate the class that belongs to ``flaggems_vllm.device``
    and require its capture context.
    """
    if not _ACCEL_AVAILABLE:
        return None
    modules = {
        "cuda": ("cuda", "CUDAGraph"),
        "musa": ("musa", "MUSAGraph"),
        "npu": ("npu", "NPUGraph"),
    }
    if _DEVICE not in modules:
        return None
    module_name, graph_name = modules[_DEVICE]
    module = getattr(torch, module_name, None)
    if module is None:
        return None
    graph_cls = getattr(module, graph_name, None)
    graph_ctx = getattr(module, "graph", None)
    if graph_cls is None or graph_ctx is None:
        return None
    try:
        graph_cls()
    except Exception:
        return None
    return graph_cls, graph_ctx


def _graph_available():
    return _graph_api() is not None


pytestmark = [
    pytest.mark.fused_qk_norm_rope,
    pytest.mark.skipif(
        not _ACCEL_AVAILABLE, reason=f"accelerator required (device={_DEVICE})"
    ),
]

TOLERANCE = {
    torch.bfloat16: (0.02, 1e-2),
    torch.float16: (2e-3, 2e-3),
}
EPS = 1e-6


def _norm(x, weight, eps):
    """RMSNorm in fp32, no rounding yet."""
    xf = x.float()
    inv_rms = torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps)
    return xf * (inv_rms * weight.float())


def _rope_neox(x, cos, sin, rotary_dim):
    half = rotary_dim // 2
    x1, x2 = x[..., :half], x[..., half:rotary_dim]
    rotated = torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1)
    return torch.cat((rotated, x[..., rotary_dim:]), dim=-1)


def _rope_interleaved(x, cos, sin, rotary_dim):
    even, odd = x[..., :rotary_dim:2], x[..., 1:rotary_dim:2]
    rotated = torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1)
    rotated = rotated.flatten(-2)
    return torch.cat((rotated, x[..., rotary_dim:]), dim=-1)


def literal_fused_qk_norm_rope(
    qkv,
    num_heads_q,
    num_heads_k,
    num_heads_v,
    head_dim,
    eps,
    q_weight,
    k_weight,
    cos_sin_cache,
    is_neox,
    position_ids,
):
    tokens = qkv.shape[0]
    heads = num_heads_q + num_heads_k + num_heads_v
    x = qkv.float().view(tokens, heads, head_dim)
    rotary_dim = cos_sin_cache.shape[1]
    half = rotary_dim // 2

    phase = cos_sin_cache[position_ids.long()].float()
    cos = phase[:, None, :half]
    sin = phase[:, None, half:rotary_dim]
    rope = _rope_neox if is_neox else _rope_interleaved

    out = x.clone()
    out[:, :num_heads_q] = rope(
        _norm(x[:, :num_heads_q], q_weight, eps), cos, sin, rotary_dim
    )
    out[:, num_heads_q : num_heads_q + num_heads_k] = rope(
        _norm(x[:, num_heads_q : num_heads_q + num_heads_k], k_weight, eps),
        cos,
        sin,
        rotary_dim,
    )
    return out.reshape(tokens, heads * head_dim).to(qkv.dtype)


def _make_inputs(
    tokens,
    num_heads_q,
    num_heads_k,
    num_heads_v,
    head_dim,
    rotary_dim,
    dtype,
    is_neox=True,
    max_pos=256,
    seed=20261106,
    row_gap=0,
):
    device = _DEVICE
    generator = torch.Generator(device=device).manual_seed(seed)
    heads = num_heads_q + num_heads_k + num_heads_v
    qkv_backing = torch.randn(
        (tokens, heads * head_dim + row_gap),
        generator=generator,
        device=device,
        dtype=dtype,
    )
    qkv = qkv_backing[:, : heads * head_dim]
    q_weight = (torch.randn((head_dim,), generator=generator, device=device) * 0.1).to(
        dtype
    )
    k_weight = (torch.randn((head_dim,), generator=generator, device=device) * 0.1).to(
        dtype
    )
    angle = torch.randn((max_pos, rotary_dim // 2), generator=generator, device=device)
    if is_neox:
        cos_sin_cache = torch.cat((angle.cos(), angle.sin()), dim=-1)
    else:
        # Interleaved caches store [cos | sin] the same way; only the pairing
        # inside the kernel changes.
        cos_sin_cache = torch.cat((angle.cos(), angle.sin()), dim=-1)
    cos_sin_cache = cos_sin_cache.to(dtype)
    positions = torch.randint(
        max_pos, (tokens,), generator=generator, device=device, dtype=torch.int64
    )
    return (
        qkv,
        num_heads_q,
        num_heads_k,
        num_heads_v,
        head_dim,
        q_weight,
        k_weight,
        cos_sin_cache,
        is_neox,
        positions,
    )


@pytest.mark.fused_qk_norm_rope
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize(
    "head_dim,rotary_dim,is_neox",
    [
        (128, 128, True),
        (128, 64, True),
        (64, 32, True),
        (128, 64, False),
        (256, 128, True),
    ],
)
@pytest.mark.parametrize("tokens", [0, 1, 7, 32])
def test_matches_literal_reference(tokens, head_dim, rotary_dim, is_neox, dtype):
    nq, nk, nv = 8, 2, 2
    inputs = _make_inputs(
        tokens, nq, nk, nv, head_dim, rotary_dim, dtype, is_neox=is_neox
    )
    qkv = inputs[0]
    want = literal_fused_qk_norm_rope(*inputs[:5], EPS, *inputs[5:])

    got = qkv.clone()
    flaggems_vllm.fused_qk_norm_rope(got, *inputs[1:5], EPS, *inputs[5:], -1)

    atol, rtol = TOLERANCE[dtype]
    torch.testing.assert_close(got, want, atol=atol, rtol=rtol)


@pytest.mark.fused_qk_norm_rope
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("is_neox", [True, False])
@pytest.mark.parametrize("eps", [1e-5, 1e-6])
@pytest.mark.parametrize("rotary_dim", [128, 64, 32])
def test_matches_official_geometry(dtype, is_neox, eps, rotary_dim):
    """vLLM 0.34 ``test_fused_qk_norm_rope`` parameter grid.

    Upstream fixes num_heads=16, num_kv_heads=4, num_kv_heads_v=4,
    head_dim=128 and num_tokens=4, and sweeps dtype x is_neox x eps x
    rotary_ratio (rotary_dim 128/64/32).  The literal reference below is the
    same one the hand-written tests use; only the case set is upstream's.
    """
    nq, nk, nv, head_dim, tokens = 16, 4, 4, 128, 4
    inputs = _make_inputs(
        tokens, nq, nk, nv, head_dim, rotary_dim, dtype, is_neox=is_neox
    )
    qkv = inputs[0]
    want = literal_fused_qk_norm_rope(*inputs[:5], eps, *inputs[5:])

    got = qkv.clone()
    flaggems_vllm.fused_qk_norm_rope(got, *inputs[1:5], eps, *inputs[5:], -1)

    atol, rtol = TOLERANCE[dtype]
    torch.testing.assert_close(got, want, atol=atol, rtol=rtol)


@pytest.mark.fused_qk_norm_rope
def test_leaves_v_heads_untouched():
    tokens, nq, nk, nv, hd, rd, dtype = 9, 4, 2, 3, 128, 64, torch.bfloat16
    inputs = _make_inputs(tokens, nq, nk, nv, hd, rd, dtype)
    qkv = inputs[0]
    before = qkv.clone()
    flaggems_vllm.fused_qk_norm_rope(qkv, nq, nk, nv, hd, EPS, *inputs[5:], -1)

    v_start = (nq + nk) * hd
    assert torch.equal(qkv[:, v_start:], before[:, v_start:])
    # ... and the q/k heads really were rewritten.
    assert not torch.equal(qkv[:, :v_start], before[:, :v_start])


@pytest.mark.fused_qk_norm_rope
@pytest.mark.parametrize("is_neox", [True, False])
def test_non_contiguous_rows(is_neox):
    tokens, nq, nk, nv, hd, rd, dtype = 5, 4, 2, 2, 128, 64, torch.bfloat16
    inputs = _make_inputs(
        tokens, nq, nk, nv, hd, rd, dtype, is_neox=is_neox, row_gap=13
    )
    qkv = inputs[0]
    assert qkv.stride(0) != qkv.shape[1]
    want = literal_fused_qk_norm_rope(*inputs[:5], EPS, *inputs[5:])

    got = qkv.clone()
    flaggems_vllm.fused_qk_norm_rope(got, nq, nk, nv, hd, EPS, *inputs[5:], -1)
    torch.testing.assert_close(got, want, atol=0.02, rtol=1e-2)


@pytest.mark.fused_qk_norm_rope
@pytest.mark.skipif(
    not _graph_available(),
    reason=f"graph capture unavailable on {_DEVICE} runtime",
)
def test_cuda_graph_capture():
    tokens, nq, nk, nv, hd, rd, dtype = 8, 4, 2, 2, 128, 64, torch.bfloat16
    max_pos = 128
    inputs = _make_inputs(tokens, nq, nk, nv, hd, rd, dtype, max_pos=max_pos)
    qkv, positions = inputs[0], inputs[-1]

    def run():
        flaggems_vllm.fused_qk_norm_rope(qkv, nq, nk, nv, hd, EPS, *inputs[5:], -1)

    run()  # warm the kernel before capture
    graph_cls, graph_ctx = _graph_api()
    graph = graph_cls()
    with graph_ctx(graph):
        run()
    gen = torch.Generator(device=_DEVICE).manual_seed(20261107)
    qkv.normal_(generator=gen)
    # Re-roll positions in place (never bump: ``positions + 1`` can leave the
    # cos/sin cache) so the replay still reads them through the graph.
    positions.copy_(
        torch.randint(
            0,
            max_pos,
            positions.shape,
            generator=gen,
            dtype=positions.dtype,
            device=positions.device,
        )
    )
    # The op rewrites ``qkv`` in place, so snapshot the values the replay is
    # about to consume before running it.
    before = [x.clone() if isinstance(x, torch.Tensor) else x for x in inputs]
    graph.replay()
    want = literal_fused_qk_norm_rope(*before[:5], EPS, *before[5:])
    torch.testing.assert_close(qkv, want, atol=0.02, rtol=1e-2)


@pytest.mark.fused_qk_norm_rope
@pytest.mark.fused_qk_norm_rope
def test_accepts_int32_positions():
    """Contract (REVIEW M1): int32 positions are accepted and mean the same."""
    tokens, nq, nk, nv, hd, rd, dtype = 5, 4, 2, 2, 128, 64, torch.bfloat16
    inputs = _make_inputs(tokens, nq, nk, nv, hd, rd, dtype, max_pos=32)
    qkv64, qkv32 = inputs[0].clone(), inputs[0].clone()
    flaggems_vllm.fused_qk_norm_rope(
        qkv64, nq, nk, nv, hd, EPS, *inputs[5:9], inputs[9], -1
    )
    flaggems_vllm.fused_qk_norm_rope(
        qkv32, nq, nk, nv, hd, EPS, *inputs[5:9], inputs[9].to(torch.int32), -1
    )
    assert torch.equal(qkv64, qkv32)


def test_invalid_arguments():
    tokens, nq, nk, nv, hd, rd, dtype = 2, 4, 2, 2, 128, 64, torch.bfloat16
    inputs = _make_inputs(tokens, nq, nk, nv, hd, rd, dtype)
    qkv = inputs[0]
    q_weight, k_weight = inputs[5], inputs[6]
    cache, positions = inputs[7], inputs[9]

    with pytest.raises(ValueError):
        flaggems_vllm.fused_qk_norm_rope(
            qkv.unsqueeze(0),
            nq,
            nk,
            nv,
            hd,
            EPS,
            q_weight,
            k_weight,
            cache,
            True,
            positions,
            -1,
        )
    with pytest.raises(ValueError):
        flaggems_vllm.fused_qk_norm_rope(
            qkv,
            nq + 1,
            nk,
            nv,
            hd,
            EPS,
            q_weight,
            k_weight,
            cache,
            True,
            positions,
            -1,
        )
    with pytest.raises(NotImplementedError):
        flaggems_vllm.fused_qk_norm_rope(
            qkv,
            nq,
            nk,
            nv,
            96,
            EPS,
            q_weight,
            k_weight,
            cache,
            True,
            positions,
            -1,
        )
    with pytest.raises(ValueError):
        flaggems_vllm.fused_qk_norm_rope(
            qkv,
            nq,
            nk,
            nv,
            hd,
            EPS,
            q_weight,
            k_weight,
            cache[:, :-1],
            True,
            positions,
            -1,
        )
    with pytest.raises(ValueError):
        flaggems_vllm.fused_qk_norm_rope(
            qkv,
            nq,
            nk,
            nv,
            hd,
            EPS,
            q_weight,
            k_weight,
            torch.nn.functional.pad(cache, (0, hd + 32 - cache.shape[1])),
            True,
            positions,
            -1,
        )
    with pytest.raises(ValueError):
        flaggems_vllm.fused_qk_norm_rope(
            qkv,
            nq,
            nk,
            nv,
            hd,
            EPS,
            q_weight,
            k_weight,
            cache,
            True,
            positions.to(torch.int16),
            -1,
        )
    with pytest.raises(ValueError):
        flaggems_vllm.fused_qk_norm_rope(
            qkv,
            nq,
            nk,
            nv,
            hd,
            EPS,
            q_weight,
            k_weight,
            cache,
            True,
            positions,
            3,
        )
    with pytest.raises(NotImplementedError):
        flaggems_vllm.fused_qk_norm_rope(
            qkv.float(),
            nq,
            nk,
            nv,
            hd,
            EPS,
            q_weight.float(),
            k_weight.float(),
            cache.float(),
            True,
            positions,
            -1,
        )
