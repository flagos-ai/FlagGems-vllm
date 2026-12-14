# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Functional tests for the fused QK-RMSNorm + partial RoPE + gate split op.

Reference sequence (mirrors the vLLM docstring): split ``[q | gate]`` and
``k``, apply GemmaRMSNorm (effective weight, fp32 math with one rounding to
the storage dtype), apply NeoX partial RoPE to the first ``rotary_dim``
elements, and copy the gate chunk verbatim.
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
    pytest.mark.fused_qk_rmsnorm_rope_gate,
    pytest.mark.skipif(
        not _ACCEL_AVAILABLE, reason=f"accelerator required (device={_DEVICE})"
    ),
]

# Error budget, not a fudge factor.  Both the reference and the kernel round
# the fp32 RMSNorm output once to the storage dtype before RoPE, so the
# remaining error is RoPE evaluation order only:
#   * fp16 (10-bit significand): <= ~4 ulp => 2e-3 relative is enough;
#   * bf16 (8-bit significand): one rounding step is ~0.4% relative and a
#     single norm+rope pass keeps unit-variance inputs within 2% absolute at
#     the 5-sigma tail, hence (0.02, 1e-2).  atol covers small elements and
#     rtol the large ones.
TOLERANCE = {
    torch.bfloat16: (0.02, 1e-2),
    torch.float16: (2e-3, 2e-3),
}


def _norm_roundtrip(x, weight, eps, out_dtype):
    """fp32 RMSNorm with a single rounding to ``out_dtype`` before RoPE."""
    x = x.float()
    inv_rms = torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)
    return (x * inv_rms * weight.float()).to(out_dtype).float()


def _rope_neox(x, cos, sin, rotary_dim):
    half = rotary_dim // 2
    x1, x2 = x[..., :half], x[..., half:rotary_dim]
    rotated = torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1)
    return torch.cat((rotated, x[..., rotary_dim:]), dim=-1)


def literal_fused_qk_rmsnorm_rope_gate(
    q_gate, k, q_weight, k_weight, cos_sin_cache, positions, eps, nq, nkv, hd, rd
):
    tokens = q_gate.shape[0]
    qg = q_gate.float().view(tokens, nq, 2 * hd)
    q_raw, gate = qg[..., :hd], qg[..., hd:]
    k_raw = k.float().view(tokens, nkv, hd)

    q_norm = _norm_roundtrip(q_raw, q_weight, eps, q_gate.dtype)
    k_norm = _norm_roundtrip(k_raw, k_weight, eps, k.dtype)

    phase = cos_sin_cache[positions].float()  # (tokens, rotary_dim)
    half = rd // 2
    cos = phase[:, None, :half]
    sin = phase[:, None, half:rd]

    q_out = _rope_neox(q_norm, cos, sin, rd).reshape(tokens, nq * hd)
    k_out = _rope_neox(k_norm, cos, sin, rd).reshape(tokens, nkv * hd)
    return (
        q_out.to(q_gate.dtype),
        k_out.to(k.dtype),
        gate.reshape(tokens, nq * hd).to(q_gate.dtype),
    )


def _make_inputs(
    tokens, nq, nkv, hd, rd, dtype, max_pos=256, seed=20261106, cache_dtype=None
):
    device = _DEVICE
    generator = torch.Generator(device=device).manual_seed(seed)
    q_gate = torch.randn(
        (tokens, nq * 2 * hd), generator=generator, device=device, dtype=dtype
    )
    k = torch.randn((tokens, nkv * hd), generator=generator, device=device, dtype=dtype)
    q_weight = (torch.randn((hd,), generator=generator, device=device) * 0.1).to(dtype)
    k_weight = (torch.randn((hd,), generator=generator, device=device) * 0.1).to(dtype)
    angle = torch.randn((max_pos, rd // 2), generator=generator, device=device)
    cos_sin_cache = torch.cat((angle.cos(), angle.sin()), dim=-1).to(
        dtype if cache_dtype is None else cache_dtype
    )
    positions = torch.randint(
        max_pos, (tokens,), generator=generator, device=device, dtype=torch.int64
    )
    return q_gate, k, q_weight, k_weight, cos_sin_cache, positions


@pytest.mark.fused_qk_rmsnorm_rope_gate
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("head_dim,rotary_dim", [(128, 128), (128, 64), (64, 32)])
@pytest.mark.parametrize("tokens", [0, 1, 7, 32])
def test_matches_literal_reference(tokens, head_dim, rotary_dim, dtype):
    nq, nkv = 8, 2
    inputs = _make_inputs(tokens, nq, nkv, head_dim, rotary_dim, dtype)
    q_gate = inputs[0]

    got = flaggems_vllm.fused_qk_rmsnorm_rope_gate(
        *inputs, 1e-6, nq, nkv, head_dim, rotary_dim
    )
    want = literal_fused_qk_rmsnorm_rope_gate(
        *inputs, 1e-6, nq, nkv, head_dim, rotary_dim
    )
    atol, rtol = TOLERANCE[dtype]
    for actual, expected in zip(got[:2], want[:2]):
        assert actual.shape[-1] == expected.shape[-1]
        torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)
    # The gate chunk is a verbatim copy, so it must match bitwise.
    expected_gate = q_gate.view(tokens, nq, 2 * head_dim)[..., head_dim:]
    assert torch.equal(got[2], expected_gate.reshape(tokens, nq * head_dim))


@pytest.mark.fused_qk_rmsnorm_rope_gate
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("cache_dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_cache_dtype_is_independent_of_input(dtype, cache_dtype):
    """vLLM dispatches qk_t and cos_sin_t separately, so a fp32 cache with bf16
    activations is a legal call and must not be rejected."""
    tokens, nq, nkv, head_dim, rotary_dim = 11, 16, 2, 256, 64
    inputs = _make_inputs(
        tokens, nq, nkv, head_dim, rotary_dim, dtype, cache_dtype=cache_dtype
    )
    got = flaggems_vllm.fused_qk_rmsnorm_rope_gate(
        *inputs, 1e-6, nq, nkv, head_dim, rotary_dim
    )
    want = literal_fused_qk_rmsnorm_rope_gate(
        *inputs, 1e-6, nq, nkv, head_dim, rotary_dim
    )
    for actual, expected in zip(got, want):
        torch.testing.assert_close(actual, expected, atol=0.05, rtol=2e-2)


@pytest.mark.parametrize("rotary_dim", [64, 128])
def test_non_contiguous_rows(rotary_dim):
    tokens, nq, nkv, hd, dtype = 5, 4, 2, 128, torch.bfloat16
    generator = torch.Generator(device=_DEVICE).manual_seed(20261106)
    backing_q = torch.randn(
        (tokens, 2 * nq * 2 * hd), generator=generator, device=_DEVICE, dtype=dtype
    )
    backing_k = torch.randn(
        (tokens, 3 * nkv * hd), generator=generator, device=_DEVICE, dtype=dtype
    )
    q_gate = backing_q[:, : nq * 2 * hd]  # row stride is twice the row length
    k = backing_k[:, : nkv * hd]
    assert q_gate.stride(0) != q_gate.shape[1]
    q_weight = (
        torch.randn((hd,), generator=generator, device=_DEVICE, dtype=dtype) * 0.1
    )
    k_weight = (
        torch.randn((hd,), generator=generator, device=_DEVICE, dtype=dtype) * 0.1
    )
    angle = torch.randn((64, rotary_dim // 2), generator=generator, device=_DEVICE)
    cos_sin_cache = torch.cat((angle.cos(), angle.sin()), -1).to(dtype)
    positions = torch.arange(tokens, device=_DEVICE, dtype=torch.int32)

    got = flaggems_vllm.fused_qk_rmsnorm_rope_gate(
        q_gate,
        k,
        q_weight,
        k_weight,
        cos_sin_cache,
        positions,
        1e-6,
        nq,
        nkv,
        hd,
        rotary_dim,
    )
    want = literal_fused_qk_rmsnorm_rope_gate(
        q_gate,
        k,
        q_weight,
        k_weight,
        cos_sin_cache,
        positions.long(),
        1e-6,
        nq,
        nkv,
        hd,
        rotary_dim,
    )
    for actual, expected in zip(got, want):
        torch.testing.assert_close(actual, expected, atol=0.02, rtol=1e-2)


def test_partial_rotary_keeps_tail():
    """Only the first rotary_dim elements may change; the tail is norm-only."""
    tokens, nq, nkv, hd, rd, dtype = 3, 4, 2, 128, 32, torch.bfloat16
    inputs = _make_inputs(tokens, nq, nkv, hd, rd, dtype)
    q_gate, k = inputs[0], inputs[1]
    q_out, k_out, _ = flaggems_vllm.fused_qk_rmsnorm_rope_gate(
        *inputs, 1e-6, nq, nkv, hd, rd
    )
    # rotary_dim == 32 == head_dim // 4 leaves the [32, 128) tail untouched by
    # the rotation, but it is still normalized, so compare against the norm.
    q_norm = _norm_roundtrip(
        q_gate.float().view(tokens, nq, 2 * hd)[..., :hd], inputs[2], 1e-6, dtype
    )
    k_norm = _norm_roundtrip(k.float().view(tokens, nkv, hd), inputs[3], 1e-6, dtype)
    torch.testing.assert_close(
        q_out.view(tokens, nq, hd)[..., rd:],
        q_norm[..., rd:].to(dtype),
        atol=0.02,
        rtol=1e-2,
    )
    torch.testing.assert_close(
        k_out.view(tokens, nkv, hd)[..., rd:],
        k_norm[..., rd:].to(dtype),
        atol=0.02,
        rtol=1e-2,
    )


@pytest.mark.skipif(
    not _graph_available(),
    reason=f"graph capture unavailable on {_DEVICE} runtime",
)
def test_cuda_graph_capture():
    """The op is stateless and out-of-place, so it must be graph-capturable."""
    tokens, nq, nkv, hd, rd, dtype = 8, 4, 2, 128, 64, torch.bfloat16
    # positions get bumped by one before the replay, so leave headroom in the
    # cos/sin cache to avoid reading past its last row.
    inputs = _make_inputs(tokens, nq, nkv, hd, rd, dtype, max_pos=128)
    positions = inputs[5]

    def run():
        return flaggems_vllm.fused_qk_rmsnorm_rope_gate(*inputs, 1e-6, nq, nkv, hd, rd)

    run()  # warm the kernel before capture
    graph_cls, graph_ctx = _graph_api()
    graph = graph_cls()
    with graph_ctx(graph):
        captured = run()
    # A position of ``max_pos - 1`` must wrap instead of reading past the
    # last cos/sin row (the historical device-side assert came from this).
    positions.add_(1).remainder_(inputs[4].shape[0])
    graph.replay()
    want = literal_fused_qk_rmsnorm_rope_gate(*inputs, 1e-6, nq, nkv, hd, rd)
    for actual, expected in zip(captured[:2], want[:2]):
        torch.testing.assert_close(actual, expected, atol=0.02, rtol=1e-2)


@pytest.mark.fused_qk_rmsnorm_rope_gate
def test_positions_at_cache_boundary():
    """Both ends of the cos/sin cache are addressable (off-by-one regression)."""
    tokens, nq, nkv, hd, rd, dtype = 4, 4, 2, 128, 64, torch.bfloat16
    max_pos = 16
    inputs = _make_inputs(tokens, nq, nkv, hd, rd, dtype, max_pos=max_pos)
    positions = torch.tensor(
        [0, max_pos - 1, max_pos - 1, 0], device=_DEVICE, dtype=torch.int64
    )
    inputs = (*inputs[:5], positions)
    got = flaggems_vllm.fused_qk_rmsnorm_rope_gate(*inputs, 1e-6, nq, nkv, hd, rd)
    want = literal_fused_qk_rmsnorm_rope_gate(*inputs, 1e-6, nq, nkv, hd, rd)
    for actual, expected in zip(got, want):
        torch.testing.assert_close(actual, expected, atol=0.02, rtol=1e-2)


@pytest.mark.fused_qk_rmsnorm_rope_gate
def test_position_dtype_contract():
    """Contract (REVIEW M1): int32 and int64 positions select the same rows."""
    tokens, nq, nkv, hd, rd, dtype = 6, 4, 2, 128, 64, torch.bfloat16
    inputs = _make_inputs(tokens, nq, nkv, hd, rd, dtype, max_pos=32)
    out64 = flaggems_vllm.fused_qk_rmsnorm_rope_gate(*inputs, 1e-6, nq, nkv, hd, rd)
    out32 = flaggems_vllm.fused_qk_rmsnorm_rope_gate(
        *inputs[:5], inputs[5].to(torch.int32), 1e-6, nq, nkv, hd, rd
    )
    for a, b in zip(out64, out32):
        assert torch.equal(a, b)


def test_invalid_arguments():
    tokens, nq, nkv, hd, dtype = 2, 4, 2, 128, torch.bfloat16
    inputs = _make_inputs(tokens, nq, nkv, hd, 128, dtype)

    with pytest.raises(ValueError):
        flaggems_vllm.fused_qk_rmsnorm_rope_gate(
            *inputs, 1e-6, nq, nkv, hd, 127  # odd rotary_dim
        )
    with pytest.raises(ValueError):
        flaggems_vllm.fused_qk_rmsnorm_rope_gate(
            *inputs, 1e-6, nq, nkv, hd, hd + 2  # rotary_dim > head_dim
        )
    with pytest.raises(ValueError):
        flaggems_vllm.fused_qk_rmsnorm_rope_gate(
            *inputs, 1e-6, nq + 1, nkv, hd, 128  # head count mismatch
        )

    q_gate, k = inputs[0], inputs[1]
    with pytest.raises(NotImplementedError):
        flaggems_vllm.fused_qk_rmsnorm_rope_gate(
            q_gate.float(),
            k.float(),
            inputs[2].float(),
            inputs[3].float(),
            inputs[4].float(),
            inputs[5],
            1e-6,
            nq,
            nkv,
            hd,
            128,
        )


def _mrope_cos_sin(cos_sin_cache, positions3, section, rd):
    """Per-frequency (cos, sin) for 2-D MRoPE, shaped ``(tokens, 1, rd // 2)``.

    Mirrors the vLLM frequency partition: index ``i`` takes the H position when
    ``i % 3 == 1`` and ``i < 3 * section[1]``, the W position when
    ``i % 3 == 2`` and ``i < 3 * section[2]``, else the text position.
    """
    half = rd // 2
    ids = torch.arange(half, device=positions3.device)
    is_h = (ids % 3 == 1) & (ids < 3 * section[1])
    is_w = (ids % 3 == 2) & (ids < 3 * section[2])
    pos = torch.where(
        is_h,
        positions3[1][:, None],
        torch.where(is_w, positions3[2][:, None], positions3[0][:, None]),
    ).long()
    rows = cos_sin_cache.float()[pos]  # (tokens, half, rd)
    idx = ids[None, :, None].expand(rows.shape[0], half, 1)
    cos = rows.gather(2, idx).squeeze(2)
    sin = rows.gather(2, idx + half).squeeze(2)
    return cos[:, None, :], sin[:, None, :]


def _rope_cos_sin_1d(cos_sin_cache, positions, rd):
    """Per-frequency (cos, sin) for plain 1-D positions, ``(tokens, 1, rd//2)``."""
    half = rd // 2
    rows = cos_sin_cache.float()[positions]  # (tokens, rd) == [cos | sin]
    return rows[:, None, :half], rows[:, None, half : 2 * half]


@pytest.mark.fused_qk_rmsnorm_rope_gate
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("tokens", [1, 4, 7, 32, 37])
@pytest.mark.parametrize(
    "nq,nkv,section",
    [(24, 4, None), (16, 2, (11, 11, 10))],
    ids=["rope", "interleaved-mrope"],
)
def test_matches_official_geometry(tokens, nq, nkv, section, dtype):
    """vLLM 0.34 ``test_fused_qk_norm_rope_gate`` parameter grid.

    Upstream fixes head_dim=256 and rotary_dim=64 and sweeps two rope modes
    (plain: 24 q / 4 kv heads, interleaved MRoPE: 16 q / 2 kv heads with
    section (11,11,10)) over num_tokens [1,4,37].  We keep the token axis
    dense (adding the 7/32 the hand-written sweep already used) and add fp16
    next to upstream's bf16, which the kernel also supports.

    ``norm_beta=1.0`` encodes GemmaRMSNorm's effective weight ``1 + weight``,
    matching the reference upstream builds; with ``section=None`` the op takes
    1-D positions and plain NeoX RoPE.
    """
    hd, rd = 256, 64  # official test shape
    beta = 1.0
    q_gate, k, q_w, k_w, cache, positions = _make_inputs(
        tokens, nq, nkv, hd, rd, dtype, max_pos=256
    )
    if section is None:
        pos_arg = positions
        cos, sin = _rope_cos_sin_1d(cache, positions, rd)
    else:
        pos_arg = torch.stack((positions, positions // 2, positions // 3)).contiguous()
        cos, sin = _mrope_cos_sin(cache, pos_arg, section, rd)

    got = flaggems_vllm.fused_qk_rmsnorm_rope_gate(
        q_gate, k, q_w, k_w, cache, pos_arg, 1e-6, nq, nkv, hd, rd, section, beta
    )

    qg = q_gate.float().view(tokens, nq, 2 * hd)
    q_raw, gate = qg[..., :hd], qg[..., hd:]
    k_raw = k.float().view(tokens, nkv, hd)
    q_norm = _norm_roundtrip(q_raw, q_w.float() + beta, 1e-6, q_gate.dtype)
    k_norm = _norm_roundtrip(k_raw, k_w.float() + beta, 1e-6, k.dtype)
    want_q = _rope_neox(q_norm, cos, sin, rd).reshape(tokens, nq * hd).to(q_gate.dtype)
    want_k = _rope_neox(k_norm, cos, sin, rd).reshape(tokens, nkv * hd).to(k.dtype)

    atol, rtol = TOLERANCE[dtype]
    torch.testing.assert_close(got[0], want_q, atol=atol, rtol=rtol)
    torch.testing.assert_close(got[1], want_k, atol=atol, rtol=rtol)
    torch.testing.assert_close(
        got[2], gate.reshape(tokens, nq * hd).to(q_gate.dtype), atol=0, rtol=0
    )


@pytest.mark.fused_qk_rmsnorm_rope_gate
def test_mrope_argument_contract():
    """MRoPE needs 2-D positions and sections that sum to ``rotary_dim // 2``."""
    tokens, nq, nkv, hd, rd, dtype = 3, 4, 2, 128, 64, torch.bfloat16
    inputs = _make_inputs(tokens, nq, nkv, hd, rd, dtype, max_pos=32)
    q_gate, k, q_w, k_w, cache, positions = inputs
    pos3 = torch.stack((positions, positions, positions)).contiguous()

    with pytest.raises(ValueError):
        flaggems_vllm.fused_qk_rmsnorm_rope_gate(
            q_gate, k, q_w, k_w, cache, positions, 1e-6, nq, nkv, hd, rd, (11, 11, 10)
        )  # 1-D positions with mrope_section
    with pytest.raises(ValueError):
        flaggems_vllm.fused_qk_rmsnorm_rope_gate(
            q_gate, k, q_w, k_w, cache, pos3, 1e-6, nq, nkv, hd, rd, (11, 11, 9)
        )  # sum != rd // 2
