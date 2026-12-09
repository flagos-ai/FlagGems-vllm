# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Functional tests for the fused DeepSeek-V3.2 query-path op.

``flaggems_vllm.fused_q_cutedsl`` is the Triton port of vLLM's ``fused_q``
kernel: it rotates the q_pe lanes (always interleaved in that kernel) and, when
requested, packs ``[ql_nope | q_pe]`` into an FP8 MQA query; the optional
indexer branch ropes the indexer query, quantizes it with a ue8m0 scale and
folds that scale into the indexer weights.

FP8 outputs are compared as float with one-quantization-step tolerance, because
the reference multiplies/divides in a slightly different order.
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


def _float64_supported():
    """torch_npu silently downcasts float64 to float32 (910B4 has no FP64)."""
    return torch.zeros(1, device=_DEVICE).double().dtype == torch.float64


pytestmark = [
    pytest.mark.fused_q_cutedsl,
    pytest.mark.skipif(
        not _ACCEL_AVAILABLE, reason=f"accelerator required (device={_DEVICE})"
    ),
]

FP8_MAX = 448.0
ROPE_DIM = 64
QL_NOPE_DIM = 512
IDX_HEAD_DIM = 128
EPS_SCALE = 1.0
SOFTMAX_SCALE = 1.0
HEAD_SCALE = 1.0


def _rope(part, cos, sin, interleave):
    rotary_dim = 2 * cos.shape[-1]
    half = cos.shape[-1]
    if interleave:
        even, odd = part[..., :rotary_dim:2], part[..., 1:rotary_dim:2]
        rotated = torch.stack((even * cos - odd * sin, even * sin + odd * cos), -1)
        rotated = rotated.flatten(-2)
    else:
        lo, hi = part[..., :half], part[..., half:rotary_dim]
        rotated = torch.cat((lo * cos - hi * sin, hi * cos + lo * sin), -1)
    return torch.cat((rotated, part[..., rotary_dim:]), -1)


def _fp8_storage(values, dtype=torch.float8_e4m3fn):
    """Encode ``values`` as ``dtype`` bytes, never casting on the device.

    Ascend 910B4 has no device-side FP8 conversion: torch_npu lowers
    ``Tensor.to(torch.float8_e4m3fn)`` into ``aclnnInplaceCopy``, which fails
    with ``error code is 561103`` before the kernel under test runs (and
    ``aclnnCat``/``aclnnEqual`` reject FP8 for the same reason).  The host cast
    uses the same round-to-nearest-even rule, so only the resulting *bytes*
    cross to the device and ``uint8 -> view(dtype)`` is pure metadata.  This is
    reference-only code: the op itself still writes FP8 integer stores.
    """
    codes = values.detach().float().cpu().to(dtype).view(torch.uint8)
    return codes.to(values.device)


def _fp8(values, dtype=torch.float8_e4m3fn):
    """``values`` as a device ``dtype`` tensor, built bit pattern first."""
    return _fp8_storage(values, dtype).view(dtype)


def _ue8m0_quantize(values):
    amax = values.float().abs().amax(-1, keepdim=True)
    scale = torch.maximum(amax, torch.full_like(amax, 1e-4)) / FP8_MAX
    scale = torch.exp2(torch.ceil(torch.log2(scale)))
    return _fp8(values.float() / scale), scale


def literal_fused_q_cutedsl(
    positions,
    q_pe,
    rope_cache,
    ql_nope,
    q_scale,
    mqa_output,
    idx_q,
    idx_rope_cache,
    idx_weights,
    idx_weights_softmax_scale,
    idx_weights_head_scale,
    idx_q_fp8,
    idx_weights_out,
    has_indexer=True,
    index_rope_interleave=True,
    quantize_mqa=True,
):
    """Pure-torch reference; returns the three output buffers."""
    phase = rope_cache[positions.long()].float()
    half = q_pe.shape[-1] // 2
    cos = phase[:, None, :half]
    sin = phase[:, None, half:]

    roped = _rope(q_pe.float(), cos, sin, interleave=True)
    if quantize_mqa:
        # Concatenate the encoded bytes and reinterpret afterwards: aclnnCat
        # does not accept FP8 (error 161002), uint8 concatenation is supported.
        packed = torch.cat(
            (
                _fp8_storage(ql_nope.float() / q_scale.view(1, 1, 1), mqa_output.dtype),
                _fp8_storage(roped / q_scale.view(1, 1, 1), mqa_output.dtype),
            ),
            -1,
        ).view(mqa_output.dtype)
        want_mqa = packed
    else:
        want_mqa = roped.to(mqa_output.dtype)

    if not has_indexer:
        return want_mqa, None, None

    idx_phase = idx_rope_cache[positions.long()].float()
    idx_half = idx_rope_cache.shape[1] // 2
    idx_cos = idx_phase[:, None, :idx_half]
    idx_sin = idx_phase[:, None, idx_half:]
    roped_idx = _rope(idx_q.float(), idx_cos, idx_sin, interleave=index_rope_interleave)
    want_idx_fp8, scale = _ue8m0_quantize(roped_idx)
    want_weights = (
        idx_weights.float()
        * scale.squeeze(-1)
        * idx_weights_softmax_scale
        * idx_weights_head_scale
    ).to(idx_weights_out.dtype)
    return want_mqa, want_idx_fp8, want_weights


def _make_inputs(
    tokens,
    heads=16,
    idx_heads=16,
    max_pos=256,
    dtype=torch.bfloat16,
    has_indexer=True,
    quantize_mqa=True,
    idx_rope_dim=IDX_HEAD_DIM,
    seed=20261106,
):
    device = _DEVICE
    generator = torch.Generator(device=device).manual_seed(seed)
    positions = torch.randint(
        max_pos, (tokens,), generator=generator, device=device, dtype=torch.int64
    )
    q_pe = torch.randn(
        (tokens, heads, ROPE_DIM), generator=generator, device=device
    ).to(dtype)
    rope_cache = torch.randn(
        (max_pos, ROPE_DIM), generator=generator, device=device
    ).to(dtype)
    ql_nope = torch.randn(
        (tokens, heads, QL_NOPE_DIM), generator=generator, device=device
    ).to(dtype)
    q_scale = (torch.rand(1, generator=generator, device=device) + 1.0).float()
    if quantize_mqa:
        mqa_output = torch.empty(
            (tokens, heads, QL_NOPE_DIM + ROPE_DIM),
            device=device,
            dtype=torch.float8_e4m3fn,
        )
    else:
        mqa_output = torch.empty((tokens, heads, ROPE_DIM), device=device, dtype=dtype)

    if has_indexer:
        idx_q = torch.randn(
            (tokens, idx_heads, IDX_HEAD_DIM), generator=generator, device=device
        ).to(dtype)
        idx_rope_cache = torch.randn(
            (max_pos, idx_rope_dim), generator=generator, device=device
        ).to(dtype)
        idx_weights = torch.rand(
            (tokens, idx_heads), generator=generator, device=device
        ).to(dtype)
        idx_q_fp8 = torch.empty(
            (tokens, idx_heads, IDX_HEAD_DIM),
            device=device,
            dtype=torch.float8_e4m3fn,
        )
        idx_weights_out = torch.empty((tokens, idx_heads), device=device, dtype=dtype)
    else:
        idx_q = idx_rope_cache = idx_weights = None
        idx_q_fp8 = idx_weights_out = None

    return (
        positions,
        q_pe,
        rope_cache,
        ql_nope,
        q_scale,
        mqa_output,
        idx_q,
        idx_rope_cache,
        idx_weights,
        SOFTMAX_SCALE,
        HEAD_SCALE,
        idx_q_fp8,
        idx_weights_out,
        has_indexer,
        True,
        quantize_mqa,
    )


FP8_MAX_CODE_STEP = 1


def _assert_fp8_within_one_step(got, want, name):
    """Compare e4m3fn outputs as *code points* (REVIEW H2).

    ``assert_close(atol=0.07)`` on the float view accepts a full quantization
    step in any direction and cannot see a sign flip near zero.  A quantizer
    either reproduces the correctly-rounded reference bit-for-bit or, if the
    two sides disagree on a tie, lands on one neighbouring code point on the
    same side of zero.  So: sign bits must match (except +-0) and the magnitude
    code may differ by at most one step.
    """
    assert got.dtype == want.dtype, (name, got.dtype, want.dtype)
    assert got.shape == want.shape, (name, got.shape, want.shape)
    # Widen the code points to int32 before reducing: the MUSA muDNN backend
    # rejects int16 reductions (``abs``/``max`` raise "Now muDNN only support
    # float64, float32, half, bfloat16, int32, and int64"), while int32 is in
    # its supported set and is more than enough for 8-bit code points.
    g = got.view(torch.uint8).to(torch.int32)
    w = want.view(torch.uint8).to(torch.int32)
    gmag, wmag = g & 0x7F, w & 0x7F
    gsign, wsign = g >> 7, w >> 7
    both_zero = (gmag == 0) & (wmag == 0)
    bad_sign = int(((gsign != wsign) & ~both_zero).sum())
    assert bad_sign == 0, f"{name}: {bad_sign} sign-bit mismatches"
    max_step = int((gmag - wmag).abs().max()) if gmag.numel() else 0
    assert max_step <= FP8_MAX_CODE_STEP, f"{name}: {max_step} code points apart"


def _assert_mqa(got, want):
    if got.dtype == torch.float8_e4m3fn:
        _assert_fp8_within_one_step(got, want, "mqa")
    else:
        torch.testing.assert_close(got, want, atol=0.02, rtol=1e-2)


def _literal(inputs, interleave=None):
    args = list(inputs)
    if interleave is not None:
        args[14] = interleave
    return literal_fused_q_cutedsl(*args)


def _run(inputs, interleave=True):
    return flaggems_vllm.fused_q_cutedsl(
        *inputs[:12], inputs[12], inputs[13], interleave, inputs[15]
    )


@pytest.mark.fused_q_cutedsl
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("tokens", [1, 7, 32])
@pytest.mark.parametrize("quantize_mqa", [True, False])
def test_matches_literal_reference(tokens, quantize_mqa, dtype):
    inputs = _make_inputs(tokens, quantize_mqa=quantize_mqa, dtype=dtype)
    want_mqa, want_idx_fp8, want_weights = _literal(inputs)

    _run(inputs)
    _assert_mqa(inputs[5], want_mqa)
    _assert_fp8_within_one_step(inputs[11], want_idx_fp8, "index_q_fp8")
    torch.testing.assert_close(inputs[12], want_weights, atol=0.02, rtol=1e-2)


@pytest.mark.fused_q_cutedsl
@pytest.mark.parametrize(
    "heads,idx_heads", [(8, 32), (16, 64)], ids=["glm5.2", "dsv3.2"]
)
@pytest.mark.parametrize("tokens", [1, 4, 17, 512, 4096])
@pytest.mark.parametrize("index_interleave", [True, False])
def test_matches_official_geometry(tokens, heads, idx_heads, index_interleave):
    """vLLM 0.34 ``test_fused_q`` parameter grid.

    Upstream sweeps two model shapes (GLM-5.2: 8 q / 32 index heads;
    DeepSeek-V3.2: 16 q / 64 index heads), num_tokens [1,4,17,512,4096] and
    ``index_rope_interleave`` [T,F], all bf16, with q_scale=0.37,
    softmax_scale=index_head_dim**-0.5, head_scale=index_heads**-0.5 and
    **fp32** indexer weights.  Everything above is reproduced here; the only
    deviation is the cos/sin cache, which this file fills with random angles
    instead of upstream's real 1e4-base frequencies (both sides of the
    comparison read the same cache, so the check is unchanged in strength).
    """
    inputs = list(
        _make_inputs(
            tokens,
            heads=heads,
            idx_heads=idx_heads,
            idx_rope_dim=ROPE_DIM,
            dtype=torch.bfloat16,
        )
    )
    inputs[4] = torch.tensor([0.37], device=_DEVICE, dtype=torch.float32)
    inputs[8] = inputs[8].float()
    inputs[9] = IDX_HEAD_DIM**-0.5
    inputs[10] = idx_heads**-0.5
    inputs[12] = torch.empty_like(inputs[8])
    inputs = tuple(inputs)

    want_mqa, want_idx_fp8, want_weights = _literal(inputs, index_interleave)

    _run(inputs, interleave=index_interleave)
    _assert_mqa(inputs[5], want_mqa)
    _assert_fp8_within_one_step(inputs[11], want_idx_fp8, "index_q_fp8")
    torch.testing.assert_close(inputs[12], want_weights, atol=1e-3, rtol=1e-3)


@pytest.mark.fused_q_cutedsl
@pytest.mark.parametrize("interleave", [True, False])
def test_indexer_rope_layout(interleave):
    inputs = _make_inputs(9, idx_heads=8)
    want_mqa, want_idx_fp8, want_weights = _literal(inputs, interleave)

    _run(inputs, interleave=interleave)
    _assert_mqa(inputs[5], want_mqa)
    _assert_fp8_within_one_step(inputs[11], want_idx_fp8, "index_q_fp8")
    torch.testing.assert_close(inputs[12], want_weights, atol=0.02, rtol=1e-2)


@pytest.mark.fused_q_cutedsl
@pytest.mark.parametrize(
    "heads,idx_heads", [(8, 32), (16, 64)], ids=["glm5.2", "dsv3.2"]
)
@pytest.mark.parametrize("tokens", [1, 11, 17, 512])
def test_without_indexer(tokens, heads, idx_heads):
    """vLLM 0.34 ``test_fused_q_no_indexer`` grid (11 tokens is ours)."""
    inputs = list(
        _make_inputs(
            tokens,
            heads=heads,
            idx_heads=idx_heads,
            has_indexer=False,
            idx_rope_dim=ROPE_DIM,
        )
    )
    inputs[4] = torch.tensor([0.5], device=_DEVICE, dtype=torch.float32)
    inputs = tuple(inputs)
    assert inputs[6] is None and inputs[11] is None

    want_mqa, _, _ = _literal(inputs)
    _run(inputs)
    _assert_mqa(inputs[5], want_mqa)


@pytest.mark.fused_q_cutedsl
def test_zero_tokens():
    inputs = _make_inputs(0)
    before = inputs[5].clone()
    _run(inputs)
    # FP8 has no aclnnEqual on this device (error 161002); compare the bytes.
    assert torch.equal(inputs[5].view(torch.uint8), before.view(torch.uint8))


@pytest.mark.fused_q_cutedsl
@pytest.mark.skipif(
    not _graph_available(),
    reason=f"graph capture unavailable on {_DEVICE} runtime",
)
def test_cuda_graph_capture():
    max_pos = 128
    inputs = _make_inputs(8, max_pos=max_pos)
    q_pe, positions = inputs[1], inputs[0]

    def run():
        _run(inputs)

    run()  # warm up before capture
    graph_cls, graph_ctx = _graph_api()
    graph = graph_cls()
    with graph_ctx(graph):
        run()
    # Re-randomize the inputs, then replay: the kernel must follow the pointers.
    gen = torch.Generator(device=_DEVICE).manual_seed(20261107)
    q_pe.normal_(generator=gen)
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
    graph.replay()

    want_mqa, want_idx_fp8, want_weights = _literal(inputs)
    _assert_mqa(inputs[5], want_mqa)
    _assert_fp8_within_one_step(inputs[11], want_idx_fp8, "index_q_fp8")
    torch.testing.assert_close(inputs[12], want_weights, atol=0.02, rtol=1e-2)


@pytest.mark.fused_q_cutedsl
def test_invalid_arguments():
    inputs = _make_inputs(4)
    positions, q_pe, rope_cache, ql_nope, q_scale, mqa_output, idx_q = inputs[:7]

    with pytest.raises(NotImplementedError):
        flaggems_vllm.fused_q_cutedsl(
            positions.cpu(),
            q_pe.cpu(),
            rope_cache.cpu(),
            ql_nope.cpu(),
            q_scale.cpu(),
            mqa_output.cpu(),
            None,
            None,
            None,
            1.0,
            1.0,
            None,
            None,
            False,
            True,
            True,
        )
    # q_scale must be a single float32 element.  Where the device cannot hold
    # float64 (torch_npu downcasts ``.double()`` back to float32, leaving a
    # perfectly valid q_scale), exercise the same host check with a wrong
    # element count instead of a wrong dtype.
    bad_q_scale = q_scale.double() if _float64_supported() else q_scale.repeat(2)
    with pytest.raises(ValueError):
        # q_scale must be a single float32 element.
        flaggems_vllm.fused_q_cutedsl(
            positions,
            q_pe,
            rope_cache,
            ql_nope,
            bad_q_scale,
            mqa_output,
            idx_q,
            inputs[7],
            inputs[8],
            1.0,
            1.0,
            inputs[11],
            inputs[12],
            True,
            True,
            True,
        )
    with pytest.raises(ValueError):
        # The packed MQA query must be nope_dim + rope_dim wide.
        flaggems_vllm.fused_q_cutedsl(
            positions,
            q_pe,
            rope_cache,
            ql_nope,
            q_scale,
            mqa_output[..., :-2],
            idx_q,
            inputs[7],
            inputs[8],
            1.0,
            1.0,
            inputs[11],
            inputs[12],
            True,
            True,
            True,
        )
    with pytest.raises(ValueError):
        # ql_nope must share (tokens, heads) with q_pe.
        flaggems_vllm.fused_q_cutedsl(
            positions,
            q_pe,
            rope_cache,
            ql_nope[:, :-1],
            q_scale,
            mqa_output,
            idx_q,
            inputs[7],
            inputs[8],
            1.0,
            1.0,
            inputs[11],
            inputs[12],
            True,
            True,
            True,
        )
    with pytest.raises(ValueError):
        # has_indexer=True but the indexer query is missing.
        flaggems_vllm.fused_q_cutedsl(
            positions,
            q_pe,
            rope_cache,
            ql_nope,
            q_scale,
            mqa_output,
            None,
            None,
            None,
            1.0,
            1.0,
            None,
            None,
            True,
            True,
            True,
        )
