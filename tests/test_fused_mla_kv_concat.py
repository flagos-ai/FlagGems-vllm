# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Functional tests for the fused MLA KV-concat op.

Reference: rotate the q/k pe parts in fp32 and round once (the kernel stores in
place, so the rounding happens exactly once per element), then append
``[kv_c | k_pe]`` into the paged cache entry named by ``slot_mapping``.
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
    pytest.mark.fused_mla_kv_concat,
    pytest.mark.skipif(
        not _ACCEL_AVAILABLE, reason=f"accelerator required (device={_DEVICE})"
    ),
]

ROPE_DIM = 64
KV_LORA_RANK = 512
BLOCK_SIZE = 16


def _rope(part, cos, sin, is_neox):
    """Rotate a (tokens, heads, rope_dim) fp32 tensor."""
    half = cos.shape[-1]
    rotary_dim = 2 * half
    if is_neox:
        lo, hi = part[..., :half], part[..., half:rotary_dim]
        return torch.cat((lo * cos - hi * sin, hi * cos + lo * sin), -1)
    even, odd = part[..., :rotary_dim:2], part[..., 1:rotary_dim:2]
    rotated = torch.stack((even * cos - odd * sin, even * sin + odd * cos), -1)
    return rotated.flatten(-2)


def literal_fused_mla_kv_concat(
    positions,
    q_pe,
    k_pe,
    kv_c,
    cos_sin_cache,
    is_neox,
    slot_mapping,
    kv_cache,
    kv_cache_dtype,
    kv_cache_scale,
):
    tokens = q_pe.shape[0]
    kv_lora_rank = kv_c.shape[-1]
    half = cos_sin_cache.shape[-1] // 2
    phase = cos_sin_cache[positions.long()].float()
    cos = phase[:, None, :half]
    sin = phase[:, None, half:]
    k_pe_2d = k_pe.reshape(tokens, -1)

    want_q_pe = _rope(q_pe.float(), cos, sin, is_neox).to(q_pe.dtype)
    want_k_pe = _rope(k_pe_2d.float()[:, None, :], cos, sin, is_neox).to(k_pe.dtype)[
        :, 0, :
    ]

    if kv_cache_dtype != "auto":
        scale = kv_cache_scale.float()

        def as_storage(values):
            # Ascend 910B4 has no device-side FP8 cast: torch_npu lowers
            # ``.to(torch.float8_e4m3fn)`` into ``aclnnInplaceCopy``, which
            # fails with ``error code is 561103`` before the kernel runs.  The
            # host cast uses the same round-to-nearest-even rule, so encode the
            # bytes there and ship only the *bytes*; uint8 -> to(device) needs
            # no FP8 kernel.
            fp8 = (values.float() / scale).detach().cpu().to(torch.float8_e4m3fn)
            return fp8.view(torch.uint8).to(values.device)

    want_cache = kv_cache.clone()
    for t in range(tokens):
        slot = int(slot_mapping[t])
        if slot < 0:
            continue
        block, offset = divmod(slot, kv_cache.shape[1])
        if kv_cache_dtype == "auto":
            want_cache[block, offset, :kv_lora_rank] = kv_c[t]
            want_cache[block, offset, kv_lora_rank:] = want_k_pe[t]
        else:
            want_cache[block, offset, :kv_lora_rank] = as_storage(kv_c[t])
            want_cache[block, offset, kv_lora_rank:] = as_storage(want_k_pe[t])
    return want_q_pe, want_k_pe, want_cache


def _make_inputs(
    tokens,
    heads=8,
    dtype=torch.bfloat16,
    is_neox=True,
    kv_cache_dtype="auto",
    num_blocks=8,
    max_pos=256,
    seed=20261106,
    padded=0,
    rope_dim=ROPE_DIM,
    block_size=BLOCK_SIZE,
):
    device = _DEVICE
    if flaggems_vllm.vendor_name == "enflame":
        # GCU aborts on the int64 randperm path and its CPU fallback rejects a
        # gcu generator, so sample the random inputs on CPU and move them over.
        generator = torch.Generator(device="cpu").manual_seed(seed)
        rand_device = "cpu"
    else:
        generator = torch.Generator(device=device).manual_seed(seed)
        rand_device = device
    positions = torch.randint(
        max_pos, (tokens,), generator=generator, device=rand_device, dtype=torch.int64
    )
    q_pe = torch.randn(
        (tokens, heads, rope_dim), generator=generator, device=rand_device
    ).to(dtype)
    k_pe = torch.randn(
        (tokens, 1, rope_dim), generator=generator, device=rand_device
    ).to(dtype)
    kv_c = torch.randn(
        (tokens, KV_LORA_RANK), generator=generator, device=rand_device
    ).to(dtype)
    angle = torch.randn(
        (max_pos, rope_dim // 2), generator=generator, device=rand_device
    )
    cos_sin_cache = torch.cat((angle.cos(), angle.sin()), -1).to(dtype)
    capacity = num_blocks * block_size
    slots = torch.randperm(capacity, generator=generator, device=rand_device)[
        :tokens
    ].to(torch.int64)
    if flaggems_vllm.vendor_name == "enflame":
        positions = positions.to(device)
        q_pe = q_pe.to(device)
        k_pe = k_pe.to(device)
        kv_c = kv_c.to(device)
        cos_sin_cache = cos_sin_cache.to(device)
        slots = slots.to(device)
    for i in range(padded):
        slots[i] = -1
    if kv_cache_dtype == "auto":
        kv_cache = torch.zeros(
            (num_blocks, block_size, KV_LORA_RANK + rope_dim),
            device=device,
            dtype=dtype,
        )
        scale = torch.ones(1, device=device)
    else:
        kv_cache = torch.zeros(
            (num_blocks, block_size, KV_LORA_RANK + rope_dim),
            device=device,
            dtype=torch.uint8,
        )
        scale = (torch.rand(1, generator=generator, device=rand_device) + 1.0).float()
        if flaggems_vllm.vendor_name == "enflame":
            scale = scale.to(device)
    return (
        positions,
        q_pe,
        k_pe,
        kv_c,
        cos_sin_cache,
        is_neox,
        slots,
        kv_cache,
        kv_cache_dtype,
        scale,
    )


def _run(inputs):
    return flaggems_vllm.fused_mla_kv_concat(*inputs)


TOLERANCE = {torch.bfloat16: (0.02, 1e-2), torch.float16: (2e-3, 1e-2)}


@pytest.mark.fused_mla_kv_concat
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("is_neox", [True, False])
# Explicit (tokens, padded) pairs instead of a tokens x padded cartesian
# product: padding N rows needs N rows to exist, so (tokens=1, padded=2) was
# never a real input and only produced a skip.  The explicit list keeps
# single-token coverage, keeps the all-padded boundary (1, 1) that the
# cartesian product could not express, and cannot generate an impossible case.
@pytest.mark.parametrize(
    "tokens,padded",
    [(1, 0), (1, 1), (7, 0), (7, 2), (32, 0), (32, 2)],
)
def test_matches_literal_reference(tokens, is_neox, padded, dtype):
    inputs = _make_inputs(tokens, dtype=dtype, is_neox=is_neox, padded=padded)
    want_q, want_k, want_cache = literal_fused_mla_kv_concat(*inputs)
    atol, rtol = TOLERANCE[dtype]

    _run(inputs)
    torch.testing.assert_close(inputs[1], want_q, atol=atol, rtol=rtol)
    torch.testing.assert_close(inputs[2][:, 0, :], want_k, atol=atol, rtol=rtol)
    torch.testing.assert_close(inputs[7], want_cache, atol=atol, rtol=rtol)


@pytest.mark.fused_mla_kv_concat
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("is_neox", [False, True])
@pytest.mark.parametrize("tokens", [11, 42])
@pytest.mark.parametrize("rope_dim", [64, 128])
@pytest.mark.parametrize("kv_cache_dtype", ["auto", "fp8"])
@pytest.mark.parametrize("block_size", [16, 64, 256])
def test_matches_official_geometry(
    tokens, rope_dim, block_size, kv_cache_dtype, is_neox, dtype
):
    """vLLM 0.34 ``test_rotary_embedding_mla_cache_fused`` parameter grid.

    Same sweeps as upstream: dtype x is_neox_style x seq_len x
    qk_rope_head_dim x kv_cache_dtype x block_size, with upstream's
    num_q_heads=128, num_blocks=64, kv_lora_rank=512.  Upstream also sweeps
    ``torch.float``; this op's documented contract is bf16/fp16 (``_check``
    raises NotImplementedError for fp32), so that one dtype is not applicable
    here.  Upstream has no ``slot_mapping < 0`` case; that extra coverage
    stays in the hand-written tests above.
    """
    inputs = _make_inputs(
        tokens,
        heads=128,
        dtype=dtype,
        is_neox=is_neox,
        kv_cache_dtype=kv_cache_dtype,
        num_blocks=64,
        rope_dim=rope_dim,
        block_size=block_size,
    )
    want_q, want_k, want_cache = literal_fused_mla_kv_concat(*inputs)
    atol, rtol = TOLERANCE[dtype]

    _run(inputs)
    torch.testing.assert_close(inputs[1], want_q, atol=atol, rtol=rtol)
    torch.testing.assert_close(inputs[2][:, 0, :], want_k, atol=atol, rtol=rtol)
    if kv_cache_dtype == "auto":
        torch.testing.assert_close(inputs[7], want_cache, atol=atol, rtol=rtol)
    else:
        # FP8 storage is deterministic: both sides round the same fp32 value
        # once, so the bytes must match exactly (same rule as
        # test_fp8_kv_cache_rounds_bitwise).
        assert torch.equal(inputs[7], want_cache)


@pytest.mark.fused_mla_kv_concat
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_kernel_structures_agree(monkeypatch, dtype):
    """The ``fused`` and ``split3`` launch structures must agree bit for bit.

    The module picks ``fused`` on Hygon/MetaX and ``split3`` everywhere else, so
    any single platform exercises only one of the two.  On 2026-12-01 the fused
    branch was wired to the portable factory instead of ``_make_launcher_fused``
    and every Hygon/MetaX run raised ``TypeError`` while NVIDIA stayed green.
    Running both structures on the same inputs makes that class of bug visible
    from any platform.
    """

    def run_with(style):
        inputs = _make_inputs(7, dtype=dtype, seed=20261201)
        monkeypatch.setenv("FGV_MLA_KERNEL_STYLE", style)
        _run(inputs)
        return inputs[1].clone(), inputs[2].clone(), inputs[7].clone()

    portable = run_with("split3")
    try:
        fused = run_with("fused")
    except Exception as exc:  # noqa: BLE001 - classified below
        # A backend that cannot lower this structure is a capability gap, not a
        # wiring bug: Ascend rejects it in the Triton->Linalg pipeline.  Wiring
        # mistakes raise TypeError/NameError/AttributeError and still fail.
        text = f"{type(exc).__name__}: {exc}"
        markers = (
            "CompilationError",
            "MLIRCompilationError",
            "PassManager::run failed",
            "not supported in this architecture",
            "OutOfResources",
        )
        if any(m in text for m in markers):
            pytest.skip(
                f"the fused structure does not compile on {_DEVICE}: {text[:160]}"
            )
        raise
    names = ("q_pe", "k_pe", "kv_cache")
    for got, want, name in zip(fused, portable, names):
        torch.testing.assert_close(
            got, want, atol=0, rtol=0, msg=f"{name} differs between launch structures"
        )


@pytest.mark.fused_mla_kv_concat
def test_fp8_kv_cache_rounds_bitwise():
    inputs = _make_inputs(17, kv_cache_dtype="fp8e4m3")
    want_q, want_k, want_cache = literal_fused_mla_kv_concat(*inputs)

    _run(inputs)
    assert torch.equal(inputs[7], want_cache)
    # REVIEW M2 error budget (bf16 inputs, fp32 reference then cast):
    # bf16 has an 8-bit significand, so one rounding is eps = 2**-8 = 3.9e-3;
    # RoPE rotates two coordinates (|out| <= sqrt(2)*|x|) and the cache write
    # adds a second bf16 rounding, giving ~2*eps*(1+sqrt(2)) ~= 1.9e-2 worst-case
    # *relative* error.  Measured max rel error is 2.75e-3 (7x inside), so
    # rtol=1e-2 / atol=2e-2 is ~3-4x above the measured spread and still below
    # the worst-case bound.
    torch.testing.assert_close(inputs[1], want_q, atol=0.02, rtol=1e-2)


@pytest.mark.fused_mla_kv_concat
def test_accepts_flat_k_pe_and_writes_every_slot():
    inputs = _make_inputs(5)
    flat = list(inputs)
    flat[2] = inputs[2].squeeze(1)
    want_q, want_k, want_cache = literal_fused_mla_kv_concat(*flat)

    _run(tuple(flat))
    torch.testing.assert_close(flat[1], want_q, atol=0.02, rtol=1e-2)
    torch.testing.assert_close(flat[7], want_cache, atol=0.02, rtol=1e-2)


@pytest.mark.fused_mla_kv_concat
def test_zero_tokens():
    inputs = _make_inputs(0)
    _run(inputs)
    assert torch.count_nonzero(inputs[7]) == 0


@pytest.mark.fused_mla_kv_concat
def test_padded_rows_rotate_q_pe_divergence():
    """REVIEW C3: padded rows are a *documented* divergence, not a green test.

    ``slot_mapping < 0`` marks padding.  vLLM's native
    ``concat_and_cache_mla_rope_fused`` skips both the cache write and the RoPE
    for such rows; this op skips only the cache write and rotates every token's
    q_pe.  The baseline collector marks those bindings ``unsupported`` for that
    reason (see ``nvidia/reports/20261107/..._aligned.json``).  Pin the current
    contract down here so nobody "fixes" the divergence accidentally and nobody
    can hide it behind a self-consistent literal either.
    """
    inputs = _make_inputs(9, padded=3, is_neox=True)
    q_pe = inputs[1]
    before = q_pe.clone()
    _run(inputs)

    slots = inputs[6].tolist()
    padded = [i for i, slot in enumerate(slots) if slot < 0]
    assert padded, "padded=3 must produce slot_mapping < 0 rows"
    assert not torch.equal(
        q_pe[padded], before[padded]
    ), "padded q_pe rows are rotated by design (native skips them)"
    for slot in [s for s in slots if s >= 0]:
        block, offset = divmod(int(slot), inputs[7].shape[1])
        assert torch.count_nonzero(inputs[7][block, offset]) > 0


@pytest.mark.fused_mla_kv_concat
@pytest.mark.skipif(
    not _graph_available(),
    reason=f"graph capture unavailable on {_DEVICE} runtime",
)
def test_cuda_graph_capture():
    max_pos = 128
    inputs = _make_inputs(8, max_pos=max_pos)
    q_pe = inputs[1]

    def run():
        _run(inputs)

    run()  # warm up before capture
    graph_cls, graph_ctx = _graph_api()
    graph = graph_cls()
    with graph_ctx(graph):
        run()
    # Re-roll the rms-normalised inputs and the rope positions in place; the
    # slot mapping stays untouched (bumping it can collide two tokens on one
    # cache entry, or step past the paged cache).
    gen = torch.Generator(device=_DEVICE).manual_seed(20261107)
    q_pe.normal_(generator=gen)
    k_pe = inputs[2]
    k_pe.normal_(generator=gen)
    positions = inputs[0]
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
    # The op writes q_pe / k_pe / kv_cache in place, so snapshot what the
    # replay is about to consume and build the reference from that.
    before = [x.clone() if isinstance(x, torch.Tensor) else x for x in inputs]
    graph.replay()

    want_q_pe, want_k_pe, want_cache = literal_fused_mla_kv_concat(*before)
    torch.testing.assert_close(inputs[1], want_q_pe, atol=0.02, rtol=1e-2)
    torch.testing.assert_close(
        inputs[2], want_k_pe.reshape(inputs[2].shape), atol=0.02, rtol=1e-2
    )
    torch.testing.assert_close(inputs[7], want_cache, atol=0.02, rtol=1e-2)


@pytest.mark.fused_mla_kv_concat
def test_invalid_arguments():
    inputs = _make_inputs(4)
    positions, q_pe, k_pe, kv_c, cache, is_neox, slots, kv_cache, mode, scale = inputs

    with pytest.raises(NotImplementedError):
        flaggems_vllm.fused_mla_kv_concat(
            positions.cpu(),
            q_pe.cpu(),
            k_pe.cpu(),
            kv_c.cpu(),
            cache.cpu(),
            is_neox,
            slots.cpu(),
            kv_cache.cpu(),
            mode,
            scale.cpu(),
        )
    with pytest.raises(ValueError):
        # Wrong cache width.
        flaggems_vllm.fused_mla_kv_concat(
            positions,
            q_pe,
            k_pe,
            kv_c,
            cache,
            is_neox,
            slots,
            kv_cache[..., :-1],
            mode,
            scale,
        )
    with pytest.raises(ValueError):
        # One slot per token is mandatory.
        flaggems_vllm.fused_mla_kv_concat(
            positions,
            q_pe,
            k_pe,
            kv_c,
            cache,
            is_neox,
            slots[:-1],
            kv_cache,
            mode,
            scale,
        )
    with pytest.raises(ValueError):
        # FP8 cache must be uint8 storage.
        flaggems_vllm.fused_mla_kv_concat(
            positions,
            q_pe,
            k_pe,
            kv_c,
            cache,
            is_neox,
            slots,
            kv_cache,
            "fp8e4m3",
            scale,
        )
