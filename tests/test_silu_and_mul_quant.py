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

import importlib

import pytest
import torch
import triton
import triton.language as tl

import flaggems_vllm
from flaggems_vllm.ops.silu_and_mul_quant import (
    _cvt_bulk_kernel,
    _fp8_fmt,
    _quant_int8,
    _quant_int8_sat,
    _setup_fp8,
)


def _fp8_dtype(device):
    """The fp8 dtype the operator picks on this backend."""
    try:
        return _setup_fp8(device)
    except RuntimeError as exc:  # fp8 tensors are unusable on this backend
        pytest.skip(str(exc))


# ``(tokens, hidden_size)``; the input is ``(tokens, 2 * hidden_size)``.
# The six wide rows are the production shapes the kernel is run at -- the same
# rows ``benchmark/test_silu_and_mul_quant.py`` measures and the H100 baseline
# records (``benchmark/base_data/silu_and_mul_quant_h100.json``).  The three
# boundary rows come from vLLM's ``test_silu_mul_nvfp4_quant.py`` (converted
# from ``(M, 2K)``): a single-token row, a non-power-of-two hidden size (tail
# handling) and a narrow hidden with a large tail.  The rest of the upstream
# grid is redundant with these and the wide rows.
SHAPES = [
    (1, 48),
    (130, 80),
    (2, 3696),
    (4096, 2048),
    (32768, 256),
    (1024, 8192),
    (2048, 8192),
    (4096, 8192),
    (4096, 14336),
    # [new][P0][real] Xing4.1-Preview (285B) prefill row from the profiler dump.
    (8192, 4096),
    # [new][P0][real] Xing4.1-Preview decode row (single token per seq).
    (1, 4096),
    # [new][P1][inferred] Xing serving decode aggregate batch (max-num-seqs=128).
    (128, 4096),
]

DTYPES = [torch.float16, torch.bfloat16]


def torch_silu_and_mul_quant(x, scale, out_dtype=torch.float8_e4m3fn):
    """Reference: ``silu(x[..., :d]) * x[..., d:] / scale`` saturated to ``out_dtype``.

    For ``int8`` storage (backends without fp8, i.e. Ascend 910B) the encoding is
    the one this backend selected: ``fmt`` 8 is the vLLM-Ascend contract (round
    onto the fp16 grid, truncate, saturate) and ``fmt`` 7 the exact ``round``
    encoding kept for builds without a saturating cast.  The fp8 path instead
    rounds onto the fp8 grid (4 to 8 stored values per octave), so its relative
    step is coarser: 2**-3 near 1.0 versus 1/128 for int8.
    """
    d = x.shape[-1] // 2
    act = torch.nn.functional.silu(x[..., :d].float())
    gate = x[..., d:].float()
    scaled = act * gate / float(scale.reshape(-1)[0].item())
    if out_dtype == torch.int8:
        if _fp8_fmt(_fp8_dtype(x.device))[0] == 8:
            return scaled.to(torch.float16).trunc().clamp(-128, 127).to(torch.int8)
        return scaled.round().clamp(-128, 127).to(torch.int8)
    limit = torch.finfo(out_dtype).max
    return scaled.clamp(-limit, limit).to(out_dtype)


def _fp8_step(v):
    """One e4m3 step at ``v`` (dequantized units of ``v`` itself).

    Mantissa is 3 bits, so the normal field steps by ``2**(exp-3)``; below the
    smallest normal the subnormal grid is uniform at ``2**-9``.
    """
    a = v.abs()
    e = torch.floor(torch.log2(a.clamp_min(2.0**-9)))
    return torch.where(
        a >= 2.0**-6, torch.pow(2.0, e - 3.0), torch.full_like(a, 2.0**-9)
    )


def _check(q, ref, dtype, scale):
    # int8 storage uses a uniform grid, so a one-step difference at a small
    # value is a 100% relative error and the fp8 criterion below would reject
    # it; compare codes instead, which is what the format guarantees.
    if q.dtype == torch.int8:
        _check_int8(q, ref)
        return
    # Compare in the dequantized domain: the kernel and the reference differ
    # only by float rounding at the quantization boundary, so a small number of
    # elements may round to a neighbouring fp8 value (at |v| ~ 448 the step is
    # 32, so a one-ULP difference can move the rounding by a step or two).
    # Comparing float values also keeps `-0.0` and `+0.0` equal, which the
    # raw fp8 byte comparison would flag as a 128-index difference.
    total = ref.numel()
    scale_val = float(scale.reshape(-1)[0].item())
    dr = ref.float() * scale_val
    dq = q.float() * scale_val
    err = (dq - dr).abs()
    # "Two fp8 steps" is a relative statement only above the smallest normal
    # (2**-6): below it the e4m3 grid is uniform at 2**-9, so a single step is
    # already 25% of a value near the floor and the relative bound alone would
    # flag a legitimate rounding difference.  Flag an element only when both
    # the relative bound and the two-step grid bound are exceeded.
    step = _fp8_step(dr / scale_val) * scale_val
    hard = int(((err > 0.25 * dr.abs().clamp_min(1e-6)) & (err > 2.0 * step)).sum())
    assert hard == 0, f"{dtype}: {hard} element(s) deviate by more than two fp8 steps"
    allowed = max(1 if total < 4096 else 0, int(total * 0.001))
    bad = int((err > 0).sum())
    assert bad <= allowed, f"{dtype}: {bad}/{total} elements differ (allowed {allowed})"


@pytest.mark.silu_and_mul_quant
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("tokens, hidden", SHAPES)
def test_silu_and_mul_quant(tokens, hidden, dtype):
    device = flaggems_vllm.device
    _fp8_dtype(device)
    x = torch.randn(tokens, 2 * hidden, dtype=dtype, device=device)
    # Use a scale close to the values produced by the activation so that the
    # quantization step is exercised instead of saturating every element.
    scale = torch.tensor([hidden**-0.5], dtype=torch.float32, device=device)
    out = flaggems_vllm.silu_and_mul_quant(x, scale)
    assert out.shape == (tokens, hidden)
    ref = torch_silu_and_mul_quant(x, scale, out.dtype)
    _check(out, ref, dtype, scale)


@pytest.mark.silu_and_mul_quant_out
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("tokens, hidden", SHAPES)
def test_silu_and_mul_quant_out(tokens, hidden, dtype):
    device = flaggems_vllm.device
    x = torch.randn(tokens, 2 * hidden, dtype=dtype, device=device)
    scale = torch.tensor([hidden**-0.5], dtype=torch.float32, device=device)
    out = torch.empty(tokens, hidden, dtype=_fp8_dtype(device), device=device)
    returned = flaggems_vllm.silu_and_mul_quant_out(x, scale, out)
    assert returned.data_ptr() == out.data_ptr()
    _check(out, torch_silu_and_mul_quant(x, scale, out.dtype), dtype, scale)


@pytest.mark.silu_and_mul_quant
def test_silu_and_mul_quant_3d_batch():
    device = flaggems_vllm.device
    _fp8_dtype(device)
    x = torch.randn(4, 9, 2 * 512, dtype=torch.float16, device=device)
    scale = torch.tensor([0.05], dtype=torch.float32, device=device)
    out = flaggems_vllm.silu_and_mul_quant(x, scale)
    assert out.shape == (4, 9, 512)
    _check(out, torch_silu_and_mul_quant(x, scale, out.dtype), torch.float16, scale)


@pytest.mark.silu_and_mul_quant
def test_silu_and_mul_quant_rejects_bad_inputs():
    device = flaggems_vllm.device
    scale = torch.tensor([1.0], dtype=torch.float32, device=device)
    with pytest.raises(ValueError):
        flaggems_vllm.silu_and_mul_quant(
            torch.randn(4, 5, device=device, dtype=torch.float16), scale
        )
    with pytest.raises(TypeError):
        flaggems_vllm.silu_and_mul_quant(
            torch.randn(4, 8, device=device, dtype=torch.float32), scale
        )
    with pytest.raises(ValueError):
        flaggems_vllm.silu_and_mul_quant(
            torch.randn(4, 8, device=device, dtype=torch.float16),
            torch.ones(4, dtype=torch.float32, device=device),
        )


@pytest.mark.silu_and_mul_quant
@pytest.mark.skipif(flaggems_vllm.vendor_name != "ascend", reason="Ascend INT8 formats")
def test_ascend_silu_quant_mode_switch():
    module = importlib.import_module("flaggems_vllm.ops.silu_and_mul_quant")
    original = module._FP8_PREF
    device = flaggems_vllm.device
    # The same row plan and INT8 storage serve both formats. SiLU(20) * 3/32
    # rounds to 2 in fmt 7 and truncates to 1 in fmt 8.
    x = torch.full((8, 4096), 20.0, device=device, dtype=torch.float16)
    x[:, 2048:] = 3 / 32
    scale = torch.ones(1, dtype=torch.float32, device=device)
    try:
        for mode in (8, 7, 8):
            module.set_fp8_mode(mode)
            if module._fp8_fmt(module.fp8_dtype())[0] != mode:
                if module.HAS_FUSED_INT8_CAST:
                    pytest.fail(f"The INT8 format {mode} probe failed")
                pytest.skip(f"INT8 format {mode} unavailable")
            q = flaggems_vllm.silu_and_mul_quant(x, scale)
            assert torch.all(q == (2 if mode == 7 else 1))
            with pytest.raises(ValueError, match="out shape"):
                flaggems_vllm.silu_and_mul_quant(x, scale, out=q[:1])
    finally:
        module.set_fp8_mode(original)


def _int8_only(device):
    if _fp8_dtype(device) != torch.int8:
        pytest.skip("int8 storage is only selected where no fp8 dtype works")


def _check_int8(q, ref):
    """int8 comparison: within one step, and that only on rounding boundaries.

    The kernel and the reference compute the scaled value in fp32 with different
    instruction sequences, so a handful of elements can land on opposite sides of
    a boundary of the storage grid.  For the truncating encoding that boundary is
    the fp16 grid, which is ~8000x denser than the integer grid, hence the 0.05%
    budget; a wrong encoding moves tens of percent of the codes, not 0.05%.
    """
    assert q.dtype == torch.int8 and q.shape == ref.shape
    diff = (q.to(torch.int16) - ref.to(torch.int16)).abs()
    hard = int((diff > 1).sum())
    assert hard == 0, f"{hard} element(s) differ by more than one int8 step"
    bad = int((diff > 0).sum())
    allowed = max(1, ref.numel() // 2000)
    assert bad <= allowed, f"{bad}/{ref.numel()} elements differ (allowed {allowed})"


@pytest.mark.silu_and_mul_quant
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("tokens, hidden", [(130, 80), (1024, 8192), (4096, 14336)])
def test_silu_and_mul_quant_int8_storage(tokens, hidden, dtype):
    """int8 storage: the same per-tensor scale, in this backend's int8 encoding.

    Numerically this is *finer* than the fp8 path: int8 keeps 8 bits of
    magnitude in [0.5, 128) while e4m3 keeps 4 (a 2**-3 relative step), so the
    same scale maps the activation onto ~16x more distinct levels; the cost is
    that values outside +-127*scale saturate instead of being represented.
    """
    device = flaggems_vllm.device
    _int8_only(device)
    x = torch.randn(tokens, 2 * hidden, dtype=dtype, device=device)
    scale = torch.tensor([hidden**-0.5], dtype=torch.float32, device=device)
    out = torch.empty(tokens, hidden, dtype=torch.int8, device=device)
    returned = flaggems_vllm.silu_and_mul_quant_out(x, scale, out)
    assert returned.data_ptr() == out.data_ptr()
    _check_int8(out, torch_silu_and_mul_quant(x, scale, torch.int8))


@pytest.mark.silu_and_mul_quant
def test_silu_and_mul_quant_int8_saturates():
    """Both int8 rails are reachable and never overrun."""
    device = flaggems_vllm.device
    _int8_only(device)
    x = torch.randn(64, 2 * 256, dtype=torch.float16, device=device)
    scale = torch.tensor([1e-4], dtype=torch.float32, device=device)
    out = flaggems_vllm.silu_and_mul_quant(x, scale)
    assert out.min().item() == -128 and out.max().item() == 127


@triton.jit
def _quant_int8_probe(y_ptr, o_ptr, N: tl.constexpr):
    offs = tl.arange(0, N)
    # Store through a byte pointer: some back ends (MUSA's ``llc``) fail to
    # select a narrow int8 store, and a byte store is the same instruction.
    tl.store(
        o_ptr + offs, _quant_int8(tl.load(y_ptr + offs)).to(tl.uint8, bitcast=True)
    )


@pytest.mark.silu_and_mul_quant
def test_quant_int8_rounding():
    """The int8 helper matches ``round().clamp(-128, 127)`` exactly, ties included."""
    device = flaggems_vllm.device
    # The int8 encoder is only consumed by backends without fp8 storage (the
    # Ascend 910B W8A8 path); on fp8 backends this probe is dead code, and on
    # MUSA its saturating float->int8 conversion crashes the vendor ``llc`` at
    # instruction selection instead of failing cleanly.  Gate it like the other
    # int8-only tests so the probe is never compiled where int8 cannot be used.
    _int8_only(device)
    values = [
        0.0,
        -0.0,
        0.5,
        -0.5,
        1.5,
        -1.5,
        2.5,
        -2.5,
        3.5,
        -3.5,
        4.5,
        -4.5,
        0.49999997,
        -0.50000006,
        126.5,
        -126.5,
        127.0,
        -127.0,
        127.5,
        -127.5,
        128.0,
        -128.0,
        200.0,
        -200.0,
        239.5,
        -239.5,
        1e30,
        -1e30,
        0.25,
        -0.75,
        7.5,
        -7.5,
        15.5,
        -15.5,
        31.5,
        -31.5,
        63.5,
        -63.5,
        1.0,
        -1.0,
        1e-8,
        -1e-8,
        128.0000001,
        -128.0000001,
        96.5,
        -96.5,
        12.5,
        -12.5,
        6.5,
        -6.5,
        5.5,
        -5.5,
        9.5,
        -9.5,
        11.5,
        -11.5,
        13.5,
        -13.5,
        0.75,
        -1.25,
        2.0,
        -2.0,
        100.5,
        -100.5,
    ]
    y = torch.tensor(values, dtype=torch.float32, device=device)
    buf = torch.empty(len(values), dtype=torch.uint8, device=device)
    try:
        _quant_int8_probe[(1,)](y, buf, len(values))
    except RuntimeError as exc:  # pragma: no cover - back end limitation
        pytest.skip(f"this back end cannot compile the int8 probe: {exc}")
    out = buf.view(torch.int8)
    ref = (
        torch.tensor(values, dtype=torch.float32)
        .round()
        .clamp(-128, 127)
        .to(torch.int8)
    )
    assert torch.equal(out.cpu(), ref), f"got {out.cpu().tolist()}\nref {ref.tolist()}"


@triton.jit
def _quant_int8_sat_probe(y_ptr, o_ptr, N: tl.constexpr):
    offs = tl.arange(0, N)
    tl.store(
        o_ptr + offs, _quant_int8_sat(tl.load(y_ptr + offs)).to(tl.uint8, bitcast=True)
    )


@pytest.mark.silu_and_mul_quant
def test_quant_int8_truncates():
    """fmt 8 is ``to(float16).trunc().clamp(-128, 127)``, byte for byte.

    Ties are the point: 2.5 and 3.5 are exact on the fp16 grid, so a truncating
    cast must not borrow ``round``'s half-to-even step, and a value just below
    an integer can round *up* through fp16 before being cut (2.99999 stores 3,
    not 2).  Both directions differ from the fmt 7 encoder, which is why the
    operator has to know which one the consumer expects.
    """
    device = flaggems_vllm.device
    _int8_only(device)
    values = [
        0.0,
        -0.0,
        0.5,
        -0.5,
        1.5,
        -1.5,
        2.5,
        -2.5,
        3.5,
        -3.5,
        4.5,
        -4.5,
        0.99999,
        -0.99999,
        1.99999,
        -1.99999,
        2.99999,
        -2.99999,
        63.99999,
        -63.99999,
        127.99999,
        -127.99999,
        128.0,
        -128.0,
        126.5,
        -126.5,
        127.5,
        -127.5,
        240.0,
        -240.0,
        0.25,
        -0.75,
        1e-8,
        -1e-8,
        7.5,
        -7.5,
        31.5,
        -31.5,
    ]
    y = torch.tensor(values, dtype=torch.float32, device=device)
    buf = torch.empty(len(values), dtype=torch.uint8, device=device)
    try:
        _quant_int8_sat_probe[(1,)](y, buf, len(values))
    except RuntimeError as exc:  # pragma: no cover - back end limitation
        pytest.skip(f"this back end cannot compile the saturating int8 cast: {exc}")
    ref = torch.tensor(values, dtype=torch.float16).trunc().clamp(-128, 127)
    got = buf.view(torch.int8).cpu()
    assert torch.equal(
        got, ref.to(torch.int8)
    ), f"got {got.tolist()}\nref {ref.tolist()}"
    if _fp8_fmt(torch.int8)[0] != 8:
        return
    # Dense sweep through the same encoder kernel the operator uses.
    core = torch.linspace(-140.0, 140.0, 40000, dtype=torch.float32, device=device)
    ties = torch.arange(-12288, 12288, dtype=torch.float32, device=device) * 0.5
    sweep = torch.cat([core, ties, y])
    pad = (-sweep.numel()) % 1024
    sweep = torch.cat([sweep, sweep[:pad]])
    fmt, _ = _fp8_fmt(torch.int8)
    got = torch.empty(sweep.numel(), dtype=torch.uint8, device=device)
    _cvt_bulk_kernel[(sweep.numel() // 1024,)](sweep, got, fmt, 1024)
    ref = sweep.to(torch.float16).trunc().clamp(-128, 127).to(torch.int8)
    bad = int((got.view(torch.int8) != ref).sum())
    assert bad == 0, f"{bad} of {ref.numel()} codes differ from torch truncation"


# ``(name, dtype)`` for the two e4m3 dialects: fmt 5 builds e4m3fn and fmt 6
# builds e4m3fnuz by hand.  Which one is the *native* storage of a device is
# decided by ``_setup_fp8`` (``float8_e4m3fn`` on the CUDA-like back ends,
# ``float8_e4m3fnuz`` on PPU); the operator only serves that one, like vLLM
# only compiles ``act_and_mul_quant_kernel_fp8_type`` for the dialect of the
# platform it is built for.
_FP8_DIALECTS = (
    ("e4m3fn", torch.float8_e4m3fn),
    ("e4m3fnuz", getattr(torch, "float8_e4m3fnuz", None)),
)


@pytest.mark.silu_and_mul_quant
def test_native_fp8_encoder_matches_torch():
    """The dialect this device stores round trips byte for byte with ``Tensor.to``.

    Same hand written encoder the kernel uses (``_cvt_bulk_kernel``); the sweep
    covers ties, subnormals and both saturation rails.  Devices without fp8
    storage (int8 only, Ascend 910B) skip.
    """
    device = flaggems_vllm.device
    native = _fp8_dtype(device)
    if native not in (torch.float8_e4m3fn, getattr(torch, "float8_e4m3fnuz", None)):
        pytest.skip(f"no fp8 storage on this back end (native {native})")
    fmt, limit = _fp8_fmt(native)
    values = torch.linspace(-460.0, 460.0, 8192, dtype=torch.float32, device=device)
    clamped = values.clamp(-limit, limit)
    got = torch.empty(clamped.numel(), dtype=torch.uint8, device=device)
    _cvt_bulk_kernel[((clamped.numel() + 1023) // 1024,)](clamped, got, fmt, 1024)
    ref = clamped.to(native).view(torch.uint8)
    bad = int((got != ref).sum())
    assert bad == 0, f"{bad} of {ref.numel()} codes differ from torch"


@pytest.mark.silu_and_mul_quant
def test_other_fp8_dialect_is_refused():
    """Requesting a non-native dialect fails instead of taking a slow path.

    vLLM raises ``not implemented for 'Float8_e4m3fnuz'`` when its CUDA kernel
    receives that dtype; here the same request raises ``TypeError`` (or, on a
    back end that cannot even allocate the dtype, fails at allocation, which the
    operator reports as the same ``TypeError``).
    """
    device = flaggems_vllm.device
    native = _fp8_dtype(device)
    other = None
    for _name, dtype in _FP8_DIALECTS:
        if dtype is not None and dtype is not native:
            other = dtype
    if other is None:
        pytest.skip("torch built with a single fp8 dialect")
    try:
        out = torch.empty(64, 64, dtype=other, device=device)
    except Exception:  # noqa: BLE001 - the device cannot store the dialect at all
        pytest.skip(f"this device cannot allocate {other}")
    x = torch.randn(64, 128, dtype=torch.float16, device=device)
    scale = torch.ones(1, dtype=torch.float32, device=device)
    with pytest.raises(TypeError):
        flaggems_vllm.silu_and_mul_quant(x, scale, out=out)
