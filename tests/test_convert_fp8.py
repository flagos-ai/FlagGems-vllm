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

"""Correctness tests for flaggems_vllm.convert_fp8.

References are bit-level CPU/torch expressions:

* quantize: ``float(input) / scale``, clamped to [-448, 448] and cast to
  float8_e4m3fn, then viewed as uint8 with every NaN canonicalized to 0x7f
  (CUDA's satfinite conversion always emits 0x7f);
* dequantize: the E4M3FN byte image decoded by ``float8_e4m3fn`` and
  multiplied by ``scale``, cast to the output float dtype.

Both storage views (``torch.uint8`` and ``torch.float8_e4m3fn``) are tested,
including every one of the 256 FP8 byte patterns on the dequantize side.
"""

import math
import os

import pytest
import torch

import flaggems_vllm
from baseline import convert_fp8 as workloads

from . import accuracy_utils as utils

DEVICE = flaggems_vllm.device
_SYNC = flaggems_vllm.runtime.torch_device_fn.synchronize
FLOAT_DTYPES = [dt for dt in workloads.DTYPES if dt in utils.FLOAT_DTYPES]
FP8_E4M3FN = torch.float8_e4m3fn
STORAGE_DTYPES = [torch.uint8, FP8_E4M3FN]

_NATIVE_OP = None
_NATIVE_RESOLVED = False
_NATIVE_NONFINITE_MATCH = None


def _native_op():
    global _NATIVE_OP, _NATIVE_RESOLVED
    if not _NATIVE_RESOLVED:
        _NATIVE_OP = workloads.usable_native(DEVICE)
        _NATIVE_RESOLVED = True
    return _NATIVE_OP


def _native_nonfinite_matches_reference():
    """Whether vLLM's native op encodes non-finite inputs like the reference.

    Some backends differ here: Hygon's native kernel converts +/-inf to signed
    NaN and keeps the NaN sign, while CUDA/CPU satfinite emits +/-448 and
    canonicalizes NaN to 0x7f. Detect the behavior once and skip non-finite
    values in the native differential test only where it diverges.
    """
    global _NATIVE_NONFINITE_MATCH
    if _NATIVE_NONFINITE_MATCH is None:
        native = _native_op()
        if native is None:
            return True
        src = torch.tensor(
            [float("inf"), float("-inf"), float("nan"), -float("nan")],
            dtype=torch.float32,
            device=DEVICE,
        )
        out = torch.empty(src.shape, dtype=torch.uint8, device=DEVICE)
        native(out, src, 1.0, "fp8")
        _SYNC()
        _NATIVE_NONFINITE_MATCH = torch.equal(
            utils.to_reference(out), utils.to_reference(_quant_reference(src, 1.0))
        )
    return _NATIVE_NONFINITE_MATCH


SMALL_SHAPES = ((), (7,), (33, 5), (1, 256))
MEDIUM_SHAPES = ((17, 129), (128, 256))
LARGE_SHAPES = () if utils.QUICK_MODE else ((4096, 256), (2, 4, 8, 64, 32))
SHAPES = SMALL_SHAPES + MEDIUM_SHAPES + LARGE_SHAPES

SPECIAL_VALUES = (
    0.0,
    -0.0,
    448.0,
    -448.0,
    449.0,
    -449.0,
    500.0,
    -500.0,
    1e4,
    -1e4,
    2**-9,
    -(2**-9),
    2**-10,
    3 * 2**-10,
    float("inf"),
    float("-inf"),
    float("nan"),
    -float("nan"),
)
ALL_BYTES = torch.arange(256, dtype=torch.uint8)


def _scale_tensor(scale, device):
    return torch.tensor(scale, dtype=torch.float32, device=device)


def _generator(seed):
    if flaggems_vllm.vendor_name == "enflame":
        if "all_ops" in os.environ.get("ENFLAME_PT_OP_DEBUG_CONFIG", ""):
            return torch.Generator(device="cpu").manual_seed(seed)
    return torch.Generator(device=DEVICE).manual_seed(seed)


def _reference_device(src):
    return torch.device("cpu") if utils.TO_CPU else src.device


def _quant_reference(src, scale):
    # Compute on CPU: NPU has no torch.float8_e4m3fn cast kernel.
    ref = src.detach().cpu().to(torch.float32)
    # Divide by an explicit float32 tensor: PyTorch CUDA lowers tensor / Python
    # float to reciprocal multiplication, while vLLM's kernel uses IEEE division.
    ratio = ref / _scale_tensor(scale, ref.device)
    ratio = torch.where(torch.isnan(ratio), torch.full_like(ratio, float("nan")), ratio)
    bits = ratio.clamp(-448.0, 448.0).to(FP8_E4M3FN).view(torch.uint8)
    bits = torch.where((bits & 0x7F) == 0x7F, torch.full_like(bits, 0x7F), bits)
    return bits.to(_reference_device(src))


def _dequant_reference(bits, dtype, scale):
    ref_bits = bits.detach().cpu().contiguous()
    values = ref_bits.view(FP8_E4M3FN).float()
    result = (values * _scale_tensor(scale, values.device)).to(dtype)
    return result.to(_reference_device(bits))


def _as_storage(bits, storage_dtype):
    if storage_dtype == torch.uint8:
        return bits
    return bits.view(storage_dtype)


def _zeros(shape, dtype):
    if dtype == FP8_E4M3FN:
        return torch.zeros(shape, dtype=torch.uint8, device=DEVICE).view(dtype)
    return torch.zeros(shape, dtype=dtype, device=DEVICE)


def _random_float(shape, dtype, generator):
    # Spread values across normals, subnormals and the saturation boundary.
    return (
        torch.randn(shape, dtype=torch.float32, device=DEVICE, generator=generator)
        * 120.0
    ).to(dtype)


# ---------------------------------------------------------------------------
# Basic quantize / dequantize coverage
# ---------------------------------------------------------------------------


@pytest.mark.convert_fp8
@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.parametrize("storage_dtype", STORAGE_DTYPES)
def test_quantize_matches_reference(shape, dtype, storage_dtype):
    generator = _generator(0)
    src = _random_float(shape, dtype, generator)
    bits = torch.empty(shape, dtype=torch.uint8, device=DEVICE)
    out = _as_storage(bits, storage_dtype)

    ret = flaggems_vllm.convert_fp8(out, src, 1.5, "fp8")

    assert ret is None
    assert bits.shape == shape
    assert out.dtype == storage_dtype
    utils.gems_assert_equal(bits, _quant_reference(src, 1.5))


@pytest.mark.convert_fp8
@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.parametrize("storage_dtype", STORAGE_DTYPES)
def test_dequantize_matches_reference(shape, dtype, storage_dtype):
    generator = _generator(1)
    bits = torch.randint(
        0,
        256,
        shape,
        dtype=torch.int32,
        device=DEVICE,
        generator=generator,
    ).to(torch.uint8)
    inp = _as_storage(bits, storage_dtype)
    out = torch.full(shape, float("nan"), dtype=dtype, device=DEVICE)

    ret = flaggems_vllm.convert_fp8(out, inp, 1.5, "fp8")

    assert ret is None
    assert out.shape == shape
    utils.gems_assert_equal(out, _dequant_reference(bits, dtype, 1.5), equal_nan=True)


@pytest.mark.convert_fp8
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.parametrize("storage_dtype", STORAGE_DTYPES)
def test_all_256_fp8_bytes_dequantize(dtype, storage_dtype):
    bits = ALL_BYTES.to(DEVICE)
    for scale in (1.0, 0.5, 3.5, -1.0):
        out = torch.empty(256, dtype=dtype, device=DEVICE)
        flaggems_vllm.convert_fp8(out, _as_storage(bits, storage_dtype), scale, "fp8")
        utils.gems_assert_equal(
            out, _dequant_reference(bits, dtype, scale), equal_nan=True
        )


# ---------------------------------------------------------------------------
# Scale, kv_dtype and special values
# ---------------------------------------------------------------------------


@pytest.mark.convert_fp8
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.parametrize("scale", [1.0, 0.5, 2.0, 3.5, 1e-3, 1e3, -1.0])
def test_scale_semantics(dtype, scale):
    if (
        flaggems_vllm.vendor_name == "enflame"
        and not utils.TO_CPU
        and "all_ops" not in os.environ.get("ENFLAME_PT_OP_DEBUG_CONFIG", "")
        and dtype in (torch.float16, torch.bfloat16)
        and math.frexp(abs(scale))[0] != 0.5
    ):
        pytest.skip(
            "enflame device-side ATen fp32 division lowers to reciprocal-multiply "
            "and differs from IEEE rounding for non-power-of-two scales, flipping "
            "E4M3 rounding ties; the FlagGems kernel matches the CPU reference and "
            "--ref cpu reaches it"
        )
    generator = _generator(2)
    src = _random_float((37, 129), dtype, generator)
    bits = torch.empty(src.shape, dtype=torch.uint8, device=DEVICE)

    flaggems_vllm.convert_fp8(bits, src, scale, "fp8")
    utils.gems_assert_equal(bits, _quant_reference(src, scale))

    out = torch.empty(src.shape, dtype=dtype, device=DEVICE)
    flaggems_vllm.convert_fp8(out, bits, scale, "fp8")
    utils.gems_assert_equal(out, _dequant_reference(bits, dtype, scale), equal_nan=True)


@pytest.mark.convert_fp8
def test_default_arguments_and_kv_dtype_alias():
    generator = _generator(3)
    src = _random_float((17, 129), torch.float16, generator)
    bits_default = torch.empty(src.shape, dtype=torch.uint8, device=DEVICE)
    bits_alias = torch.empty_like(bits_default)

    # scale defaults to 1.0 and kv_dtype defaults to "fp8".
    flaggems_vllm.convert_fp8(bits_default, src)
    flaggems_vllm.convert_fp8(bits_alias, src, scale=1.0, kv_dtype="fp8_e4m3")

    utils.gems_assert_equal(bits_default, _quant_reference(src, 1.0))
    utils.gems_assert_equal(bits_alias, utils.to_reference(bits_default))


@pytest.mark.convert_fp8
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.parametrize("storage_dtype", STORAGE_DTYPES)
def test_special_values_and_saturation(dtype, storage_dtype):
    scale = 2.0
    src = torch.tensor(SPECIAL_VALUES, dtype=dtype, device=DEVICE)
    bits = torch.empty(src.shape, dtype=torch.uint8, device=DEVICE)

    flaggems_vllm.convert_fp8(_as_storage(bits, storage_dtype), src, scale, "fp8")

    utils.gems_assert_equal(bits, _quant_reference(src, scale))
    # NaN is canonicalized to 0x7f regardless of sign; finite overflow saturates.
    assert bool((bits[torch.isnan(src)] == 0x7F).all())
    assert int(bits[SPECIAL_VALUES.index(1e4)]) == 0x7E
    assert int(bits[SPECIAL_VALUES.index(-1e4)]) == 0xFE


# ---------------------------------------------------------------------------
# Edge cases and rejected arguments
# ---------------------------------------------------------------------------


@pytest.mark.convert_fp8
@pytest.mark.parametrize("shape", [(0,), (0, 7)])
@pytest.mark.parametrize("direction", workloads.DIRECTIONS)
def test_empty_tensors_are_no_ops(shape, direction):
    if direction == "quant":
        src = torch.empty(shape, dtype=torch.float16, device=DEVICE)
        dst = torch.empty(shape, dtype=torch.uint8, device=DEVICE)
    else:
        src = torch.empty(shape, dtype=torch.uint8, device=DEVICE)
        dst = torch.ones(shape, dtype=torch.float16, device=DEVICE)
    ret = flaggems_vllm.convert_fp8(dst, src, 1.0, "fp8")
    assert ret is None
    assert dst.shape == shape
    assert dst.numel() == 0


BAD_DTYPE_PAIRS = [
    (torch.float16, torch.float16),
    (torch.float32, torch.float16),
    (torch.uint8, torch.uint8),
    (torch.uint8, FP8_E4M3FN),
    (FP8_E4M3FN, torch.uint8),
    (torch.int32, torch.uint8),
    (torch.float16, torch.int8),
]


@pytest.mark.convert_fp8
@pytest.mark.parametrize("in_dtype, out_dtype", BAD_DTYPE_PAIRS)
def test_rejects_unsupported_dtype_pairs(in_dtype, out_dtype):
    src = _zeros(8, in_dtype)
    dst = _zeros(8, out_dtype)
    with pytest.raises(NotImplementedError, match="supports float16/bfloat16/float32"):
        flaggems_vllm.convert_fp8(dst, src)


@pytest.mark.convert_fp8
@pytest.mark.parametrize(
    "kv_dtype", ["auto", "fp8_e5m2", "fp8_e4m3fn", "", "FP8", None, 1]
)
def test_rejects_unsupported_kv_dtype(kv_dtype):
    src = torch.zeros(8, dtype=torch.float16, device=DEVICE)
    dst = torch.zeros(8, dtype=torch.uint8, device=DEVICE)
    with pytest.raises(ValueError, match="Unsupported kv_dtype"):
        flaggems_vllm.convert_fp8(dst, src, 1.0, kv_dtype)


_SRC = object()


@pytest.mark.convert_fp8
@pytest.mark.parametrize(
    "scale, bad_input, message",
    [
        (1.0, None, "torch.Tensors"),
        (1.0, [0.0] * 8, "torch.Tensors"),
        ("1.0", _SRC, "real scalar"),
        (torch.tensor(1.0), _SRC, "real scalar"),
    ],
)
def test_rejects_bad_argument_types(scale, bad_input, message):
    src = torch.zeros(8, dtype=torch.float16, device=DEVICE)
    dst = torch.empty(8, dtype=torch.uint8, device=DEVICE)
    value = src if bad_input is _SRC else bad_input
    with pytest.raises(TypeError, match=message):
        flaggems_vllm.convert_fp8(dst, value, scale, "fp8")


@pytest.mark.convert_fp8
def test_rejects_invalid_tensor_arguments():
    src = torch.zeros(8, dtype=torch.float16, device=DEVICE)
    dst = torch.empty(8, dtype=torch.uint8, device=DEVICE)

    with pytest.raises(NotImplementedError, match="accelerator device"):
        flaggems_vllm.convert_fp8(dst.cpu(), src.cpu())
    with pytest.raises(ValueError, match="same device"):
        flaggems_vllm.convert_fp8(dst.cpu(), src)
    with pytest.raises(ValueError, match="shape mismatch"):
        flaggems_vllm.convert_fp8(
            torch.empty(16, dtype=torch.uint8, device=DEVICE), src
        )

    non_contiguous_src = torch.randn(8, 16, dtype=torch.float16, device=DEVICE).t()
    with pytest.raises(ValueError, match="must be contiguous"):
        flaggems_vllm.convert_fp8(
            torch.empty(16, 8, dtype=torch.uint8, device=DEVICE), non_contiguous_src
        )
    wide = torch.empty(16, 16, dtype=torch.uint8, device=DEVICE)
    non_contiguous_dst = wide[:, ::2]
    with pytest.raises(ValueError, match="must be contiguous"):
        flaggems_vllm.convert_fp8(
            non_contiguous_dst,
            torch.zeros(16, 8, dtype=torch.float16, device=DEVICE),
        )


# ---------------------------------------------------------------------------
# Differential check against vLLM's native CUDA op
# ---------------------------------------------------------------------------


@pytest.mark.convert_fp8
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.parametrize("scale", [1.0, 2.0, -0.5, 3.5])
def test_matches_vllm_native_quantize(dtype, scale):
    native = _native_op()
    if native is None:
        pytest.skip(workloads.NATIVE_UNAVAILABLE_REASON or "vLLM native unavailable")
    generator = _generator(5)
    values = _random_float((5, 129), dtype, generator)
    values.view(-1)[: len(SPECIAL_VALUES)] = torch.tensor(
        SPECIAL_VALUES, dtype=dtype, device=DEVICE
    )
    # When the native kernel does not share the reference's non-finite
    # encoding, still compare the finite values bit-for-bit; non-finite
    # encoding stays covered by test_special_values_and_saturation.
    compare_nonfinite = _native_nonfinite_matches_reference()
    finite = utils.to_reference(torch.isfinite(values))
    for storage_dtype in STORAGE_DTYPES:
        ours_bits = torch.empty(values.shape, dtype=torch.uint8, device=DEVICE)
        theirs_bits = torch.empty(values.shape, dtype=torch.uint8, device=DEVICE)
        flaggems_vllm.convert_fp8(
            _as_storage(ours_bits, storage_dtype), values, scale, "fp8"
        )
        native(_as_storage(theirs_bits, storage_dtype), values, scale, "fp8")
        _SYNC()
        ours_ref = utils.to_reference(ours_bits)
        theirs_ref = utils.to_reference(theirs_bits)
        if not compare_nonfinite:
            ours_ref = ours_ref[finite]
            theirs_ref = theirs_ref[finite]
        utils.gems_assert_equal(ours_ref, theirs_ref)


@pytest.mark.convert_fp8
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.parametrize("scale", [1.0, 2.0, -0.5, 3.5])
def test_matches_vllm_native_dequantize(dtype, scale):
    native = _native_op()
    if native is None:
        pytest.skip(workloads.NATIVE_UNAVAILABLE_REASON or "vLLM native unavailable")
    bits = ALL_BYTES.to(DEVICE)
    for storage_dtype in STORAGE_DTYPES:
        ours = torch.empty(256, dtype=dtype, device=DEVICE)
        theirs = torch.empty(256, dtype=dtype, device=DEVICE)
        flaggems_vllm.convert_fp8(ours, _as_storage(bits, storage_dtype), scale, "fp8")
        native(theirs, _as_storage(bits, storage_dtype), scale, "fp8")
        _SYNC()
        utils.gems_assert_equal(ours, utils.to_reference(theirs), equal_nan=True)
