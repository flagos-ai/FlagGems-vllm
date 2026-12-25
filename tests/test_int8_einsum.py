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

import pytest
import torch

import flaggems_vllm
from benchmark.test_int8_einsum import (
    EINSUM_LOW_PRECISION_DTYPE,
    _einsum_low_precision_available,
    _gems_einsum_bf16_wrapper,
    _make_block_einsum_inputs,
)

from .accuracy_utils import (
    gems_assert_close,
    gems_assert_equal,
    gems_log_logger,
    gems_log_prefix,
    to_reference,
)
from .conftest import QUICK_MODE

pytestmark = pytest.mark.skipif(
    not _einsum_low_precision_available(), reason="requires an INT8 einsum backend"
)

_EINSUM_BATCHES = (1, 4, 8, 16, 32, 64, 128)
if not QUICK_MODE:
    _EINSUM_BATCHES += (4096, 8192, 16384, 32768)
_EINSUM_BLOCK_SHAPES = [
    (b, h, r, 1024) for h, r in [(8, 4096), (16, 7168)] for b in _EINSUM_BATCHES
]


def reference_int8_einsum(
    x: torch.Tensor, xs: torch.Tensor, y: torch.Tensor, ys: torch.Tensor
) -> torch.Tensor:
    kk = torch.arange(x.shape[2]) // 128
    nn = torch.arange(y.shape[1]) // 128
    return torch.einsum(
        "bhr,hdr->bhd",
        x.cpu().float() * xs.cpu()[:, :, kk],
        y.cpu().float() * ys.cpu()[:, nn, :][:, :, kk],
    )


@pytest.mark.fp8_einsum
@pytest.mark.parametrize("shape", _EINSUM_BLOCK_SHAPES)
def test_accuracy_int8_einsum(shape):
    x, xs, y, ys, xf, yf = _make_block_einsum_inputs(
        *shape, (128, 128), flaggems_vllm.device, EINSUM_LOW_PRECISION_DTYPE
    )
    out = flaggems_vllm.int8_einsum("bhr,hdr->bhd", x, xs, y, ys)
    b, h, r, d = shape
    assert out.shape == (b, h, d) and out.is_contiguous()
    assert torch.isfinite(out).all()
    rows = torch.linspace(0, b - 1, min(b, 32), device=x.device).long()
    cols = torch.linspace(0, d - 1, min(d, 32), device=x.device).long()
    kk = torch.arange(r) // 128
    xd = x[rows].cpu().float() * xs[rows].cpu()[:, :, kk]
    yd = y[:, cols].cpu().float() * ys[:, cols // 128, :].cpu()[:, :, kk]
    ref = torch.einsum("bhr,hdr->bhd", xd, yd)
    original = torch.einsum(
        "bhr,hdr->bhd", xf[rows].cpu().float(), yf[:, cols].cpu().float()
    )
    sampled = out[rows][:, :, cols].cpu().float()
    nrms = ((sampled - ref).square().mean() / ref.square().mean()).sqrt().item()
    total = (
        ((sampled - original).square().mean() / original.square().mean()).sqrt().item()
    )
    print(f"shape={shape} dequant_nrms={nrms:.6f} total_nrms={total:.6f}")
    kernel_limit = 0.01 if flaggems_vllm.vendor_name == "metax" else 0.10
    assert nrms < kernel_limit and total < 0.10
    if flaggems_vllm.vendor_name == "ascend":
        assert out.dtype == torch.bfloat16
        gems_assert_close(sampled, ref, torch.float32, atol=0.15, rtol=0.01)
    if flaggems_vllm.vendor_name == "metax":
        return
    # Validate the floating precision route for the same layouts, including
    # the largest interleaved input whose element offsets exceed int32.
    floating = _gems_einsum_bf16_wrapper(xf, None, yf, None, xf, yf)
    floating_sample = floating[rows][:, :, cols].cpu().float()
    floating_nrms = (
        ((floating_sample - original).square().mean() / original.square().mean())
        .sqrt()
        .item()
    )
    assert floating_nrms < 0.01


@pytest.mark.einsum
@pytest.mark.skipif(
    flaggems_vllm.vendor_name not in ("hygon", "thead", "ascend"),
    reason="Hygon, PPU or Ascend precision dispatch",
)
@pytest.mark.parametrize("shape", [(3, 2, 129, 33), (16, 4, 256, 128)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_einsum_precision_route(shape, dtype):
    torch.manual_seed(0)
    b, h, r, d = shape
    x = torch.randn((b, h, r), dtype=dtype, device=flaggems_vllm.device)
    y = torch.randn((h, d, r), dtype=dtype, device=x.device)
    out = flaggems_vllm.int8_einsum(
        "bhr,hdr->bhd", x, None, y, None, output_dtype=dtype
    )
    ref = torch.einsum("bhr,hdr->bhd", x.cpu().float(), y.cpu().float())
    error = ((out.cpu().float() - ref).square().mean() / ref.square().mean()).sqrt()
    assert error.item() < 0.01


@pytest.mark.fp8_einsum
@pytest.mark.parametrize("layout", ["contiguous", "offset", "padded", "broadcast"])
@pytest.mark.parametrize(
    "shape",
    [
        (16, 2, 64, 32),
        (32, 2, 128, 128),
        (3, 2, 129, 33),
        (24, 1, 4096, 129),
        (256, 1, 4096, 128),
        (64, 1, 4096, 128),
        (128, 1, 4096, 128),
        (40, 1, 4096, 1024),
        (96, 1, 4096, 1024),
        (1, 1, 4096, 1024),
        (2, 1, 4096, 1024),
        pytest.param(
            (3, 16, 7168, 1024),
            marks=pytest.mark.skipif(
                flaggems_vllm.vendor_name != "thead", reason="PPU INT8 dispatch"
            ),
        ),
    ],
)
def test_int8_einsum_layouts(shape, layout):
    torch.manual_seed(0)
    b, h, r, d = shape
    if layout == "offset":
        x = torch.randint(
            -128, 128, (b * h * r + 1,), dtype=torch.int8, device=flaggems_vllm.device
        )[1:].view(b, h, r)
    elif layout == "padded":
        x = torch.randint(
            -128, 128, (b, h, r + 1), dtype=torch.int8, device=flaggems_vllm.device
        )[:, :, :r]
    elif layout == "broadcast":
        x = torch.randint(
            -128, 128, (1, h, r), dtype=torch.int8, device=flaggems_vllm.device
        ).expand(b, -1, -1)
    else:
        x = torch.randint(
            -128, 128, (b, h, r), dtype=torch.int8, device=flaggems_vllm.device
        )
    y = torch.randint(-128, 128, (h, d, r), dtype=torch.int8, device=x.device)
    xs = torch.rand((b, h, (r + 127) // 128), device=x.device) * 0.01
    ys = torch.rand((h, (d + 127) // 128, (r + 127) // 128), device=x.device) * 0.01
    out = flaggems_vllm.int8_einsum("bhr,hdr->bhd", x, xs, y, ys)
    ref = reference_int8_einsum(x, xs, y, ys)
    nrms = ((out.cpu().float() - ref).square().mean() / ref.square().mean()).sqrt()
    assert torch.isfinite(out).all() and nrms.item() < 0.10
    if flaggems_vllm.vendor_name == "ascend":
        assert out.shape == (b, h, d) and out.dtype == torch.bfloat16
        gems_assert_close(out.cpu().float(), ref, torch.float32, atol=0.15, rtol=0.01)


@pytest.mark.fp8_einsum
@pytest.mark.skipif(
    flaggems_vllm.vendor_name != "ascend", reason="Ascend INT8 partial blocks"
)
def test_int8_einsum_partial_blocks_ascend():
    x, xs, y, ys, _, _ = _make_block_einsum_inputs(
        3, 2, 129, 131, (128, 128), flaggems_vllm.device, torch.int8
    )
    out = flaggems_vllm.int8_einsum("bhr,hdr->bhd", x, xs, y, ys)
    ref = reference_int8_einsum(x, xs, y, ys)
    assert (
        out.shape == (3, 2, 131) and out.dtype == torch.bfloat16 and out.is_contiguous()
    )
    assert torch.isfinite(out).all()
    gems_assert_close(out.cpu().float(), ref, torch.float32, atol=0.15, rtol=0.01)


@pytest.mark.fp8_einsum
@pytest.mark.skipif(flaggems_vllm.vendor_name != "thead", reason="PPU INT8 dispatch")
@pytest.mark.parametrize(
    "shape",
    [(1, 8, 4096, 1024), (3, 16, 7168, 1024), (16, 16, 7168, 1024)],
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_int8_einsum_small_batch_outputs(shape, dtype, caplog):
    torch.manual_seed(0)
    b, h, r, d = shape
    x = torch.randint(
        -128, 128, (b, h, r), dtype=torch.int8, device=flaggems_vllm.device
    )
    y = torch.randint(-128, 128, (h, d, r), dtype=torch.int8, device=x.device)
    xs = torch.rand((b, h, r // 128), device=x.device) * 0.01
    ys = torch.rand((h, d // 128, r // 128), device=x.device) * 0.01
    entry = flaggems_vllm.int8_einsum
    with caplog.at_level("DEBUG", logger=gems_log_logger(entry)):
        out = entry("bhr,hdr->bhd", x, xs, y, ys, output_dtype=dtype)
    assert f"{gems_log_prefix(entry)} INT8_EINSUM" in caplog.text
    assert out.shape == (b, h, d) and out.dtype == dtype and out.is_contiguous()
    # Independent integer block sums also cover non-power-of-two scales and
    # columns on either side of a weight-scale boundary, without TF32 rounding.
    rows, heads, cols = sorted({0, b - 1}), [0, h - 1], [0, 127, 128, d - 1]
    a = x.cpu()[rows][:, heads].to(torch.int64).reshape(len(rows), 2, r // 128, 128)
    w = y.cpu()[heads][:, cols].to(torch.int64).reshape(2, 4, r // 128, 128)
    partial = (a[:, :, None] * w[None]).sum(-1).float()
    sa = xs.cpu()[rows][:, heads]
    sw = ys.cpu()[heads][:, [col // 128 for col in cols]]
    ref = (partial * sa[:, :, None] * sw[None]).sum(-1)
    sampled = out.cpu()[rows][:, heads][:, :, cols]
    gems_assert_close(sampled, ref.to(dtype), dtype=dtype, atol=1e-4)


@pytest.mark.fp8_einsum
@pytest.mark.skipif(
    flaggems_vllm.vendor_name != "ascend", reason="Ascend scale-cache layout regression"
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_int8_einsum_strided_scales_ascend(dtype):
    torch.manual_seed(894)
    x = torch.randint(
        -128, 128, (96, 1, 4096), device=flaggems_vllm.device, dtype=torch.int8
    )
    y = torch.randint(-128, 128, (1, 1024, 4096), device=x.device, dtype=torch.int8)
    xs = (torch.randn((96, 1, 64), device=x.device) * 0.01).to(dtype)[:, :, ::2]
    ys = (torch.randn((1, 8, 64), device=x.device) * 0.01).to(dtype)[:, :, ::2]
    out = flaggems_vllm.int8_einsum("bhr,hdr->bhd", x, xs, y, ys)
    gems_assert_close(
        out.cpu().float(),
        reference_int8_einsum(x, xs, y, ys),
        torch.float32,
        atol=0.15,
        rtol=0.01,
    )


@pytest.mark.fp8_einsum
@pytest.mark.parametrize(
    "shape", [(0, 2, 128, 32), (3, 0, 128, 32), (3, 2, 0, 32), (3, 2, 128, 0)]
)
@pytest.mark.parametrize(
    "dtype",
    (
        [torch.int8]
        if flaggems_vllm.vendor_name == "metax"
        else [torch.int8, torch.bfloat16, torch.float16, torch.float32]
    ),
)
def test_int8_einsum_empty(shape, dtype):
    b, h, r, d = shape
    x = torch.empty((b, h, r), dtype=dtype, device=flaggems_vllm.device)
    y = torch.empty((h, d, r), dtype=dtype, device=x.device)
    if dtype == torch.int8:
        xs = torch.ones((b, h, (r + 127) // 128), device=x.device)
        ys = torch.ones((h, (d + 127) // 128, (r + 127) // 128), device=x.device)
        output_dtype = torch.bfloat16
    else:
        xs, ys = None, None
        output_dtype = dtype
    out = flaggems_vllm.int8_einsum(
        "bhr,hdr->bhd", x, xs, y, ys, output_dtype=output_dtype
    )
    assert out.shape == (b, h, d) and out.dtype == output_dtype
    assert torch.count_nonzero(out) == 0


@pytest.mark.fp8_einsum
def test_int8_einsum_validation_and_extremes():
    x = torch.full((16, 2, 64), -128, dtype=torch.int8, device=flaggems_vllm.device)
    y = torch.full((2, 32, 64), 127, dtype=torch.int8, device=x.device)
    y[:, ::2, :] = -128
    xs = torch.full((16, 2, 1), 0.5, device=x.device)
    ys = torch.full((2, 1, 1), 0.25, device=x.device)
    out = flaggems_vllm.int8_einsum("bhr,hdr->bhd", x, xs, y, ys)
    ref = (
        torch.einsum("bhr,hdr->bhd", x.cpu().float(), y.cpu().float()) * 0.125
    ).bfloat16()
    gems_assert_close(out.cpu(), ref, ref.dtype, rtol=0, atol=0)
    with pytest.raises(ValueError, match="equation|supports"):
        flaggems_vllm.int8_einsum("bij,bjk->bik", x, xs, y, ys)
    with pytest.raises(ValueError, match="scale"):
        flaggems_vllm.int8_einsum("bhr,hdr->bhd", x, None, y, ys)
    with pytest.raises(TypeError, match="matching"):
        flaggems_vllm.int8_einsum("bhr,hdr->bhd", x, xs, y.float(), ys)


@pytest.mark.fp8_einsum
@pytest.mark.skipif(
    flaggems_vllm.vendor_name != "hygon" or not _einsum_low_precision_available(),
    reason="Hygon single-head projection",
)
# Cover the vector path, each split-K count, and both unsplit tail layouts.
@pytest.mark.parametrize("batch", [1, 3, 97, 193, 257, 385, 513, 4351])
def test_int8_einsum_single_head(batch: int) -> None:
    torch.manual_seed(0)
    device = flaggems_vllm.device
    x = torch.randint(-4, 5, (batch, 1, 4096), dtype=torch.int8, device=device)
    y = torch.randint(-4, 5, (1, 1024, 4096), dtype=torch.int8, device=device)
    xs = torch.full((batch, 1, 32), 0.25, device=device)
    ys = torch.full((1, 8, 32), 0.5, device=device)
    xs[:, :, 1::2] = 0.5
    # Distinct boundary shifts catch a swapped or misaligned packed scale word.
    xs[:, :, 16:] *= 2
    xs[:, :, 16] = 1.0
    xs[:, :, 31] = 0.25
    # Exercise both reductions with exactly representable products.
    if batch > 16:
        xs[-1, :, 0] = 0.75
    else:
        # Neighboring weight tiles take the packed dot and FP32 paths.
        ys[:, 1::2, 0] = 0.75
    expanded_ys = (
        to_reference(ys).repeat_interleave(128, dim=1).repeat_interleave(128, dim=2)
    )
    ref = torch.einsum(
        "bhr,hdr->bhd",
        to_reference(x, upcast=True) * to_reference(xs).repeat_interleave(128, dim=2),
        to_reference(y, upcast=True) * expanded_ys,
    )
    out = flaggems_vllm.int8_einsum("bhr,hdr->bhd", x, xs, y, ys)
    gems_assert_equal(out, ref.bfloat16())


@pytest.mark.fp8_einsum
@pytest.mark.skipif(
    flaggems_vllm.vendor_name != "ascend", reason="Ascend grouped pipeline"
)
@pytest.mark.parametrize(
    "batch",
    [1, 2, 17, 32, 33, 49, 64, 65, 97, 128, 129, 161, 257, 321, 401, 481, 512],
)
@pytest.mark.parametrize("layout", ["contiguous", "aligned_offset", "offset"])
def test_int8_einsum_grouped_ascend(batch, layout):
    torch.manual_seed(19)
    storage = torch.randint(
        -128, 128, (batch * 4096 + 32,), dtype=torch.int8, device=flaggems_vllm.device
    )
    start = {"contiguous": 0, "aligned_offset": 32, "offset": 1}[layout]
    x = storage[start : start + batch * 4096].view(batch, 1, 4096)
    y = torch.randint(-128, 128, (1, 1024, 4096), device=x.device, dtype=torch.int8)
    xs = torch.randn((batch, 1, 32), device=x.device) * 0.01
    ys = torch.randn((1, 8, 32), device=x.device) * 0.01
    out = flaggems_vllm.int8_einsum("bhr,hdr->bhd", x, xs, y, ys)
    assert out.is_contiguous() and torch.isfinite(out).all()
    gems_assert_close(
        out.cpu().float(),
        reference_int8_einsum(x, xs, y, ys),
        torch.float32,
        atol=0.15,
        rtol=0.01,
    )


@pytest.mark.fp8_einsum
@pytest.mark.skipif(
    flaggems_vllm.vendor_name != "ascend", reason="Ascend grouped pipeline"
)
@pytest.mark.parametrize(
    "shape",
    [
        (1, 1, 4096, 1024),
        (40, 1, 4096, 1024),
        (129, 1, 4096, 1024),
        (321, 1, 4096, 1024),
        (512, 1, 4096, 1024),
        (16, 8, 4096, 1024),
        (16, 16, 7168, 1024),
    ],
)
def test_int8_einsum_grouped_cancellation_ascend(shape):
    batch, heads, r, d = shape
    x = torch.zeros((batch, heads, r), dtype=torch.int8, device=flaggems_vllm.device)
    x[:, :, :128] = 127
    x[:, :, 128:256] = -127
    x[:, :, 128] = -126
    y = torch.full((heads, d, r), 127, dtype=torch.int8, device=x.device)
    xs = torch.full((batch, heads, r // 128), 1 / 256, device=x.device)
    ys = torch.ones((heads, d // 128, r // 128), device=x.device)
    out = flaggems_vllm.int8_einsum("bhr,hdr->bhd", x, xs, y, ys)
    expected = torch.full(out.shape, 127 / 256, dtype=torch.float32)
    gems_assert_close(out.cpu().float(), expected, torch.float32, atol=0.15, rtol=0.01)


@pytest.mark.fp8_einsum
@pytest.mark.skipif(
    flaggems_vllm.vendor_name != "ascend", reason="Ascend grouped odd-chunk pipeline"
)
@pytest.mark.parametrize(
    "shape",
    [
        (32, 1, 512, 128),
        (64, 1, 512, 256),
        (64, 2, 1536, 256),
    ],
)
def test_int8_einsum_odd_l1_chunks_ascend(shape):
    torch.manual_seed(37)
    b, h, r, d = shape
    x = torch.randint(
        -128, 128, (b, h, r), dtype=torch.int8, device=flaggems_vllm.device
    )
    y = torch.randint(-128, 128, (h, d, r), dtype=torch.int8, device=x.device)
    xs = torch.randn((b, h, r // 128), device=x.device) * 0.01
    ys = torch.randn((h, d // 128, r // 128), device=x.device) * 0.01
    out = flaggems_vllm.int8_einsum("bhr,hdr->bhd", x, xs, y, ys)
    ref = reference_int8_einsum(x, xs, y, ys)
    assert (
        out.shape == (b, h, d) and out.dtype == torch.bfloat16 and out.is_contiguous()
    )
    assert torch.isfinite(out).all()
    gems_assert_close(out.cpu().float(), ref, torch.float32, atol=0.15, rtol=0.01)


@pytest.mark.fp8_einsum
@pytest.mark.skipif(
    flaggems_vllm.vendor_name != "ascend",
    reason="Ascend INT8 output dtypes and logging",
)
@pytest.mark.parametrize("output_dtype", [torch.float16, torch.float32])
def test_int8_einsum_output_dtypes_ascend(output_dtype, caplog):
    torch.manual_seed(53)
    b, h, r, d = 16, 2, 256, 128
    x = torch.randint(-64, 64, (b, h, r), dtype=torch.int8, device=flaggems_vllm.device)
    y = torch.randint(-64, 64, (h, d, r), dtype=torch.int8, device=x.device)
    xs = torch.rand((b, h, r // 128), device=x.device) * 0.01
    ys = torch.rand((h, d // 128, r // 128), device=x.device) * 0.01
    entry = flaggems_vllm.int8_einsum
    with caplog.at_level("DEBUG", logger=gems_log_logger(entry)):
        out = entry("bhr,hdr->bhd", x, xs, y, ys, output_dtype=output_dtype)
    assert f"{gems_log_prefix(entry)} INT8_EINSUM" in caplog.text
    assert out.shape == (b, h, d) and out.dtype == output_dtype and out.is_contiguous()
    assert torch.isfinite(out).all()
    ref = reference_int8_einsum(x, xs, y, ys)
    gems_assert_close(out.cpu().float(), ref, torch.float32, atol=0.15, rtol=0.01)


@pytest.mark.fp8_einsum
@pytest.mark.skipif(
    flaggems_vllm.vendor_name != "ascend", reason="Ascend non-finite scale propagation"
)
@pytest.mark.parametrize("bad_scale", [float("nan"), float("inf")])
def test_int8_einsum_nonfinite_scale_ascend(bad_scale):
    b, h, r, d = 16, 1, 512, 128
    x = torch.ones((b, h, r), dtype=torch.int8, device=flaggems_vllm.device)
    y = torch.ones((h, d, r), dtype=torch.int8, device=x.device)
    xs = torch.full((b, h, r // 128), 0.01, dtype=torch.float32, device=x.device)
    ys = torch.full((h, d // 128, r // 128), 0.01, dtype=torch.float32, device=x.device)
    xs[0, 0, 0] = bad_scale
    out = flaggems_vllm.int8_einsum("bhr,hdr->bhd", x, xs, y, ys)
    if bad_scale != bad_scale:
        assert torch.isnan(out[0]).all()
    else:
        assert torch.isinf(out[0]).all()
    assert torch.isfinite(out[1:]).all()
