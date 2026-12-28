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

import math

import pytest
import torch

import flaggems_vllm
from flaggems_vllm import fp8_einsum

from . import accuracy_utils as utils
from . import conftest as cfg

DEFAULT_BLOCK_SHAPE = [128, 128]


def is_cuda_available():
    if flaggems_vllm.vendor_name == "mthreads":
        return torch.musa.is_available()
    if flaggems_vllm.vendor_name != "nvidia" or not torch.cuda.is_available():
        return False
    major, minor = torch.cuda.get_device_capability()
    sm_version_num = major * 10 + minor
    return sm_version_num >= 90 and sm_version_num < 100


CUDA_AVAILABLE = is_cuda_available()
pytestmark = [
    pytest.mark.fp8_einsum,
    pytest.mark.skipif(
        not CUDA_AVAILABLE and flaggems_vllm.vendor_name != "enflame",
        reason="requires NVIDIA Hopper or MUSA GPU",
    ),
]


# (h, r, d) groups -- r and d must be divisible by the 128 block grid.
_HRD_GROUPS = {
    "flash": (8, 4096, 1024),
    "pro": (16, 7168, 1024),
}
_BATCH_SIZES = (1, 4, 8, 16, 32, 64, 128)
if not cfg.QUICK_MODE:
    _BATCH_SIZES += (4096, 8192, 16384, 32768)

# (b, h, r, d)
FP8_EINSUM_CONFIGS = [
    (b, h, r, d) for (h, r, d) in _HRD_GROUPS.values() for b in _BATCH_SIZES
]


def _ceil_to_ue8m0(x: torch.Tensor) -> torch.Tensor:
    """Round FP32 scales up to the nearest power-of-two (UE8M0 grid)."""
    bits = x.abs().float().view(torch.int32)
    exp = ((bits >> 23) & 0xFF) + (bits & 0x7FFFFF).bool().int()
    return (exp.clamp(1, 254) << 23).view(torch.float32)


def per_token_cast_to_fp8(x: torch.Tensor, use_ue8m0: bool = True, gran_k: int = 128):
    assert x.dim() == 2
    m, n = x.shape
    padded_n = math.ceil(n / gran_k) * gran_k
    x_padded = torch.zeros((m, padded_n), dtype=x.dtype, device=x.device)
    x_padded[:, :n] = x
    x_view = x_padded.view(m, padded_n // gran_k, gran_k)
    x_amax = x_view.abs().float().amax(dim=2).view(m, padded_n // gran_k).clamp(1e-4)
    sf = x_amax / 448.0
    sf = _ceil_to_ue8m0(sf) if use_ue8m0 else sf
    x_fp8 = (
        (x_view * (1.0 / sf.unsqueeze(2)))
        .to(torch.float8_e4m3fn)
        .view(m, padded_n)[:, :n]
        .contiguous()
    )
    return x_fp8, sf


def per_block_cast_to_fp8(x: torch.Tensor, use_ue8m0: bool = True, gran_k: int = 128):
    assert x.dim() == 2
    m, n = x.shape
    padded_m = math.ceil(m / gran_k) * gran_k
    padded_n = math.ceil(n / gran_k) * gran_k
    x_padded = torch.zeros((padded_m, padded_n), dtype=x.dtype, device=x.device)
    x_padded[:m, :n] = x
    x_view = x_padded.view(-1, gran_k, x_padded.size(1) // gran_k, gran_k)
    x_amax = x_view.abs().float().amax(dim=(1, 3), keepdim=True).clamp(1e-4)
    sf = x_amax / 448.0
    sf = _ceil_to_ue8m0(sf) if use_ue8m0 else sf
    x_scaled = (x_view * (1.0 / sf)).to(torch.float8_e4m3fn)
    return (
        x_scaled.view_as(x_padded)[:m, :n].contiguous(),
        sf.view(x_view.size(0), x_view.size(2)),
    )


def _make_fp8_einsum_inputs(b, h, r, d, block_shape, device, seed=0):
    """Build block-wise FP8 ``bhr,hdr->bhd`` inputs (per-token x, per-block y)."""
    block_n, block_k = block_shape
    torch.manual_seed(seed)
    x = torch.randn((b, h, r), device=device, dtype=torch.bfloat16)
    y = torch.randn((h, d, r), device=device, dtype=torch.bfloat16)

    x_fp8 = per_token_cast_to_fp8(x.view(-1, r), use_ue8m0=True, gran_k=block_k)
    x_data = x_fp8[0].view(b, h, r)
    x_scale = x_fp8[1].view(b, h, math.ceil(r / block_k))
    if flaggems_vllm.vendor_name == "mthreads":
        # MATE consumes packed [head, batch, K-block] scales after permuting.
        x_scale = x_scale.permute(1, 0, 2).contiguous().permute(1, 0, 2)

    y_data = torch.empty_like(y, dtype=torch.float8_e4m3fn)
    y_scale = torch.empty(
        (h, math.ceil(d / block_n), math.ceil(r / block_k)),
        device=device,
        dtype=torch.float32,
    )
    for i in range(h):
        y_data[i], y_scale[i] = per_block_cast_to_fp8(y[i], use_ue8m0=True)

    return x_data, x_scale, y_data, y_scale


def torch_fp8_block_einsum_reference(x_data, x_scale, y_data, y_scale, block_shape):
    """Pure-PyTorch reference: dequantize the block-wise FP8 inputs, then einsum.

    Mirrors the kernel math (FP8 data scaled by the block grid, FP32 accumulation):
        out[b,h,d] = sum_r x[b,h,r] * y[h,d,r]
    """
    block_n, block_k = block_shape
    b, h, r = x_data.shape
    d = y_data.shape[1]

    x_f = x_data.to(torch.float32)
    y_f = y_data.to(torch.float32)

    k_tiles = x_scale.shape[-1]
    n_tiles = y_scale.shape[1]

    x_deq = torch.empty_like(x_f)
    for kt in range(k_tiles):
        ks, ke = kt * block_k, min((kt + 1) * block_k, r)
        x_deq[:, :, ks:ke] = x_f[:, :, ks:ke] * x_scale[:, :, kt : kt + 1]

    y_deq = torch.empty_like(y_f)
    for nt in range(n_tiles):
        ns, ne = nt * block_n, min((nt + 1) * block_n, d)
        for kt in range(k_tiles):
            ks, ke = kt * block_k, min((kt + 1) * block_k, r)
            y_deq[:, ns:ne, ks:ke] = y_f[:, ns:ne, ks:ke] * y_scale[:, nt, kt].view(
                h, 1, 1
            )

    return torch.einsum("bhr,hdr->bhd", x_deq, y_deq)


@pytest.mark.fp8_einsum
@pytest.mark.parametrize("config", FP8_EINSUM_CONFIGS)
@pytest.mark.parametrize("block_shape", [[128, 128]])
def test_accuracy_fp8_einsum(config, block_shape):
    """Validate FlagGems fp8_einsum against a dequantized PyTorch reference."""
    b, h, r, d = config
    device = flaggems_vllm.device

    x_data, x_scale, y_data, y_scale = _make_fp8_einsum_inputs(
        b, h, r, d, block_shape, device
    )

    result = fp8_einsum(
        "bhr,hdr->bhd",
        x_data,
        x_scale,
        y_data,
        y_scale,
        block_size=block_shape,
    )

    # MUSA's full-tensor reference can misaddress rows beyond INT32_MAX.
    # Split only the independent batch dimension of the reference. The kernel
    # above must still exercise the full address range in one launch.
    if flaggems_vllm.vendor_name == "mthreads" and x_data.numel() > 2**31 - 1:
        ref = torch.cat(
            [
                torch_fp8_block_einsum_reference(x, xs, y_data, y_scale, block_shape)
                for x, xs in zip(x_data.split(2048), x_scale.split(2048))
            ],
            dim=0,
        )
    else:
        ref = torch_fp8_block_einsum_reference(
            x_data, x_scale, y_data, y_scale, block_shape
        )

    torch.cuda.synchronize()

    assert result.shape == (b, h, d)
    # FP8 block-wise quantization + bf16 output accumulate rounding error.
    rtol = 2e-1
    atol = max(5e-2, ref.abs().max().item() * 5e-2)
    torch.testing.assert_close(result, ref.to(result.dtype), rtol=rtol, atol=atol)


@pytest.mark.fp8_einsum
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("layout", ["contiguous", "vllm", "strided", "unaligned"])
def test_fp8_einsum_out_and_layout(dtype, layout):
    b, h, r, d = 3, 2, 256, 128
    x, xs, y, ys = _make_fp8_einsum_inputs(b, h, r, d, [128, 128], "cuda")
    if layout == "vllm":
        x = x.permute(1, 0, 2).contiguous().permute(1, 0, 2)
        scales = torch.empty_strided(xs.shape, (1, 8, 4), device="cuda")
        scales.copy_(xs)
        xs = scales
    elif layout == "strided":
        y = y.transpose(1, 2).contiguous().transpose(1, 2)
        # Keep K contiguous but make the head and scale grids non-contiguous.
        y_buf = torch.empty((h, d * 2, r), device="cuda", dtype=y.dtype)
        y_buf[:, ::2, :] = y
        y = y_buf[:, ::2, :]
        ys_buf = torch.empty((*ys.shape[:-1], ys.shape[-1] * 2), device="cuda")
        ys_buf[..., ::2] = ys
        ys = ys_buf[..., ::2]
    elif layout == "unaligned":
        x_buf = torch.empty((b, h, r + 1), device="cuda", dtype=x.dtype)
        x_buf[..., 1:] = x
        x = x_buf[..., 1:]
    out_buf = torch.full((b, h, d + 16), float("nan"), dtype=dtype, device="cuda")
    out = out_buf[..., :d]
    result = fp8_einsum("bhr,hdr->bhd", x, xs, y, ys, output_dtype=dtype, out=out)
    assert result is out
    ref = torch_fp8_block_einsum_reference(x, xs, y, ys, [128, 128])
    torch.testing.assert_close(result, ref.to(dtype), rtol=2e-2, atol=0.25)
    assert torch.isnan(out_buf[..., d:]).all()


@pytest.mark.fp8_einsum
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_fp8_einsum_splitk_repeated(dtype):
    inputs = _make_fp8_einsum_inputs(3, 1, 4096, 128, [128, 128], "cuda")
    out = torch.full((3, 1, 128), 123.0, device="cuda", dtype=dtype)
    ref = torch_fp8_block_einsum_reference(*inputs, [128, 128])
    for _ in range(3):
        fp8_einsum("bhr,hdr->bhd", *inputs, output_dtype=dtype, out=out)
        torch.testing.assert_close(out, ref.to(dtype), rtol=2e-1, atol=2.0)


def _s5000_einsum():
    import importlib

    einsum = importlib.import_module(
        "flaggems_vllm.runtime.backend._mthreads.ops.fp8_einsum"
    )
    device = torch.musa.current_device()
    name = (
        torch.musa.get_device_name(device).upper().replace("-", " ").replace("_", " ")
    )
    if einsum._device_capability(device) != (3, 1) or (
        einsum._num_sms(device) != 60 and "S5000" not in name.split()
    ):
        pytest.skip("requires S5000 with TLE")
    return einsum


@pytest.mark.fp8_einsum
@pytest.mark.skipif(flaggems_vllm.vendor_name != "mthreads", reason="MUSA dispatch")
def test_fp8_einsum_s5000_sm_count(monkeypatch):
    einsum = _s5000_einsum()
    # Exercise a different grid on the same physical card without changing
    # cached metadata for the other tests.
    monkeypatch.setattr(einsum, "_is_s5000", einsum._is_s5000.__wrapped__)
    monkeypatch.setattr(einsum, "_einsum_launch", einsum._einsum_launch.__wrapped__)
    monkeypatch.setattr(einsum, "_num_sms", lambda _: 64)
    monkeypatch.setattr(torch.musa, "get_device_name", lambda _: "MTT S5000")
    grids = []
    launch = einsum._launch_einsum

    def track(record, kernel, grid, *args, **kwargs):
        assert record is not None
        grids.append(grid)
        return launch(record, kernel, grid, *args, **kwargs)

    monkeypatch.setattr(einsum, "_launch_einsum", track)
    inputs = _make_fp8_einsum_inputs(16, 16, 7168, 1024, [128, 128], "musa")
    result = fp8_einsum("bhr,hdr->bhd", *inputs)
    assert grids == [(60,)]
    ref_inputs = tuple(utils.to_reference(t) for t in inputs)
    ref = torch_fp8_block_einsum_reference(*ref_inputs, DEFAULT_BLOCK_SHAPE)
    utils.gems_assert_close(result, ref, result.dtype, rtol=2e-2, atol=1.0)


@pytest.mark.fp8_einsum
@pytest.mark.skipif(flaggems_vllm.vendor_name != "mthreads", reason="MUSA dispatch")
@pytest.mark.parametrize("tokens", [1, 144, 1028, 1537])
def test_fp8_einsum_s5000_single_head(tokens):
    """Check decode, a partial M tile and prefill against the FP32 oracle."""
    _s5000_einsum()
    inputs = _make_fp8_einsum_inputs(tokens, 1, 7168, 1024, DEFAULT_BLOCK_SHAPE, "musa")
    result = fp8_einsum("bhr,hdr->bhd", *inputs)
    ref_inputs = tuple(utils.to_reference(t) for t in inputs)
    ref = torch_fp8_block_einsum_reference(*ref_inputs, DEFAULT_BLOCK_SHAPE)
    utils.gems_assert_close(result, ref, result.dtype, rtol=2e-2, atol=0.25)


@pytest.mark.fp8_einsum
@pytest.mark.skipif(flaggems_vllm.vendor_name != "mthreads", reason="MUSA dispatch")
@pytest.mark.parametrize(
    "tokens,heads,k",
    [(b, h, k) for b in (1, 16, 128, 4096) for h, k, _ in _HRD_GROUPS.values()],
)
def test_fp8_einsum_s5000_dispatch(monkeypatch, tokens, heads, k):
    """Inspect the actual launch and verify that a second call uses fresh buffers."""
    from triton.backends.mthreads.compiler import MUSAOptions

    from flaggems_vllm.runtime.backend._mthreads.ops._dsv41_o_proj_prefill import (
        _prefill_kernel,
    )

    einsum = _s5000_einsum()
    sms = min(einsum._num_sms(torch.musa.current_device()), 60)
    launches = []
    tails = []
    launch = einsum._launch_einsum

    def track(record, kernel, grid, args, options, slot="einsum"):
        if record is not None and slot != "scales":
            (tails if slot == "tail" else launches).append((kernel, grid, options))
        launch(record, kernel, grid, args, options, slot)

    monkeypatch.setattr(einsum, "_launch_einsum", track)
    x, xs, y, ys = _make_fp8_einsum_inputs(tokens, heads, k, 1024, [128, 128], "musa")
    first = fp8_einsum("bhr,hdr->bhd", x, xs, y, ys)
    # Switch both scale and output addresses, including zero and signed scales.
    other = torch.empty_strided(xs.shape, xs.stride(), device=xs.device, dtype=xs.dtype)
    other.copy_(-xs)
    other[::2] = 0
    second = fp8_einsum("bhr,hdr->bhd", x, other, y, ys)
    assert len(launches) == 2
    kernel, grid, options = launches[0]
    assert len(tails) == (2 if (tokens, heads) == (4096, 16) else 0)
    has_abi = "sqmma_descriptor_abi" in MUSAOptions.__dataclass_fields__
    for entry, _, opts in launches + tails:
        if has_abi and entry is not einsum._o_proj_bmm_kernel:
            assert opts["sqmma_descriptor_abi"] == "native_mp31_sg16"
        else:
            assert "sqmma_descriptor_abi" not in opts
    if tokens == 4096:
        assert kernel is einsum._ws_einsum_prefill_256 and grid == (sms,)
        assert (options["BLOCK_M"], options["BLOCK_N"]) == (256, 256)
        assert options["STAGES"] == 3
        for tail, tail_grid, opts in tails:
            assert tail is einsum._ws_einsum_decode and tail_grid == (32,)
            assert opts["FIRST_TILE"] == 16 * (4096 // 64) * 8 - 32
    elif tokens == 128:
        assert kernel is _prefill_kernel and grid == (heads * 7,)
        assert (options["WIDTH"], options["SLICES"]) == (32, 5)
    elif (tokens, heads) == (1, 16):
        assert kernel is einsum._o_proj_bmm_kernel
        assert (options["BLOCK_M"], options["BLOCK_N"]) == (16, 64)
        assert options["num_stages"] == 1
    else:
        assert kernel is einsum._ws_einsum_decode
        assert grid == ((64,) if heads == 8 else (sms,))
        assert options["BLOCK_M"] == 16
        assert options["BLOCK_N"] == (128 if heads == 8 else 64)
        assert options["STAGES"] == (4 if heads == 8 else 8)
    expected = -first
    expected[::2] = 0
    torch.testing.assert_close(second, expected, rtol=0, atol=0)
    if tokens > 1:
        # Token-major scales use the regular strided path.
        plain = fp8_einsum("bhr,hdr->bhd", x, other.contiguous(), y, ys)
        assert len(launches) == 2
        torch.testing.assert_close(plain, expected, rtol=2e-2, atol=1.0)
    # The descriptor specialization cannot write this padded output directly.
    padded = torch.empty((tokens, heads, 1040), device="musa", dtype=first.dtype)
    assert (
        einsum._einsum_record(
            x.transpose(0, 1),
            xs.transpose(0, 1),
            y,
            ys,
            padded[..., :1024].transpose(0, 1),
        )
        is None
    )


@pytest.mark.fp8_einsum
@pytest.mark.skipif(flaggems_vllm.vendor_name != "mthreads", reason="MUSA prefill")
@pytest.mark.parametrize("b,h,r", [(1537, 1, 4096), (1537, 8, 4096), (4096, 16, 7168)])
def test_fp8_einsum_zero_scale_blocks(b, h, r):
    _check_zero_scale_blocks(b, h, r)


@pytest.mark.fp8_einsum
@pytest.mark.skipif(flaggems_vllm.vendor_name != "mthreads", reason="MUSA block BMM")
@pytest.mark.parametrize("heads", [1, 8])
def test_fp8_einsum_fallback_zero_scale_blocks(monkeypatch, heads):
    import importlib

    einsum = importlib.import_module(
        "flaggems_vllm.runtime.backend._mthreads.ops.fp8_einsum"
    )
    # Exercise the fallback even on the 60-SM S5000 with a dedicated prefill.
    monkeypatch.setattr(einsum, "_einsum_record", lambda *args: None)
    _check_zero_scale_blocks(1537, heads, 4096)


@pytest.mark.fp8_einsum
@pytest.mark.skipif(flaggems_vllm.vendor_name != "mthreads", reason="MUSA block BMM")
def test_fp8_einsum_legacy_fallback(monkeypatch):
    import importlib

    einsum = importlib.import_module(
        "flaggems_vllm.runtime.backend._mthreads.ops.fp8_einsum"
    )
    monkeypatch.setattr(einsum, "_einsum_record", lambda *args: None)
    monkeypatch.setattr(einsum, "_HAS_SQMMA_ABI", False)
    monkeypatch.setattr(einsum.bmm, "_has_tile_config", lambda *args: True)

    def reject_autotune(*args, **kwargs):
        pytest.fail("Legacy MUSA must not tune the block BMM for the partial tile")

    monkeypatch.setattr(einsum.bmm, "w8a8_block_fp8_bmm", reject_autotune)
    _check_zero_scale_blocks(1537, 1, 4096)


def _check_zero_scale_blocks(b, h, r):
    # A zero scale must discard a block even if its stored FP8 values are
    # nonzero. Exercise both the partial last tile and the separate tail.
    x = torch.ones((b, h, r), device="musa", dtype=torch.bfloat16).to(
        torch.float8_e4m3fn
    )
    y = torch.ones((h, 1024, r), device="musa", dtype=torch.bfloat16).to(
        torch.float8_e4m3fn
    )
    xs = torch.ones((h, b, r // 128), device="musa", dtype=torch.float32).transpose(
        0, 1
    )
    ys = torch.ones((h, 8, r // 128), device="musa", dtype=torch.float32)
    xs[::2, :, 1] = 0
    ys[:, ::2, 3] = 0
    result = fp8_einsum("bhr,hdr->bhd", x, xs, y, ys)
    expected = torch.full_like(result, r)
    expected[::2] -= 128
    expected.view(b, h, 8, 128)[:, :, ::2] -= 128
    torch.testing.assert_close(result, expected, rtol=0, atol=0)


@pytest.mark.fp8_einsum
@pytest.mark.skipif(
    flaggems_vllm.vendor_name != "mthreads", reason="MUSA tile dispatch"
)
@pytest.mark.parametrize("tokens", [2, 16, 17, 64, 65, 128, 129, 512, 513, 4096])
def test_fp8_einsum_musa_no_tle_tile(monkeypatch, tokens):
    """A pruned multi-row workload must never fall back to row-wise GEMV."""
    import importlib

    bmm = importlib.import_module(
        "flaggems_vllm.runtime.backend._mthreads.ops.w8a8_block_fp8_bmm"
    )
    monkeypatch.setattr(bmm, "_has_tile_config", lambda *args: False)
    monkeypatch.setattr(bmm, "gemv_fp8", None)
    inputs = _make_fp8_einsum_inputs(tokens, 2, 256, 256, [128, 128], "cuda")
    buf = torch.full(
        (tokens, 2, 272), float("nan"), dtype=torch.bfloat16, device="cuda"
    )
    out = buf[..., :256]
    result = fp8_einsum("bhr,hdr->bhd", *inputs, out=out)
    assert result is out
    ref = torch_fp8_block_einsum_reference(*inputs, [128, 128])
    torch.testing.assert_close(result, ref.to(out.dtype), rtol=2e-2, atol=0.25)
    assert torch.isnan(buf[..., 256:]).all()


@pytest.mark.fp8_einsum
@pytest.mark.skipif(
    flaggems_vllm.vendor_name != "nvidia", reason="tests NVIDIA TLE dispatch"
)
def test_fp8_einsum_without_tle(monkeypatch):
    import importlib

    bmm = importlib.import_module(
        "flaggems_vllm.runtime.backend._nvidia.hopper.ops.w8a8_block_fp8_bmm"
    )
    monkeypatch.setattr(bmm, "HAS_TLE_W8A8_BLOCK_FP8_BMM", False)
    inputs = _make_fp8_einsum_inputs(3, 2, 256, 128, [128, 128], "cuda")
    result = fp8_einsum("bhr,hdr->bhd", *inputs)
    ref = torch_fp8_block_einsum_reference(*inputs, [128, 128])
    torch.testing.assert_close(result, ref.to(result.dtype), rtol=2e-2, atol=0.25)


@pytest.mark.fp8_einsum
@pytest.mark.parametrize(
    "shape", [(0, 2, 128, 128), (2, 0, 128, 128), (2, 2, 128, 0), (2, 2, 0, 128)]
)
def test_fp8_einsum_empty(shape):
    b, h, r, d = shape
    x = torch.empty((b, h, r), device="cuda", dtype=torch.float8_e4m3fn)
    xs = torch.empty((b, h, r // 128), device="cuda")
    y = torch.empty((h, d, r), device="cuda", dtype=torch.float8_e4m3fn)
    ys = torch.empty((h, d // 128, r // 128), device="cuda")
    out = torch.full((b, h, d), float("nan"), device="cuda", dtype=torch.bfloat16)
    result = fp8_einsum("bhr,hdr->bhd", x, xs, y, ys, out=out)
    assert result is out
    torch.testing.assert_close(result, torch.zeros_like(result))


@pytest.mark.fp8_einsum
@pytest.mark.parametrize(
    "case",
    [
        "equation",
        "block_size",
        "dtype",
        "scales",
        "scale_shape",
        "shape",
        "stride",
        "out_shape",
        "out_dtype",
        "out_overlap",
        "out_alias",
        "grad",
    ],
)
def test_fp8_einsum_invalid_inputs(case):
    x, xs, y, ys = _make_fp8_einsum_inputs(2, 2, 256, 128, [128, 128], "cuda")
    equation, kwargs = "bhr,hdr->bhd", {}
    error = ValueError
    if case == "equation":
        equation, error = "abc,cde->abe", NotImplementedError
    elif case == "block_size":
        kwargs, error = {"block_size": [64, 128]}, NotImplementedError
    elif case == "dtype":
        x, error = x.to(torch.bfloat16), NotImplementedError
    elif case == "scales":
        xs, error = xs.to(torch.int32), NotImplementedError
    elif case == "scale_shape":
        xs = xs[..., :1]
    elif case == "shape":
        y = y[:1]
    elif case == "stride":
        x, error = x.transpose(0, 2).contiguous().transpose(0, 2), NotImplementedError
    elif case == "out_shape":
        kwargs["out"] = torch.empty((2, 2, 64), device="cuda", dtype=torch.bfloat16)
    elif case == "out_dtype":
        kwargs["out"] = torch.empty((2, 2, 128), device="cuda", dtype=torch.float32)
    elif case == "out_overlap":
        kwargs["out"] = torch.empty(
            (1, 2, 128), device="cuda", dtype=torch.bfloat16
        ).expand(2, -1, -1)
    elif case == "out_alias":
        kwargs["out"] = x.view(torch.bfloat16)
    elif case == "grad":
        xs, error = xs.requires_grad_(), NotImplementedError
    with pytest.raises(error):
        fp8_einsum(equation, x, xs, y, ys, **kwargs)


def vllm_fp8_einsum_reference():
    if flaggems_vllm.vendor_name == "enflame":
        pytest.skip("vLLM DeepGEMM fp8_einsum reference is unavailable on enflame GCU")
    if flaggems_vllm.vendor_name == "mthreads":
        from mate.deep_gemm import fp8_einsum as reference

        return reference
    # Keep the JIT extension and its CUDA template headers from the same build.
    try:
        from vllm.third_party.deep_gemm import fp8_einsum as reference
    except ModuleNotFoundError as exc:
        if exc.name not in ("vllm", "vllm.third_party", "vllm.third_party.deep_gemm"):
            raise
        deep_gemm = pytest.importorskip("vllm.utils.deep_gemm")
        if not deep_gemm.is_deep_gemm_supported():
            pytest.skip("vLLM DeepGEMM is unavailable")
        reference = deep_gemm.fp8_einsum
    return reference


@pytest.mark.fp8_einsum
def test_fp8_einsum_vllm_reference():
    reference = vllm_fp8_einsum_reference()
    inputs = _make_fp8_einsum_inputs(3, 8, 4096, 1024, [128, 128], "cuda")
    x, xs, y, ys = inputs
    expected = torch.empty((3, 8, 1024), device="cuda", dtype=torch.bfloat16)
    reference("bhr,hdr->bhd", (x, xs), (y, ys), expected, recipe=(1, 128, 128))
    result = fp8_einsum("bhr,hdr->bhd", *inputs)
    torch.testing.assert_close(result, expected, rtol=2e-2, atol=1.0)


@pytest.mark.fp8_einsum
@pytest.mark.skipif(
    flaggems_vllm.vendor_name != "nvidia", reason="tests NVIDIA tuning configurations"
)
def test_fp8_einsum_exports_and_configs():
    from flaggems_vllm import runtime

    assert flaggems_vllm.fp8_einsum is fp8_einsum
    for name in (
        "w8a8_block_fp8_bmm",
        "w8a8_block_fp8_bmm_general",
        "w8a8_block_fp8_bmm_splitk",
    ):
        assert runtime.get_tuned_config(name)
        assert runtime.get_expand_config(name) != -1
        assert runtime.ops_get_configs(name)


@pytest.mark.fp8_einsum
@pytest.mark.parametrize("config", [(3, 2, 256, 128), (3, 1, 4096, 128)])
def test_fp8_einsum_cudagraph_replay(config):
    b, h, r, d = config
    inputs = _make_fp8_einsum_inputs(b, h, r, d, [128, 128], "cuda")
    out = torch.empty((b, h, d), device="cuda", dtype=torch.bfloat16)
    fp8_einsum("bhr,hdr->bhd", *inputs, out=out)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fp8_einsum("bhr,hdr->bhd", *inputs, out=out)

    for seed in (1, 2):
        updated = _make_fp8_einsum_inputs(b, h, r, d, [128, 128], "cuda", seed=seed)
        for dst, src in zip(inputs, updated):
            dst.copy_(src)
        ref = torch_fp8_block_einsum_reference(*inputs, [128, 128])
        for _ in range(2):
            graph.replay()
            torch.testing.assert_close(out, ref.to(out.dtype), rtol=2e-1, atol=2.0)
