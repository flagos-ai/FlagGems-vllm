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

import importlib.util
import math
from pathlib import Path

import pytest
import torch

import flaggems_vllm

from . import base, conftest
from .test_blas_perf_parallel import ParallelBenchmarkMixin

# Hygon, MetaX, PPU, and Ascend use signed INT8 inputs with block-wise scales.
IS_SUPPORTED_VENDOR = flaggems_vllm.vendor_name in ("hygon", "metax", "thead", "ascend")
pytestmark = pytest.mark.skipif(
    not IS_SUPPORTED_VENDOR, reason="requires an INT8 einsum backend"
)
EINSUM_LOW_PRECISION_DTYPE = torch.int8
DEFAULT_BLOCK_SHAPE = (128, 128)


def _einsum_low_precision_available():
    return IS_SUPPORTED_VENDOR and flaggems_vllm.runtime.torch_device_fn.is_available()


def _cast_einsum_low_precision(x):
    return x.round().clamp(-128, 127).to(torch.int8)


def _ceil_to_ue8m0(x: torch.Tensor) -> torch.Tensor:
    """Round FP32 scales up to the nearest power-of-two (UE8M0 grid)."""
    bits = x.abs().float().view(torch.int32)
    exp = ((bits >> 23) & 0xFF) + (bits & 0x7FFFFF).bool().int()
    return (exp.clamp(1, 254) << 23).view(torch.float32)


def per_token_cast_to_int8(x: torch.Tensor, use_ue8m0: bool = True, gran_k: int = 128):
    assert x.dim() == 2
    m, n = x.shape
    padded_n = math.ceil(n / gran_k) * gran_k
    if padded_n == n:
        x_padded = x
    else:
        x_padded = torch.zeros((m, padded_n), dtype=x.dtype, device=x.device)
        x_padded[:, :n] = x
    # Chunk the row dimension so the FP32 quantization intermediate stays small
    # even for the largest benchmark batches (a full x-sized FP32 buffer would
    # double the peak memory of the 32768x7168 shape and exhaust the device).
    x_int8 = torch.empty(
        (m, padded_n), dtype=EINSUM_LOW_PRECISION_DTYPE, device=x.device
    )
    sf = torch.empty((m, padded_n // gran_k), dtype=torch.float32, device=x.device)
    chunk_rows = max(1, (1 << 26) // padded_n)
    for i in range(0, m, chunk_rows):
        j = min(i + chunk_rows, m)
        x_view = x_padded[i:j].view(j - i, padded_n // gran_k, gran_k)
        x_amax = x_view.abs().float().amax(dim=2).clamp(1e-4)
        sf_chunk = x_amax / 127.0
        sf_chunk = _ceil_to_ue8m0(sf_chunk) if use_ue8m0 else sf_chunk
        sf[i:j] = sf_chunk
        x_int8[i:j] = _cast_einsum_low_precision(
            x_view * (1.0 / sf_chunk.unsqueeze(2))
        ).view(j - i, padded_n)
    return x_int8[:, :n].contiguous(), sf


def per_block_cast_to_int8(x: torch.Tensor, use_ue8m0: bool = True, gran_k: int = 128):
    assert x.dim() == 2
    m, n = x.shape
    padded_m = math.ceil(m / gran_k) * gran_k
    padded_n = math.ceil(n / gran_k) * gran_k
    x_padded = torch.zeros((padded_m, padded_n), dtype=x.dtype, device=x.device)
    x_padded[:m, :n] = x
    x_view = x_padded.view(-1, gran_k, x_padded.size(1) // gran_k, gran_k)
    x_amax = x_view.abs().float().amax(dim=(1, 3), keepdim=True).clamp(1e-4)
    sf = x_amax / 127.0
    sf = _ceil_to_ue8m0(sf) if use_ue8m0 else sf
    x_scaled = _cast_einsum_low_precision(x_view * (1.0 / sf))
    return (
        x_scaled.view_as(x_padded)[:m, :n].contiguous(),
        sf.view(x_view.size(0), x_view.size(2)),
    )


def _make_block_einsum_inputs(b, h, r, d, block_shape, device, dtype, seed=0):
    """Build upstream per-token x and per-block y inputs for bhr,hdr->bhd.

    Return x, xs, y, ys and the two original BF16 tensors used by baselines.
    Quantized inputs are signed INT8.
    """
    block_n, block_k = block_shape
    torch.manual_seed(seed)
    x = torch.randn((b, h, r), device=device, dtype=torch.bfloat16)
    y = torch.randn((h, d, r), device=device, dtype=torch.bfloat16)

    if dtype == torch.bfloat16:
        return x, None, y, None, x, y
    x_int8 = per_token_cast_to_int8(x.reshape(b * h, r), use_ue8m0=True, gran_k=block_k)
    x_data = x_int8[0].view(b, h, r)
    x_scale = x_int8[1].view(b, h, math.ceil(r / block_k))

    y_data = torch.empty_like(y, dtype=EINSUM_LOW_PRECISION_DTYPE)
    y_scale = torch.empty(
        (h, math.ceil(d / block_n), math.ceil(r / block_k)),
        device=device,
        dtype=torch.float32,
    )
    for i in range(h):
        y_data[i], y_scale[i] = per_block_cast_to_int8(y[i], use_ue8m0=True)

    return x_data, x_scale, y_data, y_scale, x, y


class INT8EinsumBenchmark(base.Benchmark):
    """Compare block-wise INT8 einsum with vendor-specific BF16 baselines.

    Ascend compares against the fully pre-dequantized BF16 reference on the
    torch_npu primitive used by vLLM-Ascend.
    """

    DEFAULT_METRICS = base.consts.DEFAULT_METRICS[:] + ["tflops"]

    def __init__(self, op_name, torch_op, dtypes):
        super().__init__(op_name=op_name, torch_op=torch_op, dtypes=dtypes)
        self.block_shape = DEFAULT_BLOCK_SHAPE
        self._ascend_accuracy_verdicts = []

    def set_shapes(self, shape_file_path=None):
        default_shape_file = Path(__file__).with_name(self.DEFAULT_SHAPE_FILES)
        shape_file = (
            default_shape_file
            if shape_file_path in (None, self.DEFAULT_SHAPE_FILES)
            else Path(shape_file_path)
        )
        if shape_file.resolve() != default_shape_file.resolve():
            return super().set_shapes(str(shape_file))
        if flaggems_vllm.vendor_name == "metax":
            # Keep the measured contraction without changing the shared shape grid.
            batches = (
                1,
                2,
                4,
                *range(8, 257, 8),
                *range(272, 513, 16),
                1028,
                2048,
                3076,
                3805,
                4100,
                12991,
                13005,
                13021,
                16384,
            )
            self.shapes = [(batch, 1, 4096, 1024) for batch in batches]
            self.shape_desc = "(b, h, r, d)"
            return
        # Preserve the shared Hygon, PPU, and Ascend workload.
        batches = (1, 4, 8, 16, 32, 64, 128, 4096, 8192, 16384, 32768)
        hrd_groups = {
            "flash": (8, 4096, 1024),
            "pro": (16, 7168, 1024),
        }
        self.shapes = [
            (b, h, r, d) for (h, r, d) in hrd_groups.values() for b in batches
        ]

    def get_input_iter(self, cur_dtype):
        device = flaggems_vllm.device
        for b, h, r, d in self.shapes:
            x, xs, y, ys, x_bf16, y_bf16 = _make_block_einsum_inputs(
                b, h, r, d, self.block_shape, device, cur_dtype
            )
            if (
                cur_dtype == EINSUM_LOW_PRECISION_DTYPE
                and flaggems_vllm.vendor_name == "ascend"
                and self.torch_op is _vllm_einsum_bf16_predequantized_wrapper
            ):
                # The largest unquantized activation alone occupies 7 GiB.
                del x_bf16, y_bf16
                x_bf16 = _dequantize_einsum_activation(x, xs)
                y_bf16 = _dequantize_einsum_weight(y, ys, self.block_shape)
                y_bf16 = y_bf16.transpose(1, 2).contiguous()
                self._ascend_accuracy_verdicts.append(
                    _verify_ascend_einsum_outputs(x, xs, y, ys, x_bf16, y_bf16)
                )
            yield x, xs, y, ys, x_bf16, y_bf16

    def get_tflops(self, op, *args, **kwargs):
        x_data, _, y_data, _, _, _ = args
        b, h, r = x_data.shape
        d = y_data.shape[1]
        return 2.0 * b * h * r * d


class ParallelINT8EinsumBenchmark(ParallelBenchmarkMixin, INT8EinsumBenchmark):
    """Use the existing benchmark worker scheduling for exported shapes."""

    # MetaX fp8_einsum has no single-process benchmark; record its results.
    RECORD_PARALLEL_RESULTS = True


def metax_vllm_einsum_bf16(
    x: torch.Tensor,
    xs: torch.Tensor | None,
    y: torch.Tensor,
    ys: torch.Tensor | None,
    x_bf16: torch.Tensor,
    y_bf16: torch.Tensor,
) -> torch.Tensor:
    # vllm_metax.utils.deep_gemm.bf16_einsum invokes this native entry point.
    import deep_gemm

    output = torch.empty(
        (x_bf16.shape[0], x_bf16.shape[1], y_bf16.shape[1]),
        dtype=torch.bfloat16,
        device=x_bf16.device,
    )
    deep_gemm.einsum("bhr,hdr->bhd", x_bf16, y_bf16, output)
    return output


def _gems_einsum_precision_wrapper(x, xs, y, ys, x_bf16, y_bf16):
    if xs is None:
        return _gems_einsum_bf16_wrapper(x, xs, y, ys, x_bf16, y_bf16)
    return flaggems_vllm.int8_einsum(
        "bhr,hdr->bhd", x, xs, y, ys, block_size=DEFAULT_BLOCK_SHAPE
    )


def _torch_einsum_bf16_wrapper(x, xs, y, ys, x_bf16, y_bf16):
    return torch.einsum("bhr,hdr->bhd", x_bf16, y_bf16)


def _gems_einsum_bf16_wrapper(x, xs, y, ys, x_bf16, y_bf16):
    return flaggems_vllm.int8_einsum("bhr,hdr->bhd", x_bf16, None, y_bf16, None)


def _dequantize_einsum_weight(y, ys, block_shape):
    """Prepare static BF16 weights from the actual INT8 values and scales."""
    block_n, block_k = block_shape
    h, d, r = y.shape
    weight = torch.empty(y.shape, dtype=torch.bfloat16, device=y.device)
    padded_d = ys.shape[1] * block_n
    padded_r = ys.shape[2] * block_k
    for head in range(h):
        matrix = y[head]
        if (d, r) != (padded_d, padded_r):
            matrix = torch.nn.functional.pad(matrix, (0, padded_r - r, 0, padded_d - d))
        blocks = matrix.view(ys.shape[1], block_n, ys.shape[2], block_k)
        effective = blocks.float() * ys[head, :, None, :, None]
        weight[head].copy_(effective.reshape(padded_d, padded_r)[:d, :r])
    return weight


def _dequantize_einsum_activation(x, xs, block_k=128):
    """Prepare BF16 activations without a full-size FP32 intermediate."""
    b, h, r = x.shape
    activation = torch.empty(x.shape, dtype=torch.bfloat16, device=x.device)
    batch_chunk = max(1, (1 << 26) // (h * r))
    for start in range(0, b, batch_chunk):
        end = min(start + batch_chunk, b)
        if r % block_k:
            scales = xs[start:end].repeat_interleave(block_k, dim=-1)
            torch.mul(x[start:end], scales[..., :r], out=activation[start:end])
            continue
        shape = (end - start, h, r // block_k, block_k)
        blocks = x[start:end].view(shape)
        torch.mul(
            blocks,
            xs[start:end, :, :, None],
            out=activation[start:end].view(shape),
        )
    return activation


def _vllm_einsum_bf16_predequantized_wrapper(x, xs, y, ys, x_bf16, y_bf16):
    """Time only the model contraction on prepared BF16 effective inputs."""
    import torch_npu

    # vllm_ascend/attention/dsa_v1.py uses this output-projection primitive;
    # its loader prepares static weights as contiguous [H,R,D].
    return torch_npu.npu_transpose_batchmatmul(
        x_bf16,
        y_bf16,
        bias=None,
        scale=None,
        perm_x1=(1, 0, 2),
        perm_x2=(0, 1, 2),
        perm_y=(1, 0, 2),
        batch_split_factor=1,
    )


def _verify_ascend_einsum_outputs(x, xs, y, ys, x_bf16, y_bf16):
    """Independently check candidate and BF16 baseline against an FP32 reference."""
    from tests.accuracy_utils import gems_assert_close

    b, h, r = x.shape
    d = y.shape[1]
    rows = torch.linspace(0, b - 1, min(b, 32), device=x.device).long()
    cols = torch.linspace(0, d - 1, min(d, 32), device=x.device).long()
    kk = torch.arange(r) // 128
    xd = x[rows].cpu().float() * xs[rows].cpu()[:, :, kk]
    yd = y[:, cols].cpu().float() * ys[:, cols // 128, :].cpu()[:, :, kk]
    ref = torch.einsum("bhr,hdr->bhd", xd, yd)
    ref_rms = ref.square().mean().sqrt().clamp_min(1e-12)
    checks = {}
    for label, fn in (
        ("candidate", _gems_einsum_precision_wrapper),
        ("baseline", _vllm_einsum_bf16_predequantized_wrapper),
    ):
        try:
            out = fn(x, xs, y, ys, x_bf16, y_bf16)
            assert out.shape == (b, h, d) and out.dtype == torch.bfloat16
            assert torch.isfinite(out).all(), "non-finite output"
            sample = out[rows][:, :, cols].cpu().float()
            del out
            nrms = ((sample - ref).square().mean().sqrt() / ref_rms).item()
            assert nrms < 0.02, f"NRMS {nrms:.4f} >= 0.02"
            gems_assert_close(sample, ref, torch.float32, atol=0.15, rtol=0.01)
        except (AssertionError, RuntimeError) as error:
            checks[label] = f"{type(error).__name__}: {error}"
        else:
            checks[label] = "passed"
    print(f"Ascend int8_einsum {(b, h, r, d)} {checks}")
    assert all(result == "passed" for result in checks.values()), checks
    return {
        "candidate_correct": checks["candidate"] == "passed",
        "baseline_correct": checks["baseline"] == "passed",
    }


@pytest.mark.parametrize(
    "dtype",
    [
        pytest.param(torch.bfloat16, id="bf16", marks=pytest.mark.einsum),
        pytest.param(
            EINSUM_LOW_PRECISION_DTYPE,
            id="int8",
            marks=pytest.mark.fp8_einsum,
        ),
    ],
)
def test_perf_int8_einsum(dtype):
    low_precision = dtype == EINSUM_LOW_PRECISION_DTYPE
    if low_precision and not _einsum_low_precision_available():
        pytest.skip("requires an INT8 einsum backend")
    op_name = "fp8_einsum" if low_precision else "einsum"
    if flaggems_vllm.vendor_name == "metax":
        if not low_precision:
            pytest.skip("MetaX int8_einsum accepts INT8 inputs only")
        if importlib.util.find_spec("deep_gemm") is None:
            pytest.skip(
                "MetaX vLLM BF16 baseline requires the native deep_gemm package"
            )
        bench = ParallelINT8EinsumBenchmark(
            op_name=op_name, torch_op=metax_vllm_einsum_bf16, dtypes=[dtype]
        )
        bench.set_gems(_gems_einsum_precision_wrapper)
        bench.run()
        return
    baselines = [("torch_bf16", _torch_einsum_bf16_wrapper)]
    if low_precision and flaggems_vllm.vendor_name == "hygon":
        baselines.append(("flaggems_bf16", _gems_einsum_bf16_wrapper))
    elif low_precision and flaggems_vllm.vendor_name == "ascend":
        baselines = [
            ("vllm_bf16_predequantized", _vllm_einsum_bf16_predequantized_wrapper),
        ]
    for baseline_name, baseline in baselines:
        previous = len(conftest.TEST_RESULTS.get(op_name, {}).get("details", []))
        bench = INT8EinsumBenchmark(op_name=op_name, torch_op=baseline, dtypes=[dtype])
        bench.set_gems(_gems_einsum_precision_wrapper)
        bench.run()
        # Keep the public operator ID exact; distinguish references as metadata.
        for detail in conftest.TEST_RESULTS.get(op_name, {}).get("details", [])[
            previous:
        ]:
            detail["baseline"] = baseline_name
            if baseline_name == "vllm_bf16_predequantized":
                detail["activation_dequantization"] = "outside_timing"
                detail["weight_dequantization"] = "outside_timing"
                rows = detail.get("result", [])
                if len(rows) == len(bench._ascend_accuracy_verdicts):
                    for row, verdict in zip(rows, bench._ascend_accuracy_verdicts):
                        row.update(verdict)
