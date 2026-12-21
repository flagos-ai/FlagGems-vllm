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

"""convert_fp8 benchmark.

The baseline is vLLM's ``vllm._custom_ops.convert_fp8`` (the
``torch.ops._C_cache_ops.convert_fp8`` CUDA kernel).  Each binding is one
(direction, shape) pair: ``quant`` converts FP16/BF16/FP32 to E4M3 bytes and
``dequant`` converts E4M3 bytes back to the float dtype, both with a scalar
scale and the FP8 cache stored as uint8.  ``gbps`` counts the bytes read plus
written (float element size + 1 byte per element).

When the installed vLLM has no compiled cache extension, a torch expression
stands in as the reference so the benchmark still reports a same-device speedup.
"""

import logging

import pytest
import torch

import flaggems_vllm
from baseline import convert_fp8 as workloads
from tests.accuracy_utils import gems_assert_equal

from . import base, conftest, consts

LOGGER = logging.getLogger(__name__)

_NATIVE = workloads.native()


# -----------------------------------------------------------------------------
# Baselines
# -----------------------------------------------------------------------------


def _scale_tensor(scale, device):
    return torch.tensor(scale, dtype=torch.float32, device=device)


def _quant_reference(value, scale):
    # Explicit float32 tensor: tensor / Python float on CUDA lowers to
    # reciprocal multiplication, which can differ at E4M3 rounding ties.
    ratio = value.float() / _scale_tensor(scale, value.device)
    ratio = torch.where(torch.isnan(ratio), torch.full_like(ratio, float("nan")), ratio)
    bits = ratio.clamp(-448.0, 448.0).to(torch.float8_e4m3fn).view(torch.uint8)
    return torch.where((bits & 0x7F) == 0x7F, torch.full_like(bits, 0x7F), bits)


def _dequant_reference(bits, dtype, scale, device):
    values = bits.view(torch.float8_e4m3fn).float()
    return (values * _scale_tensor(scale, values.device)).to(dtype).to(device)


def _torch_reference(output, input, scale=1.0, kv_dtype="fp8"):
    if input.dtype in workloads.DTYPES:
        bits = _quant_reference(input, scale)
        output.view(torch.uint8).copy_(bits)
    else:
        value = input.view(torch.float8_e4m3fn).float()
        scaled = value * _scale_tensor(scale, input.device)
        output.copy_(scaled.to(output.dtype))


def _vllm_native(output, input, scale=1.0, kv_dtype="fp8"):
    _NATIVE(output, input, scale, kv_dtype)


def _gems(output, input, scale=1.0, kv_dtype="fp8"):
    flaggems_vllm.convert_fp8(output, input, scale, kv_dtype)


def _select_ops():
    if _NATIVE is None:
        return _torch_reference, _gems
    return _vllm_native, _gems


# -----------------------------------------------------------------------------
# Benchmark
# -----------------------------------------------------------------------------


class ConvertFp8Benchmark(base.Benchmark):
    DEFAULT_SHAPES = workloads.grid()
    DEFAULT_METRICS = consts.DEFAULT_METRICS + ["gbps"]
    DEFAULT_SHAPE_DESC = "direction, numel"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.binding = None
        self.current_dtype = None
        self.verified = set()

    def set_shapes(self, shape_file_path=None):
        # Shape files describe plain tensor shapes; direction is part of the
        # binding, so the matrix comes from the shared workloads module.
        self.shapes = [dict(binding) for binding in workloads.grid()]

    def set_more_shapes(self):
        return []

    def init_user_config(self):
        super().init_user_config()
        if conftest.Config.mode != consts.BenchMode.KERNEL:
            raise ValueError("convert_fp8 benchmark requires --mode kernel")

    def _check_kernel(self, dtype):
        """Guard against a silently broken or no-op kernel for ``dtype``."""
        device = flaggems_vllm.device
        scale = 1.5
        values = torch.tensor(
            [
                0.0,
                -0.0,
                1.0,
                -1.0,
                448.0,
                -448.0,
                500.0,
                -500.0,
                float("inf"),
                float("-inf"),
                float("nan"),
                -float("nan"),
                2**-9,
                3 * 2**-10,
            ],
            dtype=torch.float32,
            device=device,
        ).to(dtype)
        bits = torch.empty(values.shape, dtype=torch.uint8, device=device)
        flaggems_vllm.convert_fp8(bits, values, scale, "fp8")
        gems_assert_equal(bits.cpu(), _quant_reference(values.cpu(), scale))

        # Dequantize every finite E4M3FN byte image and check both storage views.
        raw = torch.arange(256, dtype=torch.uint8, device=device)
        raw = torch.where((raw & 0x7F) == 0x7F, torch.zeros_like(raw), raw)
        expected = _dequant_reference(raw.cpu(), dtype, scale, device).view(torch.uint8)
        out = torch.empty(256, dtype=dtype, device=device)
        flaggems_vllm.convert_fp8(out, raw, scale, "fp8")
        gems_assert_equal(out.view(torch.uint8), expected)

        as_float8 = torch.empty(256, dtype=dtype, device=device)
        flaggems_vllm.convert_fp8(as_float8, raw.view(torch.float8_e4m3fn), scale)
        gems_assert_equal(as_float8.view(torch.uint8), expected)

        # A small random quantize/dequantize pair exercises the Triton path.
        x = torch.randn(4096, dtype=dtype, device=device)
        q = torch.empty(x.shape, dtype=torch.uint8, device=device)
        flaggems_vllm.convert_fp8(q, x, scale, "fp8")
        gems_assert_equal(q.cpu(), _quant_reference(x.cpu(), scale))
        d = torch.empty(x.shape, dtype=dtype, device=device)
        flaggems_vllm.convert_fp8(d, q, scale, "fp8")
        expected_d = _dequant_reference(q.cpu(), dtype, scale, device).view(torch.uint8)
        gems_assert_equal(d.view(torch.uint8), expected_d)

    def get_input_iter(self, dtype):
        self.current_dtype = dtype
        if dtype not in self.verified:
            self.verified.add(dtype)
            self._check_kernel(dtype)
        for binding in self.shapes:
            self.binding = binding
            args, kwargs = workloads.build_inputs(binding, dtype, flaggems_vllm.device)
            yield (*args, kwargs)

    def record_shapes(self, *args, **kwargs):
        binding = self.binding
        return {
            "direction": binding["direction"],
            "shape": tuple(binding["shape"]),
            "baseline_key": workloads.key_shape(binding),
        }

    def get_gbps(self, args, latency=None):
        if latency is None:
            return None
        element_size = torch.empty((), dtype=self.current_dtype).element_size()
        numel = int(torch.tensor(self.binding["shape"]).prod().item())
        bytes_moved = numel * (element_size + 1)
        return bytes_moved * 1e-9 / (latency * 1e-3)


# -----------------------------------------------------------------------------
# Test
# -----------------------------------------------------------------------------


@pytest.mark.convert_fp8
def test_convert_fp8():
    baseline_op, gems_op = _select_ops()
    if baseline_op is _torch_reference:
        print(
            "[convert_fp8] vLLM native kernel unavailable "
            f"({workloads.NATIVE_UNAVAILABLE_REASON}); "
            "baseline is torch FP8 cast expression"
        )
    bench = ConvertFp8Benchmark(
        op_name=workloads.OP_NAME,
        torch_op=baseline_op,
        gems_op=gems_op,
        dtypes=workloads.DTYPES,
        is_inplace=workloads.IS_INPLACE,
    )
    bench.run()
