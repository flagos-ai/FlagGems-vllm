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

from pathlib import Path

import pytest
import torch

import flaggems_vllm

from . import base, consts, utils

try:
    import vllm._custom_ops  # noqa: F401
except (ImportError, RuntimeError):
    pass

_NATIVE_OP = getattr(torch.ops._C, "gelu_tanh_and_mul", None)

# Each shape is the full packed input (..., 2 * d).
GELU_TANH_AND_MUL_CORE_SHAPES = [
    (1, 512),
    (1, 1024),
    (16, 512),
    (16, 1024),
    (496, 512),
    (512, 1024),
    (16384, 512),
    (16384, 1024),
    (64, 64),
    (4096, 4096),
    (64, 512, 512),
    (1, 28672),
    (16, 28672),
    (4096, 11008),
    (496, 37888),
]


def packed_input_fn(shape, dtype, device):
    """Treat the configured shape as the full packed input shape (..., 2 * d)."""
    if not shape or shape[-1] <= 0 or shape[-1] % 2:
        return
    yield utils.generate_tensor_input(shape, dtype, device),


class GeluTanhAndMulBenchmark(base.GenericBenchmark):
    DEFAULT_SHAPES = GELU_TANH_AND_MUL_CORE_SHAPES
    DEFAULT_SHAPE_DESC = "packed (..., 2D)"
    DEFAULT_SHAPE_FILES = str(Path(__file__).with_name("core_shapes.yaml"))

    def set_shapes(self, shape_file_path=None):
        if (
            shape_file_path
            and Path(shape_file_path).resolve()
            != Path(self.DEFAULT_SHAPE_FILES).resolve()
        ):
            return super().set_shapes(shape_file_path)
        self.shapes = list(GELU_TANH_AND_MUL_CORE_SHAPES)
        self.shape_desc = self.DEFAULT_SHAPE_DESC

    def set_more_shapes(self):
        return []


def _output_shape(packed):
    d = packed.shape[-1] // 2
    return packed.shape[:-1] + (d,)


def _torch_op(packed):
    out = torch.empty(_output_shape(packed), dtype=packed.dtype, device=packed.device)
    if _NATIVE_OP is not None:
        _NATIVE_OP(out, packed)
        return out
    d = packed.shape[-1] // 2
    gate = packed[..., :d].float()
    up = packed[..., d:].float()
    out.copy_(
        (torch.nn.functional.gelu(gate, approximate="tanh") * up).to(packed.dtype)
    )
    return out


def _gems_op(packed):
    out = torch.empty(_output_shape(packed), dtype=packed.dtype, device=packed.device)
    flaggems_vllm.gelu_tanh_and_mul(out, packed)
    return out


@pytest.mark.gelu_tanh_and_mul
@pytest.mark.skipif(
    _NATIVE_OP is None,
    reason="torch.ops._C.gelu_tanh_and_mul is not available",
)
def test_gelu_tanh_and_mul():
    bench = GeluTanhAndMulBenchmark(
        input_fn=packed_input_fn,
        op_name="gelu_tanh_and_mul",
        torch_op=_torch_op,
        gems_op=_gems_op,
        dtypes=consts.FLOAT_DTYPES,
    )
    bench.run()
