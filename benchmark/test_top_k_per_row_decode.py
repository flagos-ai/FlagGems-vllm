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

"""Benchmark the decode top-K operator on the native baseline workloads."""

import pytest
import torch

import flaggems_vllm
from baseline import top_k_per_row_decode
from tools.vllm_reference import load_vllm_custom_op

from . import base

pytestmark = pytest.mark.skipif(
    not flaggems_vllm.runtime.torch_device_fn.is_available(),
    reason="accelerator device required",
)


def _native_decode():
    # A broken extension may abort the process before native() can catch it.
    op, _ = load_vllm_custom_op(top_k_per_row_decode.OP_NAME)
    return top_k_per_row_decode.native() if op is not None else None


class TopKPerRowDecodeBenchmark(base.Benchmark):
    DEFAULT_SHAPE_DESC = ", ".join(top_k_per_row_decode.SHAPE_FIELDS)

    def set_shapes(self, shape_file_path=None):
        self.shapes = [
            tuple(binding[field] for field in top_k_per_row_decode.SHAPE_FIELDS)
            for binding in top_k_per_row_decode.grid()
        ]

    def get_input_iter(self, dtype):
        for shape in self.shapes:
            binding = dict(zip(top_k_per_row_decode.SHAPE_FIELDS, shape))
            args, _ = top_k_per_row_decode.build_inputs(binding, dtype, self.device)
            yield args


@pytest.mark.top_k_per_row_decode
def test_top_k_per_row_decode():
    bench = TopKPerRowDecodeBenchmark(
        op_name=top_k_per_row_decode.OP_NAME,
        torch_op=_native_decode(),
        gems_op=flaggems_vllm.top_k_per_row_decode,
        dtypes=top_k_per_row_decode.DTYPES,
        is_inplace=top_k_per_row_decode.IS_INPLACE,
    )
    bench.run()


class TopKPerRowDecodeLengthsBenchmark(base.Benchmark):
    DEFAULT_SHAPE_DESC = "num_rows, vocab_size, next_n, top_k"

    def set_shapes(self, shape_file_path=None):
        self.shapes = [
            (8, 1536, 2, 512),
            (128, 1536, 2, 512),
            (128, 4096, 2, 512),
            (8, 129280, 2, 512),
        ]

    def get_input_iter(self, dtype):
        for rows, width, next_n, k in self.shapes:
            shape = (rows, width, next_n, k, width, 1)
            binding = dict(zip(top_k_per_row_decode.SHAPE_FIELDS, shape))
            args, _ = top_k_per_row_decode.build_inputs(binding, dtype, self.device)
            lengths = (
                torch.arange(rows, device=self.device, dtype=torch.int32)
                .remainder(4)
                .mul(127)
                .add(271)
                .reshape(-1, next_n)
            )
            yield (*args[:2], lengths, *args[3:])


@pytest.mark.top_k_per_row_decode
def test_top_k_per_row_decode_lengths():
    native = _native_decode()

    def row_reference(
        logits, next_n, seq_lens, indices, num_rows, stride0, stride1, top_k
    ):
        # Legacy native implementations require one independent request per row.
        return native(
            logits, 1, seq_lens.view(-1), indices, num_rows, stride0, stride1, top_k
        )

    bench = TopKPerRowDecodeLengthsBenchmark(
        op_name=top_k_per_row_decode.OP_NAME,
        torch_op=row_reference if native is not None else None,
        gems_op=flaggems_vllm.top_k_per_row_decode,
        dtypes=top_k_per_row_decode.DTYPES,
        is_inplace=top_k_per_row_decode.IS_INPLACE,
    )
    bench.run()
