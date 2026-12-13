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
import math
import random
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import pytest
import torch

import flaggems_vllm
from flaggems_vllm.ops.flash_mla_with_kvcache_w8a8 import (
    FlashMLAFp8PackedHandle,
    FlashMLAFp8PreparedHandle,
    prepare_flash_mla_with_kvcache_fwd_w8a8_fp8,
)
from tests.test_flash_mla_with_kvcache_w8a8 import (
    INT8_OUTPUT_ATOL,
    PPU_MLA_MODULE,
    PPU_MLA_SUPPORTED,
    SUPPORTED,
    assert_dense_fp8_close,
    quantize_dense_fp8,
    quantize_dense_int8,
    torch_reference,
)

from . import base
from .conftest import Config

try:
    from flash_mla_fp8 import flash_mla_ckv_fp8_per_token as cuda_flash_mla
    from flash_mla_fp8 import get_mla_metadata as cuda_get_mla_metadata

    HAS_CUDA_FP8_FLASHMLA = True
except ImportError:
    HAS_CUDA_FP8_FLASHMLA = False


@dataclass
class TestParam:
    __test__ = False

    batch: int
    seq_q: int
    seqlen: int
    h_q: int
    varlen: bool


def run_prepared(
    handle: FlashMLAFp8PreparedHandle | FlashMLAFp8PackedHandle | object,
    output: torch.Tensor,
    lse: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    return handle(out=output, lse=lse)


class FlashMLAWithKVCacheW8A8Benchmark(base.Benchmark):
    """Measure steady-state decode after both implementations are prepared."""

    DEFAULT_SHAPE_FILES = str(Path(__file__).with_name("core_shapes.yaml"))

    def __init__(self):
        if PPU_MLA_SUPPORTED:
            from vllm.plugins import load_general_plugins

            load_general_plugins()
            from vllm.v1.attention.ops.flashmla import (
                flash_mla_with_kvcache,
                get_mla_metadata,
            )

            self.get_mla_metadata = get_mla_metadata
            torch_op = flash_mla_with_kvcache
        else:
            if not HAS_CUDA_FP8_FLASHMLA:
                raise RuntimeError("The native CUDA flash_mla_fp8 baseline is required")
            torch_op = cuda_flash_mla
        super().__init__("flash_mla_with_kvcache_w8a8", torch_op, [torch.bfloat16])
        self.set_gems(run_prepared)

    def set_more_shapes(self):
        if (
            PPU_MLA_SUPPORTED
            and Path(Config.shape_file).resolve()
            == Path(self.DEFAULT_SHAPE_FILES).resolve()
        ):
            return [
                (128, queries, length, heads, varlen)
                for length in (4096, 8192, 16384)
                for heads in (16, 32, 64, 128)
                for queries in (1, 2)
                for varlen in (False, True)
            ]
        return []

    def get_input_iter(self, dtype):
        prepare_fn = (
            importlib.import_module(PPU_MLA_MODULE).prepare_flash_mla_with_kvcache_w8a8
            if PPU_MLA_SUPPORTED
            else prepare_flash_mla_with_kvcache_fwd_w8a8_fp8
        )
        for shape in self.shapes:
            for item in self.make_input(
                TestParam(*shape), dtype, return_native=PPU_MLA_SUPPORTED
            ):
                if PPU_MLA_SUPPORTED:
                    inputs, host_lengths, (native_q, native_cache) = item
                else:
                    inputs, host_lengths = item
                    native_q, native_cache = None, None
                args, kwargs = self.unpack_to_args_kwargs(inputs)
                # Match the native preplanned API: prepare both routes before timing decode.
                handle, (output, lse) = prepare_fn(
                    *args,
                    **kwargs,
                    initial_cache_seqlens=host_lengths,
                    max_cache_seqlens=host_lengths,
                )
                if PPU_MLA_SUPPORTED:
                    metadata, _ = self.get_mla_metadata()
                    native_kwargs = {
                        "softmax_scale": 576**-0.5,
                        "causal": True,
                        "out": torch.empty_like(output),
                    }
                    base_input = (
                        native_q,
                        native_cache,
                        args[6],
                        args[7],
                        args[8],
                        metadata,
                        native_kwargs,
                    )
                    reference = self.torch_op(*base_input[:-1], **native_kwargs)
                    actual = self.gems_op(handle, output, lse)
                    expected = torch_reference(
                        native_q,
                        native_cache,
                        args[6],
                        args[7],
                        args[8],
                        causal=True,
                        return_fp32=True,
                    )
                    for values in (actual, reference):
                        assert_dense_fp8_close(
                            values,
                            expected,
                            output_atol=INT8_OUTPUT_ATOL,
                            output_rtol=0.01,
                        )
                    del expected
                    self.current_shape = tuple(shape)
                else:
                    metadata, splits = cuda_get_mla_metadata(
                        args[7], args[0].shape[1] * args[0].shape[2], 1
                    )
                    base_input = (*args, metadata, splits, kwargs)
                    self.torch_op(*args, metadata, splits, **kwargs)
                    self.gems_op(handle, output, lse)
                self.gems_input = (handle, output, lse)
                yield base_input

    def unpack_to_args_kwargs(self, input_tuple):
        if PPU_MLA_SUPPORTED and isinstance(input_tuple[-1], dict):
            return list(input_tuple[:-1]), input_tuple[-1]
        return super().unpack_to_args_kwargs(input_tuple)

    def get_latency(self, op, *args, **kwargs):
        if op is self.gems_op:
            return super().get_latency(op, *self.gems_input)
        return super().get_latency(op, *args, **kwargs)

    def record_shapes(self, *args, **kwargs):
        if PPU_MLA_SUPPORTED:
            return self.current_shape
        return super().record_shapes(*args[:9], **kwargs)

    @staticmethod
    def make_input(param: TestParam, dtype, *, return_native=False):
        torch.manual_seed(0)
        lengths = [param.seqlen] * param.batch
        if param.varlen:
            # Match the native reference's seeded length stream for each shape.
            generator = random.Random(0)
            for mean, heads, queries in product(
                (4096, 8192, 16384), (16, 32, 64, 128), (1, 2)
            ):
                lengths = [
                    max(int(generator.normalvariate(mean, mean / 2)), queries)
                    for _ in range(128)
                ]
                if (param.batch, param.seqlen, param.h_q, param.seq_q) == (
                    128,
                    mean,
                    heads,
                    queries,
                ):
                    break
            else:
                raise ValueError("Variable-length shape must be from the native matrix")
        else:
            pass
        padded_length = math.ceil(max(lengths) / 256) * 256
        device = flaggems_vllm.device
        cache_seqlens = torch.tensor(lengths, dtype=torch.int32, device=device)
        query = torch.randn(
            param.batch, param.seq_q, param.h_q, 576, dtype=dtype, device=device
        )
        table = torch.arange(
            param.batch * padded_length // 64, dtype=torch.int32, device=device
        ).view(param.batch, padded_length // 64)
        cache = torch.randn(table.numel(), 64, 1, 576, dtype=dtype, device=device)
        for row, length in enumerate(lengths):
            cache.view(param.batch, padded_length, 1, 576)[row, length:] = float("nan")
        if PPU_MLA_SUPPORTED:
            # Power-of-two scales keep dequantized INT8 values exact in BF16.
            q_nope, q_rope, q_scale, native_q = quantize_dense_int8(
                query,
                dequantize=return_native,
                power_of_two=True,
                native_dtype=dtype,
            )
            k_nope, k_rope, k_scale, native_cache = quantize_dense_int8(
                cache,
                dequantize=return_native,
                power_of_two=True,
                native_dtype=dtype,
            )
        else:
            q_nope, q_rope, q_scale, native_q = quantize_dense_fp8(
                query, dequantize=return_native
            )
            k_nope, k_rope, k_scale, native_cache = quantize_dense_fp8(
                cache, dequantize=return_native
            )
        inputs = (
            q_nope,
            q_rope,
            k_nope,
            k_rope,
            q_scale,
            k_scale,
            table,
            cache_seqlens,
            512,
            {"causal": True},
        )
        if return_native:
            yield inputs, tuple(lengths), (native_q, native_cache)
        else:
            yield inputs, tuple(lengths)


@pytest.mark.flash_mla_with_kvcache_w8a8
@pytest.mark.skipif(
    not (PPU_MLA_SUPPORTED or (SUPPORTED and HAS_CUDA_FP8_FLASHMLA)),
    reason="requires the PPU W8A8 backend or Hopper with TLE and flash_mla_fp8",
)
def test_flash_mla_with_kvcache_w8a8():
    FlashMLAWithKVCacheW8A8Benchmark().run()
