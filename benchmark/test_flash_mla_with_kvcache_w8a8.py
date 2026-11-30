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
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from itertools import product
from pathlib import Path
from typing import NamedTuple

import pytest
import torch
import yaml

import flaggems_vllm
from flaggems_vllm.ops.flash_mla_with_kvcache_w8a8 import (
    FlashMLAFp8PackedHandle,
    FlashMLAFp8PreparedHandle,
    prepare_flash_mla_with_kvcache_fwd_w8a8_fp8,
)
from tests.accuracy_utils import gems_assert_close
from tests.test_flash_mla_with_kvcache_w8a8 import (
    INT8_OUTPUT_ATOL,
    IS_HCU,
    PPU_MLA_MODULE,
    PPU_MLA_SUPPORTED,
    SUPPORTED,
    assert_dense_w8a8_close,
    dense_int8_mla_reference,
    dense_mla_reference,
    make_dense_int8_inputs,
    paged_torch_reference,
    quantize_dense_w8a8,
)

from . import base, consts
from .conftest import Config

if IS_HCU:
    from flaggems_vllm.runtime.backend._hygon.ops.flash_mla_with_kvcache_w8a8 import (
        FlashMLAInt8PreparedHandle,
        prepare_flash_mla_with_kvcache_w8a8,
    )

    PreparedHandle = FlashMLAInt8PreparedHandle
else:
    PreparedHandle = FlashMLAFp8PreparedHandle | FlashMLAFp8PackedHandle

try:
    if IS_HCU:
        from flash_mla import flash_mla_with_kvcache as native_flash_mla
        from flash_mla import get_mla_metadata as native_get_mla_metadata
    else:
        from flash_mla_fp8 import flash_mla_ckv_fp8_per_token as native_flash_mla
        from flash_mla_fp8 import get_mla_metadata as native_get_mla_metadata
    HAS_NATIVE_FLASHMLA = True
except ImportError:
    HAS_NATIVE_FLASHMLA = False


@dataclass
class TestParam:
    __test__ = False

    batch: int
    seq_q: int
    seqlen: int
    h_q: int
    varlen: bool


def run_prepared(
    handle: PreparedHandle,
    output: torch.Tensor,
    lse: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    if IS_HCU:
        return handle()
    return handle(out=output, lse=lse)


class FlashMLAWithKVCacheW8A8Benchmark(base.Benchmark):
    """Measure steady-state decode after both implementations are prepared."""

    def __init__(self):
        if not HAS_NATIVE_FLASHMLA:
            raise RuntimeError("The backend-native FlashMLA baseline is required")
        super().__init__(
            "flash_mla_with_kvcache_w8a8", native_flash_mla, [torch.bfloat16]
        )
        self.set_gems(run_prepared)

    def get_input_iter(self, dtype):
        for shape in self.shapes:
            self.input_shape = shape
            for inputs, host_lengths, native in self.make_input(
                TestParam(*shape), dtype
            ):
                args, kwargs = self.unpack_to_args_kwargs(inputs)
                metadata, splits = native_get_mla_metadata(
                    args[7], args[0].shape[1] * args[0].shape[2], 1
                )
                if IS_HCU:
                    handle, (output, lse) = prepare_flash_mla_with_kvcache_w8a8(
                        *args, **kwargs
                    )
                    native_args = (
                        native[0],
                        native[1],
                        args[6],
                        args[7],
                        args[8],
                        metadata,
                        splits,
                    )
                    self.reference = paged_torch_reference(*native, host_lengths)
                else:
                    handle, (output, lse) = prepare_flash_mla_with_kvcache_fwd_w8a8_fp8(
                        *args,
                        **kwargs,
                        initial_cache_seqlens=host_lengths,
                        max_cache_seqlens=host_lengths,
                    )
                    native_args = (*args, metadata, splits)
                self.gems_input = (handle, output, lse)
                self.torch_op(*native_args, **kwargs)
                self.gems_op(*self.gems_input)
                if IS_HCU:
                    # HCU scheduling metadata is opaque to the common tensor unpacker.
                    self.native_input = native_args, kwargs
                    yield inputs
                else:
                    yield (*native_args, kwargs)

    def get_latency(self, op, *args, **kwargs):
        if op is self.gems_op:
            latency = super().get_latency(op, *self.gems_input)
            if IS_HCU:
                assert_dense_w8a8_close(self.gems_input[1:], self.reference)
            return latency
        if IS_HCU and op is self.torch_op:
            native_args, native_kwargs = self.native_input
            return super().get_latency(op, *native_args, **native_kwargs)
        return super().get_latency(op, *args, **kwargs)

    def record_shapes(self, *args, **kwargs):
        if IS_HCU:
            return self.input_shape
        return super().record_shapes(*args[:9], **kwargs)

    @staticmethod
    def make_input(param: TestParam, dtype):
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
        q_nope, q_rope, q_scale, native_query = quantize_dense_w8a8(
            query, dequantize=IS_HCU
        )
        k_nope, k_rope, k_scale, native_cache = quantize_dense_w8a8(
            cache, dequantize=IS_HCU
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
        yield inputs, tuple(lengths), (native_query, native_cache)


# The unchanged PR851 upstream matrix includes both draft lengths and ragged caches.
DENSE_INT8_SHAPES = [
    (batch, queries, length, heads, varlen)
    for batch in [128]
    for length in [4096, 8192, 16384]
    for heads in [16, 32, 64, 128]
    for queries in [1, 2]
    for varlen in [False, True]
]


class DenseInt8MLAInputs(NamedTuple):
    handle: Callable[[], tuple[torch.Tensor, torch.Tensor]]
    reference: Callable[[], tuple[torch.Tensor, torch.Tensor]]
    shape: tuple[int, int, int, int, bool]


def run_native_bf16_mla(inputs):
    return inputs.reference()


def run_dense_int8_mla(inputs):
    return inputs.handle()


class DenseInt8MLABenchmark(base.Benchmark):
    DEFAULT_SHAPE_FILES = str(Path(__file__).with_name("core_shapes.yaml"))
    DEFAULT_SHAPES = DENSE_INT8_SHAPES
    DEFAULT_SHAPE_DESC = "batch, queries, length, heads, varlen"

    def __init__(self):
        super().__init__(
            "flash_mla_with_kvcache_w8a8",
            run_native_bf16_mla,
            [torch.bfloat16],
        )
        self.set_gems(run_dense_int8_mla)

    def set_shapes(self, shape_file_path=None):
        with open(shape_file_path) as shape_file:
            configs = yaml.safe_load(shape_file)
        entry = configs[self.op_name]
        self.shapes = [tuple(shape) for shape in entry["shapes"]]
        self.shape_desc = entry.get("shape_desc", self.DEFAULT_SHAPE_DESC)
        if (
            Config.bench_level == consts.BenchLevel.COMPREHENSIVE
            and not Config.query
            and Path(shape_file_path).resolve()
            == Path(self.DEFAULT_SHAPE_FILES).resolve()
        ):
            self.shapes = list(dict.fromkeys(self.shapes + DENSE_INT8_SHAPES))

    def get_input_iter(self, dtype):
        from flash_mla import flash_mla_with_kvcache, get_mla_metadata

        for shape in self.shapes:
            batch, queries, mean_length, heads, varlen = shape
            lengths = [mean_length] * batch
            if varlen:
                generator = random.Random(0)
                for upstream_shape in DENSE_INT8_SHAPES:
                    source_batch, source_queries, source_mean, _, source_varlen = (
                        upstream_shape
                    )
                    if not source_varlen:
                        continue
                    lengths = [
                        max(
                            int(generator.normalvariate(source_mean, source_mean / 2)),
                            source_queries,
                        )
                        for _ in range(source_batch)
                    ]
                    if tuple(upstream_shape) == tuple(shape):
                        break
                else:
                    raise ValueError("shape must belong to the PR851 matrix")
            padded_length = math.ceil(max(lengths) / 256) * 256
            tensors = make_dense_int8_inputs(
                batch,
                heads,
                padded_length,
                dtype,
                queries=queries,
                magnitude=1.0,
                seed=0,
            )
            q, qr, kv, kr, qs, ks, table, gpu_lengths = tensors
            table = table.flip(1)
            gpu_lengths.copy_(torch.tensor(lengths, dtype=torch.int32, device=q.device))
            # Poison unused cache positions as the upstream reference does.
            for row, length in enumerate(lengths):
                kr.view(batch, padded_length, 64)[row, length:] = float("nan")
                ks.view(batch, padded_length, 1)[row, length:] = float("nan")
            tensors = (q, qr, kv, kr, qs, ks, table, gpu_lengths)
            query = (torch.cat((q.float(), qr.float()), -1) * qs).to(dtype)
            cache = (
                (torch.cat((kv.float(), kr.float()), -1) * ks).to(dtype).unsqueeze(2)
            )
            handle, _ = importlib.import_module(
                PPU_MLA_MODULE
            ).prepare_flash_mla_with_kvcache_w8a8(*tensors, causal=True)
            metadata, _ = get_mla_metadata()
            inputs = DenseInt8MLAInputs(
                handle,
                partial(
                    flash_mla_with_kvcache,
                    query,
                    cache,
                    table,
                    gpu_lengths,
                    512,
                    metadata,
                    softmax_scale=576**-0.5,
                    causal=True,
                    out=torch.empty(
                        (batch, queries, heads, 512), dtype=dtype, device=q.device
                    ),
                ),
                tuple(shape),
            )
            reference, reference_lse = run_native_bf16_mla(inputs)
            output, lse = run_dense_int8_mla(inputs)
            expected, expected_lse = dense_int8_mla_reference(tensors, causal=True)
            gems_assert_close(output, expected, dtype, atol=INT8_OUTPUT_ATOL)
            gems_assert_close(lse, expected_lse, torch.float32, atol=2e-4)
            baseline_expected, baseline_lse = dense_mla_reference(
                query, cache, table, gpu_lengths, causal=True
            )
            # Native BF16 PV rounds P before the dot, affecting short-row cancellation.
            gems_assert_close(reference, baseline_expected, dtype, atol=0.004)
            gems_assert_close(reference_lse, baseline_lse, torch.float32, atol=2e-4)
            yield (inputs,)

    def record_shapes(self, inputs):
        return inputs.shape


@pytest.mark.flash_mla_with_kvcache_w8a8
@pytest.mark.skipif(
    not (SUPPORTED or PPU_MLA_SUPPORTED),
    reason="backend has no W8A8 MLA implementation",
)
def test_flash_mla_with_kvcache_w8a8():
    if PPU_MLA_SUPPORTED:
        DenseInt8MLABenchmark().run()
    else:
        FlashMLAWithKVCacheW8A8Benchmark().run()
