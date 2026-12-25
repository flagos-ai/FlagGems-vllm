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

import gc
import importlib.util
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
    ASCEND_INT8,
    IS_HCU,
    IS_METAX,
    IS_MTHREADS,
    IS_PPU,
    SUPPORTED,
    assert_dense_w8a8_close,
    metax_benchmark_reference,
    prepare_metax_benchmark,
    quantize_ascend_dense_int8,
    quantize_dense,
    run_metax_prepared,
    torch_reference,
)

from . import base
from .conftest import Config

if IS_HCU:
    from flaggems_vllm.runtime.backend._hygon.ops.flash_mla_with_kvcache_w8a8 import (
        FlashMLAInt8PreparedHandle,
    )
    from flaggems_vllm.runtime.backend._hygon.ops.flash_mla_with_kvcache_w8a8 import (
        prepare_flash_mla_with_kvcache_w8a8 as prepare_dense_decode,
    )

    PreparedHandle = FlashMLAInt8PreparedHandle
elif IS_MTHREADS:
    from flaggems_vllm.runtime.backend._mthreads.ops.flash_mla_with_kvcache_w8a8 import (
        FlashMLAFp8MthreadsPreparedHandle,
    )
    from flaggems_vllm.runtime.backend._mthreads.ops.flash_mla_with_kvcache_w8a8 import (
        prepare_flash_mla_with_kvcache_w8a8 as prepare_dense_decode,
    )

    PreparedHandle = FlashMLAFp8MthreadsPreparedHandle
elif IS_PPU:
    from flaggems_vllm.runtime.backend._thead.ops.flash_mla_with_kvcache_w8a8 import (
        FlashMLAInt8PreparedHandle,
    )
    from flaggems_vllm.runtime.backend._thead.ops.flash_mla_with_kvcache_w8a8 import (
        prepare_flash_mla_with_kvcache_w8a8 as prepare_dense_decode,
    )

    PreparedHandle = FlashMLAInt8PreparedHandle
else:
    prepare_dense_decode = prepare_flash_mla_with_kvcache_fwd_w8a8_fp8
    PreparedHandle = FlashMLAFp8PreparedHandle | FlashMLAFp8PackedHandle

try:
    if IS_HCU or IS_METAX:
        from flash_mla import flash_mla_with_kvcache as native_flash_mla
        from flash_mla import get_mla_metadata as native_get_mla_metadata

        HAS_NATIVE_FLASHMLA = True
    elif IS_MTHREADS:
        from mate.flashmla import flash_mla_with_kvcache as native_flash_mla
        from mate.flashmla import get_mla_metadata as native_get_mla_metadata

        HAS_NATIVE_FLASHMLA = True
    elif IS_PPU:
        HAS_NATIVE_FLASHMLA = (
            importlib.util.find_spec("vllm") is not None
            and importlib.util.find_spec("flash_mla") is not None
        )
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


def decode_lengths(param):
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
    return lengths


def run_prepared(
    handle: PreparedHandle,
    output: torch.Tensor,
    lse: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    return handle(out=output, lse=lse)


class FlashMLAWithKVCacheW8A8Benchmark(base.Benchmark):
    """Measure steady-state decode after both implementations are prepared."""

    DEFAULT_SHAPE_FILES = str(Path(__file__).with_name("core_shapes.yaml"))

    def __init__(self):
        if flaggems_vllm.vendor_name == "enflame":
            # enflame has no flash_mla_fp8 native baseline; measure Gems latency only.
            super().__init__("flash_mla_with_kvcache_w8a8", None, [torch.bfloat16])
            self.set_gems(flaggems_vllm.flash_mla_with_kvcache_w8a8)
            return
        if not HAS_NATIVE_FLASHMLA:
            raise RuntimeError("The backend-native FlashMLA baseline is required")
        if IS_PPU:
            from vllm.plugins import load_general_plugins

            load_general_plugins()
            from vllm.v1.attention.ops.flashmla import (
                flash_mla_with_kvcache,
                get_mla_metadata,
            )

            self.get_mla_metadata = get_mla_metadata
            torch_op = flash_mla_with_kvcache
        else:
            torch_op = native_flash_mla
        super().__init__("flash_mla_with_kvcache_w8a8", torch_op, [torch.bfloat16])
        self.set_gems(run_metax_prepared if IS_METAX else run_prepared)

    def set_more_shapes(self):
        if (
            IS_PPU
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
        for shape in self.shapes:
            self.gems_input = None
            self.native_input = None
            if flaggems_vllm.vendor_name == "enflame":
                for inputs, _, _ in self.make_input(TestParam(*shape), dtype):
                    args, kwargs = self.unpack_to_args_kwargs(inputs)
                    self.input_shapes = super().record_shapes(*args, **kwargs)
                    yield (*args, kwargs)
                continue
            if IS_MTHREADS:
                gc.collect()
                torch.musa.empty_cache()
            for inputs, host_lengths, native in self.make_input(
                TestParam(*shape), dtype
            ):
                args, kwargs = self.unpack_to_args_kwargs(inputs)
                self.input_shapes = super().record_shapes(*args, **kwargs)
                if IS_METAX:
                    cuda_input, self.gems_input = prepare_metax_benchmark(args, kwargs)
                    self.reference = metax_benchmark_reference(cuda_input)
                    self.gems_op(*self.gems_input)
                    assert_dense_w8a8_close(
                        (self.gems_input[0].output, self.gems_input[0].lse),
                        self.reference,
                    )
                    yield cuda_input
                    continue
                # Match the native preplanned API: prepare both routes before timing decode.
                handle, (output, lse) = prepare_dense_decode(
                    *args,
                    **kwargs,
                    initial_cache_seqlens=host_lengths,
                    max_cache_seqlens=host_lengths,
                )
                if IS_PPU:
                    metadata, _ = self.get_mla_metadata()
                    native_args = (
                        native[0],
                        native[1],
                        args[6],
                        args[7],
                        args[8],
                        metadata,
                    )
                    native_kwargs = {
                        "softmax_scale": 576**-0.5,
                        "causal": True,
                        "out": torch.empty_like(output),
                    }
                    self.gems_input = (handle, output, lse)
                    self.native_input = native_args, native_kwargs
                    reference = self.torch_op(*native_args, **native_kwargs)
                    actual = self.gems_op(*self.gems_input)
                    expected = torch_reference(
                        native[0],
                        native[1],
                        args[6],
                        args[7],
                        args[8],
                        causal=True,
                        return_fp32=True,
                    )
                    for values in (actual, reference):
                        assert_dense_w8a8_close(values, expected)
                    del expected
                    self.current_shape = tuple(shape)
                    yield inputs
                    continue
                if IS_MTHREADS:
                    metadata, splits = native_get_mla_metadata(
                        args[7],
                        args[0].shape[1] * args[0].shape[2],
                        1,
                        num_heads_q=args[0].shape[2],
                        q=native[0],
                    )
                else:
                    metadata, splits = native_get_mla_metadata(
                        args[7], args[0].shape[1] * args[0].shape[2], 1
                    )
                if IS_HCU or IS_MTHREADS:
                    native_args = (
                        native[0],
                        native[1],
                        args[6],
                        args[7],
                        args[8],
                        metadata,
                        splits,
                    )
                else:
                    native_args = (*args, metadata, splits)
                self.gems_input = (handle, output, lse)
                self.torch_op(*native_args, **kwargs)
                self.gems_op(*self.gems_input)
                if IS_HCU or IS_MTHREADS:
                    # HCU/MThreads scheduling metadata is opaque to the common tensor unpacker.
                    self.native_input = native_args, kwargs
                    yield inputs
                else:
                    yield (*native_args, kwargs)

    def get_latency(self, op, *args, **kwargs):
        if op is self.gems_op and flaggems_vllm.vendor_name != "enflame":
            latency = super().get_latency(op, *self.gems_input)
            if IS_METAX:
                handle = self.gems_input[0]
                assert_dense_w8a8_close((handle.output, handle.lse), self.reference)
            return latency
        if (IS_HCU or IS_MTHREADS or IS_PPU) and op is self.torch_op:
            native_args, native_kwargs = self.native_input
            return super().get_latency(op, *native_args, **native_kwargs)
        return super().get_latency(op, *args, **kwargs)

    def record_shapes(self, *args, **kwargs):
        if IS_PPU:
            return self.current_shape
        return self.input_shapes

    def unpack_to_args_kwargs(self, input_tuple: tuple) -> tuple[tuple, dict]:
        # Keep native scheduler objects that the generic argument filter drops.
        return input_tuple[:-1], input_tuple[-1]

    @staticmethod
    def make_input(param: TestParam, dtype):
        torch.manual_seed(0)
        lengths = decode_lengths(param)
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
        q_nope, q_rope, q_scale, native_query = quantize_dense(
            query, dequantize=IS_HCU or IS_MTHREADS or IS_PPU
        )
        k_nope, k_rope, k_scale, native_cache = quantize_dense(
            cache, dequantize=IS_HCU or IS_MTHREADS or IS_PPU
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


def ascend_inputs(param, dtype):
    device = flaggems_vllm.device
    batch, queries, heads = param.batch, param.seq_q, param.h_q
    lengths = decode_lengths(param)
    pages = math.ceil(max(lengths) / 256) * 4
    table = torch.arange(batch * pages, dtype=torch.int32, device=device).view(
        batch, pages
    )
    seq = torch.tensor(lengths, dtype=torch.int32, device=device)
    q, qr, qs = quantize_ascend_dense_int8(
        torch.randn(batch, queries, heads, 576, dtype=dtype, device=device),
        power_of_two=True,
    )
    prefix = (batch * pages, 64, 1)
    k = torch.empty((*prefix, 512), dtype=torch.int8, device=device)
    kr = torch.empty((*prefix, 64), dtype=dtype, device=device)
    ks = torch.empty((*prefix, 1), dtype=torch.float32, device=device)
    native_k = torch.empty_like(k, dtype=dtype)
    native_kr = torch.empty_like(kr)
    # Bound preparation memory independently of the longest request in the batch.
    for start in range(0, batch * pages, 256):
        chunk = slice(start, start + 256)
        x = torch.randn((*k[chunk].shape[:-1], 576), device=device, dtype=dtype)
        kc, rc, sc = quantize_ascend_dense_int8(x, power_of_two=True)
        k[chunk], kr[chunk], ks[chunk] = kc, rc, sc
        native_k[chunk], native_kr[chunk] = kc.float() * sc, rc.float() * sc
    q_bf = (q.float() * qs).to(dtype)
    qr_bf = (qr.float() * qs).to(dtype)
    kv = native_k.transpose(1, 2)
    kwargs = dict(
        key_rope=native_kr.transpose(1, 2),
        actual_seq_kvlen=lengths,
        block_table=table,
        block_size=64,
        num_query_heads=heads,
        num_key_value_heads=1,
        softmax_scale=576**-0.5,
        return_softmax_lse=True,
    )
    if queries == 1:
        q_bf = q_bf.transpose(1, 2).contiguous()
        kwargs.update(
            query_rope=qr_bf.transpose(1, 2).contiguous(), input_layout="BNSD_NBSD"
        )
    else:
        q_bf = q_bf.flatten(0, 1)
        kwargs.update(
            query_rope=qr_bf.flatten(0, 1),
            input_layout="TND_NTD",
            actual_seq_qlen=list(range(queries, batch * queries + 1, queries)),
            sparse_mode=3,
            atten_mask=torch.ones((2048, 2048), dtype=torch.bool, device=device).triu(
                1
            ),
        )
    return (q, qr, k, kr, qs, ks, table, seq, 512), (q_bf, kv, kv), kwargs


def _ascend_dense_fp32_reference(args):
    """Memory-bounded independent FP32 reference for Ascend dense W8A8 MLA."""
    q, qr, k, kr, qs, ks, table, seq, d = args
    nq = torch.cat((q.float(), qr.float()), dim=-1) * qs
    b, t, h, c = nq.shape
    outs = []
    lses = []
    step = max(1, min(32, 262144 // (64 * table.shape[1])))
    pos = torch.arange(table.shape[1] * 64, device=q.device)
    for start in range(0, b, step):
        part = slice(start, start + step)
        indices = table[part].long().reshape(-1)

        def gather(x):
            return (
                x.index_select(0, indices)
                .reshape(nq[part].shape[0], -1, x.shape[-1])
                .float()
            )

        key = torch.cat((gather(k), gather(kr)), dim=-1) * gather(ks)
        query = nq[part].view(-1, t * h, c)
        logits = (
            torch.bmm(query, key.transpose(1, 2)).view(-1, t, h, len(pos)) * c**-0.5
        )
        end = seq[part, None] - t + 1 + torch.arange(t, device=q.device)[None, :]
        logits.masked_fill_(
            pos[None, None, None, :] >= end[:, :, None, None], -float("inf")
        )
        lses.append(logits.logsumexp(-1).transpose(1, 2).contiguous())
        outs.append(
            torch.bmm(
                logits.softmax(-1).reshape(-1, t * h, len(pos)),
                key[:, :, :d].contiguous(),
            ).view(-1, t, h, d)
        )
        del key, logits
    return torch.cat(outs), torch.cat(lses)


def _assert_ascend_dense_fp32_close(actual, expected, label: str):
    out, lse = actual
    ref_out, ref_lse = expected
    assert out.dtype == torch.bfloat16, f"{label}: expected bfloat16 output"
    assert lse.dtype == torch.float32, f"{label}: expected float32 LSE"
    torch.testing.assert_close(out.float(), ref_out, atol=0.15, rtol=0.01)
    torch.testing.assert_close(lse, ref_lse, atol=2e-4, rtol=1.3e-6)


class AscendDenseMLABenchmark(base.Benchmark):
    def __init__(self):
        import torch_npu

        super().__init__(
            "flash_mla_with_kvcache_w8a8",
            torch_npu.npu_fused_infer_attention_score_v2,
            [torch.bfloat16],
        )
        self.set_gems(flaggems_vllm.flash_mla_with_kvcache_w8a8)

    def set_more_shapes(self):
        # Complete the original dense decode matrix for comprehensive runs.
        return list(
            product(
                (128,), (1, 2), (4096, 8192, 16384), (16, 32, 64, 128), (False, True)
            )
        )

    def get_input_iter(self, dtype):
        torch.manual_seed(0)
        for shape in self.shapes:
            param = TestParam(*shape)
            inputs, self.native_args, self.native_kwargs = ascend_inputs(param, dtype)
            expected = _ascend_dense_fp32_reference(inputs)
            cand_out, cand_lse = self.gems_op(*inputs, causal=True)
            _assert_ascend_dense_fp32_close(
                (cand_out, cand_lse), expected, f"candidate {shape}"
            )
            base_out, base_lse = self.torch_op(*self.native_args, **self.native_kwargs)
            if param.seq_q == 1:
                base_out = base_out.permute(1, 2, 0, 3).contiguous()
                base_lse = base_lse.squeeze(-1).contiguous()
            else:
                base_out = (
                    base_out.transpose(0, 1)
                    .contiguous()
                    .view(param.batch, param.seq_q, param.h_q, 512)
                )
                base_lse = (
                    base_lse.view(param.batch, param.seq_q, param.h_q)
                    .transpose(1, 2)
                    .contiguous()
                )
            try:
                _assert_ascend_dense_fp32_close(
                    (base_out, base_lse), expected, f"baseline {shape}"
                )
            except AssertionError as error:
                raise AssertionError(
                    f"[BASELINE_FAIL] Ascend dense MLA baseline vs FP32 ref: {error}"
                ) from error
            del expected, cand_out, cand_lse, base_out, base_lse
            yield (*inputs, {"causal": True})

    def get_latency(self, op, *args, **kwargs):
        if op is self.torch_op:
            return super().get_latency(op, *self.native_args, **self.native_kwargs)
        return super().get_latency(op, *args, **kwargs)


@pytest.mark.flash_mla_with_kvcache_w8a8
@pytest.mark.skipif(
    not (ASCEND_INT8 or (SUPPORTED and HAS_NATIVE_FLASHMLA))
    and flaggems_vllm.vendor_name != "enflame",
    reason="W8A8 MLA benchmark requires a supported device and its native baseline",
)
def test_flash_mla_with_kvcache_w8a8():
    if ASCEND_INT8:
        AscendDenseMLABenchmark().run()
    else:
        FlashMLAWithKVCacheW8A8Benchmark().run()
