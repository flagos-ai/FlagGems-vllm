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

import dataclasses
import math
import random
from typing import Optional

import pytest
import torch

import flaggems_vllm
from flaggems_vllm.testing.flash_mla import (
    generate_model1_fp8_kv_cache,
    generate_v32_fp8_kv_cache,
    native_api,
    prepare_native,
)

from . import base, consts
from .conftest import Config

try:
    native_api()
    HAS_CUDA_FLASHMLA = True
except ImportError:
    HAS_CUDA_FLASHMLA = False

from flaggems_vllm.ops.flash_mla_with_kvcache import (
    get_mla_metadata as triton_get_mla_metadata,
)

# Match the functional tests and the public backend dispatch.
triton_flash_mla = flaggems_vllm.flash_mla_with_kvcache


@dataclasses.dataclass
class TestParam:
    __test__ = False

    batch: int
    topk: int = 0
    seqlen: int = 0
    h_q: int = 128
    h_kv: int = 1
    d_qk: int = 576
    d_v: int = 512
    page_block_size: int = 64
    num_pages: Optional[int] = None
    is_fp8: bool = True
    have_attn_sink: bool = False
    have_topk_length: bool = False
    extra_topk: int = 0
    extra_page_block_size: int = 64
    extra_num_pages: Optional[int] = None
    use_out: bool = False
    causal: bool = True
    dtype: torch.dtype = torch.bfloat16
    device: torch.device = flaggems_vllm.device


_counter = 0


def _init_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)


def _cuda_wrapper(q, k_cache, block_table, cache_seqlens, head_dim_v, **kwargs):
    return prepare_native(
        q, k_cache, block_table, cache_seqlens, head_dim_v, **kwargs
    )()


def _triton_wrapper(q, k_cache, block_table, cache_seqlens, head_dim_v, **kwargs):
    meta, _ = triton_get_mla_metadata()
    return triton_flash_mla(
        q, k_cache, block_table, cache_seqlens, head_dim_v, meta, **kwargs
    )


class FlashMLAWithKVCacheBenchmark(base.Benchmark):
    def __init__(self):
        super().__init__(
            "flash_mla_with_kvcache",
            _cuda_wrapper,
            [torch.bfloat16],
        )
        self.set_gems(_triton_wrapper)

    def get_latency(self, op, *args, **kwargs):
        if op is _cuda_wrapper:
            prepared = prepare_native(*args, **kwargs)
        elif op is _triton_wrapper:
            meta, _ = triton_get_mla_metadata()
            prepared = lambda: triton_flash_mla(*args, meta, **kwargs)
        else:
            return super().get_latency(op, *args, **kwargs)
        return super().get_latency(lambda *a, **kw: prepared(), *args, **kwargs)

    def set_shapes(self, shape_file_path=None):
        self.shapes = []

    def get_input_iter(self, dtype):
        _ = dtype
        for param in self.get_performance_test_params():
            yield from self.make_input(param)

    @staticmethod
    def get_performance_test_params():
        if (
            flaggems_vllm.vendor_name in ("mthreads", "metax", "hygon")
            and Config.bench_level == consts.BenchLevel.CORE
        ):
            # FlagOSTune f24bc0f3: 20 V32 shapes tie at 11,232 calls each;
            # select the first ten by batch size. Comprehensive retains both layouts.
            return [
                TestParam(
                    batch=batch,
                    topk=2048,
                    h_q=64,
                    num_pages=512,
                    have_attn_sink=True,
                    use_out=True,
                )
                for batch in (1, 2, 4, 8, 12, 16, 24, 32, 40, 48)
            ]
        cases = (
            # V32 sparse FP8 decode (d_qk=576, 656-byte cache): GLM-5.2 decodes
            # with 64 heads, topk 2048 and 64-token pages, over a batch sweep
            # that crosses the partition counts the backends schedule with; the
            # rest vary topk, page size and head count.
            [
                TestParam(
                    batch=batch,
                    topk=2048,
                    h_q=64,
                    d_qk=576,
                    is_fp8=True,
                    have_attn_sink=True,
                    use_out=True,
                )
                for batch in [1, 2, 8, 16, 20, 21, 32, 64, 80, 128]
            ]
            + [
                TestParam(
                    batch=64,
                    topk=topk,
                    h_q=64,
                    d_qk=576,
                    is_fp8=True,
                    have_attn_sink=True,
                    use_out=True,
                )
                for topk in [128, 512, 1024, 4096]
            ]
            + [
                TestParam(
                    batch=128,
                    topk=topk,
                    h_q=128,
                    d_qk=576,
                    is_fp8=True,
                    have_attn_sink=True,
                    use_out=True,
                )
                for topk in [512, 2048]
            ]
            + [
                TestParam(
                    batch=batch,
                    topk=2048,
                    h_q=64,
                    d_qk=576,
                    page_block_size=page_block_size,
                    is_fp8=True,
                    have_attn_sink=True,
                    use_out=True,
                )
                for batch, page_block_size in [(16, 16), (16, 2), (64, 16), (64, 2)]
            ]
            # MODEL1 sparse FP8 decode (log-like d_qk=512, 584-byte cache):
            # DeepSeek-V4 decodes with 64 heads, topk 128 and dynamic lengths,
            # either alone or with an extra cache of 512 tokens in 64-token
            # pages or 8192 in pages of 2.
            + [
                TestParam(
                    batch=batch,
                    topk=128,
                    h_q=64,
                    d_qk=512,
                    num_pages=512,
                    is_fp8=True,
                    have_attn_sink=True,
                    have_topk_length=True,
                    use_out=True,
                    extra_topk=extra_topk,
                    extra_page_block_size=extra_page_block_size,
                    extra_num_pages=512,
                )
                for extra_topk, extra_page_block_size in [(0, 64), (512, 64), (8192, 2)]
                for batch in [1, 8, 32, 128, 512]
            ]
            + [
                TestParam(
                    batch=128,
                    topk=topk,
                    h_q=64,
                    d_qk=512,
                    num_pages=512,
                    is_fp8=True,
                    have_attn_sink=True,
                    have_topk_length=True,
                    use_out=True,
                )
                for topk in [512, 1024]
            ]
            + [
                TestParam(
                    batch=batch,
                    topk=128,
                    h_q=64,
                    d_qk=512,
                    num_pages=512,
                    is_fp8=True,
                    have_attn_sink=True,
                    have_topk_length=True,
                    use_out=True,
                )
                for batch in [20, 21]
            ]
            + [
                TestParam(
                    batch=256,
                    topk=128,
                    h_q=128,
                    d_qk=512,
                    num_pages=512,
                    is_fp8=True,
                    have_attn_sink=True,
                    have_topk_length=True,
                    use_out=True,
                )
            ]
            # Dense BF16 decode: seq_q=1 only.
            + [
                TestParam(
                    batch=128,
                    topk=0,
                    seqlen=seqlen,
                    h_q=128,
                    d_qk=576,
                    is_fp8=False,
                )
                for seqlen in [256, 512, 1024, 2048, 4096]
            ]
        )
        return cases

    @staticmethod
    def make_input(param: TestParam):
        global _counter
        _init_seed(_counter)
        _counter += 1

        batch = param.batch
        h_q = param.h_q
        h_kv = param.h_kv
        d_qk = param.d_qk
        d_v = param.d_v
        page_block_size = param.page_block_size
        dtype = param.dtype
        device = param.device

        q = torch.randn(batch, 1, h_q, d_qk, dtype=dtype, device=device) / 10
        kwargs = {}

        if param.topk > 0:
            topk = param.topk
            num_pages = param.num_pages or (math.ceil(topk / page_block_size) + 4)
            if d_qk == 576:
                k_cache = generate_v32_fp8_kv_cache(
                    num_pages, page_block_size, h_kv, device=device
                )
            elif d_qk == 512:
                k_cache = generate_model1_fp8_kv_cache(
                    num_pages, page_block_size, h_kv, device=device
                )
            else:
                raise ValueError(f"Unsupported sparse d_qk: {d_qk}")

            total_tokens = num_pages * page_block_size
            indices = torch.randint(
                0, total_tokens, (batch, 1, topk), dtype=torch.int32, device=device
            )

            kwargs["is_fp8_kvcache"] = True
            kwargs["indices"] = indices

            if param.have_attn_sink:
                attn_sink = torch.randn(h_q, dtype=torch.float32, device=device)
                mask = torch.randn(h_q, dtype=torch.float32, device=device)
                attn_sink[mask < -0.5] = float("-inf")
                attn_sink[mask > 0.5] = float("+inf")
                kwargs["attn_sink"] = attn_sink

            if param.have_topk_length:
                kwargs["topk_length"] = torch.randint(
                    1, topk + 1, (batch,), dtype=torch.int32, device=device
                )

            if param.extra_topk > 0:
                extra_num_pages = param.extra_num_pages or (
                    math.ceil(param.extra_topk / param.extra_page_block_size) + 4
                )
                extra_k_cache = generate_model1_fp8_kv_cache(
                    extra_num_pages,
                    param.extra_page_block_size,
                    h_kv,
                    device=device,
                )
                extra_indices = torch.randint(
                    0,
                    extra_num_pages * param.extra_page_block_size,
                    (batch, 1, param.extra_topk),
                    dtype=torch.int32,
                    device=device,
                )
                kwargs["extra_k_cache"] = extra_k_cache
                kwargs["extra_indices_in_kvcache"] = extra_indices
                kwargs["extra_topk_length"] = torch.randint(
                    1,
                    param.extra_topk + 1,
                    (batch,),
                    dtype=torch.int32,
                    device=device,
                )

            if param.use_out:
                kwargs["out"] = torch.empty(
                    batch, 1, h_q, d_v, dtype=dtype, device=device
                )

            block_table = None
            cache_seqlens = None
        else:
            seqlen = param.seqlen
            max_pages_per_seq = math.ceil(seqlen / page_block_size) + 4
            total_pages = batch * max_pages_per_seq
            k_cache = (
                torch.randn(
                    total_pages, page_block_size, h_kv, d_qk, dtype=dtype, device=device
                )
                * 0.1
            )
            block_table = torch.arange(
                total_pages, dtype=torch.int32, device=device
            ).view(batch, max_pages_per_seq)
            cache_seqlens = torch.full(
                (batch,), seqlen, dtype=torch.int32, device=device
            )
            cache_seqlens[0] = max(seqlen // 2, 1)
            if batch > 1:
                cache_seqlens[-1] = min(
                    seqlen + page_block_size, total_pages * page_block_size
                )
            kwargs["causal"] = param.causal

        yield (q, k_cache, block_table, cache_seqlens, d_v, kwargs)


@pytest.mark.flash_mla_with_kvcache
@pytest.mark.skipif(not HAS_CUDA_FLASHMLA, reason="vLLM FlashMLA not installed")
def test_flash_mla_with_kvcache():
    bench = FlashMLAWithKVCacheBenchmark()
    bench.run()
