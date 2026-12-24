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

"""Benchmark for FlashMLA-compatible decode tile scheduler metadata."""

import importlib
from dataclasses import dataclass
from typing import Optional

import pytest
import torch

import flaggems_vllm

from . import base


def _native_op():
    """Resolve the native flash_mla metadata op when the backend provides it."""
    vendor = flaggems_vllm.vendor_name
    if vendor == "mthreads":
        candidates = ["mate.flashmla", "flash_mla"]
    elif vendor in ("metax", "hygon"):
        candidates = ["flash_mla", "vllm.v1.attention.ops.flashmla"]
    else:
        candidates = ["vllm.v1.attention.ops.flashmla", "flash_mla"]
    for module_name in candidates:
        try:
            module = importlib.import_module(module_name)
        except Exception:
            continue
        fn = getattr(module, "get_mla_metadata", None)
        if callable(fn):
            return fn
    return None


@dataclass(frozen=True)
class Workload:
    name: str
    batch_size: int
    min_seqlen: int
    max_seqlen: int
    num_heads_per_head_k: int = 128
    num_heads_k: int = 1
    num_heads_q: Optional[int] = None
    is_fp8_kvcache: bool = False
    topk: Optional[int] = None


WORKLOADS = (
    Workload("decode_b1_s1", 1, 1, 1),
    Workload("decode_b1_s4096", 1, 4096, 4096),
    Workload("decode_b1_long", 1, 131072, 131072),
    Workload("decode_b8_s64", 8, 64, 64),
    Workload("decode_b64_mixed", 64, 1, 4096),
    Workload("decode_b128_s2048", 128, 2048, 2048),
    Workload("decode_b256_mixed", 256, 1, 8192),
    Workload("decode_b512_mixed", 512, 1, 4096),
    Workload("decode_b64_h64", 64, 4096, 4096, num_heads_per_head_k=64),
    Workload(
        "decode_b64_h256_k2",
        64,
        2048,
        2048,
        num_heads_per_head_k=256,
        num_heads_k=2,
    ),
    Workload(
        "sparse_topk_b128",
        128,
        4096,
        4096,
        num_heads_q=128,
        is_fp8_kvcache=True,
        topk=2048,
    ),
)


def _build_seqlens(workload, dtype, device):
    if workload.batch_size == 1 or workload.min_seqlen == workload.max_seqlen:
        lengths = [workload.max_seqlen] * workload.batch_size
    else:
        span = workload.max_seqlen - workload.min_seqlen
        lengths = [
            workload.min_seqlen + (index * span) // max(workload.batch_size - 1, 1)
            for index in range(workload.batch_size)
        ]
    return torch.tensor(lengths, dtype=dtype, device=device)


class GetMLAMetadataBenchmark(base.Benchmark):
    DEFAULT_SHAPES = [workload.name for workload in WORKLOADS]
    DEFAULT_SHAPE_DESC = (
        "workload, batch, seqlen range, num_heads_per_head_k, num_heads_k, topk"
    )

    def __init__(self):
        super().__init__(
            op_name="get_mla_metadata",
            torch_op=_native_op(),
            gems_op=flaggems_vllm.get_mla_metadata,
            dtypes=[torch.int32],
        )
        self._workload = None

    def set_shapes(self, shape_file_path=None):
        self.shapes = [workload.name for workload in WORKLOADS]

    def set_more_shapes(self):
        return []

    def get_input_iter(self, dtype):
        for workload in WORKLOADS:
            self._workload = workload
            cache_seqlens = _build_seqlens(workload, dtype, self.device)
            kwargs = {}
            if workload.num_heads_q is not None:
                kwargs["num_heads_q"] = workload.num_heads_q
            if workload.is_fp8_kvcache:
                kwargs["is_fp8_kvcache"] = True
            if workload.topk is not None:
                kwargs["topk"] = workload.topk
            yield (
                cache_seqlens,
                workload.num_heads_per_head_k,
                workload.num_heads_k,
                kwargs,
            )

    def record_shapes(self, *args, **kwargs):
        workload = self._workload
        return (
            torch.Size([workload.batch_size]),
            workload.name,
            workload.min_seqlen,
            workload.max_seqlen,
            workload.num_heads_per_head_k,
            workload.num_heads_k,
            workload.num_heads_q,
            workload.topk,
        )


@pytest.mark.get_mla_metadata
def test_get_mla_metadata_benchmark():
    GetMLAMetadataBenchmark().run()
