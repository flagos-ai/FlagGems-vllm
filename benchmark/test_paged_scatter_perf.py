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

import os
from typing import Generator

import pytest
import torch

import flaggems_vllm

from . import base

ON_ASCEND = flaggems_vllm.vendor_name == "ascend"
ON_ENFLAME = flaggems_vllm.vendor_name == "enflame"
ON_HYGON = flaggems_vllm.vendor_name == "hygon"
if ON_ASCEND:
    torch_npu = pytest.importorskip("torch_npu")

# Production context: GLM-5.3-Flash-W8A8 serving profile (random 16k-in /
# 1k-out @ 4-way concurrency, TP16 + EP16, MTP spec=3).  Shape source:
# kernel_details.csv of the per-rank baseline profiles (aggregated in
# analysis/op_catalog.csv).
# Production: (6220,4,256)x8192/8180 = compressor-state prefill write /
# spec-merge tail (kernel_details); x16 decode step; x56 chunked-prefill tail.
# Stress: doubled pool, full-size MLA KV layout (18660,128,1,512) bf16
# (2.4GB; shrunk variant in the accuracy UT), small decode cache, n=16384
# beyond one block-table generation, MLA layout edges.
SHAPES = (
    # cache_shape, n rows, block_size
    # ---- production shapes (kernel_details) ----
    ((6220, 4, 256), 8192, 4),  # compressor prefill (production)
    ((6220, 4, 256), 8180, 4),  # spec-merge tail
    ((6220, 4, 256), 16, 4),  # decode step
    ((6220, 4, 256), 56, 4),  # chunk tail
    # ---- stress shapes ----
    ((12440, 4, 256), 8192, 4),  # stress: doubled pool
    ((18660, 128, 1, 512), 8192, 128),  # stress: full MLA KV
    ((64, 4, 256), 64, 4),  # stress: small cache
    ((6220, 4, 256), 16384, 4),  # stress: >1 table gen
    ((1166, 128, 1, 512), 512, 128),  # stress: MLA shrunk
    ((32, 128, 1, 512), 56, 128),  # stress: MLA tiny
)


class PagedScatterBenchmark(base.Benchmark):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.shape_desc = "B,N,BS,D" if ON_HYGON else "cache,n,bs"

    def set_shapes(self, shape_file_path=None):
        self.shapes = SHAPES

    def get_input_iter(self, dtype) -> Generator:
        for i, (shape, n, bs) in enumerate(self.shapes):
            torch.manual_seed(1000 + i)
            cache = torch.zeros(shape, dtype=dtype, device=self.device)
            values = torch.randn(n, shape[-1], dtype=dtype, device=self.device)
            total = shape[0] * bs
            slots = (
                torch.randperm(total, device="cpu")[: min(n, total)]
                .to(torch.int64)
                .to(self.device)
            )
            if slots.numel() < n:
                pad = torch.randint(0, total, (n - slots.numel(),), device="cpu")
                slots = torch.cat([slots, pad.to(torch.int64)]).to(self.device)
            slots[torch.randperm(n, device="cpu")[: n // 16].to(self.device)] = -1
            yield cache, slots, values, bs

    def record_shapes(self, cache, slots, values, bs):
        if ON_HYGON:
            return (cache.shape[0], slots.numel(), bs, values.shape[-1])
        return super().record_shapes(cache, slots, values, bs)


def _torch_scatter(cache, slots, values, bs):
    total = cache.shape[0] if bs == 1 else cache.shape[0] * bs
    valid = (slots >= 0) & (slots < total)
    # Select valid rows directly: padding must never race with a real slot zero.
    selected = slots[valid]
    out = cache.clone()
    if bs == 1:
        out[selected] = values[valid].reshape(-1, *cache.shape[1:])
    else:
        out[selected // bs, selected % bs] = values[valid].reshape(-1, *cache.shape[2:])
    return out


def _gems_scatter(cache, slots, values, bs):
    out = cache.clone()
    assert flaggems_vllm.paged_scatter_triton(out, slots, values, bs)
    return out


# On Hygon both sides scatter unique rows in place without cloning the multi-GiB
# paged cache pool on every iteration.
def _torch_scatter_hygon(cache, slots, values, bs):
    if bs == 1:
        valid = (slots >= 0) & (slots < cache.shape[0])
        safe = torch.where(valid, slots, torch.zeros_like(slots))
        row_zero = cache[0].clone()
        sv = torch.where(valid.view(-1, 1), values, row_zero.unsqueeze(0))
        rzm = valid & (slots == 0)
        uz = torch.where(rzm.view(-1, 1), values, torch.zeros_like(values)).sum(dim=0)
        ez = torch.where(rzm.any(), uz, row_zero)
        cache[safe] = sv
        cache[0].copy_(ez)
        return
    vals = values.reshape(values.shape[0], *cache.shape[2:])
    valid = (slots >= 0) & (slots < cache.shape[0] * bs)
    safe = torch.where(valid, slots, torch.zeros_like(slots))
    bids = torch.div(safe, bs, rounding_mode="floor")
    offs = torch.remainder(safe, bs)
    row_mask = valid.view(-1, *([1] * (vals.ndim - 1)))
    row_zero = cache[0, 0].clone()
    sv = torch.where(row_mask, vals, row_zero.unsqueeze(0))
    rzm = valid & (slots == 0)
    uz = torch.where(
        rzm.view(-1, *([1] * (vals.ndim - 1))), vals, torch.zeros_like(vals)
    ).sum(dim=0)
    ez = torch.where(rzm.any(), uz, row_zero)
    cache[bids, offs] = sv
    cache[0, 0].copy_(ez)


def _gems_scatter_hygon(cache, slots, values, bs):
    assert flaggems_vllm.paged_scatter_triton(cache, slots, values, bs)


@pytest.mark.paged_scatter_triton
@pytest.mark.skipif(
    not (ON_ASCEND or ON_ENFLAME or ON_HYGON),
    reason="targets Ascend, Enflame, and Hygon",
)
def test_paged_scatter_perf():
    if ON_HYGON:
        torch_op, gems_op = _torch_scatter_hygon, _gems_scatter_hygon
    else:
        torch_op, gems_op = _torch_scatter, _gems_scatter
    bench = PagedScatterBenchmark(
        op_name="paged_scatter_triton",
        torch_op=torch_op,
        gems_op=gems_op,
        dtypes=[torch.bfloat16],
    )
    if ON_HYGON:
        bench.shape_desc += (
            f" at GET_FLAGGEMS_VERSION={os.environ.get('GET_FLAGGEMS_VERSION', 'v0')}"
        )
    bench.run()
