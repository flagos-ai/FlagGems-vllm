# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors

"""Causal paged MLA latency on MetaX, with an eager FP32 reference baseline."""

import math

import pytest
import torch

import flaggems_vllm

from . import base

pytestmark = pytest.mark.skipif(
    flaggems_vllm.vendor_name != "metax", reason="requires a MetaX device"
)


def _dense_reference(
    q,
    kv,
    table,
    pack_requests,
    pack_queries,
    end,
    sm_scale,
    *,
    max_context_len,
    out,
):
    # Shapes below have one request, no invalid block IDs, and no sink.
    position = torch.arange(max_context_len, device=q.device)
    blocks = table[0, position // 64].long()
    keys = kv[blocks, position % 64, 0].float()
    scores = (q.float() @ keys.T) * sm_scale
    scores = scores.masked_fill(position >= end[:, None, None], float("-inf"))
    out[0].copy_(torch.softmax(scores, dim=-1) @ keys[:, :512])
    out[1].copy_(scores.amax(dim=-1))
    out[2].copy_(scores.logsumexp(dim=-1))
    return out


class _PagedCausalPrefillBenchmark(base.Benchmark):
    def set_shapes(self, shape_file_path=None):
        self.shape_desc = "query tokens, context tokens"
        self.shapes = [(4, 64), (127, 257), (128, 512), (512, 1024), (512, 2048)]

    def get_input_iter(self, dtype):
        device = flaggems_vllm.device
        for rows, context in self.shapes:
            blocks = (context + 63) // 64
            packs = (rows + 3) // 4
            q = torch.randn((rows, 8, 576), device=device, dtype=dtype)
            kv = torch.randn((blocks, 64, 1, 576), device=device, dtype=dtype)
            table = torch.arange(blocks - 1, -1, -1, device=device, dtype=torch.int32)[
                None
            ]
            requests = torch.zeros(packs, device=device, dtype=torch.int32)
            queries = torch.arange(packs * 4, device=device, dtype=torch.int32)
            queries = torch.where(queries < rows, queries, -1).view(packs, 4)
            end = torch.arange(
                context - rows + 1, context + 1, device=device, dtype=torch.int32
            )
            out = (
                torch.empty((rows, 8, 512), device=device, dtype=dtype),
                torch.empty((rows, 8), device=device, dtype=torch.float32),
                torch.empty((rows, 8), device=device, dtype=torch.float32),
            )
            yield (
                q,
                kv,
                table,
                requests,
                queries,
                end,
                {
                    "sm_scale": 1 / math.sqrt(576),
                    "max_context_len": context,
                    "out": out,
                },
            )


@pytest.mark.flash_mla_paged_causal_prefill
@torch.inference_mode()
def test_flash_mla_paged_causal_prefill_benchmark():
    _PagedCausalPrefillBenchmark(
        "flash_mla_paged_causal_prefill",
        _dense_reference,
        [torch.bfloat16],
        gems_op=flaggems_vllm.flash_mla_paged_causal_prefill,
    ).run()
