# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors

"""Causal paged MLA latency on MetaX against dense FP32 and native sparse prefill."""

import math

import pytest
import torch
import triton
import triton.language as tl

import flaggems_vllm

from . import base

pytestmark = pytest.mark.skipif(
    flaggems_vllm.vendor_name != "metax" and flaggems_vllm.vendor_name != "enflame",
    reason="requires a MetaX device",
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


@triton.jit
def _causal_physical_indices(table, end, indices, WIDTH: tl.constexpr):
    row = tl.program_id(0)
    position = tl.arange(0, WIDTH)
    visible = position < tl.load(end + row)
    page = tl.load(table + position // 64, mask=visible, other=0)
    slot = 64 * page + position % 64
    tl.store(indices + row * WIDTH + position, tl.where(visible, slot, -1))


def _native_to_natural(actual, expected):
    # The vendor wrapper documents base-2 LSE. Check each statistic's units.
    tolerance = {"atol": 3e-4, "rtol": 6e-3}
    try:
        torch.testing.assert_close(actual, expected, **tolerance)
        return 1.0
    except AssertionError:
        torch.testing.assert_close(actual * math.log(2), expected, **tolerance)
        return math.log(2)


class _NativePagedCausalPrefillBenchmark(_PagedCausalPrefillBenchmark):
    def __init__(self, native):
        self.native = native
        self.stat_factors = None
        super().__init__(
            "flash_mla_paged_causal_prefill_native_sparse",
            self.native_reference,
            [torch.bfloat16],
            gems_op=flaggems_vllm.flash_mla_paged_causal_prefill,
        )

    def get_input_iter(self, dtype):
        for inputs in super().get_input_iter(dtype):
            q, kv, table, _, _, end, options = inputs
            rows = q.shape[0]
            # Keep the 2048-wide index ABI of the production sparse path.
            # topk_length is the causal end, so tails do not contribute.
            self.indices = torch.empty(
                (rows, 1, 2048), dtype=torch.int32, device=q.device
            )
            self.padded_q = torch.zeros((rows, 64, 576), dtype=q.dtype, device=q.device)
            if self.stat_factors is None:
                dense = _dense_reference(*inputs[:-1], **options)
                value, maximum, lse = self.run_native(
                    q, kv, table, end, options["sm_scale"]
                )
                torch.testing.assert_close(value, dense[0], atol=3e-3, rtol=6e-3)
                self.stat_factors = (
                    _native_to_natural(maximum, dense[1]),
                    _native_to_natural(lse, dense[2]),
                )
                print(
                    f"Native sparse preflight passed; statistics factors={self.stat_factors}"
                )
            yield inputs

    def run_native(self, q, kv, table, end, sm_scale):
        # This benchmark is one request with a permuted page table. Rebuild
        # physical slots from the live page table and causal ends each replay.
        _causal_physical_indices[(q.shape[0],)](
            table, end, self.indices, self.indices.shape[-1], num_warps=4
        )
        self.padded_q[:, :8].copy_(q)
        value, maximum, lse = self.native(
            self.padded_q,
            kv.view(-1, 1, 576),
            self.indices,
            sm_scale,
            topk_length=end,
        )
        return value[:, :8], maximum[:, :8], lse[:, :8]

    def native_reference(
        self,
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
        value, maximum, lse = self.run_native(q, kv, table, end, sm_scale)
        out[0].copy_(value)
        for statistic, destination, factor in zip(
            (maximum, lse), out[1:], self.stat_factors
        ):
            if factor == 1.0:
                destination.copy_(statistic)
            else:
                torch.mul(statistic, factor, out=destination)
        return out


@pytest.mark.flash_mla_paged_causal_prefill
@torch.inference_mode()
def test_flash_mla_paged_causal_prefill_native_benchmark():
    if not torch.cuda.is_available() or (
        "c550" not in torch.cuda.get_device_name(flaggems_vllm.device).lower()
    ):
        pytest.skip("MetaX C550 required")
    native = pytest.importorskip("flash_mla.flash_mla_interface")
    _NativePagedCausalPrefillBenchmark(native.flash_mla_sparse_fwd).run()
