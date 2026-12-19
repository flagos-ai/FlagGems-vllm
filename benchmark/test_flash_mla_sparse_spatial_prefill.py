# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors

import pytest
import torch

import flaggems_vllm
from flaggems_vllm.ops.deepseek_v4_attention_compute_global_topk_indices_and_lens import (
    compute_global_topk_indices_and_lens,
)

from . import base


class SpatialSparsePrefillBenchmark(base.Benchmark):
    def __init__(self, native):
        self.native = native
        super().__init__(
            "flash_mla_sparse_spatial_prefill",
            self.native_prefill,
            [torch.bfloat16],
            gems_op=flaggems_vllm.flash_mla_sparse_spatial_prefill,
        )

    def set_shapes(self, shape_file_path=None):
        self.shape_desc = "query rows, context bound, index pattern"
        self.shapes = [
            (512, 2560, "near"),
            (512, 3072, "near"),
            (2048, 3584, "spread"),
            (2048, 4096, "near"),
            (2048, 4096, "spread"),
        ]

    def record_shapes(self, *args, **kwargs):
        return args[0].shape[0], kwargs["context_bound"], self.index_pattern

    def get_input_iter(self, dtype):
        device = flaggems_vllm.device
        rng = torch.Generator(device).manual_seed(933)
        for rows, width, pattern in self.shapes:
            self.index_pattern = pattern
            pages = width // 64
            packs = rows // 4
            wave = min(packs, 8 * 1024**2 // (32 * width))
            q = torch.randn((rows, 8, 576), device=device, dtype=dtype, generator=rng)
            cache = torch.randn(
                (pages, 64, 576), device=device, dtype=dtype, generator=rng
            )
            table = torch.stack(
                [
                    torch.randperm(
                        pages, dtype=torch.int32, device=device, generator=rng
                    ),
                    torch.randperm(
                        pages, dtype=torch.int32, device=device, generator=rng
                    ),
                ]
            )
            requests = torch.arange(packs, dtype=torch.int32, device=device) % 2
            queries = torch.arange(rows, dtype=torch.int32, device=device).view(
                packs, 4
            )
            if pattern == "spread":
                indices = torch.randint(
                    0,
                    width,
                    (rows, 2048),
                    device=device,
                    dtype=torch.int32,
                    generator=rng,
                )
            else:
                starts = (torch.arange(packs, device=device, dtype=torch.int32) * 7) % (
                    width - 2048
                )
                starts = starts.repeat_interleave(4)
                indices = starts[:, None] + torch.arange(
                    2048, dtype=torch.int32, device=device
                )
            sink = torch.randn(8, device=device, generator=rng)
            output = torch.empty((rows, 8, 512), dtype=dtype, device=device)
            maximum = torch.empty((rows, 8), dtype=torch.float32, device=device)
            out = output, maximum, torch.empty_like(maximum)
            workspace = (
                torch.empty((wave * (width // 32),), dtype=torch.int32, device=device),
                torch.empty((wave * 4 * width,), dtype=torch.int32, device=device),
                torch.empty((wave * 32 * width,), dtype=torch.float32, device=device),
            )
            self.padded_q = torch.zeros((rows, 64, 576), dtype=dtype, device=device)
            self.padded_sink = torch.full(
                (64,), -torch.inf, dtype=torch.float32, device=device
            )
            self.query_requests = requests.repeat_interleave(4)
            self.valid_requests = torch.ones_like(self.query_requests)
            yield (
                q,
                cache,
                table,
                requests,
                queries,
                indices,
                0.0625,
                sink,
                {"context_bound": width, "out": out, "workspace": workspace},
            )

    def native_prefill(
        self,
        q,
        cache,
        table,
        requests,
        queries,
        indices,
        sm_scale,
        attn_sink,
        *,
        context_bound,
        out,
        workspace,
    ):
        # Benchmark indices all address valid pages, so use the standard vLLM mapping.
        slots, lengths = compute_global_topk_indices_and_lens(
            indices, self.query_requests, table, 64, self.valid_requests
        )
        self.padded_q[:, :8].copy_(q)
        self.padded_sink[:8].copy_(attn_sink)
        y, high, lse = self.native(
            self.padded_q,
            cache.view(-1, 1, 576),
            slots.view(q.shape[0], 1, 2048),
            sm_scale,
            attn_sink=self.padded_sink,
            topk_length=lengths,
        )
        # Native latency includes copying all three H8 slices into the caller's
        # buffers. The spatial kernel writes those buffers directly.
        out[0].copy_(y[:, :8])
        out[1].copy_(high[:, :8])
        out[2].copy_(lse[:, :8])
        return out


@pytest.mark.flash_mla_sparse_spatial_prefill
@pytest.mark.skipif(
    flaggems_vllm.vendor_name != "metax" or not torch.cuda.is_available(),
    reason="MetaX C550 required",
)
@torch.inference_mode()
def test_flash_mla_sparse_spatial_prefill_benchmark():
    device = flaggems_vllm.device
    if "c550" not in torch.cuda.get_device_name(device).lower():
        pytest.skip("MetaX C550 required")
    native = pytest.importorskip("flash_mla.flash_mla_interface")
    SpatialSparsePrefillBenchmark(native.flash_mla_sparse_fwd).run()
