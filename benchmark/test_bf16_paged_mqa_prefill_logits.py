# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors

import pytest
import torch

import flaggems_vllm

from . import base


class Bf16PagedMqaPrefillBenchmark(base.Benchmark):
    def __init__(self):
        super().__init__(
            "bf16_paged_mqa_prefill_logits",
            self.pad_and_mask,
            [torch.bfloat16],
            gems_op=flaggems_vllm.bf16_paged_mqa_prefill_logits,
        )

    def set_shapes(self, shape_file_path=None):
        self.shape_desc = "query rows, context bound, window width"
        self.shapes = [
            (128, 256, 256),
            (512, 2048, 2048),
            (256, 8192, 768),
            (256, 16384, 1024),
            (256, 66560, 2048),
        ]

    def record_shapes(self, *args, **kwargs):
        return args[0].shape[0], args[-1], self.window_width

    def get_input_iter(self, dtype):
        device = flaggems_vllm.device
        rng = torch.Generator(device).manual_seed(663)
        for rows, width, window in self.shapes:
            self.window_width = window
            pages = (width + 63) // 64
            q = torch.randn(
                (rows, 1, 32, 128), dtype=dtype, device=device, generator=rng
            )
            kv = torch.randn(
                (pages, 64, 1, 128), dtype=dtype, device=device, generator=rng
            )
            weights = torch.randn(
                (rows, 32), dtype=torch.float32, device=device, generator=rng
            )
            table = torch.randperm(
                pages, dtype=torch.int32, device=device, generator=rng
            )
            table = table.unsqueeze(0).expand(rows, -1)
            start = torch.arange(rows, dtype=torch.int32, device=device) % 4
            start = (start * (width - window) // 3).unsqueeze(1)
            end = start + window
            self.columns = torch.arange(width, dtype=torch.int32, device=device)
            yield q, kv, weights, start, end, table, width

    def pad_and_mask(self, q, kv, weights, start, end, table, width):
        logits = flaggems_vllm.bf16_paged_mqa_logits(
            q,
            kv,
            weights,
            end,
            table,
            None,
            width,
            clean_logits=True,
        )
        return logits.masked_fill_(self.columns.unsqueeze(0) < start, -torch.inf)


@pytest.mark.bf16_paged_mqa_prefill_logits
@pytest.mark.skipif(
    (flaggems_vllm.vendor_name != "metax" and flaggems_vllm.vendor_name != "enflame")
    or not torch.cuda.is_available(),
    reason="MetaX C550 required",
)
@torch.inference_mode()
def test_bf16_paged_mqa_prefill_logits_benchmark():
    if (
        flaggems_vllm.vendor_name != "enflame"
        and "c550" not in torch.cuda.get_device_name(flaggems_vllm.device).lower()
    ):
        pytest.skip("MetaX C550 required")
    Bf16PagedMqaPrefillBenchmark().run()
