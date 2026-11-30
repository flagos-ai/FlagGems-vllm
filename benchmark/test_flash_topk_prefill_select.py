# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors

"""Compare selectors on identical, precomputed request-local FP32 scores."""

import pytest
import torch

import flaggems_vllm as gems

from . import base


@pytest.mark.skipif(
    gems.vendor_name != "nvidia"
    or not torch.cuda.is_available()
    or torch.cuda.get_device_capability() != (9, 0),
    reason="requires NVIDIA SM90",
)
@pytest.mark.flash_topk_prefill_select
def test_flash_topk_prefill_select():
    pytest.importorskip("vllm")
    from vllm import _custom_ops

    def native(scores, lengths, starts, out, scratch):
        _custom_ops.top_k_per_row_prefill(
            scores, starts, lengths, out, scores.shape[0], *scores.stride(), 2048
        )

    def candidate(scores, lengths, starts, out, scratch):
        gems.flash_topk_prefill_select(scores, lengths, out, workspace=scratch)

    _FlashTopKPrefillSelectBenchmark(
        op_name="flash_topk_prefill_select",
        torch_op=native,
        gems_op=candidate,
        dtypes=[torch.float32],
    ).run()


class _FlashTopKPrefillSelectBenchmark(base.Benchmark):
    def set_shapes(self, shape_file_path=None):
        self.shapes = [
            (8, 2051),
            (8, 4096),
            (33, 4097),
            (128, 4096),
            (16, 8192),
            (8, 16384),
            (32, 16384),
            (128, 16384),
            (32, 16385),
            (16, 32769),
            (9, 65536),
            (32, 65536),
        ]

    def get_input_iter(self, dtype):
        gen = torch.Generator(device=self.device).manual_seed(284)
        for rows, width in self.shapes:
            scores = torch.randn(
                (rows, width), device=self.device, dtype=dtype, generator=gen
            )
            lengths = torch.arange(rows, dtype=torch.int32, device=self.device)
            lengths = (width - lengths.remainder(7)).clamp_min_(0)
            starts = torch.zeros_like(lengths)
            out = torch.empty((rows, 2048), dtype=torch.int32, device=self.device)
            scratch = tuple(
                torch.empty(shape, dtype=dt, device=self.device)
                for shape, dt in gems.flash_topk_prefill_selector_workspace_specs(
                    rows, width
                )
            )
            yield scores, lengths, starts, out, scratch
