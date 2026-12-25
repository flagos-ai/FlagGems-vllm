# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors

from itertools import accumulate

import pytest
import torch

import flaggems_vllm

from . import base


def _window_positions(prefix, start, count):
    positions = torch.arange(start, start + count, device=prefix.device)
    requests = torch.searchsorted(prefix[1:], positions, right=True)
    return requests, positions - prefix[requests]


def _pad_to_page(keys, pad_to_block):
    if pad_to_block:
        rounded = (keys.shape[0] + 63) // 64 * 64
        if rounded != keys.shape[0]:
            padded = keys.new_zeros((rounded, keys.shape[1]))
            padded[: keys.shape[0]].copy_(keys)
            keys = padded
    return keys


def _framework_window(cache, table, prefix, count, *, start, pad_to_block):
    # Same search, page mapping, gather and optional padding as the HY4
    # framework's Torch window. The final no-copy reshape is omitted.
    requests, offsets = _window_positions(prefix, start, count)
    physical = table[requests, offsets // 64].long()
    keys = cache[physical, offsets % 64, 0]
    return _pad_to_page(keys, pad_to_block)


def _rectangular_then_pack(cache, table, prefix, count, *, start, pad_to_block):
    blocks = flaggems_vllm.paged_kv_block_gather(cache.squeeze(2), table)
    requests, offsets = _window_positions(prefix, start, count)
    keys = blocks[requests, offsets // 64, offsets % 64]
    return _pad_to_page(keys, pad_to_block)


class PackedGatherBenchmark(base.Benchmark):
    def __init__(self, baseline_name, baseline):
        super().__init__(
            "paged_kv_block_gather_packed",
            baseline,
            [torch.bfloat16],
            gems_op=flaggems_vllm.paged_kv_block_gather_packed,
        )
        self.baseline_name = baseline_name

    def set_shapes(self, shape_file_path=None):
        self.shape_desc = "request lengths, packed window start, packed window size"
        self.shapes = [
            ((3073, 65, 0, 227), 0, 3365),
            ((5350, 119, 819, 0, 73), 61, 6000),
            ((35143, 32258, 33, 647), 0, 66560),
            ((35143, 32258, 33, 647), 66560, 1521),
        ]

    def get_input_iter(self, dtype):
        device = flaggems_vllm.device
        for lengths, start, count in self.shapes:
            max_blocks = (max(lengths) + 63) // 64
            pages = sum((length + 63) // 64 for length in lengths)
            cache = torch.randn((pages, 64, 1, 128), dtype=dtype, device=device)
            table = torch.randint(
                pages, (len(lengths), max_blocks), dtype=torch.int32, device=device
            )
            prefix = torch.tensor(
                [0, *accumulate(lengths)], dtype=torch.int32, device=device
            )
            yield cache, table, prefix, count, {"start": start, "pad_to_block": True}

    def record_shapes(self, *args, **kwargs):
        return {
            "baseline": self.baseline_name,
            "inputs": super().record_shapes(*args, **kwargs),
        }


@pytest.mark.paged_kv_block_gather_packed
@pytest.mark.skipif(
    flaggems_vllm.vendor_name != "metax" and flaggems_vllm.vendor_name != "enflame",
    reason="requires MetaX",
)
@pytest.mark.parametrize(
    "baseline_name,baseline",
    [
        ("framework_torch_window", _framework_window),
        ("rectangular_gather_then_pack", _rectangular_then_pack),
    ],
)
@torch.inference_mode()
def test_paged_kv_block_gather_packed_benchmark(baseline_name, baseline):
    PackedGatherBenchmark(baseline_name, baseline).run()
