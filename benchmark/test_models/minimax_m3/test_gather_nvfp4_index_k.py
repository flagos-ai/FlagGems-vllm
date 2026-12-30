# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Compare against vLLM's native gather. Set VLLM_SOURCE_DIR for a checkout."""

import importlib.util
import os
from pathlib import Path

import pytest
import torch

from benchmark import base
from flaggems_vllm.models.minimax_m3 import gather_nvfp4_index_k_fp8


def _vllm_reference():
    name = "vllm.models.minimax_m3.nvidia.ops.gather_nvfp4_index_k"
    root = os.environ.get("VLLM_SOURCE_DIR")
    if not root:
        return pytest.importorskip(name).minimax_m3_gather_nvfp4_index_k_fp8
    path = Path(root).joinpath(*name.split(".")).with_suffix(".py")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.minimax_m3_gather_nvfp4_index_k_fp8


class GatherBenchmark(base.GenericBenchmark):
    def set_shapes(self, shape_file_path=None):
        # Requests, maximum pages per request. The three-request case is ragged.
        self.shapes = [(1, 1), (3, 12), (1, 128), (8, 64), (32, 128)]


def _inputs(shape, dtype, device):
    requests, width = shape
    blocks = requests * width
    cache = torch.randint(256, (blocks, 9216), device=device, dtype=torch.uint8)
    cache[:, 8192:] = torch.randint(
        127, (blocks, 1024), device=device, dtype=torch.uint8
    )
    table = torch.randperm(blocks, dtype=torch.int32, device=device).view(shape)
    counts = [5, 0, 12] if requests == 3 else [width] * requests
    pages = torch.tensor(counts, device=device, dtype=torch.int32)
    offsets = torch.cumsum(pages, 0, dtype=torch.int32) - pages
    out = torch.empty((sum(counts), 128, 128), dtype=dtype, device=device)
    yield cache.view(blocks, 128, 72), table, pages, offsets, width, out


@pytest.mark.gather_nvfp4_index_k_fp8
def test_gather_nvfp4_index_k_fp8():
    GatherBenchmark(
        op_name="gather_nvfp4_index_k_fp8",
        input_fn=_inputs,
        torch_op=_vllm_reference(),
        gems_op=gather_nvfp4_index_k_fp8,
        dtypes=[torch.float8_e4m3fn],
    ).run()
