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

"""Benchmark select_candidate_blocks_cooperative against the native op."""

import functools

import pytest
import torch

import flaggems_vllm

from . import base

RADIX_TOPK_WORKSPACE_SIZE = 1024 * 1024

_VENDOR = flaggems_vllm.vendor_name

# Only import the vLLM native implementation on NVIDIA. On vendor builds that
# ship vLLM, importing it would otherwise treat vLLM's CUDA op as the in-machine
# native baseline and compare against the wrong target.
if _VENDOR == "nvidia":
    try:
        from vllm.models.deepseek_v41.nvidia.specialized_decode.attention.candidate_topk import (  # noqa: E501
            select_candidate_blocks_cooperative as _vllm_native_op,
        )
    except Exception:
        _vllm_native_op = None
else:
    _vllm_native_op = None


# (rows, seq_len, width, block_size, k). width is the CUDA-graph-static padded
# row (max_model_len-wide logits); seq_len is the live decode length.
# DeepSeek-V4.1 decode: candidate_block_size=8, candidate_topk_blocks=2048,
# 1M context -> 131072 blocks; at most 64 rows per rank.
_W = 131072 * 8
_SHAPES = [
    (1, 4096, _W, 8, 2048),
    (1, 131072, _W, 8, 2048),
    (1, _W, _W, 8, 2048),
    (4, 32768, _W, 8, 2048),
    (4, _W, _W, 8, 2048),
    (14, 262144, _W, 8, 2048),
    (16, 65536, _W, 8, 2048),
    (32, 131072, _W, 8, 2048),
    (64, 16384, _W, 8, 2048),
    (64, 524288, _W, 8, 2048),
    (16, 131072, _W, 8, 512),
    (16, 131072, _W, 8, 1024),
]


def _input_fn(shape, dtype, device):
    rows, seq_len, width, block_size, k = shape
    logits = torch.randn(rows, width, dtype=dtype, device=device)
    row_ends = torch.full((rows,), seq_len, dtype=torch.int32, device=device)
    out = torch.empty((rows, k), dtype=torch.int32, device=device)
    yield logits, row_ends, block_size, out


@functools.lru_cache(maxsize=1)
def _vllm_workspace_ready():
    """vLLM fetches its top-k scratch from the global workspace manager."""
    try:
        from vllm.v1.worker import workspace as ws

        ws.current_workspace_manager()
        return True
    except Exception:
        return False


def _vllm_op(logits, row_ends, block_size, out):
    _vllm_native_op(logits, row_ends, block_size, out)
    return out


_GEMS_WS = {}


def _gems_op(logits, row_ends, block_size, out):
    ws = _GEMS_WS.get(logits.device)
    if ws is None:
        ws = torch.empty(
            RADIX_TOPK_WORKSPACE_SIZE, dtype=torch.uint8, device=logits.device
        )
        _GEMS_WS[logits.device] = ws
    flaggems_vllm.select_candidate_blocks_cooperative(
        logits, row_ends, block_size, out, workspace=ws
    )
    return out


def _get_baseline_op():
    if (
        _VENDOR == "nvidia"
        and callable(_vllm_native_op)
        and _vllm_workspace_ready()
    ):
        return _vllm_op
    # No vendor-native implementation on this build: return None so the
    # benchmark falls back to the H800-scaled baseline (base_data), never torch.
    return None


class SelectCandidateBlocksBenchmark(base.GenericBenchmarkExcluse1D):
    DEFAULT_SHAPE_DESC = "rows, seq_len, width, block_size, k"

    def init_user_config(self):
        super().init_user_config()
        if self.torch_op is None:
            self.to_bench_metrics = [
                m for m in self.to_bench_metrics if m not in ("latency_base", "speedup")
            ]

    def set_shapes(self, shape_file_path=None):
        _ = shape_file_path
        self.shapes = list(_SHAPES)


@pytest.mark.select_candidate_blocks_cooperative
def test_select_candidate_blocks_cooperative():
    bench = SelectCandidateBlocksBenchmark(
        input_fn=_input_fn,
        op_name="select_candidate_blocks_cooperative",
        torch_op=_get_baseline_op(),
        gems_op=_gems_op,
        dtypes=[torch.float32],
    )
    bench.run()
