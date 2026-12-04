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

from dataclasses import dataclass

import pytest
import torch

import flaggems_vllm

from . import base

try:
    if flaggems_vllm.vendor_name == "hygon":
        from vllm.models.qwen4_exp.amd.ops.qsa import (
            qsa_compress_groups_with_ratio as vendor_qsa,
        )
    elif flaggems_vllm.vendor_name == "ascend":
        from vllm_ascend.ops.triton.qwen4_exp.qsa import (
            qsa_compress_groups_with_ratio as vendor_qsa,
        )
    else:
        from vllm.models.qwen4_exp.nvidia.ops.qsa import (
            qsa_compress_groups_with_ratio as vendor_qsa,
        )

    _HAS_VENDOR = True
    _VENDOR_ERROR = ""
except ImportError as exc:
    vendor_qsa = None
    _HAS_VENDOR = False
    _VENDOR_ERROR = f"{type(exc).__name__}: {exc}"


@dataclass(frozen=True)
class QsaCompressGroupsScenario:
    name: str
    query_lens: tuple[int, ...]
    history_lens: tuple[int, ...]
    state_size: int = 4
    state_blocks: int = 2712
    use_rope: bool = True
    head_dim: int = 128
    compress_ratio: int = 4

    @property
    def rows(self):
        return sum(self.query_lens)


def _model_scenario(rows, num_requests, state_blocks=2587):
    base, extra = divmod(rows, num_requests)
    query_lens = tuple(
        base + (1 if index < extra else 0) for index in range(num_requests)
    )
    return QsaCompressGroupsScenario(
        name=f"model_t{rows}_r{num_requests}",
        query_lens=query_lens,
        history_lens=(0,) * num_requests,
        state_blocks=state_blocks,
    )


# Qwen3.8-Flash-Next-FP8-p32768d1024 shapes as (rows, requests). Per-request
# query/history lengths are not specified, so rows is split evenly across
# requests and history is set to zero.
_MODEL_SHAPES = (
    (16384, 8),
    (162, 64),
    (16384, 6),
    (16384, 7),
    (208, 64),
    (231, 64),
    (16384, 1),
    (16384, 2),
    (16384, 3),
    (16384, 4),
    (16384, 62),
    (16384, 69),
    (16384, 101),
    (16384, 131),
    (16384, 159),
    (16384, 187),
    (16384, 216),
    (16384, 250),
    (3263, 256),
    (85, 63),
)

MODEL_SCENARIOS = tuple(
    _model_scenario(rows, num_requests) for rows, num_requests in _MODEL_SHAPES
)

SCENARIOS = MODEL_SCENARIOS


def make_inputs(scenario, dtype, device, seed=20261119):
    generator = torch.Generator(device=device).manual_seed(seed)
    rows = scenario.rows
    num_requests = len(scenario.query_lens)
    raw_keys = torch.randn(
        rows,
        1,
        scenario.head_dim,
        generator=generator,
        device=device,
        dtype=dtype,
    )
    state_cache = torch.randn(
        scenario.state_blocks,
        scenario.state_size,
        1,
        scenario.head_dim,
        generator=generator,
        device=device,
        dtype=dtype,
    )
    logical_positions = torch.cat(
        [
            torch.arange(
                history,
                history + query,
                dtype=torch.int64,
                device=device,
            )
            for query, history in zip(
                scenario.query_lens, scenario.history_lens, strict=True
            )
        ]
    )
    token_to_req = torch.repeat_interleave(
        torch.arange(num_requests, dtype=torch.int32, device=device),
        torch.tensor(scenario.query_lens, dtype=torch.int64, device=device),
    )
    query_start_loc = torch.tensor(
        [0, *torch.tensor(scenario.query_lens).cumsum(0).tolist()],
        dtype=torch.int32,
        device=device,
    )
    raw_positions = torch.stack(
        (
            logical_positions,
            logical_positions // 7 + 3,
            logical_positions // 13 + 11,
        ),
        dim=1,
    ).unsqueeze(1)
    block_table = torch.arange(
        num_requests, dtype=torch.int32, device=device
    ).unsqueeze(1)
    compressed_slots = torch.full((rows,), -1, dtype=torch.int64, device=device)
    completed = (logical_positions + 1) % scenario.compress_ratio == 0
    compressed_slots[completed] = torch.arange(
        int(completed.sum()), dtype=torch.int64, device=device
    )
    rope_cache = None
    if scenario.use_rope:
        rope_cache = torch.arange(
            scenario.state_blocks * scenario.state_size * 3,
            dtype=torch.int64,
            device=device,
        ).reshape(scenario.state_blocks, scenario.state_size, 1, 3)
    return (
        raw_keys,
        raw_positions,
        state_cache,
        block_table,
        token_to_req,
        query_start_loc,
        logical_positions,
        compressed_slots,
        scenario.compress_ratio,
        rope_cache,
    )


class QsaCompressGroupsWithRatioBenchmark(base.Benchmark):
    def set_shapes(self, shape_file_path=None):
        _ = shape_file_path
        self.shapes = list(SCENARIOS)
        self.shape_desc = (
            "Qwen3.8 model shape trace plus vLLM baseline scenarios "
            "(query_lens, history_lens, state_size, state_blocks, rope)"
        )

    def get_input_iter(self, dtype):
        for scenario in self.shapes:
            yield make_inputs(scenario, dtype, self.device)


@pytest.mark.qsa_compress_groups_with_ratio
@pytest.mark.skipif(
    not _HAS_VENDOR,
    reason=f"requires the vLLM baseline: {_VENDOR_ERROR}".rstrip(": "),
)
def test_qsa_compress_groups_with_ratio_perf_bf16():
    bench = QsaCompressGroupsWithRatioBenchmark(
        op_name="qsa_compress_groups_with_ratio",
        torch_op=vendor_qsa,
        dtypes=[torch.bfloat16],
    )
    bench.set_gems(flaggems_vllm.qsa_compress_groups_with_ratio)
    bench.run()
