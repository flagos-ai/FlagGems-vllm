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

"""Input preparation and complete EP8 operator benchmarks for gfx938."""

import json
from types import SimpleNamespace

import pytest
import torch
from flaggems_vllm.runtime.backend._hygon.mega.megamoe_fp8.preprocess import (
    prepare_hidden,
)
from tests.test_megamoe_fp8_hygon import launch_ep8

from . import base


class HygonFP8InputPreparationBenchmark(base.Benchmark):
    def __init__(self, native_preprocess):
        super().__init__(
            op_name="megamoe_fp8_hygon_preprocess",
            torch_op=native_preprocess,
            gems_op=prepare_hidden,
            dtypes=[torch.bfloat16],
        )

    def set_shapes(self, shape_file_path=None):
        self.shapes = [(rows, 5120, 6) for rows in (8, 32, 304, 1024)]
        self.shape_desc = "tokens, hidden, top_k"

    def get_input_iter(self, dtype):
        for rows, hidden_size, top_k in self.shapes:
            generator = torch.Generator(device=self.device).manual_seed(21)
            hidden = torch.randn(
                (rows, hidden_size),
                dtype=dtype,
                device=self.device,
                generator=generator,
            )
            ids = (
                torch.rand((rows, 384), device=self.device, generator=generator)
                .topk(top_k)
                .indices
            )
            weights = torch.randn(
                (rows, top_k), device=self.device, generator=generator
            ).softmax(dim=1)
            yield (
                hidden,
                ids,
                weights,
                torch.empty_like(hidden, dtype=torch.float8_e4m3fn),
                torch.empty(rows, dtype=torch.float32, device=self.device),
                torch.empty_like(ids),
                torch.empty_like(ids, dtype=torch.int32),
                torch.empty_like(weights),
            )


@pytest.mark.megamoe
def test_megamoe_fp8_hygon_preprocess():
    if not torch.cuda.is_available() or torch.version.hip is None:
        pytest.skip("requires gfx938")
    if torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx938":
        pytest.skip("requires gfx938")
    native = pytest.importorskip("deepgemm.mega.mega_moe")

    def native_preprocess(
        hidden, ids, weights, quantized, scales, remapped_ids, active_ids, route_weights
    ):
        buffer = SimpleNamespace(
            x=quantized,
            x_sf=scales,
            topk_idx=remapped_ids,
            topk_weights=route_weights,
        )
        # The candidate also writes active_ids. Both paths omit remapping and epoch.
        native.mega_moe_preprocess(hidden, ids, weights, buffer, hidden.shape[0])

    HygonFP8InputPreparationBenchmark(native_preprocess).run()


@pytest.mark.megamoe
@pytest.mark.megamoe_fp8_hygon
def test_megamoe_fp8_hygon_ep8(request, tmp_path):
    pytest.importorskip("deepgemm.mega.mega_moe")
    core = request.config.getoption("--level") == "core"
    tokens = (8, 48, 304, 1024) if core else (8, 16, 24, 32, 48, 120, 304, 1024)
    launch_ep8(tmp_path, tokens, benchmark=True)
    for token in tokens:
        reports = [
            json.loads((tmp_path / f"t{token}-rank{rank}.json").read_text())
            for rank in range(8)
        ]
        assert all(report["sync_status"] == 0 for report in reports)
        print(json.dumps(reports[0]), flush=True)
