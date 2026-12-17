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

"""Benchmark for the in-place grammar-bitmask logits mask.

Workload definitions, input construction and the vLLM native baseline all come
from ``baseline.apply_grammar_bitmask``. The vLLM baseline invokes
``StructuredOutputsWorker.apply_grammar_bitmask`` (the real per-step host path
with per-request mapping and asynchronous staging) directly; no local copy of
the staging path or direct kernel launch is used. The FlagGems operator
performs its own host dispatch and staging, so the reported SpeedUp is the
end-to-end per-step ratio.
"""

from pathlib import Path

import pytest
import torch
import yaml

import flaggems_vllm
from baseline import apply_grammar_bitmask as baseline
from flaggems_vllm.runtime import torch_device_fn

from . import base
from .conftest import Config

DEVICE = torch.device(flaggems_vllm.device)
DTYPE = baseline.DTYPES[0]


class ApplyGrammarBitmaskBenchmark(base.Benchmark):
    DEFAULT_SHAPE_DESC = (
        "logits, grammar_req_indices, cu_num_logits, grammar_bitmask, "
        "mask_stride, logits_indices, bitmask"
    )
    DEFAULT_SHAPES = [workload.name for workload in baseline.WORKLOADS]
    PARAM_NAMES = (
        "logits",
        "grammar_req_indices",
        "cu_num_logits",
        "grammar_bitmask",
        "mask_stride",
        "logits_indices",
        "bitmask",
    )

    def __init__(self):
        super().__init__(
            op_name=baseline.OP_NAME,
            torch_op=baseline.native(),
            gems_op=flaggems_vllm.apply_grammar_bitmask,
            dtypes=baseline.DTYPES,
            is_inplace=True,
        )

    def set_shapes(self, shape_file_path=None):
        shapes = list(self.DEFAULT_SHAPES)
        shape_desc = self.DEFAULT_SHAPE_DESC
        path = None
        if shape_file_path is not None:
            candidate = Path(shape_file_path)
            if not candidate.is_file():
                candidate = Path(__file__).with_name(candidate.name)
            if candidate.is_file():
                path = candidate
        if path is not None:
            with path.open(encoding="utf-8") as stream:
                config = yaml.safe_load(stream) or {}
            entry = config.get(self.op_name)
            if entry is None:
                for cls in type(self).__mro__:
                    if cls.__name__ in config:
                        entry = config[cls.__name__]
                        break
            if isinstance(entry, dict):
                raw_shapes = entry.get("shapes")
                if raw_shapes:
                    shapes = [
                        (
                            shape[0]
                            if isinstance(shape, (list, tuple)) and len(shape) == 1
                            else shape
                        )
                        for shape in raw_shapes
                    ]
                shape_desc = entry.get("shape_desc", shape_desc)
        self.shapes = shapes
        self.shape_desc = shape_desc

    def get_input_iter(self, dtype):
        for workload_name in self.shapes:
            self._workload_name = workload_name
            args, kwargs = baseline.build_inputs({"case": workload_name}, dtype, DEVICE)
            yield (*args, kwargs)

    def record_shapes(self, *args, **kwargs):
        detail = dict(zip(self.PARAM_NAMES, super().record_shapes(*args, **kwargs)))
        if Config.base_data is not None:
            detail["baseline_key"] = baseline.key_shape({"case": self._workload_name})
        return detail

    def get_latency(self, op, logits, *args, **kwargs):
        # Masking is idempotent; isolate each implementation's input, then
        # reuse the common benchmark timing without resetting every iteration.
        return super().get_latency(op, logits.clone(), *args, **kwargs)


@pytest.mark.apply_grammar_bitmask
def test_apply_grammar_bitmask():
    probe = getattr(torch_device_fn, "is_available", None)
    if probe is None:
        probe = getattr(torch_device_fn, "device_count", None)
    if not Config.query and (
        DEVICE.type == "cpu" or (probe is not None and not probe())
    ):
        pytest.skip("requires an available accelerator")
    ApplyGrammarBitmaskBenchmark().run()
