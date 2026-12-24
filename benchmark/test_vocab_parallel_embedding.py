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

import pytest
import torch

import flaggems_vllm

from . import base


def reference(
    ids, weight, original_start, original_end, padding, added_start, added_end
):
    original = (ids >= original_start) & (ids < original_end)
    added = (ids >= added_start) & (ids < added_end)
    local_added = ids - added_start + original_end - original_start + padding
    indices = torch.where(
        original, ids - original_start, torch.where(added, local_added, 0)
    )
    values = torch.nn.functional.embedding(indices, weight)
    return values.masked_fill(~(original | added).unsqueeze(-1), 0)


class ParallelVocabBenchmark(base.Benchmark):
    DEFAULT_SHAPE_DESC = "rows, width"

    def set_shapes(self, shape_file_path=None):
        self.shapes = [(1, 6144), (7, 6144), (64, 6144), (512, 6144), (2048, 6144)]

    def get_input_iter(self, dtype):
        for rows, width in self.shapes:
            weight = torch.rand((4096, width), device=self.device, dtype=dtype)
            ids = torch.randint(
                0, 32768, (rows,), device=self.device, dtype=torch.int64
            )
            yield ids, weight, 4096, 7680, 256, 8100, 8228


@pytest.mark.vocab_parallel_embedding
def test_vocab_parallel_embedding():
    if flaggems_vllm.vendor_name != "enflame" and (
        flaggems_vllm.vendor_name != "metax"
        or not torch.cuda.is_available()
        or torch.cuda.get_device_name() != "MetaX C550"
    ):
        pytest.skip("requires MetaX C550")
    ParallelVocabBenchmark(
        op_name="vocab_parallel_embedding",
        torch_op=reference,
        gems_op=flaggems_vllm.vocab_parallel_embedding,
        dtypes=[torch.bfloat16],
    ).run()
