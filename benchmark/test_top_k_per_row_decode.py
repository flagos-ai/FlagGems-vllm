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

"""Benchmark for top_k_per_row_decode (DeepSeek V4 decode-phase top-K).

Shapes match DeepSeek V4 production config (vocab=129280, top_k=1024).
The baseline is vLLM's own top_k_per_row_decode op, falling back to a
pure-PyTorch reference (torch.topk) when that op is absent.
"""

import pytest
import torch

import flaggems_vllm

from . import base

pytestmark = pytest.mark.skipif(
    not flaggems_vllm.runtime.torch_device_fn.is_available(),
    reason="accelerator device required",
)

# --- vLLM's own kernel as the baseline, non-TLE Triton path as fallback ---
try:
    import vllm._custom_ops  # noqa: F401 — loads torch.ops._C

    # Import alone does not prove the op exists; check the symbol (hasattr, not
    # dir(): torch.ops._C resolves lazily).
    if not hasattr(torch.ops._C, "top_k_per_row_decode"):
        raise AttributeError("vLLM build exposes no top_k_per_row_decode")

    def _vllm_top_k_per_row_decode(
        logits, next_n, seq_lens, indices, num_rows, stride0, stride1, top_k
    ):
        torch.ops._C.top_k_per_row_decode(
            logits, next_n, seq_lens, indices, num_rows, stride0, stride1, top_k
        )

    HAS_VLLM = True
except (ImportError, AttributeError, RuntimeError):
    # RuntimeError: vLLM raises it at import when two platform plugins are active.
    HAS_VLLM = False
    _vllm_top_k_per_row_decode = None


def _torch_topk_ref(
    logits, next_n, seq_lens, indices, num_rows, stride0, stride1, top_k
):
    """Pure-PyTorch fallback reference using torch.topk."""
    seq_len = seq_lens[0].item()
    valid_logits = logits[:, :seq_len]
    _, top_idx = torch.topk(valid_logits, top_k, dim=1, largest=True, sorted=False)
    indices.copy_(top_idx.to(torch.int32))


class TopKPerRowDecodeBenchmark(base.Benchmark):
    DEFAULT_SHAPE_DESC = "num_rows, vocab_size, next_n, top_k, stride0, stride1"

    def set_shapes(self, shape_file_path=None):
        self.shapes = [
            # DeepSeek-V4-Flash
            (1, 262144, 1, 512, 262144, 1),
            (496, 262144, 1, 512, 262144, 1),
            (512, 262144, 1, 512, 262144, 1),
            (16, 262144, 1, 512, 262144, 1),
            (32, 262144, 1, 512, 262144, 1),
            (48, 262144, 1, 512, 262144, 1),
            (40, 262144, 1, 512, 262144, 1),
            (56, 262144, 1, 512, 262144, 1),
            (4, 262144, 1, 512, 262144, 1),
            (8, 262144, 1, 512, 262144, 1),
            (24, 262144, 1, 512, 262144, 1),
        ]

    def get_input_iter(self, dtype):
        for num_rows, vocab_size, next_n, top_k, stride0, stride1 in self.shapes:
            torch.manual_seed(42)
            buf = torch.randn(
                (num_rows - 1) * stride0 + (vocab_size - 1) * stride1 + 1,
                device=self.device,
                dtype=torch.float32,
            )
            logits = torch.as_strided(buf, (num_rows, vocab_size), (stride0, stride1))

            batch_size = num_rows // next_n
            seq_lens = torch.full(
                (batch_size,), vocab_size, dtype=torch.int32, device=self.device
            )
            indices = torch.zeros(
                (num_rows, top_k), dtype=torch.int32, device=self.device
            )

            yield (
                logits,
                next_n,
                seq_lens,
                indices,
                num_rows,
                stride0,
                stride1,
                top_k,
            )


@pytest.mark.top_k_per_row_decode
def test_top_k_per_row_decode():
    baseline_op = _vllm_top_k_per_row_decode if HAS_VLLM else _torch_topk_ref
    bench = TopKPerRowDecodeBenchmark(
        op_name="top_k_per_row_decode",
        torch_op=baseline_op,
        gems_op=flaggems_vllm.top_k_per_row_decode,
        dtypes=[torch.float32],
    )
    bench.run()


def _decode_row_lengths_reference(
    logits, next_n, seq_lens, indices, num_rows, stride0, stride1, top_k
):
    """Normalize only metadata for the native baseline; never derive row ends."""
    lengths = seq_lens.contiguous().view(-1)
    if HAS_VLLM:
        return _vllm_top_k_per_row_decode(
            logits, 1, lengths, indices, num_rows, stride0, stride1, top_k
        )
    # Explicit device-side Torch reference when the native binary is absent.
    positions = torch.arange(logits.shape[1], device=logits.device)
    masked = logits.masked_fill(positions[None, :] >= lengths[:, None], -float("inf"))
    selected = masked.topk(top_k, dim=-1, sorted=False).indices
    indices.copy_(
        torch.where(selected < lengths[:, None], selected, -1).to(torch.int32)
    )


class TopKPerRowDecodeLengthsBenchmark(base.Benchmark):
    DEFAULT_SHAPE_DESC = "num_rows, vocab_size, next_n, top_k"

    def set_shapes(self, shape_file_path=None):
        self.shapes = [
            (8, 1536, 2, 512),
            (128, 1536, 2, 512),
            (128, 4096, 2, 512),
            (8, 129280, 2, 512),
        ]

    def get_input_iter(self, dtype):
        for rows, width, next_n, k in self.shapes:
            torch.manual_seed(42)
            logits = torch.randn((rows, width), dtype=dtype, device=self.device)
            lengths = (
                torch.arange(rows, device=self.device, dtype=torch.int32)
                .remainder(4)
                .mul(127)
                .add(271)
                .reshape(-1, next_n)
            )
            output = torch.empty((rows, k), dtype=torch.int32, device=self.device)
            yield (logits, next_n, lengths, output, rows, *logits.stride(), k)


@pytest.mark.top_k_per_row_decode
def test_top_k_per_row_decode_lengths():
    bench = TopKPerRowDecodeLengthsBenchmark(
        op_name="top_k_per_row_decode",
        torch_op=_decode_row_lengths_reference,
        gems_op=flaggems_vllm.top_k_per_row_decode,
        dtypes=[torch.float32],
    )
    bench.run()
