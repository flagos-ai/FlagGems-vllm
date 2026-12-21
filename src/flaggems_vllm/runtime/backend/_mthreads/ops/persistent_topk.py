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

import logging

import torch
import triton

from flaggems_vllm.runtime import torch_device_fn

logger = logging.getLogger(__name__)

THREADS_PER_BLOCK = 1024
# MTT S5000 max threads per block; MUSA device properties do not expose it.
MAX_THREADS_PER_BLOCK = 1024


def persistent_topk(
    logits: torch.Tensor,
    lengths: torch.Tensor,
    output: torch.Tensor,
    workspace: torch.Tensor,
    k: int = 512,
    max_seq_len: int | None = None,
) -> None:
    """vLLM-compatible persistent topk decode.

    Args:
        logits:  [num_rows, stride] float32.
        lengths: [num_rows] int32, or [B, next_n] int32 for MTP.
        output:  [num_rows, k] int32 — pre-allocated output buffer.
        workspace: uint8 buffer (required). Used for internal
                   scratch if provided. Enables CUDAGraph compatibility
                   by avoiding internal torch.zeros allocation.
        k:       number of top elements to select. Must be 512/1024/2048.
        max_seq_len: global max seq_len across all rows.
    """
    assert logits.device.type == "musa", "persistent_topk: logits must be MUSA tensor"
    assert lengths.device.type == "musa", "persistent_topk: lengths must be MUSA tensor"
    assert output.device.type == "musa", "persistent_topk: output must be MUSA tensor"
    assert logits.dtype == torch.float32, "persistent_topk: only float32 supported"
    assert lengths.dtype == torch.int32, "persistent_topk: lengths must be int32"
    assert output.dtype == torch.int32, "persistent_topk: output must be int32"
    assert logits.dim() == 2, "persistent_topk: logits must be 2D"
    assert lengths.dim() in (1, 2), "persistent_topk: lengths must be 1D or 2D"
    assert lengths.is_contiguous(), "persistent_topk: lengths must be contiguous"
    assert output.dim() == 2, "persistent_topk: output must be 2D"

    num_rows = logits.size(0)
    seq_lens = lengths.reshape(-1) if lengths.dim() == 2 else lengths
    assert (
        seq_lens.numel() == num_rows
    ), f"persistent_topk: lengths size mismatch: {seq_lens.numel()} vs {num_rows}"
    assert (
        output.size(0) == num_rows and output.size(1) == k
    ), f"persistent_topk: output size mismatch: ({output.size(0)}, {output.size(1)}) vs ({num_rows}, {k})"
    assert k in (
        512,
        1024,
        2048,
    ), f"persistent_topk supports k=512, k=1024, or k=2048, got k={k}"
    actual_max = max_seq_len if max_seq_len is not None else logits.shape[1]
    max_seq_len = min(logits.shape[1], actual_max)
    device = logits.device
    # MUSA `_MusaDeviceProperties` only exposes a few fields (multi_processor_count
    # etc.); shared-memory and thread limits come from the Triton MUSA driver.
    triton_props = triton.runtime.driver.active.utils.get_device_properties(
        device.index
    )
    max_smem_per_block = triton_props["max_shared_mem"]

    if num_rows > 32:
        if max_smem_per_block >= 167968:
            from flaggems_vllm.ops.persistent_topk import launch_histogram_4096_topk

            launch_histogram_4096_topk(
                logits,
                seq_lens,
                output,
                k,
                VECS_PER_THREAD=8,
                BLOCK_SIZE=THREADS_PER_BLOCK,
                NUM_WARPS=THREADS_PER_BLOCK // 32,
            )
        else:
            from flaggems_vllm.ops.persistent_topk import launch_per_row_cta_topk

            launch_per_row_cta_topk(
                logits,
                seq_lens,
                output,
                k,
                BLOCK_SIZE=512,
                NUM_WARPS=512 // 32,
            )
        return

    device_props = torch_device_fn.get_device_properties(device.index)
    num_sms = device_props.multi_processor_count
    from flaggems_vllm.ops.persistent_topk import launch_persistent_topk

    launch_persistent_topk(
        logits,
        seq_lens,
        output,
        workspace,
        k,
        max_seq_len,
        num_sms,
        max_smem_per_block,
        MAX_THREADS_PER_BLOCK,
        BLOCK_SIZE=THREADS_PER_BLOCK,
        NUM_WARPS=THREADS_PER_BLOCK // 32,
        MAX_BUFFERED_ITEMS=4096,
    )
