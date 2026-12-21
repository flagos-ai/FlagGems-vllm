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

"""Enflame GCU V2 temperature scaling with a read-only source view."""

import torch
import triton
import triton.language as tl

from flaggems_vllm.runtime import torch_device_fn


def _validate_logits(logits):
    if logits.device.type != "gcu":
        raise NotImplementedError(
            "v2_apply_temperature requires an Enflame GCU logits tensor"
        )
    if logits.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise TypeError("logits must be FP16, BF16, or FP32")
    if logits.dim() != 2 or logits.stride(1) != 1:
        raise ValueError("logits must be a matrix with contiguous columns")
    rows, columns = logits.shape
    if rows > 1 and logits.stride(0) < columns:
        raise ValueError("logits rows must not overlap")
    return rows, columns


def _validate_vector(vector, device, dtypes, name, *, size=None):
    if vector.device != device or vector.dtype not in dtypes:
        raise TypeError(f"{name} has an unsupported device or dtype")
    if vector.dim() != 1 or vector.stride(0) != 1:
        raise ValueError(f"{name} must be a contiguous vector")
    if size is not None and vector.numel() != size:
        raise ValueError(f"{name} must have length {size}")


@triton.jit
def _temperature_kernel(
    input_logits_ptr,
    input_logits_stride,
    logits_ptr,
    logits_stride,
    expanded_idx_mapping_ptr,
    temperature_ptr,
    vocab_size,
    BLOCK_SIZE: tl.constexpr,
):
    block_idx = tl.program_id(0)
    token_idx = tl.program_id(1)
    req_state_idx = tl.load(expanded_idx_mapping_ptr + token_idx).to(tl.int32)
    temperature = tl.load(temperature_ptr + req_state_idx).to(tl.float32)
    if temperature == 0.0 or temperature == 1.0:
        return

    block = block_idx * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = block < vocab_size
    logits = tl.load(
        input_logits_ptr + token_idx * input_logits_stride + block,
        mask=mask,
        other=0.0,
    )
    logits = logits.to(tl.float32) / temperature
    tl.store(
        logits_ptr + token_idx * logits_stride + block,
        logits.to(logits_ptr.dtype.element_ty),
        mask=mask,
    )


def v2_apply_temperature(
    logits: torch.Tensor,
    expanded_idx_mapping: torch.Tensor,
    temperature: torch.Tensor,
) -> None:
    """Scale logits in place by the temperature of each row's request slot.

    Logits have shape [tokens, vocabulary] with contiguous columns and optional
    row padding. The integer mapping selects entries from a contiguous FP32
    temperature vector on the same GCU device. Temperatures 0 and 1 are
    identity cases. Empty logits need no launch. Computation uses FP32 and
    writes back to the input dtype (FP16, BF16, or FP32).
    """
    num_tokens, vocab_size = _validate_logits(logits)
    if num_tokens == 0 or vocab_size == 0:
        return
    _validate_vector(
        expanded_idx_mapping,
        logits.device,
        (torch.int32, torch.int64),
        "expanded_idx_mapping",
        size=num_tokens,
    )
    _validate_vector(
        temperature,
        logits.device,
        (torch.float32,),
        "temperature",
    )
    if temperature.numel() == 0:
        raise ValueError("at least one request slot is required for nonempty logits")

    with torch_device_fn.device(logits.device):
        source = logits.clone()
        block_size = 1024
        num_blocks = triton.cdiv(vocab_size, block_size)
        _temperature_kernel[(num_blocks, num_tokens)](
            source,
            source.stride(0),
            logits,
            logits.stride(0),
            expanded_idx_mapping,
            temperature,
            vocab_size,
            BLOCK_SIZE=block_size,
        )
