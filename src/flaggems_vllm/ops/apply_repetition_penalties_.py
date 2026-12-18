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
"""In-place repetition penalties for sampling logits.

Drop-in replacement for ``torch.ops._C.apply_repetition_penalties_``:
for every token marked in ``prompt_mask`` or ``output_mask``, positive logits
are divided by the per-sequence penalty while non-positive logits are
multiplied by it. Unmarked logits are left untouched.
"""

import torch
import triton
import triton.language as tl

from flaggems_vllm import runtime
from flaggems_vllm.utils import libentry, libtuner

_SUPPORTED_DTYPES = (torch.float32, torch.float16, torch.bfloat16)
# CUDA (and most Triton backends) limit gridDim.y to 65535.
_MAX_GRID_Y = 65535


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("apply_repetition_penalties_"),
    key=["num_seqs", "vocab_size"],
    strategy=["log", "log"],
    restore_value=["logits_ptr"],
    warmup=5,
    rep=20,
    cache_version="apply-repetition-penalties-v4",
)
@triton.jit
def _apply_repetition_penalties_kernel(
    logits_ptr,
    prompt_mask_ptr,
    output_mask_ptr,
    repetition_penalties_ptr,
    num_seqs,
    vocab_size,
    BLOCK_SIZE: tl.constexpr,
):
    # Grid order is (vocab tiles, sequences): adjacent programs walk
    # consecutive tiles of the same row so each row's mask and logit accesses
    # stay sequential in memory.
    seq_idx = tl.program_id(1)
    cols = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    valid = cols < vocab_size
    offsets = seq_idx.to(tl.int64) * vocab_size + cols

    prompt = tl.load(prompt_mask_ptr + offsets, mask=valid, other=0).to(tl.int1)
    output = tl.load(output_mask_ptr + offsets, mask=valid, other=0).to(tl.int1)
    # Tail lanes load 0 from both masks, so ``repeated`` already implies
    # ``valid``.
    repeated = prompt | output

    penalty = tl.load(repetition_penalties_ptr + seq_idx).to(tl.float32)
    # Unselected lanes use -1.0 so they take the multiply branch and never
    # touch the result.  Dividing only positive active lanes with a safe
    # numerator (1.0 for the rest) keeps the division bitwise identical to
    # the native kernel while avoiding the slow exceptional-value path on the
    # masked-off lanes.
    logits = tl.load(logits_ptr + offsets, mask=repeated, other=-1.0).to(tl.float32)
    positive = logits > 0.0
    if logits_ptr.dtype.element_ty == tl.bfloat16:
        # bfloat16 subnormals fall into the fp32 subnormal range, where
        # ``div.rn`` takes its slow path.  A hoisted-reciprocal Markstein
        # refinement (with subnormal penalties scaled into the normal range)
        # is bit-identical to the native kernel after the bf16 cast; verified
        # exhaustively over all bf16 logit/penalty bit-pattern pairs.
        numerator = tl.where(positive, logits, 1.0)
        scale = tl.where(tl.abs(penalty) < 1.1754943508222875e-38, 16777216.0, 1.0)
        scaled_penalty = penalty * scale
        numerator = numerator * scale
        inv = tl.div_rn(1.0, scaled_penalty)
        q0 = numerator * inv
        remainder = tl.fma(-q0, scaled_penalty, numerator)
        divided = tl.fma(remainder, inv, q0)
        # Handle overflow and non-finite/infinite penalties that the
        # reciprocal-based refinement cannot represent.
        divided = tl.where(q0 == float("inf"), float("inf"), divided)
        divided = tl.where(q0 == float("-inf"), float("-inf"), divided)
        divided = tl.where(
            penalty == float("inf"),
            tl.where(logits == float("inf"), float("nan"), 0.0),
            divided,
        )
        neg_zero = tl.full([], -2147483648, tl.int32).to(tl.float32, bitcast=True)
        divided = tl.where(
            penalty == float("-inf"),
            tl.where(logits == float("inf"), float("nan"), neg_zero),
            divided,
        )
    else:
        divided = tl.div_rn(tl.where(positive, logits, 1.0), penalty)
    scaled = tl.where(positive, divided, logits * penalty)
    tl.store(
        logits_ptr + offsets,
        scaled.to(logits_ptr.dtype.element_ty),
        mask=repeated,
    )


def apply_repetition_penalties_(
    logits: torch.Tensor,
    prompt_mask: torch.Tensor,
    output_mask: torch.Tensor,
    repetition_penalties: torch.Tensor,
) -> None:
    """Apply repetition penalties to ``logits`` in place.

    Matches ``torch.ops._C.apply_repetition_penalties_`` input contract and
    arithmetic: all tensors are contiguous and live on the logits device;
    ``prompt_mask`` and ``output_mask`` are bool tensors shaped like ``logits``;
    ``repetition_penalties`` is a 1D tensor with one penalty per sequence in
    the logits dtype.

    Returns:
        None. ``logits`` is modified in place.
    """
    if not isinstance(logits, torch.Tensor):
        raise TypeError("logits must be a torch.Tensor")
    if logits.device.type == "meta":
        raise NotImplementedError(
            "apply_repetition_penalties_ requires materialized logits"
        )
    if logits.device.type == "cpu":
        raise NotImplementedError(
            "apply_repetition_penalties_ requires accelerator logits"
        )
    if logits.dim() != 2:
        raise ValueError(f"logits must be 2D, got {logits.dim()}D")
    if logits.dtype not in _SUPPORTED_DTYPES:
        raise TypeError(
            "logits dtype must be float32, float16, or bfloat16, " f"got {logits.dtype}"
        )
    if not logits.is_contiguous():
        raise ValueError("logits must be contiguous")

    num_seqs, vocab_size = logits.shape
    device = logits.device

    for name, mask in (("prompt_mask", prompt_mask), ("output_mask", output_mask)):
        if not isinstance(mask, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor")
        if mask.dtype != torch.bool:
            raise TypeError(f"{name} must be a bool tensor, got {mask.dtype}")
        if mask.dim() != 2:
            raise ValueError(f"{name} must be 2D, got {mask.dim()}D")
        if mask.shape != logits.shape:
            raise ValueError(
                f"{name} shape {tuple(mask.shape)} must match logits shape "
                f"{tuple(logits.shape)}"
            )
        if mask.device != device:
            raise ValueError(f"{name} must be on the logits device")
        if not mask.is_contiguous():
            raise ValueError(f"{name} must be contiguous")

    if not isinstance(repetition_penalties, torch.Tensor):
        raise TypeError("repetition_penalties must be a torch.Tensor")
    if repetition_penalties.dtype != logits.dtype:
        raise TypeError(
            f"repetition_penalties dtype {repetition_penalties.dtype} must "
            f"match logits dtype {logits.dtype}"
        )
    if repetition_penalties.dim() != 1:
        raise ValueError(
            "repetition_penalties must be 1D, got " f"{repetition_penalties.dim()}D"
        )
    if repetition_penalties.shape[0] != num_seqs:
        raise ValueError(
            f"repetition_penalties must have {num_seqs} entries, "
            f"got {repetition_penalties.shape[0]}"
        )
    if repetition_penalties.device != device:
        raise ValueError("repetition_penalties must be on the logits device")
    if not repetition_penalties.is_contiguous():
        raise ValueError("repetition_penalties must be contiguous")

    if num_seqs == 0 or vocab_size == 0:
        return

    def launch(logits_chunk, prompt_chunk, output_chunk, penalties_chunk, chunk_seqs):
        grid = lambda meta: (
            triton.cdiv(vocab_size, meta["BLOCK_SIZE"]),
            chunk_seqs,
        )
        _apply_repetition_penalties_kernel[grid](
            logits_chunk,
            prompt_chunk,
            output_chunk,
            penalties_chunk,
            chunk_seqs,
            vocab_size,
        )

    with runtime.torch_device_fn.device(device):
        if num_seqs <= _MAX_GRID_Y:
            launch(logits, prompt_mask, output_mask, repetition_penalties, num_seqs)
        else:
            n_chunks = (num_seqs + _MAX_GRID_Y - 1) // _MAX_GRID_Y
            chunk_size = (num_seqs + n_chunks - 1) // n_chunks
            for start in range(0, num_seqs, chunk_size):
                end = min(start + chunk_size, num_seqs)
                launch(
                    logits[start:end],
                    prompt_mask[start:end],
                    output_mask[start:end],
                    repetition_penalties[start:end],
                    end - start,
                )


__all__ = ["apply_repetition_penalties_"]
