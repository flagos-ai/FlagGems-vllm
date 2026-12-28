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
"""In-place GPTQ weight-column shuffle for vLLM.

Drop-in replacement for ``torch.ops._C.gptq_shuffle``: reorder the packed
quantized values in each int32 word so the subsequent GPTQ GEMM can consume
them in its vectorized layout. Supports the vLLM bit-width variants (2, 3, 4,
and 8-bit; 8-bit is the identity shuffle).
"""

import logging
import operator

import torch
import triton
import triton.language as tl

from flaggems_vllm import runtime
from flaggems_vllm.utils import libentry, libtuner

logger = logging.getLogger(__name__)


@triton.jit
def _gptq_shuffle_2_4_word(qa, BIT: tl.constexpr):
    """Pack even-indexed fields into [0, 16) and odd-indexed ones into [16, 32)."""
    if BIT == 4:
        even = qa & 0x0F0F0F0F
        even = (even | (even >> 4)) & 0x00FF00FF
        even = (even | (even >> 8)) & 0xFFFF
        odd = (qa >> 4) & 0x0F0F0F0F
        odd = (odd | (odd >> 4)) & 0x00FF00FF
        odd = (odd | (odd >> 8)) & 0xFFFF
    else:
        even = qa & 0x33333333
        even = (even | (even >> 2)) & 0x0F0F0F0F
        even = (even | (even >> 4)) & 0x00FF00FF
        even = (even | (even >> 8)) & 0xFFFF
        odd = (qa >> 2) & 0x33333333
        odd = (odd | (odd >> 2)) & 0x0F0F0F0F
        odd = (odd | (odd >> 4)) & 0x00FF00FF
        odd = (odd | (odd >> 8)) & 0xFFFF
    return even | (odd << 16)


@triton.jit
def _gptq_shuffle_2_4_block(q_weight_ptr, offsets, mask, BIT: tl.constexpr):
    qa = tl.load(q_weight_ptr + offsets, mask=mask, other=0).to(tl.uint32)
    qb = _gptq_shuffle_2_4_word(qa, BIT)
    tl.store(q_weight_ptr + offsets, qb.to(tl.int32), mask=mask)


@triton.jit
def _shuffle_3bit_word(x):
    return (
        (x & 0x7)
        | ((x >> 3) & 0x38)
        | ((x >> 6) & 0x1C0)
        | ((x >> 9) & 0xE00)
        | ((x >> 12) & 0x7000)
        | ((x << 13) & 0x70000)
        | ((x << 10) & 0x380000)
        | ((x << 7) & 0x1C00000)
        | ((x << 4) & 0xE000000)
        | ((x << 1) & 0x70000000)
    )


@triton.jit
def _gptq_shuffle_3bit_tile(
    q_weight_ptr,
    cols,
    col_block,
    group,
    BLOCK_SIZE: tl.constexpr,
):
    col = col_block * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = col < cols
    base = group.to(tl.int64) * (3 * cols) + col
    qa = tl.load(q_weight_ptr + base, mask=mask, other=0).to(tl.uint32)
    qb = tl.load(q_weight_ptr + base + cols, mask=mask, other=0).to(tl.uint32)
    qc = tl.load(q_weight_ptr + base + 2 * cols, mask=mask, other=0).to(tl.uint32)

    qd = (qc >> 26) & 0x3F
    # Mask the shifted-out top bits explicitly: Ascend lowers >> on uint32
    # with sign extension, so unmasked sign fill would corrupt the OR below.
    # Keep the value arithmetic in uint32: 0xFFFFFFFF is an int64 literal in
    # Triton and would widen the whole 3-bit shuffle to int64.
    qc = ((qc << 4) | ((qb >> 28) & 0xF)).to(tl.uint32)
    qb = ((qb << 2) | ((qa >> 30) & 0x3)).to(tl.uint32)

    za = _shuffle_3bit_word(qa)
    zb = _shuffle_3bit_word(qb)
    zc = _shuffle_3bit_word(qc)
    za = za | (((qd >> 0) & 1) << 15) | (((qd >> 3) & 1) << 31)
    zb = zb | (((qd >> 1) & 1) << 15) | (((qd >> 4) & 1) << 31)
    zc = zc | (((qd >> 2) & 1) << 15) | (((qd >> 5) & 1) << 31)

    tl.store(q_weight_ptr + base, za.to(tl.int32), mask=mask)
    tl.store(q_weight_ptr + base + cols, zb.to(tl.int32), mask=mask)
    tl.store(q_weight_ptr + base + 2 * cols, zc.to(tl.int32), mask=mask)


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("gptq_shuffle"),
    key=["num_words"],
    strategy=["log"],
    restore_value=["q_weight_ptr"],
    warmup=5,
    rep=20,
    cache_version="gptq-shuffle-v2",
)
@triton.jit(do_not_specialize=["num_words"])
def _gptq_shuffle_2_4_kernel(
    q_weight_ptr,
    num_words,
    BIT: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < num_words
    _gptq_shuffle_2_4_block(q_weight_ptr, offsets, mask, BIT)


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("gptq_shuffle"),
    key=["total_items"],
    strategy=["log"],
    restore_value=["q_weight_ptr"],
    warmup=5,
    rep=20,
    cache_version="gptq-shuffle-3bit-v2",
)
@triton.jit(do_not_specialize=["cols", "total_items"])
def _gptq_shuffle_3bit_kernel(
    q_weight_ptr,
    cols,
    total_items,
    BLOCK_SIZE: tl.constexpr,
):
    _gptq_shuffle_3bit_tile(
        q_weight_ptr,
        cols,
        tl.program_id(0),
        tl.program_id(1),
        BLOCK_SIZE,
    )


def _index(value, name):
    try:
        return operator.index(value)
    except TypeError:
        raise TypeError(f"{name} must be an integer") from None


def _validate_gptq_shuffle_inputs(q_weight, bit):
    """Validate gptq_shuffle arguments and return normalized metadata."""
    bit = _index(bit, "bit")
    if not isinstance(q_weight, torch.Tensor):
        raise TypeError("q_weight must be a torch.Tensor")
    if q_weight.device.type == "meta":
        raise NotImplementedError("gptq_shuffle requires materialized q_weight")
    if q_weight.device.type == "cpu":
        raise NotImplementedError("gptq_shuffle requires accelerator q_weight")
    if q_weight.dtype != torch.int32:
        raise TypeError(f"q_weight must be int32, got {q_weight.dtype}")
    if q_weight.dim() != 2:
        raise ValueError(f"q_weight must be 2D, got {q_weight.dim()}D")
    if not q_weight.is_contiguous():
        raise ValueError("q_weight must be contiguous")
    if bit not in (2, 3, 4, 8):
        raise ValueError(f"bit must be one of 2, 3, 4, 8, got {bit}")

    rows, cols = q_weight.shape
    if bit == 3 and rows % 3 != 0:
        raise ValueError(
            f"bit=3 shuffle requires q_weight rows divisible by 3, got {rows}"
        )
    return q_weight, bit, rows, cols, q_weight.device


def gptq_shuffle(q_weight: torch.Tensor, bit: int) -> None:
    """Shuffle a contiguous int32 GPTQ weight tensor in place.

    Args:
        q_weight: contiguous 2D int32 ``[words_per_col, size_n]`` packed weight
            on the active accelerator device.
        bit: quantization bit width; one of 2, 3, 4, or 8. For 3-bit packing,
            the number of int32 rows must be divisible by 3.

    Returns:
        None. ``q_weight`` is modified in place.
    """
    logger.debug("GEMS GPTQ_SHUFFLE")
    q_weight, bit, rows, cols, device = _validate_gptq_shuffle_inputs(q_weight, bit)
    if rows == 0 or cols == 0 or bit == 8:
        return

    with runtime.torch_device_fn.device(device):
        if bit in (2, 4):
            num_words = rows * cols

            def grid(meta):
                return (triton.cdiv(num_words, meta["BLOCK_SIZE"]),)

            _gptq_shuffle_2_4_kernel[grid](
                q_weight,
                num_words,
                BIT=bit,
            )
        else:
            num_groups = rows // 3
            total_items = num_groups * cols

            def grid(meta):
                return (
                    triton.cdiv(cols, meta["BLOCK_SIZE"]),
                    num_groups,
                )

            _gptq_shuffle_3bit_kernel[grid](
                q_weight,
                cols,
                total_items,
            )


__all__ = ["gptq_shuffle"]
