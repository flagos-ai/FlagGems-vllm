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

_MAX_GRID_X = 65535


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
    pid = tl.program_id(0)
    num_programs = tl.num_programs(0)
    num_blocks = (num_words + BLOCK_SIZE - 1) // BLOCK_SIZE
    for block_id in tl.range(pid, num_blocks, num_programs):
        offsets = block_id * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offsets < num_words
        qa = tl.load(q_weight_ptr + offsets, mask=mask, other=0).to(tl.uint32)
        qb = tl.zeros([BLOCK_SIZE], dtype=tl.uint32)
        if BIT == 4:
            for i in tl.static_range(4):
                qa0 = qa & 0xF
                qa1 = (qa >> 4) & 0xF
                qa = qa >> 8
                qb |= qa0 << (i * 4)
                qb |= qa1 << (i * 4 + 16)
        else:
            for i in tl.static_range(8):
                qa0 = qa & 0x3
                qa1 = (qa >> 2) & 0x3
                qa = qa >> 4
                qb |= qa0 << (i * 2)
                qb |= qa1 << (i * 2 + 16)
        tl.store(q_weight_ptr + offsets, qb.to(tl.int32), mask=mask)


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
    pid = tl.program_id(0)
    num_programs = tl.num_programs(0)
    num_col_blocks = (cols + BLOCK_SIZE - 1) // BLOCK_SIZE
    num_groups = total_items // cols
    num_blocks = num_groups * num_col_blocks
    for block_id in tl.range(pid, num_blocks, num_programs):
        group = block_id // num_col_blocks
        col_block = block_id - group * num_col_blocks
        col = col_block * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = col < cols
        base = group.to(tl.int64) * (3 * cols) + col
        qa = tl.load(q_weight_ptr + base, mask=mask, other=0).to(tl.uint32)
        qb = tl.load(q_weight_ptr + base + cols, mask=mask, other=0).to(tl.uint32)
        qc = tl.load(q_weight_ptr + base + 2 * cols, mask=mask, other=0).to(tl.uint32)

        qd = qc >> 26
        qc = (qc << 4) | (qb >> 28)
        qb = (qb << 2) | (qa >> 30)

        za = tl.zeros([BLOCK_SIZE], dtype=tl.uint32)
        zb = tl.zeros([BLOCK_SIZE], dtype=tl.uint32)
        zc = tl.zeros([BLOCK_SIZE], dtype=tl.uint32)
        for i in tl.static_range(5):
            t0 = qa & 0x7
            t1 = (qa >> 3) & 0x7
            qa = qa >> 6
            za |= (t0 << (i * 3)) | (t1 << (i * 3 + 16))
            t0 = qb & 0x7
            t1 = (qb >> 3) & 0x7
            qb = qb >> 6
            zb |= (t0 << (i * 3)) | (t1 << (i * 3 + 16))
            t0 = qc & 0x7
            t1 = (qc >> 3) & 0x7
            qc = qc >> 6
            zc |= (t0 << (i * 3)) | (t1 << (i * 3 + 16))

        za |= ((qd & 0x1) >> 0) << 15
        zb |= ((qd & 0x2) >> 1) << 15
        zc |= ((qd & 0x4) >> 2) << 15
        za |= ((qd & 0x8) >> 3) << 31
        zb |= ((qd & 0x10) >> 4) << 31
        zc |= ((qd & 0x20) >> 5) << 31

        tl.store(q_weight_ptr + base, za.to(tl.int32), mask=mask)
        tl.store(q_weight_ptr + base + cols, zb.to(tl.int32), mask=mask)
        tl.store(q_weight_ptr + base + 2 * cols, zc.to(tl.int32), mask=mask)


def _index(value, name):
    try:
        return operator.index(value)
    except TypeError:
        raise TypeError(f"{name} must be an integer") from None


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
    logger.debug("GEMS_ENFLAME GPTQ_SHUFFLE")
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
    if rows == 0 or cols == 0 or bit == 8:
        return

    device = q_weight.device
    with runtime.torch_device_fn.device(device):
        if bit in (2, 4):
            num_words = rows * cols

            def grid(meta):
                return (min(triton.cdiv(num_words, meta["BLOCK_SIZE"]), _MAX_GRID_X),)

            _gptq_shuffle_2_4_kernel[grid](
                q_weight,
                num_words,
                BIT=bit,
            )
        else:
            num_groups = rows // 3
            total_items = num_groups * cols

            def grid(meta):
                num_blocks = num_groups * triton.cdiv(cols, meta["BLOCK_SIZE"])
                return (min(num_blocks, _MAX_GRID_X),)

            _gptq_shuffle_3bit_kernel[grid](
                q_weight,
                cols,
                total_items,
            )


__all__ = ["gptq_shuffle"]
