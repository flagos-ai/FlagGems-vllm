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

"""Materialize paged KV blocks in block-table order for attention consumers."""

import torch
import triton
import triton.language as tl

from flaggems_vllm.runtime import torch_device_fn

_GRID_DIM = 48


@triton.jit(
    do_not_specialize=[
        "total_work",
        "num_blocks",
        "blocks_per_seq",
        "table_stride_0",
        "table_stride_1",
        "cache_stride_0",
        "cache_stride_1",
        "cache_stride_2",
    ]
)
def _paged_kv_block_gather_kernel(
    cache,
    block_table,
    out,
    num_blocks,
    total_work,
    blocks_per_seq,
    table_stride_0,
    table_stride_1,
    cache_stride_0,
    cache_stride_1,
    cache_stride_2,
    HEAD_DIM: tl.constexpr,
    BLOCK_ELEMS: tl.constexpr,
    TILE: tl.constexpr,
    TABLE_LINEAR: tl.constexpr,
    CACHE_CONTIG: tl.constexpr,
    CACHE_AFFINE: tl.constexpr,
):
    pid = tl.program_id(0)
    stride = tl.num_programs(0)
    step = 12 * stride
    for work_id in range(pid, total_work, step):
        w1 = work_id + 1 * stride
        w2 = work_id + 2 * stride
        w3 = work_id + 3 * stride
        w4 = work_id + 4 * stride
        w5 = work_id + 5 * stride
        w6 = work_id + 6 * stride
        w7 = work_id + 7 * stride
        w8 = work_id + 8 * stride
        w9 = work_id + 9 * stride
        w10 = work_id + 10 * stride
        w11 = work_id + 11 * stride
        w1_s = tl.where(w1 < total_work, w1, work_id)
        w2_s = tl.where(w2 < total_work, w2, work_id)
        w3_s = tl.where(w3 < total_work, w3, work_id)
        w4_s = tl.where(w4 < total_work, w4, work_id)
        w5_s = tl.where(w5 < total_work, w5, work_id)
        w6_s = tl.where(w6 < total_work, w6, work_id)
        w7_s = tl.where(w7 < total_work, w7, work_id)
        w8_s = tl.where(w8 < total_work, w8, work_id)
        w9_s = tl.where(w9 < total_work, w9, work_id)
        w10_s = tl.where(w10 < total_work, w10, work_id)
        w11_s = tl.where(w11 < total_work, w11, work_id)
        if TABLE_LINEAR:
            p0 = tl.load(block_table + work_id)
            p1 = tl.load(block_table + w1_s)
            p2 = tl.load(block_table + w2_s)
            p3 = tl.load(block_table + w3_s)
            p4 = tl.load(block_table + w4_s)
            p5 = tl.load(block_table + w5_s)
            p6 = tl.load(block_table + w6_s)
            p7 = tl.load(block_table + w7_s)
            p8 = tl.load(block_table + w8_s)
            p9 = tl.load(block_table + w9_s)
            p10 = tl.load(block_table + w10_s)
            p11 = tl.load(block_table + w11_s)
        else:
            seq0 = work_id // blocks_per_seq
            slot0 = work_id - seq0 * blocks_per_seq
            p0 = tl.load(block_table + seq0 * table_stride_0 + slot0 * table_stride_1)
            seq1 = w1_s // blocks_per_seq
            slot1 = w1_s - seq1 * blocks_per_seq
            p1 = tl.load(block_table + seq1 * table_stride_0 + slot1 * table_stride_1)
            seq2 = w2_s // blocks_per_seq
            slot2 = w2_s - seq2 * blocks_per_seq
            p2 = tl.load(block_table + seq2 * table_stride_0 + slot2 * table_stride_1)
            seq3 = w3_s // blocks_per_seq
            slot3 = w3_s - seq3 * blocks_per_seq
            p3 = tl.load(block_table + seq3 * table_stride_0 + slot3 * table_stride_1)
            seq4 = w4_s // blocks_per_seq
            slot4 = w4_s - seq4 * blocks_per_seq
            p4 = tl.load(block_table + seq4 * table_stride_0 + slot4 * table_stride_1)
            seq5 = w5_s // blocks_per_seq
            slot5 = w5_s - seq5 * blocks_per_seq
            p5 = tl.load(block_table + seq5 * table_stride_0 + slot5 * table_stride_1)
            seq6 = w6_s // blocks_per_seq
            slot6 = w6_s - seq6 * blocks_per_seq
            p6 = tl.load(block_table + seq6 * table_stride_0 + slot6 * table_stride_1)
            seq7 = w7_s // blocks_per_seq
            slot7 = w7_s - seq7 * blocks_per_seq
            p7 = tl.load(block_table + seq7 * table_stride_0 + slot7 * table_stride_1)
            seq8 = w8_s // blocks_per_seq
            slot8 = w8_s - seq8 * blocks_per_seq
            p8 = tl.load(block_table + seq8 * table_stride_0 + slot8 * table_stride_1)
            seq9 = w9_s // blocks_per_seq
            slot9 = w9_s - seq9 * blocks_per_seq
            p9 = tl.load(block_table + seq9 * table_stride_0 + slot9 * table_stride_1)
            seq10 = w10_s // blocks_per_seq
            slot10 = w10_s - seq10 * blocks_per_seq
            p10 = tl.load(
                block_table + seq10 * table_stride_0 + slot10 * table_stride_1
            )
            seq11 = w11_s // blocks_per_seq
            slot11 = w11_s - seq11 * blocks_per_seq
            p11 = tl.load(
                block_table + seq11 * table_stride_0 + slot11 * table_stride_1
            )
        valid0 = (p0 >= 0) & (p0 < num_blocks)
        valid1 = (p1 >= 0) & (p1 < num_blocks)
        valid2 = (p2 >= 0) & (p2 < num_blocks)
        valid3 = (p3 >= 0) & (p3 < num_blocks)
        valid4 = (p4 >= 0) & (p4 < num_blocks)
        valid5 = (p5 >= 0) & (p5 < num_blocks)
        valid6 = (p6 >= 0) & (p6 < num_blocks)
        valid7 = (p7 >= 0) & (p7 < num_blocks)
        valid8 = (p8 >= 0) & (p8 < num_blocks)
        valid9 = (p9 >= 0) & (p9 < num_blocks)
        valid10 = (p10 >= 0) & (p10 < num_blocks)
        valid11 = (p11 >= 0) & (p11 < num_blocks)
        base0 = tl.where(valid0, p0, 0) * cache_stride_0
        base1 = tl.where(valid1, p1, 0) * cache_stride_0
        base2 = tl.where(valid2, p2, 0) * cache_stride_0
        base3 = tl.where(valid3, p3, 0) * cache_stride_0
        base4 = tl.where(valid4, p4, 0) * cache_stride_0
        base5 = tl.where(valid5, p5, 0) * cache_stride_0
        base6 = tl.where(valid6, p6, 0) * cache_stride_0
        base7 = tl.where(valid7, p7, 0) * cache_stride_0
        base8 = tl.where(valid8, p8, 0) * cache_stride_0
        base9 = tl.where(valid9, p9, 0) * cache_stride_0
        base10 = tl.where(valid10, p10, 0) * cache_stride_0
        base11 = tl.where(valid11, p11, 0) * cache_stride_0
        if BLOCK_ELEMS == TILE:
            idx = tl.arange(0, TILE)
            if CACHE_CONTIG:
                src0 = cache + base0 + idx
                src1 = cache + base1 + idx
                src2 = cache + base2 + idx
                src3 = cache + base3 + idx
                src4 = cache + base4 + idx
                src5 = cache + base5 + idx
                src6 = cache + base6 + idx
                src7 = cache + base7 + idx
                src8 = cache + base8 + idx
                src9 = cache + base9 + idx
                src10 = cache + base10 + idx
                src11 = cache + base11 + idx
            elif CACHE_AFFINE:
                src0 = cache + base0 + idx * cache_stride_2
                src1 = cache + base1 + idx * cache_stride_2
                src2 = cache + base2 + idx * cache_stride_2
                src3 = cache + base3 + idx * cache_stride_2
                src4 = cache + base4 + idx * cache_stride_2
                src5 = cache + base5 + idx * cache_stride_2
                src6 = cache + base6 + idx * cache_stride_2
                src7 = cache + base7 + idx * cache_stride_2
                src8 = cache + base8 + idx * cache_stride_2
                src9 = cache + base9 + idx * cache_stride_2
                src10 = cache + base10 + idx * cache_stride_2
                src11 = cache + base11 + idx * cache_stride_2
            else:
                row = idx // HEAD_DIM
                col = idx % HEAD_DIM
                src0 = cache + base0 + row * cache_stride_1 + col * cache_stride_2
                src1 = cache + base1 + row * cache_stride_1 + col * cache_stride_2
                src2 = cache + base2 + row * cache_stride_1 + col * cache_stride_2
                src3 = cache + base3 + row * cache_stride_1 + col * cache_stride_2
                src4 = cache + base4 + row * cache_stride_1 + col * cache_stride_2
                src5 = cache + base5 + row * cache_stride_1 + col * cache_stride_2
                src6 = cache + base6 + row * cache_stride_1 + col * cache_stride_2
                src7 = cache + base7 + row * cache_stride_1 + col * cache_stride_2
                src8 = cache + base8 + row * cache_stride_1 + col * cache_stride_2
                src9 = cache + base9 + row * cache_stride_1 + col * cache_stride_2
                src10 = cache + base10 + row * cache_stride_1 + col * cache_stride_2
                src11 = cache + base11 + row * cache_stride_1 + col * cache_stride_2
            dst0 = out + work_id * BLOCK_ELEMS + idx
            dst1 = out + w1_s * BLOCK_ELEMS + idx
            dst2 = out + w2_s * BLOCK_ELEMS + idx
            dst3 = out + w3_s * BLOCK_ELEMS + idx
            dst4 = out + w4_s * BLOCK_ELEMS + idx
            dst5 = out + w5_s * BLOCK_ELEMS + idx
            dst6 = out + w6_s * BLOCK_ELEMS + idx
            dst7 = out + w7_s * BLOCK_ELEMS + idx
            dst8 = out + w8_s * BLOCK_ELEMS + idx
            dst9 = out + w9_s * BLOCK_ELEMS + idx
            dst10 = out + w10_s * BLOCK_ELEMS + idx
            dst11 = out + w11_s * BLOCK_ELEMS + idx
            if (
                valid0
                & valid1
                & valid2
                & valid3
                & valid4
                & valid5
                & valid6
                & valid7
                & valid8
                & valid9
                & valid10
                & valid11
            ):
                values0 = tl.load(src0)
                values1 = tl.load(src1)
                values2 = tl.load(src2)
                values3 = tl.load(src3)
                values4 = tl.load(src4)
                values5 = tl.load(src5)
                values6 = tl.load(src6)
                values7 = tl.load(src7)
                values8 = tl.load(src8)
                values9 = tl.load(src9)
                values10 = tl.load(src10)
                values11 = tl.load(src11)
                tl.store(dst0, values0)
                tl.store(dst1, values1)
                tl.store(dst2, values2)
                tl.store(dst3, values3)
                tl.store(dst4, values4)
                tl.store(dst5, values5)
                tl.store(dst6, values6)
                tl.store(dst7, values7)
                tl.store(dst8, values8)
                tl.store(dst9, values9)
                tl.store(dst10, values10)
                tl.store(dst11, values11)
            else:
                zeros = tl.zeros([TILE], dtype=cache.dtype.element_ty)
                # Invalid physical block ids produce deterministic zero-filled output.
                values0 = tl.load(src0)
                tl.store(dst0, tl.where(valid0, values0, zeros))
                values1 = tl.load(src1)
                tl.store(dst1, tl.where(valid1, values1, zeros))
                values2 = tl.load(src2)
                tl.store(dst2, tl.where(valid2, values2, zeros))
                values3 = tl.load(src3)
                tl.store(dst3, tl.where(valid3, values3, zeros))
                values4 = tl.load(src4)
                tl.store(dst4, tl.where(valid4, values4, zeros))
                values5 = tl.load(src5)
                tl.store(dst5, tl.where(valid5, values5, zeros))
                values6 = tl.load(src6)
                tl.store(dst6, tl.where(valid6, values6, zeros))
                values7 = tl.load(src7)
                tl.store(dst7, tl.where(valid7, values7, zeros))
                values8 = tl.load(src8)
                tl.store(dst8, tl.where(valid8, values8, zeros))
                values9 = tl.load(src9)
                tl.store(dst9, tl.where(valid9, values9, zeros))
                values10 = tl.load(src10)
                tl.store(dst10, tl.where(valid10, values10, zeros))
                values11 = tl.load(src11)
                tl.store(dst11, tl.where(valid11, values11, zeros))
        else:
            for offset in range(0, BLOCK_ELEMS, TILE):
                idx = offset + tl.arange(0, TILE)
                mask = idx < BLOCK_ELEMS
                if CACHE_CONTIG:
                    src0 = cache + base0 + idx
                    src1 = cache + base1 + idx
                    src2 = cache + base2 + idx
                    src3 = cache + base3 + idx
                    src4 = cache + base4 + idx
                    src5 = cache + base5 + idx
                    src6 = cache + base6 + idx
                    src7 = cache + base7 + idx
                    src8 = cache + base8 + idx
                    src9 = cache + base9 + idx
                    src10 = cache + base10 + idx
                    src11 = cache + base11 + idx
                elif CACHE_AFFINE:
                    src0 = cache + base0 + idx * cache_stride_2
                    src1 = cache + base1 + idx * cache_stride_2
                    src2 = cache + base2 + idx * cache_stride_2
                    src3 = cache + base3 + idx * cache_stride_2
                    src4 = cache + base4 + idx * cache_stride_2
                    src5 = cache + base5 + idx * cache_stride_2
                    src6 = cache + base6 + idx * cache_stride_2
                    src7 = cache + base7 + idx * cache_stride_2
                    src8 = cache + base8 + idx * cache_stride_2
                    src9 = cache + base9 + idx * cache_stride_2
                    src10 = cache + base10 + idx * cache_stride_2
                    src11 = cache + base11 + idx * cache_stride_2
                else:
                    row = idx // HEAD_DIM
                    col = idx % HEAD_DIM
                    src0 = cache + base0 + row * cache_stride_1 + col * cache_stride_2
                    src1 = cache + base1 + row * cache_stride_1 + col * cache_stride_2
                    src2 = cache + base2 + row * cache_stride_1 + col * cache_stride_2
                    src3 = cache + base3 + row * cache_stride_1 + col * cache_stride_2
                    src4 = cache + base4 + row * cache_stride_1 + col * cache_stride_2
                    src5 = cache + base5 + row * cache_stride_1 + col * cache_stride_2
                    src6 = cache + base6 + row * cache_stride_1 + col * cache_stride_2
                    src7 = cache + base7 + row * cache_stride_1 + col * cache_stride_2
                    src8 = cache + base8 + row * cache_stride_1 + col * cache_stride_2
                    src9 = cache + base9 + row * cache_stride_1 + col * cache_stride_2
                    src10 = cache + base10 + row * cache_stride_1 + col * cache_stride_2
                    src11 = cache + base11 + row * cache_stride_1 + col * cache_stride_2
                dst0 = out + work_id * BLOCK_ELEMS + idx
                dst1 = out + w1_s * BLOCK_ELEMS + idx
                dst2 = out + w2_s * BLOCK_ELEMS + idx
                dst3 = out + w3_s * BLOCK_ELEMS + idx
                dst4 = out + w4_s * BLOCK_ELEMS + idx
                dst5 = out + w5_s * BLOCK_ELEMS + idx
                dst6 = out + w6_s * BLOCK_ELEMS + idx
                dst7 = out + w7_s * BLOCK_ELEMS + idx
                dst8 = out + w8_s * BLOCK_ELEMS + idx
                dst9 = out + w9_s * BLOCK_ELEMS + idx
                dst10 = out + w10_s * BLOCK_ELEMS + idx
                dst11 = out + w11_s * BLOCK_ELEMS + idx
                zeros = tl.zeros([TILE], dtype=cache.dtype.element_ty)
                values0 = tl.load(src0, mask=mask, other=0)
                tl.store(dst0, tl.where(valid0, values0, zeros), mask=mask)
                values1 = tl.load(src1, mask=mask, other=0)
                tl.store(dst1, tl.where(valid1, values1, zeros), mask=mask)
                values2 = tl.load(src2, mask=mask, other=0)
                tl.store(dst2, tl.where(valid2, values2, zeros), mask=mask)
                values3 = tl.load(src3, mask=mask, other=0)
                tl.store(dst3, tl.where(valid3, values3, zeros), mask=mask)
                values4 = tl.load(src4, mask=mask, other=0)
                tl.store(dst4, tl.where(valid4, values4, zeros), mask=mask)
                values5 = tl.load(src5, mask=mask, other=0)
                tl.store(dst5, tl.where(valid5, values5, zeros), mask=mask)
                values6 = tl.load(src6, mask=mask, other=0)
                tl.store(dst6, tl.where(valid6, values6, zeros), mask=mask)
                values7 = tl.load(src7, mask=mask, other=0)
                tl.store(dst7, tl.where(valid7, values7, zeros), mask=mask)
                values8 = tl.load(src8, mask=mask, other=0)
                tl.store(dst8, tl.where(valid8, values8, zeros), mask=mask)
                values9 = tl.load(src9, mask=mask, other=0)
                tl.store(dst9, tl.where(valid9, values9, zeros), mask=mask)
                values10 = tl.load(src10, mask=mask, other=0)
                tl.store(dst10, tl.where(valid10, values10, zeros), mask=mask)
                values11 = tl.load(src11, mask=mask, other=0)
                tl.store(dst11, tl.where(valid11, values11, zeros), mask=mask)


def paged_kv_block_gather(
    cache: torch.Tensor, block_table: torch.Tensor
) -> torch.Tensor:
    """Return [seqs, blocks/seq, block_size, head_dim]; invalid ids yield zeros."""
    if cache.ndim != 3 or block_table.ndim != 2:
        raise ValueError("Expected cache [blocks, size, dim], table [seqs, blocks/seq]")
    if cache.device != block_table.device:
        raise ValueError("cache and block_table must use the same device")
    if block_table.dtype not in (torch.int32, torch.int64):
        raise ValueError("block_table must contain int32 or int64 block indices")
    if cache.layout != torch.strided or block_table.layout != torch.strided:
        raise NotImplementedError("paged_kv_block_gather requires strided tensors")
    num_blocks, block_size, head_dim = cache.shape
    num_seqs, blocks_per_seq = block_table.shape
    out = torch.empty(
        (num_seqs, blocks_per_seq, block_size, head_dim),
        dtype=cache.dtype,
        device=cache.device,
    )
    if out.numel() == 0:
        return out
    if num_blocks == 0:
        raise ValueError("cannot gather from an empty cache")
    block_elems = block_size * head_dim
    tile = min(triton.next_power_of_2(block_elems), 8192)
    total_work = num_seqs * blocks_per_seq
    table_linear = (
        block_table.stride(1) == 1 and block_table.stride(0) == blocks_per_seq
    )
    cache_contig = cache.stride(2) == 1 and cache.stride(1) == head_dim
    cache_affine = cache.stride(1) == head_dim * cache.stride(2)
    with torch_device_fn.device(cache.device):
        _paged_kv_block_gather_kernel[(min(_GRID_DIM, total_work),)](
            cache,
            block_table,
            out,
            num_blocks,
            total_work,
            blocks_per_seq,
            block_table.stride(0),
            block_table.stride(1),
            cache.stride(0),
            cache.stride(1),
            cache.stride(2),
            HEAD_DIM=head_dim,
            BLOCK_ELEMS=block_elems,
            TILE=tile,
            TABLE_LINEAR=table_linear,
            CACHE_CONTIG=cache_contig,
            CACHE_AFFINE=cache_affine,
            num_warps=2,
        )
    return out


__all__ = ["paged_kv_block_gather"]
