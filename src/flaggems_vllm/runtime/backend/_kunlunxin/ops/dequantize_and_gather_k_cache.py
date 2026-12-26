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

"""Kunlunxin specialization of ``dequantize_and_gather_k_cache``.

The generic kernel bitcasts the cached bytes to ``tl.float8e4nv`` and converts
with hardware FP8 instructions. The FlagTree XPU toolchain reports no supported
FP8 dtype (``type fp8e4nv not supported in this architecture``), so this
specialization decodes OCP E4M3FN in software, mirroring the Ascend backend.

Every load and store below is in-bounds by construction: ``nope_dim`` is a
multiple of ``quant_block`` and the rope copy only vectorizes full 64-lane
chunks. No ``mask=`` predicate is used for safety, because the XPU toolchain
does not reliably honor them.

The rope copy vectorizes full 64-lane chunks only: this toolchain emits 64-lane
vector stores even for shorter vectors, so a short store at the end of the row
would write up to 63 elements past it and corrupt the next token. The sub-64
remainder is copied scalar-wise, which is not widened.
"""

import logging
from typing import Optional

import torch
import triton
import triton.language as tl

from flaggems_vllm.runtime import torch_device_fn

logger = logging.getLogger(__name__)

_QUANT_BLOCK = 64
_NUM_WORKERS = 128


def _default_scale_slots(nope_dim: int) -> int:
    return triton.cdiv(nope_dim, _QUANT_BLOCK) + (
        1 if nope_dim % _QUANT_BLOCK == 0 else 0
    )


def _as_cache_2d(k_cache: torch.Tensor) -> torch.Tensor:
    if k_cache.ndim == 2:
        return k_cache
    if k_cache.ndim == 3:
        if k_cache.is_contiguous():
            return k_cache.view(k_cache.shape[0], -1)
        return k_cache.contiguous().view(k_cache.shape[0], -1)
    raise ValueError(f"k_cache must be 2D or 3D, got shape={tuple(k_cache.shape)}")


@triton.jit
def _e4m3_to_f32(u8):
    """OCP E4M3FN byte -> float32, without hardware FP8 support."""
    i = u8.to(tl.int32)
    e = (i >> 3) & 0x0F
    man = i & 0x07
    manf = man.to(tl.float32) * 0.125 + 1.0
    norm_bits = (e + 120) << 23
    normv = manf * norm_bits.to(tl.float32, bitcast=True)
    sub_bits = (man * 0 + 118) << 23
    subv = man.to(tl.float32) * sub_bits.to(tl.float32, bitcast=True)
    mag = tl.where(e == 0, subv, normv)
    # E4M3FN has no infinities: exponent 15 with mantissa 7 is NaN.
    mag = tl.where((e == 0x0F) & (man == 0x07), float("nan"), mag)
    neg = (i & 0x80) != 0
    return tl.where(neg, -mag, mag)


@triton.jit
def _gather_token(
    local_i,
    req_idx,
    start_pos,
    out_ptr,
    out_stride0,
    out_stride1,
    k_cache_ptr,
    block_table_ptr,
    offset,
    max_blocks_per_seq: tl.constexpr,
    nope_dim: tl.constexpr,
    rope_dim: tl.constexpr,
    rope_vec_dim: tl.constexpr,
    rope_tail_dim: tl.constexpr,
    scale_slots: tl.constexpr,
    quant_block: tl.constexpr,
    cache_block_size: tl.constexpr,
    token_data_size: tl.constexpr,
    cache_block_stride: tl.constexpr,
    n_quant_blocks: tl.constexpr,
    USE_WIDE: tl.constexpr,
    wide_dim: tl.constexpr,
):
    pos = start_pos + local_i
    block_in_seq = pos // cache_block_size
    pos_in_block = pos - block_in_seq * cache_block_size
    physical_block = tl.load(
        block_table_ptr + req_idx * max_blocks_per_seq + block_in_seq
    )
    cache_block = k_cache_ptr + physical_block.to(tl.int64) * cache_block_stride
    token_data = cache_block + pos_in_block * token_data_size
    scale_base = (
        cache_block + cache_block_size * token_data_size + pos_in_block * scale_slots
    )
    out_row = out_ptr + req_idx * out_stride0 + (offset + local_i) * out_stride1

    if USE_WIDE:
        # One power-of-two wide load/store per token: 64-lane chunks are slow
        # on this toolchain, while a single R-element vector amortizes the
        # per-instruction cost. The host guarantees wide_dim <= nope_dim +
        # rope_dim, wide_dim <= token_data_size and wide_dim // 64 <=
        # scale_slots, so every address below is in bounds.
        elem = tl.arange(0, wide_dim)
        x_u8 = tl.load(token_data + elem)
        encoded = tl.load(scale_base + elem // quant_block)
        x = _e4m3_to_f32(x_u8) * tl.exp2(encoded.to(tl.float32) - 127.0)
        rope_src = (token_data + nope_dim).to(tl.pointer_type(tl.bfloat16))
        rope_off = tl.maximum(elem - nope_dim, 0)
        rope_val = tl.load(rope_src + rope_off).to(tl.float32)
        v = tl.where(elem >= nope_dim, rope_val, x)
        tl.store(out_row + elem, v.to(tl.bfloat16))
        # The wide store covered [0, wide_dim); copy the rest of the rope.
        for rchunk in tl.static_range(0, (nope_dim + rope_dim - wide_dim) // 64):
            roffs = wide_dim + rchunk * 64 + tl.arange(0, 64)
            tl.store(out_row + roffs, tl.load(rope_src + (roffs - nope_dim)))
        for rj in tl.static_range(
            wide_dim + ((nope_dim + rope_dim - wide_dim) // 64) * 64,
            nope_dim + rope_dim,
        ):
            tl.store(out_row + rj, tl.load(rope_src + (rj - nope_dim)))
    else:
        # nope_dim % quant_block == 0 is enforced on the host, so every qblock
        # is full: no boundary mask is needed for the FP8 part.
        for qblock in tl.static_range(0, n_quant_blocks):
            qoffs = qblock * quant_block + tl.arange(0, quant_block)
            x_u8 = tl.load(token_data + qoffs)
            x_fp8 = _e4m3_to_f32(x_u8)
            encoded = tl.load(scale_base + qblock)
            scale = tl.exp2(encoded.to(tl.float32) - 127.0)
            tl.store(out_row + qoffs, (x_fp8 * scale).to(tl.bfloat16))

        # This toolchain emits 64-lane vector stores even for shorter vectors,
        # so only full 64-lane chunks may be vectorized: every chunk below ends
        # inside the row by construction. The sub-64 remainder stays scalar
        # because a short vector store would write up to 63 elements past the
        # row and corrupt the next token.
        rope_src = (token_data + nope_dim).to(tl.pointer_type(tl.bfloat16))
        for rchunk in tl.static_range(0, rope_vec_dim, 64):
            roffs = rchunk + tl.arange(0, 64)
            tl.store(
                out_row + nope_dim + roffs,
                tl.load(rope_src + roffs),
            )
        for rj in tl.static_range(0, rope_tail_dim):
            rv = tl.load(rope_src + rope_vec_dim + rj)
            tl.store(out_row + nope_dim + rope_vec_dim + rj, rv)


@triton.jit
def _dequantize_and_gather_k_cache_kernel(
    out_ptr,
    out_stride0,
    out_stride1,
    k_cache_ptr,
    seq_lens_ptr,
    block_table_ptr,
    offset,
    gather_lens_ptr,
    max_blocks_per_seq: tl.constexpr,
    nope_dim: tl.constexpr,
    rope_dim: tl.constexpr,
    rope_vec_dim: tl.constexpr,
    rope_tail_dim: tl.constexpr,
    scale_slots: tl.constexpr,
    quant_block: tl.constexpr,
    cache_block_size: tl.constexpr,
    token_data_size: tl.constexpr,
    cache_block_stride: tl.constexpr,
    num_workers: tl.constexpr,
    n_quant_blocks: tl.constexpr,
    HAVE_GATHER_LENS: tl.constexpr,
    USE_WIDE: tl.constexpr,
    wide_dim: tl.constexpr,
):
    req_idx = tl.program_id(0)
    worker_idx = tl.program_id(1)
    seq_len = tl.load(seq_lens_ptr + req_idx)
    if HAVE_GATHER_LENS:
        gather_len = tl.load(gather_lens_ptr + req_idx)
    else:
        gather_len = seq_len
    start_pos = seq_len - gather_len

    for local_i in range(worker_idx, gather_len, num_workers):
        _gather_token(
            local_i,
            req_idx,
            start_pos,
            out_ptr,
            out_stride0,
            out_stride1,
            k_cache_ptr,
            block_table_ptr,
            offset,
            max_blocks_per_seq,
            nope_dim,
            rope_dim,
            rope_vec_dim,
            rope_tail_dim,
            scale_slots,
            quant_block,
            cache_block_size,
            token_data_size,
            cache_block_stride,
            n_quant_blocks,
            USE_WIDE,
            wide_dim,
        )


def dequantize_and_gather_k_cache(
    out: torch.Tensor,
    k_cache: torch.Tensor,
    seq_lens: torch.Tensor,
    gather_lens: Optional[torch.Tensor],
    block_table: torch.Tensor,
    block_size: int,
    offset: int = 0,
    rope_dim: int = 64,
    nope_dim: Optional[int] = None,
    scale_slots: Optional[int] = None,
) -> None:
    logger.debug("GEMS_KUNLUNXIN DEQUANTIZE_AND_GATHER_K_CACHE")
    assert out.ndim == 3 and out.dtype == torch.bfloat16
    assert seq_lens.ndim == 1 and block_table.ndim == 2
    assert seq_lens.shape[0] == block_table.shape[0] <= out.shape[0]
    if offset < 0:
        raise ValueError(f"offset must be non-negative, got {offset}")

    output_dim = out.shape[-1]
    if nope_dim is None:
        nope_dim = output_dim - rope_dim
    if scale_slots is None:
        scale_slots = _default_scale_slots(nope_dim)

    # The software-decode kernel walks full quant blocks; a partial block would
    # need a boundary mask, which is not safe on this toolchain. Report it as
    # unsupported instead of risking an OOB access.
    if nope_dim % _QUANT_BLOCK != 0:
        raise NotImplementedError(
            "Kunlunxin dequantize_and_gather_k_cache requires "
            f"nope_dim % {_QUANT_BLOCK} == 0, got nope_dim={nope_dim}"
        )
    if nope_dim + rope_dim > output_dim:
        raise ValueError(
            f"nope_dim + rope_dim ({nope_dim + rope_dim}) exceeds "
            f"output_dim ({output_dim})"
        )

    n_quant_blocks = nope_dim // _QUANT_BLOCK
    if scale_slots < n_quant_blocks:
        raise ValueError(
            f"scale_slots ({scale_slots}) must cover all {n_quant_blocks} "
            "quantization blocks"
        )
    if k_cache.dtype != torch.uint8:
        raise ValueError(f"k_cache must be uint8, got {k_cache.dtype}")

    k_cache_2d = _as_cache_2d(k_cache)
    if k_cache_2d.stride(1) != 1:
        raise ValueError("k_cache rows must be contiguous")

    token_data_size = nope_dim + rope_dim * 2
    rope_vec_dim = (rope_dim // 64) * 64
    rope_tail_dim = rope_dim - rope_vec_dim

    # Wide path: a single power-of-two vector per token is far faster than
    # 64-lane chunks on this toolchain. It is usable only when it fits the
    # token data, the output row and the scale slots; every address the kernel
    # derives from wide_dim is then in bounds by construction.
    wide_dim = triton.next_power_of_2(nope_dim) if nope_dim > 0 else _QUANT_BLOCK
    use_wide = (
        nope_dim > 0
        and wide_dim <= nope_dim + rope_dim
        and wide_dim <= token_data_size
        and wide_dim // _QUANT_BLOCK <= scale_slots
    )
    if not use_wide:
        wide_dim = _QUANT_BLOCK

    block_bytes = block_size * token_data_size + block_size * scale_slots
    if k_cache_2d.shape[1] < block_bytes:
        raise ValueError(
            f"k_cache rows hold {k_cache_2d.shape[1]} bytes, but block_size="
            f"{block_size} with nope_dim={nope_dim}, rope_dim={rope_dim}, "
            f"scale_slots={scale_slots} needs {block_bytes}"
        )

    num_reqs = seq_lens.shape[0]
    if num_reqs == 0:
        return

    with torch_device_fn.device(out.device):
        _dequantize_and_gather_k_cache_kernel[(num_reqs, _NUM_WORKERS)](
            out,
            out.stride(0),
            out.stride(1),
            k_cache_2d,
            seq_lens,
            block_table,
            offset,
            gather_lens,
            block_table.shape[-1],
            nope_dim=nope_dim,
            rope_dim=rope_dim,
            rope_vec_dim=rope_vec_dim,
            rope_tail_dim=rope_tail_dim,
            scale_slots=scale_slots,
            quant_block=_QUANT_BLOCK,
            cache_block_size=block_size,
            token_data_size=token_data_size,
            cache_block_stride=k_cache_2d.stride(0),
            num_workers=_NUM_WORKERS,
            n_quant_blocks=n_quant_blocks,
            HAVE_GATHER_LENS=gather_lens is not None,
            USE_WIDE=use_wide,
            wide_dim=wide_dim,
        )


__all__ = ["dequantize_and_gather_k_cache"]
