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

"""T-Head PPU (ZW810E) multi-stage AIU decode implementation of ``flash_mla``."""

import functools
import logging
import math

import torch
import triton
import triton.language as tl

from flaggems_vllm.ops.flash_mla import _force_triton_flash_mla
from flaggems_vllm.ops.flash_mla import flash_mla as flash_mla_generic
from flaggems_vllm.ops.flash_mla import prepare_flash_mla_decode
from flaggems_vllm.runtime import torch_device_fn

try:
    from triton.experimental.tle import language as _tle
    from triton.experimental.tle.language import gpu as tle_gpu

    _HAS_TLE = True
except Exception:  # pragma: no cover - backend without TLE
    _tle = None
    tle_gpu = None
    _HAS_TLE = False

logger = logging.getLogger(__name__)


@functools.lru_cache(maxsize=1)
def has_aiu_tle() -> bool:
    """True when the installed FlagTree runtime exposes PPU AIU TLE ops."""
    if not _HAS_TLE or tle_gpu is None:
        return False
    return all(
        hasattr(tle_gpu, name)
        for name in ("alloc", "aiu_shared_layout", "copy", "async_wait_group", "dot")
    )


@triton.jit
def _async_load_2d(
    base,
    stride_row,
    col_off: tl.constexpr,
    rows: tl.constexpr,
    cols: tl.constexpr,
    total_cols: tl.constexpr,
):
    return _tle.load(
        tl.make_block_ptr(
            base,
            shape=(rows, total_cols),
            strides=(stride_row, 1),
            offsets=(0, col_off),
            block_shape=(rows, cols),
            order=(1, 0),
        ),
        is_async=True,
    )


@triton.jit
def _store_aiu_norm(
    O_ptr, row_base, acc, inv, col_off: tl.constexpr, cols: tl.constexpr
):
    offs = col_off + tl.arange(0, cols)
    tl.store(O_ptr + row_base + offs[None, :], (acc * inv).to(O_ptr.dtype.element_ty))


@triton.jit
def _flash_mla_ms_kernel(
    Q_ptr,
    Kv_cache,
    Req_to_tokens,
    B_seq_len,
    O_ptr,
    sm_scale,
    stride_q_bs,
    stride_q_h,
    stride_kv_bs,
    stride_req_to_tokens_bs,
    stride_o_b,
    stride_o_h,
    stride_o_s,
    BLOCK_H: tl.constexpr,
    NS: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    HEAD_DIM_V: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    cur_head_id = tl.program_id(0)
    cur_batch_id = tl.program_id(1)
    cur_head = cur_head_id * BLOCK_H + tl.arange(0, BLOCK_H)
    Req_to_tokens += stride_req_to_tokens_bs * cur_batch_id
    q_base = Q_ptr + cur_batch_id * stride_q_bs + cur_head_id * BLOCK_H * stride_q_h
    seq_len = tl.load(B_seq_len + cur_batch_id)
    n_pages = tl.cdiv(seq_len, PAGE_SIZE)
    o_row = cur_batch_id * stride_o_b + cur_head[:, None] * stride_o_h
    b_sum = tl.zeros([BLOCK_H, PAGE_SIZE], dtype=tl.float32)

    if BLOCK_H == 128:
        DOT_WARPS: tl.constexpr = (4, 4)
        q_pe = _async_load_2d(
            q_base, stride_q_h, HEAD_DIM_V, BLOCK_H, HEAD_DIM - HEAD_DIM_V, HEAD_DIM
        )
        q0 = _async_load_2d(q_base, stride_q_h, 0, BLOCK_H, 256, HEAD_DIM)
        q1 = _async_load_2d(q_base, stride_q_h, 256, BLOCK_H, 256, HEAD_DIM)
        kpe_buf = tle_gpu.alloc(
            (PAGE_SIZE, HEAD_DIM - HEAD_DIM_V),
            tl.bfloat16,
            layout=tle_gpu.aiu_shared_layout(
                (PAGE_SIZE, HEAD_DIM - HEAD_DIM_V), tl.bfloat16, 16, (1, 0)
            ),
        )
        kc0 = tle_gpu.alloc(
            (PAGE_SIZE, 256),
            tl.bfloat16,
            layout=tle_gpu.aiu_shared_layout((PAGE_SIZE, 256), tl.bfloat16, 16, (1, 0)),
        )
        kc1 = tle_gpu.alloc(
            (PAGE_SIZE, 256),
            tl.bfloat16,
            layout=tle_gpu.aiu_shared_layout((PAGE_SIZE, 256), tl.bfloat16, 16, (1, 0)),
        )
        acc0 = tl.zeros([BLOCK_H, 256], dtype=tl.float32)
        acc1 = tl.zeros([BLOCK_H, 256], dtype=tl.float32)
        page = tl.load(Req_to_tokens).to(tl.int64)
        base = Kv_cache + page * PAGE_SIZE * stride_kv_bs
        tle_gpu.copy(
            base,
            kpe_buf,
            (PAGE_SIZE, stride_kv_bs),
            offsets=(0, HEAD_DIM_V),
            is_async=True,
        )
        tle_gpu.copy(
            base, kc0, (PAGE_SIZE, stride_kv_bs), offsets=(0, 0), is_async=True
        )
        tle_gpu.copy(
            base, kc1, (PAGE_SIZE, stride_kv_bs), offsets=(0, 256), is_async=True
        )
        for pidx in tl.range(0, n_pages, num_stages=1):
            np_ = tl.minimum(pidx + 1, n_pages - 1)
            next_base = (
                Kv_cache
                + tl.load(Req_to_tokens + np_).to(tl.int64) * PAGE_SIZE * stride_kv_bs
            )
            tle_gpu.async_wait_group(1)
            qk = tle_gpu.dot(
                q0,
                tl.trans(kc0.load()),
                mma_warps=DOT_WARPS,
                trans_view=True,
                k_chunk=32,
            )
            tle_gpu.async_wait_group(0)
            qk = tle_gpu.dot(
                q1,
                tl.trans(kc1.load()),
                acc=qk,
                mma_warps=DOT_WARPS,
                trans_view=True,
                k_chunk=32,
            )
            qk2 = tle_gpu.dot(
                q_pe,
                tl.trans(kpe_buf.load()),
                acc=qk,
                mma_warps=DOT_WARPS,
                trans_view=True,
            )
            tle_gpu.copy(
                next_base,
                kpe_buf,
                (PAGE_SIZE, stride_kv_bs),
                offsets=(0, HEAD_DIM_V),
                is_async=True,
            )
            offs_n = pidx * PAGE_SIZE + tl.arange(0, PAGE_SIZE)
            # Scale is pre-multiplied by log2(e) on host so exp2 avoids tl.exp lowering.
            b = tl.where((offs_n < seq_len)[None, :], tl.exp2(qk2 * sm_scale), 0.0)
            bf = b.to(tl.bfloat16)
            acc0 = tle_gpu.dot(
                bf, kc0.load(), acc=acc0, mma_warps=DOT_WARPS, b_inline=4
            )
            tle_gpu.copy(
                next_base, kc0, (PAGE_SIZE, stride_kv_bs), offsets=(0, 0), is_async=True
            )
            acc1 = tle_gpu.dot(
                bf, kc1.load(), acc=acc1, mma_warps=DOT_WARPS, b_inline=4
            )
            tle_gpu.copy(
                next_base,
                kc1,
                (PAGE_SIZE, stride_kv_bs),
                offsets=(0, 256),
                is_async=True,
            )
            b_sum += b
        e_sum = tl.sum(b_sum, 1)
        inv = tl.where(e_sum > 0, 1.0 / e_sum, 0.0)[:, None]
        _store_aiu_norm(O_ptr, o_row, acc0, inv, 0, 256)
        _store_aiu_norm(O_ptr, o_row, acc1, inv, 256, 256)
        tle_gpu.async_wait_group(0)
    else:
        # Keep warp tile geometry tied to BLOCK_H so the pipeliner stays valid.
        DOT_WARPS: tl.constexpr = (2, 4) if BLOCK_H == 32 else (4, 4)
        q_nope = _async_load_2d(q_base, stride_q_h, 0, BLOCK_H, HEAD_DIM_V, HEAD_DIM)
        q_pe = _async_load_2d(
            q_base, stride_q_h, HEAD_DIM_V, BLOCK_H, HEAD_DIM - HEAD_DIM_V, HEAD_DIM
        )
        acc = tl.zeros([BLOCK_H, HEAD_DIM_V], dtype=tl.float32)
        page_pf = tl.load(Req_to_tokens).to(tl.int64)
        for pidx in tl.range(0, n_pages, num_stages=NS):
            page = page_pf
            page_pf = tl.load(Req_to_tokens + tl.minimum(pidx + 1, n_pages - 1)).to(
                tl.int64
            )
            base = Kv_cache + page * PAGE_SIZE * stride_kv_bs
            k_c = _async_load_2d(base, stride_kv_bs, 0, PAGE_SIZE, HEAD_DIM_V, HEAD_DIM)
            k_pe = _async_load_2d(
                base,
                stride_kv_bs,
                HEAD_DIM_V,
                PAGE_SIZE,
                HEAD_DIM - HEAD_DIM_V,
                HEAD_DIM,
            )
            qk = tle_gpu.dot(
                q_nope, tl.trans(k_c), mma_warps=DOT_WARPS, trans_view=True, k_chunk=32
            )
            qk = tle_gpu.dot(
                q_pe, tl.trans(k_pe), acc=qk, mma_warps=DOT_WARPS, trans_view=True
            )
            offs_n = pidx * PAGE_SIZE + tl.arange(0, PAGE_SIZE)
            b = tl.where((offs_n < seq_len)[None, :], tl.exp2(qk * sm_scale), 0.0)
            # Windowed B reads (b_inline=4) prevent register spills in P@V.
            acc = tle_gpu.dot(
                b.to(tl.bfloat16), k_c, acc=acc, mma_warps=DOT_WARPS, b_inline=4
            )
            b_sum += b
        e_sum = tl.sum(b_sum, 1)
        inv = tl.where(e_sum > 0, 1.0 / e_sum, 0.0)[:, None]
        _store_aiu_norm(O_ptr, o_row, acc, inv, 0, HEAD_DIM_V)


def _ms_supported(
    block_size: int,
    dv: int,
    d: int,
    h_q: int,
    *,
    s_q: int = 1,
    h_kv: int = 1,
    causal: bool = True,
) -> bool:
    return (
        causal
        and s_q == 1
        and h_kv == 1
        and dv == 512
        and d == 576
        and block_size >= 16
        and (block_size & (block_size - 1)) == 0
        and h_q % 32 == 0
    )


def flash_mla(
    q,
    block_table,
    blocked_k,
    max_seqlen_pad,
    block_size,
    b,
    s_q,
    cache_seqlens,
    h_q,
    h_kv,
    d,
    dv,
    causal,
):
    logger.debug("GEMS_THEAD FLASH_MLA")
    if (
        not _force_triton_flash_mla()
        and has_aiu_tle()
        and q.dtype == torch.bfloat16
        and blocked_k.dtype == torch.bfloat16
        and _ms_supported(block_size, dv, d, h_q, s_q=s_q, h_kv=h_kv, causal=causal)
    ):
        try:
            (
                batch_size,
                _,
                head_num,
                head_dim,
                q_c,
                blocked_k_c,
                block_table_c,
                cache_seqlens_c,
                sm_scale,
                o,
            ) = prepare_flash_mla_decode(
                q,
                block_table,
                blocked_k,
                b,
                s_q,
                cache_seqlens,
                h_q,
                h_kv,
                d,
                dv,
                causal,
                require_single_token=True,
                backend_tag="thead",
            )
            block_h = 128 if head_num % 128 == 0 else 32
            ns = 1 if block_h == 128 else 2
            nw = 8 if block_h == 32 else 16
            grid = (triton.cdiv(head_num, block_h), batch_size)
            with torch_device_fn.device(q_c.device):
                _flash_mla_ms_kernel[grid](
                    q_c,
                    blocked_k_c,
                    block_table_c,
                    cache_seqlens_c,
                    o,
                    sm_scale * math.log2(math.e),
                    q_c.stride(0),
                    q_c.stride(1),
                    blocked_k_c.stride(-2),
                    block_table_c.stride(0),
                    o.stride(0),
                    o.stride(1),
                    o.stride(2),
                    BLOCK_H=block_h,
                    NS=ns,
                    PAGE_SIZE=block_size,
                    HEAD_DIM_V=dv,
                    HEAD_DIM=head_dim,
                    num_warps=nw,
                    num_stages=1,
                )
            return o.view([batch_size, s_q, h_q, dv])
        except Exception as exc:  # noqa: BLE001 - fall back to portable kernel
            logger.warning(
                "flash_mla: ppu multi-stage path unavailable (%s); "
                "falling back to generic kernel",
                exc,
            )

    return flash_mla_generic(
        q,
        block_table,
        blocked_k,
        max_seqlen_pad,
        block_size,
        b,
        s_q,
        cache_seqlens,
        h_q,
        h_kv,
        d,
        dv,
        causal,
    )
