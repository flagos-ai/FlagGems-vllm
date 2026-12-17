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

"""Ascend (NPU) decode implementation of ``flash_mla``."""

import logging

import torch
import triton
import triton.language as tl

try:
    import triton.experimental.tle as tle
    from triton.experimental.tle.language.dsa import (  # noqa: F401
        tile_alloc,
        tile_copy,
        tile_to_tensor,
    )

    _HAS_TLE_DSA = True
except ImportError:
    tle = None
    tile_alloc = None
    tile_copy = None
    tile_to_tensor = None
    _HAS_TLE_DSA = False

from flaggems_vllm.ops.flash_mla import prepare_flash_mla_decode
from flaggems_vllm.runtime import get_tuned_config, torch_device_fn
from flaggems_vllm.utils import libentry, libtuner
from flaggems_vllm.utils import triton_lang_extension as ext

logger = logging.getLogger(__name__)


@triton.jit
def _load_kv_slice(Kv_cache, row_idx, stride_kv_bs, v_offs, pe_offs, mask):
    base = Kv_cache + row_idx[:, None] * stride_kv_bs
    v = tl.load(
        base + v_offs, mask=mask[:, None], other=0.0, eviction_policy="evict_last"
    )
    pe = tl.load(
        base + pe_offs, mask=mask[:, None], other=0.0, eviction_policy="evict_last"
    )
    return v, pe


@triton.jit
def _load_kv_tile_contig(
    Kv_cache,
    Req_to_tokens,
    win_idx,
    end,
    stride_kv_bs,
    BLOCK_N: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    HEAD_DIM_V: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    """Page-segmented affine KV tile loader avoiding BiShengHIR scalar gather."""
    # Keep pointer arithmetic pure int64: BiShengHIR mis-encodes int64 + int32 offsets.
    tok0 = win_idx * BLOCK_N
    rows = tl.arange(0, BLOCK_N)
    row_valid = (tok0 + rows) < end
    v_offs = tl.arange(0, HEAD_DIM_V)[None, :]
    pe_offs = (HEAD_DIM_V + tl.arange(0, HEAD_DIM - HEAD_DIM_V))[None, :]
    off = tok0 % PAGE_SIZE
    page1 = tl.load(Req_to_tokens + tok0 // PAGE_SIZE)
    row1 = page1.to(tl.int64) * PAGE_SIZE + off + rows
    if PAGE_SIZE % BLOCK_N == 0:
        v_c, pe = _load_kv_slice(
            Kv_cache, row1, stride_kv_bs, v_offs, pe_offs, row_valid
        )
    else:
        seg1 = tl.minimum(PAGE_SIZE - off, BLOCK_N)
        in1 = rows < seg1
        page2 = tl.load(Req_to_tokens + (tok0 + seg1) // PAGE_SIZE)
        row2 = page2.to(tl.int64) * PAGE_SIZE + (rows - seg1)
        v1, pe1 = _load_kv_slice(
            Kv_cache, row1, stride_kv_bs, v_offs, pe_offs, in1 & row_valid
        )
        v2, pe2 = _load_kv_slice(
            Kv_cache, row2, stride_kv_bs, v_offs, pe_offs, (~in1) & row_valid
        )
        v_c = v1 + v2
        pe = pe1 + pe2
    return v_c, tl.trans(pe)


@libentry()
@libtuner(
    configs=get_tuned_config("flash_mla"),
    key=["PAGE_SIZE", "head_num", "seq_band"],
)
@triton.heuristics(
    values={
        "EVEN_H": lambda META: META["head_num"] % META["BLOCK_H"] == 0,
    }
)
@triton.jit
def flash_mla_attn_kernel(
    Q_ptr,
    Kv_cache,
    Req_to_tokens,
    B_seq_len,
    O,
    sm_scale,
    head_num,
    seq_band,
    stride_q_bs,
    stride_q_h,
    stride_kv_bs,
    stride_req_to_tokens_bs,
    stride_o_b,
    stride_o_h,
    stride_o_s,
    BLOCK_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
    EVEN_H: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    HEAD_DIM_V: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    UNROLL: tl.constexpr,
):
    cur_batch_id = ext.program_id(0)
    cur_head_id = ext.program_id(1)
    Req_to_tokens += stride_req_to_tokens_bs * cur_batch_id

    cur_head = cur_head_id * BLOCK_H + tl.arange(0, BLOCK_H)

    offs_d_ckv = tl.arange(0, HEAD_DIM_V)
    offs_q_nope = (
        cur_batch_id * stride_q_bs
        + cur_head[:, None] * stride_q_h
        + offs_d_ckv[None, :]
    )

    offs_d_kpe = tl.arange(HEAD_DIM_V, HEAD_DIM)
    offs_q_pe = (
        cur_batch_id * stride_q_bs
        + cur_head[:, None] * stride_q_h
        + offs_d_kpe[None, :]
    )

    if EVEN_H:
        q_nope = tl.load(Q_ptr + offs_q_nope, eviction_policy="evict_last")
        q_pe = tl.load(Q_ptr + offs_q_pe, eviction_policy="evict_last")
    else:
        mask_head = cur_head < head_num
        q_nope = tl.load(
            Q_ptr + offs_q_nope, mask=mask_head[:, None], eviction_policy="evict_last"
        )
        q_pe = tl.load(
            Q_ptr + offs_q_pe, mask=mask_head[:, None], eviction_policy="evict_last"
        )

    e_max = tl.full([BLOCK_H], value=float("-inf"), dtype=tl.float32)
    e_sum = tl.zeros([BLOCK_H], dtype=tl.float32)
    acc = tl.zeros([BLOCK_H, HEAD_DIM_V], dtype=tl.float32)

    cur_batch_seq_len = tl.load(B_seq_len + cur_batch_id)
    loop_time = (cur_batch_seq_len + BLOCK_N - 1) // BLOCK_N
    offs_n = tl.arange(0, BLOCK_N)
    for i in tl.range(0, loop_time, loop_unroll_factor=UNROLL):
        v_c, k_pe = _load_kv_tile_contig(
            Kv_cache,
            Req_to_tokens,
            i,
            cur_batch_seq_len,
            stride_kv_bs,
            BLOCK_N,
            PAGE_SIZE,
            HEAD_DIM_V,
            HEAD_DIM,
        )
        k_c = tl.trans(v_c)

        qk = tl.dot(q_nope, k_c)  # qk_nope

        qk = tl.dot(q_pe, k_pe, acc=qk)  # qk_rope
        qk *= sm_scale

        mask_kv = (i * BLOCK_N + offs_n) < cur_batch_seq_len
        qk = tl.where(mask_kv[None, :], qk, float("-inf"))

        n_e_max = tl.maximum(tl.max(qk, 1), e_max)
        re_scale = tl.exp(e_max - n_e_max)
        p = tl.exp(qk - n_e_max[:, None])
        acc *= re_scale[:, None]
        acc = tl.dot(p.to(v_c.dtype), v_c, acc=acc)

        e_sum = e_sum * re_scale + tl.sum(p, 1)
        e_max = n_e_max

    offs_o = (
        cur_batch_id * stride_o_b + cur_head[:, None] * stride_o_h + offs_d_ckv[None, :]
    )
    if EVEN_H:
        tl.store(
            O + offs_o,
            acc / e_sum[:, None],
        )
    else:
        tl.store(
            O + offs_o,
            acc / e_sum[:, None],
            mask=mask_head[:, None],
        )


@triton.jit
def _l1_stage_pair(
    base,
    stride_row,
    n_buf,
    p_buf,
    ROWS: tl.constexpr,
    HEAD_DIM_V: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    tile_copy(
        tl.make_block_ptr(
            base, (ROWS, HEAD_DIM), (stride_row, 1), (0, 0), (ROWS, HEAD_DIM_V), (1, 0)
        ),
        n_buf,
        [ROWS, HEAD_DIM_V],
    )
    tile_copy(
        tl.make_block_ptr(
            base + HEAD_DIM_V,
            (ROWS, HEAD_DIM),
            (stride_row, 1),
            (0, 0),
            (ROWS, HEAD_DIM - HEAD_DIM_V),
            (1, 0),
        ),
        p_buf,
        [ROWS, HEAD_DIM - HEAD_DIM_V],
    )


@triton.jit
def _l1_attn_step(
    qn_l1,
    qp_l1,
    kn_buf,
    kp_buf,
    acc,
    e_sum,
    tok_base,
    offs_n,
    cur_batch_seq_len,
    sm_scale,
    weight_mask,
):
    qk = tl.dot(
        tile_to_tensor(qn_l1, writable=False),
        tl.trans(tile_to_tensor(kn_buf, writable=False)),
    )
    qk = tl.dot(
        tile_to_tensor(qp_l1, writable=False),
        tl.trans(tile_to_tensor(kp_buf, writable=False)),
        acc=qk,
    )
    qk = tl.where(
        (tok_base + offs_n)[None, :] < cur_batch_seq_len,
        qk * sm_scale,
        float("-inf"),
    )
    p = tl.exp(qk) * weight_mask
    acc = tl.dot(
        p.to(tile_to_tensor(kn_buf, writable=False).dtype),
        tile_to_tensor(kn_buf, writable=False),
        acc=acc,
    )
    e_sum += tl.sum(p, 1)
    return acc, e_sum


@libentry()
@triton.jit
def flash_mla_attn_kernel_l1(
    Q_ptr,
    Kv_cache,
    Req_to_tokens,
    B_seq_len,
    O,
    sm_scale,
    stride_q_bs,
    stride_q_h,
    stride_kv_bs,
    stride_req_to_tokens_bs,
    stride_o_b,
    stride_o_h,
    stride_o_s,
    BLOCK_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    HEAD_DIM_V: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    """MLA decode with double-buffered L1 KV windows (TLE tile-DSA)."""
    cur_batch_id = tl.program_id(0)
    cur_head_id = tl.program_id(1)
    Req_to_tokens += stride_req_to_tokens_bs * cur_batch_id
    head = cur_head_id * BLOCK_H + tl.arange(0, BLOCK_H)

    # Keep Q/KV in L1 so cube transposes bypass the 192 KB UB.
    qn_l1 = tile_alloc(
        [BLOCK_H, HEAD_DIM_V], Q_ptr.dtype.element_ty, tle.language.dsa.ascend.L1
    )
    qp_l1 = tile_alloc(
        [BLOCK_H, HEAD_DIM - HEAD_DIM_V],
        Q_ptr.dtype.element_ty,
        tle.language.dsa.ascend.L1,
    )
    kn_l1 = tile_alloc(
        [BLOCK_N, HEAD_DIM_V], Q_ptr.dtype.element_ty, tle.language.dsa.ascend.L1
    )
    kp_l1 = tile_alloc(
        [BLOCK_N, HEAD_DIM - HEAD_DIM_V],
        Q_ptr.dtype.element_ty,
        tle.language.dsa.ascend.L1,
    )
    kn_b = tile_alloc(
        [BLOCK_N, HEAD_DIM_V], Q_ptr.dtype.element_ty, tle.language.dsa.ascend.L1
    )
    kp_b = tile_alloc(
        [BLOCK_N, HEAD_DIM - HEAD_DIM_V],
        Q_ptr.dtype.element_ty,
        tle.language.dsa.ascend.L1,
    )

    q_base = Q_ptr + cur_batch_id * stride_q_bs + cur_head_id * BLOCK_H * stride_q_h
    _l1_stage_pair(q_base, stride_q_h, qn_l1, qp_l1, BLOCK_H, HEAD_DIM_V, HEAD_DIM)

    e_sum = tl.zeros([BLOCK_H], dtype=tl.float32)
    acc = tl.zeros([BLOCK_H, HEAD_DIM_V], dtype=tl.float32)

    cur_batch_seq_len = tl.load(B_seq_len + cur_batch_id)
    loop_time = (cur_batch_seq_len + BLOCK_N - 1) // BLOCK_N
    offs_n = tl.arange(0, BLOCK_N)
    n_page: tl.constexpr = BLOCK_N // PAGE_SIZE

    page_f = tl.load(Req_to_tokens)
    wb_f = Kv_cache + page_f.to(tl.int64) * PAGE_SIZE * stride_kv_bs
    _l1_stage_pair(wb_f, stride_kv_bs, kn_l1, kp_l1, BLOCK_N, HEAD_DIM_V, HEAD_DIM)

    for i in tl.range(0, loop_time, 2):
        jj = tl.minimum(i + 1, loop_time - 1)
        wb_b = (
            Kv_cache
            + tl.load(Req_to_tokens + jj * n_page).to(tl.int64)
            * PAGE_SIZE
            * stride_kv_bs
        )
        _l1_stage_pair(wb_b, stride_kv_bs, kn_b, kp_b, BLOCK_N, HEAD_DIM_V, HEAD_DIM)
        acc, e_sum = _l1_attn_step(
            qn_l1,
            qp_l1,
            kn_l1,
            kp_l1,
            acc,
            e_sum,
            i * BLOCK_N,
            offs_n,
            cur_batch_seq_len,
            sm_scale,
            1.0,
        )

        jj2 = tl.minimum(i + 2, loop_time - 1)
        wb_a = (
            Kv_cache
            + tl.load(Req_to_tokens + jj2 * n_page).to(tl.int64)
            * PAGE_SIZE
            * stride_kv_bs
        )
        _l1_stage_pair(wb_a, stride_kv_bs, kn_l1, kp_l1, BLOCK_N, HEAD_DIM_V, HEAD_DIM)
        acc, e_sum = _l1_attn_step(
            qn_l1,
            qp_l1,
            kn_b,
            kp_b,
            acc,
            e_sum,
            (i + 1) * BLOCK_N,
            offs_n,
            cur_batch_seq_len,
            sm_scale,
            tl.where(i + 1 < loop_time, 1.0, 0.0),
        )

    offs_v = tl.arange(0, HEAD_DIM_V)
    o_ptrs = (
        O + cur_batch_id * stride_o_b + head[:, None] * stride_o_h + offs_v[None, :]
    )
    norm = tl.where(e_sum[:, None] > 0, acc / e_sum[:, None], 0.0)
    tl.store(o_ptrs, norm.to(O.dtype.element_ty))


def _l1_window_width(block_table, block_size):
    """Pick the double-buffered L1-resident window width (<= 192), or 0."""
    capacity = block_table.shape[1] * block_size
    for width in (192, 128):
        if (
            width % block_size == 0
            and capacity % width == 0
            and width >= 2 * block_size
        ):
            return width
    return 0


@triton.jit
def _check_window_contig_kernel(
    bt_ptr,
    out_ptr,
    total_elems,
    N_PAGE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offs = tl.arange(0, BLOCK)
    mismatches = tl.zeros([BLOCK], dtype=tl.int32)
    for base in tl.range(0, total_elems, BLOCK):
        idx = (base + offs).to(tl.int64)
        valid = (idx < total_elems) & ((idx % N_PAGE) != 0)
        cur = tl.load(bt_ptr + idx, mask=valid, other=0)
        prev = tl.load(bt_ptr + tl.where(valid, idx - 1, 0), mask=valid, other=0)
        mismatches += (valid & (cur != prev + 1)).to(tl.int32)
    tl.store(out_ptr, (tl.sum(mismatches, 0) == 0).to(tl.int32))


_L1_CONTIG_CACHE = {}


def _window_contiguous(block_table, block_size, n_page):
    """True if every n_page-block window is contiguous (required for single-DMA L1 load)."""
    if block_table.shape[1] % n_page != 0:
        return False
    if n_page <= 1:
        return True
    key = (
        block_table.data_ptr(),
        block_table._version,
        tuple(block_table.shape),
        block_size,
        n_page,
    )
    cached = _L1_CONTIG_CACHE.get(key)
    if cached is not None:
        return cached
    out = torch.empty((1,), dtype=torch.int32, device=block_table.device)
    with torch_device_fn.device(block_table.device):
        _check_window_contig_kernel[(1,)](
            block_table,
            out,
            block_table.numel(),
            N_PAGE=n_page,
            BLOCK=1024,
        )
    ok = bool(out.item())
    if len(_L1_CONTIG_CACHE) > 64:
        _L1_CONTIG_CACHE.clear()
    _L1_CONTIG_CACHE[key] = ok
    return ok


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
    """Ascend MLA decode entry point."""
    logger.debug("GEMS FLASH MLA")
    (
        batch_size,
        s_q,
        head_num,
        d,
        q,
        blocked_k,
        block_table,
        cache_seqlens,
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
        backend_tag="ascend",
    )

    seq_band = 0 if max_seqlen_pad <= 2048 else (1 if max_seqlen_pad <= 8192 else 2)
    l1_block_h = 32
    block_n_l1 = 0
    l1_win = False
    if _HAS_TLE_DSA:
        block_n_l1 = _l1_window_width(block_table, block_size)
        l1_win = (
            block_n_l1 > 0
            and head_num % l1_block_h == 0
            and _window_contiguous(block_table, block_size, block_n_l1 // block_size)
        )

    if l1_win:
        l1_grid = (batch_size, triton.cdiv(head_num, l1_block_h))
        with torch_device_fn.device(q.device):
            flash_mla_attn_kernel_l1[l1_grid](
                q,
                blocked_k,
                block_table,
                cache_seqlens,
                o,
                sm_scale,
                q.stride(0),
                q.stride(1),
                blocked_k.stride(-2),
                block_table.stride(0),
                o.stride(0),
                o.stride(1),
                o.stride(2),
                BLOCK_H=l1_block_h,
                BLOCK_N=block_n_l1,
                PAGE_SIZE=block_size,
                HEAD_DIM_V=dv,
                HEAD_DIM=d,
                num_warps=8,
                num_stages=1,
            )
        return o.view([b, s_q, h_q, dv])

    grid = lambda meta: (
        batch_size,
        triton.cdiv(head_num, meta["BLOCK_H"]),
    )  # noqa: E731
    with torch_device_fn.device(q.device):
        flash_mla_attn_kernel[grid](
            q,
            blocked_k,
            block_table,
            cache_seqlens,
            o,
            sm_scale,
            head_num,
            seq_band,
            # stride
            q.stride(0),
            q.stride(1),
            blocked_k.stride(-2),
            block_table.stride(0),
            o.stride(0),
            o.stride(1),
            o.stride(2),
            PAGE_SIZE=block_size,
            HEAD_DIM_V=dv,
            HEAD_DIM=d,
        )

    return o.view([b, s_q, h_q, dv])
