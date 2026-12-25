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

"""T-Head PPU (ZW810E) ``flash_mla`` implementations with tiered fallback.

Dispatch order for supported single-token causal BF16 decode shapes:
1a. Legacy AIU TLE multi-stage kernel (``_flash_mla_ms_kernel``).
1b. Standard-TLE auto-AIU kernel (``_flash_mla_auto_aiu_kernel``), gated by
    public TLE API availability and a one-time compile-and-fallback probe.
2.  Pure-Triton pre-transposed NN split-K kernel (``_flash_mla_nn_kernel``).
3.  Portable ``flash_mla_generic`` fallback.
"""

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


@functools.lru_cache(maxsize=1)
def has_auto_aiu_api() -> bool:
    """True when public TLE exposes standard async shared-copy ops.

    Avoids probing private compiler pass names or option dataclasses; actual
    compiler/arch support is checked once via cached compile-and-fallback.
    """
    if not _HAS_TLE or tle_gpu is None or _tle is None:
        return False
    return all(
        hasattr(tle_gpu, name)
        for name in ("alloc", "copy", "async_commit_group", "async_wait_group", "smem")
    ) and hasattr(_tle, "load")


_AUTO_AIU_PROBE_CACHE: dict[
    tuple[tuple[int, int], torch.dtype, int, int, int], bool
] = {}


def _is_compile_or_api_error(exc: BaseException) -> bool:
    """True for compile/API incompatibility errors safe to fall back from."""
    if isinstance(exc, torch.OutOfMemoryError):
        return False
    comp_err = getattr(triton, "CompilationError", None)
    if comp_err is not None and isinstance(exc, comp_err):
        return True
    if isinstance(exc, (TypeError, AttributeError, ValueError)):
        return True
    if isinstance(exc, RuntimeError):
        msg = str(exc)
        return any(
            tok in msg
            for tok in (
                "PassManager",
                "cp.async",
                "CompilationError",
                "async_aiu",
                "TritonTleDowngrade",
                "unsupported",
            )
        )
    return False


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


@triton.jit
def _copy_2d(
    base,
    stride_row,
    col_off: tl.constexpr,
    buf,
    rows: tl.constexpr,
    cols: tl.constexpr,
):
    r = tl.arange(0, rows)[:, None]
    c = (col_off + tl.arange(0, cols))[None, :]
    tle_gpu.copy(base + r * stride_row + c, buf, (rows, cols), is_async=True)
    tle_gpu.async_commit_group()


@triton.jit
def _flash_mla_auto_aiu_kernel(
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
    BLOCK_H: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    HEAD_DIM_V: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    """Standard-TLE MLA decode kernel promoted automatically by the compiler."""
    cur_head_id = tl.program_id(0)
    cur_batch_id = tl.program_id(1)
    cur_head = cur_head_id * BLOCK_H + tl.arange(0, BLOCK_H)
    Req_to_tokens += stride_req_to_tokens_bs * cur_batch_id
    q_base = Q_ptr + cur_batch_id * stride_q_bs + cur_head_id * BLOCK_H * stride_q_h
    seq_len = tl.load(B_seq_len + cur_batch_id)
    n_full = seq_len // PAGE_SIZE
    has_tail = seq_len > n_full * PAGE_SIZE
    o_row = cur_batch_id * stride_o_b + cur_head[:, None] * stride_o_h

    q_pe = _async_load_2d(
        q_base, stride_q_h, HEAD_DIM_V, BLOCK_H, HEAD_DIM - HEAD_DIM_V, HEAD_DIM
    )
    q0 = _async_load_2d(q_base, stride_q_h, 0, BLOCK_H, 256, HEAD_DIM)
    q1 = _async_load_2d(q_base, stride_q_h, 256, BLOCK_H, 256, HEAD_DIM)

    # Allocate at entry top level (no early return) so AutoAIUShared can hoist
    # the dynamic-stride guard cleanly for the full-page loop.
    kpe_buf = tle_gpu.alloc(
        (PAGE_SIZE, HEAD_DIM - HEAD_DIM_V), tl.bfloat16, scope=tle_gpu.smem
    )
    kc0 = tle_gpu.alloc((PAGE_SIZE, 256), tl.bfloat16, scope=tle_gpu.smem)
    kc1 = tle_gpu.alloc((PAGE_SIZE, 256), tl.bfloat16, scope=tle_gpu.smem)

    acc0 = tl.zeros([BLOCK_H, 256], dtype=tl.float32)
    acc1 = tl.zeros([BLOCK_H, 256], dtype=tl.float32)
    m_vec = tl.full([BLOCK_H], -float("inf"), dtype=tl.float32)
    l_vec = tl.zeros([BLOCK_H], dtype=tl.float32)

    # Full pages stay pure AIU-shared -> direct tl.dot (no tl.where/if on
    # kc0.load()/kc1.load(), preserving AutoAIUShared promotion).
    if n_full > 0:
        page = tl.load(Req_to_tokens).to(tl.int64)
        base = Kv_cache + page * PAGE_SIZE * stride_kv_bs
        _copy_2d(
            base, stride_kv_bs, HEAD_DIM_V, kpe_buf, PAGE_SIZE, HEAD_DIM - HEAD_DIM_V
        )
        _copy_2d(base, stride_kv_bs, 0, kc0, PAGE_SIZE, 256)
        _copy_2d(base, stride_kv_bs, 256, kc1, PAGE_SIZE, 256)

        for pidx in tl.range(0, n_full, num_stages=1):
            np_ = tl.minimum(pidx + 1, n_full - 1)
            next_base = (
                Kv_cache
                + tl.load(Req_to_tokens + np_).to(tl.int64) * PAGE_SIZE * stride_kv_bs
            )
            tle_gpu.async_wait_group(1)
            qk = tl.dot(q0, tl.trans(kc0.load()))
            tle_gpu.async_wait_group(0)
            qk = tl.dot(q1, tl.trans(kc1.load()), acc=qk)
            qk2 = tl.dot(q_pe, tl.trans(kpe_buf.load()), acc=qk)
            _copy_2d(
                next_base,
                stride_kv_bs,
                HEAD_DIM_V,
                kpe_buf,
                PAGE_SIZE,
                HEAD_DIM - HEAD_DIM_V,
            )
            qk_s = qk2 * sm_scale
            new_m = tl.maximum(m_vec, tl.max(qk_s, 1))
            alpha = tl.exp2(m_vec - new_m)
            p = tl.exp2(qk_s - new_m[:, None])
            bf = p.to(tl.bfloat16)
            acc0 = acc0 * alpha[:, None]
            acc1 = acc1 * alpha[:, None]
            l_vec = l_vec * alpha + tl.sum(p, 1)
            m_vec = new_m
            acc0 = tl.dot(bf, kc0.load(), acc=acc0)
            _copy_2d(next_base, stride_kv_bs, 0, kc0, PAGE_SIZE, 256)
            acc1 = tl.dot(bf, kc1.load(), acc=acc1)
            _copy_2d(next_base, stride_kv_bs, 256, kc1, PAGE_SIZE, 256)

        tle_gpu.async_wait_group(0)

    # Peeled partial tail page uses masked tl.load outside AIU buffers to avoid
    # 0 * NaN poisoning without breaking AutoAIUShared promotion on full pages.
    # Chunk QK by 64 and reload t0/t1 for PV so tail temporaries do not stay
    # live across QK + softmax + PV and spill the full-page loop (stk 1424->48).
    if has_tail:
        tail_page = tl.load(Req_to_tokens + n_full).to(tl.int64)
        tail_base = Kv_cache + tail_page * PAGE_SIZE * stride_kv_bs
        offs_n = tl.arange(0, PAGE_SIZE)
        mask_n = (n_full * PAGE_SIZE + offs_n) < seq_len
        mr = mask_n[:, None]
        r = offs_n[:, None] * stride_kv_bs
        rh = tl.arange(0, BLOCK_H)[:, None] * stride_q_h
        qk = tl.zeros([BLOCK_H, PAGE_SIZE], dtype=tl.float32)
        for kc in range(0, HEAD_DIM // 64):
            ck = (kc * 64 + tl.arange(0, 64))[None, :]
            qt = tl.load(q_base + rh + ck)
            kt = tl.load(tail_base + r + ck, mask=mr, other=0.0)
            qk = tl.dot(qt, tl.trans(kt), acc=qk)
        qk_s = tl.where(mask_n[None, :], qk * sm_scale, -float("inf"))
        new_m = tl.maximum(m_vec, tl.max(qk_s, 1))
        alpha = tl.exp2(m_vec - new_m)
        p = tl.exp2(qk_s - new_m[:, None])
        bf = p.to(tl.bfloat16)
        acc0 = acc0 * alpha[:, None]
        acc1 = acc1 * alpha[:, None]
        l_vec = l_vec * alpha + tl.sum(p, 1)
        m_vec = new_m
        c0 = tl.arange(0, 256)[None, :]
        c1 = (256 + tl.arange(0, 256))[None, :]
        acc0 = tl.dot(bf, tl.load(tail_base + r + c0, mask=mr, other=0.0), acc=acc0)
        acc1 = tl.dot(bf, tl.load(tail_base + r + c1, mask=mr, other=0.0), acc=acc1)

    inv = tl.where(l_vec > 1.0e-37, tl.fdiv(1.0, l_vec), 0.0)[:, None]
    _store_aiu_norm(O_ptr, o_row, acc0, inv, 0, 256)
    _store_aiu_norm(O_ptr, o_row, acc1, inv, 256, 256)


def _launch_flash_mla_auto_aiu(
    q_c,
    blocked_k_c,
    block_table_c,
    cache_seqlens_c,
    sm_scale,
    o,
    batch_size,
    s_q,
    h_q,
    head_dim,
    dv,
    block_size,
):
    block_h = 128
    grid = (triton.cdiv(h_q, block_h), batch_size)
    with torch_device_fn.device(q_c.device):
        _flash_mla_auto_aiu_kernel[grid](
            q_c,
            blocked_k_c,
            block_table_c,
            cache_seqlens_c,
            o,
            sm_scale * math.log2(math.e),
            q_c.stride(0),
            q_c.stride(1),
            blocked_k_c.stride(0),
            block_table_c.stride(0),
            o.stride(0),
            o.stride(1),
            BLOCK_H=block_h,
            PAGE_SIZE=block_size,
            HEAD_DIM_V=dv,
            HEAD_DIM=head_dim,
            num_warps=16,
            num_stages=1,
        )
    return o.view([batch_size, s_q, h_q, dv])


def _nn_supported(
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
        and block_size == 64
        and h_q % 128 == 0
    )


@triton.jit
def _qt_kernel(
    Q_ptr,
    QT_ptr,
    H: tl.constexpr,
    D: tl.constexpr,
    stride_qb,
    stride_qh,
    stride_qtb,
    stride_qtd,
    BH: tl.constexpr,
    BD: tl.constexpr,
    HAS_MASK: tl.constexpr,
):
    pid = tl.program_id(0)
    nd = (D + BD - 1) // BD
    nh = H // BH
    pid_d = pid % nd
    tmp = pid // nd
    pid_h = tmp % nh
    pid_b = tmp // nh
    oh = pid_h * BH + tl.arange(0, BH)
    od = pid_d * BD + tl.arange(0, BD)
    if HAS_MASK:
        md = od < D
        x = tl.load(
            Q_ptr + pid_b * stride_qb + oh[:, None] * stride_qh + od[None, :],
            mask=md[None, :],
            other=0.0,
        )
        tl.store(
            QT_ptr + pid_b * stride_qtb + od[:, None] * stride_qtd + oh[None, :],
            tl.trans(x),
            mask=md[:, None],
        )
    else:
        x = tl.load(Q_ptr + pid_b * stride_qb + oh[:, None] * stride_qh + od[None, :])
        tl.store(
            QT_ptr + pid_b * stride_qtb + od[:, None] * stride_qtd + oh[None, :],
            tl.trans(x),
        )


@triton.jit
def _load_block_nn(
    KV_ptr,
    bt_base,
    blk_idx,
    offs_n,
    offs_dv,
    offs_pe,
    stride_kvt,
    CACHE: tl.constexpr,
    EVICT: tl.constexpr,
    BN: tl.constexpr,
):
    tok0 = blk_idx * BN
    page = tl.load(bt_base + tok0 // 64).to(tl.int64)
    row = page * 64 + (tok0 % 64) + offs_n
    kv_base = KV_ptr + row[:, None] * stride_kvt
    v_c = tl.load(
        kv_base + offs_dv[None, :], cache_modifier=CACHE, eviction_policy=EVICT
    )
    k_pe = tl.load(
        kv_base + offs_pe[None, :], cache_modifier=CACHE, eviction_policy=EVICT
    )
    return v_c, k_pe


@triton.jit
def _load_block_nn_masked(
    KV_ptr,
    bt_base,
    blk_idx,
    offs_n,
    offs_dv,
    offs_pe,
    stride_kvt,
    rem,
    CACHE: tl.constexpr,
    EVICT: tl.constexpr,
    BN: tl.constexpr,
):
    tok0 = blk_idx * BN
    page = tl.load(bt_base + tok0 // 64).to(tl.int64)
    row = page * 64 + (tok0 % 64) + offs_n
    kv_base = KV_ptr + row[:, None] * stride_kvt
    m_row = offs_n[:, None] < rem
    v_c = tl.load(
        kv_base + offs_dv[None, :], cache_modifier=CACHE, eviction_policy=EVICT
    )
    k_pe = tl.load(
        kv_base + offs_pe[None, :], cache_modifier=CACHE, eviction_policy=EVICT
    )
    # Zero padded KV rows after vector load so uninitialized NaNs never enter tl.dot.
    v_c = tl.where(m_row, v_c, 0.0)
    k_pe = tl.where(m_row, k_pe, 0.0)
    return v_c, k_pe


@triton.jit
def _safe_loop_nn(
    KV_ptr,
    bt_base,
    offs_n,
    offs_dv,
    offs_pe,
    q_nope_t,
    q_pe_t,
    seqlen,
    stride_kvt,
    scale,
    blk_start,
    full_end,
    blk_end,
    full_blocks_total,
    acc,
    l_vec,
    m_vec,
    CACHE: tl.constexpr,
    EVICT: tl.constexpr,
    BN: tl.constexpr,
):
    # Per-head online softmax: overflow/underflow-safe for arbitrary Q/K magnitudes.
    for blk_idx in range(blk_start, full_end):
        v_c, k_pe = _load_block_nn(
            KV_ptr,
            bt_base,
            blk_idx,
            offs_n,
            offs_dv,
            offs_pe,
            stride_kvt,
            CACHE,
            EVICT,
            BN,
        )
        qk = tl.dot(v_c, q_nope_t)
        qk = tl.dot(k_pe, q_pe_t, acc=qk)
        qk_s = qk * scale
        bm = tl.max(qk_s, 0)
        new_m = tl.maximum(m_vec, bm)
        s = tl.exp2(m_vec - new_m)
        acc = acc * s[:, None]
        l_vec = l_vec * s
        p = tl.exp2(qk_s - new_m[None, :])
        l_vec = l_vec + tl.sum(p, 0)
        pt = tl.trans(p.to(v_c.dtype))
        acc = tl.dot(pt, v_c, acc=acc)
        m_vec = new_m
    if blk_end > full_blocks_total:
        blk_idx = full_blocks_total
        rem = seqlen - blk_idx * BN
        v_c, k_pe = _load_block_nn_masked(
            KV_ptr,
            bt_base,
            blk_idx,
            offs_n,
            offs_dv,
            offs_pe,
            stride_kvt,
            rem,
            CACHE,
            EVICT,
            BN,
        )
        qk = tl.dot(v_c, q_nope_t)
        qk = tl.dot(k_pe, q_pe_t, acc=qk)
        qk_s = tl.where(offs_n[:, None] < rem, qk * scale, -float("inf"))
        bm = tl.max(qk_s, 0)
        new_m = tl.maximum(m_vec, bm)
        s = tl.exp2(m_vec - new_m)
        acc = acc * s[:, None]
        l_vec = l_vec * s
        p = tl.exp2(qk_s - new_m[None, :])
        l_vec = l_vec + tl.sum(p, 0)
        pt = tl.trans(p.to(v_c.dtype))
        acc = tl.dot(pt, v_c, acc=acc)
        m_vec = new_m
    return acc, l_vec, m_vec


@triton.jit
def _fast_loop_nn(
    KV_ptr,
    bt_base,
    offs_n,
    offs_dv,
    offs_pe,
    q_nope_t,
    q_pe_t,
    seqlen,
    stride_kvt,
    scale,
    blk_start,
    full_end,
    blk_end,
    full_blocks_total,
    acc,
    l_vec,
    m,
    CACHE: tl.constexpr,
    EVICT: tl.constexpr,
    BN: tl.constexpr,
):
    if blk_start < full_end:
        blk_idx = blk_start
        v_c, k_pe = _load_block_nn(
            KV_ptr,
            bt_base,
            blk_idx,
            offs_n,
            offs_dv,
            offs_pe,
            stride_kvt,
            CACHE,
            EVICT,
            BN,
        )
        qk = tl.dot(v_c, q_nope_t)
        qk = tl.dot(k_pe, q_pe_t, acc=qk)
        m = tl.max(qk) * scale
        p = tl.exp2(qk * scale - m)
        l_vec = tl.sum(p, 0)
        pt = tl.trans(p.to(v_c.dtype))
        acc = tl.dot(pt, v_c)
        for blk_idx in range(blk_start + 1, full_end):
            v_c, k_pe = _load_block_nn(
                KV_ptr,
                bt_base,
                blk_idx,
                offs_n,
                offs_dv,
                offs_pe,
                stride_kvt,
                CACHE,
                EVICT,
                BN,
            )
            qk = tl.dot(v_c, q_nope_t)
            qk = tl.dot(k_pe, q_pe_t, acc=qk)
            p = tl.exp2(qk * scale - m)
            l_vec = l_vec + tl.sum(p, 0)
            pt = tl.trans(p.to(v_c.dtype))
            acc = tl.dot(pt, v_c, acc=acc)
        if blk_end > full_blocks_total:
            blk_idx = full_blocks_total
            rem = seqlen - blk_idx * BN
            v_c, k_pe = _load_block_nn_masked(
                KV_ptr,
                bt_base,
                blk_idx,
                offs_n,
                offs_dv,
                offs_pe,
                stride_kvt,
                rem,
                CACHE,
                EVICT,
                BN,
            )
            qk = tl.dot(v_c, q_nope_t)
            qk = tl.dot(k_pe, q_pe_t, acc=qk)
            qk_s = tl.where(offs_n[:, None] < rem, qk * scale, -float("inf"))
            p = tl.exp2(qk_s - m)
            l_vec = l_vec + tl.sum(p, 0)
            pt = tl.trans(p.to(v_c.dtype))
            acc = tl.dot(pt, v_c, acc=acc)
    else:
        if blk_end > full_blocks_total:
            blk_idx = full_blocks_total
            rem = seqlen - blk_idx * BN
            v_c, k_pe = _load_block_nn_masked(
                KV_ptr,
                bt_base,
                blk_idx,
                offs_n,
                offs_dv,
                offs_pe,
                stride_kvt,
                rem,
                CACHE,
                EVICT,
                BN,
            )
            qk = tl.dot(v_c, q_nope_t)
            qk = tl.dot(k_pe, q_pe_t, acc=qk)
            qk_s = tl.where(offs_n[:, None] < rem, qk * scale, -float("inf"))
            m = tl.max(qk_s)
            p = tl.exp2(qk_s - m)
            l_vec = tl.sum(p, 0)
            pt = tl.trans(p.to(v_c.dtype))
            acc = tl.dot(pt, v_c)
    return acc, l_vec, m


@triton.jit
def _flash_mla_nn_kernel(
    QNT_ptr,
    QPT_ptr,
    KV_ptr,
    BT_ptr,
    SEQ_ptr,
    OACC_ptr,
    LSE_ptr,
    H: tl.constexpr,
    DV: tl.constexpr,
    D: tl.constexpr,
    BH: tl.constexpr,
    BN: tl.constexpr,
    SK: tl.constexpr,
    CACHE: tl.constexpr,
    EVICT: tl.constexpr,
    stride_qntb,
    stride_qntd,
    stride_qptb,
    stride_qptd,
    stride_kvt,
    stride_btb,
    stride_oacc_b,
    stride_oacc_s,
    stride_oacc_h,
    stride_lse_b,
    stride_lse_s,
    sm_scale,
    B,
):
    # Reverse half-batch LPT scheduling for load balance on 64 SMs.
    p0 = tl.program_id(0)
    half = B // 2
    pid_b = tl.where(p0 < half, B - 1 - p0, p0 - half)
    tmp = tl.program_id(1)
    pid_s = tmp % SK
    pid_h = tmp // SK

    offs_h = pid_h * BH + tl.arange(0, BH)
    offs_n = tl.arange(0, BN)
    offs_dv = tl.arange(0, DV)
    offs_pe = DV + tl.arange(0, D - DV)
    offs_dpe = tl.arange(0, D - DV)

    # Pre-transposed contiguous [B, D, H] Q gives NN row-major operand layout.
    q_nope_t = tl.load(
        QNT_ptr + pid_b * stride_qntb + offs_dv[:, None] * stride_qntd + offs_h[None, :]
    )
    q_pe_t = tl.load(
        QPT_ptr
        + pid_b * stride_qptb
        + offs_dpe[:, None] * stride_qptd
        + offs_h[None, :]
    )

    seqlen = tl.load(SEQ_ptr + pid_b)
    total_blocks = (seqlen + BN - 1) // BN
    full_blocks_total = seqlen // BN
    blk_start = (total_blocks * pid_s) // SK
    blk_end = (total_blocks * (pid_s + 1)) // SK
    full_end = tl.minimum(blk_end, full_blocks_total)

    bt_base = BT_ptr + pid_b * stride_btb
    scale = sm_scale * 1.4426950408889634

    acc = tl.zeros([BH, DV], dtype=tl.float32)
    l_vec = tl.zeros([BH], dtype=tl.float32)
    m = -float("inf")

    acc, l_vec, m = _fast_loop_nn(
        KV_ptr,
        bt_base,
        offs_n,
        offs_dv,
        offs_pe,
        q_nope_t,
        q_pe_t,
        seqlen,
        stride_kvt,
        scale,
        blk_start,
        full_end,
        blk_end,
        full_blocks_total,
        acc,
        l_vec,
        m,
        CACHE,
        EVICT,
        BN,
    )
    # Speculative safety check: reject NaN, overflow (>=1e20), and subnormals (<=1e-20).
    if blk_start < blk_end:
        bad_l = tl.max(
            tl.where((l_vec > 1.0e-20) & (l_vec < 1.0e20) & (l_vec == l_vec), 0.0, 1.0)
        ).to(tl.int32)
    else:
        bad_l = 0
    m_vec = tl.full([BH], m, dtype=tl.float32)
    if bad_l != 0:
        acc = tl.zeros([BH, DV], dtype=tl.float32)
        l_vec = tl.zeros([BH], dtype=tl.float32)
        m_vec = tl.full([BH], -float("inf"), dtype=tl.float32)
        acc, l_vec, m_vec = _safe_loop_nn(
            KV_ptr,
            bt_base,
            offs_n,
            offs_dv,
            offs_pe,
            q_nope_t,
            q_pe_t,
            seqlen,
            stride_kvt,
            scale,
            blk_start,
            full_end,
            blk_end,
            full_blocks_total,
            acc,
            l_vec,
            m_vec,
            CACHE,
            EVICT,
            BN,
        )

    valid_l = l_vec > 1.0e-37
    safe_l = tl.where(valid_l, l_vec, 1.0)
    inv_l = tl.fdiv(1.0, safe_l)
    out = acc * inv_l[:, None]
    lse = m_vec + tl.log2(safe_l)
    lse = tl.where(valid_l, lse, -float("inf"))
    oacc_base = (
        OACC_ptr
        + pid_b * stride_oacc_b
        + pid_s * stride_oacc_s
        + offs_h[:, None] * stride_oacc_h
    )
    tl.store(oacc_base + offs_dv[None, :], out.to(OACC_ptr.dtype.element_ty))
    if SK > 1:
        tl.store(LSE_ptr + pid_b * stride_lse_b + pid_s * stride_lse_s + offs_h, lse)


@triton.jit
def _combine_nn_kernel(
    OACC_ptr,
    LSE_ptr,
    O_ptr,
    H: tl.constexpr,
    DV: tl.constexpr,
    SK: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_D: tl.constexpr,
    stride_oacc_b,
    stride_oacc_s,
    stride_oacc_h,
    stride_lse_b,
    stride_lse_s,
    stride_ob,
    stride_oh,
):
    pid_b = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_d = tl.program_id(2)
    offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    mask_h = offs_h < H
    mask_d = offs_d < DV
    max_lse = tl.full([BLOCK_H], -float("inf"), dtype=tl.float32)
    for s in tl.static_range(SK):
        lse_s = tl.load(
            LSE_ptr + pid_b * stride_lse_b + s * stride_lse_s + offs_h,
            mask=mask_h,
            other=-float("inf"),
        )
        max_lse = tl.maximum(max_lse, lse_s)
    acc = tl.zeros([BLOCK_H, BLOCK_D], dtype=tl.float32)
    sum_w = tl.zeros([BLOCK_H], dtype=tl.float32)
    valid = max_lse != -float("inf")
    for s in tl.static_range(SK):
        lse_s = tl.load(
            LSE_ptr + pid_b * stride_lse_b + s * stride_lse_s + offs_h,
            mask=mask_h,
            other=-float("inf"),
        )
        w = tl.where(valid, tl.exp2(lse_s - max_lse), 0.0)
        sum_w += w
        o_s = tl.load(
            OACC_ptr
            + pid_b * stride_oacc_b
            + s * stride_oacc_s
            + offs_h[:, None] * stride_oacc_h
            + offs_d[None, :],
            mask=mask_h[:, None] & mask_d[None, :],
            other=0.0,
        ).to(tl.float32)
        acc += tl.where(w[:, None] > 0.0, w[:, None] * o_s, 0.0)
    inv = tl.where(sum_w > 1.0e-37, tl.fdiv(1.0, sum_w), 0.0)
    acc = acc * inv[:, None]
    tl.store(
        O_ptr + pid_b * stride_ob + offs_h[:, None] * stride_oh + offs_d[None, :],
        acc.to(O_ptr.dtype.element_ty),
        mask=mask_h[:, None] & mask_d[None, :],
    )


def _launch_flash_mla_nn(
    q_c,
    blocked_k_c,
    block_table_c,
    cache_seqlens_c,
    sm_scale,
    o,
    batch_size,
    s_q,
    h_q,
    head_dim,
    dv,
):
    block_h, block_n, split_k = 128, 64, 2
    qt_bh, qt_bd, qt_nw = 128, 64, 8
    comb_bh, comb_bd, comb_nw = 8, 256, 8

    qt = torch.empty((batch_size, head_dim, h_q), dtype=q_c.dtype, device=q_c.device)
    oacc = torch.empty(
        (batch_size, split_k, h_q, dv), dtype=q_c.dtype, device=q_c.device
    )
    lse = torch.empty(
        (batch_size, split_k, h_q), dtype=torch.float32, device=q_c.device
    )

    has_mask = (head_dim % qt_bd) != 0
    g_qt = batch_size * (h_q // qt_bh) * triton.cdiv(head_dim, qt_bd)
    nh = triton.cdiv(h_q, block_h)

    with torch_device_fn.device(q_c.device):
        _qt_kernel[(g_qt,)](
            q_c,
            qt,
            H=h_q,
            D=head_dim,
            stride_qb=q_c.stride(0),
            stride_qh=q_c.stride(1),
            stride_qtb=qt.stride(0),
            stride_qtd=qt.stride(1),
            BH=qt_bh,
            BD=qt_bd,
            HAS_MASK=has_mask,
            num_warps=qt_nw,
            num_stages=1,
        )
        _flash_mla_nn_kernel[(batch_size, nh * split_k)](
            qt[:, :dv, :],
            qt[:, dv:, :],
            blocked_k_c,
            block_table_c,
            cache_seqlens_c,
            oacc,
            lse,
            H=h_q,
            DV=dv,
            D=head_dim,
            BH=block_h,
            BN=block_n,
            SK=split_k,
            CACHE=".cg",
            EVICT="evict_first",
            stride_qntb=qt.stride(0),
            stride_qntd=qt.stride(1),
            stride_qptb=qt.stride(0),
            stride_qptd=qt.stride(1),
            stride_kvt=blocked_k_c.stride(0),
            stride_btb=block_table_c.stride(0),
            stride_oacc_b=oacc.stride(0),
            stride_oacc_s=oacc.stride(1),
            stride_oacc_h=oacc.stride(2),
            stride_lse_b=lse.stride(0),
            stride_lse_s=lse.stride(1),
            sm_scale=sm_scale,
            B=batch_size,
            num_warps=16,
            num_stages=2,
        )
        _combine_nn_kernel[
            (batch_size, triton.cdiv(h_q, comb_bh), triton.cdiv(dv, comb_bd))
        ](
            oacc,
            lse,
            o,
            H=h_q,
            DV=dv,
            SK=split_k,
            BLOCK_H=comb_bh,
            BLOCK_D=comb_bd,
            stride_oacc_b=oacc.stride(0),
            stride_oacc_s=oacc.stride(1),
            stride_oacc_h=oacc.stride(2),
            stride_lse_b=lse.stride(0),
            stride_lse_s=lse.stride(1),
            stride_ob=o.stride(0),
            stride_oh=o.stride(1),
            num_warps=comb_nw,
            num_stages=1,
        )
    return o.view([batch_size, s_q, h_q, dv])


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
    is_bf16 = q.dtype == torch.bfloat16 and blocked_k.dtype == torch.bfloat16
    use_ms = (
        not _force_triton_flash_mla()
        and has_aiu_tle()
        and is_bf16
        and _ms_supported(block_size, dv, d, h_q, s_q=s_q, h_kv=h_kv, causal=causal)
    )
    use_nn = is_bf16 and _nn_supported(
        block_size, dv, d, h_q, s_q=s_q, h_kv=h_kv, causal=causal
    )

    if use_ms or use_nn:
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

        # Tier 1a: legacy AIU TLE multi-stage path.
        if use_ms:
            try:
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
            except Exception as exc:  # noqa: BLE001 - fall back to next tier
                if isinstance(exc, (torch.OutOfMemoryError, AssertionError)):
                    raise
                logger.warning(
                    "flash_mla: ppu multi-stage path unavailable (%s); "
                    "falling back to next tier",
                    exc,
                )

        if use_nn:
            # Tier 1b: standard TLE auto-AIU path (zero custom kwargs / pass probes).
            # Restricted to PPU0010 (sm80) until PPU0015 promotion is verified.
            # Probe compile once per (cap, dtype, shape) outside CUDA graph capture;
            # never swallow OOM or runtime errors after compile probe succeeds.
            if not _force_triton_flash_mla() and has_auto_aiu_api():
                cap = torch.cuda.get_device_capability(q_c.device)
                if cap == (8, 0):
                    probe_key = (cap, q_c.dtype, block_size, dv, head_dim)
                    probe_state = _AUTO_AIU_PROBE_CACHE.get(probe_key)
                    can_probe = probe_state is True or (
                        probe_state is None
                        and not torch.cuda.is_current_stream_capturing()
                    )
                    if can_probe:
                        try:
                            res = _launch_flash_mla_auto_aiu(
                                q_c,
                                blocked_k_c,
                                block_table_c,
                                cache_seqlens_c,
                                sm_scale,
                                o,
                                batch_size,
                                s_q,
                                head_num,
                                head_dim,
                                dv,
                                block_size,
                            )
                            _AUTO_AIU_PROBE_CACHE[probe_key] = True
                            return res
                        except Exception as exc:
                            if probe_state is True or not _is_compile_or_api_error(exc):
                                raise
                            _AUTO_AIU_PROBE_CACHE[probe_key] = False
                            logger.warning(
                                "flash_mla: ppu auto-AIU TLE path unavailable (%s); "
                                "falling back to pure-Triton NN kernel",
                                exc,
                            )

            # Tier 2: pure-Triton pre-transposed NN split-K path (stock FlagTree).
            try:
                return _launch_flash_mla_nn(
                    q_c,
                    blocked_k_c,
                    block_table_c,
                    cache_seqlens_c,
                    sm_scale,
                    o,
                    batch_size,
                    s_q,
                    head_num,
                    head_dim,
                    dv,
                )
            except Exception as exc:  # noqa: BLE001 - fall back to portable kernel
                if isinstance(exc, (torch.OutOfMemoryError, AssertionError)):
                    raise
                logger.warning(
                    "flash_mla: ppu pure-Triton NN path unavailable (%s); "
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
