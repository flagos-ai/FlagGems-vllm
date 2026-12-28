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

"""Dense BF16 paged MLA decode for MThreads PH1 (MTT S5000).

The generic ``flash_mla`` kernel gathers KV rows token by token and runs with
BLOCK_H=32, which leaves SQMMA M=64 underfilled and reloads each KV page for
every head block.  On PH1, ``block_size == 64`` means a 64-token page is one
contiguous ``64 x 576`` block in the cache, so this backend provides two
paths:

* ``_flash_mla_dense_tle`` — the preferred FlagTree TLE warp-specialized
  pipeline.  It issues MUSA robust G2S hardware copies from the producer
  warpgroup, runs SQMMA ``wgmma`` in two consumer warpgroups and evaluates
  the softmax with the MUSA vector math intrinsics.  It is used whenever TLE
  is available.
* the Triton fallback below — transparently used when TLE is unavailable.
  It indexes pages through the block table, uses BLOCK_H=64 / BLOCK_N=32 (the
  largest head tile that fits the 192 KiB shared-memory limit while still
  emitting M=64 SQMMA), evaluates softmax in exp2 space with FlagTree's MUSA
  vector math options (``exp2_native``, ``exp2_vector_width=4``,
  ``fp32_vector_width=4``, ``local_max_vector_width=4``,
  ``mp31_vector_arithmetic``) and enables the backend SQMMA LLVM option set
  via ``enable_backend_opt``.

Shapes that do not match the PH1 dense layout fall back to the generic op.
"""

import functools
import logging
import math

import torch
import triton
import triton.language as tl

from flaggems_vllm import runtime
from flaggems_vllm.utils import libentry, libtuner

logger = logging.getLogger(__name__)

_MTHREADS_CAPABILITY = (3, 1)
_HEAD_DIM = 576
_HEAD_DIM_V = 512
_PAGE_SIZE = 64
_LOG2E = 1.4426950408889634
_TLE_DENSE = None


def _get_tle_dense():
    global _TLE_DENSE
    if _TLE_DENSE is not None:
        return _TLE_DENSE or None
    try:
        import triton.experimental.tle as tle_api

        from flaggems_vllm.runtime.backend._mthreads.ops import _flash_mla_dense_tle

        if not tle_api.is_tle_supported(_flash_mla_dense_tle.TLE_DENSE_PRIMITIVES):
            _TLE_DENSE = False
        else:
            _TLE_DENSE = _flash_mla_dense_tle
    except Exception:  # noqa: B902
        _TLE_DENSE = False
    return _TLE_DENSE or None


# FlagTree MUSA vector-math and LLVM optimization switches shared with the
# MThreads attention kernels (see _flash_mla_musa_common._BF16_VEC_OPTS).
_MUSA_VEC_OPTS = {
    "exp2_native": True,
    "exp2_vector_width": 4,
    "fp32_vector_width": 4,
    "local_max_vector_width": 4,
    "canonicalize_lane_shuffles": True,
    "mp31_vector_arithmetic": True,
    "enable_backend_opt": True,
}


@functools.cache
def _is_ph1(device_index: int) -> bool:
    try:
        return (
            tuple(torch.musa.get_device_capability(device_index))
            == _MTHREADS_CAPABILITY
        )
    except (AttributeError, OSError, RuntimeError, TypeError, ValueError):
        return False


def _prune_ph1_configs(configs, named_args, **kwargs):
    """Prefer the M=64 SQMMA tile when the head count is a multiple of 64."""
    head_num = named_args.get("H", 0)
    if head_num >= 64 and head_num % 64 == 0:
        preferred = [c for c in configs if c.kwargs.get("BLOCK_H") == 64]
        if preferred:
            return preferred
    return configs


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("flash_mla_mthreads"),
    key=["max_seqlen_pad", "H"],
    prune_configs_by={"early_config_prune": _prune_ph1_configs},
    warmup=10,
    rep=30,
    cache_version="flash_mla_mthreads_sqmma64",
)
@triton.jit(do_not_specialize=["max_seqlen_pad"])
def _flash_mla_dense_ph1_kernel(
    Q,
    KV,
    Block_table,
    Cache_seqlens,
    O,
    sm_scale_log2,
    stride_qb,
    stride_qh,
    stride_kv_tok,
    stride_btb,
    stride_ob,
    stride_oh,
    H,
    max_seqlen_pad,
    BLOCK_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HEAD_DIM_V: tl.constexpr,
    EVEN_H: tl.constexpr,
):
    pid_h = tl.program_id(0)
    batch_id = tl.program_id(1)

    heads = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    if EVEN_H:
        head_mask = tl.full((BLOCK_H,), True, tl.int1)
    else:
        head_mask = heads < H

    offs_v = tl.arange(0, HEAD_DIM_V)
    offs_r = tl.arange(HEAD_DIM_V, HEAD_DIM)
    q_base = Q + batch_id * stride_qb + heads[:, None] * stride_qh
    if EVEN_H:
        q_nope = tl.load(q_base + offs_v[None, :])
        q_rope = tl.load(q_base + offs_r[None, :])
    else:
        q_nope = tl.load(q_base + offs_v[None, :], mask=head_mask[:, None], other=0.0)
        q_rope = tl.load(q_base + offs_r[None, :], mask=head_mask[:, None], other=0.0)

    seq_len = tl.load(Cache_seqlens + batch_id)
    block_table = Block_table + batch_id * stride_btb

    e_max = tl.full([BLOCK_H], value=float("-inf"), dtype=tl.float32)
    e_sum = tl.zeros([BLOCK_H], dtype=tl.float32)
    acc = tl.zeros([BLOCK_H, HEAD_DIM_V], dtype=tl.float32)

    offs_n = tl.arange(0, BLOCK_N)
    num_full = seq_len // BLOCK_N
    for tile in range(0, num_full):
        if BLOCK_N == PAGE_SIZE:
            page = tl.load(block_table + tile)
            rows = page * PAGE_SIZE + offs_n
        else:
            tok = tile * BLOCK_N + offs_n
            page = tl.load(block_table + tok // PAGE_SIZE)
            rows = page * PAGE_SIZE + (tok % PAGE_SIZE)
        v = tl.load(KV + rows[:, None] * stride_kv_tok + offs_v[None, :])
        k_rope = tl.load(KV + rows[None, :] * stride_kv_tok + offs_r[:, None])
        qk = tl.dot(q_nope, tl.trans(v))
        qk = tl.dot(q_rope, k_rope, acc=qk)
        qk = qk * sm_scale_log2

        n_e_max = tl.maximum(tl.max(qk, 1), e_max)
        re_scale = tl.exp2(e_max - n_e_max)
        p = tl.exp2(qk - n_e_max[:, None])
        acc = acc * re_scale[:, None]
        acc = tl.dot(p.to(tl.bfloat16), v, acc=acc)
        e_sum = e_sum * re_scale + tl.sum(p, 1)
        e_max = n_e_max

    rem = seq_len - num_full * BLOCK_N
    if rem > 0:
        tok = num_full * BLOCK_N + offs_n
        mask_n = offs_n < rem
        if BLOCK_N == PAGE_SIZE:
            page = tl.load(block_table + num_full)
            rows = page * PAGE_SIZE + offs_n
        else:
            page = tl.load(block_table + tok // PAGE_SIZE, mask=mask_n, other=0)
            rows = page * PAGE_SIZE + (tok % PAGE_SIZE)
        v = tl.load(
            KV + rows[:, None] * stride_kv_tok + offs_v[None, :],
            mask=mask_n[:, None],
            other=0.0,
        )
        k_rope = tl.load(
            KV + rows[None, :] * stride_kv_tok + offs_r[:, None],
            mask=mask_n[None, :],
            other=0.0,
        )
        qk = tl.dot(q_nope, tl.trans(v))
        qk = tl.dot(q_rope, k_rope, acc=qk)
        qk = qk * sm_scale_log2
        qk = tl.where(mask_n[None, :], qk, float("-inf"))

        n_e_max = tl.maximum(tl.max(qk, 1), e_max)
        re_scale = tl.exp2(e_max - n_e_max)
        p = tl.exp2(qk - n_e_max[:, None])
        acc = acc * re_scale[:, None]
        acc = tl.dot(p.to(tl.bfloat16), v, acc=acc)
        e_sum = e_sum * re_scale + tl.sum(p, 1)

    out = acc / e_sum[:, None]
    o_base = O + batch_id * stride_ob + heads[:, None] * stride_oh
    if EVEN_H:
        tl.store(o_base + offs_v[None, :], out.to(tl.bfloat16))
    else:
        tl.store(
            o_base + offs_v[None, :],
            out.to(tl.bfloat16),
            mask=head_mask[:, None],
        )


def _ph1_dense_supported(
    q,
    block_table,
    blocked_k,
    block_size,
    b,
    s_q,
    cache_seqlens,
    h_q,
    h_kv,
    d,
    dv,
):
    if q.dtype is not torch.bfloat16 or q.device.type != "musa":
        return False
    if not _is_ph1(q.device.index or 0):
        return False
    if s_q != 1 or h_kv != 1 or d != _HEAD_DIM or dv != _HEAD_DIM_V:
        return False
    if block_size != _PAGE_SIZE or h_q <= 0 or h_q % 64 != 0:
        return False
    if q.dim() != 4 or tuple(q.shape) != (b, s_q, h_q, d):
        return False
    if blocked_k.dim() != 4:
        return False
    if tuple(blocked_k.shape[1:]) != (block_size, h_kv, d):
        return False
    if block_table.dim() != 2 or block_table.shape[0] != b:
        return False
    if block_table.dtype is not torch.int32:
        return False
    if cache_seqlens.dim() != 1 or cache_seqlens.shape[0] != b:
        return False
    if cache_seqlens.dtype is not torch.int32:
        return False
    return True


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
    logger.debug("GEMS MTHREADS FLASH MLA")
    assert causal, "causal False not supported"
    assert d > dv, "mla with rope dim should be larger than no rope dim"

    if _ph1_dense_supported(
        q,
        block_table,
        blocked_k,
        block_size,
        b,
        s_q,
        cache_seqlens,
        h_q,
        h_kv,
        d,
        dv,
    ):
        tle_dense = _get_tle_dense()
        if tle_dense is not None:
            return tle_dense.flash_mla_dense_tle(
                q,
                block_table,
                blocked_k,
                cache_seqlens,
                b,
                h_q,
                d,
                dv,
                max_seqlen_pad=max_seqlen_pad,
            )
        q_c = q.contiguous().view(b, h_q, d)
        blocked_k_c = blocked_k.contiguous().view(-1, d)
        block_table_c = block_table.contiguous()
        cache_seqlens_c = cache_seqlens.contiguous()
        out = torch.empty((b, h_q, dv), dtype=q.dtype, device=q.device)
        sm_scale_log2 = (1.0 / math.sqrt(d)) * _LOG2E
        grid = lambda meta: (triton.cdiv(h_q, meta["BLOCK_H"]), b)
        _flash_mla_dense_ph1_kernel[grid](
            q_c,
            blocked_k_c,
            block_table_c,
            cache_seqlens_c,
            out,
            sm_scale_log2,
            q_c.stride(0),
            q_c.stride(1),
            blocked_k_c.stride(0),
            block_table_c.stride(0),
            out.stride(0),
            out.stride(1),
            h_q,
            max_seqlen_pad,
            PAGE_SIZE=block_size,
            HEAD_DIM=d,
            HEAD_DIM_V=dv,
            EVEN_H=(h_q % 64 == 0),
            **_MUSA_VEC_OPTS,
        )
        return out.view(b, s_q, h_q, dv)

    from flaggems_vllm.ops.flash_mla import flash_mla as generic_flash_mla

    return generic_flash_mla(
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
