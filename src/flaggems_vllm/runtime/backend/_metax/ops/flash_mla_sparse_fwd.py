# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors

import logging
from functools import lru_cache, wraps

import torch
import triton
import triton.language as tl

from flaggems_vllm.ops.flashmla_sparse import flash_mla_sparse_fwd as _generic

logger = logging.getLogger(__name__)

_HEADS = 8
_QK = 576
_VALUE = 512
_TOPK = 2048
_KEYS_PER_SPLIT = 32


@triton.jit
def _split_partial(
    q,
    kv,
    indices,
    topk_length,
    partial,
    stats,
    kv_rows,
    SCALE: tl.constexpr,
    HEADS: tl.constexpr,
    QK: tl.constexpr,
    VALUE: tl.constexpr,
    TOPK: tl.constexpr,
    KEYS: tl.constexpr,
    HAVE_LENGTH: tl.constexpr,
):
    row = tl.program_id(1)
    split = tl.program_id(0)
    heads = tl.arange(0, 16)
    cols = tl.arange(0, 256)
    rope = tl.arange(0, 64)
    token = split * KEYS + tl.arange(0, KEYS)
    length = tl.load(topk_length + row) if HAVE_LENGTH else TOPK
    slot = tl.load(indices + row * TOPK + token, token < length, other=-1)
    valid = (slot >= 0) & (slot < kv_rows)
    slot = tl.where(valid, slot, 0).to(tl.int64)

    key = kv + slot[None, :] * QK
    k0 = tl.load(key + cols[:, None], valid[None, :], other=0)
    k1 = tl.load(key + 256 + cols[:, None], valid[None, :], other=0)
    kr = tl.load(key + VALUE + rope[:, None], valid[None, :], other=0)
    query = q + (row * HEADS + heads[:, None]) * QK
    q0 = tl.load(query + cols[None, :], heads[:, None] < HEADS, other=0)
    q1 = tl.load(query + 256 + cols[None, :], heads[:, None] < HEADS, other=0)
    qr = tl.load(query + VALUE + rope[None, :], heads[:, None] < HEADS, other=0)

    score = tl.dot(q0, k0)
    score = tl.dot(q1, k1, score)
    score = tl.where(valid[None, :], tl.dot(qr, kr, score) * SCALE, -float("inf"))
    maximum = tl.max(score, 1)
    anchor = tl.where(maximum == -float("inf"), 0.0, maximum)
    exp = tl.exp(score - anchor[:, None])
    denominator = tl.sum(exp, 1)

    base = (row * (TOPK // KEYS) + split) * HEADS + heads
    tl.store(stats + 2 * base, maximum, heads < HEADS)
    tl.store(stats + 2 * base + 1, denominator, heads < HEADS)
    output = partial + base[:, None] * VALUE + cols[None, :]
    weights = exp.to(tl.bfloat16)
    tl.store(output, tl.dot(weights, k0.trans()), heads[:, None] < HEADS)
    tl.store(output + 256, tl.dot(weights, k1.trans()), heads[:, None] < HEADS)


@triton.jit
def _split_merge(
    partial,
    stats,
    attn_sink,
    out,
    max_logits,
    lse,
    HEADS: tl.constexpr,
    VALUE: tl.constexpr,
    PARTS: tl.constexpr,
    HAVE_SINK: tl.constexpr,
):
    row = tl.program_id(2)
    head = tl.program_id(1)
    cols = tl.program_id(0) * 64 + tl.arange(0, 64)
    split = tl.arange(0, PARTS)
    base = (row * (PARTS) + split) * HEADS + head
    maxima = tl.load(stats + 2 * base)
    denominators = tl.load(stats + 2 * base + 1)
    maximum = tl.max(maxima, 0)
    active = maximum != -float("inf")
    anchor = tl.where(active, maximum, 0.0)
    coeff = tl.exp(maxima - anchor)
    denominator = tl.sum(coeff * denominators, 0)
    values = tl.load(partial + base[:, None] * VALUE + cols[None, :])
    numerator = tl.sum(values * coeff[:, None], 0)

    if HAVE_SINK:
        sink = tl.load(attn_sink + head)
        # A +inf sink consumes all attention. Handle it before the anchor math.
        safe_sink = tl.where(sink == float("inf"), 0.0, sink)
        merged_anchor = tl.maximum(anchor, safe_sink)
        key_factor = tl.exp(anchor - merged_anchor)
        normalizer = denominator * key_factor + tl.exp(safe_sink - merged_anchor)
        result = tl.where(
            active & (sink != float("inf")), numerator * key_factor / normalizer, 0.0
        )
    else:
        result = tl.where(active, numerator / denominator, 0.0)

    index = row * HEADS + head
    tl.store(out + index * VALUE + cols, result)
    if tl.program_id(0) == 0:
        tl.store(max_logits + index, maximum)
        tl.store(
            lse + index, tl.where(active, maximum + tl.log(denominator), float("inf"))
        )


@lru_cache(maxsize=None)
def _is_c550(device):
    return "c550" in torch.cuda.get_device_name(device).lower()


@triton.jit
def _prefill_h16_scores(
    Q,
    KV,
    INDICES,
    SINK,
    LENGTHS,
    P,
    ALPHA,
    FACTOR,
    MAXIMUM,
    LSE,
    kv_rows,
    scale,
    TOPK: tl.constexpr,
    HAVE_LENGTH: tl.constexpr,
    HAVE_SINK: tl.constexpr,
):
    # One program per query. Save each local numerator and the factor
    # needed to rescale the preceding PV accumulator after this chunk.
    row = tl.program_id(0)
    heads = tl.arange(0, 16)
    d = tl.arange(0, 256)
    keys = tl.arange(0, 16)
    q = Q + (row * 16 + heads[:, None]) * 512 + d[None, :]
    q_lo = tl.load(q)
    q_hi = tl.load(q + 256)
    maximum = tl.full((16,), -float("inf"), tl.float32)
    denominator = tl.zeros((16,), tl.float32)
    length = tl.load(LENGTHS + row) if HAVE_LENGTH else TOPK
    limit = tl.minimum(tl.maximum(length, 0), TOPK)
    for i in range(tl.cdiv(limit, 16)):
        col = i * 16 + keys
        ids = tl.load(INDICES + row * TOPK + col, col < limit, other=-1)
        valid = (ids >= 0) & (ids < kv_rows)
        safe = tl.where(valid, ids, 0).to(tl.int64)
        ptr = KV + safe[None, :] * 512 + d[:, None]
        lo = tl.load(ptr, cache_modifier=".cg")
        hi = tl.load(ptr + 256, cache_modifier=".cg")
        logits = tl.dot(q_lo, lo, out_dtype=tl.float32)
        logits = tl.dot(q_hi, hi, logits, out_dtype=tl.float32)
        logits = tl.where(valid[None, :], logits * scale, -float("inf"))
        updated = tl.maximum(maximum, tl.max(logits, 1))
        anchor = tl.where(updated == -float("inf"), 0.0, updated)
        probs = tl.exp(logits - anchor[:, None])
        alpha = tl.exp(maximum - anchor)
        denominator = denominator * alpha + tl.sum(probs, 1)
        offset = (row * (TOPK // 16) + i) * 16 + heads
        tl.store(P + offset[:, None] * 16 + keys[None, :], probs.to(tl.bfloat16))
        tl.store(ALPHA + offset, alpha)
        maximum = updated

    # The sink changes the output weight only. Its logit is excluded from both statistics.
    active = maximum != -float("inf")
    index = row * 16 + heads
    tl.store(MAXIMUM + index, maximum)
    tl.store(LSE + index, tl.where(active, maximum + tl.log(denominator), float("inf")))
    if HAVE_SINK:
        sink = tl.load(SINK + heads)
        safe_sink = tl.where(sink == float("inf"), 0.0, sink)
        anchor = tl.maximum(tl.where(active, maximum, 0.0), safe_sink)
        weight = tl.exp(maximum - anchor)
        norm = denominator * weight + tl.exp(safe_sink - anchor)
        factor = tl.where(
            active & (sink != float("inf")), weight / tl.where(norm > 0, norm, 1.0), 0.0
        )
    else:
        factor = tl.where(active, 1.0 / tl.where(active, denominator, 1.0), 0.0)
    tl.store(FACTOR + index, factor)


@triton.jit
def _prefill_h16_values(
    KV,
    INDICES,
    LENGTHS,
    P,
    ALPHA,
    FACTOR,
    OUT,
    kv_rows,
    TOPK: tl.constexpr,
    HAVE_LENGTH: tl.constexpr,
):
    # Four programs reuse the same softmax state, each covering 128 value columns.
    row = tl.program_id(0)
    d = tl.program_id(1) * 128 + tl.arange(0, 128)
    heads = tl.arange(0, 16)
    keys = tl.arange(0, 16)
    length = tl.load(LENGTHS + row) if HAVE_LENGTH else TOPK
    limit = tl.minimum(tl.maximum(length, 0), TOPK)
    acc = tl.zeros((128, 16), tl.float32)
    for i in range(tl.cdiv(limit, 16)):
        col = i * 16 + keys
        ids = tl.load(INDICES + row * TOPK + col, col < limit, other=-1)
        valid = (ids >= 0) & (ids < kv_rows)
        safe = tl.where(valid, ids, 0).to(tl.int64)
        v = tl.load(
            KV + safe[None, :] * 512 + d[:, None],
            valid[None, :],
            other=0.0,
            cache_modifier=".cg",
        )
        offset = (row * (TOPK // 16) + i) * 16 + heads
        probs = tl.load(P + offset[:, None] * 16 + keys[None, :])
        alpha = tl.load(ALPHA + offset)
        acc = tl.dot(v, tl.trans(probs), acc * alpha[None, :], out_dtype=tl.float32)
    factor = tl.load(FACTOR + row * 16 + heads)
    result = tl.trans(acc) * factor[:, None]
    tl.store(
        OUT + (row * 16 + heads[:, None]) * 512 + d[None, :], result.to(tl.bfloat16)
    )


def _prefill_h16(q, kv, indices, sm_scale, sink, lengths):
    logger.debug("GEMS_METAX FLASH_MLA_SPARSE_FWD")
    rows = q.shape[0]
    topk = indices.shape[-1]
    out = torch.empty_like(q)
    maximum = torch.empty((rows, 16), device=q.device, dtype=torch.float32)
    lse = torch.empty_like(maximum)
    factor = torch.empty_like(maximum)
    # Bounded by 40.5 MiB for 1024 queries and 1152 candidate keys.
    probs = torch.empty((rows, topk // 16, 16, 16), device=q.device, dtype=q.dtype)
    alpha = torch.empty((rows, topk // 16, 16), device=q.device, dtype=torch.float32)
    with torch.cuda.device(q.device):
        _prefill_h16_scores[(rows,)](
            q,
            kv,
            indices,
            sink,
            lengths,
            probs,
            alpha,
            factor,
            maximum,
            lse,
            kv.shape[0],
            sm_scale,
            topk,
            lengths is not None,
            sink is not None,
            num_warps=2,
            num_stages=1,
        )
        _prefill_h16_values[(rows, 4)](
            kv,
            indices,
            lengths,
            probs,
            alpha,
            factor,
            out,
            kv.shape[0],
            topk,
            lengths is not None,
            num_warps=1,
            num_stages=1,
        )
    return out, maximum, lse


@wraps(_generic)
def flash_mla_sparse_fwd(
    q, kv, indices, sm_scale, d_v=512, attn_sink=None, topk_length=None
):
    """Use C550 H16 prefill or H8 decode for the supported BF16 layouts."""
    # Keep the split path in the small-batch range validated on C550.
    rows = q.shape[0] if q.ndim else 0
    # A physical tensor of 16 real heads only. A wider Q must compute every head.
    if (
        1008 <= rows <= 1024
        and q.shape == (rows, 16, 512)
        and kv.ndim == 3
        and kv.shape[0] > 0
        and kv.shape[1:] == (1, 512)
        and indices.ndim == 3
        and indices.shape[:2] == (rows, 1)
        and indices.shape[2] in (128, 256, 1152)
        and q.dtype == kv.dtype == torch.bfloat16
        and indices.dtype == torch.int32
        and d_v == 512
        and q.is_cuda
        and (
            attn_sink is None
            or (attn_sink.shape == (16,) and attn_sink.dtype == torch.float32)
        )
        and (
            topk_length is None
            or (topk_length.shape == (rows,) and topk_length.dtype == torch.int32)
        )
        and all(
            t is None or (t.is_contiguous() and t.device == q.device)
            for t in (q, kv, indices, attn_sink, topk_length)
        )
        and _is_c550(q.device)
    ):
        return _prefill_h16(q, kv, indices, sm_scale, attn_sink, topk_length)
    if not (
        0 < rows <= 7
        and q.shape == (rows, _HEADS, _QK)
        and kv.ndim == 3
        and kv.shape[1:] == (1, _QK)
        and indices.shape == (rows, 1, _TOPK)
        and q.dtype == kv.dtype == torch.bfloat16
        and indices.dtype == torch.int32
        and d_v == _VALUE
        and sm_scale == 0.0625
        and q.is_cuda
        and (
            attn_sink is None
            or (attn_sink.shape == (_HEADS,) and attn_sink.dtype == torch.float32)
        )
        and (
            topk_length is None
            or (topk_length.shape == (rows,) and topk_length.dtype == torch.int32)
        )
        and all(
            t is None or (t.is_contiguous() and t.device == q.device)
            for t in (q, kv, indices, attn_sink, topk_length)
        )
        and _is_c550(q.device)
    ):
        return _generic(q, kv, indices, sm_scale, d_v, attn_sink, topk_length)
    logger.debug("GEMS_METAX FLASH_MLA_SPARSE_FWD")

    splits = _TOPK // _KEYS_PER_SPLIT
    partial = torch.empty(
        (rows, splits, _HEADS, _VALUE), device=q.device, dtype=torch.float32
    )
    stats = torch.empty((rows, splits, _HEADS, 2), device=q.device, dtype=torch.float32)
    out = torch.empty((rows, _HEADS, _VALUE), device=q.device, dtype=q.dtype)
    max_logits = torch.empty((rows, _HEADS), device=q.device, dtype=torch.float32)
    lse = torch.empty_like(max_logits)
    with torch.cuda.device(q.device):
        _split_partial[(splits, rows)](
            q,
            kv,
            indices,
            topk_length,
            partial,
            stats,
            kv.shape[0],
            sm_scale,
            _HEADS,
            _QK,
            _VALUE,
            _TOPK,
            _KEYS_PER_SPLIT,
            topk_length is not None,
            num_warps=2,
            num_stages=1,
        )
        _split_merge[(_VALUE // 64, _HEADS, rows)](
            partial,
            stats,
            attn_sink,
            out,
            max_logits,
            lse,
            _HEADS,
            _VALUE,
            splits,
            attn_sink is not None,
            num_warps=4,
            num_stages=1,
        )
    return out, max_logits, lse
