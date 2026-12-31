# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors

from __future__ import annotations

import logging

import torch
import triton
import triton.language as tl

from flaggems_vllm import runtime

logger = logging.getLogger(__name__)

_NUM_HEADS = 8
_KEY_DIM = 576
_VALUE_DIM = 512
_BLOCK_SIZE = 64
_QUERIES_PER_PACK = 4
_MAX_CONTEXT = 2048
_MIN_POSITIVE_FP32 = 2.0**-149
_MAX_FP32 = torch.finfo(torch.float32).max


@triton.jit
def _paged_causal_prefill_kernel(
    query,
    kv,
    table,
    pack_requests,
    pack_queries,
    causal_end,
    sink,
    output,
    max_logits,
    lse,
    num_queries,
    num_requests,
    num_blocks,
    table_width,
    max_context_len,
    scale,
    HAS_SINK: tl.constexpr,
):
    # Each program handles 4 queries from the same request. All 32 query/head
    # pairs reuse the same 16-token tile of the shared latent KV cache.
    pack = tl.program_id(0).to(tl.int64)
    lanes = tl.arange(0, 32)
    head = lanes % 8
    req = tl.load(pack_requests + pack)
    req_valid = (req >= 0) & (req < num_requests)
    row = tl.load(pack_queries + pack * 4 + lanes // 8)
    active = req_valid & (row >= 0) & (row < num_queries)
    row = tl.where(active, row, 0).to(tl.int64)
    end = tl.load(causal_end + row, mask=active, other=0)
    end = tl.minimum(tl.maximum(end, 0), max_context_len)

    feature = tl.arange(0, 256)
    rope_feature = tl.arange(0, 64)
    token = tl.arange(0, 16)
    query_base = query + (row * 8 + head)[:, None] * 576
    q0 = tl.load(query_base + feature[None, :], mask=active[:, None], other=0)
    q1 = tl.load(query_base + 256 + feature[None, :], mask=active[:, None], other=0)
    qr = tl.load(
        query_base + 512 + rope_feature[None, :], mask=active[:, None], other=0
    )

    logits_max = tl.full((32,), float("-inf"), tl.float32)
    exp_sum = tl.zeros((32,), tl.float32)
    acc0 = tl.zeros((32, 256), tl.float32)
    acc1 = tl.zeros((32, 256), tl.float32)
    pack_end = tl.max(end, axis=0)
    table_base = table + tl.where(req_valid, req, 0).to(tl.int64) * table_width

    # Each loop group covers 128 logical positions in 16-token tiles.
    # Every tile falls entirely in one 64-token physical cache block.
    for page in range(tl.cdiv(pack_end, 128)):
        for tile in range(8):
            tile_start = page * 128 + tile * 16
            positions = tile_start + token
            phys = tl.load(
                table_base + tile_start // 64,
                mask=req_valid & (tile_start < pack_end),
                other=-1,
            )
            slot_valid = (phys >= 0) & (phys < num_blocks) & (positions < pack_end)
            slots = phys.to(tl.int64) * 64 + positions % 64
            cache_base = kv + tl.where(slot_valid, slots, 0) * 576

            keys0 = tl.load(
                cache_base[None, :] + feature[:, None],
                mask=slot_valid[None, :],
                other=0,
            )
            scores = tl.dot(q0, keys0, out_dtype=tl.float32)
            keys1 = tl.load(
                cache_base[None, :] + 256 + feature[:, None],
                mask=slot_valid[None, :],
                other=0,
            )
            scores = tl.dot(q1, keys1, scores, out_dtype=tl.float32)
            keys_rope = tl.load(
                cache_base[None, :] + 512 + rope_feature[:, None],
                mask=slot_valid[None, :],
                other=0,
            )
            scores = tl.dot(qr, keys_rope, scores, out_dtype=tl.float32)

            visible = (
                active[:, None]
                & slot_valid[None, :]
                & (positions[None, :] < end[:, None])
            )
            scores = tl.where(visible, scores * scale, float("-inf"))
            next_max = tl.maximum(logits_max, tl.max(scores, axis=1))
            safe_max = tl.where(next_max == float("-inf"), 0.0, next_max)
            previous_weight = tl.math.exp(logits_max - safe_max)
            probability = tl.math.exp(scores - safe_max[:, None])
            exp_sum = exp_sum * previous_weight + tl.sum(probability, axis=1)
            probability_bf16 = probability.to(tl.bfloat16)

            values0 = tl.load(
                cache_base[:, None] + feature[None, :],
                mask=slot_valid[:, None],
                other=0,
            )
            acc0 = tl.dot(
                probability_bf16,
                values0,
                acc0 * previous_weight[:, None],
                out_dtype=tl.float32,
            )
            values1 = tl.load(
                cache_base[:, None] + 256 + feature[None, :],
                mask=slot_valid[:, None],
                other=0,
            )
            acc1 = tl.dot(
                probability_bf16,
                values1,
                acc1 * previous_weight[:, None],
                out_dtype=tl.float32,
            )
            logits_max = next_max

    has_keys = logits_max != float("-inf")
    stats_offset = row * 8 + head
    raw_lse = logits_max + tl.math.log(exp_sum)
    tl.store(max_logits + stats_offset, logits_max, mask=active)
    tl.store(lse + stats_offset, tl.where(has_keys, raw_lse, float("inf")), mask=active)

    # The sink represents one extra logit with zero value. Leave both
    # statistics relative to the visible cache tokens, before the sink.
    if HAS_SINK:
        sink_logit = tl.load(sink + head)
        norm = tl.maximum(tl.where(has_keys, logits_max, 0.0), sink_logit)
        logit_weight = tl.math.exp(logits_max - norm)
        denom = exp_sum * logit_weight + tl.math.exp(sink_logit - norm)
        weight = tl.where(sink_logit == float("inf"), 0.0, logit_weight / denom)
    else:
        weight = 1.0 / tl.where(has_keys, exp_sum, 1.0)

    out_base = output + stats_offset[:, None] * 512 + feature[None, :]
    tl.store(
        out_base,
        tl.where(has_keys[:, None], acc0 * weight[:, None], 0.0),
        mask=active[:, None],
    )
    tl.store(
        out_base + 256,
        tl.where(has_keys[:, None], acc1 * weight[:, None], 0.0),
        mask=active[:, None],
    )


def _overlap(a: torch.Tensor, b: torch.Tensor) -> bool:
    # All the tensors have already been checked to be contiguous, same-device.
    if a.numel() == 0 or b.numel() == 0:
        return False
    a_start = a.data_ptr()
    b_start = b.data_ptr()
    return (
        a_start < b_start + b.numel() * b.element_size()
        and b_start < a_start + a.numel() * a.element_size()
    )


def flash_mla_paged_causal_prefill(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    pack_requests: torch.Tensor,
    pack_queries: torch.Tensor,
    causal_end: torch.Tensor,
    sm_scale: float,
    *,
    max_context_len: int,
    attn_sink: torch.Tensor | None = None,
    out: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """All-visible BF16 causal MLA prefill for eight local query heads on MetaX.

    Every logical position below the per-query exclusive `causal_end[Q]` is
    visible when its 64-token physical block is valid. `block_table[R,B]`
    maps logical blocks to physical blocks. Negative or out-of-range block
    IDs represent holes. Repeated physical blocks at different logical
    positions contribute once per logical position. Use a sparse MLA
    operator for explicit token selections.

    `q` is BF16[Q,8,576] and `kv_cache` is BF16[blocks,64,1,576] or
    BF16[slots,1,576] with a multiple of 64 slots. Each cache slot's first
    512 elements are also its value. Index tensors are int32. Each pack
    has one request ID in `pack_requests[P]` and four query IDs in
    `pack_queries[P,4]`, padded on the right with -1. The caller must
    ensure every query occurs exactly once, in a pack for its request.
    For every query, 0 <= causal_end <= max_context_len, which is a host
    bound at most 2048 and at most the block-table capacity.

    All tensors must be contiguous on the same MetaX device. The caller
    must keep device metadata valid during execution and graph replays.
    The launcher checks metadata such as shapes and strides without reading
    device values or synchronizing the stream.

    Returns (BF16[Q,8,512] values, FP32[Q,8] maximum logits, FP32[Q,8]
    natural-log LSE). The optional FP32[8] sink contributes only to output
    normalization. Empty visible sets return (zero, -inf, +inf). Pass
    `out` as a tuple of three disjoint destination tensors to reuse buffers.
    """
    logger.debug("GEMS_ENFLAME FLASH_MLA_PAGED_CAUSAL_PREFILL")
    if runtime.device.vendor_name not in ("metax", "enflame") or q.device.type not in (
        "cuda",
        "gcu",
    ):
        raise NotImplementedError(
            "paged causal MLA prefill requires a MetaX or Enflame device"
        )
    return _paged_causal_prefill(
        q,
        kv_cache,
        block_table,
        pack_requests,
        pack_queries,
        causal_end,
        sm_scale,
        max_context_len=max_context_len,
        attn_sink=attn_sink,
        out=out,
    )


def _paged_causal_prefill(
    q,
    kv_cache,
    block_table,
    pack_requests,
    pack_queries,
    causal_end,
    sm_scale,
    *,
    max_context_len,
    attn_sink=None,
    out=None,
):
    """Validate the tensors and launch the shared BF16 Triton kernel."""
    if (
        q.ndim != 3
        or q.shape[1:] != (_NUM_HEADS, _KEY_DIM)
        or q.dtype != torch.bfloat16
    ):
        raise ValueError("q must be BF16[Q,8,576]")
    if kv_cache.ndim == 4 and kv_cache.shape[1:] == (_BLOCK_SIZE, 1, _KEY_DIM):
        num_blocks = kv_cache.shape[0]
    elif kv_cache.ndim == 3 and kv_cache.shape[1:] == (1, _KEY_DIM):
        num_blocks, remainder = divmod(kv_cache.shape[0], _BLOCK_SIZE)
        if remainder:
            raise ValueError("flattened KV cache must have a multiple of 64 slots")
    else:
        raise ValueError("kv_cache must be BF16[blocks,64,1,576] or BF16[slots,1,576]")
    if kv_cache.dtype != torch.bfloat16:
        raise ValueError("kv_cache must use BF16")
    if block_table.ndim != 2 or block_table.dtype != torch.int32:
        raise ValueError("block_table must be int32[requests,max_blocks]")
    if type(max_context_len) is not int or not 0 <= max_context_len <= min(
        block_table.shape[1] * _BLOCK_SIZE, _MAX_CONTEXT
    ):
        raise ValueError("max_context_len must be in [0, min(2048, 64 * max_blocks)]")
    if (
        type(sm_scale) not in (float, int)
        or not _MIN_POSITIVE_FP32 <= sm_scale <= _MAX_FP32
    ):
        raise ValueError("sm_scale must be a positive Python number in FP32 range")

    num_queries = q.shape[0]
    if (
        pack_queries.ndim != 2
        or pack_queries.shape[1] != _QUERIES_PER_PACK
        or pack_queries.dtype != torch.int32
    ):
        raise ValueError("pack_queries must be int32[P,4]")
    num_packs = pack_queries.shape[0]
    if pack_requests.shape != (num_packs,) or pack_requests.dtype != torch.int32:
        raise ValueError("pack_requests must be int32[P]")
    if num_queries == 0:
        if num_packs != 0:
            raise ValueError("empty q requires empty pack metadata")
    elif (
        block_table.shape[0] == 0
        or not triton.cdiv(num_queries, 4) <= num_packs <= num_queries
    ):
        raise ValueError("pack metadata must cover the query rows")
    if causal_end.shape != (num_queries,) or causal_end.dtype != torch.int32:
        raise ValueError("causal_end must be int32[Q]")
    inputs = (q, kv_cache, block_table, pack_requests, pack_queries, causal_end)
    if attn_sink is not None:
        if attn_sink.shape != (_NUM_HEADS,) or attn_sink.dtype != torch.float32:
            raise ValueError("attn_sink must be FP32[8]")
        inputs = (*inputs, attn_sink)
    if any(t.device != q.device or not t.is_contiguous() for t in inputs):
        raise ValueError("inputs must be contiguous and on the same device")

    stats_shape = (num_queries, _NUM_HEADS)
    output_shape = (*stats_shape, _VALUE_DIM)
    if out is None:
        out = (
            torch.empty(output_shape, dtype=torch.bfloat16, device=q.device),
            torch.empty(stats_shape, dtype=torch.float32, device=q.device),
            torch.empty(stats_shape, dtype=torch.float32, device=q.device),
        )
    else:
        if (
            not isinstance(out, tuple)
            or len(out) != 3
            or any(not isinstance(t, torch.Tensor) for t in out)
            or out[0].shape != output_shape
            or out[0].dtype != torch.bfloat16
            or any(t.shape != stats_shape or t.dtype != torch.float32 for t in out[1:])
            or any(t.device != q.device or not t.is_contiguous() for t in out)
        ):
            raise ValueError(
                "out must hold contiguous values, max logits, and LSE on q.device"
            )
        for index, destination in enumerate(out):
            if any(_overlap(destination, source) for source in (*inputs, *out[:index])):
                raise ValueError("destination tensors must not overlap other tensors")

    if num_queries > 0:
        with torch.cuda.device(q.device):
            _paged_causal_prefill_kernel[(num_packs,)](
                q,
                kv_cache,
                block_table,
                pack_requests,
                pack_queries,
                causal_end,
                attn_sink,
                *out,
                num_queries,
                block_table.shape[0],
                num_blocks,
                block_table.shape[1],
                max_context_len,
                sm_scale,
                HAS_SINK=attn_sink is not None,
                num_warps=2,
                num_stages=1,
            )
    return out
