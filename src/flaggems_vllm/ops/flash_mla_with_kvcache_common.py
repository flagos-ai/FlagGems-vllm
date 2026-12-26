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

"""Shared scheduling, split reduction, dispatch and layout checks for sparse MLA decode."""

import torch
import triton
import triton.language as tl

from flaggems_vllm.utils import libentry

HEADS = tl.constexpr(64)
HEAD_DIM = tl.constexpr(512)
LN2 = tl.constexpr(0.6931471805599453)
LOG2E = 1.4426950408889634


def _cache_and_ids_supported(
    cache, ids, *, token_bytes, alignment, vector_indices=False
):
    page = cache.shape[1]
    if (
        page <= 0
        or page & (page - 1)
        or cache.shape[2:] != (1, token_bytes)
        or cache.element_size() != 1
        or cache.stride(-1) != 1
        or cache.stride(1) != token_bytes
        or cache.stride(0) % alignment
        or cache.data_ptr() % alignment
        or ids is None
        or not ids.is_contiguous()
    ):
        return False
    if vector_indices and (
        cache.shape[0] == 0 or ids.shape[-1] == 0 or ids.data_ptr() % 16
    ):
        return False
    return True


def _q_out_lse_supported(
    q, out, lse, *, head_dim_k, attn_sink=None, vector_indices=False
):
    if (
        q.shape[0] <= 0
        or q.dtype != torch.bfloat16
        or tuple(q.shape[1:]) != (1, 64, head_dim_k)
        or not q.is_contiguous()
    ):
        return False
    if attn_sink is not None and not attn_sink.is_contiguous():
        return False
    expected_out = (q.shape[0], 1, 64, 512)
    if out is not None and (
        tuple(out.shape) != expected_out
        or out.dtype != q.dtype
        or not out.is_contiguous()
    ):
        return False
    if lse is not None and (lse.dtype != torch.float32 or not lse.is_contiguous()):
        return False
    if vector_indices and (
        q.data_ptr() % 16 or (out is not None and out.data_ptr() % 16)
    ):
        return False
    return True


def model1_inputs_supported(
    q,
    kv,
    indices,
    out,
    lse,
    extra_kv,
    extra_indices,
    topk_length,
    extra_topk_length,
    *,
    alignment,
    attn_sink=None,
    vector_indices=False,
):
    if (
        topk_length is None
        or (extra_kv is not None and extra_topk_length is None)
        or not _q_out_lse_supported(
            q,
            out,
            lse,
            head_dim_k=512,
            attn_sink=attn_sink,
            vector_indices=vector_indices,
        )
    ):
        return False
    if not _cache_and_ids_supported(
        kv,
        indices,
        token_bytes=584,
        alignment=alignment,
        vector_indices=vector_indices,
    ):
        return False
    if extra_kv is not None and not _cache_and_ids_supported(
        extra_kv,
        extra_indices,
        token_bytes=584,
        alignment=alignment,
        vector_indices=vector_indices,
    ):
        return False
    return True


def v32_inputs_supported(
    q,
    kv,
    indices,
    out,
    lse,
    topk_length=None,
    *,
    alignment,
    attn_sink=None,
    vector_indices=False,
    require_out_lse=False,
):
    if topk_length is not None:
        return False
    if require_out_lse and (out is None or lse is None):
        return False
    if not _q_out_lse_supported(
        q,
        out,
        lse,
        head_dim_k=576,
        attn_sink=attn_sink,
        vector_indices=vector_indices,
    ):
        return False
    return _cache_and_ids_supported(
        kv,
        indices,
        token_bytes=656,
        alignment=alignment,
        vector_indices=vector_indices,
    )


_GENERIC_FNS = None


def _get_generic_fns():
    global _GENERIC_FNS
    if _GENERIC_FNS is None:
        from flaggems_vllm.ops.flash_mla_with_kvcache import _sparse_decode_dispatch
        from flaggems_vllm.ops.flash_mla_with_kvcache import (
            flash_mla_with_kvcache as flash_mla_with_kvcache_generic,
        )
        from flaggems_vllm.ops.flash_mla_with_kvcache import (
            prepare_call,
            validate_sparse_args,
        )

        _GENERIC_FNS = (
            _sparse_decode_dispatch,
            flash_mla_with_kvcache_generic,
            prepare_call,
            validate_sparse_args,
        )
    return _GENERIC_FNS


def dispatch_vendor_sparse(
    q,
    k_cache,
    block_table,
    cache_seqlens,
    head_dim_v,
    tile_scheduler_metadata,
    num_splits,
    softmax_scale,
    causal,
    is_fp8_kvcache,
    indices,
    attn_sink,
    extra_k_cache,
    extra_indices_in_kvcache,
    topk_length,
    extra_topk_length,
    out,
    scale_fmt,
    *,
    dense_decode_backend=None,
    usable=True,
    can_use_model1=None,
    run_model1=None,
    can_use_v32=None,
    run_v32=None,
):
    """Shared sparse-decode entry wrapper for vendor backends.

    Reuses the generic operator's metadata contract, argument checks, output
    allocation, dense decode, and portable sparse fallback.
    """
    sched_meta = tile_scheduler_metadata
    # Fast path for repeated steady-state V32 calls on an initialized sched_meta;
    # any mismatch falls through to prepare_call/validate_sparse_args so exact
    # assertion errors and dense/generic fallbacks remain unchanged.
    if (
        usable
        and indices is not None
        and sched_meta is not None
        and sched_meta.have_initialized
        and num_splits is None
        and not causal
        and is_fp8_kvcache
        and head_dim_v == 512
        and extra_k_cache is None
        and extra_indices_in_kvcache is None
        and extra_topk_length is None
        and out is not None
        and topk_length is None
        and can_use_v32 is not None
    ):
        cfg = sched_meta.config
        if cfg is not None:
            qs = q.shape
            ks = k_cache.shape
            ins = indices.shape
            b = qs[0]
            ps = ks[1] if len(ks) == 4 else 0
            tk = ins[2] if len(ins) == 3 else 0
            kdt = k_cache.dtype
            qdev = q.device
            kstr = k_cache.stride()
            if (
                b > 0
                and qs == (b, 1, 64, 576)
                and len(ks) == 4
                and ks[0] > 0
                and ps > 0
                and (ps & (ps - 1)) == 0
                and ks[2] == 1
                and ks[3] == 656
                and ins == (b, 1, tk)
                and tk > 0
                and (tk & 15) == 0
                and out.shape == (b, 1, 64, 512)
                and cfg.b == b
                and cfg.s_q == 1
                and cfg.h_q == 64
                and cfg.head_dim_k == 576
                and cfg.page_block_size == ps
                and cfg.h_k == 1
                and not cfg.causal
                and cfg.is_fp8_kvcache
                and cfg.topk == tk
                and cfg.extra_page_block_size is None
                and cfg.extra_topk is None
                and q.dtype is torch.bfloat16
                and out.dtype is torch.bfloat16
                and indices.dtype is torch.int32
                and (kdt is torch.uint8 or kdt is torch.float8_e4m3fn)
                and out.device == qdev
                and k_cache.device == qdev
                and indices.device == qdev
                and kstr[1] == 656
                and kstr[3] == 1
                and q.is_contiguous()
                and out.is_contiguous()
                and indices.is_contiguous()
                and (
                    (
                        kstr[0]
                        | k_cache.data_ptr()
                        | indices.data_ptr()
                        | q.data_ptr()
                        | out.data_ptr()
                    )
                    & 15
                )
                == 0
                and (
                    attn_sink is None
                    or (
                        attn_sink.dtype is torch.float32
                        and attn_sink.shape == (64,)
                        and attn_sink.device == qdev
                        and attn_sink.is_contiguous()
                    )
                )
            ):
                lse = torch.empty((b, 64, 1), dtype=torch.float32, device=qdev)
                run_v32(
                    q,
                    k_cache,
                    indices,
                    attn_sink=attn_sink,
                    out=out,
                    lse=lse,
                    sm_scale=(
                        0.041666666666666664 if softmax_scale is None else softmax_scale
                    ),
                    scale_fmt=scale_fmt,
                )
                return out, lse

    (
        _sparse_decode_dispatch,
        flash_mla_with_kvcache_generic,
        prepare_call,
        validate_sparse_args,
    ) = _get_generic_fns()

    if indices is None or not usable:
        return flash_mla_with_kvcache_generic(
            q,
            k_cache,
            block_table,
            cache_seqlens,
            head_dim_v,
            tile_scheduler_metadata,
            num_splits,
            softmax_scale,
            causal,
            is_fp8_kvcache,
            indices,
            attn_sink,
            extra_k_cache,
            extra_indices_in_kvcache,
            topk_length,
            extra_topk_length,
            out,
            scale_fmt,
            dense_decode_backend=dense_decode_backend,
        )

    out, lse, softmax_scale, topk = prepare_call(
        q,
        k_cache,
        head_dim_v,
        sched_meta,
        num_splits,
        softmax_scale,
        causal,
        is_fp8_kvcache,
        indices,
        extra_k_cache,
        extra_indices_in_kvcache,
        out,
    )
    validate_sparse_args(
        q,
        k_cache,
        indices,
        attn_sink,
        topk_length,
        extra_k_cache,
        extra_indices_in_kvcache,
        extra_topk_length,
        head_dim_v,
        topk,
        causal,
        is_fp8_kvcache,
    )

    head_dim_k = q.shape[3]
    sink_ok = attn_sink is None or attn_sink.is_contiguous()
    if (
        head_dim_k == 512
        and sink_ok
        and can_use_model1 is not None
        and can_use_model1(
            q,
            k_cache,
            indices,
            out,
            lse,
            extra_k_cache,
            extra_indices_in_kvcache,
            topk_length,
            extra_topk_length,
        )
    ):
        run_model1(
            q,
            k_cache,
            indices,
            attn_sink=attn_sink,
            topk_length=topk_length,
            extra_kv=extra_k_cache,
            extra_indices=extra_indices_in_kvcache,
            extra_topk_length=extra_topk_length,
            out=out,
            lse=lse,
            sm_scale=softmax_scale,
            sched_meta=sched_meta,
        )
        return out, lse

    if (
        head_dim_k == 576
        and sink_ok
        and can_use_v32 is not None
        and can_use_v32(q, k_cache, indices, out, lse, topk_length)
    ):
        run_v32(
            q,
            k_cache,
            indices,
            attn_sink=attn_sink,
            out=out,
            lse=lse,
            sm_scale=softmax_scale,
            scale_fmt=scale_fmt,
        )
        return out, lse

    _sparse_decode_dispatch(
        q,
        k_cache,
        indices,
        out,
        lse,
        attn_sink,
        topk_length,
        extra_k_cache,
        extra_indices_in_kvcache,
        extra_topk_length,
        q.shape[0],
        q.shape[1],
        q.shape[2],
        head_dim_k,
        head_dim_v,
        topk,
        k_cache.shape[1],
        softmax_scale,
        is_fp8_kvcache,
        sched_meta,
    )
    return out, lse


@triton.jit
def request_tiles(
    lengths, extra_lengths, b, HAS_EXTRA: tl.constexpr, BLOCK_N: tl.constexpr
):
    """Tiles of request b: its main tiles (at least one), then its extra tiles."""
    tiles = (tl.maximum(tl.load(lengths + b), 1) + BLOCK_N - 1) // BLOCK_N
    if HAS_EXTRA:
        tiles += (tl.maximum(tl.load(extra_lengths + b), 0) + BLOCK_N - 1) // BLOCK_N
    return tiles


@triton.jit
def schedule_model1(
    lengths,
    extra_lengths,
    metadata,
    split_prefix,
    batch,
    PARTS: tl.constexpr,
    HAS_EXTRA: tl.constexpr,
    OVERHEAD: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """One program fills the partitions greedily: each request costs its tiles
    plus OVERHEAD, and each partition takes up to an even share of the total.
    Per partition it records the first request, its first tile, the last
    request, its end tile (exclusive), and which split of the first request
    the partition holds; split_prefix numbers every request's splits."""
    if batch <= 0:
        tl.store(split_prefix, 0)
        for part in range(PARTS):
            base = metadata + part * 8
            tl.store(base, 0)
            tl.store(base + 1, 0)
            tl.store(base + 2, -1)
            tl.store(base + 3, 0)
            tl.store(base + 4, 0)
        return
    total = 0
    for b in range(batch):
        total += request_tiles(lengths, extra_lengths, b, HAS_EXTRA, BLOCK_N) + OVERHEAD
    payload = (total + PARTS - 1) // PARTS + OVERHEAD
    tl.store(split_prefix, 0)
    now_idx = 0
    now_block = 0
    now_split = 0
    splits = 0
    for part in range(PARTS):
        base = metadata + part * 8
        tl.store(base, now_idx)
        tl.store(base + 1, now_block)
        tl.store(base + 4, now_split)
        remain = payload
        going = now_idx < batch
        while going:
            rest = (
                request_tiles(lengths, extra_lengths, now_idx, HAS_EXTRA, BLOCK_N)
                - now_block
            )
            if remain >= rest + OVERHEAD:
                splits += now_split + 1
                tl.store(split_prefix + now_idx + 1, splits)
                remain -= rest + OVERHEAD
                now_idx += 1
                now_block = 0
                now_split = 0
                going = now_idx < batch
            else:
                if remain > OVERHEAD:
                    now_block += remain - OVERHEAD
                    now_split += 1
                going = False
        if now_block > 0:
            tl.store(base + 2, now_idx)
            tl.store(base + 3, now_block)
        else:
            tl.store(base + 2, now_idx - 1)
            tl.store(
                base + 3,
                request_tiles(
                    lengths,
                    extra_lengths,
                    tl.maximum(now_idx - 1, 0),
                    HAS_EXTRA,
                    BLOCK_N,
                ),
            )


@triton.jit
def uniform_part_range(part, total_tiles, parts):
    """Exact balanced tile interval [begin, end) for partition ``part``."""
    base = total_tiles // parts
    rem = total_tiles % parts
    begin = part * base + tl.minimum(part, rem)
    end = begin + base + tl.where(part < rem, 1, 0)
    return begin, end


@triton.jit
def uniform_tile_part(tile, total_tiles, parts):
    """Partition owning global tile ``tile`` under ``uniform_part_range``."""
    base = total_tiles // parts
    rem = total_tiles % parts
    cutoff = rem * (base + 1)
    return tl.where(
        tile < cutoff,
        tile // (base + 1),
        rem + (tile - cutoff) // tl.maximum(base, 1),
    )


@triton.jit
def sink_factor(sink, h, lse):
    """exp(lse) / (exp(lse) + exp(sink)), including sink = +-inf and lse = +inf."""
    sink_value = tl.load(sink + h)
    return tl.where(
        sink_value == float("inf"), 0.0, 1.0 / (1.0 + tl.exp(sink_value - lse))
    )


@triton.jit
def _merge_range(
    b,
    first,
    end,
    partial,
    partial_lse,
    sink,
    out,
    lse,
    HAS_SINK: tl.constexpr,
    GROUP: tl.constexpr,
):
    h = tl.program_id(1) * GROUP + tl.arange(0, GROUP)
    rows = h[:, None] * HEAD_DIM + tl.arange(0, HEAD_DIM)[None, :]
    maximum = tl.full((GROUP,), float("-inf"), tl.float32)
    denominator = tl.zeros((GROUP,), tl.float32)
    result = tl.zeros((GROUP, HEAD_DIM), tl.float32)
    for split in range(first, end):
        value = tl.load(partial_lse + split * HEADS + h)
        new_maximum = tl.maximum(maximum, value)
        safe = tl.where(new_maximum == float("-inf"), 0.0, new_maximum)
        alpha = tl.exp2(maximum - safe)
        weight = tl.exp2(value - safe)
        piece = tl.load(partial + split * HEADS * HEAD_DIM + rows).to(tl.float32)
        result = result * alpha[:, None] + piece * weight[:, None]
        denominator = denominator * alpha + weight
        maximum = new_maximum
    valid = denominator > 0
    natural = tl.where(valid, (tl.log2(denominator) + maximum) * LN2, float("inf"))
    factor = tl.where(valid, 1.0 / denominator, 0.0)
    if HAS_SINK:
        factor *= sink_factor(sink, h, natural)
    tl.store(
        out + b * HEADS * HEAD_DIM + rows,
        (result * factor[:, None]).to(tl.bfloat16),
    )
    tl.store(lse + b * HEADS + h, natural)


def optimal_uniform_parts(batch: int, tiles: int, max_parts: int) -> int:
    """Return the fewest partitions (<= max_parts) achieving the same max tiles/part."""
    total_tiles = batch * tiles
    max_per_part = (total_tiles + max_parts - 1) // max_parts
    return (total_tiles + max_per_part - 1) // max_per_part


@triton.jit
def combine_many_item(
    b,
    h,
    d_slice,
    first,
    end,
    partial,
    partial_lse,
    sink,
    out,
    lse,
    HAS_SINK: tl.constexpr,
    MAX_SPLITS: tl.constexpr,
    CHUNK: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Merge a high-split-count request head (or BLOCK_D slice of it) in chunks."""
    every = tl.arange(0, MAX_SPLITS)
    c = tl.arange(0, CHUNK)
    d = d_slice * BLOCK_D + tl.arange(0, BLOCK_D)
    values = tl.load(
        partial_lse + (first + every) * HEADS + h,
        mask=first + every < end,
        other=float("-inf"),
    )
    maximum = tl.max(values, 0)
    safe = tl.where(maximum == float("-inf"), 0.0, maximum)
    denominator = tl.sum(tl.exp2(values - safe), 0)
    result = tl.zeros((BLOCK_D,), tl.float32)
    for start in range(first, end, CHUNK):
        split = start + c
        ok = split < end
        weight = tl.exp2(
            tl.load(partial_lse + split * HEADS + h, mask=ok, other=float("-inf"))
            - safe
        )
        piece = tl.load(
            partial + (split[:, None] * HEADS + h) * HEAD_DIM + d[None, :],
            mask=ok[:, None],
            other=0.0,
        ).to(tl.float32)
        result += tl.sum(piece * weight[:, None], 0)
    valid = denominator > 0
    natural = tl.where(valid, (tl.log2(denominator) + maximum) * LN2, float("inf"))
    factor = tl.where(valid, 1.0 / denominator, 0.0)
    if HAS_SINK:
        factor *= sink_factor(sink, h, natural)
    tl.store(out + (b * HEADS + h) * HEAD_DIM + d, (result * factor).to(tl.bfloat16))
    if d_slice == 0:
        tl.store(lse + b * HEADS + h, natural)


@libentry()
@triton.jit
def combine(
    partial,
    partial_lse,
    split_prefix,
    sink,
    out,
    lse,
    HAS_SINK: tl.constexpr,
    GROUP: tl.constexpr,
):
    """Merge a request's splits (GROUP heads per program), then apply the sink."""
    b = tl.program_id(0)
    first = tl.load(split_prefix + b)
    end = tl.load(split_prefix + b + 1)
    if end - first > 1:
        _merge_range(
            b, first, end, partial, partial_lse, sink, out, lse, HAS_SINK, GROUP
        )


@libentry()
@triton.jit
def combine_uniform(
    partial,
    partial_lse,
    sink,
    out,
    lse,
    batch,
    parts,
    TILES: tl.constexpr,
    HAS_SINK: tl.constexpr,
    GROUP: tl.constexpr,
):
    """Merge splits addressed by disjoint slot ``b + part`` under uniform_part_range."""
    b = tl.program_id(0)
    total_tiles = batch * TILES
    p0 = uniform_tile_part(b * TILES, total_tiles, parts)
    p1 = uniform_tile_part((b + 1) * TILES - 1, total_tiles, parts)
    if p1 > p0:
        _merge_range(
            b,
            b + p0,
            b + p1 + 1,
            partial,
            partial_lse,
            sink,
            out,
            lse,
            HAS_SINK,
            GROUP,
        )


@libentry()
@triton.jit
def combine_uniform_many(
    partial,
    partial_lse,
    sink,
    out,
    lse,
    batch,
    parts,
    TILES: tl.constexpr,
    HAS_SINK: tl.constexpr,
    MAX_SPLITS: tl.constexpr,
    CHUNK: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Chunked uniform split combine for small-batch high-split-count regimes."""
    d_slices: tl.constexpr = HEAD_DIM // BLOCK_D
    total_tiles = batch * TILES
    total_items = batch * HEADS * d_slices
    for item in range(tl.program_id(0), total_items, tl.num_programs(0)):
        d_slice = item % d_slices
        bh = item // d_slices
        b = bh // HEADS
        h = bh % HEADS
        p0 = uniform_tile_part(b * TILES, total_tiles, parts)
        p1 = uniform_tile_part((b + 1) * TILES - 1, total_tiles, parts)
        if p1 > p0:
            combine_many_item(
                b,
                h,
                d_slice,
                b + p0,
                b + p1 + 1,
                partial,
                partial_lse,
                sink,
                out,
                lse,
                HAS_SINK,
                MAX_SPLITS,
                CHUNK,
                BLOCK_D,
            )
