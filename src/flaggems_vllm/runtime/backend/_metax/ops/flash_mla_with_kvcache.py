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

"""MODEL1 and V32 sparse FP8 decode for MetaX (xcore1000 MACA bitcode via extern_libs)."""

import functools
import hashlib
import os
import subprocess
from pathlib import Path

import torch
import triton
import triton.language as tl
from triton.language.core import extern

from flaggems_vllm.ops.flash_mla_with_kvcache_common import (
    HEAD_DIM,
    HEADS,
    LN2,
    LOG2E,
    combine_many_item,
    combine_uniform,
    dispatch_vendor_sparse,
    model1_inputs_supported,
    optimal_uniform_parts,
    request_tiles,
    sink_factor,
    v32_inputs_supported,
)
from flaggems_vllm.utils import libentry

BLOCK_N = 16
SCHEDULE_OVERHEAD = 5
COMBINE_MANY_PIECES = 8
COMBINE_PROGRAMS = 832
COMBINE_CHUNK = 4
COMBINE_GROUP = 8

_CORE = Path(__file__).with_suffix(".cu")
_M1_SIG = (
    tl.int64, tl.int64, tl.int64, tl.int32, tl.int64, tl.int64, tl.int32,
    tl.int64, tl.int32, tl.int64, tl.int32, tl.int64, tl.int64, tl.int32,
    tl.int64, tl.int64, tl.int64, tl.int64, tl.int64, tl.int64, tl.float32,
    tl.int32, tl.int32,
)  # fmt: skip
_V32_SIG = (
    tl.int64, tl.int64, tl.int64, tl.int32, tl.int64, tl.int32,
    tl.int64, tl.int64, tl.int64, tl.int64, tl.int64, tl.float32,
    tl.int32, tl.int32, tl.int32, tl.int32,
)  # fmt: skip


@functools.cache
def _mxcc_path():
    maca = os.environ.get("MACA_PATH")
    if not maca:
        return None
    path = Path(maca) / "mxgpu_llvm" / "bin" / "mxcc"
    return path if path.is_file() else None


@functools.cache
def _core_library():
    """Compile the shared MODEL1/V32 MACA core once per source into Triton's cache."""
    source = _CORE.read_bytes()
    cache = Path(os.environ.get("TRITON_CACHE_DIR", Path.home() / ".triton" / "cache"))
    path = cache / f"mla-fp8-{hashlib.sha256(source).hexdigest()[:16]}.bc"
    if not path.exists():
        cache.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(f".{os.getpid()}.tmp")
        subprocess.run(
            [
                str(_mxcc_path()),
                "-x",
                "maca",
                "--offload-arch=xcore1000",
                "-maca-device-only",
                "-fgpu-rdc",
                "-emit-llvm",
                "-c",
                "-O3",
                str(_CORE),
                "-o",
                str(partial),
            ],
            check=True,
        )
        partial.replace(path)
    return str(path)


@extern
def _partition_m1(*args, _semantic=None):
    return tl.core.extern_elementwise(
        "",
        "",
        list(args),
        {_M1_SIG: ("mla_partition", tl.float32)},
        is_pure=False,
        _semantic=_semantic,
    )


def _v32_extern(symbol: str):
    @extern
    def _fn(*args, _semantic=None):
        return tl.core.extern_elementwise(
            "",
            "",
            list(args),
            {_V32_SIG: (symbol, tl.float32)},
            is_pure=False,
            _semantic=_semantic,
        )

    return _fn


_partition_v32 = _v32_extern("mla_partition_v32")
_partition_v32_contig = _v32_extern("mla_partition_v32_contig")
_partition_v32_contig_ue8m0 = _v32_extern("mla_partition_v32_contig_ue8m0")


@libentry()
@triton.jit
def _sanitize_indices(ids, out_ids, n_elems, capacity, BLOCK: tl.constexpr):
    """Map out-of-range positive cache indices to -1 without touching in-range ones."""
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elems
    val = tl.load(ids + offs, mask=mask, other=-1)
    clean = tl.where((val >= 0) & (val.to(tl.int64) < capacity), val, -1)
    tl.store(out_ids + offs, clean, mask=mask)


@libentry()
@triton.jit
def _schedule(
    lengths,
    extra_lengths,
    metadata,
    split_requests,
    batch,
    PARTS: tl.constexpr,
    HAS_EXTRA: tl.constexpr,
    OVERHEAD: tl.constexpr,
    BLOCK: tl.constexpr,
):
    total = 0
    for b in range(batch):
        total += request_tiles(lengths, extra_lengths, b, HAS_EXTRA, BLOCK) + OVERHEAD
    payload = (total + PARTS - 1) // PARTS + OVERHEAD
    request = 0
    tile = 0
    pieces = 0
    splits = 0
    open_row = 0
    split_count = 0
    for part in range(PARTS):
        row = metadata + part * 8
        safe = tl.minimum(request, batch - 1)
        tl.store(row, request)
        tl.store(row + 1, tile)
        tl.store(row + 4, splits + pieces)
        tl.store(row + 5, tl.load(lengths + safe))
        tl.store(row + 6, tl.load(extra_lengths + safe))
        if pieces == 1:
            tl.store(split_requests + split_count * 4, request)
            tl.store(split_requests + split_count * 4 + 1, splits)
            open_row = split_count
            split_count += 1
        remain = payload
        going = request < batch
        while going:
            rest = (
                request_tiles(lengths, extra_lengths, request, HAS_EXTRA, BLOCK) - tile
            )
            if remain >= rest + OVERHEAD:
                splits += pieces + 1
                if pieces > 0:
                    tl.store(split_requests + open_row * 4 + 2, splits)
                remain -= rest + OVERHEAD
                request += 1
                tile = 0
                pieces = 0
                going = request < batch
            else:
                if remain > OVERHEAD:
                    tile += remain - OVERHEAD
                    pieces += 1
                going = False
        if tile > 0:
            tl.store(row + 2, request)
            tl.store(row + 3, tile)
            tl.store(row + 7, splits + pieces - 1)
        else:
            last = tl.maximum(request - 1, 0)
            tl.store(row + 2, request - 1)
            tl.store(
                row + 3,
                request_tiles(lengths, extra_lengths, last, HAS_EXTRA, BLOCK),
            )
            tl.store(row + 7, 0)
    tl.store(split_requests + PARTS * 4, split_count)


@libentry()
@triton.jit
def _attention_m1(
    q,
    cache,
    page_stride,
    page_shift,
    extra_cache,
    extra_page_stride,
    extra_page_shift,
    indices,
    topk,
    extra_indices,
    extra_topk,
    lengths,
    extra_lengths,
    has_extra,
    metadata,
    partial,
    partial_lse,
    out,
    lse,
    sink,
    scale_log2,
    batch,
):
    _partition_m1(
        tl.cast(q, tl.int64),
        tl.cast(cache, tl.int64),
        tl.cast(page_stride, tl.int64),
        tl.cast(page_shift, tl.int32),
        tl.cast(extra_cache, tl.int64),
        tl.cast(extra_page_stride, tl.int64),
        tl.cast(extra_page_shift, tl.int32),
        tl.cast(indices, tl.int64),
        tl.cast(topk, tl.int32),
        tl.cast(extra_indices, tl.int64),
        tl.cast(extra_topk, tl.int32),
        tl.cast(lengths, tl.int64),
        tl.cast(extra_lengths, tl.int64),
        tl.cast(has_extra, tl.int32),
        tl.cast(metadata, tl.int64),
        tl.cast(partial, tl.int64),
        tl.cast(partial_lse, tl.int64),
        tl.cast(out, tl.int64),
        tl.cast(lse, tl.int64),
        tl.cast(sink, tl.int64),
        tl.cast(scale_log2, tl.float32),
        tl.cast(batch, tl.int32),
        tl.program_id(0),
    )


@libentry()
@triton.jit
def _attention_v32(
    q,
    cache,
    page_stride,
    page_shift,
    indices,
    topk,
    partial,
    partial_lse,
    out,
    lse,
    sink,
    scale_log2,
    batch,
    parts,
    cap_u32,
    IS_CONTIG: tl.constexpr,
    UE8M0: tl.constexpr,
):
    q_i = tl.cast(q, tl.int64)
    c_i = tl.cast(cache, tl.int64)
    ps_i = tl.cast(page_stride, tl.int64)
    sh_i = tl.cast(page_shift, tl.int32)
    id_i = tl.cast(indices, tl.int64)
    tk_i = tl.cast(topk, tl.int32)
    p_i = tl.cast(partial, tl.int64)
    pl_i = tl.cast(partial_lse, tl.int64)
    o_i = tl.cast(out, tl.int64)
    l_i = tl.cast(lse, tl.int64)
    s_i = tl.cast(sink, tl.int64)
    sc_f = tl.cast(scale_log2, tl.float32)
    b_i = tl.cast(batch, tl.int32)
    pt_i = tl.cast(parts, tl.int32)
    cp_i = tl.cast(cap_u32, tl.int32)
    pid = tl.program_id(0)
    if IS_CONTIG:
        if UE8M0:
            _partition_v32_contig_ue8m0(
                q_i,
                c_i,
                ps_i,
                sh_i,
                id_i,
                tk_i,
                p_i,
                pl_i,
                o_i,
                l_i,
                s_i,
                sc_f,
                b_i,
                pt_i,
                cp_i,
                pid,
            )
        else:
            _partition_v32_contig(
                q_i,
                c_i,
                ps_i,
                sh_i,
                id_i,
                tk_i,
                p_i,
                pl_i,
                o_i,
                l_i,
                s_i,
                sc_f,
                b_i,
                pt_i,
                cp_i,
                pid,
            )
    else:
        _partition_v32(
            q_i,
            c_i,
            ps_i,
            sh_i,
            id_i,
            tk_i,
            p_i,
            pl_i,
            o_i,
            l_i,
            s_i,
            sc_f,
            b_i,
            pt_i,
            cp_i,
            pid,
        )


@triton.jit
def _finish(maximum, denominator, sink, h, HAS_SINK: tl.constexpr):
    valid = denominator > 0
    natural = tl.where(valid, (tl.log2(denominator) + maximum) * LN2, float("inf"))
    factor = tl.where(valid, 1.0 / denominator, 0.0)
    if HAS_SINK:
        factor *= sink_factor(sink, h, natural)
    return natural, factor


@libentry()
@triton.jit
def _combine(
    partial,
    partial_lse,
    split_requests,
    parts,
    sink,
    out,
    lse,
    HAS_SINK: tl.constexpr,
    MAX_SPLITS: tl.constexpr,
    CHUNK: tl.constexpr,
):
    count = tl.load(split_requests + parts * 4)
    for item in range(tl.program_id(0), count * HEADS, tl.num_programs(0)):
        r = item // HEADS
        h = item % HEADS
        b = tl.load(split_requests + r * 4)
        first = tl.load(split_requests + r * 4 + 1)
        end = tl.load(split_requests + r * 4 + 2)
        combine_many_item(
            b,
            h,
            0,
            first,
            end,
            partial,
            partial_lse,
            sink,
            out,
            lse,
            HAS_SINK,
            MAX_SPLITS,
            CHUNK,
            HEAD_DIM,
        )


@libentry()
@triton.jit
def _combine_groups(
    partial,
    partial_lse,
    split_requests,
    parts,
    sink,
    out,
    lse,
    HAS_SINK: tl.constexpr,
    GROUP: tl.constexpr,
):
    r = tl.program_id(0)
    if r < tl.load(split_requests + parts * 4):
        b = tl.load(split_requests + r * 4)
        first = tl.load(split_requests + r * 4 + 1)
        end = tl.load(split_requests + r * 4 + 2)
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
        natural, factor = _finish(maximum, denominator, sink, h, HAS_SINK)
        tl.store(
            out + b * HEADS * HEAD_DIM + rows,
            (result * factor[:, None]).to(tl.bfloat16),
        )
        tl.store(lse + b * HEADS + h, natural)


@functools.cache
def _parts(device):
    return torch.cuda.get_device_properties(device).multi_processor_count


@functools.cache
def _usable():
    """Verify the active Triton backend is MACA sm80 (xcore1000) with mxcc present."""
    if _mxcc_path() is None:
        return False
    try:
        target = triton.runtime.driver.active.get_current_target()
        return target.backend == "maca" and target.arch == 80 and target.warp_size == 64
    except Exception:
        return False


def can_use_model1(
    q,
    kv,
    indices,
    out,
    lse,
    extra_kv=None,
    extra_indices=None,
    topk_length=None,
    extra_topk_length=None,
):
    return model1_inputs_supported(
        q,
        kv,
        indices,
        out,
        lse,
        extra_kv,
        extra_indices,
        topk_length,
        extra_topk_length,
        alignment=8,
        vector_indices=True,
    )


def can_use_v32(q, kv, indices, out, lse, topk_length=None):
    return v32_inputs_supported(
        q, kv, indices, out, lse, topk_length, alignment=16, vector_indices=True
    )


def _clamp_indices(ids, capacity):
    out_ids = torch.empty_like(ids)
    n = ids.numel()
    _sanitize_indices[(triton.cdiv(n, 1024),)](
        ids, out_ids, n, capacity, BLOCK=1024, num_warps=4
    )
    return out_ids


def sparse_decode_model1(
    q,
    kv,
    indices,
    *,
    attn_sink,
    topk_length,
    extra_kv,
    extra_indices,
    extra_topk_length,
    out,
    lse,
    sm_scale,
    sched_meta=None,
):
    batch = q.shape[0]
    parts = _parts(q.device)
    has_extra = extra_kv is not None
    extra_cache = extra_kv if has_extra else kv
    extra_indices = extra_indices if has_extra else indices
    extra_lengths = extra_topk_length if has_extra else topk_length
    main_cap = kv.shape[0] * kv.shape[1]
    extra_cap = extra_cache.shape[0] * extra_cache.shape[1]
    clean_ids = _clamp_indices(indices, main_cap)
    clean_extra_ids = (
        _clamp_indices(extra_indices, extra_cap) if has_extra else clean_ids
    )
    if sched_meta is not None and sched_meta.tile_scheduler_metadata is not None:
        metadata = sched_meta.tile_scheduler_metadata
        split_requests = sched_meta.num_splits
    else:
        metadata = torch.empty((parts, 8), dtype=torch.int32, device=q.device)
        split_requests = torch.empty((parts + 1, 4), dtype=torch.int32, device=q.device)
        _schedule[(1,)](
            topk_length,
            extra_lengths,
            metadata,
            split_requests,
            batch,
            parts,
            has_extra,
            SCHEDULE_OVERHEAD,
            BLOCK_N,
            num_warps=1,
        )
        if sched_meta is not None:
            sched_meta.tile_scheduler_metadata = metadata
            sched_meta.num_splits = split_requests
    partial = torch.empty(
        (batch + parts, 64, 512), dtype=torch.bfloat16, device=q.device
    )
    partial_lse = torch.empty((batch + parts, 64), dtype=torch.float32, device=q.device)
    sink = attn_sink if attn_sink is not None else lse
    _attention_m1[(parts,)](
        q.data_ptr(),
        kv.data_ptr(),
        kv.stride(0),
        kv.shape[1].bit_length() - 1,
        extra_cache.data_ptr(),
        extra_cache.stride(0),
        extra_cache.shape[1].bit_length() - 1,
        clean_ids.data_ptr(),
        clean_ids.shape[-1],
        clean_extra_ids.data_ptr(),
        clean_extra_ids.shape[-1],
        topk_length.data_ptr(),
        extra_lengths.data_ptr(),
        int(has_extra),
        metadata.data_ptr(),
        partial.data_ptr(),
        partial_lse.data_ptr(),
        out.data_ptr(),
        lse.data_ptr(),
        attn_sink.data_ptr() if attn_sink is not None else 0,
        sm_scale * LOG2E,
        batch,
        num_warps=8,
        num_stages=1,
        extern_libs={"mla_fp8": _core_library()},
    )
    max_tiles = triton.cdiv(indices.shape[-1], BLOCK_N)
    if has_extra:
        max_tiles += triton.cdiv(extra_indices.shape[-1], BLOCK_N)
    if min(max_tiles, parts / batch) >= COMBINE_MANY_PIECES:
        _combine[(min(COMBINE_PROGRAMS, 64 * batch),)](
            partial,
            partial_lse,
            split_requests,
            parts,
            sink,
            out,
            lse,
            attn_sink is not None,
            triton.next_power_of_2(parts),
            COMBINE_CHUNK,
            num_warps=1,
        )
    else:
        _combine_groups[(parts, 64 // COMBINE_GROUP)](
            partial,
            partial_lse,
            split_requests,
            parts,
            sink,
            out,
            lse,
            attn_sink is not None,
            COMBINE_GROUP,
            num_warps=2,
        )


def _v32_parts(batch: int, tiles: int, max_parts: int) -> int:
    """Cap tiny-batch split fan-out and prefer even per-request splits near full occupancy."""
    max_splits = 32 if batch * 32 <= max_parts else 16
    cap = min(max_parts, batch * max_splits)
    if batch < cap:
        limit = min(max_splits, tiles, cap // batch)
        for splits in range(limit, 0, -1):
            if tiles % splits == 0:
                if batch * splits * 100 >= cap * 85:
                    return batch * splits
                break
    return optimal_uniform_parts(batch, tiles, cap)


def sparse_decode_v32(
    q,
    kv,
    indices,
    *,
    attn_sink,
    out,
    lse,
    sm_scale,
    scale_fmt=None,
):
    batch = q.shape[0]
    topk = indices.shape[-1]
    page_size = kv.shape[1]
    page_stride = kv.stride(0)
    is_contig = page_stride == page_size * 656
    tiles = topk // BLOCK_N
    parts = _v32_parts(batch, tiles, _parts(q.device))
    whole_only = batch % parts == 0
    if whole_only:
        partial = partial_lse = lse
    else:
        partial = torch.empty(
            (batch + parts, 64, 512), dtype=torch.bfloat16, device=q.device
        )
        partial_lse = torch.empty(
            (batch + parts, 64), dtype=torch.float32, device=q.device
        )
    sink = attn_sink if attn_sink is not None else lse
    cap_i32 = min(kv.shape[0] * page_size, 0x7FFFFFFF)
    _attention_v32[(parts,)](
        q.data_ptr(),
        kv.data_ptr(),
        page_stride,
        page_size.bit_length() - 1,
        indices.data_ptr(),
        topk,
        partial.data_ptr(),
        partial_lse.data_ptr(),
        out.data_ptr(),
        lse.data_ptr(),
        attn_sink.data_ptr() if attn_sink is not None else 0,
        sm_scale * LOG2E,
        batch,
        parts,
        cap_i32,
        is_contig,
        scale_fmt == "ue8m0",
        num_warps=8,
        num_stages=1,
        extern_libs={"mla_fp8": _core_library()},
    )
    if not whole_only:
        group = 1 if batch <= 16 else (2 if batch <= 40 else 4)
        warps = 2 if parts >= batch * 32 else 1
        combine_uniform[(batch, 64 // group)](
            partial,
            partial_lse,
            sink,
            out,
            lse,
            batch,
            parts,
            tiles,
            attn_sink is not None,
            group,
            num_warps=warps,
        )


def flash_mla_with_kvcache(
    q,
    k_cache,
    block_table,
    cache_seqlens,
    head_dim_v,
    tile_scheduler_metadata,
    num_splits=None,
    softmax_scale=None,
    causal=False,
    is_fp8_kvcache=False,
    indices=None,
    attn_sink=None,
    extra_k_cache=None,
    extra_indices_in_kvcache=None,
    topk_length=None,
    extra_topk_length=None,
    out=None,
    scale_fmt=None,
):
    """Sparse FP8 MLA decode on MetaX C550; falls back to generic otherwise."""
    return dispatch_vendor_sparse(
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
        usable=_usable(),
        can_use_model1=can_use_model1,
        run_model1=sparse_decode_model1,
        can_use_v32=can_use_v32,
        run_v32=sparse_decode_v32,
    )
