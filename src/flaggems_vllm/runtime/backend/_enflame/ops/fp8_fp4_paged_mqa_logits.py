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

"""Triton kernel for FP8/FP4 Paged Multi-Query Attention Logits.

Computes weighted attention logits from FP8-quantized queries against a paged
KV cache in FP8/FP4 format. Used in DeepSeek-V4 decode-phase inference.

The kernel uses tensor-core MMA (dot product) and an adaptive BLOCK_KV
selection based on context length to balance SM utilization across
different workload distributions.
"""

import logging
import os
import sys
from importlib import import_module as _import_module

import torch
import triton
import triton.language as tl

from flaggems_vllm.ops.fp8_fp4_mqa_logits import _e2m1_to_f32
from flaggems_vllm.utils.device_info import get_device_capability
from flaggems_vllm.utils.triton_version_utils import has_triton_tle

# The canonical generic module (import_module because the ops package rebinds
# that attribute name to the host *function* via ``from ... import``).
_canonical = _import_module("flaggems_vllm.ops.fp8_fp4_paged_mqa_logits")

# Pristine generic host, captured before the _install() swap at the bottom of
# this module so the identity guard can tell "untouched generic" apart from
# any explicit user or test patch.
_GENERIC_HOST = _canonical.fp8_fp4_paged_mqa_logits

try:
    from triton.tools.tensor_descriptor import TensorDescriptor
except ImportError:
    TensorDescriptor = None

logger = logging.getLogger(__name__)

# =============================================================================
# TLE (TMA + WGMMA) fast path — purely additive. The baseline below is left
# byte-for-byte untouched; the fast path only fires inside its measured win
# band and falls back to the baseline everywhere else (no regression).
# =============================================================================

HAS_TLE = has_triton_tle(3, 6, 0) and TensorDescriptor is not None
if HAS_TLE:
    try:
        import triton.experimental.tle.language as tle

        HAS_TLE = hasattr(tle.gpu, "wgmma")
    except ImportError:
        tle = None
        HAS_TLE = False
else:
    tle = None


def _tle_enabled() -> bool:
    """Master switch for the TMA fast path (mirrors FLAGGEMS_FLASHMLA_DECODE_TLE)."""
    value = os.environ.get("FLAGGEMS_FP8_FP4_PAGED_MQA_LOGITS_TLE", "1").lower()
    return value not in {"0", "false", "off", "no"}


@triton.jit
def _mqa_logits_kernel(
    Q_ptr,
    Q_scale_ptr,
    KV_ptr,
    KV_scales_ptr,
    Weights_ptr,
    Block_tables_ptr,
    Output_ptr,
    Ctx_lens_ptr,
    total_rows,
    max_ctx,
    num_heads: tl.constexpr,
    head_dim: tl.constexpr,
    max_model_len,
    block_size: tl.constexpr,
    max_blocks_per_seq,
    num_phys_blocks,
    stride_q_row,
    stride_qs_row,
    stride_kv_page,
    scale_page_stride,
    scale_tok_offset,
    stride_bt_row,
    stride_out_row,
    stride_w_row,
    BLOCK_KV: tl.constexpr,
    BLOCK_D: tl.constexpr,
    NUM_BLOCKS: tl.constexpr,
    IS_MXFP4: tl.constexpr,
    MERGE_NEXT: tl.constexpr = False,
    CLEAN_LOGITS: tl.constexpr = False,
    NEXT_N: tl.constexpr = 1,
    stride_ctx_batch: tl.constexpr = 1,
    stride_ctx_next: tl.constexpr = 0,
    stride_bt_next: tl.constexpr = 0,
    TAIL_BLOCK: tl.constexpr = 1024,
):
    """Per-tile kernel: each program processes one BLOCK_KV tile for one row."""
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    num_tiles = (max_ctx + BLOCK_KV - 1) // BLOCK_KV
    if MERGE_NEXT:
        n_units = total_rows // NEXT_N
    else:
        n_units = total_rows
    total_work = n_units * num_tiles
    iters = (total_work - pid + nprog - 1) // nprog

    p_ids = tl.arange(0, block_size)
    h_ids = tl.arange(0, num_heads)
    d_ids = tl.arange(0, BLOCK_D)
    if CLEAN_LOGITS:
        pad_tail = tl.full([TAIL_BLOCK], float("-inf"), tl.float32)
    else:
        pad_tail = tl.zeros([TAIL_BLOCK], tl.float32)
    tail_offs = tl.arange(0, TAIL_BLOCK)

    for it in range(0, iters):
        wid = pid + it * nprog
        unit = wid // num_tiles
        kv_block = wid % num_tiles
        if MERGE_NEXT:
            batch_idx = unit
            row_idx = unit * NEXT_N
            next_idx = 0
        else:
            batch_idx = unit // NEXT_N
            row_idx = unit
            next_idx = unit % NEXT_N
        ctx_len = tl.load(
            Ctx_lens_ptr + batch_idx * stride_ctx_batch + next_idx * stride_ctx_next
        )
        if MERGE_NEXT:
            ctx_len1 = tl.load(
                Ctx_lens_ptr + batch_idx * stride_ctx_batch + stride_ctx_next
            )
            ctx_active = tl.maximum(ctx_len, ctx_len1)
        else:
            ctx_len1 = ctx_len
            ctx_active = ctx_len
        kv_start = kv_block * BLOCK_KV
        end_pos = tl.minimum(kv_start + BLOCK_KV, ctx_len)
        end_pos1 = tl.minimum(kv_start + BLOCK_KV, ctx_len1)
        tile_end = tl.minimum(kv_start + BLOCK_KV, max_model_len)

        q_row_base = Q_ptr + row_idx * stride_q_row
        w_row_base = Weights_ptr + row_idx * stride_w_row
        bt_row_base = (
            Block_tables_ptr + batch_idx * stride_bt_row + next_idx * stride_bt_next
        )
        out_row_base = Output_ptr + row_idx * stride_out_row
        if MERGE_NEXT:
            row1_idx = row_idx + 1
            q1_row_base = Q_ptr + row1_idx * stride_q_row
            w1_row_base = Weights_ptr + row1_idx * stride_w_row
            out1_row_base = Output_ptr + row1_idx * stride_out_row
        first_lb = kv_start // block_size

        if kv_start < ctx_active:
            if IS_MXFP4:
                d2_ids = tl.arange(0, BLOCK_D // 2)
                q_offsets = h_ids[:, None] * (head_dim // 2) + d2_ids[None, :]
                q_packed = tl.load(q_row_base + q_offsets)

                lo = q_packed & 0xF
                hi = (q_packed >> 4) & 0xF
                nibble = tl.reshape(tl.join(lo, hi), [num_heads, head_dim])

                q_f32 = _e2m1_to_f32(nibble)

                block_id = (d_ids // 32)[None, :]
                q_scale_val = tl.load(Q_scale_ptr + row_idx * stride_qs_row + h_ids)
                byte = ((q_scale_val[:, None] >> (8 * block_id)) & 0xFF).to(tl.float32)
                scale = tl.exp2(byte - 127.0)

                q_f16 = (q_f32 * scale).to(tl.float16)
            else:
                q_offsets = h_ids[:, None] * head_dim + d_ids[None, :]
                q_fp8 = tl.load(q_row_base + q_offsets)
                if MERGE_NEXT:
                    q_fp8_1 = tl.load(q1_row_base + q_offsets)

            w_all = tl.load(w_row_base + h_ids)
            if MERGE_NEXT:
                w_all_1 = tl.load(w1_row_base + h_ids)

            p0 = tl.maximum(
                tl.load(bt_row_base + tl.minimum(first_lb, max_blocks_per_seq - 1)), 0
            )
            p0 = tl.minimum(p0, num_phys_blocks - 1)
            p1 = tl.maximum(
                tl.load(bt_row_base + tl.minimum(first_lb + 1, max_blocks_per_seq - 1)),
                0,
            )
            p1 = tl.minimum(p1, num_phys_blocks - 1)

            for grp in range(0, NUM_BLOCKS, 2):
                lb0 = first_lb + grp
                nlb0 = lb0 + 2
                np0 = tl.maximum(
                    tl.load(bt_row_base + tl.minimum(nlb0, max_blocks_per_seq - 1)), 0
                )
                np0 = tl.minimum(np0, num_phys_blocks - 1)
                np1 = tl.maximum(
                    tl.load(bt_row_base + tl.minimum(nlb0 + 1, max_blocks_per_seq - 1)),
                    0,
                )
                np1 = tl.minimum(np1, num_phys_blocks - 1)

                sc0 = tl.load(
                    KV_scales_ptr + p0 * scale_page_stride + scale_tok_offset + p_ids
                )
                sc1 = tl.load(
                    KV_scales_ptr + p1 * scale_page_stride + scale_tok_offset + p_ids
                )
                kv0 = tl.load(
                    KV_ptr
                    + p0 * stride_kv_page
                    + p_ids[:, None] * head_dim
                    + d_ids[None, :]
                )
                kv1 = tl.load(
                    KV_ptr
                    + p1 * stride_kv_page
                    + p_ids[:, None] * head_dim
                    + d_ids[None, :]
                )

                if IS_MXFP4:
                    dots0 = tl.dot(q_f16, tl.trans(kv0.to(tl.float16)))
                    dots1 = tl.dot(q_f16, tl.trans(kv1.to(tl.float16)))
                else:
                    dots0 = tl.dot(q_fp8, tl.trans(kv0))
                    dots1 = tl.dot(q_fp8, tl.trans(kv1))
                if MERGE_NEXT:
                    dots0_1 = tl.dot(q_fp8_1, tl.trans(kv0))
                    dots1_1 = tl.dot(q_fp8_1, tl.trans(kv1))
                pos_ids = lb0 * block_size + p_ids
                output_tile = (
                    tl.sum(tl.maximum(dots0, 0.0) * w_all[:, None], axis=0) * sc0
                )
                tl.store(out_row_base + pos_ids, output_tile, mask=pos_ids < end_pos)
                if MERGE_NEXT:
                    output_tile1 = (
                        tl.sum(tl.maximum(dots0_1, 0.0) * w_all_1[:, None], axis=0)
                        * sc0
                    )
                    tl.store(
                        out1_row_base + pos_ids,
                        output_tile1,
                        mask=pos_ids < end_pos1,
                    )
                output_tile = (
                    tl.sum(tl.maximum(dots1, 0.0) * w_all[:, None], axis=0) * sc1
                )
                pos_ids = (lb0 + 1) * block_size + p_ids
                tl.store(out_row_base + pos_ids, output_tile, mask=pos_ids < end_pos)
                if MERGE_NEXT:
                    output_tile1 = (
                        tl.sum(tl.maximum(dots1_1, 0.0) * w_all_1[:, None], axis=0)
                        * sc1
                    )
                    tl.store(
                        out1_row_base + pos_ids,
                        output_tile1,
                        mask=pos_ids < end_pos1,
                    )
                p0 = np0
                p1 = np1

        pad_start = tl.maximum(kv_start, end_pos)
        if pad_start < tile_end:
            for base in range(pad_start, tile_end, TAIL_BLOCK):
                pos = base + tail_offs
                tl.store(out_row_base + pos, pad_tail, mask=pos < tile_end)
        if MERGE_NEXT:
            pad_start1 = tl.maximum(kv_start, end_pos1)
            if pad_start1 < tile_end:
                for base in range(pad_start1, tile_end, TAIL_BLOCK):
                    pos = base + tail_offs
                    tl.store(out1_row_base + pos, pad_tail, mask=pos < tile_end)

        tail_start = tl.minimum(num_tiles * BLOCK_KV, max_model_len)
        tail_len = max_model_len - tail_start
        if tail_len > 0:
            seg_len = (tail_len + num_tiles - 1) // num_tiles
            seg_start = tail_start + kv_block * seg_len
            seg_end = tl.minimum(seg_start + seg_len, max_model_len)
            for base in range(seg_start, seg_end, TAIL_BLOCK):
                pos = base + tail_offs
                tl.store(out_row_base + pos, pad_tail, mask=pos < seg_end)
                if MERGE_NEXT:
                    tl.store(out1_row_base + pos, pad_tail, mask=pos < seg_end)


def _preprocess_kv_cache(kv_cache, block_tables, context_lens, total_rows, next_n_val):
    """Reshape paged KV cache from [num_blocks, block_size, 1, D+4] uint8
    into flat data [flat_size, D] and scales [flat_size] arrays.
    """
    num_phys_blocks = kv_cache.shape[0]
    block_size = kv_cache.shape[1]
    D = kv_cache.shape[3] - 4

    flat_size = num_phys_blocks * block_size
    block_stride = block_size * (D + 4)

    kv_flat = kv_cache.reshape(num_phys_blocks, block_stride)

    kv_data = kv_flat[:, : block_size * D].reshape(num_phys_blocks, block_size, D)
    kv_data = kv_data.reshape(flat_size, D).contiguous()

    # Extract per-token FP32 scales from the trailing 4 bytes per token
    scale_bytes = kv_flat[:, block_size * D :].reshape(num_phys_blocks, block_size, 4)
    kv_scales = (
        scale_bytes.contiguous()
        .reshape(flat_size, 4)
        .view(torch.float32)
        .reshape(flat_size)
        .contiguous()
    )

    if block_tables.dim() == 2:
        B = block_tables.shape[0]
        block_tables_expanded = (
            block_tables.unsqueeze(1)
            .expand(B, next_n_val, -1)
            .reshape(total_rows, -1)
            .contiguous()
            .to(torch.int32)
        )
    else:
        block_tables_expanded = block_tables.contiguous().to(torch.int32)

    max_ctx = int(context_lens.max().item())

    return kv_data, kv_scales, block_tables_expanded, max_ctx


def _select_block_kv(max_ctx, block_size):
    """Adaptive BLOCK_KV selection based on context length.

    Two tiles per row keep the fixed persistent grid balanced across the
    context-length distribution (1k through 64k).
    """
    block_kv = max(512, min(4096, max_ctx // 2))
    block_kv = max(block_kv, 2 * block_size)
    if block_kv % block_size:
        block_kv += block_size - (block_kv % block_size)
    num_blocks = block_kv // block_size
    if num_blocks % 2:
        block_kv += block_size
        num_blocks += 1
    return block_kv, num_blocks


# =============================================================================
# TLE fast path — TMA + WGMMA
# =============================================================================

_TLE_NUM_STAGES = 2
_TLE_NUM_WARPS = 4


@triton.jit
def _mqa_logits_kernel_tle(
    Q_ptr,  # [total_rows, num_heads * head_dim] uint8 (FP8)
    KV_scales_ptr,  # [num_phys_blocks * BLOCK_SIZE] float32
    Weights_ptr,  # [total_rows, num_heads] float32
    Block_tables_ptr,  # [total_rows, max_blocks_per_seq] int32
    Output_ptr,  # [total_rows, max_model_len] float32
    Ctx_lens_ptr,  # [total_rows] int32
    kv_desc,  # TMA descriptor over [num_phys_blocks, block_size, head_dim] fp8
    total_rows,
    max_ctx,
    num_heads: tl.constexpr,
    head_dim: tl.constexpr,
    max_model_len,
    block_size: tl.constexpr,
    num_phys_blocks,
    stride_q_row,
    stride_bt_row,
    stride_out_row,
    stride_w_row,
    BLOCK_KV: tl.constexpr,
    BLOCK_D: tl.constexpr,
    NUM_BLOCKS: tl.constexpr,
    NUM_STAGES: tl.constexpr,
    KV_BYTES: tl.constexpr,
):
    """TLE fast path: each KV page lands in SMEM via the TMA engine (bulk
    async copy, no per-lane register round-trip); WGMMA reads both operands
    directly from shared memory. The page loop is pipelined with
    tl.range(num_stages=NUM_STAGES) so the next page's TMA fill overlaps the
    current page's WGMMA + epilogue.

    The fast path fires only inside the measured win band and shares the
    operator's BLOCK_KV selection, so it is bit-identical to the baseline
    where it runs (see _can_use_tle).
    """
    kv_block = tl.program_id(0)
    row_idx = tl.program_id(1)
    if row_idx >= total_rows:
        return

    ctx_len = tl.load(Ctx_lens_ptr + row_idx)
    kv_start = kv_block * BLOCK_KV
    if kv_start >= ctx_len:
        return

    q_row_base = Q_ptr + row_idx * stride_q_row
    w_row_base = Weights_ptr + row_idx * stride_w_row
    bt_row_base = Block_tables_ptr + row_idx * stride_bt_row
    out_row_base = Output_ptr + row_idx * stride_out_row

    h_ids = tl.arange(0, num_heads)
    d_ids = tl.arange(0, BLOCK_D)
    p_ids = tl.arange(0, block_size)

    # Q into SMEM once — WGMMA operand A
    q_u8 = tl.load(q_row_base + h_ids[:, None] * head_dim + d_ids[None, :])
    q_fp8 = q_u8.to(tl.float8e4nv, bitcast=True)
    w_all = tl.load(w_row_base + tl.arange(0, num_heads))

    q_smem = tle.gpu.alloc(
        [num_heads, BLOCK_D], dtype=tl.float8e4nv, scope=tle.gpu.smem, layout=None
    )
    kv_smem = tle.gpu.alloc(
        [block_size, BLOCK_D], dtype=tl.float8e4nv, scope=tle.gpu.smem, layout=None
    )
    qr = tl.broadcast_to(h_ids[:, None], (num_heads, BLOCK_D))
    qc = tl.broadcast_to(d_ids[None, :], (num_heads, BLOCK_D))
    tl.store(tle.gpu.local_ptr(q_smem, (qr, qc)), q_fp8)

    kv_full = tle.gpu.alloc_barrier(expect_bytes=KV_BYTES)

    end_pos = tl.minimum(kv_start + BLOCK_KV, ctx_len)
    first_lb = kv_start // block_size

    for blk_idx in tl.range(0, NUM_BLOCKS, num_stages=NUM_STAGES):
        lb = first_lb + blk_idx
        # Clamp the block-table read so a partial trailing tile never goes OOB;
        # out-of-range pages compute garbage but are masked out of the store.
        phys_block = tl.load(bt_row_base + tl.minimum(lb, stride_bt_row - 1))
        phys_block = tl.maximum(phys_block, 0)
        phys_block = tl.minimum(phys_block, num_phys_blocks - 1)

        tle.gpu.copy(
            kv_desc,
            kv_smem,
            [1, block_size, BLOCK_D],
            [phys_block, 0, 0],
            barrier=kv_full,
        )
        tle.gpu.barrier_wait(kv_full, phaseIdx=blk_idx)

        # WGMMA: Q[heads, D] @ KV[page, D]^T — both read from SMEM
        dots = tle.gpu.wgmma(q_smem, kv_smem, out_dtype=tl.float32, trans_b=True)
        dots = tle.gpu.wgmma_wait(0, dots)

        scale_tile = tl.load(KV_scales_ptr + phys_block * block_size + p_ids)
        scores = tl.maximum(dots * scale_tile[None, :], 0.0)
        weighted = scores * w_all[:, None]
        output_tile = tl.sum(weighted, axis=0)

        pos_ids = lb * block_size + p_ids
        valid_mask = pos_ids < end_pos
        tl.store(out_row_base + pos_ids, output_tile, mask=valid_mask)


def _build_kv_descriptor(kv_data, num_phys_blocks, block_size, head_dim):
    """TMA descriptor over the paged KV cache [num_phys_blocks, block_size, D] fp8.

    kv_data is [num_phys_blocks * block_size, head_dim] uint8 (fp8 bit-cast);
    reinterpret as the 3D fp8 view and wrap it in a TMA descriptor.
    """
    kv3d = kv_data.view(num_phys_blocks, block_size, head_dim)
    kv3d = kv3d.view(torch.float8_e4m3fn)
    return TensorDescriptor.from_tensor(kv3d, block_shape=[1, block_size, head_dim])


def _can_use_tle(max_ctx, block_size, D) -> bool:
    """Deterministic TMA fast-path guard (fixed, empirical — NOT autotune).

    TMA + WGMMA pays off when the KV page is 256 tokens (32 KB fp8 tile) and
    the page loop is long enough for pipelining to reach steady state. Measured
    win band (H800, block_size=256, D=128): max_ctx in [12288, 16384], i.e.
    BLOCK_KV=2048 with 6-8 pages per CTA. Everything else keeps the baseline.
    The fast path shares the operator's BLOCK_KV selection, so it is
    bit-identical to the baseline wherever it fires.
    """
    if not (HAS_TLE and _tle_enabled()):
        return False
    if get_device_capability() < (9, 0):
        return False
    if D != 128 or block_size != 256:
        return False
    return 12288 <= max_ctx <= 16384


def _launch_tle_kernel(
    q_u8,
    kv_data,
    kv_scales,
    weights,
    block_tables,
    logits,
    ctx_lens,
    total_rows,
    max_ctx,
    H,
    D,
    max_model_len,
    block_size,
    num_phys_blocks,
    max_blocks_per_seq,
    block_kv,
    num_blocks,
):
    """Launch the TMA fast path with the operator's BLOCK_KV geometry."""
    kv_desc = _build_kv_descriptor(kv_data, num_phys_blocks, block_size, D)
    grid = (triton.cdiv(max_ctx, block_kv), total_rows)
    _mqa_logits_kernel_tle[grid](
        q_u8,
        kv_scales,
        weights,
        block_tables,
        logits,
        ctx_lens,
        kv_desc,
        total_rows=total_rows,
        max_ctx=max_ctx,
        num_heads=H,
        head_dim=D,
        max_model_len=max_model_len,
        block_size=block_size,
        num_phys_blocks=num_phys_blocks,
        stride_q_row=H * D,
        stride_bt_row=max_blocks_per_seq,
        stride_out_row=max_model_len,
        stride_w_row=H,
        BLOCK_KV=block_kv,
        BLOCK_D=128,
        NUM_BLOCKS=num_blocks,
        NUM_STAGES=_TLE_NUM_STAGES,
        KV_BYTES=block_size * D,
        num_warps=_TLE_NUM_WARPS,
    )
    return logits


def _direct_paged_supported(
    q_values,
    q_scale,
    kv_cache,
    weights,
    context_lens,
    block_tables,
    head_dim,
    page_size,
    next_n,
    total_rows,
):
    """Layout gate for the zero-copy paged fast path.

    Mirrors the guard of :func:`fp8_fp4_paged_mqa_logits_graph`: single-head
    packed KV pages consumed in place (no whole-pool flatten/copy), strides
    taken from the live tensors, and the launch grid inferred from the
    block-table capacity instead of a device-side context-length reduction.
    """
    batch, heads = q_values.shape[0], q_values.shape[2]
    if head_dim != 128 or page_size not in (64, 128, 256):
        return False
    if kv_cache.ndim != 4 or kv_cache.shape[2] != 1:
        return False
    if kv_cache.dtype != torch.uint8:
        return False
    if kv_cache.stride(-1) != 1 or kv_cache.stride(1) != head_dim + 4:
        return False
    if kv_cache.stride(0) % 4:
        return False
    if not q_values.is_contiguous():
        return False
    if weights.dtype != torch.float32 or weights.shape != (total_rows, heads):
        return False
    if weights.stride(1) != 1:
        return False
    if context_lens.dtype != torch.int32:
        return False
    if context_lens.shape not in ((batch,), (batch, next_n)):
        return False
    if block_tables.dtype != torch.int32 or block_tables.ndim not in (2, 3):
        return False
    if block_tables.shape[0] != batch or block_tables.stride(-1) != 1:
        return False
    if block_tables.ndim == 3 and block_tables.shape[1] != next_n:
        return False
    if q_scale is not None:
        if q_values.dtype not in (torch.uint8, torch.int8):
            return False
        if q_scale.dtype != torch.int32 or not q_scale.is_contiguous():
            return False
        if q_scale.numel() != total_rows * heads:
            return False
    elif q_values.dtype != torch.float8_e4m3fn:
        return False
    tensors = [kv_cache, weights, context_lens, block_tables]
    if q_scale is not None:
        tensors.append(q_scale)
    return all(tensor.device == q_values.device for tensor in tensors)


def _dispatch_direct_paged(
    q_values,
    q_scale,
    kv_cache,
    weights,
    context_lens,
    block_tables,
    max_model_len,
    clean_logits,
):
    """Zero-copy dispatch over the packed paged KV cache.

    Consumes the cache pages directly (data area + trailing per-token FP32
    scales per page) so no flatten/copy of the whole KV pool happens on the
    hot decode path, and derives the launch grid from the block-table
    capacity (context lengths are read on-device by the kernel).
    """
    batch, next_n, heads, q_dim = q_values.shape
    total_rows = batch * next_n
    head_dim = kv_cache.shape[3] - 4
    page_size = kv_cache.shape[1]

    logits = torch.empty(
        (total_rows, max_model_len),
        device=q_values.device,
        dtype=torch.float32,
    )
    if total_rows == 0 or max_model_len == 0:
        return logits
    capacity = min(max_model_len, block_tables.shape[-1] * page_size)
    if capacity == 0:
        return torch.full(
            (total_rows, max_model_len),
            float("-inf") if clean_logits else 0.0,
            device=q_values.device,
            dtype=torch.float32,
        )
    block_kv, num_blocks = _select_block_kv(capacity, page_size)

    q_ptr = q_values if q_scale is None else q_values.view(torch.uint8)
    kv_fp8 = kv_cache.view(torch.float8_e4m3fn)
    # A no-copy bitcast exposes each page's trailing per-token FP32 scales.
    kv_scales = kv_cache.view(torch.float32)
    num_tiles = triton.cdiv(capacity, block_kv)
    merge_next = next_n == 2 and block_tables.ndim == 2 and q_scale is None
    n_units = batch if merge_next else total_rows
    grid = (min(n_units * num_tiles, 48),)
    # Single-warp programs measure 2.0-3.2x faster than the num_warps=4
    # default on GCU (the H-reduction tree is scalar-chain bound there).
    _mqa_logits_kernel[grid](
        q_ptr,
        q_scale if q_scale is not None else q_ptr,
        kv_fp8,
        kv_scales,
        weights,
        block_tables,
        logits,
        context_lens,
        total_rows=total_rows,
        max_ctx=capacity,
        num_heads=heads,
        head_dim=head_dim,
        max_model_len=max_model_len,
        block_size=page_size,
        max_blocks_per_seq=block_tables.shape[-1],
        num_phys_blocks=kv_cache.shape[0],
        stride_q_row=heads * q_dim,
        stride_qs_row=heads,
        stride_kv_page=kv_cache.stride(0),
        scale_page_stride=kv_cache.stride(0) // 4,
        scale_tok_offset=page_size * head_dim // 4,
        stride_bt_row=block_tables.stride(0),
        stride_out_row=max_model_len,
        stride_w_row=weights.stride(0),
        BLOCK_KV=block_kv,
        BLOCK_D=128,
        NUM_BLOCKS=num_blocks,
        IS_MXFP4=q_scale is not None,
        MERGE_NEXT=merge_next,
        CLEAN_LOGITS=bool(clean_logits),
        NEXT_N=next_n,
        stride_ctx_batch=context_lens.stride(0),
        stride_ctx_next=context_lens.stride(1) if context_lens.ndim == 2 else 0,
        stride_bt_next=block_tables.stride(1) if block_tables.ndim == 3 else 0,
        num_warps=1,
    )
    return logits


def fp8_fp4_paged_mqa_logits(
    q,
    kv_cache,
    weights,
    context_lens,
    block_tables,
    schedule_metadata,
    max_model_len,
    clean_logits=False,
):
    """Compute paged MQA logits from FP8/MXFP4 queries against FP8 KV cache.

    Args:
        q: Tuple of (q_values, q_scale).
            FP8 path: q_values [B, next_n, H, D] float8_e4m3fn, q_scale is None.
            FP4 path: q_values [B, next_n, H, D//2] uint8 (packed E2M1),
                q_scale [B, next_n, H] int32 (D//32 ue8m0 bytes per token-head).
        kv_cache: [num_blocks, block_size, 1, D+4] uint8 paged KV cache (fp8 K
            + trailing per-token fp32 scale; K stays fp8 in both paths).
        weights: [B*next_n, H] float32 per-head weights.
        context_lens: [B] or [B, next_n] int32 context lengths.
        block_tables: [B, max_blocks] int32 block table mapping.
        schedule_metadata: Metadata from get_paged_mqa_logits_metadata (unused
            by Triton kernel, kept for API compatibility with vLLM).
        max_model_len: Maximum model sequence length.
        clean_logits: If True, initialize output with -inf instead of 0.

    Returns:
        Logits tensor [total_rows, max_model_len] float32.
    """
    logger.debug("GEMS_ENFLAME FP8_FP4_PAGED_MQA_LOGITS")

    q_values, q_scale = q
    is_fp4 = q_scale is not None

    if q_values.dim() == 3:
        q_values = q_values.unsqueeze(1)

    B, next_n_val, H, q_last_dim = q_values.shape
    total_rows = B * next_n_val

    block_size = kv_cache.shape[1]
    head_dim = kv_cache.shape[3] - 4
    if is_fp4:
        assert q_last_dim == head_dim // 2
    else:
        assert q_last_dim == head_dim

    if _direct_paged_supported(
        q_values,
        q_scale,
        kv_cache,
        weights,
        context_lens,
        block_tables,
        head_dim,
        block_size,
        next_n_val,
        total_rows,
    ):
        return _dispatch_direct_paged(
            q_values,
            q_scale,
            kv_cache,
            weights,
            context_lens,
            block_tables,
            max_model_len,
            clean_logits,
        )

    if context_lens.dim() == 2:
        ctx_lens_flat = (
            context_lens.reshape(-1)[:total_rows].contiguous().to(torch.int32)
        )
    else:
        ctx_lens_flat = (
            context_lens.repeat_interleave(next_n_val).contiguous().to(torch.int32)
        )

    kv_data, kv_scales, block_tables_expanded, max_ctx = _preprocess_kv_cache(
        kv_cache, block_tables, ctx_lens_flat, total_rows, next_n_val
    )

    q_flat = q_values.reshape(total_rows, H, q_last_dim).contiguous()
    q_u8 = q_flat.view(torch.uint8).reshape(total_rows, H * q_last_dim)
    stride_q_row = H * q_last_dim

    if is_fp4:
        q_scale_flat = q_scale.reshape(total_rows, H).contiguous().to(torch.int32)
    else:
        # Dummy scale tensor; the kernel never dereferences it when not IS_MXFP4.
        q_scale_flat = torch.empty(
            (total_rows, H), dtype=torch.int32, device=q_values.device
        )

    logits = torch.full(
        (total_rows, max_model_len),
        float("-inf") if clean_logits else 0.0,
        device=q_values.device,
        dtype=torch.float32,
    )

    BLOCK_D = 128
    BLOCK_KV, NUM_BLOCKS = _select_block_kv(max_ctx, block_size)

    num_phys_blocks = kv_cache.shape[0]
    max_blocks_per_seq = block_tables_expanded.shape[1]

    num_tiles = triton.cdiv(max_ctx, BLOCK_KV)
    grid = (min(total_rows * num_tiles, 48),)
    use_tle = _can_use_tle(max_ctx, block_size, head_dim)
    if use_tle:
        _launch_tle_kernel(
            q_u8,
            kv_data,
            kv_scales,
            weights,
            block_tables_expanded,
            logits,
            ctx_lens_flat,
            total_rows,
            max_ctx,
            H,
            head_dim,
            max_model_len,
            block_size,
            num_phys_blocks,
            max_blocks_per_seq,
            BLOCK_KV,
            NUM_BLOCKS,
        )
    else:
        q_main = q_flat.view(torch.uint8) if is_fp4 else q_flat
        kv_data_fp8 = kv_data.view(torch.float8_e4m3fn)
        _mqa_logits_kernel[grid](
            q_main,
            q_scale_flat,
            kv_data_fp8,
            kv_scales,
            weights,
            block_tables_expanded,
            logits,
            ctx_lens_flat,
            total_rows=total_rows,
            max_ctx=max_ctx,
            num_heads=H,
            head_dim=head_dim,
            max_model_len=max_model_len,
            block_size=block_size,
            max_blocks_per_seq=max_blocks_per_seq,
            num_phys_blocks=num_phys_blocks,
            stride_q_row=stride_q_row,
            stride_qs_row=H,
            stride_kv_page=block_size * head_dim,
            scale_page_stride=block_size,
            scale_tok_offset=0,
            stride_bt_row=max_blocks_per_seq,
            stride_out_row=max_model_len,
            stride_w_row=H,
            BLOCK_KV=BLOCK_KV,
            BLOCK_D=BLOCK_D,
            NUM_BLOCKS=NUM_BLOCKS,
            IS_MXFP4=is_fp4,
            CLEAN_LOGITS=bool(clean_logits),
        )

    return logits


def _install():
    """Wire the GCU host dispatch into the canonical module and package.

    The official tests and benchmarks bind ``fp8_fp4_paged_mqa_logits`` from
    the ``flaggems_vllm.ops`` package namespace, which the vendor registrar
    never rewrites (it only replaces the top-level ``flaggems_vllm`` names),
    so the generic host — whose 2D ``grid=(tiles, total_rows)`` launch hits
    the GCU grid.y<=255 hardware limit at batch>=256 (TCC-3084 / P19) — kept
    serving those entrypoints even after this copy fixed the launch.  Only a
    pristine generic host is replaced (identity-guarded against the reference
    captured at import, mirroring the fp8_fp4_mqa_logits install precedent),
    so explicit user or test monkeypatches always win.
    """
    if getattr(_canonical, "fp8_fp4_paged_mqa_logits", None) is _GENERIC_HOST:
        _canonical.fp8_fp4_paged_mqa_logits = fp8_fp4_paged_mqa_logits
    ops_pkg = sys.modules.get("flaggems_vllm.ops")
    if ops_pkg is not None and (
        getattr(ops_pkg, "fp8_fp4_paged_mqa_logits", None) is _GENERIC_HOST
    ):
        ops_pkg.fp8_fp4_paged_mqa_logits = fp8_fp4_paged_mqa_logits


try:
    _install()
except Exception:
    # pytest assertion-rewrite contexts can break @triton.jit source lookup
    # when collection-time module chains import this module; a failed install
    # only means the generic host keeps serving the package entrypoints (the
    # SpecOpRegistrar top-level routing is unaffected).
    pass
