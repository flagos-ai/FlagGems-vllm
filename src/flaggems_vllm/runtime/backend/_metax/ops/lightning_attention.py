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

"""MiniMax Lightning Attention on MetaX C550.

Prefill splits the head dimension to limit shared memory per projection.
The summary, carry scan and projection share one chunk schedule. Select the
tiles offline since tuning these stages independently changes the workspace
and repeated decode trials would update the same cache multiple times.
"""

import logging

import torch
import triton
import triton.language as tl

from flaggems_vllm.ops.lightning_attention import (
    _chunk_summary,
    _final_snapshot,
    _launch_decode,
    _prepare_prefix,
    _scan_chunks,
    _validate_decode,
    _validate_prefix,
)

logger = logging.getLogger(__name__)


@triton.jit
def _chunk_output(
    Q,
    K,
    V,
    Slope,
    Prefix,
    Output,
    History,
    H: tl.constexpr,
    T: tl.constexpr,
    D: tl.constexpr,
    E: tl.constexpr,
    SQ: tl.constexpr,
    SK: tl.constexpr,
    SV: tl.constexpr,
    SI: tl.constexpr,
    SS: tl.constexpr,
    SINGLE: tl.constexpr,
    HAS_INITIAL: tl.constexpr,
    C: tl.constexpr,
    BV: tl.constexpr,
    BD: tl.constexpr = 64,
):
    part, head, batch = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    num_v_tiles: tl.constexpr = tl.cdiv(E, BV)
    chunk, tile = part // num_v_tiles, part % num_v_tiles
    row = tl.arange(0, C)
    t = chunk * C + row
    e = tile * BV + tl.arange(0, BV)
    bh = batch * H + head
    v = tl.load(
        V + batch * SV[0] + head * SV[1] + t[:, None] * SV[2] + e[None, :] * SV[3],
        (t[:, None] < T) & (e[None, :] < E),
        0.0,
    ).to(tl.float32)
    slope = tl.load(Slope + head * SS).to(tl.float32)
    scores = tl.zeros((C, C), tl.float32)
    cross = tl.zeros((C, BV), tl.float32)
    # A full 128-wide Q/K tile and state would consume the entire 64 KiB
    # shared-memory budget. Accumulate both projections in 64-wide slices.
    for j in tl.static_range(D // BD):
        d = j * BD + tl.arange(0, BD)
        q = tl.load(
            Q + batch * SQ[0] + head * SQ[1] + t[:, None] * SQ[2] + d[None, :] * SQ[3],
            t[:, None] < T,
            0.0,
        ).to(tl.float32)
        k = tl.load(
            K + batch * SK[0] + head * SK[1] + t[:, None] * SK[2] + d[None, :] * SK[3],
            t[:, None] < T,
            0.0,
        ).to(tl.float32)
        scores = tl.dot(q, tl.trans(k), scores)
        elem = d[:, None] * E + e[None, :]
        if SINGLE:
            if HAS_INITIAL:
                state = tl.load(
                    Prefix
                    + batch * SI[0]
                    + head * SI[1]
                    + d[:, None] * SI[2]
                    + e[None, :] * SI[3],
                    e[None, :] < E,
                    0.0,
                ).to(tl.float32)
            else:
                state = tl.zeros((BD, BV), tl.float32)
            hist = History + bh * 2 * D * E + elem
            tl.store(hist, state, e[None, :] < E)
            tail = tl.exp(-slope * tl.maximum(T - 1 - row, 0))
            final = tl.dot(tl.trans(k), v * tail[:, None]) + tl.exp(-slope * T) * state
            final = _final_snapshot(final, Prefix, HAS_INITIAL)
            tl.store(hist + D * E, final, e[None, :] < E)
        else:
            state = tl.load(
                Prefix + (bh * tl.cdiv(T, C) + chunk) * D * E + elem,
                e[None, :] < E,
                0.0,
            )
        if not SINGLE or HAS_INITIAL:
            cross = tl.dot(q, state, cross)
    age = row[:, None] - row[None, :]
    causal = tl.where(age >= 0, tl.exp(-slope * tl.maximum(age, 0)) * scores, 0.0)
    y = tl.dot(causal, v) + tl.exp(-slope * (row + 1))[:, None] * cross
    tl.store(
        Output + (bh * T + t[:, None]) * E + e[None, :],
        y,
        (t[:, None] < T) & (e[None, :] < E),
    )


def lightning_attention(q, k, v, ed, block_size=256, kv_history=None):
    """Return [B, H, T, E] output and the vLLM 256-token FP32 history."""
    logger.debug("GEMS_METAX LIGHTNING_ATTENTION")
    _validate_prefix(q, k, v, ed, kv_history, "cuda")
    b, h, t, d = q.shape
    e = v.shape[-1]
    has_initial = kv_history is not None
    with torch.cuda.device(q.device):
        y, hist, si, ss = _prepare_prefix(q, k, v, ed, kv_history)
        if not b or not h or t <= 1:
            return y, hist

        chunk_size = min(64, max(16, triton.next_power_of_2(t)))
        chunks = triton.cdiv(t, chunk_size)
        if chunks == 1:
            # A narrow value tile leaves room for the fused history update.
            bv = 16
        else:
            # Reuse each QK tile across more columns once there are enough CTAs.
            sms = torch.cuda.get_device_properties(q.device).multi_processor_count
            bv = 64 if b * h * chunks * triton.cdiv(e, 64) >= sms else 32

        grid = (chunks * triton.cdiv(e, bv), h, b)
        prefix = kv_history
        if chunks > 1:
            prefix = torch.empty(
                (b, h, chunks, d, e), dtype=torch.float32, device=q.device
            )
            _chunk_summary[grid](
                k,
                v,
                ed,
                prefix,
                h,
                t,
                d,
                e,
                k.stride(),
                v.stride(),
                ss,
                chunk_size,
                bv,
                num_warps=4,
                num_stages=1,
            )
            scan_grid = (triton.cdiv(d, 8) * triton.cdiv(e, 64), h, b)
            _scan_chunks[scan_grid](
                prefix,
                kv_history,
                ed,
                hist,
                h,
                t,
                d,
                e,
                si,
                ss,
                has_initial,
                chunk_size,
                8,
                64,
                num_warps=2,
                num_stages=1,
            )

        _chunk_output[grid](
            q,
            k,
            v,
            ed,
            prefix,
            y,
            hist,
            h,
            t,
            d,
            e,
            q.stride(),
            k.stride(),
            v.stride(),
            si,
            ss,
            chunks == 1,
            has_initial,
            chunk_size,
            bv,
            num_warps=4,
            num_stages=1,
        )
    return y, hist


def lightning_attention_decode(q, k, v, kv_caches, slope_rate, slot_idx, BLOCK_SIZE=32):
    """Update active slots in place and return contiguous [B, H * D] output."""
    logger.debug("GEMS_METAX LIGHTNING_ATTENTION_DECODE")
    _validate_decode(q, k, v, kv_caches, slope_rate, slot_idx, BLOCK_SIZE, "cuda")
    b, h, _, d = q.shape
    if BLOCK_SIZE & (BLOCK_SIZE - 1):
        raise ValueError("BLOCK_SIZE must be a power of two")
    if d not in (64, 128):
        raise NotImplementedError(
            f"MetaX Lightning Attention supports head dim 64 or 128, got {d}"
        )

    # A single wave handles short batches. With four or more waves of
    # 64-column CTAs, pair adjacent 32-column tiles for full cache lines.
    sms = torch.cuda.get_device_properties(q.device).multi_processor_count
    if d == 128 and BLOCK_SIZE >= 32 and b * h * (d // 64) >= 4 * sms:
        tile, num_warps = 64, 4
    else:
        tile = min(BLOCK_SIZE, 16 if b * h * (d // 32) < sms else 32)
        num_warps = 1
    with torch.cuda.device(q.device):
        return _launch_decode(q, k, v, kv_caches, slope_rate, slot_idx, tile, num_warps)
