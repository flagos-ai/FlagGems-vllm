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

"""Ascend n-gram embedding-id computation.

The Ascend backend does not legalize unsigned 64-bit remainder
(``hivm.hir.vmodui``), and integer division/remainder is slow there. This
kernel keeps arithmetic in int32: modular products use a float32 quotient
estimate plus int32 wrap-around correction, and only the (rare) sign-extended
negative-weight path computes ``2**64 mod m`` with int32 modular doubling.

One program processes a tile of output tokens and all configurations, sharing
the request lookup and token-table reads across configurations. The small
weight table is loaded contiguously and indexed with a bitcast float32 gather,
avoiding strided/gather global loads inside the neighbor loop. For ragged and
long single-request shapes, a request-centric [config, token] kernel issues
contiguous token-table window loads (through TensorView strided DMA when
available, or a single contiguous vector load plus float32 register gathers
otherwise) and uses a single deferred reduction for the non-negative fast
path.
"""

import logging

import torch
import triton
import triton.language as tl

from flaggems_vllm import runtime
from flaggems_vllm.ops.ngram_compute_n_gram_ids import _validate_ngram_compute_inputs
from flaggems_vllm.runtime.backend._ascend.tensorview import (
    HAS_TENSORVIEW,
    next_pow2,
    tensorview_call,
    tle,
)

if HAS_TENSORVIEW:
    from triton.experimental.tle import tile_load
else:
    tile_load = None

logger = logging.getLogger(__name__)


@triton.jit
def _mod_add_int32(a, b, mod):
    # (a + b) % mod without signed overflow, assuming 0 <= a, b < mod.
    diff = a - (mod - b)
    return tl.where(diff >= 0, diff, diff + mod)


@triton.jit
def _mod_mul_int32(a, b, mod, inv_mod):
    # a, b < mod; product may exceed int32, so estimate the quotient in
    # float32 and recover the exact remainder from the low 32 bits of
    # a*b - q*mod. Corrections cover the small estimate error.
    q = (a.to(tl.float32) * b.to(tl.float32) * inv_mod).to(tl.int32)
    r = a * b - q * mod
    r = tl.where(r < 0, r + mod, r)
    r = tl.where(r >= mod, r - mod, r)
    r = tl.where(r < 0, r + mod, r)
    r = tl.where(r >= mod, r - mod, r)
    return r


@triton.jit
def _mod_mul_fast_int32(a, b, b_scaled, mod, TWO: tl.constexpr):
    # Non-negative fast path: a, b < mod. b_scaled = float32(b) / float32(mod)
    # is hoisted out of the token loop. Quotient estimation error stays below
    # one modulus step for mod <= 2**22, so one correction pair is exact;
    # larger moduli use the second pair.
    q = (a.to(tl.float32) * b_scaled).to(tl.int32)
    r = a * b - q * mod
    r = tl.where(r < 0, r + mod, r)
    r = tl.where(r >= mod, r - mod, r)
    if TWO:
        r = tl.where(r < 0, r + mod, r)
        r = tl.where(r >= mod, r - mod, r)
    return r


@triton.jit
def _pow2_64_mod_int32(mod):
    r = tl.where(mod > 1, 1, 0)
    for _ in tl.range(0, 64):
        r = _mod_add_int32(r, r, mod)
    return r


@triton.jit(
    do_not_specialize=[
        "max_context_len",
        "table_numel",
        "num_configs",
        "batch_size",
        "kernel_min_mod",
        "kernel_max_mod",
    ]
)
def _ngram_compute_n_gram_ids_ascend_kernel(
    ne_weights_ptr,
    ne_mods_ptr,
    exclusive_ne_embedder_size_sums_ptr,
    exclusive_req_len_sums_ptr,
    ne_token_table_ptr,
    row_indices_ptr,
    column_starts_ptr,
    n_gram_ids_ptr,
    token_num,
    max_context_len,
    table_numel,
    num_configs,
    batch_size,
    kernel_min_mod,
    kernel_max_mod,
    NE_N: tl.constexpr,
    NE_K: tl.constexpr,
    INDEX64: tl.constexpr,
    REQUEST_CENTRIC: tl.constexpr,
    SINGLE_BATCH: tl.constexpr,
    USE_BINARY_SEARCH: tl.constexpr,
    BATCH_BITS: tl.constexpr,
    BATCH_BLOCK: tl.constexpr,
    TOKEN_TILE: tl.constexpr,
    CONFIG_BLOCK: tl.constexpr,
    WEIGHT_BLOCK: tl.constexpr,
    TWO_CORRECTIONS: tl.constexpr,
):
    if REQUEST_CENTRIC:
        req_id = tl.program_id(1)
        tile_id = tl.program_id(0)
        q_start_raw = tl.load(exclusive_req_len_sums_ptr + req_id)
        q_end_raw = tl.load(exclusive_req_len_sums_ptr + req_id + 1)
        if INDEX64:
            q_start_scalar = q_start_raw.to(tl.int64)
            q_end_scalar = q_end_raw.to(tl.int64)
            token_base = q_start_scalar + tile_id.to(tl.int64) * TOKEN_TILE
        else:
            q_start_scalar = q_start_raw
            q_end_scalar = q_end_raw
            token_base = q_start_scalar + tile_id * TOKEN_TILE
        if token_base >= q_end_scalar:
            return
        tokens = token_base + tl.arange(0, TOKEN_TILE)
        token_mask = tokens < token_num
        valid_tok = token_mask & (tokens < q_end_scalar)
        row_indices = tl.load(row_indices_ptr + req_id)
        column_starts = tl.load(column_starts_ptr + req_id)
        if INDEX64:
            column_starts = column_starts.to(tl.int64)
        else:
            row_indices = row_indices.to(tl.int32)
        q_start = q_start_scalar
        req_table_start = row_indices * max_context_len
        table_idx = req_table_start + column_starts + (tokens - q_start)
    else:
        if INDEX64:
            tokens = tl.program_id(0).to(tl.int64) * TOKEN_TILE + tl.arange(
                0, TOKEN_TILE
            ).to(tl.int64)
        else:
            tokens = tl.program_id(0) * TOKEN_TILE + tl.arange(0, TOKEN_TILE)
        token_mask = tokens < token_num
        q_first = tl.load(exclusive_req_len_sums_ptr)
        q_last = tl.load(exclusive_req_len_sums_ptr + batch_size)
        if INDEX64:
            q_first = q_first.to(tl.int64)
            q_last = q_last.to(tl.int64)
        valid_tok = token_mask & (tokens >= q_first) & (tokens < q_last)

        if SINGLE_BATCH:
            row_indices = tl.load(row_indices_ptr)
            column_starts = tl.load(column_starts_ptr)
            if INDEX64:
                column_starts = column_starts.to(tl.int64)
            else:
                row_indices = row_indices.to(tl.int32)
            q_start = q_first
        elif USE_BINARY_SEARCH:
            req = tl.zeros([TOKEN_TILE], dtype=tl.int32)
            max_req = batch_size - 1
            for step in tl.static_range(BATCH_BITS):
                shift = BATCH_BITS - 1 - step
                cand = req + (1 << shift)
                in_range = valid_tok & (cand <= max_req)
                q = tl.load(
                    exclusive_req_len_sums_ptr + cand,
                    mask=in_range,
                    other=2147483647,
                )
                take = in_range & (q <= tokens)
                req = tl.where(take, cand, req)
            req = tl.where(valid_tok, req, 0)
            q_start = tl.load(exclusive_req_len_sums_ptr + req, mask=valid_tok, other=0)
            row_indices = tl.load(row_indices_ptr + req, mask=valid_tok, other=0)
            column_starts = tl.load(column_starts_ptr + req, mask=valid_tok, other=0)
            if INDEX64:
                q_start = q_start.to(tl.int64)
                column_starts = column_starts.to(tl.int64)
            else:
                row_indices = row_indices.to(tl.int32)
        else:
            # Broadcasted prefix-sum compare avoids BATCH_BITS dependent qsl loads.
            bidx = tl.arange(0, BATCH_BLOCK)
            q_vals = tl.load(
                exclusive_req_len_sums_ptr + bidx,
                mask=bidx < batch_size,
                other=2147483647,
            )
            req = tl.sum((q_vals[None, :] <= tokens[:, None]).to(tl.int32), axis=1) - 1
            req = tl.where(valid_tok, req, 0)
            q_start = tl.load(exclusive_req_len_sums_ptr + req, mask=valid_tok, other=0)
            row_indices = tl.load(row_indices_ptr + req, mask=valid_tok, other=0)
            column_starts = tl.load(column_starts_ptr + req, mask=valid_tok, other=0)
            if INDEX64:
                q_start = q_start.to(tl.int64)
                column_starts = column_starts.to(tl.int64)
            else:
                row_indices = row_indices.to(tl.int32)
        req_table_start = row_indices * max_context_len
        table_idx = req_table_start + column_starts + (tokens - q_start)

    cfg = tl.arange(0, CONFIG_BLOCK)
    cfg_valid = cfg < num_configs
    num_terms = cfg // NE_K + 2

    mods = tl.load(ne_mods_ptr + cfg, mask=cfg_valid, other=1)
    safe_mods = tl.where(mods > 0, mods, 1)
    inv_mods = 1.0 / safe_mods.to(tl.float32)
    exclusive_offsets = tl.load(
        exclusive_ne_embedder_size_sums_ptr + cfg,
        mask=cfg_valid,
        other=0,
    )
    # Load all weights contiguously; tl.gather supports f32 but not int32, so
    # bitcast for the gather and cast back after indexing.
    w_idx = tl.arange(0, WEIGHT_BLOCK)
    weights_bits = tl.load(
        ne_weights_ptr + w_idx,
        mask=w_idx < num_configs * NE_N,
        other=0,
    )
    weights_flat = weights_bits.to(tl.float32, bitcast=True)
    weights_f32 = weights_bits.to(tl.float32)
    weight_bad = (
        (weights_f32 < 0.0) | (weights_f32 >= kernel_min_mod.to(tl.float32))
    ).to(tl.int32)
    weights_safe = tl.max(weight_bad, axis=0) == 0
    fast_weights = (
        weights_safe
        & (kernel_max_mod < (1 << 23))
        & (kernel_min_mod >= 4096)
        & (kernel_max_mod <= (2147483647 // NE_N))
    )
    r64 = tl.zeros([CONFIG_BLOCK], dtype=tl.int32)
    if fast_weights:
        has_negative = tl.zeros([], dtype=tl.int32)
    else:
        has_negative = (tl.min(weights_bits, axis=0) < 0).to(tl.int32)
        if has_negative != 0:
            r64 = _pow2_64_mod_int32(safe_mods)

    n_gram = tl.zeros((TOKEN_TILE, CONFIG_BLOCK), dtype=tl.int32)
    alive = valid_tok
    for j in tl.static_range(NE_N):
        pos = table_idx - j
        in_req = valid_tok & (pos >= req_table_start) & (pos >= 0) & (pos < table_numel)
        safe_pos = tl.where(in_req, pos, req_table_start)
        tok = tl.load(ne_token_table_ptr + safe_pos, mask=in_req, other=-1)
        alive = alive & (tok >= 0)
        tok_safe = tl.where(alive, tok, tl.zeros([], dtype=tl.int32))

        if WEIGHT_BLOCK >= 16:
            weight = tl.gather(weights_flat, cfg * NE_N + j, axis=0).to(
                tl.int32, bitcast=True
            )
        else:
            weight = tl.load(ne_weights_ptr + cfg * NE_N + j, mask=cfg_valid, other=0)
        if fast_weights:
            q_tok = (tok_safe.to(tl.float32)[:, None] * inv_mods[None, :]).to(tl.int32)
            tok_mod = tok_safe[:, None] - q_tok * safe_mods[None, :]
            tok_mod = tl.where(tok_mod < 0, tok_mod + safe_mods[None, :], tok_mod)
            tok_mod = tl.where(
                tok_mod >= safe_mods[None, :],
                tok_mod - safe_mods[None, :],
                tok_mod,
            )
            weight_scaled = (weight.to(tl.float32) * inv_mods)[None, :]
            term = _mod_mul_fast_int32(
                tok_mod,
                weight[None, :],
                weight_scaled,
                safe_mods[None, :],
                TWO_CORRECTIONS,
            )
        else:
            weight_neg = weight < 0
            weight_min = weight == -2147483648
            weight_abs = tl.where(weight_neg, -weight, weight)
            weight_abs = tl.where(weight_min, 0, weight_abs)
            reduce_weight = (
                tl.max(((weight_abs >= safe_mods) | weight_min).to(tl.int32), axis=0)
                != 0
            )
            if reduce_weight:
                weight_mod = weight_abs % safe_mods
                min_abs_mod = (
                    tl.full([CONFIG_BLOCK], 2147483648, tl.int64)
                    % safe_mods.to(tl.int64)
                ).to(tl.int32)
                weight_mod = tl.where(weight_min, min_abs_mod, weight_mod)
            else:
                weight_mod = weight_abs

            max_tok = tl.max(tok_safe, axis=0)
            fast_math = (
                (max_tok <= 1048576)
                & (max_tok < kernel_min_mod)
                & (kernel_max_mod <= 1073741823)
            )
            if fast_math:
                pos_term = _mod_mul_int32(
                    tok_safe[:, None],
                    weight_mod[None, :],
                    safe_mods[None, :],
                    inv_mods[None, :],
                )
            else:
                tok_mod = tok_safe[:, None] % safe_mods[None, :]
                product = tok_mod.to(tl.int64) * weight_mod.to(tl.int64)[None, :]
                pos_term = (product % safe_mods.to(tl.int64)[None, :]).to(tl.int32)
            term = pos_term
            if has_negative != 0:
                neg_term = r64[None, :] - pos_term
                neg_term = tl.where(
                    neg_term < 0, neg_term + safe_mods[None, :], neg_term
                )
                neg_term = tl.where(tok_safe[:, None] != 0, neg_term, 0)
                term = tl.where(weight_neg[None, :], neg_term, pos_term)
        keep = alive[:, None] & (j < num_terms[None, :]) & cfg_valid[None, :]
        term = tl.where(keep, term, 0)
        if fast_weights:
            n_gram = n_gram + term
        else:
            n_gram = _mod_add_int32(n_gram, term, safe_mods[None, :])

    if fast_weights:
        q_sum = (n_gram.to(tl.float32) * inv_mods[None, :]).to(tl.int32)
        n_gram = n_gram - q_sum * safe_mods[None, :]
        n_gram = tl.where(n_gram < 0, n_gram + safe_mods[None, :], n_gram)
        n_gram = tl.where(
            n_gram >= safe_mods[None, :], n_gram - safe_mods[None, :], n_gram
        )
    output = n_gram + exclusive_offsets[None, :]
    out_ptrs = n_gram_ids_ptr + tokens[:, None] * num_configs + cfg[None, :]
    store_mask = valid_tok[:, None] & cfg_valid[None, :]
    tl.store(out_ptrs, output, mask=store_mask)


@triton.jit(
    do_not_specialize=[
        "max_context_len",
        "table_numel",
        "num_configs",
        "kernel_min_mod",
        "kernel_max_mod",
    ]
)
def _ngram_compute_n_gram_ids_ascend_ct_kernel(
    ne_weights_ptr,
    ne_mods_ptr,
    exclusive_ne_embedder_size_sums_ptr,
    exclusive_req_len_sums_ptr,
    ne_token_table_ptr,
    row_indices_ptr,
    column_starts_ptr,
    n_gram_ids_ptr,
    token_num,
    max_context_len,
    table_numel,
    num_configs,
    kernel_min_mod,
    kernel_max_mod,
    NE_N: tl.constexpr,
    NE_K: tl.constexpr,
    INDEX64: tl.constexpr,
    TOKEN_TILE: tl.constexpr,
    CONFIG_BLOCK: tl.constexpr,
    WEIGHT_BLOCK: tl.constexpr,
    USE_TV: tl.constexpr,
    USE_TV_MAX: tl.constexpr,
    USE_WIN: tl.constexpr,
    WIN: tl.constexpr,
    TWO_CORRECTIONS: tl.constexpr,
):
    req_id = tl.program_id(1)
    tile_id = tl.program_id(0)
    q_start_raw = tl.load(exclusive_req_len_sums_ptr + req_id)
    q_end_raw = tl.load(exclusive_req_len_sums_ptr + req_id + 1)
    if INDEX64:
        q_start_scalar = q_start_raw.to(tl.int64)
        q_end_scalar = q_end_raw.to(tl.int64)
        token_base = q_start_scalar + tile_id.to(tl.int64) * TOKEN_TILE
    else:
        q_start_scalar = q_start_raw
        q_end_scalar = q_end_raw
        token_base = q_start_scalar + tile_id * TOKEN_TILE
    if token_base >= q_end_scalar:
        return
    tokens = token_base + tl.arange(0, TOKEN_TILE)
    token_mask = tokens < token_num
    valid_tok = token_mask & (tokens < q_end_scalar)
    row_indices = tl.load(row_indices_ptr + req_id)
    column_starts = tl.load(column_starts_ptr + req_id)
    if INDEX64:
        column_starts = column_starts.to(tl.int64)
    else:
        row_indices = row_indices.to(tl.int32)
    q_start = q_start_scalar
    req_table_start = row_indices * max_context_len
    table_idx = req_table_start + column_starts + (tokens - q_start)

    cfg = tl.arange(0, CONFIG_BLOCK)
    cfg_valid = cfg < num_configs
    num_terms = cfg // NE_K + 2
    mods = tl.load(ne_mods_ptr + cfg, mask=cfg_valid, other=1)
    safe_mods = tl.where(mods > 0, mods, 1)
    inv_mods = 1.0 / safe_mods.to(tl.float32)
    exclusive_offsets = tl.load(
        exclusive_ne_embedder_size_sums_ptr + cfg,
        mask=cfg_valid,
        other=0,
    )

    w_idx = tl.arange(0, WEIGHT_BLOCK)
    weights_bits = tl.load(
        ne_weights_ptr + w_idx,
        mask=w_idx < num_configs * NE_N,
        other=0,
    )
    weights_flat = weights_bits.to(tl.float32, bitcast=True)
    weights_f32 = weights_bits.to(tl.float32)
    weight_bad = (
        (weights_f32 < 0.0) | (weights_f32 >= kernel_min_mod.to(tl.float32))
    ).to(tl.int32)
    weights_safe = tl.max(weight_bad, axis=0) == 0
    fast_weights = (
        weights_safe
        & (kernel_max_mod < (1 << 23))
        & (kernel_min_mod >= 4096)
        & (kernel_max_mod <= (2147483647 // NE_N))
    )
    r64 = tl.zeros([CONFIG_BLOCK], dtype=tl.int32)
    if fast_weights:
        has_negative = tl.zeros([], dtype=tl.int32)
    else:
        has_negative = (tl.min(weights_bits, axis=0) < 0).to(tl.int32)
        if has_negative != 0:
            r64 = _pow2_64_mod_int32(safe_mods)

    need_tok_mod = True
    if USE_TV:
        tok_view = tle.make_strided_view(
            ne_token_table_ptr,
            shape=[table_numel],
            strides=[1],
            tile=[TOKEN_TILE],
            traversal_strides=[1],
        )
        first_pos = req_table_start + column_starts + (token_base - q_start_scalar)
        if USE_TV_MAX:
            max_view = tle.make_strided_view(
                ne_token_table_ptr,
                shape=[table_numel],
                strides=[1],
                tile=[WIN],
                traversal_strides=[1],
            )
            win_tok = tile_load(max_view, index=(first_pos - (NE_N - 1),))
            need_tok_mod = tl.max(win_tok, axis=0) >= kernel_min_mod
    elif USE_WIN:
        first_pos = req_table_start + column_starts + (token_base - q_start_scalar)
        win_pos = first_pos - (NE_N - 1) + tl.arange(0, WIN)
        win_ok = (win_pos >= req_table_start) & (win_pos >= 0) & (win_pos < table_numel)
        win = tl.load(
            ne_token_table_ptr + tl.where(win_ok, win_pos, req_table_start),
            mask=win_ok,
            other=0,
        )
        win_bits_f32 = win.to(tl.float32, bitcast=True)
        need_tok_mod = tl.max(win, axis=0) >= kernel_min_mod
    n_gram = tl.zeros((CONFIG_BLOCK, TOKEN_TILE), dtype=tl.int32)
    alive = valid_tok
    for j in tl.static_range(NE_N):
        pos = table_idx - j
        in_req = valid_tok & (pos >= req_table_start) & (pos >= 0) & (pos < table_numel)
        if USE_TV:
            tok = tile_load(tok_view, index=(first_pos - j,))
        elif USE_WIN:
            gather_idx = (NE_N - 1 - j) + tl.arange(0, TOKEN_TILE)
            tok = tl.gather(win_bits_f32, gather_idx, axis=0).to(tl.int32, bitcast=True)
            tok = tl.where(in_req, tok, -1)
        else:
            safe_pos = tl.where(in_req, pos, req_table_start)
            tok = tl.load(ne_token_table_ptr + safe_pos, mask=in_req, other=-1)
        alive = alive & in_req & (tok >= 0)
        tok_safe = tl.where(alive, tok, tl.zeros([], dtype=tl.int32))
        if WEIGHT_BLOCK >= 16:
            weight = tl.gather(weights_flat, cfg * NE_N + j, axis=0).to(
                tl.int32, bitcast=True
            )
        else:
            weight = tl.load(ne_weights_ptr + cfg * NE_N + j, mask=cfg_valid, other=0)
        if fast_weights:
            # tok_safe is non-negative and tok_mod fits in one exponent step
            # (tok <= 2**31-1, mod >= 4096), so one correction pair is exact.
            if need_tok_mod:
                q_tok = (tok_safe.to(tl.float32)[None, :] * inv_mods[:, None]).to(
                    tl.int32
                )
                tok_mod = tok_safe[None, :] - q_tok * safe_mods[:, None]
                tok_mod = tl.where(tok_mod < 0, tok_mod + safe_mods[:, None], tok_mod)
                tok_mod = tl.where(
                    tok_mod >= safe_mods[:, None],
                    tok_mod - safe_mods[:, None],
                    tok_mod,
                )
            else:
                tok_mod = tl.broadcast_to(tok_safe[None, :], (CONFIG_BLOCK, TOKEN_TILE))
            weight_scaled = (weight.to(tl.float32) * inv_mods)[:, None]
            term = _mod_mul_fast_int32(
                tok_mod,
                weight[:, None],
                weight_scaled,
                safe_mods[:, None],
                TWO_CORRECTIONS,
            )
        else:
            weight_neg = weight < 0
            weight_min = weight == -2147483648
            weight_abs = tl.where(weight_neg, -weight, weight)
            weight_abs = tl.where(weight_min, 0, weight_abs)
            reduce_weight = (
                tl.max(((weight_abs >= safe_mods) | weight_min).to(tl.int32), axis=0)
                != 0
            )
            if reduce_weight:
                weight_mod = weight_abs % safe_mods
                min_abs_mod = (
                    tl.full([CONFIG_BLOCK], 2147483648, tl.int64)
                    % safe_mods.to(tl.int64)
                ).to(tl.int32)
                weight_mod = tl.where(weight_min, min_abs_mod, weight_mod)
            else:
                weight_mod = weight_abs
            max_tok = tl.max(tok_safe, axis=0)
            fast_math = (
                (max_tok <= 1048576)
                & (max_tok < kernel_min_mod)
                & (kernel_max_mod <= 1073741823)
            )
            if fast_math:
                pos_term = _mod_mul_int32(
                    tok_safe[None, :],
                    weight_mod[:, None],
                    safe_mods[:, None],
                    inv_mods[:, None],
                )
            else:
                tok_mod = tok_safe[None, :] % safe_mods[:, None]
                product = tok_mod.to(tl.int64) * weight_mod.to(tl.int64)[:, None]
                pos_term = (product % safe_mods.to(tl.int64)[:, None]).to(tl.int32)
            term = pos_term
            if has_negative != 0:
                neg_term = r64[:, None] - pos_term
                neg_term = tl.where(
                    neg_term < 0, neg_term + safe_mods[:, None], neg_term
                )
                neg_term = tl.where(tok_safe[None, :] != 0, neg_term, 0)
                term = tl.where(weight_neg[:, None], neg_term, pos_term)
        keep = alive[None, :] & (j < num_terms[:, None]) & cfg_valid[:, None]
        term = tl.where(keep, term, 0)
        if fast_weights:
            # fast_weights bounds NE_N * max_mod below INT32_MAX, so summing
            # reduced terms in int32 cannot overflow; reduce once at the end.
            n_gram = n_gram + term
        else:
            n_gram = _mod_add_int32(n_gram, term, safe_mods[:, None])

    if fast_weights:
        q_sum = (n_gram.to(tl.float32) * inv_mods[:, None]).to(tl.int32)
        n_gram = n_gram - q_sum * safe_mods[:, None]
        n_gram = tl.where(n_gram < 0, n_gram + safe_mods[:, None], n_gram)
        n_gram = tl.where(
            n_gram >= safe_mods[:, None], n_gram - safe_mods[:, None], n_gram
        )
    output = n_gram + exclusive_offsets[:, None]
    out_t = tl.trans(output)
    out_ptrs = n_gram_ids_ptr + tokens[:, None] * num_configs + cfg[None, :]
    store_mask = valid_tok[:, None] & cfg_valid[None, :]
    tl.store(out_ptrs, out_t, mask=store_mask)


@triton.jit(
    do_not_specialize=[
        "max_context_len",
        "table_numel",
        "num_configs",
        "kernel_min_mod",
        "kernel_max_mod",
        "batch_size",
    ]
)
def _ngram_compute_n_gram_ids_ascend_ct_persistent_kernel(
    ne_weights_ptr,
    ne_mods_ptr,
    exclusive_ne_embedder_size_sums_ptr,
    exclusive_req_len_sums_ptr,
    ne_token_table_ptr,
    row_indices_ptr,
    column_starts_ptr,
    n_gram_ids_ptr,
    token_num,
    max_context_len,
    table_numel,
    num_configs,
    batch_size,
    kernel_min_mod,
    kernel_max_mod,
    NE_N: tl.constexpr,
    NE_K: tl.constexpr,
    INDEX64: tl.constexpr,
    TOKEN_TILE: tl.constexpr,
    CONFIG_BLOCK: tl.constexpr,
    WEIGHT_BLOCK: tl.constexpr,
    USE_TV: tl.constexpr,
    USE_TV_MAX: tl.constexpr,
    USE_WIN: tl.constexpr,
    WIN: tl.constexpr,
    TWO_CORRECTIONS: tl.constexpr,
    PERSISTENT: tl.constexpr,
    NUM_PROGRAMS: tl.constexpr,
):
    if not PERSISTENT:
        req_id_early = tl.program_id(1)
        q_start_early = tl.load(exclusive_req_len_sums_ptr + req_id_early)
        q_end_early = tl.load(exclusive_req_len_sums_ptr + req_id_early + 1)
        if INDEX64:
            q_start_early = q_start_early.to(tl.int64)
            q_end_early = q_end_early.to(tl.int64)
            token_base_early = (
                q_start_early + tl.program_id(0).to(tl.int64) * TOKEN_TILE
            )
        else:
            token_base_early = q_start_early + tl.program_id(0) * TOKEN_TILE
        if token_base_early >= q_end_early:
            return

    cfg = tl.arange(0, CONFIG_BLOCK)
    cfg_valid = cfg < num_configs
    num_terms = cfg // NE_K + 2
    mods = tl.load(ne_mods_ptr + cfg, mask=cfg_valid, other=1)
    safe_mods = tl.where(mods > 0, mods, 1)
    inv_mods = 1.0 / safe_mods.to(tl.float32)
    exclusive_offsets = tl.load(
        exclusive_ne_embedder_size_sums_ptr + cfg,
        mask=cfg_valid,
        other=0,
    )

    w_idx = tl.arange(0, WEIGHT_BLOCK)
    weights_bits = tl.load(
        ne_weights_ptr + w_idx,
        mask=w_idx < num_configs * NE_N,
        other=0,
    )
    weights_flat = weights_bits.to(tl.float32, bitcast=True)
    weights_f32 = weights_bits.to(tl.float32)
    weight_bad = (
        (weights_f32 < 0.0) | (weights_f32 >= kernel_min_mod.to(tl.float32))
    ).to(tl.int32)
    weights_safe = tl.max(weight_bad, axis=0) == 0
    fast_weights = (
        weights_safe
        & (kernel_max_mod < (1 << 23))
        & (kernel_min_mod >= 4096)
        & (kernel_max_mod <= (2147483647 // NE_N))
    )
    r64 = tl.zeros([CONFIG_BLOCK], dtype=tl.int32)
    if fast_weights:
        has_negative = tl.zeros([], dtype=tl.int32)
    else:
        has_negative = (tl.min(weights_bits, axis=0) < 0).to(tl.int32)
        if has_negative != 0:
            r64 = _pow2_64_mod_int32(safe_mods)

    cum = tl.zeros([], dtype=tl.int32)
    next_k = tl.zeros([], dtype=tl.int32)
    if PERSISTENT:
        req_start = 0
        req_count = batch_size
        next_k = tl.program_id(0)
    else:
        req_start = tl.program_id(1)
        req_count = 1
        tile_pid = tl.program_id(0)
    for r_off in range(req_count):
        req_id = req_start + r_off
        q_start_raw = tl.load(exclusive_req_len_sums_ptr + req_id)
        q_end_raw = tl.load(exclusive_req_len_sums_ptr + req_id + 1)
        if INDEX64:
            q_start = q_start_raw.to(tl.int64)
            q_end = q_end_raw.to(tl.int64)
        else:
            q_start = q_start_raw
            q_end = q_end_raw
        row_indices = tl.load(row_indices_ptr + req_id)
        column_starts = tl.load(column_starts_ptr + req_id)
        if INDEX64:
            column_starts = column_starts.to(tl.int64)
        else:
            row_indices = row_indices.to(tl.int32)
        req_table_start = row_indices * max_context_len
        if PERSISTENT:
            q_len = (q_end - q_start).to(tl.int32)
            n_req_tiles = tl.where(q_len > 0, (q_len + TOKEN_TILE - 1) // TOKEN_TILE, 0)
            end_tiles = cum + n_req_tiles
            n_assigned = tl.where(
                next_k < end_tiles,
                (end_tiles - 1 - next_k) // NUM_PROGRAMS + 1,
                0,
            )
            tile_start = next_k - cum
            tile_stride = NUM_PROGRAMS
            next_k = next_k + n_assigned * NUM_PROGRAMS
            cum = end_tiles
        else:
            tbase0 = q_start + tile_pid * TOKEN_TILE
            n_assigned = tl.where(tbase0 < q_end, 1, 0)
            tile_start = tile_pid
            tile_stride = 1
        for t_off in range(n_assigned):
            tile_id = tile_start + t_off * tile_stride
            token_base = q_start + tile_id * TOKEN_TILE
            tokens = token_base + tl.arange(0, TOKEN_TILE)
            token_mask = tokens < token_num
            valid_tok = token_mask & (tokens < q_end)
            table_idx = req_table_start + column_starts + (tokens - q_start)
            need_tok_mod = True
            if USE_TV:
                tok_view = tle.make_strided_view(
                    ne_token_table_ptr,
                    shape=[table_numel],
                    strides=[1],
                    tile=[TOKEN_TILE],
                    traversal_strides=[1],
                )
                first_pos = req_table_start + column_starts + (token_base - q_start)
                if USE_TV_MAX:
                    max_view = tle.make_strided_view(
                        ne_token_table_ptr,
                        shape=[table_numel],
                        strides=[1],
                        tile=[WIN],
                        traversal_strides=[1],
                    )
                    win_tok = tile_load(max_view, index=(first_pos - (NE_N - 1),))
                    need_tok_mod = tl.max(win_tok, axis=0) >= kernel_min_mod
            elif USE_WIN:
                first_pos = req_table_start + column_starts + (token_base - q_start)
                win_pos = first_pos - (NE_N - 1) + tl.arange(0, WIN)
                win_ok = (
                    (win_pos >= req_table_start)
                    & (win_pos >= 0)
                    & (win_pos < table_numel)
                )
                win = tl.load(
                    ne_token_table_ptr + tl.where(win_ok, win_pos, req_table_start),
                    mask=win_ok,
                    other=0,
                )
                win_bits_f32 = win.to(tl.float32, bitcast=True)
                need_tok_mod = tl.max(win, axis=0) >= kernel_min_mod
            n_gram = tl.zeros((CONFIG_BLOCK, TOKEN_TILE), dtype=tl.int32)
            alive = valid_tok
            for j in tl.static_range(NE_N):
                pos = table_idx - j
                in_req = (
                    valid_tok
                    & (pos >= req_table_start)
                    & (pos >= 0)
                    & (pos < table_numel)
                )
                if USE_TV:
                    tok = tile_load(tok_view, index=(first_pos - j,))
                elif USE_WIN:
                    gather_idx = (NE_N - 1 - j) + tl.arange(0, TOKEN_TILE)
                    tok = tl.gather(win_bits_f32, gather_idx, axis=0).to(
                        tl.int32, bitcast=True
                    )
                    tok = tl.where(in_req, tok, -1)
                else:
                    safe_pos = tl.where(in_req, pos, req_table_start)
                    tok = tl.load(ne_token_table_ptr + safe_pos, mask=in_req, other=-1)
                alive = alive & in_req & (tok >= 0)
                tok_safe = tl.where(alive, tok, tl.zeros([], dtype=tl.int32))
                if WEIGHT_BLOCK >= 16:
                    weight = tl.gather(weights_flat, cfg * NE_N + j, axis=0).to(
                        tl.int32, bitcast=True
                    )
                else:
                    weight = tl.load(
                        ne_weights_ptr + cfg * NE_N + j, mask=cfg_valid, other=0
                    )
                if fast_weights:
                    # tok_safe is non-negative and tok_mod fits in one exponent step
                    # (tok <= 2**31-1, mod >= 4096), so one correction pair is exact.
                    if need_tok_mod:
                        q_tok = (
                            tok_safe.to(tl.float32)[None, :] * inv_mods[:, None]
                        ).to(tl.int32)
                        tok_mod = tok_safe[None, :] - q_tok * safe_mods[:, None]
                        tok_mod = tl.where(
                            tok_mod < 0, tok_mod + safe_mods[:, None], tok_mod
                        )
                        tok_mod = tl.where(
                            tok_mod >= safe_mods[:, None],
                            tok_mod - safe_mods[:, None],
                            tok_mod,
                        )
                    else:
                        tok_mod = tl.broadcast_to(
                            tok_safe[None, :], (CONFIG_BLOCK, TOKEN_TILE)
                        )
                    weight_scaled = (weight.to(tl.float32) * inv_mods)[:, None]
                    term = _mod_mul_fast_int32(
                        tok_mod,
                        weight[:, None],
                        weight_scaled,
                        safe_mods[:, None],
                        TWO_CORRECTIONS,
                    )
                else:
                    weight_neg = weight < 0
                    weight_min = weight == -2147483648
                    weight_abs = tl.where(weight_neg, -weight, weight)
                    weight_abs = tl.where(weight_min, 0, weight_abs)
                    reduce_weight = (
                        tl.max(
                            ((weight_abs >= safe_mods) | weight_min).to(tl.int32),
                            axis=0,
                        )
                        != 0
                    )
                    if reduce_weight:
                        weight_mod = weight_abs % safe_mods
                        min_abs_mod = (
                            tl.full([CONFIG_BLOCK], 2147483648, tl.int64)
                            % safe_mods.to(tl.int64)
                        ).to(tl.int32)
                        weight_mod = tl.where(weight_min, min_abs_mod, weight_mod)
                    else:
                        weight_mod = weight_abs
                    max_tok = tl.max(tok_safe, axis=0)
                    fast_math = (
                        (max_tok <= 1048576)
                        & (max_tok < kernel_min_mod)
                        & (kernel_max_mod <= 1073741823)
                    )
                    if fast_math:
                        pos_term = _mod_mul_int32(
                            tok_safe[None, :],
                            weight_mod[:, None],
                            safe_mods[:, None],
                            inv_mods[:, None],
                        )
                    else:
                        tok_mod = tok_safe[None, :] % safe_mods[:, None]
                        product = (
                            tok_mod.to(tl.int64) * weight_mod.to(tl.int64)[:, None]
                        )
                        pos_term = (product % safe_mods.to(tl.int64)[:, None]).to(
                            tl.int32
                        )
                    term = pos_term
                    if has_negative != 0:
                        neg_term = r64[:, None] - pos_term
                        neg_term = tl.where(
                            neg_term < 0, neg_term + safe_mods[:, None], neg_term
                        )
                        neg_term = tl.where(tok_safe[None, :] != 0, neg_term, 0)
                        term = tl.where(weight_neg[:, None], neg_term, pos_term)
                keep = alive[None, :] & (j < num_terms[:, None]) & cfg_valid[:, None]
                term = tl.where(keep, term, 0)
                if fast_weights:
                    # fast_weights bounds NE_N * max_mod below INT32_MAX, so summing
                    # reduced terms in int32 cannot overflow; reduce once at the end.
                    n_gram = n_gram + term
                else:
                    n_gram = _mod_add_int32(n_gram, term, safe_mods[:, None])

            if fast_weights:
                q_sum = (n_gram.to(tl.float32) * inv_mods[:, None]).to(tl.int32)
                n_gram = n_gram - q_sum * safe_mods[:, None]
                n_gram = tl.where(n_gram < 0, n_gram + safe_mods[:, None], n_gram)
                n_gram = tl.where(
                    n_gram >= safe_mods[:, None], n_gram - safe_mods[:, None], n_gram
                )
            output = n_gram + exclusive_offsets[:, None]
            out_t = tl.trans(output)
            out_ptrs = n_gram_ids_ptr + tokens[:, None] * num_configs + cfg[None, :]
            store_mask = valid_tok[:, None] & cfg_valid[None, :]
            tl.store(out_ptrs, out_t, mask=store_mask)


_VECTOR_CORES_CACHE = {}


def _get_vector_core_num(device):
    idx = 0 if device.index is None else int(device.index)
    cached = _VECTOR_CORES_CACHE.get(idx)
    if cached is not None:
        return cached
    try:
        props = torch.npu.get_device_properties(idx)
        cores = int(props.vector_core_num)
        if cores <= 0:
            raise ValueError
    except (AttributeError, TypeError, ValueError, RuntimeError):
        cores = 0
    _VECTOR_CORES_CACHE[idx] = cores
    return cores


def _select_token_tile(
    token_num: int, config_block: int, batch_block: int, single_batch: bool
) -> int:
    max_by_config = max(2, 4096 // config_block)
    if single_batch:
        if token_num <= 128:
            tile = max(2, triton.next_power_of_2(triton.cdiv(token_num, 8)))
        elif token_num <= 512:
            tile = max(2, triton.next_power_of_2(triton.cdiv(token_num, 16)))
        elif token_num <= 2048:
            tile = max(2, triton.next_power_of_2(triton.cdiv(token_num, 32)))
        else:
            tile = 256
        return max(2, min(max_by_config, tile))

    max_by_compare = max(2, 8192 // batch_block)
    if token_num <= 128:
        tile = max(2, triton.next_power_of_2(triton.cdiv(token_num, 8)))
    elif token_num <= 512:
        tile = 16
    elif token_num <= 1024:
        tile = 32
    elif token_num <= 4096:
        tile = 64
    else:
        tile = 128
    return max(2, min(max_by_config, max_by_compare, tile))


def ngram_compute_n_gram_ids(
    ne_n: int,
    ne_k: int,
    ne_weights: torch.Tensor,
    ne_mods: torch.Tensor,
    exclusive_ne_embedder_size_sums: torch.Tensor,
    exclusive_req_len_sums: torch.Tensor,
    ne_token_table: torch.Tensor,
    row_indices: torch.Tensor,
    column_starts: torch.Tensor,
    n_gram_ids: torch.Tensor,
) -> None:
    """Ascend implementation of ``ngram_compute_n_gram_ids``."""
    logger.debug("GEMS_ASCEND NGRAM_COMPUTE_N_GRAM_IDS")
    ne_n, ne_k, num_configs, batch_size, token_num, device, mods_min, mods_max = (
        _validate_ngram_compute_inputs(
            ne_n,
            ne_k,
            ne_weights,
            ne_mods,
            exclusive_ne_embedder_size_sums,
            exclusive_req_len_sums,
            ne_token_table,
            row_indices,
            column_starts,
            n_gram_ids,
        )
    )
    if token_num == 0 or num_configs == 0 or batch_size == 0:
        return

    single_batch = batch_size == 1
    index64 = (
        ne_token_table.numel() > 0x7FFFFFFF
        or ne_token_table.shape[1] > 0x7FFFFFFF
        or n_gram_ids.numel() > 0x7FFFFFFF
    )
    config_block = max(4, triton.next_power_of_2(num_configs))
    weight_block = triton.next_power_of_2(config_block * ne_n)
    max_context_len = ne_token_table.shape[1]
    table_numel = ne_token_table.numel()
    request_centric = (
        not single_batch and batch_size > 1 and token_num >= batch_size * 8
    )
    transposed_request = (single_batch and token_num >= 512) or (
        request_centric and (token_num >= 4096 or batch_size >= 16)
    )
    persistent = False
    num_programs = 1
    if transposed_request:
        if single_batch:
            if token_num <= 128:
                request_tile = 16
            elif token_num <= 512:
                request_tile = 64
            elif token_num <= 2048:
                request_tile = 64
            else:
                request_tile = 256
        else:
            request_tile = 32 if batch_size <= 4 else 128
        token_tile = max(2, min(4096 // config_block, request_tile))
        max_tiles = triton.cdiv(max_context_len, token_tile)
        if max_tiles * batch_size > 4096:
            transposed_request = False
        elif not index64:
            total_blocks = max_tiles * batch_size
            vector_cores = _get_vector_core_num(device)
            if (
                token_tile == 128
                and max_tiles >= 3
                and batch_size <= 4 * vector_cores
                and vector_cores > 0
                and total_blocks > vector_cores
            ):
                persistent = True
                num_programs = min(total_blocks, vector_cores)
    if not transposed_request and request_centric:
        request_tile = 32 if batch_size <= 4 else 128
        token_tile = max(2, min(4096 // config_block, request_tile))
        max_tiles = triton.cdiv(max_context_len, token_tile)
        if max_tiles * batch_size > 4096:
            request_centric = False

    two_corrections = mods_max > (1 << 22)
    win_size = 2
    use_tv = False
    use_win = False
    win_capable = False
    if transposed_request:
        win_size = next_pow2(token_tile + ne_n - 1)
        use_tv = HAS_TENSORVIEW and not index64 and table_numel > 0 and win_size <= 4096
        win_capable = not index64 and table_numel > 0 and win_size <= 1024
        use_win = not use_tv and win_capable
    use_tv_max = use_tv and win_size <= 256

    def _launch_ct_grid(use_tv_kernel, use_win_kernel):
        _ngram_compute_n_gram_ids_ascend_ct_kernel[(max_tiles, batch_size)](
            ne_weights,
            ne_mods,
            exclusive_ne_embedder_size_sums,
            exclusive_req_len_sums,
            ne_token_table,
            row_indices,
            column_starts,
            n_gram_ids,
            token_num,
            max_context_len,
            table_numel,
            num_configs,
            mods_min,
            mods_max,
            NE_N=ne_n,
            NE_K=ne_k,
            INDEX64=index64,
            TOKEN_TILE=token_tile,
            CONFIG_BLOCK=config_block,
            WEIGHT_BLOCK=weight_block,
            USE_TV=use_tv_kernel,
            USE_TV_MAX=use_tv_max if use_tv_kernel else False,
            USE_WIN=use_win_kernel,
            WIN=win_size,
            TWO_CORRECTIONS=two_corrections,
        )

    def _launch_ct_persistent(use_tv_kernel, use_win_kernel):
        _ngram_compute_n_gram_ids_ascend_ct_persistent_kernel[(num_programs,)](
            ne_weights,
            ne_mods,
            exclusive_ne_embedder_size_sums,
            exclusive_req_len_sums,
            ne_token_table,
            row_indices,
            column_starts,
            n_gram_ids,
            token_num,
            max_context_len,
            table_numel,
            num_configs,
            batch_size,
            mods_min,
            mods_max,
            NE_N=ne_n,
            NE_K=ne_k,
            INDEX64=index64,
            TOKEN_TILE=token_tile,
            CONFIG_BLOCK=config_block,
            WEIGHT_BLOCK=weight_block,
            USE_TV=use_tv_kernel,
            USE_TV_MAX=use_tv_max if use_tv_kernel else False,
            USE_WIN=use_win_kernel,
            WIN=win_size,
            TWO_CORRECTIONS=two_corrections,
            PERSISTENT=True,
            NUM_PROGRAMS=num_programs,
        )

    launch_ct = _launch_ct_persistent if persistent else _launch_ct_grid
    with runtime.torch_device_fn.device(device):
        if transposed_request:
            if use_tv:
                tensorview_call(
                    "NGRAM_COMPUTE_N_GRAM_IDS",
                    lambda: launch_ct(True, False),
                    lambda: launch_ct(False, win_capable),
                )
            else:
                launch_ct(False, use_win)
        else:
            if request_centric:
                use_binary_search = False
                batch_block = 2
                batch_bits = 1
                grid = (max_tiles, batch_size)
            else:
                use_binary_search = not single_batch and batch_size > 2048
                if single_batch or use_binary_search:
                    batch_block = 2
                else:
                    batch_block = max(8, triton.next_power_of_2(batch_size))
                token_tile = _select_token_tile(
                    token_num, config_block, batch_block, single_batch
                )
                grid = (triton.cdiv(token_num, token_tile),)
                batch_bits = max(1, (batch_size - 1).bit_length())
            _ngram_compute_n_gram_ids_ascend_kernel[grid](
                ne_weights,
                ne_mods,
                exclusive_ne_embedder_size_sums,
                exclusive_req_len_sums,
                ne_token_table,
                row_indices,
                column_starts,
                n_gram_ids,
                token_num,
                max_context_len,
                table_numel,
                num_configs,
                batch_size,
                mods_min,
                mods_max,
                NE_N=ne_n,
                NE_K=ne_k,
                INDEX64=index64,
                REQUEST_CENTRIC=request_centric,
                SINGLE_BATCH=single_batch,
                USE_BINARY_SEARCH=use_binary_search,
                BATCH_BITS=batch_bits,
                BATCH_BLOCK=batch_block,
                TOKEN_TILE=token_tile,
                CONFIG_BLOCK=config_block,
                WEIGHT_BLOCK=weight_block,
                TWO_CORRECTIONS=two_corrections,
            )


__all__ = ["ngram_compute_n_gram_ids"]
