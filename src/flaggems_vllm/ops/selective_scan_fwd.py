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

import logging

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)


@triton.jit
def _softplus(x):
    return tl.where(x <= 20.0, tl.math.log(tl.math.exp(x) + 1.0), x)


@triton.jit
def _scan_combine(a1, b1, a2, b2):
    """Compose two affine transitions: a2 * (a1 * h + b1) + b2."""
    return a1 * a2, a2 * b1 + b2


@triton.jit
def _selective_scan_fwd_fast_kernel(
    u_ptr,
    delta_ptr,
    A_ptr,
    B_ptr,
    C_ptr,
    D_ptr,
    z_ptr,
    delta_bias_ptr,
    out_ptr,
    out_z_ptr,
    ssm_states_ptr,
    query_start_loc_ptr,
    cache_indices_ptr,
    has_initial_state_ptr,
    batch: tl.int32,
    dim: tl.int32,
    seqlen: tl.int32,
    dstate: tl.int32,
    n_groups: tl.int32,
    dim_ngroups_ratio: tl.int32,
    u_batch_stride: tl.int64,
    u_d_stride: tl.int64,
    delta_batch_stride: tl.int64,
    delta_d_stride: tl.int64,
    A_d_stride: tl.int64,
    A_dstate_stride: tl.int64,
    B_batch_stride: tl.int64,
    B_group_stride: tl.int64,
    B_dstate_stride: tl.int64,
    C_batch_stride: tl.int64,
    C_group_stride: tl.int64,
    C_dstate_stride: tl.int64,
    z_batch_stride: tl.int64,
    z_d_stride: tl.int64,
    out_batch_stride: tl.int64,
    out_d_stride: tl.int64,
    out_z_batch_stride: tl.int64,
    out_z_d_stride: tl.int64,
    ssm_batch_stride: tl.int64,
    ssm_dim_stride: tl.int64,
    ssm_dstate_stride: tl.int64,
    cache_indices_stride: tl.int64,
    null_block_id: tl.int64,
    delta_softplus: tl.constexpr,
    HAS_D: tl.constexpr,
    HAS_Z: tl.constexpr,
    HAS_DELTA_BIAS: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    HAS_CACHE_INDICES: tl.constexpr,
    BLOCK_DSTATE: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    """Time-tiled selective scan: parallel prefix within a tile, state carried across.

    One program per (batch, dim). Works for the non-APC paths (varlen/batched,
    optional paged state slot via cache_indices). APC/chunked prefill uses the
    sequential kernel.
    """
    batch_idx = tl.program_id(0)
    dim_idx = tl.program_id(1)
    group_idx = dim_idx // dim_ngroups_ratio

    if IS_VARLEN:
        seq_start = tl.load(query_start_loc_ptr + batch_idx).to(tl.int32)
        seq_end = tl.load(query_start_loc_ptr + batch_idx + 1).to(tl.int32)
        actual_seqlen = seq_end - seq_start
    else:
        seq_start = 0
        actual_seqlen = seqlen
    if actual_seqlen <= 0:
        return

    if HAS_CACHE_INDICES:
        cache_index = tl.load(cache_indices_ptr + batch_idx).to(tl.int64)
        if cache_index == null_block_id:
            return
        load_cache_slot = cache_index
    else:
        load_cache_slot = batch_idx.to(tl.int64)

    D_val = 0.0
    if HAS_D:
        D_val = tl.load(D_ptr + dim_idx).to(tl.float32)
    delta_bias_val = 0.0
    if HAS_DELTA_BIAS:
        delta_bias_val = tl.load(delta_bias_ptr + dim_idx).to(tl.float32)

    dstate_offs = tl.arange(0, BLOCK_DSTATE)
    dstate_mask = dstate_offs < dstate
    A_vals = tl.load(
        A_ptr + dim_idx * A_d_stride + dstate_offs * A_dstate_stride,
        mask=dstate_mask,
        other=0.0,
    ).to(tl.float32)

    state = tl.zeros((BLOCK_DSTATE,), dtype=tl.float32)
    if has_initial_state_ptr is not None:
        has_init = tl.load(has_initial_state_ptr + batch_idx)
        if has_init:
            state = tl.load(
                ssm_states_ptr
                + load_cache_slot * ssm_batch_stride
                + dim_idx * ssm_dim_stride
                + dstate_offs * ssm_dstate_stride,
                mask=dstate_mask,
                other=0.0,
            ).to(tl.float32)

    if IS_VARLEN:
        u_base = u_ptr + dim_idx * u_d_stride + seq_start * u_batch_stride
        delta_base = (
            delta_ptr + dim_idx * delta_d_stride + seq_start * delta_batch_stride
        )
        out_base = out_ptr + dim_idx * out_d_stride + seq_start * out_batch_stride
        B_base = B_ptr + group_idx * B_group_stride + seq_start * B_batch_stride
        C_base = C_ptr + group_idx * C_group_stride + seq_start * C_batch_stride
    else:
        u_base = u_ptr + batch_idx * u_batch_stride + dim_idx * u_d_stride
        delta_base = (
            delta_ptr + batch_idx * delta_batch_stride + dim_idx * delta_d_stride
        )
        out_base = out_ptr + batch_idx * out_batch_stride + dim_idx * out_d_stride
        B_base = B_ptr + batch_idx * B_batch_stride + group_idx * B_group_stride
        C_base = C_ptr + batch_idx * C_batch_stride + group_idx * C_group_stride

    if HAS_Z:
        if IS_VARLEN:
            z_base = z_ptr + dim_idx * z_d_stride + seq_start * z_batch_stride
            out_z_base = (
                out_z_ptr + dim_idx * out_z_d_stride + seq_start * out_z_batch_stride
            )
        else:
            z_base = z_ptr + batch_idx * z_batch_stride + dim_idx * z_d_stride
            out_z_base = (
                out_z_ptr + batch_idx * out_z_batch_stride + dim_idx * out_z_d_stride
            )

    t_off = tl.arange(0, BLOCK_T)
    for t0 in range(0, actual_seqlen, BLOCK_T):
        pos = t0 + t_off
        valid = pos < actual_seqlen
        u_t = tl.load(u_base + pos, mask=valid, other=0.0).to(tl.float32)
        dt = tl.load(delta_base + pos, mask=valid, other=0.0).to(tl.float32)
        dt = dt + delta_bias_val
        if delta_softplus:
            dt = _softplus(dt)

        B_tile = tl.load(
            B_base + dstate_offs[:, None] * B_dstate_stride + pos[None, :],
            mask=dstate_mask[:, None] & valid[None, :],
            other=0.0,
        ).to(tl.float32)
        C_tile = tl.load(
            C_base + dstate_offs[:, None] * C_dstate_stride + pos[None, :],
            mask=dstate_mask[:, None] & valid[None, :],
            other=0.0,
        ).to(tl.float32)

        # Affine transition per (token, dstate): h_t = a_t * h_{t-1} + b_t.
        a_t = tl.exp(dt[:, None] * A_vals[None, :])
        b_t = (dt[:, None] * u_t[:, None]) * tl.trans(B_tile)
        a_t = tl.where(valid[:, None], a_t, 1.0)
        b_t = tl.where(valid[:, None], b_t, 0.0)

        # Inclusive scan -> h_t = A_t * state_in + B_t.
        A_s, B_s = tl.associative_scan((a_t, b_t), axis=0, combine_fn=_scan_combine)
        h = A_s * state[None, :] + B_s

        y = tl.sum(h * tl.trans(C_tile), axis=1)
        if HAS_D:
            y = y + D_val * u_t
        tl.store(out_base + pos, y.to(out_ptr.dtype.element_ty), mask=valid)
        if HAS_Z:
            z_t = tl.load(z_base + pos, mask=valid, other=0.0).to(tl.float32)
            yz = y * z_t / (1.0 + tl.exp(-z_t))
            tl.store(
                out_z_base + pos,
                yz.to(out_z_ptr.dtype.element_ty),
                mask=valid,
            )

        last = tl.where(t_off == BLOCK_T - 1, 1.0, 0.0)[:, None]
        state = tl.sum(h * last, axis=0)

    tl.store(
        ssm_states_ptr
        + load_cache_slot * ssm_batch_stride
        + dim_idx * ssm_dim_stride
        + dstate_offs * ssm_dstate_stride,
        state.to(ssm_states_ptr.dtype.element_ty),
        mask=dstate_mask,
    )


@triton.jit
def _selective_scan_fwd_kernel(
    u_ptr,
    delta_ptr,
    A_ptr,
    B_ptr,
    C_ptr,
    D_ptr,
    z_ptr,
    delta_bias_ptr,
    out_ptr,
    out_z_ptr,
    ssm_states_ptr,
    query_start_loc_ptr,
    cache_indices_ptr,
    has_initial_state_ptr,
    block_idx_first_ptr,
    block_idx_last_ptr,
    initial_state_idx_ptr,
    cu_chunk_seqlen_ptr,
    last_chunk_indices_ptr,
    batch: tl.int32,
    dim: tl.int32,
    seqlen: tl.int32,
    dstate: tl.int32,
    n_groups: tl.int32,
    dim_ngroups_ratio: tl.int32,
    u_batch_stride: tl.int64,
    u_d_stride: tl.int64,
    delta_batch_stride: tl.int64,
    delta_d_stride: tl.int64,
    A_d_stride: tl.int64,
    A_dstate_stride: tl.int64,
    B_batch_stride: tl.int64,
    B_group_stride: tl.int64,
    B_dstate_stride: tl.int64,
    C_batch_stride: tl.int64,
    C_group_stride: tl.int64,
    C_dstate_stride: tl.int64,
    z_batch_stride: tl.int64,
    z_d_stride: tl.int64,
    out_batch_stride: tl.int64,
    out_d_stride: tl.int64,
    out_z_batch_stride: tl.int64,
    out_z_d_stride: tl.int64,
    ssm_batch_stride: tl.int64,
    ssm_dim_stride: tl.int64,
    ssm_dstate_stride: tl.int64,
    cache_indices_stride: tl.int64,
    null_block_id: tl.int64,
    block_size: tl.int32,
    delta_softplus: tl.constexpr,
    HAS_D: tl.constexpr,
    HAS_Z: tl.constexpr,
    HAS_DELTA_BIAS: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    HAS_CACHE_INDICES: tl.constexpr,
    CACHE_ENABLED: tl.constexpr,
    BLOCK_DSTATE: tl.constexpr,
):
    """Sequential selective scan used for the APC / chunked-prefill path."""
    batch_idx = tl.program_id(0)
    dim_idx = tl.program_id(1)
    group_idx = dim_idx // dim_ngroups_ratio

    if IS_VARLEN:
        seq_start = tl.load(query_start_loc_ptr + batch_idx).to(tl.int32)
        seq_end = tl.load(query_start_loc_ptr + batch_idx + 1).to(tl.int32)
        actual_seqlen = seq_end - seq_start
    else:
        seq_start = 0
        actual_seqlen = seqlen

    if CACHE_ENABLED:
        init_state_idx = tl.load(initial_state_idx_ptr + batch_idx).to(tl.int32)
        load_cache_slot = tl.load(
            cache_indices_ptr + batch_idx * cache_indices_stride + init_state_idx
        ).to(tl.int64)
        if load_cache_slot == null_block_id:
            return
    elif HAS_CACHE_INDICES:
        cache_index = tl.load(cache_indices_ptr + batch_idx).to(tl.int64)
        if cache_index == null_block_id:
            return
        load_cache_slot = cache_index
    else:
        load_cache_slot = batch_idx.to(tl.int64)

    D_val = 0.0
    if HAS_D:
        D_val = tl.load(D_ptr + dim_idx).to(tl.float32)
    delta_bias_val = 0.0
    if HAS_DELTA_BIAS:
        delta_bias_val = tl.load(delta_bias_ptr + dim_idx).to(tl.float32)

    dstate_offs = tl.arange(0, BLOCK_DSTATE)
    dstate_mask = dstate_offs < dstate
    A_vals = tl.load(
        A_ptr + dim_idx * A_d_stride + dstate_offs * A_dstate_stride,
        mask=dstate_mask,
        other=0.0,
    ).to(tl.float32)

    state = tl.zeros((BLOCK_DSTATE,), dtype=tl.float32)
    has_init = False
    if has_initial_state_ptr is not None:
        has_init = tl.load(has_initial_state_ptr + batch_idx)
    if has_init:
        state = tl.load(
            ssm_states_ptr
            + load_cache_slot * ssm_batch_stride
            + dim_idx * ssm_dim_stride
            + dstate_offs * ssm_dstate_stride,
            mask=dstate_mask,
            other=0.0,
        ).to(tl.float32)

    if IS_VARLEN:
        u_base = u_ptr + dim_idx * u_d_stride + seq_start * u_batch_stride
        delta_base = (
            delta_ptr + dim_idx * delta_d_stride + seq_start * delta_batch_stride
        )
        out_base = out_ptr + dim_idx * out_d_stride + seq_start * out_batch_stride
        B_base = B_ptr + group_idx * B_group_stride + seq_start * B_batch_stride
        C_base = C_ptr + group_idx * C_group_stride + seq_start * C_batch_stride
    else:
        u_base = u_ptr + batch_idx * u_batch_stride + dim_idx * u_d_stride
        delta_base = (
            delta_ptr + batch_idx * delta_batch_stride + dim_idx * delta_d_stride
        )
        out_base = out_ptr + batch_idx * out_batch_stride + dim_idx * out_d_stride
        B_base = B_ptr + batch_idx * B_batch_stride + group_idx * B_group_stride
        C_base = C_ptr + batch_idx * C_batch_stride + group_idx * C_group_stride

    if HAS_Z:
        if IS_VARLEN:
            z_base = z_ptr + dim_idx * z_d_stride + seq_start * z_batch_stride
            out_z_base = (
                out_z_ptr + dim_idx * out_z_d_stride + seq_start * out_z_batch_stride
            )
        else:
            z_base = z_ptr + batch_idx * z_batch_stride + dim_idx * z_d_stride
            out_z_base = (
                out_z_ptr + batch_idx * out_z_batch_stride + dim_idx * out_z_d_stride
            )

    if CACHE_ENABLED:
        last_chunk_idx = tl.load(last_chunk_indices_ptr + batch_idx).to(tl.int32)
        if batch_idx == 0:
            first_chunk_idx = 0
        else:
            first_chunk_idx = (
                tl.load(last_chunk_indices_ptr + batch_idx - 1).to(tl.int32) + 1
            )
        n_chunks = last_chunk_idx - first_chunk_idx + 1
        first_chunk_tokens = tl.load(cu_chunk_seqlen_ptr + first_chunk_idx + 1).to(
            tl.int32
        ) - tl.load(cu_chunk_seqlen_ptr + first_chunk_idx).to(tl.int32)
        block_idx_first = tl.load(block_idx_first_ptr + batch_idx).to(tl.int32)
        chunk_start_offset = 0
        if n_chunks > 1 and first_chunk_tokens < block_size:
            chunk_start_offset = block_size - first_chunk_tokens
        current_position = block_idx_first * block_size + chunk_start_offset
    else:
        n_chunks = 1
        first_chunk_idx = 0

    tokens_processed = 0
    for chunk in range(0, n_chunks if CACHE_ENABLED else 1):
        if CACHE_ENABLED:
            chunk_tokens = tl.load(
                cu_chunk_seqlen_ptr + first_chunk_idx + chunk + 1
            ).to(tl.int32) - tl.load(cu_chunk_seqlen_ptr + first_chunk_idx + chunk).to(
                tl.int32
            )
        else:
            chunk_tokens = actual_seqlen

        for local_pos in range(chunk_tokens):
            pos = tokens_processed + local_pos
            u_val = tl.load(u_base + pos).to(tl.float32)
            delta_val = tl.load(delta_base + pos).to(tl.float32)
            if HAS_DELTA_BIAS:
                delta_val = delta_val + delta_bias_val
            if delta_softplus:
                delta_val = _softplus(delta_val)

            delta_u = delta_val * u_val
            dA = tl.exp(delta_val * A_vals)
            B_vals = tl.load(
                B_base + dstate_offs * B_dstate_stride + pos,
                mask=dstate_mask,
                other=0.0,
            ).to(tl.float32)
            C_vals = tl.load(
                C_base + dstate_offs * C_dstate_stride + pos,
                mask=dstate_mask,
                other=0.0,
            ).to(tl.float32)

            state = dA * state + delta_u * B_vals
            out_val = tl.sum(state * C_vals, axis=0)
            if HAS_D:
                out_val = out_val + D_val * u_val
            tl.store(out_base + pos, out_val.to(out_ptr.dtype.element_ty))
            if HAS_Z:
                z_val = tl.load(z_base + pos).to(tl.float32)
                out_z_val = out_val * z_val / (1.0 + tl.exp(-z_val))
                tl.store(
                    out_z_base + pos,
                    out_z_val.to(out_z_ptr.dtype.element_ty),
                )

        tokens_processed += chunk_tokens

        if CACHE_ENABLED:
            if chunk == n_chunks - 1:
                store_slot = tl.load(
                    cache_indices_ptr
                    + batch_idx * cache_indices_stride
                    + tl.load(block_idx_last_ptr + batch_idx).to(tl.int32)
                ).to(tl.int64)
            else:
                block_idx_done = (current_position + chunk_tokens - 1) // block_size
                store_slot = tl.load(
                    cache_indices_ptr
                    + batch_idx * cache_indices_stride
                    + block_idx_done
                ).to(tl.int64)
            tl.store(
                ssm_states_ptr
                + store_slot * ssm_batch_stride
                + dim_idx * ssm_dim_stride
                + dstate_offs * ssm_dstate_stride,
                state.to(ssm_states_ptr.dtype.element_ty),
                mask=dstate_mask,
            )
            current_position += chunk_tokens

    if not CACHE_ENABLED:
        tl.store(
            ssm_states_ptr
            + load_cache_slot * ssm_batch_stride
            + dim_idx * ssm_dim_stride
            + dstate_offs * ssm_dstate_stride,
            state.to(ssm_states_ptr.dtype.element_ty),
            mask=dstate_mask,
        )


def selective_scan_fwd(
    u,
    delta,
    A,
    B,
    C,
    D_=None,
    z_=None,
    delta_bias_=None,
    delta_softplus=False,
    query_start_loc=None,
    cache_indices=None,
    has_initial_state=None,
    ssm_states=None,
    null_block_id=0,
    block_size=1024,
    block_idx_first_scheduled_token=None,
    block_idx_last_scheduled_token=None,
    initial_state_idx=None,
    cu_chunk_seqlen=None,
    last_chunk_indices=None,
):
    """Selective scan forward matching vLLM's ``torch.ops._C.selective_scan_fwd``.

    Layout: ``u``/``delta``/``z`` are ``(dim, total_len)`` for varlen
    (``query_start_loc`` given) or ``(batch, dim, seqlen)`` otherwise. B/C are
    ``(ngroups, dstate, total_len)`` or ``(batch, ngroups, dstate, seqlen)``.
    The scan result is written in place into ``delta`` and, when ``z`` is
    given, ``scan * silu(z)`` into ``z``. When ``ssm_states`` is provided the
    final (or per-chunk, for the APC mode driven by
    ``block_idx_first_scheduled_token``) state is stored back into it.
    Returns None (in-place, like vLLM's op).
    """
    logger.debug("GEMS SELECTIVE_SCAN_FWD")

    varlen = query_start_loc is not None
    batch_size = (
        (query_start_loc.shape[0] - 1) if query_start_loc is not None else u.shape[0]
    )
    dim = u.shape[0] if varlen else u.shape[1]
    total_seqlen = u.shape[1] if varlen else u.shape[2]
    dstate = A.size(1)
    n_groups = B.size(0) if varlen else B.size(1)
    dim_ngroups_ratio = dim // n_groups

    has_z = z_ is not None
    has_D = D_ is not None
    has_delta_bias = delta_bias_ is not None
    has_cache_indices = cache_indices is not None
    cache_enabled = block_idx_first_scheduled_token is not None

    if ssm_states is None:
        ssm_states = torch.empty(
            (batch_size, dim, dstate), device=u.device, dtype=torch.float32
        )

    out = delta
    out_z = z_ if z_ is not None else delta

    BLOCK_DSTATE = triton.next_power_of_2(dstate)

    if varlen:
        u_batch_stride = u.stride(1)
        u_d_stride = u.stride(0)
        delta_batch_stride = delta.stride(1)
        delta_d_stride = delta.stride(0)
        B_batch_stride = B.stride(2)
        B_group_stride = B.stride(0)
        B_dstate_stride = B.stride(1)
        C_batch_stride = C.stride(2)
        C_group_stride = C.stride(0)
        C_dstate_stride = C.stride(1)
        out_batch_stride = out.stride(1)
        out_d_stride = out.stride(0)
        if z_ is not None:
            z_batch_stride = z_.stride(1)
            z_d_stride = z_.stride(0)
            out_z_batch_stride = out_z.stride(1)
            out_z_d_stride = out_z.stride(0)
        else:
            z_batch_stride = 0
            z_d_stride = 0
            out_z_batch_stride = 0
            out_z_d_stride = 0
    else:
        u_batch_stride = u.stride(0)
        u_d_stride = u.stride(1)
        delta_batch_stride = delta.stride(0)
        delta_d_stride = delta.stride(1)
        B_batch_stride = B.stride(0)
        B_group_stride = B.stride(1)
        B_dstate_stride = B.stride(2)
        C_batch_stride = C.stride(0)
        C_group_stride = C.stride(1)
        C_dstate_stride = C.stride(2)
        out_batch_stride = out.stride(0)
        out_d_stride = out.stride(1)
        if z_ is not None:
            z_batch_stride = z_.stride(0)
            z_d_stride = z_.stride(1)
            out_z_batch_stride = out_z.stride(0)
            out_z_d_stride = out_z.stride(1)
        else:
            z_batch_stride = 0
            z_d_stride = 0
            out_z_batch_stride = 0
            out_z_d_stride = 0

    ssm_batch_stride = ssm_states.stride(0)
    ssm_dim_stride = ssm_states.stride(1)
    ssm_dstate_stride = ssm_states.stride(2)
    cache_indices_stride = cache_indices.stride(0) if cache_indices is not None else 0

    grid = (batch_size, dim)

    if cache_enabled:
        _selective_scan_fwd_kernel[grid](
            u,
            delta,
            A,
            B,
            C,
            D_ if has_D else u,
            z_ if has_z else u,
            delta_bias_ if has_delta_bias else u,
            out,
            out_z,
            ssm_states,
            query_start_loc if varlen else u,
            cache_indices if has_cache_indices else u,
            has_initial_state,
            block_idx_first_scheduled_token,
            block_idx_last_scheduled_token,
            initial_state_idx,
            cu_chunk_seqlen,
            last_chunk_indices,
            batch_size,
            dim,
            total_seqlen,
            dstate,
            n_groups,
            dim_ngroups_ratio,
            u_batch_stride,
            u_d_stride,
            delta_batch_stride,
            delta_d_stride,
            A.stride(0),
            A.stride(1),
            B_batch_stride,
            B_group_stride,
            B_dstate_stride,
            C_batch_stride,
            C_group_stride,
            C_dstate_stride,
            z_batch_stride,
            z_d_stride,
            out_batch_stride,
            out_d_stride,
            out_z_batch_stride,
            out_z_d_stride,
            ssm_batch_stride,
            ssm_dim_stride,
            ssm_dstate_stride,
            cache_indices_stride,
            null_block_id,
            block_size,
            delta_softplus=bool(delta_softplus),
            HAS_D=has_D,
            HAS_Z=has_z,
            HAS_DELTA_BIAS=has_delta_bias,
            IS_VARLEN=varlen,
            HAS_CACHE_INDICES=has_cache_indices,
            CACHE_ENABLED=True,
            BLOCK_DSTATE=BLOCK_DSTATE,
            num_warps=4,
        )
    else:
        _selective_scan_fwd_fast_kernel[grid](
            u,
            delta,
            A,
            B,
            C,
            D_ if has_D else u,
            z_ if has_z else u,
            delta_bias_ if has_delta_bias else u,
            out,
            out_z,
            ssm_states,
            query_start_loc if varlen else u,
            cache_indices if has_cache_indices else u,
            has_initial_state,
            batch_size,
            dim,
            total_seqlen,
            dstate,
            n_groups,
            dim_ngroups_ratio,
            u_batch_stride,
            u_d_stride,
            delta_batch_stride,
            delta_d_stride,
            A.stride(0),
            A.stride(1),
            B_batch_stride,
            B_group_stride,
            B_dstate_stride,
            C_batch_stride,
            C_group_stride,
            C_dstate_stride,
            z_batch_stride,
            z_d_stride,
            out_batch_stride,
            out_d_stride,
            out_z_batch_stride,
            out_z_d_stride,
            ssm_batch_stride,
            ssm_dim_stride,
            ssm_dstate_stride,
            cache_indices_stride,
            null_block_id,
            delta_softplus=bool(delta_softplus),
            HAS_D=has_D,
            HAS_Z=has_z,
            HAS_DELTA_BIAS=has_delta_bias,
            IS_VARLEN=varlen,
            HAS_CACHE_INDICES=has_cache_indices,
            BLOCK_DSTATE=BLOCK_DSTATE,
            BLOCK_T=128,
            num_warps=2,
        )
    return None


__all__ = ["selective_scan_fwd"]
