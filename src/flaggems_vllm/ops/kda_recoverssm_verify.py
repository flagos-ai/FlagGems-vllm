# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
"""KDA RecoverSSM speculative verify, aligned with the vLLM kernel.

Verifies one KDA speculative window per request against its checkpointed SSM
state without modifying the checkpoint, and writes per-token verify records
(the FP32 delta-rule correction ``u_t`` and the raw key/gate pair) for the
post-sampling state commit. Semantics, shapes and strides follow
``vllm.models.kimi_k3.nvidia.ops.recoverssm.kda_recoverssm_verify``.
"""

from functools import wraps
from typing import Optional

import torch
import triton
import triton.language as tl

from flaggems_vllm import runtime
from flaggems_vllm.utils import libentry, libtuner

# Some vendor backends do not implement Triton device assertions reliably.
_DEVICE_WINDOW_ASSERT = runtime.device.vendor_name in ("nvidia", "mthreads")
_DEFERRED_WINDOW_ASSERT = runtime.device.vendor_name == "hygon"
_CHECK_WINDOWS_IN_KERNEL = _DEVICE_WINDOW_ASSERT or _DEFERRED_WINDOW_ASSERT


@triton.jit
def _window_fits(begin, end, total_tokens, window):
    return (
        (begin >= 0) & (end <= total_tokens) & (end >= begin) & (end - begin <= window)
    )


@triton.jit
def _all_windows_fit(starts, batch, stride, total_tokens, window):
    valid = tl.full((), 1, tl.int32)
    for row in range(batch):
        begin = tl.load(starts + row * stride).to(tl.int64)
        end = tl.load(starts + (row + 1) * stride).to(tl.int64)
        valid &= _window_fits(begin, end, total_tokens, window).to(tl.int32)
    return valid


@triton.jit
def _kda_gate(
    raw_g,
    dt_bias,
    A,
    lower_bound,
    USE_LOWER_BOUND: tl.constexpr,
):
    gate_input = raw_g + dt_bias
    if USE_LOWER_BOUND:
        return lower_bound * tl.sigmoid(A * gate_input)
    softplus_gate = tl.where(
        gate_input > 20.0,
        gate_input,
        tl.log(1.0 + tl.exp(gate_input)),
    )
    return -A * softplus_gate


@triton.jit
def _load_kda_token(
    q_ptr,
    k_ptr,
    raw_g_ptr,
    raw_beta_ptr,
    token,
    pid_h,
    offs_k,
    stride_q_token,
    stride_k_token,
    stride_g_token,
    stride_beta_token,
    mask_k,
    mask_beta,
    dt_bias,
    A,
    lower_bound,
    K: tl.constexpr,
    USE_LOWER_BOUND: tl.constexpr,
):
    head_offset = pid_h * K + offs_k
    other = 0.0 if mask_k is not None else None
    q = tl.load(q_ptr + token * stride_q_token + head_offset, mask_k, other).to(
        tl.float32
    )
    k = tl.load(k_ptr + token * stride_k_token + head_offset, mask_k, other).to(
        tl.float32
    )
    raw_g = tl.load(raw_g_ptr + token * stride_g_token + head_offset, mask_k, other).to(
        tl.float32
    )
    raw_beta = tl.load(
        raw_beta_ptr + token * stride_beta_token + pid_h,
        mask_beta,
        0.0 if mask_beta is not None else None,
    ).to(tl.float32)
    q *= tl.rsqrt(tl.sum(q * q) + 1e-6) * (K**-0.5)
    normalized_k = k * tl.rsqrt(tl.sum(k * k) + 1e-6)
    decay = tl.exp(_kda_gate(raw_g, dt_bias, A, lower_bound, USE_LOWER_BOUND))
    prepared = (q, normalized_k, tl.sum(normalized_k * q), decay, tl.sigmoid(raw_beta))
    return prepared, k, raw_g


@triton.jit
def _kda_step(state, q, k, kq, decay, beta, v, last):
    # Project the rank-one update onto q directly. Only a subsequent token
    # needs the full updated [BV, K] state.
    state_k = tl.sum(state * (k * decay)[None, :], axis=1)
    state_q = tl.sum(state * (q * decay)[None, :], axis=1)
    correction = (v - state_k) * beta
    out = state_q + correction * kq
    if not last:
        state = state * decay[None, :] + correction[:, None] * k[None, :]
    return state, correction, out


@triton.jit
def _store_key_gate(kg_ptr, k, raw_g, offs_k, stride_dim, K: tl.constexpr, mask):
    tl.store(kg_ptr + offs_k * stride_dim, k, mask=mask)
    tl.store(kg_ptr + (K + offs_k) * stride_dim, raw_g, mask=mask)


@triton.jit
def _store_kda_result(
    out_ptr, correction_ptr, offs_v, stride_dim, out, correction, mask
):
    tl.store(out_ptr + offs_v, out, mask=mask)
    tl.store(correction_ptr + offs_v * stride_dim, correction, mask=mask)


@triton.jit
def _zero_kda_output(
    out_ptr,
    stride_token,
    bos,
    query_len,
    offs_v,
    V: tl.constexpr,
    SPEC_QUERY_LEN: tl.constexpr,
):
    for t in tl.static_range(SPEC_QUERY_LEN):
        tl.store(
            out_ptr + (bos + t) * stride_token + offs_v,
            0.0,
            mask=(t < query_len) & (offs_v < V),
        )


@triton.jit
def _kda_verify_tile(
    q_ptr,
    k_ptr,
    v_ptr,
    raw_g_ptr,
    raw_beta_ptr,
    A_log_ptr,
    dt_bias_ptr,
    state_ptr,
    correction_cache_ptr,
    kg_cache_ptr,
    out_ptr,
    lower_bound,
    bos,
    query_len,
    state_idx,
    record_row,
    pid_h,
    pid_v,
    stride_q_token,
    stride_k_token,
    stride_v_token,
    stride_g_token,
    stride_beta_token,
    stride_state_block,
    stride_state_head,
    stride_state_v,
    stride_state_k,
    stride_correction_row,
    stride_correction_head,
    stride_correction_pos,
    stride_correction_dim,
    stride_kg_row,
    stride_kg_head,
    stride_kg_pos,
    stride_kg_dim,
    stride_out_token,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    SPEC_QUERY_LEN: tl.constexpr,
    USE_LOWER_BOUND: tl.constexpr,
):
    kg_head = kg_cache_ptr + record_row * stride_kg_row + pid_h * stride_kg_head
    correction_head = (
        correction_cache_ptr
        + record_row * stride_correction_row
        + pid_h * stride_correction_head
    )
    out_head = out_ptr + pid_h * V
    offs_k = tl.arange(0, BK)
    offs_v = pid_v * BV + tl.arange(0, BV)
    if K == BK and V % BV == 0 and SPEC_QUERY_LEN != 2:
        mask_k = None
        mask_v = None
        mask_state = None
    else:
        mask_k = offs_k < K
        mask_v = offs_v < V
        mask_state = mask_v[:, None] & mask_k[None, :]

    state_ptrs = (
        state_ptr
        + state_idx * stride_state_block
        + pid_h * stride_state_head
        + offs_v[:, None] * stride_state_v
        + offs_k[None, :] * stride_state_k
    )
    state = tl.load(
        state_ptrs,
        mask=mask_state,
        other=0.0 if mask_state is not None else None,
    ).to(tl.float32)
    A = tl.exp(tl.load(A_log_ptr + pid_h).to(tl.float32))
    if SPEC_QUERY_LEN == 8:
        dt_bias = tl.load(
            dt_bias_ptr + pid_h * K + offs_k,
            mask=mask_k,
            other=0.0 if mask_k is not None else None,
        ).to(tl.float32)

    for token_offset in tl.static_range(SPEC_QUERY_LEN):
        if token_offset < query_len:
            token = bos + token_offset
            v = tl.load(
                v_ptr + token * stride_v_token + pid_h * V + offs_v,
                mask=mask_v,
                other=0.0 if mask_v is not None else None,
            ).to(tl.float32)
            if SPEC_QUERY_LEN != 8:
                dt_bias = tl.load(
                    dt_bias_ptr + pid_h * K + offs_k,
                    mask=mask_k,
                    other=0.0 if mask_k is not None else None,
                ).to(tl.float32)
            prepared, k, raw_g = _load_kda_token(
                q_ptr,
                k_ptr,
                raw_g_ptr,
                raw_beta_ptr,
                token,
                pid_h,
                offs_k,
                stride_q_token,
                stride_k_token,
                stride_g_token,
                stride_beta_token,
                mask_k,
                None,
                dt_bias,
                A,
                lower_bound,
                K,
                USE_LOWER_BOUND,
            )
            q, normalized_k, kq, decay, beta = prepared
            state, correction, out = _kda_step(
                state,
                q,
                normalized_k,
                kq,
                decay,
                beta,
                v,
                token_offset == SPEC_QUERY_LEN - 1 or token_offset + 1 == query_len,
            )
            _store_kda_result(
                out_head + token * stride_out_token,
                correction_head + token_offset * stride_correction_pos,
                offs_v,
                stride_correction_dim,
                out,
                correction,
                mask_v,
            )
            if pid_v == 0:
                _store_key_gate(
                    kg_head + token_offset * stride_kg_pos,
                    k,
                    raw_g,
                    offs_k,
                    stride_kg_dim,
                    K,
                    mask_k,
                )


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("kda_recoverssm_verify"),
    key=["K", "V", "SPEC_QUERY_LEN", "WORKLOAD_BUCKET"],
)
@triton.jit
def _kda_recoverssm_verify_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    raw_g_ptr,
    raw_beta_ptr,
    A_log_ptr,
    dt_bias_ptr,
    state_ptr,
    correction_cache_ptr,
    kg_cache_ptr,
    out_ptr,
    query_start_loc_ptr,
    state_indices_ptr,
    lower_bound,
    null_block_id,
    stride_q_token,
    stride_k_token,
    stride_v_token,
    stride_g_token,
    stride_beta_token,
    stride_state_block,
    stride_state_head,
    stride_state_v,
    stride_state_k,
    stride_correction_row,
    stride_correction_head,
    stride_correction_pos,
    stride_correction_dim,
    stride_kg_row,
    stride_kg_head,
    stride_kg_pos,
    stride_kg_dim,
    stride_out_token,
    stride_query_start_loc,
    stride_state_indices,
    total_tokens,
    CHECK_WINDOWS: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    SPEC_QUERY_LEN: tl.constexpr,
    RECORDS_BY_BLOCK: tl.constexpr,
    USE_LOWER_BOUND: tl.constexpr,
    WORKLOAD_BUCKET: tl.constexpr,
    window_valid_ptr=None,
):
    pid_v = tl.program_id(0)
    pid_b = tl.program_id(1)
    pid_h = tl.program_id(2)

    bos = tl.load(query_start_loc_ptr + pid_b * stride_query_start_loc).to(tl.int64)
    eos = tl.load(query_start_loc_ptr + (pid_b + 1) * stride_query_start_loc).to(
        tl.int64
    )
    if CHECK_WINDOWS:
        valid = _window_fits(bos, eos, total_tokens, SPEC_QUERY_LEN)
        if window_valid_ptr is not None:
            # One program reports the batch status before any per-request early return.
            if pid_v == 0 and pid_b == 0 and pid_h == 0:
                batch_valid = _all_windows_fit(
                    query_start_loc_ptr,
                    tl.num_programs(1),
                    stride_query_start_loc,
                    total_tokens,
                    SPEC_QUERY_LEN,
                )
                tl.store(window_valid_ptr, batch_valid)
        if not valid:
            if window_valid_ptr is None:
                tl.device_assert(
                    valid,
                    "KDA RecoverSSM request exceeds spec_query_len or token bounds",
                )
            return
    query_len = eos - bos
    state_idx = tl.load(state_indices_ptr + pid_b * stride_state_indices).to(tl.int64)
    record_row = state_idx if RECORDS_BY_BLOCK else pid_b

    if state_idx <= null_block_id:
        offs_v = pid_v * BV + tl.arange(0, BV)
        _zero_kda_output(
            out_ptr + pid_h * V,
            stride_out_token,
            bos,
            query_len,
            offs_v,
            V,
            SPEC_QUERY_LEN,
        )
        return
    _kda_verify_tile(
        q_ptr,
        k_ptr,
        v_ptr,
        raw_g_ptr,
        raw_beta_ptr,
        A_log_ptr,
        dt_bias_ptr,
        state_ptr,
        correction_cache_ptr,
        kg_cache_ptr,
        out_ptr,
        lower_bound,
        bos,
        query_len,
        state_idx,
        record_row,
        pid_h,
        pid_v,
        stride_q_token,
        stride_k_token,
        stride_v_token,
        stride_g_token,
        stride_beta_token,
        stride_state_block,
        stride_state_head,
        stride_state_v,
        stride_state_k,
        stride_correction_row,
        stride_correction_head,
        stride_correction_pos,
        stride_correction_dim,
        stride_kg_row,
        stride_kg_head,
        stride_kg_pos,
        stride_kg_dim,
        stride_out_token,
        K,
        V,
        BK,
        BV,
        SPEC_QUERY_LEN,
        USE_LOWER_BOUND,
    )


def _launch(kernel_args, batch, num_heads, device, **meta):
    grid = lambda cfg: (
        triton.cdiv(meta["V"], cfg["BV"]),
        batch,
        num_heads,
    )  # noqa: E731
    if _DEVICE_WINDOW_ASSERT:
        # Emit the window assertion even with TRITON_DEBUG unset. Enabling
        # unrelated overflow instrumentation here would tax every pointer offset.
        meta.update(debug=True, sanitize_overflow=False)
    window_valid = (
        torch.empty((), device=device, dtype=torch.int32)
        if _DEFERRED_WINDOW_ASSERT
        else None
    )
    _kda_recoverssm_verify_kernel[grid](
        *kernel_args,
        kernel_args[0].size(1),
        CHECK_WINDOWS=_CHECK_WINDOWS_IN_KERNEL,
        window_valid_ptr=window_valid,
        **meta,
    )
    if window_valid is not None:
        torch._assert_async(
            window_valid,
            "KDA RecoverSSM request exceeds spec_query_len or token bounds",
        )


@triton.jit
def _check_query_windows(
    starts, valid_ptr, batch, stride, total, window, BLOCK: tl.constexpr
):
    # Check the actual offsets on each execution, including graph replay.
    valid = tl.full((), 1, tl.int32)
    for chunk in range(tl.cdiv(batch, BLOCK)):
        row = chunk * BLOCK + tl.arange(0, BLOCK)
        begin = tl.load(starts + row * stride, row < batch, other=0).to(tl.int64)
        end = tl.load(starts + (row + 1) * stride, row < batch, other=0).to(tl.int64)
        fits = _window_fits(begin, end, total, window)
        valid &= tl.min(fits.to(tl.int32), 0)
    tl.store(valid_ptr, valid)


def _make_kda_verify(launch, *, checks_windows):
    """Expose the two vLLM host signatures with the same backend launch."""

    def kda_recoverssm_verify(
        q,
        k,
        v,
        raw_g,
        raw_beta,
        A_log,
        dt_bias,
        lower_bound,
        checkpoint_state,
        records,
        query_start_loc,
        state_indices,
        spec_query_len,
        out=None,
    ):
        """Verify a speculative window using a checkpoint without modifying it.

        Pass records to write each request's correction and key/gate to its batch
        row. With the legacy signature, pass correction_cache and kg_cache in
        place of records to write to the physical block in state_indices.
        """
        return _verify(
            launch,
            q,
            k,
            v,
            raw_g,
            raw_beta,
            A_log,
            dt_bias,
            lower_bound,
            checkpoint_state,
            records.correction,
            records.key_gate,
            query_start_loc,
            state_indices,
            spec_query_len,
            out,
            by_block=False,
            checks_windows=checks_windows,
        )

    def verify_block_cache(
        q,
        k,
        v,
        raw_g,
        raw_beta,
        A_log,
        dt_bias,
        lower_bound,
        checkpoint_state,
        correction_cache,
        kg_cache,
        query_start_loc,
        state_indices,
        spec_query_len,
        out=None,
    ):
        return _verify(
            launch,
            q,
            k,
            v,
            raw_g,
            raw_beta,
            A_log,
            dt_bias,
            lower_bound,
            checkpoint_state,
            correction_cache,
            kg_cache,
            query_start_loc,
            state_indices,
            spec_query_len,
            out,
            by_block=True,
            checks_windows=checks_windows,
        )

    @wraps(kda_recoverssm_verify)
    def dispatch(*args, **kwargs):
        # Both native signatures start with the same nine arguments. The next
        # positional argument is either a records object or a correction tensor.
        if (
            "correction_cache" in kwargs
            or "kg_cache" in kwargs
            or (len(args) > 9 and isinstance(args[9], torch.Tensor))
        ):
            return verify_block_cache(*args, **kwargs)
        return kda_recoverssm_verify(*args, **kwargs)

    dispatch.__module__ = launch.__module__
    return dispatch


def _verify(
    launch,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    raw_g: torch.Tensor,
    raw_beta: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    lower_bound: Optional[float],
    checkpoint_state: torch.Tensor,
    correction_cache,
    kg_cache,
    query_start_loc,
    state_indices,
    spec_query_len,
    out,
    *,
    by_block,
    checks_windows,
) -> torch.Tensor:
    if q.ndim != 4 or q.shape[0] != 1:
        raise ValueError("KDA RecoverSSM q must have shape [1, tokens, heads, dim]")
    _, total_tokens, num_heads, key_dim = q.shape
    value_dim = v.shape[-1]
    if k.shape != q.shape or v.shape != (1, total_tokens, num_heads, value_dim):
        raise ValueError("KDA RecoverSSM q, k, and v shapes are incompatible")
    if raw_g.shape != q.shape or raw_beta.shape != (1, total_tokens, num_heads):
        raise ValueError("KDA RecoverSSM gate or beta shape is incompatible")
    if any(tensor.stride()[2:] != (key_dim, 1) for tensor in (q, k, raw_g)):
        raise ValueError("KDA RecoverSSM q, k, and gate heads must be contiguous")
    if v.stride()[2:] != (value_dim, 1) or raw_beta.stride(2) != 1:
        raise ValueError("KDA RecoverSSM v and beta heads must be contiguous")
    if checkpoint_state.shape[1:] != (
        num_heads,
        value_dim,
        key_dim,
    ):
        raise ValueError("KDA RecoverSSM checkpoint shape is incompatible")
    if A_log.shape != (num_heads,) or dt_bias.numel() != num_heads * key_dim:
        raise ValueError("KDA RecoverSSM gate parameters are incompatible")
    if not A_log.is_contiguous() or not dt_bias.is_contiguous():
        raise ValueError("KDA RecoverSSM gate parameters must be contiguous")
    if state_indices.ndim != 1 or query_start_loc.shape != (state_indices.numel() + 1,):
        raise ValueError("KDA RecoverSSM query metadata is incompatible")
    batch = state_indices.numel()
    rows = checkpoint_state.shape[0] if by_block else batch
    for cache, width, dtype in (
        (correction_cache, value_dim, torch.float32),
        (kg_cache, 2 * key_dim, k.dtype),
    ):
        if by_block:
            valid_shape = cache.shape == (rows, num_heads, spec_query_len, width)
        else:
            valid_shape = (
                cache.ndim == 4
                and cache.shape[0] >= rows
                and cache.shape[1] == num_heads
                and cache.shape[2] >= spec_query_len
                and cache.shape[3] == width
            )
        if not valid_shape or cache.dtype != dtype:
            raise ValueError(
                "KDA RecoverSSM record cache shape or dtype is incompatible"
            )
    if total_tokens > batch * spec_query_len:
        raise ValueError(
            "KDA RecoverSSM speculative decode input exceeds its activation capacity"
        )
    if out is None:
        out = torch.empty_like(v)
    if out.shape != v.shape:
        raise ValueError("KDA RecoverSSM output shape is incompatible")
    if out.stride()[2:] != (value_dim, 1):
        raise ValueError("KDA RecoverSSM output heads must be contiguous")
    device = q.device
    if any(
        tensor.device != device
        for tensor in (
            k,
            v,
            raw_g,
            raw_beta,
            A_log,
            dt_bias,
            checkpoint_state,
            correction_cache,
            kg_cache,
            query_start_loc,
            state_indices,
            out,
        )
    ):
        raise ValueError("KDA RecoverSSM inputs must be on the same device")
    # An empty compute grid has no program to validate the offsets.
    has_compute_grid = total_tokens and num_heads and value_dim
    if batch and (not checks_windows or not has_compute_grid):
        valid = torch.empty((), device=device, dtype=torch.int32)
        _check_query_windows[(1,)](
            query_start_loc,
            valid,
            batch,
            query_start_loc.stride(0),
            total_tokens,
            spec_query_len,
            BLOCK=min(1024, triton.next_power_of_2(batch)),
        )
        torch._assert_async(
            valid, "KDA RecoverSSM request exceeds spec_query_len or token bounds"
        )
    if not has_compute_grid:
        return out

    block_k = triton.next_power_of_2(key_dim)
    workload_bucket = triton.next_power_of_2(batch * num_heads)
    gate_lower_bound = lower_bound or 0.0
    use_lower_bound = lower_bound is not None
    strides = (
        q.stride(1),
        k.stride(1),
        v.stride(1),
        raw_g.stride(1),
        raw_beta.stride(1),
        *checkpoint_state.stride(),
        *correction_cache.stride(),
        *kg_cache.stride(),
        out.stride(1),
        query_start_loc.stride(0),
        state_indices.stride(0),
    )
    kernel_args = (
        q,
        k,
        v,
        raw_g,
        raw_beta,
        A_log,
        dt_bias,
        checkpoint_state,
        correction_cache,
        kg_cache,
        out,
        query_start_loc,
        state_indices,
        gate_lower_bound,
        0,  # vLLM reserves checkpoint block 0.
        *strides,
    )
    launch(
        kernel_args,
        batch,
        num_heads,
        device,
        K=key_dim,
        V=value_dim,
        BK=block_k,
        SPEC_QUERY_LEN=spec_query_len,
        RECORDS_BY_BLOCK=by_block,
        USE_LOWER_BOUND=use_lower_bound,
        WORKLOAD_BUCKET=workload_bucket,
    )
    return out


kda_recoverssm_verify = _make_kda_verify(
    _launch, checks_windows=_CHECK_WINDOWS_IN_KERNEL
)
