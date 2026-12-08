# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
"""Host conventions shared by the generic and Ascend KDA verify kernels."""

from functools import wraps
from typing import Optional

import torch
import triton
import triton.language as tl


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
        fits = (begin >= 0) & (end <= total) & (end >= begin) & (end - begin <= window)
        valid &= tl.min(fits.to(tl.int32), 0)
    tl.store(valid_ptr, valid)


def make_kda_verify(launch):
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
    if batch:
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
    if total_tokens == 0:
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
