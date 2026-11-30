# SPDX-License-Identifier: Apache-2.0
"""Ascend backend for vLLM ``ple_conv``.

Same host contract as the MetaX / Mthreads vendors. SiLU(conv) is written into
``residual``. A non-None ``outer_residual`` adds both residuals in the same
launch. Decode updates the cache in the main kernel; prefill and spec write
it back afterwards.

Ascend has no programmatic dependent launch, so the kernels never reference
``gdc_wait`` / ``gdc_launch_dependents``. Eager SiLU on Ascend keeps the
sigmoid multiply in fp32 after materializing conv to the activation dtype,
and the kernel follows that.

Tap selection uses dual-load + ``tl.where`` (MetaX style) so Ascend does not
take a dynamic scalar branch on the dilation index. Prefill / spec writeback
follows the Moore Threads split (linear writeback / small-batch
``spec_shift``) once the window is contiguous. Small contiguous spec batches
fuse the output and window shift into one launch. Long single-request
prefill (K=4, dilation=3, contiguous window) uses an ACL elementwise path:
FlagTree Triton dual-load gathers are much slower than ``cat(state, inputs)``
slice taps on 910B4. FlagTree Ascend 3.5.1 cannot yet stage the weight tile
through ``tle.dsa`` for this op (no tensor ``__setitem__``, ``extract_slice``
fails MLIR), so decode / short prefill / multi-req keep the baseline Triton
path.
"""

from __future__ import annotations

from typing import Literal

import torch
import triton
import triton.language as tl

NULL_BLOCK_ID = 0


@triton.jit(do_not_specialize=["num_reqs", "bs_iters", "has_token_map"])
def _ple_conv_kernel_baseline(
    x_ptr,
    state_ptr,
    w_ptr,
    residual_ptr,
    outer_residual_ptr,
    state_idx_ptr,
    qsl_ptr,
    num_acc_ptr,
    has_init_ptr,
    token_idx_ptr,
    has_token_map,
    num_reqs,
    bs_iters,
    state_idx_stride,
    state_bs,
    state_ws,
    state_cs,
    C: tl.constexpr,
    BLOCK_C: tl.constexpr,
    STATE_LEN: tl.constexpr,
    DILATION: tl.constexpr,
    KERNEL_SIZE: tl.constexpr,
    KERNEL_SIZE_SMEM: tl.constexpr,
    SPEC_QUERY_LEN: tl.constexpr,
    MODE: tl.constexpr,
    HAS_INIT: tl.constexpr,
    NULL_STATE_ID: tl.constexpr,
    FUSE_RESIDUAL: tl.constexpr,
    WRITE_TAIL: tl.constexpr,
):
    t = tl.program_id(0)
    pid_c = tl.program_id(1)
    c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    c_mask = c_offs < C

    output_t = tl.load(token_idx_ptr + t, mask=has_token_map, other=t).to(tl.int64)

    if MODE == "decode":
        r = t
        q_start = t
        j = tl.full([], 0, tl.int32)
        slot_off = tl.full([], 0, tl.int32)
        in_range = True
    else:
        lo = tl.full([], 1, tl.int32)
        hi = tl.full([], num_reqs + 1, tl.int32)
        for _ in range(bs_iters):
            mid = (lo + hi) // 2
            qmid = tl.load(qsl_ptr + mid, mask=mid <= num_reqs, other=0)
            pred = qmid <= t
            lo = tl.where(pred, mid + 1, lo)
            hi = tl.where(pred, hi, mid)
        r = tl.minimum(lo - 1, num_reqs - 1)
        q_start = tl.load(qsl_ptr + r)
        j = (t - q_start).to(tl.int32)
        total_real = tl.load(qsl_ptr + num_reqs)
        in_range = t < total_real
        if MODE == "spec":
            num_acc = tl.load(num_acc_ptr + r)
            slot_off = tl.minimum(tl.maximum(num_acc - 1, 0), SPEC_QUERY_LEN - 1).to(
                tl.int32
            )
        else:
            slot_off = tl.full([], 0, tl.int32)

    sid = tl.load(state_idx_ptr + r * state_idx_stride).to(tl.int64)
    state_ok = sid != NULL_STATE_ID
    sid_safe = tl.where(state_ok, sid, 0)
    if HAS_INIT:
        has_init = tl.load(has_init_ptr + r, mask=state_ok, other=0) != 0
    else:
        has_init = state_ok
    if MODE == "spec":
        read_state = state_ok
        out_ok = in_range
    else:
        read_state = state_ok & has_init
        out_ok = in_range & state_ok

    base_state = state_ptr + sid_safe * state_bs
    acc = tl.zeros([BLOCK_C], tl.float32)
    for k in tl.static_range(0, KERNEL_SIZE):
        h = j + DILATION * k
        from_state = h <= STATE_LEN - 1
        state_tap = tl.load(
            base_state + (h + slot_off) * state_ws + c_offs * state_cs,
            mask=c_mask & read_state & from_state,
            other=0.0,
        )
        input_t = q_start + h - STATE_LEN
        input_t = tl.load(
            token_idx_ptr + input_t,
            mask=has_token_map & out_ok & (~from_state),
            other=input_t,
        ).to(tl.int64)
        input_tap = tl.load(
            x_ptr + input_t * C + c_offs,
            mask=c_mask & out_ok & (~from_state),
            other=0.0,
        )
        tap = tl.where(from_state, state_tap, input_tap).to(tl.float32)
        weight = tl.load(
            w_ptr + c_offs * KERNEL_SIZE + k,
            mask=c_mask,
            other=0.0,
        ).to(tl.float32)
        acc += weight * tap

    # F.conv1d materializes its output dtype before SiLU. Ascend eager SiLU
    # keeps the sigmoid multiply in fp32 (unlike MUSA), so do the same here.
    conv = acc.to(residual_ptr.dtype.element_ty).to(tl.float32)
    y = conv * tl.sigmoid(conv)
    conv_output = tl.where(out_ok, y, 0.0).to(residual_ptr.dtype.element_ty)
    ple_output = conv_output
    if FUSE_RESIDUAL:
        residual = tl.load(
            residual_ptr + output_t * C + c_offs,
            mask=c_mask,
            other=0.0,
        )
        # Round (residual + silu) through GM so Ascend cannot CSE the cast
        # into a single fp32 triple-add (that drifts past the 2-ulp bar).
        ple_mid = (residual + conv_output).to(residual_ptr.dtype.element_ty)
        tl.store(
            residual_ptr + output_t * C + c_offs,
            ple_mid,
            mask=c_mask,
        )
        ple_mid = tl.load(
            residual_ptr + output_t * C + c_offs,
            mask=c_mask,
            other=0.0,
        )
        outer_residual = tl.load(
            outer_residual_ptr + output_t * C + c_offs,
            mask=c_mask,
            other=0.0,
        )
        ple_output = (outer_residual + ple_mid).to(residual_ptr.dtype.element_ty)
    tl.store(
        residual_ptr + output_t * C + c_offs,
        ple_output,
        mask=c_mask,
    )

    if WRITE_TAIL:
        q_end = tl.load(qsl_ptr + r + 1)
        qlen = (q_end - q_start).to(tl.int32)
        col = j - (qlen - STATE_LEN)
        in_tail = (col >= 0) & (col < STATE_LEN) & state_ok
        col_safe = tl.maximum(col, 0)
        tail = tl.load(
            x_ptr + output_t * C + c_offs,
            mask=c_mask & in_tail,
            other=0.0,
        )
        tl.store(
            base_state + col_safe * state_ws + c_offs * state_cs,
            tail,
            mask=c_mask & in_tail,
        )

    if MODE == "decode":
        decode_input = tl.load(
            x_ptr + output_t * C + c_offs,
            mask=c_mask & state_ok,
            other=0.0,
        )
        for i in tl.static_range(0, STATE_LEN):
            if i < STATE_LEN - 1:
                next_state = tl.load(
                    base_state + (i + 1) * state_ws + c_offs * state_cs,
                    mask=c_mask & state_ok & has_init,
                    other=0.0,
                )
            else:
                next_state = decode_input
            tl.store(
                base_state + i * state_ws + c_offs * state_cs,
                next_state,
                mask=c_mask & state_ok,
            )


@triton.jit
def _ple_conv_spec_fused_kernel_baseline(
    x_ptr,
    state_ptr,
    w_ptr,
    residual_ptr,
    outer_residual_ptr,
    state_idx_ptr,
    qsl_ptr,
    num_acc_ptr,
    token_idx_ptr,
    has_token_map: tl.constexpr,
    state_idx_stride,
    state_bs,
    C: tl.constexpr,
    BLOCK_C: tl.constexpr,
    STATE_LEN: tl.constexpr,
    DILATION: tl.constexpr,
    KERNEL_SIZE: tl.constexpr,
    KERNEL_SIZE_SMEM: tl.constexpr,
    SPEC_QUERY_LEN: tl.constexpr,
    STATE_WIDTH: tl.constexpr,
    STATE_WIDTH_P2: tl.constexpr,
    NULL_STATE_ID: tl.constexpr,
    FUSE_RESIDUAL: tl.constexpr,
):
    r = tl.program_id(0)
    pid_c = tl.program_id(1)
    c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    c_mask = c_offs < C

    sid = tl.load(state_idx_ptr + r * state_idx_stride).to(tl.int64)
    state_ok = sid != NULL_STATE_ID
    sid_safe = tl.where(state_ok, sid, 0)
    base_state = state_ptr + sid_safe * state_bs
    q_start = tl.load(qsl_ptr + r)
    q_end = tl.load(qsl_ptr + r + 1)
    qlen = (q_end - q_start).to(tl.int32)
    num_acc = tl.load(num_acc_ptr + r)
    slot_off = tl.minimum(tl.maximum(num_acc - 1, 0), SPEC_QUERY_LEN - 1).to(tl.int32)
    read_state = state_ok

    for j in tl.static_range(0, SPEC_QUERY_LEN):
        in_range = j < qlen
        t = q_start + j
        output_t = tl.load(
            token_idx_ptr + t, mask=has_token_map & in_range, other=t
        ).to(tl.int64)
        out_ok = in_range
        acc = tl.zeros([BLOCK_C], tl.float32)
        for k in tl.static_range(0, KERNEL_SIZE):
            h = j + DILATION * k
            from_state = h <= STATE_LEN - 1
            # j/k/dilation/state_len are constexpr, so this branch folds.
            if from_state:
                tap = tl.load(
                    base_state + c_offs * STATE_WIDTH + (h + slot_off),
                    mask=c_mask & read_state,
                    other=0.0,
                ).to(tl.float32)
            else:
                input_t = q_start + h - STATE_LEN
                input_t = tl.load(
                    token_idx_ptr + input_t,
                    mask=has_token_map & out_ok,
                    other=input_t,
                ).to(tl.int64)
                tap = tl.load(
                    x_ptr + input_t * C + c_offs,
                    mask=c_mask & out_ok,
                    other=0.0,
                ).to(tl.float32)
            weight = tl.load(
                w_ptr + c_offs * KERNEL_SIZE + k,
                mask=c_mask,
                other=0.0,
            ).to(tl.float32)
            acc += weight * tap
        conv = acc.to(residual_ptr.dtype.element_ty).to(tl.float32)
        y = conv * tl.sigmoid(conv)
        conv_output = tl.where(out_ok, y, 0.0).to(residual_ptr.dtype.element_ty)
        ple_output = conv_output
        if FUSE_RESIDUAL:
            residual = tl.load(
                residual_ptr + output_t * C + c_offs,
                mask=c_mask,
                other=0.0,
            )
            ple_mid = (residual + conv_output).to(residual_ptr.dtype.element_ty)
            tl.store(
                residual_ptr + output_t * C + c_offs,
                ple_mid,
                mask=c_mask,
            )
            ple_mid = tl.load(
                residual_ptr + output_t * C + c_offs,
                mask=c_mask,
                other=0.0,
            )
            outer_residual = tl.load(
                outer_residual_ptr + output_t * C + c_offs,
                mask=c_mask,
                other=0.0,
            )
            ple_output = (outer_residual + ple_mid).to(residual_ptr.dtype.element_ty)
        tl.store(
            residual_ptr + output_t * C + c_offs,
            ple_output,
            mask=c_mask & out_ok,
        )

    w_offs = tl.arange(0, STATE_WIDTH_P2)
    w_live = w_offs < STATE_WIDTH
    do_write = w_offs < STATE_LEN + qlen - 1
    m = 1 + w_offs
    from_state = m <= STATE_LEN - 1
    src_col = tl.minimum(slot_off + m, STATE_WIDTH - 1)
    window = tl.load(
        base_state + c_offs[:, None] * STATE_WIDTH + src_col[None, :],
        mask=from_state[None, :] & state_ok & c_mask[:, None],
        other=0.0,
    )
    input_t = q_start + m - STATE_LEN
    input_t = tl.load(
        token_idx_ptr + input_t,
        mask=has_token_map & w_live & (~from_state) & do_write,
        other=input_t,
    ).to(tl.int64)
    chunk = tl.load(
        x_ptr + input_t[None, :] * C + c_offs[:, None],
        mask=(~from_state & do_write)[None, :] & state_ok & c_mask[:, None],
        other=0.0,
    )
    value = tl.where(from_state[None, :], window, chunk)
    tl.debug_barrier()
    tl.store(
        base_state + c_offs[:, None] * STATE_WIDTH + w_offs[None, :],
        value,
        mask=w_live[None, :] & do_write[None, :] & state_ok & c_mask[:, None],
    )


@triton.jit
def _ple_conv_writeback_linear_kernel(
    x_ptr,
    state_ptr,
    out_ptr,
    state_idx_ptr,
    qsl_ptr,
    num_acc_ptr,
    has_init_ptr,
    token_idx_ptr,
    has_token_map: tl.constexpr,
    state_idx_stride,
    state_bs,
    out_bs,
    C: tl.constexpr,
    BLOCK: tl.constexpr,
    STATE_LEN: tl.constexpr,
    SPEC_QUERY_LEN: tl.constexpr,
    STATE_WIDTH: tl.constexpr,
    MODE: tl.constexpr,
    HAS_INIT: tl.constexpr,
    NULL_STATE_ID: tl.constexpr,
    READ_STATE: tl.constexpr,
):
    r = tl.program_id(0)
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    width = STATE_WIDTH
    in_slot = offs < C * width
    channel = offs // width
    w = offs - channel * width

    sid = tl.load(state_idx_ptr + r * state_idx_stride).to(tl.int64)
    state_ok = sid != NULL_STATE_ID
    sid_safe = tl.where(state_ok, sid, 0)
    q_start = tl.load(qsl_ptr + r)
    q_end = tl.load(qsl_ptr + r + 1)
    qlen = (q_end - q_start).to(tl.int32)
    if MODE == "spec":
        num_acc = tl.load(num_acc_ptr + r)
        slot_off = tl.minimum(tl.maximum(num_acc - 1, 0), SPEC_QUERY_LEN - 1).to(
            tl.int32
        )
        shift = 1
        do_write = w < STATE_LEN + qlen - 1
        alive = state_ok
    else:
        slot_off = tl.full([], 0, tl.int32)
        shift = qlen
        do_write = w < STATE_LEN
        alive = state_ok & (qlen > 0)
    has_init = tl.load(has_init_ptr + r) != 0 if HAS_INIT else True
    src_ok = state_ok if MODE == "spec" else state_ok & has_init
    m = shift + w
    from_state = m <= STATE_LEN - 1
    if READ_STATE:
        state_index = tl.minimum(slot_off + m, width - 1)
        state_value = tl.load(
            state_ptr + sid_safe * state_bs + channel * width + state_index,
            mask=in_slot & src_ok & do_write & from_state & alive,
            other=0.0,
        )
    input_t = q_start + m - STATE_LEN
    if has_token_map:
        input_t = tl.load(
            token_idx_ptr + input_t,
            mask=in_slot & do_write & (~from_state) & alive,
            other=input_t,
        ).to(tl.int64)
    input_value = tl.load(
        x_ptr + input_t * C + channel,
        mask=in_slot & do_write & (~from_state) & alive,
        other=0.0,
    )
    if READ_STATE:
        value = tl.where(from_state, state_value, input_value)
    else:
        value = input_value
    tl.store(
        out_ptr + sid_safe * out_bs + channel * width + w,
        value,
        mask=in_slot & do_write & alive,
    )


@triton.jit
def _ple_conv_spec_shift_kernel(
    x_ptr,
    state_ptr,
    state_idx_ptr,
    qsl_ptr,
    num_acc_ptr,
    token_idx_ptr,
    has_token_map: tl.constexpr,
    state_idx_stride,
    state_bs,
    C: tl.constexpr,
    BLOCK: tl.constexpr,
    STATE_LEN: tl.constexpr,
    SPEC_QUERY_LEN: tl.constexpr,
    STATE_WIDTH: tl.constexpr,
    NULL_STATE_ID: tl.constexpr,
):
    r = tl.program_id(0)
    c_offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    c_mask = c_offs < C
    sid = tl.load(state_idx_ptr + r * state_idx_stride).to(tl.int64)
    alive = sid != NULL_STATE_ID
    q_start = tl.load(qsl_ptr + r)
    q_end = tl.load(qsl_ptr + r + 1)
    qlen = (q_end - q_start).to(tl.int32)
    num_acc = tl.load(num_acc_ptr + r)
    slot_off = tl.minimum(tl.maximum(num_acc - 1, 0), SPEC_QUERY_LEN - 1).to(tl.int32)
    base = state_ptr + sid * state_bs
    for w in tl.static_range(STATE_WIDTH):
        m = 1 + w
        do_write = alive & (w < STATE_LEN + qlen - 1)
        if m <= STATE_LEN - 1:
            state_index = tl.minimum(slot_off + m, STATE_WIDTH - 1)
            value = tl.load(
                base + c_offs * STATE_WIDTH + state_index,
                mask=c_mask & do_write,
                other=0.0,
            )
        else:
            input_t = q_start + m - STATE_LEN
            if has_token_map:
                input_t = tl.load(
                    token_idx_ptr + input_t,
                    mask=do_write,
                    other=input_t,
                ).to(tl.int64)
            value = tl.load(
                x_ptr + input_t * C + c_offs,
                mask=c_mask & do_write,
                other=0.0,
            )
        tl.store(
            base + c_offs * STATE_WIDTH + w,
            value,
            mask=c_mask & do_write,
        )


@triton.jit(do_not_specialize=["has_token_map"])
def _ple_conv_writeback_kernel(
    x_ptr,
    state_ptr,
    state_idx_ptr,
    qsl_ptr,
    num_acc_ptr,
    has_init_ptr,
    token_idx_ptr,
    has_token_map,
    state_idx_stride,
    state_bs,
    state_ws,
    state_cs,
    C: tl.constexpr,
    BLOCK_C: tl.constexpr,
    STATE_LEN: tl.constexpr,
    SPEC_QUERY_LEN: tl.constexpr,
    STATE_WIDTH: tl.constexpr,
    MODE: tl.constexpr,
    HAS_INIT: tl.constexpr,
    NULL_STATE_ID: tl.constexpr,
):
    r = tl.program_id(0)
    pid_c = tl.program_id(1)
    c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    c_mask = c_offs < C

    sid = tl.load(state_idx_ptr + r * state_idx_stride).to(tl.int64)
    state_ok = sid != NULL_STATE_ID
    if not state_ok:
        return

    q_start = tl.load(qsl_ptr + r)
    q_end = tl.load(qsl_ptr + r + 1)
    qlen = (q_end - q_start).to(tl.int32)
    if MODE == "spec":
        num_acc = tl.load(num_acc_ptr + r)
        slot_off = tl.minimum(tl.maximum(num_acc - 1, 0), SPEC_QUERY_LEN - 1).to(
            tl.int32
        )
        shift = 1
    else:
        slot_off = tl.full([], 0, tl.int32)
        shift = qlen
        if qlen <= 0:
            return

    has_init = tl.load(has_init_ptr + r) != 0 if HAS_INIT else True
    src_ok = state_ok if MODE == "spec" else state_ok & has_init

    WRITE_W: tl.constexpr = STATE_WIDTH if MODE == "spec" else STATE_LEN
    base_state = state_ptr + sid * state_bs
    for i in tl.static_range(0, WRITE_W):
        m = shift + i
        from_state = m <= STATE_LEN - 1
        do_write = i < STATE_LEN + qlen - 1 if MODE == "spec" else True
        state_value = tl.load(
            base_state + (slot_off + m) * state_ws + c_offs * state_cs,
            mask=c_mask & from_state & src_ok,
            other=0.0,
        )
        input_t = q_start + m - STATE_LEN
        input_t = tl.load(
            token_idx_ptr + input_t,
            mask=has_token_map & (~from_state) & do_write,
            other=input_t,
        ).to(tl.int64)
        input_value = tl.load(
            x_ptr + input_t * C + c_offs,
            mask=c_mask & (~from_state) & do_write,
            other=0.0,
        )
        value = tl.where(from_state, state_value, input_value)
        tl.store(
            base_state + i * state_ws + c_offs * state_cs,
            value,
            mask=c_mask & do_write,
        )


def _ple_conv_prefill_torch_single(
    inputs: torch.Tensor,
    residual: torch.Tensor,
    conv_state: torch.Tensor,
    conv_weights: torch.Tensor,
    state_indices: torch.Tensor,
    outer_residual: torch.Tensor | None,
    has_initial_states: torch.Tensor | None,
    *,
    state_len: int,
    dilation: int,
) -> None:
    """Single-request long prefill via ACL elementwise (K=4, dilation=3)."""
    T, C = inputs.shape
    # Slot 0 is the null id; gather through index 0 is safe under the alive mask.
    sid = state_indices.to(dtype=torch.int64).clamp(min=0)
    # state[sid] -> [1, C, L] then squeeze to [L, C] for token-major taps.
    st = (
        conv_state.index_select(0, sid)
        .permute(0, 2, 1)
        .contiguous()
        .reshape(state_len, C)
    )
    if has_initial_states is not None:
        st = st * has_initial_states.to(dtype=st.dtype).reshape(1, 1)
    cat = torch.cat([st, inputs], dim=0)
    acc = cat[0:T].to(torch.float32) * conv_weights[:, 0].to(torch.float32)
    for k in range(1, 4):
        acc = acc + cat[dilation * k : dilation * k + T].to(torch.float32) * (
            conv_weights[:, k].to(torch.float32)
        )
    conv = acc.to(residual.dtype).to(torch.float32)
    y = (conv * torch.sigmoid(conv)).to(residual.dtype)
    alive = (state_indices != NULL_BLOCK_ID).to(dtype=residual.dtype).reshape(1, 1)
    y = y * alive
    if outer_residual is not None:
        residual.copy_((residual + y).to(residual.dtype))
        residual.copy_((outer_residual + residual).to(residual.dtype))
    else:
        residual.copy_(y)
    # Null-safe writeback: index 0 may be the null id, so keep the previous
    # row when the slot is dead instead of scraping it with zeros.
    if T >= state_len:
        new_state = inputs[T - state_len : T].transpose(0, 1).unsqueeze(0)
        old_state = conv_state.index_select(0, sid)
        alive3 = alive.reshape(1, 1, 1)
        conv_state.index_copy_(
            0, sid, torch.where(alive3 > 0, new_state, old_state)
        )


def ple_conv(
    inputs: torch.Tensor,
    residual: torch.Tensor,
    conv_state: torch.Tensor,
    conv_weights: torch.Tensor,
    state_indices: torch.Tensor,
    outer_residual: torch.Tensor | None,
    *,
    mode: Literal["decode", "spec", "prefill"],
    dilation: int,
    query_start_loc: torch.Tensor | None = None,
    num_accepted_tokens: torch.Tensor | None = None,
    has_initial_states: torch.Tensor | None = None,
    spec_query_len: int = 1,
    token_indices: torch.Tensor | None = None,
) -> None:
    """Update state and write activated convolution into residual.
    A non-None outer_residual enables both fused residual additions.
    """
    kernel_spec_query_len = spec_query_len if mode == "spec" else 1
    T, C = inputs.shape
    K = conv_weights.shape[1]
    kernel_size_smem = max(triton.next_power_of_2(K), 16)
    state_len = (K - 1) * dilation
    state_width = state_len + kernel_spec_query_len - 1
    state_width_p2 = max(triton.next_power_of_2(state_width), 16)
    if token_indices is not None:
        T = token_indices.numel()
    if conv_state.shape[1] != C or conv_state.shape[2] < state_width:
        raise ValueError(
            "conv_state must have shape [slots, channels, window], with "
            f"channels={C} and window >= {state_width}"
        )
    state_bs, state_cs, state_ws = conv_state.stride()

    if mode == "decode":
        num_reqs = T
        binary_search_iters = 1
        has_initial_states_arg = has_initial_states is not None
    elif mode == "spec":
        if query_start_loc is None or num_accepted_tokens is None:
            raise ValueError(
                "query_start_loc and num_accepted_tokens are required for spec decode"
            )
        num_reqs = state_indices.numel()
        binary_search_iters = max(num_reqs, 1).bit_length()
        has_initial_states_arg = False
    elif mode == "prefill":
        if query_start_loc is None or has_initial_states is None:
            raise ValueError(
                "query_start_loc and has_initial_states are required for prefill"
            )
        num_reqs = state_indices.numel()
        binary_search_iters = max(num_reqs, 1).bit_length()
        has_initial_states_arg = True
    else:
        raise ValueError(f"Unsupported short-conv mode: {mode}")

    # 910B4 tiles. Prefer fewer, wider channel blocks: FlagTree launch
    # overhead dominates when the grid is large. Ascend also caps the
    # product of grid dims at 65535 (T=1024 needs BLOCK_C >= 256 without
    # BLOCK_T). Long prefill uses BLOCK_T to cut the token grid.
    if mode == "decode":
        # One wide channel tile keeps the tiny [1, 512] grid at 1 program;
        # [64, 2048] still wants a few channel blocks for AI-core occupancy.
        if C <= 512:
            block_c, num_warps = 512, 1
        else:
            block_c, num_warps = 512, 2
    elif mode == "spec":
        block_c, num_warps = 256, 2
    elif T < 128:
        block_c, num_warps = 512, 2
    else:
        block_c, num_warps = 1024, 2

    state_idx_stride = state_indices.stride(0)
    contiguous_window = state_ws == 1 and state_cs == state_width
    write_tail = (
        contiguous_window
        and mode == "prefill"
        and num_reqs == 1
        and state_len <= T < 128
    )
    dummy = inputs
    fuse_spec = (
        mode == "spec"
        and contiguous_window
        and num_reqs <= 16
        and kernel_spec_query_len <= 8
        and token_indices is None
        and T == num_reqs * kernel_spec_query_len
    )
    if fuse_spec:
        _ple_conv_spec_fused_kernel_baseline[(num_reqs, triton.cdiv(C, block_c))](
            inputs,
            conv_state,
            conv_weights,
            residual,
            outer_residual if outer_residual is not None else dummy,
            state_indices,
            query_start_loc,
            num_accepted_tokens,
            token_indices if token_indices is not None else state_indices,
            token_indices is not None,
            state_idx_stride,
            state_bs,
            C=C,
            BLOCK_C=block_c,
            STATE_LEN=state_len,
            DILATION=dilation,
            KERNEL_SIZE=K,
            KERNEL_SIZE_SMEM=kernel_size_smem,
            SPEC_QUERY_LEN=kernel_spec_query_len,
            STATE_WIDTH=state_width,
            STATE_WIDTH_P2=state_width_p2,
            NULL_STATE_ID=NULL_BLOCK_ID,
            FUSE_RESIDUAL=outer_residual is not None,
            num_warps=num_warps,
        )
        return

    # Long single-request prefill: FlagTree Triton dual-load gathers are an
    # order of magnitude slower than ACL elementwise on 910B4, so the whole
    # request runs through a slice-based torch path (cat(state, inputs) +
    # dilated taps + SiLU) and a null-safe window writeback.
    torch_prefill = (
        mode == "prefill"
        and T >= 128
        and num_reqs == 1
        and token_indices is None
        and query_start_loc is not None
        and contiguous_window
        and K == 4
        and dilation == 3
    )
    if torch_prefill:
        _ple_conv_prefill_torch_single(
            inputs,
            residual,
            conv_state,
            conv_weights,
            state_indices,
            outer_residual,
            has_initial_states,
            state_len=state_len,
            dilation=dilation,
        )
        return

    if mode == "prefill" and T >= 128:
        while T * triton.cdiv(C, block_c) > 65535 and block_c < C:
            block_c = min(block_c * 2, C)
    _ple_conv_kernel_baseline[(T, triton.cdiv(C, block_c))](
        inputs,
        conv_state,
        conv_weights,
        residual,
        outer_residual if outer_residual is not None else dummy,
        state_indices,
        query_start_loc if query_start_loc is not None else dummy,
        num_accepted_tokens if num_accepted_tokens is not None else dummy,
        has_initial_states if has_initial_states is not None else dummy,
        token_indices if token_indices is not None else state_indices,
        token_indices is not None,
        num_reqs,
        binary_search_iters,
        state_idx_stride,
        state_bs,
        state_ws,
        state_cs,
        C=C,
        BLOCK_C=block_c,
        STATE_LEN=state_len,
        DILATION=dilation,
        KERNEL_SIZE=K,
        KERNEL_SIZE_SMEM=kernel_size_smem,
        SPEC_QUERY_LEN=kernel_spec_query_len,
        MODE=mode,
        HAS_INIT=has_initial_states_arg,
        FUSE_RESIDUAL=outer_residual is not None,
        NULL_STATE_ID=NULL_BLOCK_ID,
        WRITE_TAIL=write_tail,
        num_warps=num_warps,
    )

    if mode != "decode" and not write_tail:
        if contiguous_window and mode == "prefill" and num_reqs == 1 and T >= state_len:
            _ple_conv_writeback_linear_kernel[
                (num_reqs, triton.cdiv(C * state_width, 256))
            ](
                inputs,
                conv_state,
                conv_state,
                state_indices,
                query_start_loc if query_start_loc is not None else dummy,
                num_accepted_tokens if num_accepted_tokens is not None else dummy,
                has_initial_states if has_initial_states is not None else dummy,
                token_indices if token_indices is not None else state_indices,
                token_indices is not None,
                state_idx_stride,
                state_bs,
                state_bs,
                C=C,
                BLOCK=256,
                STATE_LEN=state_len,
                SPEC_QUERY_LEN=kernel_spec_query_len,
                STATE_WIDTH=state_width,
                MODE=mode,
                HAS_INIT=has_initial_states_arg,
                NULL_STATE_ID=NULL_BLOCK_ID,
                READ_STATE=False,
                num_warps=4,
            )
        elif contiguous_window and mode == "spec" and num_reqs <= 16:
            _ple_conv_spec_shift_kernel[(num_reqs, triton.cdiv(C, 256))](
                inputs,
                conv_state,
                state_indices,
                query_start_loc if query_start_loc is not None else dummy,
                num_accepted_tokens if num_accepted_tokens is not None else dummy,
                token_indices if token_indices is not None else state_indices,
                token_indices is not None,
                state_idx_stride,
                state_bs,
                C=C,
                BLOCK=256,
                STATE_LEN=state_len,
                SPEC_QUERY_LEN=kernel_spec_query_len,
                STATE_WIDTH=state_width,
                NULL_STATE_ID=NULL_BLOCK_ID,
                num_warps=4,
            )
        elif contiguous_window and mode == "spec":
            read_state = conv_state.clone()
            _ple_conv_writeback_linear_kernel[
                (num_reqs, triton.cdiv(C * state_width, 256))
            ](
                inputs,
                read_state,
                conv_state,
                state_indices,
                query_start_loc if query_start_loc is not None else dummy,
                num_accepted_tokens if num_accepted_tokens is not None else dummy,
                has_initial_states if has_initial_states is not None else dummy,
                token_indices if token_indices is not None else state_indices,
                token_indices is not None,
                state_idx_stride,
                read_state.stride(0),
                state_bs,
                C=C,
                BLOCK=256,
                STATE_LEN=state_len,
                SPEC_QUERY_LEN=kernel_spec_query_len,
                STATE_WIDTH=state_width,
                MODE=mode,
                HAS_INIT=has_initial_states_arg,
                NULL_STATE_ID=NULL_BLOCK_ID,
                READ_STATE=True,
                num_warps=4,
            )
        else:
            _ple_conv_writeback_kernel[(num_reqs, triton.cdiv(C, block_c))](
                inputs,
                conv_state,
                state_indices,
                query_start_loc if query_start_loc is not None else dummy,
                num_accepted_tokens if num_accepted_tokens is not None else dummy,
                has_initial_states if has_initial_states is not None else dummy,
                token_indices if token_indices is not None else state_indices,
                token_indices is not None,
                state_idx_stride,
                state_bs,
                state_ws,
                state_cs,
                C=C,
                BLOCK_C=block_c,
                STATE_LEN=state_len,
                SPEC_QUERY_LEN=kernel_spec_query_len,
                STATE_WIDTH=state_width,
                MODE=mode,
                HAS_INIT=has_initial_states_arg,
                NULL_STATE_ID=NULL_BLOCK_ID,
                num_warps=num_warps,
            )


__all__ = ["NULL_BLOCK_ID", "ple_conv"]
