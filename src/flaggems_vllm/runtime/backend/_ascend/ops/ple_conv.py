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
``spec_shift``) once the window is contiguous. Single-request prefill uses a
2D-tiled SD kernel (channel-contiguous state + ``[K, C]`` weights). Prefill and
spec DS caches go through a persistent SD workspace. Decode on a contiguous DS
cache reads and writes only the active slot.

Decode on SD mirrors MetaX / Mthreads / Hygon TLE weight (and optional state)
staging, but on Ascend via ``tle.dsa.alloc`` / ``insert_slice`` /
``extract_slice`` instead of ``tle.gpu.alloc`` / ``local_ptr`` (tensor
``__setitem__`` and 2D ``dsa.copy`` subviews still fail MLIR on FlagTree
3.5.1). Decode on a contiguous DS cache reads and writes only the active slot
through one linear window tile, so it does not keep an SD twin.
"""

from __future__ import annotations

import logging
import weakref
from typing import Literal

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

try:
    import triton.experimental.tle as tle

    HAS_TLE = hasattr(tle, "dsa") and hasattr(tle.dsa, "alloc")
except (ImportError, AttributeError):
    tle = None
    HAS_TLE = False

NULL_BLOCK_ID = 0

# Persistent [slots, window, channels] twin for DS caches. Ascend Triton is
# ~50x slower on stride-W channel gathers than on channel-contiguous SD, and a
# full DS↔SD round-trip each call blows the KERNEL-mode 0.9 bar. After the first
# sync, the workspace tracks updates from this op; copy-back keeps the caller's
# DS tensor correct. SD views (stride(channel)==1) skip the workspace.
#
# ``id()`` is reused after the owner dies, so each entry keeps a weak reference
# and is reused only for that same live tensor. ``_version`` catches in-place
# edits of that tensor. Inference tensors have no version counter; identity and
# storage pointer are the only host-visible checks available for them.
_CACHE_LIMIT = 64


class _Twin:
    __slots__ = ("owner", "ptr", "offset", "stride", "version", "twin")

    def __init__(self, owner, twin):
        self.owner = weakref.ref(owner)
        self.ptr = owner.data_ptr()
        self.offset = owner.storage_offset()
        self.stride = owner.stride()
        self.version = _tensor_version(owner)
        self.twin = twin


def _tensor_version(tensor: torch.Tensor):
    try:
        return tensor._version
    except RuntimeError:
        return None


def _twin_hit(entry, owner: torch.Tensor) -> bool:
    if entry is None or entry.owner() is not owner:
        return False
    version = _tensor_version(owner)
    return (
        entry.version == version
        and entry.ptr == owner.data_ptr()
        and entry.offset == owner.storage_offset()
        and entry.stride == owner.stride()
        and entry.twin.device == owner.device
        and entry.twin.dtype == owner.dtype
    )


def _remember(cache: dict, owner: torch.Tensor, twin: torch.Tensor) -> _Twin:
    key = id(owner)
    entry = _Twin(owner, twin)
    if len(cache) >= _CACHE_LIMIT and key not in cache:
        dead = [k for k, v in cache.items() if v.owner() is None]
        for k in dead:
            cache.pop(k, None)
        if len(cache) >= _CACHE_LIMIT:
            cache.clear()
    cache[key] = entry
    return entry


_sd_workspaces: dict[int, _Twin] = {}
_weight_kc_cache: dict[int, _Twin] = {}


def _get_weight_kc(conv_weights: torch.Tensor) -> torch.Tensor:
    """Cached [K, C] weight rows; avoids a transpose clone on every decode."""
    entry = _weight_kc_cache.get(id(conv_weights))
    if (
        _twin_hit(entry, conv_weights)
        and entry.twin.shape[0] == conv_weights.shape[1]
        and entry.twin.shape[1] == conv_weights.shape[0]
    ):
        return entry.twin
    cached = conv_weights.transpose(0, 1).contiguous()
    _remember(_weight_kc_cache, conv_weights, cached)
    return cached


def _get_sd_workspace(conv_state: torch.Tensor) -> torch.Tensor:
    """Persistent ``[S, W, C]`` twin for a DS ``[S, C, W]`` cache.

    Cold miss materialises from a transpose. Hot hits reuse the twin that this
    op kept in sync via copy-back, so KERNEL-mode benches do not pay a forward
    transpose every launch.
    """
    slots, channels, window = conv_state.shape
    entry = _sd_workspaces.get(id(conv_state))
    if _twin_hit(entry, conv_state) and entry.twin.shape == (slots, window, channels):
        return entry.twin
    sd = conv_state.transpose(1, 2).contiguous()
    _remember(_sd_workspaces, conv_state, sd)
    return sd


def _stamp_sd_workspace(conv_state: torch.Tensor) -> None:
    """Record the DS version after this op copied the twin back into DS."""
    entry = _sd_workspaces.get(id(conv_state))
    if entry is not None and entry.owner() is conv_state:
        entry.version = _tensor_version(conv_state)


def _drop_sd_workspace(conv_state: torch.Tensor) -> None:
    """Forget twins of this storage after a path writes DS without the twin."""
    if not _sd_workspaces:
        return
    ptr = conv_state.untyped_storage().data_ptr()
    stale = [
        k
        for k, entry in _sd_workspaces.items()
        if entry.owner() is None or entry.owner().untyped_storage().data_ptr() == ptr
    ]
    for k in stale:
        _sd_workspaces.pop(k, None)


_ds_lin_maps: dict[tuple, torch.Tensor] = {}


def _ds_lin_map(device, lin: int, block_c: int, state_len: int) -> torch.Tensor:
    """Last-slot mask and channel index for a linear DS window tile."""
    key = (str(device), lin, block_c, state_len)
    cached = _ds_lin_maps.get(key)
    if cached is not None:
        return cached
    offs = torch.arange(lin, dtype=torch.int32)
    cached = torch.empty(2 * lin, dtype=torch.int32)
    cached[:lin] = (offs % state_len == state_len - 1).to(torch.int32)
    chan = offs // state_len
    chan[chan >= block_c] = block_c - 1
    cached[lin:] = chan
    cached = cached.to(device)
    _ds_lin_maps[key] = cached
    return cached


@triton.jit(do_not_specialize=["has_token_map"])
def _ple_conv_decode_ds_lin_kernel(
    x_ptr,
    state_ptr,
    w_ptr,
    residual_ptr,
    outer_residual_ptr,
    state_idx_ptr,
    has_init_ptr,
    token_idx_ptr,
    map_ptr,
    has_token_map,
    state_idx_stride,
    state_bs,
    C: tl.constexpr,
    BLOCK_C: tl.constexpr,
    STATE_LEN: tl.constexpr,
    LIN: tl.constexpr,
    DILATION: tl.constexpr,
    KERNEL_SIZE: tl.constexpr,
    HAS_INIT: tl.constexpr,
    NULL_STATE_ID: tl.constexpr,
    FUSE_RESIDUAL: tl.constexpr,
):
    """Decode directly on DS ``[S, C, W]``.

    The live window of ``BLOCK_C`` channels is one contiguous run. A linear
    load reads that run, taps are gathered from it, and the shifted window is
    written back as one contiguous run. Only the active slot is touched.
    """
    t = tl.program_id(0)
    c0 = tl.program_id(1) * BLOCK_C
    c_offs = c0 + tl.arange(0, BLOCK_C)
    c_mask = c_offs < C
    output_t = tl.load(token_idx_ptr + t, mask=has_token_map, other=t).to(tl.int64)
    sid = tl.load(state_idx_ptr + t * state_idx_stride).to(tl.int64)
    state_ok = sid > NULL_STATE_ID
    sid_safe = tl.where(state_ok, sid, 0)
    if HAS_INIT:
        has_init = tl.load(has_init_ptr + t, mask=state_ok, other=0) != 0
    else:
        has_init = state_ok
    read_state = state_ok & has_init
    base = state_ptr + sid_safe * state_bs + c0 * STATE_LEN
    lin = tl.arange(0, LIN)
    in_span = (lin < BLOCK_C * STATE_LEN) & (c0 * STATE_LEN + lin < C * STATE_LEN)
    flat = tl.load(base + lin, mask=in_span & read_state, other=0.0)
    x = tl.load(x_ptr + output_t * C + c_offs, mask=c_mask & state_ok, other=0.0)
    local = tl.arange(0, BLOCK_C)

    acc = tl.zeros([BLOCK_C], tl.float32)
    for k in tl.static_range(0, KERNEL_SIZE):
        h = DILATION * k
        if h < STATE_LEN:
            tap = tl.gather(flat, local * STATE_LEN + h, 0).to(tl.float32)
        else:
            tap = x.to(tl.float32)
        weight = tl.load(w_ptr + k * C + c_offs, mask=c_mask, other=0.0).to(tl.float32)
        acc += weight * tap

    conv = acc.to(residual_ptr.dtype.element_ty).to(tl.float32)
    y = conv * tl.sigmoid(conv)
    conv_output = tl.where(state_ok, y, 0.0).to(residual_ptr.dtype.element_ty)
    ple_output = conv_output
    if FUSE_RESIDUAL:
        residual = tl.load(residual_ptr + output_t * C + c_offs, mask=c_mask, other=0.0)
        ple_mid = (residual + conv_output).to(residual_ptr.dtype.element_ty)
        tl.store(residual_ptr + output_t * C + c_offs, ple_mid, mask=c_mask)
        ple_mid = tl.load(residual_ptr + output_t * C + c_offs, mask=c_mask, other=0.0)
        outer_residual = tl.load(
            outer_residual_ptr + output_t * C + c_offs, mask=c_mask, other=0.0
        )
        ple_output = (outer_residual + ple_mid).to(residual_ptr.dtype.element_ty)
    tl.store(residual_ptr + output_t * C + c_offs, ple_output, mask=c_mask)

    shifted = tl.load(base + 1 + lin, mask=in_span & read_state, other=0.0)
    last = tl.load(map_ptr + lin) != 0
    chan = tl.load(map_ptr + LIN + lin)
    xin = tl.gather(x, chan, 0)
    nxt = tl.where(last, xin, shifted)
    tl.store(base + lin, nxt, mask=in_span & state_ok)


# Dedicated decode path: constexpr tap split (j=0 so h=dilation*k is static)
# and [K, C] weight rows. Prefers channel-contiguous state (SD view or the
# persistent DS workspace). Dual-load is avoided on this path.
@triton.jit(do_not_specialize=["has_token_map"])
def _ple_conv_decode_kernel(
    x_ptr,
    state_ptr,
    w_ptr,
    residual_ptr,
    outer_residual_ptr,
    state_idx_ptr,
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
    DILATION: tl.constexpr,
    KERNEL_SIZE: tl.constexpr,
    HAS_INIT: tl.constexpr,
    NULL_STATE_ID: tl.constexpr,
    FUSE_RESIDUAL: tl.constexpr,
):
    t = tl.program_id(0)
    c_offs = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    c_mask = c_offs < C

    output_t = tl.load(token_idx_ptr + t, mask=has_token_map, other=t).to(tl.int64)
    sid = tl.load(state_idx_ptr + t * state_idx_stride).to(tl.int64)
    state_ok = sid != NULL_STATE_ID
    sid_safe = tl.where(state_ok, sid, 0)
    if HAS_INIT:
        has_init = tl.load(has_init_ptr + t, mask=state_ok, other=0) != 0
    else:
        has_init = state_ok
    read_state = state_ok & has_init
    base_state = state_ptr + sid_safe * state_bs

    acc = tl.zeros([BLOCK_C], tl.float32)
    for k in tl.static_range(0, KERNEL_SIZE):
        h = DILATION * k
        if h < STATE_LEN:
            tap = tl.load(
                base_state + h * state_ws + c_offs * state_cs,
                mask=c_mask & read_state,
                other=0.0,
            ).to(tl.float32)
        else:
            tap = tl.load(
                x_ptr + output_t * C + c_offs,
                mask=c_mask & state_ok,
                other=0.0,
            ).to(tl.float32)
        weight = tl.load(
            w_ptr + k * C + c_offs,
            mask=c_mask,
            other=0.0,
        ).to(tl.float32)
        acc += weight * tap

    conv = acc.to(residual_ptr.dtype.element_ty).to(tl.float32)
    y = conv * tl.sigmoid(conv)
    conv_output = tl.where(state_ok, y, 0.0).to(residual_ptr.dtype.element_ty)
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
        mask=c_mask,
    )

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


if HAS_TLE:

    @triton.jit(do_not_specialize=["has_token_map"])
    def _ple_conv_decode_kernel_tle(
        x_ptr,
        state_ptr,
        w_ptr,
        residual_ptr,
        outer_residual_ptr,
        state_idx_ptr,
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
        STATE_LEN_P2: tl.constexpr,
        DILATION: tl.constexpr,
        KERNEL_SIZE: tl.constexpr,
        KERNEL_SIZE_SMEM: tl.constexpr,
        HAS_INIT: tl.constexpr,
        NULL_STATE_ID: tl.constexpr,
        FUSE_RESIDUAL: tl.constexpr,
        STAGE_STATE: tl.constexpr,
    ):
        """Decode with Ascend TLE weight (/state) staging.

        Same reuse idea as Mthreads/Hygon ``tle.gpu`` smem tiles: stage the
        ``[K, BLOCK_C]`` weight rows once, optionally stage the live state
        window, then tap from UB via ``extract_slice``.
        """
        t = tl.program_id(0)
        c_offs = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
        c_mask = c_offs < C

        w_ub = tle.dsa.alloc(
            [KERNEL_SIZE_SMEM, BLOCK_C],
            dtype=tl.float32,
            mem_addr_space=tle.dsa.ascend.UB,
        )
        w_tile = tle.dsa.to_tensor(w_ub)
        for k0 in tl.static_range(0, KERNEL_SIZE):
            w0 = tl.load(w_ptr + k0 * C + c_offs, mask=c_mask, other=0.0).to(tl.float32)
            w_tile = tle.dsa.insert_slice(
                w_tile,
                tl.reshape(w0, [1, BLOCK_C]),
                offsets=[k0, 0],
                sizes=[1, BLOCK_C],
                strides=[1, 1],
            )

        output_t = tl.load(token_idx_ptr + t, mask=has_token_map, other=t).to(tl.int64)
        sid = tl.load(state_idx_ptr + t * state_idx_stride).to(tl.int64)
        state_ok = sid != NULL_STATE_ID
        sid_safe = tl.where(state_ok, sid, 0)
        if HAS_INIT:
            has_init = tl.load(has_init_ptr + t, mask=state_ok, other=0) != 0
        else:
            has_init = state_ok
        read_state = state_ok & has_init
        base_state = state_ptr + sid_safe * state_bs

        if STAGE_STATE:
            s_ub = tle.dsa.alloc(
                [STATE_LEN_P2, BLOCK_C],
                dtype=tl.float32,
                mem_addr_space=tle.dsa.ascend.UB,
            )
            s_tile = tle.dsa.to_tensor(s_ub)
            for wi in tl.static_range(0, STATE_LEN):
                s0 = tl.load(
                    base_state + wi * state_ws + c_offs * state_cs,
                    mask=c_mask & read_state,
                    other=0.0,
                ).to(tl.float32)
                s_tile = tle.dsa.insert_slice(
                    s_tile,
                    tl.reshape(s0, [1, BLOCK_C]),
                    offsets=[wi, 0],
                    sizes=[1, BLOCK_C],
                    strides=[1, 1],
                )

        acc = tl.zeros([BLOCK_C], tl.float32)
        for k in tl.static_range(0, KERNEL_SIZE):
            h = DILATION * k
            if h < STATE_LEN:
                if STAGE_STATE:
                    tap = tl.reshape(
                        tle.dsa.extract_slice(s_tile, (h, 0), (1, BLOCK_C), (1, 1)),
                        [BLOCK_C],
                    )
                else:
                    tap = tl.load(
                        base_state + h * state_ws + c_offs * state_cs,
                        mask=c_mask & read_state,
                        other=0.0,
                    ).to(tl.float32)
            else:
                tap = tl.load(
                    x_ptr + output_t * C + c_offs,
                    mask=c_mask & state_ok,
                    other=0.0,
                ).to(tl.float32)
            weight = tl.reshape(
                tle.dsa.extract_slice(w_tile, (k, 0), (1, BLOCK_C), (1, 1)),
                [BLOCK_C],
            )
            acc += weight * tap

        conv = acc.to(residual_ptr.dtype.element_ty).to(tl.float32)
        y = conv * tl.sigmoid(conv)
        conv_output = tl.where(state_ok, y, 0.0).to(residual_ptr.dtype.element_ty)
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
            mask=c_mask,
        )

        decode_input = tl.load(
            x_ptr + output_t * C + c_offs,
            mask=c_mask & state_ok,
            other=0.0,
        )
        for i in tl.static_range(0, STATE_LEN):
            if i < STATE_LEN - 1:
                if STAGE_STATE:
                    next_state = tl.reshape(
                        tle.dsa.extract_slice(s_tile, (i + 1, 0), (1, BLOCK_C), (1, 1)),
                        [BLOCK_C],
                    ).to(state_ptr.dtype.element_ty)
                else:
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


@triton.jit(do_not_specialize=["has_token_map"])
def _ple_conv_spec_sd_kernel(
    x_ptr,
    state_ptr,
    w_ptr,
    residual_ptr,
    outer_residual_ptr,
    state_idx_ptr,
    qsl_ptr,
    num_acc_ptr,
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
    SPEC_QUERY_LEN: tl.constexpr,
    NULL_STATE_ID: tl.constexpr,
    FUSE_RESIDUAL: tl.constexpr,
    DENSE_EQUAL: tl.constexpr,
):
    """Spec decode on channel-contiguous state with [K, C] weights."""
    t = tl.program_id(0)
    c_offs = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    c_mask = c_offs < C
    output_t = tl.load(token_idx_ptr + t, mask=has_token_map, other=t).to(tl.int64)

    if DENSE_EQUAL:
        r = t // SPEC_QUERY_LEN
        j = (t - r * SPEC_QUERY_LEN).to(tl.int32)
        q_start = r * SPEC_QUERY_LEN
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

    num_acc = tl.load(num_acc_ptr + r)
    slot_off = tl.minimum(tl.maximum(num_acc - 1, 0), SPEC_QUERY_LEN - 1).to(tl.int32)
    sid = tl.load(state_idx_ptr + r * state_idx_stride).to(tl.int64)
    state_ok = sid != NULL_STATE_ID
    sid_safe = tl.where(state_ok, sid, 0)
    out_ok = in_range & state_ok
    base_state = state_ptr + sid_safe * state_bs

    acc = tl.zeros([BLOCK_C], tl.float32)
    for k in tl.static_range(0, KERNEL_SIZE):
        h = j + DILATION * k
        from_state = h <= STATE_LEN - 1
        state_tap = tl.load(
            base_state + (h + slot_off) * state_ws + c_offs * state_cs,
            mask=c_mask & state_ok & from_state,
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
        weight = tl.load(w_ptr + k * C + c_offs, mask=c_mask, other=0.0).to(tl.float32)
        acc += weight * tap

    conv = acc.to(residual_ptr.dtype.element_ty).to(tl.float32)
    y = conv * tl.sigmoid(conv)
    conv_output = tl.where(out_ok, y, 0.0).to(residual_ptr.dtype.element_ty)
    if FUSE_RESIDUAL:
        residual = tl.load(residual_ptr + output_t * C + c_offs, mask=c_mask, other=0.0)
        # GM round-trip keeps Ascend from CSE-ing the mid cast (2-ulp bar).
        mid = (residual + conv_output).to(residual_ptr.dtype.element_ty)
        tl.store(residual_ptr + output_t * C + c_offs, mid, mask=c_mask)
        mid = tl.load(residual_ptr + output_t * C + c_offs, mask=c_mask, other=0.0)
        outer = tl.load(
            outer_residual_ptr + output_t * C + c_offs, mask=c_mask, other=0.0
        )
        ple_output = (outer + mid).to(residual_ptr.dtype.element_ty)
    else:
        ple_output = conv_output
    tl.store(residual_ptr + output_t * C + c_offs, ple_output, mask=c_mask)


@triton.jit(do_not_specialize=["has_token_map"])
def _ple_conv_spec_wb_sd_kernel(
    x_ptr,
    state_ptr,
    state_idx_ptr,
    qsl_ptr,
    num_acc_ptr,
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
    NULL_STATE_ID: tl.constexpr,
):
    r = tl.program_id(0)
    c_offs = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    c_mask = c_offs < C
    sid = tl.load(state_idx_ptr + r * state_idx_stride).to(tl.int64)
    state_ok = sid != NULL_STATE_ID
    sid_safe = tl.where(state_ok, sid, 0)
    q_start = tl.load(qsl_ptr + r)
    q_end = tl.load(qsl_ptr + r + 1)
    qlen = (q_end - q_start).to(tl.int32)
    num_acc = tl.load(num_acc_ptr + r)
    slot_off = tl.minimum(tl.maximum(num_acc - 1, 0), SPEC_QUERY_LEN - 1).to(tl.int32)
    shift = 1
    base_state = state_ptr + sid_safe * state_bs
    for i in tl.static_range(0, STATE_WIDTH):
        m = shift + i
        from_state = m <= STATE_LEN - 1
        do_write = (i < STATE_LEN + qlen - 1) & state_ok & (qlen > 0)
        state_value = tl.load(
            base_state + (slot_off + m) * state_ws + c_offs * state_cs,
            mask=c_mask & from_state & state_ok,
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


@triton.jit
def _ple_conv_prefill_sd2d_kernel(
    x_ptr,
    state_ptr,
    w_ptr,
    residual_ptr,
    outer_residual_ptr,
    state_idx_ptr,
    has_init_ptr,
    state_bs,
    state_ws,
    state_cs,
    T_TOTAL,
    C: tl.constexpr,
    BLOCK_C: tl.constexpr,
    BLOCK_T: tl.constexpr,
    STATE_LEN: tl.constexpr,
    DILATION: tl.constexpr,
    KERNEL_SIZE: tl.constexpr,
    NULL_STATE_ID: tl.constexpr,
    FUSE_RESIDUAL: tl.constexpr,
    HAS_INIT: tl.constexpr,
):
    """Single-request prefill on channel-contiguous state with [K, C] weights."""
    pid_t = tl.program_id(0)
    pid_c = tl.program_id(1)
    t_offs = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
    c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    t_mask = t_offs < T_TOTAL
    c_mask = c_offs < C

    sid = tl.load(state_idx_ptr).to(tl.int64)
    state_ok = sid != NULL_STATE_ID
    sid_safe = tl.where(state_ok, sid, 0)
    if HAS_INIT:
        has_init = tl.load(has_init_ptr) != 0
    else:
        has_init = state_ok
    read_state = state_ok & has_init
    base_state = state_ptr + sid_safe * state_bs

    acc = tl.zeros([BLOCK_T, BLOCK_C], tl.float32)
    for k in tl.static_range(0, KERNEL_SIZE):
        h = t_offs + DILATION * k
        from_state = h < STATE_LEN
        state_tap = tl.load(
            base_state + h[:, None] * state_ws + c_offs[None, :] * state_cs,
            mask=t_mask[:, None] & c_mask[None, :] & from_state[:, None] & read_state,
            other=0.0,
        ).to(tl.float32)
        src_t = h - STATE_LEN
        input_tap = tl.load(
            x_ptr + src_t[:, None] * C + c_offs[None, :],
            mask=t_mask[:, None] & c_mask[None, :] & (~from_state[:, None]) & state_ok,
            other=0.0,
        ).to(tl.float32)
        tap = tl.where(from_state[:, None], state_tap, input_tap)
        weight = tl.load(w_ptr + k * C + c_offs, mask=c_mask, other=0.0).to(tl.float32)
        acc += tap * weight[None, :]

    conv = acc.to(residual_ptr.dtype.element_ty).to(tl.float32)
    y = (conv * tl.sigmoid(conv)).to(residual_ptr.dtype.element_ty)
    y = tl.where(state_ok, y, 0.0)
    if FUSE_RESIDUAL:
        residual = tl.load(
            residual_ptr + t_offs[:, None] * C + c_offs[None, :],
            mask=t_mask[:, None] & c_mask[None, :],
            other=0.0,
        )
        outer = tl.load(
            outer_residual_ptr + t_offs[:, None] * C + c_offs[None, :],
            mask=t_mask[:, None] & c_mask[None, :],
            other=0.0,
        )
        mid = (residual + y).to(residual_ptr.dtype.element_ty)
        out = (outer.to(tl.float32) + mid.to(tl.float32)).to(
            residual_ptr.dtype.element_ty
        )
    else:
        out = y
    tl.store(
        residual_ptr + t_offs[:, None] * C + c_offs[None, :],
        out,
        mask=t_mask[:, None] & c_mask[None, :],
    )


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
    logger.debug("GEMS_ASCEND PLE_CONV")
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

    if mode == "decode":
        # SD views keep the TLE decode kernel. A contiguous DS cache uses the
        # linear window kernel below and does not keep an SD twin. Other DS
        # layouts still go through the checked SD workspace. Both paths use
        # cached [K, C] weights.
        block_c = 512 if C >= 512 else max(triton.next_power_of_2(C), 32)
        num_warps = 4 if C <= 512 else 8
        w_kc = _get_weight_kc(conv_weights)
        if state_cs != 1 and state_ws == 1 and state_cs == state_len and C >= 32:
            if C <= 512:
                ds_bc, ds_warps = 128, 2
            else:
                ds_bc, ds_warps = 512, 8
            ds_bc = min(ds_bc, max(triton.next_power_of_2(C), 32))
            lin = triton.next_power_of_2(ds_bc * state_len)
            if lin <= 8192:
                lin_map = _ds_lin_map(conv_state.device, lin, ds_bc, state_len)
                _ple_conv_decode_ds_lin_kernel[(T, triton.cdiv(C, ds_bc))](
                    inputs,
                    conv_state,
                    w_kc,
                    residual,
                    outer_residual if outer_residual is not None else dummy,
                    state_indices,
                    has_initial_states if has_initial_states is not None else dummy,
                    token_indices if token_indices is not None else state_indices,
                    lin_map,
                    token_indices is not None,
                    state_idx_stride,
                    state_bs,
                    C=C,
                    BLOCK_C=ds_bc,
                    STATE_LEN=state_len,
                    LIN=lin,
                    DILATION=dilation,
                    KERNEL_SIZE=K,
                    HAS_INIT=has_initial_states_arg,
                    NULL_STATE_ID=NULL_BLOCK_ID,
                    FUSE_RESIDUAL=outer_residual is not None,
                    num_warps=ds_warps,
                )
                _drop_sd_workspace(conv_state)
                return
        if state_cs == 1:
            state_arg = conv_state
            sd_bs, sd_cs, sd_ws = state_bs, state_cs, state_ws
            copyback = False
        else:
            state_arg = _get_sd_workspace(conv_state)
            sd_bs, sd_ws, sd_cs = state_arg.stride()
            copyback = True
        # Mthreads-style: stage weights always; stage state when the UB tile
        # fits (fp32 [STATE_LEN_P2, BLOCK_C] + weight tile).
        state_len_p2 = max(triton.next_power_of_2(state_len), 16)
        stage_state_bytes = block_c * (kernel_size_smem + state_len_p2) * 4
        stage_state = HAS_TLE and stage_state_bytes <= 98304
        decode_args = (
            inputs,
            state_arg,
            w_kc,
            residual,
            outer_residual if outer_residual is not None else dummy,
            state_indices,
            has_initial_states if has_initial_states is not None else dummy,
            token_indices if token_indices is not None else state_indices,
            token_indices is not None,
            state_idx_stride,
            sd_bs,
            sd_ws,
            sd_cs,
        )
        if HAS_TLE:
            _ple_conv_decode_kernel_tle[(T, triton.cdiv(C, block_c))](
                *decode_args,
                C=C,
                BLOCK_C=block_c,
                STATE_LEN=state_len,
                STATE_LEN_P2=state_len_p2,
                DILATION=dilation,
                KERNEL_SIZE=K,
                KERNEL_SIZE_SMEM=kernel_size_smem,
                HAS_INIT=has_initial_states_arg,
                NULL_STATE_ID=NULL_BLOCK_ID,
                FUSE_RESIDUAL=outer_residual is not None,
                STAGE_STATE=stage_state,
                num_warps=num_warps,
            )
        else:
            _ple_conv_decode_kernel[(T, triton.cdiv(C, block_c))](
                *decode_args,
                C=C,
                BLOCK_C=block_c,
                STATE_LEN=state_len,
                DILATION=dilation,
                KERNEL_SIZE=K,
                HAS_INIT=has_initial_states_arg,
                NULL_STATE_ID=NULL_BLOCK_ID,
                FUSE_RESIDUAL=outer_residual is not None,
                num_warps=num_warps,
            )
        if copyback:
            conv_state.copy_(state_arg.transpose(1, 2))
            _stamp_sd_workspace(conv_state)
        return

    # Dense equal-length spec (the FlagGems bench shape): SD + [K, C] path.
    # Ragged / graph-padded batches keep the baseline DS kernels below.
    dense_equal_spec = (
        mode == "spec"
        and token_indices is None
        and kernel_spec_query_len > 0
        and T == num_reqs * kernel_spec_query_len
        and query_start_loc is not None
        and bool(
            (
                query_start_loc[1 : num_reqs + 1] - query_start_loc[:num_reqs]
                == kernel_spec_query_len
            ).all()
        )
    )
    if dense_equal_spec:
        w_kc = _get_weight_kc(conv_weights)
        if state_cs == 1:
            state_arg = conv_state
            sd_bs, sd_cs, sd_ws = state_bs, state_cs, state_ws
            copyback = False
        else:
            state_arg = _get_sd_workspace(conv_state)
            sd_bs, sd_ws, sd_cs = state_arg.stride()
            copyback = True
        if C >= 2048:
            block_c, num_warps = 2048, 8
        elif C >= 512:
            block_c, num_warps = 512, 4
        else:
            block_c = max(triton.next_power_of_2(C), 32)
            num_warps = 4
        _ple_conv_spec_sd_kernel[(T, triton.cdiv(C, block_c))](
            inputs,
            state_arg,
            w_kc,
            residual,
            outer_residual if outer_residual is not None else dummy,
            state_indices,
            query_start_loc,
            num_accepted_tokens,
            token_indices if token_indices is not None else state_indices,
            token_indices is not None,
            num_reqs,
            binary_search_iters,
            state_idx_stride,
            sd_bs,
            sd_ws,
            sd_cs,
            C=C,
            BLOCK_C=block_c,
            STATE_LEN=state_len,
            DILATION=dilation,
            KERNEL_SIZE=K,
            SPEC_QUERY_LEN=kernel_spec_query_len,
            NULL_STATE_ID=NULL_BLOCK_ID,
            FUSE_RESIDUAL=outer_residual is not None,
            DENSE_EQUAL=True,
            num_warps=num_warps,
        )
        _ple_conv_spec_wb_sd_kernel[(num_reqs, triton.cdiv(C, block_c))](
            inputs,
            state_arg,
            state_indices,
            query_start_loc,
            num_accepted_tokens,
            token_indices if token_indices is not None else state_indices,
            token_indices is not None,
            state_idx_stride,
            sd_bs,
            sd_ws,
            sd_cs,
            C=C,
            BLOCK_C=block_c,
            STATE_LEN=state_len,
            SPEC_QUERY_LEN=kernel_spec_query_len,
            STATE_WIDTH=state_width,
            NULL_STATE_ID=NULL_BLOCK_ID,
            num_warps=num_warps,
        )
        if copyback:
            conv_state.copy_(state_arg.transpose(1, 2))
            _stamp_sd_workspace(conv_state)
        return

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
        _drop_sd_workspace(conv_state)
        return

    # Single-request prefill: 2D-tiled SD kernel. DS caches use the persistent
    # SD workspace; writeback updates the active slot in both layouts.
    single_prefill = (
        mode == "prefill"
        and num_reqs == 1
        and token_indices is None
        and query_start_loc is not None
        and K == 4
        and dilation == 3
    )
    if single_prefill:
        w_kc = _get_weight_kc(conv_weights)
        if state_cs == 1:
            state_arg = conv_state
            sd_bs, sd_cs, sd_ws = state_bs, state_cs, state_ws
            copyback_slot = False
        else:
            state_arg = _get_sd_workspace(conv_state)
            sd_bs, sd_ws, sd_cs = state_arg.stride()
            copyback_slot = True
        if T >= 512 and C >= 4096:
            block_t, block_c, num_warps = (8, 1024, 4) if C >= 10240 else (16, 512, 4)
            if outer_residual is not None and C >= 10240:
                block_t, block_c, num_warps = 8, 1024, 4
        elif T >= 128:
            block_t, block_c, num_warps = 8, 512, 4
        else:
            block_t, block_c, num_warps = (
                4,
                min(1024, max(triton.next_power_of_2(C), 32)),
                4,
            )
            if block_c > C:
                block_c = max(triton.next_power_of_2(C), 32)
        _ple_conv_prefill_sd2d_kernel[
            (triton.cdiv(T, block_t), triton.cdiv(C, block_c))
        ](
            inputs,
            state_arg,
            w_kc,
            residual,
            outer_residual if outer_residual is not None else dummy,
            state_indices,
            has_initial_states if has_initial_states is not None else dummy,
            sd_bs,
            sd_ws,
            sd_cs,
            T,
            C=C,
            BLOCK_C=block_c,
            BLOCK_T=block_t,
            STATE_LEN=state_len,
            DILATION=dilation,
            KERNEL_SIZE=K,
            NULL_STATE_ID=NULL_BLOCK_ID,
            FUSE_RESIDUAL=outer_residual is not None,
            HAS_INIT=has_initial_states_arg,
            num_warps=num_warps,
        )
        if T >= state_len:
            # Single-request writeback: prefer a direct slot copy over
            # index_copy/where (those ACL ops dominate the short-prefill budget).
            sid_i = int(state_indices.reshape(-1)[0].item())
            if sid_i != NULL_BLOCK_ID:
                new_sd = inputs[T - state_len : T]
                if copyback_slot:
                    state_arg[sid_i].copy_(new_sd)
                    conv_state[sid_i].copy_(new_sd.transpose(0, 1))
                    _stamp_sd_workspace(conv_state)
                else:
                    conv_state[sid_i].copy_(new_sd.transpose(0, 1))
        return

    if mode == "prefill" and T >= 128:
        while T * triton.cdiv(C, block_c) > 65535 and block_c < C:
            block_c = min(block_c * 2, C)
    # Baseline kernels write DS in place. Triton stores do not bump _version.
    if state_cs != 1:
        _drop_sd_workspace(conv_state)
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
