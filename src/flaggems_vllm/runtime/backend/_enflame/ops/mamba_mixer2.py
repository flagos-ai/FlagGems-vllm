# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright 2026 FlagOS Contributors
# Copyright (c) 2024, Tri Dao, Albert Gu.
# SSD portions adapted from vLLM's ssd_bmm.py, ssd_chunk_state.py,
# ssd_state_passing.py and ssd_chunk_scan.py, originally adapted from
# https://github.com/state-spaces/mamba/tree/v2.2.4/mamba_ssm/ops/triton
"""Mamba2 convolution and SSM Triton kernels and host dispatch.

Public entry: ``from flaggems_vllm import mamba_mixer2``.
The tensor entry is useful without an installed vLLM and for isolated testing.
There is no implicit registration or vLLM compute fallback.
"""

import os
import sys
from functools import lru_cache
from types import SimpleNamespace

import torch
import triton
import triton.language as tl
from packaging import version

from flaggems_vllm import runtime
from flaggems_vllm.utils import libentry, libtuner

# The runtime selects torch.cuda, torch.musa or torch.npu.
_device_fn = runtime.torch_device_fn

# math


@triton.jit
def fast_exp(x):
    return tl.exp2(x * 1.4426950408889634)


@triton.jit
def softplus(x):
    return tl.where(x <= 20.0, tl.log(1.0 + tl.exp(x)), x)


# Stochastic rounding affects persistent FP16 SSM writes, not readout or prefill.
# FlashInfer uses a software cvt.rs emulation before data-center Blackwell.
@triton.jit
def _round_fp16(value, seed, offsets, ROUNDS: tl.constexpr, HARDWARE: tl.constexpr):
    random = tl.randint(tl.load(seed), offsets.to(tl.int64), ROUNDS)
    if HARDWARE:
        packed = tl.inline_asm_elementwise(
            "cvt.rs.f16x2.f32 $0, 0f00000000, $1, $2;",
            constraints="=r,f,r",
            args=(value, random),
            dtype=tl.uint32,
            is_pure=True,
            pack=1,
        )
        result = (packed & 0xFFFF).to(tl.uint16)
    else:
        bits = value.to(tl.uint32, bitcast=True)
        magnitude = (bits & 0x7FFFFFFF) + (random & 0x1FFF)
        exponent = (magnitude >> 23) & 0xFF
        mantissa = magnitude & 0x7FFFFF
        result = tl.where(
            exponent == 255,
            tl.where(mantissa != 0, 0x7E00, 0x7C00),
            tl.where(
                exponent > 142,
                0x7C00,
                tl.where(
                    exponent < 113, 0, ((exponent - 112) << 10) | (mantissa >> 13)
                ),
            ),
        )
        result = (result | ((bits >> 16) & 0x8000)).to(tl.uint16)
    return result.to(tl.float16, bitcast=True)


@libentry()
@triton.jit(do_not_specialize=["root", "offset"])
def _eager_rounding_seed(GRAPH, OUT, root, offset):
    value = tl.randint(root.to(tl.uint64), offset.to(tl.uint64)).to(tl.uint32)
    tl.store(OUT, value)
    tl.store(GRAPH, value)
    tl.store(GRAPH + 1, 0)


@libentry()
@triton.jit
def _graph_rounding_seed(STATE, OUT):
    # One thread owns one draw: fixed launch, no tunable scheduling parameters.
    counter = tl.atomic_add(STATE + 1, 1, sem="relaxed")
    tl.store(OUT, tl.randint(tl.load(STATE), counter.to(tl.int64)).to(tl.uint32))


_GRAPH_ROUNDING_RNG = {}
_SOFTWARE_ROUNDING_CUDA_VENDORS = ("thead", "metax", "hygon", "enflame")


def _rounding_seed(options, state):
    explicit = options.get("rand_seed")
    if explicit is not None:
        return explicit
    device = state.device.index
    if not _device_fn.is_current_stream_capturing():
        # Reserve RNG counter metadata only; all sampling runs in Triton.
        # A device-side counter supplies fresh draws during graph replay.
        generator = _device_fn.default_generators[device]
        root, offset = generator.initial_seed(), generator.get_offset()
        generator.set_offset(offset + 4)
        seed = torch.empty(1, device=state.device, dtype=torch.int64)
        if device not in _GRAPH_ROUNDING_RNG:
            _GRAPH_ROUNDING_RNG[device] = torch.zeros(
                2, device=state.device, dtype=torch.int64
            )
        _eager_rounding_seed[(1,)](
            _GRAPH_ROUNDING_RNG[device], seed, root, offset, num_warps=1
        )
        return seed
    if device not in _GRAPH_ROUNDING_RNG:
        graph_name = state.device.type.upper()
        raise RuntimeError(
            f"warm up stochastic Mamba2 once before {graph_name} graph capture"
        )
    seed = torch.empty(1, device=state.device, dtype=torch.int64)
    if runtime.device.vendor_name == "ascend":
        graph_rounding_seed(_GRAPH_ROUNDING_RNG[device], seed)
    else:
        _graph_rounding_seed[(1,)](_GRAPH_ROUNDING_RNG[device], seed, num_warps=1)
    return seed


@lru_cache(None)
def _rounding_capability(device):
    if (
        device.type in ("musa", "npu")
        or runtime.device.vendor_name in _SOFTWARE_ROUNDING_CUDA_VENDORS
    ):
        # CUDA-compatible device APIs do not imply support for NVIDIA PTX.
        return 0
    return torch.cuda.get_device_capability(device)[0]


def _rounding_options(rounding, replay, state, device, writable):
    options = rounding if rounding is not None else (replay or {})
    if not isinstance(options, dict):
        raise ValueError("rounding options must be a dictionary")
    enabled = options.get("enable_stochastic_rounding", False)
    rounds = options.get("stochastic_rounding_philox_rounds", 0)
    if not isinstance(enabled, bool):
        raise ValueError("enable_stochastic_rounding must be boolean")
    if not isinstance(rounds, int) or isinstance(rounds, bool) or rounds < 0:
        raise ValueError(
            "stochastic_rounding_philox_rounds must be a nonnegative integer"
        )
    if not enabled:
        return options, False, rounds or 10, False
    capability = _rounding_capability(device)
    hardware = capability in (10, 11)
    if enabled:
        if state.dtype != torch.float16:
            raise ValueError("stochastic rounding requires an FP16 SSM state cache")
        backend = options.get("backend", "triton")
        if backend not in ("triton", "flashinfer"):
            raise ValueError("stochastic rounding backend must be triton or flashinfer")
        if (
            backend == "triton"
            and device.type == "cuda"
            and runtime.device.vendor_name not in _SOFTWARE_ROUNDING_CUDA_VENDORS
            and capability != 10
        ):
            raise NotImplementedError(
                "vLLM Triton stochastic rounding requires data-center Blackwell"
            )
        seed = options.get("rand_seed")
        if seed is not None and (
            not isinstance(seed, torch.Tensor)
            or seed.device != device
            or seed.dtype != torch.int64
            or seed.shape != (1,)
            or not seed.is_contiguous()
        ):
            device_name = device.type.upper()
            raise ValueError(
                f"rand_seed must be a contiguous int64 {device_name} tensor of shape (1,)"
            )
        if seed is not None and any(
            seed.untyped_storage().data_ptr() == value.untyped_storage().data_ptr()
            for value in writable
        ):
            raise ValueError("rand_seed must not alias writable output/cache storage")
    return options, enabled, rounds or 10, hardware


# kernels


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("mamba2_conv"),
    key=["DIM", "WIDTH", "CHUNK_SIZE", "PREFILL"],
    restore_value=["STATE"],
    warmup=2,
    rep=5,
)
@triton.jit
def _conv(
    X,
    W,
    BIAS,
    STATE,
    CU,
    SLOTS,
    INITIAL,
    CHUNKS,
    SEQ_IDS,
    Y,
    DIM: tl.constexpr,
    WIDTH: tl.constexpr,
    CHUNK_SIZE: tl.constexpr,
    SX: tl.constexpr,
    SW0: tl.constexpr,
    SW1: tl.constexpr,
    SS0: tl.constexpr,
    SS1: tl.constexpr,
    SS2: tl.constexpr,
    SLOT_STRIDE: tl.constexpr,
    PREFILL: tl.constexpr,
    HAS_INITIAL: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    SILU: tl.constexpr,
    CACHE_LEN: tl.constexpr,
    WRITE_CACHE: tl.constexpr,
    LOCAL_HISTORY: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    chunk = tl.program_id(1).to(tl.int64)
    req = tl.load(SEQ_IDS + chunk) if PREFILL else chunk
    begin = tl.load(CU + req).to(tl.int64)
    end = tl.load(CU + req + 1).to(tl.int64)
    chunk_begin = tl.load(CHUNKS + chunk).to(tl.int64) if PREFILL else begin
    chunk_end = tl.load(CHUNKS + chunk + 1).to(tl.int64) if PREFILL else end
    slot = req + 1 if LOCAL_HISTORY else tl.load(SLOTS + req * SLOT_STRIDE).to(tl.int64)
    if end <= begin or slot <= 0:
        return
    t = chunk_begin + tl.program_id(2).to(tl.int64) * BLOCK_T + tl.arange(0, BLOCK_T)
    d = tl.program_id(0).to(tl.int64) * BLOCK_D + tl.arange(0, BLOCK_D)
    use_initial = tl.load(INITIAL + req) if HAS_INITIAL else True
    acc = tl.full((BLOCK_T, BLOCK_D), 0, tl.float32)
    for k in tl.static_range(WIDTH):
        src = t - (WIDTH - 1) + k
        value = (
            tl.load(
                X + src[:, None] * SX + d[None, :],
                (src[:, None] >= begin)
                & (src[:, None] < end)
                & (t[:, None] < chunk_end)
                & (d[None, :] < DIM),
                other=0,
            )
            .to(STATE.dtype.element_ty)
            .to(tl.float32)
        )
        hist = tl.load(
            STATE
            + slot * SS0
            + d[None, :] * SS1
            + (src - begin + CACHE_LEN)[:, None] * SS2,
            (src[:, None] < begin)
            & (src[:, None] >= begin - WIDTH + 1)
            & (t[:, None] < chunk_end)
            & (d[None, :] < DIM)
            & use_initial,
            other=0,
        ).to(tl.float32)
        weight = tl.load(W + d * SW0 + k * SW1, d < DIM, other=0).to(tl.float32)
        acc += (value + hist) * weight[None, :]
    if HAS_BIAS:
        acc += tl.load(BIAS + d, d < DIM, other=0).to(tl.float32)[None, :]
    if SILU:
        acc = acc * tl.sigmoid(acc)
    # vLLM materializes the convolution in the cache dtype before returning x.dtype.
    result = acc.to(STATE.dtype.element_ty).to(Y.dtype.element_ty)
    tl.store(
        Y + t[:, None] * DIM + d[None, :],
        result,
        (t[:, None] < chunk_end) & (d[None, :] < DIM),
    )
    # Only the first tile reads old history, and that same tile writes new history.
    # Other tiles read X exclusively, so there is no inter-program state race.
    if WRITE_CACHE and chunk_begin == begin and tl.program_id(2).to(tl.int64) == 0:
        j = tl.arange(0, triton.next_power_of_2(WIDTH - 1))
        src_last = end - WIDTH + 1 + j
        old = tl.load(
            STATE
            + slot * SS0
            + d[:, None] * SS1
            + (src_last - begin + WIDTH - 1)[None, :] * SS2,
            (d[:, None] < DIM)
            & (j[None, :] < WIDTH - 1)
            & (src_last[None, :] < begin)
            & use_initial,
            other=0,
        )
        safe_src = tl.where(src_last >= begin, src_last, begin)
        new = tl.load(
            X + safe_src[:, None] * SX + d[None, :],
            (d[None, :] < DIM)
            & (j[:, None] < WIDTH - 1)
            & (src_last[:, None] >= begin),
            other=0,
        ).to(STATE.dtype.element_ty)
        new = tl.trans(new)
        tl.debug_barrier()
        tl.store(
            STATE + slot * SS0 + d[:, None] * SS1 + j[None, :] * SS2,
            tl.where(src_last[None, :] < begin, old, new),
            (d[:, None] < DIM) & (j[None, :] < WIDTH - 1),
        )


def convolution(
    x,
    weight,
    bias,
    state,
    cu,
    slots,
    initial=None,
    chunks=None,
    seq_ids=None,
    chunk_size=1,
    activation="silu",
    *,
    write_cache=True,
    local_history=False,
    history_length=None,
):
    y = torch.empty(x.shape, device=x.device, dtype=x.dtype)
    count = chunks.numel() - 1 if chunks is not None else cu.numel() - 1
    if count:
        _conv[
            lambda m: (
                triton.cdiv(x.shape[1], m["BLOCK_D"]),
                count,
                triton.cdiv(chunk_size, m["BLOCK_T"]),
            )
        ](
            x,
            weight,
            bias,
            state,
            cu,
            slots,
            initial,
            chunks,
            seq_ids,
            y,
            x.shape[1],
            weight.shape[1],
            chunk_size,
            x.stride(0),
            *weight.stride(),
            *state.stride(),
            slots.stride(0),
            chunks is not None,
            initial is not None,
            bias is not None,
            activation in (True, "silu", "swish"),
            state.shape[2] if history_length is None else history_length,
            write_cache,
            local_history,
        )
    return y


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("mamba2_decode"),
    key=["H", "P", "N", "G", "BATCH", "SPLITS", "SR", "ROUNDS", "HW"],
    restore_value=["STATE"],
    warmup=2,
    rep=5,
)
@triton.jit
def _decode(
    XBC,
    DT,
    A,
    D,
    BIAS,
    STATE,
    SLOTS,
    CU,
    OUT,
    RNG,
    SR: tl.constexpr,
    ROUNDS: tl.constexpr,
    HW: tl.constexpr,
    H: tl.constexpr,
    P: tl.constexpr,
    N: tl.constexpr,
    G: tl.constexpr,
    BATCH: tl.constexpr,
    SX: tl.constexpr,
    SDT: tl.constexpr,
    SO: tl.constexpr,
    CACHE_STRIDE: tl.constexpr,
    SLOT_STRIDE: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SPLITS: tl.constexpr,
    BLOCK_P: tl.constexpr,
):
    req = (tl.program_id(0) // SPLITS).to(tl.int64)
    split = tl.program_id(0) % SPLITS
    h = tl.program_id(1).to(tl.int64)
    begin = tl.load(CU + req).to(tl.int64)
    end = tl.load(CU + req + 1).to(tl.int64)
    slot = tl.load(SLOTS + req * SLOT_STRIDE).to(tl.int64)
    if slot <= 0 or begin == end:
        return
    p = tl.program_id(2).to(tl.int64) * BLOCK_P + tl.arange(0, BLOCK_P)
    n = split * BLOCK_N + tl.arange(0, BLOCK_N)
    g = h // (H // G)
    x = tl.load(XBC + begin * SX + h * P + p, p < P, other=0).to(tl.float32)
    b = tl.load(XBC + begin * SX + H * P + g * N + n, n < N, other=0).to(tl.float32)
    c = tl.load(XBC + begin * SX + H * P + G * N + g * N + n, n < N, other=0).to(
        tl.float32
    )
    delta = softplus(
        tl.load(DT + begin * SDT + h).to(tl.float32) + tl.load(BIAS + h).to(tl.float32)
    )
    decay = fast_exp(delta * tl.load(A + h).to(tl.float32))
    ptr = STATE + slot * CACHE_STRIDE + (h * P + p[:, None]) * N + n[None, :]
    mask = (p[:, None] < P) & (n[None, :] < N)
    s = tl.load(ptr, mask, other=0).to(tl.float32)
    s = s * decay + (delta * b)[None, :] * x[:, None]
    value = tl.sum(s * c[None, :], 1)
    if split == 0:
        value += x * tl.load(D + h).to(tl.float32)
    stored = (
        _round_fp16(s, RNG, (ptr.to(tl.uint64) - STATE.to(tl.uint64)) // 2, ROUNDS, HW)
        if SR
        else s
    )
    tl.store(ptr, stored, mask)
    tl.store(OUT + begin * SO + (h * P + p) * SPLITS + split, value, p < P)


def decode(
    xbc,
    dt,
    a,
    d,
    bias,
    state,
    slots,
    cu,
    out,
    groups,
    rng=None,
    sr=False,
    rounds=10,
    hw=False,
):
    _, h, p, n = state.shape
    batch = slots.numel()
    if batch:
        block_n = min(triton.next_power_of_2(n), 256)
        splits = triton.cdiv(n, block_n)
        target = (
            torch.empty(
                (out.shape[0], h * p, splits), device=out.device, dtype=torch.float32
            )
            if splits > 1
            else out
        )
        kernel = (
            _decode_rounded
            if sr and runtime.device.vendor_name == "ascend"
            else _decode
        )
        kernel[lambda m: (batch * splits, h, triton.cdiv(p, m["BLOCK_P"]))](
            xbc,
            dt,
            a,
            d,
            bias,
            state,
            slots,
            cu,
            target,
            rng,
            sr,
            rounds,
            hw,
            h,
            p,
            n,
            groups,
            batch,
            xbc.stride(0),
            dt.stride(0),
            target.stride(0),
            state.stride(0),
            slots.stride(0),
            block_n,
            splits,
        )
        if splits > 1:
            reduce_decode(target, out, cu, slots, batch, skip_null=True)


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("mamba2_state_copy"), key=["SIZE"], warmup=2, rep=5
)
@triton.jit
def _gather(
    STATE,
    SLOTS,
    INITIAL,
    OUT,
    SIZE: tl.constexpr,
    STATE_STRIDE: tl.constexpr,
    HAS_INITIAL: tl.constexpr,
    SLOT_STRIDE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    req = tl.program_id(1).to(tl.int64)
    k = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    slot = tl.load(SLOTS + req * SLOT_STRIDE).to(tl.int64)
    valid = (slot > 0) & (tl.load(INITIAL + req) if HAS_INITIAL else False)
    value = tl.load(STATE + slot * STATE_STRIDE + k, (k < SIZE) & valid, other=0)
    tl.store(OUT + req * SIZE + k, value, k < SIZE)


def gather_initial(state, slots, initial):
    out = torch.empty(
        (slots.numel(), *state.shape[1:]), device=state.device, dtype=state.dtype
    )
    size = state.shape[1] * state.shape[2] * state.shape[3]
    if slots.numel():
        _gather[lambda m: (triton.cdiv(size, m["BLOCK"]), slots.numel())](
            state,
            slots,
            initial,
            out,
            size,
            state.stride(0),
            initial is not None,
            slots.stride(0),
        )
    return out


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("mamba2_state_copy"), key=["SIZE"], warmup=2, rep=5
)
@triton.jit
def _scatter(
    STATES,
    LAST,
    SLOTS,
    CU,
    CACHE,
    SIZE: tl.constexpr,
    CACHE_STRIDE: tl.constexpr,
    SLOT_STRIDE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    req = tl.program_id(1).to(tl.int64)
    slot = tl.load(SLOTS + req * SLOT_STRIDE).to(tl.int64)
    if slot > 0 and tl.load(CU + req + 1) > tl.load(CU + req):
        chunk = tl.load(LAST + req).to(tl.int64)
        k = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        value = tl.load(STATES + chunk * SIZE + k, k < SIZE, other=0)
        tl.store(CACHE + slot * CACHE_STRIDE + k, value, k < SIZE)


def scatter_final(states, last, slots, cu, cache):
    size = cache.shape[1] * cache.shape[2] * cache.shape[3]
    if slots.numel():
        _scatter[lambda m: (triton.cdiv(size, m["BLOCK"]), slots.numel())](
            states,
            last,
            slots,
            cu,
            cache,
            size,
            cache.stride(0),
            slots.stride(0),
        )


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("mamba2_state_copy"), key=["SIZE"], warmup=2, rep=5
)
@triton.jit
def _select_slots(
    TABLE,
    INDEX,
    OUT,
    STRIDE: tl.constexpr,
    COL_STRIDE: tl.constexpr,
    SIZE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    r = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    col = tl.load(INDEX + r, r < SIZE, other=0)
    slot = tl.load(TABLE + r * STRIDE + col * COL_STRIDE, r < SIZE, other=0)
    tl.store(OUT + r, slot, r < SIZE)


def select_slots(table, indices):
    out = torch.empty((table.shape[0],), device=table.device, dtype=table.dtype)
    _select_slots[lambda m: (triton.cdiv(out.numel(), m["BLOCK"]),)](
        table, indices, out, *table.stride(), out.numel()
    )
    return out


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("mamba2_state_copy"), key=["SIZE"], warmup=2, rep=5
)
@triton.jit
def _gather_conv_history(
    STATE,
    SLOTS,
    OUT,
    SIZE: tl.constexpr,
    LENGTH: tl.constexpr,
    S0: tl.constexpr,
    S1: tl.constexpr,
    S2: tl.constexpr,
    SLOT_STRIDE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    req = tl.program_id(1).to(tl.int64)
    k = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    slot = tl.load(SLOTS + req * SLOT_STRIDE).to(tl.int64)
    value = tl.load(
        STATE + slot * S0 + (k // LENGTH) * S1 + (k % LENGTH) * S2,
        (k < SIZE) & (slot > 0),
        other=0,
    )
    tl.store(OUT + (req + 1) * SIZE + k, value, k < SIZE)


def gather_conv_history(state, slots):
    out = torch.empty(
        (slots.numel() + 1, *state.shape[1:]), device=state.device, dtype=state.dtype
    )
    size = state.shape[1] * state.shape[2]
    _gather_conv_history[lambda m: (triton.cdiv(size, m["BLOCK"]), slots.numel())](
        state, slots, out, size, state.shape[2], *state.stride(), slots.stride(0)
    )
    return out


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("mamba2_state_copy"), key=["SIZE"], warmup=2, rep=5
)
@triton.jit
def _store_conv_prefill(
    X,
    HISTORY,
    TABLE,
    INIT_SLOTS,
    INITIAL,
    CU,
    FIRST,
    LAST,
    COMPUTED,
    CACHE,
    SIZE: tl.constexpr,
    LENGTH: tl.constexpr,
    HISTORY_LENGTH: tl.constexpr,
    INIT_STRIDE: tl.constexpr,
    SX: tl.constexpr,
    TS0: tl.constexpr,
    TS1: tl.constexpr,
    S0: tl.constexpr,
    S1: tl.constexpr,
    S2: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    APC: tl.constexpr,
    HAS_INITIAL: tl.constexpr,
    BLOCK: tl.constexpr,
):
    req, col = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    begin = tl.load(CU + req).to(tl.int64)
    end = tl.load(CU + req + 1).to(tl.int64)
    if end <= begin:
        return
    first = tl.load(FIRST + req) if APC else 0
    last = tl.load(LAST + req) if APC else 0
    if col < first or col > last:
        return
    if APC:
        computed = tl.load(COMPUTED + req)
        position = (
            end
            if col == last
            else begin + BLOCK_SIZE - computed % BLOCK_SIZE + (col - first) * BLOCK_SIZE
        )
        slot = tl.load(TABLE + req * TS0 + col * TS1).to(tl.int64)
    else:
        position = end
        slot = tl.load(TABLE + req * TS0).to(tl.int64)
    # Native prefill's short-sequence branch updates the input history slot.
    if col == last and end - begin < LENGTH:
        slot = tl.load(INIT_SLOTS + req * INIT_STRIDE).to(tl.int64)
    if slot <= 0:
        return
    k = tl.program_id(2).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    d, j = k // LENGTH, k % LENGTH
    src = position - LENGTH + j
    use_initial = tl.load(INITIAL + req) if HAS_INITIAL else False
    old = tl.load(
        HISTORY
        + (req + 1) * (SIZE // LENGTH) * HISTORY_LENGTH
        + d * HISTORY_LENGTH
        + src
        - begin
        + LENGTH,
        (k < SIZE) & (src < begin) & (src >= begin - LENGTH) & use_initial,
        other=0,
    )
    new = tl.load(X + src * SX + d, (k < SIZE) & (src >= begin) & (src < end), other=0)
    value = tl.where(src < begin, old, new)
    tl.store(CACHE + slot * S0 + d * S1 + j * S2, value, k < SIZE)


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("mamba2_state_copy"), key=["SIZE"], warmup=2, rep=5
)
@triton.jit
def _scatter_apc(
    STATES,
    LAST_CHUNK,
    TABLE,
    CU,
    FIRST,
    LAST,
    COMPUTED,
    CACHE,
    SIZE: tl.constexpr,
    CACHE_STRIDE: tl.constexpr,
    TS0: tl.constexpr,
    TS1: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    CHUNK_SIZE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    req, col = tl.program_id(1).to(tl.int64), tl.program_id(2).to(tl.int64)
    first, last = tl.load(FIRST + req), tl.load(LAST + req)
    if col < first or col > last or tl.load(CU + req + 1) <= tl.load(CU + req):
        return
    slot = tl.load(TABLE + req * TS0 + col * TS1).to(tl.int64)
    chunk = tl.load(LAST_CHUNK + req).to(tl.int64)
    if col != last:
        start = tl.load(LAST_CHUNK + req - 1) + 1 if req > 0 else 0
        offset = tl.load(COMPUTED + req) % BLOCK_SIZE
        chunk = (
            start
            + BLOCK_SIZE // CHUNK_SIZE
            - 1
            - offset // CHUNK_SIZE
            + (col - first) * (BLOCK_SIZE // CHUNK_SIZE)
        )
    k = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    value = tl.load(STATES + chunk * SIZE + k, (k < SIZE) & (slot > 0), other=0)
    tl.store(CACHE + slot * CACHE_STRIDE + k, value, (k < SIZE) & (slot > 0))


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("mamba2_conv_update"),
    key=["DIM", "WIDTH", "MAX_QUERY", "QUERY_BOUND", "CACHE_LEN", "APC", "SPEC"],
    restore_value=["STATE"],
    warmup=2,
    rep=5,
)
@triton.jit
def _conv_update_extended(
    X,
    W,
    BIAS,
    STATE,
    CU,
    TABLE,
    ACCEPTED,
    INIT_IDX,
    LAST_IDX,
    Y,
    DIM: tl.constexpr,
    WIDTH: tl.constexpr,
    MAX_QUERY: tl.constexpr,
    QUERY_BOUND: tl.constexpr,
    CACHE_LEN: tl.constexpr,
    SX: tl.constexpr,
    SW0: tl.constexpr,
    SW1: tl.constexpr,
    S0: tl.constexpr,
    S1: tl.constexpr,
    S2: tl.constexpr,
    TS0: tl.constexpr,
    TS1: tl.constexpr,
    APC: tl.constexpr,
    SPEC: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    SILU: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    req = tl.program_id(0).to(tl.int64)
    begin = tl.load(CU + req).to(tl.int64)
    end = tl.load(CU + req + 1).to(tl.int64)
    if end <= begin:
        return
    initial = tl.load(INIT_IDX + req) if APC else 0
    final = tl.load(LAST_IDX + req) if APC else 0
    slot = tl.load(TABLE + req * TS0 + initial * TS1).to(tl.int64)
    if slot <= 0:
        return
    dst = tl.load(TABLE + req * TS0 + final * TS1).to(tl.int64)
    accepted_offset = tl.load(ACCEPTED + req) - 1 if SPEC else 0
    d = tl.program_id(1).to(tl.int64) * BLOCK_D + tl.arange(0, BLOCK_D)
    t = tl.arange(0, triton.next_power_of_2(MAX_QUERY))
    acc = tl.full((triton.next_power_of_2(MAX_QUERY), BLOCK_D), 0, tl.float32)
    for k in tl.static_range(WIDTH):
        src = t - WIDTH + 1 + k
        src_active = (src[:, None] >= 0) & (t[:, None] < end - begin)
        safe_t = tl.where(src_active, begin + src[:, None], begin)
        new = (
            tl.load(
                X + safe_t * SX + d[None, :],
                src_active & (d[None, :] < DIM),
                other=0,
            )
            .to(STATE.dtype.element_ty)
            .to(tl.float32)
        )
        old_active = (src[:, None] < 0) & (t[:, None] < end - begin)
        old_pos = accepted_offset + src + WIDTH - 1
        safe_pos = tl.where(old_active, old_pos[:, None], 0)
        old = tl.load(
            STATE + slot * S0 + d[None, :] * S1 + safe_pos * S2,
            old_active & (d[None, :] < DIM),
            other=0,
        ).to(tl.float32)
        w = tl.load(W + d * SW0 + k * SW1, d < DIM, other=0).to(tl.float32)
        acc += (new + old) * w[None, :]
    if HAS_BIAS:
        acc += tl.load(BIAS + d, d < DIM, other=0).to(tl.float32)[None, :]
    if SILU:
        acc = acc * tl.sigmoid(acc)
    tl.store(
        Y + (begin + t[:, None]) * DIM + d[None, :],
        acc.to(STATE.dtype.element_ty).to(Y.dtype.element_ty),
        (t[:, None] < end - begin) & (d[None, :] < DIM),
    )
    j = tl.arange(0, triton.next_power_of_2(CACHE_LEN))
    # Match vLLM 0.24 causal_conv1d_update's varlen state update. Its
    # non-speculative effective history uses the block-table query bound.
    length = WIDTH - 2 + end - begin if SPEC else WIDTH - 1 - QUERY_BOUND + end - begin
    src = j - (WIDTH - 2) if SPEC else j - (WIDTH - 1 - QUERY_BOUND)
    hist = j + accepted_offset + 1 if SPEC else j + end - begin
    old = tl.load(
        STATE + slot * S0 + d[None, :] * S1 + hist[:, None] * S2,
        (j[:, None] < length) & (src[:, None] < 0) & (d[None, :] < DIM),
        other=0,
    )
    new_active = (
        (j[:, None] < length) & (src[:, None] >= 0) & (src[:, None] < end - begin)
    )
    safe_t2 = tl.where(new_active, begin + src[:, None], begin)
    new = tl.load(
        X + safe_t2 * SX + d[None, :],
        new_active & (d[None, :] < DIM),
        other=0,
    ).to(STATE.dtype.element_ty)
    value = tl.where(src[:, None] < 0, old, new)
    tl.debug_barrier()
    if S2 == 1:
        tl.store(
            STATE + dst * S0 + d[:, None] * S1 + j[None, :] * S2,
            tl.trans(value),
            (j[None, :] < length) & (d[:, None] < DIM) & (dst > 0),
        )
    else:
        tl.store(
            STATE + dst * S0 + d[None, :] * S1 + j[:, None] * S2,
            value,
            (j[:, None] < length) & (d[None, :] < DIM) & (dst > 0),
        )


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("mamba2_decode"),
    key=[
        "H",
        "P",
        "N",
        "G",
        "BATCH",
        "MAX_QUERY",
        "APC",
        "SPEC",
        "SPLITS",
        "SR",
        "ROUNDS",
        "HW",
    ],
    restore_value=["STATE"],
    warmup=2,
    rep=5,
)
@triton.jit
def _decode_scan(
    XBC,
    DT,
    A,
    D,
    BIAS,
    STATE,
    TABLE,
    CU,
    ACCEPTED,
    INIT_IDX,
    LAST_IDX,
    PREV_IDX,
    OUT,
    RNG,
    SR: tl.constexpr,
    ROUNDS: tl.constexpr,
    HW: tl.constexpr,
    H: tl.constexpr,
    P: tl.constexpr,
    N: tl.constexpr,
    G: tl.constexpr,
    BATCH: tl.constexpr,
    MAX_QUERY: tl.constexpr,
    SX: tl.constexpr,
    SDT: tl.constexpr,
    SO: tl.constexpr,
    CACHE_STRIDE: tl.constexpr,
    TS0: tl.constexpr,
    TS1: tl.constexpr,
    APC: tl.constexpr,
    SPEC: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SPLITS: tl.constexpr,
    BLOCK_P: tl.constexpr,
):
    req = (tl.program_id(0) // SPLITS).to(tl.int64)
    split = tl.program_id(0) % SPLITS
    h = tl.program_id(1).to(tl.int64)
    begin = tl.load(CU + req).to(tl.int64)
    end = tl.load(CU + req + 1).to(tl.int64)
    if begin == end:
        return
    srcbase = (
        tl.load(PREV_IDX + req)
        if APC and SPEC
        else (tl.load(INIT_IDX + req) if APC else 0)
    )
    dstbase = tl.load(LAST_IDX + req) if APC else 0
    accepted_idx = tl.maximum(tl.load(ACCEPTED + req) - 1, 0) if SPEC else 0
    slot = tl.load(TABLE + req * TS0 + (srcbase + accepted_idx) * TS1).to(tl.int64)
    p = tl.program_id(2).to(tl.int64) * BLOCK_P + tl.arange(0, BLOCK_P)
    n = split * BLOCK_N + tl.arange(0, BLOCK_N)
    g = h // (H // G)
    mask = (p[:, None] < P) & (n[None, :] < N)
    ptr = STATE + slot * CACHE_STRIDE + (h * P + p[:, None]) * N + n[None, :]
    state = tl.load(ptr, mask & (slot > 0), other=0).to(tl.float32)
    for step in range(end - begin):
        row = begin + step
        x = tl.load(XBC + row * SX + h * P + p, p < P, other=0).to(tl.float32)
        b = tl.load(XBC + row * SX + H * P + g * N + n, n < N, other=0).to(tl.float32)
        c = tl.load(XBC + row * SX + H * P + G * N + g * N + n, n < N, other=0).to(
            tl.float32
        )
        delta = softplus(
            tl.load(DT + row * SDT + h).to(tl.float32)
            + tl.load(BIAS + h).to(tl.float32)
        )
        state = (
            state * fast_exp(delta * tl.load(A + h).to(tl.float32))
            + (delta * b)[None, :] * x[:, None]
        )
        value = tl.sum(state * c[None, :], 1)
        if split == 0:
            value += x * tl.load(D + h).to(tl.float32)
        tl.store(OUT + row * SO + (h * P + p) * SPLITS + split, value, p < P)
        if SPEC:
            dst = tl.load(TABLE + req * TS0 + (dstbase + step) * TS1).to(tl.int64)
            target = STATE + dst * CACHE_STRIDE + (h * P + p[:, None]) * N + n[None, :]
            stored = (
                _round_fp16(
                    state,
                    RNG,
                    (target.to(tl.uint64) - STATE.to(tl.uint64)) // 2,
                    ROUNDS,
                    HW,
                )
                if SR
                else state
            )
            tl.store(target, stored, mask & (dst > 0) & (slot > 0))
    if not SPEC:
        dst = tl.load(TABLE + req * TS0 + dstbase * TS1).to(tl.int64)
        target = STATE + dst * CACHE_STRIDE + (h * P + p[:, None]) * N + n[None, :]
        stored = (
            _round_fp16(
                state,
                RNG,
                (target.to(tl.uint64) - STATE.to(tl.uint64)) // 2,
                ROUNDS,
                HW,
            )
            if SR
            else state
        )
        tl.store(target, stored, mask & (dst > 0) & (slot > 0))


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("mamba2_decode_reduce"),
    key=["FEATURES", "SPLITS"],
    warmup=2,
    rep=5,
)
@triton.jit
def _reduce_decode(
    PARTIAL,
    OUT,
    CU,
    SLOTS,
    FEATURES: tl.constexpr,
    SPLITS: tl.constexpr,
    SO: tl.constexpr,
    SLOT_STRIDE: tl.constexpr,
    SKIP_NULL: tl.constexpr,
    BLOCK: tl.constexpr,
    BLOCK_SPLITS: tl.constexpr,
):
    req = tl.program_id(0).to(tl.int64)
    if SKIP_NULL:
        if tl.load(SLOTS + req * SLOT_STRIDE) <= 0:
            return
    feature = tl.program_id(1).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    local = tl.arange(0, min(triton.next_power_of_2(SPLITS), BLOCK_SPLITS))
    begin = tl.load(CU + req).to(tl.int64)
    end = tl.load(CU + req + 1).to(tl.int64)
    for row in range(begin, end):
        acc = tl.full((BLOCK,), 0, tl.float32)
        for start in range(tl.cdiv(SPLITS, BLOCK_SPLITS)):
            split = start * BLOCK_SPLITS + local
            value = tl.load(
                PARTIAL + (row * FEATURES + feature[:, None]) * SPLITS + split[None, :],
                (feature[:, None] < FEATURES) & (split[None, :] < SPLITS),
                other=0,
            )
            acc += tl.sum(value, 1)
        tl.store(OUT + row * SO + feature, acc, feature < FEATURES)


def reduce_decode(partial, out, cu, slots, batch, skip_null=False):
    _reduce_decode[lambda m: (batch, triton.cdiv(out.shape[1], m["BLOCK"]))](
        partial,
        out,
        cu,
        slots,
        out.shape[1],
        partial.shape[2],
        out.stride(0),
        slots.stride(0),
        skip_null,
    )


# ssd bmm


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("mamba2_bmm_chunk_fwd"),
    key=["chunk_size", "K", "IS_CAUSAL"],
    warmup=2,
    rep=5,
)
@triton.jit(do_not_specialize=["num_chunks"])
def _bmm_chunk_fwd_kernel(
    # Pointers to matrices
    a_ptr,
    b_ptr,
    out_ptr,
    cu_chunk_seqlens_ptr,
    # Matrix dimensions
    chunk_size: tl.constexpr,
    K: tl.constexpr,
    ngroups: tl.constexpr,
    stride_a_seqlen: tl.int64,
    stride_a_head: tl.int64,
    stride_ak: tl.constexpr,
    stride_b_seqlen: tl.int64,
    stride_b_head: tl.int64,
    stride_bk: tl.constexpr,
    stride_out_chunk: tl.int64,
    stride_out_head: tl.int64,
    stride_outm: tl.int64,
    stride_outn: tl.constexpr,
    num_chunks,
    # Meta-parameters
    IS_CAUSAL: tl.constexpr,
    dot_dtype: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
):
    num_pid_m = tl.cdiv(chunk_size, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(chunk_size, BLOCK_SIZE_N)
    tile_mn = num_pid_m * num_pid_n
    work = tl.program_id(axis=0).to(tl.int64)
    pid_ch = work // tile_mn
    tile = work - pid_ch * tile_mn
    pid_c = pid_ch // ngroups
    pid_h = pid_ch - pid_c * ngroups
    pid_m = tile // num_pid_n
    pid_n = tile - pid_m * num_pid_n

    chunk_seqlen_start = tl.load(cu_chunk_seqlens_ptr + pid_c)
    chunk_seqlen_end = tl.load(cu_chunk_seqlens_ptr + pid_c + 1)

    a_ptr += chunk_seqlen_start * stride_a_seqlen + pid_h * stride_a_head
    b_ptr += chunk_seqlen_start * stride_b_seqlen + pid_h * stride_b_head

    offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    a_ptrs = a_ptr + (offs_m[:, None] * stride_a_seqlen + offs_k[None, :] * stride_ak)
    b_ptrs = b_ptr + (offs_k[:, None] * stride_bk + offs_n[None, :] * stride_b_seqlen)
    chunk_size_limit = chunk_seqlen_end - chunk_seqlen_start

    acc = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)

    # compute a * b.T
    for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
        a = tl.load(
            a_ptrs,
            mask=(offs_m[:, None] < chunk_size_limit)
            & (offs_k[None, :] < K - k * BLOCK_SIZE_K),
            other=0.0,
        ).to(dot_dtype)
        b = tl.load(
            b_ptrs,
            mask=(offs_k[:, None] < K - k * BLOCK_SIZE_K)
            & (offs_n[None, :] < chunk_size_limit),
            other=0.0,
        ).to(dot_dtype)
        acc += tl.dot(a, b)
        a_ptrs += BLOCK_SIZE_K * stride_ak
        b_ptrs += BLOCK_SIZE_K * stride_bk

    offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)

    out = acc.to(out_ptr.dtype.element_ty)
    out_ptr += pid_c * stride_out_chunk + pid_h * stride_out_head
    out_ptrs = out_ptr + (stride_outm * offs_m[:, None] + offs_n[None, :] * stride_outn)
    store_mask = (offs_m[:, None] < chunk_size) & (offs_n[None, :] < chunk_size)
    if IS_CAUSAL:
        store_mask = store_mask & (pid_n * BLOCK_SIZE_N < (pid_m + 1) * BLOCK_SIZE_M)
    tl.store(
        out_ptrs,
        out,
        mask=store_mask,
    )


def _bmm_chunk_fwd(a, b, chunk_size, cu_chunk_seqlens, causal=False, output_dtype=None):
    """
    Argument:
        a: (seqlen, ngroups, k)
        b: (seqlen, ngroups, k)
        chunk_size: int
        cu_chunk_seq_lens: (nchunks+1,)
        causal: if True, then out[i, j] for i > j will be arbitrary, only out[i, j] for i <= j are
            guaranteed to be correct.
    Return:
        out: (nchunks, ngroups, chunk_size, chunk_size)
    """
    seqlen, ngroups, k = a.shape
    assert b.shape == a.shape
    if a.stride(-1) != 1 and a.stride(0) != 1:
        a = a.contiguous()
    if b.stride(-1) != 1 and b.stride(0) != 1:
        b = b.contiguous()

    nchunks = len(cu_chunk_seqlens) - 1
    # Allocates output.
    out_dtype = a.dtype if output_dtype is None else output_dtype
    out = torch.empty(
        (nchunks, ngroups, chunk_size, chunk_size), device=a.device, dtype=out_dtype
    )
    dot_dtype = (
        tl.bfloat16
        if a.dtype == torch.bfloat16 or b.dtype == torch.bfloat16
        else (
            tl.float16
            if a.dtype == torch.float16 or b.dtype == torch.float16
            else tl.float32
        )
    )
    grid = lambda META: (
        triton.cdiv(chunk_size, META["BLOCK_SIZE_M"])
        * triton.cdiv(chunk_size, META["BLOCK_SIZE_N"])
        * nchunks
        * ngroups,
    )
    with _device_fn.device(a.device.index):
        _bmm_chunk_fwd_kernel[grid](
            a_ptr=a,
            b_ptr=b,
            out_ptr=out,
            cu_chunk_seqlens_ptr=cu_chunk_seqlens,
            chunk_size=chunk_size,
            K=k,
            ngroups=ngroups,
            stride_a_seqlen=a.stride(0),
            stride_a_head=a.stride(1),
            stride_ak=a.stride(2),
            stride_b_seqlen=b.stride(0),
            stride_b_head=b.stride(1),
            stride_bk=b.stride(2),
            stride_out_chunk=out.stride(0),
            stride_out_head=out.stride(1),
            stride_outm=out.stride(-2),
            stride_outn=out.stride(-1),
            num_chunks=nchunks,
            IS_CAUSAL=causal,
            dot_dtype=dot_dtype,
        )
    return out


# ssd chunk state


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("mamba2_chunk_cumsum_fwd"),
    key=["chunk_size", "nheads"],
    warmup=2,
    rep=5,
)
@triton.jit
def _chunk_cumsum_fwd_kernel(
    # Pointers to matrices
    dt_ptr,
    A_ptr,
    dt_bias_ptr,
    dt_out_ptr,
    dA_cumsum_ptr,
    cu_chunk_seqlens_ptr,
    # Matrix dimension
    nheads: tl.constexpr,
    chunk_size: tl.constexpr,
    dt_min: tl.constexpr,
    dt_max: tl.constexpr,
    # Strides
    stride_dt_seqlen: tl.int64,
    stride_dt_head: tl.constexpr,
    stride_A_head: tl.constexpr,
    stride_dt_bias_head: tl.constexpr,
    stride_dt_out_head: tl.int64,
    stride_dt_out_chunk: tl.int64,
    stride_dt_out_csize: tl.constexpr,
    stride_dA_cs_head: tl.int64,
    stride_dA_cs_chunk: tl.int64,
    stride_dA_cs_csize: tl.constexpr,
    # Meta-parameters
    DT_SOFTPLUS: tl.constexpr,
    HAS_DT_BIAS: tl.constexpr,
    BLOCK_SIZE_H: tl.constexpr,
    BLOCK_SIZE_CHUNK: tl.constexpr,
):
    # if dt is long, may cause problems, so use 64 bit
    # https://github.com/triton-lang/triton/issues/1058
    pid_c = tl.program_id(axis=0).to(tl.int64)
    pid_h = tl.program_id(axis=1)

    chunk_seqlen_start = tl.load(cu_chunk_seqlens_ptr + pid_c)
    chunk_seqlen_end = tl.load(cu_chunk_seqlens_ptr + pid_c + 1)

    dt_ptr += chunk_seqlen_start * stride_dt_seqlen
    dt_out_ptr += pid_c * stride_dt_out_chunk
    dA_cumsum_ptr += pid_c * stride_dA_cs_chunk

    offs_h = pid_h * BLOCK_SIZE_H + tl.arange(0, BLOCK_SIZE_H)
    A_ptrs = A_ptr + offs_h * stride_A_head
    chunk_size_limit = chunk_seqlen_end - chunk_seqlen_start
    if HAS_DT_BIAS:
        dt_bias = tl.load(
            dt_bias_ptr + offs_h * stride_dt_bias_head, mask=offs_h < nheads, other=0.0
        ).to(tl.float32)
    A = tl.load(A_ptrs, mask=offs_h < nheads, other=0.0).to(tl.float32)
    carry = tl.full((BLOCK_SIZE_H,), 0, tl.float32)
    # Bound the scan's live tile independently of the scheduler's SSD chunk size.
    for start in range(tl.cdiv(chunk_size, BLOCK_SIZE_CHUNK)):
        local = tl.arange(0, BLOCK_SIZE_CHUNK)
        offs_c = start * BLOCK_SIZE_CHUNK + local
        dt = tl.load(
            dt_ptr
            + offs_h[:, None] * stride_dt_head
            + offs_c[None, :] * stride_dt_seqlen,
            (offs_h[:, None] < nheads) & (offs_c[None, :] < chunk_size_limit),
            other=0.0,
        ).to(tl.float32)
        if HAS_DT_BIAS:
            dt += dt_bias[:, None]
        if DT_SOFTPLUS:
            dt = tl.where(dt <= 20.0, softplus(dt), dt)
        dt = tl.clamp(dt, dt_min, dt_max)
        dt = tl.where(
            (offs_h[:, None] < nheads) & (offs_c[None, :] < chunk_size_limit), dt, 0.0
        )
        tl.store(
            dt_out_ptr
            + offs_h[:, None] * stride_dt_out_head
            + offs_c[None, :] * stride_dt_out_csize,
            dt,
            (offs_h[:, None] < nheads) & (offs_c[None, :] < chunk_size),
        )
        dA_cs = tl.cumsum(dt * A[:, None], axis=1) + carry[:, None]
        tl.store(
            dA_cumsum_ptr
            + offs_h[:, None] * stride_dA_cs_head
            + offs_c[None, :] * stride_dA_cs_csize,
            dA_cs,
            (offs_h[:, None] < nheads) & (offs_c[None, :] < chunk_size),
        )
        carry = tl.sum(tl.where(local[None, :] == BLOCK_SIZE_CHUNK - 1, dA_cs, 0.0), 1)


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("mamba2_chunk_state_fwd"),
    key=["hdim", "dstate", "chunk_size"],
    warmup=2,
    rep=5,
)
@triton.jit
def _chunk_state_fwd_kernel(
    # Pointers to matrices
    x_ptr,
    b_ptr,
    states_ptr,
    dt_ptr,
    dA_cumsum_ptr,
    cu_chunk_seqlens_ptr,
    # Matrix dimensions
    hdim: tl.constexpr,
    dstate: tl.constexpr,
    chunk_size: tl.constexpr,
    nheads_ngroups_ratio: tl.constexpr,
    # Strides
    stride_x_seqlen: tl.int64,
    stride_x_head: tl.int64,
    stride_x_hdim: tl.constexpr,
    stride_b_seqlen: tl.int64,
    stride_b_head: tl.int64,
    stride_b_dstate: tl.constexpr,
    stride_states_chunk: tl.int64,
    stride_states_head: tl.int64,
    stride_states_hdim: tl.int64,
    stride_states_dstate: tl.constexpr,
    stride_dt_head: tl.int64,
    stride_dt_chunk: tl.int64,
    stride_dt_csize: tl.constexpr,
    stride_dA_cs_head: tl.int64,
    stride_dA_cs_chunk: tl.int64,
    stride_dA_cs_csize: tl.constexpr,
    # Meta-parameters
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
):
    pid_c = tl.program_id(axis=1).to(tl.int64)
    pid_h = tl.program_id(axis=2)
    num_pid_n = tl.cdiv(dstate, BLOCK_SIZE_N)
    pid_m = tl.program_id(axis=0) // num_pid_n
    pid_n = tl.program_id(axis=0) % num_pid_n
    chunk_seqlen_start = tl.load(cu_chunk_seqlens_ptr + pid_c)
    chunk_seqlen_end = tl.load(cu_chunk_seqlens_ptr + pid_c + 1)
    b_ptr += (
        chunk_seqlen_start * stride_b_seqlen
        + (pid_h // nheads_ngroups_ratio) * stride_b_head
    )
    x_ptr += chunk_seqlen_start * stride_x_seqlen + pid_h * stride_x_head
    dt_ptr += pid_c * stride_dt_chunk + pid_h * stride_dt_head
    dA_cumsum_ptr += pid_c * stride_dA_cs_chunk + pid_h * stride_dA_cs_head

    offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    x_ptrs = x_ptr + (
        offs_m[:, None] * stride_x_hdim + offs_k[None, :] * stride_x_seqlen
    )
    b_ptrs = b_ptr + (
        offs_n[None, :] * stride_b_dstate + offs_k[:, None] * stride_b_seqlen
    )
    dt_ptrs = dt_ptr + offs_k * stride_dt_csize
    dA_cs_last = tl.load(dA_cumsum_ptr + (chunk_size - 1) * stride_dA_cs_csize).to(
        tl.float32
    )
    dA_cumsum_ptrs = dA_cumsum_ptr + offs_k * stride_dA_cs_csize

    chunk_size_limit = chunk_seqlen_end - chunk_seqlen_start

    acc = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    for k in range(0, chunk_size_limit, BLOCK_SIZE_K):
        x = tl.load(
            x_ptrs,
            mask=(offs_m[:, None] < hdim) & (offs_k[None, :] < chunk_size_limit - k),
            other=0.0,
        )
        b = tl.load(
            b_ptrs,
            mask=(offs_k[:, None] < chunk_size_limit - k) & (offs_n[None, :] < dstate),
            other=0.0,
        ).to(tl.float32)
        dA_cs_k = tl.load(
            dA_cumsum_ptrs, mask=offs_k < chunk_size_limit - k, other=0.0
        ).to(tl.float32)
        dt_k = tl.load(dt_ptrs, mask=offs_k < chunk_size_limit - k, other=0.0).to(
            tl.float32
        )
        scale = fast_exp(tl.minimum(dA_cs_last - dA_cs_k, 0.0)) * dt_k
        b *= scale[:, None]
        b = b.to(x_ptr.dtype.element_ty)
        acc += tl.dot(x, b)

        x_ptrs += BLOCK_SIZE_K * stride_x_seqlen
        b_ptrs += BLOCK_SIZE_K * stride_b_seqlen
        dt_ptrs += BLOCK_SIZE_K * stride_dt_csize
        dA_cumsum_ptrs += BLOCK_SIZE_K * stride_dA_cs_csize

    states = acc.to(states_ptr.dtype.element_ty)

    states_ptr += pid_c * stride_states_chunk + pid_h * stride_states_head
    offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    states_ptrs = states_ptr + (
        offs_m[:, None] * stride_states_hdim + offs_n[None, :] * stride_states_dstate
    )
    c_mask = (offs_m[:, None] < hdim) & (offs_n[None, :] < dstate)
    tl.store(states_ptrs, states, mask=c_mask)


def _chunk_cumsum_fwd(
    dt,
    A,
    chunk_size,
    cu_chunk_seqlens,
    dt_bias=None,
    dt_softplus=False,
    dt_limit=(0.0, float("inf")),
):
    seqlen, nheads = dt.shape
    assert A.shape == (nheads,)
    if dt_bias is not None:
        assert dt_bias.shape == (nheads,)
    nchunks = cu_chunk_seqlens.shape[0] - 1
    dt_out = torch.empty(
        nheads, nchunks, chunk_size, device=dt.device, dtype=torch.float32
    )
    dA_cumsum = torch.empty(
        nheads, nchunks, chunk_size, device=dt.device, dtype=torch.float32
    )
    grid_chunk_cs = lambda META: (nchunks, triton.cdiv(nheads, META["BLOCK_SIZE_H"]))
    with _device_fn.device(dt.device.index):
        _chunk_cumsum_fwd_kernel[grid_chunk_cs](
            dt_ptr=dt,
            A_ptr=A,
            dt_bias_ptr=dt_bias,
            dt_out_ptr=dt_out,
            dA_cumsum_ptr=dA_cumsum,
            cu_chunk_seqlens_ptr=cu_chunk_seqlens,
            nheads=nheads,
            chunk_size=chunk_size,
            dt_min=dt_limit[0],
            dt_max=dt_limit[1],
            stride_dt_seqlen=dt.stride(0),
            stride_dt_head=dt.stride(1),
            stride_A_head=A.stride(0),
            stride_dt_bias_head=dt_bias.stride(0) if dt_bias is not None else 0,
            stride_dt_out_head=dt_out.stride(0),
            stride_dt_out_chunk=dt_out.stride(1),
            stride_dt_out_csize=dt_out.stride(2),
            stride_dA_cs_head=dA_cumsum.stride(0),
            stride_dA_cs_chunk=dA_cumsum.stride(1),
            stride_dA_cs_csize=dA_cumsum.stride(2),
            DT_SOFTPLUS=dt_softplus,
            HAS_DT_BIAS=dt_bias is not None,
            BLOCK_SIZE_CHUNK=min(triton.next_power_of_2(chunk_size), 256),
        )
    return dA_cumsum, dt_out


def _chunk_state_fwd(
    B, x, dt, dA_cumsum, cu_chunk_seqlens, states=None, states_in_fp32=True
):
    seqlen, nheads, headdim = x.shape
    _, nchunks, chunk_size = dt.shape
    _, ngroups, dstate = B.shape
    assert nheads % ngroups == 0
    assert B.shape == (seqlen, ngroups, dstate)
    assert dt.shape == (nheads, nchunks, chunk_size)
    assert dA_cumsum.shape == dt.shape

    if states is not None:
        assert states.shape == (nchunks, nheads, headdim, dstate)
    else:
        states_dtype = torch.float32 if states_in_fp32 else B.dtype
        states = torch.empty(
            (nchunks, nheads, headdim, dstate), device=x.device, dtype=states_dtype
        )

    grid = lambda META: (
        triton.cdiv(headdim, META["BLOCK_SIZE_M"])
        * triton.cdiv(dstate, META["BLOCK_SIZE_N"]),
        nchunks,
        nheads,
    )
    with _device_fn.device(x.device.index):
        _chunk_state_fwd_kernel[grid](
            x_ptr=x,
            b_ptr=B,
            states_ptr=states,
            dt_ptr=dt,
            dA_cumsum_ptr=dA_cumsum,
            cu_chunk_seqlens_ptr=cu_chunk_seqlens,
            hdim=headdim,
            dstate=dstate,
            chunk_size=chunk_size,
            nheads_ngroups_ratio=nheads // ngroups,
            stride_x_seqlen=x.stride(0),
            stride_x_head=x.stride(1),
            stride_x_hdim=x.stride(2),
            stride_b_seqlen=B.stride(0),
            stride_b_head=B.stride(1),
            stride_b_dstate=B.stride(2),
            stride_states_chunk=states.stride(0),
            stride_states_head=states.stride(1),
            stride_states_hdim=states.stride(2),
            stride_states_dstate=states.stride(3),
            stride_dt_head=dt.stride(0),
            stride_dt_chunk=dt.stride(1),
            stride_dt_csize=dt.stride(2),
            stride_dA_cs_head=dA_cumsum.stride(0),
            stride_dA_cs_chunk=dA_cumsum.stride(1),
            stride_dA_cs_csize=dA_cumsum.stride(2),
        )
    return states


# ssd state passing


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("mamba2_state_passing_fwd"),
    key=["dim"],
    warmup=2,
    rep=5,
)
@triton.jit
def _state_passing_fwd_kernel(
    # Pointers to matrices
    states_ptr,
    out_ptr,
    dA_cs_ptr,
    initstates_ptr,
    last_chunk_indices_ptr,
    # Matrix dimensions
    dim: tl.constexpr,
    chunk_size: tl.constexpr,
    # Strides
    stride_states_chunk: tl.int64,
    stride_states_head: tl.int64,
    stride_states_dim: tl.constexpr,
    stride_out_chunk: tl.int64,
    stride_out_head: tl.int64,
    stride_out_dim: tl.constexpr,
    stride_dA_cs_head: tl.int64,
    stride_dA_cs_chunk: tl.int64,
    stride_dA_cs_csize: tl.constexpr,
    stride_initstates_batch: tl.int64,
    stride_initstates_head: tl.int64,
    stride_initstates_dim: tl.constexpr,
    # Meta-parameters
    HAS_INITSTATES: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid_m = tl.program_id(axis=0)
    pid_b = tl.program_id(axis=1)
    pid_h = tl.program_id(axis=2)

    # Derive this sequence's chunk range from last_chunk_indices
    chunk_end = tl.load(last_chunk_indices_ptr + pid_b) + 1
    chunk_start = (
        tl.load(last_chunk_indices_ptr + pid_b - 1, mask=pid_b > 0, other=-1) + 1
    )

    # Offset pointers to this sequence's first chunk
    states_ptr += chunk_start * stride_states_chunk + pid_h * stride_states_head
    dA_cs_ptr += (
        pid_h * stride_dA_cs_head
        + chunk_start * stride_dA_cs_chunk
        + (chunk_size - 1) * stride_dA_cs_csize
    )
    out_ptr += chunk_start * stride_out_chunk + pid_h * stride_out_head

    offs_m = pid_m * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    states_ptrs = states_ptr + offs_m * stride_states_dim
    out_ptrs = out_ptr + offs_m * stride_out_dim

    # Load initial state once - no per-chunk branching needed
    if HAS_INITSTATES:
        initstates_ptrs = (
            initstates_ptr
            + pid_b * stride_initstates_batch
            + pid_h * stride_initstates_head
            + offs_m * stride_initstates_dim
        )
        states = tl.load(initstates_ptrs, mask=offs_m < dim, other=0.0).to(tl.float32)
    else:
        states = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)

    # Loop over only this sequence's chunks - branchless
    nchunks_this_seq = chunk_end - chunk_start
    for _ in range(nchunks_this_seq):
        new_states = tl.load(states_ptrs, mask=offs_m < dim, other=0.0).to(tl.float32)
        dA_cs = tl.load(dA_cs_ptr).to(tl.float32)
        states = fast_exp(dA_cs) * states + new_states
        tl.store(out_ptrs, states, mask=offs_m < dim)

        states_ptrs += stride_states_chunk
        dA_cs_ptr += stride_dA_cs_chunk
        out_ptrs += stride_out_chunk


def _state_passing_fwd(
    states,
    dA_cumsum,
    last_chunk_indices,
    initial_states=None,
    out_dtype=None,
):
    nchunks, nheads, dim = states.shape
    chunk_size = dA_cumsum.shape[-1]
    batch = last_chunk_indices.shape[0]
    assert dA_cumsum.shape == (nheads, nchunks, chunk_size)
    out_dtype = states.dtype if out_dtype is None else out_dtype
    out = torch.empty((nchunks, nheads, dim), device=states.device, dtype=out_dtype)

    initial_states_strides = (
        (initial_states.stride(0), initial_states.stride(1), initial_states.stride(2))
        if initial_states is not None
        else (0, 0, 0)
    )

    grid = lambda META: (triton.cdiv(dim, META["BLOCK_SIZE"]), batch, nheads)
    with _device_fn.device(states.device.index):
        _state_passing_fwd_kernel[grid](
            states_ptr=states,
            out_ptr=out,
            dA_cs_ptr=dA_cumsum,
            initstates_ptr=initial_states,
            last_chunk_indices_ptr=last_chunk_indices,
            dim=dim,
            chunk_size=chunk_size,
            stride_states_chunk=states.stride(0),
            stride_states_head=states.stride(1),
            stride_states_dim=states.stride(2),
            stride_out_chunk=out.stride(0),
            stride_out_head=out.stride(1),
            stride_out_dim=out.stride(2),
            stride_dA_cs_head=dA_cumsum.stride(0),
            stride_dA_cs_chunk=dA_cumsum.stride(1),
            stride_dA_cs_csize=dA_cumsum.stride(2),
            stride_initstates_batch=initial_states_strides[0],
            stride_initstates_head=initial_states_strides[1],
            stride_initstates_dim=initial_states_strides[2],
            HAS_INITSTATES=initial_states is not None,
        )
    return out


# ssd chunk scan

TRITON_22 = version.parse(triton.__version__) >= version.parse("2.2.0")


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("mamba2_chunk_scan_fwd"),
    key=["chunk_size", "hdim", "dstate", "IS_CAUSAL"],
    warmup=2,
    rep=5,
)
@triton.jit
def _chunk_scan_fwd_kernel(
    # Pointers to matrices
    cb_ptr,
    x_ptr,
    z_ptr,
    out_ptr,
    dt_ptr,
    dA_cumsum_ptr,
    seq_idx_ptr,
    C_ptr,
    states_ptr,
    D_ptr,
    initstates_ptr,
    cu_chunk_seqlens_ptr,
    # Matrix dimensions
    chunk_size: tl.constexpr,
    hdim: tl.constexpr,
    dstate: tl.constexpr,
    nheads_ngroups_ratio: tl.constexpr,
    # Strides
    stride_cb_chunk: tl.int64,
    stride_cb_head: tl.int64,
    stride_cb_csize_m: tl.int64,
    stride_cb_csize_k: tl.constexpr,
    stride_x_seqlen: tl.int64,
    stride_x_head: tl.int64,
    stride_x_hdim: tl.constexpr,
    stride_z_seqlen: tl.int64,
    stride_z_head: tl.int64,
    stride_z_hdim: tl.constexpr,
    stride_out_seqlen: tl.int64,
    stride_out_head: tl.int64,
    stride_out_hdim: tl.constexpr,
    stride_dt_chunk: tl.int64,
    stride_dt_head: tl.int64,
    stride_dt_csize: tl.constexpr,
    stride_dA_cs_chunk: tl.int64,
    stride_dA_cs_head: tl.int64,
    stride_dA_cs_csize: tl.constexpr,
    stride_seq_idx_chunk: tl.constexpr,
    stride_C_seqlen: tl.int64,
    stride_C_head: tl.int64,
    stride_C_dstate: tl.constexpr,
    stride_states_chunk: tl.int64,
    stride_states_head: tl.int64,
    stride_states_hdim: tl.int64,
    stride_states_dstate: tl.constexpr,
    stride_init_states_batch: tl.int64,
    stride_init_states_head: tl.int64,
    stride_init_states_hdim: tl.int64,
    stride_init_states_dstate: tl.constexpr,
    stride_D_head: tl.constexpr,
    # Meta-parameters
    IS_CAUSAL: tl.constexpr,
    HAS_D: tl.constexpr,
    D_HAS_HDIM: tl.constexpr,
    HAS_Z: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    BLOCK_SIZE_DSTATE: tl.constexpr,
    IS_TRITON_22: tl.constexpr,
    HAS_INITSTATES: tl.constexpr,
):
    pid_c = tl.program_id(axis=1).to(tl.int64)
    pid_h = tl.program_id(axis=2)
    num_pid_n = tl.cdiv(hdim, BLOCK_SIZE_N)
    pid_m = tl.program_id(axis=0) // num_pid_n
    pid_n = tl.program_id(axis=0) % num_pid_n
    cb_ptr += pid_c * stride_cb_chunk + (pid_h // nheads_ngroups_ratio) * stride_cb_head
    chunk_seqlen_start = tl.load(cu_chunk_seqlens_ptr + pid_c)
    chunk_seqlen_end = tl.load(cu_chunk_seqlens_ptr + pid_c + 1)
    x_ptr += chunk_seqlen_start * stride_x_seqlen + pid_h * stride_x_head
    dt_ptr += pid_c * stride_dt_chunk + pid_h * stride_dt_head
    dA_cumsum_ptr += pid_c * stride_dA_cs_chunk + pid_h * stride_dA_cs_head
    C_ptr += (
        chunk_seqlen_start * stride_C_seqlen
        + (pid_h // nheads_ngroups_ratio) * stride_C_head
    )

    # M-block offsets and prev states
    #  - logic in next block may override these if there is an active offset
    offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)

    seq_idx_ptr += pid_c * stride_seq_idx_chunk
    seq_idx = tl.load(seq_idx_ptr)
    seq_idx_prev = tl.load(
        seq_idx_ptr - stride_seq_idx_chunk, mask=pid_c >= 1, other=-1
    )

    if HAS_INITSTATES and (seq_idx != seq_idx_prev):
        prev_states_ptr = (
            initstates_ptr
            + seq_idx * stride_init_states_batch
            + pid_h * stride_init_states_head
        )
        prev_states_hdim = stride_init_states_hdim
        prev_states_dstate = stride_init_states_dstate
    else:
        prev_states_ptr = (
            states_ptr + (pid_c - 1) * stride_states_chunk + pid_h * stride_states_head
        )
        prev_states_hdim = stride_states_hdim
        prev_states_dstate = stride_states_dstate

    chunk_size_limit = chunk_seqlen_end - chunk_seqlen_start

    offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    dA_cs_m = tl.load(
        dA_cumsum_ptr + offs_m * stride_dA_cs_csize, mask=offs_m < chunk_size, other=0.0
    ).to(tl.float32)

    acc = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)

    offs_out_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_out_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)

    # Faster to just do 1 iteration with larger BLOCK_SIZE_K, up to block size 128
    offs_k_dstate = tl.arange(
        0, BLOCK_SIZE_DSTATE if BLOCK_SIZE_DSTATE <= 128 else BLOCK_SIZE_K
    )
    C_ptrs = C_ptr + (
        offs_m[:, None] * stride_C_seqlen + offs_k_dstate[None, :] * stride_C_dstate
    )

    scale_m = fast_exp(dA_cs_m)
    if BLOCK_SIZE_DSTATE <= 128:
        C = tl.load(
            C_ptrs,
            mask=(offs_m[:, None] < chunk_size_limit)
            & (offs_k_dstate[None, :] < dstate),
            other=0.0,
        )

        if not HAS_INITSTATES and (seq_idx != seq_idx_prev):
            # if no init states AND starting a new sequence, we need zeros
            prev_states = tl.zeros(
                (BLOCK_SIZE_DSTATE, BLOCK_SIZE_N), dtype=C_ptr.dtype.element_ty
            )
        else:
            # otherwise read the previous state
            prev_states_ptrs = (
                prev_states_ptr
                + offs_n[None, :] * prev_states_hdim
                + offs_k_dstate[:, None] * prev_states_dstate
            )
            prev_states = tl.load(
                prev_states_ptrs,
                mask=(offs_k_dstate[:, None] < dstate) & (offs_n[None, :] < hdim),
                other=0.0,
            )
            prev_states = prev_states.to(C_ptr.dtype.element_ty)

        acc = tl.dot(C, prev_states) * scale_m[:, None]

    else:
        prev_states_ptrs = (
            prev_states_ptr
            + offs_n[None, :] * prev_states_hdim
            + offs_k_dstate[:, None] * prev_states_dstate
        )
        for k in range(0, dstate, BLOCK_SIZE_K):
            C = tl.load(
                C_ptrs,
                mask=(offs_m[:, None] < chunk_size_limit)
                & (offs_k_dstate[None, :] < dstate - k),
                other=0.0,
            )
            if not HAS_INITSTATES and (seq_idx != seq_idx_prev):
                prev_states = tl.zeros(
                    (BLOCK_SIZE_K, BLOCK_SIZE_N), dtype=C_ptr.dtype.element_ty
                )
            else:
                prev_states = tl.load(
                    prev_states_ptrs,
                    mask=(offs_k_dstate[:, None] < dstate - k)
                    & (offs_n[None, :] < hdim),
                    other=0.0,
                )
                prev_states = prev_states.to(C_ptr.dtype.element_ty)
            acc += tl.dot(C, prev_states)
            C_ptrs += BLOCK_SIZE_K
            prev_states_ptrs += BLOCK_SIZE_K
        acc *= scale_m[:, None]

    offs_k = tl.arange(0, BLOCK_SIZE_K)
    cb_ptrs = cb_ptr + (
        offs_m[:, None] * stride_cb_csize_m + offs_k[None, :] * stride_cb_csize_k
    )
    x_ptrs = x_ptr + (
        offs_k[:, None] * stride_x_seqlen + offs_n[None, :] * stride_x_hdim
    )
    dt_ptrs = dt_ptr + offs_k * stride_dt_csize
    dA_cumsum_ptrs = dA_cumsum_ptr + offs_k * stride_dA_cs_csize
    K_MAX = (
        chunk_size_limit
        if not IS_CAUSAL
        else min((pid_m + 1) * BLOCK_SIZE_M, chunk_size_limit)
    )
    for k in range(0, K_MAX, BLOCK_SIZE_K):
        cb = tl.load(
            cb_ptrs,
            mask=(offs_m[:, None] < chunk_size) & (offs_k[None, :] < chunk_size - k),
            other=0.0,
        ).to(tl.float32)
        dA_cs_k = tl.load(dA_cumsum_ptrs, mask=offs_k < chunk_size - k, other=0.0).to(
            tl.float32
        )
        # If there's seq_idx, we already set cb[i, j] = 0 for seq_idx[i] != seq_idx[j].
        # So we don't need masking wrt seq_idx here.
        cb *= fast_exp(tl.minimum(dA_cs_m[:, None] - dA_cs_k[None, :], 0.0))
        dt_k = tl.load(dt_ptrs, mask=offs_k < chunk_size - k, other=0.0).to(tl.float32)
        cb *= dt_k
        if IS_CAUSAL:
            mask = offs_m[:, None] >= k + offs_k[None, :]
            cb = tl.where(mask, cb, 0.0)
        cb = cb.to(x_ptr.dtype.element_ty)
        x = tl.load(
            x_ptrs,
            mask=(offs_k[:, None] < chunk_size_limit - k) & (offs_n[None, :] < hdim),
            other=0.0,
        )
        acc += tl.dot(cb, x)
        cb_ptrs += BLOCK_SIZE_K * stride_cb_csize_k
        x_ptrs += BLOCK_SIZE_K * stride_x_seqlen
        dt_ptrs += BLOCK_SIZE_K * stride_dt_csize
        dA_cumsum_ptrs += BLOCK_SIZE_K * stride_dA_cs_csize

    offs_out_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_out_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)

    if HAS_D:
        if D_HAS_HDIM:
            D = tl.load(
                D_ptr + pid_h * stride_D_head + offs_n, mask=offs_n < hdim, other=0.0
            ).to(tl.float32)
        else:
            D = tl.load(D_ptr + pid_h * stride_D_head).to(tl.float32)
        x_residual = tl.load(
            x_ptr
            + (offs_m[:, None] * stride_x_seqlen + offs_n[None, :] * stride_x_hdim),
            mask=(offs_m[:, None] < chunk_size_limit) & (offs_n[None, :] < hdim),
            other=0.0,
        ).to(tl.float32)
        acc += x_residual * D

    if HAS_Z:
        z_ptr += chunk_seqlen_start * stride_z_seqlen + pid_h * stride_z_head
        z_ptrs = z_ptr + (
            stride_z_seqlen * offs_out_m[:, None] + stride_z_hdim * offs_out_n[None, :]
        )
        z = tl.load(
            z_ptrs,
            mask=(offs_out_m[:, None] < chunk_size_limit)
            & (offs_out_n[None, :] < hdim),
            other=0.0,
        ).to(tl.float32)
        acc *= z * tl.sigmoid(z)

    out_ptr += chunk_seqlen_start * stride_out_seqlen + pid_h * stride_out_head
    out_ptrs = out_ptr + (
        stride_out_seqlen * offs_out_m[:, None] + offs_out_n[None, :] * stride_out_hdim
    )
    tl.store(
        out_ptrs,
        acc,
        mask=(offs_out_m[:, None] < chunk_size_limit) & (offs_out_n[None, :] < hdim),
    )


def _chunk_scan_fwd(
    cb,
    x,
    dt,
    dA_cumsum,
    C,
    states,
    cu_chunk_seqlens,
    out,
    seq_idx,
    D=None,
    z=None,
    initial_states=None,
):
    assert seq_idx is not None, "this implementation requires seq_idx"

    seqlen, nheads, headdim = x.shape
    _, nchunks, chunk_size = dt.shape
    _, ngroups, dstate = C.shape
    assert nheads % ngroups == 0
    assert C.shape == (seqlen, ngroups, dstate)
    assert cb.shape == (nchunks, ngroups, chunk_size, chunk_size)
    if D is not None:
        assert D.shape == (nheads, headdim) or D.shape == (nheads,)
    if z is not None:
        assert z.shape == x.shape
    assert dt.shape == (nheads, nchunks, chunk_size)
    assert dA_cumsum.shape == (nheads, nchunks, chunk_size)
    assert states.shape == (nchunks, nheads, headdim, dstate)
    assert seq_idx.shape == (nchunks,)

    grid = lambda META: (
        triton.cdiv(chunk_size, META["BLOCK_SIZE_M"])
        * triton.cdiv(headdim, META["BLOCK_SIZE_N"]),
        nchunks,
        nheads,
    )

    z_strides = (z.stride(0), z.stride(1), z.stride(2)) if z is not None else (0, 0, 0)
    initial_states_strides = (
        (
            initial_states.stride(0),
            initial_states.stride(1),
            initial_states.stride(2),
            initial_states.stride(3),
        )
        if initial_states is not None
        else (0, 0, 0, 0)
    )

    _chunk_scan_fwd_kernel[grid](
        cb_ptr=cb,
        x_ptr=x,
        z_ptr=z,
        out_ptr=out,
        dt_ptr=dt,
        dA_cumsum_ptr=dA_cumsum,
        seq_idx_ptr=seq_idx,
        C_ptr=C,
        states_ptr=states,
        D_ptr=D,
        initstates_ptr=initial_states,
        cu_chunk_seqlens_ptr=cu_chunk_seqlens,
        chunk_size=chunk_size,
        hdim=headdim,
        dstate=dstate,
        nheads_ngroups_ratio=nheads // ngroups,
        stride_cb_chunk=cb.stride(0),
        stride_cb_head=cb.stride(1),
        stride_cb_csize_m=cb.stride(2),
        stride_cb_csize_k=cb.stride(3),
        stride_x_seqlen=x.stride(0),
        stride_x_head=x.stride(1),
        stride_x_hdim=x.stride(2),
        stride_z_seqlen=z_strides[0],
        stride_z_head=z_strides[1],
        stride_z_hdim=z_strides[2],
        stride_out_seqlen=out.stride(0),
        stride_out_head=out.stride(1),
        stride_out_hdim=out.stride(2),
        stride_dt_chunk=dt.stride(1),
        stride_dt_head=dt.stride(0),
        stride_dt_csize=dt.stride(2),
        stride_dA_cs_chunk=dA_cumsum.stride(1),
        stride_dA_cs_head=dA_cumsum.stride(0),
        stride_dA_cs_csize=dA_cumsum.stride(2),
        stride_seq_idx_chunk=seq_idx.stride(0),
        stride_C_seqlen=C.stride(0),
        stride_C_head=C.stride(1),
        stride_C_dstate=C.stride(2),
        stride_states_chunk=states.stride(0),
        stride_states_head=states.stride(1),
        stride_states_hdim=states.stride(2),
        stride_states_dstate=states.stride(3),
        stride_init_states_batch=initial_states_strides[0],
        stride_init_states_head=initial_states_strides[1],
        stride_init_states_hdim=initial_states_strides[2],
        stride_init_states_dstate=initial_states_strides[3],
        stride_D_head=D.stride(0) if D is not None else 0,
        IS_CAUSAL=True,
        HAS_D=D is not None,
        D_HAS_HDIM=D.dim() == 2 if D is not None else True,
        HAS_Z=z is not None,
        BLOCK_SIZE_DSTATE=max(triton.next_power_of_2(dstate), 16),
        IS_TRITON_22=TRITON_22,
        HAS_INITSTATES=initial_states is not None,
    )
    return


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("mamba2_large_chunk_scan"),
    key=["CHUNK", "H", "P", "N", "G"],
    warmup=2,
    rep=5,
)
@triton.jit
def _large_chunk_scan(
    CB,
    X,
    DT,
    DACS,
    C,
    STATES,
    INITIAL,
    SEQ,
    CU,
    D,
    OUT,
    CHUNK: tl.constexpr,
    H: tl.constexpr,
    P: tl.constexpr,
    N: tl.constexpr,
    G: tl.constexpr,
    NC: tl.constexpr,
    XT: tl.constexpr,
    CT: tl.constexpr,
    OT: tl.constexpr,
    HAS_INITIAL: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_P: tl.constexpr,
):
    chunk = tl.program_id(1).to(tl.int64)
    head = tl.program_id(2).to(tl.int64)
    tiles_p = tl.cdiv(P, BLOCK_P)
    t = (tl.program_id(0) // tiles_p) * BLOCK_T + tl.arange(0, BLOCK_T)
    p = (tl.program_id(0) % tiles_p) * BLOCK_P + tl.arange(0, BLOCK_P)
    n = tl.arange(0, triton.next_power_of_2(N))
    k = tl.arange(0, max(32, triton.next_power_of_2(CHUNK)))
    begin = tl.load(CU + chunk).to(tl.int64)
    end = tl.load(CU + chunk + 1).to(tl.int64)
    req = tl.load(SEQ + chunk).to(tl.int64)
    prev_req = tl.load(SEQ + chunk - 1, chunk > 0, other=-1)
    group = head // (H // G)
    cs = tl.load(
        C + (begin + t[:, None]) * CT + group * N + n[None, :],
        (t[:, None] < end - begin) & (n[None, :] < N),
        other=0,
    )
    if req != prev_req:
        if HAS_INITIAL:
            previous = tl.load(
                INITIAL + ((req * H + head) * P + p[None, :]) * N + n[:, None],
                (n[:, None] < N) & (p[None, :] < P),
                other=0,
            ).to(cs.dtype)
        else:
            previous = tl.full((triton.next_power_of_2(N), BLOCK_P), 0, cs.dtype)
    else:
        previous = tl.load(
            STATES + (((chunk - 1) * H + head) * P + p[None, :]) * N + n[:, None],
            (n[:, None] < N) & (p[None, :] < P),
            other=0,
        ).to(cs.dtype)
    am = tl.load(DACS + (head * NC + chunk) * CHUNK + t, t < CHUNK, other=0)
    # A single full-state dot avoids the native dstate>128 BF16 loop path,
    # which can generate invalid memory accesses with this FlagTree compiler.
    acc = tl.dot(cs, previous) * fast_exp(am)[:, None]
    ak = tl.load(DACS + (head * NC + chunk) * CHUNK + k, k < CHUNK, other=0)
    dt = tl.load(DT + (head * NC + chunk) * CHUNK + k, k < CHUNK, other=0)
    cb = tl.load(
        CB + ((chunk * G + group) * CHUNK + t[:, None]) * CHUNK + k[None, :],
        (t[:, None] < CHUNK) & (k[None, :] < CHUNK),
        other=0,
    )
    cb = cb * fast_exp(tl.minimum(am[:, None] - ak[None, :], 0.0)) * dt[None, :]
    cb = tl.where(t[:, None] >= k[None, :], cb, 0)
    xk = tl.load(
        X + (begin + k[:, None]) * XT + head * P + p[None, :],
        (k[:, None] < end - begin) & (p[None, :] < P),
        other=0,
    )
    acc += tl.dot(cb.to(xk.dtype), xk)
    direct = tl.load(
        X + (begin + t[:, None]) * XT + head * P + p[None, :],
        (t[:, None] < end - begin) & (p[None, :] < P),
        other=0,
    ).to(tl.float32)
    acc += direct * tl.load(D + head).to(tl.float32)
    tl.store(
        OUT + (begin + t[:, None]) * OT + head * P + p[None, :],
        acc,
        (t[:, None] < end - begin) & (p[None, :] < P),
    )


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("mamba2_tiled_chunk_scan"),
    key=["CHUNK", "H", "P", "N", "G"],
    warmup=2,
    rep=5,
)
@triton.jit
def _tiled_chunk_scan(
    CB,
    X,
    DT,
    DACS,
    C,
    STATES,
    INITIAL,
    SEQ,
    CU,
    D,
    OUT,
    CHUNK: tl.constexpr,
    H: tl.constexpr,
    P: tl.constexpr,
    N: tl.constexpr,
    G: tl.constexpr,
    NC: tl.constexpr,
    XT: tl.constexpr,
    CT: tl.constexpr,
    OT: tl.constexpr,
    HAS_INITIAL: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_P: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    chunk = tl.program_id(1).to(tl.int64)
    head = tl.program_id(2).to(tl.int64)
    tiles_p = tl.cdiv(P, BLOCK_P)
    tile_t = tl.program_id(0) // tiles_p
    t = tile_t * BLOCK_T + tl.arange(0, BLOCK_T)
    p = (tl.program_id(0) % tiles_p) * BLOCK_P + tl.arange(0, BLOCK_P)
    begin = tl.load(CU + chunk).to(tl.int64)
    end = tl.load(CU + chunk + 1).to(tl.int64)
    if tile_t * BLOCK_T >= end - begin:
        return
    req = tl.load(SEQ + chunk).to(tl.int64)
    prev_req = tl.load(SEQ + chunk - 1, chunk > 0, other=-1)
    group = head // (H // G)
    # Resolve the source once, then address every state tile from its base.
    # Both reduction dimensions stay bounded; neither N nor CHUNK sizes a tile.
    source = STATES + ((chunk - 1) * H + head) * P * N
    if req != prev_req:
        source = INITIAL + (req * H + head) * P * N if HAS_INITIAL else STATES
    acc = tl.zeros((BLOCK_T, BLOCK_P), tl.float32)
    if HAS_INITIAL or req == prev_req:
        for start in tl.static_range((N + BLOCK_N - 1) // BLOCK_N):
            n = start * BLOCK_N + tl.arange(0, BLOCK_N)
            safe_t = tl.where(t < end - begin, t, 0)
            safe_n = tl.where(n < N, n, 0)
            safe_p = tl.where(p < P, p, 0)
            cs = tl.load(
                C + (begin + safe_t[:, None]) * CT + group * N + safe_n[None, :],
                (t[:, None] < end - begin) & (n[None, :] < N),
                other=0,
            )
            previous = tl.load(
                source + safe_p[:, None] * N + safe_n[None, :],
                (p[:, None] < P) & (n[None, :] < N),
                other=0,
            ).to(cs.dtype)
            acc = tl.dot(cs, tl.trans(previous), acc)
    am = tl.load(DACS + (head * NC + chunk) * CHUNK + t, t < CHUNK, other=0)
    acc *= fast_exp(am)[:, None]
    limit = tl.minimum((tile_t + 1) * BLOCK_T, end - begin)
    for start in range(tl.cdiv(limit, BLOCK_K)):
        k = start * BLOCK_K + tl.arange(0, BLOCK_K)
        ak = tl.load(DACS + (head * NC + chunk) * CHUNK + k, k < CHUNK, other=0)
        dt = tl.load(DT + (head * NC + chunk) * CHUNK + k, k < CHUNK, other=0)
        cb = tl.load(
            CB + ((chunk * G + group) * CHUNK + t[:, None]) * CHUNK + k[None, :],
            (t[:, None] < CHUNK) & (k[None, :] < CHUNK),
            other=0,
        )
        cb *= fast_exp(tl.minimum(am[:, None] - ak[None, :], 0.0)) * dt[None, :]
        cb = tl.where(t[:, None] >= k[None, :], cb, 0)
        xk = tl.load(
            X + (begin + k[:, None]) * XT + head * P + p[None, :],
            (k[:, None] < end - begin) & (p[None, :] < P),
            other=0,
        )
        acc = tl.dot(cb.to(xk.dtype), xk, acc)
    direct = tl.load(
        X + (begin + t[:, None]) * XT + head * P + p[None, :],
        (t[:, None] < end - begin) & (p[None, :] < P),
        other=0,
    ).to(tl.float32)
    acc += direct * tl.load(D + head).to(tl.float32)
    tl.store(
        OUT + (begin + t[:, None]) * OT + head * P + p[None, :],
        acc,
        (t[:, None] < end - begin) & (p[None, :] < P),
    )


# mamba mixer2


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("mamba2_state_copy"),
    key=["DIM", "STATE_LEN", "SSM_SIZE"],
    restore_value=["CONV", "SSM"],
    warmup=2,
    rep=5,
)
@triton.jit
def _checkpoint(
    X,
    CONV,
    STATES,
    SSM,
    CU,
    OFFSETS,
    SLOTS,
    CHUNKS,
    DIM: tl.constexpr,
    STATE_LEN: tl.constexpr,
    SSM_SIZE: tl.constexpr,
    SX: tl.constexpr,
    CS0: tl.constexpr,
    CS1: tl.constexpr,
    CS2: tl.constexpr,
    SS: tl.constexpr,
    TS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    req = tl.program_id(1)
    offset = tl.load(OFFSETS + req)
    if offset <= 0:
        return
    dst = tl.load(SLOTS + req).to(tl.int64)
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    token = tl.load(CU + req).to(tl.int64) + offset - STATE_LEN + idx % STATE_LEN
    value = tl.load(X + token * SX + idx // STATE_LEN, idx < DIM * STATE_LEN, other=0)
    tl.store(
        CONV + dst * CS0 + idx // STATE_LEN * CS1 + idx % STATE_LEN * CS2,
        value,
        idx < DIM * STATE_LEN,
    )
    chunk = tl.load(CHUNKS + req).to(tl.int64)
    state = tl.load(STATES + chunk * TS + idx, idx < SSM_SIZE, other=0)
    tl.store(SSM + dst * SS + idx, state, idx < SSM_SIZE)


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("mamba2_state_copy"),
    key=["WINDOW", "RING", "MODE"],
    restore_value=["START", "PREV", "QUERY"],
    warmup=2,
    rep=5,
)
@triton.jit
def _ring_trackers(
    START,
    PREV,
    QUERY,
    SLOTS,
    ACCEPTED,
    CU,
    COUNT: tl.constexpr,
    POOL: tl.constexpr,
    STRIDE: tl.constexpr,
    WINDOW: tl.constexpr,
    RING: tl.constexpr,
    MODE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    req = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    slot = tl.load(SLOTS + req * STRIDE, req < COUNT, other=0).to(tl.int64)
    valid = (req < COUNT) & (slot > 0) & (slot < POOL)
    if MODE == 0:
        tl.store(START + slot, 0, valid)
        tl.store(PREV + slot, 0, valid)
        tl.store(QUERY + slot, 0, valid)
    else:
        start = tl.load(START + slot, valid, other=0)
        prev = tl.load(PREV + slot, valid, other=0)
        if MODE == 1:
            old_len = tl.load(QUERY + slot, valid, other=0)
            accepted = tl.load(ACCEPTED + req, req < COUNT, other=0)
            flush = (old_len > 0) & (prev + old_len > WINDOW)
            next_prev = tl.where(
                old_len == 0, 0, tl.where(flush, accepted, prev + accepted)
            )
            length = tl.load(CU + req + 1, req < COUNT, other=0) - tl.load(
                CU + req, req < COUNT, other=0
            )
            tl.store(QUERY + slot, length, valid)
        else:
            flush = prev + 1 > WINDOW
            next_prev = tl.where(flush, 1, prev + 1)
        tl.store(START + slot, tl.where(flush, (start + prev) % RING, start), valid)
        tl.store(PREV + slot, next_prev, valid)


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("mamba2_state_copy"),
    key=["H", "P", "N", "G", "L", "FI"],
    restore_value=["XC", "DTC", "BC"],
    warmup=2,
    rep=5,
)
@triton.jit
def _replay_append(
    X,
    DT,
    BIAS,
    XC,
    DTC,
    BC,
    SLOTS,
    CU,
    POS,
    FLUSH,
    START,
    PREV,
    H: tl.constexpr,
    P: tl.constexpr,
    N: tl.constexpr,
    G: tl.constexpr,
    L: tl.constexpr,
    FI: tl.constexpr,
    SX: tl.constexpr,
    SDT: tl.constexpr,
    TS: tl.constexpr,
    XS0: tl.constexpr,
    XS1: tl.constexpr,
    XS2: tl.constexpr,
    DS0: tl.constexpr,
    DS1: tl.constexpr,
    BS0: tl.constexpr,
    BS1: tl.constexpr,
    BLOCK: tl.constexpr,
):
    req = tl.program_id(0)
    slot = tl.load(SLOTS + req * TS).to(tl.int64)
    if slot <= 0:
        return
    if not FI:
        if tl.load(FLUSH + req) != 0:
            return
    begin = tl.load(CU + req).to(tl.int64)
    end = tl.load(CU + req + 1).to(tl.int64)
    pos = tl.load(PREV + slot) if FI else tl.load(POS + req)
    start = tl.load(START + slot) if FI else 0
    idx = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    for row in range(begin, end):
        dst = (start + pos + row - begin) % L
        x = tl.load(X + row * SX + idx, idx < H * P, other=0)
        tl.store(XC + slot * XS0 + idx // P * XS1 + dst * XS2 + idx % P, x, idx < H * P)
        b = tl.load(X + row * SX + H * P + idx, idx < G * N, other=0)
        tl.store(BC + slot * BS0 + idx // N * BS1 + dst * N + idx % N, b, idx < G * N)
        delta = softplus(
            tl.load(DT + row * SDT + idx, idx < H, other=0).to(tl.float32)
            + tl.load(BIAS + idx, idx < H, other=0).to(tl.float32)
        )
        tl.store(DTC + slot * DS0 + idx * DS1 + dst, delta, idx < H)


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("mamba2_state_copy"),
    key=["H", "P", "N", "G", "L"],
    restore_value=["SCRATCH"],
    warmup=2,
    rep=5,
)
@triton.jit
def _replay_bc(
    X,
    BC,
    SCRATCH,
    SLOTS,
    CU,
    POS,
    FLUSH,
    H: tl.constexpr,
    P: tl.constexpr,
    N: tl.constexpr,
    G: tl.constexpr,
    L: tl.constexpr,
    SX: tl.constexpr,
    TS: tl.constexpr,
    BS0: tl.constexpr,
    BS1: tl.constexpr,
    QS0: tl.constexpr,
    QS1: tl.constexpr,
    BLOCK: tl.constexpr,
):
    req, group = tl.program_id(0), tl.program_id(1)
    slot = tl.load(SLOTS + req * TS).to(tl.int64)
    if slot <= 0 or tl.load(FLUSH + req) != 0:
        return
    pos = tl.load(POS + req)
    row = tl.load(CU + req).to(tl.int64)
    if row == tl.load(CU + req + 1):
        return
    n = tl.arange(0, BLOCK)
    k = tl.arange(0, triton.next_power_of_2(L))
    acc = tl.full((triton.next_power_of_2(L), BLOCK), 0, tl.float32)
    for tile in range(tl.cdiv(N, BLOCK)):
        offs = tile * BLOCK + n
        b = tl.load(
            BC + slot * BS0 + group * BS1 + k[:, None] * N + offs[None, :],
            (offs[None, :] < N) & (k[:, None] < pos),
            other=0,
        )
        current = tl.load(X + row * SX + H * P + group * N + offs, offs < N, other=0)
        b = tl.where(k[:, None] == pos, current[None, :], b)
        c = tl.load(X + row * SX + H * P + G * N + group * N + offs, offs < N, other=0)
        acc += b.to(tl.float32) * c.to(tl.float32)[None, :]
    tl.store(
        SCRATCH + req * QS0 + group * QS1 + k, tl.sum(acc, 1), (k <= pos) & (k < L)
    )


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("mamba2_decode"),
    key=["H", "P", "N", "G", "L", "WINDOW", "FI", "SPLITS", "SR", "ROUNDS", "HW"],
    restore_value=["STATE", "XC", "DTC", "BC"],
    warmup=2,
    rep=5,
)
@triton.jit
def _replay_scan(
    X,
    DT,
    A,
    D,
    BIAS,
    STATE,
    XC,
    DTC,
    BC,
    SLOTS,
    CU,
    POS,
    FLUSH,
    START,
    PREV,
    OUT,
    SCRATCH,
    RNG,
    SR: tl.constexpr,
    ROUNDS: tl.constexpr,
    HW: tl.constexpr,
    H: tl.constexpr,
    P: tl.constexpr,
    N: tl.constexpr,
    G: tl.constexpr,
    L: tl.constexpr,
    WINDOW: tl.constexpr,
    FI: tl.constexpr,
    SX: tl.constexpr,
    SDT: tl.constexpr,
    SO: tl.constexpr,
    SS: tl.constexpr,
    TS: tl.constexpr,
    XS0: tl.constexpr,
    XS1: tl.constexpr,
    XS2: tl.constexpr,
    DS0: tl.constexpr,
    DS1: tl.constexpr,
    BS0: tl.constexpr,
    BS1: tl.constexpr,
    QS0: tl.constexpr,
    QS1: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SPLITS: tl.constexpr,
    BLOCK_P: tl.constexpr,
):
    req = tl.program_id(0) // SPLITS
    split = tl.program_id(0) % SPLITS
    head = tl.program_id(1)
    slot = tl.load(SLOTS + req * TS).to(tl.int64)
    begin = tl.load(CU + req).to(tl.int64)
    end = tl.load(CU + req + 1).to(tl.int64)
    if slot <= 0 or begin == end:
        return
    pos = tl.load(PREV + slot) if FI else tl.load(POS + req)
    start = tl.load(START + slot) if FI else 0
    flush = pos + end - begin > WINDOW if FI else tl.load(FLUSH + req) != 0
    p = tl.program_id(2) * BLOCK_P + tl.arange(0, BLOCK_P)
    n = split * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (p[:, None] < P) & (n[None, :] < N)
    ptr = STATE + slot * SS + (head * P + p[:, None]) * N + n[None, :]
    initial = tl.load(ptr, mask, other=0).to(tl.float32)
    k = tl.arange(0, triton.next_power_of_2(L))
    ring = (start + k) % L
    history_dt = tl.load(DTC + slot * DS0 + head * DS1 + ring, k < pos, other=0).to(
        tl.float32
    )
    a = tl.load(A + head).to(tl.float32)
    total = tl.sum(history_dt, 0)
    prefix = tl.cumsum(history_dt, 0)
    weights = history_dt * tl.exp(a * (total - prefix))
    group = head // (H // G)
    if not FI:
        if not flush:
            row = begin
            delta = softplus(
                tl.load(DT + row * SDT + head).to(tl.float32)
                + tl.load(BIAS + head).to(tl.float32)
            )
            current_x = tl.load(X + row * SX + head * P + p, p < P, other=0)
            c = tl.load(
                X + row * SX + H * P + G * N + group * N + n, n < N, other=0
            ).to(tl.float32)
            value = tl.sum(initial * c[None, :], 1) * tl.exp(a * (total + delta))
            all_dt = tl.where(k == pos, delta, history_dt)
            all_total = tl.sum(all_dt, 0)
            scales = all_dt * tl.exp(a * (all_total - tl.cumsum(all_dt, 0)))
            if split == 0:
                history_x = tl.load(
                    XC + slot * XS0 + head * XS1 + k[None, :] * XS2 + p[:, None],
                    (p[:, None] < P) & (k[None, :] < pos),
                    other=0,
                )
                all_x = tl.where(k[None, :] == pos, current_x[:, None], history_x)
                bc = tl.load(
                    SCRATCH + req * QS0 + group * QS1 + k, (k <= pos) & (k < L), other=0
                )
                value += tl.sum(all_x.to(tl.float32) * (scales * bc)[None, :], 1)
                value += current_x.to(tl.float32) * tl.load(D + head).to(tl.float32)
                tl.store(XC + slot * XS0 + head * XS1 + pos * XS2 + p, current_x, p < P)
                if tl.program_id(2) == 0:
                    tl.store(DTC + slot * DS0 + head * DS1 + pos, delta)
            if head % (H // G) == 0 and tl.program_id(2) == 0:
                b = tl.load(X + row * SX + H * P + group * N + n, n < N, other=0)
                tl.store(BC + slot * BS0 + group * BS1 + pos * N + n, b, n < N)
            tl.store(OUT + row * SO + (head * P + p) * SPLITS + split, value, p < P)
            return
    historical = initial
    if FI:
        historical = initial * tl.exp(a * total)
        for j in range(pos):
            r = (start + j) % L
            weight = tl.sum(tl.where(k == j, weights, 0), 0)
            x = tl.load(XC + slot * XS0 + head * XS1 + r * XS2 + p, p < P, other=0).to(
                tl.float32
            )
            b = tl.load(BC + slot * BS0 + group * BS1 + r * N + n, n < N, other=0).to(
                tl.float32
            )
            scaled = b * weight
            if flush:
                scaled = scaled.to(X.dtype.element_ty).to(tl.float32)
            historical += x[:, None] * scaled[None, :]
        if flush:
            stored = (
                _round_fp16(
                    historical,
                    RNG,
                    (ptr.to(tl.uint64) - STATE.to(tl.uint64)) // 2,
                    ROUNDS,
                    HW,
                )
                if SR
                else historical
            )
            tl.store(ptr, stored, mask)
            # FlashInfer checkpoints the old accepted window before this query.
            historical = historical.to(STATE.dtype.element_ty).to(tl.float32)
    state = historical
    for row in range(begin, end):
        delta = softplus(
            tl.load(DT + row * SDT + head).to(tl.float32)
            + tl.load(BIAS + head).to(tl.float32)
        )
        x = tl.load(X + row * SX + head * P + p, p < P, other=0).to(tl.float32)
        b = tl.load(X + row * SX + H * P + group * N + n, n < N, other=0).to(tl.float32)
        c = tl.load(X + row * SX + H * P + G * N + group * N + n, n < N, other=0).to(
            tl.float32
        )
        if not FI and flush:
            # Match native flush's low-precision B-scaled matrix product.
            all_dt = tl.where(k == pos, delta, history_dt)
            all_total = tl.sum(all_dt, 0)
            all_prefix = tl.cumsum(all_dt, 0)
            all_weights = all_dt * tl.exp(a * (all_total - all_prefix))
            state = initial * tl.exp(a * all_total)
            for j in range(pos + 1):
                r = j % L
                w = tl.sum(tl.where(k == j, all_weights, 0), 0)
                xx = tl.load(
                    XC + slot * XS0 + head * XS1 + r * XS2 + p,
                    (p < P) & (j < pos),
                    other=0,
                ).to(tl.float32)
                bb = tl.load(
                    BC + slot * BS0 + group * BS1 + r * N + n,
                    (n < N) & (j < pos),
                    other=0,
                ).to(tl.float32)
                if j == pos:
                    xx, bb = x, b
                state += (
                    xx[:, None]
                    * (bb * w).to(X.dtype.element_ty).to(tl.float32)[None, :]
                )
            stored = (
                _round_fp16(
                    state,
                    RNG,
                    (ptr.to(tl.uint64) - STATE.to(tl.uint64)) // 2,
                    ROUNDS,
                    HW,
                )
                if SR
                else state
            )
            tl.store(ptr, stored, mask)
        else:
            state = state * tl.exp(a * delta) + x[:, None] * (delta * b)[None, :]
        value = tl.sum(state * c[None, :], 1)
        if split == 0:
            value += x * tl.load(D + head).to(tl.float32)
        tl.store(OUT + row * SO + (head * P + p) * SPLITS + split, value, p < P)


_FLOATS = (torch.float16, torch.bfloat16, torch.float32)


def _vector(tensor, name, size, device, boolean=False, contiguous=True):
    dtypes = (torch.bool,) if boolean else (torch.int32, torch.int64)
    if (
        not isinstance(tensor, torch.Tensor)
        or tensor.shape != (size,)
        or tensor.dtype not in dtypes
        or tensor.device != device
        or (contiguous and not tensor.is_contiguous())
        or (not contiguous and size > 1 and tensor.stride(0) <= 0)
    ):
        raise ValueError(
            f"{name} must be a contiguous same-device vector of length {size}"
        )


def _preflight(
    projected,
    out,
    weight,
    bias,
    a,
    d,
    dt_bias,
    conv,
    state,
    meta,
    activation,
    cache_mode,
    num_spec,
    mamba_block_size,
    replay=None,
):
    # All host-side checks precede every stateful launch, including mixed batches.
    if runtime.device.vendor_name not in (
        "nvidia",
        "mthreads",
        "thead",
        "metax",
        "hygon",
        "ascend",
        "enflame",
    ):
        raise NotImplementedError(
            "mamba_mixer2 supports NVIDIA, MThreads, T-Head, MetaX, Hygon and Ascend 910B"
        )
    if runtime.device.vendor_name == "ascend" and projected.device.type == "npu":
        if not _ascend_mamba.is_910b(projected.device):
            raise NotImplementedError("mamba_mixer2 on Ascend requires a 910B NPU")
    if projected.device.type == "musa" and cache_mode == "all":
        raise NotImplementedError("MUSA supports the vLLM 0.32 none/align protocol")
    if runtime.device.vendor_name == "thead" and cache_mode == "all":
        raise NotImplementedError("T-Head supports the vLLM 0.32 none/align protocol")
    if cache_mode not in ("none", "align", "all"):
        raise ValueError("unknown Mamba cache mode")
    if not isinstance(num_spec, int) or num_spec < 0:
        raise ValueError("num_spec must be a nonnegative integer")
    if cache_mode == "all" and (
        not isinstance(mamba_block_size, int) or mamba_block_size <= 0
    ):
        raise ValueError("cache-all requires a positive mamba_block_size")
    if cache_mode == "all" and mamba_block_size % 8:
        raise ValueError("cache-all mamba_block_size must be divisible by 8")
    if activation not in (True, False, None, "silu", "swish"):
        raise NotImplementedError(
            "mamba_mixer2 supports SiLU or no convolution activation"
        )
    if projected.ndim != 2 or state.ndim != 4 or weight.ndim != 2 or conv.ndim != 3:
        raise ValueError(
            "expected projected[T,F], state[pool,H,P,N], weight[D,W], conv[pool,D,W-1]"
        )
    pool, h, p, n = state.shape
    dim, width = weight.shape
    if min(pool, h, p, n) <= 0:
        raise ValueError("mamba_mixer2 requires positive cache dimensions")
    if dim <= h * p or (dim - h * p) % (2 * n):
        raise ValueError("convolution dimension must be H*P + 2*G*N")
    groups = (dim - h * p) // (2 * n)
    if groups <= 0 or h % groups:
        raise ValueError("heads must be divisible by groups")
    if width not in (2, 3, 4):
        raise NotImplementedError("mamba_mixer2 supports convolution widths 2,3,4")
    if conv.shape != (pool, dim, width - 1 + num_spec):
        raise ValueError("convolution cache shape mismatch")
    if projected.shape[1] != h * p + dim + h:
        raise ValueError("projected_states must contain gate, xBC, and dt")
    if out.shape != (projected.shape[0], h * p) or out.dtype != projected.dtype:
        raise ValueError("output must have shape [T,H*P] and projected_states dtype")
    tensors = [projected, out, weight, a, d, dt_bias, conv, state]
    if bias is not None:
        tensors.append(bias)
        if bias.shape != (dim,) or not bias.is_contiguous():
            raise ValueError("convolution bias must be contiguous with shape [D]")
    if (
        any(t.device != projected.device for t in tensors)
        or projected.device.type != runtime.device.name
    ):
        device_name = {"musa": "MUSA", "npu": "NPU"}.get(projected.device.type, "CUDA")
        raise ValueError(f"all tensors must be on the same {device_name} device")
    if any(t.dtype not in _FLOATS for t in tensors):
        raise NotImplementedError("mamba_mixer2 supports FP16/BF16/FP32")
    if torch.is_grad_enabled() and any(t.requires_grad for t in tensors):
        raise NotImplementedError("mamba_mixer2 is a forward-only inference operator")
    # vLLM packs conv and SSM into a shared page: inner dimensions are dense,
    # but the pool stride includes the other state and optional page padding.
    state_size = h * p * n
    conv_size = dim * conv.shape[2]
    dense_ssm = state.stride()[1:] == (p * n, n, 1)
    dense_conv = conv.stride()[1:] in ((conv.shape[2], 1), (1, dim))
    if (
        not dense_ssm
        or not dense_conv
        or state.stride(0) < state_size
        or conv.stride(0) < conv_size
    ):
        raise NotImplementedError(
            "cache pages need dense, nonoverlapping inner layouts"
        )
    if projected.stride(1) != 1 or out.stride(1) != 1:
        raise NotImplementedError("projected_states/output require unit inner stride")
    if projected.stride(0) < projected.shape[1] or out.stride(0) < h * p:
        raise ValueError("projected_states/output rows must not overlap")
    for value, name in ((a, "A"), (d, "D"), (dt_bias, "dt_bias")):
        if value.shape != (h,) or not value.is_contiguous():
            raise ValueError(f"{name} must be contiguous with shape [H]")
    storage = [t.untyped_storage().data_ptr() for t in tensors]
    # Shared cache storage is allowed only for disjoint periodic page regions.
    shared_cache = (
        conv.untyped_storage().data_ptr() == state.untyped_storage().data_ptr()
    )
    if shared_cache:
        conv_bytes, state_bytes = (
            conv_size * conv.element_size(),
            state_size * state.element_size(),
        )
        page_bytes = conv.stride(0) * conv.element_size()
        delta = (
            state.storage_offset() * state.element_size()
            - conv.storage_offset() * conv.element_size()
        ) % page_bytes
        if (
            page_bytes != state.stride(0) * state.element_size()
            or delta < conv_bytes
            or delta + state_bytes > page_bytes
        ):
            raise ValueError("conv and SSM cache regions overlap")
    for t in (out, conv, state):
        if not t.numel():
            continue
        count = storage.count(t.untyped_storage().data_ptr())
        allowed = 2 if shared_cache and (t is conv or t is state) else 1
        if count != allowed:
            raise ValueError("writable buffers must not overlap other inputs")
    nd, np = meta.num_decodes, meta.num_prefills
    td, tp = meta.num_decode_tokens, meta.num_prefill_tokens
    if any(not isinstance(v, int) or v < 0 for v in (nd, np, td, tp)):
        raise ValueError("request and token counts must be nonnegative integers")
    accepted = getattr(meta, "num_accepted_tokens", None)
    if accepted is not None and not num_spec:
        raise ValueError("accepted-token metadata requires num_spec > 0")
    if nd and accepted is not None:
        _vector(accepted, "accepted tokens", nd, projected.device)
    if (accepted is None and td != nd) or (num_spec and td > nd * (num_spec + 1)):
        raise ValueError("decode token counts exceed the configured query length")
    if cache_mode == "all":
        for name in ("block_idx_last_computed_token", "block_idx_last_scheduled_token"):
            _vector(getattr(meta, name, None), name, nd + np, projected.device)
        if nd and num_spec:
            _vector(
                getattr(meta, "block_idx_last_scheduled_token_prev_step", None),
                "previous scheduled block",
                nd + np,
                projected.device,
            )
        if np:
            for name in ("block_idx_first_scheduled_token_p", "num_computed_tokens_p"):
                _vector(getattr(meta, name, None), name, np, projected.device)
    if td + tp > projected.shape[0] or (not np and tp):
        raise ValueError("inconsistent actual token counts")
    for count, suffix in ((nd, "d"), (np, "p")):
        if count:
            indices = getattr(meta, "state_indices_tensor_" + suffix)
            matrix = cache_mode == "all" or (suffix == "d" and num_spec > 0)
            if matrix:
                if (
                    not isinstance(indices, torch.Tensor)
                    or indices.ndim != 2
                    or indices.shape[0] != count
                    or indices.shape[1] < 1
                    or indices.device != projected.device
                    or indices.dtype not in (torch.int32, torch.int64)
                    or any(stride <= 0 for stride in indices.stride())
                ):
                    raise ValueError(
                        "state block table must be a same-device integer matrix"
                    )
                if suffix == "d" and indices.shape[1] < (1 if replay else num_spec + 1):
                    raise ValueError("decode block table has too few candidate slots")
            else:
                if (
                    suffix == "d"
                    and isinstance(indices, torch.Tensor)
                    and indices.shape == (count, 1)
                ):
                    indices = indices.view(-1)
                _vector(
                    indices,
                    "state indices " + suffix,
                    count,
                    projected.device,
                    contiguous=False,
                )
            _vector(
                getattr(meta, "query_start_loc_" + suffix),
                "query starts " + suffix,
                count + 1,
                projected.device,
            )
    if np:
        chunk = meta.chunk_size
        if not isinstance(chunk, int) or chunk <= 0 or chunk & (chunk - 1):
            raise NotImplementedError(
                "prefill requires a positive power-of-two chunk_size"
            )
        if cache_mode == "all" and mamba_block_size % chunk:
            raise ValueError("mamba_block_size must be divisible by SSD chunk_size")
        chunks = meta.cu_chunk_seqlen_p
        if (
            not isinstance(chunks, torch.Tensor)
            or chunks.ndim != 1
            or chunks.numel() < 1
        ):
            raise ValueError("missing prefill chunk boundaries")
        nc = chunks.numel() - 1
        _vector(chunks, "chunk boundaries", nc + 1, projected.device)
        _vector(meta.last_chunk_indices_p, "last chunk indices", np, projected.device)
        _vector(meta.seq_idx_p, "chunk sequence ids", nc, projected.device)
        if tp and not nc:
            raise ValueError("nonempty prefill needs chunks")
        initial = meta.has_initial_states_p
        if initial is not None:
            _vector(initial, "initial-state mask", np, projected.device, boolean=True)
    return h, p, n, groups


def _modern_preflight(
    projected, out, conv, state, weight, params, meta, mode, num_spec, replay
):
    checkpoint = getattr(meta, "checkpoint_meta", None)
    chunks = getattr(meta, "checkpoint_chunk_idx", None)
    if (checkpoint is None) != (chunks is None):
        raise ValueError(
            "checkpoint metadata and chunk indices must be supplied together"
        )
    if checkpoint is not None:
        if mode != "align":
            raise ValueError("prefill checkpoints require cache_mode='align'")
        for value, name in (
            (checkpoint.checkpoint_offsets, "checkpoint offsets"),
            (checkpoint.state_indices, "checkpoint slots"),
            (chunks, "checkpoint chunks"),
        ):
            _vector(value, name, meta.num_prefills, projected.device)
    if replay is None:
        return
    if mode == "all":
        raise NotImplementedError("ReplaySSM does not support legacy cache_mode='all'")
    fi = replay["backend"] == "flashinfer"
    if replay["backend"] not in ("triton", "flashinfer"):
        raise NotImplementedError(
            "ReplaySSM requires the Triton or FlashInfer cache protocol"
        )
    if num_spec and (not fi or mode != "none"):
        raise NotImplementedError(
            "ReplaySSM speculative decode requires FlashInfer and cache_mode='none'"
        )
    if fi and num_spec and meta.num_decodes and meta.num_accepted_tokens is None:
        raise ValueError(
            "ReplaySSM speculative decode requires accepted-token metadata"
        )
    window = replay["window"]
    if not isinstance(window, int) or window <= 0:
        raise ValueError("ReplaySSM window must be a positive integer")
    if fi and (window > 16 or num_spec + 1 > window):
        raise NotImplementedError(
            "FlashInfer ReplaySSM requires 1+num_spec <= window <= 16"
        )
    pool, h, p, n = state.shape
    g = (weight.shape[0] - h * p) // (2 * n)
    length = window + (1 + num_spec if fi else 0)
    expected = ((pool, h, length, p), (pool, h, length), (pool, g, length, n))
    caches = [replay[name] for name in ("x_cache", "dt_cache", "B_cache")]
    for cache, shape, dtype in zip(
        caches, expected, (projected.dtype, torch.float32, projected.dtype)
    ):
        if (
            cache.shape != shape
            or cache.device != projected.device
            or cache.dtype != dtype
        ):
            raise ValueError("ReplaySSM cache shape, dtype or device mismatch")
        dense = 1
        for size, stride in zip(reversed(shape[1:]), reversed(cache.stride()[1:])):
            if stride != dense:
                raise ValueError("ReplaySSM cache inner dimensions must be dense")
            dense *= size
        if cache.stride(0) < dense:
            raise ValueError("ReplaySSM cache pages must not overlap")
    # The five states may share one padded page; validate every byte interval.
    buffers = [conv, state, *caches]
    for i, left in enumerate(buffers):
        for right in buffers[i + 1 :]:
            if left.untyped_storage().data_ptr() != right.untyped_storage().data_ptr():
                continue
            page = left.stride(0) * left.element_size()
            if page != right.stride(0) * right.element_size():
                raise ValueError("shared ReplaySSM states need equal page strides")
            lo = left.storage_offset() * left.element_size() % page
            ro = right.storage_offset() * right.element_size() % page
            ln = left[0].numel() * left.element_size()
            rn = right[0].numel() * right.element_size()
            if lo + ln > page or ro + rn > page or max(lo, ro) < min(lo + ln, ro + rn):
                raise ValueError("ReplaySSM state regions overlap")
    forbidden = {
        value.untyped_storage().data_ptr()
        for value in (projected, out, weight, *params)
        if value is not None
    }
    for cache in caches:
        if cache.untyped_storage().data_ptr() in forbidden:
            raise ValueError("ReplaySSM caches must not alias input tensors")
    if fi:
        for name in ("ring_start", "prev_num_accepted", "prev_query_len"):
            value = replay[name]
            _vector(value, name, pool, projected.device)
            if value.dtype != torch.int32:
                raise ValueError("ReplaySSM trackers must use int32")
        slots = getattr(meta, "replayssm_state_indices_d", None)
        if meta.num_decodes:
            _vector(
                slots,
                "ReplaySSM decode slots",
                meta.num_decodes,
                projected.device,
                contiguous=False,
            )
    elif meta.num_decodes:
        _vector(
            meta.write_pos_d,
            "ReplaySSM write positions",
            meta.num_decodes,
            projected.device,
        )
        flush = meta.is_flush_d
        if (
            flush.shape != (meta.num_decodes,)
            or flush.device != projected.device
            or flush.dtype not in (torch.bool, torch.int8)
            or not flush.is_contiguous()
        ):
            raise ValueError("ReplaySSM flush flags must be contiguous bool/int8")
        scratch = meta.bc_pre_scratch
        if (
            scratch.ndim != 3
            or scratch.shape[0] < meta.num_decodes
            or scratch.shape[1] < g
            or scratch.shape[2] != length
            or scratch.dtype != torch.float32
            or scratch.device != projected.device
            or scratch.stride(-1) != 1
        ):
            raise ValueError(
                "ReplaySSM BC scratch must be [decode rows, groups, window] FP32"
            )


def _track(replay, slots, mode, accepted=None, cu=None):
    if not slots.numel():
        return
    _ring_trackers[lambda m: (triton.cdiv(slots.shape[0], m["BLOCK"]),)](
        replay["ring_start"],
        replay["prev_num_accepted"],
        replay["prev_query_len"],
        slots,
        accepted,
        cu,
        slots.shape[0],
        replay["ring_start"].numel(),
        slots.stride(0),
        replay["window"],
        replay["x_cache"].shape[2],
        mode,
    )


def _replay_decode(
    x,
    dt,
    a,
    d,
    bias,
    state,
    meta,
    out,
    groups,
    replay,
    rng=None,
    sr=False,
    rounds=10,
    hw=False,
):
    fi = replay["backend"] == "flashinfer"
    slots = meta.replayssm_state_indices_d if fi else meta.state_indices_tensor_d
    xc, dc, bc = (replay[name] for name in ("x_cache", "dt_cache", "B_cache"))
    h, p, n = state.shape[1:]
    length = xc.shape[2]
    pos, flush = (None, None) if fi else (meta.write_pos_d, meta.is_flush_d)
    start, prev = (
        (replay["ring_start"], replay["prev_num_accepted"]) if fi else (None, None)
    )
    if not fi:
        _replay_bc[(meta.num_decodes, groups)](
            x,
            bc,
            meta.bc_pre_scratch,
            slots,
            meta.query_start_loc_d,
            pos,
            flush,
            h,
            p,
            n,
            groups,
            length,
            x.stride(0),
            slots.stride(0),
            bc.stride(0),
            bc.stride(1),
            meta.bc_pre_scratch.stride(0),
            meta.bc_pre_scratch.stride(1),
        )
    block_n = min(triton.next_power_of_2(n), 256)
    splits = triton.cdiv(n, block_n)
    partial = (
        torch.empty(
            (out.shape[0], h * p, splits), device=out.device, dtype=torch.float32
        )
        if splits > 1
        else out
    )
    kernel = (
        _replay_scan_rounded
        if sr and runtime.device.vendor_name == "ascend"
        else _replay_scan
    )
    kernel[lambda m: (meta.num_decodes * splits, h, triton.cdiv(p, m["BLOCK_P"]))](
        x,
        dt,
        a,
        d,
        bias,
        state,
        xc,
        dc,
        bc,
        slots,
        meta.query_start_loc_d,
        pos,
        flush,
        start,
        prev,
        partial,
        None if fi else meta.bc_pre_scratch,
        rng,
        sr,
        rounds,
        hw,
        h,
        p,
        n,
        groups,
        length,
        replay["window"],
        fi,
        x.stride(0),
        dt.stride(0),
        out.stride(0) if splits == 1 else partial.stride(0),
        state.stride(0),
        slots.stride(0),
        *xc.stride()[:3],
        *dc.stride()[:2],
        *bc.stride()[:2],
        0 if fi else meta.bc_pre_scratch.stride(0),
        0 if fi else meta.bc_pre_scratch.stride(1),
        block_n,
        splits,
    )
    if splits > 1:
        reduce_decode(
            partial,
            out,
            meta.query_start_loc_d,
            slots,
            meta.num_decodes,
            skip_null=True,
        )
    if not fi:
        return
    _replay_append[
        lambda m: (meta.num_decodes, triton.cdiv(max(h * p, groups * n, h), m["BLOCK"]))
    ](
        x,
        dt,
        bias,
        xc,
        dc,
        bc,
        slots,
        meta.query_start_loc_d,
        pos,
        flush,
        start,
        prev,
        h,
        p,
        n,
        groups,
        length,
        fi,
        x.stride(0),
        dt.stride(0),
        slots.stride(0),
        *xc.stride()[:3],
        *dc.stride()[:2],
        *bc.stride()[:2],
    )
    if fi and replay.get("updates_trackers", True) and not replay.get("num_spec", 0):
        _track(replay, slots, 2)


def mamba_mixer2_forward(
    projected_states,
    output,
    *,
    conv_weight,
    conv_bias,
    A,
    D,
    dt_bias,
    conv_state,
    ssm_state,
    metadata,
    activation="silu",
    cache_mode="none",
    num_spec=0,
    mamba_block_size=None,
    replay=None,
    rounding=None,
):
    """Tensor API for vLLM 0.32 prefill, decode, checkpoints and ReplaySSM.

    Align-mode checkpoints use metadata.checkpoint_meta and checkpoint_chunk_idx.
    Optional ``replay`` supplies backend/window, x/dt/B caches and, for the
    FlashInfer protocol, shared ring cursors and first/last-layer update flags.
    Triton ReplaySSM uses metadata.write_pos_d, is_flush_d and bc_pre_scratch.
    All arithmetic uses local Triton kernels, including the FlashInfer ring
    protocol. Optional ``rounding`` supplies backend, enable_stochastic_rounding,
    stochastic_rounding_philox_rounds and an optional same-device int64 rand_seed.
    MUSA/T-Head/MetaX use software stochastic conversion; NVIDIA capability checks
    and hardware PTX selection remain unchanged. Random rounding affects FP16
    decode cache writes only. Eager sampling reserves the device generator's
    counter; graph replay uses an
    independent device stream initialized by the latest eager warmup. Explicit
    rand_seed bypasses that stream for reproducible comparisons. Random streams
    are not guaranteed bit-identical to vLLM/FlashInfer. Legacy cache-all
    remains available only as a tensor-API compatibility extension.

    Metadata follows local vLLM Mamba2AttentionMetadata (decode tokens first).
    Writable slots must not overlap between active requests; read-only prefix
    slots may be shared. Slot 0/-1 are null/padding for decode. Index values and
    sequence/chunk partitions must be valid vLLM
    scheduler metadata; checking device values on the host is intentionally
    avoided. Speculative metadata uses at most num_spec+1 tokens per request,
    accepted counts >=1, and one SSM destination slot per candidate. The conv
    cache retains width-1+num_spec history entries. Cache-all additionally uses
    scheduler block tables and block indices; block size must be divisible by 8.
    Non-speculative wide tables follow vLLM 0.24's effective convolution history.
    Empty requests retain their caches.
    Output padding is untouched.

    SSM and conv pages may share storage and include leading-stride padding;
    their dense per-page regions must be disjoint. Conv supports DS/SD layouts.
    Head/state dimensions must be positive and SSD chunk_size a positive power
    of two. Large states use tiled reductions, including a FP32 partial-output
    buffer for decode. SSD retains the native quadratic chunk workspace, so
    feasible shapes also depend on available device memory.
    """
    h, p, n, groups = _preflight(
        projected_states,
        output,
        conv_weight,
        conv_bias,
        A,
        D,
        dt_bias,
        conv_state,
        ssm_state,
        metadata,
        activation,
        cache_mode,
        num_spec,
        mamba_block_size,
        replay,
    )
    _modern_preflight(
        projected_states,
        output,
        conv_state,
        ssm_state,
        conv_weight,
        (conv_bias, A, D, dt_bias),
        metadata,
        cache_mode,
        num_spec,
        replay,
    )
    options, sr, rounds, hw = _rounding_options(
        rounding,
        replay,
        ssm_state,
        projected_states.device,
        (output, conv_state, ssm_state)
        + (
            tuple(
                replay[name]
                for name in (
                    "x_cache",
                    "dt_cache",
                    "B_cache",
                    "ring_start",
                    "prev_num_accepted",
                    "prev_query_len",
                )
                if replay.get(name) is not None
            )
            if replay
            else ()
        ),
    )
    td, tp = metadata.num_decode_tokens, metadata.num_prefill_tokens
    sr = sr and td > 0
    width = h * p
    dim = conv_weight.shape[0]
    xbc = projected_states[:, width : width + dim]
    dt = projected_states[:, width + dim :]
    with _device_fn.device(projected_states.device):
        rng = _rounding_seed(options, ssm_state) if sr and td else None
        if (
            metadata.num_prefills
            and tp
            and runtime.device.vendor_name == "ascend"
            and cache_mode != "all"
            and not num_spec
            and replay is None
            and _ascend_mamba.supports_ssd(metadata, h, p, n)
        ):
            _ascend_mamba.prefill(
                xbc[td : td + tp],
                dt[td : td + tp],
                conv_weight,
                conv_bias,
                conv_state,
                A,
                D,
                dt_bias,
                ssm_state,
                metadata,
                output[td : td + tp],
                groups,
                activation,
            )
        elif metadata.num_prefills and tp:
            cu = metadata.query_start_loc_p
            table = metadata.state_indices_tensor_p
            slots = table
            extended = cache_mode == "all" or num_spec > 0
            if cache_mode == "all":
                slots = select_slots(
                    table,
                    metadata.block_idx_last_computed_token[metadata.num_decodes :],
                )
            initial_mask = metadata.has_initial_states_p
            history = gather_conv_history(conv_state, slots) if extended else conv_state
            conv_out = convolution(
                xbc[td : td + tp],
                conv_weight,
                conv_bias,
                history,
                cu,
                slots,
                initial_mask,
                metadata.cu_chunk_seqlen_p,
                metadata.seq_idx_p,
                metadata.chunk_size,
                activation,
                write_cache=not extended,
                local_history=extended,
                history_length=conv_weight.shape[1] - 1,
            )
            if extended:
                apc = cache_mode == "all"
                size = conv_state.shape[1] * (conv_weight.shape[1] - 1)
                _store_conv_prefill[
                    lambda m: (
                        metadata.num_prefills,
                        table.shape[1] if apc else 1,
                        triton.cdiv(size, m["BLOCK"]),
                    )
                ](
                    xbc[td : td + tp],
                    history,
                    table,
                    slots,
                    initial_mask,
                    cu,
                    metadata.block_idx_first_scheduled_token_p if apc else None,
                    (
                        metadata.block_idx_last_scheduled_token[metadata.num_decodes :]
                        if apc
                        else None
                    ),
                    metadata.num_computed_tokens_p if apc else None,
                    conv_state,
                    size,
                    conv_weight.shape[1] - 1,
                    conv_state.shape[2],
                    slots.stride(0),
                    xbc.stride(0),
                    table.stride(0),
                    table.stride(1) if apc else 0,
                    *conv_state.stride(),
                    mamba_block_size if apc else 1,
                    apc,
                    initial_mask is not None,
                )
            x = conv_out[:, :width].view(tp, h, p)
            b = conv_out[:, width : width + groups * n].view(tp, groups, n)
            c = conv_out[:, width + groups * n :].view(tp, groups, n)
            initial = None
            if initial_mask is not None and metadata.prep_initial_states:
                initial = gather_initial(ssm_state, slots, initial_mask)
            dacs, deltas = _chunk_cumsum_fwd(
                dt[td : td + tp],
                A,
                metadata.chunk_size,
                metadata.cu_chunk_seqlen_p,
                dt_bias=dt_bias,
                dt_softplus=True,
            )
            partial = _chunk_state_fwd(b, x, deltas, dacs, metadata.cu_chunk_seqlen_p)
            nc = partial.shape[0]
            states = _state_passing_fwd(
                partial.view(nc, h, p * n),
                dacs,
                metadata.last_chunk_indices_p,
                initial_states=(
                    initial.view(metadata.num_prefills, h, p * n)
                    if initial is not None
                    else None
                ),
                out_dtype=ssm_state.dtype,
            ).view(nc, h, p, n)
            cb = _bmm_chunk_fwd(
                c,
                b,
                metadata.chunk_size,
                metadata.cu_chunk_seqlen_p,
                output_dtype=torch.float32,
            )
            # The 910B scan uses bounded dot tiles for every state size.
            ascend_scan = runtime.device.vendor_name == "ascend"
            if n > 128 or ascend_scan:
                scan = (
                    _tiled_chunk_scan
                    if ascend_scan or n > 256 or metadata.chunk_size > 256
                    else _large_chunk_scan
                )
                scan[
                    lambda m: (
                        triton.cdiv(metadata.chunk_size, m["BLOCK_T"])
                        * triton.cdiv(p, m["BLOCK_P"]),
                        nc,
                        h,
                    )
                ](
                    cb,
                    x,
                    deltas,
                    dacs,
                    c,
                    states,
                    initial,
                    metadata.seq_idx_p,
                    metadata.cu_chunk_seqlen_p,
                    D,
                    output[td : td + tp],
                    metadata.chunk_size,
                    h,
                    p,
                    n,
                    groups,
                    nc,
                    x.stride(0),
                    c.stride(0),
                    output.stride(0),
                    initial is not None,
                )
            else:
                _chunk_scan_fwd(
                    cb,
                    x,
                    deltas,
                    dacs,
                    c,
                    states,
                    metadata.cu_chunk_seqlen_p,
                    output[td : td + tp].view(tp, h, p),
                    metadata.seq_idx_p,
                    D=D,
                    initial_states=initial,
                )
            checkpoint = getattr(metadata, "checkpoint_meta", None)
            if checkpoint is not None:
                _checkpoint[
                    lambda m: (
                        triton.cdiv(
                            max(dim * (conv_weight.shape[1] - 1), h * p * n), m["BLOCK"]
                        ),
                        metadata.num_prefills,
                    )
                ](
                    xbc[td : td + tp],
                    conv_state,
                    states,
                    ssm_state,
                    cu,
                    checkpoint.checkpoint_offsets,
                    checkpoint.state_indices,
                    metadata.checkpoint_chunk_idx,
                    dim,
                    conv_weight.shape[1] - 1,
                    h * p * n,
                    xbc.stride(0),
                    *conv_state.stride(),
                    ssm_state.stride(0),
                    states.stride(0),
                )
            if cache_mode == "all":
                size = h * p * n
                _scatter_apc[
                    lambda m: (
                        triton.cdiv(size, m["BLOCK"]),
                        metadata.num_prefills,
                        table.shape[1],
                    )
                ](
                    states,
                    metadata.last_chunk_indices_p,
                    table,
                    cu,
                    metadata.block_idx_first_scheduled_token_p,
                    metadata.block_idx_last_scheduled_token[metadata.num_decodes :],
                    metadata.num_computed_tokens_p,
                    ssm_state,
                    size,
                    ssm_state.stride(0),
                    *table.stride(),
                    mamba_block_size,
                    metadata.chunk_size,
                )
            else:
                scatter_final(
                    states, metadata.last_chunk_indices_p, slots, cu, ssm_state
                )
            if (
                replay is not None
                and replay["backend"] == "flashinfer"
                and replay.get("updates_trackers", True)
            ):
                _track(replay, slots, 0)
        if (
            metadata.num_decodes
            and runtime.device.vendor_name == "ascend"
            and (replay is not None or (num_spec and n == 1024))
            and cache_mode != "all"
            and not sr
            and _ascend_mamba.uses_packed_decode(
                conv_weight,
                conv_state,
                ssm_state,
                metadata,
                replay,
                num_spec,
                xbc.dtype,
            )
        ):
            return _ascend_mamba.packed_decode(
                xbc[:td],
                dt[:td],
                conv_weight,
                conv_bias,
                conv_state,
                A,
                D,
                dt_bias,
                ssm_state,
                metadata,
                output[:td],
                groups,
                activation,
                replay,
            )
        if metadata.num_decodes and replay is not None:
            if (
                replay["backend"] == "flashinfer"
                and num_spec
                and replay.get("commits_trackers", True)
            ):
                _track(
                    replay,
                    metadata.replayssm_state_indices_d,
                    1,
                    metadata.num_accepted_tokens,
                    metadata.query_start_loc_d,
                )
            table = metadata.state_indices_tensor_d
            conv_out = torch.empty((td, dim), device=xbc.device, dtype=xbc.dtype)
            if runtime.device.vendor_name != "ascend":
                conv_out.copy_(xbc[:td])
            _conv_update_extended[
                lambda m: (metadata.num_decodes, triton.cdiv(dim, m["BLOCK_D"]))
            ](
                xbc,
                conv_weight,
                conv_bias,
                conv_state,
                metadata.query_start_loc_d,
                table,
                metadata.num_accepted_tokens,
                None,
                None,
                conv_out,
                dim,
                conv_weight.shape[1],
                num_spec + 1,
                num_spec + 1 if num_spec else table.shape[1],
                conv_state.shape[2],
                xbc.stride(0),
                *conv_weight.stride(),
                *conv_state.stride(),
                table.stride(0),
                table.stride(1) if table.ndim == 2 else 0,
                False,
                num_spec > 0,
                conv_bias is not None,
                activation in (True, "silu", "swish"),
            )
            _replay_decode(
                conv_out,
                dt[:td],
                A,
                D,
                dt_bias,
                ssm_state,
                metadata,
                output[:td],
                groups,
                replay,
                rng,
                sr,
                rounds,
                hw,
            )
        elif metadata.num_decodes and (num_spec > 0 or cache_mode == "all"):
            table = metadata.state_indices_tensor_d
            apc, spec = cache_mode == "all", metadata.num_accepted_tokens is not None
            init_idx = metadata.block_idx_last_computed_token if apc else None
            last_idx = metadata.block_idx_last_scheduled_token if apc else None
            prev_idx = (
                metadata.block_idx_last_scheduled_token_prev_step
                if apc and num_spec
                else None
            )
            accepted = metadata.num_accepted_tokens
            conv_out = torch.empty((td, dim), device=xbc.device, dtype=xbc.dtype)
            if runtime.device.vendor_name != "ascend":
                conv_out.copy_(xbc[:td])
            _conv_update_extended[
                lambda m: (metadata.num_decodes, triton.cdiv(dim, m["BLOCK_D"]))
            ](
                xbc,
                conv_weight,
                conv_bias,
                conv_state,
                metadata.query_start_loc_d,
                table,
                accepted,
                init_idx,
                last_idx,
                conv_out,
                dim,
                conv_weight.shape[1],
                num_spec + 1,
                table.shape[1] if not spec else num_spec + 1,
                conv_state.shape[2],
                xbc.stride(0),
                *conv_weight.stride(),
                *conv_state.stride(),
                *table.stride(),
                apc,
                spec,
                conv_bias is not None,
                activation in (True, "silu", "swish"),
            )
            if (
                runtime.device.vendor_name == "ascend"
                and spec
                and not apc
                and not sr
                and n <= 1024
            ):
                return _ascend_mamba.decode_spec(
                    conv_out,
                    dt,
                    A,
                    D,
                    dt_bias,
                    ssm_state,
                    metadata,
                    output,
                    groups,
                    num_spec,
                )
            block_n = min(triton.next_power_of_2(n), 256)
            splits = triton.cdiv(n, block_n)
            target = (
                torch.empty(
                    (td, width, splits), device=output.device, dtype=torch.float32
                )
                if splits > 1
                else output
            )
            kernel = (
                _decode_scan_rounded
                if sr and runtime.device.vendor_name == "ascend"
                else _decode_scan
            )
            kernel[
                lambda m: (
                    metadata.num_decodes * splits,
                    h,
                    triton.cdiv(p, m["BLOCK_P"]),
                )
            ](
                conv_out,
                dt,
                A,
                D,
                dt_bias,
                ssm_state,
                table,
                metadata.query_start_loc_d,
                accepted,
                prev_idx if apc and num_spec else init_idx,
                last_idx,
                prev_idx,
                target,
                rng,
                sr and (not spec or options.get("backend", "triton") == "flashinfer"),
                rounds,
                hw,
                h,
                p,
                n,
                groups,
                metadata.num_decodes,
                num_spec + 1,
                conv_out.stride(0),
                dt.stride(0),
                target.stride(0),
                ssm_state.stride(0),
                *table.stride(),
                apc,
                spec,
                block_n,
                splits,
            )
            if splits > 1:
                reduce_decode(
                    target,
                    output,
                    metadata.query_start_loc_d,
                    table,
                    metadata.num_decodes,
                )
        elif metadata.num_decodes:
            decode_slots = metadata.state_indices_tensor_d.view(-1)
            conv_out = convolution(
                xbc[:td],
                conv_weight,
                conv_bias,
                conv_state,
                metadata.query_start_loc_d,
                decode_slots,
                activation=activation,
            )
            decode(
                conv_out,
                dt[:td],
                A,
                D,
                dt_bias,
                ssm_state,
                decode_slots,
                metadata.query_start_loc_d,
                output[:td],
                groups,
                rng,
                sr,
                rounds,
                hw,
            )


def _profile_warmup(layer, projected):
    if (
        getattr(layer, "_flaggems_ssd_warmed_up", False)
        or getattr(layer, "model_config", None) is None
    ):
        return
    chunk = layer.model_config.get_mamba_chunk_size()
    h, p, n = layer.num_heads // layer.tp_size, layer.head_dim, layer.ssm_state_size
    dim, width = layer.conv_weights.shape
    tensor = lambda values: torch.tensor(
        values, device=projected.device, dtype=torch.int32
    )
    meta = SimpleNamespace(
        num_decodes=0,
        num_prefills=1,
        num_decode_tokens=0,
        num_prefill_tokens=chunk,
        num_accepted_tokens=None,
        state_indices_tensor_d=tensor([]).view(0, 1),
        state_indices_tensor_p=tensor([1]),
        query_start_loc_d=tensor([0]),
        query_start_loc_p=tensor([0, chunk]),
        chunk_size=chunk,
        cu_chunk_seqlen_p=tensor([0, chunk]),
        seq_idx_p=tensor([0]),
        last_chunk_indices_p=tensor([0]),
        prep_initial_states=False,
        has_initial_states_p=torch.zeros(
            (1,), device=projected.device, dtype=torch.bool
        ),
    )
    inputs = torch.zeros(
        (chunk, projected.shape[1]), device=projected.device, dtype=projected.dtype
    )
    out = torch.empty((chunk, h * p), device=projected.device, dtype=projected.dtype)
    conv = torch.zeros(
        (2, dim, width - 1), device=projected.device, dtype=projected.dtype
    )
    state = torch.zeros(
        (2, h, p, n), device=projected.device, dtype=layer.get_state_dtype()[1]
    )
    with torch.inference_mode():
        for initial in (False, True):
            meta.prep_initial_states = initial
            meta.has_initial_states_p = torch.full(
                (1,), initial, device=projected.device, dtype=torch.bool
            )
            mamba_mixer2_forward(
                inputs,
                out,
                conv_weight=layer.conv_weights,
                conv_bias=layer.conv1d.bias,
                A=layer.A,
                D=layer.D,
                dt_bias=layer.dt_bias,
                conv_state=conv,
                ssm_state=state,
                metadata=meta,
                activation=layer.activation,
            )
    layer._flaggems_ssd_warmed_up = True


@lru_cache(None)
def _capture_entry():
    capture = sys.modules.get("vllm.compilation.breakable_cudagraph")
    eager_break_during_capture = getattr(capture, "eager_break_during_capture", None)
    if eager_break_during_capture is None:
        return _mamba_mixer2
    return eager_break_during_capture(_mamba_mixer2)


def mamba_mixer2(projected_states, output, layer_name):
    """vLLM 0.32 entry, including breakable CUDA graph capture semantics."""
    return _capture_entry()(projected_states, output, layer_name)


def _mamba_mixer2(
    projected_states, output, layer_name, *, forward=mamba_mixer2_forward
):
    """vLLM custom-op compatible entry; reads context, writes output and caches.

    This function does not register/replace torch.ops.vllm. The caller/plugin
    explicitly selects the exported entry.
    """
    forward_context = sys.modules.get("vllm.forward_context")
    mamba_utils = sys.modules.get("vllm.model_executor.layers.mamba.mamba_utils")
    torch_utils = sys.modules.get("vllm.utils.torch_utils")
    get_forward_context = getattr(forward_context, "get_forward_context", None)
    if get_forward_context is None:
        raise ImportError("vllm.forward_context is not loaded")
    is_conv_state_dim_first = getattr(
        mamba_utils,
        "is_conv_state_dim_first",
        lambda: os.environ.get("VLLM_SSM_CONV_STATE_LAYOUT", "SD") == "DS",
    )
    resolve_layer_name = getattr(torch_utils, "_resolve_layer_name", None)
    if resolve_layer_name is None:

        def resolve_layer_name(layer):
            if isinstance(layer, str):
                return layer
            return getattr(layer, "value", layer)

    name = resolve_layer_name(layer_name)
    context = get_forward_context()
    layer = context.no_compile_layers[name]
    meta = (
        context.attn_metadata.get(name) if context.attn_metadata is not None else None
    )
    if meta is None:
        _profile_warmup(layer, projected_states)
        return
    config = getattr(layer, "mamba_config", None)
    rounding = (
        dict(
            backend=getattr(config.backend, "value", config.backend),
            enable_stochastic_rounding=config.enable_stochastic_rounding,
            stochastic_rounding_philox_rounds=config.stochastic_rounding_philox_rounds,
        )
        if config is not None
        else None
    )
    replay = None
    if getattr(layer, "use_replayssm", False):
        replay = dict(
            backend=getattr(config.backend, "value", config.backend),
            window=layer.replayssm_buffer_len,
            x_cache=layer.kv_cache[2],
            dt_cache=layer.kv_cache[3],
            B_cache=layer.kv_cache[4],
            ring_start=getattr(layer, "_replayssm_ring_start", None),
            prev_num_accepted=getattr(layer, "_replayssm_prev_num_accepted", None),
            prev_query_len=getattr(layer, "_replayssm_prev_query_len", None),
            commits_trackers=getattr(layer, "_commits_replayssm_trackers", True),
            updates_trackers=getattr(layer, "_updates_replayssm_trackers", True),
            num_spec=layer.num_spec,
        )
    conv = layer.kv_cache[0]
    if not is_conv_state_dim_first():
        conv = conv.transpose(-1, -2)
    return forward(
        projected_states,
        output,
        conv_weight=layer.conv_weights,
        conv_bias=layer.conv1d.bias,
        A=layer.A,
        D=layer.D,
        dt_bias=layer.dt_bias,
        conv_state=conv,
        ssm_state=layer.kv_cache[1],
        metadata=meta,
        activation=layer.activation,
        cache_mode=layer.cache_config.mamba_cache_mode,
        num_spec=layer.num_spec,
        mamba_block_size=getattr(layer.cache_config, "mamba_block_size", None),
        replay=replay,
        rounding=rounding,
    )


# MetaX AABS can shrink BLOCK_K to CHUNK=8 without restoring tl.dot's K>=16
# constraint. Apply the bound after autotuning and before JIT compilation; the
# same heuristic is captured by libentry for subsequent cached launches.
# Keep this override at the end so other vendors retain their JIT cache keys.
if runtime.device.vendor_name == "metax":
    _tiled_chunk_scan = libentry()(
        libtuner(
            configs=runtime.get_tuned_config("mamba2_tiled_chunk_scan"),
            key=["CHUNK", "H", "P", "N", "G"],
            warmup=2,
            rep=5,
        )(
            triton.heuristics({"BLOCK_K": lambda args: max(args["BLOCK_K"], 16)})(
                _tiled_chunk_scan.jit_function
            )
        )
    )

# Only the Ascend runtime binds these variants. Keep the existing kernels and
# autotuning keys of the other backends, including the MetaX heuristic above.
if runtime.device.vendor_name == "ascend":
    from flaggems_vllm.runtime.backend._ascend.ops import mamba_mixer2 as _ascend_mamba
    from flaggems_vllm.runtime.backend._ascend.ops.mamba_mixer2 import (  # noqa: F811
        _bmm_chunk_fwd,
        _conv_update_extended,
        _decode_rounded,
        _decode_scan_rounded,
        _eager_rounding_seed,
        _gather,
        _reduce_decode,
        _replay_scan_rounded,
        _round_fp16,
        _store_conv_prefill,
        _tiled_chunk_scan,
        convolution,
        decode,
        graph_rounding_seed,
    )
