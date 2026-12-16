# Copyright 2026 FlagOS Contributors
# Copyright contributors to the vLLM project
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

"""Ascend 910B4-optimized Triton implementation of the vLLM Mamba-1 mixer."""

from __future__ import annotations

import contextlib
import logging
import os
import threading

import torch
import triton
import triton.language as tl

try:
    from triton.language.extra.cann.extension import extract_slice, insert_slice
except ImportError:  # pragma: no cover - depends on the Triton build
    try:
        import triton.experimental.tle as _tle

        extract_slice = _tle.dsa.extract_slice
        insert_slice = _tle.dsa.insert_slice
    except (ImportError, AttributeError) as _exc:  # pragma: no cover
        raise ModuleNotFoundError(
            "Ascend mamba_mixer requires extract_slice/insert_slice from "
            "triton.language.extra.cann.extension or triton.experimental.tle."
        ) from _exc

try:
    import triton.experimental.tle.language as _tle_lang

    _HAS_TLE_UB = all(
        hasattr(_tle_lang.dsa, _name)
        for _name in ("alloc", "copy", "subview", "to_tensor")
    ) and hasattr(getattr(_tle_lang.dsa, "ascend", None), "UB")
except ImportError:
    _tle_lang = None
    _HAS_TLE_UB = False

from flaggems_vllm.ops.mamba_mixer import (
    _check_contiguous,
    _mamba_conv1d_varlen_kernel,
    _mamba_selective_scan_varlen_kernel,
)
from flaggems_vllm.runtime import torch_device_fn

_MAX_LAUNCH_BLOCKS = 65_535
_DECODE_CONV_BLOCK_I = 128
_DECODE_SCAN_BLOCK_I = 128
_PREFILL_CONV_BLOCK_I = 64
_CONV_STATE_BLOCK_I = 64
_SHORT_PREFILL_MAX_TOKENS = 256
_MAX_POOLED_SCRATCH_BYTES = 64 << 20

_KERNEL_PARAM_SPEC: dict[int, tuple[tuple[int, int, bool], ...]] = {}
_COMPILED_CACHE: dict[tuple, tuple] = {}
_SCRATCH_POOL: dict[tuple[int, int], torch.Tensor] = {}
_COMPILE_LOCK = threading.Lock()
logger = logging.getLogger(__name__)


@contextlib.contextmanager
def _all_blocks_parallel(enabled: bool):
    """Control TRITON_ALL_BLOCKS_PARALLEL during Ascend kernel compilation.

    flag_gems's sparse_attention sets TRITON_ALL_BLOCKS_PARALLEL=1 process-wide
    at import time, which miscompiles >40-block decode/scan grids on CANN 9.0.0
    so block 0 re-executes and corrupts in-place conv_state / ssm_state.
    Conversely, _ascend_scan_short_prefill_kernel requires auto-blockify loop
    lowering on CANN 9.0.0 for its dynamic token recurrence.
    """
    with _COMPILE_LOCK:
        had_var = "TRITON_ALL_BLOCKS_PARALLEL" in os.environ
        saved = os.environ.get("TRITON_ALL_BLOCKS_PARALLEL")
        if enabled:
            os.environ["TRITON_ALL_BLOCKS_PARALLEL"] = "1"
        else:
            os.environ.pop("TRITON_ALL_BLOCKS_PARALLEL", None)
        try:
            yield
        finally:
            if had_var:
                os.environ["TRITON_ALL_BLOCKS_PARALLEL"] = saved
            else:
                os.environ.pop("TRITON_ALL_BLOCKS_PARALLEL", None)


def _get_scratch(
    dev: torch.device, dev_idx: int, stream: int, total_bytes: int
) -> torch.Tensor:
    """Return a contiguous uint8 workspace buffer of at least total_bytes."""
    if total_bytes > _MAX_POOLED_SCRATCH_BYTES:
        return torch.empty((total_bytes,), device=dev, dtype=torch.uint8)
    key = (dev_idx, stream)
    buf = _SCRATCH_POOL.get(key)
    if buf is None or buf.numel() < total_bytes:
        buf = torch.empty((total_bytes,), device=dev, dtype=torch.uint8)
        _SCRATCH_POOL[key] = buf
    return buf


def _launch(
    kernel,
    grid: tuple[int, ...],
    args: tuple,
    *,
    dev_idx: int | None = None,
    stream: int | None = None,
    all_blocks_parallel: bool = False,
    **opts,
) -> None:
    """Dispatch a Triton kernel via its cached CompiledKernel to skip binder overhead."""
    knobs = getattr(triton, "knobs", None)
    enter_hook = getattr(knobs.runtime, "launch_enter_hook", None) if knobs else None
    exit_hook = getattr(knobs.runtime, "launch_exit_hook", None) if knobs else None
    if bool(getattr(enter_hook, "calls", enter_hook)) or bool(
        getattr(exit_hook, "calls", exit_hook)
    ):
        with _all_blocks_parallel(all_blocks_parallel):
            kernel[grid](*args, **opts)
        return

    kid = id(kernel)
    spec = _KERNEL_PARAM_SPEC.get(kid)
    if spec is None:
        items: list[tuple[int, int, bool]] = []
        for idx, p in enumerate(kernel.params):
            if p.is_constexpr:
                items.append((idx, 0, False))
            elif not p.do_not_specialize:
                items.append((idx, 1, not p.do_not_specialize_on_alignment))
            elif not p.do_not_specialize_on_alignment:
                items.append((idx, 2, True))
        spec = tuple(items)
        _KERNEL_PARAM_SPEC[kid] = spec

    if dev_idx is None:
        dev_idx = torch_device_fn.current_device()
    if stream is None:
        stream = torch_device_fn.current_stream(dev_idx).npu_stream

    key_parts = [kid, dev_idx, all_blocks_parallel]
    if opts:
        key_parts.append(tuple(sorted(opts.items())))
    for idx, kind, spec_align in spec:
        val = args[idx]
        if kind == 0:
            key_parts.append((type(val), val))
        elif val is None:
            key_parts.append(None)
        elif isinstance(val, torch.Tensor):
            if spec_align:
                ptr = val.data_ptr()
                key_parts.append((val.dtype, (ptr & -ptr) & 31))
            else:
                key_parts.append(val.dtype)
        elif kind == 1 and isinstance(val, int) and not isinstance(val, bool):
            if val == 1:
                key_parts.append(1)
            elif spec_align:
                key_parts.append((val & -val) & 31)
            else:
                key_parts.append(-1)
        elif isinstance(val, bool):
            key_parts.append(bool)
        else:
            key_parts.append(type(val))

    key = tuple(key_parts)
    entry = _COMPILED_CACHE.get(key)
    if entry is None:
        with _all_blocks_parallel(all_blocks_parallel):
            entry = _COMPILED_CACHE.get(key)
            if entry is None:
                ck = kernel.warmup(*args, grid=grid, **opts)
                ck._init_handles()
                entry = (ck, ck._run, ck.function, ck.packed_metadata)
                _COMPILED_CACHE[key] = entry

    _, run_fn, fn, packed = entry
    gx = grid[0]
    gy = grid[1] if len(grid) > 1 else 1
    gz = grid[2] if len(grid) > 2 else 1
    run_fn(gx, gy, gz, stream, fn, packed, None, None, None, *args)


# ---------------------------------------------------------------------------
# Linear projections (Vector GEMV for small M, Cube GEMM for larger M)
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["M", "stride_xm", "stride_ym"])
def _ascend_gemv_kernel(
    X,
    W,
    BIAS,
    Y,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    stride_xm,
    stride_wn: tl.constexpr,
    stride_ym,
    HAS_BIAS: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    """Vector-core GEMV with fused bias for small-M decode projections."""
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    offs_n = pid_n * BN + tl.arange(0, BN)
    n_mask = offs_n < N
    acc = tl.zeros((BN,), dtype=tl.float32)
    x_row = X + pid_m * stride_xm
    for k0 in range(0, K, BK):
        k = k0 + tl.arange(0, BK)
        k_mask = k < K
        xv = tl.load(x_row + k, mask=k_mask, other=0.0).to(tl.float32)
        wv = tl.load(
            W + offs_n[:, None] * stride_wn + k[None, :],
            mask=n_mask[:, None] & k_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        acc += tl.sum(wv * xv[None, :], axis=1)
    if HAS_BIAS:
        acc += tl.load(BIAS + offs_n, mask=n_mask, other=0.0).to(tl.float32)
    tl.store(
        Y + pid_m * stride_ym + offs_n,
        acc.to(Y.dtype.element_ty),
        mask=n_mask,
    )


@triton.jit
def _ascend_linear_kernel(
    X,
    W,
    Y,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    STRIDE_X: tl.constexpr,
    STRIDE_YM: tl.constexpr,
    STRIDE_YN: tl.constexpr,
    tile_offset,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    USE_IEEE: tl.constexpr,
):
    """Cube-core GEMM with FP32 accumulation and dtype-optimal dot precision."""
    tile = tile_offset + tl.program_id(0)
    tiles_m = tl.cdiv(M, BM)
    rows = (tile % tiles_m) * BM + tl.arange(0, BM)
    cols = (tile // tiles_m) * BN + tl.arange(0, BN)
    offsets = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for tile_k in range(tl.cdiv(K, BK)):
        k = tile_k * BK + offsets
        x = tl.load(
            X + rows[:, None] * STRIDE_X + k[None, :],
            (rows[:, None] < M) & (k[None, :] < K),
            0,
        )
        w = tl.load(
            W + cols[:, None] * K + k[None, :],
            (cols[:, None] < N) & (k[None, :] < K),
            0,
        )
        if USE_IEEE:
            acc += tl.dot(x, tl.trans(w), input_precision="ieee")
        else:
            acc += tl.dot(x, tl.trans(w))
    tl.store(
        Y + rows[:, None] * STRIDE_YM + cols[None, :] * STRIDE_YN,
        acc.to(Y.dtype.element_ty),
        (rows[:, None] < M) & (cols[None, :] < N),
    )


@triton.jit
def _add_bias_kernel(
    ACC,
    BIAS,
    Y,
    M: tl.constexpr,
    N: tl.constexpr,
    STRIDE_YM: tl.constexpr,
    STRIDE_YN: tl.constexpr,
    block_offset,
    BLOCK: tl.constexpr,
):
    idx = (block_offset + tl.program_id(0)) * BLOCK + tl.arange(0, BLOCK)
    mask = idx < M * N
    row, col = idx // N, idx % N
    value = tl.load(ACC + idx, mask, 0)
    bias = tl.load(BIAS + col).to(tl.float32)
    tl.store(Y + row * STRIDE_YM + col * STRIDE_YN, value + bias, mask)


def _linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    out: torch.Tensor,
    *,
    dev_idx: int | None = None,
    stream: int | None = None,
) -> None:
    m, k = x.shape
    n = weight.shape[0]
    # Cube stores and 1D vector stores require unit column stride.
    dst = out
    if not out.is_contiguous():
        dst = torch.empty((m, n), device=x.device, dtype=out.dtype)

    if m <= 8:
        bn = 16 if n <= 1024 else 64
        bk = min(triton.next_power_of_2(k), 256)
        _launch(
            _ascend_gemv_kernel,
            (triton.cdiv(n, bn), m),
            (
                x,
                weight,
                bias,
                dst,
                m,
                n,
                k,
                x.stride(0),
                weight.stride(0),
                dst.stride(0),
                bias is not None,
                bn,
                bk,
            ),
            dev_idx=dev_idx,
            stream=stream,
        )
    else:
        # Keep the accumulator in FP32 until the bias is applied. A separate
        # vector launch avoids the Ascend 910B mixed cube/vector bias epilogue.
        acc = (
            dst
            if bias is None
            else torch.empty((m, n), device=x.device, dtype=torch.float32)
        )
        use_ieee = x.dtype != torch.float16
        if m >= 128:
            if n <= 128 or x.dtype == torch.float32:
                bm, bn, bk = 128, 128, 64
            else:
                bm, bn, bk = 128, 256, 64
        elif m >= 32:
            bm, bn, bk = 32, 64, 64
        else:
            bm, bn, bk = 16, 32, 64
        tiles = triton.cdiv(m, bm) * triton.cdiv(n, bn)
        w_dtype = weight
        for offset in range(0, tiles, _MAX_LAUNCH_BLOCKS):
            grid = (min(tiles - offset, _MAX_LAUNCH_BLOCKS),)
            _launch(
                _ascend_linear_kernel,
                grid,
                (
                    x,
                    w_dtype,
                    acc,
                    m,
                    n,
                    k,
                    x.stride(0),
                    acc.stride(0),
                    acc.stride(1),
                    offset,
                    bm,
                    bn,
                    bk,
                    use_ieee,
                ),
                dev_idx=dev_idx,
                stream=stream,
            )
        if bias is not None:
            blocks = triton.cdiv(m * n, 256)
            for offset in range(0, blocks, _MAX_LAUNCH_BLOCKS):
                grid = (min(blocks - offset, _MAX_LAUNCH_BLOCKS),)
                _launch(
                    _add_bias_kernel,
                    grid,
                    (acc, bias, dst, m, n, dst.stride(0), dst.stride(1), offset, 256),
                    dev_idx=dev_idx,
                    stream=stream,
                )

    if dst is not out:
        out[:m].copy_(dst)


# ---------------------------------------------------------------------------
# Conv1D kernels (contiguous decode fast path + parallel chunked prefill)
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["num_sequences"])
def _ascend_decode_conv_sd_kernel(
    PROJ,
    WEIGHT,
    BIAS,
    CONV_STATE,
    CACHE_INDICES,
    HAS_INITIAL_STATE,
    CONV_OUT,
    num_sequences,
    intermediate_size: tl.constexpr,
    stride_w_i: tl.constexpr,
    stride_state_slot: tl.constexpr,
    stride_state_k: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    HAS_CONV_STATE: tl.constexpr,
    HAS_CACHE_INDICES: tl.constexpr,
    HAS_INITIAL_STATE_PTR: tl.constexpr,
    INIT_ALL_TRUE: tl.constexpr,
    APPLY_SILU: tl.constexpr,
    NULL_BLOCK_ID: tl.constexpr,
    KERNEL_SIZE: tl.constexpr,
    BT_SEQ: tl.constexpr,
    BI: tl.constexpr,
):
    """Decode Conv1D for SD layout (stride_state_i == 1) with batched weight reuse."""
    b0 = tl.program_id(0) * BT_SEQ
    ci = tl.program_id(1)
    ch = ci * BI + tl.arange(0, BI)
    ch_mask = ch < intermediate_size

    bias = tl.zeros((BI,), dtype=tl.float32)
    if HAS_BIAS:
        bias = tl.load(BIAS + ch, mask=ch_mask, other=0.0).to(tl.float32)

    w_last = tl.load(
        WEIGHT + ch * stride_w_i + (KERNEL_SIZE - 1), mask=ch_mask, other=0.0
    ).to(tl.float32)

    if BT_SEQ > 1 and KERNEL_SIZE <= 4:
        w0 = tl.zeros((BI,), dtype=tl.float32)
        w1 = tl.zeros((BI,), dtype=tl.float32)
        w2 = tl.zeros((BI,), dtype=tl.float32)
        if KERNEL_SIZE >= 2:
            w0 = tl.load(WEIGHT + ch * stride_w_i + 0, mask=ch_mask, other=0.0).to(
                tl.float32
            )
        if KERNEL_SIZE >= 3:
            w1 = tl.load(WEIGHT + ch * stride_w_i + 1, mask=ch_mask, other=0.0).to(
                tl.float32
            )
        if KERNEL_SIZE >= 4:
            w2 = tl.load(WEIGHT + ch * stride_w_i + 2, mask=ch_mask, other=0.0).to(
                tl.float32
            )

    for bi in range(BT_SEQ):
        seq_id = b0 + bi
        if seq_id < num_sequences:
            slot = seq_id
            if HAS_CACHE_INDICES:
                slot = tl.load(CACHE_INDICES + seq_id).to(tl.int32)
            slot_valid = (slot != NULL_BLOCK_ID) & (slot >= 0)
            safe_slot = tl.where(slot_valid, slot, 0)

            init_state = INIT_ALL_TRUE
            if HAS_INITIAL_STATE_PTR:
                init_state = tl.load(HAS_INITIAL_STATE + seq_id).to(tl.int1)

            x = tl.load(
                PROJ + seq_id * (2 * intermediate_size) + ch,
                mask=ch_mask,
                other=0.0,
            ).to(tl.float32)
            acc = bias + x * w_last

            if HAS_CONV_STATE:
                state_base = CONV_STATE + safe_slot * stride_state_slot + ch
                use_hist = slot_valid & init_state
                if BT_SEQ > 1 and KERNEL_SIZE <= 4:
                    h0 = tl.zeros((BI,), dtype=tl.float32)
                    h1 = tl.zeros((BI,), dtype=tl.float32)
                    h2 = tl.zeros((BI,), dtype=tl.float32)
                    if use_hist:
                        if KERNEL_SIZE >= 2:
                            h0 = tl.load(
                                state_base + 0 * stride_state_k,
                                mask=ch_mask,
                                other=0.0,
                            ).to(tl.float32)
                        if KERNEL_SIZE >= 3:
                            h1 = tl.load(
                                state_base + 1 * stride_state_k,
                                mask=ch_mask,
                                other=0.0,
                            ).to(tl.float32)
                        if KERNEL_SIZE >= 4:
                            h2 = tl.load(
                                state_base + 2 * stride_state_k,
                                mask=ch_mask,
                                other=0.0,
                            ).to(tl.float32)
                    if KERNEL_SIZE >= 2:
                        acc += h0 * w0
                    if KERNEL_SIZE >= 3:
                        acc += h1 * w1
                    if KERNEL_SIZE >= 4:
                        acc += h2 * w2
                    if slot_valid:
                        if KERNEL_SIZE == 2:
                            tl.store(
                                state_base + 0 * stride_state_k,
                                x.to(CONV_STATE.dtype.element_ty),
                                mask=ch_mask,
                            )
                        elif KERNEL_SIZE == 3:
                            tl.store(
                                state_base + 0 * stride_state_k,
                                h1.to(CONV_STATE.dtype.element_ty),
                                mask=ch_mask,
                            )
                            tl.store(
                                state_base + 1 * stride_state_k,
                                x.to(CONV_STATE.dtype.element_ty),
                                mask=ch_mask,
                            )
                        elif KERNEL_SIZE == 4:
                            tl.store(
                                state_base + 0 * stride_state_k,
                                h1.to(CONV_STATE.dtype.element_ty),
                                mask=ch_mask,
                            )
                            tl.store(
                                state_base + 1 * stride_state_k,
                                h2.to(CONV_STATE.dtype.element_ty),
                                mask=ch_mask,
                            )
                            tl.store(
                                state_base + 2 * stride_state_k,
                                x.to(CONV_STATE.dtype.element_ty),
                                mask=ch_mask,
                            )
                else:
                    for j in tl.static_range(KERNEL_SIZE - 1):
                        w_j = tl.load(
                            WEIGHT + ch * stride_w_i + j, mask=ch_mask, other=0.0
                        ).to(tl.float32)
                        if use_hist:
                            h_j = tl.load(
                                state_base + j * stride_state_k,
                                mask=ch_mask,
                                other=0.0,
                            ).to(tl.float32)
                        else:
                            h_j = tl.zeros((BI,), dtype=tl.float32)
                        acc += h_j * w_j
                        if j > 0 and slot_valid:
                            tl.store(
                                state_base + (j - 1) * stride_state_k,
                                h_j.to(CONV_STATE.dtype.element_ty),
                                mask=ch_mask,
                            )
                    if slot_valid:
                        tl.store(
                            state_base + (KERNEL_SIZE - 2) * stride_state_k,
                            x.to(CONV_STATE.dtype.element_ty),
                            mask=ch_mask,
                        )

            if APPLY_SILU:
                acc = acc / (1.0 + tl.exp(-acc))
            tl.store(
                CONV_OUT + seq_id * intermediate_size + ch,
                acc.to(CONV_OUT.dtype.element_ty),
                mask=ch_mask,
            )


@triton.jit
def _ascend_decode_conv_kernel(
    PROJ,
    WEIGHT,
    BIAS,
    CONV_STATE,
    CACHE_INDICES,
    HAS_INITIAL_STATE,
    CONV_OUT,
    intermediate_size,
    stride_w_i: tl.constexpr,
    stride_state_slot,
    stride_state_i,
    HAS_BIAS: tl.constexpr,
    HAS_CACHE_INDICES: tl.constexpr,
    HAS_INITIAL_STATE_PTR: tl.constexpr,
    INIT_ALL_TRUE: tl.constexpr,
    APPLY_SILU: tl.constexpr,
    NULL_BLOCK_ID: tl.constexpr,
    KERNEL_SIZE: tl.constexpr,
    BI: tl.constexpr,
):
    """Decode Conv1D using contiguous 2D block DMA for [slots, I, K-1] caches."""
    seq_id = tl.program_id(0)
    ci = tl.program_id(1)
    ch_off = ci * BI
    ch = ch_off + tl.arange(0, BI)
    ch_mask = ch < intermediate_size

    slot = seq_id
    if HAS_CACHE_INDICES:
        slot = tl.load(CACHE_INDICES + seq_id).to(tl.int32)
    slot_valid = (slot != NULL_BLOCK_ID) & (slot >= 0)
    safe_slot = tl.where(slot_valid, slot, 0)

    init_state = INIT_ALL_TRUE
    if HAS_INITIAL_STATE_PTR:
        init_state = tl.load(HAS_INITIAL_STATE + seq_id).to(tl.int1)

    state_len: tl.constexpr = KERNEL_SIZE - 1
    k4 = tl.arange(0, 4)
    w2 = tl.load(
        WEIGHT + ch[:, None] * stride_w_i + k4[None, :],
        mask=ch_mask[:, None] & (k4[None, :] < KERNEL_SIZE),
        other=0.0,
    ).to(tl.float32)

    state_base = (
        CONV_STATE + safe_slot * stride_state_slot + ch[:, None] * stride_state_i
    )
    if slot_valid and init_state:
        cs2 = tl.load(
            state_base + k4[None, :],
            mask=ch_mask[:, None] & (k4[None, :] < state_len),
            other=0.0,
        ).to(tl.float32)
    else:
        cs2 = tl.zeros((BI, 4), dtype=tl.float32)

    x = tl.load(
        PROJ + seq_id * (2 * intermediate_size) + ch, mask=ch_mask, other=0.0
    ).to(tl.float32)
    full_x = insert_slice(
        cs2, x[:, None], offsets=(0, state_len), sizes=(BI, 1), strides=(1, 1)
    )
    acc = tl.sum(full_x * w2, axis=1)
    if HAS_BIAS:
        acc += tl.load(BIAS + ch, mask=ch_mask, other=0.0).to(tl.float32)
    if APPLY_SILU:
        acc = acc / (1.0 + tl.exp(-acc))
    tl.store(
        CONV_OUT + seq_id * intermediate_size + ch,
        acc.to(CONV_OUT.dtype.element_ty),
        mask=ch_mask,
    )

    if slot_valid:
        new_cs = tl.zeros((BI, 4), dtype=tl.float32)
        if state_len == 1:
            new_cs = insert_slice(
                new_cs, x[:, None], offsets=(0, 0), sizes=(BI, 1), strides=(1, 1)
            )
        elif state_len == 2:
            h1 = extract_slice(cs2, offsets=(0, 1), sizes=(BI, 1), strides=(1, 1))
            new_cs = insert_slice(
                new_cs, h1, offsets=(0, 0), sizes=(BI, 1), strides=(1, 1)
            )
            new_cs = insert_slice(
                new_cs, x[:, None], offsets=(0, 1), sizes=(BI, 1), strides=(1, 1)
            )
        else:
            tail2 = extract_slice(cs2, offsets=(0, 1), sizes=(BI, 2), strides=(1, 1))
            new_cs = insert_slice(
                new_cs, tail2, offsets=(0, 0), sizes=(BI, 2), strides=(1, 1)
            )
            new_cs = insert_slice(
                new_cs, x[:, None], offsets=(0, 2), sizes=(BI, 1), strides=(1, 1)
            )
        tl.store(
            state_base + k4[None, :],
            new_cs.to(CONV_STATE.dtype.element_ty),
            mask=ch_mask[:, None] & (k4[None, :] < state_len),
        )


@triton.jit(do_not_specialize=["num_sequences", "max_chunks"])
def _ascend_build_chunks_kernel(
    QUERY_START_LOC,
    CHUNK_SEQ_ID,
    CHUNK_START,
    CHUNK_END,
    SEQ_CHUNK_OFF,
    num_sequences,
    max_chunks,
    CHUNK_SIZE: tl.constexpr,
):
    """Build per-sequence chunk ranges on NPU without CPU-GPU sync."""
    cid = 0
    for s in range(num_sequences):
        tl.store(SEQ_CHUNK_OFF + s, cid)
        s_start = tl.load(QUERY_START_LOC + s).to(tl.int32)
        s_end = tl.load(QUERY_START_LOC + s + 1).to(tl.int32)
        t = s_start
        while t < s_end:
            t_next = tl.minimum(t + CHUNK_SIZE, s_end)
            tl.store(CHUNK_SEQ_ID + cid, s)
            tl.store(CHUNK_START + cid, t)
            tl.store(CHUNK_END + cid, t_next)
            cid += 1
            t = t_next
    tl.store(SEQ_CHUNK_OFF + num_sequences, cid)
    for k in range(cid, max_chunks):
        tl.store(CHUNK_SEQ_ID + k, -1)


@triton.jit(do_not_specialize=["total_tokens"])
def _ascend_prefill_conv_parallel_kernel(
    PROJ,
    WEIGHT,
    BIAS,
    CONV_STATE,
    QUERY_START_LOC,
    CACHE_INDICES,
    HAS_INITIAL_STATE,
    CONV_OUT,
    total_tokens,
    intermediate_size,
    stride_w_i: tl.constexpr,
    stride_w_k: tl.constexpr,
    stride_state_slot,
    stride_state_i,
    stride_state_k,
    HAS_BIAS: tl.constexpr,
    HAS_CONV_STATE: tl.constexpr,
    UPDATE_CONV_STATE: tl.constexpr,
    HAS_QSL_SEQ: tl.constexpr,
    HAS_CACHE_INDICES: tl.constexpr,
    HAS_INITIAL_STATE_PTR: tl.constexpr,
    INIT_ALL_TRUE: tl.constexpr,
    APPLY_SILU: tl.constexpr,
    NULL_BLOCK_ID: tl.constexpr,
    KERNEL_SIZE: tl.constexpr,
    BT: tl.constexpr,
    BI: tl.constexpr,
    USE_TLE_UB: tl.constexpr,
):
    """Parallel Conv1D across time chunks or short sequences with optional inline state update."""
    pid0 = tl.program_id(0)
    ci = tl.program_id(1)
    ch_off = ci * BI
    ch = ch_off + tl.arange(0, BI)
    ch_mask = ch < intermediate_size

    if HAS_QSL_SEQ:
        seq_id = pid0
        seq_start = tl.load(QUERY_START_LOC + seq_id).to(tl.int32)
        seq_end = tl.load(QUERY_START_LOC + seq_id + 1).to(tl.int32)
        tok_start = seq_start
        tok_end = seq_end
        local_t0 = 0
        seq_len = seq_end - seq_start
        if seq_len <= 0:
            return
    else:
        seq_id = 0
        seq_start = 0
        seq_end = total_tokens
        tok_start = pid0 * BT
        tok_end = tl.minimum(tok_start + BT, total_tokens)
        local_t0 = tok_start
        seq_len = total_tokens
        if tok_start >= tok_end:
            return

    if HAS_BIAS:
        bias = tl.load(BIAS + ch, mask=ch_mask, other=0.0).to(tl.float32)
        acc = tl.broadcast_to(bias[None, :], (BT, BI))
    else:
        acc = tl.zeros((BT, BI), dtype=tl.float32)

    slot = seq_id
    if HAS_CACHE_INDICES:
        slot = tl.load(CACHE_INDICES + seq_id).to(tl.int32)
    slot_valid = (slot != NULL_BLOCK_ID) & (slot >= 0)
    safe_slot = tl.where(slot_valid, slot, 0)

    init_state = INIT_ALL_TRUE
    if HAS_INITIAL_STATE_PTR:
        init_state = tl.load(HAS_INITIAL_STATE + seq_id).to(tl.int1)

    history_width: tl.constexpr = KERNEL_SIZE - 1
    row_idx = tl.arange(0, BT)
    seq_proj = PROJ + seq_start * (2 * intermediate_size)
    if USE_TLE_UB and local_t0 >= history_width:
        valid_t = tok_end - tok_start
        x_ub = _tle_lang.dsa.alloc(
            [BT + 4, BI],
            dtype=PROJ.dtype.element_ty,
            mem_addr_space=_tle_lang.dsa.ascend.UB,
        )
        _tle_lang.dsa.copy(
            seq_proj
            + (local_t0 - 3 + tl.arange(0, BT + 4)[:, None]) * (2 * intermediate_size)
            + ch[None, :],
            x_ub,
            [valid_t + 3, BI],
        )
        for tap in tl.static_range(KERNEL_SIZE):
            xt = _tle_lang.dsa.to_tensor(
                _tle_lang.dsa.subview(x_ub, [tap, 0], [BT, BI], [1, 1]),
                writable=False,
            ).to(tl.float32)
            wt = tl.load(
                WEIGHT + ch * stride_w_i + tap * stride_w_k, mask=ch_mask, other=0.0
            ).to(tl.float32)
            acc += xt * wt[None, :]
    else:
        for tap in tl.static_range(KERNEL_SIZE):
            off_t = local_t0 - (history_width - tap)
            p_x = tl.make_block_ptr(
                base=seq_proj,
                shape=(seq_len, intermediate_size),
                strides=(2 * intermediate_size, 1),
                offsets=(off_t, ch_off),
                block_shape=(BT, BI),
                order=(1, 0),
            )
            x = tl.load(p_x, boundary_check=(0, 1), padding_option="zero").to(
                tl.float32
            )
            if HAS_CONV_STATE:
                if (
                    slot_valid
                    and init_state
                    and (local_t0 == 0)
                    and (tap < history_width)
                ):
                    hist_idx = row_idx + tap
                    from_hist = (row_idx[:, None] < (history_width - tap)) & ch_mask[
                        None, :
                    ]
                    hist = tl.load(
                        CONV_STATE
                        + safe_slot * stride_state_slot
                        + ch[None, :] * stride_state_i
                        + hist_idx[:, None] * stride_state_k,
                        mask=from_hist,
                        other=0.0,
                    ).to(tl.float32)
                    x = tl.where(from_hist, hist, x)
            wt = tl.load(
                WEIGHT + ch * stride_w_i + tap * stride_w_k, mask=ch_mask, other=0.0
            ).to(tl.float32)
            acc += x * wt[None, :]

    if APPLY_SILU:
        acc = acc / (1.0 + tl.exp(-acc))

    p_o = tl.make_block_ptr(
        base=CONV_OUT + seq_start * intermediate_size,
        shape=(seq_len, intermediate_size),
        strides=(intermediate_size, 1),
        offsets=(local_t0, ch_off),
        block_shape=(BT, BI),
        order=(1, 0),
    )
    tl.store(p_o, acc.to(CONV_OUT.dtype.element_ty), boundary_check=(0, 1))

    if UPDATE_CONV_STATE:
        if slot_valid and (tok_end == seq_end):
            state_base = (
                CONV_STATE + safe_slot * stride_state_slot + ch * stride_state_i
            )
            for j in tl.static_range(history_width):
                src_tok = seq_end - history_width + j
                if src_tok >= seq_start:
                    val = tl.load(
                        PROJ + src_tok * (2 * intermediate_size) + ch,
                        mask=ch_mask,
                        other=0.0,
                    ).to(tl.float32)
                else:
                    val = tl.zeros((BI,), dtype=tl.float32)
                    if init_state:
                        hist_j = src_tok - seq_start + history_width
                        val = tl.load(
                            state_base + hist_j * stride_state_k,
                            mask=ch_mask,
                            other=0.0,
                        ).to(tl.float32)
                tl.store(
                    state_base + j * stride_state_k,
                    val.to(CONV_STATE.dtype.element_ty),
                    mask=ch_mask,
                )


@triton.jit(do_not_specialize=["total_tokens"])
def _ascend_prefill_conv_varlen_kernel(
    PROJ,
    WEIGHT,
    BIAS,
    CONV_STATE,
    QUERY_START_LOC,
    CACHE_INDICES,
    HAS_INITIAL_STATE,
    CHUNK_SEQ_ID,
    CHUNK_START,
    CHUNK_END,
    CONV_OUT,
    total_tokens,
    intermediate_size,
    stride_w_i: tl.constexpr,
    stride_w_k: tl.constexpr,
    stride_state_slot,
    stride_state_i,
    stride_state_k,
    HAS_BIAS: tl.constexpr,
    HAS_CONV_STATE: tl.constexpr,
    HAS_CACHE_INDICES: tl.constexpr,
    HAS_INITIAL_STATE_PTR: tl.constexpr,
    INIT_ALL_TRUE: tl.constexpr,
    APPLY_SILU: tl.constexpr,
    NULL_BLOCK_ID: tl.constexpr,
    KERNEL_SIZE: tl.constexpr,
    BT: tl.constexpr,
    BI: tl.constexpr,
    USE_TLE_UB: tl.constexpr,
):
    """Variable-length parallel Conv1D with inline final conv_state update."""
    cid = tl.program_id(0)
    ci = tl.program_id(1)
    seq_id = tl.load(CHUNK_SEQ_ID + cid).to(tl.int32)
    if seq_id < 0:
        return

    tok_start = tl.load(CHUNK_START + cid).to(tl.int32)
    tok_end = tl.load(CHUNK_END + cid).to(tl.int32)
    seq_start = tl.load(QUERY_START_LOC + seq_id).to(tl.int32)
    seq_len = tok_end - seq_start
    local_t0 = tok_start - seq_start

    ch_off = ci * BI
    ch = ch_off + tl.arange(0, BI)
    ch_mask = ch < intermediate_size

    if HAS_BIAS:
        bias = tl.load(BIAS + ch, mask=ch_mask, other=0.0).to(tl.float32)
        acc = tl.broadcast_to(bias[None, :], (BT, BI))
    else:
        acc = tl.zeros((BT, BI), dtype=tl.float32)

    slot = seq_id
    if HAS_CACHE_INDICES:
        slot = tl.load(CACHE_INDICES + seq_id).to(tl.int32)
    slot_valid = (slot != NULL_BLOCK_ID) & (slot >= 0)
    safe_slot = tl.where(slot_valid, slot, 0)

    init_state = INIT_ALL_TRUE
    if HAS_INITIAL_STATE_PTR:
        init_state = tl.load(HAS_INITIAL_STATE + seq_id).to(tl.int1)

    history_width: tl.constexpr = KERNEL_SIZE - 1
    row_idx = tl.arange(0, BT)
    seq_proj = PROJ + seq_start * (2 * intermediate_size)
    if USE_TLE_UB and local_t0 >= history_width:
        valid_t = tok_end - tok_start
        x_ub = _tle_lang.dsa.alloc(
            [BT + 4, BI],
            dtype=PROJ.dtype.element_ty,
            mem_addr_space=_tle_lang.dsa.ascend.UB,
        )
        _tle_lang.dsa.copy(
            seq_proj
            + (local_t0 - 3 + tl.arange(0, BT + 4)[:, None]) * (2 * intermediate_size)
            + ch[None, :],
            x_ub,
            [valid_t + 3, BI],
        )
        for tap in tl.static_range(KERNEL_SIZE):
            xt = _tle_lang.dsa.to_tensor(
                _tle_lang.dsa.subview(x_ub, [tap, 0], [BT, BI], [1, 1]),
                writable=False,
            ).to(tl.float32)
            wt = tl.load(
                WEIGHT + ch * stride_w_i + tap * stride_w_k, mask=ch_mask, other=0.0
            ).to(tl.float32)
            acc += xt * wt[None, :]
    else:
        for tap in tl.static_range(KERNEL_SIZE):
            off_t = local_t0 - (history_width - tap)
            p_x = tl.make_block_ptr(
                base=seq_proj,
                shape=(seq_len, intermediate_size),
                strides=(2 * intermediate_size, 1),
                offsets=(off_t, ch_off),
                block_shape=(BT, BI),
                order=(1, 0),
            )
            x = tl.load(p_x, boundary_check=(0, 1), padding_option="zero").to(
                tl.float32
            )
            if HAS_CONV_STATE:
                if (
                    slot_valid
                    and init_state
                    and (local_t0 == 0)
                    and (tap < history_width)
                ):
                    hist_idx = row_idx + tap
                    from_hist = (row_idx[:, None] < (history_width - tap)) & ch_mask[
                        None, :
                    ]
                    hist = tl.load(
                        CONV_STATE
                        + safe_slot * stride_state_slot
                        + ch[None, :] * stride_state_i
                        + hist_idx[:, None] * stride_state_k,
                        mask=from_hist,
                        other=0.0,
                    ).to(tl.float32)
                    x = tl.where(from_hist, hist, x)
            wt = tl.load(
                WEIGHT + ch * stride_w_i + tap * stride_w_k, mask=ch_mask, other=0.0
            ).to(tl.float32)
            acc += x * wt[None, :]

    if APPLY_SILU:
        acc = acc / (1.0 + tl.exp(-acc))

    p_o = tl.make_block_ptr(
        base=CONV_OUT + seq_start * intermediate_size,
        shape=(seq_len, intermediate_size),
        strides=(intermediate_size, 1),
        offsets=(local_t0, ch_off),
        block_shape=(BT, BI),
        order=(1, 0),
    )
    tl.store(p_o, acc.to(CONV_OUT.dtype.element_ty), boundary_check=(0, 1))


@triton.jit(do_not_specialize=["total_tokens"])
def _ascend_conv1d_state_update_kernel(
    PROJ,
    CONV_STATE,
    QUERY_START_LOC,
    CACHE_INDICES,
    HAS_INITIAL_STATE,
    total_tokens,
    intermediate_size,
    stride_state_slot,
    stride_state_i,
    stride_state_k,
    HAS_QUERY_START_LOC: tl.constexpr,
    HAS_CACHE_INDICES: tl.constexpr,
    HAS_INITIAL_STATE_PTR: tl.constexpr,
    INIT_ALL_TRUE: tl.constexpr,
    NULL_BLOCK_ID: tl.constexpr,
    KERNEL_SIZE: tl.constexpr,
    BLOCK_I: tl.constexpr,
):
    """Update Conv cache with the last K-1 input samples per sequence."""
    seq_id = tl.program_id(0)
    channel = tl.program_id(1) * BLOCK_I + tl.arange(0, BLOCK_I)
    channel_mask = channel < intermediate_size

    if HAS_QUERY_START_LOC:
        seq_start = tl.load(QUERY_START_LOC + seq_id).to(tl.int32)
        seq_end = tl.load(QUERY_START_LOC + seq_id + 1).to(tl.int32)
    else:
        seq_start = 0
        seq_end = total_tokens

    slot = seq_id
    if HAS_CACHE_INDICES:
        slot = tl.load(CACHE_INDICES + seq_id).to(tl.int32)
    slot_valid = (slot != NULL_BLOCK_ID) & (slot >= 0)

    init_state = INIT_ALL_TRUE
    if HAS_INITIAL_STATE_PTR:
        init_state = tl.load(HAS_INITIAL_STATE + seq_id).to(tl.int1)

    if slot_valid and (seq_end > seq_start):
        for j in tl.static_range(KERNEL_SIZE - 1):
            source_token = seq_end - (KERNEL_SIZE - 1) + j
            if source_token >= seq_start:
                value = tl.load(
                    PROJ + source_token * (2 * intermediate_size) + channel,
                    mask=channel_mask,
                    other=0.0,
                ).to(tl.float32)
            else:
                value = tl.full((BLOCK_I,), 0.0, dtype=tl.float32)
                if init_state:
                    history_idx = source_token - seq_start + KERNEL_SIZE - 1
                    value = tl.load(
                        CONV_STATE
                        + slot * stride_state_slot
                        + channel * stride_state_i
                        + history_idx * stride_state_k,
                        mask=channel_mask,
                        other=0.0,
                    ).to(tl.float32)
            tl.store(
                CONV_STATE
                + slot * stride_state_slot
                + channel * stride_state_i
                + j * stride_state_k,
                value.to(CONV_STATE.dtype.element_ty),
                mask=channel_mask,
            )


# ---------------------------------------------------------------------------
# Fused 3-way RMSNorm
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["eps"])
def _ascend_rms_norm_3way_kernel(
    X,
    DT_W,
    B_W,
    C_W,
    stride_row,
    stride_col,
    eps,
    w_dt,
    w_bc,
    off_b,
    off_c,
    HAS_DT_W: tl.constexpr,
    HAS_B_W: tl.constexpr,
    HAS_C_W: tl.constexpr,
    BLOCK_DT: tl.constexpr,
    BLOCK_BC: tl.constexpr,
):
    """Fused in-place RMSNorm for dt, B, and C segments in one launch."""
    row = tl.program_id(0)
    row_base = X + row * stride_row

    col_dt = tl.arange(0, BLOCK_DT)
    mask_dt = col_dt < w_dt
    ptr_dt = row_base + col_dt * stride_col
    x_dt = tl.load(ptr_dt, mask=mask_dt, other=0.0).to(tl.float32)
    rrms_dt = tl.rsqrt(tl.sum(x_dt * x_dt, axis=0) / w_dt + eps)
    if HAS_DT_W:
        g_dt = tl.load(DT_W + col_dt, mask=mask_dt, other=1.0).to(tl.float32)
        x_dt = x_dt * rrms_dt * g_dt
    else:
        x_dt = x_dt * rrms_dt
    tl.store(ptr_dt, x_dt.to(X.dtype.element_ty), mask=mask_dt)

    col_bc = tl.arange(0, BLOCK_BC)
    mask_bc = col_bc < w_bc

    ptr_b = row_base + (off_b + col_bc) * stride_col
    x_b = tl.load(ptr_b, mask=mask_bc, other=0.0).to(tl.float32)
    rrms_b = tl.rsqrt(tl.sum(x_b * x_b, axis=0) / w_bc + eps)
    if HAS_B_W:
        g_b = tl.load(B_W + col_bc, mask=mask_bc, other=1.0).to(tl.float32)
        x_b = x_b * rrms_b * g_b
    else:
        x_b = x_b * rrms_b
    tl.store(ptr_b, x_b.to(X.dtype.element_ty), mask=mask_bc)

    ptr_c = row_base + (off_c + col_bc) * stride_col
    x_c = tl.load(ptr_c, mask=mask_bc, other=0.0).to(tl.float32)
    rrms_c = tl.rsqrt(tl.sum(x_c * x_c, axis=0) / w_bc + eps)
    if HAS_C_W:
        g_c = tl.load(C_W + col_bc, mask=mask_bc, other=1.0).to(tl.float32)
        x_c = x_c * rrms_c * g_c
    else:
        x_c = x_c * rrms_c
    tl.store(ptr_c, x_c.to(X.dtype.element_ty), mask=mask_bc)


# ---------------------------------------------------------------------------
# Selective Scan kernels (fused-dt decode, short prefill, 3-pass parallel)
# ---------------------------------------------------------------------------


@triton.jit
def _ascend_decode_scan_fused_dt_kernel(
    PROJ,
    CONV_OUT,
    SSM_PARAMS,
    DT_W,
    DT_BIAS,
    A,
    D,
    SSM_STATE,
    CACHE_INDICES,
    HAS_INITIAL_STATE,
    SCAN_OUT,
    intermediate_size,
    time_step_rank: tl.constexpr,
    params_width: tl.constexpr,
    stride_a_i,
    stride_a_s: tl.constexpr,
    stride_dtw_i: tl.constexpr,
    stride_state_slot,
    stride_state_i,
    stride_state_s: tl.constexpr,
    HAS_DT_BIAS: tl.constexpr,
    HAS_SSM_STATE: tl.constexpr,
    HAS_CACHE_INDICES: tl.constexpr,
    HAS_INITIAL_STATE_PTR: tl.constexpr,
    INIT_ALL_TRUE: tl.constexpr,
    NULL_BLOCK_ID: tl.constexpr,
    STATE_SIZE: tl.constexpr,
    BI: tl.constexpr,
    BR: tl.constexpr,
    BS: tl.constexpr,
):
    """Decode selective scan with fused dt_proj and contiguous SSM state I/O."""
    seq_id = tl.program_id(0)
    ci = tl.program_id(1)
    ch_off = ci * BI
    ch = ch_off + tl.arange(0, BI)
    ri = tl.arange(0, BR)
    si = tl.arange(0, BS)
    ch_mask = ch < intermediate_size
    r_mask = ri < time_step_rank
    s_mask = si < STATE_SIZE

    slot = seq_id
    if HAS_CACHE_INDICES:
        slot = tl.load(CACHE_INDICES + seq_id).to(tl.int32)
    slot_valid = (slot != NULL_BLOCK_ID) & (slot >= 0)
    safe_slot = tl.where(slot_valid, slot, 0)

    init_state = INIT_ALL_TRUE
    if HAS_INITIAL_STATE_PTR:
        init_state = tl.load(HAS_INITIAL_STATE + seq_id).to(tl.int1)

    state = tl.zeros((BS, BI), dtype=tl.float32)
    if HAS_SSM_STATE:
        if slot_valid and init_state:
            if stride_state_s == 1 and BS >= 8:
                st_raw = tl.load(
                    tl.make_block_ptr(
                        SSM_STATE + safe_slot * stride_state_slot,
                        (intermediate_size, STATE_SIZE),
                        (stride_state_i, 1),
                        (ch_off, 0),
                        (BI, BS),
                        (1, 0),
                    ),
                    boundary_check=(0, 1),
                    padding_option="zero",
                ).to(tl.float32)
            else:
                st_raw = tl.load(
                    SSM_STATE
                    + safe_slot * stride_state_slot
                    + ch[:, None] * stride_state_i
                    + si[None, :] * stride_state_s,
                    mask=ch_mask[:, None] & s_mask[None, :],
                    other=0.0,
                ).to(tl.float32)
            state = tl.trans(st_raw) if BS > 1 else tl.reshape(st_raw, (1, BI))

    if stride_a_s == 1 and BS >= 8:
        a_raw = tl.load(
            tl.make_block_ptr(
                A,
                (intermediate_size, STATE_SIZE),
                (stride_a_i, 1),
                (ch_off, 0),
                (BI, BS),
                (1, 0),
            ),
            boundary_check=(0, 1),
            padding_option="zero",
        ).to(tl.float32)
    else:
        a_raw = tl.load(
            A + ch[:, None] * stride_a_i + si[None, :] * stride_a_s,
            mask=ch_mask[:, None] & s_mask[None, :],
            other=0.0,
        ).to(tl.float32)
    a = tl.trans(a_raw) if BS > 1 else tl.reshape(a_raw, (1, BI))
    d = tl.load(D + ch, mask=ch_mask, other=0.0).to(tl.float32)
    u = tl.load(CONV_OUT + seq_id * intermediate_size + ch, mask=ch_mask, other=0.0).to(
        tl.float32
    )

    dt_lr = tl.load(SSM_PARAMS + seq_id * params_width + ri, mask=r_mask, other=0.0).to(
        tl.float32
    )
    if BR >= 16:
        dt_w_raw = tl.load(
            tl.make_block_ptr(
                DT_W,
                (intermediate_size, time_step_rank),
                (stride_dtw_i, 1),
                (ch_off, 0),
                (BI, BR),
                (1, 0),
            ),
            boundary_check=(0, 1),
            padding_option="zero",
        ).to(tl.float32)
    else:
        dt_w_raw = tl.load(
            DT_W + ch[:, None] * stride_dtw_i + ri[None, :],
            mask=ch_mask[:, None] & r_mask[None, :],
            other=0.0,
        ).to(tl.float32)
    dt_w = tl.trans(dt_w_raw) if BR > 1 else tl.reshape(dt_w_raw, (1, BI))
    dt_v = tl.sum(dt_w * dt_lr[:, None], axis=0)
    if HAS_DT_BIAS:
        dt_v += tl.load(DT_BIAS + ch, mask=ch_mask, other=0.0).to(tl.float32)
    dt_v = tl.where(dt_v <= 20.0, tl.log(1.0 + tl.exp(dt_v)), dt_v)

    b = tl.load(
        SSM_PARAMS + seq_id * params_width + time_step_rank + si,
        mask=s_mask,
        other=0.0,
    ).to(tl.float32)
    c = tl.load(
        SSM_PARAMS + seq_id * params_width + time_step_rank + STATE_SIZE + si,
        mask=s_mask,
        other=0.0,
    ).to(tl.float32)
    gate = tl.load(
        PROJ + seq_id * (2 * intermediate_size) + intermediate_size + ch,
        mask=ch_mask,
        other=0.0,
    ).to(tl.float32)

    da = tl.exp(dt_v[None, :] * a)
    db = b[:, None] * (dt_v * u)[None, :]
    state = state * da + db
    y = (tl.sum(state * c[:, None], axis=0) + d * u) * (gate / (1.0 + tl.exp(-gate)))
    tl.store(
        SCAN_OUT + seq_id * intermediate_size + ch,
        y.to(SCAN_OUT.dtype.element_ty),
        mask=ch_mask,
    )

    if HAS_SSM_STATE:
        if slot_valid:
            state_out = tl.trans(state) if BS > 1 else tl.reshape(state, (BI, 1))
            if stride_state_s == 1 and BS >= 8:
                tl.store(
                    tl.make_block_ptr(
                        SSM_STATE + safe_slot * stride_state_slot,
                        (intermediate_size, STATE_SIZE),
                        (stride_state_i, 1),
                        (ch_off, 0),
                        (BI, BS),
                        (1, 0),
                    ),
                    state_out.to(SSM_STATE.dtype.element_ty),
                    boundary_check=(0, 1),
                )
            else:
                tl.store(
                    SSM_STATE
                    + safe_slot * stride_state_slot
                    + ch[:, None] * stride_state_i
                    + si[None, :] * stride_state_s,
                    state_out.to(SSM_STATE.dtype.element_ty),
                    mask=ch_mask[:, None] & s_mask[None, :],
                )


@triton.jit(do_not_specialize=["total_tokens"])
def _ascend_scan_short_prefill_kernel(
    PROJ,
    CONV_OUT,
    SSM_PARAMS,
    DT,
    DT_W,
    A,
    D,
    DT_BIAS,
    SSM_STATE,
    QUERY_START_LOC,
    CACHE_INDICES,
    HAS_INITIAL_STATE,
    SCAN_OUT,
    total_tokens,
    intermediate_size,
    time_step_rank: tl.constexpr,
    params_width: tl.constexpr,
    stride_a_i,
    stride_a_s: tl.constexpr,
    stride_dtw_i: tl.constexpr,
    stride_state_slot,
    stride_state_i,
    stride_state_s: tl.constexpr,
    FUSE_DT: tl.constexpr,
    HAS_DT_BIAS: tl.constexpr,
    HAS_SSM_STATE: tl.constexpr,
    HAS_QUERY_START_LOC: tl.constexpr,
    HAS_CACHE_INDICES: tl.constexpr,
    HAS_INITIAL_STATE_PTR: tl.constexpr,
    INIT_ALL_TRUE: tl.constexpr,
    NULL_BLOCK_ID: tl.constexpr,
    STATE_SIZE: tl.constexpr,
    BI: tl.constexpr,
    BR: tl.constexpr,
    BS: tl.constexpr,
):
    """Single-pass SIMD axis=0 scan (with optional fused dt_proj) for short prefill."""
    seq_id = tl.program_id(0)
    ci = tl.program_id(1)
    ch_off = ci * BI
    ch = ch_off + tl.arange(0, BI)
    si = tl.arange(0, BS)
    ch_mask = ch < intermediate_size
    s_mask = si < STATE_SIZE

    if HAS_QUERY_START_LOC:
        seq_start = tl.load(QUERY_START_LOC + seq_id).to(tl.int32)
        seq_end = tl.load(QUERY_START_LOC + seq_id + 1).to(tl.int32)
    else:
        seq_start = 0
        seq_end = total_tokens

    slot = seq_id
    if HAS_CACHE_INDICES:
        slot = tl.load(CACHE_INDICES + seq_id).to(tl.int32)
    slot_valid = (slot != NULL_BLOCK_ID) & (slot >= 0)
    safe_slot = tl.where(slot_valid, slot, 0)

    init_state = INIT_ALL_TRUE
    if HAS_INITIAL_STATE_PTR:
        init_state = tl.load(HAS_INITIAL_STATE + seq_id).to(tl.int1)

    state = tl.zeros((BS, BI), dtype=tl.float32)
    if HAS_SSM_STATE:
        if slot_valid and init_state:
            st_raw = tl.load(
                SSM_STATE
                + safe_slot * stride_state_slot
                + ch[:, None] * stride_state_i
                + si[None, :] * stride_state_s,
                mask=ch_mask[:, None] & s_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            state = tl.trans(st_raw) if BS > 1 else tl.reshape(st_raw, (1, BI))

    a_raw = tl.load(
        A + ch[:, None] * stride_a_i + si[None, :] * stride_a_s,
        mask=ch_mask[:, None] & s_mask[None, :],
        other=0.0,
    ).to(tl.float32)
    a = tl.trans(a_raw) if BS > 1 else tl.reshape(a_raw, (1, BI))
    d = tl.load(D + ch, mask=ch_mask, other=0.0).to(tl.float32)
    dt_bias = tl.zeros((BI,), dtype=tl.float32)
    if HAS_DT_BIAS:
        dt_bias = tl.load(DT_BIAS + ch, mask=ch_mask, other=0.0).to(tl.float32)

    if FUSE_DT:
        ri = tl.arange(0, BR)
        r_mask = ri < time_step_rank
        dt_w_raw = tl.load(
            DT_W + ch[:, None] * stride_dtw_i + ri[None, :],
            mask=ch_mask[:, None] & r_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        dt_w = tl.trans(dt_w_raw) if BR > 1 else tl.reshape(dt_w_raw, (1, BI))

    for token in range(seq_start, seq_end):
        u = tl.load(
            CONV_OUT + token * intermediate_size + ch, mask=ch_mask, other=0.0
        ).to(tl.float32)
        if FUSE_DT:
            ri = tl.arange(0, BR)
            r_mask = ri < time_step_rank
            dt_lr = tl.load(
                SSM_PARAMS + token * params_width + ri, mask=r_mask, other=0.0
            ).to(tl.float32)
            dt_v = tl.sum(dt_w * dt_lr[:, None], axis=0) + dt_bias
        else:
            dt_v = (
                tl.load(
                    DT + token * intermediate_size + ch, mask=ch_mask, other=0.0
                ).to(tl.float32)
                + dt_bias
            )
        dt_v = tl.where(dt_v <= 20.0, tl.log(1.0 + tl.exp(dt_v)), dt_v)
        b = tl.load(
            SSM_PARAMS + token * params_width + time_step_rank + si,
            mask=s_mask,
            other=0.0,
        ).to(tl.float32)
        c = tl.load(
            SSM_PARAMS + token * params_width + time_step_rank + STATE_SIZE + si,
            mask=s_mask,
            other=0.0,
        ).to(tl.float32)
        gate = tl.load(
            PROJ + token * (2 * intermediate_size) + intermediate_size + ch,
            mask=ch_mask,
            other=0.0,
        ).to(tl.float32)
        da = tl.exp(dt_v[None, :] * a)
        db = b[:, None] * (dt_v * u)[None, :]
        state = state * da + db
        y = (tl.sum(state * c[:, None], axis=0) + d * u) * (
            gate / (1.0 + tl.exp(-gate))
        )
        tl.store(
            SCAN_OUT + token * intermediate_size + ch,
            y.to(SCAN_OUT.dtype.element_ty),
            mask=ch_mask,
        )

    if HAS_SSM_STATE:
        if slot_valid and (seq_end > seq_start):
            state_out = tl.trans(state) if BS > 1 else tl.reshape(state, (BI, 1))
            tl.store(
                SSM_STATE
                + safe_slot * stride_state_slot
                + ch[:, None] * stride_state_i
                + si[None, :] * stride_state_s,
                state_out.to(SSM_STATE.dtype.element_ty),
                mask=ch_mask[:, None] & s_mask[None, :],
            )


@triton.jit(do_not_specialize=["total_tokens"])
def _ascend_scan_pass1_kernel(
    CONV_OUT,
    SSM_PARAMS,
    DT,
    A,
    DT_BIAS,
    CHUNK_SEQ_ID,
    CHUNK_START,
    CHUNK_END,
    CHUNK_A,
    CHUNK_H,
    total_tokens,
    intermediate_size,
    time_step_rank: tl.constexpr,
    params_width: tl.constexpr,
    stride_a_i,
    stride_a_s: tl.constexpr,
    HAS_DT_BIAS: tl.constexpr,
    HAS_CHUNK_META: tl.constexpr,
    STATE_SIZE: tl.constexpr,
    CHUNK: tl.constexpr,
    BI: tl.constexpr,
    BS: tl.constexpr,
):
    """Pass 1: compute per-chunk summary (cum_a, end_state) in parallel."""
    cid = tl.program_id(0)
    ci = tl.program_id(1)
    if HAS_CHUNK_META:
        seq_id = tl.load(CHUNK_SEQ_ID + cid).to(tl.int32)
        if seq_id < 0:
            return
        tok_start = tl.load(CHUNK_START + cid).to(tl.int32)
        tok_end = tl.load(CHUNK_END + cid).to(tl.int32)
    else:
        tok_start = cid * CHUNK
        tok_end = tl.minimum(tok_start + CHUNK, total_tokens)
        if tok_start >= tok_end:
            return

    ch_off = ci * BI
    ch = ch_off + tl.arange(0, BI)
    si = tl.arange(0, BS)
    ch_mask = ch < intermediate_size
    s_mask = si < STATE_SIZE

    a_raw = tl.load(
        A + ch[:, None] * stride_a_i + si[None, :] * stride_a_s,
        mask=ch_mask[:, None] & s_mask[None, :],
        other=0.0,
    ).to(tl.float32)
    a = tl.trans(a_raw) if BS > 1 else tl.reshape(a_raw, (1, BI))

    u_blk = tl.load(
        tl.make_block_ptr(
            CONV_OUT,
            (tok_end, intermediate_size),
            (intermediate_size, 1),
            (tok_start, ch_off),
            (CHUNK, BI),
            (1, 0),
        ),
        boundary_check=(0, 1),
        padding_option="zero",
    ).to(tl.float32)
    dt_blk = tl.load(
        tl.make_block_ptr(
            DT,
            (tok_end, intermediate_size),
            (intermediate_size, 1),
            (tok_start, ch_off),
            (CHUNK, BI),
            (1, 0),
        ),
        boundary_check=(0, 1),
        padding_option="zero",
    ).to(tl.float32)
    if HAS_DT_BIAS:
        dt_blk += tl.load(DT_BIAS + ch, mask=ch_mask, other=0.0).to(tl.float32)[None, :]
    dt_blk = tl.where(dt_blk <= 20.0, tl.log(1.0 + tl.exp(dt_blk)), dt_blk)
    if BS >= 16:
        b_blk = tl.load(
            tl.make_block_ptr(
                SSM_PARAMS + time_step_rank,
                (tok_end, STATE_SIZE),
                (params_width, 1),
                (tok_start, 0),
                (CHUNK, BS),
                (1, 0),
            ),
            boundary_check=(0, 1),
            padding_option="zero",
        ).to(tl.float32)
    else:
        tok = tok_start + tl.arange(0, CHUNK)
        tok_mask = tok < tok_end
        b_blk = tl.load(
            SSM_PARAMS + tok[:, None] * params_width + (time_step_rank + si[None, :]),
            mask=tok_mask[:, None] & s_mask[None, :],
            other=0.0,
        ).to(tl.float32)

    cum_a = tl.full((BS, BI), 1.0, dtype=tl.float32)
    state = tl.zeros((BS, BI), dtype=tl.float32)
    steps = tok_end - tok_start
    for k in range(steps):
        u_v = tl.reshape(
            extract_slice(u_blk, offsets=(k, 0), sizes=(1, BI), strides=(1, 1)), (BI,)
        )
        dt_v = tl.reshape(
            extract_slice(dt_blk, offsets=(k, 0), sizes=(1, BI), strides=(1, 1)), (BI,)
        )
        b_v = tl.reshape(
            extract_slice(b_blk, offsets=(k, 0), sizes=(1, BS), strides=(1, 1)), (BS,)
        )
        da = tl.exp(dt_v[None, :] * a)
        db = b_v[:, None] * (dt_v * u_v)[None, :]
        cum_a = cum_a * da
        state = state * da + db

    off = cid * (BS * intermediate_size) + si[:, None] * intermediate_size + ch[None, :]
    mask_is = s_mask[:, None] & ch_mask[None, :]
    tl.store(CHUNK_A + off, cum_a, mask=mask_is)
    tl.store(CHUNK_H + off, state, mask=mask_is)


@triton.jit(do_not_specialize=["num_chunks_total"])
def _ascend_scan_inter_chunk_kernel(
    CHUNK_A,
    CHUNK_H,
    CHUNK_INIT_H,
    SSM_STATE,
    SEQ_CHUNK_OFF,
    CACHE_INDICES,
    HAS_INITIAL_STATE,
    intermediate_size,
    num_chunks_total,
    stride_state_slot,
    stride_state_i,
    stride_state_s,
    HAS_SSM_STATE: tl.constexpr,
    HAS_CHUNK_META: tl.constexpr,
    HAS_CACHE_INDICES: tl.constexpr,
    HAS_INITIAL_STATE_PTR: tl.constexpr,
    INIT_ALL_TRUE: tl.constexpr,
    NULL_BLOCK_ID: tl.constexpr,
    STATE_SIZE: tl.constexpr,
    BS: tl.constexpr,
    BI: tl.constexpr,
):
    """Pass 2: propagate chunk-boundary states across (NC, BS, I) chunks."""
    seq_id = tl.program_id(0)
    ch_off = tl.program_id(1) * BI
    ch = ch_off + tl.arange(0, BI)
    si = tl.arange(0, BS)
    ch_mask = ch < intermediate_size
    s_mask = si < STATE_SIZE
    mask = s_mask[:, None] & ch_mask[None, :]
    cs_stride = BS * intermediate_size

    if HAS_CHUNK_META:
        c_start = tl.load(SEQ_CHUNK_OFF + seq_id).to(tl.int32)
        c_end = tl.load(SEQ_CHUNK_OFF + seq_id + 1).to(tl.int32)
    else:
        c_start = 0
        c_end = num_chunks_total

    slot = seq_id
    if HAS_CACHE_INDICES:
        slot = tl.load(CACHE_INDICES + seq_id).to(tl.int32)
    slot_valid = (slot != NULL_BLOCK_ID) & (slot >= 0)
    safe_slot = tl.where(slot_valid, slot, 0)

    init_state = INIT_ALL_TRUE
    if HAS_INITIAL_STATE_PTR:
        init_state = tl.load(HAS_INITIAL_STATE + seq_id).to(tl.int1)

    state = tl.zeros((BS, BI), dtype=tl.float32)
    if HAS_SSM_STATE:
        if slot_valid and init_state:
            if stride_state_s == 1 and BS >= 8:
                st_raw = tl.load(
                    tl.make_block_ptr(
                        SSM_STATE + safe_slot * stride_state_slot,
                        (intermediate_size, STATE_SIZE),
                        (stride_state_i, 1),
                        (ch_off, 0),
                        (BI, BS),
                        (1, 0),
                    ),
                    boundary_check=(0, 1),
                    padding_option="zero",
                ).to(tl.float32)
            else:
                st_raw = tl.load(
                    SSM_STATE
                    + safe_slot * stride_state_slot
                    + ch[:, None] * stride_state_i
                    + si[None, :] * stride_state_s,
                    mask=ch_mask[:, None] & s_mask[None, :],
                    other=0.0,
                ).to(tl.float32)
            state = tl.trans(st_raw) if BS > 1 else tl.reshape(st_raw, (1, BI))

    base_off = si[:, None] * intermediate_size + ch[None, :]
    for cid in range(c_start, c_end):
        offs = cid * cs_stride + base_off
        tl.store(CHUNK_INIT_H + offs, state, mask=mask)
        ca = tl.load(CHUNK_A + offs, mask=mask, other=1.0)
        # Consume `state * ca` before loading `ch_val` so CANN 9.0.0 BiShengHIR
        # (with multibuffer=False) reuses `ca`'s UB buffer instead of aliasing `state`.
        state = state * ca
        ch_val = tl.load(CHUNK_H + offs, mask=mask, other=0.0)
        state = state + ch_val

    if HAS_SSM_STATE:
        if slot_valid and (c_end > c_start):
            state_out = tl.trans(state) if BS > 1 else tl.reshape(state, (BI, 1))
            if stride_state_s == 1 and BS >= 8:
                tl.store(
                    tl.make_block_ptr(
                        SSM_STATE + safe_slot * stride_state_slot,
                        (intermediate_size, STATE_SIZE),
                        (stride_state_i, 1),
                        (ch_off, 0),
                        (BI, BS),
                        (1, 0),
                    ),
                    state_out.to(SSM_STATE.dtype.element_ty),
                    boundary_check=(0, 1),
                )
            else:
                tl.store(
                    SSM_STATE
                    + safe_slot * stride_state_slot
                    + ch[:, None] * stride_state_i
                    + si[None, :] * stride_state_s,
                    state_out.to(SSM_STATE.dtype.element_ty),
                    mask=ch_mask[:, None] & s_mask[None, :],
                )


@triton.jit(do_not_specialize=["total_tokens"])
def _ascend_scan_pass3_kernel(
    PROJ,
    CONV_OUT,
    SSM_PARAMS,
    DT,
    A,
    D,
    DT_BIAS,
    CHUNK_SEQ_ID,
    CHUNK_START,
    CHUNK_END,
    CHUNK_INIT_H,
    SCAN_OUT,
    total_tokens,
    intermediate_size,
    time_step_rank: tl.constexpr,
    params_width: tl.constexpr,
    stride_a_i,
    stride_a_s: tl.constexpr,
    HAS_DT_BIAS: tl.constexpr,
    HAS_CHUNK_META: tl.constexpr,
    STATE_SIZE: tl.constexpr,
    CHUNK: tl.constexpr,
    BI: tl.constexpr,
    BS: tl.constexpr,
):
    """Pass 3: intra-chunk scan with initial state + C reduction + gate."""
    cid = tl.program_id(0)
    ci = tl.program_id(1)
    if HAS_CHUNK_META:
        seq_id = tl.load(CHUNK_SEQ_ID + cid).to(tl.int32)
        if seq_id < 0:
            return
        tok_start = tl.load(CHUNK_START + cid).to(tl.int32)
        tok_end = tl.load(CHUNK_END + cid).to(tl.int32)
    else:
        tok_start = cid * CHUNK
        tok_end = tl.minimum(tok_start + CHUNK, total_tokens)
        if tok_start >= tok_end:
            return

    ch_off = ci * BI
    ch = ch_off + tl.arange(0, BI)
    si = tl.arange(0, BS)
    ch_mask = ch < intermediate_size
    s_mask = si < STATE_SIZE

    off = cid * (BS * intermediate_size) + si[:, None] * intermediate_size + ch[None, :]
    state = tl.load(
        CHUNK_INIT_H + off, mask=s_mask[:, None] & ch_mask[None, :], other=0.0
    )
    a_raw = tl.load(
        A + ch[:, None] * stride_a_i + si[None, :] * stride_a_s,
        mask=ch_mask[:, None] & s_mask[None, :],
        other=0.0,
    ).to(tl.float32)
    a = tl.trans(a_raw) if BS > 1 else tl.reshape(a_raw, (1, BI))
    d = tl.load(D + ch, mask=ch_mask, other=0.0).to(tl.float32)

    u_blk = tl.load(
        tl.make_block_ptr(
            CONV_OUT,
            (tok_end, intermediate_size),
            (intermediate_size, 1),
            (tok_start, ch_off),
            (CHUNK, BI),
            (1, 0),
        ),
        boundary_check=(0, 1),
        padding_option="zero",
    ).to(tl.float32)
    dt_blk = tl.load(
        tl.make_block_ptr(
            DT,
            (tok_end, intermediate_size),
            (intermediate_size, 1),
            (tok_start, ch_off),
            (CHUNK, BI),
            (1, 0),
        ),
        boundary_check=(0, 1),
        padding_option="zero",
    ).to(tl.float32)
    if HAS_DT_BIAS:
        dt_blk += tl.load(DT_BIAS + ch, mask=ch_mask, other=0.0).to(tl.float32)[None, :]
    dt_blk = tl.where(dt_blk <= 20.0, tl.log(1.0 + tl.exp(dt_blk)), dt_blk)

    if 2 * BS >= 16:
        bc_blk = tl.load(
            tl.make_block_ptr(
                SSM_PARAMS + time_step_rank,
                (tok_end, 2 * STATE_SIZE),
                (params_width, 1),
                (tok_start, 0),
                (CHUNK, 2 * BS),
                (1, 0),
            ),
            boundary_check=(0, 1),
            padding_option="zero",
        ).to(tl.float32)
    else:
        tok = tok_start + tl.arange(0, CHUNK)
        tok_mask = tok < tok_end
        si2 = tl.arange(0, 2 * BS)
        bc_blk = tl.load(
            SSM_PARAMS + tok[:, None] * params_width + (time_step_rank + si2[None, :]),
            mask=tok_mask[:, None] & (si2[None, :] < (2 * STATE_SIZE)),
            other=0.0,
        ).to(tl.float32)
    gate_blk = tl.load(
        tl.make_block_ptr(
            PROJ + intermediate_size,
            (tok_end, intermediate_size),
            (2 * intermediate_size, 1),
            (tok_start, ch_off),
            (CHUNK, BI),
            (1, 0),
        ),
        boundary_check=(0, 1),
        padding_option="zero",
    ).to(tl.float32)
    gate_blk = gate_blk / (1.0 + tl.exp(-gate_blk))

    y_blk = tl.zeros((CHUNK, BI), dtype=SCAN_OUT.dtype.element_ty)
    steps = tok_end - tok_start
    for k in range(steps):
        u_v = tl.reshape(
            extract_slice(u_blk, offsets=(k, 0), sizes=(1, BI), strides=(1, 1)), (BI,)
        )
        dt_v = tl.reshape(
            extract_slice(dt_blk, offsets=(k, 0), sizes=(1, BI), strides=(1, 1)), (BI,)
        )
        b_v = tl.reshape(
            extract_slice(bc_blk, offsets=(k, 0), sizes=(1, BS), strides=(1, 1)), (BS,)
        )
        c_v = tl.reshape(
            extract_slice(
                bc_blk, offsets=(k, STATE_SIZE), sizes=(1, BS), strides=(1, 1)
            ),
            (BS,),
        )
        g_v = tl.reshape(
            extract_slice(gate_blk, offsets=(k, 0), sizes=(1, BI), strides=(1, 1)),
            (BI,),
        )
        da = tl.exp(dt_v[None, :] * a)
        db = b_v[:, None] * (dt_v * u_v)[None, :]
        state = state * da + db
        y = (tl.sum(state * c_v[:, None], axis=0) + d * u_v) * g_v
        y_blk = insert_slice(
            y_blk,
            y.to(SCAN_OUT.dtype.element_ty)[None, :],
            offsets=(k, 0),
            sizes=(1, BI),
            strides=(1, 1),
        )
    tl.store(
        tl.make_block_ptr(
            SCAN_OUT,
            (tok_end, intermediate_size),
            (intermediate_size, 1),
            (tok_start, ch_off),
            (CHUNK, BI),
            (1, 0),
        ),
        y_blk,
        boundary_check=(0, 1),
    )


# ---------------------------------------------------------------------------
# Host entrypoint
# ---------------------------------------------------------------------------


def mamba_mixer(
    hidden_states: torch.Tensor,
    in_proj_weight: torch.Tensor,
    conv1d_weight: torch.Tensor,
    x_proj_weight: torch.Tensor,
    dt_proj_weight: torch.Tensor,
    A: torch.Tensor,
    D: torch.Tensor,
    out_proj_weight: torch.Tensor,
    *,
    in_proj_bias: torch.Tensor | None = None,
    conv1d_bias: torch.Tensor | None = None,
    dt_proj_bias: torch.Tensor | None = None,
    out_proj_bias: torch.Tensor | None = None,
    conv_state: torch.Tensor | None = None,
    ssm_state: torch.Tensor | None = None,
    query_start_loc: torch.Tensor | None = None,
    cache_indices: torch.Tensor | None = None,
    has_initial_state: torch.Tensor | None = None,
    dt_norm_weight: torch.Tensor | None = None,
    b_norm_weight: torch.Tensor | None = None,
    c_norm_weight: torch.Tensor | None = None,
    use_rms_norm: bool = False,
    rms_norm_eps: float = 1e-5,
    activation: str | None = "silu",
    is_decode: bool = False,
    output: torch.Tensor | None = None,
    num_actual_tokens: int | None = None,
    null_block_id: int = 0,
) -> torch.Tensor:
    """Run the Mamba-1 mixer on Ascend 910B4 with optimized Triton kernels."""
    logger.debug("GEMS_ASCEND MAMBA_MIXER")
    if hidden_states.ndim != 2:
        raise ValueError("hidden_states must have shape [total_tokens, hidden_size]")
    dtype = hidden_states.dtype
    if dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise NotImplementedError(
            "mamba_mixer supports FP16, BF16 and FP32 activations only"
        )
    if activation not in (None, "silu", "swish", True):
        raise NotImplementedError(f"unsupported activation: {activation}")
    if is_decode and query_start_loc is not None:
        raise ValueError("query_start_loc must be omitted when is_decode=True")

    padded_tokens, hidden_size = hidden_states.shape
    if num_actual_tokens is None:
        total_tokens = padded_tokens
    else:
        if isinstance(num_actual_tokens, bool) or not isinstance(
            num_actual_tokens, int
        ):
            raise TypeError("num_actual_tokens must be an int or None")
        if not 0 <= num_actual_tokens <= padded_tokens:
            raise ValueError(
                f"num_actual_tokens must be in [0, {padded_tokens}], "
                f"got {num_actual_tokens}"
            )
        total_tokens = num_actual_tokens

    dev = hidden_states.device
    if output is not None:
        if output.ndim != 2 or output.shape[1] != hidden_size:
            raise ValueError(
                "output must have shape [>=num_actual_tokens, hidden_size]"
            )
        if output.shape[0] < total_tokens:
            raise ValueError("output has fewer rows than num_actual_tokens")
        if output.dtype != dtype:
            raise ValueError("output dtype must match hidden_states dtype")
        if output.device != dev:
            raise ValueError("output and hidden_states must be on the same device")

    if total_tokens == 0:
        if output is not None:
            return output
        return torch.empty((0, hidden_size), device=dev, dtype=dtype)

    if total_tokens < padded_tokens:
        hidden_states = hidden_states[:total_tokens]

    if (
        in_proj_weight.ndim != 2
        or in_proj_weight.shape[1] != hidden_size
        or in_proj_weight.shape[0] % 2
    ):
        raise ValueError(
            "in_proj_weight must have shape [2 * intermediate_size, hidden_size]"
        )
    intermediate_size = in_proj_weight.shape[0] // 2

    if conv1d_weight.ndim == 3:
        if conv1d_weight.shape[1] != 1:
            raise ValueError("3D conv1d_weight must have shape [I, 1, K]")
        kernel_size = conv1d_weight.shape[2]
        conv_w_stride_i = conv1d_weight.stride(0)
        conv_w_stride_k = conv1d_weight.stride(2)
    elif conv1d_weight.ndim == 2:
        kernel_size = conv1d_weight.shape[1]
        conv_w_stride_i = conv1d_weight.stride(0)
        conv_w_stride_k = conv1d_weight.stride(1)
    else:
        raise ValueError("conv1d_weight must be [I, K] or [I, 1, K]")
    if conv1d_weight.shape[0] != intermediate_size:
        raise ValueError("conv1d_weight dimensions do not match intermediate_size")
    if not 2 <= kernel_size <= 7:
        raise NotImplementedError(
            "vLLM-compatible causal Conv1D currently requires kernel_size in [2, 7]"
        )

    if x_proj_weight.ndim != 2 or x_proj_weight.shape[1] != intermediate_size:
        raise ValueError("x_proj_weight must have shape [R + 2*S, intermediate_size]")
    if dt_proj_weight.ndim != 2 or dt_proj_weight.shape[0] != intermediate_size:
        raise ValueError("dt_proj_weight must have shape [intermediate_size, R]")
    time_step_rank = dt_proj_weight.shape[1]
    if (x_proj_weight.shape[0] - time_step_rank) % 2:
        raise ValueError("x_proj_weight output dimension must equal R + 2*S")
    state_size = (x_proj_weight.shape[0] - time_step_rank) // 2
    if state_size < 1 or state_size > 64:
        raise NotImplementedError(
            "state_size must be in [1, 64] for this first Triton path"
        )
    if A.shape != (intermediate_size, state_size) or D.shape != (intermediate_size,):
        raise ValueError("A or D shape does not match intermediate_size/state_size")
    if out_proj_weight.shape != (hidden_size, intermediate_size):
        raise ValueError(
            "out_proj_weight must have shape [hidden_size, intermediate_size]"
        )
    optional_shapes = (
        ("in_proj_bias", in_proj_bias, (2 * intermediate_size,)),
        ("conv1d_bias", conv1d_bias, (intermediate_size,)),
        ("dt_proj_bias", dt_proj_bias, (intermediate_size,)),
        ("out_proj_bias", out_proj_bias, (hidden_size,)),
    )
    for name, tensor, expected_shape in optional_shapes:
        if tensor is not None and tensor.shape != expected_shape:
            raise ValueError(f"{name} must have shape {expected_shape}")
    if A.dtype != torch.float32 or D.dtype != torch.float32:
        raise ValueError("A and D must be FP32")
    if dt_proj_bias is not None and dt_proj_bias.dtype != torch.float32:
        raise ValueError("dt_proj_bias must be FP32, matching vLLM's scan bias path")

    if is_decode:
        num_sequences = total_tokens
    elif query_start_loc is None:
        num_sequences = 1
    else:
        if query_start_loc.ndim != 1 or query_start_loc.dtype != torch.int32:
            raise ValueError("query_start_loc must be a 1D int32 tensor")
        num_sequences = query_start_loc.shape[0] - 1
        if num_sequences < 1:
            raise ValueError("query_start_loc must contain at least two entries")

    has_cache = conv_state is not None or ssm_state is not None
    if (conv_state is None) != (ssm_state is None):
        raise ValueError(
            "conv_state and ssm_state must either both be provided or both be omitted"
        )
    if has_cache:
        if conv_state.ndim != 3 or conv_state.shape[1:] != (
            intermediate_size,
            kernel_size - 1,
        ):
            raise ValueError("conv_state must have shape [cache_slots, I, K-1]")
        if ssm_state.ndim != 3 or ssm_state.shape[1:] != (
            intermediate_size,
            state_size,
        ):
            raise ValueError("ssm_state must have shape [cache_slots, I, S]")
        if conv_state.shape[0] != ssm_state.shape[0]:
            raise ValueError(
                "conv_state and ssm_state must have the same number of cache slots"
            )
        allowed_state_dtypes = (torch.float16, torch.bfloat16, torch.float32)
        if (
            conv_state.dtype not in allowed_state_dtypes
            or ssm_state.dtype not in allowed_state_dtypes
        ):
            raise NotImplementedError(
                "conv_state and ssm_state must be FP16, BF16, or FP32"
            )
        if conv_state.dtype not in (hidden_states.dtype, torch.float32):
            raise NotImplementedError(
                "conv_state dtype must match hidden_states or be FP32"
            )
        if cache_indices is None and null_block_id == 0:
            raise ValueError(
                "cache_indices must be provided when using vLLM's NULL_BLOCK_ID=0"
            )
    elif cache_indices is not None or has_initial_state is not None:
        raise ValueError(
            "cache_indices/has_initial_state require conv_state and ssm_state"
        )

    if cache_indices is not None and cache_indices.shape != (num_sequences,):
        raise ValueError("cache_indices must have shape [num_sequences]")
    if cache_indices is not None and cache_indices.dtype != torch.int32:
        raise ValueError("cache_indices must be int32")
    if has_initial_state is not None and has_initial_state.shape != (num_sequences,):
        raise ValueError("has_initial_state must have shape [num_sequences]")
    if has_initial_state is not None and has_initial_state.dtype != torch.bool:
        raise ValueError("has_initial_state must be bool")

    for name, tensor in (
        ("hidden_states", hidden_states),
        ("in_proj_weight", in_proj_weight),
        ("conv1d_weight", conv1d_weight),
        ("x_proj_weight", x_proj_weight),
        ("dt_proj_weight", dt_proj_weight),
        ("A", A),
        ("D", D),
        ("out_proj_weight", out_proj_weight),
        ("in_proj_bias", in_proj_bias),
        ("conv1d_bias", conv1d_bias),
        ("dt_proj_bias", dt_proj_bias),
        ("out_proj_bias", out_proj_bias),
        ("query_start_loc", query_start_loc),
        ("cache_indices", cache_indices),
        ("has_initial_state", has_initial_state),
        ("dt_norm_weight", dt_norm_weight),
        ("b_norm_weight", b_norm_weight),
        ("c_norm_weight", c_norm_weight),
    ):
        _check_contiguous(name, tensor)

    for name, tensor in (
        ("in_proj_weight", in_proj_weight),
        ("conv1d_weight", conv1d_weight),
        ("x_proj_weight", x_proj_weight),
        ("dt_proj_weight", dt_proj_weight),
        ("A", A),
        ("D", D),
        ("out_proj_weight", out_proj_weight),
        ("in_proj_bias", in_proj_bias),
        ("conv1d_bias", conv1d_bias),
        ("dt_proj_bias", dt_proj_bias),
        ("out_proj_bias", out_proj_bias),
        ("conv_state", conv_state),
        ("ssm_state", ssm_state),
        ("query_start_loc", query_start_loc),
        ("cache_indices", cache_indices),
        ("has_initial_state", has_initial_state),
        ("dt_norm_weight", dt_norm_weight),
        ("b_norm_weight", b_norm_weight),
        ("c_norm_weight", c_norm_weight),
    ):
        if tensor is not None and tensor.device != dev:
            raise ValueError(f"{name} and hidden_states must be on the same device")

    if (
        in_proj_weight.dtype != dtype
        or conv1d_weight.dtype != dtype
        or x_proj_weight.dtype != dtype
        or dt_proj_weight.dtype != dtype
        or out_proj_weight.dtype != dtype
    ):
        raise ValueError("projection and conv1d weights must match hidden_states dtype")
    if use_rms_norm and any(
        w is not None and w.numel() != width
        for w, width in (
            (dt_norm_weight, time_step_rank),
            (b_norm_weight, state_size),
            (c_norm_weight, state_size),
        )
    ):
        raise ValueError("RMSNorm weight has an incorrect width")
    if not use_rms_norm and any(
        w is not None for w in (dt_norm_weight, b_norm_weight, c_norm_weight)
    ):
        raise ValueError("norm weights were supplied but use_rms_norm=False")

    has_qsl = query_start_loc is not None
    has_cache_indices = cache_indices is not None
    has_init_ptr = has_initial_state is not None
    init_all_true = has_cache and is_decode and has_initial_state is None
    apply_silu = activation in ("silu", "swish", True)
    block_s = triton.next_power_of_2(state_size)
    params_width = time_step_rank + 2 * state_size

    need_dt = (
        is_decode
        and time_step_rank > 128
        or (
            not is_decode
            and (total_tokens >= _SHORT_PREFILL_MAX_TOKENS or time_step_rank > 128)
        )
    )
    need_3pass = not is_decode and total_tokens >= _SHORT_PREFILL_MAX_TOKENS
    if need_3pass:
        if block_s <= 16:
            chunk_scan, bi_scan = 16, 256
        elif block_s <= 32:
            chunk_scan, bi_scan = 16, 128
        else:
            chunk_scan, bi_scan = 8, 32
        p2_bi = 64 if block_s <= 32 else 16
        num_chunks = triton.cdiv(total_tokens, chunk_scan) + (
            0 if num_sequences == 1 else num_sequences
        )
    else:
        chunk_scan = bi_scan = p2_bi = num_chunks = 0

    with torch_device_fn.device(dev):
        dev_idx = (
            dev.index if dev.index is not None else torch_device_fn.current_device()
        )
        stream = torch_device_fn.current_stream(dev_idx).npu_stream

        esize = hidden_states.element_size()
        n_proj = total_tokens * 2 * intermediate_size
        n_conv = total_tokens * intermediate_size
        n_ssm = total_tokens * params_width
        b_proj = ((n_proj * esize) + 511) & ~511
        b_conv = ((n_conv * esize) + 511) & ~511
        b_ssm = ((n_ssm * esize) + 511) & ~511
        b_dt = b_conv if need_dt else 0
        n_chunk = num_chunks * block_s * intermediate_size
        b_chunk = ((n_chunk * 4) + 511) & ~511 if need_3pass else 0
        ws = _get_scratch(
            dev, dev_idx, stream, b_proj + b_conv + b_ssm + b_conv + b_dt + 3 * b_chunk
        )

        off = 0
        projected = (
            ws[off : off + n_proj * esize]
            .view(dtype)
            .view(total_tokens, 2 * intermediate_size)
        )
        off += b_proj
        conv_out = (
            ws[off : off + n_conv * esize]
            .view(dtype)
            .view(total_tokens, intermediate_size)
        )
        off += b_conv
        ssm_params = (
            ws[off : off + n_ssm * esize].view(dtype).view(total_tokens, params_width)
        )
        off += b_ssm
        scan_out = (
            ws[off : off + n_conv * esize]
            .view(dtype)
            .view(total_tokens, intermediate_size)
        )
        off += b_conv
        if need_dt:
            dt = (
                ws[off : off + n_conv * esize]
                .view(dtype)
                .view(total_tokens, intermediate_size)
            )
            off += b_dt
        else:
            dt = None
        if need_3pass:
            chunk_a = (
                ws[off : off + n_chunk * 4]
                .view(torch.float32)
                .view(num_chunks, block_s, intermediate_size)
            )
            off += b_chunk
            chunk_h = (
                ws[off : off + n_chunk * 4]
                .view(torch.float32)
                .view(num_chunks, block_s, intermediate_size)
            )
            off += b_chunk
            chunk_init_h = (
                ws[off : off + n_chunk * 4]
                .view(torch.float32)
                .view(num_chunks, block_s, intermediate_size)
            )
        else:
            chunk_a = chunk_h = chunk_init_h = None

        if output is None:
            output = torch.empty((total_tokens, hidden_size), device=dev, dtype=dtype)

        conv_s_slot = conv_state.stride(0) if has_cache else 0
        conv_s_i = conv_state.stride(1) if has_cache else 0
        conv_s_k = conv_state.stride(2) if has_cache else 0
        ssm_s_slot = ssm_state.stride(0) if has_cache else 0
        ssm_s_i = ssm_state.stride(1) if has_cache else 0
        ssm_s_s = ssm_state.stride(2) if has_cache else 0

        _linear(
            hidden_states,
            in_proj_weight,
            in_proj_bias,
            projected,
            dev_idx=dev_idx,
            stream=stream,
        )

        # ---- Conv1D ----
        if is_decode:
            if conv_w_stride_k == 1 and (not has_cache or conv_s_i == 1):
                bt_seq = (
                    16
                    if (num_sequences >= 32 and kernel_size <= 4)
                    else (8 if (num_sequences >= 16 and kernel_size <= 4) else 1)
                )
                _launch(
                    _ascend_decode_conv_sd_kernel,
                    (
                        triton.cdiv(num_sequences, bt_seq),
                        triton.cdiv(intermediate_size, _DECODE_CONV_BLOCK_I),
                    ),
                    (
                        projected,
                        conv1d_weight,
                        conv1d_bias,
                        conv_state,
                        cache_indices,
                        has_initial_state,
                        conv_out,
                        num_sequences,
                        intermediate_size,
                        conv_w_stride_i,
                        conv_s_slot,
                        conv_s_k,
                        conv1d_bias is not None,
                        has_cache,
                        has_cache_indices,
                        has_init_ptr,
                        init_all_true,
                        apply_silu,
                        null_block_id,
                        kernel_size,
                        bt_seq,
                        _DECODE_CONV_BLOCK_I,
                    ),
                    dev_idx=dev_idx,
                    stream=stream,
                )
            elif (
                has_cache
                and conv_w_stride_k == 1
                and conv_s_k == 1
                and kernel_size <= 4
            ):
                _launch(
                    _ascend_decode_conv_kernel,
                    (
                        num_sequences,
                        triton.cdiv(intermediate_size, _DECODE_CONV_BLOCK_I),
                    ),
                    (
                        projected,
                        conv1d_weight,
                        conv1d_bias,
                        conv_state,
                        cache_indices,
                        has_initial_state,
                        conv_out,
                        intermediate_size,
                        conv_w_stride_i,
                        conv_s_slot,
                        conv_s_i,
                        conv1d_bias is not None,
                        has_cache_indices,
                        has_init_ptr,
                        init_all_true,
                        apply_silu,
                        null_block_id,
                        kernel_size,
                        _DECODE_CONV_BLOCK_I,
                    ),
                    dev_idx=dev_idx,
                    stream=stream,
                )
            else:
                with _all_blocks_parallel(False):
                    _mamba_conv1d_varlen_kernel[
                        (num_sequences, triton.cdiv(intermediate_size, 16))
                    ](
                        projected,
                        conv1d_weight,
                        conv1d_bias,
                        conv_state,
                        query_start_loc,
                        cache_indices,
                        has_initial_state,
                        conv_out,
                        total_tokens,
                        intermediate_size,
                        num_sequences,
                        conv_w_stride_i,
                        conv_w_stride_k,
                        conv_s_slot,
                        conv_s_i,
                        conv_s_k,
                        HAS_BIAS=conv1d_bias is not None,
                        HAS_CONV_STATE=has_cache,
                        HAS_QUERY_START_LOC=has_qsl,
                        HAS_CACHE_INDICES=has_cache_indices,
                        HAS_INITIAL_STATE_PTR=has_init_ptr,
                        INIT_ALL_TRUE=init_all_true,
                        IS_DECODE=True,
                        APPLY_SILU=apply_silu,
                        NULL_BLOCK_ID=null_block_id,
                        KERNEL_SIZE=kernel_size,
                        BLOCK_I=16,
                    )
        elif conv_w_stride_k == 1 and (not has_cache or conv_s_k == 1 or conv_s_i == 1):
            if total_tokens >= 256:
                bt_conv, bi_conv = 256, 32
            else:
                bt_conv = (
                    128 if total_tokens > 64 else (64 if total_tokens > 32 else 32)
                )
                bi_conv = _PREFILL_CONV_BLOCK_I
            conv_i_grid = triton.cdiv(intermediate_size, bi_conv)
            use_parallel_conv = num_sequences == 1 or total_tokens <= 128
            update_conv_inline = use_parallel_conv and total_tokens <= bt_conv
            use_tle_conv = (
                _HAS_TLE_UB
                and kernel_size == 4
                and bt_conv >= 256
                and (intermediate_size % bi_conv) == 0
            )
            # FP32 Conv1D tiles exceed CANN 9.0.0's 192 KiB UB when auto multi-buffered.
            conv_opts = {"multibuffer": False} if dtype == torch.float32 else {}
            if use_parallel_conv:
                conv_t_grid = (
                    num_sequences
                    if num_sequences > 1
                    else triton.cdiv(total_tokens, bt_conv)
                )
                _launch(
                    _ascend_prefill_conv_parallel_kernel,
                    (conv_t_grid, conv_i_grid),
                    (
                        projected,
                        conv1d_weight,
                        conv1d_bias,
                        conv_state,
                        query_start_loc,
                        cache_indices,
                        has_initial_state,
                        conv_out,
                        total_tokens,
                        intermediate_size,
                        conv_w_stride_i,
                        conv_w_stride_k,
                        conv_s_slot,
                        conv_s_i,
                        conv_s_k,
                        conv1d_bias is not None,
                        has_cache,
                        has_cache and update_conv_inline,
                        num_sequences > 1,
                        has_cache_indices,
                        has_init_ptr,
                        init_all_true,
                        apply_silu,
                        null_block_id,
                        kernel_size,
                        bt_conv,
                        bi_conv,
                        use_tle_conv,
                    ),
                    dev_idx=dev_idx,
                    stream=stream,
                    **conv_opts,
                )
            else:
                max_conv_chunks = triton.cdiv(total_tokens, bt_conv) + num_sequences
                c_seq = torch.empty((max_conv_chunks,), device=dev, dtype=torch.int32)
                c_start = torch.empty((max_conv_chunks,), device=dev, dtype=torch.int32)
                c_end = torch.empty((max_conv_chunks,), device=dev, dtype=torch.int32)
                c_off = torch.empty((num_sequences + 1,), device=dev, dtype=torch.int32)
                _launch(
                    _ascend_build_chunks_kernel,
                    (1,),
                    (
                        query_start_loc,
                        c_seq,
                        c_start,
                        c_end,
                        c_off,
                        num_sequences,
                        max_conv_chunks,
                        bt_conv,
                    ),
                    dev_idx=dev_idx,
                    stream=stream,
                )
                _launch(
                    _ascend_prefill_conv_varlen_kernel,
                    (max_conv_chunks, conv_i_grid),
                    (
                        projected,
                        conv1d_weight,
                        conv1d_bias,
                        conv_state,
                        query_start_loc,
                        cache_indices,
                        has_initial_state,
                        c_seq,
                        c_start,
                        c_end,
                        conv_out,
                        total_tokens,
                        intermediate_size,
                        conv_w_stride_i,
                        conv_w_stride_k,
                        conv_s_slot,
                        conv_s_i,
                        conv_s_k,
                        conv1d_bias is not None,
                        has_cache,
                        has_cache_indices,
                        has_init_ptr,
                        init_all_true,
                        apply_silu,
                        null_block_id,
                        kernel_size,
                        bt_conv,
                        bi_conv,
                        use_tle_conv,
                    ),
                    dev_idx=dev_idx,
                    stream=stream,
                    **conv_opts,
                )
            if has_cache and not update_conv_inline:
                _launch(
                    _ascend_conv1d_state_update_kernel,
                    (
                        num_sequences,
                        triton.cdiv(intermediate_size, _CONV_STATE_BLOCK_I),
                    ),
                    (
                        projected,
                        conv_state,
                        query_start_loc,
                        cache_indices,
                        has_initial_state,
                        total_tokens,
                        intermediate_size,
                        conv_s_slot,
                        conv_s_i,
                        conv_s_k,
                        has_qsl,
                        has_cache_indices,
                        has_init_ptr,
                        init_all_true,
                        null_block_id,
                        kernel_size,
                        _CONV_STATE_BLOCK_I,
                    ),
                    dev_idx=dev_idx,
                    stream=stream,
                )
        else:
            with _all_blocks_parallel(False):
                _mamba_conv1d_varlen_kernel[
                    (num_sequences, triton.cdiv(intermediate_size, 16))
                ](
                    projected,
                    conv1d_weight,
                    conv1d_bias,
                    conv_state,
                    query_start_loc,
                    cache_indices,
                    has_initial_state,
                    conv_out,
                    total_tokens,
                    intermediate_size,
                    num_sequences,
                    conv_w_stride_i,
                    conv_w_stride_k,
                    conv_s_slot,
                    conv_s_i,
                    conv_s_k,
                    HAS_BIAS=conv1d_bias is not None,
                    HAS_CONV_STATE=has_cache,
                    HAS_QUERY_START_LOC=has_qsl,
                    HAS_CACHE_INDICES=has_cache_indices,
                    HAS_INITIAL_STATE_PTR=has_init_ptr,
                    INIT_ALL_TRUE=init_all_true,
                    IS_DECODE=False,
                    APPLY_SILU=apply_silu,
                    NULL_BLOCK_ID=null_block_id,
                    KERNEL_SIZE=kernel_size,
                    BLOCK_I=16,
                )

        # ---- x_proj & optional 3-way RMSNorm ----
        _linear(
            conv_out,
            x_proj_weight,
            None,
            ssm_params,
            dev_idx=dev_idx,
            stream=stream,
        )

        if use_rms_norm:
            _launch(
                _ascend_rms_norm_3way_kernel,
                (total_tokens,),
                (
                    ssm_params,
                    dt_norm_weight,
                    b_norm_weight,
                    c_norm_weight,
                    ssm_params.stride(0),
                    ssm_params.stride(1),
                    rms_norm_eps,
                    time_step_rank,
                    state_size,
                    time_step_rank,
                    time_step_rank + state_size,
                    dt_norm_weight is not None,
                    b_norm_weight is not None,
                    c_norm_weight is not None,
                    triton.next_power_of_2(time_step_rank),
                    block_s,
                ),
                dev_idx=dev_idx,
                stream=stream,
            )

        # ---- dt_proj + Selective Scan ----
        if is_decode and time_step_rank <= 128:
            br_dec = triton.next_power_of_2(time_step_rank)
            bi_dec = (
                _DECODE_SCAN_BLOCK_I
                if (block_s <= 16 and br_dec <= 64)
                else (64 if block_s <= 32 else 32)
            )
            _launch(
                _ascend_decode_scan_fused_dt_kernel,
                (num_sequences, triton.cdiv(intermediate_size, bi_dec)),
                (
                    projected,
                    conv_out,
                    ssm_params,
                    dt_proj_weight,
                    dt_proj_bias,
                    A,
                    D,
                    ssm_state,
                    cache_indices,
                    has_initial_state,
                    scan_out,
                    intermediate_size,
                    time_step_rank,
                    params_width,
                    A.stride(0),
                    A.stride(1),
                    dt_proj_weight.stride(0),
                    ssm_s_slot,
                    ssm_s_i,
                    ssm_s_s,
                    dt_proj_bias is not None,
                    has_cache,
                    has_cache_indices,
                    has_init_ptr,
                    init_all_true,
                    null_block_id,
                    state_size,
                    bi_dec,
                    br_dec,
                    block_s,
                ),
                dev_idx=dev_idx,
                stream=stream,
            )
        elif (
            not is_decode
            and total_tokens < _SHORT_PREFILL_MAX_TOKENS
            and time_step_rank <= 128
        ):
            bi_short = 64 if block_s <= 32 else 32
            _launch(
                _ascend_scan_short_prefill_kernel,
                (num_sequences, triton.cdiv(intermediate_size, bi_short)),
                (
                    projected,
                    conv_out,
                    ssm_params,
                    None,
                    dt_proj_weight,
                    A,
                    D,
                    dt_proj_bias,
                    ssm_state,
                    query_start_loc,
                    cache_indices,
                    has_initial_state,
                    scan_out,
                    total_tokens,
                    intermediate_size,
                    time_step_rank,
                    params_width,
                    A.stride(0),
                    A.stride(1),
                    dt_proj_weight.stride(0),
                    ssm_s_slot,
                    ssm_s_i,
                    ssm_s_s,
                    True,
                    dt_proj_bias is not None,
                    has_cache,
                    has_qsl,
                    has_cache_indices,
                    has_init_ptr,
                    init_all_true,
                    null_block_id,
                    state_size,
                    bi_short,
                    triton.next_power_of_2(time_step_rank),
                    block_s,
                ),
                dev_idx=dev_idx,
                stream=stream,
                all_blocks_parallel=True,
                multibuffer=False,
            )
        else:
            _linear(
                ssm_params[:, :time_step_rank],
                dt_proj_weight,
                None,
                dt,
                dev_idx=dev_idx,
                stream=stream,
            )

            if is_decode:
                with _all_blocks_parallel(False):
                    _mamba_selective_scan_varlen_kernel[
                        (num_sequences, triton.cdiv(intermediate_size, 8))
                    ](
                        projected,
                        conv_out,
                        ssm_params,
                        dt,
                        A,
                        D,
                        dt_proj_bias,
                        ssm_state,
                        query_start_loc,
                        cache_indices,
                        has_initial_state,
                        scan_out,
                        total_tokens,
                        intermediate_size,
                        num_sequences,
                        time_step_rank,
                        params_width,
                        A.stride(0),
                        A.stride(1),
                        ssm_s_slot,
                        ssm_s_i,
                        ssm_s_s,
                        HAS_DT_BIAS=dt_proj_bias is not None,
                        HAS_SSM_STATE=has_cache,
                        HAS_QUERY_START_LOC=has_qsl,
                        HAS_CACHE_INDICES=has_cache_indices,
                        HAS_INITIAL_STATE_PTR=has_init_ptr,
                        INIT_ALL_TRUE=init_all_true,
                        IS_DECODE=True,
                        NULL_BLOCK_ID=null_block_id,
                        STATE_SIZE=state_size,
                        BLOCK_S=block_s,
                        BLOCK_I=8,
                    )
            elif total_tokens < _SHORT_PREFILL_MAX_TOKENS:
                bi_short = 64 if block_s <= 32 else 32
                _launch(
                    _ascend_scan_short_prefill_kernel,
                    (num_sequences, triton.cdiv(intermediate_size, bi_short)),
                    (
                        projected,
                        conv_out,
                        ssm_params,
                        dt,
                        None,
                        A,
                        D,
                        dt_proj_bias,
                        ssm_state,
                        query_start_loc,
                        cache_indices,
                        has_initial_state,
                        scan_out,
                        total_tokens,
                        intermediate_size,
                        time_step_rank,
                        params_width,
                        A.stride(0),
                        A.stride(1),
                        0,
                        ssm_s_slot,
                        ssm_s_i,
                        ssm_s_s,
                        False,
                        dt_proj_bias is not None,
                        has_cache,
                        has_qsl,
                        has_cache_indices,
                        has_init_ptr,
                        init_all_true,
                        null_block_id,
                        state_size,
                        bi_short,
                        1,
                        block_s,
                    ),
                    dev_idx=dev_idx,
                    stream=stream,
                    all_blocks_parallel=True,
                    multibuffer=False,
                )
            else:
                if num_sequences == 1:
                    has_meta = False
                    chunk_seq_id = None
                    chunk_start = None
                    chunk_end = None
                    seq_chunk_off = None
                else:
                    has_meta = True
                    chunk_seq_id = torch.empty(
                        (num_chunks,), device=dev, dtype=torch.int32
                    )
                    chunk_start = torch.empty(
                        (num_chunks,), device=dev, dtype=torch.int32
                    )
                    chunk_end = torch.empty(
                        (num_chunks,), device=dev, dtype=torch.int32
                    )
                    seq_chunk_off = torch.empty(
                        (num_sequences + 1,), device=dev, dtype=torch.int32
                    )
                    _launch(
                        _ascend_build_chunks_kernel,
                        (1,),
                        (
                            query_start_loc,
                            chunk_seq_id,
                            chunk_start,
                            chunk_end,
                            seq_chunk_off,
                            num_sequences,
                            num_chunks,
                            chunk_scan,
                        ),
                        dev_idx=dev_idx,
                        stream=stream,
                    )

                scan_i_grid = triton.cdiv(intermediate_size, bi_scan)
                _launch(
                    _ascend_scan_pass1_kernel,
                    (num_chunks, scan_i_grid),
                    (
                        conv_out,
                        ssm_params,
                        dt,
                        A,
                        dt_proj_bias,
                        chunk_seq_id,
                        chunk_start,
                        chunk_end,
                        chunk_a,
                        chunk_h,
                        total_tokens,
                        intermediate_size,
                        time_step_rank,
                        params_width,
                        A.stride(0),
                        A.stride(1),
                        dt_proj_bias is not None,
                        has_meta,
                        state_size,
                        chunk_scan,
                        bi_scan,
                        block_s,
                    ),
                    dev_idx=dev_idx,
                    stream=stream,
                    multibuffer=False,
                )
                _launch(
                    _ascend_scan_inter_chunk_kernel,
                    (num_sequences, triton.cdiv(intermediate_size, p2_bi)),
                    (
                        chunk_a,
                        chunk_h,
                        chunk_init_h,
                        ssm_state,
                        seq_chunk_off,
                        cache_indices,
                        has_initial_state,
                        intermediate_size,
                        num_chunks,
                        ssm_s_slot,
                        ssm_s_i,
                        ssm_s_s,
                        has_cache,
                        has_meta,
                        has_cache_indices,
                        has_init_ptr,
                        init_all_true,
                        null_block_id,
                        state_size,
                        block_s,
                        p2_bi,
                    ),
                    dev_idx=dev_idx,
                    stream=stream,
                    multibuffer=False,
                )
                _launch(
                    _ascend_scan_pass3_kernel,
                    (num_chunks, scan_i_grid),
                    (
                        projected,
                        conv_out,
                        ssm_params,
                        dt,
                        A,
                        D,
                        dt_proj_bias,
                        chunk_seq_id,
                        chunk_start,
                        chunk_end,
                        chunk_init_h,
                        scan_out,
                        total_tokens,
                        intermediate_size,
                        time_step_rank,
                        params_width,
                        A.stride(0),
                        A.stride(1),
                        dt_proj_bias is not None,
                        has_meta,
                        state_size,
                        chunk_scan,
                        bi_scan,
                        block_s,
                    ),
                    dev_idx=dev_idx,
                    stream=stream,
                    multibuffer=False,
                )

        # ---- out_proj ----
        _linear(
            scan_out,
            out_proj_weight,
            out_proj_bias,
            output,
            dev_idx=dev_idx,
            stream=stream,
        )

    return output


__all__ = ["mamba_mixer"]
