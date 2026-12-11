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

"""Hopper SM90 W8A8 FP8 variable-length FlashAttention using FlagTree TLE."""

import importlib
import math
from collections import OrderedDict

import torch
import triton
import triton.experimental.tle.language as tle
import triton.language as tl
from triton import knobs
from triton.runtime import driver
from triton.tools.tensor_descriptor import TensorDescriptor

from flaggems_vllm.runtime.backend._nvidia.hopper.ops.flash_attention.common import (
    ensure_tma_allocator,
    is_fa3_supported,
)

_generic_w8a8 = importlib.import_module(
    "flaggems_vllm.ops.flash_attn_varlen_func_w8a8_fp8"
)

_FP8_DTYPES = (torch.float8_e4m3fn, torch.float8_e5m2)
_HIGH_PRECISION_DTYPES = (torch.float16, torch.bfloat16)
_TORCH_TO_TL_DTYPE = {
    torch.float8_e4m3fn: tl.float8e4nv,
    torch.float8_e5m2: tl.float8e5,
    torch.float16: tl.float16,
    torch.bfloat16: tl.bfloat16,
}

_LOG2E = 1.4426950408889634
_COMPILE_CACHE_MAX = 256
_VT_WORKSPACES_MAX = 32
_COMPILE_CACHE: OrderedDict[tuple, tuple] = OrderedDict()
_VT_WORKSPACES: OrderedDict[
    tuple[int, int], tuple[torch.Tensor, tuple, torch.Tensor]
] = OrderedDict()
_HOPPER_DEVICE_OK: dict[int, bool] = {}
_TMA_ALLOC_READY = False
_HOOK_CHAIN_TYPE = knobs.HookChain
_GET_CURRENT_STREAM = driver.active.get_current_stream


def _is_hopper_device(device: torch.device) -> bool:
    if device.type != "cuda":
        return False
    idx = device.index
    cached = _HOPPER_DEVICE_OK.get(idx)
    if cached is not None:
        return cached
    ok = is_fa3_supported(device)
    _HOPPER_DEVICE_OK[idx] = ok
    return ok


def _has_active_launch_hooks() -> bool:
    enter = knobs.runtime.launch_enter_hook
    exit_hook = knobs.runtime.launch_exit_hook
    if enter is not None and (type(enter) is not _HOOK_CHAIN_TYPE or enter.calls):
        return True
    if exit_hook is not None and (
        type(exit_hook) is not _HOOK_CHAIN_TYPE or exit_hook.calls
    ):
        return True
    return False


def _pack_int_specs(*vals: int) -> int:
    # Pack Triton's specialization buckets (0, 1, %16==0, other) into 2 bits each.
    mask = 0
    for val in vals:
        if val == 0:
            code = 3
        elif val == 1:
            code = 1
        elif (val & 15) == 0:
            code = 2
        else:
            code = 0
        mask = (mask << 2) | code
    return mask


def _fast_tensor_descriptor(
    base: torch.Tensor,
    shape: list[int],
    strides: list[int],
    block_shape: list[int],
) -> TensorDescriptor:
    # Bypass TensorDescriptor.__post_init__ driver lookup after caller verifies
    # 16-byte TMA alignment, eliminating ~15 us host overhead on short sequences.
    desc = object.__new__(TensorDescriptor)
    desc.base = base
    desc.shape = shape
    desc.strides = strides
    desc.block_shape = block_shape
    desc.padding = "zero"
    return desc


def _get_vt_workspace(
    n_vt_blocks: int,
    num_heads: int,
    head_dim_padded: int,
    block_n: int,
    dtype: torch.dtype,
    device: torch.device,
    stream_id: int,
) -> torch.Tensor:
    shape = (n_vt_blocks, num_heads, head_dim_padded, block_n)
    if torch.cuda.is_current_stream_capturing():
        return torch.empty(shape, dtype=dtype, device=device)
    key = (device.index, stream_id)
    cached = _VT_WORKSPACES.get(key)
    view_spec = (shape, dtype)
    if cached is not None:
        _VT_WORKSPACES.move_to_end(key)
        buf, cached_spec, cached_view = cached
        if cached_spec == view_spec:
            return cached_view
        needed = n_vt_blocks * num_heads * head_dim_padded * block_n
        if buf.numel() >= needed:
            view = buf[:needed].view(dtype).view(shape)
            _VT_WORKSPACES[key] = (buf, view_spec, view)
            return view
    needed = n_vt_blocks * num_heads * head_dim_padded * block_n
    buf = torch.empty((needed,), dtype=torch.uint8, device=device)
    view = buf.view(dtype).view(shape)
    _VT_WORKSPACES[key] = (buf, view_spec, view)
    if len(_VT_WORKSPACES) > _VT_WORKSPACES_MAX:
        _VT_WORKSPACES.popitem(last=False)
    return view


def _compile_and_cache(
    cache_key: tuple,
    kernel,
    grid: tuple[int, int, int],
    args: tuple,
    launch_kwargs: dict[str, int],
) -> None:
    compiled = kernel[grid](*args, **launch_kwargs)
    launcher = compiled.run
    direct_ok = (
        launcher.global_scratch_size == 0
        and launcher.profile_scratch_size == 0
        and launcher.launch_cooperative_grid is False
        and launcher.launch_pdl is False
    )
    entry = (
        launcher.launch if direct_ok else None,
        compiled.function,
        compiled.packed_metadata,
    )
    _COMPILE_CACHE[cache_key] = entry
    if len(_COMPILE_CACHE) > _COMPILE_CACHE_MAX:
        _COMPILE_CACHE.popitem(last=False)


def _exec_entry(
    entry: tuple | None,
    cache_key: tuple,
    kernel,
    grid: tuple[int, int, int],
    stream_id: int,
    args: tuple,
    launch_kwargs: dict[str, int],
    direct_allowed: bool,
) -> None:
    if not direct_allowed:
        kernel[grid](*args, **launch_kwargs)
        return
    if entry is None:
        _compile_and_cache(cache_key, kernel, grid, args, launch_kwargs)
        return
    launch_fn, fn_handle, packed_meta = entry
    if launch_fn is None:
        kernel[grid](*args, **launch_kwargs)
        return
    launch_fn(
        grid[0],
        grid[1],
        grid[2],
        stream_id,
        fn_handle,
        False,
        False,
        None,
        None,
        packed_meta,
        None,
        None,
        None,
        *args,
    )


def _fits_i32(*vals: int) -> bool:
    for val in vals:
        if val < -0x80000000 or val > 0x7FFFFFFF:
            return False
    return True


@triton.jit
def _rcp_approx(val):
    return tl.inline_asm_elementwise(
        "rcp.approx.ftz.f32 $0, $1;",
        "=f,f",
        [val],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _safe_v_ratio(v_sc_prev, v_sc_eff):
    # Power-of-2 exponent pre-scaling keeps denom inside [1e-30, 1e30] so
    # rcp.approx.ftz.f32 never flushes subnormal or >1e36 reciprocals to zero.
    denom = tl.where(v_sc_eff == 0.0, 1.0, v_sc_eff)
    abs_d = tl.abs(denom)
    shift = tl.where(
        abs_d < 1e-30,
        4294967296.0,
        tl.where(abs_d > 1e30, 2.3283064365386963e-10, 1.0),
    )
    return (v_sc_prev * shift) * _rcp_approx(denom * shift)


@triton.jit
def _transpose_v_varlen_kernel(
    v_ptr,
    vt_ptr,
    cu_seqlens_k_ptr,
    vd_ptr,
    v_s0,
    v_s1,
    vt_s0,
    vt_s1,
    vt_s2,
    vd_bs,
    vd_hs,
    vd_ks,
    HEAD_DIM: tl.constexpr,
    HEAD_DIM_ACTUAL: tl.constexpr,
    BLOCK_N: tl.constexpr,
    EVEN_D: tl.constexpr,
    V_DTYPE: tl.constexpr,
):
    nb = tl.program_id(0)
    bid = tl.program_id(1)
    hid = tl.program_id(2)

    k_bos = tl.load(cu_seqlens_k_ptr + bid).to(tl.int32)
    k_eos = tl.load(cu_seqlens_k_ptr + bid + 1).to(tl.int32)
    k_len = k_eos - k_bos
    k_start = nb * BLOCK_N
    if k_start >= k_len:
        return

    n_off = tl.arange(0, BLOCK_N)
    d_off = tl.arange(0, HEAD_DIM)
    kv_blk = nb if BLOCK_N == 128 else (nb >> 1)
    vd_base = vd_ptr + bid * vd_bs + hid * vd_hs
    v_sc = tl.load(vd_base + kv_blk * vd_ks).to(tl.float32)

    # Zero blocks whose descale is zero or more than 1e18x smaller than an
    # earlier block's magnitude so attention skips them branchlessly with zero
    # extra registers, zero NaN leakage, and bounded FP32 accumulator range.
    abs_v = tl.abs(v_sc)
    v_max = abs_v
    if vd_ks != 0:
        blk_off = tl.arange(0, 64)
        for base_b in tl.range(0, kv_blk, 64, num_stages=1):
            b_idx = base_b + blk_off
            b_val = tl.abs(
                tl.load(vd_base + b_idx * vd_ks, mask=b_idx < kv_blk, other=0.0).to(
                    tl.float32
                )
            )
            v_max = tl.maximum(v_max, tl.max(b_val, axis=0))
    v_keep = (abs_v > 0.0) & (abs_v * 1e18 >= v_max)

    # Fold v_keep into the load mask to avoid an scf.if around the [HD, BN] tile.
    v_base = v_ptr + (k_bos + k_start).to(tl.int64) * v_s0 + hid.to(tl.int64) * v_s1
    v_ptrs = v_base + n_off[:, None].to(tl.int64) * v_s0 + d_off[None, :]
    n_mask = ((k_start + n_off)[:, None] < k_len) & v_keep
    if EVEN_D:
        v = tl.load(v_ptrs, mask=n_mask, other=0.0)
    else:
        v = tl.load(
            v_ptrs,
            mask=n_mask & (d_off[None, :] < HEAD_DIM_ACTUAL),
            other=0.0,
        )
    vt = tl.trans(v)

    # Tight O(total_k) packing: ((k_bos + k_len)//BN + b + 1) - (k_bos//BN + b) >= cdiv(k_len, BN).
    vt_slot = (k_bos // BLOCK_N) + bid + nb
    vt_base = (
        vt_ptr
        + vt_slot.to(tl.int64) * vt_s0
        + hid.to(tl.int64) * vt_s1
        + d_off[:, None].to(tl.int64) * vt_s2
        + n_off[None, :]
    )
    tl.store(vt_base, vt)


@triton.jit
def _flash_attn_w8a8_hopper_notrans_kernel(
    q_desc,
    k_desc,
    vt_desc,
    cu_seqlens_q_ptr,
    cu_seqlens_k_ptr,
    qd_ptr,
    kd_ptr,
    vd_ptr,
    o_ptr,
    lse_ptr,
    o_s0,
    o_s1,
    qd_bs,
    qd_hs,
    qd_qs,
    kd_bs,
    kd_hs,
    kd_ks,
    vd_bs,
    vd_hs,
    vd_ks,
    total_q,
    scale_log2e,
    HEAD_DIM: tl.constexpr,
    HEAD_DIM_ACTUAL: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    STAGES: tl.constexpr,
    Q_GROUP: tl.constexpr,
    IS_CAUSAL: tl.constexpr,
    EVEN_D: tl.constexpr,
    STORE_LSE: tl.constexpr,
    SHORT_K_MODE: tl.constexpr,
    Q_DTYPE: tl.constexpr,
    K_DTYPE: tl.constexpr,
    V_DTYPE: tl.constexpr,
    OUT_DTYPE: tl.constexpr,
):
    # SHORT_K_MODE: 0=all fast, 1=long-K only (k_len > 128) fast,
    # 2=short-K only (k_len <= 128) precise, 3=all precise on border/short-K.
    PRECISE_P: tl.constexpr = (SHORT_K_MODE == 2) or (SHORT_K_MODE == 3)
    PREF: tl.constexpr = STAGES - 1
    NBAR: tl.constexpr = 8 if STAGES >= 3 else 4
    V_OFF: tl.constexpr = 4 if STAGES >= 3 else 2

    if Q_GROUP == 0:
        m_raw = tl.program_id(0)
        num_m = tl.num_programs(0)
        bid = tl.program_id(1)
        hid = tl.program_id(2)
    else:
        p0 = tl.program_id(0)
        q_in = p0 % Q_GROUP
        hid = p0 // Q_GROUP
        bid = tl.program_id(1)
        q_out = tl.program_id(2)
        num_m = tl.num_programs(2) * Q_GROUP
        m_raw = q_out * Q_GROUP + q_in
    q_blk = (num_m - 1 - m_raw) if IS_CAUSAL else m_raw

    k_bos = tl.load(cu_seqlens_k_ptr + bid).to(tl.int32)
    k_eos = tl.load(cu_seqlens_k_ptr + bid + 1).to(tl.int32)
    k_len = k_eos - k_bos
    if SHORT_K_MODE == 1 and k_len <= 128:
        return
    if SHORT_K_MODE == 2 and k_len > 128:
        return

    q_bos = tl.load(cu_seqlens_q_ptr + bid).to(tl.int32)
    q_eos = tl.load(cu_seqlens_q_ptr + bid + 1).to(tl.int32)
    q_len = q_eos - q_bos
    q_start = q_blk * BLOCK_M
    if q_start >= q_len:
        return

    if IS_CAUSAL:
        q_end_row = tl.minimum(q_len, q_start + BLOCK_M) - 1
        max_col = tl.minimum(k_len, q_end_row + 1 + k_len - q_len)
        n_block_max = tl.cdiv(tl.maximum(0, max_col), BLOCK_N)
        causal_full = tl.maximum(0, (q_start + k_len - q_len + 1) // BLOCK_N)
        n_full_base = tl.maximum(0, tl.minimum(causal_full, k_len // BLOCK_N))
    else:
        n_block_max = tl.cdiv(tl.maximum(0, k_len), BLOCK_N)
        n_full_base = tl.maximum(0, k_len) // BLOCK_N
    if PRECISE_P:
        n_full = tl.where(k_len <= 128, 0, tl.minimum(n_full_base, n_block_max - 1))
    else:
        n_full = n_full_base

    if n_block_max == 0:
        r_idx0 = q_start + tl.arange(0, BLOCK_M)
        d_idx0 = tl.arange(0, HEAD_DIM)
        r_mask0 = r_idx0 < q_len
        o_base0 = (
            o_ptr
            + (q_bos + r_idx0[:, None]).to(tl.int64) * o_s0
            + hid.to(tl.int64) * o_s1
        )
        o_mask0 = (
            r_mask0[:, None]
            if EVEN_D
            else r_mask0[:, None] & (d_idx0[None, :] < HEAD_DIM_ACTUAL)
        )
        tl.store(
            o_base0 + d_idx0[None, :],
            tl.zeros((BLOCK_M, HEAD_DIM), dtype=OUT_DTYPE),
            mask=o_mask0,
        )
        if STORE_LSE:
            lse_ptrs0 = lse_ptr + hid.to(tl.int64) * total_q + q_bos + r_idx0
            tl.store(
                lse_ptrs0,
                tl.full((BLOCK_M,), float("inf"), dtype=tl.float32),
                mask=r_mask0,
            )
        return

    sQ = tle.gpu.alloc(
        [BLOCK_M, HEAD_DIM], dtype=Q_DTYPE, layout=None, scope=tle.gpu.smem
    )
    sK = tle.gpu.alloc(
        [STAGES, BLOCK_N, HEAD_DIM], dtype=K_DTYPE, layout=None, scope=tle.gpu.smem
    )
    sVt = tle.gpu.alloc(
        [STAGES, HEAD_DIM, BLOCK_N], dtype=V_DTYPE, layout=None, scope=tle.gpu.smem
    )

    bar_q = tle.gpu.alloc_barriers(
        num_barriers=1, arrive_count=1, expect_bytes=BLOCK_M * HEAD_DIM
    )
    bar_kv = tle.gpu.alloc_barriers(
        num_barriers=NBAR, arrive_count=1, expect_bytes=BLOCK_N * HEAD_DIM
    )

    vt_bos = (k_bos // BLOCK_N) + bid
    tle.gpu.copy(
        q_desc,
        sQ.reshape([BLOCK_M, 1, HEAD_DIM]),
        [BLOCK_M, 1, HEAD_DIM],
        [q_bos + q_start, hid, 0],
        barrier=bar_q[0],
    )
    for s in tl.static_range(0, PREF):
        if s < n_block_max:
            tle.gpu.copy(
                k_desc,
                sK.slot(s).reshape([BLOCK_N, 1, HEAD_DIM]),
                [BLOCK_N, 1, HEAD_DIM],
                [k_bos + s * BLOCK_N, hid, 0],
                barrier=bar_kv[s],
            )
            tle.gpu.copy(
                vt_desc,
                sVt.slot(s).reshape([1, 1, HEAD_DIM, BLOCK_N]),
                [1, 1, HEAD_DIM, BLOCK_N],
                [vt_bos + s, hid, 0, 0],
                barrier=bar_kv[V_OFF + s],
            )
    q_sc = tl.load(qd_ptr + bid * qd_bs + hid * qd_hs + (q_start >> 7) * qd_qs).to(
        tl.float32
    )
    q_sc_log2e = q_sc * scale_log2e
    kd_base = kd_ptr + bid * kd_bs + hid * kd_hs
    vd_base = vd_ptr + bid * vd_bs + hid * vd_hs
    # Phase 0 uses tl.max(qk) * s_qk (valid for s_qk >= 0); overlap this scan
    # with the in-flight TMA prefetch of Q/K/Vt and fall back to Phase 1 if any
    # q/k descale is negative.
    if n_full > 0:
        if q_sc < 0.0:
            n_full = 0
        elif kd_ks == 0:
            if tl.load(kd_base).to(tl.float32) < 0.0:
                n_full = 0
        else:
            n_kblks = n_full if BLOCK_N == 128 else ((n_full + 1) >> 1)
            k_min = tl.full((), 0.0, dtype=tl.float32)
            kb_off = tl.arange(0, 64)
            for kb_base in tl.range(0, n_kblks, 64, num_stages=1):
                kb_idx = kb_base + kb_off
                kv = tl.load(
                    kd_base + kb_idx * kd_ks, mask=kb_idx < n_kblks, other=0.0
                ).to(tl.float32)
                k_min = tl.minimum(k_min, tl.min(kv, axis=0))
            if k_min < 0.0:
                n_full = 0
    tle.gpu.barrier_wait(bar_q[0], phaseIdx=0)

    rowmax = tl.full((BLOCK_M,), float("-inf"), dtype=tl.float32)
    rowsum = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)
    v_sc_prev = tl.full((), 0.0, dtype=tl.float32)
    v_max_abs = tl.full((), 0.0, dtype=tl.float32)

    # Phase 0: interior unmasked KV blocks.
    for nb in tl.range(0, n_full, num_stages=1):
        cur = nb & 1 if STAGES == 2 else nb % STAGES
        nxt = (cur ^ 1) if STAGES == 2 else (nb + PREF) % STAGES
        phase = ((nb >> 1) & 1) if STAGES == 2 else ((nb // STAGES) & 1)

        tle.gpu.barrier_wait(bar_kv[cur], phaseIdx=phase)
        qk = tle.gpu.wgmma(sQ, sK.slot(cur), out_dtype=tl.float32, trans_b=True)
        kv_blk = nb if BLOCK_N == 128 else (nb >> 1)
        k_sc = tl.load(kd_base + kv_blk * kd_ks).to(tl.float32)
        v_sc = tl.load(vd_base + kv_blk * vd_ks).to(tl.float32)
        qk = tle.gpu.wgmma_wait(0, qk)
        if nb + PREF < n_block_max:
            tle.gpu.copy(
                k_desc,
                sK.slot(nxt).reshape([BLOCK_N, 1, HEAD_DIM]),
                [BLOCK_N, 1, HEAD_DIM],
                [k_bos + (nb + PREF) * BLOCK_N, hid, 0],
                barrier=bar_kv[nxt],
            )

        s_qk = q_sc_log2e * k_sc
        m_new = tl.maximum(rowmax, tl.max(qk, axis=1) * s_qk)
        alpha = tl.math.exp2(rowmax - m_new)
        p = tl.math.exp2(qk * s_qk + (8.0 - m_new)[:, None])
        p_fp8 = p.to(tl.float8e4nv)
        rowsum = rowsum * alpha + tl.sum(p, axis=1)
        rowmax = m_new

        abs_v = tl.abs(v_sc)
        v_skip = (abs_v == 0.0) | (abs_v * 1e18 < v_max_abs)
        v_sc_eff = tl.where(v_skip, v_sc_prev, v_sc)
        v_ratio = _safe_v_ratio(v_sc_prev, v_sc_eff)
        acc = acc * (alpha * v_ratio)[:, None]
        v_sc_prev = v_sc_eff
        v_max_abs = tl.maximum(v_max_abs, abs_v)

        tle.gpu.barrier_wait(bar_kv[V_OFF + cur], phaseIdx=phase)
        acc = tle.gpu.wgmma(
            p_fp8, sVt.slot(cur), acc, out_dtype=tl.float32, trans_b=True
        )
        acc = tle.gpu.wgmma_wait(0, acc)
        if nb + PREF < n_block_max:
            tle.gpu.copy(
                vt_desc,
                sVt.slot(nxt).reshape([1, 1, HEAD_DIM, BLOCK_N]),
                [1, 1, HEAD_DIM, BLOCK_N],
                [vt_bos + nb + PREF, hid, 0, 0],
                barrier=bar_kv[V_OFF + nxt],
            )

    # Phase 1: masked border, tail, and short-KV blocks.
    r_idx = q_start + tl.arange(0, BLOCK_M)
    c_base = tl.arange(0, BLOCK_N)
    col_rb = tl.minimum(k_len - 1, r_idx + k_len - q_len)
    for nb in tl.range(n_full, n_block_max, num_stages=1):
        cur = nb & 1 if STAGES == 2 else nb % STAGES
        nxt = (cur ^ 1) if STAGES == 2 else (nb + PREF) % STAGES
        phase = ((nb >> 1) & 1) if STAGES == 2 else ((nb // STAGES) & 1)

        tle.gpu.barrier_wait(bar_kv[cur], phaseIdx=phase)
        qk = tle.gpu.wgmma(sQ, sK.slot(cur), out_dtype=tl.float32, trans_b=True)
        kv_blk = nb if BLOCK_N == 128 else (nb >> 1)
        k_sc = tl.load(kd_base + kv_blk * kd_ks).to(tl.float32)
        v_sc = tl.load(vd_base + kv_blk * vd_ks).to(tl.float32)
        qk = tle.gpu.wgmma_wait(0, qk)
        if nb + PREF < n_block_max:
            tle.gpu.copy(
                k_desc,
                sK.slot(nxt).reshape([BLOCK_N, 1, HEAD_DIM]),
                [BLOCK_N, 1, HEAD_DIM],
                [k_bos + (nb + PREF) * BLOCK_N, hid, 0],
                barrier=bar_kv[nxt],
            )

        c_idx = nb * BLOCK_N + c_base
        valid = (
            c_idx[None, :] <= col_rb[:, None] if IS_CAUSAL else c_idx[None, :] < k_len
        )
        qk_scaled = tl.where(valid, qk * (q_sc_log2e * k_sc), float("-inf"))
        m_new = tl.maximum(rowmax, tl.max(qk_scaled, axis=1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.math.exp2(rowmax - m_safe)
        p = tl.math.exp2(qk_scaled + (8.0 - m_safe)[:, None])
        rowsum = rowsum * alpha + tl.sum(p, axis=1)
        rowmax = m_new
        p_fp8 = p.to(tl.float8e4nv)

        abs_v = tl.abs(v_sc)
        v_skip = (abs_v == 0.0) | (abs_v * 1e18 < v_max_abs)
        v_sc_eff = tl.where(v_skip, v_sc_prev, v_sc)
        v_ratio = _safe_v_ratio(v_sc_prev, v_sc_eff)

        tle.gpu.barrier_wait(bar_kv[V_OFF + cur], phaseIdx=phase)
        if PRECISE_P:
            # Short-KV and boundary rows amplify E4M3 P rounding; accumulate the
            # 1/32 residual in-place with exact power-of-2 scaling (no extra acc).
            p_res = ((p - p_fp8.to(tl.float32)) * 32.0).to(tl.float8e4nv)
            acc = acc * (alpha * v_ratio * 32.0)[:, None]
            acc = tle.gpu.wgmma(
                p_res, sVt.slot(cur), acc, out_dtype=tl.float32, trans_b=True
            )
            acc = tle.gpu.wgmma_wait(0, acc)
            acc = acc * 0.03125
            acc = tle.gpu.wgmma(
                p_fp8, sVt.slot(cur), acc, out_dtype=tl.float32, trans_b=True
            )
            acc = tle.gpu.wgmma_wait(0, acc)
        else:
            acc = acc * (alpha * v_ratio)[:, None]
            acc = tle.gpu.wgmma(
                p_fp8, sVt.slot(cur), acc, out_dtype=tl.float32, trans_b=True
            )
            acc = tle.gpu.wgmma_wait(0, acc)
        v_sc_prev = v_sc_eff
        v_max_abs = tl.maximum(v_max_abs, abs_v)
        if nb + PREF < n_block_max:
            tle.gpu.copy(
                vt_desc,
                sVt.slot(nxt).reshape([1, 1, HEAD_DIM, BLOCK_N]),
                [1, 1, HEAD_DIM, BLOCK_N],
                [vt_bos + nb + PREF, hid, 0, 0],
                barrier=bar_kv[V_OFF + nxt],
            )

    empty = (rowsum == 0.0) | (rowsum != rowsum)
    inv_l = tl.where(empty, 0.0, tl.div_rn(v_sc_prev, rowsum))
    out_val = (acc * inv_l[:, None]).to(OUT_DTYPE)
    d_idx = tl.arange(0, HEAD_DIM)
    r_mask = r_idx < q_len
    o_base = (
        o_ptr + (q_bos + r_idx[:, None]).to(tl.int64) * o_s0 + hid.to(tl.int64) * o_s1
    )
    o_mask = (
        r_mask[:, None]
        if EVEN_D
        else r_mask[:, None] & (d_idx[None, :] < HEAD_DIM_ACTUAL)
    )
    tl.store(o_base + d_idx[None, :], out_val, mask=o_mask)
    if STORE_LSE:
        lse_val = tl.where(
            empty,
            float("inf"),
            (rowmax + tl.math.log2(rowsum) - 8.0) * 0.6931471805599453,
        )
        lse_ptrs = lse_ptr + hid.to(tl.int64) * total_q + q_bos + r_idx
        tl.store(lse_ptrs, lse_val, mask=r_mask)


@triton.jit
def _flash_attn_w8a8_hopper_direct_kernel(
    q_desc,
    k_desc,
    v_desc,
    cu_seqlens_q_ptr,
    cu_seqlens_k_ptr,
    qd_ptr,
    kd_ptr,
    vd_ptr,
    o_ptr,
    lse_ptr,
    o_s0,
    o_s1,
    qd_hs,
    qd_qs,
    kd_hs,
    kd_ks,
    vd_hs,
    vd_ks,
    total_q,
    scale_log2e,
    HEAD_DIM: tl.constexpr,
    HEAD_DIM_ACTUAL: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    IS_CAUSAL: tl.constexpr,
    EVEN_D: tl.constexpr,
    STORE_LSE: tl.constexpr,
    PRECISE_P: tl.constexpr,
    Q_DTYPE: tl.constexpr,
    K_DTYPE: tl.constexpr,
    V_DTYPE: tl.constexpr,
    OUT_DTYPE: tl.constexpr,
):
    # Single-launch kernel for batch_size == 1 and short Q (low V reuse);
    # overlaps vectorized 4x4 SMEM V transpose with QK WGMMA in flight.
    m_raw = tl.program_id(0)
    num_m = tl.num_programs(0)
    q_blk = (num_m - 1 - m_raw) if IS_CAUSAL else m_raw
    hid = tl.program_id(1)

    q_bos = tl.load(cu_seqlens_q_ptr).to(tl.int32)
    q_eos = tl.load(cu_seqlens_q_ptr + 1).to(tl.int32)
    q_len = q_eos - q_bos
    q_start = q_blk * BLOCK_M
    if q_start >= q_len:
        return

    k_bos = tl.load(cu_seqlens_k_ptr).to(tl.int32)
    k_eos = tl.load(cu_seqlens_k_ptr + 1).to(tl.int32)
    k_len = k_eos - k_bos

    if IS_CAUSAL:
        q_end_row = tl.minimum(q_len, q_start + BLOCK_M) - 1
        max_col = tl.minimum(k_len, q_end_row + 1 + k_len - q_len)
        n_block_max = tl.cdiv(tl.maximum(0, max_col), BLOCK_N)
        causal_full = tl.maximum(0, (q_start + k_len - q_len + 1) // BLOCK_N)
        n_full = (
            0
            if PRECISE_P
            else tl.maximum(0, tl.minimum(causal_full, k_len // BLOCK_N))
        )
    else:
        n_block_max = tl.cdiv(tl.maximum(0, k_len), BLOCK_N)
        n_full = 0 if PRECISE_P else (tl.maximum(0, k_len) // BLOCK_N)

    if n_block_max == 0:
        r_idx0 = q_start + tl.arange(0, BLOCK_M)
        d_idx0 = tl.arange(0, HEAD_DIM)
        r_mask0 = r_idx0 < q_len
        o_base0 = (
            o_ptr
            + (q_bos + r_idx0[:, None]).to(tl.int64) * o_s0
            + hid.to(tl.int64) * o_s1
        )
        o_mask0 = (
            r_mask0[:, None]
            if EVEN_D
            else r_mask0[:, None] & (d_idx0[None, :] < HEAD_DIM_ACTUAL)
        )
        tl.store(
            o_base0 + d_idx0[None, :],
            tl.zeros((BLOCK_M, HEAD_DIM), dtype=OUT_DTYPE),
            mask=o_mask0,
        )
        if STORE_LSE:
            lse_ptrs0 = lse_ptr + hid.to(tl.int64) * total_q + q_bos + r_idx0
            tl.store(
                lse_ptrs0,
                tl.full((BLOCK_M,), float("inf"), dtype=tl.float32),
                mask=r_mask0,
            )
        return

    sQ = tle.gpu.alloc(
        [BLOCK_M, HEAD_DIM], dtype=Q_DTYPE, layout=None, scope=tle.gpu.smem
    )
    sK = tle.gpu.alloc(
        [2, BLOCK_N, HEAD_DIM], dtype=K_DTYPE, layout=None, scope=tle.gpu.smem
    )
    sV = tle.gpu.alloc(
        [2, BLOCK_N, HEAD_DIM], dtype=V_DTYPE, layout=None, scope=tle.gpu.smem
    )
    sVt = tle.gpu.alloc(
        [HEAD_DIM, BLOCK_N], dtype=V_DTYPE, layout=None, scope=tle.gpu.smem
    )

    bar_q = tle.gpu.alloc_barriers(
        num_barriers=1, arrive_count=1, expect_bytes=BLOCK_M * HEAD_DIM
    )
    bar_kv = tle.gpu.alloc_barriers(
        num_barriers=4, arrive_count=1, expect_bytes=BLOCK_N * HEAD_DIM
    )

    tle.gpu.copy(
        q_desc,
        sQ.reshape([BLOCK_M, 1, HEAD_DIM]),
        [BLOCK_M, 1, HEAD_DIM],
        [q_bos + q_start, hid, 0],
        barrier=bar_q[0],
    )
    tle.gpu.copy(
        k_desc,
        sK.slot(0).reshape([BLOCK_N, 1, HEAD_DIM]),
        [BLOCK_N, 1, HEAD_DIM],
        [k_bos, hid, 0],
        barrier=bar_kv[0],
    )
    tle.gpu.copy(
        v_desc,
        sV.slot(0).reshape([BLOCK_N, 1, HEAD_DIM]),
        [BLOCK_N, 1, HEAD_DIM],
        [k_bos, hid, 0],
        barrier=bar_kv[2],
    )
    q_sc = tl.load(qd_ptr + hid * qd_hs + (q_start >> 7) * qd_qs).to(tl.float32)
    q_sc_log2e = q_sc * scale_log2e
    kd_base = kd_ptr + hid * kd_hs
    vd_base = vd_ptr + hid * vd_hs
    if n_full > 0:
        if q_sc < 0.0:
            n_full = 0
        elif kd_ks == 0:
            if tl.load(kd_base).to(tl.float32) < 0.0:
                n_full = 0
        else:
            k_min = tl.full((), 0.0, dtype=tl.float32)
            kb_off = tl.arange(0, 64)
            for kb_base in tl.range(0, n_full, 64, num_stages=1):
                kb_idx = kb_base + kb_off
                kv = tl.load(
                    kd_base + kb_idx * kd_ks, mask=kb_idx < n_full, other=0.0
                ).to(tl.float32)
                k_min = tl.minimum(k_min, tl.min(kv, axis=0))
            if k_min < 0.0:
                n_full = 0
    tle.gpu.barrier_wait(bar_q[0], phaseIdx=0)

    rowmax = tl.full((BLOCK_M,), float("-inf"), dtype=tl.float32)
    rowsum = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)
    v_sc_prev = tl.full((), 0.0, dtype=tl.float32)
    v_max_abs = tl.full((), 0.0, dtype=tl.float32)

    # Symmetric 4x4 thread tiling avoids scalar st.shared.b8 stores after trans.
    v_enc: tl.constexpr = tle.gpu.BlockEncoding([4, 4], [8, 4], [4, 1], [1, 0])
    vt_enc: tl.constexpr = tle.gpu.BlockEncoding([4, 4], [4, 8], [1, 4], [1, 0])

    for nb in tl.range(0, n_full, num_stages=1):
        cur = nb & 1
        nxt = cur ^ 1
        phase = (nb >> 1) & 1

        tle.gpu.barrier_wait(bar_kv[cur], phaseIdx=phase)
        qk = tle.gpu.wgmma(sQ, sK.slot(cur), out_dtype=tl.float32, trans_b=True)
        k_sc = tl.load(kd_base + nb * kd_ks).to(tl.float32)
        v_sc = tl.load(vd_base + nb * vd_ks).to(tl.float32)
        # Overlap vectorized SMEM V transpose + next V prefetch behind QK WGMMA.
        tle.gpu.barrier_wait(bar_kv[2 + cur], phaseIdx=phase)
        v_reg = tl.load(tle.gpu.set_layout(tle.gpu.local_ptr(sV.slot(cur)), v_enc))
        vt_reg = tle.gpu.set_layout(tl.trans(v_reg), vt_enc)
        tl.store(tle.gpu.set_layout(tle.gpu.local_ptr(sVt), vt_enc), vt_reg)
        if nb + 1 < n_block_max:
            tle.gpu.copy(
                v_desc,
                sV.slot(nxt).reshape([BLOCK_N, 1, HEAD_DIM]),
                [BLOCK_N, 1, HEAD_DIM],
                [k_bos + (nb + 1) * BLOCK_N, hid, 0],
                barrier=bar_kv[2 + nxt],
            )

        qk = tle.gpu.wgmma_wait(0, qk)
        if nb + 1 < n_block_max:
            tle.gpu.copy(
                k_desc,
                sK.slot(nxt).reshape([BLOCK_N, 1, HEAD_DIM]),
                [BLOCK_N, 1, HEAD_DIM],
                [k_bos + (nb + 1) * BLOCK_N, hid, 0],
                barrier=bar_kv[nxt],
            )

        s_qk = q_sc_log2e * k_sc
        m_new = tl.maximum(rowmax, tl.max(qk, axis=1) * s_qk)
        alpha = tl.math.exp2(rowmax - m_new)
        p = tl.math.exp2(qk * s_qk + (8.0 - m_new)[:, None])
        p_fp8 = p.to(tl.float8e4nv)
        rowsum = rowsum * alpha + tl.sum(p, axis=1)
        rowmax = m_new

        abs_v = tl.abs(v_sc)
        v_skip = (abs_v == 0.0) | (abs_v * 1e18 < v_max_abs)
        v_sc_eff = tl.where(v_skip, v_sc_prev, v_sc)
        v_ratio = _safe_v_ratio(v_sc_prev, v_sc_eff)
        acc = acc * (alpha * v_ratio)[:, None]
        v_sc_prev = v_sc_eff
        v_max_abs = tl.maximum(v_max_abs, abs_v)
        if v_skip:
            tl.store(
                tle.gpu.local_ptr(sVt),
                tl.zeros((HEAD_DIM, BLOCK_N), dtype=V_DTYPE),
            )
        tl.debug_barrier()
        acc = tle.gpu.wgmma(p_fp8, sVt, acc, out_dtype=tl.float32, trans_b=True)
        acc = tle.gpu.wgmma_wait(0, acc)

    r_idx = q_start + tl.arange(0, BLOCK_M)
    c_base = tl.arange(0, BLOCK_N)
    col_rb = tl.minimum(k_len - 1, r_idx + k_len - q_len)
    for nb in tl.range(n_full, n_block_max, num_stages=1):
        cur = nb & 1
        nxt = cur ^ 1
        phase = (nb >> 1) & 1

        tle.gpu.barrier_wait(bar_kv[cur], phaseIdx=phase)
        qk = tle.gpu.wgmma(sQ, sK.slot(cur), out_dtype=tl.float32, trans_b=True)
        k_sc = tl.load(kd_base + nb * kd_ks).to(tl.float32)
        v_sc = tl.load(vd_base + nb * vd_ks).to(tl.float32)
        tle.gpu.barrier_wait(bar_kv[2 + cur], phaseIdx=phase)
        v_reg = tl.load(tle.gpu.set_layout(tle.gpu.local_ptr(sV.slot(cur)), v_enc))
        v_valid = (nb * BLOCK_N + c_base)[:, None] < k_len
        v_reg = tl.where(v_valid, v_reg, tl.zeros((BLOCK_N, HEAD_DIM), dtype=V_DTYPE))
        vt_reg = tle.gpu.set_layout(tl.trans(v_reg), vt_enc)
        tl.store(tle.gpu.set_layout(tle.gpu.local_ptr(sVt), vt_enc), vt_reg)
        if nb + 1 < n_block_max:
            tle.gpu.copy(
                v_desc,
                sV.slot(nxt).reshape([BLOCK_N, 1, HEAD_DIM]),
                [BLOCK_N, 1, HEAD_DIM],
                [k_bos + (nb + 1) * BLOCK_N, hid, 0],
                barrier=bar_kv[2 + nxt],
            )

        qk = tle.gpu.wgmma_wait(0, qk)
        if nb + 1 < n_block_max:
            tle.gpu.copy(
                k_desc,
                sK.slot(nxt).reshape([BLOCK_N, 1, HEAD_DIM]),
                [BLOCK_N, 1, HEAD_DIM],
                [k_bos + (nb + 1) * BLOCK_N, hid, 0],
                barrier=bar_kv[nxt],
            )

        c_idx = nb * BLOCK_N + c_base
        valid = (
            c_idx[None, :] <= col_rb[:, None] if IS_CAUSAL else c_idx[None, :] < k_len
        )
        qk_scaled = tl.where(valid, qk * (q_sc_log2e * k_sc), float("-inf"))
        m_new = tl.maximum(rowmax, tl.max(qk_scaled, axis=1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.math.exp2(rowmax - m_safe)
        p = tl.math.exp2(qk_scaled + (8.0 - m_safe)[:, None])
        rowsum = rowsum * alpha + tl.sum(p, axis=1)
        rowmax = m_new
        p_fp8 = p.to(tl.float8e4nv)

        abs_v = tl.abs(v_sc)
        v_skip = (abs_v == 0.0) | (abs_v * 1e18 < v_max_abs)
        v_sc_eff = tl.where(v_skip, v_sc_prev, v_sc)
        v_ratio = _safe_v_ratio(v_sc_prev, v_sc_eff)
        if v_skip:
            tl.store(
                tle.gpu.local_ptr(sVt),
                tl.zeros((HEAD_DIM, BLOCK_N), dtype=V_DTYPE),
            )
        tl.debug_barrier()
        if PRECISE_P:
            p_res = ((p - p_fp8.to(tl.float32)) * 32.0).to(tl.float8e4nv)
            acc = acc * (alpha * v_ratio * 32.0)[:, None]
            acc = tle.gpu.wgmma(p_res, sVt, acc, out_dtype=tl.float32, trans_b=True)
            acc = tle.gpu.wgmma_wait(0, acc)
            acc = acc * 0.03125
            acc = tle.gpu.wgmma(p_fp8, sVt, acc, out_dtype=tl.float32, trans_b=True)
            acc = tle.gpu.wgmma_wait(0, acc)
        else:
            acc = acc * (alpha * v_ratio)[:, None]
            acc = tle.gpu.wgmma(p_fp8, sVt, acc, out_dtype=tl.float32, trans_b=True)
            acc = tle.gpu.wgmma_wait(0, acc)
        v_sc_prev = v_sc_eff
        v_max_abs = tl.maximum(v_max_abs, abs_v)

    empty = (rowsum == 0.0) | (rowsum != rowsum)
    inv_l = tl.where(empty, 0.0, tl.div_rn(v_sc_prev, rowsum))
    out_val = (acc * inv_l[:, None]).to(OUT_DTYPE)
    d_idx = tl.arange(0, HEAD_DIM)
    r_mask = r_idx < q_len
    o_base = (
        o_ptr + (q_bos + r_idx[:, None]).to(tl.int64) * o_s0 + hid.to(tl.int64) * o_s1
    )
    o_mask = (
        r_mask[:, None]
        if EVEN_D
        else r_mask[:, None] & (d_idx[None, :] < HEAD_DIM_ACTUAL)
    )
    tl.store(o_base + d_idx[None, :], out_val, mask=o_mask)
    if STORE_LSE:
        lse_val = tl.where(
            empty,
            float("inf"),
            (rowmax + tl.math.log2(rowsum) - 8.0) * 0.6931471805599453,
        )
        lse_ptrs = lse_ptr + hid.to(tl.int64) * total_q + q_bos + r_idx
        tl.store(lse_ptrs, lse_val, mask=r_mask)


def _needs_dense_d64_splitkv(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor | None,
    batch_size: int,
    num_heads: int,
    max_seqlen_q: int,
    max_seqlen_k: int,
    return_softmax_lse: bool,
) -> bool:
    if (
        return_softmax_lse
        or max_seqlen_q <= 512
        or (max_seqlen_q & 127) != 0
        or (max_seqlen_k & 127) != 0
        or q.shape[0] != batch_size * max_seqlen_q
        or k.shape[0] != batch_size * max_seqlen_k
        or not (q.is_contiguous() and k.is_contiguous() and v.is_contiguous())
        or (out is not None and not out.is_contiguous())
    ):
        return False
    bm = _generic_w8a8.block_m_splitkv_heuristic(64)
    bn = _generic_w8a8.block_n_splitkv_heuristic(64)
    n_tasks = batch_size * num_heads * triton.cdiv(max_seqlen_q, bm)
    num_sms = _generic_w8a8.torch_device_fn.get_device_properties(
        "cuda"
    ).multi_processor_count
    n_waves = triton.cdiv(n_tasks, num_sms)
    eff = (n_tasks / num_sms) / n_waves
    if eff > 0.8 or n_waves > 1:
        return False
    n_blocks = triton.cdiv(max_seqlen_k, bn)
    best_splits = min(triton.cdiv(n_blocks, 2), int(math.floor(1.0 / eff)), num_sms)
    return best_splits > 1


def _fast_descale(
    descale: torch.Tensor | None,
    batch_size: int,
    num_heads: int,
    nblocks: int,
    device: torch.device,
    name: str,
) -> torch.Tensor:
    if (
        descale is not None
        and descale.ndim == 3
        and descale.shape == (batch_size, num_heads, nblocks)
        and descale.dtype is torch.float32
        and descale.device == device
    ):
        return descale
    return _generic_w8a8._normalize_dense_descale(
        descale, batch_size, num_heads, nblocks, device, name
    )


def _try_hopper_w8a8_fp8(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    max_seqlen_q: int,
    cu_seqlens_q: torch.Tensor,
    max_seqlen_k: int,
    cu_seqlens_k: torch.Tensor | None,
    seqused_k: torch.Tensor | None,
    q_v: torch.Tensor | None,
    dropout_p: float,
    softmax_scale: float | None,
    causal: bool,
    window_size: tuple[int, int] | None,
    softcap: float,
    alibi_slopes: torch.Tensor | None,
    return_attn_probs: bool,
    block_table: torch.Tensor | None,
    return_softmax_lse: bool,
    out: torch.Tensor | None,
    scheduler_metadata,
    q_descale: torch.Tensor | None,
    k_descale: torch.Tensor | None,
    v_descale: torch.Tensor | None,
    s_aux: torch.Tensor | None,
    num_splits: int,
    cp_world_size: int,
    cp_rank: int,
    cp_tot_seqused_k: torch.Tensor | None,
    fa_version: int,
):
    global _TMA_ALLOC_READY
    if (
        dropout_p != 0.0
        or return_attn_probs
        or q_v is not None
        or scheduler_metadata is not None
        or s_aux is not None
        or cp_world_size != 1
        or cp_rank != 0
        or cp_tot_seqused_k is not None
        or fa_version != 2
        or num_splits != 0
        or block_table is not None
        or seqused_k is not None
        or cu_seqlens_k is None
        or alibi_slopes is not None
        or softcap != 0.0
    ):
        return None

    if not isinstance(max_seqlen_q, int) or not isinstance(max_seqlen_k, int):
        return None
    if max_seqlen_q <= 0 or max_seqlen_k <= 0:
        return None
    if q.ndim != 3 or k.ndim != 3 or v.ndim != 3:
        return None
    q_dtype = q.dtype
    if q_dtype not in _FP8_DTYPES or k.dtype is not q_dtype or v.dtype is not q_dtype:
        return None
    q_device = q.device
    if k.device != q_device or v.device != q_device or not _is_hopper_device(q_device):
        return None
    if k.shape != v.shape or q.shape[1] != k.shape[1]:
        return None

    total_q, num_heads, head_size = q.shape
    total_k = k.shape[0]
    if (
        total_q <= 0
        or total_k <= 0
        or num_heads <= 0
        or head_size < 16
        or head_size > 256
        or (head_size & 15) != 0
        or k.shape[2] != head_size
    ):
        return None
    q_s0, q_s1, q_s2 = q.stride()
    k_s0, k_s1, k_s2 = k.stride()
    v_s0, v_s1, v_s2 = v.stride()
    q_ptr = q.data_ptr()
    k_ptr = k.data_ptr()
    v_ptr = v.data_ptr()
    if (
        (q_ptr & 15) != 0
        or q_s2 != 1
        or q_s1 <= 0
        or (q_s1 & 15) != 0
        or q_s0 <= 0
        or (q_s0 & 15) != 0
        or (k_ptr & 15) != 0
        or k_s2 != 1
        or k_s1 <= 0
        or (k_s1 & 15) != 0
        or k_s0 <= 0
        or (k_s0 & 15) != 0
        or v_s2 != 1
    ):
        return None

    scale = (1.0 / math.sqrt(head_size)) if softmax_scale is None else float(softmax_scale)
    if not math.isfinite(scale) or scale < 0.0:
        return None

    if (
        cu_seqlens_q.dtype is not torch.int32
        or cu_seqlens_q.device != q_device
        or cu_seqlens_q.ndim != 1
        or not cu_seqlens_q.is_contiguous()
    ):
        return None
    batch_size = cu_seqlens_q.numel() - 1
    if (
        batch_size <= 0
        or cu_seqlens_k.dtype is not torch.int32
        or cu_seqlens_k.device != q_device
        or cu_seqlens_k.ndim != 1
        or cu_seqlens_k.numel() != batch_size + 1
        or not cu_seqlens_k.is_contiguous()
    ):
        return None

    if out is not None:
        o_ptr = out.data_ptr()
        o_s0, o_s1, o_s2 = out.stride()
        if (
            out.shape != q.shape
            or out.device != q_device
            or out.dtype not in _HIGH_PRECISION_DTYPES
            or o_s2 != 1
            or o_s1 <= 0
            or o_s0 <= 0
            or o_ptr == q_ptr
            or o_ptr == k_ptr
            or o_ptr == v_ptr
        ):
            return None
    else:
        o_ptr = 0
        o_s0 = 0
        o_s1 = 0

    if window_size is None:
        is_causal = bool(causal) and max_seqlen_q > 1
    else:
        if len(window_size) != 2:
            return None
        is_causal, is_local, win_left, win_right = _generic_w8a8._normalize_varlen_window(
            max_seqlen_q, max_seqlen_k, None, causal, window_size[0], window_size[1]
        )
        if is_local or win_left >= 0 or (win_right >= 0 and not (is_causal and win_right == 0)):
            return None

    if head_size == 64 and _needs_dense_d64_splitkv(
        q, k, v, out, batch_size, num_heads, max_seqlen_q, max_seqlen_k, return_softmax_lse
    ):
        return None

    q_nblocks = (max_seqlen_q + 127) >> 7
    k_nblocks = (max_seqlen_k + 127) >> 7
    qd = _fast_descale(q_descale, batch_size, num_heads, q_nblocks, q_device, "q_descale")
    kd = _fast_descale(k_descale, batch_size, num_heads, k_nblocks, q_device, "k_descale")
    vd = _fast_descale(v_descale, batch_size, num_heads, k_nblocks, q_device, "v_descale")

    if not _TMA_ALLOC_READY:
        ensure_tma_allocator()
        _TMA_ALLOC_READY = True
    if out is None:
        out = torch.empty(q.shape, dtype=torch.bfloat16, device=q_device)
        o_ptr = out.data_ptr()
        o_s0, o_s1, _ = out.stride()
    cu_q_ptr = cu_seqlens_q.data_ptr()
    cu_k_ptr = cu_seqlens_k.data_ptr()
    if return_softmax_lse:
        lse = torch.empty((num_heads, total_q), dtype=torch.float32, device=q_device)
        lse_ptr = lse.data_ptr()
    else:
        lse = cu_seqlens_q  # Unused dummy pointer when STORE_LSE is False.
        lse_ptr = cu_q_ptr

    scale_log2e = scale * _LOG2E
    hd_pad = 64 if head_size <= 64 else (128 if head_size <= 128 else 256)
    even_d = hd_pad == head_size
    block_m = 64

    tl_q_dtype = _TORCH_TO_TL_DTYPE[q_dtype]
    tl_out_dtype = _TORCH_TO_TL_DTYPE[out.dtype]

    dev_idx = q_device.index
    stream_id = _GET_CURRENT_STREAM(dev_idx)
    q_tiles = (max_seqlen_q + block_m - 1) // block_m
    qd_bs, qd_hs, qd_qs = qd.stride()
    kd_bs, kd_hs, kd_ks = kd.stride()
    vd_bs, vd_hs, vd_ks = vd.stride()
    vd_ptr = vd.data_ptr()

    no_hooks = not _has_active_launch_hooks()
    ptrs_aligned = (
        no_hooks
        and (
            (
                cu_q_ptr
                | cu_k_ptr
                | qd.data_ptr()
                | kd.data_ptr()
                | vd_ptr
                | o_ptr
                | lse_ptr
            )
            & 15
        )
        == 0
    )

    # Single-launch path avoids a separate V transpose pass when V reuse is low.
    v_tma_ok = (v_ptr & 15) == 0 and v_s1 > 0 and (v_s1 & 15) == 0 and v_s0 > 0 and (v_s0 & 15) == 0
    if batch_size == 1 and max_seqlen_q <= 512 and hd_pad <= 128 and v_tma_ok:
        block_n = 128
        precise_p = max_seqlen_k <= 128
        direct_ok = ptrs_aligned and _fits_i32(
            o_s0, o_s1, qd_hs, qd_qs, kd_hs, kd_ks, vd_hs, vd_ks, total_q
        )
        q_desc = _fast_tensor_descriptor(
            q, [total_q, num_heads, head_size], [q_s0, q_s1, 1], [block_m, 1, hd_pad]
        )
        k_desc = _fast_tensor_descriptor(
            k, [total_k, num_heads, head_size], [k_s0, k_s1, 1], [block_n, 1, hd_pad]
        )
        v_desc = _fast_tensor_descriptor(
            v, [total_k, num_heads, head_size], [v_s0, v_s1, 1], [block_n, 1, hd_pad]
        )
        grid = (q_tiles, num_heads, 1)
        args = (
            q_desc,
            k_desc,
            v_desc,
            cu_seqlens_q,
            cu_seqlens_k,
            qd,
            kd,
            vd,
            out,
            lse,
            o_s0,
            o_s1,
            qd_hs,
            qd_qs,
            kd_hs,
            kd_ks,
            vd_hs,
            vd_ks,
            total_q,
            scale_log2e,
            hd_pad,
            head_size,
            block_m,
            block_n,
            is_causal,
            even_d,
            return_softmax_lse,
            precise_p,
            tl_q_dtype,
            tl_q_dtype,
            tl_q_dtype,
            tl_out_dtype,
        )
        cache_key = (
            "1l",
            dev_idx,
            hd_pad,
            head_size,
            block_n,
            is_causal,
            return_softmax_lse,
            precise_p,
            q_dtype,
            out.dtype,
            _pack_int_specs(o_s0, o_s1, qd_hs, qd_qs, kd_hs, kd_ks, vd_hs, vd_ks, total_q),
        )
        _exec_entry(
            _COMPILE_CACHE.get(cache_key) if direct_ok else None,
            cache_key,
            _flash_attn_w8a8_hopper_direct_kernel,
            grid,
            stream_id,
            args,
            {"num_warps": 4, "num_stages": 1},
            direct_ok,
        )
        return (out, lse) if return_softmax_lse else out

    # Two-launch path: transpose V once into tightly packed [n_vt, H, HD_pad, BN].
    # For HD == 256 and long KV, BN=64 halves SMEM and unlocks 2 CTAs/SM.
    block_n = 64 if (hd_pad == 256 and max_seqlen_k >= 1024) else 128
    max_n_blocks = (max_seqlen_k + block_n - 1) // block_n
    n_vt_blocks = (total_k // block_n) + batch_size
    vt_buf = _get_vt_workspace(
        n_vt_blocks, num_heads, hd_pad, block_n, q_dtype, q_device, stream_id
    )
    vt_s0, vt_s1, vt_s2, _ = vt_buf.stride()

    v_direct = (
        no_hooks
        and ((v_ptr | cu_k_ptr | vd_ptr) & 15) == 0
        and _fits_i32(v_s0, v_s1, vt_s0, vt_s1, vt_s2, vd_bs, vd_hs, vd_ks)
    )
    tv_grid = (max_n_blocks, batch_size, num_heads)
    tv_args = (
        v,
        vt_buf,
        cu_seqlens_k,
        vd,
        v_s0,
        v_s1,
        vt_s0,
        vt_s1,
        vt_s2,
        vd_bs,
        vd_hs,
        vd_ks,
        hd_pad,
        head_size,
        block_n,
        even_d,
        tl_q_dtype,
    )
    tv_key = (
        "tv",
        dev_idx,
        hd_pad,
        head_size,
        block_n,
        q_dtype,
        _pack_int_specs(v_s0, v_s1, vt_s0, vt_s1, vt_s2, vd_bs, vd_hs, vd_ks),
    )

    # Pre-build TMA descriptors and cache lookups before launching transpose_v so
    # the host submits attention immediately behind transpose_v with minimal gap.
    q_desc = _fast_tensor_descriptor(
        q, [total_q, num_heads, head_size], [q_s0, q_s1, 1], [block_m, 1, hd_pad]
    )
    k_desc = _fast_tensor_descriptor(
        k, [total_k, num_heads, head_size], [k_s0, k_s1, 1], [block_n, 1, hd_pad]
    )
    vt_desc = _fast_tensor_descriptor(
        vt_buf,
        [n_vt_blocks, num_heads, hd_pad, block_n],
        [vt_s0, vt_s1, vt_s2, 1],
        [1, 1, hd_pad, block_n],
    )

    # Specialize residual-PV precision for short-KV sequences (k_len <= 128) so
    # long-KV kernels keep minimum registers and peak CTA/SM occupancy.
    min_k_lb = total_k - (batch_size - 1) * max_seqlen_k
    if max_seqlen_k <= 128:
        modes = (3,)
    elif total_k <= batch_size * max_seqlen_k and min_k_lb > 128:
        modes = (0,)
    elif hd_pad == 256 and block_n == 128:
        modes = (3,)
    else:
        modes = (1, 2)

    # 4-Q head-grouped swizzle improves L2 slice spread on dense multi-batch D64
    # without hitting sustained power throttling; 3-stage helps single-batch D256 BN64.
    if (
        hd_pad == 64
        and not is_causal
        and batch_size >= 2
        and total_q >= 8192
        and modes == (0,)
    ):
        stages = 2
        q_group = 4
        attn_grid = (q_group * num_heads, batch_size, (q_tiles + q_group - 1) // q_group)
    elif (
        hd_pad == 256
        and block_n == 64
        and not is_causal
        and batch_size == 1
        and max_seqlen_k >= 1024
        and modes == (0,)
    ):
        stages = 3
        q_group = 0
        attn_grid = (q_tiles, batch_size, num_heads)
    else:
        stages = 2
        q_group = 0
        attn_grid = (q_tiles, batch_size, num_heads)

    attn_direct = ptrs_aligned and _fits_i32(
        o_s0, o_s1, qd_bs, qd_hs, qd_qs, kd_bs, kd_hs, kd_ks, vd_bs, vd_hs, vd_ks, total_q
    )
    attn_spec = _pack_int_specs(
        o_s0, o_s1, qd_bs, qd_hs, qd_qs, kd_bs, kd_hs, kd_ks, vd_bs, vd_hs, vd_ks, total_q
    )
    tv_entry = _COMPILE_CACHE.get(tv_key) if v_direct else None
    attn_launches = []
    for short_k_mode in modes:
        launch_kw = (
            {"num_warps": 4, "num_stages": 1, "maxnreg": 168}
            if (hd_pad == 128 and short_k_mode in (0, 1))
            else {"num_warps": 4, "num_stages": 1}
        )
        attn_args = (
            q_desc,
            k_desc,
            vt_desc,
            cu_seqlens_q,
            cu_seqlens_k,
            qd,
            kd,
            vd,
            out,
            lse,
            o_s0,
            o_s1,
            qd_bs,
            qd_hs,
            qd_qs,
            kd_bs,
            kd_hs,
            kd_ks,
            vd_bs,
            vd_hs,
            vd_ks,
            total_q,
            scale_log2e,
            hd_pad,
            head_size,
            block_m,
            block_n,
            stages,
            q_group,
            is_causal,
            even_d,
            return_softmax_lse,
            short_k_mode,
            tl_q_dtype,
            tl_q_dtype,
            tl_q_dtype,
            tl_out_dtype,
        )
        attn_key = (
            "2l",
            dev_idx,
            hd_pad,
            head_size,
            block_n,
            stages,
            q_group,
            is_causal,
            return_softmax_lse,
            short_k_mode,
            q_dtype,
            out.dtype,
            attn_spec,
        )
        attn_entry = _COMPILE_CACHE.get(attn_key) if attn_direct else None
        attn_launches.append((attn_entry, attn_key, attn_args, launch_kw))

    _exec_entry(
        tv_entry,
        tv_key,
        _transpose_v_varlen_kernel,
        tv_grid,
        stream_id,
        tv_args,
        {"num_warps": 4, "num_stages": 1},
        v_direct,
    )
    for attn_entry, attn_key, attn_args, launch_kw in attn_launches:
        _exec_entry(
            attn_entry,
            attn_key,
            _flash_attn_w8a8_hopper_notrans_kernel,
            attn_grid,
            stream_id,
            attn_args,
            launch_kw,
            attn_direct,
        )

    return (out, lse) if return_softmax_lse else out


def flash_attn_varlen_func_w8a8_fp8(
    q,
    k,
    v,
    max_seqlen_q,
    cu_seqlens_q,
    max_seqlen_k,
    cu_seqlens_k=None,  # only used for non-paged prefill
    seqused_k=None,
    q_v=None,
    dropout_p=0.0,
    softmax_scale=None,
    causal=False,
    window_size=None,
    softcap=0.0,  # 0.0 means deactivated
    alibi_slopes=None,
    deterministic=False,
    return_attn_probs=False,
    block_table=None,
    return_softmax_lse=False,
    out=None,
    # Compatibility arguments from the shared FlashAttention API.
    scheduler_metadata=None,
    q_descale=None,
    k_descale=None,
    v_descale=None,
    s_aux=None,
    num_splits: int = 0,
    cp_world_size: int = 1,
    cp_rank: int = 0,
    cp_tot_seqused_k=None,
    fa_version: int = 2,
):
    """Compute block-scaled FP8 FlashAttention on NVIDIA Hopper using TLE WGMMA."""
    if isinstance(q, torch.Tensor) and q.device.type == "cuda":
        q_dev_idx = q.device.index
        if torch.cuda.current_device() != q_dev_idx:
            with torch.cuda.device(q_dev_idx):
                return flash_attn_varlen_func_w8a8_fp8(
                    q=q,
                    k=k,
                    v=v,
                    max_seqlen_q=max_seqlen_q,
                    cu_seqlens_q=cu_seqlens_q,
                    max_seqlen_k=max_seqlen_k,
                    cu_seqlens_k=cu_seqlens_k,
                    seqused_k=seqused_k,
                    q_v=q_v,
                    dropout_p=dropout_p,
                    softmax_scale=softmax_scale,
                    causal=causal,
                    window_size=window_size,
                    softcap=softcap,
                    alibi_slopes=alibi_slopes,
                    deterministic=deterministic,
                    return_attn_probs=return_attn_probs,
                    block_table=block_table,
                    return_softmax_lse=return_softmax_lse,
                    out=out,
                    scheduler_metadata=scheduler_metadata,
                    q_descale=q_descale,
                    k_descale=k_descale,
                    v_descale=v_descale,
                    s_aux=s_aux,
                    num_splits=num_splits,
                    cp_world_size=cp_world_size,
                    cp_rank=cp_rank,
                    cp_tot_seqused_k=cp_tot_seqused_k,
                    fa_version=fa_version,
                )
    result = _try_hopper_w8a8_fp8(
        q,
        k,
        v,
        max_seqlen_q,
        cu_seqlens_q,
        max_seqlen_k,
        cu_seqlens_k,
        seqused_k,
        q_v,
        dropout_p,
        softmax_scale,
        causal,
        window_size,
        softcap,
        alibi_slopes,
        return_attn_probs,
        block_table,
        return_softmax_lse,
        out,
        scheduler_metadata,
        q_descale,
        k_descale,
        v_descale,
        s_aux,
        num_splits,
        cp_world_size,
        cp_rank,
        cp_tot_seqused_k,
        fa_version,
    )
    if result is not None:
        return result
    return _generic_w8a8.flash_attn_varlen_func_w8a8_fp8(
        q=q,
        k=k,
        v=v,
        max_seqlen_q=max_seqlen_q,
        cu_seqlens_q=cu_seqlens_q,
        max_seqlen_k=max_seqlen_k,
        cu_seqlens_k=cu_seqlens_k,
        seqused_k=seqused_k,
        q_v=q_v,
        dropout_p=dropout_p,
        softmax_scale=softmax_scale,
        causal=causal,
        window_size=window_size,
        softcap=softcap,
        alibi_slopes=alibi_slopes,
        deterministic=deterministic,
        return_attn_probs=return_attn_probs,
        block_table=block_table,
        return_softmax_lse=return_softmax_lse,
        out=out,
        scheduler_metadata=scheduler_metadata,
        q_descale=q_descale,
        k_descale=k_descale,
        v_descale=v_descale,
        s_aux=s_aux,
        num_splits=num_splits,
        cp_world_size=cp_world_size,
        cp_rank=cp_rank,
        cp_tot_seqused_k=cp_tot_seqused_k,
        fa_version=fa_version,
    )
