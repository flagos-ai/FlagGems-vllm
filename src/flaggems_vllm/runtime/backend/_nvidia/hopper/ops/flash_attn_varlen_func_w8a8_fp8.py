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
_INV_SQRT_LOG2E = {d: _LOG2E / math.sqrt(d) for d in range(16, 257, 16)}
_COMPILE_CACHE_MAX = 256
_COMPILE_CACHE: OrderedDict[tuple, tuple] = OrderedDict()
_VT_WORKSPACE_MAX = 16
_VT_WORKSPACES: OrderedDict[
    tuple[int, int], tuple[torch.Tensor, tuple, torch.Tensor]
] = OrderedDict()
_HOPPER_DEVICE_OK: dict[int, bool] = {}
_TMA_ALLOC_READY = False
_HOOK_CHAIN_TYPE = knobs.HookChain
_KNOBS_RT = knobs.runtime
_GET_CURRENT_STREAM = driver.active.get_current_stream
_CURRENT_DEVICE = torch.cuda.current_device
_IS_CAPTURING = torch.cuda.is_current_stream_capturing
_NEW_TD = TensorDescriptor.__new__
_LAUNCH_KW_4 = {"num_warps": 4, "num_stages": 1}
_LAUNCH_KW_4_168 = {"num_warps": 4, "num_stages": 1, "maxnreg": 168}

_BLK_Q = {64: [64, 1, 64], 128: [64, 1, 128], 256: [64, 1, 256]}
_BLK_K = {
    (64, 64): [64, 1, 64],
    (128, 64): [128, 1, 64],
    (64, 128): [64, 1, 128],
    (128, 128): [128, 1, 128],
    (64, 256): [64, 1, 256],
    (128, 256): [128, 1, 256],
}
_BLK_VT = {
    (64, 64): [1, 1, 64, 64],
    (64, 128): [1, 1, 64, 128],
    (128, 64): [1, 1, 128, 64],
    (128, 128): [1, 1, 128, 128],
    (256, 64): [1, 1, 256, 64],
    (256, 128): [1, 1, 256, 128],
}


def _check_hopper_device(dev_idx: int, device: torch.device) -> bool:
    ok = is_fa3_supported(device)
    _HOPPER_DEVICE_OK[dev_idx] = ok
    return ok


def _has_active_launch_hooks() -> bool:
    enter = _KNOBS_RT.launch_enter_hook
    exit_hook = _KNOBS_RT.launch_exit_hook
    if enter is not None and (type(enter) is not _HOOK_CHAIN_TYPE or enter.calls):
        return True
    if exit_hook is not None and (
        type(exit_hook) is not _HOOK_CHAIN_TYPE or exit_hook.calls
    ):
        return True
    return False


def _spec_2(a0: int, a1: int) -> int:
    return (3 if not a0 else 1 if a0 == 1 else 2 if not (a0 & 15) else 0) | (
        (3 if not a1 else 1 if a1 == 1 else 2 if not (a1 & 15) else 0) << 2
    )


def _spec_5(a0: int, a1: int, a2: int, a3: int, a4: int) -> int:
    return (
        (3 if not a0 else 1 if a0 == 1 else 2 if not (a0 & 15) else 0)
        | ((3 if not a1 else 1 if a1 == 1 else 2 if not (a1 & 15) else 0) << 2)
        | ((3 if not a2 else 1 if a2 == 1 else 2 if not (a2 & 15) else 0) << 4)
        | ((3 if not a3 else 1 if a3 == 1 else 2 if not (a3 & 15) else 0) << 6)
        | ((3 if not a4 else 1 if a4 == 1 else 2 if not (a4 & 15) else 0) << 8)
    )


def _fast_tensor_descriptor(
    base: torch.Tensor,
    shape: list[int],
    strides: list[int],
    block_shape: list[int],
) -> TensorDescriptor:
    # Bypass TensorDescriptor.__post_init__ after caller verifies 16-byte TMA
    # alignment, eliminating ~15 us host overhead on short sequences.
    desc = _NEW_TD(TensorDescriptor)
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
    dev_idx: int,
    device: torch.device,
    stream_id: int,
) -> torch.Tensor:
    shape = (n_vt_blocks, num_heads, head_dim_padded, block_n)
    if _IS_CAPTURING():
        return torch.empty(shape, dtype=dtype, device=device)
    key = (dev_idx, stream_id)
    cached = _VT_WORKSPACES.get(key)
    view_spec = (shape, dtype)
    needed = n_vt_blocks * num_heads * head_dim_padded * block_n
    if cached is not None:
        _VT_WORKSPACES.move_to_end(key)
        buf, cached_spec, cached_view = cached
        if cached_spec == view_spec:
            return cached_view
        if buf.numel() >= needed:
            view = buf[:needed].view(dtype).view(shape)
            _VT_WORKSPACES[key] = (buf, view_spec, view)
            return view
    buf = torch.empty((needed,), dtype=torch.uint8, device=device)
    view = buf.view(dtype).view(shape)
    _VT_WORKSPACES[key] = (buf, view_spec, view)
    if len(_VT_WORKSPACES) > _VT_WORKSPACE_MAX:
        _VT_WORKSPACES.popitem(last=False)
    return view


def _exec_entry(
    entry: tuple | None,
    cache_key: tuple,
    kernel,
    grid: tuple[int, int, int],
    stream_id: int,
    args: tuple,
    launch_kwargs: dict[str, int],
    use_direct: bool,
) -> None:
    if not use_direct:
        kernel[grid](*args, **launch_kwargs)
        return
    if entry is None:
        compiled = kernel[grid](*args, **launch_kwargs)
        launcher = compiled.run
        direct_ok = (
            launcher.global_scratch_size == 0
            and launcher.profile_scratch_size == 0
            and launcher.launch_cooperative_grid is False
            and launcher.launch_pdl is False
        )
        _COMPILE_CACHE[cache_key] = (
            launcher.launch if direct_ok else None,
            compiled.function,
            compiled.packed_metadata,
        )
        if len(_COMPILE_CACHE) > _COMPILE_CACHE_MAX:
            _COMPILE_CACHE.popitem(last=False)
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


@triton.jit
def _safe_v_ratio(v_sc_prev, v_sc_eff):
    # Power-of-2 pre-scaling keeps the denominator in [1e-30, 1e30] so tl.fdiv
    # handles subnormals and extreme scales cleanly without inline ASM.
    v_den = tl.where(v_sc_eff == 0.0, 1.0, v_sc_eff)
    abs_den = tl.abs(v_den)
    v_norm = tl.where(
        abs_den < 1e-30,
        18446744073709551616.0,
        tl.where(abs_den > 1e30, 5.421010862427522e-20, 1.0),
    )
    return tl.fdiv(v_sc_prev * v_norm, v_den * v_norm)


@triton.jit
def _adjust_n_full_for_neg_descale(n_full, q_sc, kd_base, kd_ks, BLOCK_N: tl.constexpr):
    # Phase 0 uses tl.max(qk) * s_qk (valid for s_qk >= 0); overlap this scan
    # with in-flight TMA prefetches and fall back to Phase 1 if any q/k scale < 0.
    if n_full > 0:
        if q_sc < 0.0:
            n_full = 0
        elif kd_ks == 0:
            n_full = tl.where(tl.load(kd_base).to(tl.float32) < 0.0, 0, n_full)
        else:
            n_kblks = n_full if BLOCK_N == 128 else ((n_full + 1) >> 1)
            k_min = tl.full((), 0.0, dtype=tl.float32)
            kb_off = tl.arange(0, 64)
            for kb_base in tl.range(0, n_kblks, 64, num_stages=1):
                kb_idx = kb_base + kb_off
                kv = tl.load(
                    kd_base + kb_idx.to(tl.int64) * kd_ks,
                    mask=kb_idx < n_kblks,
                    other=0.0,
                ).to(tl.float32)
                k_min = tl.minimum(k_min, tl.min(kv, axis=0))
            n_full = tl.where(k_min < 0.0, 0, n_full)
    return n_full


@triton.jit(
    do_not_specialize=(
        "vd_bs",
        "vd_hs",
        "vd_ks",
        "head_dim_actual",
    )
)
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
    head_dim_actual,
    HEAD_DIM: tl.constexpr,
    BLOCK_N: tl.constexpr,
    EVEN_D: tl.constexpr,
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
    abs_v = tl.abs(v_sc)

    # Zero out zero-descale or extreme scale-drop (>1e18x vs earlier max) blocks
    # so the attention kernel keeps sVt as a pure TMA/WGMMA swizzled buffer.
    v_max = abs_v
    if vd_ks != 0 and kv_blk > 0:
        j_off = tl.arange(0, 64)
        for j0 in tl.range(0, kv_blk, 64, num_stages=1):
            j_idx = j0 + j_off
            vj = tl.abs(
                tl.load(
                    vd_base + j_idx * vd_ks,
                    mask=j_idx < kv_blk,
                    other=0.0,
                ).to(tl.float32)
            )
            v_max = tl.maximum(v_max, tl.max(vj, axis=0))
    v_keep = (abs_v > 0.0) & (abs_v * 1e18 >= v_max)

    v_base = v_ptr + (k_bos + k_start).to(tl.int64) * v_s0 + hid.to(tl.int64) * v_s1
    v_ptrs = v_base + n_off[:, None].to(tl.int64) * v_s0 + d_off[None, :]
    n_mask = ((k_start + n_off)[:, None] < k_len) & v_keep
    if EVEN_D:
        v = tl.load(v_ptrs, mask=n_mask, other=0.0, eviction_policy="evict_first")
    else:
        v = tl.load(
            v_ptrs,
            mask=n_mask & ((d_off[None, :] >> 4) < (head_dim_actual >> 4)),
            other=0.0,
            eviction_policy="evict_first",
        )
    vt = tl.trans(v)

    # Compact O(total_k) slot layout: ((k_bos + k_len)//BN + b + 1) - (k_bos//BN + b) >= cdiv(k_len, BN).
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
def _store_empty_tile(
    o_ptr,
    lse_ptr,
    q_bos,
    q_start,
    q_len,
    hid,
    o_s0,
    o_s1,
    total_q,
    head_dim_actual,
    BLOCK_M: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    EVEN_D: tl.constexpr,
    STORE_LSE: tl.constexpr,
    OUT_DTYPE: tl.constexpr,
):
    r_idx = q_start + tl.arange(0, BLOCK_M)
    d_idx = tl.arange(0, HEAD_DIM)
    r_mask = r_idx < q_len
    o_base = (
        o_ptr + (q_bos + r_idx[:, None]).to(tl.int64) * o_s0 + hid.to(tl.int64) * o_s1
    )
    o_mask = (
        r_mask[:, None]
        if EVEN_D
        else r_mask[:, None] & ((d_idx[None, :] >> 4) < (head_dim_actual >> 4))
    )
    tl.store(
        o_base + d_idx[None, :],
        tl.zeros((BLOCK_M, HEAD_DIM), dtype=OUT_DTYPE),
        mask=o_mask,
    )
    if STORE_LSE:
        lse_ptrs = lse_ptr + hid.to(tl.int64) * total_q + q_bos + r_idx
        tl.store(
            lse_ptrs,
            tl.full((BLOCK_M,), float("inf"), dtype=tl.float32),
            mask=r_mask,
        )


@triton.jit(
    do_not_specialize=(
        "qd_bs",
        "qd_hs",
        "qd_qs",
        "kd_bs",
        "kd_hs",
        "kd_ks",
        "vd_bs",
        "vd_hs",
        "vd_ks",
        "total_q",
        "scale_log2e",
        "head_dim_actual",
    )
)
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
    head_dim_actual,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    IS_CAUSAL: tl.constexpr,
    EVEN_D: tl.constexpr,
    STORE_LSE: tl.constexpr,
    SHORT_K_MODE: tl.constexpr,
    HIDE_SUM: tl.constexpr,
    Q_DTYPE: tl.constexpr,
    K_DTYPE: tl.constexpr,
    V_DTYPE: tl.constexpr,
    OUT_DTYPE: tl.constexpr,
):
    # SHORT_K_MODE: 0=all fast, 1=long tiles only (fast),
    # 2=short-K or single-block causal tiles only (precise),
    # 3=all tiles with precise residual PV on k_len<=128 and border blocks.
    PRECISE_P: tl.constexpr = (SHORT_K_MODE == 2) or (SHORT_K_MODE == 3)

    # Grid is (q_tiles, num_heads, batch_size) so ragged batches group uniform
    # sequence lengths into contiguous waves and keep KV heads hot in L2.
    m_raw = tl.program_id(0)
    num_m = tl.num_programs(0)
    q_blk = (num_m - 1 - m_raw) if IS_CAUSAL else m_raw
    hid = tl.program_id(1)
    bid = tl.program_id(2)

    q_bos = tl.load(cu_seqlens_q_ptr + bid).to(tl.int32)
    q_eos = tl.load(cu_seqlens_q_ptr + bid + 1).to(tl.int32)
    q_len = q_eos - q_bos
    q_start = q_blk * BLOCK_M
    if q_start >= q_len:
        return

    k_bos = tl.load(cu_seqlens_k_ptr + bid).to(tl.int32)
    k_eos = tl.load(cu_seqlens_k_ptr + bid + 1).to(tl.int32)
    k_len = k_eos - k_bos

    if IS_CAUSAL:
        q_end_row = tl.minimum(q_len, q_start + BLOCK_M) - 1
        max_col = tl.minimum(k_len, q_end_row + 1 + k_len - q_len)
        n_block_max = tl.cdiv(tl.maximum(0, max_col), BLOCK_N)
        causal_full = tl.maximum(0, (q_start + k_len - q_len + 1) // BLOCK_N)
        n_full_base = tl.maximum(0, tl.minimum(causal_full, k_len // BLOCK_N))
    else:
        n_block_max = tl.cdiv(tl.maximum(0, k_len), BLOCK_N)
        n_full_base = tl.maximum(0, k_len) // BLOCK_N

    is_short_tile = (k_len <= 128) | (IS_CAUSAL & (n_block_max <= 1))
    if SHORT_K_MODE == 1 and is_short_tile:
        return
    if SHORT_K_MODE == 2 and (not is_short_tile):
        return

    if n_block_max == 0:
        _store_empty_tile(
            o_ptr,
            lse_ptr,
            q_bos,
            q_start,
            q_len,
            hid,
            o_s0,
            o_s1,
            total_q,
            head_dim_actual,
            BLOCK_M,
            HEAD_DIM,
            EVEN_D,
            STORE_LSE,
            OUT_DTYPE,
        )
        return

    if PRECISE_P:
        n_full = tl.where(k_len <= 128, 0, n_full_base)
    else:
        n_full = n_full_base

    sQ = tle.gpu.alloc(
        [BLOCK_M, HEAD_DIM], dtype=Q_DTYPE, layout=None, scope=tle.gpu.smem
    )
    sK = tle.gpu.alloc(
        [2, BLOCK_N, HEAD_DIM], dtype=K_DTYPE, layout=None, scope=tle.gpu.smem
    )
    sVt = tle.gpu.alloc(
        [2, HEAD_DIM, BLOCK_N], dtype=V_DTYPE, layout=None, scope=tle.gpu.smem
    )

    bar_q = tle.gpu.alloc_barriers(
        num_barriers=1, arrive_count=1, expect_bytes=BLOCK_M * HEAD_DIM
    )
    bar_k = tle.gpu.alloc_barriers(
        num_barriers=2, arrive_count=1, expect_bytes=BLOCK_N * HEAD_DIM
    )
    bar_v = tle.gpu.alloc_barriers(
        num_barriers=2, arrive_count=1, expect_bytes=HEAD_DIM * BLOCK_N
    )

    vt_bos = (k_bos // BLOCK_N) + bid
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
        barrier=bar_k[0],
    )
    tle.gpu.copy(
        vt_desc,
        sVt.slot(0).reshape([1, 1, HEAD_DIM, BLOCK_N]),
        [1, 1, HEAD_DIM, BLOCK_N],
        [vt_bos, hid, 0, 0],
        barrier=bar_v[0],
    )

    bid64 = bid.to(tl.int64)
    hid64 = hid.to(tl.int64)
    q_sc = tl.load(
        qd_ptr + bid64 * qd_bs + hid64 * qd_hs + (q_start >> 7).to(tl.int64) * qd_qs
    ).to(tl.float32)
    q_sc_log2e = q_sc * scale_log2e
    kd_base = kd_ptr + bid64 * kd_bs + hid64 * kd_hs
    vd_base = vd_ptr + bid64 * vd_bs + hid64 * vd_hs
    n_full = _adjust_n_full_for_neg_descale(n_full, q_sc, kd_base, kd_ks, BLOCK_N)
    tle.gpu.barrier_wait(bar_q[0], phaseIdx=0)

    rowmax = tl.full((BLOCK_M,), float("-inf"), dtype=tl.float32)
    rowsum = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)
    v_sc_prev = tl.full((), 0.0, dtype=tl.float32)
    v_max_abs = tl.full((), 0.0, dtype=tl.float32)

    # Phase 0: unmasked interior KV blocks (s_qk >= 0 guaranteed by scan above).
    for nb in tl.range(0, n_full, num_stages=1):
        cur = nb & 1
        nxt = cur ^ 1
        phase = (nb >> 1) & 1

        tle.gpu.barrier_wait(bar_k[cur], phaseIdx=phase)
        qk = tle.gpu.wgmma(sQ, sK.slot(cur), out_dtype=tl.float32, trans_b=True)
        kv_blk = nb if BLOCK_N == 128 else (nb >> 1)
        kv_blk64 = kv_blk.to(tl.int64)
        k_sc = tl.load(kd_base + kv_blk64 * kd_ks).to(tl.float32)
        v_sc = tl.load(vd_base + kv_blk64 * vd_ks).to(tl.float32)
        # Hide scalar scale-ratio division inside the QK WGMMA latency shadow.
        # Zero and extreme-drop V blocks are already zeroed in transpose_v.
        abs_v = tl.abs(v_sc)
        v_skip = (abs_v == 0.0) | (abs_v * 1e18 < v_max_abs)
        v_sc_eff = tl.where(v_skip, v_sc_prev, v_sc)
        v_ratio = _safe_v_ratio(v_sc_prev, v_sc_eff)
        s_qk = q_sc_log2e * k_sc
        qk = tle.gpu.wgmma_wait(0, qk)
        if nb + 1 < n_block_max:
            tle.gpu.copy(
                k_desc,
                sK.slot(nxt).reshape([BLOCK_N, 1, HEAD_DIM]),
                [BLOCK_N, 1, HEAD_DIM],
                [k_bos + (nb + 1) * BLOCK_N, hid, 0],
                barrier=bar_k[nxt],
            )

        m_new = tl.maximum(rowmax, tl.max(qk, axis=1) * s_qk)
        alpha = tl.math.exp2(rowmax - m_new)
        p = tl.math.exp2(qk * s_qk + (8.0 - m_new)[:, None])
        p_fp8 = p.to(tl.float8e4nv)
        if not HIDE_SUM:
            rowsum = rowsum * alpha + tl.sum(p, axis=1)
        rowmax = m_new
        acc = acc * (alpha * v_ratio)[:, None]
        v_sc_prev = v_sc_eff
        v_max_abs = tl.maximum(v_max_abs, abs_v)

        tle.gpu.barrier_wait(bar_v[cur], phaseIdx=phase)
        acc = tle.gpu.wgmma(
            p_fp8, sVt.slot(cur), acc, out_dtype=tl.float32, trans_b=True
        )
        if HIDE_SUM:
            rowsum = rowsum * alpha + tl.sum(p, axis=1)
        acc = tle.gpu.wgmma_wait(0, acc)
        if nb + 1 < n_block_max:
            tle.gpu.copy(
                vt_desc,
                sVt.slot(nxt).reshape([1, 1, HEAD_DIM, BLOCK_N]),
                [1, 1, HEAD_DIM, BLOCK_N],
                [vt_bos + nb + 1, hid, 0, 0],
                barrier=bar_v[nxt],
            )

    # Phase 1: masked border and tail KV blocks.
    r_idx = q_start + tl.arange(0, BLOCK_M)
    c_base = tl.arange(0, BLOCK_N)
    col_rb = tl.minimum(k_len - 1, r_idx + k_len - q_len)
    for nb in tl.range(n_full, n_block_max, num_stages=1):
        cur = nb & 1
        nxt = cur ^ 1
        phase = (nb >> 1) & 1

        tle.gpu.barrier_wait(bar_k[cur], phaseIdx=phase)
        qk = tle.gpu.wgmma(sQ, sK.slot(cur), out_dtype=tl.float32, trans_b=True)
        kv_blk = nb if BLOCK_N == 128 else (nb >> 1)
        kv_blk64 = kv_blk.to(tl.int64)
        k_sc = tl.load(kd_base + kv_blk64 * kd_ks).to(tl.float32)
        v_sc = tl.load(vd_base + kv_blk64 * vd_ks).to(tl.float32)
        abs_v = tl.abs(v_sc)
        v_skip = (abs_v == 0.0) | (abs_v * 1e18 < v_max_abs)
        v_sc_eff = tl.where(v_skip, v_sc_prev, v_sc)
        v_ratio = _safe_v_ratio(v_sc_prev, v_sc_eff)
        s_qk = q_sc_log2e * k_sc
        qk = tle.gpu.wgmma_wait(0, qk)
        if nb + 1 < n_block_max:
            tle.gpu.copy(
                k_desc,
                sK.slot(nxt).reshape([BLOCK_N, 1, HEAD_DIM]),
                [BLOCK_N, 1, HEAD_DIM],
                [k_bos + (nb + 1) * BLOCK_N, hid, 0],
                barrier=bar_k[nxt],
            )

        c_idx = nb * BLOCK_N + c_base
        valid = (
            c_idx[None, :] <= col_rb[:, None] if IS_CAUSAL else c_idx[None, :] < k_len
        )
        qk_scaled = tl.where(valid, qk * s_qk, float("-inf"))
        m_new = tl.maximum(rowmax, tl.max(qk_scaled, axis=1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.math.exp2(rowmax - m_safe)
        p = tl.math.exp2(qk_scaled + (8.0 - m_safe)[:, None])
        p_fp8 = p.to(tl.float8e4nv)
        if PRECISE_P or (not HIDE_SUM):
            rowsum = rowsum * alpha + tl.sum(p, axis=1)
        rowmax = m_new

        tle.gpu.barrier_wait(bar_v[cur], phaseIdx=phase)
        if PRECISE_P:
            # Accumulate the 1/32 E4M3 P quantization residual in-place with
            # exact power-of-2 scaling so no extra FP32 accumulator is allocated.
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
            if HIDE_SUM:
                rowsum = rowsum * alpha + tl.sum(p, axis=1)
            acc = tle.gpu.wgmma_wait(0, acc)
        v_sc_prev = v_sc_eff
        v_max_abs = tl.maximum(v_max_abs, abs_v)
        if nb + 1 < n_block_max:
            tle.gpu.copy(
                vt_desc,
                sVt.slot(nxt).reshape([1, 1, HEAD_DIM, BLOCK_N]),
                [1, 1, HEAD_DIM, BLOCK_N],
                [vt_bos + nb + 1, hid, 0, 0],
                barrier=bar_v[nxt],
            )

    empty = (rowsum == 0.0) | (rowsum != rowsum)
    inv_rowsum = tl.where(empty, 0.0, tl.fdiv(1.0, rowsum))
    out_val = ((acc * inv_rowsum[:, None]) * v_sc_prev).to(OUT_DTYPE)
    d_idx = tl.arange(0, HEAD_DIM)
    r_mask = r_idx < q_len
    o_base = o_ptr + (q_bos + r_idx[:, None]).to(tl.int64) * o_s0 + hid64 * o_s1
    o_mask = (
        r_mask[:, None]
        if EVEN_D
        else r_mask[:, None] & ((d_idx[None, :] >> 4) < (head_dim_actual >> 4))
    )
    tl.store(o_base + d_idx[None, :], out_val, mask=o_mask)
    if STORE_LSE:
        lse_val = tl.where(
            empty,
            float("inf"),
            (rowmax + tl.math.log2(rowsum) - 8.0) * 0.6931471805599453,
        )
        lse_ptrs = lse_ptr + hid64 * total_q + q_bos + r_idx
        tl.store(lse_ptrs, lse_val, mask=r_mask)


@triton.jit(
    do_not_specialize=(
        "qd_bs",
        "qd_hs",
        "qd_qs",
        "kd_bs",
        "kd_hs",
        "kd_ks",
        "vd_bs",
        "vd_hs",
        "vd_ks",
        "total_q",
        "scale_log2e",
        "head_dim_actual",
    )
)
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
    head_dim_actual,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    IS_CAUSAL: tl.constexpr,
    EVEN_D: tl.constexpr,
    STORE_LSE: tl.constexpr,
    PRECISE_MODE: tl.constexpr,
    Q_DTYPE: tl.constexpr,
    K_DTYPE: tl.constexpr,
    V_DTYPE: tl.constexpr,
    OUT_DTYPE: tl.constexpr,
):
    # Single-launch kernel for short-Q shapes (HD <= 128, any batch size);
    # overlaps vectorized 4x4 SMEM V transpose with QK WGMMA in flight.
    # PRECISE_MODE: 1=runtime short-K/causal-corner, 2=always precise.
    m_raw = tl.program_id(0)
    num_m = tl.num_programs(0)
    q_blk = (num_m - 1 - m_raw) if IS_CAUSAL else m_raw
    hid = tl.program_id(1)
    bid = tl.program_id(2)

    q_bos = tl.load(cu_seqlens_q_ptr + bid).to(tl.int32)
    q_eos = tl.load(cu_seqlens_q_ptr + bid + 1).to(tl.int32)
    q_len = q_eos - q_bos
    q_start = q_blk * BLOCK_M
    if q_start >= q_len:
        return

    k_bos = tl.load(cu_seqlens_k_ptr + bid).to(tl.int32)
    k_eos = tl.load(cu_seqlens_k_ptr + bid + 1).to(tl.int32)
    k_len = k_eos - k_bos

    if IS_CAUSAL:
        q_end_row = tl.minimum(q_len, q_start + BLOCK_M) - 1
        max_col = tl.minimum(k_len, q_end_row + 1 + k_len - q_len)
        n_block_max = tl.cdiv(tl.maximum(0, max_col), BLOCK_N)
        causal_full = tl.maximum(0, (q_start + k_len - q_len + 1) // BLOCK_N)
        n_full_base = tl.maximum(0, tl.minimum(causal_full, k_len // BLOCK_N))
    else:
        n_block_max = tl.cdiv(tl.maximum(0, k_len), BLOCK_N)
        n_full_base = tl.maximum(0, k_len) // BLOCK_N

    if n_block_max == 0:
        _store_empty_tile(
            o_ptr,
            lse_ptr,
            q_bos,
            q_start,
            q_len,
            hid,
            o_s0,
            o_s1,
            total_q,
            head_dim_actual,
            BLOCK_M,
            HEAD_DIM,
            EVEN_D,
            STORE_LSE,
            OUT_DTYPE,
        )
        return

    use_precise = (PRECISE_MODE == 2) or (
        (k_len <= 128) or (IS_CAUSAL and (n_block_max <= 1))
    )
    n_full = 0 if use_precise else n_full_base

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
    bar_k = tle.gpu.alloc_barriers(
        num_barriers=2, arrive_count=1, expect_bytes=BLOCK_N * HEAD_DIM
    )
    bar_v = tle.gpu.alloc_barriers(
        num_barriers=2, arrive_count=1, expect_bytes=BLOCK_N * HEAD_DIM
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
        barrier=bar_k[0],
    )
    tle.gpu.copy(
        v_desc,
        sV.slot(0).reshape([BLOCK_N, 1, HEAD_DIM]),
        [BLOCK_N, 1, HEAD_DIM],
        [k_bos, hid, 0],
        barrier=bar_v[0],
    )

    q_sc = tl.load(qd_ptr + bid * qd_bs + hid * qd_hs + (q_start >> 7) * qd_qs).to(
        tl.float32
    )
    q_sc_log2e = q_sc * scale_log2e
    kd_base = kd_ptr + bid * kd_bs + hid * kd_hs
    vd_base = vd_ptr + bid * vd_bs + hid * vd_hs
    n_full = _adjust_n_full_for_neg_descale(n_full, q_sc, kd_base, kd_ks, BLOCK_N)
    tle.gpu.barrier_wait(bar_q[0], phaseIdx=0)

    rowmax = tl.full((BLOCK_M,), float("-inf"), dtype=tl.float32)
    rowsum = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)
    v_sc_prev = tl.full((), 0.0, dtype=tl.float32)
    v_max_abs = tl.full((), 0.0, dtype=tl.float32)

    # Symmetric 4x4 thread tiling with order=[1, 0] emits coalesced 32-bit SMEM
    # loads and stores after transpose instead of scalar byte stores.
    v_enc: tl.constexpr = tle.gpu.BlockEncoding([4, 4], [8, 4], [4, 1], [1, 0])
    vt_enc: tl.constexpr = tle.gpu.BlockEncoding([4, 4], [4, 8], [1, 4], [1, 0])

    for nb in tl.range(0, n_full, num_stages=1):
        cur = nb & 1
        nxt = cur ^ 1
        phase = (nb >> 1) & 1

        tle.gpu.barrier_wait(bar_k[cur], phaseIdx=phase)
        qk = tle.gpu.wgmma(sQ, sK.slot(cur), out_dtype=tl.float32, trans_b=True)
        kv_blk = nb if BLOCK_N == 128 else (nb >> 1)
        k_sc = tl.load(kd_base + kv_blk * kd_ks).to(tl.float32)
        v_sc = tl.load(vd_base + kv_blk * vd_ks).to(tl.float32)
        abs_v = tl.abs(v_sc)
        v_skip = (abs_v == 0.0) | (abs_v * 1e18 < v_max_abs)
        v_sc_eff = tl.where(v_skip, v_sc_prev, v_sc)
        v_ratio = _safe_v_ratio(v_sc_prev, v_sc_eff)
        v_sc_prev = v_sc_eff
        v_max_abs = tl.maximum(v_max_abs, abs_v)
        # Overlap vectorized 4x4 SMEM V transpose + next V prefetch behind QK WGMMA.
        tle.gpu.barrier_wait(bar_v[cur], phaseIdx=phase)
        if v_skip:
            tl.store(
                tle.gpu.set_layout(tle.gpu.local_ptr(sVt), vt_enc),
                tle.gpu.set_layout(
                    tl.zeros((HEAD_DIM, BLOCK_N), dtype=V_DTYPE), vt_enc
                ),
            )
        else:
            v_reg = tl.load(tle.gpu.set_layout(tle.gpu.local_ptr(sV.slot(cur)), v_enc))
            vt_reg = tle.gpu.set_layout(tl.trans(v_reg), vt_enc)
            tl.store(tle.gpu.set_layout(tle.gpu.local_ptr(sVt), vt_enc), vt_reg)
        if nb + 1 < n_block_max:
            tle.gpu.copy(
                v_desc,
                sV.slot(nxt).reshape([BLOCK_N, 1, HEAD_DIM]),
                [BLOCK_N, 1, HEAD_DIM],
                [k_bos + (nb + 1) * BLOCK_N, hid, 0],
                barrier=bar_v[nxt],
            )

        qk = tle.gpu.wgmma_wait(0, qk)
        if nb + 1 < n_block_max:
            tle.gpu.copy(
                k_desc,
                sK.slot(nxt).reshape([BLOCK_N, 1, HEAD_DIM]),
                [BLOCK_N, 1, HEAD_DIM],
                [k_bos + (nb + 1) * BLOCK_N, hid, 0],
                barrier=bar_k[nxt],
            )

        s_qk = q_sc_log2e * k_sc
        m_new = tl.maximum(rowmax, tl.max(qk, axis=1) * s_qk)
        alpha = tl.math.exp2(rowmax - m_new)
        p = tl.math.exp2(qk * s_qk + (8.0 - m_new)[:, None])
        p_fp8 = p.to(tl.float8e4nv)
        rowsum = rowsum * alpha + tl.sum(p, axis=1)
        rowmax = m_new
        acc = acc * (alpha * v_ratio)[:, None]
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

        tle.gpu.barrier_wait(bar_k[cur], phaseIdx=phase)
        qk = tle.gpu.wgmma(sQ, sK.slot(cur), out_dtype=tl.float32, trans_b=True)
        kv_blk = nb if BLOCK_N == 128 else (nb >> 1)
        k_sc = tl.load(kd_base + kv_blk * kd_ks).to(tl.float32)
        v_sc = tl.load(vd_base + kv_blk * vd_ks).to(tl.float32)
        abs_v = tl.abs(v_sc)
        v_skip = (abs_v == 0.0) | (abs_v * 1e18 < v_max_abs)
        v_sc_eff = tl.where(v_skip, v_sc_prev, v_sc)
        v_ratio = _safe_v_ratio(v_sc_prev, v_sc_eff)
        v_sc_prev = v_sc_eff
        v_max_abs = tl.maximum(v_max_abs, abs_v)
        qk = tle.gpu.wgmma_wait(0, qk)
        if nb + 1 < n_block_max:
            tle.gpu.copy(
                k_desc,
                sK.slot(nxt).reshape([BLOCK_N, 1, HEAD_DIM]),
                [BLOCK_N, 1, HEAD_DIM],
                [k_bos + (nb + 1) * BLOCK_N, hid, 0],
                barrier=bar_k[nxt],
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
        # Quantize the 1/32 residual before loading V from SMEM so the FP32 P
        # tile dies prior to the V transpose registers and avoids spills.
        p_res = ((p - p_fp8.to(tl.float32)) * 32.0).to(tl.float8e4nv)

        tle.gpu.barrier_wait(bar_v[cur], phaseIdx=phase)
        if v_skip:
            tl.store(
                tle.gpu.set_layout(tle.gpu.local_ptr(sVt), vt_enc),
                tle.gpu.set_layout(
                    tl.zeros((HEAD_DIM, BLOCK_N), dtype=V_DTYPE), vt_enc
                ),
            )
        else:
            v_reg = tl.load(tle.gpu.set_layout(tle.gpu.local_ptr(sV.slot(cur)), v_enc))
            # Mask out-of-range V rows before transpose so NaN/Inf in padded or
            # neighbor-sequence tails cannot leak via 0.0 * NaN in WGMMA.
            v_valid = (nb * BLOCK_N + c_base)[:, None] < k_len
            v_reg = tl.where(
                v_valid, v_reg, tl.zeros((BLOCK_N, HEAD_DIM), dtype=V_DTYPE)
            )
            vt_reg = tle.gpu.set_layout(tl.trans(v_reg), vt_enc)
            tl.store(tle.gpu.set_layout(tle.gpu.local_ptr(sVt), vt_enc), vt_reg)
        tl.debug_barrier()
        if nb + 1 < n_block_max:
            tle.gpu.copy(
                v_desc,
                sV.slot(nxt).reshape([BLOCK_N, 1, HEAD_DIM]),
                [BLOCK_N, 1, HEAD_DIM],
                [k_bos + (nb + 1) * BLOCK_N, hid, 0],
                barrier=bar_v[nxt],
            )

        if use_precise:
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

    empty = (rowsum == 0.0) | (rowsum != rowsum)
    inv_rowsum = tl.where(empty, 0.0, tl.fdiv(1.0, rowsum))
    out_val = ((acc * inv_rowsum[:, None]) * v_sc_prev).to(OUT_DTYPE)
    d_idx = tl.arange(0, HEAD_DIM)
    r_mask = r_idx < q_len
    o_base = (
        o_ptr + (q_bos + r_idx[:, None]).to(tl.int64) * o_s0 + hid.to(tl.int64) * o_s1
    )
    o_mask = (
        r_mask[:, None]
        if EVEN_D
        else r_mask[:, None] & ((d_idx[None, :] >> 4) < (head_dim_actual >> 4))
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
    scheduler_metadata: object,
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
    if (
        max_seqlen_q <= 0
        or max_seqlen_k <= 0
        or ((max_seqlen_q | max_seqlen_k) >> 31) != 0
    ):
        return None
    q_shape = q.shape
    k_shape = k.shape
    if len(q_shape) != 3 or len(k_shape) != 3 or k_shape != v.shape:
        return None
    q_dtype = q.dtype
    if q_dtype not in _FP8_DTYPES or k.dtype is not q_dtype or v.dtype is not q_dtype:
        return None
    dev_idx = q.get_device()
    if dev_idx < 0 or k.get_device() != dev_idx or v.get_device() != dev_idx:
        return None
    if _CURRENT_DEVICE() != dev_idx:
        with torch.cuda.device(dev_idx):
            return _try_hopper_w8a8_fp8(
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

    hopper_ok = _HOPPER_DEVICE_OK.get(dev_idx)
    if hopper_ok is None:
        hopper_ok = _check_hopper_device(dev_idx, q.device)
    if not hopper_ok:
        return None

    total_q, num_heads, head_size = q_shape
    total_k = k_shape[0]
    if (
        total_q <= 0
        or total_k <= 0
        or (((total_q + 256) | (total_k + 256)) >> 31) != 0
        or num_heads <= 0
        or num_heads != k_shape[1]
        or head_size != k_shape[2]
        or head_size < 16
        or head_size > 256
        or (head_size & 15) != 0
    ):
        return None

    q_s0, q_s1, q_s2 = q.stride()
    k_s0, k_s1, k_s2 = k.stride()
    v_s0, v_s1, v_s2 = v.stride()
    q_ptr = q.data_ptr()
    k_ptr = k.data_ptr()
    v_ptr = v.data_ptr()
    if (
        ((q_ptr | k_ptr | q_s0 | q_s1 | k_s0 | k_s1) & 15) != 0
        or q_s2 != 1
        or k_s2 != 1
        or v_s2 != 1
        or q_s0 <= 0
        or q_s1 <= 0
        or k_s0 <= 0
        or k_s1 <= 0
        or ((q_s0 | q_s1 | k_s0 | k_s1 | v_s0 | v_s1) >> 31) != 0
    ):
        return None

    if softmax_scale is None:
        scale_log2e = _INV_SQRT_LOG2E[head_size]
    else:
        scale = float(softmax_scale)
        if not math.isfinite(scale) or scale < 0.0:
            return None
        scale_log2e = scale * _LOG2E

    cu_q_shape = cu_seqlens_q.shape
    if (
        len(cu_q_shape) != 1
        or cu_seqlens_q.dtype is not torch.int32
        or cu_seqlens_q.get_device() != dev_idx
        or cu_seqlens_q.stride(0) != 1
    ):
        return None
    batch_size = cu_q_shape[0] - 1
    if (
        batch_size <= 0
        or (batch_size >> 31) != 0
        or cu_seqlens_k.shape != cu_q_shape
        or cu_seqlens_k.dtype is not torch.int32
        or cu_seqlens_k.get_device() != dev_idx
        or cu_seqlens_k.stride(0) != 1
    ):
        return None

    if out is not None:
        o_ptr = out.data_ptr()
        o_s0, o_s1, o_s2 = out.stride()
        if (
            out.shape != q_shape
            or out.get_device() != dev_idx
            or out.dtype not in _HIGH_PRECISION_DTYPES
            or o_s2 != 1
            or o_s0 <= 0
            or o_s1 <= 0
            or o_ptr == q_ptr
            or o_ptr == k_ptr
            or o_ptr == v_ptr
            or ((o_s0 | o_s1) >> 31) != 0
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
        is_causal, is_local, win_left, win_right = (
            _generic_w8a8._normalize_varlen_window(
                max_seqlen_q, max_seqlen_k, None, causal, window_size[0], window_size[1]
            )
        )
        if (
            is_local
            or win_left >= 0
            or (win_right >= 0 and not (is_causal and win_right == 0))
        ):
            return None

    if (
        head_size == 64
        and max_seqlen_q > 512
        and _needs_dense_d64_splitkv(
            q,
            k,
            v,
            out,
            batch_size,
            num_heads,
            max_seqlen_q,
            max_seqlen_k,
            return_softmax_lse,
        )
    ):
        return None

    q_nblocks = (max_seqlen_q + 127) >> 7
    k_nblocks = (max_seqlen_k + 127) >> 7
    q_desc_shape = (batch_size, num_heads, q_nblocks)
    k_desc_shape = (batch_size, num_heads, k_nblocks)
    if (
        q_descale is not None
        and q_descale.dtype is torch.float32
        and q_descale.shape == q_desc_shape
        and q_descale.get_device() == dev_idx
    ):
        qd = q_descale
    else:
        qd = _generic_w8a8._normalize_dense_descale(
            q_descale, batch_size, num_heads, q_nblocks, q.device, "q_descale"
        )
    if (
        k_descale is not None
        and k_descale.dtype is torch.float32
        and k_descale.shape == k_desc_shape
        and k_descale.get_device() == dev_idx
    ):
        kd = k_descale
    else:
        kd = _generic_w8a8._normalize_dense_descale(
            k_descale, batch_size, num_heads, k_nblocks, q.device, "k_descale"
        )
    if (
        v_descale is not None
        and v_descale.dtype is torch.float32
        and v_descale.shape == k_desc_shape
        and v_descale.get_device() == dev_idx
    ):
        vd = v_descale
    else:
        vd = _generic_w8a8._normalize_dense_descale(
            v_descale, batch_size, num_heads, k_nblocks, q.device, "v_descale"
        )

    qd_bs, qd_hs, qd_qs = qd.stride()
    kd_bs, kd_hs, kd_ks = kd.stride()
    vd_bs, vd_hs, vd_ks = vd.stride()
    b1 = batch_size - 1
    h1 = num_heads - 1
    q1 = q_nblocks - 1
    k1 = k_nblocks - 1
    if (
        (
            qd_bs
            | qd_hs
            | qd_qs
            | kd_bs
            | kd_hs
            | kd_ks
            | vd_bs
            | vd_hs
            | vd_ks
            | (b1 * qd_bs + h1 * qd_hs + q1 * qd_qs)
            | (b1 * kd_bs + h1 * kd_hs + k1 * kd_ks)
            | (b1 * vd_bs + h1 * vd_hs + k1 * vd_ks)
        )
        >> 31
    ) != 0:
        return None

    if not _TMA_ALLOC_READY:
        ensure_tma_allocator()
        _TMA_ALLOC_READY = True
    if out is None:
        out = torch.empty(q_shape, dtype=torch.bfloat16, device=q.device)
        o_ptr = out.data_ptr()
        o_s0, o_s1, _ = out.stride()
        if ((o_s0 | o_s1) >> 31) != 0:
            return None

    cu_q_ptr = cu_seqlens_q.data_ptr()
    cu_k_ptr = cu_seqlens_k.data_ptr()
    if return_softmax_lse:
        lse = torch.empty((num_heads, total_q), dtype=torch.float32, device=q.device)
        lse_ptr = lse.data_ptr()
    else:
        lse = cu_seqlens_q
        lse_ptr = cu_q_ptr

    hd_pad = 64 if head_size <= 64 else (128 if head_size <= 128 else 256)
    even_d = hd_pad == head_size
    block_m = 64

    tl_q_dtype = _TORCH_TO_TL_DTYPE[q_dtype]
    tl_out_dtype = _TORCH_TO_TL_DTYPE[out.dtype]

    stream_id = _GET_CURRENT_STREAM(dev_idx)
    q_tiles = (max_seqlen_q + 63) >> 6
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
    o_spec = _spec_2(o_s0, o_s1)

    # Single-launch direct path avoids separate V-transpose launch and workspace
    # traffic whenever Q is short and HD <= 128 (zero register spills, overlapped
    # 4x4 SMEM V transpose). HD == 256 uses spill-free 2-launch notrans.
    v_tma_ok = ((v_ptr | v_s0 | v_s1) & 15) == 0 and v_s0 > 0 and v_s1 > 0
    if v_tma_ok and max_seqlen_q <= 512 and hd_pad <= 128:
        block_n = 128
        precise_mode = 2 if max_seqlen_k <= 128 else 1
        q_desc = _NEW_TD(TensorDescriptor)
        q_desc.base = q
        q_desc.shape = [total_q, num_heads, head_size]
        q_desc.strides = [q_s0, q_s1, 1]
        q_desc.block_shape = _BLK_Q[hd_pad]
        q_desc.padding = "zero"
        k_desc = _NEW_TD(TensorDescriptor)
        k_desc.base = k
        k_desc.shape = [total_k, num_heads, head_size]
        k_desc.strides = [k_s0, k_s1, 1]
        k_desc.block_shape = _BLK_K[(128, hd_pad)]
        k_desc.padding = "zero"
        v_desc = _NEW_TD(TensorDescriptor)
        v_desc.base = v
        v_desc.shape = [total_k, num_heads, head_size]
        v_desc.strides = [v_s0, v_s1, 1]
        v_desc.block_shape = _BLK_K[(128, hd_pad)]
        v_desc.padding = "zero"
        cache_key = (
            1,
            dev_idx,
            hd_pad,
            even_d,
            128,
            is_causal,
            return_softmax_lse,
            precise_mode,
            q_dtype,
            out.dtype,
            o_spec,
        )
        entry = _COMPILE_CACHE.get(cache_key) if ptrs_aligned else None
        if entry is not None and entry[0] is not None:
            entry[0](
                q_tiles,
                num_heads,
                batch_size,
                stream_id,
                entry[1],
                False,
                False,
                None,
                None,
                entry[2],
                None,
                None,
                None,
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
                head_size,
                hd_pad,
                block_m,
                block_n,
                is_causal,
                even_d,
                return_softmax_lse,
                precise_mode,
                tl_q_dtype,
                tl_q_dtype,
                tl_q_dtype,
                tl_out_dtype,
            )
            return (out, lse) if return_softmax_lse else out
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
            head_size,
            hd_pad,
            block_m,
            block_n,
            is_causal,
            even_d,
            return_softmax_lse,
            precise_mode,
            tl_q_dtype,
            tl_q_dtype,
            tl_q_dtype,
            tl_out_dtype,
        )
        _exec_entry(
            entry,
            cache_key,
            _flash_attn_w8a8_hopper_direct_kernel,
            (q_tiles, num_heads, batch_size),
            stream_id,
            args,
            _LAUNCH_KW_4,
            ptrs_aligned,
        )
        return (out, lse) if return_softmax_lse else out

    # Two-launch path: transpose V once into tightly packed [n_vt, H, HD_pad, BN]
    # so the attention kernel reads V_T directly via TMA with peak CTA/SM occupancy.
    # For HD == 256, BN=64 halves SMEM to unlock 2 CTAs/SM (single wave on ragged
    # short KV and 2x occupancy on long KV) with zero register spills; short KV
    # uses single-pass mode=3 to avoid a third launch, while long KV hides rowsum
    # behind PV WGMMA (HIDE_SUM=True).
    block_n = 64 if hd_pad == 256 else 128
    hide_sum = hd_pad == 256 and max_seqlen_k >= 1024
    max_n_blocks = (max_seqlen_k + block_n - 1) // block_n
    n_vt_blocks = (total_k // block_n) + batch_size
    if (n_vt_blocks >> 31) != 0:
        return None
    vt_buf = _get_vt_workspace(
        n_vt_blocks, num_heads, hd_pad, block_n, q_dtype, dev_idx, q.device, stream_id
    )
    vt_s0, vt_s1, vt_s2, _ = vt_buf.stride()
    if ((vt_s0 | vt_s1 | vt_s2) >> 31) != 0:
        return None

    v_direct = no_hooks and ((v_ptr | vt_buf.data_ptr() | cu_k_ptr | vd_ptr) & 15) == 0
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
        head_size,
        hd_pad,
        block_n,
        even_d,
    )
    tv_key = (
        0,
        dev_idx,
        hd_pad,
        even_d,
        block_n,
        q_dtype,
        _spec_5(v_s0, v_s1, vt_s0, vt_s1, vt_s2),
    )

    # Pre-build TMA descriptors and cache lookups before launching transpose_v so
    # attention submits immediately behind transpose_v with minimal host gap.
    q_desc = _fast_tensor_descriptor(
        q, [total_q, num_heads, head_size], [q_s0, q_s1, 1], _BLK_Q[hd_pad]
    )
    k_desc = _fast_tensor_descriptor(
        k, [total_k, num_heads, head_size], [k_s0, k_s1, 1], _BLK_K[(block_n, hd_pad)]
    )
    vt_desc = _fast_tensor_descriptor(
        vt_buf,
        [n_vt_blocks, num_heads, hd_pad, block_n],
        [vt_s0, vt_s1, vt_s2, 1],
        _BLK_VT[(hd_pad, block_n)],
    )
    attn_grid = (q_tiles, num_heads, batch_size)

    if max_seqlen_k <= 128 or (hd_pad == 256 and max_seqlen_k < 1024):
        modes = (3,)
    else:
        modes = (1, 2)

    tv_entry = _COMPILE_CACHE.get(tv_key) if v_direct else None
    attn_launches = []
    for short_k_mode in modes:
        launch_kw = (
            _LAUNCH_KW_4_168
            if (hd_pad == 128 and short_k_mode in (0, 1))
            else _LAUNCH_KW_4
        )
        mode_hide_sum = hide_sum and short_k_mode in (0, 1)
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
            head_size,
            hd_pad,
            block_m,
            block_n,
            is_causal,
            even_d,
            return_softmax_lse,
            short_k_mode,
            mode_hide_sum,
            tl_q_dtype,
            tl_q_dtype,
            tl_q_dtype,
            tl_out_dtype,
        )
        attn_key = (
            2,
            dev_idx,
            hd_pad,
            even_d,
            block_n,
            is_causal,
            return_softmax_lse,
            short_k_mode,
            mode_hide_sum,
            q_dtype,
            out.dtype,
            o_spec,
        )
        attn_entry = _COMPILE_CACHE.get(attn_key) if ptrs_aligned else None
        attn_launches.append((attn_entry, attn_key, attn_args, launch_kw))

    _exec_entry(
        tv_entry,
        tv_key,
        _transpose_v_varlen_kernel,
        tv_grid,
        stream_id,
        tv_args,
        _LAUNCH_KW_4,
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
            ptrs_aligned,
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
    # Dummy FA3 arguments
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
    """Compute block-scaled FP8 FlashAttention on NVIDIA Hopper using FlagTree TLE."""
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
