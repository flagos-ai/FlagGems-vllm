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

"""Pure FlagTree CommonIR TLE decode and spec-decode W8A8 INT8 FA2 kernels for MetaX C550."""

import functools
from typing import Optional

import torch
import triton
import triton.language as tl

try:
    import triton.experimental.tle.language as tle
except ImportError:  # pragma: no cover - non-FlagTree Triton builds
    tle = None

from flaggems_vllm.runtime.backend._metax.ops.flash_attention import int8_tle_common
from flaggems_vllm.runtime.backend._metax.ops.flash_attention.int8_tle_common import (
    LOG2E,
    SAFE_1X_PV_VSCALE_LIMIT,
    alloc_workspace_views,
    cpasync_scenario,
    fast_launch_allowed,
    get_num_sms,
    has_metax_iglp,
    make_qt_copy_layout,
    make_swizzled_shared_layout,
    make_v_lds_i8,
)
from flaggems_vllm.utils import libentry

_LOG2E = tl.constexpr(LOG2E)
_LN2 = tl.constexpr(0.6931471805599453)
_SAFE_1X_VSCALE = tl.constexpr(SAFE_1X_PV_VSCALE_LIMIT)
_FAST_KERNEL_CACHE_MAX = 512
_FAST_KERNEL_CACHE: dict[tuple[object, ...], tuple[object, object, object]] = {}
_PAGE_LOG2_MAP = {16: 4, 32: 5, 64: 6}

try:
    _GET_RAW_STREAM = torch._C._cuda_getCurrentRawStream
except AttributeError:
    _GET_RAW_STREAM = None

_FLAG_WRITE_LSE = 1
_FLAG_WIN_L, _FLAG_WIN_R, _FLAG_CAP, _FLAG_ALIBI, _FLAG_PAGED = 8, 16, 32, 64, 128

_DEC_KW = {
    "": {"num_warps": 4, "num_stages": 1, "pipeline": "cpasync", "scenario": ""},
    "noaddropt": {
        "num_warps": 4,
        "num_stages": 1,
        "pipeline": "cpasync",
        "scenario": "noaddropt",
    },
}
_SK_KW = {"num_warps": 1, "num_stages": 1}
_MRG_KW = {1: {"num_warps": 1, "num_stages": 1}, 2: {"num_warps": 2, "num_stages": 1}}


@functools.lru_cache(maxsize=1)
def _get_decode_tle_layouts() -> tuple[tuple[object, ...], tuple[object, ...]]:
    """Lazily construct and cache MetaX CommonIR TLE layouts for BM=16 and BM=32."""
    k_sh = make_swizzled_shared_layout(16, 2, 8)
    p_sh = make_swizzled_shared_layout(16, 2, 4)
    pv_4x1 = tle.gpu.metax.MmaEncoding((2, 0), (4, 1), (1, 1, 16))
    v_lds = make_v_lds_i8(128, 4, 1)
    lay16 = (
        tle.gpu.metax.MmaEncoding((2, 0), (4, 1), (1, 1, 16)),
        pv_4x1,
        make_qt_copy_layout(128, 16, 4, 1),
        k_sh,
        p_sh,
        v_lds,
    )
    lay32 = (
        tle.gpu.metax.MmaEncoding((2, 0), (2, 2), (1, 1, 16)),
        pv_4x1,
        make_qt_copy_layout(128, 32, 2, 2),
        k_sh,
        p_sh,
        v_lds,
    )
    return lay16, lay32


def _fast_max_el(tensor: torch.Tensor, st: tuple[int, ...]) -> int:
    sh = tensor.shape
    if 0 in sh:
        return 0
    total = 1
    for dim_n, dim_s in zip(sh, st):
        total += (dim_n - 1) * dim_s
    return total


def _fast_launch(
    kernel: object,
    cache_key: tuple[object, ...],
    gx: int,
    gy: int,
    gz: int,
    stream: int,
    args: tuple[object, ...],
    kwargs: dict[str, object],
    allow_fast: bool,
) -> None:
    """Invoke cached CompiledKernel.run directly; cold-compile and cache on miss."""
    if allow_fast:
        cached = _FAST_KERNEL_CACHE.get(cache_key)
        if cached is not None:
            run_fn, func, meta = cached
            run_fn(gx, gy, gz, stream, func, meta, None, None, None, *args)
            return
    grid = (gx, gy, gz) if gz > 1 else (gx, gy)
    if not allow_fast:
        kernel[grid](*args, **kwargs)
        return
    try:
        fn = kernel.fn
    except AttributeError:
        kernel[grid](*args, **kwargs)
        return
    ck = fn[grid](*args, **kwargs)
    try:
        entry = (ck.run, ck.function, ck.packed_metadata)
    except AttributeError:
        return
    if len(_FAST_KERNEL_CACHE) >= _FAST_KERNEL_CACHE_MAX:
        _FAST_KERNEL_CACHE.clear()
    _FAST_KERNEL_CACHE[cache_key] = entry


# ---------------------------------------------------------------------------
# Kernel 1: Ultra-Low-Latency Packed Single-Key Kernel (max_seqlen_k == 1)
# ---------------------------------------------------------------------------


@triton.jit
def _single_key_step(
    Q,
    K,
    V,
    OUT,
    LSE,
    TABLE,
    QS,
    KS,
    VS,
    batch,
    kv_head,
    q_start,
    k_start,
    has_k,
    TOTAL_Q,
    GROUP,
    FLAGS,
    CAP,
    SCALE,
    sq0,
    sq1,
    sk_tok,
    sk_h,
    sk_pg,
    sv_tok,
    sv_h,
    sv_pg,
    so0,
    so1,
    sqs0,
    sqs1,
    sks0,
    sks1,
    svs0,
    svs1,
    stbl,
    GROUP_POW2: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    """Exact single-key (or empty-KV) output copy + optional FP32 LSE."""
    dims = tl.arange(0, HEAD_DIM)
    g_idx = tl.arange(0, GROUP_POW2)
    g_mask = g_idx < GROUP
    q_heads = kv_head * GROUP + g_idx

    if (FLAGS & 128) != 0:
        page = tl.load(TABLE + batch.to(tl.int64) * stbl, has_k, 0).to(tl.int64)
        v_base = page * sv_pg
        k_base = page * sk_pg
    else:
        v_base = k_start.to(tl.int64) * sv_tok
        k_base = k_start.to(tl.int64) * sk_tok

    val = tl.load(V + v_base + kv_head.to(tl.int64) * sv_h + dims, has_k, 0)
    v_sc = tl.load(VS + batch.to(tl.int64) * svs0 + kv_head * svs1, has_k, 0.0)
    res = tl.where(has_k, val.to(tl.float32) * v_sc, 0.0)
    out_row = q_start.to(tl.int64) * so0
    tl.store(
        OUT + out_row + q_heads[:, None].to(tl.int64) * so1 + dims[None, :],
        tl.broadcast_to(res[None, :], (GROUP_POW2, HEAD_DIM)).to(OUT.dtype.element_ty),
        mask=g_mask[:, None],
    )
    if (FLAGS & 1) != 0:
        key = tl.load(K + k_base + kv_head.to(tl.int64) * sk_h + dims, has_k, 0)
        q_row = q_start.to(tl.int64) * sq0
        q_vec = tl.load(
            Q + q_row + q_heads[:, None].to(tl.int64) * sq1 + dims[None, :],
            mask=g_mask[:, None] & has_k,
            other=0,
        )
        q_sc = tl.load(
            QS + batch.to(tl.int64) * sqs0 + q_heads * sqs1,
            mask=g_mask & has_k,
            other=0.0,
        )
        k_sc = tl.load(KS + batch.to(tl.int64) * sks0 + kv_head * sks1, has_k, 0.0)
        dot_s = tl.sum(q_vec.to(tl.int32) * key[None, :].to(tl.int32), axis=1).to(
            tl.float32
        )
        score = dot_s * (q_sc * k_sc * SCALE)
        if (FLAGS & 32) != 0:
            score = CAP * (2.0 / (1.0 + tl.exp(2.0 * (-score / CAP))) - 1.0)
        lse_val = tl.where(has_k, score, float("inf"))
        tl.store(LSE + q_heads.to(tl.int64) * TOTAL_Q + q_start, lse_val, mask=g_mask)


@libentry()
@triton.jit(
    do_not_specialize=[
        "B",
        "TOTAL_Q",
        "GROUP",
        "FLAGS",
        "CAP",
        "SCALE",
        "sq0",
        "sq1",
        "sk_tok",
        "sk_h",
        "sk_pg",
        "sv_tok",
        "sv_h",
        "sv_pg",
        "so0",
        "so1",
        "sqs0",
        "sqs1",
        "sks0",
        "sks1",
        "svs0",
        "svs1",
        "stbl",
    ]
)
def int8_decode_single_key_packed_kernel(
    Q,
    K,
    V,
    OUT,
    LSE,
    CUQ,
    KMETA,
    TABLE,
    QS,
    KS,
    VS,
    B,
    TOTAL_Q,
    GROUP,
    FLAGS,
    CAP,
    SCALE,
    sq0,
    sq1,
    sk_tok,
    sk_h,
    sk_pg,
    sv_tok,
    sv_h,
    sv_pg,
    so0,
    so1,
    sqs0,
    sqs1,
    sks0,
    sks1,
    svs0,
    svs1,
    stbl,
    GROUP_POW2: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    """Pack 4 single-key decode requests per 1-warp CTA."""
    pack_id = tl.program_id(0)
    kv_head = tl.program_id(1)
    is_paged = (FLAGS & 128) != 0
    for local_i in tl.static_range(4):
        batch = pack_id * 4 + local_i
        if batch < B:
            q_start = tl.load(CUQ + batch)
            q_end = tl.load(CUQ + batch + 1)
            if q_start < q_end:
                if is_paged:
                    k_start = 0
                    nk = tl.load(KMETA + batch)
                else:
                    k_start = tl.load(KMETA + batch)
                    nk = tl.load(KMETA + batch + 1) - k_start
                _single_key_step(
                    Q,
                    K,
                    V,
                    OUT,
                    LSE,
                    TABLE,
                    QS,
                    KS,
                    VS,
                    batch,
                    kv_head,
                    q_start,
                    k_start,
                    nk > 0,
                    TOTAL_Q,
                    GROUP,
                    FLAGS,
                    CAP,
                    SCALE,
                    sq0,
                    sq1,
                    sk_tok,
                    sk_h,
                    sk_pg,
                    sv_tok,
                    sv_h,
                    sv_pg,
                    so0,
                    so1,
                    sqs0,
                    sqs1,
                    sks0,
                    sks1,
                    svs0,
                    svs1,
                    stbl,
                    GROUP_POW2,
                    HEAD_DIM,
                )


# ---------------------------------------------------------------------------
# Shared Inline Score/Mask, Indexing, V-LDS & Epilogue Helpers
# ---------------------------------------------------------------------------


@triton.jit
def _apply_mods_runtime(scores, slope, m, n, valid, nk, nq, FLAGS, WIN_L, WIN_R, CAP):
    """Apply runtime softcap, ALiBi, and sliding-window masks when HAS_MODS is True."""
    if (FLAGS & 32) != 0:
        scores = CAP * (2.0 / (1.0 + tl.exp(2.0 * (-scores / CAP))) - 1.0)
    if (FLAGS & 64) != 0:
        pos = m + (nk - nq)
        scores = scores - slope[None, :] * tl.abs(pos[None, :] - n[:, None]).to(
            tl.float32
        )
    if (FLAGS & 96) != 0:
        scores = scores * _LOG2E
    scores = tl.where(valid[:, None], scores, -float("inf"))
    if (FLAGS & 24) != 0:
        pos_w = m + (nk - nq)
        w_ok = tl.broadcast_to(valid[:, None], scores.shape)
        if (FLAGS & 8) != 0:
            w_ok = w_ok & (n[:, None] >= pos_w[None, :] - WIN_L)
        if (FLAGS & 16) != 0:
            w_ok = w_ok & (n[:, None] <= pos_w[None, :] + WIN_R)
        scores = tl.where(w_ok, scores, -float("inf"))
    return scores


@triton.jit
def _apply_scores_mask(
    qk,
    qs_eff,
    ks,
    slope,
    m,
    n,
    nk,
    nq,
    page_idx,
    q_tile_start,
    FLAGS,
    WIN_L,
    WIN_R,
    CAP,
    HAS_CAUSAL: tl.constexpr,
    HAS_MODS: tl.constexpr,
    KV_BCAST: tl.constexpr,
):
    """Apply scaling, optional softcap/alibi, and length/causal/window masks."""
    if KV_BCAST:
        scores = qk.to(tl.float32) * qs_eff[None, :]
    else:
        scores = qk.to(tl.float32) * (qs_eff * ks)[None, :]
    valid = n < nk
    if HAS_MODS:
        scores = _apply_mods_runtime(
            scores, slope, m, n, valid, nk, nq, FLAGS, WIN_L, WIN_R, CAP
        )
    else:
        scores = tl.where(valid[:, None], scores, -float("inf"))
    if HAS_CAUSAL:
        if page_idx * 64 + 64 > nk - nq + q_tile_start + 1:
            scores = tl.where(
                n[:, None] <= (m[None, :] + nk - nq), scores, -float("inf")
            )
    return scores


@triton.jit
def _narrow_range(
    seg_begin,
    seg_end,
    q_tile_start,
    nq,
    nk,
    q_per_tile,
    FLAGS,
    WIN_L,
    WIN_R,
    HAS_CAUSAL: tl.constexpr,
    HAS_MODS: tl.constexpr,
):
    """Clamp active 64-token page range using causal and sliding-window bounds."""
    if HAS_CAUSAL:
        max_k = tl.minimum(nk, nk - nq + tl.minimum(q_tile_start + q_per_tile, nq))
        seg_end = tl.minimum(seg_end, tl.cdiv(tl.maximum(max_k, 0), 64))
    if HAS_MODS:
        if (FLAGS & 8) != 0:
            lo_k = tl.maximum(0, nk - nq + q_tile_start - WIN_L)
            seg_begin = tl.maximum(seg_begin, lo_k // 64)
        if (FLAGS & 16) != 0:
            q_hi = tl.minimum(q_tile_start + q_per_tile, nq) - 1
            hi_k = tl.minimum(nk, nk - nq + q_hi + WIN_R + 1)
            seg_end = tl.minimum(seg_end, tl.cdiv(tl.maximum(hi_k, 0), 64))
    return seg_begin, tl.maximum(seg_begin, seg_end)


@triton.jit
def _kv_row_offsets(
    tbl_base,
    k_start,
    n,
    valid,
    sk_tok,
    sk_pg,
    sv_tok,
    sv_pg,
    PAGE_RT,
    PAGE_LOG2: tl.constexpr,
    SAME_KV: tl.constexpr,
    I32_KV: tl.constexpr,
):
    """Compute per-token row offsets in K and V caches (PAGE_LOG2 == -2 -> contiguous)."""
    if PAGE_LOG2 >= -1:
        if PAGE_LOG2 >= 0:
            pg = tl.load(tbl_base + (n >> PAGE_LOG2), mask=valid, other=0)
            rem = n & ((1 << PAGE_LOG2) - 1)
        else:
            pg = tl.load(tbl_base + n // PAGE_RT, mask=valid, other=0)
            rem = n % PAGE_RT
        pg_i = pg if I32_KV else pg.to(tl.int64)
        k_row = pg_i * sk_pg + rem * sk_tok
        v_row = k_row if SAME_KV else (pg_i * sv_pg + rem * sv_tok)
    else:
        k_pos = (k_start + n) if I32_KV else (k_start + n).to(tl.int64)
        k_row = k_pos * sk_tok
        v_row = k_row if SAME_KV else (k_pos * sv_tok)
    return k_row, v_row


@triton.jit
def _load_v_lds(v_sm, V_LDS: tl.constexpr, PV_OP_A: tl.constexpr):
    """Load V tile via MetaX 128-bit V_LDS_I8 register-permute layout."""
    return tle.gpu.set_layout(
        tle.gpu.set_layout(v_sm.load(), V_LDS)
        .reshape(64, 4, 16, 2)
        .permute(3, 1, 2, 0)
        .reshape(128, 64),
        PV_OP_A,
    )


@triton.jit
def _hi_prec_pv_add(
    acc0,
    acc1,
    probs,
    inv_ps,
    q_hi,
    eff_scale,
    p_sm,
    v_sm0,
    v_sm1,
    BM: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    PV_MMA: tl.constexpr,
    V_LDS: tl.constexpr,
):
    """Reload V from SMEM and add residual 7-bit INT8 PV dot (14-bit accuracy)."""
    PV_OP_A: tl.constexpr = tle.gpu.metax.DotOperandEncoding(0, PV_MMA)
    PV_OP_B: tl.constexpr = tle.gpu.metax.DotOperandEncoding(1, PV_MMA)
    rem_p = probs * inv_ps[None, :] - q_hi.to(tl.float32)
    q_lo = tl.minimum(tl.maximum(tl.floor(rem_p * 127.0 + 0.5), -127.0), 127.0).to(
        tl.int8
    )
    tle.gpu.metax.barrier_shared()
    p_sm.store(tl.trans(q_lo))
    tle.gpu.metax.barrier_shared()
    pt_lo = tle.gpu.set_layout(tl.trans(p_sm.load()), PV_OP_B)
    lo_sc = eff_scale[None, :] * (1.0 / 127.0)
    vt0_lo = _load_v_lds(v_sm0, V_LDS, PV_OP_A)
    acc0 = (
        acc0
        + tle.gpu.set_layout(
            tl.dot(vt0_lo, pt_lo, tl.zeros((128, BM), tl.int32), out_dtype=tl.int32),
            PV_MMA,
        ).to(tl.float32)
        * lo_sc
    )
    if HEAD_DIM == 256:
        vt1_lo = _load_v_lds(v_sm1, V_LDS, PV_OP_A)
        acc1 = (
            acc1
            + tle.gpu.set_layout(
                tl.dot(
                    vt1_lo, pt_lo, tl.zeros((128, BM), tl.int32), out_dtype=tl.int32
                ),
                PV_MMA,
            ).to(tl.float32)
            * lo_sc
        )
    return acc0, acc1


@triton.jit
def _decode_body_3cta(
    K,
    V,
    KS,
    VS,
    TABLE,
    PlanFlags,
    qt0,
    qt1,
    qs_scaled,
    slope,
    m,
    batch,
    kv_head,
    k_start,
    nq,
    nk,
    seg_begin,
    seg_end,
    q_tile_start,
    sk_tok,
    sk_h,
    sk_pg,
    sv_tok,
    sv_h,
    sv_pg,
    sks0,
    sks1,
    sks2,
    svs0,
    svs1,
    svs2,
    stbl,
    PAGE_RT,
    FLAGS,
    WIN_L,
    WIN_R,
    CAP,
    HEAD_DIM: tl.constexpr,
    BM: tl.constexpr,
    PAGE_LOG2: tl.constexpr,
    SAME_KV: tl.constexpr,
    I32_KV: tl.constexpr,
    KV_BCAST: tl.constexpr,
    USE_IGLP: tl.constexpr,
    HAS_CAUSAL: tl.constexpr,
    HAS_MODS: tl.constexpr,
    GUARD_MODE: tl.constexpr,
    QK_MMA: tl.constexpr,
    PV_MMA: tl.constexpr,
    K_SHARED: tl.constexpr,
    P_SHARED: tl.constexpr,
    V_LDS: tl.constexpr,
):
    """16 KB (D=128) or 18 KB K/V-aliased (D=256) pure CommonIR TLE loop; zero spills.

    GUARD_MODE: 0 = 1x PV with PlanFlags guard, 1 = 2x PV fallback, 2 = inline 2x guard.
    """
    d128 = tl.arange(0, 128)
    tokens = tl.arange(0, 64)
    QK_OP_A: tl.constexpr = tle.gpu.metax.DotOperandEncoding(0, QK_MMA)
    PV_OP_A: tl.constexpr = tle.gpu.metax.DotOperandEncoding(0, PV_MMA)
    PV_OP_B: tl.constexpr = tle.gpu.metax.DotOperandEncoding(1, PV_MMA)

    acc0 = tle.gpu.set_layout(tl.zeros((128, BM), tl.float32), PV_MMA)
    acc1 = tle.gpu.set_layout(tl.zeros((128, BM), tl.float32), PV_MMA)
    den_acc = tle.gpu.set_layout(tl.zeros((64, BM), tl.float32), QK_MMA)
    rmax = tl.full((BM,), -float("inf"), tl.float32)

    tbl_base = TABLE + batch.to(tl.int64) * stbl if PAGE_LOG2 >= -1 else TABLE
    k_head_ptr = K + kv_head.to(tl.int64) * sk_h
    v_head_ptr = V + kv_head.to(tl.int64) * sv_h
    ks_base = KS + batch.to(tl.int64) * sks0 + kv_head * sks1
    vs_base = VS + batch.to(tl.int64) * svs0 + kv_head * svs1
    has_seg = seg_begin < seg_end
    qs_eff = (
        qs_scaled * tl.load(ks_base, mask=has_seg, other=0.0) if KV_BCAST else qs_scaled
    )
    vs_const = tl.load(vs_base, mask=has_seg, other=0.0) if KV_BCAST else 0.0

    need_hi = (
        has_seg & (~(tl.abs(vs_const) <= _SAFE_1X_VSCALE))
        if (GUARD_MODE == 0 and KV_BCAST)
        else tl.full((), False, tl.int1)
    )
    eff_end = tl.where(need_hi, seg_begin, seg_end)

    for page_idx in range(seg_begin, eff_end):
        k_sm0 = tle.gpu.alloc((64, 128), tl.int8, layout=K_SHARED)
        if HEAD_DIM == 256:
            k_sm1 = tle.gpu.alloc((64, 128), tl.int8, layout=K_SHARED)
        else:
            v_sm0 = tle.gpu.alloc((64, 128), tl.int8, layout=K_SHARED)

        n = page_idx * 64 + tokens
        valid = n < nk
        k_row, v_row = _kv_row_offsets(
            tbl_base,
            k_start,
            n,
            valid,
            sk_tok,
            sk_pg,
            sv_tok,
            sv_pg,
            PAGE_RT,
            PAGE_LOG2,
            SAME_KV,
            I32_KV,
        )

        tle.gpu.copy(
            k_head_ptr + k_row[:, None] + d128[None, :],
            k_sm0,
            (64, 128),
            mask=valid[:, None],
            is_async=True,
        )
        tle.gpu.async_commit_group()
        if HEAD_DIM == 256:
            tle.gpu.copy(
                k_head_ptr + k_row[:, None] + 128 + d128[None, :],
                k_sm1,
                (64, 128),
                mask=valid[:, None],
                is_async=True,
            )
            tle.gpu.async_commit_group()
        else:
            tle.gpu.copy(
                v_head_ptr + v_row[:, None] + d128[None, :],
                v_sm0,
                (64, 128),
                mask=valid[:, None],
                is_async=True,
            )
            tle.gpu.async_commit_group()

        tle.gpu.async_wait_group(1)
        tle.gpu.metax.barrier()
        qk = tle.gpu.set_layout(
            tl.dot(
                tle.gpu.set_layout(k_sm0.load(), QK_OP_A),
                qt0,
                tl.zeros((64, BM), tl.int32),
                out_dtype=tl.int32,
            ),
            QK_MMA,
        )
        if HEAD_DIM == 256:
            tle.gpu.async_wait_group(0)
            tle.gpu.metax.barrier()
            qk = tle.gpu.set_layout(
                tl.dot(
                    tle.gpu.set_layout(k_sm1.load(), QK_OP_A),
                    qt1,
                    qk,
                    out_dtype=tl.int32,
                ),
                QK_MMA,
            )
            tle.gpu.metax.barrier_shared()
            v_sm0 = tle.gpu.alloc((64, 128), tl.int8, layout=K_SHARED)
            v_sm1 = tle.gpu.alloc((64, 128), tl.int8, layout=K_SHARED)
            tle.gpu.copy(
                v_head_ptr + v_row[:, None] + d128[None, :],
                v_sm0,
                (64, 128),
                mask=valid[:, None],
                is_async=True,
            )
            tle.gpu.async_commit_group()
            tle.gpu.copy(
                v_head_ptr + v_row[:, None] + 128 + d128[None, :],
                v_sm1,
                (64, 128),
                mask=valid[:, None],
                is_async=True,
            )
            tle.gpu.async_commit_group()
        else:
            v_sm1 = v_sm0

        ks = 1.0 if KV_BCAST else tl.load(ks_base + (page_idx >> 1) * sks2)
        scores = _apply_scores_mask(
            qk,
            qs_eff,
            ks,
            slope,
            m,
            n,
            nk,
            nq,
            page_idx,
            q_tile_start,
            FLAGS,
            WIN_L,
            WIN_R,
            CAP,
            HAS_CAUSAL,
            HAS_MODS,
            KV_BCAST,
        )
        pmax = tl.max(scores, axis=0)
        nmax = tl.maximum(rmax, pmax)
        safe = tl.where(nmax == -float("inf"), 0.0, nmax)
        probs = tl.exp2(scores - safe[None, :])
        alpha = tl.exp2(rmax - safe)
        den_acc = den_acc * alpha[None, :] + probs
        rmax = nmax
        pscale = tl.maximum(tl.max(probs, axis=0) * (1.0 / 127.0), 1e-30)
        inv_ps = 1.0 / pscale
        q_hi = tl.minimum(probs * inv_ps[None, :] + 0.5, 127.0).to(tl.int8)
        vs = vs_const if KV_BCAST else tl.load(vs_base + (page_idx >> 1) * svs2)
        if GUARD_MODE == 0 and (not KV_BCAST):
            need_hi = need_hi | (~(tl.abs(vs) <= _SAFE_1X_VSCALE))
        eff_scale = pscale if KV_BCAST else (pscale * vs)

        if HEAD_DIM == 128:
            tle.gpu.metax.barrier_shared()
        p_sm = tle.gpu.alloc((BM, 64), tl.int8, layout=P_SHARED)
        p_sm.store(tl.trans(q_hi))
        tle.gpu.async_wait_group(1 if HEAD_DIM == 256 else 0)
        tle.gpu.metax.barrier_shared()
        pt = tle.gpu.set_layout(tl.trans(p_sm.load()), PV_OP_B)
        vt0 = _load_v_lds(v_sm0, V_LDS, PV_OP_A)
        if USE_IGLP and GUARD_MODE != 1:
            tle.gpu.metax.iglp(0)
        acc0 = (
            acc0 * alpha[None, :]
            + tle.gpu.set_layout(
                tl.dot(vt0, pt, tl.zeros((128, BM), tl.int32), out_dtype=tl.int32),
                PV_MMA,
            ).to(tl.float32)
            * eff_scale[None, :]
        )
        if HEAD_DIM == 256:
            tle.gpu.async_wait_group(0)
            tle.gpu.metax.barrier()
            vt1 = _load_v_lds(v_sm1, V_LDS, PV_OP_A)
            if USE_IGLP and GUARD_MODE != 1:
                tle.gpu.metax.iglp(0)
            acc1 = (
                acc1 * alpha[None, :]
                + tle.gpu.set_layout(
                    tl.dot(vt1, pt, tl.zeros((128, BM), tl.int32), out_dtype=tl.int32),
                    PV_MMA,
                ).to(tl.float32)
                * eff_scale[None, :]
            )
        if GUARD_MODE == 2:
            if ~(tl.abs(vs) <= _SAFE_1X_VSCALE):
                acc0, acc1 = _hi_prec_pv_add(
                    acc0,
                    acc1,
                    probs,
                    inv_ps,
                    q_hi,
                    eff_scale,
                    p_sm,
                    v_sm0,
                    v_sm1,
                    BM,
                    HEAD_DIM,
                    PV_MMA,
                    V_LDS,
                )
        elif GUARD_MODE == 1:
            acc0, acc1 = _hi_prec_pv_add(
                acc0,
                acc1,
                probs,
                inv_ps,
                q_hi,
                eff_scale,
                p_sm,
                v_sm0,
                v_sm1,
                BM,
                HEAD_DIM,
                PV_MMA,
                V_LDS,
            )
        tle.gpu.metax.barrier_shared()

    if GUARD_MODE == 0:
        if need_hi:
            tl.store(PlanFlags + 1, 1)
    if KV_BCAST:
        acc0 = acc0 * vs_const
        if HEAD_DIM == 256:
            acc1 = acc1 * vs_const
    return acc0, acc1, rmax, tl.sum(den_acc, axis=0)


# ---------------------------------------------------------------------------
# Kernel 2: Zero-Plan Fixed-Split Pure-TLE Decode & Spec-Decode Kernel
# ---------------------------------------------------------------------------


@libentry()
@triton.jit(
    do_not_specialize=[
        "B",
        "TOTAL_Q",
        "S",
        "GROUP_QT",
        "FLAGS",
        "SCALE",
        "sqs0",
        "sqs1",
        "sks0",
        "sks1",
        "sks2",
        "svs0",
        "svs1",
        "svs2",
        "stbl",
        "salibi",
        "PAGE_RT",
        "WIN_L",
        "WIN_R",
        "CAP",
    ]
)
def int8_tle_decode_kernel(
    Q,
    K,
    V,
    OUT,
    LSE,
    CUQ,
    KMETA,
    TABLE,
    QS,
    KS,
    VS,
    ALIBI,
    PlanFlags,
    Partial,
    SplitStats,
    B,
    TOTAL_Q,
    S,
    GROUP_QT,
    FLAGS,
    SCALE,
    sq0,
    sq1,
    sk_tok,
    sk_h,
    sk_pg,
    sv_tok,
    sv_h,
    sv_pg,
    so0,
    so1,
    sqs0,
    sqs1,
    sks0,
    sks1,
    sks2,
    svs0,
    svs1,
    svs2,
    stbl,
    salibi,
    PAGE_RT,
    WIN_L,
    WIN_R,
    CAP,
    GROUP: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BM: tl.constexpr,
    SINGLE_QT: tl.constexpr,
    PAGE_LOG2: tl.constexpr,
    SAME_KV: tl.constexpr,
    I32_KV: tl.constexpr,
    KV_BCAST: tl.constexpr,
    USE_IGLP: tl.constexpr,
    HAS_CAUSAL: tl.constexpr,
    HAS_MODS: tl.constexpr,
    HAS_SPLIT: tl.constexpr,
    GUARD_MODE: tl.constexpr,
    QK_MMA: tl.constexpr,
    PV_MMA: tl.constexpr,
    QT_COPY: tl.constexpr,
    K_SHARED: tl.constexpr,
    P_SHARED: tl.constexpr,
    V_LDS: tl.constexpr,
):
    """Zero-plan fixed-split pure-TLE decode kernel with direct S==1 fast epilogue."""
    if GUARD_MODE == 1:
        if tl.load(PlanFlags + 1) == 0:
            return

    QK_OP_B: tl.constexpr = tle.gpu.metax.DotOperandEncoding(1, QK_MMA)
    unit_id = tl.program_id(0)
    batch = tl.program_id(1)
    split_id = tl.program_id(2)
    if SINGLE_QT:
        kv_head = unit_id
        q_tile_start = 0
        q_per_tile = (GROUP_QT >> 8) & 255
    else:
        q_per_tile = (GROUP_QT >> 8) & 255
        q_tiles = GROUP_QT >> 16
        kv_head = unit_id // q_tiles
        q_tile_start = (unit_id % q_tiles) * q_per_tile

    q_start = tl.load(CUQ + batch)
    nq = tl.load(CUQ + batch + 1) - q_start
    if q_tile_start >= nq:
        return

    if PAGE_LOG2 >= -1:
        k_start = 0
        nk = tl.maximum(tl.load(KMETA + batch), 0)
    else:
        k_start = tl.load(KMETA + batch)
        nk = tl.maximum(tl.load(KMETA + batch + 1) - k_start, 0)

    pages = tl.cdiv(nk, 64)
    eff_s = tl.minimum(S, pages) if HAS_SPLIT else 1
    if nk == 0:
        if HAS_SPLIT and split_id > 0:
            return
    elif HAS_SPLIT and split_id >= eff_s:
        return

    d128 = tl.arange(0, 128)
    rows = tl.arange(0, BM)
    m = q_tile_start + rows // GROUP
    h = kv_head * GROUP + (rows % GROUP)
    row_valid = m < nq

    if nk == 0:
        out_col = (q_start + m).to(tl.int64) * so0 + h.to(tl.int64) * so1
        z0 = tl.zeros((128, BM), dtype=OUT.dtype.element_ty)
        tl.store(OUT + out_col[None, :] + d128[:, None], z0, mask=row_valid[None, :])
        if HEAD_DIM == 256:
            tl.store(
                OUT + out_col[None, :] + 128 + d128[:, None],
                z0,
                mask=row_valid[None, :],
            )
        if (FLAGS & 1) != 0:
            inf_v = tl.full((BM,), float("inf"), tl.float32)
            tl.store(
                LSE + h.to(tl.int64) * TOTAL_Q + (q_start + m), inf_v, mask=row_valid
            )
        return

    if HAS_SPLIT:
        seg_begin_raw = (pages * split_id) // eff_s
        seg_end_raw = (pages * (split_id + 1)) // eff_s
    else:
        seg_begin_raw = 0
        seg_end_raw = pages
    seg_begin, seg_end = _narrow_range(
        seg_begin_raw,
        seg_end_raw,
        q_tile_start,
        nq,
        nk,
        q_per_tile,
        FLAGS,
        WIN_L,
        WIN_R,
        HAS_CAUSAL,
        HAS_MODS,
    )

    sm = tl.where(row_valid, m, q_tile_start)
    sh = tl.where(row_valid, h, kv_head * GROUP)
    q_row_off = (q_start + sm).to(tl.int64) * sq0 + sh.to(tl.int64) * sq1
    qt0 = tle.gpu.set_layout(
        tl.load(tle.gpu.set_layout(Q + q_row_off[None, :] + d128[:, None], QT_COPY)),
        QK_OP_B,
    )
    qt1 = (
        tle.gpu.set_layout(
            tl.load(
                tle.gpu.set_layout(
                    Q + q_row_off[None, :] + 128 + d128[:, None], QT_COPY
                )
            ),
            QK_OP_B,
        )
        if HEAD_DIM == 256
        else qt0
    )
    qs = tl.load(
        QS + batch.to(tl.int64) * sqs0 + sh * sqs1,
        mask=row_valid,
        other=0.0,
    )
    if HAS_MODS:
        qs_scaled = tl.where((FLAGS & 96) != 0, qs * SCALE, qs * (SCALE * _LOG2E))
        if (FLAGS & 64) != 0:
            slope = tl.load(
                ALIBI + batch.to(tl.int64) * salibi + sh,
                mask=row_valid,
                other=0.0,
            )
        else:
            slope = tl.zeros((BM,), tl.float32)
    else:
        qs_scaled = qs * (SCALE * _LOG2E)
        slope = tl.zeros((BM,), tl.float32)

    acc0, acc1, rmax, rden = _decode_body_3cta(
        K,
        V,
        KS,
        VS,
        TABLE,
        PlanFlags,
        qt0,
        qt1,
        qs_scaled,
        slope,
        m,
        batch,
        kv_head,
        k_start,
        nq,
        nk,
        seg_begin,
        seg_end,
        q_tile_start,
        sk_tok,
        sk_h,
        sk_pg,
        sv_tok,
        sv_h,
        sv_pg,
        sks0,
        sks1,
        sks2,
        svs0,
        svs1,
        svs2,
        stbl,
        PAGE_RT,
        FLAGS,
        WIN_L,
        WIN_R,
        CAP,
        HEAD_DIM,
        BM,
        PAGE_LOG2,
        SAME_KV,
        I32_KV,
        KV_BCAST,
        USE_IGLP,
        HAS_CAUSAL,
        HAS_MODS,
        GUARD_MODE,
        QK_MMA,
        PV_MMA,
        K_SHARED,
        P_SHARED,
        V_LDS,
    )

    e_rows = tl.arange(0, BM)
    e_m = q_tile_start + e_rows // GROUP
    e_valid = e_m < nq
    if (not HAS_SPLIT) or (eff_s == 1):
        e_h = kv_head * GROUP + (e_rows % GROUP)
        inv_den = 1.0 / tl.where(rden > 0.0, rden, 1.0)
        out_col = (q_start + e_m).to(tl.int64) * so0 + e_h.to(tl.int64) * so1
        out0 = (
            (acc0 * inv_den[None, :])
            .to(OUT.dtype.element_ty)
            .reshape(2, 4, 16, BM)
            .permute(1, 2, 0, 3)
            .reshape(128, BM)
        )
        tl.store(OUT + out_col[None, :] + d128[:, None], out0, mask=e_valid[None, :])
        if HEAD_DIM == 256:
            out1 = (
                (acc1 * inv_den[None, :])
                .to(OUT.dtype.element_ty)
                .reshape(2, 4, 16, BM)
                .permute(1, 2, 0, 3)
                .reshape(128, BM)
            )
            tl.store(
                OUT + out_col[None, :] + 128 + d128[:, None],
                out1,
                mask=e_valid[None, :],
            )
        if (FLAGS & 1) != 0:
            lse_val = tl.where(rden > 0.0, rmax * _LN2 + tl.log(rden), float("inf"))
            tl.store(
                LSE + e_h.to(tl.int64) * TOTAL_Q + (q_start + e_m),
                lse_val,
                mask=e_valid,
            )
    else:
        g_slot = (
            tl.program_id(0).to(tl.int64) * B.to(tl.int64)
            + tl.program_id(1).to(tl.int64)
        ) * S.to(tl.int64) + tl.program_id(2).to(tl.int64)
        p_base = (g_slot * BM + e_rows[None, :]) * HEAD_DIM
        p0 = acc0.reshape(2, 4, 16, BM).permute(1, 2, 0, 3).reshape(128, BM)
        tl.store(Partial + p_base + d128[:, None], p0, mask=e_valid[None, :])
        if HEAD_DIM == 256:
            p1 = acc1.reshape(2, 4, 16, BM).permute(1, 2, 0, 3).reshape(128, BM)
            tl.store(Partial + p_base + 128 + d128[:, None], p1, mask=e_valid[None, :])
        st_base = g_slot * 2 * BM + e_rows
        tl.store(SplitStats + st_base, rmax, mask=e_valid)
        tl.store(SplitStats + st_base + BM, rden, mask=e_valid)


# ---------------------------------------------------------------------------
# Kernel 3: Zero-Spill Vectorized 2D Fixed-Split Merge Kernel
# ---------------------------------------------------------------------------


@libentry()
@triton.jit(
    do_not_specialize=[
        "B",
        "GRID_B",
        "TOTAL_Q",
        "S",
        "NUM_HEADS",
        "GROUP_QT",
        "FLAGS",
    ]
)
def merge_int8_decode_split_kernel(
    Partial,
    SplitStats,
    CUQ,
    KMETA,
    OUT,
    LSE,
    B,
    GRID_B,
    TOTAL_Q,
    S,
    NUM_HEADS,
    GROUP_QT,
    FLAGS,
    so0,
    so1,
    HEAD_DIM: tl.constexpr,
    BM: tl.constexpr,
    DTILE: tl.constexpr,
    P_BLK: tl.constexpr,
):
    """Vectorized 2D split-KV merge (skips single-split and empty rows directly)."""
    b0 = tl.program_id(0)
    task = tl.program_id(1)
    d_chunks: tl.constexpr = HEAD_DIM // DTILE
    d_idx = task % d_chunks
    row_task = task // d_chunks
    head = row_task % NUM_HEADS
    q_local = row_task // NUM_HEADS

    group = GROUP_QT & 255
    q_per_tile = (GROUP_QT >> 8) & 255
    q_tiles = GROUP_QT >> 16
    is_paged = (FLAGS & 128) != 0
    write_lse = (FLAGS & 1) != 0

    kv_head = head // group
    g_local = head % group
    q_tile = q_local // q_per_tile
    unit_id = kv_head * q_tiles + q_tile
    m_row = (q_local % q_per_tile) * group + g_local
    d_offs = d_idx * DTILE + tl.arange(0, DTILE)
    p_offs = tl.arange(0, P_BLK)

    batch = b0
    while batch < B:
        if is_paged:
            nk = tl.maximum(tl.load(KMETA + batch), 0)
        else:
            nk = tl.maximum(tl.load(KMETA + batch + 1) - tl.load(KMETA + batch), 0)
        eff_s = tl.minimum(S, tl.cdiv(nk, 64))
        if eff_s > 1:
            q_start = tl.load(CUQ + batch)
            nq = tl.load(CUQ + batch + 1) - q_start
            if q_local < nq:
                g_base = (
                    unit_id.to(tl.int64) * B.to(tl.int64) + batch.to(tl.int64)
                ) * S.to(tl.int64)
                m_acc = tl.full((), -float("inf"), tl.float32)
                d_acc = tl.zeros((), tl.float32)
                o_acc = tl.zeros((DTILE,), tl.float32)
                for s_base in range(0, eff_s, P_BLK):
                    s_idx = s_base + p_offs
                    s_mask = s_idx < eff_s
                    g_slots = g_base + s_idx.to(tl.int64)
                    st_base = g_slots * 2 * BM + m_row
                    sm = tl.load(SplitStats + st_base, mask=s_mask, other=-float("inf"))
                    sd = tl.load(SplitStats + st_base + BM, mask=s_mask, other=0.0)
                    s_act = s_mask & (sd > 0.0)
                    sm = tl.where(s_act, sm, -float("inf"))
                    cmax = tl.max(sm, axis=0)
                    nmax = tl.maximum(m_acc, cmax)
                    safe = tl.where(nmax == -float("inf"), 0.0, nmax)
                    a_old = tl.where(m_acc == -float("inf"), 0.0, tl.exp2(m_acc - safe))
                    a_vec = tl.where(s_act, tl.exp2(sm - safe), 0.0)
                    p_ptrs = (
                        Partial
                        + (g_slots[:, None] * BM + m_row) * HEAD_DIM
                        + d_offs[None, :]
                    )
                    pv = tl.load(p_ptrs, mask=s_act[:, None], other=0.0)
                    o_acc = o_acc * a_old + tl.sum(pv * a_vec[:, None], axis=0)
                    d_acc = d_acc * a_old + tl.sum(sd * a_vec, axis=0)
                    m_acc = nmax
                inv_d = 1.0 / tl.where(d_acc > 0.0, d_acc, 1.0)
                out_row = (q_start + q_local).to(tl.int64) * so0 + head.to(
                    tl.int64
                ) * so1
                tl.store(
                    OUT + out_row + d_offs, (o_acc * inv_d).to(OUT.dtype.element_ty)
                )
                if write_lse and d_idx == 0:
                    lse_v = tl.where(
                        d_acc > 0.0, m_acc * _LN2 + tl.log(d_acc), float("inf")
                    )
                    tl.store(
                        LSE + head.to(tl.int64) * TOTAL_Q + (q_start + q_local), lse_v
                    )
        batch += GRID_B


# ---------------------------------------------------------------------------
# Host Dispatch & Shape Planner (Zero Host Sync, CUDA Graph Safe)
# ---------------------------------------------------------------------------


@functools.lru_cache(maxsize=512)
def _build_shape_plan(
    num_sms: int,
    batch: int,
    num_heads: int,
    num_heads_k: int,
    head_dim: int,
    max_seqlen_q: int,
    max_seqlen_k: int,
    num_splits: int,
) -> Optional[tuple[object, ...]]:
    group = num_heads // num_heads_k
    folded = max_seqlen_q * group
    if folded <= 16:
        bm, q_per_tile, q_tiles = 16, max_seqlen_q, 1
    elif (
        head_dim == 256 and batch * num_heads_k <= 8 and group <= 16 and 16 % group == 0
    ):
        q_per_tile = 16 // group
        bm, q_tiles = 16, triton.cdiv(max_seqlen_q, q_per_tile)
    elif folded <= 32:
        bm, q_per_tile, q_tiles = 32, max_seqlen_q, 1
    elif group <= 32 and 32 % group == 0:
        q_per_tile = 32 // group
        bm, q_tiles = 32, triton.cdiv(max_seqlen_q, q_per_tile)
    elif group <= 16 and 16 % group == 0:
        q_per_tile = 16 // group
        bm, q_tiles = 16, triton.cdiv(max_seqlen_q, q_per_tile)
    else:
        return None

    num_units = num_heads_k * q_tiles
    group_qt = group | (q_per_tile << 8) | (q_tiles << 16)
    # Inline 2x PV guard eliminates the 2nd decode kernel launch on D=256 BM=16
    # (1-wave 2 CTAs/AP, zero spills) and short-KV D=128 shapes; D=128 medium/long
    # shapes and D=256 BM=32 use d1/d2 to preserve 4 CTAs/AP and zero spills.
    if head_dim == 256:
        inline_guard = bm == 16
    else:
        inline_guard = (max_seqlen_k <= 64) or (
            max_seqlen_k <= 1024
            and (
                batch * num_units <= 64
                or (max_seqlen_q >= 2 and batch * num_units <= 128)
            )
        )
    max_pages = max(1, triton.cdiv(max_seqlen_k, 64))
    if num_splits == 1 or max_pages <= 1:
        splits = 1
    elif head_dim == 256:
        if num_units * batch >= 72:
            splits = 1
        else:
            split_cap = 64 if q_tiles > 1 else 104
            splits = min(
                split_cap, max_pages, max(1, (2 * num_sms) // (num_units * batch))
            )
    elif inline_guard:
        splits = min(104, max_pages, max(1, (2 * num_sms) // (num_units * batch)))
    else:
        wave_ctas = (4 if bm == 16 else 3) * num_sms
        splits = min(156, max_pages, max(1, wave_ctas // (num_units * batch)))

    total_slots = num_units * batch * splits
    if splits > 1:
        ws_specs: tuple[tuple[tuple[int, ...], torch.dtype], ...] = (
            ((4,), torch.int32),
            ((total_slots, bm, head_dim), torch.float32),
            ((total_slots, 2, bm), torch.float32),
        )
    elif not inline_guard:
        ws_specs = (((4,), torch.int32),)
    else:
        ws_specs = ()

    total_out_rows = batch * max_seqlen_q * num_heads
    if total_out_rows <= 64:
        dtile, p_blk, merge_warps = 32, 32, 2
    else:
        dtile, p_blk, merge_warps = head_dim, 4, 1
    tasks_per_batch = max_seqlen_q * num_heads * (head_dim // dtile)
    grid_b = min(batch, max(1, 2048 // max(1, tasks_per_batch)))
    return (
        bm,
        q_tiles == 1,
        group_qt,
        num_units,
        inline_guard,
        splits,
        ws_specs,
        dtile,
        p_blk,
        merge_warps,
        tasks_per_batch,
        grid_b,
    )


def _align_bits(tensors: tuple[torch.Tensor, ...]) -> int:
    bits = 0
    for idx, t in enumerate(tensors):
        if (t.data_ptr() & 15) == 0:
            bits |= 1 << idx
    return bits


def _i64_bits(values: tuple[int, ...]) -> int:
    bits = 0
    for idx, val in enumerate(values):
        if val > 0x7FFFFFFF or val < -0x80000000:
            bits |= 1 << idx
    return bits


def _kv_bounds_and_scenario(
    q: torch.Tensor,
    q_s: tuple[int, ...],
    k: torch.Tensor,
    k_s: tuple[int, ...],
    v: torch.Tensor,
    v_s: tuple[int, ...],
    out: torch.Tensor,
    o_s: tuple[int, ...],
    lse_real: Optional[torch.Tensor],
    tbl_real: Optional[torch.Tensor],
) -> tuple[bool, str]:
    if (
        k.is_contiguous()
        and v.is_contiguous()
        and q.is_contiguous()
        and out.is_contiguous()
        and k.numel() < 0x80000000
        and v.numel() < 0x80000000
        and q.numel() < 0x80000000
        and out.numel() < 0x40000000
        and (
            lse_real is None
            or (lse_real.is_contiguous() and lse_real.numel() < 0x40000000)
        )
        and (
            tbl_real is None
            or (tbl_real.is_contiguous() and tbl_real.numel() < 0x40000000)
        )
    ):
        return True, ""
    k_max = _fast_max_el(k, k_s)
    v_max = _fast_max_el(v, v_s)
    q_max = _fast_max_el(q, q_s)
    o_max = _fast_max_el(out, o_s)
    if k_max < 0 or v_max < 0 or q_max < 0 or o_max < 0:
        sc = cpasync_scenario(k, v, q, out, lse_real, tbl_real, base="")
        return sc == "", sc
    i32_kv = k_max < (1 << 31) and v_max < (1 << 31)
    if k_max > (1 << 32) or v_max > (1 << 32) or q_max > (1 << 32) or o_max > (1 << 31):
        return i32_kv, "noaddropt"
    if lse_real is not None and _fast_max_el(lse_real, lse_real.stride()) > (1 << 30):
        return i32_kv, "noaddropt"
    if tbl_real is not None and _fast_max_el(tbl_real, tbl_real.stride()) > (1 << 30):
        return i32_kv, "noaddropt"
    return i32_kv, ""


def launch_int8_tle_decode(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    lse: Optional[torch.Tensor],
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: Optional[torch.Tensor],
    seqused_k: Optional[torch.Tensor],
    block_table: Optional[torch.Tensor],
    q_descale: torch.Tensor,
    k_descale: torch.Tensor,
    v_descale: torch.Tensor,
    alibi_slopes: Optional[torch.Tensor],
    batch: int,
    total_q: int,
    num_heads: int,
    num_heads_k: int,
    head_dim: int,
    max_seqlen_q: int,
    max_seqlen_k: int,
    softmax_scale: float,
    causal: bool,
    window_left: int,
    window_right: int,
    softcap: float,
    return_softmax_lse: bool,
    num_splits: int,
) -> bool:
    """Launch MetaX C550 pure-TLE W8A8 INT8 decode / speculative-decode kernels."""
    if (
        head_dim not in (128, 256)
        or max_seqlen_q <= 0
        or max_seqlen_q > 16
        or batch <= 0
        or batch > 4096
        or total_q <= 0
        or not int8_tle_common.has_metax_commonir_tle()
    ):
        return False

    group = num_heads // num_heads_k
    dev_idx = q.get_device()
    if dev_idx < 0:
        dev_idx = torch.cuda.current_device()
    num_sms = get_num_sms(dev_idx)
    paged = block_table is not None
    kmeta = seqused_k if paged else cu_seqlens_k
    tbl_arg = block_table if paged else cu_seqlens_q
    lse_arg = lse if return_softmax_lse else q_descale
    allow_fast = fast_launch_allowed()
    stream = (
        _GET_RAW_STREAM(dev_idx)
        if _GET_RAW_STREAM is not None
        else torch.cuda.current_stream(dev_idx).cuda_stream
    )

    q_s, k_s, v_s, o_s = q.stride(), k.stride(), v.stride(), out.stride()
    sq0, sq1 = q_s[0], q_s[1]
    sk_tok, sk_h, sk_pg = k_s[-3], k_s[-2], k_s[0] if paged else 0
    sv_tok, sv_h, sv_pg = v_s[-3], v_s[-2], v_s[0] if paged else 0
    so0, so1 = o_s[0], o_s[1]

    qs_sh, qs_st = q_descale.shape, q_descale.stride()
    ks_sh, ks_st = k_descale.shape, k_descale.stride()
    vs_sh, vs_st = v_descale.shape, v_descale.stride()
    sqs0 = 0 if qs_sh[0] == 1 else qs_st[0]
    sqs1 = 0 if qs_sh[1] == 1 else qs_st[1]
    sks0 = 0 if ks_sh[0] == 1 else ks_st[0]
    sks1 = 0 if ks_sh[1] == 1 else ks_st[1]
    sks2 = 0 if ks_sh[2] == 1 else ks_st[2]
    svs0 = 0 if vs_sh[0] == 1 else vs_st[0]
    svs1 = 0 if vs_sh[1] == 1 else vs_st[1]
    svs2 = 0 if vs_sh[2] == 1 else vs_st[2]
    stbl = block_table.stride(0) if paged else 0

    has_cap = softcap > 0.0
    cap_val = float(softcap) if has_cap else 0.0
    sm_scale = float(softmax_scale)
    dtypes_key = (out.dtype, q_descale.dtype, k_descale.dtype, v_descale.dtype)

    if max_seqlen_q == 1 and max_seqlen_k == 1 and group <= 16:
        g_pow2 = triton.next_power_of_2(group)
        gx = (batch + 3) >> 2
        sk_flags_rt = (
            (_FLAG_WRITE_LSE if return_softmax_lse else 0)
            | (_FLAG_CAP if has_cap else 0)
            | (_FLAG_PAGED if paged else 0)
        )
        sk_args = (
            q,
            k,
            v,
            out,
            lse_arg,
            cu_seqlens_q,
            kmeta,
            tbl_arg,
            q_descale,
            k_descale,
            v_descale,
            batch,
            total_q,
            group,
            sk_flags_rt,
            cap_val,
            sm_scale,
            sq0,
            sq1,
            sk_tok,
            sk_h,
            sk_pg,
            sv_tok,
            sv_h,
            sv_pg,
            so0,
            so1,
            sqs0,
            sqs1,
            sks0,
            sks1,
            svs0,
            svs1,
            stbl,
            g_pow2,
            head_dim,
        )
        ptr_or = q.data_ptr() | k.data_ptr() | v.data_ptr() | out.data_ptr()
        ptr_or |= lse_arg.data_ptr() | cu_seqlens_q.data_ptr() | kmeta.data_ptr()
        ptr_or |= tbl_arg.data_ptr() | q_descale.data_ptr() | k_descale.data_ptr()
        ptr_or |= v_descale.data_ptr()
        am_sk = -1 if (ptr_or & 15) == 0 else _align_bits(sk_args[:11])
        sk_i_or = sq0 | sq1 | sk_tok | sk_h | sk_pg | sv_tok | sv_h | sv_pg | so0 | so1
        sk_i_or |= sqs0 | sqs1 | sks0 | sks1 | svs0 | svs1 | stbl | total_q
        i64_sk = (
            0
            if 0 <= sk_i_or <= 0x7FFFFFFF
            else _i64_bits((batch, total_q, *sk_args[17:34]))
        )
        sk_key = ("sk", dev_idx, g_pow2 | (head_dim << 6), dtypes_key, am_sk, i64_sk)
        _fast_launch(
            int8_decode_single_key_packed_kernel,
            sk_key,
            gx,
            num_heads_k,
            1,
            stream,
            sk_args,
            _SK_KW,
            allow_fast,
        )
        return True

    page_size = k.shape[1] if paged else 0
    if paged and page_size <= 0:
        return False
    stride_or = sq0 | sq1 | sk_tok | sk_h | sk_pg | sv_tok | sv_h | sv_pg | so0 | so1
    if (
        (q.data_ptr() & 15) != 0
        or (k.data_ptr() & 15) != 0
        or (v.data_ptr() & 15) != 0
        or (stride_or & 15) != 0
    ):
        return False

    eff_max_k = (
        min(max_seqlen_k, block_table.shape[1] * page_size) if paged else max_seqlen_k
    )
    plan = _build_shape_plan(
        num_sms,
        batch,
        num_heads,
        num_heads_k,
        head_dim,
        max_seqlen_q,
        eff_max_k,
        num_splits,
    )
    if plan is None:
        return False
    (
        bm,
        single_qt,
        group_qt,
        num_units,
        inline_guard,
        splits,
        ws_specs,
        dtile,
        p_blk,
        merge_warps,
        tasks_per_batch,
        grid_b,
    ) = plan

    i32_kv, scenario = _kv_bounds_and_scenario(
        q,
        q_s,
        k,
        k_s,
        v,
        v_s,
        out,
        o_s,
        lse if return_softmax_lse else None,
        block_table if paged else None,
    )
    page_log2 = _PAGE_LOG2_MAP.get(page_size, -1) if paged else -2
    same_kv = sk_pg == sv_pg and sk_tok == sv_tok and sk_h == sv_h
    kv_bcast = sks2 == 0 and svs2 == 0
    has_causal = bool(causal and max_seqlen_q > 1)
    has_win_l = window_left >= 0
    has_win_r = window_right >= 0
    has_alibi = alibi_slopes is not None
    has_mods = has_win_l or has_win_r or has_cap or has_alibi
    alibi_arg = alibi_slopes if has_alibi else q_descale
    salibi = alibi_slopes.stride(0) if (has_alibi and alibi_slopes.ndim == 2) else 0
    use_iglp = has_metax_iglp()

    flags_rt = (
        (_FLAG_WRITE_LSE if return_softmax_lse else 0)
        | (_FLAG_WIN_L if has_win_l else 0)
        | (_FLAG_WIN_R if has_win_r else 0)
        | (_FLAG_CAP if has_cap else 0)
        | (_FLAG_ALIBI if has_alibi else 0)
        | (_FLAG_PAGED if paged else 0)
    )

    lay16, lay32 = _get_decode_tle_layouts()
    lay0, lay1, lay2, lay3, lay4, lay5 = lay32 if bm == 32 else lay16

    if ws_specs:
        views = alloc_workspace_views(q.device, ws_specs)
        if views is None:
            return False
        plan_flags = views[0]
        if splits > 1:
            partial, split_stats = views[1], views[2]
        else:
            partial = split_stats = q_descale
        if not inline_guard:
            plan_flags.zero_()
    else:
        plan_flags = cu_seqlens_q
        partial = split_stats = q_descale

    has_split = splits > 1
    dec_args = (
        q,
        k,
        v,
        out,
        lse_arg,
        cu_seqlens_q,
        kmeta,
        tbl_arg,
        q_descale,
        k_descale,
        v_descale,
        alibi_arg,
        plan_flags,
        partial,
        split_stats,
        batch,
        total_q,
        splits,
        group_qt,
        flags_rt,
        sm_scale,
        sq0,
        sq1,
        sk_tok,
        sk_h,
        sk_pg,
        sv_tok,
        sv_h,
        sv_pg,
        so0,
        so1,
        sqs0,
        sqs1,
        sks0,
        sks1,
        sks2,
        svs0,
        svs1,
        svs2,
        stbl,
        salibi,
        page_size,
        window_left,
        window_right,
        cap_val,
        group,
        head_dim,
        bm,
        single_qt,
        page_log2,
        same_kv,
        i32_kv,
        kv_bcast,
        use_iglp,
        has_causal,
        has_mods,
        has_split,
        2 if inline_guard else 0,
        lay0,
        lay1,
        lay2,
        lay3,
        lay4,
        lay5,
    )
    out_ptr = out.data_ptr()
    cuq_ptr = cu_seqlens_q.data_ptr()
    kmeta_ptr = kmeta.data_ptr()
    qs_ptr = q_descale.data_ptr()
    lse_ptr = lse.data_ptr() if return_softmax_lse else qs_ptr
    ptr_or = out_ptr | cuq_ptr | kmeta_ptr | lse_ptr | qs_ptr
    ptr_or |= (block_table.data_ptr() if paged else 0) | k_descale.data_ptr()
    ptr_or |= v_descale.data_ptr() | (alibi_slopes.data_ptr() if has_alibi else 0)
    am_dec = -1 if (ptr_or & 15) == 0 else _align_bits(dec_args[3:15])
    dec_i_or = stride_or | sqs0 | sqs1 | sks0 | sks1 | sks2 | svs0 | svs1 | svs2
    dec_i_or |= stbl | salibi | total_q | page_size
    i64_dec = (
        0
        if (
            0 <= dec_i_or <= 0x7FFFFFFF
            and -0x80000000 <= window_left <= 0x7FFFFFFF
            and -0x80000000 <= window_right <= 0x7FFFFFFF
        )
        else _i64_bits((*dec_args[15:20], *dec_args[21:44]))
    )
    dec_flags = (
        group
        | ((head_dim >> 7) << 7)
        | ((bm >> 4) << 9)
        | (int(single_qt) << 11)
        | ((page_log2 + 2) << 12)
        | (int(same_kv) << 16)
        | (int(i32_kv) << 17)
        | (int(kv_bcast) << 18)
        | (int(use_iglp) << 19)
        | (int(has_causal) << 20)
        | (int(has_mods) << 21)
        | (int(has_split) << 22)
    )
    dec_kw = _DEC_KW["noaddropt" if scenario else ""]

    if inline_guard:
        dg_key = ("dg", dev_idx, dec_flags, dtypes_key, am_dec, i64_dec, scenario)
        cached = _FAST_KERNEL_CACHE.get(dg_key) if allow_fast else None
        if cached is not None:
            run_fn, func, meta = cached
            run_fn(
                num_units,
                batch,
                splits,
                stream,
                func,
                meta,
                None,
                None,
                None,
                *dec_args,
            )
        else:
            _fast_launch(
                int8_tle_decode_kernel,
                dg_key,
                num_units,
                batch,
                splits,
                stream,
                dec_args,
                dec_kw,
                allow_fast,
            )
    else:
        d1_key = ("d1", dev_idx, dec_flags, dtypes_key, am_dec, i64_dec, scenario)
        d2_key = ("d2", dev_idx, dec_flags, dtypes_key, am_dec, i64_dec, scenario)
        _fast_launch(
            int8_tle_decode_kernel,
            d1_key,
            num_units,
            batch,
            splits,
            stream,
            dec_args,
            dec_kw,
            allow_fast,
        )
        _fast_launch(
            int8_tle_decode_kernel,
            d2_key,
            num_units,
            batch,
            splits,
            stream,
            (*dec_args[:-7], 1, lay0, lay1, lay2, lay3, lay4, lay5),
            dec_kw,
            allow_fast,
        )

    if has_split:
        mrg_or = out_ptr | cuq_ptr | kmeta_ptr | lse_ptr
        am_mrg = (
            -1
            if (mrg_or & 15) == 0
            else _align_bits((cu_seqlens_q, kmeta, out, lse_arg))
        )
        mrg_i_or = batch | grid_b | total_q | splits | num_heads | so0 | so1
        i64_mrg = (
            0
            if 0 <= mrg_i_or <= 0x7FFFFFFF
            else _i64_bits((batch, grid_b, total_q, splits, num_heads, so0, so1))
        )
        mrg_flags = (
            (head_dim >> 7)
            | ((bm >> 4) << 2)
            | (dtile << 4)
            | (p_blk << 13)
            | (merge_warps << 19)
        )
        mrg_key = ("mg", dev_idx, mrg_flags, out.dtype, am_mrg, i64_mrg)
        mrg_args = (
            partial,
            split_stats,
            cu_seqlens_q,
            kmeta,
            out,
            lse_arg,
            batch,
            grid_b,
            total_q,
            splits,
            num_heads,
            group_qt,
            flags_rt,
            so0,
            so1,
            head_dim,
            bm,
            dtile,
            p_blk,
        )
        cached_m = _FAST_KERNEL_CACHE.get(mrg_key) if allow_fast else None
        if cached_m is not None:
            rm, fm, mm = cached_m
            rm(grid_b, tasks_per_batch, 1, stream, fm, mm, None, None, None, *mrg_args)
        else:
            _fast_launch(
                merge_int8_decode_split_kernel,
                mrg_key,
                grid_b,
                tasks_per_batch,
                1,
                stream,
                mrg_args,
                _MRG_KW[merge_warps],
                allow_fast,
            )

    return True
