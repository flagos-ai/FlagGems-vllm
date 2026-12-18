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

"""Pure FlagTree TLE single-pass sparse W8A8 FlashMLA kernels for MetaX C550."""

import functools

import triton
import triton.language as tl

try:
    import triton.experimental.tle.language as tle
except ImportError:  # pragma: no cover - non-FlagTree Triton builds
    tle = None

from flaggems_vllm.runtime.backend._metax.ops._flash_mla_int8_common import (
    _make_v_lds_i8,
    get_metax_tle_layouts,
    has_metax_commonir_tle,
)
from flaggems_vllm.utils import libentry


@functools.lru_cache(maxsize=1)
def has_metax_sparse_direct_tle() -> bool:
    """Return True when FlagTree MetaX TLE supports direct BH=64 sparse kernels."""
    if not has_metax_commonir_tle() or tle is None:
        return False
    try:
        _ = (tle.gpu.metax.sched_bound, tle.gpu.metax.iglp)
        return True
    except AttributeError:
        return False


@functools.lru_cache(maxsize=1)
def get_metax_sparse_tle_layouts() -> dict[str, object]:
    """Lazily construct and cache MetaX CommonIR TLE layouts for sparse BH=64."""
    base = get_metax_tle_layouts()
    k_sh_256 = tle.gpu.swizzled_shared_layout(
        16, 2, 8, [1, 0], [1, 1], [1, 1], [1, 1], [1, 0]
    )
    out_sh_256 = tle.gpu.swizzled_shared_layout(
        16, 1, 8, [1, 0], [1, 1], [1, 1], [1, 1], [1, 0]
    )
    return {
        **base,
        "qk_4x2": tle.gpu.metax.MmaEncoding((2, 0), (4, 2), (1, 1, 16)),
        "rope_4x2": tle.gpu.metax.MmaEncoding((2, 0), (4, 2), (1, 1, 8)),
        "v_lds_256_8x1": _make_v_lds_i8(256, 8, 1),
        "k_sh_256": k_sh_256,
        "out_sh_256": out_sh_256,
    }


@libentry()
@triton.jit
def sparse_fused_bh64_s256_direct_tle_kernel(
    Q,
    KV,
    QS,
    KS,
    Sel,
    Table,
    Partial,
    Den,
    Output,
    LSE,
    RowBad,
    N_PAGES_RT,
    TABLE_STRIDE,
    SQ,
    CACHE_TOKENS,
    SPLITS_RT,
    SCALE_LOG2,
    H: tl.constexpr,
    IS_SPLIT: tl.constexpr,
    P_MUL: tl.constexpr,
    USE_SEL: tl.constexpr,
    I32_ADDR: tl.constexpr,
    ACCP_HIDE: tl.constexpr,
    SMEM_EPI: tl.constexpr,
    N_PAGES_C: tl.constexpr,
    SINGLE_LOOP: tl.constexpr,
    IGLP_MODE: tl.constexpr,
    QK_MMA: tl.constexpr,
    PV_MMA: tl.constexpr,
    K_SHARED: tl.constexpr,
    P_SHARED: tl.constexpr,
    V_LDS256: tl.constexpr,
    OUT_SHARED: tl.constexpr,
):
    """Single-pass D=512 BH=64 pure-TLE kernel with split-256 HBM pipelining."""
    if not IS_SPLIT:
        batch = tl.program_id(0)
        split = 0
    else:
        split = tl.program_id(0)
        batch = tl.program_id(1)
    heads = tl.arange(0, 64)
    batch_i = batch if I32_ADDR else batch.to(tl.int64)
    q_row = batch_i * H + heads
    d256 = tl.arange(0, 256)
    tokens = tl.arange(0, 64)
    QK_OP_A: tl.constexpr = tle.gpu.metax.DotOperandEncoding(0, QK_MMA)
    QK_OP_B: tl.constexpr = tle.gpu.metax.DotOperandEncoding(1, QK_MMA)
    PV_OP_A: tl.constexpr = tle.gpu.metax.DotOperandEncoding(0, PV_MMA)
    PV_OP_B: tl.constexpr = tle.gpu.metax.DotOperandEncoding(1, PV_MMA)
    MIN_KS: tl.constexpr = 1.0 / P_MUL

    if N_PAGES_C > 0:
        begin = 0 if not IS_SPLIT else split * N_PAGES_C
        n_pages = N_PAGES_C
    elif not IS_SPLIT:
        begin = 0
        n_pages = N_PAGES_RT
    else:
        begin = N_PAGES_RT * split // SPLITS_RT
        end = N_PAGES_RT * (split + 1) // SPLITS_RT
        n_pages = end - begin

    k_lo = tle.gpu.alloc((64, 256), tl.int8, layout=K_SHARED)
    k_hi = tle.gpu.alloc((64, 256), tl.int8, layout=K_SHARED)
    p_hi_sm = tle.gpu.alloc((64, 64), tl.int8, layout=P_SHARED)

    # Overlap coalesced Q half-loads with first sparse KV gather.
    tle.gpu.copy(
        Q + q_row[:, None] * 512 + d256[None, :], k_lo, (64, 256), is_async=True
    )
    tle.gpu.async_commit_group()
    tle.gpu.copy(
        Q + q_row[:, None] * 512 + 256 + d256[None, :], k_hi, (64, 256), is_async=True
    )
    tle.gpu.async_commit_group()

    qs = tl.load(QS + q_row) * SCALE_LOG2
    tbl0 = batch_i * TABLE_STRIDE + begin * 64 + tokens
    tok_c = tl.load(Table + tbl0)
    if USE_SEL:
        ksr0 = tl.load(Sel + tbl0)
        valid_c = ksr0 >= 0.0
        ks_c = tl.where(valid_c, ksr0, 0.0)
        safe_c = tl.where(valid_c, tok_c, 0)
    else:
        valid_c = (tok_c >= 0) & (tok_c < CACHE_TOKENS)
        safe_c = tl.where(valid_c, tok_c, 0)
        ks_c = tl.load(KS + safe_c, mask=valid_c, other=0.0)
    r0 = (safe_c if I32_ADDR else safe_c.to(tl.int64)) * 512

    tle.gpu.async_wait_group(1)
    tle.gpu.metax.barrier()
    qt_lo = tle.gpu.set_layout(tl.trans(k_lo.load()), QK_OP_B)
    tle.gpu.metax.barrier_shared()
    # Unmasked copy of safe_c (clamped to valid int8 token 0) guarantees every
    # async group issues the exact static load count expected by wait_group(1).
    tle.gpu.copy(
        KV + r0[:, None] + d256[None, :],
        k_lo,
        (64, 256),
        is_async=True,
    )
    tle.gpu.async_commit_group()

    tle.gpu.async_wait_group(1)
    tle.gpu.metax.barrier()
    qt_hi = tle.gpu.set_layout(tl.trans(k_hi.load()), QK_OP_B)
    tle.gpu.metax.barrier_shared()
    tle.gpu.copy(
        KV + r0[:, None] + 256 + d256[None, :],
        k_hi,
        (64, 256),
        is_async=True,
    )
    tle.gpu.async_commit_group()

    if N_PAGES_C == 0:
        acc0 = tle.gpu.set_layout(tl.zeros((256, 64), tl.int32), PV_MMA)
        acc1 = tle.gpu.set_layout(tl.zeros((256, 64), tl.int32), PV_MMA)
        acc_p = tle.gpu.set_layout(tl.zeros((64, 64), tl.float32), QK_MMA)
        loop_iters = n_pages if SINGLE_LOOP else (n_pages - 1)
        for step in tl.range(0, loop_iters, loop_unroll_factor=1):
            p_next = begin + (
                tl.minimum(step + 1, n_pages - 1) if SINGLE_LOOP else (step + 1)
            )
            tle.gpu.async_wait_group(1)
            tle.gpu.metax.barrier()
            if IGLP_MODE >= 0:
                tle.gpu.metax.iglp(IGLP_MODE)
            qk = tle.gpu.set_layout(
                tl.dot(
                    tle.gpu.set_layout(k_lo.load(), QK_OP_A),
                    qt_lo,
                    tl.zeros((64, 64), tl.int32),
                    out_dtype=tl.int32,
                ),
                QK_MMA,
            )
            vt0 = tle.gpu.set_layout(
                tle.gpu.set_layout(k_lo.load(), V_LDS256)
                .reshape(64, 8, 16, 2)
                .permute(3, 1, 2, 0)
                .reshape(256, 64),
                PV_OP_A,
            )

            tbl_n = batch_i * TABLE_STRIDE + p_next * 64 + tokens
            tok_n = tl.load(Table + tbl_n)
            if USE_SEL:
                ksr_n = tl.load(Sel + tbl_n)
                valid_n = ksr_n >= 0.0
                ks_n = tl.where(valid_n, ksr_n, 0.0)
                safe_n = tl.where(valid_n, tok_n, 0)
            else:
                valid_n = (tok_n >= 0) & (tok_n < CACHE_TOKENS)
                safe_n = tl.where(valid_n, tok_n, 0)
                ks_n = tl.load(KS + safe_n, mask=valid_n, other=0.0)
            rn = (safe_n if I32_ADDR else safe_n.to(tl.int64)) * 512

            tle.gpu.metax.barrier_shared()
            tle.gpu.copy(
                KV + rn[:, None] + d256[None, :],
                k_lo,
                (64, 256),
                is_async=True,
            )
            tle.gpu.async_commit_group()

            tle.gpu.async_wait_group(1)
            tle.gpu.metax.barrier()
            qk = tle.gpu.set_layout(
                tl.dot(
                    tle.gpu.set_layout(k_hi.load(), QK_OP_A),
                    qt_hi,
                    qk,
                    out_dtype=tl.int32,
                ),
                QK_MMA,
            )
            s_raw = qk.to(tl.float32) * qs[None, :] * ks_c[:, None]
            # Floor valid scores at -100 (preserving NaN) so non-empty underflow yields
            # 0 < rden <= 24 * n_pages while truly empty rows keep rden == 0.0 identically.
            s_raw = tl.where(s_raw < -100.0, -100.0, s_raw)
            scores = tl.where(valid_c[:, None], s_raw, -float("inf"))
            vt1 = tle.gpu.set_layout(
                tle.gpu.set_layout(k_hi.load(), V_LDS256)
                .reshape(64, 8, 16, 2)
                .permute(3, 1, 2, 0)
                .reshape(256, 64),
                PV_OP_A,
            )
            ks_pmul = tl.where(valid_c & ~(ks_c >= MIN_KS), float("nan"), ks_c) * P_MUL
            valid_c, ks_c = valid_n, ks_n

            tle.gpu.metax.barrier_shared()
            tle.gpu.copy(
                KV + rn[:, None] + 256 + d256[None, :],
                k_hi,
                (64, 256),
                is_async=True,
            )
            tle.gpu.async_commit_group()

            probs = tl.exp2(scores)
            w_rnd = probs * ks_pmul[:, None] + 0.5
            if ACCP_HIDE:
                p_hi_sm.store(tl.trans(w_rnd.to(tl.int32).to(tl.int8)))
                acc_p = acc_p + tl.where(w_rnd <= 127.0, probs, float("nan"))
            else:
                acc_p = acc_p + probs
                p_hi_sm.store(tl.trans(w_rnd.to(tl.int32).to(tl.int8)))
                acc_p = tl.where(w_rnd <= 127.0, acc_p, float("nan"))
            tle.gpu.metax.barrier_shared()
            pt_hi = tle.gpu.set_layout(tl.trans(p_hi_sm.load()), PV_OP_B)
            tle.gpu.metax.sched_bound()
            acc0 = tle.gpu.set_layout(
                tl.dot(vt0, pt_hi, acc0, out_dtype=tl.int32), PV_MMA
            )
            acc1 = tle.gpu.set_layout(
                tl.dot(vt1, pt_hi, acc1, out_dtype=tl.int32), PV_MMA
            )
        if SINGLE_LOOP:
            tle.gpu.async_wait_group(0)
            tle.gpu.metax.barrier()
    elif N_PAGES_C == 2:
        # Unrolled 2-page path eliminates loop counter, branches, and loop-carried phis.
        tle.gpu.async_wait_group(1)
        tle.gpu.metax.barrier()
        qk = tle.gpu.set_layout(
            tl.dot(
                tle.gpu.set_layout(k_lo.load(), QK_OP_A),
                qt_lo,
                tl.zeros((64, 64), tl.int32),
                out_dtype=tl.int32,
            ),
            QK_MMA,
        )
        vt0 = tle.gpu.set_layout(
            tle.gpu.set_layout(k_lo.load(), V_LDS256)
            .reshape(64, 8, 16, 2)
            .permute(3, 1, 2, 0)
            .reshape(256, 64),
            PV_OP_A,
        )

        tbl_n = batch_i * TABLE_STRIDE + (begin + 1) * 64 + tokens
        tok_n = tl.load(Table + tbl_n)
        if USE_SEL:
            ksr_n = tl.load(Sel + tbl_n)
            valid_n = ksr_n >= 0.0
            ks_n = tl.where(valid_n, ksr_n, 0.0)
            safe_n = tl.where(valid_n, tok_n, 0)
        else:
            valid_n = (tok_n >= 0) & (tok_n < CACHE_TOKENS)
            safe_n = tl.where(valid_n, tok_n, 0)
        rn = (safe_n if I32_ADDR else safe_n.to(tl.int64)) * 512

        tle.gpu.metax.barrier_shared()
        tle.gpu.copy(
            KV + rn[:, None] + d256[None, :],
            k_lo,
            (64, 256),
            is_async=True,
        )
        tle.gpu.async_commit_group()

        tle.gpu.async_wait_group(1)
        tle.gpu.metax.barrier()
        qk = tle.gpu.set_layout(
            tl.dot(
                tle.gpu.set_layout(k_hi.load(), QK_OP_A),
                qt_hi,
                qk,
                out_dtype=tl.int32,
            ),
            QK_MMA,
        )
        s_raw = qk.to(tl.float32) * qs[None, :] * ks_c[:, None]
        s_raw = tl.where(s_raw < -100.0, -100.0, s_raw)
        scores = tl.where(valid_c[:, None], s_raw, -float("inf"))
        vt1 = tle.gpu.set_layout(
            tle.gpu.set_layout(k_hi.load(), V_LDS256)
            .reshape(64, 8, 16, 2)
            .permute(3, 1, 2, 0)
            .reshape(256, 64),
            PV_OP_A,
        )
        ks_pmul = tl.where(valid_c & ~(ks_c >= MIN_KS), float("nan"), ks_c) * P_MUL

        tle.gpu.metax.barrier_shared()
        tle.gpu.copy(
            KV + rn[:, None] + 256 + d256[None, :],
            k_hi,
            (64, 256),
            is_async=True,
        )
        tle.gpu.async_commit_group()
        if not USE_SEL:
            # Issue KS after copy(k_hi) so wait_group(1) never drains KS on vmcnt.
            ks_n = tl.load(KS + safe_n, mask=valid_n, other=0.0)
        valid_c, ks_c = valid_n, ks_n

        probs = tl.exp2(scores)
        w_rnd = probs * ks_pmul[:, None] + 0.5
        p_hi_sm.store(tl.trans(w_rnd.to(tl.int32).to(tl.int8)))
        acc_p = tl.where(w_rnd <= 127.0, probs, float("nan"))
        tle.gpu.metax.barrier_shared()
        pt_hi = tle.gpu.set_layout(tl.trans(p_hi_sm.load()), PV_OP_B)
        tle.gpu.metax.sched_bound()
        acc0 = tle.gpu.set_layout(
            tl.dot(vt0, pt_hi, tl.zeros((256, 64), tl.int32), out_dtype=tl.int32),
            PV_MMA,
        )
        acc1 = tle.gpu.set_layout(
            tl.dot(vt1, pt_hi, tl.zeros((256, 64), tl.int32), out_dtype=tl.int32),
            PV_MMA,
        )

    if (not SINGLE_LOOP) or (N_PAGES_C != 0):
        # Final page
        tle.gpu.async_wait_group(1)
        tle.gpu.metax.barrier()
        qk = tle.gpu.set_layout(
            tl.dot(
                tle.gpu.set_layout(k_lo.load(), QK_OP_A),
                qt_lo,
                tl.zeros((64, 64), tl.int32),
                out_dtype=tl.int32,
            ),
            QK_MMA,
        )
        vt0 = tle.gpu.set_layout(
            tle.gpu.set_layout(k_lo.load(), V_LDS256)
            .reshape(64, 8, 16, 2)
            .permute(3, 1, 2, 0)
            .reshape(256, 64),
            PV_OP_A,
        )
        tle.gpu.async_wait_group(0)
        tle.gpu.metax.barrier()
        qk = tle.gpu.set_layout(
            tl.dot(
                tle.gpu.set_layout(k_hi.load(), QK_OP_A),
                qt_hi,
                qk,
                out_dtype=tl.int32,
            ),
            QK_MMA,
        )
        s_raw = qk.to(tl.float32) * qs[None, :] * ks_c[:, None]
        s_raw = tl.where(s_raw < -100.0, -100.0, s_raw)
        scores = tl.where(valid_c[:, None], s_raw, -float("inf"))
        vt1 = tle.gpu.set_layout(
            tle.gpu.set_layout(k_hi.load(), V_LDS256)
            .reshape(64, 8, 16, 2)
            .permute(3, 1, 2, 0)
            .reshape(256, 64),
            PV_OP_A,
        )
        ks_pmul = tl.where(valid_c & ~(ks_c >= MIN_KS), float("nan"), ks_c) * P_MUL
        probs = tl.exp2(scores)
        w_rnd = probs * ks_pmul[:, None] + 0.5
        if N_PAGES_C == 1:
            p_hi_sm.store(tl.trans(w_rnd.to(tl.int32).to(tl.int8)))
            acc_p = tl.where(w_rnd <= 127.0, probs, float("nan"))
        elif ACCP_HIDE:
            p_hi_sm.store(tl.trans(w_rnd.to(tl.int32).to(tl.int8)))
            acc_p = acc_p + tl.where(w_rnd <= 127.0, probs, float("nan"))
        else:
            acc_p = acc_p + probs
            p_hi_sm.store(tl.trans(w_rnd.to(tl.int32).to(tl.int8)))
            acc_p = tl.where(w_rnd <= 127.0, acc_p, float("nan"))
        tle.gpu.metax.barrier_shared()
        pt_hi = tle.gpu.set_layout(tl.trans(p_hi_sm.load()), PV_OP_B)
        if N_PAGES_C == 1:
            acc0 = tle.gpu.set_layout(
                tl.dot(vt0, pt_hi, tl.zeros((256, 64), tl.int32), out_dtype=tl.int32),
                PV_MMA,
            )
            acc1 = tle.gpu.set_layout(
                tl.dot(vt1, pt_hi, tl.zeros((256, 64), tl.int32), out_dtype=tl.int32),
                PV_MMA,
            )
        else:
            acc0 = tle.gpu.set_layout(
                tl.dot(vt0, pt_hi, acc0, out_dtype=tl.int32), PV_MMA
            )
            acc1 = tle.gpu.set_layout(
                tl.dot(vt1, pt_hi, acc1, out_dtype=tl.int32), PV_MMA
            )

    rden = tl.sum(acc_p, axis=0)
    q_row64 = batch.to(tl.int64) * H + heads
    if not IS_SPLIT:
        # Guard against quantization underflow on shifted negative logits:
        # for rden > 24 * n_pages (= 0.375 * K) and P_MUL = 2048, worst-case
        # rounding error satisfies |Delta O| <= 0.5 * 127 / (2048 * 0.375) < 0.083.
        min_rden = (N_PAGES_C * 24.0) if N_PAGES_C > 0 else (N_PAGES_RT * 24.0)
        bad_head = (rden != rden) | (rden >= 1e14) | ((rden > 0.0) & (rden <= min_rden))
        tl.store(
            RowBad + batch + tl.zeros((64,), tl.int32),
            tl.full((64,), 1, tl.int32),
            mask=bad_head,
        )
        osc = (1.0 / P_MUL) / tl.where(rden > 0.0, rden, 1.0)
        tl.store(LSE + q_row64, tl.where(rden > 0.0, tl.log(rden), float("inf")))
        if not SMEM_EPI:
            tl.store(
                Output + q_row64[None, :] * 512 + d256[:, None],
                (acc0.to(tl.float32) * osc[None, :])
                .to(Output.dtype.element_ty)
                .reshape(2, 8, 16, 64)
                .permute(1, 2, 0, 3)
                .reshape(256, 64),
            )
            tl.store(
                Output + q_row64[None, :] * 512 + 256 + d256[:, None],
                (acc1.to(tl.float32) * osc[None, :])
                .to(Output.dtype.element_ty)
                .reshape(2, 8, 16, 64)
                .permute(1, 2, 0, 3)
                .reshape(256, 64),
            )
        else:
            # Auto-aliases dead k_lo+k_hi (32 KB) for coalesced 128-bit bf16/fp16 stores.
            o_sm = tle.gpu.alloc((64, 256), Output.dtype.element_ty, layout=OUT_SHARED)
            o_sm.store(
                tl.trans(
                    (acc0.to(tl.float32) * osc[None, :])
                    .to(Output.dtype.element_ty)
                    .reshape(2, 8, 16, 64)
                    .permute(1, 2, 0, 3)
                    .reshape(256, 64)
                )
            )
            tle.gpu.metax.barrier_shared()
            tl.store(Output + q_row64[:, None] * 512 + d256[None, :], o_sm.load())
            tle.gpu.metax.barrier_shared()
            o_sm.store(
                tl.trans(
                    (acc1.to(tl.float32) * osc[None, :])
                    .to(Output.dtype.element_ty)
                    .reshape(2, 8, 16, 64)
                    .permute(1, 2, 0, 3)
                    .reshape(256, 64)
                )
            )
            tle.gpu.metax.barrier_shared()
            tl.store(Output + q_row64[:, None] * 512 + 256 + d256[None, :], o_sm.load())
    else:
        s_off = split.to(tl.int64) * SQ * H + q_row64
        tl.store(Den + s_off, rden)
        if not SMEM_EPI:
            tl.store(
                Partial + s_off[None, :] * 512 + d256[:, None],
                (acc0.to(tl.float32) * (1.0 / P_MUL))
                .to(Partial.dtype.element_ty)
                .reshape(2, 8, 16, 64)
                .permute(1, 2, 0, 3)
                .reshape(256, 64),
            )
            tl.store(
                Partial + s_off[None, :] * 512 + 256 + d256[:, None],
                (acc1.to(tl.float32) * (1.0 / P_MUL))
                .to(Partial.dtype.element_ty)
                .reshape(2, 8, 16, 64)
                .permute(1, 2, 0, 3)
                .reshape(256, 64),
            )
        else:
            o_sm = tle.gpu.alloc((64, 256), Partial.dtype.element_ty, layout=OUT_SHARED)
            o_sm.store(
                tl.trans(
                    (acc0.to(tl.float32) * (1.0 / P_MUL))
                    .to(Partial.dtype.element_ty)
                    .reshape(2, 8, 16, 64)
                    .permute(1, 2, 0, 3)
                    .reshape(256, 64)
                )
            )
            tle.gpu.metax.barrier_shared()
            tl.store(Partial + s_off[:, None] * 512 + d256[None, :], o_sm.load())
            tle.gpu.metax.barrier_shared()
            o_sm.store(
                tl.trans(
                    (acc1.to(tl.float32) * (1.0 / P_MUL))
                    .to(Partial.dtype.element_ty)
                    .reshape(2, 8, 16, 64)
                    .permute(1, 2, 0, 3)
                    .reshape(256, 64)
                )
            )
            tle.gpu.metax.barrier_shared()
            tl.store(Partial + s_off[:, None] * 512 + 256 + d256[None, :], o_sm.load())


@libentry()
@triton.jit
def sparse_fused_bh64_d512_w1_direct_tle_kernel(
    Q,
    KV,
    QS,
    KS,
    Table,
    Partial,
    Den,
    Output,
    LSE,
    RowBad,
    N_PAGES_RT,
    TABLE_STRIDE,
    SQ,
    CACHE_TOKENS,
    SPLITS_RT,
    SCALE_LOG2,
    H: tl.constexpr,
    IS_SPLIT: tl.constexpr,
    P_MUL: tl.constexpr,
    I32_ADDR: tl.constexpr,
    IGLP_MODE: tl.constexpr,
    SMEM_EPI: tl.constexpr,
    HOIST_TBL: tl.constexpr,
    MASK_LAST: tl.constexpr,
    QK_MMA: tl.constexpr,
    PV_MMA: tl.constexpr,
    K_SHARED: tl.constexpr,
    P_SHARED: tl.constexpr,
    V_LDS: tl.constexpr,
    OUT_SHARED: tl.constexpr,
):
    """Single-pass D=512 BH=64 W1 pure-TLE kernel (v4i8 LDS, zero gather, 0 spills)."""
    if not IS_SPLIT:
        batch = tl.program_id(0)
        split = 0
    else:
        split = tl.program_id(0)
        batch = tl.program_id(1)
    heads = tl.arange(0, 64)
    batch_i = batch if I32_ADDR else batch.to(tl.int64)
    q_row = batch_i * H + heads
    d512 = tl.arange(0, 512)
    tokens = tl.arange(0, 64)
    QK_OP_A: tl.constexpr = tle.gpu.metax.DotOperandEncoding(0, QK_MMA)
    QK_OP_B: tl.constexpr = tle.gpu.metax.DotOperandEncoding(1, QK_MMA)
    PV_OP_A: tl.constexpr = tle.gpu.metax.DotOperandEncoding(0, PV_MMA)
    PV_OP_B: tl.constexpr = tle.gpu.metax.DotOperandEncoding(1, PV_MMA)
    MIN_KS: tl.constexpr = 1.0 / P_MUL

    if not IS_SPLIT:
        begin = 0
        end = N_PAGES_RT
    else:
        begin = N_PAGES_RT * split // SPLITS_RT
        end = N_PAGES_RT * (split + 1) // SPLITS_RT
    n_pages = end - begin

    k_sm = tle.gpu.alloc((64, 512), tl.int8, layout=K_SHARED)
    p_hi_sm = tle.gpu.alloc((64, 64), tl.int8, layout=P_SHARED)

    tle.gpu.copy(
        Q + q_row[:, None] * 512 + d512[None, :], k_sm, (64, 512), is_async=True
    )
    tle.gpu.async_commit_group()

    qs = tl.load(QS + q_row) * SCALE_LOG2
    tbl0 = batch_i * TABLE_STRIDE + begin * 64 + tokens
    tok_c = tl.load(Table + tbl0)
    valid_c = (tok_c >= 0) & (tok_c < CACHE_TOKENS)
    safe_c = tl.where(valid_c, tok_c, 0)
    ks_c = tl.load(KS + safe_c, mask=valid_c, other=0.0)
    r0 = (safe_c if I32_ADDR else safe_c.to(tl.int64)) * 512

    tle.gpu.async_wait_group(0)
    tle.gpu.metax.barrier()
    qt = tle.gpu.set_layout(tl.trans(k_sm.load()), QK_OP_B)
    tle.gpu.metax.barrier_shared()
    tle.gpu.copy(KV + r0[:, None] + d512[None, :], k_sm, (64, 512), is_async=True)
    tle.gpu.async_commit_group()

    acc_hi = tle.gpu.set_layout(tl.zeros((512, 64), tl.int32), PV_MMA)
    acc_p = tle.gpu.set_layout(tl.zeros((64, 64), tl.float32), QK_MMA)

    for step in tl.range(0, n_pages, loop_unroll_factor=1):
        p_next = begin + tl.minimum(step + 1, n_pages - 1)
        has_next = (step + 1) < n_pages
        tle.gpu.async_wait_group(0)
        tle.gpu.metax.barrier()
        if IGLP_MODE >= 0:
            tle.gpu.metax.iglp(IGLP_MODE)
        if HOIST_TBL:
            tbl_n = batch_i * TABLE_STRIDE + p_next * 64 + tokens
            tok_n = tl.load(Table + tbl_n)
        qk = tle.gpu.set_layout(
            tl.dot(
                tle.gpu.set_layout(k_sm.load(), QK_OP_A),
                qt,
                tl.zeros((64, 64), tl.int32),
                out_dtype=tl.int32,
            ),
            QK_MMA,
        )
        vt = tle.gpu.set_layout(
            tle.gpu.set_layout(k_sm.load(), V_LDS)
            .reshape(64, 8, 16, 4)
            .permute(3, 1, 2, 0)
            .reshape(512, 64),
            PV_OP_A,
        )
        if not HOIST_TBL:
            tbl_n = batch_i * TABLE_STRIDE + p_next * 64 + tokens
            tok_n = tl.load(Table + tbl_n)
        valid_n = (tok_n >= 0) & (tok_n < CACHE_TOKENS)
        safe_n = tl.where(valid_n, tok_n, 0)
        ks_n = tl.load(KS + safe_n, mask=valid_n, other=0.0)
        rn = (safe_n if I32_ADDR else safe_n.to(tl.int64)) * 512

        tle.gpu.metax.barrier_shared()
        if MASK_LAST:
            m_next = tl.full((64, 1), 1, tl.int1) & has_next
            tle.gpu.copy(
                KV + rn[:, None] + d512[None, :],
                k_sm,
                (64, 512),
                mask=m_next,
                is_async=True,
            )
        else:
            tle.gpu.copy(
                KV + rn[:, None] + d512[None, :], k_sm, (64, 512), is_async=True
            )
        tle.gpu.async_commit_group()

        s_raw = qk.to(tl.float32) * qs[None, :] * ks_c[:, None]
        s_raw = tl.where(s_raw < -100.0, -100.0, s_raw)
        scores = tl.where(valid_c[:, None], s_raw, -float("inf"))
        ks_pmul = tl.where(valid_c & ~(ks_c >= MIN_KS), float("nan"), ks_c) * P_MUL
        valid_c, ks_c = valid_n, ks_n

        probs = tl.exp2(scores)
        w_rnd = probs * ks_pmul[:, None] + 0.5
        p_hi_sm.store(tl.trans(w_rnd.to(tl.int32).to(tl.int8)))
        acc_p = acc_p + tl.where(w_rnd <= 127.0, probs, float("nan"))
        tle.gpu.metax.barrier_shared()
        pt_hi = tle.gpu.set_layout(tl.trans(p_hi_sm.load()), PV_OP_B)
        tle.gpu.metax.sched_bound()
        acc_hi = tle.gpu.set_layout(
            tl.dot(vt, pt_hi, acc_hi, out_dtype=tl.int32), PV_MMA
        )

    tle.gpu.async_wait_group(0)
    tle.gpu.metax.barrier()
    rden = tl.sum(acc_p, axis=0)
    q_row64 = batch.to(tl.int64) * H + heads
    if not IS_SPLIT:
        min_rden = N_PAGES_RT * 24.0
        bad_head = (rden != rden) | (rden >= 1e14) | ((rden > 0.0) & (rden <= min_rden))
        tl.store(
            RowBad + batch + tl.zeros((64,), tl.int32),
            tl.full((64,), 1, tl.int32),
            mask=bad_head,
        )
        osc = (1.0 / P_MUL) / tl.where(rden > 0.0, rden, 1.0)
        tl.store(LSE + q_row64, tl.where(rden > 0.0, tl.log(rden), float("inf")))
        if not SMEM_EPI:
            tl.store(
                Output + q_row64[None, :] * 512 + d512[:, None],
                (acc_hi.to(tl.float32) * osc[None, :])
                .to(Output.dtype.element_ty)
                .reshape(4, 8, 16, 64)
                .permute(1, 2, 0, 3)
                .reshape(512, 64),
            )
        else:
            # Auto-aliases dead k_sm (32 KB) for coalesced 128-bit bf16/fp16 stores.
            h32 = tl.arange(0, 32)
            o_lo, o_hi = tl.split(
                (acc_hi.to(tl.float32) * osc[None, :])
                .to(Output.dtype.element_ty)
                .reshape(4, 8, 16, 2, 32)
                .permute(1, 2, 0, 4, 3)
                .reshape(512, 32, 2)
            )
            o_sm = tle.gpu.alloc((32, 512), Output.dtype.element_ty, layout=OUT_SHARED)
            o_sm.store(tl.trans(o_lo))
            tle.gpu.metax.barrier_shared()
            r_base = batch.to(tl.int64) * H
            tl.store(
                Output + (r_base + h32)[:, None] * 512 + d512[None, :], o_sm.load()
            )
            tle.gpu.metax.barrier_shared()
            o_sm.store(tl.trans(o_hi))
            tle.gpu.metax.barrier_shared()
            tl.store(
                Output + (r_base + 32 + h32)[:, None] * 512 + d512[None, :],
                o_sm.load(),
            )
    else:
        s_off = split.to(tl.int64) * SQ * H + q_row64
        tl.store(Den + s_off, rden)
        if not SMEM_EPI:
            tl.store(
                Partial + s_off[None, :] * 512 + d512[:, None],
                (acc_hi.to(tl.float32) * (1.0 / P_MUL))
                .to(Partial.dtype.element_ty)
                .reshape(4, 8, 16, 64)
                .permute(1, 2, 0, 3)
                .reshape(512, 64),
            )
        else:
            h32 = tl.arange(0, 32)
            o_lo, o_hi = tl.split(
                (acc_hi.to(tl.float32) * (1.0 / P_MUL))
                .to(Partial.dtype.element_ty)
                .reshape(4, 8, 16, 2, 32)
                .permute(1, 2, 0, 4, 3)
                .reshape(512, 32, 2)
            )
            o_sm = tle.gpu.alloc((32, 512), Partial.dtype.element_ty, layout=OUT_SHARED)
            o_sm.store(tl.trans(o_lo))
            tle.gpu.metax.barrier_shared()
            s_base = split.to(tl.int64) * SQ * H + batch.to(tl.int64) * H
            tl.store(
                Partial + (s_base + h32)[:, None] * 512 + d512[None, :], o_sm.load()
            )
            tle.gpu.metax.barrier_shared()
            o_sm.store(tl.trans(o_hi))
            tle.gpu.metax.barrier_shared()
            tl.store(
                Partial + (s_base + 32 + h32)[:, None] * 512 + d512[None, :],
                o_sm.load(),
            )


@libentry()
@triton.jit
def sparse_fused_bh64_d576_direct_tle_kernel(
    Q,
    QR,
    KV,
    KR,
    QS,
    KS,
    Sel,
    Table,
    Partial,
    Den,
    Output,
    LSE,
    RowBad,
    N_PAGES_RT,
    TABLE_STRIDE,
    SQ,
    CACHE_TOKENS,
    SPLITS_RT,
    SCALE_LOG2,
    H: tl.constexpr,
    IS_SPLIT: tl.constexpr,
    P_MUL: tl.constexpr,
    USE_SEL: tl.constexpr,
    I32_ADDR: tl.constexpr,
    SINGLE_LOOP: tl.constexpr,
    IGLP_MODE: tl.constexpr,
    QK_MMA: tl.constexpr,
    PV_MMA: tl.constexpr,
    ROPE_MMA: tl.constexpr,
    K_SHARED: tl.constexpr,
    R_SHARED: tl.constexpr,
    P_SHARED: tl.constexpr,
    V_LDS: tl.constexpr,
):
    """Single-pass D=576 RoPE BH=64 pure-TLE kernel (52 KB SMEM, zero-spill)."""
    if not IS_SPLIT:
        batch = tl.program_id(0)
        split = 0
    else:
        split = tl.program_id(0)
        batch = tl.program_id(1)
    heads = tl.arange(0, 64)
    batch_i = batch if I32_ADDR else batch.to(tl.int64)
    q_row = batch_i * H + heads
    d512 = tl.arange(0, 512)
    d64 = tl.arange(0, 64)
    tokens = tl.arange(0, 64)
    QK_OP_A: tl.constexpr = tle.gpu.metax.DotOperandEncoding(0, QK_MMA)
    QK_OP_B: tl.constexpr = tle.gpu.metax.DotOperandEncoding(1, QK_MMA)
    PV_OP_A: tl.constexpr = tle.gpu.metax.DotOperandEncoding(0, PV_MMA)
    PV_OP_B: tl.constexpr = tle.gpu.metax.DotOperandEncoding(1, PV_MMA)
    ROPE_OP_A: tl.constexpr = tle.gpu.metax.DotOperandEncoding(0, ROPE_MMA)
    ROPE_OP_B: tl.constexpr = tle.gpu.metax.DotOperandEncoding(1, ROPE_MMA)
    MIN_KS: tl.constexpr = 1.0 / P_MUL

    if not IS_SPLIT:
        begin = 0
        end = N_PAGES_RT
    else:
        begin = N_PAGES_RT * split // SPLITS_RT
        end = N_PAGES_RT * (split + 1) // SPLITS_RT
    n_pages = end - begin

    k_sm = tle.gpu.alloc((64, 512), tl.int8, layout=K_SHARED)
    p_hi_sm = tle.gpu.alloc((64, 64), tl.int8, layout=P_SHARED)
    r_sm = tle.gpu.alloc((64, 64), QR.dtype.element_ty, layout=R_SHARED)
    qr_sm = tle.gpu.alloc((64, 64), QR.dtype.element_ty, layout=R_SHARED)

    tle.gpu.copy(
        Q + q_row[:, None] * 512 + d512[None, :], k_sm, (64, 512), is_async=True
    )
    tle.gpu.copy(
        QR + q_row[:, None] * 64 + d64[None, :], qr_sm, (64, 64), is_async=True
    )
    tle.gpu.async_commit_group()

    qs = tl.load(QS + q_row) * SCALE_LOG2
    tbl0 = batch_i * TABLE_STRIDE + begin * 64 + tokens
    tok_c = tl.load(Table + tbl0)
    if USE_SEL:
        ksr0 = tl.load(Sel + tbl0)
        valid_c = ksr0 >= 0.0
        ks_c = tl.where(valid_c, ksr0, 0.0)
        safe_c = tl.where(valid_c, tok_c, 0)
    else:
        valid_c = (tok_c >= 0) & (tok_c < CACHE_TOKENS)
        safe_c = tl.where(valid_c, tok_c, 0)
        ks_c = tl.load(KS + safe_c, mask=valid_c, other=0.0)
    safe_c_i = safe_c if I32_ADDR else safe_c.to(tl.int64)
    r0 = safe_c_i * 512

    tle.gpu.async_wait_group(0)
    tle.gpu.metax.barrier()
    qt = tle.gpu.set_layout(tl.trans(k_sm.load()), QK_OP_B)
    tle.gpu.metax.barrier_shared()

    tle.gpu.copy(
        KV + r0[:, None] + d512[None, :],
        k_sm,
        (64, 512),
        is_async=True,
    )
    tle.gpu.copy(
        KR + safe_c_i[:, None] * 64 + d64[None, :],
        r_sm,
        (64, 64),
        is_async=True,
    )
    tle.gpu.async_commit_group()

    acc_hi = tle.gpu.set_layout(tl.zeros((512, 64), tl.int32), PV_MMA)
    acc_p = tle.gpu.set_layout(tl.zeros((64, 64), tl.float32), ROPE_MMA)

    loop_iters = n_pages if SINGLE_LOOP else (n_pages - 1)
    for step in tl.range(0, loop_iters, loop_unroll_factor=1):
        p_next = begin + (
            tl.minimum(step + 1, n_pages - 1) if SINGLE_LOOP else (step + 1)
        )
        has_next = (step + 1) < n_pages
        tle.gpu.async_wait_group(0)
        tle.gpu.metax.barrier()
        if IGLP_MODE >= 0:
            tle.gpu.metax.iglp(IGLP_MODE)
        qk = tle.gpu.set_layout(
            tl.dot(
                tle.gpu.set_layout(k_sm.load(), QK_OP_A),
                qt,
                tl.zeros((64, 64), tl.int32),
                out_dtype=tl.int32,
            ),
            QK_MMA,
        )
        qrt_c = tle.gpu.set_layout(tl.trans(qr_sm.load()), ROPE_OP_B)
        score_f = tle.gpu.set_layout(
            tl.dot(
                tle.gpu.set_layout(r_sm.load(), ROPE_OP_A),
                qrt_c,
                tle.gpu.set_layout(qk.to(tl.float32), ROPE_MMA),
            ),
            ROPE_MMA,
        )
        if USE_SEL:
            s_raw = score_f * qs[None, :] * ks_c[:, None]
            s_raw = tl.where(s_raw < -100.0, -100.0, s_raw)
            scores = tl.where(valid_c[:, None], s_raw, -float("inf"))
            ks_pmul = tl.where(valid_c & ~(ks_c >= MIN_KS), float("nan"), ks_c) * P_MUL
        # Load vt after ROPE_dot so r_sm/qrt_c die before vt (16 VGPRs) is live.
        vt = tle.gpu.set_layout(
            tle.gpu.set_layout(k_sm.load(), V_LDS)
            .reshape(64, 8, 16, 4)
            .permute(3, 1, 2, 0)
            .reshape(512, 64),
            PV_OP_A,
        )

        tbl_n = batch_i * TABLE_STRIDE + p_next * 64 + tokens
        tok_n = tl.load(Table + tbl_n)
        if USE_SEL:
            ksr_n = tl.load(Sel + tbl_n)
            valid_n = ksr_n >= 0.0
            ks_n = tl.where(valid_n, ksr_n, 0.0)
            safe_n = tl.where(valid_n, tok_n, 0)
        else:
            valid_n = (tok_n >= 0) & (tok_n < CACHE_TOKENS)
            safe_n = tl.where(valid_n, tok_n, 0)
            ks_n = tl.load(KS + safe_n, mask=valid_n, other=0.0)
        safe_n_i = safe_n if I32_ADDR else safe_n.to(tl.int64)
        rn = safe_n_i * 512

        tle.gpu.metax.barrier_shared()
        if SINGLE_LOOP:
            m_next = tl.full((64, 1), 1, tl.int1) & has_next
            tle.gpu.copy(
                KV + rn[:, None] + d512[None, :],
                k_sm,
                (64, 512),
                mask=m_next,
                is_async=True,
            )
            tle.gpu.copy(
                KR + safe_n_i[:, None] * 64 + d64[None, :],
                r_sm,
                (64, 64),
                mask=m_next,
                is_async=True,
            )
        else:
            tle.gpu.copy(
                KV + rn[:, None] + d512[None, :],
                k_sm,
                (64, 512),
                is_async=True,
            )
            tle.gpu.copy(
                KR + safe_n_i[:, None] * 64 + d64[None, :],
                r_sm,
                (64, 64),
                is_async=True,
            )
        tle.gpu.async_commit_group()

        if not USE_SEL:
            # Overlap score scaling with KV+KR prefetch when KS is loaded from L2.
            s_raw = score_f * qs[None, :] * ks_c[:, None]
            s_raw = tl.where(s_raw < -100.0, -100.0, s_raw)
            scores = tl.where(valid_c[:, None], s_raw, -float("inf"))
            ks_pmul = tl.where(valid_c & ~(ks_c >= MIN_KS), float("nan"), ks_c) * P_MUL
        valid_c, ks_c = valid_n, ks_n

        probs = tl.exp2(scores)
        w_rnd = probs * ks_pmul[:, None] + 0.5
        if not USE_SEL:
            p_hi_sm.store(tl.trans(w_rnd.to(tl.int32).to(tl.int8)))
            acc_p = acc_p + tl.where(w_rnd <= 127.0, probs, float("nan"))
        else:
            acc_p = acc_p + probs
            p_hi_sm.store(tl.trans(w_rnd.to(tl.int32).to(tl.int8)))
            acc_p = tl.where(w_rnd <= 127.0, acc_p, float("nan"))
        tle.gpu.metax.barrier_shared()
        pt_hi = tle.gpu.set_layout(tl.trans(p_hi_sm.load()), PV_OP_B)
        tle.gpu.metax.sched_bound()
        acc_hi = tle.gpu.set_layout(
            tl.dot(vt, pt_hi, acc_hi, out_dtype=tl.int32), PV_MMA
        )

    if SINGLE_LOOP:
        tle.gpu.async_wait_group(0)
    else:
        # Final page
        tle.gpu.async_wait_group(0)
        tle.gpu.metax.barrier()
        qk = tle.gpu.set_layout(
            tl.dot(
                tle.gpu.set_layout(k_sm.load(), QK_OP_A),
                qt,
                tl.zeros((64, 64), tl.int32),
                out_dtype=tl.int32,
            ),
            QK_MMA,
        )
        qrt_c = tle.gpu.set_layout(tl.trans(qr_sm.load()), ROPE_OP_B)
        score_f = tle.gpu.set_layout(
            tl.dot(
                tle.gpu.set_layout(r_sm.load(), ROPE_OP_A),
                qrt_c,
                tle.gpu.set_layout(qk.to(tl.float32), ROPE_MMA),
            ),
            ROPE_MMA,
        )
        s_raw = score_f * qs[None, :] * ks_c[:, None]
        s_raw = tl.where(s_raw < -100.0, -100.0, s_raw)
        scores = tl.where(valid_c[:, None], s_raw, -float("inf"))
        ks_pmul = tl.where(valid_c & ~(ks_c >= MIN_KS), float("nan"), ks_c) * P_MUL
        vt = tle.gpu.set_layout(
            tle.gpu.set_layout(k_sm.load(), V_LDS)
            .reshape(64, 8, 16, 4)
            .permute(3, 1, 2, 0)
            .reshape(512, 64),
            PV_OP_A,
        )
        probs = tl.exp2(scores)
        acc_p = acc_p + probs
        w_rnd = probs * ks_pmul[:, None] + 0.5
        p_hi_sm.store(tl.trans(w_rnd.to(tl.int32).to(tl.int8)))
        acc_p = tl.where(w_rnd <= 127.0, acc_p, float("nan"))
        tle.gpu.metax.barrier_shared()
        pt_hi = tle.gpu.set_layout(tl.trans(p_hi_sm.load()), PV_OP_B)
        acc_hi = tle.gpu.set_layout(
            tl.dot(vt, pt_hi, acc_hi, out_dtype=tl.int32), PV_MMA
        )

    rden = tl.sum(acc_p, axis=0)
    q_row64 = batch.to(tl.int64) * H + heads
    if not IS_SPLIT:
        min_rden = N_PAGES_RT * 24.0
        bad_head = (rden != rden) | (rden >= 1e14) | ((rden > 0.0) & (rden <= min_rden))
        tl.store(
            RowBad + batch + tl.zeros((64,), tl.int32),
            tl.full((64,), 1, tl.int32),
            mask=bad_head,
        )
        osc = (1.0 / P_MUL) / tl.where(rden > 0.0, rden, 1.0)
        tl.store(LSE + q_row64, tl.where(rden > 0.0, tl.log(rden), float("inf")))
        tl.store(
            Output + q_row64[None, :] * 512 + d512[:, None],
            (acc_hi.to(tl.float32) * osc[None, :])
            .to(Output.dtype.element_ty)
            .reshape(4, 8, 16, 64)
            .permute(1, 2, 0, 3)
            .reshape(512, 64),
        )
    else:
        s_off = split.to(tl.int64) * SQ * H + q_row64
        tl.store(Den + s_off, rden)
        tl.store(
            Partial + s_off[None, :] * 512 + d512[:, None],
            (acc_hi.to(tl.float32) * (1.0 / P_MUL))
            .to(Partial.dtype.element_ty)
            .reshape(4, 8, 16, 64)
            .permute(1, 2, 0, 3)
            .reshape(512, 64),
        )


@libentry()
@triton.jit
def sparse_merge_direct_bf16_tle_kernel(
    Partial,
    Den,
    Q,
    QR,
    KV,
    KR,
    QS,
    KS,
    Sel,
    Table,
    Output,
    LSE,
    SQ,
    SPLITS_RT,
    TABLE_STRIDE,
    TOTAL_PAGES,
    CACHE_TOKENS,
    SCALE_LOG2,
    H: tl.constexpr,
    HAS_ROPE: tl.constexpr,
    USE_SEL: tl.constexpr,
    BH_M: tl.constexpr,
):
    """Merge direct-exp splits with inline exact 14-bit repair (zero 3rd launch)."""
    ht = tl.program_id(0)
    row = tl.program_id(1)
    row64 = row.to(tl.int64)
    heads = ht * BH_M + tl.arange(0, BH_M)
    d512 = tl.arange(0, 512)
    qh = row64 * H + heads
    den = tl.zeros((BH_M,), tl.float32)
    acc = tl.zeros((BH_M, 512), tl.float32)
    for sp in range(0, SPLITS_RT):
        s_off = sp.to(tl.int64) * SQ * H + qh
        den += tl.load(Den + s_off)
        acc += tl.load(Partial + s_off[:, None] * 512 + d512[None, :]).to(tl.float32)
    min_rden = TOTAL_PAGES * 24.0
    bad = (den != den) | (den >= 1e14) | ((den > 0.0) & (den <= min_rden))
    if tl.max(bad.to(tl.int32), axis=0) == 0:
        osc = 1.0 / tl.where(den > 0.0, den, 1.0)
        tl.store(
            Output + qh[:, None] * 512 + d512[None, :],
            (acc * osc[:, None]).to(Output.dtype.element_ty),
        )
        tl.store(LSE + qh, tl.where(den > 0.0, tl.log(den), float("inf")))
        return

    # Inline 0-SMEM, 0-spill exact FP32 online-softmax repair (rare bad tiles).
    d64 = tl.arange(0, 64)
    total_tokens = TOTAL_PAGES * 64
    for hi in range(0, BH_M):
        h_idx = ht * BH_M + hi
        q_row = row64 * H + h_idx
        qf = tl.load(Q + q_row * 512 + d512).to(tl.float32)
        if HAS_ROPE:
            qrf = tl.load(QR + q_row * 64 + d64).to(tl.float32)
        qs_s = tl.load(QS + q_row) * SCALE_LOG2
        rmax = -float("inf")
        rden = 0.0
        acc_1d = tl.zeros((512,), tl.float32)
        for t_idx in range(0, total_tokens):
            tbl_off = row64 * TABLE_STRIDE + t_idx
            tok = tl.load(Table + tbl_off)
            if USE_SEL:
                ks_raw = tl.load(Sel + tbl_off)
                valid = ks_raw >= 0.0
                ks_s = tl.where(valid, ks_raw, 0.0)
                safe = tl.where(valid, tok, 0).to(tl.int64)
            else:
                valid = (tok >= 0) & (tok < CACHE_TOKENS)
                safe = tl.where(valid, tok, 0).to(tl.int64)
                ks_s = tl.load(KS + safe, mask=valid, other=0.0)
            if valid:
                kf = tl.load(KV + safe * 512 + d512).to(tl.float32)
                dot_val = tl.sum(qf * kf, axis=0)
                if HAS_ROPE:
                    krf = tl.load(KR + safe * 64 + d64).to(tl.float32)
                    dot_val += tl.sum(qrf * krf, axis=0)
                sc = dot_val * qs_s * ks_s
                nmax = tl.maximum(rmax, sc)
                safe_m = tl.where(nmax == -float("inf"), 0.0, nmax)
                alpha = tl.exp2(rmax - safe_m)
                p = tl.exp2(sc - safe_m)
                rden = rden * alpha + p
                acc_1d = acc_1d * alpha + (p * ks_s) * kf
                rmax = nmax
        inv = 1.0 / tl.where(rden > 0.0, rden, 1.0)
        tl.store(
            Output + q_row * 512 + d512, (acc_1d * inv).to(Output.dtype.element_ty)
        )
        tl.store(
            LSE + q_row,
            tl.where(
                rden > 0.0,
                rmax * 0.6931471805599453 + tl.log(rden),
                float("inf"),
            ),
        )


@libentry()
@triton.jit
def sparse_bh32_1x_exact_tle_kernel(
    Q,
    KV,
    QS,
    KS,
    Table,
    Output,
    LSE,
    N_PAGES_RT,
    TABLE_STRIDE,
    CACHE_TOKENS,
    SCALE_LOG2,
    H: tl.constexpr,
    QK_MMA: tl.constexpr,
    PV_MMA: tl.constexpr,
    QT_COPY: tl.constexpr,
    K_SHARED: tl.constexpr,
    P_SHARED: tl.constexpr,
    V_LDS: tl.constexpr,
):
    """Single-launch BH=32 4-warp direct-exp kernel with inline exact repair."""
    head_tile = tl.program_id(0)
    batch = tl.program_id(1)
    batch64 = batch.to(tl.int64)
    heads = head_tile * 32 + tl.arange(0, 32)
    q_row = batch64 * H + heads
    d128 = tl.arange(0, 128)
    tokens = tl.arange(0, 64)
    QK_OP_A: tl.constexpr = tle.gpu.metax.DotOperandEncoding(0, QK_MMA)
    QK_OP_B: tl.constexpr = tle.gpu.metax.DotOperandEncoding(1, QK_MMA)
    PV_OP_A: tl.constexpr = tle.gpu.metax.DotOperandEncoding(0, PV_MMA)
    PV_OP_B: tl.constexpr = tle.gpu.metax.DotOperandEncoding(1, PV_MMA)
    P_MUL: tl.constexpr = 2048.0
    MIN_KS: tl.constexpr = 1.0 / P_MUL

    qt0 = tle.gpu.set_layout(
        tl.load(
            tle.gpu.set_layout(Q + q_row[None, :] * 512 + 0 + d128[:, None], QT_COPY)
        ),
        QK_OP_B,
    )
    qt1 = tle.gpu.set_layout(
        tl.load(
            tle.gpu.set_layout(Q + q_row[None, :] * 512 + 128 + d128[:, None], QT_COPY)
        ),
        QK_OP_B,
    )
    qt2 = tle.gpu.set_layout(
        tl.load(
            tle.gpu.set_layout(Q + q_row[None, :] * 512 + 256 + d128[:, None], QT_COPY)
        ),
        QK_OP_B,
    )
    qt3 = tle.gpu.set_layout(
        tl.load(
            tle.gpu.set_layout(Q + q_row[None, :] * 512 + 384 + d128[:, None], QT_COPY)
        ),
        QK_OP_B,
    )
    qs = tl.load(QS + q_row) * SCALE_LOG2

    k_sm0 = tle.gpu.alloc((64, 128), tl.int8, layout=K_SHARED)
    k_sm1 = tle.gpu.alloc((64, 128), tl.int8, layout=K_SHARED)
    k_sm2 = tle.gpu.alloc((64, 128), tl.int8, layout=K_SHARED)
    k_sm3 = tle.gpu.alloc((64, 128), tl.int8, layout=K_SHARED)
    p_sm = tle.gpu.alloc((32, 64), tl.int8, layout=P_SHARED)

    acc0 = tle.gpu.set_layout(tl.zeros((128, 32), tl.int32), PV_MMA)
    acc1 = tle.gpu.set_layout(tl.zeros((128, 32), tl.int32), PV_MMA)
    acc2 = tle.gpu.set_layout(tl.zeros((128, 32), tl.int32), PV_MMA)
    acc3 = tle.gpu.set_layout(tl.zeros((128, 32), tl.int32), PV_MMA)
    acc_p = tle.gpu.set_layout(tl.zeros((64, 32), tl.float32), QK_MMA)

    for page_idx in tl.range(0, N_PAGES_RT, loop_unroll_factor=1):
        tbl_off = batch64 * TABLE_STRIDE + page_idx * 64 + tokens
        tok = tl.load(Table + tbl_off)
        valid = (tok >= 0) & (tok < CACHE_TOKENS)
        safe = tl.where(valid, tok, 0).to(tl.int64)
        ks = tl.load(KS + safe, mask=valid, other=0.0)
        row_off = safe * 512
        tle.gpu.copy(
            KV + row_off[:, None] + 0 + d128[None, :], k_sm0, (64, 128), is_async=True
        )
        tle.gpu.copy(
            KV + row_off[:, None] + 128 + d128[None, :], k_sm1, (64, 128), is_async=True
        )
        tle.gpu.async_commit_group()
        tle.gpu.copy(
            KV + row_off[:, None] + 256 + d128[None, :], k_sm2, (64, 128), is_async=True
        )
        tle.gpu.copy(
            KV + row_off[:, None] + 384 + d128[None, :], k_sm3, (64, 128), is_async=True
        )
        tle.gpu.async_commit_group()

        tle.gpu.async_wait_group(1)
        tle.gpu.metax.barrier()
        qk = tle.gpu.set_layout(
            tl.dot(
                tle.gpu.set_layout(k_sm0.load(), QK_OP_A),
                qt0,
                tl.zeros((64, 32), tl.int32),
                out_dtype=tl.int32,
            ),
            QK_MMA,
        )
        vt0 = tle.gpu.set_layout(
            tle.gpu.set_layout(k_sm0.load(), V_LDS)
            .reshape(64, 4, 16, 2)
            .permute(3, 1, 2, 0)
            .reshape(128, 64),
            PV_OP_A,
        )
        qk = tle.gpu.set_layout(
            tl.dot(
                tle.gpu.set_layout(k_sm1.load(), QK_OP_A),
                qt1,
                qk,
                out_dtype=tl.int32,
            ),
            QK_MMA,
        )
        vt1 = tle.gpu.set_layout(
            tle.gpu.set_layout(k_sm1.load(), V_LDS)
            .reshape(64, 4, 16, 2)
            .permute(3, 1, 2, 0)
            .reshape(128, 64),
            PV_OP_A,
        )
        tle.gpu.async_wait_group(0)
        tle.gpu.metax.barrier()
        qk = tle.gpu.set_layout(
            tl.dot(
                tle.gpu.set_layout(k_sm2.load(), QK_OP_A),
                qt2,
                qk,
                out_dtype=tl.int32,
            ),
            QK_MMA,
        )
        qk = tle.gpu.set_layout(
            tl.dot(
                tle.gpu.set_layout(k_sm3.load(), QK_OP_A),
                qt3,
                qk,
                out_dtype=tl.int32,
            ),
            QK_MMA,
        )
        s_raw = qk.to(tl.float32) * qs[None, :] * ks[:, None]
        s_raw = tl.where(s_raw < -100.0, -100.0, s_raw)
        scores = tl.where(valid[:, None], s_raw, -float("inf"))
        ks_pmul = tl.where(valid & ~(ks >= MIN_KS), float("nan"), ks) * P_MUL
        probs = tl.exp2(scores)
        w_rnd = probs * ks_pmul[:, None] + 0.5
        p_sm.store(tl.trans(w_rnd.to(tl.int32).to(tl.int8)))
        acc_p = acc_p + tl.where(w_rnd <= 127.0, probs, float("nan"))
        vt2 = tle.gpu.set_layout(
            tle.gpu.set_layout(k_sm2.load(), V_LDS)
            .reshape(64, 4, 16, 2)
            .permute(3, 1, 2, 0)
            .reshape(128, 64),
            PV_OP_A,
        )
        vt3 = tle.gpu.set_layout(
            tle.gpu.set_layout(k_sm3.load(), V_LDS)
            .reshape(64, 4, 16, 2)
            .permute(3, 1, 2, 0)
            .reshape(128, 64),
            PV_OP_A,
        )
        tle.gpu.metax.barrier_shared()
        pt = tle.gpu.set_layout(tl.trans(p_sm.load()), PV_OP_B)
        acc0 = tle.gpu.set_layout(tl.dot(vt0, pt, acc0, out_dtype=tl.int32), PV_MMA)
        acc1 = tle.gpu.set_layout(tl.dot(vt1, pt, acc1, out_dtype=tl.int32), PV_MMA)
        acc2 = tle.gpu.set_layout(tl.dot(vt2, pt, acc2, out_dtype=tl.int32), PV_MMA)
        acc3 = tle.gpu.set_layout(tl.dot(vt3, pt, acc3, out_dtype=tl.int32), PV_MMA)
        tle.gpu.metax.barrier_shared()

    rden = tl.sum(acc_p, axis=0)
    min_rden = N_PAGES_RT * 24.0
    bad_head = (rden != rden) | (rden >= 1e14) | ((rden > 0.0) & (rden <= min_rden))
    if tl.max(bad_head.to(tl.int32), axis=0) == 0:
        osc = (1.0 / P_MUL) / tl.where(rden > 0.0, rden, 1.0)
        tl.store(LSE + q_row, tl.where(rden > 0.0, tl.log(rden), float("inf")))
        tl.store(
            Output + q_row[None, :] * 512 + 0 + d128[:, None],
            (acc0.to(tl.float32) * osc[None, :])
            .to(Output.dtype.element_ty)
            .reshape(2, 4, 16, 32)
            .permute(1, 2, 0, 3)
            .reshape(128, 32),
        )
        tl.store(
            Output + q_row[None, :] * 512 + 128 + d128[:, None],
            (acc1.to(tl.float32) * osc[None, :])
            .to(Output.dtype.element_ty)
            .reshape(2, 4, 16, 32)
            .permute(1, 2, 0, 3)
            .reshape(128, 32),
        )
        tl.store(
            Output + q_row[None, :] * 512 + 256 + d128[:, None],
            (acc2.to(tl.float32) * osc[None, :])
            .to(Output.dtype.element_ty)
            .reshape(2, 4, 16, 32)
            .permute(1, 2, 0, 3)
            .reshape(128, 32),
        )
        tl.store(
            Output + q_row[None, :] * 512 + 384 + d128[:, None],
            (acc3.to(tl.float32) * osc[None, :])
            .to(Output.dtype.element_ty)
            .reshape(2, 4, 16, 32)
            .permute(1, 2, 0, 3)
            .reshape(128, 32),
        )
        return

    # Rare inline exact FP32 online-softmax repair (zero 2nd launch).
    d512 = tl.arange(0, 512)
    total_tokens = N_PAGES_RT * 64
    for hi in range(0, 32):
        h_idx = head_tile * 32 + hi
        qr_i = batch64 * H + h_idx
        qf = tl.load(Q + qr_i * 512 + d512).to(tl.float32)
        qs_s = tl.load(QS + qr_i) * SCALE_LOG2
        rmax = -float("inf")
        rd = 0.0
        acc_1d = tl.zeros((512,), tl.float32)
        for t_idx in range(0, total_tokens):
            tok_i = tl.load(Table + batch64 * TABLE_STRIDE + t_idx)
            val_i = (tok_i >= 0) & (tok_i < CACHE_TOKENS)
            safe_i = tl.where(val_i, tok_i, 0).to(tl.int64)
            ks_s = tl.load(KS + safe_i, mask=val_i, other=0.0)
            if val_i:
                kf = tl.load(KV + safe_i * 512 + d512).to(tl.float32)
                sc = tl.sum(qf * kf, axis=0) * qs_s * ks_s
                nmax = tl.maximum(rmax, sc)
                safe_m = tl.where(nmax == -float("inf"), 0.0, nmax)
                alpha = tl.exp2(rmax - safe_m)
                p = tl.exp2(sc - safe_m)
                rd = rd * alpha + p
                acc_1d = acc_1d * alpha + (p * ks_s) * kf
                rmax = nmax
        inv = 1.0 / tl.where(rd > 0.0, rd, 1.0)
        tl.store(Output + qr_i * 512 + d512, (acc_1d * inv).to(Output.dtype.element_ty))
        tl.store(
            LSE + qr_i,
            tl.where(
                rd > 0.0,
                rmax * 0.6931471805599453 + tl.log(rd),
                float("inf"),
            ),
        )


@libentry()
@triton.jit
def sparse_bh32_repair_tle_kernel(
    Q,
    QR,
    KV,
    KR,
    QS,
    KS,
    Sel,
    Table,
    Output,
    LSE,
    RowBad,
    SQ,
    TABLE_STRIDE,
    TOTAL_PAGES,
    CACHE_TOKENS,
    SCALE_LOG2,
    H: tl.constexpr,
    HAS_ROPE: tl.constexpr,
    USE_SEL: tl.constexpr,
    QK_MMA: tl.constexpr,
    PV_MMA: tl.constexpr,
    ROPE_MMA: tl.constexpr,
    QT_COPY: tl.constexpr,
    QRT_COPY: tl.constexpr,
    K_SHARED: tl.constexpr,
    R_SHARED: tl.constexpr,
    P_SHARED: tl.constexpr,
    V_LDS: tl.constexpr,
):
    """Persistent exact 14-bit online-softmax repair kernel for RowBad flags."""
    pid = tl.program_id(0)
    num_ctas = tl.num_programs(0)
    scan_offs = pid * 64 + tl.arange(0, 64)
    scan_stride = num_ctas * 64
    n_chunks = tl.cdiv(SQ, scan_stride)

    d128 = tl.arange(0, 128)
    d64 = tl.arange(0, 64)
    tokens = tl.arange(0, 64)
    QK_OP_A: tl.constexpr = tle.gpu.metax.DotOperandEncoding(0, QK_MMA)
    QK_OP_B: tl.constexpr = tle.gpu.metax.DotOperandEncoding(1, QK_MMA)
    PV_OP_A: tl.constexpr = tle.gpu.metax.DotOperandEncoding(0, PV_MMA)
    PV_OP_B: tl.constexpr = tle.gpu.metax.DotOperandEncoding(1, PV_MMA)
    if HAS_ROPE:
        ROPE_OP_A: tl.constexpr = tle.gpu.metax.DotOperandEncoding(0, ROPE_MMA)
        ROPE_OP_B: tl.constexpr = tle.gpu.metax.DotOperandEncoding(1, ROPE_MMA)

    for chunk in range(0, n_chunks):
        base = chunk * scan_stride
        idx = base + scan_offs
        flags = tl.load(RowBad + idx, mask=idx < SQ, other=0)
        if tl.max(flags, axis=0) != 0:
            for j in range(0, 64):
                batch = base + pid * 64 + j
                if tl.load(RowBad + batch, mask=batch < SQ, other=0) != 0:
                    batch64 = batch.to(tl.int64)
                    for head_tile in range(0, H // 32):
                        heads = head_tile * 32 + tl.arange(0, 32)
                        q_row = batch64 * H + heads
                        qt0 = tle.gpu.set_layout(
                            tl.load(
                                tle.gpu.set_layout(
                                    Q + q_row[None, :] * 512 + 0 + d128[:, None],
                                    QT_COPY,
                                )
                            ),
                            QK_OP_B,
                        )
                        qt1 = tle.gpu.set_layout(
                            tl.load(
                                tle.gpu.set_layout(
                                    Q + q_row[None, :] * 512 + 128 + d128[:, None],
                                    QT_COPY,
                                )
                            ),
                            QK_OP_B,
                        )
                        qt2 = tle.gpu.set_layout(
                            tl.load(
                                tle.gpu.set_layout(
                                    Q + q_row[None, :] * 512 + 256 + d128[:, None],
                                    QT_COPY,
                                )
                            ),
                            QK_OP_B,
                        )
                        qt3 = tle.gpu.set_layout(
                            tl.load(
                                tle.gpu.set_layout(
                                    Q + q_row[None, :] * 512 + 384 + d128[:, None],
                                    QT_COPY,
                                )
                            ),
                            QK_OP_B,
                        )
                        if HAS_ROPE:
                            qrt = tle.gpu.set_layout(
                                tl.load(
                                    tle.gpu.set_layout(
                                        QR + q_row[None, :] * 64 + d64[:, None],
                                        QRT_COPY,
                                    )
                                ),
                                ROPE_OP_B,
                            )
                        qs = tl.load(QS + q_row) * SCALE_LOG2

                        acc0 = tle.gpu.set_layout(
                            tl.zeros((128, 32), tl.float32), PV_MMA
                        )
                        acc1 = tle.gpu.set_layout(
                            tl.zeros((128, 32), tl.float32), PV_MMA
                        )
                        acc2 = tle.gpu.set_layout(
                            tl.zeros((128, 32), tl.float32), PV_MMA
                        )
                        acc3 = tle.gpu.set_layout(
                            tl.zeros((128, 32), tl.float32), PV_MMA
                        )
                        rden = tl.zeros((32,), tl.float32)
                        rmax = tl.full((32,), -float("inf"), tl.float32)

                        for page_idx in range(0, TOTAL_PAGES):
                            k_sm0 = tle.gpu.alloc((64, 128), tl.int8, layout=K_SHARED)
                            k_sm1 = tle.gpu.alloc((64, 128), tl.int8, layout=K_SHARED)
                            k_sm2 = tle.gpu.alloc((64, 128), tl.int8, layout=K_SHARED)
                            k_sm3 = tle.gpu.alloc((64, 128), tl.int8, layout=K_SHARED)
                            tbl_off = batch64 * TABLE_STRIDE + page_idx * 64 + tokens
                            tok = tl.load(Table + tbl_off)
                            if USE_SEL:
                                ks_raw = tl.load(Sel + tbl_off)
                                valid = ks_raw >= 0.0
                                ks = tl.where(valid, ks_raw, 0.0)
                                safe = tl.where(valid, tok, 0).to(tl.int64)
                            else:
                                valid = (tok >= 0) & (tok < CACHE_TOKENS)
                                safe = tl.where(valid, tok, 0).to(tl.int64)
                                ks = tl.load(KS + safe, mask=valid, other=0.0)
                            row_off = safe * 512
                            tle.gpu.copy(
                                KV + row_off[:, None] + 0 + d128[None, :],
                                k_sm0,
                                (64, 128),
                                mask=valid[:, None],
                                is_async=True,
                            )
                            tle.gpu.copy(
                                KV + row_off[:, None] + 128 + d128[None, :],
                                k_sm1,
                                (64, 128),
                                mask=valid[:, None],
                                is_async=True,
                            )
                            tle.gpu.copy(
                                KV + row_off[:, None] + 256 + d128[None, :],
                                k_sm2,
                                (64, 128),
                                mask=valid[:, None],
                                is_async=True,
                            )
                            tle.gpu.copy(
                                KV + row_off[:, None] + 384 + d128[None, :],
                                k_sm3,
                                (64, 128),
                                mask=valid[:, None],
                                is_async=True,
                            )
                            tle.gpu.async_commit_group()
                            tle.gpu.async_wait_group(0)
                            tle.gpu.metax.barrier()
                            qk = tle.gpu.set_layout(
                                tl.dot(
                                    tle.gpu.set_layout(k_sm0.load(), QK_OP_A),
                                    qt0,
                                    tl.zeros((64, 32), tl.int32),
                                    out_dtype=tl.int32,
                                ),
                                QK_MMA,
                            )
                            vt0 = tle.gpu.set_layout(
                                tle.gpu.set_layout(k_sm0.load(), V_LDS)
                                .reshape(64, 4, 16, 2)
                                .permute(3, 1, 2, 0)
                                .reshape(128, 64),
                                PV_OP_A,
                            )
                            tle.gpu.metax.barrier_shared()
                            if HAS_ROPE:
                                r_sm = tle.gpu.alloc(
                                    (64, 64), QR.dtype.element_ty, layout=R_SHARED
                                )
                                tle.gpu.copy(
                                    KR + safe[:, None] * 64 + d64[None, :],
                                    r_sm,
                                    (64, 64),
                                    mask=valid[:, None],
                                    is_async=True,
                                )
                                tle.gpu.async_commit_group()
                            qk = tle.gpu.set_layout(
                                tl.dot(
                                    tle.gpu.set_layout(k_sm1.load(), QK_OP_A),
                                    qt1,
                                    qk,
                                    out_dtype=tl.int32,
                                ),
                                QK_MMA,
                            )
                            qk = tle.gpu.set_layout(
                                tl.dot(
                                    tle.gpu.set_layout(k_sm2.load(), QK_OP_A),
                                    qt2,
                                    qk,
                                    out_dtype=tl.int32,
                                ),
                                QK_MMA,
                            )
                            qk = tle.gpu.set_layout(
                                tl.dot(
                                    tle.gpu.set_layout(k_sm3.load(), QK_OP_A),
                                    qt3,
                                    qk,
                                    out_dtype=tl.int32,
                                ),
                                QK_MMA,
                            )
                            if HAS_ROPE:
                                tle.gpu.async_wait_group(0)
                                tle.gpu.metax.barrier()
                                rope_s = tle.gpu.set_layout(
                                    tl.dot(
                                        tle.gpu.set_layout(r_sm.load(), ROPE_OP_A),
                                        qrt,
                                        tl.zeros((64, 32), tl.float32),
                                    ),
                                    ROPE_MMA,
                                )
                                score_f = qk.to(tl.float32) + rope_s
                            else:
                                score_f = qk.to(tl.float32)
                            scores = tl.where(
                                valid[:, None],
                                score_f * qs[None, :] * ks[:, None],
                                -float("inf"),
                            )
                            pmax = tl.max(scores, axis=0)
                            nmax = tl.maximum(rmax, pmax)
                            safe_m = tl.where(nmax == -float("inf"), 0.0, nmax)
                            probs = tl.exp2(scores - safe_m[None, :])
                            alpha = tl.exp2(rmax - safe_m)
                            rden = rden * alpha + tl.sum(probs, axis=0)
                            rmax = nmax
                            weighted = probs * ks[:, None]
                            ppeak = tl.max(weighted, axis=0)
                            pscale = tl.maximum(ppeak * (1.0 / 127.0), 1e-30)
                            q_f = weighted * (1.0 / pscale[None, :])
                            q_hi = tl.floor(q_f + 0.5).to(tl.int8)
                            q_lo = tl.floor(
                                (q_f - q_hi.to(tl.float32)) * 127.0 + 0.5
                            ).to(tl.int8)
                            tle.gpu.metax.barrier_shared()
                            p_hi_sm = tle.gpu.alloc((32, 64), tl.int8, layout=P_SHARED)
                            p_lo_sm = tle.gpu.alloc((32, 64), tl.int8, layout=P_SHARED)
                            p_hi_sm.store(tl.trans(q_hi))
                            p_lo_sm.store(tl.trans(q_lo))
                            tle.gpu.metax.barrier_shared()
                            pt_hi = tle.gpu.set_layout(
                                tl.trans(p_hi_sm.load()), PV_OP_B
                            )
                            pt_lo = tle.gpu.set_layout(
                                tl.trans(p_lo_sm.load()), PV_OP_B
                            )

                            pv0 = tle.gpu.set_layout(
                                tl.dot(
                                    vt0,
                                    pt_hi,
                                    tl.zeros((128, 32), tl.int32),
                                    out_dtype=tl.int32,
                                ),
                                PV_MMA,
                            ).to(tl.float32) + tle.gpu.set_layout(
                                tl.dot(
                                    vt0,
                                    pt_lo,
                                    tl.zeros((128, 32), tl.int32),
                                    out_dtype=tl.int32,
                                ),
                                PV_MMA,
                            ).to(
                                tl.float32
                            ) * (
                                1.0 / 127.0
                            )
                            acc0 = acc0 * alpha[None, :] + pv0 * pscale[None, :]

                            vt1 = tle.gpu.set_layout(
                                tle.gpu.set_layout(k_sm1.load(), V_LDS)
                                .reshape(64, 4, 16, 2)
                                .permute(3, 1, 2, 0)
                                .reshape(128, 64),
                                PV_OP_A,
                            )
                            pv1 = tle.gpu.set_layout(
                                tl.dot(
                                    vt1,
                                    pt_hi,
                                    tl.zeros((128, 32), tl.int32),
                                    out_dtype=tl.int32,
                                ),
                                PV_MMA,
                            ).to(tl.float32) + tle.gpu.set_layout(
                                tl.dot(
                                    vt1,
                                    pt_lo,
                                    tl.zeros((128, 32), tl.int32),
                                    out_dtype=tl.int32,
                                ),
                                PV_MMA,
                            ).to(
                                tl.float32
                            ) * (
                                1.0 / 127.0
                            )
                            acc1 = acc1 * alpha[None, :] + pv1 * pscale[None, :]

                            vt2 = tle.gpu.set_layout(
                                tle.gpu.set_layout(k_sm2.load(), V_LDS)
                                .reshape(64, 4, 16, 2)
                                .permute(3, 1, 2, 0)
                                .reshape(128, 64),
                                PV_OP_A,
                            )
                            pv2 = tle.gpu.set_layout(
                                tl.dot(
                                    vt2,
                                    pt_hi,
                                    tl.zeros((128, 32), tl.int32),
                                    out_dtype=tl.int32,
                                ),
                                PV_MMA,
                            ).to(tl.float32) + tle.gpu.set_layout(
                                tl.dot(
                                    vt2,
                                    pt_lo,
                                    tl.zeros((128, 32), tl.int32),
                                    out_dtype=tl.int32,
                                ),
                                PV_MMA,
                            ).to(
                                tl.float32
                            ) * (
                                1.0 / 127.0
                            )
                            acc2 = acc2 * alpha[None, :] + pv2 * pscale[None, :]

                            vt3 = tle.gpu.set_layout(
                                tle.gpu.set_layout(k_sm3.load(), V_LDS)
                                .reshape(64, 4, 16, 2)
                                .permute(3, 1, 2, 0)
                                .reshape(128, 64),
                                PV_OP_A,
                            )
                            pv3 = tle.gpu.set_layout(
                                tl.dot(
                                    vt3,
                                    pt_hi,
                                    tl.zeros((128, 32), tl.int32),
                                    out_dtype=tl.int32,
                                ),
                                PV_MMA,
                            ).to(tl.float32) + tle.gpu.set_layout(
                                tl.dot(
                                    vt3,
                                    pt_lo,
                                    tl.zeros((128, 32), tl.int32),
                                    out_dtype=tl.int32,
                                ),
                                PV_MMA,
                            ).to(
                                tl.float32
                            ) * (
                                1.0 / 127.0
                            )
                            acc3 = acc3 * alpha[None, :] + pv3 * pscale[None, :]
                            tle.gpu.metax.barrier_shared()

                        inv_den = 1.0 / tl.where(rden > 0.0, rden, 1.0)
                        tl.store(
                            Output + q_row[None, :] * 512 + 0 + d128[:, None],
                            (acc0 * inv_den[None, :])
                            .to(Output.dtype.element_ty)
                            .reshape(2, 4, 16, 32)
                            .permute(1, 2, 0, 3)
                            .reshape(128, 32),
                        )
                        tl.store(
                            Output + q_row[None, :] * 512 + 128 + d128[:, None],
                            (acc1 * inv_den[None, :])
                            .to(Output.dtype.element_ty)
                            .reshape(2, 4, 16, 32)
                            .permute(1, 2, 0, 3)
                            .reshape(128, 32),
                        )
                        tl.store(
                            Output + q_row[None, :] * 512 + 256 + d128[:, None],
                            (acc2 * inv_den[None, :])
                            .to(Output.dtype.element_ty)
                            .reshape(2, 4, 16, 32)
                            .permute(1, 2, 0, 3)
                            .reshape(128, 32),
                        )
                        tl.store(
                            Output + q_row[None, :] * 512 + 384 + d128[:, None],
                            (acc3 * inv_den[None, :])
                            .to(Output.dtype.element_ty)
                            .reshape(2, 4, 16, 32)
                            .permute(1, 2, 0, 3)
                            .reshape(128, 32),
                        )
                        tl.store(
                            LSE + q_row,
                            tl.where(
                                rden > 0.0,
                                rmax * 0.6931471805599453 + tl.log(rden),
                                float("inf"),
                            ),
                        )

                    # Clear flag in-place for CUDA Graph replays.
                    tl.store(RowBad + batch, 0)
