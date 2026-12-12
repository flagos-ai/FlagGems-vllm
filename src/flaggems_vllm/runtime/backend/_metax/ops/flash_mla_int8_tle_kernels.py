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

"""Pure FlagTree#1834 CommonIR TLE kernels shared by MetaX INT8 FlashMLA."""

import triton
import triton.language as tl

try:
    import triton.experimental.tle.language as tle
except ImportError:  # pragma: no cover - non-FlagTree Triton builds
    tle = None

from flaggems_vllm.utils import libentry


@libentry()
@triton.jit
def scores_tle_kernel(
    Q,
    QR,
    KV,
    KR,
    QS,
    KS,
    SelScales,
    Table,
    Lengths,
    BatchOrder,
    ScoresU16,
    PageExp,
    SplitStats,
    GlobalExp,
    OutputScale,
    LSE,
    RowBad,
    B_OFFSET,
    TABLE_STRIDE: tl.constexpr,
    H: tl.constexpr,
    SQ: tl.constexpr,
    CAP: tl.constexpr,
    CACHE_TOKENS: tl.constexpr,
    SPLITS: tl.constexpr,
    SCALE_LOG2: tl.constexpr,
    IS_SPARSE: tl.constexpr,
    RAW_INDICES: tl.constexpr,
    HAS_ROPE: tl.constexpr,
    CAUSAL: tl.constexpr,
    DIRECT_EXP: tl.constexpr,
    REPAIR_ONLY: tl.constexpr,
    HAS_BATCH_ORDER: tl.constexpr,
    USE_SEL: tl.constexpr,
    QK_MMA: tl.constexpr,
    ROPE_MMA: tl.constexpr,
    QT_COPY: tl.constexpr,
    QRT_COPY: tl.constexpr,
    K_SHARED: tl.constexpr,
    R_SHARED: tl.constexpr,
    U16_STORE: tl.constexpr,
    PE_LIN: tl.constexpr,
    I32_ADDR: tl.constexpr = False,
):
    split = tl.program_id(0)
    head_tile = tl.program_id(1)
    local_b = tl.program_id(2)
    if REPAIR_ONLY:
        bad_idx = (split * tl.num_programs(2) + local_b) * tl.num_programs(
            1
        ) + head_tile
        if tl.load(RowBad + bad_idx) == 0:
            return
    if HAS_BATCH_ORDER:
        batch = tl.load(BatchOrder + local_b + B_OFFSET)
    else:
        batch = local_b + B_OFFSET
    ws_b = local_b
    merged: tl.constexpr = H * SQ
    heads = head_tile * 64 + tl.arange(0, 64)
    q_row = (
        (batch * merged + heads) if I32_ADDR else (batch.to(tl.int64) * merged + heads)
    )
    d128 = tl.arange(0, 128)
    d64 = tl.arange(0, 64)
    tokens = tl.arange(0, 64)
    QK_OP_A: tl.constexpr = tle.gpu.metax.DotOperandEncoding(0, QK_MMA)
    QK_OP_B: tl.constexpr = tle.gpu.metax.DotOperandEncoding(1, QK_MMA)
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
    if HAS_ROPE:
        ROPE_OP_A: tl.constexpr = tle.gpu.metax.DotOperandEncoding(0, ROPE_MMA)
        ROPE_OP_B: tl.constexpr = tle.gpu.metax.DotOperandEncoding(1, ROPE_MMA)
        qrt = tle.gpu.set_layout(
            tl.load(
                tle.gpu.set_layout(QR + q_row[None, :] * 64 + d64[:, None], QRT_COPY)
            ),
            ROPE_OP_B,
        )
    qs = tl.load(QS + q_row) * SCALE_LOG2
    if IS_SPARSE and RAW_INDICES:
        length = CAP
        pages: tl.constexpr = CAP // 64
    else:
        length = tl.load(Lengths + batch)
        pages = tl.cdiv(length, 64)
    if CAUSAL:
        bound = tl.maximum(length - SQ + (heads // H) + 1, 0)
    max_pages: tl.constexpr = CAP // 64
    if SPLITS == 1:
        begin = 0
        end = pages
    else:
        begin = pages * split // SPLITS
        end = pages * (split + 1) // SPLITS

    k_sm1 = tle.gpu.alloc((64, 128), tl.int8, layout=K_SHARED)
    if DIRECT_EXP:
        split_den = tl.zeros((64,), tl.float32)
        split_tot_exp = tl.full((64,), -1000000.0, tl.float32)
    else:
        split_max = tl.full((64,), -float("inf"), tl.float32)
        split_tot_exp = tl.full((64,), -1000000.0, tl.float32)
        split_den = tl.zeros((64,), tl.float32)

    for page_idx in range(begin, end):
        k_sm0 = tle.gpu.alloc((64, 128), tl.int8, layout=K_SHARED)
        if IS_SPARSE:
            tbl_idx = (
                (batch * TABLE_STRIDE + page_idx * 64 + tokens)
                if I32_ADDR
                else (batch.to(tl.int64) * TABLE_STRIDE + page_idx * 64 + tokens)
            )
            if RAW_INDICES:
                tok = tl.load(Table + tbl_idx)
                if USE_SEL:
                    ks_raw = tl.load(SelScales + tbl_idx)
                    valid = ks_raw >= 0.0
                    ks = tl.where(valid, ks_raw, 0.0)
                    safe = tl.where(valid, tok, 0)
                else:
                    valid = (tok >= 0) & (tok < CACHE_TOKENS)
                    safe = tl.where(valid, tok, 0)
                    ks = tl.load(
                        KS + (safe if I32_ADDR else safe.to(tl.int64)),
                        mask=valid,
                        other=0.0,
                    )
            else:
                valid = page_idx * 64 + tokens < length
                tok = tl.load(Table + tbl_idx, mask=valid, other=0)
                safe = tl.where(valid, tok, 0)
                ks = tl.load(
                    KS + (safe if I32_ADDR else safe.to(tl.int64)),
                    mask=valid,
                    other=0.0,
                )
            safe_idx = safe if I32_ADDR else safe.to(tl.int64)
            row_off = safe_idx * 512
        else:
            pg_off = (
                (batch * TABLE_STRIDE + page_idx)
                if I32_ADDR
                else (batch.to(tl.int64) * TABLE_STRIDE + page_idx)
            )
            pg = tl.load(Table + pg_off)
            pg_idx = pg if I32_ADDR else pg.to(tl.int64)
            valid = page_idx * 64 + tokens < length
            row_off = (pg_idx * 64 + tokens) * 512
            ks = tl.load(KS + pg_idx * 64 + tokens, mask=valid, other=0.0)
        tle.gpu.copy(
            KV + row_off[:, None] + 0 + d128[None, :],
            k_sm0,
            (64, 128),
            mask=valid[:, None],
            is_async=True,
        )
        tle.gpu.async_commit_group()
        tle.gpu.copy(
            KV + row_off[:, None] + 128 + d128[None, :],
            k_sm1,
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
                tl.zeros((64, 64), tl.int32),
                out_dtype=tl.int32,
            ),
            QK_MMA,
        )
        tle.gpu.metax.barrier_shared()
        tle.gpu.copy(
            KV + row_off[:, None] + 256 + d128[None, :],
            k_sm0,
            (64, 128),
            mask=valid[:, None],
            is_async=True,
        )
        tle.gpu.async_commit_group()
        tle.gpu.async_wait_group(1)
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
        tle.gpu.copy(
            KV + row_off[:, None] + 384 + d128[None, :],
            k_sm1,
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
                qt2,
                qk,
                out_dtype=tl.int32,
            ),
            QK_MMA,
        )
        if HAS_ROPE:
            tle.gpu.metax.barrier_shared()
            r_sm = tle.gpu.alloc((64, 64), QR.dtype.element_ty, layout=R_SHARED)
            if IS_SPARSE:
                tle.gpu.copy(
                    KR + safe_idx[:, None] * 64 + d64[None, :],
                    r_sm,
                    (64, 64),
                    mask=valid[:, None],
                    is_async=True,
                )
            else:
                tle.gpu.copy(
                    KR + (pg_idx * 64 + tokens[:, None]) * 64 + d64[None, :],
                    r_sm,
                    (64, 64),
                    mask=valid[:, None],
                    is_async=True,
                )
            tle.gpu.async_commit_group()
            tle.gpu.async_wait_group(1)
            tle.gpu.metax.barrier()
        else:
            tle.gpu.async_wait_group(0)
            tle.gpu.metax.barrier()
        qk = tle.gpu.set_layout(
            tl.dot(
                tle.gpu.set_layout(k_sm1.load(), QK_OP_A),
                qt3,
                qk,
                out_dtype=tl.int32,
            ),
            QK_MMA,
        )
        if HAS_ROPE:
            tle.gpu.async_wait_group(0)
            tle.gpu.metax.barrier()
            score_f = tle.gpu.set_layout(
                tl.dot(
                    tle.gpu.set_layout(r_sm.load(), ROPE_OP_A),
                    qrt,
                    tle.gpu.set_layout(qk.to(tl.float32), ROPE_MMA),
                ),
                ROPE_MMA,
            )
            tle.gpu.metax.barrier_shared()
        else:
            tle.gpu.metax.barrier_shared()
            score_f = qk.to(tl.float32)
        if CAUSAL:
            attend = (page_idx * 64 + tokens[:, None]) < bound[None, :]
            scores = tl.where(
                attend, score_f * qs[None, :] * ks[:, None], -float("inf")
            )
        else:
            scores = tl.where(
                valid[:, None], score_f * qs[None, :] * ks[:, None], -float("inf")
            )
        c_off = (
            ((heads[None, :] // 16) * 16 + (tokens[:, None] // 4)) * 16
            + (heads[None, :] % 16)
        ) * 4 + (tokens[:, None] % 4)
        ws_page = (
            (ws_b * max_pages + page_idx)
            if I32_ADDR
            else (ws_b.to(tl.int64) * max_pages + page_idx)
        )
        page_base = ws_page * merged * 64
        pe_ptr = tle.gpu.set_layout(
            PageExp + ws_page * merged + heads,
            PE_LIN,
        )
        if DIRECT_EXP:
            probs = tl.exp2(scores)
            split_den += tl.sum(probs, axis=0)
            weighted = probs * ks[:, None]
            ppeak = tl.max(weighted, axis=0)
            bits = ppeak.to(tl.uint32, bitcast=True)
            exp_i = tl.maximum(((bits + 0x00020000) >> 23).to(tl.int32) - 141, -100)
            inv_ps = (((127 - exp_i).to(tl.uint32)) << 23).to(tl.float32, bitcast=True)
            u16 = (weighted * inv_ps[None, :] + 0.5).to(tl.uint16)
            tl.store(tle.gpu.set_layout(ScoresU16 + page_base + c_off, U16_STORE), u16)
            tl.store(pe_ptr, exp_i)
            split_tot_exp = tl.maximum(split_tot_exp, exp_i.to(tl.float32))
        else:
            pmax_raw = tl.max(scores, axis=0)
            has_valid = pmax_raw > -1e30
            safe_raw = tl.where(has_valid, pmax_raw, 0.0)
            xi = safe_raw.to(tl.int32)
            pmax_i = xi + (safe_raw > xi.to(tl.float32)).to(tl.int32)
            safe_pmax = pmax_i.to(tl.float32)
            pmax = tl.where(has_valid, safe_pmax, -float("inf"))
            probs = tl.exp2(scores - safe_pmax[None, :])
            psum = tl.sum(probs, axis=0)
            weighted = probs * ks[:, None]
            ppeak = tl.max(weighted, axis=0)
            bits = ppeak.to(tl.uint32, bitcast=True)
            exp_i = tl.maximum(((bits + 0x00020000) >> 23).to(tl.int32) - 141, -100)
            inv_ps = (((127 - exp_i).to(tl.uint32)) << 23).to(tl.float32, bitcast=True)
            u16 = (weighted * inv_ps[None, :] + 0.5).to(tl.uint16)
            tl.store(tle.gpu.set_layout(ScoresU16 + page_base + c_off, U16_STORE), u16)
            tot_exp_i = tl.where(has_valid, pmax_i + exp_i, -1000000)
            tl.store(pe_ptr, tot_exp_i)
            raised = tl.maximum(split_max, pmax)
            safe_r = tl.where(raised == -float("inf"), 0.0, raised)
            split_den = split_den * tl.exp2(split_max - safe_r) + psum * tl.exp2(
                pmax - safe_r
            )
            split_tot_exp = tl.maximum(split_tot_exp, tot_exp_i.to(tl.float32))
            split_max = raised

    sp_ep = tl.program_id(0)
    ht_ep = tl.program_id(1)
    lb_ep = tl.program_id(2)
    h_ep = ht_ep * 64 + tl.arange(0, 64)
    if SPLITS == 1:
        b_ep = (
            tl.load(BatchOrder + lb_ep + B_OFFSET)
            if HAS_BATCH_ORDER
            else (lb_ep + B_OFFSET)
        )
        if DIRECT_EXP:
            g_exp_i = tl.maximum(split_tot_exp, -100.0).to(tl.int32)
            osc = tl.exp2(g_exp_i.to(tl.float32)) / tl.where(
                split_den > 0.0, split_den, 1.0
            )
            lse = tl.where(split_den > 0.0, tl.log(split_den), float("inf"))
            bad_head = (split_tot_exp > -999999.0) & (
                (split_den <= 1e-3)
                | (split_den >= 1e14)
                | (split_den != split_den)
                | (split_tot_exp > 80.0)
                | (split_tot_exp < -80.0)
            )
            bad_ptr = RowBad + lb_ep * tl.num_programs(1) + ht_ep
            tl.store(
                tle.gpu.set_layout(bad_ptr + tl.zeros((64,), tl.int32), PE_LIN),
                tl.full((64,), 1, tl.int32),
                mask=bad_head,
            )
        else:
            safe_g = tl.where(split_max == -float("inf"), 0.0, split_max)
            g_exp_i = tl.maximum(split_tot_exp, safe_g - 100.0).to(tl.int32)
            osc = tl.exp2(g_exp_i.to(tl.float32) - safe_g) / tl.where(
                split_den > 0.0, split_den, 1.0
            )
            lse = tl.where(
                split_den > 0.0,
                split_max * 0.6931471805599453 + tl.log(split_den),
                float("inf"),
            )
            if REPAIR_ONLY:
                tl.store(RowBad + lb_ep * tl.num_programs(1) + ht_ep, 0)
        tl.store(
            tle.gpu.set_layout(GlobalExp + lb_ep.to(tl.int64) * merged + h_ep, PE_LIN),
            g_exp_i,
        )
        tl.store(
            tle.gpu.set_layout(
                OutputScale + lb_ep.to(tl.int64) * merged + h_ep, PE_LIN
            ),
            osc,
        )
        tl.store(
            tle.gpu.set_layout(
                LSE + (b_ep.to(tl.int64) * H + h_ep % H) * SQ + h_ep // H, PE_LIN
            ),
            lse,
        )
    else:
        st_off = (lb_ep.to(tl.int64) * SPLITS + sp_ep) * 3 * merged + h_ep
        if DIRECT_EXP:
            smax = tl.where(split_den > 0.0, 0.0, -float("inf"))
            tl.store(tle.gpu.set_layout(SplitStats + st_off, PE_LIN), smax)
            tl.store(
                tle.gpu.set_layout(SplitStats + st_off + merged, PE_LIN), split_tot_exp
            )
            tl.store(
                tle.gpu.set_layout(SplitStats + st_off + 2 * merged, PE_LIN), split_den
            )
            bad_head = (split_tot_exp > -999999.0) & (
                (split_den <= 1e-3)
                | (split_den >= 1e14)
                | (split_den != split_den)
                | (split_tot_exp > 80.0)
                | (split_tot_exp < -80.0)
            )
            bad_ptr = (
                RowBad
                + (sp_ep * tl.num_programs(2) + lb_ep) * tl.num_programs(1)
                + ht_ep
            )
            tl.store(
                tle.gpu.set_layout(bad_ptr + tl.zeros((64,), tl.int32), PE_LIN),
                tl.full((64,), 1, tl.int32),
                mask=bad_head,
            )
        else:
            tl.store(tle.gpu.set_layout(SplitStats + st_off, PE_LIN), split_max)
            tl.store(
                tle.gpu.set_layout(SplitStats + st_off + merged, PE_LIN), split_tot_exp
            )
            tl.store(
                tle.gpu.set_layout(SplitStats + st_off + 2 * merged, PE_LIN), split_den
            )
            if REPAIR_ONLY:
                bad_idx = (sp_ep * tl.num_programs(2) + lb_ep) * tl.num_programs(
                    1
                ) + ht_ep
                tl.store(RowBad + bad_idx, 0)


@triton.jit
def _load_rebase_p32_swar(
    ScoresU32,
    PageExp,
    g_exp,
    ws_b,
    page_idx,
    max_pages,
    merged,
    heads,
    c_off_u32,
    U32_LOAD: tl.constexpr,
    I32_ADDR: tl.constexpr = False,
):
    ws_page = (
        (ws_b * max_pages + page_idx)
        if I32_ADDR
        else (ws_b.to(tl.int64) * max_pages + page_idx)
    )
    page_base_u32 = ws_page * merged * 32
    packed = tl.load(
        tle.gpu.set_layout(ScoresU32 + page_base_u32 + c_off_u32, U32_LOAD)
    )
    p_exp = tl.load(PageExp + ws_page * merged + heads)
    shift = tl.minimum(tl.maximum(g_exp - p_exp, 0), 16).to(tl.uint32)
    bias = ((1 << shift) >> 1) * 0x10001
    mask = (0xFFFF >> shift) * 0x10001
    val = ((packed + bias[:, None]) >> shift[:, None]) & mask[:, None]
    reb = val + 0x00800080
    p_hi = tl.join((reb >> 8).to(tl.int8), (reb >> 24).to(tl.int8)).reshape(64, 64)
    p_lo = tl.join(val.to(tl.int8), (val >> 16).to(tl.int8)).reshape(64, 64)
    return p_hi, p_lo


@triton.jit
def _load_kv_page_rows(
    Table,
    batch,
    page_idx,
    tokens,
    length,
    TABLE_STRIDE: tl.constexpr,
    CACHE_TOKENS: tl.constexpr,
    IS_SPARSE: tl.constexpr,
    RAW_INDICES: tl.constexpr,
    I32_ADDR: tl.constexpr = False,
):
    if IS_SPARSE and RAW_INDICES:
        tbl_off = (
            (batch * TABLE_STRIDE + page_idx * 64 + tokens)
            if I32_ADDR
            else (batch.to(tl.int64) * TABLE_STRIDE + page_idx * 64 + tokens)
        )
        tok = tl.load(Table + tbl_off)
        valid = (tok >= 0) & (tok < CACHE_TOKENS)
        safe = tl.where(valid, tok, 0)
        return (safe if I32_ADDR else safe.to(tl.int64)) * 512, valid
    if IS_SPARSE:
        tbl_off = (
            (batch * TABLE_STRIDE + page_idx * 64 + tokens)
            if I32_ADDR
            else (batch.to(tl.int64) * TABLE_STRIDE + page_idx * 64 + tokens)
        )
        valid = page_idx * 64 + tokens < length
        tok = tl.load(Table + tbl_off, mask=valid, other=0)
        safe = tl.where(valid, tok, 0)
        return (safe if I32_ADDR else safe.to(tl.int64)) * 512, valid
    pg_off = (
        (batch * TABLE_STRIDE + page_idx)
        if I32_ADDR
        else (batch.to(tl.int64) * TABLE_STRIDE + page_idx)
    )
    pg = tl.load(Table + pg_off)
    pg_idx = pg if I32_ADDR else pg.to(tl.int64)
    valid = page_idx * 64 + tokens < length
    return (pg_idx * 64 + tokens) * 512, valid


@libentry()
@triton.jit
def values_tle_db_swar_kernel(
    KV,
    Table,
    Lengths,
    BatchOrder,
    ScoresU32,
    PageExp,
    SplitStats,
    GlobalExp,
    OutputScale,
    Output,
    LSE,
    Partial,
    B_OFFSET,
    B_CHUNK,
    TABLE_STRIDE: tl.constexpr,
    H: tl.constexpr,
    SQ: tl.constexpr,
    CAP: tl.constexpr,
    CACHE_TOKENS: tl.constexpr,
    SPLITS: tl.constexpr,
    VDIM: tl.constexpr,
    IS_SPARSE: tl.constexpr,
    RAW_INDICES: tl.constexpr,
    HAS_BATCH_ORDER: tl.constexpr,
    FOLD_SC_SPLITS: tl.constexpr,
    PV_MMA: tl.constexpr,
    K_SHARED: tl.constexpr,
    V_LDS: tl.constexpr,
    P_SHARED: tl.constexpr,
    U32_LOAD: tl.constexpr,
    I32_ADDR: tl.constexpr = False,
):
    v_tile = tl.program_id(0)
    head_tile = tl.program_id(1)
    job = tl.program_id(2)
    local_b = job // SPLITS
    split = job % SPLITS
    batch = (
        tl.load(BatchOrder + local_b + B_OFFSET)
        if HAS_BATCH_ORDER
        else (local_b + B_OFFSET)
    )
    ws_b = local_b
    merged: tl.constexpr = H * SQ
    WM: tl.constexpr = VDIM // 64
    heads = head_tile * 64 + tl.arange(0, 64)
    tokens = tl.arange(0, 64)
    dims = v_tile * VDIM + tl.arange(0, VDIM)
    tok_pairs = tl.arange(0, 32)
    PV_OP_A: tl.constexpr = tle.gpu.metax.DotOperandEncoding(0, PV_MMA)
    PV_OP_B: tl.constexpr = tle.gpu.metax.DotOperandEncoding(1, PV_MMA)
    if IS_SPARSE and RAW_INDICES:
        length = CAP
        pages: tl.constexpr = CAP // 64
    else:
        length = tl.load(Lengths + batch)
        pages = tl.cdiv(length, 64)
    if SPLITS == 1:
        begin = 0
        end = pages
    else:
        begin = pages * split // SPLITS
        end = pages * (split + 1) // SPLITS
    max_pages: tl.constexpr = CAP // 64

    if FOLD_SC_SPLITS > 0:
        gmax = tl.full((64,), -float("inf"), tl.float32)
        gte = tl.full((64,), -1000000.0, tl.float32)
        for s in range(FOLD_SC_SPLITS):
            st = (ws_b.to(tl.int64) * FOLD_SC_SPLITS + s) * 3 * merged + heads
            gmax = tl.maximum(gmax, tl.load(SplitStats + st))
            gte = tl.maximum(gte, tl.load(SplitStats + st + merged))
        safe = tl.where(gmax == -float("inf"), 0.0, gmax)
        g_exp = tl.maximum(gte, safe - 100.0).to(tl.int32)
        if SPLITS == 1:
            den = tl.zeros((64,), tl.float32)
            for s in range(FOLD_SC_SPLITS):
                st = (ws_b.to(tl.int64) * FOLD_SC_SPLITS + s) * 3 * merged + heads
                den += tl.load(SplitStats + st + 2 * merged) * tl.exp2(
                    tl.load(SplitStats + st) - safe
                )
            osc_folded = tl.exp2(g_exp.to(tl.float32) - safe) / tl.where(
                den > 0.0, den, 1.0
            )
            if v_tile == 0:
                lse = tl.where(
                    den > 0.0, gmax * 0.6931471805599453 + tl.log(den), float("inf")
                )
                tl.store(
                    LSE + (batch.to(tl.int64) * H + heads % H) * SQ + heads // H, lse
                )
        elif split == 0 and v_tile == 0:
            den = tl.zeros((64,), tl.float32)
            for s in range(FOLD_SC_SPLITS):
                st = (ws_b.to(tl.int64) * FOLD_SC_SPLITS + s) * 3 * merged + heads
                den += tl.load(SplitStats + st + 2 * merged) * tl.exp2(
                    tl.load(SplitStats + st) - safe
                )
            osc_store = tl.exp2(g_exp.to(tl.float32) - safe) / tl.where(
                den > 0.0, den, 1.0
            )
            lse = tl.where(
                den > 0.0, gmax * 0.6931471805599453 + tl.log(den), float("inf")
            )
            tl.store(OutputScale + ws_b.to(tl.int64) * merged + heads, osc_store)
            tl.store(LSE + (batch.to(tl.int64) * H + heads % H) * SQ + heads // H, lse)
    else:
        g_exp = tl.load(
            GlobalExp
            + (
                (ws_b * merged + heads)
                if I32_ADDR
                else (ws_b.to(tl.int64) * merged + heads)
            )
        )

    v_sm = tle.gpu.alloc((64, VDIM), tl.int8, layout=K_SHARED)
    p_hi0 = tle.gpu.alloc((64, 64), tl.int8, layout=P_SHARED)
    p_lo0 = tle.gpu.alloc((64, 64), tl.int8, layout=P_SHARED)
    p_hi1 = tle.gpu.alloc((64, 64), tl.int8, layout=P_SHARED)
    p_lo1 = tle.gpu.alloc((64, 64), tl.int8, layout=P_SHARED)
    acc_hi = tle.gpu.set_layout(tl.zeros((VDIM, 64), tl.int32), PV_MMA)
    acc_lo = tle.gpu.set_layout(tl.zeros((VDIM, 64), tl.int32), PV_MMA)
    c_off_u32 = (
        ((heads[:, None] // 16) * 16 + (tok_pairs[None, :] // 2)) * 16
        + (heads[:, None] % 16)
    ) * 2 + (tok_pairs[None, :] % 2)

    if begin < end:
        row0, val0 = _load_kv_page_rows(
            Table,
            batch,
            begin,
            tokens,
            length,
            TABLE_STRIDE,
            CACHE_TOKENS,
            IS_SPARSE,
            RAW_INDICES,
            I32_ADDR,
        )
        tle.gpu.copy(
            KV + row0[:, None] + dims[None, :],
            v_sm,
            (64, VDIM),
            mask=val0[:, None],
            is_async=True,
        )
        tle.gpu.async_commit_group()
        hi_f, lo_f = _load_rebase_p32_swar(
            ScoresU32,
            PageExp,
            g_exp,
            ws_b,
            begin,
            max_pages,
            merged,
            heads,
            c_off_u32,
            U32_LOAD,
            I32_ADDR,
        )
        p_hi0.store(hi_f)
        p_lo0.store(lo_f)
        tle.gpu.async_wait_group(0)
        tle.gpu.metax.barrier()

    p_idx = begin
    while p_idx < end:
        has1 = p_idx + 1 < end
        nxt1 = tl.where(has1, p_idx + 1, p_idx)
        vt_op = tle.gpu.set_layout(
            tle.gpu.set_layout(v_sm.load(), V_LDS)
            .reshape(64, WM, 16, 4)
            .permute(3, 1, 2, 0)
            .reshape(VDIM, 64),
            PV_OP_A,
        )
        tle.gpu.metax.barrier_shared()
        if has1:
            row1, val1 = _load_kv_page_rows(
                Table,
                batch,
                nxt1,
                tokens,
                length,
                TABLE_STRIDE,
                CACHE_TOKENS,
                IS_SPARSE,
                RAW_INDICES,
                I32_ADDR,
            )
            tle.gpu.copy(
                KV + row1[:, None] + dims[None, :],
                v_sm,
                (64, VDIM),
                mask=val1[:, None],
                is_async=True,
            )
            tle.gpu.async_commit_group()
        pt_hi = tle.gpu.set_layout(tl.trans(p_hi0.load()), PV_OP_B)
        pt_lo = tle.gpu.set_layout(tl.trans(p_lo0.load()), PV_OP_B)
        tle.gpu.metax.iglp(0)
        acc_hi = tle.gpu.set_layout(
            tl.dot(vt_op, pt_hi, acc_hi, out_dtype=tl.int32), PV_MMA
        )
        acc_lo = tle.gpu.set_layout(
            tl.dot(vt_op, pt_lo, acc_lo, out_dtype=tl.int32), PV_MMA
        )
        if has1:
            hi_n, lo_n = _load_rebase_p32_swar(
                ScoresU32,
                PageExp,
                g_exp,
                ws_b,
                nxt1,
                max_pages,
                merged,
                heads,
                c_off_u32,
                U32_LOAD,
                I32_ADDR,
            )
            p_hi1.store(hi_n)
            p_lo1.store(lo_n)
            tle.gpu.async_wait_group(0)
            tle.gpu.metax.barrier()
            has2 = p_idx + 2 < end
            nxt2 = tl.where(has2, p_idx + 2, nxt1)
            vt_op2 = tle.gpu.set_layout(
                tle.gpu.set_layout(v_sm.load(), V_LDS)
                .reshape(64, WM, 16, 4)
                .permute(3, 1, 2, 0)
                .reshape(VDIM, 64),
                PV_OP_A,
            )
            tle.gpu.metax.barrier_shared()
            if has2:
                row2, val2 = _load_kv_page_rows(
                    Table,
                    batch,
                    nxt2,
                    tokens,
                    length,
                    TABLE_STRIDE,
                    CACHE_TOKENS,
                    IS_SPARSE,
                    RAW_INDICES,
                    I32_ADDR,
                )
                tle.gpu.copy(
                    KV + row2[:, None] + dims[None, :],
                    v_sm,
                    (64, VDIM),
                    mask=val2[:, None],
                    is_async=True,
                )
                tle.gpu.async_commit_group()
            pt_hi2 = tle.gpu.set_layout(tl.trans(p_hi1.load()), PV_OP_B)
            pt_lo2 = tle.gpu.set_layout(tl.trans(p_lo1.load()), PV_OP_B)
            tle.gpu.metax.iglp(0)
            acc_hi = tle.gpu.set_layout(
                tl.dot(vt_op2, pt_hi2, acc_hi, out_dtype=tl.int32), PV_MMA
            )
            acc_lo = tle.gpu.set_layout(
                tl.dot(vt_op2, pt_lo2, acc_lo, out_dtype=tl.int32), PV_MMA
            )
            if has2:
                hi_n2, lo_n2 = _load_rebase_p32_swar(
                    ScoresU32,
                    PageExp,
                    g_exp,
                    ws_b,
                    nxt2,
                    max_pages,
                    merged,
                    heads,
                    c_off_u32,
                    U32_LOAD,
                    I32_ADDR,
                )
                p_hi0.store(hi_n2)
                p_lo0.store(lo_n2)
                tle.gpu.async_wait_group(0)
                tle.gpu.metax.barrier()
        p_idx += 2

    out_f = acc_hi.to(tl.float32) * 256.0 + acc_lo.to(tl.float32)
    if SPLITS == 1:
        osc = (
            osc_folded
            if FOLD_SC_SPLITS > 0
            else tl.load(
                OutputScale
                + (
                    (ws_b * merged + heads)
                    if I32_ADDR
                    else (ws_b.to(tl.int64) * merged + heads)
                )
            )
        )
        out_t = (
            (out_f * osc[None, :])
            .to(Output.dtype.element_ty)
            .reshape(4, WM, 16, 64)
            .permute(1, 2, 0, 3)
            .reshape(VDIM, 64)
        )
        tl.store(
            Output
            + (batch.to(tl.int64) * merged + heads[None, :]) * 512
            + dims[:, None],
            out_t,
        )
    else:
        tl.store(
            Partial
            + ((split.to(tl.int64) * B_CHUNK + ws_b) * merged + heads[None, :]) * 512
            + dims[:, None],
            out_f,
        )


@libentry()
@triton.jit
def fused_tle_32kb_w4_kernel(
    Q,
    QR,
    KV,
    KR,
    QS,
    KS,
    SelScales,
    Table,
    Lengths,
    BatchOrder,
    Output,
    LSE,
    Partial,
    SplitStats,
    TABLE_STRIDE: tl.constexpr,
    B: tl.constexpr,
    H: tl.constexpr,
    SQ: tl.constexpr,
    CAP: tl.constexpr,
    CACHE_TOKENS: tl.constexpr,
    SPLITS: tl.constexpr,
    SCALE_LOG2: tl.constexpr,
    BH: tl.constexpr,
    IS_SPARSE: tl.constexpr,
    RAW_INDICES: tl.constexpr,
    HAS_ROPE: tl.constexpr,
    CAUSAL: tl.constexpr,
    HAS_BATCH_ORDER: tl.constexpr,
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
    EXACT_STEP: tl.constexpr = 0,
):
    head_tile = tl.program_id(0)
    split = tl.program_id(1)
    raw_b = tl.program_id(2)
    batch = tl.load(BatchOrder + raw_b) if HAS_BATCH_ORDER else raw_b
    merged: tl.constexpr = H * SQ
    heads = head_tile * BH + tl.arange(0, BH)
    q_row0 = batch.to(tl.int64) * merged + heads
    d128 = tl.arange(0, 128)
    d64 = tl.arange(0, 64)
    tokens = tl.arange(0, 64)
    WM_PV: tl.constexpr = 4
    MT_PV: tl.constexpr = 2
    QK_OP_A: tl.constexpr = tle.gpu.metax.DotOperandEncoding(0, QK_MMA)
    QK_OP_B: tl.constexpr = tle.gpu.metax.DotOperandEncoding(1, QK_MMA)
    PV_OP_A: tl.constexpr = tle.gpu.metax.DotOperandEncoding(0, PV_MMA)
    PV_OP_B: tl.constexpr = tle.gpu.metax.DotOperandEncoding(1, PV_MMA)
    qt0 = tle.gpu.set_layout(
        tl.load(
            tle.gpu.set_layout(Q + q_row0[None, :] * 512 + 0 + d128[:, None], QT_COPY)
        ),
        QK_OP_B,
    )
    qt1 = tle.gpu.set_layout(
        tl.load(
            tle.gpu.set_layout(Q + q_row0[None, :] * 512 + 128 + d128[:, None], QT_COPY)
        ),
        QK_OP_B,
    )
    qt2 = tle.gpu.set_layout(
        tl.load(
            tle.gpu.set_layout(Q + q_row0[None, :] * 512 + 256 + d128[:, None], QT_COPY)
        ),
        QK_OP_B,
    )
    qt3 = tle.gpu.set_layout(
        tl.load(
            tle.gpu.set_layout(Q + q_row0[None, :] * 512 + 384 + d128[:, None], QT_COPY)
        ),
        QK_OP_B,
    )
    if HAS_ROPE:
        ROPE_OP_A: tl.constexpr = tle.gpu.metax.DotOperandEncoding(0, ROPE_MMA)
        ROPE_OP_B: tl.constexpr = tle.gpu.metax.DotOperandEncoding(1, ROPE_MMA)
        qrt = tle.gpu.set_layout(
            tl.load(
                tle.gpu.set_layout(QR + q_row0[None, :] * 64 + d64[:, None], QRT_COPY)
            ),
            ROPE_OP_B,
        )
    qs = tl.load(QS + q_row0) * SCALE_LOG2
    if IS_SPARSE and RAW_INDICES:
        length = CAP
        pages: tl.constexpr = CAP // 64
    else:
        length = tl.load(Lengths + batch)
        pages = tl.cdiv(length, 64)
    if CAUSAL:
        bound = tl.maximum(length - SQ + (heads // H) + 1, 0)
    if EXACT_STEP > 0:
        begin = split * EXACT_STEP
        end = begin + EXACT_STEP
    else:
        begin = pages * split // SPLITS
        end = pages * (split + 1) // SPLITS

    acc0 = tle.gpu.set_layout(tl.zeros((128, BH), tl.float32), PV_MMA)
    acc1 = tle.gpu.set_layout(tl.zeros((128, BH), tl.float32), PV_MMA)
    acc2 = tle.gpu.set_layout(tl.zeros((128, BH), tl.float32), PV_MMA)
    acc3 = tle.gpu.set_layout(tl.zeros((128, BH), tl.float32), PV_MMA)
    acc_p = tle.gpu.set_layout(tl.zeros((64, BH), tl.float32), QK_MMA)
    rmax = tl.full((BH,), -float("inf"), tl.float32)

    loop_n = EXACT_STEP if EXACT_STEP > 0 else (end - begin)
    for step in range(0, loop_n):
        page_idx = begin + step
        k_sm0 = tle.gpu.alloc((64, 128), tl.int8, layout=K_SHARED)
        k_sm1 = tle.gpu.alloc((64, 128), tl.int8, layout=K_SHARED)
        k_sm2 = tle.gpu.alloc((64, 128), tl.int8, layout=K_SHARED)
        k_sm3 = tle.gpu.alloc((64, 128), tl.int8, layout=K_SHARED)
        if IS_SPARSE:
            if RAW_INDICES:
                tok = tl.load(
                    Table + batch.to(tl.int64) * TABLE_STRIDE + page_idx * 64 + tokens
                )
                if USE_SEL:
                    ks_raw = tl.load(
                        SelScales
                        + batch.to(tl.int64) * TABLE_STRIDE
                        + page_idx * 64
                        + tokens
                    )
                    valid = ks_raw >= 0.0
                    ks = tl.where(valid, ks_raw, 0.0)
                    safe_t = tl.where(valid, tok, 0).to(tl.int64)
                else:
                    valid = (tok >= 0) & (tok < CACHE_TOKENS)
                    safe_t = tl.where(valid, tok, 0).to(tl.int64)
                    ks = tl.load(KS + safe_t, mask=valid, other=0.0)
            else:
                valid = page_idx * 64 + tokens < length
                tok = tl.load(
                    Table + batch.to(tl.int64) * TABLE_STRIDE + page_idx * 64 + tokens,
                    mask=valid,
                    other=0,
                )
                safe_t = tl.where(valid, tok, 0).to(tl.int64)
                ks = tl.load(KS + safe_t, mask=valid, other=0.0)
            row_off = safe_t * 512
        else:
            pg = tl.load(Table + batch.to(tl.int64) * TABLE_STRIDE + page_idx).to(
                tl.int64
            )
            valid = page_idx * 64 + tokens < length
            row_off = (pg * 64 + tokens) * 512
            ks = tl.load(KS + pg * 64 + tokens, mask=valid, other=0.0)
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
        tle.gpu.async_commit_group()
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
        tle.gpu.async_wait_group(1)
        tle.gpu.metax.barrier()
        qk = tle.gpu.set_layout(
            tl.dot(
                tle.gpu.set_layout(k_sm0.load(), QK_OP_A),
                qt0,
                tl.zeros((64, BH), tl.int32),
                out_dtype=tl.int32,
            ),
            QK_MMA,
        )
        vt0 = tle.gpu.set_layout(
            tle.gpu.set_layout(k_sm0.load(), V_LDS)
            .reshape(64, WM_PV, 16, MT_PV)
            .permute(3, 1, 2, 0)
            .reshape(128, 64),
            PV_OP_A,
        )
        if HAS_ROPE:
            tle.gpu.metax.barrier_shared()
            r_sm = tle.gpu.alloc((64, 64), QR.dtype.element_ty, layout=R_SHARED)
            if IS_SPARSE:
                tle.gpu.copy(
                    KR + safe_t[:, None] * 64 + d64[None, :],
                    r_sm,
                    (64, 64),
                    mask=valid[:, None],
                    is_async=True,
                )
            else:
                tle.gpu.copy(
                    KR + (pg * 64 + tokens[:, None]) * 64 + d64[None, :],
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
        if HAS_ROPE:
            tle.gpu.async_wait_group(1)
            tle.gpu.metax.barrier()
        else:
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
        if HAS_ROPE:
            tle.gpu.async_wait_group(0)
            tle.gpu.metax.barrier()
            rope_s = tle.gpu.set_layout(
                tl.dot(
                    tle.gpu.set_layout(r_sm.load(), ROPE_OP_A),
                    qrt,
                    tl.zeros((64, BH), tl.float32),
                ),
                ROPE_MMA,
            )
            score_f = qk.to(tl.float32) + rope_s
        else:
            score_f = qk.to(tl.float32)
        if CAUSAL:
            attend = (page_idx * 64 + tokens[:, None]) < bound[None, :]
            scores = tl.where(
                attend, score_f * qs[None, :] * ks[:, None], -float("inf")
            )
        else:
            scores = tl.where(
                valid[:, None], score_f * qs[None, :] * ks[:, None], -float("inf")
            )
        pmax = tl.max(scores, axis=0)
        nmax = tl.maximum(rmax, pmax)
        safe = tl.where(nmax == -float("inf"), 0.0, nmax)
        probs = tl.exp2(scores - safe[None, :])
        alpha = tl.exp2(rmax - safe)
        acc_p = acc_p * alpha[None, :] + probs
        rmax = nmax
        weighted = probs * ks[:, None]
        ppeak = tl.max(weighted, axis=0)
        bits = ppeak.to(tl.uint32, bitcast=True)
        exp_i = tl.maximum(((bits + 0x00020000) >> 23).to(tl.int32) - 141, -100)
        pscale = (((exp_i + 127).to(tl.uint32)) << 23).to(tl.float32, bitcast=True)
        inv_ps = (((127 - exp_i).to(tl.uint32)) << 23).to(tl.float32, bitcast=True)
        q_val = (weighted * inv_ps[None, :] + 0.5).to(tl.int32)
        tle.gpu.metax.barrier_shared()
        p_hi_sm = tle.gpu.alloc((BH, 64), tl.int8, layout=P_SHARED)
        p_lo_sm = tle.gpu.alloc((BH, 64), tl.int8, layout=P_SHARED)
        p_hi_sm.store(tl.trans(((q_val + 128) >> 8).to(tl.int8)))
        p_lo_sm.store(tl.trans(q_val.to(tl.int8)))
        tle.gpu.metax.barrier_shared()
        pt_hi = tle.gpu.set_layout(tl.trans(p_hi_sm.load()), PV_OP_B)
        pt_lo = tle.gpu.set_layout(tl.trans(p_lo_sm.load()), PV_OP_B)
        h0 = tle.gpu.set_layout(
            tl.dot(vt0, pt_hi, tl.zeros((128, BH), tl.int32), out_dtype=tl.int32),
            PV_MMA,
        )
        acc0 = (
            acc0 * alpha[None, :]
            + tle.gpu.set_layout(
                tl.dot(vt0, pt_lo, h0 * 256, out_dtype=tl.int32), PV_MMA
            ).to(tl.float32)
            * pscale[None, :]
        )
        vt1 = tle.gpu.set_layout(
            tle.gpu.set_layout(k_sm1.load(), V_LDS)
            .reshape(64, WM_PV, 16, MT_PV)
            .permute(3, 1, 2, 0)
            .reshape(128, 64),
            PV_OP_A,
        )
        h1 = tle.gpu.set_layout(
            tl.dot(vt1, pt_hi, tl.zeros((128, BH), tl.int32), out_dtype=tl.int32),
            PV_MMA,
        )
        acc1 = (
            acc1 * alpha[None, :]
            + tle.gpu.set_layout(
                tl.dot(vt1, pt_lo, h1 * 256, out_dtype=tl.int32), PV_MMA
            ).to(tl.float32)
            * pscale[None, :]
        )
        vt2 = tle.gpu.set_layout(
            tle.gpu.set_layout(k_sm2.load(), V_LDS)
            .reshape(64, WM_PV, 16, MT_PV)
            .permute(3, 1, 2, 0)
            .reshape(128, 64),
            PV_OP_A,
        )
        h2 = tle.gpu.set_layout(
            tl.dot(vt2, pt_hi, tl.zeros((128, BH), tl.int32), out_dtype=tl.int32),
            PV_MMA,
        )
        acc2 = (
            acc2 * alpha[None, :]
            + tle.gpu.set_layout(
                tl.dot(vt2, pt_lo, h2 * 256, out_dtype=tl.int32), PV_MMA
            ).to(tl.float32)
            * pscale[None, :]
        )
        vt3 = tle.gpu.set_layout(
            tle.gpu.set_layout(k_sm3.load(), V_LDS)
            .reshape(64, WM_PV, 16, MT_PV)
            .permute(3, 1, 2, 0)
            .reshape(128, 64),
            PV_OP_A,
        )
        h3 = tle.gpu.set_layout(
            tl.dot(vt3, pt_hi, tl.zeros((128, BH), tl.int32), out_dtype=tl.int32),
            PV_MMA,
        )
        acc3 = (
            acc3 * alpha[None, :]
            + tle.gpu.set_layout(
                tl.dot(vt3, pt_lo, h3 * 256, out_dtype=tl.int32), PV_MMA
            ).to(tl.float32)
            * pscale[None, :]
        )
        tle.gpu.metax.barrier_shared()

    rden = tl.sum(acc_p, axis=0)
    q_row = batch.to(tl.int64) * merged + heads
    if SPLITS == 1:
        inv_den = 1.0 / tl.where(rden > 0.0, rden, 1.0)
        tl.store(
            Output + q_row[None, :] * 512 + 0 + d128[:, None],
            (acc0 * inv_den[None, :])
            .to(Output.dtype.element_ty)
            .reshape(MT_PV, WM_PV, 16, BH)
            .permute(1, 2, 0, 3)
            .reshape(128, BH),
        )
        tl.store(
            Output + q_row[None, :] * 512 + 128 + d128[:, None],
            (acc1 * inv_den[None, :])
            .to(Output.dtype.element_ty)
            .reshape(MT_PV, WM_PV, 16, BH)
            .permute(1, 2, 0, 3)
            .reshape(128, BH),
        )
        tl.store(
            Output + q_row[None, :] * 512 + 256 + d128[:, None],
            (acc2 * inv_den[None, :])
            .to(Output.dtype.element_ty)
            .reshape(MT_PV, WM_PV, 16, BH)
            .permute(1, 2, 0, 3)
            .reshape(128, BH),
        )
        tl.store(
            Output + q_row[None, :] * 512 + 384 + d128[:, None],
            (acc3 * inv_den[None, :])
            .to(Output.dtype.element_ty)
            .reshape(MT_PV, WM_PV, 16, BH)
            .permute(1, 2, 0, 3)
            .reshape(128, BH),
        )
        tl.store(
            LSE + (batch.to(tl.int64) * H + heads % H) * SQ + heads // H,
            tl.where(
                rden > 0.0,
                rmax * 0.6931471805599453 + tl.log(rden),
                float("inf"),
            ),
        )
    else:
        p_base = (split.to(tl.int64) * B * merged + q_row[None, :]) * 512
        tl.store(
            Partial + p_base + 0 + d128[:, None],
            acc0.reshape(MT_PV, WM_PV, 16, BH).permute(1, 2, 0, 3).reshape(128, BH),
        )
        tl.store(
            Partial + p_base + 128 + d128[:, None],
            acc1.reshape(MT_PV, WM_PV, 16, BH).permute(1, 2, 0, 3).reshape(128, BH),
        )
        tl.store(
            Partial + p_base + 256 + d128[:, None],
            acc2.reshape(MT_PV, WM_PV, 16, BH).permute(1, 2, 0, 3).reshape(128, BH),
        )
        tl.store(
            Partial + p_base + 384 + d128[:, None],
            acc3.reshape(MT_PV, WM_PV, 16, BH).permute(1, 2, 0, 3).reshape(128, BH),
        )
        tl.store(SplitStats + (split.to(tl.int64) * 2 + 0) * B * merged + q_row, rmax)
        tl.store(SplitStats + (split.to(tl.int64) * 2 + 1) * B * merged + q_row, rden)
