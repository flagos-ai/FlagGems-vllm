# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
import triton
import triton.experimental.tle as tle
import triton.language as tl

from . import device as D
from . import ws
from .ws import BK, BM, BN, HEAD_BLOCK, KV_BLOCK, ONE_PASS_BLOCKS, projection_tiles

pipe = tle.dsa.ascend.PIPE


B_QA = tl.constexpr(0)
B_NORM = tl.constexpr(1)
B_QB = tl.constexpr(2)
B_KV = tl.constexpr(3)
Q_ROPE_DONE = tl.constexpr(7)
WIN_READY = tl.constexpr(8)
DB_S_FREE = tl.constexpr(0)
DB_P_FREE = tl.constexpr(2)
DB_S_READY = tl.constexpr(6)
DB_P_READY = tl.constexpr(9)
DB_ATTN_GO = tl.constexpr(13)

KV_READY = tl.constexpr(14)


HIDDEN_DIM = tl.constexpr(ws.HIDDEN_DIM)
KV_DIM = tl.constexpr(ws.KV_DIM)
Q_LORA_RANK = tl.constexpr(ws.Q_LORA_RANK)
LAUNCH_OPTIONS = dict(
    disable_auto_inject_block_sync=True,
    disable_auto_cv_work_space_manage=True,
)

GBM_MAX = 128


def gemm_tile(tokens):
    gbm = min(GBM_MAX, max(BM, 1 << (tokens - 1).bit_length()))
    return gbm, triton.cdiv(tokens, gbm), min(gbm, tokens)


# fmt: off
@triton.jit
def _mega_mla(
    HIDDEN, GFQ, GFK, W_DOWN, W_UP, KCACHE, CMP_CACHE, WIN_IDX, WIN_TABLE, WIN_LEN, WIN_TOPK, CMP_IDX, CMP_TABLE,
    CMP_LEN, CMP_TOPK, SINK, COS, SIN, SLOTS, CU_Q, USED_Q, QUERY_INFO, OUT, WS_QA, WS_WKV, WS_QN, WS_QB, WS_Q,
    WS_KV, WS_MASK, WS_KVROT, WS_S, WS_P, ZERO_ROWS,
    T: tl.constexpr, TPB: tl.constexpr, H: tl.constexpr, KW: tl.constexpr, KC: tl.constexpr, KP: tl.constexpr,
    BKV: tl.constexpr, HQ: tl.constexpr, WIN_BLOCKS: tl.constexpr, NUM_BLOCKS: tl.constexpr, N_QA: tl.constexpr,
    N_WKV: tl.constexpr, N_QB: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, GR: tl.constexpr,
    WIN_PAGE: tl.constexpr, WIN_PAGES: tl.constexpr, WIN_STRIDE: tl.constexpr, WIN_TABLE_COLS: tl.constexpr,
    CMP_PAGE: tl.constexpr, CMP_PAGES: tl.constexpr, CMP_STRIDE: tl.constexpr, CMP_TABLE_COLS: tl.constexpr,
    PAGED: tl.constexpr, HAS_WIN_CACHE_LEN: tl.constexpr, HAS_CMP_CACHE_LEN: tl.constexpr,
    HAS_WIN_TOPK: tl.constexpr, HAS_CMP_TOPK: tl.constexpr, WIN_TOPK_PER_TOKEN: tl.constexpr,
    CMP_TOPK_PER_TOKEN: tl.constexpr, B: tl.constexpr, PB: tl.constexpr,
    MODE: tl.constexpr, CORES: tl.constexpr, MT: tl.constexpr, GBM: tl.constexpr,
    M0: tl.constexpr, STREAM: tl.constexpr, DEF_CHUNKS: tl.constexpr, SPLIT_HEADS: tl.constexpr, BNA: tl.constexpr,
    BNB: tl.constexpr, BNC: tl.constexpr, SM_ONE: tl.constexpr, ROPE_ROWS: tl.constexpr, KV_ROWS: tl.constexpr
):
    pid = tl.program_id(0)
    sub = tle.dsa.ascend.sub_vec_id()
    sid = pid * 2 + sub.to(tl.int32)
    NSUB: tl.constexpr = CORES * 2
    tok0 = pid * TPB
    CMP_BLKS: tl.constexpr = NUM_BLOCKS - WIN_BLOCKS
    CHUNKS: tl.constexpr = BKV // GR

    DEF: tl.constexpr = DEF_CHUNKS if STREAM else 0
    CH: tl.constexpr = CHUNKS - DEF
    q = WS_Q + pid.to(tl.int64) * (TPB * H * KV_DIM)
    kv = WS_KV + pid.to(tl.int64) * (TPB * KP * KV_DIM)
    mask = WS_MASK + pid.to(tl.int64) * (TPB * KP)
    C_ITEMS: tl.constexpr = T * CMP_BLKS * CH
    C1: tl.constexpr = C_ITEMS * 3 // 8
    C2: tl.constexpr = C_ITEMS // 2
    WIN: tl.constexpr = (
        KW, WIN_PAGE, WIN_PAGES, WIN_STRIDE, WIN_TABLE_COLS, HAS_WIN_TOPK, HAS_WIN_CACHE_LEN, WIN_TOPK_PER_TOKEN,
    )
    CMP: tl.constexpr = (
        KC, CMP_PAGE, CMP_PAGES, CMP_STRIDE, CMP_TABLE_COLS, HAS_CMP_TOPK, HAS_CMP_CACHE_LEN, CMP_TOPK_PER_TOKEN,
    )
    # fmt: on

    with tle.scope(core_mode="vector"):
        # fmt: off
        D._gather_list(
            WS_KV, WS_MASK, WIN_IDX, WIN_TABLE, WIN_LEN, WIN_TOPK, KCACHE, CMP_IDX, CMP_TABLE, CMP_LEN, CMP_TOPK,
            CMP_CACHE, ZERO_ROWS, CU_Q, USED_Q, QUERY_INFO, sid, T, NSUB, NUM_BLOCKS, WIN_BLOCKS, KP, BKV, GR, PAGED,
            B, PB, MODE, WIN, CMP, WIN_BLOCKS, CMP_BLKS, CH, 0, C1,
        )
        # fmt: on

    with tle.scope(core_mode="cube"):
        D._gemm_tiles(
            HIDDEN,
            W_DOWN,
            WS_QA,
            pid,
            N_QA,
            HIDDEN_DIM,
            Q_LORA_RANK,
            CORES,
            MT,
            T,
            GBM,
            M0,
            BNA,
            BK,
        )

    tle.dsa.ascend.sync_block_all("all", B_QA)

    with tle.scope(core_mode="vector"):
        # fmt: off
        D._gather_list(
            WS_KV, WS_MASK, WIN_IDX, WIN_TABLE, WIN_LEN, WIN_TOPK, KCACHE, CMP_IDX, CMP_TABLE, CMP_LEN, CMP_TOPK,
            CMP_CACHE, ZERO_ROWS, CU_Q, USED_Q, QUERY_INFO, sid, T, NSUB, NUM_BLOCKS, WIN_BLOCKS, KP, BKV, GR, PAGED,
            B, PB, MODE, WIN, CMP, WIN_BLOCKS, CMP_BLKS, CH, C1, C2,
        )
        # fmt: on
        for g_tok in range(sid, T, NSUB):
            D._rms_norm_row(WS_QA, GFQ, WS_QN, g_tok, Q_LORA_RANK, 2048, Q_LORA_RANK)
    with tle.scope(core_mode="cube"):
        D._gemm_tiles(
            HIDDEN,
            W_DOWN + Q_LORA_RANK * HIDDEN_DIM,
            WS_WKV,
            pid,
            N_WKV,
            HIDDEN_DIM,
            KV_DIM,
            CORES,
            MT,
            T,
            GBM,
            M0,
            BNB,
            BK,
        )

    tle.dsa.ascend.sync_block_all("all", B_NORM)

    with tle.scope(core_mode="cube"):
        D._gemm_tiles(
            WS_QN,
            W_UP,
            WS_QB,
            pid,
            N_QB,
            Q_LORA_RANK,
            N_QB,
            CORES,
            MT,
            T,
            GBM,
            M0,
            BNC,
            BK,
        )
    with tle.scope(core_mode="vector"):
        if KV_ROWS == 1:
            for g_tok in range(sid, T, NSUB):
                D._kv_norm_rope_encode_row(
                    WS_WKV,
                    GFK,
                    COS,
                    SIN,
                    WS_KVROT,
                    SLOTS,
                    CU_Q,
                    USED_Q,
                    QUERY_INFO,
                    KCACHE,
                    g_tok,
                    g_tok,
                    KV_DIM,
                    WIN_STRIDE,
                    WIN_PAGE,
                    WIN_PAGES * WIN_PAGE,
                    T,
                    B,
                    PB,
                    MODE,
                )
        else:
            for g in range(sid, -(-T // KV_ROWS), NSUB):
                D._kv_norm_rope_encode_rows(
                    WS_WKV,
                    GFK,
                    COS,
                    SIN,
                    WS_KVROT,
                    SLOTS,
                    CU_Q,
                    USED_Q,
                    QUERY_INFO,
                    KCACHE,
                    g * KV_ROWS,
                    KV_ROWS,
                    KV_DIM,
                    WIN_STRIDE,
                    WIN_PAGE,
                    WIN_PAGES * WIN_PAGE,
                    T,
                    B,
                    PB,
                    MODE,
                )
        # fmt: off
        D._gather_list(
            WS_KV, WS_MASK, WIN_IDX, WIN_TABLE, WIN_LEN, WIN_TOPK, KCACHE, CMP_IDX, CMP_TABLE, CMP_LEN, CMP_TOPK,
            CMP_CACHE, ZERO_ROWS, CU_Q, USED_Q, QUERY_INFO, sid, T, NSUB, NUM_BLOCKS, WIN_BLOCKS, KP, BKV, GR, PAGED,
            B, PB, MODE, WIN, CMP, WIN_BLOCKS, CMP_BLKS, CH, C2, -1,
        )
        # fmt: on

    tle.dsa.ascend.sync_block_all("all", B_QB)

    with tle.scope(core_mode="vector"):

        if ROPE_ROWS == 8:
            for g_tile in range(sid, (T * H) // ROPE_ROWS, NSUB):
                D._rope_q_rows(WS_QB, COS, SIN, WS_Q, g_tile * ROPE_ROWS, H, ROPE_ROWS)
        else:

            for g_tile in range(sid, -(-(T * H) // ROPE_ROWS), NSUB):
                r0 = tl.minimum(g_tile * ROPE_ROWS, T * H - ROPE_ROWS)
                D._rope_q_rows_flat(WS_QB, COS, SIN, WS_Q, r0, H, ROPE_ROWS)
        if not STREAM:
            # fmt: off
            D._gather_list(
                WS_KV, WS_MASK, WIN_IDX, WIN_TABLE, WIN_LEN, WIN_TOPK, KCACHE, CMP_IDX, CMP_TABLE, CMP_LEN, CMP_TOPK,
                CMP_CACHE, ZERO_ROWS, CU_Q, USED_Q, QUERY_INFO, sid, T, NSUB, NUM_BLOCKS, WIN_BLOCKS, KP, BKV, GR,
                PAGED, B, PB, MODE, WIN, CMP, 0, WIN_BLOCKS, CHUNKS, 0, -1,
            )
            # fmt: on
        tle.dsa.ascend.sync_block_set(
            "vector", "cube", Q_ROPE_DONE, pipe.PIPE_MTE3, pipe.PIPE_MTE2
        )
        tle.dsa.ascend.sync_block_set(
            "vector", "cube", WIN_READY, pipe.PIPE_MTE3, pipe.PIPE_MTE2
        )

    tle.dsa.ascend.sync_block_all("all", B_KV)

    HEAD_GROUPS: tl.constexpr = tl.cdiv(H, HQ)

    HV: tl.constexpr = HQ // 2 if SPLIT_HEADS else HQ
    HV_OFF: tl.constexpr = HQ // 2 if SPLIT_HEADS else 0
    row0 = (sid % 2) * HV_OFF
    BY_GROUP: tl.constexpr = SPLIT_HEADS and HEAD_GROUPS % 2 == 0 and HEAD_GROUPS > 1
    SM_GROUPS: tl.constexpr = HEAD_GROUPS // 2 if BY_GROUP else HEAD_GROUPS
    SM_STEP: tl.constexpr = 2 if BY_GROUP else 1
    SM_ROWS: tl.constexpr = HQ if BY_GROUP else HV
    sm_row0 = 0 if BY_GROUP else row0
    sm_g0 = (sid % 2) if BY_GROUP else 0

    HP: tl.constexpr = HEAD_GROUPS * HQ
    SB: tl.constexpr = HP * NUM_BLOCKS * BKV
    s_ws = WS_S + pid.to(tl.int64) * (2 * SB)
    p_ws = WS_P + pid.to(tl.int64) * (2 * SB)
    if tok0 < T:
        with tle.scope(core_mode="cube"):
            tle.dsa.ascend.sync_block_wait(
                "vector", "cube", Q_ROPE_DONE, pipe.PIPE_MTE3, pipe.PIPE_MTE2
            )
            tle.dsa.ascend.sync_block_wait(
                "vector", "cube", WIN_READY, pipe.PIPE_MTE3, pipe.PIPE_MTE2
            )
            tle.dsa.ascend.sync_block_set(
                "cube", "vector", DB_ATTN_GO, pipe.PIPE_FIX, pipe.PIPE_MTE2
            )
        with tle.scope(core_mode="vector"):
            tle.dsa.ascend.sync_block_wait(
                "cube", "vector", DB_ATTN_GO, pipe.PIPE_FIX, pipe.PIPE_MTE2
            )
            tle.dsa.ascend.sync_block_set(
                "vector", "cube", DB_S_FREE + 0, pipe.PIPE_MTE2, pipe.PIPE_FIX
            )
            tle.dsa.ascend.sync_block_set(
                "vector", "cube", DB_S_FREE + 1, pipe.PIPE_MTE2, pipe.PIPE_FIX
            )

            if STREAM:
                # fmt: off
                D._gather_deferred(
                    sid, tok0, WS_KV, WS_MASK, WIN_IDX, WIN_TABLE, WIN_LEN, WIN_TOPK, KCACHE, CMP_IDX, CMP_TABLE,
                    CMP_LEN, CMP_TOPK, CMP_CACHE, ZERO_ROWS, CU_Q, USED_Q, QUERY_INFO, T, NUM_BLOCKS, WIN_BLOCKS, KP,
                    BKV, CHUNKS, DEF, GR, PAGED, B, PB, MODE, WIN, CMP,
                )
                # fmt: on
                tle.dsa.ascend.sync_block_set(
                    "vector",
                    "cube",
                    KV_READY + (tok0 % 2),
                    pipe.PIPE_MTE3,
                    pipe.PIPE_MTE2,
                )

                if TPB > 1:
                    if tok0 + 1 < T:
                        # fmt: off
                        D._gather_deferred(
                            sid, tok0 + 1, WS_KV, WS_MASK, WIN_IDX, WIN_TABLE, WIN_LEN, WIN_TOPK, KCACHE, CMP_IDX,
                            CMP_TABLE, CMP_LEN, CMP_TOPK, CMP_CACHE, ZERO_ROWS, CU_Q, USED_Q, QUERY_INFO, T, NUM_BLOCKS,
                            WIN_BLOCKS, KP, BKV, CHUNKS, DEF, GR, PAGED, B, PB, MODE, WIN, CMP,
                        )
                        # fmt: on
                        tle.dsa.ascend.sync_block_set(
                            "vector",
                            "cube",
                            KV_READY + ((tok0 + 1) % 2),
                            pipe.PIPE_MTE3,
                            pipe.PIPE_MTE2,
                        )

        with tle.scope(core_mode="cube"):
            tle.dsa.ascend.sync_block_set(
                "cube", "vector", DB_P_FREE + 0, pipe.PIPE_MTE2, pipe.PIPE_MTE3
            )
            tle.dsa.ascend.sync_block_set(
                "cube", "vector", DB_P_FREE + 1, pipe.PIPE_MTE2, pipe.PIPE_MTE3
            )
            if STREAM:
                tle.dsa.ascend.sync_block_wait(
                    "vector",
                    "cube",
                    KV_READY + (tok0 % 2),
                    pipe.PIPE_MTE3,
                    pipe.PIPE_MTE2,
                )
            tle.dsa.ascend.sync_block_wait(
                "vector",
                "cube",
                DB_S_FREE + (tok0 % 2),
                pipe.PIPE_MTE2,
                pipe.PIPE_FIX,
            )
            D._attn_qk_pass(q, kv, 0, tok0 % 2, s_ws, KP, HP, BKV, NUM_BLOCKS, H)
            tle.dsa.ascend.sync_block_set(
                "cube",
                "vector",
                DB_S_READY + (tok0 % 2),
                pipe.PIPE_FIX,
                pipe.PIPE_MTE2,
            )

    for t in range(0, TPB):
        tok = tok0 + t
        if tok < T:
            with tle.scope(core_mode="cube"):
                if (t + 1 < TPB) & (tok + 1 < T):
                    if STREAM:
                        tle.dsa.ascend.sync_block_wait(
                            "vector",
                            "cube",
                            KV_READY + ((tok + 1) % 2),
                            pipe.PIPE_MTE3,
                            pipe.PIPE_MTE2,
                        )
                    tle.dsa.ascend.sync_block_wait(
                        "vector",
                        "cube",
                        DB_S_FREE + ((tok + 1) % 2),
                        pipe.PIPE_MTE2,
                        pipe.PIPE_FIX,
                    )
                    D._attn_qk_pass(
                        q,
                        kv,
                        t + 1,
                        (tok + 1) % 2,
                        s_ws,
                        KP,
                        HP,
                        BKV,
                        NUM_BLOCKS,
                        H,
                    )
                    tle.dsa.ascend.sync_block_set(
                        "cube",
                        "vector",
                        DB_S_READY + ((tok + 1) % 2),
                        pipe.PIPE_FIX,
                        pipe.PIPE_MTE2,
                    )
            with tle.scope(core_mode="vector"):
                D._attn_softmax(
                    s_ws,
                    p_ws,
                    mask,
                    SINK,
                    t,
                    tok % 2,
                    KP,
                    HP,
                    HQ,
                    BKV,
                    NUM_BLOCKS,
                    H,
                    SM_GROUPS,
                    SM_STEP,
                    sm_g0,
                    SM_ROWS,
                    sm_row0,
                    DB_S_READY,
                    DB_S_FREE,
                    DB_P_FREE,
                    DB_P_READY,
                    SM_ONE,
                )
                if STREAM:

                    if (tok + 2 < T) & (t + 2 < TPB):
                        # fmt: off
                        D._gather_deferred(
                            sid, tok + 2, WS_KV, WS_MASK, WIN_IDX, WIN_TABLE, WIN_LEN, WIN_TOPK, KCACHE, CMP_IDX,
                            CMP_TABLE, CMP_LEN, CMP_TOPK, CMP_CACHE, ZERO_ROWS, CU_Q, USED_Q, QUERY_INFO, T, NUM_BLOCKS,
                            WIN_BLOCKS, KP, BKV, CHUNKS, DEF, GR, PAGED, B, PB, MODE, WIN, CMP,
                        )
                        # fmt: on
                        tle.dsa.ascend.sync_block_set(
                            "vector",
                            "cube",
                            KV_READY + ((tok + 2) % 2),
                            pipe.PIPE_MTE3,
                            pipe.PIPE_MTE2,
                        )
            with tle.scope(core_mode="cube"):
                D._attn_pv_pass(
                    p_ws,
                    kv,
                    OUT,
                    t,
                    tok,
                    tok % 2,
                    KP,
                    HP,
                    BKV,
                    NUM_BLOCKS,
                    H,
                    DB_P_READY,
                    DB_P_FREE,
                )


# fmt: off
def fused_args(
    plan, weights, hidden_states, gfq, gfk, k_cache, extra_k_cache, win_idx, block_table, cache_seqlens, topk,
    cmp_idx, extra_block_table, extra_cache_seqlens, extra_topk, sink, cos, sin, slots, cu_q, used_q, query_info,
    out
    # fmt: on
):
    k = plan.key
    # fmt: off
    tensors = (
        hidden_states, gfq, gfk, weights.down, weights.up, k_cache, extra_k_cache, win_idx, block_table, cache_seqlens,
        topk, cmp_idx, extra_block_table, extra_cache_seqlens, extra_topk, sink, cos, sin, slots, cu_q, used_q,
        query_info, out, plan.qa, plan.wkv, plan.qn, plan.qb, plan.q, plan.kv, plan.mask, plan.kvrot, plan.s_ws,
        plan.p_ws, plan.zero_rows,
    )
    # fmt: on
    gbm, mt, m0 = gemm_tile(k.tokens)
    bna, bnb, bnc = projection_tiles(mt)
    constants = dict(
        T=k.tokens,
        TPB=plan.tokens_per_block,
        H=k.heads,
        KW=k.win_width,
        KC=k.cmp_width,
        KP=plan.k_pad,
        BKV=KV_BLOCK,
        HQ=HEAD_BLOCK,
        WIN_BLOCKS=plan.win_blocks,
        NUM_BLOCKS=plan.num_blocks,
        N_QA=Q_LORA_RANK,
        N_WKV=KV_DIM,
        N_QB=k.heads * KV_DIM,
        BN=BN,
        BK=BK,
        GR=plan.gr,
        WIN_PAGE=k.win_page,
        WIN_PAGES=k.win_pages,
        WIN_STRIDE=k.win_stride,
        WIN_TABLE_COLS=k.win_table_cols,
        CMP_PAGE=k.cmp_page,
        CMP_PAGES=k.cmp_pages,
        CMP_STRIDE=k.cmp_stride,
        CMP_TABLE_COLS=k.cmp_table_cols,
        PAGED=k.sequence.paged,
        HAS_WIN_CACHE_LEN=k.sequence.win_cache_len,
        HAS_CMP_CACHE_LEN=k.sequence.cmp_cache_len,
        HAS_WIN_TOPK=k.sequence.win_topk,
        HAS_CMP_TOPK=k.sequence.cmp_topk,
        WIN_TOPK_PER_TOKEN=k.sequence.win_topk_per_token,
        CMP_TOPK_PER_TOKEN=k.sequence.cmp_topk_per_token,
        B=k.sequence.batches,
        PB=plan.next_pow2_batches,
        MODE=k.sequence.mode,
        CORES=plan.cube_cores,
        MT=mt,
        GBM=gbm,
        M0=m0,
        STREAM=plan.stream,
        DEF_CHUNKS=plan.def_chunks,
        SPLIT_HEADS=plan.split_heads,
        BNA=bna,
        BNB=bnb,
        BNC=bnc,
        SM_ONE=(1 if plan.num_blocks <= ONE_PASS_BLOCKS else 0),
        ROPE_ROWS=plan.rope_rows,
        KV_ROWS=plan.kv_rows,
    )
    return tensors, constants


# fmt: off
def run_fused(
    plan, weights, hidden_states, gfq, gfk, k_cache, extra_k_cache, win_idx, cmp_idx, sink, cos, sin, slots,
    block_table, extra_block_table, topk, extra_topk, cache_seqlens, extra_cache_seqlens, cu_q, used_q, query_info,
    out
):
    tensors, constants = fused_args(
        plan, weights, hidden_states, gfq, gfk, k_cache, extra_k_cache, win_idx, block_table, cache_seqlens, topk,
        cmp_idx, extra_block_table, extra_cache_seqlens, extra_topk, sink, cos, sin, slots, cu_q, used_q,
        query_info, out
    )
    return _mega_mla[(plan.cube_cores,)](*tensors, **constants, **LAUNCH_OPTIONS)
# fmt: on
