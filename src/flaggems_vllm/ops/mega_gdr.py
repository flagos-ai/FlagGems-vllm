# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the FlagOS project
"""mega_gdr: fully fused GDN forward for PCP (prefill context parallel).

A single triton kernel performs the first fwd_h scan, the Phi (transition
matrix prefix product) scan, push-mode allgather (tle.push), the inter-rank
barrier, the W-1 step correction chain, and the rank>0 affine fix; one
launch emits (h, v_new, final_state).
"""

import os

import torch
import triton
import triton.language as tl

try:
    import triton.experimental.tle as tle  # Ascend / FlagTree build only

    _TLE_AVAILABLE = True
except ImportError:  # pragma: no cover - non-Ascend builds
    tle = None
    _TLE_AVAILABLE = False


from flaggems_vllm.ops.FLA.index import prepare_chunk_offsets


def _get_aic_num() -> int:
    """Query the physical AI Core count from the active Triton driver at runtime."""
    from triton.runtime.driver import driver

    num_aicore = int(driver.active.utils.get_aicore_num())
    if num_aicore > 0:
        return num_aicore


BLOCK_C = int(os.environ.get("MEGA_GDR_BLK", "4096"))  # comm copy block (elements)
_NUM_WARPS = int(os.environ.get("MEGA_GDR_NW", "4"))
_NUM_STAGES = int(os.environ.get("MEGA_GDR_NS", "1"))
_NSPLIT = int(
    os.environ.get("MEGA_GDR_NSPLIT", "1")
)  # push dst swizzle, must divide world_size


@triton.jit
def safe_exp(x):
    # gated decay is only valid for log-domain values <= 0; clamp x > 0 to -inf -> 0
    return tl.exp(tl.where(x <= 0, x, float("-inf")))


@triton.jit
def _mega_gdr_kernel(
    k_ptr,  # [B,T,NUM_K_HEADS,K] bf16
    w_ptr,  # [B,T,NUM_V_HEADS,K] bf16
    u_ptr,  # [B,T,NUM_V_HEADS,V] bf16 (WY new value, v input of fwd_h)
    g_ptr,  # [B,NUM_V_HEADS,T] fp32 (transposed+contiguous on host)
    cu_seqlens_ptr,  # [N+1] int64
    chunk_offsets_ptr,  # [N] int64, per-segment start block id in global chunk space
    T,  # token count on this rank
    total_chunks,  # NT dim of h (sum over all segments)
    phi_scratch_ptr,  # [N*H*K*K] fp32 Phi scan scratch (host pre-fills identity)
    phi_prefix_ptr,  # [B,H,total_chunks,K,K] bf16 local Phi prefix snapshots (phase 4', rank>0)
    h0_ptr,  # [N,H,K,V] bf16 per-segment initial state, also chain seed C_{-1}
    h_ptr,  # [B,H,total_chunks,K,V] bf16 out (rank0 is final; rank>0 fixed in phase 4')
    v_new_ptr,  # [B,H,T,V] bf16 out (same as above)
    out_final_ptr,  # [N,H,K,V] bf16 = C_{world_size-1} (identical on all ranks)
    out_entry_ptr,  # [N,H,K,V] bf16 = C_{rank-1}; zeros on rank0
    peer_state_ptr,  # dist tensor: 2*world_size*N*H*K*V bf16 (dim0 = double-buffer half)
    peer_phi_ptr,  # dist tensor: 2*world_size*N*H*K*K bf16
    rank,
    world_size,
    N,
    NUM_V_HEADS: tl.constexpr,
    NUM_K_HEADS: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    CHUNK: tl.constexpr,
    COPY_BLOCK: tl.constexpr,
    COMM_SPLIT: tl.constexpr,
):
    pid = tl.program_id(0)
    num_cores = tl.num_programs(0)
    STATE_ELEMS: tl.constexpr = K * V  # elements per [K,V] state page
    PHI_ELEMS: tl.constexpr = K * K  # elements per [K,K] Phi page
    ar64 = tl.arange(0, 64)  # 64-block index (UB constraint, note 2)
    arK = tl.arange(0, K)[:, None]  # [K,1] row index
    ar128 = tl.arange(0, 128)  # full K row index
    is_rank0 = (
        rank == 0
    )  # phase A stores v_new on rank0 only (rank>0 recomputed in phase 4')
    tiles_per_rank = N * NUM_V_HEADS  # (segment, head) tiles per rank (N = segments)
    num_rounds = tl.cdiv(
        tiles_per_rank, num_cores
    )  # rounds: programs consume all tiles
    for round in range(0, num_rounds):
        buf_base = (round % 2) * (
            world_size * tiles_per_rank
        )  # double-buffer half base (tile slots)
        tile = pid + round * num_cores
        if tile < tiles_per_rank:
            seg, head = tile // NUM_V_HEADS, tile % NUM_V_HEADS
            seg_start = tl.load(cu_seqlens_ptr + seg).to(tl.int32)
            seg_end = tl.load(cu_seqlens_ptr + seg + 1).to(tl.int32)
            seg_len = seg_end - seg_start
            seg_chunks = tl.cdiv(seg_len, CHUNK)
            chunk_base = tl.load(chunk_offsets_ptr + seg).to(tl.int32)
            state_lo = tl.load(
                h0_ptr + tile * STATE_ELEMS + arK * V + ar64[None, :]
            ).to(tl.float32)
            state_hi = tl.load(
                h0_ptr + tile * STATE_ELEMS + arK * V + 64 + ar64[None, :]
            ).to(tl.float32)
            # GQA: v head `head` reads the k slice of head // (NUM_V_HEADS // NUM_K_HEADS)
            k_base = (
                k_ptr
                + seg_start * NUM_K_HEADS * K
                + (head // (NUM_V_HEADS // NUM_K_HEADS)) * K
            )
            w_base = w_ptr + seg_start * NUM_V_HEADS * K + head * K
            u_base = u_ptr + seg_start * NUM_V_HEADS * V + head * V
            g_base = g_ptr + head * T + seg_start
            h_base = h_ptr + (head * total_chunks + chunk_base) * K * V
            v_new_base = v_new_ptr + (head * T + seg_start) * V
            phi_slot = (
                phi_scratch_ptr + tile * PHI_ELEMS
            )  # Phi product scratch (host pre-fills identity)

            for chunk_idx in range(seg_chunks):
                h_chunk = h_base + chunk_idx * K * V
                # h snapshot stored on all ranks (rank>0 reads back in phase 4';
                # rank0 output is already final). Phase A: fwd_h recurrence.
                tl.store(
                    h_chunk + arK * V + ar64[None, :],
                    state_lo.to(h_ptr.dtype.element_ty),
                    mask=(arK < K),
                )
                tl.store(
                    h_chunk + arK * V + 64 + ar64[None, :],
                    state_hi.to(h_ptr.dtype.element_ty),
                    mask=(arK < K),
                )
                last_tok = min((chunk_idx + 1) * CHUNK, seg_len) - 1
                g_end_log = tl.load(
                    g_base + last_tok
                )  # cumulative decay at chunk end (log domain)
                tok_idx = chunk_idx * CHUNK + tl.arange(0, CHUNK)
                decay_tok = tl.load(g_base + tok_idx, mask=tok_idx < seg_len, other=0.0)
                decay_tok = safe_exp(
                    g_end_log - decay_tok
                )  # per token: e^{g_last - g_t}
                decay_end = tl.exp(g_end_log)  # chunk end: e^{g_last}
                tok_idx2d = tok_idx[:, None]
                tok_mask = tok_idx2d < seg_len
                w_blk = tl.load(
                    w_base + tok_idx2d * (NUM_V_HEADS * K) + tl.arange(0, 128)[None, :],
                    mask=tok_mask,
                    other=0.0,
                )
                k_blk_ptr = tl.make_block_ptr(
                    k_base,
                    (K, seg_len),
                    (1, NUM_K_HEADS * K),
                    (0, chunk_idx * CHUNK),
                    (128, CHUNK),
                    (0, 1),
                )
                k_t_blk = tl.load(
                    k_blk_ptr, boundary_check=(0, 1)
                )  # k transposed block [K, CHUNK]
                # v half-block 1 (cols 0..63): v_new = u - w @ h; store (rank0 only);
                # gate; h = h*g_last + k @ v_new
                u_lo = tl.load(
                    u_base + tok_idx2d * (NUM_V_HEADS * V) + ar64[None, :],
                    mask=tok_mask,
                    other=0.0,
                )
                vn_lo = u_lo.to(tl.float32)
                vn_lo -= tl.dot(w_blk, state_lo.to(w_blk.dtype))
                tl.store(
                    v_new_base + tok_idx2d * V + ar64[None, :],
                    vn_lo.to(v_new_ptr.dtype.element_ty),
                    mask=tok_mask & is_rank0,
                )
                vn_lo = vn_lo * decay_tok[:, None]
                state_lo = state_lo * decay_end
                vn_lo = vn_lo.to(w_blk.dtype)
                state_lo += tl.dot(k_t_blk, vn_lo)
                # v half-block 2 (cols 64..127)
                u_hi = tl.load(
                    u_base + tok_idx2d * (NUM_V_HEADS * V) + 64 + ar64[None, :],
                    mask=tok_mask,
                    other=0.0,
                )
                vn_hi = u_hi.to(tl.float32)
                vn_hi -= tl.dot(w_blk, state_hi.to(w_blk.dtype))
                tl.store(
                    v_new_base + tok_idx2d * V + 64 + ar64[None, :],
                    vn_hi.to(v_new_ptr.dtype.element_ty),
                    mask=tok_mask & is_rank0,
                )
                vn_hi = vn_hi * decay_tok[:, None]
                state_hi = state_hi * decay_end
                vn_hi = vn_hi.to(w_blk.dtype)
                state_hi += tl.dot(k_t_blk, vn_hi)

                # ---- phase 0 body (folded into the same chunk beat): advance Phi in
                #      four quadrants; reuses the last_tok/g loads and A (same
                #      addr/value); state_lo/hi and Phi are independent so each op
                #      order is unchanged and bitwise equality holds. Phi still
                #      stages via GM scratch (note 5). ----
                # column-split w [CHUNK,64] x2
                tok_idx_wv = (chunk_idx * CHUNK + tl.arange(0, CHUNK))[:, None]
                kcols_lo = tl.arange(0, 64)[None, :]
                wg_lo = tl.load(
                    w_base + tok_idx_wv * (NUM_V_HEADS * K) + kcols_lo,
                    mask=(tok_idx_wv < seg_len) & (kcols_lo < K),
                    other=0.0,
                ).to(tl.float32)
                kcols_hi = 64 + tl.arange(0, 64)[None, :]
                wg_hi = tl.load(
                    w_base + tok_idx_wv * (NUM_V_HEADS * K) + kcols_hi,
                    mask=(tok_idx_wv < seg_len) & (kcols_hi < K),
                    other=0.0,
                ).to(tl.float32)
                # row-split k [64,CHUNK] x2
                p_k_lo = tl.make_block_ptr(
                    k_base,
                    (K, seg_len),
                    (1, NUM_K_HEADS * K),
                    (0, chunk_idx * CHUNK),
                    (64, CHUNK),
                    (0, 1),
                )
                kq_lo = tl.load(p_k_lo, boundary_check=(0, 1))
                p_k_hi = tl.make_block_ptr(
                    k_base,
                    (K, seg_len),
                    (1, NUM_K_HEADS * K),
                    (64, chunk_idx * CHUNK),
                    (64, CHUNK),
                    (0, 1),
                )
                kq_hi = tl.load(p_k_hi, boundary_check=(0, 1))
                wg_lo = wg_lo * decay_tok[:, None]
                wg_hi = wg_hi * decay_tok[:, None]
                trans_11 = (ar64[:, None] == ar64[None, :]).to(tl.float32) * decay_end
                trans_22 = (ar64[:, None] == ar64[None, :]).to(tl.float32) * decay_end
                trans_11 -= tl.dot(kq_lo, wg_lo.to(kq_lo.dtype))
                trans_22 -= tl.dot(kq_hi, wg_hi.to(kq_hi.dtype))
                trans_12 = -tl.dot(kq_lo, wg_hi.to(kq_lo.dtype)).to(tl.float32)
                trans_21 = -tl.dot(kq_hi, wg_lo.to(kq_hi.dtype)).to(tl.float32)
                # four-quadrant product: read the running product from the scratch
                # slot into fp32 dots each beat, then write back (note 5: dot
                # operands cannot be loop-carried SSA; GM staging is required).
                phi_11 = tl.load(phi_slot + ar64[:, None] * K + ar64[None, :])
                phi_21 = tl.load(phi_slot + (64 + ar64[:, None]) * K + ar64[None, :])
                phi_12 = tl.load(phi_slot + ar64[:, None] * K + 64 + ar64[None, :])
                phi_22 = tl.load(
                    phi_slot + (64 + ar64[:, None]) * K + 64 + ar64[None, :]
                )
                phi_new_11 = tl.dot(trans_11, phi_11).to(tl.float32)
                phi_new_11 += tl.dot(trans_12, phi_21)
                phi_new_21 = tl.dot(trans_21, phi_11).to(tl.float32)
                phi_new_21 += tl.dot(trans_22, phi_21)
                phi_new_12 = tl.dot(trans_11, phi_12).to(tl.float32)
                phi_new_12 += tl.dot(trans_12, phi_22)
                phi_new_22 = tl.dot(trans_21, phi_12).to(tl.float32)
                phi_new_22 += tl.dot(trans_22, phi_22)
                tl.store(phi_slot + ar64[:, None] * K + ar64[None, :], phi_new_11)
                tl.store(
                    phi_slot + (64 + ar64[:, None]) * K + ar64[None, :], phi_new_21
                )
                tl.store(phi_slot + ar64[:, None] * K + 64 + ar64[None, :], phi_new_12)
                tl.store(
                    phi_slot + (64 + ar64[:, None]) * K + 64 + ar64[None, :], phi_new_22
                )
                # Phi prefix snapshot (bf16) for the phase 4' affine fix (rank>0 only)
                pfx_mask = (ar64[:, None] >= 0) & (
                    rank > 0
                )  # always-true rows & rank>0
                pfx_slot = (
                    phi_prefix_ptr
                    + (head * total_chunks + chunk_base + chunk_idx) * PHI_ELEMS
                )
                tl.store(
                    pfx_slot + ar64[:, None] * K + ar64[None, :],
                    phi_11.to(tl.bfloat16),
                    mask=pfx_mask,
                )
                tl.store(
                    pfx_slot + (64 + ar64[:, None]) * K + ar64[None, :],
                    phi_21.to(tl.bfloat16),
                    mask=pfx_mask,
                )
                tl.store(
                    pfx_slot + ar64[:, None] * K + 64 + ar64[None, :],
                    phi_12.to(tl.bfloat16),
                    mask=pfx_mask,
                )
                tl.store(
                    pfx_slot + (64 + ar64[:, None]) * K + 64 + ar64[None, :],
                    phi_22.to(tl.bfloat16),
                    mask=pfx_mask,
                )
            # S^loc (end state) -> own peer_state slot [buf][rank] (phase 1 push + phase 3 chain).
            own_slot_ptr = (
                peer_state_ptr + (buf_base + rank * tiles_per_rank + tile) * STATE_ELEMS
            )
            tl.store(
                own_slot_ptr + arK * V + ar64[None, :],
                state_lo.to(peer_state_ptr.dtype.element_ty),
            )
            tl.store(
                own_slot_ptr + arK * V + 64 + ar64[None, :],
                state_hi.to(peer_state_ptr.dtype.element_ty),
            )

            # ---- phase 1: push S^loc and Phi to all ranks (peer_state, peer_phi) via tle.push
            if tle.dsa.ascend.sub_vec_id() == 0:
                own_slot = buf_base + rank * tiles_per_rank + tile
                for j in range(0, world_size):
                    iter_id = (
                        (j // COMM_SPLIT) * (COMM_SPLIT * tiles_per_rank)
                        + tile * COMM_SPLIT
                        + (j % COMM_SPLIT)
                    )
                    dst = tle.dsa.ascend.swizzle2d_Nz(
                        iter_id, world_size, 1, tiles_per_rank, 1, 1, COMM_SPLIT
                    )[2]
                    remote_state = (
                        tle.remote(peer_state_ptr, dst) + own_slot * STATE_ELEMS
                    )
                    for off in range(0, STATE_ELEMS, COPY_BLOCK):
                        offs = off + tl.arange(0, COPY_BLOCK)
                        tl.store(
                            remote_state + offs,
                            tl.load(peer_state_ptr + own_slot * STATE_ELEMS + offs),
                        )
                    remote_phi = tle.remote(peer_phi_ptr, dst) + own_slot * PHI_ELEMS
                    for off in range(0, PHI_ELEMS, COPY_BLOCK):
                        offs = off + tl.arange(0, COPY_BLOCK)
                        # push Phi as bf16 (chain loads the same value; halves push bytes)
                        tl.store(
                            remote_phi + offs,
                            tl.load(phi_scratch_ptr + tile * PHI_ELEMS + offs).to(
                                tl.bfloat16
                            ),
                        )
        # ---- phase 2: inter-rank barrier (once per round): wait until every rank
        # drains its in-flight pushes; this round's peer slots then hold the full
        # allgather result. Barrier inside the round lets fast programs start the
        # next round's scan+push (other slot half) overlapping slow programs'
        # correction = double-buffer pipeline (allgather-gemm style ping-pong). ----
        tle.distributed_barrier()
        if tile < tiles_per_rank:
            # ---- phase 3: local chained correction C_i = S_i^loc + Phi_i @ (C_{i-1} - h0) ----
            for rank_i in range(1, world_size):
                cur_slot = buf_base + rank_i * tiles_per_rank + tile
                prev_slot = buf_base + (rank_i - 1) * tiles_per_rank + tile
                for v_off in range(0, V, 64):  # V sub-block (delta columns)
                    cols_v = v_off + tl.arange(0, 64)
                    c_prev = tl.load(
                        peer_state_ptr
                        + prev_slot * STATE_ELEMS
                        + ar128[:, None] * V
                        + cols_v[None, :]
                    )
                    h0_blk = tl.load(
                        h0_ptr
                        + tile * STATE_ELEMS
                        + ar128[:, None] * V
                        + cols_v[None, :]
                    )
                    delta = (c_prev.to(tl.float32) - h0_blk.to(tl.float32)).to(
                        tl.bfloat16
                    )  # bf16 rounding point
                    for k_off in range(0, K, 64):  # K outgoing sub-block (phi rows)
                        rows_k = k_off + tl.arange(0, 64)
                        # note 4: 910B cube has no fp32 dot; Phi is pushed as bf16
                        # since v5, so loads are already bf16 (same rounding point
                        # as the old fp32 load + .to(bf16); chain fix unchanged)
                        phi_blk = tl.load(
                            peer_phi_ptr
                            + cur_slot * PHI_ELEMS
                            + rows_k[:, None] * K
                            + ar128[None, :]
                        )
                        corr = tl.dot(phi_blk, delta)  # bf16 cube, fp32 accumulate
                        own_state = tl.load(
                            peer_state_ptr
                            + cur_slot * STATE_ELEMS
                            + rows_k[:, None] * V
                            + cols_v[None, :]
                        )
                        c_cur = (own_state.to(tl.float32) + corr).to(
                            tl.bfloat16
                        )  # store-back bf16 rounding point
                        tl.store(
                            peer_state_ptr
                            + cur_slot * STATE_ELEMS
                            + rows_k[:, None] * V
                            + cols_v[None, :],
                            c_cur,
                        )
            ar_state = tl.arange(0, K)[:, None] * V + tl.arange(0, V)[None, :]
            c_final = tl.load(
                peer_state_ptr
                + (buf_base + (world_size - 1) * tiles_per_rank) * STATE_ELEMS
                + tile * STATE_ELEMS
                + ar_state
            )  # C_{world_size-1}
            tl.store(out_final_ptr + tile * STATE_ELEMS + ar_state, c_final)
            entry_slot = tl.maximum(
                rank - 1, 0
            )  # rank==0 reads slot 0 as placeholder, then zeroed
            entry_val = tl.load(
                peer_state_ptr
                + (buf_base + entry_slot * tiles_per_rank + tile) * STATE_ELEMS
                + ar_state
            )
            entry_state = tl.where(rank == 0, tl.zeros_like(entry_val), entry_val)
            tl.store(out_entry_ptr + tile * STATE_ELEMS + ar_state, entry_state)

            # ---- phase 4' (v5): replace the full fwd_h re-scan with an affine fix
            #      using the Phi prefix products saved during the scan. fwd_h is
            #      linear in the initial state, so "re-scan from C_{rank-1}" equals
            #      "h_A snapshot + Pp(i_t) @ (C_{rank-1} - h0)" in exact arithmetic
            #      (bf16 rounding differs; measured error <5e-3; the chain fix stays
            #      bitwise identical). Per chunk: 4 pp@delta dots fix the h snapshot
            #      + 2 w@h dots recompute v_new; no gating/exp/cross-chunk deps.
            #      rank0 skips (its phase A output is already final). ----
            if rank > 0:
                seg, head = tile // NUM_V_HEADS, tile % NUM_V_HEADS
                seg_start = tl.load(cu_seqlens_ptr + seg).to(tl.int32)
                seg_end = tl.load(cu_seqlens_ptr + seg + 1).to(tl.int32)
                seg_len = seg_end - seg_start
                seg_chunks = tl.cdiv(seg_len, CHUNK)
                chunk_base = tl.load(chunk_offsets_ptr + seg).to(tl.int32)
                entry_slot = (
                    rank - 1
                ) * tiles_per_rank + tile  # rank>0, no negative index
                # delta = C_{rank-1} - h0 (bf16 rounding as in the chain delta), [K,V] two half blocks
                c_prev_lo = tl.load(
                    peer_state_ptr
                    + (buf_base + entry_slot) * STATE_ELEMS
                    + arK * V
                    + ar64[None, :]
                ).to(tl.float32)
                h0_lo = tl.load(
                    h0_ptr + tile * STATE_ELEMS + arK * V + ar64[None, :]
                ).to(tl.float32)
                delta_lo = (c_prev_lo - h0_lo).to(tl.bfloat16)  # [K,64]
                c_prev_hi = tl.load(
                    peer_state_ptr
                    + (buf_base + entry_slot) * STATE_ELEMS
                    + arK * V
                    + 64
                    + ar64[None, :]
                ).to(tl.float32)
                h0_hi = tl.load(
                    h0_ptr + tile * STATE_ELEMS + arK * V + 64 + ar64[None, :]
                ).to(tl.float32)
                delta_hi = (c_prev_hi - h0_hi).to(tl.bfloat16)  # [K,64]
                cols_k = tl.arange(0, K)[
                    None, :
                ]  # [1,K] column index (full K columns of pp row halves)
                pfx_base = (
                    phi_prefix_ptr + (head * total_chunks + chunk_base) * PHI_ELEMS
                )
                w_base = w_ptr + seg_start * NUM_V_HEADS * K + head * K
                u_base = u_ptr + seg_start * NUM_V_HEADS * V + head * V
                h_base = h_ptr + (head * total_chunks + chunk_base) * K * V
                v_new_base = v_new_ptr + (head * T + seg_start) * V
                for chunk_idx in range(seg_chunks):
                    h_chunk = h_base + chunk_idx * K * V
                    tok_idx = chunk_idx * CHUNK + tl.arange(0, CHUNK)
                    tok_idx2d = tok_idx[:, None]
                    tok_mask = tok_idx2d < seg_len
                    # fix the h snapshot quadrants: pp row halves [64,128] @ delta [128,64]
                    pfx_r0 = tl.load(
                        pfx_base + chunk_idx * PHI_ELEMS + ar64[:, None] * K + cols_k
                    )
                    pfx_r1 = tl.load(
                        pfx_base
                        + chunk_idx * PHI_ELEMS
                        + (64 + ar64)[:, None] * K
                        + cols_k
                    )
                    hq00 = tl.load(h_chunk + ar64[:, None] * V + ar64[None, :]).to(
                        tl.float32
                    )
                    hq00 += tl.dot(pfx_r0, delta_lo)
                    tl.store(
                        h_chunk + ar64[:, None] * V + ar64[None, :],
                        hq00.to(h_ptr.dtype.element_ty),
                    )
                    hq10 = tl.load(
                        h_chunk + (64 + ar64)[:, None] * V + ar64[None, :]
                    ).to(tl.float32)
                    hq10 += tl.dot(pfx_r1, delta_lo)
                    tl.store(
                        h_chunk + (64 + ar64)[:, None] * V + ar64[None, :],
                        hq10.to(h_ptr.dtype.element_ty),
                    )
                    h_chunk_hi = h_chunk + 64  # V column half-block 2
                    hq01 = tl.load(h_chunk_hi + ar64[:, None] * V + ar64[None, :]).to(
                        tl.float32
                    )
                    hq01 += tl.dot(pfx_r0, delta_hi)
                    tl.store(
                        h_chunk_hi + ar64[:, None] * V + ar64[None, :],
                        hq01.to(h_ptr.dtype.element_ty),
                    )
                    hq11 = tl.load(
                        h_chunk_hi + (64 + ar64)[:, None] * V + ar64[None, :]
                    ).to(tl.float32)
                    hq11 += tl.dot(pfx_r1, delta_hi)
                    tl.store(
                        h_chunk_hi + (64 + ar64)[:, None] * V + ar64[None, :],
                        hq11.to(h_ptr.dtype.element_ty),
                    )
                    # v_new = u - w @ h_out: use the just-fixed quadrant SSA values
                    # (hq00/hq10/hq01/hq11) in four [64,64] quadrant dots (bf16 into
                    # cube); do NOT read the fixed h back from GM. NOTE: the GM
                    # read-back form (store then load same address) gets reordered
                    # by the compiler (alias analysis fails) and reads the pre-fix
                    # value, losing the correction (|do|~0.1) - SSA form is required.
                    w_lo = tl.load(
                        w_base + tok_idx2d * (NUM_V_HEADS * K) + ar64[None, :],
                        mask=tok_mask,
                        other=0.0,
                    )
                    w_hi = tl.load(
                        w_base + tok_idx2d * (NUM_V_HEADS * K) + 64 + ar64[None, :],
                        mask=tok_mask,
                        other=0.0,
                    )
                    u_lo = tl.load(
                        u_base + tok_idx2d * (NUM_V_HEADS * V) + ar64[None, :],
                        mask=tok_mask,
                        other=0.0,
                    )
                    vn_lo = (
                        u_lo.to(tl.float32)
                        - tl.dot(w_lo, hq00.to(w_lo.dtype))
                        - tl.dot(w_hi, hq10.to(w_hi.dtype))
                    )
                    tl.store(
                        v_new_base + tok_idx2d * V + ar64[None, :],
                        vn_lo.to(v_new_ptr.dtype.element_ty),
                        mask=tok_mask,
                    )
                    u_hi = tl.load(
                        u_base + tok_idx2d * (NUM_V_HEADS * V) + 64 + ar64[None, :],
                        mask=tok_mask,
                        other=0.0,
                    )
                    vn_hi = (
                        u_hi.to(tl.float32)
                        - tl.dot(w_lo, hq01.to(w_lo.dtype))
                        - tl.dot(w_hi, hq11.to(w_hi.dtype))
                    )
                    tl.store(
                        v_new_base + tok_idx2d * V + 64 + ar64[None, :],
                        vn_hi.to(v_new_ptr.dtype.element_ty),
                        mask=tok_mask,
                    )


# ---------------------------------------------------------------------------
# Buffer caches and host wrapper
# ---------------------------------------------------------------------------

_SCRATCH: dict = {}  # (N, H, K) -> fp32 Phi scan scratch slots
_IDENTITY: dict = {}  # (K, device) -> [K, K] fp32 identity, the scratch's start value
_PHI_PREFIX: dict = {}  # (B, H, NT, K) -> bf16 Phi prefix snapshots
_PEER_BUFS: dict = {}  # (W, N, H, K, V) -> (state, phi) dist tensor pair


def _get_phi_scratch(N, num_v_heads, head_dim, device):
    key = (N, num_v_heads, head_dim)
    if key not in _SCRATCH:
        _SCRATCH[key] = torch.empty(
            N * num_v_heads * head_dim * head_dim, dtype=torch.float32, device=device
        )
    return _SCRATCH[key]


def _get_identity(size, device):
    key = (size, device)
    if key not in _IDENTITY:
        index = torch.arange(size, device=device)
        _IDENTITY[key] = (index[:, None] == index[None, :]).to(torch.float32)
    return _IDENTITY[key]


def _get_phi_prefix(batch, num_v_heads, total_chunks, head_dim, device):
    key = (batch, num_v_heads, total_chunks, head_dim)
    if key not in _PHI_PREFIX:
        _PHI_PREFIX[key] = torch.empty(
            batch * num_v_heads * total_chunks * head_dim * head_dim,
            dtype=torch.bfloat16,
            device=device,
        )
    return _PHI_PREFIX[key]


def _get_peer_buffers(world_size, N, num_v_heads, head_dim, v_dim, device):
    # tle.create_dist_tensor is collective: all ranks must call in the same order
    key = (world_size, N, num_v_heads, head_dim, v_dim)
    if key not in _PEER_BUFS:
        buf_s = torch.empty(
            2 * world_size * N * num_v_heads * head_dim * v_dim,
            dtype=torch.bfloat16,
            device=device,
        )
        buf_p = torch.empty(
            2 * world_size * N * num_v_heads * head_dim * head_dim,
            dtype=torch.bfloat16,
            device=device,
        )
        _PEER_BUFS[key] = (tle.create_dist_tensor(buf_s), tle.create_dist_tensor(buf_p))
    return _PEER_BUFS[key]


def mega_gdr_cleanup():
    """Clear host-side buffer caches and free tle shared-memory peer buffers.

    With the current tle API each peer buffer from create_dist_tensor must be
    released via cleanup_communicator(peer_mem) (aclshmem_finalize runs
    automatically when the refcount hits zero); init_communicator stays under
    the caller's control (engine or test).
    """
    if _TLE_AVAILABLE:
        for peer_s, peer_p in _PEER_BUFS.values():
            tle.cleanup_communicator(peer_s)
            tle.cleanup_communicator(peer_p)
    _SCRATCH.clear()
    _IDENTITY.clear()
    _PHI_PREFIX.clear()
    _PEER_BUFS.clear()


def mega_gdr(
    k,
    w,
    u,
    g,
    cu_seqlens,
    initial_state,
    T,
    chunk_offsets=None,
    cu_seqlens_host=None,
    *,
    rank,
    world_size,
):
    """Fully fused PCP GDN forward: one kernel launch emits (h, v_new, final_state).

    Only for PCP world_size > 1 (Ascend / FlagTree tle build). Constraints:
    K == V == 128, N == len(cu_seqlens) - 1, prefill-only (num_decodes == 0).
    `rank` and `world_size` are the caller's rank in the PCP group and the group
    size; tle.init_communicator() must have been called beforehand.
    """
    if not _TLE_AVAILABLE:
        raise RuntimeError(
            "mega_gdr requires triton.experimental.tle (Ascend / FlagTree build)"
        )
    assert world_size > 1, "mega_gdr only supports PCP world_size > 1"
    N = initial_state.shape[0]  # segments/requests = state slots
    assert (
        len(cu_seqlens) - 1 == N
    ), "each segment needs one state slot (N == len(cu_seqlens)-1)"
    batch, tokens, num_k_heads, head_dim_k = k.shape
    assert tokens == T
    num_v_heads = w.shape[2]
    v_dim = initial_state.shape[-1]
    assert head_dim_k == 128 and v_dim == 128, "mega_gdr requires K == V == 128"
    # prefer host-side cu (prebuilt_meta path) to avoid the tolist() device sync
    cu_host = cu_seqlens_host if cu_seqlens_host is not None else cu_seqlens.tolist()
    total_chunks = sum((cu_host[i + 1] - cu_host[i] + 63) // 64 for i in range(N))
    g_headmajor = g.transpose(
        1, 2
    ).contiguous()  # [B,H,T] fp32, head-major for the kernel
    if chunk_offsets is None:
        chunk_offsets = prepare_chunk_offsets(cu_seqlens, 64)
    phi_scratch = _get_phi_scratch(N, num_v_heads, head_dim_k, initial_state.device)
    phi_scratch.view(N, num_v_heads, head_dim_k, head_dim_k).copy_(
        _get_identity(head_dim_k, initial_state.device)
    )  # Phi starts at identity
    phi_prefix = _get_phi_prefix(
        batch, num_v_heads, total_chunks, head_dim_k, initial_state.device
    )
    peer_state, peer_phi = _get_peer_buffers(
        world_size, N, num_v_heads, head_dim_k, v_dim, initial_state.device
    )
    out_final = torch.empty_like(initial_state)
    out_entry = torch.empty_like(initial_state)
    h = torch.empty(
        (batch, num_v_heads, total_chunks, head_dim_k, v_dim),
        dtype=torch.bfloat16,
        device=initial_state.device,
    )
    v_new = torch.empty(
        (batch, num_v_heads, tokens, v_dim),
        dtype=torch.bfloat16,
        device=initial_state.device,
    )
    assert (
        _NSPLIT == 1 or world_size % _NSPLIT == 0
    ), "COMM_SPLIT must divide world_size"
    _mega_gdr_kernel[(_get_aic_num(), 1, 1)](
        k,
        w,
        u,
        g_headmajor,
        cu_seqlens,
        chunk_offsets,
        T,
        total_chunks,
        phi_scratch,
        phi_prefix,
        initial_state,
        h,
        v_new,
        out_final,
        out_entry,
        peer_state,
        peer_phi,
        rank,
        world_size,
        N,
        NUM_V_HEADS=num_v_heads,
        NUM_K_HEADS=num_k_heads,
        K=head_dim_k,
        V=v_dim,
        CHUNK=64,
        COPY_BLOCK=BLOCK_C,
        COMM_SPLIT=_NSPLIT,
        num_warps=_NUM_WARPS,
        num_stages=_NUM_STAGES,
    )
    return h, v_new, out_final
