# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the FlagOS project
"""mega_gdr: fused state pass of the gated delta rule forward under PCP.

Per (segment, head) tile one triton kernel runs the fwd_h scan together with
the Phi (transition matrix) prefix scan, pushes (S, Phi) to every rank, waits
at the inter-rank barrier, chains C_i = S_i + Phi_i (C_{i-1} - h0) and, on
rank > 0, fixes h and v_new with the Phi prefix.  One launch emits
(h, v_new, final_state).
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
def _quad_ptrs(ptr, stride):
    # pointers to the [64, 64] quadrants (11, 12, 21, 22) of a [128, 128] tile
    rows, cols = tl.arange(0, 64)[:, None], tl.arange(0, 64)[None, :]
    return (
        ptr + rows * stride + cols,
        ptr + rows * stride + 64 + cols,
        ptr + (64 + rows) * stride + cols,
        ptr + (64 + rows) * stride + 64 + cols,
    )


@triton.jit
def _quad_mm(a11, a12, a21, a22, b11, b12, b21, b22):
    return (
        tl.dot(a11, b11) + tl.dot(a12, b21),
        tl.dot(a11, b12) + tl.dot(a12, b22),
        tl.dot(a21, b11) + tl.dot(a22, b21),
        tl.dot(a21, b12) + tl.dot(a22, b22),
    )


@triton.jit
def _state_step(state, u, w, k_t, decay_tok, decay_end, v_new_ptr, v_new_mask):
    # v_new = u - w @ h (stored on rank0 only); h = h * e^{g_end} + k^T @ (v_new * e^{g_end - g_t})
    v_new = u.to(tl.float32)
    v_new -= tl.dot(w, state.to(w.dtype))
    tl.store(v_new_ptr, v_new.to(v_new_ptr.dtype.element_ty), mask=v_new_mask)
    v_new = (v_new * decay_tok[:, None]).to(w.dtype)
    state = state * decay_end
    state += tl.dot(k_t, v_new)
    return state


@triton.jit
def _phi_step(
    phi_slot, pfx_slot, k_lo, k_hi, w_lo, w_hi, decay_tok, decay_end, K, pfx_mask
):
    # Phi = T @ Phi with T = e^{g_end} I - k^T @ (w * e^{g_end - g_t}); the product is
    # staged through the GM scratch (dot operands cannot be carried in SSA)
    eye_decay = (tl.arange(0, 64)[:, None] == tl.arange(0, 64)[None, :]).to(
        tl.float32
    ) * decay_end
    wg_lo = (w_lo.to(tl.float32) * decay_tok[:, None]).to(k_lo.dtype)
    wg_hi = (w_hi.to(tl.float32) * decay_tok[:, None]).to(k_hi.dtype)
    trans_11 = eye_decay - tl.dot(k_lo, wg_lo)
    trans_22 = eye_decay - tl.dot(k_hi, wg_hi)
    trans_12 = -tl.dot(k_lo, wg_hi)
    trans_21 = -tl.dot(k_hi, wg_lo)
    p11, p12, p21, p22 = _quad_ptrs(phi_slot, K)
    phi_11 = tl.load(p11)
    phi_12 = tl.load(p12)
    phi_21 = tl.load(p21)
    phi_22 = tl.load(p22)
    new_11, new_12, new_21, new_22 = _quad_mm(
        trans_11, trans_12, trans_21, trans_22, phi_11, phi_12, phi_21, phi_22
    )
    tl.store(p11, new_11)
    tl.store(p21, new_21)
    tl.store(p12, new_12)
    tl.store(p22, new_22)
    # prefix snapshot (bf16) used by the rank>0 fix
    s11, s12, s21, s22 = _quad_ptrs(pfx_slot, K)
    tl.store(s11, phi_11.to(tl.bfloat16), mask=pfx_mask)
    tl.store(s21, phi_21.to(tl.bfloat16), mask=pfx_mask)
    tl.store(s12, phi_12.to(tl.bfloat16), mask=pfx_mask)
    tl.store(s22, phi_22.to(tl.bfloat16), mask=pfx_mask)


@triton.jit
def _push_block(src, dst, n: tl.constexpr, COPY_BLOCK: tl.constexpr):
    for off in range(0, n, COPY_BLOCK):
        offs = off + tl.arange(0, COPY_BLOCK)
        tl.store(dst + offs, tl.load(src + offs).to(dst.dtype.element_ty))


@triton.jit
def _chain_tile(
    peer_state_ptr,
    peer_phi_ptr,
    h0_ptr,
    buf_base,
    tile,
    world_size,
    tiles_per_rank,
    K: tl.constexpr,
    V: tl.constexpr,
):
    # C_i = S_i + Phi_i @ (C_{i-1} - h0), in place in the gathered state slots
    STATE_ELEMS: tl.constexpr = K * V
    PHI_ELEMS: tl.constexpr = K * K
    ar128 = tl.arange(0, 128)
    for rank_i in range(1, world_size):
        cur_slot = buf_base + rank_i * tiles_per_rank + tile
        prev_slot = buf_base + (rank_i - 1) * tiles_per_rank + tile
        for v_off in range(0, V, 64):
            cols_v = v_off + tl.arange(0, 64)
            delta = (
                tl.load(
                    peer_state_ptr
                    + prev_slot * STATE_ELEMS
                    + ar128[:, None] * V
                    + cols_v[None, :]
                ).to(tl.float32)
                - tl.load(
                    h0_ptr + tile * STATE_ELEMS + ar128[:, None] * V + cols_v[None, :]
                ).to(tl.float32)
            ).to(tl.bfloat16)
            for k_off in range(0, K, 64):
                rows_k = k_off + tl.arange(0, 64)
                state_ptr = (
                    peer_state_ptr
                    + cur_slot * STATE_ELEMS
                    + rows_k[:, None] * V
                    + cols_v[None, :]
                )
                phi_blk = tl.load(
                    peer_phi_ptr
                    + cur_slot * PHI_ELEMS
                    + rows_k[:, None] * K
                    + ar128[None, :]
                )
                c_cur = (tl.load(state_ptr).to(tl.float32) + tl.dot(phi_blk, delta)).to(
                    tl.bfloat16
                )
                tl.store(state_ptr, c_cur)


@triton.jit
def _fix_half(h_ptr, pfx, delta):
    # h(i) += Phi(i-1) @ delta; the fixed value is returned, not read back from GM
    h = tl.load(h_ptr).to(tl.float32)
    h += tl.dot(pfx, delta)
    tl.store(h_ptr, h.to(h_ptr.dtype.element_ty))
    return h


@triton.jit
def _v_new_half(u, w, h, v_new_ptr, tok_mask):
    # v_new = u - w @ h; h must be the SSA value of the fixed state (a GM read-back
    # gets reordered by the compiler and would lose the fix)
    v_new = u.to(tl.float32) - tl.dot(w, h.to(w.dtype))
    tl.store(v_new_ptr, v_new.to(v_new_ptr.dtype.element_ty), mask=tok_mask)


@triton.jit
def _state_ptrs(ptr, V):
    # column halves [128, 64] of a [K, V] state tile
    rows, cols = tl.arange(0, 128)[:, None], tl.arange(0, 64)[None, :]
    return ptr + rows * V + cols, ptr + rows * V + 64 + cols


@triton.jit
def _load_halves(ptr, tok_idx2d, stride, tok_mask):
    # column halves [64, 64] of a [CHUNK, 128] token block
    cols = tl.arange(0, 64)[None, :]
    base = ptr + tok_idx2d * stride
    return (
        tl.load(base + cols, mask=tok_mask, other=0.0),
        tl.load(base + 64 + cols, mask=tok_mask, other=0.0),
    )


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
    phi_prefix_ptr,  # [B,H,total_chunks,K,K] bf16 local Phi prefix snapshots
    h0_ptr,  # [N,H,K,V] bf16 per-segment initial state, also chain seed C_{-1}
    h_ptr,  # [B,H,total_chunks,K,V] bf16 out (rank>0 fixed in place)
    v_new_ptr,  # [B,H,T,V] bf16 out
    out_final_ptr,  # [N,H,K,V] bf16 = C_{world_size-1} (identical on all ranks)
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
    STATE_ELEMS: tl.constexpr = K * V
    PHI_ELEMS: tl.constexpr = K * K
    ar64 = tl.arange(0, 64)
    arK = tl.arange(0, K)[:, None]
    ar128 = tl.arange(0, 128)
    is_rank0 = rank == 0
    tiles_per_rank = N * NUM_V_HEADS
    num_rounds = tl.cdiv(tiles_per_rank, num_cores)
    for round in range(0, num_rounds):
        buf_base = (round % 2) * (world_size * tiles_per_rank)
        tile = pid + round * num_cores
        if tile < tiles_per_rank:
            seg, head = tile // NUM_V_HEADS, tile % NUM_V_HEADS
            seg_start = tl.load(cu_seqlens_ptr + seg).to(tl.int32)
            seg_len = tl.load(cu_seqlens_ptr + seg + 1).to(tl.int32) - seg_start
            seg_chunks = tl.cdiv(seg_len, CHUNK)
            chunk_base = tl.load(chunk_offsets_ptr + seg).to(tl.int32)
            state_lo_ptr, state_hi_ptr = _state_ptrs(h0_ptr + tile * STATE_ELEMS, V)
            state_lo = tl.load(state_lo_ptr).to(tl.float32)
            state_hi = tl.load(state_hi_ptr).to(tl.float32)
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
            phi_slot = phi_scratch_ptr + tile * PHI_ELEMS
            pfx_base = phi_prefix_ptr + (head * total_chunks + chunk_base) * PHI_ELEMS
            pfx_mask = (ar64[:, None] >= 0) & (rank > 0)

            # phase 1: scan + Phi
            for chunk_idx in range(seg_chunks):
                tok_idx = chunk_idx * CHUNK + tl.arange(0, CHUNK)
                tok_idx2d = tok_idx[:, None]
                tok_mask = tok_idx2d < seg_len
                g_end_log = tl.load(g_base + min((chunk_idx + 1) * CHUNK, seg_len) - 1)
                decay_tok = safe_exp(
                    g_end_log
                    - tl.load(g_base + tok_idx, mask=tok_idx < seg_len, other=0.0)
                )
                decay_end = tl.exp(g_end_log)
                # h snapshot (state at chunk start); rank>0 fixes it in place in phase 5
                h_lo_ptr, h_hi_ptr = _state_ptrs(h_base + chunk_idx * K * V, V)
                tl.store(h_lo_ptr, state_lo.to(h_ptr.dtype.element_ty))
                tl.store(h_hi_ptr, state_hi.to(h_ptr.dtype.element_ty))
                w_blk = tl.load(
                    w_base + tok_idx2d * (NUM_V_HEADS * K) + ar128[None, :],
                    mask=tok_mask,
                    other=0.0,
                )
                k_t_blk = tl.load(
                    k_base + ar128[:, None] + tok_idx[None, :] * (NUM_K_HEADS * K),
                    mask=tok_idx[None, :] < seg_len,
                    other=0.0,
                )
                u_lo, u_hi = _load_halves(u_base, tok_idx2d, NUM_V_HEADS * V, tok_mask)
                v_new_lo = v_new_base + tok_idx2d * V + ar64[None, :]
                v_new_mask = tok_mask & is_rank0
                state_lo = _state_step(
                    state_lo,
                    u_lo,
                    w_blk,
                    k_t_blk,
                    decay_tok,
                    decay_end,
                    v_new_lo,
                    v_new_mask,
                )
                state_hi = _state_step(
                    state_hi,
                    u_hi,
                    w_blk,
                    k_t_blk,
                    decay_tok,
                    decay_end,
                    v_new_lo + 64,
                    v_new_mask,
                )
                k_rows = tok_idx[None, :] * (NUM_K_HEADS * K)
                tok_mask_t = tok_idx[None, :] < seg_len
                k_lo = tl.load(
                    k_base + ar64[:, None] + k_rows, mask=tok_mask_t, other=0.0
                )
                k_hi = tl.load(
                    k_base + 64 + ar64[:, None] + k_rows, mask=tok_mask_t, other=0.0
                )
                w_lo, w_hi = _load_halves(w_base, tok_idx2d, NUM_V_HEADS * K, tok_mask)
                _phi_step(
                    phi_slot,
                    pfx_base + chunk_idx * PHI_ELEMS,
                    k_lo,
                    k_hi,
                    w_lo,
                    w_hi,
                    decay_tok,
                    decay_end,
                    K,
                    pfx_mask,
                )

            # phase 2: push S^loc and Phi to all ranks
            own_slot = buf_base + rank * tiles_per_rank + tile
            own_lo_ptr, own_hi_ptr = _state_ptrs(
                peer_state_ptr + own_slot * STATE_ELEMS, V
            )
            tl.store(own_lo_ptr, state_lo.to(peer_state_ptr.dtype.element_ty))
            tl.store(own_hi_ptr, state_hi.to(peer_state_ptr.dtype.element_ty))
            if tle.dsa.ascend.sub_vec_id() == 0:
                for j in range(0, world_size):
                    iter_id = (
                        (j // COMM_SPLIT) * (COMM_SPLIT * tiles_per_rank)
                        + tile * COMM_SPLIT
                        + (j % COMM_SPLIT)
                    )
                    dst = tle.dsa.ascend.swizzle2d_Nz(
                        iter_id, world_size, 1, tiles_per_rank, 1, 1, COMM_SPLIT
                    )[2]
                    # push Phi as bf16 (chain loads the same value; halves push bytes)
                    _push_block(
                        peer_state_ptr + own_slot * STATE_ELEMS,
                        tle.remote(peer_state_ptr, dst) + own_slot * STATE_ELEMS,
                        STATE_ELEMS,
                        COPY_BLOCK,
                    )
                    _push_block(
                        phi_scratch_ptr + tile * PHI_ELEMS,
                        tle.remote(peer_phi_ptr, dst) + own_slot * PHI_ELEMS,
                        PHI_ELEMS,
                        COPY_BLOCK,
                    )

            # phase 3: inter-rank barrier
            tle.distributed_barrier()

            # phase 4: chain
            _chain_tile(
                peer_state_ptr,
                peer_phi_ptr,
                h0_ptr,
                buf_base,
                tile,
                world_size,
                tiles_per_rank,
                K,
                V,
            )
            ar_state = arK * V + tl.arange(0, V)[None, :]
            c_final = tl.load(
                peer_state_ptr
                + (buf_base + (world_size - 1) * tiles_per_rank + tile) * STATE_ELEMS
                + ar_state
            )  # C_{world_size-1}
            tl.store(out_final_ptr + tile * STATE_ELEMS + ar_state, c_final)

            # phase 5: affine fix (rank>0)
            #   h(i) += Phi(i-1) @ (C_{rank-1} - h0), v_new = u - w @ h(i)
            if rank > 0:
                entry_lo, entry_hi = _state_ptrs(
                    peer_state_ptr
                    + (buf_base + (rank - 1) * tiles_per_rank + tile) * STATE_ELEMS,
                    V,
                )
                h0_lo, h0_hi = _state_ptrs(h0_ptr + tile * STATE_ELEMS, V)
                delta_lo = (
                    tl.load(entry_lo).to(tl.float32) - tl.load(h0_lo).to(tl.float32)
                ).to(tl.bfloat16)
                delta_hi = (
                    tl.load(entry_hi).to(tl.float32) - tl.load(h0_hi).to(tl.float32)
                ).to(tl.bfloat16)
                for chunk_idx in range(seg_chunks):
                    pfx_chunk = pfx_base + chunk_idx * PHI_ELEMS + arK * K
                    pfx = tl.load(pfx_chunk + ar128[None, :])
                    h_lo_ptr, h_hi_ptr = _state_ptrs(h_base + chunk_idx * K * V, V)
                    h_lo = _fix_half(h_lo_ptr, pfx, delta_lo)
                    h_hi = _fix_half(h_hi_ptr, pfx, delta_hi)
                    tok_idx2d = chunk_idx * CHUNK + tl.arange(0, CHUNK)[:, None]
                    tok_mask = tok_idx2d < seg_len
                    w_blk = tl.load(
                        w_base + tok_idx2d * (NUM_V_HEADS * K) + ar128[None, :],
                        mask=tok_mask,
                        other=0.0,
                    )
                    u_lo, u_hi = _load_halves(
                        u_base, tok_idx2d, NUM_V_HEADS * V, tok_mask
                    )
                    v_new_lo = v_new_base + tok_idx2d * V + ar64[None, :]
                    _v_new_half(u_lo, w_blk, h_lo, v_new_lo, tok_mask)
                    _v_new_half(u_hi, w_blk, h_hi, v_new_lo + 64, tok_mask)
        else:
            tle.distributed_barrier()  # every program joins the barrier once per round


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
    """PCP state pass of the GDN forward: one kernel launch emits (h, v_new, final_state).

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
