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

"""Hopper (SM90) W8A16 FP8 (E4M3FN) dispatch, schedule selection, and launcher."""

from __future__ import annotations

import contextvars
from typing import Optional

import torch
import triton

from flaggems_vllm.runtime.backend._nvidia.hopper.ops.fused_marlin_moe.fp8_asym_kernels import (
    _hopper_fp8_down_asym_kernel,
    _hopper_fp8_gateup_silu_asym_kernel,
    _hopper_fp8_gateup_unfused_tma_asym_kernel,
)
from flaggems_vllm.runtime.backend._nvidia.hopper.ops.fused_marlin_moe.fp8_gluon_kernels import (
    HAS_GLUON,
    launch_gluon_fp8_g1,
    launch_gluon_fp8_g2,
)
from flaggems_vllm.runtime.backend._nvidia.hopper.ops.fused_marlin_moe.fp8_kernels import (
    _direct_fp8_down_atomic_kernel,
    _direct_fp8_gateup_silu_kernel,
    _gather_a_sorted_kernel,
    _hopper_fp8_down_kernel,
    _hopper_fp8_gateup_silu_kernel,
    _hopper_fp8_gateup_unfused_kernel,
    _m1_fp8_down_flat_kernel,
    _m1_fp8_gateup_silu_flat_kernel,
    _silu_mul_sorted_kernel,
)
from flaggems_vllm.runtime.backend._nvidia.hopper.ops.fused_marlin_moe.fp8_pack import (
    FP8_BLOCK_K,
    FP8_GROUP_SIZE,
    get_packed_fp8,
    get_packed_fp8_gluon,
)
from flaggems_vllm.runtime.backend._nvidia.hopper.ops.fused_marlin_moe.launcher import (
    launch_hopper_moe_sum,
    prepare_direct_2k_scratch,
    prepare_hopper_output,
    prepare_hopper_routing_and_scratch,
    validate_hopper_common,
)
from flaggems_vllm.runtime.backend._nvidia.hopper.ops.fused_marlin_moe.pack import (
    MAX_WORK_BYTES,
    align256,
    get_current_stream_ptr,
    get_scratch,
    get_scratch_view,
    launch_kernel,
)
from flaggems_vllm.utils.shape_utils import plan_marlin_token_batch


def _tma_allocator(size: int, alignment: int, stream: Optional[int]) -> torch.Tensor:
    return torch.empty(size, device="cuda", dtype=torch.int8)


def _ensure_tma_allocator() -> None:
    """Install a CUDA-Graph-safe Triton allocator without clobbering a user allocator."""
    try:
        alloc_mod = triton.runtime._allocation
        alloc_ref = alloc_mod._allocator
        current = (
            alloc_ref.get()
            if isinstance(alloc_ref, contextvars.ContextVar)
            else alloc_ref
        )
        if not isinstance(current, alloc_mod.NullAllocator):
            return
    except AttributeError:
        pass
    triton.set_allocator(_tma_allocator)


def _fp8_chunk_workspace_bytes(
    m: int,
    E: int,
    K: int,
    intermediate_size: int,
    top_k: int,
    block_m: int,
    use_unfused_g1: bool,
    use_contig_a: bool,
) -> int:
    """Exact peak transient workspace bytes for one Hopper FP8 chunk of m tokens."""
    nr = m * top_k
    max_blocks = min(nr, triton.cdiv(nr, block_m) + E)
    em = max_blocks * block_m
    exp_pow2 = triton.next_power_of_2(max(E, 16))
    s_aligned = align256(em * 4) // 4
    e_aligned = align256(max_blocks * 4) // 4
    align_b = align256((s_aligned + e_aligned + 4 + 2 * exp_pow2) * 4)
    inter_b = align256(em * intermediate_size * 2)
    cache3_b = align256(nr * K * 2)
    g1_extra_b = (align256(em * K * 2) if use_contig_a else 0) + (
        align256(em * 2 * intermediate_size * 2) if use_unfused_g1 else 0
    )
    # gu and a_input are freed before non-scratch cache3 is allocated for GEMM2.
    return align_b + inter_b + max(g1_extra_b, cache3_b)


def _pick_fp8_direct_2k_schedule(
    M: int, E: int, K: int, intermediate_size: int, top_k: int
):
    """Select Split-K1/K2 and tile sizes for tiny-batch FP8 direct 2-kernel decode."""
    k1_iters = K // FP8_BLOCK_K
    k2_iters = intermediate_size // FP8_BLOCK_K
    bn1 = bn2 = 64
    num_routes = M * top_k
    n1_tiles = num_routes * triton.cdiv(intermediate_size, bn1)
    n2_tiles = num_routes * triton.cdiv(K, bn2)

    if M == 1:
        if intermediate_size <= 512:
            sk1 = (
                8
                if (k1_iters >= 32 and k1_iters % 8 == 0)
                else (4 if k1_iters % 4 == 0 else 1)
            )
            sk2 = 2 if (k2_iters >= 4 and k2_iters % 2 == 0 and n2_tiles < 200) else 1
            return bn1, sk1, 4, 3, 128, bn2, sk2, 4, 3, 80
        if intermediate_size <= 1024:
            sk1 = 4 if (k1_iters >= 16 and k1_iters % 4 == 0) else 1
            return bn1, sk1, 4, 3, 128, bn2, 1, 4, 3, 80
        if intermediate_size <= 2048:
            if K <= 4096:
                sk1 = 2 if (k1_iters >= 8 and k1_iters % 2 == 0) else 1
                return bn1, sk1, 4, 3, 128, bn2, 1, 4, 3, 80
            return bn1, 1, 4, 4, 128, bn2, 1, 4, 3, 80
        sk2 = (
            4
            if (k2_iters >= 16 and k2_iters % 4 == 0)
            else (2 if k2_iters % 2 == 0 else 1)
        )
        return bn1, 1, 4, 3, 128, bn2, sk2, 4, 3, 80

    sk1 = 1
    if n1_tiles < 200:
        for cand in (4, 2):
            if k1_iters % cand == 0 and (k1_iters // cand) >= 4:
                sk1 = cand
                break
    sk2 = 1
    if n2_tiles < 200 and k2_iters >= 8:
        for cand in (4, 2):
            if k2_iters % cand == 0 and (k2_iters // cand) >= 4:
                sk2 = cand
                break
    st1 = 3 if (k1_iters // sk1) >= 4 else 2
    st2 = 3 if (k2_iters // sk2) >= 4 else 2
    return bn1, sk1, 4, st1, 128, bn2, sk2, 4, st2, 80


def _pick_fp8_hopper_schedule(
    M: int, E: int, K: int, intermediate_size: int, top_k: int
):
    """Select H800 FP8 tiling, weight-stationary mode, TMA, and contiguous-A flags.

    Returns (block_m, bm_tail, use_unfused_g1, use_contig_a, use_tma, use_double_pump, use_evict_w, cfg1, cfg2).
    """
    rpe = (M * top_k) / max(E, 1)
    num_k2_tiles = intermediate_size // FP8_BLOCK_K

    # Low-expert compute-bound large batch (e.g. Mixtral M=1024, rpe=256):
    # Pre-gather A + TMA unfused 256+64 hits m64n256k16 WGMMA within 1 GiB budget.
    if (
        E <= 32
        and rpe > 100.0
        and M <= 4096
        and _fp8_chunk_workspace_bytes(
            M, E, K, intermediate_size, top_k, 320, True, True
        )
        <= MAX_WORK_BYTES
    ):
        st2 = 3 if num_k2_tiles >= 4 else 2
        return (
            320,
            64,
            True,
            True,
            True,
            False,
            False,
            (128, 1, 8, 4, None),
            (128, 1, 8, st2, None),
        )

    # Low-expert medium-high batch (e.g. Mixtral M=256, rpe=64):
    # Pre-gather A + TMA fused 64+16 with evict_first weights and BN2=64 down tile.
    if E <= 32 and 44.0 < rpe <= 100.0:
        st2 = 4 if num_k2_tiles >= 8 else 3
        return (
            80,
            16,
            False,
            True,
            True,
            False,
            True,
            (64, 1, 4, 5, None),
            (64, 1, 4, st2, None),
        )

    # Low-expert medium batch (e.g. Mixtral M=128, rpe=32): hoisted 32+16=48 super-block.
    if E <= 32 and M <= 512 and 22.0 < rpe <= 44.0:
        st2 = 3 if num_k2_tiles <= 4 else 4
        return (
            48,
            16,
            False,
            False,
            False,
            False,
            False,
            (64, 1, 4, 4, None),
            (128, 1, 8, st2, 128),
        )

    # High-expert large-intermediate_size medium batch (e.g. DSV3 M=1024, rpe=32, intermediate_size=2048):
    # Inline-gather hoisted 32+16=48 hits 3.00 TB/s G1 without 2x padding of BM=64.
    if E >= 64 and intermediate_size >= 1024 and 26.0 < rpe <= 40.0:
        return (
            48,
            16,
            False,
            False,
            False,
            False,
            True,
            (64, 1, 4, 4, None),
            (64, 1, 4, 3, None),
        )

    # High-expert huge batch (e.g. PR M=13021..16384, rpe > 100):
    # Unfused BM=128 BN=128 nw=8 keeps 122 regs (0 spills) with contiguous sorted inter.
    if E >= 64 and rpe > 100.0:
        st2 = 3 if num_k2_tiles <= 4 else 4
        return (
            128,
            0,
            True,
            False,
            False,
            False,
            False,
            (128, 1, 8, 4, None),
            (128, 1, 8, st2, None),
        )

    if (E >= 32 and rpe <= 5.5) or (E < 32 and rpe <= 4.5):
        block_m = 8
    elif rpe <= 13.0:
        block_m = 16
    elif rpe <= 26.0:
        block_m = 32
    elif rpe <= 60.0:
        block_m = 64
    else:
        block_m = 128

    gm = 1 if (E >= 64 or rpe <= 70.0) else 4
    use_dp = (E >= 64 and block_m <= 64) or (E < 32 and block_m == 32)
    use_ev = use_dp

    if block_m == 8:
        # maxnreg=96 raises BM=8 occupancy from 4 -> 5 CTAs/SM (+25% HBM latency hiding).
        bn1, nw1, st1, mr1 = 64, 4, 3 if use_dp else 4, 96 if E >= 64 else 128
        if E < 32 and M >= 16 and K % 256 == 0:
            bn2, nw2, st2, mr2 = 256, 4, 3, 128
        elif intermediate_size <= 512 or (E >= 64 and M >= 16):
            bn2, nw2, st2, mr2 = 128, 4, 3, 128
        else:
            bn2, nw2, st2, mr2 = 64, 4, 3 if use_dp else 4, 96
    elif block_m == 16:
        bn1, nw1, st1, mr1 = 64, 4, 3 if use_dp else 4, 128
        if E < 32:
            bn2, nw2, st2, mr2 = 128, 8, 4, 128
        elif K > 4096 and K % 256 == 0:
            bn2, nw2, st2, mr2 = 256, 4, 3, None
        else:
            # bn2=128 avoids register spills seen at bn2=256 on short-intermediate_size shapes.
            bn2, nw2, st2, mr2 = 128, 4, 3, 128
    elif block_m == 32:
        bn1, nw1, st1, mr1 = 64, 4, 3 if use_dp else 4, None
        if E < 32 and K % 256 == 0:
            bn2, nw2, st2, mr2 = 256, 4, 3, None
        else:
            # Leaving maxnreg=None lets ptxas keep 64 regs instead of expanding to 96.
            bn2, nw2, st2, mr2 = 128, 8, 3 if (use_dp or num_k2_tiles <= 4) else 4, None
    elif block_m == 64:
        bn1, nw1, st1, mr1 = 64, 4, 3 if use_dp else 4, None
        bn2, nw2, st2 = 128, 8, 3 if (use_dp or num_k2_tiles <= 4) else 4
        mr2 = 128 if rpe <= 48.0 else None
    else:
        bn1, nw1, st1, mr1 = 64, 4, 4, None
        bn2, nw2, st2, mr2 = 128, 8, 3 if num_k2_tiles <= 4 else 4, None

    return (
        block_m,
        0,
        False,
        False,
        False,
        use_dp,
        use_ev,
        (bn1, gm, nw1, st1, mr1),
        (bn2, gm, nw2, st2, mr2),
    )


def _run_hopper_fp8_chunk(
    hidden_states: torch.Tensor,
    packed,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    out_hidden_states: torch.Tensor,
    E: int,
    K: int,
    intermediate_size: int,
    stream_ptr: int,
    capturing: bool,
) -> None:
    M = hidden_states.size(0)
    top_k = topk_ids.size(1)
    num_routes = M * top_k
    dev = hidden_states.device
    dev_idx = dev.index
    dtype = hidden_states.dtype
    is_fp16 = dtype == torch.float16

    (
        w1_p,
        w2_p,
        s1_p,
        s2_p,
        fold_scale,
        w1_s0,
        w1_s1,
        w1_s2,
        w2_s0,
        w2_s1,
        w2_s2,
        s1_s0,
        s1_s1,
        s1_s2,
        s2_s0,
        s2_s1,
        s2_s2,
        w1_al,
        w2_al,
        s1_al,
        s2_al,
    ) = packed

    ids_flat = topk_ids.reshape(-1)
    weights_flat = topk_weights.reshape(-1)
    x_s0 = hidden_states.stride(0)
    x_al = hidden_states.data_ptr() % 16 == 0
    ids_al = ids_flat.data_ptr() % 16 == 0
    wts_al = weights_flat.data_ptr() % 16 == 0
    out_al = out_hidden_states.data_ptr() % 16 == 0

    # Fast 2-Kernel Direct-Route Tiny-Decode Path
    if (
        (M == 1)
        or (E >= 64 and M <= 4)
        or (E >= 64 and intermediate_size <= 512 and M <= 8)
    ):
        bn1, sk1, nw1, st1, mr1, bn2, sk2, nw2, st2, mr2 = _pick_fp8_direct_2k_schedule(
            M, E, K, intermediate_size, top_k
        )
        bm_d = 8
        use_pdl = M <= 4
        n1_blocks = triton.cdiv(intermediate_size, bn1)
        n2_blocks = triton.cdiv(K, bn2)
        inter, part, bar = prepare_direct_2k_scratch(
            dev,
            dev_idx,
            stream_ptr,
            capturing,
            dtype,
            num_routes,
            intermediate_size,
            bn1,
            sk1,
            num_routes * n1_blocks,
            ids_flat,
        )

        can_fuse_zero = out_hidden_states.is_contiguous() and (M * K <= 65536)
        if not can_fuse_zero:
            out_hidden_states.zero_()
        zero_elems = (M * K) if can_fuse_zero else 0

        launch_kernel(
            _direct_fp8_gateup_silu_kernel,
            (
                "d2k_fp8_g1",
                dev_idx,
                is_fp16,
                fold_scale,
                intermediate_size,
                K,
                bm_d,
                bn1,
                sk1,
                top_k,
                zero_elems,
                use_pdl,
                nw1,
                st1,
                mr1,
                ids_flat.dtype,
                x_al,
                x_s0 % 16 == 0,
                w1_al,
                s1_al,
                out_al,
                ids_al,
            ),
            (num_routes, n1_blocks, sk1),
            (
                hidden_states,
                w1_p,
                part,
                bar,
                inter,
                out_hidden_states,
                s1_p,
                ids_flat,
                intermediate_size,
                K,
                x_s0,
                1,
                w1_s0,
                w1_s1,
                w1_s2,
                s1_s0,
                s1_s1,
                s1_s2,
                bm_d,
                bn1,
                sk1,
                top_k,
                zero_elems,
                is_fp16,
                fold_scale,
                use_pdl,
            ),
            stream_ptr=stream_ptr,
            num_warps=nw1,
            num_stages=st1,
            maxnreg=mr1,
            launch_pdl=use_pdl,
        )
        out_s0 = out_hidden_states.stride(0)
        launch_kernel(
            _direct_fp8_down_atomic_kernel,
            (
                "d2k_fp8_g2",
                dev_idx,
                is_fp16,
                fold_scale,
                K,
                intermediate_size,
                bm_d,
                bn2,
                sk2,
                top_k,
                use_pdl,
                nw2,
                st2,
                mr2,
                ids_flat.dtype,
                weights_flat.dtype,
                w2_al,
                s2_al,
                out_al,
                ids_al,
                wts_al,
                out_s0 % 16 == 0,
            ),
            (num_routes, n2_blocks, sk2),
            (
                inter,
                w2_p,
                out_hidden_states,
                s2_p,
                ids_flat,
                weights_flat,
                K,
                intermediate_size,
                w2_s0,
                w2_s1,
                w2_s2,
                out_s0,
                1,
                s2_s0,
                s2_s1,
                s2_s2,
                bm_d,
                bn2,
                sk2,
                top_k,
                is_fp16,
                fold_scale,
                use_pdl,
            ),
            stream_ptr=stream_ptr,
            num_warps=nw2,
            num_stages=st2,
            maxnreg=mr2,
            launch_pdl=use_pdl,
        )
        return

    # Grouped-Expert Static-Loop WGMMA / Weight-Stationary / BM=8 MMA Path
    (
        block_m,
        bm_tail,
        use_unfused_g1,
        use_contig_a,
        use_tma,
        use_dp,
        use_ev,
        cfg1,
        cfg2,
    ) = _pick_fp8_hopper_schedule(M, E, K, intermediate_size, top_k)
    bn1, gm1, nw1, st1, mr1 = cfg1
    bn2, gm2, nw2, st2, mr2 = cfg2
    if use_tma:
        _ensure_tma_allocator()

    exp_pow2 = triton.next_power_of_2(max(E, 16))
    use_1cta_align = num_routes <= 2048 and exp_pow2 <= 1024
    use_pdl_grp = (
        use_1cta_align
        and (not use_contig_a)
        and (not use_unfused_g1)
        and (not use_tma)
        and ((E >= 64 and M <= 64 and block_m == 8) or (E < 32 and M <= 32))
    )
    EM, sorted_token_ids, expert_ids, num_tokens_post_padded, inter, cache3 = (
        prepare_hopper_routing_and_scratch(
            dev,
            dev_idx,
            stream_ptr,
            capturing,
            ids_flat,
            ids_al,
            dtype,
            M,
            E,
            K,
            intermediate_size,
            top_k,
            block_m,
            inter_rows_is_em=True,
            use_1cta_align=use_1cta_align,
            use_pdl_grp=use_pdl_grp,
            stage_br=1024,
        )
    )

    if use_contig_a:
        a_input = torch.empty((EM, K), dtype=dtype, device=dev)
        bk_g = 1024 if K >= 1024 else 512
        launch_kernel(
            _gather_a_sorted_kernel,
            ("fp8_gather_a", dev_idx, is_fp16, K, top_k, bk_g, x_al, x_s0 % 16 == 0),
            (EM, triton.cdiv(K, bk_g)),
            (
                hidden_states,
                sorted_token_ids,
                num_tokens_post_padded,
                a_input,
                num_routes,
                x_s0,
                K,
                top_k,
                bk_g,
                is_fp16,
            ),
            stream_ptr=stream_ptr,
            num_warps=8,
            num_stages=1,
        )
        a_s0, a_al = K, a_input.data_ptr() % 16 == 0
    else:
        a_input, a_s0, a_al = hidden_states, x_s0, x_al

    is_asym = bm_tail > 0
    m_tile_args = (block_m - bm_tail, bm_tail) if is_asym else (block_m,)
    grid2 = (triton.cdiv(EM, block_m) * triton.cdiv(K, bn2),)

    if use_unfused_g1:
        gu = torch.empty((EM, 2 * intermediate_size), dtype=dtype, device=dev)
        grid1_u = (triton.cdiv(EM, block_m) * triton.cdiv(2 * intermediate_size, bn1),)
        if is_asym:
            # TMA kernels allocate per-launch descriptor workspace via Triton's runtime.
            _hopper_fp8_gateup_unfused_tma_asym_kernel[grid1_u](
                a_input,
                w1_p,
                gu,
                s1_p,
                sorted_token_ids,
                expert_ids,
                num_tokens_post_padded,
                2 * intermediate_size,
                K,
                EM,
                num_routes,
                w1_s0,
                w1_s1,
                w1_s2,
                2 * intermediate_size,
                s1_s0,
                s1_s1,
                s1_s2,
                *m_tile_args,
                bn1,
                gm1,
                is_fp16,
                fold_scale,
                num_warps=nw1,
                num_stages=st1,
            )
        else:
            launch_kernel(
                _hopper_fp8_gateup_unfused_kernel,
                (
                    "fp8_g1_u",
                    dev_idx,
                    is_fp16,
                    fold_scale,
                    2 * intermediate_size,
                    K,
                    block_m,
                    bn1,
                    gm1,
                    top_k,
                    nw1,
                    st1,
                    mr1,
                    a_al,
                    a_s0 % 16 == 0,
                    w1_al,
                    s1_al,
                ),
                grid1_u,
                (
                    a_input,
                    w1_p,
                    gu,
                    s1_p,
                    sorted_token_ids,
                    expert_ids,
                    num_tokens_post_padded,
                    2 * intermediate_size,
                    K,
                    EM,
                    num_routes,
                    a_s0,
                    1,
                    w1_s0,
                    w1_s1,
                    w1_s2,
                    2 * intermediate_size,
                    1,
                    s1_s0,
                    s1_s1,
                    s1_s2,
                    block_m,
                    bn1,
                    gm1,
                    top_k,
                    is_fp16,
                    fold_scale,
                ),
                stream_ptr=stream_ptr,
                num_warps=nw1,
                num_stages=st1,
                maxnreg=mr1,
            )

        bi_s = 1024 if intermediate_size >= 1024 else 256
        nw_s = 8 if bi_s == 1024 else 4
        launch_kernel(
            _silu_mul_sorted_kernel,
            ("fp8_silu_sorted", dev_idx, is_fp16, intermediate_size, bi_s, nw_s),
            (EM, triton.cdiv(intermediate_size, bi_s)),
            (
                gu,
                inter,
                sorted_token_ids,
                num_tokens_post_padded,
                num_routes,
                intermediate_size,
                bi_s,
                is_fp16,
            ),
            stream_ptr=stream_ptr,
            num_warps=nw_s,
            num_stages=1,
        )
        del gu
    else:
        grid1 = (triton.cdiv(EM, block_m) * triton.cdiv(intermediate_size, bn1),)
        g1_tail = (
            (use_ev, False if use_tma else use_pdl_grp, use_tma)
            if is_asym
            else (use_dp, use_ev, use_pdl_grp)
        )
        g1_args = (
            a_input,
            w1_p,
            inter,
            s1_p,
            sorted_token_ids,
            expert_ids,
            num_tokens_post_padded,
            intermediate_size,
            K,
            EM,
            num_routes,
            a_s0,
            1,
            w1_s0,
            w1_s1,
            w1_s2,
            intermediate_size,
            1,
            s1_s0,
            s1_s1,
            s1_s2,
            *m_tile_args,
            bn1,
            gm1,
            1 if use_tma else top_k,
            is_fp16,
            fold_scale,
            *g1_tail,
        )
        if use_tma:
            _hopper_fp8_gateup_silu_asym_kernel[grid1](
                *g1_args, num_warps=nw1, num_stages=st1
            )
        else:
            launch_kernel(
                (
                    _hopper_fp8_gateup_silu_asym_kernel
                    if is_asym
                    else _hopper_fp8_gateup_silu_kernel
                ),
                (
                    "fp8_g1_asym" if is_asym else "fp8_g1",
                    dev_idx,
                    is_fp16,
                    fold_scale,
                    use_dp,
                    use_ev,
                    use_pdl_grp,
                    intermediate_size,
                    K,
                    m_tile_args,
                    bn1,
                    gm1,
                    top_k,
                    nw1,
                    st1,
                    mr1,
                    a_al,
                    a_s0 % 16 == 0,
                    w1_al,
                    s1_al,
                ),
                grid1,
                g1_args,
                stream_ptr=stream_ptr,
                num_warps=nw1,
                num_stages=st1,
                maxnreg=mr1,
                launch_pdl=use_pdl_grp,
            )

    # Release pre-gathered A (when used) before allocating non-scratch cache3.
    del a_input
    if cache3 is None:
        cache3 = torch.empty((M, top_k, K), dtype=dtype, device=dev)

    g2_tail = (
        (use_ev, False if use_tma else use_pdl_grp, use_tma)
        if is_asym
        else (use_dp, use_ev, use_pdl_grp)
    )
    g2_args = (
        inter,
        w2_p,
        cache3,
        s2_p,
        weights_flat,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        K,
        intermediate_size,
        EM,
        num_routes,
        intermediate_size,
        1,
        w2_s0,
        w2_s1,
        w2_s2,
        K,
        1,
        s2_s0,
        s2_s1,
        s2_s2,
        *m_tile_args,
        bn2,
        gm2,
        is_fp16,
        fold_scale,
        *g2_tail,
    )
    if use_tma:
        _hopper_fp8_down_asym_kernel[grid2](*g2_args, num_warps=nw2, num_stages=st2)
    else:
        launch_kernel(
            _hopper_fp8_down_asym_kernel if is_asym else _hopper_fp8_down_kernel,
            (
                "fp8_g2_asym" if is_asym else "fp8_g2",
                dev_idx,
                is_fp16,
                fold_scale,
                use_dp,
                use_ev,
                use_pdl_grp,
                K,
                intermediate_size,
                m_tile_args,
                bn2,
                gm2,
                nw2,
                st2,
                mr2,
                weights_flat.dtype,
                wts_al,
                w2_al,
                s2_al,
            ),
            grid2,
            g2_args,
            stream_ptr=stream_ptr,
            num_warps=nw2,
            num_stages=st2,
            maxnreg=mr2,
            launch_pdl=use_pdl_grp,
        )

    launch_hopper_moe_sum(
        cache3,
        out_hidden_states,
        M,
        K,
        top_k,
        dev_idx,
        dtype,
        256 if K <= 4096 else 512,
        4,
        use_pdl_grp,
        stream_ptr,
    )


def _can_use_m1_flat_fp8(
    M: int, E: int, K: int, intermediate_size: int, top_k: int
) -> bool:
    return (
        M == 1
        and E >= 64
        and K <= 4096
        and K % 512 == 0
        and intermediate_size in (256, 512, 1024, 2048)
        and top_k <= 16
    )


def _can_use_gluon_fp8(
    m: int,
    E: int,
    K: int,
    intermediate_size: int,
    top_k: int,
    dtype: torch.dtype,
    capturing: bool,
    w2: torch.Tensor,
) -> bool:
    if not HAS_GLUON or dtype != torch.bfloat16 or capturing:
        return False
    rpe = (m * top_k) / max(E, 1)
    return (
        E <= 32
        and rpe > 100.0
        and m <= 4096
        and K >= 256
        and K % 128 == 0
        and intermediate_size >= 256
        and intermediate_size % 128 == 0
        and w2.data_ptr() % 16 == 0
        and _fp8_chunk_workspace_bytes(
            m, E, K, intermediate_size, top_k, 288, False, True
        )
        <= MAX_WORK_BYTES
    )


def _run_m1_flat_fp8(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    w1_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    out_hidden_states: torch.Tensor,
    K: int,
    intermediate_size: int,
    stream_ptr: int,
    capturing: bool,
) -> None:
    """Run raw-FP8 K-contiguous M=1 GEMV (zero packing, zero atomics, PDL overlap)."""
    top_k = topk_ids.size(1)
    dev = hidden_states.device
    dev_idx = dev.index
    dtype = hidden_states.dtype
    is_fp16 = dtype == torch.float16
    ids_flat = topk_ids.reshape(-1)
    wts_flat = topk_weights.reshape(-1)

    inter_nbytes = top_k * intermediate_size * 2
    scratch = get_scratch(dev, stream_ptr, align256(inter_nbytes), capturing)
    inter = get_scratch_view(
        dev_idx, stream_ptr, scratch, 0, (top_k, intermediate_size), dtype, inter_nbytes
    )

    bn1, bk1, nw1, st1 = 8, 512, 8, 3
    bn2, bk2, nw2, st2 = 4, min(intermediate_size, 1024), 4, 3
    launch_kernel(
        _m1_fp8_gateup_silu_flat_kernel,
        (
            "m1_fp8_flat_g1",
            dev_idx,
            is_fp16,
            w1_scale.dtype,
            ids_flat.dtype,
            intermediate_size,
            K,
            bn1,
            bk1,
            hidden_states.data_ptr() % 16 == 0,
            w1.data_ptr() % 16 == 0,
            w1_scale.data_ptr() % 16 == 0,
            inter.data_ptr() % 16 == 0,
            ids_flat.data_ptr() % 16 == 0,
        ),
        (top_k, triton.cdiv(intermediate_size, bn1)),
        (
            hidden_states,
            w1,
            w1_scale,
            inter,
            ids_flat,
            intermediate_size,
            K,
            w1.stride(0),
            w1.stride(1),
            w1_scale.stride(0),
            w1_scale.stride(1),
            bn1,
            bk1,
            is_fp16,
            True,
        ),
        stream_ptr=stream_ptr,
        num_warps=nw1,
        num_stages=st1,
        launch_pdl=True,
    )
    launch_kernel(
        _m1_fp8_down_flat_kernel,
        (
            "m1_fp8_flat_g2",
            dev_idx,
            is_fp16,
            w2_scale.dtype,
            ids_flat.dtype,
            wts_flat.dtype,
            K,
            intermediate_size,
            top_k,
            bn2,
            bk2,
            inter.data_ptr() % 16 == 0,
            w2.data_ptr() % 16 == 0,
            w2_scale.data_ptr() % 16 == 0,
            out_hidden_states.data_ptr() % 16 == 0,
            ids_flat.data_ptr() % 16 == 0,
            wts_flat.data_ptr() % 16 == 0,
        ),
        (triton.cdiv(K, bn2),),
        (
            inter,
            w2,
            w2_scale,
            out_hidden_states,
            ids_flat,
            wts_flat,
            K,
            intermediate_size,
            top_k,
            w2.stride(0),
            w2.stride(1),
            w2_scale.stride(0),
            w2_scale.stride(1),
            bn2,
            bk2,
            is_fp16,
            True,
        ),
        stream_ptr=stream_ptr,
        num_warps=nw2,
        num_stages=st2,
        launch_pdl=True,
    )


def _run_hopper_fp8_gluon_chunk(
    hidden_states: torch.Tensor,
    w2: torch.Tensor,
    gluon_packed,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    out_hidden_states: torch.Tensor,
    E: int,
    K: int,
    intermediate_size: int,
    stream_ptr: int,
    capturing: bool,
) -> None:
    """Run persistent warp-specialized Gluon SS 256+32 FP8 MoE for compute-bound batches."""
    M = hidden_states.size(0)
    top_k = topk_ids.size(1)
    num_routes = M * top_k
    dev = hidden_states.device
    dev_idx = dev.index
    dtype = hidden_states.dtype
    w1_g8u8_u32, sc1_32, sc2_32 = gluon_packed
    w2_u32 = w2.reshape(E * K, intermediate_size).view(torch.uint8).view(torch.uint32)

    ids_flat = topk_ids.reshape(-1)
    weights_flat = topk_weights.reshape(-1)
    x_s0 = hidden_states.stride(0)
    x_al = hidden_states.data_ptr() % 16 == 0
    ids_al = ids_flat.data_ptr() % 16 == 0

    _ensure_tma_allocator()
    exp_pow2 = triton.next_power_of_2(max(E, 16))
    use_1cta_align = num_routes <= 2048 and exp_pow2 <= 1024
    EM, sorted_token_ids, expert_ids, num_tokens_post_padded, inter, cache3 = (
        prepare_hopper_routing_and_scratch(
            dev,
            dev_idx,
            stream_ptr,
            capturing,
            ids_flat,
            ids_al,
            dtype,
            M,
            E,
            K,
            intermediate_size,
            top_k,
            288,
            inter_rows_is_em=True,
            use_1cta_align=use_1cta_align,
            use_pdl_grp=False,
            stage_br=1024,
        )
    )

    a_sorted = torch.empty((EM, K), dtype=dtype, device=dev)
    bk_g = 1024 if K >= 1024 else 512
    launch_kernel(
        _gather_a_sorted_kernel,
        ("fp8_gather_a", dev_idx, False, K, top_k, bk_g, x_al, x_s0 % 16 == 0),
        (EM, triton.cdiv(K, bk_g)),
        (
            hidden_states,
            sorted_token_ids,
            num_tokens_post_padded,
            a_sorted,
            num_routes,
            x_s0,
            K,
            top_k,
            bk_g,
            False,
        ),
        stream_ptr=stream_ptr,
        num_warps=8,
        num_stages=1,
    )

    launch_gluon_fp8_g1(
        a_sorted,
        w1_g8u8_u32,
        sc1_32,
        inter,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        EM,
        num_routes,
        E,
        intermediate_size,
        K,
        dev_idx,
    )
    del a_sorted
    if cache3 is None:
        cache3 = torch.empty((M, top_k, K), dtype=dtype, device=dev)

    launch_gluon_fp8_g2(
        inter,
        w2_u32,
        sc2_32,
        cache3,
        weights_flat,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        EM,
        num_routes,
        E,
        K,
        intermediate_size,
        dev_idx,
    )
    launch_hopper_moe_sum(
        cache3,
        out_hidden_states,
        M,
        K,
        top_k,
        dev_idx,
        dtype,
        256 if K <= 4096 else 512,
        4,
        False,
        stream_ptr,
    )


def fused_marlin_moe_w8a16_fp8_hopper(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    w1_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    group_size: int = FP8_GROUP_SIZE,
    inplace: bool = False,
    output: Optional[torch.Tensor] = None,
) -> Optional[torch.Tensor]:
    """Hopper H800 fast path for W8A16 FP8 (E4M3FN) MoE. Returns None to fall back."""
    # BF16 shares FP32 exponent range so FP32 scales convert cleanly; FP16 activations
    # with FP32 scales fall back to preserve full FP32 scale range and precision.
    valid_scales = (
        (torch.bfloat16, torch.float32)
        if hidden_states.dtype == torch.bfloat16
        else (torch.float16,)
    )
    if not validate_hopper_common(
        hidden_states,
        w1,
        w2,
        w1_scale,
        w2_scale,
        topk_weights,
        topk_ids,
        group_size=group_size,
        expected_group_size=FP8_GROUP_SIZE,
        weight_dtype=torch.float8_e4m3fn,
        valid_scale_dtypes=valid_scales,
        require_matching_scale_dtypes=True,
        pack_divisor=1,
        k_align=FP8_GROUP_SIZE,
        min_k=512,
        require_contiguous_weights=True,
        require_contiguous_scales=True,
        require_contiguous_routing=True,
        require_contiguous_output=True,
        output=output,
    ):
        return None

    M, K = hidden_states.shape
    E, I2, _ = w1.shape
    intermediate_size = I2 // 2
    top_k = topk_ids.size(1)
    dev = hidden_states.device
    dev_idx = dev.index
    dtype = hidden_states.dtype

    if M == 0:
        destination = hidden_states if inplace else output
        return (
            destination if destination is not None else torch.empty_like(hidden_states)
        )

    with torch.cuda.device(dev):
        destination, out_buf, need_copy = prepare_hopper_output(
            hidden_states,
            w1,
            w2,
            w1_scale,
            w2_scale,
            topk_ids,
            topk_weights,
            inplace=inplace,
            output=output,
        )
        stream_ptr = get_current_stream_ptr(dev_idx)
        capturing = torch.cuda.is_current_stream_capturing()

        if _can_use_m1_flat_fp8(M, E, K, intermediate_size, top_k):
            _run_m1_flat_fp8(
                hidden_states,
                w1,
                w2,
                w1_scale,
                w2_scale,
                topk_weights,
                topk_ids,
                out_buf,
                K,
                intermediate_size,
                stream_ptr,
                capturing,
            )
            if need_copy and destination is not None:
                destination.copy_(out_buf)
                return destination
            return out_buf

        if (M * top_k + E * 320) * (3 * intermediate_size + K) * 2 <= MAX_WORK_BYTES - (
            64 << 20
        ):
            max_chunk_m = M
        else:

            def _fp8_workspace_bytes(m: int) -> int:
                if (
                    m == 1
                    or (E >= 64 and m <= 4)
                    or (E >= 64 and intermediate_size <= 512 and m <= 8)
                ):
                    return align256(m * top_k * intermediate_size * 2)
                bm, _, unfused_g1, contig_a, _, _, _, _, _ = _pick_fp8_hopper_schedule(
                    m, E, K, intermediate_size, top_k
                )
                return _fp8_chunk_workspace_bytes(
                    m, E, K, intermediate_size, top_k, bm, unfused_g1, contig_a
                )

            max_chunk_m = plan_marlin_token_batch(
                M,
                _fp8_workspace_bytes,
                MAX_WORK_BYTES,
                backend_name="NVIDIA Hopper W8A16 FP8",
            )

        gluon_packed = (
            get_packed_fp8_gluon(w1, w2, w1_scale, w2_scale, stream_ptr)
            if _can_use_gluon_fp8(
                min(M, max_chunk_m),
                E,
                K,
                intermediate_size,
                top_k,
                dtype,
                capturing,
                w2,
            )
            else None
        )
        if gluon_packed is not None:
            if M <= max_chunk_m:
                _run_hopper_fp8_gluon_chunk(
                    hidden_states,
                    w2,
                    gluon_packed,
                    topk_weights,
                    topk_ids,
                    out_buf,
                    E,
                    K,
                    intermediate_size,
                    stream_ptr,
                    capturing,
                )
            else:
                for start in range(0, M, max_chunk_m):
                    end = min(start + max_chunk_m, M)
                    _run_hopper_fp8_gluon_chunk(
                        hidden_states[start:end],
                        w2,
                        gluon_packed,
                        topk_weights[start:end],
                        topk_ids[start:end],
                        out_buf[start:end],
                        E,
                        K,
                        intermediate_size,
                        stream_ptr,
                        capturing,
                    )
            if need_copy and destination is not None:
                destination.copy_(out_buf)
                return destination
            return out_buf

        packed = get_packed_fp8(
            w1, w2, w1_scale, w2_scale, dtype, stream_ptr, capturing
        )
        if M <= max_chunk_m:
            _run_hopper_fp8_chunk(
                hidden_states,
                packed,
                topk_weights,
                topk_ids,
                out_buf,
                E,
                K,
                intermediate_size,
                stream_ptr,
                capturing,
            )
        else:
            for start in range(0, M, max_chunk_m):
                end = min(start + max_chunk_m, M)
                _run_hopper_fp8_chunk(
                    hidden_states[start:end],
                    packed,
                    topk_weights[start:end],
                    topk_ids[start:end],
                    out_buf[start:end],
                    E,
                    K,
                    intermediate_size,
                    stream_ptr,
                    capturing,
                )

        if need_copy and destination is not None:
            destination.copy_(out_buf)
            return destination
        return out_buf
