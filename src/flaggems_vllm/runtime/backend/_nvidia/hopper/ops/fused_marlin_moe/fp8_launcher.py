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

from typing import Optional

import torch
import triton

from flaggems_vllm.runtime.backend._nvidia.hopper.ops.fused_marlin_moe.fp8_asym_kernels import (
    _hopper_fp8_down_asym_kernel,
    _hopper_fp8_down_tma_asym_kernel,
    _hopper_fp8_gateup_silu_asym_kernel,
    _hopper_fp8_gateup_silu_tma_asym_kernel,
    _hopper_fp8_gateup_unfused_tma_asym_kernel,
)
from flaggems_vllm.runtime.backend._nvidia.hopper.ops.fused_marlin_moe.fp8_kernels import (
    _direct_fp8_down_atomic_kernel,
    _direct_fp8_gateup_silu_splitk_kernel,
    _direct_fp8_gateup_silu_zero_kernel,
    _gather_a_sorted_kernel,
    _hopper_fp8_down_kernel,
    _hopper_fp8_gateup_silu_kernel,
    _hopper_fp8_gateup_unfused_kernel,
    _silu_mul_sorted_kernel,
)
from flaggems_vllm.runtime.backend._nvidia.hopper.ops.fused_marlin_moe.fp8_pack import (
    FP8_BLOCK_K,
    FP8_GROUP_SIZE,
    get_packed_fp8,
)
from flaggems_vllm.runtime.backend._nvidia.hopper.ops.fused_marlin_moe.kernels import (
    _align_1cta_vectorized_kernel,
    _align_stage1_count_kernel,
    _align_stage2_prefix_kernel,
    _align_stage3_scatter_kernel,
    _fast_moe_sum_kernel,
)
from flaggems_vllm.runtime.backend._nvidia.hopper.ops.fused_marlin_moe.launcher import (
    _output_aliases_inputs,
)
from flaggems_vllm.runtime.backend._nvidia.hopper.ops.fused_marlin_moe.pack import (
    MAX_SCRATCH_BYTES,
    align256,
    get_barrier,
    get_current_stream_ptr,
    get_scratch,
    get_scratch_view,
    launch_kernel,
)

# Cap per-chunk transient memory at 1.5 GiB so M=16384 PR shapes stay unchunked
# while M=32768 huge-K batches still bound peak VRAM cleanly.
_MAX_CHUNK_WORK_BYTES = 1536 << 20
_TMA_ALLOC_READY = False


def _tma_allocator(size: int, alignment: int, stream: Optional[int]) -> torch.Tensor:
    return torch.empty(size, device="cuda", dtype=torch.int8)


def _ensure_tma_allocator() -> None:
    """Register a CUDA-Graph-safe Triton allocator once before launching TMA kernels."""
    global _TMA_ALLOC_READY
    if not _TMA_ALLOC_READY:
        triton.set_allocator(_tma_allocator)
        _TMA_ALLOC_READY = True


def _pick_fp8_direct_2k_schedule(M: int, E: int, K: int, I: int, top_k: int):
    """Select Split-K1/K2 and tile sizes for tiny-batch FP8 direct 2-kernel decode."""
    k1_iters = K // FP8_BLOCK_K
    k2_iters = I // FP8_BLOCK_K
    bn1 = 64
    bn2 = 64
    num_routes = M * top_k
    n1_tiles = num_routes * triton.cdiv(I, bn1)
    n2_tiles = num_routes * triton.cdiv(K, bn2)

    if M == 1:
        if I <= 512:
            sk1 = 8 if (k1_iters >= 32 and k1_iters % 8 == 0) else (4 if k1_iters % 4 == 0 else 1)
            sk2 = 2 if (k2_iters >= 4 and k2_iters % 2 == 0 and n2_tiles < 200) else 1
            return bn1, sk1, 4, 3, 128, bn2, sk2, 4, 3, 80
        if I <= 1024:
            sk1 = 4 if (k1_iters >= 16 and k1_iters % 4 == 0) else 1
            return bn1, sk1, 4, 3, 128, bn2, 1, 4, 3, 80
        if I <= 2048:
            if K <= 4096:
                sk1 = 2 if (k1_iters >= 8 and k1_iters % 2 == 0) else 1
                return bn1, sk1, 4, 3, 128, bn2, 1, 4, 3, 80
            return bn1, 1, 4, 4, 128, bn2, 1, 4, 3, 80
        sk2 = 4 if (k2_iters >= 16 and k2_iters % 4 == 0) else (2 if k2_iters % 2 == 0 else 1)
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


def _pick_fp8_hopper_schedule(M: int, E: int, K: int, I: int, top_k: int):
    """Select H800 FP8 tiling, weight-stationary mode, TMA, and contiguous-A flags.

    Returns (block_m, bm_tail, use_unfused_g1, use_contig_a, use_tma, use_double_pump, use_evict_w, cfg1, cfg2).
    """
    rpe = (M * top_k) / max(E, 1)
    num_k2_tiles = I // FP8_BLOCK_K

    # Low-expert compute-bound large batch (e.g. Mixtral M=1024, rpe=256):
    # Pre-gather A + TMA unfused 256+64 hits m64n256k16 WGMMA with zero expert overflow.
    if E <= 32 and rpe > 100.0 and M <= 4096:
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
    # Pre-gather A + TMA fused 64+16 avoids both weight re-reads and 2x padding waste.
    if E <= 32 and 44.0 < rpe <= 100.0:
        return (
            80,
            16,
            False,
            True,
            True,
            False,
            False,
            (64, 1, 4, 5, None),
            (128, 1, 8, 4 if num_k2_tiles >= 8 else 3, None),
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

    # High-expert large-I medium batch (e.g. DSV3 M=1024, rpe=32, I=2048):
    # Inline-gather hoisted 32+16=48 hits 3.00 TB/s G1 without 2x padding of BM=64.
    if E >= 64 and I >= 1024 and 26.0 < rpe <= 40.0:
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
        return (
            128,
            0,
            True,
            False,
            False,
            False,
            False,
            (128, 1, 8, 4, None),
            (128, 1, 8, 3 if num_k2_tiles <= 4 else 4, None),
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
    use_ev = (E >= 64 and block_m <= 64) or (E < 32 and block_m == 32)

    if block_m == 8:
        # maxnreg=96 raises BM=8 occupancy from 4 -> 5 CTAs/SM (+25% HBM latency hiding).
        bn1, nw1, st1, mr1 = 64, 4, 3 if use_dp else 4, 96 if E >= 64 else 128
        if E < 32 and M >= 16 and K % 256 == 0:
            bn2, nw2, st2, mr2 = 256, 4, 3, 128
        elif I <= 512 or (E >= 64 and M >= 16):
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
            # bn2=128 avoids register spills seen at bn2=256 on short-I shapes.
            bn2, nw2, st2, mr2 = 128, 4, 3, 128
    elif block_m == 32:
        bn1, nw1, st1, mr1 = 64, 4, 3 if use_dp else 4, None
        bn2, nw2 = 128, 8
        st2 = 3 if (use_dp or num_k2_tiles <= 4) else 4
        # Leaving maxnreg=None lets ptxas keep 64 regs instead of expanding to 96.
        mr2 = None
    elif block_m == 64:
        bn1, nw1, st1, mr1 = 64, 4, 3 if use_dp else 4, None
        bn2, nw2 = 128, 8
        st2 = 3 if (use_dp or num_k2_tiles <= 4) else 4
        mr2 = 128 if rpe <= 48.0 else None
    else:
        bn1, nw1, st1, mr1 = 64, 4, 4, None
        bn2, nw2 = 128, 8
        st2 = 3 if num_k2_tiles <= 4 else 4
        mr2 = None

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
    I: int,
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

    # ------------------------------------------------------------------------
    # Fast 2-Kernel Direct-Route Tiny-Decode Path
    # ------------------------------------------------------------------------
    use_direct_2k = (
        (M == 1)
        or (E >= 64 and M <= 4)
        or (E >= 64 and I <= 512 and M <= 8)
    )
    if use_direct_2k:
        bn1, sk1, nw1, st1, mr1, bn2, sk2, nw2, st2, mr2 = _pick_fp8_direct_2k_schedule(
            M, E, K, I, top_k
        )
        bm_d = 8
        use_pdl = M <= 4
        n1_blocks = triton.cdiv(I, bn1)
        n2_blocks = triton.cdiv(K, bn2)
        num_tiles = num_routes * n1_blocks

        inter_nbytes = num_routes * I * 2
        inter_bytes = align256(inter_nbytes)
        part_nbytes = (num_tiles * sk1 * 2 * bn1 * 4) if sk1 > 1 else 0
        scratch = get_scratch(
            dev, stream_ptr, inter_bytes + align256(part_nbytes), capturing
        )
        inter = get_scratch_view(
            dev_idx, stream_ptr, scratch, 0, (num_routes, I), dtype, inter_nbytes
        )

        can_fuse_zero = out_hidden_states.is_contiguous() and (M * K <= 65536)
        if not can_fuse_zero:
            out_hidden_states.zero_()
        zero_elems = (M * K) if can_fuse_zero else 0

        if sk1 > 1:
            part = get_scratch_view(
                dev_idx,
                stream_ptr,
                scratch,
                inter_bytes,
                (num_tiles * sk1 * 2 * bn1,),
                torch.float32,
                part_nbytes,
            )
            bar = get_barrier(dev, stream_ptr, num_tiles, capturing)
            launch_kernel(
                _direct_fp8_gateup_silu_splitk_kernel,
                (
                    "d2k_fp8_g1_sk",
                    dev_idx,
                    is_fp16,
                    fold_scale,
                    I,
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
                    I,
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
        else:
            launch_kernel(
                _direct_fp8_gateup_silu_zero_kernel,
                (
                    "d2k_fp8_g1",
                    dev_idx,
                    is_fp16,
                    fold_scale,
                    I,
                    K,
                    bm_d,
                    bn1,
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
                (num_routes, n1_blocks),
                (
                    hidden_states,
                    w1_p,
                    inter,
                    out_hidden_states,
                    s1_p,
                    ids_flat,
                    I,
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

        launch_kernel(
            _direct_fp8_down_atomic_kernel,
            (
                "d2k_fp8_g2",
                dev_idx,
                is_fp16,
                fold_scale,
                K,
                I,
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
                out_hidden_states.stride(0) % 16 == 0,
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
                I,
                w2_s0,
                w2_s1,
                w2_s2,
                out_hidden_states.stride(0),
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

    # ------------------------------------------------------------------------
    # Grouped-Expert Static-Loop WGMMA / Weight-Stationary / BM=8 MMA Path
    # ------------------------------------------------------------------------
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
    ) = _pick_fp8_hopper_schedule(M, E, K, I, top_k)
    bn1, gm1, nw1, st1, mr1 = cfg1
    bn2, gm2, nw2, st2, mr2 = cfg2
    if use_tma:
        _ensure_tma_allocator()

    max_blocks = min(num_routes, triton.cdiv(num_routes, block_m) + E)
    EM = max_blocks * block_m
    exp_pow2 = triton.next_power_of_2(max(E, 16))

    s_aligned = align256(EM * 4) // 4
    e_aligned = align256(max_blocks * 4) // 4
    align_bytes = align256((s_aligned + e_aligned + 4 + 2 * exp_pow2) * 4)

    # Sorted-order inter has EM rows so G2 reads contiguous rows without gather.
    inter_nbytes = EM * I * 2
    inter_bytes = align256(inter_nbytes)
    cache3_nbytes = num_routes * K * 2
    cache3_bytes = align256(cache3_nbytes)
    use_scratch_inter = (align_bytes + inter_bytes) <= MAX_SCRATCH_BYTES
    use_scratch_cache3 = (
        use_scratch_inter
        and (align_bytes + inter_bytes + cache3_bytes) <= MAX_SCRATCH_BYTES
    )
    total_scratch = (
        align_bytes
        + (inter_bytes if use_scratch_inter else 0)
        + (cache3_bytes if use_scratch_cache3 else 0)
    )
    scratch = get_scratch(dev, stream_ptr, total_scratch, capturing)

    abuf = get_scratch_view(
        dev_idx, stream_ptr, scratch, 0, (align_bytes // 4,), torch.int32, align_bytes
    )
    sorted_token_ids = abuf[:EM]
    expert_ids = abuf[s_aligned : s_aligned + max_blocks]
    num_tokens_post_padded = abuf[s_aligned + e_aligned : s_aligned + e_aligned + 1]
    counts = abuf[s_aligned + e_aligned + 4 : s_aligned + e_aligned + 4 + exp_pow2]
    starts = abuf[
        s_aligned + e_aligned + 4 + exp_pow2 : s_aligned + e_aligned + 4 + 2 * exp_pow2
    ]

    use_1cta_align = num_routes <= 2048 and exp_pow2 <= 1024
    use_pdl_grp = (
        use_1cta_align
        and (not use_contig_a)
        and (not use_unfused_g1)
        and (not use_tma)
        and ((E >= 64 and M <= 64 and block_m == 8) or (E < 32 and M <= 32))
    )

    if use_1cta_align:
        block_init = 256 if num_routes <= 512 else 512
        launch_kernel(
            _align_1cta_vectorized_kernel,
            (
                "align_1cta",
                dev_idx,
                ids_flat.dtype,
                ids_al,
                E,
                block_m,
                block_init,
                use_pdl_grp,
            ),
            (1,),
            (
                ids_flat,
                counts,
                starts,
                sorted_token_ids,
                expert_ids,
                num_tokens_post_padded,
                num_routes,
                E,
                exp_pow2,
                block_m,
                block_init,
                use_pdl_grp,
            ),
            stream_ptr=stream_ptr,
            num_warps=4,
            num_stages=1,
            launch_pdl=use_pdl_grp,
        )
    else:
        sorted_token_ids.fill_(num_routes)
        counts.zero_()
        BR = 1024
        launch_kernel(
            _align_stage1_count_kernel,
            ("align_s1", dev_idx, ids_flat.dtype, ids_al, BR),
            (triton.cdiv(num_routes, BR),),
            (ids_flat, counts, num_routes, BR),
            stream_ptr=stream_ptr,
            num_warps=4,
            num_stages=1,
        )
        launch_kernel(
            _align_stage2_prefix_kernel,
            ("align_s2", dev_idx, E, exp_pow2, block_m),
            (1,),
            (
                counts,
                starts,
                expert_ids,
                num_tokens_post_padded,
                E,
                exp_pow2,
                block_m,
            ),
            stream_ptr=stream_ptr,
            num_warps=4,
            num_stages=1,
        )
        launch_kernel(
            _align_stage3_scatter_kernel,
            ("align_s3", dev_idx, ids_flat.dtype, ids_al, BR),
            (triton.cdiv(num_routes, BR),),
            (ids_flat, counts, starts, sorted_token_ids, num_routes, BR),
            stream_ptr=stream_ptr,
            num_warps=4,
            num_stages=1,
        )

    if use_scratch_inter:
        inter = get_scratch_view(
            dev_idx, stream_ptr, scratch, align_bytes, (EM, I), dtype, inter_nbytes
        )
    else:
        inter = torch.empty((EM, I), dtype=dtype, device=dev)

    if use_scratch_cache3:
        cache3 = get_scratch_view(
            dev_idx,
            stream_ptr,
            scratch,
            align_bytes + inter_bytes,
            (M, top_k, K),
            dtype,
            cache3_nbytes,
        )
    else:
        cache3 = torch.empty((M, top_k, K), dtype=dtype, device=dev)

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
        a_s0 = K
        a_al = a_input.data_ptr() % 16 == 0
    else:
        a_input = hidden_states
        a_s0 = x_s0
        a_al = x_al

    grid2 = (triton.cdiv(EM, block_m) * triton.cdiv(K, bn2),)

    if use_unfused_g1:
        gu = torch.empty((EM, 2 * I), dtype=dtype, device=dev)
        grid1_u = (triton.cdiv(EM, block_m) * triton.cdiv(2 * I, bn1),)
        if bm_tail > 0:
            bm_main = block_m - bm_tail
            # TMA kernels allocate per-launch descriptor workspace via Triton's runtime.
            _hopper_fp8_gateup_unfused_tma_asym_kernel[grid1_u](
                a_input,
                w1_p,
                gu,
                s1_p,
                sorted_token_ids,
                expert_ids,
                num_tokens_post_padded,
                2 * I,
                K,
                EM,
                num_routes,
                w1_s0,
                w1_s1,
                w1_s2,
                2 * I,
                s1_s0,
                s1_s1,
                s1_s2,
                bm_main,
                bm_tail,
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
                    2 * I,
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
                    2 * I,
                    K,
                    EM,
                    num_routes,
                    a_s0,
                    1,
                    w1_s0,
                    w1_s1,
                    w1_s2,
                    2 * I,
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

        bi_s = 1024 if I >= 1024 else 256
        nw_s = 8 if bi_s == 1024 else 4
        launch_kernel(
            _silu_mul_sorted_kernel,
            ("fp8_silu_sorted", dev_idx, is_fp16, I, bi_s, nw_s),
            (EM, triton.cdiv(I, bi_s)),
            (
                gu,
                inter,
                sorted_token_ids,
                num_tokens_post_padded,
                num_routes,
                I,
                bi_s,
                is_fp16,
            ),
            stream_ptr=stream_ptr,
            num_warps=nw_s,
            num_stages=1,
        )
        del gu
    else:
        grid1 = (triton.cdiv(EM, block_m) * triton.cdiv(I, bn1),)
        if bm_tail > 0:
            bm_main = block_m - bm_tail
            if use_tma:
                _hopper_fp8_gateup_silu_tma_asym_kernel[grid1](
                    a_input,
                    w1_p,
                    inter,
                    s1_p,
                    sorted_token_ids,
                    expert_ids,
                    num_tokens_post_padded,
                    I,
                    K,
                    EM,
                    num_routes,
                    w1_s0,
                    w1_s1,
                    w1_s2,
                    I,
                    s1_s0,
                    s1_s1,
                    s1_s2,
                    bm_main,
                    bm_tail,
                    bn1,
                    gm1,
                    is_fp16,
                    fold_scale,
                    num_warps=nw1,
                    num_stages=st1,
                )
            else:
                launch_kernel(
                    _hopper_fp8_gateup_silu_asym_kernel,
                    (
                        "fp8_g1_asym",
                        dev_idx,
                        is_fp16,
                        fold_scale,
                        use_ev,
                        use_pdl_grp,
                        I,
                        K,
                        bm_main,
                        bm_tail,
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
                    (
                        a_input,
                        w1_p,
                        inter,
                        s1_p,
                        sorted_token_ids,
                        expert_ids,
                        num_tokens_post_padded,
                        I,
                        K,
                        EM,
                        num_routes,
                        a_s0,
                        1,
                        w1_s0,
                        w1_s1,
                        w1_s2,
                        I,
                        1,
                        s1_s0,
                        s1_s1,
                        s1_s2,
                        bm_main,
                        bm_tail,
                        bn1,
                        gm1,
                        top_k,
                        is_fp16,
                        fold_scale,
                        use_ev,
                        use_pdl_grp,
                    ),
                    stream_ptr=stream_ptr,
                    num_warps=nw1,
                    num_stages=st1,
                    maxnreg=mr1,
                    launch_pdl=use_pdl_grp,
                )
        else:
            launch_kernel(
                _hopper_fp8_gateup_silu_kernel,
                (
                    "fp8_g1",
                    dev_idx,
                    is_fp16,
                    fold_scale,
                    use_dp,
                    use_ev,
                    use_pdl_grp,
                    I,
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
                grid1,
                (
                    a_input,
                    w1_p,
                    inter,
                    s1_p,
                    sorted_token_ids,
                    expert_ids,
                    num_tokens_post_padded,
                    I,
                    K,
                    EM,
                    num_routes,
                    a_s0,
                    1,
                    w1_s0,
                    w1_s1,
                    w1_s2,
                    I,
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
                    use_dp,
                    use_ev,
                    use_pdl_grp,
                ),
                stream_ptr=stream_ptr,
                num_warps=nw1,
                num_stages=st1,
                maxnreg=mr1,
                launch_pdl=use_pdl_grp,
            )

    if bm_tail > 0:
        bm_main = block_m - bm_tail
        if use_tma:
            _hopper_fp8_down_tma_asym_kernel[grid2](
                inter,
                w2_p,
                cache3,
                s2_p,
                weights_flat,
                sorted_token_ids,
                expert_ids,
                num_tokens_post_padded,
                K,
                I,
                EM,
                num_routes,
                w2_s0,
                w2_s1,
                w2_s2,
                K,
                s2_s0,
                s2_s1,
                s2_s2,
                bm_main,
                bm_tail,
                bn2,
                gm2,
                is_fp16,
                fold_scale,
                num_warps=nw2,
                num_stages=st2,
            )
        else:
            launch_kernel(
                _hopper_fp8_down_asym_kernel,
                (
                    "fp8_g2_asym",
                    dev_idx,
                    is_fp16,
                    fold_scale,
                    use_ev,
                    use_pdl_grp,
                    K,
                    I,
                    bm_main,
                    bm_tail,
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
                (
                    inter,
                    w2_p,
                    cache3,
                    s2_p,
                    weights_flat,
                    sorted_token_ids,
                    expert_ids,
                    num_tokens_post_padded,
                    K,
                    I,
                    EM,
                    num_routes,
                    I,
                    1,
                    w2_s0,
                    w2_s1,
                    w2_s2,
                    K,
                    1,
                    s2_s0,
                    s2_s1,
                    s2_s2,
                    bm_main,
                    bm_tail,
                    bn2,
                    gm2,
                    is_fp16,
                    fold_scale,
                    use_ev,
                    use_pdl_grp,
                ),
                stream_ptr=stream_ptr,
                num_warps=nw2,
                num_stages=st2,
                maxnreg=mr2,
                launch_pdl=use_pdl_grp,
            )
    else:
        launch_kernel(
            _hopper_fp8_down_kernel,
            (
                "fp8_g2",
                dev_idx,
                is_fp16,
                fold_scale,
                use_dp,
                use_ev,
                use_pdl_grp,
                K,
                I,
                block_m,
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
            (
                inter,
                w2_p,
                cache3,
                s2_p,
                weights_flat,
                sorted_token_ids,
                expert_ids,
                num_tokens_post_padded,
                K,
                I,
                EM,
                num_routes,
                I,
                1,
                w2_s0,
                w2_s1,
                w2_s2,
                K,
                1,
                s2_s0,
                s2_s1,
                s2_s2,
                block_m,
                bn2,
                gm2,
                is_fp16,
                fold_scale,
                use_dp,
                use_ev,
                use_pdl_grp,
            ),
            stream_ptr=stream_ptr,
            num_warps=nw2,
            num_stages=st2,
            maxnreg=mr2,
            launch_pdl=use_pdl_grp,
        )

    bsum = 256 if K <= 4096 else 512
    out_s0 = out_hidden_states.stride(0)
    launch_kernel(
        _fast_moe_sum_kernel,
        (
            "moe_sum",
            dev_idx,
            dtype,
            K,
            top_k,
            bsum,
            use_pdl_grp,
            out_al,
            out_s0 % 16 == 0,
        ),
        (M, triton.cdiv(K, bsum)),
        (cache3, out_hidden_states, M, K, top_k, out_s0, bsum, use_pdl_grp),
        stream_ptr=stream_ptr,
        num_warps=4,
        num_stages=1,
        launch_pdl=use_pdl_grp,
    )


def _validate_hopper_fp8_inputs(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    w1_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    group_size: int,
    output: Optional[torch.Tensor],
) -> bool:
    """Validate shapes, dtypes, devices, and strides before taking the Hopper FP8 fast path."""
    if (
        group_size != FP8_GROUP_SIZE
        or hidden_states.ndim != 2
        or topk_ids.ndim != 2
        or topk_weights.ndim != 2
        or w1.ndim != 3
        or w2.ndim != 3
        or w1_scale.ndim != 3
        or w2_scale.ndim != 3
        or hidden_states.device.type != "cuda"
        or hidden_states.dtype not in (torch.bfloat16, torch.float16)
        or not hidden_states.is_contiguous()
        or w1.dtype != torch.float8_e4m3fn
        or w2.dtype != torch.float8_e4m3fn
        or not w1.is_contiguous()
        or not w2.is_contiguous()
        or not w1_scale.is_contiguous()
        or not w2_scale.is_contiguous()
        or not topk_ids.is_contiguous()
        or not topk_weights.is_contiguous()
    ):
        return False

    dev = hidden_states.device
    if (
        w1.device != dev
        or w2.device != dev
        or w1_scale.device != dev
        or w2_scale.device != dev
        or topk_ids.device != dev
        or topk_weights.device != dev
    ):
        return False

    if output is not None and (
        output.shape != hidden_states.shape
        or output.dtype != hidden_states.dtype
        or output.device != dev
        or not output.is_contiguous()
    ):
        return False

    # BF16 shares FP32 exponent range so FP32 scales convert cleanly; FP16 activations
    # with FP32 scales fall back to preserve full FP32 scale range and precision.
    valid_scale_dtypes = (
        (torch.bfloat16, torch.float32)
        if hidden_states.dtype == torch.bfloat16
        else (torch.float16,)
    )
    if (
        w1_scale.dtype not in valid_scale_dtypes
        or w2_scale.dtype != w1_scale.dtype
    ):
        return False

    M, K = hidden_states.shape
    E, I2, _ = w1.shape
    if I2 % 2 != 0:
        return False
    I = I2 // 2
    if K < 512 or (K % FP8_GROUP_SIZE != 0) or (I % FP8_GROUP_SIZE != 0):
        return False
    return (
        w1.shape == (E, 2 * I, K)
        and w2.shape == (E, K, I)
        and w1_scale.shape == (E, 2 * I, K // FP8_GROUP_SIZE)
        and w2_scale.shape == (E, K, I // FP8_GROUP_SIZE)
        and topk_ids.size(0) == M
        and topk_ids.size(1) > 0
        and topk_weights.shape == topk_ids.shape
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
    if not _validate_hopper_fp8_inputs(
        hidden_states,
        w1,
        w2,
        w1_scale,
        w2_scale,
        topk_weights,
        topk_ids,
        group_size=group_size,
        output=output,
    ):
        return None

    M, K = hidden_states.shape
    E, I2, _ = w1.shape
    I = I2 // 2
    top_k = topk_ids.size(1)
    dev = hidden_states.device
    dev_idx = dev.index
    dtype = hidden_states.dtype

    destination = hidden_states if inplace else output
    if M == 0:
        if destination is not None:
            return destination
        return torch.empty_like(hidden_states)

    out_aliases_input = destination is not None and _output_aliases_inputs(
        destination, hidden_states, topk_ids, topk_weights
    )

    with torch.cuda.device(dev):
        if destination is not None and not out_aliases_input:
            out_buf = destination
        else:
            out_buf = torch.empty((M, K), dtype=dtype, device=dev)

        stream_ptr = get_current_stream_ptr(dev_idx)
        capturing = torch.cuda.is_current_stream_capturing()
        packed = get_packed_fp8(
            w1, w2, w1_scale, w2_scale, dtype, stream_ptr, capturing
        )

        bytes_per_token = max(top_k * (3 * I + K) * 2, 1)
        max_chunk_m = max(1, _MAX_CHUNK_WORK_BYTES // bytes_per_token)
        if M <= max_chunk_m:
            _run_hopper_fp8_chunk(
                hidden_states,
                packed,
                topk_weights,
                topk_ids,
                out_buf,
                E,
                K,
                I,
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
                    I,
                    stream_ptr,
                    capturing,
                )

        if destination is not None and out_aliases_input:
            destination.copy_(out_buf)
            return destination
        return out_buf
