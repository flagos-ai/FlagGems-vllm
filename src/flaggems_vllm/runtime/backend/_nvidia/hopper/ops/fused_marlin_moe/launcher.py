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

"""Hopper SM90 scheduling and low-overhead launcher for W4A16 (INT4 & MXFP4) MoE."""

from __future__ import annotations

from typing import Optional

import torch
import triton

from flaggems_vllm.runtime.backend._nvidia.hopper.ops.fused_marlin_moe.asym_kernels import (
    _hopper_w4a16_down_asym_kernel,
    _hopper_w4a16_gateup_silu_asym_kernel,
)
from flaggems_vllm.runtime.backend._nvidia.hopper.ops.fused_marlin_moe.kernels import (
    _align_1cta_vectorized_kernel,
    _align_stage1_count_kernel,
    _align_stage2_prefix_kernel,
    _align_stage3_scatter_kernel,
    _direct_down_atomic_kernel,
    _direct_gateup_silu_splitk_kernel,
    _direct_gateup_silu_zero_kernel,
    _fast_moe_sum_kernel,
    _hopper_w4a16_down_kernel,
    _hopper_w4a16_gateup_silu_kernel,
)
from flaggems_vllm.runtime.backend._nvidia.hopper.ops.fused_marlin_moe.pack import (
    BLOCK_K,
    INT4_GROUP_SIZE,
    MAX_SCRATCH_BYTES,
    MXFP4_GROUP_SIZE,
    align256,
    get_barrier,
    get_current_stream_ptr,
    get_packed_int4,
    get_packed_mxfp4,
    get_scratch,
    get_scratch_view,
    launch_kernel,
)

try:
    _MXFP4_SCALE_DTYPES = (torch.uint8, torch.float8_e8m0fnu)
except AttributeError:
    _MXFP4_SCALE_DTYPES = (torch.uint8,)


def _pick_direct_2k_schedule(
    M: int,
    E: int,
    K: int,
    I: int,
    is_mxfp4: bool,
    use_u32: bool,
):
    """Select empirically optimal 2-kernel direct-route tiles for tiny decode."""
    light_reg = (not is_mxfp4) or use_u32
    mr_g1_64 = 128 if light_reg else None
    mr_g1_32 = 96 if light_reg else 128
    mr_g2_64 = 80 if not is_mxfp4 else 96

    if M == 1:
        if I <= 512:
            bn1 = 64 if I % 64 == 0 else 32
            sk1 = 8 if (K // BLOCK_K) >= 16 else (4 if (K // BLOCK_K) >= 4 else 1)
            bn2 = 64
            sk2 = 2 if (I // BLOCK_K) >= 2 else 1
            return (bn1, 4, 3, mr_g1_64, sk1), (bn2, 4, 3, mr_g2_64, sk2)
        if I <= 1024:
            sk1 = 4 if (K // BLOCK_K) >= 8 else 1
            return (64, 4, 3, mr_g1_64, sk1), (64, 4, 3, mr_g2_64, 1)
        if I <= 2048:
            if K <= 4096:
                sk1 = 2 if (K // BLOCK_K) >= 4 else 1
                return (64, 4, 3, mr_g1_64, sk1), (64, 4, 4, mr_g2_64, 1)
            return (64, 4, 4, mr_g1_64, 1), (64, 4, 3, mr_g2_64, 1)
        sk2 = 4 if (I // BLOCK_K) >= 4 else 1
        return (64, 4, 3, mr_g1_64, 1), (64, 4, 3, mr_g2_64, sk2)

    if I <= 512:
        if M <= 4 and I % 64 == 0 and (K // BLOCK_K) >= 4:
            sk1 = 4 if M == 2 else 2
            bn2 = 128 if K % 128 == 0 else 64
            sk2 = 2 if (M == 2 and (I // BLOCK_K) >= 2) else 1
            return (64, 4, 3, mr_g1_64, sk1), (bn2, 4, 3, 128, sk2)
        return (32, 2, 4, mr_g1_32, 1), (64, 4, 2, mr_g2_64, 1)

    if K > 4096:
        return (32, 2, 4, mr_g1_32, 1), (128, 4, 3, 128, 1)
    if I >= 2048:
        return (64, 4, 3, mr_g1_64, 1), (128, 4, 3, 128, 1)
    return (64, 4, 3, mr_g1_64, 1), (64, 4, 4, mr_g2_64, 1)


def _pick_hopper_schedule(
    M: int, E: int, K: int, I: int, top_k: int, is_mxfp4: bool, use_u32: bool
):
    """Select empirically tuned H800 tiling across sparse, weight-stationary, and dense regimes."""
    rpe = (M * top_k) / max(E, 1)
    num_k2_tiles = I // BLOCK_K
    light_reg = (not is_mxfp4) or use_u32

    # For low-expert MoE (e.g. Mixtral E=8) at medium batch sizes, asymmetric
    # weight-stationary super-blocks (32+16=48, 64+16=80) avoid both L2-evicting
    # multi-block weight re-reads and 2x power-of-2 padding waste.
    if E <= 32 and M <= 512 and 22.0 < rpe <= 44.0:
        mr1 = 168 if not is_mxfp4 else None
        st2 = 2 if num_k2_tiles <= 2 else 4
        return (
            48,
            16,
            (64, BLOCK_K, 1, 4, 3, mr1),
            (128, BLOCK_K, 1, 8, st2, 128),
        )
    if E <= 32 and M <= 512 and 44.0 < rpe <= 72.0:
        st2 = 2 if num_k2_tiles <= 2 else (4 if not is_mxfp4 else 3)
        return (
            80,
            16,
            (64, BLOCK_K, 1, 4, 3, None),
            (128, BLOCK_K, 1, 8, st2, 128),
        )

    if (E >= 32 and rpe <= 5.5) or (E < 32 and rpe <= 4.5):
        block_m = 8
    elif rpe <= 13.0:
        block_m = 16
    elif rpe <= 22.0:
        block_m = 32
    elif rpe <= 70.0:
        block_m = 64
    else:
        block_m = 128

    gm = 1 if (E >= 64 or rpe <= 70.0) else 4
    bk1 = BLOCK_K
    if block_m == 8:
        bn1 = 64
        nw1 = 4
        st1 = (
            3
            if (K > 4096 and M <= 8)
            else (4 if (K > 4096 or (E < 32 and M <= 4)) else 3)
        )
        mr1 = 128 if light_reg else None
    elif block_m == 16:
        bn1 = 64
        nw1 = 4
        st1 = 3
        mr1 = None if E < 32 else 128
    elif block_m == 32:
        bn1, nw1 = 64, 4
        st1 = 4 if (E < 32 and light_reg) else 3
        mr1 = None
    elif block_m == 64:
        bn1, nw1, st1, mr1 = 64, 4, 3, None
    else:
        bn1, nw1, st1, mr1 = 128, 8, 3, None

    bk2 = BLOCK_K
    if block_m == 8:
        if E < 32 and M >= 16 and K % 256 == 0 and not is_mxfp4:
            bn2, nw2, st2, mr2 = 256, 4, 3, 128
        elif I <= 512 or (
            E >= 64 and M >= 16 and (K > 4096 or (is_mxfp4 and use_u32))
        ):
            bn2, nw2, st2, mr2 = 128, 4, 3, 128
        else:
            bn2 = 64
            nw2 = 4
            st2 = 3 if (E >= 64 and K > 4096 and M <= 8) else 4
            mr2 = 80 if not is_mxfp4 else 96
    elif block_m == 16:
        if I <= 512:
            bn2 = 256 if not is_mxfp4 else 128
            nw2, st2, mr2 = 4, 2, 128
        elif E < 32:
            bn2, nw2, st2, mr2 = 128, 8, 3, 128
        elif K % 256 == 0 and not is_mxfp4:
            bn2, nw2, st2, mr2 = 256, 4, 3, 128
        else:
            bn2, nw2, st2, mr2 = 128, 4, 3, 128
    elif block_m == 32:
        bn2, nw2 = 128, 8
        st2 = 2 if num_k2_tiles <= 2 else (4 if (E < 32 and light_reg) else 3)
        mr2 = 128
    elif block_m == 64:
        bn2, nw2 = 128, 8
        st2 = 2 if num_k2_tiles <= 2 else 3
        mr2 = 128 if rpe <= 48.0 else None
    else:
        bn2 = 256 if I <= 512 else 128
        nw2 = 8
        st2 = 2 if num_k2_tiles <= 2 else 3
        mr2 = None

    return (
        block_m,
        0,
        (bn1, bk1, gm, nw1, st1, mr1),
        (bn2, bk2, gm, nw2, st2, mr2),
    )


def _output_aliases_inputs(
    out_tensor: torch.Tensor,
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
) -> bool:
    out_storage = out_tensor.untyped_storage().data_ptr()
    return (
        out_storage == hidden_states.untyped_storage().data_ptr()
        or out_storage == topk_ids.untyped_storage().data_ptr()
        or out_storage == topk_weights.untyped_storage().data_ptr()
    )


def _run_hopper_w4a16(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    w1_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    is_mxfp4: bool,
    group_size: int,
    apply_router_weight_on_input: bool,
    inplace: bool,
    output: Optional[torch.Tensor],
) -> torch.Tensor:
    M, K = hidden_states.shape
    E = w1.size(0)
    I = w1.size(1) // 2
    top_k = topk_ids.size(1)
    dev = hidden_states.device
    dev_idx = dev.index
    dtype = hidden_states.dtype
    is_fp16 = dtype == torch.float16

    if M == 0:
        if output is not None:
            return output
        return hidden_states if inplace else torch.empty_like(hidden_states)

    if output is not None:
        out_hidden_states = output
        out_aliases_input = _output_aliases_inputs(
            out_hidden_states, hidden_states, topk_ids, topk_weights
        )
    elif inplace:
        out_hidden_states = hidden_states
        out_aliases_input = True
    else:
        out_hidden_states = torch.empty_like(hidden_states)
        out_aliases_input = False

    capturing = torch.cuda.is_current_stream_capturing()
    stream_ptr = get_current_stream_ptr(dev_idx)

    if is_mxfp4:
        pm = get_packed_mxfp4(
            w1, w2, w1_scale, w2_scale, dtype, stream_ptr, capturing
        )
    else:
        pm = get_packed_int4(w1, w2, w1_scale, w2_scale, stream_ptr, capturing)

    (
        w1_p,
        w2_p,
        s1_p,
        s2_p,
        fold_scale,
        use_u32,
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
    ) = pm

    num_routes = M * top_k
    ids_flat = topk_ids if topk_ids.is_contiguous() else topk_ids.contiguous()
    weights_flat = (
        topk_weights if topk_weights.is_contiguous() else topk_weights.contiguous()
    )
    ids_al = ids_flat.data_ptr() % 16 == 0
    x_al = hidden_states.data_ptr() % 16 == 0
    x_s0 = hidden_states.stride(0)

    # ========================================================================
    # Fast 2-Kernel Direct-Route Path for tiny decode (with split-K1 barrier)
    # ========================================================================
    use_direct_2k = (
        M == 1
        or (M <= 4 and E >= 64)
        or (M <= 8 and E >= 64 and I <= 512)
    ) and (M * K <= 65536)

    if use_direct_2k:
        (bn1, nw1, st1, mr1, sk1), (bn2, nw2, st2, mr2, sk2) = (
            _pick_direct_2k_schedule(M, E, K, I, is_mxfp4, use_u32)
        )
        num_n1 = I // bn1
        num_tiles = num_routes * num_n1

        inter_nbytes = num_routes * I * 2
        inter_bytes = align256(inter_nbytes)
        part_nbytes = (num_tiles * sk1 * 2 * bn1 * 4) if sk1 > 1 else 0
        scratch = get_scratch(
            dev, stream_ptr, inter_bytes + align256(part_nbytes), capturing
        )
        inter = get_scratch_view(
            dev_idx, stream_ptr, scratch, 0, (num_routes, I), dtype, inter_nbytes
        )

        if out_aliases_input:
            out_buf = torch.empty((M, K), dtype=dtype, device=dev)
            can_fuse_zero = True
        else:
            out_buf = out_hidden_states
            can_fuse_zero = out_buf.is_contiguous()
            if not can_fuse_zero:
                out_buf.zero_()

        zero_elems = (M * K) if can_fuse_zero else 0
        out_al = out_buf.data_ptr() % 16 == 0
        x_s0_al = x_s0 % 16 == 0
        # Enable Hopper PDL on tiny M <= 4 to overlap G1 tail wave with G2 launch.
        use_pdl = M <= 4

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
                _direct_gateup_silu_splitk_kernel,
                (
                    "d2k_g1_sk",
                    dev_idx,
                    is_mxfp4,
                    is_fp16,
                    fold_scale,
                    use_u32,
                    use_pdl,
                    I,
                    K,
                    bn1,
                    sk1,
                    group_size,
                    top_k,
                    zero_elems,
                    apply_router_weight_on_input,
                    nw1,
                    st1,
                    mr1,
                    ids_flat.dtype,
                    weights_flat.dtype,
                    x_al,
                    x_s0_al,
                    w1_al,
                    s1_al,
                    out_al,
                ),
                (num_routes, num_n1, sk1),
                (
                    hidden_states,
                    w1_p,
                    part,
                    bar,
                    inter,
                    out_buf,
                    s1_p,
                    ids_flat,
                    weights_flat,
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
                    8,
                    bn1,
                    BLOCK_K,
                    group_size,
                    sk1,
                    top_k,
                    zero_elems,
                    apply_router_weight_on_input,
                    is_mxfp4,
                    is_fp16,
                    fold_scale,
                    use_u32,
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
                _direct_gateup_silu_zero_kernel,
                (
                    "d2k_g1",
                    dev_idx,
                    is_mxfp4,
                    is_fp16,
                    fold_scale,
                    use_u32,
                    use_pdl,
                    I,
                    K,
                    bn1,
                    group_size,
                    top_k,
                    zero_elems,
                    apply_router_weight_on_input,
                    nw1,
                    st1,
                    mr1,
                    ids_flat.dtype,
                    weights_flat.dtype,
                    x_al,
                    x_s0_al,
                    w1_al,
                    s1_al,
                    out_al,
                ),
                (num_routes, num_n1),
                (
                    hidden_states,
                    w1_p,
                    inter,
                    out_buf,
                    s1_p,
                    ids_flat,
                    weights_flat,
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
                    8,
                    bn1,
                    BLOCK_K,
                    group_size,
                    top_k,
                    zero_elems,
                    apply_router_weight_on_input,
                    is_mxfp4,
                    is_fp16,
                    fold_scale,
                    use_u32,
                    use_pdl,
                ),
                stream_ptr=stream_ptr,
                num_warps=nw1,
                num_stages=st1,
                maxnreg=mr1,
                launch_pdl=use_pdl,
            )

        out_s0 = out_buf.stride(0)
        launch_kernel(
            _direct_down_atomic_kernel,
            (
                "d2k_g2",
                dev_idx,
                is_mxfp4,
                is_fp16,
                fold_scale,
                use_u32,
                use_pdl,
                K,
                I,
                bn2,
                group_size,
                sk2,
                top_k,
                not apply_router_weight_on_input,
                nw2,
                st2,
                mr2,
                ids_flat.dtype,
                weights_flat.dtype,
                w2_al,
                s2_al,
                out_al,
                out_s0 % 16 == 0,
            ),
            (num_routes, K // bn2, sk2),
            (
                inter,
                w2_p,
                out_buf,
                s2_p,
                ids_flat,
                weights_flat,
                K,
                I,
                w2_s0,
                w2_s1,
                w2_s2,
                out_s0,
                1,
                s2_s0,
                s2_s1,
                s2_s2,
                8,
                bn2,
                BLOCK_K,
                group_size,
                sk2,
                top_k,
                not apply_router_weight_on_input,
                is_mxfp4,
                is_fp16,
                fold_scale,
                use_u32,
                use_pdl,
            ),
            stream_ptr=stream_ptr,
            num_warps=nw2,
            num_stages=st2,
            maxnreg=mr2,
            launch_pdl=use_pdl,
        )

        if out_aliases_input:
            out_hidden_states.copy_(out_buf)
        return out_hidden_states

    # ========================================================================
    # Grouped-Expert Static-Loop WGMMA / Weight-Stationary / BM=8 MMA Path
    # ========================================================================
    block_m, bm_tail, cfg1, cfg2 = _pick_hopper_schedule(
        M, E, K, I, top_k, is_mxfp4, use_u32
    )
    bn1, bk1, gm1, nw1, st1, mr1 = cfg1
    bn2, bk2, gm2, nw2, st2, mr2 = cfg2

    max_blocks = min(num_routes, triton.cdiv(num_routes, block_m) + E)
    EM = max_blocks * block_m
    s_aligned = ((EM + 3) // 4) * 4
    e_aligned = ((max_blocks + 3) // 4) * 4
    exp_pow2 = max(16, triton.next_power_of_2(E))

    align_bytes = align256((s_aligned + e_aligned + 4 + 2 * exp_pow2) * 4)
    inter_nbytes = num_routes * I * 2
    inter_bytes = align256(inter_nbytes)
    cache3_nbytes = M * top_k * K * 2
    cache3_bytes = align256(cache3_nbytes)
    use_scratch_cache3 = (align_bytes + inter_bytes + cache3_bytes) <= MAX_SCRATCH_BYTES
    total_scratch = align_bytes + inter_bytes + (cache3_bytes if use_scratch_cache3 else 0)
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

    use_1cta_align = num_routes <= 4096 and exp_pow2 <= 1024
    use_pdl_grp = use_1cta_align and ((E >= 64 and M <= 8) or (E < 32 and M <= 128))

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
        counts[:E].zero_()
        BR = 512
        grid_r = (triton.cdiv(num_routes, BR),)
        launch_kernel(
            _align_stage1_count_kernel,
            ("align_s1", dev_idx, ids_flat.dtype, ids_al, BR),
            grid_r,
            (ids_flat, counts, num_routes, BR),
            stream_ptr=stream_ptr,
            num_warps=4,
            num_stages=1,
        )
        launch_kernel(
            _align_stage2_prefix_kernel,
            ("align_s2", dev_idx, E, block_m),
            (1,),
            (counts, starts, expert_ids, num_tokens_post_padded, E, exp_pow2, block_m),
            stream_ptr=stream_ptr,
            num_warps=4,
            num_stages=1,
        )
        launch_kernel(
            _align_stage3_scatter_kernel,
            ("align_s3", dev_idx, ids_flat.dtype, ids_al, BR),
            grid_r,
            (ids_flat, counts, starts, sorted_token_ids, num_routes, BR),
            stream_ptr=stream_ptr,
            num_warps=4,
            num_stages=1,
        )

    inter = get_scratch_view(
        dev_idx, stream_ptr, scratch, align_bytes, (num_routes, I), dtype, inter_nbytes
    )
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

    apply_before = apply_router_weight_on_input
    apply_after = (not apply_router_weight_on_input) and (M >= 512)
    mul_in_gemm2 = not (apply_before or apply_after)

    grid1 = (triton.cdiv(EM, block_m) * triton.cdiv(I, bn1),)
    grid2 = (triton.cdiv(EM, block_m) * triton.cdiv(K, bn2),)

    if bm_tail > 0:
        bm_main = block_m - bm_tail
        launch_kernel(
            _hopper_w4a16_gateup_silu_asym_kernel,
            (
                "gemm1_asym",
                dev_idx,
                is_mxfp4,
                is_fp16,
                fold_scale,
                use_u32,
                use_pdl_grp,
                I,
                K,
                bm_main,
                bm_tail,
                bn1,
                bk1,
                gm1,
                group_size,
                apply_before,
                apply_after,
                top_k,
                nw1,
                st1,
                mr1,
                weights_flat.dtype,
                x_al,
                x_s0 % 16 == 0,
                w1_al,
                s1_al,
            ),
            grid1,
            (
                hidden_states,
                w1_p,
                inter,
                s1_p,
                weights_flat,
                sorted_token_ids,
                expert_ids,
                num_tokens_post_padded,
                I,
                K,
                EM,
                num_routes,
                x_s0,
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
                bk1,
                gm1,
                group_size,
                apply_before,
                apply_after,
                top_k,
                is_mxfp4,
                is_fp16,
                fold_scale,
                use_u32,
                use_pdl_grp,
            ),
            stream_ptr=stream_ptr,
            num_warps=nw1,
            num_stages=st1,
            maxnreg=mr1,
            launch_pdl=use_pdl_grp,
        )
        launch_kernel(
            _hopper_w4a16_down_asym_kernel,
            (
                "gemm2_asym",
                dev_idx,
                is_mxfp4,
                is_fp16,
                fold_scale,
                use_u32,
                use_pdl_grp,
                K,
                I,
                bm_main,
                bm_tail,
                bn2,
                bk2,
                gm2,
                group_size,
                mul_in_gemm2,
                nw2,
                st2,
                mr2,
                weights_flat.dtype,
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
                bk2,
                gm2,
                group_size,
                mul_in_gemm2,
                is_mxfp4,
                is_fp16,
                fold_scale,
                use_u32,
                use_pdl_grp,
            ),
            stream_ptr=stream_ptr,
            num_warps=nw2,
            num_stages=st2,
            maxnreg=mr2,
            launch_pdl=use_pdl_grp,
        )
    else:
        use_halfk = (block_m == 64) and (not is_mxfp4) and (not is_fp16)
        launch_kernel(
            _hopper_w4a16_gateup_silu_kernel,
            (
                "gemm1",
                dev_idx,
                is_mxfp4,
                is_fp16,
                fold_scale,
                use_u32,
                use_halfk,
                use_pdl_grp,
                I,
                K,
                block_m,
                bn1,
                bk1,
                gm1,
                group_size,
                apply_before,
                apply_after,
                top_k,
                nw1,
                st1,
                mr1,
                weights_flat.dtype,
                x_al,
                x_s0 % 16 == 0,
                w1_al,
                s1_al,
            ),
            grid1,
            (
                hidden_states,
                w1_p,
                inter,
                s1_p,
                weights_flat,
                sorted_token_ids,
                expert_ids,
                num_tokens_post_padded,
                I,
                K,
                EM,
                num_routes,
                x_s0,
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
                bk1,
                gm1,
                group_size,
                apply_before,
                apply_after,
                top_k,
                is_mxfp4,
                is_fp16,
                fold_scale,
                use_u32,
                use_halfk,
                use_pdl_grp,
            ),
            stream_ptr=stream_ptr,
            num_warps=nw1,
            num_stages=st1,
            maxnreg=mr1,
            launch_pdl=use_pdl_grp,
        )
        launch_kernel(
            _hopper_w4a16_down_kernel,
            (
                "gemm2",
                dev_idx,
                is_mxfp4,
                is_fp16,
                fold_scale,
                use_u32,
                use_pdl_grp,
                K,
                I,
                block_m,
                bn2,
                bk2,
                gm2,
                group_size,
                mul_in_gemm2,
                nw2,
                st2,
                mr2,
                weights_flat.dtype,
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
                bk2,
                gm2,
                group_size,
                mul_in_gemm2,
                is_mxfp4,
                is_fp16,
                fold_scale,
                use_u32,
                use_pdl_grp,
            ),
            stream_ptr=stream_ptr,
            num_warps=nw2,
            num_stages=st2,
            maxnreg=mr2,
            launch_pdl=use_pdl_grp,
        )

    BK = 1024 if K >= 1024 else 256
    out_s0 = out_hidden_states.stride(0)
    launch_kernel(
        _fast_moe_sum_kernel,
        (
            "moe_sum",
            dev_idx,
            dtype,
            K,
            top_k,
            BK,
            use_pdl_grp,
            out_hidden_states.data_ptr() % 16 == 0,
            out_s0 % 16 == 0,
        ),
        (M, triton.cdiv(K, BK)),
        (cache3, out_hidden_states, M, K, top_k, out_s0, BK, use_pdl_grp),
        stream_ptr=stream_ptr,
        num_warps=8 if BK >= 1024 else 4,
        num_stages=1,
        launch_pdl=use_pdl_grp,
    )

    return out_hidden_states


def _validate_hopper_inputs(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    w1_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    is_mxfp4: bool,
    activation: str,
    group_size: int,
    output: Optional[torch.Tensor],
) -> bool:
    """Validate shapes, dtypes, devices, and strides before taking the Hopper fast path."""
    expected_gs = MXFP4_GROUP_SIZE if is_mxfp4 else INT4_GROUP_SIZE
    if (
        activation != "silu"
        or group_size != expected_gs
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
        or w1.dtype != torch.uint8
        or w2.dtype != torch.uint8
        or w1.stride(-1) != 1
        or w2.stride(-1) != 1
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
        or output.stride(-1) != 1
    ):
        return False

    if is_mxfp4:
        if (
            w1_scale.dtype not in _MXFP4_SCALE_DTYPES
            or w2_scale.dtype not in _MXFP4_SCALE_DTYPES
        ):
            return False
    elif (
        w1_scale.dtype != hidden_states.dtype
        or w2_scale.dtype != hidden_states.dtype
    ):
        return False

    M, K = hidden_states.shape
    E, I2, _ = w1.shape
    if I2 % 2 != 0:
        return False
    I = I2 // 2
    if (K % BLOCK_K != 0) or (I % BLOCK_K != 0):
        return False
    return (
        w1.shape == (E, 2 * I, K // 2)
        and w2.shape == (E, K, I // 2)
        and w1_scale.shape == (E, 2 * I, K // group_size)
        and w2_scale.shape == (E, K, I // group_size)
        and topk_ids.size(0) == M
        and topk_ids.size(1) > 0
        and topk_weights.shape == topk_ids.shape
    )


def fused_marlin_moe_w4a16_int4_hopper(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    w1_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    activation: str = "silu",
    group_size: int = INT4_GROUP_SIZE,
    apply_router_weight_on_input: bool = False,
    inplace: bool = False,
    output: Optional[torch.Tensor] = None,
) -> Optional[torch.Tensor]:
    """Hopper H800 fast path for GPTQ uint4b8 W4A16 MoE. Returns None to fall back."""
    if not _validate_hopper_inputs(
        hidden_states,
        w1,
        w2,
        w1_scale,
        w2_scale,
        topk_weights,
        topk_ids,
        is_mxfp4=False,
        activation=activation,
        group_size=group_size,
        output=output,
    ):
        return None
    with torch.cuda.device(hidden_states.device):
        return _run_hopper_w4a16(
            hidden_states,
            w1,
            w2,
            w1_scale,
            w2_scale,
            topk_weights,
            topk_ids,
            is_mxfp4=False,
            group_size=group_size,
            apply_router_weight_on_input=apply_router_weight_on_input,
            inplace=inplace,
            output=output,
        )


def fused_marlin_moe_w4a16_mxfp4_hopper(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    w1_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    activation: str = "silu",
    group_size: int = MXFP4_GROUP_SIZE,
    apply_router_weight_on_input: bool = False,
    inplace: bool = False,
    output: Optional[torch.Tensor] = None,
) -> Optional[torch.Tensor]:
    """Hopper H800 fast path for MXFP4 (FP4 E2M1 + per-32 E8M0) MoE. Returns None to fall back."""
    if not _validate_hopper_inputs(
        hidden_states,
        w1,
        w2,
        w1_scale,
        w2_scale,
        topk_weights,
        topk_ids,
        is_mxfp4=True,
        activation=activation,
        group_size=group_size,
        output=output,
    ):
        return None
    with torch.cuda.device(hidden_states.device):
        return _run_hopper_w4a16(
            hidden_states,
            w1,
            w2,
            w1_scale,
            w2_scale,
            topk_weights,
            topk_ids,
            is_mxfp4=True,
            group_size=group_size,
            apply_router_weight_on_input=apply_router_weight_on_input,
            inplace=inplace,
            output=output,
        )
