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

"""PPU sparse direct, grouped, and register-GEMV Marlin MoE scheduling and launchers."""

from typing import NamedTuple, Optional, Tuple

import torch
import triton
import triton.language as tl

from flaggems_vllm.ops.fused_marlin_moe import (
    QUANT_TYPE_FP4_E2M1,
    QUANT_TYPE_FP8_E4M3,
    QUANT_TYPE_UINT4B8,
    QUANT_TYPE_UINT8B128,
)
from flaggems_vllm.ops.moe_align_block_size import (
    moe_align_block_size_singleton,
    moe_align_block_size_small_grouped,
)
from flaggems_vllm.ops.moe_sum import moe_sum
from flaggems_vllm.ops.silu_and_mul import silu_and_mul_out
from flaggems_vllm.runtime.backend._thead.ops.fused_marlin_moe.direct_kernels import (
    check_routed_fp8_scales,
    fp8_gemv_gate_up_silu_kernel,
    fp8_gemv_reg_kernel,
    fp8_safety_and_routes,
    init_route_workspace,
    marlin_moe_gemm_direct_kernel,
    marlin_moe_gemm_grouped_kernel,
    marlin_moe_gemm_reduce_direct_kernel,
    marlin_moe_gemm_silu_direct_kernel,
    marlin_moe_matvec_direct_kernel,
    reduce_m1_output_kernel,
    reduce_split_silu_kernel,
    silu_and_stage_routed_kernel,
    stage_bf16_activation_pairs_kernel,
    stage_routed_activations_kernel,
    tiny_fp8_down_reduce,
    w8_one_cta_routes,
    w8_small_routes_kernel,
)
from flaggems_vllm.runtime.backend._thead.ops.fused_marlin_moe.mxfp4_kernels import (
    mxfp4_gemv_gate_up_silu_kernel,
    mxfp4_gemv_reg_kernel,
    mxfp4_simt_bm2_kernel,
    raw_mxfp4_bk256_kernel,
    raw_mxfp4_k256_ntile_kernel,
)
from flaggems_vllm.runtime.backend._thead.ops.fused_marlin_moe.raw_kernels import (
    marlin_moe_gemm_grouped_narrow_kernel,
    marlin_moe_gemm_grouped_square_kernel,
    quantized_wide128_fp8_kernel,
    quantized_wide_grouped_kernel,
    raw_w4_square_kernel,
)
from flaggems_vllm.utils.shape_utils import MarlinMoEShape, align_marlin_routes_no_tle

_PPU_DENSE_MIN_TOKENS = 4096


LARGE_SCALE_WARP_THRESHOLD = 8 * 1024

MAX_COMPACT_SCALE_ELEMENTS = 16 * 1024

_PPU_DIRECT_ROUTE_LIMIT = 32

_PPU_W8_PAIR_ALIGN_MAX_ROUTES = 32

_PPU_SMALL_ALIGN_MAX_EXPERTS = 256

_PPU_SMALL_ALIGN_MAX_TOPK = 6


class ScaleLayout(NamedTuple):
    # Kernel argument order: expert, quantization group, output channel.
    strides: Tuple[int, int, int]
    max_offset: int


class QuantizedStage(NamedTuple):
    weight: torch.Tensor
    scale: torch.Tensor
    scale_safe: Optional[torch.Tensor]
    layout: ScaleLayout


class MarlinCall(NamedTuple):
    shape: MarlinMoEShape
    hidden_states: torch.Tensor
    w1: torch.Tensor
    w2: torch.Tensor
    w1_scale: torch.Tensor
    w2_scale: torch.Tensor
    topk_weights: torch.Tensor
    topk_ids: torch.Tensor
    out: torch.Tensor
    group_size: int
    quant_type_id: int
    apply_router_weight_on_input: bool
    compute_type: tl.dtype


class SparsePlan(NamedTuple):
    packed_fp8: bool
    wide_fp8_gate_shape: bool
    use_wide_tile: bool
    use_wide128_tile: bool
    raw_w8: bool
    raw_w4: bool
    raw_mx_bk256: bool
    direct: bool
    is_tiny_int8_matvec: bool
    small_fp8_gate: bool
    decode_fp8_gate: bool
    is_joint_safety: bool


def _fp8_safety_chunk_plan(
    s1: torch.Tensor,
    s2: torch.Tensor,
    fp8_safety: Tuple[torch.Tensor, torch.Tensor],
    num_experts: int,
    allow_chunking: bool,
) -> Tuple[int, int, int]:
    chunks = (
        8
        if allow_chunking
        and num_experts <= 16
        and max(s1.size(1) * s1.size(2), s2.size(1) * s2.size(2)) >= 65536
        else 1
    )
    if chunks > 1:
        fp8_safety[0].fill_(1)
        fp8_safety[1].fill_(1)
    b1 = min(
        MAX_COMPACT_SCALE_ELEMENTS,
        triton.next_power_of_2(triton.cdiv(s1.size(1) * s1.size(2), chunks)),
    )
    b2 = min(
        MAX_COMPACT_SCALE_ELEMENTS,
        triton.next_power_of_2(triton.cdiv(s2.size(1) * s2.size(2), chunks)),
    )
    return chunks, b1, b2


def align_grouped_tokens(
    topk_ids: torch.Tensor,
    block_m: int,
    num_experts: int,
    fp8_scales: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    fp8_safety: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    is_one_cta: bool = False,
    packed_width: bool = False,
    is_mxfp4: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if is_one_cta:
        routes = topk_ids.numel()
        max_padded_routes = min(routes * block_m, routes + num_experts * (block_m - 1))
        sorted_ids = torch.empty(
            (max_padded_routes,), device=topk_ids.device, dtype=torch.int32
        )
        experts = torch.empty(
            (triton.cdiv(max_padded_routes, block_m),),
            device=topk_ids.device,
            dtype=torch.int32,
        )
        padded = torch.empty((1,), device=topk_ids.device, dtype=torch.int32)
        rank = torch.empty((num_experts,), device=topk_ids.device, dtype=torch.int32)
        # Stream launch order makes the global writes visible before scatter and atomics.
        init_route_workspace[(triton.cdiv(max(max_padded_routes, num_experts), 256),)](
            sorted_ids, rank, routes, max_padded_routes, num_experts, 256
        )
        warps = 8 if routes <= 128 else 16
        if fp8_scales is None:
            w8_one_cta_routes[(1,)](
                topk_ids,
                sorted_ids,
                experts,
                padded,
                rank,
                routes,
                block_m,
                triton.next_power_of_2(max(routes, warps * 32)),
                triton.next_power_of_2(num_experts),
                num_warps=warps,
                num_stages=1,
            )
        else:
            s1, s2 = fp8_scales
            chunks, b1, b2 = _fp8_safety_chunk_plan(
                s1, s2, fp8_safety, num_experts, routes > num_experts
            )
            warps = max(warps, 16 if max(b1, b2) >= LARGE_SCALE_WARP_THRESHOLD else 4)
            safety_ctas = (
                num_experts * chunks
                if chunks > 1
                else (routes if routes <= num_experts else num_experts)
            )
            fp8_safety_and_routes[(safety_ctas + 1,)](
                s1,
                s2,
                *fp8_safety,
                topk_ids,
                sorted_ids,
                experts,
                padded,
                rank,
                num_experts,
                s1.size(1),
                s1.size(2),
                s2.size(1),
                s2.size(2),
                *s1.stride(),
                *s2.stride(),
                b1,
                b2,
                routes,
                block_m,
                triton.next_power_of_2(max(routes, warps * 32)),
                triton.next_power_of_2(num_experts),
                PACK_WIDTH=packed_width,
                CHUNKS=chunks,
                IS_MXFP4=is_mxfp4,
                num_warps=warps,
                num_stages=1,
            )
        return sorted_ids, experts, padded
    aligned, cumsum = align_marlin_routes_no_tle(topk_ids, block_m, num_experts)
    if fp8_scales is not None:
        s1, s2 = fp8_scales
        chunks, b1, b2 = _fp8_safety_chunk_plan(s1, s2, fp8_safety, num_experts, True)
        check_routed_fp8_scales[(num_experts * chunks,)](
            s1,
            s2,
            *fp8_safety,
            cumsum,
            *s1.shape[1:],
            *s2.shape[1:],
            *s1.stride(),
            *s2.stride(),
            b1,
            b2,
            CHUNKS=chunks,
            IS_MXFP4=is_mxfp4,
            num_warps=16 if max(b1, b2) >= LARGE_SCALE_WARP_THRESHOLD else 4,
        )
    return aligned


def select_direct_block_n(n: int) -> int:
    if n <= 32:
        return 32
    if n < 512:
        return 64
    return 128


def select_grouped_config(
    num_rows: int,
    reduction_size: int,
    num_columns: int,
    block_m: int,
    quant_type_id: int,
) -> Tuple[int, int, int, int]:
    if quant_type_id == QUANT_TYPE_UINT8B128 and block_m <= 32:
        # Sparse INT8 expert batches spill with 256-wide decoded tiles. A
        # 128-wide tile keeps both GEMMs resident across the upstream shapes.
        return 128, 1, 4, 3
    if quant_type_id == QUANT_TYPE_FP8_E4M3 and block_m <= 32:
        # Sparse FP8 expert batches need smaller decoded tiles to avoid spills.
        return (
            128 if reduction_size > num_columns else 64,
            1 if num_rows < 512 else 8,
            4,
            3,
        )
    if 256 <= num_rows <= 512 and reduction_size > num_columns:
        return 128, 1, 4, 3
    if num_rows < 512:
        return 256, 1, 8, 3
    if num_rows >= 4096:
        return 128, 8, 4, 3
    if num_rows == 2048 and reduction_size > num_columns:
        return 256, 8, 8, 2
    return 256, 8, 8, 3


def select_grouped_block_m(num_rows: int, num_experts: int, top_k: int) -> int:
    routes = num_rows * top_k
    if routes <= 16 * num_experts:
        return 16
    if routes <= 32 * num_experts:
        return 32
    return 64


def use_direct_route(
    num_rows: int,
    num_experts: int,
    top_k: int,
    hidden_size: int,
    intermediate_size: int,
) -> bool:
    routes = num_rows * top_k
    if num_experts <= 8 and routes >= num_experts:
        return False
    max_output_n = max(hidden_size, 2 * intermediate_size)
    block_n = select_direct_block_n(max_output_n)
    n_tiles = triton.cdiv(max_output_n, block_n)
    max_routes_by_grid = 65535 // n_tiles
    return routes <= min(_PPU_DIRECT_ROUTE_LIMIT, max_routes_by_grid)


def raw_tile_modes(call: MarlinCall, use_wide_tile: bool) -> Tuple[bool, bool]:
    tokens, hidden, intermediate, experts, top_k = call.shape
    if (
        call.compute_type != tl.bfloat16
        or hidden % 128
        or intermediate % 128
        or not (tokens * top_k <= 16 * experts or use_wide_tile)
    ):
        return False, False
    bf16_group = (
        call.group_size == 128
        and call.w1_scale.dtype == call.w2_scale.dtype == torch.bfloat16
    )
    raw_w8 = bf16_group and call.quant_type_id in (
        QUANT_TYPE_UINT8B128,
        QUANT_TYPE_FP8_E4M3,
    )
    raw_w4 = (bf16_group and call.quant_type_id == QUANT_TYPE_UINT4B8) or (
        call.group_size == 32 and call.quant_type_id == QUANT_TYPE_FP4_E2M1
    )
    return raw_w8, raw_w4


def direct_schedule(
    call: MarlinCall,
    workspace_limit: int,
    packed_fp8: bool,
    wide_fp8_gate_shape: bool,
    raw_w8: bool,
    raw_w4: bool,
) -> Tuple[bool, bool, bool, bool]:
    tokens, hidden, intermediate, experts, top_k = call.shape
    routes = tokens * top_k
    # Sparse raw tiles pad to eight rows; account for both staged activations.
    padded_routes = routes + 7 * experts
    sparse_bytes = (
        4 * (experts + 1) ** 2
        + 16 * padded_routes
        + 2 * padded_routes * (hidden + intermediate)
        + 2 * tokens * top_k * (hidden + 2 * intermediate)
        + 8
    )
    sparse_raw = raw_w4 or (raw_w8 and call.quant_type_id == QUANT_TYPE_UINT8B128)
    direct = use_direct_route(
        tokens,
        experts,
        top_k,
        hidden,
        intermediate,
    ) and not (sparse_raw and sparse_bytes <= workspace_limit)
    # A one-token gate/up grid may not fill the PPU without split K.
    is_tiny_int8_matvec = (
        raw_w8
        and call.quant_type_id == QUANT_TYPE_UINT8B128
        and tokens == 1
        and hidden >= 1024
        and hidden % 1024 == 0
        and 2 * hidden < (1 << 17)
        and 2 * intermediate <= 1024
        and top_k * triton.cdiv(2 * intermediate, 128) < 32
    )
    direct = direct or is_tiny_int8_matvec
    if (
        packed_fp8
        and experts > 8
        and routes <= 160
        and max(hidden, 2 * intermediate) <= 4096
        and not raw_w8
    ):
        direct = True
    # Reuse routed weights once the grouped projection can fill the PPU.
    is_raw_fp8_sparse = (
        raw_w8
        and packed_fp8
        and routes <= min(32, experts // 2)
        and tokens * top_k * triton.cdiv(2 * intermediate, 128) >= 64
        and sparse_bytes <= workspace_limit
    )
    small_fp8_gate = wide_fp8_gate_shape and tokens in (1, 2, 4)
    decode_fp8_gate = (
        wide_fp8_gate_shape
        and 4 < tokens
        and 32 <= routes <= 256
        # Up to one route per expert on average favors direct split-K.
        and routes <= experts
    )
    direct = direct and (not is_raw_fp8_sparse or (small_fp8_gate and tokens == 4))
    direct = direct or decode_fp8_gate
    return direct, is_tiny_int8_matvec, small_fp8_gate, decode_fp8_gate


def _has_packed_mx_scales(scale: torch.Tensor) -> bool:
    return (
        scale.stride(2) == 1
        and scale.stride(0) % 4 == 0
        and scale.stride(1) % 4 == 0
        and scale.data_ptr() % 4 == 0
    )


def select_sparse_plan(call: MarlinCall, workspace_limit: int) -> SparsePlan:
    tokens, hidden, intermediate, experts, top_k = call.shape
    routes = tokens * top_k
    packed_fp8 = (
        call.quant_type_id == QUANT_TYPE_FP8_E4M3
        and call.hidden_states.dtype
        == call.w1_scale.dtype
        == call.w2_scale.dtype
        == torch.bfloat16
    )
    raw_mx_bk256 = (
        call.quant_type_id == QUANT_TYPE_FP4_E2M1
        and call.group_size == 32
        and call.compute_type == tl.bfloat16
        and hidden % 256 == 0
        and intermediate % 256 == 0
        and _has_packed_mx_scales(call.w1_scale)
        and _has_packed_mx_scales(call.w2_scale)
    )
    wide_gate_shape = hidden == 4096 and intermediate == 256 and 4 <= top_k <= 8
    wide_fp8_gate_shape = packed_fp8 and call.group_size == 128 and wide_gate_shape
    use_wide128_tile = (
        packed_fp8
        and call.group_size == 128
        and hidden % 128 == 0
        and intermediate % 128 == 0
        and intermediate >= 512
        and routes >= 64 * experts
    )
    # A 64-row tile reuses each decoded weight fragment across up to four MMAs;
    # a 128-row tile halves weight reads and FP8 decode ops for dense batches.
    use_wide_tile = (
        use_wide128_tile
        or (
            wide_gate_shape
            and call.hidden_states.dtype == torch.bfloat16
            and 1024 <= tokens < _PPU_DENSE_MIN_TOKENS
            and 32 * experts < routes <= 64 * experts
        )
        or (
            packed_fp8
            and call.group_size == 128
            and hidden % 128 == 0
            and intermediate % 128 == 0
            and routes >= 16 * experts
            and not (wide_gate_shape and routes <= 32 * experts)
        )
    )
    raw_w8, raw_w4 = raw_tile_modes(call, use_wide_tile or raw_mx_bk256)
    direct, is_tiny_int8_matvec, small_fp8_gate, decode_fp8_gate = direct_schedule(
        call, workspace_limit, packed_fp8, wide_fp8_gate_shape, raw_w8, raw_w4
    )
    is_joint_safety = (raw_w8 and packed_fp8 and not direct) or (
        raw_mx_bk256 and not direct
    )
    return SparsePlan(
        packed_fp8,
        wide_fp8_gate_shape,
        use_wide_tile,
        use_wide128_tile and raw_w8,
        raw_w8,
        raw_w4,
        raw_mx_bk256 and not direct,
        direct,
        is_tiny_int8_matvec,
        small_fp8_gate,
        decode_fp8_gate,
        is_joint_safety,
    )


def direct_split_count(call: MarlinCall, plan: SparsePlan) -> int:
    gemv_split_k = 1
    if (
        (plan.packed_fp8 or plan.is_tiny_int8_matvec)
        and call.group_size == 128
        and call.shape.hidden >= 1024
        and call.shape.hidden % 1024 == 0
        and 2 * call.shape.intermediate <= 1024
    ):
        routes = call.shape.tokens * call.shape.top_k
        # Fill the compute units for very sparse routes; the 33--64 route
        # band already has enough column tiles without another reduction.
        if plan.small_fp8_gate:
            # The wide gate tiles need more CTAs at low token counts.
            gemv_split_k = 16 // call.shape.tokens
        elif plan.decode_fp8_gate:
            gemv_split_k = 2 if routes <= 64 else 8
        else:
            gemv_split_k = (
                min(8, 64 // triton.next_power_of_2(routes)) if routes <= 64 else 4
            )
    return gemv_split_k


def invoke_marlin_moe_gemm_direct(
    activations: torch.Tensor,
    output_tile: torch.Tensor,
    stage: QuantizedStage,
    topk_weights: Optional[torch.Tensor],
    topk_ids: torch.Tensor,
    *,
    mul_routed_weight: bool,
    a_route_divisor: int,
    group_size: int,
    compute_type: tl.dtype,
    quant_type_id: int,
    use_matvec: bool = False,
    fuse_silu: bool = False,
    split_k: int = 1,
    pipeline_stages: Optional[int] = None,
    use_wide_gate: bool = False,
) -> None:
    B, B_scale = stage.weight, stage.scale
    stride_se, stride_sg, stride_sn = stage.layout.strides
    reduction_size = activations.size(1)
    num_columns = output_tile.size(-1) if fuse_silu else B.size(2)
    routes = topk_ids.numel()
    if fuse_silu:
        block_n = 32 if routes >= 12 else select_direct_block_n(num_columns)
        # Fill more of the 64 PPU compute units for sparse decode batches.
        if routes * triton.cdiv(num_columns, block_n) < 64:
            block_n = 32
    else:
        block_n = 64 if use_matvec else select_direct_block_n(num_columns)
        if (
            use_matvec
            and min(reduction_size, num_columns) <= 512
            and (
                quant_type_id == QUANT_TYPE_UINT8B128
                or (
                    quant_type_id == QUANT_TYPE_FP8_E4M3
                    and compute_type == tl.bfloat16
                    and B_scale.dtype == torch.bfloat16
                )
            )
        ):
            block_n = 32 if reduction_size > num_columns else 128
            four_token_gate = (
                activations.size(0) == 4
                and reduction_size == 4096
                and num_columns == 512
                and group_size == 128
                and 4 <= a_route_divisor <= 8
            )
            if (
                quant_type_id == QUANT_TYPE_FP8_E4M3
                and (routes <= 16 or four_token_gate or use_wide_gate)
                and reduction_size >= 1024
                and num_columns % 128 == 0
            ):
                # Use fewer CTAs for the long-K projection of very few routes.
                block_n = 128
    # Packed FP8 decode favors more long-K tiles and wider short-K tiles.
    # The PPU pipeline pass allocates num_stages - 1 loop buffers.  Three
    # scheduling stages therefore provide the two buffers required to overlap
    # the next AIU copy with the current tile's unpack/dequantize/dot work.
    pipeline_stages = pipeline_stages or (3 if reduction_size > 128 else 1)
    grid = (routes * triton.cdiv(num_columns, block_n),)

    kernel = (
        marlin_moe_gemm_silu_direct_kernel
        if fuse_silu
        else (
            marlin_moe_matvec_direct_kernel
            if use_matvec
            else marlin_moe_gemm_direct_kernel
        )
    )

    target = output_tile
    if split_k > 1:
        target = torch.empty(
            (split_k, routes, num_columns),
            device=output_tile.device,
            dtype=torch.float32,
        )
        grid = (*grid, split_k)
        pipeline_stages = min(
            pipeline_stages, triton.cdiv(triton.cdiv(reduction_size, 128), split_k)
        )
    extra = (
        dict(SPLIT_K=split_k, SPLIT_STRIDE=routes * num_columns) if use_matvec else {}
    )
    kernel[grid](
        activations,
        B,
        target,
        B_scale,
        topk_weights,
        topk_ids,
        num_columns,
        reduction_size,
        activations.stride(0),
        activations.stride(1),
        B.stride(0),
        B.stride(1),
        B.stride(2),
        target.stride(-2),
        target.stride(-1),
        stride_se,
        stride_sg,
        stride_sn,
        A_ROUTE_DIVISOR=a_route_divisor,
        GROUP_SIZE_K=group_size,
        MUL_ROUTED_WEIGHT=mul_routed_weight,
        PIPELINE_STAGES=pipeline_stages,
        compute_type=compute_type,
        BLOCK_SIZE_N=block_n,
        num_stages=pipeline_stages,
        QUANT_TYPE=quant_type_id,
        **extra,
    )

    if split_k > 1:
        reduce_split_silu_kernel[(routes, triton.cdiv(num_columns // 2, 128))](
            target,
            output_tile,
            topk_weights,
            num_columns // 2,
            routes,
            split_k,
            mul_routed_weight,
            128,
            num_warps=4,
        )


def invoke_marlin_moe_gemm_reduce_direct(
    activations: torch.Tensor,
    output_tile: torch.Tensor,
    stage: QuantizedStage,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    mul_routed_weight: bool,
    group_size: int,
    compute_type: tl.dtype,
    quant_type_id: int,
) -> None:
    B, B_scale = stage.weight, stage.scale
    stride_se, stride_sg, stride_sn = stage.layout.strides
    reduction_size = activations.size(1)
    num_columns = B.size(2)
    top_k = topk_ids.size(1)
    tokens = activations.size(0) // top_k
    block_n = (64 if num_columns >= 1024 else 128) if tokens == 1 else 32
    pipeline_stages = 3 if reduction_size > 128 else 1
    grid = (tokens * triton.cdiv(num_columns, block_n),)

    marlin_moe_gemm_reduce_direct_kernel[grid](
        activations,
        B,
        output_tile,
        B_scale,
        topk_weights,
        topk_ids,
        num_columns,
        reduction_size,
        activations.stride(0),
        activations.stride(1),
        B.stride(0),
        B.stride(1),
        B.stride(2),
        output_tile.stride(0),
        output_tile.stride(1),
        stride_se,
        stride_sg,
        stride_sn,
        TOP_K=top_k,
        GROUP_SIZE_K=group_size,
        MUL_ROUTED_WEIGHT=mul_routed_weight,
        PIPELINE_STAGES=pipeline_stages,
        compute_type=compute_type,
        BLOCK_SIZE_N=block_n,
        num_stages=pipeline_stages,
        QUANT_TYPE=quant_type_id,
    )


def stage_grouped_activations(
    activations: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    *,
    em: int,
    num_valid_tokens: int,
    top_k: int,
    block_m: int,
    deinterleave_k: bool = False,
    permute_k16: bool = False,
    permute_k32: bool = False,
    should_skip_inactive: bool = False,
    use_packed_gather: bool = False,
    permute_k16_7op: bool = False,
    permute_k32_mul: bool = False,
) -> torch.Tensor:
    routed_a = torch.empty(
        (em, activations.size(1)), dtype=activations.dtype, device=activations.device
    )
    if (
        use_packed_gather
        and (permute_k16 or permute_k32)
        and activations.dtype == torch.bfloat16
        and activations.size(1) >= 1024
        and activations.size(1) % (32 if permute_k32 else 16) == 0
        and activations.data_ptr() % 4 == 0
    ):
        k_pairs = activations.size(1) // 2
        stage_bf16_activation_pairs_kernel[
            (triton.cdiv(em, 16), triton.cdiv(k_pairs, 256))
        ](
            activations,
            routed_a,
            sorted_token_ids,
            num_tokens_post_padded,
            em,
            k_pairs,
            num_valid_tokens,
            activations.stride(0) // 2,
            top_k,
            16,
            256,
            SKIP_UNUSED_UPPER_ROWS=block_m == 16
            and (not permute_k32 or permute_k32_mul),
            PERMUTE_K32=permute_k32,
            PERMUTE_K16_7OP=permute_k16_7op,
            PERMUTE_K32_MUL=permute_k32_mul,
            num_warps=8,
            num_stages=1,
        )
        return routed_a
    stage_m = min(block_m, 64)
    grid = (triton.cdiv(em, stage_m), triton.cdiv(activations.size(1), 128))
    stage_routed_activations_kernel[grid](
        activations,
        routed_a,
        sorted_token_ids,
        num_tokens_post_padded,
        EM=em,
        reduction_size=activations.size(1),
        num_valid_tokens=num_valid_tokens,
        stride_am=activations.stride(0),
        stride_ak=activations.stride(1),
        top_k=top_k,
        BLOCK_SIZE_M=stage_m,
        BLOCK_SIZE_K=128,
        DEINTERLEAVE_K=deinterleave_k,
        PERMUTE_K16=permute_k16,
        PERMUTE_K32=permute_k32,
        SKIP_INACTIVE=should_skip_inactive,
        PERMUTE_K16_7OP=permute_k16_7op,
        PERMUTE_K32_MUL=permute_k32_mul,
        num_warps=4,
        num_stages=1,
    )
    return routed_a


def silu_and_stage_grouped(
    intermediate1: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    *,
    em: int,
    num_valid_tokens: int,
    block_m: int,
    deinterleave_k: bool = False,
    permute_k16: bool = False,
    permute_k32: bool = False,
    should_skip_inactive: bool = False,
    skip_unused_upper_rows: bool = False,
    paired_down: bool = False,
    permute_k16_7op: bool = False,
    permute_k32_mul: bool = False,
) -> torch.Tensor:
    n = intermediate1.size(1) // 2
    routed = torch.empty(
        (em, n), dtype=intermediate1.dtype, device=intermediate1.device
    )
    stage_rows = 8 if skip_unused_upper_rows else min(block_m, 64)
    grid = (triton.cdiv(em, stage_rows), triton.cdiv(n, 128))
    silu_and_stage_routed_kernel[grid](
        intermediate1,
        routed,
        sorted_token_ids,
        num_tokens_post_padded,
        EM=em,
        num_columns=n,
        num_valid_tokens=num_valid_tokens,
        BLOCK_SIZE_M=stage_rows,
        BLOCK_SIZE_N=128,
        DEINTERLEAVE_K=deinterleave_k,
        PERMUTE_K16=permute_k16,
        PERMUTE_K32=permute_k32,
        SKIP_INACTIVE=should_skip_inactive,
        SKIP_UNUSED_UPPER_ROWS=skip_unused_upper_rows,
        PAIRED_DOWN=paired_down,
        PERMUTE_K16_7OP=permute_k16_7op,
        PERMUTE_K32_MUL=permute_k32_mul,
        num_warps=4,
        num_stages=1,
    )
    return routed


def launch_raw_projection(
    routed_a: torch.Tensor,
    output_tile: torch.Tensor,
    stage: QuantizedStage,
    topk_weights: Optional[torch.Tensor],
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    *,
    mul_routed_weight: bool,
    block_m: int,
    quant_type_id: int,
    is_down_projection: bool = False,
    raw_w4: bool = False,
    raw_mx_bk256: bool = False,
    packed_width: bool = False,
    paired_down: bool = False,
) -> None:
    B, B_scale = stage.weight, stage.scale
    em = sorted_token_ids.size(0)
    num_valid_tokens = output_tile.numel() // output_tile.size(-1)
    n = B.size(2)
    stride_se, stride_sg, stride_sn = stage.layout.strides
    use32 = False
    if raw_w4 or quant_type_id == QUANT_TYPE_FP8_E4M3:
        largest_offset = max(
            routed_a.nbytes - 1,
            sum((length - 1) * stride for length, stride in zip(B.shape, B.stride())),
            stage.layout.max_offset,
            num_valid_tokens * output_tile.stride(-2) + n * output_tile.stride(-1),
        )
        use32 = largest_offset < (1 << 31)
    if raw_mx_bk256:
        reduction = routed_a.size(1)
        if is_down_projection and reduction == 256 and n % 512 == 0:
            ntiles = 8 if n % 1024 == 0 else 4
            raw_mxfp4_k256_ntile_kernel[
                (triton.cdiv(em, block_m) * (n // (128 * ntiles)),)
            ](
                routed_a,
                B,
                output_tile,
                B_scale,
                topk_weights,
                sorted_token_ids,
                expert_ids,
                num_tokens_post_padded,
                n,
                num_valid_tokens,
                B.stride(0),
                B.stride(2),
                stride_se,
                stride_sg,
                stride_sn,
                output_tile.stride(-2),
                output_tile.stride(-1),
                mul_routed_weight,
                stage.scale_safe,
                BM=block_m,
                NTILES=ntiles,
                USE32=use32,
                PACK_WIDTH=packed_width,
                num_warps=8,
                num_stages=1,
            )
        else:
            raw_mxfp4_bk256_kernel[(triton.cdiv(em, block_m) * (n // 128),)](
                routed_a,
                B,
                output_tile,
                B_scale,
                topk_weights,
                sorted_token_ids,
                expert_ids,
                num_tokens_post_padded,
                n,
                reduction,
                num_valid_tokens,
                B.stride(0),
                B.stride(2),
                stride_se,
                stride_sg,
                stride_sn,
                output_tile.stride(-2),
                output_tile.stride(-1),
                mul_routed_weight,
                stage.scale_safe,
                BM=block_m,
                USE32=use32,
                PACK_WIDTH=packed_width,
                num_warps=8,
                num_stages=1,
            )
        return
    packed_mx_scales = (
        raw_w4
        and quant_type_id == QUANT_TYPE_FP4_E2M1
        and stride_sg == 1
        and stride_se % 4 == 0
        and stride_sn % 4 == 0
        and B_scale.data_ptr() % 4 == 0
    )
    tile_args = (
        routed_a,
        B,
        output_tile,
        B_scale,
        topk_weights,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        n,
        routed_a.size(1),
        num_valid_tokens,
        B.stride(0),
        B.stride(2),
        stride_se,
        stride_sg,
        stride_sn,
        output_tile.stride(-2),
        output_tile.stride(-1),
        mul_routed_weight,
    )
    # Adjacent K groups share an aligned 32-bit scale load.
    scale_pair = (
        quant_type_id == QUANT_TYPE_FP8_E4M3
        and routed_a.size(1) % 256 == 0
        and B_scale.dtype == torch.bfloat16
        and stride_sg == 1
        and stride_se % 2 == 0
        and stride_sn % 2 == 0
        and B_scale.data_ptr() % 4 == 0
    )
    if block_m == 128:
        quantized_wide128_fp8_kernel[(triton.cdiv(em, 128) * triton.cdiv(n, 128),)](
            *tile_args,
            stage.scale_safe,
            use32,
            SCALE_PAIR=scale_pair,
            num_warps=8,
            num_stages=1,
        )
        return
    if block_m == 64:
        quantized_wide_grouped_kernel[(triton.cdiv(em, 64) * triton.cdiv(n, 128),)](
            *tile_args,
            stage.scale_safe,
            quant_type_id,
            packed_mx_scales,
            use32,
            SCALE_PAIR=scale_pair,
            num_warps=8,
            num_stages=1,
        )
        return
    if raw_w4:
        raw_w4_square_kernel[(triton.cdiv(em, block_m) * triton.cdiv(n, 64),)](
            *tile_args,
            quant_type_id == QUANT_TYPE_FP4_E2M1,
            packed_mx_scales,
            ROWS=block_m,
            USE32=use32,
            num_warps=4,
            num_stages=1,
        )
        return
    if block_m == 16:
        marlin_moe_gemm_grouped_square_kernel[
            (triton.cdiv(em, 16) * triton.cdiv(n, 128),)
        ](
            *tile_args,
            stage.scale_safe,
            quant_type_id == QUANT_TYPE_FP8_E4M3,
            PREFETCH_ROUTES=(
                is_down_projection
                and quant_type_id == QUANT_TYPE_FP8_E4M3
                and routed_a.size(1) == 256
                and num_valid_tokens >= (3 if paired_down else 9) * B.size(0)
            ),
            USE32=use32,
            PAIRED_DOWN=paired_down,
            PACK_WIDTH=packed_width,
            SCALE_PAIR=scale_pair,
            num_warps=8,
            num_stages=1,
        )
    else:
        marlin_moe_gemm_grouped_narrow_kernel[
            (triton.cdiv(em, 8) * triton.cdiv(n, 128),)
        ](
            *tile_args,
            stage.scale_safe,
            quant_type_id == QUANT_TYPE_FP8_E4M3,
            USE32=use32,
            PAIRED_DOWN=paired_down,
            SCALE_PAIR=scale_pair,
            num_warps=8,
            num_stages=1,
        )


def invoke_marlin_moe_gemm_grouped(
    routed_a: torch.Tensor,
    output_tile: torch.Tensor,
    stage: QuantizedStage,
    topk_weights: Optional[torch.Tensor],
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    *,
    mul_routed_weight: bool,
    top_k: int,
    block_m: int,
    group_size: int,
    compute_type: tl.dtype,
    quant_type_id: int,
    is_down_projection: bool = False,
    raw_w8: bool = False,
    raw_w4: bool = False,
    raw_mx_bk256: bool = False,
    packed_width: bool = False,
    paired_down: bool = False,
) -> None:
    B, B_scale = stage.weight, stage.scale
    stride_se, stride_sg, stride_sn = stage.layout.strides
    em = sorted_token_ids.size(0)
    num_valid_tokens = output_tile.numel() // output_tile.size(-1)
    n = B.size(2)
    if raw_w4 or raw_w8:
        launch_raw_projection(
            routed_a,
            output_tile,
            stage,
            topk_weights,
            sorted_token_ids,
            expert_ids,
            num_tokens_post_padded,
            mul_routed_weight=mul_routed_weight,
            block_m=block_m,
            quant_type_id=quant_type_id,
            is_down_projection=is_down_projection,
            raw_w4=raw_w4,
            raw_mx_bk256=raw_mx_bk256,
            packed_width=packed_width,
            paired_down=paired_down,
        )
        return
    batch_m = (
        output_tile.size(0) if is_down_projection else output_tile.size(0) // top_k
    )
    block_n, group_m, num_warps, pipeline_stages = select_grouped_config(
        batch_m, routed_a.size(1), n, block_m, quant_type_id
    )
    # A 64-K tile bounds decoded-weight state; FP8 can then use a wider down tile.
    if quant_type_id == QUANT_TYPE_FP8_E4M3 and group_size == 128 and block_m <= 32:
        block_n = 128
    if (
        quant_type_id == QUANT_TYPE_FP8_E4M3
        and compute_type == tl.bfloat16
        and 1024 <= batch_m < _PPU_DENSE_MIN_TOKENS
        and group_size == 128
        and block_m == 64
        and is_down_projection
    ):
        block_n, num_warps = 128, 4
    stride_cm, stride_cn = output_tile.stride(-2), output_tile.stride(-1)
    grid = (triton.cdiv(em, block_m) * triton.cdiv(n, block_n),)
    marlin_moe_gemm_grouped_kernel[grid](
        routed_a,
        B,
        output_tile,
        B_scale,
        topk_weights,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        num_columns=n,
        reduction_size=routed_a.size(1),
        EM=em,
        num_valid_tokens=num_valid_tokens,
        stride_be=B.stride(0),
        stride_bk=B.stride(1),
        stride_bn=B.stride(2),
        stride_cm=stride_cm,
        stride_cn=stride_cn,
        stride_bse=stride_se,
        stride_bsg=stride_sg,
        stride_bsn=stride_sn,
        BLOCK_SIZE_M=block_m,
        BLOCK_SIZE_N=block_n,
        BLOCK_SIZE_K=(
            64
            if (
                quant_type_id in (QUANT_TYPE_UINT8B128, QUANT_TYPE_FP8_E4M3)
                and group_size == 128
            )
            or (
                quant_type_id in (QUANT_TYPE_UINT4B8, QUANT_TYPE_FP4_E2M1)
                and block_m >= 64
                and batch_m >= 4096
            )
            else 128
        ),
        GROUP_SIZE_M=group_m,
        GROUP_SIZE_K=group_size,
        MUL_ROUTED_WEIGHT=mul_routed_weight,
        PIPELINE_STAGES=pipeline_stages,
        compute_type=compute_type,
        num_warps=num_warps,
        num_stages=pipeline_stages,
        QUANT_TYPE=quant_type_id,
    )


def project_direct_gate(
    call: MarlinCall,
    plan: SparsePlan,
    c1: Optional[torch.Tensor],
    c2: torch.Tensor,
    stage1: QuantizedStage,
    split_silu: bool,
    use_matvec: bool,
    gemv_split_k: int,
) -> None:
    stage1_topk_weights = (
        call.topk_weights if call.apply_router_weight_on_input else None
    )
    if split_silu:
        invoke_marlin_moe_gemm_direct(
            activations=call.hidden_states,
            output_tile=c1 if gemv_split_k == 1 else c2,
            stage=stage1,
            topk_weights=stage1_topk_weights,
            topk_ids=call.topk_ids,
            mul_routed_weight=call.apply_router_weight_on_input,
            a_route_divisor=call.shape.top_k,
            group_size=call.group_size,
            compute_type=call.compute_type,
            quant_type_id=call.quant_type_id,
            use_matvec=use_matvec,
            split_k=gemv_split_k,
            pipeline_stages=(
                2
                if plan.small_fp8_gate
                or (
                    plan.decode_fp8_gate
                    and (
                        gemv_split_k == 2 or call.shape.tokens * call.shape.top_k >= 128
                    )
                )
                else None
            ),
            use_wide_gate=plan.decode_fp8_gate,
        )
        if gemv_split_k == 1:
            silu_and_mul_out(
                c1[:, : call.shape.intermediate], c1[:, call.shape.intermediate :], c2
            )
    else:
        invoke_marlin_moe_gemm_direct(
            activations=call.hidden_states,
            output_tile=c2,
            stage=stage1,
            topk_weights=stage1_topk_weights,
            topk_ids=call.topk_ids,
            mul_routed_weight=call.apply_router_weight_on_input,
            a_route_divisor=call.shape.top_k,
            group_size=call.group_size,
            compute_type=call.compute_type,
            quant_type_id=call.quant_type_id,
            fuse_silu=True,
        )


def project_direct_down(
    call: MarlinCall,
    plan: SparsePlan,
    c2: torch.Tensor,
    c3: Optional[torch.Tensor],
    stage2: QuantizedStage,
    tiny_fp8_down: bool,
    reduced: bool,
    use_matvec: bool,
) -> None:
    stage2_topk_weights = (
        None if call.apply_router_weight_on_input else call.topk_weights
    )
    if tiny_fp8_down:
        block_n = 16
        tiny_fp8_down_reduce[(call.shape.tokens, call.shape.hidden // block_n)](
            c2,
            call.w2.view(torch.uint8),
            call.w2_scale,
            call.topk_ids,
            call.topk_weights,
            call.out,
            call.shape.hidden,
            call.shape.intermediate,
            call.shape.top_k,
            *call.w2_scale.stride(),
            block_n,
            not call.apply_router_weight_on_input,
            num_warps=4,
        )
    elif reduced:
        invoke_marlin_moe_gemm_reduce_direct(
            activations=c2,
            output_tile=call.out,
            stage=stage2,
            topk_weights=call.topk_weights,
            topk_ids=call.topk_ids,
            mul_routed_weight=not call.apply_router_weight_on_input,
            group_size=call.group_size,
            compute_type=call.compute_type,
            quant_type_id=call.quant_type_id,
        )
    else:
        invoke_marlin_moe_gemm_direct(
            activations=c2,
            output_tile=c3,
            stage=stage2,
            topk_weights=stage2_topk_weights,
            topk_ids=call.topk_ids,
            mul_routed_weight=not call.apply_router_weight_on_input,
            a_route_divisor=1,
            group_size=call.group_size,
            compute_type=call.compute_type,
            quant_type_id=call.quant_type_id,
            use_matvec=use_matvec,
            pipeline_stages=(
                2 if plan.small_fp8_gate or plan.decode_fp8_gate else None
            ),
        )


def run_direct(
    call: MarlinCall, plan: SparsePlan, stage1: QuantizedStage, stage2: QuantizedStage
) -> None:
    split_silu = call.shape.intermediate >= 1024 or call.quant_type_id in (
        QUANT_TYPE_UINT8B128,
        QUANT_TYPE_FP8_E4M3,
    )
    use_matvec = plan.packed_fp8 or (
        call.shape.tokens == 1
        and call.quant_type_id in (QUANT_TYPE_UINT8B128, QUANT_TYPE_FP8_E4M3)
    )
    gemv_split_k = direct_split_count(call, plan)
    tiny_fp8_down = (
        plan.small_fp8_gate
        and call.shape.tokens == 2
        and call.w2_scale.is_contiguous()
        and call.w2.numel() < (1 << 31)
    )
    reduced = tiny_fp8_down or (call.shape.tokens <= 2 and not split_silu)
    c2 = torch.empty(
        (call.shape.tokens * call.shape.top_k, call.shape.intermediate),
        device=call.out.device,
        dtype=call.out.dtype,
    )
    c1 = (
        torch.empty(
            (call.shape.tokens * call.shape.top_k, 2 * call.shape.intermediate),
            device=call.out.device,
            dtype=call.out.dtype,
        )
        if split_silu and gemv_split_k == 1
        else None
    )
    c3 = (
        None
        if reduced
        else torch.empty(
            (call.shape.tokens, call.shape.top_k, call.shape.hidden),
            device=call.out.device,
            dtype=call.out.dtype,
        )
    )
    project_direct_gate(
        call, plan, c1, c2, stage1, split_silu, use_matvec, gemv_split_k
    )
    project_direct_down(call, plan, c2, c3, stage2, tiny_fp8_down, reduced, use_matvec)
    if not reduced:
        moe_sum(c3, call.out)


def group_routes(
    call: MarlinCall, plan: SparsePlan, stage1: QuantizedStage, stage2: QuantizedStage
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, bool]:
    packed_width = False
    routes = call.shape.tokens * call.shape.top_k
    bm = select_grouped_block_m(call.shape.tokens, call.shape.experts, call.shape.top_k)
    if plan.raw_mx_bk256:
        if routes <= 4 * call.shape.experts:
            bm = 8
        elif routes <= 14 * call.shape.experts:
            bm = 16
        elif routes <= 32 * call.shape.experts:
            bm = 32
        else:
            bm = 64
    elif plan.raw_w8 and plan.use_wide128_tile:
        bm = 128
    elif (plan.raw_w8 or plan.raw_w4) and plan.use_wide_tile:
        bm = 64
    elif plan.raw_w8:
        narrow_density = 5 if call.quant_type_id == QUANT_TYPE_FP8_E4M3 else 6
        if plan.wide_fp8_gate_shape:
            narrow_density = 3
        elif call.quant_type_id == QUANT_TYPE_FP8_E4M3 and call.shape.experts <= 16:
            # Small-E batches can exceed 8 routes per expert under random routing;
            # BM=16 still short-circuits to 8 rows when an expert stays sparse.
            narrow_density = 2
        bm = 8 if routes <= narrow_density * call.shape.experts else 16
    elif plan.raw_w4:
        bm = 8 if routes <= 5 * call.shape.experts else 16
    if (
        (
            (plan.raw_w4 and not plan.raw_mx_bk256)
            or (plan.raw_w8 and call.quant_type_id == QUANT_TYPE_UINT8B128)
        )
        and call.shape.tokens <= 2
        and call.shape.top_k <= _PPU_SMALL_ALIGN_MAX_TOPK
        and routes <= call.shape.experts <= _PPU_SMALL_ALIGN_MAX_EXPERTS
    ):
        if call.shape.tokens == 1:
            # One token typically routes to distinct experts.
            sorted_ids, experts, padded = moe_align_block_size_singleton(
                call.topk_ids, bm
            )
        else:
            # Group routes so both tokens can share an expert tile.
            sorted_ids, experts, padded = moe_align_block_size_small_grouped(
                call.topk_ids, call.shape.experts, bm
            )
    elif (
        plan.raw_w8
        and call.quant_type_id == QUANT_TYPE_UINT8B128
        and routes <= _PPU_W8_PAIR_ALIGN_MAX_ROUTES
    ):
        max_padded_routes = min(routes * bm, routes + call.shape.experts * (bm - 1))
        sorted_ids = torch.empty(
            (max_padded_routes,), device=call.topk_ids.device, dtype=torch.int32
        )
        experts = torch.empty((routes,), device=call.topk_ids.device, dtype=torch.int32)
        padded = torch.empty((1,), device=call.topk_ids.device, dtype=torch.int32)
        w8_small_routes_kernel[(1,)](
            call.topk_ids,
            sorted_ids,
            experts,
            padded,
            routes,
            bm,
            triton.next_power_of_2(max(routes, bm)),
            num_warps=4,
        )
    else:
        is_one_cta = (
            (plan.raw_w8 or plan.raw_w4)
            and routes <= 4096
            and call.shape.experts <= 1024
        )
        if plan.is_joint_safety:
            packed_width = is_one_cta and bm == 16
            sorted_ids, experts, padded = align_grouped_tokens(
                call.topk_ids,
                bm,
                call.shape.experts,
                fp8_scales=(stage1.scale, stage2.scale),
                fp8_safety=(stage1.scale_safe, stage2.scale_safe),
                packed_width=packed_width,
                is_one_cta=is_one_cta,
                is_mxfp4=plan.raw_mx_bk256,
            )
        else:
            sorted_ids, experts, padded = align_grouped_tokens(
                call.topk_ids,
                bm,
                call.shape.experts,
                is_one_cta=is_one_cta,
            )
    return sorted_ids, experts, padded, bm, packed_width


def run_grouped(
    call: MarlinCall, plan: SparsePlan, stage1: QuantizedStage, stage2: QuantizedStage
) -> None:
    stage1_topk_weights = (
        call.topk_weights if call.apply_router_weight_on_input else None
    )
    stage2_topk_weights = (
        None if call.apply_router_weight_on_input else call.topk_weights
    )
    sorted_ids, experts, padded, bm, packed_width = group_routes(
        call, plan, stage1, stage2
    )
    c3 = torch.empty(
        (call.shape.tokens, call.shape.top_k, call.shape.hidden),
        device=call.out.device,
        dtype=call.out.dtype,
    )
    c1 = torch.empty(
        (call.shape.tokens * call.shape.top_k, 2 * call.shape.intermediate),
        device=call.out.device,
        dtype=call.out.dtype,
    )
    staging = dict(
        em=sorted_ids.numel(),
        num_valid_tokens=call.shape.tokens * call.shape.top_k,
        block_m=bm,
        deinterleave_k=call.quant_type_id in (QUANT_TYPE_UINT4B8, QUANT_TYPE_FP4_E2M1)
        and call.compute_type == tl.bfloat16
        and bm <= 32
        and not plan.raw_w4,
        permute_k16=plan.raw_w8,
        permute_k16_7op=plan.raw_w8 and call.quant_type_id == QUANT_TYPE_FP8_E4M3,
        permute_k32=plan.raw_w4,
        permute_k32_mul=plan.raw_mx_bk256,
        should_skip_inactive=plan.raw_w8
        or plan.raw_w4
        or call.quant_type_id == QUANT_TYPE_FP8_E4M3,
    )
    invoke_marlin_moe_gemm_grouped(
        routed_a=stage_grouped_activations(
            call.hidden_states,
            sorted_ids,
            padded,
            top_k=call.shape.top_k,
            use_packed_gather=plan.raw_w4 or plan.raw_w8,
            **staging,
        ),
        output_tile=c1,
        stage=stage1,
        topk_weights=stage1_topk_weights,
        sorted_token_ids=sorted_ids,
        expert_ids=experts,
        num_tokens_post_padded=padded,
        mul_routed_weight=call.apply_router_weight_on_input,
        top_k=call.shape.top_k,
        block_m=bm,
        group_size=call.group_size,
        compute_type=call.compute_type,
        quant_type_id=call.quant_type_id,
        raw_w8=plan.raw_w8,
        raw_w4=plan.raw_w4,
        raw_mx_bk256=plan.raw_mx_bk256,
        packed_width=packed_width,
    )
    paired_down = (
        plan.raw_w8
        and bm in (8, 16)
        and call.shape.intermediate == 256
        and call.shape.hidden == 4096
    )
    routed_c2 = silu_and_stage_grouped(
        c1,
        sorted_ids,
        padded,
        **staging,
        paired_down=paired_down,
        skip_unused_upper_rows=(
            (plan.raw_w8 and bm == 16 and (plan.packed_fp8 or paired_down))
            or (plan.raw_mx_bk256 and bm == 16)
        ),
    )
    del c1
    invoke_marlin_moe_gemm_grouped(
        routed_a=routed_c2,
        output_tile=c3,
        stage=stage2,
        topk_weights=stage2_topk_weights,
        sorted_token_ids=sorted_ids,
        expert_ids=experts,
        num_tokens_post_padded=padded,
        mul_routed_weight=not call.apply_router_weight_on_input,
        top_k=1,
        block_m=bm,
        group_size=call.group_size,
        compute_type=call.compute_type,
        quant_type_id=call.quant_type_id,
        is_down_projection=True,
        paired_down=paired_down,
        raw_w8=plan.raw_w8,
        raw_w4=plan.raw_w4,
        raw_mx_bk256=plan.raw_mx_bk256,
        packed_width=packed_width,
    )
    moe_sum(c3, call.out)


def can_use_fp8_reg_gemv(call: MarlinCall) -> bool:
    tokens, hidden, intermediate, experts, top_k = call.shape
    routes = tokens * top_k
    return (
        (tokens == 1 or routes * 2 <= experts)
        and call.quant_type_id == QUANT_TYPE_FP8_E4M3
        and call.group_size == 128
        and call.hidden_states.dtype == torch.bfloat16
        and call.w1_scale.dtype == call.w2_scale.dtype == torch.bfloat16
        and hidden % 256 == 0
        and intermediate >= 512
        and intermediate % 256 == 0
        and call.hidden_states.stride(1) == 1
        and call.hidden_states.stride(0) % 2 == 0
        and call.hidden_states.data_ptr() % 4 == 0
        and call.w1.stride(2) == 1
        and call.w1.stride(1) % 4 == 0
        and call.w1.stride(0) % 4 == 0
        and call.w1.data_ptr() % 4 == 0
        and call.w2.stride(2) == 1
        and call.w2.stride(1) % 4 == 0
        and call.w2.stride(0) % 4 == 0
        and call.w2.data_ptr() % 4 == 0
        and call.w1_scale.shape == (experts, 2 * intermediate, hidden // 128)
        and call.w2_scale.shape == (experts, hidden, intermediate // 128)
        and call.out.is_contiguous()
    )


def run_fp8_reg_gemv(call: MarlinCall) -> None:
    tokens, hidden, intermediate, _, top_k = call.shape
    routes = tokens * top_k
    device = call.out.device
    s1, s2 = call.w1_scale, call.w2_scale
    w1_u8 = call.w1.view(torch.uint8)
    w2_u8 = call.w2.view(torch.uint8)
    ids_flat = call.topk_ids.reshape(-1).contiguous()
    w_flat = call.topk_weights.reshape(-1).contiguous()
    c2 = torch.empty((routes, intermediate), device=device, dtype=call.out.dtype)
    # Small single-token shapes save launch and buffer traffic by fusing gate+up+SiLU.
    use_fused_s1 = tokens == 1 and routes * 3 * intermediate * hidden <= 200_000_000
    if use_fused_s1:
        r1, g1 = 2, 2
        fp8_gemv_gate_up_silu_kernel[(intermediate // r1, routes)](
            call.hidden_states,
            w1_u8,
            c2,
            s1,
            w_flat,
            ids_flat,
            intermediate,
            hidden,
            call.hidden_states.stride(0),
            w1_u8.stride(0),
            w1_u8.stride(1),
            s1.stride(0),
            s1.stride(2),
            s1.stride(1),
            top_k,
            call.apply_router_weight_on_input,
            r1,
            g1,
            num_warps=1,
            num_stages=1,
        )
        r2, g2 = 2, 2
    else:
        r1 = 4
        g1 = 4 if hidden % 512 == 0 else 2
        c1 = torch.empty(
            (routes, 2 * intermediate), device=device, dtype=call.out.dtype
        )
        fp8_gemv_reg_kernel[(2 * intermediate // r1, routes)](
            call.hidden_states,
            w1_u8,
            c1,
            s1,
            w_flat,
            ids_flat,
            hidden,
            call.hidden_states.stride(0),
            w1_u8.stride(0),
            w1_u8.stride(1),
            s1.stride(0),
            s1.stride(2),
            s1.stride(1),
            c1.stride(0),
            top_k,
            call.apply_router_weight_on_input,
            r1,
            g1,
            num_warps=1,
            num_stages=1,
        )
        silu_and_mul_out(c1[:, :intermediate], c1[:, intermediate:], c2)
        del c1
        r2 = 4
        g2 = 4 if intermediate % 512 == 0 else 2
    c3 = torch.empty((tokens, top_k, hidden), device=device, dtype=call.out.dtype)
    fp8_gemv_reg_kernel[(hidden // r2, routes)](
        c2,
        w2_u8,
        c3.view(routes, hidden),
        s2,
        w_flat,
        ids_flat,
        intermediate,
        c2.stride(0),
        w2_u8.stride(0),
        w2_u8.stride(1),
        s2.stride(0),
        s2.stride(2),
        s2.stride(1),
        hidden,
        1,
        not call.apply_router_weight_on_input,
        r2,
        g2,
        num_warps=1,
        num_stages=1,
    )
    if tokens == 1:
        reduce_m1_output_kernel[(triton.cdiv(hidden, 128),)](
            c3.view(top_k, hidden),
            call.out.view(hidden),
            hidden,
            top_k,
            128,
            num_warps=4,
        )
    else:
        moe_sum(c3, call.out)


def _is_aligned_mxfp4_simt(call: MarlinCall) -> bool:
    _, hidden, intermediate, experts, _ = call.shape
    return (
        call.quant_type_id == QUANT_TYPE_FP4_E2M1
        and call.group_size == 32
        and call.hidden_states.dtype == torch.bfloat16
        and hidden >= 256
        and hidden % 256 == 0
        and intermediate >= 256
        and intermediate % 256 == 0
        and call.hidden_states.stride(1) == 1
        and call.hidden_states.stride(0) % 2 == 0
        and call.hidden_states.data_ptr() % 4 == 0
        and call.w1.stride(2) == 1
        and call.w1.stride(1) % 4 == 0
        and call.w1.stride(0) % 4 == 0
        and call.w1.data_ptr() % 4 == 0
        and call.w2.stride(2) == 1
        and call.w2.stride(1) % 4 == 0
        and call.w2.stride(0) % 4 == 0
        and call.w2.data_ptr() % 4 == 0
        and call.w1_scale.shape == (experts, 2 * intermediate, hidden // 32)
        and call.w2_scale.shape == (experts, hidden, intermediate // 32)
        and call.out.is_contiguous()
    )


def can_use_mxfp4_reg_gemv(call: MarlinCall) -> bool:
    tokens, _, intermediate, experts, top_k = call.shape
    routes = tokens * top_k
    return _is_aligned_mxfp4_simt(call) and (
        tokens == 1 or (routes * 2 <= experts and intermediate <= 512)
    )


def can_use_mxfp4_simt_bm2(call: MarlinCall) -> bool:
    tokens, _, _, experts, top_k = call.shape
    routes = tokens * top_k
    return (
        _is_aligned_mxfp4_simt(call)
        and tokens > 1
        and routes < 2 * experts
        and routes <= 4096
        and experts <= 1024
    )


def run_mxfp4_reg_gemv(call: MarlinCall) -> None:
    tokens, hidden, intermediate, _, top_k = call.shape
    routes = tokens * top_k
    device = call.out.device
    s1 = call.w1_scale.view(torch.uint8)
    s2 = call.w2_scale.view(torch.uint8)
    w1_u8 = call.w1.view(torch.uint8)
    w2_u8 = call.w2.view(torch.uint8)
    ids_flat = call.topk_ids.reshape(-1).contiguous()
    w_flat = call.topk_weights.reshape(-1).contiguous()
    c2 = torch.empty((routes, intermediate), device=device, dtype=call.out.dtype)
    r1 = 2 if (tokens == 1 and intermediate <= 2048) else 4
    g1 = 16 if hidden % 512 == 0 else 8
    mxfp4_gemv_gate_up_silu_kernel[(intermediate // r1, routes)](
        call.hidden_states,
        w1_u8,
        c2,
        s1,
        w_flat,
        ids_flat,
        intermediate,
        hidden,
        call.hidden_states.stride(0),
        w1_u8.stride(0),
        w1_u8.stride(1),
        s1.stride(0),
        s1.stride(2),
        s1.stride(1),
        top_k,
        call.apply_router_weight_on_input,
        r1,
        g1,
        num_warps=1,
        num_stages=1,
    )
    c3 = torch.empty((tokens, top_k, hidden), device=device, dtype=call.out.dtype)
    r2 = 2 if (tokens == 1 and intermediate <= 2048) else 4
    g2 = 16 if (intermediate >= 512 and intermediate % 512 == 0) else 8
    mxfp4_gemv_reg_kernel[(hidden // r2, routes)](
        c2,
        w2_u8,
        c3.view(routes, hidden),
        s2,
        w_flat,
        ids_flat,
        intermediate,
        c2.stride(0),
        w2_u8.stride(0),
        w2_u8.stride(1),
        s2.stride(0),
        s2.stride(2),
        s2.stride(1),
        hidden,
        1,
        not call.apply_router_weight_on_input,
        r2,
        g2,
        num_warps=1,
        num_stages=1,
    )
    if tokens == 1:
        reduce_m1_output_kernel[(triton.cdiv(hidden, 128),)](
            c3.view(top_k, hidden),
            call.out.view(hidden),
            hidden,
            top_k,
            128,
            num_warps=4,
        )
    else:
        moe_sum(c3, call.out)


def run_mxfp4_simt_bm2(call: MarlinCall) -> None:
    tokens, hidden, intermediate, experts, top_k = call.shape
    routes = tokens * top_k
    device = call.out.device
    s1 = call.w1_scale.view(torch.uint8)
    s2 = call.w2_scale.view(torch.uint8)
    w1_u8 = call.w1.view(torch.uint8)
    w2_u8 = call.w2.view(torch.uint8)
    w_flat = call.topk_weights.reshape(-1).contiguous()
    sorted_ids, block_experts, padded = align_grouped_tokens(
        call.topk_ids, 2, experts, is_one_cta=True
    )
    em = sorted_ids.numel()
    rows = 4
    c1 = torch.empty((routes, 2 * intermediate), device=device, dtype=call.out.dtype)
    mxfp4_simt_bm2_kernel[(triton.cdiv(em, 2) * (2 * intermediate // rows),)](
        call.hidden_states,
        w1_u8,
        c1,
        s1,
        w_flat if call.apply_router_weight_on_input else None,
        sorted_ids,
        block_experts,
        padded,
        2 * intermediate,
        hidden,
        routes,
        call.hidden_states.stride(0),
        w1_u8.stride(0),
        w1_u8.stride(1),
        s1.stride(0),
        s1.stride(2),
        s1.stride(1),
        c1.stride(0),
        top_k,
        call.apply_router_weight_on_input,
        rows,
        num_warps=1,
        num_stages=1,
    )
    c2 = torch.empty((routes, intermediate), device=device, dtype=call.out.dtype)
    silu_and_mul_out(c1[:, :intermediate], c1[:, intermediate:], c2)
    del c1
    c3 = torch.empty((tokens, top_k, hidden), device=device, dtype=call.out.dtype)
    mxfp4_simt_bm2_kernel[(triton.cdiv(em, 2) * (hidden // rows),)](
        c2,
        w2_u8,
        c3.view(routes, hidden),
        s2,
        None if call.apply_router_weight_on_input else w_flat,
        sorted_ids,
        block_experts,
        padded,
        hidden,
        intermediate,
        routes,
        c2.stride(0),
        w2_u8.stride(0),
        w2_u8.stride(1),
        s2.stride(0),
        s2.stride(2),
        s2.stride(1),
        hidden,
        1,
        not call.apply_router_weight_on_input,
        rows,
        num_warps=1,
        num_stages=1,
    )
    moe_sum(c3, call.out)
