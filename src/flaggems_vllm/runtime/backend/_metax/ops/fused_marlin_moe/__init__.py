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

"""MetaX SwiGLU MoE with plain output-major INT4 or E4M3FN weights.

C550 has no fast FP8 or INT4 conversion, so weights are loaded as int32 words
and decoded with integer bit moves; each K tile lies in one scale group, so
the scale multiplies the partial product.
"""

import math
from enum import Enum
from typing import Callable, NamedTuple, Optional, Union

import torch
import triton
import triton.language as tl

from flaggems_vllm.ops.fused_marlin_moe import QUANT_TYPE_FP8_E4M3, QUANT_TYPE_UINT4B8
from flaggems_vllm.ops.moe_align_block_size import moe_align_block_size_small_grouped
from flaggems_vllm.ops.silu_and_mul import silu_and_mul_out
from flaggems_vllm.runtime import torch_device_fn
from flaggems_vllm.runtime.backend._metax.ops import fused_moe as metax_fused_moe
from flaggems_vllm.runtime.backend._metax.ops.fused_marlin_moe.kernels import (
    chunk_sum_kernel,
    combine_fp8_gemv_gate_up,
    dense_fp8_gate_up_chunk_kernel,
    fp8_nan_fixup_kernel,
    index_sorted_routes_kernel,
    moe_gemm_kernel,
    moe_gemv_kernel,
    pack_fp8_gate_up_kernel,
    packed_sorted_down_kernel,
    strided_sum_routes_kernel,
)
from flaggems_vllm.runtime.backend._metax.ops.fused_marlin_moe.quant import (
    dequantize_fp8,
    launch_fp8_gemv_down_par,
    launch_fp8_mreuse,
)
from flaggems_vllm.runtime.backend._metax.ops.moe_sum import _qwen_moe_sum_kernel
from flaggems_vllm.utils.marlin_moe_kernels import (
    atomic_align_kernel,
    zero_workspace_kernel,
)
from flaggems_vllm.utils.shape_utils import (
    align_marlin_routes_no_tle,
    plan_marlin_token_batch,
    tensors_overlap,
    validate_plain_marlin_moe_inputs,
    validate_plain_marlin_moe_options,
)

MIN_GROUP_SIZE = 128

LARGE_EXPERT_MIN_COUNT = 128

MAX_GROUPED_ALIGN_EXPERTS = 1024

# The grouped align unrolls every route for every expert; bound compile time.
LARGE_EXPERT_GROUPED_MAX_ROUTES = 64

SMALL_EXPERT_GROUPED_MAX_ROUTES = 128

FP8_ALIGN_MAX_ROUTES = 4096

# Sub-warp route gathers fail to lower on the C550 compiler.
FP8_ALIGN_MIN_TILE = 256

GEMV_MAX_ROUTES_PER_EXPERT = 0.5

GEMV_BLOCK_K = 128

GEMV_NARROW_MAX_OUTPUTS = 8192

# Dense FP8 batches tile w1/w2 dequantization to BF16/FP16 within a 1 GiB budget.
FP8_DENSE_MIN_ROUTES_PER_EXPERT = 127

FP8_DENSE_MAX_WORKSPACE_BYTES = 1 << 30

MAX_CHUNK_WORKSPACE_BYTES = 992 << 20

DOWN_ROUTE_MAX_BYTES = 256 << 20

FP8_NARROW_MAX_INTERMEDIATE = 512

N_TILES_MAX_K = 512


class MoeTile(NamedTuple):
    block_m: int
    block_n: int
    block_k: int
    num_warps: int
    num_stages: int
    pipeline: str
    scenario: str = ""
    # N tiles walked per program, so a short K still keeps loads in flight.
    n_tiles: int = 1
    group_m: int = 1


# (max routes per expert, gate/up tile, down tile), tuned on C550.
SPARSE_TIER = (
    20,
    MoeTile(16, 64, 128, 4, 2, "basic"),
    MoeTile(16, 64, 128, 4, 2, "basic", n_tiles=8),
)

FP8_NARROW_SPARSE_TIER = (
    20,
    MoeTile(16, 64, 128, 4, 2, "basic"),
    MoeTile(16, 64, 128, 4, 3, "cpasync", n_tiles=8),
)

FP8_DENSE_DOWN = MoeTile(128, 128, 64, 4, 4, "cpasync", "unroll")

FP8_NARROW_TIERS = (
    FP8_NARROW_SPARSE_TIER,
    (
        32,
        MoeTile(32, 64, 128, 4, 2, "cpasync", "unroll"),
        MoeTile(32, 128, 128, 2, 2, "cpasync", "unroll"),
    ),
    (
        64,
        MoeTile(64, 128, 128, 4, 4, "cpasync", "unroll"),
        MoeTile(64, 128, 64, 4, 4, "cpasync"),
    ),
    # Dense batches whose w1 copy would exceed FP8_DEQUANT_MAX_BYTES.
    (
        math.inf,
        MoeTile(64, 128, 128, 4, 4, "cpasync", "unroll"),
        FP8_DENSE_DOWN,
    ),
)

FP8_WIDE_TIERS = (
    SPARSE_TIER,
    (28,) + (MoeTile(32, 128, 128, 4, 4, "cpasync", "unroll"),) * 2,
    (128,) + (MoeTile(64, 128, 128, 4, 4, "cpasync", "unroll"),) * 2,
    (math.inf,) + (MoeTile(128, 128, 64, 4, 4, "cpasync", "unroll"),) * 2,
)

# INT4 uses 256-element K tiles (128B/row coalesced loads) with register split
# across two group-128 scales; launch_gemm falls back to K=128 if indivisible.
INT4_TIERS = (
    (
        12,
        MoeTile(16, 64, 256, 4, 2, "basic"),
        MoeTile(16, 64, 256, 4, 2, "basic", n_tiles=8),
    ),
    (36,) + (MoeTile(32, 128, 256, 4, 3, "cpasync"),) * 2,
    # INT4 keeps 64-row tiles for dense batches; 128-row tiles spill on C550.
    (math.inf,) + (MoeTile(64, 128, 256, 4, 3, "cpasync", group_m=4),) * 2,
)

FP8_DENSE_GATE_UP = {
    "BLOCK_SIZE_M": 128,
    "BLOCK_SIZE_N": 128,
    "BLOCK_SIZE_K": 128,
    "GROUP_SIZE_M": 1,
    "num_warps": 4,
    "num_stages": 4,
    "pipeline": "cpasync",
}


def sum_routes(routed, output):
    """Reduce contiguous [tokens, top_k, width] routes into [tokens, width] output.

    Contiguous outputs reuse MetaX's unrolled moe_sum kernel; column slices use
    a stride-aware kernel so large down projections can tile along hidden_size.
    """
    num_tokens, top_k, width = routed.shape
    if output.is_contiguous():
        _qwen_moe_sum_kernel[(num_tokens, triton.cdiv(width, 2048))](
            routed,
            output,
            routed,
            0,
            0,
            num_tokens,
            width,
            TOPK=top_k,
            APPLY_ROUTER_WEIGHT=False,
            BLOCK_SIZE=2048,
            num_warps=8,
        )
    else:
        block_size = 1024 if width <= 1024 else 2048
        strided_sum_routes_kernel[(num_tokens, triton.cdiv(width, block_size))](
            routed,
            output,
            width,
            output.stride(0),
            TOPK=top_k,
            BLOCK_SIZE=block_size,
            num_warps=8,
        )


def align_routes(
    topk_ids: torch.Tensor, block_m: int, num_experts: int, use_atomic: bool = False
):
    max_grouped_routes = (
        LARGE_EXPERT_GROUPED_MAX_ROUTES
        if num_experts >= LARGE_EXPERT_MIN_COUNT
        else SMALL_EXPERT_GROUPED_MAX_ROUTES
    )
    if (
        topk_ids.numel() <= max_grouped_routes
        and num_experts <= MAX_GROUPED_ALIGN_EXPERTS
    ):
        return moe_align_block_size_small_grouped(topk_ids, num_experts, block_m)
    if (
        use_atomic
        and topk_ids.numel() <= FP8_ALIGN_MAX_ROUTES
        and num_experts <= MAX_GROUPED_ALIGN_EXPERTS
    ):
        return atomic_align_routes(topk_ids, block_m, num_experts)
    alignment, _ = align_routes_with_offsets(topk_ids, block_m, num_experts)
    return alignment


def align_routes_with_offsets(topk_ids, block_m, num_experts):
    # Zero the aligner's cumsum and count buffers with Triton, not Torch.
    return align_marlin_routes_no_tle(
        topk_ids,
        block_m,
        num_experts,
        zero_fn=lambda ws: zero_workspace_kernel[(triton.cdiv(ws.numel(), 1024),)](
            ws, ws.numel(), BLOCK=1024
        ),
    )


def atomic_align_routes(topk_ids: torch.Tensor, block_m: int, num_experts: int):
    num_routes = topk_ids.numel()
    capacity = min(num_routes * block_m, num_routes + num_experts * (block_m - 1))
    sorted_ids = topk_ids.new_empty((capacity,), dtype=torch.int32)
    expert_ids = topk_ids.new_empty(
        (triton.cdiv(capacity, block_m),), dtype=torch.int32
    )
    num_tokens_post_pad = topk_ids.new_empty((2,), dtype=torch.int32)
    counters = topk_ids.new_empty((num_experts,), dtype=torch.int32)
    atomic_align_kernel[(1,)](
        topk_ids,
        sorted_ids,
        expert_ids,
        num_tokens_post_pad,
        counters,
        NUM_EXPERTS=num_experts,
        NUM_ROUTES=num_routes,
        BLOCK_SIZE_M=block_m,
        BLOCK_EXPERTS=triton.next_power_of_2(num_experts),
        BLOCK_ROUTES=triton.next_power_of_2(max(FP8_ALIGN_MIN_TILE, num_routes)),
        ZERO_EXTRA_FLAG=True,
        num_warps=4,
    )
    return sorted_ids, expert_ids, num_tokens_post_pad


def launch_gemm(
    activation,
    weight,
    scale,
    output,
    topk_weights,
    alignment,
    *,
    tile,
    align_block_m,
    mul_routed_weight,
    top_k,
    group_size,
    sorted_weights=None,
):
    out_features, reduction = weight.shape[1], activation.shape[1]
    num_routes = topk_weights.numel()
    problem_m = min(alignment[0].shape[0], num_routes * align_block_m)
    n_tiles = tile.n_tiles if reduction <= N_TILES_MAX_K else 1
    while out_features % (tile.block_n * n_tiles):
        n_tiles //= 2
    is_int4 = weight.dtype == torch.uint8
    block_k = tile.block_k
    num_stages = tile.num_stages
    if (
        is_int4
        and block_k == 256
        and (n_tiles > 1 or group_size != 128 or reduction % 256 != 0)
    ):
        block_k = 128
        if tile.pipeline == "cpasync" and num_stages == 3:
            num_stages = 4
    presum = is_int4
    activation_sums = activation
    if presum:
        rows = activation.shape[0]
        sum_chunk = 128 if (block_k == 256 and group_size == 128) else block_k
        chunks = reduction // sum_chunk
        activation_sums = activation.new_empty((rows, chunks), dtype=torch.float32)
        chunk_sum_kernel[(triton.cdiv(rows, 16), chunks)](
            activation, activation_sums, rows, reduction, CHUNK=sum_chunk
        )
    need_nan_fixup = (not is_int4) and n_tiles > 1
    if need_nan_fixup:
        if alignment[2].numel() >= 2:
            nan_flag = alignment[2][1:]
        else:
            nan_flag = activation.new_zeros((1,), dtype=torch.int32)
    else:
        nan_flag = alignment[2]
    row_tiles = triton.cdiv(problem_m, tile.block_m)
    sorted_row_group = 8 if sorted_weights is not None else 0
    group_m = 1 if sorted_row_group else tile.group_m
    if sorted_row_group:
        row_tiles = triton.cdiv(row_tiles, sorted_row_group) * sorted_row_group
    elif group_m > 1:
        row_tiles = triton.cdiv(row_tiles, group_m) * group_m
    num_programs = row_tiles * (out_features // (tile.block_n * n_tiles))
    weight_words = weight.view(torch.int32)
    moe_gemm_kernel[(num_programs,)](
        activation,
        weight_words,
        output,
        scale,
        activation_sums,
        topk_weights if sorted_weights is None else sorted_weights,
        *alignment,
        nan_flag,
        out_features,
        reduction,
        num_routes,
        activation.stride(0),
        weight.stride(0) // 4,
        weight.stride(1) // 4,
        output.stride(-2),
        scale.stride(0),
        scale.stride(1),
        BLOCK_SIZE_M=tile.block_m,
        BLOCK_SIZE_N=tile.block_n,
        BLOCK_SIZE_K=block_k,
        N_TILES=n_tiles,
        ALIGN_BLOCK_M=align_block_m,
        GROUP_SIZE=group_size,
        MUL_ROUTED_WEIGHT=mul_routed_weight,
        top_k=top_k,
        WEIGHT_BITS=4 if is_int4 else 8,
        PRESUM=presum,
        SORTED_ROW_GROUP=sorted_row_group,
        GROUP_M=group_m,
        num_warps=tile.num_warps,
        num_stages=num_stages,
        pipeline=tile.pipeline,
        scenario=tile.scenario,
    )
    if need_nan_fixup:
        fp8_nan_fixup_kernel[(1,)](
            weight_words,
            output,
            *alignment,
            nan_flag,
            out_features,
            reduction,
            num_routes,
            num_programs,
            weight.stride(0) // 4,
            weight.stride(1) // 4,
            output.stride(-2),
            BLOCK_SIZE_M=tile.block_m,
            BLOCK_SIZE_N=tile.block_n,
            BLOCK_SIZE_K=tile.block_k,
            N_TILES=n_tiles,
            ALIGN_BLOCK_M=align_block_m,
            num_warps=4,
        )


def launch_gemv(activation, weight, scale, topk_ids, topk_weights, output, **kw):
    num_rows, width = output.shape
    is_int4 = weight.dtype == torch.uint8
    if is_int4:
        # Narrower tiles keep the device busy when there are few outputs, while
        # M=1 wide projections benefit from 32-column tiles.
        if (
            (width >= 1024 or num_rows * width >= GEMV_NARROW_MAX_OUTPUTS)
            and width % 32 == 0
        ) or (activation.shape[0] == 1 and width % 32 == 0):
            block_n = 32
        else:
            block_n = 16
    else:
        # Narrower N tiles improve wave balance across C550's 104 CUs for few routes.
        prefer_narrow_16 = (
            not kw["FIRST"]
            and num_rows == 2
            and width >= 4096
            and activation.shape[1] <= 512
            and width % 16 == 0
        )
        prefer_narrow_32 = (
            (num_rows == 1 and width >= 4096)
            or (
                kw["FIRST"]
                and width >= 1024
                and (activation.shape[0] == 1 or activation.shape[1] >= 7168)
            )
            or (kw["FIRST"] and activation.shape[0] == 4 and width == 256)
        )
        if prefer_narrow_16:
            block_n = 16
        elif num_rows * width >= 6144 and width % 64 == 0 and not prefer_narrow_32:
            block_n = 64
        elif width % 32 == 0:
            block_n = 32
        else:
            block_n = 16
    # A handful of routes leaves the long gate/up reduction underoccupied.
    split_k = 1
    if (
        kw["FIRST"]
        and activation.dtype == torch.bfloat16
        and kw["GROUP_SIZE"] == 128
        and (activation.shape[1] // 128) % 4 == 0
        and (
            (
                not is_int4
                and activation.shape[0] <= 4
                and activation.shape[1] == 4096
                and width == 256
                and kw["top_k"] == 6
            )
            or (activation.shape[0] == 1 and num_rows * (width // block_n) <= 320)
        )
    ):
        split_k = 4
    partial = (
        output.new_empty((num_rows, split_k, 2, width), dtype=torch.float32)
        if split_k > 1
        else output
    )
    weight = weight.view(torch.int32)
    moe_gemv_kernel[(num_rows, width // block_n, split_k)](
        activation,
        weight,
        scale,
        topk_ids,
        topk_weights,
        partial,
        width,
        activation.shape[1],
        weight.stride(0),
        weight.stride(1),
        scale.stride(0),
        scale.stride(1),
        BLOCK_SIZE_N=block_n,
        BLOCK_SIZE_K=GEMV_BLOCK_K,
        WEIGHT_BITS=4 if is_int4 else 8,
        num_warps=4,
        SPLIT_K=split_k,
        **kw,
    )
    if split_k > 1:
        combine_fp8_gemv_gate_up[(num_rows, width // block_n)](
            partial,
            topk_weights,
            output,
            width,
            split_k,
            block_n,
            kw["MUL_ROUTED_WEIGHT"],
        )


def choose_balanced_tile(total_cols, max_cols, align):
    if max_cols < align:
        return 0
    capped = min(total_cols, (max_cols // align) * align)
    chunks = triton.cdiv(total_cols, capped)
    return min(total_cols, triton.cdiv(triton.cdiv(total_cols, chunks), align) * align)


def run_dense_fp8_gate_up(
    hs,
    w1,
    s1,
    gate_up,
    topk_weights,
    alignment,
    *,
    expert_offsets,
    w1_experts,
    group_size,
    top_k,
    router_on_input,
    fuse_sorted=False,
):
    num_tokens, hidden_size = hs.shape
    num_experts, fused_intermediate, _ = w1.shape
    num_routes = topk_weights.numel()
    compute_type = tl.float16 if hs.dtype == torch.float16 else tl.bfloat16
    w1_scratch = hs.new_empty((w1_experts * fused_intermediate * hidden_size,))
    if w1_experts == num_experts and not fuse_sorted:
        w1_buf = w1_scratch.view(num_experts, fused_intermediate, hidden_size)
        dequantize_fp8(w1, s1, group_size, w1_buf)
        metax_fused_moe.invoke_fused_moe_triton_kernel(
            hs,
            w1_buf,
            gate_up.view(num_tokens, top_k, fused_intermediate),
            None,
            None,
            topk_weights,
            *alignment,
            router_on_input,
            top_k,
            FP8_DENSE_GATE_UP,
            compute_type,
        )
        return
    block_m = FP8_DENSE_GATE_UP["BLOCK_SIZE_M"]
    block_n = FP8_DENSE_GATE_UP["BLOCK_SIZE_N"]
    block_k = FP8_DENSE_GATE_UP["BLOCK_SIZE_K"]
    column_tiles = fused_intermediate // block_n
    if fuse_sorted:
        row_group = 4 if num_experts <= 32 else 1
        row_tiles = triton.cdiv(alignment[1].numel(), row_group) * row_group
        launches = ((0, row_tiles * column_tiles),)
    else:
        row_group = 1
        main_tiles = (
            triton.cdiv(alignment[1].numel(), triton.cdiv(num_experts, w1_experts))
            * column_tiles
        )
        launches = ((0, main_tiles), (main_tiles, min(main_tiles, 256)))
    # Load a full quantization segment per row for the common group-128 path.
    pack_rows, pack_cols = 64, 128
    for e_start in range(0, num_experts, w1_experts):
        e_end = min(e_start + w1_experts, num_experts)
        chunk_e = e_end - e_start
        w1_buf = w1_scratch[: chunk_e * fused_intermediate * hidden_size].view(
            chunk_e, fused_intermediate, hidden_size
        )
        pack_fp8_gate_up_kernel[
            ((fused_intermediate // pack_rows) * (hidden_size // pack_cols), chunk_e)
        ](
            w1[e_start:e_end].view(torch.uint8),
            s1[e_start:e_end],
            w1_buf,
            fused_intermediate,
            hidden_size,
            group_size,
            block_n,
            block_k,
            FUSE_SORTED=fuse_sorted,
            ROWS=pack_rows,
            COLS=pack_cols,
            PACK_WORDS=fuse_sorted,
            num_warps=4,
        )
        for start_tile, workers in launches:
            dense_fp8_gate_up_chunk_kernel[(workers,)](
                hs,
                w1_buf,
                gate_up,
                topk_weights,
                alignment[0],
                alignment[1],
                expert_offsets,
                fused_intermediate,
                hidden_size,
                num_routes,
                hs.stride(0),
                w1_buf.stride(0),
                gate_up.stride(0),
                e_start,
                e_end,
                FUSE_SORTED=fuse_sorted,
                START_TILE=start_tile,
                ROW_GROUP=row_group,
                BLOCK_SIZE_M=block_m,
                BLOCK_SIZE_N=block_n,
                BLOCK_SIZE_K=block_k,
                top_k=top_k,
                MUL_ROUTED_WEIGHT=router_on_input,
                num_warps=FP8_DENSE_GATE_UP["num_warps"],
                num_stages=FP8_DENSE_GATE_UP["num_stages"],
                pipeline=FP8_DENSE_GATE_UP["pipeline"],
            )


def run_quant_moe(hs, w1, w2, s1, s2, topk_weights, topk_ids, output, **options):
    num_tokens, hidden_size = hs.shape
    num_experts, fused_intermediate, _ = w1.shape
    intermediate_size = fused_intermediate // 2
    top_k = topk_ids.shape[1]
    num_routes = topk_ids.numel()
    routes_per_expert = num_routes / num_experts
    group_size = options["group_size"]
    router_on_input = options["apply_router_weight_on_input"]
    is_int4 = w1.dtype == torch.uint8
    if is_int4:
        # Wide-intermediate models share experts faster via Tensor Core GEMM once
        # M > 1, whereas narrow intermediates (N <= 512) favor GEMV up to 0.5 rpe.
        use_gemv = (
            routes_per_expert <= GEMV_MAX_ROUTES_PER_EXPERT
            if intermediate_size <= FP8_NARROW_MAX_INTERMEDIATE
            else num_tokens == 1
        )
    else:
        use_gemv = routes_per_expert <= GEMV_MAX_ROUTES_PER_EXPERT
    if use_gemv:
        activated = hs.new_empty((num_routes, intermediate_size))
        common = dict(GROUP_SIZE=group_size, top_k=top_k)
        launch_gemv(
            hs,
            w1,
            s1,
            topk_ids,
            topk_weights,
            activated,
            FIRST=True,
            MUL_ROUTED_WEIGHT=router_on_input,
            num_stages=2,
            pipeline="basic",
            **common,
        )
        use_par_down = (
            group_size == 128
            and hidden_size % 32 == 0
            and intermediate_size % 128 == 0
            and top_k <= 32
            and (num_tokens == 1 or (not is_int4 and hidden_size >= 7168))
        )
        if use_par_down:
            launch_fp8_gemv_down_par(
                activated,
                w2,
                s2,
                topk_ids,
                topk_weights,
                output,
                num_tokens=num_tokens,
                hidden_size=hidden_size,
                intermediate_size=intermediate_size,
                top_k=top_k,
                group_size=group_size,
                mul_routed_weight=not router_on_input,
                block_k=GEMV_BLOCK_K,
                weight_bits=4 if is_int4 else 8,
            )
        else:
            launch_gemv(
                activated,
                w2,
                s2,
                topk_ids,
                topk_weights,
                output,
                FIRST=False,
                MUL_ROUTED_WEIGHT=not router_on_input,
                **common,
            )
        return output
    elem_size = hs.element_size()
    output_bytes = num_tokens * hidden_size * elem_size
    gate_up_bytes = num_routes * fused_intermediate * elem_size
    dense_block_m = FP8_DENSE_GATE_UP["BLOCK_SIZE_M"]
    align_capacity = min(
        num_routes * dense_block_m, num_routes + num_experts * (dense_block_m - 1)
    )
    align_bytes = 4 * (
        align_capacity
        + triton.cdiv(align_capacity, dense_block_m)
        + (num_experts + 1) ** 2
        + 1
    )
    can_fuse_sorted = (
        not is_int4
        and hs.dtype == torch.bfloat16
        and routes_per_expert > FP8_DENSE_MIN_ROUTES_PER_EXPERT
        and group_size == 128
        and fused_intermediate % FP8_DENSE_GATE_UP["BLOCK_SIZE_N"] == 0
        and hidden_size % 128 == 0
        and intermediate_size % 128 == 0
        and FP8_DENSE_GATE_UP["BLOCK_SIZE_N"] // 2 == FP8_DENSE_DOWN.block_k == 64
        and FP8_DENSE_DOWN.n_tiles == 1
    )
    w1_experts = 0
    if (
        not is_int4
        and routes_per_expert > FP8_DENSE_MIN_ROUTES_PER_EXPERT
        and fused_intermediate % FP8_DENSE_GATE_UP["BLOCK_SIZE_N"] == 0
    ):
        stage1_out_bytes = (
            triton.cdiv(align_capacity, dense_block_m)
            * dense_block_m
            * intermediate_size
            * elem_size
            if can_fuse_sorted
            else gate_up_bytes
        )
        w1_budget = (
            FP8_DENSE_MAX_WORKSPACE_BYTES
            - output_bytes
            - stage1_out_bytes
            - align_bytes
        )
        w1_expert_bytes = fused_intermediate * hidden_size * elem_size
        w1_experts = choose_balanced_tile(num_experts, w1_budget // w1_expert_bytes, 1)
    mreuse_cfg = None
    if w1_experts > 0:
        align_block_m = dense_block_m
        down_tile_cfg = FP8_DENSE_DOWN
    elif (
        not is_int4
        and hs.dtype == torch.bfloat16
        and group_size == 128
        and intermediate_size > FP8_NARROW_MAX_INTERMEDIATE
        and 12 < routes_per_expert <= 64
        and fused_intermediate % 64 == 0
        and hidden_size % 128 == 0
        and intermediate_size % 128 == 0
    ):
        mreuse_cfg = (2, 3, "allowFlush") if routes_per_expert <= 28 else (4, 3, "")
        align_block_m = 16 * mreuse_cfg[0]
        down_tile_cfg = MoeTile(align_block_m, 64, 128, 4, mreuse_cfg[1], "cpasync")
    else:
        if is_int4:
            tiers = INT4_TIERS
        elif intermediate_size <= FP8_NARROW_MAX_INTERMEDIATE:
            tiers = FP8_NARROW_TIERS
        else:
            tiers = FP8_WIDE_TIERS
        _, gate_up_tile, down_tile_cfg = next(
            tier for tier in tiers if routes_per_expert <= tier[0]
        )
        align_block_m = max(gate_up_tile.block_m, down_tile_cfg.block_m)
    fuse_sorted = can_fuse_sorted and w1_experts > 0
    expert_offsets = None
    if fuse_sorted or 0 < w1_experts < num_experts:
        alignment, expert_offsets = align_routes_with_offsets(
            topk_ids, align_block_m, num_experts
        )
    else:
        alignment = align_routes(topk_ids, align_block_m, num_experts, use_atomic=True)
    if fuse_sorted:
        route_rows = alignment[1].numel() * align_block_m
        gate_up = hs.new_empty((route_rows, intermediate_size))
    else:
        route_rows = num_routes
        gate_up = hs.new_empty((route_rows, fused_intermediate))
    common = dict(top_k=top_k, align_block_m=align_block_m, group_size=group_size)
    if w1_experts > 0:
        run_dense_fp8_gate_up(
            hs,
            w1,
            s1,
            gate_up,
            topk_weights,
            alignment,
            expert_offsets=expert_offsets,
            w1_experts=w1_experts,
            fuse_sorted=fuse_sorted,
            group_size=group_size,
            top_k=top_k,
            router_on_input=router_on_input,
        )
    elif mreuse_cfg is not None:
        launch_fp8_mreuse(
            hs,
            w1,
            s1,
            gate_up,
            topk_weights,
            alignment,
            width=fused_intermediate,
            reduction=hidden_size,
            num_routes=num_routes,
            top_k=top_k,
            mul_routed_weight=router_on_input,
            mreuse_cfg=mreuse_cfg,
        )
    else:
        launch_gemm(
            hs,
            w1,
            s1,
            gate_up,
            topk_weights,
            alignment,
            tile=gate_up_tile,
            mul_routed_weight=router_on_input,
            **common,
        )
    # Allocate activated after stage 1 frees any w1 scratch, then free gate_up
    # before allocating the down-projection routing buffer.
    inverse = None
    sorted_weights = None
    if fuse_sorted:
        activated = gate_up
        inverse = topk_ids.new_empty((num_routes,), dtype=torch.int32)
        sorted_weights = topk_weights.new_empty((route_rows,))
        index_sorted_routes_kernel[(triton.cdiv(route_rows, 256),)](
            alignment[0],
            alignment[2],
            inverse,
            topk_weights,
            sorted_weights,
            num_routes,
            BLOCK_SIZE=256,
        )
    else:
        activated = hs.new_empty((num_routes, intermediate_size))
        silu_and_mul_out(*gate_up.chunk(2, dim=-1), activated)
    del gate_up
    activated_bytes = route_rows * intermediate_size * elem_size
    if inverse is not None:
        activated_bytes += num_routes * 4 + route_rows * sorted_weights.element_size()
    down_budget = DOWN_ROUTE_MAX_BYTES
    dense_down_budget = 0
    if w1_experts > 0:
        dense_down_budget = max(
            0,
            FP8_DENSE_MAX_WORKSPACE_BYTES
            - output_bytes
            - activated_bytes
            - align_bytes,
        )
        down_budget = min(down_budget, dense_down_budget)
    route_col_bytes = route_rows * elem_size
    down_cols = choose_balanced_tile(
        hidden_size, down_budget // route_col_bytes, down_tile_cfg.block_n
    )
    if down_cols == 0:
        down_cols = down_tile_cfg.block_n
    packed_w2 = None
    w2_experts = 0
    packed_bytes = w2.numel() * elem_size
    if (
        fuse_sorted
        and route_col_bytes * hidden_size + packed_bytes <= dense_down_budget
    ):
        down_cols = hidden_size
        w2_experts = num_experts
        packed_w2 = hs.new_empty((w2.numel(),))
        pack_fp8_gate_up_kernel[
            ((hidden_size // 64) * (intermediate_size // 128), num_experts)
        ](
            w2.view(torch.uint8),
            s2,
            packed_w2,
            hidden_size,
            intermediate_size,
            group_size,
            128,
            64,
            ROWS=64,
            COLS=128,
            PACK_WORDS=True,
            num_warps=4,
        )
    elif fuse_sorted:
        w2_budget = max(0, dense_down_budget - route_col_bytes * down_cols)
        w2_expert_bytes = down_cols * intermediate_size * elem_size
        w2_experts = choose_balanced_tile(num_experts, w2_budget // w2_expert_bytes, 1)
    w2_scratch = (
        hs.new_empty((w2_experts * down_cols * intermediate_size,))
        if fuse_sorted and packed_w2 is None and w2_experts > 0
        else None
    )
    routed_scratch = hs.new_empty((route_rows * down_cols,))
    common["top_k"] = 1
    for col in range(0, hidden_size, down_cols):
        stop = min(col + down_cols, hidden_size)
        width = stop - col
        # launch_gemm obtains the route stride from the penultimate dimension.
        routed = routed_scratch[: route_rows * width].view(route_rows, 1, width)
        if packed_w2 is not None:
            packed_sorted_down_kernel[(alignment[1].numel() * (width // 128),)](
                activated,
                packed_w2[col * intermediate_size :],
                routed,
                sorted_weights,
                alignment[1],
                alignment[2],
                width,
                hidden_size,
                intermediate_size,
                128,
                128,
                64,
                not router_on_input,
                num_warps=4,
                num_stages=4,
                pipeline="cpasync",
                scenario="outerStage2;unroll",
            )
        elif w2_scratch is not None:
            w2_slice = w2[:, col:stop]
            s2_slice = s2[:, col:stop]
            w2_workers = min(
                alignment[1].numel() * (width // 128),
                max(
                    416,
                    triton.cdiv(
                        alignment[1].numel(),
                        max(1, triton.cdiv(num_experts, w2_experts)),
                    )
                    * (width // 128),
                ),
            )
            for e_start in range(0, num_experts, w2_experts):
                e_end = min(e_start + w2_experts, num_experts)
                chunk_e = e_end - e_start
                w2_buf = w2_scratch[: chunk_e * width * intermediate_size]
                pack_fp8_gate_up_kernel[
                    ((width // 64) * (intermediate_size // 128), chunk_e)
                ](
                    w2_slice[e_start:e_end].view(torch.uint8),
                    s2_slice[e_start:e_end],
                    w2_buf,
                    width,
                    intermediate_size,
                    group_size,
                    128,
                    64,
                    ROWS=64,
                    COLS=128,
                    PACK_WORDS=True,
                    SRC_N=hidden_size,
                    num_warps=4,
                )
                packed_sorted_down_kernel[(w2_workers,)](
                    activated,
                    w2_buf,
                    routed,
                    sorted_weights,
                    alignment[1],
                    expert_offsets,
                    width,
                    width,
                    intermediate_size,
                    128,
                    128,
                    64,
                    not router_on_input,
                    CHUNKED=True,
                    e_start=e_start,
                    e_end=e_end,
                    num_warps=4,
                    num_stages=4,
                    pipeline="cpasync",
                    scenario="outerStage2;unroll",
                )
        elif mreuse_cfg is not None:
            launch_fp8_mreuse(
                activated,
                w2[:, col:stop],
                s2[:, col:stop],
                routed,
                topk_weights,
                alignment,
                width=width,
                reduction=intermediate_size,
                num_routes=num_routes,
                top_k=1,
                mul_routed_weight=not router_on_input,
                mreuse_cfg=mreuse_cfg,
            )
        else:
            launch_gemm(
                activated,
                w2[:, col:stop],
                s2[:, col:stop],
                routed,
                topk_weights,
                alignment,
                tile=down_tile_cfg,
                sorted_weights=sorted_weights,
                mul_routed_weight=not router_on_input,
                **common,
            )
        output_slice = output if width == hidden_size else output[:, col:stop]
        if fuse_sorted:
            strided_sum_routes_kernel[(num_tokens, triton.cdiv(width, 1024))](
                routed,
                output_slice,
                width,
                output.stride(0),
                top_k,
                1024,
                inverse,
                num_warps=4,
            )
        else:
            sum_routes(routed.view(num_tokens, top_k, width), output_slice)
    return output


def check_inputs(
    hs, w1, w2, s1, s2, topk_weights, topk_ids, output, inplace, group_size, quant
):
    pack = 2 if quant == QUANT_TYPE_UINT4B8 else 1
    weight_dtypes = (torch.uint8,) if pack == 2 else (torch.float8_e4m3fn,)
    scale_dtypes = (hs.dtype,) if pack == 2 else (hs.dtype, torch.float32)
    validate_plain_marlin_moe_inputs(
        hs,
        w1,
        w2,
        s1,
        s2,
        topk_weights,
        topk_ids,
        output,
        inplace=inplace,
        group_size=group_size,
        packing=pack,
        alignment=group_size,
        weight_dtypes=weight_dtypes,
        scale_dtypes=scale_dtypes,
        backend_name="MetaX",
        min_group_size=MIN_GROUP_SIZE,
        require_matching_scale_dtypes=True,
        require_4byte_weight_align=True,
    )


def fused_marlin_moe(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    bias1: Optional[torch.Tensor],
    bias2: Optional[torch.Tensor],
    w1_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    quant_type_id: int,
    apply_router_weight_on_input: bool = False,
    global_num_experts: int = -1,
    activation: Optional[Union[str, Enum]] = None,
    activation_func: Optional[Callable] = None,
    moe_sum: Optional[Callable] = None,
    expert_map: Optional[torch.Tensor] = None,
    input_global_scale1: Optional[torch.Tensor] = None,
    input_global_scale2: Optional[torch.Tensor] = None,
    global_scale1: Optional[torch.Tensor] = None,
    global_scale2: Optional[torch.Tensor] = None,
    g_idx1: Optional[torch.Tensor] = None,
    g_idx2: Optional[torch.Tensor] = None,
    sort_indices1: Optional[torch.Tensor] = None,
    sort_indices2: Optional[torch.Tensor] = None,
    w1_zeros: Optional[torch.Tensor] = None,
    w2_zeros: Optional[torch.Tensor] = None,
    workspace: Optional[torch.Tensor] = None,
    intermediate_cache13: Optional[torch.Tensor] = None,
    intermediate_cache2: Optional[torch.Tensor] = None,
    is_k_full: bool = True,
    output: Optional[torch.Tensor] = None,
    input_dtype: Optional[torch.dtype] = None,
    inplace: bool = False,
    clamp_limit: Optional[float] = None,
    group_size: int = 128,
) -> torch.Tensor:
    """UINT4B8 or FP8 E4M3 SwiGLU MoE with A16 activations.

    Weights use [E, N, K / pack] and scales use [E, N, K / group_size].
    group_size is a positive multiple of 128 dividing both projection K sizes.
    workspace, intermediate_cache13 and intermediate_cache2 are compatibility
    arguments. This backend allocates its own temporary buffers.
    """
    if quant_type_id not in (QUANT_TYPE_UINT4B8, QUANT_TYPE_FP8_E4M3):
        raise NotImplementedError(
            f"MetaX does not support quant_type_id {quant_type_id}"
        )
    validate_plain_marlin_moe_options(
        "MetaX",
        w1,
        global_num_experts=global_num_experts,
        activation=activation,
        input_dtype=input_dtype,
        is_k_full=is_k_full,
        inplace=inplace,
        output=output,
        act_order_tensors=(g_idx1, g_idx2, sort_indices1, sort_indices2),
        unsupported_options=(
            bias1,
            bias2,
            activation_func,
            moe_sum,
            expert_map,
            input_global_scale1,
            input_global_scale2,
            global_scale1,
            global_scale2,
            w1_zeros,
            w2_zeros,
            clamp_limit,
        ),
    )
    check_inputs(
        hidden_states,
        w1,
        w2,
        w1_scale,
        w2_scale,
        topk_weights,
        topk_ids,
        output,
        inplace,
        group_size,
        quant_type_id,
    )
    if inplace:
        output = hidden_states
    if output is None:
        output = torch.empty_like(hidden_states)
    if hidden_states.shape[0] == 0:
        return output
    num_tokens, hidden_size = hidden_states.shape
    num_experts, fused_intermediate, _ = w1.shape
    intermediate_size = fused_intermediate // 2
    top_k = topk_ids.shape[1]
    elem_size = hidden_states.element_size()
    is_int4 = quant_type_id == QUANT_TYPE_UINT4B8
    dense_block_m = FP8_DENSE_GATE_UP["BLOCK_SIZE_M"]

    def chunk_workspace_bytes(chunk_tokens: int) -> int:
        routes = chunk_tokens * top_k
        align_cap = min(
            routes * dense_block_m, routes + num_experts * (dense_block_m - 1)
        )
        align_bytes = 4 * (
            align_cap
            + triton.cdiv(align_cap, dense_block_m)
            + (num_experts + 1) ** 2
            + 1
        )
        gate_up_peak = 3 * routes * intermediate_size * elem_size
        if is_int4:
            a1_sum_bytes = chunk_tokens * (hidden_size // 128) * 4
            gate_up_peak = max(
                gate_up_peak, 2 * routes * intermediate_size * elem_size + a1_sum_bytes
            )
            a2_sum_bytes = routes * (intermediate_size // 128) * 4
        else:
            a2_sum_bytes = 0
        routed_bytes = max(
            routes * 128 * elem_size,
            min(DOWN_ROUTE_MAX_BYTES, routes * hidden_size * elem_size),
        )
        down_peak = routes * intermediate_size * elem_size + routed_bytes + a2_sum_bytes
        return max(gate_up_peak, down_peak) + align_bytes

    chunk_tokens = plan_marlin_token_batch(
        num_tokens,
        chunk_workspace_bytes,
        MAX_CHUNK_WORKSPACE_BYTES,
        backend_name="MetaX",
    )
    with torch_device_fn.device(hidden_states.device):
        if chunk_tokens == num_tokens:
            return run_quant_moe(
                hidden_states,
                w1,
                w2,
                w1_scale,
                w2_scale,
                topk_weights,
                topk_ids,
                output,
                group_size=group_size,
                apply_router_weight_on_input=apply_router_weight_on_input,
            )
        starts = range(0, num_tokens, chunk_tokens)
        if (
            not inplace
            and output.data_ptr() > hidden_states.data_ptr()
            and tensors_overlap(output, hidden_states)
        ):
            starts = reversed(starts)
        for start in starts:
            stop = min(start + chunk_tokens, num_tokens)
            run_quant_moe(
                hidden_states[start:stop],
                w1,
                w2,
                w1_scale,
                w2_scale,
                topk_weights[start:stop],
                topk_ids[start:stop],
                output[start:stop],
                group_size=group_size,
                apply_router_weight_on_input=apply_router_weight_on_input,
            )
        return output


def fused_marlin_moe_w4a16_int4(
    hidden_states,
    w1,
    w2,
    w1_scale,
    w2_scale,
    topk_weights,
    topk_ids,
    *,
    activation="silu",
    group_size=128,
    apply_router_weight_on_input=False,
    inplace=False,
    swap_ab=True,
):
    """Run INT4 MoE. MetaX chooses its layout internally and ignores swap_ab."""
    return fused_marlin_moe(
        hidden_states,
        w1,
        w2,
        None,
        None,
        w1_scale,
        w2_scale,
        topk_weights,
        topk_ids,
        QUANT_TYPE_UINT4B8,
        activation=activation,
        group_size=group_size,
        apply_router_weight_on_input=apply_router_weight_on_input,
        inplace=inplace,
    )


def fused_marlin_moe_w8a16_fp8(
    hidden_states,
    w1,
    w2,
    topk_weights,
    topk_ids,
    *,
    w1_scale,
    w2_scale,
    group_size=128,
    inplace=False,
    output=None,
):
    return fused_marlin_moe(
        hidden_states,
        w1,
        w2,
        None,
        None,
        w1_scale,
        w2_scale,
        topk_weights,
        topk_ids,
        QUANT_TYPE_FP8_E4M3,
        group_size=group_size,
        inplace=inplace,
        output=output,
    )


__all__ = [
    "fused_marlin_moe",
    "fused_marlin_moe_w4a16_int4",
    "fused_marlin_moe_w8a16_fp8",
]
