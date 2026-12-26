# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Ascend group128 SwiGLU MoE with symmetric INT8 or INT4 weights.

INT8 accepts FP16 or BF16 activations/scales; INT4 accepts BF16.
FP16 weight decoding uses native INT8 conversion and FP16 multiplication.
GEMM accumulation and router-weighted reduction use FP32.
"""

import logging
import os
from contextlib import contextmanager
from typing import Callable, Optional

import torch
import triton

from flaggems_vllm.runtime.backend._ascend.device import get_device_core_counts
from flaggems_vllm.runtime.backend._ascend.ops.fused_marlin_moe_gemm import (
    expert_panel_stages,
    grouped_quantized_gemm,
)
from flaggems_vllm.runtime.backend._ascend.ops.fused_marlin_moe_gemm_ring import (
    CORE_WORKSPACE_PADDING,
)
from flaggems_vllm.runtime.backend._ascend.ops.fused_marlin_moe_route import (
    apply_swiglu,
    clip_expert_ranges,
    combine_expert_outputs,
    pack_hidden_states,
    route_experts,
    scatter_seg_raw_kernel,
    scatter_token_rows,
    small_route_moe,
    zero_expert_padding,
)
from flaggems_vllm.runtime.backend._ascend.ops.fused_marlin_moe_weights import (
    GROUP_SIZE,
    check_tle_support,
    marlin_scale_shapes,
    no_auto_blockify_kwargs,
    prepare_weights,
    supports_cann91_pipeline,
    supports_raw_decode,
    tensor_data_ptr,
)

logger = logging.getLogger(__name__)

MAX_EXPERTS = 512
MAX_HIDDEN_SIZE = 7168
MAX_INTERMEDIATE_SIZE = 14336
# Routing and projection workspace per batch, excluding prepared weights, I/O and allocator rounding.
GROUPED_WORKSPACE_BYTES = 1 << 30


@contextmanager
def disable_all_blocks_parallel():
    # Fallback for older FlagTree builds without NPUOptions.enable_auto_blockify.
    saved = os.environ.pop("TRITON_ALL_BLOCKS_PARALLEL", None)
    try:
        yield
    finally:
        if saved is not None:
            os.environ["TRITON_ALL_BLOCKS_PARALLEL"] = saved


def _env_int(name, default):
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def use_expert_panel(bits, dtype, k, n, bm, r, e, cores) -> bool:
    return (
        dtype in (torch.float16, torch.bfloat16)
        and bm == 128
        and supports_cann91_pipeline()
        and (
            (k == 4096 and n == 256 and r >= e * 64 and e >= cores)
            or (
                bits == 8
                and n > 256
                and k % 256 == 0
                and n % 256 == 0
                and r >= e * (128 if e < cores else 64)
            )
        )
    )


def padded_route_rows(r, e, bm):
    # Each nonempty expert can add at most BM - 1 rows.
    return triton.cdiv(r + min(e, r) * (bm - 1), bm) * bm


def panel_decode_bytes(k, n, bm, e, cores, *, wide_input=False, fuse_up=False):
    # Both GEMMs run on the same stream. Each decodes at most 256 columns per core.
    up_stages, _, _ = expert_panel_stages(
        k, 2 * n, bm, e, cores, wide_input=wide_input, fuse_swiglu=fuse_up
    )
    down_stages, _, _ = expert_panel_stages(n, k, bm, e, cores)
    return cores * 256 * max(up_stages * k, down_stages * n) * 2


def segmented_expert_moe(x, w1, w2, s1, s2, probabilities, ids, out, cores):
    """Process contiguous expert rows so a token batch split does not reread all experts."""
    m, k = x.shape
    # Token-row offsets in pack and combine are signed 32-bit element indices.
    if x.numel() > 2**31:
        return False
    e, _, gate_up = s1.shape
    n = gate_up // 2
    routes_total = ids.numel()
    topk = ids.shape[1]
    align = 32
    padded = padded_route_rows(routes_total, e, align)
    block = 1024
    chunks = triton.cdiv(routes_total, block)
    metadata_bytes = 4 * (
        padded + padded // align + routes_total + chunks * e + 4 * e + 2
    )
    panel_bytes = panel_decode_bytes(k, n, align, e, cores)
    w1_full_panel = False
    if (
        w1.ndim == 5
        and k <= 4096
        and n < k
        and _env_int("FLAGGEMS_ASCEND_MARLIN_SEG_W1_FULL", 1) != 0
    ):
        # Budget a 2-stage full panel for W1 (80 MiB at K=4096) so Cube stays
        # 100% 4-bank L1 without Chunk-Ring sync pauses when use_strips fits.
        full_panel_bytes = max(panel_bytes, cores * 256 * 2 * k * 2)
        full_avail = (
            GROUPED_WORKSPACE_BYTES
            - metadata_bytes
            - full_panel_bytes
            - CORE_WORKSPACE_PADDING * cores * 2
        )
        full_strip_budget = full_avail - 2 * padded * n
        alignment = 512 if w2.ndim == 5 else 256
        max_strip = 2048 if (supports_raw_decode() and k % 512 == 0) else 1024
        full_up_step = min(
            padded, full_strip_budget // (2 * (k + 2 * n)) // align * align
        )
        full_strip_w = min(
            k, max_strip, full_strip_budget // (2 * padded) // alignment * alignment
        )
        if full_up_step >= align and full_strip_w >= 256:
            panel_bytes = full_panel_bytes
            w1_full_panel = True
    available = (
        GROUPED_WORKSPACE_BYTES
        - metadata_bytes
        - panel_bytes
        - CORE_WORKSPACE_PADDING * cores * 2
    )
    # The down projection writes its own packed input rows after SwiGLU.
    bytes_per_row = 6 * n
    step = min(padded, (available - 2 * padded * k) // bytes_per_row // align * align)
    # Keeping SwiGLU outputs instead of projected rows can leave room for much
    # larger up-projection segments. The down projection then runs in column
    # strips, visiting all experts once per strip.
    strip_budget = available - 2 * padded * n
    up_step = min(padded, strip_budget // (2 * (k + 2 * n)) // align * align)
    # A 1024-2048 column strip keeps each top-k gather contiguous and bounds its working set.
    alignment = 512 if w2.ndim == 5 else 256
    max_strip = 2048 if (supports_raw_decode() and k % 512 == 0) else 1024
    strip_width = min(
        k, max_strip, strip_budget // (2 * padded) // alignment * alignment
    )
    use_strips = (
        n < k
        and up_step >= align
        and strip_width >= 256
        and (
            step < align
            or triton.cdiv(padded, step)
            > triton.cdiv(padded, up_step) + triton.cdiv(k, strip_width)
        )
    )
    if not use_strips:
        w1_full_panel = False
    if use_strips:
        step = up_step
    if step < align:
        return False
    use_seg_scatter = (
        _env_int("FLAGGEMS_ASCEND_MARLIN_SEG_SCATTER", 1) != 0
        and supports_raw_decode()
        and x.dtype in (torch.bfloat16, torch.float16)
        and k >= 16
        and k % 16 == 0
        and topk <= 16
        and x.is_contiguous()
        and (x_ptr := tensor_data_ptr(x)) is not None
        and x_ptr % 32 == 0
    )
    routes, counts, offsets, experts, inverse = route_experts(
        ids, e, align, padded, block, not use_seg_scatter
    )
    saved = torch.empty(
        (padded, n if use_strips else k), device=x.device, dtype=x.dtype
    )
    local_counts = torch.empty_like(counts)
    local_offsets = torch.empty_like(offsets)
    stream_ratio = _env_int("FLAGGEMS_ASCEND_MARLIN_STREAM_RATIO", 104)
    wide_stream = _env_int("FLAGGEMS_ASCEND_MARLIN_WIDE_STREAM", 0) != 0
    stream_w1 = (
        w1.ndim == 5
        and routes_total <= stream_ratio * e
        and k >= 1024
        and (n < 1024 or wide_stream)
    )
    stream_w2 = (
        wide_stream and w2.ndim == 5 and routes_total <= stream_ratio * e and n >= 1024
    )
    w2_full_panel = 2 * n <= k and w2.ndim == 5
    vector_cores = get_device_core_counts(x.device)[1]
    for start in range(0, padded, step):
        rows = min(step, padded - start)
        tiles = experts.narrow(0, start // align, rows // align)
        clip_expert_ranges[(1,)](
            counts,
            offsets,
            local_counts,
            local_offsets,
            start,
            rows,
            e,
            max(32, triton.next_power_of_2(e)),
            **no_auto_blockify_kwargs(),
        )
        packed = (
            torch.empty((rows, k), device=x.device, dtype=x.dtype)
            if use_strips
            else saved.narrow(0, start, rows)
        )
        if use_seg_scatter:
            scatter_seg_raw_kernel[(min(m, vector_cores),)](
                x.reshape(-1).view(torch.int16),
                inverse,
                packed.reshape(-1).view(torch.int16),
                m,
                start,
                rows,
                k,
                topk,
                enable_auto_bind_sub_block=False,
                disable_auto_cv_work_space_manage=True,
                **no_auto_blockify_kwargs(),
            )
        else:
            pack_hidden_states(
                x,
                routes.narrow(0, start, rows),
                local_counts,
                local_offsets,
                tiles,
                packed,
                align,
                topk,
                skip_pad=True,
            )
        hidden = torch.empty((rows, 2 * n), device=x.device, dtype=x.dtype)
        grouped_quantized_gemm(
            packed,
            w1,
            s1,
            tiles,
            hidden,
            align,
            8,
            local_counts,
            local_offsets,
            expert_panel=True,
            stream_panel=stream_w1,
            full_panel_override=w1_full_panel,
        )
        del packed
        activated = (
            saved.narrow(0, start, rows)
            if use_strips
            else torch.empty((rows, n), device=x.device, dtype=x.dtype)
        )
        apply_swiglu(
            hidden,
            activated,
            local_offsets,
            tile_experts=tiles,
            counts=local_counts,
            bm=align,
        )
        del hidden
        if not use_strips:
            grouped_quantized_gemm(
                activated,
                w2,
                s2,
                tiles,
                saved.narrow(0, start, rows),
                align,
                8,
                local_counts,
                local_offsets,
                expert_panel=True,
                stream_panel=stream_w2,
                full_panel_override=w2_full_panel,
            )
        del activated
    prefetch = x.dtype == torch.bfloat16 and 1 < topk <= 10
    if use_strips:
        for col in range(0, k, strip_width):
            width = min(k - col, strip_width)
            projected = torch.empty((padded, width), device=x.device, dtype=x.dtype)
            grouped_quantized_gemm(
                saved,
                (
                    w2.narrow(2, col // 256, width // 256)
                    if w2.ndim == 5
                    else w2.narrow(2, col, width)
                ),
                s2.narrow(2, col, width),
                experts,
                projected,
                align,
                8,
                counts,
                offsets,
                expert_panel=True,
                stream_panel=stream_w2,
                full_panel_override=w2_full_panel,
            )
            combine_expert_outputs(
                projected,
                probabilities,
                out.narrow(1, col, width),
                inverse,
                prefetch_rows=prefetch and width in (256, 512, 1024, 2048),
            )
            del projected
    else:
        combine_expert_outputs(
            saved,
            probabilities,
            out,
            inverse,
            prefetch_rows=prefetch and k == 4096,
        )
    return True


def run_quantized_moe(x, w1, w2, s1, s2, topk_weights, topk_ids, bits):
    """Return routed SwiGLU MoE with symmetric group128 weights."""
    if x.dtype not in (torch.bfloat16, torch.float16) or x.device.type != "npu":
        raise NotImplementedError(
            "The Ascend implementation supports BF16 and FP16 activations"
        )
    if bits == 4 and x.dtype != torch.bfloat16:
        raise NotImplementedError("Ascend INT4 requires BF16 activations")
    tensors = (x, w1, w2, s1, s2, topk_weights, topk_ids)
    if any((not a.is_contiguous() or a.device != x.device for a in tensors)):
        raise NotImplementedError("All inputs must be contiguous on the same NPU")
    if x.ndim != 2 or w1.ndim != 3 or w2.ndim != 3:
        raise ValueError("Expected rank-2 activations and rank-3 weights")
    m, k = x.shape
    e, n2, kp = w1.shape
    n = n2 // 2
    pack = 8 // bits
    if (
        min(e, k, n) <= 0
        or e > MAX_EXPERTS
        or k > MAX_HIDDEN_SIZE
        or n > MAX_INTERMEDIATE_SIZE
    ):
        raise NotImplementedError(
            "Geometry exceeds the tested Ascend indexing and UB limits"
        )
    if (
        k % GROUP_SIZE
        or n % GROUP_SIZE
        or n2 % 2
        or (kp != k // pack)
        or (w2.shape != (e, k, n // pack))
    ):
        raise ValueError(f"Invalid INT{bits} weight geometry")
    if w1.dtype != torch.uint8 or w2.dtype != torch.uint8:
        raise NotImplementedError("Weights must contain uint8 quantization codes")
    if (
        (s1.shape, s2.shape) != marlin_scale_shapes(e, k, n, GROUP_SIZE)
        or s1.dtype != x.dtype
        or (s2.dtype != x.dtype)
    ):
        raise ValueError("Invalid group128 scale shape or dtype")
    if (
        topk_ids.ndim != 2
        or topk_ids.shape[0] != m
        or topk_weights.shape != topk_ids.shape
    ):
        raise ValueError("Invalid routing shape")
    if topk_ids.dtype not in (torch.int32, torch.int64) or topk_weights.dtype not in (
        torch.float32,
        torch.float16,
        torch.bfloat16,
    ):
        raise ValueError("Routing requires integer IDs and floating-point weights")
    t = topk_ids.shape[1]
    if t < 1 or t > e:
        raise ValueError("top_k must satisfy 1 <= top_k <= num_experts")
    if any(a.requires_grad for a in tensors):
        raise NotImplementedError("Forward inference only")
    out = torch.empty_like(x)
    if m == 0:
        return out
    cores, vector_cores = get_device_core_counts(x.device)
    # W8A16 keeps both the input and SwiGLU activations in their original
    # dtype. Per-group INT8 activation scaling can erase small, selected lanes.

    portable_int8 = (
        bits == 8 and x.dtype == torch.float16 and not supports_cann91_pipeline()
    )
    small_routes = 16 if n >= 2048 else 64
    if portable_int8:
        # Use standard Triton for FP16 INT8 on compilers without the CANN 9.1 pipeline.
        small_routes = 0
    if n > 4096:
        small_routes = min(small_routes, max(e - 1, 1))
    # Keep N-major storage for large-M expansion layers (faster panel Cube MTE1),
    # while using K-major for decode/mid batches where weight decode dominates.
    k_major = (
        bits == 8
        and x.dtype == torch.bfloat16
        and k % 512 == 0
        and n % 256 == 0
        and (n <= k or (k % 1024 == 0 and n % 1024 == 0 and m <= 512))
        and supports_cann91_pipeline()
        and supports_raw_decode()
    )
    w1, s1 = prepare_weights(w1, s1, bits, k_major)
    w2, s2 = prepare_weights(w2, s2, bits, k_major)
    start = 0
    batch = m
    preserve_w4_bm128 = False
    while start < m:
        batch = min(batch, m - start)
        r = batch * t
        if r > small_routes:
            bm, use_small_m = grouped_route_geometry(
                batch, t, e, k, n, bits, x.dtype, portable_int8
            )
            if batch == m:
                preserve_w4_bm128 = bits == 4 and bm == 128
            # Spread routes across vector cores when parallel raw routing is active;
            # otherwise keep a single chunk for small batches to avoid prefix-sum overhead.
            parallel_raw_route = (
                supports_raw_decode()
                and r > 128
                and e <= 512
                and _env_int("FLAGGEMS_ASCEND_MARLIN_RAW_ROUTE", 1) != 0
            )
            route_block = (
                min(1024, max(32, triton.next_power_of_2(r)))
                if r <= 1024 and not parallel_raw_route
                else min(
                    1024,
                    max(
                        32,
                        triton.next_power_of_2(triton.cdiv(r, vector_cores)),
                    ),
                )
            )
            route_chunks = triton.cdiv(r, route_block)
            panel = use_expert_panel(bits, x.dtype, k, n, bm, r, e, cores)
            need_routes = use_small_m or (bits != 8 and not panel) or k != 4096
            if panel and n > 256 and r >= e * 128:
                bm = 32
            if preserve_w4_bm128 and bm < 128:
                # Keep adjacent-row merging if the split fits with the original BM.
                alignments = (128, bm)
            elif panel and bm == 128 and (n > 256 or k_major or bits == 4):
                # Try compact expert ranges before splitting the projections.
                alignments = (bm, 32)
            else:
                alignments = (bm,)

            # These schedules require both layer widths to be aligned. Panel
            # buffering is selected separately for each GEMM below.
            aligned_panel = panel and k % 1024 == 0 and n % 1024 == 0
            fuse_up = aligned_panel and bm == 32 and r >= e * 256
            panel_rows = 0
            if aligned_panel and k > 2 * n:
                # Bound the first tile to avoid rereading a 64 + 32 tail.
                # A K-major bank must use full 256-column panels.
                if k_major and 64 * e <= r < 96 * e:
                    panel_rows = 96
                elif not k_major and 96 * e <= r <= 144 * e:
                    panel_rows = 144
            fixed_bytes = 4 * (
                (e * route_chunks if route_chunks > 1 else 0) + r + 2 * e + 1
            )
            if fuse_up:
                # Two 128x256 projection tiles per Cube core.
                fixed_bytes += cores * 2 * 128 * 256 * 2
            if (
                bits == 8
                and (x.dtype == torch.float16 or panel)
                and k % 1024 == 0
                and (2 * n) % 1024 == 0
            ):
                fixed_bytes += CORE_WORKSPACE_PADDING * cores * 2
            for bm in alignments:
                padded = padded_route_rows(r, e, bm)
                decode_bytes = (
                    panel_decode_bytes(
                        k,
                        n,
                        bm,
                        e,
                        cores,
                        wide_input=bool(panel_rows),
                        fuse_up=fuse_up,
                    )
                    if panel
                    else cores * 4 * 512 * GROUP_SIZE * 2
                )
                # A panel's decode buffer is released before SwiGLU allocates
                # its output. The down projection reuses the packed input.
                hidden_bytes = padded * n * 2
                if panel and not fuse_up:
                    projection_bytes = 2 * hidden_bytes + max(
                        hidden_bytes, decode_bytes
                    )
                else:
                    projection_bytes = (
                        1 if fuse_up else 3
                    ) * hidden_bytes + decode_bytes
                workspace = (
                    fixed_bytes
                    + projection_bytes
                    + padded * k * 2
                    + 4 * ((padded if need_routes else 0) + padded // bm)
                )
                if workspace <= GROUPED_WORKSPACE_BYTES:
                    break
            else:
                if (
                    start == 0
                    and batch == m
                    and aligned_panel
                    and e >= cores
                    and segmented_expert_moe(
                        x, w1, w2, s1, s2, topk_weights, topk_ids, out, cores
                    )
                ):
                    return out
                if batch == 1:
                    raise NotImplementedError(
                        "One token exceeds the Ascend MoE workspace or indexing limit"
                    )
                batch = (batch + 1) // 2
                continue
        end = start + batch
        ids = topk_ids[start:end]
        if r <= small_routes:
            small_route_moe(
                x[start:end],
                w1,
                w2,
                s1,
                s2,
                topk_weights[start:end],
                ids,
                out[start:end],
                bits,
            )
        else:
            grouped_route_moe(
                x[start:end],
                w1,
                w2,
                s1,
                s2,
                topk_weights[start:end],
                ids,
                out[start:end],
                bits,
                bm,
                use_small_m,
                padded,
                route_block,
                need_routes,
                panel,
                fuse_up,
                panel_rows=panel_rows,
                portable_int8=portable_int8,
            )
        del ids
        start = end
    return out


def grouped_route_geometry(m, t, e, k, n, bits, dtype, portable_int8=False):
    r = m * t
    bm = (
        128
        if m >= 8192
        or (
            bits in (4, 8)
            and (
                dtype == torch.float16
                or (dtype == torch.bfloat16 and supports_cann91_pipeline())
            )
            and k == 4096
            and n == 256
            and r >= e * 64
        )
        or (
            bits == 8
            and (
                dtype == torch.float16
                or (dtype == torch.bfloat16 and supports_cann91_pipeline())
            )
            and n > 256
            and k % 256 == 0
            and n % 256 == 0
            and r >= e * 64
        )
        or (n > 4096 and r >= e * 64)
        else 64 if m >= 1024 or r >= e * 64 else 32 if m > 32 else 16
    )
    if bits == 8 and dtype == torch.float16 and k % 1024 == 0 and n % 1024 == 0:
        # Skewed experts can occupy several tiles. Shorter row tiles reduce
        # padding for wide inputs until the average exceeds eight routes.
        if r <= e:
            bm = 4
        elif k > 4096 and r <= 8 * e:
            bm = 16
        elif n > 4096 and 32 * e <= r <= 64 * e:
            # Keep 512-column GEMM tiles when the intermediate is wide.
            bm = 64
    elif (
        _env_int("FLAGGEMS_ASCEND_MARLIN_MIXTRAL_OPT", 1) != 0
        and bits == 8
        and dtype == torch.bfloat16
        and n > 4096
        and 64 * e <= r <= 96 * e
    ):
        # Avoid 2x BM=128 zero-padding on wide-N mid-batches (e.g. Mixtral M=256)
        # and unlock BN=512 contiguous K-major GEMM tiles.
        bm = 64
    elif (
        bits == 8
        and dtype == torch.bfloat16
        and supports_cann91_pipeline()
        and supports_raw_decode()
        and e >= 512
        and k % 1024 == 0
        and n % 1024 == 0
        and 16 * e <= r <= 24 * e
    ):
        # At ~20 routes/expert (e.g. Qwen M=1024), BM=32 avoids 2x padding while
        # keeping almost every expert in a single tile.
        bm = 32
    use_small_m = (
        bits == 8
        and k == 4096
        and n == 256
        and bm in (16, 32)
        and r <= e * 16
        and (
            dtype == torch.float16
            or (dtype == torch.bfloat16 and supports_cann91_pipeline())
        )
    )
    if use_small_m:
        # Once routed tails routinely exceed 16 rows, a second tile decodes
        # both projections' weights again. Keep one 32-row tile per expert.
        if dtype == torch.bfloat16 and 2 * r >= 19 * e:
            bm = 32
        else:
            bm = 8 if r <= 4 * e else 16
    elif (
        _env_int("FLAGGEMS_ASCEND_MARLIN_WIDE_GATHER", 1) != 0
        and bits == 8
        and dtype == torch.bfloat16
        and supports_cann91_pipeline()
        and supports_raw_decode()
        and e >= 128
        and k % 1024 == 0
        and n % 1024 == 0
        and r <= min(8 * e, 4096)
    ):
        use_small_m = True
        bm = 4 if r <= e else (8 if r <= 4 * e else 16)
    elif (
        bits == 8
        and dtype == torch.float16
        and e >= 128
        and k % 1024 == 0
        and n % 1024 == 0
        and r <= min(4 * e, 4096)
    ):
        # Gather the few rows of each active expert directly into Cube L1.
        # This also avoids scattering a padded activation matrix to GM.
        use_small_m = True
        bm = 4 if r <= e else 8
    elif bits == 4 and k == 4096 and e >= 128 and r <= min(8 * e, 4096):
        # Each Cube reads the selected rows into L1 without packing padding.
        bm, use_small_m = (8 if r <= 2 * e else 16), True
    if portable_int8:
        bm, use_small_m = 32, False
    return bm, use_small_m


def grouped_route_moe(
    x,
    w1,
    w2,
    s1,
    s2,
    topk_weights,
    topk_ids,
    out,
    bits,
    bm,
    use_small_m,
    padded,
    route_block,
    need_routes,
    panel,
    fuse_up,
    portable_int8=False,
    panel_rows=0,
):
    m, k = x.shape
    e, _, n2 = s1.shape
    n = n2 // 2
    t = topk_ids.shape[1]
    raw_route_en = (
        supports_raw_decode()
        and e <= 512
        and _env_int("FLAGGEMS_ASCEND_MARLIN_RAW_ROUTE", 1) != 0
    )
    sort_limit = 128 if raw_route_en else 4096
    routes, counts, offsets, experts, inv = route_experts(
        topk_ids,
        e,
        bm,
        padded,
        route_block,
        need_routes,
        use_small_m and e >= 128 and m * t <= sort_limit,
    )
    # Gather directly into Cube L1: full 4096-wide for BM<=16, or two 32x2048
    # L1 slabs for BM=32 (128 KiB L1 + 256 KiB weight stages <= 512 KiB L1).
    gather_l1 = use_small_m and (
        bm <= 16
        or (
            bm == 32
            and k == 4096
            and _env_int("FLAGGEMS_ASCEND_MARLIN_GATHER32", 1) != 0
        )
    )
    packed_x = (
        None if gather_l1 else torch.empty((padded, k), device=x.device, dtype=x.dtype)
    )
    if not gather_l1:
        if (bits == 8 or panel) and k % 128 == 0 and k <= 8192 and 1 <= t <= 10:
            vector_cores = get_device_core_counts(x.device)[1]
            if not panel and not (bits == 8 and k == 4096 and bm in (32, 64)):
                zero_expert_padding[(min(e, vector_cores),)](
                    counts,
                    offsets,
                    packed_x,
                    e,
                    bm,
                    k,
                    num_warps=1,
                    multibuffer=False,
                    **no_auto_blockify_kwargs(),
                )
            use_raw_scatter = (
                supports_raw_decode()
                and x.dtype in (torch.bfloat16, torch.float16)
                and k >= 16
                and k % 16 == 0
                and t <= 16
                and x.is_contiguous()
                and (x_ptr := tensor_data_ptr(x)) is not None
                and x_ptr % 32 == 0
                and (px_ptr := tensor_data_ptr(packed_x)) is not None
                and px_ptr % 32 == 0
            )
            if use_raw_scatter:
                scatter_seg_raw_kernel[(min(m, vector_cores),)](
                    x.reshape(-1).view(torch.int16),
                    inv,
                    packed_x.reshape(-1).view(torch.int16),
                    m,
                    0,
                    padded,
                    k,
                    t,
                    enable_auto_bind_sub_block=False,
                    disable_auto_cv_work_space_manage=True,
                    **no_auto_blockify_kwargs(),
                )
            else:
                scatter_token_rows[(min(m, vector_cores),)](
                    x,
                    inv,
                    packed_x,
                    m,
                    k,
                    t,
                    num_warps=1,
                    multibuffer=True,
                    **no_auto_blockify_kwargs(),
                )
        else:
            pack_hidden_states(
                x, routes, counts, offsets, experts, packed_x, bm, t, skip_pad=panel
            )
    h = torch.empty((padded, n if fuse_up else 2 * n), device=x.device, dtype=x.dtype)
    stream_ratio = _env_int("FLAGGEMS_ASCEND_MARLIN_STREAM_RATIO", 104)
    wide_stream = _env_int("FLAGGEMS_ASCEND_MARLIN_WIDE_STREAM", 0) != 0
    stream_w1 = (
        panel
        and not fuse_up
        and w1.ndim == 5
        and m * t <= stream_ratio * e
        and k >= 1024
        and (n < 1024 or wide_stream)
    )
    stream_w2 = (
        panel
        and wide_stream
        and w2.ndim == 5
        and m * t <= stream_ratio * e
        and n >= 1024
    )
    if gather_l1:
        grouped_quantized_gemm(
            x,
            w1,
            s1,
            experts,
            h,
            bm,
            bits,
            counts,
            offsets,
            routes=routes,
            topk=t,
        )
    elif not panel and bits == 8 and k == 4096 and bm in (32, 64):
        grouped_quantized_gemm(
            packed_x,
            w1,
            s1,
            experts,
            h,
            bm,
            bits,
            counts,
            offsets,
            portable_int8=portable_int8,
        )
    elif panel or (bits == 8 and k == 4096 and n == 256 and bm == 128):
        grouped_quantized_gemm(
            packed_x,
            w1,
            s1,
            experts,
            h,
            bm,
            bits,
            counts,
            offsets,
            True,
            panel,
            fuse_swiglu=fuse_up,
            panel_rows=panel_rows,
            stream_panel=stream_w1,
        )
    else:
        grouped_quantized_gemm(
            packed_x,
            w1,
            s1,
            experts,
            h,
            bm,
            bits,
            offsets=offsets,
            portable_int8=portable_int8,
        )
    del routes
    if fuse_up:
        a = h
    else:
        a = torch.empty((padded, n), device=x.device, dtype=x.dtype)
        skip_pad = panel or bm in (32, 64)
        apply_swiglu(
            h,
            a,
            offsets,
            b=16 if (not panel and bm == 16) else 32,
            tile_experts=experts if skip_pad else None,
            counts=counts if skip_pad else None,
            bm=bm,
            multibuffer=(not panel and bm == 16),
        )
    del h
    z = (
        packed_x
        if packed_x is not None
        else torch.empty((padded, k), device=x.device, dtype=x.dtype)
    )
    grouped_quantized_gemm(
        a,
        w2,
        s2,
        experts,
        z,
        bm,
        bits,
        counts=counts if panel else None,
        offsets=offsets,
        expert_panel=panel,
        portable_int8=portable_int8,
        stream_panel=stream_w2,
    )
    del a
    # Full-width, contiguous rows fit 32-bit offsets within the batch budget.
    prefetch = k == 4096 and x.dtype == torch.bfloat16 and 1 < t <= 10
    combine_expert_outputs(z, topk_weights, out, inv, prefetch_rows=prefetch)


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
    activation: Optional[str] = None,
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
    """Ascend group128 INT8 with BF16/FP16 and INT4 with BF16 activations."""
    logger.debug("GEMS_ASCEND FUSED_MARLIN_MOE")
    from flaggems_vllm.ops.fused_marlin_moe import (
        QUANT_TYPE_UINT4B8,
        QUANT_TYPE_UINT8B128,
    )

    if (
        quant_type_id not in (QUANT_TYPE_UINT4B8, QUANT_TYPE_UINT8B128)
        or group_size != GROUP_SIZE
    ):
        raise NotImplementedError(
            f"Unsupported quant_type_id={quant_type_id} or group_size={group_size}. "
            "Ascend requires symmetric uint4b8 or uint8b128 weights with group_size=128."
        )
    if (
        activation not in (None, "silu")
        or apply_router_weight_on_input
        or inplace
        or not is_k_full
    ):
        raise NotImplementedError(
            "Only out-of-place SiLU with output router weights is supported"
        )
    options = (
        bias1,
        bias2,
        activation_func,
        moe_sum,
        expert_map,
        input_global_scale1,
        input_global_scale2,
        global_scale1,
        global_scale2,
        g_idx1,
        g_idx2,
        sort_indices1,
        sort_indices2,
        w1_zeros,
        w2_zeros,
        workspace,
        intermediate_cache13,
        intermediate_cache2,
        output,
        input_dtype,
        clamp_limit,
    )
    if any(v is not None for v in options):
        if any(v is not None for v in (g_idx1, g_idx2, sort_indices1, sort_indices2)):
            raise NotImplementedError("Ascend Marlin MoE does not support act_order")
        if input_dtype is not None:
            raise NotImplementedError(
                f"Ascend Marlin MoE does not support FP8 or other input_dtype overrides ({input_dtype})"
            )
        raise NotImplementedError(
            "Bias, extra quantization metadata, callbacks and caller-owned workspaces are unsupported"
        )
    bits = 4 if quant_type_id == QUANT_TYPE_UINT4B8 else 8
    check_tle_support(bits)
    if w1.ndim == 3 and global_num_experts not in (-1, w1.shape[0]):
        raise NotImplementedError("Expert parallel mappings are unsupported")
    if no_auto_blockify_kwargs():
        return run_quantized_moe(
            hidden_states, w1, w2, w1_scale, w2_scale, topk_weights, topk_ids, bits
        )
    with disable_all_blocks_parallel():
        return run_quantized_moe(
            hidden_states, w1, w2, w1_scale, w2_scale, topk_weights, topk_ids, bits
        )
