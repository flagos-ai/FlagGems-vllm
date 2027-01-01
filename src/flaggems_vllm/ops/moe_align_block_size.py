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

import logging
from functools import lru_cache
from typing import Optional

import torch
import triton
import triton.language as tl

from flaggems_vllm import runtime
from flaggems_vllm.utils import has_triton_tle, libentry, libtuner

if has_triton_tle(3, 6, 0):
    try:
        import triton.experimental.tle as tle_api
        import triton.experimental.tle.language as tle
        import triton.experimental.tle.language.gpu as tleg

        HAS_TLE = True
    except ImportError:
        tle_api = None
        tle = None
        tleg = None
        HAS_TLE = False
else:
    tle_api = None
    tle = None
    tleg = None
    HAS_TLE = False


logger = logging.getLogger(__name__)

TLE_CLUSTER_SIZE = 8
TLE_BIG_TOKEN_THRESHOLD_TOKENS = 4096
TLE_COMMON_FEATURES = (
    "device_mesh",
    "distributed_barrier",
    "gpu.alloc",
    "gpu.local_ptr",
)
TLE_CLUSTER_FEATURES = (*TLE_COMMON_FEATURES, "remote", "shard_id")
_TRITON_ALLOCATOR_INSTALLED = False
TLE_ATOMIC_WARPS_CONFIGS = [
    triton.Config(kwargs={}, num_warps=4),
    triton.Config(kwargs={}, num_warps=8),
]
TLE_CLUSTER_LAUNCH_CONFIGS = [
    triton.Config(kwargs={"BLOCK_TOKENS": 128}, num_warps=4),
    triton.Config(kwargs={"BLOCK_TOKENS": 128}, num_warps=8),
    triton.Config(kwargs={"BLOCK_TOKENS": 256}, num_warps=4),
    triton.Config(kwargs={"BLOCK_TOKENS": 256}, num_warps=8),
    triton.Config(kwargs={"BLOCK_TOKENS": 512}, num_warps=4),
    triton.Config(kwargs={"BLOCK_TOKENS": 512}, num_warps=8),
    triton.Config(kwargs={"BLOCK_TOKENS": 1024}, num_warps=4),
    triton.Config(kwargs={"BLOCK_TOKENS": 1024}, num_warps=8),
]


def ceil_div(a, b):
    return (a + b - 1) // b


def round_up(x: int, y: int) -> int:
    return ((x + y - 1) // y) * y


@lru_cache(maxsize=64)
def _block_mesh(num_blocks: int):
    return tle.device_mesh({"block": [("block_x", int(num_blocks))]})


@lru_cache(maxsize=1)
def _block_cluster_mesh_8():
    return tle.device_mesh({"block_cluster": [("cluster_x", TLE_CLUSTER_SIZE)]})


def _supports_tle_cluster_remote() -> bool:
    if not torch.cuda.is_available():
        return False
    major, _minor = torch.cuda.get_device_capability()
    return major >= 9


def _install_triton_default_allocator(device: torch.device) -> None:
    global _TRITON_ALLOCATOR_INSTALLED
    if _TRITON_ALLOCATOR_INSTALLED:
        return

    def _alloc(size: int, _alignment: int, _stream: Optional[int]):
        return torch.empty((size,), dtype=torch.uint8, device=device)

    triton.set_allocator(_alloc)
    _TRITON_ALLOCATOR_INSTALLED = True


def _pick_tle_fused_launch_params(numel: int, num_experts: int) -> "tuple[int, int]":
    if num_experts >= 256:
        if numel >= 32768:
            return 4096, 4
        if numel >= 1024:
            return 1024, 4
        return 256, 8

    if numel <= 512:
        return 128, 8
    if num_experts <= 64 and numel <= 2048:
        return 128, 8
    return 256, 8


def _pick_tle_atomic_fused_launch_params(
    numel: int, num_experts: int
) -> "tuple[int, int]":
    if num_experts >= 256:
        if numel <= 16384:
            return 256, 8
        if numel <= 32768:
            return 512, 4
        return 1024, 4
    return _pick_tle_fused_launch_params(numel, num_experts)


def _pick_tle_atomic_fused_num_blocks(
    numel: int, num_experts: int, block_tokens: int, device: torch.device
) -> int:
    if device.type != "cuda" or not torch.cuda.is_available():
        return 1
    props = torch.cuda.get_device_properties(device)
    sm_count = int(getattr(props, "multi_processor_count", 1))
    token_programs = triton.cdiv(numel, block_tokens)
    cap_mult = 4 if num_experts < 256 else 16
    block_cap = sm_count * cap_mult
    return max(1, min(token_programs, block_cap))


@libentry()
@libtuner(
    configs=TLE_ATOMIC_WARPS_CONFIGS,
    key=["numel"],
    strategy=["log"],
)
@triton.jit(do_not_specialize=["numel"])
def moe_align_block_size_tle_atomic_fused_coop(
    topk_ids_ptr,
    sorted_token_ids_ptr,
    expert_ids_ptr,
    num_tokens_post_pad_ptr,
    cumsum_ptr,
    mesh: tl.constexpr,
    num_experts: tl.constexpr,
    block_size: tl.constexpr,
    numel,
    numel_sorted_token_ids: tl.constexpr,
    numel_expert_ids: tl.constexpr,
    NUM_BLOCKS: tl.constexpr,
    BLOCK_TOKENS: tl.constexpr,
    BLOCK_EXPERT: tl.constexpr,
    EXPERTS_PER_PROG: tl.constexpr,
):
    pid = tl.program_id(0)
    expert_offsets = tl.arange(0, BLOCK_EXPERT)
    expert_mask = expert_offsets < num_experts
    token_offsets = tl.arange(0, BLOCK_TOKENS)

    for base in range(
        pid * BLOCK_TOKENS, numel_sorted_token_ids, NUM_BLOCKS * BLOCK_TOKENS
    ):
        offs = base + token_offsets
        tl.store(sorted_token_ids_ptr + offs, numel, mask=offs < numel_sorted_token_ids)
    for base in range(pid * BLOCK_TOKENS, numel_expert_ids, NUM_BLOCKS * BLOCK_TOKENS):
        offs = base + token_offsets
        tl.store(expert_ids_ptr + offs, -1, mask=offs < numel_expert_ids)
    if pid == 0:
        tl.store(cumsum_ptr + expert_offsets, 0, mask=expert_mask)
    tle.distributed_barrier(mesh)

    local_counts = tle.gpu.alloc(
        [BLOCK_EXPERT],
        dtype=tl.int32,
        layout=None,
        scope=tle.gpu.smem,
        nv_mma_shared_layout=False,
    )
    local_counts_ptrs = tle.gpu.local_ptr(local_counts, (expert_offsets,))
    tl.store(local_counts_ptrs, 0, mask=expert_mask)

    for base in range(pid * BLOCK_TOKENS, numel, NUM_BLOCKS * BLOCK_TOKENS):
        offs = base + token_offsets
        mask = offs < numel
        # Padding routes carry expert_id == -1; ignore out-of-range ids.
        expert_id = tl.load(topk_ids_ptr + offs, mask=mask, other=-1).to(tl.int32)
        valid = mask & (expert_id >= 0) & (expert_id < num_experts)
        safe_expert = tl.where(valid, expert_id, 0)
        count_ptrs = tle.gpu.local_ptr(local_counts, (safe_expert,))
        tl.atomic_add(count_ptrs, 1, mask=valid, sem="relaxed", scope="cta")

    local_counts_vals = tl.load(local_counts_ptrs, mask=expert_mask, other=0)
    prefix_before = tl.atomic_add(
        cumsum_ptr + expert_offsets,
        local_counts_vals,
        mask=expert_mask,
        sem="acq_rel",
        scope="gpu",
    )
    tl.store(local_counts_ptrs, prefix_before, mask=expert_mask)
    tle.distributed_barrier(mesh)

    if pid == 0:
        total_counts = tl.load(cumsum_ptr + expert_offsets, mask=expert_mask, other=0)
        aligned_counts = tl.cdiv(total_counts, block_size) * block_size
        expert_starts = tl.cumsum(aligned_counts, axis=0) - aligned_counts
        tl.store(cumsum_ptr + expert_offsets, expert_starts, mask=expert_mask)
        total_tokens = tl.sum(aligned_counts, axis=0)
        tl.store(num_tokens_post_pad_ptr, total_tokens)
    tle.distributed_barrier(mesh)

    expert_starts_local = tle.gpu.alloc(
        [BLOCK_EXPERT],
        dtype=tl.int32,
        layout=None,
        scope=tle.gpu.smem,
        nv_mma_shared_layout=False,
    )
    expert_starts_ptrs = tle.gpu.local_ptr(expert_starts_local, (expert_offsets,))
    expert_starts_vals = tl.load(cumsum_ptr + expert_offsets, mask=expert_mask, other=0)
    tl.store(expert_starts_ptrs, expert_starts_vals, mask=expert_mask)

    total_tokens = tl.load(num_tokens_post_pad_ptr)
    for local_expert_idx in range(EXPERTS_PER_PROG):
        expert_id = pid + local_expert_idx * NUM_BLOCKS
        valid_expert = expert_id < num_experts
        start_idx = tl.load(
            tle.gpu.local_ptr(expert_starts_local, (expert_id,)),
            mask=valid_expert,
            other=0,
        )
        next_expert = expert_id + 1
        has_next = valid_expert & (next_expert < num_experts)
        end_idx = tl.load(
            tle.gpu.local_ptr(expert_starts_local, (next_expert,)),
            mask=has_next,
            other=total_tokens,
        )
        end_idx = tl.where(has_next, end_idx, total_tokens)
        start_idx = tl.where(valid_expert, start_idx, 0)
        end_idx = tl.where(valid_expert, end_idx, 0)
        for i in range(start_idx, end_idx, block_size):
            tl.store(expert_ids_ptr + i // block_size, expert_id)

    for base in range(pid * BLOCK_TOKENS, numel, NUM_BLOCKS * BLOCK_TOKENS):
        offs = base + token_offsets
        mask = offs < numel
        # Scatter only routes with a valid expert id.
        expert_id = tl.load(topk_ids_ptr + offs, mask=mask, other=-1).to(tl.int32)
        valid = mask & (expert_id >= 0) & (expert_id < num_experts)
        safe_expert = tl.where(valid, expert_id, 0)
        count_ptrs = tle.gpu.local_ptr(local_counts, (safe_expert,))
        rank_with_prefix = tl.atomic_add(
            count_ptrs, 1, mask=valid, sem="relaxed", scope="cta"
        )
        rank_base = tl.load(
            tle.gpu.local_ptr(expert_starts_local, (safe_expert,)), mask=valid, other=0
        )
        rank_post_pad = rank_with_prefix + rank_base
        tl.store(sorted_token_ids_ptr + rank_post_pad, offs, mask=valid)


@libentry()
@libtuner(
    configs=TLE_CLUSTER_LAUNCH_CONFIGS,
    key=["numel"],
    strategy=["log"],
)
@triton.jit(do_not_specialize=["numel"])
def moe_align_block_size_tle_cluster_fused(
    topk_ids_ptr,
    sorted_token_ids_ptr,
    expert_ids_ptr,
    num_tokens_post_pad_ptr,
    num_experts: tl.constexpr,
    block_size: tl.constexpr,
    numel,
    numel_sorted_token_ids: tl.constexpr,
    numel_expert_ids: tl.constexpr,
    mesh: tl.constexpr,
    CLUSTER_SIZE: tl.constexpr,
    BLOCK_TOKENS: tl.constexpr,
    BLOCK_EXPERT: tl.constexpr,
    EXPERTS_PER_SHARD: tl.constexpr,
):
    cluster_rank = tle.shard_id(mesh, "cluster_x")
    is_rank0 = cluster_rank == 0
    expert_offsets = tl.arange(0, BLOCK_EXPERT)
    expert_mask = expert_offsets < num_experts

    init_offsets = tl.arange(0, BLOCK_TOKENS)
    for base in range(
        cluster_rank * BLOCK_TOKENS, numel_sorted_token_ids, CLUSTER_SIZE * BLOCK_TOKENS
    ):
        offs = base + init_offsets
        mask = offs < numel_sorted_token_ids
        tl.store(sorted_token_ids_ptr + offs, numel, mask=mask)
    for base in range(
        cluster_rank * BLOCK_TOKENS, numel_expert_ids, CLUSTER_SIZE * BLOCK_TOKENS
    ):
        offs = base + init_offsets
        mask = offs < numel_expert_ids
        tl.store(expert_ids_ptr + offs, -1, mask=mask)

    local_counts = tle.gpu.alloc(
        [BLOCK_EXPERT],
        dtype=tl.int32,
        layout=None,
        scope=tle.gpu.smem,
        nv_mma_shared_layout=False,
    )
    cumsum_local = tle.gpu.alloc(
        [BLOCK_EXPERT],
        dtype=tl.int32,
        layout=None,
        scope=tle.gpu.smem,
        nv_mma_shared_layout=False,
    )

    rank0_cumsum_ptrs = tle.gpu.local_ptr(cumsum_local, (expert_offsets,))
    if is_rank0:
        tl.store(rank0_cumsum_ptrs, 0, mask=expert_mask)
    tle.distributed_barrier(mesh)

    local_counts_ptrs = tle.gpu.local_ptr(local_counts, (expert_offsets,))
    tl.store(local_counts_ptrs, 0, mask=expert_mask)

    for base in range(cluster_rank * BLOCK_TOKENS, numel, CLUSTER_SIZE * BLOCK_TOKENS):
        offs = base + init_offsets
        mask = offs < numel
        # Padding routes carry expert_id == -1; ignore out-of-range ids.
        expert_id = tl.load(topk_ids_ptr + offs, mask=mask, other=-1).to(tl.int32)
        valid = mask & (expert_id >= 0) & (expert_id < num_experts)
        safe_expert = tl.where(valid, expert_id, 0)
        count_ptrs = tle.gpu.local_ptr(local_counts, (safe_expert,))
        tl.atomic_add(count_ptrs, 1, mask=valid, sem="relaxed", scope="cta")

    local_counts_vals = tl.load(local_counts_ptrs, mask=expert_mask, other=0)
    rank0_cumsum_remote = tle.remote(cumsum_local, 0, scope=mesh)
    rank0_cumsum_remote_ptrs = tle.gpu.local_ptr(rank0_cumsum_remote, (expert_offsets,))
    prefix_before = tl.atomic_add(
        rank0_cumsum_remote_ptrs,
        local_counts_vals,
        mask=expert_mask,
        sem="relaxed",
        scope="cta",
    )
    tl.store(local_counts_ptrs, prefix_before, mask=expert_mask)

    tle.distributed_barrier(mesh)

    if is_rank0:
        total_counts = tl.load(rank0_cumsum_ptrs, mask=expert_mask, other=0)
        aligned_counts = tl.cdiv(total_counts, block_size) * block_size
        expert_cumsum_inclusive = tl.cumsum(aligned_counts, axis=0)
        expert_start_offsets = expert_cumsum_inclusive - aligned_counts
        tl.store(rank0_cumsum_ptrs, expert_start_offsets, mask=expert_mask)
        total_tokens = tl.sum(aligned_counts, axis=0)
        tl.store(num_tokens_post_pad_ptr, total_tokens)

    tle.distributed_barrier(mesh)

    rank0_cumsum_remote = tle.remote(cumsum_local, 0, scope=mesh)
    rank0_cumsum_remote_ptrs = tle.gpu.local_ptr(rank0_cumsum_remote, (expert_offsets,))
    cumsum_vals = tl.load(rank0_cumsum_remote_ptrs, mask=expert_mask, other=0)
    tl.store(
        tle.gpu.local_ptr(cumsum_local, (expert_offsets,)),
        cumsum_vals,
        mask=expert_mask,
    )
    total_tokens = tl.load(num_tokens_post_pad_ptr)

    for local_expert_idx in range(EXPERTS_PER_SHARD):
        expert_idx = cluster_rank * EXPERTS_PER_SHARD + local_expert_idx
        expert_id = expert_idx
        valid_expert = expert_id < num_experts
        start_ptr = tle.gpu.local_ptr(cumsum_local, (expert_id,))
        start_idx = tl.load(start_ptr, mask=valid_expert, other=0)
        next_expert_id = expert_id + 1
        has_next = valid_expert & (next_expert_id < num_experts)
        next_ptr = tle.gpu.local_ptr(cumsum_local, (next_expert_id,))
        end_from_next = tl.load(next_ptr, mask=has_next, other=0)
        end_idx = tl.where(has_next, end_from_next, total_tokens)
        start_idx = tl.where(valid_expert, start_idx, 0)
        end_idx = tl.where(valid_expert, end_idx, 0)
        for i in range(start_idx, end_idx, block_size):
            tl.store(expert_ids_ptr + i // block_size, expert_idx)

    tle.distributed_barrier(mesh)

    for base in range(cluster_rank * BLOCK_TOKENS, numel, CLUSTER_SIZE * BLOCK_TOKENS):
        offs = base + init_offsets
        mask = offs < numel
        # Scatter only routes with a valid expert id.
        expert_id = tl.load(topk_ids_ptr + offs, mask=mask, other=-1).to(tl.int32)
        valid = mask & (expert_id >= 0) & (expert_id < num_experts)
        safe_expert = tl.where(valid, expert_id, 0)
        count_ptrs = tle.gpu.local_ptr(local_counts, (safe_expert,))
        rank_with_prefix = tl.atomic_add(
            count_ptrs, 1, mask=valid, sem="relaxed", scope="cta"
        )
        base_ptrs = tle.gpu.local_ptr(cumsum_local, (safe_expert,))
        rank_base = tl.load(base_ptrs, mask=valid, other=0)
        rank_post_pad = rank_with_prefix + rank_base
        tl.store(sorted_token_ids_ptr + rank_post_pad, offs, mask=valid)


@triton.jit(do_not_specialize=["numel"])
def moe_align_block_size_stage1(
    topk_ids_ptr,
    tokens_cnts_ptr,
    num_experts: tl.constexpr,
    numel,
    tokens_per_thread: tl.constexpr,
    sorted_token_ids_ptr,
    expert_ids_ptr,
    numel_sorted_token_ids: tl.constexpr,
    numel_expert_ids: tl.constexpr,
    block_size_sorted: tl.constexpr,
    block_size_expert: tl.constexpr,
    SUPPORT_ATOMIC_MASK: tl.constexpr,
):
    pid = tl.program_id(0)

    offsets_sorted = pid * block_size_sorted + tl.arange(0, block_size_sorted)
    mask_sorted = offsets_sorted < numel_sorted_token_ids
    tl.store(sorted_token_ids_ptr + offsets_sorted, numel, mask=mask_sorted)

    offsets_expert = pid * block_size_expert + tl.arange(0, block_size_expert)
    mask_expert = offsets_expert < numel_expert_ids
    tl.store(expert_ids_ptr + offsets_expert, -1, mask=mask_expert)

    start_idx = pid * tokens_per_thread

    off_c = (pid + 1) * num_experts

    offsets = start_idx + tl.arange(0, tokens_per_thread)
    mask = offsets < numel
    # Padding routes carry expert_id == -1; ignore out-of-range ids.
    expert_id = tl.load(topk_ids_ptr + offsets, mask=mask, other=-1)
    valid = mask & (expert_id >= 0) & (expert_id < num_experts)
    safe_expert = tl.where(valid, expert_id, 0)
    if not SUPPORT_ATOMIC_MASK:
        tl.atomic_add(tokens_cnts_ptr + off_c + safe_expert, valid.to(tl.int32))
    else:
        tl.atomic_add(tokens_cnts_ptr + off_c + safe_expert, 1, mask=valid)


@triton.jit
def moe_align_block_size_stage2_vec(
    tokens_cnts_ptr,
    num_experts: tl.constexpr,
):
    pid = tl.program_id(0)

    offset = tl.arange(0, num_experts) + 1
    token_cnt = tl.load(tokens_cnts_ptr + offset * num_experts + pid)
    cnt = tl.cumsum(token_cnt, axis=0)
    tl.store(tokens_cnts_ptr + offset * num_experts + pid, cnt)


@triton.jit
def moe_align_block_size_stage2(
    tokens_cnts_ptr,
    num_experts: tl.constexpr,
):
    pid = tl.program_id(0)

    last_cnt = 0
    for i in range(1, num_experts + 1):
        token_cnt = tl.load(tokens_cnts_ptr + i * num_experts + pid)
        last_cnt = last_cnt + token_cnt
        tl.store(tokens_cnts_ptr + i * num_experts + pid, last_cnt)


@triton.jit
def moe_align_block_size_stage3(
    total_tokens_post_pad_ptr,
    tokens_cnts_ptr,
    cumsum_ptr,
    num_experts: tl.constexpr,
    num_experts_next_power_of_2: tl.constexpr,
    block_size: tl.constexpr,
):
    off_cnt = num_experts * num_experts

    expert_offsets = tl.arange(0, num_experts_next_power_of_2)
    mask = expert_offsets < num_experts
    token_cnts = tl.load(tokens_cnts_ptr + off_cnt + expert_offsets, mask=mask, other=0)
    aligned_cnts = tl.cdiv(token_cnts, block_size) * block_size

    cumsum_values = tl.cumsum(aligned_cnts, axis=0)
    tl.store(cumsum_ptr + 1 + expert_offsets, cumsum_values, mask=mask)

    total_tokens = tl.sum(aligned_cnts, axis=0)
    tl.store(total_tokens_post_pad_ptr, total_tokens)


@triton.jit(do_not_specialize=["numel"])
def moe_align_block_size_stage4(
    topk_ids_ptr,
    sorted_token_ids_ptr,
    expert_ids_ptr,
    tokens_cnts_ptr,
    cumsum_ptr,
    num_experts: tl.constexpr,
    block_size: tl.constexpr,
    numel,
    tokens_per_thread: tl.constexpr,
    SUPPORT_ATOMIC_MASK: tl.constexpr,
):
    pid = tl.program_id(0)
    start_idx = tl.load(cumsum_ptr + pid)
    end_idx = tl.load(cumsum_ptr + pid + 1)

    for i in range(start_idx, end_idx, block_size):
        tl.store(expert_ids_ptr + i // block_size, pid)

    start_idx = pid * tokens_per_thread
    off_t = pid * num_experts

    offset = tl.arange(0, tokens_per_thread) + start_idx
    mask = offset < numel
    # Skip padding/invalid routes before touching counts, cumsum or sorted ids.
    expert_id = tl.load(topk_ids_ptr + offset, mask=mask, other=-1)
    valid = mask & (expert_id >= 0) & (expert_id < num_experts)
    safe_expert = tl.where(valid, expert_id, 0)
    if not SUPPORT_ATOMIC_MASK:
        token_idx_in_expert = tl.atomic_add(
            tokens_cnts_ptr + off_t + safe_expert, valid.to(tl.int32)
        )
    else:
        token_idx_in_expert = tl.atomic_add(
            tokens_cnts_ptr + off_t + safe_expert, 1, mask=valid
        )
    rank_post_pad = token_idx_in_expert + tl.load(
        cumsum_ptr + safe_expert, mask=valid, other=0
    )
    tl.store(sorted_token_ids_ptr + rank_post_pad, offset, mask=valid)


def _moe_align_block_size_triton_4stage(
    topk_ids: torch.Tensor,
    num_experts: int,
    block_size: int,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_pad: torch.Tensor,
    workspace=None,
    SUPPORT_ATOMIC_MASK: bool = True,
) -> None:
    """Non-TLE 4-stage pipeline.

    Shared by the generic ``moe_align_block_size_triton`` fallback and the
    vendor-facing :func:`moe_align_block_size_no_tle` entry point.
    """
    numel = topk_ids.numel()
    numel_sorted_token_ids = sorted_token_ids.numel()
    numel_expert_ids = expert_ids.numel()
    grid = (num_experts,)
    tokens_per_thread = triton.next_power_of_2(max(1, ceil_div(numel, num_experts)))
    block_size_sorted = triton.next_power_of_2(
        max(1, ceil_div(numel_sorted_token_ids, num_experts))
    )
    block_size_expert = triton.next_power_of_2(
        max(1, ceil_div(numel_expert_ids, num_experts))
    )

    # The tensor needs to be padded before calculating IDs,
    # to prevent out-of-bounds address access.
    if workspace is None:
        cumsum = torch.zeros(
            (num_experts + 1,), dtype=torch.int32, device=topk_ids.device
        )
        tokens_cnts = torch.zeros(
            (num_experts + 1, num_experts), dtype=torch.int32, device=topk_ids.device
        )
    else:
        cumsum, tokens_cnts = workspace
    num_experts_next_power_of_2 = triton.next_power_of_2(num_experts)

    moe_align_block_size_stage1[grid](
        topk_ids,
        tokens_cnts,
        num_experts,
        numel,
        tokens_per_thread,
        sorted_token_ids,
        expert_ids,
        numel_sorted_token_ids,
        numel_expert_ids,
        block_size_sorted,
        block_size_expert,
        SUPPORT_ATOMIC_MASK=SUPPORT_ATOMIC_MASK,
    )
    if num_experts == num_experts_next_power_of_2:
        moe_align_block_size_stage2_vec[grid](tokens_cnts, num_experts)
    else:
        moe_align_block_size_stage2[grid](tokens_cnts, num_experts)
    moe_align_block_size_stage3[(1,)](
        num_tokens_post_pad,
        tokens_cnts,
        cumsum,
        num_experts,
        num_experts_next_power_of_2,
        block_size,
    )
    moe_align_block_size_stage4[grid](
        topk_ids,
        sorted_token_ids,
        expert_ids,
        tokens_cnts,
        cumsum,
        num_experts,
        block_size,
        numel,
        tokens_per_thread,
        SUPPORT_ATOMIC_MASK=SUPPORT_ATOMIC_MASK,
    )


def moe_align_block_size_triton(
    topk_ids: torch.Tensor,
    num_experts: int,
    block_size: int,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_pad: torch.Tensor,
    SUPPORT_ATOMIC_MASK: bool = True,
) -> None:
    logger.debug("GEMS MOE ALIGN BLOCK SIZE")
    numel = topk_ids.numel()
    numel_sorted_token_ids = sorted_token_ids.numel()
    numel_expert_ids = expert_ids.numel()
    block_expert_tle = triton.next_power_of_2(num_experts)

    # Query the current compiler target at dispatch; older TLE versions fall back.
    is_tle_supported = getattr(tle_api, "is_tle_supported", None)
    if (
        HAS_TLE
        and topk_ids.is_cuda
        and block_expert_tle <= 1024
        and callable(is_tle_supported)
        and is_tle_supported(TLE_COMMON_FEATURES)
    ):
        block_tokens_taf, _ = _pick_tle_atomic_fused_launch_params(numel, num_experts)
        experts_per_shard = ceil_div(num_experts, TLE_CLUSTER_SIZE)
        num_tokens = topk_ids.shape[0] if topk_ids.ndim > 1 else numel

        def _run_tle_atomic_fused() -> bool:
            cumsum_tle = torch.zeros(
                (num_experts,), dtype=torch.int32, device=topk_ids.device
            )
            num_blocks = _pick_tle_atomic_fused_num_blocks(
                numel,
                num_experts,
                block_tokens_taf,
                topk_ids.device,
            )
            experts_per_prog = ceil_div(num_experts, num_blocks)
            while True:
                try:
                    moe_align_block_size_tle_atomic_fused_coop[(num_blocks,)](
                        topk_ids,
                        sorted_token_ids,
                        expert_ids,
                        num_tokens_post_pad,
                        cumsum_tle,
                        _block_mesh(num_blocks),
                        num_experts,
                        block_size,
                        numel,
                        numel_sorted_token_ids,
                        numel_expert_ids,
                        NUM_BLOCKS=num_blocks,
                        BLOCK_TOKENS=block_tokens_taf,
                        BLOCK_EXPERT=block_expert_tle,
                        EXPERTS_PER_PROG=experts_per_prog,
                        launch_cooperative_grid=True,
                    )
                    return True
                except Exception as ex:
                    msg = str(ex).lower()
                    if "no allocator was set" in msg:
                        _install_triton_default_allocator(topk_ids.device)
                        continue
                    if num_blocks <= 1 or "cooperative" not in msg:
                        logger.debug(
                            "TLE atomic fused launch failed, fallback to triton: %s",
                            ex,
                        )
                        return False
                    num_blocks = max(1, num_blocks // 2)
                    experts_per_prog = ceil_div(num_experts, num_blocks)

        if (
            num_tokens < TLE_BIG_TOKEN_THRESHOLD_TOKENS
            and _supports_tle_cluster_remote()
            and is_tle_supported(TLE_CLUSTER_FEATURES)
        ):
            try:
                moe_align_block_size_tle_cluster_fused[(1,)](
                    topk_ids,
                    sorted_token_ids,
                    expert_ids,
                    num_tokens_post_pad,
                    num_experts,
                    block_size,
                    numel,
                    numel_sorted_token_ids,
                    numel_expert_ids,
                    mesh=_block_cluster_mesh_8(),
                    CLUSTER_SIZE=TLE_CLUSTER_SIZE,
                    BLOCK_EXPERT=block_expert_tle,
                    EXPERTS_PER_SHARD=experts_per_shard,
                )
                return
            except Exception as ex:
                logger.debug(
                    "TLE cluster fused launch failed, fallback to atomic/triton: %s",
                    ex,
                )

        if _run_tle_atomic_fused():
            return

    _moe_align_block_size_triton_4stage(
        topk_ids,
        num_experts,
        block_size,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_pad,
        SUPPORT_ATOMIC_MASK=SUPPORT_ATOMIC_MASK,
    )


@triton.jit
def _moe_align_block_size_singleton_kernel(
    topk_ids_ptr,
    sorted_token_ids_ptr,
    expert_ids_ptr,
    num_tokens_post_pad_ptr,
    num_routes: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
):
    route_idx = tl.program_id(0)
    offsets = route_idx * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    values = tl.full((BLOCK_SIZE_M,), num_routes, dtype=tl.int32)
    values = tl.where(tl.arange(0, BLOCK_SIZE_M) == 0, route_idx, values)
    tl.store(sorted_token_ids_ptr + offsets, values)
    tl.store(expert_ids_ptr + route_idx, tl.load(topk_ids_ptr + route_idx))
    if route_idx == 0:
        tl.store(num_tokens_post_pad_ptr, num_routes * BLOCK_SIZE_M)


def moe_align_block_size_singleton(
    topk_ids: torch.Tensor,
    block_size: int,
) -> "tuple[torch.Tensor, torch.Tensor, torch.Tensor]":
    num_routes = topk_ids.numel()
    sorted_token_ids = torch.empty(
        (num_routes * block_size,), dtype=torch.int32, device=topk_ids.device
    )
    expert_ids = torch.empty((num_routes,), dtype=torch.int32, device=topk_ids.device)
    num_tokens_post_pad = torch.empty((1,), dtype=torch.int32, device=topk_ids.device)
    _moe_align_block_size_singleton_kernel[(num_routes,)](
        topk_ids,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_pad,
        num_routes,
        BLOCK_SIZE_M=block_size,
    )
    return sorted_token_ids, expert_ids, num_tokens_post_pad


@triton.jit
def _moe_align_block_size_small_grouped_kernel(
    topk_ids_ptr,
    sorted_token_ids_ptr,
    expert_ids_ptr,
    num_tokens_post_pad_ptr,
    NUM_EXPERTS: tl.constexpr,
    NUM_ROUTES: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_EXPERT: tl.constexpr,
    BLOCK_ROUTES: tl.constexpr,
    MAX_BLOCKS_PER_EXPERT: tl.constexpr,
):
    expert_offsets = tl.arange(0, BLOCK_EXPERT)
    expert_mask = expert_offsets < NUM_EXPERTS
    counts = tl.zeros((BLOCK_EXPERT,), dtype=tl.int32)

    for route_idx in tl.static_range(0, BLOCK_ROUTES):
        if route_idx < NUM_ROUTES:
            expert_id = tl.load(topk_ids_ptr + route_idx).to(tl.int32)
            # Padding/invalid routes do not belong to any expert.
            valid_expert = (expert_id >= 0) & (expert_id < NUM_EXPERTS)
            counts += tl.where(valid_expert & (expert_offsets == expert_id), 1, 0)

    aligned_counts = tl.cdiv(counts, BLOCK_SIZE_M) * BLOCK_SIZE_M
    starts = tl.cumsum(aligned_counts, 0) - aligned_counts
    total_tokens = tl.sum(aligned_counts, 0)
    tl.store(num_tokens_post_pad_ptr, total_tokens)

    for block_idx in tl.static_range(0, MAX_BLOCKS_PER_EXPERT):
        block_offset = block_idx * BLOCK_SIZE_M
        valid_block = expert_mask & (block_offset < aligned_counts)
        tl.store(
            expert_ids_ptr + starts // BLOCK_SIZE_M + block_idx,
            expert_offsets,
            mask=valid_block,
        )
        for lane in tl.static_range(0, BLOCK_SIZE_M):
            lane_offset = block_offset + lane
            valid_lane = expert_mask & (lane_offset < aligned_counts)
            tl.store(
                sorted_token_ids_ptr + starts + lane_offset,
                NUM_ROUTES,
                mask=valid_lane,
            )

    ranks = tl.zeros((BLOCK_EXPERT,), dtype=tl.int32)
    for route_idx in tl.static_range(0, BLOCK_ROUTES):
        if route_idx < NUM_ROUTES:
            expert_id = tl.load(topk_ids_ptr + route_idx).to(tl.int32)
            valid_expert = (expert_id >= 0) & (expert_id < NUM_EXPERTS)
            is_expert = valid_expert & (expert_offsets == expert_id)
            rank = tl.sum(tl.where(is_expert, ranks, 0), 0)
            start = tl.sum(tl.where(is_expert, starts, 0), 0)
            tl.store(
                sorted_token_ids_ptr + start + rank,
                route_idx,
                mask=valid_expert,
            )
            ranks += tl.where(is_expert, 1, 0)


def moe_align_block_size_small_grouped(
    topk_ids: torch.Tensor,
    num_experts: int,
    block_size: int,
) -> "tuple[torch.Tensor, torch.Tensor, torch.Tensor]":
    num_routes = topk_ids.numel()
    max_num_tokens_padded = num_routes * block_size
    sorted_token_ids = torch.empty(
        (max_num_tokens_padded,), dtype=torch.int32, device=topk_ids.device
    )
    expert_ids = torch.empty((num_routes,), dtype=torch.int32, device=topk_ids.device)
    num_tokens_post_pad = torch.empty((1,), dtype=torch.int32, device=topk_ids.device)
    _moe_align_block_size_small_grouped_kernel[(1,)](
        topk_ids,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_pad,
        NUM_EXPERTS=num_experts,
        NUM_ROUTES=num_routes,
        BLOCK_SIZE_M=block_size,
        BLOCK_EXPERT=triton.next_power_of_2(num_experts),
        BLOCK_ROUTES=triton.next_power_of_2(num_routes),
        MAX_BLOCKS_PER_EXPERT=triton.cdiv(num_routes, block_size),
    )
    return sorted_token_ids, expert_ids, num_tokens_post_pad


@triton.jit
def _small_route_alignment_impl(
    IDS,
    SORTED,
    EXPERTS,
    TOTAL,
    R: tl.constexpr,
    E: tl.constexpr,
    BM: tl.constexpr,
    B: tl.constexpr,
    EB: tl.constexpr,
):
    r = tl.arange(0, B)
    raw = tl.load(IDS + r, r < R, EB - 1)
    valid = (r < R) & (raw >= 0) & (raw < E)
    # Validate int64 IDs before narrowing; an invalid large ID must not wrap.
    raw = tl.where(valid, raw, EB - 1).to(tl.int32)
    counts = tl.histogram(raw, EB)
    e = tl.arange(0, EB)
    # Remove masked and invalid lanes from the sentinel histogram bin.
    counts = tl.where(e == EB - 1, counts - tl.sum((~valid).to(tl.int32), 0), counts)
    counts = tl.where(e < E, counts, 0)
    padded = tl.cdiv(counts, BM) * BM
    raw_end = tl.cumsum(counts, 0)
    pad_end = tl.cumsum(padded, 0)
    raw_start = raw_end - counts
    pad_start = pad_end - padded
    total = tl.sum(padded, 0)
    tl.store(TOTAL, total)
    # Stable expert then route order. Sentinel keys sort behind all valid routes.
    key = tl.where(valid, raw * B + r, 0x7FFFFFFF)
    key = tl.sort(key, descending=False)
    owner = tl.minimum(key // B, EB - 1)
    sorted_valid = key != 0x7FFFFFFF
    route = key % B
    position = r - tl.gather(raw_start, owner, 0)
    destination = tl.gather(pad_start, owner, 0) + position
    tl.store(SORTED + destination, route, sorted_valid)
    tl.store(EXPERTS + destination // BM, owner, sorted_valid & (position % BM == 0))
    # Padding tails are disjoint from valid destinations; no clear/scatter race.
    for j in range(BM - 1):
        p = pad_start + counts + j
        tl.store(SORTED + p, R, (e < E) & (j < padded - counts))
    return total


@triton.jit
def _moe_align_small_routes_compact(
    IDS,
    SORTED,
    EXPERTS,
    TOTAL,
    R: tl.constexpr,
    E: tl.constexpr,
    BM: tl.constexpr,
    B: tl.constexpr,
    EB: tl.constexpr,
):
    """Caller-owned compact buffers; entries beyond the valid prefix are undefined."""
    _small_route_alignment_impl(IDS, SORTED, EXPERTS, TOTAL, R, E, BM, B, EB)


@triton.jit
def _moe_align_small_routes(
    IDS,
    SORTED,
    EXPERTS,
    TOTAL,
    R: tl.constexpr,
    E: tl.constexpr,
    BM: tl.constexpr,
    B: tl.constexpr,
    EB: tl.constexpr,
    CAPACITY: tl.constexpr,
    EXPERT_CAPACITY: tl.constexpr,
):
    total = _small_route_alignment_impl(IDS, SORTED, EXPERTS, TOTAL, R, E, BM, B, EB)
    e = tl.arange(0, EB)
    # Preserve the complete allocating API, including initialized unused tails.
    # These addresses are disjoint from the valid/padded prefix above.
    for base in range(tl.cdiv(CAPACITY, 1024)):
        tail = base * 1024 + tl.arange(0, 1024)
        tl.store(SORTED + tail, R, (tail >= total) & (tail < CAPACITY))
    tl.store(EXPERTS + e, -1, (e >= total // BM) & (e < EXPERT_CAPACITY))


def moe_align_block_size_compact(topk_ids, block_size, num_experts, *, out=None):
    """Align a small MetaX routing batch without materializing unused tails.

    Accept contiguous int32/int64 IDs of shape [M,16], M=2..64, block_size=16
    and num_experts in {896,1024}. For R=M*16, A=min(R,num_experts), allocate
    16*(A+(R-A)//16) token slots, A+(R-A)//16 expert slots and one count.
    One CTA handles at most 1024 routes; this is not a large-batch algorithm.

    IDs outside [0, num_experts) are ignored; their original route positions
    are never gathered. This policy also handles -1 and large int64 IDs
    during Graph replay without a host synchronization. Return flat int32 (sorted_ids,
    block_experts, padded_count). Only the first padded_count entries of
    sorted_ids and padded_count // block_size entries of block_experts are
    defined. Padding entries in sorted_ids contain topk_ids.numel().
    Optional out buffers must be contiguous, on the input device and use
    separate storage. Their capacities are checked without reading device data.
    """
    logger.debug("GEMS MOE_ALIGN_BLOCK_SIZE_COMPACT")
    if runtime.device.vendor_name != "metax" or not topk_ids.is_cuda:
        raise NotImplementedError("Compact route alignment is qualified on MetaX")
    if (
        topk_ids.ndim != 2
        or topk_ids.shape[1] != 16
        or not 2 <= topk_ids.shape[0] <= 64
        or block_size != 16
        or num_experts not in (896, 1024)
    ):
        raise ValueError(
            "Expected 2..64 tokens, top16, block16 and 896 or 1024 experts"
        )
    if topk_ids.dtype not in (torch.int32, torch.int64) or not topk_ids.is_contiguous():
        raise ValueError("Expected contiguous int32 or int64 route IDs")

    routes = topk_ids.numel()
    active = min(routes, num_experts)
    # Tight bound: give one route to every active expert, then each extra
    # group of block_size routes can add at most one padded block.
    blocks = active + (routes - active) // block_size
    sizes = (blocks * block_size, blocks, 1)
    if out is None:
        out = tuple(
            torch.empty(size, dtype=torch.int32, device=topk_ids.device)
            for size in sizes
        )
    else:
        if len(out) != 3 or any(
            t.ndim != 1
            or t.dtype != torch.int32
            or t.device != topk_ids.device
            or not t.is_contiguous()
            or t.numel() < size
            for t, size in zip(out, sizes)
        ):
            raise ValueError(
                "Expected three sufficiently large contiguous int32 output buffers"
            )
        if len({t.untyped_storage().data_ptr() for t in (topk_ids, *out)}) != 4:
            raise ValueError("Route IDs and compact outputs must use separate storage")

    _moe_align_small_routes_compact[(1,)](
        topk_ids,
        *out,
        routes,
        num_experts,
        block_size,
        triton.next_power_of_2(routes),
        triton.next_power_of_2(num_experts),
        num_warps=4,
    )
    return out


def _small_routes_eligible(topk_ids, block_size, num_experts, expert_map, workspace):
    return (
        runtime.device.vendor_name == "metax"
        and num_experts == 1024
        and block_size == 16
        and expert_map is None
        and workspace is None
        and topk_ids.ndim == 2
        and topk_ids.shape[1] == 16
        and 2 <= topk_ids.shape[0] <= 64
        and topk_ids.dtype in (torch.int32, torch.int64)
        and topk_ids.is_cuda
        and topk_ids.is_contiguous()
    )


def _align_small_routes(topk_ids, block_size, num_experts, pad_sorted_ids):
    routes = topk_ids.numel()
    capacity = routes + num_experts * (block_size - 1)
    if pad_sorted_ids:
        capacity = triton.cdiv(capacity, block_size) * block_size
    if routes < num_experts:
        capacity = min(routes * block_size, capacity)
    sorted_ids = torch.empty(capacity, dtype=torch.int32, device=topk_ids.device)
    expert_ids = torch.empty(
        triton.cdiv(capacity, block_size), dtype=torch.int32, device=topk_ids.device
    )
    total = torch.empty(1, dtype=torch.int32, device=topk_ids.device)
    # One CTA handles at most 1024 routes using a histogram and stable sort.
    # The allocating API also initializes unused tails; compact leaves them alone.
    _moe_align_small_routes[(1,)](
        topk_ids,
        sorted_ids,
        expert_ids,
        total,
        routes,
        num_experts,
        block_size,
        triton.next_power_of_2(routes),
        triton.next_power_of_2(num_experts),
        capacity,
        expert_ids.numel(),
        num_warps=4,
        num_stages=1,
    )
    return sorted_ids, expert_ids, total


def moe_align_block_size_no_tle(
    topk_ids: torch.Tensor,
    block_size: int,
    num_experts: int,
    expert_map: Optional[torch.Tensor] = None,
    pad_sorted_ids: bool = False,
    workspace=None,
) -> "tuple[torch.Tensor, torch.Tensor, torch.Tensor]":
    """TLE-free entry point for backends whose compiler cannot legalize the
    TLE cooperative kernels (``tle.distributed_barrier``).

    Same semantics as :func:`moe_align_block_size` minus the TLE attempt, so
    vendors import this directly instead of re-implementing the non-TLE
    orchestration in their fused_moe modules.

    ``workspace`` optionally supplies zero-initialized int32 cumsum/count buffers
    of sizes E+1 and (E+1)*E, allowing callers to initialize them without Torch.

    MetaX uses one CTA for contiguous 2D int32/int64 top16 IDs with 2..64
    tokens, block_size=16, num_experts=1024, expert_map=None and workspace=None.
    The specialization ignores invalid expert IDs and initializes both full
    output buffers, including unused tails. Other configurations use the
    original four-stage implementation.
    """
    # MetaX specialization: contiguous 2D int32/int64 IDs, 2..64 tokens,
    # top16, block16, E1024, no expert_map or workspace. Invalid expert IDs
    # are ignored. Other configurations retain the four-stage path below.
    num_routes = topk_ids.numel()
    if 32 <= num_routes <= 1024 and _small_routes_eligible(
        topk_ids, block_size, num_experts, expert_map, workspace
    ):
        return _align_small_routes(topk_ids, block_size, num_experts, pad_sorted_ids)
    max_num_tokens_padded = num_routes + num_experts * (block_size - 1)
    if pad_sorted_ids:
        max_num_tokens_padded = round_up(max_num_tokens_padded, block_size)
    if num_routes < num_experts:
        # Small-batch tightening (same as vLLM): otherwise the
        # (numel + E*(block_size-1)) bound inflates the sorted/expert buffers
        # and the per-block masks of stage1/stage4.
        max_num_tokens_padded = min(num_routes * block_size, max_num_tokens_padded)
    sorted_ids = torch.empty(
        (max_num_tokens_padded,), dtype=torch.int32, device=topk_ids.device
    )
    numel_expert_ids = triton.cdiv(max_num_tokens_padded, block_size)
    expert_ids = torch.empty(
        (numel_expert_ids,), dtype=torch.int32, device=topk_ids.device
    )
    num_tokens_post_pad = torch.empty((1), dtype=torch.int32, device=topk_ids.device)

    _moe_align_block_size_triton_4stage(
        topk_ids,
        num_experts,
        block_size,
        sorted_ids,
        expert_ids,
        num_tokens_post_pad,
        workspace=workspace,
    )

    if expert_map is not None:
        expert_ids = expert_map[expert_ids]

    return sorted_ids, expert_ids, num_tokens_post_pad


@triton.jit
def _zero_invalid_route_slots_kernel(
    ids_ptr,
    out_ptr,
    numel,
    K,
    NEXP: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Zero one routed output row when its expert ID is padding/invalid."""
    route = tl.program_id(0).to(tl.int64)
    e_raw = tl.load(ids_ptr + route)
    if (e_raw < 0) | (e_raw >= NEXP):
        out_base = out_ptr + route * K
        for k0 in tl.range(0, K, BLOCK_K):
            cols = k0 + tl.arange(0, BLOCK_K)
            tl.store(out_base + cols, 0.0, mask=cols < K)


def zero_invalid_route_slots(
    topk_ids: torch.Tensor,
    out: torch.Tensor,
    num_experts: int,
    block_k: int = 1024,
) -> None:
    """Zero output slots for padding or out-of-range routed expert IDs.

    ``out`` must be contiguous with shape ``(routes, K)`` where ``routes ==
    topk_ids.numel()``. Only invalid slots are written, so routes without
    padding pay a single scalar load each. The write happens on the current
    stream and is therefore graph-capture-safe.
    """
    numel = topk_ids.numel()
    if numel == 0 or out.numel() == 0:
        return
    if (
        out.dim() != 2
        or out.size(0) != numel
        or not out.is_contiguous()
        or topk_ids.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError(
            "zero_invalid_route_slots expects contiguous (routes, K) output and "
            "int32/int64 topk_ids"
        )
    _zero_invalid_route_slots_kernel[(numel,)](
        topk_ids,
        out,
        numel,
        out.size(1),
        NEXP=num_experts,
        BLOCK_K=block_k,
    )


def moe_align_block_size(
    topk_ids: torch.Tensor,
    block_size: int,
    num_experts: int,
    expert_map: Optional[torch.Tensor] = None,
    pad_sorted_ids: bool = False,
    SUPPORT_ATOMIC_MASK: bool = True,
    *,
    ignore_invalid_experts: bool = False,
) -> "tuple[torch.Tensor, torch.Tensor, torch.Tensor]":
    """Align expert routes to block boundaries.

    By default every expert contributes to alignment. Pass
    ``ignore_invalid_experts=True`` with an expert map to omit nonlocal routes
    entirely from the active blocks. This mode supports the MetaX Top8
    workload with 256 global experts.
    """
    if ignore_invalid_experts and expert_map is not None:
        from flaggems_vllm.runtime import device

        if device.vendor_name != "metax":
            raise NotImplementedError("Local expert alignment is supported on MetaX")
        from flaggems_vllm.runtime.backend._metax.ops.moe_align_block_size import (
            align_local_experts,
        )

        return align_local_experts(
            topk_ids, block_size, num_experts, expert_map, pad_sorted_ids
        )

    max_num_tokens_padded = topk_ids.numel() + num_experts * (block_size - 1)
    if pad_sorted_ids:
        max_num_tokens_padded = round_up(max_num_tokens_padded, block_size)
    sorted_ids = torch.empty(
        (max_num_tokens_padded,), dtype=torch.int32, device=topk_ids.device
    )
    max_num_m_blocks = triton.cdiv(max_num_tokens_padded, block_size)
    expert_ids = torch.empty(
        (max_num_m_blocks,), dtype=torch.int32, device=topk_ids.device
    )
    num_tokens_post_pad = torch.empty((1), dtype=torch.int32, device=topk_ids.device)

    moe_align_block_size_triton(
        topk_ids,
        num_experts,
        block_size,
        sorted_ids,
        expert_ids,
        num_tokens_post_pad,
        SUPPORT_ATOMIC_MASK=SUPPORT_ATOMIC_MASK,
    )

    if expert_map is not None:
        expert_ids = expert_map[expert_ids]

    return sorted_ids, expert_ids, num_tokens_post_pad
