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

from collections import OrderedDict
from functools import lru_cache
from typing import List, Optional

import torch
import triton
import triton.language as tl

from flaggems_vllm import runtime
from flaggems_vllm.utils import libentry, libtuner
from flaggems_vllm.utils.libentry import LibTuner
from flaggems_vllm.utils.triton_version_utils import has_triton_tle

try:
    from triton.tools.tensor_descriptor import TensorDescriptor

    HAS_TMA_W8A8_BLOCK_FP8_BMM = True
except ImportError:
    TensorDescriptor = None
    HAS_TMA_W8A8_BLOCK_FP8_BMM = False

if has_triton_tle(3, 6, 0):
    try:
        import triton.experimental.tle.language as tle

        HAS_TLE_W8A8_BLOCK_FP8_BMM = hasattr(tle.gpu, "alloc_barriers")
    except ImportError:
        tle = None
        HAS_TLE_W8A8_BLOCK_FP8_BMM = False
else:
    tle = None
    HAS_TLE_W8A8_BLOCK_FP8_BMM = False

_ALLOCATOR_READY = False
_COMPILED_CACHE: OrderedDict = OrderedDict()
_COMPILED_CACHE_LIMIT = 512


@lru_cache(maxsize=16)
def _get_num_sms(device: torch.device) -> int:
    return torch.cuda.get_device_properties(device).multi_processor_count


def _set_triton_descriptor_allocator(device: torch.device) -> None:
    global _ALLOCATOR_READY
    if _ALLOCATOR_READY:
        return

    def alloc_fn(size: int, align: int, stream):
        _ = align
        _ = stream
        return torch.empty(size, dtype=torch.int8, device=torch.cuda.current_device())

    triton.set_allocator(alloc_fn)
    _ALLOCATOR_READY = True


def _get_tle_w8a8_block_fp8_bmm_configs():
    # TLE shared-memory tensors require power-of-two shapes, so stage counts
    # like 6 cannot compile.  Stage 8 compiles, but hits launch failures on
    # large DeepSeek-V4 Pro shapes (for example BMM K=7168), so keep the stable
    # Hopper TLE path on 4 stages for now.
    return [
        config
        for config in runtime.get_tuned_config("w8a8_block_fp8_bmm")
        if config.num_stages == 4
    ]


def _filter_tle_w8a8_block_fp8_bmm_configs(configs):
    return [config for config in configs if config.num_stages == 4]


class _TLEW8A8BlockFP8BMMTuner(LibTuner.get("default")):
    def _keep_tle_configs(self):
        configs = _filter_tle_w8a8_block_fp8_bmm_configs(self.configs)
        if not configs:
            configs = _filter_tle_w8a8_block_fp8_bmm_configs(
                self._flagtune_default_configs
            )
        if configs and len(configs) != len(self.configs):
            self._set_configs_and_strategy(configs, self.strategy)
            return True
        return False

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._keep_tle_configs()

    def apply_flagtune(self):
        changed = super().apply_flagtune()
        return self._keep_tle_configs() or changed


@triton.jit
def _get_tile(
    tile_id,
    num_m_tiles: tl.constexpr,
    num_n_tiles: tl.constexpr,
    num_tiles_per_batch: tl.constexpr,
    TILE_ORDER: tl.constexpr,
):
    # TILE_ORDER: 0 = horizontal (N fastest within batch - favours x reuse across N sweep)
    #             1 = vertical   (M fastest within batch - favours y reuse across M sweep)
    batch_id = tile_id // num_tiles_per_batch
    local_id = tile_id % num_tiles_per_batch
    if TILE_ORDER == 0:
        m_tile_id = local_id // num_n_tiles
        n_tile_id = local_id % num_n_tiles
    else:
        n_tile_id = local_id // num_m_tiles
        m_tile_id = local_id % num_m_tiles
    return batch_id, m_tile_id, n_tile_id


@triton.jit
def _tle_w8a8_block_fp8_bmm_compute_partition(
    x_smem,
    y_smem,
    empty_x,
    empty_y,
    full_x,
    full_y,
    xs_ptr,
    z_ptr,
    ys_ptr,
    xs_sB: tl.constexpr,
    xs_sM: tl.constexpr,
    xs_sKb: tl.constexpr,
    z_sB: tl.constexpr,
    z_sM: tl.constexpr,
    z_sN: tl.constexpr,
    B: tl.constexpr,
    M: tl.constexpr,
    M_aligned: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    TILE_ORDER: tl.constexpr,
    SWAP_AB: tl.constexpr,
    num_stages: tl.constexpr,
    num_sms: tl.constexpr,
):
    start_pid = tl.program_id(0)
    num_m_tiles: tl.constexpr = M_aligned // BLOCK_M
    num_n_tiles: tl.constexpr = N // BLOCK_N
    num_k_blocks: tl.constexpr = K // BLOCK_K
    num_tiles_per_batch: tl.constexpr = num_m_tiles * num_n_tiles
    num_tiles: tl.constexpr = B * num_tiles_per_batch
    xs_lane = tl.arange(0, BLOCK_M)

    for tile_id in range(start_pid, num_tiles, num_sms):
        batch_id, m_tile_id, n_tile_id = _get_tile(
            tile_id, num_m_tiles, num_n_tiles, num_tiles_per_batch, TILE_ORDER
        )
        m_start = m_tile_id * BLOCK_M
        n_start = n_tile_id * BLOCK_N
        # ys layout matches the scale grid (N/BLOCK_N, K/BLOCK_K); one scale per (n_tile, k_block).
        ys_base = (batch_id * num_n_tiles + n_tile_id) * num_k_blocks
        # xs is the caller's [B, M, num_kb] tensor (strided, possibly non-contig).
        xs_m = m_start + xs_lane
        xs_mask = xs_m < M
        xs_row_base = batch_id * xs_sB + xs_m * xs_sM

        if SWAP_AB:
            acc = tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32)
        else:
            acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

        for k_block_idx in range(0, num_k_blocks):
            index = k_block_idx % num_stages
            phase = k_block_idx // num_stages
            x_slot = x_smem.slot(index).slot(0)  # [BLOCK_M, BLOCK_K]
            y_slot = y_smem.slot(index)  # [BLOCK_N, BLOCK_K]
            tle.gpu.barrier_wait(full_x[index], phaseIdx=phase)
            tle.gpu.barrier_wait(full_y[index], phaseIdx=phase)

            x_s = tl.load(
                xs_ptr + xs_row_base + k_block_idx * xs_sKb,
                mask=xs_mask,
                other=0.0,
            )
            y_s = tl.load(ys_ptr + ys_base + k_block_idx)
            xy_s = x_s * y_s

            if SWAP_AB:
                partial = tle.gpu.wgmma(
                    y_slot,
                    x_slot,
                    out_dtype=tl.float32,
                    trans_b=True,
                )
                partial = tle.gpu.wgmma_wait(0, partial)
                acc = acc + partial * xy_s[None, :]
            else:
                partial = tle.gpu.wgmma(
                    x_slot,
                    y_slot,
                    out_dtype=tl.float32,
                    trans_b=True,
                )
                partial = tle.gpu.wgmma_wait(0, partial)
                acc = acc + partial * xy_s[:, None]

            tle.gpu.barrier_arrive(empty_x[index], phaseIdx=phase)
            tle.gpu.barrier_arrive(empty_y[index], phaseIdx=phase)

        if SWAP_AB:
            acc_out = tl.trans(acc)
        else:
            acc_out = acc
        offs_m = m_start + tl.arange(0, BLOCK_M)
        offs_n = n_start + tl.arange(0, BLOCK_N)
        z_ptrs = (
            z_ptr + batch_id * z_sB + offs_m[:, None] * z_sM + offs_n[None, :] * z_sN
        )
        z_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
        tl.store(z_ptrs, acc_out, mask=z_mask)


@triton.jit
def _tle_w8a8_block_fp8_bmm_load_partition(
    x_desc,
    y_desc,
    x_smem,
    y_smem,
    empty_x,
    empty_y,
    full_x,
    full_y,
    B: tl.constexpr,
    M: tl.constexpr,
    M_aligned: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    TILE_ORDER: tl.constexpr,
    num_stages: tl.constexpr,
    num_sms: tl.constexpr,
):
    start_pid = tl.program_id(0)
    num_m_tiles: tl.constexpr = M_aligned // BLOCK_M
    num_n_tiles: tl.constexpr = N // BLOCK_N
    num_tiles_per_batch: tl.constexpr = num_m_tiles * num_n_tiles
    num_tiles: tl.constexpr = B * num_tiles_per_batch

    for tile_id in range(start_pid, num_tiles, num_sms):
        batch_id, m_tile_id, n_tile_id = _get_tile(
            tile_id, num_m_tiles, num_n_tiles, num_tiles_per_batch, TILE_ORDER
        )
        m_start = m_tile_id * BLOCK_M
        n_start = n_tile_id * BLOCK_N
        y_row = batch_id * N + n_start

        for k_block_idx in range(0, K // BLOCK_K):
            index = k_block_idx % num_stages
            phase = k_block_idx // num_stages
            k_start = k_block_idx * BLOCK_K
            tle.gpu.barrier_wait(empty_x[index], phaseIdx=phase)
            tle.gpu.copy(
                x_desc,
                x_smem.slot(index),
                [1, BLOCK_M, BLOCK_K],
                [batch_id, m_start, k_start],
                barrier=full_x[index],
            )
            tle.gpu.barrier_wait(empty_y[index], phaseIdx=phase)
            tle.gpu.copy(
                y_desc,
                y_smem.slot(index),
                [BLOCK_N, BLOCK_K],
                [y_row, k_start],
                barrier=full_y[index],
            )


if HAS_TLE_W8A8_BLOCK_FP8_BMM:

    @libentry()
    @libtuner(
        configs=_get_tle_w8a8_block_fp8_bmm_configs(),
        key=["B", "M_aligned", "N", "K"],
        strategy=["default", "align32", "align32", "align32"],
        policy=_TLEW8A8BlockFP8BMMTuner,
        flagtune_op_name="w8a8_block_fp8_bmm",
        flagtune_expand_op_name="w8a8_block_fp8_bmm",
    )
    @triton.jit
    def w8a8_block_fp8_bmm_kernel(
        x_desc,
        y_desc,
        xs_ptr,
        z_ptr,
        ys_ptr,
        xs_sB: tl.constexpr,
        xs_sM: tl.constexpr,
        xs_sKb: tl.constexpr,
        z_sB: tl.constexpr,
        z_sM: tl.constexpr,
        z_sN: tl.constexpr,
        B: tl.constexpr,
        M: tl.constexpr,
        M_aligned: tl.constexpr,
        N: tl.constexpr,
        K: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        TILE_ORDER: tl.constexpr,
        SWAP_AB: tl.constexpr,
        X_ELEM_BYTES: tl.constexpr,
        Y_ELEM_BYTES: tl.constexpr,
        num_warps: tl.constexpr,
        num_stages: tl.constexpr,
        num_sms: tl.constexpr,
    ):
        _ = num_warps
        x_smem = tle.gpu.alloc(
            [num_stages, 1, BLOCK_M, BLOCK_K],
            dtype=x_desc.dtype,
            layout=None,
            scope=tle.gpu.smem,
        )
        y_smem = tle.gpu.alloc(
            [num_stages, BLOCK_N, BLOCK_K],
            dtype=y_desc.dtype,
            layout=None,
            scope=tle.gpu.smem,
        )
        empty_x = tle.gpu.alloc_barriers(
            num_barriers=num_stages, arrive_count=1, init=tle.gpu.READY
        )
        empty_y = tle.gpu.alloc_barriers(
            num_barriers=num_stages, arrive_count=1, init=tle.gpu.READY
        )
        full_x = tle.gpu.alloc_barriers(
            num_barriers=num_stages,
            arrive_count=1,
            expect_bytes=BLOCK_M * BLOCK_K * X_ELEM_BYTES,
        )
        full_y = tle.gpu.alloc_barriers(
            num_barriers=num_stages,
            arrive_count=1,
            expect_bytes=BLOCK_N * BLOCK_K * Y_ELEM_BYTES,
        )

        tle.gpu.warp_specialize(
            [
                (
                    _tle_w8a8_block_fp8_bmm_compute_partition,
                    (
                        x_smem,
                        y_smem,
                        empty_x,
                        empty_y,
                        full_x,
                        full_y,
                        xs_ptr,
                        z_ptr,
                        ys_ptr,
                        xs_sB,
                        xs_sM,
                        xs_sKb,
                        z_sB,
                        z_sM,
                        z_sN,
                        B,
                        M,
                        M_aligned,
                        N,
                        K,
                        BLOCK_M,
                        BLOCK_N,
                        BLOCK_K,
                        TILE_ORDER,
                        SWAP_AB,
                        num_stages,
                        num_sms,
                    ),
                ),
                (
                    _tle_w8a8_block_fp8_bmm_load_partition,
                    (
                        x_desc,
                        y_desc,
                        x_smem,
                        y_smem,
                        empty_x,
                        empty_y,
                        full_x,
                        full_y,
                        B,
                        M,
                        M_aligned,
                        N,
                        K,
                        BLOCK_M,
                        BLOCK_N,
                        BLOCK_K,
                        TILE_ORDER,
                        num_stages,
                        num_sms,
                    ),
                ),
            ],
            [1],
            [24],
        )


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("w8a8_block_fp8_bmm_splitk"),
    key=["B", "M", "N", "K", "stride_xm", "stride_yk"],
    reset_to_zero=["Z"],
    strategy=["default", "align32", "align32", "align32", "align32", "align32"],
    warmup=5,
    rep=5,
    flagtune_op_name="w8a8_block_fp8_bmm",
    flagtune_expand_op_name="w8a8_block_fp8_bmm_splitk",
)
@triton.jit
def w8a8_block_fp8_bmm_kernel_splitk(
    X,
    Y,
    XS,
    Z,
    YS,
    B: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    stride_xb: tl.constexpr,
    stride_xm: tl.constexpr,
    stride_xk: tl.constexpr,
    stride_yb: tl.constexpr,
    stride_yn: tl.constexpr,
    stride_yk: tl.constexpr,
    stride_xsb: tl.constexpr,
    stride_xsm: tl.constexpr,
    stride_xsk: tl.constexpr,
    stride_zb: tl.constexpr,
    stride_zm: tl.constexpr,
    stride_zn: tl.constexpr,
    stride_ysb: tl.constexpr,
    stride_ysn: tl.constexpr,
    stride_ysk: tl.constexpr,
    SCALE_BLOCK_N: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SPLIT_K: tl.constexpr,
):
    pid = tl.program_id(0)
    pid_k = tl.program_id(1)

    grid_m = tl.cdiv(M, BLOCK_M)
    grid_n = tl.cdiv(N, BLOCK_N)
    tiles_per_batch = grid_m * grid_n
    batch_id = pid // tiles_per_batch
    local_pid = pid % tiles_per_batch
    pid_m = local_pid // grid_n
    pid_n = local_pid % grid_n

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    total_k_iters = tl.cdiv(K, BLOCK_K)
    k_per_split = tl.cdiv(total_k_iters, SPLIT_K)
    k_start = pid_k * k_per_split
    k_end = min((pid_k + 1) * k_per_split, total_k_iters)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k_iter in range(k_start, k_end):
        offs_k = k_iter * BLOCK_K + tl.arange(0, BLOCK_K)

        x = tl.load(
            X
            + batch_id * stride_xb
            + offs_m[:, None] * stride_xm
            + offs_k[None, :] * stride_xk,
            mask=(offs_m[:, None] < M) & (offs_k[None, :] < K),
            other=0.0,
        )
        y = tl.load(
            Y
            + batch_id * stride_yb
            + offs_n[None, :] * stride_yn
            + offs_k[:, None] * stride_yk,
            mask=(offs_k[:, None] < K) & (offs_n[None, :] < N),
            other=0.0,
        )

        x_s = tl.load(
            XS + batch_id * stride_xsb + offs_m * stride_xsm + k_iter * stride_xsk,
            mask=offs_m < M,
            other=0.0,
        )
        y_s = tl.load(
            YS
            + batch_id * stride_ysb
            + (offs_n // SCALE_BLOCK_N) * stride_ysn
            + k_iter * stride_ysk,
            mask=offs_n < N,
            other=0.0,
        )
        acc += tl.dot(x, y, out_dtype=tl.float32) * x_s[:, None] * y_s[None, :]

    z_ptrs = (
        Z
        + batch_id * stride_zb
        + offs_m[:, None] * stride_zm
        + offs_n[None, :] * stride_zn
    )
    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    if Z.dtype.element_ty == tl.bfloat16:
        tl.atomic_add(z_ptrs, acc.to(tl.bfloat16), mask=mask)
    elif Z.dtype.element_ty == tl.float16:
        tl.atomic_add(z_ptrs, acc.to(tl.float16), mask=mask)
    else:
        tl.atomic_add(z_ptrs, acc.to(tl.float32), mask=mask)


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("w8a8_block_fp8_bmm_general"),
    key=["B", "M", "N", "K", "stride_xm", "stride_yk"],
    strategy=["default", "align32", "align32", "align32", "align32", "align32"],
    warmup=5,
    rep=5,
    flagtune_op_name="w8a8_block_fp8_bmm",
    flagtune_expand_op_name="w8a8_block_fp8_bmm_general",
)
@triton.jit
def w8a8_block_fp8_bmm_kernel_general(
    X,
    Y,
    XS,
    Z,
    YS,
    B: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    stride_xb: tl.constexpr,
    stride_xm: tl.constexpr,
    stride_xk: tl.constexpr,
    stride_yb: tl.constexpr,
    stride_yn: tl.constexpr,
    stride_yk: tl.constexpr,
    stride_xsb: tl.constexpr,
    stride_xsm: tl.constexpr,
    stride_xsk: tl.constexpr,
    stride_zb: tl.constexpr,
    stride_zm: tl.constexpr,
    stride_zn: tl.constexpr,
    stride_ysb: tl.constexpr,
    stride_ysn: tl.constexpr,
    stride_ysk: tl.constexpr,
    SCALE_BLOCK_N: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)

    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    tiles_per_batch = num_pid_m * num_pid_n
    batch_id = (pid // tiles_per_batch).to(tl.int64)
    local_pid = pid % tiles_per_batch
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = local_pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    local_group_pid = local_pid % num_pid_in_group
    pid_m = first_pid_m + (local_group_pid % group_size_m)
    pid_n = local_group_pid // group_size_m

    offs_m = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
    offs_n = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k_iter in range(0, tl.cdiv(K, BLOCK_K)):
        offs_k = (k_iter * BLOCK_K + tl.arange(0, BLOCK_K)).to(tl.int64)

        x = tl.load(
            X
            + batch_id * stride_xb
            + offs_m[:, None] * stride_xm
            + offs_k[None, :] * stride_xk,
            mask=(offs_m[:, None] < M) & (offs_k[None, :] < K),
            other=0.0,
        )
        y = tl.load(
            Y
            + batch_id * stride_yb
            + offs_n[None, :] * stride_yn
            + offs_k[:, None] * stride_yk,
            mask=(offs_k[:, None] < K) & (offs_n[None, :] < N),
            other=0.0,
        )

        x_s = tl.load(
            XS + batch_id * stride_xsb + offs_m * stride_xsm + k_iter * stride_xsk,
            mask=offs_m < M,
            other=0.0,
        )
        y_s = tl.load(
            YS
            + batch_id * stride_ysb
            + (offs_n // SCALE_BLOCK_N) * stride_ysn
            + k_iter * stride_ysk,
            mask=offs_n < N,
            other=0.0,
        )
        acc += tl.dot(x, y, out_dtype=tl.float32) * x_s[:, None] * y_s[None, :]

    z_ptrs = (
        Z
        + batch_id * stride_zb
        + offs_m[:, None] * stride_zm
        + offs_n[None, :] * stride_zn
    )
    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    if Z.dtype.element_ty == tl.bfloat16:
        tl.store(z_ptrs, acc.to(tl.bfloat16), mask=mask)
    elif Z.dtype.element_ty == tl.float16:
        tl.store(z_ptrs, acc.to(tl.float16), mask=mask)
    else:
        tl.store(z_ptrs, acc.to(tl.float32), mask=mask)


@libentry()
@triton.jit
def _zero_output_kernel(
    Z,
    M: tl.constexpr,
    N: tl.constexpr,
    SZB: tl.constexpr,
    SZM: tl.constexpr,
    SZN: tl.constexpr,
    NUMEL: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offsets = (tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)).to(tl.int64)
    batch = offsets // (M * N)
    row = offsets // N % M
    col = offsets % N
    tl.store(Z + batch * SZB + row * SZM + col * SZN, 0, offsets < NUMEL)


def _zero_output(z):
    # Fixed-size initialization is not a compute tuning path.
    _zero_output_kernel[(triton.cdiv(z.numel(), 1024),)](
        z, z.shape[1], z.shape[2], *z.stride(), z.numel(), BLOCK=1024
    )


@triton.jit
def _w8a8_block_fp8_bmm_tma_kernel(
    x_desc,
    y_desc,
    xs_ptr,
    ys_ptr,
    z_ptr,
    xs_sB,
    xs_sM,
    xs_sKb,
    z_sB,
    z_sM,
    B: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SWAP_AB: tl.constexpr,
    EVEN_M: tl.constexpr,
):
    # Hopper TMA WGMMA kernel for small/medium batches (M <= 128) and shapes
    # where 128x256 would underfill SMs or N is not divisible by 256.
    # For BLOCK_M < 64, swapping operands maps BLOCK_N >= 64 to WGMMA's M
    # dimension while keeping exact block-scaled FP32 accumulation.
    pid = tl.program_id(0)
    num_m: tl.constexpr = (M + BLOCK_M - 1) // BLOCK_M
    num_n: tl.constexpr = N // BLOCK_N
    tiles_per_batch: tl.constexpr = num_m * num_n
    batch_id = pid // tiles_per_batch
    local_id = pid % tiles_per_batch
    m_tile_id = local_id // num_n
    n_tile_id = local_id % num_n
    m_start = m_tile_id * BLOCK_M
    n_start = n_tile_id * BLOCK_N
    y_row = batch_id * N + n_start
    k_blocks: tl.constexpr = K // 128
    num_ys_n: tl.constexpr = N // 128
    ys_base = (batch_id * num_ys_n + (n_start // 128)) * k_blocks

    offs_m = m_start + tl.arange(0, BLOCK_M)
    xs_row = batch_id.to(tl.int64) * xs_sB + offs_m.to(tl.int64) * xs_sM

    if SWAP_AB:
        acc = tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32)
    else:
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for kb in range(0, k_blocks):
        k0 = kb * 128
        yv = y_desc.load([y_row, k0])
        xv = x_desc.load([batch_id, m_start, k0]).reshape(BLOCK_M, 128)
        # Issue WGMMA before scale loads so scale LDGs overlap with MMA latency.
        if SWAP_AB:
            partial = tl.dot(
                yv, tl.trans(xv), out_dtype=tl.float32, max_num_imprecise_acc=128
            )
        else:
            partial = tl.dot(
                xv, tl.trans(yv), out_dtype=tl.float32, max_num_imprecise_acc=128
            )
        if EVEN_M:
            x_s = tl.load(xs_ptr + xs_row + kb * xs_sKb)
        else:
            x_s = tl.load(xs_ptr + xs_row + kb * xs_sKb, mask=offs_m < M, other=0.0)
        y_s = tl.load(ys_ptr + ys_base + kb)
        if SWAP_AB:
            acc = tl.fma(partial, (x_s * y_s)[None, :], acc)
        else:
            acc = tl.fma(partial, (x_s * y_s)[:, None], acc)

    out_vals = tl.trans(acc) if SWAP_AB else acc
    offs_n = n_start + tl.arange(0, BLOCK_N)
    z_ptrs = (
        z_ptr
        + batch_id.to(tl.int64) * z_sB
        + offs_m.to(tl.int64)[:, None] * z_sM
        + offs_n[None, :]
    )
    if EVEN_M:
        tl.store(z_ptrs, out_vals.to(z_ptr.dtype.element_ty))
    else:
        tl.store(z_ptrs, out_vals.to(z_ptr.dtype.element_ty), mask=offs_m[:, None] < M)


@triton.jit
def _w8a8_block_fp8_bmm_128x256_kernel(
    x_desc,
    y_desc,
    xs_ptr,
    ys_ptr,
    z_ptr,
    xs_sB,
    xs_sM,
    xs_sKb,
    z_sB,
    z_sM,
    B: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    EVEN_M: tl.constexpr,
    USE_I64_XS: tl.constexpr,
):
    # Hopper 128x256 TMA WGMMA kernel for large batches: reuses each 128x128 X
    # tile across two 128x128 Y halves with two FP32 accumulators (num_warps=8
    # gives 255 regs/thread with 0 spills on Pro shapes, vs 168-reg cap under
    # 3-partition warp specialization). GROUP_M=4 swizzle improves L2 reuse of
    # both X and Y across concurrent CTAs.
    pid = tl.program_id(0)
    num_m: tl.constexpr = (M + 127) // 128
    num_n: tl.constexpr = N // 256
    tiles_per_batch: tl.constexpr = num_m * num_n
    batch_id = pid // tiles_per_batch
    local_id = pid % tiles_per_batch

    GROUP_M: tl.constexpr = 4
    num_pid_in_group = GROUP_M * num_n
    group_id = local_id // num_pid_in_group
    first_m = group_id * GROUP_M
    group_size_m = min(num_m - first_m, GROUP_M)
    rem = local_id % num_pid_in_group
    m_tile_id = first_m + (rem % group_size_m)
    n_tile_id = rem // group_size_m

    m_start = m_tile_id * 128
    n_start = n_tile_id * 256
    y_row = batch_id * N + n_start
    k_blocks: tl.constexpr = K // 128
    num_ys_n: tl.constexpr = N // 128
    offs_m = m_start + tl.arange(0, 128)
    if USE_I64_XS:
        xs_row = batch_id.to(tl.int64) * xs_sB + offs_m.to(tl.int64) * xs_sM
    else:
        xs_row = batch_id * xs_sB + offs_m * xs_sM
    ys_base0 = (batch_id * num_ys_n + n_tile_id * 2) * k_blocks
    ys_base1 = ys_base0 + k_blocks

    acc0 = tl.zeros((128, 128), dtype=tl.float32)
    acc1 = tl.zeros((128, 128), dtype=tl.float32)
    for kb in range(0, k_blocks):
        k0 = kb * 128
        xv = x_desc.load([batch_id, m_start, k0]).reshape(128, 128)
        y0 = tl.trans(y_desc.load([y_row, k0]))
        y1 = tl.trans(y_desc.load([y_row + 128, k0]))
        p0 = tl.dot(xv, y0, out_dtype=tl.float32, max_num_imprecise_acc=128)
        p1 = tl.dot(xv, y1, out_dtype=tl.float32, max_num_imprecise_acc=128)
        if EVEN_M:
            x_s = tl.load(xs_ptr + xs_row + kb * xs_sKb)
        else:
            x_s = tl.load(xs_ptr + xs_row + kb * xs_sKb, mask=offs_m < M, other=0.0)
        ys0 = tl.load(ys_ptr + ys_base0 + kb)
        ys1 = tl.load(ys_ptr + ys_base1 + kb)
        acc0 = tl.fma(p0, (x_s * ys0)[:, None], acc0)
        acc1 = tl.fma(p1, (x_s * ys1)[:, None], acc1)

    offs_n = tl.arange(0, 128)
    z_base = (
        z_ptr
        + batch_id.to(tl.int64) * z_sB
        + offs_m.to(tl.int64)[:, None] * z_sM
        + n_start
        + offs_n[None, :]
    )
    if EVEN_M:
        tl.store(z_base, acc0.to(z_ptr.dtype.element_ty))
        tl.store(z_base + 128, acc1.to(z_ptr.dtype.element_ty))
    else:
        m_mask = offs_m[:, None] < M
        tl.store(z_base, acc0.to(z_ptr.dtype.element_ty), mask=m_mask)
        tl.store(z_base + 128, acc1.to(z_ptr.dtype.element_ty), mask=m_mask)


def _launch_compiled_tma(
    cache_key,
    jit_fn,
    grid,
    args,
    num_warps: int,
    num_stages: int,
) -> None:
    # Bypass @libentry/@libtuner and JITFunction key recomputation (~85 us host
    # overhead) by caching the compiled kernel directly, matching the pattern
    # used in dsv41_o_proj_single_launch.py.
    compiled = _COMPILED_CACHE.get(cache_key)
    if compiled is not None:
        compiled[grid](*args)
        return

    compiled = jit_fn[grid](*args, num_warps=num_warps, num_stages=num_stages)
    if len(_COMPILED_CACHE) >= _COMPILED_CACHE_LIMIT:
        _COMPILED_CACHE.popitem(last=False)
    _COMPILED_CACHE[cache_key] = compiled


def _run_hopper_tma_bmm(
    x: torch.Tensor,
    y: torch.Tensor,
    xs: torch.Tensor,
    ys: torch.Tensor,
    z: torch.Tensor,
    B: int,
    M: int,
    N: int,
    K: int,
    x_sB: int,
    x_sM: int,
    xs_sB: int,
    xs_sM: int,
    xs_sKb: int,
    z_sB: int,
    z_sM: int,
) -> None:
    device = x.device
    _set_triton_descriptor_allocator(device)
    num_sms = _get_num_sms(device)
    num_kb = K >> 7
    min_full_ctas = (num_sms * 3) >> 2

    # Pick the 128x256 split-accumulator kernel whenever M > 128, N is a
    # multiple of 256, and the resulting grid saturates Hopper SMs.
    if M > 128 and (N & 255) == 0 and B * ((M + 127) >> 7) * (N >> 8) >= min_full_ctas:
        even_m = (M & 127) == 0
        max_xs_idx = (B - 1) * xs_sB + (M - 1) * xs_sM + (num_kb - 1) * xs_sKb
        use_i64_xs = xs_sB < 0 or xs_sM < 0 or xs_sKb < 0 or max_xs_idx >= 0x7FFFFFFF
        num_stages = 4 if num_kb >= 4 else max(2, num_kb)
        grid = (B * ((M + 127) >> 7) * (N >> 8), 1, 1)
        x_desc = TensorDescriptor(x, (B, M, K), (x_sB, x_sM, 1), [1, 128, 128])
        y_desc = TensorDescriptor(y, (B * N, K), (K, 1), [128, 128])
        cache_key = (
            1,
            device.index,
            z.dtype,
            xs.data_ptr() & 15 == 0,
            ys.data_ptr() & 15 == 0,
            z.data_ptr() & 15 == 0,
            xs_sB,
            xs_sM,
            xs_sKb,
            z_sB,
            z_sM,
            B,
            M,
            N,
            K,
            even_m,
            use_i64_xs,
            num_stages,
        )
        args = (
            x_desc,
            y_desc,
            xs,
            ys,
            z,
            xs_sB,
            xs_sM,
            xs_sKb,
            z_sB,
            z_sM,
            B,
            M,
            N,
            K,
            even_m,
            use_i64_xs,
        )
        _launch_compiled_tma(
            cache_key,
            _w8a8_block_fp8_bmm_128x256_kernel,
            grid,
            args,
            num_warps=8,
            num_stages=num_stages,
        )
        return

    block_m = max(16, min(128, 1 << (M - 1).bit_length()))
    num_m_tiles = (M + block_m - 1) // block_m
    if B * num_m_tiles * (N >> 7) < min_full_ctas or (
        M <= 16 and B * num_m_tiles * (N >> 6) <= (num_sms << 1)
    ):
        block_n = 64
    else:
        block_n = 128
    swap_ab = 1 if block_m < 64 else 0
    even_m = (M % block_m) == 0
    num_warps = 8 if block_m == 128 else 4
    num_stages = 6 if num_kb >= 6 else max(2, num_kb)

    grid = (B * num_m_tiles * (N // block_n), 1, 1)
    x_desc = TensorDescriptor(x, (B, M, K), (x_sB, x_sM, 1), [1, block_m, 128])
    y_desc = TensorDescriptor(y, (B * N, K), (K, 1), [block_n, 128])
    cache_key = (
        0,
        device.index,
        z.dtype,
        xs.data_ptr() & 15 == 0,
        ys.data_ptr() & 15 == 0,
        z.data_ptr() & 15 == 0,
        xs_sB,
        xs_sM,
        xs_sKb,
        z_sB,
        z_sM,
        B,
        M,
        N,
        K,
        block_m,
        block_n,
        swap_ab,
        even_m,
        num_warps,
        num_stages,
    )
    args = (
        x_desc,
        y_desc,
        xs,
        ys,
        z,
        xs_sB,
        xs_sM,
        xs_sKb,
        z_sB,
        z_sM,
        B,
        M,
        N,
        K,
        block_m,
        block_n,
        swap_ab,
        even_m,
    )
    _launch_compiled_tma(
        cache_key,
        _w8a8_block_fp8_bmm_tma_kernel,
        grid,
        args,
        num_warps=num_warps,
        num_stages=num_stages,
    )


def _w8a8_block_fp8_bmm_bhr(
    x: torch.Tensor,
    y: torch.Tensor,
    xs: torch.Tensor,
    ys: torch.Tensor,
    out: torch.Tensor,
    output_dtype: torch.dtype,
) -> torch.Tensor:
    """Fast Hopper entry point for ``fp8_einsum`` avoiding ``permute`` views."""
    M, B, K = x.shape
    N = y.shape[1]
    if K == 0:
        _zero_output(out.permute(1, 0, 2))
        return out

    x_sM, x_sB, _ = x.stride()
    if (
        HAS_TMA_W8A8_BLOCK_FP8_BMM
        and not (B == 1 and M < 300 and N < 2112 and K >= 4096)
        and y.is_contiguous()
        and ys.is_contiguous()
        and (x.data_ptr() & 15) == 0
        and (y.data_ptr() & 15) == 0
        and x_sB > 0
        and x_sM > 0
        and (x_sB & 15) == 0
        and (x_sM & 15) == 0
    ):
        xs_sM, xs_sB, xs_sKb = xs.stride()
        z_sM, z_sB, _ = out.stride()
        _run_hopper_tma_bmm(
            x,
            y,
            xs,
            ys,
            out,
            B,
            M,
            N,
            K,
            x_sB,
            x_sM,
            xs_sB,
            xs_sM,
            xs_sKb,
            z_sB,
            z_sM,
        )
        return out

    return w8a8_block_fp8_bmm(
        x.permute(1, 0, 2),
        y,
        xs.permute(1, 0, 2),
        ys,
        block_size=[128, 128],
        z=out.permute(1, 0, 2),
        output_dtype=output_dtype,
    )


def w8a8_block_fp8_bmm(
    x: torch.Tensor,
    y: torch.Tensor,
    xs: torch.Tensor,
    ys: torch.Tensor,
    block_size: List[int] = [128, 128],
    z: Optional[torch.Tensor] = None,
    output_dtype: torch.dtype = torch.bfloat16,
):
    # x: [B, M, K]  fp8
    # y: [B, N, K]  fp8
    # xs: [B, M, K // block_k]      f32
    # ys: [B, N // block_n, K // block_k]  f32
    # z:  [B, M, N]  out_dtype
    assert len(block_size) == 2
    BLOCK_N, BLOCK_K = block_size
    assert (
        BLOCK_N == 128 and BLOCK_K == 128
    ), "this kernel assumes 128x128 block-wise FP8 scales"

    assert x.ndim == 3 and y.ndim == 3 and xs.ndim == 3 and ys.ndim == 3
    assert x.shape[0] == y.shape[0] == xs.shape[0] == ys.shape[0]
    assert x.shape[-1] == y.shape[-1]
    assert x.shape[:-1] == xs.shape[:-1]
    assert x.stride(-1) == 1 and y.stride(-1) == 1

    device = x.device
    B, M, K = x.shape
    _, N, _ = y.shape
    assert K % BLOCK_K == 0 and N % BLOCK_N == 0

    if z is None:
        z = torch.empty((B, M, N), device=device, dtype=output_dtype)
    else:
        assert z.shape == (B, M, N) and z.device == device and z.dtype == output_dtype
        assert z.stride(-1) == 1

    if z.numel() == 0:
        return z
    if K == 0:
        _zero_output(z)
        return z

    if B == 1 and M < 300 and N < 2112 and K >= 4096:
        _zero_output(z)
        splitk_grid = lambda META: (
            B * triton.cdiv(M, META["BLOCK_M"]) * triton.cdiv(N, META["BLOCK_N"]),
            META["SPLIT_K"],
        )
        w8a8_block_fp8_bmm_kernel_splitk[splitk_grid](
            x,
            y,
            xs,
            z,
            ys,
            B=B,
            M=M,
            N=N,
            K=K,
            stride_xb=x.stride(0),
            stride_xm=x.stride(1),
            stride_xk=x.stride(2),
            stride_yb=y.stride(0),
            stride_yn=y.stride(1),
            stride_yk=y.stride(2),
            stride_xsb=xs.stride(0),
            stride_xsm=xs.stride(1),
            stride_xsk=xs.stride(2),
            stride_zb=z.stride(0),
            stride_zm=z.stride(1),
            stride_zn=z.stride(2),
            stride_ysb=ys.stride(0),
            stride_ysn=ys.stride(1),
            stride_ysk=ys.stride(2),
            SCALE_BLOCK_N=BLOCK_N,
        )
        return z

    x_sB, x_sM, _ = x.stride()
    use_tma = (
        HAS_TMA_W8A8_BLOCK_FP8_BMM
        and y.is_contiguous()
        and ys.is_contiguous()
        and (x.data_ptr() & 15) == 0
        and (y.data_ptr() & 15) == 0
        and x_sB > 0
        and x_sM > 0
        and (x_sB & 15) == 0
        and (x_sM & 15) == 0
    )
    if use_tma:
        xs_sB, xs_sM, xs_sKb = xs.stride()
        z_sB, z_sM, _ = z.stride()
        _run_hopper_tma_bmm(
            x,
            y,
            xs,
            ys,
            z,
            B,
            M,
            N,
            K,
            x_sB,
            x_sM,
            xs_sB,
            xs_sM,
            xs_sKb,
            z_sB,
            z_sM,
        )
        return z

    general_grid = lambda META: (
        B * triton.cdiv(M, META["BLOCK_M"]) * triton.cdiv(N, META["BLOCK_N"]),
    )
    w8a8_block_fp8_bmm_kernel_general[general_grid](
        x,
        y,
        xs,
        z,
        ys,
        B=B,
        M=M,
        N=N,
        K=K,
        stride_xb=x.stride(0),
        stride_xm=x.stride(1),
        stride_xk=x.stride(2),
        stride_yb=y.stride(0),
        stride_yn=y.stride(1),
        stride_yk=y.stride(2),
        stride_xsb=xs.stride(0),
        stride_xsm=xs.stride(1),
        stride_xsk=xs.stride(2),
        stride_zb=z.stride(0),
        stride_zm=z.stride(1),
        stride_zn=z.stride(2),
        stride_ysb=ys.stride(0),
        stride_ysn=ys.stride(1),
        stride_ysk=ys.stride(2),
        SCALE_BLOCK_N=BLOCK_N,
    )
    return z
