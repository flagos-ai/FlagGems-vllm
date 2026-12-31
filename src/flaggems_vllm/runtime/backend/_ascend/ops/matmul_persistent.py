# Copyright 2026 FlagOS Contributors
# Copyright contributors to the vLLM project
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

"""Batch-invariant FP16/BF16 matmul for Ascend with optimizations and optional TLE."""

import logging
import math
import sys

import torch
import triton
import triton.language as tl

from flaggems_vllm.utils.shape_utils import broadcast
from flaggems_vllm.utils.triton_version_utils import has_triton_tle_attrs

logger = logging.getLogger(__name__)

try:
    import triton.experimental.tle.language as tle
except ImportError:
    try:
        import triton.experimental.tle as tle
    except ImportError:
        tle = None


def _has_tle_attr(name):
    try:
        if has_triton_tle_attrs((name,)):
            return True
    except Exception:
        pass
    if tle is None:
        return False
    obj = tle
    for part in name.split("."):
        obj = getattr(obj, part, None)
        if obj is None:
            return False
    return True


def _primitive_status(name):
    if not _has_tle_attr(name):
        return dict(
            available=False,
            frontend_available=False,
            backend_supported=None,
            reason="frontend attribute missing",
        )
    # Prefer querying the Ascend backend whitelist directly so that builds with
    # an unset FLAGTREE_BACKEND do not misroute is_tle_supported() to nvidia.
    tle_root = sys.modules.get("triton.experimental.tle") or tle
    supported_fn = getattr(tle_root, "supported_primitives", None)
    if callable(supported_fn):
        try:
            ascend_supported = supported_fn("ascend")
        except Exception as exc:
            return dict(
                available=False,
                frontend_available=True,
                backend_supported=None,
                reason=f"ascend whitelist query failed: {exc}",
            )
        if ascend_supported:
            supported = name in ascend_supported
            return dict(
                available=supported,
                frontend_available=True,
                backend_supported=supported,
                reason=(
                    "ascend tle_supported whitelist"
                    if supported
                    else "rejected by ascend tle_supported whitelist"
                ),
            )
    check = getattr(tle_root, "is_tle_supported", None)
    if callable(check):
        try:
            from triton import _flagtree_backend

            backend_name = getattr(_flagtree_backend, "FLAGTREE_BACKEND", "")
        except Exception:
            backend_name = ""
        if backend_name == "ascend":
            try:
                supported = bool(check((name,)))
            except Exception as exc:
                return dict(
                    available=False,
                    frontend_available=True,
                    backend_supported=None,
                    reason=f"is_tle_supported failed: {exc}",
                )
            return dict(
                available=supported,
                frontend_available=True,
                backend_supported=supported,
                reason=(
                    "is_tle_supported(ascend)"
                    if supported
                    else "rejected by is_tle_supported(ascend)"
                ),
            )
    # Older FlagTree 3.5 builds expose the frontend without a backend query API.
    return dict(
        available=True,
        frontend_available=True,
        backend_supported=None,
        reason="frontend available (no backend whitelist API)",
    )


def _tle_capabilities():
    """Return frontend and Ascend backend support status for relevant TLE ops."""
    names = (
        "load",
        "dsa.pipeline",
        "dsa.parallel",
        "dsa.hint",
        "dsa.alloc",
        "dsa.copy",
        "dsa.to_tensor",
        "dsa.to_buffer",
        "dsa.tile_cube_launch",
        "dsa.tile_cube_wait",
        "raw.call",
        "dsa.ascend.raw",
    )
    return {name: _primitive_status(name) for name in names}


_USE_TLE_LOAD = _primitive_status("load")["available"]
_USE_TLE_PIPELINE = _primitive_status("dsa.pipeline")["available"]


_ASCEND_AFFINE_BATCH_RANK = 4
_ASCEND_AFFINE_BLOCK_M = 64
_ASCEND_AFFINE_BLOCK_N = 32
_ASCEND_AFFINE_BLOCK_K = 128
_ASCEND_PACK_ROWS = 8
_ASCEND_PACK_COLUMNS = 32
_ASCEND_OPT_PACK_ROWS = 32
_ASCEND_OPT_PACK_COLUMNS = 64
_ASCEND_PERSISTENT_GROUP_M = 4
_ASCEND_DEFAULT_NUM_AICORE = 20
_ASCEND_NUM_AICORE_CACHE = {}


def _get_num_aicore(device):
    """Query physical Cube core count once per NPU device."""
    key = str(device)
    if key in _ASCEND_NUM_AICORE_CACHE:
        return _ASCEND_NUM_AICORE_CACHE[key]
    num_aic = None
    dev_idx = None
    try:
        dev_idx = (
            device.index if device.index is not None else torch.npu.current_device()
        )
        driver = triton.runtime.driver.active
        props = driver.utils.get_device_properties(dev_idx)
        for prop_key in ("num_aicore", "num_cube_cores", "aicore_num"):
            val = (
                props.get(prop_key)
                if isinstance(props, dict)
                else getattr(props, prop_key, None)
            )
            if isinstance(val, int) and val > 0:
                num_aic = val
                break
    except Exception:
        pass
    if num_aic is None and dev_idx is not None:
        try:
            with torch.npu.device(dev_idx):
                limit = torch.npu.get_device_limit(dev_idx)
            val = limit.get("cube_core_num") if isinstance(limit, dict) else None
            if isinstance(val, int) and val > 0:
                num_aic = val
        except Exception:
            pass
    if num_aic is None:
        num_aic = _ASCEND_DEFAULT_NUM_AICORE
    _ASCEND_NUM_AICORE_CACHE[key] = num_aic
    return num_aic


@triton.jit
def _load_block(block, LOAD_MODE: tl.constexpr):
    if LOAD_MODE == 1:
        return tle.load(block, boundary_check=(0, 1), padding_option="zero")
    if LOAD_MODE == 2:
        return tle.load(
            block, boundary_check=(0, 1), padding_option="zero", is_async=True
        )
    return tl.load(block, boundary_check=(0, 1), padding_option="zero")


@triton.jit
def _ascend_dot_step(
    acc,
    ki,
    a_ptr,
    b_ptr,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    start_m,
    start_n,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    A_ROW_MAJOR: tl.constexpr,
    B_ROW_MAJOR: tl.constexpr,
    LOAD_MODE: tl.constexpr,
):
    # Bound the source rectangle before copying it. With a mask on an array
    # of pointers, Ascend's lowering can copy a full K tile and crop afterward.
    a_order: tl.constexpr = (1, 0) if A_ROW_MAJOR else (0, 1)
    b_order: tl.constexpr = (1, 0) if B_ROW_MAJOR else (0, 1)
    start_k = ki * BK
    a_block = tl.make_block_ptr(
        base=a_ptr,
        shape=(M, K),
        strides=(stride_am, stride_ak),
        offsets=(start_m, start_k),
        block_shape=(BM, BK),
        order=a_order,
    )
    b_block = tl.make_block_ptr(
        base=b_ptr,
        shape=(K, N),
        strides=(stride_bk, stride_bn),
        offsets=(start_k, start_n),
        block_shape=(BK, BN),
        order=b_order,
    )
    a = _load_block(a_block, LOAD_MODE)
    b = _load_block(b_block, LOAD_MODE)
    return tl.dot(a, b, acc)


@triton.jit
def _compute_and_store_tile(
    batch,
    start_m,
    start_n,
    a_ptr,
    b_ptr,
    c_ptr,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    stride_am: tl.constexpr,
    stride_ak: tl.constexpr,
    stride_bk: tl.constexpr,
    stride_bn: tl.constexpr,
    stride_cb: tl.constexpr,
    stride_cm: tl.constexpr,
    stride_cn: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    A_ROW_MAJOR: tl.constexpr,
    B_ROW_MAJOR: tl.constexpr,
    D0: tl.constexpr,
    D1: tl.constexpr,
    D2: tl.constexpr,
    D3: tl.constexpr,
    A0: tl.constexpr,
    A1: tl.constexpr,
    A2: tl.constexpr,
    A3: tl.constexpr,
    B0: tl.constexpr,
    B1: tl.constexpr,
    B2: tl.constexpr,
    B3: tl.constexpr,
    LOAD_MODE: tl.constexpr,
    PIPE_STAGES: tl.constexpr,
):
    q3 = batch % D3
    q2 = (batch // D3) % D2
    q1 = (batch // (D3 * D2)) % D1
    q0 = batch // (D3 * D2 * D1)
    a_base = a_ptr + q0 * A0 + q1 * A1 + q2 * A2 + q3 * A3
    b_base = b_ptr + q0 * B0 + q1 * B1 + q2 * B2 + q3 * B3
    acc = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    if PIPE_STAGES > 0:
        for ki in tle.dsa.pipeline(
            0, tl.cdiv(K, BLOCK_SIZE_K), 1, num_stages=PIPE_STAGES
        ):
            acc = _ascend_dot_step(
                acc,
                ki,
                a_base,
                b_base,
                M,
                N,
                K,
                stride_am,
                stride_ak,
                stride_bk,
                stride_bn,
                start_m,
                start_n,
                BLOCK_SIZE_M,
                BLOCK_SIZE_N,
                BLOCK_SIZE_K,
                A_ROW_MAJOR,
                B_ROW_MAJOR,
                LOAD_MODE,
            )
    else:
        for ki in range(tl.cdiv(K, BLOCK_SIZE_K)):
            acc = _ascend_dot_step(
                acc,
                ki,
                a_base,
                b_base,
                M,
                N,
                K,
                stride_am,
                stride_ak,
                stride_bk,
                stride_bn,
                start_m,
                start_n,
                BLOCK_SIZE_M,
                BLOCK_SIZE_N,
                BLOCK_SIZE_K,
                A_ROW_MAJOR,
                B_ROW_MAJOR,
                LOAD_MODE,
            )
    output = tl.make_block_ptr(
        base=c_ptr + batch * stride_cb,
        shape=(M, N),
        strides=(stride_cm, stride_cn),
        offsets=(start_m, start_n),
        block_shape=(BLOCK_SIZE_M, BLOCK_SIZE_N),
        order=(1, 0),
    )
    tl.store(output, acc.to(c_ptr.dtype.element_ty), boundary_check=(0, 1))


@triton.jit
def _ascend_affine_bmm_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    B: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    stride_ab: tl.constexpr,
    stride_am: tl.constexpr,
    stride_ak: tl.constexpr,
    stride_bb: tl.constexpr,
    stride_bk: tl.constexpr,
    stride_bn: tl.constexpr,
    stride_cb: tl.constexpr,
    stride_cm: tl.constexpr,
    stride_cn: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    A_LARGE: tl.constexpr,
    B_LARGE: tl.constexpr,
    C_LARGE: tl.constexpr,
    IS_ASCEND: tl.constexpr,
    A_ROW_MAJOR: tl.constexpr,
    B_ROW_MAJOR: tl.constexpr,
    D0: tl.constexpr,
    D1: tl.constexpr,
    D2: tl.constexpr,
    D3: tl.constexpr,
    A0: tl.constexpr,
    A1: tl.constexpr,
    A2: tl.constexpr,
    A3: tl.constexpr,
    B0: tl.constexpr,
    B1: tl.constexpr,
    B2: tl.constexpr,
    B3: tl.constexpr,
    LOAD_MODE: tl.constexpr,
    PIPE_STAGES: tl.constexpr,
):
    batch = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1)
    tiles_n = tl.cdiv(N, BLOCK_SIZE_N)
    start_m = (tile // tiles_n) * BLOCK_SIZE_M
    start_n = (tile % tiles_n) * BLOCK_SIZE_N
    _compute_and_store_tile(
        batch,
        start_m,
        start_n,
        a_ptr,
        b_ptr,
        c_ptr,
        M,
        N,
        K,
        stride_am,
        stride_ak,
        stride_bk,
        stride_bn,
        stride_cb,
        stride_cm,
        stride_cn,
        BLOCK_SIZE_M,
        BLOCK_SIZE_N,
        BLOCK_SIZE_K,
        A_ROW_MAJOR,
        B_ROW_MAJOR,
        D0,
        D1,
        D2,
        D3,
        A0,
        A1,
        A2,
        A3,
        B0,
        B1,
        B2,
        B3,
        LOAD_MODE,
        PIPE_STAGES,
    )


@triton.jit
def _ascend_affine_bmm_persistent_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    B: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    stride_ab: tl.constexpr,
    stride_am: tl.constexpr,
    stride_ak: tl.constexpr,
    stride_bb: tl.constexpr,
    stride_bk: tl.constexpr,
    stride_bn: tl.constexpr,
    stride_cb: tl.constexpr,
    stride_cm: tl.constexpr,
    stride_cn: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    A_LARGE: tl.constexpr,
    B_LARGE: tl.constexpr,
    C_LARGE: tl.constexpr,
    IS_ASCEND: tl.constexpr,
    A_ROW_MAJOR: tl.constexpr,
    B_ROW_MAJOR: tl.constexpr,
    D0: tl.constexpr,
    D1: tl.constexpr,
    D2: tl.constexpr,
    D3: tl.constexpr,
    A0: tl.constexpr,
    A1: tl.constexpr,
    A2: tl.constexpr,
    A3: tl.constexpr,
    B0: tl.constexpr,
    B1: tl.constexpr,
    B2: tl.constexpr,
    B3: tl.constexpr,
    LOAD_MODE: tl.constexpr,
    PIPE_STAGES: tl.constexpr,
):
    """Persistent multi-wave Cube kernel with 2D Group-M L2 swizzle."""
    pid = tl.program_id(0)
    num_pids = tl.num_programs(0)
    tiles_m = tl.cdiv(M, BLOCK_SIZE_M)
    tiles_n = tl.cdiv(N, BLOCK_SIZE_N)
    tiles_per_batch = tiles_m * tiles_n
    total_tiles = B * tiles_per_batch
    num_pid_in_group = GROUP_M * tiles_n
    for tile_idx in range(pid, total_tiles, num_pids):
        batch = (tile_idx // tiles_per_batch).to(tl.int64)
        local_tile = tile_idx % tiles_per_batch
        group_id = local_tile // num_pid_in_group
        first_pid_m = group_id * GROUP_M
        group_size_m = tl.minimum(tiles_m - first_pid_m, GROUP_M)
        in_group = local_tile % num_pid_in_group
        pid_m = first_pid_m + (in_group % group_size_m)
        pid_n = in_group // group_size_m
        start_m = pid_m * BLOCK_SIZE_M
        start_n = pid_n * BLOCK_SIZE_N
        _compute_and_store_tile(
            batch,
            start_m,
            start_n,
            a_ptr,
            b_ptr,
            c_ptr,
            M,
            N,
            K,
            stride_am,
            stride_ak,
            stride_bk,
            stride_bn,
            stride_cb,
            stride_cm,
            stride_cn,
            BLOCK_SIZE_M,
            BLOCK_SIZE_N,
            BLOCK_SIZE_K,
            A_ROW_MAJOR,
            B_ROW_MAJOR,
            D0,
            D1,
            D2,
            D3,
            A0,
            A1,
            A2,
            A3,
            B0,
            B1,
            B2,
            B3,
            LOAD_MODE,
            PIPE_STAGES,
        )


@triton.jit
def _pack_one_tile(
    program,
    source,
    destination,
    M: tl.constexpr,
    N: tl.constexpr,
    STRIDE_M: tl.constexpr,
    STEP: tl.constexpr,
    D0: tl.constexpr,
    D1: tl.constexpr,
    D2: tl.constexpr,
    D3: tl.constexpr,
    S0: tl.constexpr,
    S1: tl.constexpr,
    S2: tl.constexpr,
    S3: tl.constexpr,
    LOAD_MODE: tl.constexpr,
    ROWS: tl.constexpr,
    COLS: tl.constexpr,
):
    col_tiles = tl.cdiv(N, COLS)
    tiles = tl.cdiv(M, ROWS) * col_tiles
    batch = program // tiles
    tile = program % tiles
    row = (tile // col_tiles) * ROWS
    column = (tile % col_tiles) * COLS
    q3 = batch % D3
    q2 = (batch // D3) % D2
    q1 = (batch // (D3 * D2)) % D1
    q0 = batch // (D3 * D2 * D1)
    base = q0 * S0 + q1 * S1 + q2 * S2 + q3 * S3
    src = tl.make_block_ptr(
        base=source + base,
        shape=(M, (N - 1) * STEP + 1),
        strides=(STRIDE_M, 1),
        offsets=(row.to(tl.int32), (column * STEP).to(tl.int32)),
        block_shape=(ROWS, COLS * STEP),
        order=(1, 0),
    )
    values = _load_block(src, LOAD_MODE)
    if STEP == 2:
        values, _ = tl.split(tl.reshape(values, (ROWS, COLS, 2)))
    dst = tl.make_block_ptr(
        base=destination + batch * M * N,
        shape=(M, N),
        strides=(N, 1),
        offsets=(row.to(tl.int32), column.to(tl.int32)),
        block_shape=(ROWS, COLS),
        order=(1, 0),
    )
    tl.store(dst, values, boundary_check=(0, 1))


@triton.jit
def _ascend_pack_matrix_rows(
    source,
    destination,
    M: tl.constexpr,
    N: tl.constexpr,
    STRIDE_M: tl.constexpr,
    STEP: tl.constexpr,
    D0: tl.constexpr,
    D1: tl.constexpr,
    D2: tl.constexpr,
    D3: tl.constexpr,
    S0: tl.constexpr,
    S1: tl.constexpr,
    S2: tl.constexpr,
    S3: tl.constexpr,
    LOAD_MODE: tl.constexpr,
    ROWS: tl.constexpr,
    COLS: tl.constexpr,
):
    program = tl.program_id(0).to(tl.int64)
    _pack_one_tile(
        program,
        source,
        destination,
        M,
        N,
        STRIDE_M,
        STEP,
        D0,
        D1,
        D2,
        D3,
        S0,
        S1,
        S2,
        S3,
        LOAD_MODE,
        ROWS,
        COLS,
    )


@triton.jit
def _ascend_pack_pair_rows(
    src_a,
    dst_a,
    MA: tl.constexpr,
    NA: tl.constexpr,
    STRIDE_MA: tl.constexpr,
    STEP_A: tl.constexpr,
    DA0: tl.constexpr,
    DA1: tl.constexpr,
    DA2: tl.constexpr,
    DA3: tl.constexpr,
    SA0: tl.constexpr,
    SA1: tl.constexpr,
    SA2: tl.constexpr,
    SA3: tl.constexpr,
    ROWS_A: tl.constexpr,
    COLS_A: tl.constexpr,
    PROGS_A: tl.constexpr,
    src_b,
    dst_b,
    MB: tl.constexpr,
    NB: tl.constexpr,
    STRIDE_MB: tl.constexpr,
    STEP_B: tl.constexpr,
    DB0: tl.constexpr,
    DB1: tl.constexpr,
    DB2: tl.constexpr,
    DB3: tl.constexpr,
    SB0: tl.constexpr,
    SB1: tl.constexpr,
    SB2: tl.constexpr,
    SB3: tl.constexpr,
    ROWS_B: tl.constexpr,
    COLS_B: tl.constexpr,
    LOAD_MODE: tl.constexpr,
):
    """Fuse packing of A and B into a single parallel AIV launch."""
    program = tl.program_id(0).to(tl.int64)
    if program < PROGS_A:
        _pack_one_tile(
            program,
            src_a,
            dst_a,
            MA,
            NA,
            STRIDE_MA,
            STEP_A,
            DA0,
            DA1,
            DA2,
            DA3,
            SA0,
            SA1,
            SA2,
            SA3,
            LOAD_MODE,
            ROWS_A,
            COLS_A,
        )
    else:
        _pack_one_tile(
            program - PROGS_A,
            src_b,
            dst_b,
            MB,
            NB,
            STRIDE_MB,
            STEP_B,
            DB0,
            DB1,
            DB2,
            DB3,
            SB0,
            SB1,
            SB2,
            SB3,
            LOAD_MODE,
            ROWS_B,
            COLS_B,
        )


def _ascend_select_tile(
    m,
    n,
    k,
    batches=1,
    adaptive_tile=False,
    allow_bm128=False,
    num_aic=_ASCEND_DEFAULT_NUM_AICORE,
):
    """Select batch-invariant (BM, BN, BK) tile geometry.

    BK depends solely on K; BN depends solely on N. BM upgrades to 128 when
    BN==128, BM=64 spills past one AIC wave, BM=128 still fills at least 60% of
    available AIC cores, and M avoids heavy tail padding (M % 128 == 0 or
    M >= 512).
    """
    bk = min(_ASCEND_AFFINE_BLOCK_K, triton.next_power_of_2(max(16, k)))
    if not adaptive_tile:
        return _ASCEND_AFFINE_BLOCK_M, _ASCEND_AFFINE_BLOCK_N, bk
    if n <= 32:
        bn = 32
    elif n <= 64:
        bn = 64
    else:
        bn = 128
    bm = _ASCEND_AFFINE_BLOCK_M
    if allow_bm128 and bn == 128 and (m % 128 == 0 or m >= 512):
        tiles_64 = batches * triton.cdiv(m, 64) * triton.cdiv(n, bn)
        tiles_128 = batches * triton.cdiv(m, 128) * triton.cdiv(n, bn)
        if tiles_64 > num_aic and tiles_128 * 5 >= num_aic * 3:
            bm = 128
    return bm, bn, bk


def _ascend_matmul_config(
    a,
    b,
    m,
    n,
    k,
    batches=1,
    adaptive_tile=False,
    allow_bm128=False,
    num_aic=_ASCEND_DEFAULT_NUM_AICORE,
):
    bm, bn, bk = _ascend_select_tile(
        m,
        n,
        k,
        batches=batches,
        adaptive_tile=adaptive_tile,
        allow_bm128=allow_bm128,
        num_aic=num_aic,
    )
    return dict(
        BLOCK_SIZE_M=bm,
        BLOCK_SIZE_N=bn,
        BLOCK_SIZE_K=bk,
        # This FlagTree frontend expects scalar constexpr arguments across JIT calls.
        IS_ASCEND=True,
        A_ROW_MAJOR=a.stride(-1) <= a.stride(-2),
        B_ROW_MAJOR=b.stride(-1) <= b.stride(-2),
    )


def _pipe_launch(pipeline_stages: int, multi_k: bool) -> dict:
    """Separate loop-level TLE pipeline stages from launch-level num_stages."""
    effective_stages = pipeline_stages if multi_k else 0
    if effective_stages > 0:
        # Avoid mixing loop-level tt.num_stages with launch-level num_stages=3.
        return dict(PIPE_STAGES=effective_stages, num_warps=8)
    return dict(PIPE_STAGES=0, num_stages=3, num_warps=8)


def _ascend_dense(shape, strides):
    expected = 1
    for size, step in zip(reversed(shape), reversed(strides)):
        if size != 1 and step != expected:
            return False
        expected *= size
    return True


def _ascend_inner_contiguous(tensor):
    """True when rows are contiguous (stride(-1)==1) and non-overlapping.

    Covers row-padded, column-sliced, and arbitrary-batch-stride views without
    needing a Vector pack pass; MTE2 handles 2D row pitch natively via
    make_block_ptr.
    """
    m, n = tensor.shape[-2], tensor.shape[-1]
    sm, sn = tensor.stride(-2), tensor.stride(-1)
    if sn != 1:
        return False
    return m == 1 or sm >= n


def _ascend_canonical_view(tensor):
    if not _ascend_dense(tensor.shape, tensor.stride()):
        return tensor
    strides = list(tensor.stride())
    expected = 1
    for axis in range(tensor.ndim - 1, -1, -1):
        if tensor.shape[axis] == 1:
            strides[axis] = expected
        expected *= tensor.shape[axis]
    if tuple(strides) == tensor.stride():
        return tensor
    return tensor.as_strided(
        tensor.shape, tuple(strides), storage_offset=tensor.storage_offset()
    )


def _ascend_requires_pack(tensor, role, allow_row_padding=True):
    if _ascend_dense(tensor.shape, tensor.stride()):
        return False
    if allow_row_padding and _ascend_inner_contiguous(tensor):
        return False
    if role == "b" and tensor.storage_offset() == 0:
        shape = (*tensor.shape[:-2], tensor.shape[-1], tensor.shape[-2])
        strides = (*tensor.stride()[:-2], tensor.stride(-1), tensor.stride(-2))
        if _ascend_dense(shape, strides):
            return False
    return True


def _ascend_pack_geometry(
    tensor, max_rows=_ASCEND_PACK_ROWS, max_cols=_ASCEND_PACK_COLUMNS
):
    m, n = tensor.shape[-2:]
    rows = min(max_rows, triton.next_power_of_2(max(8, m)))
    cols = triton.next_power_of_2(min(n, max_cols))
    batches = math.prod(tensor.shape[:-2])
    programs = batches * triton.cdiv(m, rows) * triton.cdiv(n, cols)
    dimensions = (1,) * (_ASCEND_AFFINE_BATCH_RANK + 2 - tensor.ndim) + tuple(
        tensor.shape[:-2]
    )
    strides = (0,) * (_ASCEND_AFFINE_BATCH_RANK + 2 - tensor.ndim) + tuple(
        tensor.stride()[:-2]
    )
    return dict(
        m=m,
        n=n,
        rows=rows,
        cols=cols,
        programs=programs,
        dimensions=dimensions,
        strides=strides,
    )


def _ascend_pack_input(
    tensor,
    load_mode=0,
    max_rows=_ASCEND_PACK_ROWS,
    max_cols=_ASCEND_PACK_COLUMNS,
):
    geom = _ascend_pack_geometry(tensor, max_rows=max_rows, max_cols=max_cols)
    output = torch.empty(tensor.shape, dtype=tensor.dtype, device=tensor.device)
    _ascend_pack_matrix_rows[(geom["programs"],)](
        tensor,
        output,
        geom["m"],
        geom["n"],
        tensor.stride(-2),
        tensor.stride(-1),
        *geom["dimensions"],
        *geom["strides"],
        LOAD_MODE=load_mode,
        ROWS=geom["rows"],
        COLS=geom["cols"],
    )
    return output


def _ascend_pack_pair(
    a,
    b,
    load_mode=0,
    max_rows=_ASCEND_OPT_PACK_ROWS,
    max_cols=_ASCEND_OPT_PACK_COLUMNS,
):
    ga = _ascend_pack_geometry(a, max_rows=max_rows, max_cols=max_cols)
    gb = _ascend_pack_geometry(b, max_rows=max_rows, max_cols=max_cols)
    out_a = torch.empty(a.shape, dtype=a.dtype, device=a.device)
    out_b = torch.empty(b.shape, dtype=b.dtype, device=b.device)
    total_programs = ga["programs"] + gb["programs"]
    _ascend_pack_pair_rows[(total_programs,)](
        a,
        out_a,
        ga["m"],
        ga["n"],
        a.stride(-2),
        a.stride(-1),
        *ga["dimensions"],
        *ga["strides"],
        ga["rows"],
        ga["cols"],
        ga["programs"],
        b,
        out_b,
        gb["m"],
        gb["n"],
        b.stride(-2),
        b.stride(-1),
        *gb["dimensions"],
        *gb["strides"],
        gb["rows"],
        gb["cols"],
        LOAD_MODE=load_mode,
    )
    return out_a, out_b


def _ascend_batch_strides(tensor, batch_shape):
    rank = len(batch_shape)
    pad = rank - tensor.ndim + 2
    shape = (1,) * pad + tuple(tensor.shape[:-2])
    strides = (0,) * pad + tuple(tensor.stride()[:-2])
    return (0,) * (_ASCEND_AFFINE_BATCH_RANK - rank) + tuple(
        0 if size == 1 else step for size, step in zip(shape, strides)
    )


def _ascend_can_flatten_batch(a, b_strides, batch_shape, bm):
    """True when (*batch, M, K) @ (K, N) can zero-copy flatten into (B*M, K) @ (K, N).

    Avoids launching multiple half-empty Cube blocks on shapes like 3d_2d / 4d_2d
    / 5d_2d where M < BM (e.g., M=32 < BM=64) and B is broadcast across batches.
    Restricted to M % 16 == 0 so every original batch aligns on Cube 16x16
    fractal boundaries.
    """
    batches = math.prod(batch_shape)
    if batches <= 1:
        return False
    if any(step != 0 for step in b_strides):
        return False
    m = a.shape[-2]
    if m >= bm or m % 16 != 0:
        return False
    if math.prod(a.shape[:-2]) != batches:
        return False
    return _ascend_dense(a.shape, a.stride())


def _ascend_affine_matmul(
    a,
    b,
    plan,
    out,
    load_mode,
    pipeline_stages,
    pack_load_mode,
    *,
    allow_row_padding=True,
    pack_rows=_ASCEND_OPT_PACK_ROWS,
    pack_cols=_ASCEND_OPT_PACK_COLUMNS,
    fuse_pack=True,
    adaptive_tile=True,
    allow_bm128=True,
    persistent=True,
    flatten_batch=True,
):
    a, b = _ascend_canonical_view(a), _ascend_canonical_view(b)
    need_pack_a = _ascend_requires_pack(a, "a", allow_row_padding=allow_row_padding)
    need_pack_b = _ascend_requires_pack(b, "b", allow_row_padding=allow_row_padding)
    if need_pack_a and need_pack_b and fuse_pack:
        a, b = _ascend_pack_pair(
            a, b, load_mode=pack_load_mode, max_rows=pack_rows, max_cols=pack_cols
        )
    else:
        if need_pack_a:
            a = _ascend_pack_input(
                a, load_mode=pack_load_mode, max_rows=pack_rows, max_cols=pack_cols
            )
        if need_pack_b:
            b = _ascend_pack_input(
                b, load_mode=pack_load_mode, max_rows=pack_rows, max_cols=pack_cols
            )
    if out is None:
        out = torch.empty(plan["output_shape"], dtype=a.dtype, device=a.device)
    batch_shape = plan["batch_shape"]
    b_strides = _ascend_batch_strides(b, batch_shape)
    m, k, n = a.shape[-2], a.shape[-1], b.shape[-1]
    num_aic = _get_num_aicore(a.device)
    config = _ascend_matmul_config(
        a,
        b,
        m,
        n,
        k,
        batches=math.prod(batch_shape),
        adaptive_tile=adaptive_tile,
        allow_bm128=allow_bm128,
        num_aic=num_aic,
    )

    out_view = out
    if flatten_batch and _ascend_can_flatten_batch(
        a, b_strides, batch_shape, config["BLOCK_SIZE_M"]
    ):
        batches = math.prod(batch_shape)
        m = batches * m
        a = a.view(m, k)
        out_view = out.view(m, n)
        batch_shape = ()
        b_strides = (0,) * _ASCEND_AFFINE_BATCH_RANK
        # Keep BM/BN/BK unchanged after flattening so batch invariance holds.
        config["A_ROW_MAJOR"] = a.stride(-1) <= a.stride(-2)

    dimensions = (1,) * (_ASCEND_AFFINE_BATCH_RANK - len(batch_shape)) + batch_shape
    a_strides = _ascend_batch_strides(a, batch_shape)
    meta = {
        prefix + str(index): value
        for prefix, values in (("D", dimensions), ("A", a_strides), ("B", b_strides))
        for index, value in enumerate(values)
    }
    # A single K tile cannot overlap its loads with a previous dot.
    launch_pipe = _pipe_launch(pipeline_stages, k > config["BLOCK_SIZE_K"])
    batches = math.prod(batch_shape)
    tiles_per_batch = triton.cdiv(m, config["BLOCK_SIZE_M"]) * triton.cdiv(
        n, config["BLOCK_SIZE_N"]
    )
    total_tiles = batches * tiles_per_batch
    # Only engage static persistent loop at >=2 full waves (>=2 * num_aic tiles);
    # hardware dynamic dispatch handles 1.1x-1.9x wave tails faster.
    use_persistent = persistent and total_tiles >= 2 * num_aic

    common_args = (
        a,
        b,
        out_view,
        batches,
        m,
        n,
        k,
        a.stride(-3) if a.ndim > 2 else 0,
        a.stride(-2),
        a.stride(-1),
        b.stride(-3) if b.ndim > 2 else 0,
        b.stride(-2),
        b.stride(-1),
        m * n,
        n,
        1,
    )
    common_kwargs = dict(
        A_LARGE=a.numel() > 2**31,
        B_LARGE=b.numel() > 2**31,
        C_LARGE=out_view.numel() > 2**31,
        LOAD_MODE=load_mode,
        **launch_pipe,
        **config,
        **meta,
    )
    if use_persistent:
        _ascend_affine_bmm_persistent_kernel[(num_aic,)](
            *common_args,
            GROUP_M=_ASCEND_PERSISTENT_GROUP_M,
            **common_kwargs,
        )
    else:
        grid = (batches, tiles_per_batch)
        _ascend_affine_bmm_kernel[grid](*common_args, **common_kwargs)
    return out


def _validate(a, b, out):
    if a.ndim < 2 or b.ndim < 2:
        raise ValueError("Both inputs must have rank at least two")
    if max(a.ndim, b.ndim) > _ASCEND_AFFINE_BATCH_RANK + 2:
        raise NotImplementedError("Ascend supports input ranks 2 through 6")
    if a.device != b.device or a.dtype != b.dtype:
        raise ValueError("Inputs must be on the same device and have identical dtypes")
    if a.device.type != "npu":
        raise NotImplementedError("This port supports Ascend NPU only")
    if a.dtype not in (torch.float16, torch.bfloat16):
        raise NotImplementedError("Ascend supports FP16 and BF16")
    if a.layout != torch.strided or b.layout != torch.strided:
        raise NotImplementedError("Only strided tensors are supported")
    if a.requires_grad or b.requires_grad:
        raise NotImplementedError("This operator supports forward inference only")
    if a.shape[-1] != b.shape[-2]:
        raise ValueError("Incompatible inner dimensions")

    try:
        batch_shape = broadcast(tuple(a.shape[:-2]), tuple(b.shape[:-2]))
    except ValueError as exc:
        raise ValueError("Incompatible batch dimensions") from exc
    shape = (*batch_shape, a.shape[-2], b.shape[-1])
    if out is not None:
        if tuple(out.shape) != shape or out.dtype != a.dtype or out.device != a.device:
            raise ValueError("out must match output shape, dtype and device")
        if out.layout != torch.strided or out.requires_grad or not out.is_contiguous():
            raise ValueError("out must be a contiguous strided inference tensor")
        if out.numel() and any(
            out.untyped_storage().data_ptr() == value.untyped_storage().data_ptr()
            for value in (a, b)
        ):
            raise ValueError("out must not share input storage")
    return batch_shape, shape


def matmul_persistent(a, b, *, out=None):
    """Compute vLLM batch-invariant matmul using the optimized Ascend path."""
    logger.debug("GEMS_ASCEND MATMUL_PERSISTENT")
    return _matmul(
        a,
        b,
        out=out,
        load_mode=2 if _USE_TLE_LOAD else 0,
        pipeline_stages=2 if _USE_TLE_PIPELINE else 0,
        pack_load_mode=0,
        allow_row_padding=True,
        pack_rows=_ASCEND_OPT_PACK_ROWS,
        pack_cols=_ASCEND_OPT_PACK_COLUMNS,
        fuse_pack=True,
        adaptive_tile=True,
        allow_bm128=True,
        persistent=True,
        flatten_batch=True,
    )


def _matmul(
    a,
    b,
    *,
    out=None,
    load_mode=0,
    pipeline_stages=0,
    pack_load_mode=0,
    allow_row_padding=True,
    pack_rows=_ASCEND_OPT_PACK_ROWS,
    pack_cols=_ASCEND_OPT_PACK_COLUMNS,
    fuse_pack=True,
    adaptive_tile=True,
    allow_bm128=True,
    persistent=True,
    flatten_batch=True,
):
    if load_mode not in (0, 1, 2) or pack_load_mode not in (0, 1, 2):
        raise ValueError("Load mode must be 0 (Triton), 1 (TLE), or 2 (async TLE)")
    if pipeline_stages not in (0, 1, 2):
        raise ValueError("Pipeline stages must be 0 (range), 1, or 2")
    if (load_mode or pack_load_mode) and not _USE_TLE_LOAD:
        raise NotImplementedError("tle.load is unavailable on the installed backend")
    if pipeline_stages and not _USE_TLE_PIPELINE:
        raise NotImplementedError(
            "tle.dsa.pipeline is unavailable on the installed backend"
        )
    batch_shape, output_shape = _validate(a, b, out)
    if math.prod(output_shape) == 0:
        if out is not None:
            return out
        return torch.empty(output_shape, dtype=a.dtype, device=a.device)
    if a.shape[-1] == 0:
        result = torch.zeros(output_shape, dtype=a.dtype, device=a.device)
        if out is not None:
            out.copy_(result)
            return out
        return result

    for role, value in (("a", a), ("b", b)):
        if min(value.stride()[-2:]) <= 0 or max(value.shape[-2:]) >= 2**31:
            raise NotImplementedError("Unsupported Ascend matrix shape or strides")
        if _ascend_requires_pack(value, role, allow_row_padding=allow_row_padding):
            m, n = value.shape[-2:]
            step = value.stride(-1)
            if step not in (1, 2) or max(m - 1, (n - 1) * step) >= 2**31:
                raise NotImplementedError("Unsupported Ascend matrix packing strides")

    plan = dict(batch_shape=batch_shape, output_shape=output_shape)
    with torch.npu.device(a.device):
        return _ascend_affine_matmul(
            a,
            b,
            plan,
            out,
            load_mode,
            pipeline_stages,
            pack_load_mode,
            allow_row_padding=allow_row_padding,
            pack_rows=pack_rows,
            pack_cols=pack_cols,
            fuse_pack=fuse_pack,
            adaptive_tile=adaptive_tile,
            allow_bm128=allow_bm128,
            persistent=persistent,
            flatten_batch=flatten_batch,
        )
