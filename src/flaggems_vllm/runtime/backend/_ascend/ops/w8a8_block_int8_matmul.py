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

"""Ascend 910B W8A8 block INT8 matrix multiplication.

The inputs are already quantized INT8 tensors.  The kernel performs the
integer dot product and accumulates in INT32, then applies the activation and
weight block scales in FP32 before converting the result to the requested
output dtype.
"""

from functools import lru_cache

import torch
import triton
import triton.language as tl
from triton.backends.ascend.testing import do_bench_npu

from flaggems_vllm import runtime
from flaggems_vllm.flagtune.inference.cost_model import tensor_dtypes
from flaggems_vllm.ops.w8a8_block_matmul import (
    _MAX_SPLITS,
    _splitk_post_hook,
    _w8a8_block_int8_gemv_kernel,
    _w8a8_block_int8_kernel_core,
    _w8a8_block_int8_reduce_splitk,
)
from flaggems_vllm.runtime import torch_device_fn
from flaggems_vllm.utils import libentry, libtuner

try:
    import triton.experimental.tle as tle_api
    from triton.experimental.tle.language.dsa.ascend import (
        PIPE,
        sub_vec_id,
        sync_block_set,
        sync_block_wait,
    )
except (ImportError, RuntimeError):
    tle_api = None

_TLE_WORKSPACE_LIMIT = 256 * 1024 * 1024
_GROUP_WORKSPACE_LIMIT = 128 * 1024 * 1024


_DSA_OPS = ("alloc", "copy", "subview", "to_buffer", "to_tensor")
_DSA_FEATURES = tuple(f"dsa.{op}" for op in _DSA_OPS)


@lru_cache(maxsize=1)
def _has_ascend_dsa():
    dsa = getattr(tle_api, "dsa", None)
    ascend = getattr(dsa, "ascend", None)
    if not all(callable(getattr(dsa, op, None)) for op in _DSA_OPS):
        return False
    if not callable(getattr(tle_api, "scope", None)):
        return False
    if not hasattr(ascend, "L1") or not hasattr(ascend, "UB"):
        return False

    # Core scopes and Ascend sync intrinsics are outside the DSA registry.
    is_tle_supported = getattr(tle_api, "is_tle_supported", None)
    if callable(is_tle_supported):
        return bool(is_tle_supported(_DSA_FEATURES))

    # Older FlagTree builds lack the registry. Check their native DSA lowering
    # as well as the Python surface before enabling the fast paths.
    try:
        from triton._C.libtriton import tle as tle_ir
        from triton._flagtree_backend import FLAGTREE_BACKEND
    except (ImportError, RuntimeError):
        return False
    return FLAGTREE_BACKEND == "ascend" and callable(
        getattr(getattr(tle_ir, "dsa_ir", None), "load_tile_dialects", None)
    )


def _prune_matmul_configs(configs, named_args, **kwargs):
    return [
        config
        for config in configs
        if config.kwargs["BLOCK_M"] * config.kwargs["BLOCK_N"] <= 8192
    ]


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("w8a8_block_int8_matmul_ascend"),
    key=["M", "N", "K", "GROUP_N", "GROUP_K", "SPLITS"],
    strategy="default",
    warmup=1,
    rep=5,
    use_cuda_graph=False,
    flagtune_op_name="w8a8_block_int8_matmul",
    flagtune_expand_op_name="w8a8_block_int8_matmul",
    prune_configs_by={"early_config_prune": _prune_matmul_configs},
)
@triton.jit
def _w8a8_block_int8_kernel_general(
    A,
    B,
    C,
    As,
    Bs,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    stride_asm,
    stride_ask,
    stride_bsn,
    stride_bsk,
    GROUP_N: tl.constexpr,
    GROUP_K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    SPLITS: tl.constexpr,
    WIDE_OFFSETS: tl.constexpr,
):
    _w8a8_block_int8_kernel_core(
        A,
        B,
        C,
        As,
        Bs,
        M,
        N,
        K,
        stride_am,
        stride_ak,
        stride_bk,
        stride_bn,
        stride_cm,
        stride_cn,
        stride_asm,
        stride_ask,
        stride_bsn,
        stride_bsk,
        GROUP_N=GROUP_N,
        GROUP_K=GROUP_K,
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        BLOCK_K=BLOCK_K,
        GROUP_M=GROUP_M,
        SWAP=False,
        SPLITS=SPLITS,
        WIDE_OFFSETS=WIDE_OFFSETS,
    )


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("w8a8_block_int8_swap_ascend"),
    key=["M", "N", "K", "GROUP_N", "GROUP_K", "SPLITS"],
    strategy="default",
    warmup=1,
    rep=5,
    use_cuda_graph=False,
    flagtune_op_name="w8a8_block_int8_matmul",
    flagtune_expand_op_name="w8a8_block_int8_swap",
    prune_configs_by={"early_config_prune": _prune_matmul_configs},
)
@triton.jit
def _w8a8_block_int8_kernel_swap(
    A,
    B,
    C,
    As,
    Bs,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    stride_asm,
    stride_ask,
    stride_bsn,
    stride_bsk,
    GROUP_N: tl.constexpr,
    GROUP_K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    SPLITS: tl.constexpr,
    WIDE_OFFSETS: tl.constexpr,
):
    _w8a8_block_int8_kernel_core(
        A,
        B,
        C,
        As,
        Bs,
        M,
        N,
        K,
        stride_am,
        stride_ak,
        stride_bk,
        stride_bn,
        stride_cm,
        stride_cn,
        stride_asm,
        stride_ask,
        stride_bsn,
        stride_bsk,
        GROUP_N=GROUP_N,
        GROUP_K=GROUP_K,
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        BLOCK_K=BLOCK_K,
        GROUP_M=GROUP_M,
        SWAP=True,
        SPLITS=SPLITS,
        WIDE_OFFSETS=WIDE_OFFSETS,
    )


def _prune_gemv_configs(configs, named_args, **kwargs):
    # Each integer dot must stay inside one independently scaled K group.
    group_k = {**named_args, **kwargs}["GROUP_K"]
    return [config for config in configs if config.kwargs["BLOCK_K"] == group_k]


def _bench_gemv(kernel_call, quantiles=None):
    # The host-based timer can misrank these short kernels.
    elapsed = float(do_bench_npu(kernel_call, warmup=5, active=30))
    return [elapsed, elapsed, elapsed]


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("w8a8_block_int8_gemv_ascend"),
    key=["N", "K"],
    strategy="default",
    do_bench=_bench_gemv,
    cache_version=1,
    flagtune_op_name="w8a8_block_int8_matmul",
    flagtune_expand_op_name="w8a8_block_int8_gemv",
    prune_configs_by={"early_config_prune": _prune_gemv_configs},
)
@triton.jit
def _w8a8_block_int8_gemv_kernel_tuned(
    A,
    B,
    C,
    As,
    Bs,
    N,
    K,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_ask,
    stride_bsn,
    stride_bsk,
    GROUP_N: tl.constexpr,
    GROUP_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    WIDE_OFFSETS: tl.constexpr,
):
    _w8a8_block_int8_gemv_kernel(
        A,
        B,
        C,
        As,
        Bs,
        N,
        K,
        stride_ak,
        stride_bk,
        stride_bn,
        stride_ask,
        stride_bsn,
        stride_bsk,
        GROUP_N=GROUP_N,
        GROUP_K=GROUP_K,
        BLOCK_N=BLOCK_N,
        BLOCK_K=BLOCK_K,
        WIDE_OFFSETS=WIDE_OFFSETS,
        MIN_DOT_M=16,
    )


def _prune_splitk_configs(configs, named_args, **kwargs):
    args = {**named_args, **kwargs}
    groups = triton.cdiv(args["K"], args["GROUP_K"])
    return [config for config in configs if config.kwargs["SPLITS"] <= min(groups, 16)]


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("w8a8_block_int8_splitk_ascend"),
    key=["M", "N", "K", "GROUP_N", "GROUP_K"],
    strategy="default",
    warmup=1,
    rep=5,
    use_cuda_graph=False,
    post_hook=_splitk_post_hook,
    flagtune_op_name="w8a8_block_int8_matmul",
    flagtune_expand_op_name="w8a8_block_int8_splitk",
    prune_configs_by={"early_config_prune": _prune_splitk_configs},
)
@triton.jit
def _w8a8_block_int8_kernel_splitk(
    A,
    B,
    P,
    C,
    As,
    Bs,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    GROUP_N: tl.constexpr,
    GROUP_K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    GROUP_M: tl.constexpr,
    SPLITS: tl.constexpr,
    WIDE_OFFSETS: tl.constexpr,
    SWAP: tl.constexpr,
):
    groups = tl.cdiv(K, GROUP_K)
    _w8a8_block_int8_kernel_core(
        A,
        B,
        P,
        As,
        Bs,
        M,
        N,
        K,
        K,
        1,
        1,
        K,
        N,
        1,
        groups,
        1,
        groups,
        1,
        GROUP_N=GROUP_N,
        GROUP_K=GROUP_K,
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        BLOCK_K=GROUP_K,
        GROUP_M=GROUP_M,
        SWAP=SWAP,
        SPLITS=SPLITS,
        WIDE_OFFSETS=WIDE_OFFSETS,
    )
    if tl.program_id(0) == 0 and tl.program_id(1) == 0:
        tl.store(P + tl.cast(M, tl.int64) * N * _MAX_SPLITS, SPLITS)


def _splitk_matmul(A, B, As, Bs, M, N, K, group_n, group_k, output_dtype):
    C = torch.empty(A.shape[:-1] + (N,), device=A.device, dtype=output_dtype)
    P = torch.empty(
        (_MAX_SPLITS.value * M * N + 1,), device=A.device, dtype=torch.float32
    )
    grid = lambda meta: (
        triton.cdiv(M, meta["BLOCK_M"]) * triton.cdiv(N, meta["BLOCK_N"]),
        meta["SPLITS"],
    )
    with torch_device_fn.device(A.device):
        _w8a8_block_int8_kernel_splitk[grid](
            A,
            B,
            P,
            C,
            As,
            Bs,
            M,
            N,
            K,
            GROUP_N=group_n,
            GROUP_K=group_k,
            WIDE_OFFSETS=max(M * K, N * K, M * N * _MAX_SPLITS.value) > 2**31,
        )
        _w8a8_block_int8_reduce_splitk[(triton.cdiv(M * N, 256),)](
            P, C, M, N, 256, num_warps=4
        )
    return C


@triton.jit
def _pad_int8_rows(
    X,
    Y,
    ROWS: tl.constexpr,
    K: tl.constexpr,
    RP: tl.constexpr,
    KP: tl.constexpr,
    BLOCK: tl.constexpr,
    ROWBLOCK: tl.constexpr = 8,
):
    r = tl.program_id(0) * ROWBLOCK + tl.arange(0, ROWBLOCK)
    k = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    v = tl.load(
        X + r[:, None] * K + k[None, :], (r[:, None] < ROWS) & (k[None, :] < K), 0
    )
    tl.store(Y + r[:, None] * KP + k[None, :], v, (r[:, None] < RP) & (k[None, :] < KP))


@triton.jit
def _l1_group_dot(ap, bp, ab, bb, rows, BN: tl.constexpr, GK: tl.constexpr):
    tle_api.dsa.copy(ap, ab, [rows, GK])
    tle_api.dsa.copy(bp, bb, [BN, GK])
    a = tle_api.dsa.to_tensor(ab, writable=False)
    b = tle_api.dsa.to_tensor(bb, writable=False)
    return tl.dot(a, tl.trans(b), out_dtype=tl.int32)


@triton.jit
def _scale_group(partial, scale_a, scale_b):
    return partial.to(tl.float32) * scale_a * scale_b


@triton.jit
def _add_to_ub(accum, r0, value, VR: tl.constexpr, BN: tl.constexpr):
    view = tle_api.dsa.subview(accum, [r0, 0], [VR, BN], [1, 1])
    previous = tle_api.dsa.to_tensor(view, writable=False)
    tle_api.dsa.to_buffer(previous + value, bind_buffer=view)


@triton.jit
def _w8a8_block_int8_group_dots(
    A,
    B,
    P,
    MP: tl.constexpr,
    NP: tl.constexpr,
    KP: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    GK: tl.constexpr,
):
    with tle_api.scope(core_mode="cube"):
        task = tl.program_id(0)
        g = tl.program_id(1)
        pm = task // (NP // BN)
        pn = task % (NP // BN)
        ab = tle_api.dsa.alloc([BM, GK], tl.int8, tle_api.dsa.ascend.L1)
        bb = tle_api.dsa.alloc([BN, GK], tl.int8, tle_api.dsa.ascend.L1)
        ap = tl.make_block_ptr(
            A + pm * BM * KP + g * GK, (BM, GK), (KP, 1), (0, 0), (BM, GK), (1, 0)
        )
        bp = tl.make_block_ptr(
            B + pn * BN * KP + g * GK, (BN, GK), (KP, 1), (0, 0), (BN, GK), (1, 0)
        )
        dot = _l1_group_dot(ap, bp, ab, bb, BM, BN, GK)
        tl.store(
            P
            + (task * (KP // GK) + g) * BM * BN
            + tl.arange(0, BM)[:, None] * BN
            + tl.arange(0, BN)[None, :],
            dot,
        )


def _prune_group_reduce(configs, named_args, **kwargs):
    args = {**named_args, **kwargs}
    baseline_vr = 2 if args["BN"] == 128 and args["G"] > 1 else 4
    valid = []
    for cfg in configs:
        rows = cfg.kwargs["VR"]
        cols = cfg.kwargs["VC"] or args["BN"]
        chunk = cfg.kwargs["GROUP_CHUNK"]
        if not cfg.kwargs["VC"] or args["C"].dtype != torch.bfloat16:
            if rows != baseline_vr or cols != args["BN"] or chunk:
                continue
        # Zero already represents the full group axis.
        if chunk and (chunk < 0 or chunk >= args["RG"] or args["RG"] % chunk):
            continue
        if rows <= 0 or cols <= 0 or args["BM"] % rows or args["BN"] % cols:
            continue
        # Split BF16 stores only when row starts are aligned to 32 bytes.
        if cols < args["BN"] and args["N"] % 16:
            continue
        if (chunk or args["RG"]) * rows * cols <= 16384:
            valid.append(cfg)
    return valid


@triton.jit
def _group_reduce_chunk(
    partials, a_scales, b_scales, row_valid, tile_valid, g, G, tile_size
):
    v = tl.load(
        partials[None, :, :] + g[:, None, None] * tile_size,
        g[:, None, None] < G,
        0,
    ).to(tl.float32)
    sa = tl.load(
        a_scales[None, :] + g[:, None], (g[:, None] < G) & row_valid[None, :], 0
    )
    sb = tl.load(b_scales + g, (g < G) & tile_valid, 0)
    return tl.sum(v * sa[:, :, None] * sb[:, None, None], 0)


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("w8a8_block_int8_group_reduce_ascend"),
    key=["M", "N", "G", "BM", "BN", "RG"],
    strategy="default",
    warmup=5,
    rep=20,
    use_cuda_graph=True,
    policy="flagtune",
    flagtune_benchmark_top_k_only=True,
    flagtune_op_id="flaggems_vllm/w8a8_block_matmul",
    flagtune_variant="ascend_group_reduce",
    flagtune_dtype_resolver=tensor_dtypes("C"),
    flagtune_op_name="w8a8_block_matmul",
    flagtune_expand_op_name="w8a8_block_int8_group_reduce",
    prune_configs_by={"early_config_prune": _prune_group_reduce},
)
@triton.jit
def _w8a8_block_int8_group_reduce_rows(
    P,
    As,
    Bs,
    C,
    M: tl.constexpr,
    N: tl.constexpr,
    NP: tl.constexpr,
    G: tl.constexpr,
    GN: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    RG: tl.constexpr,
    VR: tl.constexpr,
    VC: tl.constexpr,
    GROUP_CHUNK: tl.constexpr,
):
    cols: tl.constexpr = VC if VC else BN
    chunk: tl.constexpr = GROUP_CHUNK if GROUP_CHUNK else RG
    task = tl.program_id(0)
    pm = task // (NP // BN)
    pn = task % (NP // BN)
    block = tl.program_id(1)
    r = (block // (BN // cols)) * VR + tl.arange(0, VR)
    c = (block % (BN // cols)) * cols + tl.arange(0, cols)
    g = tl.arange(0, chunk)
    partials = P + task * G * BM * BN + r[:, None] * BN + c[None, :]
    a_scales = As + (pm * BM + r) * G
    b_scales = Bs + (pn * BN // GN) * G
    row_valid = pm * BM + r < M
    tile_valid = pn * BN < N
    res = _group_reduce_chunk(
        partials, a_scales, b_scales, row_valid, tile_valid, g, G, BM * BN
    )
    if GROUP_CHUNK:
        for start in range(chunk, G, chunk):
            res += _group_reduce_chunk(
                partials,
                a_scales,
                b_scales,
                row_valid,
                tile_valid,
                start + g,
                G,
                BM * BN,
            )
    tl.store(
        C + (pm * BM + r[:, None]) * N + pn * BN + c[None, :],
        res.to(C.dtype.element_ty),
        ((pm * BM + r[:, None]) < M) & ((pn * BN + c[None, :]) < N),
    )


def _stream_block_m(M, groups):
    if groups <= 2:
        # For large M, a wider tile amortizes per-task synchronization; a
        # single padded tail is cheaper than shrinking every task to 32 rows.
        if M >= 1024 and M % 64 != 0:
            return 128
        if M % 128 == 0:
            return 128
        if M % 64 == 0:
            return 64
        return 32
    return 128


def _prune_stream_configs(configs, named_args, **kwargs):
    args = {**named_args, **kwargs}
    bm = _stream_block_m(args["MR"], args["K"] // 128)
    # Split a single scale group when both half-tiles contain output columns.
    narrow_bf16 = args["C"].dtype == torch.bfloat16 and 64 < args["NR"] <= 128
    block_ns = (64, 128) if narrow_bf16 else (128,)
    return [
        cfg
        for cfg in configs
        if cfg.kwargs["BM"] == bm
        and cfg.kwargs["BN"] in block_ns
        and bm // 2 % cfg.kwargs["VR"] == 0
        and (args["C"].dtype == torch.bfloat16 or cfg.kwargs["VR"] == 16)
    ]


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("w8a8_block_int8_stream_ascend"),
    prune_configs_by={"early_config_prune": _prune_stream_configs},
    key=["MR", "NR", "K", "PRELOAD", "M"],
    strategy="default",
    warmup=5,
    rep=20,
    use_cuda_graph=True,
    policy="flagtune",
    flagtune_op_name="w8a8_block_matmul",
    flagtune_expand_op_name="w8a8_block_int8_stream",
    flagtune_op_id="flaggems_vllm/w8a8_block_matmul",
    flagtune_variant="ascend_stream",
    flagtune_dtype_resolver=tensor_dtypes("C"),
    flagtune_benchmark_top_k_only=True,
)
@triton.jit
def _w8a8_block_int8_stream(
    A,
    B,
    As,
    Bs,
    P,
    C,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    VR: tl.constexpr,
    WORKERS: tl.constexpr,
    RG: tl.constexpr,
    MR: tl.constexpr,
    NR: tl.constexpr,
    PRELOAD: tl.constexpr = True,
):
    worker = tl.program_id(0)
    ab = tle_api.dsa.alloc([BM, 128], tl.int8, tle_api.dsa.ascend.L1)
    bb = tle_api.dsa.alloc([BN, 128], tl.int8, tle_api.dsa.ascend.L1)
    accum = tle_api.dsa.alloc([BM // 2, BN], tl.float32, tle_api.dsa.ascend.UB)
    if PRELOAD:
        asbuf = tle_api.dsa.alloc([RG, BM // 2], tl.float32, tle_api.dsa.ascend.UB)
        bsbuf = tle_api.dsa.alloc([RG], tl.float32, tle_api.dsa.ascend.UB)
    scratch = P + worker * BM * BN
    for task in range(worker, (M // BM) * (N // BN), WORKERS):
        pm = task // (N // BN)
        pn = task % (N // BN)
        with tle_api.scope(core_mode="vector"):
            tle_api.dsa.to_buffer(
                tl.full((BM // 2, BN), 0, tl.float32), bind_buffer=accum
            )
            if PRELOAD:
                sub = sub_vec_id().to(tl.int32)
                rr = pm * BM + sub * (BM // 2) + tl.arange(0, BM // 2)
                gg = tl.arange(0, RG)
                if M == MR:
                    av = tl.load(
                        As + rr[:, None] * (K // 128) + gg[None, :],
                        gg[None, :] < K // 128,
                        0,
                    )
                else:
                    av = tl.load(
                        As + rr[:, None] * (K // 128) + gg[None, :],
                        (gg[None, :] < K // 128) & (rr[:, None] < MR),
                        0,
                    )
                bv = tl.load(
                    Bs + (pn * BN // 128) * (K // 128) + gg,
                    (gg < K // 128) & (pn * BN < NR),
                    0,
                )
                tle_api.dsa.to_buffer(tl.trans(av), bind_buffer=asbuf)
                tle_api.dsa.to_buffer(bv, bind_buffer=bsbuf)
        for g in range(K // 128):
            with tle_api.scope(core_mode="cube"):
                ap = tl.make_block_ptr(
                    A + pm * BM * K + g * 128,
                    (BM, 128),
                    (K, 1),
                    (0, 0),
                    (BM, 128),
                    (1, 0),
                )
                bp = tl.make_block_ptr(
                    B + pn * BN * K + g * 128,
                    (BN, 128),
                    (K, 1),
                    (0, 0),
                    (BN, 128),
                    (1, 0),
                )
                dot = _l1_group_dot(ap, bp, ab, bb, BM, BN, 128)
                tl.store(
                    scratch
                    + tl.arange(0, BM)[:, None] * BN
                    + tl.arange(0, BN)[None, :],
                    dot,
                )
                sync_block_set("cube", "vector", 0, PIPE.PIPE_FIX, PIPE.PIPE_S)
            with tle_api.scope(core_mode="vector"):
                sync_block_wait("cube", "vector", 0, PIPE.PIPE_FIX, PIPE.PIPE_S)
                sub = sub_vec_id().to(tl.int32)
                if PRELOAD:
                    bview = tle_api.dsa.subview(bsbuf, [g], [1], [1])
                    bs = tl.sum(tle_api.dsa.to_tensor(bview, writable=False), 0)
                else:
                    bs = tl.load(Bs + (pn * BN // 128) * (K // 128) + g)
                for r0 in range(0, BM // 2, VR):
                    r = sub * (BM // 2) + r0 + tl.arange(0, VR)
                    part = tl.load(
                        scratch + r[:, None] * BN + tl.arange(0, BN)[None, :],
                        volatile=True,
                    )
                    if PRELOAD:
                        aview = tle_api.dsa.subview(asbuf, [g, r0], [1, VR], [1, 1])
                        sa = tl.reshape(
                            tle_api.dsa.to_tensor(aview, writable=False), (VR,)
                        )
                    else:
                        if M == MR or (not PRELOAD and pm * BM + BM <= MR):
                            sa = tl.load(As + (pm * BM + r) * (K // 128) + g)
                        else:
                            sa = tl.load(
                                As + (pm * BM + r) * (K // 128) + g, pm * BM + r < MR, 0
                            )
                    scaled = _scale_group(part, sa[:, None], bs)
                    _add_to_ub(accum, r0, scaled, VR, BN)
                sync_block_set("vector", "cube", 1, PIPE.PIPE_V, PIPE.PIPE_S)
            # Keep the acknowledgement in Cube scope so it survives pipelining.
            # The last group must also wait before reusing scratch for the next task.
            with tle_api.scope(core_mode="cube"):
                sync_block_wait("vector", "cube", 1, PIPE.PIPE_V, PIPE.PIPE_S)
        with tle_api.scope(core_mode="vector"):
            sub = sub_vec_id().to(tl.int32)
            for r0 in range(0, BM // 2, VR):
                r = sub * (BM // 2) + r0 + tl.arange(0, VR)
                accv = tle_api.dsa.subview(accum, [r0, 0], [VR, BN], [1, 1])
                v = tle_api.dsa.to_tensor(accv, writable=False)
                if (M == MR and N == NR) or (
                    not PRELOAD and pm * BM + BM <= MR and pn * BN + BN <= NR
                ):
                    tl.store(
                        C
                        + (pm * BM + r[:, None]) * NR
                        + pn * BN
                        + tl.arange(0, BN)[None, :],
                        v.to(C.dtype.element_ty),
                    )
                else:
                    tl.store(
                        C
                        + (pm * BM + r[:, None]) * NR
                        + pn * BN
                        + tl.arange(0, BN)[None, :],
                        v.to(C.dtype.element_ty),
                        ((pm * BM + r[:, None]) < MR)
                        & ((pn * BN + tl.arange(0, BN)[None, :]) < NR),
                    )


def _prune_pipeline_configs(configs, named_args, **kwargs):
    args = {**named_args, **kwargs}
    if (
        _w8a8_block_int8_pipeline.fn._flagtune_mode is runtime.TuningMode.DEFAULT
        or args["C"].dtype != torch.bfloat16
    ):
        _, _, group_chunk, _, block_m = _pipeline_geometry(
            args["MR"], args["NR"], args["K"], args["SCALE_MAJOR"]
        )
        default = {"BM": block_m, "BN": 128, "GG": group_chunk, "VR": 8}
        return [cfg for cfg in configs if cfg.kwargs == default]

    m, n, workers = args["M"], args["N"], args["W"]
    slot_elements = args["P"].numel() // (2 * workers)
    valid = []
    for cfg in configs:
        tile = cfg.kwargs
        bm, bn, gg, vr = tile["BM"], tile["BN"], tile["GG"], tile["VR"]
        # The persistent grid visits complete tiles, each with one B scale.
        if m % bm or n % bn or 128 % bn or (m // bm) * (n // bn) < workers:
            continue
        if args["DIRECT_A"] and m - bm >= args["MR"]:
            continue  # A direct copy must have at least one real row.
        if bm * bn * gg > slot_elements or (bm // 2) % vr:
            continue
        # The row-major scale path and larger accumulators leave less UB
        # for the FP32 vector reduction.
        vector_limit = 16384 if args["SCALE_MAJOR"] and bm * bn <= 8192 else 8192
        if gg * vr * bn <= vector_limit:
            valid.append(cfg)
    return valid


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("w8a8_block_int8_pipeline_ascend"),
    key=["MR", "NR", "K", "SCALE_MAJOR", "DIRECT_A", "DIRECT_B"],
    strategy="default",
    warmup=5,
    rep=20,
    use_cuda_graph=True,
    flagtune_op_name="w8a8_block_matmul",
    flagtune_expand_op_name="w8a8_block_int8_pipeline",
    policy="flagtune",
    flagtune_benchmark_top_k_only=True,
    flagtune_op_id="flaggems_vllm/w8a8_block_matmul",
    flagtune_variant="ascend_pipeline",
    flagtune_dtype_resolver=tensor_dtypes("C"),
    prune_configs_by={"early_config_prune": _prune_pipeline_configs},
)
@triton.jit
def _w8a8_block_int8_pipeline(
    A,
    B,
    As,
    Bs,
    P,
    C,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    MR: tl.constexpr,
    NR: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    GG: tl.constexpr,
    VR: tl.constexpr,
    W: tl.constexpr,
    SCALE_MAJOR: tl.constexpr,
    DIRECT_A: tl.constexpr,
    DIRECT_B: tl.constexpr,
):
    worker = tl.program_id(0)
    ab = tle_api.dsa.alloc([BM, 128], tl.int8, tle_api.dsa.ascend.L1)
    bb = tle_api.dsa.alloc([BN, 128], tl.int8, tle_api.dsa.ascend.L1)
    accum = tle_api.dsa.alloc([BM // 2, BN], tl.float32, tle_api.dsa.ascend.UB)
    scratch = P + worker * 2 * GG * BM * BN
    # Slot ownership is continuous across task boundaries. This overlaps
    # Cube production with Vector consumption even for a one-chunk task.
    chunks: tl.constexpr = tl.cdiv(K // 128, GG)
    with tle_api.scope(core_mode="cube"):
        for task in range(worker, (M // BM) * (N // BN), W):
            pm = task // (N // BN)
            pn = task % (N // BN)
            for batch in range(chunks):
                g0 = batch * GG
                step = (task // W) * chunks + batch
                slot = step % 2
                sync_block_wait("vector", "cube", 2 + slot, PIPE.PIPE_V, PIPE.PIPE_FIX)
                for i in range(tl.minimum(GG, K // 128 - g0)):
                    g = g0 + i
                    if DIRECT_A:
                        ap = tl.make_block_ptr(
                            A + pm * BM * K + g * 128,
                            (BM, 128),
                            (K, 1),
                            (0, 0),
                            (BM, 128),
                            (1, 0),
                        )
                    else:
                        ap = tl.make_block_ptr(
                            A + g * M * 128 + pm * BM * 128,
                            (BM, 128),
                            (128, 1),
                            (0, 0),
                            (BM, 128),
                            (1, 0),
                        )
                    if DIRECT_B:
                        bp = tl.make_block_ptr(
                            B + pn * BN * K + g * 128,
                            (BN, 128),
                            (K, 1),
                            (0, 0),
                            (BN, 128),
                            (1, 0),
                        )
                    else:
                        bp = tl.make_block_ptr(
                            B + g * N * 128 + pn * BN * 128,
                            (BN, 128),
                            (128, 1),
                            (0, 0),
                            (BN, 128),
                            (1, 0),
                        )
                    rows = tl.minimum(BM, MR - pm * BM) if DIRECT_A else BM
                    dot = _l1_group_dot(ap, bp, ab, bb, rows, BN, 128)
                    tl.store(
                        scratch
                        + slot * GG * BM * BN
                        + i * BM * BN
                        + tl.arange(0, BM)[:, None] * BN
                        + tl.arange(0, BN)[None, :],
                        dot,
                    )
                sync_block_set("cube", "vector", slot, PIPE.PIPE_FIX, PIPE.PIPE_MTE2)
        # Consume both final credits, including a slot a worker never used.
        sync_block_wait("vector", "cube", 2, PIPE.PIPE_V, PIPE.PIPE_FIX)
        sync_block_wait("vector", "cube", 3, PIPE.PIPE_V, PIPE.PIPE_FIX)
    # The independently running Vector loop uses the same task/slot sequence.
    with tle_api.scope(core_mode="vector"):
        sync_block_set("vector", "cube", 2, PIPE.PIPE_V, PIPE.PIPE_FIX)
        sync_block_set("vector", "cube", 3, PIPE.PIPE_V, PIPE.PIPE_FIX)
        for task in range(worker, (M // BM) * (N // BN), W):
            pm = task // (N // BN)
            pn = task % (N // BN)
            tle_api.dsa.to_buffer(
                tl.full((BM // 2, BN), 0, tl.float32), bind_buffer=accum
            )
            for batch in range(chunks):
                g0 = batch * GG
                step = (task // W) * chunks + batch
                slot = step % 2
                sync_block_wait("cube", "vector", slot, PIPE.PIPE_FIX, PIPE.PIPE_MTE2)
                sub = sub_vec_id().to(tl.int32)
                gg = g0 + tl.arange(0, GG)
                bs = tl.load(Bs + (pn * BN // 128) * (K // 128) + gg, gg < K // 128, 0)
                for r0 in range(0, BM // 2, VR):
                    r = sub * (BM // 2) + r0 + tl.arange(0, VR)
                    part = tl.load(
                        scratch
                        + slot * GG * BM * BN
                        + tl.arange(0, GG)[:, None, None] * BM * BN
                        + r[None, :, None] * BN
                        + tl.arange(0, BN)[None, None, :],
                        gg[:, None, None] < K // 128,
                        0,
                        volatile=True,
                    )
                    if SCALE_MAJOR:
                        sa = tl.load(
                            As + gg[:, None] * M + pm * BM + r[None, :],
                            ((pm * BM + r[None, :]) < MR) & (gg[:, None] < K // 128),
                            0,
                        )
                        scale = sa * bs[:, None]
                        v = tl.sum(part.to(tl.float32) * scale[:, :, None], axis=0)
                    else:
                        sa = tl.load(
                            As + (pm * BM + r[:, None]) * (K // 128) + gg[None, :],
                            ((pm * BM + r[:, None]) < MR) & (gg[None, :] < K // 128),
                            0,
                        )
                        v = tl.sum(
                            _scale_group(
                                part, tl.trans(sa)[:, :, None], bs[:, None, None]
                            ),
                            axis=0,
                        )
                    _add_to_ub(accum, r0, v, VR, BN)
                sync_block_set("vector", "cube", 2 + slot, PIPE.PIPE_V, PIPE.PIPE_FIX)
            sub = sub_vec_id().to(tl.int32)
            for r0 in range(0, BM // 2, VR):
                r = sub * (BM // 2) + r0 + tl.arange(0, VR)
                accv = tle_api.dsa.subview(accum, [r0, 0], [VR, BN], [1, 1])
                v = tle_api.dsa.to_tensor(accv, writable=False)
                tl.store(
                    C
                    + (pm * BM + r[:, None]) * NR
                    + pn * BN
                    + tl.arange(0, BN)[None, :],
                    v.to(C.dtype.element_ty),
                    ((pm * BM + r[:, None]) < MR)
                    & ((pn * BN + tl.arange(0, BN)[None, :]) < NR),
                )


@triton.jit
def _pack_w8a8_group_major(
    X, Y, R: tl.constexpr, K: tl.constexpr, RP: tl.constexpr, W: tl.constexpr
):
    for t in range(tl.program_id(0), tl.cdiv(RP, 16) * tl.cdiv(K // 128, 4), W):
        r = t // tl.cdiv(K // 128, 4) * 16 + tl.arange(0, 16)
        g = t % tl.cdiv(K // 128, 4) * 4 + tl.arange(0, 4)
        kk = g[:, None] * 32 + tl.arange(0, 32)[None, :]
        v = tl.load(
            X + r[:, None, None] * (K // 4) + kk[None, :, :],
            (r[:, None, None] < R) & (kk[None, :, :] < K // 4),
            0,
        )
        tl.store(
            Y
            + (g[None, :, None] * RP + r[:, None, None]) * 32
            + tl.arange(0, 32)[None, None, :],
            v,
            (r[:, None, None] < RP) & (g[None, :, None] < K // 128),
        )


@triton.jit
def _pack_w8a8_scales(X, Y, M: tl.constexpr, MP: tl.constexpr, G: tl.constexpr):
    group = tl.program_id(0)
    rows = tl.program_id(1) * 256 + tl.arange(0, 256)
    values = tl.load(X + rows * G + group, rows < M, 0)
    tl.store(Y + group * MP + rows, values, rows < MP)


def _pipeline_geometry(M, N, K, scale_major):
    bm = 64 if scale_major and M < 1024 and (K < 4096 or M <= 192) else 128
    mp = triton.cdiv(M, bm) * bm
    groups = K // 128
    chunk = 8 if groups >= 8 else 4
    workers = min(20, (mp // bm) * (N // 128))
    return mp, groups, chunk, workers, bm


def _pipeline_layout(M, N, K, scale_major, direct_a=False, direct_b=False):
    mp, groups, chunk, workers, bm = _pipeline_geometry(M, N, K, scale_major)
    scratch = workers * 2 * chunk * bm * 128 * 4
    scales = mp * groups * 4 if scale_major else 0
    pack_a = mp * K
    pack_b = N * K

    def workspace():
        return (
            scratch + scales + (0 if direct_a else pack_a) + (0 if direct_b else pack_b)
        )

    if workspace() > _TLE_WORKSPACE_LIMIT:
        direct_b = True
    if workspace() > _TLE_WORKSPACE_LIMIT:
        direct_a = True
    return (direct_a, direct_b) if workspace() <= _TLE_WORKSPACE_LIMIT else None


def _pipelined_matmul(
    A,
    B,
    As,
    Bs,
    M,
    N,
    K,
    output_dtype,
    scale_major=False,
    direct_a=False,
    direct_b=False,
):
    bn = 128
    mp, groups, chunk, workers, bm = _pipeline_geometry(M, N, K, scale_major)
    ap = (
        A
        if direct_a
        else torch.empty((groups, mp, 128), device=A.device, dtype=torch.int8)
    )
    bp = (
        B
        if direct_b
        else torch.empty((groups, N, 128), device=A.device, dtype=torch.int8)
    )
    C = torch.empty(A.shape[:-1] + (N,), device=A.device, dtype=output_dtype)
    P = torch.empty(
        (workers * 2 * chunk * bm * bn,), device=A.device, dtype=torch.int32
    )
    with torch_device_fn.device(A.device):
        inputs = []
        if not direct_b:
            inputs.append((B, bp, N, N))
        if not direct_a:
            inputs.insert(0, (A, ap, M, mp))
        for source, packed, rows, padded in inputs:
            pack_workers = min(40, triton.cdiv(padded, 16) * triton.cdiv(groups, 4))
            _pack_w8a8_group_major[(pack_workers,)](
                source.view(torch.int32),
                packed.view(torch.int32),
                rows,
                K,
                padded,
                pack_workers,
                num_warps=4,
            )
        if scale_major:
            packed_scales = torch.empty(
                (groups, mp), device=A.device, dtype=torch.float32
            )
            _pack_w8a8_scales[(groups, triton.cdiv(mp, 256))](
                As,
                packed_scales,
                M,
                mp,
                groups,
                num_warps=4,
            )
        else:
            packed_scales = As
        _w8a8_block_int8_pipeline[(workers,)](
            ap,
            bp,
            packed_scales,
            Bs,
            P,
            C,
            mp,
            N,
            K,
            MR=M,
            NR=N,
            W=workers,
            SCALE_MAJOR=scale_major,
            DIRECT_A=direct_a,
            DIRECT_B=direct_b,
            disable_auto_inject_block_sync=True,
            multibuffer=False,
        )
    return C


def _group_tile(M, N, K):
    if M <= 16:
        return 16, 128
    if M == 64 and N >= 512 and K >= 1024:
        return 64, 128
    return 32, 64


def _padded_operand_bytes(M, N, K, mp, np, kp):
    a = mp * kp if M != mp or K != kp else 0
    b = np * kp if N != np or K != kp else 0
    return a + b


def _group_workspace_bytes(M, N, K):
    bm, bn = _group_tile(M, N, K)
    mp, np, kp = (triton.cdiv(x, t) * t for x, t in ((M, bm), (N, bn), (K, 128)))
    return 4 * mp * np * (kp // 128) + _padded_operand_bytes(M, N, K, mp, np, kp)


def _stream_workspace_bytes(M, N, K):
    bm = _stream_block_m(M, triton.cdiv(K, 128))
    mp, np, kp = (triton.cdiv(x, t) * t for x, t in ((M, bm), (N, 128), (K, 128)))
    return 4 * 20 * bm * 128 + _padded_operand_bytes(M, N, K, mp, np, kp)


def _pad_group_inputs(A, B, M, N, K, mp, np, kp):
    ap = A
    bp = B
    for source, rows, padded_rows, is_a in ((A, M, mp, True), (B, N, np, False)):
        if rows == padded_rows and K == kp:
            continue
        padded = torch.empty((padded_rows, kp), device=A.device, dtype=torch.int8)
        # A dtype view copies four INT8 values as one word; no conversion or
        # dequantization. Arbitrary byte tails retain the byte-copy kernel.
        if K % 4 == 0:
            _pad_int8_rows[(triton.cdiv(padded_rows, 8), triton.cdiv(kp // 4, 1024))](
                source.view(torch.int32),
                padded.view(torch.int32),
                rows,
                K // 4,
                padded_rows,
                kp // 4,
                1024,
            )
        else:
            _pad_int8_rows[(triton.cdiv(padded_rows, 8), triton.cdiv(kp, 1024))](
                source,
                padded,
                rows,
                K,
                padded_rows,
                kp,
                1024,
            )
        if is_a:
            ap = padded
        else:
            bp = padded
    return ap, bp


def _grouped_matmul(A, B, As, Bs, M, N, K, output_dtype):
    # One independent INT32 Cube dot per K scale group. The packed workspace
    # makes all values/scales needed for a Vector reduction local to its tile.
    bm, bn = _group_tile(M, N, K)
    mp = triton.cdiv(M, bm) * bm
    np = triton.cdiv(N, bn) * bn
    kp = triton.cdiv(K, 128) * 128
    groups = kp // 128
    C = torch.empty(A.shape[:-1] + (N,), device=A.device, dtype=output_dtype)
    P = torch.empty((mp * np * groups,), device=A.device, dtype=torch.int32)
    with torch_device_fn.device(A.device):
        ap, bp = _pad_group_inputs(A, B, M, N, K, mp, np, kp)
        tasks = (mp // bm) * (np // bn)
        _w8a8_block_int8_group_dots[(tasks, groups)](
            ap,
            bp,
            P,
            mp,
            np,
            kp,
            bm,
            bn,
            128,
            num_warps=4,
            num_stages=1,
        )
        _w8a8_block_int8_group_reduce_rows[
            lambda meta: (
                tasks,
                triton.cdiv(min(M, bm), meta["VR"]) * (bn // (meta["VC"] or bn)),
            )
        ](
            P,
            As,
            Bs,
            C,
            M,
            N,
            np,
            groups,
            128,
            bm,
            bn,
            triton.next_power_of_2(groups),
        )
    return C


def _stream_matmul(A, B, As, Bs, M, N, K, output_dtype):
    # Bounded tiles keep per-core UB state and the 20-worker scratch small.
    # Both matrix operands remain INT8; only partials/scales use Vector FP32.
    bm = _stream_block_m(M, triton.cdiv(K, 128))
    mp = triton.cdiv(M, bm) * bm
    np = triton.cdiv(N, 128) * 128
    kp = triton.cdiv(K, 128) * 128
    C = torch.empty(A.shape[:-1] + (N,), device=A.device, dtype=output_dtype)
    P = torch.empty((20 * bm * 128,), device=A.device, dtype=torch.int32)
    with torch_device_fn.device(A.device):
        ap, bp = _pad_group_inputs(A, B, M, N, K, mp, np, kp)
        _w8a8_block_int8_stream[(20,)](
            ap,
            bp,
            As,
            Bs,
            P,
            C,
            mp,
            np,
            kp,
            WORKERS=20,
            RG=triton.next_power_of_2(kp // 128),
            MR=M,
            NR=N,
            PRELOAD=kp // 128 >= 4,
        )
    return C


def w8a8_block_int8_matmul(
    A: torch.Tensor,
    B: torch.Tensor,
    As: torch.Tensor,
    Bs: torch.Tensor,
    block_size: list[int],
    output_dtype: torch.dtype = torch.float16,
) -> torch.Tensor:
    """Block-scaled INT8 A @ B.T; inputs are already quantized.

    Every K group is accumulated in INT32, scaled and accumulated in FP32.
    Split-K partials also remain FP32 until the final reduction.
    """
    if A.ndim < 2 or B.ndim != 2 or As.ndim != A.ndim or Bs.ndim != 2:
        raise ValueError("A/As must have rank >= 2, B/Bs rank 2")
    if A.device.type != "npu" or any(t.device != A.device for t in (B, As, Bs)):
        raise ValueError("all inputs must be on the same Ascend device")
    if A.dtype != torch.int8 or B.dtype != torch.int8:
        raise NotImplementedError("A and B must be int8")
    if As.dtype != torch.float32 or Bs.dtype != torch.float32:
        raise NotImplementedError("scales must be float32")
    if any(t.requires_grad for t in (A, B, As, Bs)):
        raise NotImplementedError("w8a8_block_int8_matmul is inference-only")
    if output_dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise NotImplementedError("output_dtype must be float16, bfloat16 or float32")
    if len(block_size) != 2 or any(type(v) is not int or v <= 0 for v in block_size):
        raise ValueError("block_size must contain two positive integers")
    group_n, group_k = block_size
    if group_k not in (32, 64, 128, 256):
        raise NotImplementedError("block_k must be 32, 64, 128 or 256")
    if not all(t.is_contiguous() for t in (A, B, As, Bs)):
        raise NotImplementedError("inputs must be contiguous")
    K = A.shape[-1]
    M = 1
    for size in A.shape[:-1]:
        M *= size
    N = B.shape[0]
    groups = triton.cdiv(K, group_k)
    if B.shape[-1] != K:
        raise ValueError("A and B must have the same K dimension")
    if As.shape != A.shape[:-1] + (groups,):
        raise ValueError("As has an invalid block-scale shape")
    if Bs.shape != (triton.cdiv(N, group_n), groups):
        raise ValueError("Bs has an invalid block-scale shape")
    # General kernels mask tails; the group-parallel path zero-pads its input.
    # An empty K runs zero iterations and writes 0.
    if M == 0 or N == 0:
        return torch.empty(A.shape[:-1] + (N,), device=A.device, dtype=output_dtype)
    wide_offsets = max(M * K, N * K, M * N) > 2**31
    if (
        group_n == group_k == 128
        and 0 < groups <= 64
        and not wide_offsets
        and _has_ascend_dsa()
    ):
        pipeline_eligible = N % 128 == K % 128 == 0 and groups >= 4
        # Group-major scales avoid transposing each Vector tile. Keep the
        # existing direct-load choices before considering the workspace cap.
        narrow_direct = N == 512 and M >= 1024 and K >= 4096
        scale_pipeline = (
            (M >= 33 and N >= 3072 and K >= 1024)
            or (M >= 17 and N == 4608 and K >= 6144)
            or (M >= 129 and N >= 1024 and K >= 1024)
            or narrow_direct
        )
        if pipeline_eligible and scale_pipeline:
            layout = _pipeline_layout(
                M,
                N,
                K,
                True,
                direct_a=narrow_direct,
                direct_b=M <= 1152 and K >= 4096 and not narrow_direct,
            )
            if layout is not None:
                return _pipelined_matmul(
                    A,
                    B,
                    As,
                    Bs,
                    M,
                    N,
                    K,
                    output_dtype,
                    scale_major=True,
                    direct_a=layout[0],
                    direct_b=layout[1],
                )
        if (
            pipeline_eligible
            and N >= 512
            and not (M == 64 and N <= 1536)
            and (
                (M >= 129 and groups >= 16)
                or M >= 1024
                or (M > 32 and N >= 1024 and groups >= 24)
            )
        ):
            layout = _pipeline_layout(M, N, K, False)
            if layout is not None:
                return _pipelined_matmul(
                    A,
                    B,
                    As,
                    Bs,
                    M,
                    N,
                    K,
                    output_dtype,
                    direct_a=layout[0],
                    direct_b=layout[1],
                )
        if N == 128 and M > 128 and 4096 <= K <= 8192:
            if M <= 768 and _group_workspace_bytes(M, N, K) <= _GROUP_WORKSPACE_LIMIT:
                return _grouped_matmul(A, B, As, Bs, M, N, K, output_dtype)
            if _stream_workspace_bytes(M, N, K) <= _TLE_WORKSPACE_LIMIT:
                return _stream_matmul(A, B, As, Bs, M, N, K, output_dtype)
        if (
            M >= 32
            and N >= 512
            and (1 < groups <= 2 or (groups > 2 and M >= 65 and (M > 128 or N >= 1024)))
            and _stream_workspace_bytes(M, N, K) <= _TLE_WORKSPACE_LIMIT
        ):
            return _stream_matmul(A, B, As, Bs, M, N, K, output_dtype)
        if (
            M <= 128
            and (M > 1 or (N >= 256 and K >= 1024))
            and _group_workspace_bytes(M, N, K) <= _GROUP_WORKSPACE_LIMIT
        ):
            return _grouped_matmul(A, B, As, Bs, M, N, K, output_dtype)
    # Keep temporary storage bounded. Split selection is tuned together with
    # its reduction via the post-hook, rather than timing partial GEMM alone.
    if K >= 4096 and M <= 128 and N <= 1536 and M * N <= 65536:
        return _splitk_matmul(A, B, As, Bs, M, N, K, group_n, group_k, output_dtype)
    C = torch.empty(A.shape[:-1] + (N,), device=A.device, dtype=output_dtype)
    with torch_device_fn.device(A.device):
        # The shared GEMV tuning key is (N, K). Keep its K group fixed;
        # other group sizes use the fully keyed small-M path.
        if M == 1 and group_k == 128:
            _w8a8_block_int8_gemv_kernel_tuned[
                lambda meta: (triton.cdiv(N, meta["BLOCK_N"]),)
            ](
                A,
                B,
                C,
                As,
                Bs,
                N,
                K,
                1,
                1,
                K,
                1,
                groups,
                1,
                GROUP_N=group_n,
                GROUP_K=group_k,
                WIDE_OFFSETS=wide_offsets,
            )
        else:
            entry = (
                _w8a8_block_int8_kernel_swap
                if M <= 16
                else _w8a8_block_int8_kernel_general
            )
            entry[
                lambda meta: (
                    triton.cdiv(M, meta["BLOCK_M"]) * triton.cdiv(N, meta["BLOCK_N"]),
                    1,
                )
            ](
                A,
                B,
                C,
                As,
                Bs,
                M,
                N,
                K,
                K,
                1,
                1,
                K,
                N,
                1,
                groups,
                1,
                groups,
                1,
                GROUP_N=group_n,
                GROUP_K=group_k,
                BLOCK_K=group_k,
                SPLITS=1,
                WIDE_OFFSETS=wide_offsets,
            )
    return C
