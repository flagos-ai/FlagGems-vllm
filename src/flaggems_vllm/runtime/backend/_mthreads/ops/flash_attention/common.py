# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import lru_cache

import torch
import triton
import triton.language as tl


def validate_inputs(q, k, v, cuq, cuk, usedk, table, out, alibi, maxq, maxk):
    """Validate metadata only; length/index values remain the caller's contract."""
    if q.device.type != "musa":
        raise ValueError("MThreads FlashAttention requires MUSA tensors")
    if q.dtype not in (torch.float16, torch.bfloat16):
        raise NotImplementedError("MThreads FlashAttention supports FP16 and BF16")
    if q.ndim != 3 or k.ndim != (4 if table is not None else 3):
        raise ValueError("Invalid query or KV rank")
    if k.shape != v.shape or k.dtype != q.dtype or v.dtype != q.dtype:
        raise ValueError("Q/K/V must have matching dtype and K/V shape")
    for tensor in (q, k, v):
        if tensor.device != q.device:
            raise ValueError("Q/K/V must use the same device")
        if tensor.stride(-1) != 1:
            raise NotImplementedError("Last dimension must have stride one")
    if q.shape[-1] != k.shape[-1] or not 0 < q.shape[-1] <= 256 or q.shape[-1] % 8:
        raise ValueError("Head dimensions must match and be multiples of 8 up to 256")
    if k.shape[-2] == 0 or q.shape[1] == 0 or q.shape[1] % k.shape[-2]:
        raise ValueError("KV heads must divide query heads")
    if not isinstance(maxq, int) or not isinstance(maxk, int) or min(maxq, maxk) < 0:
        raise ValueError("Maximum sequence lengths must be nonnegative Python integers")
    if q.shape[0] and maxq == 0:
        raise ValueError("Nonempty query requires a positive maximum length")
    if cuq is None or cuq.ndim != 1 or cuq.numel() < 1:
        raise ValueError("cu_seqlens_q must contain batch_size + 1 entries")
    batch = cuq.numel() - 1
    if q.shape[0] and batch == 0:
        raise ValueError("Nonempty query requires at least one sequence")
    if table is not None:
        if cuk is not None or usedk is None:
            raise ValueError("Paged KV requires seqused_k and no cu_seqlens_k")
        if k.shape[1] == 0 or table.ndim != 2 or table.shape[0] != batch:
            raise ValueError("Invalid page table or page size")
        if table.shape[1] * k.shape[1] < maxk or usedk.shape != (batch,):
            raise ValueError("Page table capacity or seqused_k shape is invalid")
    elif cuk is None or usedk is not None or cuk.shape != (batch + 1,):
        raise ValueError("Nonpaged KV requires cu_seqlens_k and no seqused_k")
    for tensor in (cuq, cuk, usedk, table):
        if tensor is not None and (
            tensor.device != q.device
            or tensor.dtype != torch.int32
            or (tensor.ndim == 1 and not tensor.is_contiguous())
            or tensor.stride(-1) != 1
        ):
            raise ValueError("Sequence metadata must be int32 on the query device")
    if out is not None:
        if (
            out.shape != q.shape
            or out.dtype != q.dtype
            or out.device != q.device
            or out.stride(-1) != 1
            or not out.is_contiguous()
        ):
            raise ValueError("out must be contiguous with the query shape/dtype/device")
        # Cross-row aliasing can race between CTAs, including paged cache writes.
        for tensor in (q, k, v):
            if (
                out.numel()
                and tensor.numel()
                and (
                    out.untyped_storage().data_ptr()
                    == tensor.untyped_storage().data_ptr()
                )
            ):
                raise ValueError("out must not alias Q/K/V storage")
    if alibi is not None and (
        alibi.shape not in ((q.shape[1],), (batch, q.shape[1]))
        or alibi.dtype != torch.float32
        or alibi.device != q.device
        or alibi.stride(-1) != 1
    ):
        raise ValueError("ALiBi must be FP32 with shape [Hq] or [batch,Hq]")


_TLE = (
    "gpu.alloc",
    "gpu.copy",
    "gpu.local_ptr",
    "gpu.alloc_barriers",
    "gpu.barrier_wait",
    "gpu.wgmma",
    "gpu.wgmma_wait",
)


def registered_primitives(extension):
    """Support both public FlagTree capability APIs without guessing names."""
    if hasattr(extension, "supported_primitives"):
        return extension.supported_primitives("mthreads")
    return extension.get_supported_primitives("mthreads")


def supports_primitives(extension, language, names):
    supported = registered_primitives(extension)
    for name in names:
        # Unknown names can pass the capability query; require registration too.
        if name not in supported:
            return False
        if hasattr(extension, "is_primitive_supported"):
            if not extension.is_primitive_supported("mthreads", name):
                return False
        elif not extension.is_tle_supported(name):
            return False
        value = language
        for component in name.split("."):
            value = getattr(value, component)
    return True


@lru_cache(None)
def supports_tle():
    try:
        import triton.experimental.tle as extension
        import triton.experimental.tle.language as language
        from triton.tools.tensor_descriptor import TensorDescriptor  # noqa: F401

        return supports_primitives(extension, language, _TLE)
    except (ImportError, AttributeError, OSError, TypeError):
        return False


@lru_cache(None)
def supports_warp_tle():
    """Require public support for captured roots and paired partition sync."""
    if not supports_tle():
        return False
    try:
        import triton.experimental.tle as extension
        import triton.experimental.tle.language as language
        from triton.backends.mthreads.compiler import MUSAOptions
        from triton.experimental.tle.language.gpu import mthreads

        return (
            supports_primitives(
                extension, language, ("gpu.warp_specialize", "gpu.barrier_arrive")
            )
            and mthreads.MTHREADS_TLE_DYNAMIC_PARTITION_SYNC_VERSION >= 1
            and mthreads.MTHREADS_TLE_16_WARP_PERSISTENT_VERSION >= 1
            and "tme_issue_warp" in MUSAOptions.__dataclass_fields__
        )
    except (ImportError, AttributeError, OSError, TypeError):
        return False


_recorder = ContextVar("mthreads_attention_compile_recorder", default=None)
_config = ContextVar("mthreads_attention_config", default=None)
_call_info = ContextVar("mthreads_attention_call_info", default=None)


def launch(kernel, grid, *args, **kwargs):
    recorder = _recorder.get()
    if recorder is not None:
        result = kernel.warmup(*args, grid=grid, **kwargs)
    else:
        result = kernel[grid](*args, **kwargs)
    if recorder is not None:
        result._init_handles()
        recorder.append(result)
    return result


@contextmanager
def compile_only():
    kernels = []
    token = _recorder.set(kernels)
    try:
        yield kernels
    finally:
        _recorder.reset(token)


def is_compiling():
    return _recorder.get() is not None


@contextmanager
def use_config(config):
    token = _config.set(config)
    try:
        yield
    finally:
        _config.reset(token)


def current_config():
    return _config.get()


@contextmanager
def capture_call():
    info = {}
    token = _call_info.set(info)
    try:
        yield info
    finally:
        _call_info.reset(token)


def record_call(problem, default, key):
    info = _call_info.get()
    if info is not None:
        info.update(problem=problem, default=default, key=key)


def cache_extent(k, table, maxk=None, tile=64):
    capacity = table.shape[1] * k.shape[1]
    upper = capacity if maxk is None else min(capacity, maxk)
    return max(tile, triton.cdiv(upper, tile) * tile) if capacity else 0


@triton.jit
def gather_cache_kernel(
    K,
    V,
    KC,
    VC,
    TABLE,
    USEDK,
    HK: tl.constexpr,
    D: tl.constexpr,
    PAGE: tl.constexpr,
    KP: tl.constexpr,
    KS: tl.constexpr,
    KH: tl.constexpr,
    VP: tl.constexpr,
    VS: tl.constexpr,
    VH: tl.constexpr,
    TS: tl.constexpr,
    NK: tl.constexpr,
    PERMUTE: tl.constexpr = False,
    KVTILE: tl.constexpr = 64,
    BN: tl.constexpr = 32,
    BD: tl.constexpr = 64,
    NORM=None,
):
    block, bh, db = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    batch, head = bh // HK, bh % HK
    length = tl.load(USEDK + batch)
    if NORM is not None:
        tl.static_assert(BD == D)
        # Classifiers read all norm slots, including those beyond seqused_k.
        tl.store(NORM + bh * tl.cdiv(NK, BN) + block, 0.0)
    # Zero-pad the last MMA tile to avoid 0 * NaN in PV.
    if block * BN < tl.cdiv(length, KVTILE) * KVTILE:
        cols = block * BN + tl.arange(0, BN)
        vcols = cols
        if PERMUTE:
            vcols = (
                cols // KVTILE * KVTILE + cols % 8 * (KVTILE // 8) + cols % KVTILE // 8
            )
        dims = db * BD + tl.arange(0, BD)
        page = tl.load(TABLE + batch * TS + cols // PAGE, cols < length, 0)
        ko = page.to(tl.int64) * KP + cols % PAGE * KS + head * KH
        vo = page.to(tl.int64) * VP + cols % PAGE * VS + head * VH
        mask = (cols[:, None] < length) & (dims[None, :] < D)
        key = tl.load(K + ko[:, None] + dims[None, :], mask, 0)
        value = tl.load(V + vo[:, None] + dims[None, :], mask, 0)
        if NORM is not None:
            fp32 = key.to(tl.float32)
            norm = tl.max(tl.sum(fp32 * fp32, 1), 0)
            tl.store(NORM + bh * tl.cdiv(NK, BN) + block, norm)
        output_mask = (cols[:, None] < NK) & (dims[None, :] < D)
        tl.store(
            KC + (bh * D + dims[None, :]).to(tl.int64) * NK + cols[:, None],
            key,
            output_mask,
        )
        tl.store(
            VC + (bh * NK + vcols[:, None]).to(tl.int64) * D + dims[None, :],
            value,
            output_mask,
        )


gather_norm_kernel = gather_cache_kernel


def gather_norm_cache(k, v, table, usedk, maxk, tile, gather_tile, gather_warps):
    """Stage fresh strided KV and norms for each invocation and Graph replay."""
    batch, hk, dim = table.shape[0], k.shape[2], k.shape[3]
    nk = cache_extent(k, table, maxk, tile)
    kc = torch.empty((batch * hk * dim, nk), device=k.device, dtype=k.dtype)
    vc = torch.empty((batch * hk * nk, dim), device=v.device, dtype=v.dtype)
    norms = torch.empty(
        (batch * hk, triton.cdiv(nk, gather_tile)), device=k.device, dtype=torch.float32
    )
    launch(
        gather_norm_kernel,
        (triton.cdiv(nk, gather_tile), batch * hk, 1),
        k,
        v,
        kc,
        vc,
        table,
        usedk,
        hk,
        dim,
        k.shape[1],
        *k.stride()[:3],
        *v.stride()[:3],
        table.stride(0),
        nk,
        True,
        tile,
        BN=gather_tile,
        BD=dim,
        NORM=norms,
        num_warps=gather_warps,
        num_stages=1,
    )
    return kc, vc, norms, nk


@triton.jit
def norm_keys(
    K,
    TABLE,
    USED,
    NORM,
    HK: tl.constexpr,
    NT: tl.constexpr,
    KP: tl.constexpr,
    KS: tl.constexpr,
    KH: tl.constexpr,
    TS: tl.constexpr,
    PAGE: tl.constexpr,
):
    (tile, bh) = (tl.program_id(0), tl.program_id(1))
    (b, h) = (bh // HK, bh % HK)
    n = tile * 32 + tl.arange(0, 32)
    d = tl.arange(0, 256)
    length = tl.load(USED + b)
    page = tl.load(TABLE + b * TS + n // PAGE, n < length, 0)
    key = tl.load(
        K
        + page[:, None].to(tl.int64) * KP
        + n[:, None] % PAGE * KS
        + h * KH
        + d[None, :],
        n[:, None] < length,
        0,
    ).to(tl.float32)
    n2 = tl.max(tl.sum(key * key, 1), 0)
    tl.store(NORM + bh * NT + tile, n2)


def prepare_key_norms(k, table, used, maxk=None):
    tiles = triton.cdiv(cache_extent(k, table, maxk, 32), 32)
    heads = table.shape[0] * k.shape[2]
    norms = torch.empty((heads, tiles), device=k.device, dtype=torch.float32)
    launch(
        norm_keys,
        ((tiles, heads)),
        k,
        table,
        used,
        norms,
        k.shape[2],
        tiles,
        *k.stride()[:3],
        table.stride(0),
        k.shape[1],
        num_warps=4,
        num_stages=1,
    )
    return norms, tiles


@triton.jit
def compact_tile_coords(
    task,
    cuq,
    BATCH: tl.constexpr,
    BB: tl.constexpr,
    BM: tl.constexpr,
    HEAD_PACK: tl.constexpr,
):
    bids = tl.arange(0, BB)
    starts = tl.load(cuq + bids, bids < BATCH, 0)
    ends = tl.load(cuq + bids + 1, bids < BATCH, 0)
    counts = tl.where(bids < BATCH, tl.cdiv((ends - starts) * HEAD_PACK, BM), 0)
    prefix = tl.cumsum(counts)
    before = prefix - counts
    hit = (bids < BATCH) & (task >= before) & (task < prefix)
    batch = tl.sum(tl.where(hit, bids, 0), 0)
    tile = tl.sum(tl.where(hit, task - before, 0), 0)
    valid = task < tl.sum(counts, 0)
    return batch, tile, valid


_TARGET_SPLIT_CTAS = 4 * 60  # Four waves across the S5000's 60 MPs.
_MAX_PARTIAL_BYTES = 64 * 1024 * 1024


@dataclass(frozen=True)
class AttentionPlan:
    family: str
    block_m: int
    block_n: int
    num_warps: int = 4
    num_stages: int = 1
    num_splits: int = 1
    head_pack: int = 1


def select_plan(
    max_seqlen_q,
    head_groups,
    *,
    max_seqlen_k=0,
    total_q=0,
    num_heads=0,
    batch_size=1,
    head_size=0,
):
    """A conservative heuristic seed for every exact-shape search space."""
    if max_seqlen_k >= 8192 and 0 < total_q <= 256 and max_seqlen_q <= 256:
        packed = max_seqlen_q == 1 and head_groups <= 16
        ctas = (
            batch_size * (num_heads // head_groups)
            if packed
            else max(1, (total_q + 31) // 32) * num_heads
        )
        target = max(2, (_TARGET_SPLIT_CTAS + ctas - 1) // ctas)
        splits = min(32, 1 << (target - 1).bit_length())
        bytes_per_split = total_q * num_heads * (head_size + 1) * 4
        splits = min(splits, _MAX_PARTIAL_BYTES // max(1, bytes_per_split))
        # Share one KV tile across grouped heads for short queries.
        # Long prefill retains its separate scheduling policy.
        head_pack = 8 if head_groups == 8 and not packed else 1
        if head_groups == 4 and head_size == 256 and not packed:
            head_pack = 4
        if splits >= 2:
            return AttentionPlan(
                "split_decode" if packed else "split_kv",
                16 if packed else 32,
                32,
                num_splits=splits,
                head_pack=head_pack,
            )
    if max_seqlen_q == 1 and head_groups <= 16:
        return AttentionPlan("packed_decode", 16, 32)
    rectangular_tiles = batch_size * ((max_seqlen_q + 31) // 32)
    compact_upper = (total_q + 31) // 32 + batch_size - 1
    if 16 <= batch_size <= 128 and rectangular_tiles > 1.5 * compact_upper:
        return AttentionPlan("compact", 32, 32)
    return AttentionPlan("direct", 32, 32)


@lru_cache(None)
def native_exp2_options():
    """Use public native-exp2 options when the installed backend exposes them."""
    try:
        from triton.backends.mthreads.compiler import MUSAOptions

        fields = MUSAOptions.__dataclass_fields__
        if {"exp2_vector_width", "exp2_native"} <= fields.keys():
            return {"exp2_vector_width": 4, "exp2_native": True}
    except (ImportError, AttributeError):
        pass
    return {}
