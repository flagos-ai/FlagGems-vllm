# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""TLE capability checks, launch options, and bounded LRU weight cache for Ascend Marlin MoE."""

import ctypes
import os
import shutil
import weakref
from collections import OrderedDict, defaultdict
from dataclasses import fields
from functools import lru_cache
from operator import attrgetter
from pathlib import Path
from threading import RLock
from typing import NamedTuple

import torch
import triton
import triton.language as tl

from flaggems_vllm.utils.triton_version_utils import has_triton_tle_attrs

try:
    import triton.experimental.tle as tle_api
except (AttributeError, ImportError):
    tle_api = None

try:
    import triton.experimental.tle.language.raw as tle_raw
except (AttributeError, ImportError):
    tle_raw = None

try:
    from triton.experimental.tle import is_tle_supported
except (ImportError, AttributeError, RuntimeError):
    is_tle_supported = None

tle = tle_api

GROUP_SIZE = 128
# Per-device LRU cap for repacked integer weights + grouped scales (holds the
# largest single MoE layer, e.g. DeepSeek-V3 INT8 ~10.5 GiB, without thrashing
# while preventing unbounded multi-layer HBM growth).
WEIGHT_CACHE_BYTES = 12 << 30
WEIGHT_CACHE_ENTRIES = 8

# Features registered in stock FlagTree's Ascend TLE capability table.
REGISTERED_TLE_FEATURES = (
    "scope",
    "dsa.alloc",
    "dsa.copy",
    "dsa.extract_slice",
    "dsa.hint",
    "dsa.subview",
    "dsa.to_tensor",
)

# Ascend sync/sub_vec_id/raw primitives exist in stock FlagTree but are outside
# the default is_tle_supported() registry on releases without FlagTree#1805.
TLE_COMMON_FEATURES = (
    *REGISTERED_TLE_FEATURES,
    "dsa.ascend.sync_block_wait",
    "dsa.ascend.sync_block_set",
    "dsa.ascend.sync_block_all",
    "dsa.ascend.sub_vec_id",
)


def marlin_scale_shapes(experts, hidden, intermediate, group_size):
    """Output-major gate/up and down scale banks; -1 means one scale per channel."""
    return (
        (experts, 2 * intermediate, 1 if group_size == -1 else hidden // group_size),
        (experts, hidden, 1 if group_size == -1 else intermediate // group_size),
    )


@lru_cache(maxsize=1)
def no_auto_blockify_kwargs() -> dict:
    """Disable AutoBlockify per launch without mutating process-global os.environ."""
    try:
        from triton.backends.ascend.compiler import NPUOptions

        if any(field.name == "enable_auto_blockify" for field in fields(NPUOptions)):
            return {"enable_auto_blockify": False}
    except (ImportError, TypeError):
        pass
    return {}


def resolve_device_index(device: torch.device) -> int:
    return torch.npu.current_device() if device.index is None else device.index


def tensor_data_ptr(tensor):
    """Return tensor.data_ptr() for real tensors, or None for host-only stubs."""
    try:
        return tensor.data_ptr()
    except AttributeError:
        return None


@lru_cache(maxsize=1)
def supports_cann91_pipeline():
    """The expert-panel and split narrow projection schedules require CANN 9.1+."""
    try:
        from torch_npu.npu.utils import get_cann_version

        version = get_cann_version()
    except (ImportError, RuntimeError, AttributeError, OSError):
        return False
    if not version:
        return False
    parts = []
    for part in str(version).split(".")[:2]:
        digits = "".join(ch for ch in part if ch.isdigit())
        if not digits:
            return False
        parts.append(int(digits))
    return len(parts) == 2 and tuple(parts) >= (9, 1)


@lru_cache(maxsize=2)
def check_tle_support(bits: int) -> None:
    if tle_api is None:
        raise NotImplementedError("Ascend fused_marlin_moe requires Triton TLE support")
    if is_tle_supported is not None and not is_tle_supported(REGISTERED_TLE_FEATURES):
        raise NotImplementedError(
            f"Ascend Marlin MoE requires TLE primitives {REGISTERED_TLE_FEATURES}"
        )
    attrs = (
        *TLE_COMMON_FEATURES,
        "dsa.ascend.L1",
        "dsa.ascend.UB",
        "dsa.ascend.PIPE.PIPE_MTE2",
        "dsa.ascend.PIPE.PIPE_MTE3",
        "dsa.ascend.PIPE.PIPE_FIX",
    )
    if bits == 4:
        attrs += ("raw.call",)
    for name in attrs:
        namespace = tle_raw if name == "raw.call" else tle_api
        try:
            attrgetter("call" if name == "raw.call" else name)(namespace)
        except AttributeError as error:
            raise NotImplementedError(f"Missing TLE primitive {name}") from error
    if bits == 4 and not supports_raw_decode():
        try:
            from triton.experimental.tle.language.dsa.ascend.custom_ops import (
                cast_int4_to_fp16,
            )
        except ImportError as error:
            raise NotImplementedError(
                "Ascend INT4 Marlin MoE requires raw decode or ascend_cast_int4_to_fp16"
            ) from error
        if cast_int4_to_fp16 is None:
            raise NotImplementedError(
                "Ascend INT4 Marlin MoE requires raw decode or ascend_cast_int4_to_fp16"
            )


@lru_cache(maxsize=32)
def weight_cache_offset(device_index: int) -> int:
    """Return the device's non-allocating GM alias for streaming packed weights."""
    if device_index is None:
        device_index = torch.npu.current_device()
    try:
        query = ctypes.CDLL("libruntime.so").rtGetL2CacheOffset
    except (OSError, AttributeError):
        return 0
    query.argtypes = [ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint64)]
    query.restype = ctypes.c_int
    offset = ctypes.c_uint64()
    # CANN maps the user-visible index to the driver device internally.
    with torch.npu.device(device_index):
        status = query(device_index, ctypes.byref(offset))
    return offset.value if status == 0 else 0


@triton.jit(do_not_specialize=["N", "K", "TASKS"])
def prepare_packed_kernel(
    W,
    S,
    Q,
    T,
    N,
    K,
    BN: tl.constexpr,
    TASKS,
    BITS: tl.constexpr,
    K_MAJOR: tl.constexpr,
):
    PACK: tl.constexpr = 8 // BITS
    BYTES: tl.constexpr = 128 // PACK
    groups = K // 128
    tiles_n = tl.cdiv(N, BN)
    n64 = tl.full((), 0, tl.int64) + N
    k_pack64 = tl.full((), 0, tl.int64) + (K // PACK)
    groups64 = tl.full((), 0, tl.int64) + groups
    for pid in range(tl.program_id(0), TASKS, tl.num_programs(0)):
        pn = pid % tiles_n
        g = ((pid // tiles_n) % groups).to(tl.int64)
        # Packed expert weights can exceed 2 GiB; widen before address products.
        e = (pid // (tiles_n * groups)).to(tl.int64)
        ns = pn * BN + tl.arange(0, BN)
        kh = tl.arange(0, BYTES)
        v = tl.load(
            W
            + (e * n64 + ns[:, None].to(tl.int64)) * k_pack64
            + g * BYTES
            + kh[None, :],
            ns[:, None] < N,
            other=0,
        )
        if K_MAJOR:
            # Store signed INT8 in contiguous (128, 256) K-major banks per N256 panel.
            group_base = (e * groups64 + g) * n64 * 128
            bank = group_base + (pn // (256 // BN)) * (128 * 256)
            tl.store(
                Q + bank + kh[:, None] * 256 + (ns % 256)[None, :],
                tl.trans((v ^ 0x80).to(tl.int8, bitcast=True)),
            )
        else:
            tl.store(
                Q
                + ((e * groups64 + g) * n64 + ns[:, None].to(tl.int64)) * BYTES
                + kh[None, :],
                v ^ (0x88 if BITS == 4 else 0x80),
                ns[:, None] < N,
            )
        s = tl.load(S + (e * n64 + ns.to(tl.int64)) * groups64 + g, ns < N, other=0)
        tl.store(T + (e * groups64 + g) * n64 + ns.to(tl.int64), s, ns < N)


class _CachedWeightBank(NamedTuple):
    weight_ref: weakref.ref
    scale_ref: weakref.ref
    meta: tuple
    packed: torch.Tensor
    grouped_scale: torch.Tensor
    stream_id: int
    ready: object
    nbytes: int


class _WeightCache:
    """Thread-safe per-device bounded LRU cache for repacked integer weight banks."""

    def __init__(
        self,
        max_bytes: int = WEIGHT_CACHE_BYTES,
        max_entries: int = WEIGHT_CACHE_ENTRIES,
    ):
        self.banks = defaultdict(OrderedDict)
        self.lock = RLock()
        self.max_bytes = max_bytes
        self.max_entries = max_entries

    def clear(self):
        with self.lock:
            self.banks.clear()

    def _trim(self, banks: OrderedDict, required: int):
        used = sum(entry.nbytes for entry in banks.values())
        while banks and (
            len(banks) >= self.max_entries or used + required > self.max_bytes
        ):
            _, evicted = banks.popitem(last=False)
            used -= evicted.nbytes

    def get(self, dev_idx: int, key: tuple, weight, scale, meta: tuple, stream_id: int):
        with self.lock:
            banks = self.banks[dev_idx]
            entry = banks.get(key)
            if (
                entry is not None
                and entry.weight_ref() is weight
                and entry.scale_ref() is scale
                and entry.meta == meta
            ):
                banks.move_to_end(key)
            else:
                banks.pop(key, None)
                return None
        if entry.stream_id != stream_id:
            stream = torch.npu.current_stream(weight.device)
            stream.wait_event(entry.ready)
            entry.packed.record_stream(stream)
            entry.grouped_scale.record_stream(stream)
        return entry.packed, entry.grouped_scale

    def put(
        self,
        dev_idx: int,
        key: tuple,
        weight: torch.Tensor,
        scale: torch.Tensor,
        meta: tuple,
        packed: torch.Tensor,
        grouped_scale: torch.Tensor,
        stream_id: int,
    ):
        size = packed.nbytes + grouped_scale.nbytes
        if size > self.max_bytes:
            return
        ready = torch.npu.Event()
        ready.record(torch.npu.current_stream(weight.device))

        def release(ref):
            with self.lock:
                banks = self.banks.get(dev_idx)
                if banks is None:
                    return
                current = banks.get(key)
                if current is not None and (
                    current.weight_ref is ref or current.scale_ref is ref
                ):
                    del banks[key]

        w_ref = weakref.ref(weight, release)
        s_ref = weakref.ref(scale, release)
        with self.lock:
            banks = self.banks[dev_idx]
            banks.pop(key, None)
            self._trim(banks, size)
            banks[key] = _CachedWeightBank(
                w_ref, s_ref, meta, packed, grouped_scale, stream_id, ready, size
            )


_WEIGHT_CACHE = _WeightCache()


def prepare_weights(
    weight: torch.Tensor, scale: torch.Tensor, bits: int = 4, k_major: bool = False
):
    """Repack integer weights and group scales with bounded per-device LRU caching."""
    cacheable = not (weight.is_inference() or scale.is_inference())
    if cacheable:
        try:
            w_version = weight._version
            s_version = scale._version
        except RuntimeError:
            cacheable = False
            w_version = s_version = None
    else:
        w_version = s_version = None
    dev_idx = resolve_device_index(weight.device)
    stream_id = torch.npu.current_stream(weight.device).npu_stream
    key = (bits, k_major, id(weight), id(scale))
    meta = (
        bits,
        k_major,
        w_version,
        s_version,
        weight.data_ptr(),
        scale.data_ptr(),
        tuple(weight.shape),
        tuple(scale.shape),
        weight.dtype,
        scale.dtype,
    )
    if cacheable:
        hit = _WEIGHT_CACHE.get(dev_idx, key, weight, scale, meta, stream_id)
        if hit is not None:
            return hit

    expert_count, output_features, packed_k = weight.shape
    hidden_size = packed_k * (8 // bits)
    group_count = hidden_size // GROUP_SIZE
    packed_group = GROUP_SIZE // (8 // bits)
    tile_n = 32
    packed_shape = (
        (expert_count, group_count, output_features // 256, 128, 256)
        if k_major
        else (expert_count, group_count, output_features, packed_group)
    )
    packed = torch.empty(
        packed_shape,
        device=weight.device,
        dtype=torch.int8 if k_major else torch.uint8,
    )
    grouped_scale = torch.empty(
        (expert_count, group_count, output_features),
        device=scale.device,
        dtype=scale.dtype,
    )
    tasks = expert_count * group_count * triton.cdiv(output_features, tile_n)
    prepare_packed_kernel[(min(tasks, 1024),)](
        weight,
        scale,
        packed,
        grouped_scale,
        output_features,
        hidden_size,
        tile_n,
        tasks,
        bits,
        k_major,
        **no_auto_blockify_kwargs(),
    )
    if cacheable:
        _WEIGHT_CACHE.put(
            dev_idx, key, weight, scale, meta, packed, grouped_scale, stream_id
        )
    return packed, grouped_scale


try:
    from triton.experimental.tle.raw import dialect

    @dialect(
        name="cann",
        file="marlin_dequant.cpp",
        extern_func_name="marlin_decode_64x256_v5",
        pipeline={"core": "vector", "pipe": "PIPE_V"},
        extra_buffers=(tl.float32, 16768),
    )
    def marlin_decode_64x256_v5(*args, **kwargs): ...

    @dialect(
        name="cann",
        file="marlin_dequant.cpp",
        extern_func_name="marlin_decode_64x256_bf16s_v5",
        pipeline={"core": "vector", "pipe": "PIPE_V"},
        extra_buffers=(tl.float32, 16768),
    )
    def marlin_decode_64x256_bf16s_v5(*args, **kwargs): ...

    @dialect(
        name="cann",
        file="marlin_dequant.cpp",
        extern_func_name="marlin_decode_32x256_v2",
        pipeline={"core": "vector", "pipe": "PIPE_V"},
        extra_buffers=(tl.float32, 16768),
    )
    def marlin_decode_32x256_v2(*args, **kwargs): ...

    @dialect(
        name="cann",
        file="marlin_dequant.cpp",
        extern_func_name="marlin_decode_nmajor_s8_v3",
        pipeline={"core": "vector", "pipe": "PIPE_V"},
        extra_buffers=(tl.float32, 8576),
    )
    def marlin_decode_nmajor_s8_v3(*args, **kwargs): ...

    @dialect(
        name="cann",
        file="marlin_dequant.cpp",
        extern_func_name="marlin_decode_nmajor_s4_v3",
        pipeline={"core": "vector", "pipe": "PIPE_V"},
        extra_buffers=(tl.float32, 8576),
    )
    def marlin_decode_nmajor_s4_v3(*args, **kwargs): ...

    @dialect(
        name="cann",
        file="marlin_dequant.cpp",
        extern_func_name="marlin_combine_bf16_v3",
        pipeline={"core": "vector", "pipe": "PIPE_MTE2"},
    )
    def marlin_combine_bf16_v3(*args, **kwargs): ...

    @dialect(
        name="cann",
        file="marlin_dequant.cpp",
        extern_func_name="marlin_combine_fp16_v3",
        pipeline={"core": "vector", "pipe": "PIPE_MTE2"},
    )
    def marlin_combine_fp16_v3(*args, **kwargs): ...

    @dialect(
        name="cann",
        file="marlin_dequant.cpp",
        extern_func_name="marlin_count_routes_v1",
        pipeline={"core": "vector", "pipe": "PIPE_MTE2"},
    )
    def marlin_count_routes_v1(*args, **kwargs): ...

    @dialect(
        name="cann",
        file="marlin_dequant.cpp",
        extern_func_name="marlin_pack_rows_v1",
        pipeline={"core": "vector", "pipe": "PIPE_MTE2"},
    )
    def marlin_pack_rows_v1(*args, **kwargs): ...

    @dialect(
        name="cann",
        file="marlin_dequant.cpp",
        extern_func_name="marlin_scatter_seg_v1",
        pipeline={"core": "vector", "pipe": "PIPE_MTE2"},
    )
    def marlin_scatter_seg_v1(*args, **kwargs): ...

    @dialect(
        name="cann",
        file="marlin_dequant.cpp",
        extern_func_name="marlin_cvt_bf16_to_f32_256_v1",
        pipeline={"core": "vector", "pipe": "PIPE_V"},
    )
    def marlin_cvt_bf16_to_f32_256_v1(*args, **kwargs): ...

except (AttributeError, ImportError, OSError, RuntimeError, TypeError, ValueError):
    marlin_decode_64x256_v5 = None
    marlin_decode_64x256_bf16s_v5 = None
    marlin_cvt_bf16_to_f32_256_v1 = None
    marlin_decode_32x256_v2 = None
    marlin_decode_nmajor_s8_v3 = None
    marlin_decode_nmajor_s4_v3 = None
    marlin_combine_bf16_v3 = None
    marlin_combine_fp16_v3 = None
    marlin_count_routes_v1 = None
    marlin_pack_rows_v1 = None
    marlin_scatter_seg_v1 = None


@lru_cache(maxsize=1)
def supports_raw_decode():
    if (
        marlin_decode_64x256_v5 is None
        or marlin_decode_64x256_bf16s_v5 is None
        or marlin_cvt_bf16_to_f32_256_v1 is None
        or marlin_decode_32x256_v2 is None
        or marlin_decode_nmajor_s8_v3 is None
        or marlin_decode_nmajor_s4_v3 is None
        or marlin_combine_bf16_v3 is None
        or marlin_combine_fp16_v3 is None
        or marlin_count_routes_v1 is None
        or marlin_pack_rows_v1 is None
        or marlin_scatter_seg_v1 is None
        or tle is None
        or tle_raw is None
    ):
        return False
    try:
        if is_tle_supported is not None and not is_tle_supported(
            ("scope", "dsa.alloc", "dsa.subview", "dsa.to_buffer", "dsa.to_tensor")
        ):
            return False
        if (
            not callable(tle_raw.call)
            or not has_triton_tle_attrs(("raw.call",))
            or marlin_decode_64x256_v5.extra_buffers != (tl.float32, 16768)
            or marlin_decode_64x256_bf16s_v5.extra_buffers != (tl.float32, 16768)
            or marlin_decode_32x256_v2.extra_buffers != (tl.float32, 16768)
            or marlin_decode_nmajor_s8_v3.extra_buffers != (tl.float32, 8576)
            or marlin_decode_nmajor_s4_v3.extra_buffers != (tl.float32, 8576)
        ):
            return False
    except (AttributeError, ImportError, OSError, RuntimeError, TypeError, ValueError):
        return False
    if not (Path(__file__).with_name("marlin_dequant.cpp")).is_file():
        return False
    ccec = os.environ.get("CCEC")
    if not ccec or not Path(ccec).is_file():
        ccec = shutil.which("ccec")
    if not ccec:
        directory = os.environ.get("TRITON_NPU_COMPILER_PATH")
        if not directory or not (Path(directory) / "ccec").is_file():
            return False
        ccec = Path(directory) / "ccec"
    linker = os.environ.get("LLVM_LINK")
    return bool(
        (linker and Path(linker).is_file())
        or Path(ccec).resolve().with_name("llvm-link").is_file()
        or shutil.which("llvm-link")
    )


@triton.jit
def decode_64x256(codes, scale):
    result = tle.dsa.to_tensor(
        tle.dsa.alloc([16384], tl.bfloat16, mem_addr_space=tle.dsa.ascend.UB)
    )
    return tle_raw.call(
        marlin_decode_64x256_v5, [codes, scale, result], output_indices=[2]
    )


@triton.jit
def decode_64x256_bf16s(codes, scale_bf16):
    result = tle.dsa.to_tensor(
        tle.dsa.alloc([16384], tl.bfloat16, mem_addr_space=tle.dsa.ascend.UB)
    )
    return tle_raw.call(
        marlin_decode_64x256_bf16s_v5, [codes, scale_bf16, result], output_indices=[2]
    )


@triton.jit
def cvt_bf16_to_f32_256(scale_bf16):
    result = tle.dsa.to_tensor(
        tle.dsa.alloc([256], tl.float32, mem_addr_space=tle.dsa.ascend.UB)
    )
    return tle_raw.call(
        marlin_cvt_bf16_to_f32_256_v1, [scale_bf16, result], output_indices=[1]
    )


@triton.jit
def decode_32x256(codes, scale):
    result = tle.dsa.to_tensor(
        tle.dsa.alloc([8192], tl.bfloat16, mem_addr_space=tle.dsa.ascend.UB)
    )
    return tle_raw.call(
        marlin_decode_32x256_v2, [codes, scale, result], output_indices=[2]
    )


@triton.jit
def decode_nmajor_s8(codes, scale, RB: tl.constexpr):
    result = tle.dsa.to_tensor(
        tle.dsa.alloc([RB * 128], tl.bfloat16, mem_addr_space=tle.dsa.ascend.UB)
    )
    out = tle_raw.call(
        marlin_decode_nmajor_s8_v3, [codes, scale, result], output_indices=[2]
    )
    return tl.reshape(out, (RB, 128))


@triton.jit
def decode_nmajor_s4(codes, scale, RB: tl.constexpr):
    result = tle.dsa.to_tensor(
        tle.dsa.alloc([RB * 128], tl.bfloat16, mem_addr_space=tle.dsa.ascend.UB)
    )
    out = tle_raw.call(
        marlin_decode_nmajor_s4_v3, [codes, scale, result], output_indices=[2]
    )
    return tl.reshape(out, (RB, 128))


@triton.jit
def raw_combine_rows(
    A,
    P,
    Inv,
    O,
    start_m,
    end_m,
    K,
    OUTPUT_STRIDE,
    T: tl.constexpr,
    HAS_INV: tl.constexpr,
    P_DTYPE: tl.constexpr,
    IS_BF16: tl.constexpr,
):
    scratch_ub = tle.dsa.alloc(
        (64, 512),
        dtype=tl.float32,
        mem_addr_space=tle.dsa.ascend.UB,
    )
    head_sub = tle.dsa.subview(scratch_ub, [0, 0], [1, 16], [1, 1])
    tle.dsa.to_buffer(tl.zeros((1, 16), dtype=tl.float32), bind_buffer=head_sub)
    scratch = tle.dsa.to_tensor(scratch_ub)

    a_bp = tl.make_block_ptr(A, (1 << 30, 1), (1, 1), (0, 0), (16, 1), (1, 0))
    p_bp = tl.make_block_ptr(P, (1 << 30, 1), (1, 1), (0, 0), (16, 1), (1, 0))
    inv_bp = tl.make_block_ptr(Inv, (1 << 30, 1), (1, 1), (0, 0), (16, 1), (1, 0))
    o_bp = tl.make_block_ptr(O, (1 << 30, 1), (1, 1), (0, 0), (16, 1), (1, 0))
    args = [
        a_bp,
        p_bp,
        inv_bp,
        o_bp,
        tl.full((), 0, tl.int64) + start_m,
        tl.full((), 0, tl.int64) + end_m,
        tl.full((), 0, tl.int64) + K,
        tl.full((), 0, tl.int64) + OUTPUT_STRIDE,
        tl.full((), T, tl.int64),
        tl.full((), 1 if HAS_INV else 0, tl.int64),
        tl.full((), P_DTYPE, tl.int64),
        scratch,
    ]
    if IS_BF16:
        tle_raw.call(marlin_combine_bf16_v3, args, output_indices=[])
    else:
        tle_raw.call(marlin_combine_fp16_v3, args, output_indices=[])


@triton.jit
def alloc_route_count_scratch():
    scratch_ub = tle.dsa.alloc(
        (40, 64),
        dtype=tl.int32,
        mem_addr_space=tle.dsa.ascend.UB,
    )
    head_sub = tle.dsa.subview(scratch_ub, [0, 0], [1, 16], [1, 1])
    tle.dsa.to_buffer(tl.zeros((1, 16), dtype=tl.int32), bind_buffer=head_sub)
    return tle.dsa.to_tensor(scratch_ub)


@triton.jit
def raw_count_routes(
    IDs,
    ChunkCounts,
    Inv,
    Offsets,
    chunk,
    R,
    E,
    BLOCK_B,
    BM,
    IS_I64,
    WRITE_OFFSETS,
    scratch,
):
    ids_bp = tl.make_block_ptr(IDs, (1 << 30, 1), (1, 1), (0, 0), (16, 1), (1, 0))
    cc_bp = tl.make_block_ptr(
        ChunkCounts, (1 << 30, 1), (1, 1), (0, 0), (16, 1), (1, 0)
    )
    inv_bp = tl.make_block_ptr(Inv, (1 << 30, 1), (1, 1), (0, 0), (16, 1), (1, 0))
    off_bp = tl.make_block_ptr(Offsets, (1 << 30, 1), (1, 1), (0, 0), (16, 1), (1, 0))
    tle_raw.call(
        marlin_count_routes_v1,
        [
            ids_bp,
            cc_bp,
            inv_bp,
            off_bp,
            tl.full((), 0, tl.int64) + chunk,
            tl.full((), 0, tl.int64) + R,
            tl.full((), 0, tl.int64) + E,
            tl.full((), 0, tl.int64) + BLOCK_B,
            tl.full((), 0, tl.int64) + BM,
            tl.full((), 0, tl.int64) + IS_I64,
            tl.full((), 0, tl.int64) + WRITE_OFFSETS,
            scratch,
        ],
        output_indices=[],
    )


@triton.jit
def raw_pack_rows(
    X,
    Routes,
    Counts,
    Offsets,
    Experts,
    Out,
    tile_start,
    tile_step,
    num_tiles,
    BM,
    K,
    TopK,
):
    scratch_ub = tle.dsa.alloc(
        (64, 192),
        dtype=tl.float32,
        mem_addr_space=tle.dsa.ascend.UB,
    )
    head_sub = tle.dsa.subview(scratch_ub, [0, 0], [1, 16], [1, 1])
    tle.dsa.to_buffer(tl.zeros((1, 16), dtype=tl.float32), bind_buffer=head_sub)
    scratch = tle.dsa.to_tensor(scratch_ub)

    x_bp = tl.make_block_ptr(X, (1 << 40, 1), (1, 1), (0, 0), (16, 1), (1, 0))
    r_bp = tl.make_block_ptr(Routes, (1 << 30, 1), (1, 1), (0, 0), (16, 1), (1, 0))
    c_bp = tl.make_block_ptr(Counts, (1 << 30, 1), (1, 1), (0, 0), (16, 1), (1, 0))
    off_bp = tl.make_block_ptr(Offsets, (1 << 30, 1), (1, 1), (0, 0), (16, 1), (1, 0))
    ex_bp = tl.make_block_ptr(Experts, (1 << 30, 1), (1, 1), (0, 0), (16, 1), (1, 0))
    o_bp = tl.make_block_ptr(Out, (1 << 40, 1), (1, 1), (0, 0), (16, 1), (1, 0))
    tle_raw.call(
        marlin_pack_rows_v1,
        [
            x_bp,
            r_bp,
            c_bp,
            off_bp,
            ex_bp,
            o_bp,
            tl.full((), 0, tl.int64) + tile_start,
            tl.full((), 0, tl.int64) + tile_step,
            tl.full((), 0, tl.int64) + num_tiles,
            tl.full((), 0, tl.int64) + BM,
            tl.full((), 0, tl.int64) + K,
            tl.full((), 0, tl.int64) + TopK,
            scratch,
        ],
        output_indices=[],
    )


@triton.jit
def raw_scatter_seg(X, Inv, Out, start_m, end_m, seg_start, seg_rows, K, TopK):
    scratch_ub = tle.dsa.alloc(
        (64, 128),
        dtype=tl.float32,
        mem_addr_space=tle.dsa.ascend.UB,
    )
    head_sub = tle.dsa.subview(scratch_ub, [0, 0], [1, 16], [1, 1])
    tle.dsa.to_buffer(tl.zeros((1, 16), dtype=tl.float32), bind_buffer=head_sub)
    scratch = tle.dsa.to_tensor(scratch_ub)

    x_bp = tl.make_block_ptr(X, (1 << 40, 1), (1, 1), (0, 0), (16, 1), (1, 0))
    inv_bp = tl.make_block_ptr(Inv, (1 << 30, 1), (1, 1), (0, 0), (16, 1), (1, 0))
    o_bp = tl.make_block_ptr(Out, (1 << 40, 1), (1, 1), (0, 0), (16, 1), (1, 0))
    tle_raw.call(
        marlin_scatter_seg_v1,
        [
            x_bp,
            inv_bp,
            o_bp,
            tl.full((), 0, tl.int64) + start_m,
            tl.full((), 0, tl.int64) + end_m,
            tl.full((), 0, tl.int64) + seg_start,
            tl.full((), 0, tl.int64) + seg_rows,
            tl.full((), 0, tl.int64) + K,
            tl.full((), 0, tl.int64) + TopK,
            scratch,
        ],
        output_indices=[],
    )


@triton.jit
def load_weight_tile(
    Q,
    S,
    expert,
    col,
    kb,
    N: tl.constexpr,
    K: tl.constexpr,
    RB: tl.constexpr,
    BITS: tl.constexpr,
    RAW_DECODE: tl.constexpr = False,
):
    group_bytes: tl.constexpr = 128 // (8 // BITS)
    groups: tl.constexpr = K // 128
    base = (expert.to(tl.int64) * groups + kb) * N + col
    if Q.dtype.element_ty == tl.int8:
        # The remaining narrow tiles still use N-by-K scratch.
        tl.static_assert(BITS == 8 and N % 256 == 0 and 256 % RB == 0)
        row = tl.arange(0, RB)
        k = tl.arange(0, 128)
        bank = Q + (base - col % 256) * 128 + col % 256
        codes = tl.load(bank + k[:, None] * 256 + row[None, :])
        scale = tl.load(S + base + row).to(tl.float32)
        decoded = (codes.to(tl.float32) * scale[None, :]).to(tl.bfloat16)
        return tl.trans(decoded)
    if (
        RAW_DECODE
        and S.dtype.element_ty == tl.bfloat16
        and (RB & (RB - 1)) == 0
        and RB <= 128
    ):
        q = tl.load(Q + base * group_bytes + tl.arange(0, RB * group_bytes))
        scales = tl.load(S + base + tl.arange(0, RB)).to(tl.float32)
        if BITS == 4:
            return decode_nmajor_s4(q, scales, RB)
        return decode_nmajor_s8(q, scales, RB)
    if BITS == 8 and (
        (S.dtype.element_ty == tl.float16 and RB == 256)
        or (S.dtype.element_ty == tl.bfloat16 and (RB & (RB - 1)) == 0)
    ):
        # Keep the expert-bank base separate from the 2-D DMA tile.
        rows = tl.arange(0, RB)
        columns = tl.arange(0, 128)
        packed = tl.load(Q + base * 128 + rows[:, None] * 128 + columns[None, :])
        scale = tl.load(S + base + rows)
        signed = packed.to(tl.int8, bitcast=True)
        if S.dtype.element_ty == tl.bfloat16:
            return (signed.to(tl.float32) * scale[:, None].to(tl.float32)).to(
                tl.bfloat16
            )
        else:
            return signed.to(tl.float16) * scale[:, None]
    elif RB & (RB - 1):
        tl.static_assert(BITS == 8)
        p = tl.make_block_ptr(
            Q + base * 128, (RB, 128), (128, 1), (0, 0), (RB, 128), (1, 0)
        )
        sp = tl.make_block_ptr(S + base, (RB, 1), (1, 1), (0, 0), (RB, 1), (1, 0))
        codes = tl.load(p).to(tl.int8, bitcast=True)
        scale = tl.load(sp)
        if S.dtype.element_ty == tl.bfloat16:
            return (codes.to(tl.float32) * scale.to(tl.float32)).to(tl.bfloat16)
        else:
            return codes.to(tl.float16) * scale
    q = tl.load(Q + base * group_bytes + tl.arange(0, RB * group_bytes))
    scales = tl.load(S + base + tl.arange(0, RB))
    if BITS == 4:
        h = tl.full((RB * 128,), 0, tl.float16)
        h = tle_raw.call("ascend_cast_int4_to_fp16", q, 0, RB * 128, out=h)
    else:
        h = q.to(tl.int8, bitcast=True).to(tl.float16)
    values_h = tl.reshape(h, (RB, 128))
    if scales.dtype == tl.float16:
        result = values_h * tl.reshape(scales, (RB, 1))
    else:
        result = (values_h.to(tl.float32) * scales.to(tl.float32)[:, None]).to(
            tl.bfloat16
        )
    return result


@triton.jit
def sync_ring_wait(SRC: tl.constexpr, DST: tl.constexpr, FLAG: tl.constexpr):
    if SRC == "vector":
        tle.dsa.ascend.sync_block_wait(
            SRC,
            DST,
            FLAG,
            sender_pipe=tle.dsa.ascend.PIPE.PIPE_MTE3,
            receiver_pipe=tle.dsa.ascend.PIPE.PIPE_MTE2,
        )
    else:
        tle.dsa.ascend.sync_block_wait(
            SRC,
            DST,
            FLAG,
            sender_pipe=tle.dsa.ascend.PIPE.PIPE_MTE2,
            receiver_pipe=tle.dsa.ascend.PIPE.PIPE_MTE3,
        )


@triton.jit
def decode_panel_k_rows(
    Q,
    S,
    Dest,
    expert,
    col,
    sub,
    kb,
    PITCH: tl.constexpr,
    K: tl.constexpr,
    FULL_PANEL: tl.constexpr,
    GATE_STRIDE: tl.constexpr,
):
    # Each subcore writes full N256 rows of the same K128 panel.
    # Fused gate and up occupy different banks at the same in-bank offset.
    tl.static_assert(GATE_STRIDE % 512 == 0)
    first = col - sub * (GATE_STRIDE if GATE_STRIDE else 128)
    base = (expert.to(tl.int64) * (K // 128) + kb) * PITCH + first
    bank = Q + (base - first % 256) * 128 + first % 256
    n = tl.arange(0, 256)
    if GATE_STRIDE == 0:
        lanes = tl.arange(0, 16384)
        codes = tl.load(bank + sub * 16384 + lanes)
        if S.dtype.element_ty == tl.bfloat16:
            scale_bf16 = tl.load(S + base + n)
            value = decode_64x256_bf16s(codes, scale_bf16)
        else:
            scale = tl.load(S + base + n).to(tl.float32)
            value = decode_64x256(codes, scale)
        if not FULL_PANEL and kb >= 2:
            sync_ring_wait("cube", "vector", 4)
        tl.store(Dest + sub * 16384 + lanes, value)
    else:
        qcol = n % 128 + (n // 128) * (GATE_STRIDE * 128)
        scol = n % 128 + (n // 128) * GATE_STRIDE
        scale = tl.load(S + base + scol).to(tl.float32)
        for strip in tl.static_range(2):
            k = sub * 64 + strip * 32 + tl.arange(0, 32)
            codes = tl.load(bank + k[:, None] * 256 + qcol[None, :])
            value = tl.reshape(
                decode_32x256(tl.reshape(codes, (8192,)), scale), (32, 256)
            )
            if not FULL_PANEL and strip == 0 and kb >= 2:
                sync_ring_wait("cube", "vector", 4)
            tl.store(Dest + k[:, None] * 256 + n[None, :], value)


@triton.jit
def sync_ring_set(SRC: tl.constexpr, DST: tl.constexpr, FLAG: tl.constexpr):
    if SRC == "vector":
        tle.dsa.ascend.sync_block_set(
            SRC,
            DST,
            FLAG,
            sender_pipe=tle.dsa.ascend.PIPE.PIPE_MTE3,
            receiver_pipe=tle.dsa.ascend.PIPE.PIPE_MTE2,
        )
    else:
        tle.dsa.ascend.sync_block_set(
            SRC,
            DST,
            FLAG,
            sender_pipe=tle.dsa.ascend.PIPE.PIPE_MTE2,
            receiver_pipe=tle.dsa.ascend.PIPE.PIPE_MTE3,
        )


@triton.jit
def copy_decode_input(Source, Dest, row, COLS: tl.constexpr):
    ptr = tl.make_block_ptr(
        Source + row * COLS, (128, COLS), (COLS, 1), (0, 0), (128, COLS), (1, 0)
    )
    tle.dsa.copy(ptr, Dest, [128, COLS])


@triton.jit
def decode_ub_tile(q, s):
    signed = tle.dsa.to_tensor(q, writable=False).to(tl.int8, bitcast=True)
    scale = tle.dsa.to_tensor(s, writable=False)
    return signed.to(tl.float16) * scale


@triton.jit
def prefetch_weight_groups(
    Q,
    S,
    Work,
    expert,
    col,
    pid,
    sub,
    iteration,
    N: tl.constexpr,
    K: tl.constexpr,
    groups=None,
):
    if groups is None:
        groups = K // 128
    q0 = tle.dsa.alloc((128, 128), tl.uint8, tle.dsa.ascend.UB)
    q1 = tle.dsa.alloc((128, 128), tl.uint8, tle.dsa.ascend.UB)
    s0 = tle.dsa.alloc((128, 1), tl.float16, tle.dsa.ascend.UB)
    s1 = tle.dsa.alloc((128, 1), tl.float16, tle.dsa.ascend.UB)
    # Prefetch the next half tile while converting the current signed INT8 rows.
    first = expert.to(tl.int64) * (K // 128) * N + col + sub * 256
    ix = tl.arange(0, 128)[:, None] * 128 + tl.arange(0, 128)[None, :]
    copy_decode_input(Q, q0, first, 128)
    copy_decode_input(S, s0, first, 1)
    for kb in range(groups):
        row = first + kb * N
        copy_decode_input(Q, q1, row + 128, 128)
        copy_decode_input(S, s1, row + 128, 1)
        h0 = decode_ub_tile(q0, s0)
        if iteration >= 4:
            sync_ring_wait("cube", "vector", 3)
        dest = Work + ((pid * 4 + (iteration & 3)) * 512 + sub * 256) * 128
        tl.store(dest + ix, h0)
        if kb + 1 < groups:
            copy_decode_input(Q, q0, row + N, 128)
            copy_decode_input(S, s0, row + N, 1)
        h1 = decode_ub_tile(q1, s1)
        tl.store(dest + 128 * 128 + ix, h1)
        sync_ring_set("vector", "cube", 2)
        iteration += 1
    return iteration
