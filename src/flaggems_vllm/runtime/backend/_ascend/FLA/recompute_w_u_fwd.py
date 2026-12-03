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
"""Ascend 910B / 910C FlagTree ``recompute_w_u_fwd`` (with optional L2 bypass).

Fast path (``BT=64, K=V=128, H%4==0, B=1``):
  - 20-core (910B) / 24-core (910C) persistent Cube/Vector split via ``tle.scope``
  - 4-head contiguous block loads with rotated chunk-head scheduling
  - Zero extra workspace: reuses final output tensors ``u`` / ``w`` for one-way
    L2 handoff with explicit ``PIPE_MTE3 -> PIPE_MTE2`` cross-core signals
  - Two-stage pipeline: 32-row Stage 1 (``u`` + UB-resident ``beta32``) followed by
    2x16-row Stage 2 (``w`` early signal, deferred ``kg``) fitting within 192 KB UB
  - Automatic 3-tier L2 bypass on long prefill (``T >= 1024``, ``bf16``/``fp16``)
    for read-only streaming inputs (``K/V/Gate/A``) while preserving L2 caching
    for ``U/W`` cross-core handoff:
      1. Native FlagTree/FLIR ``cache_modifier=".l2_disable"`` when supported
         (Ascend 910B/910C/950), with automatic launch-time compile fallback.
      2. CANN runtime ``rtGetL2CacheOffset`` on Ascend 910B/910C if available.
      3. Pure FlagTree fallback (offset ``0``, standard ``tl.load``) when
         unavailable or when ``FLAGGEMS_RECOMPUTE_L2_BYPASS=0`` is set.
"""

import ctypes
import logging
import os
from functools import lru_cache
from typing import Optional, Set, Tuple

import torch
import triton
import triton.language as tl

from flaggems_vllm.ops.FLA.recompute_w_u_fwd import (
    _device_context,
    _prepare_indices,
    _validate_inputs,
    recompute_w_u_fwd_kernel,
)
from flaggems_vllm.utils import libentry

try:
    import triton.language.extra.cann.extension as al
except (ImportError, AttributeError):
    al = None

try:
    import triton.experimental.tle as tle

    _ascend = tle.dsa.ascend
except (ImportError, AttributeError):
    tle = al
    _ascend = al

PIPE = (
    _ascend.PIPE
    if (_ascend is not None and hasattr(_ascend, "PIPE"))
    else (al.PIPE if (al is not None and hasattr(al, "PIPE")) else None)
)

_HAS_ASCEND_TLE_CV = (
    al is not None
    and hasattr(al, "extract_slice")
    and tle is not None
    and hasattr(tle, "scope")
    and _ascend is not None
    and hasattr(_ascend, "sub_vec_id")
    and hasattr(_ascend, "sync_block_set")
    and hasattr(_ascend, "sync_block_wait")
    and PIPE is not None
)

logger = logging.getLogger(__name__)

__all__ = ["recompute_w_u_fwd"]


# ---------------------------------------------------------------------------
# Ascend device helpers
# ---------------------------------------------------------------------------


_NATIVE_L2_DISABLE_FAILED: Set[int] = set()


@lru_cache(maxsize=None)
def _device_name(device_index: int) -> str:
    return str(torch.npu.get_device_properties(device_index).name)


@lru_cache(maxsize=None)
def _ascend_cores(device_index: int) -> int:
    props = torch.npu.get_device_properties(device_index)
    if props.name == "Ascend910_9382":
        return 24
    return 24 if getattr(props, "cube_core_num", 0) >= 24 else 20


@lru_cache(maxsize=1)
def _triton_supports_l2_disable() -> bool:
    """Detect native FlagTree/FLIR ``cache_modifier=".l2_disable"`` support."""
    try:
        from triton._C.libtriton import ir
        from triton.language import semantic

        if not hasattr(ir.CACHE_MODIFIER, "L2_DISABLE"):
            return False
        target = ir.CACHE_MODIFIER.L2_DISABLE
        sem_cls = getattr(semantic, "TritonSemantic", None)
        if sem_cls is not None and hasattr(sem_cls, "_str_to_load_cache_modifier"):
            try:
                return (
                    sem_cls._str_to_load_cache_modifier(None, ".l2_disable") == target
                )
            except ValueError:
                return False
            except (AttributeError, TypeError):
                return True
        fn = getattr(semantic, "_str_to_load_cache_modifier", None)
        if fn is not None:
            try:
                return fn(".l2_disable") == target
            except ValueError:
                return False
        return True
    except Exception:
        return False


def _has_native_l2_disable(device_index: int) -> bool:
    if device_index in _NATIVE_L2_DISABLE_FAILED:
        return False
    if not _triton_supports_l2_disable():
        return False
    return _device_name(device_index).startswith(
        ("Ascend910B", "Ascend910_93", "Ascend950")
    )


@lru_cache(maxsize=None)
def _l2_noalloc_offset(device_index: int) -> int:
    if not _device_name(device_index).startswith(("Ascend910B", "Ascend910_93")):
        return 0
    try:
        query = ctypes.CDLL("libruntime.so").rtGetL2CacheOffset
    except (OSError, AttributeError):
        return 0
    query.argtypes = (ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint64))
    query.restype = ctypes.c_uint32
    offset = ctypes.c_uint64()
    return offset.value if query(device_index, ctypes.byref(offset)) == 0 else 0


def _l2_bypass_policy() -> str:
    val = os.environ.get("FLAGGEMS_RECOMPUTE_L2_BYPASS", "auto").strip().lower()
    if val in {"0", "false", "off", "no", "none"}:
        return "off"
    if val in {"native", "runtime", "auto"}:
        return val
    return "auto"


def _select_l2_bypass(device_index: int, policy: str) -> Tuple[bool, int]:
    """Select L2 bypass strategy: native ``.l2_disable`` -> runtime offset -> off."""
    if policy == "off":
        return False, 0
    if policy in ("auto", "native") and _has_native_l2_disable(device_index):
        return True, 0
    if policy in ("auto", "runtime"):
        return False, _l2_noalloc_offset(device_index)
    return False, 0


# ---------------------------------------------------------------------------
# Ascend 4-head grouped persistent CV kernel (with optional L2 no-allocate)
# ---------------------------------------------------------------------------


@triton.jit
def _noalloc_ptr(ptr, offset: tl.constexpr):
    return tl.cast(tl.cast(ptr, tl.uint64) + offset, ptr.dtype) if offset else ptr


@triton.jit
def _chunk_bounds(cu, indices, chunk_idx, TOTAL_T, PADDED: tl.constexpr):
    if indices is None:
        begin = tl.load(cu).to(tl.int32) if cu is not None else 0
        end = tl.load(cu + 1).to(tl.int32) if cu is not None else TOTAL_T
        start = begin + chunk_idx * 64
        tokens = tl.minimum(end - start, 64)
        active = (begin >= 0) & (end <= TOTAL_T) & (tokens > 0)
    else:
        seq = tl.load(indices + 2 * chunk_idx).to(tl.int32)
        active = (seq >= 0) if PADDED else True
        safe_seq = tl.where(active, seq, 0) if PADDED else seq
        local_chunk = tl.load(indices + 2 * chunk_idx + 1).to(tl.int32)
        begin = tl.load(cu + safe_seq).to(tl.int32)
        end = tl.load(cu + safe_seq + 1).to(tl.int32)
        start = begin + local_chunk * 64
        tokens = (
            tl.where(active, tl.minimum(end - start, 64), 0)
            if PADDED
            else tl.minimum(end - start, 64)
        )
    return start, tokens, active


@triton.jit
def _load_4h(
    ptr,
    start,
    tokens,
    head,
    H: tl.constexpr,
    W: tl.constexpr,
    ROWS: tl.constexpr,
    BYPASS: tl.constexpr = False,
):
    p = tl.make_block_ptr(
        ptr + (start * H + head) * W,
        (tokens, W * 4),
        (H * W, 1),
        (0, 0),
        (ROWS, W * 4),
        (1, 0),
    )
    if BYPASS:
        return tl.load(
            p,
            boundary_check=(0,),
            padding_option="zero",
            cache_modifier=".l2_disable",
        )
    return tl.load(p, boundary_check=(0,), padding_option="zero")


@triton.jit
def _store_4h(ptr, val, start, tokens, head, H: tl.constexpr, ROWS: tl.constexpr):
    p = tl.make_block_ptr(
        ptr + (start * H + head) * 128,
        (tokens, 512),
        (H * 128, 1),
        (0, 0),
        (ROWS, 512),
        (1, 0),
    )
    tl.store(p, val, boundary_check=(0,))


@triton.jit
def _vec_stage(
    K,
    V,
    Gate,
    Beta,
    Kg,
    W,
    U,
    start,
    tokens,
    head,
    H: tl.constexpr,
    SLOT: tl.constexpr,
    BYPASS: tl.constexpr = False,
):
    first32 = _ascend.sub_vec_id().to(tl.int32) * 32
    rem32 = tl.maximum(tokens - first32, 0)

    # Stage 1 (32 rows): keep beta32 UB-resident, compute u32 -> U, signal Cube
    p_b = tl.make_block_ptr(
        Beta + (start + first32) * H + head,
        (rem32, 4),
        (H, 1),
        (0, 0),
        (32, 4),
        (1, 0),
    )
    beta32 = tl.load(p_b, boundary_check=(0,), padding_option="zero")
    v32 = _load_4h(V, start + first32, rem32, head, H, 128, 32, BYPASS)
    u32 = tl.reshape(
        (tl.reshape(v32, (128, 128)) * tl.reshape(beta32, (128, 1))).to(v32.dtype),
        (32, 512),
    )
    _store_4h(U, u32, start + first32, rem32, head, H, 32)
    _ascend.sync_block_set(
        "vector",
        "cube",
        SLOT,
        sender_pipe=PIPE.PIPE_MTE3,
        receiver_pipe=PIPE.PIPE_MTE2,
    )

    # Stage 2 (2x16 rows within 192 KB UB): reuse beta32 via static slice -> W, Kg
    p_last = tl.make_block_ptr(
        Gate + ((start + tokens - 1) * H + head) * 128,
        (512,),
        (1,),
        (0,),
        (512,),
        (0,),
    )
    if BYPASS:
        last = tl.load(p_last, cache_modifier=".l2_disable")
    else:
        last = tl.load(p_last)
    for s in tl.static_range(2):
        first = first32 + s * 16
        rem = tl.maximum(tokens - first, 0)
        beta16 = al.extract_slice(beta32, (s * 16, 0), (16, 4), (1, 1))
        k = _load_4h(K, start + first, rem, head, H, 128, 16, BYPASS)
        g = _load_4h(Gate, start + first, rem, head, H, 128, 16, BYPASS)
        kb = tl.reshape(
            tl.reshape(k, (64, 128)) * tl.reshape(beta16, (64, 1)), (16, 512)
        )
        _store_4h(W, (kb * tl.exp2(g)).to(k.dtype), start + first, rem, head, H, 16)
        if s == 1:
            _ascend.sync_block_set(
                "vector",
                "cube",
                4 + SLOT,
                sender_pipe=PIPE.PIPE_MTE3,
                receiver_pipe=PIPE.PIPE_MTE2,
            )
        _store_4h(
            Kg,
            (k * tl.exp2(last[None, :] - g)).to(k.dtype),
            start + first,
            rem,
            head,
            H,
            16,
        )


@triton.jit
def _cube_matmul_4h(packed_a, packed_rhs, dst, start, tokens, head, H: tl.constexpr):
    for lane in tl.static_range(4):
        a = al.extract_slice(packed_a, (0, lane * 64), (64, 64), (1, 1))
        rhs = al.extract_slice(packed_rhs, (0, lane * 128), (64, 128), (1, 1))
        p_out = tl.make_block_ptr(
            dst + (start * H + head + lane) * 128,
            (tokens, 128),
            (H * 128, 1),
            (0, 0),
            (64, 128),
            (1, 0),
        )
        out = tl.dot(a, rhs, input_precision="ieee").to(dst.dtype.element_ty)
        tl.store(p_out, out, boundary_check=(0,))


@libentry()
@triton.jit(do_not_specialize=["NT", "TOTAL_T"])
def _recompute_ascend_4h_kernel(
    K,
    V,
    Gate,
    Beta,
    A,
    W,
    U,
    Kg,
    Cu,
    Indices,
    H: tl.constexpr,
    NT,
    CORES: tl.constexpr,
    TOTAL_T,
    PADDED: tl.constexpr,
    CACHE_OFFSET: tl.constexpr = 0,
    USE_NATIVE_L2_DISABLE: tl.constexpr = False,
):
    K = _noalloc_ptr(K, CACHE_OFFSET)
    V = _noalloc_ptr(V, CACHE_OFFSET)
    Gate = _noalloc_ptr(Gate, CACHE_OFFSET)
    A = _noalloc_ptr(A, CACHE_OFFSET)

    core = tl.program_id(0)
    GROUPS: tl.constexpr = H // 4
    SLOTS: tl.constexpr = 2
    total_jobs = NT * GROUPS

    for group in range(tl.cdiv(total_jobs, CORES * SLOTS)):
        for slot in tl.static_range(SLOTS):
            job = core + (group * SLOTS + slot) * CORES
            if job < total_jobs:
                chunk_idx = job // GROUPS
                head = ((job + chunk_idx * 3) % GROUPS) * 4
                start, tokens, active = _chunk_bounds(
                    Cu, Indices, chunk_idx, TOTAL_T, PADDED
                )
                if active:
                    with tle.scope(core_mode="vector"):
                        _vec_stage(
                            K,
                            V,
                            Gate,
                            Beta,
                            Kg,
                            W,
                            U,
                            start,
                            tokens,
                            head,
                            H,
                            slot,
                            USE_NATIVE_L2_DISABLE,
                        )
                    with tle.scope(core_mode="cube"):
                        packed_a = _load_4h(
                            A, start, tokens, head, H, 64, 64, USE_NATIVE_L2_DISABLE
                        )
                        _ascend.sync_block_wait(
                            "vector",
                            "cube",
                            slot,
                            sender_pipe=PIPE.PIPE_MTE3,
                            receiver_pipe=PIPE.PIPE_MTE2,
                        )
                        packed_u = _load_4h(U, start, tokens, head, H, 128, 64)
                        _cube_matmul_4h(packed_a, packed_u, U, start, tokens, head, H)
                        _ascend.sync_block_wait(
                            "vector",
                            "cube",
                            4 + slot,
                            sender_pipe=PIPE.PIPE_MTE3,
                            receiver_pipe=PIPE.PIPE_MTE2,
                        )
                        packed_w = _load_4h(W, start, tokens, head, H, 128, 64)
                        _cube_matmul_4h(packed_a, packed_w, W, start, tokens, head, H)


def _launch_ascend_4h(
    k: torch.Tensor,
    v: torch.Tensor,
    gk: torch.Tensor,
    beta: torch.Tensor,
    A: torch.Tensor,
    w: torch.Tensor,
    u: torch.Tensor,
    kg: torch.Tensor,
    cu_seqlens: Optional[torch.Tensor],
    chunk_indices: Optional[torch.Tensor],
    H: int,
    NT: int,
    grid_cores: int,
    T: int,
    generated: bool,
    *,
    cache_offset: int,
    use_native_l2_disable: bool,
) -> None:
    _recompute_ascend_4h_kernel[(grid_cores,)](
        k,
        v,
        gk,
        beta,
        A,
        w,
        u,
        kg,
        cu_seqlens,
        chunk_indices,
        H,
        NT,
        grid_cores,
        T,
        generated,
        CACHE_OFFSET=cache_offset,
        USE_NATIVE_L2_DISABLE=use_native_l2_disable,
        num_warps=4,
        num_stages=1,
        enable_auto_blockify=False,
        enable_auto_bind_sub_block=False,
        disable_auto_inject_block_sync=True,
    )


# ---------------------------------------------------------------------------
# Public Ascend entrypoint
# ---------------------------------------------------------------------------


def recompute_w_u_fwd(
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    A: torch.Tensor,
    q: Optional[torch.Tensor] = None,
    gk: Optional[torch.Tensor] = None,
    cu_seqlens: Optional[torch.Tensor] = None,
    chunk_indices: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, None, torch.Tensor]:
    """Ascend 910B/910C L2-bypass ``recompute_w_u_fwd``."""
    logger.debug("GEMS_ASCEND RECOMPUTE_W_U_FWD")
    B, T, H, K, V, BT, input_device, dtype = _validate_inputs(k, v, beta, A, q, gk)
    w = torch.empty_like(k)
    u = torch.empty_like(v)
    kg = torch.empty_like(k)

    with _device_context(input_device):
        NT, chunk_indices, generated = _prepare_indices(
            input_device, B, T, BT, cu_seqlens, chunk_indices
        )
        if not T:
            return w, u, None, kg

        if (
            _HAS_ASCEND_TLE_CV
            and BT == 64
            and K == 128
            and V == 128
            and H % 4 == 0
            and B == 1
        ):
            dev_idx = (
                input_device.index
                if input_device.index is not None
                else torch.npu.current_device()
            )
            cores = _ascend_cores(dev_idx)
            grid_cores = min(cores, NT * (H // 4))
            policy = _l2_bypass_policy()
            use_native, cache_offset = (
                _select_l2_bypass(dev_idx, policy)
                if T >= 1024 and dtype in (torch.bfloat16, torch.float16)
                else (False, 0)
            )
            if use_native:
                try:
                    _launch_ascend_4h(
                        k,
                        v,
                        gk,
                        beta,
                        A,
                        w,
                        u,
                        kg,
                        cu_seqlens,
                        chunk_indices,
                        H,
                        NT,
                        grid_cores,
                        T,
                        generated,
                        cache_offset=0,
                        use_native_l2_disable=True,
                    )
                    return w, u, None, kg
                except Exception:
                    _NATIVE_L2_DISABLE_FAILED.add(dev_idx)
                    _, cache_offset = _select_l2_bypass(dev_idx, policy)
            _launch_ascend_4h(
                k,
                v,
                gk,
                beta,
                A,
                w,
                u,
                kg,
                cu_seqlens,
                chunk_indices,
                H,
                NT,
                grid_cores,
                T,
                generated,
                cache_offset=cache_offset,
                use_native_l2_disable=False,
            )
            return w, u, None, kg

        seqs = (
            cu_seqlens.numel() - 1
            if cu_seqlens is not None and chunk_indices is None
            else 0
        )
        recompute_w_u_fwd_kernel[(NT, B * H)](
            k,
            kg,
            v,
            beta,
            w,
            u,
            A,
            gk,
            cu_seqlens,
            chunk_indices,
            T,
            H,
            K,
            V,
            BT,
            64,
            64,
            cu_seqlens is not None,
            generated,
            seqs,
            num_warps=8,
            num_stages=2,
        )
    return w, u, None, kg
