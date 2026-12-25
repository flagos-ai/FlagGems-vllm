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
"""Ascend 910B / 910C FlagTree ``chunk_gla_fwd_o_gk`` (with optional L2 bypass).

Fast path (``BT=64, K=V=128, H%4==0, B=1``):
  - Persistent Cube/Vector split via ``tle.scope`` and
    ``tle.dsa.ascend.sub_vec_id()`` (``num_vectorcore // 2`` CV blocks)
  - 4-head contiguous block loads with rotated chunk-head scheduling
  - Reuses output buffer ``o`` for one-way ``qg`` L2 handoff and a tiny 2-slot
    per-core L2-resident ring buffer (<= 1.5 MiB) for causally masked ``A`` with
    explicit ``PIPE_MTE3 <-> PIPE_MTE2`` cross-core signals
  - Automatic 3-tier L2 bypass on long prefill (``T >= 1024``, ``bf16``/``fp16``)
    for read-only streaming inputs (``Q/V/G/A/H``) while preserving L2 caching
    for ``A_buf`` / ``O`` cross-core handoff:
      1. Native FlagTree/FLIR ``cache_modifier=".l2_disable"`` when supported
         (Ascend 910B/910C/950), with automatic launch-time compile fallback.
      2. CANN runtime ``rtGetL2CacheOffset`` on Ascend 910B/910C if available.
      3. Pure FlagTree fallback (offset ``0``, standard ``tl.load``) when
         unavailable or when ``FLAGGEMS_GLA_O_L2_BYPASS=0`` is set.
"""

import ctypes
import logging
import os
from functools import lru_cache
from typing import Optional, Set, Tuple

import torch
import triton
import triton.language as tl

from flaggems_vllm.ops.FLA.chunk_gla_fwd_o_gk import (
    _device_context,
    _prepare_indices,
    _validate_inputs,
    chunk_gla_fwd_o_gk_kernel,
)
from flaggems_vllm.utils import libentry

try:
    import triton.language.extra.cann.extension as al
except Exception:
    al = None

try:
    import triton.experimental.tle as tle

    _ascend = tle.dsa.ascend
except Exception:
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

__all__ = ["chunk_gla_fwd_o_gk"]


# ---------------------------------------------------------------------------
# Ascend device helpers
# ---------------------------------------------------------------------------


_NATIVE_L2_DISABLE_FAILED: Set[int] = set()


@lru_cache(maxsize=None)
def _device_name(device_index: int) -> str:
    return str(torch.npu.get_device_properties(device_index).name)


@lru_cache(maxsize=None)
def _ascend_cores(device_index: int) -> int:
    # Each persistent Cube/Vector block binds 2 vector cores via
    # sub_vec_id() in {0, 1}, so the CV block count is num_vectorcore // 2
    # (e.g. 40 // 2 = 20 on 910B, 48 // 2 = 24 on 910C).
    try:
        props = triton.runtime.driver.active.utils.get_device_properties(device_index)
        num_vectorcore = int(props["num_vectorcore"])
        if num_vectorcore >= 2:
            return num_vectorcore // 2
    except Exception:
        pass
    props = torch.npu.get_device_properties(device_index)
    return max(1, int(getattr(props, "cube_core_num", 20) or 20))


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
    val = os.environ.get("FLAGGEMS_GLA_O_L2_BYPASS", "auto").strip().lower()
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
def _vec_gla_stage(
    Q,
    G,
    A,
    O,
    A_buf,
    scale,
    start,
    tokens,
    head,
    core,
    H: tl.constexpr,
    SLOT: tl.constexpr,
    wait_free,
    BYPASS: tl.constexpr = False,
):
    first32 = _ascend.sub_vec_id().to(tl.int32) * 32
    rem32 = tl.maximum(tokens - first32, 0)

    a32 = _load_4h(A, start + first32, rem32, head, H, 64, 32, BYPASS)
    rows = first32 + tl.arange(0, 32)
    cols = tl.arange(0, 256) & 63
    a32 = tl.where(rows[:, None] >= cols[None, :], a32, 0.0).to(O.dtype.element_ty)

    if wait_free:
        _ascend.sync_block_wait(
            "cube",
            "vector",
            8 + SLOT,
            sender_pipe=PIPE.PIPE_MTE2,
            receiver_pipe=PIPE.PIPE_MTE3,
        )
    p_abuf = tl.make_block_ptr(
        A_buf + ((core * 2 + SLOT) * 64 + first32) * 256,
        (32, 256),
        (256, 1),
        (0, 0),
        (32, 256),
        (1, 0),
    )
    tl.store(p_abuf, a32)
    _ascend.sync_block_set(
        "vector",
        "cube",
        SLOT,
        sender_pipe=PIPE.PIPE_MTE3,
        receiver_pipe=PIPE.PIPE_MTE2,
    )

    for s in tl.static_range(2):
        first = first32 + s * 16
        rem = tl.maximum(tokens - first, 0)
        q16 = _load_4h(Q, start + first, rem, head, H, 128, 16, BYPASS)
        g16 = _load_4h(G, start + first, rem, head, H, 128, 16, BYPASS)
        qs = (q16 * scale).to(q16.dtype)
        qg = (qs * tl.exp2(g16)).to(q16.dtype)
        _store_4h(O, qg, start + first, rem, head, H, 16)
        if s == 1:
            _ascend.sync_block_set(
                "vector",
                "cube",
                4 + SLOT,
                sender_pipe=PIPE.PIPE_MTE3,
                receiver_pipe=PIPE.PIPE_MTE2,
            )


@libentry()
@triton.jit(do_not_specialize=["NT", "TOTAL_T"])
def _gla_ascend_4h_kernel(
    Q,
    V,
    G,
    A,
    H_state,
    O,
    A_buf,
    Cu,
    Indices,
    scale,
    H: tl.constexpr,
    NT,
    CORES: tl.constexpr,
    TOTAL_T,
    PADDED: tl.constexpr,
    CACHE_OFFSET: tl.constexpr = 0,
    USE_NATIVE_L2_DISABLE: tl.constexpr = False,
):
    Q = _noalloc_ptr(Q, CACHE_OFFSET)
    V = _noalloc_ptr(V, CACHE_OFFSET)
    G = _noalloc_ptr(G, CACHE_OFFSET)
    A = _noalloc_ptr(A, CACHE_OFFSET)
    H_state = _noalloc_ptr(H_state, CACHE_OFFSET)

    core = tl.program_id(0)
    GROUPS: tl.constexpr = H // 4
    total_jobs = NT * GROUPS

    for group in range(tl.cdiv(total_jobs, CORES * 2)):
        for slot in tl.static_range(2):
            job = core + (group * 2 + slot) * CORES
            if job < total_jobs:
                chunk_idx = job // GROUPS
                head = ((job + chunk_idx * 3) % GROUPS) * 4
                start, tokens, active = _chunk_bounds(
                    Cu, Indices, chunk_idx, TOTAL_T, PADDED
                )
                if active:
                    with tle.scope(core_mode="vector"):
                        _vec_gla_stage(
                            Q,
                            G,
                            A,
                            O,
                            A_buf,
                            scale,
                            start,
                            tokens,
                            head,
                            core,
                            H,
                            slot,
                            group > 0,
                            USE_NATIVE_L2_DISABLE,
                        )
                    with tle.scope(core_mode="cube"):
                        packed_v = _load_4h(
                            V, start, tokens, head, H, 128, 64, USE_NATIVE_L2_DISABLE
                        )
                        _ascend.sync_block_wait(
                            "vector",
                            "cube",
                            slot,
                            sender_pipe=PIPE.PIPE_MTE3,
                            receiver_pipe=PIPE.PIPE_MTE2,
                        )
                        p_abuf_c = tl.make_block_ptr(
                            A_buf + (core * 2 + slot) * 64 * 256,
                            (64, 256),
                            (256, 1),
                            (0, 0),
                            (64, 256),
                            (1, 0),
                        )
                        packed_a = tl.load(p_abuf_c)
                        _ascend.sync_block_set(
                            "cube",
                            "vector",
                            8 + slot,
                            sender_pipe=PIPE.PIPE_MTE2,
                            receiver_pipe=PIPE.PIPE_MTE3,
                        )
                        _ascend.sync_block_wait(
                            "vector",
                            "cube",
                            4 + slot,
                            sender_pipe=PIPE.PIPE_MTE3,
                            receiver_pipe=PIPE.PIPE_MTE2,
                        )
                        packed_q = _load_4h(O, start, tokens, head, H, 128, 64)

                        h_base = H_state + (chunk_idx * H + head).to(tl.int64) * 16384
                        for lane in tl.static_range(4):
                            q_l = al.extract_slice(
                                packed_q, (0, lane * 128), (64, 128), (1, 1)
                            )
                            a_l = al.extract_slice(
                                packed_a, (0, lane * 64), (64, 64), (1, 1)
                            )
                            v_l = al.extract_slice(
                                packed_v, (0, lane * 128), (64, 128), (1, 1)
                            )
                            p_h = tl.make_block_ptr(
                                h_base + lane * 16384,
                                (128, 128),
                                (128, 1),
                                (0, 0),
                                (128, 128),
                                (1, 0),
                            )
                            if USE_NATIVE_L2_DISABLE:
                                h_t = tl.trans(
                                    tl.load(p_h, cache_modifier=".l2_disable")
                                )
                            else:
                                h_t = tl.trans(tl.load(p_h))
                            acc = tl.dot(a_l, v_l, input_precision="ieee")
                            acc = tl.dot(q_l, h_t, acc=acc, input_precision="ieee")
                            p_out = tl.make_block_ptr(
                                O + (start * H + head + lane) * 128,
                                (tokens, 128),
                                (H * 128, 1),
                                (0, 0),
                                (64, 128),
                                (1, 0),
                            )
                            tl.store(
                                p_out, acc.to(O.dtype.element_ty), boundary_check=(0,)
                            )


def _launch_ascend_4h(
    q: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    A: torch.Tensor,
    h: torch.Tensor,
    o: torch.Tensor,
    a_buf: torch.Tensor,
    cu_seqlens: Optional[torch.Tensor],
    chunk_indices: Optional[torch.Tensor],
    scale: float,
    H: int,
    NT: int,
    grid_cores: int,
    T: int,
    generated: bool,
    *,
    cache_offset: int,
    use_native_l2_disable: bool,
) -> None:
    _gla_ascend_4h_kernel[(grid_cores,)](
        q,
        v,
        g,
        A,
        h,
        o,
        a_buf,
        cu_seqlens,
        chunk_indices,
        float(scale),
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


def chunk_gla_fwd_o_gk(
    q: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    A: torch.Tensor,
    h: torch.Tensor,
    o: torch.Tensor,
    scale: float,
    cu_seqlens: Optional[torch.Tensor] = None,
    chunk_indices: Optional[torch.Tensor] = None,
    chunk_size: int = 64,
) -> torch.Tensor:
    """Ascend 910B/910C L2-bypass ``chunk_gla_fwd_o_gk``."""
    logger.debug("GEMS_ASCEND CHUNK_GLA_FWD_O_GK")
    B, T, H, K, V, BT, state_chunks, input_device, dtype = _validate_inputs(
        q, v, g, A, h, o, scale, chunk_size
    )
    with _device_context(input_device):
        NT, chunk_indices, generated = _prepare_indices(
            input_device,
            B,
            T,
            BT,
            cu_seqlens,
            chunk_indices,
            allow_skip_single_indices=True,
        )
        minimum = triton.cdiv(T, BT) if generated else NT * B
        maximum = NT if cu_seqlens is not None else NT * B
        if not minimum <= state_chunks <= maximum:
            raise ValueError("h has the wrong number of chunks")
        if not T:
            return o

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
            a_buf = torch.empty(
                (grid_cores, 2, 64, 256), device=input_device, dtype=dtype
            )
            if use_native:
                try:
                    _launch_ascend_4h(
                        q,
                        v,
                        g,
                        A,
                        h,
                        o,
                        a_buf,
                        cu_seqlens,
                        chunk_indices,
                        scale,
                        H,
                        NT,
                        grid_cores,
                        T,
                        generated,
                        cache_offset=0,
                        use_native_l2_disable=True,
                    )
                    return o
                except Exception:
                    _NATIVE_L2_DISABLE_FAILED.add(dev_idx)
                    _, cache_offset = _select_l2_bypass(dev_idx, policy)
            _launch_ascend_4h(
                q,
                v,
                g,
                A,
                h,
                o,
                a_buf,
                cu_seqlens,
                chunk_indices,
                scale,
                H,
                NT,
                grid_cores,
                T,
                generated,
                cache_offset=cache_offset,
                use_native_l2_disable=False,
            )
            return o

        BK = 64
        BV = 64 if V <= 96 else 128
        chunk_gla_fwd_o_gk_kernel[(triton.cdiv(V, BV), NT, B * H)](
            q,
            v,
            g,
            h,
            o,
            A,
            cu_seqlens,
            chunk_indices,
            float(scale),
            T,
            H,
            K,
            V,
            BT,
            BK,
            BV,
            cu_seqlens is not None,
            generated,
            num_warps=2,
            num_stages=4,
        )
    return o
