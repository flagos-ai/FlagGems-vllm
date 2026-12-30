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

"""MThreads 3-tier decode implementation of ``flash_mla``.

Tier 1a : Hybrid ``@triton.jit`` + static LLVM IR primitives fast path (PH1,
          1 <= num_sms <= 64, bf16, causal, s_q=1, h_q=128, h_kv=1, d=576,
          dv=512, block_size=64, 4-byte aligned Q/KV; zero FlagTree edits).
Tier 1b : ``_flash_mla_dense_tle`` (PH1, bf16, causal, s_q=1, h_q % 64 == 0,
          h_kv=1, d=576, dv=512, block_size=64).
Tier 2  : ``flaggems_vllm.ops.flash_mla`` generic portable Triton fallback.
"""

import functools
import hashlib
import logging
import math
import os
import tempfile
import threading
from pathlib import Path

import torch
import triton
import triton.language as tl
from triton.language import core

try:
    from triton.experimental.tle.language import gpu as tlg
except Exception:
    tlg = None

try:
    from triton.experimental.tle.language.gpu.mthreads import common as _mt_common
except Exception:
    _mt_common = None

from flaggems_vllm.ops.flash_mla import _force_triton_flash_mla
from flaggems_vllm.ops.flash_mla import flash_mla as flash_mla_generic
from flaggems_vllm.runtime import torch_device_fn

logger = logging.getLogger(__name__)


_MTHREADS_CAPABILITY = (3, 1)
_SUPPORTED_HEAD_DIM = 576
_SUPPORTED_DV = 512
_SUPPORTED_HQ = 128
_SUPPORTED_HQ_ALIGN = 64
_SUPPORTED_HKV = 1
_SUPPORTED_BLOCK_SIZE = 64

_SM_COUNT_CACHE: dict = {}
_TIER1A_PROBE_CACHE: dict[int, bool] = {}
_TIER1B_PROBE_CACHE: dict[int, bool] = {}
_TLE_DENSE_MODULE = None
_INIT_LOCK = threading.Lock()


def _reset_probe_caches() -> None:
    """Clear cached Tier 1a / Tier 1b probe, launcher, and discovery results."""
    global _TLE_DENSE_MODULE
    with _INIT_LOCK:
        _TIER1A_PROBE_CACHE.clear()
        _TIER1B_PROBE_CACHE.clear()
        _TLE_DENSE_MODULE = None
    _MAIN_LAUNCH_CACHE.clear()
    _PREP_LAUNCH_CACHE.clear()
    _COMB_LAUNCH_CACHE.clear()
    with _IR_CACHE_LOCK:
        _IR_PATH_CACHE.clear()


def _get_compilation_error_types() -> tuple[type[BaseException], ...]:
    types: list[type[BaseException]] = []
    err_cls = getattr(triton, "CompilationError", None)
    if isinstance(err_cls, type) and issubclass(err_cls, BaseException):
        types.append(err_cls)
    compiler_mod = getattr(triton, "compiler", None)
    errors_mod = getattr(compiler_mod, "errors", None) if compiler_mod else None
    if errors_mod is not None:
        for name in (
            "CompilationError",
            "CompileTimeAssertionFailure",
            "UnsupportedLanguageConstruct",
        ):
            cls = getattr(errors_mod, name, None)
            if (
                isinstance(cls, type)
                and issubclass(cls, BaseException)
                and cls not in types
            ):
                types.append(cls)
    return tuple(types)


_COMPILATION_ERROR_TYPES = _get_compilation_error_types()

_UNAVAILABLE_RUNTIME_MARKERS = (
    "exceeds shared-memory budget",
    "shared memory",
    "unrecognised",
    "unrecognized",
    "unknown command line argument",
    "unknown option",
    "invalid option",
    "unsupported",
    "not available",
    "unavailable",
    "failed to compile",
    "not supported",
    "no such attribute",
    "requires a newer",
    "passmanager::run failed",
    "mlir",
    "llc",
)


class _CacheWriteError(OSError):
    """Raised when materializing the static ``ft640`` IR file fails."""


def _is_backend_unavailable_error(exc: BaseException) -> bool:
    """Return True only for compiler/API unavailability errors; False re-raises."""
    if isinstance(exc, MemoryError) or any(
        isinstance(exc, cls)
        for owner in (torch, getattr(torch, "cuda", None), getattr(torch, "musa", None))
        if isinstance(cls := getattr(owner, "OutOfMemoryError", None), type)
    ):
        return False
    if isinstance(
        exc,
        (
            ImportError,
            AttributeError,
            TypeError,
            ValueError,
            NotImplementedError,
            _CacheWriteError,
        ),
    ):
        return True
    if _COMPILATION_ERROR_TYPES and isinstance(exc, _COMPILATION_ERROR_TYPES):
        return True
    if isinstance(exc, RuntimeError):
        msg = str(exc).lower()
        return any(marker in msg for marker in _UNAVAILABLE_RUNTIME_MARKERS)
    return False


def _device_index(device: torch.device) -> int:
    if device.index is not None:
        return int(device.index)
    try:
        return int(torch.musa.current_device())
    except Exception:
        return 0


def _is_stream_capturing(device: torch.device | None) -> bool:
    musa_mod = getattr(torch, "musa", None)
    fn = getattr(musa_mod, "is_current_stream_capturing", None)
    if callable(fn):
        try:
            if device is not None:
                with torch_device_fn.device(device):
                    return bool(fn())
            return bool(fn())
        except Exception:
            return False
    return False


@functools.lru_cache(maxsize=16)
def _is_ph1(device_index: int) -> bool:
    try:
        return (
            tuple(torch.musa.get_device_capability(device_index))
            == _MTHREADS_CAPABILITY
        )
    except (AttributeError, OSError, RuntimeError, TypeError, ValueError):
        return False


def _get_tle_dense_module():
    """Lazily import and gate Tier 1b (``_flash_mla_dense_tle``) via ``is_tle_supported``."""
    global _TLE_DENSE_MODULE
    with _INIT_LOCK:
        if _TLE_DENSE_MODULE is not None:
            return _TLE_DENSE_MODULE or None
        try:
            import triton.experimental.tle as tle_api

            is_supported = getattr(tle_api, "is_tle_supported", None)
            if not callable(is_supported):
                _TLE_DENSE_MODULE = False
                return None

            from flaggems_vllm.runtime.backend._mthreads.ops import _flash_mla_dense_tle

            if not is_supported(_flash_mla_dense_tle.TLE_DENSE_PRIMITIVES):
                _TLE_DENSE_MODULE = False
            else:
                _TLE_DENSE_MODULE = _flash_mla_dense_tle
        except Exception as exc:
            if not _is_backend_unavailable_error(exc):
                raise
            logger.debug("flash_mla: Tier 1b unavailable (%s)", exc)
            _TLE_DENSE_MODULE = False
        return _TLE_DENSE_MODULE or None


def _supports_mthreads_common(
    q: torch.Tensor,
    block_table: torch.Tensor,
    blocked_k: torch.Tensor,
    block_size: int,
    b: int,
    s_q: int,
    cache_seqlens: torch.Tensor,
    h_q: int,
    h_kv: int,
    d: int,
    dv: int,
    causal: bool,
) -> bool:
    if not (
        causal is True
        and s_q == 1
        and b > 0
        and h_kv == _SUPPORTED_HKV
        and d == _SUPPORTED_HEAD_DIM
        and dv == _SUPPORTED_DV
        and block_size == _SUPPORTED_BLOCK_SIZE
        and q.dtype == torch.bfloat16
        and blocked_k.dtype == torch.bfloat16
        and block_table.dtype == torch.int32
        and cache_seqlens.dtype == torch.int32
        and q.device.type == "musa"
        and blocked_k.device == q.device
        and block_table.device == q.device
        and cache_seqlens.device == q.device
        and _is_ph1(_device_index(q.device))
    ):
        return False
    if (
        q.dim() not in (3, 4)
        or q.shape[0] != b
        or q.shape[-2] != h_q
        or q.shape[-1] != d
    ):
        return False
    if q.dim() == 4 and q.shape[1] != s_q:
        return False
    if block_table.dim() != 2 or block_table.shape[0] != b or block_table.shape[1] < 1:
        return False
    if cache_seqlens.dim() != 1 or cache_seqlens.shape[0] != b:
        return False
    return blocked_k.shape[-1] == d


def _supports_mthreads_640(
    q: torch.Tensor,
    blocked_k: torch.Tensor,
    block_size: int,
    h_q: int,
    d: int,
) -> bool:
    if h_q != _SUPPORTED_HQ:
        return False
    if (q.data_ptr() % 4) != 0 or (blocked_k.data_ptr() % 4) != 0:
        return False
    kv_rows = blocked_k.numel() // d
    return kv_rows >= block_size and (kv_rows % block_size) == 0


def _supports_mthreads_tle_dense(
    blocked_k: torch.Tensor,
    block_size: int,
    h_q: int,
    h_kv: int,
    d: int,
) -> bool:
    if h_q < _SUPPORTED_HQ_ALIGN or (h_q % _SUPPORTED_HQ_ALIGN) != 0:
        return False
    return blocked_k.dim() == 4 and tuple(blocked_k.shape[1:]) == (
        block_size,
        h_kv,
        d,
    )


def _sm_count(device: torch.device) -> int:
    key = str(device)
    with _INIT_LOCK:
        hit = _SM_COUNT_CACHE.get(key)
        if hit is None:
            try:
                hit = int(
                    torch.musa.get_device_properties(device).multi_processor_count
                )
            except Exception:
                hit = 60
            _SM_COUNT_CACHE[key] = hit
        return hit


_EXTLIB_NAME = "ft640tme"

_BF16_BYTES = 2
_CHUNK_N = 64
_SQUADS = 4
_SQUAD_ROWS = _SUPPORTED_HQ // _SQUADS
_V_PAGE_GRID_DIM = 8  # 8 x 8 = 64 = _SUPPORTED_BLOCK_SIZE
_MAX_CTAS = 64
_MIN_TILES_PER_SPLIT = 8
_NUM_WARPS = 4
_MAXNREG = 240
_LLC_OPTIONS = (
    "-mtgpu-opt-level=1 -mtgpu-combine-instr-with-burst=1 "
    "-mtgpu-combine-fop-instr=1 -misched=mtgpu-max-ilp -mtgpu-licm=0"
)
_TME_DESC_BYTES = 64
_DESC_BYTES_PER_CTA = 4 * _TME_DESC_BYTES  # 3 descriptors + 64 B pad
_DESC_BUF_BYTES = _MAX_CTAS * _DESC_BYTES_PER_CTA


# ============================================================================
# Shared-memory layout, barrier & hardware descriptor constants for _k_ft640
# ============================================================================
#
# Total dynamic SMEM: 196,608 B (192 KiB) via tlg.alloc((64, 1024)) +
# tlg.alloc((32, 1024)) bf16, kept live with tl.minimum(smem0, smem1):
#   [     0 .. 147455]  Q tiles: 4 squads x 36,864 B (32 rows x 576 bf16 x 2 B)
#                       Each squad has 9 K-chunks of 4,096 B (32 rows x 64 bf16)
#   [147456 .. 163839]  K_rope (at +0, shared across squads during QK step 9)
#                       overlaid with per-squad P buffers (4 squads x 4,096 B)
#   [163840 .. 196607]  K/V double-buffered ring (4 x 8,192 B = 32,768 B)
#                       K0=+0, K2=+8192, K1=+16384, K3=+24576
#
# Async barriers (1..19, initialized by thread 0):
#   1..5, 11   : count=16 (consumer -> producer release / phase sync)
#   6..10      : count=1  (producer TME load completion -> consumer)
#   12..19     : count=4  (per-squad P-buffer ping-pong pairs:
#                          sid0=(14,15), sid1=(16,17), sid2=(18,19), sid3=(12,13))

_Q_CHUNK_STRIDE_B = tl.constexpr(_SQUAD_ROWS * _CHUNK_N * _BF16_BYTES)
_Q_SQUAD_STRIDE_B = tl.constexpr(_SQUAD_ROWS * _SUPPORTED_HEAD_DIM * _BF16_BYTES)
_P_BASE_OFF_B = tl.constexpr(_SQUADS * _Q_SQUAD_STRIDE_B.value)
_P_SQUAD_STRIDE_B = tl.constexpr(_SQUAD_ROWS * _SUPPORTED_BLOCK_SIZE * _BF16_BYTES)
_KV_SLOT_BYTES = tl.constexpr(_SUPPORTED_BLOCK_SIZE * _CHUNK_N * _BF16_BYTES)
_KV_BASE_OFF_B = tl.constexpr(_P_BASE_OFF_B.value + _SQUADS * _P_SQUAD_STRIDE_B.value)

_C_HEAD_DIM = tl.constexpr(_SUPPORTED_HEAD_DIM)
_C_BF16_BYTES = tl.constexpr(_BF16_BYTES)
_C_CHUNK_N = tl.constexpr(_CHUNK_N)
_C_BLOCK_SIZE = tl.constexpr(_SUPPORTED_BLOCK_SIZE)
_C_V_PAGE_GRID_DIM = tl.constexpr(_V_PAGE_GRID_DIM)
_C_TME_K_DESC_OFF_B = tl.constexpr(_TME_DESC_BYTES)
_C_TME_V_DESC_OFF_B = tl.constexpr(2 * _TME_DESC_BYTES)

_TX_KV_PAIR_B = tl.constexpr(2 * _KV_SLOT_BYTES.value)
_TX_QK_PAIR_B = tl.constexpr(
    _TX_KV_PAIR_B.value + 2 * _SQUADS * _Q_CHUNK_STRIDE_B.value
)
_TX_ROPE_K_B = tl.constexpr(_KV_SLOT_BYTES.value)
_TX_ROPE_QK_B = tl.constexpr(_TX_ROPE_K_B.value + _SQUADS * _Q_CHUNK_STRIDE_B.value)

_BAR_QK_MID_SYNC = tl.constexpr(1)
_BAR_P_WRITE_SYNC = tl.constexpr(2)
_BAR_PV_MID_SYNC = tl.constexpr(3)
_BAR_REL_EVEN = tl.constexpr(4)
_BAR_REL_ODD = tl.constexpr(5)
_BAR_TME_K_EVEN = tl.constexpr(6)
_BAR_TME_K_ODD = tl.constexpr(7)
_BAR_TME_V_EVEN = tl.constexpr(8)
_BAR_TME_V_ODD = tl.constexpr(9)
_BAR_TME_ROPE = tl.constexpr(10)
_BAR_REL_ROPE = tl.constexpr(11)
_BAR_P_FIRST = tl.constexpr(12)
_BAR_REL_COUNT = tl.constexpr(16)
_BAR_TME_COUNT = tl.constexpr(1)
_BAR_P_COUNT = tl.constexpr(4)

_TME_DESC_WORD10_BF16_SWIZZLE = tl.constexpr(0x05 << 24)  # bf16 + swizzle mode tag
_SMEM_DESC_MASK = tl.constexpr(0x3F000)  # 6-bit 4 KiB-aligned SMEM base field
_SMEM_DESC_TAG_QK = tl.constexpr(0x340000)  # SQMMA descriptor mode tag for Q/K/P
_SMEM_DESC_TAG_V = tl.constexpr(0x540000)  # SQMMA descriptor mode tag for V
_P_SWIZZLE_ROW_MASK = tl.constexpr(0x07F0)  # (ltid << 4) masked to 2 KiB rows
_P_SWIZZLE_COL_MASK = tl.constexpr(0x0070)  # warpgroup-row XOR swizzle (16 B)
_P_SWIZZLE_XOR = tl.constexpr(0x0880)  # flip bit 11 + bit 7 for second half
_SHFL_MEMBER_MASK = 0x301F  # 8-lane sub-group shuffle mask (12319)

_LOG2E_F32 = tl.constexpr(1.0 / math.log(2.0))


# ============================================================================
# Compact static LLVM IR hardware primitives (materialized via extern_libs)
# ============================================================================
#
# All control flow, warp_specialize, 192 KiB SMEM alloc, TME descriptor init,
# online softmax recurrence, log, and O/LSE epilogue live in normal @triton.jit.
# Only PH1 hardware intrinsics not yet lowered directly by FlagTree stay here:
#   - TME 2D/4D loads & prefetch, async barrier record/init/tx/arrive/wait
#   - SQMMA m32n64k64 register-promoted [9 x <16 x i32>] accumulator bank
#     (slots 0..7=O, 8=scores/P; fully SROA'd)
#   - Vectorized LLVM maxnum/fadd/exp2 softmax helpers + <8 x bfloat> P store
#   - Non-uniform per-thread epilogue stores (p_st_bf16 / p_st_f32)
#
# CRITICAL INVARIANT: `noduplicate` on attributes #4 (@llvm.musa.async.wait,
# @llvm.musa.shfl.xor.sync.i32) and attributes #9 (@p_bar_wait) prevents LLVM
# from jump-threading async.wait into both arms of `if is_t0:` (~0.41 ms at 128x16384).

_IR_BANK = "[9 x <16 x i32>]"
_IR_DECLS = """declare <16 x i32> @llvm.musa.sqmma.bfmma.m32n64k64.mma(\
i32, i32, <16 x i32>, i32, i32, i32, i32, i32, i32, i32, i32, i32) #5
declare void @llvm.musa.sqmma.wait() #1
declare void @llvm.musa.lma.wait()
declare void @llvm.musa.tme.ld.tile.2d(\
i32, ptr addrspace(3), i64, <2 x i32>, <2 x i32>, i32, i32, i32, i32, i32, i32, i32) #6
declare void @llvm.musa.tme.ld.tile.4d(\
i32, ptr addrspace(3), i64, <4 x i32>, <4 x i32>, i32, i32, i32, i32, i32, i32, i32) #6
declare void @llvm.musa.tme.tile.prefetch.only.2d(i64, <2 x i32>, <2 x i32>, i32, i32, i32)
declare void @llvm.musa.async.bar.record(i32) #1
declare void @llvm.musa.async.init.arrival(i32, i32, i32) #1
declare void @llvm.musa.async.add.trans(i32, i32) #1
declare void @llvm.musa.async.arrive.none.phaseid(i32) #1
declare void @llvm.musa.async.wait(i32, i32) #4
declare void @llvm.musa.membar.gl() #7
declare void @llvm.musa.tme.desc.iv.context() #1
declare i32 @llvm.musa.shfl.xor.sync.i32(i32, i32, i32, ptr addrspace(5)) #4
declare <4 x float> @llvm.exp2.v4f32(<4 x float>) #2
declare <4 x float> @llvm.maxnum.v4f32(<4 x float>, <4 x float>) #2
declare <2 x float> @llvm.maxnum.v2f32(<2 x float>, <2 x float>) #2
declare float @llvm.maxnum.f32(float, float) #2"""
_IR_ATTRS = """attributes #0 = { alwaysinline nounwind }
attributes #1 = { convergent nounwind }
attributes #2 = { nounwind memory(none) }
attributes #4 = { convergent noduplicate nounwind memory(write) }
attributes #5 = { nounwind memory(read) }
attributes #6 = { nounwind memory(write) }
attributes #7 = { nounwind }
attributes #9 = { alwaysinline noduplicate nounwind }"""


def _ir_shim(fn: str, sym: str, params=(), attr: int = 0, pfx: str = "tail ") -> str:
    args = ", ".join(f"i32 %{p}" for p in params)
    return (
        f"define i32 @p_{fn}({args}) #{attr} {{\n"
        f"  {pfx}call void @llvm.musa.{sym}({args})\n  ret i32 0\n}}"
    )


def _ir_iv(xs) -> str:
    return f"<{len(xs)} x i32> <" + ", ".join(f"i32 {i}" for i in xs) + ">"


def _ir_splat(ty: str, n: int, v: str, o: str) -> str:
    return (
        f"  {o}_0 = insertelement <{n} x {ty}> poison, {ty} {v}, i64 0\n"
        f"  {o} = shufflevector <{n} x {ty}> {o}_0, <{n} x {ty}> poison, <{n} x i32> zeroinitializer"
    )


def _ir_pack2(t: str, x: str, y: str, o: str) -> str:
    return (
        f"  {t} = insertelement <2 x i32> poison, i32 {x}, i64 0\n"
        f"  {o} = insertelement <2 x i32> {t}, i32 {y}, i64 1"
    )


def _ir_load(slot: str) -> str:
    return (
        "  %p = inttoptr i64 %h to ptr addrspace(5)\n"
        f"  %ep = getelementptr {_IR_BANK}, ptr addrspace(5) %p, i64 0, i32 {slot}\n"
        "  %v = load <16 x i32>, ptr addrspace(5) %ep, align 16\n"
        "  %vf = bitcast <16 x i32> %v to <16 x float>"
    )


def _ir_store(vec: str) -> str:
    return (
        f"  %wi = bitcast <16 x float> {vec} to <16 x i32>\n"
        "  store <16 x i32> %wi, ptr addrspace(5) %ep, align 16\n  ret i32 0"
    )


def _ir_slice() -> str:
    return (
        "  %c0 = icmp eq i32 %half, 0\n"
        f"  %lo = shufflevector <16 x float> %vf, <16 x float> poison, {_ir_iv(range(8))}\n"
        f"  %hi = shufflevector <16 x float> %vf, <16 x float> poison, {_ir_iv(range(8, 16))}\n"
        "  %x = select i1 %c0, <8 x float> %lo, <8 x float> %hi"
    )


def _ir_reduce(name: str, is_max: bool) -> str:
    def op(n: int, d: str, a: str, b: str) -> str:
        vt, fn = (f"<{n} x float>", f"v{n}f32") if n else ("float", "f32")
        if is_max:
            return f"  {d} = tail call {vt} @llvm.maxnum.{fn}({vt} {a}, {vt} {b})"
        return f"  {d} = fadd {vt} {a}, {b}"

    bflies = (
        line
        for i, d in enumerate((4, 2, 1), 1)
        for line in (
            f"  %s{d} = tail call float @p_shfl_xor_f32(float %r{i - 1}, i32 {d})",
            op(0, f"%r{i}", f"%r{i - 1}", f"%s{d}"),
        )
    )
    return "\n".join(
        (
            f"define float @{name}(i64 %h, i32 %half) #0 {{",
            _ir_load("8"),
            _ir_slice(),
            f"  %a3 = shufflevector <8 x float> %x, <8 x float> poison, {_ir_iv(range(4))}",
            f"  %b3 = shufflevector <8 x float> %x, <8 x float> poison, {_ir_iv(range(4, 8))}",
            op(4, "%m4", "%a3", "%b3"),
            f"  %l = shufflevector <4 x float> %m4, <4 x float> poison, {_ir_iv((0, 1))}",
            f"  %hi4 = shufflevector <4 x float> %m4, <4 x float> poison, {_ir_iv((2, 3))}",
            op(2, "%m2", "%l", "%hi4"),
            "  %x0 = extractelement <2 x float> %m2, i64 0",
            "  %x1 = extractelement <2 x float> %m2, i64 1",
            op(0, "%r0", "%x0", "%x1"),
            *bflies,
            "  ret float %r3\n}",
        )
    )


def _build_ft640_primitives_ir() -> str:
    """Assemble the static LLVM IR primitives module for ``_k_ft640``."""
    shims = "\n".join(
        (
            _ir_shim("bar_record", "async.bar.record", ("id",)),
            _ir_shim("bar_init", "async.init.arrival", ("id", "cnt", "ph")),
            _ir_shim("bar_tx", "async.add.trans", ("id", "bytes"), pfx=""),
            _ir_shim("bar_arr", "async.arrive.none.phaseid", ("id",)),
            _ir_shim("bar_wait", "async.wait", ("id", "ph"), attr=9),
            _ir_shim("sqmma_wait", "sqmma.wait"),
            _ir_shim("lma_wait", "lma.wait"),
        )
    )
    r04, r48, r08, r816, r16 = (
        _ir_iv(range(a, b)) for a, b in ((0, 4), (4, 8), (0, 8), (8, 16), (0, 16))
    )
    offs = "<" + ", ".join(f"i32 {i * 8}" for i in range(8)) + ">"
    body = f"""define i32 @p_tme_commit() #0 {{
  tail call void @llvm.musa.membar.gl()
  tail call void @llvm.musa.tme.desc.iv.context()
  ret i32 0
}}
define i32 @p_tme_ld2(i32 %bar, i32 %smem_off, i64 %desc, i32 %bx, i32 %by, i32 %cx, i32 %cy) #0 {{
  %sp = inttoptr i32 %smem_off to ptr addrspace(3)
{_ir_pack2("%b0", "%bx", "%by", "%box")}
{_ir_pack2("%c0", "%cx", "%cy", "%crd")}
  call void @llvm.musa.tme.ld.tile.2d(\
i32 %bar, ptr addrspace(3) %sp, i64 %desc, <2 x i32> %box, <2 x i32> %crd, \
i32 1, i32 3, i32 1, i32 0, i32 2, i32 2, i32 0)
  ret i32 0
}}
define i32 @p_tme_ld4(i32 %bar, i32 %smem_off, i64 %desc, i32 %cx, i32 %page) #0 {{
  %sp = inttoptr i32 %smem_off to ptr addrspace(3)
  %crd = insertelement <4 x i32> <i32 poison, i32 0, i32 0, i32 poison>, i32 %cx, i64 0
  %crd2 = insertelement <4 x i32> %crd, i32 %page, i64 3
  call void @llvm.musa.tme.ld.tile.4d(\
i32 %bar, ptr addrspace(3) %sp, i64 %desc, <4 x i32> <i32 64, i32 8, i32 8, i32 1>, \
<4 x i32> %crd2, i32 2, i32 3, i32 1, i32 0, i32 2, i32 2, i32 0)
  ret i32 0
}}
define i32 @p_tme_pf2(i64 %desc, i32 %cx, i32 %cy) #0 {{
{_ir_pack2("%c0", "%cx", "%cy", "%crd")}
  call void @llvm.musa.tme.tile.prefetch.only.2d(\
i64 %desc, <2 x i32> splat (i32 64), <2 x i32> %crd, i32 2, i32 2, i32 0)
  ret i32 0
}}
{shims}
define i32 @p_st_f32(i64 %ptr, float %v) #0 {{
  %p = inttoptr i64 %ptr to ptr addrspace(1)
  store float %v, ptr addrspace(1) %p, align 4
  ret i32 0
}}
define i32 @p_st_bf16(i64 %ptr, float %v) #0 {{
  %p = inttoptr i64 %ptr to ptr addrspace(1)
  %b = fptrunc float %v to bfloat
  store bfloat %b, ptr addrspace(1) %p, align 2
  ret i32 0
}}
define float @p_shfl_xor_f32(float %v, i32 %d) #0 {{
  %b = bitcast float %v to i32
  %p = tail call i32 @llvm.musa.shfl.xor.sync.i32(i32 %b, i32 %d, i32 {_SHFL_MEMBER_MASK}, ptr addrspace(5) null)
  %r = bitcast i32 %p to float
  ret float %r
}}
define i64 @p_sq_new() #0 {{
  %p = alloca {_IR_BANK}, align 16, addrspace(5)
  %h = ptrtoint ptr addrspace(5) %p to i64
  ret i64 %h
}}
define i32 @p_sq_zero(i64 %h, i32 %slot) #0 {{
  %p = inttoptr i64 %h to ptr addrspace(5)
  %ep = getelementptr {_IR_BANK}, ptr addrspace(5) %p, i64 0, i32 %slot
  store <16 x i32> zeroinitializer, ptr addrspace(5) %ep, align 16
  ret i32 0
}}
define i32 @p_sq_mma(i64 %h, i32 %slot, i32 %ad, i32 %bd, i32 %tb) #0 {{
  %p = inttoptr i64 %h to ptr addrspace(5)
  %ep = getelementptr {_IR_BANK}, ptr addrspace(5) %p, i64 0, i32 %slot
  %acc = load <16 x i32>, ptr addrspace(5) %ep, align 16
  %res = tail call <16 x i32> @llvm.musa.sqmma.bfmma.m32n64k64.mma(
    i32 %ad, i32 %bd, <16 x i32> %acc, i32 0, i32 %tb, i32 0, i32 0, i32 1, i32 0, i32 0, i32 0, i32 0)
  store <16 x i32> %res, ptr addrspace(5) %ep, align 16
  ret i32 0
}}
define float @p_sq_get(i64 %h, i32 %slot, i32 %idx) #0 {{
{_ir_load("%slot")}
  %e = extractelement <16 x float> %vf, i32 %idx
  ret float %e
}}
define i32 @p_sq_scale_a(i64 %h, i32 %slot, float %a0, float %a1) #0 {{
{_ir_load("%slot")}
  %lo = shufflevector <16 x float> %vf, <16 x float> poison, {r08}
  %hi = shufflevector <16 x float> %vf, <16 x float> poison, {r816}
{_ir_splat("float", 8, "%a0", "%sv0")}
{_ir_splat("float", 8, "%a1", "%sv1")}
  %m0 = fmul <8 x float> %lo, %sv0
  %m1 = fmul <8 x float> %hi, %sv1
  %m = shufflevector <8 x float> %m0, <8 x float> %m1, {r16}
{_ir_store("%m")}
}}
{_ir_reduce("p_sq_rmax", True)}
define i32 @p_sq_exp2_only(i64 %h, i32 %half, float %sl2, float %ms) #0 {{
{_ir_load("8")}
{_ir_slice()}
{_ir_splat("float", 8, "%sl2", "%sv")}
{_ir_splat("float", 8, "%ms", "%mv")}
  %s = fmul <8 x float> %sv, %x
  %d = fsub <8 x float> %s, %mv
  %a = shufflevector <8 x float> %d, <8 x float> poison, {r04}
  %b = shufflevector <8 x float> %d, <8 x float> poison, {r48}
  %ea = tail call <4 x float> @llvm.exp2.v4f32(<4 x float> %a)
  %eb = tail call <4 x float> @llvm.exp2.v4f32(<4 x float> %b)
  %e8 = shufflevector <4 x float> %ea, <4 x float> %eb, {r08}
  %wlo = shufflevector <8 x float> %e8, <8 x float> %hi, {r16}
  %whi = shufflevector <8 x float> %lo, <8 x float> %e8, {r16}
  %w = select i1 %c0, <16 x float> %wlo, <16 x float> %whi
{_ir_store("%w")}
}}
define i32 @p_sq_st_p(i64 %h, i32 %half, i32 %p_off) #0 {{
{_ir_load("8")}
  %sp = inttoptr i32 %p_off to ptr addrspace(3)
{_ir_slice()}
  %b = fptrunc <8 x float> %x to <8 x bfloat>
  store <8 x bfloat> %b, ptr addrspace(3) %sp, align 16
  ret i32 0
}}
{_ir_reduce("p_sq_rsum", False)}
define i32 @p_sq_mask(i64 %h, i32 %tb, i32 %col0, i32 %sl, float %fill) #0 {{
{_ir_load("8")}
  %i0 = or disjoint i32 %tb, %col0
{_ir_splat("i32", 8, "%i0", "%bv")}
  %idx = add <8 x i32> %bv, {offs}
{_ir_splat("i32", 8, "%sl", "%sv")}
  %c8 = icmp slt <8 x i32> %idx, %sv
  %m16 = shufflevector <8 x i1> %c8, <8 x i1> poison, {_ir_iv([i % 8 for i in range(16)])}
{_ir_splat("float", 16, "%fill", "%fs")}
  %sel = select <16 x i1> %m16, <16 x float> %vf, <16 x float> %fs
{_ir_store("%sel")}
}}"""
    return f"{_IR_DECLS}\n{body}\n{_IR_ATTRS}\n"


_FT640_PRIMITIVES_IR = _build_ft640_primitives_ir()


_IR_CACHE_MAXSIZE = 4
_IR_CACHE_LOCK = threading.Lock()
_IR_PATH_CACHE: dict[str, str] = {}


def _materialize_ir(cache_dir: str) -> str:
    """Write the static ``ft640`` primitives ``.ll`` file into ``cache_dir``."""
    with _IR_CACHE_LOCK:
        try:
            cached = _IR_PATH_CACHE.get(cache_dir)
            if cached is not None and os.path.exists(cached):
                return cached
            digest = hashlib.sha256(_FT640_PRIMITIVES_IR.encode("utf-8")).hexdigest()[
                :16
            ]
            path = Path(cache_dir) / f"ft640-prims-{digest}.ll"
            if not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp_path = None
                try:
                    with tempfile.NamedTemporaryFile(
                        mode="w", encoding="utf-8", dir=path.parent, delete=False
                    ) as tmp:
                        tmp_path = tmp.name
                        tmp.write(_FT640_PRIMITIVES_IR)
                    os.replace(tmp_path, path)
                except BaseException:
                    if tmp_path is not None:
                        try:
                            os.unlink(tmp_path)
                        except OSError:
                            pass
                    raise
        except OSError as exc:
            raise _CacheWriteError(
                f"failed to materialize ft640 IR in {cache_dir}: {exc}"
            ) from exc
        path_str = str(path)
        if cache_dir not in _IR_PATH_CACHE and len(_IR_PATH_CACHE) >= _IR_CACHE_MAXSIZE:
            _IR_PATH_CACHE.pop(next(iter(_IR_PATH_CACHE)))
        _IR_PATH_CACHE[cache_dir] = path_str
        return path_str


def has_ft640_extlib() -> bool:
    """Return True if ``warp_specialize``, ``local_barrier``, and ``MUSAOptions`` exist."""
    if (
        tlg is None
        or not hasattr(tlg, "warp_specialize")
        or _mt_common is None
        or not callable(getattr(_mt_common, "local_barrier", None))
    ):
        return False
    try:
        from triton.backends.mthreads.compiler import MUSAOptions

        opt_fields = getattr(MUSAOptions, "__dataclass_fields__", {})
        required = (
            "enable_llc_opt",
            "llc_options",
            "maxnreg",
            "extern_libs",
            "mp31_vector_arithmetic",
            "sqmma_descriptor_abi",
        )
        if not all(name in opt_fields for name in required):
            return False
    except (ImportError, TypeError, ValueError):
        return False
    return True


_I32, _I64, _F32 = core.int32, core.int64, core.float32


def _ext_fn(sym: str, sig: tuple, ret=_I32, is_pure: bool = False):
    def _fn(*args, _semantic=None):
        return core.extern_elementwise(
            "", "", list(args), {sig: (sym, ret)}, is_pure=is_pure, _semantic=_semantic
        )

    _fn.__name__ = f"_{sym.replace('.', '_')}"
    return core.extern(_fn)


_p_tid = _ext_fn("llvm.musa.read.ptx.sreg.tid.x", (), _I32, is_pure=True)
_p_tme_commit = _ext_fn("p_tme_commit", ())
_p_tme_ld2 = _ext_fn("p_tme_ld2", (_I32, _I32, _I64, _I32, _I32, _I32, _I32))
_p_tme_ld4 = _ext_fn("p_tme_ld4", (_I32, _I32, _I64, _I32, _I32))
_p_tme_pf2 = _ext_fn("p_tme_pf2", (_I64, _I32, _I32))
_p_bar_record = _ext_fn("p_bar_record", (_I32,))
_p_bar_init = _ext_fn("p_bar_init", (_I32,) * 3)
_p_bar_tx = _ext_fn("p_bar_tx", (_I32,) * 2)
_p_bar_arr = _ext_fn("p_bar_arr", (_I32,))
_p_bar_wait = _ext_fn("p_bar_wait", (_I32,) * 2)
_p_sqmma_wait = _ext_fn("p_sqmma_wait", ())
_p_lma_wait = _ext_fn("p_lma_wait", ())
_p_st_f32 = _ext_fn("p_st_f32", (_I64, _F32))
_p_st_bf16 = _ext_fn("p_st_bf16", (_I64, _F32))
_p_sq_new = _ext_fn("p_sq_new", (), _I64)
_p_sq_zero = _ext_fn("p_sq_zero", (_I64, _I32))
_p_sq_mma = _ext_fn("p_sq_mma", (_I64, _I32, _I32, _I32, _I32))
_p_sq_scale_a = _ext_fn("p_sq_scale_a", (_I64, _I32, _F32, _F32))
_p_sq_get = _ext_fn("p_sq_get", (_I64, _I32, _I32), _F32)
_p_sq_rmax = _ext_fn("p_sq_rmax", (_I64, _I32), _F32)
_p_sq_exp2_only = _ext_fn("p_sq_exp2_only", (_I64, _I32, _F32, _F32))
_p_sq_st_p = _ext_fn("p_sq_st_p", (_I64, _I32, _I32))
_p_sq_rsum = _ext_fn("p_sq_rsum", (_I64, _I32), _F32)
_p_sq_mask = _ext_fn("p_sq_mask", (_I64, _I32, _I32, _I32, _F32))


# ============================================================================
# Hybrid @triton.jit producer/consumer kernels (640t warp_specialize)
# ============================================================================


@triton.jit
def _init_tme_descs(
    desc_base,
    q_addr,
    q_rows,
    k_addr,
    k_rows,
    npages,
    k_rstride_b,
    k_pstride_b,
    v_rstride_b,
    ctax,
    ctaz,
):
    """Build on-device 2D Q, 2D K, and 4D paged V TME descriptors (int64 safe)."""
    cidx = (ctax << 6) + ctaz
    qd = (desc_base + (cidx << 8)).to(tl.pointer_type(tl.int32))
    kd = qd + 16
    vd = qd + 32
    swz = _TME_DESC_WORD10_BF16_SWIZZLE
    qlo = q_addr.to(tl.int32)
    qhi = (q_addr.to(tl.uint64) >> 32).to(tl.int32)
    # 2D Q descriptor: [576 x q_rows] bf16, row stride 1152 B.
    tl.store(qd + 0, _C_HEAD_DIM)
    tl.store(qd + 1, q_rows)
    tl.store(qd + 2, 1)
    tl.store(qd + 3, 1)
    tl.store(qd + 4, 1)
    tl.store(qd + 5, (_C_HEAD_DIM * _C_BF16_BYTES) << 16)
    tl.store(qd + 6, 0)
    tl.store(qd + 7, 0)
    tl.store(qd + 8, 0)
    tl.store(qd + 9, 0)
    tl.store(qd + 10, swz)
    tl.store(qd + 11, 0)
    tl.store(qd + 12, qlo)
    tl.store(qd + 13, qhi)
    tl.store(qd + 14, 0)
    tl.store(qd + 15, 0)
    # 2D K descriptor: [576 x k_rows] bf16.
    krs32 = k_rstride_b.to(tl.int32)
    klo = k_addr.to(tl.int32)
    khi = (k_addr.to(tl.uint64) >> 32).to(tl.int32)
    tl.store(kd + 0, _C_HEAD_DIM)
    tl.store(kd + 1, k_rows)
    tl.store(kd + 2, 1)
    tl.store(kd + 3, 1)
    tl.store(kd + 4, 1)
    tl.store(kd + 5, krs32 << 16)
    tl.store(kd + 6, (krs32.to(tl.uint32) >> 16).to(tl.int32))
    tl.store(kd + 7, 0)
    tl.store(kd + 8, 0)
    tl.store(kd + 9, 0)
    tl.store(kd + 10, swz)
    tl.store(kd + 11, 0)
    tl.store(kd + 12, klo)
    tl.store(kd + 13, khi)
    tl.store(kd + 14, 0)
    tl.store(kd + 15, 0)
    # 4D paged V descriptor: [576 x 8 x 8 x npages] bf16.
    s2 = v_rstride_b.to(tl.int32)
    vw6 = (v_rstride_b.to(tl.uint64) >> 16).to(tl.int32) | (krs32 << 24)
    vw7 = (k_rstride_b.to(tl.uint64) >> 8).to(tl.int32)
    vw8 = k_pstride_b.to(tl.int32)
    vw9 = (k_pstride_b.to(tl.uint64) >> 32).to(tl.int32)
    tl.store(vd + 0, _C_HEAD_DIM)
    tl.store(vd + 1, _C_V_PAGE_GRID_DIM)
    tl.store(vd + 2, _C_V_PAGE_GRID_DIM)
    tl.store(vd + 3, npages)
    tl.store(vd + 4, 1)
    tl.store(vd + 5, s2 << 16)
    tl.store(vd + 6, vw6)
    tl.store(vd + 7, vw7)
    tl.store(vd + 8, vw8)
    tl.store(vd + 9, vw9)
    tl.store(vd + 10, swz)
    tl.store(vd + 11, 0)
    tl.store(vd + 12, klo)
    tl.store(vd + 13, khi)
    tl.store(vd + 14, 0)
    tl.store(vd + 15, 0)
    _p_tme_commit()


@triton.jit
def _smem_desc(addr, tag):
    return (addr & _SMEM_DESC_MASK) | tag


@triton.jit
def _prod_issue_k(
    is_t0,
    smem_base,
    qd,
    kd,
    k_row,
    qr0,
    wbar,
    wph,
    tbar,
    c0,
    c1,
    LOAD_Q: tl.constexpr,
):
    """Issue a 2-chunk K (and optional Q) TME load stage."""
    _p_bar_wait(wbar, wph)
    if is_t0:
        _p_bar_tx(tbar, _TX_QK_PAIR_B if LOAD_Q else _TX_KV_PAIR_B)
        for _ci in tl.static_range(2):
            c = c0 if _ci == 0 else c1
            x = c * _C_CHUNK_N
            ri = c & 3
            ko_slot = ((ri & 1) << 1) | (ri >> 1)
            ko = smem_base + _KV_BASE_OFF_B + ko_slot * _KV_SLOT_BYTES
            if LOAD_Q:
                qo = c * _Q_CHUNK_STRIDE_B
                for sq in tl.static_range(4):
                    _p_tme_ld2(
                        tbar,
                        smem_base + sq * _Q_SQUAD_STRIDE_B + qo,
                        qd,
                        64,
                        32,
                        x,
                        qr0 + sq * 32,
                    )
            _p_tme_ld2(tbar, ko, kd, 64, 64, x, k_row)
        _p_bar_arr(tbar)


@triton.jit
def _prod_issue_rv(
    is_t0,
    smem_base,
    qd,
    kd,
    vd,
    k_row,
    pf_row,
    qr0,
    ph11,
    LOAD_Q: tl.constexpr,
):
    """Issue K_rope (plus optional Q_rope), then 4D paged V stages + K prefetch."""
    _p_bar_wait(_BAR_REL_ROPE, ph11)
    if is_t0:
        _p_bar_tx(_BAR_TME_ROPE, _TX_ROPE_QK_B if LOAD_Q else _TX_ROPE_K_B)
        _p_tme_ld2(_BAR_TME_ROPE, smem_base + _P_BASE_OFF_B, kd, 64, 64, 512, k_row)
        if LOAD_Q:
            q_off = 8 * _Q_CHUNK_STRIDE_B
            for sq in tl.static_range(4):
                _p_tme_ld2(
                    _BAR_TME_ROPE,
                    smem_base + sq * _Q_SQUAD_STRIDE_B + q_off,
                    qd,
                    64,
                    32,
                    512,
                    qr0 + sq * 32,
                )
        _p_tme_pf2(kd, 512, pf_row)
        _p_bar_arr(_BAR_TME_ROPE)
    page = k_row >> 6
    for s in tl.static_range(4):
        wbar = _BAR_REL_EVEN if (s & 1) == 0 else _BAR_REL_ODD
        wph = 1 if s < 2 else 0
        tbar = _BAR_TME_V_EVEN if (s & 1) == 0 else _BAR_TME_V_ODD
        c0 = s * 2
        c1 = c0 + 1
        _p_bar_wait(wbar, wph)
        if is_t0:
            _p_bar_tx(tbar, _TX_KV_PAIR_B)
            for _ci in tl.static_range(2):
                c = c0 if _ci == 0 else c1
                x = c * _C_CHUNK_N
                ri = c & 3
                vo_slot = ((ri & 1) << 1) | (ri >> 1)
                vo = smem_base + _KV_BASE_OFF_B + vo_slot * _KV_SLOT_BYTES
                _p_tme_ld4(tbar, vo, vd, x, page)
                _p_tme_pf2(kd, x, pf_row)
            _p_bar_arr(tbar)


@triton.jit
def _prod_ft640(
    q_addr,
    q_rows,
    k_addr,
    k_rows,
    npages,
    k_rstride_b,
    k_pstride_b,
    v_rstride_b,
    desc_addr,
    req_ptr,
    sl_ptr,
    meta_ptr,
    stride_bt,
    qrow_stride,
    smem0,
    smem1,
):
    """Producer partition (warp 0 active): barrier/desc init + peeled TME loop."""
    _p_bar_record(19)
    tid = _p_tid()
    ctax = tl.program_id(0)
    ctaz = tl.program_id(2)
    if tid == 0:
        for bid in tl.static_range(5):
            _p_bar_init(bid + 1, _BAR_REL_COUNT, 0)
        _p_bar_init(_BAR_REL_ROPE, _BAR_REL_COUNT, 0)
        for bid in tl.static_range(5):
            _p_bar_init(bid + 6, _BAR_TME_COUNT, 0)
        for bid in tl.static_range(8):
            _p_bar_init(bid + _BAR_P_FIRST, _BAR_P_COUNT, 0)
        _init_tme_descs(
            desc_addr,
            q_addr,
            q_rows,
            k_addr,
            k_rows,
            npages,
            k_rstride_b,
            k_pstride_b,
            v_rstride_b,
            ctax,
            ctaz,
        )
    _mt_common.local_barrier()
    smem_base = tl.minimum(smem0, smem1)
    mb = meta_ptr + (ctaz << 3)
    b_start = tl.load(mb + 0)
    t_start = tl.load(mb + 1)
    b_end = tl.load(mb + 2)
    t_end = tl.load(mb + 3)
    # No early return inside tlg.warp_specialize regions.
    if tid < 32 and b_start <= b_end:
        is_t0 = tid == 0
        qrb = ctax << 7
        cidx = (ctax << 6) + ctaz
        qd = desc_addr + (cidx << 8)
        kd = qd + _C_TME_K_DESC_OFF_B
        vd = qd + _C_TME_V_DESC_OFF_B
        oi = 0
        for bi in range(b_start, b_end + 1):
            qr0 = bi * qrow_stride + qrb
            sl = tl.load(sl_ptr + bi)
            nt = tl.maximum((sl + _C_BLOCK_SIZE - 1) // _C_BLOCK_SIZE, 1)
            t0 = t_start if bi == b_start else 0
            t1 = t_end if bi == b_end else nt
            if t0 < t1:
                bt = req_ptr + bi.to(tl.int64) * stride_bt
                k_row = tl.load(bt + t0) << 6
                ntm1 = nt - 1
                # Peeled t0 loads Q once per batch; steady-state loop omits Q branches.
                pfi0 = tl.maximum(t0, tl.minimum(t0 + 1, ntm1))
                pf0 = tl.load(bt + pfi0) << 6
                for s in tl.static_range(4):
                    _prod_issue_k(
                        is_t0,
                        smem_base,
                        qd,
                        kd,
                        k_row,
                        qr0,
                        _BAR_REL_EVEN if (s & 1) == 0 else _BAR_REL_ODD,
                        1 if s < 2 else 0,
                        _BAR_TME_K_EVEN if (s & 1) == 0 else _BAR_TME_K_ODD,
                        s * 2,
                        s * 2 + 1,
                        LOAD_Q=True,
                    )
                _prod_issue_rv(
                    is_t0,
                    smem_base,
                    qd,
                    kd,
                    vd,
                    k_row,
                    pf0,
                    qr0,
                    (oi & 1) ^ 1,
                    LOAD_Q=True,
                )
                k_row = pf0
                oi += 1
                for tc in range(t0 + 1, t1):
                    pfi = tl.maximum(t0, tl.minimum(tc + 1, ntm1))
                    pf_row = tl.load(bt + pfi) << 6
                    for s in tl.static_range(4):
                        _prod_issue_k(
                            is_t0,
                            smem_base,
                            qd,
                            kd,
                            k_row,
                            qr0,
                            _BAR_REL_EVEN if (s & 1) == 0 else _BAR_REL_ODD,
                            1 if s < 2 else 0,
                            _BAR_TME_K_EVEN if (s & 1) == 0 else _BAR_TME_K_ODD,
                            s * 2,
                            s * 2 + 1,
                            LOAD_Q=False,
                        )
                    _prod_issue_rv(
                        is_t0,
                        smem_base,
                        qd,
                        kd,
                        vd,
                        k_row,
                        pf_row,
                        qr0,
                        (oi & 1) ^ 1,
                        LOAD_Q=False,
                    )
                    k_row = pf_row
                    oi += 1


@triton.jit
def _cons_tile_ft640(
    h,
    q_base,
    k_d0,
    k_d1,
    k_d2,
    k_d3,
    kr_d,
    p_desc,
    v_d0,
    v_d1,
    v_d2,
    v_d3,
    p_ptr0,
    p_ptr1,
    bar_pair_base,
    m0,
    m1,
    l0,
    l1,
    k_iter,
    t_cur,
    p_phase,
    sl2,
    sl,
    col0,
    MASKED: tl.constexpr,
):
    """Single 64-token KV tile: QK^T SQMMA, online softmax, P store, PV SQMMA."""
    _p_sq_zero(h, 8)
    k_ph = k_iter & 1
    for s in tl.static_range(4):
        if s == 2:
            _p_bar_arr(_BAR_QK_MID_SYNC)
            _p_bar_wait(_BAR_QK_MID_SYNC, k_ph)
        kb = _BAR_TME_K_EVEN if (s & 1) == 0 else _BAR_TME_K_ODD
        rb = _BAR_REL_EVEN if (s & 1) == 0 else _BAR_REL_ODD
        wph = s // 2
        _p_bar_wait(kb, wph)
        c0 = s * 2
        c1 = c0 + 1
        kd0 = k_d0 if (s & 1) == 0 else k_d2
        kd1 = k_d1 if (s & 1) == 0 else k_d3
        _p_sq_mma(
            h, 8, _smem_desc(q_base + c0 * _Q_CHUNK_STRIDE_B, _SMEM_DESC_TAG_QK), kd0, 1
        )
        _p_sqmma_wait()
        _p_sq_mma(
            h, 8, _smem_desc(q_base + c1 * _Q_CHUNK_STRIDE_B, _SMEM_DESC_TAG_QK), kd1, 1
        )
        _p_sqmma_wait()
        _p_bar_arr(rb)
    _p_bar_wait(_BAR_TME_ROPE, k_ph)
    _p_sq_mma(
        h, 8, _smem_desc(q_base + 8 * _Q_CHUNK_STRIDE_B, _SMEM_DESC_TAG_QK), kr_d, 1
    )
    _p_sqmma_wait()
    _p_bar_arr(_BAR_P_WRITE_SYNC)

    if MASKED:
        _p_sq_mask(h, t_cur << 6, col0, sl, float("-inf"))
    rm0 = _p_sq_rmax(h, 0)
    rm1 = _p_sq_rmax(h, 1)
    m0_n = tl.maximum(m0, rm0)
    m1_n = tl.maximum(m1, rm1)
    m0s = sl2 * m0_n
    m1s = sl2 * m1_n
    # Compute exp2 before bar.wait(2, k_ph) to overlap with barrier arrival latency.
    _p_sq_exp2_only(h, 0, sl2, m0s)
    _p_sq_exp2_only(h, 1, sl2, m1s)
    if MASKED:
        _p_sq_mask(h, t_cur << 6, col0, sl, 0.0)

    _p_bar_wait(_BAR_P_WRITE_SYNC, k_ph)
    _p_lma_wait()
    pp0 = p_phase & 1
    bw0 = bar_pair_base | pp0
    pw0 = p_phase >> 1
    _p_bar_arr(bw0)
    _p_bar_wait(bw0, pw0)
    ppm = p_phase + 1
    _p_sq_st_p(h, 0, p_ptr0)
    _p_sq_st_p(h, 1, p_ptr1)

    a0 = tl.math.exp2(sl2 * (m0 - m0_n))
    a1 = tl.math.exp2(sl2 * (m1 - m1_n))
    l0s = l0 * a0
    l1s = l1 * a1

    _p_sq_scale_a(h, 0, a0, a1)
    _p_bar_wait(_BAR_TME_V_EVEN, 0)
    _p_lma_wait()
    bw1 = pp0 ^ (bar_pair_base | 1)
    pw1 = (ppm >> 1) & 1
    _p_bar_arr(bw1)
    _p_bar_wait(bw1, pw1)
    pp_n = p_phase ^ 2
    _p_sq_mma(h, 0, p_desc, v_d0, 0)

    l0_n = l0s + _p_sq_rsum(h, 0)
    l1_n = l1s + _p_sq_rsum(h, 1)
    _p_sq_scale_a(h, 1, a0, a1)
    _p_sqmma_wait()
    _p_sq_mma(h, 1, p_desc, v_d1, 0)
    _p_sqmma_wait()
    _p_bar_arr(_BAR_REL_EVEN)

    _p_bar_wait(_BAR_TME_V_ODD, 0)
    _p_sq_scale_a(h, 2, a0, a1)
    _p_sq_mma(h, 2, p_desc, v_d2, 0)
    _p_sqmma_wait()
    _p_sq_scale_a(h, 3, a0, a1)
    _p_sq_mma(h, 3, p_desc, v_d3, 0)
    _p_sqmma_wait()
    _p_bar_arr(_BAR_REL_ODD)
    _p_bar_arr(_BAR_PV_MID_SYNC)
    _p_bar_wait(_BAR_PV_MID_SYNC, k_ph)

    _p_bar_wait(_BAR_TME_V_EVEN, 1)
    _p_sq_scale_a(h, 4, a0, a1)
    _p_sq_mma(h, 4, p_desc, v_d0, 0)
    _p_sqmma_wait()
    _p_sq_scale_a(h, 5, a0, a1)
    _p_sq_mma(h, 5, p_desc, v_d1, 0)
    _p_sqmma_wait()
    _p_bar_arr(_BAR_REL_EVEN)

    _p_bar_wait(_BAR_TME_V_ODD, 1)
    _p_sq_scale_a(h, 6, a0, a1)
    _p_sq_mma(h, 6, p_desc, v_d2, 0)
    _p_sqmma_wait()
    _p_sq_scale_a(h, 7, a0, a1)
    _p_sq_mma(h, 7, p_desc, v_d3, 0)
    _p_sqmma_wait()
    _p_bar_arr(_BAR_REL_ODD)

    _p_bar_arr(_BAR_REL_ROPE)
    return m0_n, m1_n, l0_n, l1_n, k_iter + 1, pp_n


@triton.jit
def _cons_ft640(
    sl_ptr,
    meta_ptr,
    o_ptr,
    lse_ptr,
    oacc_ptr,
    lseacc_ptr,
    sm_scale,
    stride_o_b,
    stride_o_h,
    stride_lse_b,
    stride_oacc_s,
    stride_oacc_h,
    stride_lseacc_s,
    smem0,
    smem1,
    SID: tl.constexpr,
    BAR_PAIR_BASE: tl.constexpr,
):
    """Consumer squad (4 warps, 32 Q rows): dynamic batch/tile loop + epilogue."""
    _p_bar_record(19)
    _mt_common.local_barrier()
    tid = _p_tid()
    ctax = tl.program_id(0)
    ctaz = tl.program_id(2)
    mb = meta_ptr + (ctaz << 3)
    b_start = tl.load(mb + 0)
    t_start = tl.load(mb + 1)
    b_end = tl.load(mb + 2)
    t_end = tl.load(mb + 3)
    slot_start = tl.load(mb + 4)
    slot_end = tl.load(mb + 5)
    # No early return inside tlg.warp_specialize regions.
    if b_start <= b_end:
        smem_base = tl.minimum(smem0, smem1)
        sl2 = sm_scale * _LOG2E_F32
        ltid = tid - (128 + SID * 128)
        r0 = (((ctax << 2) | SID) << 5) | (ltid >> 3)
        r1 = r0 | 16
        col0 = ltid & 7
        is_c0 = col0 == 0
        q_base = smem_base + SID * _Q_SQUAD_STRIDE_B
        kv_base = smem_base + _KV_BASE_OFF_B
        k_d0 = _smem_desc(kv_base + 0 * _KV_SLOT_BYTES, _SMEM_DESC_TAG_QK)
        k_d1 = _smem_desc(kv_base + 2 * _KV_SLOT_BYTES, _SMEM_DESC_TAG_QK)
        k_d2 = _smem_desc(kv_base + 1 * _KV_SLOT_BYTES, _SMEM_DESC_TAG_QK)
        k_d3 = _smem_desc(kv_base + 3 * _KV_SLOT_BYTES, _SMEM_DESC_TAG_QK)
        v_d0 = _smem_desc(kv_base + 0 * _KV_SLOT_BYTES, _SMEM_DESC_TAG_V)
        v_d1 = _smem_desc(kv_base + 2 * _KV_SLOT_BYTES, _SMEM_DESC_TAG_V)
        v_d2 = _smem_desc(kv_base + 1 * _KV_SLOT_BYTES, _SMEM_DESC_TAG_V)
        v_d3 = _smem_desc(kv_base + 3 * _KV_SLOT_BYTES, _SMEM_DESC_TAG_V)
        kr_d = _smem_desc(smem_base + _P_BASE_OFF_B, _SMEM_DESC_TAG_QK)
        p_base = smem_base + _P_BASE_OFF_B + SID * _P_SQUAD_STRIDE_B
        p_desc = _smem_desc(p_base, _SMEM_DESC_TAG_QK)
        pswz = ((ltid << 4) & _P_SWIZZLE_ROW_MASK) ^ (ltid & _P_SWIZZLE_COL_MASK)
        p_ptr0 = p_base + pswz
        p_ptr1 = p_base + (pswz ^ _P_SWIZZLE_XOR)
        h = _p_sq_new()
        k_iter = 0
        p_phase = 0
        neg_inf = float("-inf")
        for bi in range(b_start, b_end + 1):
            sl = tl.load(sl_ptr + bi)
            nt = tl.maximum((sl + _C_BLOCK_SIZE - 1) // _C_BLOCK_SIZE, 1)
            is_fb = bi == b_start
            is_lb = bi == b_end
            t0 = t_start if is_fb else 0
            t1 = t_end if is_lb else nt
            ntm1 = nt - 1
            tfe = tl.minimum(ntm1, t1)
            # Finite sentinel (-1e30) so negative single-token scores work.
            m0 = -1e30
            m1 = -1e30
            l0 = 0.0
            l1 = 0.0
            for c in tl.static_range(8):
                _p_sq_zero(h, c)
            for tc in range(t0, tfe):
                m0, m1, l0, l1, k_iter, p_phase = _cons_tile_ft640(
                    h,
                    q_base,
                    k_d0,
                    k_d1,
                    k_d2,
                    k_d3,
                    kr_d,
                    p_desc,
                    v_d0,
                    v_d1,
                    v_d2,
                    v_d3,
                    p_ptr0,
                    p_ptr1,
                    BAR_PAIR_BASE,
                    m0,
                    m1,
                    l0,
                    l1,
                    k_iter,
                    tc,
                    p_phase,
                    sl2,
                    sl,
                    col0,
                    MASKED=False,
                )
            tms = tl.maximum(ntm1, t0)
            for tc in range(tms, t1):
                m0, m1, l0, l1, k_iter, p_phase = _cons_tile_ft640(
                    h,
                    q_base,
                    k_d0,
                    k_d1,
                    k_d2,
                    k_d3,
                    kr_d,
                    p_desc,
                    v_d0,
                    v_d1,
                    v_d2,
                    v_d3,
                    p_ptr0,
                    p_ptr1,
                    BAR_PAIR_BASE,
                    m0,
                    m1,
                    l0,
                    l1,
                    k_iter,
                    tc,
                    p_phase,
                    sl2,
                    sl,
                    col0,
                    MASKED=True,
                )
            dead0 = l0 == 0.0
            dead1 = l1 == 0.0
            inv0 = tl.where(dead0, 0.0, 1.0 / l0)
            inv1 = tl.where(dead1, 0.0, 1.0 / l1)
            lse0 = tl.where(dead0, neg_inf, sm_scale * m0 + tl.log(l0))
            lse1 = tl.where(dead1, neg_inf, sm_scale * m1 + tl.log(l1))
            slot = slot_start if is_fb else (slot_end if is_lb else -1)
            # Keep if is_c0 inside each arm (hoisting triggers FlagTree 0.8.0 miscompile).
            if slot >= 0:
                if is_c0:
                    lb = lseacc_ptr + slot.to(tl.int64) * stride_lseacc_s
                    _p_st_f32((lb + r0).to(tl.int64), lse0)
                    _p_st_f32((lb + r1).to(tl.int64), lse1)
                ob = oacc_ptr + slot.to(tl.int64) * stride_oacc_s
                dst0 = ob + r0.to(tl.int64) * stride_oacc_h
                dst1 = ob + r1.to(tl.int64) * stride_oacc_h
            else:
                if is_c0:
                    lb = lse_ptr + bi.to(tl.int64) * stride_lse_b
                    _p_st_f32((lb + r0).to(tl.int64), lse0)
                    _p_st_f32((lb + r1).to(tl.int64), lse1)
                ob = o_ptr + bi.to(tl.int64) * stride_o_b
                dst0 = ob + r0.to(tl.int64) * stride_o_h
                dst1 = ob + r1.to(tl.int64) * stride_o_h
            # Scalar tl.store inside warp_specialize predicates to ltid==0; use extern stores.
            for g in tl.static_range(8):
                for j in tl.static_range(8):
                    ci = g * 64 + (col0 | (j * 8))
                    _p_st_bf16((dst0 + ci).to(tl.int64), _p_sq_get(h, g, j) * inv0)
                    _p_st_bf16((dst1 + ci).to(tl.int64), _p_sq_get(h, g, j + 8) * inv1)


@triton.jit
def _k_ft640(
    q_ptr,
    q_rows,
    k_ptr,
    k_rows,
    npages,
    k_rstride_b,
    k_pstride_b,
    v_rstride_b,
    desc_ptr,
    req_ptr,
    sl_ptr,
    meta_ptr,
    o_ptr,
    lse_ptr,
    oacc_ptr,
    lseacc_ptr,
    sm_scale,
    stride_bt,
    qrow_stride,
    stride_o_b,
    stride_o_h,
    stride_lse_b,
    stride_oacc_s,
    stride_oacc_h,
    stride_lseacc_s,
):
    """640-thread warp-specialized MLA decode kernel (1 producer + 4 squads)."""
    # 128 KiB + 64 KiB = 192 KiB SMEM; tl.minimum keeps both allocations live.
    s0 = tlg.alloc((64, 1024), dtype=tl.bfloat16)
    s1 = tlg.alloc((32, 1024), dtype=tl.bfloat16)
    p0 = tlg.local_ptr(s0, (0, 0)).to(tl.uint64).to(tl.int32)
    p1 = tlg.local_ptr(s1, (0, 0)).to(tl.uint64).to(tl.int32)
    cons_args = (
        sl_ptr,
        meta_ptr,
        o_ptr,
        lse_ptr,
        oacc_ptr,
        lseacc_ptr,
        sm_scale,
        stride_o_b,
        stride_o_h,
        stride_lse_b,
        stride_oacc_s,
        stride_oacc_h,
        stride_lseacc_s,
        p0,
        p1,
    )
    tlg.warp_specialize(
        [
            (
                _prod_ft640,
                (
                    q_ptr.to(tl.int64),
                    q_rows,
                    k_ptr.to(tl.int64),
                    k_rows,
                    npages,
                    k_rstride_b.to(tl.int64),
                    k_pstride_b.to(tl.int64),
                    v_rstride_b.to(tl.int64),
                    desc_ptr.to(tl.int64),
                    req_ptr,
                    sl_ptr,
                    meta_ptr,
                    stride_bt,
                    qrow_stride,
                    p0,
                    p1,
                ),
            ),
            (_cons_ft640, cons_args + (0, 14)),
            (_cons_ft640, cons_args + (1, 16)),
            (_cons_ft640, cons_args + (2, 18)),
            (_cons_ft640, cons_args + (3, 12)),
        ],
        worker_num_warps=[4, 4, 4, 4],
        worker_num_regs=[240, 240, 240, 240],
    )


@triton.jit
def _combine_fast(
    o_acc,
    lse_acc,
    slot_base,
    split_cnt,
    O,
    LSE,
    stride_o_s,
    stride_o_h,
    stride_lse_s,
    stride_o_b_out,
    stride_o_h_out,
    stride_lse_b_out,
    BLOCK_H: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Combine split batches with an unrolled ``cnt == 2`` fast path."""
    bs = tl.program_id(1)
    cnt = tl.load(split_cnt + bs)
    if cnt < 1:
        return
    pid_h = tl.program_id(0)
    cc = tl.program_id(2)
    sb = tl.load(slot_base + bs)
    head = (pid_h * BLOCK_H + tl.arange(0, BLOCK_H))[:, None]
    cols = tl.arange(0, BLOCK_C)[None, :]
    lse_base = lse_acc + sb * stride_lse_s + head
    o_base = o_acc + sb * stride_o_s + head * stride_o_h + cc * BLOCK_C
    if cnt == 2:
        l0 = tl.load(lse_base)
        l1 = tl.load(lse_base + stride_lse_s)
        m = tl.maximum(l0, l1)
        dead = m == float("-inf")
        ms = tl.where(dead, 0.0, m)
        w0 = tl.where(dead, 0.0, tl.exp(l0 - ms))
        w1 = tl.where(dead, 0.0, tl.exp(l1 - ms))
        inv = tl.where((w0 + w1) == 0.0, 0.0, 1.0 / (w0 + w1))
        o0 = tl.load(o_base + cols).to(tl.float32)
        o1 = tl.load(o_base + stride_o_s + cols).to(tl.float32)
        out = tl.where(dead, 0.0, (o0 * w0 + o1 * w1) * inv)
        tl.store(
            O + bs * stride_o_b_out + head * stride_o_h_out + cc * BLOCK_C + cols,
            out.to(O.dtype.element_ty),
        )
        if cc == 0:
            tl.store(
                LSE + bs * stride_lse_b_out + head,
                tl.where(dead, float("-inf"), m + tl.log(w0 + w1)),
            )
        return
    m = tl.full([BLOCK_H, 1], float("-inf"), dtype=tl.float32)
    for s in range(0, cnt):
        m = tl.maximum(m, tl.load(lse_base + s * stride_lse_s))
    acc = tl.zeros([BLOCK_H, BLOCK_C], dtype=tl.float32)
    den = tl.zeros([BLOCK_H, 1], dtype=tl.float32)
    dead = m == float("-inf")
    ms = tl.where(dead, 0.0, m)
    for s in range(0, cnt):
        lv = tl.load(lse_base + s * stride_lse_s)
        w = tl.where(dead, 0.0, tl.exp(lv - ms))
        acc += w * tl.load(o_base + s * stride_o_s + cols).to(tl.float32)
        den += w
    inv = tl.where(den == 0.0, 0.0, 1.0 / den)
    out = tl.where(dead, 0.0, acc * inv)
    tl.store(
        O + bs * stride_o_b_out + head * stride_o_h_out + cc * BLOCK_C + cols,
        out.to(O.dtype.element_ty),
    )
    if cc == 0:
        tl.store(
            LSE + bs * stride_lse_b_out + head,
            tl.where(dead, float("-inf"), m + tl.log(den)),
        )


def _spec_tag(val) -> int:
    if isinstance(val, torch.Tensor):
        return 0 if (val.data_ptr() % 16 == 0) else 1
    if isinstance(val, int) and not isinstance(val, bool):
        if val == 1:
            return 2
        return 0 if (val % 16 == 0) else 1
    return 0


class _CachedLaunch:
    """Cache a compiled Triton kernel for direct ``kernel.run`` relaunch.

    Skips ``JITFunction.run`` argument re-binding and cache-key rebuild on hot
    paths while forwarding the trailing ``tl.constexpr`` arguments expected by
    FlagTree's ``MusaLauncher``.
    """

    __slots__ = ("kernel", "fn", "tail")

    def __init__(self, kernel, tail=()):
        self.kernel = kernel
        self.fn = kernel.run
        self.tail = tuple(tail)

    def __call__(self, grid, stream, *args):
        kernel = self.kernel
        self.fn(
            grid[0],
            grid[1] if len(grid) > 1 else 1,
            grid[2] if len(grid) > 2 else 1,
            stream,
            kernel.function,
            kernel.packed_metadata,
            None,
            None,
            None,
            *args,
            *self.tail,
        )


_MAIN_LAUNCH_CACHE: dict[tuple, _CachedLaunch] = {}
_PREP_LAUNCH_CACHE: dict[tuple, _CachedLaunch] = {}
_COMB_LAUNCH_CACHE: dict[tuple, _CachedLaunch] = {}


def _launch_cached(cache, key, kernel, grid, stream, args, tail=(), kwargs=None):
    launcher = cache.get(key)
    if launcher is not None and stream is not None:
        launcher(grid, stream, *args)
        return
    compiled = kernel[grid](*args, **(kwargs or {}))
    if compiled is not None and hasattr(compiled, "packed_metadata"):
        cache[key] = _CachedLaunch(compiled, tail=tail)


def _ft640_launch_kwargs() -> dict:
    cache_dir = os.environ.get("TRITON_CACHE_DIR", str(Path.home() / ".triton/cache"))
    return {
        "num_warps": _NUM_WARPS,
        "maxnreg": _MAXNREG,
        "enable_llc_opt": False,
        "llc_options": _LLC_OPTIONS,
        "extern_libs": {_EXTLIB_NAME: _materialize_ir(cache_dir)},
    }


def probe_ft640_extlib(device: torch.device) -> None:
    """Compile-probe ``_k_ft640`` with the static ``ft640`` primitives IR."""
    q_p = torch.empty(
        (1, 1, _SUPPORTED_HQ, _SUPPORTED_HEAD_DIM), dtype=torch.bfloat16, device=device
    )
    k_p = torch.empty(
        (1, _SUPPORTED_BLOCK_SIZE, 1, _SUPPORTED_HEAD_DIM),
        dtype=torch.bfloat16,
        device=device,
    )
    bt_p = torch.empty((1, 1), dtype=torch.int32, device=device)
    sl_p = torch.empty((1,), dtype=torch.int32, device=device)
    meta_p = torch.empty((8,), dtype=torch.int32, device=device)
    desc_p = torch.empty((_DESC_BUF_BYTES,), dtype=torch.uint8, device=device)
    o_p = torch.empty(
        (1, _SUPPORTED_HQ, _SUPPORTED_DV), dtype=torch.bfloat16, device=device
    )
    lse_p = torch.empty((1, _SUPPORTED_HQ), dtype=torch.float32, device=device)
    oacc_p = torch.empty(
        (2, _SUPPORTED_HQ, _SUPPORTED_DV), dtype=torch.bfloat16, device=device
    )
    lseacc_p = torch.empty((2, _SUPPORTED_HQ), dtype=torch.float32, device=device)
    _k_ft640.warmup(
        q_p,
        _SUPPORTED_HQ,
        k_p,
        _SUPPORTED_BLOCK_SIZE,
        1,
        _SUPPORTED_HEAD_DIM * _BF16_BYTES,
        _SUPPORTED_BLOCK_SIZE * _SUPPORTED_HEAD_DIM * _BF16_BYTES,
        _V_PAGE_GRID_DIM * _SUPPORTED_HEAD_DIM * _BF16_BYTES,
        desc_p,
        bt_p,
        sl_p,
        meta_p,
        o_p,
        lse_p,
        oacc_p,
        lseacc_p,
        float(_SUPPORTED_HEAD_DIM**-0.5),
        1,
        _SUPPORTED_HQ,
        o_p.stride(0),
        o_p.stride(1),
        lse_p.stride(0),
        oacc_p.stride(0),
        oacc_p.stride(1),
        lseacc_p.stride(0),
        **_ft640_launch_kwargs(),
        grid=(1, 1, 1),
    )


def run_ft640_extlib(
    q: torch.Tensor,
    blocked_k: torch.Tensor,
    block_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    sm_scale: float,
    b: int,
    h_q: int,
    dv: int,
    d: int,
    num_ctas: int,
) -> torch.Tensor:
    """Execute Tier 1a hybrid ``ft640`` kernel and return ``(b, h_q, dv)`` BF16 output."""
    if num_ctas <= 0 or num_ctas > _MAX_CTAS:
        raise ValueError(f"ft640 kernel requires 1 <= num_ctas <= {_MAX_CTAS}")

    dev = q.device
    dev_idx = _device_index(dev)
    npages = (blocked_k.numel() // d) // _SUPPORTED_BLOCK_SIZE
    q_rows = b * h_q
    k_rows = npages * _SUPPORTED_BLOCK_SIZE
    k_rstride_b = d * _BF16_BYTES
    k_pstride_b = _SUPPORTED_BLOCK_SIZE * d * _BF16_BYTES
    v_rstride_b = _V_PAGE_GRID_DIM * d * _BF16_BYTES
    qrow_stride = q.stride(0) // q.stride(-2)
    stride_bt = block_table.stride(0)

    max_slots = b + num_ctas
    slot_base = torch.empty((b,), dtype=torch.int32, device=dev)
    split_cnt = torch.empty((b,), dtype=torch.int32, device=dev)
    meta = torch.empty((num_ctas * 8,), dtype=torch.int32, device=dev)
    o_acc = torch.empty((max_slots, h_q, dv), dtype=torch.bfloat16, device=dev)
    lse_acc = torch.empty((max_slots, h_q), dtype=torch.float32, device=dev)
    o = torch.empty((b, h_q, dv), dtype=torch.bfloat16, device=dev)
    lse = torch.empty((b, h_q), dtype=torch.float32, device=dev)
    desc_buf = torch.empty((_DESC_BUF_BYTES,), dtype=torch.uint8, device=dev)

    try:
        stream = getattr(torch.musa.current_stream(dev), "musa_stream", None)
    except Exception:
        stream = None

    # 1. Dynamic cross-tile scheduler prep.
    if b <= 256:
        block_b = max(16, triton.next_power_of_2(b))
        prep_args = (cache_seqlens, slot_base, split_cnt, meta, b)
        _launch_cached(
            _PREP_LAUNCH_CACHE,
            (dev_idx, num_ctas, block_b, *map(_spec_tag, prep_args)),
            _sched_prep_vec_kernel,
            (num_ctas,),
            stream,
            prep_args,
            tail=(num_ctas, _MIN_TILES_PER_SPLIT, _SUPPORTED_BLOCK_SIZE, block_b),
            kwargs={
                "PARTS": num_ctas,
                "MIN_TILES_PER_SPLIT": _MIN_TILES_PER_SPLIT,
                "BLOCK_N": _SUPPORTED_BLOCK_SIZE,
                "BLOCK_B": block_b,
                "num_warps": 2,
            },
        )
    else:
        cum = torch.empty((b + 1,), dtype=torch.int32, device=dev)
        _sched_prep_kernel[(1,)](
            cache_seqlens,
            cum,
            slot_base,
            split_cnt,
            meta,
            b,
            PARTS=num_ctas,
            MIN_TILES_PER_SPLIT=_MIN_TILES_PER_SPLIT,
            BLOCK_N=_SUPPORTED_BLOCK_SIZE,
            num_warps=1,
        )

    # 2. Main 640-thread TME kernel.
    stride_o_b = o.stride(0)
    stride_o_h = o.stride(1)
    stride_lse_b = lse.stride(0)
    stride_oacc_s = o_acc.stride(0)
    stride_oacc_h = o_acc.stride(1)
    stride_lseacc_s = lse_acc.stride(0)

    main_args = (
        q,
        q_rows,
        blocked_k,
        k_rows,
        npages,
        k_rstride_b,
        k_pstride_b,
        v_rstride_b,
        desc_buf,
        block_table,
        cache_seqlens,
        meta,
        o,
        lse,
        o_acc,
        lse_acc,
        float(sm_scale),
        stride_bt,
        qrow_stride,
        stride_o_b,
        stride_o_h,
        stride_lse_b,
        stride_oacc_s,
        stride_oacc_h,
        stride_lseacc_s,
    )
    _launch_cached(
        _MAIN_LAUNCH_CACHE,
        (dev_idx, *map(_spec_tag, main_args)),
        _k_ft640,
        (1, 1, num_ctas),
        stream,
        main_args,
        kwargs=_ft640_launch_kwargs(),
    )

    # 3. Combine split batches (unsplit batches already wrote O/LSE directly).
    bh = 8 if b >= 64 else 16
    bc = 128
    comb_args = (
        o_acc,
        lse_acc,
        slot_base,
        split_cnt,
        o,
        lse,
        stride_oacc_s,
        stride_oacc_h,
        stride_lseacc_s,
        stride_o_b,
        stride_o_h,
        stride_lse_b,
    )
    _launch_cached(
        _COMB_LAUNCH_CACHE,
        (dev_idx, bh, bc, *map(_spec_tag, comb_args)),
        _combine_fast,
        (h_q // bh, b, dv // bc),
        stream,
        comb_args,
        tail=(bh, bc),
        kwargs={"BLOCK_H": bh, "BLOCK_C": bc, "num_warps": 4},
    )

    return o


@triton.jit
def _sched_prep_vec_kernel(
    Seqlens,
    SlotBase,
    SplitCnt,
    Meta,
    B,
    PARTS: tl.constexpr,
    MIN_TILES_PER_SPLIT: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_B: tl.constexpr,
):
    """Build dynamic cross-tile scheduler metadata for B <= 256 (one partition per CTA)."""
    p = tl.program_id(0)
    offs_b = tl.arange(0, BLOCK_B)
    b_mask = offs_b < B
    lens = tl.load(Seqlens + offs_b, mask=b_mask, other=0)
    nblks = tl.where(b_mask, tl.maximum((lens + BLOCK_N - 1) // BLOCK_N, 1), 0)
    c1 = tl.cumsum(nblks, axis=0)
    c0 = c1 - nblks
    total = tl.sum(nblks, axis=0)

    active = tl.minimum(
        PARTS, tl.maximum(tl.minimum(B, PARTS), total // MIN_TILES_PER_SPLIT)
    )
    active = tl.maximum(active, 1)
    base = total // active
    rem = total % active
    cutoff = rem * (base + 1)
    base_safe = tl.maximum(base, 1)

    p0 = tl.where(c0 < cutoff, c0 // (base + 1), rem + (c0 - cutoff) // base_safe)
    t_last = tl.maximum(c1 - 1, 0)
    p1 = tl.where(
        t_last < cutoff, t_last // (base + 1), rem + (t_last - cutoff) // base_safe
    )
    cnt = tl.where(b_mask, p1 - p0 + 1, 0)
    # Only batches crossing a partition boundary (cnt >= 2) use O_acc; unsplit
    # batches write O/LSE directly and are skipped by _combine_fast.
    is_split = b_mask & (cnt >= 2)
    slot_inc = tl.where(is_split, cnt, 0)
    slot_end = tl.cumsum(slot_inc, axis=0)
    slot_base_v = tl.where(is_split, slot_end - slot_inc, -1)

    if p == 0:
        tl.store(SlotBase + offs_b, slot_base_v, mask=b_mask)
        tl.store(SplitCnt + offs_b, tl.where(is_split, cnt, 0), mask=b_mask)

    if p < active:
        t0 = p * (base + 1) if p < rem else rem * (base + 1) + (p - rem) * base
        sz = (base + 1) if p < rem else base
        t1 = t0 + sz

        w_beg = tl.sum((b_mask & (c1 <= t0)).to(tl.int32), axis=0)
        w_end = tl.sum((b_mask & (c1 < t1)).to(tl.int32), axis=0)

        m_beg = b_mask & (offs_b == w_beg)
        c_wb = tl.sum(tl.where(m_beg, c0, 0), axis=0)
        sb0 = tl.sum(tl.where(m_beg, slot_base_v, 0), axis=0)
        p0_wb = tl.sum(tl.where(m_beg, p0, 0), axis=0)
        beg_tile = t0 - c_wb
        slot0 = sb0 + (p - p0_wb) if sb0 >= 0 else -1

        m_end = b_mask & (offs_b == w_end)
        c_we = tl.sum(tl.where(m_end, c0, 0), axis=0)
        sb1 = tl.sum(tl.where(m_end, slot_base_v, 0), axis=0)
        end_tile = t1 - c_we
        slot1 = sb1 if ((w_end != w_beg) & (sb1 >= 0)) else -1
    else:
        w_beg, beg_tile, w_end, end_tile, slot0, slot1 = 0, 0, -1, 0, -1, -1

    tl.store(Meta + p * 8 + 0, w_beg)
    tl.store(Meta + p * 8 + 1, beg_tile)
    tl.store(Meta + p * 8 + 2, w_end)
    tl.store(Meta + p * 8 + 3, end_tile)
    tl.store(Meta + p * 8 + 4, slot0)
    tl.store(Meta + p * 8 + 5, slot1)
    tl.store(Meta + p * 8 + 6, 0)
    tl.store(Meta + p * 8 + 7, 0)


@triton.jit
def _sched_prep_kernel(
    Seqlens,
    Cum,
    SlotBase,
    SplitCnt,
    Meta,
    B,
    PARTS: tl.constexpr,
    MIN_TILES_PER_SPLIT: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Scalar fallback prep kernel for large batches (B > 256)."""
    total = 0
    for i in range(B):
        n = tl.load(Seqlens + i)
        nblk = tl.maximum((n + BLOCK_N - 1) // BLOCK_N, 1)
        tl.store(Cum + i, total)
        total += nblk
    tl.store(Cum + B, total)

    active = tl.minimum(
        PARTS, tl.maximum(tl.minimum(B, PARTS), total // MIN_TILES_PER_SPLIT)
    )
    active = tl.maximum(active, 1)
    base = total // active
    rem = total % active
    cutoff = rem * (base + 1)
    base_safe = tl.maximum(base, 1)

    slot = 0
    for i in range(B):
        c0 = tl.load(Cum + i)
        c1 = tl.load(Cum + i + 1)
        p0 = c0 // (base + 1) if c0 < cutoff else rem + (c0 - cutoff) // base_safe
        t_last = c1 - 1
        p1 = (
            t_last // (base + 1)
            if t_last < cutoff
            else rem + (t_last - cutoff) // base_safe
        )
        cnt = p1 - p0 + 1
        if cnt >= 2:
            tl.store(SlotBase + i, slot)
            tl.store(SplitCnt + i, cnt)
            slot += cnt
        else:
            tl.store(SlotBase + i, -1)
            tl.store(SplitCnt + i, 0)

    w = 0
    for p in range(PARTS):
        if p < active:
            t0 = p * (base + 1) if p < rem else rem * (base + 1) + (p - rem) * base
            sz = (base + 1) if p < rem else base
            t1 = t0 + sz
            while tl.load(Cum + w + 1) <= t0:
                w += 1
            w_beg = w
            beg_tile = t0 - tl.load(Cum + w_beg)
            w2 = w_beg
            while tl.load(Cum + w2 + 1) < t1:
                w2 += 1
            w_end = w2
            end_tile = t1 - tl.load(Cum + w_end)

            sb0 = tl.load(SlotBase + w_beg)
            if sb0 >= 0:
                c_wb = tl.load(Cum + w_beg)
                p0_wb = (
                    c_wb // (base + 1)
                    if c_wb < cutoff
                    else rem + (c_wb - cutoff) // base_safe
                )
                slot0 = sb0 + (p - p0_wb)
            else:
                slot0 = -1

            if w_end != w_beg:
                sb1 = tl.load(SlotBase + w_end)
                slot1 = sb1 if sb1 >= 0 else -1
            else:
                slot1 = -1
        else:
            w_beg, beg_tile, w_end, end_tile, slot0, slot1 = 0, 0, -1, 0, -1, -1

        tl.store(Meta + p * 8 + 0, w_beg)
        tl.store(Meta + p * 8 + 1, beg_tile)
        tl.store(Meta + p * 8 + 2, w_end)
        tl.store(Meta + p * 8 + 3, end_tile)
        tl.store(Meta + p * 8 + 4, slot0)
        tl.store(Meta + p * 8 + 5, slot1)
        tl.store(Meta + p * 8 + 6, 0)
        tl.store(Meta + p * 8 + 7, 0)


def _run_probe(cache: dict[int, bool], device: torch.device, label: str, fn) -> bool:
    dev_idx = _device_index(device)
    cached = cache.get(dev_idx)
    if cached is not None:
        return cached
    if _is_stream_capturing(device):
        return False
    with _INIT_LOCK:
        cached = cache.get(dev_idx)
        if cached is not None:
            return cached
        if _is_stream_capturing(device):
            return False
        try:
            with torch_device_fn.device(device):
                fn()
            cache[dev_idx] = True
            return True
        except Exception as exc:
            if not _is_backend_unavailable_error(exc):
                raise
            logger.warning(
                "flash_mla: %s compile probe failed (%s); falling back",
                label,
                exc,
            )
            cache[dev_idx] = False
            return False


def _ensure_tier1a_probed(device: torch.device) -> bool:
    return _run_probe(
        _TIER1A_PROBE_CACHE, device, "Tier 1a", lambda: probe_ft640_extlib(device)
    )


def _ensure_tier1b_probed(
    tle_dense,
    q_in: torch.Tensor,
    bk_in: torch.Tensor,
    bt_in: torch.Tensor,
    cs_in: torch.Tensor,
    d: int,
    dv: int,
) -> bool:
    def _probe() -> None:
        q_c = q_in.view(-1, d)
        kv_u8 = bk_in.view(torch.uint8)
        out_p = torch.empty((1, dv), dtype=q_in.dtype, device=q_in.device)
        lse_p = torch.empty((1,), dtype=torch.float32, device=q_in.device)
        jit_fn = getattr(
            tle_dense._attention_dense_ws,
            "jit_function",
            tle_dense._attention_dense_ws,
        )
        jit_fn.warmup(
            q_c,
            kv_u8,
            bt_in,
            cs_in,
            out_p,
            out_p,
            lse_p,
            float((1.0 / math.sqrt(d)) * _LOG2E_F32.value),
            bt_in.stride(0),
            kv_u8.stride(0),
            kv_u8.shape[0],
            HEAD_GROUPS=1,
            PARTS=1,
            extern_libs=tle_dense._extern_libs(),
            **tle_dense._DENSE_TLE_OPTS,
            grid=(1, 1, 1),
        )

    return _run_probe(_TIER1B_PROBE_CACHE, q_in.device, "Tier 1b", _probe)


def flash_mla(
    q,
    block_table,
    blocked_k,
    max_seqlen_pad,
    block_size,
    b,
    s_q,
    cache_seqlens,
    h_q,
    h_kv,
    d,
    dv,
    causal,
):
    """MThreads MLA decode entry point with 3-tier fallback cascade."""
    logger.debug("GEMS_MTHREADS FLASH_MLA")
    if not _force_triton_flash_mla() and _supports_mthreads_common(
        q,
        block_table,
        blocked_k,
        block_size,
        b,
        s_q,
        cache_seqlens,
        h_q,
        h_kv,
        d,
        dv,
        causal,
    ):
        q_in = bk_in = bt_in = cs_in = None

        def _ensure_contig():
            nonlocal q_in, bk_in, bt_in, cs_in
            if q_in is None:
                q_in = q if q.is_contiguous() else q.contiguous()
                bk_in = (
                    blocked_k if blocked_k.is_contiguous() else blocked_k.contiguous()
                )
                bt_in = (
                    block_table
                    if block_table.is_contiguous()
                    else block_table.contiguous()
                )
                cs_in = (
                    cache_seqlens
                    if cache_seqlens.is_contiguous()
                    else cache_seqlens.contiguous()
                )

        # Tier 1a: hybrid @triton.jit + static LLVM IR primitives (no FlagTree edits).
        if _supports_mthreads_640(q, blocked_k, block_size, h_q, d):
            num_sms = _sm_count(q.device)
            if 0 < num_sms <= _MAX_CTAS and has_ft640_extlib():
                _ensure_contig()
                if _ensure_tier1a_probed(q_in.device):
                    try:
                        sm_scale = 1.0 / math.sqrt(d)
                        with torch_device_fn.device(q_in.device):
                            out = run_ft640_extlib(
                                q_in,
                                bk_in,
                                bt_in,
                                cs_in,
                                sm_scale,
                                b,
                                h_q,
                                dv,
                                d,
                                num_sms,
                            )
                        return out.view(b, s_q, h_q, dv)
                    except Exception as exc:
                        if not _is_backend_unavailable_error(exc):
                            raise
                        logger.warning(
                            "flash_mla: Tier 1a unavailable (%s); "
                            "falling back to Tier 1b",
                            exc,
                        )

        # Tier 1b: _flash_mla_dense_tle (h_q % 64 == 0, misaligned fallback, or Tier 1a fallback).
        if _supports_mthreads_tle_dense(blocked_k, block_size, h_q, h_kv, d):
            tle_dense = _get_tle_dense_module()
            if tle_dense is not None:
                _ensure_contig()
                if _ensure_tier1b_probed(tle_dense, q_in, bk_in, bt_in, cs_in, d, dv):
                    effective_pad = (
                        int(max_seqlen_pad)
                        if max_seqlen_pad and max_seqlen_pad > 0
                        else (
                            int(block_table.shape[1]) * int(block_size)
                            if block_table.dim() == 2
                            else 0
                        )
                    )
                    try:
                        with torch_device_fn.device(q_in.device):
                            return tle_dense.flash_mla_dense_tle(
                                q_in,
                                bt_in,
                                bk_in,
                                cs_in,
                                b,
                                h_q,
                                d,
                                dv,
                                max_seqlen_pad=effective_pad,
                            )
                    except Exception as exc:
                        if not _is_backend_unavailable_error(exc):
                            raise
                        logger.warning(
                            "flash_mla: Tier 1b unavailable (%s); "
                            "falling back to generic kernel",
                            exc,
                        )

    return flash_mla_generic(
        q,
        block_table,
        blocked_k,
        max_seqlen_pad,
        block_size,
        b,
        s_q,
        cache_seqlens,
        h_q,
        h_kv,
        d,
        dv,
        causal,
    )
