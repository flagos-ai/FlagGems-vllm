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

Tier 1  : 640-thread warp-specialized TLE kernel (PH1, bf16, causal, s_q=1,
          h_q=128, h_kv=1, d=576, dv=512, block_size=64, max_seqlen_pad > 1280).
Tier 1b : ``_flash_mla_dense_tle`` (PH1, bf16, causal, s_q=1, h_q % 64 == 0,
          h_kv=1, d=576, dv=512, block_size=64; used for max_seqlen_pad <= 1280,
          h_q != 128, or when Tier 1 is unavailable on older FlagTree builds).
Tier 2  : ``flaggems_vllm.ops.flash_mla`` generic portable Triton fallback.
"""

import functools
import inspect
import logging
import math
import threading

import torch
import triton
import triton.language as tl

try:
    import triton.experimental.tle.language as tle
    from triton.experimental.tle.language import gpu as tlg
except Exception:
    tle = None
    tlg = None

try:
    from triton.tools.tensor_descriptor import TensorDescriptor
except Exception:
    TensorDescriptor = None

from flaggems_vllm.ops.flash_mla import _force_triton_flash_mla
from flaggems_vllm.ops.flash_mla import flash_mla as flash_mla_generic
from flaggems_vllm.runtime import torch_device_fn
from flaggems_vllm.utils.triton_version_utils import has_triton_tle

logger = logging.getLogger(__name__)


_MTHREADS_CAPABILITY = (3, 1)
_SUPPORTED_HEAD_DIM = 576
_SUPPORTED_DV = 512
_SUPPORTED_HQ = 128
_SUPPORTED_HQ_ALIGN = 64
_SUPPORTED_HKV = 1
_SUPPORTED_BLOCK_SIZE = 64
_TIER1_MIN_PAD_EXCLUSIVE = 1280

_BLOCK_H = 128
_BLOCK_N = 64
_SQUADS = 4
_WS_WARPS = 4
_B1_SPLITS = 26
_MIN_TILES_PER_SPLIT = 20
_MAXNREG = 240
_COMBINE_WARPS_DYN = 8
_COMBINE_WARPS_FIXED = 4
_COMBINE_BH_FIXED = 16

# Enable mtgpu O1 per kernel without altering global defaults (combining O1 with
# -misched=mtgpu-max-ilp and r2s_permute_n=True causes silent inf/nan corruption).
_LLC_OPTIONS = "-mtgpu-opt-level=1"

_COMMON_640_KWARGS = {
    "BLOCK_H": _BLOCK_H,
    "BLOCK_N": _BLOCK_N,
    "PAGE_SIZE": _SUPPORTED_BLOCK_SIZE,
    "WS_WARPS": _WS_WARPS,
    "SQUADS": _SQUADS,
    "num_warps": _WS_WARPS,
    "llc_options": _LLC_OPTIONS,
    "enable_llc_opt": False,
    "maxnreg": _MAXNREG,
    "reduce_bst": True,
    "disable_mtgpu_licm": True,
    "fast_exp2": True,
    "auto_r2s_copy": True,
    "r2s_permute_n": True,
    "tma_auto_group": True,
}

_SM_COUNT_CACHE: dict = {}
_TIER1_PROBE_CACHE: dict[int, bool] = {}
_TIER1B_PROBE_CACHE: dict[int, bool] = {}
_TLE_DENSE_MODULE = None
_INIT_LOCK = threading.Lock()


def _reset_probe_caches() -> None:
    """Clear cached Tier 1 / Tier 1b probe and module discovery results."""
    global _TLE_DENSE_MODULE
    with _INIT_LOCK:
        _TIER1_PROBE_CACHE.clear()
        _TIER1B_PROBE_CACHE.clear()
        _TLE_DENSE_MODULE = None
    has_mthreads_mla_tle.cache_clear()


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


def _is_oom_error(exc: BaseException) -> bool:
    if isinstance(exc, MemoryError):
        return True
    for owner in (
        torch,
        getattr(torch, "cuda", None),
        getattr(torch, "musa", None),
    ):
        oom_cls = (
            getattr(owner, "OutOfMemoryError", None) if owner is not None else None
        )
        if isinstance(oom_cls, type) and isinstance(exc, oom_cls):
            return True
    return False


def _is_backend_unavailable_error(exc: BaseException) -> bool:
    """Return True only for compiler/API unavailability errors; False re-raises."""
    if _is_oom_error(exc):
        return False
    if isinstance(
        exc,
        (
            ImportError,
            AttributeError,
            TypeError,
            ValueError,
            NotImplementedError,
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


def _is_stream_capturing(device: torch.device) -> bool:
    musa_mod = getattr(torch, "musa", None)
    fn = getattr(musa_mod, "is_current_stream_capturing", None)
    if callable(fn):
        try:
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


@functools.lru_cache(maxsize=1)
def has_mthreads_mla_tle() -> bool:
    """Return True when the installed FlagTree exposes folded MUSA TLE APIs for Tier 1."""
    if not has_triton_tle(3, 6, 0):
        return False
    try:
        import triton.experimental.tle.language as tle_lang
        from triton.experimental.tle.language import gpu as tlg_lang
        from triton.tools.tensor_descriptor import TensorDescriptor  # noqa: F401
    except Exception:
        return False

    required_tlg = (
        "alloc",
        "alloc_barriers",
        "barrier_arrive",
        "barrier_wait",
        "copy",
        "prefetch",
        "swizzled_shared_layout",
        "wgmma",
        "wgmma_wait",
        "warp_id",
        "warp_specialize",
        "PENDING",
        "READY",
    )
    if not hasattr(tle_lang, "pipe") or not all(
        hasattr(tlg_lang, name) for name in required_tlg
    ):
        return False

    try:
        if "barriers" not in inspect.signature(tle_lang.pipe).parameters:
            return False
        from triton.backends.mthreads.compiler import MUSAOptions

        opt_fields = getattr(MUSAOptions, "__dataclass_fields__", {})
        required_opts = (
            "reduce_bst",
            "disable_mtgpu_licm",
            "fast_exp2",
            "auto_r2s_copy",
            "r2s_permute_n",
            "tma_auto_group",
            "llc_options",
            "enable_llc_opt",
            "maxnreg",
        )
        if not all(name in opt_fields for name in required_opts):
            return False
    except (ImportError, TypeError, ValueError):
        return False
    return True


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
    if h_q != _SUPPORTED_HQ:
        return False
    if not _supports_mthreads_common(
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
        return False
    kv_rows = blocked_k.numel() // d
    return kv_rows >= block_size and (kv_rows % block_size) == 0


def _supports_mthreads_tle_dense(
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
    if h_q < _SUPPORTED_HQ_ALIGN or (h_q % _SUPPORTED_HQ_ALIGN) != 0:
        return False
    if not _supports_mthreads_common(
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


@triton.jit
def _fixed_meta_kernel(
    meta_ptr,
    n_items,
    per,
    num_ctas,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    idx = (pid * BLOCK + tl.arange(0, BLOCK)).to(tl.int32)
    mask = idx < num_ctas
    beg = idx * per
    end = tl.minimum(beg + (per - 1), n_items - 1)
    zero = tl.zeros([BLOCK], dtype=tl.int32)
    base = idx * 8
    tl.store(meta_ptr + base + 0, beg, mask=mask)
    tl.store(meta_ptr + base + 1, zero, mask=mask)
    tl.store(meta_ptr + base + 2, end, mask=mask)
    tl.store(meta_ptr + base + 3, zero, mask=mask)
    tl.store(meta_ptr + base + 4, zero, mask=mask)
    tl.store(meta_ptr + base + 5, zero, mask=mask)
    tl.store(meta_ptr + base + 6, zero, mask=mask)
    tl.store(meta_ptr + base + 7, zero, mask=mask)


def _fixed_meta(n_items: int, num_ctas: int, device: torch.device) -> torch.Tensor:
    per = (n_items + num_ctas - 1) // num_ctas
    meta = torch.empty((num_ctas, 8), dtype=torch.int32, device=device)
    block = 128
    _fixed_meta_kernel[(triton.cdiv(num_ctas, block),)](
        meta,
        n_items,
        per,
        num_ctas,
        BLOCK=block,
    )
    return meta.view(-1)


def _build_descriptors(q: torch.Tensor, blocked_k: torch.Tensor, d: int):
    kv2d = blocked_k.reshape(-1, d)
    q2d = q.reshape(-1, d)
    kd = TensorDescriptor(
        kv2d, shape=[kv2d.shape[0], d], strides=[d, 1], block_shape=[_BLOCK_N, 64]
    )
    n_pages = kv2d.shape[0] // _SUPPORTED_BLOCK_SIZE
    vp = kv2d.view(n_pages, 8, 8, d).transpose(1, 2)
    vd = TensorDescriptor(
        vp,
        shape=[n_pages, 8, 8, d],
        strides=[
            kv2d.stride(0) * _SUPPORTED_BLOCK_SIZE,
            kv2d.stride(0),
            kv2d.stride(0) * 8,
            kv2d.stride(1),
        ],
        block_shape=[1, 8, 8, 64],
    )
    qd = TensorDescriptor(
        q2d,
        shape=[q2d.shape[0], d],
        strides=[d, 1],
        block_shape=[_BLOCK_H // _SQUADS, 64],
    )
    return kd, vd, qd


def _ensure_tier1_probed(
    q_in: torch.Tensor,
    bk_in: torch.Tensor,
    bt_in: torch.Tensor,
    cs_in: torch.Tensor,
    h_q: int,
    dv: int,
    d: int,
) -> bool:
    dev_idx = _device_index(q_in.device)
    cached = _TIER1_PROBE_CACHE.get(dev_idx)
    if cached is not None:
        return cached
    if _is_stream_capturing(q_in.device):
        return False
    with _INIT_LOCK:
        cached = _TIER1_PROBE_CACHE.get(dev_idx)
        if cached is not None:
            return cached
        if _is_stream_capturing(q_in.device):
            return False
        try:
            with torch_device_fn.device(q_in.device):
                kd, vd, qd = _build_descriptors(q_in, bk_in, d)
                o_p = torch.empty((1, h_q, dv), dtype=q_in.dtype, device=q_in.device)
                lse_p = torch.empty((1, h_q), dtype=torch.float32, device=q_in.device)
                meta_p = torch.empty((8,), dtype=torch.int32, device=q_in.device)
                qrow_stride = q_in.stride(0) // q_in.stride(-2)
                _flash_mla_640_kernel.warmup(
                    kd,
                    vd,
                    qd,
                    bt_in,
                    cs_in,
                    meta_p,
                    o_p,
                    lse_p,
                    o_p,
                    lse_p,
                    float(1.0 / math.sqrt(d)),
                    bt_in.stride(0),
                    qrow_stride,
                    o_p.stride(0),
                    o_p.stride(1),
                    lse_p.stride(0),
                    o_p.stride(0),
                    o_p.stride(1),
                    lse_p.stride(0),
                    SPLITS=1,
                    TILE_SCHED=1,
                    **_COMMON_640_KWARGS,
                    grid=(1, 1, 1),
                )
            _TIER1_PROBE_CACHE[dev_idx] = True
            return True
        except Exception as exc:
            if not _is_backend_unavailable_error(exc):
                raise
            logger.warning(
                "flash_mla: Tier 1 compile probe failed (%s); falling back to Tier 1b",
                exc,
            )
            _TIER1_PROBE_CACHE[dev_idx] = False
            return False


def _ensure_tier1b_probed(
    tle_dense,
    q_in: torch.Tensor,
    bk_in: torch.Tensor,
    bt_in: torch.Tensor,
    cs_in: torch.Tensor,
    d: int,
    dv: int,
) -> bool:
    dev_idx = _device_index(q_in.device)
    cached = _TIER1B_PROBE_CACHE.get(dev_idx)
    if cached is not None:
        return cached
    if _is_stream_capturing(q_in.device):
        return False
    with _INIT_LOCK:
        cached = _TIER1B_PROBE_CACHE.get(dev_idx)
        if cached is not None:
            return cached
        if _is_stream_capturing(q_in.device):
            return False
        try:
            with torch_device_fn.device(q_in.device):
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
                    float((1.0 / math.sqrt(d)) * 1.4426950408889634),
                    bt_in.stride(0),
                    kv_u8.stride(0),
                    kv_u8.shape[0],
                    HEAD_GROUPS=1,
                    PARTS=1,
                    extern_libs=tle_dense._extern_libs(),
                    **tle_dense._DENSE_TLE_OPTS,
                    grid=(1, 1, 1),
                )
            _TIER1B_PROBE_CACHE[dev_idx] = True
            return True
        except Exception as exc:
            if not _is_backend_unavailable_error(exc):
                raise
            logger.warning(
                "flash_mla: Tier 1b compile probe failed (%s); "
                "falling back to generic kernel",
                exc,
            )
            _TIER1B_PROBE_CACHE[dev_idx] = False
            return False


def _run_640_impl(
    q: torch.Tensor,
    blocked_k: torch.Tensor,
    block_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    sm_scale: float,
    b: int,
    h_q: int,
    dv: int,
    d: int,
) -> torch.Tensor:
    kd, vd, qd = _build_descriptors(q, blocked_k, d)
    o = torch.empty((b, h_q, dv), dtype=q.dtype, device=q.device)
    lse = torch.empty((b, h_q), dtype=torch.float32, device=q.device)

    head_blocks = h_q // _BLOCK_H
    num_sms = _sm_count(q.device)
    s_kv_pad = int(block_table.shape[1]) * _SUPPORTED_BLOCK_SIZE

    if s_kv_pad <= 512:
        splits = 1
        use_tile_sched = False
    elif b <= 1:
        splits = min(_B1_SPLITS, max(1, int(block_table.shape[1])))
        use_tile_sched = False
    elif b <= 16 and s_kv_pad <= 4352:
        splits = 1
        use_tile_sched = False
    else:
        splits = 1
        use_tile_sched = True

    qrow_stride = q.stride(0) // q.stride(-2)
    if use_tile_sched:
        num_ctas = num_sms
        max_slots = b + num_ctas
        slot_base = torch.empty(b, dtype=torch.int32, device=q.device)
        split_cnt = torch.empty(b, dtype=torch.int32, device=q.device)
        meta = torch.empty(num_ctas * 8, dtype=torch.int32, device=q.device)
        o_acc = torch.empty((max_slots, h_q, dv), dtype=torch.bfloat16, device=q.device)
        lse_acc = torch.empty((max_slots, h_q), dtype=torch.float32, device=q.device)

        if b <= 256:
            block_b = max(16, triton.next_power_of_2(b))
            _sched_prep_vec_kernel[(num_ctas,)](
                cache_seqlens,
                slot_base,
                split_cnt,
                meta,
                b,
                PARTS=num_ctas,
                MIN_TILES_PER_SPLIT=_MIN_TILES_PER_SPLIT,
                BLOCK_N=_BLOCK_N,
                BLOCK_B=block_b,
                num_warps=2,
            )
        else:
            cum = torch.empty(b + 1, dtype=torch.int32, device=q.device)
            _sched_prep_kernel[(1,)](
                cache_seqlens,
                cum,
                slot_base,
                split_cnt,
                meta,
                b,
                PARTS=num_ctas,
                MIN_TILES_PER_SPLIT=_MIN_TILES_PER_SPLIT,
                BLOCK_N=_BLOCK_N,
                num_warps=1,
            )

        _flash_mla_640_kernel[(head_blocks, 1, num_ctas)](
            kd,
            vd,
            qd,
            block_table,
            cache_seqlens,
            meta,
            o,
            lse,
            o_acc,
            lse_acc,
            float(sm_scale),
            block_table.stride(0),
            qrow_stride,
            o.stride(0),
            o.stride(o.dim() - 2),
            lse.stride(0),
            o_acc.stride(0),
            o_acc.stride(1),
            lse_acc.stride(0),
            SPLITS=1,
            TILE_SCHED=1,
            **_COMMON_640_KWARGS,
        )
        bh, bc = 16, 256
        _combine_dyn_kernel[(h_q // bh, b, dv // bc)](
            o_acc,
            lse_acc,
            slot_base,
            split_cnt,
            o,
            lse,
            o_acc.stride(0),
            o_acc.stride(1),
            lse_acc.stride(0),
            o.stride(0),
            o.stride(1),
            lse.stride(0),
            BLOCK_H=bh,
            BLOCK_C=bc,
            NEG_INF=float("-inf"),
            num_warps=_COMBINE_WARPS_DYN,
        )
        return o

    n_items = b * splits
    num_ctas = min(n_items, num_sms)
    meta = _fixed_meta(n_items, num_ctas, q.device)
    if splits > 1:
        o_acc = torch.empty((b, splits, h_q, dv), dtype=torch.float32, device=q.device)
        lse_acc = torch.empty((b, splits, h_q), dtype=torch.float32, device=q.device)
        o_out, lse_out = o_acc, lse_acc
    else:
        o_acc = torch.empty((1, h_q, dv), dtype=torch.float32, device=q.device)
        lse_acc = torch.empty((1, h_q), dtype=torch.float32, device=q.device)
        o_out, lse_out = o, lse

    _flash_mla_640_kernel[(head_blocks, 1, num_ctas)](
        kd,
        vd,
        qd,
        block_table,
        cache_seqlens,
        meta,
        o_out,
        lse_out,
        o_acc,
        lse_acc,
        float(sm_scale),
        block_table.stride(0),
        qrow_stride,
        o_out.stride(0),
        o_out.stride(o_out.dim() - 2),
        lse_out.stride(0),
        o_acc.stride(0),
        o_acc.stride(o_acc.dim() - 2),
        lse_acc.stride(0),
        SPLITS=splits,
        TILE_SCHED=0,
        **_COMMON_640_KWARGS,
    )
    if splits > 1:
        _combine_kernel[(h_q // _COMBINE_BH_FIXED, b, dv // 64)](
            o_acc,
            lse_acc,
            o,
            lse,
            splits,
            o_acc.stride(1),
            o_acc.stride(0),
            o_acc.stride(2),
            lse_acc.stride(1),
            lse_acc.stride(0),
            o.stride(0),
            o.stride(1),
            lse.stride(0),
            BLOCK_H=_COMBINE_BH_FIXED,
            NEG_INF=float("-inf"),
            SPLITS=o_acc.shape[1],
            num_warps=_COMBINE_WARPS_FIXED,
        )
    return o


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
    if not _force_triton_flash_mla():
        effective_pad = (
            int(max_seqlen_pad)
            if max_seqlen_pad and max_seqlen_pad > 0
            else (
                int(block_table.shape[1]) * int(block_size)
                if block_table.dim() == 2
                else 0
            )
        )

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

        # Tier 1: 640-thread warp-specialized kernel (h_q == 128, pad > 1280).
        if (
            effective_pad > _TIER1_MIN_PAD_EXCLUSIVE
            and has_mthreads_mla_tle()
            and _supports_mthreads_640(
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
            )
        ):
            _ensure_contig()
            if _ensure_tier1_probed(q_in, bk_in, bt_in, cs_in, h_q, dv, d):
                try:
                    sm_scale = 1.0 / math.sqrt(d)
                    with torch_device_fn.device(q_in.device):
                        out = _run_640_impl(
                            q_in, bk_in, bt_in, cs_in, sm_scale, b, h_q, dv, d
                        )
                    return out.view(b, s_q, h_q, dv)
                except Exception as exc:
                    if not _is_backend_unavailable_error(exc):
                        raise
                    logger.warning(
                        "flash_mla: Tier 1 unavailable (%s); falling back to Tier 1b",
                        exc,
                    )

        # Tier 1b: _flash_mla_dense_tle (pad <= 1280, h_q % 64 == 0, or Tier 1 fallback).
        if _supports_mthreads_tle_dense(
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
            tle_dense = _get_tle_dense_module()
            if tle_dense is not None:
                _ensure_contig()
                if _ensure_tier1b_probed(tle_dense, q_in, bk_in, bt_in, cs_in, d, dv):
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
    # batches write O/LSE directly and are skipped by _combine_dyn_kernel.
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


@triton.jit
def _combine_kernel(
    o_acc,
    lse_acc,
    O,
    LSE,
    nsplit,
    stride_o_s,
    stride_o_b,
    stride_o_h,
    stride_lse_s,
    stride_lse_b,
    stride_o_b_out,
    stride_o_h_out,
    stride_lse_b_out,
    BLOCK_H: tl.constexpr,
    NEG_INF: tl.constexpr,
    SPLITS: tl.constexpr,
):
    """Combine fixed-split partial outputs using LSE weighting."""
    pid_h = tl.program_id(0)
    bs = tl.program_id(1)
    cc = tl.program_id(2)

    head = (pid_h * BLOCK_H + tl.arange(0, BLOCK_H))[:, None]
    cols = tl.arange(0, 64)[None, :]

    lse_base = lse_acc + bs * stride_lse_b + head
    o_base = o_acc + bs * stride_o_b + head * stride_o_h + cc * 64

    m = tl.full([BLOCK_H, 1], NEG_INF, dtype=tl.float32)
    for s in tl.static_range(0, SPLITS):
        if s < nsplit:
            m = tl.maximum(m, tl.load(lse_base + s * stride_lse_s))

    acc = tl.zeros([BLOCK_H, 64], dtype=tl.float32)
    den = tl.zeros([BLOCK_H, 1], dtype=tl.float32)
    dead = m == NEG_INF
    m_safe = tl.where(dead, 0.0, m)
    for s in tl.static_range(0, SPLITS):
        if s < nsplit:
            lse_s = tl.load(lse_base + s * stride_lse_s)
            w = tl.where(dead, 0.0, tl.exp(lse_s - m_safe))
            acc += w * tl.load(o_base + s * stride_o_s + cols)
            den += w

    inv = tl.where(den == 0.0, 0.0, 1.0 / den)
    out = tl.where(dead, 0.0, acc * inv)
    ob = O + bs * stride_o_b_out + head * stride_o_h_out + cc * 64
    tl.store(ob + cols, out.to(O.dtype.element_ty))
    if cc == 0:
        tl.store(
            LSE + bs * stride_lse_b_out + head,
            tl.where(dead, NEG_INF, m + tl.log(den)),
        )


@triton.jit
def _combine_dyn_kernel(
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
    NEG_INF: tl.constexpr,
):
    """Combine only split batches (split_cnt >= 2) under dynamic cross-tile scheduling."""
    pid_h = tl.program_id(0)
    bs = tl.program_id(1)
    cc = tl.program_id(2)

    cnt = tl.load(split_cnt + bs)
    if cnt < 1:
        return
    sb = tl.load(slot_base + bs)

    head = (pid_h * BLOCK_H + tl.arange(0, BLOCK_H))[:, None]
    cols = tl.arange(0, BLOCK_C)[None, :]

    lse_base = lse_acc + sb * stride_lse_s + head
    o_base = o_acc + sb * stride_o_s + head * stride_o_h + cc * BLOCK_C

    m = tl.full([BLOCK_H, 1], NEG_INF, dtype=tl.float32)
    for s in range(0, cnt):
        m = tl.maximum(m, tl.load(lse_base + s * stride_lse_s))

    acc = tl.zeros([BLOCK_H, BLOCK_C], dtype=tl.float32)
    den = tl.zeros([BLOCK_H, 1], dtype=tl.float32)
    dead = m == NEG_INF
    m_safe = tl.where(dead, 0.0, m)
    for s in range(0, cnt):
        lse_s = tl.load(lse_base + s * stride_lse_s)
        w = tl.where(dead, 0.0, tl.exp(lse_s - m_safe))
        acc += w * tl.load(o_base + s * stride_o_s + cols)
        den += w

    inv = tl.where(den == 0.0, 0.0, 1.0 / den)
    out = tl.where(dead, 0.0, acc * inv)
    ob = O + bs * stride_o_b_out + head * stride_o_h_out + cc * BLOCK_C
    tl.store(ob + cols, out.to(O.dtype.element_ty))
    if cc == 0:
        tl.store(
            LSE + bs * stride_lse_b_out + head,
            tl.where(dead, NEG_INF, m + tl.log(den)),
        )


@triton.jit
def _flash_mla_640_producer(
    kw,
    vw,
    rw,
    qd,
    qc,
    kd,
    vd,
    req,
    seq_len_ptr,
    w_begin,
    w_end,
    beg_tile,
    end_tile,
    qrow_stride,
    qrow_base,
    stride_bt,
    BLOCK_N: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    SQUADS: tl.constexpr,
    BH_S: tl.constexpr,
    SPLITS: tl.constexpr,
    TILE_SCHED: tl.constexpr,
):
    """Single-warp TMA producer feeding Q, packed K/V, and K_rope rings."""
    # Only warp 0 drives TMA so other warps stay idle without extra barriers.
    if tlg.warp_id() == 0:
        g = 0
        for _it in range(w_begin, w_end + 1):
            if TILE_SCHED != 0:
                w = _it
                _sp = 0
            else:
                w = _it // SPLITS
                _sp = _it % SPLITS
            qrow0 = w * qrow_stride + qrow_base
            _seq_len = tl.load(seq_len_ptr + w)
            _n_tiles = tl.maximum(1, (_seq_len + BLOCK_N - 1) // BLOCK_N)
            if TILE_SCHED != 0:
                _tb = beg_tile if _it == w_begin else 0
                _te = end_tile if _it == w_end else _n_tiles
            else:
                _chunk = tl.maximum(1, (_n_tiles + SPLITS - 1) // SPLITS)
                _tb = _sp * _chunk
                _te = tl.minimum(_tb + _chunk, _n_tiles)

            if _tb < _te:
                _page0 = tl.load(req + w * stride_bt + _tb)
                _row0 = _page0 * PAGE_SIZE
                _nt0 = tl.maximum(_tb, tl.minimum(_tb + 1, _n_tiles - 1))
                _npage0 = tl.load(req + w * stride_bt + _nt0)
                _nrow0 = _npage0 * PAGE_SIZE

                # Q rides the peeled first tile's K/rope transactions (no separate Q barrier).
                for c in tl.static_range(0, 8):
                    if c % 2 == 0:
                        _idx = g * 4 + (c // 2)
                        _ks = kw.acquire(_idx)
                    for sq in tl.static_range(0, SQUADS):
                        tlg.copy(
                            qd,
                            qc.slot(sq * 9 + c),
                            (BH_S, 64),
                            (qrow0 + sq * BH_S, c * 64),
                        )
                    tlg.copy(
                        kd,
                        (_ks.k if c % 2 == 0 else _ks.v),
                        (BLOCK_N, 64),
                        (_row0, c * 64),
                    )
                    if c % 2 == 1:
                        kw.commit(_idx)

                rs0 = rw.acquire(g)
                tlg.copy(kd, rs0.rope, (BLOCK_N, 64), (_row0, 512))
                for sq in tl.static_range(0, SQUADS):
                    tlg.copy(
                        qd,
                        qc.slot(sq * 9 + 8),
                        (BH_S, 64),
                        (qrow0 + sq * BH_S, 512),
                    )
                tlg.prefetch(kd, (_nrow0, 512), (BLOCK_N, 64))
                rw.commit(g)

                for c in tl.static_range(0, 8):
                    if c % 2 == 0:
                        _vidx = g * 4 + (c // 2)
                        vslot0 = vw.acquire(_vidx)
                    tlg.copy(
                        vd,
                        vslot0.k if c % 2 == 0 else vslot0.v,
                        (1, 8, 8, 64),
                        (_row0 // BLOCK_N, 0, 0, c * 64),
                    )
                    tlg.prefetch(kd, (_nrow0, c * 64), (BLOCK_N, 64))
                    if c % 2 == 1:
                        vw.commit(_vidx)
                g += 1

                cur_row0 = _nrow0
                _n2 = tl.maximum(_tb, tl.minimum(_tb + 2, _n_tiles - 1))
                _p2 = tl.load(req + w * stride_bt + _n2)
                next_row0 = _p2 * PAGE_SIZE

                for i in range(_tb + 1, _te):
                    row0 = cur_row0
                    for c in tl.static_range(0, 8):
                        if c % 2 == 0:
                            _idx = g * 4 + (c // 2)
                            _ks = kw.acquire(_idx)
                        tlg.copy(
                            kd,
                            (_ks.k if c % 2 == 0 else _ks.v),
                            (BLOCK_N, 64),
                            (row0, c * 64),
                        )
                        if c % 2 == 1:
                            kw.commit(_idx)

                    rs = rw.acquire(g)
                    tlg.copy(kd, rs.rope, (BLOCK_N, 64), (row0, 512))
                    tlg.prefetch(kd, (next_row0, 512), (BLOCK_N, 64))
                    rw.commit(g)

                    for c in tl.static_range(0, 8):
                        if c % 2 == 0:
                            _vidx = g * 4 + (c // 2)
                            vslot = vw.acquire(_vidx)
                        tlg.copy(
                            vd,
                            vslot.k if c % 2 == 0 else vslot.v,
                            (1, 8, 8, 64),
                            (row0 // BLOCK_N, 0, 0, c * 64),
                        )
                        tlg.prefetch(kd, (next_row0, c * 64), (BLOCK_N, 64))
                        if c % 2 == 1:
                            vw.commit(_vidx)

                    cur_row0 = next_row0
                    _nn = tl.maximum(0, tl.minimum(i + 2, _n_tiles - 1))
                    _pn = tl.load(req + w * stride_bt + _nn)
                    next_row0 = _pn * PAGE_SIZE
                    g += 1


@triton.jit
def _flash_mla_640_consumer(
    kr,
    vr,
    sw0,
    sw1,
    sw2,
    rr,
    seq_len_ptr,
    O,
    LSE,
    O_acc,
    LSE_acc,
    sm_scale,
    qc,
    ps,
    stride_o_b,
    stride_o_h,
    stride_lse_b,
    stride_oacc_s,
    stride_oacc_h,
    stride_lseacc_s,
    w_begin,
    w_end,
    beg_tile,
    end_tile,
    meta_slot0,
    meta_slot1,
    hb,
    BLOCK_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SQUADS: tl.constexpr,
    SPLITS: tl.constexpr,
    TILE_SCHED: tl.constexpr,
):
    """4-warp consumer squad (one of four covering 128 Q heads)."""
    sid = hb % SQUADS
    sm_scale_log2 = sm_scale * 1.4426950408889634
    head = (hb * BLOCK_H + tl.arange(0, BLOCK_H))[:, None]
    cols = tl.arange(0, 64)[None, :]
    zero = tl.zeros([BLOCK_H, 64], dtype=tl.float32)

    g = 0
    for _it in range(w_begin, w_end + 1):
        if TILE_SCHED != 0:
            w = _it
            _sp = 0
        else:
            w = _it // SPLITS
            _sp = _it % SPLITS
        seq_len = tl.load(seq_len_ptr + w)
        _n_tiles = tl.maximum(1, (seq_len + BLOCK_N - 1) // BLOCK_N)
        if TILE_SCHED != 0:
            _tb = beg_tile if _it == w_begin else 0
            _te = end_tile if _it == w_end else _n_tiles
        else:
            _chunk = tl.maximum(1, (_n_tiles + SPLITS - 1) // SPLITS)
            _tb = _sp * _chunk
            _te = tl.minimum(_tb + _chunk, _n_tiles)

        acc0 = tl.zeros([BLOCK_H, 64], dtype=tl.float32)
        acc1 = tl.zeros([BLOCK_H, 64], dtype=tl.float32)
        acc2 = tl.zeros([BLOCK_H, 64], dtype=tl.float32)
        acc3 = tl.zeros([BLOCK_H, 64], dtype=tl.float32)
        acc4 = tl.zeros([BLOCK_H, 64], dtype=tl.float32)
        acc5 = tl.zeros([BLOCK_H, 64], dtype=tl.float32)
        acc6 = tl.zeros([BLOCK_H, 64], dtype=tl.float32)
        acc7 = tl.zeros([BLOCK_H, 64], dtype=tl.float32)
        e_sum = tl.zeros([BLOCK_H], dtype=tl.float32)
        row_max = tl.zeros([BLOCK_H], dtype=tl.float32)
        unmasked = _n_tiles - 1

        # Unmasked full tiles (_is_masked=0) followed by masked tail tile (_is_masked=1).
        for _is_masked in tl.static_range(0, 2):
            _loop_beg = _tb if _is_masked == 0 else tl.maximum(unmasked, _tb)
            _loop_end = tl.minimum(unmasked, _te) if _is_masked == 0 else _te
            for i in range(_loop_beg, _loop_end):
                qk0 = zero
                for c in tl.static_range(0, 8):
                    if c % 2 == 0:
                        _idx = g * 4 + (c // 2)
                        w_ = kr.wait(_idx)
                    qk0 = tlg.wgmma(
                        qc.slot(sid * 9 + c),
                        w_.slot.k if c % 2 == 0 else w_.slot.v,
                        acc=qk0,
                        out_dtype=tl.float32,
                        trans_b=True,
                    )
                    qk0 = tlg.wgmma_wait(0, qk0)
                    if c % 2 == 1:
                        kr.release(_idx)
                    if c == 3:
                        tlg.barrier_arrive(sw0, 1, g & 1)
                        tlg.barrier_wait(sw0, g & 1)

                rslot = rr.wait(g)
                qk0 = tlg.wgmma(
                    qc.slot(sid * 9 + 8),
                    rslot.slot.rope,
                    acc=qk0,
                    out_dtype=tl.float32,
                    trans_b=True,
                )
                qk0 = tlg.wgmma_wait(0, qk0)
                # Keep CTA-wide sw1 barrier: dropping it causes a rare inter-squad
                # race on union{P, K_rope} before r2s_copy overwrites ps.
                tlg.barrier_arrive(sw1, 1, g & 1)

                if _is_masked == 0:
                    tile_max = tl.max(qk0, 1, keep_dims=False)
                else:
                    offs_n = (i * BLOCK_N + tl.arange(0, BLOCK_N))[None, :]
                    tile_max = tl.max(
                        tl.where(offs_n < seq_len, qk0, float("-inf")),
                        1,
                        keep_dims=False,
                    )
                row_max_prev = row_max
                row_max = tl.maximum(row_max_prev, tile_max)
                scale_max = sm_scale_log2 * row_max
                if _is_masked == 0:
                    p = tl.exp2(qk0 * sm_scale_log2 - scale_max[:, None])
                else:
                    p = tl.where(
                        offs_n < seq_len,
                        tl.exp2(qk0 * sm_scale_log2 - scale_max[:, None]),
                        0.0,
                    )

                tlg.barrier_wait(sw1, g & 1)
                ps.slot(sid).store(p.to(tl.bfloat16))

                correction = tl.exp2((row_max_prev - row_max) * sm_scale_log2)
                corr_2d = correction[:, None]
                acc0 = acc0 * corr_2d
                e_sum = e_sum * correction
                if _is_masked != 0:
                    e_sum += tl.sum(p, 1, keep_dims=False)

                for c in tl.static_range(0, 8):
                    if c % 2 == 0:
                        _vidx = g * 4 + (c // 2)
                        w_ = vr.wait(_vidx)
                    vsrc = w_.slot.k if c % 2 == 0 else w_.slot.v
                    if c == 0:
                        acc0 = tlg.wgmma(
                            ps.slot(sid),
                            vsrc,
                            acc=acc0,
                            out_dtype=tl.float32,
                        )
                        if _is_masked == 0:
                            e_sum += tl.sum(p, 1, keep_dims=False)
                        acc1 = acc1 * corr_2d
                        acc0 = tlg.wgmma_wait(0, acc0)
                    elif c == 1:
                        acc1 = tlg.wgmma(
                            ps.slot(sid),
                            vsrc,
                            acc=acc1,
                            out_dtype=tl.float32,
                        )
                        acc2 = acc2 * corr_2d
                        acc1 = tlg.wgmma_wait(0, acc1)
                    elif c == 2:
                        acc2 = tlg.wgmma(
                            ps.slot(sid),
                            vsrc,
                            acc=acc2,
                            out_dtype=tl.float32,
                        )
                        acc3 = acc3 * corr_2d
                        acc2 = tlg.wgmma_wait(0, acc2)
                    elif c == 3:
                        acc3 = tlg.wgmma(
                            ps.slot(sid),
                            vsrc,
                            acc=acc3,
                            out_dtype=tl.float32,
                        )
                        acc4 = acc4 * corr_2d
                        acc3 = tlg.wgmma_wait(0, acc3)
                    elif c == 4:
                        acc4 = tlg.wgmma(
                            ps.slot(sid),
                            vsrc,
                            acc=acc4,
                            out_dtype=tl.float32,
                        )
                        acc5 = acc5 * corr_2d
                        acc4 = tlg.wgmma_wait(0, acc4)
                    elif c == 5:
                        acc5 = tlg.wgmma(
                            ps.slot(sid),
                            vsrc,
                            acc=acc5,
                            out_dtype=tl.float32,
                        )
                        acc6 = acc6 * corr_2d
                        acc5 = tlg.wgmma_wait(0, acc5)
                    elif c == 6:
                        acc6 = tlg.wgmma(
                            ps.slot(sid),
                            vsrc,
                            acc=acc6,
                            out_dtype=tl.float32,
                        )
                        acc7 = acc7 * corr_2d
                        acc6 = tlg.wgmma_wait(0, acc6)
                    else:
                        acc7 = tlg.wgmma(
                            ps.slot(sid),
                            vsrc,
                            acc=acc7,
                            out_dtype=tl.float32,
                        )
                        acc7 = tlg.wgmma_wait(0, acc7)

                    if c % 2 == 1:
                        vr.release(_vidx)
                    if c == 3:
                        tlg.barrier_arrive(sw2, 1, g & 1)
                        tlg.barrier_wait(sw2, g & 1)

                # Release rope only after PV finishes reading ps (union{P, K_rope}).
                rr.release(g)
                g += 1

        bad = (e_sum == 0.0) | (e_sum != e_sum)
        inv_sum = tl.where(bad, 0.0, 1.0 / e_sum)
        lse = tl.where(bad, float("-inf"), row_max * sm_scale + tl.log(e_sum))
        # Expand 1-D stats to 2-D right before stores to avoid layout-conversion SMEM spill.
        lse_2d = lse[:, None]
        inv_sum_2d = inv_sum[:, None]
        acc0 = acc0 * inv_sum_2d
        acc1 = acc1 * inv_sum_2d
        acc2 = acc2 * inv_sum_2d
        acc3 = acc3 * inv_sum_2d
        acc4 = acc4 * inv_sum_2d
        acc5 = acc5 * inv_sum_2d
        acc6 = acc6 * inv_sum_2d
        acc7 = acc7 * inv_sum_2d

        if TILE_SCHED != 0:
            split_slot = (
                meta_slot0 if _it == w_begin else (meta_slot1 if _it == w_end else -1)
            )
            lse_off = w * stride_lse_b + head
            o_off = w * stride_o_b + head * stride_o_h
        else:
            split_slot = -1
            lse_off = w * stride_lse_b + _sp * (stride_lse_b // SPLITS) + head
            o_off = w * stride_o_b + _sp * (stride_o_b // SPLITS) + head * stride_o_h

        if TILE_SCHED != 0 and split_slot >= 0:
            tl.store(LSE_acc + split_slot * stride_lseacc_s + head, lse_2d)
            ob_acc = O_acc + split_slot * stride_oacc_s + head * stride_oacc_h
            tl.store(ob_acc + cols, acc0.to(tl.bfloat16))
            tl.store(ob_acc + (64 + cols), acc1.to(tl.bfloat16))
            tl.store(ob_acc + (128 + cols), acc2.to(tl.bfloat16))
            tl.store(ob_acc + (192 + cols), acc3.to(tl.bfloat16))
            tl.store(ob_acc + (256 + cols), acc4.to(tl.bfloat16))
            tl.store(ob_acc + (320 + cols), acc5.to(tl.bfloat16))
            tl.store(ob_acc + (384 + cols), acc6.to(tl.bfloat16))
            tl.store(ob_acc + (448 + cols), acc7.to(tl.bfloat16))
        else:
            tl.store(LSE + lse_off, lse_2d)
            ob = O + o_off
            tl.store(ob + cols, acc0.to(O.dtype.element_ty))
            tl.store(ob + (64 + cols), acc1.to(O.dtype.element_ty))
            tl.store(ob + (128 + cols), acc2.to(O.dtype.element_ty))
            tl.store(ob + (192 + cols), acc3.to(O.dtype.element_ty))
            tl.store(ob + (256 + cols), acc4.to(O.dtype.element_ty))
            tl.store(ob + (320 + cols), acc5.to(O.dtype.element_ty))
            tl.store(ob + (384 + cols), acc6.to(O.dtype.element_ty))
            tl.store(ob + (448 + cols), acc7.to(O.dtype.element_ty))


@triton.jit
def _flash_mla_640_kernel(
    kd,
    vd,
    qd,
    req,
    seq_len_ptr,
    meta,
    O,
    LSE,
    O_acc,
    LSE_acc,
    sm_scale,
    stride_bt,
    qrow_stride,
    stride_o_b,
    stride_o_h,
    stride_lse_b,
    stride_oacc_s,
    stride_oacc_h,
    stride_lseacc_s,
    BLOCK_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    WS_WARPS: tl.constexpr,
    SQUADS: tl.constexpr,
    SPLITS: tl.constexpr,
    TILE_SCHED: tl.constexpr,
):
    """640-thread (1 load + 4 MMA warp-squads) paged MLA decode kernel."""
    pid_h = tl.program_id(0)
    part = tl.program_id(2)
    BH_S: tl.constexpr = BLOCK_H // SQUADS
    w_begin = tl.load(meta + part * 8 + 0)
    beg_tile = tl.load(meta + part * 8 + 1)
    w_end = tl.load(meta + part * 8 + 2)
    end_tile = tl.load(meta + part * 8 + 3)
    meta_slot0 = tl.load(meta + part * 8 + 4)
    meta_slot1 = tl.load(meta + part * 8 + 5)
    qrow_base = pid_h * BLOCK_H

    qc = tlg.alloc((9 * SQUADS, BH_S, 64), tl.bfloat16)
    ps = tlg.alloc((SQUADS, BH_S, BLOCK_N), tl.bfloat16)

    # 2x2 packed ring (effective depth 4 = 2 stages x 2 chunks) keeps the full
    # SMEM footprint within 196,608 B while preventing multi-squad stage reuse races.
    k_buf0 = tlg.alloc((2, BLOCK_N, 64), tl.bfloat16)
    k_buf1 = tlg.alloc((2, BLOCK_N, 64), tl.bfloat16)

    # Alias V over K with the 32B PV swizzle while k_buf0/1 keep auto QK swizzle.
    v_buf0 = tlg.alloc(
        (2, BLOCK_N, 64),
        tl.bfloat16,
        layout=tl.constexpr(
            tlg.swizzled_shared_layout(
                vectorSize=16,
                perPhase=2,
                maxPhase=8,
                order=[2, 1, 0],
                numCTAs=[1, 1, 1],
                numCTAsPerCGA=[1, 1, 1],
                numCTASplit=[1, 1, 1],
                numCTAOrder=[2, 1, 0],
            )
        ),
        alias=k_buf0,
        alias_offset_bytes=0,
    )
    v_buf1 = tlg.alloc(
        (2, BLOCK_N, 64),
        tl.bfloat16,
        layout=tl.constexpr(
            tlg.swizzled_shared_layout(
                vectorSize=16,
                perPhase=2,
                maxPhase=8,
                order=[2, 1, 0],
                numCTAs=[1, 1, 1],
                numCTAsPerCGA=[1, 1, 1],
                numCTASplit=[1, 1, 1],
                numCTAOrder=[2, 1, 0],
            )
        ),
        alias=k_buf1,
        alias_offset_bytes=0,
    )
    # K_rope aliases ps[0:8KB] and must match ps's rank-3 swizzle.
    krope = tlg.alloc(
        (1, BLOCK_N, 64),
        tl.bfloat16,
        layout=tl.constexpr(
            tlg.swizzled_shared_layout(
                vectorSize=8,
                perPhase=2,
                maxPhase=16,
                order=[2, 1, 0],
                numCTAs=[1, 1, 1],
                numCTAsPerCGA=[1, 1, 1],
                numCTASplit=[1, 1, 1],
                numCTAOrder=[2, 1, 0],
            )
        ),
        alias=ps,
        alias_offset_bytes=0,
    )

    sw0 = tlg.alloc_barriers(1, WS_WARPS * SQUADS, tlg.PENDING)
    sw1 = tlg.alloc_barriers(1, WS_WARPS * SQUADS, tlg.PENDING)
    sw2 = tlg.alloc_barriers(1, WS_WARPS * SQUADS, tlg.PENDING)

    # Separate full rings over one shared READY empty ring (16 reader arrivals per stage).
    vring = tlg.alloc_barriers(2, 16, tlg.READY)
    kv = tle.pipe(
        capacity=2,
        name="kv",
        k=k_buf0,
        v=k_buf1,
        readers=["s0", "s1", "s2", "s3"],
        barriers=vring,
    )
    vp = tle.pipe(
        capacity=2,
        name="vp",
        k=v_buf0,
        v=v_buf1,
        readers=["s0", "s1", "s2", "s3"],
        barriers=vring,
    )
    ropep = tle.pipe(
        capacity=1, name="rope", rope=krope, readers=["q0", "q1", "q2", "q3"]
    )

    kw = kv.writer()
    vw = vp.writer()
    rw = ropep.writer()
    k0, k1, k2, k3 = kv.reader("s0"), kv.reader("s1"), kv.reader("s2"), kv.reader("s3")
    v0, v1, v2, v3 = vp.reader("s0"), vp.reader("s1"), vp.reader("s2"), vp.reader("s3")
    r0, r1, r2, r3 = (
        ropep.reader("q0"),
        ropep.reader("q1"),
        ropep.reader("q2"),
        ropep.reader("q3"),
    )

    tlg.warp_specialize(
        [
            (
                _flash_mla_640_producer,
                (
                    kw,
                    vw,
                    rw,
                    qd,
                    qc,
                    kd,
                    vd,
                    req,
                    seq_len_ptr,
                    w_begin,
                    w_end,
                    beg_tile,
                    end_tile,
                    qrow_stride,
                    qrow_base,
                    stride_bt,
                    BLOCK_N,
                    PAGE_SIZE,
                    SQUADS,
                    BH_S,
                    SPLITS,
                    TILE_SCHED,
                ),
            ),
            (
                _flash_mla_640_consumer,
                (
                    k0,
                    v0,
                    sw0,
                    sw1,
                    sw2,
                    r0,
                    seq_len_ptr,
                    O,
                    LSE,
                    O_acc,
                    LSE_acc,
                    sm_scale,
                    qc,
                    ps,
                    stride_o_b,
                    stride_o_h,
                    stride_lse_b,
                    stride_oacc_s,
                    stride_oacc_h,
                    stride_lseacc_s,
                    w_begin,
                    w_end,
                    beg_tile,
                    end_tile,
                    meta_slot0,
                    meta_slot1,
                    pid_h * 4 + 0,
                    BH_S,
                    BLOCK_N,
                    SQUADS,
                    SPLITS,
                    TILE_SCHED,
                ),
            ),
            (
                _flash_mla_640_consumer,
                (
                    k1,
                    v1,
                    sw0,
                    sw1,
                    sw2,
                    r1,
                    seq_len_ptr,
                    O,
                    LSE,
                    O_acc,
                    LSE_acc,
                    sm_scale,
                    qc,
                    ps,
                    stride_o_b,
                    stride_o_h,
                    stride_lse_b,
                    stride_oacc_s,
                    stride_oacc_h,
                    stride_lseacc_s,
                    w_begin,
                    w_end,
                    beg_tile,
                    end_tile,
                    meta_slot0,
                    meta_slot1,
                    pid_h * 4 + 1,
                    BH_S,
                    BLOCK_N,
                    SQUADS,
                    SPLITS,
                    TILE_SCHED,
                ),
            ),
            (
                _flash_mla_640_consumer,
                (
                    k2,
                    v2,
                    sw0,
                    sw1,
                    sw2,
                    r2,
                    seq_len_ptr,
                    O,
                    LSE,
                    O_acc,
                    LSE_acc,
                    sm_scale,
                    qc,
                    ps,
                    stride_o_b,
                    stride_o_h,
                    stride_lse_b,
                    stride_oacc_s,
                    stride_oacc_h,
                    stride_lseacc_s,
                    w_begin,
                    w_end,
                    beg_tile,
                    end_tile,
                    meta_slot0,
                    meta_slot1,
                    pid_h * 4 + 2,
                    BH_S,
                    BLOCK_N,
                    SQUADS,
                    SPLITS,
                    TILE_SCHED,
                ),
            ),
            (
                _flash_mla_640_consumer,
                (
                    k3,
                    v3,
                    sw0,
                    sw1,
                    sw2,
                    r3,
                    seq_len_ptr,
                    O,
                    LSE,
                    O_acc,
                    LSE_acc,
                    sm_scale,
                    qc,
                    ps,
                    stride_o_b,
                    stride_o_h,
                    stride_lse_b,
                    stride_oacc_s,
                    stride_oacc_h,
                    stride_lseacc_s,
                    w_begin,
                    w_end,
                    beg_tile,
                    end_tile,
                    meta_slot0,
                    meta_slot1,
                    pid_h * 4 + 3,
                    BH_S,
                    BLOCK_N,
                    SQUADS,
                    SPLITS,
                    TILE_SCHED,
                ),
            ),
        ],
        [WS_WARPS, WS_WARPS, WS_WARPS, WS_WARPS],
        [0, 0, 0, 0],
    )
