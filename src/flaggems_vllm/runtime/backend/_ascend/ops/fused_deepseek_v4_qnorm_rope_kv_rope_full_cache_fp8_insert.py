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

"""Ascend specialization for DeepSeek-V4 Q-norm/RoPE + KV-RoPE FP8 cache insert.

Aligned contiguous tensors use packed pairs (INT32 input, INT16 output) with
FlagTree TLE primitives (`tle.load`, `tle.dsa.pipeline`, CANN >= 9.1.0 gated
`tle.dsa.ascend.raw`, and `tle.dsa` UB buffer/slice ops on the unpacked path).
Up to 64 tokens, one kernel handles both Q and KV; larger inputs use separate
Q and KV kernels. Strided caches and unaligned views use byte stores (FP32 RNE).
"""

import functools
import os
import re
import sys
from contextlib import ExitStack, redirect_stderr, redirect_stdout
from pathlib import Path
from subprocess import CalledProcessError
from tempfile import TemporaryFile
from threading import Lock
from typing import NamedTuple

import torch
import triton
import triton.language as tl
from triton.compiler import errors as compiler_errors

try:
    import triton.experimental.tle.language as tle
except ImportError:
    try:
        import triton.experimental.tle as tle
    except ImportError:
        tle = None

try:
    from flaggems_vllm.utils.triton_version_utils import has_triton_tle_attrs
except ImportError:

    def has_triton_tle_attrs(
        attrs: tuple[str, ...],
        major: int = 0,
        minor: int = 0,
        patch: int = 0,
    ) -> bool:
        del major, minor, patch
        if tle is None:
            return False
        for attr in attrs:
            obj = tle
            for part in attr.split("."):
                if not hasattr(obj, part):
                    return False
                obj = getattr(obj, part)
        return True


_USE_TLE_LOAD = has_triton_tle_attrs(("load",))
_USE_TLE_PIPELINE = has_triton_tle_attrs(("dsa.pipeline",))
_USE_TLE_DSA = has_triton_tle_attrs(
    (
        "dsa.alloc",
        "dsa.copy",
        "dsa.to_tensor",
        "dsa.extract_slice",
        "dsa.insert_slice",
        "dsa.ascend.UB",
    )
)

_DEFAULT_VECTOR_CORES = 40
_UNIFIED_MAX_TOKENS = 64
_LARGE_Q_MAX_BR = 64
_UNIFIED_Q_MAX_BR = 32
_KV_MAX_BKV = 64
_MAX_PROGRAMS_PER_LAUNCH = 65535
_UNPACKED_Q_MAX_HEADS = 16
_UNPACKED_Q_PROGRAMS_PER_CORE = 8
_INT32_MAX = (1 << 31) - 1

_MIN_RAW_CANN_VERSION = (9, 1, 0)
_RAW_MODE_ENV = "FLAG_GEMS_ASCEND_DSV4_FP8_INSERT_RAW"
_RAW_LAUNCH = dict(num_warps=1, num_stages=1, multibuffer=False, use_bytecode=False)
_COMPILER_ERRORS = (
    compiler_errors.CompilationError,
    getattr(compiler_errors, "MLIRCompilationError", compiler_errors.CompilationError),
    CalledProcessError,
)
_RAW_PROBES = {}
_RAW_UNAVAILABLE = {}
_RAW_PROBE_LOCK = Lock()
_RAW_API_MISSING = "FlagTree does not expose tle.dsa.ascend.raw"
_RAW_CANN_TOO_OLD = (
    "tle.dsa.ascend.raw requires CANN >= 9.1.0 (CANN 9.0.0 is unsupported)"
)
_RAW_TEMPLATE_MISSING = (
    "Installed bishengir-compile lacks the __builtin_gather_load template "
    "(Missing implementation function name)"
)


# ---------------------------------------------------------------------------
# CANN >= 9.1.0 Gate & Quiet `tle.dsa.ascend.raw` Warmup Probe
# ---------------------------------------------------------------------------


def _version_number(value):
    match = re.search(r"(\d+)\.(\d+)\.(\d+)", str(value))
    return tuple(map(int, match.groups())) if match else None


@functools.lru_cache(maxsize=1)
def _detect_cann_version():
    """Return installed CANN (major, minor, patch) tuple, or None if unknown."""
    try:
        from torch_npu.utils import get_cann_version

        version = _version_number(get_cann_version(module="CANN"))
    except (ImportError, AttributeError, TypeError, RuntimeError, OSError, ValueError):
        version = None
    if version is not None:
        return version

    for key in ("ASCEND_CANN_PACKAGE_PATH", "ASCEND_HOME_PATH"):
        directory = os.getenv(key)
        if not directory:
            continue
        root = Path(directory)
        for info in (
            root / "ascend_toolkit_install.info",
            *sorted(root.glob("*/ascend_toolkit_install.info")),
        ):
            try:
                content = info.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            field = re.search(r"(?m)^version\s*=\s*(.*)$", content)
            version = _version_number(field[1]) if field else None
            if version is not None:
                return version
        version = _version_number(root.resolve().name)
        if version is not None:
            return version
    return None


def _supports_tle_raw_cann(version_override=None) -> bool:
    """Return True iff installed CANN is >= 9.1.0 (rejects 9.0.0 and older)."""
    if version_override is None:
        version = _detect_cann_version()
    elif isinstance(version_override, tuple):
        version = version_override
    else:
        version = _version_number(version_override)
    return version is not None and version >= _MIN_RAW_CANN_VERSION


def _raw_mode() -> str:
    mode = os.getenv(_RAW_MODE_ENV, "0")
    if mode not in ("auto", "0", "1"):
        raise ValueError(f"{_RAW_MODE_ENV} must be auto, 0 or 1")
    return mode


def _summarize_raw_failure(output: str, error) -> str:
    detail = str(error) if error else ""
    if "Missing implementation function name" in output or (
        "Missing implementation function name" in detail
    ):
        return _RAW_TEMPLATE_MISSING
    for line in (*output.splitlines(), *detail.splitlines()):
        if "error:" in line:
            return line.strip()
    return detail.strip().split("\n", 1)[0] or (
        type(error).__name__ if error else "Triton warmup returned no Raw kernel"
    )


def _probe_raw_kernel_quiet(kernel, grid, args, kwargs):
    """Run one quiet FD-1/FD-2 `.warmup()` probe for a tle.dsa.ascend.raw kernel."""
    ascend = getattr(getattr(tle, "dsa", None), "ascend", None)
    if not callable(getattr(ascend, "raw", None)):
        return _RAW_API_MISSING

    compiled, error = None, None
    with TemporaryFile(mode="w+b") as captured:
        sys.stdout.flush()
        sys.stderr.flush()
        with ExitStack() as restore:
            messages = restore.enter_context(
                os.fdopen(os.dup(captured.fileno()), "w", encoding="utf-8", buffering=1)
            )
            for fd in (1, 2):
                original = os.dup(fd)
                restore.callback(os.close, original)
                restore.callback(os.dup2, original, fd)
                os.dup2(captured.fileno(), fd)
            restore.enter_context(redirect_stdout(messages))
            restore.enter_context(redirect_stderr(messages))
            try:
                compiled = kernel.warmup(*args, grid=grid, **kwargs, **_RAW_LAUNCH)
                if hasattr(compiled, "result"):
                    compiled = compiled.result()
            except (*_COMPILER_ERRORS, RuntimeError, TypeError) as exc:
                error = exc
            finally:
                messages.flush()
        if error is None and compiled is not None:
            return None
        captured.seek(0)
        return _summarize_raw_failure(captured.read().decode(errors="replace"), error)


def _use_raw_kernel(device, probe_key, kernel, grid, args, kwargs) -> bool:
    """Gate tle.dsa.ascend.raw on CANN >= 9.1.0, raw_mode env, and quiet probe."""
    mode = _raw_mode()
    if mode == "0":
        return False
    if not _supports_tle_raw_cann():
        if mode == "1":
            raise RuntimeError(
                f"{_RAW_CANN_TOO_OLD} (detected: {_detect_cann_version()})"
            )
        return False

    with _RAW_PROBE_LOCK:
        error = _RAW_UNAVAILABLE.get(device)
        if error is None:
            if probe_key not in _RAW_PROBES:
                _RAW_PROBES[probe_key] = _probe_raw_kernel_quiet(
                    kernel, grid, args, kwargs
                )
            error = _RAW_PROBES[probe_key]
            if error in (_RAW_API_MISSING, _RAW_TEMPLATE_MISSING):
                _RAW_UNAVAILABLE[device] = error
    if error is None:
        return True
    if mode == "1":
        raise RuntimeError(
            f"fused_deepseek_v4_fp8_insert requires tle.dsa.ascend.raw: {error}"
        )
    return False


def _pipe_launch(stages: int, multibuffer: bool, allow_pipeline: bool = True) -> dict:
    if _USE_TLE_PIPELINE and allow_pipeline:
        return dict(PIPELINED=True, PIPE_STAGES=stages, num_warps=1)
    return dict(
        PIPELINED=False,
        PIPE_STAGES=1,
        num_warps=1,
        num_stages=2 if multibuffer else 1,
        multibuffer=multibuffer,
    )


@functools.lru_cache(maxsize=16)
def _vector_core_count(device_index: int) -> int:
    """Return available Ascend vector-core count for the given NPU index."""
    try:
        props = triton.runtime.driver.active.utils.get_device_properties(device_index)
        vc = props.get("num_vectorcore")
        if isinstance(vc, int) and vc > 0:
            return vc
    except Exception:
        pass
    try:
        import torch_npu  # noqa: F401

        with torch.npu.device(device_index):
            return int(torch.npu.get_device_limit(device_index)["vector_core_num"])
    except Exception:
        return _DEFAULT_VECTOR_CORES


def _choose_adaptive_br(n: int, h: int, num_cores: int, br_max: int) -> int:
    """Choose the largest power-of-2 row tile dividing H while saturating cores."""
    if h <= 0:
        return 1
    br = br_max
    while br > 1 and (h % br != 0 or (n * (h // br)) < num_cores):
        br //= 2
    return br


def _choose_kv_bkv(cache_block_size: int) -> int:
    """Select a KV tile of 16, 32 or 64 tokens. Partial tiles use scalar slots."""
    bkv = _KV_MAX_BKV
    while bkv > 16 and cache_block_size < bkv:
        bkv //= 2
    return bkv


# ---------------------------------------------------------------------------
# Shared Triton / FlagTree TLE Tile Primitives & OCP E4M3FN Software Encoders
# ---------------------------------------------------------------------------


@triton.jit
def _gm_load(ptr, USE_TLE_LOAD: tl.constexpr, IS_ASYNC: tl.constexpr = True):
    """Load an unmasked GM tile via FlagTree `tle.load` (or `tl.load` fallback)."""
    if USE_TLE_LOAD:
        return tle.load(ptr, is_async=IS_ASYNC)
    return tl.load(ptr)


@triton.jit
def _load_rope_cos_sin(
    CACHE,
    pos,
    half,
    ROPE_DIM: tl.constexpr,
    MAX_P: tl.constexpr,
    USE_RAW: tl.constexpr,
    USE_TLE_LOAD: tl.constexpr,
):
    """Load RoPE cos/sin halves via `tle.dsa.ascend.raw` or `tle.load`."""
    HALF_ROPE: tl.constexpr = ROPE_DIM // 2
    if USE_RAW:
        pos_i32 = pos.to(tl.int32)
        cos = tle.dsa.ascend.raw(
            "__builtin_gather_load",
            CACHE,
            pos_i32 * ROPE_DIM + half,
            bound=MAX_P * ROPE_DIM,
            dim=0,
            src_stride=(1,),
            index_shape=(HALF_ROPE,),
            offsets=(0,),
            out=tl.full((HALF_ROPE,), 0, CACHE.dtype.element_ty),
        ).to(tl.float32)
        sin = tle.dsa.ascend.raw(
            "__builtin_gather_load",
            CACHE,
            pos_i32 * ROPE_DIM + HALF_ROPE + half,
            bound=MAX_P * ROPE_DIM,
            dim=0,
            src_stride=(1,),
            index_shape=(HALF_ROPE,),
            offsets=(0,),
            out=tl.full((HALF_ROPE,), 0, CACHE.dtype.element_ty),
        ).to(tl.float32)
        return cos, sin
    cs_base = CACHE + pos * ROPE_DIM
    cos = _gm_load(cs_base + half, USE_TLE_LOAD).to(tl.float32)
    sin = _gm_load(cs_base + HALF_ROPE + half, USE_TLE_LOAD).to(tl.float32)
    return cos, sin


@triton.jit
def _unpack_pair_f32(packed, IS_BF16: tl.constexpr):
    """Unpack packed INT32 (even, odd) BF16/FP16 pairs into FP32."""
    shift16 = tl.full((), 16, tl.int32)
    if IS_BF16 == 1:
        hi_mask = tl.full((), -65536, tl.int32)
        x_e = (packed << shift16).to(tl.float32, bitcast=True)
        x_o = (packed & hi_mask).to(tl.float32, bitcast=True)
    else:
        x_e = packed.to(tl.int16).to(tl.float16, bitcast=True).to(tl.float32)
        x_o = (
            (packed >> shift16).to(tl.int16).to(tl.float16, bitcast=True).to(tl.float32)
        )
    return x_e, x_o


@triton.jit
def _unpack_pair_f16_raw(packed):
    """Unpack packed INT32 (even, odd) FP16 pairs directly into FP16."""
    shift16 = tl.full((), 16, tl.int32)
    x_e = packed.to(tl.int16).to(tl.float16, bitcast=True)
    x_o = (packed >> shift16).to(tl.int16).to(tl.float16, bitcast=True)
    return x_e, x_o


@triton.jit
def _encode_f16_pair_s256_tshf_i16(y_e, y_o):
    """Encode a 2^-8-scaled FP16 pair into packed INT16 E4M3FN (<= 1 ULP, 0 NaN).

    Because Ascend 910B supports IEEE-754 FP16 subnormals without FTZ, scaling
    values by 2^-8 aligns FP16's exponent bias (15) with OCP E4M3FN's bias (7)
    across both normal and subnormal ranges. Clamping magnitude in int16 with
    `0x3F00` (1.75 = 448 / 256) compiles to a single native vector vmin.
    """
    b_e = y_e.to(tl.int16, bitcast=True)
    a_e = tl.minimum(
        tl.abs(y_e).to(tl.int16, bitcast=True), tl.full((), 0x3F00, tl.int16)
    )
    qe = (a_e >> tl.full((), 7, tl.int16)) | (
        (b_e >> tl.full((), 8, tl.int16)) & tl.full((), 128, tl.int16)
    )
    b_o = y_o.to(tl.int16, bitcast=True)
    a_o = tl.minimum(
        tl.abs(y_o).to(tl.int16, bitcast=True), tl.full((), 0x3F00, tl.int16)
    )
    hi_o = (a_o >> tl.full((), 7, tl.int16)) << tl.full((), 8, tl.int16)
    sign_o = b_o & tl.full((), -32768, tl.int16)
    return qe | hi_o | sign_o


@triton.jit
def _encode_f32_pair_s256_tshf_i16(v_e, v_o):
    return _encode_f16_pair_s256_tshf_i16(v_e.to(tl.float16), v_o.to(tl.float16))


@triton.jit
def _enc_abs16_to_code_i16(abs16):
    sub_m = (abs16 + tl.full((), 0.015625, tl.float16)).to(
        tl.int16, bitcast=True
    ) - tl.full((), 0x0400, tl.int16)
    best_m = tl.maximum(abs16.to(tl.int16, bitcast=True), sub_m)
    clamped = tl.minimum(best_m, tl.full((), 0x5F00, tl.int16))
    return (clamped - tl.full((), 0x1FC1, tl.int16)) >> tl.full((), 7, tl.int16)


@triton.jit
def _enc_f16_fast_i16(v16):
    code = _enc_abs16_to_code_i16(tl.abs(v16))
    sign = (v16.to(tl.int16, bitcast=True) >> tl.full((), 8, tl.int16)) & tl.full(
        (), 128, tl.int16
    )
    return code | sign


@triton.jit
def _encode_f16_pair_addpack_i16(v16_e, v16_o):
    """Unscaled 128-lane FP16/INT16 E4M3FN pair encoder (used in KV RoPE / small-N)."""
    qe = _enc_f16_fast_i16(v16_e)
    abs_o = tl.abs(v16_o)
    sub_o = (abs_o + tl.full((), 0.015625, tl.float16)).to(
        tl.int16, bitcast=True
    ) - tl.full((), 0x0400, tl.int16)
    clamped_o = tl.minimum(
        tl.maximum(abs_o.to(tl.int16, bitcast=True), sub_o),
        tl.full((), 0x5F00, tl.int16),
    )
    hi_o = (clamped_o - tl.full((), 0x1FC1, tl.int16)) & tl.full((), -128, tl.int16)
    sign_o = v16_o.to(tl.int16, bitcast=True) & tl.full((), -32768, tl.int16)
    return qe | (hi_o + hi_o) | sign_o


@triton.jit
def _encode_f32_pair_addpack_i16(first, second):
    return _encode_f16_pair_addpack_i16(first.to(tl.float16), second.to(tl.float16))


@triton.jit
def _f32_to_e4m3_i16_exact(x):
    """Bit-exact (0 ULP) saturated OCP E4M3FN RNE encoder."""
    FP8_MAX_F32_BITS: tl.constexpr = 0x43E00000
    NORMAL_ROUNDING_BIAS: tl.constexpr = 0x0007FFFF - 0x3C000000

    b = x.to(tl.int32, bitcast=True)
    a = tl.minimum(b & 0x7FFFFFFF, FP8_MAX_F32_BITS)
    t = a + NORMAL_ROUNDING_BIAS
    t += (a >> 20) & 1
    r_norm = t >> 20
    r_sub = (a.to(tl.float32, bitcast=True) * 512.0 + 8388608.0).to(
        tl.int32, bitcast=True
    ) - 0x4B000000
    r = tl.maximum(r_norm, tl.minimum(r_sub, 8))
    return (r | ((b >> 24) & 0x80)).to(tl.int16)


@triton.jit
def _encode_pair_i16_exact(first, second):
    qe = _f32_to_e4m3_i16_exact(first)
    qo = _f32_to_e4m3_i16_exact(second)
    return qe | (qo << tl.full((), 8, tl.int16))


# ---------------------------------------------------------------------------
# Large-N Q Kernels: 3-Block & 4-Block (`tle.load` / `tle.dsa.pipeline` / `raw`)
# ---------------------------------------------------------------------------


@triton.jit
def _q_3blk_body(
    Q_I32,
    Q_OUT_I16,
    row_base,
    c128,
    c64,
    cos64,
    sin64,
    q_scale_inv,
    eps,
    APPLY_Q_NORM: tl.constexpr,
    IS_BF16: tl.constexpr,
    CONC_LOAD: tl.constexpr,
    USE_TLE_LOAD: tl.constexpr,
):
    # Use async tle.load on FP16 (ample UB headroom); use synchronous tle.load on
    # high-UB BF16 BR=64 tiles to avoid async buffer pinning / spill.
    IS_ASYNC: tl.constexpr = IS_BF16 == 0
    if CONC_LOAD == 1:
        p0 = _gm_load(Q_I32 + row_base[:, None] + c128[None, :], USE_TLE_LOAD, IS_ASYNC)
        p1 = _gm_load(
            Q_I32 + row_base[:, None] + 128 + c64[None, :], USE_TLE_LOAD, IS_ASYNC
        )
        p2 = _gm_load(
            Q_I32 + row_base[:, None] + 192 + c64[None, :], USE_TLE_LOAD, IS_ASYNC
        )

    if APPLY_Q_NORM:
        if IS_BF16 == 0:
            if CONC_LOAD == 1:
                e0_h, o0_h = _unpack_pair_f16_raw(p0)
            else:
                e0_h, o0_h = _unpack_pair_f16_raw(
                    _gm_load(
                        Q_I32 + row_base[:, None] + c128[None, :],
                        USE_TLE_LOAD,
                        IS_ASYNC,
                    )
                )
            e0_f, o0_f = e0_h.to(tl.float32), o0_h.to(tl.float32)
            sq = tl.sum(e0_f * e0_f + o0_f * o0_f, axis=1)

            if CONC_LOAD == 1:
                e1_h, o1_h = _unpack_pair_f16_raw(p1)
                e2_f, o2_f = _unpack_pair_f32(p2, 0)
            else:
                e1_h, o1_h = _unpack_pair_f16_raw(
                    _gm_load(
                        Q_I32 + row_base[:, None] + 128 + c64[None, :],
                        USE_TLE_LOAD,
                        IS_ASYNC,
                    )
                )
                e2_f, o2_f = _unpack_pair_f32(
                    _gm_load(
                        Q_I32 + row_base[:, None] + 192 + c64[None, :],
                        USE_TLE_LOAD,
                        IS_ASYNC,
                    ),
                    0,
                )
            e1_f, o1_f = e1_h.to(tl.float32), o1_h.to(tl.float32)
            sq += tl.sum(e1_f * e1_f + o1_f * o1_f + e2_f * e2_f + o2_f * o2_f, axis=1)

            comb = tl.rsqrt(sq * (1.0 / 512.0) + eps) * q_scale_inv
            comb16 = comb.to(tl.float16)[:, None]
            r_e2 = (e2_f * cos64[None, :] - o2_f * sin64[None, :]) * comb[:, None]
            r_o2 = (e2_f * sin64[None, :] + o2_f * cos64[None, :]) * comb[:, None]
            tl.store(
                Q_OUT_I16 + row_base[:, None] + 192 + c64[None, :],
                _encode_f32_pair_s256_tshf_i16(r_e2, r_o2),
            )
            tl.store(
                Q_OUT_I16 + row_base[:, None] + 128 + c64[None, :],
                _encode_f16_pair_s256_tshf_i16(e1_h * comb16, o1_h * comb16),
            )
            tl.store(
                Q_OUT_I16 + row_base[:, None] + c128[None, :],
                _encode_f16_pair_s256_tshf_i16(e0_h * comb16, o0_h * comb16),
            )
        else:
            if CONC_LOAD == 1:
                e0, o0 = _unpack_pair_f32(p0, 1)
            else:
                e0, o0 = _unpack_pair_f32(
                    _gm_load(
                        Q_I32 + row_base[:, None] + c128[None, :],
                        USE_TLE_LOAD,
                        IS_ASYNC,
                    ),
                    1,
                )
            sq = tl.sum(e0 * e0 + o0 * o0, axis=1)
            e0_h, o0_h = e0.to(tl.float16), o0.to(tl.float16)

            if CONC_LOAD == 1:
                e1, o1 = _unpack_pair_f32(p1, 1)
                e2, o2 = _unpack_pair_f32(p2, 1)
            else:
                p1_s = _gm_load(
                    Q_I32 + row_base[:, None] + 128 + c64[None, :],
                    USE_TLE_LOAD,
                    IS_ASYNC,
                )
                p2_s = _gm_load(
                    Q_I32 + row_base[:, None] + 192 + c64[None, :],
                    USE_TLE_LOAD,
                    IS_ASYNC,
                )
                e1, o1 = _unpack_pair_f32(p1_s, 1)
                e2, o2 = _unpack_pair_f32(p2_s, 1)
            sq += tl.sum(e1 * e1 + o1 * o1 + e2 * e2 + o2 * o2, axis=1)
            e1_h, o1_h = e1.to(tl.float16), o1.to(tl.float16)

            comb = tl.rsqrt(sq * (1.0 / 512.0) + eps) * q_scale_inv
            comb16 = comb.to(tl.float16)[:, None]
            r_e2 = (e2 * cos64[None, :] - o2 * sin64[None, :]) * comb[:, None]
            r_o2 = (e2 * sin64[None, :] + o2 * cos64[None, :]) * comb[:, None]
            tl.store(
                Q_OUT_I16 + row_base[:, None] + 192 + c64[None, :],
                _encode_f32_pair_s256_tshf_i16(r_e2, r_o2),
            )
            tl.store(
                Q_OUT_I16 + row_base[:, None] + 128 + c64[None, :],
                _encode_f16_pair_s256_tshf_i16(e1_h * comb16, o1_h * comb16),
            )
            tl.store(
                Q_OUT_I16 + row_base[:, None] + c128[None, :],
                _encode_f16_pair_s256_tshf_i16(e0_h * comb16, o0_h * comb16),
            )
    else:
        if CONC_LOAD == 1:
            e0, o0 = _unpack_pair_f32(p0, IS_BF16)
            e1, o1 = _unpack_pair_f32(p1, IS_BF16)
            e2, o2 = _unpack_pair_f32(p2, IS_BF16)
        else:
            e0, o0 = _unpack_pair_f32(
                _gm_load(
                    Q_I32 + row_base[:, None] + c128[None, :], USE_TLE_LOAD, IS_ASYNC
                ),
                IS_BF16,
            )
            e1, o1 = _unpack_pair_f32(
                _gm_load(
                    Q_I32 + row_base[:, None] + 128 + c64[None, :],
                    USE_TLE_LOAD,
                    IS_ASYNC,
                ),
                IS_BF16,
            )
            e2, o2 = _unpack_pair_f32(
                _gm_load(
                    Q_I32 + row_base[:, None] + 192 + c64[None, :],
                    USE_TLE_LOAD,
                    IS_ASYNC,
                ),
                IS_BF16,
            )
        tl.store(
            Q_OUT_I16 + row_base[:, None] + c128[None, :],
            _encode_f32_pair_s256_tshf_i16(e0 * q_scale_inv, o0 * q_scale_inv),
        )
        tl.store(
            Q_OUT_I16 + row_base[:, None] + 128 + c64[None, :],
            _encode_f32_pair_s256_tshf_i16(e1 * q_scale_inv, o1 * q_scale_inv),
        )
        cos_s, sin_s = cos64 * q_scale_inv, sin64 * q_scale_inv
        tl.store(
            Q_OUT_I16 + row_base[:, None] + 192 + c64[None, :],
            _encode_f32_pair_s256_tshf_i16(
                e2 * cos_s[None, :] - o2 * sin_s[None, :],
                e2 * sin_s[None, :] + o2 * cos_s[None, :],
            ),
        )


@triton.jit
def _q_3blk_kernel(
    Q_I32,
    Q_OUT_I16,
    POS,
    COS_SIN,
    Q_SCALE_INV,
    eps,
    N,
    H: tl.constexpr,
    BR: tl.constexpr,
    APPLY_Q_NORM: tl.constexpr,
    IS_BF16: tl.constexpr,
    CONC_LOAD: tl.constexpr,
    USE_TLE_LOAD: tl.constexpr,
):
    tl.static_assert(H % BR == 0, "BR must divide H")
    D_PAIR: tl.constexpr = 256
    ROPE_DIM: tl.constexpr = 64
    HALF_ROPE: tl.constexpr = 32

    q_scale_inv = tl.load(Q_SCALE_INV).to(tl.float32) * (1.0 / 256.0)
    tiles_per_tok: tl.constexpr = H // BR
    n_i64 = tl.zeros((), dtype=tl.int64) + N
    total_tiles = n_i64 * tiles_per_tok

    row_off = tl.arange(0, BR).to(tl.int64)
    c128 = tl.arange(0, 128)
    c64 = tl.arange(0, 64)
    is_rope64 = c64 >= 32
    off64 = c64 - 32

    for task in range(tl.program_id(0).to(tl.int64), total_tiles, tl.num_programs(0)):
        token = task // tiles_per_tok
        row_base = (token * H + (task % tiles_per_tok) * BR + row_off) * D_PAIR
        pos = tl.load(POS + token).to(tl.int64)
        cs_base = COS_SIN + pos * ROPE_DIM
        cos64 = tl.load(cs_base + off64, mask=is_rope64, other=1.0).to(tl.float32)
        sin64 = tl.load(cs_base + HALF_ROPE + off64, mask=is_rope64, other=0.0).to(
            tl.float32
        )
        _q_3blk_body(
            Q_I32,
            Q_OUT_I16,
            row_base,
            c128,
            c64,
            cos64,
            sin64,
            q_scale_inv,
            eps,
            APPLY_Q_NORM,
            IS_BF16,
            CONC_LOAD,
            USE_TLE_LOAD,
        )


@triton.jit
def _q_3blk_pipelined_kernel(
    Q_I32,
    Q_OUT_I16,
    POS,
    COS_SIN,
    Q_SCALE_INV,
    eps,
    N,
    H: tl.constexpr,
    BR: tl.constexpr,
    APPLY_Q_NORM: tl.constexpr,
    IS_BF16: tl.constexpr,
    CONC_LOAD: tl.constexpr,
    PIPE_STAGES: tl.constexpr,
    USE_TLE_LOAD: tl.constexpr,
):
    tl.static_assert(H % BR == 0, "BR must divide H")
    D_PAIR: tl.constexpr = 256
    ROPE_DIM: tl.constexpr = 64
    HALF_ROPE: tl.constexpr = 32

    q_scale_inv = tl.load(Q_SCALE_INV).to(tl.float32) * (1.0 / 256.0)
    tiles_per_tok: tl.constexpr = H // BR
    total_tiles_i32 = N * tiles_per_tok

    row_off = tl.arange(0, BR).to(tl.int64)
    c128 = tl.arange(0, 128)
    c64 = tl.arange(0, 64)
    is_rope64 = c64 >= 32
    off64 = c64 - 32

    for task in tle.dsa.pipeline(
        tl.program_id(0),
        total_tiles_i32,
        tl.num_programs(0),
        num_stages=PIPE_STAGES,
    ):
        task_i64 = task.to(tl.int64)
        token = task_i64 // tiles_per_tok
        row_base = (token * H + (task_i64 % tiles_per_tok) * BR + row_off) * D_PAIR
        pos = tl.load(POS + token).to(tl.int64)
        cs_base = COS_SIN + pos * ROPE_DIM
        cos64 = tl.load(cs_base + off64, mask=is_rope64, other=1.0).to(tl.float32)
        sin64 = tl.load(cs_base + HALF_ROPE + off64, mask=is_rope64, other=0.0).to(
            tl.float32
        )
        _q_3blk_body(
            Q_I32,
            Q_OUT_I16,
            row_base,
            c128,
            c64,
            cos64,
            sin64,
            q_scale_inv,
            eps,
            APPLY_Q_NORM,
            IS_BF16,
            CONC_LOAD,
            USE_TLE_LOAD,
        )


@triton.jit
def _q_4blk_fp16_body(
    Q_I32,
    Q_OUT_I16,
    row_base,
    c128,
    c64,
    c32,
    q_cos,
    q_sin,
    q_scale_inv,
    eps,
    APPLY_Q_NORM: tl.constexpr,
    USE_TLE_LOAD: tl.constexpr,
):
    p0 = _gm_load(Q_I32 + row_base[:, None] + c128[None, :], USE_TLE_LOAD)
    p1 = _gm_load(Q_I32 + row_base[:, None] + 128 + c64[None, :], USE_TLE_LOAD)
    p2 = _gm_load(Q_I32 + row_base[:, None] + 192 + c32[None, :], USE_TLE_LOAD)
    p3 = _gm_load(Q_I32 + row_base[:, None] + 224 + c32[None, :], USE_TLE_LOAD)

    if APPLY_Q_NORM:
        e0_h, o0_h = _unpack_pair_f16_raw(p0)
        e0_f, o0_f = e0_h.to(tl.float32), o0_h.to(tl.float32)
        sq = tl.sum(e0_f * e0_f + o0_f * o0_f, axis=1)

        e1_h, o1_h = _unpack_pair_f16_raw(p1)
        e1_f, o1_f = e1_h.to(tl.float32), o1_h.to(tl.float32)
        sq += tl.sum(e1_f * e1_f + o1_f * o1_f, axis=1)

        e2_h, o2_h = _unpack_pair_f16_raw(p2)
        e3_f, o3_f = _unpack_pair_f32(p3, 0)
        e2_f, o2_f = e2_h.to(tl.float32), o2_h.to(tl.float32)
        sq += tl.sum(e2_f * e2_f + o2_f * o2_f + e3_f * e3_f + o3_f * o3_f, axis=1)

        comb = tl.rsqrt(sq * (1.0 / 512.0) + eps) * q_scale_inv
        comb16 = comb.to(tl.float16)[:, None]
        tl.store(
            Q_OUT_I16 + row_base[:, None] + 192 + c32[None, :],
            _encode_f16_pair_s256_tshf_i16(e2_h * comb16, o2_h * comb16),
        )
        r_e = (e3_f * q_cos[None, :] - o3_f * q_sin[None, :]) * comb[:, None]
        r_o = (e3_f * q_sin[None, :] + o3_f * q_cos[None, :]) * comb[:, None]
        tl.store(
            Q_OUT_I16 + row_base[:, None] + 224 + c32[None, :],
            _encode_f32_pair_s256_tshf_i16(r_e, r_o),
        )
        tl.store(
            Q_OUT_I16 + row_base[:, None] + 128 + c64[None, :],
            _encode_f16_pair_s256_tshf_i16(e1_h * comb16, o1_h * comb16),
        )
        tl.store(
            Q_OUT_I16 + row_base[:, None] + c128[None, :],
            _encode_f16_pair_s256_tshf_i16(e0_h * comb16, o0_h * comb16),
        )
    else:
        e0, o0 = _unpack_pair_f32(p0, 0)
        e1, o1 = _unpack_pair_f32(p1, 0)
        e2, o2 = _unpack_pair_f32(p2, 0)
        e3, o3 = _unpack_pair_f32(p3, 0)
        tl.store(
            Q_OUT_I16 + row_base[:, None] + c128[None, :],
            _encode_f32_pair_s256_tshf_i16(e0 * q_scale_inv, o0 * q_scale_inv),
        )
        tl.store(
            Q_OUT_I16 + row_base[:, None] + 128 + c64[None, :],
            _encode_f32_pair_s256_tshf_i16(e1 * q_scale_inv, o1 * q_scale_inv),
        )
        tl.store(
            Q_OUT_I16 + row_base[:, None] + 192 + c32[None, :],
            _encode_f32_pair_s256_tshf_i16(e2 * q_scale_inv, o2 * q_scale_inv),
        )
        cos_s, sin_s = q_cos * q_scale_inv, q_sin * q_scale_inv
        tl.store(
            Q_OUT_I16 + row_base[:, None] + 224 + c32[None, :],
            _encode_f32_pair_s256_tshf_i16(
                e3 * cos_s[None, :] - o3 * sin_s[None, :],
                e3 * sin_s[None, :] + o3 * cos_s[None, :],
            ),
        )


@triton.jit
def _q_4blk_fp16_kernel(
    Q_I32,
    Q_OUT_I16,
    POS,
    COS_SIN,
    Q_SCALE_INV,
    eps,
    N,
    H: tl.constexpr,
    BR: tl.constexpr,
    APPLY_Q_NORM: tl.constexpr,
    USE_TLE_LOAD: tl.constexpr,
):
    tl.static_assert(H % BR == 0, "BR must divide H")
    D_PAIR: tl.constexpr = 256
    ROPE_DIM: tl.constexpr = 64
    HALF_ROPE: tl.constexpr = 32

    q_scale_inv = tl.load(Q_SCALE_INV).to(tl.float32) * (1.0 / 256.0)
    tiles_per_tok: tl.constexpr = H // BR
    n_i64 = tl.zeros((), dtype=tl.int64) + N
    total_tiles = n_i64 * tiles_per_tok

    row_off = tl.arange(0, BR).to(tl.int64)
    c128 = tl.arange(0, 128)
    c64 = tl.arange(0, 64)
    c32 = tl.arange(0, 32)

    for task in range(tl.program_id(0).to(tl.int64), total_tiles, tl.num_programs(0)):
        token = task // tiles_per_tok
        row_base = (token * H + (task % tiles_per_tok) * BR + row_off) * D_PAIR
        pos = tl.load(POS + token).to(tl.int64)
        cs_base = COS_SIN + pos * ROPE_DIM
        q_cos = _gm_load(cs_base + c32, USE_TLE_LOAD).to(tl.float32)
        q_sin = _gm_load(cs_base + HALF_ROPE + c32, USE_TLE_LOAD).to(tl.float32)
        _q_4blk_fp16_body(
            Q_I32,
            Q_OUT_I16,
            row_base,
            c128,
            c64,
            c32,
            q_cos,
            q_sin,
            q_scale_inv,
            eps,
            APPLY_Q_NORM,
            USE_TLE_LOAD,
        )


@triton.jit
def _q_4blk_fp16_raw_kernel(
    Q_I32,
    Q_OUT_I16,
    POS,
    COS_SIN,
    Q_SCALE_INV,
    eps,
    N,
    H: tl.constexpr,
    BR: tl.constexpr,
    MAX_P: tl.constexpr,
    APPLY_Q_NORM: tl.constexpr,
    USE_TLE_LOAD: tl.constexpr,
):
    tl.static_assert(H % BR == 0, "BR must divide H")
    D_PAIR: tl.constexpr = 256
    ROPE_DIM: tl.constexpr = 64

    q_scale_inv = tl.load(Q_SCALE_INV).to(tl.float32) * (1.0 / 256.0)
    tiles_per_tok: tl.constexpr = H // BR
    n_i64 = tl.zeros((), dtype=tl.int64) + N
    total_tiles = n_i64 * tiles_per_tok

    row_off = tl.arange(0, BR).to(tl.int64)
    c128 = tl.arange(0, 128)
    c64 = tl.arange(0, 64)
    c32 = tl.arange(0, 32)

    for task in range(tl.program_id(0).to(tl.int64), total_tiles, tl.num_programs(0)):
        token = task // tiles_per_tok
        row_base = (token * H + (task % tiles_per_tok) * BR + row_off) * D_PAIR
        pos = tl.load(POS + token).to(tl.int64)
        q_cos, q_sin = _load_rope_cos_sin(
            COS_SIN, pos, c32, ROPE_DIM, MAX_P, True, USE_TLE_LOAD
        )
        _q_4blk_fp16_body(
            Q_I32,
            Q_OUT_I16,
            row_base,
            c128,
            c64,
            c32,
            q_cos,
            q_sin,
            q_scale_inv,
            eps,
            APPLY_Q_NORM,
            USE_TLE_LOAD,
        )


# ---------------------------------------------------------------------------
# Packed KV Stores (`tle.load` / `tle.dsa.pipeline`)
# ---------------------------------------------------------------------------


@triton.jit
def _store_kv_nope(
    src, dst, offsets, kv_scale, IS_BF16: tl.constexpr, USE_TLE_LOAD: tl.constexpr
):
    even, odd = _unpack_pair_f32(_gm_load(src + offsets, USE_TLE_LOAD), IS_BF16)
    tl.store(dst + offsets, _encode_pair_i16_exact(even * kv_scale, odd * kv_scale))


@triton.jit
def _store_kv_token(
    KV_I32,
    K_CACHE_I16,
    SLOT_MAPPING,
    POS,
    COS_SIN,
    tok,
    stride0,
    kv_scale,
    cache_block_size: tl.constexpr,
    IS_BF16: tl.constexpr,
    USE_TLE_LOAD: tl.constexpr,
):
    """Write one mapped token for the unified kernel or a non-batched KV tile."""
    D_PAIR: tl.constexpr = 256
    ROPE_DIM: tl.constexpr = 64
    HALF_ROPE: tl.constexpr = 32
    c128 = tl.arange(0, 128)
    c64 = tl.arange(0, 64)
    c32 = tl.arange(0, 32)

    slot = tl.load(SLOT_MAPPING + tok).to(tl.int64)
    if slot >= 0:
        blk = slot // cache_block_size
        off = slot % cache_block_size
        sbase = KV_I32 + tok * D_PAIR
        dbase = K_CACHE_I16 + blk * stride0 + off * D_PAIR
        _store_kv_nope(sbase, dbase, c128, kv_scale, IS_BF16, USE_TLE_LOAD)
        _store_kv_nope(sbase, dbase, 128 + c64, kv_scale, IS_BF16, USE_TLE_LOAD)
        _store_kv_nope(sbase, dbase, 192 + c32, kv_scale, IS_BF16, USE_TLE_LOAD)
        pr = _gm_load(sbase + 224 + c32, USE_TLE_LOAD)
        er, or_ = _unpack_pair_f32(pr, IS_BF16)
        pos = tl.load(POS + tok).to(tl.int64)
        cs_b = COS_SIN + pos * ROPE_DIM
        kv_cos = _gm_load(cs_b + c32, USE_TLE_LOAD).to(tl.float32) * kv_scale
        kv_sin = (
            _gm_load(cs_b + HALF_ROPE + c32, USE_TLE_LOAD).to(tl.float32) * kv_scale
        )
        tl.store(
            dbase + 224 + c32,
            _encode_f32_pair_addpack_i16(
                er * kv_cos - or_ * kv_sin, er * kv_sin + or_ * kv_cos
            ),
        )


@triton.jit
def _kv_contig_batched_kernel(
    KV_I32,
    K_CACHE_I16,
    SLOT_MAPPING,
    POS,
    COS_SIN,
    FP8_SCALE,
    cache_block_size: tl.constexpr,
    k_cache_stride0_i16,
    num_tokens_insert,
    BKV: tl.constexpr,
    IS_BF16: tl.constexpr,
    USE_TLE_LOAD: tl.constexpr,
):
    D_PAIR: tl.constexpr = 256
    ROPE_DIM: tl.constexpr = 64
    HALF_ROPE: tl.constexpr = 32

    kv_scale = 1.0 / tl.load(FP8_SCALE).to(tl.float32)
    stride0 = tl.zeros((), dtype=tl.int64) + k_cache_stride0_i16
    n_ins_i64 = tl.zeros((), dtype=tl.int64) + num_tokens_insert
    num_tiles = (n_ins_i64 + BKV - 1) // BKV

    tok_r = tl.arange(0, BKV).to(tl.int64)
    c64 = tl.arange(0, 64)
    c32 = tl.arange(0, 32)

    for tile_id in range(tl.program_id(0).to(tl.int64), num_tiles, tl.num_programs(0)):
        tile_start = tile_id * BKV
        tok_off = tile_start + tok_r
        in_bounds = tok_off < n_ins_i64
        slots = tl.load(SLOT_MAPPING + tok_off, mask=in_bounds, other=-1).to(tl.int64)

        s0 = tl.load(SLOT_MAPPING + tile_start).to(tl.int64)
        is_full = (tile_start + BKV) <= n_ins_i64
        all_contig = tl.sum((slots == (s0 + tok_r)).to(tl.int32), axis=0) == BKV
        same_blk = (s0 >= 0) & (((s0 % cache_block_size) + BKV) <= cache_block_size)

        if is_full & all_contig & same_blk:
            blk = s0 // cache_block_size
            in_blk0 = s0 % cache_block_size
            src_base = KV_I32 + (tile_start + tok_r[:, None]) * D_PAIR
            dst_base = K_CACHE_I16 + blk * stride0 + (in_blk0 + tok_r[:, None]) * D_PAIR

            _store_kv_nope(
                src_base, dst_base, c64[None, :], kv_scale, IS_BF16, USE_TLE_LOAD
            )
            _store_kv_nope(
                src_base, dst_base, 64 + c64[None, :], kv_scale, IS_BF16, USE_TLE_LOAD
            )
            _store_kv_nope(
                src_base, dst_base, 128 + c64[None, :], kv_scale, IS_BF16, USE_TLE_LOAD
            )
            _store_kv_nope(
                src_base, dst_base, 192 + c32[None, :], kv_scale, IS_BF16, USE_TLE_LOAD
            )

            pr = _gm_load(src_base + 224 + c32[None, :], USE_TLE_LOAD)
            er, or_ = _unpack_pair_f32(pr, IS_BF16)
            pos0 = tl.load(POS + tile_start).to(tl.int64)
            pos_v = tl.load(POS + tok_off).to(tl.int64)
            pos_contig = tl.sum((pos_v == (pos0 + tok_r)).to(tl.int32), axis=0) == BKV
            if pos_contig:
                cs_2d = COS_SIN + (pos0 + tok_r[:, None]) * ROPE_DIM
                kv_cos = (
                    _gm_load(cs_2d + c32[None, :], USE_TLE_LOAD).to(tl.float32)
                    * kv_scale
                )
                kv_sin = (
                    _gm_load(cs_2d + HALF_ROPE + c32[None, :], USE_TLE_LOAD).to(
                        tl.float32
                    )
                    * kv_scale
                )
            else:
                cs_2d = COS_SIN + pos_v[:, None] * ROPE_DIM
                kv_cos = tl.load(cs_2d + c32[None, :]).to(tl.float32) * kv_scale
                kv_sin = (
                    tl.load(cs_2d + HALF_ROPE + c32[None, :]).to(tl.float32) * kv_scale
                )
            tl.store(
                dst_base + 224 + c32[None, :],
                _encode_f32_pair_addpack_i16(
                    er * kv_cos - or_ * kv_sin, er * kv_sin + or_ * kv_cos
                ),
            )
        else:
            for i in range(BKV):
                tok = tile_start + i
                if tok < n_ins_i64:
                    _store_kv_token(
                        KV_I32,
                        K_CACHE_I16,
                        SLOT_MAPPING,
                        POS,
                        COS_SIN,
                        tok,
                        stride0,
                        kv_scale,
                        cache_block_size,
                        IS_BF16,
                        USE_TLE_LOAD,
                    )


# ---------------------------------------------------------------------------
# Unified Small-N Kernels (N <= 64): Single-Task & `tle.dsa.pipeline`
# ---------------------------------------------------------------------------


@triton.jit
def _unified_small_step(
    Q_I32,
    Q_OUT_I16,
    KV_I32,
    K_CACHE_I16,
    SLOT_MAPPING,
    POS,
    COS_SIN,
    task,
    q_total,
    stride0,
    q_scale_inv,
    kv_scale,
    eps,
    c128,
    c64,
    c32,
    row_off,
    H: tl.constexpr,
    BR: tl.constexpr,
    tiles_per_tok: tl.constexpr,
    cache_block_size: tl.constexpr,
    APPLY_Q_NORM: tl.constexpr,
    IS_BF16: tl.constexpr,
    USE_TLE_LOAD: tl.constexpr,
):
    D_PAIR: tl.constexpr = 256
    ROPE_DIM: tl.constexpr = 64
    HALF_ROPE: tl.constexpr = 32

    if task < q_total:
        token = task // tiles_per_tok
        row_base = (token * H + (task % tiles_per_tok) * BR + row_off) * D_PAIR
        pos = tl.load(POS + token).to(tl.int64)
        cs_base = COS_SIN + pos * ROPE_DIM
        q_cos = _gm_load(cs_base + c32, USE_TLE_LOAD).to(tl.float32)
        q_sin = _gm_load(cs_base + HALF_ROPE + c32, USE_TLE_LOAD).to(tl.float32)

        p0 = _gm_load(Q_I32 + row_base[:, None] + c128[None, :], USE_TLE_LOAD)
        p1 = _gm_load(Q_I32 + row_base[:, None] + 128 + c64[None, :], USE_TLE_LOAD)
        p2 = _gm_load(Q_I32 + row_base[:, None] + 192 + c32[None, :], USE_TLE_LOAD)
        p3 = _gm_load(Q_I32 + row_base[:, None] + 224 + c32[None, :], USE_TLE_LOAD)

        if APPLY_Q_NORM:
            if IS_BF16 == 0:
                e0_h, o0_h = _unpack_pair_f16_raw(p0)
                e0_f, o0_f = e0_h.to(tl.float32), o0_h.to(tl.float32)
                sq = tl.sum(e0_f * e0_f + o0_f * o0_f, axis=1)

                e1_h, o1_h = _unpack_pair_f16_raw(p1)
                e1_f, o1_f = e1_h.to(tl.float32), o1_h.to(tl.float32)
                sq += tl.sum(e1_f * e1_f + o1_f * o1_f, axis=1)

                e2_h, o2_h = _unpack_pair_f16_raw(p2)
                e3_f, o3_f = _unpack_pair_f32(p3, 0)
                e2_f, o2_f = e2_h.to(tl.float32), o2_h.to(tl.float32)
                sq += tl.sum(
                    e2_f * e2_f + o2_f * o2_f + e3_f * e3_f + o3_f * o3_f, axis=1
                )

                comb = tl.rsqrt(sq * (1.0 / 512.0) + eps) * q_scale_inv
                comb16 = comb.to(tl.float16)[:, None]
                tl.store(
                    Q_OUT_I16 + row_base[:, None] + 192 + c32[None, :],
                    _encode_f16_pair_s256_tshf_i16(e2_h * comb16, o2_h * comb16),
                )
                r_e = (e3_f * q_cos[None, :] - o3_f * q_sin[None, :]) * comb[:, None]
                r_o = (e3_f * q_sin[None, :] + o3_f * q_cos[None, :]) * comb[:, None]
                tl.store(
                    Q_OUT_I16 + row_base[:, None] + 224 + c32[None, :],
                    _encode_f32_pair_s256_tshf_i16(r_e, r_o),
                )
                tl.store(
                    Q_OUT_I16 + row_base[:, None] + 128 + c64[None, :],
                    _encode_f16_pair_s256_tshf_i16(e1_h * comb16, o1_h * comb16),
                )
                tl.store(
                    Q_OUT_I16 + row_base[:, None] + c128[None, :],
                    _encode_f16_pair_s256_tshf_i16(e0_h * comb16, o0_h * comb16),
                )
            else:
                e0, o0 = _unpack_pair_f32(p0, 1)
                sq = tl.sum(e0 * e0 + o0 * o0, axis=1)
                e0_h, o0_h = e0.to(tl.float16), o0.to(tl.float16)

                e1, o1 = _unpack_pair_f32(p1, 1)
                sq += tl.sum(e1 * e1 + o1 * o1, axis=1)
                e1_h, o1_h = e1.to(tl.float16), o1.to(tl.float16)

                e2, o2 = _unpack_pair_f32(p2, 1)
                e3, o3 = _unpack_pair_f32(p3, 1)
                sq += tl.sum(e2 * e2 + o2 * o2 + e3 * e3 + o3 * o3, axis=1)
                e2_h, o2_h = e2.to(tl.float16), o2.to(tl.float16)

                comb = tl.rsqrt(sq * (1.0 / 512.0) + eps) * q_scale_inv
                comb16 = comb.to(tl.float16)[:, None]
                tl.store(
                    Q_OUT_I16 + row_base[:, None] + 192 + c32[None, :],
                    _encode_f16_pair_s256_tshf_i16(e2_h * comb16, o2_h * comb16),
                )
                r_e = (e3 * q_cos[None, :] - o3 * q_sin[None, :]) * comb[:, None]
                r_o = (e3 * q_sin[None, :] + o3 * q_cos[None, :]) * comb[:, None]
                tl.store(
                    Q_OUT_I16 + row_base[:, None] + 224 + c32[None, :],
                    _encode_f32_pair_s256_tshf_i16(r_e, r_o),
                )
                tl.store(
                    Q_OUT_I16 + row_base[:, None] + 128 + c64[None, :],
                    _encode_f16_pair_s256_tshf_i16(e1_h * comb16, o1_h * comb16),
                )
                tl.store(
                    Q_OUT_I16 + row_base[:, None] + c128[None, :],
                    _encode_f16_pair_s256_tshf_i16(e0_h * comb16, o0_h * comb16),
                )
        else:
            e0, o0 = _unpack_pair_f32(p0, IS_BF16)
            e1, o1 = _unpack_pair_f32(p1, IS_BF16)
            e2, o2 = _unpack_pair_f32(p2, IS_BF16)
            e3, o3 = _unpack_pair_f32(p3, IS_BF16)
            tl.store(
                Q_OUT_I16 + row_base[:, None] + c128[None, :],
                _encode_f32_pair_addpack_i16(e0 * q_scale_inv, o0 * q_scale_inv),
            )
            tl.store(
                Q_OUT_I16 + row_base[:, None] + 128 + c64[None, :],
                _encode_f32_pair_addpack_i16(e1 * q_scale_inv, o1 * q_scale_inv),
            )
            tl.store(
                Q_OUT_I16 + row_base[:, None] + 192 + c32[None, :],
                _encode_f32_pair_addpack_i16(e2 * q_scale_inv, o2 * q_scale_inv),
            )
            cos_s, sin_s = q_cos * q_scale_inv, q_sin * q_scale_inv
            tl.store(
                Q_OUT_I16 + row_base[:, None] + 224 + c32[None, :],
                _encode_f32_pair_addpack_i16(
                    e3 * cos_s[None, :] - o3 * sin_s[None, :],
                    e3 * sin_s[None, :] + o3 * cos_s[None, :],
                ),
            )
    else:
        tok = task - q_total
        _store_kv_token(
            KV_I32,
            K_CACHE_I16,
            SLOT_MAPPING,
            POS,
            COS_SIN,
            tok,
            stride0,
            kv_scale,
            cache_block_size,
            IS_BF16,
            USE_TLE_LOAD,
        )


@triton.jit
def _unified_small_single_kernel(
    Q_I32,
    Q_OUT_I16,
    KV_I32,
    K_CACHE_I16,
    SLOT_MAPPING,
    POS,
    COS_SIN,
    FP8_SCALE,
    Q_SCALE_INV,
    eps,
    N,
    k_cache_stride0_i16,
    H: tl.constexpr,
    BR: tl.constexpr,
    cache_block_size: tl.constexpr,
    APPLY_Q_NORM: tl.constexpr,
    IS_BF16: tl.constexpr,
    USE_TLE_LOAD: tl.constexpr,
):
    q_scale_inv = tl.load(Q_SCALE_INV).to(tl.float32)
    if APPLY_Q_NORM:
        q_scale_inv = q_scale_inv * (1.0 / 256.0)
    kv_scale = 1.0 / tl.load(FP8_SCALE).to(tl.float32)
    stride0 = tl.zeros((), dtype=tl.int64) + k_cache_stride0_i16
    n_i64 = tl.zeros((), dtype=tl.int64) + N

    # Keep division and modulo valid when compiling a KV-only launch.
    tiles_per_tok: tl.constexpr = H // BR if H > 0 else 1
    q_total = n_i64 * tiles_per_tok if H > 0 else tl.zeros((), dtype=tl.int64)

    c128 = tl.arange(0, 128)
    c64 = tl.arange(0, 64)
    c32 = tl.arange(0, 32)
    row_off = tl.arange(0, BR).to(tl.int64)

    _unified_small_step(
        Q_I32,
        Q_OUT_I16,
        KV_I32,
        K_CACHE_I16,
        SLOT_MAPPING,
        POS,
        COS_SIN,
        tl.program_id(0).to(tl.int64),
        q_total,
        stride0,
        q_scale_inv,
        kv_scale,
        eps,
        c128,
        c64,
        c32,
        row_off,
        H,
        BR,
        tiles_per_tok,
        cache_block_size,
        APPLY_Q_NORM,
        IS_BF16,
        USE_TLE_LOAD,
    )


@triton.jit
def _unified_small_kernel(
    Q_I32,
    Q_OUT_I16,
    KV_I32,
    K_CACHE_I16,
    SLOT_MAPPING,
    POS,
    COS_SIN,
    FP8_SCALE,
    Q_SCALE_INV,
    eps,
    N,
    num_tokens_insert,
    k_cache_stride0_i16,
    H: tl.constexpr,
    BR: tl.constexpr,
    cache_block_size: tl.constexpr,
    APPLY_Q_NORM: tl.constexpr,
    IS_BF16: tl.constexpr,
    PIPELINED: tl.constexpr,
    PIPE_STAGES: tl.constexpr,
    USE_TLE_LOAD: tl.constexpr,
):
    q_scale_inv = tl.load(Q_SCALE_INV).to(tl.float32)
    if APPLY_Q_NORM:
        q_scale_inv = q_scale_inv * (1.0 / 256.0)
    kv_scale = 1.0 / tl.load(FP8_SCALE).to(tl.float32)
    stride0 = tl.zeros((), dtype=tl.int64) + k_cache_stride0_i16
    n_i64 = tl.zeros((), dtype=tl.int64) + N
    n_ins_i64 = tl.zeros((), dtype=tl.int64) + num_tokens_insert

    # Keep division and modulo valid when compiling a KV-only launch.
    tiles_per_tok: tl.constexpr = H // BR if H > 0 else 1
    q_total = n_i64 * tiles_per_tok if H > 0 else tl.zeros((), dtype=tl.int64)
    total_tasks = q_total + n_ins_i64

    c128 = tl.arange(0, 128)
    c64 = tl.arange(0, 64)
    c32 = tl.arange(0, 32)
    row_off = tl.arange(0, BR).to(tl.int64)

    if PIPELINED:
        total_tasks_i32 = (N * tiles_per_tok if H > 0 else 0) + num_tokens_insert
        for task in tle.dsa.pipeline(
            tl.program_id(0),
            total_tasks_i32,
            tl.num_programs(0),
            num_stages=PIPE_STAGES,
        ):
            _unified_small_step(
                Q_I32,
                Q_OUT_I16,
                KV_I32,
                K_CACHE_I16,
                SLOT_MAPPING,
                POS,
                COS_SIN,
                task.to(tl.int64),
                q_total,
                stride0,
                q_scale_inv,
                kv_scale,
                eps,
                c128,
                c64,
                c32,
                row_off,
                H,
                BR,
                tiles_per_tok,
                cache_block_size,
                APPLY_Q_NORM,
                IS_BF16,
                USE_TLE_LOAD,
            )
    else:
        for task in range(
            tl.program_id(0).to(tl.int64), total_tasks, tl.num_programs(0)
        ):
            _unified_small_step(
                Q_I32,
                Q_OUT_I16,
                KV_I32,
                K_CACHE_I16,
                SLOT_MAPPING,
                POS,
                COS_SIN,
                task,
                q_total,
                stride0,
                q_scale_inv,
                kv_scale,
                eps,
                c128,
                c64,
                c32,
                row_off,
                H,
                BR,
                tiles_per_tok,
                cache_block_size,
                APPLY_Q_NORM,
                IS_BF16,
                USE_TLE_LOAD,
            )


# ---------------------------------------------------------------------------
# Unpacked / Strided Fallback Kernels (TLE-Struct UB Copy/Slice + TLE Load)
# ---------------------------------------------------------------------------


@triton.jit
def _f32_to_e4m3_bits(x):
    return _f32_to_e4m3_i16_exact(x).to(tl.uint8)


@triton.jit
def _unpacked_q_kernel(
    q,
    q_fp8,
    position_ids,
    cos_sin_cache,
    q_fp8_scale_inv,
    eps,
    num_heads,
    num_tokens,
    H: tl.constexpr,
    APPLY_Q_NORM: tl.constexpr,
    USE_TLE_LOAD: tl.constexpr,
    USE_TLE_DSA: tl.constexpr,
):
    """Use FP32 RNE and FlagTree TLE-Struct UB buffers for unpacked/strided layouts."""
    HEAD_DIM: tl.constexpr = 512
    NOPE_DIM: tl.constexpr = 448
    NOPE_BLOCK: tl.constexpr = 256
    SECOND_NOPE_DIM: tl.constexpr = NOPE_DIM - NOPE_BLOCK
    ROPE_DIM: tl.constexpr = 64
    HALF_ROPE_DIM: tl.constexpr = 32

    pid = tl.program_id(0).to(tl.int64)
    row_block_size = tl.num_programs(0)
    q_scale_inv = tl.load(q_fp8_scale_inv).to(tl.float32)
    q_half = tl.arange(0, HALF_ROPE_DIM)
    for q_token in tl.range(pid, num_tokens, row_block_size):
        q_position = tl.load(position_ids + q_token)
        q_cs_base = cos_sin_cache + q_position * ROPE_DIM
        q_cos = _gm_load(q_cs_base + q_half, USE_TLE_LOAD)
        q_sin = _gm_load(q_cs_base + q_half + HALF_ROPE_DIM, USE_TLE_LOAD)

        for q_head_base in tl.range(0, num_heads, H):
            q_rows = q_token * num_heads + q_head_base + tl.arange(0, H)
            q_col = tl.arange(0, NOPE_BLOCK)
            q_offsets0 = q_rows[:, None] * HEAD_DIM + q_col[None, :]
            q_offsets1 = q_offsets0 + NOPE_BLOCK

            if USE_TLE_DSA:
                q_ub0 = tle.dsa.alloc(
                    [H, NOPE_BLOCK],
                    dtype=q.dtype.element_ty,
                    mem_addr_space=tle.dsa.ascend.UB,
                )
                q_ub1 = tle.dsa.alloc(
                    [H, NOPE_BLOCK],
                    dtype=q.dtype.element_ty,
                    mem_addr_space=tle.dsa.ascend.UB,
                )
                tle.dsa.copy(
                    q + q_offsets0,
                    q_ub0,
                    [H, NOPE_BLOCK],
                    inter_no_alias=True,
                )
                tle.dsa.copy(
                    q + q_offsets1,
                    q_ub1,
                    [H, NOPE_BLOCK],
                    inter_no_alias=True,
                )
                q_blk0 = tle.dsa.to_tensor(q_ub0, writable=False).to(tl.float32)
                q_blk1 = tle.dsa.to_tensor(q_ub1, writable=False).to(tl.float32)
            else:
                q_blk0 = _gm_load(q + q_offsets0, USE_TLE_LOAD).to(tl.float32)
                q_blk1 = _gm_load(q + q_offsets1, USE_TLE_LOAD).to(tl.float32)

            if APPLY_Q_NORM:
                q_square_sum = tl.sum(q_blk0 * q_blk0, axis=1) + tl.sum(
                    q_blk1 * q_blk1, axis=1
                )
                q_rstd = tl.rsqrt(q_square_sum / HEAD_DIM + eps)
            else:
                q_rstd = tl.full((H,), 1.0, tl.float32)
            q_combined_scale = q_rstd * q_scale_inv

            q_nope0_f32 = q_blk0 * q_combined_scale[:, None]
            q_nope0_u8 = _f32_to_e4m3_bits(q_nope0_f32)
            tl.store(q_fp8 + q_offsets0, q_nope0_u8)

            q_nope1_f32 = q_blk1 * q_combined_scale[:, None]
            q_nope1_u8 = _f32_to_e4m3_bits(q_nope1_f32)
            tl.store(
                q_fp8 + q_offsets1,
                q_nope1_u8,
                mask=q_col[None, :] < SECOND_NOPE_DIM,
            )

            q_pair_off = (
                q_rows[:, None, None] * HEAD_DIM
                + NOPE_DIM
                + q_half[None, :, None] * 2
                + tl.arange(0, 2)[None, None, :]
            )
            q_pair = _gm_load(q + q_pair_off, USE_TLE_LOAD).to(tl.float32)
            if USE_TLE_DSA:
                q_even = tl.reshape(
                    tle.dsa.extract_slice(
                        q_pair,
                        (0, 0, 0),
                        (H, HALF_ROPE_DIM, 1),
                        (1, 1, 1),
                    ),
                    (H, HALF_ROPE_DIM),
                )
                q_odd = tl.reshape(
                    tle.dsa.extract_slice(
                        q_pair,
                        (0, 0, 1),
                        (H, HALF_ROPE_DIM, 1),
                        (1, 1, 1),
                    ),
                    (H, HALF_ROPE_DIM),
                )
            else:
                q_even, q_odd = tl.split(q_pair)
            q_new_even = q_even * q_cos[None, :] - q_odd * q_sin[None, :]
            q_new_odd = q_even * q_sin[None, :] + q_odd * q_cos[None, :]

            q_rope_even_u8 = _f32_to_e4m3_bits(q_new_even * q_combined_scale[:, None])
            q_rope_odd_u8 = _f32_to_e4m3_bits(q_new_odd * q_combined_scale[:, None])
            if USE_TLE_DSA:
                q_rope_u8 = tl.zeros((H, HALF_ROPE_DIM, 2), dtype=tl.uint8)
                q_rope_u8 = tle.dsa.insert_slice(
                    q_rope_u8,
                    tl.reshape(q_rope_even_u8, (H, HALF_ROPE_DIM, 1)),
                    (0, 0, 0),
                    (H, HALF_ROPE_DIM, 1),
                    (1, 1, 1),
                )
                q_rope_u8 = tle.dsa.insert_slice(
                    q_rope_u8,
                    tl.reshape(q_rope_odd_u8, (H, HALF_ROPE_DIM, 1)),
                    (0, 0, 1),
                    (H, HALF_ROPE_DIM, 1),
                    (1, 1, 1),
                )
            else:
                q_rope_u8 = tl.join(q_rope_even_u8, q_rope_odd_u8)
            tl.store(q_fp8 + q_pair_off, q_rope_u8)


@triton.jit
def _unpacked_kv_kernel(
    kv,
    k_cache,
    slot_mapping,
    position_ids,
    cos_sin_cache,
    fp8_scale,
    cache_block_size: tl.constexpr,
    k_cache_stride0,
    k_cache_stride1,
    pid_offset,
    total_programs,
    USE_TLE_LOAD: tl.constexpr,
):
    """Rotate, scale, encode, and insert one token's 512-byte KV record."""
    HEAD_DIM: tl.constexpr = 512
    NOPE_DIM: tl.constexpr = 448
    ROPE_DIM: tl.constexpr = 64
    HALF_ROPE_DIM: tl.constexpr = 32
    QUANT_BLOCK: tl.constexpr = 64
    NUM_NOPE_BLOCKS: tl.constexpr = NOPE_DIM // QUANT_BLOCK

    kv_token = tl.program_id(0).to(tl.int64) + pid_offset
    if kv_token < total_programs:
        kv_slot = tl.load(slot_mapping + kv_token)
        if kv_slot >= 0:
            kv_base = kv + kv_token * HEAD_DIM
            kv_block = kv_slot // cache_block_size
            kv_in_block = kv_slot % cache_block_size
            kv_cache_token = (
                k_cache + kv_block * k_cache_stride0 + kv_in_block * k_cache_stride1
            )
            kv_scale = 1.0 / tl.load(fp8_scale).to(tl.float32)

            kv_group = tl.arange(0, 8)
            kv_quant_col = tl.arange(0, QUANT_BLOCK)
            kv_quant_off = kv_group[:, None] * QUANT_BLOCK + kv_quant_col[None, :]
            kv_nope = _gm_load(kv_base + kv_quant_off, USE_TLE_LOAD).to(tl.float32)
            kv_nope_f32 = kv_nope * kv_scale
            kv_nope_u8 = _f32_to_e4m3_bits(kv_nope_f32)
            tl.store(
                kv_cache_token + kv_quant_off,
                kv_nope_u8,
                mask=(kv_group < NUM_NOPE_BLOCKS)[:, None],
            )

            kv_half = tl.arange(0, HALF_ROPE_DIM)
            kv_pair_off = kv_half[:, None] * 2 + tl.arange(0, 2)[None, :]
            kv_pair = _gm_load(kv_base + NOPE_DIM + kv_pair_off, USE_TLE_LOAD).to(
                tl.float32
            )
            kv_position = tl.load(position_ids + kv_token)
            kv_cs_base = cos_sin_cache + kv_position * ROPE_DIM
            kv_cos = _gm_load(kv_cs_base + kv_half, USE_TLE_LOAD)
            kv_sin = _gm_load(kv_cs_base + kv_half + HALF_ROPE_DIM, USE_TLE_LOAD)
            kv_even, kv_odd = tl.split(kv_pair)
            kv_new_even = kv_even * kv_cos - kv_odd * kv_sin
            kv_new_odd = kv_even * kv_sin + kv_odd * kv_cos
            kv_even_u8 = _f32_to_e4m3_bits(kv_new_even * kv_scale)
            kv_odd_u8 = _f32_to_e4m3_bits(kv_new_odd * kv_scale)
            tl.store(
                kv_cache_token + NOPE_DIM + kv_pair_off,
                tl.join(kv_even_u8, kv_odd_u8),
            )


# ---------------------------------------------------------------------------
# Host Validation and Launch Selection
# ---------------------------------------------------------------------------


class _Tensors(NamedTuple):
    """Input and output references shared by validation and all launch paths."""

    q: torch.Tensor
    kv: torch.Tensor
    q_fp8: torch.Tensor
    k_cache: torch.Tensor
    slot_mapping: torch.Tensor
    position_ids: torch.Tensor
    cos_sin_cache: torch.Tensor
    fp8_scale: torch.Tensor
    q_fp8_scale_inv: torch.Tensor

    def validate(self, cache_block_size: int) -> None:
        q, kv, q_fp8, k_cache = self.q, self.kv, self.q_fp8, self.k_cache
        for name, tensor in zip(self._fields, self):
            assert isinstance(tensor, torch.Tensor), f"{name} must be a torch.Tensor"
            assert tensor.device.type == "npu", f"{name} must be an NPU tensor"
            assert tensor.device == q.device, f"{name} must be on the same device as q"

        assert q.dim() == 3 and q.shape[2] == 512
        num_tokens = q.shape[0]
        assert q.is_contiguous() and kv.is_contiguous() and q_fp8.is_contiguous()
        assert q.dtype == kv.dtype and q.dtype in (torch.float16, torch.bfloat16)
        assert kv.shape == (num_tokens, 512) and q_fp8.shape == q.shape
        assert q_fp8.dtype == k_cache.dtype == torch.uint8

        assert k_cache.dim() == 3 and k_cache.stride(2) == 1
        assert k_cache.shape[1:] == (cache_block_size, 512)
        assert isinstance(cache_block_size, int) and cache_block_size > 0
        assert self.slot_mapping.dim() == 1 and self.slot_mapping.is_contiguous()
        assert self.slot_mapping.dtype == torch.int64
        assert self.slot_mapping.numel() <= num_tokens

        positions, table = self.position_ids, self.cos_sin_cache
        assert positions.shape == (num_tokens,) and positions.is_contiguous()
        assert positions.dtype == torch.int64
        assert table.dim() == 2 and table.shape[1] == 64
        assert table.dtype == torch.float32 and table.is_contiguous()
        for scale in (self.fp8_scale, self.q_fp8_scale_inv):
            assert scale.dtype == torch.float32 and scale.numel() == 1

    def can_pack(self) -> bool:
        """Packed addressing assumes dense pages and valid two-element views."""
        if not self.k_cache.is_contiguous():
            return False
        for tensor in (self.q, self.kv, self.q_fp8, self.k_cache):
            # PyTorch also checks the strides of singleton dimensions.
            if tensor.storage_offset() % 2 or any(s % 2 for s in tensor.stride()[:-1]):
                return False
        return True


def _launch_unified(tensors: _Tensors, eps, cache_block_size, apply_q_norm, num_cores):
    num_tokens, num_heads, _ = tensors.q.shape
    num_tokens_insert = tensors.slot_mapping.numel()
    br = _choose_adaptive_br(num_tokens, num_heads, num_cores, _UNIFIED_Q_MAX_BR)
    total_tasks = (
        num_tokens * (num_heads // br) if num_heads > 0 else 0
    ) + num_tokens_insert
    cache_i16 = tensors.k_cache.view(torch.int16)
    common_args = (
        tensors.q.view(torch.int32),
        tensors.q_fp8.view(torch.int16),
        tensors.kv.view(torch.int32),
        cache_i16,
        tensors.slot_mapping,
        tensors.position_ids,
        tensors.cos_sin_cache,
        tensors.fp8_scale,
        tensors.q_fp8_scale_inv,
        float(eps),
        num_tokens,
        num_tokens_insert,
        cache_i16.stride(0),
    )
    common_meta = dict(
        H=num_heads,
        BR=br,
        cache_block_size=cache_block_size,
        APPLY_Q_NORM=bool(apply_q_norm),
        IS_BF16=int(tensors.q.dtype == torch.bfloat16),
        USE_TLE_LOAD=_USE_TLE_LOAD,
    )
    if total_tasks <= num_cores:
        _unified_small_single_kernel[(total_tasks,)](
            tensors.q.view(torch.int32),
            tensors.q_fp8.view(torch.int16),
            tensors.kv.view(torch.int32),
            cache_i16,
            tensors.slot_mapping,
            tensors.position_ids,
            tensors.cos_sin_cache,
            tensors.fp8_scale,
            tensors.q_fp8_scale_inv,
            float(eps),
            num_tokens,
            cache_i16.stride(0),
            **common_meta,
            num_warps=1,
            num_stages=1,
            multibuffer=False,
        )
        return
    _unified_small_kernel[(num_cores,)](
        *common_args,
        **common_meta,
        **_pipe_launch(
            1,
            False,
            allow_pipeline=(total_tasks <= _INT32_MAX),
        ),
    )


def _launch_q(tensors: _Tensors, eps, apply_q_norm, num_cores, packed):
    num_tokens, num_heads, _ = tensors.q.shape
    if not packed:
        # Each program loops over all heads of a token.
        heads_per_program = _choose_adaptive_br(
            num_tokens, num_heads, 1, _UNPACKED_Q_MAX_HEADS
        )
        grid = min(num_tokens, num_cores * _UNPACKED_Q_PROGRAMS_PER_CORE)
        _unpacked_q_kernel[(grid,)](
            tensors.q,
            tensors.q_fp8,
            tensors.position_ids,
            tensors.cos_sin_cache,
            tensors.q_fp8_scale_inv,
            float(eps),
            num_heads,
            num_tokens,
            heads_per_program,
            bool(apply_q_norm),
            USE_TLE_LOAD=_USE_TLE_LOAD,
            USE_TLE_DSA=_USE_TLE_DSA,
            num_stages=1,
        )
        return

    br = _choose_adaptive_br(num_tokens, num_heads, num_cores, _LARGE_Q_MAX_BR)
    total_tiles = num_tokens * (num_heads // br)
    grid = (min(num_cores, total_tiles),)
    multibuffer = br <= 32
    is_bf16 = tensors.q.dtype == torch.bfloat16
    q_args = (
        tensors.q.view(torch.int32),
        tensors.q_fp8.view(torch.int16),
        tensors.position_ids,
        tensors.cos_sin_cache,
        tensors.q_fp8_scale_inv,
        float(eps),
        num_tokens,
    )
    if not is_bf16 and num_heads < 128:
        max_p = tensors.cos_sin_cache.shape[0]
        raw_kw = dict(
            H=num_heads,
            BR=br,
            MAX_P=max_p,
            APPLY_Q_NORM=bool(apply_q_norm),
            USE_TLE_LOAD=_USE_TLE_LOAD,
        )
        probe_key = (
            tensors.q.device,
            "q_4blk_fp16",
            num_heads,
            br,
            max_p,
            bool(apply_q_norm),
        )
        if _use_raw_kernel(
            tensors.q.device, probe_key, _q_4blk_fp16_raw_kernel, grid, q_args, raw_kw
        ):
            _q_4blk_fp16_raw_kernel[grid](*q_args, **raw_kw, **_RAW_LAUNCH)
            return
        _q_4blk_fp16_kernel[grid](
            *q_args,
            H=num_heads,
            BR=br,
            APPLY_Q_NORM=bool(apply_q_norm),
            USE_TLE_LOAD=_USE_TLE_LOAD,
            num_warps=1,
            num_stages=2 if multibuffer else 1,
            multibuffer=multibuffer,
        )
        return

    if _USE_TLE_PIPELINE and multibuffer and total_tiles <= _INT32_MAX:
        _q_3blk_pipelined_kernel[grid](
            *q_args,
            H=num_heads,
            BR=br,
            APPLY_Q_NORM=bool(apply_q_norm),
            IS_BF16=int(is_bf16),
            CONC_LOAD=int(not is_bf16 or num_heads >= 128),
            PIPE_STAGES=2,
            USE_TLE_LOAD=_USE_TLE_LOAD,
            num_warps=1,
        )
        return

    _q_3blk_kernel[grid](
        *q_args,
        H=num_heads,
        BR=br,
        APPLY_Q_NORM=bool(apply_q_norm),
        IS_BF16=int(is_bf16),
        CONC_LOAD=int(not is_bf16 or num_heads >= 128),
        USE_TLE_LOAD=_USE_TLE_LOAD,
        num_warps=1,
        num_stages=2 if multibuffer else 1,
        multibuffer=multibuffer,
    )


def _launch_kv(tensors: _Tensors, cache_block_size, num_cores, packed):
    num_tokens_insert = tensors.slot_mapping.numel()
    if not packed:
        # Round large grids to whole core groups within the launch limit.
        step = _MAX_PROGRAMS_PER_LAUNCH // num_cores * num_cores
        for pid_offset in range(0, num_tokens_insert, step):
            grid = min(step, num_tokens_insert - pid_offset)
            if grid > num_cores:
                grid = -(-grid // num_cores) * num_cores
            _unpacked_kv_kernel[(grid,)](
                tensors.kv,
                tensors.k_cache,
                tensors.slot_mapping,
                tensors.position_ids,
                tensors.cos_sin_cache,
                tensors.fp8_scale,
                cache_block_size,
                tensors.k_cache.stride(0),
                tensors.k_cache.stride(1),
                pid_offset,
                num_tokens_insert,
                USE_TLE_LOAD=_USE_TLE_LOAD,
                num_stages=1,
            )
        return

    bkv = _choose_kv_bkv(cache_block_size)
    num_tiles = (num_tokens_insert + bkv - 1) // bkv
    cache_i16 = tensors.k_cache.view(torch.int16)
    _kv_contig_batched_kernel[(min(num_cores, num_tiles),)](
        tensors.kv.view(torch.int32),
        cache_i16,
        tensors.slot_mapping,
        tensors.position_ids,
        tensors.cos_sin_cache,
        tensors.fp8_scale,
        cache_block_size=cache_block_size,
        k_cache_stride0_i16=cache_i16.stride(0),
        num_tokens_insert=num_tokens_insert,
        BKV=bkv,
        IS_BF16=int(tensors.kv.dtype == torch.bfloat16),
        USE_TLE_LOAD=_USE_TLE_LOAD,
        num_warps=1,
        num_stages=1,
        multibuffer=False,
    )


def fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_fp8_insert(
    q: torch.Tensor,
    kv: torch.Tensor,
    q_fp8: torch.Tensor,
    k_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    position_ids: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    fp8_scale: torch.Tensor,
    q_fp8_scale_inv: torch.Tensor,
    eps: float,
    cache_block_size: int,
    apply_q_norm: bool = True,
):
    """Apply Q norm/RoPE and KV RoPE, then store external-scale E4M3 bytes."""
    tensors = _Tensors(
        q,
        kv,
        q_fp8,
        k_cache,
        slot_mapping,
        position_ids,
        cos_sin_cache,
        fp8_scale,
        q_fp8_scale_inv,
    )
    tensors.validate(cache_block_size)
    num_tokens, num_heads, _ = q.shape
    num_tokens_insert = slot_mapping.numel()
    if num_tokens == 0 or (num_heads == 0 and num_tokens_insert == 0):
        return

    device_index = q.device.index
    if device_index is None:
        device_index = torch.npu.current_device()
    num_cores = _vector_core_count(device_index)
    packed = tensors.can_pack()

    with torch.npu.device(device_index):
        if packed and num_tokens <= _UNIFIED_MAX_TOKENS:
            _launch_unified(tensors, eps, cache_block_size, apply_q_norm, num_cores)
            return

        # Q covers every token. Only the prefix with slot mappings updates KV.
        if num_heads:
            _launch_q(tensors, eps, apply_q_norm, num_cores, packed)
        if num_tokens_insert:
            _launch_kv(tensors, cache_block_size, num_cores, packed)


__all__ = ["fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_fp8_insert"]
