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

"""Ascend specialization for the full BF16 fused_q workload.

Uses a 128-lane FP16/INT16 E4M3FN software encoder (avoiding BiShengHIR int16
comparison scalarization), packed INT32->INT16 MQA/NoPE paths (eliminating the
int16->uint8 narrow-cast bottleneck on Ascend 910B), and FlagTree TLE primitives
(`tle.load`, `tle.dsa.pipeline`, and CANN >= 9.1.0 gated `tle.dsa.ascend.raw`).
Uses a single unified launch for small/medium workloads (N <= 96, and N <= 384
with H >= 32) and three specialized split launches otherwise. Fixed schedules
do not autotune.
"""

import logging
import os
import re
import sys
from contextlib import ExitStack, redirect_stderr, redirect_stdout
from functools import lru_cache
from pathlib import Path
from subprocess import CalledProcessError
from tempfile import TemporaryFile
from threading import Lock

import torch
import triton
import triton.language as tl
from triton.compiler import errors as compiler_errors

from flaggems_vllm.runtime import torch_device_fn
from flaggems_vllm.utils.triton_version_utils import has_triton_tle_attrs

logger = logging.getLogger(__name__)


try:
    import triton.experimental.tle.language as tle
except ImportError:
    try:
        import triton.experimental.tle as tle
    except ImportError:
        tle = None

_USE_TLE_LOAD = has_triton_tle_attrs(("load",))
_USE_TLE_PIPELINE = has_triton_tle_attrs(("dsa.pipeline",))

_DEFAULT_PROGRAMS = 40
_SUPPORTED_HEADS = (16, 32, 64)
_INDEX_HEADS = 32
_INDEX_DIM = 128
_NOPE_DIM = 512
_ROPE_DIM = 64
_MAX_POS = 16384

_MIN_RAW_CANN_VERSION = (9, 1, 0)
_RAW_MODE_ENV = "FLAG_GEMS_ASCEND_FUSED_Q_RAW"
_RAW_LAUNCH = dict(num_warps=4, num_stages=1, multibuffer=False, use_bytecode=False)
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


@lru_cache(maxsize=1)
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
    mode = os.getenv(_RAW_MODE_ENV, "auto")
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
        raise RuntimeError(f"fused_q requires tle.dsa.ascend.raw: {error}")
    return False


# ---------------------------------------------------------------------------
# Shared Triton / FlagTree TLE Tile Primitives
# ---------------------------------------------------------------------------


@triton.jit
def _enc_f16_slim_i16(values):
    """FP32 -> OCP E4M3FN code in signed int16 [0..255] via 128-lane FP16/INT16.

    Uses native float16 comparison for the normal/subnormal boundary and vector
    int16 minimum for saturation so BiShengHIR keeps every op vectorized.
    """
    v16 = values.to(tl.float16)
    abs16 = tl.abs(v16)
    mag16 = abs16.to(tl.int16, bitcast=True)
    normal_i16 = (mag16 - tl.full((), 0x1FC1, tl.int16)) >> tl.full((), 7, tl.int16)
    # At 2.0, FP16 ULP is 2**-9 (E4M3FN subnormal step), rounding ties-to-even.
    sub_i16 = (abs16 + tl.full((), 2.0, tl.float16)).to(
        tl.int16, bitcast=True
    ) - tl.full((), 0x4000, tl.int16)
    code_f16 = tl.where(
        abs16 >= tl.full((), 0.015625, tl.float16),
        normal_i16.to(tl.float16, bitcast=True),
        sub_i16.to(tl.float16, bitcast=True),
    )
    code_i16 = tl.minimum(
        code_f16.to(tl.int16, bitcast=True), tl.full((), 127, tl.int16)
    )
    sign_i16 = (v16.to(tl.int16, bitcast=True) >> tl.full((), 8, tl.int16)) & tl.full(
        (), 128, tl.int16
    )
    return code_i16 | sign_i16


@triton.jit
def _encode_pair_i16(first, second):
    """Encode two FP32 tiles and pack into one INT16 tile (little-endian pair)."""
    qe = _enc_f16_slim_i16(first)
    qo = _enc_f16_slim_i16(second)
    return qe | (qo << tl.full((), 8, tl.int16))


@triton.jit
def _gm_load(ptr, USE_TLE_LOAD: tl.constexpr):
    if USE_TLE_LOAD:
        return tle.load(ptr, is_async=True)
    return tl.load(ptr)


@triton.jit
def _load_rope_cos_sin(
    CACHE,
    pos,
    half,
    R: tl.constexpr,
    cs0: tl.constexpr,
    MAX_P: tl.constexpr,
    USE_RAW: tl.constexpr,
    USE_TLE_LOAD: tl.constexpr,
):
    if USE_RAW:
        pos_i32 = pos.to(tl.int32)
        cos = tle.dsa.ascend.raw(
            "__builtin_gather_load",
            CACHE,
            pos_i32 * cs0 + half,
            bound=MAX_P * cs0,
            dim=0,
            src_stride=(1,),
            index_shape=(R // 2,),
            offsets=(0,),
            out=tl.full((R // 2,), 0, CACHE.dtype.element_ty),
        ).to(tl.float32)
        sin = tle.dsa.ascend.raw(
            "__builtin_gather_load",
            CACHE,
            pos_i32 * cs0 + (R // 2) + half,
            bound=MAX_P * cs0,
            dim=0,
            src_stride=(1,),
            index_shape=(R // 2,),
            offsets=(0,),
            out=tl.full((R // 2,), 0, CACHE.dtype.element_ty),
        ).to(tl.float32)
        return cos, sin
    cbase = CACHE + pos * cs0 + half
    cos = _gm_load(cbase, USE_TLE_LOAD).to(tl.float32)
    sin = _gm_load(cbase + R // 2, USE_TLE_LOAD).to(tl.float32)
    return cos, sin


@triton.jit
def _mqa_tile(
    POS,
    QPE_I32,
    QCACHE,
    OUT_I16,
    task,
    inv_scale,
    offsets,
    half,
    H: tl.constexpr,
    R: tl.constexpr,
    D: tl.constexpr,
    MAX_P: tl.constexpr,
    qs0_i32: tl.constexpr,
    qs1_i32: tl.constexpr,
    cs0: tl.constexpr,
    BR: tl.constexpr,
    USE_RAW: tl.constexpr,
    USE_TLE_LOAD: tl.constexpr,
):
    begin = task.to(tl.int64) * BR
    token = begin // H
    head_begin = begin % H
    pos = tl.load(POS + token)
    cos, sin = _load_rope_cos_sin(
        QCACHE, pos, half, R, cs0, MAX_P, USE_RAW, USE_TLE_LOAD
    )
    cos_s = cos * inv_scale
    sin_s = sin * inv_scale
    q_base = QPE_I32 + token * qs0_i32 + head_begin * qs1_i32
    packed = _gm_load(
        q_base + offsets[:, None] * qs1_i32 + half[None, :],
        USE_TLE_LOAD,
    )
    x_e = (packed << tl.full((), 16, tl.int32)).to(tl.float32, bitcast=True)
    x_o = (packed & tl.full((), -65536, tl.int32)).to(tl.float32, bitcast=True)
    first = x_e * cos_s[None, :] - x_o * sin_s[None, :]
    second = x_o * cos_s[None, :] + x_e * sin_s[None, :]
    out_stride_i16: tl.constexpr = (D + R) // 2
    out_off_i16: tl.constexpr = D // 2
    tl.store(
        OUT_I16
        + (begin + offsets[:, None]) * out_stride_i16
        + out_off_i16
        + half[None, :],
        _encode_pair_i16(first, second),
    )


@triton.jit
def _indexer_u8_tile(
    POS,
    INDEX,
    ICACHE,
    WEIGHTS,
    IQOUT,
    IWOUT,
    task,
    combined_scale,
    offsets,
    half,
    col64,
    IH: tl.constexpr,
    R: tl.constexpr,
    ID: tl.constexpr,
    MAX_P: tl.constexpr,
    ics0: tl.constexpr,
    BR: tl.constexpr,
    USE_RAW: tl.constexpr,
    USE_TLE_LOAD: tl.constexpr,
):
    begin = task.to(tl.int64) * BR
    token = begin // IH
    pos = tl.load(POS + token)
    cos, sin = _load_rope_cos_sin(
        ICACHE, pos, half, R, ics0, MAX_P, USE_RAW, USE_TLE_LOAD
    )
    ibase = INDEX + (begin + offsets[:, None]) * ID
    left = _gm_load(ibase + half[None, :], USE_TLE_LOAD).to(tl.float32)
    right = _gm_load(ibase + (R // 2) + half[None, :], USE_TLE_LOAD).to(tl.float32)
    tail = _gm_load(ibase + R + col64[None, :], USE_TLE_LOAD).to(tl.float32)
    first = left * cos[None, :] - right * sin[None, :]
    second = right * cos[None, :] + left * sin[None, :]
    amax = tl.maximum(
        tl.maximum(tl.max(tl.abs(first), axis=1), tl.max(tl.abs(second), axis=1)),
        tl.max(tl.abs(tail), axis=1),
    )
    exp = tl.ceil(tl.log2(tl.div_rn(tl.maximum(amax, 1e-4), 448.0)))
    scale = tl.exp2(exp)
    inv_scale = tl.exp2(-exp)
    obase = IQOUT + (begin + offsets[:, None]) * ID
    tl.store(
        obase + half[None, :],
        _enc_f16_slim_i16(first * inv_scale[:, None]).to(tl.uint8),
    )
    tl.store(
        obase + (R // 2) + half[None, :],
        _enc_f16_slim_i16(second * inv_scale[:, None]).to(tl.uint8),
    )
    tl.store(
        obase + R + col64[None, :],
        _enc_f16_slim_i16(tail * inv_scale[:, None]).to(tl.uint8),
    )
    w = _gm_load(WEIGHTS + begin + offsets, USE_TLE_LOAD).to(tl.float32)
    tl.store(IWOUT + begin + offsets, w * scale * combined_scale)


@triton.jit
def _unified_indexer_tile(
    POS,
    INDEX_I32,
    ICACHE_I32,
    WEIGHTS,
    IQOUT_I16,
    IWOUT,
    local_task,
    combined_scale,
    offsets,
    q16,
    q32,
    IH: tl.constexpr,
    R: tl.constexpr,
    ID: tl.constexpr,
    ics0_i32: tl.constexpr,
    BR: tl.constexpr,
    USE_TLE_LOAD: tl.constexpr,
):
    ID_I32: tl.constexpr = ID // 2
    QTR: tl.constexpr = R // 4
    HALF: tl.constexpr = R // 2
    shift16 = tl.full((), 16, tl.int32)
    hi_mask = tl.full((), -65536, tl.int32)
    begin = local_task.to(tl.int64) * BR
    token = begin // IH
    pos = tl.load(POS + token)
    cbase = ICACHE_I32 + pos * ics0_i32
    cp = _gm_load(cbase + q16, USE_TLE_LOAD)
    sp = _gm_load(cbase + QTR + q16, USE_TLE_LOAD)
    cos_e = (cp << shift16).to(tl.float32, bitcast=True)
    cos_o = (cp & hi_mask).to(tl.float32, bitcast=True)
    sin_e = (sp << shift16).to(tl.float32, bitcast=True)
    sin_o = (sp & hi_mask).to(tl.float32, bitcast=True)
    ibase = INDEX_I32 + (begin + offsets[:, None]) * ID_I32
    lp = _gm_load(ibase + q16[None, :], USE_TLE_LOAD)
    rp = _gm_load(ibase + QTR + q16[None, :], USE_TLE_LOAD)
    tp = _gm_load(ibase + HALF + q32[None, :], USE_TLE_LOAD)
    l_e = (lp << shift16).to(tl.float32, bitcast=True)
    l_o = (lp & hi_mask).to(tl.float32, bitcast=True)
    r_e = (rp << shift16).to(tl.float32, bitcast=True)
    r_o = (rp & hi_mask).to(tl.float32, bitcast=True)
    t_e = (tp << shift16).to(tl.float32, bitcast=True)
    t_o = (tp & hi_mask).to(tl.float32, bitcast=True)
    f_e = l_e * cos_e[None, :] - r_e * sin_e[None, :]
    f_o = l_o * cos_o[None, :] - r_o * sin_o[None, :]
    s_e = r_e * cos_e[None, :] + l_e * sin_e[None, :]
    s_o = r_o * cos_o[None, :] + l_o * sin_o[None, :]
    amax_f = tl.max(tl.maximum(tl.abs(f_e), tl.abs(f_o)), axis=1)
    amax_s = tl.max(tl.maximum(tl.abs(s_e), tl.abs(s_o)), axis=1)
    amax_t = tl.max(tl.maximum(tl.abs(t_e), tl.abs(t_o)), axis=1)
    amax = tl.maximum(tl.maximum(amax_f, amax_s), amax_t)
    exp = tl.ceil(tl.log2(tl.div_rn(tl.maximum(amax, 1e-4), 448.0)))
    scale = tl.exp2(exp)
    inv_idx = tl.exp2(-exp)
    obase = IQOUT_I16 + (begin + offsets[:, None]) * ID_I32
    tl.store(
        obase + q16[None, :],
        _encode_pair_i16(f_e * inv_idx[:, None], f_o * inv_idx[:, None]),
    )
    tl.store(
        obase + QTR + q16[None, :],
        _encode_pair_i16(s_e * inv_idx[:, None], s_o * inv_idx[:, None]),
    )
    tl.store(
        obase + HALF + q32[None, :],
        _encode_pair_i16(t_e * inv_idx[:, None], t_o * inv_idx[:, None]),
    )
    w = _gm_load(WEIGHTS + begin + offsets, USE_TLE_LOAD).to(tl.float32)
    tl.store(IWOUT + begin + offsets, w * scale * combined_scale)


@triton.jit
def _nope_tile(
    NOPE_I32,
    OUT_I16,
    local_task,
    inv_scale,
    row_off,
    col_off,
    R: tl.constexpr,
    D: tl.constexpr,
    BR: tl.constexpr,
    BN_PAIR: tl.constexpr,
    USE_TLE_LOAD: tl.constexpr,
):
    D_PAIR: tl.constexpr = D // 2
    OUT_STRIDE_I16: tl.constexpr = (D + R) // 2
    cols_per_row: tl.constexpr = D_PAIR // BN_PAIR
    row_begin = (local_task // cols_per_row).to(tl.int64) * BR
    col_begin = (local_task % cols_per_row) * BN_PAIR
    packed = _gm_load(
        NOPE_I32
        + (row_begin + row_off[:, None]) * D_PAIR
        + col_begin
        + col_off[None, :],
        USE_TLE_LOAD,
    )
    # Encode even lane before materializing odd lane to keep peak FP32 UB low.
    qe = _enc_f16_slim_i16(
        (packed << tl.full((), 16, tl.int32)).to(tl.float32, bitcast=True) * inv_scale
    )
    qo = _enc_f16_slim_i16(
        (packed & tl.full((), -65536, tl.int32)).to(tl.float32, bitcast=True)
        * inv_scale
    )
    tl.store(
        OUT_I16
        + (row_begin + row_off[:, None]) * OUT_STRIDE_I16
        + col_begin
        + col_off[None, :],
        qe | (qo << tl.full((), 8, tl.int16)),
    )


# ---------------------------------------------------------------------------
# Entry Kernels (Pure Triton / `tle.dsa.pipeline` / `tle.dsa.ascend.raw`)
# ---------------------------------------------------------------------------


@triton.jit
def _mqa_packed_kernel(
    POS,
    QPE_I32,
    QCACHE,
    SCALE,
    OUT_I16,
    N: tl.constexpr,
    H: tl.constexpr,
    R: tl.constexpr,
    D: tl.constexpr,
    MAX_P: tl.constexpr,
    qs0_i32: tl.constexpr,
    qs1_i32: tl.constexpr,
    cs0: tl.constexpr,
    BR: tl.constexpr,
    PIPELINED: tl.constexpr,
    PIPE_STAGES: tl.constexpr,
    USE_RAW: tl.constexpr,
    USE_TLE_LOAD: tl.constexpr,
):
    tl.static_assert(H % BR == 0, "BR must divide H")
    inv_scale = tl.full((), 1.0, tl.float32) / tl.load(SCALE)
    offsets = tl.arange(0, BR).to(tl.int64)
    half = tl.arange(0, R // 2)
    total_tiles: tl.constexpr = N * H // BR
    if PIPELINED:
        for task in tle.dsa.pipeline(
            tl.program_id(0), total_tiles, tl.num_programs(0), num_stages=PIPE_STAGES
        ):
            _mqa_tile(
                POS,
                QPE_I32,
                QCACHE,
                OUT_I16,
                task,
                inv_scale,
                offsets,
                half,
                H,
                R,
                D,
                MAX_P,
                qs0_i32,
                qs1_i32,
                cs0,
                BR,
                USE_RAW,
                USE_TLE_LOAD,
            )
    else:
        for task in range(tl.program_id(0), total_tiles, tl.num_programs(0)):
            _mqa_tile(
                POS,
                QPE_I32,
                QCACHE,
                OUT_I16,
                task,
                inv_scale,
                offsets,
                half,
                H,
                R,
                D,
                MAX_P,
                qs0_i32,
                qs1_i32,
                cs0,
                BR,
                USE_RAW,
                USE_TLE_LOAD,
            )


@triton.jit
def _indexer_kernel(
    POS,
    INDEX,
    ICACHE,
    WEIGHTS,
    IQOUT,
    IWOUT,
    combined_scale,
    N: tl.constexpr,
    IH: tl.constexpr,
    R: tl.constexpr,
    ID: tl.constexpr,
    MAX_P: tl.constexpr,
    ics0: tl.constexpr,
    BR: tl.constexpr,
    PIPELINED: tl.constexpr,
    PIPE_STAGES: tl.constexpr,
    USE_RAW: tl.constexpr,
    USE_TLE_LOAD: tl.constexpr,
):
    tl.static_assert(IH % BR == 0, "BR must divide IH")
    offsets = tl.arange(0, BR).to(tl.int64)
    half = tl.arange(0, R // 2)
    col64 = tl.arange(0, R)
    total_tiles: tl.constexpr = N * IH // BR
    if PIPELINED:
        for task in tle.dsa.pipeline(
            tl.program_id(0), total_tiles, tl.num_programs(0), num_stages=PIPE_STAGES
        ):
            _indexer_u8_tile(
                POS,
                INDEX,
                ICACHE,
                WEIGHTS,
                IQOUT,
                IWOUT,
                task,
                combined_scale,
                offsets,
                half,
                col64,
                IH,
                R,
                ID,
                MAX_P,
                ics0,
                BR,
                USE_RAW,
                USE_TLE_LOAD,
            )
    else:
        for task in range(tl.program_id(0), total_tiles, tl.num_programs(0)):
            _indexer_u8_tile(
                POS,
                INDEX,
                ICACHE,
                WEIGHTS,
                IQOUT,
                IWOUT,
                task,
                combined_scale,
                offsets,
                half,
                col64,
                IH,
                R,
                ID,
                MAX_P,
                ics0,
                BR,
                USE_RAW,
                USE_TLE_LOAD,
            )


@triton.jit
def _nope_packed_kernel(
    NOPE_I32,
    SCALE,
    OUT_I16,
    N: tl.constexpr,
    H: tl.constexpr,
    R: tl.constexpr,
    D: tl.constexpr,
    BR: tl.constexpr,
    BN_PAIR: tl.constexpr,
    PIPELINED: tl.constexpr,
    PIPE_STAGES: tl.constexpr,
    USE_TLE_LOAD: tl.constexpr,
):
    D_PAIR: tl.constexpr = D // 2
    tl.static_assert(D_PAIR % BN_PAIR == 0, "BN_PAIR must divide D // 2")
    tl.static_assert((N * H) % BR == 0, "BR must divide N * H")
    inv_scale = tl.full((), 1.0, tl.float32) / tl.load(SCALE)
    total_tiles: tl.constexpr = (N * H // BR) * (D_PAIR // BN_PAIR)
    row_off = tl.arange(0, BR).to(tl.int64)
    col_off = tl.arange(0, BN_PAIR)
    if PIPELINED:
        for task in tle.dsa.pipeline(
            tl.program_id(0), total_tiles, tl.num_programs(0), num_stages=PIPE_STAGES
        ):
            _nope_tile(
                NOPE_I32,
                OUT_I16,
                task,
                inv_scale,
                row_off,
                col_off,
                R,
                D,
                BR,
                BN_PAIR,
                USE_TLE_LOAD,
            )
    else:
        for task in range(tl.program_id(0), total_tiles, tl.num_programs(0)):
            _nope_tile(
                NOPE_I32,
                OUT_I16,
                task,
                inv_scale,
                row_off,
                col_off,
                R,
                D,
                BR,
                BN_PAIR,
                USE_TLE_LOAD,
            )


@triton.jit
def _unified_step(
    POS,
    QPE_I32,
    QCACHE,
    INDEX_I32,
    ICACHE_I32,
    NOPE_I32,
    WEIGHTS,
    IQOUT_I16,
    IWOUT,
    OUT_I16,
    task,
    inv_scale,
    combined_scale,
    offsets,
    q16,
    q32,
    no_col_off,
    mqa_tiles: tl.constexpr,
    index_tiles: tl.constexpr,
    H: tl.constexpr,
    IH: tl.constexpr,
    R: tl.constexpr,
    ID: tl.constexpr,
    D: tl.constexpr,
    MAX_P: tl.constexpr,
    qs0_i32: tl.constexpr,
    qs1_i32: tl.constexpr,
    cs0: tl.constexpr,
    ics0_i32: tl.constexpr,
    BR: tl.constexpr,
    BN_PAIR: tl.constexpr,
    USE_TLE_LOAD: tl.constexpr,
):
    if task < mqa_tiles:
        _mqa_tile(
            POS,
            QPE_I32,
            QCACHE,
            OUT_I16,
            task,
            inv_scale,
            offsets,
            q32,
            H,
            R,
            D,
            MAX_P,
            qs0_i32,
            qs1_i32,
            cs0,
            BR,
            False,
            USE_TLE_LOAD,
        )
    elif task < mqa_tiles + index_tiles:
        _unified_indexer_tile(
            POS,
            INDEX_I32,
            ICACHE_I32,
            WEIGHTS,
            IQOUT_I16,
            IWOUT,
            task - mqa_tiles,
            combined_scale,
            offsets,
            q16,
            q32,
            IH,
            R,
            ID,
            ics0_i32,
            BR,
            USE_TLE_LOAD,
        )
    else:
        _nope_tile(
            NOPE_I32,
            OUT_I16,
            task - mqa_tiles - index_tiles,
            inv_scale,
            offsets,
            no_col_off,
            R,
            D,
            BR,
            BN_PAIR,
            USE_TLE_LOAD,
        )


@triton.jit
def _unified_fused_q_kernel(
    POS,
    QPE_I32,
    QCACHE,
    INDEX_I32,
    ICACHE_I32,
    NOPE_I32,
    SCALE,
    WEIGHTS,
    IQOUT_I16,
    IWOUT,
    OUT_I16,
    combined_scale,
    N: tl.constexpr,
    H: tl.constexpr,
    IH: tl.constexpr,
    R: tl.constexpr,
    ID: tl.constexpr,
    D: tl.constexpr,
    MAX_P: tl.constexpr,
    qs0_i32: tl.constexpr,
    qs1_i32: tl.constexpr,
    cs0: tl.constexpr,
    ics0_i32: tl.constexpr,
    BR: tl.constexpr,
    BN_PAIR: tl.constexpr,
    PIPELINED: tl.constexpr,
    PIPE_STAGES: tl.constexpr,
    USE_TLE_LOAD: tl.constexpr,
):
    D_PAIR: tl.constexpr = D // 2
    tl.static_assert(H % BR == 0 and IH % BR == 0, "BR must divide H and IH")
    tl.static_assert(D_PAIR % BN_PAIR == 0, "BN_PAIR must divide D // 2")
    inv_scale = tl.full((), 1.0, tl.float32) / tl.load(SCALE)
    mqa_tiles: tl.constexpr = N * H // BR
    index_tiles: tl.constexpr = N * IH // BR
    total: tl.constexpr = mqa_tiles + index_tiles + mqa_tiles * (D_PAIR // BN_PAIR)
    offsets = tl.arange(0, BR).to(tl.int64)
    q16 = tl.arange(0, R // 4)
    q32 = tl.arange(0, R // 2)
    no_col_off = tl.arange(0, BN_PAIR)
    if PIPELINED:
        for task in tle.dsa.pipeline(
            tl.program_id(0), total, tl.num_programs(0), num_stages=PIPE_STAGES
        ):
            _unified_step(
                POS,
                QPE_I32,
                QCACHE,
                INDEX_I32,
                ICACHE_I32,
                NOPE_I32,
                WEIGHTS,
                IQOUT_I16,
                IWOUT,
                OUT_I16,
                task,
                inv_scale,
                combined_scale,
                offsets,
                q16,
                q32,
                no_col_off,
                mqa_tiles,
                index_tiles,
                H,
                IH,
                R,
                ID,
                D,
                MAX_P,
                qs0_i32,
                qs1_i32,
                cs0,
                ics0_i32,
                BR,
                BN_PAIR,
                USE_TLE_LOAD,
            )
    else:
        for task in range(tl.program_id(0), total, tl.num_programs(0)):
            _unified_step(
                POS,
                QPE_I32,
                QCACHE,
                INDEX_I32,
                ICACHE_I32,
                NOPE_I32,
                WEIGHTS,
                IQOUT_I16,
                IWOUT,
                OUT_I16,
                task,
                inv_scale,
                combined_scale,
                offsets,
                q16,
                q32,
                no_col_off,
                mqa_tiles,
                index_tiles,
                H,
                IH,
                R,
                ID,
                D,
                MAX_P,
                qs0_i32,
                qs1_i32,
                cs0,
                ics0_i32,
                BR,
                BN_PAIR,
                USE_TLE_LOAD,
            )


# ---------------------------------------------------------------------------
# Static Scheduling & Host Entry Point
# ---------------------------------------------------------------------------


def _align_bf16_pairs(tensor: torch.Tensor) -> torch.Tensor:
    if (
        tensor.dtype == torch.bfloat16
        and tensor.ndim >= 2
        and tensor.stride(-1) == 1
        and tensor.shape[-1] % 2 == 0
        and (
            tensor.storage_offset() % 2 != 0
            or any(s % 2 != 0 for s in tensor.stride()[:-1])
        )
    ):
        return tensor.contiguous()
    return tensor


def _signature(inputs):
    return tuple((tuple(t.shape), tuple(t.stride()), t.dtype, t.device) for t in inputs)


@lru_cache(maxsize=16)
def _program_limit(device):
    properties = triton.runtime.driver.active.utils.get_device_properties(device.index)
    vector_cores = properties.get("num_vectorcore")
    if isinstance(vector_cores, int) and vector_cores > 0:
        return vector_cores
    return _DEFAULT_PROGRAMS


def _choose_unified_br(n: int, h: int) -> int:
    if n == 1 and h == 16:
        return 2
    if n <= 6:
        return 4
    if n <= 24:
        return 16 if h == 64 else 8
    if n <= 96:
        return 32 if h == 64 else 16
    return 32


def _pipe_launch(stages: int, multibuffer: bool) -> dict:
    if _USE_TLE_PIPELINE:
        return dict(PIPELINED=True, PIPE_STAGES=stages, num_warps=1)
    return dict(
        PIPELINED=False,
        PIPE_STAGES=1,
        num_warps=1,
        num_stages=2 if multibuffer else 1,
        multibuffer=multibuffer,
    )


@lru_cache(maxsize=128)
def _make_plan(signature, program_limit):
    positions, q_pe, q_cache, index_q, index_cache, nope, scale, weights = signature
    q_shape, q_stride, _, device = q_pe
    n, h, r = q_shape
    expected = (
        ((n,), torch.int64),
        ((n, h, _ROPE_DIM), torch.bfloat16),
        ((_MAX_POS, _ROPE_DIM), torch.bfloat16),
        ((n, _INDEX_HEADS, _INDEX_DIM), torch.bfloat16),
        ((_MAX_POS, _ROPE_DIM), torch.bfloat16),
        ((n, h, _NOPE_DIM), torch.bfloat16),
        (scale[0], torch.float32),
        ((n, _INDEX_HEADS), torch.float32),
    )
    for (shape, stride, dtype, tensor_device), (expected_shape, expected_dtype) in zip(
        signature, expected
    ):
        if shape != expected_shape or dtype != expected_dtype:
            raise ValueError(
                "Input shapes and dtypes must match the BF16 fused_q workload"
            )
        if tensor_device != device:
            raise ValueError("All fused_q inputs must be on the same NPU")
        if stride and stride[-1] != 1:
            raise ValueError("fused_q requires unit innermost strides")

    if (
        index_q[1] != (_INDEX_HEADS * _INDEX_DIM, _INDEX_DIM, 1)
        or nope[1] != (h * _NOPE_DIM, _NOPE_DIM, 1)
        or weights[1] != (_INDEX_HEADS, 1)
    ):
        raise ValueError("Indexer query, index weights and NoPE must be contiguous")

    mqa_rows = n * h
    index_rows = n * _INDEX_HEADS
    nope_pairs = _NOPE_DIM // 2
    if n <= 96 or (n <= 384 and h >= 32):
        br = _choose_unified_br(n, h)
        bn_pair = 128
        mb = br <= 16
        mqa_tiles = mqa_rows // br
        index_tiles = index_rows // br
        nope_tiles = mqa_tiles * (nope_pairs // bn_pair)
        grid = (min(program_limit, mqa_tiles + index_tiles + nope_tiles),)
        meta = dict(
            N=n,
            H=h,
            IH=_INDEX_HEADS,
            R=r,
            ID=_INDEX_DIM,
            D=_NOPE_DIM,
            MAX_P=_MAX_POS,
            qs0_i32=q_stride[0] // 2,
            qs1_i32=q_stride[1] // 2,
            cs0=q_cache[1][0],
            ics0_i32=index_cache[1][0] // 2,
            BR=br,
            BN_PAIR=bn_pair,
            USE_TLE_LOAD=_USE_TLE_LOAD,
            **_pipe_launch(2 if mb else 1, mb),
        )
        return "unified", (grid, meta)

    br_mqa = min(h, 64)
    br_idx = 32
    br_nope = 32 if mqa_rows % 32 == 0 else 16
    bn_pair = 256
    mb_nope = br_nope <= 16

    mqa_grid = (min(program_limit, mqa_rows // br_mqa),)
    idx_grid = (min(program_limit, index_rows // br_idx),)
    nope_tiles = (mqa_rows // br_nope) * (nope_pairs // bn_pair)
    nope_grid = (min(program_limit, nope_tiles),)
    mqa_meta = dict(
        N=n,
        H=h,
        R=r,
        D=_NOPE_DIM,
        MAX_P=_MAX_POS,
        qs0_i32=q_stride[0] // 2,
        qs1_i32=q_stride[1] // 2,
        cs0=q_cache[1][0],
        BR=br_mqa,
        USE_TLE_LOAD=_USE_TLE_LOAD,
    )
    idx_meta = dict(
        N=n,
        IH=_INDEX_HEADS,
        R=r,
        ID=_INDEX_DIM,
        MAX_P=_MAX_POS,
        ics0=index_cache[1][0],
        BR=br_idx,
        USE_TLE_LOAD=_USE_TLE_LOAD,
    )
    nope_meta = dict(
        N=n,
        H=h,
        R=r,
        D=_NOPE_DIM,
        BR=br_nope,
        BN_PAIR=bn_pair,
        USE_TLE_LOAD=_USE_TLE_LOAD,
        **_pipe_launch(2, mb_nope),
    )
    return (
        "split",
        (
            (mqa_grid, mqa_meta, _pipe_launch(2, True)),
            (idx_grid, idx_meta, _pipe_launch(2, True)),
            (nope_grid, nope_meta),
        ),
    )


def _launch_with_raw_fallback(device, probe_key, kernel, args, launch):
    grid, meta, std_launch = launch
    raw_kw = dict(meta, PIPELINED=False, PIPE_STAGES=1, USE_RAW=True)
    if _use_raw_kernel(device, probe_key, kernel, grid, args, raw_kw):
        kernel[grid](*args, **raw_kw, **_RAW_LAUNCH)
    else:
        kernel[grid](*args, **meta, USE_RAW=False, **std_launch)


def fused_q(
    positions,
    q_pe,
    q_pe_cos_sin_cache,
    index_q,
    index_q_cos_sin_cache,
    ql_nope,
    q_scale,
    index_weights,
    index_weights_softmax_scale,
    index_weights_head_scale,
    has_indexer=True,
    index_rope_interleave=False,
    quantize_mqa=True,
):
    """Return indexer FP8, FP32 weights and packed MQA FP8 on Ascend.

    The Ascend specialization supports the default quantized, NeoX indexer
    configuration. Positions must be within both RoPE caches and q_scale
    must be finite and positive.
    """
    logger.debug("GEMS_ASCEND FUSED_Q")
    if not has_indexer or index_rope_interleave or not quantize_mqa:
        raise NotImplementedError(
            "Ascend fused_q requires the default quantized indexer mode"
        )
    device = q_pe.device
    if device.type != "npu":
        raise ValueError("Ascend fused_q requires an NPU query")
    if q_pe.ndim != 3:
        raise ValueError("q_pe must have shape [N, H, 64]")
    n, h, r = q_pe.shape
    if n <= 0 or h not in _SUPPORTED_HEADS or r != _ROPE_DIM:
        raise NotImplementedError(
            "Ascend fused_q requires N > 0 and H=16, 32 or 64 with RoPE=64"
        )
    raw_inputs = (
        positions,
        q_pe,
        q_pe_cos_sin_cache,
        index_q,
        index_q_cos_sin_cache,
        ql_nope,
        q_scale,
        index_weights,
    )
    if any(t is None for t in raw_inputs):
        raise ValueError("All eight fused_q tensors are required in the default mode")
    if q_scale.numel() != 1:
        raise ValueError("q_scale must contain one FP32 value")

    with torch_device_fn.device(device):
        q_pe_aligned = _align_bf16_pairs(q_pe)
        idx_cache_aligned = _align_bf16_pairs(index_q_cos_sin_cache)
        inputs = (
            positions,
            q_pe_aligned,
            q_pe_cos_sin_cache,
            index_q,
            idx_cache_aligned,
            ql_nope,
            q_scale,
            index_weights,
        )
        route, launches = _make_plan(_signature(inputs), _program_limit(device))
        index_out = torch.empty(index_q.shape, dtype=torch.float8_e4m3fn, device=device)
        weights_out = torch.empty(
            index_weights.shape, dtype=torch.float32, device=device
        )
        mqa_out = torch.empty(
            (n, h, _NOPE_DIM + _ROPE_DIM), dtype=torch.float8_e4m3fn, device=device
        )
        iq_u8 = index_out.view(torch.uint8)
        mqa_i16 = mqa_out.view(torch.uint8).view(torch.int16)
        q_pe_i32 = q_pe_aligned.view(torch.int32)
        ql_nope_i32 = ql_nope.view(torch.int32)
        combined_scale = float(index_weights_softmax_scale) * float(
            index_weights_head_scale
        )

        if route == "unified":
            grid, meta = launches
            _unified_fused_q_kernel[grid](
                positions,
                q_pe_i32,
                q_pe_cos_sin_cache,
                index_q.view(torch.int32),
                idx_cache_aligned.view(torch.int32),
                ql_nope_i32,
                q_scale,
                index_weights,
                iq_u8.view(torch.int16),
                weights_out,
                mqa_i16,
                combined_scale,
                **meta,
            )
        else:
            mqa_launch, idx_launch, nope_launch = launches
            _launch_with_raw_fallback(
                device,
                ("mqa_raw", device, n, h),
                _mqa_packed_kernel,
                (positions, q_pe_i32, q_pe_cos_sin_cache, q_scale, mqa_i16),
                mqa_launch,
            )
            _launch_with_raw_fallback(
                device,
                ("idx_raw", device, n, h),
                _indexer_kernel,
                (
                    positions,
                    index_q,
                    idx_cache_aligned,
                    index_weights,
                    iq_u8,
                    weights_out,
                    combined_scale,
                ),
                idx_launch,
            )
            nope_grid, nope_meta = nope_launch
            _nope_packed_kernel[nope_grid](
                ql_nope_i32,
                q_scale,
                mqa_i16,
                **nope_meta,
            )
    return index_out, weights_out, mqa_out


__all__ = ["fused_q"]
