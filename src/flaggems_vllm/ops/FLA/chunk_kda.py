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

"""BT=16 inference kernels for KDA prefill.

Three forward paths with identical semantics share one public entry, ``chunk_kda``:

* Strict TLE path (``chunk_kda_fwd_infer_strict_tle``): optimized for the
  production KDA shape and its narrower input constraints.
* Generic TLE path (``chunk_kda_fwd_infer``): TMA-accelerated,
  warp-specialized fused kernels for the wider supported input set.
* Triton fallback (``chunk_kda_fwd_infer_triton``): portable plain-Triton
  kernels used when TLE is unavailable (e.g. CI).

``chunk_kda`` validates inputs first, then dispatches: strict TLE when its
constraints are satisfied, generic TLE otherwise, and finally Triton. Set
``FLAGGEMS_CHUNK_KDA_BACKEND`` to ``strict_tle``, ``tle``, or ``triton`` to
force a backend; the default is ``auto``.

``chunk_kda_with_fused_gate_fwd`` and ``chunk_kda_fwd_with_cumulative_g`` are
FLA-compatible thin wrappers over ``chunk_kda_fwd_infer_triton``: they only
forward the matching ``use_*`` flags (plus ``cumulative_g`` for the latter) and
the state layout. ``fused_kda_gate_beta`` is the standalone gate (+beta)
activation pass used when a caller cannot fuse the activation into a consumer
kernel.
"""

from __future__ import annotations

import os

import torch
import triton
import triton.language as tl

from flaggems_vllm import runtime as _runtime
from flaggems_vllm.ops.FLA.index import prepare_chunk_indices, prepare_chunk_offsets
from flaggems_vllm.utils.triton_version_utils import has_triton_tle

try:
    from triton.tools.tensor_descriptor import TensorDescriptor
except ImportError:
    TensorDescriptor = None


def _f16_acc_mma_broken() -> bool:
    """Return True when the GPU backend rejects f16-accumulating MMA.

    MetaX MACA (C550 / MACA 3.x) lowers f32 (tf32) MMA and f16 MMA with an
    f32 accumulator, but not ``tl.dot(..., out_dtype=tl.float16)``. Every
    other backend keeps the original kernel.
    """
    env = os.environ.get("FG_KDA_F16_ACC_MMA_BROKEN")
    if env is not None and env.strip():
        return env.strip().lower() not in ("0", "false", "no")
    try:
        if torch.cuda.is_available():
            name = torch.cuda.get_device_name(0).upper()
            return "METAX" in name or "MACA" in name
    except Exception:  # noqa: BLE001
        return False
    return False


_F16_ACC_BROKEN = tl.constexpr(_f16_acc_mma_broken())


@triton.jit
def _dot_f16(a, b):
    # solve_tril squaring: f16 accumulate on CUDA, f32 accumulate on MACA.
    if _F16_ACC_BROKEN:
        acc = tl.dot(a, b).to(tl.float16)
    else:
        acc = tl.dot(a, b, out_dtype=tl.float16)
    return acc


def _device_shared_memory_kb() -> int | None:
    """Per-block shared memory (KB) of the current device, when it can be read.

    ``FG_KDA_MAX_SMEM_KB`` overrides the probe, which is handy on backends that
    do not expose the limit through ``torch.cuda.get_device_properties``.
    """
    raw = os.environ.get("FG_KDA_MAX_SMEM_KB")
    if raw:
        try:
            return int(raw)
        except ValueError:
            pass
    try:
        if not torch.cuda.is_available():
            return None
        props = torch.cuda.get_device_properties(torch.cuda.current_device())
    except Exception:  # noqa: BLE001
        return None
    for name in (
        "shared_memory_per_block_optin",
        "shared_memory_per_block",
        "shared_memory_per_multiprocessor",
    ):
        value = getattr(props, name, None)
        if value:
            return int(value) // 1024
    # Some vendor builds expose no shared-memory field; fall back to the known
    # 64 KB per-block limit of the MetaX MACA devices.
    if _is_maca_device():
        return 64
    return None


def _is_hcu_device() -> bool:
    """True on Hygon HCU (DCU) devices, which report a ``BW`` product name."""
    if not torch.cuda.is_available():
        return False
    try:
        name = torch.cuda.get_device_name(0).upper()
    except Exception:  # noqa: BLE001
        return False
    return name.startswith("BW") or "HCU" in name


def _is_musa_device() -> bool:
    """True on Moore Threads MUSA devices.

    ``torch.cuda`` is not aliased to the MUSA runtime on that stack, so the
    device has to be detected through ``torch_musa``; on every other backend
    the import fails and this is a cheap ``False``.
    """
    try:
        import torch_musa  # noqa: F401  (registers the torch.musa namespace)
    except Exception:  # noqa: BLE001
        return False
    musa = getattr(torch, "musa", None)
    try:
        return bool(musa is not None and musa.is_available())
    except Exception:  # noqa: BLE001
        return False


def _prefer_v_first_state() -> bool:
    """Whether to keep the running state V-first.

    NVIDIA gains ~35% from the V-first layout (no transposed 64 x BV tile in the
    serial loop).  Other backends can opt in with ``FG_KDA_STATE_V_FIRST=1``.
    """
    raw = os.environ.get("FG_KDA_STATE_V_FIRST", "").strip()
    if raw:
        return raw.lower() not in ("0", "false", "no")
    return _is_nvidia_device()


def _is_maca_device() -> bool:
    """True on MetaX C550 (MACA) devices, where tuning differs from NVIDIA."""
    if not torch.cuda.is_available():
        return False
    try:
        name = torch.cuda.get_device_name(0).upper()
    except Exception:  # noqa: BLE001
        return False
    return "METAX" in name or "MACA" in name


def _is_ppu_device() -> bool:
    """True on T-Head PPU devices (``PPU-ZW810E``)."""
    if not torch.cuda.is_available():
        return False
    try:
        name = torch.cuda.get_device_name(0).upper()
    except Exception:  # noqa: BLE001
        return False
    return name.startswith("PPU") or "ZW810" in name


def _is_ascend_like() -> bool:
    """True when the process runs on the CANN/Ascend stack."""
    if os.environ.get("ASCEND_HOME_PATH") or os.environ.get("ASCEND_OPP_PATH"):
        return True
    npu = getattr(torch, "npu", None)
    try:
        return bool(npu is not None and npu.is_available())
    except Exception:  # noqa: BLE001
        return False


# ``_kda_intra32_a_diag_kernel`` is one 16x16 diagonal block per program, i.e.
# two 16x16xK f32 dots over 4096 tiny programs at T=8192, H=8.  Two warps beat
# the historical four by 31.7% on the kernel and 4.9% on the fused entry on the
# PPU, at bit-identical output (see ppu_diagwarp/REPORT.md); the override only
# ever applies there and returns exactly the historical ``num_warps=4``
# everywhere else, so every other backend keeps the launch it had.
_IS_PPU = _is_ppu_device()
_DIAG_WARPS = 2
_DIAG_STAGES = 0  # 0 keeps the backend's default stage count


def _kda_diag_launch_kwargs(num_warps=4):
    """Launch keywords for the intra diag kernel (warps PPU-only).

    Off the PPU this returns the caller's ``num_warps`` unchanged, so every
    other backend keeps the launch it had.  ``FG_KDA_DIAG_WARPS`` and
    ``FG_KDA_DIAG_STAGES`` are measurement knobs, the same way
    ``FG_KDA_INTRA_*`` pins the intra autotune space.
    """
    if not _IS_PPU:
        return {"num_warps": num_warps}
    warps = int(os.environ.get("FG_KDA_DIAG_WARPS", "") or _DIAG_WARPS)
    stages = int(os.environ.get("FG_KDA_DIAG_STAGES", "") or _DIAG_STAGES)
    kw = {"num_warps": warps}
    if stages:
        kw["num_stages"] = stages
    return kw


_PDL_CACHE: bool | None = None


def _pdl_enabled() -> bool:
    """Whether programmatic dependent launch is usable (Hopper+ on NVIDIA).

    vLLM's K3 gate kernel relies on ``gdc_wait``/``gdc_launch_dependents`` so a
    back-to-back launch can overlap with its predecessor.  Triton only exposes
    these primitives on the CUDA backend, so probe the attribute as well.
    Cached: probing costs a ``cudaGetDeviceProperties`` per call otherwise.
    """
    global _PDL_CACHE
    if _PDL_CACHE is not None:
        return _PDL_CACHE
    raw = os.environ.get("FG_KDA_PDL", "").strip()
    if raw.lower() in ("0", "false", "no"):
        _PDL_CACHE = False
        return _PDL_CACHE
    if not _is_nvidia_device():
        _PDL_CACHE = False
        return _PDL_CACHE
    try:
        if not hasattr(tl.extra, "cuda") or not hasattr(tl.extra.cuda, "gdc_wait"):
            _PDL_CACHE = False
            return _PDL_CACHE
        major, minor = torch.cuda.get_device_capability(0)
    except Exception:  # noqa: BLE001
        _PDL_CACHE = False
        return _PDL_CACHE
    _PDL_CACHE = major * 10 + minor >= 90
    return _PDL_CACHE


# MetaX C550 (MACA 3.x) has 64 KB of shared memory per block: at K=V=128 the
# full autotune space asks for 72 KB and the kernel is rejected with
# ``OutOfResources: out of resource: shared memory``. Narrow the tile/stage
# choices on small-SM devices; every other backend keeps the full space.
_SMEM_KB = _device_shared_memory_kb()
_SMALL_SMEM = _SMEM_KB is not None and _SMEM_KB < 100
_TLE_STATE_BVS = [32] if _SMALL_SMEM else [32, 64, 128]
# MetaX C550 measured best at BV=16 (64 KB SM, V=64: BV=16 gives 4 CTAs per
# head instead of 2); larger tiles also exceed the SM budget at K=V=128.
# Scoped to MACA by device name so other small-SM backends keep [32, 64].
# On the other backends BV=16 matters when there are few heads: the grid is
# (V / BV, N * HV) and eight heads at BV=64 leaves the GPU with 16 CTAs.  With
# BV=16 in the space the autotuner picks per shape; PPU measured 0.53x -> 1.08x
# on T=8192, H=8, D=128 fp16 while wide shapes keep BV=32/64.
# HCU/MACA parts have 64 KB of shared memory and were pinned to BV=16 as a
# safety measure, but BV=32 fits at K=V=128 and is worth 25-30% there:
# Hygon `T=8192 H=32 K=V=128` fp16 measures cumulative_g 1.304x and
# fused_gate 1.012x at BV=32/w=2/s=2 against 1.016x/0.841x at the best
# BV=16 cell, so the small parts get [16, 32] instead of a single tile.
_HO_BVS = [16, 32] if (_is_maca_device() or _is_hcu_device()) else [16, 32, 64]
_HO_WARPS = [2, 4]
# The C550 must run this pass unpipelined.  Pinned cells were re-checked by
# calling the same operator three times on the same input in one process:
# ``num_stages=2`` returned ratios 0.004231 / 0.072819 / 0.011009 on the same
# tensors (the outputs are not bitwise equal), and two further processes started
# from 0.072762 and 0.004232, while ``num_stages=1`` gave 0.004305 / 0.004231 /
# 0.004206 in each of three processes with every repeat bitwise identical.  So
# the drift is not a tolerable rounding difference of one cell, it is the stage
# pipeline miscompiling on this backend, and it also explains the spread of the
# C550 cumulative-g accuracy runs (0.013 to 0.078) recorded earlier.
_HO_STAGES = [1] if _is_maca_device() else [2, 3]
# How many 16-token chunks one program folds into a single loop iteration is
# chosen on the host (``_kda_fwd_h_o_triton``) from ``NT`` and the grid size; the
# kernel only needs the constexpr.  A bigger unroll hides the loop's
# load/latency bubble behind the previous iteration's dots, but it costs code
# size, so it only pays when the grid is small enough that the loop is the
# critical path.


def _is_nvidia_device() -> bool:
    """True when running on an NVIDIA GPU (used to pick tuning heuristics)."""
    if not torch.cuda.is_available():
        return False
    try:
        return "NVIDIA" in torch.cuda.get_device_name(0).upper()
    except Exception:  # noqa: BLE001
        return False


def _env_ints(name, default):
    # Comma-separated env override, mainly for tile/warp/stage sweeps.
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    return [int(x) for x in raw.split(",") if x.strip()]


if _is_musa_device() and 1 not in _HO_STAGES:
    # MUSA's software pipeliner costs more than it hides on this kernel.  At
    # ``T=8192 H=8 K=V=128`` the state pass runs BT=32 chunks over 256 serial
    # steps with two 64-wide state slices, and the pipeline prologue is paid
    # on every one of them: stage 1 measures 2.51 ms (cumulative_g) and
    # 2.65 ms (fused_gate) against 2.82 ms and 2.74 ms at stages 2-3, i.e. the
    # pipelined variants are 3-11% slower for byte-identical maths.  The
    # autotuner can only pick what it is offered, so add stage 1 to the space
    # here; on the other backends 2-3 still win and nothing changes.
    _HO_STAGES = [1] + list(_HO_STAGES)

_HO_BVS = _env_ints("FG_KDA_HO_BVS", _HO_BVS)
_HO_WARPS = _env_ints("FG_KDA_HO_WARPS", _HO_WARPS)
_HO_STAGES = _env_ints("FG_KDA_HO_STAGES", _HO_STAGES)
# The intra kernel has the largest autotune space (|BK| * |BV| * |warps| *
# |stages| configs, and every config is compiled and timed on device).  On a
# shared machine that turns a four-case sweep into thousands of compiles, so the
# space can be pinned from the environment the same way the h/o kernel's is.
# Defaults are unchanged: the full space is used unless the variables are set.
_INTRA_BKS = _env_ints("FG_KDA_INTRA_BKS", [16, 32] if _SMALL_SMEM else [16, 32, 64])
_INTRA_BVS = _env_ints("FG_KDA_INTRA_BVS", [16, 32] if _SMALL_SMEM else [16, 32, 64])
_INTRA_STAGES = _env_ints("FG_KDA_INTRA_STAGES", [1, 2] if _SMALL_SMEM else [1, 2, 4])
_INTRA_WARPS = _env_ints("FG_KDA_INTRA_WARPS", [1, 2, 4])

# MetaX C550 (MACA) miscompiles a couple of pipelining cells: the results drift
# by up to 5e-2 against the torch reference (limit 5e-3) and which test fails
# changes run to run, because ``triton.autotune`` re-times the space on every
# process and the wrong cells win on load.  Measured on the six shapes of
# ``tests/test_FLA/test_chunk_kda.py --quick`` that exercise varlen/GQA/state
# layouts: intra ``BK=32 BV=16 stages=1`` is wrong for every warp count, the
# state pass is wrong at ``BV=16`` for every cell except ``warps=2 stages=2``,
# and both passes at ``BV=16`` disagreed with the gated entry on the
# cumulative-g shape while the same call pinned at ``BV=32`` agreed to the last
# bit.  A 16-wide value tile is therefore out of the space on this backend.  The
# cells are dropped from the default space so the tuner can only pick maths that
# was verified; setting the ``FG_KDA_INTRA_*``/``FG_KDA_HO_*`` variables
# explicitly still installs the requested space verbatim (that is how the sweep
# above was produced).
#
# The stage dimension is the other half of the MACA miscompile: the h/o pass
# drifts at ``num_stages=3`` for both warp counts, and a later re-check showed
# ``num_stages=2`` drifting too (same input, three calls: 0.004231, 0.072819,
# 0.011009 -- see the note next to ``_HO_STAGES``), so the only exact cell on
# this backend is ``num_stages=1`` and ``_HO_STAGES`` above offers just that.
# A 2- or 3-pipelined cell listed in ``tune_configs.yaml`` is dropped by the
# same filter.
_INTRA_UNFILTERED = any(
    os.environ.get(name)
    for name in (
        "FG_KDA_INTRA_BKS",
        "FG_KDA_INTRA_BVS",
        "FG_KDA_INTRA_WARPS",
        "FG_KDA_INTRA_STAGES",
    )
)
_HO_UNFILTERED = any(
    os.environ.get(name)
    for name in ("FG_KDA_HO_BVS", "FG_KDA_HO_WARPS", "FG_KDA_HO_STAGES")
)


# Ascend keeps the intra pass in the vector core's UB and BiSheng refuses to
# spill: a cell over the on-chip budget fails to compile instead of running
# slower.  On CANN 9.2.1 / 910B4 the budget is 1,572,864 bits (192 KiB) and
# ``BK=64 BV=32`` with two pipelined stages asks for 2,245,632 bits, so
# ``test_chunk_kda_with_fused_gate_fwd`` went red on the ``[64-8-64-64]``
# fp16/bf16 and ``[1024-8-64-64]`` fp32 cases while the identical ops file
# passed on CANN 9.0.0.  ``triton.autotune`` benchmarks every cell it is
# offered and does not skip a cell that fails to compile, so one oversized
# config turns a correct space into a red test for every shape that reaches
# it.  Cells are therefore dropped from the space by a footprint estimate
# before they are offered; the estimate is a deliberately conservative proxy
# for the compiler's accounting (one set of tiles per pipeline stage, then 4x
# for the prologue and loop-carried copies).  1,572,864 bits is the 192 KiB UB
# of the 910B4 under CANN 9.2.1.
_NPU_UB_BITS = 1_572_864
_NPU_UB_SAFETY = 0.85


def _intra_cell_ub_bits(bk, bv, num_stages):
    # The intra kernel's chunk length is fixed at 16.  Per pipeline stage it
    # keeps six [BT, BK] f32 tiles (q/k/g/w/u plus the qg/kg pair), three
    # [BT, BV] tiles (v/o and the running value block) and the two [BT, BT]
    # dot fragments; 4 B per word, one set per stage, then the loop-carried
    # copies the compiler also counts.
    bt = 16
    words = 6 * (bt * bk) + 3 * (bt * bv) + 2 * (bt * bt)
    return words * 4 * max(1, num_stages) * 4 * 8


def _intra_cell_is_safe(bk, bv, num_warps, num_stages):
    if _INTRA_UNFILTERED:
        return True
    if _is_ascend_like():
        # Ascend keeps the intra pass in the vector core's UB and BiSheng
        # refuses to spill: a cell over the on-chip budget fails the compile
        # instead of running slower.  See ``_intra_cell_ub_bits``.
        return _intra_cell_ub_bits(bk, bv, num_stages) <= _NPU_UB_BITS * _NPU_UB_SAFETY
    if not _is_maca_device():
        return True
    # BV=16 also disagreed with the gated entry on the cumulative-g shape
    # (H=HV=4, D=64, T=512) while the same cell pinned as BV=32 agreed to the
    # last bit, so the 16-wide value tile is out of the space as well.
    return bv >= 32 and num_stages >= 2


def _ho_cell_is_safe(bv, num_warps, num_stages):
    if _HO_UNFILTERED or not _is_maca_device():
        return True
    return bv >= 32


_INTRA_CONFIGS = [
    triton.Config({"BK": bk, "BV": bv}, num_warps=num_warps, num_stages=num_stages)
    for bk in _INTRA_BKS
    for bv in _INTRA_BVS
    for num_warps in _INTRA_WARPS
    for num_stages in _INTRA_STAGES
    if _intra_cell_is_safe(bk, bv, num_warps, num_stages)
]
_HO_CONFIGS = [
    triton.Config({"BV": bv}, num_warps=num_warps, num_stages=num_stages)
    for bv in _HO_BVS
    for num_warps in _HO_WARPS
    for num_stages in _HO_STAGES
    if _ho_cell_is_safe(bv, num_warps, num_stages)
]


# Which (dtype, K, V, BT, UNROLL) h/o specialisations the Triton autotuner could
# not lower on this device.  ``PassManager::run failed`` is raised from
# ``make_ttgir`` when some cell of the space cannot be lowered for the given
# dtype/constexpr set: on the H100 pod an fp16 ``K = V = 128`` call raises there
# while the very same cells compile for bf16, and the autotuner raises instead of
# skipping the cell.  Those specialisations are served by the pinned 2-stage
# cell, which compiles and is numerically identical, so one failed tuning attempt
# does not abort the operator.  The Hopper fp16 case is recognised statically
# below, so a fresh process does not pay a doomed 12-cell tuning pass; the set
# also catches anything that only fails at run time.
_HO_PINNED_FALLBACK = set()

_SM90_NVIDIA_CACHE: bool | None = None


def _is_sm90_nvidia() -> bool:
    """True on an NVIDIA Hopper-class device (CUDA capability 9.0 or newer)."""
    global _SM90_NVIDIA_CACHE
    if _SM90_NVIDIA_CACHE is not None:
        return _SM90_NVIDIA_CACHE
    result = False
    if _is_nvidia_device():
        try:
            major, minor = torch.cuda.get_device_capability(0)
            result = major * 10 + minor >= 90
        except Exception:  # noqa: BLE001
            result = False
    _SM90_NVIDIA_CACHE = result
    return result


def _intra_config_is_safe(config):
    bk = config.kwargs.get("BK", _INTRA_BKS[0])
    bv = config.kwargs.get("BV", _INTRA_BVS[0])
    # A shared tune_configs.yaml also reaches backends whose built-in space is
    # deliberately narrower (small shared memory, 16-wide tiles that miscompile):
    # the file may only narrow the backend's own space, never widen it.
    if bk not in _INTRA_BKS or bv not in _INTRA_BVS:
        return False
    if config.num_warps not in _INTRA_WARPS:
        return False
    if config.num_stages not in _INTRA_STAGES:
        return False
    return _intra_cell_is_safe(bk, bv, config.num_warps, config.num_stages)


def _ho_config_is_safe(config):
    bv = config.kwargs.get("BV", _HO_BVS[0])
    if bv not in _HO_BVS:
        return False
    if config.num_warps not in _HO_WARPS:
        return False
    if config.num_stages not in _HO_STAGES:
        return False
    return _ho_cell_is_safe(bv, config.num_warps, config.num_stages)


def _tuned_configs(op_name, fallback, is_safe, pinned):
    """Autotune space from ``tune_configs.yaml``, defaulting to the built-in one.

    The backend configuration wins when the operator is registered there, but
    it only ever narrows the backend's own space: a cell that the backend's
    built-in space excludes (a 64-wide value tile on the HCU, a pipelining cell
    that miscompiles on MACA) is dropped even when the shared file lists it.
    An explicit ``FG_KDA_INTRA_*``/``FG_KDA_HO_*`` pin skips the file entirely,
    so a sweep still installs exactly the requested space.
    """
    if pinned:
        return list(fallback)
    try:
        configs = _runtime.get_tuned_config(op_name)
    except Exception:  # pragma: no cover - config loader is best effort
        configs = None
    if not configs:
        return list(fallback)
    safe = [config for config in configs if is_safe(config)]
    return safe or list(fallback)


_INTRA_TUNED_CONFIGS = _tuned_configs(
    "chunk_kda_intra", _INTRA_CONFIGS, _intra_config_is_safe, _INTRA_UNFILTERED
)
_HO_TUNED_CONFIGS = _tuned_configs(
    "chunk_kda_ho", _HO_CONFIGS, _ho_config_is_safe, _HO_UNFILTERED
)


def _plain_intra_space() -> list:
    """Autotune space for the two non-TLE intra-chunk kernels.

    The 36-cell Cartesian product is right for NVIDIA, but on Ascend every cell
    is its own BiSheng compile (about 8-9 s), so a single benchmark marker spent
    close to ten minutes compiling before it measured anything. Ascend keeps a
    two-cell space instead; ``FG_KDA_PLAIN_INTRA_CONFIGS="warps,stages,maxnreg;
    ..."`` installs an explicit space for a sweep, and every other backend keeps
    the historical product untouched.
    """
    raw = os.environ.get("FG_KDA_PLAIN_INTRA_CONFIGS", "").strip()
    cells = []
    if raw:
        for spec in raw.split(";"):
            parts = [part.strip() for part in spec.split(",")]
            if len(parts) != 3:
                continue
            reg = parts[2].lower()
            cells.append(
                (
                    int(parts[0]),
                    int(parts[1]),
                    None if reg in ("", "none") else int(reg),
                )
            )
        if cells:
            return [
                triton.Config({}, num_warps=warps, num_stages=stages, maxnreg=reg)
                for warps, stages, reg in cells
            ]
    if _is_ascend_like():
        return [triton.Config({}, num_warps=warps, num_stages=2) for warps in (2, 4)]
    return [
        triton.Config({}, num_warps=num_warps, num_stages=num_stages, maxnreg=maxnreg)
        for num_warps in [2, 4, 8]
        for num_stages in [2, 4, 8]
        for maxnreg in [None, 32, 64, 72]
    ]


_PLAIN_INTRA_CONFIGS = _plain_intra_space()

# The intra-chunk weights are A[t, s] = exp2(g[t] - g[s]), and there are two
# exact ways to evaluate them.  There is no run-time branch between them: the
# choice is made on the host and passed in as a constexpr, because the dispatch
# this replaces needed one and BiSheng 9.0.0 rejects it ("'arith.select' op
# failed to verify"), which used to leave the fused-gate case uncompilable on
# Ascend.
#
#   factorised  exp2(g) * exp2(-g), two tensor-core matmuls.  Only stays inside
#               f32 while |g| stays below ~128 in log2: past that exp2(-g) is
#               +inf and inf * 0 turns the whole block into NaN.  vLLM 0.25.x's
#               unbounded softplus gate and any large A_log reach that, while
#               vLLM itself stays finite because it never exponentiates the raw
#               cumsum.
#   difference  exp2(g[t] - g[s]) directly.  Bounded by 1 for every kept
#               (t >= s) pair whatever the span -- ``g`` is the running cumsum
#               of a decaying gate, so it decreases and the exponent is <= 0 --
#               but it is a broadcast product plus a reduction instead of a
#               matmul, which measured 3.2x the factorised form on a pinned
#               config, so it is only used where it is needed.
#
# FG_KDA_INTRA_FORM overrides the choice for measurement: "diff" forces the
# difference form everywhere, "fact" forces the factorised one even where it can
# overflow (it then reproduces the pre-change NaNs, which is the point).
_INTRA_FORM = os.environ.get("FG_KDA_INTRA_FORM", "").strip().lower() or "auto"
# MACA (C550) used to force the difference form here, on the strength of a
# report that the backend miscompiled the factorised form's chained ``exp2``
# factors (the same launch landing anywhere between 0.03x and 0.09x of the
# reference).  That report predates the portable gate row and the Triton
# raw-gate reconstruction: on the current kernels the factorised form is
# reproducible (50/50 bitwise-identical launches of the prod 8192/H=8/D=64
# tile, cross-form agreement 1.8e-4 against a 0.14 output scale), it passes the
# whole C550 accuracy matrix (5 repeats x 12 fwd + 12 fused cases, plus the 13
# cumulative-g cases), and it buys 15-20% on the fwd/cumg rows (fwd 8192 fp16
# 1.66 ms vs 2.00 ms).  The watchdog argument that used to justify skipping it
# does not apply: intra is chunk-local.  ``FG_KDA_INTRA_FORM=diff`` still
# restores the old form for measurement.

# Head-room the factorised form needs before exp2(-g) overflows; the run-time
# check this replaces used the same number.
_INTRA_SAFE_LOG2 = 120.0

# Two Triton passes (block-wise partials, then a tiny reduction) instead of a
# torch reduction: the production path must not call torch compute kernels
# (``NO_TORCH_COMPUTE_FALLBACK``), and ``torch.aminmax`` is also missing on some
# vendor builds.
_GATE_RANGE_BLOCK = 1024


@triton.jit
def _kda_gate_range_partial_kernel(g, lo, hi, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    o = pid * BLOCK + tl.arange(0, BLOCK)
    m = o < N
    x = tl.load(g + o, mask=m, other=0.0).to(tl.float32)
    tl.store(lo + pid, tl.min(tl.where(m, x, float("inf"))))
    tl.store(hi + pid, tl.max(tl.where(m, x, float("-inf"))))


@triton.jit
def _kda_gate_range_final_kernel(lo, hi, out, NB, BLOCK: tl.constexpr):
    acc_lo = float("inf")
    acc_hi = float("-inf")
    for base in range(0, NB, BLOCK):
        o = base + tl.arange(0, BLOCK)
        m = o < NB
        acc_lo = tl.minimum(acc_lo, tl.min(tl.load(lo + o, mask=m, other=float("inf"))))
        acc_hi = tl.maximum(
            acc_hi, tl.max(tl.load(hi + o, mask=m, other=float("-inf")))
        )
    tl.store(out + 0, acc_lo)
    tl.store(out + 1, acc_hi)


def _gate_range(g):
    """(min, max) of ``g`` as python floats: two launches plus one sync.

    ``out`` is read with a single ``tolist()``: two ``float(out[i])`` calls would
    each block on the stream, and on the H100 the second one costs another full
    round trip for a value that is already in the same 8-byte buffer.
    """
    g = g.contiguous()
    n = g.numel()
    if n == 0:
        return 0.0, 0.0
    nb = triton.cdiv(n, _GATE_RANGE_BLOCK)
    part_lo = torch.empty(nb, dtype=torch.float32, device=g.device)
    part_hi = torch.empty(nb, dtype=torch.float32, device=g.device)
    _kda_gate_range_partial_kernel[(nb,)](
        g, part_lo, part_hi, n, _GATE_RANGE_BLOCK, num_warps=4
    )
    out = torch.empty(2, dtype=torch.float32, device=g.device)
    _kda_gate_range_final_kernel[(1,)](part_lo, part_hi, out, nb, 1024, num_warps=4)
    lo, hi = out.tolist()
    return lo, hi


def _intra_span_is_bounded(g, lower_bound, bt, *, activate, cumulative, span_pt=None):
    """Whether the factorised intra form provably stays inside f32 here.

    ``activate`` is true when the kernel applies the gate activation itself, in
    which case ``lower_bound`` (if given) bounds every step and the chunk span
    follows from it.  Otherwise ``g`` arrives pre-computed and carries no
    metadata, so the bound is read off the data: one min/max reduction and one
    sync, the equivalent of the per-launch ``tl.max(-b_g)`` check the kernel used
    to do.  That sync is ~4% of the intra kernel at ``T=8192`` but a large
    fraction of it at ``T<=1024``, where the difference form would have cost
    less; the cases that activate the gate in-kernel never pay it.

    ``span_pt`` is the caller's already-measured bound (``max(-lo, hi)`` of the
    per-token gate, or ``hi - lo`` when ``cumulative``), passed down when the
    32-token dispatch had to read it anyway so the reduction is not repeated.
    """
    if _INTRA_FORM == "diff":
        return False
    if _INTRA_FORM == "fact":
        return True
    if activate:
        if lower_bound is None:
            # Unbounded softplus gate: A_log sets the per-step decay, and
            # nothing bounds it.
            return False
        # Every step is at most |lower_bound * g_scale| and a chunk sums BT of
        # them, so |g| never exceeds this.
        return bt * abs(float(lower_bound)) * RCP_LN2 <= _INTRA_SAFE_LOG2
    if span_pt is None:
        lo, hi = _gate_range(g)
        span_pt = (hi - lo) if cumulative else max(-lo, hi)
    if cumulative:
        # ``g`` is already the chunk-local log2 cumsum, so no chunk spans wider
        # than the whole tensor does.
        span = span_pt
    else:
        # ``g`` is the per-token log gate and the kernel cumsums BT of them.
        span = bt * RCP_LN2 * span_pt
    return span <= _INTRA_SAFE_LOG2


# Rows with less work than this (batch*heads*tokens) run the general intra form
# without measuring the gate span first: the sync that measurement costs is
# 0.07-0.2 ms on MetaX C550 (it grows with the gate's element count), and below
# this much work the factorised form does not save more than that.
_INTRA_SPAN_MIN_WORK = 16384


def _intra_form_bounded(
    g, lower_bound, bt, *, activate, cumulative, span_pt, t_len, n_bh
):
    """``_intra_span_is_bounded``, minus a sync the row cannot pay for.

    ``span_pt is None`` means nobody has measured the gate range yet, so the
    bound would cost one min/max reduction plus one device sync on the critical
    path; that sync measures 0.07 ms at ``T=1024 H=8`` and up to ~0.2 ms at
    ``T=1216 H=32`` on C550, because `_gate_range` walks the whole gate tensor.
    What the factorised form saves grows with the work in the launch, so below
    ``_INTRA_SPAN_MIN_WORK`` the general form wins by not measuring, even though
    it is the slower kernel once the launch is big enough.  Mid-sized rows are
    close to a wash either way (``T=1024 H=32``: factorised saves 0.155 ms,
    the measurement costs about as much).

    Measured on C550 (fp16, K=V=64, one row each, factorised versus general, fg
    ms): ``T=64 H=8`` 0.183 vs 0.184, ``T=384 H=8`` 0.219 vs 0.225, ``T=1024 H=8``
    0.333 vs 0.352, ``T=2048 H=8`` 0.511 vs 0.613, ``T=64 H=32`` 0.187 vs 0.193,
    ``T=512 H=32`` 0.301 vs 0.482, ``T=1024 H=32`` 0.570 vs 0.725, ``T=2048 H=32``
    0.839 vs 1.222.  The general form is always numerically valid, so skipping
    the measurement only moves the kernel shape, never the answer's contract.
    """
    if (
        _INTRA_FORM == "auto"
        and span_pt is None
        and not activate
        and t_len * n_bh < _INTRA_SPAN_MIN_WORK
    ):
        return False
    return _intra_span_is_bounded(
        g,
        lower_bound,
        bt,
        activate=activate,
        cumulative=cumulative,
        span_pt=span_pt,
    )


_TLE_REQUIRED_PRIMITIVES = frozenset(
    {
        "load",
        "pipe",
        "gpu.alloc",
        "gpu.copy",
        "gpu.local_ptr",
        "gpu.warp_specialize",
    }
)


def _tle_primitives_available() -> bool:
    try:
        import triton.experimental.tle as tle_api
    except ImportError:
        return False

    is_tle_supported = getattr(tle_api, "is_tle_supported", None)
    if not callable(is_tle_supported):
        return False
    try:
        return bool(is_tle_supported(tuple(_TLE_REQUIRED_PRIMITIVES)))
    except Exception:  # noqa: BLE001
        return False


if has_triton_tle(3, 6, 0):
    try:
        import triton.experimental.tle.language as tle

        HAS_TLE_KDA = _tle_primitives_available()
    except ImportError:
        tle = None
        HAS_TLE_KDA = False
else:
    tle = None
    HAS_TLE_KDA = False

__all__ = [
    "chunk_kda",
    "chunk_kda_fwd_with_cumulative_g",
    "chunk_kda_with_fused_gate_fwd",
    "fused_kda_gate",
    "fused_kda_gate_beta",
    "fused_kda_gate_chunk_cumsum",
]

# =============================================================================
# Shared helpers
# =============================================================================

RCP_LN2 = 1.4426950216
_BACKEND_ENV = "FLAGGEMS_CHUNK_KDA_BACKEND"
_BACKEND_ALIASES = {
    "auto": "auto",
    "strict": "strict_tle",
    "strict_tle": "strict_tle",
    "tle": "tle",
    "generic_tle": "tle",
    "triton": "triton",
    "triton_fuse": "triton",
}


def _chunk_kda_backend() -> str:
    value = os.environ.get(_BACKEND_ENV, "auto").strip().lower()
    try:
        return _BACKEND_ALIASES[value]
    except KeyError as exc:
        choices = ", ".join(sorted(_BACKEND_ALIASES))
        raise ValueError(
            f"invalid {_BACKEND_ENV}={value!r}; expected one of: {choices}"
        ) from exc


@triton.jit
def exp2(x):
    return tl.math.exp2(x.to(tl.float32))


def decay(x):
    """exp2 with the exponent floored at -120.

    Anything below 2**-120 (about 7.5e-37) is already lost in the f32 state,
    but computing it emits denormals that some backends handle in slow
    microcode; the floor keeps the state update on the fast path.
    """
    return tl.math.exp2(tl.maximum(x, -120.0))


_FP16_DOT_PRECISION = tl.constexpr("ieee")
_FP16_DOT_PRECISION_REFRESHED = False


def _refresh_fp16_dot_precision() -> None:
    global _FP16_DOT_PRECISION, _FP16_DOT_PRECISION_REFRESHED
    if _FP16_DOT_PRECISION_REFRESHED:
        return
    try:
        if torch.cuda.is_available() and _is_nvidia_device():
            major, _ = torch.cuda.get_device_capability(torch.cuda.current_device())
            if major >= 8:
                _FP16_DOT_PRECISION = tl.constexpr("tf32")
    except Exception:
        _FP16_DOT_PRECISION = tl.constexpr("ieee")
    _FP16_DOT_PRECISION_REFRESHED = True


def _allocate_triton_workspace(size: int, _alignment: int, _stream) -> torch.Tensor:
    return torch.empty(size, device="cuda", dtype=torch.int8)


# =============================================================================
# TLE path (fused, TMA + warp-specialized) -- default when available
# =============================================================================

if HAS_TLE_KDA:

    @triton.heuristics(
        {
            "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
        }
    )
    @triton.autotune(
        configs=_PLAIN_INTRA_CONFIGS,
        key=["H", "HV", "K", "BT"],
    )
    @triton.jit(do_not_specialize=["T"])
    def _kda_fwd_intra_kernel(
        q,
        k,
        g,
        beta,
        ws,
        Aqk,
        Akk,
        g_out,
        A_log,
        dt_bias,
        lower_bound,
        scale,
        g_scale,
        l2norm_eps,
        cu_seqlens,
        chunk_indices,
        T,
        H: tl.constexpr,
        HV: tl.constexpr,
        K: tl.constexpr,
        BT: tl.constexpr,
        IS_VARLEN: tl.constexpr,
    ):
        i_t, i_bh = tl.program_id(0), tl.program_id(1)
        i_hv = i_bh % HV
        i_h = i_hv // (HV // H)

        if IS_VARLEN:
            i_n, i_t = tl.load(chunk_indices + i_t * 2).to(tl.int32), tl.load(
                chunk_indices + i_t * 2 + 1
            ).to(tl.int32)
            bos = tl.load(cu_seqlens + i_n).to(tl.int32)
            T = tl.load(cu_seqlens + i_n + 1).to(tl.int32) - bos
        else:
            bos = i_bh // HV * T

        if i_t * BT >= T:
            return

        q += (bos * H + i_h) * K
        k += (bos * H + i_h) * K
        g += (bos * HV + i_hv) * K
        g_out += (bos * HV + i_hv) * K
        Aqk += (bos * HV + i_hv) * BT
        Akk += (bos * HV + i_hv) * BT
        ws += (bos * HV + i_hv) * 3 * K
        beta += bos * HV + i_hv

        o_i = tl.arange(0, BT)
        o_c = i_t * BT + o_i
        m_c = o_c < T

        # Reuse q/k/g cumsum from shared memory across the intra-chunk phases.
        q_buf = tle.gpu.alloc([BT, K], dtype=q.dtype.element_ty, scope=tle.gpu.smem)
        k_buf = tle.gpu.alloc([BT, K], dtype=k.dtype.element_ty, scope=tle.gpu.smem)
        gc_buf = tle.gpu.alloc([BT, K], dtype=tl.float32, scope=tle.gpu.smem)

        rows = tl.broadcast_to(tl.arange(0, BT)[:, None], (BT, K))
        cols = tl.broadcast_to(tl.arange(0, K)[None, :], (BT, K))
        q_sp = tle.gpu.local_ptr(q_buf, (rows, cols))
        k_sp = tle.gpu.local_ptr(k_buf, (rows, cols))
        gc_sp = tle.gpu.local_ptr(gc_buf, (rows, cols))

        p_q = tl.make_block_ptr(q, (T, K), (H * K, 1), (i_t * BT, 0), (BT, K), (1, 0))
        p_k = tl.make_block_ptr(k, (T, K), (H * K, 1), (i_t * BT, 0), (BT, K), (1, 0))
        p_g = tl.make_block_ptr(g, (T, K), (HV * K, 1), (i_t * BT, 0), (BT, K), (1, 0))
        b_q = tle.load(p_q, boundary_check=(0, 1), is_async=True)
        b_k = tle.load(p_k, boundary_check=(0, 1), is_async=True)
        tl.store(q_sp, b_q)
        tl.store(k_sp, b_k)

        b_qf = b_q.to(tl.float32)
        b_kf = b_k.to(tl.float32)

        b_q_rstd = 1.0 / tl.sqrt(tl.sum(b_qf * b_qf, 1) + l2norm_eps)
        b_k_rstd = 1.0 / tl.sqrt(tl.sum(b_kf * b_kf, 1) + l2norm_eps)

        b_g = tle.load(p_g, boundary_check=(0, 1), is_async=True).to(tl.float32)
        b_A = exp2(tl.load(A_log + i_hv).to(tl.float32) * g_scale)
        p_dt = tl.make_block_ptr(dt_bias + i_hv * K, (K,), (1,), (0,), (K,), (0,))
        b_bias = tl.load(p_dt, boundary_check=(0,)).to(tl.float32)
        b_g = b_g + b_bias[None, :]
        # FlashKDA-compatible safe gate; lower_bound is required by the verifier.
        b_g = (lower_bound * g_scale) * tl.sigmoid(b_A * b_g)
        tl.store(gc_sp, b_g)
        one_row = tl.broadcast_to(tl.arange(0, 1)[:, None], (1, K))
        col_row = tl.broadcast_to(tl.arange(0, K)[None, :], (1, K))
        b_acc = tl.zeros([1, K], dtype=tl.float32)
        for r in tl.static_range(BT):
            rp = tle.gpu.local_ptr(
                gc_buf, (tl.broadcast_to(one_row + r, (1, K)), col_row)
            )
            b_acc = b_acc + tl.load(rp)
            tl.store(rp, b_acc)

        p_g_out = tl.make_block_ptr(
            g_out, (T, K), (HV * K, 1), (i_t * BT, 0), (BT, K), (1, 0)
        )
        tl.store(
            p_g_out, tl.load(gc_sp).to(g_out.dtype.element_ty), boundary_check=(0, 1)
        )

        # Intra-chunk Aqk/Akk plus triangular solve.
        b_gq = tl.where(m_c[:, None], exp2(tl.load(gc_sp)), 0.0)
        b_gk = tl.where(m_c[:, None], exp2(-tl.load(gc_sp)), 0.0)

        # Keep b_gq/b_gk in fp32: exp2() of the cumsum can overflow the fp16 max (65504).
        # For bfloat16, bf16 range (3.4e38) is sufficient, so cast is safe.
        if q.dtype.element_ty == tl.float16:
            b_kgt = tl.trans(b_kf * b_gk)
            b_Aqk = tl.dot(
                b_qf * b_gq,
                b_kgt,
                input_precision=_FP16_DOT_PRECISION,
                out_dtype=tl.float32,
            )
            b_Akk = tl.dot(
                b_kf * b_gq,
                b_kgt,
                input_precision=_FP16_DOT_PRECISION,
                out_dtype=tl.float32,
            )
        else:
            b_kgt = tl.trans(b_kf * b_gk).to(b_k.dtype)
            b_Aqk = tl.dot(
                (b_qf * b_gq).to(b_q.dtype),
                b_kgt,
                input_precision=_FP16_DOT_PRECISION,
                out_dtype=tl.float32,
            )
            b_Akk = tl.dot(
                (b_kf * b_gq).to(b_k.dtype),
                b_kgt,
                input_precision=_FP16_DOT_PRECISION,
                out_dtype=tl.float32,
            )

        b_Aqk = b_Aqk * b_q_rstd[:, None] * b_k_rstd[None, :]
        b_Akk = b_Akk * b_k_rstd[:, None] * b_k_rstd[None, :]

        p_beta = tl.make_block_ptr(beta, (T,), (HV,), (i_t * BT,), (BT,), (0,))
        b_beta = tl.sigmoid(tl.load(p_beta, boundary_check=(0,)).to(tl.float32))

        m_Aqk = o_i[:, None] >= o_i[None, :]
        m_Akk = o_i[:, None] > o_i[None, :]
        m_I = o_i[:, None] == o_i[None, :]

        b_Aqk = tl.where(m_Aqk, b_Aqk * scale, 0.0)
        b_Akk = tl.where(m_Akk, b_Akk * b_beta[:, None], 0.0)

        p_Aqk = tl.make_block_ptr(
            Aqk, (T, BT), (HV * BT, 1), (i_t * BT, 0), (BT, BT), (1, 0)
        )
        tl.store(p_Aqk, b_Aqk.to(Aqk.dtype.element_ty), boundary_check=(0, 1))

        b_L = b_Akk.to(tl.float16)
        b_Ai = m_I.to(tl.float16) - b_L
        b_L2 = _dot_f16(b_L, b_L)
        b_Ai = b_Ai + _dot_f16(b_Ai, b_L2)
        b_L4 = _dot_f16(b_L2, b_L2)
        b_Ai = b_Ai + _dot_f16(b_Ai, b_L4)
        b_L8 = _dot_f16(b_L4, b_L4)
        b_Ai = b_Ai + _dot_f16(b_Ai, b_L8)

        p_Akk_out = tl.make_block_ptr(
            Akk, (T, BT), (HV * BT, 1), (i_t * BT, 0), (BT, BT), (1, 0)
        )
        tl.store(p_Akk_out, b_Ai.to(Akk.dtype.element_ty), boundary_check=(0, 1))

        # Pack w, qg, and kg into one workspace at columns 0, K, and 2*K.
        b_k3 = tl.load(k_sp).to(tl.float32) * b_k_rstd[:, None]
        b_gk3 = tl.load(gc_sp)
        b_kb = b_k3 * b_beta[:, None] * exp2(b_gk3)
        p_w = tl.make_block_ptr(
            ws, (T, 3 * K), (HV * 3 * K, 1), (i_t * BT, 0), (BT, K), (1, 0)
        )
        tl.store(p_w, b_kb.to(ws.dtype.element_ty), boundary_check=(0, 1))

        b_q3 = tl.load(q_sp).to(tl.float32) * b_q_rstd[:, None]
        b_qg_val = b_q3 * exp2(b_gk3)
        p_qg = tl.make_block_ptr(
            ws, (T, 3 * K), (HV * 3 * K, 1), (i_t * BT, K), (BT, K), (1, 0)
        )
        tl.store(p_qg, b_qg_val.to(ws.dtype.element_ty), boundary_check=(0, 1))

        last_local = tl.minimum(BT, T - i_t * BT) - 1
        gn_rows = tl.broadcast_to(last_local + tl.zeros([1, K], dtype=tl.int32), (1, K))
        gn_cols = tl.broadcast_to(tl.arange(0, K)[None, :], (1, K))
        b_gn = tl.load(tle.gpu.local_ptr(gc_buf, (gn_rows, gn_cols)))
        b_kg_val = b_k3 * tl.where(m_c[:, None], exp2(b_gn - b_gk3), 0)
        p_kg = tl.make_block_ptr(
            ws, (T, 3 * K), (HV * 3 * K, 1), (i_t * BT, 2 * K), (BT, K), (1, 0)
        )
        tl.store(p_kg, b_kg_val.to(ws.dtype.element_ty), boundary_check=(0, 1))

    def _kda_fwd_intra(
        q,
        k,
        g,
        beta,
        scale,
        cu_seqlens=None,
        chunk_indices=None,
        chunk_size=16,
        lower_bound=None,
        A_log=None,
        dt_bias=None,
    ):
        B, T_len, H, K = q.shape
        HV = g.shape[2]
        BT = chunk_size

        if chunk_indices is None and cu_seqlens is not None:
            chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
        NT = triton.cdiv(T_len, BT) if cu_seqlens is None else len(chunk_indices)
        grid = (NT, B * HV)

        # Pad the workspace T dimension so TMA descriptors can read full BT tiles.
        T_padded = NT * BT
        g_out = torch.empty(B, T_padded, HV, K, device=q.device, dtype=torch.float32)
        ws = torch.empty(B, T_padded, HV, 3 * K, device=q.device, dtype=q.dtype)
        Aqk = torch.empty(B, T_padded, HV, BT, device=q.device, dtype=q.dtype)
        Akk = torch.zeros(B, T_padded, HV, BT, device=q.device, dtype=q.dtype)

        _kda_fwd_intra_kernel[grid](
            q=q,
            k=k,
            g=g,
            beta=beta,
            ws=ws,
            Aqk=Aqk,
            Akk=Akk,
            g_out=g_out,
            A_log=A_log,
            dt_bias=dt_bias,
            lower_bound=lower_bound,
            scale=scale,
            g_scale=RCP_LN2,
            l2norm_eps=1e-6,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            T=T_len,
            H=H,
            HV=HV,
            K=K,
            BT=BT,
        )
        return ws, Aqk, Akk, g_out

    # -----------------------------------------------------------------------------
    # Kernel 2: state propagation + output
    # -----------------------------------------------------------------------------

    @triton.jit
    def _kda_state_output_load_producer(
        writer,
        ws_desc,
        v_ptr,
        beta_ptr,
        gk_desc,
        Aqk_desc,
        Akk_desc,
        K,
        T,
        HV: tl.constexpr,
        V: tl.constexpr,
        BT: tl.constexpr,
        BV: tl.constexpr,
        NT,
        i_v,
    ):
        for i_t in tl.range(NT):
            slot = writer.acquire(i_t)
            last_idx = tl.minimum(i_t * BT + BT, T) - 1

            # The workspace packs w, qg, and kg at offsets 0, K, and 2*K.
            tle.gpu.copy(ws_desc, slot.w1, [BT, 64], [i_t * BT, 0])
            tle.gpu.copy(ws_desc, slot.qg1, [BT, 64], [i_t * BT, K])
            tle.gpu.copy(ws_desc, slot.kg1, [BT, 64], [i_t * BT, 2 * K])
            tle.gpu.copy(Aqk_desc, slot.Aqk, [BT, BT], [i_t * BT, 0])
            tle.gpu.copy(Akk_desc, slot.Akk, [BT, BT], [i_t * BT, 0])
            tle.gpu.copy(gk_desc, slot.gk1, [1, 64], [last_idx, 0])
            if K > 64:
                tle.gpu.copy(ws_desc, slot.w2, [BT, 64], [i_t * BT, 64])
                tle.gpu.copy(ws_desc, slot.qg2, [BT, 64], [i_t * BT, K + 64])
                tle.gpu.copy(ws_desc, slot.kg2, [BT, 64], [i_t * BT, 2 * K + 64])
                tle.gpu.copy(gk_desc, slot.gk2, [1, 64], [last_idx, 64])
            if K > 128:
                tle.gpu.copy(ws_desc, slot.w3, [BT, 64], [i_t * BT, 128])
                tle.gpu.copy(ws_desc, slot.qg3, [BT, 64], [i_t * BT, K + 128])
                tle.gpu.copy(ws_desc, slot.kg3, [BT, 64], [i_t * BT, 2 * K + 128])
                tle.gpu.copy(gk_desc, slot.gk3, [1, 64], [last_idx, 128])
            if K > 192:
                tle.gpu.copy(ws_desc, slot.w4, [BT, 64], [i_t * BT, 192])
                tle.gpu.copy(ws_desc, slot.qg4, [BT, 64], [i_t * BT, K + 192])
                tle.gpu.copy(ws_desc, slot.kg4, [BT, 64], [i_t * BT, 2 * K + 192])
                tle.gpu.copy(gk_desc, slot.gk4, [1, 64], [last_idx, 192])

            # v and beta need elementwise work, so keep them as regular loads.
            p_v = tl.make_block_ptr(
                v_ptr, (T, V), (HV * V, 1), (i_t * BT, i_v * BV), (BT, BV), (1, 0)
            )
            p_beta = tl.make_block_ptr(beta_ptr, (T,), (HV,), (i_t * BT,), (BT,), (0,))
            b_v = tl.load(p_v, boundary_check=(0, 1))
            b_beta = tl.load(p_beta, boundary_check=(0,))
            b_beta_f = tl.sigmoid(b_beta.to(tl.float32))
            b_vb = (b_v.to(tl.float32) * b_beta_f[:, None]).to(b_v.dtype)
            tl.store(tle.gpu.local_ptr(slot.vb), b_vb)

            writer.commit(i_t)

    @triton.jit
    def _kda_state_output_mma_consumer(
        load_reader,
        store_writer,
        h0,
        ht,
        gk,
        scale,
        i_v,
        i_nh,
        T,
        HV: tl.constexpr,
        K: tl.constexpr,
        V: tl.constexpr,
        BT: tl.constexpr,
        BV: tl.constexpr,
        NT,
        kg_dtype: tl.constexpr,
        USE_INITIAL_STATE: tl.constexpr,
        STORE_FINAL_STATE: tl.constexpr,
        STATE_V_FIRST: tl.constexpr,
    ):
        # Initial state.
        if USE_INITIAL_STATE:
            if STATE_V_FIRST:
                p_h0_1 = tl.make_block_ptr(
                    h0 + i_nh * K * V, (V, K), (K, 1), (i_v * BV, 0), (BV, 64), (1, 0)
                )
                b_h1 = tl.trans(tl.load(p_h0_1, boundary_check=(0, 1))).to(tl.float32)
                if K > 64:
                    p_h0_2 = tl.make_block_ptr(
                        h0 + i_nh * K * V,
                        (V, K),
                        (K, 1),
                        (i_v * BV, 64),
                        (BV, 64),
                        (1, 0),
                    )
                    b_h2 = tl.trans(tl.load(p_h0_2, boundary_check=(0, 1))).to(
                        tl.float32
                    )
                if K > 128:
                    p_h0_3 = tl.make_block_ptr(
                        h0 + i_nh * K * V,
                        (V, K),
                        (K, 1),
                        (i_v * BV, 128),
                        (BV, 64),
                        (1, 0),
                    )
                    b_h3 = tl.trans(tl.load(p_h0_3, boundary_check=(0, 1))).to(
                        tl.float32
                    )
                if K > 192:
                    p_h0_4 = tl.make_block_ptr(
                        h0 + i_nh * K * V,
                        (V, K),
                        (K, 1),
                        (i_v * BV, 192),
                        (BV, 64),
                        (1, 0),
                    )
                    b_h4 = tl.trans(tl.load(p_h0_4, boundary_check=(0, 1))).to(
                        tl.float32
                    )
            else:
                p_h0_1 = tl.make_block_ptr(
                    h0 + i_nh * K * V, (K, V), (V, 1), (0, i_v * BV), (64, BV), (1, 0)
                )
                b_h1 = tl.load(p_h0_1, boundary_check=(0, 1)).to(tl.float32)
                if K > 64:
                    p_h0_2 = tl.make_block_ptr(
                        h0 + i_nh * K * V,
                        (K, V),
                        (V, 1),
                        (64, i_v * BV),
                        (64, BV),
                        (1, 0),
                    )
                    b_h2 = tl.load(p_h0_2, boundary_check=(0, 1)).to(tl.float32)
                if K > 128:
                    p_h0_3 = tl.make_block_ptr(
                        h0 + i_nh * K * V,
                        (K, V),
                        (V, 1),
                        (128, i_v * BV),
                        (64, BV),
                        (1, 0),
                    )
                    b_h3 = tl.load(p_h0_3, boundary_check=(0, 1)).to(tl.float32)
                if K > 192:
                    p_h0_4 = tl.make_block_ptr(
                        h0 + i_nh * K * V,
                        (K, V),
                        (V, 1),
                        (192, i_v * BV),
                        (64, BV),
                        (1, 0),
                    )
                    b_h4 = tl.load(p_h0_4, boundary_check=(0, 1)).to(tl.float32)
        else:
            b_h1 = tl.zeros([64, BV], dtype=tl.float32)
            if K > 64:
                b_h2 = tl.zeros([64, BV], dtype=tl.float32)
            if K > 128:
                b_h3 = tl.zeros([64, BV], dtype=tl.float32)
            if K > 192:
                b_h4 = tl.zeros([64, BV], dtype=tl.float32)

        # Sequential recurrence across chunks.
        for i_t in tl.range(NT):
            wait = load_reader.wait(i_t)
            slot = wait.slot

            b_w1 = tl.load(tle.gpu.local_ptr(slot.w1))
            b_vb = tl.load(tle.gpu.local_ptr(slot.vb))
            b_qg1 = tl.load(tle.gpu.local_ptr(slot.qg1))
            b_kg1 = tl.load(tle.gpu.local_ptr(slot.kg1))
            b_Aqk = tl.load(tle.gpu.local_ptr(slot.Aqk))
            b_Akk = tl.load(tle.gpu.local_ptr(slot.Akk))
            b_gk1 = tl.load(tle.gpu.local_ptr(slot.gk1)).reshape([64])
            if K > 64:
                b_w2 = tl.load(tle.gpu.local_ptr(slot.w2))
                b_qg2 = tl.load(tle.gpu.local_ptr(slot.qg2))
                b_kg2 = tl.load(tle.gpu.local_ptr(slot.kg2))
                b_gk2 = tl.load(tle.gpu.local_ptr(slot.gk2)).reshape([64])
            if K > 128:
                b_w3 = tl.load(tle.gpu.local_ptr(slot.w3))
                b_qg3 = tl.load(tle.gpu.local_ptr(slot.qg3))
                b_kg3 = tl.load(tle.gpu.local_ptr(slot.kg3))
                b_gk3 = tl.load(tle.gpu.local_ptr(slot.gk3)).reshape([64])
            if K > 192:
                b_w4 = tl.load(tle.gpu.local_ptr(slot.w4))
                b_qg4 = tl.load(tle.gpu.local_ptr(slot.qg4))
                b_kg4 = tl.load(tle.gpu.local_ptr(slot.kg4))
                b_gk4 = tl.load(tle.gpu.local_ptr(slot.gk4)).reshape([64])

            b_h1_bf = b_h1.to(kg_dtype)
            if K > 64:
                b_h2_bf = b_h2.to(kg_dtype)
            if K > 128:
                b_h3_bf = b_h3.to(kg_dtype)
            if K > 192:
                b_h4_bf = b_h4.to(kg_dtype)

            # v_new = Akk_inv @ (v*beta - w @ h)
            b_kh = tl.dot(b_w1, b_h1_bf).to(tl.float32)
            if K > 64:
                b_kh += tl.dot(b_w2, b_h2_bf).to(tl.float32)
            if K > 128:
                b_kh += tl.dot(b_w3, b_h3_bf).to(tl.float32)
            if K > 192:
                b_kh += tl.dot(b_w4, b_h4_bf).to(tl.float32)
            b_diff = b_vb.to(tl.float32) - b_kh
            b_v = tl.dot(b_Akk, b_diff.to(kg_dtype)).to(tl.float32)

            # output = scale * qg @ h + Aqk @ v_new
            b_qh = tl.dot(b_qg1, b_h1_bf).to(tl.float32)
            if K > 64:
                b_qh += tl.dot(b_qg2, b_h2_bf).to(tl.float32)
            if K > 128:
                b_qh += tl.dot(b_qg3, b_h3_bf).to(tl.float32)
            if K > 192:
                b_qh += tl.dot(b_qg4, b_h4_bf).to(tl.float32)
            b_o = scale * b_qh
            b_v_cast = b_v.to(kg_dtype)
            b_o += tl.dot(b_Aqk, b_v_cast).to(tl.float32)

            out_slot = store_writer.acquire(i_t)
            tl.store(tle.gpu.local_ptr(out_slot.output), b_o)
            store_writer.commit(i_t)

            load_reader.release(i_t)

            # state decay + update: h = h * exp2(gk_last) + kg^T @ v_new
            b_h1 = b_h1 * exp2(b_gk1)[:, None] + tl.dot(tl.trans(b_kg1), b_v_cast).to(
                tl.float32
            )
            if K > 64:
                b_h2 = b_h2 * exp2(b_gk2)[:, None] + tl.dot(
                    tl.trans(b_kg2), b_v_cast
                ).to(tl.float32)
            if K > 128:
                b_h3 = b_h3 * exp2(b_gk3)[:, None] + tl.dot(
                    tl.trans(b_kg3), b_v_cast
                ).to(tl.float32)
            if K > 192:
                b_h4 = b_h4 * exp2(b_gk4)[:, None] + tl.dot(
                    tl.trans(b_kg4), b_v_cast
                ).to(tl.float32)

        # Final state.
        if STORE_FINAL_STATE:
            if STATE_V_FIRST:
                p_ht1 = tl.make_block_ptr(
                    ht + i_nh * K * V, (V, K), (K, 1), (i_v * BV, 0), (BV, 64), (1, 0)
                )
                tl.store(
                    p_ht1,
                    tl.trans(b_h1).to(p_ht1.dtype.element_ty),
                    boundary_check=(0, 1),
                )
                if K > 64:
                    p_ht2 = tl.make_block_ptr(
                        ht + i_nh * K * V,
                        (V, K),
                        (K, 1),
                        (i_v * BV, 64),
                        (BV, 64),
                        (1, 0),
                    )
                    tl.store(
                        p_ht2,
                        tl.trans(b_h2).to(p_ht2.dtype.element_ty),
                        boundary_check=(0, 1),
                    )
                if K > 128:
                    p_ht3 = tl.make_block_ptr(
                        ht + i_nh * K * V,
                        (V, K),
                        (K, 1),
                        (i_v * BV, 128),
                        (BV, 64),
                        (1, 0),
                    )
                    tl.store(
                        p_ht3,
                        tl.trans(b_h3).to(p_ht3.dtype.element_ty),
                        boundary_check=(0, 1),
                    )
                if K > 192:
                    p_ht4 = tl.make_block_ptr(
                        ht + i_nh * K * V,
                        (V, K),
                        (K, 1),
                        (i_v * BV, 192),
                        (BV, 64),
                        (1, 0),
                    )
                    tl.store(
                        p_ht4,
                        tl.trans(b_h4).to(p_ht4.dtype.element_ty),
                        boundary_check=(0, 1),
                    )
            else:
                p_ht1 = tl.make_block_ptr(
                    ht + i_nh * K * V, (K, V), (V, 1), (0, i_v * BV), (64, BV), (1, 0)
                )
                tl.store(p_ht1, b_h1.to(p_ht1.dtype.element_ty), boundary_check=(0, 1))
                if K > 64:
                    p_ht2 = tl.make_block_ptr(
                        ht + i_nh * K * V,
                        (K, V),
                        (V, 1),
                        (64, i_v * BV),
                        (64, BV),
                        (1, 0),
                    )
                    tl.store(
                        p_ht2, b_h2.to(p_ht2.dtype.element_ty), boundary_check=(0, 1)
                    )
                if K > 128:
                    p_ht3 = tl.make_block_ptr(
                        ht + i_nh * K * V,
                        (K, V),
                        (V, 1),
                        (128, i_v * BV),
                        (64, BV),
                        (1, 0),
                    )
                    tl.store(
                        p_ht3, b_h3.to(p_ht3.dtype.element_ty), boundary_check=(0, 1)
                    )
                if K > 192:
                    p_ht4 = tl.make_block_ptr(
                        ht + i_nh * K * V,
                        (K, V),
                        (V, 1),
                        (192, i_v * BV),
                        (64, BV),
                        (1, 0),
                    )
                    tl.store(
                        p_ht4, b_h4.to(p_ht4.dtype.element_ty), boundary_check=(0, 1)
                    )

    @triton.jit
    def _kda_state_output_store_consumer(
        store_reader,
        o_ptr,
        T,
        HV: tl.constexpr,
        V: tl.constexpr,
        BT: tl.constexpr,
        BV: tl.constexpr,
        NT,
        i_v,
    ):
        for i_t in tl.range(NT):
            store_wait = store_reader.wait(i_t)
            slot = store_wait.slot
            b_o = tl.load(tle.gpu.local_ptr(slot.output))
            p_o = tl.make_block_ptr(
                o_ptr, (T, V), (HV * V, 1), (i_t * BT, i_v * BV), (BT, BV), (1, 0)
            )
            tl.store(p_o, b_o.to(p_o.dtype.element_ty), boundary_check=(0, 1))
            store_reader.release(i_t)

    PIPE_STAGES = tl.constexpr(4)

    @triton.heuristics(
        {
            "USE_INITIAL_STATE": lambda args: args["h0"].numel() > 1,
            "STORE_FINAL_STATE": lambda args: args["ht"].numel() > 1,
            "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
        }
    )
    @triton.autotune(
        configs=[triton.Config({"BV": BV}, num_warps=4) for BV in _TLE_STATE_BVS],
        key=[
            "HV",
            "K",
            "V",
            "BT",
        ],  # warp_specialize fixes num_warps=4, only BV is tuned
    )
    @triton.jit(do_not_specialize=["T"])
    def _kda_fwd_state_output_kernel(
        kg,
        v,
        beta,
        gk,
        Aqk,
        Akk,
        o,
        ws,
        h0,
        ht,
        cu_seqlens,
        scale,
        T,
        HV: tl.constexpr,
        K: tl.constexpr,
        V: tl.constexpr,
        BT: tl.constexpr,
        BV: tl.constexpr,
        STATE_V_FIRST: tl.constexpr,
        USE_INITIAL_STATE: tl.constexpr,
        STORE_FINAL_STATE: tl.constexpr,
        IS_VARLEN: tl.constexpr,
    ):
        i_v, i_nh = tl.program_id(0), tl.program_id(1)

        if IS_VARLEN:
            i_n = i_nh // HV
            i_h = i_nh % HV
            bos = tl.load(cu_seqlens + i_n).to(tl.int32)
            eos = tl.load(cu_seqlens + i_n + 1).to(tl.int32)
            T = eos - bos
            NT = tl.cdiv(T, BT)
        else:
            i_n = i_nh // HV
            i_h = i_nh % HV
            bos = i_n * T
            NT = tl.cdiv(T, BT)

        v += (bos * HV + i_h).to(tl.int64) * V
        beta += bos * HV + i_h
        gk += (bos * HV + i_h).to(tl.int64) * K
        Aqk += (bos * HV + i_h).to(tl.int64) * BT
        Akk += (bos * HV + i_h).to(tl.int64) * BT
        o += (bos * HV + i_h).to(tl.int64) * V
        ws_base = ws + (bos * HV + i_h).to(tl.int64) * 3 * K

        # TMA descriptors.
        ws_desc = tl.make_tensor_descriptor(
            ws_base, shape=[T, 3 * K], strides=[HV * 3 * K, 1], block_shape=[BT, 64]
        )
        gk_desc = tl.make_tensor_descriptor(
            gk, shape=[T, K], strides=[HV * K, 1], block_shape=[1, 64]
        )
        Aqk_desc = tl.make_tensor_descriptor(
            Aqk, shape=[T, BT], strides=[HV * BT, 1], block_shape=[BT, BT]
        )
        Akk_desc = tl.make_tensor_descriptor(
            Akk, shape=[T, BT], strides=[HV * BT, 1], block_shape=[BT, BT]
        )

        # Allocate only the K blocks needed by this specialization.
        w1_smem = tle.gpu.alloc(
            [PIPE_STAGES, BT, 64], dtype=kg.dtype.element_ty, scope=tle.gpu.smem
        )
        vb_smem = tle.gpu.alloc(
            [PIPE_STAGES, BT, BV], dtype=kg.dtype.element_ty, scope=tle.gpu.smem
        )
        qg1_smem = tle.gpu.alloc(
            [PIPE_STAGES, BT, 64], dtype=kg.dtype.element_ty, scope=tle.gpu.smem
        )
        kg1_smem = tle.gpu.alloc(
            [PIPE_STAGES, BT, 64], dtype=kg.dtype.element_ty, scope=tle.gpu.smem
        )
        Aqk_smem = tle.gpu.alloc(
            [PIPE_STAGES, BT, BT], dtype=kg.dtype.element_ty, scope=tle.gpu.smem
        )
        Akk_smem = tle.gpu.alloc(
            [PIPE_STAGES, BT, BT], dtype=kg.dtype.element_ty, scope=tle.gpu.smem
        )
        gk1_smem = tle.gpu.alloc(
            [PIPE_STAGES, 1, 64], dtype=tl.float32, scope=tle.gpu.smem
        )
        if K > 64:
            w2_smem = tle.gpu.alloc(
                [PIPE_STAGES, BT, 64], dtype=kg.dtype.element_ty, scope=tle.gpu.smem
            )
            qg2_smem = tle.gpu.alloc(
                [PIPE_STAGES, BT, 64], dtype=kg.dtype.element_ty, scope=tle.gpu.smem
            )
            kg2_smem = tle.gpu.alloc(
                [PIPE_STAGES, BT, 64], dtype=kg.dtype.element_ty, scope=tle.gpu.smem
            )
            gk2_smem = tle.gpu.alloc(
                [PIPE_STAGES, 1, 64], dtype=tl.float32, scope=tle.gpu.smem
            )
        if K > 128:
            w3_smem = tle.gpu.alloc(
                [PIPE_STAGES, BT, 64], dtype=kg.dtype.element_ty, scope=tle.gpu.smem
            )
            qg3_smem = tle.gpu.alloc(
                [PIPE_STAGES, BT, 64], dtype=kg.dtype.element_ty, scope=tle.gpu.smem
            )
            kg3_smem = tle.gpu.alloc(
                [PIPE_STAGES, BT, 64], dtype=kg.dtype.element_ty, scope=tle.gpu.smem
            )
            gk3_smem = tle.gpu.alloc(
                [PIPE_STAGES, 1, 64], dtype=tl.float32, scope=tle.gpu.smem
            )
        if K > 192:
            w4_smem = tle.gpu.alloc(
                [PIPE_STAGES, BT, 64], dtype=kg.dtype.element_ty, scope=tle.gpu.smem
            )
            qg4_smem = tle.gpu.alloc(
                [PIPE_STAGES, BT, 64], dtype=kg.dtype.element_ty, scope=tle.gpu.smem
            )
            kg4_smem = tle.gpu.alloc(
                [PIPE_STAGES, BT, 64], dtype=kg.dtype.element_ty, scope=tle.gpu.smem
            )
            gk4_smem = tle.gpu.alloc(
                [PIPE_STAGES, 1, 64], dtype=tl.float32, scope=tle.gpu.smem
            )
        out_smem = tle.gpu.alloc(
            [PIPE_STAGES, BT, BV], dtype=tl.float32, scope=tle.gpu.smem
        )

        # Build pipe slots that match the allocated blocks.
        if K <= 64:
            load_pipe = tle.pipe(
                capacity=PIPE_STAGES,
                scope="cta",
                name="kda_load",
                w1=w1_smem,
                vb=vb_smem,
                qg1=qg1_smem,
                kg1=kg1_smem,
                Aqk=Aqk_smem,
                Akk=Akk_smem,
                gk1=gk1_smem,
            )
        elif K <= 128:
            load_pipe = tle.pipe(
                capacity=PIPE_STAGES,
                scope="cta",
                name="kda_load",
                w1=w1_smem,
                w2=w2_smem,
                vb=vb_smem,
                qg1=qg1_smem,
                qg2=qg2_smem,
                kg1=kg1_smem,
                kg2=kg2_smem,
                Aqk=Aqk_smem,
                Akk=Akk_smem,
                gk1=gk1_smem,
                gk2=gk2_smem,
            )
        elif K <= 192:
            load_pipe = tle.pipe(
                capacity=PIPE_STAGES,
                scope="cta",
                name="kda_load",
                w1=w1_smem,
                w2=w2_smem,
                w3=w3_smem,
                vb=vb_smem,
                qg1=qg1_smem,
                qg2=qg2_smem,
                qg3=qg3_smem,
                kg1=kg1_smem,
                kg2=kg2_smem,
                kg3=kg3_smem,
                Aqk=Aqk_smem,
                Akk=Akk_smem,
                gk1=gk1_smem,
                gk2=gk2_smem,
                gk3=gk3_smem,
            )
        else:
            load_pipe = tle.pipe(
                capacity=PIPE_STAGES,
                scope="cta",
                name="kda_load",
                w1=w1_smem,
                w2=w2_smem,
                w3=w3_smem,
                w4=w4_smem,
                vb=vb_smem,
                qg1=qg1_smem,
                qg2=qg2_smem,
                qg3=qg3_smem,
                qg4=qg4_smem,
                kg1=kg1_smem,
                kg2=kg2_smem,
                kg3=kg3_smem,
                kg4=kg4_smem,
                Aqk=Aqk_smem,
                Akk=Akk_smem,
                gk1=gk1_smem,
                gk2=gk2_smem,
                gk3=gk3_smem,
                gk4=gk4_smem,
            )
        store_pipe = tle.pipe(
            capacity=PIPE_STAGES,
            scope="cta",
            name="kda_store",
            output=out_smem,
        )
        tle.gpu.warp_specialize(
            [
                (
                    _kda_state_output_load_producer,
                    (
                        load_pipe.writer(),
                        ws_desc,
                        v,
                        beta,
                        gk_desc,
                        Aqk_desc,
                        Akk_desc,
                        K,
                        T,
                        HV,
                        V,
                        BT,
                        BV,
                        NT,
                        i_v,
                    ),
                ),
                (
                    _kda_state_output_mma_consumer,
                    (
                        load_pipe.reader(),
                        store_pipe.writer(),
                        h0,
                        ht,
                        gk,
                        scale,
                        i_v,
                        i_nh,
                        T,
                        HV,
                        K,
                        V,
                        BT,
                        BV,
                        NT,
                        kg.dtype.element_ty,
                        USE_INITIAL_STATE,
                        STORE_FINAL_STATE,
                        STATE_V_FIRST,
                    ),
                ),
                (
                    _kda_state_output_store_consumer,
                    (store_pipe.reader(), o, T, HV, V, BT, BV, NT, i_v),
                ),
            ],
            [4, 1],
            [240, 32],
        )

    def _kda_fwd_state_output(
        kg: torch.Tensor,
        v: torch.Tensor,
        beta: torch.Tensor,
        Akk: torch.Tensor,
        gk: torch.Tensor,
        Aqk: torch.Tensor,
        scale: float | None,
        ws: torch.Tensor | None = None,
        initial_state: torch.Tensor | None = None,
        output_final_state: bool = False,
        state_v_first: bool = True,
        cu_seqlens: torch.LongTensor | None = None,
        chunk_size: int = 16,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        B, _, HV, K = kg.shape
        T_actual = v.shape[1]
        V = v.shape[-1]
        BT = chunk_size

        if K > 256:
            raise ValueError(f"KDA K must be <= 256, got {K}")

        if cu_seqlens is None:
            N = B
        else:
            N = len(cu_seqlens) - 1

        final_state = None
        if output_final_state:
            if state_v_first:
                final_state = kg.new_zeros(N, HV, V, K, dtype=torch.float32)
            else:
                final_state = kg.new_zeros(N, HV, K, V, dtype=torch.float32)

        o = torch.zeros(B, T_actual, HV, V, device=kg.device, dtype=v.dtype)

        h0_arg = (
            initial_state
            if initial_state is not None
            else kg.new_empty(1, dtype=torch.float32)
        )
        ht_arg = (
            final_state
            if final_state is not None
            else kg.new_empty(1, dtype=torch.float32)
        )

        grid = lambda meta: (triton.cdiv(V, meta["BV"]), N * HV)
        _kda_fwd_state_output_kernel[grid](
            kg=kg,
            v=v,
            beta=beta,
            gk=gk,
            Aqk=Aqk,
            Akk=Akk,
            o=o,
            ws=ws,
            h0=h0_arg,
            ht=ht_arg,
            cu_seqlens=cu_seqlens,
            scale=scale,
            T=T_actual,
            HV=HV,
            K=K,
            V=V,
            BT=BT,
            STATE_V_FIRST=state_v_first,
        )

        return o, final_state


def chunk_kda_fwd_infer(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    state_v_first: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_indices: torch.LongTensor | None = None,
    chunk_size: int = 16,
    safe_gate: bool = False,
    lower_bound: float | None = None,
    A_log: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    **kwargs,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    triton.set_allocator(_allocate_triton_workspace)
    _refresh_fp16_dot_precision()

    if scale is None:
        scale = q.shape[-1] ** -0.5

    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, chunk_size)

    ws, Aqk, Akk, g_cumsum = _kda_fwd_intra(
        q=q,
        k=k,
        g=g,
        beta=beta,
        scale=scale,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        chunk_size=chunk_size,
        lower_bound=lower_bound,
        A_log=A_log,
        dt_bias=dt_bias,
    )

    K = q.shape[-1]
    return _kda_fwd_state_output(
        kg=ws[:, :, :, 2 * K :],
        v=v,
        beta=beta,
        Akk=Akk,
        gk=g_cumsum,
        Aqk=Aqk,
        ws=ws,
        scale=scale,
        initial_state=initial_state,
        output_final_state=output_final_state,
        state_v_first=state_v_first,
        cu_seqlens=cu_seqlens,
        chunk_size=chunk_size,
    )


# =============================================================================
# Strict TLE fast path (narrower constraints, higher performance)
# =============================================================================

HAS_STRICT_TLE_KDA = HAS_TLE_KDA


def strict_tle_input_error(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor | None,
    use_qk_l2norm_in_kernel: bool,
    use_gate_in_kernel: bool,
    use_beta_sigmoid_in_kernel: bool,
    allow_neg_eigval: bool,
    state_v_first: bool,
    cu_seqlens: torch.LongTensor | None,
    safe_gate: bool,
    lower_bound: float | None,
    A_log: torch.Tensor | None,
    dt_bias: torch.Tensor | None,
    chunk_size: int,
) -> str | None:
    if not HAS_STRICT_TLE_KDA:
        return "strict TLE KDA requires Triton TLE >= 3.6.0"

    inputs = {"q": q, "k": k, "v": v, "g": g, "beta": beta}
    invalid_dtypes = {
        name: tensor.dtype
        for name, tensor in inputs.items()
        if tensor.dtype != torch.bfloat16
    }
    if invalid_dtypes:
        details = ", ".join(f"{name}={dtype}" for name, dtype in invalid_dtypes.items())
        return f"strict TLE KDA requires bfloat16 inputs, got {details}"
    if any(not tensor.is_cuda for tensor in inputs.values()):
        return "strict TLE KDA requires CUDA inputs"
    if any(tensor.device != q.device for tensor in inputs.values()):
        return "strict TLE KDA requires all inputs on the same device"
    if any(not tensor.is_contiguous() for tensor in inputs.values()):
        return "strict TLE KDA requires contiguous inputs"
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4 or g.ndim != 4 or beta.ndim != 3:
        return "strict TLE KDA expects q/k/v/g with rank 4 and beta with rank 3"

    B, T, H, D = q.shape
    if T == 0:
        return "strict TLE KDA requires a non-empty sequence"
    if D != 128:
        return f"strict TLE KDA requires K=128, got {D}"
    if v.shape[-1] != 128:
        return f"strict TLE KDA requires V=128, got {v.shape[-1]}"
    if v.shape[2] != H:
        return f"strict TLE KDA does not support GVA (HV={v.shape[2]} != H={H})"
    if k.shape != q.shape or v.shape != q.shape or g.shape != q.shape:
        return "strict TLE KDA requires q, k, v, and g shape [B, T, H, 128]"
    if beta.shape != (B, T, H):
        return (
            f"strict TLE KDA requires beta shape {(B, T, H)}, "
            f"got {tuple(beta.shape)}"
        )
    if not use_qk_l2norm_in_kernel:
        return "strict TLE KDA requires use_qk_l2norm_in_kernel=True"
    if not use_gate_in_kernel:
        return "strict TLE KDA requires use_gate_in_kernel=True"
    if not use_beta_sigmoid_in_kernel:
        return "strict TLE KDA requires use_beta_sigmoid_in_kernel=True"
    if allow_neg_eigval:
        return "strict TLE KDA does not support allow_neg_eigval=True"
    if not safe_gate:
        return "strict TLE KDA requires safe_gate=True"
    if lower_bound is None or not -5 <= lower_bound < 0:
        return f"strict TLE KDA requires -5 <= lower_bound < 0, got {lower_bound}"
    if not state_v_first:
        return "strict TLE KDA requires state_v_first=True"
    if chunk_size != 16:
        return f"strict TLE KDA requires chunk_size=16, got {chunk_size}"

    if A_log is None or A_log.dtype != torch.float32 or A_log.shape != (H,):
        actual = None if A_log is None else (tuple(A_log.shape), A_log.dtype)
        return f"strict TLE KDA requires float32 A_log with shape {(H,)}, got {actual}"
    if dt_bias is None or dt_bias.dtype != torch.float32 or dt_bias.shape != (H, D):
        actual = None if dt_bias is None else (tuple(dt_bias.shape), dt_bias.dtype)
        return (
            f"strict TLE KDA requires float32 dt_bias with shape {(H, D)}, "
            f"got {actual}"
        )
    if A_log.device != q.device or dt_bias.device != q.device:
        return "strict TLE KDA requires A_log and dt_bias on the input device"
    if not A_log.is_contiguous() or not dt_bias.is_contiguous():
        return "strict TLE KDA requires contiguous A_log and dt_bias"

    N = B
    if cu_seqlens is not None:
        if B != 1:
            return "strict TLE KDA requires B=1 when cu_seqlens is provided"
        if (
            cu_seqlens.device != q.device
            or cu_seqlens.dtype != torch.long
            or cu_seqlens.ndim != 1
        ):
            return (
                "strict TLE KDA requires a 1D int64 cu_seqlens tensor on the "
                "input device"
            )
        if cu_seqlens.numel() < 2:
            return "strict TLE KDA requires cu_seqlens to contain at least two elements"
        N = cu_seqlens.numel() - 1

    if initial_state is not None:
        expected = (N, H, D, D)
        if initial_state.dtype != torch.float32 or initial_state.shape != expected:
            return (
                f"strict TLE KDA requires float32 initial_state with shape "
                f"{expected}"
            )
        if initial_state.device != q.device or not initial_state.is_contiguous():
            return (
                "strict TLE KDA requires contiguous initial_state on the input device"
            )
    return None


if HAS_STRICT_TLE_KDA:

    @triton.heuristics(
        {
            "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
        }
    )
    @triton.autotune(
        configs=_PLAIN_INTRA_CONFIGS,
        key=["H", "HV", "K", "BT", "IS_VARLEN"],
    )
    @triton.jit(do_not_specialize=["T"])
    def _strict_kda_fwd_intra_kernel(
        q,
        k,
        g,
        beta,
        ws,
        Aqk,
        Akk,
        g_last,
        A_log,
        dt_bias,
        lower_bound,
        scale,
        g_scale,
        l2norm_eps,
        cu_seqlens,
        chunk_indices,
        T,
        NT_TOTAL,
        H: tl.constexpr,
        HV: tl.constexpr,
        K: tl.constexpr,
        BT: tl.constexpr,
        IS_VARLEN: tl.constexpr,
    ):
        i_tg, i_bh = tl.program_id(0), tl.program_id(1)
        i_t = i_tg
        i_hv = i_bh % HV
        i_h = i_hv // (HV // H)

        if IS_VARLEN:
            i_b = 0
            i_n = tl.load(chunk_indices + i_t * 2).to(tl.int32)
            i_t = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int32)
            bos = tl.load(cu_seqlens + i_n).to(tl.int64)
            eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
            T = (eos - bos).to(tl.int32)
        else:
            i_b = i_bh // HV
            bos = i_b.to(tl.int64) * T
            i_tg = i_b * tl.cdiv(T, BT) + i_t

        if i_t * BT >= T:
            return

        q += (bos * H + i_h) * K
        k += (bos * H + i_h) * K
        g += (bos * HV + i_hv) * K
        g_last += (i_tg * HV + i_hv).to(tl.int64) * K
        if IS_VARLEN:
            a_chunk = i_hv * NT_TOTAL + i_tg
        else:
            a_chunk = (i_b * HV + i_hv) * NT_TOTAL + i_t
        Aqk += a_chunk.to(tl.int64) * BT * BT
        Akk += a_chunk.to(tl.int64) * BT * BT
        ws += (bos * HV + i_hv) * 3 * K
        beta += bos * HV + i_hv

        o_i = tl.arange(0, BT)
        token_start = i_t * BT
        o_c = token_start + o_i
        m_c = o_c < T

        q_buf = tle.gpu.alloc([BT, K], dtype=q.dtype.element_ty, scope=tle.gpu.smem)
        k_buf = tle.gpu.alloc([BT, K], dtype=k.dtype.element_ty, scope=tle.gpu.smem)
        gc_buf = tle.gpu.alloc([BT, K], dtype=tl.float32, scope=tle.gpu.smem)

        rows = tl.broadcast_to(tl.arange(0, BT)[:, None], (BT, K))
        cols = tl.broadcast_to(tl.arange(0, K)[None, :], (BT, K))
        q_sp = tle.gpu.local_ptr(q_buf, (rows, cols))
        k_sp = tle.gpu.local_ptr(k_buf, (rows, cols))
        gc_sp = tle.gpu.local_ptr(gc_buf, (rows, cols))

        p_q = tl.make_block_ptr(
            q, (T, K), (H * K, 1), (token_start, 0), (BT, K), (1, 0)
        )
        p_k = tl.make_block_ptr(
            k, (T, K), (H * K, 1), (token_start, 0), (BT, K), (1, 0)
        )
        p_g = tl.make_block_ptr(
            g, (T, K), (HV * K, 1), (token_start, 0), (BT, K), (1, 0)
        )
        b_q = tle.load(p_q, boundary_check=(0, 1), is_async=True)
        b_k = tle.load(p_k, boundary_check=(0, 1), is_async=True)
        tl.store(q_sp, b_q)
        tl.store(k_sp, b_k)

        b_qf = b_q.to(tl.float32)
        b_kf = b_k.to(tl.float32)

        b_q_rstd = 1.0 / tl.sqrt(tl.sum(b_qf * b_qf, 1) + l2norm_eps)
        b_k_rstd = 1.0 / tl.sqrt(tl.sum(b_kf * b_kf, 1) + l2norm_eps)

        b_g = tle.load(p_g, boundary_check=(0, 1), is_async=True).to(tl.float32)
        b_A = exp2(tl.load(A_log + i_hv).to(tl.float32) * g_scale)
        p_dt = tl.make_block_ptr(dt_bias + i_hv * K, (K,), (1,), (0,), (K,), (0,))
        b_bias = tl.load(p_dt, boundary_check=(0,)).to(tl.float32)
        b_g = b_g + b_bias[None, :]
        b_g = (lower_bound * g_scale) * tl.sigmoid(b_A * b_g)
        tl.store(gc_sp, b_g)
        one_row = tl.broadcast_to(tl.arange(0, 1)[:, None], (1, K))
        col_row = tl.broadcast_to(tl.arange(0, K)[None, :], (1, K))
        b_acc = tl.zeros([1, K], dtype=tl.float32)
        for r in tl.static_range(BT):
            rp = tle.gpu.local_ptr(
                gc_buf, (tl.broadcast_to(one_row + r, (1, K)), col_row)
            )
            b_acc = b_acc + tl.load(rp)
            tl.store(rp, b_acc)

        b_gq = tl.where(m_c[:, None], exp2(tl.load(gc_sp)), 0.0)
        b_gk = tl.where(m_c[:, None], exp2(-tl.load(gc_sp)), 0.0)

        b_kgt = tl.trans(b_kf * b_gk).to(b_k.dtype)
        b_Aqk = tl.dot((b_qf * b_gq).to(b_q.dtype), b_kgt, out_dtype=tl.float32)
        b_Akk = tl.dot((b_kf * b_gq).to(b_k.dtype), b_kgt, out_dtype=tl.float32)

        b_Aqk = b_Aqk * b_q_rstd[:, None] * b_k_rstd[None, :]
        b_Akk = b_Akk * b_k_rstd[:, None] * b_k_rstd[None, :]

        p_beta = tl.make_block_ptr(beta, (T,), (HV,), (token_start,), (BT,), (0,))
        b_beta = tl.sigmoid(tl.load(p_beta, boundary_check=(0,)).to(tl.float32))

        m_Aqk = o_i[:, None] >= o_i[None, :]
        m_Akk = o_i[:, None] > o_i[None, :]
        m_I = o_i[:, None] == o_i[None, :]

        b_Aqk = tl.where(m_Aqk, b_Aqk * scale, 0.0)
        b_Akk = tl.where(m_Akk, b_Akk * b_beta[:, None], 0.0)

        p_Aqk = tl.make_block_ptr(Aqk, (BT, BT), (BT, 1), (0, 0), (BT, BT), (1, 0))
        tl.store(p_Aqk, b_Aqk.to(Aqk.dtype.element_ty))

        b_L = b_Akk.to(tl.float16)
        b_Ai = m_I.to(tl.float16) - b_L
        b_L2 = _dot_f16(b_L, b_L)
        b_Ai = b_Ai + _dot_f16(b_Ai, b_L2)
        b_L4 = _dot_f16(b_L2, b_L2)
        b_Ai = b_Ai + _dot_f16(b_Ai, b_L4)
        b_L8 = _dot_f16(b_L4, b_L4)
        b_Ai = b_Ai + _dot_f16(b_Ai, b_L8)

        p_Akk_out = tl.make_block_ptr(Akk, (BT, BT), (BT, 1), (0, 0), (BT, BT), (1, 0))
        tl.store(p_Akk_out, b_Ai.to(Akk.dtype.element_ty))

        b_k3 = tl.load(k_sp).to(tl.float32) * b_k_rstd[:, None]
        b_gk3 = tl.load(gc_sp)
        b_kb = b_k3 * b_beta[:, None] * exp2(b_gk3)
        p_w = tl.make_block_ptr(
            ws, (T, 3 * K), (HV * 3 * K, 1), (token_start, 0), (BT, K), (1, 0)
        )
        tl.store(p_w, b_kb.to(ws.dtype.element_ty), boundary_check=(0, 1))

        b_q3 = tl.load(q_sp).to(tl.float32) * b_q_rstd[:, None]
        b_qg_val = b_q3 * exp2(b_gk3)
        p_qg = tl.make_block_ptr(
            ws, (T, 3 * K), (HV * 3 * K, 1), (token_start, K), (BT, K), (1, 0)
        )
        tl.store(p_qg, b_qg_val.to(ws.dtype.element_ty), boundary_check=(0, 1))

        last_local = (tl.minimum(BT, T - token_start) - 1).to(tl.int32)
        gn_rows = tl.broadcast_to(last_local + tl.zeros([1, K], dtype=tl.int32), (1, K))
        gn_cols = tl.broadcast_to(tl.arange(0, K)[None, :], (1, K))
        b_gn = tl.load(tle.gpu.local_ptr(gc_buf, (gn_rows, gn_cols)))
        p_g_last = tl.make_block_ptr(g_last, (1, K), (K, 1), (0, 0), (1, K), (1, 0))
        tl.store(p_g_last, b_gn.to(g_last.dtype.element_ty), boundary_check=(0, 1))
        b_kg_val = b_k3 * tl.where(m_c[:, None], exp2(b_gn - b_gk3), 0)
        p_kg = tl.make_block_ptr(
            ws,
            (T, 3 * K),
            (HV * 3 * K, 1),
            (token_start, 2 * K),
            (BT, K),
            (1, 0),
        )
        tl.store(p_kg, b_kg_val.to(ws.dtype.element_ty), boundary_check=(0, 1))

    def _strict_kda_fwd_intra(
        q,
        k,
        g,
        beta,
        scale,
        cu_seqlens=None,
        chunk_indices=None,
        chunk_size=16,
        lower_bound=None,
        A_log=None,
        dt_bias=None,
    ):
        B, T_len, H, K = q.shape
        HV = g.shape[2]
        BT = chunk_size

        if chunk_indices is None and cu_seqlens is not None:
            chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
        NT = triton.cdiv(T_len, BT) if cu_seqlens is None else len(chunk_indices)
        grid = (NT, B * HV)

        T_padded = NT * BT
        g_last = torch.empty(B * NT, HV, K, device=q.device, dtype=torch.float32)
        ws = torch.empty(B, T_padded, HV, 3 * K, device=q.device, dtype=q.dtype)
        Aqk = torch.empty(B, HV, NT, BT, BT, device=q.device, dtype=q.dtype)
        Akk = torch.empty(B, HV, NT, BT, BT, device=q.device, dtype=q.dtype)

        _strict_kda_fwd_intra_kernel[grid](
            q=q,
            k=k,
            g=g,
            beta=beta,
            ws=ws,
            Aqk=Aqk,
            Akk=Akk,
            g_last=g_last,
            A_log=A_log,
            dt_bias=dt_bias,
            lower_bound=lower_bound,
            scale=scale,
            g_scale=RCP_LN2,
            l2norm_eps=1e-6,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            T=T_len,
            NT_TOTAL=NT,
            H=H,
            HV=HV,
            K=K,
            BT=BT,
        )
        return ws, Aqk, Akk, g_last

    @triton.jit
    def _strict_kda_state_output_load_producer(
        writer,
        ws_desc,
        v_ptr,
        beta_ptr,
        gk_desc,
        Aqk_desc,
        Akk_desc,
        K: tl.constexpr,
        T,
        HV: tl.constexpr,
        V: tl.constexpr,
        BT: tl.constexpr,
        BV: tl.constexpr,
        NT,
        i_v,
        USE_HOST_DESCRIPTORS: tl.constexpr,
        state_row_start,
        chunk_start,
        i_h,
    ):
        for i_t in tl.range(NT):
            slot = writer.acquire(i_t)

            ws_row = i_t * BT
            ws_col = 0
            A_row = i_t * BT
            A_col = 0
            gk_row = i_t
            gk_col = 0
            if USE_HOST_DESCRIPTORS:
                ws_row += state_row_start
                ws_col = i_h * 3 * K
                A_row = state_row_start * HV + i_h * NT * BT + i_t * BT
                gk_row += chunk_start
                gk_col = i_h * K

            ws_row = ws_row.to(tl.int32)
            ws_col = ws_col.to(tl.int32)
            A_row = A_row.to(tl.int32)
            A_col = A_col.to(tl.int32)
            gk_row = gk_row.to(tl.int32)
            gk_col = gk_col.to(tl.int32)

            tle.gpu.copy(ws_desc, slot.w, [BT, K], [ws_row, ws_col])
            tle.gpu.copy(ws_desc, slot.qg, [BT, K], [ws_row, ws_col + K])
            tle.gpu.copy(ws_desc, slot.kg, [BT, K], [ws_row, ws_col + 2 * K])
            tle.gpu.copy(Aqk_desc, slot.Aqk, [BT, BT], [A_row, A_col])
            tle.gpu.copy(Akk_desc, slot.Akk, [BT, BT], [A_row, A_col])
            tle.gpu.copy(gk_desc, slot.gk, [1, K], [gk_row, gk_col])

            p_v = tl.make_block_ptr(
                v_ptr,
                (T, V),
                (HV * V, 1),
                (i_t * BT, i_v * BV),
                (BT, BV),
                (1, 0),
            )
            b_v_raw = tl.load(p_v, boundary_check=(0, 1))
            p_beta = tl.make_block_ptr(beta_ptr, (T,), (HV,), (i_t * BT,), (BT,), (0,))
            b_beta = tl.load(p_beta, boundary_check=(0,))
            b_beta_f = tl.sigmoid(b_beta.to(tl.float32))
            b_v = (b_v_raw.to(tl.float32) * b_beta_f[:, None]).to(b_v_raw.dtype)
            tl.store(tle.gpu.local_ptr(slot.v), b_v)

            writer.commit(i_t)

    @triton.jit
    def _strict_kda_state_output_mma_consumer(
        load_reader,
        store_writer,
        h0,
        ht,
        scale,
        i_v,
        i_nh,
        K: tl.constexpr,
        V: tl.constexpr,
        BV: tl.constexpr,
        NT,
        USE_INITIAL_STATE: tl.constexpr,
        STORE_FINAL_STATE: tl.constexpr,
    ):
        state_dtype: tl.constexpr = tl.bfloat16
        if USE_INITIAL_STATE:
            p_h0 = tl.make_block_ptr(
                h0 + i_nh * K * V, (V, K), (K, 1), (i_v * BV, 0), (BV, K), (1, 0)
            )
            b_h = tl.trans(tl.load(p_h0, boundary_check=(0, 1))).to(tl.float32)
        else:
            b_h = tl.zeros([K, BV], dtype=tl.float32)

        for i_t in tl.range(NT):
            wait = load_reader.wait(i_t)
            slot = wait.slot

            b_w = tl.load(tle.gpu.local_ptr(slot.w))
            b_v_raw = tl.load(tle.gpu.local_ptr(slot.v))
            b_qg = tl.load(tle.gpu.local_ptr(slot.qg))
            b_kg = tl.load(tle.gpu.local_ptr(slot.kg))
            b_Aqk = tl.load(tle.gpu.local_ptr(slot.Aqk))
            b_Akk = tl.load(tle.gpu.local_ptr(slot.Akk))
            b_gk = tl.load(tle.gpu.local_ptr(slot.gk)).reshape([K])

            b_h_bf = b_h.to(state_dtype)

            b_kh = tl.dot(b_w, b_h_bf).to(tl.float32)
            b_diff = b_v_raw.to(tl.float32) - b_kh
            b_v = tl.dot(b_Akk, b_diff.to(state_dtype)).to(tl.float32)

            b_qh = tl.dot(b_qg, b_h_bf).to(tl.float32)
            b_o = scale * b_qh
            b_v_cast = b_v.to(state_dtype)
            b_o += tl.dot(b_Aqk, b_v_cast).to(tl.float32)

            out_slot = store_writer.acquire(i_t)
            tl.store(tle.gpu.local_ptr(out_slot.output), b_o)
            store_writer.commit(i_t)

            load_reader.release(i_t)

            b_h = b_h * exp2(b_gk)[:, None] + tl.dot(tl.trans(b_kg), b_v_cast).to(
                tl.float32
            )

        if STORE_FINAL_STATE:
            p_ht = tl.make_block_ptr(
                ht + i_nh * K * V, (V, K), (K, 1), (i_v * BV, 0), (BV, K), (1, 0)
            )
            tl.store(
                p_ht, tl.trans(b_h).to(p_ht.dtype.element_ty), boundary_check=(0, 1)
            )

    @triton.jit
    def _strict_kda_state_output_store_consumer(
        store_reader,
        store_target,
        BT: tl.constexpr,
        BV: tl.constexpr,
        NT,
        i_v,
        USE_HOST_DESCRIPTORS: tl.constexpr,
        output_row_start,
        output_col_start,
    ):
        for i_t in tl.range(NT):
            store_wait = store_reader.wait(i_t)
            slot = store_wait.slot
            output_row = i_t * BT
            output_col = i_v * BV
            if USE_HOST_DESCRIPTORS:
                output_row += output_row_start
                output_col += output_col_start
            output_row = output_row.to(tl.int32)
            output_col = output_col.to(tl.int32)
            tle.gpu.copy(slot.output, store_target, [BT, BV], [output_row, output_col])
            store_reader.release(i_t)

    STRICT_PIPE_STAGES = tl.constexpr(4)

    @triton.heuristics(
        {
            "USE_INITIAL_STATE": lambda args: args["h0"].numel() > 1,
            "STORE_FINAL_STATE": lambda args: args["ht"].numel() > 1,
            "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
        }
    )
    @triton.jit(do_not_specialize=["T"])
    def _strict_kda_fwd_state_output_kernel(
        v,
        beta,
        gk,
        Aqk,
        Akk,
        o,
        ws,
        h0,
        ht,
        ws_host_desc,
        gk_host_desc,
        Aqk_host_desc,
        Akk_host_desc,
        output_host_desc,
        cu_seqlens,
        chunk_offsets,
        scale,
        T,
        NT_TOTAL,
        HV: tl.constexpr,
        K: tl.constexpr,
        V: tl.constexpr,
        BT: tl.constexpr,
        BV: tl.constexpr,
        USE_HOST_DESCRIPTORS: tl.constexpr,
        USE_INITIAL_STATE: tl.constexpr,
        STORE_FINAL_STATE: tl.constexpr,
        IS_VARLEN: tl.constexpr,
    ):
        i_v, i_nh = tl.program_id(0), tl.program_id(1)

        if IS_VARLEN:
            i_n = i_nh // HV
            i_h = i_nh % HV
            bos = tl.load(cu_seqlens + i_n).to(tl.int64)
            eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
            T = (eos - bos).to(tl.int32)
            NT = tl.cdiv(T, BT)
            chunk_start = tl.load(chunk_offsets + i_n).to(tl.int32)
        else:
            i_n = i_nh // HV
            i_h = i_nh % HV
            bos = i_n.to(tl.int64) * T
            NT = tl.cdiv(T, BT)
            chunk_start = i_n * NT

        v += (bos * HV + i_h) * V
        beta += bos * HV + i_h
        gk += (chunk_start * HV + i_h).to(tl.int64) * K
        o += (bos * HV + i_h) * V
        ws_base = ws + (bos * HV + i_h) * 3 * K

        if IS_VARLEN:
            state_row_start = bos.to(tl.int64)
        else:
            state_row_start = i_n.to(tl.int64) * NT * BT
        if USE_HOST_DESCRIPTORS:
            ws_desc = ws_host_desc
            gk_desc = gk_host_desc
            Aqk_desc = Aqk_host_desc
            Akk_desc = Akk_host_desc
        else:
            if IS_VARLEN:
                a_chunk = (i_h * NT_TOTAL + chunk_start) * BT * BT
            else:
                a_chunk = (i_n * HV + i_h) * NT_TOTAL * BT * BT
            Aqk += a_chunk.to(tl.int64)
            Akk += a_chunk.to(tl.int64)
            ws_desc = tl.make_tensor_descriptor(
                ws_base,
                shape=[T, 3 * K],
                strides=[HV * 3 * K, 1],
                block_shape=[BT, K],
            )
            gk_desc = tl.make_tensor_descriptor(
                gk, shape=[NT, K], strides=[HV * K, 1], block_shape=[1, K]
            )
            Aqk_desc = tl.make_tensor_descriptor(
                Aqk,
                shape=[NT * BT, BT],
                strides=[BT, 1],
                block_shape=[BT, BT],
            )
            Akk_desc = tl.make_tensor_descriptor(
                Akk,
                shape=[NT * BT, BT],
                strides=[BT, 1],
                block_shape=[BT, BT],
            )

        w_smem = tle.gpu.alloc(
            [STRICT_PIPE_STAGES, BT, K], dtype=tl.bfloat16, scope=tle.gpu.smem
        )
        v_smem = tle.gpu.alloc(
            [STRICT_PIPE_STAGES, BT, BV], dtype=tl.bfloat16, scope=tle.gpu.smem
        )
        qg_smem = tle.gpu.alloc(
            [STRICT_PIPE_STAGES, BT, K], dtype=tl.bfloat16, scope=tle.gpu.smem
        )
        kg_smem = tle.gpu.alloc(
            [STRICT_PIPE_STAGES, BT, K], dtype=tl.bfloat16, scope=tle.gpu.smem
        )
        Aqk_smem = tle.gpu.alloc(
            [STRICT_PIPE_STAGES, BT, BT], dtype=tl.bfloat16, scope=tle.gpu.smem
        )
        Akk_smem = tle.gpu.alloc(
            [STRICT_PIPE_STAGES, BT, BT], dtype=tl.bfloat16, scope=tle.gpu.smem
        )
        gk_smem = tle.gpu.alloc(
            [STRICT_PIPE_STAGES, 1, K], dtype=tl.float32, scope=tle.gpu.smem
        )
        out_smem = tle.gpu.alloc(
            [STRICT_PIPE_STAGES, BT, BV], dtype=tl.bfloat16, scope=tle.gpu.smem
        )
        if USE_HOST_DESCRIPTORS:
            output_store_target = output_host_desc
        else:
            output_store_target = tl.make_tensor_descriptor(
                o, shape=[T, V], strides=[HV * V, 1], block_shape=[BT, BV]
            )

        load_pipe = tle.pipe(
            capacity=STRICT_PIPE_STAGES,
            scope="cta",
            name="kda_load",
            w=w_smem,
            v=v_smem,
            qg=qg_smem,
            kg=kg_smem,
            Aqk=Aqk_smem,
            Akk=Akk_smem,
            gk=gk_smem,
        )
        store_pipe = tle.pipe(
            capacity=STRICT_PIPE_STAGES,
            scope="cta",
            name="kda_store",
            output=out_smem,
        )
        tle.gpu.warp_specialize(
            [
                (
                    _strict_kda_state_output_load_producer,
                    (
                        load_pipe.writer(),
                        ws_desc,
                        v,
                        beta,
                        gk_desc,
                        Aqk_desc,
                        Akk_desc,
                        K,
                        T,
                        HV,
                        V,
                        BT,
                        BV,
                        NT,
                        i_v,
                        USE_HOST_DESCRIPTORS,
                        state_row_start,
                        chunk_start,
                        i_h,
                    ),
                ),
                (
                    _strict_kda_state_output_mma_consumer,
                    (
                        load_pipe.reader(),
                        store_pipe.writer(),
                        h0,
                        ht,
                        scale,
                        i_v,
                        i_nh,
                        K,
                        V,
                        BV,
                        NT,
                        USE_INITIAL_STATE,
                        STORE_FINAL_STATE,
                    ),
                ),
                (
                    _strict_kda_state_output_store_consumer,
                    (
                        store_pipe.reader(),
                        output_store_target,
                        BT,
                        BV,
                        NT,
                        i_v,
                        USE_HOST_DESCRIPTORS,
                        bos.to(tl.int64),
                        i_h.to(tl.int64) * V,
                    ),
                ),
            ],
            [4, 1],
            [240, 32],
        )

    def _strict_kda_fwd_state_output(
        v: torch.Tensor,
        beta: torch.Tensor,
        Akk: torch.Tensor,
        gk: torch.Tensor,
        Aqk: torch.Tensor,
        ws: torch.Tensor,
        scale: float,
        initial_state: torch.Tensor | None = None,
        output_final_state: bool = False,
        cu_seqlens: torch.LongTensor | None = None,
        chunk_size: int = 16,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        B, _, HV, packed_K = ws.shape
        K = packed_K // 3
        T_actual = v.shape[1]
        V = v.shape[-1]
        BT = chunk_size

        if cu_seqlens is None:
            N = B
            chunk_offsets = None
        else:
            N = len(cu_seqlens) - 1
            chunk_offsets = prepare_chunk_offsets(cu_seqlens, BT)

        final_state = None
        if output_final_state:
            final_state = ws.new_empty(N, HV, V, K, dtype=torch.float32)

        o = torch.empty(B, T_actual, HV, V, device=ws.device, dtype=v.dtype)

        h0_arg = (
            initial_state
            if initial_state is not None
            else ws.new_empty(1, dtype=torch.float32)
        )
        ht_arg = (
            final_state
            if final_state is not None
            else ws.new_empty(1, dtype=torch.float32)
        )

        use_host_descriptors = (
            cu_seqlens is None and T_actual % BT == 0 and TensorDescriptor is not None
        )
        if use_host_descriptors:
            NT_total = ws.shape[1] // BT
            descriptor_rows = B * HV * NT_total * BT
            ws_desc_arg = TensorDescriptor(
                ws,
                shape=[descriptor_rows, HV * 3 * K],
                strides=[HV * 3 * K, 1],
                block_shape=[BT, K],
            )
            gk_desc_arg = TensorDescriptor(
                gk,
                shape=[gk.shape[0], HV * K],
                strides=[HV * K, 1],
                block_shape=[1, K],
            )
            Aqk_desc_arg = TensorDescriptor(
                Aqk,
                shape=[descriptor_rows, BT],
                strides=[BT, 1],
                block_shape=[BT, BT],
            )
            Akk_desc_arg = TensorDescriptor(
                Akk,
                shape=[descriptor_rows, BT],
                strides=[BT, 1],
                block_shape=[BT, BT],
            )
            output_desc_arg = TensorDescriptor(
                o,
                shape=[B * T_actual, HV * V],
                strides=[HV * V, 1],
                block_shape=[BT, 128],
            )
        else:
            ws_desc_arg = ws
            gk_desc_arg = gk
            Aqk_desc_arg = Aqk
            Akk_desc_arg = Akk
            output_desc_arg = o

        _strict_kda_fwd_state_output_kernel[(1, N * HV)](
            v=v,
            beta=beta,
            gk=gk,
            Aqk=Aqk,
            Akk=Akk,
            o=o,
            ws=ws,
            h0=h0_arg,
            ht=ht_arg,
            ws_host_desc=ws_desc_arg,
            gk_host_desc=gk_desc_arg,
            Aqk_host_desc=Aqk_desc_arg,
            Akk_host_desc=Akk_desc_arg,
            output_host_desc=output_desc_arg,
            cu_seqlens=cu_seqlens,
            chunk_offsets=chunk_offsets,
            scale=scale,
            T=T_actual,
            NT_TOTAL=ws.shape[1] // BT,
            HV=HV,
            K=K,
            V=V,
            BT=BT,
            BV=128,
            USE_HOST_DESCRIPTORS=use_host_descriptors,
            num_warps=4,
        )

        return o, final_state


def chunk_kda_fwd_infer_strict_tle(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    state_v_first: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_indices: torch.LongTensor | None = None,
    chunk_size: int = 16,
    safe_gate: bool = False,
    lower_bound: float | None = None,
    A_log: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    reason = strict_tle_input_error(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        initial_state=initial_state,
        use_qk_l2norm_in_kernel=True,
        use_gate_in_kernel=True,
        use_beta_sigmoid_in_kernel=True,
        allow_neg_eigval=False,
        state_v_first=state_v_first,
        cu_seqlens=cu_seqlens,
        safe_gate=safe_gate,
        lower_bound=lower_bound,
        A_log=A_log,
        dt_bias=dt_bias,
        chunk_size=chunk_size,
    )
    if reason is not None:
        raise ValueError(reason)

    triton.set_allocator(_allocate_triton_workspace)

    if scale is None:
        scale = q.shape[-1] ** -0.5

    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, chunk_size)

    ws, Aqk, Akk, g_last = _strict_kda_fwd_intra(
        q=q,
        k=k,
        g=g,
        beta=beta,
        scale=scale,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        chunk_size=chunk_size,
        lower_bound=lower_bound,
        A_log=A_log,
        dt_bias=dt_bias,
    )

    return _strict_kda_fwd_state_output(
        v=v,
        beta=beta,
        Akk=Akk,
        gk=g_last,
        Aqk=Aqk,
        ws=ws,
        scale=scale,
        initial_state=initial_state,
        output_final_state=output_final_state,
        cu_seqlens=cu_seqlens,
        chunk_size=chunk_size,
    )


# =============================================================================
# Triton fallback path (portable, used when TLE is unavailable)
# =============================================================================


@triton.jit
def _softplus(x):
    return tl.where(x <= 20.0, tl.log(1.0 + tl.exp(x)), x)


# Tile per backend.  The kernel is launch bound at small T, so the tile only
# moves the bandwidth bound shapes: 32 tokens per program with two warps beats
# the historical 16/4 on the CUDA like backends (H100 1.01-1.08x, C550
# 1.02-1.09x, MTT S5000 1.03-1.07x) and replaces the old 64/2 C550 default
# there, while the Hygon and PPU backends lose ~6% at 32/2 and keep 16/4.
_GATE_WIDE_TILE = _is_nvidia_device() or _is_maca_device() or _is_musa_device()
_GATE_BT_DEFAULT = 32 if _GATE_WIDE_TILE else 16
_GATE_WARPS_DEFAULT = 8 if _IS_PPU else (2 if _GATE_WIDE_TILE else 4)
_GATE_BT = int(os.environ.get("FG_KDA_GATE_BT", str(_GATE_BT_DEFAULT)))
_GATE_WARPS_ENV = os.environ.get("FG_KDA_GATE_WARPS")
_GATE_WARPS = int(_GATE_WARPS_ENV or str(_GATE_WARPS_DEFAULT))


# The row kernel's tile is BT x (H*D); on the NPU a 4-token tile (the older
# 2048-column default at H*D=512) turns into thousands of tiny programs and
# costs ~3x on Ascend, so the NPU default keeps BT=16 instead.
_GATE_ROW_BLOCK_DEFAULT = (
    "16384" if _is_ascend_like() else ("4096" if _is_maca_device() else "2048")
)
# Hygon: the row kernel streams a BT x (H*D) fp32 tile, so the tile width sets
# how many bytes are in flight per CTA.  The 2048 column default leaves the
# 32768 row at 100.2 us (1.02 TB/s of the ~1.2 TB/s the part sustains) and the
# 8192 row at 33.3 us; 8192 columns reaches 94.9 us and 30.6 us, i.e. 1.015x /
# 1.090x against the vendor op (cell 0.961 -> 1.015, mean 0.970 -> 1.053).
if _is_hcu_device():
    # 4096 columns per program measured on BW1000: the 32768 row stays ~1.58x
    # and the 8192 row rises from 0.94-0.98x to 1.07-1.15x, while 2048 loses
    # that row again (0.96/0.90) and disabling the row kernel gives ~1.00x.
    _GATE_ROW_BLOCK_DEFAULT = "4096"
_GATE_ROW_BLOCK = int(os.environ.get("FG_KDA_GATE_ROW_BLOCK", _GATE_ROW_BLOCK_DEFAULT))


# Below this token count the per-program row tile is too small to pay for its
# setup: the older (token-tile x head) kernel is measurably faster there.
_GATE_ROW_MIN_T = int(os.environ.get("FG_KDA_GATE_ROW_MIN_T", "16384"))


@triton.jit
def _kda_gate_beta_row_kernel(
    raw_g,
    raw_beta,
    A_log,
    dt_bias,
    gate,
    beta_out,
    lower_bound,
    softplus_beta: tl.constexpr,
    softplus_threshold: tl.constexpr,
    T,
    stride_g_batch: tl.constexpr,
    stride_g_token: tl.constexpr,
    stride_gate_batch: tl.constexpr,
    stride_beta_batch: tl.constexpr,
    stride_beta_token: tl.constexpr,
    stride_beta_out_batch: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    HD: tl.constexpr,
    HB: tl.constexpr,
    BT: tl.constexpr,
    HAS_DT_BIAS: tl.constexpr,
    USE_LOWER_BOUND: tl.constexpr,
    USE_EXP2: tl.constexpr,
):
    """Whole-row variant: each program owns ``BT`` tokens x ``H*D`` columns.

    ``g``/``gate`` are laid out ``(B, T, H, D)``, so the ``H*D`` columns of one
    token are contiguous: the load is one contiguous ``H*D`` slice per token and
    the store is a contiguous ``H*D*4`` byte slice per token.  The per-head
    ``A_log``/``dt_bias`` values are reproduced from the column index instead of
    indexing per (token, head) program, and the ``sigmoid(beta)`` pass rides in
    the same program (one row of ``H`` betas per token), so a single launch does
    the whole op.
    """
    i_t, i_b = tl.program_id(0), tl.program_id(1)
    o_t = i_t * BT + tl.arange(0, BT)
    o_c = tl.arange(0, HD)
    m_t = o_t < T
    m_tc = m_t[:, None]

    p_g = raw_g + i_b * stride_g_batch + o_t[:, None] * stride_g_token + o_c[None, :]
    b_g = tl.load(p_g, mask=m_tc, other=0.0).to(tl.float32)
    if HAS_DT_BIAS:
        b_g += tl.load(dt_bias + o_c).to(tl.float32)[None, :]

    o_h = o_c // D
    b_a = tl.exp(tl.load(A_log + o_h).to(tl.float32))
    if USE_LOWER_BOUND:
        if USE_EXP2:
            b_gate = lower_bound * (
                1.0 / (1.0 + tl.exp2(-b_a[None, :] * b_g * 1.4426950408889634))
            )
        else:
            b_gate = lower_bound * tl.sigmoid(b_a[None, :] * b_g)
    else:
        b_scaled = b_g * softplus_beta
        b_softplus = tl.where(
            b_scaled > softplus_threshold,
            b_g,
            tl.log(1.0 + tl.exp(b_scaled)) / softplus_beta,
        )
        b_gate = -b_a[None, :] * b_softplus

    p_gate = gate + i_b * stride_gate_batch + o_t[:, None] * (H * D) + o_c[None, :]
    tl.store(p_gate, b_gate, mask=m_tc)

    o_b = tl.arange(0, HB)
    m_b = m_tc & (o_b[None, :] < H)
    b_beta = tl.load(
        raw_beta
        + i_b * stride_beta_batch
        + o_t[:, None] * stride_beta_token
        + o_b[None, :],
        mask=m_b,
        other=0.0,
    ).to(tl.float32)
    tl.store(
        beta_out + i_b * stride_beta_out_batch + o_t[:, None] * H + o_b[None, :],
        tl.sigmoid(b_beta),
        mask=m_b,
    )


def _launch_gate_row(
    raw_g: torch.Tensor,
    raw_beta: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor | None,
    gate: torch.Tensor,
    beta_out: torch.Tensor,
    lower_bound: float | None,
    softplus_beta: float,
    softplus_threshold: float,
) -> bool:
    """Fire the whole-row gate kernel when the layout allows it.

    Returns False (leaving the caller's default kernel in charge) when ``H*D``
    is not a power of two, the tensors are not contiguous along the last dims,
    or the switch ``FG_KDA_GATE_ROW=0`` asks for the older tile kernel.
    """
    if os.environ.get("FG_KDA_GATE_ROW", "1").strip() == "0":
        return False
    B, T, H, D = raw_g.shape
    hd = H * D
    # PPU keeps its older token-tile kernel below the threshold: at T=8192 the
    # row tile costs ~4% there while it wins everywhere else.
    if (T < _GATE_ROW_MIN_T and _IS_PPU) or hd & (hd - 1):
        return False
    if raw_g.stride()[2:] != (D, 1) or raw_beta.stride(2) != 1:
        return False
    if gate.stride() != (T * H * D, H * D, D, 1):
        return False
    if beta_out.stride() != (T * H, H, 1):
        return False
    if A_log.numel() != H:
        return False
    # The row kernel holds BT x (H*D) fp32 tiles plus their staging copies in
    # registers/UB.  At H*D=2048 the 16-row tile asks bishengir for ~2 MiB of
    # AIV UB (192 KiB available) and the kernel is rejected ("ub overflow,
    # requires 2105344 bits while 1572864 bits available"), so the Ascend tile
    # is capped by bytes rather than by rows.
    block = _GATE_ROW_BLOCK
    if _is_ascend_like() and hd >= 1024:
        block = min(block, 8192)
    bt = min(16, max(1, block // hd))
    _kda_gate_beta_row_kernel[(triton.cdiv(T, bt), B)](
        raw_g,
        raw_beta,
        A_log,
        dt_bias if dt_bias is not None else A_log,
        gate,
        beta_out,
        float(lower_bound) if lower_bound is not None else 0.0,
        softplus_beta,
        softplus_threshold,
        T,
        raw_g.stride(0),
        raw_g.stride(1),
        gate.stride(0),
        raw_beta.stride(0),
        raw_beta.stride(1),
        beta_out.stride(0),
        H=H,
        D=D,
        HD=hd,
        HB=triton.next_power_of_2(H),
        BT=bt,
        HAS_DT_BIAS=dt_bias is not None,
        USE_LOWER_BOUND=lower_bound is not None,
        USE_EXP2=_is_hcu_device(),
        num_warps=4,
    )
    return True


def _launch_gate_kernel(
    raw_g: torch.Tensor,
    raw_beta: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor | None,
    gate: torch.Tensor,
    beta_out: torch.Tensor,
    lower_bound: float | None,
    softplus_beta: float,
    softplus_threshold: float,
) -> None:
    B, T, H, D = raw_g.shape
    if _launch_gate_row(
        raw_g,
        raw_beta,
        A_log,
        dt_bias,
        gate,
        beta_out,
        lower_bound,
        softplus_beta,
        softplus_threshold,
    ):
        return
    # 16 tokens per program measured best at every T on PPU (1.05x vs 0.91x at
    # BT=64, T=1024) and on H100 (1.04-1.09x vs 1.01-1.07x); BT>=128 with one
    # warp collapses to 0.1-0.4x, so keep the tile small and the grid wide.
    # MACA is the exception (64 KB shared memory, one warp pair per CTA): there
    # BT=64 with two warps gives bf16 gate 1.072x where BT=16 gives 1.011x and
    # fp16 is unchanged (1.077x vs 1.075x), so the C550 default is 64/2.
    BT = _GATE_BT if T >= 128 else min(_GATE_BT, 16)
    warps = _GATE_WARPS
    if _IS_PPU and warps == 8 and _GATE_WARPS_ENV is None and T >= 16384:
        warps = 4
    _kda_gate_beta_fwd_kernel[(triton.cdiv(T, BT), H, B)](
        raw_g,
        raw_beta,
        A_log,
        dt_bias if dt_bias is not None else A_log,
        gate,
        beta_out,
        float(lower_bound) if lower_bound is not None else 0.0,
        float(softplus_beta),
        float(softplus_threshold),
        T,
        raw_g.stride(0),
        raw_g.stride(1),
        raw_beta.stride(0),
        raw_beta.stride(1),
        gate.stride(0),
        beta_out.stride(0),
        H,
        D,
        BT,
        triton.next_power_of_2(D),
        dt_bias is not None,
        lower_bound is not None,
        _pdl_enabled(),
        num_warps=warps,
    )


def fused_kda_gate_beta(
    raw_g: torch.Tensor,
    raw_beta: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor | None = None,
    lower_bound: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """vLLM ``_fused_kda_gate_beta``: gate + ``sigmoid(beta)``, float32 outputs."""
    B, T, H, D = raw_g.shape
    assert raw_beta is not None
    assert raw_beta.shape == (B, T, H)
    assert raw_g.stride()[2:] == (D, 1)
    assert raw_beta.stride(2) == 1
    assert A_log.numel() == H

    # The intra kernel only ever casts the gate to f32 for its arithmetic, so a
    # caller that feeds it straight back can keep the input dtype and halve the
    # traffic on the largest tensor (134 MB -> 67 MB at T=8192, H=32, D=128).
    gate = torch.empty((B, T, H, D), dtype=torch.float32, device=raw_g.device)
    beta_out = torch.empty((B, T, H), dtype=torch.float32, device=raw_beta.device)
    if T > 0:
        _launch_gate_kernel(
            raw_g, raw_beta, A_log, dt_bias, gate, beta_out, lower_bound, 1.0, 20.0
        )
    return gate, beta_out


def fused_kda_gate(
    g: torch.Tensor,
    A: torch.Tensor,
    head_k_dim: int,
    g_bias: torch.Tensor | None = None,
    beta: float = 1.0,
    threshold: float = 20.0,
    lower_bound: float | None = None,
) -> torch.Tensor:
    """vLLM ``fused_kda_gate``: gate activation only.

    Accepts ``[B, T, H, D]`` or a flattened ``[B, T, H * D]`` layout, in which
    case ``head_k_dim`` is the key dim.  Returns float32, keeping the flattened
    layout when the input was flattened.
    """
    flat = g.dim() == 3
    if flat:
        D = int(head_k_dim)
        if g.shape[-1] % D:
            raise ValueError(
                f"g.shape[-1]={g.shape[-1]} is not a multiple of head_k_dim={D}"
            )
        B, T = g.shape[0], g.shape[1]
        H = g.shape[-1] // D
        g4 = g.reshape(B, T, H, D)
    else:
        B, T, H, D = g.shape
        g4 = g
    if A.numel() != H:
        raise ValueError(f"A must have H={H} entries, got {A.numel()}")
    if g_bias is not None and g_bias.numel() != H * D:
        raise ValueError(
            f"g_bias must contain H*K={H * D} elements, got {g_bias.numel()}"
        )
    gate = torch.empty((B, T, H, D), dtype=torch.float32, device=g4.device)
    dummy_beta = torch.empty((B, T, H), dtype=torch.float32, device=g4.device)
    if T > 0:
        _launch_gate_kernel(
            g4, dummy_beta, A, g_bias, gate, dummy_beta, lower_bound, beta, threshold
        )
    return gate


@triton.jit
def _kda_gate_chunk_cumsum_kernel(
    gate,
    out,
    T,
    stride_g_b,
    stride_g_t,
    stride_o_b,
    stride_o_t,
    H: tl.constexpr,
    D: tl.constexpr,
    CHUNK: tl.constexpr,
    BT: tl.constexpr,
    BD: tl.constexpr,
    RCP: tl.constexpr,
):
    """Chunk-local cumulative log2 gate, written straight into ``out``.

    ``gate`` already holds the activated log gate; this pass only sums the rows
    of each ``CHUNK``-token block and rescales by ``RCP_LN2``.  Rows past ``T``
    are masked to zero, so the padded tail of the last block is dropped instead
    of materialised.
    """
    i_c = tl.program_id(0)
    i_h = tl.program_id(1)
    i_b = tl.program_id(2)
    o_l = tl.arange(0, BT)
    o_t = i_c * CHUNK + o_l
    row = (o_l < CHUNK) & (o_t < T)
    base_g = gate + i_b * stride_g_b + i_h * D
    base_o = out + i_b * stride_o_b + i_h * D
    for i_d in range(0, tl.cdiv(D, BD)):
        o_d = i_d * BD + tl.arange(0, BD)
        m = row[:, None] & (o_d < D)[None, :]
        b_g = tl.load(
            base_g + o_t[:, None] * stride_g_t + o_d[None, :], mask=m, other=0.0
        )
        b_c = tl.cumsum(b_g.to(tl.float32), axis=0) * RCP
        tl.store(
            base_o + o_t[:, None] * stride_o_t + o_d[None, :],
            b_c.to(out.dtype.element_ty),
            mask=m,
        )


def fused_kda_gate_chunk_cumsum(
    raw_g: torch.Tensor,
    raw_beta: torch.Tensor,
    A_log: torch.Tensor,
    g_bias: torch.Tensor | None = None,
    beta: float = 1.0,
    threshold: float = 20.0,
    lower_bound: float | None = None,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_indices: torch.LongTensor | None = None,
    chunk_size: int = 64,
    output_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """vLLM ``fused_kda_gate_chunk_cumsum``: gate + chunk-local cumsum in log2.

    The activation runs in the fused gate kernel (``beta``/``threshold`` are
    forwarded); the chunk-local cumulative sum and the ``RCP_LN2`` rescale are
    fused into one Triton pass that sums each chunk in float32 and writes the
    result in ``output_dtype``.  ``cu_seqlens`` is not supported here (raise
    when given); loop over sequences in the caller instead.
    """
    if cu_seqlens is not None:
        raise NotImplementedError(
            "fused_kda_gate_chunk_cumsum does not support cu_seqlens; loop over "
            "sequences instead"
        )
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")
    B, T, H, D = raw_g.shape
    # The intra kernel only ever casts the gate to f32 for its arithmetic, so a
    # caller that feeds it straight back can keep the input dtype and halve the
    # traffic on the largest tensor (134 MB -> 67 MB at T=8192, H=32, D=128).
    gate = torch.empty(
        (B, T, H, D), dtype=output_dtype or torch.float32, device=raw_g.device
    )
    beta_out = torch.empty((B, T, H), dtype=torch.float32, device=raw_g.device)
    if T > 0:
        _launch_gate_kernel(
            raw_g, raw_beta, A_log, g_bias, gate, beta_out, lower_bound, beta, threshold
        )
    summed = torch.empty(
        (B, T, H, D), dtype=output_dtype or torch.float32, device=raw_g.device
    )
    if T > 0:
        _kda_gate_chunk_cumsum_kernel[(triton.cdiv(T, chunk_size), H, B)](
            gate,
            summed,
            T,
            gate.stride(0),
            gate.stride(1),
            summed.stride(0),
            summed.stride(1),
            H,
            D,
            chunk_size,
            triton.next_power_of_2(chunk_size),
            min(triton.next_power_of_2(D), 64),
            RCP_LN2,
            num_warps=4,
        )
    return summed, beta_out


@triton.heuristics(
    {
        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
        "STORE_QG": lambda args: args["qg"] is not None,
        "STORE_KG": lambda args: args["kg"] is not None,
        "USE_GATE_IN_KERNEL": lambda args: args["A_log"] is not None,
        "USE_QK_L2NORM": lambda args: args["use_qk_l2norm"],
        "APPLY_BETA_SIGMOID": lambda args: args["apply_beta_sigmoid"],
        "USE_LOWER_BOUND": lambda args: args["lower_bound"] is not None,
        "HAS_DT_BIAS": lambda args: args["dt_bias"] is not None,
    }
)
@triton.autotune(
    configs=_INTRA_TUNED_CONFIGS,
    # The winning intra tile is shape-dependent: PPU T=512 K=V=128 picks
    # BK=16 (~14% faster than BK=32/64), while long rows stay on wider tiles.
    # DTYPE_ID splits fp16 and bf16: H100 fused bf16 T=512 was ~3x slower when
    # it reused the fp16 winner of the same shape.
    key=["H", "HV", "K", "V", "BT", "BOUNDED_INTRA", "T", "DTYPE_ID"],
)
@triton.jit(do_not_specialize=["T"])
def _kda_fwd_intra_triton_kernel(
    q,
    k,
    v,
    g,
    beta,
    w,
    u,
    qg,
    kg,
    Aqk,
    Akk,
    g_out,
    A_log,
    dt_bias,
    lower_bound,
    scale,
    g_scale,
    l2norm_eps,
    use_qk_l2norm,
    apply_beta_sigmoid,
    cu_seqlens,
    chunk_indices,
    T,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    STORE_QG: tl.constexpr,
    STORE_KG: tl.constexpr,
    USE_GATE_IN_KERNEL: tl.constexpr,
    USE_QK_L2NORM: tl.constexpr,
    APPLY_BETA_SIGMOID: tl.constexpr,
    USE_LOWER_BOUND: tl.constexpr,
    HAS_DT_BIAS: tl.constexpr,
    CUMULATIVE_G: tl.constexpr,
    BOUNDED_INTRA: tl.constexpr,
    DTYPE_ID: tl.constexpr,
):
    i_t, i_bh = tl.program_id(0), tl.program_id(1)
    i_b, i_hv = i_bh // HV, i_bh % HV
    i_h = i_hv // (HV // H)

    if IS_VARLEN:
        i_n, i_t = tl.load(chunk_indices + i_t * 2).to(tl.int32), tl.load(
            chunk_indices + i_t * 2 + 1
        ).to(tl.int32)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int32), tl.load(
            cu_seqlens + i_n + 1
        ).to(tl.int32)
        T = eos - bos
    else:
        bos, eos = i_b * T, i_b * T + T

    if i_t * BT >= T:
        return

    q += (bos * H + i_h) * K
    k += (bos * H + i_h) * K
    g += (bos * HV + i_hv) * K
    g_out += (bos * HV + i_hv) * K
    v += (bos * HV + i_hv) * V
    Aqk += (bos * HV + i_hv) * BT
    Akk += (bos * HV + i_hv) * BT
    w += (bos * HV + i_hv) * K
    u += (bos * HV + i_hv) * V
    beta += bos * HV + i_hv
    if STORE_QG:
        qg += (bos * HV + i_hv) * K
    if STORE_KG:
        kg += (bos * HV + i_hv) * K

    o_i = tl.arange(0, BT)
    o_c = i_t * BT + o_i
    m_c = o_c < T

    # Phase 0: L2 norm on q/k (optional) + beta sigmoid (optional)
    if USE_QK_L2NORM:
        b_q_ss = tl.zeros([BT], dtype=tl.float32)
        b_k_ss = tl.zeros([BT], dtype=tl.float32)
        for i_k in range(tl.cdiv(K, BK)):
            p_q = tl.make_block_ptr(
                q, (T, K), (H * K, 1), (i_t * BT, i_k * BK), (BT, BK), (1, 0)
            )
            p_k = tl.make_block_ptr(
                k, (T, K), (H * K, 1), (i_t * BT, i_k * BK), (BT, BK), (1, 0)
            )
            b_q = tl.load(p_q, boundary_check=(0, 1)).to(tl.float32)
            b_k = tl.load(p_k, boundary_check=(0, 1)).to(tl.float32)
            b_q_ss += tl.sum(b_q * b_q, 1)
            b_k_ss += tl.sum(b_k * b_k, 1)

        b_q_rstd = 1.0 / tl.sqrt(b_q_ss + l2norm_eps)
        b_k_rstd = 1.0 / tl.sqrt(b_k_ss + l2norm_eps)

    p_beta = tl.make_block_ptr(beta, (T,), (HV,), (i_t * BT,), (BT,), (0,))
    b_beta = tl.load(p_beta, boundary_check=(0,)).to(tl.float32)
    if APPLY_BETA_SIGMOID:
        b_beta = tl.sigmoid(b_beta)

    # Phase 1: cumsum(g) + intra-chunk Aqk/Akk
    b_Aqk = tl.zeros([BT, BT], dtype=tl.float32)
    b_Akk = tl.zeros([BT, BT], dtype=tl.float32)

    if USE_GATE_IN_KERNEL:
        b_A = exp2(tl.load(A_log + i_hv).to(tl.float32) * g_scale)

    for i_k in range(tl.cdiv(K, BK)):
        p_q = tl.make_block_ptr(
            q, (T, K), (H * K, 1), (i_t * BT, i_k * BK), (BT, BK), (1, 0)
        )
        p_k = tl.make_block_ptr(
            k, (T, K), (H * K, 1), (i_t * BT, i_k * BK), (BT, BK), (1, 0)
        )
        p_g = tl.make_block_ptr(
            g, (T, K), (HV * K, 1), (i_t * BT, i_k * BK), (BT, BK), (1, 0)
        )

        b_q = tl.load(p_q, boundary_check=(0, 1)).to(tl.float32)
        b_k = tl.load(p_k, boundary_check=(0, 1)).to(tl.float32)
        if USE_QK_L2NORM:
            b_q = b_q * b_q_rstd[:, None]
            b_k = b_k * b_k_rstd[:, None]
        b_g = tl.load(p_g, boundary_check=(0, 1)).to(tl.float32)
        # CUMULATIVE_G=True: g already holds the chunk-local cumsum scaled by
        # RCP_LN2, so it goes straight into exp2 with no activation or cumsum.
        if not CUMULATIVE_G:
            if USE_GATE_IN_KERNEL:
                if HAS_DT_BIAS:
                    p_dt = tl.make_block_ptr(
                        dt_bias + i_hv * K, (K,), (1,), (i_k * BK,), (BK,), (0,)
                    )
                    b_bias = tl.load(p_dt, boundary_check=(0,)).to(tl.float32)
                    b_g = b_g + b_bias[None, :]
                if USE_LOWER_BOUND:
                    b_g = (lower_bound * g_scale) * tl.sigmoid(b_A * b_g)
                else:
                    b_g = -b_A * _softplus(b_g) * g_scale
            else:
                b_g = b_g * g_scale
            b_g = tl.cumsum(b_g, axis=0)

        p_g_out = tl.make_block_ptr(
            g_out, (T, K), (HV * K, 1), (i_t * BT, i_k * BK), (BT, BK), (1, 0)
        )
        tl.store(p_g_out, b_g.to(g_out.dtype.element_ty), boundary_check=(0, 1))

        # A[t, s] = exp2(g[t] - g[s]); see _intra_span_is_bounded for why the
        # two forms exist and which one is provably safe for this launch.
        # BOUNDED_INTRA is a constexpr, so exactly one of these is compiled.
        if BOUNDED_INTRA:
            b_gq = tl.where(m_c[:, None], exp2(b_g), tl.zeros([BT, BK], tl.float32))
            b_gk = tl.where(m_c[:, None], exp2(-b_g), tl.zeros([BT, BK], tl.float32))

            b_kgt = tl.trans(b_k * b_gk)
            b_Aqk += tl.dot(b_q * b_gq, b_kgt)
            b_Akk += tl.dot(b_k * b_gq, b_kgt)
        else:
            # Clamping at 0 keeps the discarded (s > t) half finite; the causal
            # mask below drops it, so it needs no mask of its own here.
            b_dg = b_g[:, None, :] - b_g[None, :, :]  # [BT, BT, BK]
            b_w = exp2(tl.minimum(b_dg, 0.0))
            b_Aqk += tl.sum(b_q[:, None, :] * b_k[None, :, :] * b_w, axis=2)
            b_Akk += tl.sum(b_k[:, None, :] * b_k[None, :, :] * b_w, axis=2)

    # Causal mask
    m_Aqk = o_i[:, None] >= o_i[None, :]
    m_Akk = o_i[:, None] > o_i[None, :]
    m_I = o_i[:, None] == o_i[None, :]

    b_Aqk = tl.where(m_Aqk, b_Aqk * scale, 0.0)
    b_Akk = tl.where(m_Akk, b_Akk * b_beta[:, None], 0.0)

    p_Aqk = tl.make_block_ptr(
        Aqk, (T, BT), (HV * BT, 1), (i_t * BT, 0), (BT, BT), (1, 0)
    )
    tl.store(p_Aqk, b_Aqk.to(Aqk.dtype.element_ty), boundary_check=(0, 1))

    # Phase 2: Solve (I + L)^{-1} via parallel prefix
    b_L = b_Akk.to(tl.float16)
    b_Ai = m_I.to(tl.float16) - b_L
    b_L2 = _dot_f16(b_L, b_L)
    b_Ai = b_Ai + _dot_f16(b_Ai, b_L2)
    b_L4 = _dot_f16(b_L2, b_L2)
    b_Ai = b_Ai + _dot_f16(b_Ai, b_L4)
    b_L8 = _dot_f16(b_L4, b_L4)
    b_Ai = b_Ai + _dot_f16(b_Ai, b_L8)

    p_Akk_out = tl.make_block_ptr(
        Akk, (T, BT), (HV * BT, 1), (i_t * BT, 0), (BT, BT), (1, 0)
    )
    tl.store(p_Akk_out, b_Ai.to(Akk.dtype.element_ty), boundary_check=(0, 1))

    # Phase 3: w, u, qg, kg
    for i_v in range(tl.cdiv(V, BV)):
        p_v = tl.make_block_ptr(
            v, (T, V), (HV * V, 1), (i_t * BT, i_v * BV), (BT, BV), (1, 0)
        )
        p_u = tl.make_block_ptr(
            u, (T, V), (HV * V, 1), (i_t * BT, i_v * BV), (BT, BV), (1, 0)
        )
        b_v = tl.load(p_v, boundary_check=(0, 1))
        b_vb = (b_v * b_beta[:, None]).to(b_v.dtype)
        b_u = tl.dot(b_Ai.to(b_vb.dtype), b_vb)
        tl.store(p_u, b_u.to(u.dtype.element_ty), boundary_check=(0, 1))

    for i_k in range(tl.cdiv(K, BK)):
        p_k = tl.make_block_ptr(
            k, (T, K), (H * K, 1), (i_t * BT, i_k * BK), (BT, BK), (1, 0)
        )
        p_gk = tl.make_block_ptr(
            g_out, (T, K), (HV * K, 1), (i_t * BT, i_k * BK), (BT, BK), (1, 0)
        )
        b_k = tl.load(p_k, boundary_check=(0, 1)).to(tl.float32)
        if USE_QK_L2NORM:
            b_k = b_k * b_k_rstd[:, None]
        b_gk = tl.load(p_gk, boundary_check=(0, 1)).to(tl.float32)
        b_kb = b_k * b_beta[:, None] * exp2(b_gk)

        if STORE_QG:
            p_q = tl.make_block_ptr(
                q, (T, K), (H * K, 1), (i_t * BT, i_k * BK), (BT, BK), (1, 0)
            )
            p_qg_out = tl.make_block_ptr(
                qg, (T, K), (HV * K, 1), (i_t * BT, i_k * BK), (BT, BK), (1, 0)
            )
            b_q = tl.load(p_q, boundary_check=(0, 1)).to(tl.float32)
            if USE_QK_L2NORM:
                b_q = b_q * b_q_rstd[:, None]
            b_qg_val = b_q * exp2(b_gk)
            tl.store(p_qg_out, b_qg_val.to(qg.dtype.element_ty), boundary_check=(0, 1))

        if STORE_KG:
            o_k = i_k * BK + tl.arange(0, BK)
            m_k = o_k < K
            last_idx = tl.minimum(i_t * BT + BT, T) - 1
            b_gn = tl.load(g_out + last_idx * HV * K + o_k, mask=m_k, other=0.0).to(
                tl.float32
            )
            b_kg_val = b_k * tl.where(m_c[:, None], exp2(b_gn[None, :] - b_gk), 0)
            p_kg_out = tl.make_block_ptr(
                kg, (T, K), (HV * K, 1), (i_t * BT, i_k * BK), (BT, BK), (1, 0)
            )
            tl.store(p_kg_out, b_kg_val.to(kg.dtype.element_ty), boundary_check=(0, 1))

        p_w = tl.make_block_ptr(
            w, (T, K), (HV * K, 1), (i_t * BT, i_k * BK), (BT, BK), (1, 0)
        )
        b_w = tl.dot(b_Ai.to(b_kb.to(b_k.dtype).dtype), b_kb.to(b_k.dtype))
        tl.store(p_w, b_w.to(w.dtype.element_ty), boundary_check=(0, 1))


def _kda_fwd_intra_triton(
    q,
    k,
    v,
    g,
    beta,
    scale,
    cu_seqlens=None,
    chunk_indices=None,
    chunk_size=16,
    lower_bound=None,
    A_log=None,
    dt_bias=None,
    use_qk_l2norm=True,
    apply_beta_sigmoid=True,
    cumulative_g=False,
    rebase_g=False,
    span_pt=None,
):
    """Fused intra-chunk computation. Returns (w, u, qg, kg, Aqk, Akk, g_cumsum).

    ``cumulative_g=True`` means ``g`` is the chunk-local cumsum, already scaled
    by ``RCP_LN2``: the kernel skips the gate activation and the cumsum, which
    matches FLA's ``with_cumulative_g`` entry. ``rebase_g=True`` means that
    cumsum was taken in 16-token steps, so a 32-token kernel rebases per block.
    """
    B, T_len, H, K = q.shape
    HV = g.shape[2]
    V = v.shape[-1]
    BT = chunk_size

    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    NT = triton.cdiv(T_len, BT) if cu_seqlens is None else len(chunk_indices)
    grid = (NT, B * HV)

    if BT == 32:
        return _kda_fwd_intra32_triton(
            q,
            k,
            v,
            g,
            beta,
            scale,
            cu_seqlens,
            chunk_indices,
            lower_bound,
            A_log,
            dt_bias,
            use_qk_l2norm,
            apply_beta_sigmoid,
            cumulative_g,
            rebase_g,
        )

    g_out = torch.empty(B, T_len, HV, K, device=q.device, dtype=torch.float32)
    w = torch.empty(B, T_len, HV, K, device=q.device, dtype=q.dtype)
    u = torch.empty(B, T_len, HV, V, device=q.device, dtype=q.dtype)
    qg = torch.empty(B, T_len, HV, K, device=q.device, dtype=q.dtype)
    kg = torch.empty(B, T_len, HV, K, device=q.device, dtype=q.dtype)
    if BT == 64 and _KDA_BT64 and use_qk_l2norm:
        return _kda_fwd_intra64_triton(
            q,
            k,
            v,
            g,
            beta,
            scale,
            cu_seqlens,
            chunk_indices,
            lower_bound,
            A_log,
            dt_bias,
            apply_beta_sigmoid,
            cumulative_g,
        )

    Aqk = torch.empty(B, T_len, HV, BT, device=q.device, dtype=q.dtype)
    Akk = torch.empty(B, T_len, HV, BT, device=q.device, dtype=q.dtype)

    _kda_fwd_intra_triton_kernel[grid](
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        w=w,
        u=u,
        qg=qg,
        kg=kg,
        Aqk=Aqk,
        Akk=Akk,
        g_out=g_out,
        A_log=A_log,
        dt_bias=dt_bias,
        lower_bound=lower_bound,
        scale=scale,
        g_scale=RCP_LN2,
        l2norm_eps=1e-6,
        use_qk_l2norm=use_qk_l2norm,
        apply_beta_sigmoid=apply_beta_sigmoid,
        CUMULATIVE_G=cumulative_g,
        BOUNDED_INTRA=_intra_form_bounded(
            g,
            lower_bound,
            BT,
            activate=A_log is not None,
            cumulative=cumulative_g,
            span_pt=span_pt,
            t_len=T_len,
            n_bh=B * H,
        ),
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        T=T_len,
        H=H,
        HV=HV,
        K=K,
        V=V,
        BT=BT,
        DTYPE_ID=(
            0 if q.dtype == torch.float16 else (1 if q.dtype == torch.bfloat16 else 2)
        ),
    )
    return w, u, qg, kg, Aqk, Akk, g_out


@triton.heuristics(
    {
        "USE_INITIAL_STATE": lambda args: args["h0"] is not None,
        "STORE_FINAL_STATE": lambda args: args["ht"] is not None,
        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
    }
)
# ``UNROLL`` belongs in the key: it decides how many state slices the kernel
# keeps live, so a config tuned for a short chain (unroll 2) can need more
# shared memory than the device has once the same shape grows and the chain is
# unrolled 8 deep.  Without it the tuner reuses the short-chain winner and the
# launch fails with ``out of resource: shared memory`` (measured on H100:
# ``Required: 251392, Hardware limit: 232448`` for ``1/8192/8/64/64`` when the
# process had already run ``1/2048/8/64/64``).
@triton.autotune(
    configs=_HO_TUNED_CONFIGS,
    # Same T-split for state/output: H100 fused bf16 T=512 K=V=128 dropped
    # from 0.310 ms to 0.213 ms once it stopped reusing the T=8192 config.
    # DTYPE_ID splits fp16 and bf16, whose winning cells differ at small T.
    key=["HV", "K", "V", "BT", "UNROLL", "T", "DTYPE_ID"],
)
@triton.jit(do_not_specialize=["T"])
def _kda_fwd_h_o_triton_kernel(
    kg,
    w,
    u,
    gk,
    qg,
    Aqk,
    o,
    h0,
    ht,
    hseg,
    seg_state,
    seg_gsum,
    seg_mtx,
    cu_seqlens,
    chunk_offsets,
    scale,
    T,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BV: tl.constexpr,
    STATE_V_FIRST: tl.constexpr,
    UNROLL: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    STORE_FINAL_STATE: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    NSEG: tl.constexpr,
    PASS1: tl.constexpr,
    SEG_CHUNKS: tl.constexpr,
    DTYPE_ID: tl.constexpr,
    DUAL: tl.constexpr = False,
):
    # ``NSEG > 1`` runs the two-pass segmented scan: the program id on axis 1 is
    # the segment, so the grid is ``(V / BV, NSEG, N * HV)`` and each program only
    # walks its own ``SEG_CHUNKS`` chunks.  Pass 1 (``PASS1``) starts every segment
    # from zero and stores the state it ends in plus the segment's gate sum; pass
    # 2 recomputes the outputs from the start state the scan kernel derived from
    # those.  ``NSEG == 1`` (axis 1 of size one) is the plain serial scan.
    i_v, i_seg, i_nh = tl.program_id(0), tl.program_id(1), tl.program_id(2)

    if IS_VARLEN:
        i_n = i_nh // HV
        i_h = i_nh % HV
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int32), tl.load(
            cu_seqlens + i_n + 1
        ).to(tl.int32)
        T = eos - bos
        NT = tl.cdiv(T, BT)
    else:
        i_n = i_nh // HV
        i_h = i_nh % HV
        bos, eos = i_n * T, i_n * T + T
        NT = tl.cdiv(T, BT)

    if NSEG > 1:
        t_lo = i_seg * SEG_CHUNKS
        t_hi = t_lo + SEG_CHUNKS
    else:
        t_lo = 0
        t_hi = NT

    kg += (bos * HV + i_h).to(tl.int64) * K
    w += (bos * HV + i_h).to(tl.int64) * K
    u += (bos * HV + i_h).to(tl.int64) * V
    gk += (bos * HV + i_h).to(tl.int64) * K
    qg += (bos * HV + i_h).to(tl.int64) * K
    Aqk += (bos * HV + i_h).to(tl.int64) * BT
    o += (bos * HV + i_h).to(tl.int64) * V

    if STATE_V_FIRST:
        b_h1 = tl.zeros([BV, 64], dtype=tl.float32)
        if K > 64:
            b_h2 = tl.zeros([BV, 64], dtype=tl.float32)
        if K > 128:
            b_h3 = tl.zeros([BV, 64], dtype=tl.float32)
        if K > 192:
            b_h4 = tl.zeros([BV, 64], dtype=tl.float32)
    else:
        b_h1 = tl.zeros([64, BV], dtype=tl.float32)
        if K > 64:
            b_h2 = tl.zeros([64, BV], dtype=tl.float32)
        if K > 128:
            b_h3 = tl.zeros([64, BV], dtype=tl.float32)
        if K > 192:
            b_h4 = tl.zeros([64, BV], dtype=tl.float32)

    if DUAL:
        # The map walk rides along in pass 1: same body with ``u = 0`` and
        # ``h0 = I``, which leaves exactly the transition the segment applies to
        # the state it inherits.  Sharing the ``w``/``kg`` loads of pass 1 is the
        # whole point -- a separate compose launch reads them again.
        o_v = i_v * BV + tl.arange(0, BV)
        o_k1 = tl.arange(0, 64)
        if STATE_V_FIRST:
            b_m1 = tl.where(o_v[:, None] == o_k1[None, :], 1.0, 0.0)
        else:
            b_m1 = tl.where(o_k1[:, None] == o_v[None, :], 1.0, 0.0)
        if K > 64:
            o_k2 = 64 + o_k1
            if STATE_V_FIRST:
                b_m2 = tl.where(o_v[:, None] == o_k2[None, :], 1.0, 0.0)
            else:
                b_m2 = tl.where(o_k2[:, None] == o_v[None, :], 1.0, 0.0)
        if K > 128:
            o_k3 = 128 + o_k1
            if STATE_V_FIRST:
                b_m3 = tl.where(o_v[:, None] == o_k3[None, :], 1.0, 0.0)
            else:
                b_m3 = tl.where(o_k3[:, None] == o_v[None, :], 1.0, 0.0)
        if K > 192:
            o_k4 = 192 + o_k1
            if STATE_V_FIRST:
                b_m4 = tl.where(o_v[:, None] == o_k4[None, :], 1.0, 0.0)
            else:
                b_m4 = tl.where(o_k4[:, None] == o_v[None, :], 1.0, 0.0)

    if PASS1:
        # the segment's end state (stored below) and the log2 decay it hands to a
        # state it inherited; _kda_ho_seg_scan_kernel turns the pair into the
        # start state of every other segment
        b_gs1 = tl.zeros([64], dtype=tl.float32)
        if K > 64:
            b_gs2 = tl.zeros([64], dtype=tl.float32)
        if K > 128:
            b_gs3 = tl.zeros([64], dtype=tl.float32)
        if K > 192:
            b_gs4 = tl.zeros([64], dtype=tl.float32)

    if NSEG > 1 and not PASS1:
        # segment start state, as the scan kernel left it: a [BV, 64] tile of a
        # (V, K) view when the state is v-first, else a [64, BV] tile of (K, V).
        # Both views address the same buffer, so neither side transposes.
        p_hs = hseg + (i_seg * tl.num_programs(2) + i_nh) * K * V
        if STATE_V_FIRST:
            p_hs_1 = tl.make_block_ptr(
                p_hs, (V, K), (K, 1), (i_v * BV, 0), (BV, 64), (1, 0)
            )
        else:
            p_hs_1 = tl.make_block_ptr(
                p_hs, (K, V), (V, 1), (0, i_v * BV), (64, BV), (1, 0)
            )
        b_h1 += tl.load(p_hs_1, boundary_check=(0, 1)).to(tl.float32)
        if K > 64:
            if STATE_V_FIRST:
                p_hs_2 = tl.make_block_ptr(
                    p_hs, (V, K), (K, 1), (i_v * BV, 64), (BV, 64), (1, 0)
                )
            else:
                p_hs_2 = tl.make_block_ptr(
                    p_hs, (K, V), (V, 1), (64, i_v * BV), (64, BV), (1, 0)
                )
            b_h2 += tl.load(p_hs_2, boundary_check=(0, 1)).to(tl.float32)
        if K > 128:
            if STATE_V_FIRST:
                p_hs_3 = tl.make_block_ptr(
                    p_hs, (V, K), (K, 1), (i_v * BV, 128), (BV, 64), (1, 0)
                )
            else:
                p_hs_3 = tl.make_block_ptr(
                    p_hs, (K, V), (V, 1), (128, i_v * BV), (64, BV), (1, 0)
                )
            b_h3 += tl.load(p_hs_3, boundary_check=(0, 1)).to(tl.float32)
        if K > 192:
            if STATE_V_FIRST:
                p_hs_4 = tl.make_block_ptr(
                    p_hs, (V, K), (K, 1), (i_v * BV, 192), (BV, 64), (1, 0)
                )
            else:
                p_hs_4 = tl.make_block_ptr(
                    p_hs, (K, V), (V, 1), (192, i_v * BV), (64, BV), (1, 0)
                )
            b_h4 += tl.load(p_hs_4, boundary_check=(0, 1)).to(tl.float32)

    if USE_INITIAL_STATE:
        if STATE_V_FIRST:
            p_h0_1 = tl.make_block_ptr(
                h0 + i_nh * K * V, (V, K), (K, 1), (i_v * BV, 0), (BV, 64), (1, 0)
            )
        else:
            p_h0_1 = tl.make_block_ptr(
                h0 + i_nh * K * V, (K, V), (V, 1), (0, i_v * BV), (64, BV), (1, 0)
            )
        b_h1 += tl.load(p_h0_1, boundary_check=(0, 1)).to(tl.float32)
        if K > 64:
            if STATE_V_FIRST:
                p_h0_2 = tl.make_block_ptr(
                    h0 + i_nh * K * V, (V, K), (K, 1), (i_v * BV, 64), (BV, 64), (1, 0)
                )
            else:
                p_h0_2 = tl.make_block_ptr(
                    h0 + i_nh * K * V, (K, V), (V, 1), (64, i_v * BV), (64, BV), (1, 0)
                )
            b_h2 += tl.load(p_h0_2, boundary_check=(0, 1)).to(tl.float32)
        if K > 128:
            if STATE_V_FIRST:
                p_h0_3 = tl.make_block_ptr(
                    h0 + i_nh * K * V, (V, K), (K, 1), (i_v * BV, 128), (BV, 64), (1, 0)
                )
            else:
                p_h0_3 = tl.make_block_ptr(
                    h0 + i_nh * K * V, (K, V), (V, 1), (128, i_v * BV), (64, BV), (1, 0)
                )
            b_h3 += tl.load(p_h0_3, boundary_check=(0, 1)).to(tl.float32)
        if K > 192:
            if STATE_V_FIRST:
                p_h0_4 = tl.make_block_ptr(
                    h0 + i_nh * K * V, (V, K), (K, 1), (i_v * BV, 192), (BV, 64), (1, 0)
                )
            else:
                p_h0_4 = tl.make_block_ptr(
                    h0 + i_nh * K * V, (K, V), (V, 1), (192, i_v * BV), (64, BV), (1, 0)
                )
            b_h4 += tl.load(p_h0_4, boundary_check=(0, 1)).to(tl.float32)

    for i_t0 in range(t_lo, t_hi, UNROLL):
        for _u in tl.static_range(UNROLL):
            i_t = i_t0 + _u
            # v_new = u - w @ h
            if DUAL:
                b_v2 = tl.zeros([BT, BV], dtype=tl.float32)
            p_w = tl.make_block_ptr(
                w, (T, K), (HV * K, 1), (i_t * BT, 0), (BT, 64), (1, 0)
            )
            b_w = tl.load(p_w, boundary_check=(0, 1))
            if STATE_V_FIRST:
                b_v = tl.dot(b_w, tl.trans(b_h1).to(b_w.dtype))
                if DUAL:
                    b_v2 += tl.dot(b_w, tl.trans(b_m1).to(b_w.dtype))
            else:
                b_v = tl.dot(b_w, b_h1.to(b_w.dtype))
                if DUAL:
                    b_v2 += tl.dot(b_w, b_m1.to(b_w.dtype))
            if K > 64:
                p_w = tl.make_block_ptr(
                    w, (T, K), (HV * K, 1), (i_t * BT, 64), (BT, 64), (1, 0)
                )
                b_w = tl.load(p_w, boundary_check=(0, 1))
                if STATE_V_FIRST:
                    b_v += tl.dot(b_w, tl.trans(b_h2).to(b_w.dtype))
                    if DUAL:
                        b_v2 += tl.dot(b_w, tl.trans(b_m2).to(b_w.dtype))
                else:
                    b_v += tl.dot(b_w, b_h2.to(b_w.dtype))
                    if DUAL:
                        b_v2 += tl.dot(b_w, b_m2.to(b_w.dtype))
            if K > 128:
                p_w = tl.make_block_ptr(
                    w, (T, K), (HV * K, 1), (i_t * BT, 128), (BT, 64), (1, 0)
                )
                b_w = tl.load(p_w, boundary_check=(0, 1))
                if STATE_V_FIRST:
                    b_v += tl.dot(b_w, tl.trans(b_h3).to(b_w.dtype))
                    if DUAL:
                        b_v2 += tl.dot(b_w, tl.trans(b_m3).to(b_w.dtype))
                else:
                    b_v += tl.dot(b_w, b_h3.to(b_w.dtype))
                    if DUAL:
                        b_v2 += tl.dot(b_w, b_m3.to(b_w.dtype))
            if K > 192:
                p_w = tl.make_block_ptr(
                    w, (T, K), (HV * K, 1), (i_t * BT, 192), (BT, 64), (1, 0)
                )
                b_w = tl.load(p_w, boundary_check=(0, 1))
                if STATE_V_FIRST:
                    b_v += tl.dot(b_w, tl.trans(b_h4).to(b_w.dtype))
                    if DUAL:
                        b_v2 += tl.dot(b_w, tl.trans(b_m4).to(b_w.dtype))
                else:
                    b_v += tl.dot(b_w, b_h4.to(b_w.dtype))
                    if DUAL:
                        b_v2 += tl.dot(b_w, b_m4.to(b_w.dtype))
            p_u = tl.make_block_ptr(
                u, (T, V), (HV * V, 1), (i_t * BT, i_v * BV), (BT, BV), (1, 0)
            )
            b_v = tl.load(p_u, boundary_check=(0, 1)) - b_v
            if DUAL:
                # ``u = 0`` for the map walk
                b_v2 = -b_v2

            if not PASS1:
                # output = scale * qg @ h + Aqk @ v_new
                p_qg = tl.make_block_ptr(
                    qg, (T, K), (HV * K, 1), (i_t * BT, 0), (BT, 64), (1, 0)
                )
                b_qg = tl.load(p_qg, boundary_check=(0, 1))
                if STATE_V_FIRST:
                    b_o = tl.dot(b_qg, tl.trans(b_h1).to(b_qg.dtype))
                else:
                    b_o = tl.dot(b_qg, b_h1.to(b_qg.dtype))
                if K > 64:
                    p_qg = tl.make_block_ptr(
                        qg, (T, K), (HV * K, 1), (i_t * BT, 64), (BT, 64), (1, 0)
                    )
                    b_qg = tl.load(p_qg, boundary_check=(0, 1))
                    if STATE_V_FIRST:
                        b_o += tl.dot(b_qg, tl.trans(b_h2).to(b_qg.dtype))
                    else:
                        b_o += tl.dot(b_qg, b_h2.to(b_qg.dtype))
                if K > 128:
                    p_qg = tl.make_block_ptr(
                        qg, (T, K), (HV * K, 1), (i_t * BT, 128), (BT, 64), (1, 0)
                    )
                    b_qg = tl.load(p_qg, boundary_check=(0, 1))
                    if STATE_V_FIRST:
                        b_o += tl.dot(b_qg, tl.trans(b_h3).to(b_qg.dtype))
                    else:
                        b_o += tl.dot(b_qg, b_h3.to(b_qg.dtype))
                if K > 192:
                    p_qg = tl.make_block_ptr(
                        qg, (T, K), (HV * K, 1), (i_t * BT, 192), (BT, 64), (1, 0)
                    )
                    b_qg = tl.load(p_qg, boundary_check=(0, 1))
                    if STATE_V_FIRST:
                        b_o += tl.dot(b_qg, tl.trans(b_h4).to(b_qg.dtype))
                    else:
                        b_o += tl.dot(b_qg, b_h4.to(b_qg.dtype))
                b_o *= scale

                p_Aqk = tl.make_block_ptr(
                    Aqk, (T, BT), (HV * BT, 1), (i_t * BT, 0), (BT, BT), (1, 0)
                )
                b_Aqk = tl.load(p_Aqk, boundary_check=(0, 1))
                b_o += tl.dot(b_Aqk.to(b_v.dtype), b_v)

                p_o = tl.make_block_ptr(
                    o, (T, V), (HV * V, 1), (i_t * BT, i_v * BV), (BT, BV), (1, 0)
                )
                tl.store(p_o, b_o.to(p_o.dtype.element_ty), boundary_check=(0, 1))

            # decay: h *= exp2(gk_last)
            last_idx = tl.minimum(i_t * BT + BT, T) - 1
            o_k1 = tl.arange(0, 64)
            b_gk_last1 = tl.load(
                gk + last_idx * HV * K + o_k1, mask=(o_k1 < K), other=0.0
            ).to(tl.float32)
            b_d1 = tl.math.exp2(tl.maximum(b_gk_last1, -120.0))
            if STATE_V_FIRST:
                b_h1 *= b_d1[None, :]
                if DUAL:
                    b_m1 *= b_d1[None, :]
            else:
                b_h1 *= b_d1[:, None]
                if DUAL:
                    b_m1 *= b_d1[:, None]
            if K > 64:
                o_k2 = 64 + o_k1
                b_gk_last2 = tl.load(
                    gk + last_idx * HV * K + o_k2, mask=(o_k2 < K), other=0.0
                ).to(tl.float32)
                b_d2 = tl.math.exp2(tl.maximum(b_gk_last2, -120.0))
                if STATE_V_FIRST:
                    b_h2 *= b_d2[None, :]
                    if DUAL:
                        b_m2 *= b_d2[None, :]
                else:
                    b_h2 *= b_d2[:, None]
                    if DUAL:
                        b_m2 *= b_d2[:, None]
            if K > 128:
                o_k3 = 128 + o_k1
                b_gk_last3 = tl.load(
                    gk + last_idx * HV * K + o_k3, mask=(o_k3 < K), other=0.0
                ).to(tl.float32)
                b_d3 = tl.math.exp2(tl.maximum(b_gk_last3, -120.0))
                if STATE_V_FIRST:
                    b_h3 *= b_d3[None, :]
                    if DUAL:
                        b_m3 *= b_d3[None, :]
                else:
                    b_h3 *= b_d3[:, None]
                    if DUAL:
                        b_m3 *= b_d3[:, None]
            if K > 192:
                o_k4 = 192 + o_k1
                b_gk_last4 = tl.load(
                    gk + last_idx * HV * K + o_k4, mask=(o_k4 < K), other=0.0
                ).to(tl.float32)
                b_d4 = tl.math.exp2(tl.maximum(b_gk_last4, -120.0))
                if STATE_V_FIRST:
                    b_h4 *= b_d4[None, :]
                    if DUAL:
                        b_m4 *= b_d4[None, :]
                else:
                    b_h4 *= b_d4[:, None]
                    if DUAL:
                        b_m4 *= b_d4[:, None]

            if PASS1:
                # the segment's total log2 decay, applied by the scan kernel to the
                # state the segment inherited
                b_gs1 += b_gk_last1
                if K > 64:
                    b_gs2 += b_gk_last2
                if K > 128:
                    b_gs3 += b_gk_last3
                if K > 192:
                    b_gs4 += b_gk_last4

            # state update: h += kg^T @ v_new
            b_v = b_v.to(kg.dtype.element_ty)
            if DUAL:
                b_v2 = b_v2.to(kg.dtype.element_ty)
            p_kg = tl.make_block_ptr(
                kg, (K, T), (1, HV * K), (0, i_t * BT), (64, BT), (0, 1)
            )
            b_kg = tl.load(p_kg, boundary_check=(0, 1))
            if STATE_V_FIRST:
                b_h1 += tl.trans(tl.dot(b_kg, b_v))
                if DUAL:
                    b_m1 += tl.trans(tl.dot(b_kg, b_v2))
            else:
                b_h1 += tl.dot(b_kg, b_v)
                if DUAL:
                    b_m1 += tl.dot(b_kg, b_v2)
            if K > 64:
                p_kg = tl.make_block_ptr(
                    kg, (K, T), (1, HV * K), (64, i_t * BT), (64, BT), (0, 1)
                )
                b_kg = tl.load(p_kg, boundary_check=(0, 1))
                if STATE_V_FIRST:
                    b_h2 += tl.trans(tl.dot(b_kg, b_v))
                    if DUAL:
                        b_m2 += tl.trans(tl.dot(b_kg, b_v2))
                else:
                    b_h2 += tl.dot(b_kg, b_v)
                    if DUAL:
                        b_m2 += tl.dot(b_kg, b_v2)
            if K > 128:
                p_kg = tl.make_block_ptr(
                    kg, (K, T), (1, HV * K), (128, i_t * BT), (64, BT), (0, 1)
                )
                b_kg = tl.load(p_kg, boundary_check=(0, 1))
                if STATE_V_FIRST:
                    b_h3 += tl.trans(tl.dot(b_kg, b_v))
                    if DUAL:
                        b_m3 += tl.trans(tl.dot(b_kg, b_v2))
                else:
                    b_h3 += tl.dot(b_kg, b_v)
                    if DUAL:
                        b_m3 += tl.dot(b_kg, b_v2)
            if K > 192:
                p_kg = tl.make_block_ptr(
                    kg, (K, T), (1, HV * K), (192, i_t * BT), (64, BT), (0, 1)
                )
                b_kg = tl.load(p_kg, boundary_check=(0, 1))
                if STATE_V_FIRST:
                    b_h4 += tl.trans(tl.dot(b_kg, b_v))
                    if DUAL:
                        b_m4 += tl.trans(tl.dot(b_kg, b_v2))
                else:
                    b_h4 += tl.dot(b_kg, b_v)
                    if DUAL:
                        b_m4 += tl.dot(b_kg, b_v2)

    if PASS1:
        # the state the segment ends in, and the log2 decay it applies on the way;
        # _kda_ho_seg_scan_kernel turns those into the start state of each segment
        nhv = tl.num_programs(2)
        i_s = i_seg * nhv + i_nh
        p_bs = seg_state + i_s * K * V
        if STATE_V_FIRST:
            p_bs_1 = tl.make_block_ptr(
                p_bs, (V, K), (K, 1), (i_v * BV, 0), (BV, 64), (1, 0)
            )
        else:
            p_bs_1 = tl.make_block_ptr(
                p_bs, (K, V), (V, 1), (0, i_v * BV), (64, BV), (1, 0)
            )
        tl.store(p_bs_1, b_h1.to(seg_state.dtype.element_ty), boundary_check=(0, 1))
        if K > 64:
            if STATE_V_FIRST:
                p_bs_2 = tl.make_block_ptr(
                    p_bs, (V, K), (K, 1), (i_v * BV, 64), (BV, 64), (1, 0)
                )
            else:
                p_bs_2 = tl.make_block_ptr(
                    p_bs, (K, V), (V, 1), (64, i_v * BV), (64, BV), (1, 0)
                )
            tl.store(p_bs_2, b_h2.to(seg_state.dtype.element_ty), boundary_check=(0, 1))
        if K > 128:
            if STATE_V_FIRST:
                p_bs_3 = tl.make_block_ptr(
                    p_bs, (V, K), (K, 1), (i_v * BV, 128), (BV, 64), (1, 0)
                )
            else:
                p_bs_3 = tl.make_block_ptr(
                    p_bs, (K, V), (V, 1), (128, i_v * BV), (64, BV), (1, 0)
                )
            tl.store(p_bs_3, b_h3.to(seg_state.dtype.element_ty), boundary_check=(0, 1))
        if K > 192:
            if STATE_V_FIRST:
                p_bs_4 = tl.make_block_ptr(
                    p_bs, (V, K), (K, 1), (i_v * BV, 192), (BV, 64), (1, 0)
                )
            else:
                p_bs_4 = tl.make_block_ptr(
                    p_bs, (K, V), (V, 1), (192, i_v * BV), (64, BV), (1, 0)
                )
            tl.store(p_bs_4, b_h4.to(seg_state.dtype.element_ty), boundary_check=(0, 1))
        if DUAL:
            p_bm = seg_mtx + i_s * K * V
            if STATE_V_FIRST:
                p_bm_1 = tl.make_block_ptr(
                    p_bm, (V, K), (K, 1), (i_v * BV, 0), (BV, 64), (1, 0)
                )
            else:
                p_bm_1 = tl.make_block_ptr(
                    p_bm, (K, V), (V, 1), (0, i_v * BV), (64, BV), (1, 0)
                )
            tl.store(p_bm_1, b_m1.to(seg_mtx.dtype.element_ty), boundary_check=(0, 1))
            if K > 64:
                if STATE_V_FIRST:
                    p_bm_2 = tl.make_block_ptr(
                        p_bm, (V, K), (K, 1), (i_v * BV, 64), (BV, 64), (1, 0)
                    )
                else:
                    p_bm_2 = tl.make_block_ptr(
                        p_bm, (K, V), (V, 1), (64, i_v * BV), (64, BV), (1, 0)
                    )
                tl.store(
                    p_bm_2, b_m2.to(seg_mtx.dtype.element_ty), boundary_check=(0, 1)
                )
            if K > 128:
                if STATE_V_FIRST:
                    p_bm_3 = tl.make_block_ptr(
                        p_bm, (V, K), (K, 1), (i_v * BV, 128), (BV, 64), (1, 0)
                    )
                else:
                    p_bm_3 = tl.make_block_ptr(
                        p_bm, (K, V), (V, 1), (128, i_v * BV), (64, BV), (1, 0)
                    )
                tl.store(
                    p_bm_3, b_m3.to(seg_mtx.dtype.element_ty), boundary_check=(0, 1)
                )
            if K > 192:
                if STATE_V_FIRST:
                    p_bm_4 = tl.make_block_ptr(
                        p_bm, (V, K), (K, 1), (i_v * BV, 192), (BV, 64), (1, 0)
                    )
                else:
                    p_bm_4 = tl.make_block_ptr(
                        p_bm, (K, V), (V, 1), (192, i_v * BV), (64, BV), (1, 0)
                    )
                tl.store(
                    p_bm_4, b_m4.to(seg_mtx.dtype.element_ty), boundary_check=(0, 1)
                )
        o_kg = tl.arange(0, 64)
        p_gs = seg_gsum + i_s * K
        tl.store(p_gs + o_kg, b_gs1, mask=o_kg < K)
        if K > 64:
            o_kg2 = 64 + o_kg
            tl.store(p_gs + o_kg2, b_gs2, mask=o_kg2 < K)
        if K > 128:
            o_kg3 = 128 + o_kg
            tl.store(p_gs + o_kg3, b_gs3, mask=o_kg3 < K)
        if K > 192:
            o_kg4 = 192 + o_kg
            tl.store(p_gs + o_kg4, b_gs4, mask=o_kg4 < K)

    if STORE_FINAL_STATE and (NSEG == 1 or i_seg == NSEG - 1):
        if STATE_V_FIRST:
            p_ht = tl.make_block_ptr(
                ht + i_nh * K * V, (V, K), (K, 1), (i_v * BV, 0), (BV, 64), (1, 0)
            )
        else:
            p_ht = tl.make_block_ptr(
                ht + i_nh * K * V, (K, V), (V, 1), (0, i_v * BV), (64, BV), (1, 0)
            )
        tl.store(p_ht, b_h1.to(p_ht.dtype.element_ty), boundary_check=(0, 1))
        if K > 64:
            if STATE_V_FIRST:
                p_ht = tl.make_block_ptr(
                    ht + i_nh * K * V, (V, K), (K, 1), (i_v * BV, 64), (BV, 64), (1, 0)
                )
            else:
                p_ht = tl.make_block_ptr(
                    ht + i_nh * K * V, (K, V), (V, 1), (64, i_v * BV), (64, BV), (1, 0)
                )
            tl.store(p_ht, b_h2.to(p_ht.dtype.element_ty), boundary_check=(0, 1))
        if K > 128:
            if STATE_V_FIRST:
                p_ht = tl.make_block_ptr(
                    ht + i_nh * K * V, (V, K), (K, 1), (i_v * BV, 128), (BV, 64), (1, 0)
                )
            else:
                p_ht = tl.make_block_ptr(
                    ht + i_nh * K * V, (K, V), (V, 1), (128, i_v * BV), (64, BV), (1, 0)
                )
            tl.store(p_ht, b_h3.to(p_ht.dtype.element_ty), boundary_check=(0, 1))
        if K > 192:
            if STATE_V_FIRST:
                p_ht = tl.make_block_ptr(
                    ht + i_nh * K * V, (V, K), (K, 1), (i_v * BV, 192), (BV, 64), (1, 0)
                )
            else:
                p_ht = tl.make_block_ptr(
                    ht + i_nh * K * V, (K, V), (V, 1), (192, i_v * BV), (64, BV), (1, 0)
                )
            tl.store(p_ht, b_h4.to(p_ht.dtype.element_ty), boundary_check=(0, 1))


@triton.jit
def _kda_ho_seg_scan_kernel(
    hseg,  # [NSEG, N*HV, K, V] f32: start state of each segment (written here)
    seg_state,  # [NSEG, N*HV, K, V] f32: state each segment ends in, from a zero start
    seg_gsum,  # [NSEG, N*HV, K] f32: log2 decay the segment applies to its start state
    h0,  # [N*HV, K, V] f32: the initial state, when the caller gave one
    K: tl.constexpr,
    V: tl.constexpr,
    BV: tl.constexpr,
    NSEG: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    STATE_V_FIRST: tl.constexpr,
    seg_mtx=None,
    EXACT: tl.constexpr = False,
):
    """Serialise the per-segment affine maps ``h_end = A_s * h_start + B_s``.

    The main kernel already ran every segment on its own from a zero state, so the
    only work left is a scan over ``NSEG`` steps of a ``[64, BV]`` tile - the
    recurrence is the same one ``_kda_fwd_h_o_triton_kernel`` applies per chunk,
    just with the segment's total decay and end state in place of the chunk's.
    ``STATE_V_FIRST`` picks which way the ``[K, V]`` buffer is addressed, matching
    the main kernel: a ``[BV, 64]`` tile of a ``(V, K)`` view, or a ``[64, BV]``
    tile of ``(K, V)``.  The decay is a per-K vector either way, so it broadcasts
    over the other axis.
    """
    i_nh, i_v = tl.program_id(0), tl.program_id(1)
    nhv = tl.num_programs(0)
    if EXACT and K > 64:
        # K == 128 is the only exact shape above one 64-wide K block.  The
        # segment transition is a full K x K map: every output block needs both
        # old K blocks.  The single-block legacy loop below only loads the
        # top-left 64x64 block per K slice, which drops the cross-block terms.
        if STATE_V_FIRST:
            b_h1 = tl.zeros([BV, 64], dtype=tl.float32)
            if K > 64:
                b_h2 = tl.zeros([BV, 64], dtype=tl.float32)
        else:
            b_h1 = tl.zeros([64, BV], dtype=tl.float32)
            if K > 64:
                b_h2 = tl.zeros([64, BV], dtype=tl.float32)
        if USE_INITIAL_STATE:
            if STATE_V_FIRST:
                p_h0_1 = tl.make_block_ptr(
                    h0 + i_nh * K * V,
                    (V, K),
                    (K, 1),
                    (i_v * BV, 0),
                    (BV, 64),
                    (1, 0),
                )
                b_h1 += tl.load(p_h0_1, boundary_check=(0, 1)).to(tl.float32)
                if K > 64:
                    p_h0_2 = tl.make_block_ptr(
                        h0 + i_nh * K * V,
                        (V, K),
                        (K, 1),
                        (i_v * BV, 64),
                        (BV, 64),
                        (1, 0),
                    )
                    b_h2 += tl.load(p_h0_2, boundary_check=(0, 1)).to(tl.float32)
            else:
                p_h0_1 = tl.make_block_ptr(
                    h0 + i_nh * K * V,
                    (K, V),
                    (V, 1),
                    (0, i_v * BV),
                    (64, BV),
                    (1, 0),
                )
                b_h1 += tl.load(p_h0_1, boundary_check=(0, 1)).to(tl.float32)
                if K > 64:
                    p_h0_2 = tl.make_block_ptr(
                        h0 + i_nh * K * V,
                        (K, V),
                        (V, 1),
                        (64, i_v * BV),
                        (64, BV),
                        (1, 0),
                    )
                    b_h2 += tl.load(p_h0_2, boundary_check=(0, 1)).to(tl.float32)
        if STATE_V_FIRST:
            p_hs1 = tl.make_block_ptr(
                hseg + i_nh * K * V,
                (V, K),
                (K, 1),
                (i_v * BV, 0),
                (BV, 64),
                (1, 0),
            )
            tl.store(p_hs1, b_h1, boundary_check=(0, 1))
            if K > 64:
                p_hs2 = tl.make_block_ptr(
                    hseg + i_nh * K * V,
                    (V, K),
                    (K, 1),
                    (i_v * BV, 64),
                    (BV, 64),
                    (1, 0),
                )
                tl.store(p_hs2, b_h2, boundary_check=(0, 1))
        else:
            p_hs1 = tl.make_block_ptr(
                hseg + i_nh * K * V,
                (K, V),
                (V, 1),
                (0, i_v * BV),
                (64, BV),
                (1, 0),
            )
            tl.store(p_hs1, b_h1, boundary_check=(0, 1))
            if K > 64:
                p_hs2 = tl.make_block_ptr(
                    hseg + i_nh * K * V,
                    (K, V),
                    (V, 1),
                    (64, i_v * BV),
                    (64, BV),
                    (1, 0),
                )
                tl.store(p_hs2, b_h2, boundary_check=(0, 1))
        for i_s in range(0, NSEG - 1):
            p_mbase = seg_mtx + (i_s * nhv + i_nh) * K * V
            p_Bbase = seg_state + (i_s * nhv + i_nh) * K * V
            p_Sbase = hseg + ((i_s + 1) * nhv + i_nh) * K * V
            if STATE_V_FIRST:
                p_m11 = tl.make_block_ptr(
                    p_mbase, (V, K), (K, 1), (0, 0), (64, 64), (1, 0)
                )
                b_m11 = tl.load(p_m11, boundary_check=(0, 1))
                b_new1 = tl.dot(b_h1.to(b_m11.dtype), b_m11)
                if K > 64:
                    p_m21 = tl.make_block_ptr(
                        p_mbase, (V, K), (K, 1), (64, 0), (64, 64), (1, 0)
                    )
                    b_m21 = tl.load(p_m21, boundary_check=(0, 1))
                    b_new1 += tl.dot(b_h2.to(b_m21.dtype), b_m21)
                p_bs1 = tl.make_block_ptr(
                    p_Bbase, (V, K), (K, 1), (i_v * BV, 0), (BV, 64), (1, 0)
                )
                b_new1 += tl.load(p_bs1, boundary_check=(0, 1)).to(tl.float32)
                if K > 64:
                    p_m12 = tl.make_block_ptr(
                        p_mbase, (V, K), (K, 1), (0, 64), (64, 64), (1, 0)
                    )
                    b_m12 = tl.load(p_m12, boundary_check=(0, 1))
                    p_m22 = tl.make_block_ptr(
                        p_mbase, (V, K), (K, 1), (64, 64), (64, 64), (1, 0)
                    )
                    b_m22 = tl.load(p_m22, boundary_check=(0, 1))
                    b_new2 = tl.dot(b_h1.to(b_m12.dtype), b_m12) + tl.dot(
                        b_h2.to(b_m22.dtype), b_m22
                    )
                    p_bs2 = tl.make_block_ptr(
                        p_Bbase, (V, K), (K, 1), (i_v * BV, 64), (BV, 64), (1, 0)
                    )
                    b_new2 += tl.load(p_bs2, boundary_check=(0, 1)).to(tl.float32)
                p_ns1 = tl.make_block_ptr(
                    p_Sbase, (V, K), (K, 1), (i_v * BV, 0), (BV, 64), (1, 0)
                )
                tl.store(p_ns1, b_new1, boundary_check=(0, 1))
                if K > 64:
                    p_ns2 = tl.make_block_ptr(
                        p_Sbase, (V, K), (K, 1), (i_v * BV, 64), (BV, 64), (1, 0)
                    )
                    tl.store(p_ns2, b_new2, boundary_check=(0, 1))
                b_h1 = b_new1
                if K > 64:
                    b_h2 = b_new2
            else:
                p_m11 = tl.make_block_ptr(
                    p_mbase, (K, V), (V, 1), (0, 0), (64, 64), (1, 0)
                )
                b_m11 = tl.load(p_m11, boundary_check=(0, 1))
                b_new1 = tl.dot(b_m11, b_h1.to(b_m11.dtype))
                if K > 64:
                    p_m12 = tl.make_block_ptr(
                        p_mbase, (K, V), (V, 1), (0, 64), (64, 64), (1, 0)
                    )
                    b_m12 = tl.load(p_m12, boundary_check=(0, 1))
                    b_new1 += tl.dot(b_m12, b_h2.to(b_m12.dtype))
                p_bs1 = tl.make_block_ptr(
                    p_Bbase, (K, V), (V, 1), (0, i_v * BV), (64, BV), (1, 0)
                )
                b_new1 += tl.load(p_bs1, boundary_check=(0, 1)).to(tl.float32)
                if K > 64:
                    p_m21 = tl.make_block_ptr(
                        p_mbase, (K, V), (V, 1), (64, 0), (64, 64), (1, 0)
                    )
                    b_m21 = tl.load(p_m21, boundary_check=(0, 1))
                    p_m22 = tl.make_block_ptr(
                        p_mbase, (K, V), (V, 1), (64, 64), (64, 64), (1, 0)
                    )
                    b_m22 = tl.load(p_m22, boundary_check=(0, 1))
                    b_new2 = tl.dot(b_m21, b_h1.to(b_m21.dtype)) + tl.dot(
                        b_m22, b_h2.to(b_m22.dtype)
                    )
                    p_bs2 = tl.make_block_ptr(
                        p_Bbase, (K, V), (V, 1), (64, i_v * BV), (64, BV), (1, 0)
                    )
                    b_new2 += tl.load(p_bs2, boundary_check=(0, 1)).to(tl.float32)
                p_ns1 = tl.make_block_ptr(
                    p_Sbase, (K, V), (V, 1), (0, i_v * BV), (64, BV), (1, 0)
                )
                tl.store(p_ns1, b_new1, boundary_check=(0, 1))
                if K > 64:
                    p_ns2 = tl.make_block_ptr(
                        p_Sbase, (K, V), (V, 1), (64, i_v * BV), (64, BV), (1, 0)
                    )
                    tl.store(p_ns2, b_new2, boundary_check=(0, 1))
                b_h1 = b_new1
                if K > 64:
                    b_h2 = b_new2
        return
    for i_k0 in tl.static_range(0, K, 64):
        o_k = i_k0 + tl.arange(0, 64)
        m_k = o_k < K
        if STATE_V_FIRST:
            b_h = tl.zeros([BV, 64], dtype=tl.float32)
        else:
            b_h = tl.zeros([64, BV], dtype=tl.float32)
        if USE_INITIAL_STATE:
            if STATE_V_FIRST:
                p_h0 = tl.make_block_ptr(
                    h0 + i_nh * K * V,
                    (V, K),
                    (K, 1),
                    (i_v * BV, i_k0),
                    (BV, 64),
                    (1, 0),
                )
            else:
                p_h0 = tl.make_block_ptr(
                    h0 + i_nh * K * V,
                    (K, V),
                    (V, 1),
                    (i_k0, i_v * BV),
                    (64, BV),
                    (1, 0),
                )
            b_h += tl.load(p_h0, boundary_check=(0, 1)).to(tl.float32)
        if STATE_V_FIRST:
            p_hs = tl.make_block_ptr(
                hseg + i_nh * K * V,
                (V, K),
                (K, 1),
                (i_v * BV, i_k0),
                (BV, 64),
                (1, 0),
            )
        else:
            p_hs = tl.make_block_ptr(
                hseg + i_nh * K * V,
                (K, V),
                (V, 1),
                (i_k0, i_v * BV),
                (64, BV),
                (1, 0),
            )
        tl.store(p_hs, b_h, boundary_check=(0, 1))
        for i_s in range(0, NSEG - 1):
            if STATE_V_FIRST:
                p_bs = tl.make_block_ptr(
                    seg_state + (i_s * nhv + i_nh) * K * V,
                    (V, K),
                    (K, 1),
                    (i_v * BV, i_k0),
                    (BV, 64),
                    (1, 0),
                )
                p_hs = tl.make_block_ptr(
                    hseg + ((i_s + 1) * nhv + i_nh) * K * V,
                    (V, K),
                    (K, 1),
                    (i_v * BV, i_k0),
                    (BV, 64),
                    (1, 0),
                )
                if EXACT:
                    p_mt = tl.make_block_ptr(
                        seg_mtx + (i_s * nhv + i_nh) * K * V,
                        (V, K),
                        (K, 1),
                        (0, 0),
                        (64, 64),
                        (1, 0),
                    )
                    b_mt = tl.load(p_mt, boundary_check=(0, 1))
                    b_h = tl.dot(b_h.to(b_mt.dtype), b_mt) + tl.load(
                        p_bs, boundary_check=(0, 1)
                    ).to(tl.float32)
                else:
                    b_g = tl.load(
                        seg_gsum + (i_s * nhv + i_nh) * K + o_k,
                        mask=m_k,
                        other=0.0,
                    )
                    b_decay = tl.math.exp2(
                        tl.maximum(b_g.to(tl.float32), -120.0)
                    )
                    b_h = b_h * b_decay[None, :] + tl.load(
                        p_bs, boundary_check=(0, 1)
                    ).to(tl.float32)
            else:
                p_bs = tl.make_block_ptr(
                    seg_state + (i_s * nhv + i_nh) * K * V,
                    (K, V),
                    (V, 1),
                    (i_k0, i_v * BV),
                    (64, BV),
                    (1, 0),
                )
                p_hs = tl.make_block_ptr(
                    hseg + ((i_s + 1) * nhv + i_nh) * K * V,
                    (K, V),
                    (V, 1),
                    (i_k0, i_v * BV),
                    (64, BV),
                    (1, 0),
                )
                if EXACT:
                    p_mt = tl.make_block_ptr(
                        seg_mtx + (i_s * nhv + i_nh) * K * V,
                        (K, V),
                        (V, 1),
                        (0, 0),
                        (64, 64),
                        (1, 0),
                    )
                    b_mt = tl.load(p_mt, boundary_check=(0, 1))
                    b_h = tl.dot(b_mt, b_h.to(b_mt.dtype)) + tl.load(
                        p_bs, boundary_check=(0, 1)
                    ).to(tl.float32)
                else:
                    b_g = tl.load(
                        seg_gsum + (i_s * nhv + i_nh) * K + o_k,
                        mask=m_k,
                        other=0.0,
                    )
                    b_decay = tl.math.exp2(
                        tl.maximum(b_g.to(tl.float32), -120.0)
                    )
                    b_h = b_h * b_decay[:, None] + tl.load(
                        p_bs, boundary_check=(0, 1)
                    ).to(tl.float32)
            tl.store(p_hs, b_h, boundary_check=(0, 1))


_SM_COUNT = None


def _sm_count() -> int:
    """Number of SMs on the current device, or 0 when the backend does not say.

    Used to decide whether splitting the serial h/o scan across segments can pay:
    it only does when the scan's grid leaves most of the device idle.
    """
    global _SM_COUNT
    if _SM_COUNT is None:
        try:
            if torch.cuda.is_available():
                _SM_COUNT = int(
                    torch.cuda.get_device_properties(0).multi_processor_count
                )
            else:
                _SM_COUNT = 0
        except Exception:  # pragma: no cover - defensive on exotic backends
            _SM_COUNT = 0
    return _SM_COUNT


def _ho_seg_count(T, BT, HV, V, N, cu_seqlens, chunk_size, K=None, seg_hint=None) -> int:
    """How many segments the h/o scan should be split into (1 = plain serial scan).

    On the C550 the pass costs 2.3 us per 16-token chunk of the serial chain and
    only fills 32 of 104 SMs at ``H=8, K=V=64``; splitting the chain shortens the
    walk, so the same number of chunks is spread over more programs.  Measured
    there: 1.19 ms as one chain, 0.57 at 4 segments, 0.31 at 16, 0.34 at 32 and
    0.36 at 64 (16 chunks each), so the target is 16 chunks per segment, capped
    by how many programs the device can host.

    The win is entirely a latency win, so it needs a machine that the serial scan
    leaves idle and a chain long enough to amortise the two extra launches.
    Measured on the same card: the ``H=8, T=8192`` rows go 0.80x -> 1.58x (fused),
    0.97x -> 1.86x (cumulative) and 1.00x -> 2.02x (fwd), while every ``H=32``
    shape (already 128 CTAs, i.e. more than the 104 SMs) *regresses* (fused 1.17x
    -> 1.05x at T=8192, 1.10x -> 0.84x at T=2048).  The same ``H=8, K=V=64``
    chain keeps paying below 512 chunks: at ``T=4096`` (256 chunks) 16 segments
    take the fused row 0.86x -> 1.97x and at ``T=2048`` (128 chunks) 8 segments
    take it 0.95x -> 1.73x, with the sibling interfaces moving the same way
    (fwd 0.89x -> 2.19x and 0.96x -> 1.91x, cumulative 0.83x -> 1.90x and
    0.92x -> 1.71x), while ``T=1024`` (64 chunks, i.e. only 4 segments) is still
    a wash.  Hence: only when the serial grid fills at most a third of the SMs
    and there are at least 128 chunks, the shortest chain that still reaches 8
    segments.  (Row timings above are the repo's do_bench harness, 5 warm-up and
    10 repetitions, the same protocol as the benchmark table.)

    Auto segmentation is opt-in per backend (the segmented compose is only
    exact for square K=V heads, and the original diagonal-only compose was
    numerically wrong, see below); NVIDIA under-filled grids enable the exact
    compose automatically.  ``FG_KDA_HO_SEG`` overrides: ``off``/``0`` disables,
    an integer sets the count (rounded down to a divisor of the chunk count).
    """
    if cu_seqlens is not None or chunk_size not in (16, 32) or T % BT:
        return 1
    n_chunks = T // BT
    if n_chunks < 32:
        return 1
    if K is not None and not (V == K and 16 <= K <= 128):
        return 1
    raw = os.environ.get("FG_KDA_HO_SEG", "").strip().lower()
    if raw in ("off", "0", "false"):
        return 1
    if raw:
        try:
            n_seg = int(raw)
        except ValueError:
            return 1
    elif seg_hint is not None:
        # Backend-specific target from the T-Head PPU path; the shape/chain
        # guards above still apply and the divisor loop below clamps it.
        n_seg = int(seg_hint)
    else:
        # Exact segmented compose is available when K=V and 16<=K<=128
        # (checked above).  Enable it for NVIDIA under-filled grids once the
        # segment count is large enough to pay the two extra launches.
        # K=128 scans peak at 8 segments (measured on H100 at T=8192: 4/16/32
        # are slower), while K<=64 keeps 16.
        # Short chains stay serial: at T=512 K=128 (32 chunks, 4 per segment)
        # the extra launches cost ~40% on chunk_kda_fwd and the fused/cumg
        # entries; require at least 64 chunks for the K=128 compose.
        if K is not None and K > 64 and n_chunks < 64:
            return 1
        if not (
            _is_nvidia_device()
            and chunk_size == 16
            and K is not None
            and K <= 128
            and N * HV <= 16
        ):
            return 1
        n_seg = 8 if K > 64 else 16
    for cand in range(min(n_seg, n_chunks), 1, -1):
        if n_chunks % cand == 0 and n_chunks // cand >= 4:
            return cand
    return 1


def _kda_fwd_h_o_triton(
    kg,
    w,
    u,
    gk,
    qg,
    Aqk,
    scale,
    initial_state=None,
    output_final_state=False,
    state_v_first=False,
    cu_seqlens=None,
    chunk_indices=None,
    chunk_size=16,
    seg_hint=None,
):
    """Fused state propagation + output."""
    B, T, HV, K = kg.shape
    V = u.shape[-1]
    BT = chunk_size

    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    if cu_seqlens is None:
        N = B
        chunk_offsets = None
    else:
        N = len(cu_seqlens) - 1
        chunk_offsets = prepare_chunk_offsets(cu_seqlens, BT)

    final_state = None
    if output_final_state:
        if state_v_first:
            final_state = kg.new_zeros(N, HV, V, K, dtype=torch.float32)
        else:
            final_state = kg.new_zeros(N, HV, K, V, dtype=torch.float32)

    # The h/o pass writes every element of ``o`` (each chunk's tile is stored
    # under a full mask and the tail is masked, not skipped), so the buffer only
    # needs to exist: ``torch.zeros`` here cost 4 us of memset on the H100 and
    # 19 us on the C550 per call, and the benchmark harness measures that.
    o = torch.empty(B, T, HV, V, device=kg.device, dtype=u.dtype)

    def grid(meta):
        return (triton.cdiv(V, meta["BV"]), n_seg, N * HV)

    # How many 16-token chunks one program folds into a loop iteration.  The
    # state recurrence is sequential in the chunk index, so this is the only
    # knob that shortens the loop without touching the dependency chain, and it
    # has to divide ``NT = cdiv(T, BT)`` for the state to stay exact, so every
    # branch below only picks a depth that divides ``NT`` (an
    # ``FG_KDA_HO_UNROLL`` override has to obey the same rule).  Measured on H100
    # at ``T=8192, H=8, K=V=128``: 4 -> 8 lifts cumulative 0.83x -> 0.90x and
    # fused 0.87x -> 0.92x, while at ``T=384`` (NT=24) the deeper unroll loses
    # 1.60x -> 0.83x, hence the ``NT >= 128`` floor and the ``N * HV <= 16``
    # grid condition.
    n_chunks = T // BT if cu_seqlens is None else 0
    n_seg = _ho_seg_count(T, BT, HV, V, N, cu_seqlens, chunk_size, K=K, seg_hint=seg_hint)
    _unroll_env = os.environ.get("FG_KDA_HO_UNROLL", "").strip()
    if _unroll_env:
        unroll = int(_unroll_env)
    elif BT >= 64:
        # every extra in-flight chunk keeps another whole state slice alive, and
        # at BT=64 the operands are already four times wider: 4 deep needs
        # 243200 B of shared memory against the 232448 B an H100 SM has
        unroll = 2 if n_chunks % 2 == 0 else 1
    elif _is_nvidia_device() and n_chunks >= 128 and n_chunks % 8 == 0 and N * HV <= 16:
        # An 8-deep unroll keeps six extra state slices alive, which needs
        # more shared memory than the 64 KB that HCU/MACA parts have: Hygon
        # fails at K=V=128 (`OutOfResources ... Required: 104448, Hardware
        # limit: 65536`) and the C550 at K=V=64 (`Required: 108544`), so the
        # branch is NVIDIA-only (228 KB per SM).
        unroll = 8
    elif n_chunks and n_chunks % 4 == 0 and _is_nvidia_device():
        unroll = 4
    elif n_chunks and n_chunks % 2 == 0:
        unroll = 2
    else:
        unroll = 1

    ho_kwargs = dict(
        kg=kg,
        w=w,
        u=u,
        gk=gk,
        qg=qg,
        Aqk=Aqk,
        o=o,
        h0=initial_state,
        ht=final_state,
        hseg=None,
        seg_state=None,
        seg_gsum=None,
        seg_mtx=None,
        cu_seqlens=cu_seqlens,
        chunk_offsets=chunk_offsets,
        scale=scale,
        T=T,
        HV=HV,
        K=K,
        V=V,
        BT=BT,
        STATE_V_FIRST=state_v_first,
        UNROLL=unroll,
        NSEG=n_seg,
        PASS1=False,
        SEG_CHUNKS=0,
        DTYPE_ID=(
            0 if kg.dtype == torch.float16 else (1 if kg.dtype == torch.bfloat16 else 2)
        ),
    )
    if BT == 64:
        # The autotune space was tuned at BT=16; several of its cells need more
        # than the 228 KB an H100 SM has once BT doubles, and the tuner raises
        # instead of skipping them, so the 64 path pins the cell that
        # tools/ho_chunk_probe.py measured best (BV=16, 2 warps, 2 stages).
        _ho = _kda_fwd_h_o_triton_kernel.fn.fn
        # the kernel reads its head index from program_id(2), so the launch has to
        # stay three-dimensional even though this path never segments
        _ho[(triton.cdiv(V, 16), 1, N * HV)](
            **ho_kwargs,
            BV=16,
            IS_VARLEN=cu_seqlens is not None,
            USE_INITIAL_STATE=initial_state is not None,
            STORE_FINAL_STATE=final_state is not None,
            num_warps=2,
            num_stages=2,
        )
    elif n_seg > 1:
        seg_chunks = n_chunks // n_seg
        hseg = torch.empty(n_seg, N * HV, K, V, device=kg.device, dtype=torch.float32)
        seg_state = torch.empty_like(hseg)
        seg_gsum = torch.empty(n_seg, N * HV, K, device=kg.device, dtype=torch.float32)
        exact = K == V and 16 <= K <= 128
        seg_mtx = (
            torch.empty(
                n_seg,
                N * HV,
                K,
                V,
                device=kg.device,
                dtype=u.dtype,
            )
            if exact
            else None
        )
        # Both passes below bypass the autotuner and pin (BV=16, 2 warps, 1
        # stage).  The MACA backend miscompiles this kernel once the pipeliner
        # touches the segment start-state load: at num_stages >= 2 a non
        # v-first pass 2 wrote NaN over 6-40% of ``o`` on the C550 (a finite
        # sentinel proves the store still covers every element, so the NaNs are
        # computed, and num_stages=1 is exact for both layouts).  Stages buy
        # nothing here anyway: at 32 segments the C550 measures 0.179-0.184 ms
        # for stages 2-3 against 0.187 for stage 1.  The H100 needs two: at
        # 32 segments one stage measures 0.167 ms at V=64 and 0.451 at V=128
        # against 0.288 / 0.444 serial on ``1/8192/8``, so the split would lose
        # outright on the wide row, while two stages give 0.147 and 0.326.
        _seg_stages = 1 if _is_maca_device() else 2
        _ho = _kda_fwd_h_o_triton_kernel.fn.fn
        _ho_kw = dict(
            **ho_kwargs,
            BV=16,
            IS_VARLEN=cu_seqlens is not None,
            USE_INITIAL_STATE=False,
            num_warps=2,
            num_stages=_seg_stages,
        )
        _seg_grid = (triton.cdiv(V, 16), n_seg, N * HV)
        # pass 1: every segment on its own, from a zero state, keeping the state it
        # ends in and the decay it accumulated
        _ho[_seg_grid](
            **dict(
                _ho_kw,
                h0=None,
                ht=None,
                seg_state=seg_state,
                seg_gsum=seg_gsum,
                seg_mtx=seg_mtx,
                PASS1=True,
                SEG_CHUNKS=seg_chunks,
                UNROLL=1,
                STORE_FINAL_STATE=False,
                DUAL=exact,
            )
        )
        # the per-segment affine maps, serialised: h_start(s+1) = exp2(sum_s) * h_start(s) + B_s
        _kda_ho_seg_scan_kernel[(N * HV, triton.cdiv(V, 16))](
            hseg,
            seg_state,
            seg_gsum,
            initial_state,
            K=K,
            V=V,
            BV=16,
            NSEG=n_seg,
            USE_INITIAL_STATE=initial_state is not None,
            STATE_V_FIRST=state_v_first,
            seg_mtx=seg_mtx,
            EXACT=exact,
            num_warps=4,
            num_stages=1,
        )
        # pass 2: the same walk, now from the exact start state of each segment.
        # Short chains favour UNROLL=1 (measured: 0.28 ms against 0.34 at 32
        # segments), because the unrolled body only pays off across long walks.
        _ho[_seg_grid](
            **dict(
                _ho_kw,
                h0=None,
                hseg=hseg,
                seg_state=None,
                seg_gsum=None,
                PASS1=False,
                SEG_CHUNKS=seg_chunks,
                UNROLL=1,
                STORE_FINAL_STATE=final_state is not None,
            )
        )
    else:
        _pin_key = (kg.dtype, K, V, BT, unroll)
        # Triton 3.7.1 on Hopper cannot lower the 3-stage cells for fp16
        # ``K = V = 128`` (``make_ttgir`` raises ``PassManager::run failed``)
        # while the identical cells compile for bf16, and the autotuner raises
        # instead of skipping them.  Seed the pinned fallback before the tune
        # attempt: every fresh process would otherwise burn ~8 minutes on 12
        # failing compiles before reaching the same cell, and the number served
        # afterwards is unchanged.
        if kg.dtype == torch.float16 and K == 128 and V == 128 and _is_sm90_nvidia():
            _HO_PINNED_FALLBACK.add(_pin_key)

        def _pinned_launch():
            # The same conservative cell the segmented and BT=64 paths pin:
            # BV=16, 2 warps, 2 stages.  Three-dimensional grid because the
            # kernel reads its head index from program_id(2), and the
            # ``triton.heuristics`` defaults have to be passed explicitly when
            # the autotuner is bypassed.
            _ho = _kda_fwd_h_o_triton_kernel.fn.fn
            _ho[(triton.cdiv(V, 16), n_seg, N * HV)](
                **dict(
                    ho_kwargs,
                    BV=16,
                    IS_VARLEN=cu_seqlens is not None,
                    USE_INITIAL_STATE=initial_state is not None,
                    STORE_FINAL_STATE=final_state is not None,
                    num_warps=2,
                    num_stages=2,
                )
            )

        if _pin_key in _HO_PINNED_FALLBACK:
            _pinned_launch()
        else:
            try:
                _kda_fwd_h_o_triton_kernel[grid](**ho_kwargs)
            except RuntimeError:
                # See ``_HO_PINNED_FALLBACK``: some Triton linker/pipeliner
                # failures (not resource errors) are per-specialisation, and a
                # working cell exists in the same space.
                _HO_PINNED_FALLBACK.add(_pin_key)
                _pinned_launch()
    return o, final_state


def chunk_kda_fwd_with_cumulative_g(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_indices: torch.LongTensor | None = None,
    chunk_size: int = 16,
    safe_gate: bool = False,
    out: torch.Tensor | None = None,
    checkpoint_state: torch.Tensor | None = None,
    checkpoint_offsets: torch.Tensor | None = None,
    state_v_first: bool = False,
    return_h: bool = False,
    use_qk_l2norm_in_kernel: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Cumulative-gate KDA forward (vLLM ``_chunk_kda_fwd_with_cumulative_g`` shape).

    ``g`` must already be the chunk-local cumulative gate in log2 space and
    ``beta`` already activated.  ``safe_gate`` is accepted for signature parity:
    with a cumulative ``g`` the activation already happened, so it does not
    change the result.  ``out`` receives the output in place; unlike vLLM we
    never alias ``v`` when ``out`` is omitted.  Per-segment checkpoints are not
    materialised, so ``checkpoint_state``/``checkpoint_offsets`` must be None.
    """
    # The kernels build no autograd graph, so a caller that wants gradients would
    # silently get a detached result.  Gate on the inputs rather than on
    # `torch.is_grad_enabled()`: vLLM calls this under the ambient grad mode of
    # the surrounding inference step, which is enabled but never differentiated.
    if any(
        t is not None and t.requires_grad for t in (q, k, v, g, beta, initial_state)
    ):
        raise RuntimeError(
            "chunk_kda_fwd_with_cumulative_g only supports inference/no-grad mode"
        )
    if checkpoint_state is not None or checkpoint_offsets is not None:
        raise NotImplementedError(
            "checkpoint_state/checkpoint_offsets are not supported: FlagGems "
            "does not materialise per-segment states"
        )
    if return_h:
        raise NotImplementedError(
            "chunk_kda_fwd_with_cumulative_g does not materialise per-chunk states"
        )
    if chunk_size not in (16, 32):
        raise NotImplementedError(
            "chunk_kda_fwd_with_cumulative_g requires chunk_size=16 or 32, got "
            f"{chunk_size}"
        )
    o, final_state = chunk_kda_fwd_infer_triton(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        scale=scale,
        initial_state=initial_state,
        output_final_state=output_final_state,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        use_gate_in_kernel=False,
        use_beta_sigmoid_in_kernel=False,
        state_v_first=state_v_first,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        chunk_size=chunk_size,
        cumulative_g=True,
        safe_gate=safe_gate,
    )
    if out is not None:
        out.copy_(o)
        o = out
    return o, final_state


def _is_npu_device() -> bool:
    """True on Ascend NPU devices (``torch.npu``), where only TLE is exercised."""
    npu = getattr(torch, "npu", None)
    if npu is None:
        return False
    try:
        return bool(npu.is_available())
    except Exception:  # noqa: BLE001
        return False


def _inline_gate_preferred(
    gate_dtype: torch.dtype | None = None, head_dim: int | None = None
) -> bool:
    """Whether to fuse the gate activation into the intra kernel by default.

    ``FG_KDA_FUSED_INLINE`` overrides this either way.  Fusing drops a launch
    and a full read/write of the ``[B, T, H, K]`` gate tensor, but the intra
    kernel then carries the gate's live registers through every matmul - which
    is why the hoisted gate used to be the default (a PPU probe measured the
    standalone kernel at 0.14 ms against 0.69 ms for the in-kernel version at
    ``T=8192 H=32 D=128``).

    Measured end-to-end on 2026-11-28 with the benchmark's own data (deep gate
    logits), on the ``fused_gate`` rows, the fused path wins on every CUDA-like
    part that was tried: Hygon HCU ``1/8192/8/128`` 0.727x -> 0.808x (fp16),
    0.723x -> 0.805x (bf16) and ``1/8192/32/64`` 0.908x -> 1.009x; MUSA
    ``1/8192/8/128`` 0.667x -> 0.788x, ``1/1024/32/128`` 1.041x -> 1.439x,
    ``1/2048/32/64`` 0.864x -> 1.210x; NVIDIA H100 ``1/8192/8/128`` 0.890x ->
    1.123x; PPU ``1/8192/8/128`` 1.010x -> 1.093x and ``1/2048/32/128`` 1.137x
    -> 1.261x; MetaX C550 ``1/8192/8/64`` 0.748x -> 0.838x (fp16), 0.734x ->
    0.780x (bf16).  Ascend is left on the hoisted gate: its fused-gate rows
    already clear the bar on the composed reference and the in-kernel path has
    not been measured there.
    """
    raw = os.environ.get("FG_KDA_FUSED_INLINE", "").strip()
    if raw:
        return raw.lower() not in ("0", "false", "no")
    if (
        gate_dtype == torch.bfloat16
        and (head_dim or 0) >= 128
        and (_is_maca_device() or _is_musa_device())
    ):
        # The in-kernel gate widens the bf16 intra kernel's live registers; on
        # the MACA/MUSA parts the hoisted gate is ~1.5x faster at D=128 bf16
        # (measured on MTT S5000: 30.8 ms vs 46.1 ms at T=8192) while staying
        # slower at D=64, so the split is per dtype and head dimension.
        return False
    return not _is_npu_device()


def chunk_kda_with_fused_gate_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    raw_g: torch.Tensor,
    raw_beta: torch.Tensor,
    A_log: torch.Tensor,
    g_bias: torch.Tensor | None = None,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    lower_bound: float | None = None,
    cu_seqlens: torch.LongTensor | None = None,
    out: torch.Tensor | None = None,
    checkpoint_state: torch.Tensor | None = None,
    checkpoint_offsets: torch.Tensor | None = None,
    chunk_size: int = 16,
    state_v_first: bool = True,
    return_h: bool = False,
    use_qk_l2norm_in_kernel: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Fused-gate KDA forward (vLLM ``chunk_kda_with_fused_gate_fwd`` shape).

    ``raw_beta`` is raw logits: the kernel applies ``sigmoid`` (as vLLM does).
    The gate is bounded when ``lower_bound`` is not None and uses the softplus
    form otherwise, mirroring vLLM's ``safe_gate = lower_bound is not None``; the
    gate activation, the in-chunk cumsum and the ``RCP_LN2`` rescale all run
    inside the kernels.
    """
    if checkpoint_state is not None or checkpoint_offsets is not None:
        raise NotImplementedError(
            "checkpoint_state/checkpoint_offsets are not supported: FlagGems "
            "does not materialise per-segment states"
        )
    if return_h:
        raise NotImplementedError(
            "chunk_kda_with_fused_gate_fwd does not materialise per-chunk states"
        )
    if chunk_size != 16:
        raise NotImplementedError(
            "chunk_kda_with_fused_gate_fwd requires chunk_size=16, got " f"{chunk_size}"
        )
    safe_gate = lower_bound is not None
    if state_v_first and not _inline_gate_preferred(raw_g.dtype, k.shape[-1]):
        # The gate activation is a pure elementwise pass, and doing it inside the
        # intra kernel costs ~5x what the dedicated kernel costs (measured on
        # PPU: 0.69 ms inline vs 0.14 ms standalone at T=8192, H=32, D=128),
        # because the intra kernel then carries the extra live registers through
        # every matmul.  Materialise the gate once and reuse the plain forward,
        # which is the path the chunk_kda_fwd benchmark already exercises.  On
        # the HCU and MUSA parts the trade goes the other way; see
        # _inline_gate_preferred.
        gate, beta = _fused_kda_gate_beta(
            raw_g,
            raw_beta,
            A_log,
            g_bias,
            lower_bound if safe_gate else None,
            out_dtype=q.dtype,
        )
        # beta is a tiny tensor but a f32 beta changes the intra autotune key
        # and the winning config: keep it in the input dtype, as the plain
        # chunk_kda_fwd path sees it.
        beta = beta.to(q.dtype)
        prev_cap = _FUSED_BT32_ACTIVE[0]
        _FUSED_BT32_ACTIVE[0] = _FUSED_BT32_HCU_CAP
        try:
            o, final_state = chunk_kda_fwd(
                q,
                k,
                v,
                gate,
                beta,
                scale,
                initial_state,
                output_final_state,
                cu_seqlens=cu_seqlens,
                use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            )
        finally:
            _FUSED_BT32_ACTIVE[0] = prev_cap
    else:
        # The HCU and MUSA parts run the gate inside the intra kernel; the
        # forward chunk-size picker below still honours the fused-call BT32 cap.
        prev_cap = _FUSED_BT32_ACTIVE[0]
        _FUSED_BT32_ACTIVE[0] = _FUSED_BT32_HCU_CAP
        seg_hint = None
        if (
            _is_ppu_device()
            and k.shape[-1] == 64
            and v.shape[-1] == 64
            and q.shape[1] >= 4096
            and q.shape[0] * v.shape[2] <= 8
        ):
            seg_hint = 8
        try:
            o, final_state = chunk_kda_fwd_infer_triton(
                q=q,
                k=k,
                v=v,
                g=raw_g,
                beta=raw_beta,
                scale=scale,
                initial_state=initial_state,
                output_final_state=output_final_state,
                use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
                use_gate_in_kernel=True,
                use_beta_sigmoid_in_kernel=True,
                state_v_first=state_v_first,
                cu_seqlens=cu_seqlens,
                chunk_size=chunk_size,
                safe_gate=safe_gate,
                lower_bound=lower_bound if safe_gate else None,
                A_log=A_log,
                dt_bias=g_bias,
                ho_seg_hint=seg_hint,
            )
        finally:
            _FUSED_BT32_ACTIVE[0] = prev_cap
    if out is not None:
        out.copy_(o)
        o = out
    return o, final_state


def chunk_kda_fwd_infer_triton(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = True,
    use_gate_in_kernel: bool = True,
    use_beta_sigmoid_in_kernel: bool = True,
    state_v_first: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_indices: torch.LongTensor | None = None,
    chunk_size: int = 16,
    safe_gate: bool = False,
    lower_bound: float | None = None,
    A_log: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    cumulative_g: bool = False,
    ho_seg_hint: int | None = None,
    **kwargs,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Plain-Triton inference forward for chunk KDA (TLE-free fallback)."""
    # BT is what the intra *and* the h/o pass both use, so it is chosen here:
    # 32-token chunks halve the serial steps of the state pass and pay one extra
    # sub-block in the intra pass (see _kda_pick_chunk_size for the rule)
    BT, span_pt = _kda_pick_chunk_size(
        q, v, g, chunk_size, cumulative_g, lower_bound=lower_bound, A_log=A_log
    )
    if BT != chunk_size and chunk_indices is not None:
        # The caller supplied chunk indices at its own grain.  They are one of
        # the pass's launch geometries, so a 32-token pass needs 32-token
        # indices; rebuild them when the layout allows it and otherwise stay at
        # the caller's chunk size rather than indexing the wrong chunks.
        if cu_seqlens is not None:
            chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
        else:
            BT, span_pt = chunk_size, None
    # a caller that cumsummed g itself may have done it at 16 grain
    rebase_g = bool(cumulative_g and BT != chunk_size)

    if scale is None:
        scale = q.shape[-1] ** -0.5

    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)

    w, u, qg, kg, Aqk, Akk, g_cumsum = _kda_fwd_intra_triton(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        scale=scale,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        chunk_size=BT,
        lower_bound=lower_bound,
        A_log=A_log if use_gate_in_kernel else None,
        dt_bias=dt_bias,
        use_qk_l2norm=use_qk_l2norm_in_kernel,
        apply_beta_sigmoid=use_beta_sigmoid_in_kernel,
        cumulative_g=cumulative_g,
        rebase_g=rebase_g,
        span_pt=span_pt,
    )

    # The fused h/o kernel is materially faster when the running state is kept
    # V-first: the K-first layout forces a transposed 64 x BV tile inside the
    # serial loop (measured ~0.63 ms vs ~0.47 ms at T=8192).  Convert on the way
    # in and out so callers can keep using the K-first API.
    _nvidia = _prefer_v_first_state()
    if _nvidia and initial_state is not None and not state_v_first:
        initial_state = initial_state.transpose(-1, -2).contiguous()

    o, final_state = _kda_fwd_h_o_triton(
        kg=kg,
        w=w,
        u=u,
        gk=g_cumsum,
        qg=qg,
        Aqk=Aqk,
        scale=scale,
        initial_state=initial_state,
        output_final_state=output_final_state,
        state_v_first=True if _nvidia else state_v_first,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        chunk_size=BT,
        seg_hint=ho_seg_hint,
    )

    if _nvidia and final_state is not None and not state_v_first:
        final_state = final_state.transpose(-1, -2).contiguous()
    return o, final_state


# =============================================================================
# Input validation (shared by both paths)
# =============================================================================


def _validate_chunk_kda_inputs(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor | None,
    cu_seqlens: torch.LongTensor | None,
    A_log: torch.Tensor | None,
    dt_bias: torch.Tensor | None,
    chunk_size: int,
    state_v_first: bool,
    use_qk_l2norm_in_kernel: bool,
    use_gate_in_kernel: bool,
    use_beta_sigmoid_in_kernel: bool,
    allow_neg_eigval: bool,
    safe_gate: bool,
    lower_bound: float | None,
    pre_activated: bool = False,
) -> None:
    # The raw-gate TLE entry is a pure inference kernel.  The pre-activated
    # entries are the ones vLLM calls from its decode step, which runs under
    # the ambient grad mode without differentiating, so they check
    # ``requires_grad`` themselves instead of refusing an enabled grad mode.
    if torch.is_grad_enabled() and not pre_activated:
        raise RuntimeError("chunk_kda TLE path only supports inference/no-grad mode")
    if chunk_size != 16:
        raise ValueError(f"chunk_kda TLE path requires chunk_size=16, got {chunk_size}")
    supported_dtypes = (torch.bfloat16, torch.float16)
    # The pre-activated entries read ``g``/``beta`` straight from vLLM, which
    # keeps both in fp32 (post-cumsum gate, sigmoid-ed beta); the Ascend prep
    # kernel loads them as fp32 either way. The raw-gate entry still feeds the
    # activation a bf16/fp16 gate, so the stricter tuple applies to it.
    gate_dtypes = supported_dtypes + ((torch.float32,) if pre_activated else ())
    for name, tensor in (("q", q), ("k", k), ("v", v), ("g", g), ("beta", beta)):
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor")
        if tensor.device != q.device:
            raise ValueError(f"{name} must be on the same device as q")
        allowed_dtypes = gate_dtypes if name in ("g", "beta") else supported_dtypes
        if tensor.dtype not in allowed_dtypes:
            raise ValueError(
                f"chunk_kda TLE path requires {name} dtype to be bf16 or fp16, "
                f"got {tensor.dtype}"
            )
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4 or g.ndim != 4:
        raise ValueError("q, k, v, and g must be 4D tensors in [B, T, H, D] layout")
    if beta.ndim != 3:
        raise ValueError("beta must be a 3D tensor in [B, T, HV] layout")

    B, T, H, K = q.shape
    Bk, Tk, Hk, Kk = k.shape
    Bv, Tv, HV, V = v.shape
    if (Bk, Tk, Hk, Kk) != (B, T, H, K):
        raise ValueError(f"k must have shape {tuple(q.shape)}, got {tuple(k.shape)}")
    if (Bv, Tv) != (B, T):
        raise ValueError("v must share B and T dimensions with q/k")
    if g.shape != (B, T, HV, K):
        raise ValueError(f"g must have shape {(B, T, HV, K)}, got {tuple(g.shape)}")
    if beta.shape != (B, T, HV):
        raise ValueError(f"beta must have shape {(B, T, HV)}, got {tuple(beta.shape)}")
    if K not in (64, 128, 256):
        raise ValueError(f"chunk_kda TLE path requires K in {{64, 128, 256}}, got {K}")
    if V <= 0:
        raise ValueError(f"chunk_kda TLE path requires V > 0, got {V}")
    if HV < H or HV % H != 0:
        raise ValueError(f"chunk_kda TLE path requires HV % H == 0, got H={H}, HV={HV}")

    if not use_qk_l2norm_in_kernel:
        raise ValueError("chunk_kda TLE path requires use_qk_l2norm_in_kernel=True")
    if allow_neg_eigval:
        raise ValueError("chunk_kda TLE path does not support allow_neg_eigval=True")
    # ``pre_activated`` entries (``chunk_kda_fwd`` and
    # ``chunk_kda_fwd_with_cumulative_g``) receive the gate already activated and
    # beta already sigmoid-ed, so they carry none of the raw-gate parameters.
    if not pre_activated:
        if not use_gate_in_kernel:
            raise ValueError("chunk_kda TLE path requires use_gate_in_kernel=True")
        if not use_beta_sigmoid_in_kernel:
            raise ValueError(
                "chunk_kda TLE path requires use_beta_sigmoid_in_kernel=True"
            )
        if not safe_gate:
            raise ValueError("chunk_kda TLE path requires safe_gate=True")
        if lower_bound is None:
            raise ValueError("chunk_kda TLE path requires lower_bound")
        if A_log is None:
            raise ValueError("chunk_kda TLE path requires A_log")
        if A_log.device != q.device:
            raise ValueError("A_log must be on the same device as q")
        if A_log.numel() != HV:
            raise ValueError(f"A_log.numel() must be HV={HV}, got {A_log.numel()}")
        if dt_bias is None:
            raise ValueError("chunk_kda TLE path requires dt_bias")
        if dt_bias.device != q.device:
            raise ValueError("dt_bias must be on the same device as q")
        if dt_bias.numel() != HV * K:
            raise ValueError(
                f"dt_bias.numel() must be HV*K={HV * K}, got {dt_bias.numel()}"
            )

    if cu_seqlens is not None:
        if cu_seqlens.ndim != 1:
            raise ValueError("cu_seqlens must be a 1D tensor")
        if cu_seqlens.dtype != torch.long:
            raise ValueError("cu_seqlens must have dtype torch.long")
        if cu_seqlens.device != q.device:
            raise ValueError("cu_seqlens must be on the same device as q")
        if B != 1:
            raise ValueError("cu_seqlens packed varlen inputs must use B=1")

    if initial_state is not None:
        if initial_state.device != q.device:
            raise ValueError("initial_state must be on the same device as q")
        N = len(cu_seqlens) - 1 if cu_seqlens is not None else B
        expected_shape = (N, HV, V, K) if state_v_first else (N, HV, K, V)
        if tuple(initial_state.shape) != expected_shape:
            raise ValueError(
                f"initial_state must have shape {expected_shape}, "
                f"got {tuple(initial_state.shape)}"
            )


def chunk_kda_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float,
    initial_state: torch.Tensor,
    output_final_state: bool,
    cu_seqlens: torch.Tensor | None = None,
    use_qk_l2norm_in_kernel: bool = True,
):
    """FLA-compatible forward (same signature as ``chunk_kda_fwd``).

    q/k: L2-normalised inside the kernel (normalising twice is equivalent).
    g: a **per-token** natural-log gate (the kernel cumsums it, then applies RCP_LN2).
    beta: already sigmoid-activated.
    initial_state / ht: V-first, i.e. ``[N, H, V, K]``.
    """
    return chunk_kda_fwd_infer_triton(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        scale=scale,
        initial_state=initial_state,
        output_final_state=output_final_state,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,  # False when pre-normed
        use_gate_in_kernel=False,  # g is already activated: skip the gate pass
        use_beta_sigmoid_in_kernel=False,  # beta is already sigmoid'ed
        state_v_first=True,  # FLA keeps its state V-first
        cu_seqlens=cu_seqlens,
        chunk_size=16,
        cumulative_g=False,  # g is per token, so the kernel cumsums it
    )


# =============================================================================
# Public entry: validate, then dispatch (TLE if available, else Triton)
# =============================================================================


def chunk_kda(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = True,
    use_gate_in_kernel: bool = True,
    use_beta_sigmoid_in_kernel: bool = True,
    allow_neg_eigval: bool = False,
    safe_gate: bool = True,
    lower_bound: float | None = None,
    state_v_first: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 16,
    **kwargs,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Inference-only implementation of chunk Kimi Delta Attention.

    Inputs use seq-first layout: q/k ``[B, T, H, K]``, v/g ``[B, T, HV, *]``,
    and beta ``[B, T, HV]``. q/k L2 norm, gate activation, and beta sigmoid are
    computed inside the kernels. Backend selection defaults to automatic and
    can be forced with ``FLAGGEMS_CHUNK_KDA_BACKEND``.
    """
    A_log = kwargs.get("A_log")
    dt_bias = kwargs.get("dt_bias")

    _validate_chunk_kda_inputs(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        initial_state=initial_state,
        cu_seqlens=cu_seqlens,
        A_log=A_log,
        dt_bias=dt_bias,
        chunk_size=chunk_size,
        state_v_first=state_v_first,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        use_gate_in_kernel=use_gate_in_kernel,
        use_beta_sigmoid_in_kernel=use_beta_sigmoid_in_kernel,
        allow_neg_eigval=allow_neg_eigval,
        safe_gate=safe_gate,
        lower_bound=lower_bound,
    )

    backend = _chunk_kda_backend()
    strict_tle_reason = strict_tle_input_error(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        initial_state=initial_state,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        use_gate_in_kernel=use_gate_in_kernel,
        use_beta_sigmoid_in_kernel=use_beta_sigmoid_in_kernel,
        allow_neg_eigval=allow_neg_eigval,
        state_v_first=state_v_first,
        cu_seqlens=cu_seqlens,
        safe_gate=safe_gate,
        lower_bound=lower_bound,
        A_log=A_log,
        dt_bias=dt_bias,
        chunk_size=chunk_size,
    )
    if backend == "strict_tle" and strict_tle_reason is not None:
        raise RuntimeError(
            f"{_BACKEND_ENV}=strict_tle was requested, but {strict_tle_reason}"
        )
    if backend == "tle" and not HAS_TLE_KDA:
        raise RuntimeError(f"{_BACKEND_ENV}=tle requires Triton TLE >= 3.6.0")

    if backend in {"auto", "strict_tle"} and strict_tle_reason is None:
        return chunk_kda_fwd_infer_strict_tle(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            scale=scale,
            initial_state=initial_state,
            output_final_state=output_final_state,
            state_v_first=state_v_first,
            cu_seqlens=cu_seqlens,
            chunk_size=chunk_size,
            safe_gate=safe_gate,
            lower_bound=lower_bound,
            A_log=A_log,
            dt_bias=dt_bias,
        )

    if backend in {"auto", "tle"} and HAS_TLE_KDA:
        return chunk_kda_fwd_infer(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            scale=scale,
            initial_state=initial_state,
            output_final_state=output_final_state,
            state_v_first=state_v_first,
            cu_seqlens=cu_seqlens,
            chunk_size=chunk_size,
            safe_gate=safe_gate,
            lower_bound=lower_bound,
            A_log=A_log,
            dt_bias=dt_bias,
        )

    return chunk_kda_fwd_infer_triton(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        scale=scale,
        initial_state=initial_state,
        output_final_state=output_final_state,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        use_gate_in_kernel=use_gate_in_kernel,
        use_beta_sigmoid_in_kernel=use_beta_sigmoid_in_kernel,
        state_v_first=state_v_first,
        cu_seqlens=cu_seqlens,
        chunk_size=chunk_size,
        safe_gate=safe_gate,
        lower_bound=lower_bound,
        A_log=A_log,
        dt_bias=dt_bias,
    )


@triton.jit
def _kda_gate_beta_fwd_kernel(
    raw_g,
    raw_beta,
    A_log,
    dt_bias,
    gate,
    beta_out,
    lower_bound,
    softplus_beta: tl.constexpr,
    softplus_threshold: tl.constexpr,
    T,
    stride_g_batch: tl.constexpr,
    stride_g_token: tl.constexpr,
    stride_beta_batch: tl.constexpr,
    stride_beta_token: tl.constexpr,
    stride_gate_batch: tl.constexpr,
    stride_beta_out_batch: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    BT: tl.constexpr,
    BD: tl.constexpr,
    HAS_DT_BIAS: tl.constexpr,
    USE_LOWER_BOUND: tl.constexpr,
    launch_pdl: tl.constexpr,
):
    if launch_pdl:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()

    i_t, i_h, i_b = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    o_t = i_t * BT + tl.arange(0, BT)
    o_d = tl.arange(0, BD)
    m_t = o_t < T
    m_d = o_d < D

    p_g = (
        raw_g
        + i_b * stride_g_batch
        + o_t[:, None] * stride_g_token
        + i_h * D
        + o_d[None, :]
    )
    b_g = tl.load(p_g, mask=m_t[:, None] & m_d[None, :], other=0.0).to(tl.float32)
    if HAS_DT_BIAS:
        b_bias = tl.load(
            dt_bias + i_h * D + o_d,
            mask=m_d,
            other=0.0,
        ).to(tl.float32)
        b_g += b_bias[None, :]

    b_a = tl.exp(tl.load(A_log + i_h).to(tl.float32))
    if USE_LOWER_BOUND:
        b_gate = lower_bound * tl.sigmoid(b_a * b_g)
    else:
        b_scaled = b_g * softplus_beta
        b_softplus = tl.where(
            b_scaled > softplus_threshold,
            b_g,
            tl.log(1.0 + tl.exp(b_scaled)) / softplus_beta,
        )
        b_gate = -b_a * b_softplus

    p_gate = (
        gate + i_b * stride_gate_batch + (o_t[:, None] * H + i_h) * D + o_d[None, :]
    )
    tl.store(
        p_gate,
        b_gate,
        mask=m_t[:, None] & m_d[None, :],
    )

    b_beta = tl.load(
        raw_beta + i_b * stride_beta_batch + o_t * stride_beta_token + i_h,
        mask=m_t,
        other=0.0,
    ).to(tl.float32)
    tl.store(
        beta_out + i_b * stride_beta_out_batch + o_t * H + i_h,
        tl.sigmoid(b_beta),
        mask=m_t,
    )


def _fused_kda_gate_beta(
    raw_g: torch.Tensor,
    raw_beta: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor | None,
    lower_bound: float | None,
    out_dtype: torch.dtype | None = None,
    beta_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    B, T, H, D = raw_g.shape
    assert raw_beta.shape == (B, T, H)
    assert raw_g.stride()[2:] == (D, 1)
    assert raw_beta.stride(2) == 1
    # The intra kernel only ever casts the gate to f32 for its arithmetic, so a
    # caller that feeds it straight back can keep the input dtype and halve the
    # traffic on the largest tensor (134 MB -> 67 MB at T=8192, H=32, D=128).
    gate = torch.empty(
        (B, T, H, D), dtype=out_dtype or torch.float32, device=raw_g.device
    )
    # ``beta_dtype`` lets a caller that feeds beta straight into the forward keep
    # the input dtype instead of paying a separate host-side cast.
    beta = torch.empty(
        (B, T, H), dtype=beta_dtype or torch.float32, device=raw_beta.device
    )

    if T > 0:
        _launch_gate_kernel(
            raw_g, raw_beta, A_log, dt_bias, gate, beta, lower_bound, 1.0, 20.0
        )
    return gate, beta


# =============================================================================
# 64-token intra path (opt-in prototype: FG_KDA_BT64=1)
# =============================================================================
#
# Why: at BT=16 the state pass runs T/16 = 512 serial chunk steps at T=8192 and
# its parallel grid is only cdiv(V, BV) * N * HV programs (64 for H=8), which is
# why the H=8 rows sit at 0.69-0.90x of vLLM.  Measured on H100, the same state
# pass at BT=64 is 1.90x faster (0.498 -> 0.262 ms at T=8192, HV=8, K=V=128).
# The price is that the intra-chunk matrix becomes 64x64 instead of 16x16, and a
# dense 64x64 solve is O(BT^3) -- 9 matmuls per chunk, about as expensive as the
# whole state pass.  So the 64x64 work is kept block-wise:
#
#   A: 4 diagonal 16x16 blocks with the elementwise difference form (exact, as
#      at BT=16) and 6 cross blocks factored around the last token of the column
#      block.  No exponent is ever positive -- g is a non-increasing cumsum and
#      the reference token n sits between s and t, so exp2(g_t - g_n) <= 1 and
#      exp2(g_n - g_s) <= 1 for every row/column pair of a cross block.  This is
#      the construction vLLM uses at BT=64, and why it cannot overflow.
#
#   X = (I + A_kk)^-1 as a block-triangular inverse:
#      X[i][i] = (I + A[i][i])^-1                  (16x16 Neumann doubling)
#      X[i][j] = -(I + A[i][i])^-1 sum_{m=j}^{i-1} A[i][m] X[m][j]
#
#   w = X @ (beta * k * 2^g),  u = X @ (beta * v),  then qg / kg as usual.
#
# Validated against an fp64 dense reference in tools/cross_check_intra64.py:
# worst relative error 7.5e-04 on u (4% of the harness atol), with fp32 dots it
# is ~1e-08.  The off-diagonal minus sign and the fp32 gate subtraction are the
# two details that are easy to get wrong (see that tool for the derivations).
#
# Requires L2-normalised q/k: with raw q/k, |A_kk| ~ 27 pushes cond(I + A_kk) to
# ~1e21 and the block solve is ill-posed for any implementation, so the caller
# only takes this path when use_qk_l2norm_in_kernel is on.

_KDA_BT64 = os.environ.get("FG_KDA_BT64", "0").strip().lower() in ("1", "true", "yes")
_KDA_BC = 16


@triton.jit
def _solve_bc16(L, BC: tl.constexpr):
    """(I + L)^-1 for a strictly lower-triangular BCxBC block."""
    o = tl.arange(0, BC)
    b_I = (o[:, None] == o[None, :]).to(tl.float16)
    b_Ai = b_I - L
    b_L2 = _dot_f16(L, L)
    b_Ai = b_Ai + _dot_f16(b_Ai, b_L2)
    b_L4 = _dot_f16(b_L2, b_L2)
    b_Ai = b_Ai + _dot_f16(b_Ai, b_L4)
    b_L8 = _dot_f16(b_L4, b_L4)
    b_Ai = b_Ai + _dot_f16(b_Ai, b_L8)
    return b_Ai


@triton.jit
def _ld16(p, rows, o_k, sR, K: tl.constexpr, T):
    """Load a [16, BK] tile at `rows` (already absolute, masked against T)."""
    m = (rows[:, None] < T) & (o_k[None, :] < K)
    return tl.load(p + rows[:, None] * sR + o_k[None, :], mask=m, other=0.0)


@triton.jit
def _lda16(Akk, rows, cols, T, HV: tl.constexpr, BT: tl.constexpr):
    """Load a [16, 16] block of the A_kk scratch as fp16."""
    m = (rows[:, None] < T) & (cols[None, :] < T)
    return tl.load(
        Akk + rows[:, None] * (HV * BT) + cols[None, :], mask=m, other=0.0
    ).to(tl.float16)


@triton.jit(do_not_specialize=["T"])
def _kda_gate64_kernel(
    g,
    g_out,
    q,
    k,
    q_rstd,
    k_rstd,
    A_log,
    dt_bias,
    lower_bound,
    cu_seqlens,
    chunk_indices,
    T,
    HV: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    USE_GATE_IN_KERNEL: tl.constexpr,
    USE_LOWER_BOUND: tl.constexpr,
    HAS_DT_BIAS: tl.constexpr,
    CUMULATIVE_G: tl.constexpr,
    USE_QK_L2NORM: tl.constexpr,
    REBASE_HALF: tl.constexpr,
    g_scale: tl.constexpr,
    l2norm_eps: tl.constexpr,
):
    """Chunk-local gate activation + cumsum, plus the q/k row norms, at 64 grain.

    ``REBASE_HALF`` re-bases a chunk-local ``g`` that the caller cumsummed at a
    *finer* grain (16) onto this chunk (32): rows in the second half are shifted
    by the first half's total decay, which is exactly the coarser cumsum.  It is
    only used by the 32-token path, whose caller may hand us 16-grain gates.
    """
    i_t, i_bh = tl.program_id(0), tl.program_id(1)
    i_b, i_hv = i_bh // HV, i_bh % HV
    if IS_VARLEN:
        i_n = tl.load(chunk_indices + i_t * 2).to(tl.int32)
        i_tc = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int32)
        bos = tl.load(cu_seqlens + i_n).to(tl.int32)
        eos = tl.load(cu_seqlens + i_n + 1).to(tl.int32)
        T = eos - bos
    else:
        i_tc = i_t
        bos, eos = i_b * T, i_b * T + T
    if i_tc * BT >= T:
        return

    g += (bos * HV + i_hv) * K
    g_out += (bos * HV + i_hv) * K
    q += (bos * HV + i_hv) * K
    k += (bos * HV + i_hv) * K
    # q_rstd/k_rstd are (B, T, HV) and the store below already adds i_hv, so
    # this advance carries the batch offset only.  Without it every batch wrote
    # batch 0's rows and left the rest uninitialised, which is what made the
    # 32-token path disagree with itself for B > 1 while the 16-token path
    # (a different kernel) stayed exact.
    q_rstd += bos * HV
    k_rstd += bos * HV

    o_r = tl.arange(0, BT)
    m_r = i_tc * BT + o_r < T

    if USE_GATE_IN_KERNEL:
        b_A = exp2(tl.load(A_log + i_hv).to(tl.float32) * g_scale)

    b_q_ss = tl.zeros([BT], dtype=tl.float32)
    b_k_ss = tl.zeros([BT], dtype=tl.float32)

    for i_k in range(tl.cdiv(K, BK)):
        p_g = tl.make_block_ptr(
            g, (T, K), (HV * K, 1), (i_tc * BT, i_k * BK), (BT, BK), (1, 0)
        )
        b_g = tl.load(p_g, boundary_check=(0, 1)).to(tl.float32)
        if not CUMULATIVE_G:
            if USE_GATE_IN_KERNEL:
                if HAS_DT_BIAS:
                    p_dt = tl.make_block_ptr(
                        dt_bias + i_hv * K, (K,), (1,), (i_k * BK,), (BK,), (0,)
                    )
                    b_g = (
                        b_g + tl.load(p_dt, boundary_check=(0,)).to(tl.float32)[None, :]
                    )
                if USE_LOWER_BOUND:
                    b_g = (lower_bound * g_scale) * tl.sigmoid(b_A * b_g)
                else:
                    b_g = -b_A * _softplus(b_g) * g_scale
            else:
                b_g = b_g * g_scale
            b_g = tl.where(m_r[:, None], b_g, 0.0)
            b_g = tl.cumsum(b_g, axis=0)
        elif REBASE_HALF:
            b_half = tl.sum(tl.where(o_r[:, None] == BT // 2 - 1, b_g, 0.0), axis=0)
            b_g = b_g + tl.where(o_r[:, None] >= BT // 2, b_half[None, :], 0.0)
        p_go = tl.make_block_ptr(
            g_out, (T, K), (HV * K, 1), (i_tc * BT, i_k * BK), (BT, BK), (1, 0)
        )
        tl.store(p_go, b_g, boundary_check=(0, 1))

        p_q = tl.make_block_ptr(
            q, (T, K), (HV * K, 1), (i_tc * BT, i_k * BK), (BT, BK), (1, 0)
        )
        p_k = tl.make_block_ptr(
            k, (T, K), (HV * K, 1), (i_tc * BT, i_k * BK), (BT, BK), (1, 0)
        )
        if USE_QK_L2NORM:
            b_q = tl.load(p_q, boundary_check=(0, 1)).to(tl.float32)
            b_k = tl.load(p_k, boundary_check=(0, 1)).to(tl.float32)
            b_q_ss += tl.sum(b_q * b_q, axis=1)
            b_k_ss += tl.sum(b_k * b_k, axis=1)

    o_t = i_tc * BT + o_r
    if USE_QK_L2NORM:
        b_q_rstd = tl.rsqrt(b_q_ss + l2norm_eps)
        b_k_rstd = tl.rsqrt(b_k_ss + l2norm_eps)
    else:
        # the caller normalised q/k on the host: rstd is 1, and the intra
        # kernels still multiply by it so there is a single code path there
        b_q_rstd = tl.full([BT], 1.0, tl.float32)
        b_k_rstd = tl.full([BT], 1.0, tl.float32)
    tl.store(q_rstd + o_t * HV + i_hv, b_q_rstd, mask=m_r)
    tl.store(k_rstd + o_t * HV + i_hv, b_k_rstd, mask=m_r)


@triton.jit(do_not_specialize=["T"])
def _kda_intra64_a_kernel(
    q,
    k,
    g_out,
    beta,
    q_rstd,
    k_rstd,
    Aqk,
    Akk,
    scale,
    cu_seqlens,
    chunk_indices,
    T,
    HV: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
    BK: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    APPLY_BETA_SIGMOID: tl.constexpr,
):
    """One program per (column block, chunk, head); writes the 64x64 A block-wise."""
    i_j = tl.program_id(0)
    i_t, i_bh = tl.program_id(1), tl.program_id(2)
    i_b, i_hv = i_bh // HV, i_bh % HV
    if IS_VARLEN:
        i_n = tl.load(chunk_indices + i_t * 2).to(tl.int32)
        i_tc = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int32)
        bos = tl.load(cu_seqlens + i_n).to(tl.int32)
        eos = tl.load(cu_seqlens + i_n + 1).to(tl.int32)
        T = eos - bos
    else:
        i_tc = i_t
        bos, eos = i_b * T, i_b * T + T
    if i_tc * BT >= T:
        return

    q += (bos * HV + i_hv) * K
    k += (bos * HV + i_hv) * K
    g_out += (bos * HV + i_hv) * K
    beta += bos * HV + i_hv
    q_rstd += bos * HV + i_hv
    k_rstd += bos * HV + i_hv
    Aqk += (bos * HV + i_hv) * BT
    Akk += (bos * HV + i_hv) * BT

    o_r = tl.arange(0, BT)
    o_b = tl.arange(0, BC)
    o_t = i_tc * BT + o_r
    m_r = o_t < T
    o_j = i_tc * BT + i_j * BC + o_b
    m_j = o_j < T
    # chunk-relative columns: Aqk/Akk hold one BT x BT block per token, so the
    # column index never carries the chunk offset (only the row index does)
    m_jc = (i_j * BC + o_b) < BT

    b_beta_j = tl.load(beta + o_j * HV, mask=m_j, other=0.0).to(tl.float32)
    b_beta = tl.load(beta + o_t * HV, mask=m_r, other=0.0).to(tl.float32)
    if APPLY_BETA_SIGMOID:
        b_beta_j = tl.sigmoid(b_beta_j)
        b_beta = tl.sigmoid(b_beta)

    b_rq = tl.load(q_rstd + o_t * HV, mask=m_r, other=0.0)
    b_rk = tl.load(k_rstd + o_t * HV, mask=m_r, other=0.0)
    b_rq_j = tl.load(q_rstd + o_j * HV, mask=m_j, other=0.0)
    b_rk_j = tl.load(k_rstd + o_j * HV, mask=m_j, other=0.0)

    b_Aqk_diag = tl.zeros([BC, BC], dtype=tl.float32)
    b_Akk_diag = tl.zeros([BC, BC], dtype=tl.float32)
    b_Aqk_x = tl.zeros([BT, BC], dtype=tl.float32)
    b_Akk_x = tl.zeros([BT, BC], dtype=tl.float32)

    for i_k in range(tl.cdiv(K, BK)):
        p_gj = tl.make_block_ptr(
            g_out,
            (T, K),
            (HV * K, 1),
            (i_tc * BT + i_j * BC, i_k * BK),
            (BC, BK),
            (1, 0),
        )
        p_qj = tl.make_block_ptr(
            q, (T, K), (HV * K, 1), (i_tc * BT + i_j * BC, i_k * BK), (BC, BK), (1, 0)
        )
        p_kj = tl.make_block_ptr(
            k, (T, K), (HV * K, 1), (i_tc * BT + i_j * BC, i_k * BK), (BC, BK), (1, 0)
        )
        b_gj = tl.load(p_gj, boundary_check=(0, 1)).to(tl.float32)
        b_qj = tl.load(p_qj, boundary_check=(0, 1)).to(tl.float32) * b_rq_j[:, None]
        b_kj = tl.load(p_kj, boundary_check=(0, 1)).to(tl.float32) * b_rk_j[:, None]

        b_dg = b_gj[:, None, :] - b_gj[None, :, :]
        b_w = exp2(tl.minimum(b_dg, 0.0))
        b_Aqk_diag += tl.sum(b_qj[:, None, :] * b_kj[None, :, :] * b_w, axis=2)
        b_Akk_diag += tl.sum(b_kj[:, None, :] * b_kj[None, :, :] * b_w, axis=2)

        b_gn = tl.sum(tl.where(o_b[:, None] == BC - 1, b_gj, 0.0), axis=0)
        p_g = tl.make_block_ptr(
            g_out, (T, K), (HV * K, 1), (i_tc * BT, i_k * BK), (BT, BK), (1, 0)
        )
        p_q = tl.make_block_ptr(
            q, (T, K), (HV * K, 1), (i_tc * BT, i_k * BK), (BT, BK), (1, 0)
        )
        p_k = tl.make_block_ptr(
            k, (T, K), (HV * K, 1), (i_tc * BT, i_k * BK), (BT, BK), (1, 0)
        )
        b_g = tl.load(p_g, boundary_check=(0, 1)).to(tl.float32)
        b_q = tl.load(p_q, boundary_check=(0, 1)).to(tl.float32) * b_rq[:, None]
        b_k = tl.load(p_k, boundary_check=(0, 1)).to(tl.float32) * b_rk[:, None]
        # both exponents are <= 0 for the rows that survive the store mask; the
        # clamp only shrinks rows above the reference, which are masked out
        b_ef = exp2(tl.minimum(b_g - b_gn[None, :], 0.0))
        b_qf = (b_q * b_ef).to(tl.float16)
        b_kf = (b_k * b_ef).to(tl.float16)
        b_gf = (b_kj * exp2(tl.minimum(b_gn[None, :] - b_gj, 0.0))).to(tl.float16)
        b_Aqk_x += tl.dot(b_qf, tl.trans(b_gf))
        b_Akk_x += tl.dot(b_kf, tl.trans(b_gf))

    # diagonal block: rows/cols both inside column block i_j.  The ROW index is
    # absolute (i_tc * BT + ...) because Aqk is indexed by absolute token, but
    # the COLUMN index is chunk-relative (0..BT-1) -- that is the layout the
    # 16-token path writes and the solve kernel reads (`c0 = 0 + o_b`).
    o_d = i_tc * BT + i_j * BC + o_b
    o_c = i_j * BC + o_b
    m_dq = o_b[:, None] >= o_b[None, :]
    m_dk = o_b[:, None] > o_b[None, :]
    b_out_d = tl.where(m_dq, b_Aqk_diag * scale, 0.0)
    b_akk_d = tl.where(m_dk, b_Akk_diag, 0.0) * b_beta_j[:, None]
    tl.store(
        Aqk + o_d[:, None] * (HV * BT) + o_c[None, :],
        b_out_d.to(Aqk.dtype.element_ty),
        mask=m_j[:, None] & m_jc[None, :],
    )
    tl.store(
        Akk + o_d[:, None] * (HV * BT) + o_c[None, :],
        b_akk_d.to(Akk.dtype.element_ty),
        mask=m_j[:, None] & m_jc[None, :],
    )

    # cross blocks: rows in blocks above i_j.  Same addressing rule as the
    # diagonal store above: absolute rows, chunk-relative columns.
    o_x = i_j * BC + o_b
    m_x = ((o_r // BC) > i_j)[:, None] & m_r[:, None] & m_jc[None, :]
    b_out_x = tl.where(m_x, b_Aqk_x * scale, 0.0)
    b_akk_x = tl.where(m_x, b_Akk_x, 0.0) * b_beta[:, None]
    # the store mask has to be m_x itself: widening it to every row would write
    # zeros over the diagonal block that this program just filled in
    tl.store(
        Aqk + o_t[:, None] * (HV * BT) + o_x[None, :],
        b_out_x.to(Aqk.dtype.element_ty),
        mask=m_x,
    )
    tl.store(
        Akk + o_t[:, None] * (HV * BT) + o_x[None, :],
        b_akk_x.to(Akk.dtype.element_ty),
        mask=m_x,
    )


@triton.jit(do_not_specialize=["T"])
def _kda_intra64_solve_w_kernel(
    q,
    k,
    v,
    g_out,
    beta,
    q_rstd,
    k_rstd,
    Akk,
    w,
    u,
    qg,
    kg,
    cu_seqlens,
    chunk_indices,
    T,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    APPLY_BETA_SIGMOID: tl.constexpr,
):
    """Block-triangular inverse of (I + Akk), then w/u/qg/kg at 64-token grain."""
    i_t, i_bh = tl.program_id(0), tl.program_id(1)
    i_b, i_hv = i_bh // HV, i_bh % HV
    if IS_VARLEN:
        i_n = tl.load(chunk_indices + i_t * 2).to(tl.int32)
        i_tc = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int32)
        bos = tl.load(cu_seqlens + i_n).to(tl.int32)
        eos = tl.load(cu_seqlens + i_n + 1).to(tl.int32)
        T = eos - bos
    else:
        i_tc = i_t
        bos, eos = i_b * T, i_b * T + T
    if i_tc * BT >= T:
        return

    sK = HV * K
    sV = HV * V
    q += (bos * HV + i_hv) * K
    k += (bos * HV + i_hv) * K
    v += (bos * HV + i_hv) * V
    g_out += (bos * HV + i_hv) * K
    beta += bos * HV + i_hv
    q_rstd += bos * HV + i_hv
    k_rstd += bos * HV + i_hv
    Akk += (bos * HV + i_hv) * BT
    w += (bos * HV + i_hv) * K
    u += (bos * HV + i_hv) * V
    qg += (bos * HV + i_hv) * K
    kg += (bos * HV + i_hv) * K

    o_r = tl.arange(0, BT)
    o_b = tl.arange(0, BC)
    o_t = i_tc * BT + o_r
    m_r = o_t < T

    # ---- load the ten lower blocks of Akk (rows r<i>, cols r<j>), fp16
    r0, r1, r2, r3 = 0, BC, 2 * BC, 3 * BC
    rows0 = i_tc * BT + r0 + o_b
    rows1 = i_tc * BT + r1 + o_b
    rows2 = i_tc * BT + r2 + o_b
    rows3 = i_tc * BT + r3 + o_b

    c0 = r0 + o_b
    c1 = r1 + o_b
    c2 = r2 + o_b
    c3 = r3 + o_b
    L00 = _lda16(Akk, rows0, c0, T, HV, BT)
    L10 = _lda16(Akk, rows1, c0, T, HV, BT)
    L11 = _lda16(Akk, rows1, c1, T, HV, BT)
    L20 = _lda16(Akk, rows2, c0, T, HV, BT)
    L21 = _lda16(Akk, rows2, c1, T, HV, BT)
    L22 = _lda16(Akk, rows2, c2, T, HV, BT)
    L30 = _lda16(Akk, rows3, c0, T, HV, BT)
    L31 = _lda16(Akk, rows3, c1, T, HV, BT)
    L32 = _lda16(Akk, rows3, c2, T, HV, BT)
    L33 = _lda16(Akk, rows3, c3, T, HV, BT)

    X00 = _solve_bc16(L00, BC)
    X11 = _solve_bc16(L11, BC)
    X22 = _solve_bc16(L22, BC)
    X33 = _solve_bc16(L33, BC)
    X10 = -_dot_f16(X11, _dot_f16(L10, X00))
    X21 = -_dot_f16(X22, _dot_f16(L21, X11))
    X20 = -_dot_f16(X22, _dot_f16(L20, X00) + _dot_f16(L21, X10))
    X32 = -_dot_f16(X33, _dot_f16(L32, X22))
    X31 = -_dot_f16(X33, _dot_f16(L31, X11) + _dot_f16(L32, X21))
    X30 = -_dot_f16(X33, _dot_f16(L30, X00) + _dot_f16(L31, X10) + _dot_f16(L32, X20))

    b_beta = tl.load(beta + o_t * HV, mask=m_r, other=0.0).to(tl.float32)
    if APPLY_BETA_SIGMOID:
        b_beta = tl.sigmoid(b_beta)
    b_beta0 = tl.load(beta + rows0 * HV, mask=rows0 < T, other=0.0).to(tl.float32)
    b_beta1 = tl.load(beta + rows1 * HV, mask=rows1 < T, other=0.0).to(tl.float32)
    b_beta2 = tl.load(beta + rows2 * HV, mask=rows2 < T, other=0.0).to(tl.float32)
    b_beta3 = tl.load(beta + rows3 * HV, mask=rows3 < T, other=0.0).to(tl.float32)
    if APPLY_BETA_SIGMOID:
        b_beta0 = tl.sigmoid(b_beta0)
        b_beta1 = tl.sigmoid(b_beta1)
        b_beta2 = tl.sigmoid(b_beta2)
        b_beta3 = tl.sigmoid(b_beta3)

    # ---- w = X @ (beta * k * 2^g) and qg = q * 2^g
    for i_k in range(tl.cdiv(K, BK)):
        o_k = i_k * BK + tl.arange(0, BK)
        g0 = _ld16(g_out, rows0, o_k, sK, K, T)
        g1 = _ld16(g_out, rows1, o_k, sK, K, T)
        g2 = _ld16(g_out, rows2, o_k, sK, K, T)
        g3 = _ld16(g_out, rows3, o_k, sK, K, T)
        k0 = (
            _ld16(k, rows0, o_k, sK, K, T)
            * tl.load(k_rstd + rows0 * HV, mask=rows0 < T, other=0.0)[:, None]
        )
        k1 = (
            _ld16(k, rows1, o_k, sK, K, T)
            * tl.load(k_rstd + rows1 * HV, mask=rows1 < T, other=0.0)[:, None]
        )
        k2 = (
            _ld16(k, rows2, o_k, sK, K, T)
            * tl.load(k_rstd + rows2 * HV, mask=rows2 < T, other=0.0)[:, None]
        )
        k3 = (
            _ld16(k, rows3, o_k, sK, K, T)
            * tl.load(k_rstd + rows3 * HV, mask=rows3 < T, other=0.0)[:, None]
        )
        kb0 = (k0 * b_beta0[:, None] * exp2(g0)).to(tl.float16)
        kb1 = (k1 * b_beta1[:, None] * exp2(g1)).to(tl.float16)
        kb2 = (k2 * b_beta2[:, None] * exp2(g2)).to(tl.float16)
        kb3 = (k3 * b_beta3[:, None] * exp2(g3)).to(tl.float16)

        b_w0 = _dot_f16(X00, kb0)
        b_w1 = _dot_f16(X10, kb0) + _dot_f16(X11, kb1)
        b_w2 = _dot_f16(X20, kb0) + _dot_f16(X21, kb1) + _dot_f16(X22, kb2)
        b_w3 = (
            _dot_f16(X30, kb0)
            + _dot_f16(X31, kb1)
            + _dot_f16(X32, kb2)
            + _dot_f16(X33, kb3)
        )
        m_k = o_k < K
        tl.store(
            w + rows0[:, None] * sK + o_k[None, :],
            b_w0.to(w.dtype.element_ty),
            mask=(rows0[:, None] < T) & m_k[None, :],
        )
        tl.store(
            w + rows1[:, None] * sK + o_k[None, :],
            b_w1.to(w.dtype.element_ty),
            mask=(rows1[:, None] < T) & m_k[None, :],
        )
        tl.store(
            w + rows2[:, None] * sK + o_k[None, :],
            b_w2.to(w.dtype.element_ty),
            mask=(rows2[:, None] < T) & m_k[None, :],
        )
        tl.store(
            w + rows3[:, None] * sK + o_k[None, :],
            b_w3.to(w.dtype.element_ty),
            mask=(rows3[:, None] < T) & m_k[None, :],
        )

        b_q = (
            _ld16(q, o_t, o_k, sK, K, T)
            * tl.load(q_rstd + o_t * HV, mask=m_r, other=0.0)[:, None]
        )
        b_g = _ld16(g_out, o_t, o_k, sK, K, T)
        tl.store(
            qg + o_t[:, None] * sK + o_k[None, :],
            (b_q * exp2(b_g)).to(qg.dtype.element_ty),
            mask=m_r[:, None] & m_k[None, :],
        )

        last_idx = tl.minimum(i_tc * BT + BT, T) - 1
        b_gn = tl.load(g_out + last_idx * sK + o_k, mask=m_k, other=0.0).to(tl.float32)
        b_k = (
            _ld16(k, o_t, o_k, sK, K, T)
            * tl.load(k_rstd + o_t * HV, mask=m_r, other=0.0)[:, None]
        )
        b_kg_val = b_k * tl.where(m_r[:, None], exp2(b_gn[None, :] - b_g), 0.0)
        tl.store(
            kg + o_t[:, None] * sK + o_k[None, :],
            b_kg_val.to(kg.dtype.element_ty),
            mask=m_r[:, None] & m_k[None, :],
        )

    # ---- u = X @ (beta * v)
    for i_v in range(tl.cdiv(V, BV)):
        o_v = i_v * BV + tl.arange(0, BV)
        m_v = o_v < V
        v0 = _ld16(v, rows0, o_v, sV, V, T)
        v1 = _ld16(v, rows1, o_v, sV, V, T)
        v2 = _ld16(v, rows2, o_v, sV, V, T)
        v3 = _ld16(v, rows3, o_v, sV, V, T)
        vb0 = (v0 * b_beta0[:, None]).to(tl.float16)
        vb1 = (v1 * b_beta1[:, None]).to(tl.float16)
        vb2 = (v2 * b_beta2[:, None]).to(tl.float16)
        vb3 = (v3 * b_beta3[:, None]).to(tl.float16)
        b_u0 = _dot_f16(X00, vb0)
        b_u1 = _dot_f16(X10, vb0) + _dot_f16(X11, vb1)
        b_u2 = _dot_f16(X20, vb0) + _dot_f16(X21, vb1) + _dot_f16(X22, vb2)
        b_u3 = (
            _dot_f16(X30, vb0)
            + _dot_f16(X31, vb1)
            + _dot_f16(X32, vb2)
            + _dot_f16(X33, vb3)
        )
        tl.store(
            u + rows0[:, None] * sV + o_v[None, :],
            b_u0.to(u.dtype.element_ty),
            mask=(rows0[:, None] < T) & m_v[None, :],
        )
        tl.store(
            u + rows1[:, None] * sV + o_v[None, :],
            b_u1.to(u.dtype.element_ty),
            mask=(rows1[:, None] < T) & m_v[None, :],
        )
        tl.store(
            u + rows2[:, None] * sV + o_v[None, :],
            b_u2.to(u.dtype.element_ty),
            mask=(rows2[:, None] < T) & m_v[None, :],
        )
        tl.store(
            u + rows3[:, None] * sV + o_v[None, :],
            b_u3.to(u.dtype.element_ty),
            mask=(rows3[:, None] < T) & m_v[None, :],
        )


def _kda_fwd_intra64_triton(
    q,
    k,
    v,
    g,
    beta,
    scale,
    cu_seqlens=None,
    chunk_indices=None,
    lower_bound=None,
    A_log=None,
    dt_bias=None,
    apply_beta_sigmoid=True,
    cumulative_g=False,
):
    """64-token intra path: same contract as ``_kda_fwd_intra_triton``."""
    B, T_len, H, K = q.shape
    HV = g.shape[2]
    V = v.shape[-1]
    BT = 64
    BC = _KDA_BC
    dev = q.device

    NT = triton.cdiv(T_len, BT) if cu_seqlens is None else len(chunk_indices)
    grid = (NT, B * HV)

    g_out = torch.empty(B, T_len, HV, K, device=dev, dtype=torch.float32)
    q_rstd = torch.empty(B, T_len, HV, device=dev, dtype=torch.float32)
    k_rstd = torch.empty(B, T_len, HV, device=dev, dtype=torch.float32)
    w = torch.empty(B, T_len, HV, K, device=dev, dtype=q.dtype)
    u = torch.empty(B, T_len, HV, V, device=dev, dtype=q.dtype)
    qg = torch.empty(B, T_len, HV, K, device=dev, dtype=q.dtype)
    kg = torch.empty(B, T_len, HV, K, device=dev, dtype=q.dtype)
    # the 64x64 blocks are written block-wise, so the upper triangle has to be
    # zeroed up front; the 16-token kernel writes the whole tile instead
    Aqk = torch.zeros(B, T_len, HV, BT, device=dev, dtype=q.dtype)
    Akk = torch.zeros(B, T_len, HV, BT, device=dev, dtype=q.dtype)

    BK = 64 if K % 64 == 0 else (32 if K % 32 == 0 else 16)

    _kda_gate64_kernel[grid](
        g,
        g_out,
        q,
        k,
        q_rstd,
        k_rstd,
        A_log,
        dt_bias,
        lower_bound,
        cu_seqlens,
        chunk_indices,
        T_len,
        HV=HV,
        K=K,
        BT=BT,
        BK=BK,
        IS_VARLEN=cu_seqlens is not None,
        USE_GATE_IN_KERNEL=A_log is not None,
        USE_LOWER_BOUND=lower_bound is not None,
        HAS_DT_BIAS=dt_bias is not None,
        CUMULATIVE_G=cumulative_g,
        USE_QK_L2NORM=True,
        REBASE_HALF=False,
        g_scale=RCP_LN2,
        l2norm_eps=1e-6,
        num_warps=4,
    )

    _kda_intra64_a_kernel[(BT // BC, NT, B * HV)](
        q,
        k,
        g_out,
        beta,
        q_rstd,
        k_rstd,
        Aqk,
        Akk,
        scale,
        cu_seqlens,
        chunk_indices,
        T_len,
        HV=HV,
        K=K,
        BT=BT,
        BC=BC,
        BK=32 if K % 32 == 0 else 16,
        IS_VARLEN=cu_seqlens is not None,
        APPLY_BETA_SIGMOID=apply_beta_sigmoid,
        num_warps=4,
    )

    _kda_intra64_solve_w_kernel[grid](
        q,
        k,
        v,
        g_out,
        beta,
        q_rstd,
        k_rstd,
        Akk,
        w,
        u,
        qg,
        kg,
        cu_seqlens,
        chunk_indices,
        T_len,
        HV=HV,
        K=K,
        V=V,
        BT=BT,
        BC=BC,
        BK=64 if K % 64 == 0 else (32 if K % 32 == 0 else 16),
        BV=64 if V % 64 == 0 else (32 if V % 32 == 0 else 16),
        IS_VARLEN=cu_seqlens is not None,
        APPLY_BETA_SIGMOID=apply_beta_sigmoid,
        num_warps=4,
    )
    return w, u, qg, kg, Aqk, Akk, g_out


# =============================================================================
# 32-token chunks (FG_KDA_BT32, on by default for the shapes that gain)
#
# BT=16 keeps the intra pass cheap but makes the state pass a T/16-step serial
# scan over a grid of only cdiv(V, BV) * B * HV programs -- 64 of them at H=8,
# which is where every H=8 row loses to vLLM's 64-token chunks.  BT=64 halves
# the steps but needs 10 of the 16 sub-blocks in the intra pass (2.5x the MACs)
# and measured 0.20-0.98x on H100 and 0.43x on MUSA.  BT=32 is the middle
# point: 3 of the 4 sub-blocks and half the state steps.
#
#     A = [[A00, 0], [A10, A11]],   X = (I + A)^-1 = [[X00, 0], [X10, X11]]
#     X00 = (I + A00)^-1, X11 = (I + A11)^-1, X10 = -X11 A10 X00
#
# FlagGems vs vLLM 0.32 forward on the Hygon BW1000, ms (bf16 unless noted):
#     8192x8x128   2.456 -> 1.693 (1.45x)   fp16 2.333 -> 1.611 (1.45x)
#     8192x8x64    1.821 -> 1.106 (1.65x)   fp16 1.761 -> 1.082 (1.63x)
#     1024x32x64   0.666 -> 0.388 (1.72x)   fp16 0.656 -> 0.398 (1.65x)
#     2048x8x128   0.917 -> 0.450 (2.04x)
#     2040x8x128   0.939 -> 0.463 (2.03x)
#     8192x32x64   2.785 -> 2.323 (1.20x)
#     8192x32x128  4.587 -> 5.125 (0.90x)   <- the state grid is already full
# hence the rule in _kda_pick_chunk_size: keep 16 once B*HV > 8 and V > 64.
# Accuracy against the 16-token path: max|do| 3.1e-05 .. 9.8e-04 and
# max|dht| 1.7e-03 .. 2.9e-03, i.e. 20-600x inside the harness atol of 2e-2.
# =============================================================================

_KDA_BT32_MODE = os.environ.get("FG_KDA_BT32", "1").strip().lower()
_KDA_BT32_ENABLED = _KDA_BT32_MODE not in ("0", "false", "no", "off")
_KDA_BT32_FORCE = _KDA_BT32_MODE in ("force", "always")

# Backends that route the generic fused entry want the 32-token chunk only while
# the extra intra sub-block is amortised by the halved serial chain.  On the
# Hygon part the fused rows at T=4096/2048 measure 0.5736/0.5572 ms on 16-token
# chunks against 0.7583/0.7623 ms on 32 (BW1000, 2026-12-13), so the fused entry
# caps the upgrade below this length; the plain forward keeps the wide chunk.
_FUSED_BT32_HCU_CAP = 8192
_FUSED_BT32_ACTIVE = [0]


def _kda_pick_chunk_size(
    q,
    v,
    g,
    chunk_size,
    cumulative_g=False,
    *,
    lower_bound=None,
    A_log=None,
    span_pt=None,
):
    """Chunk size the intra and the h/o passes both run at, plus the measured span.

    ``FG_KDA_BT32``: ``0`` disables the 32-token path, ``force``/``always`` uses
    it for every shape that fits, the default ``1`` applies the rule below.

    The second return value is the per-token gate bound when this call had to
    read it (``None`` when ``lower_bound`` gave it for free); the caller hands it
    to the 16-token path so the reduction happens once instead of twice.

    ``span_pt`` lets a backend that already knows the bound hand it in: reading
    the gate range costs a device-to-host copy on every call, which dominated
    the Hygon timings once the caller stopped passing it.
    """
    if not _KDA_BT32_ENABLED or chunk_size != 16:
        return chunk_size, None
    T = q.shape[1]
    if _FUSED_BT32_ACTIVE[0] and _is_hcu_device() and T < _FUSED_BT32_ACTIVE[0]:
        return chunk_size, None
    if T < 32 or T % 32:
        # a 32-token chunk would leave a partial tail, and the state pass needs
        # T % chunk_size == 0 to fold the final state back
        return chunk_size, None
    if _is_maca_device():
        # MetaX C550 has 64 KB of shared memory: the 32-token intra tiles need
        # 106 KB at K=128 (OutOfResources), and even K=V=64 lands at 0.81x
        # forward / 0.78x cumulative_g against 0.98x / 0.95x on 16 tokens.
        return chunk_size, None
    if T < 1024:
        # At 32 tokens the state pass is T/32 steps long, so below ~32 steps it
        # is launch-bound and halving the step count buys nothing, while the
        # intra pass pays 1.5x for the third sub-block.  Measured on the MUSA
        # box (H=8, K=V=64): T=64 1.15x forward / 1.02x cumulative_g against
        # 1.54x / 1.51x on 16 tokens, T=384 1.08x / 0.82x against 1.34x /
        # 1.04x; the T=8192 shapes win on every part that was measured.
        return chunk_size, None
    # The 32-token path is factorised only, and every factor it exponentiates
    # spans at most one *16-token sub-block*: the two diagonal blocks use their
    # own first row as the reference (`_kda_intra32_a_diag_kernel`) and the
    # (1,0) block uses the last row of the column block as the mid reference,
    # which keeps both of its factors <= 1 (`_kda_intra32_a_cross_kernel`).  So
    # the bound is the same one the 16-token factorised path already lives with
    # - 16 tokens, i.e. 115.4 log2 at lower_bound=-5 - and not 230 log2 over a
    # full 32-token chunk.  Passing 16 here is what lets a deep safe gate on a
    # `B*HV <= 8` shape use the 32-token scan at all.
    if span_pt is None and A_log is None:
        if lower_bound is not None:
            # The caller pinned every per-token step at |lower_bound| (natural
            # log), so a 16-token sub-block spans at most 16 * |lower_bound| --
            # the same bound _intra_span_is_bounded derives on the activate
            # path.  Reading it off the data instead costs two launches plus a
            # device sync on every call, for a number the caller already knows.
            span_pt = abs(float(lower_bound))
        elif _is_npu_device():
            # Those two launches abort the process on the Ascend stack when the
            # fused entry asks (910B4, B=1 T=8192 H=8 K=V=64 fp16, 2026-12-11:
            # "Fatal Python error: Aborted" inside the partial kernel's launch,
            # stack _gate_range -> _kda_pick_chunk_size -> chunk_kda_fwd_infer,
            # while the same shapes pass with the 32-token path off, and the
            # T=32768 case hangs in the same place).  The chunk size is a
            # performance choice, so keep the caller's instead of probing a
            # backend that faults on the probe.
            return chunk_size, None
        else:
            lo, hi = _gate_range(g)
            span_pt = (hi - lo) if cumulative_g else max(-lo, hi)
    if not _intra_span_is_bounded(
        g,
        lower_bound,
        16,
        activate=A_log is not None,
        cumulative=cumulative_g,
        span_pt=span_pt,
    ):
        return chunk_size, span_pt
    if not _KDA_BT32_FORCE and q.shape[0] * v.shape[2] > 8:
        # The state pass has one program per (v tile, head*batch): at BV=16 and
        # V=128 that is 8 x (B*HV) programs over 80 SMs, so B*HV <= 8 leaves it
        # under-filled and halving the serial step count pays 1.3-1.4x.  Once
        # B*HV > 8 the grid is full and the wider step only costs registers, so
        # a wide V stays on 16 tokens.
        #
        # A 64-wide V is the exception when the sequence is long enough to make
        # the state pass the bottleneck: measured on the Hygon part at
        # T=8192, H=32, K=V=64 the forward went 0.996x -> 1.014x and
        # cumulative_g 0.883x -> 0.983x (fp16) / 0.973x -> 1.074x and
        # 0.905x -> 0.976x (bf16), T=2048 also gains, while T=1024 loses
        # (1.314x -> 1.147x) because there the serial chain is only 32 steps
        # long and the extra intra sub-block is not amortised.  So the wide
        # grid case is allowed once T >= 2048.
        #
        # Ascend is a further exception, because there the pass is load-bound
        # rather than register-bound: the eleven fp16 K=V=64 rows went from
        # 0.87-0.90x at 16 tokens to 1.04-1.14x at 32 on the 910B4
        # (2026-11-28, all four T=1024/2048/8192 x H=32/64 shapes, checks
        # unchanged).  bf16 stays on 16 - on that stack the 32-token bf16
        # kernels trip an AICore timeout - and so does V>64, whose 32-token
        # kernel is not measured either.
        #
        # The npu limits apply to every grid size, not only to the full ones
        # below: a (8192, 8, 128, 128) fp16 call at B*HV=8 took 144 s in the
        # 32-token path (AICore timeout territory) where 16 tokens measured
        # 16.9 ms, so the V>64/bf16 rejection must not depend on B*HV > 8.
        is_npu = q.device.type == "npu"
        if is_npu and not (q.dtype == torch.float16 and v.shape[3] <= 64):
            return chunk_size, span_pt
        if not _KDA_BT32_FORCE and q.shape[0] * v.shape[2] > 8:
            if _is_nvidia_device() or not (v.shape[3] <= 64 and T >= 2048):
                # NVIDIA parts keep the 16-token path once the grid is full: on
                # the H100 the same shapes lost 8-13% with the wider step
                # (1/8192/32/64: forward 1.338x -> 1.164x, cumulative_g 1.202x
                # -> 1.017x, fused_gate 1.327x -> 1.159x), while the HCU and the
                # PPU gain 1-2% there (Hygon 0.996x -> 1.014x / 0.883x ->
                # 0.983x).
                return chunk_size, span_pt
    return 32, span_pt


@triton.jit(do_not_specialize=["T"])
def _kda_intra32_a_diag_kernel(
    q,
    k,
    g_out,
    beta,
    q_rstd,
    k_rstd,
    Aqk,
    Akk,
    scale,
    cu_seqlens,
    chunk_indices,
    T,
    HV: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
    BK: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    APPLY_BETA_SIGMOID: tl.constexpr,
):
    """One diagonal 16x16 block of the 32x32 A tile per program.

    The block is factorised around its own first row: a[0][j] is zero because a
    token never decays against itself at distance 0, so exp2(g_i - g_0) and
    exp2(g_0 - g_j) stay inside range for any gate depth.
    """
    i_j = tl.program_id(0)
    i_t, i_bh = tl.program_id(1), tl.program_id(2)
    i_b, i_hv = i_bh // HV, i_bh % HV
    if IS_VARLEN:
        i_n = tl.load(chunk_indices + i_t * 2).to(tl.int32)
        i_tc = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int32)
        bos = tl.load(cu_seqlens + i_n).to(tl.int32)
        eos = tl.load(cu_seqlens + i_n + 1).to(tl.int32)
        T = eos - bos
    else:
        i_tc = i_t
        bos, eos = i_b * T, i_b * T + T
    if i_tc * BT >= T:
        return

    q += (bos * HV + i_hv) * K
    k += (bos * HV + i_hv) * K
    g_out += (bos * HV + i_hv) * K
    beta += bos * HV + i_hv
    q_rstd += bos * HV + i_hv
    k_rstd += bos * HV + i_hv
    Aqk += (bos * HV + i_hv) * BT
    Akk += (bos * HV + i_hv) * BT

    o_b = tl.arange(0, BC)
    o_r = i_tc * BT + i_j * BC + o_b
    m_r = o_r < T
    o_c = i_j * BC + o_b

    b_beta = tl.load(beta + o_r * HV, mask=m_r, other=0.0).to(tl.float32)
    if APPLY_BETA_SIGMOID:
        b_beta = tl.sigmoid(b_beta)
    b_rq = tl.load(q_rstd + o_r * HV, mask=m_r, other=0.0)
    b_rk = tl.load(k_rstd + o_r * HV, mask=m_r, other=0.0)

    b_aq = tl.zeros([BC, BC], dtype=tl.float32)
    b_ak = tl.zeros([BC, BC], dtype=tl.float32)

    for i_k in range(tl.cdiv(K, BK)):
        p_g = tl.make_block_ptr(
            g_out,
            (T, K),
            (HV * K, 1),
            (i_tc * BT + i_j * BC, i_k * BK),
            (BC, BK),
            (1, 0),
        )
        p_q = tl.make_block_ptr(
            q,
            (T, K),
            (HV * K, 1),
            (i_tc * BT + i_j * BC, i_k * BK),
            (BC, BK),
            (1, 0),
        )
        p_k = tl.make_block_ptr(
            k,
            (T, K),
            (HV * K, 1),
            (i_tc * BT + i_j * BC, i_k * BK),
            (BC, BK),
            (1, 0),
        )
        b_g = tl.load(p_g, boundary_check=(0, 1))
        b_q = tl.load(p_q, boundary_check=(0, 1)).to(tl.float32) * b_rq[:, None]
        b_k = tl.load(p_k, boundary_check=(0, 1)).to(tl.float32) * b_rk[:, None]
        b_g0 = tl.sum(tl.where(o_b[:, None] == 0, b_g, 0.0), axis=0)
        b_gq = tl.exp2(tl.minimum(b_g - b_g0[None, :], 0.0))
        b_gk = tl.exp2(b_g0[None, :] - b_g)
        # f32 operands: the column factor grows like 2^(block span) and the
        # host only guarantees the 32-token span fits f32 (see
        # _kda_pick_chunk_size), not f16
        b_aq += tl.dot(b_q * b_gq, tl.trans(b_k * b_gk), out_dtype=tl.float32)
        b_ak += tl.dot(b_k * b_gq, tl.trans(b_k * b_gk), out_dtype=tl.float32)

    m_s = m_r[:, None]
    b_mq = o_b[:, None] >= o_b[None, :]
    b_mk = o_b[:, None] > o_b[None, :]
    tl.store(
        Aqk + o_r[:, None] * (HV * BT) + o_c[None, :],
        tl.where(b_mq, b_aq * scale, 0.0).to(Aqk.dtype.element_ty),
        mask=m_s,
    )
    tl.store(
        Akk + o_r[:, None] * (HV * BT) + o_c[None, :],
        (tl.where(b_mk, b_ak, 0.0) * b_beta[:, None]).to(Akk.dtype.element_ty),
        mask=m_s,
    )


@triton.jit(do_not_specialize=["T"])
def _kda_intra32_a_cross_kernel(
    q,
    k,
    g_out,
    beta,
    q_rstd,
    k_rstd,
    Aqk,
    Akk,
    scale,
    cu_seqlens,
    chunk_indices,
    T,
    HV: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
    BK: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    APPLY_BETA_SIGMOID: tl.constexpr,
):
    """The off-diagonal block (rows 16..31, cols 0..15), plus the zero block.

    The reference rows sit inside the chunk, so a mid-reference factorisation is
    exact here: exp2(g_i - g_n) * exp2(g_n - g_j) = exp2(g_i - g_j) for the last
    row g_n of the *column* block, and both factors are bounded by the block's
    own decay.  Writing the (0, 1) block as zeros lets the caller skip the
    memset of Aqk/Akk.
    """
    i_t, i_bh = tl.program_id(0), tl.program_id(1)
    i_b, i_hv = i_bh // HV, i_bh % HV
    if IS_VARLEN:
        i_n = tl.load(chunk_indices + i_t * 2).to(tl.int32)
        i_tc = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int32)
        bos = tl.load(cu_seqlens + i_n).to(tl.int32)
        eos = tl.load(cu_seqlens + i_n + 1).to(tl.int32)
        T = eos - bos
    else:
        i_tc = i_t
        bos, eos = i_b * T, i_b * T + T
    if i_tc * BT >= T:
        return

    q += (bos * HV + i_hv) * K
    k += (bos * HV + i_hv) * K
    g_out += (bos * HV + i_hv) * K
    beta += bos * HV + i_hv
    q_rstd += bos * HV + i_hv
    k_rstd += bos * HV + i_hv
    Aqk += (bos * HV + i_hv) * BT
    Akk += (bos * HV + i_hv) * BT

    o_b = tl.arange(0, BC)
    o_r = i_tc * BT + BC + o_b  # rows of block 1
    o_j = i_tc * BT + o_b  # rows of block 0 (reference rows)
    m_r = o_r < T
    m_j = o_j < T
    o_c = o_b  # chunk-relative columns of block 0

    b_beta = tl.load(beta + o_r * HV, mask=m_r, other=0.0).to(tl.float32)
    if APPLY_BETA_SIGMOID:
        b_beta = tl.sigmoid(b_beta)
    b_rq = tl.load(q_rstd + o_r * HV, mask=m_r, other=0.0)
    b_rk = tl.load(k_rstd + o_r * HV, mask=m_r, other=0.0)
    b_rj = tl.load(k_rstd + o_j * HV, mask=m_j, other=0.0)

    b_aq = tl.zeros([BC, BC], dtype=tl.float32)
    b_ak = tl.zeros([BC, BC], dtype=tl.float32)

    for i_k in range(tl.cdiv(K, BK)):
        p_gr = tl.make_block_ptr(
            g_out, (T, K), (HV * K, 1), (i_tc * BT + BC, i_k * BK), (BC, BK), (1, 0)
        )
        p_gc = tl.make_block_ptr(
            g_out, (T, K), (HV * K, 1), (i_tc * BT, i_k * BK), (BC, BK), (1, 0)
        )
        p_kc = tl.make_block_ptr(
            k, (T, K), (HV * K, 1), (i_tc * BT, i_k * BK), (BC, BK), (1, 0)
        )
        p_qr = tl.make_block_ptr(
            q, (T, K), (HV * K, 1), (i_tc * BT + BC, i_k * BK), (BC, BK), (1, 0)
        )
        p_kr = tl.make_block_ptr(
            k, (T, K), (HV * K, 1), (i_tc * BT + BC, i_k * BK), (BC, BK), (1, 0)
        )
        b_gr = tl.load(p_gr, boundary_check=(0, 1))
        b_gc = tl.load(p_gc, boundary_check=(0, 1))
        b_kc = tl.load(p_kc, boundary_check=(0, 1)).to(tl.float32) * b_rj[:, None]
        b_qr = tl.load(p_qr, boundary_check=(0, 1)).to(tl.float32) * b_rq[:, None]
        b_kr = tl.load(p_kr, boundary_check=(0, 1)).to(tl.float32) * b_rk[:, None]
        b_gn = tl.sum(tl.where(o_b[:, None] == BC - 1, b_gc, 0.0), axis=0)
        b_ef = tl.exp2(tl.minimum(b_gr - b_gn[None, :], 0.0))
        b_gf = (b_kc * tl.exp2(tl.minimum(b_gn[None, :] - b_gc, 0.0))).to(tl.float16)
        b_qf = (b_qr * b_ef).to(tl.float16)
        b_kf = (b_kr * b_ef).to(tl.float16)
        b_aq += tl.dot(b_qf, tl.trans(b_gf), out_dtype=tl.float32)
        b_ak += tl.dot(b_kf, tl.trans(b_gf), out_dtype=tl.float32)

    tl.store(
        Aqk + o_r[:, None] * (HV * BT) + o_c[None, :],
        (b_aq * scale).to(Aqk.dtype.element_ty),
        mask=m_r[:, None],
    )
    tl.store(
        Akk + o_r[:, None] * (HV * BT) + o_c[None, :],
        (b_ak * b_beta[:, None]).to(Akk.dtype.element_ty),
        mask=m_r[:, None],
    )

    # the (0, 1) block is never accumulated: write the zeros explicitly so Aqk
    # and Akk can be allocated with torch.empty
    o_r0 = i_tc * BT + o_b
    m_r0 = o_r0 < T
    b_zero = tl.zeros([BC, BC], dtype=tl.float32).to(Aqk.dtype.element_ty)
    tl.store(
        Aqk + o_r0[:, None] * (HV * BT) + (BC + o_b)[None, :],
        b_zero,
        mask=m_r0[:, None],
    )
    tl.store(
        Akk + o_r0[:, None] * (HV * BT) + (BC + o_b)[None, :],
        b_zero,
        mask=m_r0[:, None],
    )


@triton.jit(do_not_specialize=["T"])
def _kda_intra32_solve_w_kernel(
    q,
    k,
    v,
    g_out,
    beta,
    q_rstd,
    k_rstd,
    Akk,
    w,
    u,
    qg,
    kg,
    cu_seqlens,
    chunk_indices,
    T,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    APPLY_BETA_SIGMOID: tl.constexpr,
):
    """2x2 block-triangular inverse of (I + Akk), then w/u/qg/kg at 32 grain."""
    i_t, i_bh = tl.program_id(0), tl.program_id(1)
    i_b, i_hv = i_bh // HV, i_bh % HV
    if IS_VARLEN:
        i_n = tl.load(chunk_indices + i_t * 2).to(tl.int32)
        i_tc = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int32)
        bos = tl.load(cu_seqlens + i_n).to(tl.int32)
        eos = tl.load(cu_seqlens + i_n + 1).to(tl.int32)
        T = eos - bos
    else:
        i_tc = i_t
        bos, eos = i_b * T, i_b * T + T
    if i_tc * BT >= T:
        return

    sK = HV * K
    sV = HV * V
    q += (bos * HV + i_hv) * K
    k += (bos * HV + i_hv) * K
    v += (bos * HV + i_hv) * V
    g_out += (bos * HV + i_hv) * K
    beta += bos * HV + i_hv
    q_rstd += bos * HV + i_hv
    k_rstd += bos * HV + i_hv
    Akk += (bos * HV + i_hv) * BT
    w += (bos * HV + i_hv) * K
    u += (bos * HV + i_hv) * V
    qg += (bos * HV + i_hv) * K
    kg += (bos * HV + i_hv) * K

    o_r = tl.arange(0, BT)
    o_b = tl.arange(0, BC)
    o_t = i_tc * BT + o_r
    m_r = o_t < T

    rows0 = i_tc * BT + o_b
    rows1 = i_tc * BT + BC + o_b
    c0 = o_b
    c1 = BC + o_b
    m0 = rows0 < T
    m1 = rows1 < T

    L00 = _lda16(Akk, rows0, c0, T, HV, BT)
    L10 = _lda16(Akk, rows1, c0, T, HV, BT)
    L11 = _lda16(Akk, rows1, c1, T, HV, BT)
    X00 = _solve_bc16(L00, BC)
    X11 = _solve_bc16(L11, BC)
    X10 = -_dot_f16(X11, _dot_f16(L10, X00))
    # f32 r-ops: 2^g decays over the whole chunk, which f16 does not hold for a
    # deep gate, and the 16-token path dots in f32 for the same reason
    X00f = X00.to(tl.float32)
    X11f = X11.to(tl.float32)
    X10f = X10.to(tl.float32)

    b_beta = tl.load(beta + o_t * HV, mask=m_r, other=0.0).to(tl.float32)
    b_beta0 = tl.load(beta + rows0 * HV, mask=m0, other=0.0).to(tl.float32)
    b_beta1 = tl.load(beta + rows1 * HV, mask=m1, other=0.0).to(tl.float32)
    if APPLY_BETA_SIGMOID:
        b_beta = tl.sigmoid(b_beta)
        b_beta0 = tl.sigmoid(b_beta0)
        b_beta1 = tl.sigmoid(b_beta1)

    # ---- w = X @ (beta * k * 2^g), qg = q * 2^g, kg = k * 2^(g_last - g)
    for i_k in range(tl.cdiv(K, BK)):
        o_k = i_k * BK + tl.arange(0, BK)
        m_k = o_k < K
        g0 = _ld16(g_out, rows0, o_k, sK, K, T)
        g1 = _ld16(g_out, rows1, o_k, sK, K, T)
        k0 = (
            _ld16(k, rows0, o_k, sK, K, T)
            * tl.load(k_rstd + rows0 * HV, mask=m0, other=0.0)[:, None]
        )
        k1 = (
            _ld16(k, rows1, o_k, sK, K, T)
            * tl.load(k_rstd + rows1 * HV, mask=m1, other=0.0)[:, None]
        )
        kb0 = k0 * b_beta0[:, None] * exp2(g0)
        kb1 = k1 * b_beta1[:, None] * exp2(g1)
        b_w0 = tl.dot(X00f, kb0, out_dtype=tl.float32)
        b_w1 = tl.dot(X10f, kb0, out_dtype=tl.float32) + tl.dot(
            X11f, kb1, out_dtype=tl.float32
        )
        tl.store(
            w + rows0[:, None] * sK + o_k[None, :],
            b_w0.to(w.dtype.element_ty),
            mask=m0[:, None] & m_k[None, :],
        )
        tl.store(
            w + rows1[:, None] * sK + o_k[None, :],
            b_w1.to(w.dtype.element_ty),
            mask=m1[:, None] & m_k[None, :],
        )

        b_q = (
            _ld16(q, o_t, o_k, sK, K, T)
            * tl.load(q_rstd + o_t * HV, mask=m_r, other=0.0)[:, None]
        )
        b_g = _ld16(g_out, o_t, o_k, sK, K, T)
        tl.store(
            qg + o_t[:, None] * sK + o_k[None, :],
            (b_q * exp2(b_g)).to(qg.dtype.element_ty),
            mask=m_r[:, None] & m_k[None, :],
        )

        last_idx = tl.minimum(i_tc * BT + BT, T) - 1
        b_gn = tl.load(g_out + last_idx * sK + o_k, mask=m_k, other=0.0).to(tl.float32)
        b_k = (
            _ld16(k, o_t, o_k, sK, K, T)
            * tl.load(k_rstd + o_t * HV, mask=m_r, other=0.0)[:, None]
        )
        b_kg_val = b_k * tl.where(m_r[:, None], exp2(b_gn[None, :] - b_g), 0.0)
        tl.store(
            kg + o_t[:, None] * sK + o_k[None, :],
            b_kg_val.to(kg.dtype.element_ty),
            mask=m_r[:, None] & m_k[None, :],
        )

    # ---- u = X @ (beta * v)
    for i_v in range(tl.cdiv(V, BV)):
        o_v = i_v * BV + tl.arange(0, BV)
        m_v = o_v < V
        v0 = _ld16(v, rows0, o_v, sV, V, T)
        v1 = _ld16(v, rows1, o_v, sV, V, T)
        vb0 = v0 * b_beta0[:, None]
        vb1 = v1 * b_beta1[:, None]
        b_u0 = tl.dot(X00f, vb0, out_dtype=tl.float32)
        b_u1 = tl.dot(X10f, vb0, out_dtype=tl.float32) + tl.dot(
            X11f, vb1, out_dtype=tl.float32
        )
        tl.store(
            u + rows0[:, None] * sV + o_v[None, :],
            b_u0.to(u.dtype.element_ty),
            mask=m0[:, None] & m_v[None, :],
        )
        tl.store(
            u + rows1[:, None] * sV + o_v[None, :],
            b_u1.to(u.dtype.element_ty),
            mask=m1[:, None] & m_v[None, :],
        )


def _kda_fwd_intra32_triton(
    q,
    k,
    v,
    g,
    beta,
    scale,
    cu_seqlens=None,
    chunk_indices=None,
    lower_bound=None,
    A_log=None,
    dt_bias=None,
    use_qk_l2norm=True,
    apply_beta_sigmoid=True,
    cumulative_g=False,
    rebase_g=False,
):
    """32-token intra path: same contract as ``_kda_fwd_intra_triton``.

    ``rebase_g`` re-bases a caller-cumsummed ``g`` from 16 to 32 grain, which is
    what lets the cumulative-g entry keep ``chunk_size=16`` semantics while the
    kernels run at 32.
    """
    B, T_len, H, K = q.shape
    HV = g.shape[2]
    V = v.shape[-1]
    BT = 32
    BC = _KDA_BC
    dev = q.device

    NT = triton.cdiv(T_len, BT) if cu_seqlens is None else len(chunk_indices)
    grid = (NT, B * HV)

    g_out = torch.empty(B, T_len, HV, K, device=dev, dtype=torch.float32)
    q_rstd = torch.empty(B, T_len, HV, device=dev, dtype=torch.float32)
    k_rstd = torch.empty(B, T_len, HV, device=dev, dtype=torch.float32)
    w = torch.empty(B, T_len, HV, K, device=dev, dtype=q.dtype)
    u = torch.empty(B, T_len, HV, V, device=dev, dtype=q.dtype)
    qg = torch.empty(B, T_len, HV, K, device=dev, dtype=q.dtype)
    kg = torch.empty(B, T_len, HV, K, device=dev, dtype=q.dtype)
    # every block of the 32x32 tile is written, the zero block included
    Aqk = torch.empty(B, T_len, HV, BT, device=dev, dtype=q.dtype)
    Akk = torch.empty(B, T_len, HV, BT, device=dev, dtype=q.dtype)

    _kda_gate64_kernel[grid](
        g,
        g_out,
        q,
        k,
        q_rstd,
        k_rstd,
        A_log,
        dt_bias,
        lower_bound,
        cu_seqlens,
        chunk_indices,
        T_len,
        HV=HV,
        K=K,
        BT=BT,
        BK=64 if K % 64 == 0 else (32 if K % 32 == 0 else 16),
        IS_VARLEN=cu_seqlens is not None,
        USE_GATE_IN_KERNEL=A_log is not None,
        USE_LOWER_BOUND=lower_bound is not None,
        HAS_DT_BIAS=dt_bias is not None,
        CUMULATIVE_G=cumulative_g,
        USE_QK_L2NORM=use_qk_l2norm,
        REBASE_HALF=rebase_g,
        g_scale=RCP_LN2,
        l2norm_eps=1e-6,
        num_warps=4,
    )

    BK_A = 32 if K % 32 == 0 else 16
    _kda_intra32_a_diag_kernel[(BT // BC, NT, B * HV)](
        q,
        k,
        g_out,
        beta,
        q_rstd,
        k_rstd,
        Aqk,
        Akk,
        scale,
        cu_seqlens,
        chunk_indices,
        T_len,
        HV=HV,
        K=K,
        BT=BT,
        BC=BC,
        BK=BK_A,
        IS_VARLEN=cu_seqlens is not None,
        APPLY_BETA_SIGMOID=apply_beta_sigmoid,
        **_kda_diag_launch_kwargs(),
    )
    _kda_intra32_a_cross_kernel[grid](
        q,
        k,
        g_out,
        beta,
        q_rstd,
        k_rstd,
        Aqk,
        Akk,
        scale,
        cu_seqlens,
        chunk_indices,
        T_len,
        HV=HV,
        K=K,
        BT=BT,
        BC=BC,
        BK=BK_A,
        IS_VARLEN=cu_seqlens is not None,
        APPLY_BETA_SIGMOID=apply_beta_sigmoid,
        num_warps=4,
    )

    _kda_intra32_solve_w_kernel[grid](
        q,
        k,
        v,
        g_out,
        beta,
        q_rstd,
        k_rstd,
        Akk,
        w,
        u,
        qg,
        kg,
        cu_seqlens,
        chunk_indices,
        T_len,
        HV=HV,
        K=K,
        V=V,
        BT=BT,
        BC=BC,
        BK=64 if K % 64 == 0 else (32 if K % 32 == 0 else 16),
        BV=64 if V % 64 == 0 else (32 if V % 32 == 0 else 16),
        IS_VARLEN=cu_seqlens is not None,
        APPLY_BETA_SIGMOID=apply_beta_sigmoid,
        num_warps=4,
    )
    return w, u, qg, kg, Aqk, Akk, g_out
