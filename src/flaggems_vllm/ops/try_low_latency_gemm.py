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

"""Low-latency GEMM for small token counts, aligned with vLLM's Kimi-K3 dispatch.

``try_low_latency_gemm(x, weight, residual)`` follows
``vllm.models.kimi_k3.nvidia.low_latency_gemm.try_low_latency_gemm`` (vLLM
0.32.0). It computes ``x @ weight.T (+ residual)`` for the decode projections of
Kimi-K3. It returns ``None`` wherever vLLM 0.32.0 returns ``None`` on the same
device. That is the signal vLLM defines for this function: the caller then
takes its regular linear path. No path falls back to torch.

vLLM selects between two NVIDIA-only kernels with per-GPU measured tables: a
CUDA-core kernel for the smallest token counts and a tensor-core kernel beyond.
``try_low_latency_gemm_kernel`` carries the same two ways of computing, and the
autotuner measures both per ``(N, K, M)``:

* ``SLIM = 1``: a program multiplies and adds on the CUDA cores. A software
  pipeline ``STAGES`` steps deep brings the ``x`` rows and ``BLOCK_N`` weight
  rows of every K step into shared memory, the threads read them from there,
  and the products are summed over K once, after the loop. With few tokens the
  matrix instructions have no work to offer, and many small programs stream
  the weight faster than a grid of ``N / 16`` tiles. The rows of ``x`` are
  taken exactly: a token count that is not a power of two is split into groups
  of 4, 2 and 1 rows, 8 and 16 are split in halves, each group with its own
  load and accumulators, so that no padded row is loaded or computed and no
  group is wider than 4 rows.
* ``SLIM = 0``: a program computes the ``M`` rows of ``BLOCK_N`` output columns,
  walks K in ``BLOCK_K`` steps and accumulates the ``tl.dot`` products in FP32.
  ``M`` is padded to 16 rows, the smallest shape the matrix instructions take,
  which costs nothing extra in memory traffic because the weight is what has
  to be streamed. The padded rows read the last row of ``x`` instead of being
  masked out: a masked load is slower than a plain one, and the padded rows
  are dropped at the store. Two warps per program: on a tile of 16 rows more
  warps only repeat the same work.

The autotuner picks ``SLIM``, ``BLOCK_N``, ``BLOCK_K`` and the launch
parameters per ``(N, K)`` and per exact token count: the best config of 6
tokens is not the one of 8. On NVIDIA it scores a config by the mean of two
times, see ``_bench_config``.
Every config carries ``STAGES``, the depth of the slim loop's software
pipeline. The configs of the other path repeat their ``num_stages`` in it and
do not read it: the tuner stores its results per operator in one table, so
all configs of an operator have to name the same parameters.

The kernels run for a few microseconds, less than the Python work in front of
a launch. ``CachedLauncher`` takes the normal path for the first call of a
launch key and keeps what it settled on; a later call with the same key
launches the compiled kernel directly.

Both paths wait for the previous kernel on their stream before they read, and
let the next kernel launch once they are done. That is programmatic dependent
launch, which the two kernels of vLLM use as well: the next kernel is launched
while this one finishes, which hides the launch latency when kernels run back
to back. It is switched on where the Triton and the device take it, see
``_pdl_supported``.

Scope, the same as vLLM's:
  * ``VLLM_BATCH_INVARIANT`` is not set.
  * BF16 ``x`` of shape ``[M, K]`` and BF16 ``weight`` of shape ``[N, K]``,
    both 2D and strided, on the same accelerator device, with matching ``K``.
    ``weight`` is packed row-major. ``x`` has unit stride in K; with ``M > 1``
    it is packed row-major as well, so its row stride is a multiple of 8.
  * The compute capability of the device is 9.0, 10.0, 10.3 or 10.7. It
    selects one of the three measured tables of vLLM 0.32.0, and ``(N, K)`` is
    in that table.
  * ``M`` is a token count that the table registers for ``(N, K)``: with a
    CuTe config or with the dsv3 backend when ``residual`` is ``None``, with a
    residual config otherwise. The tables of 9.0 and of 10.0 register no
    residual config.
  * A residual, when given, is a contiguous BF16 ``[M, N]`` on the same device.

An argument that is not a tensor raises ``TypeError``. vLLM 0.32.0 has no rule
for that and fails on its first attribute access.
"""

from __future__ import annotations

import dataclasses
import functools
import logging
import os

import torch
import triton
import triton.language as tl

from flaggems_vllm import runtime
from flaggems_vllm.utils import libentry, libtuner
from flaggems_vllm.utils.device_info import get_device_capability
from flaggems_vllm.utils.libentry import CachedLauncher

# The two instructions of programmatic dependent launch. Bound by name, so that
# a Triton without them can still import this module.
try:
    from triton.language.extra.cuda import gdc_launch_dependents, gdc_wait
except ImportError:  # no programmatic dependent launch in this Triton
    gdc_launch_dependents = gdc_wait = None

logger = logging.getLogger(__name__)


def _M(*bounds):
    """Token counts of inclusive ranges: ``_M(1, 4)`` is 1 to 4, ``_M(1, 2, 5, 9)``
    is 1, 2 and 5 to 9."""
    return frozenset(
        token
        for start, stop in zip(bounds[::2], bounds[1::2])
        for token in range(start, stop + 1)
    )


_NONE = frozenset()
# What vLLM 0.32.0 registers per (N, K) in each of its three tables: the token
# counts with a CuTe config, with the dsv3 backend and with a residual config.
# The tests compare these tables with the installed vLLM.
# KIMI_K3_PROJECTIONS of vLLM 0.32.0, measured on B300. SM107 reuses it.
_TABLE_SM103 = {
    (768, 128): (_NONE, _M(1, 16), _NONE),
    (768, 7168): (_M(1, 4), _M(5, 16), _NONE),
    (1152, 1536): (_M(1, 1), _M(2, 16), _NONE),
    (1536, 128): (_NONE, _M(1, 16), _NONE),
    (1536, 7168): (_NONE, _M(1, 16), _NONE),
    (2112, 7168): (_NONE, _M(1, 16), _NONE),
    (2304, 1536): (_NONE, _M(1, 16), _NONE),
    (3072, 128): (_NONE, _M(1, 16), _NONE),
    (3072, 7168): (_M(1, 5), _NONE, _NONE),
    (3216, 7168): (_M(1, 5), _M(9, 15), _NONE),
    (3584, 7168): (_M(1, 1), _M(2, 8), _NONE),
    (4224, 7168): (_M(1, 3), _M(4, 8), _NONE),
    (4608, 1536): (_NONE, _M(1, 16), _NONE),
    (6288, 7168): (_M(1, 4), _NONE, _NONE),
    (7168, 384): (_NONE, _M(1, 8), _NONE),
    (7168, 768): (_NONE, _M(1, 16), _NONE),
    (7168, 1536): (_M(1, 1), _NONE, _NONE),
    (7168, 3072): (_M(1, 2), _NONE, _NONE),
    (7168, 3584): (_M(1, 2), _NONE, _M(1, 4)),
    (7168, 4224): (_M(1, 1), _NONE, _NONE),
    (7168, 8448): (_M(1, 3), _NONE, _NONE),
    (7168, 14336): (_M(1, 2), _NONE, _NONE),
    (8448, 7168): (_M(1, 2), _NONE, _NONE),
    (10240, 7168): (_M(1, 4), _NONE, _NONE),
    (12448, 7168): (_M(1, 3), _NONE, _NONE),
    (16896, 7168): (_M(1, 2), _NONE, _NONE),
    (20480, 7168): (_M(1, 4), _NONE, _NONE),
    (40960, 7168): (_M(1, 4), _NONE, _NONE),
}

# KIMI_K3_PROJECTIONS_SM100 of vLLM 0.32.0, measured on B200.
_TABLE_SM100 = {
    (768, 7168): (_M(1, 4), _NONE, _NONE),
    (1152, 1536): (_M(1, 1), _NONE, _NONE),
    (1536, 128): (_NONE, _M(1, 1, 16, 16), _NONE),
    (1536, 7168): (_M(1, 2), _M(4, 4, 8, 8), _NONE),
    (2112, 7168): (_M(1, 2), _M(4, 4, 16, 16), _NONE),
    (2304, 1536): (_NONE, _M(1, 16), _NONE),
    (3072, 128): (_NONE, _M(8, 8), _NONE),
    (3072, 7168): (_M(1, 2), _NONE, _NONE),
    (3216, 7168): (_M(1, 2), _NONE, _NONE),
    (3584, 7168): (_M(1, 3), _NONE, _NONE),
    (4224, 7168): (_M(1, 3), _NONE, _NONE),
    (4608, 1536): (_NONE, _M(1, 2, 4, 4), _NONE),
    (6288, 7168): (_M(1, 1), _NONE, _NONE),
    (7168, 768): (_NONE, _M(1, 1), _NONE),
    (7168, 1536): (_M(1, 1), _NONE, _NONE),
    (7168, 3072): (_M(1, 2), _NONE, _NONE),
    (7168, 3584): (_M(1, 2), _NONE, _NONE),
    (7168, 8448): (_M(1, 3), _NONE, _NONE),
    (8448, 7168): (_M(1, 2), _NONE, _NONE),
    (10240, 7168): (_M(1, 4), _NONE, _NONE),
    (12448, 7168): (_M(1, 4), _NONE, _NONE),
    (16896, 7168): (_M(1, 1), _NONE, _NONE),
    (20480, 7168): (_M(1, 4), _NONE, _NONE),
    (40960, 7168): (_M(1, 4), _NONE, _NONE),
}

# KIMI_K3_PROJECTIONS_SM90 of vLLM 0.32.0, measured on H200. H100 takes it.
_TABLE_SM90 = {
    (1536, 128): (_NONE, _M(1, 8), _NONE),
    (1536, 7168): (_M(1, 6), _M(7, 16), _NONE),
    (2112, 7168): (_M(1, 4), _M(5, 16), _NONE),
    (2304, 1536): (_M(1, 2), _M(3, 8), _NONE),
    (3072, 128): (_NONE, _M(1, 2, 5, 9), _NONE),
    (3072, 7168): (_M(1, 4), _NONE, _NONE),
    (3584, 7168): (_M(1, 3), _NONE, _NONE),
    (4608, 1536): (_M(1, 3), _NONE, _NONE),
    (6288, 7168): (_M(1, 3), _NONE, _NONE),
    (7168, 768): (_M(1, 2), _NONE, _NONE),
    (7168, 1536): (_M(1, 2), _NONE, _NONE),
    (7168, 3072): (_M(1, 3), _NONE, _NONE),
    (7168, 3584): (_M(1, 3), _NONE, _NONE),
    (7168, 4224): (_M(1, 2), _NONE, _NONE),
    (7168, 8448): (_M(1, 2), _NONE, _NONE),
    (7168, 14336): (_M(1, 2), _NONE, _NONE),
    (12448, 7168): (_M(1, 3), _NONE, _NONE),
    (20480, 7168): (_M(1, 3), _NONE, _NONE),
}

# vLLM picks the table by the compute capability of the device.
_TABLES = {
    (10, 3): _TABLE_SM103,
    (10, 7): _TABLE_SM103,
    (10, 0): _TABLE_SM100,
    (9, 0): _TABLE_SM90,
}

_ROW_STRIDE_MULTIPLE = 8
# Rows of x the tiled kernel works on: M padded to the smallest
# matrix-instruction shape. Padded rows are masked out on load and store. A
# tl.constexpr, so the kernel can read it.
_TILE_ROWS = tl.constexpr(16)
# Shared memory a program may use for the x and weight tiles of all pipeline
# stages together, in bytes. Hopper and Blackwell offer up to 227 KB.
_MAX_TILE_BYTES = 200 * 1024
# Largest product tile of the slim path, in FP32 accumulators per thread: M,
# times BLOCK_N, times BLOCK_K, over the threads of a program. Each thread
# keeps one accumulator per K element of the tile until the loop is done.
_THREADS_PER_WARP = 32
_MAX_SLIM_ACC_PER_THREAD = 128
_BATCH_INVARIANT = bool(int(os.getenv("VLLM_BATCH_INVARIANT", "0")))
# The eviction hint of the slim path is only given on NVIDIA, see the kernel.
_EVICT_WEIGHT = runtime.device.vendor_name == "nvidia"
# For how long the autotuner times a config, in milliseconds: with the L2
# flushed before every call, and per replay of the back-to-back measurement.
# Long enough to tell configs apart that are within a microsecond of each
# other; the kernel mode of the benchmark measures the same way.
_BENCH_WARMUP_MS = 20
_BENCH_REP_MS = 50
_BENCH_REPLAY_MS = 10


@functools.cache
def _low_latency_table():
    """Measured dispatch table for the current device, or None if unsupported."""
    return _TABLES.get(get_device_capability())


def _pdl_supported() -> bool:
    """Whether the kernel can be launched with programmatic dependent launch.

    The launch needs a Triton whose NVIDIA backend has the ``launch_pdl``
    option and a device of Hopper or newer. The kernel then has to wait for the
    previous one before it reads, or it could read what that one is writing.
    """
    if gdc_wait is None or runtime.device.vendor_name != "nvidia":
        return False
    try:
        from triton.backends.nvidia.compiler import CUDAOptions

        has_option = "launch_pdl" in {
            field.name for field in dataclasses.fields(CUDAOptions)
        }
    except (ImportError, AttributeError):
        has_option = False
    return has_option and get_device_capability()[0] >= 9


_PDL = _pdl_supported()
# Whether the kernel carries the two instructions. A tl.constexpr, so that
# the kernel reads it without a parameter.
_KERNEL_PDL = tl.constexpr(_PDL)
# The launch options of every call. The first call of a launch key hands them
# to the normal path; the compiled kernel keeps them.
_LAUNCH_OPTIONS = {"launch_pdl": True} if _PDL else {}


def _bench_config(kernel_call, quantiles):
    """Time a config in both L2 states the benchmark measures an operator in.

    The benchmark times a kernel with the L2 flushed before every call and, in
    operator mode, back to back with what the previous call left in it. On the
    large shapes the two states rank the configs differently, because part of
    the weight is still cached in the second: the config with the best flushed
    time was up to ten percent slower back to back. The score of a config is
    therefore the mean of its two medians. The other two values are the smaller
    and the larger median.
    """
    flushed = triton.testing.do_bench(
        kernel_call, warmup=_BENCH_WARMUP_MS, rep=_BENCH_REP_MS, quantiles=quantiles
    )
    # A CUDA graph replays the kernel back to back, without the host between
    # the launches.
    back_to_back = triton.testing.do_bench_cudagraph(
        kernel_call, rep=_BENCH_REPLAY_MS, quantiles=quantiles
    )
    medians = (flushed[0], back_to_back[0])
    return [sum(medians) / 2, min(medians), max(medians)]


def _row_groups(num_tokens, padded_rows):
    """The rows of x for the slim path, in groups whose sizes are powers of two.

    A token count that is not a power of two splits in half the padded count,
    a second group that is a power of two, and the one row left over when
    there is one, so that no padded row is loaded or computed: 3 is 2 and 1,
    6 is 4 and 2, 7 is 4, 2 and 1, 12 is 8 and 4. The counts that do not
    split this way, 14 and 15, keep their padded rows and get zeros. A token
    count of 8 or 16, which is a power of two, splits in two halves: two
    groups of 4 rows are faster on H100 than one of 8. Smaller powers of two
    get zeros.
    """
    if num_tokens == padded_rows:
        if num_tokens < 8:
            return 0, 0, False
        return num_tokens // 2, num_tokens // 2, False
    first = padded_rows // 2
    rest = num_tokens - first
    second = 1 << (rest.bit_length() - 1)
    if rest - second > 1:
        return 0, 0, False
    return first, second, rest - second == 1


def _slim_rows(num_tokens):
    """Rows the slim path keeps accumulators for: exactly M where the token
    count splits into groups, the padded count otherwise."""
    padded_rows = 1 << (num_tokens - 1).bit_length()
    first, _, _ = _row_groups(num_tokens, padded_rows)
    return num_tokens if first else padded_rows


def _prune_configs(configs, named_args, **kwargs):
    """Keep the configs whose tiles divide N and K and fit their storage.

    Both paths load whole tiles without masks, so a config whose tiles do not
    divide N and K is dropped. The slim path keeps one FP32 accumulator per K
    element of its product tile in registers until the loop is done, for
    every row of x it computes; the other one its pipeline stages in shared
    memory.
    """
    kept = []
    for config in configs:
        block_n = config.kwargs["BLOCK_N"]
        block_k = config.kwargs["BLOCK_K"]
        if named_args["N"] % block_n or named_args["K"] % block_k:
            continue
        if config.kwargs["SLIM"]:
            rows = _slim_rows(named_args["M"])
            threads = _THREADS_PER_WARP * config.num_warps
            if rows * block_n * block_k > _MAX_SLIM_ACC_PER_THREAD * threads:
                continue
        elif (
            _TILE_ROWS.value + block_n
        ) * block_k * 2 * config.num_stages > _MAX_TILE_BYTES:
            continue
        kept.append(config)
    return kept


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("try_low_latency_gemm"),
    key=["N", "K", "M"],
    strategy=["default", "default", "default"],
    prune_configs_by={"early_config_prune": _prune_configs},
    warmup=_BENCH_WARMUP_MS,
    rep=_BENCH_REP_MS,
    use_cuda_graph=False,
    # CUDA graphs are NVIDIA only. The other vendors keep the tuner's own
    # timing of a flushed L2.
    do_bench=_bench_config if runtime.device.vendor_name == "nvidia" else None,
)
@triton.jit
def try_low_latency_gemm_kernel(
    x_ptr,
    w_ptr,
    r_ptr,
    o_ptr,
    N,
    K,
    M,
    SLIM: tl.constexpr,
    FIRST_ROWS: tl.constexpr,
    SECOND_ROWS: tl.constexpr,
    SINGLE_ROW: tl.constexpr,
    NUM_ROWS: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    STAGES: tl.constexpr,
    EVICT_WEIGHT: tl.constexpr,
    HAS_RESIDUAL: tl.constexpr,
):
    if _KERNEL_PDL:
        # This kernel is launched before the previous one is through. Nothing
        # may be read until that one is done.
        gdc_wait()
    # M is the exact token count. The weight rows this program owns: BLOCK_N
    # consecutive rows of the packed [N, K] weight. The row stride of x is K:
    # with more than one token x is packed row-major, with one token only row
    # 0 is read.
    offs_n = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    w_tile = w_ptr + offs_n[:, None] * K + offs_k[None, :]
    if SLIM and FIRST_ROWS > 0:
        # The rows of x in groups whose sizes are powers of two: M is not a
        # power of two, or it is 8 or 16. FIRST_ROWS rows, SECOND_ROWS rows
        # and, when SINGLE_ROW, one more, so that no padded row is loaded and
        # computed for nothing, and no group is wider than 4 rows.
        first = tl.arange(0, FIRST_ROWS)
        acc = tl.zeros((FIRST_ROWS, BLOCK_N, BLOCK_K), dtype=tl.float32)
        if SECOND_ROWS > 0:
            second = tl.arange(0, SECOND_ROWS)
            acc2 = tl.zeros((SECOND_ROWS, BLOCK_N, BLOCK_K), dtype=tl.float32)
        if SINGLE_ROW:
            acc3 = tl.zeros((BLOCK_N, BLOCK_K), dtype=tl.float32)
        last = FIRST_ROWS + SECOND_ROWS
        # One FP32 accumulator per K element, summed over K once after the
        # loop. K is spread over the lanes, so a reduction after every K step
        # would go across the lanes each time.
        for k0 in tl.range(0, K, BLOCK_K, num_stages=STAGES):
            offs = k0 + offs_k
            if EVICT_WEIGHT:
                # The weight is streamed once per call and should not push the
                # x rows or the next K step out of the caches.
                w32 = tl.load(w_tile + k0, eviction_policy="evict_first").to(tl.float32)
            else:
                w32 = tl.load(w_tile + k0).to(tl.float32)
            x = tl.load(x_ptr + first[:, None] * K + offs[None, :])
            acc += x[:, None, :].to(tl.float32) * w32[None, :, :]
            if SECOND_ROWS > 0:
                x2 = tl.load(x_ptr + (FIRST_ROWS + second)[:, None] * K + offs[None, :])
                acc2 += x2[:, None, :].to(tl.float32) * w32[None, :, :]
            if SINGLE_ROW:
                x3 = tl.load(x_ptr + last * K + offs)
                acc3 += x3[None, :] * w32
        # The rows of the output, and of the residual, of each group.
        first_tile = first[:, None] * N + offs_n[None, :]
        sums = tl.sum(acc, axis=2)
        if HAS_RESIDUAL:
            sums += tl.load(r_ptr + first_tile).to(tl.float32)
        tl.store(o_ptr + first_tile, sums.to(o_ptr.dtype.element_ty))
        if SECOND_ROWS > 0:
            second_tile = (FIRST_ROWS + second)[:, None] * N + offs_n[None, :]
            sums2 = tl.sum(acc2, axis=2)
            if HAS_RESIDUAL:
                sums2 += tl.load(r_ptr + second_tile).to(tl.float32)
            tl.store(o_ptr + second_tile, sums2.to(o_ptr.dtype.element_ty))
        if SINGLE_ROW:
            single_tile = last * N + offs_n
            last_sum = tl.sum(acc3, axis=1)
            if HAS_RESIDUAL:
                last_sum += tl.load(r_ptr + single_tile).to(tl.float32)
            tl.store(o_ptr + single_tile, last_sum.to(o_ptr.dtype.element_ty))
    else:
        if SLIM:
            # The rows of x are NUM_ROWS, a power of two: at most 4, or 14 and
            # 15 padded to 16. Where M is smaller, rows at or beyond M read the
            # last row instead of being masked out, and are dropped at the store.
            rows = tl.arange(0, NUM_ROWS)
            row_mask = rows[:, None] < M
            x_tile = x_ptr + tl.minimum(rows, M - 1)[:, None] * K + offs_k[None, :]
            acc = tl.zeros((NUM_ROWS, BLOCK_N, BLOCK_K), dtype=tl.float32)
            # The loop has no tl.dot to pipeline it, so the depth is given here.
            for k0 in tl.range(0, K, BLOCK_K, num_stages=STAGES):
                x = tl.load(x_tile + k0)
                if EVICT_WEIGHT:
                    # The weight is streamed once per call and should not push
                    # the x rows or the next K step out of the caches.
                    w = tl.load(w_tile + k0, eviction_policy="evict_first")
                else:
                    w = tl.load(w_tile + k0)
                acc += x[:, None, :].to(tl.float32) * w[None, :, :].to(tl.float32)
            acc = tl.sum(acc, axis=2)
            out_mask = row_mask
        else:
            # M is padded to the smallest matrix-instruction shape. Rows at or
            # beyond M read the last row of x: a masked load costs about a
            # microsecond here, and the padded rows are dropped at the store.
            rows = tl.arange(0, _TILE_ROWS)
            row_mask = rows[:, None] < M
            src_rows = tl.minimum(rows, M - 1)
            x_tile = x_ptr + src_rows[:, None] * K + offs_k[None, :]
            acc = tl.zeros((_TILE_ROWS, BLOCK_N), dtype=tl.float32)
            for _ in range(0, tl.cdiv(K, BLOCK_K)):
                x = tl.load(x_tile)
                w = tl.load(w_tile)
                # The weight tile is loaded row-major, which keeps the global
                # loads coalesced, and transposed on its way into the matrix
                # instructions.
                acc = tl.dot(x, tl.trans(w), acc)
                x_tile += BLOCK_K
                w_tile += BLOCK_K
            out_mask = row_mask & (offs_n < N)[None, :]
        out_tile = rows[:, None] * N + offs_n[None, :]
        if HAS_RESIDUAL:
            acc += tl.load(r_ptr + out_tile, mask=out_mask, other=0.0).to(tl.float32)
        tl.store(o_ptr + out_tile, acc.to(o_ptr.dtype.element_ty), mask=out_mask)
    if _KERNEL_PDL:
        # Everything is stored. The next kernel may launch.
        gdc_launch_dependents()


def _is_packed_row_major(tensor: torch.Tensor) -> bool:
    return tensor.dim() == 2 and tensor.stride() == (tensor.shape[1], 1)


# The device type a tensor has to be on, as torch names it.
_DEVICE_TYPE = runtime.device.name


def _runtime_ok(x: torch.Tensor, weight: torch.Tensor) -> bool:
    """Whether x and weight are something the low-latency kernel can take.

    The checks of vLLM, in one pass over the tensors. Every attribute of a
    tensor costs a fraction of a microsecond, and with the kernel at a few
    microseconds the check is a visible part of the time of a call.
    """
    if x.dtype is not torch.bfloat16 or weight.dtype is not torch.bfloat16:
        return False
    if x.layout is not torch.strided or weight.layout is not torch.strided:
        return False
    x_shape, weight_shape = x.shape, weight.shape
    if len(x_shape) != 2 or len(weight_shape) != 2:
        return False
    num_tokens, k = x_shape
    x_stride = x.stride()
    device = x.device
    # With one token only row 0 is read and the row stride takes no part. With
    # more tokens x is packed row-major, which makes the row stride K.
    return (
        x_stride[1] == 1
        and (num_tokens == 1 or (x_stride == (k, 1) and k % _ROW_STRIDE_MULTIPLE == 0))
        and weight.stride() == (weight_shape[1], 1)
        and k == weight_shape[1]
        and device.type == _DEVICE_TYPE
        and weight.device.type == _DEVICE_TYPE
        and weight.device == device
    )


def _residual_ok(x: torch.Tensor, weight: torch.Tensor, residual: torch.Tensor) -> bool:
    return (
        _is_packed_row_major(x)
        and residual.layout == torch.strided
        and residual.dim() == 2
        and residual.dtype == torch.bfloat16
        and residual.device.type == _DEVICE_TYPE
        and residual.device == x.device
        and residual.is_contiguous()
        and residual.shape == (x.shape[0], weight.shape[0])
    )


# Triton specializes a kernel on whether each tensor address is divisible by
# this, so it is part of the launch key.
_ALIGNMENT = try_low_latency_gemm_kernel.divisibility


# The normal path of a kernel costs about four times the few microseconds these
# kernels run. The launcher takes it once per key and then launches directly.
_fast_launch = CachedLauncher(try_low_latency_gemm_kernel)


def try_low_latency_gemm(
    x: torch.Tensor, weight: torch.Tensor, residual: torch.Tensor | None = None
) -> torch.Tensor | None:
    """Run the low-latency GEMM, or return None when vLLM 0.32.0 would.

    Computes ``x @ weight.T (+ residual)`` for BF16 ``x`` of shape ``[M, K]``
    and ``weight`` of shape ``[N, K]`` where the table of this device registers
    ``(N, K)`` and ``M``, see the module docstring. The result is a new BF16
    ``[M, N]`` tensor; the inputs are only read.
    """
    if not isinstance(x, torch.Tensor) or not isinstance(weight, torch.Tensor):
        raise TypeError("x and weight must be tensors")
    if residual is not None and not isinstance(residual, torch.Tensor):
        raise TypeError("residual must be a tensor or None")
    if _BATCH_INVARIANT or not _runtime_ok(x, weight):
        return None
    n, k = weight.shape
    num_tokens = x.shape[0]
    table = _low_latency_table()
    registered = table.get((n, k)) if table is not None else None
    if registered is None:
        return None
    cute, dsv3, with_residual = registered
    if residual is None:
        if num_tokens not in cute and num_tokens not in dsv3:
            return None
    elif num_tokens not in with_residual or not _residual_ok(x, weight, residual):
        return None

    logger.debug("GEMS TRY_LOW_LATENCY_GEMM")
    device = x.device
    output = torch.empty((num_tokens, n), dtype=x.dtype, device=device)
    residual_arg = output if residual is None else residual
    # What the compiled kernel depends on, apart from the tensor addresses: the
    # shape, the token count, whether there is a residual, the device and the
    # alignment of each tensor. The dtypes and the layout are fixed by the
    # checks above.
    alignment = _ALIGNMENT
    x_ptr = x.data_ptr()
    w_ptr = weight.data_ptr()
    r_ptr = residual_arg.data_ptr()
    o_ptr = output.data_ptr()
    key = (
        n,
        k,
        num_tokens,
        residual is not None,
        device.index,
        x_ptr % alignment,
        w_ptr % alignment,
        r_ptr % alignment,
        o_ptr % alignment,
    )
    if _fast_launch.launch(
        key, device.index, x_ptr, w_ptr, r_ptr, o_ptr, n, k, num_tokens
    ):
        return output
    # The first call of a key, which tunes and compiles. Also a call from
    # another device, and a call while a tool watches kernel launches.
    # M rounded up to a power of two, the padded row count, and the exact rows
    # of x in groups for the slim path.
    num_rows = 1 << (num_tokens - 1).bit_length()
    first_rows, second_rows, single_row = _row_groups(num_tokens, num_rows)
    launch_args = (x, weight, residual_arg, output, n, k, num_tokens)
    launch_kwargs = {
        "FIRST_ROWS": first_rows,
        "SECOND_ROWS": second_rows,
        "SINGLE_ROW": single_row,
        "NUM_ROWS": num_rows,
        "EVICT_WEIGHT": _EVICT_WEIGHT,
        "HAS_RESIDUAL": residual is not None,
    }
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_N"]),)
    with runtime.torch_device_fn.device(device):
        if not _fast_launch(
            key, grid, *launch_args, options=_LAUNCH_OPTIONS, **launch_kwargs
        ):
            try_low_latency_gemm_kernel[grid](
                *launch_args, **launch_kwargs, **_LAUNCH_OPTIONS
            )
    return output
