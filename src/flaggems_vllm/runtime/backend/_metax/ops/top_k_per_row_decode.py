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

import logging
import os
import threading
import types
from importlib import import_module

import triton
import triton.language as tl

from flaggems_vllm.utils.topk import normalize_decode_seq_lens
from flaggems_vllm.utils.triton_version_utils import has_triton_tle

logger = logging.getLogger(__name__)

_generic = import_module("flaggems_vllm.ops.top_k_per_row_decode")
_prefill_generic = import_module("flaggems_vllm.ops.top_k_per_row_prefill")


# BEGIN TLE GATE: identical in top_k_per_row_decode.py and top_k_per_row_prefill.py
# The TLE path keeps the histogram and counters in shared memory, where a
# single-address atomic is ~17x cheaper than in global scratch on a C550. It is
# taken whenever this Triton has TLE at all. What it needs beyond that is not
# checked: a FlagTree built with mctle, with __MCTLE__ reaching TableGen -- or
# the first kernel fails to compile -- and with metax's Alias.cpp aware of
# mctle.local_pointers, or it compiles and returns wrong answers.
# FLAGGEMS_METAX_TLE=0 forces the generic non-TLE path.

# Thread limit of the compiled merge kernel on a C550; torch reports more.
_MAX_THREADS = 512

if has_triton_tle(3, 6, 0):
    try:
        import triton.experimental.tle.language as _tle
    except ImportError:  # pragma: no cover - depends on the installed wheel
        _tle = None
else:
    _tle = None


@triton.jit
def _cumsum_exclusive(x, axis: tl.constexpr = 0, reverse: tl.constexpr = False):
    """tle.cumsum's (exclusive prefix, total) in plain tl."""
    tl.static_assert(not reverse, "reverse=True is not implemented")
    return tl.cumsum(x, axis=axis) - x, tl.sum(x, axis=axis)


def _build_shim():
    if _tle is None:
        return None
    real = _tle.gpu

    # Adds pid >> 31 (always 0, alignment unprovable): the metax plugin widens
    # shared loads from pointer alignment and asserts below 4 elements/thread.
    # A builtin, since a @jit function cannot take a TLE buffer on metax.
    @tl.core.builtin
    def local_ptr(buffer, indices=None, _semantic=None, _generator=None):
        p = real.local_ptr(buffer, indices, _semantic=_semantic, _generator=_generator)
        pid = tl.program_id(0, _semantic=_semantic)
        return p.__add__(pid.__rshift__(31, _semantic=_semantic), _semantic=_semantic)

    gpu = types.ModuleType("flaggems_metax_tle_gpu")
    for name, value in vars(real).items():
        if not name.startswith("__"):
            setattr(gpu, name, value)
    gpu.local_ptr = local_ptr
    shim = types.ModuleType("flaggems_metax_tle")
    shim.gpu = gpu
    shim.cumsum = _cumsum_exclusive
    return shim


_SHIM = _build_shim()

# Sampling fast path for the decode workload. Each row uses one CTA, samples
# a small prefix of the ordered key space to choose a candidate cutoff, then
# performs one full scan instead of the generic histogram + collect scans.
SAMPLE_MIN_ROWS = 96
SAMPLE_MIN_VOCAB = 131072
SAMPLE_MAX_TOPK = 1024
SAMPLE_BLOCK = 512
SAMPLE_BINS = 512
SAMPLE_TILES = 4

METAX_DECODE_POLICY = _prefill_generic.SamplingPolicy(
    min_rows=SAMPLE_MIN_ROWS,
    min_vocab=SAMPLE_MIN_VOCAB,
    max_top_k=SAMPLE_MAX_TOPK,
    candidate_floor=2048,
    candidate_factor=2,
    low_watermark_num=5,
    low_watermark_den=4,
    sample_tiles=SAMPLE_TILES,
    sample_bins=SAMPLE_BINS,
    key_drop_bits=7,
    tiled_sample=True,
)


_lock = threading.Lock()
_state = {"done": False, "on": False, "why": "not checked yet"}


def _install():
    _generic.tle = _SHIM
    _generic.HAS_TLE = True
    _prefill_generic.tle = _SHIM
    _prefill_generic.HAS_TLE = True
    warp, maxt = _generic._launch_geometry()
    _generic._LAUNCH_GEOMETRY = (warp, min(maxt, _MAX_THREADS))
    _prefill_generic._LAUNCH_GEOMETRY = (warp, min(maxt, _MAX_THREADS))


def ensure_tle():
    """Decides once per process whether this operator takes the TLE path."""
    if _state["done"]:
        return _state["on"]
    with _lock:
        if _state["done"]:
            return _state["on"]
        env = os.environ.get("FLAGGEMS_METAX_TLE", "").strip().lower()
        on, why = False, ""
        if env in ("0", "false", "off", "no"):
            why = "disabled by FLAGGEMS_METAX_TLE"
        elif _SHIM is None:
            why = "this Triton has no TLE"
        else:
            on, why = True, "TLE available"
        if on:
            _install()
            logger.info("%s: MetaX TLE path enabled (%s)", _generic.__name__, why)
        else:
            logger.info("%s: MetaX TLE path off (%s)", _generic.__name__, why)
        _state.update(done=True, on=on, why=why)
        return on


def status():
    """{'done', 'on', 'why'}."""
    return dict(_state)


# END TLE GATE

# Blocks per row: the largest power of two keeping rows x blocks <= 256
# programs, within [4, 16]. The measured best at every benchmark row count on a
# C550 (generic default 10: geomean 1.89 -> 2.12 of vLLM). One block per row
# returns wrong results, hence the floor.
MAX_PROGRAMS = 256
MIN_BLOCKS_PER_ROW = 4
MAX_BLOCKS_PER_ROW = 16


def _blocks_per_row(num_rows):
    if num_rows == 32:
        return 9
    if num_rows in (40, 56):
        return 5
    target = max(1, MAX_PROGRAMS // max(1, num_rows))
    pow2 = 1 << (target.bit_length() - 1)
    return max(MIN_BLOCKS_PER_ROW, min(MAX_BLOCKS_PER_ROW, pow2))


def _sample_cap(top_k):
    return _prefill_generic.candidate_capacity(METAX_DECODE_POLICY, top_k)


def _threads_per_block(num_rows):
    if num_rows in (4, 8) or 36 <= num_rows <= 52:
        return 1024
    return SAMPLE_BLOCK


def _num_stages(num_rows):
    if num_rows in (8, 24, 32):
        return 5
    if num_rows >= 16:
        return 4
    return 3


def _num_stages_merge(num_rows):
    if num_rows == 1:
        return 3
    if num_rows in (24, 32, 56):
        return 4
    return 5


def _use_sample_path(logits, num_rows, stride1, top_k):
    return _prefill_generic.should_sample(
        METAX_DECODE_POLICY,
        logits,
        num_rows,
        stride1,
        top_k,
    )


def top_k_per_row_decode(
    logits,
    next_n,
    seq_lens,
    indices,
    num_rows,
    stride0,
    stride1,
    top_k,
    *,
    mask_negative_infinity=False,
):
    logger.debug("GEMS_METAX TOP_K_PER_ROW_DECODE")
    block_size = None
    merge_block_size = None
    blocks_per_row = None
    num_stages = None
    num_stages_merge = None
    if not mask_negative_infinity and ensure_tle():
        if _use_sample_path(logits, num_rows, stride1, top_k):
            # This route bypasses the generic decode entry and its length check.
            assert num_rows == logits.shape[0]
            seq_lens, next_n = normalize_decode_seq_lens(seq_lens, next_n, num_rows)
            _prefill_generic.top_k_per_row_sampled(
                logits,
                indices,
                top_k,
                seq_lens=seq_lens,
                next_n=next_n,
                policy=METAX_DECODE_POLICY,
                capacity=_sample_cap(top_k),
                block_size=SAMPLE_BLOCK,
                num_warps=_MAX_THREADS // 64,
            )
            return None
        block_size = _threads_per_block(num_rows)
        merge_block_size = _MAX_THREADS
        blocks_per_row = _blocks_per_row(num_rows)
        num_stages = _num_stages(num_rows)
        num_stages_merge = _num_stages_merge(num_rows)
    return _generic.top_k_per_row_decode(
        logits,
        next_n,
        seq_lens,
        indices,
        num_rows,
        stride0,
        stride1,
        top_k,
        mask_negative_infinity=mask_negative_infinity,
        block_size=block_size,
        merge_block_size=merge_block_size,
        blocks_per_row=blocks_per_row,
        num_stages=num_stages,
        num_stages_merge=num_stages_merge,
        final_select_mode=_prefill_generic.FINAL_SELECT_RANK,
    )
