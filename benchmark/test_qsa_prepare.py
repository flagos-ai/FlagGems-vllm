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

"""Performance of the QSA fused prepare operator.

On NVIDIA, MThreads, T-Head and MetaX the baseline is the upstream vLLM operator,
driven with identical inputs; Hygon uses the ROCm copy of that operator
(``vllm.models.qwen4_exp.amd.ops.qsa_prepare``). Ascend has no equivalent fused
operator, so its baseline
composes the vllm-ascend operators covering the same work: the main
split/norm/rope kernel, the fused indexer norm+RoPE
(``triton_qsa_rmsnorm_mrope``), the group compressor and
``qsa_store_cache_rows`` for every cache store (main K/V per head, raw ring and
its rope tail). Only metadata preparation and the ``.contiguous()`` the vendor
kernels require stay on torch. Set ``QSA_ASCEND_BASELINE_IO=torch`` to write
those stores with torch indexing instead (the older, slower form). The reported
speedup uses that composition as the denominator and is labelled
``baseline=composed``.

Ascend 910B cannot run that composition: at 16384 tokens vllm-ascend's fused
indexer norm+RoPE (``triton_qsa_rmsnorm_mrope``) launches a (16384, 4) grid
that exceeds the 65535 ``coreDim`` limit of the Ascend runtime. There the
vLLM-side baseline counts as unavailable (the accuracy cross-check skips as
well), and the run is scored against the collected NVIDIA baseline with this
chip's scaling factor instead.
"""

from __future__ import annotations

import os

import pytest
import torch

import flaggems_vllm
from flaggems_vllm import qsa_prepare
from tests.qsa_prepare_reference import (
    ascend_vllm_baseline_available,
    build_ascend_baseline,
    native_fp8_supported,
    vllm_qsa_prepare_module_name,
)
from tests.test_qsa_prepare import (
    COMPRESS_RATIO,
    HEAD_DIM,
    MROPE_SECTION,
    QsaPrepareCase,
)

from . import base

VENDOR = flaggems_vllm.vendor_name
VLLM_NATIVE_VENDORS = {"nvidia", "mthreads", "thead", "metax", "hygon"}

_BASELINE_IO = os.environ.get("QSA_ASCEND_BASELINE_IO", "vendor").strip().lower()


def _get_baseline_op():
    """Return the vendor-native implementation, or None when there is none."""

    if VENDOR == "ascend":
        # vllm-ascend has no single fused operator: compose the operators that
        # cover the same work. A vendor build missing any piece yields None, and
        # the run then reports absolute latency instead of a ratio.
        #
        # Ascend 910B cannot run that composition: at 16384 tokens vllm-ascend's
        # fused indexer norm+RoPE (``triton_qsa_rmsnorm_mrope``) launches a
        # (16384, 4) grid that exceeds the 65535 ``coreDim`` limit of the Ascend
        # runtime. Treat the vLLM-side baseline as unavailable there (the
        # accuracy cross-check skips for the same reason) so the harness falls
        # back to the collected NVIDIA baseline scaled by this chip's bottleneck
        # factor -- the scaling form the other backends without an on-device
        # reference already use.
        if not ascend_vllm_baseline_available():
            return None
        return build_ascend_baseline(_BASELINE_IO != "torch")
    if VENDOR in VLLM_NATIVE_VENDORS:
        module = base.import_vllm_benchmark_baseline(vllm_qsa_prepare_module_name())
        return module.qsa_prepare
    return None


def _baseline_kind(op):
    """Label the denominator printed with each result row."""

    if op is None:
        return "none"
    if VENDOR == "ascend":
        return "composed" if _BASELINE_IO != "torch" else "composed-torch"
    return "native"


# Each entry is a batch scenario, not a tensor size: _input_fn expands one entry
# into about two dozen operands whose shapes are unrelated to each other, from
# (128,) norm weights up to a (32768, 64) rope table. The head counts, head dims,
# block size and compress ratio are fixed by the model, so what varies between
# entries is the batch layout plus the few knobs that select a different code
# path (state_size and the indexer dtype).

FP8 = torch.float8_e4m3fn
VENDOR = flaggems_vllm.vendor_name

# Buffers with a float8 indexer dtype cannot even be zero-initialised on a
# backend without native float8 support, so those shapes are dropped there.
HAS_NATIVE_FP8 = native_fp8_supported()


def _single(tokens, **overrides):
    """One single-request prefill of `tokens` queries with no history."""

    return ((tokens,), (tokens,), (0,), overrides)


def _decode(n_requests, seq_len=512, history=8, **overrides):
    """One pure decode step: `n_requests` single-token requests behind histories."""

    return (
        (seq_len,) * n_requests,
        (1,) * n_requests,
        (history,) * n_requests,
        overrides,
    )


def _steady_state(n_decode, n_prefill, chunk=512, decode_seq=512):
    """A steady-state step: decode requests and prefill chunks in one batch."""

    return (
        (decode_seq,) * n_decode + (chunk,) * n_prefill,
        (1,) * n_decode + (chunk,) * n_prefill,
        (8,) * n_decode + (0,) * n_prefill,
        {},
    )


SHAPES = [
    _steady_state(53, 1, chunk=16331, decode_seq=32768),
    _steady_state(54, 1, chunk=16330, decode_seq=32768),
    _steady_state(56, 1, chunk=16328, decode_seq=32768),
    _steady_state(32, 1, chunk=16352, decode_seq=32768),
    _steady_state(16, 1, chunk=16368, decode_seq=32768),
    _steady_state(8, 1, chunk=16376, decode_seq=32768),
    _single(16384),
    _single(6173),
    _single(2372),
    _decode(53, seq_len=32768),
    _decode(54, seq_len=32768),
    ((260, 259, 138), (1, 1, 37), (8, 8, 8), {}),
    _decode(16, state_size=8),
    _single(4097, indexer_dtype=FP8),
]

if not HAS_NATIVE_FP8:
    SHAPES = [shape for shape in SHAPES if shape[3].get("indexer_dtype") is not FP8]


class QsaPrepareBenchmark(base.GenericBenchmark):
    """Use the common runner with the QSA prepare batch layouts."""

    def set_shapes(self, shape_file_path=None):
        _ = shape_file_path
        self.shapes = list(SHAPES)
        self.shape_desc = "seq_lens / query_lens / history_lens"

    def record_shapes(self, *args, **kwargs):
        """Report the batch layout rather than every operand.

        The tensor shapes stay as torch.Size on purpose: the frozen-baseline
        lookup matches on the multiset of shapes found here, and the seven
        T=16384 layouts share their first two tensors, so state_cache (it carries
        num_requests) and main_kv_cache are what make every entry unique.
        """

        query = args[0]
        state_cache = args[8]
        kv_cache = kwargs["main_kv_cache"]
        reported = {
            "requests": int(state_cache.shape[0]),
            "tokens": int(query.shape[0]),
            "query": query.shape,
            "state_cache": state_cache.shape,
            "main_qkv": kwargs["main_qkv"].shape,
            "main_kv_cache": kv_cache.shape,
            "baseline": _baseline_kind(self.torch_op),
        }
        if int(state_cache.shape[1]) != 4:
            reported["state_size"] = int(state_cache.shape[1])
        if kv_cache.dtype == FP8:
            reported["fp8"] = True
        return reported


def _input_fn(shape, dtype, device):
    """One batch scenario per entry, buffers allocated once."""

    seq_lens, query_lens, history_lens, overrides = shape
    _ = dtype
    case = QsaPrepareCase(
        seq_lens=list(seq_lens),
        query_lens=list(query_lens),
        history_lens=list(history_lens),
        device=device,
        **overrides,
    )
    yield (
        *case._launch_args(case.outputs()),
        dict(
            compress_ratio=COMPRESS_RATIO,
            mrope_section=MROPE_SECTION,
            rope_pos_offset=HEAD_DIM,
            **case.main,
        ),
    )


@pytest.mark.qsa_prepare
def test_qsa_prepare():
    """The shipped kernel against the vendor operator or its composition."""

    bench = QsaPrepareBenchmark(
        input_fn=_input_fn,
        op_name="qsa_prepare",
        torch_op=_get_baseline_op(),
        gems_op=qsa_prepare,
        dtypes=[torch.bfloat16],
    )
    bench.run()


pytestmark = pytest.mark.skipif(
    flaggems_vllm.device == "cpu",
    reason="QSA prepare benchmark requires an accelerator",
)
