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

"""zero_block_ids benchmark.

The baseline is vLLM's own ``_zero_kv_blocks_kernel`` launch -- the kernel
behind ``KVBlockZeroer.zero_block_ids`` -- so both sides clear the same bytes
with the same grid and the speed-up isolates the FlagGems launch.  When the
installed vLLM has no such kernel (non-NVIDIA builds), ``index_fill_`` per
segment stands in as the reference and the log says so.

Cases are paged-cache layouts rather than tensor shapes: segment count,
blocks per call, page words and padding.  ``gbps`` reports the bytes actually
cleared, which is the only meaningful throughput for a zeroing kernel.
"""

import pytest
import torch

import flaggems_vllm
from baseline import zero_block_ids as workloads
from tests.accuracy_utils import gems_assert_equal

from . import base, conftest, consts

_NATIVE = workloads.native()


# -----------------------------------------------------------------------------
# Adapters: the benchmark hands every op the same argument tuple.  The first
# item keeps the paged cache alive and is not part of the kernel contract.
# -----------------------------------------------------------------------------


def _gems(
    views,
    seg_addrs,
    seg_block_strides,
    seg_page_sizes,
    block_ids,
    max_chunks,
    blk_size,
):
    flaggems_vllm.zero_block_ids(
        seg_addrs,
        seg_block_strides,
        seg_page_sizes,
        block_ids,
        max_chunks,
        blk_size,
    )


def _vllm_native(
    views,
    seg_addrs,
    seg_block_strides,
    seg_page_sizes,
    block_ids,
    max_chunks,
    blk_size,
):
    _NATIVE(
        views,
        seg_addrs,
        seg_block_strides,
        seg_page_sizes,
        block_ids,
        max_chunks,
        blk_size,
    )


def _torch_reference(
    views,
    seg_addrs,
    seg_block_strides,
    seg_page_sizes,
    block_ids,
    max_chunks,
    blk_size,
):
    ids = torch.tensor(block_ids, dtype=torch.int64, device=views[0].device)
    for view in views:
        view.index_fill_(0, ids, 0)


def _select_ops():
    if _NATIVE is None:
        return _torch_reference, _gems
    return _vllm_native, _gems


# -----------------------------------------------------------------------------
# Benchmark
# -----------------------------------------------------------------------------


class ZeroBlockIdsBenchmark(base.Benchmark):
    DEFAULT_SHAPES = workloads.GRID
    DEFAULT_METRICS = consts.DEFAULT_METRICS + ["gbps"]
    DEFAULT_SHAPE_DESC = "segments, blocks, page words, padding"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.binding = None
        self.current_dtype = None
        self.verified = set()

    def set_shapes(self, shape_file_path=None):
        # Shape files describe tensor shapes; this operator is driven by the
        # paged-cache layout, so the matrix is fixed.
        self.shapes = [dict(binding) for binding in workloads.GRID]

    def set_more_shapes(self):
        return []

    def init_user_config(self):
        super().init_user_config()
        if conftest.Config.mode != consts.BenchMode.KERNEL:
            raise ValueError("zero_block_ids benchmark requires --mode kernel")

    def _check_kernel(self, dtype):
        """Guard against a silently broken or no-op benchmark row."""
        element_size = torch.empty((), dtype=dtype).element_size()
        case = workloads.build_case(
            dtype,
            [
                {
                    "num_blocks": 40,
                    "page_elems": 1000 * 4 // element_size,
                }
            ],
            [0, 2, 39],
            flaggems_vllm.device,
            blk_size=256,
        )
        snapshot = case.buffer.clone()
        flaggems_vllm.zero_block_ids(
            case.seg_addrs,
            case.seg_block_strides,
            case.seg_page_sizes,
            list(case.block_ids),
            case.max_chunks,
            case.blk_size,
        )
        expected = case.expected()
        try:
            gems_assert_equal(case.buffer, expected)
        except AssertionError:
            raise AssertionError(
                f"zero_block_ids mismatched its byte reference for {dtype}"
            ) from None
        try:
            gems_assert_equal(snapshot, expected)
        except AssertionError:
            pass
        else:
            raise AssertionError(
                f"zero_block_ids benchmark case for {dtype} clears nothing"
            )

        # The smallest real binding, so a benchmark row cannot be a no-op.
        binding = min(
            self.shapes, key=lambda item: item["num_blocks"] * item["num_segments"]
        )
        real = workloads.build_case_for(binding, dtype, flaggems_vllm.device)
        snapshot = real.buffer.clone()
        flaggems_vllm.zero_block_ids(
            real.seg_addrs,
            real.seg_block_strides,
            real.seg_page_sizes,
            list(real.block_ids),
            real.max_chunks,
            real.blk_size,
        )
        expected = real.expected()
        try:
            gems_assert_equal(real.buffer, expected)
        except AssertionError:
            raise AssertionError(
                f"benchmark case {binding['case']} ({dtype}) does not clear "
                "exactly its documented bytes"
            ) from None
        try:
            gems_assert_equal(snapshot, expected)
        except AssertionError:
            pass
        else:
            raise AssertionError(
                f"benchmark case {binding['case']} ({dtype}) does not clear "
                "exactly its documented bytes"
            )

    def get_input_iter(self, dtype):
        self.current_dtype = dtype
        if dtype not in self.verified:
            self.verified.add(dtype)
            self._check_kernel(dtype)
        for binding in self.shapes:
            self.binding = binding
            block_ids = binding.get("block_ids") or list(range(binding["num_blocks"]))
            if not block_ids:
                raise AssertionError(
                    f"benchmark case {binding['case']} clears no block"
                )
            args, kwargs = workloads.build_inputs(binding, dtype, flaggems_vllm.device)
            yield (*args, kwargs)

    def record_shapes(self, *args, **kwargs):
        binding = self.binding
        block_ids = binding.get("block_ids") or list(range(binding["num_blocks"]))
        return dict(
            case=binding["case"],
            segments=binding["num_segments"],
            blocks=len(block_ids),
            page_words=binding["page_words"],
            pad_words=binding.get("pad_words", 0),
            block_ids=block_ids,
        )

    def _bytes_written(self):
        binding = self.binding
        block_ids = binding.get("block_ids") or list(range(binding["num_blocks"]))
        return len(block_ids) * binding["num_segments"] * binding["page_words"] * 4

    def get_gbps(self, args, latency=None):
        if latency is None:
            return None
        return self._bytes_written() * 1e-9 / (latency * 1e-3)


# -----------------------------------------------------------------------------
# Test
# -----------------------------------------------------------------------------


@pytest.mark.zero_block_ids
def test_zero_block_ids():
    baseline_op, gems_op = _select_ops()
    if baseline_op is _torch_reference:
        print(
            "[zero_block_ids] vLLM native kernel unavailable "
            f"({workloads.NATIVE_UNAVAILABLE_REASON}); "
            "baseline is per-segment torch.Tensor.index_fill_"
        )
    bench = ZeroBlockIdsBenchmark(
        op_name=workloads.OP_NAME,
        torch_op=baseline_op,
        gems_op=gems_op,
        dtypes=workloads.DTYPES,
        is_inplace=workloads.IS_INPLACE,
    )
    bench.run()
