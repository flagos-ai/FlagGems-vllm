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

import pytest
import torch

import flaggems_vllm
from baseline.fused_deepseek_v4_kv_rope_insert import (
    INLINE_MXFP8_VENDORS,
    OP_NAME,
    accepted_cache_formats,
    build_inputs,
    cpu_reference_for_vendor,
    hygon_native,
    mthreads_native,
    native,
)

from . import base
from .conftest import TEST_RESULTS, update_result

pytestmark = pytest.mark.fused_deepseek_v4_kv_rope_insert


class FusedDeepseekV4KVRopeInsertBenchmark(base.Benchmark):
    def __init__(self, cache_format, torch_op):
        super().__init__(OP_NAME, torch_op, [torch.bfloat16], is_inplace=True)
        self.cache_format = cache_format
        self.set_gems(flaggems_vllm.fused_deepseek_v4_kv_rope_insert)

    def get_input_iter(self, dtype):
        for num_tokens, num_tokens_insert, cache_block_size in self.shapes:
            binding = {
                "num_tokens": num_tokens,
                "num_tokens_insert": num_tokens_insert,
                "cache_block_size": cache_block_size,
                "cache_format": self.cache_format,
            }
            args, _ = build_inputs(binding, dtype, self.device)
            yield args


def _check_native_cache_layout(torch_op, vendor, cache_format):
    # Check different slots, a page boundary, and untouched bytes in padded pages.
    device = flaggems_vllm.device
    slots = torch.tensor([31, 0, 1, 32, -1], dtype=torch.int64, device=device)
    binding = {
        "num_tokens": 5,
        "num_tokens_insert": 5,
        "cache_block_size": 32,
        "cache_format": cache_format,
    }
    args, _ = build_inputs(
        binding,
        torch.bfloat16,
        device,
        padded_pages=True,
        slot_mapping=slots,
        cache_fill=0xA5,
    )
    kv, k_cache, _, positions, cos_sin_cache, *_ = args
    columns = torch.arange(kv.shape[1])
    tokens = torch.arange(kv.shape[0])[:, None]
    group_size = 32 if cache_format == "mxfp8" else 64
    if cache_format in ("packed_v4", "mxfp8"):
        # Every group of every written slot has a distinct scale.
        tokens = tokens * (kv.shape[1] // group_size)
    magnitudes = torch.exp2(tokens + columns // group_size - 5)
    kv.copy_(magnitudes * (1.0 + columns.remainder(7) / 8.0))

    # Exact quadrants keep this check focused on the cache write contract.
    quadrants = torch.tensor(
        [[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0], [1.0, 0.0]]
    )
    cos_sin_cache.copy_(quadrants.repeat_interleave(cos_sin_cache.shape[1] // 2, dim=1))
    positions[-1] = 0

    storage = k_cache.as_strided((k_cache.shape[0] * k_cache.stride(0),), (1,))
    expected = storage.view(torch.uint8).cpu().clone()
    expected_cache = expected.view(k_cache.dtype).as_strided(
        k_cache.shape, k_cache.stride()
    )
    reference = cpu_reference_for_vendor(vendor)
    reference(kv, expected_cache, *args[2:])
    description = f"{vendor} {cache_format} native baseline"
    if cache_format == "mxfp8":
        layout = "inline" if vendor in INLINE_MXFP8_VENDORS else "page-tail"
        description += f" (expected {layout} scales)"
    try:
        torch_op(*args)
        actual = storage.view(torch.uint8).cpu()
    except (TypeError, RuntimeError, AssertionError) as exc:
        pytest.fail(
            f"{description} failed to run the cache probe "
            f"({type(exc).__name__}): {exc}"
        )
    mismatches = (actual != expected).nonzero(as_tuple=True)[0]
    if mismatches.numel():
        details = ", ".join(
            f"{offset}: expected 0x{expected[offset].item():02x}, "
            f"got 0x{actual[offset].item():02x}"
            for offset in mismatches[:8].tolist()
        )
        pytest.fail(
            f"{description} wrote {mismatches.numel()} unexpected cache bytes. "
            f"First byte offsets: {details}"
        )


@pytest.mark.parametrize(
    "cache_format", accepted_cache_formats(flaggems_vllm.vendor_name)
)
def test_fused_deepseek_v4_kv_rope_insert(cache_format):
    vendor = flaggems_vllm.vendor_name
    if vendor == "mthreads":
        # Enable the torch.cuda aliases used by the common timing harness.
        import torchada  # noqa: F401

        torch_op = mthreads_native()
    elif vendor == "hygon":
        torch_op = hygon_native()
    else:
        torch_op = native(
            flaggems_vllm.device, vendor=vendor, cache_format=cache_format
        )

    if torch_op is not None and not base.Config.query:
        _check_native_cache_layout(torch_op, vendor, cache_format)

    torch.manual_seed(0)
    bench = FusedDeepseekV4KVRopeInsertBenchmark(cache_format, torch_op)
    bench.run()

    # All cache formats use BF16 KV input. The report expects one group per dtype.
    groups = TEST_RESULTS.get(OP_NAME, {}).get("details", [])
    if len(groups) > 1:
        update_result(OP_NAME, groups.pop(), merge_by_dtype=True)
