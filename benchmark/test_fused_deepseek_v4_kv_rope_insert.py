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

import importlib
import warnings

import pytest
import torch

import flaggems_vllm

from . import base

OP_NAME = "fused_deepseek_v4_kv_rope_insert"
VENDOR = flaggems_vllm.vendor_name
VLLM_NATIVE_VENDORS = {"nvidia", "thead", "metax"}

# Vendor-specific baseline imports
vllm_ops = None
rope_kv_insert = None
rope_kv_insert_supported = None
lightop_insert = None

try:
    if VENDOR in VLLM_NATIVE_VENDORS:
        vllm_ops = importlib.import_module("vllm._custom_ops")
    elif VENDOR == "mthreads":
        # The common timing harness uses torch.cuda aliases.
        import torchada  # noqa: F401
        from vllm_musa.kernels.deepseek_v4_rope_kv_insert import (
            rope_kv_insert,
            rope_kv_insert_supported,
        )
    elif VENDOR == "hygon":
        from lightop import op as lightop_ops

        lightop_insert = lightop_ops.fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert
except (ImportError, AttributeError, RuntimeError, OSError):
    pass


# Vendor capabilities
def _vllm_native_usable():
    if vllm_ops is None or not callable(getattr(torch.ops._C, OP_NAME, None)):
        return False
    if torch.device(flaggems_vllm.device).type == "cuda":
        try:
            return torch._C._dispatch_has_kernel_for_dispatch_key(
                f"_C::{OP_NAME}", "CUDA"
            )
        except (AttributeError, RuntimeError, TypeError):
            # Older PyTorch versions may lack the dispatch query.
            return True
    return True


def _get_cache_formats():
    if VENDOR in ("hygon", "mthreads"):
        return ("packed_v4",)
    return ("bf16", "fp8", "packed_v4", "mxfp8")


# Inputs
def _cache_spec(cache_format):
    return {
        "bf16": (torch.bfloat16, 512),
        "fp8": (torch.float8_e4m3fn, 512),
        "packed_v4": (torch.uint8, 584),
        "mxfp8": (torch.uint8, 528),
    }[cache_format]


def _make_inputs(num_tokens, num_insert, block_size, cache_format, dtype, device):
    cache_dtype, width = _cache_spec(cache_format)
    kv = torch.randn(num_tokens, 512, dtype=dtype, device=device)
    num_blocks = (num_insert + block_size - 1) // block_size + 1
    itemsize = 2 if cache_dtype == torch.bfloat16 else 1
    # Initialize the storage as bytes to avoid an FP8 cast.
    cache = (
        torch.zeros(
            (num_blocks, block_size * width * itemsize),
            dtype=torch.uint8,
            device=device,
        )
        .view(cache_dtype)
        .view(num_blocks, block_size, width)
    )
    slots = torch.randperm(num_insert, dtype=torch.int64, device=device)
    if num_insert > 1:
        slots[-1] = -1
    positions = torch.arange(num_tokens, dtype=torch.int64, device=device)
    angles = (
        positions.float()[:, None]
        * (10000.0 ** (-torch.arange(0, 64, 2, device=device).float() / 64))[None, :]
    )
    cos_sin = torch.cat((angles.cos(), angles.sin()), dim=-1)
    scale = (
        torch.tensor([0.5], dtype=torch.float32, device=device)
        if cache_format == "fp8"
        else None
    )
    return (
        kv,
        cache,
        slots,
        positions,
        cos_sin,
        block_size,
        scale,
        cache_format == "mxfp8",
    )


# Vendor-native baselines
def _vllm_native_op(*args):
    return torch.ops._C.fused_deepseek_v4_kv_rope_insert(*args)


def _mthreads_vllm_op(
    kv,
    k_cache,
    slot_mapping,
    position_ids,
    cos_sin_cache,
    cache_block_size,
    fp8_scale=None,
    kv_mxfp8=False,
):
    count = slot_mapping.numel()
    q = torch.empty((count, 0, 512), dtype=kv.dtype, device=kv.device)
    rows, positions = kv[:count], position_ids[:count]
    if not rope_kv_insert_supported(
        q,
        rows,
        k_cache,
        slot_mapping,
        positions,
        cos_sin_cache,
        cache_block_size,
        0,
    ):
        raise NotImplementedError("the vLLM-MUSA writer rejected this input")
    rope_kv_insert(
        q,
        rows,
        k_cache,
        slot_mapping,
        positions,
        cos_sin_cache,
        1e-6,
        cache_block_size,
        0,
        False,
    )


def _hygon_vllm_op(
    kv,
    k_cache,
    slot_mapping,
    position_ids,
    cos_sin_cache,
    cache_block_size,
    fp8_scale=None,
    kv_mxfp8=False,
):
    count = slot_mapping.numel()
    if count == 0 or cos_sin_cache.shape[0] == 0:
        return
    # LightOp may read RoPE angles even for a skipped slot.
    positions = torch.where(slot_mapping >= 0, position_ids[:count], 0)
    q = torch.empty((count, 0, 512), dtype=kv.dtype, device=kv.device)
    pages = k_cache.as_strided(
        (k_cache.shape[0], cache_block_size * k_cache.shape[-1]),
        (k_cache.stride(0), 1),
    )
    lightop_insert(
        q,
        kv[:count],
        pages,
        slot_mapping,
        positions,
        cos_sin_cache,
        1e-6,
        cache_block_size,
    )


def _get_baseline_op():
    if VENDOR in VLLM_NATIVE_VENDORS:
        return _vllm_native_op if _vllm_native_usable() else None
    if VENDOR == "mthreads":
        if callable(rope_kv_insert) and callable(rope_kv_insert_supported):
            return _mthreads_vllm_op
    if VENDOR == "hygon" and callable(lightop_insert):
        return _hygon_vllm_op
    return None


class FusedDeepseekV4KVRopeInsertBenchmark(base.Benchmark):
    def __init__(self, torch_op):
        super().__init__(OP_NAME, torch_op, [torch.bfloat16], is_inplace=True)
        self.set_gems(flaggems_vllm.fused_deepseek_v4_kv_rope_insert)
        self.cache_formats = _get_cache_formats()

    def get_input_iter(self, dtype):
        for cache_format in self.cache_formats:
            torch.manual_seed(0)
            for num_tokens, num_insert, block_size in self.shapes:
                yield _make_inputs(
                    num_tokens, num_insert, block_size, cache_format, dtype, self.device
                )

    def get_latency(self, op, *args, **kwargs):
        # Isolate the in-place writes before timing, including on devices
        # without a native FP8 copy kernel.
        args = list(args)
        args[1] = args[1].view(torch.uint8).clone().view(args[1].dtype)
        return super().get_latency(op, *args, **kwargs)


@pytest.mark.fused_deepseek_v4_kv_rope_insert
def test_fused_deepseek_v4_kv_rope_insert():
    baseline_op = _get_baseline_op()
    if baseline_op is None:
        warnings.warn(
            f"Baseline op of current platform: {VENDOR} can't be loaded. "
            "There will be `N/A` outputs in some columns."
        )
    bench = FusedDeepseekV4KVRopeInsertBenchmark(baseline_op)
    bench.run()
