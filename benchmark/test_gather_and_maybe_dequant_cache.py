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
"""Benchmark for the MLA cache gather (auto and FP8 dequantizing) kernel."""

import math

import pytest
import torch

import flaggems_vllm

from . import base, consts

device = flaggems_vllm.device
_device_module = getattr(torch, device, None)
_HAS_DEVICE = _device_module is not None and _device_module.is_available()


def run_vllm_benchmark(bench):
    original_str = base.BenchmarkResult.__str__

    def vllm_str(result):
        return (
            original_str(result)
            .replace("Torch Latency (ms)", "vLLM Latency (ms)")
            .replace("Torch GBPS ", "vLLM GBPS ")
        )

    base.BenchmarkResult.__str__ = vllm_str
    try:
        bench.run()
    finally:
        base.BenchmarkResult.__str__ = original_str


def load_vllm_op():
    """Return the vLLM native baseline, or None when it is unavailable."""
    try:
        import vllm._custom_ops as ops
    except Exception:
        return None
    if not hasattr(ops, "gather_and_maybe_dequant_cache"):
        return None

    def vllm_gather(
        src_cache,
        dst,
        block_table,
        cu_seq_lens,
        token_to_seq,
        num_tokens,
        kv_cache_dtype,
        scale,
        seq_starts=None,
    ):
        ops.gather_and_maybe_dequant_cache(
            src_cache,
            dst,
            block_table,
            cu_seq_lens,
            token_to_seq,
            num_tokens,
            kv_cache_dtype,
            scale,
            seq_starts,
        )

    return vllm_gather


def torch_gather_and_maybe_dequant_ref(
    src_cache,
    dst,
    block_table,
    cu_seq_lens,
    token_to_seq,
    num_tokens,
    kv_cache_dtype,
    scale,
    seq_starts=None,
):
    """Torch baseline for the equal-length workloads built below."""
    del token_to_seq
    block_size = src_cache.size(1)
    num_reqs = cu_seq_lens.numel() - 1
    if num_reqs == 0 or num_tokens == 0:
        return
    positions = torch.arange(num_tokens, dtype=torch.long, device=dst.device)
    seq_lens = cu_seq_lens[1:].long() - cu_seq_lens[:-1].long()
    req = positions // seq_lens[0]
    token_offset = positions % seq_lens[0]
    starts = (
        seq_starts.long()
        if seq_starts is not None
        else torch.zeros(num_reqs, dtype=torch.long, device=dst.device)
    )
    source_pos = starts[req] + token_offset
    logical_block = source_pos // block_size
    physical_block = block_table[req, logical_block].long()
    values = src_cache[physical_block, source_pos % block_size]
    if kv_cache_dtype != "auto":
        fp8_dtype = (
            torch.float8_e5m2 if kv_cache_dtype == "fp8_e5m2" else torch.float8_e4m3fn
        )
        values = values.view(fp8_dtype).float() * scale
    dst.copy_(values.to(dst.dtype))


def make_metadata(shape, device):
    batch_size, seq_len, block_size, _, kv_dtype = shape[:5]
    start_offset = shape[5] if len(shape) > 5 else 0
    seq_lens = torch.full((batch_size,), seq_len, dtype=torch.int32, device=device)
    cu_seq_lens = torch.zeros(batch_size + 1, dtype=torch.int32, device=device)
    cu_seq_lens[1:] = torch.cumsum(seq_lens, dim=0)
    blocks_per_seq = math.ceil((start_offset + seq_len) / block_size)
    block_table = torch.arange(
        batch_size * blocks_per_seq, dtype=torch.int32, device=device
    ).view(batch_size, blocks_per_seq)
    seq_starts = None
    if start_offset:
        seq_starts = torch.full(
            (batch_size,), start_offset, dtype=torch.int32, device=device
        )
    return (
        block_table,
        cu_seq_lens,
        seq_starts,
        batch_size * blocks_per_seq,
        int(cu_seq_lens[-1].item()),
        kv_dtype,
    )


class GatherAndMaybeDequantCacheBenchmark(base.Benchmark):
    def __init__(self, torch_op):
        super().__init__(
            op_name="gather_and_maybe_dequant_cache",
            torch_op=torch_op,
            dtypes=[torch.bfloat16],
            is_inplace=True,
        )
        self.set_gems(flaggems_vllm.gather_and_maybe_dequant_cache)
        self.shape_desc = (
            "batch_size, seq_len, block_size, entry_size, kv_cache_dtype"
            "[, seq_starts]"
        )

    def set_shapes(self, shape_file_path=None):
        # The primary production path is FP8 E4M3 -> BF16 for MLA caches with
        # entry_size 576. Shapes span short decode/prefill chunks through
        # multi-thousand-token chunks, plus the auto-copy path and the other
        # supported MLA entry sizes. A final six-field shape exercises
        # seq_starts, which shifts the source by one 64-token block.
        self.shapes = [
            (1, 1024, 64, 576, "fp8"),
            (8, 512, 16, 576, "fp8"),
            (16, 1024, 16, 576, "fp8"),
            (32, 512, 16, 576, "fp8"),
            (64, 256, 16, 576, "fp8"),
            (8, 4096, 16, 576, "fp8"),
            (16, 1024, 16, 576, "auto"),
            (16, 1024, 16, 512, "fp8"),
            (16, 1024, 16, 320, "fp8"),
            (16, 1024, 16, 576, "fp8", 64),
        ]
        if (
            base.Config.bench_level == consts.BenchLevel.COMPREHENSIVE
            and not base.Config.query
        ):
            self.shapes = self.shapes + self.set_more_shapes()

    def set_more_shapes(self):
        """Extra coverage for the comprehensive benchmark level.

        The core shapes cover the production FP8 576-column path, the auto and
        other-entry-size paths, and one seq_starts case.  This list adds the
        missing axes: small numbers of tokens, batch sizes up to the large
        decode batches used by adjacent cache benchmarks, power-of-two token
        bucket boundaries, larger block sizes, FP8 E5M2/auto variants, and
        block-aligned seq_starts offsets.
        """
        return [
            # Few-token / large-batch decode shapes.
            (1, 1, 16, 576, "fp8"),
            (8, 16, 16, 576, "fp8"),
            (32, 32, 16, 576, "fp8"),
            (64, 64, 16, 576, "fp8"),
            (128, 128, 16, 576, "fp8"),
            (256, 64, 16, 576, "fp8"),
            (512, 32, 16, 576, "fp8"),
            (256, 128, 16, 576, "fp8"),
            # Around boundary values of the token-bucket cache key.
            (1, 4095, 16, 576, "fp8"),
            (1, 4097, 16, 576, "fp8"),
            (8, 1024, 16, 576, "fp8"),
            (8, 1025, 16, 576, "fp8"),
            (1, 16385, 16, 576, "fp8"),
            (1, 32769, 16, 576, "fp8"),
            (1, 65537, 16, 576, "fp8"),
            # Longer prefill-like context chunks.
            (4, 4096, 16, 576, "fp8"),
            (8, 8192, 16, 576, "fp8"),
            (16, 8192, 16, 576, "fp8"),
            (32, 2048, 16, 576, "fp8"),
            (64, 1024, 16, 576, "fp8"),
            (128, 512, 16, 576, "fp8"),
            # Larger KV-cache page sizes.
            (16, 1024, 32, 576, "fp8"),
            (16, 1024, 64, 576, "fp8"),
            (16, 1024, 128, 576, "fp8"),
            (16, 1024, 256, 576, "fp8"),
            # Tail-entry and tail-64 coverage at non-core token counts.
            (8, 4096, 16, 320, "fp8"),
            (8, 4096, 16, 512, "fp8"),
            (64, 256, 16, 320, "fp8"),
            (64, 256, 16, 512, "fp8"),
            # Other KV cache types on the auto and E5M2 paths.
            (16, 1024, 16, 576, "fp8_e5m2"),
            (8, 4096, 16, 576, "fp8_e5m2"),
            (16, 1024, 16, 320, "fp8_e5m2"),
            (16, 1024, 16, 512, "auto"),
            (16, 1024, 16, 320, "auto"),
            (8, 4096, 16, 576, "auto"),
            # Non-zero, block-aligned seq_starts offsets.
            (16, 1024, 16, 576, "fp8", 16),
            (16, 1024, 16, 576, "fp8", 128),
            (32, 512, 16, 576, "fp8", 256),
            (8, 512, 64, 576, "fp8", 64),
            (8, 4096, 16, 576, "fp8", 128),
            (16, 1024, 16, 576, "auto", 64),
            (16, 1024, 16, 320, "fp8", 16),
            (16, 1024, 16, 512, "fp8", 16),
        ]

    def set_more_metrics(self):
        return ["gbps"]

    def get_gbps(self, args, latency=None):
        if latency is None:
            return None
        (
            src_cache,
            dst,
            block_table,
            cu_seq_lens,
            token_to_seq,
            num_tokens,
        ) = args
        kv_cache_dtype = self._current_kv_dtype
        entry_size = dst.size(1)
        if kv_cache_dtype == "auto":
            src_bytes = num_tokens * entry_size * src_cache.element_size()
        else:
            src_bytes = num_tokens * entry_size
        dst_bytes = num_tokens * entry_size * dst.element_size()
        metadata = (
            block_table.numel() + cu_seq_lens.numel() + token_to_seq.numel()
        ) * block_table.element_size()
        if self._current_has_seq_starts:
            metadata += block_table.size(0) * block_table.element_size()
        return (src_bytes + dst_bytes + metadata) * 1e-9 / (latency * 1e-3)

    def get_input_iter(self, dtype):
        for shape in self.shapes:
            (
                block_table,
                cu_seq_lens,
                seq_starts,
                num_blocks,
                num_tokens,
                kv_dtype,
            ) = make_metadata(shape, self.device)
            block_size, entry_size = shape[2], shape[3]
            if kv_dtype == "auto":
                src_cache = torch.randn(
                    (num_blocks, block_size, entry_size),
                    dtype=dtype,
                    device=self.device,
                )
                scale = torch.tensor(0.05, dtype=torch.float32, device=self.device)
            else:
                src_cache = (
                    torch.randn(
                        (num_blocks, block_size, entry_size),
                        dtype=torch.float16,
                        device=self.device,
                    )
                    .to(torch.float8_e4m3fn)
                    .view(torch.uint8)
                )
                scale = torch.tensor(0.05, dtype=torch.float32, device=self.device)
            dst = torch.empty((num_tokens, entry_size), dtype=dtype, device=self.device)
            token_to_seq = torch.zeros(
                num_tokens, dtype=torch.int32, device=self.device
            )
            self._current_kv_dtype = kv_dtype
            self._current_has_seq_starts = seq_starts is not None
            yield (
                src_cache,
                dst,
                block_table,
                cu_seq_lens,
                token_to_seq,
                num_tokens,
                {
                    "kv_cache_dtype": kv_dtype,
                    "scale": scale,
                    "seq_starts": seq_starts,
                },
            )


@pytest.mark.skipif(
    not _HAS_DEVICE or flaggems_vllm.vendor_name != "nvidia",
    reason="gather_and_maybe_dequant_cache is currently NVIDIA-only",
)
@pytest.mark.gather_and_maybe_dequant_cache
def test_gather_and_maybe_dequant_cache_benchmark():
    native_op = load_vllm_op()
    if native_op is not None:
        run_vllm_benchmark(GatherAndMaybeDequantCacheBenchmark(native_op))
    else:
        GatherAndMaybeDequantCacheBenchmark(torch_gather_and_maybe_dequant_ref).run()
