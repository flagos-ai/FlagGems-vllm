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

from functools import lru_cache
from itertools import accumulate
from pathlib import Path
from typing import Tuple

import pytest
import torch
import yaml

import flaggems_vllm
from tests.accuracy_utils import gems_assert_close
from tools.benchmark_metax_int8_real_shapes import build, read_captured_shape

from . import base
from . import conftest as benchmark_config
from .consts import BenchLevel
from .test_flash_attn_varlen_func import FlashAttnVarlenBenchmark

try:
    from vllm.vllm_flash_attn.flash_attn_interface import (
        flash_attn_varlen_func as vllm_flash_attn_varlen_func,
    )
    from vllm.vllm_flash_attn.flash_attn_interface import (
        get_scheduler_metadata,
        is_fa_version_supported,
    )
except ImportError:
    vllm_flash_attn_varlen_func = None
    get_scheduler_metadata = None
    is_fa_version_supported = None

DESCALE_BLOCK = 128

vendor_name = flaggems_vllm.vendor_name


class FlashAttnVarlenInt8Benchmark(FlashAttnVarlenBenchmark):
    """Standard workloads and captured INT8 requests using the benchmark runner."""

    DEFAULT_SHAPE_FILES = str(Path(__file__).with_name("core_shapes.yaml"))

    def get_latency(self, op, *args, **kwargs):
        # Inherit the shared per-call NPU profiler timer from base.Benchmark
        # rather than FlashAttnVarlenBenchmark's host-event do_bench override,
        # which includes Python/ACL launch gaps on short INT8 attention calls.
        return base.Benchmark.get_latency(self, op, *args, **kwargs)

    def set_shapes(self, shape_file_path=None):
        self.captured_shapes = []
        default_path = Path(self.DEFAULT_SHAPE_FILES)
        path = Path(shape_file_path) if shape_file_path else default_path
        is_default = path.resolve() == default_path.resolve()
        self.shapes = []
        if is_default and vendor_name in ("hygon", "thead"):
            super().set_shapes(str(path))
            if vendor_name == "thead":
                return
            self.shapes = [
                (*shape[:5], *self.page_layout(shape[1]), *shape[7:])
                for shape in self.shapes
            ]
            if (
                benchmark_config.Config.bench_level == BenchLevel.CORE
                or benchmark_config.Config.query
            ):
                return

        if vendor_name == "thead":
            with path.open() as stream:
                data = yaml.safe_load(stream)
            if isinstance(data, list):
                entries = data
            else:
                entries = data["FlashAttnVarlenInt8Benchmark"]["captured_shapes"]
            # A shape may occur in several capture sources. Merge before ranking.
            merged = {}
            for index, entry in enumerate(entries):
                read_captured_shape(entry)
                key = (entry["labels"], tuple(entry["shape"]))
                if key in merged:
                    merged[key]["count"] += entry["count"]
                else:
                    merged[key] = dict(entry, index=entry.get("index", index))
            self.captured_shapes = sorted(
                merged.values(), key=lambda entry: (-entry["count"], entry["index"])
            )
            if benchmark_config.Config.bench_level == BenchLevel.CORE:
                self.captured_shapes = self.captured_shapes[:10]
            return

        # vllm/benchmarks/attention_benchmarks/configs/standard_attention.yaml
        # Each group is (request count, query length, total KV length).
        # Preserve historical D128 coverage on the other backends.
        workloads = [
            ((1, 512, 512),),
            ((1, 2048, 2048),),
            ((1, 4096, 4096),),
            ((1, 8192, 8192),),
            ((8, 1, 1024),),
            ((16, 1, 2048),),
            ((32, 1, 1024),),
            ((64, 1, 4096),),
            ((2, 2048, 2048), (8, 1, 1024)),
            ((4, 1024, 1024), (16, 1, 2048)),
            ((2, 4096, 4096), (32, 1, 1024)),
            ((16, 2, 1024),),
            ((16, 4, 1024),),
            ((16, 8, 1024),),
            ((32, 4, 2048),),
            ((8, 8, 4096),),
            ((1, 1024, 2048),),
            ((2, 1024, 4096),),
        ]
        configs = [(32, 8, 128, groups) for groups in workloads]
        if vendor_name == "hygon":
            with path.open() as stream:
                extra = yaml.safe_load(stream)[self.op_name]["shapes"]
            # Explicit shape files define the entire requested workload.
            configs = extra + configs if is_default else extra

        for heads, kv_heads, head_dim, groups in configs:
            qlens = tuple(q for count, q, kv in groups for _ in range(count))
            klens = tuple(kv for count, q, kv in groups for _ in range(count))
            cuq = (0, *accumulate(qlens))
            page_size, pages = self.page_layout(klens)
            self.shapes.append(
                (cuq, klens, heads, kv_heads, head_dim, page_size, pages, False, None)
            )

    @staticmethod
    def page_layout(kv_lengths: Tuple[int, ...]) -> Tuple[int, int]:
        # Sequential tables need whole pages per row, even for short requests.
        page_size = 64 if vendor_name == "hygon" else 16
        width = (max(kv_lengths) + page_size - 1) // page_size
        return page_size, len(kv_lengths) * width

    def flash_attn_varlen_input_fn(self, config, dtype, device):
        args = list(super().flash_attn_varlen_input_fn(config, dtype, device))
        if vendor_name == "thead":
            return tuple(args)
        # Match vLLM runner._build_common_attn_metadata: distinct sequential
        # cache blocks per request, including unused slots for shorter requests.
        batch = len(config[1])
        # The parent may repage the KV cache after reading the workload config.
        num_blocks = args[1].shape[0]
        args[17] = torch.arange(num_blocks, dtype=torch.int32, device=device).reshape(
            batch, -1
        )
        return tuple(args)

    def get_input_iter(self, dtype):
        if vendor_name in ("hygon", "metax", "thead"):
            torch.manual_seed(0)
        for bf16_args in super().get_input_iter(dtype):
            q, k, v = bf16_args[:3]
            batch = bf16_args[4].numel() - 1
            if vendor_name == "metax":
                # vLLM prepares cumulative KV lengths before attention timing.
                bf16_args = list(bf16_args)
                bf16_args[6] = torch.cat(
                    (
                        bf16_args[4].new_zeros(1),
                        bf16_args[7].cumsum(0, dtype=torch.int32),
                    )
                )
            if vendor_name == "thead":
                # vLLM creates scheduler metadata before attention. Exclude its
                # creation and input quantization from both timed calls.
                scheduler_metadata = get_scheduler_metadata(
                    batch_size=batch,
                    max_seqlen_q=bf16_args[3],
                    max_seqlen_k=bf16_args[5],
                    num_heads_q=q.shape[-2],
                    num_heads_kv=k.shape[-2],
                    headdim=q.shape[-1],
                    cache_seqlens=bf16_args[7],
                    qkv_dtype=dtype,
                    cu_seqlens_q=bf16_args[4],
                    page_size=k.shape[1],
                    causal=bf16_args[11],
                    window_size=bf16_args[12] or (-1, -1),
                    num_splits=0,
                )
                metadata_kwargs = {"scheduler_metadata": scheduler_metadata}
            else:
                metadata_kwargs = {}
            bf16_args = (
                *bf16_args[:-1],
                dict(bf16_args[-1], **metadata_kwargs),
            )
            quantized, descales, dequantized = [], [], []
            for x, max_len in ((q, bf16_args[3]), (k, bf16_args[5]), (v, bf16_args[5])):
                # A head-wise scale shared by logical blocks also handles shared
                # physical cache pages in the upstream random block tables.
                axes = tuple(i for i in range(x.ndim) if i != x.ndim - 2)
                scale = x.float().abs().amax(axes).clamp_min(1e-8) / 127
                quantized.append(
                    (x.float() / scale[:, None]).round().clamp(-127, 127).to(torch.int8)
                )
                dequantized.append((quantized[-1].float() * scale[:, None]).to(dtype))
                descales.append(
                    scale[None, :, None].expand(
                        batch, x.shape[-2], -(-max_len // DESCALE_BLOCK)
                    )
                )
            int8_args = list(bf16_args)
            if vendor_name == "metax":
                int8_args[6] = None
            int8_args[:3] = quantized
            int8_args[19] = torch.empty_like(q)
            backend_kwargs = (
                {"scheduler_metadata": None, "fa_version": 2}
                if vendor_name == "thead"
                else {}
            )
            int8_args[-1] = dict(
                bf16_args[-1],
                q_descale=descales[0],
                k_descale=descales[1],
                v_descale=descales[2],
                **backend_kwargs,
            )
            int8_args = tuple(int8_args)
            # Check the same quantized values, separating kernel error from
            # input quantization error. Timing still uses the original BF16 inputs.
            reference_args = (*dequantized, *bf16_args[3:])
            if vendor_name == "ascend":
                page = k.shape[1]
                metadata = dict(
                    bf16_args[-1],
                    q_cum=bf16_args[4][1:].cpu().tolist(),
                    k_cum=bf16_args[7].cpu().tolist(),
                    block_size=page,
                    fia_scale=bf16_args[10],
                )
                baseline = _fia(
                    dequantized[0],
                    dequantized[1].permute(0, 2, 1, 3).contiguous(),
                    dequantized[2].permute(0, 2, 1, 3).contiguous(),
                    bf16_args[17],
                    metadata["q_cum"],
                    metadata["k_cum"],
                    page,
                    metadata["fia_scale"],
                )
                bf16_args = (
                    q,
                    k.permute(0, 2, 1, 3).contiguous(),
                    v.permute(0, 2, 1, 3).contiguous(),
                    *bf16_args[3:-1],
                    metadata,
                )
            elif vendor_name == "thead":
                baseline = _varlen_fa3_baseline(reference_args, int8_args)
            else:
                baseline = _varlen_bf16_baseline(reference_args, int8_args)
            actual = _varlen_int8(bf16_args, int8_args)
            gems_assert_close(
                actual,
                baseline,
                dtype=actual.dtype,
                atol=0.15 if vendor_name == "metax" else 0.03,
                rtol=(
                    0.01
                    if vendor_name == "metax"
                    else (0.03 if vendor_name == "thead" else None)
                ),
            )
            yield bf16_args, int8_args

        for entry in self.captured_shapes:
            captured = build(entry, entry["index"], torch)
            dims = captured["d"]
            metadata = get_scheduler_metadata(
                batch_size=len(captured["qlens"]),
                max_seqlen_q=dims["max_seqlen_q"],
                max_seqlen_k=dims["max_seqlen_k"],
                num_heads_q=dims["q_dim1"],
                num_heads_kv=dims["k_dim2"],
                headdim=dims["q_dim2"],
                cache_seqlens=captured["used"],
                qkv_dtype=dtype,
                cu_seqlens_q=captured["cuq"],
                page_size=dims["k_dim1"],
                causal=bool(dims["causal"]),
                num_splits=dims["num_splits"],
            )
            # Keep captured bounds and split hints independent of actual lengths.
            common = (
                dims["max_seqlen_q"],
                captured["cuq"],
                dims["max_seqlen_k"],
                None,
                captured["used"],
                None,
                0.0,
                dims["q_dim2"] ** -0.5,
                bool(dims["causal"]),
                (-1, -1),
                0.0,
                None,
                False,
                False,
                captured["table"],
                False,
            )
            output = torch.empty_like(captured["bf16"][0])
            options = dict(scheduler_metadata=metadata, num_splits=dims["num_splits"])
            bf16_args = (
                *captured["bf16"],
                *common,
                torch.empty_like(output),
                options,
            )
            int8_args = (
                *captured["qkv"],
                *common,
                output,
                dict(
                    options,
                    q_descale=captured["descales"][0],
                    k_descale=captured["descales"][1],
                    v_descale=captured["descales"][2],
                    fa_version=2,
                ),
            )
            gems_assert_close(
                _varlen_int8(bf16_args, int8_args),
                _varlen_fa3_baseline(bf16_args, int8_args),
                dtype=dtype,
                atol=0.15 if vendor_name == "metax" else 0.03,
                rtol=0.01 if vendor_name == "metax" else 0.03,
            )
            # Record counts and exact vectors through Benchmark.record_shapes.
            yield bf16_args, int8_args, {
                "capture": {
                    "index": entry["index"],
                    "count": entry["count"],
                    "qlens": captured["qlens"],
                    "klens": captured["klens"],
                    "num_splits": dims["num_splits"],
                }
            }


@lru_cache(maxsize=1)
def _causal_mask(device):
    return torch.triu(torch.ones(2048, 2048, device=device), diagonal=1).to(torch.int8)


def _fia(query, key, value, table, q_cum, k_cum, block_size, scale):
    import torch_npu

    output, _ = torch_npu.npu_fused_infer_attention_score(
        query=query,
        key=key,
        value=value,
        atten_mask=_causal_mask(query.device),
        block_table=table,
        input_layout="TND",
        block_size=block_size,
        actual_seq_lengths=q_cum,
        actual_seq_lengths_kv=k_cum,
        num_key_value_heads=key.shape[1],
        num_heads=query.shape[1],
        scale=scale,
        sparse_mode=3,
    )
    return output


def _varlen_ascend_baseline(bf16_args, _int8_args):
    query, key, value = bf16_args[:3]
    meta = bf16_args[-1]
    return _fia(
        query,
        key,
        value,
        bf16_args[17],
        meta["q_cum"],
        meta["k_cum"],
        meta["block_size"],
        meta["fia_scale"],
    )


def _varlen_bf16_baseline(bf16_args, int8_args):
    if vendor_name == "metax":
        from vllm_metax.v1.attention.backends.fa_utils import flash_attn_varlen_func

        return flash_attn_varlen_func(
            *bf16_args[:3],
            cu_seqlens_q=bf16_args[4],
            cu_seqlens_k=bf16_args[6],
            max_seqlen_q=bf16_args[3],
            max_seqlen_k=bf16_args[5],
            dropout_p=bf16_args[9],
            softmax_scale=bf16_args[10],
            causal=bf16_args[11],
            window_size=tuple(bf16_args[12]),
            softcap=float(bf16_args[13]),
            alibi_slopes=bf16_args[14],
            deterministic=bf16_args[15],
            return_attn_probs=bf16_args[16],
            block_table=bf16_args[17],
        )
    return flaggems_vllm.flash_attn_varlen_func(*bf16_args[:-1], **bf16_args[-1])


def _varlen_fa3_baseline(bf16_args, int8_args, capture=None):
    return vllm_flash_attn_varlen_func(
        *bf16_args[:-1],
        scheduler_metadata=bf16_args[-1]["scheduler_metadata"],
        num_splits=bf16_args[-1]["num_splits"],
        fa_version=3,
    )


def _varlen_int8(bf16_args, int8_args, capture=None):
    return flaggems_vllm.flash_attn_varlen_func(*int8_args[:-1], **int8_args[-1])


@pytest.mark.skipif(
    vendor_name not in ("hygon", "thead", "metax", "ascend"),
    reason="INT8 attention backend unavailable",
)
@pytest.mark.flash_attn_varlen_func_w8a8
def test_flash_attn_varlen_func_w8a8_int8():
    if vendor_name == "thead":
        if vllm_flash_attn_varlen_func is None or not is_fa_version_supported(3):
            pytest.skip("PPU vLLM FA3 is unavailable")
        print("Baseline: vLLM BF16 FA3; scheduler setup and quantization excluded.")
        baseline = _varlen_fa3_baseline
    elif vendor_name == "ascend":
        print("Baseline: vLLM-Ascend BF16 FIA; input quantization excluded.")
        baseline = _varlen_ascend_baseline
    elif vendor_name == "metax":
        print("Baseline: vLLM-MetaX BF16 FA2; metadata and quantization excluded.")
        baseline = _varlen_bf16_baseline
    else:
        print(
            "Baseline: FlagGems-vllm BF16; input quantization is excluded from timing."
        )
        baseline = _varlen_bf16_baseline
    bench = FlashAttnVarlenInt8Benchmark(
        op_name="flash_attn_varlen_func_w8a8",
        torch_op=baseline,
        gems_op=_varlen_int8,
        dtypes=[torch.bfloat16],
    )
    bench.base_variant = "int8"
    bench.run()
