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

"""Shared case registry and torch golden reference for the compressor operator.

The case registry, input builders and torch golden reference are migrated
from the source operator repository.

The golden implementation is test-only; it must never be imported by
production code.
"""

from __future__ import annotations

import importlib.metadata
from dataclasses import dataclass
from itertools import accumulate
from types import SimpleNamespace
from typing import Any, Iterable, Optional

import torch
from packaging.version import Version

# ---------------------------------------------------------------------------
# Case registry
# ---------------------------------------------------------------------------

CASE_SPECS = {
    "Prefill0": (1, 4096, 8192, 512, 128, 64, 4, 2, 0),
    "Prefill1": (1, 4096, 8192, 128, 128, 64, 4, 2, 0),
    "Prefill2": (1, 4096, 8192, 512, 128, 64, 128, 1, 0),
    "Prefill0_b2": (2, 4096, 4096, 512, 128, 64, 4, 2, 0),
    "Prefill1_b2": (2, 4096, 4096, 128, 128, 64, 4, 2, 0),
    "Prefill2_b2": (2, 4096, 4096, 512, 128, 64, 128, 1, 0),
    "Prefill0_b2_rank3": (2, 4096, 4096, 512, 128, 64, 4, 2, 0),
    "Prefill1_b2_rank3": (2, 4096, 4096, 128, 128, 64, 4, 2, 0),
    "Prefill2_b2_rank3": (2, 4096, 4096, 512, 128, 64, 128, 1, 0),
    "prefill_b8_concurrency": (8, 4096, 1024, 512, 128, 64, 4, 2, 0),
    "prefill_b32_concurrency": (32, 4096, 320, 512, 128, 64, 4, 2, 0),
    "prefill_b2_chunk_tail": (
        2,
        4096,
        (2944, 7296),
        512,
        128,
        64,
        4,
        2,
        (128128, 117888),
    ),
    "decode0_start8195": (1, 4096, 1, 512, 128, 64, 4, 2, 8195),
    "decode1_start8195": (1, 4096, 1, 128, 128, 64, 4, 2, 8195),
    "decode2_start8195": (1, 4096, 1, 512, 128, 64, 128, 1, 8195),
    "decode3": (8, 4096, 3, 512, 128, 64, 4, 2, 8193),
    "decode4_start8193": (8, 4096, 3, 128, 128, 64, 4, 2, 8193),
    "decode5": (8, 4096, 3, 512, 128, 64, 128, 1, 8193),
    "decode0_b32": (32, 4096, 1, 512, 128, 64, 4, 2, 8195),
    "decode3_b32": (32, 4096, 3, 512, 128, 64, 4, 2, 8193),
    "decode5_b32": (32, 4096, 3, 512, 128, 64, 128, 1, 8193),
    "prefill_b1_nonzero_c2": (1, 4096, 1024, 128, 128, 64, 4, 2, 8195),
    "prefill_b1_nonzero_c1": (1, 4096, 1024, 512, 128, 64, 128, 1, 8193),
    "prefill_b2_nonzero_c1": (
        2,
        4096,
        (1024, 1152),
        512,
        128,
        64,
        128,
        1,
        (8193, 12231),
    ),
}

PRODUCTION_CASES = tuple(list(CASE_SPECS)[:21])
REGRESSION_CASES = tuple(list(CASE_SPECS)[21:])
ALL_CASES = PRODUCTION_CASES + REGRESSION_CASES
SCALAR_KEYS = (
    "rope_head_dim",
    "cmp_ratio",
    "coff",
    "norm_eps",
    "rotary_mode",
    "cache_mode",
)


def _per_request_values(value, batch, name):
    values = (value,) * batch if isinstance(value, int) else tuple(value)
    if len(values) != batch:
        raise ValueError(f"{name} must contain {batch} values, got {len(values)}")
    return values


def case_layout(case_name):
    batch, hidden, seq_spec, head_dim, block_size, rope_dim, ratio, coff, start_spec = (
        CASE_SPECS[case_name]
    )
    return (
        batch,
        hidden,
        _per_request_values(seq_spec, batch, "sequence lengths"),
        head_dim,
        block_size,
        rope_dim,
        ratio,
        coff,
        _per_request_values(start_spec, batch, "start positions"),
    )


def _uniform(shape, low, high, dtype, device):
    return (
        torch.rand(shape, dtype=torch.float32, device=device) * (high - low) + low
    ).to(dtype)


def _full_block_table(batch, maximum_position, block_size):
    max_blocks = (maximum_position + block_size - 1) // block_size
    table = torch.arange(1, batch * max_blocks + 1, dtype=torch.int32).reshape(
        batch, max_blocks
    )
    return table, batch * max_blocks + 1


# vllm-ascend reworked compressor AscendC op in v0.28.0rc1 (PR #15845):
# norm_weight/rope_sin/rope_cos must be fp32, while earlier releases only
# accepted bf16/fp16 there.
def ascendc_norm_rope_dtype():
    """dtype for norm_weight/rope_sin/rope_cos that _C_ascend.compressor accepts."""
    try:
        installed = importlib.metadata.version("vllm-ascend")
    except importlib.metadata.PackageNotFoundError:
        return torch.bfloat16
    if Version(installed) >= Version("0.28.0rc1"):
        return torch.float32
    return torch.bfloat16


def make_inputs(case_name, device="npu", seed=42, norm_rope_dtype=None):
    batch, hidden, seq_lens, head_dim, block_size, rope_dim, ratio, coff, starts = (
        case_layout(case_name)
    )
    dtype = torch.bfloat16
    if norm_rope_dtype is None:
        norm_rope_dtype = torch.bfloat16
    total_tokens = sum(seq_lens)
    projection_dim = coff * head_dim
    torch.manual_seed(seed)
    cumulative = torch.tensor((0, *accumulate(seq_lens)), dtype=torch.int32)
    start_pos = torch.tensor(starts, dtype=torch.int32)
    maximum_position = max(start + length for start, length in zip(starts, seq_lens))
    block_table, state_blocks = _full_block_table(batch, maximum_position, block_size)
    rank3 = case_name.endswith("_rank3")
    out_per_batch = (seq_lens[0] + ratio - 1) // ratio
    rope_rows = (
        batch * out_per_batch
        if rank3
        else min(total_tokens, total_tokens // ratio + batch)
    )

    x = _uniform((total_tokens, hidden), -10, 10, dtype, device)
    rope_sin = _uniform((rope_rows, rope_dim), -1, 1, norm_rope_dtype, device)
    rope_cos = _uniform((rope_rows, rope_dim), -1, 1, norm_rope_dtype, device)
    if rank3:
        x = x.reshape(batch, seq_lens[0], hidden)
        rope_sin = rope_sin.reshape(batch, out_per_batch, rope_dim)
        rope_cos = rope_cos.reshape(batch, out_per_batch, rope_dim)

    return {
        "x": x,
        "wkv": _uniform((projection_dim, hidden), -10, 10, dtype, device),
        "wgate": _uniform((projection_dim, hidden), -10, 10, dtype, device),
        "state_cache": _uniform(
            (state_blocks, block_size, 2 * projection_dim),
            -10,
            10,
            torch.float32,
            device,
        ),
        "ape": _uniform((ratio, projection_dim), -10, 10, torch.float32, device),
        "norm_weight": _uniform((head_dim,), -10, 10, norm_rope_dtype, device),
        "rope_sin": rope_sin,
        "rope_cos": rope_cos,
        "state_block_table": block_table.to(device=device),
        "cu_seqlens": None if rank3 else cumulative.to(device=device),
        "seqused": None,
        "start_pos": start_pos.to(device=device),
        "rope_head_dim": rope_dim,
        "cmp_ratio": ratio,
        "coff": coff,
        "norm_eps": 1e-6,
        "rotary_mode": 2,
        "cache_mode": 1,
    }


def ascendc_th_inputs(inputs):
    """Use the TH-only AscendC binary for full, aligned BSH test cases."""
    x = inputs["x"]
    if x.ndim != 3:
        return inputs
    batch, length, hidden = x.shape
    ratio = inputs["cmp_ratio"]
    if length % ratio or inputs["seqused"] is not None:
        raise ValueError("TH comparison requires full, group-aligned sequences")

    tokens = batch * length
    rows = min(tokens, tokens // ratio + batch)
    packed = dict(inputs)
    packed["x"] = x.view(tokens, hidden)
    packed["cu_seqlens"] = torch.tensor(
        [i * length for i in range(batch + 1)], dtype=torch.int32, device=x.device
    )
    for key in ("rope_sin", "rope_cos"):
        rope = inputs[key].flatten(0, 1)
        packed[key] = torch.nn.functional.pad(rope, (0, 0, 0, rows - rope.shape[0]))
    return packed


def split_operator_inputs(inputs):
    tensors = dict(inputs)
    config = {key: tensors.pop(key) for key in SCALAR_KEYS}
    return tensors, config


def clone_inputs(inputs):
    return {
        key: value.clone() if torch.is_tensor(value) else value
        for key, value in inputs.items()
    }


def valid_output_rows(inputs):
    starts = inputs["start_pos"].cpu().tolist()
    if inputs["x"].dim() == 3:
        batch, seq_len, _ = inputs["x"].shape
        used = [seq_len] * batch
    else:
        cumulative = inputs["cu_seqlens"].cpu().tolist()
        used = [
            cumulative[index + 1] - cumulative[index]
            for index in range(len(cumulative) - 1)
        ]
    return sum(
        _compressed_rows(start, count, inputs["cmp_ratio"])
        for start, count in zip(starts, used)
    )


def _compressed_rows(start, count, ratio):
    return max((int(start) + max(int(count), 0)) // ratio - int(start) // ratio, 0)


# ---------------------------------------------------------------------------
# Torch golden reference (test-only)
# ---------------------------------------------------------------------------


def _as_int_list(value, length: Optional[int] = None, default: int = 0):
    if value is None:
        return [] if length is None else [default] * length
    if torch.is_tensor(value):
        values = value.detach().cpu().reshape(-1).tolist()
    elif isinstance(value, Iterable) and not isinstance(value, (str, bytes)):
        values = list(value)
    else:
        values = [int(value)] if length is None else [int(value)] * length
    values = [int(item) for item in values]
    if length is not None:
        values = (values + [default] * max(length - len(values), 0))[:length]
    return values


def _compressed_group_count(start: int, used: int, cmp_ratio: int) -> int:
    return max(
        (int(start) + max(int(used), 0)) // cmp_ratio - int(start) // cmp_ratio, 0
    )


def _batch_metadata(
    x, rope_sin, state_block_table, cu_seqlens, seqused, start_pos, cmp_ratio
):
    if x.dim() == 3:
        batch, seq_len, _ = x.shape
        token_bases = [index * seq_len for index in range(batch)]
        seq_lens = [seq_len] * batch
        seq_used = (
            _as_int_list(seqused, batch, seq_len) if seqused is not None else seq_lens
        )
        starts = _as_int_list(start_pos, batch, 0)
        out_per_batch = (seq_len + cmp_ratio - 1) // cmp_ratio
        return token_bases, seq_used, starts, batch * out_per_batch, out_per_batch

    total_tokens = x.shape[0]
    if cu_seqlens is not None:
        cumulative = _as_int_list(cu_seqlens)
        batch = max(len(cumulative) - 1, 0)
        token_bases = cumulative[:-1]
        seq_lens = [
            max(cumulative[index + 1] - cumulative[index], 0) for index in range(batch)
        ]
    elif state_block_table is not None:
        batch = int(state_block_table.shape[0])
        if batch != 1:
            raise ValueError(
                "cu_seqlens is required for rank-2 x when batch size is greater than one"
            )
        token_bases, seq_lens = [0], [total_tokens]
    else:
        batch, token_bases, seq_lens = 1, [0], [total_tokens]
    seq_used = _as_int_list(seqused, batch, 0) if seqused is not None else seq_lens
    starts = _as_int_list(start_pos, batch, 0)
    return token_bases, seq_used, starts, int(rope_sin.shape[0]), 0


def _cache_block_id(state_block_table, batch_index, block_index, state_blocks):
    if block_index < 0:
        return None
    if state_block_table is None:
        return block_index if block_index < state_blocks else None
    if block_index >= state_block_table.shape[1]:
        return None
    cache_block = int(state_block_table[batch_index, block_index].item())
    return cache_block if 0 < cache_block < state_blocks else None


def _apply_rope(x, rope_sin, rope_cos, rope_head_dim, rotary_mode):
    if rope_head_dim <= 0:
        return x
    output = x.clone()
    start = x.shape[-1] - rope_head_dim
    rope = x[..., start:]
    sin = rope_sin.to(torch.float32)
    cos = rope_cos.to(torch.float32)
    if rotary_mode == 1:
        half = rope_head_dim // 2
        rotated = torch.cat((-rope[..., half:], rope[..., :half]), dim=-1)
    else:
        even, odd = rope[..., 0::2], rope[..., 1::2]
        rotated = torch.empty_like(rope)
        rotated[..., 0::2] = -odd
        rotated[..., 1::2] = even
    output[..., start:] = rope * cos + rotated * sin
    return output


def compressor_torch(
    x: torch.Tensor,
    wkv: torch.Tensor,
    wgate: torch.Tensor,
    state_cache: torch.Tensor,
    ape: torch.Tensor,
    norm_weight: torch.Tensor,
    rope_sin: torch.Tensor,
    rope_cos: torch.Tensor,
    state_block_table: Optional[torch.Tensor] = None,
    cu_seqlens: Optional[torch.Tensor] = None,
    seqused: Optional[torch.Tensor] = None,
    start_pos: Optional[torch.Tensor] = None,
    rope_head_dim: int = 64,
    cmp_ratio: int = 128,
    coff: int = 1,
    norm_eps: float = 1e-6,
    rotary_mode: int = 2,
    cache_mode: int = 1,
) -> torch.Tensor:
    """Readable PyTorch reference; ``state_cache`` is updated in place."""
    del cache_mode
    hidden_size = x.shape[-1]
    head_dim = int(norm_weight.shape[0])
    projection_dim = coff * head_dim
    token_bases, seq_used, starts, flat_rows, out_per_batch = _batch_metadata(
        x, rope_sin, state_block_table, cu_seqlens, seqused, start_pos, cmp_ratio
    )

    x_2d = x.reshape(-1, hidden_size).to(torch.float32)
    kv_projection = x_2d @ wkv.to(torch.float32).t()
    score_projection = x_2d @ wgate.to(torch.float32).t()
    block_size, state_blocks = int(state_cache.shape[1]), int(state_cache.shape[0])

    for batch_index, (token_base, used, start) in enumerate(
        zip(token_bases, seq_used, starts)
    ):
        for token_index in range(max(int(used), 0)):
            position = int(start) + token_index
            cache_block = _cache_block_id(
                state_block_table, batch_index, position // block_size, state_blocks
            )
            if cache_block is None:
                continue
            block_offset = position % block_size
            state_cache[cache_block, block_offset, :projection_dim] = kv_projection[
                token_base + token_index
            ]
            state_cache[
                cache_block, block_offset, projection_dim : 2 * projection_dim
            ] = score_projection[token_base + token_index] + ape[
                position % cmp_ratio, :projection_dim
            ].to(
                torch.float32
            )

    if x.dim() == 3:
        output = torch.zeros(
            (len(token_bases), out_per_batch, head_dim),
            device=x.device,
            dtype=torch.float32,
        )
        output_bases = [
            batch_index * out_per_batch for batch_index in range(len(token_bases))
        ]
        group_counts = [
            min(_compressed_group_count(start, used, cmp_ratio), out_per_batch)
            for start, used in zip(starts, seq_used)
        ]
    else:
        output = torch.zeros(
            (flat_rows, head_dim), device=x.device, dtype=torch.float32
        )
        output_bases, group_counts, cursor = [], [], 0
        for start, used in zip(starts, seq_used):
            output_bases.append(cursor)
            groups = max(
                min(
                    _compressed_group_count(start, used, cmp_ratio), flat_rows - cursor
                ),
                0,
            )
            group_counts.append(groups)
            cursor += groups

    output_flat = output.reshape(-1, head_dim)
    rope_sin_flat = rope_sin.reshape(-1, rope_head_dim)
    rope_cos_flat = rope_cos.reshape(-1, rope_head_dim)
    large_negative = torch.finfo(torch.float32).min
    for batch_index, (output_base, groups, start) in enumerate(
        zip(output_bases, group_counts, starts)
    ):
        for group_index in range(groups):
            group_start = (
                (int(start) + group_index * cmp_ratio) // cmp_ratio
            ) * cmp_ratio
            kv_rows, score_rows = [], []
            for group_offset in range(cmp_ratio * coff):
                if coff == 1:
                    position, dim_start = group_start + group_offset, 0
                elif group_offset < cmp_ratio:
                    position, dim_start = group_start - cmp_ratio + group_offset, 0
                else:
                    position, dim_start = (
                        group_start + group_offset - cmp_ratio,
                        head_dim,
                    )
                cache_block = _cache_block_id(
                    state_block_table, batch_index, position // block_size, state_blocks
                )
                if cache_block is None or position < 0:
                    kv_rows.append(
                        torch.zeros(head_dim, device=x.device, dtype=torch.float32)
                    )
                    score_rows.append(
                        torch.full(
                            (head_dim,),
                            large_negative,
                            device=x.device,
                            dtype=torch.float32,
                        )
                    )
                    continue
                block_offset = position % block_size
                kv_rows.append(
                    state_cache[
                        cache_block, block_offset, dim_start : dim_start + head_dim
                    ].to(torch.float32)
                )
                score_rows.append(
                    state_cache[
                        cache_block,
                        block_offset,
                        projection_dim
                        + dim_start : projection_dim
                        + dim_start
                        + head_dim,
                    ].to(torch.float32)
                )
            weights = torch.softmax(torch.stack(score_rows), dim=0)
            compressed = torch.sum(weights * torch.stack(kv_rows), dim=0)
            normalized = compressed * torch.rsqrt(
                torch.mean(compressed * compressed) + norm_eps
            )
            normalized = normalized * norm_weight.to(torch.float32)
            row = output_base + group_index
            output_flat[row] = _apply_rope(
                normalized,
                rope_sin_flat[row],
                rope_cos_flat[row],
                rope_head_dim,
                rotary_mode,
            )
    return output.to(dtype=x.dtype)


__all__ = [
    "ALL_CASES",
    "CASE_SPECS",
    "PRODUCTION_CASES",
    "REGRESSION_CASES",
    "clone_inputs",
    "compressor_torch",
    "make_inputs",
    "split_operator_inputs",
    "valid_output_rows",
]


# ---------------------------------------------------------------------------
# Hygon DCU vLLM-DAS DeepSeek-V4 case registry and reference
# ---------------------------------------------------------------------------

_E2M1_LUT = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
_MXFP4_MIN_AMAX = 6.0 * (2.0**-126)


@dataclass(frozen=True)
class DeepSeekV4CompressorCase:
    name: str
    kv_cache_mode: str  # "bf16", "fp8_sparse", "fp8_indexer", "mxfp4_indexer"
    batch_size: int
    seq_lens: tuple[int, ...]
    start_positions: tuple[int, ...]
    hidden_size: int
    head_dim: int
    rope_head_dim: int
    compress_ratio: int
    overlap: bool
    block_size: int = 64
    kv_block_size: int = 64
    pad_tokens: int = 0
    weight_nn: bool = False
    dtype: torch.dtype = torch.bfloat16

    @property
    def coff(self) -> int:
        return 2 if self.overlap else 1

    @property
    def state_width(self) -> int:
        return self.coff * self.head_dim

    @property
    def use_fp4_cache(self) -> bool:
        return self.kv_cache_mode == "mxfp4_indexer"

    @property
    def quant_block(self) -> int:
        if self.kv_cache_mode == "fp8_sparse":
            return 64
        if self.kv_cache_mode == "fp8_indexer":
            return self.head_dim
        if self.kv_cache_mode == "mxfp4_indexer":
            return 32
        return self.head_dim

    @property
    def token_stride(self) -> int:
        if self.kv_cache_mode == "fp8_sparse":
            return (self.head_dim - self.rope_head_dim) + self.rope_head_dim * 2
        if self.kv_cache_mode == "fp8_indexer":
            return self.head_dim
        if self.kv_cache_mode == "mxfp4_indexer":
            return self.head_dim // 2
        return self.head_dim

    @property
    def scale_dim(self) -> int:
        if self.kv_cache_mode == "fp8_sparse":
            return (self.head_dim - self.rope_head_dim) // self.quant_block + 1
        if self.kv_cache_mode == "fp8_indexer":
            return 4
        if self.kv_cache_mode == "mxfp4_indexer":
            return self.head_dim // self.quant_block
        return 0


def _hygon_uniform(
    name: str,
    kv_cache_mode: str,
    batch_size: int,
    seq_len: int,
    start_pos: int,
    hidden_size: int,
    head_dim: int,
    rope_head_dim: int,
    compress_ratio: int,
    overlap: bool,
    *,
    weight_nn: bool = False,
) -> DeepSeekV4CompressorCase:
    return DeepSeekV4CompressorCase(
        name=name,
        kv_cache_mode=kv_cache_mode,
        batch_size=batch_size,
        seq_lens=(seq_len,) * batch_size,
        start_positions=(start_pos,) * batch_size,
        hidden_size=hidden_size,
        head_dim=head_dim,
        rope_head_dim=rope_head_dim,
        compress_ratio=compress_ratio,
        overlap=overlap,
        weight_nn=weight_nn,
    )


HYGON_PRODUCTION_CASES: dict[str, DeepSeekV4CompressorCase] = {
    case.name: case
    for case in (
        # Sparse Attention FP8 UE8M0 (D=512, nope=448, rope=64, H=7168)
        _hygon_uniform(
            "fp8_sparse_c4_prefill_b2s4096",
            "fp8_sparse",
            2,
            4096,
            0,
            7168,
            512,
            64,
            4,
            True,
        ),
        _hygon_uniform(
            "fp8_sparse_c4_chunked_b4s1024",
            "fp8_sparse",
            4,
            1024,
            128,
            7168,
            512,
            64,
            4,
            True,
        ),
        _hygon_uniform(
            "fp8_sparse_c4_decode_b32", "fp8_sparse", 32, 1, 15, 7168, 512, 64, 4, True
        ),
        _hygon_uniform(
            "fp8_sparse_c4_decode_b128",
            "fp8_sparse",
            128,
            1,
            31,
            7168,
            512,
            64,
            4,
            True,
        ),
        _hygon_uniform(
            "fp8_sparse_c128_prefill_b2s4096",
            "fp8_sparse",
            2,
            4096,
            0,
            7168,
            512,
            64,
            128,
            False,
        ),
        _hygon_uniform(
            "fp8_sparse_c128_decode_b32",
            "fp8_sparse",
            32,
            1,
            127,
            7168,
            512,
            64,
            128,
            False,
        ),
        _hygon_uniform(
            "fp8_sparse_c128_decode_b128",
            "fp8_sparse",
            128,
            1,
            255,
            7168,
            512,
            64,
            128,
            False,
        ),
        # Plain BF16 (vllm_hcu BF16 compressor)
        _hygon_uniform(
            "bf16_c4_prefill_b2s4096", "bf16", 2, 4096, 0, 7168, 512, 64, 4, True
        ),
        _hygon_uniform("bf16_c4_decode_b32", "bf16", 32, 1, 15, 7168, 512, 64, 4, True),
        _hygon_uniform(
            "bf16_c128_prefill_b2s4096", "bf16", 2, 4096, 0, 7168, 512, 64, 128, False
        ),
        _hygon_uniform(
            "bf16_c128_decode_b32", "bf16", 32, 1, 127, 7168, 512, 64, 128, False
        ),
        # Indexer FP8 (D=128, rope=64, H=7168)
        _hygon_uniform(
            "fp8_indexer_c4_prefill_b2s4096",
            "fp8_indexer",
            2,
            4096,
            0,
            7168,
            128,
            64,
            4,
            True,
        ),
        _hygon_uniform(
            "fp8_indexer_c4_decode_b32",
            "fp8_indexer",
            32,
            1,
            15,
            7168,
            128,
            64,
            4,
            True,
        ),
        _hygon_uniform(
            "fp8_indexer_c128_prefill_b2s4096",
            "fp8_indexer",
            2,
            4096,
            0,
            7168,
            128,
            64,
            128,
            False,
        ),
        _hygon_uniform(
            "fp8_indexer_c128_decode_b32",
            "fp8_indexer",
            32,
            1,
            127,
            7168,
            128,
            64,
            128,
            False,
        ),
        # Indexer MXFP4 (D=128, rope=64, H=7168)
        _hygon_uniform(
            "mxfp4_indexer_c4_prefill_b2s4096",
            "mxfp4_indexer",
            2,
            4096,
            0,
            7168,
            128,
            64,
            4,
            True,
        ),
        _hygon_uniform(
            "mxfp4_indexer_c4_decode_b32",
            "mxfp4_indexer",
            32,
            1,
            15,
            7168,
            128,
            64,
            4,
            True,
        ),
        _hygon_uniform(
            "mxfp4_indexer_c128_prefill_b2s4096",
            "mxfp4_indexer",
            2,
            4096,
            0,
            7168,
            128,
            64,
            128,
            False,
        ),
        _hygon_uniform(
            "mxfp4_indexer_c128_decode_b32",
            "mxfp4_indexer",
            32,
            1,
            127,
            7168,
            128,
            64,
            128,
            False,
        ),
        # NN-layout weight zero-copy fast path (HCU unquantized weight loader)
        _hygon_uniform(
            "fp8_sparse_c4_prefill_nn_b2s4096",
            "fp8_sparse",
            2,
            4096,
            0,
            7168,
            512,
            64,
            4,
            True,
            weight_nn=True,
        ),
    )
}


def allocate_kv_cache(
    case: DeepSeekV4CompressorCase,
    num_kv_blocks: int,
    device: str | torch.device,
) -> torch.Tensor:
    """Allocate a 3D paged kv_cache matching the exact vLLM-DAS format."""
    if case.kv_cache_mode == "bf16":
        return torch.full(
            (num_kv_blocks, case.kv_block_size, case.head_dim),
            -7.0,
            dtype=torch.bfloat16,
            device=device,
        )
    row_bytes = case.token_stride + case.scale_dim
    return torch.full(
        (num_kv_blocks, case.kv_block_size, row_bytes),
        0x5A,
        dtype=torch.uint8,
        device=device,
    )


def make_hygon_inputs(
    case_or_name: str | DeepSeekV4CompressorCase,
    device: str | torch.device,
    *,
    seed: int = 42,
) -> dict[str, Any]:
    """Generate complete vLLM-DAS compressor tensors on ``device``."""
    case = (
        HYGON_PRODUCTION_CASES[case_or_name]
        if isinstance(case_or_name, str)
        else case_or_name
    )
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)

    batch = case.batch_size
    assert len(case.seq_lens) == batch and len(case.start_positions) == batch
    max_end = max(s + p for s, p in zip(case.seq_lens, case.start_positions))
    max_blocks_per_req = max((max_end + case.block_size - 1) // case.block_size, 1)

    total_state_blocks = batch * max_blocks_per_req + 2
    block_table_cpu = torch.zeros((batch, max_blocks_per_req), dtype=torch.int32)
    perm_blocks = torch.randperm(total_state_blocks, generator=gen, dtype=torch.int32)
    blk_cursor = 0
    for req in range(batch):
        end_pos = case.start_positions[req] + case.seq_lens[req]
        req_blocks = max((end_pos + case.block_size - 1) // case.block_size, 1)
        block_table_cpu[req, :req_blocks] = perm_blocks[
            blk_cursor : blk_cursor + req_blocks
        ]
        blk_cursor += req_blocks

    positions_list: list[int] = []
    req_list: list[int] = []
    slot_list: list[int] = []
    kv_slot_list: list[int] = []
    kv_cursor = 0

    for req in range(batch):
        start_p = case.start_positions[req]
        for step in range(case.seq_lens[req]):
            pos = start_p + step
            blk_id = int(block_table_cpu[req, pos // case.block_size].item())
            slot_id = blk_id * case.block_size + (pos % case.block_size)
            positions_list.append(pos)
            req_list.append(req)
            slot_list.append(slot_id)
            if (pos + 1) % case.compress_ratio == 0:
                kv_slot_list.append(kv_cursor)
                kv_cursor += 1
            else:
                kv_slot_list.append(-1)

    for _ in range(case.pad_tokens):
        positions_list.append(0)
        req_list.append(0)
        slot_list.append(-1)
        kv_slot_list.append(-1)

    total_tokens = len(positions_list)
    num_kv_blocks = (
        max((kv_cursor + case.kv_block_size - 1) // case.kv_block_size, 1) + 1
    )

    proj_dim = case.state_width
    channels = 2 * proj_dim

    hidden_cpu = (
        torch.randn(
            (total_tokens, case.hidden_size), generator=gen, dtype=torch.float32
        )
        * 0.2
    ).to(case.dtype)
    w_nt_cpu = (
        torch.randn((channels, case.hidden_size), generator=gen, dtype=torch.float32)
        * (case.hidden_size**-0.5)
    ).to(case.dtype)
    weight_cpu = w_nt_cpu.t().contiguous() if case.weight_nn else w_nt_cpu

    ape_cpu = (
        torch.randn((case.compress_ratio, proj_dim), generator=gen, dtype=torch.float32)
        * 0.1
    )
    state_cache_cpu = (
        torch.randn(
            (total_state_blocks, case.block_size, 2 * case.state_width),
            generator=gen,
            dtype=torch.float32,
        )
        * 0.15
    )

    cos_sin_len = max(max_end + case.compress_ratio, 16)
    half_rope = max(case.rope_head_dim // 2, 1)
    angles = torch.randn((cos_sin_len, half_rope), generator=gen, dtype=torch.float32)
    cos_sin_cpu = torch.cat([torch.cos(angles), torch.sin(angles)], dim=-1)
    if case.rope_head_dim == 0:
        cos_sin_cpu = torch.empty((cos_sin_len, 0), dtype=torch.float32)

    rms_norm_weight_cpu = (
        torch.randn((case.head_dim,), generator=gen, dtype=torch.float32) * 0.2 + 1.0
    ).to(torch.bfloat16)

    kv_slot_mapping = torch.tensor(kv_slot_list, dtype=torch.int64, device=device)
    kv_cache = allocate_kv_cache(case, num_kv_blocks, device)

    return dict(
        hidden_states=hidden_cpu.to(device),
        weight=weight_cpu.to(device),
        ape=ape_cpu.to(device),
        positions=torch.tensor(positions_list, dtype=torch.int64, device=device),
        state_cache=state_cache_cpu.to(device),
        slot_mapping=torch.tensor(slot_list, dtype=torch.int64, device=device),
        token_to_req_indices=torch.tensor(req_list, dtype=torch.int32, device=device),
        block_table=block_table_cpu.to(device),
        block_size=case.block_size,
        state_width=case.state_width,
        cos_sin_cache=cos_sin_cpu.to(device),
        kv_cache=kv_cache,
        k_cache_metadata=SimpleNamespace(slot_mapping=kv_slot_mapping),
        head_dim=case.head_dim,
        rope_head_dim=case.rope_head_dim,
        compress_ratio=case.compress_ratio,
        overlap=case.overlap,
        rms_norm_weight=rms_norm_weight_cpu.to(device),
        rms_norm_eps=1e-6,
        use_fp4_cache=case.use_fp4_cache,
        quant_block=case.quant_block,
        token_stride=case.token_stride,
        scale_dim=case.scale_dim,
        num_actual=total_tokens,
    )


def clone_mutable_inputs(inputs: dict[str, Any]) -> dict[str, Any]:
    """Deep-copy mutable caches while sharing immutable input tensors."""
    copied = dict(inputs)
    copied["state_cache"] = inputs["state_cache"].clone()
    copied["kv_cache"] = inputs["kv_cache"].clone()
    return copied


# =============================================================================
# Exact PyTorch CPU/FP32 golden references
# =============================================================================


def reference_hcu_linear_bf16_fp32(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    *,
    allow_nn: bool = False,
) -> torch.Tensor:
    x = hidden_states.float().reshape(-1, hidden_states.shape[-1])
    w = weight.float()
    if w.shape[1] == x.shape[1]:
        out = x @ w.t()
    elif allow_nn and w.shape[0] == x.shape[1]:
        out = x @ w
    else:
        raise ValueError("Incompatible shapes")
    return out.reshape(*hidden_states.shape[:-1], out.shape[-1])


def reference_save_partial_states(
    kv: torch.Tensor,
    score: torch.Tensor,
    ape: torch.Tensor,
    positions: torch.Tensor,
    state_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    block_size: int,
    state_width: int,
    compress_ratio: int,
) -> None:
    num_actual = int(slot_mapping.shape[0])
    head_size = int(kv.shape[1])
    kv_c = kv.detach().cpu().float()
    sc_c = score.detach().cpu().float()
    ape_c = ape.detach().cpu().float()
    pos_c = positions.detach().cpu().long()
    slot_c = slot_mapping.detach().cpu().long()
    cache_c = state_cache.detach().cpu().float().clone()

    for tok in range(num_actual):
        slot = int(slot_c[tok].item())
        if slot < 0:
            continue
        blk = slot // block_size
        off = slot % block_size
        pos = int(pos_c[tok].item())
        cache_c[blk, off, :head_size] = kv_c[tok]
        cache_c[blk, off, state_width : state_width + head_size] = (
            sc_c[tok] + ape_c[pos % compress_ratio, :head_size]
        )

    state_cache.copy_(cache_c.to(state_cache.device))


def _quantize_e2m1_nibble_cpu(vals: torch.Tensor) -> torch.Tensor:
    sign = (torch.signbit(vals).to(torch.uint8)) << 3
    a = vals.abs()
    mag = torch.zeros_like(sign)
    mag = torch.where(a > 0.25, torch.tensor(1, dtype=torch.uint8), mag)
    mag = torch.where(a >= 0.75, torch.tensor(2, dtype=torch.uint8), mag)
    mag = torch.where(a > 1.25, torch.tensor(3, dtype=torch.uint8), mag)
    mag = torch.where(a >= 1.75, torch.tensor(4, dtype=torch.uint8), mag)
    mag = torch.where(a > 2.5, torch.tensor(5, dtype=torch.uint8), mag)
    mag = torch.where(a >= 3.5, torch.tensor(6, dtype=torch.uint8), mag)
    mag = torch.where(a > 5.0, torch.tensor(7, dtype=torch.uint8), mag)
    return sign | mag


def reference_compress_norm_rope_store(
    state_cache: torch.Tensor,
    num_actual: int,
    token_to_req_indices: torch.Tensor,
    positions: torch.Tensor,
    slot_mapping: torch.Tensor,
    block_table: torch.Tensor,
    block_size: int,
    state_width: int,
    cos_sin_cache: torch.Tensor,
    kv_cache: torch.Tensor,
    k_cache_metadata: Any,
    head_dim: int,
    rope_head_dim: int,
    compress_ratio: int,
    overlap: bool,
    use_fp4_cache: bool,
    rms_norm_weight: torch.Tensor,
    rms_norm_eps: float,
    quant_block: int,
    token_stride: int,
    scale_dim: int,
) -> None:
    """Exact CPU FP32 reference across all four vLLM-DAS kv_cache formats."""
    kv_slot_t = (
        k_cache_metadata
        if isinstance(k_cache_metadata, torch.Tensor)
        else k_cache_metadata.slot_mapping
    )
    cache_c = state_cache.detach().cpu().float()
    req_c = token_to_req_indices.detach().cpu().long()
    pos_c = positions.detach().cpu().long()
    slot_c = slot_mapping.detach().cpu().long()
    bt_c = block_table.detach().cpu().long()
    cs_c = cos_sin_cache.detach().cpu().float()
    norm_w_c = rms_norm_weight.detach().cpu().float()
    kv_slot_c = kv_slot_t.detach().cpu().long()
    out_c = kv_cache.detach().cpu().clone()

    kv_bs = int(out_c.shape[1])
    window = (1 + int(bool(overlap))) * compress_ratio
    nope_dim = head_dim - rope_head_dim
    half_rope = rope_head_dim // 2

    for tok in range(num_actual):
        if int(slot_c[tok].item()) < 0:
            continue
        pos = int(pos_c[tok].item())
        if (pos + 1) % compress_ratio != 0:
            continue
        kv_slot = int(kv_slot_c[tok].item())
        if kv_slot < 0:
            continue

        req = int(req_c[tok].item())
        start_pos = pos - window + 1
        kvs = []
        scores = []
        for go in range(window):
            p = start_pos + go
            if p < 0:
                continue
            blk = int(bt_c[req, p // block_size].item())
            off = p % block_size
            head_off = head_dim if (overlap and go >= compress_ratio) else 0
            kvs.append(cache_c[blk, off, head_off : head_off + head_dim])
            scores.append(
                cache_c[
                    blk,
                    off,
                    state_width + head_off : state_width + head_off + head_dim,
                ]
            )
        kv_stack = torch.stack(kvs, dim=0)
        sc_stack = torch.stack(scores, dim=0)
        weights = torch.softmax(sc_stack, dim=0)
        compressed = (weights * kv_stack).sum(dim=0)

        var = (compressed * compressed).mean()
        normed = compressed * torch.rsqrt(var + rms_norm_eps) * norm_w_c

        rotated = normed.clone()
        if rope_head_dim > 0:
            cpos = (pos // compress_ratio) * compress_ratio
            cos_v = cs_c[cpos, :half_rope]
            sin_v = cs_c[cpos, half_rope : 2 * half_rope]
            rope_slice = normed[nope_dim:]
            even = rope_slice[0::2]
            odd = rope_slice[1::2]
            rot_e = even * cos_v - odd * sin_v
            rot_o = odd * cos_v + even * sin_v
            rot_pair = torch.stack([rot_e, rot_o], dim=-1).reshape(rope_head_dim)
            rotated[nope_dim:] = rot_pair

        kv_blk = kv_slot // kv_bs
        kv_off = kv_slot % kv_bs

        if out_c.dtype == torch.bfloat16:
            out_c[kv_blk, kv_off, :head_dim] = rotated.to(torch.bfloat16)
        elif head_dim == 512 and not use_fp4_cache:
            # Sparse FP8 UE8M0
            flat_blk = out_c[kv_blk].reshape(-1)
            fp8_off = kv_off * token_stride
            scale_off = kv_bs * token_stride + kv_off * scale_dim

            q_in = normed[:nope_dim].to(torch.bfloat16).float().reshape(-1, quant_block)
            absmax = q_in.abs().amax(dim=-1).clamp(min=1e-4)
            exps = torch.ceil(torch.log2(absmax / 448.0))
            inv_s = torch.exp2(-exps).unsqueeze(-1)
            q_fp8 = (
                (q_in * inv_s)
                .clamp(-448.0, 448.0)
                .to(torch.float8_e4m3fn)
                .view(torch.uint8)
                .reshape(-1)
            )
            flat_blk[fp8_off : fp8_off + nope_dim] = q_fp8

            rope_u8 = (
                rotated[nope_dim:].to(torch.bfloat16).contiguous().view(torch.uint8)
            )
            flat_blk[fp8_off + nope_dim : fp8_off + nope_dim + rope_head_dim * 2] = (
                rope_u8
            )

            n_sc = nope_dim // quant_block
            ue8m0 = (exps + 127.0).clamp(0.0, 255.0).to(torch.uint8)
            flat_blk[scale_off : scale_off + n_sc] = ue8m0
            flat_blk[scale_off + n_sc] = 0
        elif head_dim == 128 and not use_fp4_cache:
            # Indexer FP8
            flat_blk = out_c[kv_blk].reshape(-1)
            fp8_off = kv_off * token_stride
            scale_off = kv_bs * token_stride + kv_off * scale_dim

            q_in = rotated.to(torch.bfloat16).float()
            absmax = q_in.abs().amax().clamp(min=1e-4)
            exp = torch.ceil(torch.log2(absmax / 448.0))
            inv_s = torch.exp2(-exp)
            q_fp8 = (
                (q_in * inv_s)
                .clamp(-448.0, 448.0)
                .to(torch.float8_e4m3fn)
                .view(torch.uint8)
            )
            flat_blk[fp8_off : fp8_off + head_dim] = q_fp8
            scale_u8 = torch.exp2(exp).reshape(1).to(torch.float32).view(torch.uint8)
            flat_blk[scale_off : scale_off + 4] = scale_u8
        else:
            # Indexer MXFP4
            flat_blk = out_c[kv_blk].reshape(-1)
            val_off = kv_off * token_stride
            scale_off = kv_bs * token_stride + kv_off * scale_dim

            rot_bf16 = rotated.to(torch.bfloat16).float()
            even = rot_bf16[0::2].reshape(-1, quant_block // 2)
            odd = rot_bf16[1::2].reshape(-1, quant_block // 2)
            amax = torch.maximum(even.abs().amax(dim=-1), odd.abs().amax(dim=-1)).clamp(
                min=_MXFP4_MIN_AMAX
            )
            log2_r = torch.ceil(torch.log2(amax / 6.0)).clamp(-127.0, 127.0)
            inv_s = torch.exp2(-log2_r).unsqueeze(-1)
            lo = _quantize_e2m1_nibble_cpu(even * inv_s)
            hi = _quantize_e2m1_nibble_cpu(odd * inv_s)
            packed = ((hi << 4) | lo).reshape(-1)
            flat_blk[val_off : val_off + head_dim // 2] = packed
            flat_blk[scale_off : scale_off + head_dim // quant_block] = (
                log2_r + 127.0
            ).to(torch.uint8)

    kv_cache.copy_(out_c.to(kv_cache.device))


def reference_deepseek_v4_compressor(inputs: dict[str, Any]) -> None:
    """Run the complete CPU FP32 golden reference for deepseek_v4_compressor."""
    num_actual = int(inputs["num_actual"])
    if num_actual == 0:
        return
    proj_dim = (1 + int(bool(inputs["overlap"]))) * int(inputs["head_dim"])
    kv_score = reference_hcu_linear_bf16_fp32(
        inputs["hidden_states"][:num_actual], inputs["weight"], allow_nn=True
    )
    kv_part, score_part = kv_score.split([proj_dim, proj_dim], dim=-1)
    reference_save_partial_states(
        kv=kv_part,
        score=score_part,
        ape=inputs["ape"],
        positions=inputs["positions"],
        state_cache=inputs["state_cache"],
        slot_mapping=inputs["slot_mapping"][:num_actual],
        block_size=inputs["block_size"],
        state_width=inputs["state_width"],
        compress_ratio=inputs["compress_ratio"],
    )
    reference_compress_norm_rope_store(
        state_cache=inputs["state_cache"],
        num_actual=num_actual,
        token_to_req_indices=inputs["token_to_req_indices"],
        positions=inputs["positions"],
        slot_mapping=inputs["slot_mapping"],
        block_table=inputs["block_table"],
        block_size=inputs["block_size"],
        state_width=inputs["state_width"],
        cos_sin_cache=inputs["cos_sin_cache"],
        kv_cache=inputs["kv_cache"],
        k_cache_metadata=inputs["k_cache_metadata"],
        head_dim=inputs["head_dim"],
        rope_head_dim=inputs["rope_head_dim"],
        compress_ratio=inputs["compress_ratio"],
        overlap=inputs["overlap"],
        use_fp4_cache=inputs["use_fp4_cache"],
        rms_norm_weight=inputs["rms_norm_weight"],
        rms_norm_eps=inputs["rms_norm_eps"],
        quant_block=inputs["quant_block"],
        token_stride=inputs["token_stride"],
        scale_dim=inputs["scale_dim"],
    )


def decode_kv_cache_slots(
    kv_cache: torch.Tensor,
    written_slots: list[int],
    *,
    head_dim: int,
    rope_head_dim: int,
    use_fp4_cache: bool,
    quant_block: int,
    token_stride: int,
    scale_dim: int,
) -> torch.Tensor:
    """Decode written kv_cache rows back into FP32 [N, head_dim] for accuracy checks."""
    out_c = kv_cache.detach().cpu()
    kv_bs = int(out_c.shape[1])
    rows = []
    lut = torch.tensor(_E2M1_LUT, dtype=torch.float32)

    for slot in written_slots:
        blk = slot // kv_bs
        off = slot % kv_bs
        if out_c.dtype == torch.bfloat16:
            rows.append(out_c[blk, off, :head_dim].float())
        elif head_dim == 512 and not use_fp4_cache:
            nope_dim = head_dim - rope_head_dim
            flat = out_c[blk].reshape(-1)
            fp8_off = off * token_stride
            scale_off = kv_bs * token_stride + off * scale_dim
            n_sc = nope_dim // quant_block
            fp8_vals = (
                flat[fp8_off : fp8_off + nope_dim]
                .contiguous()
                .view(torch.float8_e4m3fn)
                .float()
                .reshape(n_sc, quant_block)
            )
            scales = torch.exp2(flat[scale_off : scale_off + n_sc].float() - 127.0)
            nope = (fp8_vals * scales.unsqueeze(-1)).reshape(nope_dim)
            rope = (
                flat[fp8_off + nope_dim : fp8_off + nope_dim + rope_head_dim * 2]
                .contiguous()
                .view(torch.bfloat16)
                .float()
            )
            rows.append(torch.cat([nope, rope], dim=0))
        elif head_dim == 128 and not use_fp4_cache:
            flat = out_c[blk].reshape(-1)
            fp8_off = off * token_stride
            scale_off = kv_bs * token_stride + off * scale_dim
            fp8_vals = (
                flat[fp8_off : fp8_off + head_dim]
                .contiguous()
                .view(torch.float8_e4m3fn)
                .float()
            )
            scale = flat[scale_off : scale_off + 4].contiguous().view(torch.float32)[0]
            rows.append(fp8_vals * scale)
        else:
            flat = out_c[blk].reshape(-1)
            val_off = off * token_stride
            scale_off = kv_bs * token_stride + off * scale_dim
            packed = flat[val_off : val_off + head_dim // 2]
            lo = packed & 0x0F
            hi = (packed >> 4) & 0x0F
            lo_val = lut[(lo & 0x07).long()] * torch.where((lo & 0x08) != 0, -1.0, 1.0)
            hi_val = lut[(hi & 0x07).long()] * torch.where((hi & 0x08) != 0, -1.0, 1.0)
            interleaved = torch.stack([lo_val, hi_val], dim=-1).reshape(-1, quant_block)
            scales = torch.exp2(
                flat[scale_off : scale_off + head_dim // quant_block].float() - 127.0
            )
            rows.append((interleaved * scales.unsqueeze(-1)).reshape(head_dim))

    if not rows:
        return torch.empty((0, head_dim), dtype=torch.float32)
    return torch.stack(rows, dim=0)


def written_kv_slots(inputs: dict[str, Any]) -> list[int]:
    """Return all kv_cache slots written by valid boundary tokens in ``inputs``."""
    num_actual = int(inputs["num_actual"])
    slots = inputs["slot_mapping"][:num_actual].detach().cpu().tolist()
    positions = inputs["positions"][:num_actual].detach().cpu().tolist()
    kv_slot_t = (
        inputs["k_cache_metadata"]
        if isinstance(inputs["k_cache_metadata"], torch.Tensor)
        else inputs["k_cache_metadata"].slot_mapping
    )
    kv_slots = kv_slot_t[:num_actual].detach().cpu().tolist()
    ratio = int(inputs["compress_ratio"])
    return [
        int(kv_s)
        for s, pos, kv_s in zip(slots, positions, kv_slots)
        if s >= 0 and (pos + 1) % ratio == 0 and kv_s >= 0
    ]


def assert_kv_cache_close(
    actual_cache: torch.Tensor,
    expected_cache: torch.Tensor,
    inputs: dict[str, Any],
    *,
    strict_quant: bool = False,
) -> None:
    """Verify written kv_cache slots (decoded) AND untouched sentinel bytes."""
    slots = written_kv_slots(inputs)
    actual_decoded = decode_kv_cache_slots(
        actual_cache,
        slots,
        head_dim=inputs["head_dim"],
        rope_head_dim=inputs["rope_head_dim"],
        use_fp4_cache=inputs["use_fp4_cache"],
        quant_block=inputs["quant_block"],
        token_stride=inputs["token_stride"],
        scale_dim=inputs["scale_dim"],
    )
    expected_decoded = decode_kv_cache_slots(
        expected_cache,
        slots,
        head_dim=inputs["head_dim"],
        rope_head_dim=inputs["rope_head_dim"],
        use_fp4_cache=inputs["use_fp4_cache"],
        quant_block=inputs["quant_block"],
        token_stride=inputs["token_stride"],
        scale_dim=inputs["scale_dim"],
    )
    if actual_cache.dtype == torch.bfloat16:
        torch.testing.assert_close(
            actual_decoded, expected_decoded, rtol=2e-2, atol=2e-2
        )
    elif inputs["use_fp4_cache"]:
        if strict_quant:
            torch.testing.assert_close(
                actual_decoded, expected_decoded, rtol=1e-5, atol=1e-5
            )
        else:
            # End-to-end projection FP32 diffs can shift a few MXFP4 bins by 1 step.
            diff = (actual_decoded - expected_decoded).abs()
            rel_err = diff.mean() / (expected_decoded.abs().mean() + 1e-6)
            assert rel_err < 0.02, f"MXFP4 mean relative error too high: {rel_err:.4f}"
    else:
        if strict_quant:
            torch.testing.assert_close(
                actual_decoded, expected_decoded, rtol=1e-2, atol=1e-2
            )
        else:
            torch.testing.assert_close(
                actual_decoded, expected_decoded, rtol=8e-2, atol=8e-2
            )

    # Verify untouched slots were not modified
    kv_bs = int(actual_cache.shape[1])
    written_set = set(slots)
    act_c = actual_cache.detach().cpu()
    exp_c = expected_cache.detach().cpu()
    for blk in range(int(act_c.shape[0])):
        for off in range(kv_bs):
            if blk * kv_bs + off not in written_set:
                if act_c.dtype == torch.bfloat16:
                    assert torch.equal(act_c[blk, off], exp_c[blk, off])
                else:
                    flat_a = act_c[blk].reshape(-1)
                    flat_e = exp_c[blk].reshape(-1)
                    ts = int(inputs["token_stride"])
                    sd = int(inputs["scale_dim"])
                    assert torch.equal(
                        flat_a[off * ts : (off + 1) * ts],
                        flat_e[off * ts : (off + 1) * ts],
                    )
                    sc_off = kv_bs * ts + off * sd
                    assert torch.equal(
                        flat_a[sc_off : sc_off + sd], flat_e[sc_off : sc_off + sd]
                    )
