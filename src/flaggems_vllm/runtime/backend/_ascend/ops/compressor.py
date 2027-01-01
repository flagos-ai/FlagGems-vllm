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

"""Ascend v0/v1 optimized compressor (AIC projection + AIV cache update + AIV post-processing).

Design:
  1. Three single-purpose kernels cover every shape (no D2H sync, ACL Graph friendly):
     - ``_project_kernel`` (AIC) reads ``wkv`` / ``wgate`` directly for the two-way projection
       (no ``torch.cat`` copy, no frozen weights) with an adaptive single-wave tiled loop for
       prefill and decode; v1 adds the Ascend TLE ``dot_pad_only_k`` hint and sizes the grid to
       the AIC count;
     - ``_update_cache_kernel`` (AIV) resolves ``cu_seqlens`` / ``seqused`` / ``start_pos`` on the
       device and writes ``state_proj + ape`` into the paged ``state_cache`` with page-aligned 2D
       contiguous DMA blocks (invalid or negative physical pages are skipped);
     - ``_compress_norm_rope_kernel`` (AIV) reads ``state_cache`` and runs the channel-wise online
       softmax compression (any positive ``cmp_ratio``, ``coff`` in {1, 2}) fused with RMSNorm and
       the partial RoPE (mode 1/2, any even ``rope_head_dim``), zero-filling the padded output rows.
  2. ``GET_FLAGGEMS_VERSION`` selects ``v0`` (standard Triton), ``v1`` (Ascend TLE) or ``v2``
     (reserved).
"""

from __future__ import annotations

import configparser
import logging
import os
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Callable

import torch
import triton
import triton.language as tl

# === 1. Version switch and hardware queries ===

logger = logging.getLogger(__name__)
_NEG_INF = tl.constexpr(-3.4028234663852886e38)
_NPU_CORE_COUNTS: tuple[int, int] | None = None
_NPU_L1_BYTES: int | None = None


def compressor_version() -> str:
    """Read GET_FLAGGEMS_VERSION on every call (defaults to v1); v0 never imports TLE."""
    version = os.environ.get("GET_FLAGGEMS_VERSION", "v1")
    if version in ("v0", "v1"):
        return version
    if version == "v2":
        raise NotImplementedError(
            "Compressor v2 is reserved for compiler optimizations"
        )
    raise ValueError(
        f"Invalid GET_FLAGGEMS_VERSION={version!r}; expected v0, v1, or v2"
    )


def _compressed_group_count(start: int, used: int, cmp_ratio: int) -> int:
    used = max(int(used), 0)
    start = int(start)
    return max((start + used) // cmp_ratio - start // cmp_ratio, 0)


@dataclass(frozen=True)
class CompressorBatchMetadata:
    """Host-derived metadata that never requires a device-to-CPU copy."""

    token_bases: tuple[int, ...]
    seq_used: tuple[int, ...]
    start_vals: tuple[int, ...]
    output_bases: tuple[int, ...]
    max_groups: tuple[int, ...]
    flat_rows: int
    out_per_batch: int
    cursor: int


def _host_int_tuple(
    value: Sequence[int] | torch.Tensor | int | None,
    length: int | None = None,
    default: int = 0,
) -> tuple[int, ...]:
    if value is None:
        return () if length is None else (default,) * length
    if torch.is_tensor(value):
        if value.device.type != "cpu":
            raise ValueError(
                "CPU metadata must be supplied from host memory; implicit "
                "device-to-CPU copies are disabled"
            )
        values = value.reshape(-1).tolist()
    elif isinstance(value, Iterable) and not isinstance(value, (str, bytes)):
        values = list(value)
    else:
        values = [int(value)] if length is None else [int(value)] * length
    values = [int(item) for item in values]
    if length is not None:
        values = (values + [default] * max(length - len(values), 0))[:length]
    return tuple(values)


def build_compressor_metadata(
    *,
    x_shape: Sequence[int],
    rope_rows: int,
    state_block_table_batch: int | None,
    cu_seqlens: Sequence[int] | torch.Tensor | None,
    seqused: Sequence[int] | torch.Tensor | None,
    start_pos: Sequence[int] | torch.Tensor | int | None,
    cmp_ratio: int,
) -> CompressorBatchMetadata:
    """Build reusable compressor metadata entirely from CPU values."""
    x_shape = tuple(int(dim) for dim in x_shape)
    if len(x_shape) not in (2, 3):
        raise ValueError(f"x_shape must have rank 2 or 3, got {x_shape}")
    if cmp_ratio <= 0:
        raise ValueError("cmp_ratio should be greater than 0")

    if len(x_shape) == 3:
        batch, seq_len, _ = x_shape
        token_bases = tuple(batch_idx * seq_len for batch_idx in range(batch))
        seq_used = (
            _host_int_tuple(seqused, batch, seq_len)
            if seqused is not None
            else (seq_len,) * batch
        )
        start_vals = _host_int_tuple(start_pos, batch, 0)
        out_per_batch = _ceil_div(seq_len, cmp_ratio)
        flat_rows = batch * out_per_batch
        output_bases = tuple(batch_idx * out_per_batch for batch_idx in range(batch))
        max_groups = tuple(
            min(_compressed_group_count(start, used, cmp_ratio), out_per_batch)
            for start, used in zip(start_vals, seq_used)
        )
    else:
        total_tokens = x_shape[0]
        if cu_seqlens is not None:
            cu_vals = _host_int_tuple(cu_seqlens)
            batch = max(len(cu_vals) - 1, 0)
            token_bases = cu_vals[:-1]
            seq_lens = tuple(
                max(cu_vals[idx + 1] - cu_vals[idx], 0) for idx in range(batch)
            )
        elif state_block_table_batch is not None:
            batch = int(state_block_table_batch)
            if batch != 1:
                raise ValueError(
                    "cu_seqlens is required for 2D x when batch size is greater than 1"
                )
            token_bases = (0,)
            seq_lens = (total_tokens,)
        else:
            batch = 1
            token_bases = (0,)
            seq_lens = (total_tokens,)

        seq_used = (
            _host_int_tuple(seqused, batch, 0) if seqused is not None else seq_lens
        )
        start_vals = _host_int_tuple(start_pos, batch, 0)
        flat_rows = int(rope_rows)
        out_per_batch = 0
        output_bases_list = []
        max_groups_list = []
        cursor = 0
        for start, used in zip(start_vals, seq_used):
            output_bases_list.append(cursor)
            groups = _compressed_group_count(start, used, cmp_ratio)
            groups = max(min(groups, flat_rows - cursor), 0)
            max_groups_list.append(groups)
            cursor += groups
        output_bases = tuple(output_bases_list)
        max_groups = tuple(max_groups_list)

    return CompressorBatchMetadata(
        token_bases=tuple(token_bases),
        seq_used=tuple(seq_used),
        start_vals=tuple(start_vals),
        output_bases=tuple(output_bases),
        max_groups=tuple(max_groups),
        flat_rows=flat_rows,
        out_per_batch=out_per_batch,
        cursor=sum(max_groups),
    )


def validate_batch_metadata(
    metadata: CompressorBatchMetadata | None,
    *,
    batch: int,
    rows: int,
    output_per_batch: int,
) -> None:
    """Validate optional host-side metadata consistency against workspace dims."""
    if metadata is None:
        return
    if (
        not isinstance(metadata, CompressorBatchMetadata)
        or len(metadata.token_bases) != batch
        or len(metadata.seq_used) != batch
        or len(metadata.start_vals) != batch
        or len(metadata.output_bases) != batch
        or len(metadata.max_groups) != batch
        or metadata.flat_rows != rows
        or metadata.out_per_batch != output_per_batch
        or metadata.cursor != sum(metadata.max_groups)
    ):
        raise ValueError("CPU metadata must match the workspace batch and output shape")


def validate_compressor_inputs(inputs, out):
    required = (
        "x",
        "wkv",
        "wgate",
        "state_cache",
        "ape",
        "norm_weight",
        "rope_sin",
        "rope_cos",
    )
    if not all(isinstance(inputs[name], torch.Tensor) for name in required):
        raise TypeError("compressor inputs must be tensors")
    x = inputs["x"]
    if x.ndim not in (2, 3):
        raise ValueError("x must have rank 2 or 3")
    if x.device.type != "npu":
        raise NotImplementedError(
            f"Ascend compressor requires torch.npu tensors, got {x.device.type!r}"
        )
    if x.dtype not in (torch.float16, torch.bfloat16):
        raise TypeError("x must be FP16 or BF16")
    for name in required:
        tensor = inputs[name]
        if tensor.device != x.device:
            raise ValueError(f"{name} must be on {x.device}")
        if name not in ("x", "wkv", "wgate") and not tensor.is_contiguous():
            raise ValueError(f"{name} must be contiguous on {x.device}")
    ratio, coff = inputs["cmp_ratio"], inputs["coff"]
    rope_dim = inputs["rope_head_dim"]
    if not isinstance(ratio, int) or ratio <= 0:
        raise ValueError("cmp_ratio must be a positive integer")
    if coff not in (1, 2) or inputs["rotary_mode"] not in (1, 2):
        raise ValueError("coff and rotary_mode must be 1 or 2")
    if inputs["cache_mode"] != 1:
        raise ValueError("cache_mode must be 1")
    if inputs["norm_eps"] <= 0:
        raise ValueError("norm_eps must be positive")
    norm = inputs["norm_weight"]
    if (
        norm.ndim != 1
        or norm.numel() == 0
        or norm.dtype not in (x.dtype, torch.float32)
    ):
        raise ValueError(
            "norm_weight must be a nonempty vector with x dtype or float32"
        )
    head_dim = norm.numel()
    projection_dim = coff * head_dim
    hidden = x.shape[-1]
    if (
        hidden <= 0
        or not isinstance(rope_dim, int)
        or rope_dim < 0
        or rope_dim > head_dim
        or rope_dim % 2
    ):
        raise ValueError(
            "hidden must be positive and rope_head_dim must be even within head_dim"
        )
    for name in ("wkv", "wgate"):
        if (
            tuple(inputs[name].shape) != (projection_dim, hidden)
            or inputs[name].dtype != x.dtype
        ):
            raise ValueError(
                f"{name} must be [{projection_dim}, {hidden}], matching x dtype"
            )
    cache = inputs["state_cache"]
    if (
        cache.ndim != 3
        or cache.shape[0] <= 0
        or cache.shape[1] <= 0
        or cache.shape[2] < 2 * projection_dim
        or cache.dtype != torch.float32
    ):
        raise ValueError(
            "state_cache must be FP32 [blocks, block_size, >=2*coff*head_dim]"
        )
    ape = inputs["ape"]
    if (
        ape.ndim != 2
        or ape.shape[0] < ratio
        or ape.shape[1] != projection_dim
        or ape.dtype != torch.float32
    ):
        raise ValueError("ape must be FP32 [>=cmp_ratio, coff*head_dim]")
    table, cumulative = inputs["state_block_table"], inputs["cu_seqlens"]
    for name in ("state_block_table", "cu_seqlens", "seqused", "start_pos"):
        tensor = inputs[name]
        if tensor is not None and (
            not isinstance(tensor, torch.Tensor)
            or tensor.device != x.device
            or not tensor.is_contiguous()
            or tensor.dtype not in (torch.int32, torch.int64)
        ):
            raise ValueError(f"{name} must be contiguous device int32/int64 metadata")
    if table is not None and table.ndim != 2:
        raise ValueError("state_block_table must have rank 2")
    if x.ndim == 3:
        batch = x.shape[0]
        output_per_batch = triton.cdiv(x.shape[1], ratio)
        output_shape = (batch, output_per_batch, head_dim)
        rope_shape = (batch, output_per_batch, rope_dim)
    else:
        if cumulative is not None:
            if cumulative.ndim != 1 or cumulative.numel() < 2:
                raise ValueError("cu_seqlens must be a vector of at least two entries")
            batch = cumulative.numel() - 1
        elif table is not None:
            batch = table.shape[0]
            if batch != 1:
                raise ValueError("rank-2 x with multiple requests requires cu_seqlens")
        else:
            batch = 1
        output_per_batch = 0
        output_shape = (inputs["rope_sin"].shape[0], head_dim)
        rope_shape = (output_shape[0], rope_dim)
    if batch <= 0:
        raise ValueError("batch must be positive")
    if table is not None and table.shape[0] != batch:
        raise ValueError("state_block_table batch does not match x/metadata")
    for name in ("seqused", "start_pos"):
        if inputs[name] is not None and tuple(inputs[name].shape) != (batch,):
            raise ValueError(f"{name} must have shape [{batch}]")
    for name in ("rope_sin", "rope_cos"):
        if tuple(inputs[name].shape) != rope_shape or inputs[name].dtype not in (
            x.dtype,
            torch.float32,
        ):
            raise ValueError(
                f"{name} must have shape {rope_shape}, with x dtype or float32"
            )
    if out is not None and (
        not isinstance(out, torch.Tensor)
        or tuple(out.shape) != output_shape
        or out.device != x.device
        or out.dtype != x.dtype
        or not out.is_contiguous()
    ):
        raise ValueError(
            f"out must be contiguous {output_shape}, matching x dtype/device"
        )
    return batch, output_per_batch, output_shape


def _get_version_config():
    """Read GET_FLAGGEMS_VERSION on every public call; v0 never imports the TLE module."""
    version = compressor_version()
    if version == "v0":
        return version, None
    try:
        from triton.experimental.tle.language.dsa.ascend import compile_hint
    except ImportError as error:
        raise RuntimeError(
            "Compressor v1 requires FlagTree with Ascend TLE support"
        ) from error
    return version, compile_hint


def _get_npu_core_counts() -> tuple[int, int]:
    """Query and cache (AIV vector cores, AIC cube cores) of the current Ascend device."""
    global _NPU_CORE_COUNTS
    if _NPU_CORE_COUNTS is None:
        import torch_npu
        import triton.runtime.driver as driver

        props = driver.active.utils.get_device_properties(
            torch_npu.npu.current_device()
        )
        _NPU_CORE_COUNTS = (int(props["num_vectorcore"]), int(props["num_aicore"]))
    return _NPU_CORE_COUNTS


def _get_npu_l1_bytes() -> int:
    """Return the on-chip L1 size of the current SoC (CANN platform_config first, 512 KiB by default)."""
    global _NPU_L1_BYTES
    if _NPU_L1_BYTES is not None:
        return _NPU_L1_BYTES
    norm = lambda s: re.sub(r"[^a-z0-9]", "", str(s).lower()).removeprefix("ascend")
    targets = (
        {norm(os.getenv("COMPRESSOR_SOC_VERSION"))}
        if os.getenv("COMPRESSOR_SOC_VERSION")
        else set()
    )
    try:
        import torch_npu

        targets.add(norm(torch_npu.npu.get_device_name(torch_npu.npu.current_device())))
    except (ImportError, AttributeError, RuntimeError):
        pass
    roots = [
        Path(os.getenv(k))
        for k in (
            "ASCEND_HOME_PATH",
            "ASCEND_TOOLKIT_HOME",
            "ASCEND_TOOLKIT_LATEST_HOME",
        )
        if os.getenv(k)
    ]
    roots += [
        Path("/usr/local/Ascend/ascend-toolkit/latest"),
        Path("/usr/local/Ascend/cann-9.0.0"),
    ]
    for root in dict.fromkeys(roots):
        for rel in (
            "aarch64-linux/data/platform_config",
            "x86_64-linux/data/platform_config",
            "data/platform_config",
        ):
            for ini in (
                sorted((root / rel).glob("*.ini")) if (root / rel).is_dir() else ()
            ):
                cfg = configparser.ConfigParser()
                try:
                    cfg.read(ini)
                    keys = {
                        norm(cfg["version"]["soc_version"]),
                        norm(cfg["version"].get("short_soc_version", "")),
                        norm(ini.stem),
                    }
                    if targets & keys:
                        _NPU_L1_BYTES = cfg["AICoreSpec"].getint("l1_size")
                        return _NPU_L1_BYTES
                except (KeyError, ValueError, configparser.Error):
                    continue
    _NPU_L1_BYTES = 524288
    return _NPU_L1_BYTES


def _select_projection_block_k(
    tile_sum: int, dtype_bytes: int, hidden_size: int
) -> int:
    """Largest power-of-two BLOCK_K that double-buffers in L1: 2 * dtype_bytes * tile_sum * BLOCK_K <= L1."""
    max_k = min(
        max(triton.next_power_of_2(hidden_size), 16),
        _get_npu_l1_bytes() // (2 * dtype_bytes * tile_sum),
    )
    aligned = (max_k // 16) * 16
    return 16 if aligned < 16 else (1 << (aligned.bit_length() - 1))


# === 2. Shared AIC projection kernel (reads wkv/wgate directly, prefill and decode) ===


@triton.jit(
    do_not_specialize=[
        "num_tokens",
        "store_tokens",
        "num_tiles",
        "num_programs",
        "wgate_delta",
    ]
)
def _project_kernel(
    x_ptr,
    wkv_ptr,
    wgate_delta,
    state_proj_ptr,
    num_tokens,
    store_tokens,
    num_tiles,
    num_programs,
    H: tl.constexpr,
    P: tl.constexpr,
    BLOCKS_P: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    COMPILE_HINT: tl.constexpr = None,
):
    """Persistent two-way projection: single tile path via int64 offset between wkv and wgate."""
    pid = tl.program_id(0)
    blocks_n: tl.constexpr = 2 * BLOCKS_P
    for tile_id in range(pid, num_tiles, num_programs):
        pid_m = tile_id // blocks_n
        pid_n = tile_id - pid_m * blocks_n
        row_base = pid_m * BLOCK_M
        is_kv = pid_n < BLOCKS_P
        col = (pid_n if is_kv else (pid_n - BLOCKS_P)) * BLOCK_N
        out_col = col if is_kv else (P + col)
        w_delta = tl.where(is_kv, 0, wgate_delta).to(tl.int64)
        offs_m = row_base + tl.arange(0, BLOCK_M)
        offs_n = col + tl.arange(0, BLOCK_N)
        out_n = out_col + tl.arange(0, BLOCK_N)
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k0 in range(0, tl.cdiv(H, BLOCK_K)):
            offs_k = k0 * BLOCK_K + tl.arange(0, BLOCK_K)
            x_vals = tl.load(
                x_ptr + offs_m[:, None] * H + offs_k[None, :],
                mask=(offs_m[:, None] < num_tokens) & (offs_k[None, :] < H),
                other=0.0,
            )
            w_vals = tl.load(
                wkv_ptr + w_delta + offs_n[:, None] * H + offs_k[None, :],
                mask=(offs_n[:, None] < P) & (offs_k[None, :] < H),
                other=0.0,
            )
            if COMPILE_HINT is not None:
                COMPILE_HINT(x_vals, "dot_pad_only_k")
                COMPILE_HINT(w_vals, "dot_pad_only_k")
            acc += tl.dot(x_vals, tl.trans(w_vals))
        tl.store(
            state_proj_ptr + offs_m[:, None] * (2 * P) + out_n[None, :],
            acc,
            mask=(offs_m[:, None] < store_tokens) & (offs_n[None, :] < P),
        )


@triton.jit(
    do_not_specialize=[
        "num_tokens",
        "seq_len",
        "stride_x_b",
        "stride_x_s",
        "stride_x_h",
        "stride_kv_o",
        "stride_kv_h",
        "stride_gate_o",
        "stride_gate_h",
    ]
)
def _project_strided_pair_kernel(
    x_ptr,
    wkv_ptr,
    wgate_ptr,
    state_proj_ptr,
    num_tokens,
    seq_len,
    stride_x_b,
    stride_x_s,
    stride_x_h,
    stride_kv_o,
    stride_kv_h,
    stride_gate_o,
    stride_gate_h,
    H: tl.constexpr,
    K: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Strided live-input fallback for non-contiguous x/wkv/wgate (reads original strides)."""
    columns: tl.constexpr = (K + BLOCK_N - 1) // BLOCK_N
    total_work = num_tokens * columns
    for work in range(tl.program_id(0), total_work, tl.num_programs(0)):
        token = (work // columns).to(tl.int64)
        c0 = (work % columns) * BLOCK_N
        x_base = (token // seq_len) * stride_x_b + (token % seq_len) * stride_x_s
        acc_kv = tl.zeros((BLOCK_N,), tl.float32)
        acc_gate = tl.zeros((BLOCK_N,), tl.float32)
        for block in range(0, tl.cdiv(H, BLOCK_K)):
            offs_h = (block * BLOCK_K + tl.arange(0, BLOCK_K)).to(tl.int64)
            x_vals = tl.load(
                x_ptr + x_base + offs_h * stride_x_h, offs_h < H, other=0.0
            ).to(tl.float32)
            offs_c = (c0 + tl.arange(0, BLOCK_N)).to(tl.int64)[:, None]
            offs_k = offs_h[None, :]
            mask = (offs_c < K) & (offs_k < H)
            kv_vals = tl.load(
                wkv_ptr + offs_c * stride_kv_o + offs_k * stride_kv_h,
                mask,
                other=0.0,
            ).to(tl.float32)
            gate_vals = tl.load(
                wgate_ptr + offs_c * stride_gate_o + offs_k * stride_gate_h,
                mask,
                other=0.0,
            ).to(tl.float32)
            acc_kv += tl.sum(kv_vals * x_vals[None, :], axis=1)
            acc_gate += tl.sum(gate_vals * x_vals[None, :], axis=1)
        c = (c0 + tl.arange(0, BLOCK_N)).to(tl.int64)
        tl.store(state_proj_ptr + token * (2 * K) + c, acc_kv, c < K)
        tl.store(state_proj_ptr + token * (2 * K) + K + c, acc_gate, c < K)


# === 3. Device-side helpers (live metadata and page-table resolution) ===


@triton.jit
def _req_meta(
    cu_ptr,
    used_ptr,
    start_ptr,
    b_idx,
    num_tokens,
    seq_len,
    CMP_RATIO: tl.constexpr,
    HAS_CU: tl.constexpr,
    HAS_USED: tl.constexpr,
    HAS_START: tl.constexpr,
    RANK3: tl.constexpr,
):
    """Resolve (token_base, seq_used, start_pos, raw_groups) of one request on the device."""
    if RANK3:
        base = b_idx.to(tl.int64) * seq_len
        length = tl.full((), 0, dtype=tl.int64) + seq_len
    elif HAS_CU:
        base = tl.load(cu_ptr + b_idx).to(tl.int64)
        length = tl.maximum(tl.load(cu_ptr + b_idx + 1).to(tl.int64) - base, 0)
    else:
        base = tl.full((), 0, dtype=tl.int64)
        length = tl.full((), 0, dtype=tl.int64) + num_tokens
    used = (
        tl.minimum(tl.maximum(tl.load(used_ptr + b_idx).to(tl.int64), 0), length)
        if HAS_USED
        else length
    )
    start = (
        tl.load(start_ptr + b_idx).to(tl.int64)
        if HAS_START
        else tl.full((), 0, dtype=tl.int64)
    )
    groups = tl.maximum((start + used) // CMP_RATIO - start // CMP_RATIO, 0)
    return base, used, start, groups


@triton.jit
def _resolve_cache_block(
    block_table_ptr,
    b_idx,
    pos,
    block_size_cache,
    state_blocks,
    table_width,
    table_stride_0,
    table_stride_1,
    HAS_BLOCK_TABLE: tl.constexpr,
):
    """Map absolute position pos to (physical page, row offset in page, valid); invalid pages clamp to 0."""
    safe_pos = tl.maximum(pos, 0)
    blk = safe_pos // block_size_cache
    block_off = safe_pos - blk * block_size_cache
    if HAS_BLOCK_TABLE:
        in_tbl = (pos >= 0) & (blk < table_width)
        safe_blk = tl.where(in_tbl, blk, 0)
        phys = tl.load(
            block_table_ptr + b_idx * table_stride_0 + safe_blk * table_stride_1,
            mask=in_tbl,
            other=0,
        ).to(tl.int64)
        valid = in_tbl & (phys > 0) & (phys < state_blocks)
    else:
        phys = blk
        valid = (pos >= 0) & (blk < state_blocks)
    return tl.where(valid, phys, 0), tl.where(valid, block_off, 0), valid


# === 4. AIV paged cache-update kernel (page-aligned 2D DMA blocks + single-row decode path) ===


@triton.jit
def _store_cache_token(
    state_proj_ptr,
    state_cache_ptr,
    ape_ptr,
    c_blk,
    b_off,
    src_tok,
    pos,
    state_stride_0,
    state_stride_1,
    ape_stride_0,
    P: tl.constexpr,
    CMP_RATIO: tl.constexpr,
    CACHE_BLOCK_P: tl.constexpr,
    p_blocks: tl.constexpr,
):
    """Store one token's (kv, score + ape) into state_cache[c_blk, b_off]."""
    dst = c_blk * state_stride_0 + b_off * state_stride_1
    src = src_tok.to(tl.int64) * (2 * P)
    ape_row = pos % CMP_RATIO
    for pb in tl.static_range(p_blocks):
        offs_p = pb * CACHE_BLOCK_P + tl.arange(0, CACHE_BLOCK_P)
        pm = offs_p < P
        kv_vals = tl.load(state_proj_ptr + src + offs_p, mask=pm, other=0.0)
        tl.store(state_cache_ptr + dst + offs_p, kv_vals, mask=pm)
        sc_vals = tl.load(state_proj_ptr + src + P + offs_p, mask=pm, other=0.0)
        ape_vals = tl.load(
            ape_ptr + ape_row * ape_stride_0 + offs_p, mask=pm, other=0.0
        ).to(tl.float32)
        tl.store(state_cache_ptr + dst + P + offs_p, sc_vals + ape_vals, mask=pm)


@triton.jit(
    do_not_specialize=[
        "state_cache_ptr",
        "num_batches",
        "num_tokens",
        "seq_len",
        "num_cores",
        "block_size_cache",
        "state_blocks",
        "table_width",
        "state_stride_0",
        "state_stride_1",
        "table_stride_0",
        "table_stride_1",
        "ape_stride_0",
    ]
)
def _update_cache_kernel(
    state_proj_ptr,
    state_cache_ptr,
    block_table_ptr,
    cu_seqlens_ptr,
    seqused_ptr,
    start_pos_ptr,
    ape_ptr,
    num_batches,
    num_tokens,
    seq_len,
    num_cores,
    block_size_cache,
    state_blocks,
    table_width,
    state_stride_0,
    state_stride_1,
    table_stride_0,
    table_stride_1,
    ape_stride_0,
    P: tl.constexpr,
    CMP_RATIO: tl.constexpr,
    HAS_BLOCK_TABLE: tl.constexpr,
    HAS_CU: tl.constexpr,
    HAS_USED: tl.constexpr,
    HAS_START: tl.constexpr,
    RANK3: tl.constexpr,
    CACHE_T: tl.constexpr,
    CACHE_BLOCK_P: tl.constexpr,
    APE_REPEAT: tl.constexpr,
    APE_CONTIG: tl.constexpr,
):
    """AIV cache update: page-aligned affine 2D DMA for prefill (no APE gather), single rows for decode."""
    pid = tl.program_id(0)
    p_blocks: tl.constexpr = (P + CACHE_BLOCK_P - 1) // CACHE_BLOCK_P
    cursor = tl.full((), 0, dtype=tl.int64)

    # With a small CMP_RATIO that divides CACHE_T and a single P block, APE is loaded once
    # at entry and tiled statically (no APE traffic inside the loop)
    if APE_REPEAT and p_blocks == 1:
        offs_p0 = tl.arange(0, CACHE_BLOCK_P)
        ar = tl.arange(0, CMP_RATIO)
        ape_small = tl.load(
            ape_ptr + ar[:, None] * ape_stride_0 + offs_p0[None, :],
            mask=(offs_p0 < P)[None, :],
            other=0.0,
        ).to(tl.float32)
        ape_tiled = tl.reshape(
            tl.broadcast_to(
                ape_small[None, :, :], (CACHE_T // CMP_RATIO, CMP_RATIO, CACHE_BLOCK_P)
            ),
            (CACHE_T, CACHE_BLOCK_P),
        )

    for b_idx in range(num_batches):
        base, used, start, _ = _req_meta(
            cu_seqlens_ptr,
            seqused_ptr,
            start_pos_ptr,
            b_idx,
            num_tokens,
            seq_len,
            CMP_RATIO,
            HAS_CU,
            HAS_USED,
            HAS_START,
            RANK3,
        )
        used32, base32 = used.to(tl.int32), base.to(tl.int32)
        if CACHE_T == 1:
            rem = ((pid - (cursor % num_cores) + num_cores) % num_cores).to(tl.int32)
            for local_t in range(rem, used32, num_cores):
                pos = start + local_t
                c_blk, b_off, ok = _resolve_cache_block(
                    block_table_ptr,
                    b_idx,
                    pos,
                    block_size_cache,
                    state_blocks,
                    table_width,
                    table_stride_0,
                    table_stride_1,
                    HAS_BLOCK_TABLE,
                )
                if ok:
                    _store_cache_token(
                        state_proj_ptr,
                        state_cache_ptr,
                        ape_ptr,
                        c_blk,
                        b_off,
                        base32 + local_t,
                        pos,
                        state_stride_0,
                        state_stride_1,
                        ape_stride_0,
                        P,
                        CMP_RATIO,
                        CACHE_BLOCK_P,
                        p_blocks,
                    )
            cursor += used
        else:
            c0 = start // CACHE_T
            c1 = (start + used + CACHE_T - 1) // CACHE_T
            n_chunks = tl.maximum(c1 - c0, 0).to(tl.int32)
            rem = ((pid - (cursor % num_cores) + num_cores) % num_cores).to(tl.int32)
            to = tl.arange(0, CACHE_T)
            for cid in range(rem, n_chunks, num_cores):
                pos0 = (c0 + cid) * CACHE_T
                c_blk, b_off0, ok = _resolve_cache_block(
                    block_table_ptr,
                    b_idx,
                    pos0,
                    block_size_cache,
                    state_blocks,
                    table_width,
                    table_stride_0,
                    table_stride_1,
                    HAS_BLOCK_TABLE,
                )
                if ok:
                    t_off0 = (pos0 - start).to(tl.int32)
                    if t_off0 >= 0:
                        vt = (t_off0 + to) < used32
                        src = (base32 + t_off0 + to[:, None]) * (2 * P)
                        dst = (
                            c_blk * state_stride_0
                            + (b_off0 + to[:, None]) * state_stride_1
                        )
                        ape_row0 = (pos0 % CMP_RATIO).to(tl.int32)
                        for pb in tl.static_range(p_blocks):
                            offs_p = pb * CACHE_BLOCK_P + tl.arange(0, CACHE_BLOCK_P)
                            m2 = vt[:, None] & (offs_p < P)[None, :]
                            kv_vals = tl.load(
                                state_proj_ptr + src + offs_p[None, :],
                                mask=m2,
                                other=0.0,
                            )
                            tl.store(
                                state_cache_ptr + dst + offs_p[None, :],
                                kv_vals,
                                mask=m2,
                            )
                            sc_vals = tl.load(
                                state_proj_ptr + src + P + offs_p[None, :],
                                mask=m2,
                                other=0.0,
                            )
                            if APE_REPEAT and p_blocks == 1:
                                ape_vals = ape_tiled
                            elif APE_CONTIG:
                                ape_vals = tl.load(
                                    ape_ptr
                                    + (ape_row0 + to[:, None]) * ape_stride_0
                                    + offs_p[None, :],
                                    mask=m2,
                                    other=0.0,
                                ).to(tl.float32)
                            else:
                                ape_r = tl.where(vt, (pos0 + to) % CMP_RATIO, 0)
                                ape_vals = tl.load(
                                    ape_ptr
                                    + ape_r[:, None] * ape_stride_0
                                    + offs_p[None, :],
                                    mask=m2,
                                    other=0.0,
                                ).to(tl.float32)
                            tl.store(
                                state_cache_ptr + dst + P + offs_p[None, :],
                                sc_vals + ape_vals,
                                mask=m2,
                            )
                    else:
                        # Unaligned first chunk (at most one per request): write row by row
                        # to avoid a negative GM base
                        for off_i in range(0, CACHE_T):
                            lt = t_off0 + off_i
                            if lt >= 0 and lt < used32:
                                _store_cache_token(
                                    state_proj_ptr,
                                    state_cache_ptr,
                                    ape_ptr,
                                    c_blk,
                                    b_off0 + off_i,
                                    base32 + lt,
                                    pos0 + off_i,
                                    state_stride_0,
                                    state_stride_1,
                                    ape_stride_0,
                                    P,
                                    CMP_RATIO,
                                    CACHE_BLOCK_P,
                                    p_blocks,
                                )
            cursor += n_chunks


# === 5. AIV fused compression + RMSNorm + partial RoPE + tail zero-fill kernel ===


@triton.jit
def _accum_cache_half(
    state_cache_ptr,
    block_table_ptr,
    b_idx,
    win_start,
    smax,
    comp,
    denom,
    block_size_cache,
    state_blocks,
    table_width,
    state_stride_0,
    state_stride_1,
    table_stride_0,
    table_stride_1,
    D: tl.constexpr,
    P: tl.constexpr,
    CMP_RATIO: tl.constexpr,
    COL_OFF: tl.constexpr,
    HAS_BLOCK_TABLE: tl.constexpr,
    SINGLE_BLOCK: tl.constexpr,
    BLOCK_D: tl.constexpr,
    INNER_G: tl.constexpr,
):
    """Accumulate half window [win_start, win_start+CMP_RATIO): 2D DMA in a page, element-wise across pages."""
    offs_d = tl.arange(0, BLOCK_D)
    valid_d = offs_d < D
    step_rng = tl.arange(0, INNER_G)
    if SINGLE_BLOCK:
        c_blk, b_off0, ok = _resolve_cache_block(
            block_table_ptr,
            b_idx,
            win_start,
            block_size_cache,
            state_blocks,
            table_width,
            table_stride_0,
            table_stride_1,
            HAS_BLOCK_TABLE,
        )
        if ok:
            blk_base = c_blk * state_stride_0
            for g_base in range(0, CMP_RATIO, INNER_G):
                g_offs = g_base + step_rng
                m = (g_offs < CMP_RATIO)[:, None] & valid_d[None, :]
                c_base = blk_base + (b_off0 + g_offs[:, None]) * state_stride_1
                kv_vals = tl.load(
                    state_cache_ptr + c_base + (COL_OFF + offs_d[None, :]),
                    mask=m,
                    other=0.0,
                ).to(tl.float32)
                sc_vals = tl.load(
                    state_cache_ptr + c_base + (P + COL_OFF + offs_d[None, :]),
                    mask=m,
                    other=_NEG_INF,
                ).to(tl.float32)
                new_max = tl.maximum(smax, tl.max(sc_vals, axis=0))
                scale = tl.where(denom > 0, tl.exp(smax - new_max), 0.0)
                weights = tl.where(m, tl.exp(sc_vals - new_max[None, :]), 0.0)
                comp = comp * scale + tl.sum(weights * kv_vals, axis=0)
                denom = denom * scale + tl.sum(weights, axis=0)
                smax = new_max
    else:
        for g_base in range(0, CMP_RATIO, INNER_G):
            g_offs = g_base + step_rng
            pos = win_start + g_offs
            c_blk, b_off, c_ok = _resolve_cache_block(
                block_table_ptr,
                b_idx,
                pos,
                block_size_cache,
                state_blocks,
                table_width,
                table_stride_0,
                table_stride_1,
                HAS_BLOCK_TABLE,
            )
            m = ((g_offs < CMP_RATIO) & c_ok)[:, None] & valid_d[None, :]
            c_base = c_blk[:, None] * state_stride_0 + b_off[:, None] * state_stride_1
            kv_vals = tl.load(
                state_cache_ptr + c_base + (COL_OFF + offs_d[None, :]),
                mask=m,
                other=0.0,
            ).to(tl.float32)
            sc_vals = tl.load(
                state_cache_ptr + c_base + (P + COL_OFF + offs_d[None, :]),
                mask=m,
                other=_NEG_INF,
            ).to(tl.float32)
            new_max = tl.maximum(smax, tl.max(sc_vals, axis=0))
            scale = tl.where(denom > 0, tl.exp(smax - new_max), 0.0)
            weights = tl.where(m, tl.exp(sc_vals - new_max[None, :]), 0.0)
            comp = comp * scale + tl.sum(weights * kv_vals, axis=0)
            denom = denom * scale + tl.sum(weights, axis=0)
            smax = new_max
    return smax, comp, denom


@triton.jit
def _store_norm_rope_row(
    comp_vec,
    norm_weight,
    rope_sin_ptr,
    rope_cos_ptr,
    output_ptr,
    row,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    ROPE_HEAD_DIM: tl.constexpr,
    BLOCK_R: tl.constexpr,
    NORM_EPS: tl.constexpr,
    ROTARY_MODE: tl.constexpr,
):
    """RMSNorm one compressed vector and apply the partial RoPE (mode 1/2, any even ROPE_HEAD_DIM)."""
    offs_d = tl.arange(0, BLOCK_D)
    valid_d = offs_d < D
    row64 = row.to(tl.int64)
    clean = comp_vec if BLOCK_D == D else tl.where(valid_d, comp_vec, 0.0)
    normed = (
        clean
        * (1.0 / tl.sqrt(tl.sum(clean * clean, axis=0) / D + NORM_EPS))
        * norm_weight
    )

    if ROPE_HEAD_DIM <= 0:
        tl.store(output_ptr + row64 * D + offs_d, normed, mask=valid_d)
        return

    rope_start: tl.constexpr = D - ROPE_HEAD_DIM
    tl.store(output_ptr + row64 * D + offs_d, normed, mask=offs_d < rope_start)
    if ROTARY_MODE == 2:
        r_offs = tl.arange(0, BLOCK_R)
        rm = r_offs < ROPE_HEAD_DIM
        r_vec = tl.gather(normed, tl.minimum(rope_start + r_offs, BLOCK_D - 1), axis=0)
        rsin = tl.load(
            rope_sin_ptr + row64 * ROPE_HEAD_DIM + r_offs, mask=rm, other=0.0
        ).to(tl.float32)
        rcos = tl.load(
            rope_cos_ptr + row64 * ROPE_HEAD_DIM + r_offs, mask=rm, other=1.0
        ).to(tl.float32)
        ve, vo = tl.split(tl.reshape(r_vec, (BLOCK_R // 2, 2)))
        se, so = tl.split(tl.reshape(rsin, (BLOCK_R // 2, 2)))
        ce, co = tl.split(tl.reshape(rcos, (BLOCK_R // 2, 2)))
        tl.store(
            output_ptr + row64 * D + rope_start + r_offs,
            tl.interleave(ve * ce - vo * se, vo * co + ve * so),
            mask=rm,
        )
    else:
        half: tl.constexpr = ROPE_HEAD_DIM // 2
        h_offs = tl.arange(0, BLOCK_R // 2)
        hm = h_offs < half
        v1 = tl.gather(normed, tl.minimum(rope_start + h_offs, BLOCK_D - 1), axis=0)
        v2 = tl.gather(
            normed, tl.minimum(rope_start + half + h_offs, BLOCK_D - 1), axis=0
        )
        s1 = tl.load(
            rope_sin_ptr + row64 * ROPE_HEAD_DIM + h_offs, mask=hm, other=0.0
        ).to(tl.float32)
        s2 = tl.load(
            rope_sin_ptr + row64 * ROPE_HEAD_DIM + half + h_offs, mask=hm, other=0.0
        ).to(tl.float32)
        c1 = tl.load(
            rope_cos_ptr + row64 * ROPE_HEAD_DIM + h_offs, mask=hm, other=1.0
        ).to(tl.float32)
        c2 = tl.load(
            rope_cos_ptr + row64 * ROPE_HEAD_DIM + half + h_offs, mask=hm, other=1.0
        ).to(tl.float32)
        tl.store(
            output_ptr + row64 * D + rope_start + h_offs, v1 * c1 - v2 * s1, mask=hm
        )
        tl.store(
            output_ptr + row64 * D + rope_start + half + h_offs,
            v2 * c2 + v1 * s2,
            mask=hm,
        )


@triton.jit(
    do_not_specialize=[
        "state_cache_ptr",
        "num_batches",
        "num_tokens",
        "seq_len",
        "num_cores",
        "flat_rows",
        "out_per_batch",
        "block_size_cache",
        "state_blocks",
        "table_width",
        "state_stride_0",
        "state_stride_1",
        "table_stride_0",
        "table_stride_1",
    ]
)
def _compress_norm_rope_kernel(
    state_cache_ptr,
    block_table_ptr,
    cu_seqlens_ptr,
    seqused_ptr,
    start_pos_ptr,
    norm_weight_ptr,
    rope_sin_ptr,
    rope_cos_ptr,
    output_ptr,
    num_batches,
    num_tokens,
    seq_len,
    num_cores,
    flat_rows,
    out_per_batch,
    block_size_cache,
    state_blocks,
    table_width,
    state_stride_0,
    state_stride_1,
    table_stride_0,
    table_stride_1,
    D: tl.constexpr,
    P: tl.constexpr,
    CMP_RATIO: tl.constexpr,
    COFF: tl.constexpr,
    HAS_BLOCK_TABLE: tl.constexpr,
    HAS_CU: tl.constexpr,
    HAS_USED: tl.constexpr,
    HAS_START: tl.constexpr,
    RANK3: tl.constexpr,
    SINGLE_BLOCK: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_R: tl.constexpr,
    INNER_G: tl.constexpr,
    NORM_EPS: tl.constexpr,
    ROPE_HEAD_DIM: tl.constexpr,
    ROTARY_MODE: tl.constexpr,
):
    """AIV post-processing: compress from state_cache, RMSNorm, partial RoPE and zero-fill of padded rows."""
    pid = tl.program_id(0)
    offs_d = tl.arange(0, BLOCK_D)
    valid_d = offs_d < D
    norm_weight = tl.load(norm_weight_ptr + offs_d, mask=valid_d, other=1.0).to(
        tl.float32
    )
    grp_cursor = tl.full((), 0, dtype=tl.int64)
    out_cursor = tl.full((), 0, dtype=tl.int64)

    for b_idx in range(num_batches):
        _, _, start, raw_groups = _req_meta(
            cu_seqlens_ptr,
            seqused_ptr,
            start_pos_ptr,
            b_idx,
            num_tokens,
            seq_len,
            CMP_RATIO,
            HAS_CU,
            HAS_USED,
            HAS_START,
            RANK3,
        )
        if RANK3:
            out_base = b_idx.to(tl.int64) * out_per_batch
            n_groups = tl.minimum(raw_groups, out_per_batch)
        else:
            out_base = out_cursor
            n_groups = tl.minimum(raw_groups, tl.maximum(flat_rows - out_cursor, 0))
            out_cursor += n_groups

        n_groups32 = n_groups.to(tl.int32)
        if n_groups32 > 0:
            rem_g = ((pid - (grp_cursor % num_cores) + num_cores) % num_cores).to(
                tl.int32
            )
            for g_idx in range(rem_g, n_groups32, num_cores):
                group_start = (start // CMP_RATIO + g_idx) * CMP_RATIO
                smax = tl.full((BLOCK_D,), _NEG_INF, dtype=tl.float32)
                comp = tl.zeros((BLOCK_D,), dtype=tl.float32)
                denom = tl.zeros((BLOCK_D,), dtype=tl.float32)
                if COFF == 2:
                    smax, comp, denom = _accum_cache_half(
                        state_cache_ptr,
                        block_table_ptr,
                        b_idx,
                        group_start - CMP_RATIO,
                        smax,
                        comp,
                        denom,
                        block_size_cache,
                        state_blocks,
                        table_width,
                        state_stride_0,
                        state_stride_1,
                        table_stride_0,
                        table_stride_1,
                        D,
                        P,
                        CMP_RATIO,
                        0,
                        HAS_BLOCK_TABLE,
                        SINGLE_BLOCK,
                        BLOCK_D,
                        INNER_G,
                    )
                col_r: tl.constexpr = D if COFF == 2 else 0
                smax, comp, denom = _accum_cache_half(
                    state_cache_ptr,
                    block_table_ptr,
                    b_idx,
                    group_start,
                    smax,
                    comp,
                    denom,
                    block_size_cache,
                    state_blocks,
                    table_width,
                    state_stride_0,
                    state_stride_1,
                    table_stride_0,
                    table_stride_1,
                    D,
                    P,
                    CMP_RATIO,
                    col_r,
                    HAS_BLOCK_TABLE,
                    SINGLE_BLOCK,
                    BLOCK_D,
                    INNER_G,
                )
                comp_vec = tl.where(denom > 0, comp / denom, 0.0)
                _store_norm_rope_row(
                    comp_vec,
                    norm_weight,
                    rope_sin_ptr,
                    rope_cos_ptr,
                    output_ptr,
                    out_base + g_idx,
                    D,
                    BLOCK_D,
                    ROPE_HEAD_DIM,
                    BLOCK_R,
                    NORM_EPS,
                    ROTARY_MODE,
                )
            grp_cursor += n_groups

        if RANK3:
            if n_groups < out_per_batch:
                rem_pad = (out_per_batch - n_groups).to(tl.int32)
                for u_idx in range(pid, rem_pad, num_cores):
                    tl.store(
                        output_ptr + (out_base + n_groups + u_idx) * D + offs_d,
                        tl.zeros((BLOCK_D,), dtype=tl.float32),
                        mask=valid_d,
                    )

    if not RANK3:
        if out_cursor < flat_rows:
            rem_pad = (flat_rows - out_cursor).to(tl.int32)
            for row_off in range(pid, rem_pad, num_cores):
                tl.store(
                    output_ptr + (out_cursor + row_off) * D + offs_d,
                    tl.zeros((BLOCK_D,), dtype=tl.float32),
                    mask=valid_d,
                )


# === 6. Input validation, workspace and public entries ===


def _ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b if a > 0 else 0


def _check(ok: bool, msg: str, err=ValueError) -> None:
    if not ok:
        raise err(msg)


@dataclass
class CompressorWorkspace:
    """Preallocated workspace: intermediate buffers plus per-version launch plans and ACL graphs."""

    batch: int
    total_tokens: int
    flat_rows: int
    out_per_batch: int
    project_rows: int
    output: torch.Tensor
    state_proj: torch.Tensor
    launches: tuple[Callable[[], None], ...] = ()
    acl_graph: object | None = None
    acl_graph_stream: object | None = None
    version: str = "v0"
    launches_by_version: dict[str, tuple[Callable[[], None], ...]] = field(
        default_factory=dict, repr=False
    )
    graphs_by_version: dict[str, tuple[object, object]] = field(
        default_factory=dict, repr=False
    )
    launch_binder: Callable | None = field(default=None, repr=False)


def _proj_tile_shape(
    total_tokens: int, proj_dim: int, coff: int, head_dim: int, aic_num: int
) -> tuple[int, int]:
    """Choose (BLOCK_M, BLOCK_N) from the token count, projection width and AIC count."""
    if total_tokens >= 128:
        wide = coff == 1 and head_dim >= 512
        return (128 if (wide or coff == 2) else 256), (256 if wide else 128)
    block_m = 32 if total_tokens <= 32 else (64 if total_tokens <= 64 else 128)
    target_n = triton.next_power_of_2(max(triton.cdiv(2 * proj_dim, aic_num), 32))
    return block_m, min(128, max(32, target_n))


def _bind_compressor_launches(
    workspace: CompressorWorkspace,
    *,
    x: torch.Tensor,
    wkv: torch.Tensor,
    wgate: torch.Tensor,
    state_cache: torch.Tensor,
    ape: torch.Tensor,
    norm_weight: torch.Tensor,
    rope_sin: torch.Tensor,
    rope_cos: torch.Tensor,
    state_block_table: torch.Tensor | None,
    cu_seqlens: torch.Tensor | None,
    seqused: torch.Tensor | None,
    start_pos: torch.Tensor | None,
    rope_head_dim: int,
    cmp_ratio: int,
    coff: int,
    norm_eps: float,
    rotary_mode: int,
    compile_hint,
) -> tuple[Callable[[], None], ...]:
    """Bind the three kernels (AIC projection, AIV cache update, AIV post-processing) for one input."""
    hidden_size, head_dim = x.shape[-1], int(norm_weight.shape[0])
    proj_dim, total_tokens = coff * head_dim, workspace.total_tokens
    if total_tokens == 0 and workspace.flat_rows == 0:
        return ()

    rsin_2d = rope_sin.reshape(-1, rope_head_dim)
    rcos_2d = rope_cos.reshape(-1, rope_head_dim)
    vc_num, aic_num = _get_npu_core_counts()
    has_tbl = state_block_table is not None
    block_size_cache = int(state_cache.shape[1])
    dummy = workspace.state_proj
    meta_args = (
        state_block_table if has_tbl else dummy,
        cu_seqlens if cu_seqlens is not None else dummy,
        seqused if seqused is not None else dummy,
        start_pos if start_pos is not None else dummy,
    )
    seq_len = int(x.shape[1]) if x.dim() == 3 else 0
    state_blocks = int(state_cache.shape[0])
    table_width = (
        int(state_block_table.shape[1]) if has_tbl else int(state_cache.shape[0])
    )
    state_stride_0 = int(state_cache.stride(0))
    state_stride_1 = int(state_cache.stride(1))
    table_stride_0 = int(state_block_table.stride(0)) if has_tbl else 0
    table_stride_1 = int(state_block_table.stride(1)) if has_tbl else 0
    flag_kw = dict(
        HAS_BLOCK_TABLE=has_tbl,
        HAS_CU=cu_seqlens is not None,
        HAS_USED=seqused is not None,
        HAS_START=start_pos is not None,
        RANK3=x.dim() == 3,
    )
    launches: list[Callable[[], None]] = []

    # 1. AIC projection (always launches[0], satisfies the version contract, reads wkv/wgate directly)
    if total_tokens > 0:
        if x.is_contiguous() and wkv.is_contiguous() and wgate.is_contiguous():
            x_2d = x.reshape(total_tokens, hidden_size)
            block_m, block_n = _proj_tile_shape(
                total_tokens, proj_dim, coff, head_dim, aic_num
            )
            blocks_m, blocks_p = _ceil_div(total_tokens, block_m), _ceil_div(
                proj_dim, block_n
            )
            tiles = blocks_m * 2 * blocks_p
            proj_progs = min(tiles, aic_num)
            block_k = _select_projection_block_k(
                block_m + block_n, x_2d.element_size(), hidden_size
            )
            wgate_delta = (wgate.data_ptr() - wkv.data_ptr()) // wkv.element_size()
            launches.append(
                partial(
                    _project_kernel[(proj_progs,)],
                    x_2d,
                    wkv,
                    wgate_delta,
                    workspace.state_proj,
                    total_tokens,
                    workspace.project_rows,
                    tiles,
                    proj_progs,
                    H=hidden_size,
                    P=proj_dim,
                    BLOCKS_P=blocks_p,
                    BLOCK_M=block_m,
                    BLOCK_N=block_n,
                    BLOCK_K=block_k,
                    COMPILE_HINT=compile_hint,
                )
            )
        else:
            block_n_s = min(32, triton.next_power_of_2(proj_dim))
            block_k_s = min(32, triton.next_power_of_2(hidden_size))
            strided_progs = min(total_tokens * _ceil_div(proj_dim, block_n_s), vc_num)
            launches.append(
                partial(
                    _project_strided_pair_kernel[(strided_progs,)],
                    x,
                    wkv,
                    wgate,
                    workspace.state_proj,
                    total_tokens,
                    seq_len if x.dim() == 3 else total_tokens,
                    int(x.stride(0)) if x.dim() == 3 else 0,
                    int(x.stride(1)) if x.dim() == 3 else int(x.stride(0)),
                    int(x.stride(-1)),
                    int(wkv.stride(0)),
                    int(wkv.stride(1)),
                    int(wgate.stride(0)),
                    int(wgate.stride(1)),
                    H=hidden_size,
                    K=proj_dim,
                    BLOCK_N=block_n_s,
                    BLOCK_K=block_k_s,
                )
            )

        # 2. AIV page-aligned cache update: CACHE_T x CACHE_BLOCK_P <= 8192 by UB capacity
        #    (32 KiB per tensor)
        cache_cores = min(max(total_tokens, 1), vc_num)
        cache_bp = min(1024, triton.next_power_of_2(proj_dim))
        cache_t = (
            1 if total_tokens <= cache_cores else min(32, max(1, 8192 // cache_bp))
        )
        while cache_t > 1 and block_size_cache % cache_t != 0:
            cache_t //= 2
        ape_repeat = (
            cache_t > 1
            and cmp_ratio <= 8
            and (cmp_ratio & (cmp_ratio - 1) == 0)
            and cache_t % cmp_ratio == 0
        )
        ape_contig = (
            cache_t > 1
            and not ape_repeat
            and cmp_ratio >= cache_t
            and cmp_ratio % cache_t == 0
        )
        launches.append(
            partial(
                _update_cache_kernel[(cache_cores,)],
                workspace.state_proj,
                state_cache,
                *meta_args,
                ape,
                workspace.batch,
                total_tokens,
                seq_len,
                cache_cores,
                block_size_cache,
                state_blocks,
                table_width,
                state_stride_0,
                state_stride_1,
                table_stride_0,
                table_stride_1,
                int(ape.stride(0)),
                P=proj_dim,
                CMP_RATIO=cmp_ratio,
                CACHE_T=cache_t,
                CACHE_BLOCK_P=cache_bp,
                APE_REPEAT=ape_repeat,
                APE_CONTIG=ape_contig,
                **flag_kw,
            )
        )

    # 3. AIV fused compression + RMSNorm + RoPE + tail zero-fill (reads state_cache, light UB use)
    if workspace.flat_rows > 0:
        cmp_cores = min(workspace.flat_rows, vc_num)
        block_d = triton.next_power_of_2(head_dim)
        block_r = (
            max(2, triton.next_power_of_2(rope_head_dim)) if rope_head_dim > 0 else 2
        )
        inner_g = min(
            16 if (coff == 1 and block_d <= 512) else 8,
            triton.next_power_of_2(cmp_ratio),
        )
        launches.append(
            partial(
                _compress_norm_rope_kernel[(cmp_cores,)],
                state_cache,
                *meta_args,
                norm_weight,
                rsin_2d,
                rcos_2d,
                workspace.output,
                workspace.batch,
                total_tokens,
                seq_len,
                cmp_cores,
                workspace.flat_rows,
                workspace.out_per_batch,
                block_size_cache,
                state_blocks,
                table_width,
                state_stride_0,
                state_stride_1,
                table_stride_0,
                table_stride_1,
                D=head_dim,
                P=proj_dim,
                CMP_RATIO=cmp_ratio,
                COFF=coff,
                SINGLE_BLOCK=(
                    block_size_cache % cmp_ratio == 0
                    and (cmp_ratio & (cmp_ratio - 1) == 0)
                ),
                BLOCK_D=block_d,
                BLOCK_R=block_r,
                INNER_G=inner_g,
                NORM_EPS=float(norm_eps),
                ROPE_HEAD_DIM=rope_head_dim,
                ROTARY_MODE=rotary_mode,
                **flag_kw,
            )
        )
    return tuple(launches)


def _select_workspace_version(
    workspace: CompressorWorkspace, *, version_config=None
) -> str:
    """Switch the workspace to the version selected by the environment variable."""
    version, compile_hint = (
        _get_version_config() if version_config is None else version_config
    )
    if version == workspace.version and workspace.launches:
        return version
    if version not in workspace.launches_by_version:
        _check(
            workspace.launch_binder is not None,
            "workspace was not created by prepare_compressor_workspace",
            RuntimeError,
        )
        workspace.launches_by_version[version] = workspace.launch_binder(
            compile_hint=compile_hint
        )
    workspace.launches = workspace.launches_by_version[version]
    workspace.version = version
    workspace.acl_graph, workspace.acl_graph_stream = workspace.graphs_by_version.get(
        version, (None, None)
    )
    return version


def _run_launches(workspace: CompressorWorkspace) -> None:
    for launch in workspace.launches:
        launch()


def prepare_compressor_workspace(
    x: torch.Tensor,
    wkv: torch.Tensor,
    wgate: torch.Tensor,
    state_cache: torch.Tensor,
    ape: torch.Tensor,
    norm_weight: torch.Tensor,
    rope_sin: torch.Tensor,
    rope_cos: torch.Tensor,
    state_block_table: torch.Tensor | None = None,
    cu_seqlens: torch.Tensor | None = None,
    seqused: torch.Tensor | None = None,
    start_pos: torch.Tensor | None = None,
    rope_head_dim: int = 64,
    cmp_ratio: int = 128,
    coff: int = 1,
    norm_eps: float = 1e-6,
    rotary_mode: int = 2,
    cache_mode: int = 1,
    metadata: CompressorBatchMetadata | None = None,
    out: torch.Tensor | None = None,
) -> CompressorWorkspace:
    """Validate inputs and shapes, allocate the projection buffer and bind the launches (no D2H sync).

    If ``metadata`` is provided, all fields are checked against the workspace
    dimensions for caller-side consistency; kernels still read live device
    metadata (``cu_seqlens``, ``seqused``, ``start_pos``) on every launch so
    ACL Graph replay reflects in-place updates.
    """
    version_config = _get_version_config()
    inputs = dict(
        x=x,
        wkv=wkv,
        wgate=wgate,
        state_cache=state_cache,
        ape=ape,
        norm_weight=norm_weight,
        rope_sin=rope_sin,
        rope_cos=rope_cos,
        state_block_table=state_block_table,
        cu_seqlens=cu_seqlens,
        seqused=seqused,
        start_pos=start_pos,
        rope_head_dim=rope_head_dim,
        cmp_ratio=cmp_ratio,
        coff=coff,
        norm_eps=norm_eps,
        rotary_mode=rotary_mode,
        cache_mode=cache_mode,
    )
    batch, out_per_batch, final_shape = validate_compressor_inputs(inputs, out)
    head_dim = int(norm_weight.numel())
    proj_dim = coff * head_dim
    total_tokens = x.numel() // x.shape[-1]
    flat_rows = final_shape[0] if x.dim() == 2 else final_shape[0] * final_shape[1]
    validate_batch_metadata(
        metadata, batch=batch, rows=flat_rows, output_per_batch=out_per_batch
    )
    output = (
        torch.empty(final_shape, device=x.device, dtype=x.dtype) if out is None else out
    )

    _, aic_num = _get_npu_core_counts()
    block_m, _ = _proj_tile_shape(total_tokens, proj_dim, coff, head_dim, aic_num)
    project_rows = _ceil_div(total_tokens, block_m) * block_m if total_tokens > 0 else 0
    workspace = CompressorWorkspace(
        batch=batch,
        total_tokens=total_tokens,
        flat_rows=flat_rows,
        out_per_batch=out_per_batch,
        project_rows=project_rows,
        output=output,
        state_proj=torch.empty(
            (max(project_rows + 32, 1), 2 * proj_dim),
            device=x.device,
            dtype=torch.float32,
        ),
    )
    workspace.launch_binder = partial(
        _bind_compressor_launches,
        workspace,
        x=x,
        wkv=wkv,
        wgate=wgate,
        state_cache=state_cache,
        ape=ape,
        norm_weight=norm_weight,
        rope_sin=rope_sin,
        rope_cos=rope_cos,
        state_block_table=state_block_table,
        cu_seqlens=cu_seqlens,
        seqused=seqused,
        start_pos=start_pos,
        rope_head_dim=rope_head_dim,
        cmp_ratio=cmp_ratio,
        coff=coff,
        norm_eps=norm_eps,
        rotary_mode=rotary_mode,
    )
    _select_workspace_version(workspace, version_config=version_config)
    return workspace


def compressor_prepared(
    workspace: CompressorWorkspace, *, out: torch.Tensor | None = None
) -> torch.Tensor:
    """Run the kernel list of a prepared workspace (steady-state inference and benchmark hot path)."""
    _select_workspace_version(workspace)
    _check(
        out is None or out is workspace.output,
        "out must be the tensor bound by prepare_compressor_workspace",
    )
    _run_launches(workspace)
    return workspace.output


def capture_compressor_graph(
    workspace: CompressorWorkspace, *, warmup: int = 3
) -> None:
    """Capture the current version into a fixed-shape ACL graph (weights and metadata may change in place)."""
    version = _select_workspace_version(workspace)
    _check(warmup >= 0, "warmup must be non-negative")
    import torch_npu  # noqa: F401

    for _ in range(warmup):
        _run_launches(workspace)
    torch.npu.synchronize()
    graph, stream = torch.npu.NPUGraph(), torch.npu.Stream()
    with torch.npu.graph(graph, stream=stream):
        _run_launches(workspace)
    torch.npu.synchronize()
    workspace.graphs_by_version[version] = (graph, stream)
    workspace.acl_graph, workspace.acl_graph_stream = graph, stream


def compressor_graph_replay(
    workspace: CompressorWorkspace, *, out: torch.Tensor | None = None
) -> torch.Tensor:
    """Replay the ACL graph captured for the current version."""
    version = _select_workspace_version(workspace)
    _check(
        out is None or out is workspace.output,
        "out must be the tensor bound by prepare_compressor_workspace",
    )
    _check(
        workspace.acl_graph is not None,
        f"compressor ACL Graph has not been captured for {version}",
        RuntimeError,
    )
    workspace.acl_graph.replay()
    return workspace.output


def compressor(
    x: torch.Tensor,
    wkv: torch.Tensor,
    wgate: torch.Tensor,
    state_cache: torch.Tensor,
    ape: torch.Tensor,
    norm_weight: torch.Tensor,
    rope_sin: torch.Tensor,
    rope_cos: torch.Tensor,
    state_block_table: torch.Tensor | None = None,
    cu_seqlens: torch.Tensor | None = None,
    seqused: torch.Tensor | None = None,
    start_pos: torch.Tensor | None = None,
    rope_head_dim: int = 64,
    cmp_ratio: int = 128,
    coff: int = 1,
    norm_eps: float = 1e-6,
    rotary_mode: int = 2,
    cache_mode: int = 1,
    workspace: CompressorWorkspace | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Public entry: reuse a given workspace, or prepare one and run it."""
    logger.debug("GEMS_ASCEND COMPRESSOR")
    _get_version_config()
    if workspace is None:
        workspace = prepare_compressor_workspace(
            x,
            wkv,
            wgate,
            state_cache,
            ape,
            norm_weight,
            rope_sin,
            rope_cos,
            state_block_table=state_block_table,
            cu_seqlens=cu_seqlens,
            seqused=seqused,
            start_pos=start_pos,
            rope_head_dim=rope_head_dim,
            cmp_ratio=cmp_ratio,
            coff=coff,
            norm_eps=norm_eps,
            rotary_mode=rotary_mode,
            cache_mode=cache_mode,
            out=out,
        )
    return compressor_prepared(workspace, out=out)


__all__ = [
    "CompressorBatchMetadata",
    "CompressorWorkspace",
    "build_compressor_metadata",
    "capture_compressor_graph",
    "compressor",
    "compressor_graph_replay",
    "compressor_prepared",
    "prepare_compressor_workspace",
]
