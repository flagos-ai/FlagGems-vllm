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

import functools
import hashlib
import os
import struct
import subprocess
import tempfile
from pathlib import Path
from typing import Optional

import torch
import triton
import triton.language as tl
from triton.runtime.cache import get_cache_manager

from flaggems_vllm.utils import libentry

COMMON_HEADER = Path(__file__).with_name("flash_mla_int8_common.cuh")


@functools.lru_cache(maxsize=None)
def is_supported_metax_device(device_index: int) -> bool:
    return torch.cuda.get_device_capability(device_index) == (8, 0)


def device_index_of(tensor: torch.Tensor) -> int:
    index = tensor.device.index
    return torch.cuda.current_device() if index is None else index


def scale_log2_hex(scale: float) -> str:
    value = struct.unpack("f", struct.pack("f", scale * 1.4426950408889634))[0]
    return value.hex() + "f"


@libentry()
@triton.jit
def merge_int8_partials(
    Partial,
    Stats,
    Output,
    LSE,
    B: tl.constexpr,
    H: tl.constexpr,
    SQ: tl.constexpr,
    SPLITS: tl.constexpr,
    NORMALIZED: tl.constexpr = False,
):
    batch = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1).to(tl.int64)
    splits = tl.arange(0, triton.next_power_of_2(SPLITS))
    splits_i64 = splits.to(tl.int64)
    dims = tl.arange(0, 512)
    merged_heads = H * SQ
    maxima = tl.load(
        Stats + (splits_i64 * 2 * B + batch) * merged_heads + head,
        splits < SPLITS,
        -float("inf"),
    )
    maximum = tl.max(maxima, 0)
    safe_maximum = tl.where(maximum == -float("inf"), 0.0, maximum)
    weights = tl.exp2(maxima - safe_maximum)
    sums = tl.load(
        Stats + ((splits_i64 * 2 + 1) * B + batch) * merged_heads + head,
        splits < SPLITS,
        0,
    )
    denominator = tl.sum(sums * weights, 0)
    values = tl.load(
        Partial
        + ((splits_i64[:, None] * B + batch) * merged_heads + head) * 512
        + dims[None, :],
        splits[:, None] < SPLITS,
        0,
    )
    if NORMALIZED:
        weights = sums * weights / tl.where(denominator > 0, denominator, 1.0)
        output = tl.sum(values * weights[:, None], 0)
    else:
        output = tl.sum(values * weights[:, None], 0) / tl.where(
            denominator > 0, denominator, 1.0
        )
    tl.store(Output + (batch * merged_heads + head) * 512 + dims, output)
    logsum = tl.where(
        denominator > 0,
        maximum * 0.6931471805599453 + tl.log(denominator),
        float("inf"),
    )
    tl.store(LSE + (batch * H + head % H) * SQ + head // H, logsum)


@libentry()
@triton.jit
def merge_int8_probabilities(
    Stats,
    Metadata,
    PS,
    LSE,
    Lengths,
    SplitFlag,
    LS: tl.constexpr,
    B: tl.constexpr,
    LENGTH_BLOCK: tl.constexpr,
    H: tl.constexpr,
    SQ: tl.constexpr,
    ROWS: tl.constexpr,
    SPLITS: tl.constexpr,
    ADAPTIVE: tl.constexpr,
    SORT_BATCHES: tl.constexpr = False,
    BatchOrder=None,
):
    rows = tl.program_id(0) * 32 + tl.arange(0, 32)
    positions = tl.arange(0, SPLITS * 4)
    row_batches = rows // (H * SQ)
    row_heads = rows % (H * SQ)
    offsets = (
        (row_batches[:, None].to(tl.int64) * SPLITS * 3 + (positions[None, :] // 4) * 3)
        * 4
        + positions[None, :] % 4
    ) * H * SQ + row_heads[:, None]
    maxima = tl.load(Stats + offsets, rows[:, None] < ROWS, -float("inf"))
    weighted_maxima = tl.load(Stats + offsets + 4 * H * SQ, rows[:, None] < ROWS, 0.0)
    local_denominators = tl.load(
        Stats + offsets + 8 * H * SQ, rows[:, None] < ROWS, 0.0
    )
    maximum = tl.max(maxima, 1)
    safe = tl.where(maximum == -float("inf"), 0.0, maximum)
    weights = tl.exp2(maxima - safe[:, None])
    denominator = tl.sum(local_denominators * weights, 1)
    scale = tl.maximum(tl.max(weighted_maxima * weights, 1), 1.0e-30)
    output_scale = scale / tl.where(denominator > 0, denominator, 1.0)
    logsum = tl.where(
        denominator > 0,
        maximum * 0.6931471805599453 + tl.log(denominator),
        float("inf"),
    )
    tl.store(
        LSE + (row_batches * H + row_heads % H) * SQ + row_heads // H,
        logsum,
        rows < ROWS,
    )
    tl.store(Metadata + rows * 2, safe, rows < ROWS)
    tl.store(Metadata + rows * 2 + 1, 1.0 / scale, rows < ROWS)
    tl.store(PS + rows, output_scale, rows < ROWS)
    if tl.program_id(0) == 0:
        if ADAPTIVE:
            maximum_length = tl.full((), -2147483648, tl.int32)
            minimum_length = tl.full((), 2147483647, tl.int32)
            for base in range(0, B, LENGTH_BLOCK):
                batches = base + tl.arange(0, LENGTH_BLOCK)
                valid = batches < B
                lengths = tl.load(Lengths + batches * LS, valid, 0)
                maximum_length = tl.maximum(
                    maximum_length, tl.max(tl.where(valid, lengths, -2147483648), 0)
                )
                minimum_length = tl.minimum(
                    minimum_length, tl.min(tl.where(valid, lengths, 2147483647), 0)
                )
            tl.store(SplitFlag, maximum_length != minimum_length)
        else:
            tl.store(SplitFlag, 0)
        if SORT_BATCHES:
            tl.static_assert(B == 1 or BatchOrder is not None)
            # Reuse the ordering already computed before QK.
            for base in range(0, B, LENGTH_BLOCK):
                batches = base + tl.arange(0, LENGTH_BLOCK)
                ordered = (
                    tl.load(BatchOrder + batches, batches < B, 0)
                    if BatchOrder is not None
                    else batches
                )
                tl.store(SplitFlag + 1 + batches, ordered, batches < B)


@libentry()
@triton.jit
def merge_int8_values(
    Partial,
    Scale,
    Output,
    SplitFlag,
    B: tl.constexpr,
    H: tl.constexpr,
    SQ: tl.constexpr,
    SPLITS: tl.constexpr,
    UNIFORM_SPLITS: tl.constexpr,
):
    if SplitFlag is None:
        split_count = SPLITS
    else:
        split_count = tl.where(tl.load(SplitFlag) != 0, SPLITS, UNIFORM_SPLITS)
    if split_count > 1:
        batch = tl.program_id(0)
        heads = tl.program_id(1) * 4 + tl.arange(0, 4)
        dims = tl.arange(0, 512)
        offsets = (batch.to(tl.int64) * H * SQ + heads[:, None]) * 512 + dims[None, :]
        accumulator = tl.zeros((4, 512), tl.float32)
        # Native PV leaves inactive partition buffers unwritten.
        for split in tl.static_range(SPLITS):
            values = tl.load(
                Partial + split * B * H * SQ * 512 + offsets,
                (heads[:, None] < H * SQ) & (split < split_count),
                0.0,
            )
            accumulator += values
        scale = tl.load(Scale + batch * H * SQ + heads, heads < H * SQ, 0.0)
        tl.store(
            Output + offsets, accumulator * scale[:, None], heads[:, None] < H * SQ
        )


@libentry()
@triton.jit
def sort_batches_by_length(
    Lengths, Order, LS: tl.constexpr, B: tl.constexpr, BLOCK: tl.constexpr
):
    batches = tl.arange(0, BLOCK)
    lengths = tl.load(Lengths + batches * LS, batches < B, 0)
    maximum = tl.max(lengths, 0)
    minimum = tl.min(tl.where(batches < B, lengths, 2147483647), 0)
    if maximum != minimum:
        keys = tl.where(batches < B, lengths * BLOCK + batches, -1)
        ordered = tl.sort(keys, descending=True) % BLOCK
    else:
        ordered = batches
    tl.store(Order + batches, ordered, batches < B)


def launch_batch_order(
    lengths: torch.Tensor, batch_order: Optional[torch.Tensor], batch: int
) -> None:
    if batch_order is not None:
        sort_batches_by_length[(1,)](
            lengths,
            batch_order,
            lengths.stride(0),
            batch,
            triton.next_power_of_2(batch),
            num_warps=4,
            num_stages=1,
        )


@functools.lru_cache(maxsize=1)
def compiler_info():
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("warm up flash_mla_w8a8 before CUDA graph capture")
    path = Path(os.environ.get("MACA_PATH", "/opt/maca")) / "mxgpu_llvm/bin/mxcc"
    return path.resolve(), subprocess.check_output(
        [str(path), "--version"], stderr=subprocess.STDOUT
    )


@functools.lru_cache(maxsize=256)
def compile_stage_bitcode(
    source: Path,
    stage: str,
    tile: int,
    spec: tuple[tuple[str, object], ...],
    op_name: str,
) -> str:
    """Build one CTA-wide device function; cached results are safe during graph capture."""
    compiler, version = compiler_info()
    flags = [
        "-x",
        "maca",
        "--offload-arch=xcore1000",
        "-maca-device-only",
        "-fgpu-rdc",
        "-emit-llvm",
        "-c",
        "-O3",
        f"-I{source.parent}",
        f"-DFMLA_STAGE_{stage.upper()}",
    ]
    if stage == "small":
        flags.append(f"-DHEADS={tile}")
    elif stage == "values":
        flags.append(f"-DVDIM={tile}")
    flags.extend(f"-DFMLA_{key}={value}" for key, value in spec)
    key = hashlib.sha256(
        source.read_bytes()
        + COMMON_HEADER.read_bytes()
        + version
        + str(compiler).encode()
        + repr(flags).encode()
    ).hexdigest()
    cache = get_cache_manager(key)
    filename = f"mla_int8_{stage}.bc"
    cached = cache.get_file(filename)
    if cached is not None:
        return cached
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError(f"warm up {op_name} before CUDA graph capture")
    # A unique temporary directory also permits concurrent handle preparation.
    with tempfile.TemporaryDirectory(prefix="flaggems-mla-int8-") as temporary:
        output = Path(temporary) / filename
        subprocess.run(
            [str(compiler), *flags, str(source), "-o", str(output)], check=True
        )
        return cache.put(output.read_bytes(), filename)


class BaseFlashMLAInt8Handle:
    """Shared workspace allocation for MetaX INT8 FlashMLA handles."""

    def __init__(
        self,
        query: torch.Tensor,
        output_dtype: torch.dtype,
        splits: int,
        scale: float,
        *,
        out: Optional[torch.Tensor] = None,
        lse: Optional[torch.Tensor] = None,
        allocate_split_workspace: bool = True,
    ):
        self.batch, self.queries, self.heads, _ = query.shape
        self.head_tile = 16
        self.splits = splits
        self.scale = scale
        self.num_warps = 4
        self.kernel_arguments = {}
        self.batch_order = None
        self.grid = (
            triton.cdiv(self.queries * self.heads, self.head_tile),
            self.batch,
            self.splits,
        )
        self.normalized_partials = False
        self.output = (
            torch.empty(
                (self.batch, self.queries, self.heads, 512),
                dtype=output_dtype,
                device=query.device,
            )
            if out is None
            else out
        )
        self.lse = (
            torch.empty(
                (self.batch, self.heads, self.queries),
                dtype=torch.float32,
                device=query.device,
            )
            if lse is None
            else lse
        )
        if allocate_split_workspace:
            workspace_splits = splits if splits > 1 else 0
            self.partial = torch.empty(
                (workspace_splits, self.batch, self.queries * self.heads, 512),
                dtype=torch.float32,
                device=query.device,
            )
            self.stats = torch.empty(
                (workspace_splits, 2, self.batch, self.queries * self.heads),
                dtype=torch.float32,
                device=query.device,
            )
        else:
            self.partial = None
            self.stats = None


class ExternBitcodeKernel:
    """Launch a Triton wrapper bound to one compiled MACA bitcode stage."""

    def __init__(
        self,
        fn,
        extern_name: str,
        bitcode: str,
        *,
        num_warps: int,
        num_stages: int,
        fixed_kwargs: Optional[dict[str, object]] = None,
    ):
        self.fn = fn
        self.extern_name = extern_name
        self.bitcode = bitcode
        self.num_warps = num_warps
        self.num_stages = num_stages
        self.fixed_kwargs = fixed_kwargs or {}

    def _transform_grid(self, grid):
        return grid

    def __getitem__(self, grid):
        target_grid = self._transform_grid(grid)

        def launch(*args, **kwargs):
            kwargs.update(
                num_warps=self.num_warps,
                num_stages=self.num_stages,
                scenario="mla",
                extern_libs={self.extern_name: self.bitcode},
            )
            return self.fn[target_grid](*args, **self.fixed_kwargs, **kwargs)

        return launch
