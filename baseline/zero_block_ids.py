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

"""KV-block zeroing workloads: paged layouts, segment tables, native launch.

Tests and the benchmark share this module so both clear the same bytes.  A
case is one buffer that holds every segment of a paged KV cache, the segment
table the kernel consumes, and the logical ``[blocks, page]`` views that make
the expected result expressible in PyTorch.

Layouts follow vLLM's ``KVBlockZeroer``:

* one segment per layer buffer, so a 61-layer model is 61 segments;
* ``page_words`` is the number of 4-byte words one block owns;
* ``pad_words`` models a cache whose blocks are not adjacent (a page stride
  larger than the page), which the kernel must not clear into;
* a block ID list may be scattered, because newly allocated blocks are not
  contiguous in the pool.

``native()`` resolves vLLM's own ``_zero_kv_blocks_kernel`` launch (the code
path behind ``KVBlockZeroer.zero_block_ids``) so the benchmark compares the
same bytes written by the same grid.  It is imported lazily: this module is
also loaded on backends whose installed vLLM has no such kernel.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import lru_cache
from importlib import metadata

import torch

OP_NAME = "zero_block_ids"
# KV caches are stored as 1-byte (FP8/INT8), 2-byte (FP16/BF16) or 4-byte
# (FP32/INT32) elements; the op clears words, the dtype only sets the stride.
DTYPES = [torch.int8, torch.float16, torch.float32]
IS_INPLACE = True
# Every timed call overwrites the same bytes with the same zeros and never
# reads the inputs it mutates.
IDEMPOTENT_MUTATION = True
MUTATED_INPUTS = ()

NATIVE_MODULE = "vllm.v1.worker.utils"
NATIVE_NAME = "_zero_kv_blocks_kernel"
NATIVE_UNAVAILABLE_REASON = None
NATIVE_ARTIFACT = None

# 61 segments is a DeepSeek-V3-class layer count; 4608 words is a 16-token
# MLA page (576 BF16 values per token and layer) and is deliberately not a
# multiple of the 1024-word chunk width, so the last chunk of every block is
# masked.  ``scattered_31`` reserves a 96-block pool because the scheduler
# hands over block IDs scattered across the pool, not 31 contiguous ones.
GRID = [
    {"case": "single", "num_segments": 1, "num_blocks": 1, "page_words": 576},
    {"case": "decode_1", "num_segments": 61, "num_blocks": 1, "page_words": 4608},
    {"case": "decode_8", "num_segments": 61, "num_blocks": 8, "page_words": 4608},
    {"case": "prefill_64", "num_segments": 61, "num_blocks": 64, "page_words": 4608},
    {"case": "evict_128", "num_segments": 61, "num_blocks": 128, "page_words": 4608},
    {
        "case": "scattered_31",
        "num_segments": 61,
        "num_blocks": 96,
        "page_words": 4608,
        "block_ids": list(range(3, 96, 3)),
    },
    {"case": "mha_small_page", "num_segments": 24, "num_blocks": 4, "page_words": 576},
    {"case": "tail_mask", "num_segments": 3, "num_blocks": 5, "page_words": 1000},
    {
        "case": "padded_blocks",
        "num_segments": 4,
        "num_blocks": 6,
        "page_words": 1024,
        "pad_words": 8,
    },
]

_ALIGN = 16


@dataclass(frozen=True)
class SegmentLayout:
    """One segment of a paged cache, in bytes relative to the case buffer."""

    byte_offset: int
    block_stride_bytes: int
    page_bytes: int
    num_blocks: int
    page_elems: int
    pad_elems: int


@dataclass
class Case:
    """A paged cache, its segment table and the IDs to zero."""

    buffer: torch.Tensor
    views: list
    segments: list = field(default_factory=list)
    block_ids: list = field(default_factory=list)
    max_chunks: int = 1
    blk_size: int = 1
    seg_addrs: torch.Tensor | None = None
    seg_block_strides: torch.Tensor | None = None
    seg_page_sizes: torch.Tensor | None = None

    def args(self):
        """Arguments accepted by the benchmark adapters (buffer first)."""
        return (
            self.views,
            self.seg_addrs,
            self.seg_block_strides,
            self.seg_page_sizes,
            list(self.block_ids),
            self.max_chunks,
            self.blk_size,
        )

    def expected(self) -> torch.Tensor:
        """Byte image of the buffer after zeroing ``block_ids``."""
        expected = self.buffer.clone()
        for segment in self.segments:
            for block_id in self.block_ids:
                if not 0 <= block_id < segment.num_blocks:
                    raise IndexError(
                        f"block ID {block_id} is outside the "
                        f"{segment.num_blocks}-block segment; this case would "
                        "write past its allocation"
                    )
                start = segment.byte_offset + block_id * segment.block_stride_bytes
                expected[start : start + segment.page_bytes] = 0
        return expected


def chunk_width(page_words: int) -> int:
    """Pick the chunk width vLLM's zeroer uses for the widest page."""
    return min(1 << (max(page_words, 1) - 1).bit_length(), 1024)


def build_case(
    dtype,
    segments,
    block_ids,
    device,
    blk_size=None,
    addr_dtype=torch.int64,
):
    """Allocate a paged cache and its segment table.

    ``segments`` is a list of ``{"num_blocks", "page_elems", "pad_elems"}``
    dictionaries; every segment gets its own 16-byte aligned window in one
    buffer, and the buffer outside the pages is filled with a sentinel that
    any unintended write would disturb.
    """
    if not segments:
        raise ValueError("a case needs at least one segment")
    element_size = torch.empty((), dtype=dtype).element_size()
    layouts = []
    cursor = 0
    for spec in segments:
        page_elems = int(spec["page_elems"])
        pad_elems = int(spec.get("pad_elems", 0))
        num_blocks = int(spec["num_blocks"])
        page_bytes = page_elems * element_size
        stride_bytes = (page_elems + pad_elems) * element_size
        if page_bytes % 4 or stride_bytes % 4:
            raise ValueError(
                "pages and block strides must be 4-byte aligned, got "
                f"{page_bytes} and {stride_bytes} bytes"
            )
        if page_bytes <= 0 or num_blocks <= 0:
            raise ValueError("segments need positive pages and block counts")
        cursor = (cursor + _ALIGN - 1) // _ALIGN * _ALIGN
        layouts.append(
            SegmentLayout(
                byte_offset=cursor,
                block_stride_bytes=stride_bytes,
                page_bytes=page_bytes,
                num_blocks=num_blocks,
                page_elems=page_elems,
                pad_elems=pad_elems,
            )
        )
        cursor += num_blocks * stride_bytes
    for block_id in block_ids:
        if not isinstance(block_id, int) or isinstance(block_id, bool) or block_id < 0:
            raise ValueError(f"block IDs must be non-negative ints, got {block_id!r}")
        for layout in layouts:
            if block_id >= layout.num_blocks:
                raise ValueError(
                    f"block ID {block_id} exceeds the {layout.num_blocks}-block "
                    "segment; ids and pool capacity must be chosen together"
                )

    total_bytes = (cursor + _ALIGN - 1) // _ALIGN * _ALIGN + _ALIGN
    total_bytes = math.ceil(total_bytes / element_size) * element_size

    buffer = torch.full((total_bytes,), 0xAB, dtype=torch.uint8, device=device)
    typed = buffer.view(dtype)
    views = [
        typed.as_strided(
            (layout.num_blocks, layout.page_elems),
            (layout.block_stride_bytes // element_size, 1),
            layout.byte_offset // element_size,
        )
        for layout in layouts
    ]

    base = buffer.data_ptr()
    page_words = [layout.page_bytes // 4 for layout in layouts]
    if blk_size is None:
        blk_size = chunk_width(max(page_words))
    max_chunks = max(-(-page_words_i // blk_size) for page_words_i in page_words)

    return Case(
        buffer=buffer,
        views=views,
        segments=layouts,
        block_ids=list(block_ids),
        max_chunks=max_chunks,
        blk_size=blk_size,
        seg_addrs=torch.tensor(
            [base + layout.byte_offset for layout in layouts],
            dtype=addr_dtype,
            device=device,
        ),
        seg_block_strides=torch.tensor(
            [layout.block_stride_bytes // 4 for layout in layouts],
            dtype=torch.int64,
            device=device,
        ),
        seg_page_sizes=torch.tensor(page_words, dtype=torch.int64, device=device),
    )


def build_case_for(binding, dtype, device):
    """Build the ``Case`` a binding describes."""
    element_size = torch.empty((), dtype=dtype).element_size()
    page_elems = binding["page_words"] * 4 // element_size
    pad_elems = binding.get("pad_words", 0) * 4 // element_size
    segments = [
        {
            "num_blocks": binding["num_blocks"],
            "page_elems": page_elems,
            "pad_elems": pad_elems,
        }
        for _ in range(binding["num_segments"])
    ]
    block_ids = binding.get("block_ids") or list(range(binding["num_blocks"]))
    return build_case(dtype, segments, block_ids, device)


def build_inputs(binding, dtype, device):
    """Collector contract: construct the native call arguments for a binding."""
    return build_case_for(binding, dtype, device).args(), {}


def grid():
    """Collector contract: one binding per benchmark case."""
    return [dict(binding) for binding in GRID]


def key_shape(binding):
    """Collector contract: a compact, unique key for one case."""
    parts = [
        f"seg{binding['num_segments']}",
        f"blk{binding['num_blocks']}",
        f"page{binding['page_words']}w",
    ]
    if binding.get("pad_words"):
        parts.append(f"pad{binding['pad_words']}w")
    if binding.get("block_ids"):
        parts.append(f"ids{len(binding['block_ids'])}scattered")
    return "_".join(parts)


@lru_cache(maxsize=1)
def native():
    """Resolve vLLM's ``_zero_kv_blocks_kernel`` launch, or None."""
    global NATIVE_UNAVAILABLE_REASON, NATIVE_ARTIFACT
    try:
        from vllm.utils.torch_utils import async_tensor_h2d
        from vllm.v1.worker.utils import _zero_kv_blocks_kernel
    except Exception as exc:  # noqa: BLE001 - reported, never raised
        NATIVE_UNAVAILABLE_REASON = (
            f"{NATIVE_MODULE}.{NATIVE_NAME}: {type(exc).__name__}: {exc}"
        )
        NATIVE_ARTIFACT = None
        return None

    def launch(
        _views,
        seg_addrs,
        seg_block_strides,
        seg_page_sizes,
        block_ids,
        max_chunks,
        blk_size,
    ):
        ids = async_tensor_h2d(block_ids, device=seg_addrs.device, dtype=torch.int64)
        _zero_kv_blocks_kernel[(len(block_ids), seg_addrs.numel(), max_chunks)](
            seg_addrs,
            seg_block_strides,
            seg_page_sizes,
            ids,
            BLOCK_SIZE=blk_size,
        )

    NATIVE_UNAVAILABLE_REASON = None
    NATIVE_ARTIFACT = {"resolved_api": f"{NATIVE_MODULE}.{NATIVE_NAME}"}
    try:
        NATIVE_ARTIFACT["vllm_version"] = metadata.version("vllm")
    except Exception as exc:  # noqa: BLE001 - provenance is best effort
        NATIVE_ARTIFACT["version_error"] = f"{type(exc).__name__}: {exc}"
    return launch


def _device_type(device):
    try:
        return torch.device(device).type
    except (RuntimeError, TypeError, ValueError):
        return str(device).split(":", 1)[0]


def usable_native(device=None):
    """Return vLLM's native launcher when runnable on this CUDA device."""
    global NATIVE_UNAVAILABLE_REASON
    target = "cuda" if device is None else device
    if _device_type(target) != "cuda":
        if NATIVE_UNAVAILABLE_REASON is None:
            NATIVE_UNAVAILABLE_REASON = (
                f"{NATIVE_MODULE}.{NATIVE_NAME}: native requires CUDA device, "
                f"got {target}"
            )
        return None
    op = native()
    if op is None:
        return None
    try:
        case = build_case(
            torch.float32, [{"num_blocks": 2, "page_elems": 1024}], [0], target
        )
        op(
            case.views,
            case.seg_addrs,
            case.seg_block_strides,
            case.seg_page_sizes,
            list(case.block_ids),
            case.max_chunks,
            case.blk_size,
        )
        torch.cuda.synchronize()
    except Exception as exc:
        NATIVE_UNAVAILABLE_REASON = (
            f"{NATIVE_MODULE}.{NATIVE_NAME}: native probe failed: "
            f"{type(exc).__name__}: {exc}"
        )
        return None
    NATIVE_UNAVAILABLE_REASON = None
    return op
