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

"""Correctness tests for flaggems_vllm.zero_block_ids.

The reference is byte level: every case allocates one buffer that holds all
segments of a paged cache, fills it with a sentinel, and the expected image is
produced by zeroing the documented byte range of every requested block.  That
catches both under-clearing (a block not fully zeroed, a chunk masked off) and
over-clearing (a page padding gap or a neighbouring segment clobbered), which
comparing only ``cache[block_ids]`` would miss.
"""

import itertools

import pytest
import torch

import flaggems_vllm
from baseline import zero_block_ids as workloads

from . import accuracy_utils as utils

DEVICE = flaggems_vllm.device
_SYNC = flaggems_vllm.runtime.torch_device_fn.synchronize

_NATIVE_OP = None
_NATIVE_RESOLVED = False


def _native_op():
    global _NATIVE_OP, _NATIVE_RESOLVED
    if not _NATIVE_RESOLVED:
        _NATIVE_OP = workloads.usable_native(DEVICE)
        _NATIVE_RESOLVED = True
    return _NATIVE_OP


def _elems(words, dtype):
    return words * 4 // torch.empty((), dtype=dtype).element_size()


def _repeat(count, num_blocks, page_elems, pad_elems=0):
    return [
        {
            "num_blocks": num_blocks,
            "page_elems": page_elems,
            "pad_elems": pad_elems,
        }
        for _ in range(count)
    ]


def _zero(case):
    flaggems_vllm.zero_block_ids(
        case.seg_addrs,
        case.seg_block_strides,
        case.seg_page_sizes,
        list(case.block_ids),
        case.max_chunks,
        case.blk_size,
    )


def _assert_equal(actual, expected, message=None):
    try:
        utils.gems_assert_equal(actual, utils.to_reference(expected))
    except AssertionError:
        if message is None:
            raise
        raise AssertionError(message) from None


def _assert_matches_reference(case):
    expected = case.expected()
    actual = case.buffer
    try:
        utils.gems_assert_equal(actual, utils.to_reference(expected))
    except AssertionError:
        seen = actual.cpu()
        want = expected.cpu()
        differing = (seen != want).nonzero().flatten()
        first = int(differing[0])
        layouts = [
            (s.byte_offset, s.block_stride_bytes, s.page_bytes) for s in case.segments
        ]
        raise AssertionError(
            "zero_block_ids wrote the wrong bytes: "
            f"{differing.numel()} of {seen.numel()} bytes differ, first at "
            f"offset {first} (actual=0x{int(seen[first]):02x}, "
            f"expected=0x{int(want[first]):02x}), segments={layouts}, "
            f"block_ids={case.block_ids}, blk_size={case.blk_size}, "
            f"max_chunks={case.max_chunks}"
        ) from None


# ---------------------------------------------------------------------------
# Layout coverage
# ---------------------------------------------------------------------------


@pytest.mark.zero_block_ids
@pytest.mark.parametrize("dtype", workloads.DTYPES)
def test_single_segment_single_block(dtype):
    case = workloads.build_case(dtype, _repeat(1, 4, _elems(576, dtype)), [0], DEVICE)
    _zero(case)
    _assert_matches_reference(case)


@pytest.mark.zero_block_ids
@pytest.mark.parametrize("dtype", workloads.DTYPES)
def test_clears_every_requested_block(dtype):
    case = workloads.build_case(
        dtype, _repeat(2, 8, _elems(576, dtype)), list(range(8)), DEVICE
    )
    _zero(case)
    _assert_matches_reference(case)
    # Repeat calls hit already-zeroed bytes and must stay identical.
    _zero(case)
    _assert_matches_reference(case)


@pytest.mark.zero_block_ids
@pytest.mark.parametrize("dtype", workloads.DTYPES)
@pytest.mark.parametrize(
    "page_words",
    [
        (576, 4608, 1000),
        (17, 1024, 4608),
        (2, 3, 5),
    ],
)
def test_segments_with_different_pages(dtype, page_words):
    """One launch must serve segments whose page sizes disagree."""
    segments = [
        {"num_blocks": 3, "page_elems": _elems(words, dtype)} for words in page_words
    ]
    case = workloads.build_case(dtype, segments, [0, 2], DEVICE)
    _zero(case)
    _assert_matches_reference(case)


@pytest.mark.zero_block_ids
@pytest.mark.parametrize("dtype", workloads.DTYPES)
@pytest.mark.parametrize("pad_words", [1, 8, 64])
def test_padded_blocks_keep_their_gap(dtype, pad_words):
    """A block stride wider than the page must not leak into the padding."""
    case = workloads.build_case(
        dtype,
        _repeat(3, 6, _elems(1024, dtype), _elems(pad_words, dtype)),
        [1, 4, 5],
        DEVICE,
    )
    _zero(case)
    _assert_matches_reference(case)


@pytest.mark.zero_block_ids
@pytest.mark.parametrize("dtype", workloads.DTYPES)
@pytest.mark.parametrize("page_words", [1000, 4608, 7])
def test_partial_tail_chunk_is_masked(dtype, page_words):
    """Pages that are not a multiple of the chunk width end in a masked store."""
    case = workloads.build_case(
        dtype,
        _repeat(2, 5, _elems(page_words, dtype)),
        [0, 3, 4],
        DEVICE,
        blk_size=1024,
    )
    _zero(case)
    _assert_matches_reference(case)


@pytest.mark.zero_block_ids
@pytest.mark.parametrize("dtype", workloads.DTYPES)
@pytest.mark.parametrize("page_words", [8192, 8193, 20000])
def test_wide_pages_span_multiple_tiles(dtype, page_words):
    """Pages wider than one Ascend tile take multiple chunk iterations."""
    case = workloads.build_case(
        dtype,
        _repeat(2, 3, _elems(page_words, dtype)),
        [0, 2],
        DEVICE,
    )
    _zero(case)
    _assert_matches_reference(case)


@pytest.mark.zero_block_ids
@pytest.mark.parametrize("dtype", workloads.DTYPES)
@pytest.mark.parametrize("blk_size", [16, 128, 256])
def test_small_chunk_widths(dtype, blk_size):
    case = workloads.build_case(
        dtype,
        _repeat(2, 6, _elems(1000, dtype)),
        [0, 2, 5],
        DEVICE,
        blk_size=blk_size,
    )
    _zero(case)
    _assert_matches_reference(case)


@pytest.mark.zero_block_ids
@pytest.mark.parametrize("dtype", workloads.DTYPES)
def test_unsorted_and_duplicate_ids(dtype):
    """The scheduler hands over unordered IDs; repeats are harmless."""
    case = workloads.build_case(
        dtype, _repeat(2, 8, _elems(576, dtype)), [7, 0, 3, 0, 7], DEVICE
    )
    _zero(case)
    _assert_matches_reference(case)


@pytest.mark.zero_block_ids
@pytest.mark.parametrize("dtype", workloads.DTYPES)
@pytest.mark.parametrize("addr_dtype", [torch.int64, torch.uint64])
def test_segment_address_dtypes(dtype, addr_dtype):
    case = workloads.build_case(
        dtype, _repeat(2, 4, _elems(576, dtype)), [0, 2], DEVICE, addr_dtype=addr_dtype
    )
    _zero(case)
    _assert_matches_reference(case)


# ---------------------------------------------------------------------------
# Block ID staging
# ---------------------------------------------------------------------------


@pytest.mark.zero_block_ids
@pytest.mark.parametrize("dtype", workloads.DTYPES)
def test_device_block_ids(dtype):
    case = workloads.build_case(
        dtype, _repeat(2, 8, _elems(576, dtype)), [6, 1, 4], DEVICE
    )
    ids = torch.tensor(case.block_ids, dtype=torch.int64, device=DEVICE)
    flaggems_vllm.zero_block_ids(
        case.seg_addrs,
        case.seg_block_strides,
        case.seg_page_sizes,
        ids,
        case.max_chunks,
        case.blk_size,
    )
    _assert_matches_reference(case)


@pytest.mark.zero_block_ids
@pytest.mark.parametrize("dtype", workloads.DTYPES)
def test_int32_block_ids(dtype):
    case = workloads.build_case(
        dtype, _repeat(2, 8, _elems(576, dtype)), [6, 2, 0, 5], DEVICE
    )
    ids = torch.tensor(case.block_ids, dtype=torch.int32, device=DEVICE)
    flaggems_vllm.zero_block_ids(
        case.seg_addrs,
        case.seg_block_strides,
        case.seg_page_sizes,
        ids,
        case.max_chunks,
        case.blk_size,
    )
    _assert_matches_reference(case)


@pytest.mark.zero_block_ids
@pytest.mark.parametrize("dtype", workloads.DTYPES)
def test_non_contiguous_block_ids(dtype):
    case = workloads.build_case(
        dtype, _repeat(2, 8, _elems(576, dtype)), [6, 2, 0, 5], DEVICE
    )
    wide = torch.tensor([6, 99, 2, 99, 0, 99, 5], dtype=torch.int64, device=DEVICE)
    ids = wide[::2]
    assert not ids.is_contiguous()
    assert ids.tolist() == case.block_ids
    flaggems_vllm.zero_block_ids(
        case.seg_addrs,
        case.seg_block_strides,
        case.seg_page_sizes,
        ids,
        case.max_chunks,
        case.blk_size,
    )
    _assert_matches_reference(case)


@pytest.mark.zero_block_ids
@pytest.mark.parametrize("dtype", workloads.DTYPES)
@pytest.mark.parametrize("as_tensor", [False, True])
def test_empty_ids_is_a_no_op(dtype, as_tensor):
    case = workloads.build_case(dtype, _repeat(2, 4, _elems(576, dtype)), [], DEVICE)
    snapshot = case.buffer.clone()
    ids = torch.empty(0, dtype=torch.int64, device=DEVICE) if as_tensor else []
    flaggems_vllm.zero_block_ids(
        case.seg_addrs,
        case.seg_block_strides,
        case.seg_page_sizes,
        ids,
        case.max_chunks,
        case.blk_size,
    )
    _assert_equal(case.buffer, snapshot)


# ---------------------------------------------------------------------------
# Real KV cache layouts
# ---------------------------------------------------------------------------


def _derive_segments(kv, num_blocks):
    """Mirror vLLM KVBlockZeroer.__init__ for a non-packed cache."""
    assert kv.shape[0] % num_blocks == 0
    ratio = kv.shape[0] // num_blocks
    element_size = kv.element_size()
    block_stride_bytes = kv.stride(0) * element_size
    outer_dims = [
        dim
        for dim in range(1, kv.ndim)
        if kv.stride(dim) * element_size > block_stride_bytes
    ]
    outer_strides = [kv.stride(dim) * element_size for dim in outer_dims]
    inner_dims = [dim for dim in range(1, kv.ndim) if dim not in outer_dims]
    page_bytes = element_size + sum(
        (kv.shape[dim] - 1) * kv.stride(dim) * element_size for dim in inner_dims
    )
    assert page_bytes % 4 == 0
    assert block_stride_bytes % 4 == 0
    base = kv.data_ptr()
    segments = []
    for outer in itertools.product(*(range(kv.shape[dim]) for dim in outer_dims)):
        offset = sum(index * stride for index, stride in zip(outer, outer_strides))
        for virtual in range(ratio):
            segments.append(
                (
                    base + offset + virtual * block_stride_bytes,
                    block_stride_bytes * ratio // 4,
                    page_bytes // 4,
                )
            )
    return segments, ratio


def _run_derived(cache, num_blocks, block_ids, **kwargs):
    segments, ratio = _derive_segments(cache, num_blocks)
    seg_addrs = torch.tensor(
        [addr for addr, _, _ in segments], dtype=torch.int64, device=cache.device
    )
    strides = torch.tensor(
        [stride for _, stride, _ in segments], dtype=torch.int64, device=cache.device
    )
    pages = torch.tensor(
        [page for _, _, page in segments], dtype=torch.int64, device=cache.device
    )
    widest = int(pages.max())
    blk_size = workloads.chunk_width(widest)
    max_chunks = -(-widest // blk_size)
    flaggems_vllm.zero_block_ids(
        seg_addrs,
        strides,
        pages,
        list(block_ids),
        max_chunks,
        blk_size,
        **kwargs,
    )
    return ratio


@pytest.mark.zero_block_ids
@pytest.mark.parametrize("dtype", workloads.DTYPES)
@pytest.mark.parametrize("ratio", [1, 2, 4])
def test_virtual_block_split(dtype, ratio):
    """One logical block covers ``ratio`` physical kernel blocks."""
    num_blocks, hidden, head_dim = 6, 8, 128
    cache = torch.full(
        (num_blocks * ratio, hidden, head_dim), 7, dtype=dtype, device=DEVICE
    )
    block_ids = [0, 3, 5]
    applied = _run_derived(cache, num_blocks, block_ids)
    assert applied == ratio

    expected = cache.clone()
    for block_id in block_ids:
        expected[block_id * ratio : (block_id + 1) * ratio] = 0
    _assert_equal(cache, expected)


@pytest.mark.zero_block_ids
@pytest.mark.parametrize("dtype", workloads.DTYPES)
def test_head_groups_outside_the_block_dim(dtype):
    """A ``[heads, blocks, tokens, dim]`` cache gets one segment per head group."""
    num_blocks, heads, tokens, head_dim = 4, 6, 16, 8
    physical = torch.full(
        (heads, num_blocks, tokens, head_dim), 9, dtype=dtype, device=DEVICE
    )
    cache = physical.permute(1, 0, 2, 3)
    assert cache.stride(1) > cache.stride(0)

    _run_derived(cache, num_blocks, [1, 3])

    expected = physical.clone()
    expected[:, [1, 3]] = 0
    _assert_equal(physical, expected)


@pytest.mark.zero_block_ids
@pytest.mark.parametrize("dtype", workloads.DTYPES)
@pytest.mark.parametrize("ratio", [1, 2])
def test_packed_kernel_blocks_with_gap(dtype, ratio):
    """Packed caches interleave another layer's pages between kernel blocks."""
    num_blocks, gap, page = 6, 32, 64
    storage = torch.full(
        (num_blocks * ratio, gap + page), 5, dtype=dtype, device=DEVICE
    )
    cache = storage[:, :page]
    assert cache.stride(0) == gap + page

    applied = _run_derived(cache, num_blocks, [1, 4])
    assert applied == ratio

    expected = storage.clone()
    for block_id in (1, 4):
        expected[block_id * ratio : (block_id + 1) * ratio, :page] = 0
    _assert_equal(storage, expected)


@pytest.mark.zero_block_ids
@pytest.mark.parametrize("dtype", workloads.DTYPES)
def test_overlapping_segments_clear_the_union(dtype):
    """Overlaid layers share a base address and keep the widest page."""
    page_words, narrow = 1600, 1024
    segments = [{"num_blocks": 4, "page_elems": _elems(page_words, dtype)}]
    case = workloads.build_case(dtype, segments, [1], DEVICE)
    layout = case.segments[0]
    start = layout.byte_offset + layout.block_stride_bytes
    wide_bytes = layout.page_bytes

    addrs = case.seg_addrs.repeat(2)
    strides = case.seg_block_strides.repeat(2)
    pages = torch.tensor([narrow, page_words], dtype=torch.int64, device=DEVICE)
    flaggems_vllm.zero_block_ids(addrs, strides, pages, [1], 2, 1024)

    expected = case.buffer.clone()
    expected[start : start + wide_bytes] = 0
    _assert_equal(case.buffer, expected)

    # A table that only knows the narrow page must leave the tail in place.
    case = workloads.build_case(dtype, segments, [1], DEVICE)
    flaggems_vllm.zero_block_ids(
        case.seg_addrs,
        case.seg_block_strides,
        torch.tensor([narrow], dtype=torch.int64, device=DEVICE),
        [1],
        1,
        1024,
    )
    tail_start = start + narrow * 4
    tail = case.buffer[tail_start : start + wide_bytes]
    assert tail.numel() > 0
    _assert_equal(tail, torch.full_like(tail, 0xAB))


@pytest.mark.zero_block_ids
@pytest.mark.parametrize("dtype", workloads.DTYPES)
def test_persistent_pool(dtype):
    """A 61-layer pool with a scattered allocation set."""
    num_blocks = 16 if utils.QUICK_MODE else 64
    case = workloads.build_case(
        dtype,
        _repeat(61, num_blocks, _elems(4608, dtype)),
        [0, num_blocks - 1, 3, 7],
        DEVICE,
    )
    _zero(case)
    _assert_matches_reference(case)


# ---------------------------------------------------------------------------
# Differential check against vLLM's own kernel
# ---------------------------------------------------------------------------


@pytest.mark.zero_block_ids
@pytest.mark.parametrize("dtype", workloads.DTYPES)
@pytest.mark.parametrize("blk_size", [256, 1024])
def test_matches_vllm_native_kernel(dtype, blk_size):
    native = _native_op()
    if native is None:
        pytest.skip(workloads.NATIVE_UNAVAILABLE_REASON or "vLLM native unavailable")

    specs = _repeat(3, 6, _elems(1000, dtype))
    ours = workloads.build_case(dtype, specs, [0, 4, 5], DEVICE, blk_size=blk_size)
    theirs = workloads.build_case(dtype, specs, [0, 4, 5], DEVICE, blk_size=blk_size)

    _zero(ours)
    native(
        theirs.views,
        theirs.seg_addrs,
        theirs.seg_block_strides,
        theirs.seg_page_sizes,
        list(theirs.block_ids),
        theirs.max_chunks,
        theirs.blk_size,
    )
    _SYNC()

    reference = theirs.expected()
    _assert_equal(ours.buffer, reference, "FlagGems kernel differs from vLLM")
    _assert_equal(theirs.buffer, reference, "vLLM kernel itself differs")


# ---------------------------------------------------------------------------
# Rejected arguments
# ---------------------------------------------------------------------------


def _valid_case():
    return workloads.build_case(torch.float16, _repeat(2, 4, 576), [0], DEVICE)


def _valid_kwargs(case):
    return {
        "seg_addrs": case.seg_addrs,
        "seg_block_strides": case.seg_block_strides,
        "seg_page_sizes": case.seg_page_sizes,
        "block_ids": [0],
        "max_chunks": case.max_chunks,
        "blk_size": case.blk_size,
    }


@pytest.mark.zero_block_ids
@pytest.mark.parametrize(
    "name, value, message",
    [
        ("blk_size", 3, "power of two"),
        ("blk_size", 0, "positive power of two"),
        ("blk_size", True, "positive power of two"),
        ("max_chunks", 0, "positive"),
        ("max_chunks", 1.0, "positive int"),
    ],
)
def test_rejects_bad_launch_arguments(name, value, message):
    kwargs = _valid_kwargs(_valid_case())
    kwargs[name] = value
    with pytest.raises(ValueError, match=message):
        flaggems_vllm.zero_block_ids(**kwargs)


@pytest.mark.zero_block_ids
@pytest.mark.zero_block_ids
@pytest.mark.parametrize(
    "values, dtype, device, message",
    [
        ([0.0, 1.0], None, None, "must be integers"),
        ([0.0, 1.0], None, "cpu", "integer tensor"),
        ([True, False], torch.bool, "cpu", "integer tensor"),
        ([0.0, 1.0], torch.float16, DEVICE, "integer tensor"),
    ],
)
def test_rejects_non_integer_block_ids(values, dtype, device, message):
    """A typed conversion would silently truncate float or bool IDs."""
    ids = values if device is None else torch.tensor(values, dtype=dtype, device=device)
    kwargs = _valid_kwargs(_valid_case())
    kwargs["block_ids"] = ids
    with pytest.raises(ValueError, match=message):
        flaggems_vllm.zero_block_ids(**kwargs)


@pytest.mark.zero_block_ids
def test_rejects_negative_block_ids():
    kwargs = _valid_kwargs(_valid_case())
    kwargs["block_ids"] = [-1, 0]
    with pytest.raises(ValueError, match="non-negative"):
        flaggems_vllm.zero_block_ids(**kwargs)


@pytest.mark.zero_block_ids
def test_rejects_inconsistent_segment_tables():
    case = _valid_case()
    kwargs = _valid_kwargs(case)
    with pytest.raises(ValueError, match="same length"):
        flaggems_vllm.zero_block_ids(
            **{**kwargs, "seg_block_strides": case.seg_block_strides[:1]}
        )
    with pytest.raises(ValueError, match="integer tensor"):
        flaggems_vllm.zero_block_ids(
            **{**kwargs, "seg_page_sizes": case.seg_page_sizes.float()}
        )
    with pytest.raises(ValueError, match="same device"):
        flaggems_vllm.zero_block_ids(
            **{**kwargs, "seg_block_strides": case.seg_block_strides.cpu()}
        )


# ---------------------------------------------------------------------------
# Integration: consume a segment table derived by vLLM's own KVBlockZeroer
# ---------------------------------------------------------------------------

_ZEROER_UNRESOLVED = object()
_VLLM_ZEROER = _ZEROER_UNRESOLVED


def _vllm_zeroer_class():
    """Resolve ``vllm.v1.worker.utils.KVBlockZeroer`` once, or None."""
    global _VLLM_ZEROER
    if _VLLM_ZEROER is _ZEROER_UNRESOLVED:
        try:
            from vllm.v1.worker.utils import KVBlockZeroer as zeroer_cls
        except Exception:  # noqa: BLE001 - absence is a skip, not a failure
            zeroer_cls = None
        _VLLM_ZEROER = zeroer_cls
    return _VLLM_ZEROER


def _vllm_zeroer(caches, num_blocks, block_size, dtype, device):
    """Build vLLM's own zeroer over ``{layer_name: kv_cache}``."""
    from types import SimpleNamespace

    from vllm.v1.kv_cache_interface import AttentionSpec

    spec = AttentionSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=1,
        dtype=dtype,
    )
    group = SimpleNamespace(
        kv_cache_spec=spec,
        kv_cache_group_id=0,
        layer_names=list(caches),
        kernel_block_stride=0,
    )
    context = {
        name: SimpleNamespace(kv_cache=tensor) for name, tensor in caches.items()
    }
    return _vllm_zeroer_class()(
        torch.device(device),
        [group],
        [block_size],
        context,
        num_blocks,
    )


def _kv_cache(dtype, num_blocks, heads, tokens, head_dim, head_major):
    if head_major:
        physical = torch.full(
            (heads, num_blocks, tokens, head_dim), 5, dtype=dtype, device=DEVICE
        )
        return physical.permute(1, 0, 2, 3)
    return torch.full(
        (num_blocks, heads, tokens, head_dim), 5, dtype=dtype, device=DEVICE
    )


@pytest.mark.zero_block_ids
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("head_major", [False, True])
def test_consumes_vllm_derived_segment_table(dtype, head_major):
    """Run our kernel on the table vLLM's KVBlockZeroer derives itself.

    The overlay view (same base address, narrower page) exercises vLLM's
    de-duplication, and the head-major layout exercises the per-head-group
    segments -- the two parts a hand-rolled derivation gets wrong most easily.
    """
    if _vllm_zeroer_class() is None:
        pytest.skip("installed vLLM has no KVBlockZeroer")

    num_blocks, heads, tokens, head_dim = 4, 3, 8, 64
    block_ids = [1, 3]

    def build():
        return _kv_cache(dtype, num_blocks, heads, tokens, head_dim, head_major)

    def layers(cache):
        return {"wide": cache, "narrow": cache[..., : head_dim // 2]}

    ours = build()
    zeroer = _vllm_zeroer(layers(ours), num_blocks, tokens, dtype, DEVICE)
    meta = getattr(zeroer, "_meta", None)
    if meta is None:
        pytest.skip("vLLM derived no segment table for this layout")
    seg_addrs, seg_block_strides, seg_page_sizes, max_chunks, blk_size = meta[:5]

    flaggems_vllm.zero_block_ids(
        seg_addrs,
        seg_block_strides,
        seg_page_sizes,
        block_ids,
        max_chunks,
        blk_size,
    )

    theirs = build()
    _vllm_zeroer(layers(theirs), num_blocks, tokens, dtype, DEVICE).zero_block_ids(
        block_ids
    )
    _SYNC()

    expected = build().clone()
    expected[block_ids] = 0
    _assert_equal(ours, expected, "FlagGems kernel differs on vLLM's table")
    _assert_equal(theirs, expected, "vLLM's own zeroer differs")


@pytest.mark.zero_block_ids
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_plugin_adapter_contract(dtype):
    """The five-line adapter a vLLM plugin installs must be equivalent.

    Pins the seam the plugin uses: read ``self._meta``, call this module, and
    leave vLLM's own Python launch logic untouched.
    """
    if _vllm_zeroer_class() is None:
        pytest.skip("installed vLLM has no KVBlockZeroer")

    num_blocks, heads, tokens, head_dim = 4, 3, 8, 64

    def adapter(self, block_ids):
        meta = getattr(self, "_meta", None)
        if meta is None or not block_ids:
            return
        flaggems_vllm.zero_block_ids(
            meta[0], meta[1], meta[2], block_ids, meta[3], meta[4]
        )

    def build():
        return _kv_cache(dtype, num_blocks, heads, tokens, head_dim, False)

    def layers(cache):
        return {"wide": cache, "narrow": cache[..., : head_dim // 2]}

    zeroer_cls = _vllm_zeroer_class()
    original = zeroer_cls.zero_block_ids
    cache = build()
    zeroer = _vllm_zeroer(layers(cache), num_blocks, tokens, dtype, DEVICE)
    zeroer_cls.zero_block_ids = adapter
    try:
        zeroer.zero_block_ids([1, 3])
        zeroer.warmup(num_blocks)  # internally self.zero_block_ids([0])
        _SYNC()
    finally:
        zeroer_cls.zero_block_ids = original

    expected = build()
    expected[[0, 1, 3]] = 0
    _assert_equal(cache, expected, "adapter binding differs from vLLM")
    assert zeroer_cls.zero_block_ids is original, "adapter was not restored"

    # The guards the plugin must keep: no table and no IDs are no-ops.
    from types import SimpleNamespace

    adapter(SimpleNamespace(_meta=None), [1])
    adapter(SimpleNamespace(_meta=()), [])
