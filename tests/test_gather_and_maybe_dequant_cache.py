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

import flaggems_vllm
import pytest
import torch

from . import accuracy_utils as utils

device = flaggems_vllm.device
vendor_name = flaggems_vllm.vendor_name
_SKIP_REASON = "gather_and_maybe_dequant_cache is currently NVIDIA-only"

try:
    from vllm import _custom_ops as _vllm_ops

    _HAS_NATIVE = hasattr(torch.ops._C_cache_ops, "gather_and_maybe_dequant_cache")
except (ImportError, RuntimeError, AttributeError):
    _vllm_ops = None
    _HAS_NATIVE = False

pytestmark = pytest.mark.skipif(
    vendor_name != "nvidia" or not torch.cuda.is_available(),
    reason=_SKIP_REASON,
)


def _bits(tensor):
    if tensor.dtype in (torch.float16, torch.bfloat16):
        return tensor.view(torch.int16)
    if tensor.dtype == torch.float32:
        return tensor.view(torch.int32)
    raise TypeError(f"unsupported output dtype: {tensor.dtype}")


def _make_cache(shape, dtype, kv_cache_dtype, seed):
    torch.manual_seed(seed)
    num_blocks, block_size, entry_size = shape
    if kv_cache_dtype == "auto":
        return torch.randn(shape, dtype=dtype, device=device)
    values = torch.randn(shape, dtype=torch.float16, device=device)
    if kv_cache_dtype == "fp8_e5m2":
        values = values.clamp(-50000.0, 50000.0)
        return values.to(torch.float8_e5m2).view(torch.uint8)
    return values.to(torch.float8_e4m3fn).view(torch.uint8)


def _make_inputs(
    dtype,
    kv_cache_dtype,
    entry_size,
    block_size,
    seq_lens,
    seed=0,
    starts=None,
    extra_width=1,
):
    batch_size = len(seq_lens)
    lengths = torch.tensor(seq_lens, dtype=torch.int32, device=device)
    cu_seq_lens = torch.zeros(batch_size + 1, dtype=torch.int32, device=device)
    cu_seq_lens[1:] = torch.cumsum(lengths, dim=0)
    max_first = max(starts) // block_size if starts else 0
    max_blocks = (max(seq_lens) + block_size - 1) // block_size
    width = max_first + max_blocks + extra_width
    num_blocks = batch_size * width + 5
    src_cache = _make_cache(
        (num_blocks, block_size, entry_size), dtype, kv_cache_dtype, seed
    )
    perm = torch.randperm(num_blocks, device=device, dtype=torch.int32)
    block_table = perm[: batch_size * width].view(batch_size, width)
    if starts is not None:
        seq_starts = torch.tensor(starts, dtype=torch.int32, device=device)
    else:
        seq_starts = None
    token_to_seq = torch.repeat_interleave(
        torch.arange(batch_size, dtype=torch.int32, device=device), lengths
    )
    scale = torch.tensor(0.037, dtype=torch.float32, device=device)
    return src_cache, block_table, cu_seq_lens, token_to_seq, scale, seq_starts


def _torch_reference(
    src_cache,
    dst_init,
    block_table,
    cu_seq_lens,
    num_tokens,
    kv_cache_dtype,
    scale,
    seq_starts=None,
):
    """Reference for the current upstream page-task mapping semantics."""
    out = dst_init.clone()
    block_size = src_cache.size(1)
    num_blocks = src_cache.size(0)
    cu = cu_seq_lens.cpu().tolist()
    starts = seq_starts.cpu().tolist() if seq_starts is not None else None
    num_reqs = len(cu) - 1
    for rid in range(num_reqs):
        output_begin = min(cu[rid], num_tokens)
        output_end = min(cu[rid + 1], num_tokens)
        seq_len = max(output_end - output_begin, 0)
        if seq_len == 0:
            continue
        source_begin = starts[rid] if starts is not None else 0
        offsets = torch.arange(seq_len, dtype=torch.int32, device=src_cache.device)
        positions = source_begin + offsets
        logical_blocks = positions // block_size
        valid = logical_blocks < block_table.stride(0)
        if not bool(valid.any()):
            continue
        rows = offsets[valid]
        logical = logical_blocks[valid].to(torch.int64)
        physical = block_table[rid, logical].to(torch.int64)
        in_cache = (physical >= 0) & (physical < num_blocks)
        rows = rows[in_cache]
        physical = physical[in_cache]
        if rows.numel() == 0:
            continue
        in_page = (source_begin + rows) % block_size
        values = src_cache[physical, in_page.to(torch.int64)]
        if kv_cache_dtype != "auto":
            fp8_dtype = (
                torch.float8_e5m2
                if kv_cache_dtype == "fp8_e5m2"
                else torch.float8_e4m3fn
            )
            values = values.view(fp8_dtype).to(torch.float32) * scale
        values = values.to(out.dtype)
        out[output_begin + rows.to(torch.int64)] = values
    return out


def _run_native(src, dst, block_table, cu, tts, total, kv, scale, starts):
    _vllm_ops.gather_and_maybe_dequant_cache(
        src, dst, block_table, cu, tts, total, kv, scale, starts
    )


@pytest.mark.parametrize("entry_size", [320, 512, 576])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("kv_cache_dtype", ["auto", "fp8", "fp8_e5m2"])
@pytest.mark.parametrize("use_starts", [False, True])
@pytest.mark.gather_and_maybe_dequant_cache
@torch.inference_mode()
def test_gather_and_maybe_dequant_cache_matches_reference(
    entry_size, dtype, kv_cache_dtype, use_starts
):
    block_size = 16
    seq_lens = [1, 17, block_size, block_size + 1, 3, 0, 47, 2 * block_size + 9]
    starts = [3, 17, block_size, block_size + 5, 0, 7, 2 * block_size + 1, 0]
    src, bt, cu, tts, scale, seq_starts = _make_inputs(
        dtype,
        kv_cache_dtype,
        entry_size,
        block_size,
        seq_lens,
        seed=entry_size,
        starts=starts if use_starts else None,
    )
    total = int(cu[-1].item())
    init = torch.full((total, entry_size), -123.0, dtype=dtype, device=device)
    expected = _torch_reference(
        src,
        init,
        bt,
        cu,
        total,
        kv_cache_dtype,
        scale,
        seq_starts,
    )
    actual = init.clone()
    flaggems_vllm.gather_and_maybe_dequant_cache(
        src, actual, bt, cu, tts, total, kv_cache_dtype, scale, seq_starts
    )
    utils.gems_assert_equal(actual, expected)
    if _HAS_NATIVE:
        native = init.clone()
        _run_native(src, native, bt, cu, tts, total, kv_cache_dtype, scale, seq_starts)
        torch.testing.assert_close(_bits(actual), _bits(native), rtol=0, atol=0)


@pytest.mark.parametrize("kv_cache_dtype", ["auto", "fp8", "fp8_e5m2"])
@pytest.mark.parametrize("pattern", ["uniform", "skewed"])
@pytest.mark.gather_and_maybe_dequant_cache
@torch.inference_mode()
def test_many_request_interpolated_search(pattern, kv_cache_dtype):
    dtype, entry_size, block_size = torch.bfloat16, 576, 16
    if pattern == "uniform":
        seq_lens, starts = [32] * 64, None
    else:
        pattern_lens = [0, 1, 17, 16, 65, 3, 0, 41, 129, 2, 9, 64, 33, 0, 70, 7]
        pattern_starts = [3, 17, 16, 21, 0, 7, 33, 1, 128, 5, 9, 11, 0, 15, 7, 19]
        seq_lens, starts = pattern_lens * 4, pattern_starts * 4
    src, bt, cu, tts, scale, seq_starts = _make_inputs(
        dtype, kv_cache_dtype, entry_size, block_size, seq_lens, seed=13, starts=starts
    )
    total = int(cu[-1].item())
    init = torch.full((total, entry_size), -123.0, dtype=dtype, device=device)
    expected = _torch_reference(
        src, init, bt, cu, total, kv_cache_dtype, scale, seq_starts
    )
    actual = init.clone()
    flaggems_vllm.gather_and_maybe_dequant_cache(
        src, actual, bt, cu, tts, total, kv_cache_dtype, scale, seq_starts
    )
    torch.testing.assert_close(_bits(actual), _bits(expected), rtol=0, atol=0)
    if _HAS_NATIVE:
        native = init.clone()
        _run_native(src, native, bt, cu, tts, total, kv_cache_dtype, scale, seq_starts)
        torch.testing.assert_close(_bits(actual), _bits(native), rtol=0, atol=0)
    if pattern == "skewed":
        # A partial final tile must respect both num_tokens and total lengths.
        clamped = total // 2 + 7
        expected = _torch_reference(
            src, init, bt, cu, clamped, kv_cache_dtype, scale, seq_starts
        )
        actual = init.clone()
        flaggems_vllm.gather_and_maybe_dequant_cache(
            src, actual, bt, cu, tts, clamped, kv_cache_dtype, scale, seq_starts
        )
        torch.testing.assert_close(_bits(actual), _bits(expected), rtol=0, atol=0)


@pytest.mark.parametrize("kv_cache_dtype", ["fp8", "fp8_e4m3", "fp8_ds_mla"])
@pytest.mark.gather_and_maybe_dequant_cache
@torch.inference_mode()
def test_fp8_e4m3_aliases_are_bitwise_equal(kv_cache_dtype):
    dtype = torch.bfloat16
    entry_size = 576
    src, bt, cu, tts, scale, _ = _make_inputs(
        dtype, "fp8_e4m3", entry_size, 16, [9, 0, 31], seed=7
    )
    total = int(cu[-1].item())
    init = torch.zeros((total, entry_size), dtype=dtype, device=device)
    expected = init.clone()
    flaggems_vllm.gather_and_maybe_dequant_cache(
        src, expected, bt, cu, tts, total, "fp8", scale, None
    )
    actual = init.clone()
    flaggems_vllm.gather_and_maybe_dequant_cache(
        src, actual, bt, cu, tts, total, kv_cache_dtype, scale, None
    )
    torch.testing.assert_close(_bits(actual), _bits(expected), rtol=0, atol=0)


@pytest.mark.parametrize("kv_cache_dtype", ["fp8_e4m3", "fp8_e5m2"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.gather_and_maybe_dequant_cache
@torch.inference_mode()
def test_fp8_all_byte_patterns_bitwise(kv_cache_dtype, dtype):
    if not _HAS_NATIVE:
        pytest.skip("vLLM native op is required as the FP8 truth table reference")
    entry_size = 576
    # One row per byte value exercises finite, subnormal, signed-zero, Inf and
    # NaN encodings for both E4M3 and E5M2.
    rows = torch.arange(256, dtype=torch.uint8, device=device)[:, None, None]
    src = rows.expand(256, 1, entry_size).contiguous()
    bt = torch.arange(256, dtype=torch.int32, device=device).view(1, 256)
    cu = torch.tensor([0, 256], dtype=torch.int32, device=device)
    tts = torch.zeros(256, dtype=torch.int32, device=device)
    scale = torch.tensor(-1.3, dtype=torch.float32, device=device)
    expected = torch.empty((256, entry_size), dtype=dtype, device=device)
    actual = torch.empty_like(expected)
    _run_native(src, expected, bt, cu, tts, 256, kv_cache_dtype, scale, None)
    flaggems_vllm.gather_and_maybe_dequant_cache(
        src, actual, bt, cu, tts, 256, kv_cache_dtype, scale, None
    )
    torch.testing.assert_close(_bits(actual), _bits(expected), rtol=0, atol=0)


@pytest.mark.gather_and_maybe_dequant_cache
@torch.inference_mode()
def test_oob_block_table_guard_skips_tokens():
    # Regression case from vLLM issue #27909: seq_starts pushes logical
    # blocks 2,3 into a block-table row with two entries.
    block_size, entry_size = 64, 576
    block_table = torch.tensor([[1, 2]], dtype=torch.int32, device=device)
    seq_starts = torch.tensor([128], dtype=torch.int32, device=device)
    seq_len = 65
    cu = torch.tensor([0, seq_len], dtype=torch.int32, device=device)
    tts = torch.zeros(seq_len, dtype=torch.int32, device=device)
    src = torch.randn((5, block_size, entry_size), dtype=torch.float16, device=device)
    init = torch.full((seq_len, entry_size), -17.0, dtype=torch.float16, device=device)
    actual = init.clone()
    flaggems_vllm.gather_and_maybe_dequant_cache(
        src, actual, block_table, cu, tts, seq_len, "auto", None, seq_starts
    )
    torch.testing.assert_close(actual, init, rtol=0, atol=0)
    if _HAS_NATIVE:
        native = init.clone()
        _run_native(
            src,
            native,
            block_table,
            cu,
            tts,
            seq_len,
            "auto",
            torch.ones((), dtype=torch.float32, device=device),
            seq_starts,
        )
        torch.testing.assert_close(actual, native, rtol=0, atol=0)


@pytest.mark.gather_and_maybe_dequant_cache
@torch.inference_mode()
def test_num_tokens_clamps_cumulative_lengths():
    dtype, entry_size, block_size = torch.bfloat16, 512, 16
    src, bt, cu, tts, scale, _ = _make_inputs(
        dtype, "fp8", entry_size, block_size, [5, 10, 9], seed=5
    )
    total = 15
    num_tokens = 8
    init = torch.full((total, entry_size), -9.0, dtype=dtype, device=device)
    expected = _torch_reference(src, init, bt, cu, num_tokens, "fp8", scale, None)
    actual = init.clone()
    flaggems_vllm.gather_and_maybe_dequant_cache(
        src, actual, bt, cu, tts, num_tokens, "fp8", scale, None
    )
    torch.testing.assert_close(_bits(actual), _bits(expected), rtol=0, atol=0)
    torch.testing.assert_close(actual[8:], init[8:], rtol=0, atol=0)


@pytest.mark.parametrize("kv_cache_dtype", ["auto", "fp8"])
@pytest.mark.gather_and_maybe_dequant_cache
@torch.inference_mode()
def test_noncontiguous_cache_and_destination_strides(kv_cache_dtype):
    dtype, entry_size, block_size, pad = torch.bfloat16, 576, 16, 32
    src, bt, cu, tts, scale, _ = _make_inputs(
        dtype, kv_cache_dtype, entry_size, block_size, [3, 19, 0, 8], seed=11
    )
    total = int(cu[-1].item())
    base_cache = torch.zeros(
        (src.size(0), block_size, entry_size + pad), dtype=src.dtype, device=device
    )
    base_cache[..., :entry_size].copy_(src)
    cache_view = base_cache[..., :entry_size]
    base_dst = torch.full((total, entry_size + pad), -21.0, dtype=dtype, device=device)
    dst_view = base_dst[:, :entry_size]
    init = torch.full((total, entry_size), -21.0, dtype=dtype, device=device)
    expected = _torch_reference(
        cache_view, init, bt, cu, total, kv_cache_dtype, scale, None
    )
    flaggems_vllm.gather_and_maybe_dequant_cache(
        cache_view, dst_view, bt, cu, tts, total, kv_cache_dtype, scale, None
    )
    torch.testing.assert_close(_bits(dst_view), _bits(expected), rtol=0, atol=0)
    torch.testing.assert_close(
        base_cache[..., entry_size:], torch.zeros_like(base_cache[..., entry_size:])
    )
    torch.testing.assert_close(
        base_dst[:, entry_size:], init.new_full((total, pad), -21.0)
    )


@pytest.mark.gather_and_maybe_dequant_cache
@torch.inference_mode()
def test_empty_call_is_noop_and_token_to_seq_is_ignored():
    dtype, entry_size = torch.bfloat16, 576
    src, bt, cu, tts, scale, _ = _make_inputs(
        dtype, "fp8", entry_size, 16, [3, 7], seed=3
    )
    total = int(cu[-1].item())
    init = torch.full((total, entry_size), -5.0, dtype=dtype, device=device)
    actual = init.clone()
    flaggems_vllm.gather_and_maybe_dequant_cache(
        src, actual, bt, cu, tts, 0, "fp8", scale, None
    )
    torch.testing.assert_close(actual, init, rtol=0, atol=0)

    # Current vLLM main deliberately ignores token_to_seq; passing sentinel
    # values must still produce the cu_seq_lens-driven gather.
    expected = _torch_reference(src, init, bt, cu, total, "fp8", scale, None)
    bad_tts = torch.full_like(tts, -1)
    flaggems_vllm.gather_and_maybe_dequant_cache(
        src, actual, bt, cu, bad_tts, total, "fp8", scale, None
    )
    torch.testing.assert_close(_bits(actual), _bits(expected), rtol=0, atol=0)


@pytest.mark.gather_and_maybe_dequant_cache
@torch.inference_mode()
def test_rejects_unsupported_inputs():
    dtype, entry_size = torch.bfloat16, 576
    src, bt, cu, tts, scale, _ = _make_inputs(dtype, "fp8", entry_size, 16, [4], seed=9)
    total = int(cu[-1].item())
    dst = torch.empty((total, entry_size), dtype=dtype, device=device)
    with pytest.raises(NotImplementedError, match="entry_size"):
        flaggems_vllm.gather_and_maybe_dequant_cache(
            src[..., :256], dst[:, :256], bt, cu, tts, total, "fp8", scale, None
        )
    with pytest.raises(NotImplementedError, match="uint8"):
        flaggems_vllm.gather_and_maybe_dequant_cache(
            src.to(torch.float16), dst, bt, cu, tts, total, "fp8", scale, None
        )
    with pytest.raises(NotImplementedError, match="src_cache.dtype"):
        flaggems_vllm.gather_and_maybe_dequant_cache(
            src, dst, bt, cu, tts, total, "auto", scale, None
        )
    with pytest.raises(NotImplementedError, match="Unsupported kv_cache_dtype"):
        flaggems_vllm.gather_and_maybe_dequant_cache(
            src, dst, bt, cu, tts, total, "int8", scale, None
        )
    with pytest.raises(ValueError, match="block_table must be int32"):
        flaggems_vllm.gather_and_maybe_dequant_cache(
            src, dst, bt.long(), cu, tts, total, "fp8", scale, None
        )
    with pytest.raises(ValueError, match="float32 tensor with one element"):
        flaggems_vllm.gather_and_maybe_dequant_cache(
            src, dst, bt, cu, tts, total, "fp8", scale.half(), None
        )
