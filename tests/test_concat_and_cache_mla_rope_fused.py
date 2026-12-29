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

import random
from types import SimpleNamespace

import pytest
import torch

import flaggems_vllm

from . import accuracy_utils as utils

device = flaggems_vllm.device
vendor_name = flaggems_vllm.vendor_name
_IS_NVIDIA = vendor_name == "nvidia" and torch.cuda.is_available()
_SKIP_REASON = "concat_and_cache_mla_rope_fused is currently NVIDIA-only"

pytestmark = pytest.mark.skipif(not _IS_NVIDIA, reason=_SKIP_REASON)

CUDA_DEVICES = []
if _IS_NVIDIA:
    CUDA_DEVICES = (
        [str(device)]
        if torch.cuda.device_count() == 1
        else [f"cuda:{i}" for i in range(2)]
    )

_HAS_VLLM_FUSED = False
if _IS_NVIDIA:
    try:
        import vllm._custom_ops  # noqa: F401

        _HAS_VLLM_FUSED = hasattr(
            torch.ops._C_cache_ops, "concat_and_cache_mla_rope_fused"
        )
    except (ImportError, RuntimeError):
        pass


def _eager_rope(x, cos, sin, is_neox):
    """RoPE in fp32. x: [..., rot_dim], cos/sin: [embed_dim] (broadcastable)."""
    embed = cos.shape[-1]
    if is_neox:
        x1 = x[..., :embed]
        x2 = x[..., embed:]
    else:
        x1 = x[..., 0::2]
        x2 = x[..., 1::2]
    o1 = x1 * cos - x2 * sin
    o2 = x2 * cos + x1 * sin
    out = torch.empty_like(x)
    if is_neox:
        out[..., :embed] = o1
        out[..., embed:] = o2
    else:
        out[..., 0::2] = o1
        out[..., 1::2] = o2
    return out


def _eager_ref(
    positions, q_pe, k_pe, kv_c, cos_sin_cache, is_neox, slot_mapping, kv_cache
):
    """In-place reference mirroring csrc/cache_kernels_fused.cu (fp32 math)."""
    rot_dim = q_pe.shape[-1]
    embed = rot_dim // 2
    cs = cos_sin_cache.float().reshape(cos_sin_cache.shape[0], -1)
    rank = kv_c.shape[1]
    block_size = kv_cache.shape[1]
    for t in range(slot_mapping.numel()):
        slot = slot_mapping[t].item()
        pos = positions[t].item()
        cos = cs[pos, :embed]
        sin = cs[pos, embed:]
        q_pe[t] = _eager_rope(q_pe[t].float(), cos, sin, is_neox).to(q_pe.dtype)
        k_pe[t] = _eager_rope(k_pe[t].float(), cos, sin, is_neox).to(k_pe.dtype)
        if slot < 0:
            continue  # DCP/padded token: RoPE is applied, cache store is skipped
        block = slot // block_size
        off = slot % block_size
        kv_cache[block, off, :rank] = kv_c[t]
        kv_cache[block, off, rank:] = k_pe[t]


def _make_inputs(
    num_tokens,
    num_q_heads,
    rot_dim,
    kv_lora_rank,
    block_size,
    num_blocks,
    dtype,
    is_neox,
    seed,
    device,
):
    random.seed(seed)
    torch.manual_seed(seed)
    total_slots = num_blocks * block_size
    slot_mapping = torch.tensor(
        random.sample(range(total_slots), num_tokens), dtype=torch.long, device=device
    )
    max_position = 4096
    positions = torch.randint(
        0, max_position, (num_tokens,), dtype=torch.long, device=device
    )
    q_pe = torch.randn(num_tokens, num_q_heads, rot_dim, dtype=dtype, device=device)
    k_pe = torch.randn(num_tokens, rot_dim, dtype=dtype, device=device)
    kv_c = torch.randn(num_tokens, kv_lora_rank, dtype=dtype, device=device)
    cos_sin_cache = torch.randn(max_position, rot_dim, dtype=dtype, device=device)
    kv_cache = torch.zeros(
        num_blocks, block_size, kv_lora_rank + rot_dim, dtype=dtype, device=device
    )
    scale = torch.tensor(0.1, dtype=torch.float32, device=device)
    return positions, q_pe, k_pe, kv_c, cos_sin_cache, slot_mapping, kv_cache, scale


@pytest.mark.concat_and_cache_mla_rope_fused
@pytest.mark.parametrize("kv_lora_rank", [512])
@pytest.mark.parametrize("rot_dim", [64])
@pytest.mark.parametrize("num_q_heads", [16])
@pytest.mark.parametrize("num_tokens", [42])
@pytest.mark.parametrize("block_size", [16])
@pytest.mark.parametrize("num_blocks", [8])
@pytest.mark.parametrize("dtype", [torch.half, torch.bfloat16, torch.float])
@pytest.mark.parametrize("is_neox", [True, False])
@pytest.mark.parametrize("seed", [0])
@pytest.mark.parametrize("device", CUDA_DEVICES)
@pytest.mark.parametrize("kv_cache_dtype", ["auto"])
@torch.inference_mode()
def test_concat_and_cache_mla_rope_fused(
    kv_lora_rank,
    rot_dim,
    num_q_heads,
    num_tokens,
    block_size,
    num_blocks,
    dtype,
    is_neox,
    seed,
    device,
    kv_cache_dtype,
):
    (positions, q_pe, k_pe, kv_c, cos_sin_cache, slot_mapping, kv_cache, scale) = (
        _make_inputs(
            num_tokens,
            num_q_heads,
            rot_dim,
            kv_lora_rank,
            block_size,
            num_blocks,
            dtype,
            is_neox,
            seed,
            device,
        )
    )

    ref_q = q_pe.clone()
    ref_k = k_pe.clone()
    ref_cache = kv_cache.clone()
    if _HAS_VLLM_FUSED and device.startswith("cuda") and kv_cache_dtype == "auto":
        torch.ops._C_cache_ops.concat_and_cache_mla_rope_fused(
            positions,
            ref_q,
            ref_k,
            kv_c,
            cos_sin_cache,
            is_neox,
            slot_mapping,
            ref_cache,
            kv_cache_dtype,
            scale,
        )
    else:
        _eager_ref(
            positions,
            ref_q,
            ref_k,
            kv_c,
            cos_sin_cache,
            is_neox,
            slot_mapping,
            ref_cache,
        )

    flaggems_vllm.concat_and_cache_mla_rope_fused(
        positions,
        q_pe,
        k_pe,
        kv_c,
        cos_sin_cache,
        is_neox,
        slot_mapping,
        kv_cache,
        kv_cache_dtype,
        scale,
    )

    if dtype in (torch.half, torch.bfloat16) and _HAS_VLLM_FUSED:
        # Keep dtype-level tolerance in this auto-mode smoke test. Exact
        # native parity, including FP8 cache bit patterns, is covered below.
        utils.gems_assert_close(
            q_pe, utils.to_reference(ref_q), dtype, atol=0.02, rtol=0.02
        )
        utils.gems_assert_close(
            k_pe, utils.to_reference(ref_k), dtype, atol=0.02, rtol=0.02
        )
        utils.gems_assert_close(
            kv_cache, utils.to_reference(ref_cache), dtype, atol=0.02, rtol=0.02
        )
    else:
        utils.gems_assert_close(q_pe, utils.to_reference(ref_q), dtype)
        utils.gems_assert_close(k_pe, utils.to_reference(ref_k), dtype)
        utils.gems_assert_close(kv_cache, utils.to_reference(ref_cache), kv_cache.dtype)


@pytest.mark.concat_and_cache_mla_rope_fused
@torch.inference_mode()
def test_negative_slot_skips_cache_only():
    dtype = torch.bfloat16
    rank, rot_dim, heads, tokens = 512, 64, 4, 4
    torch.manual_seed(0)
    q_pe = torch.randn(tokens, heads, rot_dim, dtype=dtype, device=device)
    k_pe = torch.randn(tokens, rot_dim, dtype=dtype, device=device)
    kv_c = torch.randn(tokens, rank, dtype=dtype, device=device)
    cos_sin_cache = torch.randn(128, rot_dim, dtype=dtype, device=device)
    positions = torch.arange(tokens, dtype=torch.long, device=device)
    slots = torch.tensor([3, -1, 6, 0], dtype=torch.long, device=device)
    cache = torch.full((3, 4, rank + rot_dim), -17, dtype=dtype, device=device)
    ref_q = q_pe.clone()
    ref_k = k_pe.clone()
    ref_cache = cache.clone()

    _eager_ref(
        positions,
        ref_q,
        ref_k,
        kv_c,
        cos_sin_cache,
        True,
        slots,
        ref_cache,
    )
    flaggems_vllm.concat_and_cache_mla_rope_fused(
        positions,
        q_pe,
        k_pe,
        kv_c,
        cos_sin_cache,
        True,
        slots,
        cache,
        "auto",
        torch.ones((), device=device),
    )

    # Token 1 has slot -1: Q/K still receive RoPE, but no cache entry is written.
    utils.gems_assert_close(
        q_pe, utils.to_reference(ref_q), dtype, atol=0.02, rtol=0.02
    )
    utils.gems_assert_close(
        k_pe, utils.to_reference(ref_k), dtype, atol=0.02, rtol=0.02
    )
    utils.gems_assert_close(
        cache, utils.to_reference(ref_cache), dtype, atol=0.02, rtol=0.02
    )
    flat = cache.view(-1, rank + rot_dim)
    for slot in range(12):
        if slot not in (0, 3, 6):
            utils.gems_assert_equal(
                flat[slot],
                utils.to_reference(torch.full_like(flat[slot], -17)),
            )


@pytest.mark.concat_and_cache_mla_rope_fused
@torch.inference_mode()
def test_zero_tokens_noop():
    dtype = torch.bfloat16
    q_pe = torch.randn(0, 4, 64, dtype=dtype, device=device)
    k_pe = torch.randn(0, 64, dtype=dtype, device=device)
    kv_c = torch.randn(0, 512, dtype=dtype, device=device)
    cos_sin_cache = torch.randn(8, 64, dtype=dtype, device=device)
    positions = torch.empty(0, dtype=torch.long, device=device)
    slots = torch.empty(0, dtype=torch.long, device=device)
    cache = torch.zeros(2, 4, 576, dtype=dtype, device=device)
    # Must return without launching anything.
    flaggems_vllm.concat_and_cache_mla_rope_fused(
        positions,
        q_pe,
        k_pe,
        kv_c,
        cos_sin_cache,
        True,
        slots,
        cache,
        "auto",
        torch.ones((), device=device),
    )


@pytest.mark.concat_and_cache_mla_rope_fused
@torch.inference_mode()
def test_cuda_graph_padded_inputs():
    if not _HAS_VLLM_FUSED:
        pytest.skip("The native vLLM fused operator is required")

    dtype = torch.bfloat16
    actual_tokens, padded_tokens = 3, 5
    heads, rot_dim, rank = 4, 64, 512

    torch.manual_seed(0)
    positions = torch.arange(padded_tokens, dtype=torch.long, device=device)
    q_pe = torch.randn(padded_tokens, heads, rot_dim, dtype=dtype, device=device)
    k_pe = torch.randn(padded_tokens, rot_dim, dtype=dtype, device=device)
    kv_c = torch.randn(padded_tokens, rank, dtype=dtype, device=device)
    cos_sin_cache = torch.randn(128, rot_dim, dtype=dtype, device=device)
    slots = torch.tensor([2, 0, 7], dtype=torch.long, device=device)
    cache = torch.zeros(4, 4, rank + rot_dim, dtype=dtype, device=device)
    scale = torch.ones((), dtype=torch.float32, device=device)

    ref_q = q_pe.clone()
    ref_k = k_pe.clone()
    ref_cache = cache.clone()

    torch.ops._C_cache_ops.concat_and_cache_mla_rope_fused(
        positions,
        ref_q,
        ref_k,
        kv_c,
        cos_sin_cache,
        True,
        slots,
        ref_cache,
        "auto",
        scale,
    )
    flaggems_vllm.concat_and_cache_mla_rope_fused(
        positions,
        q_pe,
        k_pe,
        kv_c,
        cos_sin_cache,
        True,
        slots,
        cache,
        "auto",
        scale,
    )

    utils.gems_assert_close(
        q_pe, utils.to_reference(ref_q), dtype, atol=0.02, rtol=0.02
    )
    utils.gems_assert_close(
        k_pe, utils.to_reference(ref_k), dtype, atol=0.02, rtol=0.02
    )
    utils.gems_assert_close(
        cache, utils.to_reference(ref_cache), dtype, atol=0.02, rtol=0.02
    )

    # Tokens beyond slot_mapping.numel() are CUDA Graph padding.
    utils.gems_assert_equal(
        q_pe[actual_tokens:], utils.to_reference(ref_q[actual_tokens:])
    )
    utils.gems_assert_equal(
        k_pe[actual_tokens:], utils.to_reference(ref_k[actual_tokens:])
    )


@pytest.mark.concat_and_cache_mla_rope_fused
@pytest.mark.parametrize("dtype", [torch.half, torch.bfloat16, torch.float])
@pytest.mark.parametrize(
    "kv_cache_dtype", ["fp8", "fp8_e4m3", "fp8_ds_mla", "fp8_e5m2"]
)
@pytest.mark.parametrize("scale_value", [0.1, 0.0001])
@pytest.mark.parametrize("is_neox", [True, False])
@torch.inference_mode()
def test_fp8_cache_matches_native(
    dtype,
    kv_cache_dtype,
    scale_value,
    is_neox,
):
    if not _HAS_VLLM_FUSED:
        pytest.skip("The native CUDA vLLM fused operator is required")

    num_tokens = 42
    num_q_heads = 16
    rot_dim = 64
    kv_lora_rank = 512
    block_size = 16
    num_blocks = 8

    (
        positions,
        q_pe,
        k_pe,
        kv_c,
        cos_sin_cache,
        slot_mapping,
        _,
        scale,
    ) = _make_inputs(
        num_tokens,
        num_q_heads,
        rot_dim,
        kv_lora_rank,
        block_size,
        num_blocks,
        dtype,
        is_neox,
        0,
        device,
    )

    kv_cache = torch.zeros(
        num_blocks,
        block_size,
        kv_lora_rank + rot_dim,
        dtype=torch.uint8,
        device=device,
    )
    scale.fill_(scale_value)

    ref_q = q_pe.clone()
    ref_k = k_pe.clone()
    ref_cache = kv_cache.clone()

    torch.ops._C_cache_ops.concat_and_cache_mla_rope_fused(
        positions,
        ref_q,
        ref_k,
        kv_c,
        cos_sin_cache,
        is_neox,
        slot_mapping,
        ref_cache,
        kv_cache_dtype,
        scale,
    )
    flaggems_vllm.concat_and_cache_mla_rope_fused(
        positions,
        q_pe,
        k_pe,
        kv_c,
        cos_sin_cache,
        is_neox,
        slot_mapping,
        kv_cache,
        kv_cache_dtype,
        scale,
    )

    # FP8 cache storage and RoPE outputs must match native CUDA bit for bit.
    utils.gems_assert_equal(q_pe, utils.to_reference(ref_q))
    utils.gems_assert_equal(k_pe, utils.to_reference(ref_k))
    utils.gems_assert_equal(kv_cache, utils.to_reference(ref_cache))


def _call_fused(inputs, is_neox=True, kv_cache_dtype="auto"):
    (
        positions,
        q_pe,
        k_pe,
        kv_c,
        cos_sin_cache,
        slot_mapping,
        kv_cache,
        scale,
    ) = inputs
    return flaggems_vllm.concat_and_cache_mla_rope_fused(
        positions,
        q_pe,
        k_pe,
        kv_c,
        cos_sin_cache,
        is_neox,
        slot_mapping,
        kv_cache,
        kv_cache_dtype,
        scale,
    )


@pytest.mark.concat_and_cache_mla_rope_fused
@torch.inference_mode()
def test_four_dimensional_kv_cache():
    dtype = torch.bfloat16
    inputs = _make_inputs(4, 4, 64, 512, 4, 2, dtype, True, 0, device)
    positions, q_pe, k_pe, kv_c, cos_sin_cache, slots, cache, scale = inputs

    ref_q = q_pe.clone()
    ref_k = k_pe.clone()
    ref_cache = cache.clone()
    if _HAS_VLLM_FUSED:
        torch.ops._C_cache_ops.concat_and_cache_mla_rope_fused(
            positions,
            ref_q,
            ref_k,
            kv_c,
            cos_sin_cache,
            True,
            slots,
            ref_cache,
            "auto",
            scale,
        )
    else:
        _eager_ref(
            positions,
            ref_q,
            ref_k,
            kv_c,
            cos_sin_cache,
            True,
            slots,
            ref_cache,
        )

    cache_4d = cache.unsqueeze(2)
    assert cache_4d.ndim == 4 and cache_4d.shape[2] == 1
    _call_fused((positions, q_pe, k_pe, kv_c, cos_sin_cache, slots, cache_4d, scale))

    utils.gems_assert_close(
        q_pe, utils.to_reference(ref_q), dtype, atol=0.02, rtol=0.02
    )
    utils.gems_assert_close(
        k_pe, utils.to_reference(ref_k), dtype, atol=0.02, rtol=0.02
    )
    utils.gems_assert_close(
        cache_4d.squeeze(2),
        utils.to_reference(ref_cache),
        dtype,
        atol=0.02,
        rtol=0.02,
    )


@pytest.mark.concat_and_cache_mla_rope_fused
@torch.inference_mode()
def test_rejects_unsupported_input_dtype():
    inputs = _make_inputs(2, 4, 64, 512, 4, 2, torch.float64, True, 0, device)
    with pytest.raises(NotImplementedError, match="Unsupported input dtype"):
        _call_fused(inputs)


@pytest.mark.concat_and_cache_mla_rope_fused
@torch.inference_mode()
def test_rejects_noncontiguous_token_indices():
    inputs = _make_inputs(4, 4, 64, 512, 4, 2, torch.bfloat16, True, 0, device)
    positions, q_pe, k_pe, kv_c, cos_sin_cache, slots, cache, scale = inputs

    bad_positions = torch.arange(8, dtype=torch.long, device=device)[::2]
    bad_slots = torch.stack((slots, slots), dim=1)[:, 0]
    assert bad_positions.stride(0) != 1
    assert bad_slots.stride(0) != 1

    with pytest.raises(NotImplementedError, match="must be contiguous"):
        _call_fused(
            (bad_positions, q_pe, k_pe, kv_c, cos_sin_cache, slots, cache, scale)
        )
    with pytest.raises(NotImplementedError, match="must be contiguous"):
        _call_fused(
            (positions, q_pe, k_pe, kv_c, cos_sin_cache, bad_slots, cache, scale)
        )


@pytest.mark.concat_and_cache_mla_rope_fused
@torch.inference_mode()
def test_rejects_overlapping_kv_cache():
    inputs = _make_inputs(2, 4, 64, 512, 4, 2, torch.bfloat16, True, 0, device)
    positions, q_pe, k_pe, kv_c, cos_sin_cache, slots, cache, scale = inputs

    row_overlap = cache.as_strided(
        cache.shape, (cache.stride(0), cache.size(2) // 2, 1)
    )
    block_overlap = cache.as_strided(
        cache.shape,
        (cache.size(1) * cache.size(2) // 2, cache.stride(1), 1),
    )

    with pytest.raises(NotImplementedError, match="rows must not overlap"):
        _call_fused(
            (positions, q_pe, k_pe, kv_c, cos_sin_cache, slots, row_overlap, scale)
        )
    with pytest.raises(NotImplementedError, match="blocks must not overlap"):
        _call_fused(
            (positions, q_pe, k_pe, kv_c, cos_sin_cache, slots, block_overlap, scale)
        )


@pytest.mark.concat_and_cache_mla_rope_fused
@torch.inference_mode()
def test_non_nvidia_vendor_is_rejected(monkeypatch):
    inputs = _make_inputs(2, 4, 64, 512, 4, 2, torch.bfloat16, True, 0, device)
    fake_runtime = SimpleNamespace(device=SimpleNamespace(vendor_name="hygon"))
    monkeypatch.setitem(
        flaggems_vllm.concat_and_cache_mla_rope_fused.__globals__,
        "runtime",
        fake_runtime,
    )

    with pytest.raises(NotImplementedError, match="NVIDIA-only"):
        _call_fused(inputs)


@pytest.mark.concat_and_cache_mla_rope_fused
@pytest.mark.parametrize("kv_cache_dtype", ["fp8e4m3", "fp8e5m2"])
@torch.inference_mode()
def test_rejects_unsupported_kv_cache_dtype(kv_cache_dtype):
    inputs = _make_inputs(2, 4, 64, 512, 4, 2, torch.bfloat16, True, 0, device)
    with pytest.raises(ValueError, match="Unsupported kv_cache_dtype"):
        _call_fused(inputs, kv_cache_dtype=kv_cache_dtype)


@pytest.mark.concat_and_cache_mla_rope_fused
@pytest.mark.parametrize(
    ("kv_cache_dtype", "dtype"),
    [("float16", torch.float16), ("bfloat16", torch.bfloat16)],
)
@torch.inference_mode()
def test_explicit_unquantized_kv_cache_dtype(kv_cache_dtype, dtype):
    inputs = _make_inputs(4, 4, 64, 512, 4, 2, dtype, True, 0, device)
    positions, q_pe, k_pe, kv_c, cos_sin_cache, slots, cache, scale = inputs
    ref_q = q_pe.clone()
    ref_k = k_pe.clone()
    ref_cache = cache.clone()

    if _HAS_VLLM_FUSED:
        torch.ops._C_cache_ops.concat_and_cache_mla_rope_fused(
            positions,
            ref_q,
            ref_k,
            kv_c,
            cos_sin_cache,
            True,
            slots,
            ref_cache,
            kv_cache_dtype,
            scale,
        )
    else:
        _eager_ref(
            positions,
            ref_q,
            ref_k,
            kv_c,
            cos_sin_cache,
            True,
            slots,
            ref_cache,
        )

    _call_fused(inputs, kv_cache_dtype=kv_cache_dtype)

    utils.gems_assert_close(
        q_pe, utils.to_reference(ref_q), dtype, atol=0.02, rtol=0.02
    )
    utils.gems_assert_close(
        k_pe, utils.to_reference(ref_k), dtype, atol=0.02, rtol=0.02
    )
    utils.gems_assert_close(
        cache, utils.to_reference(ref_cache), dtype, atol=0.02, rtol=0.02
    )
