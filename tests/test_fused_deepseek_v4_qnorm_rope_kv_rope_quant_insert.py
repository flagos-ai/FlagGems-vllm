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

import gc
import sys

import pytest
import torch

import flaggems_vllm
from flaggems_vllm.ops.fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert import (
    fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert as _generic_impl,
)

from .conftest import QUICK_MODE

VLLM_REF_AVAILABLE = False
VLLM_0_22_0_AVAILABLE = False
VLLM_MUSA_0_1_28_AVAILABLE = False
IS_MTHREADS = flaggems_vllm.vendor_name == "mthreads"
if IS_MTHREADS:
    try:
        from vllm_musa import _custom_ops as _musa_custom_ops

        VLLM_REF_AVAILABLE = hasattr(
            _musa_custom_ops, "deepseek_v4_qnorm_rope_kv_insert"
        )
        if VLLM_REF_AVAILABLE:
            try:
                import vllm_musa
                from packaging.version import InvalidVersion, Version

                version = getattr(vllm_musa, "__version__", "0.0.0")
                parsed = Version(version.split("+", 1)[0])
                VLLM_MUSA_0_1_28_AVAILABLE = parsed >= Version("0.1.28")
            except InvalidVersion:
                VLLM_MUSA_0_1_28_AVAILABLE = False
    except (ImportError, AttributeError, RuntimeError):
        VLLM_REF_AVAILABLE = False
else:
    try:
        import vllm._custom_ops  # noqa: F401 - loads torch.ops._C

        VLLM_REF_AVAILABLE = hasattr(
            torch.ops._C, "fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert"
        )
        if VLLM_REF_AVAILABLE:
            try:
                import vllm
                from packaging.version import InvalidVersion, Version

                version = getattr(vllm, "__version__", "0.0.0")
                parsed = Version(version.split("+", 1)[0])
                VLLM_0_22_0_AVAILABLE = parsed >= Version("0.22.0")
            except InvalidVersion:
                VLLM_0_22_0_AVAILABLE = False
    except (ImportError, AttributeError, RuntimeError):
        VLLM_REF_AVAILABLE = False


def musa_ref_wrapper(
    q,
    kv,
    k_cache,
    slot_mapping,
    positions,
    cos_sin_cache,
    num_heads,
    eps,
    block_size,
):
    if VLLM_MUSA_0_1_28_AVAILABLE:
        return _musa_custom_ops.deepseek_v4_qnorm_rope_kv_insert(
            q,
            kv,
            k_cache,
            slot_mapping,
            positions,
            cos_sin_cache,
            eps,
            block_size,
            num_heads,
        )
    else:
        _musa_custom_ops.deepseek_v4_qnorm_rope_kv_insert(
            q,
            kv,
            k_cache,
            slot_mapping,
            positions,
            cos_sin_cache,
            eps,
            block_size,
        )
        return q


def cuda_ref_wrapper(
    q,
    kv,
    k_cache,
    slot_mapping,
    positions,
    cos_sin_cache,
    num_heads,
    eps,
    block_size,
):
    if VLLM_0_22_0_AVAILABLE:
        return torch.ops._C.fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert(
            q,
            kv,
            k_cache,
            slot_mapping,
            positions,
            cos_sin_cache,
            num_heads,
            eps,
            block_size,
        )
    else:
        torch.ops._C.fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert(
            q,
            kv,
            k_cache,
            slot_mapping,
            positions,
            cos_sin_cache,
            eps,
            block_size,
        )
        return q


HEAD_DIM = 512
ROPE_DIM = 64
NOPE_DIM = HEAD_DIM - ROPE_DIM  # 448
QUANT_BLOCK = 64
FP8_MAX = 448.0
TOKEN_DATA_BYTES = NOPE_DIM + ROPE_DIM * 2  # 576
NUM_QUANT_BLOCKS = NOPE_DIM // QUANT_BLOCK  # 7
SCALE_BYTES_PER_TOKEN = NUM_QUANT_BLOCKS + 1  # 8
HEAD_BYTES = TOKEN_DATA_BYTES + SCALE_BYTES_PER_TOKEN  # 584
V41_QUANT_BLOCK = 32
V41_NUM_QUANT_BLOCKS = HEAD_DIM // V41_QUANT_BLOCK  # 16
V41_SCALE_BYTES_PER_TOKEN = V41_NUM_QUANT_BLOCKS  # 16
V41_HEAD_BYTES = HEAD_DIM + HEAD_DIM // 32  # 528


# ─── pytorch reference implementation from vllm ───


def make_cos_sin_cache(max_pos: int, rope_dim: int, dtype, device):
    """Build a cos||sin cache matching DeepseekV4ScalingRotaryEmbedding layout.
    cos_sin_cache[pos, :rope_dim/2] = cos(theta), [rope_dim/2:] = sin(theta).
    """
    if max_pos <= 8192:
        base = 10000.0
    elif max_pos <= 32768:
        base = 20000.0
    elif max_pos <= 65536:
        base = 40000.0
    elif max_pos <= 98304:
        base = 60000.0
    else:
        base = 100000.0

    inv_freq = 1.0 / (
        base
        ** (torch.arange(0, rope_dim, 2, dtype=torch.float32, device=device) / rope_dim)
    )
    t = torch.arange(max_pos, dtype=torch.float32, device=device)
    freqs = torch.einsum("i,j -> ij", t, inv_freq)  # [max_pos, rope_dim/2]
    cache = torch.cat((freqs.cos(), freqs.sin()), dim=-1)  # [max_pos, rope_dim]
    return cache.to(dtype)


def apply_rope_gptj_last_k(
    rope: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
) -> torch.Tensor:
    """GPT-J-style (interleaved-pair) RoPE.
    rope: [..., rope_dim], float
    positions: [num_tokens] int64 (positions[i] corresponds to x[i, ...])
    cos_sin_cache: [max_pos, rope_dim] float (cos|sin layout)
    """
    rope_dim = cos_sin_cache.shape[-1]
    half = rope_dim // 2

    # Gather cos/sin for each token position: [num_tokens, rope_dim]
    cs = cos_sin_cache[positions].to(torch.float32)  # [N, rope_dim]
    cos = cs[..., :half]  # [N, half]
    sin = cs[..., half:]  # [N, half]

    # Make rope pairs: reshape last dim to [half, 2]
    shape = rope.shape
    rope = rope.reshape(*shape[:-1], half, 2).float()
    even = rope[..., 0]  # [..., half]
    odd = rope[..., 1]

    # Broadcast cos/sin over any heads dim in between.  cos/sin are [N, half].
    # Add singleton dims for intermediate axes.
    for _ in range(rope.ndim - 3):
        cos = cos.unsqueeze(1)
        sin = sin.unsqueeze(1)

    new_even = even * cos - odd * sin
    new_odd = even * sin + odd * cos
    return torch.stack((new_even, new_odd), dim=-1).reshape(shape)


def rmsnorm_no_weight_f32(x: torch.Tensor, eps: float) -> torch.Tensor:
    """RMSNorm with no learnable weight, matching
    `RMSNorm(head_dim, has_weight=False)`."""
    xf = x.float()
    variance = xf.pow(2).mean(dim=-1, keepdim=True)
    return xf * torch.rsqrt(variance + eps)


# ─── pytorch reference implementation from vllm end ───


def _exact_pow2(exponent: torch.Tensor) -> torch.Tensor:
    """2 ** exponent for an integer-valued `exponent`, exactly.

    torch.exp2 is one ULP low for most integer arguments on Ascend, and the oracle
    divides by this value, which flips E4M3 ties. Build the float from its exponent
    field instead, on CPU.
    """
    code = (exponent.detach().cpu().to(torch.int32) + 127).clamp(0, 255)
    pow2 = (code << 23).contiguous().view(torch.float32)
    return pow2.to(device=exponent.device, dtype=exponent.dtype)


def _to_e4m3_uint8(x: torch.Tensor) -> torch.Tensor:
    """The reference FP8 conversion, returned as uint8 bit patterns.

    torch_npu has the float8_e4m3fn dtype but cannot cast to it, so this elementwise
    step falls back to CPU.
    """
    try:
        return x.to(torch.float8_e4m3fn).view(torch.uint8)
    except RuntimeError:
        return x.cpu().to(torch.float8_e4m3fn).view(torch.uint8).to(x.device)


def torch_quantize_and_insert_k_cache(
    k: torch.Tensor,  # [num_tokens, 512] bf16
    k_cache: torch.Tensor,  # [num_blocks, block_bytes] uint8
    slot_mapping: torch.Tensor,  # [num_tokens_insert] int64
    block_size: int = 64,
    kv_mxfp8: bool = False,
):
    """
    K Cache block layout (block_size=64 tokens):
    kv_mxfp8 = False:
    - First 64 * 576 = 36864 bytes: Token data
      - Each token: 448 bytes (fp8) + 128 bytes (bf16)
    - Next 64 * 8 = 512 bytes: Scales
      - Each token: 8 bytes (uint8 scales, 7 real + 1 padding)
    - Padded to multiple of 576

    kv_mxfp8 = True:
    - First 64 * 512 = 32768 bytes: Token data
      - Each token: 512 bytes (fp8)
    - Next 64 * 16 = 1024 bytes: Scales
      - Each token: 16 bytes (16 uint8 scales)
    """
    assert k.is_contiguous() and k.dim() == 2 and k.shape[1] == HEAD_DIM
    assert k.dtype == torch.bfloat16
    assert k_cache.dim() == 2
    assert k_cache.dtype == torch.uint8
    assert slot_mapping.dim() == 1
    num_tokens = k.shape[0]
    num_blocks, block_bytes = k_cache.shape
    num_tokens_insert = slot_mapping.shape[0]
    assert num_tokens_insert <= num_tokens

    token_id = torch.arange(num_tokens_insert, device=slot_mapping.device)
    slot_id = slot_mapping[token_id]
    mask = slot_id >= 0
    num = mask.sum()
    if num == 0:
        return
    if num < num_tokens_insert:
        slot_id = slot_id[mask]
        token_id = token_id[mask]
    block_id = slot_id // block_size
    pos_in_block = slot_id % block_size

    def quant_kv(kv_quant_blk):
        block_max = torch.max(torch.abs(kv_quant_blk), dim=-1).values
        block_max = torch.clamp(block_max, min=1e-4)
        raw_scale = block_max / FP8_MAX
        log_scale = torch.log2(raw_scale)
        exponent = torch.ceil(log_scale)
        scale = _exact_pow2(exponent)
        x_scaled = kv_quant_blk / scale[:, :, None]
        x_clamped = torch.clamp(x_scaled, min=-FP8_MAX, max=FP8_MAX)
        x_uint8 = _to_e4m3_uint8(x_clamped)
        encoded_scale = exponent + 127.0
        encoded_scale = torch.clamp(encoded_scale, min=0.0, max=255.0).to(torch.uint8)
        return x_uint8, encoded_scale

    if not kv_mxfp8:
        fp8_off = pos_in_block * TOKEN_DATA_BYTES
        bf16_off = fp8_off + NOPE_DIM
        scale_off = block_size * TOKEN_DATA_BYTES + pos_in_block * SCALE_BYTES_PER_TOKEN
        scale_pad_off = scale_off + NUM_QUANT_BLOCKS

        k_direct = (
            k[token_id, NOPE_DIM:]
            .view(torch.uint8)
            .view(num, ROPE_DIM * 2)
            .to(torch.uint8)
        )
        bf16_range = torch.arange(ROPE_DIM * 2, dtype=torch.int64, device=k.device)
        k_cache[block_id[:, None], bf16_off[:, None] + bf16_range[None, :]] = k_direct

        k_quant = k[token_id, :NOPE_DIM]
        kv_quant_blk = k_quant.view(num, NUM_QUANT_BLOCKS, QUANT_BLOCK).to(
            torch.float32
        )
        x_uint8, encoded_scale = quant_kv(kv_quant_blk)
        fp8_range = torch.arange(NOPE_DIM, dtype=torch.int64, device=k.device)
        k_cache[block_id[:, None], fp8_off[:, None] + fp8_range[None, :]] = (
            x_uint8.view(num, NOPE_DIM)
        )
        scale_range = torch.arange(NUM_QUANT_BLOCKS, dtype=torch.int64, device=k.device)
        k_cache[block_id[:, None], scale_off[:, None] + scale_range[None, :]] = (
            encoded_scale
        )
        k_cache[block_id, scale_pad_off] = 0
    else:
        fp8_off = pos_in_block * HEAD_DIM
        scale_off = block_size * HEAD_DIM + pos_in_block * V41_SCALE_BYTES_PER_TOKEN
        kv_quant_blk = k.view(num, V41_NUM_QUANT_BLOCKS, V41_QUANT_BLOCK).to(
            torch.float32
        )
        x_uint8, encoded_scale = quant_kv(kv_quant_blk)
        fp8_range = torch.arange(HEAD_DIM, dtype=torch.int64, device=k.device)
        k_cache[block_id[:, None], fp8_off[:, None] + fp8_range[None, :]] = (
            x_uint8.view(num, HEAD_DIM)
        )
        scale_range = torch.arange(
            V41_NUM_QUANT_BLOCKS, dtype=torch.int64, device=k.device
        )
        k_cache[block_id[:, None], scale_off[:, None] + scale_range[None, :]] = (
            encoded_scale
        )


def k_cache_compare(
    k_cache: torch.Tensor,
    k_cache_ref: torch.Tensor,
    block_size: int,
    rtol: float = 1e-2,
    atol: float = 1e-2,
):
    """
    K Cache block layout (block_size=64 tokens):
    - First 64 * 576 = 36864 bytes: Token data
      - Each token: 448 bytes (fp8) + 128 bytes (bf16)
    - Next 64 * 8 = 512 bytes: Scales
      - Each token: 8 bytes (uint8 scales, 7 real + 1 padding)
    - Padded to multiple of 576
    """
    assert k_cache.dim() == 2 and k_cache.shape == k_cache_ref.shape
    num_blocks = k_cache.shape[0]
    scale_start = block_size * TOKEN_DATA_BYTES
    scale_end = block_size * HEAD_BYTES
    token_data = k_cache[:, :scale_start].view(num_blocks, block_size, TOKEN_DATA_BYTES)
    token_data_ref = k_cache_ref[:, :scale_start].view(
        num_blocks, block_size, TOKEN_DATA_BYTES
    )
    # quantization data part, uint8
    torch.testing.assert_close(
        token_data[:, :, :NOPE_DIM],
        token_data_ref[:, :, :NOPE_DIM],
        rtol=0,
        atol=0,
    )
    # rope part, bf16
    torch.testing.assert_close(
        token_data[:, :, NOPE_DIM:TOKEN_DATA_BYTES].view(torch.bfloat16),
        token_data_ref[:, :, NOPE_DIM:TOKEN_DATA_BYTES].view(torch.bfloat16),
        rtol=rtol,
        atol=atol,
    )
    # quantization scale part, uint8
    torch.testing.assert_close(
        k_cache[:, scale_start:scale_end],
        k_cache_ref[:, scale_start:scale_end],
        rtol=0,
        atol=0,
    )


# Rows of q (tokens x heads) the reference processes at once, so the largest
# shapes fit in device memory. Rows are independent; small cases are one chunk.
_REF_ROWS_PER_CHUNK = 1 << 19


def _tokens_per_chunk(x: torch.Tensor) -> int:
    rows_per_token = x.numel() // (x.shape[0] * x.shape[-1])
    return max(1, _REF_ROWS_PER_CHUNK // rows_per_token)


def _assert_close_by_token(actual, expected, rtol, atol):
    """assert_close over token slices, so the comparison's own temporaries are
    the size of one chunk rather than of q."""
    step = _tokens_per_chunk(actual)
    for start in range(0, actual.shape[0], step):
        torch.testing.assert_close(
            actual[start : start + step],
            expected[start : start + step],
            rtol=rtol,
            atol=atol,
            msg=lambda m, start=start: f"tokens from {start}: {m}",
        )


def ref_impl(
    q,
    kv,
    k_cache,
    slot_mapping,
    positions,
    cos_sin_cache,
    q_head_padded,
    eps,
    bs,
    apply_q_norm: bool = True,
    kv_mxfp8: bool = False,
    apply_q_rope: bool = True,
    is_q_interleaved: bool = False,
):
    """The oracle: always this file's torch reference, never vLLM's kernel;
    `test_matches_vllm_reference` cross-checks against vLLM separately.
    """
    rope_dim = cos_sin_cache.shape[-1]
    head_dim = q.shape[-1]
    nope_dim = head_dim - rope_dim

    if q_head_padded == 0:
        q_out = q.new_empty([0])
    else:
        q_out = q.new_empty([q.shape[0], q_head_padded, 512])
        num_heads = q.shape[1]
        step = _tokens_per_chunk(q)
        for start in range(0, q.shape[0], step):
            q_chunk = q[start : start + step]
            if apply_q_norm:
                q_next = rmsnorm_no_weight_f32(q_chunk, eps)
                if apply_q_rope:
                    q_next[..., nope_dim:] = apply_rope_gptj_last_k(
                        q_next[..., nope_dim:],
                        positions[start : start + step],
                        cos_sin_cache,
                    ).to(q.dtype)
            else:
                q_next = q_chunk.clone()
                if apply_q_rope:
                    q_next[..., nope_dim:] = apply_rope_gptj_last_k(
                        q_next[..., nope_dim:].float(),
                        positions[start : start + step],
                        cos_sin_cache,
                    ).to(q.dtype)
            q_out_chunk = q_out[start : start + step]
            if is_q_interleaved:
                real_step = q_out_chunk.shape[0]
                q_next = q_next.reshape(real_step, num_heads * 32, 16)
                q_out_chunk = q_out_chunk.reshape(real_step, 32, q_head_padded, 16)
                for i in range(num_heads * 32):
                    q_out_chunk[:, i // num_heads, i % num_heads, :] = q_next[:, i, :]
                q_out_chunk[:, :, num_heads:, :] = 0
            else:
                q_out_chunk[:, :num_heads, :] = q_next
                q_out_chunk[:, num_heads:, :] = 0

    kv_next = kv.clone()
    if kv.size(0) > slot_mapping.size(0):
        kv_next = kv_next[: slot_mapping.size(0), :]
        positions = positions[: slot_mapping.size(0)]
    kv_next[..., nope_dim:] = apply_rope_gptj_last_k(
        kv_next[..., nope_dim:].float(),
        positions,
        cos_sin_cache,
    ).to(kv.dtype)
    torch_quantize_and_insert_k_cache(
        kv_next, k_cache, slot_mapping, block_size=bs, kv_mxfp8=kv_mxfp8
    )
    return q_out


def fused_impl(
    q,
    kv,
    k_cache,
    slot_mapping,
    positions,
    cos_sin_cache,
    q_head_padded,
    eps,
    bs,
    apply_q_norm: bool = True,
    kv_mxfp8: bool = False,
    apply_q_rope: bool = True,
    is_q_interleaved: bool = False,
):
    return flaggems_vllm.fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert_v2(
        q,
        kv,
        k_cache,
        slot_mapping,
        positions,
        cos_sin_cache,
        q_head_padded,
        eps,
        bs,
        apply_q_norm,
        kv_mxfp8,
        apply_q_rope,
        is_q_interleaved,
    )


@pytest.fixture(autouse=True)
def _release_failed_case_memory():
    """Drop the last failure's traceback, which pytest keeps for post-mortem
    debugging and which holds the failed case's tensors, before the next case.
    """
    yield
    sys.last_type = sys.last_value = sys.last_traceback = None
    if hasattr(sys, "last_exc"):
        sys.last_exc = None
    gc.collect()
    flaggems_vllm.runtime.torch_device_fn.empty_cache()


# ── Test 1: Q path numerical parity ──────────────────────────────────────────


@pytest.mark.fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert
@pytest.mark.parametrize("num_tokens", [1, 4, 17, 64])
@pytest.mark.parametrize("n_heads", [8, 64])
def test_q_path_matches_reference(num_tokens: int, n_heads: int):
    torch.manual_seed(0)
    device = flaggems_vllm.device
    dtype = torch.bfloat16
    eps = 1e-6
    max_pos = max(4096, num_tokens)
    num_blocks = 2
    bs = 16
    q_head_padded = 64

    q = torch.randn(num_tokens, n_heads, HEAD_DIM, dtype=dtype, device=device)
    kv = torch.zeros(num_tokens, HEAD_DIM, dtype=dtype, device=device)
    k_cache = torch.zeros(
        num_blocks, bs, HEAD_BYTES, dtype=torch.uint8, device=device
    ).view(num_blocks, -1)
    slot_mapping = torch.full((num_tokens,), -1, dtype=torch.int64, device=device)
    positions = torch.arange(num_tokens, dtype=torch.int64, device=device)
    cos_sin_cache = make_cos_sin_cache(max_pos, ROPE_DIM, torch.float32, device)
    k_cache_ref = k_cache.clone()

    q_out_ref = ref_impl(
        q,
        kv,
        k_cache_ref,
        slot_mapping,
        positions,
        cos_sin_cache,
        q_head_padded,
        eps,
        bs,
    )

    q_out_res = fused_impl(
        q,
        kv,
        k_cache,
        slot_mapping,
        positions,
        cos_sin_cache,
        q_head_padded,
        eps,
        bs,
    )

    torch.testing.assert_close(q_out_res, q_out_ref, rtol=1e-2, atol=1e-2)


# ── Test 2: KV path round-trip byte/value parity ─────────────────────────────


def _ue8m0_per_block_scales(kv_roped_nope_f32: torch.Tensor, qblock: int):
    """Return per-token per-block max scale (used to bound FP8 error)."""
    n_tok, nope = kv_roped_nope_f32.shape
    n_blocks = nope // qblock
    blocks = kv_roped_nope_f32.view(n_tok, n_blocks, qblock)
    absmax = blocks.abs().amax(dim=-1).clamp(min=1e-4)
    raw = absmax / FP8_MAX
    exponent = torch.ceil(torch.log2(raw))
    return _exact_pow2(exponent)  # [n_tok, n_blocks]


@pytest.mark.fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert
@pytest.mark.parametrize("num_tokens", [1, 4, 17, 64])
@pytest.mark.parametrize("block_size", [16, 64])
def test_kv_path_matches_reference(num_tokens: int, block_size: int):
    torch.manual_seed(1)
    device = flaggems_vllm.device
    dtype = torch.bfloat16
    eps = 1e-6
    max_pos = max(4096, num_tokens)
    num_blocks = (num_tokens + block_size - 1) // block_size + 1
    q_head_padded = 64

    q = torch.zeros(num_tokens, 1, HEAD_DIM, dtype=dtype, device=device)
    kv = torch.randn(num_tokens, HEAD_DIM, dtype=dtype, device=device)
    k_cache = torch.zeros(
        num_blocks, block_size * HEAD_BYTES, dtype=torch.uint8, device=device
    )
    positions = torch.arange(num_tokens, dtype=torch.int64, device=device)
    cos_sin_cache = make_cos_sin_cache(max_pos, ROPE_DIM, torch.float32, device)
    slot_mapping = torch.arange(num_tokens, dtype=torch.int64, device=device)
    k_cache_ref = k_cache.clone()

    ref_impl(
        q,
        kv,
        k_cache_ref,
        slot_mapping,
        positions,
        cos_sin_cache,
        q_head_padded,
        eps,
        block_size,
    )

    fused_impl(
        q,
        kv,
        k_cache,
        slot_mapping,
        positions,
        cos_sin_cache,
        q_head_padded,
        eps,
        block_size,
    )

    k_cache_compare(k_cache, k_cache_ref, block_size, rtol=1e-2, atol=1e-2)


# ── Test 2b: DP padding (slot_mapping shorter than q/kv) ─────────────────────


@pytest.mark.fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert
@pytest.mark.parametrize("num_tokens", [4, 17])
@pytest.mark.parametrize("pad", [1, 5])
@pytest.mark.parametrize("block_size", [16, 64])
def test_kv_path_with_dp_padding(num_tokens: int, pad: int, block_size: int):
    """slot_mapping.size(0) < q.size(0): the kernel must skip padded
    tokens in the KV branch while still running Q-norm+RoPE on all rows."""
    torch.manual_seed(3)
    device = flaggems_vllm.device
    dtype = torch.bfloat16
    eps = 1e-6
    max_pos = max(4096, num_tokens)
    total = num_tokens + pad
    num_blocks = (num_tokens + block_size - 1) // block_size + 1
    q_head_padded = 64

    q = torch.zeros(total, 1, HEAD_DIM, dtype=dtype, device=device)
    kv = torch.randn(total, HEAD_DIM, dtype=dtype, device=device)
    k_cache = torch.zeros(
        num_blocks, block_size * HEAD_BYTES, dtype=torch.uint8, device=device
    )
    positions = torch.arange(total, dtype=torch.int64, device=device)
    cos_sin_cache = make_cos_sin_cache(max_pos, ROPE_DIM, torch.float32, device)
    slot_mapping = torch.arange(num_tokens, dtype=torch.int64, device=device)
    k_cache_ref = k_cache.clone()

    ref_impl(
        q,
        kv,
        k_cache_ref,
        slot_mapping,
        positions,
        cos_sin_cache,
        q_head_padded,
        eps,
        block_size,
    )

    fused_impl(
        q,
        kv,
        k_cache,
        slot_mapping,
        positions,
        cos_sin_cache,
        q_head_padded,
        eps,
        block_size,
    )

    torch.testing.assert_close(k_cache, k_cache_ref, rtol=0, atol=0)


# ── Test 2c: page-aligned V4 cache (padding between pages) ───────────────────


@pytest.mark.fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert
@pytest.mark.skipif(
    flaggems_vllm.vendor_name != "ascend",
    reason="Ascend-only regression for page-aligned V4 caches",
)
@pytest.mark.parametrize("block_size", [64, 256])
def test_kv_path_with_page_aligned_cache(block_size: int):
    """vLLM pads each V4 page stride up to a 576-byte boundary while keeping the
    logical page width, so pages are not contiguous with one another. Writes must
    use the actual page stride and leave padding and unwritten slots untouched."""
    torch.manual_seed(6)
    device = flaggems_vllm.device
    dtype = torch.bfloat16
    eps = 1e-6
    num_blocks = 2
    page_bytes = block_size * HEAD_BYTES
    page_stride = ((page_bytes + 575) // 576) * 576
    assert page_stride > page_bytes
    num_tokens = 7
    n_heads = 8
    q_head_padded = 64
    max_pos = max(4096, num_tokens)

    # Seed every byte with a sentinel pattern so padding and unwritten slots are
    # distinguishable from both written data and zero-initialized memory.
    backing = torch.randint(
        0, 256, (num_blocks * page_stride,), dtype=torch.uint8, device=device
    )
    initial_backing = backing.clone()
    k_cache = backing.as_strided((num_blocks, page_bytes), (page_stride, 1))
    assert k_cache.stride() == (page_stride, 1)
    assert not k_cache.is_contiguous()

    reference_backing = initial_backing.clone()
    k_cache_ref = reference_backing.as_strided(
        (num_blocks, page_bytes), (page_stride, 1)
    )

    q = torch.randn(num_tokens, n_heads, HEAD_DIM, dtype=dtype, device=device)
    kv = torch.randn(num_tokens, HEAD_DIM, dtype=dtype, device=device)
    # Slots span both pages, including the page boundary; -1 is left unwritten.
    slot_mapping = torch.tensor(
        [0, 1, block_size - 1, block_size, block_size + 1, 2 * block_size - 1, -1],
        dtype=torch.int64,
        device=device,
    )
    positions = torch.arange(num_tokens, dtype=torch.int64, device=device)
    cos_sin_cache = make_cos_sin_cache(max_pos, ROPE_DIM, torch.float32, device)

    q_out_ref = ref_impl(
        q,
        kv,
        k_cache_ref,
        slot_mapping,
        positions,
        cos_sin_cache,
        q_head_padded,
        eps,
        block_size,
    )
    q_out_res = fused_impl(
        q,
        kv,
        k_cache,
        slot_mapping,
        positions,
        cos_sin_cache,
        q_head_padded,
        eps,
        block_size,
    )

    _assert_close_by_token(q_out_res, q_out_ref, rtol=1e-2, atol=1e-2)
    # Flat comparison covers written pages, unwritten slots and page padding.
    torch.testing.assert_close(backing, reference_backing, rtol=0, atol=0)
    for block in range(num_blocks):
        page_start = block * page_stride
        pad_start = page_start + page_bytes
        pad_end = (block + 1) * page_stride
        torch.testing.assert_close(
            backing[pad_start:pad_end],
            initial_backing[pad_start:pad_end],
            rtol=0,
            atol=0,
        )
        # Cross-page writes must land in the original backing storage.
        assert torch.any(
            backing[page_start : page_start + page_bytes]
            != initial_backing[page_start : page_start + page_bytes]
        )


# ── Test 3: combined single-call Q + KV parity ───────────────────────────────


@pytest.mark.fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert
@pytest.mark.parametrize(
    "num_tokens",
    (
        [1, 4, 17, 64]
        if QUICK_MODE
        else [1, 4, 17, 64, 8192, 32768, 65536, 98304, 131072]
    ),
)
@pytest.mark.parametrize("n_heads", [64, 128])
@pytest.mark.parametrize("block_size", [16, 64])
def test_combined_q_and_kv(num_tokens: int, n_heads: int, block_size: int):

    torch.manual_seed(2)
    device = flaggems_vllm.device
    dtype = torch.bfloat16
    eps = 1e-6
    max_pos = max(4096, num_tokens)
    num_blocks = (num_tokens + block_size - 1) // block_size + 1
    q_head_padded = 128

    if flaggems_vllm.vendor_name == "ascend" and num_tokens == 131072:
        pytest.skip(f"skip huge num_tokens ({num_tokens}): risk NPU OOM")

    q = torch.randn(num_tokens, n_heads, HEAD_DIM, dtype=dtype, device=device)
    kv = torch.randn(num_tokens, HEAD_DIM, dtype=dtype, device=device)
    k_cache = torch.zeros(
        num_blocks, block_size * HEAD_BYTES, dtype=torch.uint8, device=device
    )
    positions = torch.arange(num_tokens, dtype=torch.int64, device=device)
    cos_sin_cache = make_cos_sin_cache(max_pos, ROPE_DIM, torch.float32, device)
    slot_mapping = torch.arange(num_tokens, dtype=torch.int64, device=device)
    k_cache_ref = k_cache.clone()

    q_out_ref = ref_impl(
        q,
        kv,
        k_cache_ref,
        slot_mapping,
        positions,
        cos_sin_cache,
        q_head_padded,
        eps,
        block_size,
    )
    q_out_res = fused_impl(
        q,
        kv,
        k_cache,
        slot_mapping,
        positions,
        cos_sin_cache,
        q_head_padded,
        eps,
        block_size,
    )

    _assert_close_by_token(q_out_res, q_out_ref, rtol=1e-2, atol=1e-2)
    k_cache_compare(k_cache, k_cache_ref, block_size, rtol=1e-2, atol=1e-2)


_OVERRIDE_ACTIVE = (
    flaggems_vllm.fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert is not _generic_impl
)


@pytest.mark.fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert
@pytest.mark.skipif(
    not _OVERRIDE_ACTIVE,
    reason="No backend override registered; the generic kernel is in use",
)
@pytest.mark.parametrize(
    "num_tokens",
    [1, 17, 513] if QUICK_MODE else [1, 17, 64, 511, 512, 777, 1000, 4096],
)
@pytest.mark.parametrize("n_heads", [64, 128])
@pytest.mark.parametrize("block_size", [16, 64])
def test_backend_override_matches_reference(
    num_tokens: int, n_heads: int, block_size: int
):
    torch.manual_seed(3)
    device = flaggems_vllm.device
    eps = 1e-6
    max_pos = max(4096, num_tokens)
    num_blocks = (num_tokens + block_size - 1) // block_size + 1
    q_head_padded = 128

    q = torch.randn(num_tokens, n_heads, HEAD_DIM, dtype=torch.bfloat16, device=device)
    kv = torch.randn(num_tokens, HEAD_DIM, dtype=torch.bfloat16, device=device)
    k_cache = torch.zeros(
        num_blocks, block_size * HEAD_BYTES, dtype=torch.uint8, device=device
    )
    slot_mapping = torch.arange(num_tokens, dtype=torch.int64, device=device)
    positions = torch.arange(num_tokens, dtype=torch.int64, device=device)
    cos_sin_cache = make_cos_sin_cache(max_pos, ROPE_DIM, torch.float32, device)
    k_cache_ref = k_cache.clone()

    q_out_ref = ref_impl(
        q,
        kv,
        k_cache_ref,
        slot_mapping,
        positions,
        cos_sin_cache,
        q_head_padded,
        eps,
        block_size,
    )
    q_out_res = fused_impl(
        q,
        kv,
        k_cache,
        slot_mapping,
        positions,
        cos_sin_cache,
        q_head_padded,
        eps,
        block_size,
    )

    k_cache_compare(k_cache, k_cache_ref, block_size, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(q_out_res, q_out_ref, rtol=1e-2, atol=1e-2)


@pytest.mark.fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert
@pytest.mark.skipif(not VLLM_REF_AVAILABLE, reason="vLLM is not installed")
@pytest.mark.parametrize(
    "num_tokens", [17, 512] if QUICK_MODE else [17, 512, 777, 4096]
)
@pytest.mark.parametrize("n_heads", [64, 128])
@pytest.mark.parametrize("block_size", [16, 64])
def test_matches_vllm_reference(num_tokens: int, n_heads: int, block_size: int):
    """Cross-check against vLLM's own kernel; skipped where vLLM is absent. The tests
    above compare against this file's torch reference instead.
    """
    torch.manual_seed(4)
    device = flaggems_vllm.device
    dtype = torch.bfloat16
    eps = 1e-6
    max_pos = max(4096, num_tokens)
    num_blocks = (num_tokens + block_size - 1) // block_size + 1
    q_head_padded = n_heads

    q = torch.randn(num_tokens, n_heads, HEAD_DIM, dtype=dtype, device=device)
    kv = torch.randn(num_tokens, HEAD_DIM, dtype=dtype, device=device)
    k_cache = torch.zeros(
        num_blocks, block_size * HEAD_BYTES, dtype=torch.uint8, device=device
    )
    positions = torch.arange(num_tokens, dtype=torch.int64, device=device)
    cos_sin_cache = make_cos_sin_cache(max_pos, ROPE_DIM, torch.float32, device)
    slot_mapping = torch.arange(num_tokens, dtype=torch.int64, device=device)
    k_cache_ref = k_cache.clone()

    try:
        vllm_ref_impl = musa_ref_wrapper if IS_MTHREADS else cuda_ref_wrapper
        q_out_ref = vllm_ref_impl(
            q.clone(),  # This parameter was in-place in older versions
            kv,
            (
                k_cache_ref.view(k_cache_ref.shape[0], -1, HEAD_BYTES)
                if IS_MTHREADS
                else k_cache_ref
            ),
            slot_mapping,
            positions,
            cos_sin_cache,
            q_head_padded,
            eps,
            block_size,
        )
        torch.zeros(1, device=device).sum()  # a launch is what surfaces the error
        flaggems_vllm.runtime.torch_device_fn.synchronize()
    except Exception as e:  # registered but unlaunchable -- e.g. MetaX C550
        reason = str(e).splitlines()[0] if str(e) else type(e).__name__
        pytest.skip("vLLM kernel is registered but fails to run: " + reason)

    q_out_res = fused_impl(
        q,
        kv,
        k_cache,
        slot_mapping,
        positions,
        cos_sin_cache,
        q_head_padded,
        eps,
        block_size,
    )

    _assert_close_by_token(q_out_res, q_out_ref, rtol=1e-2, atol=1e-2)
    k_cache_compare(k_cache, k_cache_ref, block_size, rtol=1e-2, atol=1e-2)


@pytest.mark.fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert
@pytest.mark.parametrize("n_heads", [16, 64])
@pytest.mark.parametrize("is_q_interleaved", [False, True])
@pytest.mark.parametrize("apply_q_norm", [False, True])
@pytest.mark.parametrize("apply_q_rope", [False, True])
def test_kv_mxfp8_and_q_interleaved(
    n_heads: int, is_q_interleaved: bool, apply_q_norm: bool, apply_q_rope: bool
):
    torch.manual_seed(5)
    device = flaggems_vllm.device
    dtype = torch.bfloat16
    block_size, num_tokens, q_head_padded = 64, 5, 64
    eps = 1e-6
    max_pos = max(4096, num_tokens)
    num_blocks = (num_tokens + block_size - 1) // block_size + 1

    q = torch.randn(num_tokens, n_heads, HEAD_DIM, dtype=dtype, device=device)
    kv = torch.randn(num_tokens, HEAD_DIM, dtype=dtype, device=device)
    k_cache = torch.zeros(
        num_blocks, block_size * V41_HEAD_BYTES, dtype=torch.uint8, device=device
    )
    positions = torch.arange(num_tokens, dtype=torch.int64, device=device)
    cos_sin_cache = make_cos_sin_cache(max_pos, ROPE_DIM, torch.float32, device)
    slot_mapping = torch.arange(num_tokens, dtype=torch.int64, device=device)
    k_cache_ref = k_cache.clone()

    q_out_ref = ref_impl(
        q,
        kv,
        k_cache_ref,
        slot_mapping,
        positions,
        cos_sin_cache,
        q_head_padded,
        eps,
        block_size,
        apply_q_norm,
        True,  # kv_mxfp8
        apply_q_rope,
        is_q_interleaved,
    )
    q_out_res = fused_impl(
        q,
        kv,
        k_cache,
        slot_mapping,
        positions,
        cos_sin_cache,
        q_head_padded,
        eps,
        block_size,
        apply_q_norm,
        True,  # kv_mxfp8
        apply_q_rope,
        is_q_interleaved,
    )

    _assert_close_by_token(q_out_res, q_out_ref, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(k_cache, k_cache_ref)
