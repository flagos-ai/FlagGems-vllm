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

import pytest
import torch

import flaggems_vllm
from tests.rope_reference import _torch_apply_rotary_pos_emb

from . import base, consts


def _native_op():
    """Resolve a native kernel without loading an inference framework."""
    if flaggems_vllm.vendor_name == "hygon":
        try:
            from aiter.ops.triton.rope import rope_cached_thd_positions_2c_fwd
        except (ImportError, OSError, RuntimeError, AttributeError):
            return None
        return rope_cached_thd_positions_2c_fwd

    if flaggems_vllm.vendor_name == "iluvatar":
        # ixformer exposes the same in-place Q/K interface without importing vLLM.
        try:
            from ixformer import vllm_rotary_embedding
        except (ImportError, OSError, RuntimeError, AttributeError):
            return None
        return vllm_rotary_embedding

    if flaggems_vllm.vendor_name == "thead":
        try:
            from flash_attn.layers.rotary import apply_rotary_emb
        except (ImportError, OSError, RuntimeError, AttributeError):
            return None

        def flash_rope(q, k, cos, sin, interleaved):
            return (
                apply_rotary_emb(q, cos, sin, interleaved=interleaved),
                apply_rotary_emb(k, cos, sin, interleaved=interleaved),
            )

        return flash_rope

    if flaggems_vllm.vendor_name == "mthreads":
        # Importing the optional MUSA extension registers its PyTorch ops.
        try:
            import torchada  # noqa: F401
        except (ImportError, OSError, RuntimeError):
            pass

    try:
        key = torch._C._dispatch_key_for_device(torch.device(flaggems_vllm.device).type)
        if flaggems_vllm.vendor_name == "mthreads":
            op = getattr(torch.ops.torchada, "apply_rope_inplace", None)
            if op is not None and torch._C._dispatch_has_kernel_for_dispatch_key(
                "torchada::apply_rope_inplace", key
            ):
                return op
        op = getattr(torch.ops._C, "rotary_embedding", None)
        if op is not None and torch._C._dispatch_has_kernel_for_dispatch_key(
            "_C::rotary_embedding", key
        ):
            return op
    except (AttributeError, RuntimeError):
        return None
    return None


def _native_inputs(op, q, k, cos, sin, position_ids=None, rotary_interleaved=False):
    if flaggems_vllm.vendor_name == "thead":
        # FlashAttention expects batched inputs and a shared table in token order.
        if position_ids is not None:
            positions = position_ids.flatten()
            cos, sin = cos[positions], sin[positions]
            q = q.reshape(1, -1, *q.shape[-2:])
            k = k.reshape(1, -1, *k.shape[-2:])
        return q, k, cos.contiguous(), sin.contiguous(), rotary_interleaved

    if position_ids is None:
        batch, seq_len = q.shape[:2]
        position_ids = torch.arange(seq_len, device=q.device).repeat(batch)
    positions = position_ids.flatten()
    if flaggems_vllm.vendor_name == "hygon":
        # AITER rotates both tensors out of place in [tokens, heads, dim].
        # Style 0 is NeoX, 1 is GPT-J. Reuse the half-width table for each pair.
        query = q.view(-1, *q.shape[-2:])
        key = k.view(-1, *k.shape[-2:])
        # AITER computes in the promoted dtype. Match the reference's FP32
        # rotation without changing the Q/K storage or the output dtype.
        cos, sin = cos.float().contiguous(), sin.float().contiguous()
        return query, key, cos, sin, positions, int(rotary_interleaved), True, False

    # In-place kernels need private buffers to preserve the FlagGems inputs.
    cache = torch.cat((cos, sin), dim=-1)
    query = q.clone(memory_format=torch.contiguous_format).view(positions.numel(), -1)
    key = k.clone(memory_format=torch.contiguous_format).view(positions.numel(), -1)
    dim = q.size(-1)
    if op is getattr(torch.ops.torchada, "apply_rope_inplace", None):
        query = query.view(-1, q.size(-2), dim)
        key = key.view(-1, k.size(-2), dim)
        return query, key, cache, positions, not rotary_interleaved, dim
    return positions, query, key, dim, cache, not rotary_interleaved


def _check_native(op, *args, **kwargs):
    native = _native_inputs(op, *args, **kwargs)
    expected = _torch_apply_rotary_pos_emb(*args, **kwargs)
    result = op(*native)
    vendor = flaggems_vllm.vendor_name
    if vendor in ("hygon", "thead"):
        oq, ok = result
    else:
        # The in-place APIs write into private Q/K buffers.
        oq, ok = (
            native[:2]
            if op is getattr(torch.ops.torchada, "apply_rope_inplace", None)
            else native[1:3]
        )
    for out, ref in zip((oq, ok), expected):
        flaggems_vllm.testing.assert_close(out.view_as(ref), ref, ref.dtype)


class RopeBenchmark(base.GenericBenchmark):
    def set_more_shapes(self):
        return []

    def get_input_iter(self, dtype):
        # Emit a single BF16 record so optest keeps both layouts for this dtype.
        yield from super().get_input_iter(dtype)
        if dtype == torch.bfloat16:
            for tokens in (1, 8, 16, 32, 64, 128, 256, 257, 2048, 8192):
                yield from interleaved_inputs((tokens,), dtype, self.device)

    def get_latency(self, op, *args, **kwargs):
        # Exclude cache packing, position generation and copies from kernel time.
        if op is self.torch_op:
            _check_native(op, *args, **kwargs)
            # Start timing with fresh inputs after the untimed correctness check.
            return super().get_latency(op, *_native_inputs(op, *args, **kwargs))
        return super().get_latency(op, *args, **kwargs)


def get_rope_cos_sin(max_seq_len, dim, dtype, base=10000, device=flaggems_vllm.device):
    inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float().to(device) / dim))
    t = torch.arange(max_seq_len, device=device, dtype=inv_freq.dtype)
    freqs = torch.outer(t, inv_freq)
    cos = freqs.cos().to(dtype)
    sin = freqs.sin().to(dtype)
    return cos, sin


def rope_input_fn(shape, dtype, device):
    batch_size = 4
    q_heads = 8
    k_heads = 1
    head_dim = 64

    seq_len = shape[0]
    q = torch.randn(
        (batch_size, seq_len, q_heads, head_dim), dtype=dtype, device=device
    )
    k = torch.randn(
        (batch_size, seq_len, k_heads, head_dim), dtype=dtype, device=device
    )
    cos, sin = get_rope_cos_sin(seq_len, head_dim, dtype, device=device)
    yield q, k, cos, sin


@pytest.mark.apply_rotary_pos_emb
def test_apply_rotary_pos_emb():
    bench = RopeBenchmark(
        input_fn=rope_input_fn,
        op_name="apply_rotary_pos_emb",
        torch_op=_native_op(),
        gems_op=flaggems_vllm.apply_rotary_pos_emb,
        dtypes=consts.FLOAT_DTYPES,
    )
    bench.run()


def interleaved_inputs(shape, dtype, device):
    n = shape[0]
    q = torch.randn((n, 16, 192), device=device, dtype=dtype)[..., 128:]
    k = torch.randn((n, 1344), device=device, dtype=dtype)[:, -64:].unsqueeze(1)
    table = torch.rand((8192, 64), device=device, dtype=dtype)
    cos, sin = table.chunk(2, dim=1)
    positions = torch.arange(n, device=device, dtype=torch.int64)
    yield q, k, cos, sin, positions, True
