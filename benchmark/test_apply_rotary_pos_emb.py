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

from . import base, consts


def _native_op():
    """Only time vLLM's registered rotary kernel on the active device."""
    try:
        from vllm import _custom_ops as ops

        op = getattr(ops, "rotary_embedding", None)
        key = torch._C._dispatch_key_for_device(torch.device(flaggems_vllm.device).type)
        if callable(op) and torch._C._dispatch_has_kernel_for_dispatch_key(
            "_C::rotary_embedding", key
        ):
            return op
    except (ImportError, AttributeError, OSError, RuntimeError):
        # The Python wrapper can be installed without the vendor extension.
        pass
    return None


def _native_inputs(q, k, cos, sin, position_ids=None, rotary_interleaved=False):
    # vLLM rotates flattened Q/K in place. Give it private buffers so the
    # FlagGems measurement still sees the original inputs and their strides.
    if position_ids is None:
        batch, seq_len = q.shape[:2]
        position_ids = torch.arange(seq_len, device=q.device).repeat(batch)
    positions = position_ids.flatten()
    cache = torch.cat((cos, sin), dim=-1)
    query = q.clone(memory_format=torch.contiguous_format).view(positions.numel(), -1)
    key = k.clone(memory_format=torch.contiguous_format).view(positions.numel(), -1)
    return positions, query, key, q.size(-1), cache, not rotary_interleaved


class RopeBenchmark(base.GenericBenchmark):
    def set_more_shapes(self):
        return []

    def get_latency(self, op, *args, **kwargs):
        # Exclude cache packing, position generation and copies from kernel time.
        if op is self.torch_op:
            args = _native_inputs(*args, **kwargs)
            return super().get_latency(op, *args)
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


class InterleavedViewsBenchmark(RopeBenchmark):
    def set_shapes(self, shape_file_path=None):
        self.shapes = [(n,) for n in (1, 8, 16, 32, 64, 128, 256, 257, 2048, 8192)]


def interleaved_inputs(shape, dtype, device):
    n = shape[0]
    q = torch.randn((n, 16, 192), device=device, dtype=dtype)[..., 128:]
    k = torch.randn((n, 1344), device=device, dtype=dtype)[:, -64:].unsqueeze(1)
    table = torch.rand((8192, 64), device=device, dtype=dtype)
    cos, sin = table.chunk(2, dim=1)
    positions = torch.arange(n, device=device, dtype=torch.int64)
    yield q, k, cos, sin, positions, True


@pytest.mark.apply_rotary_pos_emb
def test_apply_rotary_pos_emb_interleaved_views():
    bench = InterleavedViewsBenchmark(
        input_fn=interleaved_inputs,
        op_name="apply_rotary_pos_emb",
        torch_op=_native_op(),
        gems_op=flaggems_vllm.apply_rotary_pos_emb,
        dtypes=[torch.bfloat16],
    )
    bench.run()
