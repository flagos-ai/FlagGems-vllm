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

import importlib
import random
import time

import pytest
import torch

import flaggems_vllm

from . import accuracy_utils as utils
from . import conftest as cfg

random.seed(time.time() // 100)


def _torch_apply_rotary_pos_emb(
    q, k, cos, sin, position_ids=None, rotary_interleaved=False
):
    # Adapted from vLLM's ApplyRotaryEmb.forward_static (Apache-2.0).
    # Keep the accuracy reference usable without vLLM or a vendor extension.
    if position_ids is None:
        seq_len = q.size(-3)
        cos, sin = cos[:seq_len], sin[:seq_len]
    else:
        cos, sin = cos[position_ids], sin[position_ids]

    cos = cos.unsqueeze(-2).float()
    sin = sin.unsqueeze(-2).float()

    def rotate(x):
        dtype = x.dtype
        x = x.float()
        if rotary_interleaved:
            # MetaX can miscompute broadcast products on stride-2 single-head views.
            x1 = x[..., ::2].contiguous()
            x2 = x[..., 1::2].contiguous()
        else:
            x1, x2 = x.chunk(2, dim=-1)

        out1 = x1 * cos - x2 * sin
        out2 = x2 * cos + x1 * sin
        if rotary_interleaved:
            out = torch.stack((out1, out2), dim=-1).flatten(-2)
        else:
            out = torch.cat((out1, out2), dim=-1)
        return out.to(dtype)

    return rotate(q), rotate(k)


def _get_rope_cos_sin(max_seq_len, dim, dtype, base=10000, device=flaggems_vllm.device):
    inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float().to(device) / dim))
    t = torch.arange(max_seq_len, device=device, dtype=inv_freq.dtype)
    freqs = torch.outer(t, inv_freq)
    cos = freqs.cos().to(dtype)
    sin = freqs.sin().to(dtype)

    return cos, sin


@pytest.mark.apply_rotary_pos_emb
@pytest.mark.parametrize(
    "interleaved, expected",
    [(False, [1, -4, 3, 2]), (True, [1, 2, -4, 3])],
)
def test_rope_reference_pairing(interleaved, expected):
    # Identity for the first pair and a quarter turn for the second.
    q = torch.tensor([[[[1, 2, 3, 4]]]], dtype=torch.float16)
    cos = torch.tensor([[1, 0]], dtype=q.dtype)
    sin = torch.tensor([[0, 1]], dtype=q.dtype)
    q_out, k_out = _torch_apply_rotary_pos_emb(
        q, -q, cos, sin, rotary_interleaved=interleaved
    )
    ref = torch.tensor(expected, dtype=q.dtype).reshape_as(q)
    torch.testing.assert_close(q_out, ref, rtol=0, atol=0)
    torch.testing.assert_close(k_out, -ref, rtol=0, atol=0)


@pytest.mark.apply_rotary_pos_emb
@pytest.mark.parametrize("batch_size", [2] if cfg.TO_CPU else [4, 8])
@pytest.mark.parametrize("max_seq_len", [16] if cfg.TO_CPU else [512, 2048])
@pytest.mark.parametrize("q_heads,k_heads", [(8, 1), (6, 2), (1, 1), (8, 8)])
@pytest.mark.parametrize("head_dim", [8] if cfg.TO_CPU else [64, 96, 128, 256])
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("rotary_interleaved", [True, False])
@pytest.mark.parametrize("has_pos_id", [True, False])
def test_apply_rotary_pos_emb(
    batch_size,
    max_seq_len,
    q_heads,
    k_heads,
    head_dim,
    dtype,
    has_pos_id,
    rotary_interleaved,
):
    seq_len = torch.randint(1, max_seq_len, (1,)).item()
    q = torch.randn(
        (batch_size, seq_len, q_heads, head_dim),
        dtype=dtype,
        device=flaggems_vllm.device,
    )
    k = torch.randn(
        (batch_size, seq_len, k_heads, head_dim),
        dtype=dtype,
        device=flaggems_vllm.device,
    )

    position_ids = torch.randint(
        0, max_seq_len, (batch_size, seq_len), device=flaggems_vllm.device
    )
    cos, sin = _get_rope_cos_sin(
        max_seq_len, head_dim, dtype, device=flaggems_vllm.device
    )

    ref_q = utils.to_reference(q, True)
    ref_k = utils.to_reference(k, True)
    ref_cos = utils.to_reference(cos, True)
    ref_sin = utils.to_reference(sin, True)
    ref_position_ids = utils.to_reference(position_ids)

    q_embed_ref, k_embed_ref = _torch_apply_rotary_pos_emb(
        q=ref_q,
        k=ref_k,
        cos=ref_cos,
        sin=ref_sin,
        position_ids=ref_position_ids if has_pos_id else None,
        rotary_interleaved=rotary_interleaved,
    )
    q_embed_out, k_embed_out = flaggems_vllm.apply_rotary_pos_emb(
        q=q,
        k=k,
        cos=cos,
        sin=sin,
        position_ids=position_ids if has_pos_id else None,
        rotary_interleaved=rotary_interleaved,
    )

    utils.gems_assert_close(q_embed_out, q_embed_ref, dtype)
    utils.gems_assert_close(k_embed_out, k_embed_ref, dtype)


@pytest.mark.apply_rotary_pos_emb
def test_apply_rotary_pos_emb_noninterleaved_views():
    # Padded head tiles must respect distinct Q/K input and output strides.
    device = flaggems_vllm.device
    dtype = torch.float32
    q = torch.randn((17, 6, 96), device=device, dtype=dtype)[..., 32:]
    k = torch.randn((17, 3, 128), device=device, dtype=dtype)[..., :64]
    cache = torch.randn((23, 64), device=device, dtype=dtype)
    cos, sin = cache.chunk(2, dim=-1)
    positions = torch.arange(34, device=device)[::2] % 23
    expected = _torch_apply_rotary_pos_emb(
        *(utils.to_reference(t) for t in (q, k, cos, sin, positions))
    )
    actual = flaggems_vllm.apply_rotary_pos_emb(q, k, cos, sin, positions)
    for out, ref in zip(actual, expected):
        utils.gems_assert_close(out, ref, dtype)


def _rope_inputs(n_tokens, q_heads, k_heads, head_dim, dtype, max_position=4096):
    device = flaggems_vllm.device
    q = torch.randn((n_tokens, q_heads, head_dim), dtype=dtype, device=device)
    k = torch.randn((n_tokens, k_heads, head_dim), dtype=dtype, device=device)
    cos, sin = _get_rope_cos_sin(max_position, head_dim, dtype, device=device)
    position_ids = torch.randint(0, max_position, (n_tokens,), device=device)
    return q, k, cos, sin, position_ids


# Non-interleaved RoPE pairs element i with i + head_dim / 2, which another
# thread loads. In place, that thread may not have loaded yet when this one
# stores, so the result differs from run to run unless every load of a head is
# done before any store. Shapes are those where the missing barrier corrupted the
# output on H20 in 7 to 10 of 10 runs; the plain path is the one that exposes it,
# a single warp executes in lock step and hides it.
@pytest.mark.apply_rotary_pos_emb
@pytest.mark.parametrize(
    "n_tokens,q_heads,k_heads,head_dim",
    [
        (4096, 8, 1, 128),
        (4096, 32, 8, 128),
        (4096, 8, 8, 256),
        (512, 8, 1, 64),
        (64, 32, 8, 128),  # 2 warps: head_dim 128 with up to 128 tokens
    ],
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("reorder_head_loop", [False, True])
def test_apply_rotary_pos_emb_inplace_matches_out_of_place(
    monkeypatch, n_tokens, q_heads, k_heads, head_dim, dtype, reorder_head_loop
):
    from flaggems_vllm.ops import rotary_embedding

    if reorder_head_loop and not rotary_embedding._HAS_REORDER_LOOP_LOADS:
        pytest.skip("needs a FlagTree that honors tle.range(..., reorder=...)")
    if not reorder_head_loop:
        # The plain loop at the default launch configuration.
        monkeypatch.setattr(rotary_embedding, "_HAS_REORDER_LOOP_LOADS", False)

    for _ in range(8):
        q, k, cos, sin, position_ids = _rope_inputs(
            n_tokens, q_heads, k_heads, head_dim, dtype
        )
        q_ref, k_ref = flaggems_vllm.apply_rotary_pos_emb(
            q.clone(), k.clone(), cos, sin, position_ids, rotary_interleaved=False
        )
        q_inplace, k_inplace = q.clone(), k.clone()
        flaggems_vllm.apply_rotary_pos_emb(
            q_inplace,
            k_inplace,
            cos,
            sin,
            position_ids,
            rotary_interleaved=False,
            inplace=True,
        )
        torch.testing.assert_close(q_inplace, q_ref, rtol=0, atol=0)
        torch.testing.assert_close(k_inplace, k_ref, rtol=0, atol=0)


@pytest.mark.apply_rotary_pos_emb
@pytest.mark.parametrize("rotary_interleaved", [True, False])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_apply_rotary_pos_emb_inplace_matches_reference(rotary_interleaved, dtype):
    q, k, cos, sin, position_ids = _rope_inputs(257, 6, 2, 96, dtype)
    q_ref, k_ref = _torch_apply_rotary_pos_emb(
        q=utils.to_reference(q).unsqueeze(0),
        k=utils.to_reference(k).unsqueeze(0),
        cos=utils.to_reference(cos),
        sin=utils.to_reference(sin),
        position_ids=utils.to_reference(position_ids).unsqueeze(0),
        rotary_interleaved=rotary_interleaved,
    )
    q_out, k_out = q.clone(), k.clone()
    flaggems_vllm.apply_rotary_pos_emb(
        q_out,
        k_out,
        cos,
        sin,
        position_ids,
        rotary_interleaved=rotary_interleaved,
        inplace=True,
    )
    utils.gems_assert_close(q_out, q_ref.squeeze(0).to(dtype), dtype)
    utils.gems_assert_close(k_out, k_ref.squeeze(0).to(dtype), dtype)


# --- Ascend TensorView: 507035 regression -----------------------------------
# A tl.device_assert inside the Ascend TensorView RoPE kernel makes the device
# raise 507035 "vector core execution is abnormal" on CANN 9.1.0 + triton 3.5.1
# (FlagTree ascend), aborting the process with SIGABRT. The asserted condition
# is not violated -- keeping only the tautological `min(pos) >= 0` still aborts
# -- so the asserts were removed; `safe_pos` in the kernel already makes
# out-of-range ids harmless. Details and a self-contained reproducer:
# /data/jianheng/new/log/20261201_applyRotaryPosEmb_deviceAssert507035.log


def _ascend_tv_rope_source():
    """Source of the Ascend TensorView RoPE module, read without importing it."""
    import pathlib

    path = (
        pathlib.Path(flaggems_vllm.__file__).parent
        / "runtime"
        / "backend"
        / "_ascend"
        / "ops"
        / "rotary_embedding.py"
    )
    if not path.is_file():
        pytest.skip(f"{path} is not present")
    return path, path.read_text()


@pytest.mark.apply_rotary_pos_emb
def test_apply_rotary_pos_emb__ascend_tv_kernel_carries_no_device_assert():
    """Guard the 507035 workaround. Pure AST check, so it runs on any platform."""
    import ast

    path, text = _ascend_tv_rope_source()
    tree = ast.parse(text)

    kernels = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "_rotary_tv_kernel"
    ]
    assert kernels, f"_rotary_tv_kernel not found in {path}"
    asserts = [
        node
        for kernel in kernels
        for node in ast.walk(kernel)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "device_assert"
    ]
    assert not asserts, (
        "_rotary_tv_kernel must not carry tl.device_assert: on CANN 9.1.0 it "
        "triggers device error 507035 even for a tautological condition. "
        "See the log referenced above before reinstating it."
    )

    # The launch must not re-enable asserts via debug=True either.
    launches = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Subscript)
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "_rotary_tv_kernel"
    ]
    assert launches, f"no _rotary_tv_kernel launch found in {path}"
    for launch in launches:
        debug = [kw for kw in launch.keywords if kw.arg == "debug"]
        assert not debug, (
            "_rotary_tv_kernel must not be launched with debug=True: it "
            "re-enables the device asserts that trigger 507035."
        )


@pytest.mark.apply_rotary_pos_emb
def test_apply_rotary_pos_emb__ascend_tv_mixed_dtype_sequence():
    """Exercise the launch sequence that used to abort with 507035.

    The fault needed three things together: device asserts in the kernel, a
    run of fp16 cases followed by fp32, and sizeable device allocations in
    between (the reference computation). A single case, or one config repeated,
    never reproduced it. This walks a reduced version of that sequence and
    checks the TensorView path is really taken and numerically correct.
    """
    if flaggems_vllm.runtime.device.vendor_name != "ascend":
        pytest.skip("requires the Ascend backend")
    try:
        backend = importlib.import_module(
            "flaggems_vllm.runtime.backend._ascend.ops.rotary_embedding"
        )
        tv = importlib.import_module("flaggems_vllm.runtime.backend._ascend.tensorview")
    except ImportError:
        pytest.skip("Ascend TensorView modules are unavailable")
    if not tv.HAS_TENSORVIEW:
        pytest.skip("requires Ascend TensorView")
    if not getattr(torch, "npu", None) or not torch.npu.is_available():
        pytest.skip("requires an available NPU")
    if not tv.tensorview_available():
        pytest.skip("TensorView was disabled by an earlier compilation failure")

    device = flaggems_vllm.device
    taken = []
    original = backend._tensorview

    def record(*args, **kwargs):
        taken.append(True)
        return original(*args, **kwargs)

    backend._tensorview = record
    try:
        # fp16 first, then fp32: the abort always landed on the first fp32
        # launch after the fp16 ones.
        for dtype in (torch.float16, torch.float32):
            for head_dim, q_heads, k_heads in ((64, 8, 1), (128, 8, 8)):
                max_seq_len, batch_size, seq_len = 512, 4, 111
                q = torch.randn(
                    (batch_size, seq_len, q_heads, head_dim),
                    dtype=dtype,
                    device=device,
                )
                k = torch.randn(
                    (batch_size, seq_len, k_heads, head_dim),
                    dtype=dtype,
                    device=device,
                )
                position_ids = torch.randint(
                    0, max_seq_len, (batch_size, seq_len), device=device
                )
                cos, sin = _get_rope_cos_sin(
                    max_seq_len, head_dim, dtype, device=device
                )

                # Reference on device, as the parametrized test does: this is
                # the allocation churn the fault needed.
                q_ref, k_ref = _torch_apply_rotary_pos_emb(
                    q=utils.to_reference(q, True),
                    k=utils.to_reference(k, True),
                    cos=utils.to_reference(cos, True),
                    sin=utils.to_reference(sin, True),
                    position_ids=utils.to_reference(position_ids),
                    rotary_interleaved=False,
                )
                q_out, k_out = flaggems_vllm.apply_rotary_pos_emb(
                    q=q,
                    k=k,
                    cos=cos,
                    sin=sin,
                    position_ids=position_ids,
                    rotary_interleaved=False,
                )
                torch.npu.synchronize()
                utils.gems_assert_close(q_out, q_ref, dtype)
                utils.gems_assert_close(k_out, k_ref, dtype)
    finally:
        backend._tensorview = original

    assert taken, "the TensorView path was never taken; the sequence proves nothing"


@pytest.mark.apply_rotary_pos_emb
@pytest.mark.parametrize("tokens", [1, 8, 33, 256, 257, 2048])
@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
def test_apply_rotary_pos_emb_interleaved_views(tokens, index_dtype):
    device = flaggems_vllm.device
    dtype = torch.bfloat16
    q = torch.randn((tokens, 16, 192), device=device, dtype=dtype)[..., 128:]
    k = torch.randn((tokens, 1344), device=device, dtype=dtype)[:, -64:].unsqueeze(1)
    cache = torch.rand((257, 64), device=device, dtype=dtype)
    cos, sin = cache.chunk(2, dim=1)
    positions = torch.arange(tokens, device=device, dtype=index_dtype).flip(0) % 257
    before = q.clone(), k.clone()
    expected = _torch_apply_rotary_pos_emb(
        *(utils.to_reference(t, True) for t in (q, k, cos, sin)),
        utils.to_reference(positions),
        True,
    )
    actual = flaggems_vllm.apply_rotary_pos_emb(q, k, cos, sin, positions, True)
    for x, y, original, saved in zip(actual, expected, (q, k), before):
        assert x.shape == original.shape and x.dtype == dtype
        assert torch.equal(original, saved)
        utils.gems_assert_close(x, y, dtype)
