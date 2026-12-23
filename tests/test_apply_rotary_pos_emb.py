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
from typing import Optional

import pytest
import torch

import flaggems_vllm

from . import accuracy_utils as utils
from . import conftest as cfg

random.seed(time.time() // 100)


# Copied from transformers.models.llama.modeling_llama.rotate_half
# https://github.com/huggingface/transformers/blob/main/src/transformers/models/llama/modeling_llama.py
def rotate_half(x):
    """Rotates half the hidden dims of the input."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


# Copied from transformers.models.cohere.modeling_cohere.rotate_half
# https://github.com/huggingface/transformers/blob/main/src/transformers/models/cohere/modeling_cohere.py
def rotate_interleave(x):
    """Rotates interleave the hidden dims of the input."""
    x1 = x[..., ::2]
    x2 = x[..., 1::2]
    return torch.stack((-x2, x1), dim=-1).flatten(-2)


def _torch_apply_rotary_pos_emb(
    q,
    k,
    cos,
    sin,
    position_ids: Optional[torch.Tensor] = None,
    rotary_interleaved: bool = False,
):
    q = q.float()
    k = k.float()
    if position_ids is None:
        cos = cos[None, : q.size(-3), None, :]
        sin = sin[None, : q.size(-3), None, :]
    else:
        cos = cos[position_ids].unsqueeze(-2)  # [bs, seq_len, 1, dim/2]
        sin = sin[position_ids].unsqueeze(-2)  # [bs, seq_len, 1, dim/2]
    if rotary_interleaved:
        cos = torch.repeat_interleave(cos, 2, dim=-1)  # [bs, seq_len, 1, dim]
        sin = torch.repeat_interleave(sin, 2, dim=-1)  # [bs, seq_len, 1, dim]
        rotate_fn = rotate_interleave
    else:
        cos = torch.cat([cos, cos], dim=-1)  # [bs, seq_len, 1, dim]
        sin = torch.cat([sin, sin], dim=-1)  # [bs, seq_len, 1, dim]
        rotate_fn = rotate_half

    q_embed = (q * cos) + (rotate_fn(q) * sin)
    k_embed = (k * cos) + (rotate_fn(k) * sin)

    return q_embed, k_embed


def _get_rope_cos_sin(max_seq_len, dim, dtype, base=10000, device=flaggems_vllm.device):
    inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float().to(device) / dim))
    t = torch.arange(max_seq_len, device=device, dtype=inv_freq.dtype)
    freqs = torch.outer(t, inv_freq)
    cos = freqs.cos().to(dtype)
    sin = freqs.sin().to(dtype)

    return cos, sin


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
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
def test_apply_rotary_pos_emb_inplace_batched_neox(dtype, index_dtype):
    device = flaggems_vllm.device
    # Reuse the launch configuration with fresh Q/K, positions and tables.
    for _ in range(2):
        q = torch.randn((4, 128, 8, 64), dtype=dtype, device=device)
        k = torch.randn((4, 128, 1, 64), dtype=dtype, device=device)
        cache = torch.randn((257, 64), dtype=dtype, device=device)
        cos, sin = cache.chunk(2, dim=-1)
        positions = torch.randint(0, 257, (4, 128), device=device, dtype=index_dtype)
        expected = _torch_apply_rotary_pos_emb(
            *(utils.to_reference(t, True) for t in (q, k, cos, sin)),
            utils.to_reference(positions),
        )
        actual = flaggems_vllm.apply_rotary_pos_emb(
            q, k, cos, sin, positions, inplace=True
        )
        for result, original, ref in zip(actual, (q, k), expected):
            assert result.data_ptr() == original.data_ptr()
            utils.gems_assert_close(original, ref, dtype)


@pytest.mark.apply_rotary_pos_emb
@pytest.mark.parametrize("tokens", [1, 8, 33, 256, 257, 2048])
@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("inplace", [False, True])
def test_apply_rotary_pos_emb_interleaved_views(tokens, index_dtype, inplace):
    device = flaggems_vllm.device
    dtype = torch.bfloat16
    q_proj = torch.randn((tokens, 16, 192), device=device, dtype=dtype)
    k_proj = torch.randn((tokens, 1344), device=device, dtype=dtype)
    q = q_proj[..., 128:]
    k = k_proj[:, -64:].unsqueeze(1)
    padding = q_proj[..., :128].clone(), k_proj[:, :-64].clone()
    cache = torch.rand((257, 64), device=device, dtype=dtype)
    cos, sin = cache.chunk(2, dim=1)
    positions = torch.arange(tokens, device=device, dtype=index_dtype).flip(0) % 257
    before = q.clone(), k.clone()
    expected = _torch_apply_rotary_pos_emb(
        *(utils.to_reference(t, True) for t in (q, k, cos, sin)),
        utils.to_reference(positions),
        True,
    )
    actual = flaggems_vllm.apply_rotary_pos_emb(
        q, k, cos, sin, positions, True, inplace=inplace
    )
    assert torch.equal(q_proj[..., :128], padding[0])
    assert torch.equal(k_proj[:, :-64], padding[1])
    for x, y, original, saved in zip(actual, expected, (q, k), before):
        assert x.shape == original.shape and x.dtype == dtype
        if inplace:
            assert x.data_ptr() == original.data_ptr()
            assert torch.equal(x, original)
        else:
            assert torch.equal(original, saved)
        utils.gems_assert_close(x, y, dtype)


@pytest.mark.apply_rotary_pos_emb
@pytest.mark.parametrize("tokens", [8, 257])
def test_apply_rotary_pos_emb_interleaved_replay(tokens):
    """Repeat both grids with fresh buffers, shifted views and changed strides."""
    device = flaggems_vllm.device
    dtype = torch.bfloat16
    for width, offset in ((192, 128), (192, 128), (192, 127), (96, 32)):
        proj = torch.randn((tokens, 16, width), device=device, dtype=dtype)
        q = proj[..., offset : offset + 64]
        k = torch.randn((tokens, 1, 64), device=device, dtype=dtype)
        table = torch.randn((257, 64), device=device, dtype=dtype)
        cos, sin = table.chunk(2, dim=-1)
        pos = torch.randint(0, 257, (tokens,), device=device)
        expected = _torch_apply_rotary_pos_emb(
            *(utils.to_reference(t, True) for t in (q, k, cos, sin)),
            utils.to_reference(pos),
            True,
        )
        saved = proj.clone()
        actual = flaggems_vllm.apply_rotary_pos_emb(q, k, cos, sin, pos, True, True)
        for out, original, ref in zip(actual, (q, k), expected):
            assert out.data_ptr() == original.data_ptr()
            utils.gems_assert_close(original, ref, dtype)
        assert torch.equal(proj[..., :offset], saved[..., :offset])
        if offset + 64 < width:
            assert torch.equal(proj[..., offset + 64 :], saved[..., offset + 64 :])


@pytest.mark.apply_rotary_pos_emb
def test_rope_baseline_shapes(monkeypatch):
    """Every benchmark row must resolve to exactly one collector row."""
    from pathlib import Path
    from types import SimpleNamespace

    from baseline import apply_rotary_pos_emb as rope
    from benchmark import test_apply_rotary_pos_emb as bench
    from benchmark.consts import lookup_base_record_ex

    shapes = {}
    for binding in rope.grid():
        key = str(rope.key_shape(binding))
        assert key not in shapes
        shapes[key] = {
            str(dtype): {"config": rope.config(binding, dtype)}
            for dtype in rope.dtypes_for(binding)
        }
    data = {rope.OP_NAME: {"shapes": shapes}}
    monkeypatch.setattr(rope, "native", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        bench.base, "Config", SimpleNamespace(bench_level=bench.consts.BenchLevel.CORE)
    )
    path = Path(bench.__file__).with_name("core_shapes.yaml")
    for cls in (bench.RopeBenchmark, bench.InterleavedViewsBenchmark):
        workload = cls()
        assert workload.torch_op is None
        workload.device = "meta"
        workload.set_shapes(path)
        for dtype in workload.dtypes:
            for args in workload.get_input_iter(dtype):
                positions, q, k, _, cache, is_neox = args
                record, reason = lookup_base_record_ex(
                    data, rope.OP_NAME, dtype, workload.record_shapes(*args)
                )
                assert reason is None
                inputs = record["config"]["inputs"]
                assert inputs["is_neox"]["scalar"] == is_neox
                assert positions.shape == q.shape[:-2] == k.shape[:-2]
                assert cache.shape[1] == q.shape[-1] == k.shape[-1] == 64
                if not is_neox:
                    assert dtype == torch.bfloat16
                    assert q.stride() == (3072, 192, 1)
                    assert k.stride(0) == 1344
                assert shapes[str(list(q.shape))].pop(str(dtype)) is record
    assert not any(shapes.values())


@pytest.mark.apply_rotary_pos_emb
@pytest.mark.parametrize("is_neox", [True, False])
def test_rope_benchmark_resets_views(monkeypatch, is_neox):
    from baseline import apply_rotary_pos_emb as rope
    from benchmark import test_apply_rotary_pos_emb as bench

    monkeypatch.setattr(rope, "native", lambda *args, **kwargs: None)
    workload = bench.RopeBenchmark() if is_neox else bench.InterleavedViewsBenchmark()
    workload.mode = bench.consts.BenchMode.KERNEL
    args, _ = rope.build_inputs(
        {"length": 8, "is_neox": is_neox}, torch.bfloat16, "cpu"
    )
    positions, q, k, _, cache, _ = args
    initial = q.clone(), k.clone()

    def mutate(query, key, cos, sin, ids, interleaved, inplace):
        assert query is q and key is k and ids is positions
        assert interleaved == (not is_neox) and inplace
        assert torch.equal(torch.cat((cos, sin), -1), cache)
        assert torch.equal(query, initial[0]) and torch.equal(key, initial[1])
        query.zero_()
        key.zero_()

    def sample(fn, device, reset):
        for _ in range(2):
            reset()
            fn()
        reset()
        return [1.0, 2.0]

    monkeypatch.setattr(bench, "event_samples", sample)
    workload.gems_op = mutate
    assert workload.get_latency(mutate, *args) == 1.5
    assert torch.equal(q, initial[0]) and torch.equal(k, initial[1])


@pytest.mark.apply_rotary_pos_emb
def test_rope_scaling_uses_compute_precision(monkeypatch):
    from types import SimpleNamespace

    from baseline import apply_rotary_pos_emb as rope
    from benchmark import test_apply_rotary_pos_emb as bench

    chip = {
        "vendor": "hygon",
        "chip": "BW1000",
        "measured": {"bandwidth_gbps": 0.5, "vector": {"fp32": 0.25, "fp16": 0.05}},
    }
    data = {"_scaling_factors": {"reference_chip": "H100", "chips": [chip]}}
    monkeypatch.setattr(bench.base, "Config", SimpleNamespace(base_data=data))
    monkeypatch.setattr(bench.base, "vendor_name", chip["vendor"])
    monkeypatch.setattr(bench.flaggems_vllm, "vendor_name", chip["vendor"])
    monkeypatch.setattr(rope, "native", lambda *args, **kwargs: None)
    workload = bench.RopeBenchmark()
    workload.mode = bench.consts.BenchMode.KERNEL
    factor = workload.get_baseline_scaling_factor
    assert factor({"bottle_neck_unit": "mem"}, torch.float16) == 0.5
    assert factor({"bottle_neck_unit": "cuda"}, torch.float16) == 0.25
    with pytest.raises(ValueError, match="scaling factor"):
        factor({}, torch.float16)
