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

device = flaggems_vllm.device
vendor_name = flaggems_vllm.vendor_name


# FP32 support reuses the MetaX direct kernel from #808. Unlike paged #759,
# this path accepts packed encoder inputs and preserves IEEE products.
def _metax_fp32_oracle(q, k, v, q_lens, k_lens, scale):
    q, k, v = [x.detach().cpu().double() for x in (q, k, v)]
    outputs, lses = [], []
    iq = ik = 0
    for nq, nk in zip(q_lens, k_lens):
        qi = q[iq : iq + nq].transpose(0, 1)
        ki, vi = [x[ik : ik + nk].transpose(0, 1) for x in (k, v)]
        groups = qi.shape[0] // ki.shape[0]
        ki, vi = [x.repeat_interleave(groups, dim=0) for x in (ki, vi)]
        if nk == 0:
            outputs.append(torch.zeros_like(qi).transpose(0, 1))
            lses.append(torch.full(qi.shape[:2], -torch.inf, dtype=torch.float64))
        else:
            out_chunks, lse_chunks = [], []
            for start in range(0, nq, 128):
                scores = qi[:, start : start + 128] @ ki.transpose(-1, -2) * scale
                out_chunks.append(scores.softmax(-1) @ vi)
                lse_chunks.append(scores.logsumexp(-1))
            outputs.append(
                torch.cat(out_chunks, dim=1).transpose(0, 1)
                if out_chunks
                else torch.empty_like(q[iq : iq + nq])
            )
            lses.append(
                torch.cat(lse_chunks, dim=1)
                if lse_chunks
                else torch.empty(q.shape[1], 0, dtype=torch.float64)
            )
        iq += nq
        ik += nk
    return torch.cat(outputs), torch.cat(lses, dim=1)


def _metax_fp32_inputs(q_lens, k_lens, heads, dim, layout, dtype=torch.float32):
    torch.manual_seed(1234)
    tensors = []
    for total, num_heads in (
        (sum(q_lens), heads[0]),
        (sum(k_lens), heads[1]),
        (sum(k_lens), heads[1]),
    ):
        if layout == "packed":
            x = torch.randn(total, 3, num_heads, dim, device=device, dtype=dtype)[:, 1]
        elif layout == "last_stride":
            x = torch.randn(total, num_heads, dim * 2, device=device, dtype=dtype)[
                :, :, ::2
            ]
        else:
            x = torch.randn(total, num_heads, dim, device=device, dtype=dtype)
        tensors.append(x)
    cuq = torch.tensor([0] + q_lens, dtype=torch.int32, device=device).cumsum(
        0, dtype=torch.int32
    )
    cuk = torch.tensor([0] + k_lens, dtype=torch.int32, device=device).cumsum(
        0, dtype=torch.int32
    )
    kwargs = dict(
        q=tensors[0],
        k=tensors[1],
        v=tensors[2],
        cu_seqlens_q=cuq,
        cu_seqlens_k=cuk,
        max_seqlen_q=max(q_lens),
        max_seqlen_k=max(k_lens),
        causal=False,
        return_softmax_lse=True,
    )
    return kwargs


@pytest.mark.flash_attn_varlen_func
@pytest.mark.skipif(vendor_name != "metax", reason="MetaX FP32 extension")
@pytest.mark.parametrize("dim", [16, 32, 64, 128, 256])
@pytest.mark.parametrize("heads", [(1, 1), (4, 2), (16, 16)])
@pytest.mark.parametrize("layout", ["dense", "packed", "last_stride"])
def test_metax_fp32_varlen_reference(dim, heads, layout):
    q_lens, k_lens = [1, 2, 15, 17, 53], [3, 2, 19, 13, 67]
    args = _metax_fp32_inputs(q_lens, k_lens, heads, dim, layout)
    out_storage = torch.full((sum(q_lens), 2, heads[0], dim), 12345.0, device=device)
    args["out"] = out_storage[:, 0]
    args["softmax_scale"] = 0.37
    out, lse = flaggems_vllm.flash_attn_varlen_func(**args)
    ref, ref_lse = _metax_fp32_oracle(
        args["q"], args["k"], args["v"], q_lens, k_lens, 0.37
    )
    assert out.data_ptr() == args["out"].data_ptr()
    torch.testing.assert_close(out.cpu().double(), ref, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(lse.cpu().double(), ref_lse, atol=2e-5, rtol=2e-5)
    assert (out_storage[:, 1] == 12345.0).all()


@pytest.mark.flash_attn_varlen_func
@pytest.mark.skipif(vendor_name != "metax", reason="MetaX FP32 extension")
@pytest.mark.parametrize(
    "q_lens,k_lens", [([0, 0], [0, 3]), ([0, 2, 5], [3, 0, 7]), ([1, 1], [2, 3])]
)
def test_metax_fp32_empty_and_single_query(q_lens, k_lens):
    args = _metax_fp32_inputs(q_lens, k_lens, (4, 2), 64, "dense")
    out, lse = flaggems_vllm.flash_attn_varlen_func(**args)
    ref, ref_lse = _metax_fp32_oracle(
        args["q"], args["k"], args["v"], q_lens, k_lens, 0.125
    )
    torch.testing.assert_close(out.cpu().double(), ref, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(lse.cpu().double(), ref_lse, atol=2e-5, rtol=2e-5)


@pytest.mark.flash_attn_varlen_func
@pytest.mark.skipif(vendor_name != "metax", reason="MetaX FP32 extension")
def test_metax_fp32_single_token_causal():
    q_lens, k_lens = [1, 1], [3, 17]
    args = _metax_fp32_inputs(q_lens, k_lens, (4, 2), 64, "dense")
    args["causal"] = True
    out, lse = flaggems_vllm.flash_attn_varlen_func(**args)
    ref, ref_lse = _metax_fp32_oracle(
        args["q"], args["k"], args["v"], q_lens, k_lens, 64**-0.5
    )
    torch.testing.assert_close(out.cpu().double(), ref, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(lse.cpu().double(), ref_lse, atol=2e-5, rtol=2e-5)
    slopes = torch.ones(4, dtype=torch.float32, device=device)
    with pytest.raises(NotImplementedError, match="ALiBi"):
        flaggems_vllm.flash_attn_varlen_func(**args, alibi_slopes=slopes)


@pytest.mark.flash_attn_varlen_func
@pytest.mark.skipif(vendor_name != "metax", reason="MetaX FP32 extension")
@pytest.mark.parametrize("length", [1024, 4096, 8192])
@pytest.mark.parametrize("layout", ["dense", "packed"])
def test_metax_fp32_long_encoder(length, layout):
    args = _metax_fp32_inputs([length, 2], [length, 2], (16, 16), 64, layout)
    out, lse = flaggems_vllm.flash_attn_varlen_func(**args)
    ref, ref_lse = _metax_fp32_oracle(
        args["q"], args["k"], args["v"], [length, 2], [length, 2], 0.125
    )
    torch.testing.assert_close(out.cpu().double(), ref, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(lse.cpu().double(), ref_lse, atol=2e-5, rtol=2e-5)


@pytest.mark.flash_attn_varlen_func
@pytest.mark.skipif(vendor_name != "metax", reason="MetaX FP32 extension regression")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("dim", [16, 32, 64, 128, 256])
def test_metax_fp32_half_regression(dtype, dim):
    args = _metax_fp32_inputs([1, 17, 53], [3, 19, 67], (4, 2), dim, "packed", dtype)
    out, lse = flaggems_vllm.flash_attn_varlen_func(**args)
    ref, ref_lse = _metax_fp32_oracle(
        args["q"], args["k"], args["v"], [1, 17, 53], [3, 19, 67], dim**-0.5
    )
    torch.testing.assert_close(out.cpu().double(), ref, atol=0.02, rtol=0.02)
    torch.testing.assert_close(lse.cpu().double(), ref_lse, atol=0.02, rtol=0.02)


@pytest.mark.flash_attn_varlen_func
@pytest.mark.skipif(vendor_name != "metax", reason="MetaX FP32 extension")
@pytest.mark.parametrize(
    "change",
    [
        dict(causal=True),
        dict(window_size=(4, 4)),
        dict(softcap=1.0),
        dict(num_splits=2),
        dict(dropout_p=0.1),
    ],
)
def test_metax_fp32_unsupported(change):
    args = _metax_fp32_inputs([2], [2], (1, 1), 64, "dense")
    args.update(change)
    with pytest.raises(NotImplementedError):
        flaggems_vllm.flash_attn_varlen_func(**args)


@pytest.mark.flash_attn_varlen_func
@pytest.mark.skipif(vendor_name != "metax", reason="MetaX FP32 extension")
def test_metax_fp32_no_alias_or_backward():
    args = _metax_fp32_inputs([2], [2], (1, 1), 64, "dense")
    args["out"] = args["q"]
    with pytest.raises(ValueError, match="alias"):
        flaggems_vllm.flash_attn_varlen_func(**args)
    del args["out"]
    args["q"].requires_grad_(True)
    with pytest.raises(NotImplementedError, match="forward-only"):
        flaggems_vllm.flash_attn_varlen_func(**args)


@pytest.mark.flash_attn_varlen_func
@pytest.mark.skipif(vendor_name != "metax", reason="MetaX FP32 resource coverage")
@pytest.mark.parametrize("dim", [128, 256])
@pytest.mark.parametrize("heads", [(1, 1), (16, 16)])
@pytest.mark.parametrize("length", [127, 257, 1024])
def test_metax_fp32_wide_launches(dim, heads, length):
    args = _metax_fp32_inputs([length], [length], heads, dim, "packed")
    out, lse = flaggems_vllm.flash_attn_varlen_func(**args)
    ref, ref_lse = _metax_fp32_oracle(
        args["q"], args["k"], args["v"], [length], [length], dim**-0.5
    )
    torch.testing.assert_close(out.cpu().double(), ref, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(lse.cpu().double(), ref_lse, atol=2e-5, rtol=2e-5)


@pytest.mark.flash_attn_varlen_func
@pytest.mark.skipif(vendor_name != "metax", reason="MetaX FP32 extension")
@pytest.mark.parametrize(
    "feature", ["alibi", "paged", "seqused", "out_layout", "dimension", "grad_stride"]
)
def test_metax_fp32_contract_rejections(feature):
    args = _metax_fp32_inputs([2], [2], (1, 1), 64, "dense")
    error = NotImplementedError
    if feature == "alibi":
        args["alibi_slopes"] = torch.ones(1, device=device)
    elif feature in ("paged", "seqused"):
        args["cu_seqlens_k"] = None
        args["seqused_k"] = torch.tensor([2], device=device, dtype=torch.int32)
        if feature == "paged":
            args["block_table"] = torch.zeros(1, 1, device=device, dtype=torch.int32)
            args["k"] = args["k"].unsqueeze(0)
            args["v"] = args["v"].unsqueeze(0)
    elif feature == "out_layout":
        args["out"] = torch.empty(1, 1, 64, device=device).expand(2, -1, -1)
        error = ValueError
    elif feature == "dimension":
        for key in ("q", "k", "v"):
            args[key] = args[key][:, :, :24]
    elif feature == "grad_stride":
        args = _metax_fp32_inputs([2], [2], (1, 1), 64, "last_stride")
        args["q"].requires_grad_(True)
    with pytest.raises(error):
        flaggems_vllm.flash_attn_varlen_func(**args)


@pytest.mark.flash_attn_varlen_func
@pytest.mark.skipif(vendor_name != "metax", reason="MetaX FP32 extension")
def test_metax_fp32_document_isolation():
    args = _metax_fp32_inputs([17, 53], [17, 53], (4, 2), 64, "packed")
    first, first_lse = flaggems_vllm.flash_attn_varlen_func(**args)
    args["k"][17:] += 3
    args["v"][17:] *= -7
    second, second_lse = flaggems_vllm.flash_attn_varlen_func(**args)
    torch.testing.assert_close(first[:17], second[:17], atol=0, rtol=0)
    torch.testing.assert_close(first_lse[:, :17], second_lse[:, :17], atol=0, rtol=0)
    assert not torch.equal(first[17:], second[17:])


# Only the routing tests below inspect the MetaX policy and launcher directly.
# Numerical checks exercise the public flash_attn_varlen_func entry point.
@pytest.mark.parametrize(
    "head_size,length,self_attention,expected",
    [
        (64, 127, True, "mha_block_128"),
        (64, 128, True, "mha_block_64"),
        (64, 129, True, "mha_block_64"),
        (64, 1024, True, "mha_block_64"),
        (64, 1025, True, "mha_fp32_encoder_long"),
        (64, 8192, True, "mha_fp32_encoder_long"),
        (64, 4096, False, "mha_block_128"),
        (32, 4096, True, "mha_block_128"),
        (128, 4096, True, "mha_block_128"),
        (256, 4096, True, "mha_block_128"),
    ],
)
def test_metax_fp32_context_policy(head_size, length, self_attention, expected):
    from flaggems_vllm.runtime.backend._metax.heuristics_config_utils import (  # noqa: flaggems_vllm_dispatch
        select_fp32_varlen_config,
    )

    assert (
        select_fp32_varlen_config(
            "mha_block_128",
            head_size=head_size,
            max_query_len=length,
            self_attention=self_attention,
        )
        == expected
    )


@pytest.mark.flash_attn_varlen_func
@pytest.mark.skipif(vendor_name != "metax", reason="MetaX FP32 context policy")
@pytest.mark.parametrize("lengths", [[127], [128], [129], [1024], [4096], [2, 17, 129]])
@pytest.mark.parametrize("heads", [1, 16])
def test_metax_fp32_selected_context_path(monkeypatch, lengths, heads):
    from flaggems_vllm.runtime.backend._metax.ops.flash_attention import (  # noqa: flaggems_vllm_dispatch
        direct,
    )

    seen = []
    original = direct.flash_varlen_fwd_kernel

    class RecordLaunch:
        def __getitem__(self, grid):
            def call(*args, **kwargs):
                args[3].fill_(float("nan"))
                args[5].fill_(float("nan"))
                result = original[grid](*args, **kwargs)
                seen.append(kwargs)
                return result

            return call

    monkeypatch.setattr(direct, "flash_varlen_fwd_kernel", RecordLaunch())
    args = _metax_fp32_inputs(lengths, lengths, (heads, heads), 64, "packed")
    args["cu_seqlens_k"] = args["cu_seqlens_q"]
    out, lse = flaggems_vllm.flash_attn_varlen_func(**args)
    ref, ref_lse = _metax_fp32_oracle(
        args["q"], args["k"], args["v"], lengths, lengths, 0.125
    )
    torch.testing.assert_close(out.cpu().double(), ref, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(lse.cpu().double(), ref_lse, atol=2e-5, rtol=2e-5)
    assert len(seen) == 1
    if max(lengths) >= 128:
        assert (
            seen[0]["BLOCK_M"],
            seen[0]["BLOCK_N"],
            seen[0]["num_warps"],
            seen[0]["num_stages"],
        ) == ((64, 16, 4, 2) if max(lengths) > 1024 and heads == 16 else (64, 32, 4, 1))


@pytest.mark.parametrize("default", ["mha_block_16", "mha_block_32", "mha_block_64"])
def test_metax_fp32_long_preserves_other_native_profiles(default):
    from flaggems_vllm.runtime.backend._metax.heuristics_config_utils import (  # noqa: flaggems_vllm_dispatch
        select_fp32_varlen_config,
    )

    assert (
        select_fp32_varlen_config(
            default, head_size=64, max_query_len=4096, self_attention=True
        )
        == default
    )


@pytest.mark.flash_attn_varlen_func
@pytest.mark.skipif(vendor_name != "metax", reason="MetaX launcher contract")
@pytest.mark.parametrize("total_q", [0, 2])
def test_metax_fp32_launcher_rejects_paged(monkeypatch, total_q):
    from types import SimpleNamespace

    from flaggems_vllm.runtime.backend._metax.ops.flash_attention import (  # noqa: flaggems_vllm_dispatch
        launcher,
    )

    params = SimpleNamespace(
        q_ptr=torch.empty(0, dtype=torch.float32),
        is_paged=True,
        total_q=total_q,
        seqlen_q=1,
        b=2,
        h=4,
        d=64,
    )
    monkeypatch.setattr(
        launcher, "launch_direct", lambda *a, **kw: pytest.fail("paged launch")
    )
    with pytest.raises(NotImplementedError, match="paged"):
        launcher.launch_attention(params)


@pytest.mark.skipif(vendor_name != "metax", reason="MetaX launcher contract")
@pytest.mark.parametrize("route", ["fp32", "fp32_empty", "contiguous", "single"])
def test_metax_fp32_merge_preserves_half_dispatch(monkeypatch, route):
    from types import SimpleNamespace

    from flaggems_vllm.runtime.backend._metax.ops.flash_attention import (  # noqa: flaggems_vllm_dispatch
        contiguous_splitkv,
        launcher,
        single_prefill,
    )

    seen = []
    result = object()
    dtype = torch.float32 if route.startswith("fp32") else torch.float16
    params = SimpleNamespace(
        q_ptr=torch.empty(0, dtype=dtype),
        is_paged=False,
        total_q=0 if route == "fp32_empty" else 2,
        seqlen_q=2,
        b=1,
        h=1,
        d=64,
    )

    def predicate(name, selected):
        def check(*args):
            seen.append(name)
            assert not route.startswith("fp32")
            return selected

        return check

    def launch(name):
        def call(actual, **kwargs):
            assert actual is params
            seen.append(name)
            if name != "direct":
                assert kwargs["fallback"] is launcher.launch_attention
            else:
                assert kwargs["is_paged"] is False
            return result

        return call

    monkeypatch.setattr(launcher, "launch_direct", launch("direct"))
    monkeypatch.setattr(
        contiguous_splitkv,
        "can_use_contiguous_splitkv",
        predicate("contiguous_gate", route == "contiguous"),
    )
    monkeypatch.setattr(
        contiguous_splitkv, "launch_contiguous_splitkv", launch("contiguous")
    )
    monkeypatch.setattr(
        single_prefill, "can_use_tp2_single_prefill", predicate("single_gate", True)
    )
    monkeypatch.setattr(single_prefill, "launch_tp2_single_prefill", launch("single"))
    actual = launcher.launch_attention(params)
    assert actual is (None if route == "fp32_empty" else result)
    assert (
        seen
        == {
            "fp32": ["direct"],
            "fp32_empty": [],
            "contiguous": ["contiguous_gate", "contiguous"],
            "single": ["contiguous_gate", "single_gate", "single"],
        }[route]
    )
