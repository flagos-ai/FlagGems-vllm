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

import inspect
import os
import sys
import types

import pytest

import flaggems_vllm
from flaggems_vllm.runtime.backend._ascend import (  # noqa: flaggems_vllm_dispatch
    auto_blockify,
)


def test_whitelist_is_sorted_and_unique():
    wl = auto_blockify.AUTO_BLOCKIFY_WHITELIST
    opt_out = auto_blockify.AUTO_BLOCKIFY_OPT_OUT_OPS
    assert len(wl) == 95
    assert len(opt_out) == 19
    assert list(wl) == sorted(set(wl))
    assert list(opt_out) == sorted(set(opt_out))
    assert set(wl).isdisjoint(opt_out)
    assert "fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert_v2" in wl
    for disabled_op in (
        "deep_gemm_fp8_o_proj",
        "marlin_gemm",
        "kv_rmsnorm_rope_cache",
        "fused_kimi_k3_mla_key_concat_ds_mla_insert",
        "fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_bf16_insert",
        "split_kv_compress_norm_rope_insert_sparse_attn_cutedsl",
    ):
        assert disabled_op in opt_out
        assert disabled_op not in wl
    assert "gate_sigmoid_mul" not in wl
    assert "hc_combine_norm" not in wl


def test_scope_sets_and_restores_when_unset(monkeypatch):
    monkeypatch.delenv("TRITON_ALL_BLOCKS_PARALLEL", raising=False)
    observed = []
    with auto_blockify.all_blocks_parallel_scope():
        observed.append(os.environ.get("TRITON_ALL_BLOCKS_PARALLEL"))
    assert observed == ["1"]
    assert "TRITON_ALL_BLOCKS_PARALLEL" not in os.environ


def test_scope_restores_on_exception(monkeypatch):
    monkeypatch.delenv("TRITON_ALL_BLOCKS_PARALLEL", raising=False)
    with pytest.raises(RuntimeError, match="boom"):
        with auto_blockify.all_blocks_parallel_scope():
            assert os.environ.get("TRITON_ALL_BLOCKS_PARALLEL") == "1"
            raise RuntimeError("boom")
    assert "TRITON_ALL_BLOCKS_PARALLEL" not in os.environ


@pytest.mark.parametrize("explicit_value", ["0", "1", "false"])
def test_scope_preserves_explicit_env(monkeypatch, explicit_value):
    monkeypatch.setenv("TRITON_ALL_BLOCKS_PARALLEL", explicit_value)
    with auto_blockify.all_blocks_parallel_scope():
        assert os.environ.get("TRITON_ALL_BLOCKS_PARALLEL") == explicit_value
    assert os.environ.get("TRITON_ALL_BLOCKS_PARALLEL") == explicit_value


def test_scope_nested_and_inner_override(monkeypatch):
    monkeypatch.delenv("TRITON_ALL_BLOCKS_PARALLEL", raising=False)
    with auto_blockify.all_blocks_parallel_scope():
        assert os.environ.get("TRITON_ALL_BLOCKS_PARALLEL") == "1"
        # Simulate an inner op temporarily disabling TRITON_ALL_BLOCKS_PARALLEL.
        os.environ["TRITON_ALL_BLOCKS_PARALLEL"] = "0"
        try:
            with auto_blockify.all_blocks_parallel_scope():
                # Nested whitelisted call must not stomp on the inner override.
                assert os.environ.get("TRITON_ALL_BLOCKS_PARALLEL") == "0"
        finally:
            os.environ["TRITON_ALL_BLOCKS_PARALLEL"] = "1"
        assert os.environ.get("TRITON_ALL_BLOCKS_PARALLEL") == "1"
    assert "TRITON_ALL_BLOCKS_PARALLEL" not in os.environ


def test_apply_whitelist_wraps_only_listed_ops_and_preserves_identity(monkeypatch):
    monkeypatch.delenv("TRITON_ALL_BLOCKS_PARALLEL", raising=False)
    fake_mod_name = "_test_fake_auto_blockify_mod"
    fake_mod = types.ModuleType(fake_mod_name)
    monkeypatch.setitem(sys.modules, fake_mod_name, fake_mod)

    seen = {}

    def whitelisted_op():
        seen["whitelisted"] = os.environ.get("TRITON_ALL_BLOCKS_PARALLEL")
        return "ok"

    def unscanned_op():
        seen["unscanned"] = os.environ.get("TRITON_ALL_BLOCKS_PARALLEL")
        return "untouched"

    whitelisted_op.__module__ = fake_mod_name
    unscanned_op.__module__ = fake_mod_name
    fake_mod.add_rms_norm = whitelisted_op
    fake_mod.add_rms_norm_alias = whitelisted_op
    fake_mod.unscanned_op = unscanned_op

    ns = {
        "add_rms_norm": whitelisted_op,
        "add_rms_norm_alias": whitelisted_op,
        "unscanned_op": unscanned_op,
    }
    monkeypatch.setattr(auto_blockify, "AUTO_BLOCKIFY_WHITELIST", ("add_rms_norm",))
    monkeypatch.setattr(auto_blockify, "AUTO_BLOCKIFY_SYMBOL_MAP", {})

    auto_blockify.apply_auto_blockify_whitelist(ns)
    # Second call must be idempotent.
    first_wrapped = ns["add_rms_norm"]
    auto_blockify.apply_auto_blockify_whitelist(ns)
    assert ns["add_rms_norm"] is first_wrapped

    # Identity and defining-module globals preserved across module, alias, and
    # top-level namespace.
    assert inspect.isfunction(ns["add_rms_norm"])
    assert ns["add_rms_norm"].__globals__ is whitelisted_op.__globals__
    assert ns["add_rms_norm"].__globals__ is not auto_blockify.__dict__
    assert ns["add_rms_norm"] is fake_mod.add_rms_norm
    assert ns["add_rms_norm_alias"] is ns["add_rms_norm"]
    assert fake_mod.add_rms_norm_alias is ns["add_rms_norm"]
    assert ns["unscanned_op"] is unscanned_op

    assert ns["add_rms_norm"]() == "ok"
    assert ns["unscanned_op"]() == "untouched"
    assert seen == {"whitelisted": "1", "unscanned": None}
    assert "TRITON_ALL_BLOCKS_PARALLEL" not in os.environ


@pytest.mark.skipif(
    flaggems_vllm.vendor_name != "ascend",
    reason="Ascend-only auto_blockify whitelist wiring",
)
def test_ascend_live_whitelist_wiring():
    for op_id in auto_blockify.AUTO_BLOCKIFY_WHITELIST:
        for sym in auto_blockify.AUTO_BLOCKIFY_SYMBOL_MAP.get(op_id, (op_id,)):
            fn = getattr(flaggems_vllm, sym, None)
            assert fn is not None, f"missing whitelisted symbol {sym} (from {op_id})"
            assert inspect.isfunction(fn), f"{sym} is not a Python function"
            assert getattr(
                fn, "_flaggems_auto_blockify_wrapped", False
            ), f"{sym} was not wrapped"
            assert (
                fn.__globals__ is fn.__wrapped__.__globals__
            ), f"{sym} did not preserve defining module __globals__"

    # Compat aliases and distinct FLA entry must also be wrapped.
    assert getattr(
        flaggems_vllm.ops_experts_impl, "_flaggems_auto_blockify_wrapped", False
    )
    assert getattr(
        flaggems_vllm.ops_recurrent_gated_delta_rule_fwd,
        "_flaggems_auto_blockify_wrapped",
        False,
    )
    assert getattr(
        flaggems_vllm.ops.FLA.fused_recurrent_kda,
        "_flaggems_auto_blockify_wrapped",
        False,
    )

    # Explicit opt-out ops must remain unwrapped during rollout so they avoid
    # per-call env-scoping host overhead while staying protected by kernel-level
    # enable_auto_blockify=False under global TRITON_ALL_BLOCKS_PARALLEL=1.
    for opt_out_op in auto_blockify.AUTO_BLOCKIFY_OPT_OUT_OPS:
        fn = getattr(flaggems_vllm, opt_out_op, None)
        assert fn is not None, f"missing opt-out symbol {opt_out_op}"
        assert not getattr(
            fn, "_flaggems_auto_blockify_wrapped", False
        ), f"opt-out op {opt_out_op} should not be wrapped"

    # Unscanned / deferred ops must remain unwrapped.
    for unscanned in (
        "fused_norm_rope",
        "hc_collapse",
        "gumbel_sample",
        "gate_sigmoid_mul",
        "hc_combine_norm",
    ):
        fn = getattr(flaggems_vllm, unscanned, None)
        if fn is not None:
            assert not getattr(
                fn, "_flaggems_auto_blockify_wrapped", False
            ), f"unscanned op {unscanned} should not be wrapped"

    # Function identity invariants relied upon by existing tests.
    from flaggems_vllm.runtime.backend import get_customized_ops
    from flaggems_vllm.runtime.backend._ascend.FLA.chunk_kda import (  # noqa: flaggems_vllm_dispatch
        chunk_kda as ascend_chunk_kda,
    )
    from flaggems_vllm.runtime.backend._ascend.ops.dsv41_o_proj import (  # noqa: flaggems_vllm_dispatch
        dsv41_o_proj as ascend_dsv41_o_proj,
    )

    vendor_ops = dict(get_customized_ops("ascend"))
    assert flaggems_vllm.cooperative_topk is vendor_ops["cooperative_topk"]
    assert flaggems_vllm.cooperative_topk is not flaggems_vllm.ops.cooperative_topk
    assert flaggems_vllm.dsv41_o_proj is ascend_dsv41_o_proj
    assert flaggems_vllm.chunk_kda is ascend_chunk_kda
    assert flaggems_vllm.ops.chunk_kda is ascend_chunk_kda
