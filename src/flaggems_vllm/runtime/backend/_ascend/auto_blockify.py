# Copyright 2026 FlagOS Contributors
# Copyright 2026- Xcoresigma Technology Co., Ltd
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

"""Ascend transitional whitelist for ``TRITON_ALL_BLOCKS_PARALLEL``.

End-state goal: enable ``TRITON_ALL_BLOCKS_PARALLEL=1`` by default across
FlagGems-vllm on Ascend, while operators that regress or miscompile under
auto-blockify explicitly opt out via ``enable_auto_blockify=False``.

During rollout, only operators already scanned and audited are included in
:data:`AUTO_BLOCKIFY_WHITELIST`. Calling a whitelisted operator activates
``TRITON_ALL_BLOCKS_PARALLEL="1"`` within its dynamic scope (when the variable
is not already set in the environment), leaving unscanned operators and sibling
packages untouched. Once full operator coverage is reached, this module and its
hook in ``flaggems_vllm.__init__`` can be removed in one step in favor of
``os.environ.setdefault("TRITON_ALL_BLOCKS_PARALLEL", "1")`` on Ascend init.
"""

from __future__ import annotations

import functools
import inspect
import os
import sys
import threading
import types
from contextlib import contextmanager
from typing import Any, Callable, Dict, Tuple

_ENV_VAR = "TRITON_ALL_BLOCKS_PARALLEL"
_WRAPPED_ATTR = "_flaggems_auto_blockify_wrapped"

_SCOPE_LOCK = threading.Lock()
_SCOPE_DEPTH = 0
_SCOPE_OWNED = False

# Audited operators that explicitly opt out of auto-blockify at their
# Ascend kernel launch sites.
# They are NOT wrapped by the transitional env-scoping wrapper so hot paths do
# not pay per-call lock + libc setenv/unsetenv host overhead (~19-23 us on fast
# queues), while their kernel-level ``enable_auto_blockify=False`` keeps them
# protected when ``TRITON_ALL_BLOCKS_PARALLEL=1`` is set globally.
AUTO_BLOCKIFY_OPT_OUT_OPS: Tuple[str, ...] = (
    "chunk_gated_delta_rule_fwd",
    "deep_gemm_fp8_o_proj",
    "fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_bf16_insert",
    "fused_indexer_weight_scale",
    "fused_kda_gate",
    "fused_kimi_k3_mla_decode_q_concat_kv_cache_insert",
    "fused_kimi_k3_mla_key_concat_ds_mla_insert",
    "fused_kimi_k3_mla_key_concat_kv_cache_insert",
    "fused_qk_norm_rope",
    "kv_rmsnorm_rope_cache",
    "lightning_indexer",
    "marlin_gemm",
    "pack_seq_triton",
    "paged_kv_block_gather",
    "persistent_topk",
    "recompute_w_u_fwd",
    "split_kv_compress_norm_rope_insert_sparse_attn_cutedsl",
    "swiglu",
    "unpack_seq_triton",
)

# Scanned operators that should activate TRITON_ALL_BLOCKS_PARALLEL=1
# during the transitional whitelist rollout (95 ops total; excludes the 19
# kernel-level opt-out ops above;
AUTO_BLOCKIFY_WHITELIST: Tuple[str, ...] = (
    "add_rms_norm",
    "apply_bad_words",
    "apply_rotary_pos_emb",
    "apply_trace_tokens",
    "build_flashinfer_mixed_sparse_indices",
    "chunk_kda",
    "chunk_kda_fwd",
    "chunk_kda_fwd_with_cumulative_g",
    "chunk_kda_scaled_dot_kkt_fwd",
    "chunk_kda_with_fused_gate",
    "combine_topk_swa_indices",
    "compressor",
    "compute_global_topk_indices_and_lens",
    "compute_slot_mappings",
    "compute_topk_scores",
    "concat_and_cache_mla",
    "cooperative_topk",
    "cp_gather_indexer_k_quant_cache",
    "dequantize_and_gather_k_cache",
    "draft_watermarking_mask",
    "dsv41_o_proj",
    "flash_attn_varlen_func",
    "flash_attn_varlen_func_w8a8",
    "flash_mla",
    "fused_add_rms_norm",
    "fused_deepseek_v4_kv_rope_insert",
    "fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_fp8_insert",
    "fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert",
    "fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert_v2",
    "fused_experts_impl",
    "fused_kda_gate_beta",
    "fused_kda_gate_chunk_cumsum",
    "fused_kv_compress_norm_rope_insert_sparse_attn_cutedsl",
    "fused_mla_kv_concat",
    "fused_q",
    "fused_q_cutedsl",
    "fused_q_kv_rmsnorm",
    "fused_qk_rmsnorm_rope_gate",
    "fused_recurrent_gated_delta_rule",
    "fused_recurrent_gated_delta_rule_packed_decode",
    "fused_recurrent_kda",
    "fused_recurrent_kda_fwd",
    "fused_recurrent_kda_packed_decode",
    "fused_save_compress_norm",
    "fused_sigmoid_gating_delta_rule_update",
    "gather_conv_state",
    "gather_kda_state",
    "gather_sampler_output",
    "gemma_rms_norm",
    "group_list_cumsum",
    "grouped_topk",
    "hc_combine",
    "hc_gate_mix",
    "hc_silu",
    "indexer_epilogue",
    "indexer_gemm_score",
    "indexer_k_quant_and_cache",
    "kda_gate_cumsum_triton",
    "kda_recoverssm_verify",
    "kpool_state_compress",
    "mamba_mixer",
    "matmul_persistent",
    "mhc_post",
    "mhc_pre_broadcast",
    "minimax_qknorm_rope_cache",
    "moe_sum",
    "pad_indexer_heads",
    "paged_scatter_triton",
    "per_token_group_quant_fp8",
    "ple_conv",
    "qsa_compress_groups_with_ratio",
    "qsa_prepare",
    "qsa_select_paged_decode",
    "quant_lightning_indexer",
    "rejection_sample",
    "reshape_and_cache_flash",
    "scatter_conv_state",
    "scatter_kda_state",
    "silu_and_mul_quant",
    "silu_and_mul_quant_out",
    "silu_and_mul_with_clamp",
    "silu_and_mul_with_clamp_out",
    "skip_layer_norm",
    "sparse_attn_sharedkv",
    "sparse_flash_attention",
    "top_k_per_row_decode",
    "top_k_per_row_prefill",
    "top_k_top_p",
    "topk_softplus_sqrt",
    "triton_ihc_pre",
    "triton_reshape_and_cache_flash",
    "try_low_latency_gemm",
    "v2_apply_penalties",
    "v2_apply_temperature",
    "w8a8_block_matmul",
)

# Operator IDs in operators.yaml whose exported Python symbol has a different
# name at package level.
AUTO_BLOCKIFY_SYMBOL_MAP: Dict[str, Tuple[str, ...]] = {
    "fused_recurrent_gated_delta_rule": ("fused_recurrent_gated_delta_rule_fwd",),
}

# Re-export namespaces synchronized so identity assertions (e.g.
# ``flaggems_vllm.<op> is module.<op>``) and direct submodule imports see the
# exact same wrapped callable.
_REEXPORT_MODULE_NAMES: Tuple[str, ...] = (
    "flaggems_vllm.runtime.backend._ascend.ops",
    "flaggems_vllm.runtime.backend._ascend.a5.ops",
    "flaggems_vllm.runtime.backend._ascend.FLA",
    "flaggems_vllm.runtime.backend._ascend.a5.FLA",
    "flaggems_vllm.ops",
    "flaggems_vllm.ops.FLA",
    "flaggems_vllm.ops.mhc",
    "flaggems_vllm.ops.ihc",
    "flaggems_vllm.ops.qwen4",
)


def _enter_scope() -> None:
    global _SCOPE_DEPTH, _SCOPE_OWNED
    with _SCOPE_LOCK:
        if _SCOPE_DEPTH == 0:
            if _ENV_VAR not in os.environ:
                os.environ[_ENV_VAR] = "1"
                _SCOPE_OWNED = True
            else:
                _SCOPE_OWNED = False
        _SCOPE_DEPTH += 1


def _exit_scope() -> None:
    global _SCOPE_DEPTH, _SCOPE_OWNED
    with _SCOPE_LOCK:
        _SCOPE_DEPTH -= 1
        if _SCOPE_DEPTH == 0 and _SCOPE_OWNED:
            os.environ.pop(_ENV_VAR, None)
            _SCOPE_OWNED = False


@contextmanager
def all_blocks_parallel_scope():
    """Enable ``TRITON_ALL_BLOCKS_PARALLEL=1`` within this scope if unset.

    Explicit caller settings (``0`` or ``1``) are left untouched, and nested
    calls preserve any inner temporary override.
    """
    _enter_scope()
    try:
        yield
    finally:
        _exit_scope()


def _wrap_with_all_blocks_parallel(fn: Callable[..., Any]) -> Callable[..., Any]:
    if getattr(fn, _WRAPPED_ATTR, False):
        return fn

    enter_scope = _enter_scope
    exit_scope = _exit_scope

    def _auto_blockify_wrapper(*args: Any, **kwargs: Any) -> Any:
        enter_scope()
        try:
            return fn(*args, **kwargs)
        finally:
            exit_scope()

    # Bind the wrapper to ``fn.__globals__`` so callers inspecting
    # ``op.__globals__`` (e.g. test_per_token_group_quant_fp8) still see the
    # defining module's namespace.
    wrapped = types.FunctionType(
        _auto_blockify_wrapper.__code__,
        fn.__globals__,
        name=fn.__name__,
        closure=_auto_blockify_wrapper.__closure__,
    )
    functools.update_wrapper(wrapped, fn)
    setattr(wrapped, _WRAPPED_ATTR, True)
    return wrapped


def _rebind_namespace(
    namespace: Dict[str, Any], original: Callable[..., Any], wrapped: Callable[..., Any]
) -> None:
    for attr_name, value in list(namespace.items()):
        if value is original:
            namespace[attr_name] = wrapped


def apply_auto_blockify_whitelist(
    top_globals: Dict[str, Any]
) -> Dict[str, Callable[..., Any]]:
    """Wrap whitelisted Ascend operators in place to scope auto-blockify.

    Returns a mapping of resolved symbol names to their wrapped callables.
    """
    fla_module = sys.modules.get("flaggems_vllm.ops.FLA")
    # Collect unique original functions keyed by object id so aliases share
    # one wrapper object and are never double-wrapped.
    targets: Dict[int, Callable[..., Any]] = {}
    resolved: Dict[str, Callable[..., Any]] = {}

    for op_id in AUTO_BLOCKIFY_WHITELIST:
        symbol_names = AUTO_BLOCKIFY_SYMBOL_MAP.get(op_id, (op_id,))
        for name in symbol_names:
            fn = top_globals.get(name)
            if inspect.isfunction(fn):
                targets.setdefault(id(fn), fn)
            # Some FLA entries (notably fused_recurrent_kda) bind a distinct
            # Ascend function under flaggems_vllm.ops.FLA.<name> from top-level.
            if fla_module is not None:
                fla_fn = getattr(fla_module, name, None)
                if inspect.isfunction(fla_fn):
                    targets.setdefault(id(fla_fn), fla_fn)

    wrapped_by_id: Dict[int, Callable[..., Any]] = {}
    for fn_id, original in targets.items():
        wrapped = _wrap_with_all_blocks_parallel(original)
        wrapped_by_id[fn_id] = wrapped
        if wrapped is original:
            continue

        _rebind_namespace(top_globals, original, wrapped)

        defining_module = sys.modules.get(original.__module__)
        if defining_module is not None:
            _rebind_namespace(defining_module.__dict__, original, wrapped)

        for mod_name in _REEXPORT_MODULE_NAMES:
            mod = sys.modules.get(mod_name)
            if mod is not None:
                _rebind_namespace(mod.__dict__, original, wrapped)

    # Keep runtime.backend._state.customized_ops (and its module global alias)
    # synchronized in place so callers of get_customized_ops("ascend") observe
    # the exact same wrapped callables as top-level flaggems_vllm.<op>.
    backend_mod = sys.modules.get("flaggems_vllm.runtime.backend")
    if backend_mod is not None and wrapped_by_id:
        state = getattr(backend_mod, "_state", None)
        cached_ops = getattr(state, "customized_ops", None)
        if isinstance(cached_ops, list):
            cached_ops[:] = [
                (name, wrapped_by_id.get(id(fn), fn)) for name, fn in cached_ops
            ]

    for op_id in AUTO_BLOCKIFY_WHITELIST:
        for name in AUTO_BLOCKIFY_SYMBOL_MAP.get(op_id, (op_id,)):
            fn = top_globals.get(name)
            if inspect.isfunction(fn):
                resolved[name] = fn

    return resolved
