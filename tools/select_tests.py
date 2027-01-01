#!/usr/bin/env python3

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

"""Select pytest and benchmark targets for CI from changed files."""

from __future__ import annotations

import argparse
import json
import re
import shlex
import subprocess
from pathlib import Path

MODEL_SOURCE_ROOT = "src/flaggems_vllm/models/"

NON_TEST_PREFIXES = ("docs/",)

NON_TEST_FILES = {
    ".flake8",
    ".gitignore",
    ".pre-commit-config.yaml",
    "LICENSE",
    "README.md",
    "README_cn.md",
    "workflow.md",
}

ENV_SMOKE_TRIGGER_FILES = {
    ".github/actions/setup-flaggems/action.yml",
    ".github/backend-capabilities.json",
    ".github/backends.json",
    ".github/configs/ci-backends.yaml",
    ".github/workflows/backend-test.yaml",
    ".github/workflows/unittest.yaml",
    "benchmark/conftest.py",
    "src/flaggems_vllm/__init__.py",
    "src/flaggems_vllm/backends.yaml",
    "src/flaggems_vllm/ops/__init__.py",
    "pyproject.toml",
    "pytest.ini",
    "tests/conftest.py",
    "tools/check_backend_env.py",
    "tools/prepare-flaggems-ci-env.sh",
    "tools/run-multi-backend-tests.sh",
    "tools/run_ci_targets.py",
    "tools/select_backends.py",
    "tools/select_ci_backends.py",
    "tools/select_tests.py",
    "tools/install_flag_gems.sh",
    "tools/setup.sh",
    "tools/source_env_bash.sh",
}

ENV_SMOKE_TRIGGER_PREFIXES = (
    ".github/actions/",
    ".github/workflows/",
    "src/flaggems_vllm/runtime/",
)

# Environment checks are run by tools/check_backend_env.py. Keep this list for
# lightweight pytest smoke tests only after they have been validated on every
# backend; do not put capability-specific operators here.
ENV_SMOKE_TESTS: list[str] = []

FULL_TEST_TRIGGER_FILES = {
    "src/flaggems_vllm/config.py",
    "tests/accuracy_utils.py",
    "tests/conftest.py",
}

FULL_BENCHMARK_TRIGGER_FILES = {
    "benchmark/attri_util.py",
    "benchmark/base.py",
    "benchmark/conftest.py",
    "benchmark/consts.py",
    "benchmark/core_shapes.yaml",
    "benchmark/performance_utils.py",
}

THEAD_MEGAMHC_SOURCES = (
    "megamhc.py",
    "megamhc_kernel.py",
    "megamhc_post_async.py",
    "megamhc_tle.py",
)

MTHREADS_MEGAGATE_SOURCES = (
    "megagate.py",
    "_megagate_tle.py",
)

THEAD_MEGAPREATTENTION_SOURCES = (
    "megapreattention.py",
    "megapreattention_kernel.py",
    "_sailshmem/__init__.py",
    "_sailshmem/bootstrap.cpp",
    "_sailshmem/p2p.cu",
)


# Enflame implements both phases in one file. Other backends share helpers,
# and decode reuses the prefill test inputs and benchmark timer.
LIGHTNING_ATTENTION_SHARED_SOURCES = (
    "src/flaggems_vllm/runtime/backend/_ascend/ops/lightning_attention.py",
    "src/flaggems_vllm/runtime/backend/_enflame/ops/lightning_attention.py",
    "src/flaggems_vllm/runtime/backend/_nvidia/hopper/ops/lightning_attention.py",
    "src/flaggems_vllm/runtime/backend/_thead/ops/lightning_attention.py",
    "tests/test_lightning_attention.py",
    "benchmark/test_lightning_attention.py",
)

MARLIN_BACKEND_SOURCES = {
    vendor: f"src/flaggems_vllm/runtime/backend/_{vendor}/ops/fused_marlin_moe.py"
    for vendor in ("ascend", "hygon", "metax", "mthreads", "nvidia", "thead")
}


def marlin_source(path: str) -> str:
    # The kernels and packers are tested through their vendor's registered op.
    if (
        path.startswith("src/flaggems_vllm/runtime/backend/_")
        and "/ops/marlin_moe/" in path
    ):
        return path.split("/marlin_moe/", 1)[0] + "/fused_marlin_moe.py"
    return path


MARLIN_BENCHMARKS = {
    precision: f"benchmark/test_fused_marlin_moe_{precision}.py"
    for precision in ("w4a16_int4", "w4a16_mxfp4", "w8a16_int8", "w8a16_fp8")
}

# Some existing tests do not follow the source-stem naming convention.
EXPLICIT_SOURCE_TO_TESTS = {
    **{
        source: [
            "tests/test_lightning_attention.py",
            "tests/test_linear_decode_forward.py",
        ]
        for source in LIGHTNING_ATTENTION_SHARED_SOURCES
    },
    # The Ascend gate-beta override is covered by the shared KDA suite.
    "src/flaggems_vllm/runtime/backend/_ascend/FLA/fused_kda_gate_beta.py": [
        "tests/test_FLA/test_chunk_kda.py",
    ],
    "src/flaggems_vllm/runtime/backend/_ascend/ops/_dsv41_o_proj_prefill.py": [
        "tests/test_dsv41_o_proj.py",
    ],
    "src/flaggems_vllm/runtime/backend/_ascend/ops/deep_gemm_fp8_o_proj.py": [
        "tests/test_deep_gemm_fp8_o_proj.py",
        "tests/test_dsv41_o_proj.py",
    ],
    "src/flaggems_vllm/runtime/backend/_mthreads/ops/_dsv41_o_proj_prefill.py": [
        "tests/test_dsv41_o_proj.py",
    ],
    "src/flaggems_vllm/runtime/backend/_mthreads/ops/w8a8_block_fp8_bmm.py": [
        "tests/test_fp8_einsum.py",
        "tests/test_deep_gemm_fp8_o_proj.py",
        "tests/test_dsv41_o_proj.py",
    ],
    **{
        f"src/flaggems_vllm/runtime/backend/_mthreads/ops/{name}": [
            "tests/test_megagate_mthreads.py",
            "tests/test_megagate_mthreads_launches.py",
        ]
        for name in MTHREADS_MEGAGATE_SOURCES
    },
    **{
        f"src/flaggems_vllm/runtime/backend/_thead/ops/{name}": [
            "tests/test_megamhc.py"
        ]
        for name in THEAD_MEGAMHC_SOURCES
    },
    **{
        f"src/flaggems_vllm/runtime/backend/_thead/ops/{name}": [
            "tests/test_megapreattention.py"
        ]
        for name in THEAD_MEGAPREATTENTION_SOURCES
    },
    "src/flaggems_vllm/ops/rejection_sampler.py": [
        "tests/test_gather_draft_sampled.py",
        "tests/test_rejection_sampler.py",
    ],
    "src/flaggems_vllm/ops/flash_mla_sparse_fwd_w8a8_model1.py": [
        "tests/test_flash_mla_sparse_fwd_w8a8.py",
    ],
    "src/flaggems_vllm/ops/flash_mla_sparse_fwd_w8a8_model1_pair.py": [
        "tests/test_flash_mla_sparse_fwd_w8a8.py",
    ],
    "src/flaggems_vllm/ops/flash_mla_sparse_fwd_w8a8_v32.py": [
        "tests/test_flash_mla_sparse_fwd_w8a8.py",
    ],
    "src/flaggems_vllm/runtime/backend/_metax/ops/_flash_mla_dense_tle_kernels.py": [
        "tests/test_flash_mla_with_kvcache_w8a8.py",
    ],
    "src/flaggems_vllm/runtime/backend/_metax/ops/_flash_mla_int8_common.py": [
        "tests/test_flash_mla_sparse_fwd_w8a8.py",
        "tests/test_flash_mla_with_kvcache_w8a8.py",
    ],
    "src/flaggems_vllm/runtime/backend/_metax/ops/flash_mla_int8_tle_kernels.py": [
        "tests/test_flash_mla_sparse_fwd_w8a8.py",
        "tests/test_flash_mla_with_kvcache_w8a8.py",
    ],
    "src/flaggems_vllm/runtime/backend/_metax/ops/_flash_mla_sparse_tle_kernels.py": [
        "tests/test_flash_mla_sparse_fwd_w8a8.py",
    ],
    "src/flaggems_vllm/runtime/backend/_thead/ops/_flash_mla_dense_tle_kernels.py": [
        "tests/test_flash_mla_with_kvcache_w8a8.py",
    ],
    "src/flaggems_vllm/runtime/backend/_thead/ops/_flash_mla_w8a8_common.py": [
        "tests/test_flash_mla_sparse_fwd_w8a8.py",
        "tests/test_flash_mla_with_kvcache.py",
        "tests/test_flash_mla_with_kvcache_w8a8.py",
    ],
    "conftest.py": ["tests/test_fused_matmul_reduce_scatter.py"],
    "src/flaggems_vllm/testing/fused_matmul_reduce_scatter.py": [
        "tests/test_fused_matmul_reduce_scatter.py"
    ],
    "src/flaggems_vllm/runtime/symm_mem.py": [
        "tests/test_fused_matmul_reduce_scatter.py",
    ],
    **{
        f"src/flaggems_vllm/ops/{name}.py": [
            "tests/test_fused_matmul_reduce_scatter.py"
        ]
        for name in (
            "_fused_matmul_reduce_scatter_tle",
            "_fused_matmul_reduce_scatter_runtime",
        )
    },
    "src/flaggems_vllm/runtime/backend/_ascend/ops/gdn_w8a16_int8.py": [
        "tests/test_gdn_w8a16.py"
    ],
    "src/flaggems_vllm/runtime/backend/_thead/ops/gdn_w8a16_int8.py": [
        "tests/test_gdn_w8a16.py"
    ],
    # The Ascend pack/unpack overrides have both a shared test and an
    # Ascend-only one. matching_targets_for_stem returns on the exact match
    # (tests/test_pack_seq.py), so the _ascend file needs naming here or it
    # would never be selected.
    "src/flaggems_vllm/runtime/backend/_ascend/ops/pack_seq.py": [
        "tests/test_pack_seq.py",
        "tests/test_pack_seq_ascend.py",
    ],
    "src/flaggems_vllm/runtime/backend/_ascend/ops/unpack_seq.py": [
        "tests/test_unpack_seq.py",
        "tests/test_unpack_seq_ascend.py",
    ],
    # Both TV fast paths are gated and budgeted by this module.
    "src/flaggems_vllm/runtime/backend/_ascend/tensorview.py": [
        "tests/test_pack_seq_ascend.py",
        "tests/test_unpack_seq_ascend.py",
    ],
    "src/flaggems_vllm/ops/flash_mla.py": [
        "tests/test_flash_mla.py",
        "tests/test_flash_mla_with_kvcache_w8a8.py",
    ],
    "src/flaggems_vllm/ops/flash_mla_with_kvcache_common.py": [
        "tests/test_flash_mla_with_kvcache.py",
    ],
    "src/flaggems_vllm/ops/flash_mla_with_kvcache_model1.py": [
        "tests/test_flash_mla_with_kvcache.py",
    ],
    "src/flaggems_vllm/ops/flash_mla_with_kvcache_v32.py": [
        "tests/test_flash_mla_with_kvcache.py",
    ],
    "src/flaggems_vllm/runtime/backend/_hygon/ops/flash_mla_with_kvcache_model1.py": [
        "tests/test_flash_mla_with_kvcache.py",
    ],
    "src/flaggems_vllm/runtime/backend/_metax/ops/_flash_mla_fp8_common.py": [
        "tests/test_flash_mla_with_kvcache.py",
    ],
    "src/flaggems_vllm/runtime/backend/_metax/ops/flash_mla_fp8_model1.py": [
        "tests/test_flash_mla_with_kvcache.py",
    ],
    "src/flaggems_vllm/runtime/backend/_metax/ops/flash_mla_fp8_v32.py": [
        "tests/test_flash_mla_with_kvcache.py",
    ],
    "src/flaggems_vllm/runtime/backend/_mthreads/ops/_flash_mla_dense_tle.py": [
        "tests/test_flash_mla.py",
    ],
    "src/flaggems_vllm/runtime/backend/_mthreads/ops/_flash_mla_musa_common.py": [
        "tests/test_flash_mla_with_kvcache.py",
    ],
    "src/flaggems_vllm/runtime/backend/_mthreads/ops/_flash_mla_v32_fp8.py": [
        "tests/test_flash_mla_with_kvcache.py",
    ],
    "src/flaggems_vllm/runtime/backend/_thead/ops/flash_mla_with_kvcache_common.py": [
        "tests/test_flash_mla_with_kvcache.py",
    ],
    "src/flaggems_vllm/runtime/backend/_thead/ops/flash_mla_with_kvcache_model1.py": [
        "tests/test_flash_mla_with_kvcache.py",
    ],
    "src/flaggems_vllm/runtime/backend/_thead/ops/flash_mla_with_kvcache_v32.py": [
        "tests/test_flash_mla_with_kvcache.py",
    ],
    "src/flaggems_vllm/testing/megamoe_hygon_baseline.py": [
        "tests/test_megamoe.py",
    ],
    "src/flaggems_vllm/testing/megamoe_hygon_host.hip": [
        "tests/test_megamoe.py",
    ],
    "src/flaggems_vllm/runtime/backend/_hygon/mega/__init__.py": [
        "tests/test_megamoe.py",
    ],
    "src/flaggems_vllm/runtime/backend/_hygon/mega/megamoe/__init__.py": [
        "tests/test_megamoe.py",
    ],
    "src/flaggems_vllm/runtime/backend/_hygon/mega/megamoe/api.py": [
        "tests/test_megamoe.py",
    ],
    "src/flaggems_vllm/runtime/backend/_hygon/mega/megamoe/kernel.py": [
        "tests/test_megamoe.py",
    ],
    "src/flaggems_vllm/runtime/backend/_hygon/ops/megamoe.py": [
        "tests/test_megamoe.py",
    ],
    "src/flaggems_vllm/runtime/backend/_ascend/ops/marlin_raw_ops.cpp": [
        "tests/test_fused_marlin_moe.py",
    ],
    "src/flaggems_vllm/runtime/backend/_ascend/ops/attention.py": [
        "tests/test_flash_attn_varlen_func_w8a8_int8.py",
    ],
    "src/flaggems_vllm/runtime/backend/_ascend/ops/cube_raw_ops.cpp": [
        "tests/test_flash_mla_with_kvcache.py",
        "tests/test_flash_mla_with_kvcache_w8a8.py",
        "tests/test_flash_mla_sparse_fwd_w8a8.py",
    ],
    "src/flaggems_vllm/runtime/backend/_ascend/ops/cube_raw_ops.py": [
        "tests/test_flash_mla_with_kvcache.py",
        "tests/test_flash_mla_with_kvcache_w8a8.py",
        "tests/test_flash_mla_sparse_fwd_w8a8.py",
    ],
    "src/flaggems_vllm/runtime/backend/_ascend/ops/_flash_mla_kvcache_kernels.py": [
        "tests/test_flash_mla_with_kvcache.py",
    ],
    "src/flaggems_vllm/runtime/backend/_ascend/ops/mla_vec_raw_ops.cpp": [
        "tests/test_flash_mla_with_kvcache.py",
        "tests/test_flash_mla_with_kvcache_w8a8.py",
        "tests/test_flash_mla_sparse_fwd_w8a8.py",
    ],
    "src/flaggems_vllm/runtime/backend/_ascend/ops/flash_mla_with_kvcache_w8a8.py": [
        "tests/test_flash_mla_with_kvcache.py",
        "tests/test_flash_mla_with_kvcache_w8a8.py",
        "tests/test_flash_mla_sparse_fwd_w8a8.py",
    ],
    "src/flaggems_vllm/runtime/backend/_ascend/ops/flash_mla_sparse_fwd_w8a8.py": [
        "tests/test_flash_mla_sparse_fwd_w8a8.py",
    ],
    **{
        f"src/flaggems_vllm/runtime/backend/_ascend/ops/sparse_flash_attention/{name}.py": [
            "tests/test_sparse_flash_attention.py"
        ]
        for name in ("__init__", "common", "attention", "pipeline")
    },
    "src/flaggems_vllm/runtime/backend/_ascend/ops/mhc_post.py": [
        "tests/test_mhc_post.py",
    ],
    # The test does not follow the source-stem convention because the operator
    # is named after what it does (it clamps before the Sinkhorn rounds).
    "src/flaggems_vllm/runtime/backend/_ascend/ops/mhc_pre.py": [
        "tests/test_npu_mhc_pre_clamp_sinkhorn.py",
    ],
    "benchmark/test_bmm_w8a8.py": ["tests/test_bmm_w8a8.py"],
    "src/flaggems_vllm/runtime/backend/_thead/ops/bmm_w8a8_int8.py": [
        "tests/test_bmm_w8a8.py",
    ],
    **{
        f"src/flaggems_vllm/runtime/backend/_metax/ops/flash_attention/{name}.py": [
            "tests/test_flash_attn_varlen_func_w8a8_int8.py",
            "tests/test_flash_attn_varlen_func.py",
        ]
        for name in ("common", "direct", "launcher", "splitkv")
    },
    "src/flaggems_vllm/ops/qwen4/ple_conv.py": [
        "tests/test_ple_conv.py",
        "tests/test_ple_conv_upstream.py",
    ],
    "src/flaggems_vllm/ops/qwen4/grouped_gemma_rmsnorm.py": [
        "tests/test_grouped_gemma_rmsnorm.py",
        "tests/test_qwen4_self_kernels.py",
    ],
    "src/flaggems_vllm/ops/qwen4/hyperconnection.py": [
        "tests/test_hyperconnection.py",
        "tests/test_qwen4_self_kernels.py",
    ],
    "src/flaggems_vllm/ops/qwen4/qsa.py": [
        "tests/test_qwen4_self_kernels.py",
        "tests/test_qsa_attention.py",
    ],
    "src/flaggems_vllm/ops/qwen4/qsa_attention.py": ["tests/test_qsa_attention.py"],
    "src/flaggems_vllm/ops/qwen4/ple_fusion.py": ["tests/test_ple_fusion.py"],
    "src/flaggems_vllm/ops/kda_bounded.py": [
        "tests/test_kda_bounded.py",
        "tests/test_glm5_numerics.py",
    ],
    "src/flaggems_vllm/ops/kda64.py": ["tests/test_kda_bounded.py"],
    "src/flaggems_vllm/ops/causal_conv1d.py": [
        "tests/test_causal_conv1d.py",
        "tests/test_glm5_numerics.py",
    ],
    "src/flaggems_vllm/ops/data_movement.py": [
        "tests/test_data_movement.py",
        "tests/test_glm_state_rows.py",
    ],
    "src/flaggems_vllm/ops/kpool.py": [
        "tests/test_kpool.py",
        "tests/test_glm5_numerics.py",
    ],
    "src/flaggems_vllm/ops/fp8_fp4_mqa_logits.py": [
        "tests/test_fp8_fp4_mqa_logits.py",
        "tests/test_indexer_scale_contract.py",
    ],
    "src/flaggems_vllm/ops/mhc/mhc_pre.py": [
        "tests/test_mhc_ops.py",
        "tests/test_mhc_with_norm.py",
    ],
    "src/flaggems_vllm/runtime/backend/_metax/ops/hc_split_sinkhorn.py": [
        "tests/test_mhc_ops.py",
    ],
    "src/flaggems_vllm/ops/mhc/mhc_pre_broadcast.py": [
        "tests/test_mhc_pre_broadcast.py",
    ],
    "src/flaggems_vllm/ops/mhc/mhc_shifted_post_pre.py": [
        "tests/test_mhc_shifted_post_pre.py",
    ],
    "src/flaggems_vllm/runtime/backend/_metax/ops/mhc_shifted_post_pre.py": [
        "tests/test_mhc_shifted_post_pre.py",
    ],
    "src/flaggems_vllm/runtime/backend/_mthreads/ops/mhc_shifted_post_pre.py": [
        "tests/test_mhc_shifted_post_pre.py",
    ],
    "src/flaggems_vllm/runtime/backend/_hygon/mega/megamhc_shifted/_mhc_shared.py": [
        "tests/test_megamhc_shifted.py",
        "tests/test_mhc_shifted_post_pre.py",
    ],
    "src/flaggems_vllm/runtime/backend/_hygon/ops/mhc_shifted_post_pre.py": [
        "tests/test_mhc_shifted_post_pre.py",
    ],
    "src/flaggems_vllm/runtime/backend/_ascend/ops/mhc_shifted_post_pre.py": [
        "tests/test_mhc_shifted_post_pre.py",
    ],
    "src/flaggems_vllm/runtime/backend/_thead/ops/mhc_shifted_post_pre.py": [
        "tests/test_mhc_shifted_post_pre.py",
    ],
    "src/flaggems_vllm/ops/mhc_with_norm.py": [
        "tests/test_mhc_with_norm.py",
    ],
    "src/flaggems_vllm/ops/flashmla_sparse.py": [
        "tests/test_flash_mla_sparse_fwd.py",
        "tests/test_glm_state_rows.py",
    ],
    "src/flaggems_vllm/runtime/backend/_thead/ops/flashmla_sparse.py": [
        "tests/test_flash_mla_sparse_fwd.py",
        "tests/test_glm_state_rows.py",
    ],
    "src/flaggems_vllm/runtime/backend/_ascend/ops/int8_einsum.py": [
        "tests/test_int8_einsum.py",
    ],
    "src/flaggems_vllm/runtime/backend/_kunlunxin/ops/flashmla_sparse.py": [
        "tests/test_flash_mla_sparse_fwd.py",
        "tests/test_glm_state_rows.py",
    ],
    "src/flaggems_vllm/runtime/backend/_nvidia/hopper/ops/w8a8_block_fp8_bmm.py": [
        "tests/test_fp8_einsum.py",
    ],
    "src/flaggems_vllm/runtime/backend/_metax/ops/w8a8_block_int8_bmm.py": [
        "tests/test_int8_einsum.py",
    ],
    "src/flaggems_vllm/runtime/backend/_hygon/ops/flash_mla_dense_int8_kernels.py": [
        "tests/test_flash_mla_with_kvcache_w8a8.py",
    ],
    "src/flaggems_vllm/runtime/backend/_hygon/ops/flash_mla_sparse_fwd_w8a8_int8.py": [
        "tests/test_flash_mla_sparse_fwd_w8a8.py",
    ],
    "src/flaggems_vllm/runtime/backend/_hygon/ops/attention.py": [
        "tests/test_flash_attn_varlen_func_w8a8_int8.py",
    ],
    "src/flaggems_vllm/runtime/backend/_hygon/ops/flash_attention/tuning.py": [
        "tests/test_flash_attn_varlen_func.py",
        "tests/test_flash_attn_varlen_func_w8a8_int8.py",
    ],
    "src/flaggems_vllm/ops/attention.py": [
        "tests/test_flash_attn_varlen_func.py",
        "tests/test_flash_attn_varlen_func_w8a8_int8.py",
        "tests/test_scaled_dot_product_attention.py",
    ],
    "src/flaggems_vllm/runtime/backend/_hygon/ops/w8a8_block_int8_bmm.py": [
        "tests/test_int8_einsum.py",
    ],
    "src/flaggems_vllm/runtime/backend/_thead/ops/attention.py": [
        "tests/test_flash_attn_varlen_func_w8a8_int8.py",
    ],
    "src/flaggems_vllm/runtime/backend/_thead/ops/w8a8_block_int8_bmm.py": [
        "tests/test_int8_einsum.py",
        "tests/test_bmm_w8a8.py",
    ],
    "src/flaggems_vllm/ops/rotary_embedding.py": ["tests/test_apply_rotary_pos_emb.py"],
    "src/flaggems_vllm/ops/_memory_overlap.py": [
        "tests/test_fused_add_rms_norm.py",
        "tests/test_fused_experts_impl.py",
        "tests/test_minimax_numerical_modes.py",
        "tests/test_metax_numerical_dispatch.py",
    ],
    "src/flaggems_vllm/runtime/backend/_metax/ops/numerical_modes.py": [
        "tests/test_minimax_numerical_modes.py",
        "tests/test_metax_numerical_dispatch.py",
    ],
    "src/flaggems_vllm/ops/fused_add_rms_norm.py": [
        "tests/test_fused_add_rms_norm.py",
        "tests/test_minimax_numerical_modes.py",
    ],
    **{
        path: [
            "tests/test_metax_numerical_dispatch.py",
            "tests/test_fused_minimax_m3_qknorm_rope_kv_insert.py",
            "tests/test_minimax_numerical_modes.py",
        ]
        for path in (
            "src/flaggems_vllm/ops/fused_minimax_m3_qknorm_rope_kv_insert.py",
            "src/flaggems_vllm/runtime/backend/_metax/ops/fused_minimax_m3_qknorm_rope_kv_insert.py",
        )
    },
    "src/flaggems_vllm/ops/moe_sum.py": [
        "tests/test_metax_numerical_dispatch.py",
        "tests/test_moe_sum.py",
        "tests/test_minimax_numerical_modes.py",
    ],
    "src/flaggems_vllm/ops/fused_moe.py": [
        "tests/test_metax_numerical_dispatch.py",
        "tests/test_fused_experts_impl.py",
        "tests/test_minimax_numerical_modes.py",
    ],
    **{
        path: ["tests/test_fused_marlin_moe.py"]
        for path in MARLIN_BACKEND_SOURCES.values()
    },
    "src/flaggems_vllm/ops/fused_marlin_moe.py": ["tests/test_fused_marlin_moe.py"],
    "src/flaggems_vllm/ops/sparse_attention.py": ["tests/test_flash_attention.py"],
    "src/flaggems_vllm/ops/quant.py": ["tests/test_quant.py"],
    "src/flaggems_vllm/ops/FLA/chunk_delta_h.py": [
        "tests/test_FLA/test_chunk_gated_delta_rule.py",
    ],
    "src/flaggems_vllm/ops/FLA/chunk_fused_tail_vblock.py": [
        "tests/test_FLA/test_chunk_gated_delta_rule.py",
    ],
    "src/flaggems_vllm/ops/FLA/chunk_gated_delta_direct.py": [
        "tests/test_FLA/test_chunk_gated_delta_rule.py",
    ],
    "src/flaggems_vllm/ops/FLA/chunk_o.py": [
        "tests/test_FLA/test_chunk_gated_delta_rule.py",
    ],
    "src/flaggems_vllm/ops/FLA/fused_cumsum_kkt_solve_tril.py": [
        "tests/test_FLA/test_chunk_gated_delta_rule.py",
    ],
    "src/flaggems_vllm/ops/FLA/wy_fast.py": [
        "tests/test_FLA/test_chunk_gated_delta_rule.py",
    ],
    "src/flaggems_vllm/runtime/backend/_hygon/ops/fused_moe.py": [
        "tests/test_fused_experts_impl.py",
    ],
    "src/flaggems_vllm/runtime/backend/_mthreads/ops/fused_moe.py": [
        "tests/test_fused_experts_impl.py",
    ],
    "src/flaggems_vllm/runtime/backend/_hygon/ops/fused_q.py": [
        "tests/test_fused_q_hygon.py",
        "tests/test_fused_q_contract.py",
    ],
    "src/flaggems_vllm/runtime/backend/_metax/ops/fused_q.py": [
        "tests/test_fused_q_metax.py",
        "tests/test_fused_q_contract.py",
    ],
    "src/flaggems_vllm/runtime/backend/_mthreads/ops/fused_q.py": [
        "tests/test_fused_q_mthreads.py",
        "tests/test_fused_q_contract.py",
    ],
    "src/flaggems_vllm/runtime/backend/_mthreads/ops/moe_sum.py": [
        "tests/test_fused_experts_impl.py",
        "tests/test_moe_sum.py",
    ],
    "src/flaggems_vllm/runtime/backend/_metax/ops/fused_moe.py": [
        "tests/test_fused_experts_impl.py",
    ],
    "src/flaggems_vllm/runtime/backend/_thead/ops/fused_moe.py": [
        "tests/test_fused_experts_impl.py",
    ],
}

# Same for benchmarks: keep explicit entries only for non-standard names that cannot be inferred from the source stem.
EXPLICIT_SOURCE_TO_BENCHMARKS = {
    "tests/test_linear_decode_forward.py": ["benchmark/test_linear_decode_forward.py"],
    "src/flaggems_vllm/runtime/backend/_ascend/ops/_dsv41_o_proj_prefill.py": [
        "benchmark/test_dsv41_o_proj.py",
    ],
    "src/flaggems_vllm/runtime/backend/_ascend/ops/deep_gemm_fp8_o_proj.py": [
        "benchmark/test_deep_gemm_fp8_o_proj.py",
        "benchmark/test_dsv41_o_proj.py",
    ],
    "src/flaggems_vllm/runtime/backend/_metax/ops/hc_split_sinkhorn.py": [
        "benchmark/test_mhc.py",
    ],
    "src/flaggems_vllm/runtime/backend/_mthreads/ops/_dsv41_o_proj_prefill.py": [
        "benchmark/test_dsv41_o_proj.py",
    ],
    "src/flaggems_vllm/runtime/backend/_mthreads/ops/w8a8_block_fp8_bmm.py": [
        "benchmark/test_fp8_einsum.py",
        "benchmark/test_deep_gemm_fp8_o_proj.py",
        "benchmark/test_dsv41_o_proj.py",
    ],
    **{
        f"src/flaggems_vllm/runtime/backend/_mthreads/ops/{name}": [
            "benchmark/test_megagate.py"
        ]
        for name in MTHREADS_MEGAGATE_SOURCES
    },
    **{
        f"src/flaggems_vllm/runtime/backend/_thead/ops/{name}": [
            "benchmark/test_megamhc.py"
        ]
        for name in THEAD_MEGAMHC_SOURCES
    },
    **{
        f"src/flaggems_vllm/runtime/backend/_thead/ops/{name}": [
            "benchmark/test_megapreattention.py"
        ]
        for name in THEAD_MEGAPREATTENTION_SOURCES
    },
    "src/flaggems_vllm/ops/rejection_sampler.py": [
        "benchmark/test_gather_draft_sampled.py",
        "benchmark/test_rejection_sampler.py",
    ],
    "src/flaggems_vllm/ops/flash_mla_sparse_fwd_w8a8_model1.py": [
        "benchmark/test_flash_mla_sparse_fwd_w8a8.py",
    ],
    "src/flaggems_vllm/ops/flash_mla_sparse_fwd_w8a8_model1_pair.py": [
        "benchmark/test_flash_mla_sparse_fwd_w8a8.py",
    ],
    "src/flaggems_vllm/ops/flash_mla_sparse_fwd_w8a8_v32.py": [
        "benchmark/test_flash_mla_sparse_fwd_w8a8.py",
    ],
    "src/flaggems_vllm/runtime/backend/_metax/ops/_flash_mla_dense_tle_kernels.py": [
        "benchmark/test_flash_mla_with_kvcache_w8a8.py",
    ],
    "src/flaggems_vllm/runtime/backend/_metax/ops/_flash_mla_int8_common.py": [
        "benchmark/test_flash_mla_sparse_fwd_w8a8.py",
        "benchmark/test_flash_mla_with_kvcache_w8a8.py",
    ],
    "src/flaggems_vllm/runtime/backend/_metax/ops/flash_mla_int8_tle_kernels.py": [
        "benchmark/test_flash_mla_sparse_fwd_w8a8.py",
        "benchmark/test_flash_mla_with_kvcache_w8a8.py",
    ],
    "src/flaggems_vllm/runtime/backend/_metax/ops/_flash_mla_sparse_tle_kernels.py": [
        "benchmark/test_flash_mla_sparse_fwd_w8a8.py",
    ],
    "src/flaggems_vllm/runtime/backend/_thead/ops/_flash_mla_dense_tle_kernels.py": [
        "benchmark/test_flash_mla_with_kvcache_w8a8.py",
    ],
    "src/flaggems_vllm/runtime/backend/_thead/ops/_flash_mla_w8a8_common.py": [
        "benchmark/test_flash_mla_sparse_fwd_w8a8.py",
        "benchmark/test_flash_mla_with_kvcache.py",
        "benchmark/test_flash_mla_with_kvcache_w8a8.py",
    ],
    "conftest.py": ["benchmark/test_fused_matmul_reduce_scatter.py"],
    "src/flaggems_vllm/testing/fused_matmul_reduce_scatter.py": [
        "benchmark/test_fused_matmul_reduce_scatter.py"
    ],
    "src/flaggems_vllm/runtime/symm_mem.py": [
        "benchmark/test_fused_matmul_reduce_scatter.py"
    ],
    **{
        f"src/flaggems_vllm/ops/{name}.py": [
            "benchmark/test_fused_matmul_reduce_scatter.py"
        ]
        for name in (
            "_fused_matmul_reduce_scatter_tle",
            "_fused_matmul_reduce_scatter_runtime",
        )
    },
    "src/flaggems_vllm/runtime/backend/_ascend/ops/gdn_w8a16_int8.py": [
        "benchmark/test_gdn_w8a16.py"
    ],
    "src/flaggems_vllm/runtime/backend/_thead/ops/gdn_w8a16_int8.py": [
        "benchmark/test_gdn_w8a16.py"
    ],
    "src/flaggems_vllm/ops/flash_mla.py": [
        "benchmark/test_flash_mla.py",
        "benchmark/test_flash_mla_with_kvcache_w8a8.py",
    ],
    "src/flaggems_vllm/ops/flash_mla_with_kvcache_common.py": [
        "benchmark/test_flash_mla_with_kvcache.py",
    ],
    "src/flaggems_vllm/ops/flash_mla_with_kvcache_model1.py": [
        "benchmark/test_flash_mla_with_kvcache.py",
    ],
    "src/flaggems_vllm/ops/flash_mla_with_kvcache_v32.py": [
        "benchmark/test_flash_mla_with_kvcache.py",
    ],
    "src/flaggems_vllm/runtime/backend/_hygon/ops/flash_mla_with_kvcache_model1.py": [
        "benchmark/test_flash_mla_with_kvcache.py",
    ],
    "src/flaggems_vllm/runtime/backend/_metax/ops/_flash_mla_fp8_common.py": [
        "benchmark/test_flash_mla_with_kvcache.py",
    ],
    "src/flaggems_vllm/runtime/backend/_metax/ops/flash_mla_fp8_model1.py": [
        "benchmark/test_flash_mla_with_kvcache.py",
    ],
    "src/flaggems_vllm/runtime/backend/_metax/ops/flash_mla_fp8_v32.py": [
        "benchmark/test_flash_mla_with_kvcache.py",
    ],
    "src/flaggems_vllm/runtime/backend/_mthreads/ops/_flash_mla_dense_tle.py": [
        "benchmark/test_flash_mla.py",
    ],
    "src/flaggems_vllm/runtime/backend/_mthreads/ops/_flash_mla_musa_common.py": [
        "benchmark/test_flash_mla_with_kvcache.py",
    ],
    "src/flaggems_vllm/runtime/backend/_mthreads/ops/_flash_mla_v32_fp8.py": [
        "benchmark/test_flash_mla_with_kvcache.py",
    ],
    "src/flaggems_vllm/runtime/backend/_thead/ops/flash_mla_with_kvcache_common.py": [
        "benchmark/test_flash_mla_with_kvcache.py",
    ],
    "src/flaggems_vllm/runtime/backend/_thead/ops/flash_mla_with_kvcache_model1.py": [
        "benchmark/test_flash_mla_with_kvcache.py",
    ],
    "src/flaggems_vllm/runtime/backend/_thead/ops/flash_mla_with_kvcache_v32.py": [
        "benchmark/test_flash_mla_with_kvcache.py",
    ],
    "src/flaggems_vllm/testing/megamoe_hygon_baseline.py": [
        "benchmark/test_megamoe.py",
    ],
    "src/flaggems_vllm/testing/megamoe_hygon_host.hip": ["benchmark/test_megamoe.py"],
    "src/flaggems_vllm/runtime/backend/_hygon/mega/__init__.py": [
        "benchmark/test_megamoe.py",
    ],
    "src/flaggems_vllm/runtime/backend/_hygon/mega/megamoe/__init__.py": [
        "benchmark/test_megamoe.py",
    ],
    "src/flaggems_vllm/runtime/backend/_hygon/mega/megamoe/api.py": [
        "benchmark/test_megamoe.py",
    ],
    "src/flaggems_vllm/runtime/backend/_hygon/mega/megamoe/kernel.py": [
        "benchmark/test_megamoe.py",
    ],
    "src/flaggems_vllm/runtime/backend/_hygon/ops/megamoe.py": [
        "benchmark/test_megamoe.py",
    ],
    "src/flaggems_vllm/runtime/backend/_ascend/ops/marlin_raw_ops.cpp": [
        MARLIN_BENCHMARKS["w4a16_int4"],
        MARLIN_BENCHMARKS["w8a16_int8"],
    ],
    MARLIN_BACKEND_SOURCES["ascend"]: [
        MARLIN_BENCHMARKS["w4a16_int4"],
        MARLIN_BENCHMARKS["w8a16_int8"],
    ],
    "src/flaggems_vllm/runtime/backend/_ascend/ops/attention.py": [
        "benchmark/test_flash_attn_varlen_func_w8a8_int8.py",
    ],
    "src/flaggems_vllm/runtime/backend/_ascend/ops/cube_raw_ops.cpp": [
        "benchmark/test_flash_mla_with_kvcache.py",
        "benchmark/test_flash_mla_with_kvcache_w8a8.py",
        "benchmark/test_flash_mla_sparse_fwd_w8a8.py",
    ],
    "src/flaggems_vllm/runtime/backend/_ascend/ops/cube_raw_ops.py": [
        "benchmark/test_flash_mla_with_kvcache.py",
        "benchmark/test_flash_mla_with_kvcache_w8a8.py",
        "benchmark/test_flash_mla_sparse_fwd_w8a8.py",
    ],
    "src/flaggems_vllm/runtime/backend/_ascend/ops/_flash_mla_kvcache_kernels.py": [
        "benchmark/test_flash_mla_with_kvcache.py",
    ],
    "src/flaggems_vllm/runtime/backend/_ascend/ops/mla_vec_raw_ops.cpp": [
        "benchmark/test_flash_mla_with_kvcache.py",
        "benchmark/test_flash_mla_with_kvcache_w8a8.py",
        "benchmark/test_flash_mla_sparse_fwd_w8a8.py",
    ],
    "src/flaggems_vllm/runtime/backend/_ascend/ops/flash_mla_with_kvcache_w8a8.py": [
        "benchmark/test_flash_mla_with_kvcache.py",
        "benchmark/test_flash_mla_with_kvcache_w8a8.py",
        "benchmark/test_flash_mla_sparse_fwd_w8a8.py",
    ],
    "src/flaggems_vllm/runtime/backend/_ascend/ops/flash_mla_sparse_fwd_w8a8.py": [
        "benchmark/test_flash_mla_sparse_fwd_w8a8.py",
    ],
    **{
        f"src/flaggems_vllm/runtime/backend/_ascend/ops/sparse_flash_attention/{name}.py": [
            "benchmark/test_sparse_flash_attention.py"
        ]
        for name in ("__init__", "common", "attention", "pipeline")
    },
    "src/flaggems_vllm/runtime/backend/_thead/ops/bmm_w8a8_int8.py": [
        "benchmark/test_bmm_w8a8.py",
    ],
    **{
        f"src/flaggems_vllm/runtime/backend/_metax/ops/flash_attention/{name}.py": [
            "benchmark/test_flash_attn_varlen_func_w8a8_int8.py",
            "benchmark/test_flash_attn_varlen_func.py",
        ]
        for name in ("common", "direct", "launcher", "splitkv")
    },
    "src/flaggems_vllm/ops/qwen4/ple_conv.py": ["benchmark/test_ple_conv.py"],
    "src/flaggems_vllm/ops/qwen4/grouped_gemma_rmsnorm.py": [
        "benchmark/test_grouped_gemma_rmsnorm.py",
    ],
    "src/flaggems_vllm/ops/qwen4/hyperconnection.py": [
        "benchmark/test_hyperconnection.py",
        "benchmark/test_qwen4_self_kernels.py",
    ],
    "src/flaggems_vllm/ops/qwen4/qsa.py": [
        "benchmark/test_qwen4_self_kernels.py",
        "benchmark/test_qsa_attention.py",
    ],
    "src/flaggems_vllm/ops/qwen4/qsa_attention.py": ["benchmark/test_qsa_attention.py"],
    "src/flaggems_vllm/ops/qwen4/ple_fusion.py": ["benchmark/test_ple_fusion.py"],
    "src/flaggems_vllm/ops/kda_bounded.py": ["benchmark/test_kda_bounded_perf.py"],
    "src/flaggems_vllm/ops/kda64.py": ["benchmark/test_kda_bounded_perf.py"],
    "src/flaggems_vllm/ops/causal_conv1d.py": ["benchmark/test_glm5_ops_perf.py"],
    "src/flaggems_vllm/ops/data_movement.py": [
        "benchmark/test_glm5_ops_perf.py",
        "benchmark/test_glm5_cache_perf.py",
    ],
    "src/flaggems_vllm/ops/kpool.py": [
        "benchmark/test_glm5_ops_perf.py",
        "benchmark/test_glm5_cache_perf.py",
    ],
    "src/flaggems_vllm/ops/paged_mqa.py": ["benchmark/test_glm5_cache_perf.py"],
    "src/flaggems_vllm/ops/mhc_with_norm.py": ["benchmark/test_glm5_ops_perf.py"],
    "src/flaggems_vllm/ops/mhc/mhc_shifted_post_pre.py": [
        "benchmark/test_mhc_shifted_post_pre.py",
    ],
    "src/flaggems_vllm/runtime/backend/_metax/ops/mhc_shifted_post_pre.py": [
        "benchmark/test_mhc_shifted_post_pre.py",
    ],
    "src/flaggems_vllm/runtime/backend/_mthreads/ops/mhc_shifted_post_pre.py": [
        "benchmark/test_mhc_shifted_post_pre.py",
    ],
    "src/flaggems_vllm/runtime/backend/_hygon/mega/megamhc_shifted/_mhc_shared.py": [
        "benchmark/test_megamhc_shifted.py",
        "benchmark/test_mhc_shifted_post_pre.py",
    ],
    "src/flaggems_vllm/runtime/backend/_hygon/ops/mhc_shifted_post_pre.py": [
        "benchmark/test_mhc_shifted_post_pre.py",
    ],
    "src/flaggems_vllm/runtime/backend/_ascend/ops/mhc_shifted_post_pre.py": [
        "benchmark/test_mhc_shifted_post_pre.py",
    ],
    "src/flaggems_vllm/runtime/backend/_thead/ops/mhc_shifted_post_pre.py": [
        "benchmark/test_mhc_shifted_post_pre.py",
    ],
    "src/flaggems_vllm/runtime/backend/_ascend/ops/int8_einsum.py": [
        "benchmark/test_int8_einsum.py",
    ],
    "src/flaggems_vllm/runtime/backend/_nvidia/hopper/ops/w8a8_block_fp8_bmm.py": [
        "benchmark/test_fp8_einsum.py",
    ],
    "src/flaggems_vllm/runtime/backend/_metax/ops/w8a8_block_int8_bmm.py": [
        "benchmark/test_int8_einsum.py",
    ],
    "src/flaggems_vllm/ops/attention.py": [
        "benchmark/test_flash_attn_varlen_func.py",
        "benchmark/test_flash_attn_varlen_func_w8a8_int8.py",
    ],
    "src/flaggems_vllm/runtime/backend/_hygon/ops/flash_mla_dense_int8_kernels.py": [
        "benchmark/test_flash_mla_with_kvcache_w8a8.py",
    ],
    "src/flaggems_vllm/runtime/backend/_hygon/ops/flash_mla_sparse_fwd_w8a8_int8.py": [
        "benchmark/test_flash_mla_sparse_fwd_w8a8.py",
    ],
    "src/flaggems_vllm/runtime/backend/_hygon/ops/attention.py": [
        "benchmark/test_flash_attn_varlen_func_w8a8_int8.py",
    ],
    "src/flaggems_vllm/runtime/backend/_hygon/ops/flash_attention/tuning.py": [
        "benchmark/test_flash_attn_varlen_func.py",
        "benchmark/test_flash_attn_varlen_func_w8a8_int8.py",
    ],
    "src/flaggems_vllm/runtime/backend/_hygon/ops/w8a8_block_int8_bmm.py": [
        "benchmark/test_int8_einsum.py",
    ],
    "src/flaggems_vllm/runtime/backend/_thead/ops/attention.py": [
        "benchmark/test_flash_attn_varlen_func_w8a8_int8.py",
    ],
    "src/flaggems_vllm/runtime/backend/_thead/ops/w8a8_block_int8_bmm.py": [
        "benchmark/test_int8_einsum.py",
        "benchmark/test_bmm_w8a8.py",
    ],
    "src/flaggems_vllm/ops/rotary_embedding.py": [
        "benchmark/test_apply_rotary_pos_emb.py"
    ],
    "src/flaggems_vllm/ops/flashmla_sparse.py": [
        "benchmark/test_flash_mla_sparse_fwd.py"
    ],
    "src/flaggems_vllm/runtime/backend/_thead/ops/flashmla_sparse.py": [
        "benchmark/test_flash_mla_sparse_fwd.py"
    ],
    "src/flaggems_vllm/ops/fused_moe.py": [
        "benchmark/test_fused_moe.py",
        "benchmark/test_fused_moe_fp8.py",
        "benchmark/test_fused_moe_fp8_blockwise.py",
        "benchmark/test_fused_moe_int4_w4a16.py",
        "benchmark/test_fused_moe_int8.py",
        "benchmark/test_fused_moe_int8_w8a16.py",
        "benchmark/test_fused_moe_w8a16.py",
    ],
    **{
        path: list(MARLIN_BENCHMARKS.values())
        for path in (
            MARLIN_BACKEND_SOURCES["hygon"],
            MARLIN_BACKEND_SOURCES["thead"],
        )
    },
    "src/flaggems_vllm/ops/fused_marlin_moe.py": list(MARLIN_BENCHMARKS.values()),
    "src/flaggems_vllm/ops/sparse_attention.py": [
        "benchmark/test_sparse_attention.py",
    ],
    "src/flaggems_vllm/ops/moe_align_block_size.py": [
        "benchmark/test_moe_align_block_size_triton.py",
    ],
    "src/flaggems_vllm/ops/FLA/chunk_delta_h.py": [
        "benchmark/test_FLA/test_chunk_gated_delta_rule_perf.py",
    ],
    "src/flaggems_vllm/ops/FLA/chunk_fused_tail_vblock.py": [
        "benchmark/test_FLA/test_chunk_gated_delta_rule_perf.py",
    ],
    "src/flaggems_vllm/ops/FLA/chunk_gated_delta_direct.py": [
        "benchmark/test_FLA/test_chunk_gated_delta_rule_perf.py",
    ],
    "src/flaggems_vllm/ops/FLA/chunk_o.py": [
        "benchmark/test_FLA/test_chunk_gated_delta_rule_perf.py",
    ],
    "src/flaggems_vllm/ops/FLA/fused_cumsum_kkt_solve_tril.py": [
        "benchmark/test_FLA/test_chunk_gated_delta_rule_perf.py",
    ],
    "src/flaggems_vllm/ops/FLA/wy_fast.py": [
        "benchmark/test_FLA/test_chunk_gated_delta_rule_perf.py",
    ],
    "src/flaggems_vllm/runtime/backend/_hygon/ops/fused_moe.py": [
        "benchmark/test_fused_moe.py",
    ],
    "src/flaggems_vllm/runtime/backend/_mthreads/ops/fused_moe.py": [
        "benchmark/test_fused_moe.py",
    ],
    "src/flaggems_vllm/runtime/backend/_hygon/ops/fused_q.py": [
        "benchmark/test_fused_q.py",
    ],
    "src/flaggems_vllm/runtime/backend/_metax/ops/fused_q.py": [
        "benchmark/test_fused_q.py",
    ],
    "src/flaggems_vllm/runtime/backend/_mthreads/ops/fused_q.py": [
        "benchmark/test_fused_q.py",
    ],
    "src/flaggems_vllm/runtime/backend/_mthreads/ops/moe_sum.py": [
        "benchmark/test_fused_moe.py",
        "benchmark/test_moe_sum.py",
    ],
    "src/flaggems_vllm/runtime/backend/_metax/ops/fused_moe.py": [
        "benchmark/test_fused_moe.py",
    ],
    **{
        path: [
            MARLIN_BENCHMARKS["w4a16_int4"],
            MARLIN_BENCHMARKS["w8a16_fp8"],
        ]
        for path in (
            MARLIN_BACKEND_SOURCES["metax"],
            MARLIN_BACKEND_SOURCES["mthreads"],
        )
    },
    MARLIN_BACKEND_SOURCES["nvidia"]: [
        MARLIN_BENCHMARKS["w4a16_int4"],
        MARLIN_BENCHMARKS["w4a16_mxfp4"],
        MARLIN_BENCHMARKS["w8a16_fp8"],
    ],
    "src/flaggems_vllm/runtime/backend/_thead/ops/fused_moe.py": [
        "benchmark/test_fused_moe.py",
    ],
}

# Map Ascend Cube raw-op sources to int8_einsum CI targets.
for extension in ("cpp", "py"):
    cube_source = (
        f"src/flaggems_vllm/runtime/backend/_ascend/ops/cube_raw_ops.{extension}"
    )
    EXPLICIT_SOURCE_TO_TESTS.setdefault(cube_source, []).append(
        "tests/test_int8_einsum.py"
    )
    EXPLICIT_SOURCE_TO_BENCHMARKS.setdefault(cube_source, []).append(
        "benchmark/test_int8_einsum.py"
    )


def normalize_path(path: str) -> str:
    return path.replace("\\", "/")


def existing_tests(repo_root: Path) -> list[str]:
    repo_root = repo_root.resolve()
    return sorted(
        path.relative_to(repo_root).as_posix()
        for path in (repo_root / "tests").rglob("test_*.py")
        if path.is_file()
    )


def existing_benchmarks(repo_root: Path) -> list[str]:
    repo_root = repo_root.resolve()
    return sorted(
        path.relative_to(repo_root).as_posix()
        for path in (repo_root / "benchmark").rglob("test_*.py")
        if path.is_file()
    )


def add_target(targets: set[str], target: str, existing_targets: set[str]) -> None:
    normalized = normalize_path(target)
    if normalized in existing_targets:
        targets.add(normalized)


def source_name_variants(stem: str) -> list[str]:
    variants = [
        stem,
        stem.replace("layernorm", "layer_norm"),
        stem.replace("weightnorm", "weight_norm"),
    ]
    return list(dict.fromkeys(variants))


def _in_target_scope(target: str, root: str) -> bool:
    # A legacy op and a model op may share a filename. Model targets require
    # an explicit model scope, including when resolving tuning keys.
    return target.startswith(f"{root}/") and not target.startswith(
        f"{root}/test_models/"
    )


def matching_targets_for_stem(stem: str, targets: set[str], root: str) -> list[str]:
    variants = set(source_name_variants(stem))
    exact_matches: list[str] = []
    prefix_matches: list[str] = []

    for target in targets:
        if not _in_target_scope(target, root):
            continue

        target_stem = Path(target).stem
        if not target_stem.startswith("test_"):
            continue

        target_name = target_stem.removeprefix("test_")
        if target_name in variants:
            exact_matches.append(target)
        elif any(target_name.startswith(f"{variant}_") for variant in variants):
            prefix_matches.append(target)

    if exact_matches:
        return sorted(set(exact_matches))

    return sorted(set(prefix_matches))


HCU_MHC_SHIFTED_DIRS = (
    "src/flaggems_vllm/runtime/backend/_hygon/mega/megamhc_shifted/",
    "cpp/csrc/hcu/mega/megamhc_shifted/",
)


HCU_MEGAMOE_DIRS = (
    "src/flaggems_vllm/runtime/backend/_hygon/mega/megamoe/",
    "cpp/csrc/hcu/mega/megamoe/",
)


MEGAGATE_SOURCE_DIRS = (
    "src/flaggems_vllm/runtime/backend/_nvidia/hopper/mega/megagate/",
    "src/flaggems_vllm/runtime/backend/_metax/mega/megagate/",
)


def _model_targets(path: str, targets: set[str], root: str) -> list[str]:
    """Match common and vendor ops within one model, regardless of backend."""
    if not path.endswith(".py"):
        return []
    model, _, relative = path.removeprefix(MODEL_SOURCE_ROOT).partition("/")
    scope = f"{root}/test_models"
    if relative and model != "common":
        scope = f"{scope}/{model}"
        if "/ops/" in relative and not relative.endswith("/__init__.py"):
            matches = matching_targets_for_stem(Path(path).stem, targets, scope)
            if matches:
                return matches

    # Exports and helpers can affect the entire model. Code shared across
    # models can affect every model, even when its filename matches one op.
    return sorted(target for target in targets if target.startswith(f"{scope}/"))


def tests_for_source(path: str, tests: set[str]) -> list[str]:
    path = marlin_source(path)
    if path.startswith("src/flaggems_vllm/runtime/backend/_hygon/mega/megagate/"):
        target = "tests/test_megagate.py"
        return [target] if target in tests else []

    if path in EXPLICIT_SOURCE_TO_TESTS:
        return [test for test in EXPLICIT_SOURCE_TO_TESTS[path] if test in tests]

    if path.startswith("src/flaggems_vllm/runtime/backend/_ascend/ops/mega_mla/"):
        test = "tests/test_mega_mla.py"
        return [test] if test in tests else []

    if path.startswith(MEGAGATE_SOURCE_DIRS):
        return ["tests/test_megagate.py"] if "tests/test_megagate.py" in tests else []

    if path.startswith(
        ("src/flaggems_vllm/ops/mhc/", "src/flaggems_vllm/deprecated/mhc/")
    ) or (
        path.startswith("src/flaggems_vllm/runtime/backend/_")
        and ("/ops/mhc/" in path or "/deprecated/mhc/" in path)
    ):
        return ["tests/test_mhc_ops.py"] if "tests/test_mhc_ops.py" in tests else []

    if path.startswith(HCU_MHC_SHIFTED_DIRS):
        return (
            ["tests/test_megamhc_shifted.py"]
            if "tests/test_megamhc_shifted.py" in tests
            else []
        )

    if path.startswith(HCU_MEGAMOE_DIRS):
        return ["tests/test_megamoe.py"] if "tests/test_megamoe.py" in tests else []

    if path.startswith(
        "src/flaggems_vllm/runtime/backend/_nvidia/hopper/mega/megamhc/"
    ):
        return ["tests/test_megamhc.py"] if "tests/test_megamhc.py" in tests else []

    if path.startswith(MODEL_SOURCE_ROOT):
        return _model_targets(path, tests, "tests")

    is_shared_operator = path.startswith(
        ("src/flaggems_vllm/ops/", "src/flaggems_vllm/deprecated/")
    )
    is_backend_operator = path.startswith("src/flaggems_vllm/runtime/backend/_") and (
        "/ops/" in path or "/deprecated/" in path or "/FLA/" in path
    )
    if not (is_shared_operator or is_backend_operator) or not path.endswith(".py"):
        return []

    stem = Path(path).stem
    return matching_targets_for_stem(stem, tests, "tests")


def benchmarks_for_source(path: str, benchmarks: set[str]) -> list[str]:
    path = marlin_source(path)
    if path.startswith("src/flaggems_vllm/runtime/backend/_hygon/mega/megagate/"):
        target = "benchmark/test_megagate.py"
        return [target] if target in benchmarks else []

    # Keep this dependency one-way. tests_for_benchmark reverses explicit mappings.
    if path in LIGHTNING_ATTENTION_SHARED_SOURCES:
        return [
            target
            for target in (
                "benchmark/test_lightning_attention.py",
                "benchmark/test_linear_decode_forward.py",
            )
            if target in benchmarks
        ]
    if path in EXPLICIT_SOURCE_TO_BENCHMARKS:
        return [
            benchmark
            for benchmark in EXPLICIT_SOURCE_TO_BENCHMARKS[path]
            if benchmark in benchmarks
        ]

    if path.startswith(MEGAGATE_SOURCE_DIRS):
        return (
            ["benchmark/test_megagate.py"]
            if "benchmark/test_megagate.py" in benchmarks
            else []
        )

    if path.startswith("src/flaggems_vllm/ops/DSA/"):
        return []

    if path.startswith("src/flaggems_vllm/runtime/backend/_ascend/ops/mega_mla/"):
        benchmark = "benchmark/test_mega_mla.py"
        return [benchmark] if benchmark in benchmarks else []
    if path.startswith(
        ("src/flaggems_vllm/ops/mhc/", "src/flaggems_vllm/deprecated/mhc/")
    ) or (
        path.startswith("src/flaggems_vllm/runtime/backend/_")
        and ("/ops/mhc/" in path or "/deprecated/mhc/" in path)
    ):
        return (
            ["benchmark/test_mhc.py"] if "benchmark/test_mhc.py" in benchmarks else []
        )

    if path.startswith(HCU_MHC_SHIFTED_DIRS):
        return (
            ["benchmark/test_megamhc_shifted.py"]
            if "benchmark/test_megamhc_shifted.py" in benchmarks
            else []
        )

    if path.startswith(HCU_MEGAMOE_DIRS):
        return (
            ["benchmark/test_megamoe.py"]
            if "benchmark/test_megamoe.py" in benchmarks
            else []
        )

    if path.startswith(
        "src/flaggems_vllm/runtime/backend/_nvidia/hopper/mega/megamhc/"
    ):
        return (
            ["benchmark/test_megamhc.py"]
            if "benchmark/test_megamhc.py" in benchmarks
            else []
        )

    if path.startswith(MODEL_SOURCE_ROOT):
        return _model_targets(path, benchmarks, "benchmark")

    is_shared_operator = path.startswith(
        ("src/flaggems_vllm/ops/", "src/flaggems_vllm/deprecated/")
    )
    is_backend_operator = path.startswith("src/flaggems_vllm/runtime/backend/_") and (
        "/ops/" in path or "/deprecated/" in path or "/FLA/" in path
    )
    if not (is_shared_operator or is_backend_operator) or not path.endswith(".py"):
        return []

    stem = Path(path).stem
    return matching_targets_for_stem(stem, benchmarks, "benchmark")


def tests_for_benchmark(path: str, tests: set[str]) -> list[str]:
    stem = Path(path).stem.removeprefix("test_")
    root = "tests"
    if path.startswith("benchmark/test_models/"):
        root = f"tests/test_models/{path.split('/')[2]}"
    targets = set(matching_targets_for_stem(stem, tests, root))
    # Reuse existing dependencies when benchmark and functional names differ.
    for source, benchmarks in EXPLICIT_SOURCE_TO_BENCHMARKS.items():
        if path in benchmarks:
            targets.update(tests_for_source(source, tests))
    return sorted(targets)


def is_non_test_change(path: str) -> bool:
    return path in NON_TEST_FILES or path.startswith(NON_TEST_PREFIXES)


def triggers_env_smoke_tests(path: str) -> bool:
    return path in ENV_SMOKE_TRIGGER_FILES or path.startswith(
        ENV_SMOKE_TRIGGER_PREFIXES
    )


def _is_operator_implementation(path: str) -> bool:
    """Return True if *path* looks like an operator implementation file.

    Only operator files (under ops/ or vendor fused/ops directories) should
    trigger the fail-closed full-test-suite behaviour when they lack a test
    mapping.  Infrastructure files — __init__.py, utils/, runtime plumbing,
    testing helpers — are covered by the smoke lane and should not escalate.
    """
    # __init__.py files are package markers, never standalone operators.
    if path.endswith("/__init__.py"):
        return False

    if path.startswith(MODEL_SOURCE_ROOT) and "/ops/" in path:
        return True

    # Shared operator implementations.
    if path.startswith(("src/flaggems_vllm/ops/", "src/flaggems_vllm/deprecated/")):
        return True

    # Vendor-specific operator implementations.
    if path.startswith("src/flaggems_vllm/runtime/backend/_") and (
        "/ops/" in path or "/deprecated/" in path or "/FLA/" in path
    ):
        return True

    return False


_HUNK_HEADER_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
_TOP_LEVEL_YAML_KEY_RE = re.compile(r"^([A-Za-z0-9_.-]+):\s*(?:#.*)?$")
_OPS_IMPORT_RE = re.compile(
    r"^\s*from\s+flaggems_vllm\.ops\.([A-Za-z0-9_.]+)\s+import\b"
)
_ALL_STRING_ENTRY_RE = re.compile(r'^\s*["\']([A-Za-z0-9_]+)["\']\s*,?\s*(?:#.*)?$')


def _git_diff_text(repo_root: Path, diff_range: str, path: str) -> str | None:
    proc = subprocess.run(
        ["git", "diff", "--unified=0", "--no-color", diff_range, "--", path],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return None
    return proc.stdout


def _resolve_diff_base_rev(repo_root: Path, diff_range: str) -> str | None:
    if "..." in diff_range:
        base, head = diff_range.split("...", 1)
        proc = subprocess.run(
            ["git", "merge-base", base, head],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=False,
        )
        return (
            proc.stdout.strip()
            if proc.returncode == 0 and proc.stdout.strip()
            else None
        )
    if ".." in diff_range:
        return diff_range.split("..", 1)[0] or None
    return None


def _git_show_text(repo_root: Path, rev: str, path: str) -> str | None:
    proc = subprocess.run(
        ["git", "show", f"{rev}:{path}"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return None
    return proc.stdout


def _top_level_keys_by_line(text: str) -> dict[int, str]:
    line_to_key: dict[int, str] = {}
    current_key: str | None = None
    for lineno, line in enumerate(text.splitlines(), start=1):
        match = _TOP_LEVEL_YAML_KEY_RE.match(line)
        if match:
            current_key = match.group(1)
        if current_key is not None:
            line_to_key[lineno] = current_key
    return line_to_key


def _parse_diff_hunks(diff_text: str) -> list[tuple[int, list[str], int, list[str]]]:
    hunks: list[tuple[int, list[str], int, list[str]]] = []
    old_start = 0
    new_start = 0
    old_lines: list[str] | None = None
    new_lines: list[str] | None = None

    for line in diff_text.splitlines():
        if line.startswith("@@ "):
            match = _HUNK_HEADER_RE.match(line)
            if not match:
                continue
            if old_lines is not None and new_lines is not None:
                hunks.append((old_start, old_lines, new_start, new_lines))
            old_start = int(match.group(1))
            new_start = int(match.group(3))
            old_lines = []
            new_lines = []
        elif old_lines is not None and new_lines is not None:
            if line.startswith("diff --git "):
                break
            if line.startswith("-"):
                old_lines.append(line[1:])
            elif line.startswith("+"):
                new_lines.append(line[1:])

    if old_lines is not None and new_lines is not None:
        hunks.append((old_start, old_lines, new_start, new_lines))
    return hunks


def _is_ignorable_yaml_line(line: str) -> bool:
    stripped = line.strip()
    return not stripped or stripped.startswith("#")


def _changed_tuning_keys(
    repo_root: Path, path: str, diff_range: str | None
) -> tuple[bool, set[str]]:
    if not diff_range:
        return False, set()
    diff_text = _git_diff_text(repo_root, diff_range, path)
    if diff_text is None:
        return False, set()
    if not diff_text.strip():
        return True, set()

    new_file = repo_root / path
    new_line_to_key = (
        _top_level_keys_by_line(new_file.read_text(encoding="utf-8"))
        if new_file.is_file()
        else {}
    )
    old_line_to_key: dict[int, str] | None = None
    keys: set[str] = set()

    for old_start, old_lines, new_start, new_lines in _parse_diff_hunks(diff_text):
        for offset, content in enumerate(new_lines):
            if _is_ignorable_yaml_line(content):
                continue
            key_match = _TOP_LEVEL_YAML_KEY_RE.match(content)
            if key_match:
                keys.add(key_match.group(1))
                continue
            owner = new_line_to_key.get(new_start + offset)
            if owner is None:
                return False, set()
            keys.add(owner)

        for offset, content in enumerate(old_lines):
            if _is_ignorable_yaml_line(content):
                continue
            key_match = _TOP_LEVEL_YAML_KEY_RE.match(content)
            if key_match:
                keys.add(key_match.group(1))
                continue
            if old_line_to_key is None:
                base_rev = _resolve_diff_base_rev(repo_root, diff_range)
                old_text = (
                    _git_show_text(repo_root, base_rev, path) if base_rev else None
                )
                if old_text is None:
                    return False, set()
                old_line_to_key = _top_level_keys_by_line(old_text)
            owner = old_line_to_key.get(old_start + offset)
            if owner is None:
                return False, set()
            keys.add(owner)

    return True, keys


def _tuning_source_texts(repo_root: Path) -> list[tuple[str, str]]:
    entries: list[tuple[str, str]] = []
    for root_rel in (
        "src/flaggems_vllm/ops",
        MODEL_SOURCE_ROOT,
        "src/flaggems_vllm/runtime/backend/_nvidia",
    ):
        root = repo_root / root_rel
        if not root.is_dir():
            continue
        for py_path in sorted(root.rglob("*.py")):
            if py_path.is_file():
                entries.append(
                    (
                        py_path.relative_to(repo_root).as_posix(),
                        py_path.read_text(encoding="utf-8", errors="ignore"),
                    )
                )
    return entries


def _longest_prefix_targets(key: str, targets: set[str], root: str) -> list[str]:
    best_len = 0
    best_matches: list[str] = []
    for target in targets:
        if not _in_target_scope(target, root):
            continue
        stem = Path(target).stem
        if not stem.startswith("test_"):
            continue
        name = stem.removeprefix("test_")
        if key == name or key.startswith(f"{name}_"):
            if len(name) > best_len:
                best_len = len(name)
                best_matches = [target]
            elif len(name) == best_len:
                best_matches.append(target)
    return sorted(set(best_matches))


def _targets_for_tuning_keys(
    repo_root: Path,
    keys: set[str],
    tests: set[str],
    benchmarks: set[str],
) -> tuple[set[str], set[str], set[str]]:
    source_texts = _tuning_source_texts(repo_root)
    matched_tests: set[str] = set()
    matched_benchmarks: set[str] = set()
    unresolved_keys: set[str] = set()

    for key in sorted(keys):
        key_tests: set[str] = set()
        key_benchmarks: set[str] = set()
        quoted_pattern = re.compile(rf"""['"]{re.escape(key)}['"]""")

        for source_path, text in source_texts:
            if quoted_pattern.search(text):
                key_tests.update(tests_for_source(source_path, tests))
                key_benchmarks.update(benchmarks_for_source(source_path, benchmarks))

        if not key_tests:
            key_tests.update(_longest_prefix_targets(key, tests, "tests"))
        if not key_benchmarks:
            key_benchmarks.update(_longest_prefix_targets(key, benchmarks, "benchmark"))

        if not key_tests:
            unresolved_keys.add(key)
        else:
            matched_tests.update(key_tests)
            matched_benchmarks.update(key_benchmarks)

    return matched_tests, matched_benchmarks, unresolved_keys


def _targets_for_ops_init_diff(
    repo_root: Path,
    diff_range: str | None,
    tests: set[str],
    benchmarks: set[str],
) -> tuple[set[str], set[str]]:
    if not diff_range:
        return set(), set()
    diff_text = _git_diff_text(
        repo_root, diff_range, "src/flaggems_vllm/ops/__init__.py"
    )
    if not diff_text:
        return set(), set()

    matched_tests: set[str] = set()
    matched_benchmarks: set[str] = set()
    for _, old_lines, _, new_lines in _parse_diff_hunks(diff_text):
        for content in (*old_lines, *new_lines):
            match = _OPS_IMPORT_RE.match(content)
            if not match:
                continue
            submodule = match.group(1).replace(".", "/")
            source_path = f"src/flaggems_vllm/ops/{submodule}.py"
            matched_tests.update(tests_for_source(source_path, tests))
            matched_benchmarks.update(benchmarks_for_source(source_path, benchmarks))
    return matched_tests, matched_benchmarks


def _analyze_top_level_init_diff(
    repo_root: Path,
    diff_range: str | None,
    tests: set[str],
) -> tuple[bool, set[str]]:
    """Return (requires_full_tests, export_matched_tests) for package __init__.py."""
    path = "src/flaggems_vllm/__init__.py"
    if not diff_range:
        return False, set()
    diff_text = _git_diff_text(repo_root, diff_range, path)
    if diff_text is None:
        return True, set()
    if not diff_text.strip():
        return False, set()

    init_file = repo_root / path
    all_lines: set[int] = set()
    if init_file.is_file():
        in_all = False
        for lineno, line in enumerate(
            init_file.read_text(encoding="utf-8").splitlines(), start=1
        ):
            if re.match(r"^\s*__all__\s*=\s*\[", line):
                in_all = True
                all_lines.add(lineno)
                if "]" in line:
                    in_all = False
            elif in_all:
                all_lines.add(lineno)
                if "]" in line:
                    in_all = False

    matched_tests: set[str] = set()
    for _, old_lines, new_start, new_lines in _parse_diff_hunks(diff_text):
        for offset, content in enumerate(new_lines):
            stripped = content.strip()
            if not stripped or stripped.startswith("#"):
                continue
            if (new_start + offset) not in all_lines:
                return True, set()
            entry_match = _ALL_STRING_ENTRY_RE.match(content)
            if entry_match:
                matched_tests.update(
                    matching_targets_for_stem(entry_match.group(1), tests, "tests")
                )
        for content in old_lines:
            stripped = content.strip()
            if not stripped or stripped.startswith("#"):
                continue
            entry_match = _ALL_STRING_ENTRY_RE.match(content)
            if not entry_match:
                return True, set()
            matched_tests.update(
                matching_targets_for_stem(entry_match.group(1), tests, "tests")
            )

    return False, matched_tests


def select_targets(
    repo_root: Path,
    changed_files: list[str],
    *,
    diff_range: str | None = None,
) -> tuple[str, list[str], list[str]]:
    tests = set(existing_tests(repo_root))
    benchmarks = set(existing_benchmarks(repo_root))
    test_targets: set[str] = set()
    benchmark_targets: set[str] = set()

    normalized_changed_files = [
        normalize_path(path) for path in changed_files if normalize_path(path)
    ]

    smoke_required = any(
        triggers_env_smoke_tests(path) for path in normalized_changed_files
    )
    full_tests_required = any(
        path in FULL_TEST_TRIGGER_FILES for path in normalized_changed_files
    )
    full_benchmarks_required = any(
        path in FULL_BENCHMARK_TRIGGER_FILES for path in normalized_changed_files
    )

    for path in normalized_changed_files:
        if path == "src/flaggems_vllm/ops/__init__.py":
            init_tests, init_benchmarks = _targets_for_ops_init_diff(
                repo_root, diff_range, tests, benchmarks
            )
            test_targets.update(init_tests)
            benchmark_targets.update(init_benchmarks)
            continue

        if path == "src/flaggems_vllm/__init__.py":
            needs_full, init_tests = _analyze_top_level_init_diff(
                repo_root, diff_range, tests
            )
            if needs_full:
                full_tests_required = True
            test_targets.update(init_tests)
            continue

        if (
            path.startswith("src/flaggems_vllm/runtime/backend/_nvidia/")
            and Path(path).name == "tune_configs.yaml"
        ):
            resolved_ok, changed_keys = _changed_tuning_keys(
                repo_root, path, diff_range
            )
            if not resolved_ok:
                full_tests_required = True
                continue
            if changed_keys:
                key_tests, key_benchmarks, unresolved = _targets_for_tuning_keys(
                    repo_root, changed_keys, tests, benchmarks
                )
                if unresolved:
                    full_tests_required = True
                else:
                    test_targets.update(key_tests)
                    benchmark_targets.update(key_benchmarks)
            continue

        if path.startswith("tests/") and Path(path).name.startswith("test_"):
            add_target(test_targets, path, tests)

        if path.startswith("benchmark/") and Path(path).name.startswith("test_"):
            add_target(benchmark_targets, path, benchmarks)
            for target in tests_for_benchmark(path, tests):
                add_target(test_targets, target, tests)

        source_tests = tests_for_source(path, tests)
        for target in source_tests:
            add_target(test_targets, target, tests)

        for target in benchmarks_for_source(path, benchmarks):
            add_target(benchmark_targets, target, benchmarks)

        # Changed Python implementation code without a known test mapping must
        # fail closed. Running all tests on the trusted NVIDIA lane is safer
        # than silently reporting success without testing the changed code.
        #
        # However, infrastructure files (runtime plumbing, utils, __init__.py)
        # are already covered by the ENV_SMOKE_TRIGGER_PREFIXES mechanism or
        # are not operator implementations — they should not escalate to a full
        # test suite on every change.
        if (
            path.startswith("src/flaggems_vllm/")
            and path.endswith(".py")
            and not source_tests
            and _is_operator_implementation(path)
        ):
            full_tests_required = True

    if full_tests_required:
        test_targets.update(tests)

    if full_benchmarks_required:
        benchmark_targets.update(benchmarks)

    if smoke_required:
        for target in ENV_SMOKE_TESTS:
            add_target(test_targets, target, tests)

    if test_targets or benchmark_targets:
        mode = "smoke" if smoke_required else "selected"
        return mode, sorted(test_targets), sorted(benchmark_targets)

    if smoke_required:
        return "smoke", [], []

    if normalized_changed_files and all(
        is_non_test_change(path) for path in normalized_changed_files
    ):
        return "skip", [], []

    # Unknown build or source files still require an environment validation.
    # Only the explicitly classified documentation-only paths above may skip.
    return "smoke", [], []


def read_changed_files(path: str | None) -> list[str]:
    if not path:
        return []

    changed_files_path = Path(path)
    if not changed_files_path.exists():
        raise FileNotFoundError(f"changed-files input does not exist: {path}")

    data = changed_files_path.read_bytes()
    if b"\0" in data:
        return [
            entry.decode("utf-8", errors="surrogateescape")
            for entry in data.split(b"\0")
            if entry
        ]
    return data.decode("utf-8", errors="surrogateescape").splitlines()


def read_blacklist(path: str | None) -> set[str]:
    """Load target paths to exclude, supporting '#'-prefixed and inline comments."""
    if not path:
        return set()
    blacklist_path = Path(path)
    if not blacklist_path.exists():
        raise FileNotFoundError(f"blacklist input does not exist: {path}")
    excluded: set[str] = set()
    for raw_line in blacklist_path.read_text(encoding="utf-8").splitlines():
        entry = raw_line.split("#", 1)[0].strip()
        if entry:
            excluded.add(normalize_path(entry))
    return excluded


def shard_targets(targets: list[str], shard_index: int, total_shards: int) -> list[str]:
    """Slice sorted targets round-robin so every shard stays balanced."""
    if total_shards < 1:
        raise ValueError(f"total_shards must be >= 1, got {total_shards}")
    if not 0 <= shard_index < total_shards:
        raise ValueError(
            f"shard_index must be in [0, {total_shards}), got {shard_index}"
        )
    return targets[shard_index::total_shards]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", default=".", help="repository root")
    parser.add_argument("--changed-files", help="file containing changed file paths")
    parser.add_argument(
        "--diff-range",
        help="git diff range (e.g. base...head) for tuning and export inspection",
    )
    parser.add_argument(
        "--format",
        choices=("github", "json", "list", "shell"),
        default="list",
        help="output format",
    )
    parser.add_argument(
        "--all-tests",
        action="store_true",
        help="select every functional test",
    )
    parser.add_argument(
        "--all-benchmarks",
        action="store_true",
        help="select every benchmark",
    )
    parser.add_argument(
        "--shard-index",
        type=int,
        default=None,
        help="zero-based shard index when splitting selected targets",
    )
    parser.add_argument(
        "--total-shards",
        type=int,
        default=None,
        help="total number of shards when splitting selected targets",
    )
    parser.add_argument(
        "--blacklist",
        help="file listing test/benchmark paths to exclude",
    )
    parser.add_argument(
        "--force-smoke",
        action="store_true",
        help="run the environment smoke lane even when no target was selected",
    )
    parser.add_argument(
        "--no-benchmarks",
        action="store_true",
        help="discard benchmark targets selected from the changed files",
    )
    args = parser.parse_args()
    if (args.shard_index is None) != (args.total_shards is None):
        parser.error("--shard-index and --total-shards must be provided together")
    if args.total_shards is not None:
        if args.total_shards < 1:
            parser.error("--total-shards must be >= 1")
        if not 0 <= args.shard_index < args.total_shards:
            parser.error(f"--shard-index must be in [0, {args.total_shards})")
    return args


def main() -> int:
    args = parse_args()
    repo_root = Path(args.repo_root)
    if args.all_tests or args.all_benchmarks:
        mode = "all"
        tests = existing_tests(repo_root) if args.all_tests else []
        benchmarks = existing_benchmarks(repo_root) if args.all_benchmarks else []
    else:
        mode, tests, benchmarks = select_targets(
            repo_root,
            read_changed_files(args.changed_files),
            diff_range=args.diff_range,
        )

    if args.no_benchmarks:
        benchmarks = []
        if mode == "selected" and not tests:
            mode = "skip"

    blacklist = read_blacklist(args.blacklist)
    if blacklist:
        tests = [target for target in tests if target not in blacklist]
        benchmarks = [target for target in benchmarks if target not in blacklist]
        if mode in ("all", "selected") and not tests and not benchmarks:
            mode = "skip"

    if args.total_shards is not None:
        tests = shard_targets(tests, args.shard_index, args.total_shards)
        benchmarks = shard_targets(benchmarks, args.shard_index, args.total_shards)
        if mode in ("all", "selected") and not tests and not benchmarks:
            mode = "skip"

    if args.force_smoke and mode == "skip":
        mode = "smoke"

    payload = {
        "schema_version": 1,
        "mode": mode,
        "tests": tests,
        "benchmarks": benchmarks,
    }

    if args.format == "shell":
        print(f"TEST_SELECTION_MODE={shlex.quote(mode)}")
        print(f"SELECTED_TESTS={shlex.quote(' '.join(tests))}")
        print(f"SELECTED_BENCHMARKS={shlex.quote(' '.join(benchmarks))}")
    elif args.format == "json":
        print(json.dumps(payload, ensure_ascii=True, separators=(",", ":")))
    elif args.format == "github":
        compact = json.dumps(payload, ensure_ascii=True, separators=(",", ":"))
        print(f"mode={mode}")
        print(f"targets={compact}")
        print(f"should_run={'true' if mode != 'skip' else 'false'}")
    else:
        print("\n".join(tests + benchmarks))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
