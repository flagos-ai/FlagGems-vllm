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

from flaggems_vllm.runtime.backend._nvidia.heuristics_config_utils import (
    fused_save_compress_norm_launch_config_heur as _default_fused_save_compress_launch,
)
from flaggems_vllm.runtime.backend._nvidia.heuristics_config_utils import (
    fused_save_compress_norm_use_group_state_heur as _default_fused_save_compress_group,
)


def bmm_heur_divisible_m(args):
    """Check if M dimension is divisible by TILE_M"""
    return args["M"] % args["TILE_M"] == 0


def bmm_heur_divisible_n(args):
    """Check if N dimension is divisible by TILE_N"""
    return args["N"] % args["TILE_N"] == 0


def bmm_heur_divisible_k(args):
    """Check if K dimension is divisible by TILE_K"""
    return args["K"] % args["TILE_K"] == 0


def fused_save_compress_norm_launch_config_heur(args):
    """Tune HCU-specific launch thresholds.

    Small shapes are dominated by launch and metadata overhead. Medium CR2
    shapes use fewer warps to reduce scheduling pressure. Large single-request
    CR2 chunks are dominated by the request CTA's ring tail copy, so fewer
    pipeline stages reduce instruction overhead. Dense multi-request CR2
    chunks benefit from one group per program.
    """
    num_tokens = args["num_tokens"]
    num_reqs = args["num_reqs"]
    if args["COMPRESS_RATIO"] == 1:
        if 4 < num_tokens <= 8:
            return 2, 2, 1
        if 256 < num_tokens <= 512:
            return 1, 4, 1
        if 1024 < num_tokens <= 2048:
            return 2, 1, 1
    if args["COMPRESS_RATIO"] == 2:
        if 4 < num_tokens <= 8:
            return 1, 2, 1
        if 8 < num_tokens <= 2048 and num_reqs != 1:
            return 1, 2, 1
        if 2048 < num_tokens <= 4096 and num_reqs <= 8:
            return 1, 2, 1
        if 8192 < num_tokens <= 16384 and num_reqs >= 128:
            return 1, 4, 1
    return _default_fused_save_compress_launch(args)


def fused_save_compress_norm_use_group_state_heur(args):
    """Use group-state stores for the small CR2 shape that benefits from them."""
    if args["COMPRESS_RATIO"] == 2 and 4 < args["num_tokens"] <= 8:
        return True
    return _default_fused_save_compress_group(args)


def _is_wide_paged_mha(args) -> bool:
    if not isinstance(args, dict):
        return False
    if not args.get("is_paged", True):
        return False
    return (
        int(args.get("BLOCK_K") or args.get("head_size") or args.get("d") or 0) >= 256
    )


def _hygon_mha_block_n(args) -> int:
    return 32 if _is_wide_paged_mha(args) else 64


def _hygon_mha_num_stages(args) -> int:
    return 2 if _is_wide_paged_mha(args) else 3


HEURISTICS_CONFIGS = {
    "bmm": {
        "DIVISIBLE_M": bmm_heur_divisible_m,
        "DIVISIBLE_N": bmm_heur_divisible_n,
        "DIVISIBLE_K": bmm_heur_divisible_k,
    },
    "fused_save_compress_norm": {
        "LAUNCH_CONFIG": fused_save_compress_norm_launch_config_heur,
        "USE_GROUP_STATE": fused_save_compress_norm_use_group_state_heur,
    },
    # With 256-wide paged BF16 heads, a single 64-row K/V tile fills all 64 KiB.
    "mha_block_128": {
        "BLOCK_M": lambda args: 128,
        "BLOCK_N": lambda args: 32,
        "num_warps": lambda args: 4,
        "num_stages": _hygon_mha_num_stages,
        "paged_kv_max_stages": _hygon_mha_num_stages,
        "pipeline_merge_loads": lambda args: "off",
    },
    "mha_block_64": {
        "BLOCK_M": lambda args: 64,
        "BLOCK_N": _hygon_mha_block_n,
        "num_warps": lambda args: 4,
        "num_stages": _hygon_mha_num_stages,
        "paged_kv_max_stages": _hygon_mha_num_stages,
    },
    "mha_block_32": {
        "BLOCK_M": lambda args: 32,
        "BLOCK_N": _hygon_mha_block_n,
        "num_warps": lambda args: 4,
        "num_stages": _hygon_mha_num_stages,
        "paged_kv_max_stages": _hygon_mha_num_stages,
    },
    "mha_block_16": {
        "BLOCK_M": lambda args: 16,
        "BLOCK_N": _hygon_mha_block_n,
        "num_warps": lambda args: 4,
        "num_stages": _hygon_mha_num_stages,
        "paged_kv_max_stages": _hygon_mha_num_stages,
    },
}
