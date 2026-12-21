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


def fused_save_compress_norm_launch_config_heur(args):
    """(ITEMS_PER_PROGRAM, num_warps, num_stages) for state save/pooling.

    CR1 is a streaming pointwise RMSNorm path. CR2 spends most of its time on
    the pooled raw pair. Thresholds come from an offline sweep of the core
    shapes; no runtime autotuning is performed.
    """
    num_tokens = args["num_tokens"]
    num_reqs = args["num_reqs"]
    compress_ratio = args["COMPRESS_RATIO"]
    if compress_ratio == 1:
        if num_tokens <= 8:
            return 2, 1, 1
        if num_tokens <= 512:
            return 1, 2, 1
        if num_tokens <= 2048:
            return 1, 1, 1
        if num_tokens <= 4096:
            return 8, 4, 1
        if num_tokens <= 8192:
            return 2, 2, 1
        return 2, 1, 1

    # GCU400 Triton aborts (invalid memref element type) compiling the CR2
    # group-state store with num_warps=2, so CR2 always uses num_warps=4.
    if num_tokens <= 8:
        return 1, 4, 3
    if num_tokens <= 2048:
        return 1, 4, 1
    if num_tokens <= 4096:
        return 2, 4, 3
    if num_tokens > 4096 and num_reqs >= 512 and num_tokens <= 16 * num_reqs:
        return 1, 4, 1
    if num_tokens <= 8192:
        return 2, 4, 1
    if num_tokens <= 16384:
        return 2, 4, 2
    return 2, 4, 1


def fused_save_compress_norm_use_group_state_heur(args):
    """Select who stores the CR2 ring tail state.

    The fused group-state path reuses the raw pair already loaded for pooling.
    Request-only storage is preferable when the grid is too small to amortize
    the extra group-program metadata and masked stores.
    """
    if args["COMPRESS_RATIO"] != 2:
        return False

    num_tokens = args["num_tokens"]
    num_reqs = args["num_reqs"]
    return not (num_tokens <= 8 or (2048 < num_tokens <= 4096 and num_reqs <= 8))


HEURISTICS_CONFIGS = {
    "fused_save_compress_norm": {
        "LAUNCH_CONFIG": fused_save_compress_norm_launch_config_heur,
        "USE_GROUP_STATE": fused_save_compress_norm_use_group_state_heur,
    },
}
