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
    compress_ratio = args["COMPRESS_RATIO"]
    if compress_ratio == 1:
        if num_tokens <= 8:
            return 1, 8, 2
        if num_tokens <= 512:
            return 1, 4, 1
        if num_tokens <= 1024:
            return 1, 2, 3
        if num_tokens <= 2048:
            return 1, 2, 1
        if num_tokens <= 4096:
            return 1, 1, 1
        if num_tokens <= 8192:
            return 1, 4, 3
        if num_tokens <= 16384:
            return 1, 1, 1
        return 2, 2, 3

    if num_tokens <= 1:
        return 4, 4, 3
    if num_tokens <= 8:
        return 2, 4, 2
    if num_tokens <= 512:
        return 1, 4, 1
    if num_tokens <= 1024:
        return 2, 4, 1
    if num_tokens <= 2048:
        return 1, 4, 3
    if num_tokens <= 4096:
        return 1, 4, 1
    if num_tokens <= 8192:
        return 1, 4, 2
    if num_tokens <= 16384:
        return 1, 4, 1
    return 1, 4, 3


def fused_save_compress_norm_group_state_heur(args):
    """Whether CR2 should fuse tail state writes into every group program."""
    num_tokens = args["num_tokens"]
    num_reqs = args["num_reqs"]
    compress_ratio = args["COMPRESS_RATIO"]
    state_block = args["STATE_BLOCK"]

    if compress_ratio != 2 or num_tokens <= 8:
        return False

    state_rows = min(num_tokens, num_reqs * state_block)
    return state_rows * 2 > num_tokens


def fused_save_compress_norm_requests_last_heur(args):
    """Run pooling programs before request-tail copies on large grids."""
    num_tokens = args["num_tokens"]
    if args["COMPRESS_RATIO"] != 2 or num_tokens < 16384:
        return False

    state_rows = min(num_tokens, args["num_reqs"] * args["STATE_BLOCK"])
    return state_rows * 2 <= num_tokens


def fused_save_compress_norm_single_exp_heur(args):
    """Use the one-exponential two-row softmax on MUSA."""
    return True


def fused_save_compress_norm_evict_first_heur(args):
    """Stream CR1 rows through the cache without retaining them."""
    return args["COMPRESS_RATIO"] == 1


HEURISTICS_CONFIGS = {
    "fused_save_compress_norm": {
        "LAUNCH_CONFIG": fused_save_compress_norm_launch_config_heur,
        "USE_GROUP_STATE": fused_save_compress_norm_group_state_heur,
        "REQUESTS_LAST": fused_save_compress_norm_requests_last_heur,
        "SINGLE_EXP": fused_save_compress_norm_single_exp_heur,
        "EVICT_FIRST": fused_save_compress_norm_evict_first_heur,
    },
}
