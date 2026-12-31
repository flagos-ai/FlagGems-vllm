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
    """PPU launch policy for state saving, pooling, and RMSNorm.

    The PPU favors one logical group per program and low warp counts for most
    core shapes. CR1 benefits from packing at 8192 tokens, where the saved
    metadata work first outweighs the larger per-program tile. Values come
    from a ZW810E sweep of the core shapes plus five interleaved confirmation
    rounds.
    """
    num_tokens = args["num_tokens"]
    compress_ratio = args["COMPRESS_RATIO"]
    if compress_ratio == 1:
        if num_tokens <= 4096:
            return 1, 1, 1
        if num_tokens <= 8192:
            return 4, 2, 1
        if num_tokens <= 16384:
            return 2, 2, 1
        return 4, 1, 4

    if num_tokens <= 8:
        return 1, 4, 3
    if num_tokens <= 1024:
        return 1, 4, 1
    if num_tokens <= 2048:
        return 1, 4, 1
    if num_tokens <= 4096:
        return 1, 1, 1
    if num_tokens <= 8192:
        return 1, 1, 4
    return 1, 4, 1


def fused_save_compress_norm_use_group_state_heur(args):
    """Select the CR2 program that saves the ring tail state.

    Group programs reuse the raw pair already loaded for pooling. The
    request-only path is preferable for tiny inputs, and from 2048 through
    16384 tokens where masked stores and repeated metadata loads dominate.
    """
    if args["COMPRESS_RATIO"] != 2:
        return False

    num_tokens = args["num_tokens"]
    if num_tokens <= 8:
        return False
    if num_tokens <= 1024:
        return True
    if num_tokens <= 16384:
        return False
    return True


def fused_save_compress_norm_single_exp_heur(args):
    """Use the PPU-native one-exponential two-row softmax."""
    return True


HEURISTICS_CONFIGS = {
    "fused_save_compress_norm": {
        "LAUNCH_CONFIG": fused_save_compress_norm_launch_config_heur,
        "USE_GROUP_STATE": fused_save_compress_norm_use_group_state_heur,
        "SINGLE_EXP": fused_save_compress_norm_single_exp_heur,
    },
    # An entry replaces the NVIDIA one as a whole (ConfigLoader falls back per
    # op name, not per field), so the tile parameters are repeated unchanged.
    "mha_block_128": {
        "BLOCK_M": lambda args: 128,
        "BLOCK_N": lambda args: 32,
        "num_warps": lambda args: 4,
        "num_stages": lambda args: 3,
        # FlagTree: the NVIDIA entry switches the load merge off on this tile,
        # where the two large matmuls dominate the K/V loop on H20. They do not
        # dominate it on a PPU, whose dot is the synchronous
        # ppu.mma.sync.aligned.m16n16k16 rather than a warpgroup wgmma, so the
        # merge pays for itself and the tile keeps the default
        # (measured on PPU-ZW810E, page size 256).
        "pipeline_merge_loads": lambda args: "all",
    },
}
