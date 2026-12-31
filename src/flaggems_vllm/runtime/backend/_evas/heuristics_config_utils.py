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

_MM_BYTES = 3 * 512 * 1024
_DIM_MAX = 32768
_TILE_K_MIN = 64


def _next_pow2(n):
    n = max(int(n), 1)
    return 1 << (n - 1).bit_length()


def _floor_pow2(n):
    n = max(int(n), 1)
    return 1 << (n.bit_length() - 1)


def _tile(n, other, args):
    cap = max(
        _MM_BYTES // (2 * 4 + args["input_ptr"].dtype.itemsize) // max(int(other), 1), 1
    )
    return min(_next_pow2(n), _floor_pow2(min(cap, _DIM_MAX)))


def softmax_heur_tile_k(args):
    return min(max(_next_pow2(args["K"]), _TILE_K_MIN), _DIM_MAX)


def softmax_heur_tile_n(args):
    return _tile(args["N"], args.get("TILE_K", 1), args)


def softmax_heur_one_tile_per_cta(args):
    return args["TILE_N"] >= args["N"]


HEURISTICS_CONFIGS = {
    "softmax_non_inner": {
        "TILE_K": softmax_heur_tile_k,
        "TILE_N": softmax_heur_tile_n,
        "ONE_TILE_PER_CTA": softmax_heur_one_tile_per_cta,
    },
    "mean_non_inner": {
        "TILE_K": softmax_heur_tile_k,
        "TILE_N": softmax_heur_tile_n,
        "ONE_TILE_PER_CTA": softmax_heur_one_tile_per_cta,
    },
    "softmax_inner": {
        "TILE_N": softmax_heur_tile_n,
        "ONE_TILE_PER_CTA": softmax_heur_one_tile_per_cta,
    },
}
