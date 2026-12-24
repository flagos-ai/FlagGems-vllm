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

import logging
from importlib import import_module

from flaggems_vllm.runtime.backend._metax.ops.top_k_per_row_decode import ensure_tle

logger = logging.getLogger(__name__)

_generic = import_module("flaggems_vllm.ops.top_k_per_row_prefill")

# Logical tile sizing is keyed to the vocabulary width on C550.  Narrow rows
# favor fewer lanes (less synchronization and lower latency), while wide rows
# need the 1024-element tile to amortize the per-row scan.
MEDIUM_TILE_VOCAB = 8192
WIDE_TILE_VOCAB = 16384
METAX_FINAL_ITEMS = 256


def top_k_per_row_prefill(
    logits,
    row_starts,
    row_ends,
    indices,
    num_rows,
    stride0,
    stride1,
    top_k,
    *,
    mask_negative_infinity=False,
):
    logger.debug("GEMS_METAX TOP_K_PER_ROW_PREFILL")
    block_size = None
    num_final_items = None
    if not mask_negative_infinity and ensure_tle():
        vocab_size = logits.shape[1]
        if vocab_size >= WIDE_TILE_VOCAB:
            block_size = 1024
        elif vocab_size >= MEDIUM_TILE_VOCAB:
            block_size = 512
        else:
            block_size = 256
        num_final_items = METAX_FINAL_ITEMS
    return _generic.top_k_per_row_prefill(
        logits,
        row_starts,
        row_ends,
        indices,
        num_rows,
        stride0,
        stride1,
        top_k,
        mask_negative_infinity=mask_negative_infinity,
        block_size=block_size,
        num_final_items=num_final_items,
        final_select_mode=_generic.FINAL_SELECT_RANK,
    )
