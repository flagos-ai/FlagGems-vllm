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

# C550 TLE tile and final-bin sizing:
# - Short rows (< 8192) keep block_size=256 for high CTA residency across large
#   prefill batches (e.g. 4K-16K rows).
# - Wide rows (>= 8192) with small batches (<= 128 rows, under-subscribing C550
#   CUs) use block_size=1024 to saturate per-row scan throughput.
# - Wide rows (>= 8192) with larger batches (> 128 rows) use block_size=512
#   (8 warps on 64-lane C550) for higher CTA occupancy (1.10-1.32x over 1024).
# - Vocab >= 65536 uses a larger final-bin capacity (1024 vs 256) to avoid
#   overflowing the threshold bin into a second full-row scan (2.4-2.8x at 128K).
MEDIUM_TILE_VOCAB = 8192
LONG_CONTEXT_VOCAB = 65536
SMALL_BATCH_ROWS = 128
METAX_FINAL_ITEMS = 256
METAX_LONG_FINAL_ITEMS = 1024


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
        if vocab_size < MEDIUM_TILE_VOCAB:
            block_size = 256
        elif num_rows <= SMALL_BATCH_ROWS:
            block_size = 1024
        else:
            block_size = 512
        num_final_items = (
            METAX_LONG_FINAL_ITEMS
            if vocab_size >= LONG_CONTEXT_VOCAB
            else METAX_FINAL_ITEMS
        )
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
