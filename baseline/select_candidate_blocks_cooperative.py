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

"""CUDA baseline collection contract for select_candidate_blocks_cooperative.

The native reference is vLLM's own
``vllm.models.deepseek_v41.nvidia.specialized_decode.attention.candidate_topk.
select_candidate_blocks_cooperative``: the two Triton kernels (block scoring and
finalization) plus the CUDA custom op ``torch.ops._C.cooperative_topk``. The
Python helper imports are copied standalone below; the CUDA op itself is only
present on vLLM builds that ship the specialized-decode indexer, so ``native()``
returns ``None`` otherwise and the collector records the workloads as
unsupported without launching them.
"""

import importlib

import torch
import triton
import triton.language as tl

OP_NAME = "select_candidate_blocks_cooperative"
DTYPES = [torch.float32]
IS_INPLACE = False
NATIVE_UNAVAILABLE_REASON = None

BLOCK_SIZE = 8
# DeepSeek-V4.1 decode: candidate_block_size=8, candidate_topk_blocks up to
# 2048, a 1M-token context -> 131072 blocks, at most 64 rows per rank.
_WIDTH = 131072 * BLOCK_SIZE

# (num_rows, seq_len, k); width/block_size are fixed above.
_SHAPES = [
    (1, 4096, 2048),
    (1, 131072, 2048),
    (1, 1048576, 2048),
    (4, 32768, 2048),
    (4, 1048576, 2048),
    (14, 262144, 2048),
    (16, 65536, 2048),
    (32, 131072, 2048),
    (64, 16384, 2048),
    (64, 524288, 2048),
    (16, 131072, 512),
    (16, 131072, 1024),
]


def native():
    """Return vLLM's select_candidate_blocks_cooperative, copied standalone."""
    global NATIVE_UNAVAILABLE_REASON
    NATIVE_UNAVAILABLE_REASON = None
    if not torch.cuda.is_available():
        NATIVE_UNAVAILABLE_REASON = "CUDA device required"
        return None
    major, _ = torch.cuda.get_device_capability()
    if major < 9:
        NATIVE_UNAVAILABLE_REASON = "vLLM cooperative_topk requires SM90+"
        return None
    try:
        op = getattr(torch.ops._C, "cooperative_topk", None)
        if not callable(op):
            # Load vLLM's compiled _C extension if it is installed (registers
            # the CUDA op) without depending on any vLLM Python helpers.
            importlib.import_module("vllm._custom_ops")
            op = getattr(torch.ops._C, "cooperative_topk", None)
        if not callable(op) or not torch._C._dispatch_has_kernel_for_dispatch_key(
            "_C::cooperative_topk", "CUDA"
        ):
            NATIVE_UNAVAILABLE_REASON = "vLLM build has no CUDA cooperative_topk kernel"
            return None
    except (ImportError, AttributeError, OSError, RuntimeError) as exc:
        NATIVE_UNAVAILABLE_REASON = str(exc)
        return None

    # cooperative_topk's hard row limit: one wave covers at most this many rows.
    AUTO_COOPERATIVE_MAX_ROWS = 64
    # vLLM: vllm/model_executor/layers/indexer_topk.py
    RADIX_TOPK_WORKSPACE_SIZE = 1024 * 1024

    @triton.jit
    def _max_with_nan(a, b):
        return tl.maximum(a, b, propagate_nan=tl.PropagateNan.ALL)

    @triton.jit(do_not_specialize=["width", "nblocks"])
    def _block_scores_kernel(
        logits,
        ends,
        scores,
        lengths,
        out,
        stride_row,
        stride_col,
        width,
        nblocks,
        BLOCK_SIZE: tl.constexpr,
        K: tl.constexpr,
        TILE: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        blocks = tl.program_id(1) * TILE + tl.arange(0, TILE)
        end = tl.load(ends + row)
        # Blocks from cdiv(end, BLOCK_SIZE) on score -inf and are not pinned, so
        # the top-k reads only this prefix of the row, the only part stored.
        limit = tl.minimum((tl.maximum(end, 0) + BLOCK_SIZE - 1) // BLOCK_SIZE, nblocks)
        if tl.program_id(1) == 0:
            tl.store(lengths + row, limit.to(tl.int32))
            # cooperative_topk may leave slots unwritten when its boundary bin
            # overflows; they must read -1, never a stale block id.
            for tile in range(0, K, TILE):
                slots = tile + tl.arange(0, TILE)
                tl.store(out + row * K + slots, -1, slots < K)
        offsets = tl.arange(0, triton.next_power_of_2(BLOCK_SIZE))
        cols = blocks[:, None] * BLOCK_SIZE + offsets[None, :]
        values = tl.load(
            logits + row * stride_row + cols * stride_col,
            (blocks[:, None] < nblocks)
            & (offsets[None, :] < BLOCK_SIZE)
            & (cols < end)
            & (cols < width),
            other=-float("inf"),
        )
        reduced = tl.reduce(values, 1, _max_with_nan)
        reduced = tl.where(
            (end > 0) & (blocks == (end - 1) // BLOCK_SIZE), float("inf"), reduced
        )
        tl.store(scores + row * nblocks + blocks, reduced, blocks < limit)

    @triton.jit(do_not_specialize=["nblocks"])
    def _finalize_candidates_kernel(
        out,
        scores,
        lengths,
        nblocks,
        K: tl.constexpr,
        TILE: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        cols = tl.program_id(1) * TILE + tl.arange(0, TILE)
        index = tl.load(out + row * K + cols, cols < K, other=-1)
        valid = (index >= 0) & (index < tl.load(lengths + row))
        value = tl.load(
            scores + row * nblocks + index, (cols < K) & valid, other=-float("inf")
        )
        # Only -inf blocks become padding, as in select_candidate_blocks.
        tl.store(
            out + row * K + cols,
            tl.where(valid & (value != -float("inf")), index, -1),
            cols < K,
        )

    def supports_cooperative_candidates(num_rows: int, num_blocks: int, k: int) -> bool:
        """Whether `select_candidate_blocks_cooperative` takes ``num_rows`` rows of
        ``num_blocks`` blocks and ``k`` candidates."""
        return (
            0 < num_rows <= AUTO_COOPERATIVE_MAX_ROWS
            and k in (512, 1024, 2048)
            # cooperative_topk reads the scores with TMA: 16-byte aligned rows.
            and num_blocks % 4 == 0
        )

    # Standalone replacement for vLLM's current_workspace_manager():
    # get_simultaneous(((RADIX_TOPK_WORKSPACE_SIZE,), torch.uint8)).
    _workspace_cache: dict = {}

    def _get_topk_workspace(device: torch.device) -> torch.Tensor:
        workspace = _workspace_cache.get(device)
        if workspace is None:
            workspace = torch.empty(
                (RADIX_TOPK_WORKSPACE_SIZE,), dtype=torch.uint8, device=device
            )
            _workspace_cache[device] = workspace
        return workspace

    def select_candidate_blocks_cooperative(
        logits: torch.Tensor,
        row_ends: torch.Tensor,
        block_size: int,
        out: torch.Tensor,
    ) -> None:
        """`select_candidate_blocks` for decode rows, on ``cooperative_topk``.

        Args:
            logits: [rows, width] fp32 logits; row ``i`` is valid below
                ``row_ends[i]``.
            row_ends: Contiguous [rows] int32 row lengths in logits columns.
            block_size: Columns per candidate block.
            out: Contiguous [rows, k] int32 candidate block ids, -1 padded; see
                `supports_cooperative_candidates` for the supported shapes.

        """
        rows, width = logits.shape
        k = out.shape[1]
        nblocks = triton.cdiv(width, block_size)
        assert supports_cooperative_candidates(rows, nblocks, k)
        assert out.dtype == torch.int32 and out.shape[0] == rows and out.is_contiguous()
        scores = logits.new_empty((rows, nblocks))
        lengths = torch.empty(rows, dtype=torch.int32, device=logits.device)
        _block_scores_kernel[(rows, triton.cdiv(nblocks, 128))](
            logits,
            row_ends,
            scores,
            lengths,
            out,
            *logits.stride(),
            width,
            nblocks,
            block_size,
            k,
            128,
        )
        workspace = _get_topk_workspace(logits.device)
        # Rows of at most k blocks take all of them and pad with -1; the last
        # argument (max_seq_len) is unused by the kernel.
        torch.ops._C.cooperative_topk(scores, lengths, out, workspace, k, nblocks)
        _finalize_candidates_kernel[(rows, triton.cdiv(k, 1024))](
            out, scores, lengths, nblocks, k, 1024
        )

    return select_candidate_blocks_cooperative


def grid():
    return [
        {
            "kind": "homo",
            "num_rows": num_rows,
            "seq_len": seq_len,
            "width": _WIDTH,
            "block_size": BLOCK_SIZE,
            "k": k,
        }
        for num_rows, seq_len, k in _SHAPES
    ]


def build_inputs(binding, dtype, device):
    num_rows = binding["num_rows"]
    seq_len = binding["seq_len"]
    width = binding["width"]
    block_size = binding["block_size"]
    k = binding["k"]

    logits = torch.randn(num_rows, width, dtype=dtype, device=device)
    row_ends = torch.full((num_rows,), seq_len, dtype=torch.int32, device=device)
    out = torch.empty((num_rows, k), dtype=torch.int32, device=device)
    return (logits, row_ends, block_size, out), {}


def key_shape(binding):
    return [
        binding["num_rows"],
        binding["seq_len"],
        binding["width"],
        binding["block_size"],
        binding["k"],
    ]


def config(binding, dtype):
    num_rows = binding["num_rows"]
    seq_len = binding["seq_len"]
    width = binding["width"]
    block_size = binding["block_size"]
    k = binding["k"]
    dtype_name = str(dtype)
    return {
        "inputs": {
            "logits": {"shape": [num_rows, width], "dtype": dtype_name},
            "row_ends": {"shape": [num_rows], "dtype": "torch.int32"},
            "block_size": {"scalar": block_size},
            "out": {
                "shape": [num_rows, k],
                "dtype": "torch.int32",
                "note": "原地写回（候选块 id，-1 补齐）",
            },
        },
        "outputs": {
            "out": {"shape": [num_rows, k], "dtype": "torch.int32"},
        },
        "dims": {
            "kind": binding["kind"],
            "num_rows": num_rows,
            "seq_len": seq_len,
            "width": width,
            "block_size": block_size,
            "nblocks": width // block_size,
            "k": k,
        },
    }
