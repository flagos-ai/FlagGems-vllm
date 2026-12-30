# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import logging

import torch
import triton
import triton.language as tl
from flag_gems.runtime.backend._evas.utils.entry import libentry

from flaggems_vllm.runtime import torch_device_fn

logger = logging.getLogger(__name__)


@libentry()
@triton.jit(do_not_specialize=["num_decodes", "window_size"])
def _compute_prefill_metadata_kernel(
    prefill_gather_lens_ptr,
    seq_lens_ptr,
    query_start_loc_ptr,
    replay_start_ptr,
    num_decodes,
    window_size,
):
    # FlagTree partitions the global prefill IDs. Only inputs include decodes.
    pid = tl.program_id(0)
    req = num_decodes + pid
    seq_len = tl.load(seq_lens_ptr + req)
    start = tl.load(query_start_loc_ptr + req)
    end = tl.load(query_start_loc_ptr + req + 1)
    replay_start = tl.load(replay_start_ptr + req)
    query_len = end - start
    visible_prefix = tl.maximum(seq_len - query_len - replay_start, 0)
    gather_len = query_len + tl.minimum(visible_prefix, window_size - 1)
    tl.store(prefill_gather_lens_ptr + pid, gather_len)


def compute_prefill_metadata(
    prefill_gather_lens: torch.Tensor,
    seq_lens: torch.Tensor,
    query_start_loc: torch.Tensor,
    replay_start: torch.Tensor,
    num_prefills: int,
    num_decodes: int,
    window_size: int,
) -> None:
    """Fill DeepSeek SWA gather lengths in vLLM's preallocated prefill buffer."""
    logger.debug("GEMS_EVAS COMPUTE_PREFILL_METADATA")
    if num_prefills < 0 or num_decodes < 0 or window_size < 1:
        raise ValueError("Request counts must be nonnegative and window_size positive")
    if num_prefills == 0:
        return

    device = prefill_gather_lens.device
    if device.type != "lpu":
        raise ValueError("compute_prefill_metadata requires LPU tensors")
    num_reqs = num_decodes + num_prefills
    for name, tensor, size in (
        ("prefill_gather_lens", prefill_gather_lens, num_prefills),
        ("seq_lens", seq_lens, num_reqs),
        ("query_start_loc", query_start_loc, num_reqs + 1),
        ("replay_start", replay_start, num_reqs),
    ):
        if tensor.device != device or tensor.dtype != torch.int32:
            raise ValueError(f"{name} must be an int32 tensor on {device}")
        if tensor.ndim != 1 or tensor.stride(0) != 1 or tensor.numel() < size:
            raise ValueError(
                f"{name} must be a dense vector of at least {size} entries"
            )

    with torch_device_fn.device(device):
        _compute_prefill_metadata_kernel[(num_prefills,)](
            prefill_gather_lens,
            seq_lens,
            query_start_loc,
            replay_start,
            num_decodes,
            window_size,
        )


__all__ = ["compute_prefill_metadata"]
