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
"""tle.raw region for ``flash_mla_sparse_fwd`` on gfx938.

The sparse MLA inner loop needs the KV tile to reach shared memory without
passing through registers, and needs the gather's waits placed by hand. A Triton
kernel spends 128 VGPRs on Q and 128 on the accumulator, which is everything a
wave can address, so it has nothing left for that pipeline and routes K through
registers and a second LDS copy instead.

The HIP source next to this file is the kernel body; it is emitted through
``tle.raw`` as a dialect, so the launch, the grid and the ABI are still Triton's.
One entry point per (query width, attn_sink, topk_length) keeps every variant
straight-line code with no run-time flags.
"""

import os
from pathlib import Path

import torch
import triton

LOG2E = 1.4426950408889634

_HIP_PATH = Path(__file__).with_name("flashmla_sparse_raw.hip")


def is_available() -> bool:
    """Whether this build can emit the raw region (TLE with the HIP dialect)."""
    if os.environ.get("FLAGGEMS_HCU_SPARSE_MLA_TRITON") == "1":
        return False
    if not _HIP_PATH.exists():
        return False
    try:
        import triton.experimental.tle.language.raw as _tle_raw  # noqa: F401
        from triton.experimental.tle.raw import dialect  # noqa: F401
    except ImportError:
        return False
    return True


def _entry_name(dqk: int, has_sink: bool, has_tlen: bool) -> str:
    return f"SparseMlaFwd{dqk}_{int(has_sink)}{int(has_tlen)}"


_KERNELS = {}


def _kernel(dqk: int, has_sink: bool, has_tlen: bool):
    key = (dqk, has_sink, has_tlen)
    kernel = _KERNELS.get(key)
    if kernel is not None:
        return kernel

    from triton.experimental.tle.raw import dialect
    import triton.experimental.tle.language.raw as tle_raw

    @dialect(name="hip",
             file=_HIP_PATH,
             extern_func_name=_entry_name(dqk, has_sink, has_tlen))
    def body(*args, **kwargs):
        ...

    @triton.jit
    def kernel_impl(q, kv, indices, topk_len, sink, out, max_logits, lse,
                    sm_scale, sm_scale_log2, stride_qm, stride_qh, stride_kvn,
                    stride_tm, stride_om, stride_oh, stride_mm, stride_lm, skv,
                    topk):
        tle_raw.call(body, [
            q,
            kv,
            indices,
            topk_len,
            sink,
            out,
            max_logits,
            lse,
            sm_scale,
            sm_scale_log2,
            stride_qm,
            stride_qh,
            stride_kvn,
            stride_tm,
            stride_om,
            stride_oh,
            stride_mm,
            stride_lm,
            skv,
            topk,
        ])

    _KERNELS[key] = kernel_impl
    return kernel_impl


def flash_mla_sparse_fwd(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    sm_scale: float,
    d_v: int = 512,
    attn_sink=None,
    topk_length=None,
):
    """Same contract as the Triton kernel in ``flashmla_sparse``."""
    sq, hq, dqk = q.shape
    skv = kv.shape[0]
    topk = indices.shape[-1]

    out = torch.empty((sq, hq, d_v), device=q.device, dtype=q.dtype)
    max_logits = torch.empty((sq, hq), device=q.device, dtype=torch.float32)
    lse = torch.empty((sq, hq), device=q.device, dtype=torch.float32)
    if sq == 0:
        return out, max_logits, lse

    has_sink = attn_sink is not None
    has_tlen = topk_length is not None
    # The entry points are compiled per flag, so an absent operand still needs a
    # valid pointer; anything readable will do because the flag folds the load away.
    topk_len_arg = topk_length if has_tlen else indices
    sink_arg = attn_sink if has_sink else max_logits

    kernel = _kernel(dqk, has_sink, has_tlen)
    kernel[(hq // 64, sq)](
        q,
        kv,
        indices,
        topk_len_arg,
        sink_arg,
        out,
        max_logits,
        lse,
        float(sm_scale),
        float(sm_scale * LOG2E),
        q.stride(0),
        q.stride(1),
        kv.stride(0),
        indices.stride(0),
        out.stride(0),
        out.stride(1),
        max_logits.stride(0),
        lse.stride(0),
        skv,
        topk,
        num_warps=4,
    )
    return out, max_logits, lse
