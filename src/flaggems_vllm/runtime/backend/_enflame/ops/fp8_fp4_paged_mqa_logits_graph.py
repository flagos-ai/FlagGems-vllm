# SPDX-License-Identifier: Apache-2.0
"""Static-grid paged MQA logits with metadata refreshed on graph replay."""

import logging
import re
import sys
from importlib import import_module as _import_module

import torch
import triton
import triton.language as tl

from flaggems_vllm import runtime
from flaggems_vllm.runtime.backend._enflame.ops.fp8_fp4_paged_mqa_logits import (
    _mqa_logits_kernel,
    _select_block_kv,
)

logger = logging.getLogger(__name__)

# The canonical generic module (import_module because the ops package rebinds
# that attribute name to the host *function* via ``from ... import``).
_canonical_graph = _import_module("flaggems_vllm.ops.fp8_fp4_paged_mqa_logits_graph")

# Pristine generic host, captured before the _install() swap at the bottom of
# this module so the identity guard can tell "untouched generic" apart from
# any explicit user or test patch.
_GENERIC_GRAPH_HOST = _canonical_graph.fp8_fp4_paged_mqa_logits_graph

# ===========================================================================
# GCU compiler-toolchain dialect compatibility shim
# ===========================================================================
# The installed FlagTree wheel emits MLIR where `memref_ext.slice_*` /
# `memref_ext.memset_start` / `gcu.matmul` ops carry a trailing zero operand
# segment (and `gcu.matmul` an `inputPrecision` property), while the external
# `gcu-compiler-opt` tool shipped in /opt/triton_gcu still registers the older
# operand layouts. The mismatch makes every kernel with 2-D tensor accesses
# (the MQA logits tiles and their `tl.dot`) fail to compile with
# "operandSegmentSizes ... size mismatch in attribute conversion: 8 vs 7".
# The wrapper below retries a failed `gcu-compiler-opt` call with the generated
# GCUIR text downgraded to the legacy encoding. It only fires for this
# operator's kernels (the baseline MMA kernel is shared with the generic
# `fp8_fp4_paged_mqa_logits` entry, which must keep compiling bit-identical
# kernels for the graph-vs-legacy exact comparison), is idempotent, and chains
# with the parallel_nsa / parallel_nsa_compression shims via distinct markers.
# Remove once the external tool catches up with the in-process pass library.

_COMPAT_SCOPED_KERNELS = ("_mqa_logits_kernel", "_fill_logits")


def _downgrade_gcuir_for_external_tool(text):
    """Rewrite new-format GCUIR op encodings back to the old external-tool form."""

    def _strip_trailing_zero_segments(match):
        entries = [entry.strip() for entry in match.group(2).split(",")]
        while len(entries) > 1 and entries[-1] == "0":
            entries.pop()
        return match.group(1) + ", ".join(entries) + match.group(3)

    def _pad_short_matmul_segments(match):
        entries = [entry.strip() for entry in match.group(2).split(",")]
        while len(entries) > 1 and entries[-1] == "0":
            entries.pop()
        if len(entries) == 4:
            entries.append("0")
        return match.group(1) + ", ".join(entries) + match.group(3)

    out_lines = []
    for line in text.splitlines():
        if '"memref_ext.slice_' in line or '"gcu.matmul"' in line:
            if '"gcu.matmul"' in line and "rhs_column_major" in line:
                line = re.sub(
                    r"(operandSegmentSizes = array<i32: )"
                    r"((?:\s*\d+\s*,\s*)*\s*\d+\s*)(>)",
                    _pad_short_matmul_segments,
                    line,
                )
            elif "operandSegmentSizes = array<i32:" in line:
                line = re.sub(
                    r"(operandSegmentSizes = array<i32: )"
                    r"((?:\s*\d+\s*,\s*)*\s*\d+\s*)(>)",
                    _strip_trailing_zero_segments,
                    line,
                )
            if '"gcu.matmul"' in line:
                line = re.sub(r"inputPrecision = \d+ : i32, ", "", line)
        if '"memref_ext.memset_start"' in line:
            line = re.sub(
                r" <\{operandSegmentSizes = array<i32: [0-9, ]+>\}>", "", line
            )
        out_lines.append(line)
    return "\n".join(out_lines) + "\n"


def _install_gcuir_text_compat():
    """Wrap enflame toolkit.gcu_compiler_opt with a scoped downgrade retry."""
    try:
        from triton.backends.enflame import toolkit
    except ImportError:
        return
    if getattr(toolkit.gcu_compiler_opt, "_mqa_graph_gcuir_compat", False):
        return
    original = toolkit.gcu_compiler_opt

    def gcu_compiler_opt_compat(content, *args):
        try:
            return original(content, *args)
        except Exception as first_error:
            text = content if isinstance(content, str) else str(content)
            if not any(name in text for name in _COMPAT_SCOPED_KERNELS):
                raise first_error
            try:
                return original(_downgrade_gcuir_for_external_tool(text), *args)
            except Exception:
                raise first_error

    gcu_compiler_opt_compat._mqa_graph_gcuir_compat = True
    toolkit.gcu_compiler_opt = gcu_compiler_opt_compat


# _install_gcuir_text_compat()  # DISABLED 2026-11-09: private GCUIR shim regressed in testing (downgrade retry path
# breaks valid kernels, same as the conftest shim incident); see commits b333be6/e1acdf6 and
# compiler_issues/vllm_memref_slice_pad_start.md. Revisit after the compiler fix.


@triton.jit
def _fill_logits(Output, count, CLEAN: tl.constexpr, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    value = float("-inf") if CLEAN else 0.0
    tl.store(Output + offsets, value, offsets < count)


def fp8_fp4_paged_mqa_logits_graph(
    q,
    kv_cache,
    weights,
    context_lens,
    block_tables,
    schedule_metadata,
    max_model_len,
    clean_logits=False,
):
    """Graph-safe counterpart to :func:`fp8_fp4_paged_mqa_logits`.

    The grid uses the static model/table capacity. Lengths, page mappings,
    queries, scales and weights are read on-device on every replay. Cache pages
    are consumed directly, without expanding tables or copying the KV cache.
    This entry point uses the existing baseline MMA; it does not select TLE.
    """
    q_values, q_scale = q
    if q_values.ndim == 3:
        q_values = q_values.unsqueeze(1)
    if q_values.ndim != 4 or not q_values.is_contiguous():
        raise NotImplementedError("Paged graph logits require contiguous 3D/4D Q")
    batch, next_n, heads, q_dim = q_values.shape
    rows = batch * next_n
    is_fp4 = q_scale is not None
    head_dim = kv_cache.shape[-1] - 4
    page_size = kv_cache.shape[1]
    if (
        head_dim != 128
        or heads not in (16, 32, 64)
        or page_size not in (64, 128, 256)
        or q_dim != (head_dim // 2 if is_fp4 else head_dim)
    ):
        raise NotImplementedError("Unsupported paged graph logits dimensions")
    if kv_cache.ndim != 4 or kv_cache.shape[2] != 1:
        raise NotImplementedError("Paged graph logits require single-head KV pages")
    if (
        kv_cache.dtype != torch.uint8
        or kv_cache.stride(-1) != 1
        or kv_cache.stride(1) != head_dim + 4
        or kv_cache.stride(0) % 4
    ):
        raise NotImplementedError("Unsupported paged graph KV storage layout")
    if weights.shape != (rows, heads) or weights.stride(1) != 1:
        raise NotImplementedError("Paged graph logits require [B*N,H] weights")
    if weights.dtype != torch.float32:
        raise NotImplementedError("Paged graph logits require FP32 weights")
    if is_fp4:
        if (
            q_values.dtype not in (torch.uint8, torch.int8)
            or q_scale.dtype != torch.int32
            or q_scale.numel() != rows * heads
            or not q_scale.is_contiguous()
        ):
            raise NotImplementedError("Unsupported MXFP4 Q/scales layout")
    elif q_values.dtype != torch.float8_e4m3fn:
        raise NotImplementedError("Paged graph logits require FP8 e4m3fn Q")
    if context_lens.dtype != torch.int32 or block_tables.dtype != torch.int32:
        raise NotImplementedError("Paged graph logits require int32 metadata")
    if context_lens.shape not in ((batch,), (batch, next_n)):
        raise NotImplementedError("Unsupported paged graph context-length shape")
    if block_tables.ndim not in (2, 3) or block_tables.shape[0] != batch:
        raise NotImplementedError("Unsupported paged graph block-table shape")
    if block_tables.ndim == 3 and block_tables.shape[1] != next_n:
        raise NotImplementedError("Unsupported paged graph block-table next_n")
    if block_tables.stride(-1) != 1:
        raise NotImplementedError("Paged graph block-table columns must be contiguous")
    if max_model_len < 0:
        raise ValueError("max_model_len must be nonnegative")
    tensors = [kv_cache, weights, context_lens, block_tables]
    if q_scale is not None:
        tensors.append(q_scale)
    # torch_gcu reports GCU tensors as is_cuda=True, but device.type is the
    # vendor name ("gcu"); gate on the active backend device instead of "cuda".
    if q_values.device.type != runtime.device.name or any(
        tensor.device != q_values.device for tensor in tensors
    ):
        raise NotImplementedError("Paged graph logits require one CUDA device")

    logits = torch.empty(
        (rows, max_model_len), dtype=torch.float32, device=q_values.device
    )
    if rows == 0 or max_model_len == 0:
        return logits
    _fill_logits[(triton.cdiv(rows * max_model_len, 1024),)](
        logits, rows * max_model_len, clean_logits, 1024, num_warps=4
    )
    capacity = min(max_model_len, block_tables.shape[-1] * page_size)
    if capacity == 0:
        return logits
    block_kv, num_blocks = _select_block_kv(capacity, page_size)
    q_main = q_values.view(torch.uint8) if is_fp4 else q_values
    kv_fp8 = kv_cache.view(torch.float8_e4m3fn)
    # A no-copy bitcast exposes each page's trailing per-token FP32 scales.
    kv_scales = kv_cache.view(torch.float32)
    num_tiles = triton.cdiv(capacity, block_kv)
    merge_next = next_n == 2 and block_tables.ndim == 2 and not is_fp4
    n_units = batch if merge_next else rows
    # Same row-in-x decomposition + num_warps=1 as the enflame legacy host's
    # zero-copy dispatch, so the graph-vs-legacy comparison stays bit-identical
    # wherever the legacy direct path fires (atol=0 contract in the tests) and
    # rows beyond the 255 grid.y hardware limit stay launchable (TCC-3084).
    _mqa_logits_kernel[(min(n_units * num_tiles, 48),)](
        q_main,
        q_scale if is_fp4 else q_main,
        kv_fp8,
        kv_scales,
        weights,
        block_tables,
        logits,
        context_lens,
        total_rows=rows,
        max_ctx=capacity,
        num_heads=heads,
        head_dim=head_dim,
        max_model_len=max_model_len,
        block_size=page_size,
        max_blocks_per_seq=block_tables.shape[-1],
        num_phys_blocks=kv_cache.shape[0],
        stride_q_row=heads * q_dim,
        stride_qs_row=heads,
        stride_kv_page=kv_cache.stride(0),
        scale_page_stride=kv_cache.stride(0) // 4,
        scale_tok_offset=page_size * head_dim // 4,
        stride_bt_row=block_tables.stride(0),
        stride_out_row=max_model_len,
        stride_w_row=weights.stride(0),
        BLOCK_KV=block_kv,
        BLOCK_D=128,
        NUM_BLOCKS=num_blocks,
        IS_MXFP4=is_fp4,
        MERGE_NEXT=merge_next,
        CLEAN_LOGITS=bool(clean_logits),
        NEXT_N=next_n,
        stride_ctx_batch=context_lens.stride(0),
        stride_ctx_next=context_lens.stride(1) if context_lens.ndim == 2 else 0,
        stride_bt_next=block_tables.stride(1) if block_tables.ndim == 3 else 0,
        num_warps=1,
    )
    return logits


fp8_fp4_paged_mqa_logits_graph.supports_cuda_graph = True


def _install():
    """Wire the GCU graph host into the canonical module and package.

    Mirrors the fp8_fp4_paged_mqa_logits install precedent: callers may bind
    ``fp8_fp4_paged_mqa_logits_graph`` from the ``flaggems_vllm.ops`` package
    namespace or the canonical module, which the vendor registrar never
    rewrites (it only replaces the top-level ``flaggems_vllm`` names). The
    generic host kept serving those entrypoints, where it refuses to run on
    GCU at all (its device gate demands ``device.type == "cuda"``) or, on
    backends where it does run, launches the num_warps=4 2D grid that the QA
    1116 batch already retired for the legacy entrypoint (grid.y<=255,
    TCC-3084, plus the 1.6x eager regression vs the zero-copy dispatch).
    Only a pristine generic host is replaced (identity-guarded against the
    reference captured at import), so explicit user or test monkeypatches
    always win.
    """
    if (
        getattr(_canonical_graph, "fp8_fp4_paged_mqa_logits_graph", None)
        is _GENERIC_GRAPH_HOST
    ):
        _canonical_graph.fp8_fp4_paged_mqa_logits_graph = fp8_fp4_paged_mqa_logits_graph
    ops_pkg = sys.modules.get("flaggems_vllm.ops")
    if ops_pkg is not None and (
        getattr(ops_pkg, "fp8_fp4_paged_mqa_logits_graph", None) is _GENERIC_GRAPH_HOST
    ):
        ops_pkg.fp8_fp4_paged_mqa_logits_graph = fp8_fp4_paged_mqa_logits_graph


try:
    _install()
except Exception:
    # pytest assertion-rewrite contexts can break @triton.jit source lookup
    # when collection-time module chains import this module; a failed install
    # only means the generic host keeps serving the package entrypoints (the
    # SpecOpRegistrar top-level routing is unaffected).
    pass
