# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors

import torch

from . import _qsa_fp8, _qsa_layout_mma, _qsa_vendor_triton


def _select_fp8_launch_config(rows):
    # Frozen experiment 164 policy.
    cfg = dict(
        qk_n=128,
        pv_n=64,
        qk_warps=4,
        pv_warps=4,
        out_dim=128,
        k_dn=True,
        qk_mode="chunked",
        qk_chunk=64,
        pv_splits=1,
    )
    if rows <= 8:
        cfg.update(pv_splits=8)
    elif rows <= 256:
        cfg.update(pv_splits=4)
        if rows == 32:
            cfg.update(qk_n=64, pv_n=128)
    elif rows > 512:
        cfg.update(qk_n=256)
    return cfg


def qsa_sparse_paged_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    logical_indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    use_prefill_config: bool,
    out: torch.Tensor | None = None,
    k_scale: float | None = None,
    v_scale: float | None = None,
    *,
    output_gate: torch.Tensor,
) -> torch.Tensor:
    """Complete QSA with the vLLM v0.32 signature and output gate."""
    if k_cache.dtype == torch.float8_e4m3fn:
        return _qsa_fp8.qsa_sparse_paged_attention(
            q,
            k_cache,
            v_cache,
            logical_indices,
            block_table,
            token_to_req,
            use_prefill_config,
            out=out,
            k_scale=k_scale,
            v_scale=v_scale,
            output_gate=output_gate,
            **_select_fp8_launch_config(q.shape[0]),
        )

    if (
        output_gate.numel() != q.numel()
        or output_gate.dtype not in (torch.bfloat16, torch.float32)
        or output_gate.device != q.device
        or not output_gate.is_contiguous()
    ):
        raise ValueError("Invalid QSA output gate")
    if (
        out is not None
        and out.numel()
        and out.untyped_storage().data_ptr() == output_gate.untyped_storage().data_ptr()
    ):
        raise ValueError("QSA output shares storage with the gate")
    return _qsa_layout_mma._run_attention(
        q,
        k_cache,
        v_cache,
        logical_indices,
        block_table,
        token_to_req,
        use_prefill_config,
        out,
        output_gate=output_gate,
        flash_schedule=True,
    )


def qsa_sparse_paged_attention_flash(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    logical_indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    use_prefill_config: bool,
    out: torch.Tensor | None = None,
    compress_ratio: int | None = None,
    selection_count_hint: int | None = None,
) -> torch.Tensor:
    """Pure Triton with the grouped layout used by the vendor Flash path."""
    return _qsa_layout_mma._run_attention(
        q,
        k_cache,
        v_cache,
        logical_indices,
        block_table,
        token_to_req,
        use_prefill_config,
        out,
        compress_ratio,
        selection_count_hint,
        flash_schedule=True,
    )


def qsa_sparse_paged_attention_fma(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    logical_indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    use_prefill_config: bool,
    out: torch.Tensor | None = None,
    compress_ratio: int | None = None,
    selection_count_hint: int | None = None,
) -> torch.Tensor:
    """Run the vector kernel, sharing each K/V load across three query heads."""
    return _qsa_vendor_triton._run_attention(
        q,
        k_cache,
        v_cache,
        logical_indices,
        block_table,
        token_to_req,
        use_prefill_config,
        out,
        compress_ratio,
        selection_count_hint,
        prefer_fma=True,
    )


qsa_sparse_paged_attention_mma = _qsa_layout_mma.qsa_sparse_paged_attention
