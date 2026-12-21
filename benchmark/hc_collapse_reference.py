# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Resolve the installed vLLM HC API before using the source reference."""

from baseline.hc_collapse import native as nvidia_native


def source_reference(x, pre_mix):
    # vLLM-Ascend DeepseekV41DecoderLayer.hc_collapse, 70a336fd, L857-L859.
    return (pre_mix.unsqueeze(-1) * x.float()).sum(-2).to(x.dtype)


def vendor_native(vendor):
    try:
        if vendor == "ascend":
            from vllm_ascend.models.deepseek_v41.model import DeepseekV41DecoderLayer

            op = getattr(DeepseekV41DecoderLayer, "hc_collapse", None)
            return op if callable(op) else None
        if vendor == "metax":
            from vllm_metax.model_executor.kernels.mhc.torch import (
                mhc_pre_apply_mix_ref,
            )

            def run(x, pre_mix):
                return mhc_pre_apply_mix_ref(x, pre_mix.unsqueeze(-1))

            return run
        if vendor == "mthreads":
            from vllm_musa.kernels.mhc_collapse import mhc_collapse

            return mhc_collapse
        if vendor in ("thead", "hygon"):
            from vllm.model_executor.kernels.mhc.triton import hc_collapse_triton

            return hc_collapse_triton
        if vendor == "nvidia":
            return nvidia_native()
    except (ImportError, OSError, AttributeError):
        return None
    return None
