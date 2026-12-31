# SPDX-License-Identifier: Apache-2.0
"""Fuse the weighted residual and RMSNorm after the S5000 split projection."""

import logging

import torch

from flaggems_vllm.runtime.backend._mthreads.ops.mhc_pre import (
    mhc_pre_split,
    supports_split_projection,
)

logger = logging.getLogger(__name__)


def mhc_pre_with_norm(
    residual,
    fn,
    hc_scale,
    hc_base,
    rms_eps,
    hc_pre_eps,
    hc_sinkhorn_eps,
    hc_post_mult_value,
    sinkhorn_repeat,
    n_splits=1,
    norm_weight=None,
    norm_eps=0.0,
):
    logger.debug("GEMS_MTHREADS MHC_PRE_WITH_NORM")
    if (
        norm_weight is not None
        and n_splits == 1
        and sinkhorn_repeat == 20
        and supports_split_projection(residual, fn)
        and residual.dtype == norm_weight.dtype == torch.bfloat16
        and norm_weight.shape == (3584,)
        and norm_weight.device == residual.device
        and norm_weight.is_contiguous()
        and fn.shape == (24, 14336)
        and hc_scale.numel() == 3
        and hc_base.numel() == 24
        and all(
            t.dtype == torch.float32
            and t.device == residual.device
            and t.is_contiguous()
            for t in (fn, hc_scale, hc_base)
        )
    ):
        return mhc_pre_split(
            residual,
            fn,
            hc_scale,
            hc_base,
            rms_eps,
            hc_pre_eps,
            hc_sinkhorn_eps,
            hc_post_mult_value,
            sinkhorn_repeat,
            norm_weight,
            norm_eps,
        )
    # Defer the generic import until the mHC package has finished loading.
    from flaggems_vllm.ops.mhc_with_norm import mhc_pre_with_norm as _generic

    return _generic(
        residual,
        fn,
        hc_scale,
        hc_base,
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_mult_value,
        sinkhorn_repeat,
        n_splits,
        norm_weight,
        norm_eps,
    )
