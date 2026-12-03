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

from __future__ import annotations

import logging
from functools import lru_cache

import torch

from flaggems_vllm import runtime
from flaggems_vllm.ops.FLA.fused_sigmoid_gating_delta_rule_update import (
    _MAX_INT32,
    _nv_gdn_update_kernel,
    _resolve_launch_plan,
    _tensor_meta,
)
from flaggems_vllm.runtime import torch_device_fn

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _metax_tuned_policies() -> dict[str, tuple[int, int, int]]:
    policies: dict[str, tuple[int, int, int]] = {
        "small": (8, 1, 1),
        "wide": (16, 1, 1),
    }
    for prof in tuple(policies):
        cfgs = (
            runtime.get_tuned_config(f"fused_sigmoid_gating_delta_rule_update_{prof}")
            or []
        )
        if cfgs:
            cfg = cfgs[0]
            bv = int(cfg.kwargs.get("BV", 0))
            if bv > 0:
                policies[prof] = (bv, int(cfg.num_warps), int(cfg.num_stages))
    return policies


def _select_metax_launch_params(
    N: int,
    HV: int,
    T: int,
    V: int,
    q_dtype: torch.dtype,
    final_dtype: torch.dtype,
    is_state_table: bool,
) -> tuple[int, int, int]:
    max_bv = 1 << (V - 1).bit_length() if V > 1 else 1
    policies = _metax_tuned_policies()
    small = policies["small"]
    wide = policies["wide"]
    if max_bv <= 8:
        return max_bv, small[1], small[2]
    nhv = N * HV
    if (
        nhv <= 16
        or (is_state_table and T > N)
        or (final_dtype == torch.float32 and q_dtype != torch.float32)
    ):
        return min(max_bv, small[0]), small[1], small[2]
    return min(max_bv, wide[0]), wide[1], wide[2]


@lru_cache(maxsize=512, typed=True)
def _resolve_metax_launch_plan(
    q_meta: tuple,
    k_meta: tuple,
    v_meta: tuple,
    A_meta: tuple,
    a_meta: tuple,
    b_meta: tuple,
    dt_meta: tuple,
    h0_meta: tuple | None,
    cu_meta: tuple | None,
    idx_meta: tuple | None,
    acc_meta: tuple | None,
    beta: float,
    threshold: float,
    scale: float | None,
    inplace_final_state: bool,
    use_qk_l2norm_in_kernel: bool,
    is_kda: bool,
) -> tuple:
    plan = _resolve_launch_plan(
        q_meta,
        k_meta,
        v_meta,
        A_meta,
        a_meta,
        b_meta,
        dt_meta,
        h0_meta,
        cu_meta,
        idx_meta,
        acc_meta,
        beta,
        threshold,
        scale,
        inplace_final_state,
        use_qk_l2norm_in_kernel,
        is_kda,
    )
    (
        is_empty,
        v_shape,
        q_dtype,
        final_shape,
        final_dtype,
        _grid,
        meta,
        _launch_cfg,
        N,
        T,
        pool,
        indices_width,
    ) = plan
    if is_empty:
        return (
            is_empty,
            v_shape,
            q_dtype,
            final_shape,
            final_dtype,
            None,
            None,
            None,
            0,
            0,
            0,
            0,
        )

    HV = meta[1]
    V = meta[3]
    is_state_table = meta[45]
    bv, num_warps, num_stages = _select_metax_launch_params(
        N, HV, T, V, q_dtype, final_dtype, is_state_table
    )
    nv = (V + bv - 1) // bv
    total_blocks = nv * N * HV
    grid_i32 = total_blocks <= _MAX_INT32
    metax_meta = meta[:5] + (bv,) + meta[6:] + (grid_i32, num_warps, num_stages)
    metax_grid = (total_blocks,)
    return (
        False,
        v_shape,
        q_dtype,
        final_shape,
        final_dtype,
        metax_grid,
        metax_meta,
        (num_warps, num_stages),
        N,
        T,
        pool,
        indices_width,
    )


def fused_sigmoid_gating_delta_rule_update(
    A_log: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    dt_bias: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: float = 1.0,
    threshold: float = 20.0,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    inplace_final_state: bool = True,
    cu_seqlens: torch.Tensor | None = None,
    ssm_state_indices: torch.Tensor | None = None,
    num_accepted_tokens: torch.Tensor | None = None,
    use_qk_l2norm_in_kernel: bool = False,
    is_kda: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    logger.debug("GEMS_METAX FUSED_SIGMOID_GATING_DELTA_RULE_UPDATE")
    if isinstance(beta, bool) or isinstance(threshold, bool) or isinstance(scale, bool):
        raise ValueError("`beta`, `threshold`, and `scale` must not be bool.")
    (
        is_empty,
        v_shape,
        q_dtype,
        final_shape,
        final_dtype,
        grid,
        metax_meta,
        launch_cfg,
        N,
        T,
        pool,
        indices_width,
    ) = _resolve_metax_launch_plan(
        (q.shape, q.stride(), q.dtype, q.device),
        (k.shape, k.stride(), k.dtype, k.device),
        (v.shape, v.stride(), v.dtype, v.device),
        (A_log.shape, A_log.stride(), A_log.dtype, A_log.device),
        (a.shape, a.stride(), a.dtype, a.device),
        (b.shape, b.stride(), b.dtype, b.device),
        (dt_bias.shape, dt_bias.stride(), dt_bias.dtype, dt_bias.device),
        _tensor_meta(initial_state),
        _tensor_meta(cu_seqlens),
        _tensor_meta(ssm_state_indices),
        _tensor_meta(num_accepted_tokens),
        beta,
        threshold,
        scale,
        inplace_final_state,
        use_qk_l2norm_in_kernel,
        is_kda,
    )

    dev = q.device
    o = torch.empty(v_shape, dtype=q_dtype, device=dev)
    final_state = (
        initial_state
        if inplace_final_state
        else torch.empty(final_shape, dtype=final_dtype, device=dev)
    )
    if is_empty:
        return o, final_state

    num_warps, num_stages = launch_cfg
    with torch_device_fn.device(dev):
        _nv_gdn_update_kernel[grid](
            A_log,
            a,
            b,
            dt_bias,
            q,
            k,
            v,
            o,
            initial_state,
            final_state,
            cu_seqlens,
            ssm_state_indices,
            num_accepted_tokens,
            N,
            T,
            pool,
            indices_width,
            metax_meta,
            num_warps=num_warps,
            num_stages=num_stages,
        )
    return o, final_state


__all__ = ["fused_sigmoid_gating_delta_rule_update"]
