# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import logging

logger = logging.getLogger(__name__)


def _require_tle():
    try:
        import triton.experimental.tle as tle_api
        from triton.experimental.tle.language import raw
        from triton.language.extra.cann import extension as cann
    except ImportError as exc:
        raise NotImplementedError("MegaMoE requires Ascend FlagTree TLE") from exc

    if not callable(
        getattr(tle_api, "is_tle_supported", None)
    ) or not tle_api.is_tle_supported(("raw.call", "dsa.extract_element")):
        raise NotImplementedError("MegaMoE requires TLE Raw and DSA")
    # The portable whitelist does not cover Ascend's mixed-core primitives.
    dsa = getattr(tle_api, "dsa", None)
    ascend = getattr(dsa, "ascend", None)
    sync = ("sub_vec_id", "sync_block_all", "sync_block_set", "sync_block_wait")
    if not (
        hasattr(cann, "scope")
        and hasattr(cann, "register_custom_op")
        and hasattr(raw, "call")
        and hasattr(dsa, "extract_element")
        and hasattr(ascend, "PIPE")
        and all(hasattr(ascend, op) for op in sync)
    ):
        raise NotImplementedError("MegaMoE requires Ascend mixed-core synchronization")


def prepare_megamoe(
    w1,
    w2,
    *,
    group,
    capacity_tokens,
    topk,
    rendezvous="tcp://127.0.0.1:29783",
):
    """Collective setup. Call workspace.compile(x, ids, probs) for each collective input profile.

    Recompile when any rank changes input shape, dtype or strides. Only the
    latest compiled profile is active for eager calls; captured graphs keep
    their own profile. Weights are immutable after preparation. Use one
    in-flight invocation per workspace and destroy its captured graphs before
    collectively closing it.

    With rendezvous=None the worker must initialize CANN SHMEM for this EP
    group and device, allocate sufficient heap, and finalize after all workspaces
    close. Create and close workspaces in the same order on every rank.
    Otherwise this standalone workspace owns initialization and finalization.
    """
    logger.debug("GEMS_ASCEND PREPARE_MEGAMOE")
    _require_tle()
    from .workspace import MegaMoEWorkspace

    return MegaMoEWorkspace(
        w1,
        w2,
        group=group,
        capacity_tokens=capacity_tokens,
        topk=topk,
        rendezvous=rendezvous,
    )


def megamoe(x, ids, probs, workspace, *, weights=None):
    """Launch with a compiled workspace and return BF16 output and expert counts.

    Omit weights for the initial layer or pass the result of ws.pack_weights().
    Keep packed weights alive through execution and all captured graph replays.
    All ranks in the workspace's group must call in the same order.
    """
    logger.debug("GEMS_ASCEND MEGAMOE")
    return workspace(x, ids, probs, weights=weights)
