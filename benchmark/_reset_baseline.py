# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
"""Offline device-event measurements for benchmarks with untimed state resets."""

import math
import re
import statistics

from benchmark import consts

COLLECTOR_PROTOCOL = "no-graph-device-event-reset-outside-5warmup-25sample-median"


def matches_chip(model, device):
    """Allow MTT-S5000 vs MTT S5000 without matching H20 to H200."""
    if not isinstance(model, str) or not isinstance(device, str):
        return False
    if device.strip().upper() == "BW":
        # DTK may only report the family. Honor the framework's explicit SKU.
        return consts._chip_matches(model, device)
    tokens = re.findall(r"[a-z0-9]+", model.lower().strip().removeprefix("nvidia "))
    if not tokens:
        return False
    pattern = r"[^a-z0-9]*".join(tokens)
    return re.search(rf"(?<![a-z0-9]){pattern}(?![a-z0-9])", device.lower()) is not None


def valid_measurement(entry, op_name, row, *, required=("native_status",)):
    """Accept qualified reports or complete optest collector samples.

    The caller matches the workload, dtype, source and target chips. The public
    collector records timing evidence without a device-local accuracy verdict.
    Never infer a local native PASS or override an explicit negative result.
    """
    for field in (
        "status",
        "native_status",
        "native_accuracy",
        "native_timing",
        "accuracy",
    ):
        if field in row and str(row[field]).lower() not in ("pass", "passed", "ok"):
            return False
    if row.get("error_msg") or row.get("unsupported_reason"):
        return False
    if required and all(field in row for field in required):
        return True
    if (
        entry.get("native_api") != f"ops.{op_name}"
        or row.get("native_api", entry["native_api"]) != entry["native_api"]
        or row.get("timing_protocol") != COLLECTOR_PROTOCOL
    ):
        return False
    samples = row.get("samples_ms")
    latency = row.get("latency_ms")
    return (
        isinstance(samples, list)
        and len(samples) == 25
        and all(
            type(ms) in (int, float) and math.isfinite(ms) and ms > 0 for ms in samples
        )
        and type(latency) in (int, float)
        and math.isclose(statistics.median(samples), latency, rel_tol=1e-6)
        and row.get("bottle_neck_unit") in ("mem", "cuda", "tensor")
    )
